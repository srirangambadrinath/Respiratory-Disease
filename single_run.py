from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import librosa
import librosa.display as ldisplay
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import soundfile as sf
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# -----------------------------
# Logging
# -----------------------------

def setup_logging(work_dir: Path, level: int = logging.INFO) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    log_file = work_dir / "run.log"
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(level)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(formatter)
    root.handlers.clear()
    root.addHandler(ch)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(formatter)
    root.addHandler(fh)


logger = logging.getLogger("single_run")


# -----------------------------
# Args
# -----------------------------

@dataclass
class Args:
    data_dir: Path
    work_dir: Path
    download: bool
    sample_rate: int
    seed: int
    test_size: float
    val_size: float
    augment: bool


def parse_args() -> Args:
    parser = argparse.ArgumentParser(description="Single-file respiratory disease detection pipeline")
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--work_dir", type=Path, default=Path("runs/exp1"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--augment", action="store_true")
    a = parser.parse_args()
    return Args(
        data_dir=a.data_dir,
        work_dir=a.work_dir,
        download=a.download,
        sample_rate=a.sample_rate,
        seed=a.seed,
        test_size=a.test_size,
        val_size=a.val_size,
        augment=a.augment,
    )


# -----------------------------
# Dataset discovery and placeholders
# -----------------------------

DATASET_PAGES: Dict[str, str] = {
    "COUGHVID": "https://zenodo.org/record/4048312",
    "Coswara": "https://coswara.iisc.ac.in",
    "COVID19-Sounds": "https://www.covid-19-sounds.org/",
}


def create_dataset_placeholders(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, url in DATASET_PAGES.items():
        d = root / name
        d.mkdir(exist_ok=True)
        (d / "README_PLACEHOLDER.txt").write_text(
            f"Placeholder for {name}.\nVisit: {url}\nPlace downloaded audio under ../0 and ../1 folders.\n",
            encoding="utf-8",
        )


# -----------------------------
# Audio IO and preprocessing
# -----------------------------

def load_audio(path: Path, sample_rate: int) -> Tuple[np.ndarray, int]:
    y, sr = librosa.load(str(path), sr=sample_rate, mono=True)
    return y, sr


def trim_silence(y: np.ndarray, top_db: float = 20.0) -> np.ndarray:
    yt, _ = librosa.effects.trim(y, top_db=top_db)
    return yt


def reduce_noise_simple(y: np.ndarray, prop_decrease: float = 0.7) -> np.ndarray:
    S = np.abs(librosa.stft(y))
    noise_profile = np.median(S, axis=1, keepdims=True)
    S_denoised = np.maximum(S - prop_decrease * noise_profile, 0)
    phase = np.angle(librosa.stft(y))
    Y = S_denoised * np.exp(1j * phase)
    y_out = librosa.istft(Y)
    return y_out.astype(np.float32)


def normalize_audio(y: np.ndarray, target_rms: float = 0.03) -> np.ndarray:
    rms = np.sqrt(np.mean(y ** 2) + 1e-8)
    if rms == 0:
        return y
    gain = target_rms / rms
    return np.clip(y * gain, -1.0, 1.0)


def add_white_noise(y: np.ndarray, snr_db: float = 20.0) -> np.ndarray:
    rms = np.sqrt(np.mean(y ** 2) + 1e-12)
    snr = 10 ** (snr_db / 20.0)
    noise_rms = rms / snr
    noise = np.random.normal(0.0, noise_rms, size=y.shape)
    return np.clip(y + noise, -1.0, 1.0)


def pitch_shift(y: np.ndarray, sample_rate: int, n_steps: float = 2.0) -> np.ndarray:
    return librosa.effects.pitch_shift(y, sr=sample_rate, n_steps=n_steps)


# -----------------------------
# Features
# -----------------------------

def extract_features(y: np.ndarray, sample_rate: int, n_mfcc: int = 20) -> Dict[str, np.ndarray]:
    mfcc = librosa.feature.mfcc(y=y, sr=sample_rate, n_mfcc=n_mfcc)
    zcr = librosa.feature.zero_crossing_rate(y)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sample_rate)
    chroma = librosa.feature.chroma_stft(y=y, sr=sample_rate)

    feats: Dict[str, np.ndarray] = {
        "mfcc_mean": mfcc.mean(axis=1),
        "mfcc_std": mfcc.std(axis=1),
        "zcr_mean": zcr.mean(axis=1),
        "zcr_std": zcr.std(axis=1),
        "centroid_mean": centroid.mean(axis=1),
        "centroid_std": centroid.std(axis=1),
        "chroma_mean": chroma.mean(axis=1),
        "chroma_std": chroma.std(axis=1),
    }
    return feats


def features_to_vector(feats: Dict[str, np.ndarray]) -> np.ndarray:
    parts = [feats[k].reshape(-1) for k in sorted(feats.keys())]
    return np.concatenate(parts, axis=0)


# -----------------------------
# Modeling
# -----------------------------

def build_pipelines() -> Dict[str, Pipeline]:
    scaler = StandardScaler()
    models = {
        "rf": RandomForestClassifier(),
        "svm": SVC(probability=True),
        "gb": GradientBoostingClassifier(),
    }
    return {name: Pipeline([("scaler", scaler), ("clf", clf)]) for name, clf in models.items()}


def get_param_grids() -> Dict[str, Dict[str, list]]:
    return {
        "rf": {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 10, 20]},
        "svm": {"clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", "auto"], "clf__kernel": ["rbf"]},
        "gb": {"clf__n_estimators": [200, 400], "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [2, 3]},
    }


def train_models(X: np.ndarray, y: np.ndarray, seed: int = 42) -> Dict[str, Tuple[Pipeline, float]]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pipes = build_pipelines()
    grids = get_param_grids()
    results: Dict[str, Tuple[Pipeline, float]] = {}
    for name, pipe in pipes.items():
        gs = GridSearchCV(pipe, grids[name], scoring="f1", cv=cv, n_jobs=-1, verbose=0)
        gs.fit(X, y)
        results[name] = (gs.best_estimator_, float(gs.best_score_))
    return results


# -----------------------------
# Evaluation and visualization
# -----------------------------

def evaluate_binary(model: Pipeline, X_test: np.ndarray, y_test: np.ndarray):
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        ranks = scores.argsort().argsort()
        y_proba = ranks / (len(scores) - 1 + 1e-12)
    else:
        y_proba = y_pred.astype(float)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    auc = float(roc_auc_score(y_test, y_proba))
    return acc, prec, rec, f1, cm, fpr, tpr, auc


def plot_feature_distributions(X: np.ndarray, y: np.ndarray, n_to_plot: int = 8) -> None:
    n = min(n_to_plot, X.shape[1])
    plt.figure(figsize=(14, 8))
    for i in range(n):
        plt.subplot(2, 4, i + 1)
        sns.kdeplot(x=X[y == 0, i], label="Healthy", fill=True)
        sns.kdeplot(x=X[y == 1, i], label="Diseased", fill=True)
        plt.title(f"f{i}")
        if i == 0:
            plt.legend()
    plt.tight_layout()
    plt.show()


def plot_model_scores(name_to_score: Dict[str, float]) -> None:
    names = list(name_to_score.keys())
    scores = [name_to_score[k] for k in names]
    plt.figure(figsize=(8, 4))
    sns.barplot(x=names, y=scores)
    plt.ylabel("CV F1 Score")
    plt.ylim(0, 1)
    plt.title("Classifier Comparison")
    plt.show()


def plot_confusion(cm: np.ndarray) -> None:
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Healthy", "Diseased"], yticklabels=["Healthy", "Diseased"]) 
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()


def plot_roc_curve(fpr: np.ndarray, tpr: np.ndarray, auc: float) -> None:
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()


def plot_waveform_and_mfcc(y: np.ndarray, sr: int, n_mfcc: int = 20) -> None:
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    ldisplay.waveshow(y, sr=sr)
    plt.title("Waveform")

    plt.subplot(1, 2, 2)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    ldisplay.specshow(mfcc, x_axis="time")
    plt.colorbar()
    plt.title("MFCC")
    plt.tight_layout()
    plt.show()


# -----------------------------
# Utilities
# -----------------------------

def discover_audio_files(root: Path) -> List[Tuple[Path, int]]:
    files: List[Tuple[Path, int]] = []
    for label in [0, 1]:
        d = root / str(label)
        if not d.exists():
            continue
        for ext in ("*.wav", "*.mp3"):
            for p in d.rglob(ext):
                files.append((p, label))
    return files


def synthesize_cough_like(sample_rate: int, duration: float, seed: int, diseased: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    # Base noise burst envelope to mimic cough
    env = np.exp(-5 * t) * (t < 0.8)
    # Healthier: higher dominant freq; Diseased: lower freq + more noise modulation
    freq = 1200 if not diseased else 600
    tone = np.sin(2 * np.pi * freq * t)
    mod = (1.0 + 0.3 * rng.standard_normal(size=t.shape)) if diseased else (1.0 + 0.1 * rng.standard_normal(size=t.shape))
    y = env * tone * mod
    # Add broadband noise
    noise_level = 0.15 if diseased else 0.08
    y = y + noise_level * rng.standard_normal(size=t.shape)
    # Clip and normalize
    y = y.astype(np.float32)
    y = y / (np.max(np.abs(y)) + 1e-8)
    return y


def maybe_create_synthetic_dataset(root: Path, sample_rate: int, seed: int) -> None:
    pairs = discover_audio_files(root)
    if pairs:
        return
    (root / "0").mkdir(parents=True, exist_ok=True)
    (root / "1").mkdir(parents=True, exist_ok=True)
    n_per_class = 24
    dur = 2.0
    for i in range(n_per_class):
        y0 = synthesize_cough_like(sample_rate, dur, seed + i, diseased=False)
        y1 = synthesize_cough_like(sample_rate, dur, seed + 1000 + i, diseased=True)
        sf.write(str(root / "0" / f"healthy_{i:03d}.wav"), y0, sample_rate)
        sf.write(str(root / "1" / f"diseased_{i:03d}.wav"), y1, sample_rate)
    logger.info("Created synthetic dataset with %d samples per class at %s", n_per_class, root)


# -----------------------------
# Main
# -----------------------------

def main():
    args = parse_args()
    setup_logging(args.work_dir)
    logger.info("Args: %s", args)

    if args.download:
        create_dataset_placeholders(args.data_dir)

    # Ensure we have data; if none, synthesize a small dataset for a full run
    maybe_create_synthetic_dataset(args.data_dir, args.sample_rate, args.seed)

    pairs = discover_audio_files(args.data_dir)
    if not pairs:
        logger.warning("No labeled audio found under %s. Expected subfolders '0' and '1' with audio.", args.data_dir)
        logger.warning("Place .wav or .mp3 files in data/0 (healthy) and data/1 (diseased) and rerun.")
        return

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    sample_vis = None

    for idx, (path, label) in enumerate(pairs):
        y, sr = load_audio(path, args.sample_rate)
        y = trim_silence(y)
        y = reduce_noise_simple(y)
        y = normalize_audio(y)

        feats = extract_features(y, sr)
        X_list.append(features_to_vector(feats))
        y_list.append(label)

        if args.augment:
            y_aug = add_white_noise(y)
            feats_aug = extract_features(y_aug, sr)
            X_list.append(features_to_vector(feats_aug))
            y_list.append(label)

        if sample_vis is None:
            sample_vis = (y, sr)

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=int)

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    val_size_adj = args.val_size / (1.0 - args.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adj, random_state=args.seed, stratify=y_temp
    )

    X_trainval = np.vstack([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])

    trained = train_models(X_trainval, y_trainval, seed=args.seed)
    name_to_score = {k: s for k, (m, s) in trained.items()}
    plot_model_scores(name_to_score)

    best_name = max(trained.keys(), key=lambda k: trained[k][1])
    best_model, best_cv = trained[best_name]
    logger.info("Best model: %s (CV F1=%.3f)", best_name, best_cv)

    acc, prec, rec, f1, cm, fpr, tpr, auc = evaluate_binary(best_model, X_test, y_test)
    logger.info("Test: acc=%.3f prec=%.3f rec=%.3f f1=%.3f auc=%.3f", acc, prec, rec, f1, auc)

    plot_feature_distributions(X_train, y_train)
    plot_confusion(cm)
    plot_roc_curve(fpr, tpr, auc)
    if sample_vis is not None:
        plot_waveform_and_mfcc(sample_vis[0], sample_vis[1])

    model_path = args.work_dir / "best_model.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)
    logger.info("Saved best model to %s", model_path)


if __name__ == "__main__":
    main()
