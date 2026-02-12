from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

from ..audio.io import load_audio
from ..audio.preprocess import trim_silence, normalize_audio, reduce_noise_simple
from ..features.extract import extract_features, features_to_vector


def save_model(path: Path, model) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path):
    return joblib.load(path)


def infer(model_path: Path, audio_path: Path, sample_rate: int = 16000) -> float:
    model = load_model(model_path)
    y, sr = load_audio(audio_path, sample_rate)
    y = trim_silence(y)
    y = reduce_noise_simple(y)
    y = normalize_audio(y)
    feats = extract_features(y, sr)
    x = features_to_vector(feats).reshape(1, -1)
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(x)[0, 1])
    else:
        proba = float(model.decision_function(x))
    return proba


def main():
    parser = argparse.ArgumentParser(description="Model IO and inference")
    parser.add_argument("--load", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--sample_rate", type=int, default=16000)
    args = parser.parse_args()
    p = infer(args.load, args.audio, args.sample_rate)
    print(f"Predicted positive class probability/score: {p:.4f}")


if __name__ == "__main__":
    main()
