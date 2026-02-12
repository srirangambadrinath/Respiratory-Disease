from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import librosa
import librosa.display as ldisplay
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)

def save_plot(filename: str, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved plot: {path}")

def plot_feature_distributions(
    X: np.ndarray, 
    y: np.ndarray, 
    feature_names: List[str], 
    class_labels: List[str],
    output_dir: Path
) -> None:
    # Plot first few features
    num_feats = min(6, X.shape[1])
    plt.figure(figsize=(15, 10))
    
    for i in range(num_feats):
        plt.subplot(2, 3, i + 1)
        for cls_idx, cls_name in enumerate(class_labels):
            sns.kdeplot(x=X[y == cls_idx, i], label=cls_name, fill=True, warn_singular=False)
            
        plt.title(feature_names[i] if i < len(feature_names) else f"f{i}")
        if i == 0:
            plt.legend()
            
    plt.tight_layout()
    save_plot("feature_distribution.png", output_dir)


def plot_model_scores(name_to_score: Dict[str, float], output_dir: Path) -> None:
    names = list(name_to_score.keys())
    scores = [name_to_score[k] for k in names]
    
    plt.figure(figsize=(8, 6))
    sns.barplot(x=names, y=scores, hue=names, palette="viridis", legend=False)
    plt.ylabel("CV F1 Score")
    plt.ylim(0, 1.05)
    plt.title("Classifier Comparison")
    
    for i, v in enumerate(scores):
        plt.text(i, v + 0.01, f"{v:.3f}", ha='center', va='bottom')
        
    save_plot("model_comparison.png", output_dir)


def plot_confusion_matrix(cm: np.ndarray, labels: List[str], output_dir: Path) -> None:
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    save_plot("confusion_matrix.png", output_dir)


def plot_roc(fpr: Dict[int, np.ndarray], tpr: Dict[int, np.ndarray], auc: float, labels: List[str], output_dir: Path, n_classes: int) -> None:
    plt.figure(figsize=(8, 6))
    
    if n_classes == 2:
         plt.plot(fpr[0], tpr[0], label=f"ROC Curve (AUC = {auc:.3f})")
    else:
        for i in range(n_classes):
            plt.plot(fpr[i], tpr[i], label=f"{labels[i]} (AUC included in avg)")
        plt.title(f"One-vs-Rest ROC (Weighted AUC={auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    save_plot("roc_curve.png", output_dir)


def plot_waveform_and_mfcc(y: np.ndarray, sr: int, output_dir: Path, n_mfcc: int = 13) -> None:
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    ldisplay.waveshow(y, sr=sr)
    plt.title("Waveform (Sample)")

    plt.subplot(2, 1, 2)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    ldisplay.specshow(mfcc, x_axis="time", sr=sr)
    plt.colorbar(format="%+2.0f dB")
    plt.title("MFCC (Sample)")
    
    plt.tight_layout()
    save_plot("mfcc_spectrogram.png", output_dir)
    
    # Also save waveform separately if requested by user list, but spec + wave combo is better.
    # User asked for "Example waveform plot" AND "Example MFCC spectrogram".
    # I'll force a separate save just to match the checklist exactly if needed.
    
    plt.figure(figsize=(10, 4))
    ldisplay.waveshow(y, sr=sr)
    plt.title("Waveform")
    save_plot("waveform.png", output_dir)
