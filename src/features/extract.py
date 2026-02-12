from __future__ import annotations

from pathlib import Path
from typing import Dict

import librosa
import numpy as np


def extract_features(y: np.ndarray, sample_rate: int, n_mfcc: int = 20) -> Dict[str, np.ndarray]:
    # MFCCs
    mfcc = librosa.feature.mfcc(y=y, sr=sample_rate, n_mfcc=n_mfcc)
    mfcc_mean = mfcc.mean(axis=1)
    mfcc_std = mfcc.std(axis=1)

    # Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_mean = zcr.mean(axis=1)
    zcr_std = zcr.std(axis=1)

    # Spectral Centroid
    centroid = librosa.feature.spectral_centroid(y=y, sr=sample_rate)
    centroid_mean = centroid.mean(axis=1)
    centroid_std = centroid.std(axis=1)

    # Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sample_rate)
    chroma_mean = chroma.mean(axis=1)
    chroma_std = chroma.std(axis=1)

    return {
        "mfcc_mean": mfcc_mean,
        "mfcc_std": mfcc_std,
        "zcr_mean": zcr_mean,
        "zcr_std": zcr_std,
        "centroid_mean": centroid_mean,
        "centroid_std": centroid_std,
        "chroma_mean": chroma_mean,
        "chroma_std": chroma_std,
    }


def features_to_vector(feats: Dict[str, np.ndarray]) -> np.ndarray:
    parts = []
    for key in sorted(feats.keys()):
        val = feats[key]
        parts.append(val.reshape(-1))
    return np.concatenate(parts, axis=0)
