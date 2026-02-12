from __future__ import annotations

from typing import Tuple

import librosa
import numpy as np


def trim_silence(y: np.ndarray, top_db: float = 20.0) -> np.ndarray:
    yt, _ = librosa.effects.trim(y, top_db=top_db)
    return yt


def reduce_noise_simple(y: np.ndarray, prop_decrease: float = 0.7) -> np.ndarray:
    # Spectral gating via librosa (simple): median filter on STFT magnitude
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


def pad_or_trim(y: np.ndarray, sr: int, duration: float = 5.0) -> np.ndarray:
    target_len = int(sr * duration)
    if len(y) > target_len:
        return y[:target_len]
    elif len(y) < target_len:
        return np.pad(y, (0, target_len - len(y)), "constant")
    return y
