from __future__ import annotations

import numpy as np
import librosa


def add_white_noise(y: np.ndarray, snr_db: float = 20.0) -> np.ndarray:
    rms = np.sqrt(np.mean(y ** 2) + 1e-12)
    snr = 10 ** (snr_db / 20.0)
    noise_rms = rms / snr
    noise = np.random.normal(0.0, noise_rms, size=y.shape)
    return np.clip(y + noise, -1.0, 1.0)


def pitch_shift(y: np.ndarray, sample_rate: int, n_steps: float = 2.0) -> np.ndarray:
    return librosa.effects.pitch_shift(y, sr=sample_rate, n_steps=n_steps)


def time_stretch(y: np.ndarray, rate: float = 1.1) -> np.ndarray:
    return librosa.effects.time_stretch(y, rate=rate)
