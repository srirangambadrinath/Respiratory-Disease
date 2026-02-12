from __future__ import annotations

from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf


def load_audio(path: Path, sample_rate: int) -> Tuple[np.ndarray | None, int]:
    try:
        y, sr = librosa.load(str(path), sr=sample_rate, mono=True)
        return y, sr
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None, 0


def save_audio(path: Path, y: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sample_rate)
