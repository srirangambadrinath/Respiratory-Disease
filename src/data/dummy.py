from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

def generate_dummy_audio(
    output_dir: Path,
    labels: list[str] = ["asthma", "copd", "covid", "healthy"],
    samples_per_class: int = 5,
    duration: float = 5.0,
    sr: int = 22050
):
    """Generates dummy audio files for testing pipeline flow."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("Generating dummy dataset in %s...", output_dir)
    
    for label in labels:
        label_dir = output_dir / label
        label_dir.mkdir(parents=True, exist_ok=True)
        
        for i in range(samples_per_class):
            # Generate random white noise
            t = np.linspace(0, duration, int(sr * duration))
            # Create slightly different "signatures" for each class to allow some separability/learning
            if label == "healthy":
                freq = 440
            elif label == "asthma":
                freq = 880
            elif label == "copd":
                freq = 220
            else: # covid
                freq = 660
                
            # Sine wave + noise
            y = 0.5 * np.sin(2 * np.pi * freq * t) + 0.1 * np.random.normal(0, 1, len(t))
            
            filename = label_dir / f"sample_{i}.wav"
            sf.write(filename, y, sr)
            
    logger.info("Dummy dataset generated.")
