from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# Setup simple logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Import project modules
# Allow imports from current directory
sys.path.append(str(Path(__file__).parent.parent))

from src.data.dummy import generate_dummy_audio
from src.audio.io import load_audio
from src.audio.preprocess import trim_silence, reduce_noise_simple, normalize_audio, pad_or_trim
from src.features.extract import extract_features, features_to_vector
from src.models.train import train_models, select_best
from src.models.evaluate import evaluate_multiclass
from src.models.io import save_model
from src.viz.plots import (
    plot_feature_distributions,
    plot_model_scores,
    plot_confusion_matrix,
    plot_roc,
    plot_waveform_and_mfcc,
    save_plot,
)

# Constants
CLASSES = ["asthma", "copd", "covid", "healthy"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
SAMPLE_RATE = 22050
DURATION = 5.0
DATA_DIR = Path("data")
PLOTS_DIR = Path("plots")
MODELS_DIR = Path("models")


def load_dataset() -> Tuple[List[Path], List[int]]:
    """Discover audio files and map to class indices."""
    files = []
    labels = []
    
    # Check if ALL required class folders exist and have files
    missing_classes = []
    for cls in CLASSES:
        cls_dir = DATA_DIR / cls
        if not cls_dir.exists() or not any(cls_dir.iterdir()):
             missing_classes.append(cls)
             
    if missing_classes:
        logger.warning(f"Missing classes {missing_classes} in {DATA_DIR}. Generating DUMMY data for them.")
        generate_dummy_audio(DATA_DIR, labels=missing_classes, samples_per_class=10, duration=DURATION, sr=SAMPLE_RATE)
        
    for label_str, idx in CLASS_TO_IDX.items():
        class_dir = DATA_DIR / label_str
        if not class_dir.exists():
            # Try numeric folders if string folders don't exist, though requirements say normalize labels
            # Fallback to recursively searching EVERYTHING and guessing based on parent name?
            # For strictness, let's just log warning.
             logger.warning(f"Class directory {class_dir} not found.")
             continue
             
        for p in class_dir.rglob("*"):
            if p.suffix.lower() in [".wav", ".mp3", ".flac"]:
                files.append(p)
                labels.append(idx)
                
    return files, labels


def main():
    logger.info("Step 1: Environment & Config")
    logger.info(f"Classes: {CLASSES}")
    
    # Step 2: Dataset
    logger.info("Step 2: Loading Dataset...")
    files, labels = load_dataset()
    logger.info(f"Found {len(files)} audio files.")
    
    if len(files) == 0:
        logger.error("No audio files found even after dummy generation attempt. Exiting.")
        return

    # Step 3 & 4: Preprocessing & Feature Extraction
    logger.info("Step 3 & 4: Preprocessing & Feature Extraction...")
    X_list = []
    y_list = []
    
    sample_vis = None
    
    for path, label in tqdm(zip(files, labels), total=len(files), desc="Processing"):
        y, sr = load_audio(path, SAMPLE_RATE)
        if y is None:
            continue
            
        # Processing chain
        y = trim_silence(y)
        y = normalize_audio(y)
        y = pad_or_trim(y, sr, duration=DURATION)
        # Optional: Noise reduction (can be slow or destructive, keep simple)
        # y = reduce_noise_simple(y) 
        
        # Save one sample for visualization
        if sample_vis is None:
            sample_vis = (y, sr)
            
        feats = extract_features(y, sr)
        vec = features_to_vector(feats)
        
        X_list.append(vec)
        y_list.append(label)
        
    X = np.array(X_list)
    y = np.array(y_list)
    
    logger.info(f"Feature Matrix Shape: {X.shape}")
    
    # Step 5: Data Split
    logger.info("Step 5: Train/Test Split...")
    # Stratify if possible, else random
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
    except ValueError:
        logger.warning("Stratified split failed (likely too few samples). Using random split.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
    # Step 6: Training
    logger.info("Step 6: Model Training...")
    trained_models = train_models(X_train, y_train, seed=42)
    best_model = select_best(trained_models)
    logger.info(f"Best Model: {best_model.name} (CV F1: {best_model.best_score:.4f})")
    
    MODELS_DIR.mkdir(exist_ok=True)
    save_model(MODELS_DIR / "best_model.pkl", best_model.pipeline)
    
    # Step 7: Evaluation
    logger.info("Step 7: Evaluation...")
    res = evaluate_multiclass(best_model.pipeline, X_test, y_test, classes=list(CLASS_TO_IDX.values()))
    
    logger.info("="*30)
    logger.info(f"FINAL METRICS ({best_model.name})")
    logger.info(f"Accuracy:  {res.accuracy:.4f}")
    logger.info(f"Precision: {res.precision:.4f}")
    logger.info(f"Recall:    {res.recall:.4f}")
    logger.info(f"F1 Score:  {res.f1:.4f}")
    logger.info(f"AUC (OvR): {res.auc:.4f}")
    logger.info("="*30)
    
    # Step 8: Visualization
    logger.info("Step 8: Generating Plots...")
    PLOTS_DIR.mkdir(exist_ok=True)
    
    plot_feature_distributions(X_train, y_train, [f"Feat_{i}" for i in range(X.shape[1])], CLASSES, PLOTS_DIR)
    plot_model_scores({k: tm.best_score for k, tm in trained_models.items()}, PLOTS_DIR)
    plot_confusion_matrix(res.confusion, CLASSES, PLOTS_DIR)
    plot_roc(res.fpr, res.tpr, res.auc, CLASSES, PLOTS_DIR, res.n_classes)
    
    if sample_vis:
        plot_waveform_and_mfcc(sample_vis[0], sample_vis[1], PLOTS_DIR)
        
    logger.info(f"Plots saved to {PLOTS_DIR.absolute()}")
    logger.info("PROJECT RUNS SUCCESSFULLY")


if __name__ == "__main__":
    main()
