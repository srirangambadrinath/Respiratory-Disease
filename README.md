# Respiratory Disease Detection from Cough/Breath Audio

This project builds a modular ML pipeline to detect respiratory diseases (e.g., asthma, COPD, COVID-19) from cough and breath audio.

## Features
- Automatic dataset search and download (COUGHVID, Coswara, COVID-19 Sounds)
- Audio preprocessing: resampling, trimming, noise reduction, augmentation
- Feature extraction: MFCC, ZCR, Spectral Centroid, Chroma
- Models: Random Forest, SVM, Gradient Boosting with scaling & tuning
- Evaluation: accuracy, precision, recall, F1, confusion matrix, ROC/AUC
- Visualizations: feature distributions, model comparisons, confusion matrix, ROC, waveform & MFCC
- Save/load best model for inference

## Quickstart
```bash
# Create venv (Windows PowerShell)
python -m venv .venv
. .venv/Scripts/Activate.ps1

# Install requirements
pip install -r requirements.txt

# Run full pipeline
python -m src.main --data_dir data --work_dir runs/exp1 --download
```

## Project Structure
```
src/
  data/
    search_download.py
    dataset_registry.py
  audio/
    io.py
    preprocess.py
    augment.py
  features/
    extract.py
    cache.py
  models/
    train.py
    evaluate.py
    io.py
  viz/
    plots.py
  utils/
    config.py
    logging.py
  main.py
```

## Dataset Notes
- COUGHVID: requires Kaggle API or direct links; metadata includes labels.
- Coswara: hosted by IISc; includes multiple respiratory states.
- COVID-19 Sounds: requires signup; we try public mirrors when available.

If datasets aren't available locally, use `--download` to fetch public subsets.

## Reproducibility
- Seeds are set where applicable.
- Determinism can vary by library versions.

## Inference
```bash
python -m src.models.io --load runs/exp1/best_model.joblib --audio path/to/audio.wav
```
