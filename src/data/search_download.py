from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import requests
from tqdm import tqdm

from .dataset_registry import DATASETS, DatasetInfo

logger = logging.getLogger(__name__)


def list_available_datasets() -> List[str]:
    return list(DATASETS.keys())


def ensure_dataset(data_root: Path, name: str) -> Path:
    data_root.mkdir(parents=True, exist_ok=True)
    ds: DatasetInfo = DATASETS[name]
    target_dir = data_root / name
    if target_dir.exists() and any(target_dir.iterdir()):
        logger.info("Dataset %s already present at %s", name, target_dir)
        return target_dir

    if not ds.downloadable:
        logger.warning("Dataset %s marked as not directly downloadable. Please obtain manually from %s", name, ds.homepage)
        target_dir.mkdir(exist_ok=True)
        return target_dir

    logger.info("Attempting to download %s from %s", name, ds.homepage)
    target_dir.mkdir(exist_ok=True)
    # Placeholder: in practice implement per-dataset logic, mirrors or API
    # Here we just create a placeholder file to indicate where to place data
    placeholder = target_dir / "README_PLACEHOLDER.txt"
    placeholder.write_text(
        f"This is a placeholder for dataset {name}.\n"
        f"Visit: {ds.homepage}\n"
        f"Notes: {ds.notes}\n"
    )
    return target_dir


def autodiscover_or_download(data_root: Path, prefer: List[str] | None = None) -> Dict[str, Path]:
    present: Dict[str, Path] = {}
    candidates = prefer or list_available_datasets()
    for name in candidates:
        try:
            path = ensure_dataset(data_root, name)
            present[name] = path
        except Exception as exc:
            logger.exception("Failed to prepare dataset %s: %s", name, exc)
    return present
