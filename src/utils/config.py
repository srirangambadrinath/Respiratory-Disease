from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Args:
    data_dir: Path
    work_dir: Path
    download: bool
    sample_rate: int
    seed: int
    test_size: float
    val_size: float
    augment: bool


def parse_args() -> Args:
    parser = argparse.ArgumentParser(description="Respiratory disease detection pipeline")
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--work_dir", type=Path, default=Path("runs/exp1"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()
    return Args(
        data_dir=args.data_dir,
        work_dir=args.work_dir,
        download=args.download,
        sample_rate=args.sample_rate,
        seed=args.seed,
        test_size=args.test_size,
        val_size=args.val_size,
        augment=args.augment,
    )
