from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class BaselineConfig:
    seed: int = 42
    time_col: str = "timestamp"
    subject_col: str = "subject_id"
    file_col: str = "file_id"
    label_col: str = "label"
    low_threshold: float = 0.35
    high_threshold: float = 0.65
    merge_gap_seconds: float = 2.0
    iou_threshold: float = 0.25
    matching_strategy: str = "greedy"
    feature_windows: tuple[int, ...] = (5, 15, 30)
    cv_folds: int = 3
    long_gap_seconds: float = 5.0


def load_config(path: str | Path) -> BaselineConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return BaselineConfig(**raw)
