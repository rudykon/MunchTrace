from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from munchtrace.config import BaselineConfig
from munchtrace.events import Event
from munchtrace.metrics import evaluate_events
from munchtrace.model import FrameClassifier
from munchtrace.postprocess import dual_threshold_candidates
from munchtrace.ppg import PPGQualityFusion


@dataclass
class TrainedBaseline:
    classifier: FrameClassifier
    config: BaselineConfig
    low_threshold: float
    high_threshold: float


def tune_dual_thresholds(
    df: pd.DataFrame,
    probs: np.ndarray,
    truth_events: list[Event],
    cfg: BaselineConfig,
) -> tuple[float, float]:
    best = (cfg.low_threshold, cfg.high_threshold)
    best_f1 = -1.0
    lows = np.linspace(0.2, 0.5, 4)
    highs = np.linspace(0.55, 0.8, 6)
    for low, high in itertools.product(lows, highs):
        if low >= high:
            continue
        pred = dual_threshold_candidates(
            df,
            probs,
            subject_col=cfg.subject_col,
            time_col=cfg.time_col,
            file_col=cfg.file_col,
            low=float(low),
            high=float(high),
            merge_gap_seconds=cfg.merge_gap_seconds,
        )
        m = evaluate_events(
            pred,
            truth_events,
            iou_threshold=cfg.iou_threshold,
            matching_strategy=cfg.matching_strategy,
        )
        if m.event_f1 > best_f1:
            best_f1 = m.event_f1
            best = (float(low), float(high))
    return best


def fit_oof_classifier(df: pd.DataFrame, feature_cols: list[str], cfg: BaselineConfig) -> tuple[FrameClassifier, np.ndarray]:
    groups = df[cfg.subject_col].astype(str).to_numpy()
    unique_subjects = np.unique(groups)
    if len(unique_subjects) < 2:
        raise ValueError("Need at least two subjects for grouped out-of-fold training.")
    n_splits = min(cfg.cv_folds, len(unique_subjects))
    gkf = GroupKFold(n_splits=n_splits)

    oof = np.zeros(len(df), dtype=float)
    for train_idx, valid_idx in gkf.split(df, df[cfg.label_col].astype(int), groups=groups):
        clf = FrameClassifier(feature_cols=feature_cols, seed=cfg.seed)
        clf.fit(df.iloc[train_idx], cfg.label_col)
        oof[valid_idx] = clf.predict_proba(df.iloc[valid_idx])

    final_clf = FrameClassifier(feature_cols=feature_cols, seed=cfg.seed)
    final_clf.fit(df, cfg.label_col)
    return final_clf, oof


def predict_events(df: pd.DataFrame, model: TrainedBaseline) -> list[Event]:
    probs = model.classifier.predict_proba(df)
    fused = PPGQualityFusion().apply(probs, df)
    return dual_threshold_candidates(
        df,
        fused,
        subject_col=model.config.subject_col,
        time_col=model.config.time_col,
        file_col=model.config.file_col,
        low=model.low_threshold,
        high=model.high_threshold,
        merge_gap_seconds=model.config.merge_gap_seconds,
    )
