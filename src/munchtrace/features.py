from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_SENSOR_COLS = [
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "ppg",
]


def _available_sensor_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in DEFAULT_SENSOR_COLS if c in df.columns]


def make_multiscale_features(
    df: pd.DataFrame,
    *,
    subject_col: str,
    windows: tuple[int, ...],
) -> tuple[pd.DataFrame, list[str]]:
    sensors = _available_sensor_cols(df)
    if not sensors:
        raise ValueError("No supported sensor columns found.")

    out = df.copy()
    feature_cols: list[str] = []
    for sensor in sensors:
        out[f"{sensor}_abs"] = np.abs(out[sensor].astype(float))
        feature_cols.append(f"{sensor}_abs")
        for w in windows:
            grp = out.groupby(subject_col, dropna=False)[sensor]
            mean_col = f"{sensor}_mean_w{w}"
            std_col = f"{sensor}_std_w{w}"
            out[mean_col] = grp.transform(lambda x: x.rolling(w, min_periods=1).mean())
            out[std_col] = grp.transform(lambda x: x.rolling(w, min_periods=1).std().fillna(0.0))
            feature_cols.extend([mean_col, std_col])
    if "missing_mask" in out.columns:
        out["missing_mask"] = out["missing_mask"].astype(float)
        feature_cols.append("missing_mask")
    return out, feature_cols
