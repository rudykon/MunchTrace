from __future__ import annotations

import pandas as pd


def align_timeline(
    df: pd.DataFrame,
    *,
    time_col: str,
    subject_col: str,
    long_gap_seconds: float,
) -> pd.DataFrame:
    out = df.sort_values([subject_col, time_col]).copy()
    out["is_long_gap"] = (
        out.groupby(subject_col, dropna=False)[time_col]
        .diff()
        .dt.total_seconds()
        .fillna(0.0)
        .gt(long_gap_seconds)
    )
    if "missing_mask" not in out.columns:
        out["missing_mask"] = 0
    out["missing_mask"] = out["missing_mask"].astype(int) | out["is_long_gap"].astype(int)
    return out
