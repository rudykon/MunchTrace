from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class AuditResult:
    row_count: int
    missing_mask_present: bool
    notes: list[str]


def load_timeline_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="raise")
    return df


def audit_data(
    df: pd.DataFrame,
    *,
    time_col: str,
    subject_col: str,
    file_col: str,
    label_col: str | None = None,
) -> AuditResult:
    required = {time_col, subject_col}
    if file_col in df.columns:
        required.add(file_col)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if label_col and label_col not in df.columns:
        raise ValueError(f"Missing label column: {label_col}")

    notes: list[str] = []
    sort_cols = [c for c in [subject_col, file_col, time_col] if c in df.columns]
    sorted_df = df.sort_values(sort_cols).copy()
    grp_cols = [c for c in [subject_col, file_col] if c in df.columns]
    if grp_cols:
        is_mono = sorted_df.groupby(grp_cols, dropna=False)[time_col].apply(lambda x: x.is_monotonic_increasing)
        if not is_mono.all():
            raise ValueError("Timestamps must be monotonically increasing within groups.")
    notes.append(f"audited_rows={len(df)}")
    return AuditResult(
        row_count=len(df),
        missing_mask_present="missing_mask" in df.columns,
        notes=notes,
    )
