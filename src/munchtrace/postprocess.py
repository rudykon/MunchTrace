from __future__ import annotations

import numpy as np
import pandas as pd

from munchtrace.events import Event


def dual_threshold_candidates(
    df: pd.DataFrame,
    probs: np.ndarray,
    *,
    subject_col: str,
    time_col: str,
    file_col: str,
    low: float,
    high: float,
    merge_gap_seconds: float,
) -> list[Event]:
    candidates: list[Event] = []
    work = df.copy()
    work["prob"] = probs
    for sid, sdf in work.groupby(subject_col, dropna=False):
        sdf = sdf.sort_values(time_col).reset_index(drop=True)
        p = sdf["prob"].to_numpy()
        i = 0
        local: list[Event] = []
        while i < len(p):
            if p[i] >= high:
                s = i
                while s > 0 and p[s - 1] >= low:
                    s -= 1
                e = i
                while e + 1 < len(p) and p[e + 1] >= low:
                    e += 1
                seg = sdf.iloc[s : e + 1]
                local.append(
                    Event(
                        subject_id=str(sid),
                        start=seg.iloc[0][time_col],
                        end=seg.iloc[-1][time_col],
                        start_file=str(seg.iloc[0][file_col]) if file_col in seg.columns else None,
                        end_file=str(seg.iloc[-1][file_col]) if file_col in seg.columns else None,
                        score=float(seg["prob"].max()),
                    )
                )
                i = e + 1
            else:
                i += 1
        candidates.extend(_merge_nearby(local, merge_gap_seconds))
    return candidates


def _merge_nearby(events: list[Event], gap_seconds: float) -> list[Event]:
    if not events:
        return []
    events = sorted(events, key=lambda x: x.start)
    merged: list[Event] = [events[0]]
    for e in events[1:]:
        last = merged[-1]
        if (e.start - last.end).total_seconds() <= gap_seconds:
            merged[-1] = Event(
                subject_id=last.subject_id,
                start=last.start,
                end=max(last.end, e.end),
                start_file=last.start_file,
                end_file=e.end_file,
                score=max(last.score or 0.0, e.score or 0.0),
            )
        else:
            merged.append(e)
    return merged
