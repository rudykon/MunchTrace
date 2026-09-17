from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Event:
    subject_id: str
    start: pd.Timestamp
    end: pd.Timestamp
    start_file: str | None = None
    end_file: str | None = None
    score: float | None = None


def labels_to_events(
    df: pd.DataFrame,
    *,
    subject_col: str,
    time_col: str,
    label_col: str,
    file_col: str,
) -> list[Event]:
    events: list[Event] = []
    for sid, sdf in df.groupby(subject_col, dropna=False):
        sdf = sdf.sort_values(time_col)
        on = sdf[label_col].astype(int).to_numpy()
        starts = []
        ends = []
        prev = 0
        for i, v in enumerate(on):
            if v == 1 and prev == 0:
                starts.append(i)
            if v == 0 and prev == 1:
                ends.append(i - 1)
            prev = v
        if len(starts) > len(ends):
            ends.append(len(on) - 1)
        for s, e in zip(starts, ends):
            events.append(
                Event(
                    subject_id=str(sid),
                    start=sdf.iloc[s][time_col],
                    end=sdf.iloc[e][time_col],
                    start_file=str(sdf.iloc[s][file_col]) if file_col in sdf.columns else None,
                    end_file=str(sdf.iloc[e][file_col]) if file_col in sdf.columns else None,
                )
            )
    return events


def events_to_df(events: list[Event]) -> pd.DataFrame:
    rows = []
    for e in events:
        rows.append(
            {
                "subject_id": e.subject_id,
                "start_time": e.start.isoformat(),
                "end_time": e.end.isoformat(),
                "start_file": e.start_file,
                "end_file": e.end_file,
                "score": e.score,
            }
        )
    return pd.DataFrame(rows)


def df_to_events(df: pd.DataFrame) -> list[Event]:
    out: list[Event] = []
    for _, r in df.iterrows():
        out.append(
            Event(
                subject_id=str(r["subject_id"]),
                start=pd.to_datetime(r["start_time"], utc=True),
                end=pd.to_datetime(r["end_time"], utc=True),
                start_file=r.get("start_file"),
                end_file=r.get("end_file"),
                score=float(r["score"]) if "score" in r and pd.notna(r["score"]) else None,
            )
        )
    return out
