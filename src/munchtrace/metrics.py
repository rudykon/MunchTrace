from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from munchtrace.events import Event


@dataclass
class EvalMetrics:
    event_f1: float
    precision: float
    recall: float
    matched_events: int
    start_mae_seconds: float | None
    end_mae_seconds: float | None
    iou_threshold: float
    matching_strategy: str

    def to_dict(self) -> dict:
        return asdict(self)


def _iou(a: Event, b: Event) -> float:
    inter = max(0.0, (min(a.end, b.end) - max(a.start, b.start)).total_seconds())
    union = max(a.end, b.end) - min(a.start, b.start)
    union_s = max(union.total_seconds(), 1e-9)
    return inter / union_s


def evaluate_events(
    pred: list[Event],
    truth: list[Event],
    *,
    iou_threshold: float,
    matching_strategy: str,
) -> EvalMetrics:
    if matching_strategy not in {"greedy"}:
        raise ValueError(f"Unsupported matching strategy: {matching_strategy}")
    used_truth: set[int] = set()
    matches: list[tuple[int, int]] = []
    for pi, pe in enumerate(pred):
        best_t = None
        best_iou = 0.0
        for ti, te in enumerate(truth):
            if ti in used_truth or pe.subject_id != te.subject_id:
                continue
            iou = _iou(pe, te)
            if iou > best_iou:
                best_iou = iou
                best_t = ti
        if best_t is not None and best_iou > iou_threshold:
            used_truth.add(best_t)
            matches.append((pi, best_t))

    tp = len(matches)
    fp = max(0, len(pred) - tp)
    fn = max(0, len(truth) - tp)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    if matches:
        start_mae = float(
            np.mean([abs((pred[pi].start - truth[ti].start).total_seconds()) for pi, ti in matches])
        )
        end_mae = float(np.mean([abs((pred[pi].end - truth[ti].end).total_seconds()) for pi, ti in matches]))
    else:
        start_mae = None
        end_mae = None
    return EvalMetrics(
        event_f1=f1,
        precision=precision,
        recall=recall,
        matched_events=tp,
        start_mae_seconds=start_mae,
        end_mae_seconds=end_mae,
        iou_threshold=iou_threshold,
        matching_strategy=matching_strategy,
    )
