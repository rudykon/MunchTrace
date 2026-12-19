"""Score a completed event list without importing the model or its training data."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

CSV_HEADER = ["externalid", "beforeTime", "afterTime"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timestamp(raw):
    if isinstance(raw, bool) or not isinstance(raw, (int, str)):
        raise ValueError("A timestamp must be an integer or its decimal spelling.")
    txt = str(raw)
    if not txt or not txt.isascii() or not txt.isdigit() or len(txt) > 18:
        raise ValueError("Invalid nonnegative Unix millisecond timestamp.")
    return int(txt)


def load_events(path):
    events = []
    from_csv = path.suffix.lower() == ".csv"
    if not from_csv and path.suffix.lower() != ".jsonl":
        raise ValueError(f"Expected a JSONL event list or competition CSV: {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        if from_csv:
            reader = csv.reader(f)
            if next(reader, None) != CSV_HEADER:
                raise ValueError("CSV header must be externalid,beforeTime,afterTime.")
        else:
            reader = (json.loads(line) for line in f if line.strip())
        for row in reader:
            if from_csv:
                if len(row) != 3:
                    raise ValueError("The competition CSV requires exactly three columns.")
                s, a, b = row
                if not s or s != "".join(s.split()).upper() or "," in s or "\x00" in s:
                    raise ValueError("CSV externalid must be a canonical organizer identifier.")
                if any(len(v) != 13 or v[0] == "0" for v in [a, b]):
                    raise ValueError("Competition timestamps must be 13-digit Unix milliseconds.")
            else:
                s, a, b = row["externalid"], row["start_ms"], row["end_ms"]
            a, b = timestamp(a), timestamp(b)
            if not isinstance(s, str) or b <= a:
                raise ValueError("Events require a string record ID and a positive duration.")
            events.append((s, a, b))
    return events


def group_events(rows):
    out = defaultdict(list)
    for sid, a, b in rows:
        out[sid].append((a, b))
    return out


def two_counts(gold, pred):
    # The first implementation picks the highest total IoU among maximum-cardinality matches.
    a = np.asarray(gold, dtype=np.int64)
    b = np.asarray(pred, dtype=np.int64)
    left = np.maximum(a[:, None, 0], b[:, 0])
    right = np.minimum(a[:, None, 1], b[:, 1])
    overlap = np.maximum(0, right - left)
    union = (a[:, 1] - a[:, 0])[:, None] + (b[:, 1] - b[:, 0]) - overlap
    iou = overlap / union
    # The exact inequality avoids a rounding difference at the strict boundary.
    allowed = 4 * overlap > union
    weighted = allowed * (1 + min(iou.shape) + iou)
    r, c = linear_sum_assignment(weighted, maximize=True)
    first = int(allowed[r, c].sum())
    # Independently build sparse edges using scalar integer arithmetic. No score or tie-break weights.
    row = []
    col = []
    for i, (lo, hi) in enumerate(gold):
        for j, (x, y) in enumerate(pred):
            inter = max(0, min(hi, y) - max(lo, x))
            total = (hi - lo) + (y - x) - inter
            if 4 * inter > total:
                row.append(i)
                col.append(j)
    edges = csr_matrix((np.ones(len(row), dtype=bool), (row, col)), shape=(len(gold), len(pred)))
    second = int(np.sum(maximum_bipartite_matching(edges, perm_type="column") >= 0))
    if first != second:
        raise RuntimeError(f"Independent event matchers disagree: {first} vs {second}.")
    return first, second


def evaluate(truth, predicted):
    a, b = group_events(truth), group_events(predicted)
    tp = 0
    verify = 0
    for sid in a.keys() & b.keys():
        n, m = two_counts(a[sid], b[sid])
        tp += n
        verify += m
    ng, npred = len(truth), len(predicted)
    return dict(
        truth=ng,
        predicted=npred,
        tp=tp,
        fp=npred - tp,
        fn=ng - tp,
        precision=tp / npred if npred else 0.0,
        recall=tp / ng if ng else 0.0,
        f1=2 * tp / (ng + npred) if ng + npred else 0.0,
        subjects_with_truth=len(a),
        subjects_with_predictions=len(b),
        strict_iou_threshold=0.25,
        matching="within_exact_record_maximum_cardinality",
        independent_matchers_agree=tp == verify,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", required=True, type=Path)
    p.add_argument("--truth", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if a.output.resolve() in {a.predictions.resolve(), a.truth.resolve()}:
        p.error("Choose an output file distinct from the two inputs.")
    result = evaluate(load_events(a.truth), load_events(a.predictions))
    result.update(prediction_sha256=digest(a.predictions), truth_sha256=digest(a.truth))
    txt = json.dumps(result, indent=2) + "\n"
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(txt, encoding="utf-8")
    print(txt, end="")


if __name__ == "__main__":
    main()
