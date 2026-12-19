"""Rebuild the three input tables from wearable observations and frozen upstream detector outputs."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from . import signal_math as math

MS = 60000
DAY = 86400000
GROUPS = (
    (145, 153, 154),
    (155, 156, 158, 161),
    (159, 163, 169),
    (164, 168, 170),
    (179, 183, 187, 189, 199),
    (177, 180, 181, 185, 193),
    (178, 186, 190, 191, 195),
    (182, 184, 188, 201),
)
VERSIONS = sorted({v for group in GROUPS for v in group})
CLASSES = "ABCDEFGHIJKLMOPQRS"


def numpy_dict(path, fields):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in fields}


def banks(path):
    values = defaultdict(list)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        values[r["detector"], r["externalid"]].append((r["start_ms"], r["end_ms"]))
    return {k: np.asarray(a, dtype=np.int64) for k, a in values.items()}


def version_geometry(sid, events):
    empty = np.empty((0, 2), dtype=np.int64)
    library = {v: events.get((v, sid), empty) for v in VERSIONS}
    anchors = events.get((173, sid), empty)
    all_boxes = [r for r in library.values() if len(r)]
    if not all_boxes:
        return []
    boxes = np.unique(np.vstack([anchors, *all_boxes]), axis=0)
    scores = np.column_stack(
        [math.iou(boxes, r).max(1) if len(r) else np.zeros(len(boxes)) for r in library.values()]
    )
    families = np.column_stack(
        [scores[:, [VERSIONS.index(v) for v in group]].mean(1) for group in GROUPS]
    )
    centers = boxes.mean(1)
    old = math.iou(boxes, anchors).max(1) > 0.999999 if len(anchors) else np.zeros(len(boxes), bool)
    mask = np.ones(len(boxes), bool)
    rows = []
    for j in np.argsort(-(old.astype(float) * 10 + families.mean(1)), kind="stable"):
        if not mask[j]:
            continue
        near = mask & (
            (math.iou(boxes[j : j + 1], boxes)[0] > 0.12) | (abs(centers - centers[j]) < 7 * MS)
        )
        near &= (~old) | (np.arange(len(boxes)) == j)
        mask[near] = False
        subset, fam = boxes[near], families[near]
        alt = subset[fam.mean(1).argmax()]
        box = boxes[j] if old[j] else alt
        phase = 2 * np.pi * ((centers[j] / DAY + 8 / 24) % 1)
        close = abs(centers - centers[j]) < 180 * MS
        geom = np.r_[
            families[j],
            fam.max(0),
            np.sin(phase),
            np.cos(phase),
            np.log1p(len(subset)),
            np.log1p((boxes[j, 1] - boxes[j, 0]) / MS),
            np.std(subset.mean(1)) / MS,
            math.iou(box[None], alt[None])[0, 0],
            np.log1p(old[close].sum()),
            float(old[j]),
        ]
        rows.append((sid, box, old[j], geom))
    return rows


def expansion_geometry(sid, boxes, anchors, events):
    votes = {}
    for v in VERSIONS:
        source = events.get((v, sid))
        votes[v] = math.iou(boxes, source).max(1) if source is not None else np.zeros(len(boxes))
    family = np.column_stack([np.mean([votes[v] for v in g], 0) for g in GROUPS])
    mid = boxes.mean(1)
    phase = (mid / DAY + 8 / 24) * 2 * np.pi
    nearby = (
        (abs(mid[:, None] - anchors.mean(1)) < 180 * MS).sum(1)
        if len(anchors)
        else np.zeros(len(boxes))
    )
    return np.c_[
        family,
        family,
        np.sin(phase),
        np.cos(phase),
        np.full(len(boxes), np.log(2)),
        np.log1p(np.diff(boxes, axis=1).ravel() / MS),
        np.zeros(len(boxes)),
        np.ones(len(boxes)),
        np.log1p(nearby),
        np.zeros(len(boxes)),
    ]


def measure(sensor, optical, wrist, boxes, device):
    t = sensor["times"] + 5000
    for clock in (
        optical["times"] + 5000,
        wrist["bilateral_t"],
        wrist["activity_t"] + 5000,
        wrist["meal_t"] + 5000,
    ):
        np.testing.assert_array_equal(t, clock)
    pp = optical["x"]
    z, avail, _ = math.series(
        t, pp, sensor["raw"][:, [3, 7, 11, 15, 22, 26, 30, 34, 16, 35]], device
    )
    left, right = boxes.T
    a = wrist["activity_p"].astype("f")
    food = a[:, [CLASSES.index(c) for c in "HIJL"]].sum(1)
    walk = a[:, [CLASSES.index(c) for c in "ABC"]].sum(1)
    movement = np.column_stack([wrist["bilateral_p"][:, 3], wrist["meal_p"][:, 0], food, walk])
    valid = np.column_stack(
        [
            wrist["bilateral_valid"],
            wrist["meal_valid"],
            wrist["activity_valid"],
            wrist["activity_valid"],
        ]
    )
    m = lambda l, h: math.summary(t, movement, valid, l, h)[0]
    inside = m(left, right)
    delta = inside - (m(left - 10 * MS, left) + m(right, right + 10 * MS)) / 2
    cols = [1, 6, 7]
    op = lambda l, h: math.summary(t, z[:, cols], avail[:, cols], l, h)
    ref, q0 = op(left - 30 * MS, left - 5 * MS)
    after, q1 = op(right + 3 * MS, right + 25 * MS)
    during, q2 = op(left, right)
    rise = np.where(np.minimum(q0, q1) > 0.12, after - ref, 0)
    change = np.where(np.minimum(q0, q2) > 0.12, during - ref, 0)
    physical = np.column_stack(
        [inside, delta[:, :3], rise[:, 0], rise[:, 1:].mean(1), change[:, 0], change[:, 1:].mean(1)]
    ).astype("f")
    flags = np.column_stack([(sensor["coverage"][:, :2] > 0).any(1), pp[:, :2]])
    acc = np.r_[np.zeros((1, 3)), np.cumsum(flags, axis=0)]
    visible = []
    for lo, hi in ((left - 15 * MS, left), (left, right), (right, right + 25 * MS)):
        count = acc[np.searchsorted(t, hi)] - acc[np.searchsorted(t, lo)]
        visible.append((count / ((hi - lo)[:, None] / 10000).clip(1)).clip(0, 1))
    coverage = np.stack(visible, axis=2).reshape(len(boxes), 9)
    rank = np.zeros_like(movement)
    for j in range(4):
        keep = valid[:, j]
        if keep.any():
            rank[keep, j] = rankdata(movement[keep, j]) / keep.sum()
    avg = lambda l, h: math.averages(t, rank, valid, l, h)
    mid = boxes.mean(1)
    inside = avg(left, right)
    flank = 0.5 * (avg(left - 10 * MS, left) + avg(right, right + 10 * MS))
    phase = 2 * np.pi * mid / DAY
    x41 = np.c_[
        np.log((right - left) / MS / 16),
        np.sin(phase),
        np.cos(phase),
        np.sin(2 * phase),
        np.cos(2 * phase),
        np.sin(3 * phase),
        np.cos(3 * phase),
        physical,
        coverage,
        inside,
        inside - flank,
        avg(mid, right) - avg(left, mid),
        inside[:, 0] * inside[:, 1],
        inside[:, 2] * inside[:, 1],
    ]
    return np.c_[physical, coverage], x41


def dense_summary(dense, events, boxes):
    t = dense["t"]
    x = dense["values"].mean(0)
    et = events["t"]
    raw = np.column_stack([events["mlp"], events["cat"]])
    ix = np.searchsorted(et, t, side="right").clip(1, len(et)) - 1
    aux = raw[ix].copy()
    aux[np.abs(t - et[ix]) > 40000] = 0
    sig = np.column_stack([x, aux]).clip(0, 1)
    rank = np.column_stack([rankdata(col) / len(col) for col in sig.T])
    all_values = np.c_[sig, rank > 0.94]
    sums = np.r_[np.zeros((1, all_values.shape[1])), all_values.cumsum(0)]

    def avg(l, h):
        lo, hi = np.searchsorted(t, l), np.searchsorted(t, h)
        return (sums[hi] - sums[lo]) / (hi - lo).clip(1)[:, None]

    left, right = boxes.T
    inside = avg(left, right)
    flank = 0.5 * (avg(left - 10 * MS, left) + avg(right, right + 10 * MS))
    return np.c_[inside[:, :5], inside[:, :5] - flank[:, :5], inside[:, 5:]]


def proposal_banks(source, root, device):
    from catboost import CatBoostRegressor

    pulse = json.loads((source / "proposals/optical_candidates.json").read_text())
    rows = {k: [] for k in math.SOURCES}

    def add(src, sid, box, q):
        rows[src].append(dict(sid=sid, a=np.asarray(box, dtype="int64"), q=float(q)))

    for r in pulse:
        add("optical", r["externalid"], (r["start_ms"], r["end_ms"]), r["quality"])
    actions = defaultdict(list)
    for r in json.loads((source / "proposals/daily_actions.json").read_text()):
        actions[r["sid"]].append(r)
    for sid, rr in actions.items():
        a = np.array([r["a"] for r in rr])
        p = np.array([r["p"] for r in rr])
        for i in math.sparse(a, p, 0.03):
            add("daily", sid, a[i], p[i])
    models = []
    for fold in range(4):
        m = CatBoostRegressor()
        m.load_model(str(root / f"models/sliding_interval/fold_{fold}.cbm"))
        models.append(m)
    for path in sorted((source / "sliding_inputs").glob("*.npz")):
        d = numpy_dict(path, ("sid", "a", "x"))
        p = np.mean(
            [
                m.predict(
                    d["x"], task_type="GPU" if device.startswith("cuda") else "CPU", thread_count=2
                )
                for m in models
            ],
            axis=0,
        )
        for j in math.sparse(d["a"], p, 0.22):
            add("sliding", str(d["sid"]), d["a"][j], p[j])
    return rows


def prepare(root, source, output, wrist_folder, sensor_folder, optical_folder, device):
    events = banks(source / "proposals/historical_detectors.jsonl")
    subjects = sorted({s for _, s in events})
    rows = sorted(
        (r for s in subjects for r in version_geometry(s, events)), key=lambda r: (r[0], *r[1])
    )
    sid = np.array([r[0] for r in rows])
    a = np.array([r[1] for r in rows])
    old = np.array([r[2] for r in rows])
    group = np.array([re.sub("[^A-Z0-9]", "", s.upper()) for s in sid])
    proposals = proposal_banks(source, root, device)
    names, boxes, origins = math.candidate_pool(dict(sid=sid, a=a, group=group), proposals)
    tables = {
        k: dict(
            sid=np.array([r["sid"] for r in rs]),
            a=np.array([r["a"] for r in rs]),
            q=np.array([r["q"] for r in rs]),
        )
        for k, rs in proposals.items()
    }
    n = len(boxes)
    x44 = np.zeros((n, 44), "f")
    extra = np.zeros((n, 34), "f")
    x41 = np.zeros((n, 41), "f")
    x44[: len(rows), :24] = np.stack([r[3] for r in rows])
    for s in subjects:
        ix = np.flatnonzero(names == s)
        if not len(ix):
            continue
        qq = boxes[ix]
        new = ix[ix >= len(rows)]
        if len(new):
            x44[new, :24] = expansion_geometry(s, boxes[new], a[(sid == s) & old], events)
        sensor = numpy_dict(sensor_folder / (s + ".npz"), ("times", "coverage", "raw"))
        optical = numpy_dict(optical_folder / (s + ".npz"), ("times", "x"))
        wrist = numpy_dict(
            wrist_folder / (s + ".npz"),
            [
                prefix + "_" + k
                for prefix in ("bilateral", "activity", "meal")
                for k in ("t", "p", "valid")
            ],
        )
        x44[ix, 24:], x41[ix] = measure(sensor, optical, wrist, qq, device)
        dense = numpy_dict(source / "dense" / (s + ".npz"), ("t", "values"))
        scores = numpy_dict(source / "event_scores" / (s + ".npz"), ("t", "mlp", "cat"))
        dd = dense_summary(dense, scores, qq)
        src = np.column_stack([origins[ix] == k for k in ("anchor", *math.SOURCES)])
        extra[ix] = np.c_[*[math.support(tables[k], s, qq) for k in math.SOURCES], dd, src]
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output / "anchors.npz", sid=sid, a=a, old=old, x=x44[: len(rows)])
    np.savez_compressed(
        output / "candidates.npz",
        sid=names,
        a=boxes,
        orig=(origins == "anchor"),
        x=np.c_[x44, extra],
    )
    np.savez_compressed(output / "evidence.npz", sid=names, a=boxes, x=x41)
    print(
        f"{len(subjects)} subjects, {len(rows)} anchor candidates, {len(boxes)} final candidates",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--source", type=Path, help="Frozen upstream detector bundle")
    parser.add_argument("--wrist-scores", type=Path)
    parser.add_argument("--sensors", type=Path)
    parser.add_argument("--optical", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    args = parser.parse_args()
    source = args.source or args.root / "data/intermediate/official"
    prepare(
        args.root,
        source,
        args.output,
        args.wrist_scores or source / "wrist_scores",
        args.sensors or source / "sensors",
        args.optical or source / "optical",
        args.device,
    )


if __name__ == "__main__":
    main()
