"""Rescore candidate intervals from feature-only inputs using the complete frozen MunchTrace stack."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .tabular import candidate_probability, context_probability, offline_runtime


def read_table(path, fields, width):
    with np.load(path, allow_pickle=False) as data:
        missing = set(fields) - set(data.files)
        if missing:
            raise ValueError(f"{path} is missing {sorted(missing)}")
        table = {key: data[key] for key in fields}
    features = table["x"]
    if (
        features.dtype != np.float32
        or features.ndim != 2
        or features.shape[1] != width
        or not np.isfinite(features).all()
    ):
        raise ValueError(f"{path}: x must be a finite float32 matrix of width {width}.")
    n = len(features)
    for field, value in table.items():
        if field != "x" and value.shape != ((n, 2) if field == "a" else (n,)):
            raise ValueError(f"{path}: incompatible shape of {field}.")
    for field in ("orig", "old", "context"):
        if field in table and table[field].dtype != np.bool_:
            raise ValueError(f"{path}: {field} must be boolean.")
    if "y" in table and not np.isin(table["y"], (0, 1)).all():
        raise ValueError(f"{path}: invalid binary labels.")
    if "risk" in table and not np.isfinite(table["risk"]).all():
        raise ValueError(f"{path}: nonfinite risk.")
    if "a" in table:
        a = table["a"]
        if not np.issubdtype(a.dtype, np.integer) or np.any(a[:, 1] <= a[:, 0]):
            raise ValueError(f"{path}: a must hold valid int64 epoch-millisecond intervals.")
        if table["sid"].dtype.kind != "U":
            raise ValueError(f"{path}: sid must contain text identifiers.")
    return table


def keys(table):
    values = [(str(s), int(l), int(h)) for s, (l, h) in zip(table["sid"], table["a"])]
    if len(values) != len(set(values)):
        raise ValueError("Candidate table has a repeated recording/start/end key.")
    return values


def aligned_positions(requested, available):
    if set(requested) != set(available):
        raise ValueError("Candidate keys in related stages do not match.")
    lookup = {key: i for i, key in enumerate(available)}
    return np.asarray([lookup[key] for key in requested], dtype=np.int64)


def write_outputs(output, table, scores):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as transient:
        stage = Path(transient)
        path = stage / "predictions.jsonl"
        with (
            path.open("w", encoding="utf-8", newline="\n") as text,
            (stage / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream,
        ):
            writer = csv.writer(stream)
            writer.writerow(("externalid", "beforeTime", "afterTime"))
            for i in np.flatnonzero(scores["keep"]):
                sid = str(table["sid"][i])
                start, end = map(int, table["a"][i])
                text.write(json.dumps(dict(externalid=sid, start_ms=start, end_ms=end)) + "\n")
                writer.writerow((sid, start, end))
        np.savez_compressed(stage / "layer_scores.npz", **scores)
        for name in ("layer_scores.npz", "predictions.jsonl", "results.csv"):
            (stage / name).replace(output / name)


def infer(root, features, output, device="auto", head=None, head_sha=None, context=None):
    from .tabular import TABICL_NAME

    root, features, output = map(Path, (root, features, output))
    runtime = offline_runtime(root, device)
    from .head import HEAD_SHA256, score_head

    dev = Path(context) if context else root / "data/features/development"
    anchor_context = read_table(dev / "anchors.npz", ("x", "y", "context"), 44)
    candidate_context = read_table(dev / "candidates.npz", ("x", "y", "context"), 78)
    anchors = read_table(features / "anchors.npz", ("sid", "a", "x", "old"), 44)
    candidates = read_table(features / "candidates.npz", ("sid", "a", "x", "orig"), 78)
    evidence = read_table(features / "evidence.npz", ("sid", "a", "x"), 41)
    anchor_keys, candidate_keys, evidence_keys = map(keys, (anchors, candidates, evidence))
    orig = np.flatnonzero(candidates["orig"])
    anchor_order = aligned_positions([candidate_keys[i] for i in orig], anchor_keys)
    evidence_order = aligned_positions(candidate_keys, evidence_keys)
    ctx = anchor_context["context"]
    anchor_scores = context_probability(
        runtime, anchor_context["x"][ctx], anchor_context["y"][ctx], anchors["x"]
    )
    emitted = anchor_scores >= np.where(anchors["old"], 0.35, 0.60)
    old = np.zeros(len(candidate_keys), bool)
    base_q = np.zeros(len(candidate_keys), np.float64)
    old[orig] = emitted[anchor_order]
    base_q[orig] = anchor_scores[anchor_order]
    reference, full = candidate_probability(
        runtime, candidate_context, candidates["x"], candidates["orig"], base_q
    )
    default_head = root / "models" / "meal_head" / "supervised_bce.pt"
    if head is None and head_sha is not None:
        raise ValueError("Custom --head-sha256 requires --head.")
    if head is not None and head_sha is None:
        raise ValueError("Supply the SHA-256 of the trusted custom meal head with --head-sha256.")
    from .calibration import load_calibration_fusion

    cal_path = (
        (Path(head).parent / "calibration_fusion.json")
        if head is not None
        else (root / runtime[3]["stage3_calibration"]["weights_path"])
    )
    calibration = load_calibration_fusion(cal_path)
    raw, delta, probability = score_head(
        head or default_head,
        evidence["x"][evidence_order],
        reference,
        runtime[2],
        head_sha or HEAD_SHA256,
        calibration=calibration,
    )
    gate = np.where(old, 0.43, 0.55)
    scores = dict(
        sid=candidates["sid"],
        a=candidates["a"],
        anchor_sid=anchors["sid"],
        anchor_a=anchors["a"],
        anchor_probability=anchor_scores,
        anchor_keep=emitted,
        old=old,
        orig=candidates["orig"],
        base_q=base_q,
        candidate_probability=full,
        reference=reference,
        raw=raw,
        delta=delta,
        calibration_weights=np.asarray(
            [calibration["b0"], calibration["w_r"], calibration["w_d"]], dtype=np.float64
        ),
        probability=probability,
        gate=gate,
        keep=probability >= gate,
    )
    write_outputs(output, candidates, scores)
    print(
        json.dumps(
            dict(
                device=runtime[2],
                query_candidates=len(probability),
                anchor_reported=int(emitted.sum()),
                reports=int(scores["keep"].sum()),
                base_weight=TABICL_NAME,
                output=str(output),
            ),
            ensure_ascii=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Bundle root")
    parser.add_argument(
        "--features", type=Path, help="Folder containing the three query feature tables"
    )
    parser.add_argument(
        "--output", type=Path, help="Destination for JSONL, CSV and stage probabilities"
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument(
        "--head", "--model", type=Path, help="Optional trusted retrained physical model"
    )
    parser.add_argument("--context", type=Path, help="Labeled context feature directory")
    parser.add_argument("--head-sha256", help="Expected SHA-256 for an explicitly supplied model")
    args = parser.parse_args()
    root = args.root.resolve()
    infer(
        root,
        args.features or root / "data/features/official",
        args.output or root / "runs/inference",
        args.device,
        args.head,
        args.head_sha256,
        args.context,
    )


if __name__ == "__main__":
    main()
