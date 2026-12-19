"""Train MunchTrace's supervised meal head on a local development split."""

import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from .calibration import (
    DEFAULT_CLIP_RADIUS,
    DEFAULT_HEAD_CLIP,
    DEFAULT_L2,
    DEFAULT_PRIOR_CLIP,
    apply_calibration_fusion,
    bounded_logodds_residual,
    fit_calibration_fusion,
)
from .head import MealHead
from .tabular import sha256


def load_npz(path, keys):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in keys}


def read_events(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def bounds_by_record(events):
    groups = defaultdict(list)
    for row in events:
        if row["end_ms"] <= row["start_ms"]:
            raise ValueError("Event duration must be positive.")
        groups[str(row["externalid"])].append((row["start_ms"], row["end_ms"]))
    return {sid: np.array(bounds, dtype=np.int64) for sid, bounds in groups.items()}


def overlap(a, b):
    inter = np.maximum(0, np.minimum(a[:, None, 1], b[:, 1]) - np.maximum(a[:, None, 0], b[:, 0]))
    union = (a[:, 1] - a[:, 0])[:, None] + (b[:, 1] - b[:, 0]) - inter
    return inter / union


def supervised_targets(bank, ids, truth):
    """Positive intervals splitting one meal's unit weight give it the original total influence."""
    events = bounds_by_record(truth)
    y = np.zeros(len(ids), dtype=bool)
    weights = np.ones(len(ids), dtype=np.float32)
    local_sid = bank["sid"][ids]
    for sid in np.unique(local_sid):
        if sid not in events:
            continue
        same = np.flatnonzero(local_sid == sid)
        iou = overlap(bank["a"][ids[same]], events[sid])
        owner = np.argmax(iou, axis=1)
        accepted = iou.max(axis=1) > 0.25
        y[same[accepted]] = True
        if accepted.any():
            owners = owner[accepted]
            weights[same[accepted]] = 1 / np.bincount(owners)[owners]
    return y, weights


def fit(bank, ids, truth, device):
    y, weights = supervised_targets(bank, ids, truth)
    raw = bank["x"][ids]
    mu = np.median(raw, axis=0)
    sd = (np.quantile(raw, 0.9, axis=0) - np.quantile(raw, 0.1, axis=0)).clip(0.06)
    x = torch.as_tensor(((raw - mu) / sd).clip(-4, 4), dtype=torch.float32, device=device)
    target = torch.as_tensor(y, device=device)
    weight = torch.as_tensor(weights, device=device)
    torch.manual_seed(241)
    model = MealHead(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.015)
    for _ in range(120):
        optimizer.zero_grad()
        logits = model(x)
        loss = (
            weight * torch.where(target, F.softplus(-logits), F.softplus(logits))
        ).sum() / weight.sum()
        loss = loss + 0.003 * sum(p.square().sum() for p in model.parameters() if p.ndim == 2)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        center = float(np.average(model(x).sigmoid().cpu().numpy(), weights=weights))
    return dict(
        model=model.cpu().state_dict(),
        mu=mu,
        sd=sd,
        center=center,
        source_rows=len(ids),
        positive_rows=int(y.sum()),
    )


def save_head(model, path):
    """Persist only the model and normalization parameters needed for inference."""
    torch.save(
        dict(
            model=model["model"],
            center=model["center"],
            mu=torch.as_tensor(model["mu"]),
            sd=torch.as_tensor(model["sd"]),
        ),
        path,
    )


def score_events(truth, predicted):
    measured = bounds_by_record(truth)
    claimed = bounds_by_record(predicted)
    tp = 0
    for sid in measured.keys() & claimed.keys():
        iou = overlap(measured[sid], claimed[sid])
        valid = iou > 0.25
        weights = valid * (min(iou.shape) + 1 + iou)
        row, col = linear_sum_assignment(weights, maximize=True)
        tp += int(valid[row, col].sum())
    return dict(
        truth=len(truth),
        predicted=len(predicted),
        tp=tp,
        fp=len(predicted) - tp,
        fn=len(truth) - tp,
        precision=tp / len(predicted) if predicted else 0.0,
        recall=tp / len(truth) if truth else 0.0,
        f1=2 * tp / (len(truth) + len(predicted)) if truth or predicted else 0.0,
    )


def validate(bank, protocol):
    x = bank["x"]
    if x.ndim != 2 or x.shape[1] != 41 or not np.isfinite(x).all():
        raise ValueError("Expected 41 finite physical features per interval.")
    if bank["a"].shape != (len(x), 2) or np.any(bank["a"][:, 1] <= bank["a"][:, 0]):
        raise ValueError("Invalid interval geometry.")
    for i, (s, g) in enumerate(zip(bank["sid"], bank["group"], strict=True)):
        if (
            protocol["subject_to_group"].get(str(s)) != g
            or protocol["group_to_fold"].get(str(g)) != bank["fold"][i]
        ):
            raise ValueError(
                "Record, identity, or person-fold assignment differs from the supplied protocol."
            )


def run(root, out, mode, device):
    features = root / "data/features/development"
    labels = root / "data/labels"
    bank = load_npz(features / "meal_training_regions.npz", ["x", "a", "sid", "group", "fold"])
    truth = read_events(labels / "development_events.jsonl")
    protocol = json.loads((labels / "development_protocol.json").read_text(encoding="utf-8"))
    validate(bank, protocol)
    folds = sorted(np.unique(bank["fold"]).tolist())
    if not truth or folds != [0, 1, 2, 3]:
        raise ValueError(
            "Expected nonempty event labels and four development folds numbered 0 through 3."
        )
    tf = np.array(
        [
            protocol["group_to_fold"][protocol["subject_to_group"][str(e["externalid"])]]
            for e in truth
        ]
    )
    report = dict(
        mode=mode,
        device=str(device),
        torch=str(torch.__version__),
        source_rows=len(bank["x"]),
        source_people=len(np.unique(bank["group"])),
        labeled_people=len(set(protocol["subject_to_group"][str(e["externalid"])] for e in truth)),
        truth_events=len(truth),
        seed=241,
        training_steps=120,
    )
    if mode in ("oof", "both"):
        query = load_npz(features / "candidates.npz", ["sid", "a", "group", "fold", "old", "y"])
        query.update(load_npz(features / "evidence.npz", ["x"]))
        single_prior = features / "candidate_prior_single.npz"
        if single_prior.exists():
            reference = load_npz(single_prior, ["single_context"])["single_context"]
        else:
            reference = load_npz(features / "candidate_prior.npz", ["main"])["main"]
        validate(query, protocol)
        if (
            reference.shape != (len(query["sid"]),)
            or not np.isfinite(reference).all()
            or np.any((reference < 0) | (reference > 1))
        ):
            raise ValueError("Invalid candidate out-of-fold reference probabilities.")
        if not np.array_equal(np.unique(query["fold"]), folds):
            raise ValueError("Query and training banks must cover the same four folds.")
        raw = np.empty_like(reference, dtype=np.float32)
        residual = np.empty_like(reference, dtype=np.float64)
        probability = np.empty_like(reference, dtype=np.float64)
        rows = []
        for f in folds:
            train = np.flatnonzero(bank["fold"] != f)
            test = np.flatnonzero(query["fold"] == f)
            source_people = set(bank["group"][train])
            held_people = set(query["group"][test])
            if source_people & held_people:
                raise ValueError(f"Identity overlap at fold {f}.")
            path = out / f"fold_{f}.pt"
            model = fit(bank, train, [e for j, e in enumerate(truth) if tf[j] != f], device)
            save_head(model, path)
            digest = sha256(path)
            net = MealHead(query["x"].shape[1]).to(device)
            net.load_state_dict(model["model"], strict=True)
            net.eval()
            norm_x = ((query["x"][test] - model["mu"]) / model["sd"]).clip(-4, 4)
            with torch.inference_mode():
                raw[test] = (
                    net(torch.as_tensor(norm_x, dtype=torch.float32, device=device))
                    .sigmoid()
                    .cpu()
                    .numpy()
                )
            residual[test] = bounded_logodds_residual(raw[test], model["center"])
            rows.append(
                dict(
                    fold=f,
                    training_rows=len(train),
                    positive_training_rows=model["positive_rows"],
                    training_groups=len(source_people),
                    held_query_rows=len(test),
                    held_query_groups=len(held_people),
                    checkpoint_sha256=digest,
                    center=model["center"],
                )
            )
        y_cand = query["y"].astype(np.float64)
        fold_cal = []
        for f, row in zip(folds, rows, strict=True):
            tr = query["fold"] != f
            te = query["fold"] == f
            w_f = fit_calibration_fusion(reference[tr], residual[tr], y_cand[tr], l2=DEFAULT_L2)
            fold_cal.append([float(v) for v in w_f])
            probability[te] = apply_calibration_fusion(reference[te], residual[te], w_f)
            row["calibration_weights"] = dict(
                b0=float(w_f[0]), w_r=float(w_f[1]), w_d=float(w_f[2])
            )
        w_full = fit_calibration_fusion(reference, residual, y_cand, l2=DEFAULT_L2)
        emitted = probability >= np.where(query["old"], 0.43, 0.55)
        pred = [
            dict(externalid=str(s), start_ms=int(box[0]), end_ms=int(box[1]))
            for s, box in zip(query["sid"][emitted], query["a"][emitted], strict=True)
        ]
        with (out / "dev_predictions.jsonl").open("w", encoding="utf-8") as stream:
            for row in pred:
                stream.write(json.dumps(row, ensure_ascii=True) + "\n")
        for f, row in zip(folds, rows, strict=True):
            p = [e for e, fold in zip(pred, query["fold"][emitted], strict=True) if f == fold]
            row["events"] = score_events([e for j, e in enumerate(truth) if tf[j] == f], p)
        cal_payload = dict(
            scheme="single_context_dev_nll_3param",
            l2=DEFAULT_L2,
            clip_radius=DEFAULT_CLIP_RADIUS,
            prior_clip=list(DEFAULT_PRIOR_CLIP),
            head_clip=list(DEFAULT_HEAD_CLIP),
            b0=float(w_full[0]),
            w_r=float(w_full[1]),
            w_d=float(w_full[2]),
            fold_weights=[
                dict(fold=f, b0=w[0], w_r=w[1], w_d=w[2])
                for f, w in zip(folds, fold_cal, strict=True)
            ],
        )
        (out / "calibration_fusion.json").write_text(
            json.dumps(cal_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        report.update(
            folds=rows,
            development=score_events(truth, pred),
            calibration_fusion=cal_payload,
            predictions_sha256=sha256(out / "dev_predictions.jsonl"),
        )
        np.savez_compressed(
            out / "oof_scores.npz",
            raw=raw,
            residual=residual,
            reference=reference,
            probability=probability,
            emitted=emitted,
            fold=query["fold"],
            sid=query["sid"],
            a=query["a"],
        )
    if mode in ("full", "both"):
        model = fit(bank, np.arange(len(bank["sid"])), truth, device)
        path = out / "supervised_bce.pt"
        save_head(model, path)
        report["full"] = dict(
            filename=path.name,
            sha256=sha256(path),
            training_rows=model["source_rows"],
            positive_training_rows=model["positive_rows"],
            center=model["center"],
        )
    (out / "training.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        "--package-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Local resource directory containing data/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New run directory; defaults to <root>/runs/development_training.",
    )
    parser.add_argument("--mode", choices=["oof", "full", "both"], default="both")
    parser.add_argument(
        "--device", default="auto", help="auto, cpu, cuda or an explicit CUDA device (e.g. cuda:0)."
    )
    a = parser.parse_args()
    root = a.root.resolve()
    out = (a.output_dir or (root / "runs/development_training")).resolve()
    protected = [root / name for name in ("models", "data", "src", "docs", "validation", "vendor")]
    if out.exists() or any(out == p or p in out.parents for p in protected):
        parser.error(
            "Select a new run directory outside package inputs, frozen models and references."
        )
    if a.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(a.device)
        if device.type not in ("cpu", "cuda") or (
            device.type == "cuda" and not torch.cuda.is_available()
        ):
            parser.error(f"Unavailable training device: {a.device}")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".munchtrace-training-") as staging:
        result = Path(staging) / "run"
        result.mkdir()
        report = run(root, result, a.mode, device)
        result.rename(out)
    print(json.dumps(dict(output_directory=str(out), **report), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
