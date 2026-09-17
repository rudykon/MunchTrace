from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from munchtrace.align import align_timeline
from munchtrace.config import BaselineConfig, load_config
from munchtrace.data import audit_data, load_timeline_csv
from munchtrace.events import df_to_events, events_to_df, labels_to_events
from munchtrace.features import make_multiscale_features
from munchtrace.metrics import evaluate_events
from munchtrace.pipeline import TrainedBaseline, fit_oof_classifier, predict_events, tune_dual_thresholds


def _load_and_prepare(input_csv: str, cfg: BaselineConfig, require_labels: bool):
    df = load_timeline_csv(input_csv)
    audit_data(
        df,
        time_col=cfg.time_col,
        subject_col=cfg.subject_col,
        file_col=cfg.file_col,
        label_col=cfg.label_col if require_labels else None,
    )
    df = align_timeline(df, time_col=cfg.time_col, subject_col=cfg.subject_col, long_gap_seconds=cfg.long_gap_seconds)
    feat_df, feature_cols = make_multiscale_features(df, subject_col=cfg.subject_col, windows=cfg.feature_windows)
    return feat_df, feature_cols


def cmd_train(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    feat_df, feature_cols = _load_and_prepare(args.input, cfg, require_labels=True)
    truth_events = labels_to_events(
        feat_df,
        subject_col=cfg.subject_col,
        time_col=cfg.time_col,
        label_col=cfg.label_col,
        file_col=cfg.file_col,
    )
    classifier, oof_probs = fit_oof_classifier(feat_df, feature_cols, cfg)
    low, high = tune_dual_thresholds(feat_df, oof_probs, truth_events, cfg)
    trained = TrainedBaseline(classifier=classifier, config=cfg, low_threshold=low, high_threshold=high)
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.model_out).open("wb") as f:
        pickle.dump(trained, f)
    print(json.dumps({"seed": cfg.seed, "low_threshold": low, "high_threshold": high}))


def cmd_predict(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    with Path(args.model).open("rb") as f:
        trained: TrainedBaseline = pickle.load(f)
    feat_df, _ = _load_and_prepare(args.input, cfg, require_labels=False)
    events = predict_events(feat_df, trained)
    out = events_to_df(events)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(json.dumps({"event_count": len(out)}))


def cmd_evaluate(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    pred_df = load_timeline_csv(args.pred_events)
    gt_df = load_timeline_csv(args.label_data)
    audit_data(gt_df, time_col=cfg.time_col, subject_col=cfg.subject_col, file_col=cfg.file_col, label_col=cfg.label_col)
    gt_events = labels_to_events(
        gt_df,
        subject_col=cfg.subject_col,
        time_col=cfg.time_col,
        label_col=cfg.label_col,
        file_col=cfg.file_col,
    )
    pred_events = df_to_events(pred_df)
    metrics = evaluate_events(
        pred_events,
        gt_events,
        iou_threshold=cfg.iou_threshold,
        matching_strategy=cfg.matching_strategy,
    )
    payload = metrics.to_dict()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(json.dumps(payload))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="munchtrace")
    sub = p.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--input", required=True)
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--model-out", required=True)
    p_train.set_defaults(func=cmd_train)

    p_predict = sub.add_parser("predict")
    p_predict.add_argument("--input", required=True)
    p_predict.add_argument("--config", required=True)
    p_predict.add_argument("--model", required=True)
    p_predict.add_argument("--output", required=True)
    p_predict.set_defaults(func=cmd_predict)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("--pred-events", required=True)
    p_eval.add_argument("--label-data", required=True)
    p_eval.add_argument("--config", required=True)
    p_eval.add_argument("--output", required=True)
    p_eval.set_defaults(func=cmd_evaluate)
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
