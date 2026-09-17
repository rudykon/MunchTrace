from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _synthetic_data() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    base = pd.Timestamp("2026-01-01T00:00:00Z")
    for sid in ["s1", "s2"]:
        for i in range(240):
            ts = base + pd.Timedelta(seconds=i)
            # make one event for each subject, with s1 crossing file boundary
            label = 1 if (60 <= i <= 90 or (sid == "s1" and 118 <= i <= 132)) else 0
            file_id = "f1" if i < 125 else "f2"
            amp = 3.0 if label else 0.4
            rows.append(
                {
                    "timestamp": ts.isoformat(),
                    "subject_id": sid,
                    "file_id": file_id,
                    "acc_x": rng.normal(0, amp),
                    "acc_y": rng.normal(0, amp),
                    "acc_z": rng.normal(0, amp),
                    "gyro_x": rng.normal(0, amp),
                    "gyro_y": rng.normal(0, amp),
                    "gyro_z": rng.normal(0, amp),
                    "ppg": rng.normal(0, amp),
                    "missing_mask": 0,
                    "label": label,
                }
            )
    return pd.DataFrame(rows)


def test_train_predict_evaluate_cli(tmp_path: Path):
    repo = Path(__file__).resolve().parents[1]
    data = _synthetic_data()
    data_csv = tmp_path / "data.csv"
    data.to_csv(data_csv, index=False)

    config = repo / "configs" / "baseline.yaml"
    model = tmp_path / "model.pkl"
    pred_events = tmp_path / "pred.csv"
    metrics_json = tmp_path / "metrics.json"

    env = {**os.environ, "PYTHONPATH": str(repo / "src")}
    train_cmd = [
        sys.executable,
        "-m",
        "munchtrace.cli",
        "train",
        "--input",
        str(data_csv),
        "--config",
        str(config),
        "--model-out",
        str(model),
    ]
    subprocess.run(train_cmd, check=True, env=env)

    predict_cmd = [
        sys.executable,
        "-m",
        "munchtrace.cli",
        "predict",
        "--input",
        str(data_csv),
        "--config",
        str(config),
        "--model",
        str(model),
        "--output",
        str(pred_events),
    ]
    subprocess.run(predict_cmd, check=True, env=env)

    evaluate_cmd = [
        sys.executable,
        "-m",
        "munchtrace.cli",
        "evaluate",
        "--pred-events",
        str(pred_events),
        "--label-data",
        str(data_csv),
        "--config",
        str(config),
        "--output",
        str(metrics_json),
    ]
    subprocess.run(evaluate_cmd, check=True, env=env)
    metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert 0.0 <= metrics["event_f1"] <= 1.0
    assert metrics["iou_threshold"] == 0.25
    assert metrics["matching_strategy"] == "greedy"
    assert metrics["matched_events"] >= 1
