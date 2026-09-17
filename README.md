# MunchTrace

MunchTrace is a Python CLI baseline for full eating-event detection from smartwatch IMU/PPG time series, designed for dominant- and non-dominant-hand wearing scenarios.

> Scope: algorithm + command line only (no web service/UI).

## What is implemented (lightweight baseline)

- Data audit (required columns, per-group timestamp monotonicity)
- Timeline alignment with long-gap mask retention (no interpolation across long gaps)
- Multi-scale rolling features + frame-level classifier
- Dual-threshold candidate event generation
- Candidate merge/dedup and event boundary output
- Reserved interfaces for:
  - PPG quality fusion (`src/munchtrace/ppg.py`)
  - TCN event model (`src/munchtrace/tcn.py`)

## Metrics and evaluation protocol

- Main metric: event F1 with **strict IoU > 0.25**
- Secondary metrics: start/end MAE (seconds) on matched events
- Matching strategy is configurable (`matching_strategy` in config).  
  This repository does **not** claim any external “official” protocol unless explicitly confirmed.
- Training uses grouped out-of-fold prediction by subject (`GroupKFold`) for threshold tuning.
- Avoids random window split and does not read labels during inference.

## Project layout

- `pyproject.toml`
- `configs/baseline.yaml`
- `src/munchtrace/` package
- `tests/` synthetic end-to-end tests
- `.github/workflows/ci.yml` for CI
- Chinese README: `README.zh-CN.md`

## Data format (generic)

Input timeline CSV should include:

- Required: `timestamp`, `subject_id`
- Recommended: `file_id`
- Sensor columns (any subset): `acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z,ppg`
- Optional: `missing_mask`, `ppg_quality`
- `label` is required for `train` and ground-truth evaluation source

No hard-coded sampling rate or PPG column semantics are assumed.

## Install

```bash
pip install -e .[dev]
```

## Commands

```bash
munchtrace train --input /abs/path/train.csv --config /abs/path/configs/baseline.yaml --model-out /abs/path/model.pkl
munchtrace predict --input /abs/path/infer.csv --config /abs/path/configs/baseline.yaml --model /abs/path/model.pkl --output /abs/path/pred_events.csv
munchtrace evaluate --pred-events /abs/path/pred_events.csv --label-data /abs/path/labels.csv --config /abs/path/configs/baseline.yaml --output /abs/path/metrics.json
```

The `train` command logs selected thresholds and random seed.

## Privacy / artifacts

- Do not commit real raw data, identity information, or trained weights.
- This repo includes only synthetic tests and baseline code.
