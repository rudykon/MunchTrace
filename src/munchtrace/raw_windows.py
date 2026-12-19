"""Reconstruct MunchTrace's measured ten-second sensors and timestamped ACC/GYRO packets."""

import argparse
import csv
import json
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .raw_io.motion import one_grid, represent
from .raw_io.overlap import file_sha256, merge_raw_files
from .raw_io.packets import extract_subject, save_arrays
from .raw_io.sanitizer import sanitize_if_needed
from .raw_io.signals import aggregate_file, feature_names

ROOT = Path(__file__).resolve().parents[2]


def read_aggregate(path, scratch):
    """Only sanitize an isolated copy when the frozen parser detects a malformed numeric row."""
    source_hash = file_sha256(path)
    try:
        result = aggregate_file(path)
        return path, source_hash, result[:3], None
    except ValueError as exc:
        if "Non-finite or malformed numeric row" not in str(exc):
            raise
    # Include upload folder when sanitizing a file to avoid accidental name collisions.
    clean = scratch / source_hash / path.name
    clean.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, clean)
    stats = sanitize_if_needed(clean)
    if not stats["modified"]:
        raise ValueError(f"Sanitizer could not repair {path.name}")
    return clean, file_sha256(clean), aggregate_file(clean)[:3], stats


def encode_motion(times, packets):
    grid = np.zeros((len(times), 96, 6), dtype=np.float64)
    observed = np.zeros((len(times), 2), dtype=bool)
    if not len(times):
        return np.empty((0, 13, 96), np.float32), observed[:, 0]
    for channel, packet in enumerate(packets):
        gt, go, bo, val = (
            packet[k] for k in ("group_times", "group_offsets", "bin_offsets", "values")
        )
        for i, start in enumerate(times):
            first, last = bo[i : i + 2]
            v0, v1 = go[first], go[last]
            grid[i, :, 3 * channel : 3 * channel + 3], observed[i, channel] = one_grid(
                start, gt[first:last], val[v0:v1], go[first : last + 1] - v0
            )
    return represent(grid, observed, times), observed[:, 0]


def replay_recording(job):
    subject, source_files, output = job
    out = Path(output)
    storage_id = subject or "_missing_externalid"
    dest = out / "sensors" / (storage_id + ".npz")
    packet_dest = out / "packets" / storage_id
    receipt_dest = out / "receipts" / (storage_id + ".json")
    if any(p.exists() for p in (dest, packet_dest, receipt_dest)):
        raise FileExistsError(f"{subject} already has output. Choose a new --output directory.")
    print(f"{subject}: reading {len(source_files)} files", flush=True)
    with tempfile.TemporaryDirectory(prefix=storage_id + "-", dir=out) as d:
        tmp = Path(d)
        records = [read_aggregate(p, tmp / "sanitized") for p in source_files]
        paths = [r[0] for r in records]
        hashes = [r[1] for r in records]
        aggs = [r[2] for r in records]
        times, raw, coverage, _ = merge_raw_files(paths, aggs, hashes)
        if raw.shape != (len(times), len(feature_names())):
            raise ValueError("Unexpected aggregate feature dimensions")
        parts = [
            dict(path=p, sha256=h, times=a[0], coverage=a[2])
            for p, h, a in zip(paths, hashes, aggs)
        ]
        arrays, packet_audit = extract_subject(parts, times, coverage, raw[:, [17, 36]])
        motion, motion_valid = encode_motion(times, arrays)
        staged_packets = tmp / "packets"
        staged_sensors = tmp / "sensors.npz"
        save_arrays(staged_packets, times, arrays)
        np.savez_compressed(
            staged_sensors,
            times=times,
            raw=raw,
            coverage=coverage,
            motion=motion,
            valid=coverage.any(axis=1),
            motion_valid=motion_valid,
        )
        receipt = dict(
            subject=subject,
            source_files=len(source_files),
            bins=len(times),
            all_sensor_rows=packet_audit["raw_rows_scanned"],
            cleaned=[
                dict(filename=src.name, **r[3]) for src, r in zip(source_files, records) if r[3]
            ],
            sensor_sha256=file_sha256(staged_sensors),
            packets_sha256={p.name: file_sha256(p) for p in sorted(staged_packets.glob("*.npy"))},
        )
        staged_receipt = tmp / "receipt.json"
        staged_receipt.write_text(json.dumps(receipt, indent=2) + "\n")
        staged_packets.rename(packet_dest)
        staged_sensors.rename(dest)
        staged_receipt.rename(receipt_dest)
    print(f"{subject}: {len(times)} measured ten-second bins", flush=True)
    return subject


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        help="Directory with a subject subdirectory per wrist stream. If omitted, fetch the selected split from the relative package inventory.",
    )
    parser.add_argument("--split", choices=("development", "official"), default="official")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New writable output directory. Frozen inputs are protected.",
    )
    parser.add_argument(
        "--sid",
        nargs="+",
        help="One or more exact stream identifiers; default all streams in the input.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of different streams to process concurrently.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = args.output.resolve()
    protected = [
        ROOT / "data",
        ROOT / "validation",
        ROOT / "models",
        ROOT / "vendor",
        ROOT / "src",
        ROOT / "configs",
    ]
    explicit_input = args.input.resolve() if args.input else None
    if explicit_input is not None:
        protected.append(explicit_input)
    if out == ROOT or any(
        out == p or out.is_relative_to(p) or p.is_relative_to(out) for p in protected
    ):
        parser.error(
            "Use a new output directory outside data, validation, models, code and the input directory."
        )
    groups = defaultdict(list)
    if explicit_input is not None:
        for sub in sorted(explicit_input.iterdir()):
            if sub.is_dir():
                hits = sorted(sub.glob("**/collect_data*.txt"))
                if hits:
                    groups[sub.name].extend(hits)
    else:
        with (ROOT / "data/metadata/recordings.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["split"] == args.split:
                    groups[row["externalid"]].append(ROOT / row["path"])
    selected = sorted(groups) if not args.sid else list(dict.fromkeys(args.sid))
    if not selected:
        parser.error("No raw subject directories found")
    jobs = []
    for sid in selected:
        if (sid and Path(sid).name != sid) or sid in {".", "..", "_missing_externalid"}:
            parser.error(f"Invalid output subject component {sid!r}")
        paths = sorted(groups.get(sid, []))
        if not paths or any(not p.is_file() for p in paths):
            parser.error(f"Missing original sensor input for {sid!r}")
        jobs.append((sid, paths, out))
    for subdir in ("packets", "sensors", "receipts"):
        (out / subdir).mkdir(parents=True, exist_ok=True)
    if args.workers == 1:
        for job in jobs:
            replay_recording(job)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(replay_recording, jobs))


if __name__ == "__main__":
    main()
