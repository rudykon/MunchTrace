"""Order-invariant raw sample union for training and unlabelled inference.

Only overlapping sensor bins require a raw reread when per-file aggregates are
available. A sample key comprises the sensor timestamp and *all* sensor values.
Across files its multiplicity is the maximum within-file count, preserving
repeated packet rows inside a recording while removing cross-file replays.
Identical timestamp/value observations without a unique sample ID cannot reveal
whether they are independent measurements: this ambiguity is explicit.

Differences retain a real adjacent pair from a source recording and never create
a transition between files. Content SHA256 fixes source priority independently
of caller order or pathname. No interpolation is performed.
"""

import hashlib
from pathlib import Path

import numpy as np

from .signals import BIN_MS, SENSORS, aggregate_file, feature_names, numeric_chunks

POLICY = "raw_multiset_union_v2"
SENSOR_WIDTHS = (19, 19, 135)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _feature_vector(t, values, differences):
    """Compute the existing 173-column schema from an actual retained sample set."""
    n = len(t)
    width = values.shape[1]
    out = np.zeros(width * (3 if width == 44 else 4) + 3, np.float32)
    if not n:
        return out, np.uint16(0)
    mean = values.mean(axis=0)
    # Same population moment convention as signals.aggregate_file.
    std = np.sqrt(np.maximum(0, (values * values).mean(axis=0) - mean * mean))
    if width == 44:
        denom = np.maximum(np.abs(mean), 1)
        stats = np.r_[
            np.sign(mean) * np.log1p(np.abs(mean)), std / denom, differences.mean(axis=0) / denom
        ]
    else:
        stats = np.r_[mean, std, np.ptp(values, axis=0), differences.mean(axis=0)]
        stats = np.sign(stats) * np.log1p(np.abs(stats))
    mask = np.bitwise_or.reduce(
        np.left_shift(np.uint16(1), ((t % BIN_MS) // 1000).astype(np.uint16))
    )
    out[:-3] = stats
    out[-3:] = [int(mask).bit_count() / 10, np.log1p(n), (values != 0).mean()]
    return out, mask


def _union_samples(sources):
    """Maximum per-source multiplicity; source list is already SHA256-sorted."""
    multiplicities = {}
    retained = []
    input_count = 0
    for timestamps, values, differences in sources:
        input_count += len(timestamps)
        if not len(timestamps):
            continue
        # int64 epoch ms are exactly representable in float64 at supported dates.
        keys = np.column_stack((timestamps, values))
        keys[keys == 0] = 0.0  # Normalize signed zero for numeric equality.
        keys = np.ascontiguousarray(keys)
        packed = keys.view(np.dtype((np.void, keys.dtype.itemsize * keys.shape[1]))).ravel()
        unique, inverse, counts = np.unique(packed, return_inverse=True, return_counts=True)
        prior = np.array([multiplicities.get(k.tobytes(), 0) for k in unique], dtype=np.int64)
        order = np.argsort(inverse, kind="stable")
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        ranks = np.empty(len(order), np.int64)
        ranks[order] = np.arange(len(order)) - np.repeat(starts, counts)
        keep = ranks >= prior[inverse]
        retained.append((timestamps[keep], values[keep], differences[keep]))
        for key, count, before in zip(unique, counts, prior):
            multiplicities[key.tobytes()] = max(int(count), int(before))
    if not retained:
        raise ValueError("No samples supplied for overlapping sensor bin")
    result = tuple(np.concatenate([part[i] for part in retained], axis=0) for i in range(3))
    return result, input_count


def merge_raw_files(
    paths, recording_arrays=None, source_sha256=None, offsets=None, chunksize=100000
):
    """Return (times, features, coverage, audit), shared by prepare and predict.

    ``recording_arrays`` may supply trusted aggregate_file outputs (t,x,coverage)
    to avoid re-aggregating unchanged bins. ``source_sha256`` and ``offsets`` may
    come from the source manifest. The cache producer must bind that manifest to
    its cache fingerprint; raw inference should omit them and hash input files.
    """
    paths = [Path(p) for p in paths]
    if not paths:
        return (
            np.array([], np.int64),
            np.zeros((0, len(feature_names())), np.float32),
            np.zeros((0, 3), np.uint16),
            {
                "policy": POLICY,
                "files": [],
                "sensors": {
                    s: {
                        "overlap_bins": 0,
                        "input_samples": 0,
                        "retained_samples": 0,
                        "duplicate_samples": 0,
                        "samples_added_over_old_selection": 0,
                    }
                    for s, _, _ in SENSORS
                },
            },
        )
    offsets = [None] * len(paths) if offsets is None else list(offsets)
    digests = [file_sha256(p) for p in paths] if source_sha256 is None else list(source_sha256)
    if recording_arrays is None:
        recording_arrays = [
            aggregate_file(p, offset, chunksize)[:3] for p, offset in zip(paths, offsets)
        ]
    if not (len(paths) == len(recording_arrays) == len(digests) == len(offsets)):
        raise ValueError("Paths, arrays, source digests and offsets must align")
    sources = sorted(
        zip(digests, paths, offsets, recording_arrays), key=lambda v: (v[0], str(v[1].resolve()))
    )
    times = np.concatenate([s[3][0] for s in sources])
    features = np.concatenate([s[3][1] for s in sources])
    coverage = np.concatenate([s[3][2] for s in sources])
    unique, inverse = np.unique(times, return_inverse=True)
    merged = np.zeros((len(unique), len(feature_names())), np.float32)
    masks = np.zeros((len(unique), 3), np.uint16)
    multiplicity = np.zeros((len(unique), 3), np.int32)
    np.add.at(multiplicity, inverse, coverage > 0)
    overlap = [unique[multiplicity[:, i] > 1] // BIN_MS for i in range(3)]
    old_counts = [{} for _ in SENSORS]
    column = 0
    for si, width in enumerate(SENSOR_WIDTHS):
        score = features[:, column + width - 3] * 100 + features[:, column + width - 2]
        order = np.lexsort((np.arange(len(times)), -score, inverse))
        first = (
            order[np.r_[True, np.diff(inverse[order]) != 0]] if len(order) else np.array([], int)
        )
        merged[inverse[first], column : column + width] = features[first, column : column + width]
        masks[inverse[first], si] = coverage[first, si]
        for b in overlap[si]:
            i = np.searchsorted(unique, b * BIN_MS)
            old_counts[si][int(b)] = int(round(np.expm1(float(merged[i, column + width - 2]))))
        column += width
    selected = [{int(b): [] for b in bins} for bins in overlap]
    audit = {"policy": POLICY, "files": [], "sensors": {}}
    for digest, path, offset, arrays in sources:
        st, _, sc = arrays
        needed = [np.intersect1d(st[sc[:, si] > 0] // BIN_MS, overlap[si]) for si in range(3)]
        file_audit = {
            "path": str(path),
            "sha256": digest,
            "overlap_bins": {s: len(needed[i]) for i, (s, _, _) in enumerate(SENSORS)},
            "numeric_rows_scanned": 0,
        }
        audit["files"].append(file_audit)
        if not any(len(b) for b in needed):
            continue
        chunks = [[[], [], []] for _ in SENSORS]
        previous = {}
        for rows in numeric_chunks(path, offset, chunksize):
            file_audit["numeric_rows_scanned"] += len(rows)
            for si, (sensor, ti, cols) in enumerate(SENSORS):
                if not len(needed[si]):
                    continue
                good = (rows[:, ti] > 946684800000) & (rows[:, ti] < 4102444800000)
                t, v = rows[good, ti].astype(np.int64), rows[good, cols]
                if not len(t):
                    continue
                if sensor != "ppg":
                    v = np.column_stack([v, np.linalg.norm(v, axis=1)])
                prior_t, prior_v = previous.get(sensor, (t[0], v[0]))
                delta = np.diff(np.r_[prior_t, t])
                differences = np.abs(np.diff(np.vstack([prior_v, v]), axis=0))
                differences[(delta < 0) | (delta > 1000)] = 0
                previous[sensor] = (t[-1], v[-1])
                take = np.isin(t // BIN_MS, needed[si], assume_unique=False)
                for dest, values in zip(chunks[si], (t, v, differences)):
                    dest.append(values[take])
        for si in range(3):
            if not len(needed[si]):
                continue
            t, v, d = [np.concatenate(parts) for parts in chunks[si]]
            bins = t // BIN_MS
            order = np.argsort(bins, kind="stable")
            bins, t, v, d = bins[order], t[order], v[order], d[order]
            starts = np.r_[0, np.flatnonzero(np.diff(bins)) + 1] if len(bins) else []
            for begin, end in zip(starts, np.r_[starts[1:], len(bins)]):
                selected[si][int(bins[begin])].append((t[begin:end], v[begin:end], d[begin:end]))
    column = 0
    for si, ((sensor, _, _), width) in enumerate(zip(SENSORS, SENSOR_WIDTHS)):
        stats = {
            "overlap_bins": len(overlap[si]),
            "input_samples": 0,
            "retained_samples": 0,
            "duplicate_samples": 0,
            "samples_added_over_old_selection": 0,
        }
        for b, samples in selected[si].items():
            (t, v, d), input_count = _union_samples(samples)
            i = np.searchsorted(unique, b * BIN_MS)
            merged[i, column : column + width], masks[i, si] = _feature_vector(t, v, d)
            stats["input_samples"] += input_count
            stats["retained_samples"] += len(t)
            stats["duplicate_samples"] += input_count - len(t)
            stats["samples_added_over_old_selection"] += len(t) - old_counts[si][b]
        audit["sensors"][sensor] = stats
        column += width
    return unique, merged, masks, audit
