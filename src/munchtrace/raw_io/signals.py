"""Independent timestamp aggregation, without inventing PPG channel semantics.

Repeated timestamp rows are packet samples, NOT duplicates. No waveform / heart
rate is fabricated from an unconfirmed packet layout. Ten-second statistics
retain all 44 PPG fields; channel occupancy and second-resolution coverage are
explicit. Missing timestamps do not become signal samples.
"""

from pathlib import Path

import numpy as np
import pandas as pd

BIN_MS = 10000
SENSORS = (("acc", 0, slice(47, 50)), ("gyro", 2, slice(50, 53)), ("ppg", 1, slice(3, 47)))
COLUMNS = (
    ["ACC_TIME", "PPG_TIME", "GYRO_TIME"]
    + [f"PPG{i}" for i in range(1, 45)]
    + ["ACC_X", "ACC_Y", "ACC_Z", "GYRO_X", "GYRO_Y", "GYRO_Z"]
)


def find_header(path):
    marker = b"ACC_TIME\tPPG_TIME\tGYRO_TIME\t"
    with open(path, "rb") as f:
        tail, offset = b"", 0
        while block := f.read(1024 * 1024):
            combined = tail + block
            index = combined.find(marker)
            if index >= 0:
                return offset - len(tail) + index
            tail = combined[-len(marker) :]
            offset += len(block)
    raise ValueError(f"No signal header in {path}")


def numeric_chunks(path, offset=None, chunksize=100000):
    # C parser skips repeated ASCII headers. Malformed numeric rows fail loudly.
    with open(path, "rb") as f:
        f.seek(find_header(path) if offset is None else offset)
        header = f.readline().decode("ascii").strip().split("\t")
        if header != COLUMNS:
            raise ValueError(f"Unexpected columns in {path}")
        for frame in pd.read_csv(
            f,
            sep="\t",
            header=None,
            names=COLUMNS,
            comment="A",
            dtype=np.float64,
            chunksize=chunksize,
            on_bad_lines="error",
        ):
            values = frame.to_numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite or malformed numeric row in {path}")
            yield values


def feature_names():
    names = []
    for sensor, _, _ in SENSORS:
        dims = ["x", "y", "z", "norm"] if sensor != "ppg" else [str(i) for i in range(1, 45)]
        stats = ["mean", "std", "range", "diff"] if sensor != "ppg" else ["logdc", "acdc", "diffdc"]
        names += [f"{sensor}_{dim}_{stat}" for stat in stats for dim in dims]
        names += [f"{sensor}_coverage", f"{sensor}_logcount", f"{sensor}_active"]
    return names


def aggregate_file(path, offset=None, chunksize=100000):
    accum = {s: {} for s, _, _ in SENSORS}
    audit = {
        "rows": 0,
        "sensors": {
            s: {"valid_rows": 0, "backward_steps": 0, "repeated_timestamps": 0}
            for s, _, _ in SENSORS
        },
    }
    previous = {}
    for rows in numeric_chunks(path, offset, chunksize):
        audit["rows"] += len(rows)
        for sensor, ti, cols in SENSORS:
            t, v = rows[:, ti], rows[:, cols]
            good = (t > 946684800000) & (t < 4102444800000)
            t, v = t[good].astype(np.int64), v[good]
            if not len(t):
                continue
            sa = audit["sensors"][sensor]
            sa["valid_rows"] += len(t)
            delta = np.diff(np.r_[previous.get(sensor, (t[0], v[0]))[0], t])
            sa["backward_steps"] += int((delta < 0).sum())
            sa["repeated_timestamps"] += int((delta == 0).sum())
            if sensor != "ppg":
                v = np.column_stack([v, np.linalg.norm(v, axis=1)])
            prior = previous.get(sensor)
            prior_v = v[0] if prior is None else prior[1]
            diff = np.abs(np.diff(np.vstack([prior_v, v]), axis=0))
            diff[(delta < 0) | (delta > 1000)] = 0
            previous[sensor] = (t[-1], v[-1])
            bins = t // BIN_MS
            order = np.argsort(bins, kind="stable")
            bins, t, v, diff = bins[order], t[order], v[order], diff[order]
            starts = np.r_[0, np.flatnonzero(np.diff(bins)) + 1]
            counts = np.diff(np.r_[starts, len(bins)])
            sums = np.add.reduceat(v, starts)
            squares = np.add.reduceat(v * v, starts)
            mins, maxs = np.minimum.reduceat(v, starts), np.maximum.reduceat(v, starts)
            diffs = np.add.reduceat(diff, starts)
            active = np.add.reduceat((v != 0).astype(np.float64), starts)
            masks = np.bitwise_or.reduceat(
                np.left_shift(np.uint16(1), ((t % BIN_MS) // 1000).astype(np.uint16)), starts
            )
            for j, begin in enumerate(starts):
                key = int(bins[begin])
                new = [
                    counts[j],
                    sums[j],
                    squares[j],
                    mins[j],
                    maxs[j],
                    diffs[j],
                    active[j],
                    masks[j],
                ]
                old = accum[sensor].get(key)
                if old is None:
                    accum[sensor][key] = new
                else:
                    old[0] += new[0]
                    for k in [1, 2, 5, 6]:
                        old[k] += new[k]
                    old[3] = np.minimum(old[3], new[3])
                    old[4] = np.maximum(old[4], new[4])
                    old[7] |= new[7]
    bins = np.array(sorted(set().union(*(a.keys() for a in accum.values()))), dtype=np.int64)
    x = np.zeros((len(bins), len(feature_names())), np.float32)
    coverage = np.zeros((len(bins), 3), np.uint16)
    index = {b: i for i, b in enumerate(bins)}
    column = 0
    for si, (sensor, _, _) in enumerate(SENSORS):
        width = 4 if sensor != "ppg" else 44
        nstats = 4 if sensor != "ppg" else 3
        for b, (n, total, sq, lo, hi, diff, active, mask) in accum[sensor].items():
            i = index[b]
            mean = total / n
            std = np.sqrt(np.maximum(0, sq / n - mean * mean))
            if sensor == "ppg":
                denom = np.maximum(np.abs(mean), 1)
                values = np.r_[
                    np.sign(mean) * np.log1p(np.abs(mean)), std / denom, diff / n / denom
                ]
            else:
                values = np.r_[mean, std, hi - lo, diff / n]
                values = np.sign(values) * np.log1p(np.abs(values))
            x[i, column : column + width * nstats] = values
            x[i, column + width * nstats : column + width * nstats + 3] = [
                int(mask).bit_count() / 10,
                np.log1p(n),
                (active / n).mean(),
            ]
            coverage[i, si] = mask
        column += width * nstats + 3
    audit["bins"] = len(bins)
    audit["channel_nonzero_rows"] = {
        s: (np.sum([v[6] for v in a.values()], axis=0).astype(int).tolist() if a else [])
        for s, a in accum.items()
    }
    return bins * BIN_MS, x, coverage, audit


def save_recording(path, times, features, coverage):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".tmp", "wb") as f:
        np.savez_compressed(f, times=times, x=features, coverage=coverage)
    Path(str(path) + ".tmp").replace(path)
