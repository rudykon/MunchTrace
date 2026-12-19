"""Label-free multisets of raw joint XYZ observations at recorded timestamps.

No within-group order, physical unit conversion, signal filtering or invented
sample time. Canonical lexicographic storage makes replay/permutation checks
exact; repeated identical observations within a file keep their multiplicity.
"""

from pathlib import Path

import numpy as np

from .overlap import _union_samples
from .signals import numeric_chunks

SENSORS = ((0, slice(47, 50)), (2, slice(50, 53)))


def canonical_groups(times, values, bin_times):
    order = np.lexsort((values[:, 2], values[:, 1], values[:, 0], times))
    times, values = times[order], values[order]
    starts = np.r_[0, np.flatnonzero(np.diff(times)) + 1] if len(times) else np.empty(0, np.int64)
    offsets = np.r_[starts, len(times)].astype(np.int64)
    group_times = times[starts]
    bins = np.searchsorted(bin_times, group_times // 10000 * 10000)
    if len(bins) and (
        np.any(bins >= len(bin_times))
        or not np.array_equal(bin_times[bins], group_times // 10000 * 10000)
    ):
        raise ValueError("Raw group outside bound task grid")
    group_bins = np.searchsorted(bins, np.arange(len(bin_times) + 1)).astype(np.int64)
    dtype = (
        np.float32
        if np.array_equal(values.astype(np.float32).astype(np.float64), values)
        else np.float64
    )
    return {
        "values": values.astype(dtype),
        "group_times": group_times,
        "group_offsets": offsets,
        "bin_offsets": group_bins,
    }


def group_summary(arrays, bin_times):
    gt, offsets, bo = (arrays[k] for k in ("group_times", "group_offsets", "bin_offsets"))
    counts = np.diff(offsets)
    sample_counts = offsets[bo[1:]] - offsets[bo[:-1]]
    coverage = np.zeros(len(bin_times), np.uint16)
    if len(gt):
        bins = np.searchsorted(bin_times, gt // 10000 * 10000)
        bits = (1 << ((gt % 10000) // 1000)).astype(np.uint16)
        np.bitwise_or.at(coverage, bins, bits)
    return (
        sample_counts,
        coverage,
        {
            "observations": int(offsets[-1]),
            "groups": len(gt),
            "nonempty_bins": int((np.diff(bo) > 0).sum()),
            "group_size_max": int(counts.max()) if len(counts) else 0,
            "group_size_median": float(np.median(counts)) if len(counts) else 0,
            "value_dtype": str(arrays["values"].dtype),
        },
    )


def extract_subject(sources, bin_times, coverage, raw_logcounts):
    multiplicity = np.zeros((len(bin_times), 2), np.int32)
    for s in sources:
        idx = np.searchsorted(bin_times, s["times"])
        np.testing.assert_array_equal(bin_times[idx], s["times"])
        np.add.at(multiplicity, idx, s["coverage"][:, :2] != 0)
    overlaps = [bin_times[multiplicity[:, si] > 1] // 10000 for si in range(2)]
    ordinary = [[[], []] for _ in range(2)]
    overlap_rows = [{int(b): [] for b in overlaps[si]} for si in range(2)]
    raw_rows = 0
    backward = [0, 0]
    for source in sorted(sources, key=lambda s: (s["sha256"], str(s["path"]))):
        retained = [[[], []] for _ in range(2)]
        previous = {}
        for rows in numeric_chunks(source["path"], source.get("offset")):
            raw_rows += len(rows)
            for si, (ti, columns) in enumerate(SENSORS):
                good = (rows[:, ti] > 946684800000) & (rows[:, ti] < 4102444800000)
                stamp = rows[good, ti]
                if np.any(stamp != np.floor(stamp)):
                    raise ValueError("Source timestamp is not integer milliseconds")
                t, v = stamp.astype(np.int64), rows[good, columns]
                if not len(t):
                    continue
                backward[si] += int((np.diff(np.r_[previous.get(si, t[0]), t]) < 0).sum())
                previous[si] = t[-1]
                take = np.isin(t // 10000, overlaps[si])
                for destination, data in zip(ordinary[si], (t[~take], v[~take])):
                    destination.append(data.copy())
                for destination, data in zip(retained[si], (t[take], v[take])):
                    destination.append(data.copy())
        for si in range(2):
            if not retained[si][0]:
                continue
            t, v = [np.concatenate(x) for x in retained[si]]
            bins = t // 10000
            order = np.argsort(bins, kind="stable")
            bins, t, v = bins[order], t[order], v[order]
            starts = np.r_[0, np.flatnonzero(np.diff(bins)) + 1] if len(bins) else []
            for a, b in zip(starts, np.r_[starts[1:], len(bins)]):
                overlap_rows[si][int(bins[a])].append((t[a:b], v[a:b], np.zeros_like(v[a:b])))
    arrays, audit = [], []
    for si in range(2):
        before = after = 0
        for rows in overlap_rows[si].values():
            (t, v, _), count = _union_samples(rows)
            ordinary[si][0].append(t)
            ordinary[si][1].append(v)
            before += count
            after += len(t)
        t = np.concatenate(ordinary[si][0]) if ordinary[si][0] else np.empty(0, np.int64)
        v = np.concatenate(ordinary[si][1]) if ordinary[si][1] else np.empty((0, 3), np.float64)
        current = canonical_groups(t, v, bin_times)
        counts, cov, summary = group_summary(current, bin_times)
        np.testing.assert_array_equal(cov, coverage[:, si])
        np.testing.assert_allclose(np.log1p(counts), raw_logcounts[:, si], rtol=1e-6, atol=1e-6)
        arrays.append(current)
        audit.append(
            {
                **summary,
                "overlap_input_rows": before,
                "overlap_retained_rows": after,
                "within_file_backward_steps": backward[si],
                "coverage_count_matches_v2": True,
            }
        )
    return arrays, {"raw_rows_scanned": raw_rows, "sensors": audit}


def save_arrays(directory, bin_times, arrays):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "bin_times.npy", bin_times)
    for si, name in enumerate(("acc", "gyro")):
        for key, value in arrays[si].items():
            np.save(directory / (name + "_" + key + ".npy"), value)


def load_arrays(directory):
    directory = Path(directory)
    return {p.stem: np.load(p, mmap_mode="r", allow_pickle=False) for p in directory.glob("*.npy")}
