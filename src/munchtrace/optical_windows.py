"""Conditional pulse estimates. Exported columns are not assigned physiological names."""

import numpy as np
from scipy import signal
from scipy.fft import irfft, rfft

FS = 25
WINDOW = 800
NFFT = 1024
NAMES = (
    "reconstructed",
    "pulse_accepted",
    "channel_support",
    "method_agreement",
    "spectral_concentration",
    "autocorrelation",
    "spectral_entropy",
    "relative_ac",
    "relative_diff",
    "dominant_bpm",
    "conditional_pulse_bpm",
    "peak_bpm",
    "channel_mad_bpm",
    "empirical_rate_hz",
)
QUALITY = (0, 1, 2, 3)
WAVEFORM = (4, 5, 6, 7, 8, 9)
PULSE = (10, 11, 12)
SOS = signal.butter(3, [0.5, 4.0], fs=FS, btype="bandpass", output="sos")
FREQ = np.fft.rfftfreq(NFFT, 1 / FS)
BAND = np.flatnonzero((FREQ >= 0.7) & (FREQ <= 3.5))
LAGS = np.arange(int(np.ceil(FS / 3.5)), int(np.floor(FS / 0.7)) + 1)


def packet_segments(t, v, hypothesis="start"):
    """Conservative sample-time hypothesis; reject partial/unstable packets and split gaps."""
    t = np.asarray(t, np.int64)
    v = np.asarray(v, np.float32)
    audit = dict(
        rows=len(t),
        packets=0,
        stable_packets=0,
        modal_packet_rows=0,
        empirical_rate_hz=0.0,
        backward_packet_steps=0,
        usable_seconds=0.0,
        seam_jump_ratio=None,
    )
    if len(t) < 100:
        return [], audit
    starts = np.r_[0, np.flatnonzero(np.diff(t) != 0) + 1]
    counts = np.diff(np.r_[starts, len(t)])
    gt = t[starts]
    dt = np.diff(gt)
    complete = (counts[:-1] >= 4) & (counts[:-1] <= 128) & (dt > 100) & (dt <= 2000)
    if complete.sum() < 3:
        return [], audit
    mode = int(np.bincount(counts[:-1][complete]).argmax())
    sel = complete & (counts[:-1] == mode)
    period = float(np.median(dt[sel] / mode))
    rate = 1000 / period
    audit.update(
        packets=len(starts),
        modal_packet_rows=mode,
        empirical_rate_hz=rate,
        backward_packet_steps=int((dt < 0).sum()),
    )
    if not 10 <= rate <= 100:
        return [], audit
    stable = sel & (np.abs(dt - mode * period) <= 0.2 * mode * period)
    stable = np.r_[stable, False]
    stable[0] = False
    audit["stable_packets"] = int(stable.sum())
    gp = np.repeat(np.arange(len(starts)), counts)
    pos = np.arange(len(t)) - starts[gp]
    use = stable[gp]
    if hypothesis == "distributed":
        periods = np.r_[dt / np.maximum(counts[:-1], 1), period]
        tt = gt[gp] + pos * periods[gp]
    elif hypothesis == "end":
        tt = gt[gp] + (pos - counts[gp] + 1) * period
    else:
        tt = gt[gp] + pos * period
    vv = v.copy() if hypothesis == "reverse" else v
    if hypothesis == "reverse":
        vv = v[starts[gp] + counts[gp] - 1 - pos]
    tt = tt[use]
    vv = vv[use]
    if len(tt) < WINDOW:
        return [], audit
    edges = np.r_[0, np.flatnonzero((np.diff(tt) <= 0) | (np.diff(tt) > 120)) + 1, len(tt)]
    segs = [(tt[a:b], vv[a:b]) for a, b in zip(edges[:-1], edges[1:]) if tt[b - 1] - tt[a] >= 32000]
    audit["usable_seconds"] = sum((x[-1] - x[0]) / 1000 for x, _ in segs)
    # Seam smoothness is a consistency check, not a recovered physical clock.
    j = np.flatnonzero(stable[:-1] & stable[1:])
    if len(j):
        within = np.median(np.abs(np.diff(v[use], axis=0)), axis=0)
        s = np.abs(v[starts[j + 1]] - v[starts[j + 1] - 1])
        active = within > 0
        if active.any():
            audit["seam_jump_ratio"] = float(np.median(s[:, active] / within[active]))
    return segs, audit


def analyze_windows(waves, empirical_rate=25.0):
    """[windows,800,columns] -> fixed descriptors; agreement never proves HR accuracy."""
    a = np.asarray(waves, np.float64)
    if a.ndim != 3 or a.shape[1] != WINDOW:
        raise ValueError("Expected 32s at25Hz")
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite waveform")
    n, _, c = a.shape
    out = np.zeros((n, len(NAMES)), np.float32)
    if not n:
        return out
    dc = np.mean(a, axis=1)
    std = np.std(a, axis=1)
    active = (std > 1e-8) & (np.count_nonzero(a, axis=1) > WINDOW * 0.5)
    rawdiff = np.mean(np.abs(np.diff(a, axis=1)), axis=1)
    f = signal.sosfiltfilt(SOS, a - dc[:, None, :], axis=1)
    f -= f.mean(axis=1, keepdims=True)
    spec = np.abs(rfft(f * np.hanning(WINDOW)[None, :, None], n=NFFT, axis=1)) ** 2
    band = spec[:, BAND, :]
    k = np.argmax(band, axis=1)
    freq = FREQ[BAND[k]]
    p = band / (band.sum(axis=1, keepdims=True) + 1e-30)
    concentration = (p * (np.abs(FREQ[BAND][None, :, None] - freq[:, None, :]) <= 0.15)).sum(axis=1)
    entropy = -(p * np.log(np.maximum(p, 1e-30))).sum(axis=1) / np.log(len(BAND))
    ac = irfft(np.abs(rfft(f, n=2048, axis=1)) ** 2, n=2048, axis=1)
    ac = ac / (ac[:, 0:1, :] + 1e-30)
    acpart = ac[:, LAGS, :]
    local = (acpart >= ac[:, LAGS - 1, :]) & (acpart >= ac[:, LAGS + 1, :])
    strongest = np.max(np.where(local, acpart, -1), axis=1)
    # Earliest strong recurrence avoids choosing two pulse periods merely because
    # an integer sample lag fits the second recurrence more closely.
    ak = np.argmax(local & (acpart >= 0.85 * strongest[:, None, :]), axis=1)
    lag = LAGS[ak]
    av = np.take_along_axis(acpart, ak[:, None, :], axis=1)[:, 0, :]
    left = np.take_along_axis(ac, (lag - 1)[:, None, :], axis=1)[:, 0, :]
    right = np.take_along_axis(ac, (lag + 1)[:, None, :], axis=1)[:, 0, :]
    den = left - 2 * av + right
    delta = np.divide(0.5 * (left - right), den, out=np.zeros_like(den), where=np.abs(den) > 1e-12)
    af = FS / (lag + np.clip(delta, -0.5, 0.5))
    av = np.where(local.any(axis=1), av, 0.0)
    method = (np.abs(freq - af) * 60 <= 6) & (av >= 0.35) & (concentration >= 0.4) & active
    qualities = np.where(active, concentration * np.maximum(av, 0), -1)
    best = qualities.argmax(axis=1)
    for i in range(n):
        valid = active[i]
        if not valid.any():
            continue
        j = int(best[i])
        bpm = freq[i] * 60
        good = method[i]
        center = float(np.median(bpm[good])) if good.any() else float(bpm[j])
        agree = good & (np.abs(bpm - center) <= 6)
        # Recompute once around the largest consensus for differently illuminated fields.
        counts = np.sum((np.abs(bpm[:, None] - bpm[None, :]) <= 6) & good[None, :], axis=1)
        if counts.max():
            ref = int(np.argmax(np.where(good, counts, -1)))
            agree = good & (np.abs(bpm - bpm[ref]) <= 6)
        if agree.any():
            j = int(np.argmax(np.where(agree, qualities[i], -1)))
        peaks, _ = signal.find_peaks(
            f[i, :, j], distance=int(FS / 3.5), prominence=0.4 * np.std(f[i, :, j])
        )
        intervals = np.sort(np.diff(peaks))
        trim = int(len(intervals) * 0.1)
        core = intervals[trim : len(intervals) - trim] if len(intervals) else intervals
        peakrate = 60 * FS / np.mean(core) if len(peaks) >= 5 else 0.0
        median = float(np.median(bpm[agree])) if agree.any() else float(bpm[j])
        accepted = bool(agree.sum() >= 2 and abs(peakrate - median) <= 6)
        mad = float(np.median(np.abs(bpm[agree] - median))) if agree.any() else 0.0
        out[i] = [
            1,
            accepted,
            valid.sum() / c,
            good.sum() / max(valid.sum(), 1),
            concentration[i, j],
            av[i, j],
            entropy[i, j],
            min(std[i, j] / max(abs(dc[i, j]), 1), 100),
            min(rawdiff[i, j] / max(abs(dc[i, j]), 1), 100),
            float(bpm[j]),
            median if accepted else 0.0,
            peakrate if accepted else 0.0,
            mad if accepted else 0.0,
            empirical_rate,
        ]
    return out


def extract_segments(segments, rate):
    times = []
    arrays = []
    for st, sv in segments:
        first = int(np.ceil((st[0] + 16000 - 5000) / 10000)) * 10000
        last = int(np.floor((st[-1] - 16000 - 5000) / 10000)) * 10000
        centers = np.arange(first, last + 1, 10000, dtype=np.int64)
        for a in range(0, len(centers), 48):
            bins = centers[a : a + 48]
            grid = bins[:, None] + 5000 - 16000 + np.arange(WINDOW)[None, :] * 40
            waves = np.stack(
                [
                    np.interp(grid.ravel(), st, sv[:, j]).reshape(-1, WINDOW)
                    for j in range(sv.shape[1])
                ],
                axis=2,
            )
            arrays.append(analyze_windows(waves, rate))
            times.extend(bins)
    if not arrays:
        return np.empty(0, np.int64), np.empty((0, len(NAMES)), np.float32)
    t = np.asarray(times, np.int64)
    x = np.concatenate(arrays)
    # Earlier source occurrence wins; no labels or heart-rate plausibility selection.
    _, idx = np.unique(t, return_index=True)
    return t[idx], x[idx]


# Portable runner for the published official input protocol. Each input file is
# reconstructed separately. A clean ACC/GYRO timestamp grid is supplied by raw_windows.
import argparse
import hashlib
import json
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .raw_io.sanitizer import sanitize_if_needed
from .raw_io.signals import numeric_chunks

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_optical_rows(path):
    stamps, channels = [], []
    row_count = 0
    nonzero = np.zeros(44, np.int64)
    # Parse all 53 columns once to reproduce the raw_windows repair trigger.
    # Only the optical clock and PPG1..44 are used for subsequent extraction.
    for rows in numeric_chunks(path):
        row_count += len(rows)
        t = rows[:, 1]
        valid = (t > 946684800000) & (t < 4102444800000) & (t == np.floor(t))
        optical = rows[valid, 3:47]
        nonzero += np.count_nonzero(optical, axis=0)
        stamps.append(t[valid].astype(np.int64))
        channels.append(optical[:, :20].astype(np.float32))
    if nonzero[20:].any():
        raise ValueError(
            f"PPG21..44 include measured values in {path.name}; this recording does not match the published channel specification."
        )
    t = np.concatenate(stamps) if stamps else np.empty(0, np.int64)
    values = np.concatenate(channels) if channels else np.empty((0, 20), np.float32)
    return t, values, row_count, nonzero


def extract_file(path):
    cleaning = None
    raw_hash = digest(path)
    normalized_hash = raw_hash
    try:
        t, values, rows, nonzero = read_optical_rows(path)
    except ValueError as exc:
        if "Non-finite or malformed numeric row" not in str(exc):
            raise
        # The published compatibility repair operates only on a disposable copy.
        with tempfile.TemporaryDirectory(prefix="munchtrace-optical-repair-") as tmp:
            clean = Path(tmp) / path.name
            shutil.copyfile(path, clean)
            cleaning = sanitize_if_needed(clean)
            if not cleaning["modified"]:
                raise ValueError(f"Could not repair {path.name}") from exc
            normalized_hash = digest(clean)
            t, values, rows, nonzero = read_optical_rows(clean)
    segments, packet_audit = packet_segments(t, values)
    bt, x = extract_segments(segments, packet_audit["empirical_rate_hz"])
    note = dict(
        filename=path.name,
        bytes=path.stat().st_size,
        raw_sha256=raw_hash,
        parsed_sha256=normalized_hash,
        cleaning=cleaning,
        numeric_rows=rows,
        ppg_active_columns=(np.flatnonzero(nonzero) + 1).tolist(),
        grid_candidates=len(bt),
        accepted_pulse_bins=int(x[:, 1].sum()),
        **packet_audit,
    )
    return bt, x, note


def rebuild(sid, files, sensors, output, workers):
    if not files:
        raise ValueError(f"No collect_data*.txt for {sid}")
    dest = output / (sid + ".npz")
    if dest.exists():
        raise FileExistsError(f"Choose a new output directory; {dest} exists.")
    with np.load(sensors, allow_pickle=False) as z:
        times = z["times"]
    if (
        times.ndim != 1
        or times.dtype != np.int64
        or (np.diff(times) <= 0).any()
        or (times % 10000).any()
    ):
        raise ValueError(f"{sid}: expected a strictly increasing int64 10 s grid [ms].")
    x = np.zeros((len(times), len(NAMES)), np.float32)
    owners = np.full(len(times), -1, np.int32)
    notes = []

    def include(job, result):
        ft, fx, note = result
        at = np.searchsorted(times, ft)
        present = at < len(times)
        present[present] &= times[at[present]] == ft[present]
        at, fx = at[present], fx[present]
        use = (owners[at] < 0) & (fx[:, 0] > 0)
        x[at[use]], owners[at[use]] = fx[use], job
        note["owner_index"] = job
        note["new_reconstructed_bins"] = int(use.sum())
        notes.append(note)
        print(
            f"{sid} {job + 1}/{len(files)} {note['filename']} {int(use.sum())} windows", flush=True
        )

    if workers == 1:
        for job, path in enumerate(files):
            include(job, extract_file(path))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            # map returns input order, including when a later upload finishes first.
            for job, result in enumerate(pool.map(extract_file, files)):
                include(job, result)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".munchtrace-", dir=output) as d:
        staged = Path(d) / dest.name
        np.savez_compressed(staged, times=times, x=x, owners=owners)
        staged.rename(dest)
    return dict(
        subject=sid,
        grid_sha256=digest(sensors),
        input_files=len(files),
        grid_bins=len(times),
        reconstructed_bins=int(x[:, 0].sum()),
        accepted_pulse_bins=int(x[:, 1].sum()),
        files=notes,
    )


def verify(output, reference, sid):
    got, want = output / (sid + ".npz"), reference / (sid + ".npz")
    if got.resolve() == want.resolve():
        raise ValueError("Comparison requires separate reconstruction and reference files.")
    with np.load(got, allow_pickle=False) as a, np.load(want, allow_pickle=False) as b:
        if set(a.files) != {"times", "x", "owners"} or set(a.files) != set(b.files):
            raise ValueError("Unexpected output fields")
        stats = {}
        for name in ("times", "x", "owners"):
            u, v = a[name], b[name]
            if u.shape != v.shape:
                raise ValueError(f"{sid}: shape mismatch at {name}")
            stats[name] = dict(
                shape=list(u.shape),
                dtype=str(u.dtype),
                dtype_match=u.dtype == v.dtype,
                equal=bool(np.array_equal(u, v)),
                mismatches=int(np.count_nonzero(u != v)),
                max_abs=float(np.abs(u.astype(np.float64) - v).max(initial=0)),
            )
        cols = {
            name: float(np.abs(a["x"][:, i].astype(np.float64) - b["x"][:, i]).max(initial=0))
            for i, name in enumerate(NAMES)
        }
        accepted = int(a["x"][:, 1].sum())
        observed = int(a["x"][:, 0].sum())
        bins = len(a["times"])
    return dict(
        subject=sid,
        grid_bins=bins,
        reconstructed_bins=observed,
        accepted_pulse_bins=accepted,
        arrays=stats,
        per_feature_max_abs=cols,
        reconstructed_sha256=digest(got),
        reference_sha256=digest(want),
        all_arrays_exact=all(v["equal"] and v["dtype_match"] for v in stats.values()),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Recreate the 14 optical descriptors for each actual ten-second bin from wrist TXT."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data/raw/official",
        help="Directory with one subdirectory per stream.",
    )
    parser.add_argument(
        "--sensors",
        type=Path,
        default=ROOT / "data/intermediate/official/sensors",
        help="raw_windows sensors directory containing <sid>.npz with times in milliseconds.",
    )
    parser.add_argument(
        "--sid", required=True, nargs="+", help="One or more exact stream directory names."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Destination for reconstructed <sid>.npz files."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of TXT files processed concurrently (merging remains in filename order).",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Optional post-reconstruction comparison with a separate directory.",
    )
    parser.add_argument(
        "--report", type=Path, help="Optional input audit and array comparison in JSON."
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if len(set(args.sid)) != len(args.sid):
        parser.error("duplicate --sid")
    protected = [ROOT / p for p in ("data", "src", "models", "vendor", "configs")]
    protected.extend([args.input.resolve(), args.sensors.resolve()])
    if args.reference:
        protected.append(args.reference.resolve())
    paths = [args.output.resolve()] + ([args.report.resolve()] if args.report else [])
    for path in paths:
        if any(path == p or path.is_relative_to(p) for p in protected):
            parser.error(
                "Output must be separate from published data, models, source, and reference."
            )
    if args.report and args.report.exists():
        parser.error("Choose a new report path.")
    summaries = []
    for sid in args.sid:
        if sid in {".", ".."} or Path(sid).name != sid:
            parser.error(f"Invalid stream identifier {sid!r}")
        # Official protocol sorts the incoming filenames lexicographically.
        files = sorted((args.input / sid).glob("collect_data*.txt"))
        summary = rebuild(sid, files, args.sensors / (sid + ".npz"), args.output, args.workers)
        if args.reference:
            summary["comparison"] = verify(args.output, args.reference, sid)
        summaries.append(summary)
    passed = all(s.get("comparison", {}).get("all_arrays_exact", True) for s in summaries)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(
                dict(
                    method="MunchTrace raw optical TXT replay",
                    features=list(NAMES),
                    wave_channels=list(range(1, 21)),
                    participants=summaries,
                    reference_used_only_after_extraction=bool(args.reference),
                    annotations_used=False,
                ),
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if not passed:
        raise SystemExit(
            "The published reference comparison found differences; inspect the report."
        )


if __name__ == "__main__":
    main()
