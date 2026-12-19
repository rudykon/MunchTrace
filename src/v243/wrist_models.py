"""Reconstruct V184, V186 and V190 wrist evidence from measured waveforms and packets.

The frame descriptors and neural modules below retain the original research implementation.
"""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from catboost import CatBoostClassifier
from scipy.ndimage import uniform_filter1d
from torch import nn


def restore(source, name, times):
    values = np.load(source / (name + "_values.npy"), mmap_mode="r")
    st = np.load(source / (name + "_group_times.npy"), mmap_mode="r")
    off = np.load(source / (name + "_group_offsets.npy"), mmap_mode="r")
    answer = np.zeros((len(times), 150, 3), np.float32)
    observed = np.zeros((len(times), 150), bool)
    if len(st) < 2:
        return answer, observed
    for a in range(0, len(times), 512):
        q = times[a : a + 512, None] + np.arange(150) * 1000 / 15
        i = np.clip(np.searchsorted(st, q, side="right") - 1, 0, len(st) - 2)
        dt = st[i + 1] - st[i]
        valid = (dt <= 500) & (q >= st[i]) & (q < st[i + 1])
        relative = np.clip((q - st[i]) / np.maximum(dt, 1), 0, 1)
        n = off[i + 1] - off[i]
        j = off[i] + np.minimum(n - 1, (relative * n).astype(int))
        answer[a : a + len(q)] = values[j] * valid[:, :, None]
        observed[a : a + len(q)] = valid
    return answer, observed


def tokens(w):
    # Centered unit-RMS waveforms with separate gravity and scale channels.
    acc, gyro, g = w[:, :3], w[:, 3:6], w[:, 8:11, :1]
    dot = lambda x, y: (x * y).sum(1)
    vectors = [
        np.sqrt(dot(acc, acc)),
        np.sqrt(dot(gyro, gyro)),
        dot(acc, g),
        abs(dot(gyro, g)),
        abs(dot(acc, gyro)),
    ]
    features = []
    for v in vectors:
        fv = abs(np.fft.rfft(v - v.mean(1, keepdims=True), axis=1)) ** 2
        denom = fv[:, 1:].sum(1).clip(1.0e-5)
        features.extend([v.mean(1), v.std(1), np.max(v, 1), np.median(abs(np.diff(v, axis=1)), 1)])
        for l, h in ((1, 4), (4, 9), (9, 18), (18, 36)):
            features.append(fv[:, l:h].sum(1) / denom)
    for x in (acc, gyro):
        for lag in (5, 13, 27):
            # Angle reversal and return to the initial position in a wrist-independent frame.
            d1 = x[:, :, lag:-lag] - x[:, :, : -2 * lag]
            d2 = x[:, :, 2 * lag :] - x[:, :, lag:-lag]
            denom = np.sqrt(dot(d1, d1) * dot(d2, d2)).clip(1.0e-3)
            overlap = -dot(d1, d2) / denom
            features.extend([overlap.mean(1), (overlap > 0.65).mean(1)])
    features.extend([w[:, 11, 0], w[:, 12, 0], w[:, 6].mean(1), w[:, 7].mean(1)])
    return np.nan_to_num(np.column_stack(features), posinf=0, neginf=0).astype("f")


def transform(w):
    return np.concatenate([tokens(w[i : i + 1000]) for i in range(0, len(w), 1000)])


class WristNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(0.12))
        self.temporal = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(48, 48, 5, padding=2 * d, dilation=d),
                    nn.GroupNorm(6, 48),
                    nn.GELU(),
                    nn.Dropout(0.12),
                )
                for d in (1, 3, 7)
            ]
        )
        self.local = nn.Linear(48, 2)
        self.episode = nn.Linear(48, 2)

    def forward(self, x):
        h = self.embed(x)
        gesture = self.local(h)
        h = h.transpose(1, 2)
        for block in self.temporal:
            h = h + 0.5 * block(h)
        return torch.cat([gesture, self.episode(h.transpose(1, 2))], 2)


def describe(acc, gyro, amag, gain, validg):
    # Use rotation-invariant magnitudes, gravity-relative motion and first differences.
    acc = acc.astype("float32") / max(amag, 0.01)
    gyro = gyro.astype("float32") / max(gain, 0.001)
    grav = uniform_filter1d(acc, 21, axis=1, mode="nearest")
    dx = acc - grav
    unit = grav / np.linalg.norm(grav, axis=2, keepdims=True).clip(0.2)
    da = np.diff(acc, axis=1, prepend=acc[:, :1])
    dg = np.diff(gyro, axis=1, prepend=gyro[:, :1])
    dg0 = np.diff(grav, axis=1, prepend=grav[:, :1])
    n = lambda a: np.linalg.norm(a, axis=2)
    signed = lambda a: np.sign(a) * np.log1p(np.abs(a))
    z = np.stack(
        (
            np.log1p(20 * n(dx)),
            signed(20 * np.sum(dx * unit, axis=2)),
            np.log1p(20 * n(da)),
            np.log1p(200 * n(dg0)),
            np.log1p(n(gyro) * 0.03),
            signed(np.sum(gyro * unit, axis=2) * 0.03),
            np.log1p(n(dg) * 0.06),
        ),
        axis=1,
    )
    z[:, 4:] *= validg[:, None, None]
    return np.nan_to_num(np.clip(z, -7, 7)).astype("float32")


class ActivityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(7, 40, 7, padding=3),
            nn.GroupNorm(8, 40),
            nn.GELU(),
            nn.AvgPool1d(2),
            nn.Conv1d(40, 48, 7, padding=3),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.AvgPool1d(3),
            nn.Conv1d(48, 48, 5, padding=2),
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )
        self.dense = nn.Sequential(
            nn.Linear(48 * 2 + 7 * 2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 18),
        )

    def forward(self, x):
        h = self.encoder(x)
        return self.dense(torch.cat([h.mean(-1), h.amax(-1), x.mean(-1), x.std(-1)], 1))


def frame_features(a, g, scale, gain, vg):
    z = describe(a, g, scale, gain, vg)
    avg = z.mean(2)
    s = z.std(2)
    freq = np.abs(np.fft.rfft(z - z.mean(2, keepdims=True), axis=2)) ** 2
    spec = np.stack(
        [
            np.log1p(freq[:, :, start:end].mean(2) / 150)
            for start, end in [(1, 4), (4, 10), (10, 20), (20, 37), (37, 70)]
        ],
        2,
    )
    # Gravity direction changes capture large hand raising/lowering patterns irrespective of watch rotation.
    aa = a.reshape(-1, 10, 15, 3).mean(2)
    uu = aa / (np.linalg.norm(aa, axis=2, keepdims=True).clip(0.15 * scale))
    spread = np.linalg.norm(uu - uu.mean(1, keepdims=True), axis=2)
    tilt = np.column_stack(
        (spread.mean(1), spread.max(1), np.linalg.norm(uu[:, 0] - uu[:, -1], axis=1))
    )
    return np.column_stack([avg, s, z.max(2), spec.reshape(len(a), -1), tilt, vg]).astype("float32")


def context(z):
    x = np.array(z["x"], dtype="float32")
    v = z["valid"]
    t = z["t"]
    med = np.median(x[v], axis=0) if v.any() else np.zeros(x.shape[1])
    scale = np.std(x[v], axis=0) if v.any() else np.ones_like(med)
    norm = np.clip((x - med) / np.maximum(scale, 0.08), -4, 6)
    raw = np.column_stack((x, norm)).astype("float32")
    out = np.zeros((len(v), 4 * raw.shape[1]), "float32")
    ix = np.flatnonzero(v)
    for idx in np.split(ix, np.flatnonzero((np.diff(t[ix]) > 12000) | (np.diff(ix) > 1)) + 1):
        if not len(idx):
            continue
        a = raw[idx]
        out[idx] = np.column_stack(
            [a] + [uniform_filter1d(a, n, axis=0, mode="nearest") for n in (3, 9, 27)]
        )
    return out


def select_device(value):
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Select cpu, cuda or auto.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        torch.cuda.set_device(device.index if device.index is not None else 0)
    # Replay the original wrist-model runtime, including its Conv1d precision setting.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    return device


def load_models(directory, device):
    bilateral = torch.load(directory / "bilateral.pt", map_location=device, weights_only=True)
    wrist = WristNet(len(bilateral["mu"])).to(device).eval()
    wrist.load_state_dict(bilateral["state"], strict=True)
    activity = ActivityNet().to(device).eval()
    activity.load_state_dict(
        torch.load(directory / "activity_model.pt", map_location=device, weights_only=True),
        strict=True,
    )
    meal = CatBoostClassifier()
    meal.load_model(str(directory / "meal_classifier.cbm"))
    return wrist, bilateral["mu"], bilateral["sd"], activity, meal


@torch.inference_mode()
def bilateral_scores(wave, times, model, mu, sd, device):
    if len(wave) == 0:
        return np.empty((0, 4), np.float32), np.empty(0, bool)
    x = ((torch.as_tensor(transform(wave), device=device) - mu) / sd).clamp(-6, 6)
    probabilities = np.zeros((len(x), 4), dtype=np.float32)
    valid = wave[:, 6].mean(1) > 0.4
    indices = np.flatnonzero(valid)
    for part in np.split(indices, np.flatnonzero(np.diff(times[indices]) != 10000) + 1):
        for start in range(0, len(part), 24 * 80):
            starts = np.arange(start, min(start + 24 * 80, len(part)), 24)
            local = (starts[:, None] + np.arange(-23, 48)).clip(0, len(part) - 1)
            pred = model(x[part[local]]).sigmoid().cpu().numpy()[:, 23:47]
            for offset, frame in zip(starts, pred):
                n = min(24, len(part) - offset)
                probabilities[part[offset : offset + n]] = frame[:n]
    return probabilities, valid


@torch.inference_mode()
def packet_scores(directory, times, activity, meal, device):
    if len(times) == 0:
        return np.empty((0, 18), np.float16), np.empty((0, 1), np.float32), np.empty(0, bool)
    acc, am = restore(directory, "acc", times)
    gyro, gm = restore(directory, "gyro", times)
    magnitude = np.linalg.norm(acc[::10, ::10], axis=2).ravel()
    scale = np.median(magnitude[magnitude > 0]) if (magnitude > 0).any() else 1.0
    gain = 16.4 if scale > 500 else 1.0
    valid = am.mean(1) >= 0.7
    gyro_valid = gm.mean(1) >= 0.7
    windows = []
    features = []
    for start in range(0, len(times), 240):
        sl = slice(start, start + 240)
        desc = describe(acc[sl], gyro[sl], scale, gain, gyro_valid[sl])
        windows.append(activity(torch.tensor(desc, device=device)).softmax(1).cpu().numpy())
        features.append(frame_features(acc[sl], gyro[sl], scale, gain, gyro_valid[sl]))
    act = np.concatenate(windows)
    act[~valid] = 0
    x = context(dict(x=np.concatenate(features), valid=valid, t=times))
    meal_prob = meal.predict_proba(
        x, task_type="GPU" if device.type == "cuda" else "CPU", thread_count=2
    )[:, 1].astype(np.float32)
    meal_prob[~valid] = 0
    return act.astype(np.float16), meal_prob[:, None], valid


def predict_subject(sensor, packets, models, device):
    wrist, mu, sd, activity, meal = models
    with np.load(sensor, allow_pickle=False) as data:
        t = data["times"]
        wave = data["motion"]
    pt = np.load(packets / "bin_times.npy", allow_pickle=False)
    if not np.array_equal(t, pt):
        raise ValueError(f"Packet and waveform 10-second clocks do not match for {sensor.stem}.")
    b, bv = bilateral_scores(wave, t, wrist, mu, sd, device)
    act, me, valid = packet_scores(packets, pt, activity, meal, device)
    return dict(
        bilateral_t=t + 5000,
        bilateral_p=b,
        bilateral_valid=bv,
        activity_t=pt,
        activity_p=act,
        activity_valid=valid,
        meal_t=pt,
        meal_p=me,
        meal_valid=valid,
    )


def write_npz(path, values):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.savez_compressed(stream, **values)
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def verify(output, reference, subjects):
    allowed = {"bilateral_p": 5e-5, "activity_p": 1e-3, "meal_p": 5e-5}
    rows = {}
    fields = (
        "bilateral_t",
        "bilateral_p",
        "bilateral_valid",
        "activity_t",
        "activity_p",
        "activity_valid",
        "meal_t",
        "meal_p",
        "meal_valid",
    )
    for sid in subjects:
        with (
            np.load(output / (sid + ".npz"), allow_pickle=False) as new,
            np.load(reference / (sid + ".npz"), allow_pickle=False) as orig,
        ):
            stats = {}
            for k in fields:
                left, right = new[k], orig[k]
                if left.shape != right.shape or left.dtype != right.dtype:
                    raise ValueError(f"Incompatible {sid}/{k} shape or dtype.")
                error = float(
                    np.max(np.abs(left.astype(np.float64) - right.astype(np.float64)), initial=0)
                )
                if not np.isfinite(error) or error > allowed.get(k, 0):
                    raise ValueError(f"{sid}/{k} exceeds tolerance, maximum difference {error}.")
                stats[k] = error
            rows[sid] = {"windows": int(len(new["activity_t"])), "errors": stats}
    return {
        "subjects": len(subjects),
        "windows": sum(v["windows"] for v in rows.values()),
        "max_errors": {k: max((v["errors"][k] for v in rows.values()), default=0) for k in fields},
        "per_record": rows,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--input", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--device", default="auto")
    cli.add_argument("--subjects", "--sid", nargs="+")
    cli.add_argument(
        "--compare-to",
        type=Path,
        help="Optional independent reference directory read only after all predictions are written",
    )
    cli.add_argument("--verify-only", action="store_true")
    cli.add_argument("--report", type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    inp = args.input or root / "data/intermediate/official"
    out = args.output or root / "runs/wrist_scores"
    if not args.verify_only and any(
        out.resolve() == (inp / folder).resolve()
        for folder in ("sensors", "packets", "wrist_scores")
    ):
        raise ValueError(
            "Write new predictions outside the input sensor, packet and reference folders."
        )
    if args.compare_to and args.compare_to.resolve() == out.resolve():
        raise ValueError("Prediction and reference directories must be different.")
    if args.verify_only:
        if not args.compare_to:
            cli.error("--verify-only needs --compare-to")
        subjects = args.subjects or sorted(p.stem for p in out.glob("*.npz"))
    else:
        sensors = {p.stem for p in (inp / "sensors").glob("*.npz")}
        packet_dirs = {p.name for p in (inp / "packets").iterdir() if p.is_dir()}
        subjects = args.subjects or sorted(sensors)
        if not (set(subjects) <= sensors and set(subjects) <= packet_dirs) or (
            not args.subjects and sensors != packet_dirs
        ):
            raise ValueError("Sensor and packet subject directories do not agree.")
        out.mkdir(parents=True, exist_ok=True)
        device = select_device(args.device)
        models = load_models(root / "models/wrist", device)
        for sid in subjects:
            values = predict_subject(
                inp / "sensors" / (sid + ".npz"), inp / "packets" / sid, models, device
            )
            write_npz(out / (sid + ".npz"), values)
            print(sid, len(values["activity_t"]), flush=True)
    if not subjects:
        raise ValueError("No input subjects found.")
    if args.compare_to:
        summary = verify(out, args.compare_to, subjects)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({k: v for k, v in summary.items() if k != "per_record"}), flush=True)


if __name__ == "__main__":
    main()
