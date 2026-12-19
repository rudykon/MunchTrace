"""Original frozen V35 packet-grid transformation and its V32 and decode dependencies."""

import numpy as np
from scipy.ndimage import median_filter

GRID_MS = np.arange(200, 9800, 100, dtype=np.float64)


def continuous_slices(times, valid=None, bin_ms=10000):
    if valid is None:
        valid = np.ones(len(times), bool)
    indices = np.flatnonzero(valid)
    if not len(indices):
        return []
    cuts = np.r_[
        0,
        np.flatnonzero((np.diff(indices) > 1) | (np.diff(times[indices]) != bin_ms)) + 1,
        len(indices),
    ]
    return [(int(indices[a]), int(indices[b - 1]) + 1) for a, b in zip(cuts[:-1], cuts[1:])]


def normalize_motion(values, observed):
    values = np.asarray(values, np.float64)
    observed = np.asarray(observed, bool)
    assert values.shape[-2:] == (96, 6) and observed.shape == values.shape[:-1] + (2,)
    result = np.zeros(values.shape[:-1] + (8,), np.float32)
    for sensor in range(2):
        x = values[..., sensor * 3 : sensor * 3 + 3]
        mask = observed[..., sensor, None]
        count = mask.sum(-2, keepdims=True)
        mean = np.sum(x * mask, axis=-2, keepdims=True) / np.maximum(count, 1)
        centered = (x - mean) * mask
        energy = np.sum(centered**2, axis=(-2, -1), keepdims=True) / np.maximum(count, 1)
        scale = np.sqrt(energy)
        # Relative roundoff tolerance distinguishes a constant vector from noise.
        amplitude = np.sqrt(
            np.sum(x * x * mask, axis=(-2, -1), keepdims=True) / np.maximum(count, 1)
        )
        active = scale > np.maximum(amplitude * 1e-10, np.finfo(np.float64).tiny)
        normalized = np.divide(centered, scale, out=np.zeros_like(centered), where=active)
        result[..., sensor * 3 : sensor * 3 + 3] = normalized
        result[..., 6 + sensor] = observed[..., sensor]
    assert np.isfinite(result).all()
    return result


def one_grid(start, times, values, offsets):
    out = np.zeros((96, 3), np.float64)
    if not len(times):
        return out, False
    t = np.asarray(times, np.int64) - int(start)
    assert np.all(np.diff(t) > 0) and t[0] >= 0 and t[-1] < 10000
    counts = np.diff(offsets)
    assert np.all(counts > 0) and offsets[0] == 0 and offsets[-1] == len(values)
    right = np.searchsorted(t, GRID_MS, side="left")
    clipped = np.minimum(right, len(t) - 1)
    left = np.maximum(right - 1, 0)
    support = (t[clipped] == GRID_MS) | (
        (right > 0) & (right < len(t)) & (t[clipped] - t[left] <= 500)
    )
    if not support.all():
        return out, False
    means = np.add.reduceat(np.asarray(values, np.float64), offsets[:-1], axis=0) / counts[:, None]
    for k in range(3):
        out[:, k] = np.interp(GRID_MS, t, means[:, k])
    return out, True


def represent(grid, complete, times):
    """Missing GYRO drops its full triad; incomplete ACC gets no motion token."""
    n = len(grid)
    observed = np.repeat(complete[:, None], 96, axis=1)
    dynamic = normalize_motion(grid, observed).transpose(0, 2, 1)
    mean = grid.mean(1)
    centered = grid - mean[:, None]
    rms = np.sqrt(np.mean(np.sum(centered.reshape(n, 96, 2, 3) ** 2, axis=-1), axis=1))
    gravity = np.linalg.norm(mean[:, :3], axis=1)
    unit = np.divide(
        mean[:, :3],
        gravity[:, None],
        out=np.zeros_like(mean[:, :3]),
        where=gravity[:, None] > 1e-12,
    )
    acc = np.divide(rms[:, 0], gravity, out=np.zeros(n), where=gravity > 1e-12)
    gyro = np.zeros(n)
    for a, b in continuous_slices(times, complete.all(1)):
        typical = median_filter(rms[a:b, 1], size=7, mode="nearest")
        gyro[a:b] = np.divide(rms[a:b, 1], typical, out=np.zeros(b - a), where=typical > 1e-12)
    context = np.column_stack([unit, np.log1p(acc), np.log1p(gyro)]).astype(np.float32)
    result = np.concatenate([dynamic, np.repeat(context[:, :, None], 96, axis=2)], axis=1)
    result[~complete[:, 0]] = 0
    assert result.shape == (n, 13, 96) and np.isfinite(result).all()
    return result
