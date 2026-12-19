"""Numerical transforms used in the anchor, candidate and physical evidence feature tables."""

from collections import defaultdict

import numpy as np
import torch
from scipy.stats import rankdata

MS = MIN = 60000
DAY = 86400000


SOURCES = ("optical", "sliding", "daily")


def iou(left, right):
    inter = np.maximum(
        0,
        np.minimum(left[:, None, 1], right[None, :, 1])
        - np.maximum(left[:, None, 0], right[None, :, 0]),
    )
    return inter / np.maximum(1, np.diff(left) + np.diff(right).T - inter)


def series(t, pp, motion, device):
    # Percentiles of movement quantities use input signals only; response statistics below
    # are estimated without samples from the query day.
    m = np.stack([rankdata(col) / len(col) for col in motion.T], 1)
    intensity = m[:, [1, 2, 5, 6]].mean(1)
    quality = np.column_stack([pp[:, 2:4], (pp[:, 13] - 25).clip(-5, 5) / 5])
    phase = np.pi * 2 * t / DAY
    basis = [
        np.ones(len(t)),
        m,
        m**2,
        intensity**3,
        quality,
        quality**2,
        np.sin(phase),
        np.cos(phase),
        intensity[:, None] * quality,
    ]
    for minutes in (1, 5, 15):
        # Clock-based prior activity summaries do not close acquisition gaps.
        l = np.searchsorted(t, t - minutes * MIN)
        r = np.arange(len(t)) + 1
        cf = np.r_[0.0, np.cumsum(intensity)]
        avg = (cf[r] - cf[l]) / np.maximum(1, r - l)
        basis.extend([avg, avg**2, intensity * avg, (r - l) / max(1, minutes * 6)])
    design = np.column_stack(basis).astype("float32")
    y = pp[:, [4, 5, 6, 7, 8, 9, 10, 11, 12]]
    z = np.zeros_like(y, dtype="float32")
    avail = np.zeros_like(y, dtype="float32")
    days = (t + 8 * 3600000) // DAY
    fits = 0
    for day in np.unique(days):
        for cols, valid in [(slice(0, 6), pp[:, 0] > 0.5), (slice(6, 9), pp[:, 1] > 0.5)]:
            train = (days != day) & valid
            query = (days == day) & valid
            if train.sum() < 80 or query.sum() == 0:
                continue
            X = design[train]
            Y = y[train, cols]
            # Cross-day nuisance regression is unsupervised with respect to meals.
            median = np.median(Y, 0)
            scale = np.maximum(1e-3, np.quantile(Y, 0.85, axis=0) - np.quantile(Y, 0.15, axis=0))
            Y = ((Y - median) / scale).clip(-5, 5)
            xm = X[:, 1:].mean(0)
            xs = X[:, 1:].std(0).clip(0.035)

            def cov(a):
                return np.c_[np.ones(len(a)), ((a[:, 1:] - xm) / xs).clip(-5, 5)]

            xt = torch.as_tensor(cov(X), dtype=torch.float64, device=device)
            yt = torch.as_tensor(Y, dtype=torch.float64, device=device)
            # Robust joint IRLS limits influence of large movement artifacts.
            eye = torch.eye(xt.shape[1], dtype=torch.float64, device=device) * 0.030 * len(xt)
            eye[0, 0] = 0.003
            weights = torch.ones((len(xt), 1), dtype=torch.float64, device=device)
            for _ in range(3):
                wxt = xt * weights
                coef = torch.linalg.solve(xt.T @ wxt + eye, wxt.T @ yt)
                err = torch.mean(abs(yt - xt @ coef), 1, keepdim=True)
                weights = (0.7 / err.clamp_min(0.01)).clamp(max=1)
            qx = torch.as_tensor(cov(design[query]), dtype=torch.float64, device=device)
            residual = ((y[query, cols] - median) / scale - (qx @ coef).cpu().numpy()).clip(-4, 4)
            z[query, cols] = residual
            avail[query, cols] = 1
            fits += 1
    return z, avail, fits


def summary(t, x, valid, l, h):
    if x.ndim == 1:
        x = x[:, None]
    mask = np.broadcast_to(valid, x.shape)
    cnt = np.vstack([np.zeros(x.shape[1]), mask.cumsum(0)])
    cs = np.vstack([np.zeros(x.shape[1]), np.cumsum(x * mask, 0, dtype="float64")])
    i, j = np.searchsorted(t, l), np.searchsorted(t, h)
    n = cnt[j] - cnt[i]
    return (cs[j] - cs[i]) / n.clip(1), (n / ((h - l)[:, None] / 10000).clip(1)).clip(0, 1)


def averages(t, x, mask, lo, hi):
    l, h = np.searchsorted(t, lo), np.searchsorted(t, hi)
    xx = np.r_[np.zeros((1, x.shape[1])), np.cumsum(x * mask, axis=0, dtype="d")]
    nn = np.r_[np.zeros((1, x.shape[1])), np.cumsum(mask, axis=0, dtype="d")]
    return (xx[h] - xx[l]) / (nn[h] - nn[l]).clip(1)


def sparse(a, q, floor):
    order = np.flatnonzero(q >= floor)
    order = order[np.argsort(-q[order], kind="stable")]
    while len(order):
        j = order[0]
        yield j
        other = order[1:]
        keep = (np.abs(a[other].mean(1) - a[j].mean()) >= 13 * MS) & (
            iou(a[j : j + 1], a[other])[0] <= 0.15
        )
        order = other[keep]


def candidate_pool(arr, banks):
    ids = {s: g for s, g in zip(arr["sid"], arr["group"])}
    sids = arr["sid"].tolist()
    boxes = arr["a"].tolist()
    origin = ["anchor"] * len(boxes)
    kept = defaultdict(list)
    for sid, a in zip(sids, boxes):
        kept[ids[sid]].append(a)
    for k in SOURCES:
        for r in sorted(banks[k], key=lambda r: (-r["q"], r["sid"], *r["a"])):
            s = r["sid"]
            g = ids[s]
            a = r["a"]
            old = np.array(kept[g], dtype="int64").reshape(-1, 2)
            if len(old) and (
                (np.abs(old.mean(1) - a.mean()) < 8 * MS).any() or (iou(a[None], old) > 0.17).any()
            ):
                continue
            old_a = a.tolist()
            kept[g].append(old_a)
            sids.append(s)
            boxes.append(old_a)
            origin.append(k)
    return np.array(sids), np.array(boxes), np.array(origin)


def support(source, sid, a):
    take = source["sid"] == sid
    b = source["a"][take]
    p = source["q"][take]
    out = np.zeros((len(a), 5))
    if len(b):
        ov = iou(a, b)
        dx = (b.mean(1)[None, :] - a.mean(1)[:, None]) / MS
        w = ov * p[None, :]
        j = w.argmax(1)
        i = np.arange(len(a))
        rank = rankdata(p) / len(p)
        out[:] = np.column_stack(
            [
                w[i, j],
                np.max(p[None, :] * np.exp(-0.5 * (dx / 13) ** 2), axis=1),
                ov.max(1),
                rank[j] * ov[i, j],
                np.clip(dx[i, j] / 20, -2, 2) * ov[i, j],
            ]
        )
    return out
