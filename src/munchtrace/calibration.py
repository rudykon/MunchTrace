"""Three-parameter development-NLL calibration fusion for Stage III physical evidence."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

DEFAULT_L2 = 0.01
DEFAULT_CLIP_RADIUS = 2.5
DEFAULT_PRIOR_CLIP = (0.001, 0.999)
DEFAULT_HEAD_CLIP = (0.002, 0.998)


def bounded_logodds_residual(
    raw,
    center,
    *,
    clip_radius=DEFAULT_CLIP_RADIUS,
    head_clip=DEFAULT_HEAD_CLIP,
    bounded=True,
    centered=True,
):
    """Compute bounded centered log-odds residual d = clip(logit(p) - logit(center), -r, r)."""
    raw_arr = np.asarray(raw, dtype=np.float64)
    val = logit(np.clip(raw_arr, head_clip[0], head_clip[1]))
    if centered:
        center_arr = np.asarray(center, dtype=np.float64)
        val = val - logit(np.clip(center_arr, head_clip[0], head_clip[1]))
    if bounded:
        val = np.clip(val, -clip_radius, clip_radius)
    return val


def fit_calibration_fusion(
    reference,
    residual,
    y,
    *,
    l2=DEFAULT_L2,
    prior_clip=DEFAULT_PRIOR_CLIP,
    max_iter=50,
    tol=1e-10,
):
    """Fit q_cal = expit(b0 + w_r * logit(r) + w_d * d) by L2-regularized binary cross-entropy.

    The intercept b0 is unpenalized; w_r and w_d carry a small quadratic penalty
    0.5 * l2 * (w_r^2 + w_d^2) on the summed negative log-likelihood.
    """
    xr = logit(np.clip(np.asarray(reference, dtype=np.float64), prior_clip[0], prior_clip[1]))
    xd = np.asarray(residual, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    if xr.shape != xd.shape or xr.shape != yy.shape or xr.ndim != 1:
        raise ValueError("reference, residual, and y must be 1-D arrays of identical length.")
    design = np.column_stack([np.ones_like(xr), xr, xd])
    weights = np.array([0.0, 1.0, 0.2], dtype=np.float64)
    reg_diag = np.array([0.0, float(l2), float(l2)], dtype=np.float64)

    def objective(w):
        z = design @ w
        return float(np.sum(np.logaddexp(0.0, z) - yy * z) + 0.5 * l2 * (w[1] ** 2 + w[2] ** 2))

    for _ in range(max_iter):
        z = design @ weights
        prob = expit(z)
        grad = design.T @ (prob - yy) + reg_diag * weights
        if np.linalg.norm(grad, ord=np.inf) < tol:
            break
        curv = np.maximum(prob * (1.0 - prob), 1e-12)
        hess = (design.T * curv) @ design + np.diag(reg_diag)
        step = np.linalg.solve(hess, grad)
        current = objective(weights)
        alpha = 1.0
        while alpha > 1e-6 and objective(weights - alpha * step) > current:
            alpha *= 0.5
        weights = weights - alpha * step
    return weights


def apply_calibration_fusion(reference, residual, weights, *, prior_clip=DEFAULT_PRIOR_CLIP):
    """Apply fitted 3-parameter calibration fusion weights (b0, w_r, w_d)."""
    b0, w_r, w_d = map(float, weights)
    xr = logit(np.clip(np.asarray(reference, dtype=np.float64), prior_clip[0], prior_clip[1]))
    xd = np.asarray(residual, dtype=np.float64)
    return expit(b0 + w_r * xr + w_d * xd)


def load_calibration_fusion(path):
    """Load locked 3-parameter calibration fusion parameters from JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("b0", "w_r", "w_d"):
        if key not in payload:
            raise ValueError(f"Calibration fusion artifact {path} is missing '{key}'.")
    return payload
