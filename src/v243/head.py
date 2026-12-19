"""Supervised 41-feature physical evidence model and 3-parameter calibrated fusion used by V243."""

from pathlib import Path

import torch
from torch import nn

from .calibration import (
    DEFAULT_CLIP_RADIUS,
    DEFAULT_HEAD_CLIP,
    DEFAULT_PRIOR_CLIP,
    apply_calibration_fusion,
    bounded_logodds_residual,
    load_calibration_fusion,
)
from .tabular import sha256

HEAD_SHA256 = "73aa7731ebbe1f38caede87130bd2ff0531967ebed06e97e0dae8e39ddf37083"


class MealHead(nn.Module):
    def __init__(self, n=41):
        super().__init__()
        self.linear = nn.Linear(n, 1)
        self.hidden = nn.Sequential(nn.Linear(n, 18), nn.Tanh(), nn.Linear(18, 1))

    def forward(self, x):
        return (self.linear(x) + self.hidden(x)).flatten()


def score_head(path, x, reference, device, expected_sha=HEAD_SHA256, calibration=None):
    path = Path(path)
    if sha256(path) != expected_sha.lower():
        raise ValueError("The meal-head checkpoint differs from its expected SHA-256.")
    # The verified checkpoint includes NumPy standardization arrays.
    source = torch.load(path, map_location="cpu", weights_only=False)
    model = MealHead().to(device)
    model.load_state_dict(source["model"], strict=True)
    model.eval()
    normalized = ((x - source["mu"]) / source["sd"]).clip(-4, 4)
    with torch.inference_mode():
        p = (
            model(torch.as_tensor(normalized, dtype=torch.float32, device=device))
            .sigmoid()
            .cpu()
            .numpy()
        )
    if calibration is None:
        default_cal = path.parent / "calibration_fusion.json"
        calibration = load_calibration_fusion(default_cal)
    clip_radius = float(calibration.get("clip_radius", DEFAULT_CLIP_RADIUS))
    head_clip = tuple(calibration.get("head_clip", DEFAULT_HEAD_CLIP))
    prior_clip = tuple(calibration.get("prior_clip", DEFAULT_PRIOR_CLIP))
    weights = (float(calibration["b0"]), float(calibration["w_r"]), float(calibration["w_d"]))
    residual = bounded_logodds_residual(
        p, source["center"], clip_radius=clip_radius, head_clip=head_clip
    )
    probability = apply_calibration_fusion(reference, residual, weights, prior_clip=prior_clip)
    return p, weights[2] * residual, probability
