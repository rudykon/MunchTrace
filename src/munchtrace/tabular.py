"""Offline TabICLv2 context initialization and the two candidate probability stages."""

import gc
import hashlib
import json
import os
from pathlib import Path

import numpy as np

TABICL_NAME = "tabicl-classifier-v2-20260212.ckpt"
TABICL_SHA256 = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_context_config(root):
    path = Path(root) / "configs" / "tabicl_context.json"
    with path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    if config.get("version") != "1.0.0":
        raise ValueError(f"Expected the MunchTrace context configuration in {path}.")
    checkpoint = config["checkpoint"]
    if checkpoint["sha256"] != TABICL_SHA256 or Path(checkpoint["path"]).name != TABICL_NAME:
        raise ValueError(
            "The MunchTrace config must identify the original frozen TabICLv2 checkpoint."
        )
    if config["classifier"]["allow_auto_download"] or config["query_chunk_size"] < 1:
        raise ValueError(
            "Offline inference requires a local model and a positive query chunk size."
        )
    return config


def offline_runtime(root, requested_device):
    """Load the installed TabICL package with online access disabled."""
    config = load_context_config(root)
    checkpoint = root / config["checkpoint"]["path"]
    if not checkpoint.is_file() or checkpoint.stat().st_size < 1024:
        raise FileNotFoundError(
            f"Missing TabICL weights at {checkpoint}. Run 'git lfs pull' in the checkout."
        )
    if sha256(checkpoint) != TABICL_SHA256:
        raise ValueError("TabICLv2 checkpoint does not match the pinned model.")
    for key in (
        "HF_HUB_OFFLINE",
        "HF_HUB_DISABLE_TELEMETRY",
        "HF_HUB_DISABLE_XET",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
    ):
        os.environ[key] = "1"
    import torch

    if not hasattr(torch, "OutOfMemoryError"):
        torch.OutOfMemoryError = torch.cuda.OutOfMemoryError
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = (
        ("cuda:0" if torch.cuda.is_available() else "cpu")
        if requested_device == "auto"
        else requested_device
    )
    if torch.device(device).type not in ("cpu", "cuda"):
        raise ValueError(f"Expected auto, cpu, cuda or cuda:N, got {device}.")
    if torch.device(device).type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but no CUDA device is available.")
        device = "cuda:0" if device == "cuda" else device
        torch.cuda.set_device(torch.device(device))
    import tabicl

    return tabicl.TabICLClassifier, checkpoint, device, config


def _freeze_on_load(model):
    """Freeze the classifier before fitting its cached context."""
    author_load = model._load_model

    def load_frozen():
        author_load()
        model.model_.requires_grad_(False)
        model.model_.eval()

    model._load_model = load_frozen


def context_probability(runtime, x, y, query):
    """8 frozen ensemble members; fit donor preprocessing and KV context on these rows."""
    import torch

    cls, checkpoint, device, config = runtime
    if x.shape[1] not in config["feature_widths"].values() or query.shape[1] != x.shape[1]:
        raise ValueError("Expected matching anchor or candidate context and query feature widths.")
    if len(query) == 0:
        return np.empty(0, dtype=np.float32)
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Training context must contain both binary classes.")
    center = np.median(x, axis=0)
    norm = config["normalization"]
    span = np.quantile(x, norm["upper_quantile"], axis=0) - np.quantile(
        x, norm["lower_quantile"], axis=0
    )
    scale = np.maximum(norm["minimum_scale"], span)

    def normalize(values):
        return ((values - center) / scale).clip(-norm["clip"], norm["clip"]).astype(np.float32)

    model = cls(
        **config["classifier"],
        checkpoint_version=checkpoint.name,
        model_path=str(checkpoint),
        device=device,
    )
    _freeze_on_load(model)
    model.fit(normalize(x), y.astype(np.int64))
    if (
        not np.array_equal(model.classes_, [0, 1])
        or sum(p.numel() for p in model.model_.parameters())
        != config["checkpoint"]["parameter_count"]
    ):
        raise ValueError("Unexpected classifier state or class order.")
    xquery = normalize(query)
    chunk = config["query_chunk_size"]
    scores = np.concatenate(
        [model.predict_proba(xquery[i : i + chunk])[:, 1] for i in range(0, len(xquery), chunk)]
    )
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite TabICL score.")
    del model
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return scores.astype(np.float32)


def candidate_probability(runtime, dev, query_x, original, base_q):
    """Single full-context frozen TabICLv2 Stage II scoring fused with first-level anchor scores."""
    config = runtime[3]
    prior = config["candidate_prior"]
    full = np.flatnonzero(dev["context"])
    prob_full = context_probability(runtime, dev["x"][full], dev["y"][full], query_x)
    reference = np.where(
        original,
        prior["candidate_weight"] * prob_full + prior["anchor_weight"] * base_q,
        prob_full,
    )
    return reference, prob_full
