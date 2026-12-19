"""Detect meal intervals with MunchTrace and write results to a new directory."""

import argparse
import subprocess
import sys
from pathlib import Path


def bundle_root(requested):
    """Use only the selected directory, so adjacent private resources stay separate."""
    root = (requested or Path.cwd()).expanduser().resolve()
    if (
        not (root / "configs/tabicl_context.json").is_file()
        or not (root / "models/tabicl").is_dir()
    ):
        raise ValueError(
            "Provide --root with configs/tabicl_context.json and models/tabicl/. "
            "Run from the MunchTrace checkout or point --root to its location."
        )
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, help="Local resource directory (default: current working directory)"
    )
    parser.add_argument("--start", choices=["raw", "streams", "features"], default="features")
    parser.add_argument("--output", required=True, type=Path, help="A new or empty run directory")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--raw", type=Path, help="Raw cohort directory (default: data/raw/official in the bundle)"
    )
    parser.add_argument(
        "--upstream",
        type=Path,
        help="Detector proposals, sliding-window inputs and dense streams for this cohort",
    )
    parser.add_argument(
        "--context", type=Path, help="Directory with labeled anchor and candidate tables"
    )
    parser.add_argument(
        "--features",
        type=Path,
        help="Query feature directory (default: data/features/official in the bundle)",
    )
    parser.add_argument(
        "--truth", type=Path, help="Optional JSONL event labels for scoring after inference"
    )
    args = parser.parse_args()
    try:
        root = bundle_root(args.root)
    except ValueError as exc:
        parser.error(str(exc))
    out = args.output.resolve()
    if (out.exists() and (not out.is_dir() or any(out.iterdir()))) or args.workers < 1:
        parser.error("Use an empty output directory and at least one worker.")
    out.mkdir(exist_ok=True, parents=True)

    def run(module, *options):
        command = [sys.executable, "-B", "-m", "munchtrace." + module, *map(str, options)]
        subprocess.run(command, check=True)

    device = args.device
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    raw = args.raw.resolve() if args.raw else root / "data/raw/official"
    upstream = args.upstream.resolve() if args.upstream else root / "data/intermediate/official"
    tables = args.features.resolve() if args.features else root / "data/features/official"
    if args.start != "features":
        windows = upstream
        optical = upstream / "optical"
        if args.start == "raw":
            windows = out / "windows"
            run("raw_windows", "--input", raw, "--workers", args.workers, "--output", windows)
            subjects = [p.stem for p in sorted((windows / "sensors").glob("*.npz"))]
            optical = out / "optical"
            run(
                "optical_windows",
                "--input",
                raw,
                "--sensors",
                windows / "sensors",
                "--sid",
                *subjects,
                "--workers",
                args.workers,
                "--output",
                optical,
            )
        wrists = out / "wrist_scores"
        run(
            "wrist_models",
            "--root",
            root,
            "--input",
            windows,
            "--output",
            wrists,
            "--device",
            device,
        )
        tables = out / "features"
        run(
            "prepare_candidates",
            "--root",
            root,
            "--source",
            upstream,
            "--wrist-scores",
            wrists,
            "--sensors",
            windows / "sensors",
            "--optical",
            optical,
            "--output",
            tables,
            "--device",
            device,
        )
    run(
        "inference",
        "--root",
        root,
        "--features",
        tables,
        "--context",
        args.context.resolve() if args.context else root / "data/features/development",
        "--output",
        out / "predictions",
        "--device",
        device,
    )
    if args.truth:
        run(
            "evaluate",
            "--truth",
            args.truth,
            "--predictions",
            out / "predictions/results.csv",
            "--output",
            out / "metrics.json",
        )


if __name__ == "__main__":
    main()
