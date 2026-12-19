"""Exercise feature inference on synthetic arrays without reading any recordings."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .detect import bundle_root
from .inference import infer


def generate_inputs(folder):
    """Create two labeled context tables and three aligned query tables."""
    rng = np.random.default_rng(42)
    context = folder / "context"
    query = folder / "query"
    context.mkdir()
    query.mkdir()
    y = np.arange(32, dtype=np.uint8) % 2
    # The context and queries are purely numeric fixtures, without biological meaning.
    rows = rng.normal(0, 0.1, (len(y), 78)) + 2 * y[:, None] - 1
    rows = rows.astype(np.float32)
    for name, width in (("anchors", 44), ("candidates", 78)):
        np.savez(context / name, x=rows[:, :width], y=y, context=np.ones(len(y), dtype=bool))

    times = 10**12 + np.arange(3, dtype=np.int64) * 3_600_000
    intervals = np.column_stack([times, times + 900_000])
    sid = np.full(3, "DEMO")
    features = rng.normal(0, 0.1, (3, 78)) + np.array([1, -1, 1])[:, None]
    features = features.astype(np.float32)
    np.savez(
        query / "anchors", sid=sid[:2], a=intervals[:2], x=features[:2, :44], old=[True, False]
    )
    np.savez(query / "candidates", sid=sid, a=intervals, x=features, orig=[True, True, False])
    np.savez(
        query / "evidence", sid=sid, a=intervals, x=rng.normal(size=(3, 41)).astype(np.float32)
    )
    return context, query


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, help="MunchTrace checkout (default: current directory)"
    )
    parser.add_argument("--output", type=Path, default=Path("runs/demo"))
    args = parser.parse_args()
    root = bundle_root(args.root)
    out = args.output.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Choose a new or empty output directory.")
    with TemporaryDirectory() as tmp:
        context, query = generate_inputs(Path(tmp))
        infer(root, query, out / "predictions", device="cpu", context=context)
    print("Synthetic demo complete. The outputs illustrate the file format only.")


if __name__ == "__main__":
    main()
