"""Compare newly parsed raw windows and their integer packet contents to a frozen reference."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare_array(new, old):
    assert new.shape == old.shape and new.dtype == old.dtype, (
        new.shape,
        old.shape,
        new.dtype,
        old.dtype,
    )
    same = np.array_equal(new, old)
    if same:
        error = 0.0
    else:
        error = float(np.max(np.abs(new.astype(float) - old.astype(float)), initial=0))
    return dict(
        shape=list(new.shape),
        dtype=str(new.dtype),
        equal=bool(same),
        maximum_absolute_difference=error,
    )


def compare(fresh, sensors, packets, subjects):
    results = {}
    for sid in subjects:
        motion = {}
        with (
            np.load(fresh / "sensors" / (sid + ".npz")) as run,
            np.load(sensors / (sid + ".npz")) as ref,
        ):
            assert set(("times", "raw", "motion", "coverage")).issubset(run.files) and set(
                ("times", "raw", "motion", "coverage")
            ).issubset(ref.files)
            for k in run.files:
                if k in ref.files:
                    motion[k] = compare_array(run[k], ref[k])
        ps = {}
        for name in [
            "bin_times",
            *(
                f"{s}_{k}"
                for s in ("acc", "gyro")
                for k in ("group_times", "group_offsets", "values", "bin_offsets")
            ),
        ]:
            p = packets / sid / (name + ".npy")
            if p.is_file():
                ps[name] = compare_array(
                    np.load(fresh / "packets" / sid / p.name, mmap_mode="r"),
                    np.load(p, mmap_mode="r"),
                )
            elif not name.endswith("bin_offsets"):
                raise FileNotFoundError(p)
        receipt = json.loads((fresh / "receipts" / (sid + ".json")).read_text())
        results[sid] = dict(
            source_files=receipt["source_files"],
            bins=receipt["bins"],
            raw_rows=receipt["all_sensor_rows"],
            sanitization=receipt["cleaned"],
            sensors=motion,
            packets=ps,
        )
    assert all(
        v["equal"] for r in results.values() for t in ("sensors", "packets") for v in r[t].values()
    ), results
    return dict(bit_exact=True, check="shape, dtype and all elements", results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--reference-sensors", type=Path, required=True)
    parser.add_argument("--reference-packets", type=Path, required=True)
    parser.add_argument("--sid", nargs="+", required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = compare(args.replay, args.reference_sensors, args.reference_packets, args.sid)
    text = json.dumps(report, indent=2) + "\n"
    if args.json:
        args.json.write_text(text)
    print(text)
