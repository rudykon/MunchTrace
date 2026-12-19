"""Check the published contracts and the synthetic feature generator."""

import csv
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from munchtrace.demo import generate_inputs
from munchtrace.inference import keys, read_table
from munchtrace.tabular import TABICL_NAME, TABICL_SHA256

ROOT = Path(__file__).resolve().parents[1]


class FormatTests(unittest.TestCase):
    def test_columns(self):
        with (ROOT / "docs/feature_columns.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 163)
        for table, width in [("anchors", 44), ("candidates", 78), ("evidence", 41)]:
            fields = [r for r in rows if r["table"] == table]
            self.assertEqual([int(r["index_0based"]) for r in fields], list(range(width)))
            self.assertEqual(len({r["feature"] for r in fields}), width)

    def test_header_and_event_schema(self):
        lines = (ROOT / "docs/sensor_header.tsv").read_text().splitlines()
        self.assertEqual(len(lines), 1)
        fields = lines[0].split("\t")
        self.assertEqual(fields[:3], ["ACC_TIME", "PPG_TIME", "GYRO_TIME"])
        self.assertEqual(fields[3:47], [f"PPG{i}" for i in range(1, 45)])
        self.assertEqual(fields[47:], ["ACC_X", "ACC_Y", "ACC_Z", "GYRO_X", "GYRO_Y", "GYRO_Z"])
        schema = json.loads((ROOT / "docs/event.schema.json").read_text())
        self.assertEqual(schema["required"], ["externalid", "start_ms", "end_ms"])

    def test_generated_inputs(self):
        with TemporaryDirectory() as tmp:
            context, query = generate_inputs(Path(tmp))
            for name, width in [("anchors", 44), ("candidates", 78)]:
                dev = read_table(context / f"{name}.npz", ("x", "y", "context"), width)
                np.testing.assert_array_equal(np.unique(dev["y"][dev["context"]]), [0, 1])
            base = ("sid", "a", "x")
            anchors = read_table(query / "anchors.npz", (*base, "old"), 44)
            pool = read_table(query / "candidates.npz", (*base, "orig"), 78)
            evidence = read_table(query / "evidence.npz", base, 41)
            self.assertEqual(
                [key for key, orig in zip(keys(pool), pool["orig"]) if orig], keys(anchors)
            )
            self.assertEqual(keys(pool), keys(evidence))

    def test_model_manifest(self):
        model_dir = ROOT / "models"
        rows = (model_dir / "SHA256SUMS").read_text().splitlines()
        hashes = {path: digest for digest, path in (row.split() for row in rows)}
        self.assertEqual(len(hashes), 10)
        self.assertEqual(hashes[f"tabicl/{TABICL_NAME}"], TABICL_SHA256)
        for path, digest in hashes.items():
            with (model_dir / path).open("rb") as stream:
                if path.endswith(".ckpt") and stream.peek(64).startswith(
                    b"version https://git-lfs"
                ):
                    self.skipTest(
                        "Fetch TabICL weights with git lfs pull to check the full manifest"
                    )
                self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(), digest, path)
