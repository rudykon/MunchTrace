"""Run locally with synthetic inputs and without model weights."""

import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from munchtrace.calibration import apply_calibration_fusion, bounded_logodds_residual
from munchtrace.detect import bundle_root
from munchtrace.evaluate import evaluate, load_events
from munchtrace.inference import aligned_positions, keys, read_table, write_outputs
from munchtrace.raw_io.motion import one_grid
from munchtrace.tabular import load_context_config


class EventTests(unittest.TestCase):
    def test_strict_iou_boundary(self):
        reference = [("A", 0, 100)]
        self.assertEqual(evaluate(reference, [("A", 0, 25)])["tp"], 0)
        self.assertEqual(evaluate(reference, [("A", 0, 26)])["tp"], 1)

    def test_exact_record_and_one_to_one_matching(self):
        reference = [("A", 0, 100), ("B", 0, 100)]
        predictions = [("A", 0, 100), ("A", 0, 100)]
        result = evaluate(reference, predictions)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 1))
        self.assertEqual(result["f1"], 0.5)

    def test_maximum_matching_can_reassign_an_event(self):
        reference = [("A", 0, 10), ("A", 10, 20)]
        predictions = [("A", 0, 18), ("A", 0, 4)]
        self.assertEqual(evaluate(reference, predictions)["tp"], 2)

    def test_empty_input(self):
        self.assertEqual(evaluate([], [])["f1"], 0)
        self.assertEqual(evaluate([("A", 0, 5)], [])["fn"], 1)

    def test_output_formats_agree_and_filter_candidates(self):
        start = 10**12
        table = {"sid": np.array(["A", "B"]), "a": start + np.arange(4).reshape(2, 2)}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_outputs(root, table, {"keep": np.array([True, False])})
            for name in ("predictions.jsonl", "results.csv"):
                self.assertEqual(load_events(root / name), [("A", start, start + 1)])


class FeatureTests(unittest.TestCase):
    def test_candidate_alignment(self):
        first, second = ("A", 0, 1), ("B", 0, 1)
        np.testing.assert_array_equal(aligned_positions([first, second], [second, first]), [1, 0])
        with self.assertRaises(ValueError):
            aligned_positions([first], [second])
        with self.assertRaises(ValueError):
            keys({"sid": ["A", "A"], "a": [(0, 1), (0, 1)]})

    def test_reject_nonfinite_features(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "features.npz"
            np.savez(path, x=np.full((1, 41), np.nan, dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "finite"):
                read_table(path, ("x",), 41)

    def test_calibration_is_bounded(self):
        residual = bounded_logodds_residual([0, 0.5, 1], 0.5)
        np.testing.assert_allclose(residual, [-2.5, 0, 2.5])
        prior = np.array([0.1, 0.5, 0.9])
        np.testing.assert_allclose(apply_calibration_fusion(prior, residual, [0, 1, 0]), prior)

    def test_motion_grid_rejects_gaps(self):
        times = np.arange(0, 10000, 100)
        for t, expected in [(times, True), (np.delete(times, np.s_[20:40]), False)]:
            grid, valid = one_grid(0, t, np.ones((len(t), 3)), np.arange(len(t) + 1))
            self.assertEqual(valid, expected)
            self.assertEqual(grid.shape, (96, 3))
            np.testing.assert_array_equal(grid, float(expected))


class ResourceTests(unittest.TestCase):
    def test_config_is_offline(self):
        config = load_context_config(Path(__file__).resolve().parents[1])
        self.assertFalse(config["classifier"]["allow_auto_download"])

    def test_no_implicit_parent_lookup(self):
        with TemporaryDirectory() as directory:
            parent = Path(directory).resolve()
            (parent / "configs").mkdir()
            (parent / "configs/tabicl_context.json").touch()
            (parent / "models/tabicl").mkdir(parents=True)
            child = parent / "child"
            child.mkdir()
            with chdir(child):
                with self.assertRaises(ValueError):
                    bundle_root(None)
                self.assertEqual(bundle_root(parent), parent)


if __name__ == "__main__":
    unittest.main()
