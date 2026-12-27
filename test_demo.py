import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import demo


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.farms, self.x = demo.simulate()
        self.train, self.model = demo.calibrate(self.farms, self.x)

    def test_design(self):
        self.assertEqual(self.x.shape, (120, 6))
        np.testing.assert_array_equal(self.x, demo.simulate()[1])
        self.assertEqual(set(self.farms[self.train]), set(range(1, 9)))
        self.assertEqual(set(self.farms[~self.train]), {9, 10})
        self.assertEqual(self.train.sum(), 96)

    def test_pca_against_correlation_matrix(self):
        corr = np.corrcoef(self.x[self.train], rowvar=False)
        eigen, loadings = self.model[2:4]
        np.testing.assert_allclose(eigen, np.linalg.eigvalsh(corr)[::-1])
        np.testing.assert_allclose(loadings @ loadings.T, corr, atol=1e-12)
        self.assertAlmostEqual(eigen.sum(), 6)

    def test_selection(self):
        selected = self.model[-1]
        self.assertEqual(selected, [5, 1, 2])
        self.assertEqual(len(set(selected)), int(sum(self.model[2] > 1)))
        for pc, idx in enumerate(selected):
            self.assertEqual(idx, np.argmax(abs(self.model[3][:, pc])))

    def test_held_out_data_never_fit(self):
        modified = self.x.copy()
        modified[~self.train] *= 100
        _, changed = demo.calibrate(self.farms, modified)
        for a, b in zip(self.model, changed):
            np.testing.assert_array_equal(a, b)

    def test_directions_and_clipping(self):
        lo, hi = self.model[:2]
        scores, _, _ = demo.score(np.stack([lo / 2, (lo + hi) / 2, hi * 2]), self.model)
        np.testing.assert_allclose(scores, [[0,0,0,1,1,1], [.5]*6, [1,1,1,0,0,0]])

    def test_aggregation(self):
        scores, full, compact = demo.score(self.x, self.model)
        np.testing.assert_allclose(full, scores.sum(axis=1) / 6)
        np.testing.assert_allclose(compact, (scores[:, 5] + scores[:, 1] + scores[:, 2]) / 3)
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())

    def test_bad_values(self):
        for value in [np.nan, np.inf, -1]:
            x = self.x.copy()
            x[0, 1] = value
            with self.assertRaises(ValueError):
                demo.fit(x)
            with self.assertRaises(ValueError):
                demo.score(x, self.model)

    def test_invalid_training(self):
        for bad in [self.x[:6], np.ones_like(self.x), self.x[:, :-1]]:
            with self.assertRaises(ValueError):
                demo.fit(bad)

    def test_exports(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(demo, "OUT", Path(tmp)):
            demo.main()
            for name, count in [("orchards", 120), ("indicators", 6), ("variance", 6), ("scores", 120)]:
                with (Path(tmp) / (name + ".csv")).open(encoding="utf8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), count)
            self.assertEqual(sum(int(r["outside_calibration"]) for r in rows[:96]), 0)
            self.assertEqual(sum(int(r["outside_calibration"]) for r in rows[96:]), 3)
            self.assertTrue((Path(tmp) / "synthetic_sqi.png").read_bytes().startswith(bytes.fromhex("89504e470d0a1a0a")))
