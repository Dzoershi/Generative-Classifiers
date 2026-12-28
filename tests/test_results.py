"""Cross-check exported tables without retraining or assuming fixed model accuracy."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return pd.read_csv(ROOT / f"{name}.csv")


class ResultTests(unittest.TestCase):
    def test_detection_population(self):
        attacks = read("attacks")
        detected = read("detection").query("attack != 'Clean'")
        keys = ["model", "attack", "epsilon"]
        rows = detected.merge(attacks, on=keys, validate="many_to_one")
        self.assertEqual(len(rows), 70)
        self.assertFalse(rows.duplicated(keys + ["detector"]).any())
        np.testing.assert_allclose(rows.n, 10000 - 100 * rows.accuracy, atol=1e-6)
        np.testing.assert_allclose(rows.rate, rows.micro)

    def test_reference_design(self):
        frame = read("reference_audit")
        expected = {(m, e, loss, draws)
                    for m in ("CNN", "GBY", "GBZ")
                    for e in (.1, .2, .3)
                    for loss in ("ce", "margin")
                    for draws in ((1,) if m == "CNN" else (1, 10))}
        keys = frame[["model", "epsilon", "loss", "eot"]]
        self.assertCountEqual(keys.itertuples(index=False, name=None), expected)
        self.assertTrue((frame.n == 2000).all())
        self.assertTrue(frame.accuracy.between(0, 100).all())
        np.testing.assert_array_equal(frame.k, np.where(frame.model == "CNN", 1, 10))

    def test_transfer_and_objectives(self):
        pgd = read("attacks").query("attack == 'PGD'")
        rows = read("transfer").merge(pgd, on=["model", "epsilon"], validate="one_to_one")
        self.assertEqual(len(rows), 10)
        np.testing.assert_allclose(rows.white, rows.accuracy)
        np.testing.assert_allclose(rows.grey - rows.white, rows.gap, atol=1e-8)
        obj = read("objectives")
        np.testing.assert_allclose(obj.ce - obj.margin, obj.gap, atol=1e-8)

    def test_fashion_protocol(self):
        frame = read("fashion_training")
        self.assertEqual(len(frame), 21)
        np.testing.assert_allclose(frame.n_wrong, 2000 - 20 * frame.accuracy, atol=1e-6)
        np.testing.assert_array_equal(frame.eot, np.where(frame.model.str.startswith("CNN"), 1, 10))
