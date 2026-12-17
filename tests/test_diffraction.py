import unittest
import numpy as np
from src.benchmark.synthetic import simulate
from src.diffraction.spots import estimate


class Diffraction(unittest.TestCase):
    def test_rotated_patterns(self):
        for name in ("au", "si", "sto"):
            for angular in (True, False):
                with self.subTest(name=name, angular=angular):
                    image, cell = simulate(
                        np.random.default_rng(42), name, 0.00685, 2000
                    )
                    pred, a = estimate(image, 0.00685, angular)
                    self.assertEqual(pred, name)
                    self.assertAlmostEqual(a, cell, delta=0.02)

    def test_empty(self):
        with self.assertRaisesRegex(ValueError, "Not enough"):
            estimate(np.zeros((256, 256)), 0.00685)

    def test_calibration(self):
        with self.assertRaisesRegex(ValueError, "calibration"):
            estimate(np.ones((256, 256)), np.nan)
