"""Numerical checks of image registration independent of TEM-view."""

import unittest
from unittest.mock import patch
import numpy as np
from scipy.ndimage import gaussian_filter, rotate, shift, affine_transform
from src.diffraction.registration import register
from src.benchmark.geometry import transformed


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        a = np.zeros((256, 256))
        for y, x in [(63, 119), (191, 135), (102, 78), (152, 176)]:
            a[y, x] = 1
        self.ref = gaussian_filter(a, 1.3)

    def test_scale_and_rotation(self):
        for factor, degree in ((0.992, -8), (1.008, 13)):
            # Apply the two transforms separately with cubic interpolation.
            scaled = affine_transform(
                self.ref, np.eye(2) * factor, offset=127.5 * (1 - factor)
            )
            image = np.maximum(rotate(scaled, degree, reshape=False), 0)
            cell, angle, *_ = register(172 * image, self.ref, 0.007, 4.0)
            self.assertAlmostEqual(cell, 4.0 * factor, delta=0.003)
            self.assertAlmostEqual(angle, degree, delta=0.04)

    def test_off_center(self):
        image = shift(
            rotate(self.ref, 4, reshape=False, order=1), [0.65, -0.55], order=1
        )
        cell, angle, _, dy, dx = register(image, self.ref, 0.007, 4.0)
        np.testing.assert_allclose([dy, dx], [0.65, -0.55], atol=0.06)
        self.assertAlmostEqual(cell, 4.0, delta=0.003)
        self.assertAlmostEqual(angle, 4.0, delta=0.04)

    def test_benchmark_direction(self):
        np.testing.assert_allclose(
            transformed(self.ref, 8, 1, np.zeros(2), 1),
            rotate(self.ref, 8, order=1, reshape=False),
            atol=1e-12,
        )

    def test_no_supported_peaks(self):
        with self.assertRaisesRegex(ValueError, "Not enough"):
            register(self.ref * 0, self.ref, 0.007, 4.0)
        with self.assertRaisesRegex(ValueError, "Invalid reference"):
            register(self.ref, self.ref * 0, 0.007, 4.0)
        with patch(
            "src.diffraction.registration.peaks",
            return_value=(np.ones((2, 2)), np.array([5, 1])),
        ):
            with self.assertRaisesRegex(ValueError, "Fewer than two"):
                register(self.ref, self.ref, 0.007, 4.0)
