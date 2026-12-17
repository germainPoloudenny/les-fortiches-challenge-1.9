import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import shift

from src.diffraction.registration import (
    Registration,
    UnverifiedFit,
    beam_offset,
    recentered,
)


class OriginTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((256, 256)) - 127.5
        self.image = np.exp(-(x * x + y * y) / 4)
        self.image[88, 78] = 0.6
        self.image[167, 177] = 0.6

    def test_move_and_report_in_detector_coordinates(self):
        fit = Registration("au", 4.08, 12, 0.98, 0.2, -0.3)
        for offset in ((3, -4), (-2, 1), (0, 0)):
            moved = shift(self.image, offset, order=0)
            with patch(
                "src.diffraction.registration.recover", return_value=fit
            ) as match:
                result = recentered(moved, {}, 0.01)
            np.testing.assert_allclose(match.call_args.args[0], self.image, atol=1e-10)
            np.testing.assert_allclose(
                [result.dy, result.dx], np.array(offset) + [0.2, -0.3]
            )

    def test_unsupported_beam(self):
        for im in (
            self.image * 0,
            np.ones_like(self.image),
            shift(self.image, (10, 0), order=0),
        ):
            with self.assertRaises(UnverifiedFit):
                beam_offset(im)
        with self.assertRaisesRegex(ValueError, "finite"):
            beam_offset(self.image * np.nan)
