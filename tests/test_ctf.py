import unittest
import numpy as np
from src.ctf.lens import Lens, components, polar


class Aberrations(unittest.TestCase):
    def setUp(self):
        # Independent analytic fixture with a random phase object.
        self.model = Lens.__new__(Lens)
        rng = np.random.default_rng(42)
        self.model.fixed = np.fft.fft2(np.exp(0.25j * rng.standard_normal((256, 256))))
        x, y = np.meshgrid(np.fft.fftfreq(256), np.fft.fftfreq(256))
        self.model.phase = -0.8j * np.stack([x * x + y * y, x * x - y * y, 2 * x * y])
        self.model.radial = 7200 * (x * x + y * y)
        self.model.blur = 1e-8 * (x * x + y * y)
        self.v = components(-26.3, 22.48, 77.12)
        self.img = abs(self.model.propagate(self.v)[1]) ** 2

    def test_axis_period(self):
        np.testing.assert_allclose(components(-60, 20, 147), components(-60, 20, -33))
        np.testing.assert_allclose(polar(self.v), [-26.3, 22.48, 77.12])

    def test_gradient(self):
        point = self.v + np.array([2.0, -3.0, 1.0])
        target = self.img / self.img.mean()
        _, grad = self.model.loss(point, target)
        for i, step in enumerate(np.eye(3) * 1e-4):
            numerical = (
                self.model.distance(point + step, target)
                - self.model.distance(point - step, target)
            ) / 2e-4
            self.assertAlmostEqual(grad[i], numerical, places=8)

    def test_orthogonal_start(self):
        result, _ = self.model.fit(self.img, (-87.9, 18.3, 167.3))
        np.testing.assert_allclose(result, polar(self.v), atol=0.001)

    def test_invalid_signal(self):
        with self.assertRaises(ValueError):
            self.model.fit(self.img * np.nan, (-60, 10, 20))

    def test_joint_gradient_and_fit(self):
        from scipy.interpolate import CubicSpline

        grid = np.arange(10, 26)
        perturbation = np.fft.fft2(
            np.random.default_rng(16).normal(size=(256, 256)) * 0.02j
        )
        self.model.grid = CubicSpline(
            grid, [self.model.fixed + (h - 15) * perturbation for h in grid]
        )
        actual = np.append(self.v, 17.5)
        image = abs(self.model.propagate(actual)[1]) ** 2
        target = image / image.mean()
        trial = actual.copy()
        trial[3] -= 1
        step = np.array([0, 0, 0, 1e-4])
        diff = (
            self.model.distance(trial + step, target)
            - self.model.distance(trial - step, target)
        ) / 2e-4
        self.assertAlmostEqual(self.model.loss(trial, target)[1][3], diff, places=8)
        fit, _, h = self.model.fit_with_thickness(image, polar(self.v))
        self.assertAlmostEqual(h, 17.5, places=4)
        np.testing.assert_allclose(fit, polar(self.v), atol=1e-4)

    def test_integer_alignment_excludes_lost_edges(self):
        from scipy.ndimage import shift

        for offset in [(3, -4), (-2, 1), (0, 0)]:
            moved = shift(self.img, offset, order=0, mode="constant")
            start = polar(self.v)
            correction = self.model.correction(moved, start)
            self.assertEqual(correction, tuple(-d for d in offset))
            result, residual, _ = self.model.fit_with_thickness(
                moved, start, correction=correction
            )
            np.testing.assert_allclose(result, start, atol=1e-5)
            self.assertLess(residual, 1e-12)

    def test_fractional_gradient(self):
        from scipy.ndimage import shift
        from src.ctf.lens import overlap

        moved = shift(self.img, (2.31, -1.43), order=1, mode="constant")
        correction = (-2, 1)
        aligned = np.roll(moved, correction, axis=(0, 1))[overlap(correction)]
        target = aligned[1:-1, 1:-1]
        target = target / target.mean()
        true = np.r_[self.v, 0.31, -0.43]

        def loss(v):
            return self.model.loss(v, target, correction, fractional=True)

        self.assertLess(loss(true)[0], 1e-20)
        trial = true + 0.1
        grad = loss(trial)[1]
        for i, step in enumerate(np.eye(5) * 1e-5):
            num = (loss(trial + step)[0] - loss(trial - step)[0]) / 2e-5
            self.assertAlmostEqual(grad[i], num, places=7)

    def test_invalid_registration(self):
        with self.assertRaisesRegex(ValueError, "uniform image"):
            self.model.correction(np.ones_like(self.img), polar(self.v))
        with self.assertRaisesRegex(ValueError, "exceeds eight"):
            self.model.fit_with_thickness(self.img, polar(self.v), correction=(9, 0))

    def test_subpixel_retry(self):
        from scipy.ndimage import shift

        moved = shift(self.img, (2.31, -1.43), order=1, mode="constant")
        start = polar(self.v)
        correction = self.model.correction(moved, start)
        pairs = []
        fit, residual, _, recovered, _ = self.model.fit_observation(
            moved, start, correction=correction, subpixel=True,
            observe=lambda a,b: pairs.append((a,b))
        )
        self.assertEqual(len(pairs), 1)
        a,b = pairs[0]
        self.assertAlmostEqual(np.mean((a-b)**2), residual, places=14)
        np.testing.assert_allclose(fit, start, atol=1e-4)
        np.testing.assert_allclose(recovered, (-2.31, 1.43), atol=1e-5)
        self.assertLess(residual, 1e-9)

    def test_uniform_background_profile(self):
        from src.ctf.lens import signal_fraction

        unit = self.img / self.img.mean()
        for level in (0.0, 0.05, 0.15):
            target = (unit + level) / (1 + level)
            self.assertAlmostEqual(signal_fraction(unit, target), 1 / (1 + level))
        self.assertEqual(signal_fraction(unit, (unit + 1) / 2), 0.75)
        self.assertEqual(signal_fraction(unit, 2 * unit - 1), 1)
        with self.assertRaisesRegex(ValueError, "no reference contrast"):
            signal_fraction(np.ones_like(unit), unit)

    def test_profiled_gradient(self):
        target = (self.img / self.img.mean() + 0.12) / 1.12
        trial = self.v + np.array([0.3, -0.5, 0.1])

        def loss(v):
            return self.model.loss(v, target, background=True)

        _, grad = loss(trial)
        for i, step in enumerate(np.eye(3) * 1e-5):
            num = (loss(trial + step)[0] - loss(trial - step)[0]) / 2e-5
            self.assertAlmostEqual(grad[i], num, places=7)

    def test_background_retry(self):
        start = polar(self.v)
        clean = self.model.fit_observation(self.img, start, background=True)
        self.assertFalse(clean[-1])
        self.assertEqual(clean[:4], self.model.refine(self.img, start))
        image = self.img + 0.05 * self.img.mean()
        fit, residual, _, _, retry = self.model.fit_observation(
            image, start, background=True
        )
        self.assertTrue(retry)
        np.testing.assert_allclose(fit, start, atol=1e-5)
        self.assertLess(residual, 1e-12)

    def test_background_does_not_rescue_blank_image(self):
        from src.ctf.lens import RejectedFit

        with self.assertRaises(RejectedFit):
            self.model.fit_observation(
                np.ones_like(self.img), polar(self.v), background=True
            )

    def test_planar_background_gradient_and_recovery(self):
        from src.ctf.lens import Background, plane_residual

        y, x = np.mgrid[-1:1:224j, -1:1:224j]
        unit = self.img / self.img.mean()
        image = unit + 0.1 + 0.03 * y - 0.05 * x
        target = image / image.mean()
        signal, residual = plane_residual(unit, target)
        self.assertAlmostEqual(signal, 1 / 1.1)
        self.assertLess(np.abs(residual).max(), 1e-12)

        def loss(v):
            return self.model.loss(v, target, background=Background.PLANE)

        trial = self.v + 0.1
        grad = loss(trial)[1]
        for i, step in enumerate(np.eye(3) * 1e-5):
            num = (loss(trial + step)[0] - loss(trial - step)[0]) / 2e-5
            self.assertAlmostEqual(grad[i], num, places=7)
        start = polar(self.v)
        fit, error, _, _, mode = self.model.fit_observation(
            image, start, background=True
        )
        self.assertEqual(mode, Background.PLANE)
        self.assertLess(error, 1e-12)
        np.testing.assert_allclose(fit, start, atol=1e-5)
