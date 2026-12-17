"""Refine TEM-view fits against the public gold-on-carbon forward model."""

import json
from collections.abc import Callable
from enum import IntEnum
from pathlib import Path

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.optimize import lsq_linear, minimize
from scipy.interpolate import CubicSpline


FitObserver = Callable[[np.ndarray, np.ndarray], None]


def components(df, ast, angle):
    phase = np.deg2rad(2 * angle)
    return np.array([df, ast * np.cos(phase), ast * np.sin(phase)])


def polar(v):
    df, x, y = v
    return (
        float(df),
        float(np.hypot(x, y)),
        float(np.rad2deg(np.arctan2(y, x)) / 2 % 180),
    )


def overlap(correction: tuple[int, int]) -> tuple[slice, slice]:
    """Reference pixels covered after moving the observation by (dy, dx)."""
    dy, dx = correction
    if max(abs(dy), abs(dx)) > 8:
        raise ValueError(
            f"Unverified model fit: translation {correction} exceeds eight pixels"
        )
    return slice(max(0, dy), min(224, 224 + dy)), slice(max(0, dx), min(224, 224 + dx))


def signal_fraction(intensity: np.ndarray, target: np.ndarray) -> float:
    """Profile the linear contrast term for two unit-mean images.

    A uniform offset mixes signal with a constant image of ones. Retain
    at least 75% signal to prevent a constant fit masking model mismatch.
    """
    contrast = intensity - 1
    energy = np.sum(contrast**2)
    if energy <= np.finfo(float).eps:
        raise ValueError("Unverified model fit: no reference contrast")
    return float(np.clip(np.sum(contrast * (target - 1)) / energy, 0.75, 1.0))


class Background(IntEnum):
    NONE = 0
    UNIFORM = 1
    PLANE = 2


def plane_residual(
    intensity: np.ndarray, target: np.ndarray
) -> tuple[float, np.ndarray]:
    """Fit contrast and two slopes in coordinates spanning -1 to 1."""
    y, x = [np.linspace(-1, 1, n) for n in target.shape]
    basis = np.column_stack(
        ((intensity - 1).ravel(), np.repeat(y, x.size), np.tile(x, y.size))
    )
    # Bound each slope in units of the measured mean, and keep the same
    # minimum signal fraction as for a uniform background.
    fit = lsq_linear(
        basis,
        (target - 1).ravel(),
        bounds=([0.75, -0.125, -0.125], [1.0, 0.125, 0.125]),
        method="bvls",
    )
    if not fit.success or np.linalg.norm(basis[:, 0]) <= np.finfo(float).eps:
        raise ValueError(
            "Unverified model fit: background plane could not be estimated"
        )
    return float(fit.x[0]), fit.fun.reshape(target.shape)


class RejectedFit(ValueError):
    """The optimized image failed the model acceptance check."""


class Lens:
    grid = None

    def __init__(self, path: Path):
        with path.open() as stream:
            model = json.loads(next(stream))
            self._load(model)
            if path.suffix == ".jsonl":
                spectra = [self.fixed]
                thickness = [model["thickness"]]
                keys = ("dx", "lam", "cs", "spread", "conv", "aperture")
                for line in stream:
                    row = json.loads(line)
                    if any(row[k] != model[k] for k in keys):
                        raise ValueError("Inconsistent microscope settings")
                    self._load(row)
                    thickness.append(row["thickness"])
                    spectra.append(self.fixed)
                if thickness != list(range(10, 26)):
                    raise ValueError("Expected 10 to 25 nm in 1 nm steps")
                self.grid = CubicSpline(thickness, np.stack(spectra), extrapolate=False)
                self.fixed = spectra[5]
            elif stream.read().strip():
                raise ValueError("Use .jsonl for wave grids")

    def _load(self, model):
        lam, cs = model["lam"], model["cs"]
        f = np.fft.fftfreq(256, model["dx"])
        x, y = np.meshgrid(f, f)
        q = x * x + y * y
        wave = (np.array(model["re"]) + 1j * np.array(model["im"])).reshape(q.shape)
        fixed = fft2(wave) * np.exp(
            -0.5 * (np.pi * lam * model["spread"] * q) ** 2
            - 0.5j * np.pi * cs * lam**3 * q**2
        )
        if model["aperture"] is not None:
            fixed[np.sqrt(q) * lam > model["aperture"] * 0.001] = 0
        self.fixed = fixed
        self.phase = -1j * np.pi * lam * 10 * np.stack([q, x * x - y * y, 2 * x * y])
        self.blur = (np.pi * model["conv"]) ** 2 * q
        self.radial = cs * lam**2 * q

    def transfer(self, v):
        phase = sum(a * b for a, b in zip(v, self.phase))
        return np.exp(phase - self.blur * (v[0] * 10 + self.radial) ** 2)

    def propagate(self, v):
        reference = self.grid(v[3]) if len(v) == 4 else self.fixed
        spectrum = reference * self.transfer(v)
        return spectrum, ifft2(spectrum)[16:-16, 16:-16]

    @staticmethod
    def guesses(start):
        return [
            components(df, ast, start[2] + rotation)
            for rotation in (0, 90, 45, 135)
            for df in np.arange(-150, -19, 10)
            for ast in (0, 12, 24, 36)
            if ast or not rotation
        ]

    def correction(self, image: np.ndarray, start) -> tuple[int, int]:
        """Estimate integer translation using only the initial lens fit."""
        from skimage.registration import phase_cross_correlation

        self.check_image(image)
        if np.ptp(image) == 0:
            raise ValueError("Unverified model fit: uniform image")
        centered = image.astype(float) - image.mean(dtype=float)

        def match(v):
            ref = abs(self.propagate(v)[1]) ** 2
            offset, error, _ = phase_cross_correlation(
                ref - ref.mean(), centered, normalization=None
            )
            return error, (int(offset[0]), int(offset[1]))

        best = match(components(*start))
        # A poor initial CTF can move the correlation maximum. Reuse the
        # lens search grid below when absolute correlation falls below 0.5.
        if best[0] ** 2 > 0.75:
            best = min(best, min(map(match, self.guesses(start))))
        if best[0] ** 2 > 0.75:
            # Bisect the 45 degree grid for poorly determined axes.
            middle = (*start[:2], start[2] + 22.5)
            best = min(best, min(map(match, self.guesses(middle))))
        return best[1]

    def loss(
        self,
        v,
        target,
        correction=(0, 0),
        fractional=False,
        background=False,
        observe: FitObserver | None = None,
    ):
        if fractional:
            v, shift = v[:-2], v[-2:]
        spectrum, wave = self.propagate(v)
        wave = wave[overlap(correction)]
        intensity = abs(wave) ** 2
        if fractional:
            # Model the resampling in detector space. A one-pixel guard
            # excludes all wrapped samples from the loss and its gradient.
            derivatives = []
            for axis, offset in enumerate(shift):
                direction = 1 if offset >= 0 else -1
                delta = np.roll(intensity, direction, axis) - intensity
                derivatives.append(direction * delta)
                intensity = intensity + abs(offset) * delta
            intensity = intensity[1:-1, 1:-1]
        mean = intensity.mean()
        intensity /= mean
        if background == Background.PLANE:
            signal, delta = plane_residual(intensity, target)
        elif background:
            # At the bounded least-squares optimum the partial derivative
            # with contrast held fixed gives the profiled gradient.
            signal = signal_fraction(intensity, target)
            delta = signal * (intensity - 1) - (target - 1)
        else:
            signal = 1.0
            delta = intensity - target
        if observe is not None:
            observe(target, target + delta)
        weight = signal * (delta - (delta * intensity).mean()) / mean
        if fractional:
            # Apply the transpose of each 1-D linear interpolation in reverse.
            weight = np.pad(weight, 1)
            shift_gradient = np.empty(2)
            for axis in (1, 0):
                shift_gradient[axis] = (
                    2 * np.sum(weight * derivatives[axis]) / delta.size
                )
                offset = shift[axis]
                neighbor = np.roll(weight, -1 if offset >= 0 else 1, axis)
                weight = weight + abs(offset) * (neighbor - weight)
        dy, dx = correction
        padding = [(16 + max(d, 0), 16 + max(-d, 0)) for d in (dy, dx)]
        back = fft2(np.pad(weight * wave, padding)).conj() / spectrum.size
        adjoint = back * spectrum
        grad = np.array([(adjoint * b).real.sum() for b in self.phase])
        grad[0] -= (adjoint.real * self.blur * (10 * v[0] + self.radial) * 20).sum()
        if len(v) == 4:
            derivative = self.grid(v[3], 1) * self.transfer(v)
            grad = np.append(grad, (back * derivative).real.sum())
        grad = 4 * grad / delta.size
        if fractional:
            grad = np.r_[grad, shift_gradient]
        return (delta**2).mean(), grad

    def distance(self, v, target, correction=(0, 0)):
        intensity = abs(self.propagate(v)[1][overlap(correction)]) ** 2
        return float(np.mean((intensity / intensity.mean() - target) ** 2))

    def fit(self, image, start):
        fit, error, _ = self.fit_with_thickness(image, start)
        return fit, error

    @staticmethod
    def check_image(image):
        if (
            image.shape != (224, 224)
            or not np.isfinite(image).all()
            or image.mean() <= 0
            or image.min() < 0
        ):
            raise ValueError("Invalid TEM counts")

    def fit_with_thickness(self, image, start, *, correction=(0, 0)):
        return self.refine(image, start, correction=correction)[:3]

    def refine(self, image, start, *, correction=(0, 0), subpixel=False):
        return self.fit_observation(
            image, start, correction=correction, subpixel=subpixel
        )[:4]

    def fit_observation(
        self,
        image,
        start,
        *,
        correction=(0, 0),
        subpixel=False,
        background=False,
        observe: FitObserver | None = None,
    ):
        """Try increasingly complex backgrounds only after a rejected fit."""
        modes = tuple(Background) if background else (Background.NONE,)
        for mode in modes:
            try:
                fit = self._solve(image, start, correction, subpixel, mode, observe)
            except RejectedFit:
                if mode == modes[-1]:
                    raise
            else:
                return (*fit, mode)

    def _solve(self, image, start, correction, subpixel, background, observe=None):
        self.check_image(image)
        if correction != (0, 0):
            region = overlap(correction)
            image = np.roll(image, correction, axis=(0, 1))[region]
            if not image.any():
                raise ValueError("Unverified model fit: empty overlap")
        target = image.astype(float) / image.astype(float).mean()
        initial = components(*start)

        bounds = [(-150, -20), (-40, 40), (-40, 40)]
        if self.grid is not None:
            bounds.append((10, 25))

        def solve(x, inner=None, offset=(0.0, 0.0)):
            fractional = inner is not None
            if self.grid is not None:
                x = np.append(x, 15.0)
            if fractional:
                x = np.concatenate((x, offset))
            return minimize(
                self.loss,
                x,
                args=(
                    inner if fractional else target,
                    correction,
                    fractional,
                    background,
                ),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds + ([(-1, 1)] * 2 if fractional else []),
                options=dict(ftol=1e-14, gtol=1e-10, maxiter=80),
            )

        integer_correction = correction
        fractional_fit = False
        result = solve(initial)
        noise = 1 / image.mean() if image.mean() > 10 else 0
        limit = noise * 1.1 + 1e-7
        best = []
        if result.fun > limit:
            # Search multiple axes, including the orthogonal defocus ambiguity.
            guesses = self.guesses(start)
            best = sorted(guesses, key=lambda x: self.distance(x, target, correction))[
                :5
            ]
            for guess in best:
                candidate = solve(guess)
                if candidate.fun < result.fun:
                    result = candidate
                if result.fun <= limit:
                    break
        if subpixel and result.fun > limit:
            inner = target[1:-1, 1:-1]
            if not inner.any():
                raise ValueError("Unverified model fit: empty interior")
            inner = inner / inner.mean()

            # Retry a rejected integer fit without loosening its residual gate.
            def retries():
                for guess in [result.x[:3], *best]:
                    yield solve(guess, inner)
                # The bilinear objective has a kink at zero. If all centered
                # starts fail, seed the offset from an upsampled correlation.
                from skimage.registration import phase_cross_correlation

                ref = abs(self.propagate(initial)[1][overlap(correction)]) ** 2
                offset, _, _ = phase_cross_correlation(
                    target - 1, ref - ref.mean(), normalization=None, upsample_factor=20
                )
                yield solve(initial, inner, np.clip(offset, -1, 1))

            for candidate in retries():
                if candidate.success and candidate.fun <= limit:
                    adjusted = np.asarray(correction) - candidate.x[-2:]
                    if np.abs(adjusted).max() > 8:
                        continue
                    result = candidate
                    fractional_fit = True
                    correction = tuple(adjusted.tolist())
                    break
        if not result.success or not np.isfinite(result.fun) or result.fun > limit:
            raise RejectedFit(
                f"Unverified model fit: residual {result.fun}, noise {noise}, {result.message}"
            )
        if observe is not None:
            self.loss(
                result.x,
                inner if fractional_fit else target,
                integer_correction,
                fractional_fit,
                background,
                observe,
            )
        df, ast, angle = polar(result.x[:3])
        return (
            (df, min(40.0, ast), angle),
            result.fun,
            float(result.x[3]) if self.grid is not None else 15.0,
            correction,
        )
