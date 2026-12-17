"""Estimate in-plane rotation and reciprocal scale from TEM-view spot patches."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import center_of_mass, map_coordinates, shift
from scipy.optimize import least_squares

from src.diffraction.spots import SHELLS, UnsupportedSpecimen, estimate, peaks


@dataclass(frozen=True)
class Registration:
    specimen: str
    cell: float
    angle: float
    similarity: float
    dy: float
    dx: float
    recovery_reason: str = ""


class UnverifiedFit(ValueError):
    """A valid reference could not explain the measured peaks."""


def coordinates(y, x, angle, factor):
    """Sample the reference at the inverse transform of each detector pixel."""
    c, s = np.cos(angle) * factor, np.sin(angle) * factor
    return np.array([c * y + s * x, c * x - s * y]) + 127.5


def register(image: np.ndarray, reference: np.ndarray, scale: float, nominal: float):
    if image.shape != (256, 256) or reference.shape != image.shape:
        raise ValueError("Expected 256 x 256 patterns")
    if not np.isfinite(reference).all() or reference.min() < 0 or not reference.any():
        raise ValueError("Invalid reference")
    vectors, weights = peaks(image, scale)
    centers = np.rint(vectors[weights >= 0.65 * weights.max()] / scale + 127.5).astype(
        int
    )
    if len(centers) < 2:
        raise ValueError("Fewer than two strong spots")
    offsets = np.indices((11, 11)).reshape(2, -1) - 5
    points = (centers[:, :, None] + offsets).transpose(1, 0, 2).reshape(2, -1)
    points = points[:, ((points >= 0) & (points < 256)).all(axis=0)]
    points = np.unique(points, axis=1)
    y, x = points - 127.5

    def unit(a):
        return np.sqrt(a / max(a.sum(), 1e-30))

    target = unit(image[tuple(points)].astype(float))

    def residual(params):
        dy, dx = params[2:] if len(params) == 4 else (0.0, 0.0)
        at = coordinates(y - dy, x - dx, *params[:2])
        sample = map_coordinates(reference, at, order=1, mode="constant")
        return unit(sample) - target

    # Coarse angular search uses peak positions only. Refine both parameters
    # on the full patches, allowing arbitrary overall exposure.
    angles = np.deg2rad(np.linspace(-20, 20, 161))
    at = coordinates(*(centers.T - 127.5), angles[:, None], 1.0)
    signal = map_coordinates(reference, at, order=1).sum(axis=1)
    if not signal.max():
        raise UnverifiedFit("No matching reference peaks")
    start = angles[signal.argmax()]

    def optimize(initial):
        return least_squares(
            residual,
            initial,
            bounds=([-np.deg2rad(21), 0.97], [np.deg2rad(21), 1.03]),
            max_nfev=100,
            xtol=1e-7,
        )

    fit = optimize([start, 1.0])
    # At the detector edge, part of a reference peak can leave the frame.
    # Check nearby scales and angles before accepting a poor local minimum.
    if fit.cost > 0.03 or not fit.success:
        starts = (
            [start + np.deg2rad(delta), f]
            for delta in (-0.5, 0, 0.5)
            for f in (0.985, 0.99, 0.995, 1.0, 1.005, 1.01, 1.015)
        )
        guess = min(starts, key=lambda x: np.linalg.norm(residual(x)))
        alt = optimize(guess)
        if (
            alt.success
            and not alt.active_mask.any()
            and (alt.cost < fit.cost or not fit.success)
        ):
            fit = alt
    # If the centered model leaves substantial mismatch, allow a small
    # displacement of the pattern. Do not fit noise in well-aligned pairs.
    if fit.cost > 0.01:
        free = least_squares(
            residual,
            [*fit.x, 0.0, 0.0],
            bounds=(
                [-np.deg2rad(21), 0.97, -1.5, -1.5],
                [np.deg2rad(21), 1.03, 1.5, 1.5],
            ),
            max_nfev=100,
            xtol=1e-7,
        )
        if free.success and not free.active_mask.any() and free.cost < fit.cost:
            fit = free
    angle, factor = fit.x[:2]
    dy, dx = fit.x[2:] if len(fit.x) == 4 else (0.0, 0.0)
    similarity = 1 - fit.cost
    if not fit.success or similarity < 0.85 or fit.active_mask.any():
        raise UnverifiedFit(
            f"Unverified registration (similarity {similarity:.4f}, status {fit.status}, bounds {fit.active_mask})"
        )
    return (
        float(nominal * factor),
        float(np.rad2deg(angle)),
        float(similarity),
        float(dy),
        float(dx),
    )


def joint(image, bank, scale):
    name, _ = estimate(image, scale)
    return Registration(name, *register(image, bank[name], scale, SHELLS[name][0]))


def recover(image: np.ndarray, bank: dict, scale: float) -> Registration:
    """Retry rejected assignments only. Compare verified fits on identical patches."""
    try:
        return joint(image, bank, scale)
    except (UnsupportedSpecimen, UnverifiedFit) as exc:
        reason = str(exc)

    # Rank competing phases by similarity gap (doi:10.1093/mam/ozaf019).
    # Thresholds are specific to our TEM-view simulations.
    fits = []
    for name, (nominal, _) in SHELLS.items():
        try:
            fit = register(image, bank[name], scale, nominal)
        except UnverifiedFit:
            continue
        fits.append(Registration(name, *fit, recovery_reason=reason))
    fits.sort(key=lambda f: f.similarity, reverse=True)
    if not fits or fits[0].similarity < 0.95:
        raise UnverifiedFit(f"{reason}. No reliable alternative phase")
    if len(fits) > 1 and fits[0].similarity - fits[1].similarity < 0.05:
        raise UnverifiedFit(
            f"{reason}. Ambiguous phases {fits[0].specimen}, {fits[1].specimen}"
        )
    return fits[0]


def beam_offset(image: np.ndarray) -> tuple[int, int]:
    """Locate the intense TEM-view direct beam, retaining subpixel fitting for the spots."""
    if image.shape != (256, 256) or not np.isfinite(image).all() or image.min() < 0:
        raise ValueError("Expected finite nonnegative 256 x 256 counts")
    patch = image[112:144, 112:144].astype(float)
    core = np.maximum(patch - 0.1 * patch.max(), 0)
    if core.sum() <= 0 or core.sum() < 0.25 * image.sum(dtype=float):
        raise UnverifiedFit("No dominant direct beam in the central window")
    offset = np.asarray(center_of_mass(core)) - 15.5
    if np.max(np.abs(offset)) > 8.5:
        raise UnverifiedFit("Direct beam exceeds the eight-pixel search range")
    return tuple(int(d) for d in np.rint(offset))


def recentered(image: np.ndarray, bank: dict, scale: float) -> Registration:
    dy, dx = beam_offset(image)
    if not (dy or dx):
        return recover(image, bank, scale)
    aligned = shift(image, (-dy, -dx), order=0, mode="constant")
    fit = recover(aligned, bank, scale)
    return replace(fit, dy=fit.dy + dy, dx=fit.dx + dx)
