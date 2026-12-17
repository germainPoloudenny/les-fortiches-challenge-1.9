"""Conditional counting-noise estimates for the TEM-view fit inspector."""

from collections import Counter
import hashlib
from typing import Callable
import numpy as np

from src.ctf.lens import Lens, components
from src.diffraction.registration import Registration


def counts(dose: str) -> float | None:
    if dose == "noise-free":
        return None
    n = float(dose)
    if not np.isfinite(n) or n <= 0:
        raise ValueError("Invalid dose")
    return n


def lens_errors(
    lens: Lens, fit, thickness: float, dose: str, correction, background
) -> dict:
    """Linearize the normalized least-squares estimator, including thickness."""
    count = counts(dose)
    if count is None:
        return {"status": "noise-free"}
    if background or any(correction):
        return {"status": "adjusted"}
    if not (10.0001 < thickness < 24.9999 and -150 < fit[0] < -20 and fit[1] < 40):
        return {"status": "boundary"}
    v = np.append(components(*fit), thickness)

    def model(params):
        intensity = abs(lens.propagate(params)[1].ravel()) ** 2
        return intensity / intensity.mean()

    mu = model(v)
    step = 1e-4
    jac = np.column_stack(
        [(model(v + h) - model(v - h)) / (2 * step) for h in np.eye(4) * step]
    )
    if np.linalg.matrix_rank(jac) < 4:
        return {"status": "singular"}
    inv = np.linalg.pinv(jac)
    # Counts are divided by their sample mean before fitting.
    influence = inv - (inv @ mu)[:, None] / len(mu)
    cov = (influence * mu) @ influence.T / count
    _, x, y, _ = v
    a = np.hypot(x, y)
    result = dict(status="lens", df_se_nm=float(np.sqrt(cov[0, 0])))
    # Polar coordinates become singular near zero. Only report an axis
    # when the fitted vector exceeds twice the largest component spread.
    if a <= 2 * np.sqrt(np.linalg.eigvalsh(cov[1:3, 1:3])[-1]):
        return dict(result, ast_se_nm=None, axis_se_deg=None)
    transform = np.array([[x, y], [-y, x]]) / a
    transform[1] *= 90 / (np.pi * a)
    ast, angle = np.sqrt(np.diag(transform @ cov[1:3, 1:3] @ transform.T))
    return dict(result, ast_se_nm=float(ast), axis_se_deg=float(angle))


def pattern_errors(
    key: str,
    dose: str,
    model: np.ndarray,
    fit: Registration,
    refit: Callable[[np.ndarray], Registration],
    repeats: int = 48,
) -> dict:
    """Parametric bootstrap. Estimate cell spread only within the fitted phase."""
    count = counts(dose)
    if count is None:
        return {"status": "noise-free"}
    if (
        repeats < 2
        or not np.isfinite(model).all()
        or model.min() < 0
        or model.mean() <= 0
    ):
        raise ValueError("Invalid simulation settings")
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    mean = model * (count / model.mean())
    cells = []
    rejections = Counter()
    for _ in range(repeats):
        sample = rng.poisson(mean).astype(float)
        try:
            trial = refit(sample)
        except ValueError as exc:
            rejections[str(exc)] += 1
            continue
        if trial.specimen == fit.specimen:
            cells.append(trial.cell)
    return dict(
        status="pattern",
        repeats=repeats,
        same=len(cells),
        rejected=sum(rejections.values()),
        reasons=dict(rejections),
        cell_sd_A=float(np.std(cells, ddof=1)) if len(cells) >= 2 else None,
    )
