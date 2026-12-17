"""Local inspection data. Metrics are computed before display quantization."""

import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates

from src.diffraction.registration import Registration, coordinates
from src.diffraction.spots import SHELLS


def digest(image: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(image, dtype="<f8")).hexdigest()


def registered_template(
    image: np.ndarray, reference: np.ndarray, fit: Registration, scale: float
):
    """Use the inverse transform from spot registration, including beam offset."""
    y, x = np.indices(image.shape) - 127.5
    y -= fit.dy
    x -= fit.dx
    pos = coordinates(y, x, np.deg2rad(fit.angle), fit.cell / SHELLS[fit.specimen][0])
    valid = ((pos >= 0) & (pos <= 255)).all(axis=0)
    radius = np.hypot(y, x) * scale
    mask = valid & (radius > 0.235) & (radius < 0.83)
    model = map_coordinates(reference, pos, order=1, mode="constant")

    return model, mask


def diffraction_pair(image, reference, fit, scale):
    model, mask = registered_template(image, reference, fit, scale)
    return normalize_pair(image, model, mask)


def normalize_pair(image, model, mask):
    def normalize(a):
        if not mask.any() or a[mask].mean() <= 0:
            raise ValueError("No intensity in the diffraction fitting range")
        return np.log1p(a / a[mask].mean())

    return normalize(image), normalize(model), mask


def compare(observed: np.ndarray, predicted: np.ndarray, mask: np.ndarray):
    if (
        observed.shape != predicted.shape
        or observed.shape != mask.shape
        or not mask.any()
    ):
        raise ValueError("Missing or inconsistent comparison pixels")
    a, b = observed[mask], predicted[mask]
    if not np.isfinite([a, b]).all() or not np.ptp(a) or not np.ptp(b):
        raise ValueError("Comparison requires finite, varying intensities")
    diff = observed - predicted
    rmse = float(np.sqrt(np.mean(diff[mask] ** 2)))
    cc = float(np.corrcoef(a, b)[0, 1])
    lo, hi = np.percentile(np.concatenate([a, b]), [0.2, 99.98])
    if hi <= lo:
        lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    limit = max(3 * rmse, 1e-8)

    def gray(x):
        return np.clip((x - lo) * 255 / (hi - lo), 0, 255).astype(np.uint8)

    residual = np.rint(np.clip(diff / limit, -1, 1) * 127 + 128).astype(np.uint8)
    residual[~mask] = 0
    return np.stack([gray(observed), gray(predicted), residual]), rmse, cc, limit


def save_pair(
    folder: Path,
    key: str,
    image: np.ndarray,
    observed: np.ndarray,
    predicted: np.ndarray,
    mask=None,
    *,
    uncertainty: dict | None = None,
):
    if not key.isascii() or not key.replace("-", "").isalnum():
        raise ValueError("Invalid comparison ID")
    if mask is None:
        mask = np.ones(observed.shape, dtype=bool)
    frames, rmse, cc, limit = compare(observed, predicted, mask)
    with (folder / (key + ".npz")).open("xb") as stream:
        np.savez_compressed(
            stream,
            frames=frames,
            rmse=rmse,
            cc=cc,
            limit=limit,
            digest=digest(image),
            uncertainty=json.dumps(uncertainty, allow_nan=False),
        )


def fingerprint(predictions: str, cases: Path) -> str:
    content = predictions.encode() + b"\0" + cases.read_bytes()
    return hashlib.sha256(content).hexdigest()


def finalize(folder: Path, predictions: Path, cases: Path):
    """Mark a complete run only after the CSV passes validation."""
    from src.pipelines.files import read_rows, FIELDS

    hashes = {}
    for key in read_rows(predictions, FIELDS):
        file = folder / (key + ".npz")
        hashes[key] = hashlib.sha256(file.read_bytes()).hexdigest()
    with (folder / "index.json").open("x") as f:
        json.dump(
            dict(table=fingerprint(predictions.read_text(), cases), files=hashes), f
        )


def export_uncertainties(folder: Path, predictions: Path, cases: Path):
    """Export a compact offline companion to this exact set of predictions."""
    index = json.loads((folder / "index.json").read_text())
    csv = predictions.read_text()
    if index["table"] != fingerprint(csv, cases):
        raise ValueError("Comparison table mismatch")
    rows = {}
    for key, expected in index["files"].items():
        file = folder / (key + ".npz")
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError("Comparison record changed")
        with np.load(file) as record:
            rows[key] = dict(
                image=str(record["digest"]),
                estimate=json.loads(str(record["uncertainty"])),
            )
    with (predictions.parent / "uncertainty.json").open("x") as stream:
        json.dump(
            dict(
                table=index["table"],
                predictions=hashlib.sha256(csv.encode()).hexdigest(),
                rows=rows,
            ),
            stream,
            allow_nan=False,
            indent=2,
        )
