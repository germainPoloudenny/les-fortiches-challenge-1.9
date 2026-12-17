"""Estimate cubic cell lengths from calibrated TEM-view diffraction patterns."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from src.pipelines.files import FIELDS, read_rows

# Bulk cell lengths (angstrom) for indexing. Low-order allowed h²+k²+l².
SHELLS = {
    "au": (4.078, [3, 4, 8, 11, 12]),
    "si": (5.431, [3, 8, 11, 16, 19, 24]),
    "sto": (3.905, [1, 2, 3, 4, 5, 6, 8, 9]),
}


def peaks(image: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Return reciprocal vectors and background-subtracted peak weights."""
    if image.ndim != 2 or not np.isfinite(image).all() or np.any(image < 0):
        raise ValueError("Expected finite nonnegative 2D counts")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid reciprocal calibration")
    center = (np.array(image.shape) - 1) / 2
    points = np.argwhere((image == maximum_filter(image, 7)) & (image > 0))
    radii = np.linalg.norm(points - center, axis=1) * scale
    points = points[(radii > 0.235) & (radii < 0.83)]
    offsets = np.indices((7, 7)) - 3
    vectors, weights = [], []
    for y, x in points[np.argsort(image[tuple(points.T)])[::-1][:24]]:
        if min(y, x, image.shape[0] - 1 - y, image.shape[1] - 1 - x) < 3:
            continue
        patch = image[y - 3 : y + 4, x - 3 : x + 4].astype(float)
        signal = np.maximum(0, patch - np.median(patch))
        if signal.sum() > 0:
            shift = (signal * offsets).sum(axis=(1, 2)) / signal.sum()
            vectors.append(([y, x] + shift - center) * scale)
            weights.append(signal.sum())
    if len(weights) < 2:
        raise ValueError("Not enough diffraction peaks")
    return np.array(vectors), np.sqrt(weights)


class UnsupportedSpecimen(ValueError):
    """No plausible cubic cell from spot geometry."""


def estimate(
    image: np.ndarray, scale: float, angular: bool = True, dominant: bool = True
) -> tuple[str, float]:
    vectors, weights = peaks(image, scale)
    if dominant:
        # Suppress the diffuse background near the transmitted beam.
        weights = (weights / weights.max()) ** 4
    radius = np.linalg.norm(vectors, axis=1)
    cosine = (vectors @ vectors.T) / np.outer(radius, radius)
    candidates = []
    for name, (nominal, shells) in SHELLS.items():
        lengths = np.sqrt(shells)
        nearest = lengths[np.abs(radius[:, None] * nominal - lengths).argmin(axis=1)]
        error = radius - nearest / nominal
        support = np.exp(-0.5 * (error / max(0.006, scale)) ** 2)
        score = np.average(support, weights=weights)
        if angular:
            # Cubic reciprocal vectors scaled by a have integer dot products.
            dot = cosine * np.outer(nearest, nearest)
            agreement = np.exp(-0.5 * ((dot - np.rint(dot)) / 0.12) ** 2)
            pair = np.outer(weights, weights) * (np.abs(cosine) < 0.98)
            if pair.sum():
                score += 0.4 * np.average(
                    agreement * np.outer(support, support), weights=pair
                )
        candidates.append((score, name, nearest, support))
    score, name, nearest, support = max(candidates, key=lambda item: item[0])
    if score < 0.2:
        raise UnsupportedSpecimen("No supported cubic specimen")
    w = weights * support**2
    cell = np.sum(w * radius * nearest) / np.sum(w * radius**2)
    return name, float(cell)


def predict(
    cases: Path, data: Path, output: Path, angular: bool = True, dominant: bool = True
) -> None:
    rows = read_rows(cases, ["case", "part", "file", "k_per_px_invA"])
    predictions = []
    for key, row in rows.items():
        if row["part"] != "diffraction":
            continue
        with np.load(data / row["file"]) as source:
            name, cell = estimate(
                source["pattern"], float(row["k_per_px_invA"]), angular, dominant
            )
        predictions.append({"case": key, "specimen": name, "a_A": f"{cell:.6f}"})
    if not predictions:
        raise ValueError("No diffraction cases")
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--radial-only", action="store_true")
    parser.add_argument("--soft-weights", action="store_true")
    args = parser.parse_args()
    predict(
        args.cases, args.data, args.output, not args.radial_only, not args.soft_weights
    )
