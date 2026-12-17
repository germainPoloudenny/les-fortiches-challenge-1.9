"""Development stress test with synthetic spots, not a TEM-view simulator."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from src.diffraction.spots import estimate

# Orthogonal projections of zone-axis reflections in units of 1/a.
ZONES = {
    "au": (4.08, [(2**0.5, 1), (2**0.5, -1), (0, 2)]),
    "si": (5.43, [(2**0.5, 1), (2**0.5, -1), (8**0.5, 0)]),
    "sto": (3.90, [(1, 1), (1, -1), (2, 0), (0, 2)]),
}


def simulate(rng, name, scale, counts):
    nominal, reflections = ZONES[name]
    cell = nominal + rng.uniform(-0.035, 0.035)
    angle = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    points = np.array(reflections) @ np.array([[c, s], [-s, c]]) / cell
    image = np.zeros((256, 256))
    # Add weaker unrelated peaks in opposite pairs.
    phase = rng.uniform(0, 2 * np.pi, 12)
    clutter = np.column_stack((np.cos(phase), np.sin(phase)))
    clutter *= rng.uniform(0.24, 0.45, (12, 1))
    for i, vector in enumerate(np.vstack((points, clutter))):
        strength = rng.uniform(0.65, 1) if i < len(points) else rng.uniform(0.1, 0.45)
        for sign in (-1, 1):
            pos = 127.5 + sign * vector / scale
            if min(pos) < 0 or max(pos) >= 255:
                continue
            y, x = pos.astype(int)
            dy, dx = pos - [y, x]
            image[y : y + 2, x : x + 2] += strength * np.outer(
                [1 - dy, dy], [1 - dx, dx]
            )
    return rng.poisson(1 + counts * gaussian_filter(image, 1.15)), cell


def benchmark(output: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "id",
                "truth",
                "cell",
                "scale",
                "counts",
                "method",
                "prediction",
                "estimate",
                "score",
            ]
        )
        for i in range(180):
            name = list(ZONES)[i % 3]
            scale = [0.00342661, 0.00685323, 0.01142205][i // 3 % 3]
            counts = [400, 2000][i // 9 % 2]
            image, cell = simulate(rng, name, scale, counts)
            for label, angular, dominant in [
                ("soft", True, False),
                ("radial", False, True),
                ("combined", True, True),
            ]:
                try:
                    pred, a = estimate(image, scale, angular, dominant)
                    score = 50 * (
                        int(pred == name) + np.exp(-(((a - cell) / 0.02) ** 2))
                    )
                except ValueError as exc:
                    if str(exc) != "No supported cubic specimen":
                        raise
                    pred, a, score = "rejected", "", 0
                writer.writerow([i, name, cell, scale, counts, label, pred, a, score])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1901)
    args = parser.parse_args()
    benchmark(args.output, args.seed)
