"""Paired detector-origin tests with known shifts, lens scale and rotation."""

import argparse
import csv
from pathlib import Path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()

import numpy as np
from scipy.ndimage import shift

from src.benchmark.geometry import transformed
from src.diffraction.registration import recover, recentered
from src.diffraction.tem_replay import CAMERAS, SHELLS, load_bank


def cases(ref, rng):
    for dx in (0, 1, 3):
        yield ("axis", 0, 0, 1, 0, dx), shift(ref, (0, dx), order=0, mode="constant")
    for dose in (50, 200, 1000, 0):
        for order in (1, 3):
            degree = rng.uniform(-15, 15)
            factor = rng.uniform(0.99, 1.01)
            dy, dx = rng.uniform(-4, 4, 2)
            clean = transformed(ref, degree, factor, np.array([dy, dx]), order)
            image = rng.poisson(clean * (dose / clean.mean())) if dose else clean
            yield (
                ("linear" if order == 1 else "cubic", dose, degree, factor, dy, dx),
                image,
            )


def benchmark(folder: Path, output: Path, seed: int):
    from score_analysis import case_score

    rng = np.random.default_rng(seed)
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "camera truth mode dose angle factor dy dx method specimen a_A fit_y fit_x score rejection".split()
        )
        for camera in CAMERAS:
            bank, k = load_bank(folder, camera)
            for name, ref in bank.items():
                for params, image in cases(ref, rng):
                    truth = dict(specimen=name, a_A=SHELLS[name][0] * params[3])
                    for label, method in (
                        ("original", recover),
                        ("recentered", recentered),
                    ):
                        try:
                            fit = method(image, bank, k)
                        except ValueError as exc:
                            record = [None] * 4 + [case_score(None, truth), str(exc)]
                        else:
                            pred = dict(specimen=fit.specimen, a_A=fit.cell)
                            record = [
                                fit.specimen,
                                fit.cell,
                                fit.dy,
                                fit.dx,
                                case_score(pred, truth),
                                "",
                            ]
                        writer.writerow([camera, name, *params, label, *record])
            stream.flush()


if __name__ == "__main__":
    benchmark(args.bank, args.output, args.seed)
