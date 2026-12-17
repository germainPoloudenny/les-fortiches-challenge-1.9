"""Paired geometric sensitivity tests on TEM-view reference images."""

import argparse
import csv
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--recovery", action="store_true")
    args = p.parse_args()

import numpy as np
from scipy.ndimage import affine_transform

from src.diffraction.registration import joint, recover
from src.diffraction.tem_replay import CAMERAS, SHELLS, load_bank, measure


def transformed(ref, degree, factor, shift, order):
    theta = np.deg2rad(degree)
    c, s = np.cos(theta), np.sin(theta)
    matrix = factor * np.array([[c, s], [-s, c]])
    center = (np.array(ref.shape) - 1) / 2
    return np.maximum(
        0,
        affine_transform(
            ref, matrix, offset=center - matrix @ (center + shift), order=order
        ),
    )


def simulations(bank, rng):
    for name, ref in bank.items():
        for dose in (50, 200, 1000, 0):
            for mode in ("nominal", "rotation", "rescaled", "cubic", "off_center"):
                for i in range(3):
                    degree = (
                        0.0
                        if mode == "nominal"
                        else rng.uniform((0, 1.5, 5)[i], (1.5, 5, 15)[i])
                        * rng.choice([-1, 1])
                    )
                    factor = (
                        1.0
                        if mode in ("nominal", "rotation")
                        else rng.uniform(0.99, 1.01)
                    )
                    shift = (
                        rng.uniform(-0.75, 0.75, 2)
                        if mode == "off_center"
                        else np.zeros(2)
                    )
                    clean = transformed(
                        ref, degree, factor, shift, 3 if mode == "cubic" else 1
                    )
                    image = (
                        rng.poisson(clean * (dose / clean.mean())) if dose else clean
                    )
                    yield (
                        [name, dose, mode, i, degree, *shift, SHELLS[name][0] * factor],
                        image,
                    )
                    if mode == "nominal" and not dose:
                        break


def compare(image, bank, k, truth, *, recovery=False):
    from score_analysis import case_score

    for method in (("hybrid", "joint", "recovery") if recovery else ("hybrid", "joint")):
        try:
            if method != "hybrid":
                fit = (recover if method == "recovery" else joint)(image, bank, k)
                name, cell, angle, similarity = (
                    fit.specimen,
                    fit.cell,
                    fit.angle,
                    fit.similarity,
                )
            else:
                name, _, cell, _, similarity, _ = measure(image, bank, k, True)
                angle = None
        except ValueError as exc:
            yield [method, None, None, None, None, case_score(None, truth), str(exc)]
        else:
            yield [
                method,
                name,
                cell,
                angle,
                similarity,
                case_score(dict(specimen=name, a_A=cell), truth),
                "",
            ]


def benchmark(folder, output, seed, *, recovery=False):
    rng = np.random.default_rng(seed)
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "camera truth dose mode repeat degree dy dx true_A method specimen a_A angle similarity score rejection".split()
        )
        for camera in CAMERAS:
            bank, k = load_bank(folder, camera)
            for meta, image in simulations(bank, rng):
                for record in compare(
                    image, bank, k, dict(specimen=meta[0], a_A=meta[-1]), recovery=recovery
                ):
                    writer.writerow([camera, *meta, *record])
            stream.flush()


if __name__ == "__main__":
    benchmark(args.bank, args.output, args.seed, recovery=args.recovery)
