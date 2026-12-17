"""Paired digital rotations and counting noise on the TEM-view reference bank."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.ndimage import rotate
from src.diffraction.spots import estimate
from src.diffraction.tem_replay import CAMERAS, SHELLS, load_bank, measure


def benchmark(folder: Path, output: Path, seed: int):
    from score_analysis import case_score

    rng = np.random.default_rng(seed)
    with output.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            "camera truth dose degree variant method prediction cell score reason".split()
        )
        for camera in CAMERAS:
            bank, scale = load_bank(folder, camera)
            for name, ref in bank.items():
                truth = dict(specimen=name, a_A=SHELLS[name][0])
                for dose in (50, 200, 1000, 0):
                    for low, high in [(0, 1.5), (1.5, 5), (5, 15)]:
                        degree = rng.uniform(low, high) * rng.choice([-1, 1])
                        clean = rotate(ref, degree, order=1, reshape=False)
                        image = (
                            rng.poisson(clean * (dose / clean.mean()))
                            if dose
                            else clean
                        )
                        for variant in ("fixed", "hybrid", "spots"):
                            head = [
                                camera,
                                name,
                                dose or "clean",
                                degree,
                                variant,
                            ]
                            try:
                                if variant == "spots":
                                    pred, cell = estimate(image, scale)
                                    method = "spots"
                                else:
                                    pred, _, cell, _, _, method = measure(
                                        image, bank, scale, variant == "hybrid"
                                    )
                            except ValueError as exc:
                                writer.writerow(
                                    [*head, "rejected", "", "", 0, str(exc)]
                                )
                            else:
                                score = case_score(dict(specimen=pred, a_A=cell), truth)
                                writer.writerow([*head, method, pred, cell, score, ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    benchmark(args.bank, args.output, args.seed)
