"""Measure sensitivity to a displaced specimen, background and detector origin."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "grid", "bank", "output"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--align",
        action="store_true",
        help="Correct integer and fractional translations in Part A",
    )
    p.add_argument(
        "--background",
        action="store_true",
        help="Retry rejected fits with uniform then sloping backgrounds",
    )
    args = p.parse_args()

import numpy as np
from scipy.ndimage import shift

from src.benchmark.evaluate_ctf import evaluate
from src.diffraction.registration import recover
from src.diffraction.tem_replay import CAMERAS, SHELLS, load_bank


def perturb(image, mode):
    if mode == "control":
        return image
    if mode == "background":
        return image + 0.05 * image.mean()
    if mode == "translation":
        return np.roll(image, 1, axis=1)
    raise ValueError(f"Unknown perturbation {mode}")


def sensitivity(folder, grid, bank, output, *, align=False, background=False):
    from score_analysis import case_score

    output.mkdir()
    with (folder / "paired.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty CTF replay")
    for mode in ("control", "background", "translation"):
        with TemporaryDirectory(dir=output) as temp:
            path = Path(temp)
            (path / "paired.csv").write_bytes((folder / "paired.csv").read_bytes())
            for row in rows:
                name = row["case"] + ".npy"
                if Path(name).name != name:
                    raise ValueError("Expected a plain case ID")
                np.save(path / name, perturb(np.load(folder / name), mode))
            evaluate(
                path, grid, output / (mode + ".csv"), align=align, background=background
            )
    with (output / "diffraction.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("camera truth offset specimen a_A score rejection".split())
        for camera in CAMERAS:
            refs, scale = load_bank(bank, camera)
            for name, image in refs.items():
                truth = dict(specimen=name, a_A=SHELLS[name][0])
                for offset in (0, 1, 3):
                    moved = shift(image, (0, offset), order=0, mode="constant")
                    try:
                        fit = recover(moved, refs, scale)
                    except ValueError as exc:
                        writer.writerow(
                            [
                                camera,
                                name,
                                offset,
                                None,
                                None,
                                case_score(None, truth),
                                str(exc),
                            ]
                        )
                    else:
                        pred = dict(specimen=fit.specimen, a_A=fit.cell)
                        writer.writerow(
                            [
                                camera,
                                name,
                                offset,
                                fit.specimen,
                                fit.cell,
                                case_score(pred, truth),
                                "",
                            ]
                        )


if __name__ == "__main__":
    sensitivity(**vars(args))
