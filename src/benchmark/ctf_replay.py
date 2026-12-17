"""Generate paired TEM-view CTF cases with known aberrations and baseline fits."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--vary-thickness", action="store_true")
    group.add_argument(
        "--half-steps", action="store_const", dest="vary_thickness", const="half"
    )
    shifts = p.add_mutually_exclusive_group()
    shifts.add_argument(
        "--fractional",
        action="store_const",
        const="fractional",
        dest="displaced",
        help="Translate the observed image using bilinear interpolation",
    )
    shifts.add_argument(
        "--displaced",
        action="store_true",
        help="Apply a nonzero integer translation up to four pixels per axis before the initial CTF fit",
    )
    offsets = p.add_mutually_exclusive_group()
    offsets.add_argument(
        "--add-plane",
        action="store_const",
        const="plane",
        dest="add_background",
        help="Add a sloping background with random direction",
    )
    offsets.add_argument(
        "--add-background",
        action="store_true",
        help="Add a uniform offset of 2 to 15 percent of the measured mean before the initial CTF fit",
    )
    p.add_argument("--study", choices=("negative", "positive"))
    args = p.parse_args()

import numpy as np
from scipy.ndimage import shift

from src.pipelines.files import FIELDS

DOSES = (50, 200, 1000, "noise-free")


def generate(job):
    import temview_kit

    folder, seed, start, stop, vary, displaced, background, study = job
    tem = temview_kit.connect()
    rows = []
    try:
        tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20)
        for i in range(start, stop):
            if study:
                rng = np.random.default_rng([seed, i // 24])
                df = (100.,22.)[(i // 12) % 2] * (-1 if study == "negative" else 1)
                ast = (1.,15.,38.)[(i // 4) % 3]
            else:
                rng = np.random.default_rng([seed, i])
                df = round(float(rng.uniform(-150, -20)), 1)
                ast = round(float(rng.uniform(0, 40)), 2)
            angle = round(float(rng.uniform(0, 180)), 2) % 180
            thickness = float(rng.integers(10, 26)) if vary else 15.0
            if vary == "half":
                thickness = float(rng.integers(10, 25)) + 0.5
            tem.set(defocus_nm=df, thickness_nm=thickness)
            tem.aberrations(A1=(ast, angle))
            state = tem.state()
            if state["thickness_nm"] != thickness:
                raise ValueError("Unexpected specimen thickness")
            if not np.allclose(
                [
                    state["defocus_nm"],
                    state["aberrations"]["A1"],
                    state["aberrations"]["A1a"],
                ],
                [df, ast, angle],
            ):
                raise ValueError("Unexpected aberrations")
            frame = tem.acquire()
            if (
                frame.image.shape != (224, 224)
                or abs(frame.calibration["pixel_A"] - 0.892857) > 1e-6
            ):
                raise ValueError("Unexpected camera geometry")
            image = frame.image.astype(float)
            dose = DOSES[i % 4]
            if dose != "noise-free":
                if study:
                    rng = np.random.default_rng([seed, i, 1 if study == "negative" else 2])
                image = rng.poisson(image * (dose / image.mean())).astype(float)
            if displaced == "fractional":
                dy, dx = rng.uniform(-4, 4, size=2)
                image = shift(image, (dy, dx), order=1, mode="constant")
            elif displaced:
                dy, dx = rng.integers(-4, 5, size=2)
                while dy == dx == 0:
                    dy, dx = rng.integers(-4, 5, size=2)
                image = shift(image, (dy, dx), order=0, mode="constant")
            if background == "plane":
                level = float(rng.uniform(0.05, 0.12))
                a = rng.uniform(0, 2 * np.pi)
                slopes = np.array([np.sin(a), np.cos(a)])
                slopes *= level * 0.9 / np.abs(slopes).sum()
                y, x = [np.linspace(-1, 1, n) for n in image.shape]
                image = image + image.mean() * (
                    level + slopes[0] * y[:, None] + slopes[1] * x
                )
            elif background:
                level = float(rng.uniform(0.02, 0.15))
                image = image + level * image.mean()
            key = f"ctf-{i:03}"
            np.save(folder / f"{key}.npy", image)
            fit = tem.fit_ctf_image(image, 0.892857, 200, 1.2)
            rows.append(
                [
                    key,
                    dose,
                    df,
                    ast,
                    angle,
                    *[fit[k] for k in FIELDS[1:4]],
                    fit["score"],
                    thickness,
                    *([dy, dx] if displaced else []),
                    *([level] if background else []),
                    *(slopes if background == "plane" else []),
                ]
            )
    finally:
        tem.close()
    return rows


if __name__ == "__main__":
    if args.study and (args.count != 96 or args.vary_thickness != "half" or args.displaced or args.add_background):
        p.error("Use --count 96 --half-steps with --study")
    args.folder.mkdir()
    with ProcessPoolExecutor(4) as pool, (args.folder / "paired.csv").open(
        "x", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "case",
                "dose",
                *FIELDS[1:4],
                "df",
                "ast",
                "angle",
                "quality",
                "thickness_nm",
                *(["dy", "dx"] if args.displaced else []),
                *(["added_ratio"] if args.add_background else []),
                *(["slope_y", "slope_x"] if args.add_background == "plane" else []),
            ]
        )
        for rows in pool.map(
            generate,
            [
                (
                    args.folder,
                    args.seed,
                    i,
                    min(i + 12, args.count),
                    args.vary_thickness,
                    args.displaced,
                    args.add_background,
                    args.study,
                )
                for i in range(0, args.count, 12)
            ],
        ):
            writer.writerows(rows)
            stream.flush()
