"""Generate reference patterns and benchmark calibrated diffraction estimates."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import affine_transform

from src.diffraction.spots import SHELLS, estimate, peaks
from src.pipelines.files import FIELDS, read_rows

CAMERAS = (600, 800, 1000, 1500, 2000)


def generate(folder: Path) -> None:
    import temview_kit

    folder.mkdir()
    tem = temview_kit.connect()
    try:
        for name in SHELLS:
            for camera in CAMERAS:
                tem.set(mode="diff", specimen=name, camera_length_mm=camera, kV=200)
                frame = tem.acquire()
                np.savez(
                    folder / f"{name}-{camera}.npz",
                    pattern=frame.image,
                    scale=frame.calibration["k_per_px_invA"],
                )
    finally:
        tem.close()


def load_bank(folder: Path, camera: int) -> tuple[dict, float]:
    bank = {}
    scales = []
    for name in SHELLS:
        with np.load(folder / f"{name}-{camera}.npz") as f:
            bank[name] = f["pattern"].astype(float)
            scales.append(float(f["scale"]))
    if len(set(scales)) != 1 or not 0 < scales[0] < 1:
        raise ValueError("Inconsistent calibration")
    return bank, scales[0]


def similarities(
    image: np.ndarray, bank: dict, scale: float
) -> list[tuple[float, str]]:
    y, x = np.indices(image.shape)
    r = np.hypot(y - 127.5, x - 127.5) * scale
    mask = (r > 0.235) & (r < 0.83)

    def unit(a):
        v = np.sqrt(a[mask])
        if not np.isfinite(v).all() or not v.sum():
            raise ValueError("Invalid diffraction signal")
        return v / np.sqrt((v * v).sum())

    query = unit(image)
    scores = sorted(
        ((float((query * unit(ref)).sum()), name) for name, ref in bank.items()),
        reverse=True,
    )
    return scores


def match(image: np.ndarray, bank: dict, scale: float) -> tuple[str, float]:
    scores = similarities(image, bank, scale)
    return scores[0][1], scores[0][0] - scores[1][0]


def measure(image: np.ndarray, bank: dict, scale: float, hybrid: bool) -> tuple:
    name, raw = estimate(image, scale)
    scores = similarities(image, bank, scale)
    similarity, other = scores[0]
    margin = similarity - scores[1][0]
    if hybrid and (name != other or similarity < 0.90):
        return name, raw, raw, margin, similarity, "spots"
    if name != other:
        raise ValueError(f"inconsistent specimen assignments {name} vs {other}")
    cell = refine(image, bank[name], scale, SHELLS[name][0])
    return name, raw, cell, margin, similarity, "calibrated"


def refine(image: np.ndarray, ref: np.ndarray, scale: float, nominal: float) -> float:
    """Fit displacement of corresponding peaks relative to the simulated camera."""
    vectors, weights = peaks(ref, scale)
    # Restrict the fit to the strongest simulated spots, excluding diffuse rings.
    keep = weights >= 0.80 * weights.max()
    points = np.rint(vectors[keep] / scale + 127.5).astype(int)
    offsets = np.indices((9, 9)) - 4

    def centers(a):
        coords = []
        for y, x in points:
            patch = a[y - 4 : y + 5, x - 4 : x + 5].astype(float)
            if patch.shape != (9, 9):
                raise ValueError("Clipped reference spot")
            signal = np.maximum(0, patch - np.median(patch))
            if not signal.sum():
                raise ValueError("Missing diffraction signal")
            coords.append(
                [y, x] + (offsets * signal).sum(axis=(1, 2)) / signal.sum() - 127.5
            )
        return np.array(coords)

    base, obs = centers(ref), centers(image)
    ratio = (obs * base).sum() / (base * base).sum()
    return float(nominal / ratio)


def benchmark(folder: Path, output: Path, seed: int) -> None:
    from score_analysis import case_score

    rng = np.random.default_rng(seed)
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "camera truth dose repeat change cell method prediction a_A score".split()
        )
        for camera in CAMERAS:
            bank, scale = load_bank(folder, camera)
            for truth, ref in bank.items():
                for change in (0.0, -0.008, 0.008):
                    # Geometric sensitivity test, not a physical strain simulation.
                    factor = 1 + change
                    cell = SHELLS[truth][0] * factor
                    clean = (
                        ref
                        if not change
                        else affine_transform(
                            ref, np.eye(2) * factor, offset=-127.5 * change, order=1
                        )
                    )
                    for dose in (0, 50, 200, 1000):
                        for rep in range(5 if dose else 1):
                            image = (
                                rng.poisson(clean * (dose / clean.mean()))
                                if dose
                                else clean
                            )
                            name, a = estimate(image, scale)
                            fits = {
                                "spots": a,
                                "calibrated": refine(
                                    image, bank[name], scale, SHELLS[name][0]
                                ),
                            }
                            for method, value in fits.items():
                                score = case_score(
                                    dict(specimen=name, a_A=value),
                                    dict(specimen=truth, a_A=cell),
                                )
                                writer.writerow(
                                    [
                                        camera,
                                        truth,
                                        dose or "clean",
                                        rep,
                                        change,
                                        cell,
                                        method,
                                        name,
                                        value,
                                        score,
                                    ]
                                )


def predict(folder: Path, cases: Path, output: Path, hybrid: bool = False) -> None:
    rows = read_rows(
        cases, ["case", "part", "file", "camera_length_mm", "k_per_px_invA", "kV"]
    )
    predictions, checks = [], []
    for key, row in rows.items():
        if row["part"] != "diffraction":
            continue
        bank, scale = load_bank(folder, int(row["camera_length_mm"]))
        if float(row["kV"]) != 200 or abs(scale - float(row["k_per_px_invA"])) > 5.1e-9:
            raise ValueError(f"{key}: unsupported calibration")
        with np.load(cases.parent / row["file"]) as f:
            image = f["pattern"].astype(float)
        name, raw, cell, margin, similarity, method = measure(
            image, bank, scale, hybrid
        )
        predictions.append(dict(case=key, specimen=name, a_A=f"{cell:.6f}"))
        checks.append(
            [
                key,
                name,
                raw,
                cell,
                margin,
                np.array_equal(image, bank[name]),
                similarity,
                method,
            ]
        )
    if not predictions:
        raise ValueError("No diffraction cases")
    with output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(predictions)
    with output.with_suffix(".checks.csv").open("x", newline="") as f:
        audit = csv.writer(f)
        audit.writerow(
            "case specimen raw selected margin exact similarity method".split()
        )
        audit.writerows(checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=1912)
    parser.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()
    if bool(args.cases) != bool(args.output) or not (
        args.generate or args.cases or args.benchmark
    ):
        parser.error("Use --generate, --benchmark or --cases with --output")
    if args.generate:
        generate(args.bank)
    if args.cases:
        predict(args.bank, args.cases, args.output, args.hybrid)
    if args.benchmark:
        benchmark(args.bank, args.benchmark, args.seed)
