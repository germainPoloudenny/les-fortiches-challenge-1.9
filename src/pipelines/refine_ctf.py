"""Refine part A from a complete TEM-view baseline CSV, preserving part B."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from src.ctf.lens import Lens
from src.pipelines.comparison import save_pair
from src.pipelines.uncertainty import lens_errors
from src.pipelines.files import FIELDS, read_rows, validate


def refine(
    cases: Path,
    baseline: Path,
    wave: Path,
    output: Path,
    *,
    comparisons: Path | None = None,
    align=False,
    background=False,
):
    validate(cases, baseline)
    inputs = read_rows(cases, ["case", "part", "file", "pixel_A", "kV", "Cs_mm"])
    rows = read_rows(baseline, FIELDS)
    lens = Lens(wave)
    for key, row in inputs.items():
        if row["part"] != "ctf":
            continue
        if not np.allclose(
            [float(row[k]) for k in ("pixel_A", "kV", "Cs_mm")],
            [20 * 10 / 224, 200, 1.2],
        ):
            raise ValueError(f"{key}: unsupported instrument")
        start = [float(rows[key][k]) for k in FIELDS[1:4]]
        with np.load(cases.parent / row["file"]) as f:
            image = f["image"]
            correction = lens.correction(image, start) if align else (0, 0)

            pair = []

            fit, error, thickness, correction, mode = lens.fit_observation(
                image,
                start,
                correction=correction,
                subpixel=align,
                background=background,
                observe=(lambda a, b: pair.append((a, b)))
                if comparisons is not None
                else None,
            )
        if comparisons is not None:
            ((observed, model),) = pair
            uncertainty = lens_errors(
                lens, fit, thickness, row["counts_per_px"], correction, mode
            )
            save_pair(comparisons, key, image, observed, model, uncertainty=uncertainty)
        print(
            key,
            error,
            thickness,
            *(correction if align else ()),
            *([mode.name.lower()] if background else []),
            flush=True,
        )
        for k, value in zip(FIELDS[1:4], fit):
            rows[key][k] = f"{value:.8f}"
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "refined.csv"
        with path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows.values())
        validate(cases, path)
        output.hardlink_to(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cases", "baseline", "wave", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--align", action="store_true")
    p.add_argument(
        "--background",
        action="store_true",
        help="Retry rejected fits with uniform then sloping backgrounds",
    )
    args = p.parse_args()
    refine(
        args.cases,
        args.baseline,
        args.wave,
        args.output,
        align=args.align,
        background=args.background,
    )
