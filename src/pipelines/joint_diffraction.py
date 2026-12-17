"""Write a new complete candidate with registered diffraction estimates."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cases", "previous", "bank", "output"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--recovery", action="store_true", help="Retry rejected fits against all phases"
    )
    p.add_argument(
        "--recenter",
        action="store_true",
        help="Estimate the direct beam offset before phase recovery",
    )
    args = p.parse_args()

import numpy as np
from src.diffraction.registration import joint, recentered, recover
from src.diffraction.tem_replay import load_bank
from src.pipelines.comparison import registered_template, normalize_pair, save_pair
from src.pipelines.uncertainty import pattern_errors
from src.pipelines.files import FIELDS, read_rows, validate


def predict(
    cases: Path,
    previous: Path | None,
    folder: Path,
    output: Path,
    *,
    comparisons: Path | None = None,
    recovery: bool = False,
    recenter: bool = False,
):
    recovery = recovery or recenter
    if validate(cases, previous) != {"ctf": 60, "diffraction": 32}:
        raise ValueError("Expected 60 TEM images and 32 patterns")
    data = read_rows(cases, ["case", "camera_length_mm", "k_per_px_invA", "kV"])
    rows = (
        read_rows(previous, FIELDS)
        if previous is not None
        else {
            key: {"case": key}
            for key, row in data.items()
            if row["part"] == "diffraction"
        }
    )
    checks = output.with_suffix(".checks.csv")
    if checks.exists() or output.exists():
        raise FileExistsError("Use a new output name")
    with checks.open("x", newline="") as stream:
        writer = csv.writer(stream)
        fields = "case specimen a_A angle_deg similarity dy dx rejection".split()
        writer.writerow(fields + (["recovery_reason"] if recovery else []))
        fit_pattern = recentered if recenter else (recover if recovery else joint)
        rejected = []
        for key, row in data.items():
            if row["part"] != "diffraction":
                continue
            bank, k = load_bank(folder, int(row["camera_length_mm"]))
            if float(row["kV"]) != 200 or not np.isclose(
                k, float(row["k_per_px_invA"]), rtol=0, atol=5.1e-9
            ):
                raise ValueError(f"{key}: unsupported calibration")
            with np.load(cases.parent / row["file"]) as f:
                image = f["pattern"].astype(float)
            try:
                fit = fit_pattern(image, bank, k)
            except ValueError as exc:
                writer.writerow(
                    [key, *([None] * 6), str(exc)] + ([""] if recovery else [])
                )
                rejected.append(key)
                continue
            writer.writerow(
                [
                    key,
                    fit.specimen,
                    fit.cell,
                    fit.angle,
                    fit.similarity,
                    fit.dy,
                    fit.dx,
                    "",
                ]
                + ([fit.recovery_reason] if recovery else [])
            )
            if comparisons is not None:
                model, mask = registered_template(image, bank[fit.specimen], fit, k)
                uncertainty = pattern_errors(
                    key,
                    row["counts_per_px"],
                    model,
                    fit,
                    lambda sample: fit_pattern(sample, bank, k),
                )
                save_pair(
                    comparisons,
                    key,
                    image,
                    *normalize_pair(image, model, mask),
                    uncertainty=uncertainty,
                )
            rows[key].update(specimen=fit.specimen, a_A=f"{fit.cell:.6f}")
    if rejected:
        raise ValueError(f"Rejected patterns: {rejected}. See {checks}")
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "candidate.csv"
        with path.open("x", newline="") as stream:
            table = csv.DictWriter(stream, fieldnames=FIELDS)
            table.writeheader()
            table.writerows(rows.values())
        if previous is not None:
            validate(cases, path)
        output.hardlink_to(path)


if __name__ == "__main__":
    predict(
        args.cases,
        args.previous,
        args.bank,
        args.output,
        recovery=args.recovery,
        recenter=args.recenter,
    )
