"""Combine the official notebook's CTF baseline with part B measurements."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from src.pipelines.files import FIELDS, read_rows, validate


def combine(cases: Path, part_b: Path, output: Path, microscope) -> None:
    rows = read_rows(cases, ["case", "part", "file", "pixel_A", "kV", "Cs_mm"])
    diffraction = read_rows(part_b, FIELDS)
    if set(diffraction) != {
        k for k, row in rows.items() if row["part"] == "diffraction"
    }:
        raise ValueError("Part B case mismatch")
    import numpy as np

    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "predictions.csv"
        with path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for key, row in rows.items():
                if key in diffraction:
                    writer.writerow(diffraction[key])
                    continue
                with np.load(cases.parent / row["file"]) as f:
                    fit = microscope.fit_ctf_image(
                        f["image"],
                        float(row["pixel_A"]),
                        float(row["kV"]),
                        float(row["Cs_mm"]),
                    )
                writer.writerow({"case": key, **{k: fit[k] for k in FIELDS[1:4]}})
        validate(cases, path)
        output.hardlink_to(path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "part_b", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    import temview_kit
    tem = temview_kit.connect()
    try:
        combine(args.cases, args.part_b, args.output, tem)
    finally:
        tem.close()
