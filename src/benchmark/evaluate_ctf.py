"""Score baseline and retrieved aberrations using the official case scorer."""

import argparse
import csv
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "wave", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--align", action="store_true")
    p.add_argument(
        "--background",
        action="store_true",
        help="Retry rejected fits with uniform then sloping backgrounds",
    )
    args = p.parse_args()

from src.ctf.lens import Lens
import numpy as np
from src.pipelines.files import FIELDS


def evaluate(folder, wave, output, *, align=False, background=False):
    from score_analysis import case_score

    lens = Lens(wave)
    with (folder / "paired.csv").open() as f, output.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            "case dose baseline refined df ast angle residual fitted_nm rejection".split()
            + (["correction_y", "correction_x"] if align else [])
            + (["background_model"] if background else [])
        )
        for row in csv.DictReader(f):
            initial = [float(row[k]) for k in ("df", "ast", "angle")]

            def score(v):
                return case_score(dict(zip(FIELDS[1:4], v)), row)

            correction = None
            try:
                image = np.load(folder / (row["case"] + ".npy"))
                correction = lens.correction(image, initial) if align else (0, 0)
                fit, error, thickness, correction, mode = lens.fit_observation(
                    image,
                    initial,
                    correction=correction,
                    subpixel=align,
                    background=background,
                )
            except ValueError as exc:
                if not str(exc).startswith("Unverified model fit"):
                    raise
                writer.writerow(
                    [
                        row["case"],
                        row["dose"],
                        score(initial),
                        0,
                        "",
                        "",
                        "",
                        "",
                        "",
                        str(exc),
                    ]
                    + (list(correction or ("", "")) if align else [])
                    + (["rejected"] if background else [])
                )
            else:
                writer.writerow(
                    [
                        row["case"],
                        row["dose"],
                        score(initial),
                        score(fit),
                        *fit,
                        error,
                        thickness,
                        "",
                    ]
                    + (list(correction or ("", "")) if align else [])
                    + ([mode.name.lower()] if background else [])
                )
            out.flush()


if __name__ == "__main__":
    evaluate(
        args.folder,
        args.wave,
        args.output,
        align=args.align,
        background=args.background,
    )
