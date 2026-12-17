"""Fit each simulated image at both defocus signs and check the noise threshold."""

import argparse
import csv
from pathlib import Path
from multiprocessing import get_context

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("negative", "positive", "grid", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()

import numpy as np
from src.ctf.lens import Lens, components, minimize, polar
from src.pipelines.files import read_rows


def label(a: float, b: float, limit: float) -> str:
    if a <= limit:
        return "ambiguous" if b <= limit else "correct"
    return "wrong" if b <= limit else "reject"


def prepare(paths, grid):
    global X, starts, jobs, lens
    lens = Lens(grid)
    keys = ("dose", "astigmatism_nm", "astigmatism_deg", "thickness_nm")
    truth = [
        read_rows(p / "paired.csv", ["case", "defocus_nm", *keys, "df", "ast", "angle"])
        for p in paths
    ]
    if set(truth[0]) != set(truth[1]) or len(truth[0]) != 96:
        raise ValueError("Expected 96 matched pairs")
    jobs = []
    for k, t in truth[0].items():
        u = truth[1][k]
        if not (
            all(t[x] == u[x] for x in keys)
            and float(t["defocus_nm"]) == -float(u["defocus_nm"]) < 0
        ):
            raise ValueError("Unpaired conditions: " + k)
    for i, group in enumerate(truth):
        for k, r in group.items():
            jobs.append((i, k, [float(r[x]) for x in ("df", "ast", "angle")]))
    # Same grid and initial guesses on both sides. No truth fields enter the fit.
    X = np.stack([np.load(paths[i] / (k + ".npy")) for i, k, _ in jobs])
    Y = (X / X.mean(axis=(1, 2), keepdims=True) - 1).reshape(len(X), -1)
    starts = {}
    for s in [-1, 1]:
        V = np.array([v for v in Lens.guesses((0, 0, 0))])
        V[:, 0] *= -s
        refs = np.array([abs(lens.propagate(v)[1]) ** 2 for v in V]).reshape(len(V), -1)
        refs = refs / refs.mean(axis=1, keepdims=True) - 1
        starts[s] = V[
            np.argsort((refs * refs).sum(axis=1) - 2 * Y @ refs.T, axis=1)[:, :3]
        ]
    del refs, Y
    return truth


def fit(j):
    i, k, (df, ast, angle) = jobs[j]
    image = X[j]
    lens.check_image(image)
    target = image / image.mean()
    limit = 1.1 / image.mean() + 1e-7 if image.mean() > 10 else 1e-7
    row = [i, k, limit]
    for s in [-1, 1]:
        bounds = [(-150, -20) if s < 0 else (20, 150), (-40, 40), (-40, 40), (10, 25)]
        best = None
        for v in [
            components(s * abs(df), ast, angle),
            *starts[s][j],
            components(s * abs(df), ast, angle + 90),
        ]:
            r = minimize(
                lens.loss,
                np.append(v, 15.0),
                args=(target,),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options=dict(ftol=1e-14, gtol=1e-10, maxiter=80),
            )
            if r.success and np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
            if best is not None and best.fun <= limit:
                break
        if best is None:
            raise ValueError((j, s))
        row.extend([best.fun, *polar(best.x[:3]), best.x[3]])
    return row


if __name__ == "__main__":
    truth = prepare([args.negative, args.positive], args.grid)
    with get_context("fork").Pool(10) as pool, args.output.open(
        "x", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "case truth_nm astigmatism_nm dose initial_nm result loss_true loss_other threshold estimated_nm".split()
        )
        for i, k, limit, *values in pool.imap(fit, range(len(jobs))):
            t = truth[i][k]
            loss, other = values[i * 5], values[(1 - i) * 5]
            result = label(loss, other, limit)
            writer.writerow(
                [
                    k,
                    t["defocus_nm"],
                    t["astigmatism_nm"],
                    t["dose"],
                    t["df"],
                    result,
                    loss,
                    other,
                    limit,
                    values[i * 5 + 1] if result == "correct" else "",
                ]
            )
