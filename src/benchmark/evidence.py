"""Check the distributed files and report paired differences and simulation errors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


def verify(root: Path):
    hashes = json.loads((root / "delivery/evidence.json").read_text())
    files = [root / "README.md", *sorted((root / "validation").glob("*"))]
    if set(hashes) != {p.relative_to(root).as_posix() for p in files}:
        raise ValueError("Unexpected manifest entries or missing files")
    for p in files:
        if hashlib.sha256(p.read_bytes()).hexdigest() != hashes[p.relative_to(root).as_posix()]:
            raise ValueError(f"Checksum mismatch: {p}")


def rows(name):
    with open(f"validation/{name}.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compare(current, previous):
    old = {r["case"]: r for r in previous}
    if len(current) != 92 or len(previous) != 92 or len(old) != 92 or set(old) != {r["case"] for r in current}:
        raise ValueError("Expected 92 distinct matched cases")
    shifts = []
    for r in current:
        p = old[r["case"]]
        if r == p:
            continue
        if not r["case"].startswith("diff-") or dict(p, a_A=r["a_A"]) != r:
            raise ValueError("Unexpected change: " + r["case"])
        shifts.append(abs(float(r["a_A"]) - float(p["a_A"])))
    return shifts


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    verify(Path("."))
    shifts = compare(rows("predictions"), rows("previous"))
    print(f"92 matched cases, {len(shifts)} changed lattice estimates, largest difference {max(shifts, default=0):.6f} Å")
    near = [r for r in rows("dose") if float(r["defocus_nm"]) == -22]
    if len(near) != 48 or any(r["rejection"] for r in near):
        raise ValueError("Expected 48 accepted near-focus simulations")
    for key in ["initial_df", "df"]:
        error = mean(abs(float(r[key]) + 22) for r in near)
        print(f"48 simulations at −22 nm, {key} mean absolute error {error:.4f} nm")
