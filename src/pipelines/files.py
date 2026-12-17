"""Validate TEM-view case manifests and prediction files before scoring."""
import argparse
import csv
import math
from collections import Counter
from pathlib import Path

FIELDS = ["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"]


def read_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        headers = reader.fieldnames or []
        if not set(required).issubset(headers) or len(headers) != len(set(headers)):
            raise ValueError(f"{path}: expected unique columns including {required}")
        rows = {}
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: malformed row")
            key = row["case"]
            if not key.strip() or key in rows:
                raise ValueError(f"{path}:{reader.line_num}: missing or duplicate case {key!r}")
            rows[key] = row
        if not rows:
            raise ValueError(f"{path}: no cases")
        return rows


def validate(cases, predictions=None):
    rows = read_rows(cases, ["case", "part", "file"])
    for key, row in rows.items():
        if row["part"] not in ("ctf", "diffraction") or not row["file"].strip():
            raise ValueError(f"{key}: invalid part or file")
    if predictions is not None:
        values = read_rows(predictions, FIELDS)
        validate_values(rows, values)
    return Counter(row["part"] for row in rows.values())


def validate_values(rows, values):
    if rows.keys() != values.keys():
        raise ValueError(f"Case mismatch: missing {sorted(rows.keys()-values.keys())}, "
                         f"unexpected {sorted(values.keys()-rows.keys())}")
    for key, row in values.items():
        ctf = rows[key]["part"] == "ctf"
        if not ctf and row["specimen"] not in ("au", "si", "sto"):
            raise ValueError(f"{key}: invalid specimen")
        for field in FIELDS[1:4] if ctf else ["a_A"]:
            try:
                value = float(row[field])
            except ValueError:
                raise ValueError(f"{key}: invalid {field}") from None
            if not math.isfinite(value) or (field == "a_A" and value <= 0):
                raise ValueError(f"{key}: invalid {field}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    try:
        counts = validate(args.cases, args.predictions)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"Checked {counts['ctf']} CTF and {counts['diffraction']} diffraction cases.")
    if args.predictions:
        print("Prediction format and case coverage verified.")
