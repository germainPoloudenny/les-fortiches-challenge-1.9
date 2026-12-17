"""Generate and validate half-size figures from one completed analysis."""

import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from src.pipelines.comparison import fingerprint


def reduce_frames(frames):
    n, h, w = frames.shape
    blocks = frames.reshape(n, h // 2, 2, w // 2, 2)
    result = np.rint(blocks.mean(axis=(2, 4))).astype(np.uint8)
    # Zero in the residual is a mask sentinel. Never average it into valid data.
    result[2][(blocks[2] == 0).any(axis=(1, 3))] = 0
    return result


def build(run: Path, cases: Path, output: Path):
    from src.web.server import comparison, describe

    table = describe(run / "predictions.csv", cases)
    folder = run / "comparisons"
    index = json.loads((folder / "index.json").read_text())
    if index["table"] != fingerprint(table["csv"], cases):
        raise ValueError("Comparison table mismatch")
    views = {}
    for row in table["rows"]:
        key = row["case"]
        view = json.loads(comparison(folder, index, cases, key))
        pixels = np.frombuffer(base64.b64decode(view["frames"]), np.uint8)
        frames = reduce_frames(pixels.reshape(3, view["height"], view["width"]))
        views[key] = dict(
            dose=row["dose"],
            width=frames.shape[2],
            height=frames.shape[1],
            frames=base64.b64encode(frames).decode(),
            **{name: view[name] for name in ("cc", "rmse", "limit")},
        )
    payload = dict(
        table=index["table"],
        views=views,
        predictions=hashlib.sha256(table["csv"].encode()).hexdigest(),
    )
    with output.open("xb") as f:
        f.write(gzip.compress(json.dumps(payload, allow_nan=False).encode(), mtime=0))


def load_previews(data, folder=Path("validation")):
    path = folder / "previews.json.gz"
    raw = path.read_bytes()
    manifest = json.loads(Path("delivery/evidence.json").read_text())
    if hashlib.sha256(raw).hexdigest() != manifest["validation/previews.json.gz"]:
        raise ValueError("Preview archive changed")
    payload = json.loads(gzip.decompress(raw))
    source = json.loads((folder / "uncertainty.json").read_text())
    if (
        payload["predictions"] != hashlib.sha256(data["csv"].encode()).hexdigest()
        or payload["table"] != source["table"]
        or set(payload["views"]) != {r["case"] for r in data["rows"]}
    ):
        raise ValueError("Preview data do not match these predictions")
    for row in data["rows"]:
        row["dose"] = payload["views"][row["case"]]["dose"]
    return payload["views"]
