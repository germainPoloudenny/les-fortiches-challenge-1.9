"""Inspect the saved table or run both TEM-view analyses on this machine."""

import argparse
import base64
import hashlib
import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", type=Path, default=Path("data/kit"))
    p.add_argument("--simulator", type=Path, default=Path("data/TEM-view"))
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

import numpy as np
from src.web.previews import load_previews
from src.pipelines.comparison import digest, fingerprint
from src.pipelines.analysis import analyze, cases_path, missing
from src.pipelines.files import FIELDS, read_rows, validate_values

ROOT = Path(__file__).parent
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}


def describe(path: Path, cases: Path):
    rows = read_rows(path, FIELDS)
    expected = {
        f"{part}-{i:03d}": {"part": part}
        for part, n in (("ctf", 60), ("diff", 32))
        for i in range(n)
    }
    if rows.keys() != expected.keys():
        raise ValueError("Expected 60 CTF images and 32 diffraction patterns")
    if cases.is_file():
        meta = read_rows(cases, ["case", "part", "counts_per_px"])
        validate_values(meta, rows)
        for key, row in rows.items():
            row["dose"] = meta[key]["counts_per_px"]
    else:
        validate_values(expected, rows)
    return dict(rows=list(rows.values()), csv=path.read_text(), source=str(path))


def detector(cases: Path, key: str) -> tuple[np.ndarray, bool]:
    meta = read_rows(cases, ["case", "file", "part"])
    row = meta[key]
    path = (cases.parent / row["file"]).resolve()
    if not path.is_relative_to(cases.parent.resolve()) or path.suffix != ".npz":
        raise ValueError("Invalid image path")
    ctf = row["part"] == "ctf"
    size = 224 if ctf else 256
    with np.load(path) as f:
        image = f["image" if ctf else "pattern"].astype(float)
    if image.shape != (size, size) or not np.isfinite(image).all() or image.min() < 0:
        raise ValueError("Invalid detector image")
    return image, ctf


def pixels(cases: Path, key: str) -> bytes:
    image, ctf = detector(cases, key)
    if not ctf:
        image = np.log1p(image / max(image.mean(), 1e-12))
    lo, hi = np.percentile(image, [0.2, 99.98])
    return (
        np.clip((image - lo) * 255 / max(hi - lo, 1e-12), 0, 255)
        .astype(np.uint8)
        .tobytes()
    )


def saved_estimates(path: Path, cases: Path, data: dict):
    stored = path.with_name("uncertainty.json")
    if not stored.is_file():
        return
    report = json.loads(stored.read_text())
    if hashlib.sha256(data["csv"].encode()).hexdigest() != report["predictions"] or (
        cases.is_file() and fingerprint(data["csv"], cases) != report["table"]
    ):
        data["uncertaintyWarning"] = (
            "Saved uncertainty data do not match these files. Run analysis again."
        )
        return
    for row in data["rows"]:
        key = row["case"]
        sample = report["rows"][key]
        if cases.is_file() and digest(detector(cases, key)[0]) != sample["image"]:
            data["uncertaintyWarning"] = (
                "Some input images changed. Run analysis again."
            )
            continue
        row["uncertainty"] = sample["estimate"]


def find_run(output: Path, cases: Path, csv: str):
    if not cases.is_file():
        return None
    token = fingerprint(csv, cases)
    indices = output.glob("analysis-*/comparisons/index.json")
    for path in sorted(indices, key=lambda p: p.stat().st_mtime, reverse=True):
        index = json.loads(path.read_text())
        if index["table"] == token:
            return path.parent, index
    return None


def comparison(folder: Path, index: dict, cases: Path, key: str) -> bytes:
    if key not in index["files"] or not key.replace("-", "").isalnum():
        raise ValueError("Unknown comparison")
    raw = (folder / (key + ".npz")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != index["files"][key]:
        raise ValueError("Comparison file changed. Run analysis again.")
    image, ctf = detector(cases, key)
    with np.load(io.BytesIO(raw)) as record:
        if digest(image) != str(record["digest"]):
            raise ValueError("Input image changed. Run analysis again.")
        frames = record["frames"]
        _, height, width = frames.shape
        metrics = {k: float(record[k]) for k in ("cc", "rmse", "limit")}
        if (
            frames.shape[0] != 3
            or frames.dtype != np.uint8
            or not (1 <= height <= 256 and 1 <= width <= 256)
        ):
            raise ValueError("Invalid comparison frames")
        payload = dict(
            width=width,
            height=height,
            **metrics,
            uncertainty=json.loads(str(record["uncertainty"]))
            if "uncertainty" in record
            else None,
            frames=base64.b64encode(frames).decode(),
        )
        return json.dumps(payload, allow_nan=False).encode()


# Adapted from the team's standalone 1.1 loopback server.
class Server(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, kit, simulator, output):
        super().__init__(("127.0.0.1", 0), Handler)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.kit, self.simulator, self.output = kit, simulator, output
        self.cases = cases_path(kit)
        self.lock = threading.Lock()
        self.reports = {}
        self.previews = {}


class Handler(BaseHTTPRequestHandler):
    def send(self, data, kind="text/plain; charset=utf-8", status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        return "http://" + self.headers.get("Host", "") == self.server.origin

    def result(self, path):
        s = self.server
        data = describe(path, s.cases)
        report = find_run(s.output, s.cases, data["csv"])
        if report:
            folder, index = report
            token = folder.parent.name
            s.reports[token] = (folder, index, data["csv"])
            data["report"] = token
        if path.parent == Path("validation"):
            saved_estimates(path, s.cases, data)
            if not report and not data.get("uncertaintyWarning"):
                s.previews = load_previews(data)
                data["previews"] = True
        data.update(missing=missing(s.kit, s.simulator), images=s.cases.is_file())
        self.send(json.dumps(data, allow_nan=False).encode(), "application/json")

    def do_GET(self):
        if not self.local():
            return self.send_error(403)
        try:
            if self.path in FILES:
                name, kind = FILES[self.path]
                return self.send((ROOT / name).read_bytes(), kind)
            if self.path == "/saved":
                return self.result(Path("validation/predictions.csv"))
            if self.path.startswith("/preview/"):
                key = self.path.removeprefix("/preview/")
                view = self.server.previews.get(key)
                if view is None:
                    raise ValueError("Unknown preview")
                return self.send(json.dumps(view).encode(), "application/json")
            if self.path.startswith("/comparison/"):
                _, _, token, key = self.path.split("/")
                folder, index, csv = self.server.reports[token]
                if fingerprint(csv, self.server.cases) != index["table"]:
                    raise ValueError("Input settings changed. Run analysis again.")
                return self.send(
                    comparison(folder, index, self.server.cases, key),
                    "application/json",
                )
            if self.path.startswith("/image/"):
                return self.send(
                    pixels(self.server.cases, self.path[7:]), "application/octet-stream"
                )
            self.send_error(404)
        except (ValueError, OSError, KeyError) as exc:
            self.send(str(exc).encode(), status=400)

    def do_POST(self):
        s = self.server
        if (
            not self.local()
            or self.headers.get("Origin") != s.origin
            or self.headers.get("X-Local-App") != "1"
        ):
            return self.send_error(403)
        if (
            self.path != "/analyze"
            or self.headers.get("Content-Length", "0") != "0"
            or self.headers.get("Transfer-Encoding")
        ):
            return self.send_error(400)
        if not s.lock.acquire(False):
            return self.send(b"An analysis is already running.", status=409)
        try:
            path = analyze(s.kit, s.simulator, s.output)
            self.result(path)
        except Exception as exc:
            self.send(str(exc).encode(), status=400)
        finally:
            s.lock.release()


if __name__ == "__main__":
    with Server(args.kit, args.simulator, Path("results/runs")) as server:
        print(server.origin + "/", flush=True)
        if not args.no_browser:
            webbrowser.open(server.origin + "/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
