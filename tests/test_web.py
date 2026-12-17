import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from urllib.request import build_opener, ProxyHandler, Request
from urllib.error import HTTPError

import numpy as np
from src.benchmark.sensitivity import perturb
from src.web.server import Server, describe, pixels


class LocalAnalysis(unittest.TestCase):
    def test_offline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with Server(root, root, root) as server:
                urlopen = build_opener(ProxyHandler({})).open
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    with urlopen(server.origin + "/saved") as f:
                        data = json.load(f)
                    self.assertFalse(data["images"])
                    self.assertIn("TEM-view", data["missing"])
                    self.assertEqual(len(data["rows"]), 92)
                    self.assertEqual(
                        data["csv"], Path("validation/predictions.csv").read_text()
                    )
                    for route in ["/", "/style.css", "/app.js"]:
                        with urlopen(server.origin + route) as f:
                            self.assertTrue(f.read())
                    with self.assertRaises(HTTPError) as err:
                        urlopen(Request(server.origin + "/analyze", data=b""))
                    self.assertEqual(err.exception.code, 403)
                    err.exception.close()
                finally:
                    server.shutdown()
                    thread.join()

    @unittest.skipUnless(
        os.getenv("RECOMPUTED_CSV"), "requires a complete simulator run"
    )
    def test_saved_export_matches_recomputation(self):
        self.assertEqual(
            Path(os.environ["RECOMPUTED_CSV"]).read_text(),
            Path("validation/predictions.csv").read_text(),
        )

    def test_invalid_export(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            text = Path("validation/predictions.csv").read_text()
            path.write_text(text.replace("ctf-000,", "ctf-000,nan", 1))
            with self.assertRaisesRegex(ValueError, "defocus_nm"):
                describe(path, Path(tmp) / "absent.csv")

    def test_pixels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = root / "cases.csv"
            cases.write_text(
                "case,file,part\na,a.npz,ctf\nb,b.npz,diffraction\nc,../c.npz,ctf\n"
            )
            for key, kind, n in [("a", "image", 224), ("b", "pattern", 256)]:
                np.savez(
                    root / (key + ".npz"), **{kind: np.arange(n * n).reshape(n, n)}
                )
                data = pixels(cases, key)
                self.assertEqual(len(data), n * n)
                self.assertEqual((data[0], data[-1]), (0, 255))
            with self.assertRaisesRegex(ValueError, "Invalid image path"):
                pixels(cases, "c")

    def test_perturbations(self):
        image = np.array([[0.0, 2.0], [1.0, 1.0]])
        np.testing.assert_array_equal(perturb(image, "translation"), [[2, 0], [1, 1]])
        np.testing.assert_allclose(perturb(image, "background"), image + 0.05)
        np.testing.assert_array_equal(perturb(image, "control"), image)
        with self.assertRaises(ValueError):
            perturb(image, "unknown")
