import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from urllib.request import build_opener, ProxyHandler
from urllib.error import HTTPError

from src.web.server import Server


class PreviewTests(unittest.TestCase):
    def test_without_kit(self):
        get = build_opener(ProxyHandler({})).open
        with TemporaryDirectory() as tmp, Server(*([Path(tmp)] * 3)) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                with get(server.origin + "/saved") as f:
                    data = json.load(f)
                self.assertTrue(data["previews"])
                self.assertFalse(data["images"])
                self.assertEqual(len(data["rows"]), 92)
                for row in data["rows"]:
                    self.assertIn(row["dose"], ["50", "200", "1000", "noise-free"])
                    with get(server.origin + "/preview/" + row["case"]) as f:
                        view = json.load(f)
                    n = 112 if row["case"].startswith("ctf-") else 128
                    self.assertEqual((view["width"], view["height"]), (n, n))
                    self.assertEqual(len(base64.b64decode(view["frames"])), 3 * n * n)
                    self.assertTrue(-1 <= view["cc"] <= 1)
                    self.assertGreaterEqual(view["rmse"], 0)
                with self.assertRaises(HTTPError) as err:
                    get(server.origin + "/preview/index")
                self.assertEqual(err.exception.code, 400)
                err.exception.close()
            finally:
                server.shutdown()
                thread.join()

    def test_partial_mask_and_zero_residual(self):
        import numpy as np
        from src.web.previews import reduce_frames

        a = np.full((3, 2, 4), 128, dtype=np.uint8)
        a[2, 0, 0] = 0
        a[0, 0, 0] = 0
        self.assertEqual(
            reduce_frames(a).tolist(), [[[96, 128]], [[128, 128]], [[0, 128]]]
        )

    def test_stale_predictions(self):
        from src.web.previews import load_previews

        with self.assertRaisesRegex(ValueError, "do not match"):
            load_previews({"csv": "stale", "rows": []})
