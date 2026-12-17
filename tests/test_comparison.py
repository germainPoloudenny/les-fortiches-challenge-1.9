import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from src.diffraction.registration import Registration
from src.pipelines.comparison import compare, diffraction_pair, finalize, save_pair
from src.pipelines.files import FIELDS
from src.web.server import comparison, find_run


class Comparison(unittest.TestCase):
    def test_signed_residual_and_exclusion(self):
        a = np.array([[0.0, 2.0], [1.0, 4.0]])
        b = np.array([[1.0, 1.0], [1.0, 100.0]])
        with self.assertRaises(ValueError):
            compare(a, b, np.ones_like(a, dtype=bool) & (a != 4))
        b[1, 0] = 0
        mask = a != 4
        frames, rmse, cc, limit = compare(a, b, mask)
        self.assertAlmostEqual(rmse, 1.0)
        self.assertAlmostEqual(limit, 3.0)
        self.assertAlmostEqual(cc, 0.0)
        self.assertLess(frames[2, 0, 0], 128)
        self.assertGreater(frames[2, 0, 1], 128)
        self.assertEqual(frames[2, 1, 1], 0)
        self.assertEqual(frames[0, 1, 0], frames[1, 0, 0])
        with self.assertRaises(ValueError):
            compare(a, b, ~np.ones_like(mask))

    def test_shifted_template_excludes_direct_beam(self):
        ref = np.zeros((256, 256))
        ref[128, 128] = 1e6
        ref[128, 180] = 18
        observed = np.roll(ref, (2, -4), (0, 1))
        fit = Registration("au", 4.078, 0, 1, 2, -4)
        a, b, mask = diffraction_pair(observed, ref, fit, 0.01)
        self.assertFalse(mask[130, 124])
        self.assertTrue(mask[130, 176])
        frames, err, cc, _ = compare(a, b, mask)
        self.assertAlmostEqual(cc, 1.0)
        self.assertEqual(err, 0)
        self.assertTrue(np.all(frames[2][mask] == 128))

    def test_cache_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "analysis-test/comparisons"
            folder.mkdir(parents=True)
            cases = root / "cases.csv"
            cases.write_text("case,file,part\nctf-000,input.npz,ctf\n")
            image = np.arange(224**2).reshape(224, 224)
            np.savez(root / "input.npz", image=image)
            path = root / "predictions.csv"
            path.write_text(",".join(FIELDS) + "\nctf-000,-30,1,30,,\n")
            save_pair(folder, "ctf-000", image, image, image)
            self.assertIsNone(find_run(root, cases, path.read_text()))
            finalize(folder, path, cases)
            self.assertIsNone(
                find_run(root, cases, path.read_text().replace("-30", "-31"))
            )
            _, index = find_run(root, cases, path.read_text())
            result = json.loads(comparison(folder, index, cases, "ctf-000"))
            self.assertEqual(len(base64.b64decode(result["frames"])), 3 * 224**2)
            with self.assertRaises(ValueError):
                comparison(folder, index, cases, "../input")
            np.savez(root / "input.npz", image=image + 1)
            with self.assertRaisesRegex(ValueError, "Input image changed"):
                comparison(folder, index, cases, "ctf-000")
            (folder / "ctf-000.npz").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Comparison file changed"):
                comparison(folder, index, cases, "ctf-000")
