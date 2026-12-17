import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter

from src.pipelines.combined import combine
from src.pipelines.files import FIELDS, read_rows
from src.diffraction.tem_replay import match, refine


class Replay(unittest.TestCase):
    def test_scale_response(self):
        image = np.zeros((256, 256))
        image[[127, 128], [67, 188]] = 100
        ref = gaussian_filter(image, 1.0)
        for fraction in (-0.008, 0, 0.008):
            obs = affine_transform(
                ref, np.eye(2) * (1 + fraction), offset=-127.5 * fraction, order=1
            )
            cell = refine(obs, ref, 0.007, 4.0)
            self.assertAlmostEqual(cell, 4 * (1 + fraction), delta=0.003)

    def test_template(self):
        img = np.zeros((256, 256))
        img[127, 68] = 100
        name, margin = match(img, {"a": img, "b": img.T}, 0.007)
        self.assertEqual(name, "a")
        self.assertGreater(margin, 0.9)
        with self.assertRaises(ValueError):
            match(img * 0, {"a": img}, 0.007)

    def test_both_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases, b, out = (root / f for f in ("cases.csv", "B.csv", "all.csv"))
            cases.write_text(
                "case,part,file,pixel_A,kV,Cs_mm\nc,ctf,c.npz,0.8,200,1.2\nd,diffraction,d.npz,,200,\n"
            )
            np.savez(root / "c.npz", image=np.zeros((4, 4)))
            b.write_text(",".join(FIELDS) + "\nd,,,,si,5.43\n")
            tem = Mock()
            tem.fit_ctf_image.return_value = dict(
                defocus_nm=-80, astigmatism_nm=3, astigmatism_deg=4
            )
            combine(cases, b, out, tem)
            result = read_rows(out, FIELDS)
            self.assertEqual(result["d"]["specimen"], "si")
            self.assertEqual(result["c"]["defocus_nm"], "-80")
            self.assertEqual(result["d"]["defocus_nm"], "")
            with self.assertRaises(FileExistsError):
                combine(cases, b, out, tem)

    def test_hybrid_routing(self):
        from src.diffraction.tem_replay import measure
        from scipy.ndimage import rotate

        a = np.zeros((256, 256))
        for y in (90, 165):
            for x in (74, 181):
                a[y, x] = 100
        img = gaussian_filter(a, 1.0)
        bank = {"si": img, "au": img.T}
        scale = np.sqrt(3) / 5.431 / np.hypot(37.5, 53.5)
        self.assertEqual(measure(img, bank, scale, True)[-1], "calibrated")
        tilted = rotate(img, 7, order=1, reshape=False)
        name, raw, cell, _, _, method = measure(tilted, bank, scale, True)
        self.assertEqual((name, method), ("si", "spots"))
        self.assertEqual(raw, cell)
