import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copytree, copy
from src.benchmark.evidence import verify, compare, rows
from src.benchmark.sign_check import label


class EvidenceTests(unittest.TestCase):
    def test_manifest(self):
        verify(Path("."))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            copytree("validation", root / "validation")
            (root / "delivery").mkdir()
            copy("delivery/evidence.json", root / "delivery")
            (root / "README.md").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                verify(root)

    def test_pairing(self):
        a, b = rows("predictions"), rows("previous")
        self.assertEqual(len(compare(a, b[::-1])), 24)
        with self.assertRaises(ValueError):
            compare(a, b[:-1] + b[:1])
        a[0]["defocus_nm"] = "0"
        with self.assertRaises(ValueError):
            compare(a, b)

    def test_sign_threshold(self):
        self.assertEqual([label(x,y,1) for x in (1,2) for y in (1,2)],
                         ["ambiguous", "correct", "wrong", "reject"])
