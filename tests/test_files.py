from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from src.pipelines.files import FIELDS, validate


class FileTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cases = Path(tmp.name) / "cases.csv"
        self.cases.write_text("case,part,file\na,ctf,a.npz\nb,diffraction,b.npz\n")
        self.output = Path(tmp.name) / "predictions.csv"

    def check(self, data):
        self.output.write_text(",".join(FIELDS) + "\n" + data)
        return validate(self.cases, self.output)

    def test_both_parts(self):
        self.assertEqual(self.check("b,,,,au,4.1\na,-20,1,80,,\n"), {"ctf": 1, "diffraction": 1})

    def test_reject_incomplete_or_invalid(self):
        for body in ["", "b,,,,au,4\n", "a,1,2,3,,\na,1,2,3,,\n",
                     "a,nan,0,3,,\nb,,,,au,4", "a,-2,1,0,,\nb,,,,x,4",
                     "a,-2,1,0,,\nb,,,,si,0", "a,-2,1,0,,\nb,,,,si"]:
            with self.subTest(data=body), self.assertRaises(ValueError):
                self.check(body)
