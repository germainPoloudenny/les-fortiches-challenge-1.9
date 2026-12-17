import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.benchmark.synthetic import benchmark


class Scoring(unittest.TestCase):
    def check_error(self, delta):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.csv"
            with patch("src.benchmark.synthetic.simulate", return_value=(None, 4.0)), patch(
                "src.benchmark.synthetic.estimate", return_value=("au", 4.0 + delta)
            ):
                benchmark(path, 1)
            with path.open() as stream:
                row = next(csv.DictReader(stream))
            expected = 50 + 50 * math.exp(-((delta / 0.02) ** 2))
            self.assertAlmostEqual(float(row["score"]), expected, msg="Score mismatch")

    def test_tolerance(self):
        self.check_error(0.02)

    def test_half(self):
        self.check_error(0.01)


if __name__ == "__main__":
    unittest.main()
