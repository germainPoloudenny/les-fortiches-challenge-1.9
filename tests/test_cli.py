"""Argument parsing must also work before the optional simulator is set up."""

from pathlib import Path
import subprocess
import sys
import unittest


class CLI(unittest.TestCase):
    def check_request(self, *args, status):
        result = subprocess.run(
            [sys.executable, "-E", "run.py", "combined", *args],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, status, result.stderr)
        self.assertIn("usage:", result.stdout + result.stderr)

    def test_help(self):
        self.check_request("--help", status=0)

    def test_missing_arguments(self):
        self.check_request(status=2)


if __name__ == "__main__":
    unittest.main()
