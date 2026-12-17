"""Check the commands available from a clean checkout."""
from pathlib import Path
import subprocess
import sys
import unittest

from run import COMMANDS


class Layout(unittest.TestCase):
    def test_root(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(sorted(p.name for p in root.glob("*.py")), ["run.py"])
        self.assertTrue((root / "src/ctf/exit_wave.mjs").is_file())

    def test_commands(self):
        for command in COMMANDS:
            with self.subTest(command=command):
                result = subprocess.run(
                    [sys.executable, "run.py", command, "--help"],
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)
