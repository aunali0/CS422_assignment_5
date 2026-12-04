"""Check CLI option usage and algorithm rank limits."""

import subprocess
import sys
import unittest
from pathlib import Path

from algorithms import Algorithm

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_rank_restrictions(self) -> None:
        specification = Algorithm("Example", lambda a, b, **kw: None, power_of_two_only=True)
        self.assertTrue(all(specification.supports_ranks(ranks) for ranks in (1, 2, 4, 8, 16)))
        self.assertFalse(any(specification.supports_ranks(ranks) for ranks in (0, 3, 6)))

    def test_cli_rejects_ignored_options(self) -> None:
        for options in (["--check", "ring", "--sizes", "1MiB"], ["--plot", "all", "--trials", "3"]):
            result = subprocess.run(
                [sys.executable, "main.py", *options],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("options require", result.stderr)
