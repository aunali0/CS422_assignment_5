"""Run with: uv run python -m unittest discover -s tests -v."""

import os
import subprocess
import sys
import unittest
from pathlib import Path

from algorithms import ALGORITHMS

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RegisteredAlgorithmTests(unittest.TestCase):
    def test_rank_counts_and_trace(self) -> None:
        for key, specification in ALGORITHMS.items():
            for ranks in (1, 2, 3, 4, 8):
                if not specification.supports_ranks(ranks):
                    continue
                with self.subTest(algorithm=key, ranks=ranks):
                    command = [
                        sys.executable,
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        f"--nproc-per-node={ranks}",
                        "main.py",
                        "--check",
                        key,
                    ]
                    if key != "ring" or ranks != 4:
                        command.append("--no-trace")
                    try:
                        result = subprocess.run(
                            command,
                            cwd=PROJECT_ROOT,
                            capture_output=True,
                            text=True,
                            timeout=180,
                            env={**os.environ, "OMP_NUM_THREADS": "1"},
                        )
                    except subprocess.TimeoutExpired as exc:
                        self.fail(f"{ranks} ranks did not finish within 180 seconds: {exc}")
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn(f"PASS: {specification.name}; {ranks} ranks;", result.stdout)
                    self.assertEqual(result.stdout.count(f"PASS: {specification.name};"), 1)
                    self.assertIn("9 cases x 3 runs", result.stdout)
                    self.assertIn("8 invalid-buffer checks.", result.stdout)
                    if key == "ring" and ranks == 4:
                        self._check_trace(result.stdout)
                    else:
                        self.assertNotIn("Ring AllGather trace", result.stdout)

    def _check_trace(self, output: str) -> None:
        self.assertIn("Rank 0: block 0 = [0, 1, 2, 3]", output)
        self.assertIn("Verified result on every rank (rank order):", output)
        for round_number in (1, 2, 3):
            heading = f"Round {round_number}/3\n"
            self.assertEqual(output.count(heading), 1)
            section = output.split(heading)[1].split("\n\n", 1)[0]
            positions = [section.index(f"  Rank {rank}:") for rank in range(4)]
            self.assertEqual(positions, sorted(positions))
        # An independent concrete example: rank 0 forwards rank 3's block in round 2.
        second_round = output.split("Round 2/3\n")[1].split("\n\n", 1)[0]
        self.assertIn("send block 3 -> rank 1: [300, 301, 302, 303]", second_round)
        self.assertIn(
            "receive block 2 <- rank 3: [200, 201, 202, 203]; have [0, 2, 3]", second_round
        )


if __name__ == "__main__":
    unittest.main()
