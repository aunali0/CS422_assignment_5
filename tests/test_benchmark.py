"""Verify timing boundaries, rank maxima, CSV handling, and real Gloo runs."""

import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from algorithms import Algorithm
from benchmark import benchmark_collective
from checks import make_input
from experiments import CSV_FIELDS, append_rows, metadata_path, save_results

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class BenchmarkTests(unittest.TestCase):
    def test_timing_excludes_setup_and_saves_the_rank_maximum(self) -> None:
        events = []
        buffers = []
        clocks = iter(
            (("start", 1_000_000), ("stop", 3_000_000), ("start", 5_000_000), ("stop", 9_000_000))
        )
        local_times = iter((0.002, 0.004))
        rank_maxima = iter((0.007, 0.009))

        def algorithm(local_input: torch.Tensor, output: torch.Tensor) -> None:
            events.append("algorithm")
            buffers.append((id(local_input), id(output)))
            output[0].copy_(local_input)
            output[1].copy_(make_input(1, local_input.numel(), local_input.dtype))

        def clock() -> int:
            event, timestamp = next(clocks)
            events.append(event)
            return timestamp

        def reduce(tensor: torch.Tensor, op: dist.ReduceOp) -> None:
            events.append("reduce")
            self.assertEqual(op, dist.ReduceOp.MAX)
            self.assertAlmostEqual(tensor.item(), next(local_times))
            tensor.fill_(next(rank_maxima))

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("benchmark.dist.get_rank", return_value=0),
            patch("benchmark.dist.get_world_size", return_value=2),
            patch("benchmark.dist.barrier", side_effect=lambda: events.append("barrier")),
            patch("benchmark.dist.all_reduce", side_effect=reduce),
            patch("benchmark.perf_counter_ns", side_effect=clock),
            patch(
                "benchmark.assert_collectively", side_effect=lambda errors: self.assertFalse(errors)
            ),
            patch("benchmark.print_summary"),
        ):
            path = Path(directory) / "timing.csv"
            benchmark_collective(
                Algorithm("Example", algorithm), sizes=[16], warmups=5, trials=2, output_path=path
            )
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))

        self.assertEqual(len(buffers), 1 + 5 + 2)  # Preflight, warmups, measured trials.
        self.assertEqual(len(set(buffers)), 1)
        self.assertEqual([float(row["elapsed_seconds"]) for row in rows], [0.007, 0.009])
        self.assertEqual([int(row["trial"]) for row in rows], [1, 2])
        for index, event in enumerate(events):
            if event == "start":
                self.assertEqual(
                    events[index - 1 : index + 4],
                    ["barrier", "start", "algorithm", "stop", "reduce"],
                )

    def test_csv_append_and_incompatible_headers(self) -> None:
        row = dict(zip(CSV_FIELDS, ("Example", 2, 1024, 1, 0.001), strict=True))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "results.csv"
            append_rows(path, [row])
            path.write_bytes(path.read_bytes().rstrip(b"\r\n"))
            append_rows(path, [row])
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], list(CSV_FIELDS))
            self.assertEqual(len(rows), 3)

            path.write_text("unrelated,data\n1,2\n", encoding="utf-8")
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "CSV header"):
                append_rows(path, [row])
            self.assertEqual(path.read_bytes(), original)

    def test_real_benchmarks_and_csv_metadata(self) -> None:
        # Check defaults, multiple sizes, zero warmups, and appending another run.
        # Algorithm rank coverage belongs to test_allgather.py.
        configurations = [
            (1, [], [1024], 20),
            (2, ["--sizes", "1KiB", "4KiB", "--warmups", "0", "--trials", "3"], [1024, 4096], 3),
        ]
        expected = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            for ranks, options, sizes, trials in configurations:
                with self.subTest(ranks=ranks):
                    command = [
                        sys.executable,
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        f"--nproc-per-node={ranks}",
                        "main.py",
                        "--benchmark",
                        "ring",
                        "--output",
                        str(path),
                        *options,
                    ]
                    result = subprocess.run(
                        command,
                        cwd=PROJECT_ROOT,
                        capture_output=True,
                        text=True,
                        timeout=180,
                        env={**os.environ, "OMP_NUM_THREADS": "1"},
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(result.stdout.count("PASS: Ring AllGather;"), 1)
                    self.assertNotIn("trace", result.stdout.lower())
                    self.assertIn(f"{ranks} ranks; benchmark;", result.stdout)
                    expected.extend(
                        ("Ring AllGather", ranks, size, trial)
                        for size in sizes
                        for trial in range(1, trials + 1)
                    )
                    with path.open(newline="", encoding="utf-8") as stream:
                        reader = csv.DictReader(stream)
                        self.assertEqual(reader.fieldnames, list(CSV_FIELDS))
                        rows = list(reader)
                    self.assertEqual(
                        [
                            (
                                row["algorithm"],
                                int(row["ranks"]),
                                int(row["input_bytes_per_rank"]),
                                int(row["trial"]),
                            )
                            for row in rows
                        ],
                        expected,
                    )
                    for row in rows:
                        seconds = float(row["elapsed_seconds"])
                        self.assertTrue(math.isfinite(seconds) and seconds > 0, row)
                    metadata = json.loads(metadata_path(path).read_text(encoding="utf-8"))
                    self.assertEqual(metadata["experiment_type"], "benchmark")
                    self.assertEqual(
                        len(metadata["runs"]),
                        configurations.index((ranks, options, sizes, trials)) + 1,
                    )
                    run = metadata["runs"][-1]
                    self.assertEqual(run["ranks"], ranks)
                    self.assertEqual(run["input_bytes_per_rank"], sizes)
                    self.assertEqual(run["trials_per_size"], trials)
                    self.assertEqual(run["row_count"], len(sizes) * trials)
                    self.assertLessEqual(
                        datetime.fromisoformat(run["started_at_utc"]),
                        datetime.fromisoformat(run["finished_at_utc"]),
                    )

    def test_automatic_experiment_folder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=2",
                    str(PROJECT_ROOT / "main.py"),
                    "--benchmark",
                    "ring",
                    "--experiment",
                    "message_size",
                    "--sizes",
                    "16B",
                    "32B",
                    "--warmups",
                    "0",
                    "--trials",
                    "1",
                ],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=180,
                env={**os.environ, "OMP_NUM_THREADS": "1"},
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            paths = list(
                Path(directory).glob("results/ring_allgather/message_size/*/measurements.csv")
            )
            self.assertEqual(len(paths), 1)
            timestamp = paths[0].parent.name
            datetime.strptime(timestamp, "%Y-%m-%d_%H-%M-%S_%f_UTC")
            with paths[0].open(newline="", encoding="utf-8") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)
            metadata = json.loads(metadata_path(paths[0]).read_text(encoding="utf-8"))
            self.assertEqual(metadata["experiment_type"], "message_size")
            self.assertEqual(metadata["runs"][0]["warmups_per_size"], 0)

    def test_invalid_benchmark_options(self) -> None:
        invalid_options = [
            ["--trials", "0"],
            ["--experiment", "rank_count", "--sizes", "1KiB", "2KiB"],
            ["--trace"],
        ]
        for options in invalid_options:
            with self.subTest(options=options):
                result = subprocess.run(
                    [sys.executable, "main.py", "--benchmark", "ring", *options],
                    cwd=PROJECT_ROOT,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("error:", result.stderr)

    def test_metadata_failure_restores_both_existing_files(self) -> None:
        row = dict(zip(CSV_FIELDS, ("Example", 2, 1024, 1, 0.001), strict=True))
        run = {
            "started_at_utc": "2026-01-01T00:00:00+00:00",
            "finished_at_utc": "2026-01-01T00:00:01+00:00",
            "ranks": 2,
            "input_bytes_per_rank": [1024],
            "row_count": 1,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            save_results(path, [row], "Example", "message_size", run)
            old_csv, old_metadata = path.read_bytes(), metadata_path(path).read_bytes()
            replace = Path.replace

            def fail_metadata(source: Path, target: Path) -> Path:
                if source.name == "metadata.json":
                    raise OSError("simulated metadata commit failure")
                return replace(source, target)

            with (
                patch("experiments.Path.replace", new=fail_metadata),
                self.assertRaisesRegex(OSError, "metadata commit"),
            ):
                save_results(path, [row], "Example", "message_size", run)
            self.assertEqual(path.read_bytes(), old_csv)
            self.assertEqual(metadata_path(path).read_bytes(), old_metadata)
            with self.assertRaisesRegex(ValueError, "rank count fixed"):
                save_results(path, [row], "Example", "message_size", {**run, "ranks": 4})
            self.assertEqual(path.read_bytes(), old_csv)


if __name__ == "__main__":
    unittest.main()
