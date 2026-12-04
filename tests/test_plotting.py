"""Check plot medians, units, comparison conditions, and the standalone CLI."""

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from plotting import (
    fixed_parameter,
    generate_plots,
    latest_inputs,
    make_figure,
    summarize_measurements,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("algorithm", "ranks", "input_bytes_per_rank", "trial", "elapsed_seconds")


def write_csv(path: Path, rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(rows)


class PlottingTests(unittest.TestCase):
    def test_medians_and_rendered_coordinates_for_multiple_algorithms(self) -> None:
        rows = [
            ("Ring", 8, 1024, 1, 0.001),
            ("Ring", 8, 1024, 2, 0.002),
            ("Ring", 8, 1024, 3, 0.100),
            ("Ring", 8, 4096, 1, 0.004),
            ("Ring", 8, 4096, 2, 0.008),
            ("Other", 8, 1024, 1, 0.003),
            ("Other", 8, 4096, 1, 0.007),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            write_csv(path, rows)
            points = summarize_measurements([path])
            figure = make_figure(points, "message_size")
            axis = figure.axes[0]
            curves = {line.get_label(): line for line in axis.lines}
            self.assertEqual(set(curves), {"Ring", "Other"})
            self.assertEqual(curves["Ring"].get_xdata().tolist(), [1024, 4096])
            self.assertEqual(curves["Ring"].get_ydata().tolist(), [2.0, 6.0])
            self.assertEqual(curves["Other"].get_ydata().tolist(), [3.0, 7.0])
            self.assertEqual(axis.get_xscale(), "log")
            self.assertEqual(axis.get_ylabel(), "Completion time (ms)")
            self.assertIn("8 ranks", axis.get_title())
            self.assertEqual(
                [point.trial_count for point in points if point.algorithm == "Ring"], [3, 2]
            )

    def test_invalid_measurements_and_mixed_fixed_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            for seconds in ("nan", "inf", "-0.1", "0"):
                with self.subTest(seconds=seconds):
                    write_csv(path, [("Ring", 8, 1024, 1, seconds)])
                    with self.assertRaisesRegex(ValueError, "Invalid benchmark measurement"):
                        summarize_measurements([path])
            write_csv(path, [("Ring", 8, 1024, 1, 0.001), ("Ring", 4, 4096, 1, 0.002)])
            points = summarize_measurements([path])
            with self.assertRaisesRegex(ValueError, "fixed rank count"):
                fixed_parameter(points, "message_size")
            with self.assertRaisesRegex(ValueError, "fixed input size"):
                fixed_parameter(points, "rank_count")

    def test_standalone_cli_selects_latest_runs_and_saves_both_plots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "results" / "ring_allgather"
            older = base / "message_size" / "2025-01-01_00-00-00_000000_UTC" / "measurements.csv"
            message = base / "message_size" / "2026-01-01_00-00-00_000000_UTC" / "measurements.csv"
            ranks = base / "rank_count" / "2026-01-01_00-00-00_000000_UTC" / "measurements.csv"
            write_csv(older, [("Ring", 8, 1024, 1, 9.0)])
            write_csv(message, [("Ring", 8, 1024, 1, 0.002), ("Ring", 8, 4096, 1, 0.006)])
            write_csv(ranks, [("Ring", 2, 1048576, 1, 0.003), ("Ring", 4, 1048576, 1, 0.008)])
            self.assertEqual(latest_inputs(root / "results", "message_size"), [message])
            rank_figure = make_figure(summarize_measurements([ranks]), "rank_count")
            self.assertEqual(rank_figure.axes[0].lines[0].get_xdata().tolist(), [2, 4])
            self.assertEqual(rank_figure.axes[0].lines[0].get_ydata().tolist(), [3.0, 8.0])
            self.assertIn("1 MiB input per rank", rank_figure.axes[0].get_title())
            result = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "main.py"), "--plot", "all"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=60,
                env={**os.environ, "MPLCONFIGDIR": str(root / "matplotlib-cache")},
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stdout.count("PASS: AllGather plots;"), 1)
            images = sorted(base.rglob("*.pdf"))
            self.assertEqual(len(images), 2)
            for path in images:
                self.assertIn(path.parent, (message.parent, ranks.parent))
                self.assertTrue(path.read_bytes().startswith(b"%PDF-"))
                metadata = json.loads(path.with_suffix(".metadata.json").read_text())
                self.assertEqual(metadata["y_unit"], "milliseconds")
                self.assertEqual(len(metadata["points"]), 2)
                self.assertEqual(len(metadata["sources"][0]["sha256"]), 64)

    def test_comparisons_use_shared_folder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first.csv", root / "second.csv"
            write_csv(first, [("First", 8, 1024, 1, 0.002), ("First", 8, 4096, 1, 0.006)])
            write_csv(second, [("Second", 8, 1024, 1, 0.003), ("Second", 8, 4096, 1, 0.007)])
            paths = generate_plots(
                "message_size", inputs=[first, second], results_root=root / "results"
            )
            self.assertEqual(paths[0].parents[2], root / "results" / "plots")
            metadata = json.loads(paths[0].with_suffix(".metadata.json").read_text())
            self.assertEqual(len(metadata["sources"]), 2)
            self.assertEqual(len(metadata["points"]), 4)
