"""Generate reproducible AllGather plots from saved benchmark measurements."""

import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from algorithms import COLLECTIVE_NAMES, COLLECTIVES, Collective
from experiments import CSV_FIELDS, metadata_path
from tracing import print_summary

if TYPE_CHECKING:
    from matplotlib.figure import Figure

PLOT_TYPES = ("message_size", "rank_count", "all")


@dataclass(frozen=True)
class PlotPoint:
    algorithm: str
    ranks: int
    input_bytes_per_rank: int
    trial_count: int
    median_seconds: float


def source_collective(path: Path) -> Collective:
    """Historical files without a family field are the original AllGather runs."""
    sidecar = metadata_path(path)
    if not sidecar.exists():
        return "allgather"
    document = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("collective", "allgather") not in COLLECTIVES:
        raise ValueError(f"Invalid collective family in {sidecar}.")
    return document.get("collective", "allgather")


def latest_inputs(
    results_root: Path, experiment_type: str, collective: Collective = "allgather"
) -> list[Path]:
    """Select the latest dated experiment for each algorithm, without pooling runs."""
    latest = {}
    for path in sorted(results_root.glob(f"*/{experiment_type}/*/measurements.csv")):
        if source_collective(path) != collective:
            continue
        latest[path.parents[2].name] = path
    if not latest:
        raise ValueError(f"No {experiment_type} experiment CSVs found under {results_root}.")
    return list(latest.values())


def summarize_measurements(paths: Sequence[Path]) -> list[PlotPoint]:
    """Keep rank/size configurations separate and summarize their recorded trials."""
    return _summarize_snapshots({path: path.read_bytes() for path in dict.fromkeys(paths)})


def _summarize_snapshots(snapshots: dict[Path, bytes]) -> list[PlotPoint]:
    groups = defaultdict(list)
    required = set(CSV_FIELDS)
    for path, contents in snapshots.items():
        with io.StringIO(contents.decode("utf-8"), newline="") as stream:
            reader = csv.DictReader(stream)
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing benchmark columns in {path}.")
            for line, row in enumerate(reader, start=2):
                try:
                    algorithm = row["algorithm"].strip()
                    ranks = int(row["ranks"])
                    size = int(row["input_bytes_per_rank"])
                    trial = int(row["trial"])
                    seconds = float(row["elapsed_seconds"])
                    if (
                        not algorithm
                        or min(ranks, size, trial) <= 0
                        or not math.isfinite(seconds)
                        or seconds <= 0
                    ):
                        raise ValueError("invalid measurement")
                except (ValueError, TypeError, AttributeError) as exc:
                    raise ValueError(f"Invalid benchmark measurement at {path}:{line}.") from exc
                groups[algorithm, ranks, size].append(seconds)
    if not groups:
        raise ValueError("No benchmark measurements to plot.")
    return [
        PlotPoint(algorithm, ranks, size, len(times), median(times))
        for (algorithm, ranks, size), times in sorted(groups.items())
    ]


def fixed_parameter(points: Sequence[PlotPoint], experiment_type: str) -> int:
    """Reject comparisons that vary both rank count and message size."""
    if experiment_type not in ("message_size", "rank_count"):
        raise ValueError("Choose message_size or rank_count.")
    if experiment_type == "message_size":
        values = {point.ranks for point in points}
        parameter = "rank count"
    else:
        values = {point.input_bytes_per_rank for point in points}
        parameter = "input size per rank"
    if len(values) != 1:
        raise ValueError(f"The {experiment_type} plot requires a fixed {parameter}.")
    return values.pop()


def format_bytes(size: int) -> str:
    for unit, divisor in (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
        if size >= divisor:
            return f"{size / divisor:g} {unit}"
    return f"{size} B"


def make_figure(
    points: Sequence[PlotPoint], experiment_type: str, collective: Collective = "allgather"
) -> "Figure":
    """Render one curve per algorithm with explicit units and the fixed setting."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fixed = fixed_parameter(points, experiment_type)
    figure = Figure(figsize=(8, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    message_size = experiment_type == "message_size"
    x_value = (
        (lambda point: point.input_bytes_per_rank) if message_size else (lambda point: point.ranks)
    )
    for algorithm in sorted({point.algorithm for point in points}):
        series = sorted((point for point in points if point.algorithm == algorithm), key=x_value)
        axis.plot(
            [x_value(point) for point in series],
            [point.median_seconds * 1000 for point in series],
            marker="o",
            linewidth=2,
            markersize=5,
            label=algorithm,
        )
    ticks = sorted({x_value(point) for point in points})
    if message_size:
        axis.set_xscale("log", base=2)
        axis.set_xticks(ticks, [format_bytes(size) for size in ticks])
        axis.set_xlabel(
            "Input message size per rank (log scale)"
            if collective == "allgather"
            else "Broadcast message size (log scale)"
        )
        setting = f"{fixed} ranks"
        variable = "message size"
    else:
        axis.set_xticks(ticks)
        axis.set_xlabel("Number of ranks")
        setting = (
            f"{format_bytes(fixed)} input per rank"
            if collective == "allgather"
            else f"{format_bytes(fixed)} message from rank 0"
        )
        variable = "rank count"
    axis.set_title(
        f"{COLLECTIVE_NAMES[collective]}: completion time vs. {variable}\n{setting} | CPU/Gloo",
        pad=12,
    )
    axis.set_ylabel("Completion time (ms)")
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="upper left")
    counts = {point.trial_count for point in points}
    trials = f"{next(iter(counts))} trials" if len(counts) == 1 else "trials"
    figure.supxlabel(
        f"Median of {trials} per point; each trial records the slowest rank.", fontsize=9
    )
    return figure


def generate_plots(
    plot_type: str,
    *,
    inputs: Sequence[Path] | None = None,
    output_dir: Path | None = None,
    results_root: Path = Path("results"),
    collective: Collective = "allgather",
) -> list[Path]:
    """Save PDF figures and provenance; automatically use the latest experiments."""
    if plot_type not in PLOT_TYPES:
        raise ValueError(f"Plot type must be one of {PLOT_TYPES}.")
    if collective not in COLLECTIVES:
        raise ValueError(f"Collective must be one of {COLLECTIVES}.")
    if plot_type == "all" and inputs is not None:
        raise ValueError("Use --inputs with --plot message_size or --plot rank_count.")
    types = ("message_size", "rank_count") if plot_type == "all" else (plot_type,)
    prepared = []
    for experiment_type in types:
        paths = (
            list(dict.fromkeys(inputs))
            if inputs is not None
            else latest_inputs(results_root, experiment_type, collective)
        )
        if any(
            metadata_path(path).exists() and source_collective(path) != collective for path in paths
        ):
            raise ValueError("Input experiments must belong to the selected collective family.")
        snapshots = {path: path.read_bytes() for path in paths}
        points = _summarize_snapshots(snapshots)
        fixed = fixed_parameter(points, experiment_type)
        prepared.append((experiment_type, paths, points, fixed, snapshots))

    created = datetime.now(UTC)
    comparison_dir = (
        results_root / "plots" / collective / created.strftime("%Y-%m-%d_%H-%M-%S_%f_UTC")
    )
    saved = []
    for experiment_type, paths, points, fixed, snapshots in prepared:
        single_experiment = len(paths) == 1 and len({point.algorithm for point in points}) == 1
        directory = output_dir or (paths[0].parent if single_experiment else comparison_dir)
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"{collective}_{experiment_type}.pdf"
        figure = make_figure(points, experiment_type, collective)
        figure.savefig(destination)
        sources = [
            {
                "csv": str(path),
                "sha256": hashlib.sha256(snapshots[path]).hexdigest(),
                "metadata": str(metadata_path(path)) if metadata_path(path).exists() else None,
            }
            for path in paths
        ]
        metadata = {
            "plot_type": experiment_type,
            "collective": collective,
            "created_at_utc": created.isoformat(),
            "image": destination.name,
            "aggregation": "median of per-trial maximum rank times",
            "y_unit": "milliseconds",
            "fixed_parameter": {
                "ranks" if experiment_type == "message_size" else "input_bytes_per_rank": fixed
            },
            "sources": sources,
            "points": [asdict(point) for point in points],
        }
        metadata_path(destination).write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        saved.append(destination)
    directories = ", ".join(str(path) for path in dict.fromkeys(path.parent for path in saved))
    print_summary(
        f"{COLLECTIVE_NAMES[collective]} plots", f"{len(saved)} saved; directories={directories}"
    )
    return saved
