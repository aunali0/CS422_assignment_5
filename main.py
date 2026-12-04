"""Check, benchmark, and plot collective communication algorithms."""

import argparse
import os
import re
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from algorithms import ALGORITHMS, COLLECTIVES
from benchmark import benchmark_collective
from checks import assert_collectively, check_collective
from experiments import EXPERIMENT_TYPES
from tracing import TraceRecorder, format_transfer, print_summary


def parse_message_size(value: str) -> int:
    """Accept a positive byte count or an integer with a binary size suffix."""
    match = re.fullmatch(r"([0-9]+)\s*(B|KiB|MiB|GiB)?", value, flags=re.IGNORECASE)
    if match is None:
        raise argparse.ArgumentTypeError("use bytes or a size such as 1KiB or 8MiB")
    units = {"b": 1, "kib": 1024, "mib": 1024**2, "gib": 1024**3}
    size = int(match[1]) * units[(match[2] or "B").lower()]
    if size <= 0:
        raise argparse.ArgumentTypeError("message size must be positive")
    return size


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def check_gloo(trace_enabled: bool) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size < 2:
        raise ValueError("Run this communication check with at least two ranks.")

    left = (rank - 1) % world_size
    right = (rank + 1) % world_size
    send_buffer = torch.arange(4, dtype=torch.int64) + rank * 100
    receive_buffer = torch.empty_like(send_buffer)

    # Post both operations before waiting so every rank can make progress.
    receive_request = dist.irecv(receive_buffer, src=left)
    send_request = dist.isend(send_buffer, dst=right)
    receive_request.wait()
    send_request.wait()

    expected = torch.arange(4, dtype=torch.int64) + left * 100
    errors = []
    if not torch.equal(receive_buffer, expected):
        errors.append(
            f"Rank {rank}: expected {expected.tolist()} from rank {left}, "
            f"received {receive_buffer.tolist()}"
        )

    assert_collectively(errors)
    if trace_enabled:
        trace = TraceRecorder()
        trace.record(
            0,
            "One neighbor exchange",
            "; ".join(
                (
                    format_transfer("send", right, send_buffer),
                    format_transfer("receive", left, receive_buffer),
                )
            ),
        )
        trace.print_collectively("Gloo communication")


def validate_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject options that would otherwise be silently ignored by another mode."""
    provided = vars(args)
    benchmark_flags = {"sizes", "warmups", "trials", "experiment", "output"}
    plot_flags = {"inputs", "plot_dir", "collective"}
    if args.benchmark is None and benchmark_flags & provided.keys():
        parser.error("benchmark options require --benchmark")
    if args.plot is None and plot_flags & provided.keys():
        parser.error("plot options require --plot")
    if "trace" in provided and (args.plot is not None or args.benchmark is not None and args.trace):
        parser.error("--trace is only available for correctness checks")
    defaults = {
        "sizes": [1024],
        "warmups": 5,
        "trials": 20,
        "experiment": "benchmark",
        "output": None,
        "inputs": None,
        "plot_dir": None,
        "collective": "allgather",
        "trace": True,
    }
    for key, value in defaults.items():
        provided.setdefault(key, value)
    if args.benchmark and args.experiment == "rank_count" and len(set(args.sizes)) != 1:
        parser.error("a rank-count experiment requires one fixed --sizes value")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check, benchmark, or plot CPU collective communication algorithms.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=r"""Checks:
  gloo  Verify one neighbor exchange per rank (requires 2+ ranks).
  ring  Verify Ring AllGather with edge cases, inputs up to 8 MiB,
        multiple data types, and buffer reuse (supports 1+ ranks).

Benchmarks:
  --benchmark ring  Measure Ring AllGather and append per-trial maximum rank
                    times to CSV. Tracing is always disabled during benchmarks.

Examples:
  Verify communication between two local processes:
    uv run torchrun --standalone --nproc-per-node=2 main.py --check gloo

  Trace Ring AllGather and verify correctness with four local processes:
    uv run torchrun --standalone --nproc-per-node=4 main.py --check ring

  Benchmark two input sizes per rank, using 5 warmups and 20 trials each:
    uv run torchrun --standalone --nproc-per-node=4 main.py \
      --benchmark ring --experiment message_size --sizes 1KiB 1MiB

  Measure one rank-count configuration (repeat with 2, 4, and 8 ranks):
    uv run torchrun --standalone --nproc-per-node=2 main.py \
      --benchmark ring --experiment rank_count --sizes 1MiB

  Run the full correctness suite at 1, 2, 3, 4, and 8 ranks:
    uv run python -m unittest discover -s tests -v

  Generate both AllGather plots from the latest experiments (no torchrun):
    uv run python main.py --plot all

torchrun's --nproc-per-node sets the number of processes (ranks).
Add --no-trace to a check command to print only the test summary.
Results default to results/<algorithm>/<experiment>/<UTC timestamp>/.
Each run saves measurements.csv and measurements.metadata.json.
An explicit --output appends rows and records each invocation in the metadata.
Plotting uses median trial times, milliseconds, and one curve per algorithm.
""",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        choices=("gloo", *ALGORITHMS),
        help="select a check described below (default: gloo)",
    )
    mode.add_argument(
        "--benchmark",
        choices=ALGORITHMS,
        help="benchmark a registered algorithm and save raw timings to CSV",
    )
    mode.add_argument(
        "--plot",
        choices=("message_size", "rank_count", "all"),
        help="generate plots from saved results; run directly with python, without torchrun",
    )
    parser.add_argument(
        "--trace",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help="show a check's small-example transfers (default: enabled; checks only)",
    )
    benchmark_options = parser.add_argument_group("benchmark options (used with --benchmark)")
    benchmark_options.add_argument(
        "--sizes",
        nargs="+",
        type=parse_message_size,
        default=argparse.SUPPRESS,
        help="input bytes per rank, e.g. 1024 1KiB 8MiB (default: 1KiB)",
    )
    benchmark_options.add_argument(
        "--warmups",
        type=nonnegative_int,
        default=argparse.SUPPRESS,
        help="untimed warmup iterations per size (default: 5)",
    )
    benchmark_options.add_argument(
        "--trials",
        type=positive_int,
        default=argparse.SUPPRESS,
        help="measured trials per size (default: 20)",
    )
    benchmark_options.add_argument(
        "--experiment",
        choices=EXPERIMENT_TYPES,
        default=argparse.SUPPRESS,
        help="experiment label used in result folders and metadata (default: benchmark)",
    )
    benchmark_options.add_argument(
        "--output",
        type=Path,
        default=argparse.SUPPRESS,
        help="optional CSV path to append to (default: new dated experiment folder)",
    )
    plot_options = parser.add_argument_group("plot options (used with --plot)")
    plot_options.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        default=argparse.SUPPRESS,
        help="CSV files for a single plot type (default: latest experiment per algorithm)",
    )
    plot_options.add_argument(
        "--plot-dir",
        type=Path,
        default=argparse.SUPPRESS,
        help="PDF output directory (default: source experiment; shared folder for comparisons)",
    )
    plot_options.add_argument(
        "--collective",
        choices=COLLECTIVES,
        default=argparse.SUPPRESS,
        help="collective family to plot (default: allgather)",
    )
    args = parser.parse_args()
    validate_options(parser, args)
    if args.plot is not None:
        if "RANK" in os.environ:
            parser.error("run --plot directly with python, without torchrun")
        from plotting import generate_plots

        try:
            generate_plots(
                args.plot, inputs=args.inputs, output_dir=args.plot_dir, collective=args.collective
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return
    if args.benchmark is None:
        args.check = args.check or "gloo"
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        parser.error(
            "launch checks with torchrun, for example: "
            "uv run torchrun --standalone --nproc-per-node=4 main.py --check ring. "
            "Use --help for all commands."
        )
    if args.check == "gloo" and int(os.environ["WORLD_SIZE"]) < 2:
        parser.error("--check gloo requires 2+ ranks; use --nproc-per-node=2 or --check ring.")
    key = args.benchmark or args.check
    if key != "gloo" and not ALGORITHMS[key].supports_ranks(int(os.environ["WORLD_SIZE"])):
        parser.error(f"{ALGORITHMS[key].name} requires a power-of-two rank count")

    torch.set_num_threads(1)
    dist.init_process_group(backend="gloo", timeout=timedelta(seconds=30))

    try:
        if args.benchmark is not None:
            benchmark_collective(
                ALGORITHMS[args.benchmark],
                sizes=args.sizes,
                warmups=args.warmups,
                trials=args.trials,
                output_path=args.output,
                experiment_type=args.experiment,
            )
        elif args.check == "gloo":
            check_gloo(args.trace)
        else:
            check_collective(ALGORITHMS[args.check], trace_enabled=args.trace)
        dist.barrier()
        if args.check == "gloo":
            print_summary("Gloo communication")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
