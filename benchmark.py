"""Benchmark collective implementations; save maximum rank times as raw CSV rows."""

import math
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import torch
import torch.distributed as dist

from algorithms import Algorithm, output_shape
from checks import assert_collectively, collective_errors, make_input
from experiments import EXPERIMENT_TYPES, environment_info, experiment_path, save_results
from tracing import print_summary


def benchmark_collective(
    specification: Algorithm,
    *,
    sizes: Sequence[int],
    warmups: int = 5,
    trials: int = 20,
    output_path: Path | None = None,
    experiment_type: str = "benchmark",
) -> None:
    """Time completed algorithm calls, excluding setup, barriers, checks, and I/O.

    Sizes are input bytes per rank. Only rank zero appends CSV rows. Each row
    stores the maximum elapsed time across ranks for one trial; trial numbers
    restart at one for each configuration in each invocation.
    By default, create a dated experiment folder with a JSON metadata sidecar.
    """
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError("Benchmark sizes must be positive byte counts.")
    if warmups < 0 or trials <= 0:
        raise ValueError("Warmups must be nonnegative and trials must be positive.")
    if experiment_type not in EXPERIMENT_TYPES:
        raise ValueError(f"Experiment type must be one of {EXPERIMENT_TYPES}.")
    if experiment_type == "rank_count" and len(set(sizes)) != 1:
        raise ValueError("A rank-count experiment requires one fixed input size.")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if not specification.supports_ranks(world_size):
        raise ValueError(f"{specification.name} does not support {world_size} ranks.")
    algorithm, name, collective = specification.run, specification.name, specification.collective
    run_started_at = datetime.now(UTC)
    if output_path is None:
        paths = [str(experiment_path(name, experiment_type, run_started_at)) if rank == 0 else None]
        dist.broadcast_object_list(paths, src=0)
        output_path = Path(paths[0])
    elapsed_buffer = torch.empty(1, dtype=torch.float64)
    rows: list[dict[str, str | int | float]] = []

    for size in sizes:
        # uint8 makes the tensor's element count exactly its message size in bytes.
        local_input = make_input(rank, size, torch.uint8)
        original = local_input.clone()
        output = torch.full(output_shape(collective, world_size, size), 255, dtype=torch.uint8)

        # Verify this exact message size before warming up or measuring it.
        algorithm(local_input, output)
        assert_collectively(
            collective_errors(
                local_input,
                original,
                output,
                partial(make_input, count=size, dtype=torch.uint8),
                collective,
            )
        )
        for _ in range(warmups):
            algorithm(local_input, output)

        for trial in range(1, trials + 1):
            # Reset outside timing so old results cannot conceal missing transfers.
            output.fill_(255)
            dist.barrier()
            trial_started_ns = perf_counter_ns()
            algorithm(local_input, output)
            elapsed_seconds = (perf_counter_ns() - trial_started_ns) / 1_000_000_000

            # Reduction and CSV collection happen after the timer has stopped.
            elapsed_buffer.fill_(elapsed_seconds)
            dist.all_reduce(elapsed_buffer, op=dist.ReduceOp.MAX)
            maximum_seconds = elapsed_buffer.item()
            errors = collective_errors(
                local_input,
                original,
                output,
                partial(make_input, count=size, dtype=torch.uint8),
                collective,
            )
            if not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0:
                errors.append("Invalid local elapsed time.")
            if not math.isfinite(maximum_seconds) or maximum_seconds <= 0:
                errors.append(f"Invalid elapsed time for {size} bytes, trial {trial}.")
            assert_collectively([f"{size} bytes, trial {trial}: {error}" for error in errors])
            if rank == 0:
                rows.append(
                    {
                        "algorithm": name,
                        "ranks": world_size,
                        "input_bytes_per_rank": size,
                        "trial": trial,
                        "elapsed_seconds": maximum_seconds,
                    }
                )

    errors = []
    if rank == 0:
        try:
            run = {
                "started_at_utc": run_started_at.isoformat(),
                "finished_at_utc": datetime.now(UTC).isoformat(),
                "ranks": world_size,
                "input_bytes_per_rank": list(sizes),
                "warmups_per_size": warmups,
                "trials_per_size": trials,
                "row_count": len(rows),
                "environment": environment_info(),
                "collective": collective,
            }
            save_results(output_path, rows, name, experiment_type, run)
        except (OSError, ValueError) as exc:
            errors.append(f"Could not save experiment results: {exc}")
    assert_collectively(errors)
    print_summary(name, f"benchmark; {len(sizes)} sizes x {trials} trials; CSV={output_path}")
