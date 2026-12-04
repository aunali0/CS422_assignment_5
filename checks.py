"""Reusable correctness checks; diagnostics and collectives stay outside algorithms."""

from collections.abc import Callable
from functools import partial

import torch
import torch.distributed as dist

from algorithms import Algorithm, Collective, output_shape
from tracing import TraceRecorder, print_summary


def assert_collectively(errors: list[str]) -> None:
    """Report all failing ranks and stop every rank before the next test case."""
    all_errors = [None] * dist.get_world_size()
    dist.all_gather_object(all_errors, errors)
    failures = [
        f"Rank {rank}: {error}"
        for rank, rank_errors in enumerate(all_errors)
        for error in rank_errors
    ]
    if failures:
        raise AssertionError("FAIL: correctness check\n" + "\n".join(failures))


def make_input(source: int, count: int, dtype: torch.dtype, repetition: int = 0) -> torch.Tensor:
    """Create reproducible input shared by correctness checks and benchmarks."""
    # Different, reproducible data for every rank and invocation detect stale blocks.
    generator = torch.Generator().manual_seed(2026 + source * 1_000_003 + repetition * 97)
    return torch.randint(0, 251, (count,), dtype=dtype, generator=generator)


def collective_errors(
    local_input: torch.Tensor,
    original: torch.Tensor,
    output: torch.Tensor,
    expected_for: Callable[[int], torch.Tensor],
    collective: Collective = "allgather",
) -> list[str]:
    """Check input preservation, output layout, and every expected output element."""
    errors = []
    if local_input.dtype != original.dtype or not torch.equal(local_input, original):
        errors.append("The algorithm modified the local input.")
    shape = output_shape(collective, dist.get_world_size(), original.numel())
    if output.device.type != "cpu" or output.dtype != original.dtype or output.shape != shape:
        return errors + [
            f"Output must be a CPU tensor with dtype {original.dtype} and shape {shape}."
        ]
    for source in range(dist.get_world_size()) if collective == "allgather" else (0,):
        expected = expected_for(source)
        actual = output[source] if collective == "allgather" else output
        if not torch.equal(actual, expected):
            index = int((actual != expected).to(torch.int8).argmax().item())
            errors.append(
                f"source {source}, element {index}: received {actual[index].item()}, "
                f"expected {expected[index].item()}"
            )
            break
    return errors


def check_collective(specification: Algorithm, *, trace_enabled: bool = True) -> None:
    """Verify a readable example, real message sizes, buffer reuse, and bad inputs."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if not specification.supports_ranks(world_size):
        raise ValueError(f"{specification.name} does not support {world_size} ranks.")
    algorithm, name, collective = specification.run, specification.name, specification.collective

    # First show a small, predictable example in full.
    local_input = torch.arange(4, dtype=torch.int64) + rank * 100
    original = local_input.clone()
    output = torch.full(output_shape(collective, world_size, 4), -1, dtype=local_input.dtype)
    trace = TraceRecorder() if trace_enabled else None
    algorithm(local_input, output, trace=trace)
    if trace is not None:
        trace.print_collectively(name)
    assert_collectively(
        collective_errors(
            local_input,
            original,
            output,
            lambda source: torch.arange(4, dtype=torch.int64) + source * 100,
            collective,
        )
    )
    if rank == 0 and trace_enabled:
        ordering = " (rank order)" if collective == "allgather" else ""
        print(f"\nVerified result on every rank{ordering}: {output.tolist()}", flush=True)

    cases = [
        ("empty input", 0, torch.int64),
        ("one element", 1, torch.int64),
        ("odd element count", 7, torch.int64),
        ("floating-point input", 257, torch.float32),
        ("odd byte count", 1025, torch.uint8),
        ("1 KiB", 1024, torch.uint8),
        ("64 KiB", 64 * 1024, torch.uint8),
        ("1 MiB", 1024 * 1024, torch.uint8),
        ("8 MiB", 8 * 1024 * 1024, torch.uint8),
    ]
    for label, count, dtype in cases:
        poison = float("nan") if dtype.is_floating_point else 255
        output = torch.full(output_shape(collective, world_size, count), poison, dtype=dtype)
        # Leave previous results in the output between calls to catch stale data.
        for repetition in range(3):
            local_input = make_input(rank, count, dtype, repetition)
            original = local_input.clone()
            algorithm(local_input, output)
            errors = collective_errors(
                local_input,
                original,
                output,
                partial(make_input, count=count, dtype=dtype, repetition=repetition),
                collective,
            )
            assert_collectively([f"{label}, repetition {repetition + 1}: {e}" for e in errors])
    invalid_count = _check_invalid_inputs(specification)
    print_summary(
        name,
        f"{len(cases)} cases x 3 runs (empty to 8 MiB, 3 dtypes); "
        f"{invalid_count} invalid-buffer checks",
    )


def _check_invalid_inputs(specification: Algorithm) -> int:
    world_size = dist.get_world_size()
    algorithm = specification.run
    shape = output_shape(specification.collective, world_size, 4)
    wide_shape = (*shape[:-1], 8)
    good_input = torch.arange(4, dtype=torch.int64)
    good_output = torch.empty(shape, dtype=torch.int64)
    invalid_cases = [
        ("non-CPU input", torch.empty(4, device="meta"), good_output),
        ("non-CPU output", good_input, torch.empty(shape, device="meta")),
        ("multidimensional input", good_input.reshape(2, 2), good_output),
        ("noncontiguous input", torch.arange(8)[::2], good_output),
        ("noncontiguous output", good_input, torch.empty(wide_shape, dtype=torch.int64)[..., ::2]),
        ("mismatched dtype", good_input, torch.empty(shape, dtype=torch.float32)),
        ("wrong output shape", good_input, torch.empty((*shape[:-1], 5), dtype=torch.int64)),
        ("overlapping buffers", good_output.reshape(-1)[:4], good_output),
    ]
    for label, local_input, output in invalid_cases:
        errors = []
        try:
            algorithm(local_input, output)
        except ValueError:
            pass
        except Exception as exc:
            errors.append(f"{label}: expected ValueError, received {type(exc).__name__}: {exc}")
        else:
            errors.append(f"{label}: invalid input was accepted.")
        assert_collectively(errors)
    return len(invalid_cases)
