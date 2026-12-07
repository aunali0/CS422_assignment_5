"""Collect small algorithm snapshots and print them without interleaved ranks."""

from typing import Literal

import torch
import torch.distributed as dist


def tensor_preview(tensor: torch.Tensor, limit: int = 8) -> str:
    """Show actual values while keeping large messages readable."""
    values = tensor.reshape(-1)[:limit].tolist()
    suffix = f" ... ({tensor.numel()} elements total)" if tensor.numel() > limit else ""
    return f"{values}{suffix}"


def format_transfer(
    direction: Literal["send", "receive"],
    peer: int,
    payload: torch.Tensor,
    *,
    block: int | list[int] | None = None,
) -> str:
    """Format a transfer's direction, peer, optional block owner(s), and values."""
    arrow = "->" if direction == "send" else "<-"
    if block is None:
        block_label = ""
    elif isinstance(block, int):
        block_label = f" block {block}"
    else:
        block_label = f" blocks {block}"
    return f"{direction}{block_label} {arrow} rank {peer}: {tensor_preview(payload)}"


def print_summary(algorithm_name: str, details: str = "") -> None:
    """Print one summary, on rank zero when a process group is active."""
    ranks = ""
    if dist.is_initialized():
        if dist.get_rank() != 0:
            return
        ranks = f"; {dist.get_world_size()} ranks"
    suffix = f"; {details}" if details else ""
    print(f"PASS: {algorithm_name}{ranks}{suffix}.", flush=True)


class TraceRecorder:
    """Record completed algorithm steps locally; collect logs after the call."""

    def __init__(self) -> None:
        self.events: list[tuple[int, str, str]] = []

    def record(self, step: int, title: str, message: str) -> None:
        self.events.append((step, title, message))

    def print_collectively(self, algorithm_name: str) -> None:
        """Call on every rank, outside the algorithm and any timed region."""
        rank = dist.get_rank()
        gathered = [None] * dist.get_world_size() if rank == 0 else None
        # This collective transfers diagnostic logs, not algorithm payloads.
        dist.gather_object(self.events, gathered, dst=0)
        if rank != 0:
            return

        steps: dict[int, tuple[str, list[tuple[int, str]]]] = {}
        for source, events in enumerate(gathered):
            for step, title, message in events:
                if step not in steps:
                    steps[step] = (title, [])
                steps[step][1].append((source, message))

        lines = [
            f"\n=== {algorithm_name} trace ===",
            "Ranks run concurrently; recorded transfers are shown in round order.",
        ]
        for step in sorted(steps):
            title, messages = steps[step]
            lines.append(f"\n{title}")
            for source, message in messages:
                lines.append(f"  Rank {source}: {message}")
        print("\n".join(lines), flush=True)
