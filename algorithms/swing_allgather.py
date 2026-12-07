"""Swing AllGather (power-of-two ranks)."""

import torch
import torch.distributed as dist

from tracing import TraceRecorder, format_transfer, tensor_preview

from .validation import validate_buffers


def swing_peer(rank: int, step: int, size: int) -> int:
    """Distance is 1, -1, 3, -5, 11, ...; even ranks go forward, odd ranks backward."""
    distance = (1 - (-2) ** (step + 1)) // 3
    return (rank + distance) % size if rank % 2 == 0 else (rank - distance) % size


def swing_allgather(
    local_input: torch.Tensor, output: torch.Tensor, *, trace: TraceRecorder | None = None
) -> None:
    """Gather equal-sized CPU inputs into a rank-ordered output buffer.

    Like recursive doubling, each of the log2(p) rounds doubles the blocks a rank
    holds, but peers alternate direction with distances 1, 1, 3, 5, 11, ...
    Held blocks are not contiguous, so each block is sent as its own message
    directly from and into its rank-ordered row, avoiding pack/unpack copies.
    """
    rank = dist.get_rank()
    size = dist.get_world_size()
    if size & (size - 1):
        raise ValueError("Swing requires a power-of-two rank count.")
    validate_buffers(local_input, output, (size, local_input.numel()))

    output[rank].copy_(local_input)
    rounds = size.bit_length() - 1
    if trace is not None:
        trace.record(0, "Initial inputs (block numbers identify the original rank)",
                     f"block {rank} = {tensor_preview(local_input)}")
    if size == 1 or local_input.numel() == 0:
        if trace is not None:
            trace.record(1, "Complete", "No transfers needed: single rank or empty input.")
        return

    held = [[r] for r in range(size)]  # held[r] = blocks rank r has, computed locally
    for step in range(rounds):
        peer = swing_peer(rank, step, size)
        # Held blocks are not contiguous, so transfer each block straight into its
        # rank-ordered row; both sides post blocks in the same sorted order.
        requests = [dist.irecv(output[block], src=peer) for block in held[peer]]
        requests += [dist.isend(output[block], dst=peer) for block in held[rank]]
        for request in requests:
            request.wait()
        if trace is not None:
            trace.record(step + 1, f"Round {step + 1}/{rounds}", "; ".join((
                format_transfer("send", peer, output[held[rank]], block=held[rank]),
                format_transfer("receive", peer, output[held[peer]], block=held[peer]),
                f"have {sorted(held[rank] + held[peer])}",
            )))
        held = [sorted(held[q] + held[swing_peer(q, step, size)]) for q in range(size)]
