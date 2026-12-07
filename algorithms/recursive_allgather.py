"""Recursive-doubling AllGather (power-of-two ranks)."""

import torch
import torch.distributed as dist

from tracing import TraceRecorder, format_transfer, tensor_preview

from .validation import validate_buffers


def recursive_allgather(
    local_input: torch.Tensor, output: torch.Tensor, *, trace: TraceRecorder | None = None
) -> None:
    """Gather equal-sized CPU inputs into a rank-ordered output buffer.

    In round k, each rank swaps its aligned group of 2^k blocks with the rank
    whose number differs in bit k, so log2(p) rounds gather all p blocks.
    """
    rank = dist.get_rank()
    size = dist.get_world_size()
    if size & (size - 1):
        raise ValueError("Recursive doubling requires a power-of-two rank count.")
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

    for step in range(rounds):
        width = 1 << step
        peer = rank ^ width
        mine = (rank >> step) << step
        theirs = (peer >> step) << step
        recv = dist.irecv(output[theirs : theirs + width], src=peer)
        send = dist.isend(output[mine : mine + width], dst=peer)
        recv.wait()
        send.wait()
        if trace is not None:
            low = min(mine, theirs)
            trace.record(step + 1, f"Round {step + 1}/{rounds} (distance {width})", "; ".join((
                format_transfer("send", peer, output[mine : mine + width],
                                block=list(range(mine, mine + width))),
                format_transfer("receive", peer, output[theirs : theirs + width],
                                block=list(range(theirs, theirs + width))),
                f"have {list(range(low, low + 2 * width))}",
            )))
