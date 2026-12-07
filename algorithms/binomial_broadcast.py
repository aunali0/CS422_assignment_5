"""Binomial-tree Broadcast from rank 0 using nonblocking point-to-point transfers."""

import torch
import torch.distributed as dist

from tracing import TraceRecorder, format_transfer, tensor_preview

from .validation import validate_buffers


def binomial_broadcast(
    local_input: torch.Tensor, output: torch.Tensor, *, trace: TraceRecorder | None = None
) -> None:
    """Copy rank 0's input into every rank's output along a binomial tree.

    In round k (distance 2^k), every rank below 2^k that already has the data
    sends it to rank + 2^k, so the number of ranks holding the data doubles each
    round and p ranks need ceil(log2(p)) rounds. Works for any rank count.
    Non-root inputs only define the message size.
    """
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    validate_buffers(local_input, output, (local_input.numel(),))

    rounds = (world_size - 1).bit_length()
    if rank == 0:
        output.copy_(local_input)
        if trace is not None:
            trace.record(0, "Initial data (only the root's input is broadcast)",
                         f"root data = {tensor_preview(local_input)}")
    if world_size == 1 or local_input.numel() == 0:
        if trace is not None:
            trace.record(1, "Complete", "No transfers needed: single rank or empty input.")
        return

    for round_index in range(rounds):
        distance = 1 << round_index
        title = f"Round {round_index + 1}/{rounds} (distance {distance})"
        if rank < distance and rank + distance < world_size:
            dist.isend(output, dst=rank + distance).wait()
            if trace is not None:
                trace.record(round_index + 1, title,
                             format_transfer("send", rank + distance, output))
        elif distance <= rank < 2 * distance:
            dist.irecv(output, src=rank - distance).wait()
            if trace is not None:
                trace.record(round_index + 1, title,
                             format_transfer("receive", rank - distance, output))
