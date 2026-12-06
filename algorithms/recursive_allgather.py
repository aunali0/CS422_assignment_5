"""Recursive-doubling AllGather (power-of-two ranks)."""

import torch
import torch.distributed as dist

from .validation import validate_buffers


def recursive_allgather(local_input: torch.Tensor, output: torch.Tensor, *, trace=None) -> None:
    rank = dist.get_rank()
    size = dist.get_world_size()
    if size & (size - 1):
        raise ValueError("Recursive doubling requires a power-of-two rank count.")
    validate_buffers(local_input, output, (size, local_input.numel()))

    output[rank].copy_(local_input)
    if size == 1 or local_input.numel() == 0:
        return

    # Round k: swap my aligned group of 2^k blocks with the rank differing in bit k.
    for step in range(size.bit_length() - 1):
        width = 1 << step
        peer = rank ^ width
        mine = (rank >> step) << step
        theirs = (peer >> step) << step
        recv = dist.irecv(output[theirs : theirs + width], src=peer)
        send = dist.isend(output[mine : mine + width], dst=peer)
        recv.wait()
        send.wait()
