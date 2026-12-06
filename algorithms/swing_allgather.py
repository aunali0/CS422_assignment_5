"""Swing AllGather (power-of-two ranks)."""

import torch
import torch.distributed as dist

from .validation import validate_buffers


def swing_peer(rank: int, step: int, size: int) -> int:
    """Distance is 1, -1, 3, -5, 11, ...; even ranks go forward, odd ranks backward."""
    distance = (1 - (-2) ** (step + 1)) // 3
    return (rank + distance) % size if rank % 2 == 0 else (rank - distance) % size


def swing_allgather(local_input: torch.Tensor, output: torch.Tensor, *, trace=None) -> None:
    rank = dist.get_rank()
    size = dist.get_world_size()
    if size & (size - 1):
        raise ValueError("Swing requires a power-of-two rank count.")
    validate_buffers(local_input, output, (size, local_input.numel()))

    output[rank].copy_(local_input)
    if size == 1 or local_input.numel() == 0:
        return

    held = [[r] for r in range(size)]  # held[r] = blocks rank r has, computed locally
    for step in range(size.bit_length() - 1):
        peer = swing_peer(rank, step, size)
        send_buffer = output.index_select(0, torch.tensor(held[rank]))
        receive_blocks = torch.tensor(held[peer])
        receive_buffer = torch.empty((len(held[peer]), local_input.numel()), dtype=output.dtype)
        recv = dist.irecv(receive_buffer, src=peer)
        send = dist.isend(send_buffer, dst=peer)
        recv.wait()
        send.wait()
        output.index_copy_(0, receive_blocks, receive_buffer)
        held = [sorted(held[q] + held[swing_peer(q, step, size)]) for q in range(size)]
