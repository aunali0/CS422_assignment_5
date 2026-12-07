"""Binary-tree Broadcast from rank 0 using nonblocking point-to-point transfers."""

import torch
import torch.distributed as dist

from tracing import TraceRecorder, format_transfer, tensor_preview

from .validation import validate_buffers


def binary_tree_depth(rank: int) -> int:
    """Depth of a rank in the heap-ordered tree: 0 is the root, 1-2 are depth 1, ..."""
    return (rank + 1).bit_length() - 1


def binary_tree_broadcast(
    local_input: torch.Tensor, output: torch.Tensor, *, trace: TraceRecorder | None = None
) -> None:
    """Copy rank 0's input into every rank's output along a binary tree.

    Rank r receives from parent (r - 1) // 2 and forwards to children 2r + 1 and
    2r + 2. Each level of the tree is one round, so p ranks need
    floor(log2(p)) rounds. Non-root inputs only define the message size.
    """
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    validate_buffers(local_input, output, (local_input.numel(),))

    depth = binary_tree_depth(rank)
    rounds = binary_tree_depth(world_size - 1)
    if rank == 0:
        output.copy_(local_input)
        if trace is not None:
            trace.record(0, "Initial data (only the root's input is broadcast)",
                         f"root data = {tensor_preview(local_input)}")
    if world_size == 1 or local_input.numel() == 0:
        if trace is not None:
            trace.record(1, "Complete", "No transfers needed: single rank or empty input.")
        return

    if rank != 0:
        parent = (rank - 1) // 2
        dist.irecv(output, src=parent).wait()
        if trace is not None:
            trace.record(depth, f"Round {depth}/{rounds}",
                         format_transfer("receive", parent, output))

    children = [child for child in (2 * rank + 1, 2 * rank + 2) if child < world_size]
    requests = [dist.isend(output, dst=child) for child in children]
    for request in requests:
        request.wait()
    if trace is not None and children:
        trace.record(depth + 1, f"Round {depth + 1}/{rounds}",
                     "; ".join(format_transfer("send", child, output) for child in children))
