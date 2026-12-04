"""AllGather algorithms implemented with point-to-point communication."""

import torch
import torch.distributed as dist

from tracing import TraceRecorder, format_transfer, tensor_preview

from .validation import validate_buffers


def ring_allgather(
    local_input: torch.Tensor, output: torch.Tensor, *, trace: TraceRecorder | None = None
) -> None:
    """Gather inputs into a preallocated output using the default Gloo group.

    Each rank must supply a contiguous, one-dimensional CPU input with the
    same element count and dtype. The contiguous CPU output must have shape
    (world_size, local_input.numel()) and the same dtype as the input.
    The input and output buffers must not share memory.

    On return, output[r] contains rank r's input and all requests are complete.
    Message size is local_input.numel() * local_input.element_size() bytes.
    Optional tracing records small snapshots without adding communication.
    Print the recorded trace collectively after this function returns.
    """
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    validate_buffers(local_input, output, (world_size, local_input.numel()))

    output[rank].copy_(local_input)
    left = (rank - 1) % world_size
    right = (rank + 1) % world_size
    if trace is not None:
        known_sources = {rank}
        trace.record(
            0,
            "Initial inputs (block numbers identify the original rank)",
            f"block {rank} = {tensor_preview(local_input)}",
        )
    if world_size == 1 or local_input.numel() == 0:
        if trace is not None:
            trace.record(1, "Complete", "No transfers needed: single rank or empty input.")
        return

    for round_index in range(world_size - 1):
        send_index = (rank - round_index) % world_size
        receive_index = (rank - round_index - 1) % world_size
        if trace is not None:
            sent = format_transfer("send", right, output[send_index], block=send_index)

        # Receive into the originating rank's slot, keeping the output ordered.
        receive_request = dist.irecv(output[receive_index], src=left)
        send_request = dist.isend(output[send_index], dst=right)
        receive_request.wait()
        send_request.wait()
        if trace is not None:
            known_sources.add(receive_index)
            trace.record(
                round_index + 1,
                f"Round {round_index + 1}/{world_size - 1}",
                "; ".join(
                    (
                        sent,
                        format_transfer(
                            "receive", left, output[receive_index], block=receive_index
                        ),
                        f"have {sorted(known_sources)}",
                    )
                ),
            )
