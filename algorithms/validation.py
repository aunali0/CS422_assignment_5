"""Local buffer checks shared by point-to-point collective implementations."""

import torch


def validate_buffers(
    local_input: torch.Tensor, output: torch.Tensor, shape: tuple[int, ...]
) -> None:
    """Require separate contiguous CPU buffers with matching data types."""
    if local_input.device.type != "cpu" or output.device.type != "cpu":
        raise ValueError("Input and output must be CPU tensors.")
    if local_input.ndim != 1:
        raise ValueError("The local input must be one-dimensional.")
    if not local_input.is_contiguous() or not output.is_contiguous():
        raise ValueError("Input and output must be contiguous.")
    if output.dtype != local_input.dtype:
        raise ValueError("Input and output must have the same dtype.")
    if output.shape != shape:
        raise ValueError(f"Output shape must be {shape}.")
    if local_input.numel():
        input_start = local_input.data_ptr()
        output_start = output.data_ptr()
        input_end = input_start + local_input.numel() * local_input.element_size()
        output_end = output_start + output.numel() * output.element_size()
        if max(input_start, output_start) < min(input_end, output_end):
            raise ValueError("Input and output buffers must not overlap.")
