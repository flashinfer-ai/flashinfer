"""Quantization-aware comparisons for fused allreduce FP8 outputs.

Compare dequantized outputs with the unquantized reference in local E4M3 steps.
Equivalent RMSNorm multiplication orders can differ by an FP32 rounding error
and select adjacent FP8 codes at a midpoint. Quantizing both sides before
comparison exaggerates that difference into a full FP8 step.

References must include any intended rounding before FP8 quantization; scales
must be positive and broadcastable to their corresponding values.
"""

import torch


def _e4m3_step(x: torch.Tensor) -> torch.Tensor:
    """Spacing of float8_e4m3fn values at magnitude ``x`` (3 mantissa bits)."""
    exponent = torch.floor(torch.log2(x.abs().clamp(min=2.0**-6)))
    return torch.exp2(exponent - 3)


def assert_fp8_dequant_close(
    quant_out: torch.Tensor,
    scale_out: torch.Tensor,
    y_ref: torch.Tensor,
    scale_ref: torch.Tensor,
) -> None:
    """The dequantized output is within FP8 rounding of the unquantized reference.

    Rounding to e4m3 moves a value by at most half a step. The further 0.1 step
    covers the kernel's intermediate rounding to the input dtype. Comparing two
    quantized tensors instead fails on any element that sits on a rounding
    boundary, since one code is 6.25% to 12.5% of the value.
    """
    step = _e4m3_step(y_ref / scale_ref) * scale_ref
    error = (quant_out.float() * scale_out - y_ref).abs()
    worst = (error / step).max().item()
    assert worst <= 0.6, (
        f"dequantized output is {worst:.3f} FP8 steps from the reference"
    )
