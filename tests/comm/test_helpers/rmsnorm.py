"""PyTorch reference for the RMSNorm epilogue of communication tests."""

import torch


def rms_norm_reference(
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float,
    weight_bias: float | None = None,
) -> torch.Tensor:
    """Normalize an already formed residual in FP32, then cast to its dtype.

    Pass the independently computed residual to check the complete fused
    operation. After separately checking a backend's returned residual, pass
    that value to isolate RMSNorm from rounding in the preceding reduction.
    """
    values = residual.float()
    inverse_rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    weight = norm_weight.float()
    if weight_bias is not None:
        weight = weight + weight_bias
    return (values * inverse_rms * weight).to(residual.dtype)
