# SPDX-License-Identifier: Apache-2.0
"""CPU quantization of HC weights to natural-order FP8 E4M3FN bytes."""

import torch

_FP8_MAX = 448.0


@torch.no_grad()
def quantize_pack_rows(
    weight: torch.Tensor, *, pad_k_to: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return independent CPU FP8 bytes and per-row FP32 scales.

    Scale is ``amax(abs(weight))/448``, or one for a zero/underflowed scale.
    UINT8 storage contains E4M3FN bits in natural order; padding is positive
    zero. Both small and large kernels consume the same storage.
    """
    if not isinstance(weight, torch.Tensor):
        raise ValueError("weight must be a torch.Tensor")
    if weight.device.type != "cpu":
        raise ValueError(f"HC FP8 packing takes CPU tensors, not {weight.device}")
    if not weight.is_floating_point():
        raise ValueError(f"weight must be floating point, not {weight.dtype}")
    if weight.ndim == 0 or weight.shape[-1] == 0:
        raise ValueError("weight must have a nonempty last dimension")
    if type(pad_k_to) is not int or pad_k_to <= 0:
        raise ValueError("pad_k_to must be a positive integer")
    values = weight.float()
    if not torch.isfinite(values).all():
        raise ValueError("HC quantization requires weights finite in FP32")
    scale = values.abs().amax(dim=-1) / _FP8_MAX
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    quantized = (values / scale.unsqueeze(-1)).clamp(-_FP8_MAX, _FP8_MAX)
    payload = quantized.to(torch.float8_e4m3fn).view(torch.uint8)
    k = weight.shape[-1]
    padded_k = -(-k // pad_k_to) * pad_k_to
    packed = torch.zeros(
        (*weight.shape[:-1], padded_k), dtype=torch.uint8, device=weight.device
    )
    packed[..., :k] = payload
    return packed, scale.contiguous()


__all__ = ["quantize_pack_rows"]
