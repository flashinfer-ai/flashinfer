# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FP4 activation quantization of the SM120 nosync MegaMoE (``activation="mxfp4"`` / ``"nvfp4"``).

The kernel quantizes the clamped SwiGLU output to E2M1 in registers; this is the same rule for
the staged inputs, so a torch reference built on :func:`quantize_activations_mxfp4` reproduces the
kernel's operand values: each 32-wide block gets the UE8M0 power of two ``>= amax / 6``, the
values divide by it and round to the nearest E2M1 value (ties to even). NVFP4 blocks are 16 wide
with an UE4M3 scale and a per-tensor multiplier (:func:`quantize_activations_nvfp4`).
"""

from __future__ import annotations

import torch

K_BLOCK = 32
NV_BLOCK = 16
UE4M3_MAX = 448.0
E2M1_MAX = 6.0
E2M1_LATTICE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# midpoints of neighbouring lattice values; a value on one rounds to the neighbour with the even
# mantissa: up at 0.75, 1.75, 3.5, down at 0.25, 1.25, 2.5, 5.0
_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_TIES_UP = (0.75, 1.75, 3.5)


def e2m1_codes(v: torch.Tensor) -> torch.Tensor:
    """float ``[..., n]`` -> E2M1 codes (``uint8``, sign in bit 3), nearest value, ties to even,
    saturating at 6. Scalar comparisons only: no host-to-device copies, so it can run under CUDA
    graph capture."""
    a = v.abs().float()
    idx = torch.zeros_like(a, dtype=torch.int32)
    for mid in _MIDPOINTS:
        idx += a > mid
    for tie in _TIES_UP:
        idx += a == tie
    return (idx | ((v < 0).to(torch.int32) << 3)).to(torch.uint8)


def pack_e2m1(codes: torch.Tensor) -> torch.Tensor:
    """codes ``[..., n]`` -> packed ``uint8 [..., n / 2]``, element ``2i`` in the low nibble."""
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """packed ``uint8 [..., n / 2]`` -> float32 values ``[..., n]``."""
    lattice = torch.tensor(E2M1_LATTICE, device=packed.device)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    sign = torch.where(codes >= 8, -1.0, 1.0)
    return lattice[(codes & 7).long()] * sign


def quantize_activations_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16/FP32 ``[rows, H]`` -> (packed E2M1 ``uint8 [rows, H / 2]``, UE8M0 ``uint8 [rows, H / 32]``)."""
    if x.dim() != 2 or x.shape[1] % K_BLOCK:
        raise ValueError(
            f"activations must be [rows, H] with H % {K_BLOCK} == 0, got {tuple(x.shape)}"
        )
    rows, hidden = (int(v) for v in x.shape)
    grouped = x.float().reshape(rows, hidden // K_BLOCK, K_BLOCK)
    amax = grouped.abs().amax(dim=2)
    exponent = torch.where(
        amax > 0,
        torch.ceil(torch.log2(amax / E2M1_MAX)),
        torch.full_like(amax, -127.0),
    ).clamp(-127, 127)
    scaled = grouped * torch.exp2(-exponent).unsqueeze(2)
    codes = e2m1_codes(scaled).reshape(rows, hidden)
    return pack_e2m1(codes), (exponent + 127).to(torch.uint8)


def dequantize_activations_mxfp4(
    packed: torch.Tensor, exponents: torch.Tensor
) -> torch.Tensor:
    """Inverse of :func:`quantize_activations_mxfp4` (float32 output)."""
    scales = torch.exp2(exponents.float() - 127).repeat_interleave(K_BLOCK, dim=1)
    return unpack_e2m1(packed) * scales


def quantize_activations_nvfp4(
    x: torch.Tensor, tensor_scale: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16/FP32 ``[rows, H]`` -> (packed E2M1 ``uint8 [rows, H / 2]``, UE4M3 ``uint8 [rows, H / 16]``).

    ``tensor_scale`` is the per-tensor quantization multiplier (``448 * 6 / amax`` when the
    tensor's range should fill the UE4M3 block scales; 1.0 puts amax / 6 straight into them): each
    16-wide block gets the UE4M3 value nearest ``amax / 6 * tensor_scale`` and the values multiply
    by ``tensor_scale`` / that scale before rounding to E2M1; ``code * block scale / tensor_scale``
    is the value back.
    """
    if x.dim() != 2 or x.shape[1] % NV_BLOCK:
        raise ValueError(
            f"activations must be [rows, H] with H % {NV_BLOCK} == 0, got {tuple(x.shape)}"
        )
    rows, hidden = (int(v) for v in x.shape)
    grouped = x.float().reshape(rows, hidden // NV_BLOCK, NV_BLOCK)
    amax = grouped.abs().amax(dim=2)
    block = (
        (amax / E2M1_MAX * tensor_scale).clamp(max=UE4M3_MAX).to(torch.float8_e4m3fn)
    )
    block_f = block.float()
    inverse = torch.where(
        block_f > 0, tensor_scale / block_f.clamp_min(1e-30), torch.zeros_like(block_f)
    )
    codes = e2m1_codes(grouped * inverse.unsqueeze(2)).reshape(rows, hidden)
    return pack_e2m1(codes), block.view(torch.uint8)


def dequantize_activations_nvfp4(
    packed: torch.Tensor, block_scales: torch.Tensor, tensor_scale: float = 1.0
) -> torch.Tensor:
    """Inverse of :func:`quantize_activations_nvfp4` (float32 output)."""
    scales = (
        block_scales.view(torch.float8_e4m3fn)
        .float()
        .repeat_interleave(NV_BLOCK, dim=1)
    )
    return unpack_e2m1(packed) * scales / tensor_scale
