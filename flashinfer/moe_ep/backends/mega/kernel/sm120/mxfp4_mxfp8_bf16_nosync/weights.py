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

"""Weights of the SM120 MXFP4 x MXFP8 / MXFP4 / NVFP4 nosync MegaMoE kernel.

Canonical input (same contract as the ``mxfp4_mxfp8_bf16_cake`` and
``mxfp4_mxfp8_bf16_cutedsl`` backends): a
:class:`~flashinfer.moe_ep.weights.PrequantizedMoEWeights` with

* ``w13``: packed E2M1 ``[local_E, 2 * I, H // 2]`` (gate rows then up rows,
  low nibble first), ``uint8`` / ``int8`` / ``float4_e2m1fn_x2``;
* ``w2``: packed E2M1 ``[local_E, H, I // 2]``;
* ``w13_scale``: UE8M0 exponent bytes ``[local_E, 2 * I, H // 32]``;
* ``w2_scale``: UE8M0 exponent bytes ``[local_E, H, I // 32]``.

``activation="nvfp4"`` takes :class:`Nvfp4MoEWeights` instead: the same packed E2M1 data, UE4M3
scales per 16 (``[local_E, N, K // 16]``, ``float8_e4m3fn`` or ``uint8``) and a float32 multiplier
per local expert and GEMM (``weight_scale_2`` of a ModelOpt checkpoint: the weight is
``E2M1 * block scale * multiplier``). The scales are laid out per 16-row block and K64 (16 rows x 4
bytes) instead of K128.

Kernel layout: the packed E2M1 data row-major with the ``w13`` rows interleaved
per 16-row block (gate rows ``8b..8b+7``, then up rows ``8b..8b+7``), which is
exactly what the cake and cutedsl backends keep, so a layer that switches between
this kernel and one of them shares their tensors (:func:`shared_fp4`); and the
UE8M0 scales per 16-row block and K128, 16 rows x 4 bytes (one word per row), in
the same row order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch

from ......weights import MoEWeightPack, PrequantizedMoEWeights
from ..mxfp4_mxfp8_bf16_cake.cake_weights import (
    FP4_PACKED_DTYPES,
    SCALE_DTYPES,
    gate_up_interleave_index,
)


@dataclass(frozen=True)
class NosyncMegaWeights:
    w13: torch.Tensor  # uint8 [local_E, 2I, H/2], gate/up rows interleaved by 8
    w2: torch.Tensor  # uint8 [local_E, H, I/2]
    w13_scale: torch.Tensor  # uint8 [local_E, 2I * H / 32] (NVFP4: H / 16)
    w2_scale: torch.Tensor  # uint8 [local_E, H * I / 32] (NVFP4: I / 16)
    # NVFP4: float32 [local_E], what each GEMM's accumulator multiplies by (the weights' per-expert
    # multiplier over the quantization multiplier of the activations)
    w13_alpha: Optional[torch.Tensor] = None
    w2_alpha: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class Nvfp4MoEWeights(PrequantizedMoEWeights):
    """Routed NVFP4 experts: ``w13`` / ``w2`` packed E2M1 as in
    :class:`~flashinfer.moe_ep.weights.PrequantizedMoEWeights`, ``w13_scale`` / ``w2_scale`` UE4M3
    per 16 (``[local_E, 2I, H // 16]`` / ``[local_E, H, I // 16]``), and per local expert the
    float32 multipliers ``w13_global_scale`` / ``w2_global_scale`` (``[local_E]``)."""

    w13_global_scale: torch.Tensor
    w2_global_scale: torch.Tensor

    def __new__(cls, *args: Any, **kwargs: Any):
        # MoEWeightPack.__new__ has the fixed four-tensor signature; this variant constructs
        # directly and its dataclass __init__ checks the field set.
        return object.__new__(cls)


def _scales(sf: torch.Tensor) -> torch.Tensor:
    """[E, N, K/32] UE8M0 (NVFP4: [E, N, K/16] UE4M3) -> per 16-row block and K128 (NVFP4: K64):
    16 rows x 4 bytes (one word per row)."""
    e, n, ks = sf.shape
    return sf.reshape(e, n // 16, 16, ks // 4, 4).permute(0, 1, 3, 2, 4).reshape(e, -1)


NVFP4_SCALE_DTYPES = (torch.uint8, torch.float8_e4m3fn)


def is_mxfp4_pack(weights: Any) -> bool:
    """Whether ``weights`` carries MXFP4 experts this kernel can run."""
    return (
        isinstance(weights, PrequantizedMoEWeights)
        and not isinstance(weights, Nvfp4MoEWeights)
        and weights.w13.dtype in FP4_PACKED_DTYPES
        and weights.w2.dtype in FP4_PACKED_DTYPES
        and weights.w13_scale.dtype in SCALE_DTYPES
        and weights.w2_scale.dtype in SCALE_DTYPES
    )


def is_nvfp4_pack(weights: Any) -> bool:
    """Whether ``weights`` carries NVFP4 experts this kernel can run."""
    return (
        isinstance(weights, Nvfp4MoEWeights)
        and weights.w13.dtype in FP4_PACKED_DTYPES
        and weights.w2.dtype in FP4_PACKED_DTYPES
        and weights.w13_scale.dtype in NVFP4_SCALE_DTYPES
        and weights.w2_scale.dtype in NVFP4_SCALE_DTYPES
    )


def _checked(
    weights: MoEWeightPack, hidden: int, intermediate: int, activation: str = "mxfp8"
):
    nvfp4 = activation == "nvfp4"
    if nvfp4 and not is_nvfp4_pack(weights):
        raise NotImplementedError(
            'activation="nvfp4" requires Nvfp4MoEWeights: packed E2M1 weights, both UE4M3 '
            "per-16 scale planes and the per-expert multipliers"
        )
    if not nvfp4 and not is_mxfp4_pack(weights):
        raise NotImplementedError(
            "SM120 MXFP4 x MXFP8 / MXFP4 requires pre-quantized packed E2M1 weights "
            "and both UE8M0 scale planes"
        )
    block = 16 if nvfp4 else 32
    w13, w2 = weights.w13.view(torch.uint8), weights.w2.view(torch.uint8)
    s13, s2 = weights.w13_scale.view(torch.uint8), weights.w2_scale.view(torch.uint8)
    e, h, i = w13.shape[0], hidden, intermediate
    for name, tensor, shape in (
        ("w13", w13, (e, 2 * i, h // 2)),
        ("w2", w2, (e, h, i // 2)),
        ("w13_scale", s13, (e, 2 * i, h // block)),
        ("w2_scale", s2, (e, h, i // block)),
    ):
        if tuple(tensor.shape) != shape or not tensor.is_cuda:
            raise ValueError(
                f"{name} must be a CUDA tensor of shape {shape}, got {tuple(tensor.shape)}"
            )
    return w13, w2, s13, s2


def shared_fp4(
    transformed: Any, kernel_name: str | None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The packed E2M1 ``w13`` / ``w2`` inside the transformed weights of the backend named
    ``kernel_name`` when that backend keeps them in this kernel's layout (cake, cutedsl),
    else ``None``."""
    if kernel_name == "sm120_mxfp4_mxfp8_bf16_cake":
        w13 = getattr(transformed, "w1_fp4", None)
        w2 = getattr(transformed, "w2_fp4", None)
    elif kernel_name == "sm120_mxfp4_mxfp8_bf16_cutedsl":
        try:  # ((fc1, fc1_scale), (fc2, fc2_scale))
            (w13, _), (w2, _) = transformed
        except (TypeError, ValueError):
            return None
    else:
        return None
    if not all(
        isinstance(t, torch.Tensor) and t.dtype in FP4_PACKED_DTYPES and t.ndim == 3
        for t in (w13, w2)
    ):
        return None
    return w13.view(torch.uint8), w2.view(torch.uint8)


def preprocess_mega_weights(
    weights: MoEWeightPack,
    *,
    hidden_size: int,
    intermediate_size: int,
    fp4: tuple[torch.Tensor, torch.Tensor] | None = None,
    activation: str = "mxfp8",
    input_scale: float = 1.0,
    inter_scale: float = 1.0,
) -> NosyncMegaWeights:
    """The kernel's weights: ``fp4`` (another backend's tensors in this layout, see
    :func:`shared_fp4`) or a copy of the packed data, plus the scales. ``activation="nvfp4"``:
    ``weights`` are :class:`Nvfp4MoEWeights`, whose multipliers become the kernel's per-expert
    dequantization of the two GEMMs together with ``input_scale`` / ``inter_scale``, the
    quantization multipliers of the layer's input and of the SwiGLU output."""
    w13, w2, s13, s2 = _checked(weights, hidden_size, intermediate_size, activation)
    alpha13 = alpha2 = None
    if activation == "nvfp4":
        assert isinstance(weights, Nvfp4MoEWeights)  # _checked
        for name, scale in (
            ("w13_global_scale", weights.w13_global_scale),
            ("w2_global_scale", weights.w2_global_scale),
        ):
            if scale.device != w13.device or scale.shape != (w13.shape[0],):
                raise ValueError(
                    f"{name} must have shape ({w13.shape[0]},) on {w13.device}, "
                    f"got {tuple(scale.shape)} on {scale.device}"
                )
        alpha13 = (weights.w13_global_scale.float() / input_scale).contiguous()
        alpha2 = (weights.w2_global_scale.float() / inter_scale).contiguous()
    rows = gate_up_interleave_index(intermediate_size).to(w13.device)
    if fp4 is None:
        fp4 = (w13[:, rows].contiguous(), w2.contiguous())
    return NosyncMegaWeights(
        w13=fp4[0],
        w2=fp4[1],
        w13_scale=_scales(s13[:, rows]).contiguous(),
        w2_scale=_scales(s2).contiguous(),
        w13_alpha=alpha13,
        w2_alpha=alpha2,
    )


def validate_transformed_mega_weights(
    transformed: NosyncMegaWeights,
    *,
    hidden_size: int,
    intermediate_size: int,
    local_experts: int,
    activation: str = "mxfp8",
) -> None:
    if not isinstance(transformed, NosyncMegaWeights):
        raise ValueError("transformed weights must be NosyncMegaWeights")
    h, i, e = hidden_size, intermediate_size, local_experts
    block = 16 if activation == "nvfp4" else 32
    if (transformed.w13_alpha is None) != (activation != "nvfp4"):
        raise ValueError(
            'the per-expert dequantization belongs to activation="nvfp4" weights only'
        )
    checks = [
        ("w13", transformed.w13, (e, 2 * i, h // 2), torch.uint8),
        ("w2", transformed.w2, (e, h, i // 2), torch.uint8),
        ("w13_scale", transformed.w13_scale, (e, 2 * i * h // block), torch.uint8),
        ("w2_scale", transformed.w2_scale, (e, h * i // block), torch.uint8),
    ]
    if activation == "nvfp4":
        checks += [
            ("w13_alpha", transformed.w13_alpha, (e,), torch.float32),
            ("w2_alpha", transformed.w2_alpha, (e,), torch.float32),
        ]
    for name, tensor, shape, dtype in checks:
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != dtype
            or not tensor.is_cuda
            or tensor.device != transformed.w13.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"{name} must be a contiguous CUDA {dtype} tensor of shape {shape} "
                f"on {transformed.w13.device}, got {tensor.dtype} {tuple(tensor.shape)} "
                f"on {tensor.device}"
            )


__all__ = [
    "NosyncMegaWeights",
    "Nvfp4MoEWeights",
    "is_mxfp4_pack",
    "is_nvfp4_pack",
    "preprocess_mega_weights",
    "shared_fp4",
    "validate_transformed_mega_weights",
]
