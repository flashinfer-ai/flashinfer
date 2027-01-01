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

"""Weight layout and preprocessing for the SM120 unified Fused-EP MegaMoE backend.

Canonical input is :class:`~flashinfer.moe_ep.weights.PrequantizedMoEWeights`
with packed MXFP4 E2M1 weights and UE8M0 K32 block scales:

* ``w13``: ``[local_E, 2 * I, H // 2]`` (gate rows followed by up rows), uint8 / float4_e2m1fn_x2
* ``w2``: ``[local_E, H, I // 2]``, uint8 / float4_e2m1fn_x2
* ``w13_scale``: ``[local_E, 2 * I, H // 32]`` UE8M0 bytes, uint8 / float8_e8m0fnu
* ``w2_scale``: ``[local_E, H, I // 32]`` UE8M0 bytes, uint8 / float8_e8m0fnu

Kernel layout interleaves ``w13`` rows in 16-row ``[8 gate, 8 up]`` groups (matching
the Cake / CuTeDSL / nosync SM120 backends so packed FP4 buffers can be shared) and
packs UE8M0 block scales into contiguous ``int32`` words in either:

* ``scale_layout=1`` (default): XOR-swizzled K-block-major layout matching the
  coalesced hot path (``__builtin_expect(a.scale_layout == 1, 1)``) of
  ``fused_ep_tma{128,160,256}.cuh`` and bit-identical to
  ``EpWeights.from_cake(...)``.
* ``scale_layout=0``: 16-row K128-blocked layout matching ``ws_lane_ptr(..., 0)``.
"""

from __future__ import annotations

from typing import Optional

import torch

from ......core.validation.common import MoEEpConfigError
from ......weights import MoEWeightPack, PrequantizedMoEWeights
from .runtime import EpWeights

SCALE_TILE_N = 128
SCALE_VECTOR_WORDS = 16

FP4_PACKED_DTYPES = tuple(
    dt
    for dt in (
        torch.uint8,
        torch.int8,
        getattr(torch, "float4_e2m1fn_x2", None),
    )
    if dt is not None
)
SCALE_DTYPES = tuple(
    dt
    for dt in (
        torch.uint8,
        getattr(torch, "float8_e8m0fnu", None),
    )
    if dt is not None
)


def gate_up_interleave_index(intermediate: int) -> torch.Tensor:
    """Row permutation mapping ``[gate(I); up(I)]`` to 16-row ``[8 gate, 8 up]`` blocks."""
    if intermediate <= 0 or intermediate % 8 != 0:
        raise ValueError(
            f"intermediate size must be a positive multiple of 8, got {intermediate}"
        )
    groups = intermediate // 8
    idx = torch.empty(2 * intermediate, dtype=torch.long)
    for g in range(groups):
        base = g * 16
        idx[base : base + 8] = torch.arange(g * 8, g * 8 + 8, dtype=torch.long)
        idx[base + 8 : base + 16] = torch.arange(
            intermediate + g * 8, intermediate + g * 8 + 8, dtype=torch.long
        )
    return idx


def interleave_gate_up_rows(tensor: torch.Tensor, *, axis: int = 1) -> torch.Tensor:
    """Out-of-place permutation of a ``2*I`` axis into 16-row ``[8 gate, 8 up]`` blocks."""
    if tensor.ndim <= axis or int(tensor.shape[axis]) % 16 != 0:
        raise ValueError(
            f"Gate/up axis {axis} must have size 2*I divisible by 16; got shape {tuple(tensor.shape)}"
        )
    perm = gate_up_interleave_index(int(tensor.shape[axis]) // 2).to(tensor.device)
    return tensor.index_select(axis, perm).contiguous()


def interleave_gate_up_inplace(
    w13_u8: torch.Tensor, *, chunk_experts: int = 1
) -> torch.Tensor:
    """Permute ``w13_u8`` ``[EL, 2*I, ...]`` into 16-row ``[8 gate, 8 up]`` blocks in-place."""
    if w13_u8.ndim < 2 or int(w13_u8.shape[1]) % 16 != 0:
        raise ValueError(
            f"Expected w13_u8 with shape [EL, 2*I, ...] and 2*I % 16 == 0; got {tuple(w13_u8.shape)}"
        )
    if not w13_u8.is_contiguous():
        raise ValueError("interleave_gate_up_inplace requires a contiguous tensor.")
    el = int(w13_u8.shape[0])
    if el == 0:
        return w13_u8
    perm = gate_up_interleave_index(int(w13_u8.shape[1]) // 2).to(w13_u8.device)
    step = min(max(1, int(chunk_experts)), el)
    tmp = torch.empty(
        (step,) + tuple(w13_u8.shape[1:]), dtype=w13_u8.dtype, device=w13_u8.device
    )
    for start in range(0, el, step):
        end = min(start + step, el)
        buf = tmp[: end - start]
        torch.index_select(w13_u8[start:end], 1, perm, out=buf)
        w13_u8[start:end].copy_(buf)
    return w13_u8


def pack_scales_layout0(sf_u8: torch.Tensor) -> torch.Tensor:
    """Pack ``[EL, N, K//32]`` UE8M0 bytes into ``scale_layout=0`` ``int32`` words.

    Matches ``ws_lane_ptr(..., scale_layout=0)``:
    ``ws_el + (nb * nst128 + st) * 16 + g + (lane & 1) * 8``.
    """
    src = sf_u8.view(torch.uint8).contiguous()
    if src.ndim != 3:
        raise ValueError(
            f"Expected 3D scale tensor [EL, N, K//32]; got shape {tuple(src.shape)}"
        )
    el, n_dim, k_blocks = (int(v) for v in src.shape)
    if n_dim % 16 != 0 or k_blocks % 4 != 0:
        raise ValueError(
            f"scale_layout=0 requires N%16==0 and (K//32)%4==0, got {tuple(src.shape)}"
        )
    k_words = k_blocks // 4
    packed = (
        src.reshape(el, n_dim // 16, 16, k_words, 4).permute(0, 1, 3, 2, 4).contiguous()
    )
    return packed.view(torch.int32).reshape(el, k_words * n_dim)


def pack_scales_cake_layout1(sf_u8: torch.Tensor) -> torch.Tensor:
    """Pack ``[EL, N, K//32]`` UE8M0 bytes into coalesced ``scale_layout=1`` ``int32`` words.

    Pure-PyTorch implementation of the XOR-swizzled K-block-major scale layout
    consumed by the fast path of ``fused_ep_tma{128,160,256}.cuh`` (bit-identical
    to ``EpWeights.from_cake(...)``).
    """
    src = sf_u8.view(torch.uint8).contiguous()
    if src.ndim != 3:
        raise ValueError(
            f"Expected 3D scale tensor [EL, N, K//32]; got shape {tuple(src.shape)}"
        )
    el, n_dim, k_blocks = (int(v) for v in src.shape)
    if n_dim % SCALE_TILE_N != 0:
        raise ValueError(
            f"scale_layout=1 requires N ({n_dim}) to be a multiple of {SCALE_TILE_N}"
        )
    if k_blocks % 4 != 0:
        raise ValueError(
            f"scale_layout=1 requires K//32 ({k_blocks}) to be a multiple of 4 (K % 128 == 0)"
        )
    k_words = k_blocks // 4
    packed = (
        src.reshape(el, n_dim, k_words, 4)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(torch.int32)
        .reshape(el * k_words, n_dim)
    )
    group = torch.arange(8, device=packed.device).reshape(8, 1)
    subtile = torch.arange(SCALE_VECTOR_WORDS, device=packed.device).reshape(
        1, SCALE_VECTOR_WORDS
    )
    swizzle_idx = (subtile ^ ((group >> 1) * 4)).reshape(1, 1, 8, SCALE_VECTOR_WORDS)
    tiles = packed.reshape(-1, n_dim // SCALE_TILE_N, SCALE_VECTOR_WORDS, 8).transpose(
        -1, -2
    )
    gathered = torch.gather(tiles, -1, swizzle_idx.expand(tiles.shape))
    return gathered.contiguous().reshape(el, k_words * n_dim)


TransformedFusedEpWeights = EpWeights


def preprocess_mega_weights(
    weights: MoEWeightPack,
    *,
    hidden_size: int,
    intermediate_size: int,
    scale_layout: int = 1,
    expert_remap: Optional[torch.Tensor] = None,
) -> EpWeights:
    """Convert canonical :class:`PrequantizedMoEWeights` into SM120 Fused-EP layout."""
    if not isinstance(weights, PrequantizedMoEWeights):
        raise MoEEpConfigError(
            "sm120_mxfp4_fused_ep requires PrequantizedMoEWeights (MXFP4 E2M1 + UE8M0 K32 scales), "
            f"got {type(weights).__name__}"
        )
    if (
        weights.w13.dtype not in FP4_PACKED_DTYPES
        or weights.w2.dtype not in FP4_PACKED_DTYPES
    ):
        raise MoEEpConfigError(
            f"sm120_mxfp4_fused_ep expects packed FP4 weights in {FP4_PACKED_DTYPES}, "
            f"got w13={weights.w13.dtype}, w2={weights.w2.dtype}"
        )
    if (
        weights.w13_scale.dtype not in SCALE_DTYPES
        or weights.w2_scale.dtype not in SCALE_DTYPES
    ):
        raise MoEEpConfigError(
            f"sm120_mxfp4_fused_ep expects UE8M0 block scales in {SCALE_DTYPES}, "
            f"got w13_scale={weights.w13_scale.dtype}, w2_scale={weights.w2_scale.dtype}"
        )

    w13_u8 = weights.w13.view(torch.uint8)
    w2_u8 = weights.w2.view(torch.uint8)
    w13_sf = weights.w13_scale.view(torch.uint8)
    w2_sf = weights.w2_scale.view(torch.uint8)

    if w13_u8.ndim != 3 or w2_u8.ndim != 3:
        raise MoEEpConfigError(
            f"Expected 3-D weight tensors, got w13={tuple(w13_u8.shape)}, w2={tuple(w2_u8.shape)}"
        )
    el = int(w13_u8.shape[0])
    expected_w13 = (el, 2 * intermediate_size, hidden_size // 2)
    expected_w2 = (el, hidden_size, intermediate_size // 2)
    expected_s13 = (el, 2 * intermediate_size, hidden_size // 32)
    expected_s2 = (el, hidden_size, intermediate_size // 32)
    if tuple(w13_u8.shape) != expected_w13:
        raise MoEEpConfigError(
            f"w13 shape {tuple(w13_u8.shape)} != expected {expected_w13}"
        )
    if tuple(w2_u8.shape) != expected_w2:
        raise MoEEpConfigError(
            f"w2 shape {tuple(w2_u8.shape)} != expected {expected_w2}"
        )
    if tuple(w13_sf.shape) != expected_s13:
        raise MoEEpConfigError(
            f"w13_scale shape {tuple(w13_sf.shape)} != expected {expected_s13}"
        )
    if tuple(w2_sf.shape) != expected_s2:
        raise MoEEpConfigError(
            f"w2_scale shape {tuple(w2_sf.shape)} != expected {expected_s2}"
        )

    w1_interleaved = interleave_gate_up_rows(w13_u8, axis=1)
    w1_sf_interleaved = interleave_gate_up_rows(w13_sf, axis=1)
    w2_contig = w2_u8.contiguous()

    pack_fn = (
        pack_scales_cake_layout1 if int(scale_layout) == 1 else pack_scales_layout0
    )
    return EpWeights(
        w1_fp4=w1_interleaved,
        w2_fp4=w2_contig,
        w1_sfb=pack_fn(w1_sf_interleaved),
        w2_sfb=pack_fn(w2_sf),
        scale_layout=int(scale_layout),
        expert_remap=expert_remap,
    )


def validate_transformed_mega_weights(
    transformed: EpWeights,
    *,
    hidden_size: int,
    intermediate_size: int,
    local_experts: int,
) -> None:
    """Validate pre-transformed :class:`EpWeights` against layer geometry."""
    if not isinstance(transformed, EpWeights):
        raise MoEEpConfigError(f"Expected EpWeights, got {type(transformed).__name__}")
    expected_w1_shape = (local_experts, 2 * intermediate_size, hidden_size // 2)
    expected_w2_shape = (local_experts, hidden_size, intermediate_size // 2)
    min_s1 = local_experts * (2 * intermediate_size) * (hidden_size // 32)
    min_s2 = local_experts * hidden_size * (intermediate_size // 32)
    devices = set()
    for name, tensor in (
        ("w1_fp4", transformed.w1_fp4),
        ("w2_fp4", transformed.w2_fp4),
        ("w1_sfb", transformed.w1_sfb),
        ("w2_sfb", transformed.w2_sfb),
    ):
        if not tensor.is_contiguous():
            raise MoEEpConfigError(f"EpWeights.{name} must be contiguous")
        devices.add(tensor.device)
    if len(devices) > 1:
        raise MoEEpConfigError(
            f"EpWeights tensors must reside on one device; got {devices}"
        )
    if (
        transformed.w1_fp4.dtype not in FP4_PACKED_DTYPES
        or transformed.w2_fp4.dtype not in FP4_PACKED_DTYPES
    ):
        raise MoEEpConfigError(
            f"EpWeights FP4 tensors must have dtype in {FP4_PACKED_DTYPES}; "
            f"got w1_fp4={transformed.w1_fp4.dtype}, w2_fp4={transformed.w2_fp4.dtype}"
        )
    if tuple(transformed.w1_fp4.shape) != expected_w1_shape:
        raise MoEEpConfigError(
            f"EpWeights.w1_fp4 shape {tuple(transformed.w1_fp4.shape)} != expected {expected_w1_shape}"
        )
    if tuple(transformed.w2_fp4.shape) != expected_w2_shape:
        raise MoEEpConfigError(
            f"EpWeights.w2_fp4 shape {tuple(transformed.w2_fp4.shape)} != expected {expected_w2_shape}"
        )
    for name, tensor, min_bytes in (
        ("w1_sfb", transformed.w1_sfb, min_s1),
        ("w2_sfb", transformed.w2_sfb, min_s2),
    ):
        if tensor.dtype not in (torch.int32, torch.uint32):
            raise MoEEpConfigError(
                f"EpWeights.{name} must be int32 or uint32, got {tensor.dtype}"
            )
        actual = int(tensor.numel()) * int(tensor.element_size())
        if actual < min_bytes:
            raise MoEEpConfigError(
                f"EpWeights.{name} has {actual} bytes, expected at least {min_bytes}"
            )
    if transformed.scale_layout not in (0, 1):
        raise MoEEpConfigError(
            f"EpWeights.scale_layout must be 0 or 1, got {transformed.scale_layout}"
        )


__all__ = [
    "EpWeights",
    "FP4_PACKED_DTYPES",
    "SCALE_DTYPES",
    "SCALE_TILE_N",
    "SCALE_VECTOR_WORDS",
    "TransformedFusedEpWeights",
    "gate_up_interleave_index",
    "interleave_gate_up_inplace",
    "interleave_gate_up_rows",
    "pack_scales_cake_layout1",
    "pack_scales_layout0",
    "preprocess_mega_weights",
    "validate_transformed_mega_weights",
]
