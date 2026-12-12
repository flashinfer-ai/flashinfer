# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Experimental SM89 NVFP4 x NVFP4 dense GEMM on the FP8 tensor cores (``csrc/fp4_dense_sm89.cu``).

Explicit opt-in only; ``mm_fp4`` and its operand contract are unchanged. ``prepare_mm_fp4_sm89``
turns ``mm_fp4``'s weight operands (``b`` the ``[K/2, N]`` transpose of the ``[N, K/2]`` NVFP4
weight, ``b_descale`` its 128x4-swizzled UE4M3 scales) into the kernel's tiled layout, which
replaces them: ``mm_fp4_sm89_prepared`` takes it for every M, with ``mm_fp4``'s activation
operands as ``fp4_quantize`` writes them (128x4-swizzled scales).
"""

import functools
from typing import NamedTuple, Optional

import torch

from ..jit.gemm.core import gen_fp4_dense_sm89_module
from ..utils import get_compute_capability
from .fp4_dense_sm8x import _bytes, _unswizzle

_BN, _BK = 128, 64


class Sm89Fp4Weight(NamedTuple):
    """A prepared weight: ``w`` uint8 ``[N/128, K/64, 128, 32]`` (each row's 64 codes of a K
    step), ``w_sf`` uint8 ``[N/128, K/64, 128, 4]`` (their four UE4M3 scales)."""

    w: torch.Tensor
    w_sf: torch.Tensor
    n: int
    k: int


@functools.cache
def _module():
    return gen_fp4_dense_sm89_module().build_and_load()


def _check_device(t: torch.Tensor) -> None:
    if not t.is_cuda or get_compute_capability(t.device) != (8, 9):
        raise RuntimeError("the SM89 FP4 GEMM runs on SM89 devices only")


def prepare_mm_fp4_sm89(b: torch.Tensor, b_descale: torch.Tensor) -> Sm89Fp4Weight:
    """The tiled weight of ``mm_fp4``'s ``b`` ``[K/2, N]`` (uint8 or packed FP4) and its
    128x4-swizzled ``b_descale``; NVFP4 only (16-value blocks), positive N % 128 == 0 and
    K % 64 == 0."""
    _check_device(b)
    if b.dim() != 2 or b.element_size() != 1:
        raise ValueError(f"b: [K/2, N] bytes; got {tuple(b.shape)} {b.dtype}")
    k, n = 2 * int(b.shape[0]), int(b.shape[1])
    if n <= 0 or k <= 0 or n % _BN or k % _BK:
        raise ValueError(
            f"positive N % {_BN} == 0 and K % {_BK} == 0 required; got N={n}, K={k}"
        )
    if b_descale.device != b.device or b_descale.element_size() != 1:
        raise ValueError("b_descale: UE4M3 bytes on b's device")
    w = (
        _bytes(b)
        .t()
        .contiguous()
        .view(n // _BN, _BN, k // _BK, 32)
        .permute(0, 2, 1, 3)
        .contiguous()
    )
    sf = _unswizzle(b_descale, n, k // 16).contiguous().view(torch.uint8)
    w_sf = sf.view(n // _BN, _BN, k // _BK, 4).permute(0, 2, 1, 3).contiguous()
    return Sm89Fp4Weight(w, w_sf, n, k)


def _tile(m: int) -> int:
    return 16 if m <= 16 else 32 if m <= 32 else 64 if m <= 64 else 128


def mm_fp4_sm89_prepared(
    a: torch.Tensor,
    a_descale: torch.Tensor,
    weight: Sm89Fp4Weight,
    alpha: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    tile: Optional[int] = None,
) -> torch.Tensor:
    """``out`` BF16 ``[M, N]`` = ``(a @ W^T) * alpha``: ``a`` ``[M, K/2]`` NVFP4 (uint8 or packed
    FP4), ``a_descale`` its 128x4-swizzled scales (rows padded to 128), ``alpha`` one float32.
    ``workspace``: the current stream's byte buffer for the call's scratch (``mm_fp4``'s
    workspace contract), else the allocator's. ``tile``: the token tile (16, 32, 64, 128),
    by M when None."""
    _check_device(a)
    m = int(a.shape[0])
    if a.dim() != 2 or 2 * int(a.shape[1]) != weight.k:
        raise ValueError(f"a: [M, {weight.k // 2}]; got {tuple(a.shape)}")
    if out is None:
        out = torch.empty((m, weight.n), dtype=torch.bfloat16, device=a.device)
    elif tuple(out.shape) != (m, weight.n) or out.dtype != torch.bfloat16:
        raise ValueError(
            f"out: bfloat16 {(m, weight.n)}; got {out.dtype} {tuple(out.shape)}"
        )
    if m == 0:
        return out
    _module().mm_fp4_prepared(
        _bytes(a),
        _bytes(a_descale),
        weight.w,
        weight.w_sf,
        alpha,
        out,
        _tile(m) if tile is None else tile,
        workspace,
    )
    return out
