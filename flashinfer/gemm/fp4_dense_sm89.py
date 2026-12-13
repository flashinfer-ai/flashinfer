# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Experimental SM89 NVFP4 x NVFP4 dense GEMM on the FP8 tensor cores (``csrc/fp4_dense_sm89.cu``).

Explicit opt-in only; ``mm_fp4`` and its operand contract are unchanged.
``sm89_prepare_fp4_weights`` turns ``mm_fp4``'s weight operands (``b`` the ``[K/2, N]`` transpose of
the ``[N, K/2]`` NVFP4 weight, ``b_descale`` its 128x4-swizzled UE4M3 scales) into the kernel's
tiled layout, which replaces them: ``sm89_mm_fp4`` takes it for every M, with ``mm_fp4``'s
activation operands as ``fp4_quantize`` writes them (128x4-swizzled scales).
"""

import functools
from typing import NamedTuple, Optional

import torch

from ..jit.gemm.core import (
    gen_fp4_dense_sm89_quantize_a_fp8_module,
    gen_fp4_dense_sm89_module,
    gen_fp4_dense_sm89_quantize_a_module,
)
from ..quantization.nvfp4_quantization_utils import NVFP44Over6Config, env_flag_enabled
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


@functools.cache
def _sm89_quantize_a_fp8_module():
    return gen_fp4_dense_sm89_quantize_a_fp8_module().build_and_load()


@functools.cache
def _sm89_quantize_a_module(nvfp4_4over6_config: NVFP44Over6Config):
    return gen_fp4_dense_sm89_quantize_a_module(nvfp4_4over6_config).build_and_load()


def _check_device(t: torch.Tensor) -> None:
    if not t.is_cuda or get_compute_capability(t.device) != (8, 9):
        raise RuntimeError("the SM89 FP4 GEMM runs on SM89 devices only")


def sm89_prepare_fp4_weights(b: torch.Tensor, b_descale: torch.Tensor) -> Sm89Fp4Weight:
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


def sm89_mm_fp4_counters(device: torch.device) -> torch.Tensor:
    """Zeroed int32 arrival counts for ``counters=`` of ``sm89_mm_fp4`` and
    ``sm89_mm_fp4_quantize_a``, enough for any shape and tile on ``device`` (two per resident CTA
    slot). The caller owns them for one execution context: calls that run strictly one after
    another on one stream, eager or replayed from CUDA graphs captured on that stream (allocate
    before the first capture and keep them for every graph's lifetime). Never share them between
    launches that can overlap (two streams, or graphs replayed on different streams), and never
    overlap the operands or the workspace. Each call leaves them zero; after a failed call zero
    them again (``zero_()``) before reuse."""
    _check_device(torch.empty(0, device=device))
    p = torch.cuda.get_device_properties(device)
    return torch.zeros(
        2 * p.multi_processor_count * (p.max_threads_per_multi_processor // 128),
        dtype=torch.int32,
        device=device,
    )


def _check_counters(
    counters: Optional[torch.Tensor], *others: Optional[torch.Tensor]
) -> None:
    if counters is None:
        return
    if counters.dtype != torch.int32 or not counters.is_contiguous():
        raise ValueError(f"counters: contiguous int32; got {counters.dtype}")
    for t in others:
        if t is not None and _bytes_overlap(counters, t):
            raise ValueError("counters: must not overlap the operands or the workspace")


def _tile(m: int) -> int:
    return 16 if m <= 16 else 32 if m <= 32 else 64 if m <= 64 else 128


def sm89_mm_fp4(
    a: torch.Tensor,
    a_descale: torch.Tensor,
    b: Sm89Fp4Weight,
    alpha: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    tile: Optional[int] = None,
    counters: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``out`` BF16 ``[M, N]`` = ``(a @ W^T) * alpha``: ``a`` ``[M, K/2]`` NVFP4 (uint8 or packed
    FP4), ``a_descale`` its 128x4-swizzled scales (rows padded to 128), ``alpha`` one float32.
    ``workspace``: the current stream's byte buffer for the call's scratch (``mm_fp4``'s
    workspace contract), else the allocator's. ``tile``: the token tile (16, 32, 64, 128),
    by M when None. ``counters``: the execution context's arrival counts
    (``sm89_mm_fp4_counters``), which spare the per-call zeroing; zeroed in the scratch when
    None."""
    _check_device(a)
    if a.dim() != 2 or 2 * int(a.shape[1]) != b.k:
        raise ValueError(f"a: [M, {b.k // 2}]; got {tuple(a.shape)}")
    m = int(a.shape[0])
    if out is None:
        out = torch.empty((m, b.n), dtype=torch.bfloat16, device=a.device)
    elif tuple(out.shape) != (m, b.n) or out.dtype != torch.bfloat16:
        raise ValueError(
            f"out: bfloat16 {(m, b.n)}; got {out.dtype} {tuple(out.shape)}"
        )
    if m == 0:
        return out
    _check_counters(counters, a, a_descale, b.w, b.w_sf, alpha, out, workspace)
    _module().mm_fp4(
        _bytes(a),
        _bytes(a_descale),
        b.w,
        b.w_sf,
        alpha,
        out,
        _tile(m) if tile is None else tile,
        workspace,
        counters,
    )
    return out


def _bytes_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    a0, b0 = a.data_ptr(), b.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b1 = b0 + b.numel() * b.element_size()
    return a0 < b1 and b0 < a1


def sm89_mm_fp4_quantize_a(
    a: torch.Tensor,
    a_global_scale: torch.Tensor,
    b: Sm89Fp4Weight,
    alpha: torch.Tensor,
    nvfp4_4over6_config: NVFP44Over6Config,
    out: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    counters: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``sm89_mm_fp4(*fp4_quantize(a, a_global_scale, 16, False, True,
    nvfp4_4over6=nvfp4_4over6_config), b, alpha)`` with the quantization in the GEMM's prologue (the
    16-token tile): ``a`` BF16 ``[M, K]`` contiguous, ``a_global_scale`` one float32 (not
    inversed), ``nvfp4_4over6_config`` a 4over6 recipe. Only the default fast-math quantization is
    built in: with ``FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH`` (or its ``TRTLLM_`` alias), which
    fp4_quantize honors, this raises. ``out`` must not overlap ``a``: other CTAs still read
    ``a`` while one writes its output tile. ``workspace``, ``counters`` as
    ``sm89_mm_fp4``."""
    _check_device(a)
    if not isinstance(nvfp4_4over6_config, NVFP44Over6Config):
        raise TypeError(
            f"nvfp4_4over6_config: an NVFP44Over6Config; got {nvfp4_4over6_config!r}"
        )
    enabled = [
        name
        for name in (
            "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH",
            "TRTLLM_DISABLE_FP4_QUANT_FAST_MATH",
        )
        if env_flag_enabled(name)
    ]
    if enabled:
        raise ValueError(
            "sm89_mm_fp4_quantize_a only implements the default fast-math NVFP4 quantization, "
            f"but {', '.join(enabled)} is set; quantize with fp4_quantize and call "
            "sm89_mm_fp4 instead"
        )
    if a.dim() != 2 or int(a.shape[1]) != b.k or a.dtype != torch.bfloat16:
        raise ValueError(f"a: bfloat16 [M, {b.k}]; got {a.dtype} {tuple(a.shape)}")
    m = int(a.shape[0])
    if out is None:
        out = torch.empty((m, b.n), dtype=torch.bfloat16, device=a.device)
    elif tuple(out.shape) != (m, b.n) or out.dtype != torch.bfloat16:
        raise ValueError(
            f"out: bfloat16 {(m, b.n)}; got {out.dtype} {tuple(out.shape)}"
        )
    elif _bytes_overlap(out, a):
        raise ValueError("out: must not overlap a")
    if m == 0:
        return out
    _check_counters(counters, a, a_global_scale, b.w, b.w_sf, alpha, out, workspace)
    _sm89_quantize_a_module(nvfp4_4over6_config).mm_fp4_quantize_a(
        a, a_global_scale, b.w, b.w_sf, alpha, out, workspace, counters
    )
    return out


def sm89_mm_fp4_quantize_a_fp8(
    a: torch.Tensor,
    a_global_scale: torch.Tensor,
    b: Sm89Fp4Weight,
    alpha: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    counters: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Experimental W4A8: ``out`` BF16 ``[M, N]`` = ``(aq @ W^T) * alpha`` with ``aq`` ``a``
    quantized in the GEMM's prologue to FP8 E4M3 values under per-16 UE4M3 block scales and
    ``a_global_scale`` (one float32, the A8 encode scale 448 * 448 / amax); ``alpha`` the inverse
    of the activation and weight global scales. ``out``, ``workspace``, ``counters`` as
    ``sm89_mm_fp4_quantize_a``."""
    _check_device(a)
    if a.dim() != 2 or int(a.shape[1]) != b.k or a.dtype != torch.bfloat16:
        raise ValueError(f"a: bfloat16 [M, {b.k}]; got {a.dtype} {tuple(a.shape)}")
    m = int(a.shape[0])
    if out is None:
        out = torch.empty((m, b.n), dtype=torch.bfloat16, device=a.device)
    elif tuple(out.shape) != (m, b.n) or out.dtype != torch.bfloat16:
        raise ValueError(
            f"out: bfloat16 {(m, b.n)}; got {out.dtype} {tuple(out.shape)}"
        )
    elif _bytes_overlap(out, a):
        raise ValueError("out: must not overlap a")
    if m == 0:
        return out
    _check_counters(counters, a, a_global_scale, b.w, b.w_sf, alpha, out, workspace)
    _sm89_quantize_a_fp8_module().mm_fp4_quantize_a(
        a, a_global_scale, b.w, b.w_sf, alpha, out, workspace, counters
    )
    return out
