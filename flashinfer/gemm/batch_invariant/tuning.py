# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Public entries of the batch-invariant GEMM classes under ``batch_invariant=True``.

Every class runs a cuDNN batch-invariant plan: the bf16, fp32-weight (TF32), per-tensor fp8, block-scale fp8 (1 x 128 /
128 x 128), MXFP8, NVFP4 / MXFP4 and mixed classes. cuDNN selects the plan, also inside ``flashinfer.autotune()``: no
class here registers an autotuner op, and a tuned and an untuned process compute the same bits.
"""

from __future__ import annotations

from typing import Optional

import torch

from ...batch_invariant.support import unsupported
from .api import (
    CLASS,
    CLASS_FP8,
    CLASS_MXFP8,
    CLASS_FP4,
    CLASS_FP8BS,
    CLASS_TF32,
    GEMM_FP8BS_API_OUT_DTYPES,
    MM_MXFP8_API_OUT_DTYPES,
    MM_FP4_API_OUT_DTYPES,
    bmm_fp8_batch_invariant,
    gemm_fp8_nt_groupwise_batch_invariant,
    mm_bf16_batch_invariant,
    mm_fp4_batch_invariant,
    mm_mxfp8_batch_invariant,
    mm_tf32_batch_invariant,
)


def _require_auto(cls, backend):
    if backend != "auto":
        raise unsupported(
            cls,
            f"backend={backend!r} together with batch_invariant=True",
            'backend="auto": the batch-invariant class selects its own kernel',
        )


def mm_bf16_batch_invariant_auto(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: Optional[torch.Tensor],
    pdl: Optional[bool],
    out: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    backend: str,
) -> torch.Tensor:
    _require_auto(CLASS, backend)
    if out_dtype != torch.bfloat16:
        raise unsupported(CLASS, f"out_dtype={out_dtype}", "bf16 output")
    return mm_bf16_batch_invariant(a, b, out, bias=bias)


def bmm_fp8_batch_invariant_auto(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: Optional[torch.Tensor],
    backend: str,
) -> torch.Tensor:
    _require_auto(CLASS_FP8, backend)
    return bmm_fp8_batch_invariant(A, B, A_scale, B_scale, dtype, out)


def mm_mxfp8_batch_invariant_auto(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    out: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    use_8x4_sf_layout: bool,
    backend: str,
) -> torch.Tensor:
    _require_auto(CLASS_MXFP8, backend)
    if use_8x4_sf_layout:
        raise unsupported(
            CLASS_MXFP8,
            "the 8x4 scale-factor layout (use_8x4_sf_layout=True)",
            "the 128x4 swizzled layout (mxfp8_quantize(..., is_sf_swizzled_layout=True))",
        )
    if out_dtype not in MM_MXFP8_API_OUT_DTYPES:
        raise unsupported(CLASS_MXFP8, f"out_dtype={out_dtype}", "bf16 or fp16 output")
    return mm_mxfp8_batch_invariant(
        a, b, a_descale, b_descale, out, out_dtype=out_dtype
    )


def mm_fp4_batch_invariant_auto(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor],
    block_size: int,
    use_8x4_sf_layout: bool,
    backend: str,
    use_nvfp4: bool,
) -> torch.Tensor:
    _require_auto(CLASS_FP4, backend)
    if use_8x4_sf_layout:
        raise unsupported(
            CLASS_FP4,
            "the 8x4 scale-factor layout (use_8x4_sf_layout=True)",
            "the 128x4 swizzled layout (nvfp4_quantize(..., sfLayout=SfLayout.layout_128x4, do_shuffle=False) / mxfp4_quantize)",
        )
    if out_dtype not in MM_FP4_API_OUT_DTYPES:
        raise unsupported(CLASS_FP4, f"out_dtype={out_dtype}", "bf16 or fp16 output")
    return mm_fp4_batch_invariant(
        a,
        b,
        a_descale,
        b_descale,
        alpha,
        out_dtype,
        out,
        block_size=block_size,
        use_nvfp4=use_nvfp4,
    )


def mm_tf32_batch_invariant_auto(
    a: torch.Tensor,
    b: torch.Tensor,
    pdl: Optional[bool],
    out: Optional[torch.Tensor],
    backend: str,
) -> torch.Tensor:
    """``flashinfer.mm_tf32(a, b, ..., batch_invariant=True)``: the fp32-weight class on cuDNN's plan. ``pdl`` is a launch
    placement and is ignored (the plan launches without PDL); the output dtype is ``out``'s, fp32 when absent."""
    _require_auto(CLASS_TF32, backend)
    out_dtype = out.dtype if isinstance(out, torch.Tensor) else torch.float32
    return mm_tf32_batch_invariant(a, b, out, out_dtype=out_dtype)


def gemm_fp8_nt_groupwise_batch_invariant_auto(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    scale_major_mode: Optional[str],
    mma_sm: int,
    scale_granularity_mnk: tuple,
    out: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype],
    backend: str,
) -> torch.Tensor:
    """``flashinfer.gemm_fp8_nt_groupwise(a, b, a_scale, b_scale, scale_major_mode, ..., batch_invariant=True)``: the
    block-scale class on cuDNN's plan, with the scale tensors bound in either layout as they are. ``mma_sm`` is a
    placement of the backends and is ignored; the scale granularity must be the class's (1, 128, 128)."""
    _require_auto(CLASS_FP8BS, backend)
    if tuple(scale_granularity_mnk) != (1, 128, 128):
        raise unsupported(
            CLASS_FP8BS,
            f"scale_granularity_mnk={tuple(scale_granularity_mnk)}",
            "scale_granularity_mnk = (1, 128, 128) (the class's block sizes)",
        )
    if out is not None:
        out_dtype = out.dtype
    out_dtype = out_dtype or torch.bfloat16
    if out_dtype not in GEMM_FP8BS_API_OUT_DTYPES:
        raise unsupported(CLASS_FP8BS, f"out_dtype={out_dtype}", "bf16 or fp16 output")
    return gemm_fp8_nt_groupwise_batch_invariant(
        a, b, a_scale, b_scale, scale_major_mode, out, out_dtype=out_dtype
    )
