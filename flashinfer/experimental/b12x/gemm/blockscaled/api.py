"""Public surface for gemm.blockscaled (docs in the op ``__init__``)."""

from __future__ import annotations

import torch
from b12x.preparation import Plan
from b12x.preparation.types import require_prepared
from ._preparation import plan, plan_regimes, query_from_call
from ._tuning import BlockscaledQuery, BlockscaledConfig, FixedBlockscaledQuery

from ..._lib.gating import default_is_supported
from ._linear import (
    Weight,
    blockscaled_mm as mm,
    pack_weight,
)
from . import META
from ._a16 import NVFP4LinearWeight, w4a16, w8a16
from ._iq2_xs import IQ2XSLinearWeight, BlockQuantLinearWeight
from ._prq import PRQLinearWeight


def workspace_size(plan: Plan) -> int:
    return require_prepared(plan, "gemm.blockscaled_precision").required_workspace


def is_supported(device=None) -> bool:
    """True on SM120/SM121 with nvidia-cutlass-dsl >= 4.6.0 and triton."""
    return default_is_supported(device, requires=META.requires)


def _output_dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float16:
        return "float16"
    raise ValueError(f"block-scaled output must be bf16/fp16, got {dtype}")


def mm_mxfp4(
    lhs_values: torch.Tensor,
    lhs_scale_storage: torch.Tensor,
    rhs_values: torch.Tensor,
    rhs_scale_storage: torch.Tensor,
    *,
    plan: Plan | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    stream: object = None,
) -> torch.Tensor:
    """Run serialized MXFP4 operands through ``blockscaled.mm``."""
    return mm(
        (lhs_values, lhs_scale_storage),
        (rhs_values, rhs_scale_storage),
        plan=plan,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype=_output_dtype_name(out_dtype),
        sf_vec_size=32,
        stream=stream,
    )


def mm_nvfp4(
    lhs_values: torch.Tensor,
    lhs_scale_storage: torch.Tensor,
    rhs_values: torch.Tensor,
    rhs_scale_storage: torch.Tensor,
    alpha: torch.Tensor,
    *,
    plan: Plan | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    stream: object = None,
) -> torch.Tensor:
    """Run serialized NVFP4 operands through ``blockscaled.mm``."""
    return mm(
        (lhs_values, lhs_scale_storage),
        (rhs_values, rhs_scale_storage),
        plan=plan,
        alpha=alpha.reshape(1),
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype=_output_dtype_name(out_dtype),
        sf_vec_size=16,
        stream=stream,
    )


def mm_block_fp8(
    lhs_values: torch.Tensor,
    lhs_scale: torch.Tensor,
    rhs_values: torch.Tensor,
    rhs_scale: torch.Tensor,
    *,
    plan: Plan | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    stream: object = None,
) -> torch.Tensor:
    """Run compact 128x128 block-FP8 operands."""
    return mm(
        (lhs_values, lhs_scale),
        (rhs_values, rhs_scale),
        plan=plan,
        ab_dtype="float8_e4m3fn",
        sf_dtype="float32",
        c_dtype=_output_dtype_name(out_dtype),
        sf_vec_size=128,
        block_fp8=True,
        stream=stream,
    )


def mm_nvfp4_input(
    values: torch.Tensor,
    scales: torch.Tensor,
    rhs: BlockQuantLinearWeight,
    *,
    plan: Plan,
    out: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    stream: object = None,
) -> torch.Tensor:
    """BF16 ``[M, N]`` = NVFP4 activation x packed PRQ weight (A4 plan).

    ``values`` is the packed E2M1 activation ``[M, K/2]`` and ``scales`` its E4M3
    per-16 block scales in the F8_128x4 swizzled layout padded to 128 rows, made
    with activation global scale 1 (the format of ``mm``'s own A4 quantizer).
    Use it when the producer (norm or activation) already quantized the input.
    ``out`` (contiguous, 16-byte-aligned BF16 ``[M, N]``) receives the result in place and is
    returned; as for ``mm``, the plan must then be prepared with ``out``.
    """
    from ._ops import linear_nvfp4_input
    from ._a16 import _weight_parts

    from ._tuning import PRQ_RECIPES

    # IQ2_XXS and G128 PRQ2 share the storage geometry: check the codec itself.
    if not isinstance(rhs, IQ2XSLinearWeight) or rhs.codec not in PRQ_RECIPES:
        raise TypeError("mm_nvfp4_input requires a packed PRQ weight")
    from ._linear import check_plan_codec

    check_plan_codec(plan, rhs.codec)
    weight_values, weight_scales, weight_global, _ = _weight_parts(rhs)
    return linear_nvfp4_input(
        values,
        scales,
        weight_values,
        weight_scales,
        plan=plan,
        out=out,
        workspace=workspace,
        stream=stream,
        weight_global=weight_global,  # W2-s [G, G, T_G], scale_2 [1] or None
    )


__all__ = [
    "BlockscaledQuery",
    "BlockscaledConfig",
    "FixedBlockscaledQuery",
    "plan",
    "plan_regimes",
    "query_from_call",
    "Weight",
    "NVFP4LinearWeight",
    "IQ2XSLinearWeight",
    "BlockQuantLinearWeight",
    "PRQLinearWeight",
    "is_supported",
    "mm",
    "mm_block_fp8",
    "mm_mxfp4",
    "mm_nvfp4",
    "mm_nvfp4_input",
    "pack_weight",
    "w4a16",
    "w8a16",
    "workspace_size",
]
