# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
"""Device arithmetic for block-scaled BF16 staging.

The scale formulas preserve the MegaMoE ``inputs_process.py`` recipes.
``_ue8m0_roundtrip`` is shared with the batch-invariant device interpretation.
"""

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import arith, llvm, vector
from cutlass.cutlass_dsl import Float32, T, dsl_user_op

_FP32_MAX = Float32(3.40282346638528859812e38)


@dsl_user_op
def _ue8m0_roundtrip(value: Float32, *, loc=None, ip=None):
    packed = llvm.inline_asm(
        T.i32(),
        [Float32(value).ir_value(loc=loc, ip=ip)],
        "{\n .reg .b16 sf;\n cvt.rp.satfinite.ue8m0x2.f32 sf, 0f00000000, $1;\n cvt.rn.bf16x2.ue8m0x2 $0, sf;\n}",
        "=r,f",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    pair = llvm.bitcast(ir.Type.parse("vector<2xbf16>"), packed, loc=loc, ip=ip)
    low = vector.extract(pair, [], [0], loc=loc, ip=ip)
    return Float32(arith.extf(T.f32(), low, loc=loc, ip=ip))


@cute.jit
def block_absmax(values: cute.Tensor) -> Float32:
    """Reduce in element order with the staging recipe's NaN behavior."""
    result = Float32(0.0)
    for i in cutlass.range_constexpr(cute.size(values)):
        result = cute.arch.fmax(result, cute.arch.fmax(values[i], -values[i]))
    return result


@cute.jit
def scale_values(values: cute.Tensor, scale: Float32) -> cute.Tensor:
    scaled = cute.make_rmem_tensor(values.shape, Float32)
    for i in cutlass.range_constexpr(cute.size(values)):
        scaled[i] = values[i] * scale
    return scaled


@cute.jit
def nvfp4_scale(block_amax: Float32, norm: Float32, scale_multiplier=None):
    """Return E4M3 scale and encode multiplier, retaining FP32 operation order."""
    if cutlass.const_expr(scale_multiplier is not None):
        scale = (block_amax * scale_multiplier).to(cutlass.Float8E4M3FN)
    else:
        scale = (block_amax * Float32(1.0 / 6.0) * norm).to(cutlass.Float8E4M3FN)
    scale_f32 = Float32(scale)
    encode = cute.arch.fmin(norm * cute.arch.rcp_approx(scale_f32), _FP32_MAX)
    encode = encode * cute.arch.fmin(scale_f32 * Float32(1.0e30), Float32(1.0))
    return scale, encode


@cute.jit
def mxfp_scale(
    block_amax: Float32,
    data_rcp_limit: Float32,
    normal_scales: cutlass.Constexpr[bool] = False,
):
    """Round the scale upward to E8M0 with the selected FP32 scale floor."""
    unrounded = block_amax * data_rcp_limit
    if cutlass.const_expr(normal_scales):
        unrounded = cute.arch.fmax(unrounded, Float32(2.0**-126))
    scale_f32 = _ue8m0_roundtrip(unrounded)
    scale = scale_f32.to(cutlass.Float8E8M0FNU)
    encode = cute.arch.fmin(cute.arch.rcp_approx(scale_f32), _FP32_MAX)
    return scale, encode
