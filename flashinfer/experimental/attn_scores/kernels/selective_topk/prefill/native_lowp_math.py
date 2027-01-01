# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Packed FP16/BF16 operations for explicit native low-precision head math.

FP32 dot products are rounded at ReLU, each multiply-add, and the balanced
four-chain reduction. FP8 FP16 helpers also apply the fixed QK/weight
rebalance. These are separate numerical contracts from FP32 head math.
With FP16 QK accumulation the dots arrive as FP16 and the filter multiplies
its Q tiles by 2**-9 first (e4m3x4_shift9), except for unit-scale Qwen inputs.
"""

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import arith, llvm
from cutlass._mlir import ir

FP16_REBALANCE_SHIFT = 9
FP16_REBALANCE_SCALE = float(1 << FP16_REBALANCE_SHIFT)
FP16_REBALANCE_INV = 2.0**-FP16_REBALANCE_SHIFT
_FP16_REBALANCE_INV_F16X2_BITS = ((15 - FP16_REBALANCE_SHIFT) << 10) * 0x10001


@dsl_user_op
def native_pack(dtype, a, b, *, loc=None, ip=None):
    r = llvm.inline_asm(
        cutlass.Uint32.mlir_type,
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        (
            "cvt.rn.f16x2.f32 $0, $2, $1;"
            if dtype == cutlass.Float16
            else "cvt.rn.bf16x2.f32 $0, $2, $1;"
        ),
        "=r,f,f",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(r)


@dsl_user_op
def native_pack_relu(dtype, a, b, *, loc=None, ip=None):
    r = llvm.inline_asm(
        cutlass.Uint32.mlir_type,
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        (
            "cvt.rn.relu.f16x2.f32 $0, $2, $1;"
            if dtype == cutlass.Float16
            else "cvt.rn.relu.bf16x2.f32 $0, $2, $1;"
        ),
        "=r,f,f",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(r)


@dsl_user_op
def native_fma(dtype, a, b, c, *, loc=None, ip=None):
    r = llvm.inline_asm(
        cutlass.Uint32.mlir_type,
        [cutlass.Uint32(v).ir_value(loc=loc, ip=ip) for v in [a, b, c]],
        (
            "fma.rn.f16x2 $0, $1, $2, $3;"
            if dtype == cutlass.Float16
            else "fma.rn.bf16x2 $0, $1, $2, $3;"
        ),
        "=r,r,r,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(r)


@dsl_user_op
def native_add(dtype, a, b, *, loc=None, ip=None):
    r = llvm.inline_asm(
        cutlass.Uint32.mlir_type,
        [cutlass.Uint32(v).ir_value(loc=loc, ip=ip) for v in [a, b]],
        (
            "add.rn.f16x2 $0, $1, $2;"
            if dtype == cutlass.Float16
            else "add.rn.bf16x2 $0, $1, $2;"
        ),
        "=r,r,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(r)


@dsl_user_op
def native_lo(dtype, a, *, loc=None, ip=None):
    r = llvm.inline_asm(
        cutlass.Float32.mlir_type,
        [cutlass.Uint32(a).ir_value(loc=loc, ip=ip)],
        (
            "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $1; cvt.f32.f16 $0, lo; }"
            if dtype == cutlass.Float16
            else "{ .reg .b32 t; shl.b32 t, $1, 16; mov.b32 $0, t; }"
        ),
        "=f,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(r)


@dsl_user_op
def native_hi(dtype, a, *, loc=None, ip=None):
    r = llvm.inline_asm(
        cutlass.Float32.mlir_type,
        [cutlass.Uint32(a).ir_value(loc=loc, ip=ip)],
        (
            "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $1; cvt.f32.f16 $0, hi; }"
            if dtype == cutlass.Float16
            else "{ .reg .b32 t; and.b32 t, $1, 0xffff0000; mov.b32 $0, t; }"
        ),
        "=f,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(r)


@dsl_user_op
def native_sum_fp32(dtype, packed, *, loc=None, ip=None):
    # The input holds the two already rounded pairs of the four-chain sum.
    # Add native halves and expand the result exactly to FP32.
    r = llvm.inline_asm(
        cutlass.Float32.mlir_type,
        [cutlass.Uint32(packed).ir_value(loc=loc, ip=ip)],
        (
            "{ .reg .b32 swapped, result; .reg .b16 lo, hi; prmt.b32 swapped,$1,$1,0x1032; add.rn.f16x2 result,$1,swapped; mov.b32 {lo, hi},result; cvt.f32.f16 $0,lo; }"
            if dtype == cutlass.Float16
            else "{ .reg .b32 swapped, result; prmt.b32 swapped,$1,$1,0x1032; add.rn.bf16x2 result,$1,swapped; shl.b32 $0,result,16; }"
        ),
        "=f,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(r)


@dsl_user_op
def native_sum_fp32_halves(packed, *, loc=None, ip=None):
    # Same value as native_sum_fp32(Float16, packed): the two FP16 halves are added in FP16 (round to nearest) and
    # the result is widened exactly to FP32. Written as a scalar half add, which needs no byte permute.
    r = llvm.inline_asm(
        cutlass.Float32.mlir_type,
        [cutlass.Uint32(packed).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 lo, hi, s; mov.b32 {lo, hi}, $1; add.rn.f16 s, lo, hi; cvt.f32.f16 $0, s; }",
        "=f,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(r)


@dsl_user_op
def native_fp8_pack(dtype, a, b, *, loc=None, ip=None):
    # FP8 E4M3FN, D=128: max |QK| is 128*448**2. The smallest
    # power-of-two divisor fitting that bound in FP16 is 512. Rebalance
    # weights inversely; this is a dtype/dimension rule, never data-dependent.
    if dtype == cutlass.Float16:
        r = llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b64 pair, scale, result; .reg .f32 lo, hi; mov.b64 pair, {$1,$2}; mov.b64 scale,0x4400000044000000; mul.rn.f32x2 result,pair,scale; mov.b64 {lo,hi},result; cvt.rn.f16x2.f32 $0,hi,lo; }",
            "=r,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
        return cutlass.Uint32(r)
    return native_pack(dtype, a, b, loc=loc, ip=ip)


@dsl_user_op
def native_fp8_pack_relu(dtype, a, b, *, loc=None, ip=None):
    if dtype == cutlass.Float16:
        r = llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b64 pair, scale, result; .reg .f32 lo, hi; mov.b64 pair, {$1,$2}; mov.b64 scale,0x3b0000003b000000; mul.rn.f32x2 result,pair,scale; mov.b64 {lo,hi},result; cvt.rn.relu.f16x2.f32 $0,hi,lo; }",
            "=r,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
        return cutlass.Uint32(r)
    return native_pack_relu(dtype, a, b, loc=loc, ip=ip)


@dsl_user_op
def native_bf16_pair_sum_fp32(a0, a1, b0, b1, *, broadcast=False, loc=None, ip=None):
    # Both variants preserve bits; broadcast changes register scheduling only.
    """Reduce two queries while preserving each four-chain BF16 add order."""
    args = [cutlass.Uint32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, b0, b1)]
    asm = """{
    .reg .b32 a,b,lo,hi,total;
    add.rn.bf16x2 a,$2,$3;
    add.rn.bf16x2 b,$4,$5;
    prmt.b32 lo,a,b,0x5410;
    prmt.b32 hi,a,b,0x7632;
    add.rn.bf16x2 total,lo,hi;
    shl.b32 $0,total,16;
    and.b32 $1,total,0xffff0000;
    }"""
    if broadcast:
        asm = """{
        .reg .b32 a,b,aa,bb,total;
        .reg .b16 lo,hi;
        add.rn.bf16x2 a,$2,$3;
        add.rn.bf16x2 b,$4,$5;
        mov.b32 {lo,hi},a;
        mov.b32 aa,{lo,lo};
        mov.b32 bb,{hi,hi};
        add.rn.bf16x2 total,aa,bb;
        shl.b32 $0,total,16;
        mov.b32 {lo,hi},b;
        mov.b32 aa,{lo,lo};
        mov.b32 bb,{hi,hi};
        add.rn.bf16x2 total,aa,bb;
        shl.b32 $1,total,16;
        }"""
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(f32,f32)>"),
        args,
        asm,
        "=f,=f,r,r,r,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(
            llvm.extractvalue(cutlass.Float32.mlir_type, result, [i], loc=loc, ip=ip)
        )
        for i in range(2)
    )


@dsl_user_op
def e4m3x4_shift9(a, *, loc=None, ip=None):
    # Four packed E4M3 values times 2**-FP16_REBALANCE_SHIFT: unpack to FP16 pairs (exact), scale (exact in FP16),
    # repack to E4M3 (round to nearest even; values below 2**-6 land on the subnormal grid). A NaN stays NaN.
    r = llvm.inline_asm(
        cutlass.Uint32.mlir_type,
        [cutlass.Uint32(a).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 lo, hi; .reg .b32 x, y, s; mov.b32 {lo, hi}, $1; "
        "cvt.rn.f16x2.e4m3x2 x, lo; cvt.rn.f16x2.e4m3x2 y, hi; "
        f"mov.b32 s, 0x{_FP16_REBALANCE_INV_F16X2_BITS:08x}; mul.rn.f16x2 x, x, s; mul.rn.f16x2 y, y, s; "
        "cvt.rn.satfinite.e4m3x2.f16x2 lo, x; cvt.rn.satfinite.e4m3x2.f16x2 hi, y; mov.b32 $0, {lo, hi}; }",
        "=r,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(r)


def _v2f16_splat(value, *, loc=None, ip=None):
    v2f16 = ir.VectorType.get([2], cutlass.Float16.mlir_type)
    return arith.constant(
        v2f16,
        ir.DenseElementsAttr.get_splat(
            v2f16, ir.FloatAttr.get(cutlass.Float16.mlir_type, value)
        ),
        loc=loc,
        ip=ip,
    )


def _fp16_drain_ir(vp, vw, vt, *, rescale, use_relu_fma=False, loc=None, ip=None):
    v2f16 = ir.VectorType.get([2], cutlass.Float16.mlir_type)
    vz = _v2f16_splat(0.0, loc=loc, ip=ip)
    if not rescale:
        return llvm.call_intrinsic(
            v2f16, "llvm.nvvm.fma.rn.relu.f16x2", [vp, vw, vz], [], [], loc=loc, ip=ip
        )
    if use_relu_fma:
        v1 = _v2f16_splat(1.0, loc=loc, ip=ip)
        pos = llvm.call_intrinsic(
            v2f16, "llvm.nvvm.fma.rn.relu.f16x2", [vp, v1, vz], [], [], loc=loc, ip=ip
        )
    else:
        pos = llvm.call_intrinsic(
            v2f16, "llvm.nvvm.fmax.nan.f16x2", [vp, vz], [], [], loc=loc, ip=ip
        )
    return llvm.call_intrinsic(
        v2f16, "llvm.fma.v2f16", [pos, vw, vt], [], [], loc=loc, ip=ip
    )


@dsl_user_op
def scale_fp16_weights(pair, *, loc=None, ip=None):
    # Compensate the 2**-FP16_REBALANCE_SHIFT query shift on both packed FP16 head lanes.
    v2f16 = ir.VectorType.get([2], cutlass.Float16.mlir_type)
    val = llvm.bitcast(
        v2f16, cutlass.Uint32(pair).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
    )
    prod = arith.mulf(
        val, _v2f16_splat(FP16_REBALANCE_SCALE, loc=loc, ip=ip), loc=loc, ip=ip
    )
    return cutlass.Uint32(
        llvm.bitcast(cutlass.Uint32.mlir_type, prod, loc=loc, ip=ip)
    )


@dsl_user_op
def half2_relu(a, *, loc=None, ip=None):
    # ReLU on two packed FP16 lanes read directly from FP16 MMA accumulators. A NaN lane stays NaN.
    r = llvm.inline_asm(
        cutlass.Uint32.mlir_type,
        [cutlass.Uint32(a).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 z; mov.b32 z, 0; max.NaN.f16x2 $0, $1, z; }",
        "=r,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(r)


def fp16_drain_vec(pair, factor, total=None, *, rescale=True, use_relu_fma=False):
    """Packed half2 ReLU + weighted FMA on cutlass.Vector<2, Float16>."""
    return cutlass.Vector(
        _fp16_drain_ir(
            pair, factor, total, rescale=rescale, use_relu_fma=use_relu_fma
        ),
        dtype=cutlass.Float16,
    )


@dsl_user_op
def fp16_drain_packed_pair(
    pair,
    weight,
    total,
    rescale: cutlass.Constexpr,
    heads: cutlass.Constexpr = 4,
    *,
    loc=None,
    ip=None,
):
    """Accumulate one packed half2 dot pair using K2's LLVM intrinsic drain."""
    if not rescale:
        assert heads == 4, "unit-scale FP16 drain assumes H4"
    v2f16 = ir.VectorType.get([2], cutlass.Float16.mlir_type)
    vp = llvm.bitcast(
        v2f16, cutlass.Uint32(pair).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
    )
    vw = llvm.bitcast(
        v2f16, cutlass.Uint32(weight).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
    )
    vt = (
        llvm.bitcast(
            v2f16, cutlass.Uint32(total).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
        )
        if rescale
        else None
    )
    out = _fp16_drain_ir(vp, vw, vt, rescale=bool(rescale), loc=loc, ip=ip)
    return cutlass.Uint32(
        llvm.bitcast(cutlass.Uint32.mlir_type, out, loc=loc, ip=ip)
    )


@cute.jit
def fp16_drain_pair(
    x, y, a, b, total, rescale: cutlass.Constexpr, heads: cutlass.Constexpr = 4
):
    # Match K2's signed scaled chains or magnitude-only unit FMA.
    if cutlass.const_expr(not rescale):
        assert heads == 4, "unit-scale FP16 drain assumes H4"
    pair = native_pack(cutlass.Float16, x, y)
    if cutlass.const_expr(rescale):
        weight = native_fp8_pack(cutlass.Float16, a, b)
    else:
        mag = abs(cutlass.Float32(a))
        weight = native_pack(cutlass.Float16, mag, mag)
    return fp16_drain_packed_pair(pair, weight, total, rescale, heads)


@dsl_user_op
def _fma_rn_f32(a, b, c, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.call_intrinsic(
            cutlass.Float32.mlir_type,
            "llvm.nvvm.fma.rn.f",
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
                cutlass.Float32(c).ir_value(loc=loc, ip=ip),
            ],
            [],
            [],
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def fp16_drain_finish(pair, scale, weight, rescale: cutlass.Constexpr):
    # Match K2's final half add, then key scale or unit-weight sign.
    value = native_sum_fp32_halves(pair)
    if cutlass.const_expr(rescale):
        return cutlass.Float32(cutlass.Float16(value * cutlass.Float32(scale)))
    # Sign-multiply by +-1.0 via RN FMA with +0.0 so negative-weight zero sums
    # canonicalize to +0.0 (matching CuTeDSL bits) in one FFMA instruction.
    sign_one = (
        (cutlass.Float32(weight).bitcast(cutlass.Int32) & cutlass.Int32(-2147483648))
        | cutlass.Int32(0x3F800000)
    ).bitcast(cutlass.Float32)
    return _fma_rn_f32(value, sign_one, cutlass.Float32(0.0))
