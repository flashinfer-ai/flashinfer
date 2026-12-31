# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact Blackwell (SM100/SM103) 2-CTA tile-parallel tcgen05 router for multi-head latent MoE.

Preserves the exact tcgen05 MMA accumulation order (chunk -> term hi/mid/lo -> k16),
exact sigmoid (``ex2.approx.ftz.f32`` + ``div.full.f32``), exact tie-breaking
(lowest expert index), and exact L1-normalized ``probs * route_scale`` of
``_route_cute_sm100.py`` for finite activations and weights with non-overflowing
logits (0-bit diff: ``torch.equal`` on ``idx`` and ``probs``; NaN biases fall back
to integer-key selection).
"""

from __future__ import annotations

import functools
import logging
from time import perf_counter

import cutlass
import cutlass.cute as cute  # noqa: PLR0402 - Repository CuTe import convention.
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ._primitives import (
    _asm,
    ld_shared_u32,
    shared_address,
    tcgen05_fence_after,
    tcgen05_fence_before,
)

_LOG = logging.getLogger(__name__)
BM = 128
BK = 64
EPI_N = 32
SMEM_CAPACITY = 232448
_RESERVED = 2048
_I32_MIN = -2147483648


def _asm_f32(args, code, cons, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            args,
            code,
            cons,
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ex2_ftz(a, *, loc=None, ip=None):
    return _asm_f32(
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _div_full(a, b, *, loc=None, ip=None):
    return _asm_f32(
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "div.full.f32 $0, $1, $2;",
        "=f,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _f32_bits(a, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bits_f32(a, *, loc=None, ip=None):
    return _asm_f32(
        [cutlass.Int32(a).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=f,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v8_i32_noalloc(addr, vals, *, wide: bool = True, loc=None, ip=None):
    if wide:
        code = "st.global.L1::no_allocate.v8.b32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8};"
    else:
        code = (
            "st.global.L1::no_allocate.v4.b32 [$0], {$1,$2,$3,$4}; "
            "st.global.L1::no_allocate.v4.b32 [$0+16], {$5,$6,$7,$8};"
        )
    _asm(
        code,
        "l,r,r,r,r,r,r,r,r",
        cutlass.Int64(addr),
        *(cutlass.Int32(v) for v in vals),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v8_f32_noalloc(addr, vals, *, wide: bool = True, loc=None, ip=None):
    if wide:
        code = "st.global.L1::no_allocate.v8.b32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8};"
    else:
        code = (
            "st.global.L1::no_allocate.v4.b32 [$0], {$1,$2,$3,$4}; "
            "st.global.L1::no_allocate.v4.b32 [$0+16], {$5,$6,$7,$8};"
        )
    _asm(
        code,
        "l,f,f,f,f,f,f,f,f",
        cutlass.Int64(addr),
        *(cutlass.Float32(v) for v in vals),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bias_is_nan_i32(val, *, loc=None, ip=None):
    """Return 1 if val is NaN, else 0."""
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.neu.f32 p, $1, $1; selp.b32 $0, 1, 0, p; }",
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


def _score(acc):
    return _div_full(1.0, 1.0 + _ex2_ftz(acc * -1.4426950408889634))


@dsl_user_op
def _ldred_min_x32_sm103(tm_addr, *, loc=None, ip=None):
    """SM103 tcgen05.ld.red.32x32b.x32.min.NaN.f32 returning (32 logits, NaN-propagating min)."""
    ty = T.f32()
    regs = ",".join(f"${i}" for i in range(32))
    code = (
        f"tcgen05.ld.red.sync.aligned.32x32b.x32.min.NaN.f32 {{{regs}}}, $32, [$33]; "
        "tcgen05.wait::ld.sync.aligned;"
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 33),
        [cutlass.Int32(tm_addr).ir_value(loc=loc, ip=ip)],
        code,
        "=f," * 33 + "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    vals = tuple(
        cutlass.Float32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip))
        for i in range(32)
    )
    min_val = cutlass.Float32(llvm.extractvalue(ty, res, [32], loc=loc, ip=ip))
    return vals, min_val


@dsl_user_op
def _ld_shared_v4_f32(smem_ptr, byte_off: cutlass.Constexpr, *, loc=None, ip=None):
    """16-byte aligned mutable AS3 vector<4xf32> SMEM load (emits LDS.128, respects barrier ~{memory})."""
    base_i32 = cutlass.Int32(shared_address(smem_ptr) + int(byte_off)).ir_value(
        loc=loc, ip=ip
    )
    ptr_ty = ir.Type.parse("!llvm.ptr<3>")
    vec_ty = ir.VectorType.get([4], T.f32())
    ptr = llvm.inttoptr(ptr_ty, base_i32, loc=loc, ip=ip)
    vec = llvm.load(vec_ty, ptr, alignment=16, loc=loc, ip=ip)
    return tuple(
        cutlass.Float32(
            llvm.extractelement(
                vec, cutlass.Int32(i).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
            )
        )
        for i in range(4)
    )


@dsl_user_op
def _score_add_rcp_x4(a0, a1, a2, a3, b0, b1, b2, b3, *, loc=None, ip=None):
    """4-element pipelined f32x2 sigmoid + bias using rcp.approx.ftz (verified bitwise equal to div.full on SM103 for acc > -87.0)."""
    ty = T.f32()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 8),
        [
            cutlass.Float32(v).ir_value(loc=loc, ip=ip)
            for v in (a0, a1, a2, a3, b0, b1, b2, b3)
        ],
        "{ .reg .b64 x0, x1, y0, y1, cm, c1; "
        ".reg .f32 h0, h1, h2, h3, e0, e1, e2, e3, d0, d1, d2, d3, s0, s1, s2, s3; "
        "mov.b64 cm, 0xbfb8aa3bbfb8aa3b; "
        "mov.b64 c1, 0x3f8000003f800000; "
        "mov.b64 x0, {$8, $9}; mul.rn.f32x2 x0, x0, cm; mov.b64 {h0, h1}, x0; "
        "mov.b64 x1, {$10, $11}; mul.rn.f32x2 x1, x1, cm; mov.b64 {h2, h3}, x1; "
        "ex2.approx.ftz.f32 e0, h0; ex2.approx.ftz.f32 e1, h1; "
        "ex2.approx.ftz.f32 e2, h2; ex2.approx.ftz.f32 e3, h3; "
        "mov.b64 x0, {e0, e1}; add.rn.f32x2 x0, x0, c1; mov.b64 {d0, d1}, x0; "
        "mov.b64 x1, {e2, e3}; add.rn.f32x2 x1, x1, c1; mov.b64 {d2, d3}, x1; "
        "rcp.approx.ftz.f32 s0, d0; rcp.approx.ftz.f32 s1, d1; "
        "rcp.approx.ftz.f32 s2, d2; rcp.approx.ftz.f32 s3, d3; "
        "mov.b64 x0, {s0, s1}; mov.b64 y0, {$12, $13}; add.rn.f32x2 y0, x0, y0; "
        "mov.b64 x1, {s2, s3}; mov.b64 y1, {$14, $15}; add.rn.f32x2 y1, x1, y1; "
        "mov.b32 $0, s0; mov.b32 $1, s1; mov.b32 $2, s2; mov.b32 $3, s3; "
        "mov.b64 {$4, $5}, y0; mov.b64 {$6, $7}, y1; }",
        "=f," * 8 + "f," * 7 + "f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip))
        for i in range(8)
    )


@dsl_user_op
def _score_add_mask_rcp_x4(
    m_in,
    a0,
    a1,
    a2,
    a3,
    b0,
    b1,
    b2,
    b3,
    thr,
    bit0: cutlass.Constexpr,
    bit1: cutlass.Constexpr,
    bit2: cutlass.Constexpr,
    bit3: cutlass.Constexpr,
    *,
    loc=None,
    ip=None,
):
    """4-element pipelined f32x2 sigmoid + bias + predicated OR candidate mask (verified bitwise equal to div.full on SM103 for acc > -87.0)."""
    ty_f = T.f32()
    ty_i = T.i32()
    b0_u = int(bit0) & 0xFFFFFFFF
    b1_u = int(bit1) & 0xFFFFFFFF
    b2_u = int(bit2) & 0xFFFFFFFF
    b3_u = int(bit3) & 0xFFFFFFFF
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty_f, ty_f, ty_f, ty_f, ty_i]),
        [
            cutlass.Int32(m_in).ir_value(loc=loc, ip=ip),
            *[
                cutlass.Float32(v).ir_value(loc=loc, ip=ip)
                for v in (a0, a1, a2, a3, b0, b1, b2, b3, thr)
            ],
        ],
        "{ .reg .b64 x0, x1, y0, y1, cm, c1; "
        ".reg .f32 h0, h1, h2, h3, e0, e1, e2, e3, d0, d1, d2, d3, s0, s1, s2, s3, v0, v1, v2, v3; "
        ".reg .b32 m; .reg .pred p0, p1, p2, p3; "
        "mov.b64 cm, 0xbfb8aa3bbfb8aa3b; "
        "mov.b64 c1, 0x3f8000003f800000; "
        "mov.b64 x0, {$6, $7}; mul.rn.f32x2 x0, x0, cm; mov.b64 {h0, h1}, x0; "
        "mov.b64 x1, {$8, $9}; mul.rn.f32x2 x1, x1, cm; mov.b64 {h2, h3}, x1; "
        "ex2.approx.ftz.f32 e0, h0; ex2.approx.ftz.f32 e1, h1; "
        "ex2.approx.ftz.f32 e2, h2; ex2.approx.ftz.f32 e3, h3; "
        "mov.b64 x0, {e0, e1}; add.rn.f32x2 x0, x0, c1; mov.b64 {d0, d1}, x0; "
        "mov.b64 x1, {e2, e3}; add.rn.f32x2 x1, x1, c1; mov.b64 {d2, d3}, x1; "
        "rcp.approx.ftz.f32 s0, d0; rcp.approx.ftz.f32 s1, d1; "
        "rcp.approx.ftz.f32 s2, d2; rcp.approx.ftz.f32 s3, d3; "
        "mov.b64 x0, {s0, s1}; mov.b64 y0, {$10, $11}; add.rn.f32x2 y0, x0, y0; mov.b64 {v0, v1}, y0; "
        "mov.b64 x1, {s2, s3}; mov.b64 y1, {$12, $13}; add.rn.f32x2 y1, x1, y1; mov.b64 {v2, v3}, y1; "
        "mov.b32 m, $5; "
        "setp.gt.f32 p0, v0, $14; setp.gt.f32 p1, v1, $14; "
        "setp.gt.f32 p2, v2, $14; setp.gt.f32 p3, v3, $14; "
        f"@p0 or.b32 m, m, {b0_u}; @p1 or.b32 m, m, {b1_u}; "
        f"@p2 or.b32 m, m, {b2_u}; @p3 or.b32 m, m, {b3_u}; "
        "mov.b32 $0, s0; mov.b32 $1, s1; mov.b32 $2, s2; mov.b32 $3, s3; mov.b32 $4, m; }",
        "=f,=f,=f,=f,=r,r,f,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(ty_f, res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(ty_f, res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(ty_f, res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(ty_f, res, [3], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(ty_i, res, [4], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pop_lsb_dec_popc(mask, *, loc=None, ip=None):
    """Pop lowest set bit via dec=mask-1, jj=popc(dec & ~mask)&31, new_mask=dec & mask, valid=(mask!=0)."""
    ty = T.i32()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty, ty, ty]),
        [cutlass.Int32(mask).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 m, dec, notm, lowm, c; .reg .pred nz; "
        "mov.b32 m, $3; setp.ne.u32 nz, m, 0; "
        "sub.u32 dec, m, 1; not.b32 notm, m; and.b32 lowm, dec, notm; "
        "popc.b32 c, lowm; and.b32 $1, c, 31; "
        "and.b32 $0, dec, m; "
        "selp.u32 $2, 1, 0, nz; }",
        "=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(ty, res, [0], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(ty, res, [1], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(ty, res, [2], loc=loc, ip=ip)),
    )


@dsl_user_op
def _bar_sync_reg_128(bar_id, *, loc=None, ip=None):
    """PTX ISA 9.5 §9.7.15.1 non-aligned named WG barrier with dynamic register ID (128 threads)."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(bar_id).ir_value(loc=loc, ip=ip)],
        "barrier.sync $0, 128;",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _key(score, bias):
    bits = _f32_bits(score + bias)
    return bits ^ ((bits >> 31) & 0x7FFFFFFF)


@dsl_user_op
def _insert_f32_ptx_op(
    bk0,
    bk1,
    bk2,
    bk3,
    bk4,
    bk5,
    bk6,
    bk7,
    be0,
    be1,
    be2,
    be3,
    be4,
    be5,
    be6,
    be7,
    bs0,
    bs1,
    bs2,
    bs3,
    bs4,
    bs5,
    bs6,
    bs7,
    v,
    e,
    s,
    *,
    loc=None,
    ip=None,
):
    """Exact Float32-key top-8 insertion via predicated selp."""
    f32 = T.f32()
    i32 = T.i32()
    ret_types = [f32] * 8 + [i32] * 8 + [f32] * 8
    code = [
        "{ .reg .pred pr<8>;",
        "setp.gt.f32 pr0, $48, $0;",
        "setp.gt.f32 pr1, $48, $1;",
        "setp.gt.f32 pr2, $48, $2;",
        "setp.gt.f32 pr3, $48, $3;",
        "setp.gt.f32 pr4, $48, $4;",
        "setp.gt.f32 pr5, $48, $5;",
        "setp.gt.f32 pr6, $48, $6;",
        "setp.gt.f32 pr7, $48, $7;",
    ]
    for q in range(7, 0, -1):
        code.append(
            f"@pr{q} selp.f32 ${q}, ${q - 1}, $48, pr{q - 1};"
            f" @pr{q} selp.s32 ${8 + q}, ${8 + q - 1}, $49, pr{q - 1};"
            f" @pr{q} selp.f32 ${16 + q}, ${16 + q - 1}, $50, pr{q - 1};"
        )
    code.append("@pr0 mov.f32 $0, $48; @pr0 mov.s32 $8, $49; @pr0 mov.f32 $16, $50; }")
    constraints = (
        ",".join(["=&f"] * 8 + ["=&r"] * 8 + ["=&f"] * 8)
        + ","
        + ",".join(str(i) for i in range(24))
        + ",f,r,f"
    )
    in_vals = [
        *(
            cutlass.Float32(x).ir_value(loc=loc, ip=ip)
            for x in (bk0, bk1, bk2, bk3, bk4, bk5, bk6, bk7)
        ),
        *(
            cutlass.Int32(x).ir_value(loc=loc, ip=ip)
            for x in (be0, be1, be2, be3, be4, be5, be6, be7)
        ),
        *(
            cutlass.Float32(x).ir_value(loc=loc, ip=ip)
            for x in (bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7)
        ),
        cutlass.Float32(v).ir_value(loc=loc, ip=ip),
        cutlass.Int32(e).ir_value(loc=loc, ip=ip),
        cutlass.Float32(s).ir_value(loc=loc, ip=ip),
    ]
    res = llvm.inline_asm(
        llvm.StructType.get_literal(ret_types),
        in_vals,
        " ".join(code),
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    out_bk = tuple(
        cutlass.Float32(llvm.extractvalue(f32, res, [i], loc=loc, ip=ip))
        for i in range(8)
    )
    out_be = tuple(
        cutlass.Int32(llvm.extractvalue(i32, res, [8 + i], loc=loc, ip=ip))
        for i in range(8)
    )
    out_bs = tuple(
        cutlass.Float32(llvm.extractvalue(f32, res, [16 + i], loc=loc, ip=ip))
        for i in range(8)
    )
    return out_bk + out_be + out_bs


@dsl_user_op
def _insert_tri_f32_ptx_op(
    bk0,
    bk1,
    bk2,
    bk3,
    bk4,
    bk5,
    bk6,
    bk7,
    be0,
    be1,
    be2,
    be3,
    be4,
    be5,
    be6,
    be7,
    bs0,
    bs1,
    bs2,
    bs3,
    bs4,
    bs5,
    bs6,
    bs7,
    v,
    e,
    s,
    *,
    n_filled: int = 1,
    loc=None,
    ip=None,
):
    """Exact NaN-sanitized triangular seed into slots ``0..n_filled`` via predicated selp."""
    nf = int(n_filled)
    if nf < 1 or nf > 7:
        raise ValueError(f"Expected n_filled in 1..7, got {nf}")
    f32 = T.f32()
    i32 = T.i32()
    ret_types = [f32] * 8 + [i32] * 8 + [f32] * 8
    code = [
        f"{{ .reg .f32 vs; .reg .pred p<{nf}>;",
        "max.f32 vs, $48, 0fff800000;",
    ]
    for q in range(nf):
        code.append(f"setp.gt.f32 p{q}, vs, ${q};")
    code.append(
        f"selp.f32 ${nf}, ${nf - 1}, vs, p{nf - 1};"
        f" selp.s32 ${8 + nf}, ${8 + nf - 1}, $49, p{nf - 1};"
        f" selp.f32 ${16 + nf}, ${16 + nf - 1}, $50, p{nf - 1};"
    )
    for q in range(nf - 1, 0, -1):
        code.append(
            f"@p{q} selp.f32 ${q}, ${q - 1}, vs, p{q - 1};"
            f" @p{q} selp.s32 ${8 + q}, ${8 + q - 1}, $49, p{q - 1};"
            f" @p{q} selp.f32 ${16 + q}, ${16 + q - 1}, $50, p{q - 1};"
        )
    code.append("@p0 mov.f32 $0, vs; @p0 mov.s32 $8, $49; @p0 mov.f32 $16, $50; }")
    constraints = (
        ",".join(["=&f"] * 8 + ["=&r"] * 8 + ["=&f"] * 8)
        + ","
        + ",".join(str(i) for i in range(24))
        + ",f,r,f"
    )
    in_vals = [
        *(
            cutlass.Float32(x).ir_value(loc=loc, ip=ip)
            for x in (bk0, bk1, bk2, bk3, bk4, bk5, bk6, bk7)
        ),
        *(
            cutlass.Int32(x).ir_value(loc=loc, ip=ip)
            for x in (be0, be1, be2, be3, be4, be5, be6, be7)
        ),
        *(
            cutlass.Float32(x).ir_value(loc=loc, ip=ip)
            for x in (bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7)
        ),
        cutlass.Float32(v).ir_value(loc=loc, ip=ip),
        cutlass.Int32(e).ir_value(loc=loc, ip=ip),
        cutlass.Float32(s).ir_value(loc=loc, ip=ip),
    ]
    res = llvm.inline_asm(
        llvm.StructType.get_literal(ret_types),
        in_vals,
        " ".join(code),
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    out_bk = tuple(
        cutlass.Float32(llvm.extractvalue(f32, res, [i], loc=loc, ip=ip))
        for i in range(8)
    )
    out_be = tuple(
        cutlass.Int32(llvm.extractvalue(i32, res, [8 + i], loc=loc, ip=ip))
        for i in range(8)
    )
    out_bs = tuple(
        cutlass.Float32(llvm.extractvalue(f32, res, [16 + i], loc=loc, ip=ip))
        for i in range(8)
    )
    return out_bk + out_be + out_bs


def _insert_f32(bk, be, bs, v, e, score):
    res = _insert_f32_ptx_op(
        bk[0],
        bk[1],
        bk[2],
        bk[3],
        bk[4],
        bk[5],
        bk[6],
        bk[7],
        be[0],
        be[1],
        be[2],
        be[3],
        be[4],
        be[5],
        be[6],
        be[7],
        bs[0],
        bs[1],
        bs[2],
        bs[3],
        bs[4],
        bs[5],
        bs[6],
        bs[7],
        v,
        cutlass.Int32(e),
        score,
    )
    for q in range(8):
        bk[q] = res[q]
        be[q] = res[8 + q]
        bs[q] = res[16 + q]


def _insert_tri_f32(bk, be, bs, v, e, score, n_filled, neg_inf):
    ev = cutlass.Int32(e)
    if n_filled == 0:
        bk[0] = cute.arch.fmax(v, neg_inf)
        be[0] = ev
        bs[0] = score
        return
    res = _insert_tri_f32_ptx_op(
        bk[0],
        bk[1],
        bk[2],
        bk[3],
        bk[4],
        bk[5],
        bk[6],
        bk[7],
        be[0],
        be[1],
        be[2],
        be[3],
        be[4],
        be[5],
        be[6],
        be[7],
        bs[0],
        bs[1],
        bs[2],
        bs[3],
        bs[4],
        bs[5],
        bs[6],
        bs[7],
        v,
        ev,
        score,
        n_filled=n_filled,
    )
    for q in range(8):
        bk[q] = res[q]
        be[q] = res[8 + q]
        bs[q] = res[16 + q]


def _insert_i32(bk, be, bs, v, e, score, k_top):
    gt = [v > bk[q] for q in range(k_top)]
    ev = cutlass.Int32(e)
    for q in range(k_top - 1, 0, -1):
        bk[q] = cutlass.select_(gt[q - 1], bk[q - 1], cutlass.select_(gt[q], v, bk[q]))
        be[q] = cutlass.select_(gt[q - 1], be[q - 1], cutlass.select_(gt[q], ev, be[q]))
        bs[q] = cutlass.select_(
            gt[q - 1], bs[q - 1], cutlass.select_(gt[q], score, bs[q])
        )
    bs[0] = cutlass.select_(gt[0], score, bs[0])
    bk[0] = cutlass.select_(gt[0], v, bk[0])
    be[0] = cutlass.select_(gt[0], ev, be[0])


def _insert_tri_i32(bk, be, bs, v, e, score, n_filled):
    ev = cutlass.Int32(e)
    if n_filled == 0:
        gt0 = v > bk[0]
        bk[0] = cutlass.select_(gt0, v, bk[0])
        be[0] = cutlass.select_(gt0, ev, be[0])
        bs[0] = cutlass.select_(gt0, score, bs[0])
        return
    gt = [v > bk[q] for q in range(n_filled + 1)]
    for q in range(n_filled, 0, -1):
        bk[q] = cutlass.select_(gt[q - 1], bk[q - 1], cutlass.select_(gt[q], v, bk[q]))
        be[q] = cutlass.select_(gt[q - 1], be[q - 1], cutlass.select_(gt[q], ev, be[q]))
        bs[q] = cutlass.select_(
            gt[q - 1], bs[q - 1], cutlass.select_(gt[q], score, bs[q])
        )
    bs[0] = cutlass.select_(gt[0], score, bs[0])
    bk[0] = cutlass.select_(gt[0], v, bk[0])
    be[0] = cutlass.select_(gt[0], ev, be[0])


class FastRouter2CtaTileParSm100:
    """Tile-parallel 2-CTA (cluster=(2,1,1), 256x256x16 tcgen05) SM100/SM103 router.

    Decouples the two epilogue warpgroups onto independent double-buffered tiles:
    ``wg 0`` owns even tiles (``acc0``) and ``wg 1`` owns odd tiles (``acc1``) via
    two independent 1-stage ``PipelineUmmaAsync`` pipelines and private per-WG
    ``sBias``/``sCnt`` SMEM + named barriers, with double-buffered CTA-aggregated
    atomics and predicated ``selp`` top-8 insertion.
    """

    def __init__(
        self,
        dim: int = 512,
        experts: int = 256,
        top_k: int = 8,
        *,
        wide_st: bool = True,
        use_ldred: bool = False,
    ):
        if dim % BK != 0 or experts != 256 or top_k != 8:
            raise ValueError(
                "FastRouter2CtaTileParSm100 targets D%64==0, E=256, top_k=8"
            )
        self.D, self.E, self.K = dim, experts, top_k
        self.EP = experts
        self.chunks = dim // BK
        self.mma_tiler = (2 * BM, self.EP, BK)
        self.epi_wgs = 2
        self.wide_st = wide_st
        self.use_ldred = bool(use_ldred)
        self.n_sub = self.EP // EPI_N  # 8 sub-tiles per WG
        self.a_stages = 4
        b_bytes = (self.EP // 2) * BK * 2
        qbuf_bytes = EPI_N * 128 * self.epi_wgs * 4 + 16
        aux_bytes = (self.EP * 6 + 64) * 4
        self.b_stages = min(
            7,
            (
                SMEM_CAPACITY
                - _RESERVED
                - qbuf_bytes
                - aux_bytes
                - self.a_stages * BM * BK * 2
            )
            // b_bytes,
        )
        if self.b_stages < 4:
            raise ValueError(
                f"Insufficient SMEM for tile-par router: b_stages={self.b_stages}"
            )
        self.acc_stages = 2
        self.epi_warps = tuple(range(4 * self.epi_wgs))
        self.mma_warp = 4 * self.epi_wgs
        self.tma_warp = self.mma_warp + 1
        self.threads = 32 * (self.tma_warp + 1)
        self.tmem_cols = 512

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mW: cute.Tensor,
        mBias: cute.Tensor,
        mIdx: cute.Tensor,
        mProb: cute.Tensor,
        mCnt: cute.Tensor,
        mRank: cute.Tensor,
        tokens: cutlass.Int32,
        heads: cutlass.Int32,
        route_scale: cutlass.Float32,
        norm_eps: cutlass.Float32,
        num_clusters: cutlass.Int32,
        stream,
    ):
        D, E = self.D, self.E
        op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (2 * BM, self.EP, 16),
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_smem_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.BFloat16, self.a_stages
        )
        b_smem_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.BFloat16, self.b_stages
        )
        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((2, 1, 1)), (tiled_mma.thr_id,)
        )
        mX3 = cute.make_tensor(
            mX.iterator,
            cute.make_layout(
                (tokens, D, heads), stride=(cute.assume(heads * D, divby=BK), 1, D)
            ),
        )
        mW3 = cute.make_tensor(
            mW.iterator, cute.make_layout((E, D, 3 * heads), stride=(D, 1, E * D))
        )
        slab_a = cute.make_composed_layout(
            a_smem_layout.inner, 0, cute.make_layout((BM, BK), stride=(BK, 1))
        )
        slab_b = cute.make_composed_layout(
            b_smem_layout.inner,
            0,
            cute.make_layout((self.EP // 2, BK), stride=(BK, 1)),
        )
        a_tma_atom, a_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO),
            mX3,
            slab_a,
            (BM, BK),
        )
        b_tma_atom, b_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO),
            mW3,
            slab_b,
            (self.EP // 2, BK),
        )
        self.kernel(
            tiled_mma,
            a_tma_atom,
            a_tma_tensor,
            b_tma_atom,
            b_tma_tensor,
            mBias,
            mIdx,
            mProb,
            mCnt,
            mRank,
            tokens,
            heads,
            route_scale,
            norm_eps,
            cta_layout_vmnk,
            a_smem_layout,
            b_smem_layout,
        ).launch(
            grid=(2 * num_clusters, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _select_top8_f32(
        self,
        tiled_t2r,
        tTR_tAcc,
        tTR_rAcc,
        acc_full,
        sBias_wg,
        sQ,
        tidx,
        bk_f,
        be,
        bs,
        neg_inf,
    ):
        """Direct Float32-key top-8 selection (0-bit identical to _key for finite non-overflowing logits and non-NaN biases)."""
        K = self.K
        for k in cutlass.range_constexpr(K):
            bk_f[k] = neg_inf
            be[k] = cutlass.Int32(1 << 30)
            bs[k] = cutlass.Float32(0.0)
        cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, 0)], tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        for j in cutlass.range_constexpr(0, 16, 2):
            s0 = _score(tTR_rAcc[j])
            v0 = s0 + sBias_wg[j]
            s1 = _score(tTR_rAcc[j + 1])
            v1 = s1 + sBias_wg[j + 1]
            if cutlass.const_expr(j < K):
                _insert_tri_f32(bk_f, be, bs, v0, j, s0, j, neg_inf)
                _insert_tri_f32(bk_f, be, bs, v1, j + 1, s1, j + 1, neg_inf)
            else:
                _insert_f32(bk_f, be, bs, v0, j, s0)
                _insert_f32(bk_f, be, bs, v1, j + 1, s1)
        sQ[0, tidx] = cutlass.Int32(0)
        thr0_f = bk_f[K - 1]
        m2_0 = cutlass.Int32(0)
        m3_0 = cutlass.Int32(0)
        for j in cutlass.range_constexpr(16, EPI_N, 2):
            s0 = _score(tTR_rAcc[j])
            v0 = s0 + sBias_wg[j]
            s1 = _score(tTR_rAcc[j + 1])
            v1 = s1 + sBias_wg[j + 1]
            sQ[j, tidx] = _f32_bits(s0)
            sQ[j + 1, tidx] = _f32_bits(s1)
            b0_m = cutlass.select_(v0 > thr0_f, cutlass.Int32(1 << j), cutlass.Int32(0))
            b1_m = cutlass.select_(
                v1 > thr0_f,
                cutlass.Int32((1 << (j + 1)) if j + 1 < 31 else _I32_MIN),
                cutlass.Int32(0),
            )
            if cutlass.const_expr(j < 24):
                m2_0 = m2_0 | b0_m | b1_m
            else:
                m3_0 = m3_0 | b0_m | b1_m
        mask0 = m2_0 | m3_0
        if cute.arch.vote_any_sync(mask0 != 0):
            low_cur = mask0 & (cutlass.Int32(0) - mask0)
            mask0 = mask0 ^ low_cur
            jj_cur = cute.arch.popc(low_cur - 1) & (EPI_N - 1)
            sc_cur = _bits_f32(sQ[jj_cur, tidx])
            bi_cur = sBias_wg[jj_cur]
            while cute.arch.vote_any_sync(mask0 != 0):
                low_nxt = mask0 & (cutlass.Int32(0) - mask0)
                mask0 = mask0 ^ low_nxt
                jj_nxt = cute.arch.popc(low_nxt - 1) & (EPI_N - 1)
                sc_nxt = _bits_f32(sQ[jj_nxt, tidx])
                bi_nxt = sBias_wg[jj_nxt]
                vq_f = cutlass.select_(low_cur != 0, sc_cur + bi_cur, neg_inf)
                _insert_f32(bk_f, be, bs, vq_f, jj_cur, sc_cur)
                low_cur = low_nxt
                jj_cur = jj_nxt
                sc_cur = sc_nxt
                bi_cur = bi_nxt
            vq_f = cutlass.select_(low_cur != 0, sc_cur + bi_cur, neg_inf)
            _insert_f32(bk_f, be, bs, vq_f, jj_cur, sc_cur)

        for s in cutlass.range(1, self.n_sub, unroll=1):
            cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, s)], tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()
            if s == self.n_sub - 1:
                tcgen05_fence_before()
                with cute.arch.elect_one():
                    acc_full.release()
            col0 = s * EPI_N
            thr_f = bk_f[K - 1]
            m0 = cutlass.Int32(0)
            m1 = cutlass.Int32(0)
            m2 = cutlass.Int32(0)
            m3 = cutlass.Int32(0)
            for j in cutlass.range_constexpr(0, EPI_N, 2):
                s0 = _score(tTR_rAcc[j])
                v0 = s0 + sBias_wg[col0 + j]
                s1 = _score(tTR_rAcc[j + 1])
                v1 = s1 + sBias_wg[col0 + j + 1]
                sQ[j, tidx] = _f32_bits(s0)
                sQ[j + 1, tidx] = _f32_bits(s1)
                b0_m = cutlass.select_(
                    v0 > thr_f, cutlass.Int32(1 << j), cutlass.Int32(0)
                )
                b1_m = cutlass.select_(
                    v1 > thr_f,
                    cutlass.Int32((1 << (j + 1)) if j + 1 < 31 else _I32_MIN),
                    cutlass.Int32(0),
                )
                if cutlass.const_expr(j < 8):
                    m0 = m0 | b0_m | b1_m
                elif cutlass.const_expr(j < 16):
                    m1 = m1 | b0_m | b1_m
                elif cutlass.const_expr(j < 24):
                    m2 = m2 | b0_m | b1_m
                else:
                    m3 = m3 | b0_m | b1_m
            mask = (m0 | m1) | (m2 | m3)
            if cute.arch.vote_any_sync(mask != 0):
                low_cur = mask & (cutlass.Int32(0) - mask)
                mask = mask ^ low_cur
                jj_cur = cute.arch.popc(low_cur - 1) & (EPI_N - 1)
                sc_cur = _bits_f32(sQ[jj_cur, tidx])
                bi_cur = sBias_wg[col0 + jj_cur]
                while cute.arch.vote_any_sync(mask != 0):
                    low_nxt = mask & (cutlass.Int32(0) - mask)
                    mask = mask ^ low_nxt
                    jj_nxt = cute.arch.popc(low_nxt - 1) & (EPI_N - 1)
                    sc_nxt = _bits_f32(sQ[jj_nxt, tidx])
                    bi_nxt = sBias_wg[col0 + jj_nxt]
                    vq_f = cutlass.select_(low_cur != 0, sc_cur + bi_cur, neg_inf)
                    _insert_f32(bk_f, be, bs, vq_f, col0 + jj_cur, sc_cur)
                    low_cur = low_nxt
                    jj_cur = jj_nxt
                    sc_cur = sc_nxt
                    bi_cur = bi_nxt
                vq_f = cutlass.select_(low_cur != 0, sc_cur + bi_cur, neg_inf)
                _insert_f32(bk_f, be, bs, vq_f, col0 + jj_cur, sc_cur)

    @cute.jit
    def _proc_sub_f32_ldred(
        self,
        vals,
        min_s,
        col0,
        sBias_wg_ptr,
        sQ,
        tidx,
        lane,
        bk_f,
        be,
        bs,
        neg_inf,
    ):
        """Process one 32-column subtile using LDS.128 bias broadcasts and shuffle_sync while drain."""
        K = self.K
        rcp_thresh = cutlass.Float32(-87.0)
        rb_s = sBias_wg_ptr[col0 + lane]
        thr_f = bk_f[K - 1]
        m0 = cutlass.Int32(0)
        m1 = cutlass.Int32(0)
        m2 = cutlass.Int32(0)
        m3 = cutlass.Int32(0)
        if cute.arch.vote_all_sync(min_s > rcp_thresh):
            for j in cutlass.range_constexpr(0, EPI_N, 4):
                b0, b1, b2, b3 = _ld_shared_v4_f32(sBias_wg_ptr + col0, j * 4)
                b0c = 1 << j
                b1c = 1 << (j + 1)
                b2c = 1 << (j + 2)
                b3c = (1 << (j + 3)) if j + 3 < 31 else _I32_MIN
                if cutlass.const_expr(j < 8):
                    s0, s1, s2, s3, m0 = _score_add_mask_rcp_x4(
                        m0,
                        vals[j],
                        vals[j + 1],
                        vals[j + 2],
                        vals[j + 3],
                        b0,
                        b1,
                        b2,
                        b3,
                        thr_f,
                        b0c,
                        b1c,
                        b2c,
                        b3c,
                    )
                elif cutlass.const_expr(j < 16):
                    s0, s1, s2, s3, m1 = _score_add_mask_rcp_x4(
                        m1,
                        vals[j],
                        vals[j + 1],
                        vals[j + 2],
                        vals[j + 3],
                        b0,
                        b1,
                        b2,
                        b3,
                        thr_f,
                        b0c,
                        b1c,
                        b2c,
                        b3c,
                    )
                elif cutlass.const_expr(j < 24):
                    s0, s1, s2, s3, m2 = _score_add_mask_rcp_x4(
                        m2,
                        vals[j],
                        vals[j + 1],
                        vals[j + 2],
                        vals[j + 3],
                        b0,
                        b1,
                        b2,
                        b3,
                        thr_f,
                        b0c,
                        b1c,
                        b2c,
                        b3c,
                    )
                else:
                    s0, s1, s2, s3, m3 = _score_add_mask_rcp_x4(
                        m3,
                        vals[j],
                        vals[j + 1],
                        vals[j + 2],
                        vals[j + 3],
                        b0,
                        b1,
                        b2,
                        b3,
                        thr_f,
                        b0c,
                        b1c,
                        b2c,
                        b3c,
                    )
                sQ[j, tidx] = _f32_bits(s0)
                sQ[j + 1, tidx] = _f32_bits(s1)
                sQ[j + 2, tidx] = _f32_bits(s2)
                sQ[j + 3, tidx] = _f32_bits(s3)
        else:
            for j in cutlass.range_constexpr(0, EPI_N, 2):
                s0 = _score(vals[j])
                v0 = s0 + sBias_wg_ptr[col0 + j]
                s1 = _score(vals[j + 1])
                v1 = s1 + sBias_wg_ptr[col0 + j + 1]
                sQ[j, tidx] = _f32_bits(s0)
                sQ[j + 1, tidx] = _f32_bits(s1)
                b0_m = cutlass.select_(
                    v0 > thr_f, cutlass.Int32(1 << j), cutlass.Int32(0)
                )
                b1_m = cutlass.select_(
                    v1 > thr_f,
                    cutlass.Int32((1 << (j + 1)) if j + 1 < 31 else _I32_MIN),
                    cutlass.Int32(0),
                )
                if cutlass.const_expr(j < 8):
                    m0 = m0 | b0_m | b1_m
                elif cutlass.const_expr(j < 16):
                    m1 = m1 | b0_m | b1_m
                elif cutlass.const_expr(j < 24):
                    m2 = m2 | b0_m | b1_m
                else:
                    m3 = m3 | b0_m | b1_m
        mask = (m0 | m1) | (m2 | m3)
        if cute.arch.vote_any_sync(mask != 0):
            mask, jj_cur, had_cur = _pop_lsb_dec_popc(mask)
            sc_cur = _bits_f32(sQ[jj_cur, tidx])
            bi_cur = cute.arch.shuffle_sync(rb_s, offset=jj_cur)
            while cute.arch.vote_any_sync(mask != 0):
                mask, jj_nxt, had_nxt = _pop_lsb_dec_popc(mask)
                sc_nxt = _bits_f32(sQ[jj_nxt, tidx])
                bi_nxt = cute.arch.shuffle_sync(rb_s, offset=jj_nxt)
                vq_f = cutlass.select_(had_cur != 0, sc_cur + bi_cur, neg_inf)
                _insert_f32(bk_f, be, bs, vq_f, col0 + jj_cur, sc_cur)
                had_cur = had_nxt
                jj_cur = jj_nxt
                sc_cur = sc_nxt
                bi_cur = bi_nxt
            vq_f = cutlass.select_(had_cur != 0, sc_cur + bi_cur, neg_inf)
            _insert_f32(bk_f, be, bs, vq_f, col0 + jj_cur, sc_cur)

    @cute.jit
    def _select_top8_f32_ldred(
        self,
        tmem_wg_row_base,
        acc_empty_addr,
        sBias_wg_ptr,
        sQ,
        tidx,
        bk_f,
        be,
        bs,
        neg_inf,
    ):
        """SM103 tcgen05.ld.red.min.NaN div.full-bypass top-8 selection (bitwise exact for finite non-overflowing logits and non-NaN biases)."""
        K = self.K
        lane = tidx & 31
        rcp_thresh = cutlass.Float32(-87.0)
        for k in cutlass.range_constexpr(K):
            bk_f[k] = neg_inf
            be[k] = cutlass.Int32(1 << 30)
            bs[k] = cutlass.Float32(0.0)

        # s == 0 (columns 0..31): single warp-uniform guard covering seed 0..15 and filter 16..31.
        vals0, min0 = _ldred_min_x32_sm103(tmem_wg_row_base)
        sQ[0, tidx] = cutlass.Int32(0)
        rb0 = sBias_wg_ptr[lane]
        m2_0 = cutlass.Int32(0)
        m3_0 = cutlass.Int32(0)
        if cute.arch.vote_all_sync(min0 > rcp_thresh):
            for j in cutlass.range_constexpr(0, 16, 4):
                b0, b1, b2, b3 = _ld_shared_v4_f32(sBias_wg_ptr, j * 4)
                s0, s1, s2, s3, v0, v1, v2, v3 = _score_add_rcp_x4(
                    vals0[j],
                    vals0[j + 1],
                    vals0[j + 2],
                    vals0[j + 3],
                    b0,
                    b1,
                    b2,
                    b3,
                )
                if cutlass.const_expr(j < K):
                    _insert_tri_f32(bk_f, be, bs, v0, j, s0, j, neg_inf)
                    _insert_tri_f32(bk_f, be, bs, v1, j + 1, s1, j + 1, neg_inf)
                    _insert_tri_f32(bk_f, be, bs, v2, j + 2, s2, j + 2, neg_inf)
                    _insert_tri_f32(bk_f, be, bs, v3, j + 3, s3, j + 3, neg_inf)
                else:
                    _insert_f32(bk_f, be, bs, v0, j, s0)
                    _insert_f32(bk_f, be, bs, v1, j + 1, s1)
                    _insert_f32(bk_f, be, bs, v2, j + 2, s2)
                    _insert_f32(bk_f, be, bs, v3, j + 3, s3)
            thr0_f = bk_f[K - 1]
            for j in cutlass.range_constexpr(16, EPI_N, 4):
                b0, b1, b2, b3 = _ld_shared_v4_f32(sBias_wg_ptr, j * 4)
                b0c = 1 << j
                b1c = 1 << (j + 1)
                b2c = 1 << (j + 2)
                b3c = (1 << (j + 3)) if j + 3 < 31 else _I32_MIN
                if cutlass.const_expr(j < 24):
                    s0, s1, s2, s3, m2_0 = _score_add_mask_rcp_x4(
                        m2_0,
                        vals0[j],
                        vals0[j + 1],
                        vals0[j + 2],
                        vals0[j + 3],
                        b0,
                        b1,
                        b2,
                        b3,
                        thr0_f,
                        b0c,
                        b1c,
                        b2c,
                        b3c,
                    )
                else:
                    s0, s1, s2, s3, m3_0 = _score_add_mask_rcp_x4(
                        m3_0,
                        vals0[j],
                        vals0[j + 1],
                        vals0[j + 2],
                        vals0[j + 3],
                        b0,
                        b1,
                        b2,
                        b3,
                        thr0_f,
                        b0c,
                        b1c,
                        b2c,
                        b3c,
                    )
                sQ[j, tidx] = _f32_bits(s0)
                sQ[j + 1, tidx] = _f32_bits(s1)
                sQ[j + 2, tidx] = _f32_bits(s2)
                sQ[j + 3, tidx] = _f32_bits(s3)
        else:
            for j in cutlass.range_constexpr(0, 16, 2):
                s0 = _score(vals0[j])
                v0 = s0 + sBias_wg_ptr[j]
                s1 = _score(vals0[j + 1])
                v1 = s1 + sBias_wg_ptr[j + 1]
                if cutlass.const_expr(j < K):
                    _insert_tri_f32(bk_f, be, bs, v0, j, s0, j, neg_inf)
                    _insert_tri_f32(bk_f, be, bs, v1, j + 1, s1, j + 1, neg_inf)
                else:
                    _insert_f32(bk_f, be, bs, v0, j, s0)
                    _insert_f32(bk_f, be, bs, v1, j + 1, s1)
            thr0_f = bk_f[K - 1]
            for j in cutlass.range_constexpr(16, EPI_N, 2):
                s0 = _score(vals0[j])
                v0 = s0 + sBias_wg_ptr[j]
                s1 = _score(vals0[j + 1])
                v1 = s1 + sBias_wg_ptr[j + 1]
                sQ[j, tidx] = _f32_bits(s0)
                sQ[j + 1, tidx] = _f32_bits(s1)
                b0_m = cutlass.select_(
                    v0 > thr0_f, cutlass.Int32(1 << j), cutlass.Int32(0)
                )
                b1_m = cutlass.select_(
                    v1 > thr0_f,
                    cutlass.Int32((1 << (j + 1)) if j + 1 < 31 else _I32_MIN),
                    cutlass.Int32(0),
                )
                if cutlass.const_expr(j < 24):
                    m2_0 = m2_0 | b0_m | b1_m
                else:
                    m3_0 = m3_0 | b0_m | b1_m

        mask0 = m2_0 | m3_0
        if cute.arch.vote_any_sync(mask0 != 0):
            mask0, jj_cur, had_cur = _pop_lsb_dec_popc(mask0)
            sc_cur = _bits_f32(sQ[jj_cur, tidx])
            bi_cur = cute.arch.shuffle_sync(rb0, offset=jj_cur)
            while cute.arch.vote_any_sync(mask0 != 0):
                mask0, jj_nxt, had_nxt = _pop_lsb_dec_popc(mask0)
                sc_nxt = _bits_f32(sQ[jj_nxt, tidx])
                bi_nxt = cute.arch.shuffle_sync(rb0, offset=jj_nxt)
                vq_f = cutlass.select_(had_cur != 0, sc_cur + bi_cur, neg_inf)
                _insert_f32(bk_f, be, bs, vq_f, jj_cur, sc_cur)
                had_cur = had_nxt
                jj_cur = jj_nxt
                sc_cur = sc_nxt
                bi_cur = bi_nxt
            vq_f = cutlass.select_(had_cur != 0, sc_cur + bi_cur, neg_inf)
            _insert_f32(bk_f, be, bs, vq_f, jj_cur, sc_cur)

        # s = 1..7 (columns 32..255): preload final 3 subtiles (s=5,6,7) and release acc_empty early
        # so mma_warp starts the next tile while the epilogue finishes the last 3 subtiles.
        if cutlass.const_expr(self.n_sub >= 4):
            for s in cutlass.range(1, self.n_sub - 3, unroll=1):
                col0 = s * EPI_N
                vals, min_s = _ldred_min_x32_sm103(tmem_wg_row_base + col0)
                self._proc_sub_f32_ldred(
                    vals,
                    min_s,
                    col0,
                    sBias_wg_ptr,
                    sQ,
                    tidx,
                    lane,
                    bk_f,
                    be,
                    bs,
                    neg_inf,
                )
            col5 = (self.n_sub - 3) * EPI_N
            col6 = (self.n_sub - 2) * EPI_N
            col7 = (self.n_sub - 1) * EPI_N
            vals5, min5 = _ldred_min_x32_sm103(tmem_wg_row_base + col5)
            vals6, min6 = _ldred_min_x32_sm103(tmem_wg_row_base + col6)
            vals7, min7 = _ldred_min_x32_sm103(tmem_wg_row_base + col7)
            tcgen05_fence_before()
            with cute.arch.elect_one():
                _asm(
                    "{ .reg .u32 peer; mapa.shared::cluster.u32 peer, $0, 0; "
                    "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [peer]; }",
                    "r",
                    acc_empty_addr,
                )
            self._proc_sub_f32_ldred(
                vals5, min5, col5, sBias_wg_ptr, sQ, tidx, lane, bk_f, be, bs, neg_inf
            )
            self._proc_sub_f32_ldred(
                vals6, min6, col6, sBias_wg_ptr, sQ, tidx, lane, bk_f, be, bs, neg_inf
            )
            self._proc_sub_f32_ldred(
                vals7, min7, col7, sBias_wg_ptr, sQ, tidx, lane, bk_f, be, bs, neg_inf
            )
        else:
            for s in cutlass.range(1, self.n_sub, unroll=1):
                col0 = s * EPI_N
                vals, min_s = _ldred_min_x32_sm103(tmem_wg_row_base + col0)
                if s == self.n_sub - 1:
                    tcgen05_fence_before()
                    with cute.arch.elect_one():
                        _asm(
                            "{ .reg .u32 peer; mapa.shared::cluster.u32 peer, $0, 0; "
                            "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [peer]; }",
                            "r",
                            acc_empty_addr,
                        )
                self._proc_sub_f32_ldred(
                    vals,
                    min_s,
                    col0,
                    sBias_wg_ptr,
                    sQ,
                    tidx,
                    lane,
                    bk_f,
                    be,
                    bs,
                    neg_inf,
                )

    @cute.jit
    def _select_top8_i32_ldred(
        self,
        tmem_wg_row_base,
        acc_empty_addr,
        sBias_wg_ptr,
        sQ,
        tidx,
        bk,
        be,
        bs,
    ):
        """SM103 integer-key fallback for heads containing NaN biases."""
        K = self.K
        for k in cutlass.range_constexpr(K):
            bk[k] = cutlass.Int32(_I32_MIN)
            be[k] = cutlass.Int32(1 << 30)
            bs[k] = cutlass.Float32(0.0)
        vals0, _ = _ldred_min_x32_sm103(tmem_wg_row_base)
        for j in cutlass.range_constexpr(16):
            score0 = _score(vals0[j])
            vkey0 = _key(score0, sBias_wg_ptr[j])
            if cutlass.const_expr(j < K):
                _insert_tri_i32(bk, be, bs, vkey0, j, score0, j)
            else:
                _insert_i32(bk, be, bs, vkey0, j, score0, K)
        sQ[0, tidx] = cutlass.Int32(0)
        thr0 = bk[K - 1]
        mask0 = cutlass.Int32(0)
        for j in cutlass.range_constexpr(16, EPI_N):
            score0 = _score(vals0[j])
            vkey0 = _key(score0, sBias_wg_ptr[j])
            sQ[j, tidx] = _f32_bits(score0)
            mask0 = mask0 | cutlass.select_(
                vkey0 > thr0,
                cutlass.Int32(1 << j if j < 31 else _I32_MIN),
                cutlass.Int32(0),
            )
        if cute.arch.vote_any_sync(mask0 != 0):
            mask0, jj_cur, had_cur = _pop_lsb_dec_popc(mask0)
            sc_cur = _bits_f32(sQ[jj_cur, tidx])
            bi_cur = sBias_wg_ptr[jj_cur]
            while cute.arch.vote_any_sync(mask0 != 0):
                mask0, jj_nxt, had_nxt = _pop_lsb_dec_popc(mask0)
                sc_nxt = _bits_f32(sQ[jj_nxt, tidx])
                bi_nxt = sBias_wg_ptr[jj_nxt]
                vq = cutlass.select_(
                    had_cur != 0,
                    _key(sc_cur, bi_cur),
                    cutlass.Int32(_I32_MIN),
                )
                _insert_i32(bk, be, bs, vq, jj_cur, sc_cur, K)
                had_cur = had_nxt
                jj_cur = jj_nxt
                sc_cur = sc_nxt
                bi_cur = bi_nxt
            vq = cutlass.select_(
                had_cur != 0,
                _key(sc_cur, bi_cur),
                cutlass.Int32(_I32_MIN),
            )
            _insert_i32(bk, be, bs, vq, jj_cur, sc_cur, K)

        for s in cutlass.range(1, self.n_sub, unroll=1):
            col0 = s * EPI_N
            vals, _ = _ldred_min_x32_sm103(tmem_wg_row_base + col0)
            if s == self.n_sub - 1:
                tcgen05_fence_before()
                with cute.arch.elect_one():
                    _asm(
                        "{ .reg .u32 peer; mapa.shared::cluster.u32 peer, $0, 0; "
                        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [peer]; }",
                        "r",
                        acc_empty_addr,
                    )
            thr = bk[K - 1]
            mask = cutlass.Int32(0)
            for j in cutlass.range_constexpr(EPI_N):
                score = _score(vals[j])
                vkey = _key(score, sBias_wg_ptr[col0 + j])
                sQ[j, tidx] = _f32_bits(score)
                mask = mask | cutlass.select_(
                    vkey > thr,
                    cutlass.Int32(1 << j if j < 31 else _I32_MIN),
                    cutlass.Int32(0),
                )
            if cute.arch.vote_any_sync(mask != 0):
                mask, jj_cur, had_cur = _pop_lsb_dec_popc(mask)
                sc_cur = _bits_f32(sQ[jj_cur, tidx])
                bi_cur = sBias_wg_ptr[col0 + jj_cur]
                while cute.arch.vote_any_sync(mask != 0):
                    mask, jj_nxt, had_nxt = _pop_lsb_dec_popc(mask)
                    sc_nxt = _bits_f32(sQ[jj_nxt, tidx])
                    bi_nxt = sBias_wg_ptr[col0 + jj_nxt]
                    vq = cutlass.select_(
                        had_cur != 0,
                        _key(sc_cur, bi_cur),
                        cutlass.Int32(_I32_MIN),
                    )
                    _insert_i32(bk, be, bs, vq, col0 + jj_cur, sc_cur, K)
                    had_cur = had_nxt
                    jj_cur = jj_nxt
                    sc_cur = sc_nxt
                    bi_cur = bi_nxt
                vq = cutlass.select_(
                    had_cur != 0,
                    _key(sc_cur, bi_cur),
                    cutlass.Int32(_I32_MIN),
                )
                _insert_i32(bk, be, bs, vq, col0 + jj_cur, sc_cur, K)

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        mBias: cute.Tensor,
        mIdx: cute.Tensor,
        mProb: cute.Tensor,
        mCnt: cute.Tensor,
        mRank: cute.Tensor,
        tokens: cutlass.Int32,
        heads: cutlass.Int32,
        route_scale: cutlass.Float32,
        norm_eps: cutlass.Float32,
        cta_layout_vmnk: cute.Layout,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
    ):
        E, K = self.E, self.K
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        v = cute.arch.block_idx_in_cluster()
        is_leader = v == 0
        cluster_id = bidx // 2
        num_clusters = gdim // 2

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)

        scnt_len = self.EP * 2

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.a_stages * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
            acc0_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            acc1_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buffer: cutlass.Int32
            bias: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, 2 * self.EP], 16
            ]
            ecnt: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, 2 * scnt_len], 16
            ]
            nan: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 8], 16]
            qbuf: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, EPI_N * 128 * self.epi_wgs],
                16,
            ]

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sBias = storage.bias.get_tensor(cute.make_layout(2 * self.EP))
        sCnt = storage.ecnt.get_tensor(cute.make_layout(2 * scnt_len))
        sNan = storage.nan.get_tensor(cute.make_layout(8))
        sBias0 = cute.make_tensor(sBias.iterator, cute.make_layout(self.EP))
        sBias1 = cute.make_tensor(sBias.iterator + self.EP, cute.make_layout(self.EP))
        sCnt0 = cute.make_tensor(sCnt.iterator, cute.make_layout(scnt_len))
        sCnt1 = cute.make_tensor(sCnt.iterator + scnt_len, cute.make_layout(scnt_len))
        sNan0 = cute.make_tensor(sNan.iterator, cute.make_layout(4))
        sNan1 = cute.make_tensor(sNan.iterator + 4, cute.make_layout(4))
        sQ = storage.qbuf.get_tensor(
            cute.make_layout(
                (EPI_N, 128 * self.epi_wgs), stride=(128 * self.epi_wgs, 1)
            )
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=32 * (1 + len(self.epi_warps))
        )
        epilogue_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=32 * len(self.epi_warps)
        )
        wg0_barrier = pipeline.NamedBarrier(barrier_id=3, num_threads=128)
        wg1_barrier = pipeline.NamedBarrier(barrier_id=4, num_threads=128)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buffer.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epi_warps[0],
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        a_stage_bytes = BM * BK * 2
        b_stage_bytes = (self.EP // 2) * BK * 2
        a_producer, a_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=self.a_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=a_stage_bytes * 2,
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.b_mbar.data_ptr(),
            num_stages=self.b_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=b_stage_bytes * 2,
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        acc0_producer, acc0_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc0_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=2 * 4),
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        acc1_producer, acc1_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc1_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=2 * 4),
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        pipeline_init_arrive(cluster_shape_mn=(2, 1), is_relaxed=True)

        sA = smem.allocate_tensor(
            cutlass.BFloat16,
            a_smem_layout.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout.inner,
        )
        sB = smem.allocate_tensor(
            cutlass.BFloat16,
            b_smem_layout.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout.inner,
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))

        sA_plain = cute.group_modes(
            cute.make_tensor(
                sA.iterator,
                cute.make_layout((BM, BK, self.a_stages), stride=(BK, 1, BM * BK)),
            ),
            0,
            2,
        )
        sB_plain = cute.group_modes(
            cute.make_tensor(
                sB.iterator,
                cute.make_layout(
                    (self.EP // 2, BK, self.b_stages),
                    stride=(BK, 1, (self.EP // 2) * BK),
                ),
            ),
            0,
            2,
        )
        pipeline_init_wait(cluster_shape_mn=(2, 1))

        tile_pairs = (tokens + 2 * BM - 1) // (2 * BM)
        num_units = heads * tile_pairs
        base_u = num_units // num_clusters
        rem_u = num_units - base_u * num_clusters
        u_start = cluster_id * base_u + cutlass.min(cluster_id, rem_u)
        u_end = (
            u_start
            + base_u
            + cutlass.select_(cluster_id < rem_u, cutlass.Int32(1), cutlass.Int32(0))
        )

        if warp_idx == self.tma_warp:
            gA = cute.local_tile(mA, (BM, BK), (None, None, None))
            gB = cute.local_tile(mB, (self.EP // 2, BK), (None, None, None))
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a, 0, cute.make_layout(1), sA_plain, cute.group_modes(gA, 0, 2)
            )
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b, 0, cute.make_layout(1), sB_plain, cute.group_modes(gB, 0, 2)
            )
            u = u_start
            while u < u_end:
                h = u // tile_pairs
                tp = u - h * tile_pairs
                my_tb = 2 * tp + v
                for c in cutlass.range(self.chunks, unroll=1):
                    ha = a_producer.acquire_and_advance()
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, my_tb, c, h)],
                        tAsA[(None, ha.index)],
                        tma_bar_ptr=ha.barrier,
                    )
                    for term in cutlass.range_constexpr(3):
                        hb = b_producer.acquire_and_advance()
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, v, c, term * heads + h)],
                            tBsB[(None, hb.index)],
                            tma_bar_ptr=hb.barrier,
                        )
                u += 1
            a_producer.tail()
            b_producer.tail()
        elif warp_idx == self.mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tCtAcc_0 = tCtAcc_base[(None, None, None, 0)]
            tCtAcc_1 = tCtAcc_base[(None, None, None, 1)]
            num_kb = cute.size(tCrA, mode=[2])

            if is_leader:
                u = u_start
                while u + 1 < u_end:
                    h0 = acc0_producer.acquire_and_advance()
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _c in cutlass.range(self.chunks, unroll=1):
                        ha = a_consumer.wait_and_advance()
                        for _term in cutlass.range_constexpr(3):
                            hb = b_consumer.wait_and_advance()
                            for kb in cutlass.range_constexpr(num_kb):
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc_0,
                                    tCrA[(None, None, kb, ha.index)],
                                    tCrB[(None, None, kb, hb.index)],
                                    tCtAcc_0,
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            hb.release()
                        ha.release()
                    h0.commit()
                    h1 = acc1_producer.acquire_and_advance()
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _c in cutlass.range(self.chunks, unroll=1):
                        ha = a_consumer.wait_and_advance()
                        for _term in cutlass.range_constexpr(3):
                            hb = b_consumer.wait_and_advance()
                            for kb in cutlass.range_constexpr(num_kb):
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc_1,
                                    tCrA[(None, None, kb, ha.index)],
                                    tCrB[(None, None, kb, hb.index)],
                                    tCtAcc_1,
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            hb.release()
                        ha.release()
                    h1.commit()
                    u += 2
                if u < u_end:
                    h0 = acc0_producer.acquire_and_advance()
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _c in cutlass.range(self.chunks, unroll=1):
                        ha = a_consumer.wait_and_advance()
                        for _term in cutlass.range_constexpr(3):
                            hb = b_consumer.wait_and_advance()
                            for kb in cutlass.range_constexpr(num_kb):
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc_0,
                                    tCrA[(None, None, kb, ha.index)],
                                    tCrB[(None, None, kb, hb.index)],
                                    tCtAcc_0,
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            hb.release()
                        ha.release()
                    h0.commit()
                acc0_producer.tail()
                acc1_producer.tail()
        elif warp_idx < self.mma_warp:
            wg = warp_idx // 4
            etidx = tidx % 128
            w_local = etidx // 32
            lane = etidx & 31
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            if cutlass.const_expr(self.use_ldred):
                tbase = cutlass.Int32(
                    ld_shared_u32(shared_address(storage.tmem_holding_buffer.ptr))
                )
                row_tmem_off = (w_local * 32) << 16
            else:
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                t2r_atom = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(EPI_N), tcgen05.Pack.NONE),
                    cutlass.Float32,
                )
                tAcc0 = tCtAcc_base[((None, None), 0, 0, 0)]
                tAcc1 = tCtAcc_base[((None, None), 0, 0, 1)]
                tiled_t2r = tcgen05.make_tmem_copy(
                    t2r_atom,
                    cute.flat_divide(tAcc0, (BM, EPI_N))[(None, None, 0, 0)],
                )
                thr_t2r = tiled_t2r.get_slice(etidx)
                tTR_rAcc = cute.make_rmem_tensor(
                    thr_t2r.partition_D(cute.make_identity_tensor((BM, EPI_N))).shape,
                    cutlass.Float32,
                )
            bk = cute.make_rmem_tensor((K,), cutlass.Int32)
            bk_f = cute.make_rmem_tensor((K,), cutlass.Float32)
            be = cute.make_rmem_tensor((K,), cutlass.Int32)
            bs = cute.make_rmem_tensor((K,), cutlass.Float32)
            pend_rk = cute.make_rmem_tensor((K,), cutlass.Int32)
            pend_e = cute.make_rmem_tensor((K,), cutlass.Int32)
            pend_base = cute.make_rmem_tensor((2,), cutlass.Int32)
            pend_row = cute.make_rmem_tensor((1,), cutlass.Int64)
            has_prev = cute.make_rmem_tensor((1,), cutlass.Int32)
            idx_base = mIdx.iterator.toint()
            prob_base = mProb.iterator.toint()
            rank_base = mRank.iterator.toint()
            neg_inf = cutlass.Float32(float("-inf"))

            if cutlass.const_expr(self.use_ldred):
                # Unified single-body WG0/WG1 epilogue (-40% SASS I-cache footprint).
                wg_u = cute.arch.make_warp_uniform(wg)
                sBias_wg_ptr = sBias.iterator + wg_u * self.EP
                sCnt_wg_ptr = sCnt.iterator + wg_u * scnt_len
                sNan_wg_ptr = sNan.iterator + wg_u * 4
                tmem_wg_row_base = tbase + row_tmem_off + wg_u * 256
                bar_id = cutlass.Int32(3) + wg_u
                acc_full_addr = cutlass.select_(
                    wg_u == 0,
                    shared_address(storage.acc0_mbar.data_ptr()),
                    shared_address(storage.acc1_mbar.data_ptr()),
                )
                acc_empty_addr = acc_full_addr + cutlass.Int32(8)
                acc_phase = cutlass.Int32(0)
                pend_base[0] = cutlass.Int32(0)
                pend_base[1] = cutlass.Int32(0)
                pend_row[0] = cutlass.Int64(-1)
                has_prev[0] = cutlass.Int32(0)
                prev_h = cutlass.Int32(-1)
                head_has_nan = cutlass.Int32(0)
                cur_off = cutlass.Int32(0)
                u = u_start + wg_u
                while u < u_end:
                    h = u // tile_pairs
                    tp = u - h * tile_pairs
                    hE = h * E
                    my_tb = 2 * tp + v
                    if h != prev_h:
                        b0 = mBias[hE + etidx]
                        b1 = mBias[hE + etidx + 128]
                        wnan = cutlass.select_(
                            cute.arch.vote_any_sync(
                                (_bias_is_nan_i32(b0) | _bias_is_nan_i32(b1)) != 0
                            ),
                            cutlass.Int32(1),
                            cutlass.Int32(0),
                        )
                        if lane == 0:
                            sNan_wg_ptr[w_local] = wnan
                        sBias_wg_ptr[etidx] = b0
                        sBias_wg_ptr[etidx + 128] = b1
                        _bar_sync_reg_128(bar_id)
                        head_has_nan = (
                            sNan_wg_ptr[0]
                            | sNan_wg_ptr[1]
                            | sNan_wg_ptr[2]
                            | sNan_wg_ptr[3]
                        )
                        prev_h = h
                    _asm(
                        "{ .reg .pred done; "
                        "L_w: mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 done, [$0], $1; "
                        "@!done bra L_w; }",
                        "r,r",
                        acc_full_addr,
                        acc_phase,
                    )
                    acc_phase = acc_phase ^ cutlass.Int32(1)
                    tcgen05_fence_after()

                    if head_has_nan == 0:
                        self._select_top8_f32_ldred(
                            tmem_wg_row_base,
                            acc_empty_addr,
                            sBias_wg_ptr,
                            sQ,
                            tidx,
                            bk_f,
                            be,
                            bs,
                            neg_inf,
                        )
                    else:
                        self._select_top8_i32_ldred(
                            tmem_wg_row_base,
                            acc_empty_addr,
                            sBias_wg_ptr,
                            sQ,
                            tidx,
                            bk,
                            be,
                            bs,
                        )

                    t = my_tb * BM + etidx
                    prev_off = cur_off ^ E
                    if has_prev[0] != 0:
                        sCnt_wg_ptr[prev_off + etidx] = pend_base[0]
                        sCnt_wg_ptr[prev_off + etidx + 128] = pend_base[1]
                    sCnt_wg_ptr[cur_off + etidx] = cutlass.Int32(0)
                    sCnt_wg_ptr[cur_off + etidx + 128] = cutlass.Int32(0)
                    _bar_sync_reg_128(bar_id)
                    if has_prev[0] != 0 and pend_row[0] >= 0:
                        _st_v8_i32_noalloc(
                            rank_base + pend_row[0] * (K * 4),
                            tuple(
                                pend_rk[k] + sCnt_wg_ptr[prev_off + pend_e[k]]
                                for k in range(K)
                            ),
                            wide=self.wide_st,
                        )
                    if t < tokens:
                        for k in cutlass.range_constexpr(K):
                            pend_e[k] = be[k]
                            pend_rk[k] = cute.arch.atomic_add(
                                sCnt_wg_ptr + (cur_off + be[k]),
                                cutlass.Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
                    _bar_sync_reg_128(bar_id)
                    n0 = sCnt_wg_ptr[cur_off + etidx]
                    if n0 > 0:
                        pend_base[0] = cute.arch.atomic_add(
                            mCnt.iterator + (hE + etidx),
                            n0,
                            sem="relaxed",
                            scope="gpu",
                        )
                    n1 = sCnt_wg_ptr[cur_off + etidx + 128]
                    if n1 > 0:
                        pend_base[1] = cute.arch.atomic_add(
                            mCnt.iterator + (hE + etidx + 128),
                            n1,
                            sem="relaxed",
                            scope="gpu",
                        )
                    cur_off = prev_off
                    if t < tokens:
                        total = bs[0]
                        for k in cutlass.range_constexpr(1, K):
                            total = total + bs[k]
                        denom = cute.arch.fmax(total, norm_eps)
                        row = cutlass.Int64(t) * heads + h
                        byte_off = row * (K * 4)
                        _st_v8_i32_noalloc(
                            idx_base + byte_off,
                            tuple(be[k] for k in range(K)),
                            wide=self.wide_st,
                        )
                        _st_v8_f32_noalloc(
                            prob_base + byte_off,
                            tuple(
                                _div_full(bs[k], denom) * route_scale for k in range(K)
                            ),
                            wide=self.wide_st,
                        )
                        pend_row[0] = row
                    else:
                        pend_row[0] = cutlass.Int64(-1)
                    has_prev[0] = cutlass.Int32(1)
                    u += 2
                if has_prev[0] != 0:
                    tail_off = cur_off ^ E
                    sCnt_wg_ptr[tail_off + etidx] = pend_base[0]
                    sCnt_wg_ptr[tail_off + etidx + 128] = pend_base[1]
                    _bar_sync_reg_128(bar_id)
                    if pend_row[0] >= 0:
                        _st_v8_i32_noalloc(
                            rank_base + pend_row[0] * (K * 4),
                            tuple(
                                pend_rk[k] + sCnt_wg_ptr[tail_off + pend_e[k]]
                                for k in range(K)
                            ),
                            wide=self.wide_st,
                        )
            else:
                for wg_const in cutlass.range_constexpr(2):
                    if wg == wg_const:
                        acc_cons = acc0_consumer if wg_const == 0 else acc1_consumer
                        tAcc_slot = tAcc0 if wg_const == 0 else tAcc1
                        sBias_wg = sBias0 if wg_const == 0 else sBias1
                        sCnt_wg = sCnt0 if wg_const == 0 else sCnt1
                        sNan_wg = sNan0 if wg_const == 0 else sNan1
                        wg_bar = wg0_barrier if wg_const == 0 else wg1_barrier
                        tTR_tAcc = thr_t2r.partition_S(
                            cute.flat_divide(tAcc_slot, (BM, EPI_N))
                        )
                        pend_base[0] = cutlass.Int32(0)
                        pend_base[1] = cutlass.Int32(0)
                        pend_row[0] = cutlass.Int64(-1)
                        has_prev[0] = cutlass.Int32(0)
                        prev_h = cutlass.Int32(-1)
                        head_has_nan = cutlass.Int32(0)
                        cur_off = cutlass.Int32(0)
                        u = u_start if wg_const == 0 else u_start + 1
                        while u < u_end:
                            h = u // tile_pairs
                            tp = u - h * tile_pairs
                            hE = h * E
                            my_tb = 2 * tp + v
                            if h != prev_h:
                                b0 = mBias[hE + etidx]
                                b1 = mBias[hE + etidx + 128]
                                wnan = cutlass.select_(
                                    cute.arch.vote_any_sync(
                                        (_bias_is_nan_i32(b0) | _bias_is_nan_i32(b1))
                                        != 0
                                    ),
                                    cutlass.Int32(1),
                                    cutlass.Int32(0),
                                )
                                if lane == 0:
                                    sNan_wg[w_local] = wnan
                                sBias_wg[etidx] = b0
                                sBias_wg[etidx + 128] = b1
                                wg_bar.arrive_and_wait()
                                head_has_nan = (
                                    sNan_wg[0] | sNan_wg[1] | sNan_wg[2] | sNan_wg[3]
                                )
                                prev_h = h
                            acc_full = acc_cons.wait_and_advance()
                            tcgen05_fence_after()

                            if head_has_nan == 0:
                                self._select_top8_f32(
                                    tiled_t2r,
                                    tTR_tAcc,
                                    tTR_rAcc,
                                    acc_full,
                                    sBias_wg,
                                    sQ,
                                    tidx,
                                    bk_f,
                                    be,
                                    bs,
                                    neg_inf,
                                )
                            else:
                                for k in cutlass.range_constexpr(K):
                                    bk[k] = cutlass.Int32(_I32_MIN)
                                    be[k] = cutlass.Int32(1 << 30)
                                    bs[k] = cutlass.Float32(0.0)
                                cute.copy(
                                    tiled_t2r,
                                    tTR_tAcc[(None, None, None, 0, 0)],
                                    tTR_rAcc,
                                )
                                cute.arch.fence_view_async_tmem_load()
                                for j in cutlass.range_constexpr(16):
                                    score0 = _score(tTR_rAcc[j])
                                    vkey0 = _key(score0, sBias_wg[j])
                                    if cutlass.const_expr(j < K):
                                        _insert_tri_i32(bk, be, bs, vkey0, j, score0, j)
                                    else:
                                        _insert_i32(bk, be, bs, vkey0, j, score0, K)
                                sQ[0, tidx] = cutlass.Int32(0)
                                thr0 = bk[K - 1]
                                mask0 = cutlass.Int32(0)
                                for j in cutlass.range_constexpr(16, EPI_N):
                                    score0 = _score(tTR_rAcc[j])
                                    vkey0 = _key(score0, sBias_wg[j])
                                    sQ[j, tidx] = _f32_bits(score0)
                                    mask0 = mask0 | cutlass.select_(
                                        vkey0 > thr0,
                                        cutlass.Int32(1 << j if j < 31 else _I32_MIN),
                                        cutlass.Int32(0),
                                    )
                                if cute.arch.vote_any_sync(mask0 != 0):
                                    low_cur = mask0 & (cutlass.Int32(0) - mask0)
                                    mask0 = mask0 ^ low_cur
                                    jj_cur = cute.arch.popc(low_cur - 1) & (EPI_N - 1)
                                    sc_cur = _bits_f32(sQ[jj_cur, tidx])
                                    bi_cur = sBias_wg[jj_cur]
                                    while cute.arch.vote_any_sync(mask0 != 0):
                                        low_nxt = mask0 & (cutlass.Int32(0) - mask0)
                                        mask0 = mask0 ^ low_nxt
                                        jj_nxt = cute.arch.popc(low_nxt - 1) & (
                                            EPI_N - 1
                                        )
                                        sc_nxt = _bits_f32(sQ[jj_nxt, tidx])
                                        bi_nxt = sBias_wg[jj_nxt]
                                        vq = cutlass.select_(
                                            low_cur != 0,
                                            _key(sc_cur, bi_cur),
                                            cutlass.Int32(_I32_MIN),
                                        )
                                        _insert_i32(bk, be, bs, vq, jj_cur, sc_cur, K)
                                        low_cur = low_nxt
                                        jj_cur = jj_nxt
                                        sc_cur = sc_nxt
                                        bi_cur = bi_nxt
                                    vq = cutlass.select_(
                                        low_cur != 0,
                                        _key(sc_cur, bi_cur),
                                        cutlass.Int32(_I32_MIN),
                                    )
                                    _insert_i32(bk, be, bs, vq, jj_cur, sc_cur, K)

                                for s in cutlass.range(1, self.n_sub, unroll=1):
                                    cute.copy(
                                        tiled_t2r,
                                        tTR_tAcc[(None, None, None, 0, s)],
                                        tTR_rAcc,
                                    )
                                    cute.arch.fence_view_async_tmem_load()
                                    if s == self.n_sub - 1:
                                        tcgen05_fence_before()
                                        with cute.arch.elect_one():
                                            acc_full.release()
                                    col0 = s * EPI_N
                                    thr = bk[K - 1]
                                    mask = cutlass.Int32(0)
                                    for j in cutlass.range_constexpr(EPI_N):
                                        score = _score(tTR_rAcc[j])
                                        vkey = _key(score, sBias_wg[col0 + j])
                                        sQ[j, tidx] = _f32_bits(score)
                                        mask = mask | cutlass.select_(
                                            vkey > thr,
                                            cutlass.Int32(
                                                1 << j if j < 31 else _I32_MIN
                                            ),
                                            cutlass.Int32(0),
                                        )
                                    if cute.arch.vote_any_sync(mask != 0):
                                        low_cur = mask & (cutlass.Int32(0) - mask)
                                        mask = mask ^ low_cur
                                        jj_cur = cute.arch.popc(low_cur - 1) & (
                                            EPI_N - 1
                                        )
                                        sc_cur = _bits_f32(sQ[jj_cur, tidx])
                                        bi_cur = sBias_wg[col0 + jj_cur]
                                        while cute.arch.vote_any_sync(mask != 0):
                                            low_nxt = mask & (cutlass.Int32(0) - mask)
                                            mask = mask ^ low_nxt
                                            jj_nxt = cute.arch.popc(low_nxt - 1) & (
                                                EPI_N - 1
                                            )
                                            sc_nxt = _bits_f32(sQ[jj_nxt, tidx])
                                            bi_nxt = sBias_wg[col0 + jj_nxt]
                                            vq = cutlass.select_(
                                                low_cur != 0,
                                                _key(sc_cur, bi_cur),
                                                cutlass.Int32(_I32_MIN),
                                            )
                                            _insert_i32(
                                                bk, be, bs, vq, col0 + jj_cur, sc_cur, K
                                            )
                                            low_cur = low_nxt
                                            jj_cur = jj_nxt
                                            sc_cur = sc_nxt
                                            bi_cur = bi_nxt
                                        vq = cutlass.select_(
                                            low_cur != 0,
                                            _key(sc_cur, bi_cur),
                                            cutlass.Int32(_I32_MIN),
                                        )
                                        _insert_i32(
                                            bk, be, bs, vq, col0 + jj_cur, sc_cur, K
                                        )

                            t = my_tb * BM + etidx
                            prev_off = cur_off ^ E
                            if has_prev[0] != 0:
                                sCnt_wg[prev_off + etidx] = pend_base[0]
                                sCnt_wg[prev_off + etidx + 128] = pend_base[1]
                            sCnt_wg[cur_off + etidx] = cutlass.Int32(0)
                            sCnt_wg[cur_off + etidx + 128] = cutlass.Int32(0)
                            wg_bar.arrive_and_wait()
                            if has_prev[0] != 0 and pend_row[0] >= 0:
                                _st_v8_i32_noalloc(
                                    rank_base + pend_row[0] * (K * 4),
                                    tuple(
                                        pend_rk[k] + sCnt_wg[prev_off + pend_e[k]]
                                        for k in range(K)
                                    ),
                                    wide=self.wide_st,
                                )
                            if t < tokens:
                                for k in cutlass.range_constexpr(K):
                                    pend_e[k] = be[k]
                                    pend_rk[k] = cute.arch.atomic_add(
                                        sCnt_wg.iterator + (cur_off + be[k]),
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                            wg_bar.arrive_and_wait()
                            n0 = sCnt_wg[cur_off + etidx]
                            if n0 > 0:
                                pend_base[0] = cute.arch.atomic_add(
                                    mCnt.iterator + (hE + etidx),
                                    n0,
                                    sem="relaxed",
                                    scope="gpu",
                                )
                            n1 = sCnt_wg[cur_off + etidx + 128]
                            if n1 > 0:
                                pend_base[1] = cute.arch.atomic_add(
                                    mCnt.iterator + (hE + etidx + 128),
                                    n1,
                                    sem="relaxed",
                                    scope="gpu",
                                )
                            cur_off = prev_off
                            if t < tokens:
                                total = bs[0]
                                for k in cutlass.range_constexpr(1, K):
                                    total = total + bs[k]
                                denom = cute.arch.fmax(total, norm_eps)
                                row = cutlass.Int64(t) * heads + h
                                byte_off = row * (K * 4)
                                _st_v8_i32_noalloc(
                                    idx_base + byte_off,
                                    tuple(be[k] for k in range(K)),
                                    wide=self.wide_st,
                                )
                                _st_v8_f32_noalloc(
                                    prob_base + byte_off,
                                    tuple(
                                        _div_full(bs[k], denom) * route_scale
                                        for k in range(K)
                                    ),
                                    wide=self.wide_st,
                                )
                                pend_row[0] = row
                            else:
                                pend_row[0] = cutlass.Int64(-1)
                            has_prev[0] = cutlass.Int32(1)
                            u += 2
                        if has_prev[0] != 0:
                            tail_off = cur_off ^ E
                            sCnt_wg[tail_off + etidx] = pend_base[0]
                            sCnt_wg[tail_off + etidx + 128] = pend_base[1]
                            wg_bar.arrive_and_wait()
                            if pend_row[0] >= 0:
                                _st_v8_i32_noalloc(
                                    rank_base + pend_row[0] * (K * 4),
                                    tuple(
                                        pend_rk[k] + sCnt_wg[tail_off + pend_e[k]]
                                        for k in range(K)
                                    ),
                                    wide=self.wide_st,
                                )
            epilogue_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


@functools.cache
def _compile_router(
    arch: tuple[int, int],
    dim: int,
    experts: int,
    top_k: int,
    wide_st: bool,
):
    def fake_rows(dtype, cols, align=16):
        return cute.runtime.make_fake_tensor(
            dtype, (cute.sym_int(), cols), (cols, 1), assumed_align=align
        )

    def fake_vec(dtype, align=4):
        return cute.runtime.make_fake_tensor(
            dtype, (cute.sym_int(),), (1,), assumed_align=align
        )

    out_align = 32 if wide_st else 16
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    start = perf_counter()
    use_ldred = arch == (10, 3)
    obj = FastRouter2CtaTileParSm100(
        dim, experts, top_k, wide_st=wide_st, use_ldred=use_ldred
    )
    fn = cute.compile(
        obj,
        fake_rows(cutlass.BFloat16, dim, 16),
        fake_rows(cutlass.BFloat16, dim, 16),
        fake_vec(cutlass.Float32, 4),
        fake_vec(cutlass.Int32, out_align),
        fake_vec(cutlass.Float32, out_align),
        fake_vec(cutlass.Int32, 4),
        fake_vec(cutlass.Int32, out_align),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Float32(1.0),
        cutlass.Float32(1e-12),
        cutlass.Int32(1),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    _LOG.info(
        "compile fast_router wide=%s sm%s%s %.3f s",
        wide_st,
        *arch,
        perf_counter() - start,
    )
    return fn


@functools.cache
def _sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def fast_route_rank(
    x: torch.Tensor,
    router3: torch.Tensor,
    expert_bias: torch.Tensor,
    counts: torch.Tensor,
    ranks: torch.Tensor,
    idx: torch.Tensor,
    probs: torch.Tensor,
    *,
    route_scale: float = 5.16,
    norm_eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Blackwell 2-CTA tile-parallel router writing idx, probs, counts, and ranks."""
    tokens, heads, dim = x.shape
    experts = router3.size(2)
    top_k = 8
    if experts != 256 or dim != 512:
        raise ValueError(f"Expected D=512 E=256, got D={dim} E={experts}")
    if router3.size(0) < 3:
        raise ValueError(f"router3 has {router3.size(0)} terms, expected >= 3")
    if tokens == 0:
        return idx.view(-1, top_k), probs.view(-1, top_k)
    device = (
        x.device.index if x.device.index is not None else torch.cuda.current_device()
    )
    arch = torch.cuda.get_device_capability(device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    for name, buf in (("idx", idx), ("probs", probs), ("ranks", ranks)):
        if not buf.is_contiguous() or buf.data_ptr() % 16:
            raise ValueError(f"Expected 16-byte aligned contiguous {name}")
    wide_st = (
        idx.data_ptr() % 32 == 0
        and probs.data_ptr() % 32 == 0
        and ranks.data_ptr() % 32 == 0
    )
    units = heads * ((tokens + 2 * BM - 1) // (2 * BM))
    launch_n = min(units, _sms(device) // 2)
    _compile_router(arch, dim, experts, top_k, wide_st)(
        x.contiguous().view(tokens * heads, dim),
        router3.view(-1, dim),
        expert_bias.reshape(-1),
        idx.view(-1),
        probs.view(-1),
        counts.view(-1),
        ranks.view(-1),
        tokens,
        heads,
        float(route_scale),
        float(norm_eps),
        launch_n,
    )
    return idx.view(-1, top_k), probs.view(-1, top_k)
