# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact SM103 optimized tcgen05 router for multi-head latent MoE (NVFP4 & MXFP8).

Preserves the exact tcgen05 MMA accumulation order (chunk -> term hi/mid/lo -> k16),
exact sigmoid (``ex2.approx.ftz.f32`` + ``div.full.f32``), exact tie-breaking
(lowest expert index), and exact L1-normalized ``probs * route_scale`` of FlashInfer
``_route_cute_sm100.py`` (0-bit diff: ``torch.equal`` on ``idx`` and ``probs``).

Key SM103 optimizations over upstream ``_route_cute_sm100.py``:
1. 1 KiB SMEM ``sBias[256]`` loaded only on head changes (once per persistent CTA when
   ``num_ctas % heads == 0``), freeing 32 registers/thread (``rB``) and eliminating
   uncoalesced global ``mBias`` reloads inside the top-k candidate queue loop.
2. 256-bit streaming ``st.global.L1::no_allocate.v8.b32`` (with 128-bit ``v4.b32``
   fallback) for ``mIdx``, ``mProb``, and ``mRank`` — replacing 24 strided scalar
   4-byte stores (8x write amplification) with 3 full-sector 32-byte stores per token.
3. Optional 2-level CTA-aggregated SMEM atomics (``agg_rank=True``) cutting contended
   global ``mCnt`` atomics by up to 4x (21.7M -> ~5.4M at HP4 T=678,120) inside
   ``wg == 0`` without stalling other epilogue warpgroups.
4. Configurable ``epi_wgs`` (2 or 4 epilogue warpgroups) for B300 SM103 tuning.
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
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ._primitives import _asm, tcgen05_fence_after, tcgen05_fence_before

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
def _tanh_score(acc, *, loc=None, ip=None):
    """Unscaled 0.5*tanh(0.5*acc)+0.5 fallback when bias cannot be doubled without overflow."""
    return _asm_f32(
        [cutlass.Float32(acc).ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 h, t; mul.f32 h, $1, 0f3f000000; tanh.approx.f32 t, h; fma.rn.f32 $0, t, 0f3f000000, 0f3f000000; }",
        "=f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tanh_half(acc, *, loc=None, ip=None):
    """Compute tanh.approx.f32(0.5 * acc); pairs with 2*bias to skip 256 per-expert FMAs."""
    return _asm_f32(
        [cutlass.Float32(acc).ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 h; mul.f32 h, $1, 0f3f000000; tanh.approx.f32 $0, h; }",
        "=f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tanh_half_add_x2(a0, a1, b0, b1, *, loc=None, ip=None):
    """Packed f32x2: (s0, s1) = tanh.approx(0.5 * (a0, a1)), (v0, v1) = (s0, s1) + (b0, b1)."""
    ty = T.f32()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 4),
        [
            cutlass.Float32(a0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(a1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b1).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b64 ax2, bx2, sx2, vx2, chalf; .reg .f32 h0, h1, s0, s1; "
        "mov.b64 chalf, 0x3f0000003f000000; "
        "mov.b64 ax2, {$4, $5}; mul.rn.f32x2 ax2, ax2, chalf; mov.b64 {h0, h1}, ax2; "
        "tanh.approx.f32 s0, h0; tanh.approx.f32 s1, h1; "
        "mov.b64 sx2, {s0, s1}; mov.b64 bx2, {$6, $7}; "
        "add.rn.f32x2 vx2, sx2, bx2; "
        "mov.b32 $0, s0; mov.b32 $1, s1; mov.b64 {$2, $3}, vx2; }",
        "=f,=f,=f,=f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(cutlass.Float32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _rcp_ftz(a, *, loc=None, ip=None):
    return _asm_f32(
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bias_needs_fallback_i32(val, *, check_dbl_overflow: bool = False, loc=None, ip=None):
    """Return 1 if val is NaN (or |val| > 1e37 when doubling bias for fast_sigmoid)."""
    if check_dbl_overflow:
        code = (
            "{ .reg .f32 av; .reg .pred p_nan, p_ovf, p_any; "
            "setp.neu.f32 p_nan, $1, $1; "
            "abs.f32 av, $1; "
            "setp.gt.f32 p_ovf, av, 0f7cf0bdc2; "  # ~1e37f
            "or.pred p_any, p_nan, p_ovf; "
            "selp.b32 $0, 1, 0, p_any; }"
        )
    else:
        code = "{ .reg .pred p; setp.neu.f32 p, $1, $1; selp.b32 $0, 1, 0, p; }"
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
        code,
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


def _key(score, bias):
    bits = _f32_bits(score + bias)
    return bits ^ ((bits >> 31) & 0x7FFFFFFF)


@dsl_user_op
def _insert_f32_ptx_op(
    bk0, bk1, bk2, bk3, bk4, bk5, bk6, bk7,
    be0, be1, be2, be3, be4, be5, be6, be7,
    bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7,
    v, e, s,
    *,
    loc=None,
    ip=None,
):
    """Exact Float32-key top-8 insertion via predicated selp (32 insts vs 53 double-selects).

    Relies on non-increasing non-NaN ``bk[0..7]`` (maintained by ``_insert_tri_f32`` and
    ``setp.gt.f32`` rejecting NaN inputs), so ``p_{q-1} => p_q`` holds for every FP32 ``v``
    and ``@p_q selp dst, prev, new, p_{q-1}`` is bit-for-bit identical to nested ``select_``.
    Early-clobber outputs (``=&``) tied to inputs ``0..23`` forbid aliasing with ``v, e, s``.
    """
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
        *(cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (bk0, bk1, bk2, bk3, bk4, bk5, bk6, bk7)),
        *(cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (be0, be1, be2, be3, be4, be5, be6, be7)),
        *(cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7)),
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
    out_bk = tuple(cutlass.Float32(llvm.extractvalue(f32, res, [i], loc=loc, ip=ip)) for i in range(8))
    out_be = tuple(cutlass.Int32(llvm.extractvalue(i32, res, [8 + i], loc=loc, ip=ip)) for i in range(8))
    out_bs = tuple(cutlass.Float32(llvm.extractvalue(f32, res, [16 + i], loc=loc, ip=ip)) for i in range(8))
    return out_bk + out_be + out_bs


@dsl_user_op
def _insert_tri_f32_ptx_op(
    bk0, bk1, bk2, bk3, bk4, bk5, bk6, bk7,
    be0, be1, be2, be3, be4, be5, be6, be7,
    bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7,
    v, e, s,
    *,
    n_filled: int = 1,
    loc=None,
    ip=None,
):
    """Exact NaN-sanitized triangular seed into slots ``0..n_filled`` via predicated selp.

    PTX ``max.f32(v, -inf)`` preserves every non-NaN float bit-identically (including ``-inf``)
    while mapping any rogue NaN key to ``-inf`` so ``bk[0..n_filled]`` stays sorted and NaN-free.
    """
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
        *(cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (bk0, bk1, bk2, bk3, bk4, bk5, bk6, bk7)),
        *(cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (be0, be1, be2, be3, be4, be5, be6, be7)),
        *(cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7)),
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
    out_bk = tuple(cutlass.Float32(llvm.extractvalue(f32, res, [i], loc=loc, ip=ip)) for i in range(8))
    out_be = tuple(cutlass.Int32(llvm.extractvalue(i32, res, [8 + i], loc=loc, ip=ip)) for i in range(8))
    out_bs = tuple(cutlass.Float32(llvm.extractvalue(f32, res, [16 + i], loc=loc, ip=ip)) for i in range(8))
    return out_bk + out_be + out_bs


def _insert_f32(bk, be, bs, v, e, score, K):
    """Exact Float32-key insertion (0-bit identical to _key for all non-NaN keys)."""
    if K == 8 and cute.size(bk) == 8:
        res = _insert_f32_ptx_op(
            bk[0], bk[1], bk[2], bk[3], bk[4], bk[5], bk[6], bk[7],
            be[0], be[1], be[2], be[3], be[4], be[5], be[6], be[7],
            bs[0], bs[1], bs[2], bs[3], bs[4], bs[5], bs[6], bs[7],
            v, cutlass.Int32(e), score,
        )
        for q in range(8):
            bk[q] = res[q]
            be[q] = res[8 + q]
            bs[q] = res[16 + q]
        return
    gt = [v > bk[q] for q in range(K)]
    ev = cutlass.Int32(e)
    for q in range(K - 1, 0, -1):
        bk[q] = cutlass.select_(gt[q - 1], bk[q - 1], cutlass.select_(gt[q], v, bk[q]))
        be[q] = cutlass.select_(gt[q - 1], be[q - 1], cutlass.select_(gt[q], ev, be[q]))
        bs[q] = cutlass.select_(gt[q - 1], bs[q - 1], cutlass.select_(gt[q], score, bs[q]))
    bs[0] = cutlass.select_(gt[0], score, bs[0])
    bk[0] = cutlass.select_(gt[0], v, bk[0])
    be[0] = cutlass.select_(gt[0], ev, be[0])


def _insert_tri_f32(bk, be, bs, v, e, score, n_filled, neg_inf):
    """Exact Float32-key triangular seed into slots 0..n_filled.

    PTX max.f32(v, -inf) preserves every non-NaN float bit-identically (including -inf)
    while sanitizing any rogue NaN key to -inf so bk never stores NaN and duplicate IDs
    are mathematically impossible.
    """
    ev = cutlass.Int32(e)
    if n_filled == 0:
        bk[0] = cute.arch.fmax(v, neg_inf)
        be[0] = ev
        bs[0] = score
        return
    if 1 <= n_filled <= 7 and cute.size(bk) == 8:
        res = _insert_tri_f32_ptx_op(
            bk[0], bk[1], bk[2], bk[3], bk[4], bk[5], bk[6], bk[7],
            be[0], be[1], be[2], be[3], be[4], be[5], be[6], be[7],
            bs[0], bs[1], bs[2], bs[3], bs[4], bs[5], bs[6], bs[7],
            v, ev, score,
            n_filled=n_filled,
        )
        for q in range(8):
            bk[q] = res[q]
            be[q] = res[8 + q]
            bs[q] = res[16 + q]
        return
    v_safe = cute.arch.fmax(v, neg_inf)
    gt = [v_safe > bk[q] for q in range(n_filled)]
    bk[n_filled] = cutlass.select_(gt[n_filled - 1], bk[n_filled - 1], v_safe)
    be[n_filled] = cutlass.select_(gt[n_filled - 1], be[n_filled - 1], ev)
    bs[n_filled] = cutlass.select_(gt[n_filled - 1], bs[n_filled - 1], score)
    for q in range(n_filled - 1, 0, -1):
        bk[q] = cutlass.select_(gt[q - 1], bk[q - 1], cutlass.select_(gt[q], v_safe, bk[q]))
        be[q] = cutlass.select_(gt[q - 1], be[q - 1], cutlass.select_(gt[q], ev, be[q]))
        bs[q] = cutlass.select_(gt[q - 1], bs[q - 1], cutlass.select_(gt[q], score, bs[q]))
    bs[0] = cutlass.select_(gt[0], score, bs[0])
    bk[0] = cutlass.select_(gt[0], v_safe, bk[0])
    be[0] = cutlass.select_(gt[0], ev, be[0])


def _insert(bk, be, bs, v, e, score, K, lex):
    gt = []
    for q in range(K):
        if lex:
            gt.append(cutlass.select_(v == bk[q], e < be[q], v > bk[q]))
        else:
            gt.append(v > bk[q])
    ev = cutlass.Int32(e)
    for q in range(K - 1, 0, -1):
        bk[q] = cutlass.select_(gt[q - 1], bk[q - 1], cutlass.select_(gt[q], v, bk[q]))
        be[q] = cutlass.select_(gt[q - 1], be[q - 1], cutlass.select_(gt[q], ev, be[q]))
        bs[q] = cutlass.select_(gt[q - 1], bs[q - 1], cutlass.select_(gt[q], score, bs[q]))
    bs[0] = cutlass.select_(gt[0], score, bs[0])
    bk[0] = cutlass.select_(gt[0], v, bk[0])
    be[0] = cutlass.select_(gt[0], ev, be[0])


def _insert_tri(bk, be, bs, v, e, score, n_filled):
    """Exact insertion into slots 0..n_filled when slots n_filled..K-1 are still _I32_MIN."""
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
        bs[q] = cutlass.select_(gt[q - 1], bs[q - 1], cutlass.select_(gt[q], score, bs[q]))
    bs[0] = cutlass.select_(gt[0], score, bs[0])
    bk[0] = cutlass.select_(gt[0], v, bk[0])
    be[0] = cutlass.select_(gt[0], ev, be[0])


class FastRouterSm100:
    """SM100/SM103 tcgen05 router with SMEM bias cache, 256-bit stores, and CTA-aggregated atomics."""

    def __init__(
        self,
        dim: int = 512,
        experts: int = 256,
        top_k: int = 8,
        *,
        epi_wgs: int = 2,
        agg_rank: bool = True,
        pipe_agg: bool = True,
        wide_st: bool = True,
        sub_unroll: int = 1,
    ):
        if dim % BK != 0 or experts != 256 or top_k != 8:
            raise ValueError("FastRouterSm100 targets D%64==0, E=256, top_k=8")
        if epi_wgs not in (2, 4):
            raise ValueError("epi_wgs must be 2 or 4")
        self.D, self.E, self.K = dim, experts, top_k
        self.EP = experts
        self.chunks = dim // BK
        self.mma_tiler = (BM, self.EP, BK)
        self.epi_wgs = epi_wgs
        self.agg_rank = agg_rank
        self.pipe_agg = agg_rank and pipe_agg
        self.wide_st = wide_st
        self.n_sub = self.EP // EPI_N // self.epi_wgs
        self.sub_unroll = sub_unroll or self.n_sub
        self.nlist = self.epi_wgs - 1
        self.a_stages = 4 if epi_wgs == 2 else 2
        b_bytes = self.EP * BK * 2
        lists_bytes = self.nlist * BM * (3 * top_k + 1) * 4 + 16
        qbuf_bytes = EPI_N * 128 * self.epi_wgs * 4 + 16
        aux_bytes = (self.EP * 2 + 16) * 4  # sBias + sCnt
        self.b_stages = min(
            8,
            (
                SMEM_CAPACITY
                - _RESERVED
                - lists_bytes
                - qbuf_bytes
                - aux_bytes
                - self.a_stages * BM * BK * 2
            )
            // b_bytes,
        )
        if self.b_stages < 2:
            raise ValueError(f"Insufficient SMEM for epi_wgs={epi_wgs}: b_stages={self.b_stages}")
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
        num_ctas: cutlass.Int32,
        stream,
    ):
        D, E = self.D, self.E
        op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (BM, self.EP, 16),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_smem_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.BFloat16, self.a_stages
        )
        b_smem_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.BFloat16, self.b_stages
        )
        cta_layout_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id,))
        mX3 = cute.make_tensor(
            mX.iterator,
            cute.make_layout((tokens, D, heads), stride=(cute.assume(heads * D, divby=BK), 1, D)),
        )
        mW3 = cute.make_tensor(
            mW.iterator, cute.make_layout((E, D, 3 * heads), stride=(D, 1, E * D))
        )
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        a_tma_atom, a_tma_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op,
            mX3,
            cute.slice_(a_smem_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cta_layout_vmnk.shape,
        )
        b_tma_atom, b_tma_tensor = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op,
            mW3,
            cute.slice_(b_smem_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cta_layout_vmnk.shape,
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
            a_smem_layout,
            b_smem_layout,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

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
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
    ):
        E, K = self.E, self.K
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.a_stages * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, self.acc_stages * 2]
            tmem_holding_buffer: cutlass.Int32
            bias: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.EP], 16]
            ecnt: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.EP], 16]
            lists: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, self.nlist * BM * (3 * self.K + 1)],
                16,
            ]
            qbuf: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, EPI_N * 128 * self.epi_wgs],
                16,
            ]

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sBias = storage.bias.get_tensor(cute.make_layout(self.EP))
        sCnt = storage.ecnt.get_tensor(cute.make_layout(self.EP))
        sList = storage.lists.get_tensor(cute.make_layout(self.nlist * BM * (3 * K + 1)))
        sQ = storage.qbuf.get_tensor(
            cute.make_layout((EPI_N, 128 * self.epi_wgs), stride=(128 * self.epi_wgs, 1))
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=32 * (1 + len(self.epi_warps))
        )
        epilogue_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=32 * len(self.epi_warps)
        )
        list_full = pipeline.NamedBarrier(barrier_id=3, num_threads=128 * self.epi_wgs)
        list_empty = pipeline.NamedBarrier(barrier_id=4, num_threads=128 * self.epi_wgs)
        wg0_barrier = pipeline.NamedBarrier(barrier_id=5, num_threads=128)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buffer.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epi_warps[0],
        )
        cta_layout_vmnk = cute.make_layout((1, 1, 1, 1))
        a_bytes = cute.size_in_bytes(
            cutlass.BFloat16, cute.select(a_smem_layout, mode=[0, 1, 2])
        )
        b_bytes = cute.size_in_bytes(
            cutlass.BFloat16, cute.select(b_smem_layout, mode=[0, 1, 2])
        )
        a_producer, a_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=self.a_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=a_bytes,
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.b_mbar.data_ptr(),
            num_stages=self.b_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=b_bytes,
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=len(self.epi_warps)
            ),
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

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
        thr_mma = tiled_mma.get_slice(0)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
        pipeline_init_wait(cluster_shape_mn=(1, 1))

        num_tiles = heads * ((tokens + BM - 1) // BM)
        if warp_idx == self.tma_warp:
            gA = cute.local_tile(
                mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            gB = cute.local_tile(
                mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(thr_mma.partition_A(gA), 0, 3),
            )
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(thr_mma.partition_B(gB), 0, 3),
            )
            tile = bidx
            while tile < num_tiles:
                tb = tile // heads
                h = tile - tb * heads
                for c in cutlass.range(self.chunks, unroll=1):
                    ha = a_producer.acquire_and_advance()
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, tb, c, h)],
                        tAsA[(None, ha.index)],
                        tma_bar_ptr=ha.barrier,
                    )
                    for term in cutlass.range_constexpr(3):
                        hb = b_producer.acquire_and_advance()
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, 0, c, term * heads + h)],
                            tBsB[(None, hb.index)],
                            tma_bar_ptr=hb.barrier,
                        )
                tile += gdim
            a_producer.tail()
            b_producer.tail()
        elif warp_idx == self.mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            num_kb = cute.size(tCrA, mode=[2])
            tile = bidx
            while tile < num_tiles:
                acc_empty = acc_producer.acquire_and_advance()
                tCtAcc = tCtAcc_base[(None, None, None, acc_empty.index)]
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for _c in cutlass.range(self.chunks, unroll=1):
                    ha = a_consumer.wait_and_advance()
                    for _term in cutlass.range_constexpr(3):
                        hb = b_consumer.wait_and_advance()
                        for kb in cutlass.range_constexpr(num_kb):
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[(None, None, kb, ha.index)],
                                tCrB[(None, None, kb, hb.index)],
                                tCtAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        hb.release()
                    ha.release()
                acc_empty.commit()
                tile += gdim
            acc_producer.tail()
        elif warp_idx < self.mma_warp:
            wg = warp_idx // 4
            etidx = tidx % 128
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            t2r_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(EPI_N), tcgen05.Pack.NONE),
                cutlass.Float32,
            )
            tAcc0 = tCtAcc_base[((None, None), 0, 0, 0)]
            tiled_t2r = tcgen05.make_tmem_copy(
                t2r_atom, cute.flat_divide(tAcc0, (BM, EPI_N))[(None, None, 0, 0)]
            )
            thr_t2r = tiled_t2r.get_slice(etidx)
            tTR_rAcc = cute.make_rmem_tensor(
                thr_t2r.partition_D(cute.make_identity_tensor((BM, EPI_N))).shape,
                cutlass.Float32,
            )
            bk = cute.make_rmem_tensor((K,), cutlass.Int32)
            be = cute.make_rmem_tensor((K,), cutlass.Int32)
            bs = cute.make_rmem_tensor((K,), cutlass.Float32)
            sL = cute.make_tensor(
                sList.iterator,
                cute.make_layout(
                    (BM, 3 * K, self.nlist),
                    stride=(3 * K + 1, 1, BM * (3 * K + 1)),
                ),
            )
            pend_rk = cute.make_rmem_tensor((K,), cutlass.Int32)
            pend_e = cute.make_rmem_tensor((K,), cutlass.Int32)
            pend_base = cute.make_rmem_tensor((2,), cutlass.Int32)
            pend_base[0] = cutlass.Int32(0)
            pend_base[1] = cutlass.Int32(0)
            pend_row = cute.make_rmem_tensor((1,), cutlass.Int64)
            pend_row[0] = cutlass.Int64(-1)
            has_prev = cute.make_rmem_tensor((1,), cutlass.Int32)
            has_prev[0] = cutlass.Int32(0)
            prev_h = cutlass.Int32(-1)
            idx_base = mIdx.iterator.toint()
            prob_base = mProb.iterator.toint()
            rank_base = mRank.iterator.toint()
            n_sub = self.n_sub
            tile = bidx
            while tile < num_tiles:
                tb = tile // heads
                h = tile - tb * heads
                hE = h * E
                if h != prev_h:
                    if tidx < self.EP:
                        sBias[tidx] = mBias[hE + tidx]
                    epilogue_barrier.arrive_and_wait()
                    prev_h = h
                acc_full = acc_consumer.wait_and_advance()
                tAcc = tCtAcc_base[((None, None), 0, 0, acc_full.index)]
                tTR_tAcc = thr_t2r.partition_S(cute.flat_divide(tAcc, (BM, EPI_N)))
                for k in cutlass.range_constexpr(K):
                    bk[k] = cutlass.Int32(_I32_MIN)
                    be[k] = cutlass.Int32(1 << 30)
                    bs[k] = cutlass.Float32(0.0)
                for si in cutlass.range(n_sub, unroll=self.sub_unroll):
                    s = si * self.epi_wgs + wg
                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, s)], tTR_rAcc)
                    cute.arch.fence_view_async_tmem_load()
                    if si == n_sub - 1:
                        with cute.arch.elect_one():
                            acc_full.release()
                    col0 = s * EPI_N
                    if si == 0:
                        for j in cutlass.range_constexpr(EPI_N):
                            col = col0 + j
                            score = _score(tTR_rAcc[j])
                            v = _key(score, sBias[col])
                            _insert(bk, be, bs, v, col, score, K, False)
                    else:
                        thr = bk[K - 1]
                        mask = cutlass.Int32(0)
                        for j in cutlass.range_constexpr(EPI_N):
                            score = _score(tTR_rAcc[j])
                            v = _key(score, sBias[col0 + j])
                            sQ[j, tidx] = _f32_bits(score)
                            mask = mask | cutlass.select_(
                                v > thr,
                                cutlass.Int32(1 << j if j < 31 else _I32_MIN),
                                cutlass.Int32(0),
                            )
                        low = cutlass.Int32(0)
                        jj = cutlass.Int32(0)
                        vq = cutlass.Int32(_I32_MIN)
                        while cute.arch.vote_any_sync(mask != 0):
                            low = mask & (cutlass.Int32(0) - mask)
                            mask = mask ^ low
                            jj = cute.arch.popc(low - 1) & (EPI_N - 1)
                            score = _bits_f32(sQ[jj, tidx])
                            vq = cutlass.select_(
                                low != 0, _key(score, sBias[col0 + jj]), cutlass.Int32(_I32_MIN)
                            )
                            _insert(bk, be, bs, vq, col0 + jj, score, K, False)
                if wg > 0:
                    for k in cutlass.range_constexpr(K):
                        sL[etidx, k, wg - 1] = bk[k]
                        sL[etidx, K + k, wg - 1] = be[k]
                        sL[etidx, 2 * K + k, wg - 1] = _f32_bits(bs[k])
                    list_full.arrive()
                    list_empty.arrive_and_wait()
                else:
                    list_full.arrive_and_wait()
                    for w in cutlass.range_constexpr(self.epi_wgs - 1):
                        for k in cutlass.range_constexpr(K):
                            _insert(
                                bk,
                                be,
                                bs,
                                sL[etidx, k, w],
                                sL[etidx, K + k, w],
                                _bits_f32(sL[etidx, 2 * K + k, w]),
                                K,
                                True,
                            )
                    list_empty.arrive()
                t = tb * BM + etidx
                if wg == 0:
                    if cutlass.const_expr(self.pipe_agg):
                        # 1) Drain previous tile's async global atomics (already returned behind this tile's epilogue).
                        if has_prev[0] != 0:
                            sCnt[etidx] = pend_base[0]
                            sCnt[etidx + 128] = pend_base[1]
                            wg0_barrier.arrive_and_wait()
                            if pend_row[0] >= 0:
                                _st_v8_i32_noalloc(
                                    rank_base + pend_row[0] * (K * 4),
                                    tuple(pend_rk[k] + sCnt[pend_e[k]] for k in range(K)),
                                    wide=self.wide_st,
                                )
                            wg0_barrier.arrive_and_wait()
                        # 2) Current tile: SMEM histogram -> fire 256 non-blocking global atomics -> store mIdx/mProb.
                        sCnt[etidx] = cutlass.Int32(0)
                        sCnt[etidx + 128] = cutlass.Int32(0)
                        wg0_barrier.arrive_and_wait()
                        if t < tokens:
                            for k in cutlass.range_constexpr(K):
                                pend_e[k] = be[k]
                                pend_rk[k] = cute.arch.atomic_add(
                                    sCnt.iterator + be[k],
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                        wg0_barrier.arrive_and_wait()
                        n0 = sCnt[etidx]
                        if n0 > 0:
                            pend_base[0] = cute.arch.atomic_add(
                                mCnt.iterator + (hE + etidx), n0, sem="relaxed", scope="gpu"
                            )
                        n1 = sCnt[etidx + 128]
                        if n1 > 0:
                            pend_base[1] = cute.arch.atomic_add(
                                mCnt.iterator + (hE + etidx + 128),
                                n1,
                                sem="relaxed",
                                scope="gpu",
                            )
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
                                tuple(_div_full(bs[k], denom) * route_scale for k in range(K)),
                                wide=self.wide_st,
                            )
                            pend_row[0] = row
                        else:
                            pend_row[0] = cutlass.Int64(-1)
                        has_prev[0] = cutlass.Int32(1)
                    elif cutlass.const_expr(self.agg_rank):
                        sCnt[etidx] = cutlass.Int32(0)
                        sCnt[etidx + 128] = cutlass.Int32(0)
                        wg0_barrier.arrive_and_wait()
                        if t < tokens:
                            for k in cutlass.range_constexpr(K):
                                pend_rk[k] = cute.arch.atomic_add(
                                    sCnt.iterator + be[k],
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                        wg0_barrier.arrive_and_wait()
                        n0 = sCnt[etidx]
                        if n0 > 0:
                            sCnt[etidx] = cute.arch.atomic_add(
                                mCnt.iterator + (hE + etidx), n0, sem="relaxed", scope="gpu"
                            )
                        n1 = sCnt[etidx + 128]
                        if n1 > 0:
                            sCnt[etidx + 128] = cute.arch.atomic_add(
                                mCnt.iterator + (hE + etidx + 128),
                                n1,
                                sem="relaxed",
                                scope="gpu",
                            )
                        wg0_barrier.arrive_and_wait()
                        if t < tokens:
                            total = bs[0]
                            for k in cutlass.range_constexpr(1, K):
                                total = total + bs[k]
                            denom = cute.arch.fmax(total, norm_eps)
                            byte_off = (cutlass.Int64(t) * heads + h) * (K * 4)
                            _st_v8_i32_noalloc(
                                idx_base + byte_off,
                                tuple(be[k] for k in range(K)),
                                wide=self.wide_st,
                            )
                            _st_v8_f32_noalloc(
                                prob_base + byte_off,
                                tuple(_div_full(bs[k], denom) * route_scale for k in range(K)),
                                wide=self.wide_st,
                            )
                            _st_v8_i32_noalloc(
                                rank_base + byte_off,
                                tuple(pend_rk[k] + sCnt[be[k]] for k in range(K)),
                                wide=self.wide_st,
                            )
                    else:
                        if pend_row[0] >= 0:
                            _st_v8_i32_noalloc(
                                rank_base + pend_row[0] * (K * 4),
                                tuple(pend_rk[k] for k in range(K)),
                                wide=self.wide_st,
                            )
                        pend_row[0] = cutlass.Int64(-1)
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
                                tuple(_div_full(bs[k], denom) * route_scale for k in range(K)),
                                wide=self.wide_st,
                            )
                            for k in cutlass.range_constexpr(K):
                                pend_rk[k] = cute.arch.atomic_add(
                                    mCnt.iterator + (hE + be[k]),
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="gpu",
                                )
                            pend_row[0] = row
                tile += gdim
            if cutlass.const_expr(self.pipe_agg):
                if wg == 0 and has_prev[0] != 0:
                    sCnt[etidx] = pend_base[0]
                    sCnt[etidx + 128] = pend_base[1]
                    wg0_barrier.arrive_and_wait()
                    if pend_row[0] >= 0:
                        _st_v8_i32_noalloc(
                            rank_base + pend_row[0] * (K * 4),
                            tuple(pend_rk[k] + sCnt[pend_e[k]] for k in range(K)),
                            wide=self.wide_st,
                        )
            elif cutlass.const_expr(not self.agg_rank):
                if wg == 0 and pend_row[0] >= 0:
                    _st_v8_i32_noalloc(
                        rank_base + pend_row[0] * (K * 4),
                        tuple(pend_rk[k] for k in range(K)),
                        wide=self.wide_st,
                    )
            epilogue_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


class FastRouter2CtaSm100:
    """2-CTA (cluster=(2,1,1), 256x256x16 tcgen05) SM100/SM103 router halving weight TMA & SMEM traffic."""

    def __init__(
        self,
        dim: int = 512,
        experts: int = 256,
        top_k: int = 8,
        *,
        epi_wgs: int = 2,
        agg_rank: bool = True,
        pipe_agg: bool = True,
        wide_st: bool = True,
        sub_unroll: int = 1,
        sched: str = "head_blocks",
    ):
        if dim % BK != 0 or experts != 256 or top_k != 8:
            raise ValueError("FastRouter2CtaSm100 targets D%64==0, E=256, top_k=8")
        if epi_wgs != 2:
            raise ValueError("FastRouter2CtaSm100 expects epi_wgs=2")
        if sched not in ("interleaved", "head_blocks"):
            raise ValueError(f"Unknown sched: {sched}")
        self.D, self.E, self.K = dim, experts, top_k
        self.EP = experts
        self.chunks = dim // BK
        self.mma_tiler = (2 * BM, self.EP, BK)
        self.epi_wgs = epi_wgs
        self.agg_rank = agg_rank
        self.pipe_agg = agg_rank and pipe_agg
        self.wide_st = wide_st
        self.sched = sched
        self.n_sub = self.EP // EPI_N // self.epi_wgs
        self.sub_unroll = sub_unroll or self.n_sub
        self.nlist = self.epi_wgs - 1
        self.a_stages = 4
        b_bytes = (self.EP // 2) * BK * 2  # Half the weight tile per CTA (16 KiB vs 32 KiB).
        lists_bytes = self.nlist * BM * (3 * top_k + 1) * 4 + 16
        qbuf_bytes = EPI_N * 128 * self.epi_wgs * 4 + 16
        aux_bytes = (self.EP * 2 + 16) * 4
        self.b_stages = min(
            8,
            (
                SMEM_CAPACITY
                - _RESERVED
                - lists_bytes
                - qbuf_bytes
                - aux_bytes
                - self.a_stages * BM * BK * 2
            )
            // b_bytes,
        )
        if self.b_stages < 4:
            raise ValueError(f"Insufficient SMEM for 2-CTA router: b_stages={self.b_stages}")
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
        cta_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id,))
        mX3 = cute.make_tensor(
            mX.iterator,
            cute.make_layout((tokens, D, heads), stride=(cute.assume(heads * D, divby=BK), 1, D)),
        )
        mW3 = cute.make_tensor(
            mW.iterator, cute.make_layout((E, D, 3 * heads), stride=(D, 1, E * D))
        )
        slab_a = cute.make_composed_layout(
            a_smem_layout.inner, 0, cute.make_layout((BM, BK), stride=(BK, 1))
        )
        slab_b = cute.make_composed_layout(
            b_smem_layout.inner, 0, cute.make_layout((self.EP // 2, BK), stride=(BK, 1))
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

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.a_stages * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, self.acc_stages * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buffer: cutlass.Int32
            bias: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.EP], 16]
            ecnt: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, self.EP], 16]
            lists: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, self.nlist * BM * (3 * self.K + 1)],
                16,
            ]
            qbuf: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, EPI_N * 128 * self.epi_wgs],
                16,
            ]

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sBias = storage.bias.get_tensor(cute.make_layout(self.EP))
        sCnt = storage.ecnt.get_tensor(cute.make_layout(self.EP))
        sList = storage.lists.get_tensor(cute.make_layout(self.nlist * BM * (3 * K + 1)))
        sQ = storage.qbuf.get_tensor(
            cute.make_layout((EPI_N, 128 * self.epi_wgs), stride=(128 * self.epi_wgs, 1))
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=32 * (1 + len(self.epi_warps))
        )
        epilogue_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=32 * len(self.epi_warps)
        )
        list_full = pipeline.NamedBarrier(barrier_id=3, num_threads=128 * self.epi_wgs)
        list_empty = pipeline.NamedBarrier(barrier_id=4, num_threads=128 * self.epi_wgs)
        wg0_barrier = pipeline.NamedBarrier(barrier_id=5, num_threads=128)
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
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=2 * len(self.epi_warps)
            ),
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
                    (self.EP // 2, BK, self.b_stages), stride=(BK, 1, (self.EP // 2) * BK)
                ),
            ),
            0,
            2,
        )
        pipeline_init_wait(cluster_shape_mn=(2, 1))

        tile_pairs = (tokens + 2 * BM - 1) // (2 * BM)
        num_units = heads * tile_pairs
        if cutlass.const_expr(self.sched == "head_blocks"):
            base_u = num_units // num_clusters
            rem_u = num_units - base_u * num_clusters
            u_start = cluster_id * base_u + cutlass.min(cluster_id, rem_u)
            u_end = u_start + base_u + cutlass.select_(
                cluster_id < rem_u, cutlass.Int32(1), cutlass.Int32(0)
            )
            u_step = cutlass.Int32(1)
        else:
            u_start = cluster_id
            u_end = num_units
            u_step = num_clusters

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
                if cutlass.const_expr(self.sched == "interleaved"):
                    tp = u // heads
                    h = u - tp * heads
                else:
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
                u += u_step
            a_producer.tail()
            b_producer.tail()
        elif warp_idx == self.mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            num_kb = cute.size(tCrA, mode=[2])
            if is_leader:
                u = u_start
                while u < u_end:
                    acc_empty = acc_producer.acquire_and_advance()
                    tCtAcc = tCtAcc_base[(None, None, None, acc_empty.index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _c in cutlass.range(self.chunks, unroll=1):
                        ha = a_consumer.wait_and_advance()
                        for _term in cutlass.range_constexpr(3):
                            hb = b_consumer.wait_and_advance()
                            for kb in cutlass.range_constexpr(num_kb):
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc,
                                    tCrA[(None, None, kb, ha.index)],
                                    tCrB[(None, None, kb, hb.index)],
                                    tCtAcc,
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            hb.release()
                        ha.release()
                    acc_empty.commit()
                    u += u_step
            acc_producer.tail()
        elif warp_idx < self.mma_warp:
            wg = warp_idx // 4
            etidx = tidx % 128
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            t2r_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(EPI_N), tcgen05.Pack.NONE),
                cutlass.Float32,
            )
            tAcc0 = tCtAcc_base[((None, None), 0, 0, 0)]
            tiled_t2r = tcgen05.make_tmem_copy(
                t2r_atom, cute.flat_divide(tAcc0, (BM, EPI_N))[(None, None, 0, 0)]
            )
            thr_t2r = tiled_t2r.get_slice(etidx)
            tTR_rAcc = cute.make_rmem_tensor(
                thr_t2r.partition_D(cute.make_identity_tensor((BM, EPI_N))).shape,
                cutlass.Float32,
            )
            bk = cute.make_rmem_tensor((K,), cutlass.Int32)
            be = cute.make_rmem_tensor((K,), cutlass.Int32)
            bs = cute.make_rmem_tensor((K,), cutlass.Float32)
            sL = cute.make_tensor(
                sList.iterator,
                cute.make_layout(
                    (BM, 3 * K, self.nlist),
                    stride=(3 * K + 1, 1, BM * (3 * K + 1)),
                ),
            )
            pend_rk = cute.make_rmem_tensor((K,), cutlass.Int32)
            pend_e = cute.make_rmem_tensor((K,), cutlass.Int32)
            pend_base = cute.make_rmem_tensor((2,), cutlass.Int32)
            pend_base[0] = cutlass.Int32(0)
            pend_base[1] = cutlass.Int32(0)
            pend_row = cute.make_rmem_tensor((1,), cutlass.Int64)
            pend_row[0] = cutlass.Int64(-1)
            has_prev = cute.make_rmem_tensor((1,), cutlass.Int32)
            has_prev[0] = cutlass.Int32(0)
            prev_h = cutlass.Int32(-1)
            idx_base = mIdx.iterator.toint()
            prob_base = mProb.iterator.toint()
            rank_base = mRank.iterator.toint()
            n_sub = self.n_sub
            u = u_start
            while u < u_end:
                if cutlass.const_expr(self.sched == "interleaved"):
                    tp = u // heads
                    h = u - tp * heads
                else:
                    h = u // tile_pairs
                    tp = u - h * tile_pairs
                hE = h * E
                my_tb = 2 * tp + v
                if h != prev_h:
                    if tidx < self.EP:
                        sBias[tidx] = mBias[hE + tidx]
                    epilogue_barrier.arrive_and_wait()
                    prev_h = h
                acc_full = acc_consumer.wait_and_advance()
                tAcc = tCtAcc_base[((None, None), 0, 0, acc_full.index)]
                tTR_tAcc = thr_t2r.partition_S(cute.flat_divide(tAcc, (BM, EPI_N)))
                for k in cutlass.range_constexpr(K):
                    bk[k] = cutlass.Int32(_I32_MIN)
                    be[k] = cutlass.Int32(1 << 30)
                    bs[k] = cutlass.Float32(0.0)
                for si in cutlass.range(n_sub, unroll=self.sub_unroll):
                    s = si * self.epi_wgs + wg
                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, s)], tTR_rAcc)
                    cute.arch.fence_view_async_tmem_load()
                    if si == n_sub - 1:
                        with cute.arch.elect_one():
                            acc_full.release()
                    col0 = s * EPI_N
                    if si == 0:
                        for j in cutlass.range_constexpr(EPI_N):
                            col = col0 + j
                            score = _score(tTR_rAcc[j])
                            vkey = _key(score, sBias[col])
                            if cutlass.const_expr(j < K):
                                _insert_tri(bk, be, bs, vkey, col, score, j)
                            else:
                                _insert(bk, be, bs, vkey, col, score, K, False)
                    else:
                        thr = bk[K - 1]
                        mask = cutlass.Int32(0)
                        for j in cutlass.range_constexpr(EPI_N):
                            score = _score(tTR_rAcc[j])
                            vkey = _key(score, sBias[col0 + j])
                            sQ[j, tidx] = _f32_bits(score)
                            mask = mask | cutlass.select_(
                                vkey > thr,
                                cutlass.Int32(1 << j if j < 31 else _I32_MIN),
                                cutlass.Int32(0),
                            )
                        low = cutlass.Int32(0)
                        jj = cutlass.Int32(0)
                        vq = cutlass.Int32(_I32_MIN)
                        while cute.arch.vote_any_sync(mask != 0):
                            low = mask & (cutlass.Int32(0) - mask)
                            mask = mask ^ low
                            jj = cute.arch.popc(low - 1) & (EPI_N - 1)
                            score = _bits_f32(sQ[jj, tidx])
                            vq = cutlass.select_(
                                low != 0, _key(score, sBias[col0 + jj]), cutlass.Int32(_I32_MIN)
                            )
                            _insert(bk, be, bs, vq, col0 + jj, score, K, False)
                if wg > 0:
                    for k in cutlass.range_constexpr(K):
                        sL[etidx, k, wg - 1] = bk[k]
                        sL[etidx, K + k, wg - 1] = be[k]
                        sL[etidx, 2 * K + k, wg - 1] = _f32_bits(bs[k])
                    list_full.arrive()
                    list_empty.arrive_and_wait()
                else:
                    if cutlass.const_expr(self.pipe_agg):
                        if has_prev[0] != 0:
                            sCnt[etidx] = pend_base[0]
                            sCnt[etidx + 128] = pend_base[1]
                            wg0_barrier.arrive_and_wait()
                            if pend_row[0] >= 0:
                                _st_v8_i32_noalloc(
                                    rank_base + pend_row[0] * (K * 4),
                                    tuple(pend_rk[k] + sCnt[pend_e[k]] for k in range(K)),
                                    wide=self.wide_st,
                                )
                            wg0_barrier.arrive_and_wait()
                        sCnt[etidx] = cutlass.Int32(0)
                        sCnt[etidx + 128] = cutlass.Int32(0)
                        wg0_barrier.arrive_and_wait()
                    list_full.arrive_and_wait()
                    for w in cutlass.range_constexpr(self.epi_wgs - 1):
                        for k in cutlass.range_constexpr(K):
                            _insert(
                                bk,
                                be,
                                bs,
                                sL[etidx, k, w],
                                sL[etidx, K + k, w],
                                _bits_f32(sL[etidx, 2 * K + k, w]),
                                K,
                                True,
                            )
                    list_empty.arrive()
                t = my_tb * BM + etidx
                if wg == 0:
                    if cutlass.const_expr(self.pipe_agg):
                        if t < tokens:
                            for k in cutlass.range_constexpr(K):
                                pend_e[k] = be[k]
                                pend_rk[k] = cute.arch.atomic_add(
                                    sCnt.iterator + be[k],
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                        wg0_barrier.arrive_and_wait()
                        n0 = sCnt[etidx]
                        if n0 > 0:
                            pend_base[0] = cute.arch.atomic_add(
                                mCnt.iterator + (hE + etidx), n0, sem="relaxed", scope="gpu"
                            )
                        n1 = sCnt[etidx + 128]
                        if n1 > 0:
                            pend_base[1] = cute.arch.atomic_add(
                                mCnt.iterator + (hE + etidx + 128),
                                n1,
                                sem="relaxed",
                                scope="gpu",
                            )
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
                                tuple(_div_full(bs[k], denom) * route_scale for k in range(K)),
                                wide=self.wide_st,
                            )
                            pend_row[0] = row
                        else:
                            pend_row[0] = cutlass.Int64(-1)
                        has_prev[0] = cutlass.Int32(1)
                    else:
                        sCnt[etidx] = cutlass.Int32(0)
                        sCnt[etidx + 128] = cutlass.Int32(0)
                        wg0_barrier.arrive_and_wait()
                        if t < tokens:
                            for k in cutlass.range_constexpr(K):
                                pend_rk[k] = cute.arch.atomic_add(
                                    sCnt.iterator + be[k],
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                        wg0_barrier.arrive_and_wait()
                        n0 = sCnt[etidx]
                        if n0 > 0:
                            sCnt[etidx] = cute.arch.atomic_add(
                                mCnt.iterator + (hE + etidx), n0, sem="relaxed", scope="gpu"
                            )
                        n1 = sCnt[etidx + 128]
                        if n1 > 0:
                            sCnt[etidx + 128] = cute.arch.atomic_add(
                                mCnt.iterator + (hE + etidx + 128),
                                n1,
                                sem="relaxed",
                                scope="gpu",
                            )
                        wg0_barrier.arrive_and_wait()
                        if t < tokens:
                            total = bs[0]
                            for k in cutlass.range_constexpr(1, K):
                                total = total + bs[k]
                            denom = cute.arch.fmax(total, norm_eps)
                            byte_off = (cutlass.Int64(t) * heads + h) * (K * 4)
                            _st_v8_i32_noalloc(
                                idx_base + byte_off,
                                tuple(be[k] for k in range(K)),
                                wide=self.wide_st,
                            )
                            _st_v8_f32_noalloc(
                                prob_base + byte_off,
                                tuple(_div_full(bs[k], denom) * route_scale for k in range(K)),
                                wide=self.wide_st,
                            )
                            _st_v8_i32_noalloc(
                                rank_base + byte_off,
                                tuple(pend_rk[k] + sCnt[be[k]] for k in range(K)),
                                wide=self.wide_st,
                            )
                u += u_step
            if cutlass.const_expr(self.pipe_agg):
                if wg == 0 and has_prev[0] != 0:
                    sCnt[etidx] = pend_base[0]
                    sCnt[etidx + 128] = pend_base[1]
                    wg0_barrier.arrive_and_wait()
                    if pend_row[0] >= 0:
                        _st_v8_i32_noalloc(
                            rank_base + pend_row[0] * (K * 4),
                            tuple(pend_rk[k] + sCnt[pend_e[k]] for k in range(K)),
                            wide=self.wide_st,
                        )
            epilogue_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


class FastRouter2CtaTileParSm100:
    """Tile-parallel 2-CTA (cluster=(2,1,1), 256x256x16 tcgen05) SM100/SM103 router.

    Decouples the two epilogue warpgroups onto independent double-buffered tiles:
    ``wg 0`` owns even tiles (``acc0``) and ``wg 1`` owns odd tiles (``acc1``) via
    two independent 1-stage ``PipelineUmmaAsync`` pipelines and private per-WG
    ``sBias``/``sCnt`` SMEM + named barriers. Eliminates ``sList`` SMEM (-12.8 KiB),
    ``list_full``/``list_empty`` cross-WG barriers, 8-way ``lex=True`` merge, and
    ``wg 1`` idle wait while halving unconditional ``s == 0`` insertions per token
    and preserving exact 0-bit-diff arithmetic (``torch.equal`` on ``idx``/``probs``).
    """

    def __init__(
        self,
        dim: int = 512,
        experts: int = 256,
        top_k: int = 8,
        *,
        epi_wgs: int = 2,
        agg_rank: bool = True,
        pipe_agg: bool = True,
        wide_st: bool = True,
        sched: str = "head_blocks",
        terms: int = 3,
        fast_sigmoid: bool = False,
        safe_bias: bool = False,
    ):
        if dim % BK != 0 or experts != 256 or top_k != 8:
            raise ValueError("FastRouter2CtaTileParSm100 targets D%64==0, E=256, top_k=8")
        if epi_wgs != 2:
            raise ValueError("FastRouter2CtaTileParSm100 expects epi_wgs=2")
        if not agg_rank:
            raise ValueError("FastRouter2CtaTileParSm100 requires agg_rank=True")
        if sched not in ("interleaved", "head_blocks"):
            raise ValueError(f"Unknown sched: {sched}")
        if terms not in (2, 3):
            raise ValueError(f"terms must be 2 or 3, got {terms}")
        self.D, self.E, self.K = dim, experts, top_k
        self.EP = experts
        self.chunks = dim // BK
        self.mma_tiler = (2 * BM, self.EP, BK)
        self.epi_wgs = 2
        self.agg_rank = agg_rank
        self.pipe_agg = agg_rank and pipe_agg
        self.wide_st = wide_st
        self.sched = sched
        self.terms = terms
        self.fast_sigmoid = fast_sigmoid
        self.safe_bias = bool(safe_bias)
        self.n_sub = self.EP // EPI_N  # 8 sub-tiles per WG (each WG owns full 256 cols)
        self.a_stages = 4
        b_bytes = (self.EP // 2) * BK * 2
        qbuf_bytes = EPI_N * 128 * self.epi_wgs * 4 + 16
        # 2x sBias + (4x sCnt when double-buffered pipe_agg else 2x sCnt) + per-WG NaN flags
        n_scnt = 4 if self.pipe_agg else 2
        aux_bytes = (self.EP * (2 + n_scnt) + 64) * 4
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
            raise ValueError(f"Insufficient SMEM for tile-par router: b_stages={self.b_stages}")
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
        cta_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id,))
        mX3 = cute.make_tensor(
            mX.iterator,
            cute.make_layout((tokens, D, heads), stride=(cute.assume(heads * D, divby=BK), 1, D)),
        )
        mW3 = cute.make_tensor(
            mW.iterator, cute.make_layout((E, D, 3 * heads), stride=(D, 1, E * D))
        )
        slab_a = cute.make_composed_layout(
            a_smem_layout.inner, 0, cute.make_layout((BM, BK), stride=(BK, 1))
        )
        slab_b = cute.make_composed_layout(
            b_smem_layout.inner, 0, cute.make_layout((self.EP // 2, BK), stride=(BK, 1))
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
        """Direct Float32-key top-8 selection (0-bit identical to _key for non-NaN biases)."""
        K = self.K
        sig_fast = _tanh_half if self.fast_sigmoid else _score
        for k in cutlass.range_constexpr(K):
            bk_f[k] = neg_inf
            be[k] = cutlass.Int32(1 << 30)
            bs[k] = cutlass.Float32(0.0)
        # s == 0 (columns 0..31): seed 0..15, filter 16..31
        cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, 0)], tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        if cutlass.const_expr(self.fast_sigmoid):
            for j in cutlass.range_constexpr(0, 16, 2):
                s0, s1, v0, v1 = _tanh_half_add_x2(
                    tTR_rAcc[j], tTR_rAcc[j + 1], sBias_wg[j], sBias_wg[j + 1]
                )
                if cutlass.const_expr(j < K):
                    _insert_tri_f32(bk_f, be, bs, v0, j, s0, j, neg_inf)
                    _insert_tri_f32(bk_f, be, bs, v1, j + 1, s1, j + 1, neg_inf)
                else:
                    _insert_f32(bk_f, be, bs, v0, j, s0, K)
                    _insert_f32(bk_f, be, bs, v1, j + 1, s1, K)
        else:
            for j in cutlass.range_constexpr(0, 16, 2):
                s0 = sig_fast(tTR_rAcc[j])
                v0 = s0 + sBias_wg[j]
                s1 = sig_fast(tTR_rAcc[j + 1])
                v1 = s1 + sBias_wg[j + 1]
                if cutlass.const_expr(j < K):
                    _insert_tri_f32(bk_f, be, bs, v0, j, s0, j, neg_inf)
                    _insert_tri_f32(bk_f, be, bs, v1, j + 1, s1, j + 1, neg_inf)
                else:
                    _insert_f32(bk_f, be, bs, v0, j, s0, K)
                    _insert_f32(bk_f, be, bs, v1, j + 1, s1, K)
        # Initialize sQ[0, tidx] so inactive lanes (low==0 -> popc(-1)&31==0) never read uninit SMEM.
        sQ[0, tidx] = cutlass.Int32(0)
        thr0_f = bk_f[K - 1]
        m2_0 = cutlass.Int32(0)
        m3_0 = cutlass.Int32(0)
        if cutlass.const_expr(self.fast_sigmoid):
            for j in cutlass.range_constexpr(16, EPI_N, 2):
                s0, s1, v0, v1 = _tanh_half_add_x2(
                    tTR_rAcc[j], tTR_rAcc[j + 1], sBias_wg[j], sBias_wg[j + 1]
                )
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
        else:
            for j in cutlass.range_constexpr(16, EPI_N, 2):
                s0 = sig_fast(tTR_rAcc[j])
                v0 = s0 + sBias_wg[j]
                s1 = sig_fast(tTR_rAcc[j + 1])
                v1 = s1 + sBias_wg[j + 1]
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
                _insert_f32(bk_f, be, bs, vq_f, jj_cur, sc_cur, K)
                low_cur = low_nxt
                jj_cur = jj_nxt
                sc_cur = sc_nxt
                bi_cur = bi_nxt
            vq_f = cutlass.select_(low_cur != 0, sc_cur + bi_cur, neg_inf)
            _insert_f32(bk_f, be, bs, vq_f, jj_cur, sc_cur, K)

        # s = 1..7 (columns 32..255)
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
            if cutlass.const_expr(self.fast_sigmoid):
                for j in cutlass.range_constexpr(0, EPI_N, 2):
                    s0, s1, v0, v1 = _tanh_half_add_x2(
                        tTR_rAcc[j],
                        tTR_rAcc[j + 1],
                        sBias_wg[col0 + j],
                        sBias_wg[col0 + j + 1],
                    )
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
            else:
                for j in cutlass.range_constexpr(0, EPI_N, 2):
                    s0 = sig_fast(tTR_rAcc[j])
                    v0 = s0 + sBias_wg[col0 + j]
                    s1 = sig_fast(tTR_rAcc[j + 1])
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
                    _insert_f32(bk_f, be, bs, vq_f, col0 + jj_cur, sc_cur, K)
                    low_cur = low_nxt
                    jj_cur = jj_nxt
                    sc_cur = sc_nxt
                    bi_cur = bi_nxt
                vq_f = cutlass.select_(low_cur != 0, sc_cur + bi_cur, neg_inf)
                _insert_f32(bk_f, be, bs, vq_f, col0 + jj_cur, sc_cur, K)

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

        scnt_len = self.EP * (2 if self.pipe_agg else 1)

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.a_stages * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
            acc0_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            acc1_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buffer: cutlass.Int32
            bias0: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.EP], 16]
            bias1: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.EP], 16]
            ecnt0: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, scnt_len], 16]
            ecnt1: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, scnt_len], 16]
            nan0: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            nan1: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            qbuf: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, EPI_N * 128 * self.epi_wgs],
                16,
            ]

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sBias0 = storage.bias0.get_tensor(cute.make_layout(self.EP))
        sBias1 = storage.bias1.get_tensor(cute.make_layout(self.EP))
        sCnt0 = storage.ecnt0.get_tensor(cute.make_layout(scnt_len))
        sCnt1 = storage.ecnt1.get_tensor(cute.make_layout(scnt_len))
        sNan0 = storage.nan0.get_tensor(cute.make_layout(4))
        sNan1 = storage.nan1.get_tensor(cute.make_layout(4))
        sQ = storage.qbuf.get_tensor(
            cute.make_layout((EPI_N, 128 * self.epi_wgs), stride=(128 * self.epi_wgs, 1))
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
                    (self.EP // 2, BK, self.b_stages), stride=(BK, 1, (self.EP // 2) * BK)
                ),
            ),
            0,
            2,
        )
        pipeline_init_wait(cluster_shape_mn=(2, 1))

        tile_pairs = (tokens + 2 * BM - 1) // (2 * BM)
        num_units = heads * tile_pairs
        if cutlass.const_expr(self.sched == "head_blocks"):
            base_u = num_units // num_clusters
            rem_u = num_units - base_u * num_clusters
            u_start = cluster_id * base_u + cutlass.min(cluster_id, rem_u)
            u_end = u_start + base_u + cutlass.select_(
                cluster_id < rem_u, cutlass.Int32(1), cutlass.Int32(0)
            )
            u_step = cutlass.Int32(1)
        else:
            u_start = cluster_id
            u_end = num_units
            u_step = num_clusters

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
                if cutlass.const_expr(self.sched == "interleaved"):
                    tp = u // heads
                    h = u - tp * heads
                else:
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
                    for term in cutlass.range_constexpr(self.terms):
                        hb = b_producer.acquire_and_advance()
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, v, c, term * heads + h)],
                            tBsB[(None, hb.index)],
                            tma_bar_ptr=hb.barrier,
                        )
                u += u_step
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
                u_step2 = u_step + u_step
                while u + u_step < u_end:
                    h0 = acc0_producer.acquire_and_advance()
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _c in cutlass.range(self.chunks, unroll=1):
                        ha = a_consumer.wait_and_advance()
                        for _term in cutlass.range_constexpr(self.terms):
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
                        for _term in cutlass.range_constexpr(self.terms):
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
                    u += u_step2
                if u < u_end:
                    h0 = acc0_producer.acquire_and_advance()
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _c in cutlass.range(self.chunks, unroll=1):
                        ha = a_consumer.wait_and_advance()
                        for _term in cutlass.range_constexpr(self.terms):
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
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            t2r_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(EPI_N), tcgen05.Pack.NONE),
                cutlass.Float32,
            )
            tAcc0 = tCtAcc_base[((None, None), 0, 0, 0)]
            tAcc1 = tCtAcc_base[((None, None), 0, 0, 1)]
            tiled_t2r = tcgen05.make_tmem_copy(
                t2r_atom, cute.flat_divide(tAcc0, (BM, EPI_N))[(None, None, 0, 0)]
            )
            thr_t2r = tiled_t2r.get_slice(etidx)
            tTR_rAcc = cute.make_rmem_tensor(
                thr_t2r.partition_D(cute.make_identity_tensor((BM, EPI_N))).shape,
                cutlass.Float32,
            )
            if cutlass.const_expr(not self.safe_bias):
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
            u_step2 = u_step + u_step
            sig_fast = _tanh_half if self.fast_sigmoid else _score
            sig_slow = _tanh_score if self.fast_sigmoid else _score
            neg_inf = cutlass.Float32(float("-inf"))

            for wg_const in cutlass.range_constexpr(2):
                if wg == wg_const:
                    acc_cons = acc0_consumer if wg_const == 0 else acc1_consumer
                    tAcc_slot = tAcc0 if wg_const == 0 else tAcc1
                    sBias_wg = sBias0 if wg_const == 0 else sBias1
                    sCnt_wg = sCnt0 if wg_const == 0 else sCnt1
                    sNan_wg = sNan0 if wg_const == 0 else sNan1
                    wg_bar = wg0_barrier if wg_const == 0 else wg1_barrier
                    tTR_tAcc = thr_t2r.partition_S(cute.flat_divide(tAcc_slot, (BM, EPI_N)))
                    pend_base[0] = cutlass.Int32(0)
                    pend_base[1] = cutlass.Int32(0)
                    pend_row[0] = cutlass.Int64(-1)
                    has_prev[0] = cutlass.Int32(0)
                    prev_h = cutlass.Int32(-1)
                    head_has_nan = cutlass.Int32(0)
                    cur_off = cutlass.Int32(0)
                    u = u_start if wg_const == 0 else u_start + u_step
                    while u < u_end:
                        if cutlass.const_expr(self.sched == "interleaved"):
                            tp = u // heads
                            h = u - tp * heads
                        else:
                            h = u // tile_pairs
                            tp = u - h * tile_pairs
                        hE = h * E
                        my_tb = 2 * tp + v
                        if h != prev_h:
                            b0 = mBias[hE + etidx]
                            b1 = mBias[hE + etidx + 128]
                            if cutlass.const_expr(self.safe_bias):
                                if cutlass.const_expr(self.fast_sigmoid):
                                    sBias_wg[etidx] = b0 + b0
                                    sBias_wg[etidx + 128] = b1 + b1
                                else:
                                    sBias_wg[etidx] = b0
                                    sBias_wg[etidx + 128] = b1
                                wg_bar.arrive_and_wait()
                            else:
                                wnan = cutlass.select_(
                                    cute.arch.vote_any_sync(
                                        (
                                            _bias_needs_fallback_i32(
                                                b0, check_dbl_overflow=self.fast_sigmoid
                                            )
                                            | _bias_needs_fallback_i32(
                                                b1, check_dbl_overflow=self.fast_sigmoid
                                            )
                                        )
                                        != 0
                                    ),
                                    cutlass.Int32(1),
                                    cutlass.Int32(0),
                                )
                                if lane == 0:
                                    sNan_wg[w_local] = wnan
                                if cutlass.const_expr(self.fast_sigmoid):
                                    wg_bar.arrive_and_wait()
                                    head_has_nan = sNan_wg[0] | sNan_wg[1] | sNan_wg[2] | sNan_wg[3]
                                    if head_has_nan == 0:
                                        sBias_wg[etidx] = b0 + b0
                                        sBias_wg[etidx + 128] = b1 + b1
                                    else:
                                        sBias_wg[etidx] = b0
                                        sBias_wg[etidx + 128] = b1
                                    wg_bar.arrive_and_wait()
                                else:
                                    sBias_wg[etidx] = b0
                                    sBias_wg[etidx + 128] = b1
                                    wg_bar.arrive_and_wait()
                                    head_has_nan = sNan_wg[0] | sNan_wg[1] | sNan_wg[2] | sNan_wg[3]
                            prev_h = h
                        acc_full = acc_cons.wait_and_advance()
                        tcgen05_fence_after()

                        if cutlass.const_expr(self.safe_bias):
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
                                # NaN- and extreme-bias-safe integer-key fallback preserving exact ordering.
                                for k in cutlass.range_constexpr(K):
                                    bk[k] = cutlass.Int32(_I32_MIN)
                                    be[k] = cutlass.Int32(1 << 30)
                                    bs[k] = cutlass.Float32(0.0)
                                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, 0)], tTR_rAcc)
                                cute.arch.fence_view_async_tmem_load()
                                for j in cutlass.range_constexpr(16):
                                    score0 = sig_slow(tTR_rAcc[j])
                                    vkey0 = _key(score0, sBias_wg[j])
                                    if cutlass.const_expr(j < K):
                                        _insert_tri(bk, be, bs, vkey0, j, score0, j)
                                    else:
                                        _insert(bk, be, bs, vkey0, j, score0, K, False)
                                sQ[0, tidx] = cutlass.Int32(0)
                                thr0 = bk[K - 1]
                                mask0 = cutlass.Int32(0)
                                for j in cutlass.range_constexpr(16, EPI_N):
                                    score0 = sig_slow(tTR_rAcc[j])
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
                                        jj_nxt = cute.arch.popc(low_nxt - 1) & (EPI_N - 1)
                                        sc_nxt = _bits_f32(sQ[jj_nxt, tidx])
                                        bi_nxt = sBias_wg[jj_nxt]
                                        vq = cutlass.select_(
                                            low_cur != 0, _key(sc_cur, bi_cur), cutlass.Int32(_I32_MIN)
                                        )
                                        _insert(bk, be, bs, vq, jj_cur, sc_cur, K, False)
                                        low_cur = low_nxt
                                        jj_cur = jj_nxt
                                        sc_cur = sc_nxt
                                        bi_cur = bi_nxt
                                    vq = cutlass.select_(
                                        low_cur != 0, _key(sc_cur, bi_cur), cutlass.Int32(_I32_MIN)
                                    )
                                    _insert(bk, be, bs, vq, jj_cur, sc_cur, K, False)

                                for s in cutlass.range(1, self.n_sub, unroll=1):
                                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, s)], tTR_rAcc)
                                    cute.arch.fence_view_async_tmem_load()
                                    if s == self.n_sub - 1:
                                        tcgen05_fence_before()
                                        with cute.arch.elect_one():
                                            acc_full.release()
                                    col0 = s * EPI_N
                                    thr = bk[K - 1]
                                    mask = cutlass.Int32(0)
                                    for j in cutlass.range_constexpr(EPI_N):
                                        score = sig_slow(tTR_rAcc[j])
                                        vkey = _key(score, sBias_wg[col0 + j])
                                        sQ[j, tidx] = _f32_bits(score)
                                        mask = mask | cutlass.select_(
                                            vkey > thr,
                                            cutlass.Int32(1 << j if j < 31 else _I32_MIN),
                                            cutlass.Int32(0),
                                        )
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
                                            vq = cutlass.select_(
                                                low_cur != 0,
                                                _key(sc_cur, bi_cur),
                                                cutlass.Int32(_I32_MIN),
                                            )
                                            _insert(bk, be, bs, vq, col0 + jj_cur, sc_cur, K, False)
                                            low_cur = low_nxt
                                            jj_cur = jj_nxt
                                            sc_cur = sc_nxt
                                            bi_cur = bi_nxt
                                        vq = cutlass.select_(
                                            low_cur != 0,
                                            _key(sc_cur, bi_cur),
                                            cutlass.Int32(_I32_MIN),
                                        )
                                        _insert(bk, be, bs, vq, col0 + jj_cur, sc_cur, K, False)

                        t = my_tb * BM + etidx
                        if cutlass.const_expr(self.pipe_agg):
                            # Double-buffered 2-barrier sCnt pipeline (halves per-tile WG barriers
                            # from 4 -> 2 with zero cross-thread write-after-read hazard: same thread etidx reads sCnt[prev]
                            # in tile i-1 then writes pend_base to sCnt[prev] in tile i).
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
                                    tuple(pend_rk[k] + sCnt_wg[prev_off + pend_e[k]] for k in range(K)),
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
                                    mCnt.iterator + (hE + etidx), n0, sem="relaxed", scope="gpu"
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
                                if cutlass.const_expr(self.fast_sigmoid):
                                    if cutlass.const_expr(self.safe_bias):
                                        for k in cutlass.range_constexpr(K):
                                            bs[k] = bs[k] * cutlass.Float32(0.5) + cutlass.Float32(0.5)
                                    elif head_has_nan == 0:
                                        for k in cutlass.range_constexpr(K):
                                            bs[k] = bs[k] * cutlass.Float32(0.5) + cutlass.Float32(0.5)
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
                                if cutlass.const_expr(self.fast_sigmoid):
                                    scale_inv = route_scale * _rcp_ftz(denom)
                                    _st_v8_f32_noalloc(
                                        prob_base + byte_off,
                                        tuple(bs[k] * scale_inv for k in range(K)),
                                        wide=self.wide_st,
                                    )
                                else:
                                    _st_v8_f32_noalloc(
                                        prob_base + byte_off,
                                        tuple(_div_full(bs[k], denom) * route_scale for k in range(K)),
                                        wide=self.wide_st,
                                    )
                                pend_row[0] = row
                            else:
                                pend_row[0] = cutlass.Int64(-1)
                            has_prev[0] = cutlass.Int32(1)
                        else:
                            sCnt_wg[etidx] = cutlass.Int32(0)
                            sCnt_wg[etidx + 128] = cutlass.Int32(0)
                            wg_bar.arrive_and_wait()
                            if t < tokens:
                                for k in cutlass.range_constexpr(K):
                                    pend_rk[k] = cute.arch.atomic_add(
                                        sCnt_wg.iterator + be[k],
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                            wg_bar.arrive_and_wait()
                            n0 = sCnt_wg[etidx]
                            if n0 > 0:
                                sCnt_wg[etidx] = cute.arch.atomic_add(
                                    mCnt.iterator + (hE + etidx), n0, sem="relaxed", scope="gpu"
                                )
                            n1 = sCnt_wg[etidx + 128]
                            if n1 > 0:
                                sCnt_wg[etidx + 128] = cute.arch.atomic_add(
                                    mCnt.iterator + (hE + etidx + 128),
                                    n1,
                                    sem="relaxed",
                                    scope="gpu",
                                )
                            wg_bar.arrive_and_wait()
                            if t < tokens:
                                if cutlass.const_expr(self.fast_sigmoid):
                                    if cutlass.const_expr(self.safe_bias):
                                        for k in cutlass.range_constexpr(K):
                                            bs[k] = bs[k] * cutlass.Float32(0.5) + cutlass.Float32(0.5)
                                    elif head_has_nan == 0:
                                        for k in cutlass.range_constexpr(K):
                                            bs[k] = bs[k] * cutlass.Float32(0.5) + cutlass.Float32(0.5)
                                total = bs[0]
                                for k in cutlass.range_constexpr(1, K):
                                    total = total + bs[k]
                                denom = cute.arch.fmax(total, norm_eps)
                                byte_off = (cutlass.Int64(t) * heads + h) * (K * 4)
                                _st_v8_i32_noalloc(
                                    idx_base + byte_off,
                                    tuple(be[k] for k in range(K)),
                                    wide=self.wide_st,
                                )
                                if cutlass.const_expr(self.fast_sigmoid):
                                    scale_inv = route_scale * _rcp_ftz(denom)
                                    _st_v8_f32_noalloc(
                                        prob_base + byte_off,
                                        tuple(bs[k] * scale_inv for k in range(K)),
                                        wide=self.wide_st,
                                    )
                                else:
                                    _st_v8_f32_noalloc(
                                        prob_base + byte_off,
                                        tuple(_div_full(bs[k], denom) * route_scale for k in range(K)),
                                        wide=self.wide_st,
                                    )
                                _st_v8_i32_noalloc(
                                    rank_base + byte_off,
                                    tuple(pend_rk[k] + sCnt_wg[be[k]] for k in range(K)),
                                    wide=self.wide_st,
                                )
                            wg_bar.arrive_and_wait()
                        u += u_step2
                    if cutlass.const_expr(self.pipe_agg):
                        if has_prev[0] != 0:
                            tail_off = cur_off ^ E
                            sCnt_wg[tail_off + etidx] = pend_base[0]
                            sCnt_wg[tail_off + etidx + 128] = pend_base[1]
                            wg_bar.arrive_and_wait()
                            if pend_row[0] >= 0:
                                _st_v8_i32_noalloc(
                                    rank_base + pend_row[0] * (K * 4),
                                    tuple(pend_rk[k] + sCnt_wg[tail_off + pend_e[k]] for k in range(K)),
                                    wide=self.wide_st,
                                )
            epilogue_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


@functools.cache
def _compile_router(
    arch,
    dim: int,
    experts: int,
    top_k: int,
    epi_wgs: int,
    agg_rank: bool,
    pipe_agg: bool,
    wide_st: bool,
    cluster: int = 1,
    sched: str = "head_blocks",
    tile_par: bool = True,
    terms: int = 3,
    fast_sigmoid: bool = False,
    safe_bias: bool = False,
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
    if cluster == 2 and tile_par:
        obj = FastRouter2CtaTileParSm100(
            dim,
            experts,
            top_k,
            epi_wgs=epi_wgs,
            agg_rank=agg_rank,
            pipe_agg=pipe_agg,
            wide_st=wide_st,
            sched=sched,
            terms=terms,
            fast_sigmoid=fast_sigmoid,
            safe_bias=safe_bias,
        )
    elif cluster == 2:
        obj = FastRouter2CtaSm100(
            dim,
            experts,
            top_k,
            epi_wgs=epi_wgs,
            agg_rank=agg_rank,
            pipe_agg=pipe_agg,
            wide_st=wide_st,
            sched=sched,
        )
    else:
        obj = FastRouterSm100(
            dim,
            experts,
            top_k,
            epi_wgs=epi_wgs,
            agg_rank=agg_rank,
            pipe_agg=pipe_agg,
            wide_st=wide_st,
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
        "compile fast_router cluster=%s tile_par=%s epi_wgs=%s agg=%s pipe=%s wide=%s sched=%s terms=%s fast_sig=%s sm%s%s %.3f s",
        cluster,
        tile_par,
        epi_wgs,
        agg_rank,
        pipe_agg,
        wide_st,
        sched,
        terms,
        fast_sigmoid,
        *arch,
        perf_counter() - start,
    )
    return fn


@functools.cache
def _sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def bias_is_safe(expert_bias: torch.Tensor, *, fast_sigmoid: bool = False) -> bool:
    """Certify once on frozen router biases whether ``safe_bias=True`` is bit-exact.

    Strict mode (``fast_sigmoid=False``) only requires non-NaN biases; relaxed mode
    (``fast_sigmoid=True``) additionally requires ``|bias| <= 1e37`` so ``2 * bias``
    cannot overflow to ``±inf``.
    """
    if bool(torch.isnan(expert_bias).any().item()):
        return False
    if fast_sigmoid and bool((expert_bias.abs() > 1.0e37).any().item()):
        return False
    return True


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
    epi_wgs: int = 2,
    agg_rank: bool = True,
    pipe_agg: bool = True,
    cluster: int = 2,
    sched: str = "head_blocks",
    tile_par: bool = True,
    terms: int = 3,
    fast_sigmoid: bool = False,
    safe_bias: bool = False,
    max_clusters: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run SM103 router writing idx, probs, counts, and ranks into preallocated buffers."""
    tokens, heads, dim = x.shape
    experts = router3.size(2)
    top_k = 8
    if experts != 256 or dim != 512:
        raise ValueError(f"Expected D=512 E=256, got D={dim} E={experts}")
    if cluster not in (1, 2):
        raise ValueError("cluster must be 1 or 2")
    if terms not in (2, 3):
        raise ValueError(f"terms must be 2 or 3, got {terms}")
    if router3.size(0) < terms:
        raise ValueError(f"router3 has {router3.size(0)} terms, expected >= {terms}")
    if (terms != 3 or fast_sigmoid or safe_bias) and not (cluster == 2 and tile_par and agg_rank):
        raise ValueError(
            "terms!=3, fast_sigmoid, or safe_bias requires cluster=2, tile_par=True, agg_rank=True"
        )
    if tokens == 0:
        return idx.view(-1, top_k), probs.view(-1, top_k)
    device = x.device.index if x.device.index is not None else torch.cuda.current_device()
    arch = torch.cuda.get_device_capability(device)
    if arch not in ((10, 0), (10, 3)):
        raise ValueError("Expected SM100 or SM103")
    for name, buf in (("idx", idx), ("probs", probs), ("ranks", ranks)):
        if not buf.is_contiguous() or buf.data_ptr() % 16:
            raise ValueError(f"Expected 16-byte aligned contiguous {name}")
    wide_st = idx.data_ptr() % 32 == 0 and probs.data_ptr() % 32 == 0 and ranks.data_ptr() % 32 == 0
    if cluster == 2:
        units = heads * ((tokens + 2 * BM - 1) // (2 * BM))
        cap = _sms(device) // 2 if max_clusters is None else max(1, int(max_clusters))
        launch_n = min(units, cap)
        tile_par = bool(tile_par and agg_rank)
    else:
        units = heads * ((tokens + BM - 1) // BM)
        launch_n = min(units, _sms(device))
        sched = "interleaved"
        tile_par = False
    _compile_router(
        arch,
        dim,
        experts,
        top_k,
        epi_wgs,
        agg_rank,
        pipe_agg,
        wide_st,
        cluster,
        sched,
        tile_par,
        terms,
        fast_sigmoid,
        safe_bias,
    )(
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
