# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM100/SM103 unified 2-CTA tile-parallel 3-in-1 NVFP4 router + speculative encode + peak kernel.

Covers both SM100 NVFP4 production shapes: (D=256, E=256, top_k=6) and (D=512, E=256, top_k=8),
with 0B stack / 0 spill (95-96 regs) via async ``tcgen05.commit`` cluster multicast.
"""

import functools
from typing import Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from . import _nvfp4_sm100, _plan_cute

__all__ = [
    "CuteDslSm100Nvfp4Router2CtaEncodePeak",
    "run_route_encode_2cta_nvfp4_sm100",
]

BLOCK_M = _nvfp4_sm100.BLOCK_M
_ROUTER_BK = 64
_ROUTER_EPI_N = 32
_SMEM_RESERVED = _nvfp4_sm100._RESERVED_SMEM
_I32_MIN = _nvfp4_sm100._I32_MIN


@dsl_user_op
def _bias_is_nan_i32(val, *, loc=None, ip=None):
    res = llvm.inline_asm(
        T.i32(),
        [Float32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.neu.f32 p, $1, $1; selp.b32 $0, 1, 0, p; }",
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@cute.jit
def _commit_enc_ready_multicast(bar_ptr):
    addr = _nvfp4_sm100._smem_addr_u32(bar_ptr)
    _nvfp4_sm100._asm(
        "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [$0], $1;",
        "r,h",
        Int32(addr),
        Uint16(3),
    )


@dsl_user_op
def _st_topk_i32_noalloc(
    addr, vals, *, top_k: int = 8, wide: bool = True, loc=None, ip=None
):
    if top_k == 8:
        if wide:
            code = "st.global.L1::no_allocate.v8.b32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8};"
        else:
            code = (
                "st.global.L1::no_allocate.v4.b32 [$0], {$1,$2,$3,$4}; "
                "st.global.L1::no_allocate.v4.b32 [$0+16], {$5,$6,$7,$8};"
            )
        cons = "l," + ",".join(["r"] * 8)
    else:
        # K=6 -> 24B/row: every row is 8B-aligned for any 16B-aligned base buffer.
        code = (
            "st.global.L1::no_allocate.v2.b32 [$0], {$1,$2}; "
            "st.global.L1::no_allocate.v2.b32 [$0+8], {$3,$4}; "
            "st.global.L1::no_allocate.v2.b32 [$0+16], {$5,$6};"
        )
        cons = "l," + ",".join(["r"] * 6)
    _nvfp4_sm100._asm(
        code, cons, Int64(addr), *(Int32(v) for v in vals), loc=loc, ip=ip
    )


@dsl_user_op
def _st_topk_f32_noalloc(
    addr, vals, *, top_k: int = 8, wide: bool = True, loc=None, ip=None
):
    if top_k == 8:
        if wide:
            code = "st.global.L1::no_allocate.v8.b32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8};"
        else:
            code = (
                "st.global.L1::no_allocate.v4.b32 [$0], {$1,$2,$3,$4}; "
                "st.global.L1::no_allocate.v4.b32 [$0+16], {$5,$6,$7,$8};"
            )
        cons = "l," + ",".join(["f"] * 8)
    else:
        code = (
            "st.global.L1::no_allocate.v2.b32 [$0], {$1,$2}; "
            "st.global.L1::no_allocate.v2.b32 [$0+8], {$3,$4}; "
            "st.global.L1::no_allocate.v2.b32 [$0+16], {$5,$6};"
        )
        cons = "l," + ",".join(["f"] * 6)
    _nvfp4_sm100._asm(
        code, cons, Int64(addr), *(Float32(v) for v in vals), loc=loc, ip=ip
    )


@dsl_user_op
def _st_v2_u32_noalloc(addr, v0, v1, *, loc=None, ip=None):
    _nvfp4_sm100._asm(
        "st.global.L1::no_allocate.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        Int64(addr),
        Uint32(v0),
        Uint32(v1),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v4_u32_noalloc(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _nvfp4_sm100._asm(
        "st.global.L1::no_allocate.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        Int64(addr),
        Uint32(v0),
        Uint32(v1),
        Uint32(v2),
        Uint32(v3),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _insert_f32_ptx_op(*args, top_k: int = 8, loc=None, ip=None):
    K = int(top_k)
    f32 = T.f32()
    i32 = T.i32()
    ret_types = [f32] * K + [i32] * K + [f32] * K
    v_op = 6 * K
    e_op = 6 * K + 1
    s_op = 6 * K + 2
    code = [f"{{ .reg .pred pr<{K}>;"]
    for q in range(K):
        code.append(f"setp.gt.f32 pr{q}, ${v_op}, ${q};")
    for q in range(K - 1, 0, -1):
        code.append(
            f"@pr{q} selp.f32 ${q}, ${q - 1}, ${v_op}, pr{q - 1};"
            f" @pr{q} selp.s32 ${K + q}, ${K + q - 1}, ${e_op}, pr{q - 1};"
            f" @pr{q} selp.f32 ${2 * K + q}, ${2 * K + q - 1}, ${s_op}, pr{q - 1};"
        )
    code.append(
        f"@pr0 mov.f32 $0, ${v_op}; @pr0 mov.s32 ${K}, ${e_op}; @pr0 mov.f32 ${2 * K}, ${s_op}; }}"
    )
    constraints = (
        ",".join(["=&f"] * K + ["=&r"] * K + ["=&f"] * K)
        + ","
        + ",".join(str(i) for i in range(3 * K))
        + ",f,r,f"
    )
    in_vals = [
        *(Float32(args[i]).ir_value(loc=loc, ip=ip) for i in range(K)),
        *(Int32(args[K + i]).ir_value(loc=loc, ip=ip) for i in range(K)),
        *(Float32(args[2 * K + i]).ir_value(loc=loc, ip=ip) for i in range(K)),
        Float32(args[3 * K]).ir_value(loc=loc, ip=ip),
        Int32(args[3 * K + 1]).ir_value(loc=loc, ip=ip),
        Float32(args[3 * K + 2]).ir_value(loc=loc, ip=ip),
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
    return (
        tuple(
            Float32(llvm.extractvalue(f32, res, [i], loc=loc, ip=ip)) for i in range(K)
        )
        + tuple(
            Int32(llvm.extractvalue(i32, res, [K + i], loc=loc, ip=ip))
            for i in range(K)
        )
        + tuple(
            Float32(llvm.extractvalue(f32, res, [2 * K + i], loc=loc, ip=ip))
            for i in range(K)
        )
    )


@dsl_user_op
def _insert_tri_f32_ptx_op(*args, top_k: int = 8, n_filled: int = 1, loc=None, ip=None):
    K = int(top_k)
    nf = int(n_filled)
    f32 = T.f32()
    i32 = T.i32()
    ret_types = [f32] * K + [i32] * K + [f32] * K
    v_op = 6 * K
    e_op = 6 * K + 1
    s_op = 6 * K + 2
    code = [
        f"{{ .reg .f32 vs; .reg .pred p<{nf}>;",
        f"max.f32 vs, ${v_op}, 0fff800000;",
    ]
    for q in range(nf):
        code.append(f"setp.gt.f32 p{q}, vs, ${q};")
    code.append(
        f"selp.f32 ${nf}, ${nf - 1}, vs, p{nf - 1};"
        f" selp.s32 ${K + nf}, ${K + nf - 1}, ${e_op}, p{nf - 1};"
        f" selp.f32 ${2 * K + nf}, ${2 * K + nf - 1}, ${s_op}, p{nf - 1};"
    )
    for q in range(nf - 1, 0, -1):
        code.append(
            f"@p{q} selp.f32 ${q}, ${q - 1}, vs, p{q - 1};"
            f" @p{q} selp.s32 ${K + q}, ${K + q - 1}, ${e_op}, p{q - 1};"
            f" @p{q} selp.f32 ${2 * K + q}, ${2 * K + q - 1}, ${s_op}, p{q - 1};"
        )
    code.append(
        f"@p0 mov.f32 $0, vs; @p0 mov.s32 ${K}, ${e_op}; @p0 mov.f32 ${2 * K}, ${s_op}; }}"
    )
    constraints = (
        ",".join(["=&f"] * K + ["=&r"] * K + ["=&f"] * K)
        + ","
        + ",".join(str(i) for i in range(3 * K))
        + ",f,r,f"
    )
    in_vals = [
        *(Float32(args[i]).ir_value(loc=loc, ip=ip) for i in range(K)),
        *(Int32(args[K + i]).ir_value(loc=loc, ip=ip) for i in range(K)),
        *(Float32(args[2 * K + i]).ir_value(loc=loc, ip=ip) for i in range(K)),
        Float32(args[3 * K]).ir_value(loc=loc, ip=ip),
        Int32(args[3 * K + 1]).ir_value(loc=loc, ip=ip),
        Float32(args[3 * K + 2]).ir_value(loc=loc, ip=ip),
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
    return (
        tuple(
            Float32(llvm.extractvalue(f32, res, [i], loc=loc, ip=ip)) for i in range(K)
        )
        + tuple(
            Int32(llvm.extractvalue(i32, res, [K + i], loc=loc, ip=ip))
            for i in range(K)
        )
        + tuple(
            Float32(llvm.extractvalue(f32, res, [2 * K + i], loc=loc, ip=ip))
            for i in range(K)
        )
    )


def _insert_f32(bk, be, bs, v, e, score, top_k: int):
    res = _insert_f32_ptx_op(
        *(bk[q] for q in range(top_k)),
        *(be[q] for q in range(top_k)),
        *(bs[q] for q in range(top_k)),
        v,
        Int32(e),
        score,
        top_k=top_k,
    )
    for q in range(top_k):
        bk[q] = res[q]
        be[q] = res[top_k + q]
        bs[q] = res[2 * top_k + q]


def _insert_tri_f32(bk, be, bs, v, e, score, n_filled: int, neg_inf, top_k: int):
    ev = Int32(e)
    if n_filled == 0:
        bk[0] = cute.arch.fmax(v, neg_inf)
        be[0] = ev
        bs[0] = score
        return
    res = _insert_tri_f32_ptx_op(
        *(bk[q] for q in range(top_k)),
        *(be[q] for q in range(top_k)),
        *(bs[q] for q in range(top_k)),
        v,
        ev,
        score,
        top_k=top_k,
        n_filled=n_filled,
    )
    for q in range(top_k):
        bk[q] = res[q]
        be[q] = res[top_k + q]
        bs[q] = res[2 * top_k + q]


def _insert_tri_i32(bk, be, bs, v, e, score, n_filled):
    ev = Int32(e)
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


class CuteDslSm100Nvfp4Router2CtaEncodePeak:
    """Unified 2-CTA tile-parallel 3-in-1 SM100 router + speculative boost=1 NVFP4 encode + peak."""

    def __init__(
        self,
        dim: int = _nvfp4_sm100.D_DIM,
        experts: int = 256,
        top_k: int = 8,
        *,
        wide_st: bool = True,
    ):
        if (dim, experts, top_k) not in ((256, 256, 6), (512, 256, 8)):
            raise ValueError(
                f"2-CTA router supports (D=256, E=256, top_k=6) and (D=512, E=256, top_k=8); "
                f"got D={dim}, E={experts}, top_k={top_k}"
            )
        self.D, self.E, self.K = dim, experts, top_k
        self.EP = experts
        self.chunks = dim // _ROUTER_BK
        self.mma_tiler = (2 * BLOCK_M, self.EP, _ROUTER_BK)
        self.epi_wgs = 2
        self.wide_st = bool(wide_st and top_k == 8)
        self.n_sub = self.EP // _ROUTER_EPI_N
        self.a_stages = 4
        self.a_stages_mask = 3
        self.a_stages_shift = 2
        b_bytes = (self.EP // 2) * _ROUTER_BK * 2
        qbuf_bytes = _ROUTER_EPI_N * 128 * self.epi_wgs * 4 + 16
        aux_bytes = (self.EP * 6 + 96) * 4
        smem_cap = utils.get_smem_capacity_in_bytes("sm_100")
        self.b_stages = min(
            7,
            (
                smem_cap
                - _SMEM_RESERVED
                - qbuf_bytes
                - aux_bytes
                - self.a_stages * BLOCK_M * _ROUTER_BK * 2
            )
            // b_bytes,
        )
        if self.b_stages < 4:
            raise ValueError(f"Insufficient SMEM: b_stages={self.b_stages}")
        self.acc_stages = 2
        self.epi_warps = tuple(range(4 * self.epi_wgs))
        self.mma_warp = 8
        self.tma_warp = 9
        self.enc_warp0 = 10
        self.enc_warps = 8
        self.threads = 32 * (self.enc_warp0 + self.enc_warps)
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
        mAQ: cute.Tensor,
        mAS: cute.Tensor,
        mPeak: cute.Tensor,
        tokens: Int32,
        heads: Int32,
        route_scale: Float32,
        norm_eps: Float32,
        num_clusters: Int32,
        stream: cuda.CUstream,
    ):
        D, E = self.D, self.E
        op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16,
            Float32,
            (2 * BLOCK_M, self.EP, 16),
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
                (tokens, D, heads),
                stride=(cute.assume(heads * D, divby=_ROUTER_BK), 1, D),
            ),
        )
        mW3 = cute.make_tensor(
            mW.iterator, cute.make_layout((E, D, 3 * heads), stride=(D, 1, E * D))
        )
        slab_a = cute.make_composed_layout(
            a_smem_layout.inner,
            0,
            cute.make_layout((BLOCK_M, _ROUTER_BK), stride=(_ROUTER_BK, 1)),
        )
        slab_b = cute.make_composed_layout(
            b_smem_layout.inner,
            0,
            cute.make_layout((self.EP // 2, _ROUTER_BK), stride=(_ROUTER_BK, 1)),
        )
        a_tma_atom, a_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO),
            mX3,
            slab_a,
            (BLOCK_M, _ROUTER_BK),
        )
        b_tma_atom, b_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO),
            mW3,
            slab_b,
            (self.EP // 2, _ROUTER_BK),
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
            mAQ,
            mAS,
            mPeak,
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
    def _select_topk_f32(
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
        K = self.K
        for k in cutlass.range_constexpr(K):
            bk_f[k] = neg_inf
            be[k] = Int32(1 << 30)
            bs[k] = Float32(0.0)
        cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, 0)], tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        for j in cutlass.range_constexpr(0, 16, 2):
            s0 = _nvfp4_sm100._router_score(tTR_rAcc[j])
            v0 = s0 + sBias_wg[j]
            s1 = _nvfp4_sm100._router_score(tTR_rAcc[j + 1])
            v1 = s1 + sBias_wg[j + 1]
            if cutlass.const_expr(j < K):
                _insert_tri_f32(bk_f, be, bs, v0, j, s0, j, neg_inf, K)
                _insert_tri_f32(bk_f, be, bs, v1, j + 1, s1, j + 1, neg_inf, K)
            else:
                _insert_f32(bk_f, be, bs, v0, j, s0, K)
                _insert_f32(bk_f, be, bs, v1, j + 1, s1, K)
        sQ[0, tidx] = Int32(0)
        thr0_f = bk_f[K - 1]
        m2_0 = Int32(0)
        m3_0 = Int32(0)
        for j in cutlass.range_constexpr(16, _ROUTER_EPI_N, 2):
            s0 = _nvfp4_sm100._router_score(tTR_rAcc[j])
            v0 = s0 + sBias_wg[j]
            s1 = _nvfp4_sm100._router_score(tTR_rAcc[j + 1])
            v1 = s1 + sBias_wg[j + 1]
            sQ[j, tidx] = _nvfp4_sm100._f32_bits(s0)
            sQ[j + 1, tidx] = _nvfp4_sm100._f32_bits(s1)
            b0_m = cutlass.select_(v0 > thr0_f, Int32(1 << j), Int32(0))
            b1_m = cutlass.select_(
                v1 > thr0_f,
                Int32((1 << (j + 1)) if j + 1 < 31 else _I32_MIN),
                Int32(0),
            )
            if cutlass.const_expr(j < 24):
                m2_0 = m2_0 | b0_m | b1_m
            else:
                m3_0 = m3_0 | b0_m | b1_m
        mask0 = m2_0 | m3_0
        if cute.arch.vote_any_sync(mask0 != 0):
            low_cur = mask0 & (Int32(0) - mask0)
            mask0 = mask0 ^ low_cur
            jj_cur = cute.arch.popc(low_cur - 1) & (_ROUTER_EPI_N - 1)
            sc_cur = _nvfp4_sm100._bits_f32(sQ[jj_cur, tidx])
            bi_cur = sBias_wg[jj_cur]
            while cute.arch.vote_any_sync(mask0 != 0):
                low_nxt = mask0 & (Int32(0) - mask0)
                mask0 = mask0 ^ low_nxt
                jj_nxt = cute.arch.popc(low_nxt - 1) & (_ROUTER_EPI_N - 1)
                sc_nxt = _nvfp4_sm100._bits_f32(sQ[jj_nxt, tidx])
                bi_nxt = sBias_wg[jj_nxt]
                vq_f = cutlass.select_(low_cur != 0, sc_cur + bi_cur, neg_inf)
                _insert_f32(bk_f, be, bs, vq_f, jj_cur, sc_cur, K)
                low_cur = low_nxt
                jj_cur = jj_nxt
                sc_cur = sc_nxt
                bi_cur = bi_nxt
            vq_f = cutlass.select_(low_cur != 0, sc_cur + bi_cur, neg_inf)
            _insert_f32(bk_f, be, bs, vq_f, jj_cur, sc_cur, K)

        for s in cutlass.range(1, self.n_sub, unroll=1):
            cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, s)], tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()
            if s == self.n_sub - 1:
                _nvfp4_sm100._tcgen05_fence_before()
                with cute.arch.elect_one():
                    acc_full.release()
            col0 = s * _ROUTER_EPI_N
            thr_f = bk_f[K - 1]
            m0 = Int32(0)
            m1 = Int32(0)
            m2 = Int32(0)
            m3 = Int32(0)
            for j in cutlass.range_constexpr(0, _ROUTER_EPI_N, 2):
                s0 = _nvfp4_sm100._router_score(tTR_rAcc[j])
                v0 = s0 + sBias_wg[col0 + j]
                s1 = _nvfp4_sm100._router_score(tTR_rAcc[j + 1])
                v1 = s1 + sBias_wg[col0 + j + 1]
                sQ[j, tidx] = _nvfp4_sm100._f32_bits(s0)
                sQ[j + 1, tidx] = _nvfp4_sm100._f32_bits(s1)
                b0_m = cutlass.select_(v0 > thr_f, Int32(1 << j), Int32(0))
                b1_m = cutlass.select_(
                    v1 > thr_f,
                    Int32((1 << (j + 1)) if j + 1 < 31 else _I32_MIN),
                    Int32(0),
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
                low_cur = mask & (Int32(0) - mask)
                mask = mask ^ low_cur
                jj_cur = cute.arch.popc(low_cur - 1) & (_ROUTER_EPI_N - 1)
                sc_cur = _nvfp4_sm100._bits_f32(sQ[jj_cur, tidx])
                bi_cur = sBias_wg[col0 + jj_cur]
                while cute.arch.vote_any_sync(mask != 0):
                    low_nxt = mask & (Int32(0) - mask)
                    mask = mask ^ low_nxt
                    jj_nxt = cute.arch.popc(low_nxt - 1) & (_ROUTER_EPI_N - 1)
                    sc_nxt = _nvfp4_sm100._bits_f32(sQ[jj_nxt, tidx])
                    bi_nxt = sBias_wg[col0 + jj_nxt]
                    vq_f = cutlass.select_(low_cur != 0, sc_cur + bi_cur, neg_inf)
                    _insert_f32(bk_f, be, bs, vq_f, col0 + jj_cur, sc_cur, K)
                    low_cur = low_nxt
                    jj_cur = jj_nxt
                    sc_cur = sc_nxt
                    bi_cur = bi_nxt
                vq_f = cutlass.select_(low_cur != 0, sc_cur + bi_cur, neg_inf)
                _insert_f32(bk_f, be, bs, vq_f, col0 + jj_cur, sc_cur, K)

    @cute.jit
    def _run_encode_warps(
        self,
        tidx,
        v,
        u_start,
        u_end,
        tile_pairs,
        tokens,
        heads,
        sA,
        sPeak,
        mAQ,
        mAS,
        mPeak,
        enc_ready_ptr,
        enc_done_ptr,
        enc_bar,
    ):
        enc_tid = tidx - self.enc_warp0 * 32
        enc_warp = enc_tid >> 5
        enc_lane = enc_tid & 31
        row_local = enc_tid >> 2
        blk_local = enc_tid & 3
        sA_smem = _nvfp4_sm100._smem_addr_u32(sA.iterator)
        aq_base = mAQ.iterator.toint()
        as_base = mAS.iterator.toint()
        scale32 = Float32(_nvfp4_sm100._ACT_SCALE)
        thr_peak = Float32(0.0)
        enc_step = Int32(0)

        sc_s0 = cute.make_rmem_tensor((2,), Uint32)
        sc_s1 = cute.make_rmem_tensor((2,), Uint32)
        chunk_lo = blk_local << 1
        chunk_hi = chunk_lo | 1

        u = u_start
        while u < u_end:
            h = u // tile_pairs
            tp = u - h * tile_pairs
            my_tb = 2 * tp + v
            for d_chunk in cutlass.range(self.chunks, unroll=1):
                a_idx = enc_step & self.a_stages_mask
                a_phase = (enc_step >> self.a_stages_shift) & 1
                cute.arch.mbarrier_wait(enc_ready_ptr + a_idx, a_phase)
                cute.arch.fence_proxy("async.shared", space="cta")
                stage_a = sA_smem + a_idx * (BLOCK_M * _ROUTER_BK * 2)
                for pass_idx in cutlass.range_constexpr(2):
                    row_idx = row_local + pass_idx * 64
                    token_idx = my_tb * BLOCK_M + row_idx
                    sc_u8 = Uint32(0)
                    if token_idx < tokens:
                        row_sw = row_idx & 7
                        smem_row = stage_a + row_idx * (_ROUTER_BK * 2)
                        u0, u1, u2, u3 = _nvfp4_sm100._smem_to_rmem_v4(
                            smem_row + (((2 * blk_local) ^ row_sw) * 16)
                        )
                        u4, u5, u6, u7 = _nvfp4_sm100._smem_to_rmem_v4(
                            smem_row + (((2 * blk_local + 1) ^ row_sw) * 16)
                        )
                        w0, w1, sc_u8, blk_peak = (
                            _nvfp4_sm100._quant_bf16x16_to_nvfp4_peak(
                                u0, u1, u2, u3, u4, u5, u6, u7, scale32
                            )
                        )
                        thr_peak = _nvfp4_sm100._fmax_nan(thr_peak, blk_peak)
                        global_row = Int64(token_idx) * heads + h
                        _st_v2_u32_noalloc(
                            aq_base
                            + global_row * (self.D >> 1)
                            + d_chunk * 32
                            + blk_local * 8,
                            w0,
                            w1,
                        )
                    w_chunk = _nvfp4_sm100._pack_quad_u8(sc_u8, blk_local)
                    if cutlass.const_expr(self.D == 256):
                        sc_s0[pass_idx] = cutlass.select_(
                            d_chunk == blk_local, w_chunk, sc_s0[pass_idx]
                        )
                    else:
                        sc_s0[pass_idx] = cutlass.select_(
                            d_chunk == chunk_lo, w_chunk, sc_s0[pass_idx]
                        )
                        sc_s1[pass_idx] = cutlass.select_(
                            d_chunk == chunk_hi, w_chunk, sc_s1[pass_idx]
                        )
                enc_bar.arrive_and_wait()
                if enc_tid == 0:
                    cute.arch.mbarrier_arrive(enc_done_ptr + a_idx)
                enc_step = enc_step + Int32(1)
            if cutlass.const_expr(self.D == 256):
                quad_base = enc_lane & ~3
                for pass_idx in cutlass.range_constexpr(2):
                    v0 = cute.arch.shuffle_sync(sc_s0[pass_idx], quad_base)
                    v1 = cute.arch.shuffle_sync(sc_s0[pass_idx], quad_base | 1)
                    v2 = cute.arch.shuffle_sync(sc_s0[pass_idx], quad_base | 2)
                    v3 = cute.arch.shuffle_sync(sc_s0[pass_idx], quad_base | 3)
                    row_idx = row_local + pass_idx * 64
                    token_idx = my_tb * BLOCK_M + row_idx
                    if blk_local == 0 and token_idx < tokens:
                        global_row = Int64(token_idx) * heads + h
                        _st_v4_u32_noalloc(as_base + global_row * 16, v0, v1, v2, v3)
            else:
                for pass_idx in cutlass.range_constexpr(2):
                    row_idx = row_local + pass_idx * 64
                    token_idx = my_tb * BLOCK_M + row_idx
                    if token_idx < tokens:
                        global_row = Int64(token_idx) * heads + h
                        _st_v2_u32_noalloc(
                            as_base + global_row * 32 + blk_local * 8,
                            sc_s0[pass_idx],
                            sc_s1[pass_idx],
                        )
            u += 1

        for off in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_bfly(thr_peak, 1 << off)
            thr_peak = _nvfp4_sm100._fmax_nan(thr_peak, other)
        if enc_lane == 0:
            sPeak[enc_warp] = thr_peak
        enc_bar.arrive_and_wait()
        if enc_tid == 0:
            p01 = _nvfp4_sm100._fmax_nan(sPeak[0], sPeak[1])
            p23 = _nvfp4_sm100._fmax_nan(sPeak[2], sPeak[3])
            p45 = _nvfp4_sm100._fmax_nan(sPeak[4], sPeak[5])
            p67 = _nvfp4_sm100._fmax_nan(sPeak[6], sPeak[7])
            cta_peak = _nvfp4_sm100._fmax_nan(
                _nvfp4_sm100._fmax_nan(p01, p23),
                _nvfp4_sm100._fmax_nan(p45, p67),
            )
            true_peak = cta_peak * Float32(_nvfp4_sm100._INV_ACT_SCALE)
            peak_bits = cutlass.select_(
                true_peak != true_peak,
                Int32(0x7F800000),
                _nvfp4_sm100._f32_bits(true_peak),
            )
            _nvfp4_sm100._atomic_max_u32_gmem(mPeak.iterator.toint(), Uint32(peak_bits))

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
        mAQ: cute.Tensor,
        mAS: cute.Tensor,
        mPeak: cute.Tensor,
        tokens: Int32,
        heads: Int32,
        route_scale: Float32,
        norm_eps: Float32,
        cta_layout_vmnk: cute.Layout,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
    ):
        E, K = self.E, self.K
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        v = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        is_leader = v == 0
        cluster_id = bidx // 2
        num_clusters = gdim // 2

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)

        scnt_len = self.EP * 2

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[Int64, self.a_stages * 2]
            b_mbar: cute.struct.MemRange[Int64, self.b_stages * 2]
            acc0_mbar: cute.struct.MemRange[Int64, 2]
            acc1_mbar: cute.struct.MemRange[Int64, 2]
            enc_ready_mbar: cute.struct.MemRange[Int64, self.a_stages]
            enc_done_mbar: cute.struct.MemRange[Int64, self.a_stages]
            tmem_dealloc_mbar: Int64
            tmem_holding_buffer: Int32
            bias0: cute.struct.Align[cute.struct.MemRange[Float32, self.EP], 16]
            bias1: cute.struct.Align[cute.struct.MemRange[Float32, self.EP], 16]
            ecnt0: cute.struct.Align[cute.struct.MemRange[Int32, scnt_len], 16]
            ecnt1: cute.struct.Align[cute.struct.MemRange[Int32, scnt_len], 16]
            nan0: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
            nan1: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
            peak_buf: cute.struct.Align[cute.struct.MemRange[Float32, 8], 16]
            qbuf: cute.struct.Align[
                cute.struct.MemRange[Int32, _ROUTER_EPI_N * 128 * self.epi_wgs],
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
        sPeak = storage.peak_buf.get_tensor(cute.make_layout(8))
        sQ = storage.qbuf.get_tensor(
            cute.make_layout(
                (_ROUTER_EPI_N, 128 * self.epi_wgs), stride=(128 * self.epi_wgs, 1)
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
        enc_barrier = pipeline.NamedBarrier(
            barrier_id=5, num_threads=32 * self.enc_warps
        )

        tmem = utils.TmemAllocator(
            storage.tmem_holding_buffer.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epi_warps[0],
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        a_stage_bytes = BLOCK_M * _ROUTER_BK * 2
        b_stage_bytes = (self.EP // 2) * _ROUTER_BK * 2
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

        enc_ready_ptr = storage.enc_ready_mbar.data_ptr()
        enc_done_ptr = storage.enc_done_mbar.data_ptr()
        if warp_idx == self.tma_warp:
            with cute.arch.elect_one():
                for st in cutlass.range_constexpr(self.a_stages):
                    cute.arch.mbarrier_init(enc_ready_ptr + st, Int32(1))
                    cute.arch.mbarrier_init(enc_done_ptr + st, Int32(1))
                cute.arch.mbarrier_init_fence()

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
                cute.make_layout(
                    (BLOCK_M, _ROUTER_BK, self.a_stages),
                    stride=(_ROUTER_BK, 1, BLOCK_M * _ROUTER_BK),
                ),
            ),
            0,
            2,
        )
        sB_plain = cute.group_modes(
            cute.make_tensor(
                sB.iterator,
                cute.make_layout(
                    (self.EP // 2, _ROUTER_BK, self.b_stages),
                    stride=(_ROUTER_BK, 1, (self.EP // 2) * _ROUTER_BK),
                ),
            ),
            0,
            2,
        )
        pipeline_init_wait(cluster_shape_mn=(2, 1))

        tile_pairs = (tokens + 2 * BLOCK_M - 1) // (2 * BLOCK_M)
        num_units = heads * tile_pairs
        base_u = num_units // num_clusters
        rem_u = num_units - base_u * num_clusters
        u_start = cluster_id * base_u + cutlass.min(cluster_id, rem_u)
        u_end = (
            u_start + base_u + cutlass.select_(cluster_id < rem_u, Int32(1), Int32(0))
        )

        if warp_idx == self.tma_warp:
            gA = cute.local_tile(mA, (BLOCK_M, _ROUTER_BK), (None, None, None))
            gB = cute.local_tile(mB, (self.EP // 2, _ROUTER_BK), (None, None, None))
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a, 0, cute.make_layout(1), sA_plain, cute.group_modes(gA, 0, 2)
            )
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b, 0, cute.make_layout(1), sB_plain, cute.group_modes(gB, 0, 2)
            )
            tma_step = Int32(0)
            u = u_start
            while u < u_end:
                h = u // tile_pairs
                tp = u - h * tile_pairs
                my_tb = 2 * tp + v
                for c in cutlass.range(self.chunks, unroll=1):
                    if tma_step >= self.a_stages:
                        cute.arch.mbarrier_wait(
                            enc_done_ptr + (tma_step & self.a_stages_mask),
                            ((tma_step >> self.a_stages_shift) - 1) & 1,
                        )
                    ha = a_producer.acquire_and_advance()
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, my_tb, c, h)],
                        tAsA[(None, ha.index)],
                        tma_bar_ptr=ha.barrier,
                    )
                    tma_step = tma_step + Int32(1)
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
            tmem_ptr = tmem.retrieve_ptr(Float32)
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
                        with cute.arch.elect_one():
                            _commit_enc_ready_multicast(enc_ready_ptr + ha.index)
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
                        with cute.arch.elect_one():
                            _commit_enc_ready_multicast(enc_ready_ptr + ha.index)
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
                        with cute.arch.elect_one():
                            _commit_enc_ready_multicast(enc_ready_ptr + ha.index)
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

        elif warp_idx >= self.enc_warp0:
            self._run_encode_warps(
                tidx,
                v,
                u_start,
                u_end,
                tile_pairs,
                tokens,
                heads,
                sA,
                sPeak,
                mAQ,
                mAS,
                mPeak,
                enc_ready_ptr,
                enc_done_ptr,
                enc_barrier,
            )

        else:
            wg = warp_idx // 4
            etidx = tidx % 128
            w_local = etidx // 32
            lane = etidx & 31
            tmem.allocate(self.tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            t2r_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(
                    tcgen05.Repetition(_ROUTER_EPI_N), tcgen05.Pack.NONE
                ),
                Float32,
            )
            tAcc0 = tCtAcc_base[((None, None), 0, 0, 0)]
            tAcc1 = tCtAcc_base[((None, None), 0, 0, 1)]
            tiled_t2r = tcgen05.make_tmem_copy(
                t2r_atom,
                cute.flat_divide(tAcc0, (BLOCK_M, _ROUTER_EPI_N))[(None, None, 0, 0)],
            )
            thr_t2r = tiled_t2r.get_slice(etidx)
            tTR_rAcc = cute.make_rmem_tensor(
                thr_t2r.partition_D(
                    cute.make_identity_tensor((BLOCK_M, _ROUTER_EPI_N))
                ).shape,
                Float32,
            )
            bk = cute.make_rmem_tensor((K,), Int32)
            bk_f = cute.make_rmem_tensor((K,), Float32)
            be = cute.make_rmem_tensor((K,), Int32)
            bs = cute.make_rmem_tensor((K,), Float32)
            pend_rk = cute.make_rmem_tensor((K,), Int32)
            pend_e = cute.make_rmem_tensor((K,), Int32)
            pend_base = cute.make_rmem_tensor((2,), Int32)
            pend_row = cute.make_rmem_tensor((1,), Int64)
            has_prev = cute.make_rmem_tensor((1,), Int32)
            idx_base = mIdx.iterator.toint()
            prob_base = mProb.iterator.toint()
            rank_base = mRank.iterator.toint()
            neg_inf = Float32(float("-inf"))

            for wg_const in cutlass.range_constexpr(2):
                if wg == wg_const:
                    acc_cons = acc0_consumer if wg_const == 0 else acc1_consumer
                    tAcc_slot = tAcc0 if wg_const == 0 else tAcc1
                    sBias_wg = sBias0 if wg_const == 0 else sBias1
                    sCnt_wg = sCnt0 if wg_const == 0 else sCnt1
                    sNan_wg = sNan0 if wg_const == 0 else sNan1
                    wg_bar = wg0_barrier if wg_const == 0 else wg1_barrier
                    tTR_tAcc = thr_t2r.partition_S(
                        cute.flat_divide(tAcc_slot, (BLOCK_M, _ROUTER_EPI_N))
                    )
                    pend_base[0] = Int32(0)
                    pend_base[1] = Int32(0)
                    pend_row[0] = Int64(-1)
                    has_prev[0] = Int32(0)
                    prev_h = Int32(-1)
                    head_has_nan = Int32(0)
                    cur_off = Int32(0)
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
                                    (_bias_is_nan_i32(b0) | _bias_is_nan_i32(b1)) != 0
                                ),
                                Int32(1),
                                Int32(0),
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
                        _nvfp4_sm100._tcgen05_fence_after()

                        if head_has_nan == 0:
                            self._select_topk_f32(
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
                                bk[k] = Int32(_I32_MIN)
                                be[k] = Int32(1 << 30)
                                bs[k] = Float32(0.0)
                            cute.copy(
                                tiled_t2r, tTR_tAcc[(None, None, None, 0, 0)], tTR_rAcc
                            )
                            cute.arch.fence_view_async_tmem_load()
                            for j in cutlass.range_constexpr(16):
                                score0 = _nvfp4_sm100._router_score(tTR_rAcc[j])
                                vkey0 = _nvfp4_sm100._router_key(score0, sBias_wg[j])
                                if cutlass.const_expr(j < K):
                                    _insert_tri_i32(bk, be, bs, vkey0, j, score0, j)
                                else:
                                    _nvfp4_sm100._router_insert(
                                        bk, be, bs, vkey0, j, score0, K, False
                                    )
                            sQ[0, tidx] = Int32(0)
                            thr0 = bk[K - 1]
                            mask0 = Int32(0)
                            for j in cutlass.range_constexpr(16, _ROUTER_EPI_N):
                                score0 = _nvfp4_sm100._router_score(tTR_rAcc[j])
                                vkey0 = _nvfp4_sm100._router_key(score0, sBias_wg[j])
                                sQ[j, tidx] = _nvfp4_sm100._f32_bits(score0)
                                mask0 = mask0 | cutlass.select_(
                                    vkey0 > thr0,
                                    Int32(1 << j if j < 31 else _I32_MIN),
                                    Int32(0),
                                )
                            if cute.arch.vote_any_sync(mask0 != 0):
                                low_cur = mask0 & (Int32(0) - mask0)
                                mask0 = mask0 ^ low_cur
                                jj_cur = cute.arch.popc(low_cur - 1) & (
                                    _ROUTER_EPI_N - 1
                                )
                                sc_cur = _nvfp4_sm100._bits_f32(sQ[jj_cur, tidx])
                                bi_cur = sBias_wg[jj_cur]
                                while cute.arch.vote_any_sync(mask0 != 0):
                                    low_nxt = mask0 & (Int32(0) - mask0)
                                    mask0 = mask0 ^ low_nxt
                                    jj_nxt = cute.arch.popc(low_nxt - 1) & (
                                        _ROUTER_EPI_N - 1
                                    )
                                    sc_nxt = _nvfp4_sm100._bits_f32(sQ[jj_nxt, tidx])
                                    bi_nxt = sBias_wg[jj_nxt]
                                    vq = cutlass.select_(
                                        low_cur != 0,
                                        _nvfp4_sm100._router_key(sc_cur, bi_cur),
                                        Int32(_I32_MIN),
                                    )
                                    _nvfp4_sm100._router_insert(
                                        bk, be, bs, vq, jj_cur, sc_cur, K, False
                                    )
                                    low_cur = low_nxt
                                    jj_cur = jj_nxt
                                    sc_cur = sc_nxt
                                    bi_cur = bi_nxt
                                vq = cutlass.select_(
                                    low_cur != 0,
                                    _nvfp4_sm100._router_key(sc_cur, bi_cur),
                                    Int32(_I32_MIN),
                                )
                                _nvfp4_sm100._router_insert(
                                    bk, be, bs, vq, jj_cur, sc_cur, K, False
                                )

                            for s in cutlass.range(1, self.n_sub, unroll=1):
                                cute.copy(
                                    tiled_t2r,
                                    tTR_tAcc[(None, None, None, 0, s)],
                                    tTR_rAcc,
                                )
                                cute.arch.fence_view_async_tmem_load()
                                if s == self.n_sub - 1:
                                    _nvfp4_sm100._tcgen05_fence_before()
                                    with cute.arch.elect_one():
                                        acc_full.release()
                                col0 = s * _ROUTER_EPI_N
                                thr = bk[K - 1]
                                mask = Int32(0)
                                for j in cutlass.range_constexpr(_ROUTER_EPI_N):
                                    score = _nvfp4_sm100._router_score(tTR_rAcc[j])
                                    vkey = _nvfp4_sm100._router_key(
                                        score, sBias_wg[col0 + j]
                                    )
                                    sQ[j, tidx] = _nvfp4_sm100._f32_bits(score)
                                    mask = mask | cutlass.select_(
                                        vkey > thr,
                                        Int32(1 << j if j < 31 else _I32_MIN),
                                        Int32(0),
                                    )
                                if cute.arch.vote_any_sync(mask != 0):
                                    low_cur = mask & (Int32(0) - mask)
                                    mask = mask ^ low_cur
                                    jj_cur = cute.arch.popc(low_cur - 1) & (
                                        _ROUTER_EPI_N - 1
                                    )
                                    sc_cur = _nvfp4_sm100._bits_f32(sQ[jj_cur, tidx])
                                    bi_cur = sBias_wg[col0 + jj_cur]
                                    while cute.arch.vote_any_sync(mask != 0):
                                        low_nxt = mask & (Int32(0) - mask)
                                        mask = mask ^ low_nxt
                                        jj_nxt = cute.arch.popc(low_nxt - 1) & (
                                            _ROUTER_EPI_N - 1
                                        )
                                        sc_nxt = _nvfp4_sm100._bits_f32(
                                            sQ[jj_nxt, tidx]
                                        )
                                        bi_nxt = sBias_wg[col0 + jj_nxt]
                                        vq = cutlass.select_(
                                            low_cur != 0,
                                            _nvfp4_sm100._router_key(sc_cur, bi_cur),
                                            Int32(_I32_MIN),
                                        )
                                        _nvfp4_sm100._router_insert(
                                            bk,
                                            be,
                                            bs,
                                            vq,
                                            col0 + jj_cur,
                                            sc_cur,
                                            K,
                                            False,
                                        )
                                        low_cur = low_nxt
                                        jj_cur = jj_nxt
                                        sc_cur = sc_nxt
                                        bi_cur = bi_nxt
                                    vq = cutlass.select_(
                                        low_cur != 0,
                                        _nvfp4_sm100._router_key(sc_cur, bi_cur),
                                        Int32(_I32_MIN),
                                    )
                                    _nvfp4_sm100._router_insert(
                                        bk, be, bs, vq, col0 + jj_cur, sc_cur, K, False
                                    )

                        t = my_tb * BLOCK_M + etidx
                        prev_off = cur_off ^ E
                        if has_prev[0] != 0:
                            sCnt_wg[prev_off + etidx] = pend_base[0]
                            sCnt_wg[prev_off + etidx + 128] = pend_base[1]
                        sCnt_wg[cur_off + etidx] = Int32(0)
                        sCnt_wg[cur_off + etidx + 128] = Int32(0)
                        wg_bar.arrive_and_wait()
                        if has_prev[0] != 0 and pend_row[0] >= 0:
                            _st_topk_i32_noalloc(
                                rank_base + pend_row[0] * (K * 4),
                                tuple(
                                    pend_rk[k] + sCnt_wg[prev_off + pend_e[k]]
                                    for k in range(K)
                                ),
                                top_k=K,
                                wide=self.wide_st,
                            )
                        if t < tokens:
                            for k in cutlass.range_constexpr(K):
                                pend_e[k] = be[k]
                                pend_rk[k] = cute.arch.atomic_add(
                                    sCnt_wg.iterator + (cur_off + be[k]),
                                    Int32(1),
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
                            row = Int64(t) * heads + h
                            byte_off = row * (K * 4)
                            _st_topk_i32_noalloc(
                                idx_base + byte_off,
                                tuple(be[k] for k in range(K)),
                                top_k=K,
                                wide=self.wide_st,
                            )
                            _st_topk_f32_noalloc(
                                prob_base + byte_off,
                                tuple(
                                    _nvfp4_sm100._div_full(bs[k], denom) * route_scale
                                    for k in range(K)
                                ),
                                top_k=K,
                                wide=self.wide_st,
                            )
                            pend_row[0] = row
                        else:
                            pend_row[0] = Int64(-1)
                        has_prev[0] = Int32(1)
                        u += 2
                    if has_prev[0] != 0:
                        tail_off = cur_off ^ E
                        sCnt_wg[tail_off + etidx] = pend_base[0]
                        sCnt_wg[tail_off + etidx + 128] = pend_base[1]
                        wg_bar.arrive_and_wait()
                        if pend_row[0] >= 0:
                            _st_topk_i32_noalloc(
                                rank_base + pend_row[0] * (K * 4),
                                tuple(
                                    pend_rk[k] + sCnt_wg[tail_off + pend_e[k]]
                                    for k in range(K)
                                ),
                                top_k=K,
                                wide=self.wide_st,
                            )
            epilogue_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()


@functools.cache
def _compiled_router_2cta_encode(
    dev: int, dim: int, experts: int, top_k: int, wide_st: bool
):
    maj, mn = _nvfp4_sm100._check_sm100(dev)
    out_align = 32 if (wide_st and top_k == 8) else 16
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    obj = CuteDslSm100Nvfp4Router2CtaEncodePeak(dim, experts, top_k, wide_st=wide_st)
    return cute.compile(
        obj,
        _nvfp4_sm100._fake_2d(cutlass.BFloat16, dim),
        _nvfp4_sm100._fake_2d(cutlass.BFloat16, dim),
        _nvfp4_sm100._fake_vec(Float32, 4),
        _nvfp4_sm100._fake_vec(Int32, out_align),
        _nvfp4_sm100._fake_vec(Float32, out_align),
        _nvfp4_sm100._fake_vec(Int32, 4),
        _nvfp4_sm100._fake_vec(Int32, out_align),
        _nvfp4_sm100._fake_2d(Uint8, dim // 2),
        _nvfp4_sm100._fake_2d(Uint8, dim // 16),
        _nvfp4_sm100._fake_vec(Int32, 4),
        Int32(1),
        Int32(1),
        Float32(1.0),
        Float32(1e-12),
        Int32(1),
        stream,
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{maj}{mn}a",
    )


def run_route_encode_2cta_nvfp4_sm100(
    x: torch.Tensor,
    router3: torch.Tensor,
    expert_bias: torch.Tensor,
    fc1_bound: torch.Tensor,
    top_k: int,
    route_scale: float,
    counts: torch.Tensor,
    ranks: torch.Tensor,
    idx: torch.Tensor,
    probs: torch.Tensor,
    *,
    norm_eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified 2-CTA 3-in-1 SM100 router + speculative NVFP4 encode + peak ((D=256, K=6) and (D=512, K=8))."""
    tokens, heads, dim, experts, dev = _nvfp4_sm100._validate_route_encode_inputs(
        x,
        router3,
        expert_bias,
        fc1_bound,
        top_k,
        route_scale,
        counts,
        ranks,
        idx,
        probs,
        norm_eps,
    )
    if (dim, experts, top_k) not in ((256, 256, 6), (512, 256, 8)):
        raise ValueError(
            f"2-CTA router supports (D=256, E=256, top_k=6) and (D=512, E=256, top_k=8); "
            f"got D={dim}, E={experts}, top_k={top_k}"
        )
    for name, buf in (("idx", idx), ("probs", probs), ("ranks", ranks)):
        if buf.data_ptr() % 16:
            raise ValueError(f"Expected 16-byte aligned {name}")
    target_device = x.device
    rows = tokens * heads

    aq = torch.empty((rows, dim // 2), dtype=torch.uint8, device=target_device)
    s_u8 = torch.empty((rows, dim // 16), dtype=torch.uint8, device=target_device)
    gain = torch.empty((2,), dtype=torch.float32, device=target_device)
    if tokens == 0:
        gain.fill_(1.0)
        return aq, s_u8.view(torch.float8_e4m3fn), gain

    flat = x.contiguous()
    if flat.data_ptr() % 16:
        flat = flat.clone()
    flat = flat.view(rows, dim)
    router_flat = router3.contiguous()
    if router_flat.data_ptr() % 16:
        router_flat = router_flat.clone()

    peak = torch.empty((1,), dtype=torch.int32, device=target_device)
    _plan_cute._memset0(peak)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    units = heads * ((tokens + 2 * BLOCK_M - 1) // (2 * BLOCK_M))
    num_clusters = max(1, min(sms // 2, units))
    wide_st = (
        top_k == 8
        and idx.data_ptr() % 32 == 0
        and probs.data_ptr() % 32 == 0
        and ranks.data_ptr() % 32 == 0
    )
    _compiled_router_2cta_encode(dev, dim, experts, top_k, wide_st)(
        flat,
        router_flat.view(-1, dim),
        expert_bias.contiguous().reshape(-1),
        idx.view(-1),
        probs.view(-1),
        counts.view(-1),
        ranks.view(-1),
        aq,
        s_u8,
        peak,
        int(tokens),
        int(heads),
        float(route_scale),
        float(norm_eps),
        int(num_clusters),
    )
    rows_per_cta = 16 if dim == 256 else 8
    grid_re = max(1, min((rows + rows_per_cta - 1) // rows_per_cta, sms * 8))
    _nvfp4_sm100._compiled_gain_reencode(dev, dim)(
        flat, aq, s_u8, peak, fc1_bound.reshape(1), gain, int(rows), int(grid_re)
    )
    return aq, s_u8.view(torch.float8_e4m3fn), gain
