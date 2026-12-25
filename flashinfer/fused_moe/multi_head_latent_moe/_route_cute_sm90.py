# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM90 (Hopper) persistent wgmma router of the multi-head latent MoE (CuTe DSL).

Same contract and numerics as :mod:`._route_cute`, replacing legacy ``mma.sync`` (which spills local
registers under ``min_blocks=2`` on SM90) with TMA + ``wgmma.m64nEPk16``:

- 1-wave tactic selection (:func:`select_router_sm90_tactic`): ``bm=64, cluster_m=1`` (1 consumer
  warpgroup, 256 threads) when 64-row tiles fit in one SM wave, otherwise ``bm=128, cluster_m=2``
  (2 consumer warpgroups, 384 threads) with 2-CTA TMA multicast of weight tiles ``sB``.
- Accumulation order: per 64-wide ``d`` chunk, ``hi`` / ``mid`` / ``lo`` bf16 terms in one fp32
  accumulator.
- Epilogue: ``ex2.approx.ftz`` + ``rcp.approx.ftz`` sigmoid + bias -> order-preserving int32 keys,
  exact 4-lane quad ``K``-th threshold early-out with bitmask scatter through ``sQ``, CTA-aggregated
  shared-memory rank atomics, and global output stores. Both ``bm=64`` and ``bm=128`` execute the
  same per-64-row wgmma and top-k math, so outputs are bitwise identical across the ``bm`` threshold.
"""

import functools

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ._route_cute import (
    _I32_MIN,
    _asm_f32,
    _bits_f32,
    _div_full,
    _f32_bits,
    _fake_rows,
    _fake_vec,
)
from ._sm90_kernels import _K_MAJOR

BK = 64
SQ_ROWS = 16


@dsl_user_op
def _ex2_ftz(a, *, loc=None, ip=None):
    return _asm_f32(
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
    )


@dsl_user_op
def _rcp_ftz(a, *, loc=None, ip=None):
    return _asm_f32(
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
    )


def _insert_local(lk, le, ls, key, col, sc, top_k):
    """Insert ``(key, col, sc)`` into a per-lane sorted top-k list (ascending expert tie-break)."""
    gt = [key > lk[kk] for kk in range(top_k)]
    for kk in range(top_k - 1, 0, -1):
        lk[kk] = cutlass.select_(
            gt[kk - 1], lk[kk - 1], cutlass.select_(gt[kk], key, lk[kk])
        )
        le[kk] = cutlass.select_(
            gt[kk - 1], le[kk - 1], cutlass.select_(gt[kk], col, le[kk])
        )
        ls[kk] = cutlass.select_(
            gt[kk - 1], ls[kk - 1], cutlass.select_(gt[kk], sc, ls[kk])
        )
    lk[0] = cutlass.select_(gt[0], key, lk[0])
    le[0] = cutlass.select_(gt[0], col, le[0])
    ls[0] = cutlass.select_(gt[0], sc, ls[0])


def _quad_kth_key(lk, le, top_k):
    """Compute the exact K-th largest key across the 4 lanes owning one row."""
    ptr = cutlass.Int32(0)
    kth = cutlass.Int32(_I32_MIN)
    for _kk in range(top_k):
        hk, he = lk[0], le[0]
        for jj in range(1, top_k):
            eq = ptr == jj
            hk = cutlass.select_(eq, lk[jj], hk)
            he = cutlass.select_(eq, le[jj], he)
        bk, be = hk, he
        for xor_m in range(2):
            off = 1 << xor_m
            ok = cute.arch.shuffle_sync_bfly(bk, offset=off)
            oe = cute.arch.shuffle_sync_bfly(be, offset=off)
            take = (ok > bk) | ((ok == bk) & (oe < be))
            bk = cutlass.select_(take, ok, bk)
            be = cutlass.select_(take, oe, be)
        if he == be:
            ptr = ptr + 1
        kth = bk
    return kth


class _RouterSm90:
    """Hopper persistent TMA + ``wgmma.m64nEPk16`` router with ``bm`` in ``{64, 128}``."""

    def __init__(
        self,
        dim: int,
        experts: int,
        top_k: int,
        normalize: bool = True,
        rank: bool = True,
        bm: int = 128,
        cluster_m: int = 2,
    ):
        if dim % BK != 0 or dim <= 0:
            raise ValueError(f"dim must be a positive multiple of {BK}, got {dim}")
        if not (1 <= experts <= 256 and 1 <= top_k <= min(experts, 16)):
            raise ValueError(
                f"SM90 wgmma router requires 1 <= E <= 256 and 1 <= top_k <= min(E, 16); got E={experts}, K={top_k}"
            )
        if bm not in (64, 128) or cluster_m not in (1, 2):
            raise ValueError(
                f"expected bm in (64, 128) and cluster_m in (1, 2), got bm={bm}, cluster_m={cluster_m}"
            )
        self.dim = dim
        self.experts = experts
        self.top_k = top_k
        self.normalize = normalize
        self.rank = rank
        self.bm = bm
        self.cluster_m = cluster_m
        self.num_consumer_wgs = bm // 64
        self.consumer_threads = 128 * self.num_consumer_wgs
        self.ep = ((experts + 63) // 64) * 64
        self.chunks = dim // BK
        self.a_stages = 2
        self.b_stages = 5
        self.init_v2 = min(8, self.ep // 8)
        self.threads = 128 + self.consumer_threads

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
        D, E, EP, bm, cm = self.dim, self.experts, self.ep, self.bm, self.cluster_m
        mX3 = cute.make_tensor(
            mX.iterator,
            cute.make_layout(
                (tokens, D, heads), stride=(cute.assume(heads * D, divby=BK), 1, D)
            ),
        )
        mW3 = cute.make_tensor(
            mW.iterator, cute.make_layout((E, D, 3 * heads), stride=(D, 1, E * D))
        )
        mma = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _K_MAJOR,
            _K_MAJOR,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(64, EP),
        )
        a_smem_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR,
            (bm, EP, BK),
            cutlass.BFloat16,
            self.a_stages,
        )
        b_smem_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR,
            (bm, EP, BK),
            cutlass.BFloat16,
            self.b_stages,
        )
        a_tile = cute.slice_(a_smem_layout, (None, None, 0))
        b_tile = cute.slice_(b_smem_layout, (None, None, 0))
        tma_atom_a, tma_a = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mX3, a_tile, (bm, BK)
        )
        b_op = (
            cpasync.CopyBulkTensorTileG2SOp()
            if cm == 1
            else cpasync.CopyBulkTensorTileG2SMulticastOp()
        )
        tma_atom_b, tma_b = cpasync.make_tiled_tma_atom(
            b_op, mW3, b_tile, (EP, BK), num_multicast=cm
        )

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.a_stages * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
            sBias: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, EP], 16]
            sCnt: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, EP], 16]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(a_smem_layout)],
                1024,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(b_smem_layout)],
                1024,
            ]
            sQ: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, SQ_ROWS * self.consumer_threads],
                1024,
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            tma_atom_a,
            tma_a,
            tma_atom_b,
            tma_b,
            mBias,
            mIdx,
            mProb,
            mCnt,
            mRank,
            tokens,
            heads,
            route_scale,
            norm_eps,
            mma,
            a_smem_layout,
            b_smem_layout,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(cm, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_a,
        mA,
        tma_atom_b,
        mB,
        mBias,
        mIdx,
        mProb,
        mCnt,
        mRank,
        tokens,
        heads,
        route_scale,
        norm_eps,
        mma,
        a_smem_layout,
        b_smem_layout,
    ):
        E, EP, K, bm, cm = self.experts, self.ep, self.top_k, self.bm, self.cluster_m
        num_cwg = self.num_consumer_wgs
        cthr = self.consumer_threads
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = warp_idx // 4
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        cta_rank = (
            cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            if cutlass.const_expr(cm > 1)
            else cutlass.Int32(0)
        )
        cluster_id = bidx // cm
        num_clusters = gdim // cm

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        a_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=self.a_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 4 * num_cwg
            ),
            tx_count=bm * BK * 2,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        b_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.b_mbar.data_ptr(),
            num_stages=self.b_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 4 * num_cwg * cm
            ),
            tx_count=EP * BK * 2,
            cta_layout_vmnk=cute.make_layout((1, cm, 1, 1)),
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(cm, 1), is_relaxed=True)

        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        sBias = storage.sBias.get_tensor(cute.make_layout(EP))
        sCnt = storage.sCnt.get_tensor(cute.make_layout(EP))
        sQ = storage.sQ.get_tensor(cute.make_layout((SQ_ROWS, cthr), stride=(cthr, 1)))

        gA = cute.local_tile(mA, (bm, BK), (None, None, None))
        gB = cute.local_tile(mB, (EP, BK), (0, None, None))
        tAs, tAg = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA, 0, 2),
        )
        tBs, tBg = cpasync.tma_partition(
            tma_atom_b,
            cta_rank,
            cute.make_layout(cm),
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB, 0, 2),
        )
        pipeline_init_wait(cluster_shape_mn=(cm, 1))

        num_t_tiles = (tokens + bm - 1) // bm
        num_t_groups = (num_t_tiles + cm - 1) // cm
        total_groups = heads * num_t_groups

        if wg_idx == 0:
            cute.arch.setmaxregister_decrease(40)
            if warp_idx == 0:
                a_st = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.a_stages
                )
                b_st = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.b_stages
                )
                grp = cluster_id
                while grp < total_groups:
                    bx_g = grp // heads
                    h = grp % heads
                    bx = cutlass.min(bx_g * cm + cta_rank, num_t_tiles - 1)
                    for c in cutlass.range_constexpr(self.chunks):
                        a_pipe.producer_acquire(a_st)
                        cute.copy(
                            tma_atom_a,
                            tAg[(None, bx, c, h)],
                            tAs[(None, a_st.index)],
                            tma_bar_ptr=a_pipe.producer_get_barrier(a_st),
                        )
                        a_pipe.producer_commit(a_st)
                        a_st.advance()
                        for term in cutlass.range_constexpr(3):
                            b_pipe.producer_acquire(b_st)
                            bar = b_pipe.producer_get_barrier(b_st)
                            if cutlass.const_expr(cm == 1):
                                cute.copy(
                                    tma_atom_b,
                                    tBg[(None, c, term * heads + h)],
                                    tBs[(None, b_st.index)],
                                    tma_bar_ptr=bar,
                                )
                            else:
                                cute.copy(
                                    tma_atom_b,
                                    tBg[(None, c, term * heads + h)],
                                    tBs[(None, b_st.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=cutlass.Int16(3),
                                )
                            b_pipe.producer_commit(b_st)
                            b_st.advance()
                    grp += num_clusters
                a_pipe.producer_tail(a_st)
                b_pipe.producer_tail(b_st)

        if wg_idx > 0:
            cute.arch.setmaxregister_increase(232)
            mwg = wg_idx - 1
            ctid = tidx - 128
            lane = tidx & 31
            warp_in_wg = warp_idx & 3
            q = lane & 3
            row_base = 64 * mwg + 16 * warp_in_wg + (lane >> 2)

            thr = mma.get_slice(tidx & 127)
            if cutlass.const_expr(num_cwg == 2):
                sA_w = cute.local_tile(sA, (64, BK), (None, 0, None))[
                    (None, None, mwg, None)
                ]
            else:
                sA_w = sA
            tCrA = mma.make_fragment_A(thr.partition_A(sA_w))
            tCrB = mma.make_fragment_B(thr.partition_B(sB))
            acc = thr.make_fragment_C(thr.partition_shape_C((64, EP)))

            a_rd = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.a_stages
            )
            a_rl = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.a_stages
            )
            b_rd = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.b_stages
            )
            b_rl = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.b_stages
            )

            grp = cluster_id
            while grp < total_groups:
                bx_g = grp // heads
                h = grp % heads
                bx_logical = bx_g * cm + cta_rank
                t0 = bx_logical * bm
                hE = h * E

                for c in cutlass.range_constexpr(self.chunks):
                    a_pipe.consumer_wait(a_rd)
                    for term in cutlass.range_constexpr(3):
                        b_pipe.consumer_wait(b_rd)
                        warpgroup.fence()
                        for k in cutlass.range_constexpr(4):
                            if cutlass.const_expr(c == 0 and term == 0 and k == 0):
                                mma.set(warpgroup.Field.ACCUMULATE, False)
                            cute.gemm(
                                mma,
                                acc,
                                tCrA[(None, None, k, a_rd.index)],
                                tCrB[(None, None, k, b_rd.index)],
                                acc,
                            )
                            mma.set(warpgroup.Field.ACCUMULATE, True)
                        warpgroup.commit_group()
                        b_rd.advance()
                        step_idx = c * 3 + term
                        if cutlass.const_expr(step_idx >= 2):
                            warpgroup.wait_group(2)
                            b_pipe.consumer_release(b_rl)
                            b_rl.advance()
                            if cutlass.const_expr((step_idx - 2) % 3 == 2):
                                a_pipe.consumer_release(a_rl)
                                a_rl.advance()
                    a_rd.advance()
                warpgroup.wait_group(1)
                b_pipe.consumer_release(b_rl)
                b_rl.advance()
                warpgroup.wait_group(0)
                b_pipe.consumer_release(b_rl)
                b_rl.advance()
                a_pipe.consumer_release(a_rl)
                a_rl.advance()

                if t0 < tokens:
                    cute.arch.barrier(barrier_id=1, number_of_threads=cthr)
                    for step in cutlass.range_constexpr((EP + cthr - 1) // cthr):
                        idx_e = ctid + step * cthr
                        if idx_e < EP:
                            sCnt[idx_e] = cutlass.Int32(0)
                            sBias[idx_e] = (
                                mBias[hE + idx_e] if idx_e < E else cutlass.Float32(0.0)
                            )
                    cute.arch.barrier(barrier_id=1, number_of_threads=cthr)

                    n_groups = EP // 8
                    v2_step = SQ_ROWS // 2
                    jj_mask = SQ_ROWS - 1
                    win_e = cute.make_rmem_tensor((2, K), cutlass.Int32)
                    win_p = cute.make_rmem_tensor((2, K), cutlass.Float32)
                    win_rk = cute.make_rmem_tensor((2, K), cutlass.Int32)
                    lk = cute.make_rmem_tensor((K,), cutlass.Int32)
                    le = cute.make_rmem_tensor((K,), cutlass.Int32)
                    ls = cute.make_rmem_tensor((K,), cutlass.Float32)

                    for rh in cutlass.range_constexpr(2):
                        for kk in cutlass.range_constexpr(K):
                            lk[kk] = cutlass.Int32(_I32_MIN)
                            le[kk] = cutlass.Int32(1 << 30)
                            ls[kk] = cutlass.Float32(0.0)

                        for v2 in cutlass.range_constexpr(self.init_v2):
                            for v0 in cutlass.range_constexpr(2):
                                col = 8 * v2 + 2 * q + v0
                                sc = _rcp_ftz(
                                    1.0
                                    + _ex2_ftz(
                                        acc[4 * v2 + 2 * rh + v0] * -1.4426950408889634
                                    )
                                )
                                key = cutlass.Int32(_I32_MIN)
                                if col < E:
                                    bits = _f32_bits(sc + sBias[col])
                                    key = bits ^ ((bits >> 31) & 0x7FFFFFFF)
                                _insert_local(lk, le, ls, key, col, sc, K)

                        for b_start in cutlass.range_constexpr(
                            self.init_v2, n_groups, v2_step
                        ):
                            b_end = min(b_start + v2_step, n_groups)
                            kth_key = _quad_kth_key(lk, le, K)
                            mask = cutlass.Int32(0)
                            for v2 in cutlass.range_constexpr(b_start, b_end):
                                for v0 in cutlass.range_constexpr(2):
                                    j = 2 * (v2 - b_start) + v0
                                    col = 8 * v2 + 2 * q + v0
                                    sc = _rcp_ftz(
                                        1.0
                                        + _ex2_ftz(
                                            acc[4 * v2 + 2 * rh + v0]
                                            * -1.4426950408889634
                                        )
                                    )
                                    key = cutlass.Int32(_I32_MIN)
                                    if col < E:
                                        bits = _f32_bits(sc + sBias[col])
                                        key = bits ^ ((bits >> 31) & 0x7FFFFFFF)
                                    sQ[j, ctid] = _f32_bits(sc)
                                    mask = mask | cutlass.select_(
                                        key > kth_key,
                                        cutlass.Int32(1 << j),
                                        cutlass.Int32(0),
                                    )
                            while cute.arch.vote_any_sync(mask != 0):
                                low = mask & (cutlass.Int32(0) - mask)
                                mask = mask ^ low
                                jj = cute.arch.popc(low - 1) & jj_mask
                                col_q = 8 * (b_start + (jj >> 1)) + 2 * q + (jj & 1)
                                sc_q = _bits_f32(sQ[jj, ctid])
                                key_q = cutlass.Int32(_I32_MIN)
                                if low != 0 and col_q < E:
                                    bits_q = _f32_bits(sc_q + sBias[col_q])
                                    key_q = bits_q ^ ((bits_q >> 31) & 0x7FFFFFFF)
                                _insert_local(lk, le, ls, key_q, col_q, sc_q, K)

                        ptr = cutlass.Int32(0)
                        total = cutlass.Float32(0.0)
                        for kk in cutlass.range_constexpr(K):
                            hk, he, hs = lk[0], le[0], ls[0]
                            for jj in cutlass.range_constexpr(1, K):
                                eq = ptr == jj
                                hk = cutlass.select_(eq, lk[jj], hk)
                                he = cutlass.select_(eq, le[jj], he)
                                hs = cutlass.select_(eq, ls[jj], hs)
                            bk, be, bs = hk, he, hs
                            for xor_m in cutlass.range_constexpr(2):
                                off = 1 << xor_m
                                ok = cute.arch.shuffle_sync_bfly(bk, offset=off)
                                oe = cute.arch.shuffle_sync_bfly(be, offset=off)
                                os_ = cute.arch.shuffle_sync_bfly(bs, offset=off)
                                take = (ok > bk) | ((ok == bk) & (oe < be))
                                bk = cutlass.select_(take, ok, bk)
                                be = cutlass.select_(take, oe, be)
                                bs = cutlass.select_(take, os_, bs)
                            if he == be:
                                ptr = ptr + 1
                            win_e[rh, kk] = be
                            win_p[rh, kk] = bs
                            total = total + cute.arch.fmax(bs, -bs)

                        denom = cute.arch.fmax(total, norm_eps)
                        for kk in cutlass.range_constexpr(K):
                            p_val = win_p[rh, kk]
                            if cutlass.const_expr(self.normalize):
                                p_val = _div_full(p_val, denom)
                            win_p[rh, kk] = p_val * route_scale

                    if cutlass.const_expr(self.rank):
                        if q == 0:
                            for rh in cutlass.range_constexpr(2):
                                t = t0 + row_base + 8 * rh
                                if t < tokens:
                                    for kk in cutlass.range_constexpr(K):
                                        win_rk[rh, kk] = cute.arch.atomic_add(
                                            sCnt.iterator + win_e[rh, kk],
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                        cute.arch.barrier(barrier_id=1, number_of_threads=cthr)
                        for step in cutlass.range_constexpr((EP + cthr - 1) // cthr):
                            idx_e = ctid + step * cthr
                            if idx_e < EP:
                                n_e = sCnt[idx_e]
                                if n_e > 0:
                                    sCnt[idx_e] = cute.arch.atomic_add(
                                        mCnt.iterator + (hE + idx_e),
                                        n_e,
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                        cute.arch.barrier(barrier_id=1, number_of_threads=cthr)

                    if q == 0:
                        for rh in cutlass.range_constexpr(2):
                            t = t0 + row_base + 8 * rh
                            if t < tokens:
                                slot0 = (cutlass.Int64(t) * heads + h) * K
                                for kk in cutlass.range_constexpr(K):
                                    e_sel = win_e[rh, kk]
                                    mIdx[slot0 + kk] = e_sel
                                    mProb[slot0 + kk] = win_p[rh, kk]
                                    if cutlass.const_expr(self.rank):
                                        mRank[slot0 + kk] = win_rk[rh, kk] + sCnt[e_sel]

                grp += num_clusters

        if cutlass.const_expr(cm > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()


def select_router_sm90_tactic(tokens: int, heads: int, sms: int) -> tuple[int, int]:
    """Select ``(bm, cluster_m)`` by 1-wave SM fit: ``(64, 1)`` if 64-row tiles fit in one wave, else ``(128, 2)``."""
    if heads * ((tokens + 63) // 64) <= sms:
        return (64, 1)
    return (128, 2)


@functools.cache
def compiled_sm90(
    dim: int,
    experts: int,
    top_k: int,
    normalize: bool,
    rank: bool,
    bm: int,
    cluster_m: int,
):
    return cute.compile(
        _RouterSm90(
            dim,
            experts,
            top_k,
            normalize=normalize,
            rank=rank,
            bm=bm,
            cluster_m=cluster_m,
        ),
        _fake_rows(cutlass.BFloat16, dim),
        _fake_rows(cutlass.BFloat16, dim),
        _fake_vec(cutlass.Float32),
        _fake_vec(cutlass.Int32),
        _fake_vec(cutlass.Float32),
        _fake_vec(cutlass.Int32),
        _fake_vec(cutlass.Int32),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Float32(1.0),
        cutlass.Float32(1e-12),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --gpu-arch=sm_90a",
    )
