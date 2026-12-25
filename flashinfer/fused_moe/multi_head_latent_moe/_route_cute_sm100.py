# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM100 (B200) router of the multi-head latent MoE: tcgen05 MMA, one thread per token row in the epilogue (CuTe DSL).

Same contract and numerics as :mod:`._route_cute` (whose mma.sync kernel runs at the legacy-MMA rate on SM100, ~1/8 of tcgen05):

- tile = (head, 128 tokens), heads fastest; persistent CTAs, 320 threads: warps 0-7 epilogue (two warpgroups), warp 8 MMA,
  warp 9 TMA producer.
- TMA: x chunks [128 tokens x 64 d] (ring, x is a (T, D, H) view of [T, H, D]) and weight units [E_pad experts x 64 d] of
  one term (ring), 128-byte swizzle.
- MMA: tcgen05 128 x E_pad x 16, fp32 accumulators in TMEM (two stages: a tile's epilogue overlaps the next tile's MMAs), in
  the order d chunk -> term (hi, mid, lo) -> 4 k16 steps (the portable kernel's order: the two kernels select bitwise alike).
- epilogue: tcgen05.ld 32 columns at a time, one thread = one token row, the two warpgroups take alternate 32-column subtiles
  (a rolled loop, which keeps the code in the instruction cache): sigmoid (ex2.approx, div.full) + bias -> int32 key, running
  top-k by an insertion network in registers (experts in ascending order, strict compares: lowest index on ties). The first
  subtile is inserted key by key; in the later ones only keys above the current K-th key are inserted (the others cannot enter
  the list), found through shared memory and a per-thread bit mask. Warpgroup 1 hands its list to warpgroup 0 through shared
  memory, which merges it (key, then expert index) and writes probs and idx. The rank atomics of a tile are stored one tile later, so the
  epilogue never waits on an atomic's round trip.
"""

import functools

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from cutlass.cutlass_dsl import dsl_user_op

from ._route_cute import _I32_MIN, _asm_f32, _bits_f32, _div_full, _ex2, _f32_bits

BM = 128
BK = 64
EPI_N = 32
SMEM_CAPACITY = 232448
_RESERVED = 2048


def _insert(bk, be, bs, c, v, e, score, K, lex):
    """Insert key ``v`` of expert ``e`` into the sorted list ``c`` of (bk, be, bs) (key descending, expert ascending). With
    ``lex=False`` the experts arrive in ascending order, so a strict key compare keeps the lowest index first on ties."""
    gt = []
    for q in range(K):
        if lex:
            gt.append(cutlass.select_(v == bk[c, q], e < be[c, q], v > bk[c, q]))
        else:
            gt.append(v > bk[c, q])
    ev = cutlass.Int32(e)
    for q in range(K - 1, 0, -1):
        bk[c, q] = cutlass.select_(
            gt[q - 1], bk[c, q - 1], cutlass.select_(gt[q], v, bk[c, q])
        )
        be[c, q] = cutlass.select_(
            gt[q - 1], be[c, q - 1], cutlass.select_(gt[q], ev, be[c, q])
        )
        bs[c, q] = cutlass.select_(
            gt[q - 1], bs[c, q - 1], cutlass.select_(gt[q], score, bs[c, q])
        )
    bs[c, 0] = cutlass.select_(gt[0], score, bs[c, 0])
    bk[c, 0] = cutlass.select_(gt[0], v, bk[c, 0])
    be[c, 0] = cutlass.select_(gt[0], ev, be[c, 0])


@dsl_user_op
def _ex2_ftz(a, *, loc=None, ip=None):
    return _asm_f32(
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
    )


def _score(acc, ftz=False):
    e = _ex2_ftz(acc * -1.4426950408889634) if ftz else _ex2(acc * -1.4426950408889634)
    return _div_full(1.0, 1.0 + e)


def _key(score, bias):
    bits = _f32_bits(score + bias)
    return bits ^ ((bits >> 31) & 0x7FFFFFFF)


def _key_insert_all(bk, be, bs, acc, bias, col0, E, EP, K, chains, ftz=False):
    for j in range(EPI_N):
        col = col0 + j
        score = _score(acc[j], ftz)
        v = _key(score, bias[j])
        if EP != E:
            v = cutlass.select_(col < E, v, cutlass.Int32(_I32_MIN))
        _insert(bk, be, bs, j % chains, v, col, score, K, False)


class _RouterSm100:
    def __init__(
        self,
        dim: int,
        experts: int,
        top_k: int,
        normalize: bool,
        rank: bool,
        epi_wgs=2,
        chains=1,
        queue=True,
        sub_unroll=1,
        ftz=True,
    ):
        self.D, self.E, self.K = dim, experts, top_k
        self.EP = (experts + EPI_N - 1) // EPI_N * EPI_N
        self.normalize, self.rank = normalize, rank
        self.chunks = dim // BK
        self.mma_tiler = (BM, self.EP, BK)
        self.epi_wgs = epi_wgs if (self.EP // EPI_N) % epi_wgs == 0 else 1
        self.queue, self.ftz = queue, ftz
        self.chains = 1 if queue else chains
        self.n_sub = self.EP // EPI_N // self.epi_wgs  # subtiles per epilogue warpgroup
        self.sub_unroll = sub_unroll or self.n_sub  # 0: fully unrolled subtile loop
        self.nlist = max(1, self.epi_wgs - 1)
        self.a_stages = min(self.chunks, 4)
        b_bytes = self.EP * BK * 2
        lists_bytes = self.nlist * BM * (3 * top_k + 1) * 4 + 16
        if queue:  # per-thread score stash of a subtile
            lists_bytes += EPI_N * 128 * self.epi_wgs * 4 + 16
        self.b_stages = min(
            8,
            (SMEM_CAPACITY - _RESERVED - lists_bytes - self.a_stages * BM * BK * 2)
            // b_bytes,
        )
        if self.b_stages < 2:
            raise ValueError(
                f"router tile of E={experts} experts does not fit shared memory"
            )
        self.acc_stages = 2
        self.vec_bias = experts == self.EP and experts % 4 == 0
        self.epi_warps = tuple(range(4 * self.epi_wgs))
        self.mma_warp = 4 * self.epi_wgs
        self.tma_warp = self.mma_warp + 1
        self.threads = 32 * (self.tma_warp + 1)
        self.tmem_cols = (
            512 if 2 * self.EP > 256 else (256 if 2 * self.EP > 128 else 128)
        )

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,  # (T * H, D) bf16
        mW: cute.Tensor,  # (3 * H * E, D) bf16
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
        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id,)
        )
        # x [T, H, D] as (T, D, H); router3 [3, H, E, D] as (E, D, 3H)
        mX3 = cute.make_tensor(
            mX.iterator,
            cute.make_layout(
                (tokens, D, heads), stride=(cute.assume(heads * D, divby=BK), 1, D)
            ),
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
            lists: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, self.nlist * BM * (3 * self.K + 1)],
                16,
            ]
            qbuf: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Int32, EPI_N * 128 * self.epi_wgs if self.queue else 1
                ],
                16,
            ]

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sList = storage.lists.get_tensor(
            cute.make_layout(self.nlist * BM * (3 * K + 1))
        )
        sQ = storage.qbuf.get_tensor(
            cute.make_layout(
                (EPI_N, 128 * self.epi_wgs) if self.queue else 1,
                stride=(128 * self.epi_wgs, 1) if self.queue else 1,
            )
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=32 * (1 + len(self.epi_warps))
        )
        epilogue_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=32 * len(self.epi_warps)
        )
        list_full = pipeline.NamedBarrier(
            barrier_id=3, num_threads=128 * self.epi_wgs
        )  # partial lists of warpgroups 1.. written
        list_empty = pipeline.NamedBarrier(
            barrier_id=4, num_threads=128 * self.epi_wgs
        )  # ... and merged by warpgroup 0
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
            rB = cute.make_rmem_tensor((EPI_N,), cutlass.Float32)
            # CH independent running top-k lists per thread (columns j % CH), merged at the end: more ILP than one chain
            bk = cute.make_rmem_tensor((self.chains, K), cutlass.Int32)
            be = cute.make_rmem_tensor((self.chains, K), cutlass.Int32)
            bs = cute.make_rmem_tensor((self.chains, K), cutlass.Float32)
            sL = cute.make_tensor(
                sList.iterator,
                cute.make_layout(
                    (BM, 3 * K, self.nlist),
                    stride=(3 * K + 1, 1, BM * (3 * K + 1)),
                ),
            )
            pend_rk = cute.make_rmem_tensor((K,), cutlass.Int32)
            pend_row = cute.make_rmem_tensor((1,), cutlass.Int64)
            pend_row[0] = cutlass.Int64(-1)
            n_sub = self.n_sub
            tile = bidx
            while tile < num_tiles:
                tb = tile // heads
                h = tile - tb * heads
                hE = h * E
                acc_full = acc_consumer.wait_and_advance()
                tAcc = tCtAcc_base[((None, None), 0, 0, acc_full.index)]
                tTR_tAcc = thr_t2r.partition_S(cute.flat_divide(tAcc, (BM, EPI_N)))
                for c in cutlass.range_constexpr(self.chains):
                    for k in cutlass.range_constexpr(K):
                        bk[c, k] = cutlass.Int32(_I32_MIN)
                        be[c, k] = cutlass.Int32(1 << 30)
                        bs[c, k] = 0.0
                # a rolled loop over this warpgroup's subtiles (ascending columns): the fully unrolled one is ~4x the code
                # and the epilogue warps stalled on instruction fetch
                for si in cutlass.range(n_sub, unroll=self.sub_unroll):
                    s = si * self.epi_wgs + wg
                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, s)], tTR_rAcc)
                    cute.arch.fence_view_async_tmem_load()
                    if si == n_sub - 1:
                        with cute.arch.elect_one():
                            acc_full.release()
                    col0 = s * EPI_N
                    if cutlass.const_expr(self.vec_bias):
                        gB = cute.make_tensor(
                            mBias.iterator + cute.assume(hE + col0, divby=4),
                            cute.make_layout(EPI_N),
                        )
                        cute.autovec_copy(gB, rB)
                    else:
                        for j in cutlass.range_constexpr(EPI_N):
                            rB[j] = 0.0
                            if col0 + j < E:
                                rB[j] = mBias[hE + col0 + j]
                    if cutlass.const_expr(not self.queue):
                        _key_insert_all(
                            bk,
                            be,
                            bs,
                            tTR_rAcc,
                            rB,
                            col0,
                            E,
                            self.EP,
                            K,
                            self.chains,
                            self.ftz,
                        )
                    elif si == 0:
                        _key_insert_all(
                            bk, be, bs, tTR_rAcc, rB, col0, E, self.EP, K, 1, self.ftz
                        )
                    else:
                        # threshold early-out: a key <= the current K-th key cannot enter the list (thresholds only
                        # rise, and with the experts in ascending order it loses every tie), so inserting it is a
                        # no-op. Scores go to shared memory, candidates to a bit mask; the warp then inserts each
                        # thread's candidates in ascending column order, as many rounds as its busiest thread needs.
                        thr = bk[0, K - 1]
                        mask = cutlass.Int32(0)
                        for j in cutlass.range_constexpr(EPI_N):
                            score = _score(tTR_rAcc[j], self.ftz)
                            v = _key(score, rB[j])
                            if cutlass.const_expr(self.EP != E):
                                v = cutlass.select_(
                                    col0 + j < E, v, cutlass.Int32(_I32_MIN)
                                )
                            sQ[j, tidx] = _f32_bits(score)
                            mask = mask | cutlass.select_(
                                v > thr,
                                cutlass.Int32(1 << j if j < 31 else _I32_MIN),
                                cutlass.Int32(0),
                            )
                        while cute.arch.vote_any_sync(mask != 0):
                            low = mask & (cutlass.Int32(0) - mask)
                            mask = mask ^ low
                            jj = cute.arch.popc(low - 1) & (EPI_N - 1)
                            score = _bits_f32(sQ[jj, tidx])
                            bias = cutlass.Float32(0.0)
                            if low != 0:
                                bias = mBias[hE + col0 + jj]
                            vq = cutlass.select_(
                                low != 0, _key(score, bias), cutlass.Int32(_I32_MIN)
                            )
                            _insert(bk, be, bs, 0, vq, col0 + jj, score, K, False)
                for c in cutlass.range_constexpr(1, self.chains):
                    for k in cutlass.range_constexpr(K):
                        _insert(bk, be, bs, 0, bk[c, k], be[c, k], bs[c, k], K, True)
                if cutlass.const_expr(self.epi_wgs > 1):
                    if wg > 0:
                        for k in cutlass.range_constexpr(K):
                            sL[etidx, k, wg - 1] = bk[0, k]
                            sL[etidx, K + k, wg - 1] = be[0, k]
                            sL[etidx, 2 * K + k, wg - 1] = _f32_bits(bs[0, k])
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
                                    0,
                                    sL[etidx, k, w],
                                    sL[etidx, K + k, w],
                                    _bits_f32(sL[etidx, 2 * K + k, w]),
                                    K,
                                    True,
                                )
                        list_empty.arrive()
                t = tb * BM + etidx
                if cutlass.const_expr(self.rank):
                    # ranks of the previous tile: their atomics have returned by now (stores never wait on a fresh atomic)
                    if wg == 0 and pend_row[0] >= 0:
                        for k in cutlass.range_constexpr(K):
                            mRank[pend_row[0] * K + k] = pend_rk[k]
                    pend_row[0] = cutlass.Int64(-1)
                if wg == 0 and t < tokens:
                    total = bs[0, 0]
                    for k in cutlass.range_constexpr(1, K):
                        total = total + bs[0, k]
                    row = cutlass.Int64(t) * heads + h
                    for k in cutlass.range_constexpr(K):
                        score = bs[0, k]
                        p = score
                        if cutlass.const_expr(self.normalize):
                            p = _div_full(score, cute.arch.fmax(total, norm_eps))
                        mIdx[row * K + k] = be[0, k]
                        mProb[row * K + k] = p * route_scale
                    if cutlass.const_expr(self.rank):
                        for k in cutlass.range_constexpr(K):
                            pend_rk[k] = cute.arch.atomic_add(
                                mCnt.iterator + (hE + be[0, k]),
                                cutlass.Int32(1),
                                sem="relaxed",
                                scope="gpu",
                            )
                        pend_row[0] = row
                tile += gdim
            if cutlass.const_expr(self.rank):
                if wg == 0 and pend_row[0] >= 0:
                    for k in cutlass.range_constexpr(K):
                        mRank[pend_row[0] * K + k] = pend_rk[k]
            epilogue_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


def _fake_rows(dtype, cols, align=16):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int(), cols), (cols, 1), assumed_align=align
    )


def _fake_vec(dtype, align=4):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int(),), (1,), assumed_align=align
    )


@functools.cache
def compiled_sm100(
    dim: int,
    experts: int,
    top_k: int,
    normalize: bool,
    rank: bool,
    device_index: int,
    knobs=(),
):
    major, minor = torch.cuda.get_device_capability(device_index)
    return cute.compile(
        _RouterSm100(dim, experts, top_k, normalize, rank, **dict(knobs)),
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
        options=f"--enable-tvm-ffi --gpu-arch=sm_{major}{minor}a",
    )
