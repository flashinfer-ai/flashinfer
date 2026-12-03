"""Ragged (prefill) indexer scoring for SM90: the BF16, 4-head scorer of the
``backend="sm90"`` ragged form of :func:`flashinfer.dsa_indexer.dsa_indexer_det_topk`
(the QSA indexer geometry).

For every query row ``r`` and every key ``j`` of its window ``[starts[r], ends[r])``::

    logits[r, j - starts[r]] = scale * sum_h relu(q[r, h, :] . k[j, :])

The kernel is a warp-specialized WGMMA GEMM with the keys as the M operand and
the (row, head) pairs as N: ``S^T = K . Q^T``.  A CTA owns 64 query rows (two
consumer warpgroups of 32 rows x 4 heads = N 128 each) and streams 64-key tiles
of the packed key buffer through a TMA pipeline driven by one producer warp.
Because N is laid out ``row * 4 + head``, every thread holds two of the four
heads of each of its rows; one butterfly shuffle finishes the head sum and
hands each lane a distinct output, so the epilogue writes the scaled fp32
score directly (no separate scale pass, no score matrix in shared memory).

Shapes are runtime ``Int32`` values, so one compile serves every batch.
"""

import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
import cutlass.cute.nvgpu.cpasync as cpasync
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.runtime import from_dlpack

from ...jit.cute_dsl_core import build_and_load_cute_dsl_kernel

HEADS = 4
HEAD_DIM = 128
BLOCK_N = 64  # keys per pipeline stage (the WGMMA M of each consumer warpgroup)
ROWS_PER_WG = 32  # query rows per consumer warpgroup (N = 32 x 4 heads = 128)
N_WG = 2
ROWS_PER_CTA = ROWS_PER_WG * N_WG
WARP_KEYS = BLOCK_N // 4  # keys of the M tile owned by one warp of a warpgroup


class QsaIndexerScorePrefill:
    """Warp-specialized WGMMA scorer: 1 producer warp + 2 consumer warpgroups."""

    def __init__(
        self,
        nstage: int = 6,
        store: bool = True,
        aligned: bool = True,
        head_major: bool = True,
        tma_store: bool = True,
        obuf: int = 4,
    ):
        self.nstage = nstage
        # head_major=True: the B tile's column n holds (row, head) with
        # n = 16 (row // 4) + 8 (head // 2) + 2 (row % 4) + head % 2, so each
        # thread's accumulator fragment holds all four heads of its rows and the
        # head sum needs no shuffle.  Q is then loaded by the consumer threads
        # (the permutation is not a TMA box).
        self.head_major = head_major
        # score staging buffers per consumer warp (2 or 4): a warp waits for its
        # oldest in-flight TMA store before reusing that buffer
        self.obuf = obuf
        self.store = store
        # aligned=True: row r's column j holds key (starts[r] & ~63) + j, so its
        # window occupies columns [starts[r] % 64, starts[r] % 64 + len).  This lets
        # each warpgroup's 32 x 64 fp32 tile be staged in shared memory and written
        # with one asynchronous TMA bulk store.  aligned=False keeps the exact
        # request-relative layout (column j = key starts[r] + j) with direct stores.
        self.aligned = aligned
        self.tma_store = aligned and store and tma_store
        self.n_mma_threads = 128 * N_WG
        self.n_threads = self.n_mma_threads + 32
        self.producer_warp = self.n_mma_threads // 32
        self.ab_dtype = cutlass.BFloat16
        self.acc_dtype = cutlass.Float32
        # (M, N, K) of one consumer warpgroup's GEMM.
        self.tile_mnk = (BLOCK_N, ROWS_PER_WG * HEADS, HEAD_DIM)

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,  # (rows * 4, 128) bf16
        mK: cute.Tensor,  # (keys, 128) bf16
        mO: cute.Tensor,  # (rows, width) fp32, unit column stride
        mStarts: cute.Tensor,  # (rows,) int32
        mEnds: cute.Tensor,  # (rows,) int32
        rows: cutlass.Int32,
        keys: cutlass.Int32,
        width: cutlass.Int32,
        key_splits: cutlass.Int32,
        min_scored_len: cutlass.Int32,
        scale: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.acc_dtype,
            (1, 1, 1),
            tiler_mn=(self.tile_mnk[0], self.tile_mnk[1]),
        )
        # A = keys (one stage per pipeline slot), B = query rows (one per warpgroup).
        k_smem_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR, self.tile_mnk, self.ab_dtype, self.nstage
        )
        q_smem_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR, self.tile_mnk, self.ab_dtype, N_WG
        )
        tma_atom_k, mK_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mK,
            cute.slice_(k_smem_layout, (None, None, 0)),
            (self.tile_mnk[0], HEAD_DIM),
        )
        tma_atom_q, mQ_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mQ,
            cute.slice_(q_smem_layout, (None, None, 0)),
            (self.tile_mnk[1], HEAD_DIM),
        )
        # Each consumer warp stages its own 32-row x 16-key slice of the score tile
        # (two buffers per warp) and stores it with its own TMA bulk copy, so the
        # epilogue needs no barrier across the warpgroup.
        o_smem_layout = cute.make_layout(
            (ROWS_PER_WG, WARP_KEYS, self.obuf * N_WG * 4),
            stride=(WARP_KEYS, 1, ROWS_PER_WG * WARP_KEYS),
        )
        tma_atom_o, mO_tma = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mO,
            cute.slice_(o_smem_layout, (None, None, 0)),
            (ROWS_PER_WG, WARP_KEYS),
        )
        row_blocks = (rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        self.kernel(
            tma_atom_k,
            mK_tma,
            tma_atom_q,
            mQ_tma,
            mQ,
            tma_atom_o,
            mO_tma,
            mO,
            mStarts,
            mEnds,
            rows,
            keys,
            width,
            key_splits,
            min_scored_len,
            scale,
            tiled_mma,
            k_smem_layout,
            q_smem_layout,
            o_smem_layout,
        ).launch(
            grid=[row_blocks, key_splits, 1],
            block=[self.n_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_k: cute.CopyAtom,
        mK_tma: cute.Tensor,
        tma_atom_q: cute.CopyAtom,
        mQ_tma: cute.Tensor,
        mQ: cute.Tensor,
        tma_atom_o: cute.CopyAtom,
        mO_tma: cute.Tensor,
        mO: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        rows: cutlass.Int32,
        keys: cutlass.Int32,
        width: cutlass.Int32,
        key_splits: cutlass.Int32,
        min_scored_len: cutlass.Int32,
        scale: cutlass.Float32,
        tiled_mma: cute.TiledMma,
        k_smem_layout: cute.ComposedLayout,
        q_smem_layout: cute.ComposedLayout,
        o_smem_layout: cute.Layout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        if warp_idx == self.producer_warp:
            cpasync.prefetch_descriptor(tma_atom_k)
            cpasync.prefetch_descriptor(tma_atom_q)

        # ---- key range of this row block: the union of its rows' windows ----
        # Lanes of every warp cooperatively reduce the 64 rows (two per lane).
        row0 = bx * ROWS_PER_CTA
        lane = cute.arch.lane_idx()
        lo = cutlass.Int32(0x7FFFFFFF)
        hi = cutlass.Int32(0)
        for e in cutlass.range_constexpr(2):
            r = row0 + lane + 32 * e
            if r < rows:
                s = mStarts[r]
                t = mEnds[r]
                if t > keys:
                    t = keys
                if t - s > min_scored_len:
                    lo = cutlass.min(lo, s)
                    hi = cutlass.max(hi, t)
        for sh in cutlass.range_constexpr(5):
            lo = cutlass.min(lo, cute.arch.shuffle_sync_bfly(lo, offset=(1 << sh)))
            hi = cutlass.max(hi, cute.arch.shuffle_sync_bfly(hi, offset=(1 << sh)))
        # TMA tiles are 64-key aligned; keys outside each row's window are
        # computed but never stored.
        tile_lo = lo // BLOCK_N
        num_tiles = cutlass.Int32(0)
        if hi > lo:
            num_tiles = (hi + BLOCK_N - 1) // BLOCK_N - tile_lo
        per_split = (num_tiles + key_splits - 1) // key_splits
        t_begin = by * per_split
        n_tiles = num_tiles - t_begin
        if n_tiles > per_split:
            n_tiles = per_split
        if n_tiles < 0:
            n_tiles = cutlass.Int32(0)
        t_begin = t_begin + tile_lo

        # ---- shared memory and pipeline ----
        @cute.struct
        class SharedStorage:
            sK: cute.struct.Align[
                cute.struct.MemRange[self.ab_dtype, cute.cosize(k_smem_layout)], 1024
            ]
            sQ: cute.struct.Align[
                cute.struct.MemRange[self.ab_dtype, cute.cosize(q_smem_layout)], 1024
            ]
            sO: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, cute.cosize(o_smem_layout)], 128
            ]
            mbar: cute.struct.MemRange[cutlass.Int64, self.nstage * 2]
            qbar: cute.struct.MemRange[cutlass.Int64, 1]

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        tx_k = cute.size_in_bytes(
            self.ab_dtype, cute.slice_(k_smem_layout, (None, None, 0))
        )
        tx_q = cute.size_in_bytes(self.ab_dtype, q_smem_layout)
        kv_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=self.nstage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Warp, self.n_mma_threads // 32
            ),
            tx_count=tx_k,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            tidx=tidx,
            # Lane 0 of each consumer warp signals the empty barrier; this flag
            # makes the expected arrive count match (one per warp).
            enable_multicast_signaling=True,
        )
        qbar = storage.qbar.data_ptr()
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(qbar, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier(barrier_id=1, number_of_threads=self.n_threads)

        sK = storage.sK.get_tensor(k_smem_layout.outer, swizzle=k_smem_layout.inner)
        sQ = storage.sQ.get_tensor(q_smem_layout.outer, swizzle=q_smem_layout.inner)
        sO = storage.sO.get_tensor(o_smem_layout)

        if warp_idx == self.producer_warp:
            # ---------------- producer warp ----------------
            gK = cute.local_tile(mK_tma, (BLOCK_N, HEAD_DIM), (None, 0))
            gQ = cute.local_tile(mQ_tma, (ROWS_PER_WG * HEADS, HEAD_DIM), (None, 0))
            tKsK, tKgK = cpasync.tma_partition(
                tma_atom_k,
                0,
                cute.make_layout(1),
                cute.group_modes(sK, 0, 2),
                cute.group_modes(gK, 0, 2),
            )
            tQsQ, tQgQ = cpasync.tma_partition(
                tma_atom_q,
                0,
                cute.make_layout(1),
                cute.group_modes(sQ, 0, 2),
                cute.group_modes(gQ, 0, 2),
            )
            if n_tiles > 0:
                if cutlass.const_expr(not self.head_major):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(qbar, tx_q)
                    for w in cutlass.range_constexpr(N_WG):
                        cute.copy(
                            tma_atom_q,
                            tQgQ[(None, bx * N_WG + w)],
                            tQsQ[(None, w)],
                            tma_bar_ptr=qbar,
                        )
                prod_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.nstage
                )
                for it in cutlass.range(n_tiles, unroll=1):
                    kv_pipeline.producer_acquire(prod_state)
                    cute.copy(
                        tma_atom_k,
                        tKgK[(None, t_begin + it)],
                        tKsK[(None, prod_state.index)],
                        tma_bar_ptr=kv_pipeline.producer_get_barrier(prod_state),
                    )
                    kv_pipeline.producer_commit(prod_state)
                    prod_state.advance()
        else:
            # ---------------- consumer warpgroups ----------------
            wg = tidx // 128
            wtid = tidx % 128
            thr_mma = tiled_mma.get_slice(wtid)
            tCsK = thr_mma.partition_A(sK)
            tCsQ = thr_mma.partition_B(sQ)
            tCrK = tiled_mma.make_fragment_A(tCsK)
            tCrQ = tiled_mma.make_fragment_B(tCsQ)
            acc_shape = thr_mma.partition_shape_C((self.tile_mnk[0], self.tile_mnk[1]))
            acc0 = thr_mma.make_fragment_C(acc_shape)
            acc1 = thr_mma.make_fragment_C(acc_shape)
            cS = cute.make_identity_tensor((self.tile_mnk[0], self.tile_mnk[1]))
            tCcS = thr_mma.partition_C(cS)
            nkb = cute.size(tCrK, mode=[2])
            mma_op = tiled_mma.op
            n_acc = cute.size(acc0)

            # This lane's query rows and their windows.  Column n = row * 4 + head;
            # a thread's fragment holds columns 8j + 2c + {0, 1} (c = lane % 4), so
            # it sees heads {0,1} (c even) or {2,3} (c odd) of rows 2j + c // 2.
            # After the pair-exchange below it owns rows 4jj + 2(c%2) + c//2.
            c4 = lane % 4
            par = c4 % 2
            own_off = 2 * par + c4 // 2
            if cutlass.const_expr(self.head_major):
                # head-major columns: thread lane owns rows 4jj + lane % 4
                own_off = c4
            NJ = self.tile_mnk[1] // 8  # n8 column groups per thread (16)
            NOWN = NJ // 2  # owned rows per thread (8)
            r_base = row0 + wg * ROWS_PER_WG
            # Per owned row: the column origin (the window start, or with aligned
            # columns the start rounded down to a 64-key tile) and the valid
            # column range [o_lo, o_hi) relative to it.
            o_base = cute.make_rmem_tensor(cute.make_layout(NOWN), cutlass.Int32)
            o_lo = cute.make_rmem_tensor(cute.make_layout(NOWN), cutlass.Int32)
            o_hi = cute.make_rmem_tensor(cute.make_layout(NOWN), cutlass.Int32)
            for jj in cutlass.range_constexpr(NOWN):
                r = r_base + 4 * jj + own_off
                o_base[jj] = cutlass.Int32(0)
                o_lo[jj] = cutlass.Int32(0)
                o_hi[jj] = cutlass.Int32(0)
                if r < rows:
                    st = mStarts[r]
                    en = mEnds[r]
                    if en > keys:
                        en = keys
                    base = st
                    if cutlass.const_expr(self.aligned):
                        base = st - st % BLOCK_N
                    hi_c = en - base
                    if hi_c > width:
                        hi_c = width
                    if en - st <= min_scored_len:
                        hi_c = cutlass.Int32(0)
                    o_base[jj] = base
                    o_lo[jj] = st - base
                    o_hi[jj] = hi_c

            # The TMA store writes the whole 32 x 64 tile at column key0 - base, so
            # every row of the warpgroup must share one column origin (rows of one
            # request do) and be scored (rows skipped by min_scored_len stay
            # unwritten).  Each warp checks all 32 rows, one per lane.  With
            # aligned columns the origin is a multiple of 64, which keeps every
            # box column non-negative and 16-byte aligned (an unaligned box start
            # faults).  Columns outside a row's window are undefined by the
            # contract and may be written; rows/columns outside the tensor are
            # clipped by the TMA unit.
            # (DSL: and/or are only rewritten inside if-conditions, so the checks
            # are nested)
            wg_base = cutlass.Int32(0)
            ok = cutlass.Int32(0)
            if r_base < rows:
                s_first = mStarts[r_base]
                wg_base = s_first - s_first % BLOCK_N
                ok = cutlass.Int32(1)
            r_chk = r_base + lane
            if r_chk < rows:
                s_r = mStarts[r_chk]
                e_r = mEnds[r_chk]
                if e_r > keys:
                    e_r = keys
                if s_r - s_r % BLOCK_N != wg_base:
                    ok = cutlass.Int32(0)
                if e_r - s_r <= min_scored_len:
                    ok = cutlass.Int32(0)
            for sh in cutlass.range_constexpr(5):
                ok = cutlass.min(ok, cute.arch.shuffle_sync_bfly(ok, offset=(1 << sh)))
            use_tma = cutlass.const_expr(self.tma_store) and ok != 0

            # M (key) coordinates of this thread's two accumulator rows.
            m_lo = tCcS[0][0]
            m_hi = m_lo + 8

            # ptxas serializes every wgmma of the kernel (C7518) as soon as an
            # accumulator is read, or a wgmma issued, on a path it cannot prove
            # warp-uniform.  The trip counts come from per-lane loads, so mark them
            # uniform, give acc0 / acc1 static roles (two tiles per iteration), keep
            # the MMA issue out of data-dependent branches and finish the head sums
            # before any store-mode branch.
            n_tiles = cute.arch.make_warp_uniform(n_tiles)
            t_begin = cute.arch.make_warp_uniform(t_begin)
            wg_base = cute.arch.make_warp_uniform(wg_base)
            use_tma_i = cutlass.Int32(0)
            if use_tma:
                use_tma_i = cutlass.Int32(1)
            use_tma_i = cute.arch.make_warp_uniform(use_tma_i)
            if cutlass.const_expr(self.head_major):
                _load_q_head_major(mQ, sQ, wg, wtid, r_base, rows)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier(barrier_id=2 + wg, number_of_threads=128)
            if n_tiles > 0:
                if cutlass.const_expr(not self.head_major):
                    cute.arch.mbarrier_wait(qbar, 0)
                read_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.nstage
                )
                rel_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.nstage
                )
                kv_pipeline.consumer_wait(read_state)
                _mma_issue(mma_op, acc0, tCrK, tCrQ, read_state.index, wg, nkb)
                read_state.advance()
                # tile 2p is in flight in acc0 at the top of iteration p
                n_pairs = (n_tiles - 1) // 2
                for p in cutlass.range(n_pairs, unroll=1):
                    key0 = (t_begin + 2 * p) * BLOCK_N
                    bsel = cutlass.Int32(0)
                    if cutlass.const_expr(self.obuf == 4):
                        bsel = 2 * (p % 2)
                    kv_pipeline.consumer_wait(read_state)
                    _mma_issue(mma_op, acc1, tCrK, tCrQ, read_state.index, wg, nkb)
                    read_state.advance()
                    cute.nvgpu.warpgroup.wait_group(1)
                    kv_pipeline.consumer_release(rel_state)
                    rel_state.advance()
                    _epi(
                        acc0,
                        key0,
                        0,
                        self,
                        NJ,
                        n_acc,
                        par,
                        m_lo,
                        m_hi,
                        own_off,
                        o_base,
                        o_lo,
                        o_hi,
                        r_base,
                        sO,
                        (tidx // 32) * self.obuf + bsel,
                        lane,
                        tma_atom_o,
                        mO_tma,
                        mO,
                        wg_base,
                        (wtid // 32) * WARP_KEYS,
                        use_tma_i,
                        scale,
                    )
                    kv_pipeline.consumer_wait(read_state)
                    _mma_issue(mma_op, acc0, tCrK, tCrQ, read_state.index, wg, nkb)
                    read_state.advance()
                    cute.nvgpu.warpgroup.wait_group(1)
                    kv_pipeline.consumer_release(rel_state)
                    rel_state.advance()
                    _epi(
                        acc1,
                        key0 + BLOCK_N,
                        1,
                        self,
                        NJ,
                        n_acc,
                        par,
                        m_lo,
                        m_hi,
                        own_off,
                        o_base,
                        o_lo,
                        o_hi,
                        r_base,
                        sO,
                        (tidx // 32) * self.obuf + bsel,
                        lane,
                        tma_atom_o,
                        mO_tma,
                        mO,
                        wg_base,
                        (wtid // 32) * WARP_KEYS,
                        use_tma_i,
                        scale,
                    )
                key0 = (t_begin + 2 * n_pairs) * BLOCK_N
                bsel = cutlass.Int32(0)
                if cutlass.const_expr(self.obuf == 4):
                    bsel = 2 * (n_pairs % 2)
                if n_tiles - 2 * n_pairs == 2:
                    kv_pipeline.consumer_wait(read_state)
                    _mma_issue(mma_op, acc1, tCrK, tCrQ, read_state.index, wg, nkb)
                    read_state.advance()
                    cute.nvgpu.warpgroup.wait_group(1)
                    kv_pipeline.consumer_release(rel_state)
                    rel_state.advance()
                    _epi(
                        acc0,
                        key0,
                        0,
                        self,
                        NJ,
                        n_acc,
                        par,
                        m_lo,
                        m_hi,
                        own_off,
                        o_base,
                        o_lo,
                        o_hi,
                        r_base,
                        sO,
                        (tidx // 32) * self.obuf + bsel,
                        lane,
                        tma_atom_o,
                        mO_tma,
                        mO,
                        wg_base,
                        (wtid // 32) * WARP_KEYS,
                        use_tma_i,
                        scale,
                    )
                    cute.nvgpu.warpgroup.wait_group(0)
                    kv_pipeline.consumer_release(rel_state)
                    rel_state.advance()
                    _epi(
                        acc1,
                        key0 + BLOCK_N,
                        1,
                        self,
                        NJ,
                        n_acc,
                        par,
                        m_lo,
                        m_hi,
                        own_off,
                        o_base,
                        o_lo,
                        o_hi,
                        r_base,
                        sO,
                        (tidx // 32) * self.obuf + bsel,
                        lane,
                        tma_atom_o,
                        mO_tma,
                        mO,
                        wg_base,
                        (wtid // 32) * WARP_KEYS,
                        use_tma_i,
                        scale,
                    )
                else:
                    cute.nvgpu.warpgroup.wait_group(0)
                    kv_pipeline.consumer_release(rel_state)
                    rel_state.advance()
                    _epi(
                        acc0,
                        key0,
                        0,
                        self,
                        NJ,
                        n_acc,
                        par,
                        m_lo,
                        m_hi,
                        own_off,
                        o_base,
                        o_lo,
                        o_hi,
                        r_base,
                        sO,
                        (tidx // 32) * self.obuf + bsel,
                        lane,
                        tma_atom_o,
                        mO_tma,
                        mO,
                        wg_base,
                        (wtid // 32) * WARP_KEYS,
                        use_tma_i,
                        scale,
                    )
                if use_tma_i != 0:
                    if lane == 0:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)


@cute.jit
def _epi(
    acc,
    key0,
    slot: cutlass.Constexpr,
    kern,
    NJ: cutlass.Constexpr,
    n_acc: cutlass.Constexpr,
    par,
    m_lo,
    m_hi,
    own_off,
    o_base,
    o_lo,
    o_hi,
    r_base,
    sO: cute.Tensor,
    buf0,
    lane,
    tma_atom_o: cute.CopyAtom,
    mO_tma: cute.Tensor,
    mO: cute.Tensor,
    wg_base,
    warp_col,
    use_tma_i,
    scale: cutlass.Float32,
):
    """Per-tile epilogue: relu + head sum + scale of one accumulator, then the
    store.  The head sums read the accumulator on the uniform path; only the
    stores sit behind the store-mode / window branches."""
    NOWN = NJ // 2
    outs = cute.make_rmem_tensor(cute.make_layout(2 * NOWN), cutlass.Float32)
    for jj in cutlass.range_constexpr(NOWN):
        if cutlass.const_expr(kern.head_major):
            out_lo, out_hi = _head_sum_hm(acc, jj)
        else:
            out_lo, out_hi = _head_sum(acc, jj, par)
        outs[2 * jj] = out_lo * scale
        outs[2 * jj + 1] = out_hi * scale
    if cutlass.const_expr(kern.tma_store):
        if use_tma_i != 0:
            # a tile entirely before the warpgroup's origin holds none of its keys
            if key0 >= wg_base:
                _store_tma(
                    outs,
                    NOWN,
                    kern.obuf,
                    m_lo,
                    own_off,
                    sO,
                    buf0 + slot,
                    lane,
                    tma_atom_o,
                    mO_tma,
                    r_base,
                    key0 - wg_base + warp_col,
                )
        else:
            _store_direct(
                outs,
                NOWN,
                key0 + m_lo,
                key0 + m_hi,
                o_base,
                o_lo,
                o_hi,
                r_base,
                own_off,
                mO,
            )
    elif cutlass.const_expr(kern.store):
        _store_direct(
            outs,
            NOWN,
            key0 + m_lo,
            key0 + m_hi,
            o_base,
            o_lo,
            o_hi,
            r_base,
            own_off,
            mO,
        )
    else:
        # timing probe only: keep the math live without the stores
        s = outs[0]
        for i in cutlass.range_constexpr(1, 2 * NOWN):
            s = s + outs[i]
        if s == -1.0:
            mO[r_base, 0] = s


@cute.jit
def _store_direct(
    outs,
    NOWN: cutlass.Constexpr,
    key_lo,
    key_hi,
    o_base,
    o_lo,
    o_hi,
    r_base,
    own_off,
    mO: cute.Tensor,
):
    """Predicated direct stores of this lane's outputs (request-relative layout)."""
    for jj in cutlass.range_constexpr(NOWN):
        r = r_base + 4 * jj + own_off
        c_lo = key_lo - o_base[jj]
        c_hi = key_hi - o_base[jj]
        if c_lo >= o_lo[jj] and c_lo < o_hi[jj]:
            mO[r, c_lo] = outs[2 * jj]
        if c_hi >= o_lo[jj] and c_hi < o_hi[jj]:
            mO[r, c_hi] = outs[2 * jj + 1]


@cute.jit
def _store_tma(
    outs,
    NOWN: cutlass.Constexpr,
    obuf: cutlass.Constexpr,
    m_lo,
    own_off,
    sO: cute.Tensor,
    buf,
    lane,
    tma_atom_o: cute.CopyAtom,
    mO_tma: cute.Tensor,
    r_base,
    col0,
):
    """Stage this warp's 32-row x 16-key slice in shared memory and store it with
    one TMA bulk copy at (r_base, col0).  Two buffers per warp: before
    overwriting one, lane 0 waits until at most one of its stores (the other
    buffer's) is still reading shared memory."""
    if lane == 0:
        cute.arch.cp_async_bulk_wait_group(obuf - 1, read=True)
    cute.arch.sync_warp()
    k_lo = m_lo % WARP_KEYS
    for jj in cutlass.range_constexpr(NOWN):
        rl = 4 * jj + own_off
        sO[rl, k_lo, buf] = outs[2 * jj]
        sO[rl, k_lo + 8, buf] = outs[2 * jj + 1]
    cute.arch.fence_proxy("async.shared", space="cta")
    cute.arch.sync_warp()
    if lane == 0:
        gO = cute.local_tile(
            cute.domain_offset((r_base, col0), mO_tma), (ROWS_PER_WG, WARP_KEYS), (0, 0)
        )
        tOsO, tOgO = cpasync.tma_partition(
            tma_atom_o,
            0,
            cute.make_layout(1),
            cute.group_modes(sO[(None, None, buf)], 0, 2),
            cute.group_modes(gO, 0, 2),
        )
        cute.copy(tma_atom_o, tOsO, tOgO)
        cute.arch.cp_async_bulk_commit_group()


@cute.jit
def _mma_issue(mma_op, acc, tCrK, tCrQ, stage, wg, nkb: cutlass.Constexpr):
    cute.nvgpu.warpgroup.fence()
    mma_atom = cute.make_mma_atom(mma_op)
    mma_atom.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
    for kb in cutlass.range_constexpr(nkb):
        cute.gemm(
            mma_atom,
            acc,
            tCrK[(None, None, kb, stage)],
            tCrQ[(None, None, kb, wg)],
            acc,
        )
        mma_atom.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
    cute.nvgpu.warpgroup.commit_group()


@cute.jit
def _head_sum_hm(acc, jj: cutlass.Constexpr):
    """Head-major columns: n8 groups 2jj / 2jj+1 hold heads {0,1} / {2,3} of this
    lane's row 4jj + lane % 4; (h0 + h1) + (h2 + h3), the order of _head_sum."""
    j0 = 2 * jj
    j1 = j0 + 1
    out_lo = (
        cute.arch.fmax(acc[4 * j0 + 0], 0.0) + cute.arch.fmax(acc[4 * j0 + 1], 0.0)
    ) + (cute.arch.fmax(acc[4 * j1 + 0], 0.0) + cute.arch.fmax(acc[4 * j1 + 1], 0.0))
    out_hi = (
        cute.arch.fmax(acc[4 * j0 + 2], 0.0) + cute.arch.fmax(acc[4 * j0 + 3], 0.0)
    ) + (cute.arch.fmax(acc[4 * j1 + 2], 0.0) + cute.arch.fmax(acc[4 * j1 + 3], 0.0))
    return out_lo, out_hi


@cute.jit
def _load_q_head_major(mQ: cute.Tensor, sQ: cute.Tensor, wg, wtid, r_base, rows):
    """Load this warpgroup's 32 query rows x 4 heads into its B tile in head-major
    column order (16-byte chunks; rows past the batch are zero)."""
    for t in cutlass.range_constexpr(ROWS_PER_WG * HEADS * HEAD_DIM // 8 // 128):
        cid = wtid + 128 * t
        n = cid // (HEAD_DIM // 8)
        kc = cid % (HEAD_DIM // 8)
        row = 4 * (n // 16) + (n // 2) % 4
        head = 2 * ((n // 8) % 2) + n % 2
        gr = r_base + row
        v = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
        v.fill(0.0)
        if gr < rows:
            src = cute.make_tensor(
                (mQ.iterator + (gr * HEADS + head) * HEAD_DIM + kc * 8).align(16),
                cute.make_layout(8),
            )
            cute.autovec_copy(src, v)
        for e in cutlass.range_constexpr(8):
            sQ[n, kc * 8 + e, wg] = v[e]


@cute.jit
def _head_sum(acc, jj: cutlass.Constexpr, par):
    """Finish the head sum of column groups 2jj / 2jj+1 with one exchange; returns
    this lane's two outputs (key rows m_lo / m_hi of its owned query row)."""
    j0 = 2 * jj
    j1 = j0 + 1
    a_lo = cute.arch.fmax(acc[4 * j0 + 0], 0.0) + cute.arch.fmax(acc[4 * j0 + 1], 0.0)
    a_hi = cute.arch.fmax(acc[4 * j0 + 2], 0.0) + cute.arch.fmax(acc[4 * j0 + 3], 0.0)
    b_lo = cute.arch.fmax(acc[4 * j1 + 0], 0.0) + cute.arch.fmax(acc[4 * j1 + 1], 0.0)
    b_hi = cute.arch.fmax(acc[4 * j1 + 2], 0.0) + cute.arch.fmax(acc[4 * j1 + 3], 0.0)
    send_lo = b_lo
    send_hi = b_hi
    keep_lo = a_lo
    keep_hi = a_hi
    if par == 1:
        send_lo = a_lo
        send_hi = a_hi
        keep_lo = b_lo
        keep_hi = b_hi
    out_lo = keep_lo + cute.arch.shuffle_sync_bfly(send_lo, offset=1)
    out_hi = keep_hi + cute.arch.shuffle_sync_bfly(send_hi, offset=1)
    return out_lo, out_hi


_COMPILED: dict = {}
_STREAMS: dict = {}


def _stream(device):
    h = torch.cuda.current_stream(device).cuda_stream
    s = _STREAMS.get(h)
    if s is None:
        s = cuda.CUstream(h)
        _STREAMS[h] = s
    return s


def run(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    out: torch.Tensor,
    key_splits: int,
    scale: float,
    min_scored_len: int = 0,
    nstage: int = 6,
    store: bool = True,
    aligned: bool = True,
    head_major: bool = True,
    tma_store: bool = True,
    obuf: int = 4,
) -> None:
    """Launch the scorer. ``q [rows, 4, 128]``, ``k [keys, 128]`` (both bf16,
    contiguous), ``out [rows, width]`` fp32 with a unit column stride."""
    with torch.cuda.device(q.device):
        rows = q.shape[0]
        keys = k.shape[0]
        width = out.shape[1]
        q2 = q.view(rows * HEADS, HEAD_DIM)
        if aligned and (out.stride(0) % 4 or out.data_ptr() % 16):
            raise ValueError(
                "aligned QSA prefill scores need a 16-byte aligned row pitch"
            )
        if q.data_ptr() % 16 or k.data_ptr() % 16:
            raise ValueError("the QSA prefill scorer needs 16-byte aligned q and k")
        key = (nstage, store, aligned, head_major, tma_store, obuf)
        fn = _COMPILED.get(key)
        if fn is None:
            kern = QsaIndexerScorePrefill(
                nstage=nstage,
                store=store,
                aligned=aligned,
                head_major=head_major,
                tma_store=tma_store,
                obuf=obuf,
            )
            args = (
                from_dlpack(
                    q2, assumed_align=16, enable_tvm_ffi=True
                ).mark_layout_dynamic(leading_dim=1),
                from_dlpack(
                    k, assumed_align=16, enable_tvm_ffi=True
                ).mark_layout_dynamic(leading_dim=1),
                from_dlpack(
                    out, assumed_align=16 if aligned else 4, enable_tvm_ffi=True
                ).mark_layout_dynamic(leading_dim=1),
                from_dlpack(
                    row_starts, assumed_align=4, enable_tvm_ffi=True
                ).mark_layout_dynamic(leading_dim=0),
                from_dlpack(
                    row_ends, assumed_align=4, enable_tvm_ffi=True
                ).mark_layout_dynamic(leading_dim=0),
            )
            fn = build_and_load_cute_dsl_kernel(
                "sm90_dsa_indexer_score_ragged",
                f"bf16_d{HEAD_DIM}_h{HEADS}_ns{nstage}_st{int(store)}_al{int(aligned)}_hm{int(head_major)}_ts{int(tma_store)}_ob{obuf}",
                lambda: cute.compile(
                    kern,
                    *args,
                    cutlass.Int32(rows),
                    cutlass.Int32(keys),
                    cutlass.Int32(width),
                    cutlass.Int32(key_splits),
                    cutlass.Int32(min_scored_len),
                    cutlass.Float32(scale),
                    _stream(q.device),
                    options="--enable-tvm-ffi",
                ),
                (__file__,),
            )
            _COMPILED[key] = fn
        fn(
            q2,
            k,
            out,
            row_starts,
            row_ends,
            rows,
            keys,
            width,
            key_splits,
            min_scored_len,
            scale,
            _stream(q.device),
        )
