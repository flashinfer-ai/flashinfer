# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL kernels of the SM90 (Hopper) multi-head latent MoE backend.

K1 (``Sm90UpSwigluKernel``): persistent, warp-specialised grouped GEMM over the expert-sorted rows with the clamped SwiGLU
epilogue. One work unit is a ``bm=128``-row block of one expert. Producer warps gather the block's A rows once (kept in SMEM
for all its N tiles, double buffered across blocks) and stream the expert's W13 tiles; two consumer warpgroups take
alternate ``bn``-wide N tiles (ping-pong): a named-barrier turn order lets one warpgroup's SwiGLU epilogue run while the
other's wgmma mainloop occupies the tensor cores. Gate/up are interleaved per accumulator column pair (column ``2q`` gate,
``2q+1`` up of one thread) and the h columns are assigned so that each thread owns ``h_vec`` consecutive h columns per row
(``sm90_w13_column_order``): h is written straight from registers, no SMEM staging. Optional 2-CTA clusters multicast the
weight tiles to two M-blocks of the same expert.

K2 (``Sm90DownKernel``): persistent grouped GEMM ``y = h @ W_down`` (fp32 accumulation, y bf16 rounded once), TMA
producer warp + two cooperative consumer warpgroups (64 rows each). The W_down rows are permuted (``sm90_w2_row_order``) so
that each thread owns 8 consecutive y columns: y leaves the registers as 16-byte stores.

Fused (``Sm90FusedMlpKernel``): both GEMMs per 128-row block with h kept on chip (see the class).

All kernels are deterministic: every output element is produced by one CTA with a fixed K order.
"""

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

_SMEM_BYTES = 232448  # sm_90 max dynamic SMEM per block
_K_MAJOR = cute.nvgpu.OperandMajorMode.K


@dsl_user_op
def _tanh_approx(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_bf16x2(lo, hi, *, loc=None, ip=None):
    """Round two fp32 to bf16 (RN) and pack them, ``lo`` in the low half (lower address)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Float32(hi).ir_value(loc=loc, ip=ip),
                cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_b32(addr, a, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(a).ir_value(loc=loc, ip=ip),
        ],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v2_b32(addr, a, b, streaming=False, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(a).ir_value(loc=loc, ip=ip),
            cutlass.Int32(b).ir_value(loc=loc, ip=ip),
        ],
        ("st.global.cs" if streaming else "st.global") + ".v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v4(addr, vals, streaming=False, *, loc=None, ip=None):
    """16-byte global store of four 32-bit words."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Int32(v).ir_value(loc=loc, ip=ip) for v in vals],
        ("st.global.cs" if streaming else "st.global")
        + ".v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _swiglu(gate, up, limit, half_alpha):
    """Clamped SwiGLU of one fp32 (gate, up) pair: g * sigmoid(alpha g) * (u + 1) with g = min(gate, limit),
    u = clamp(up, -limit, limit) and sigmoid(z) = (tanh(z/2) + 1) / 2 (tanh.approx). Shared by K1 and the fused kernel."""
    g = cute.arch.fmin(gate, limit)
    u = cute.arch.fmin(cute.arch.fmax(up, -limit), limit)
    hg = cutlass.Float32(0.5) * g
    th = _tanh_approx(half_alpha * g)
    return (hg * th + hg) * (u + cutlass.Float32(1.0))


def _store_y8(y_base, off, acc, base, streaming=False):
    """Store 8 consecutive bf16 y columns of one row (element offset ``off``, 16-byte aligned) held in ``acc[base + 4j + t]``
    (j < 4, t < 2): with the W_down rows in ``sm90_w2_row_order``, accumulator group j column t is y column 2j + t."""
    words = [_pack_bf16x2(acc[base + 4 * j], acc[base + 4 * j + 1]) for j in range(4)]
    _st_global_v4(y_base + off * 2, words, streaming)


def _k_major_smem_layout(rows: int, bk: int, stages: int):
    """Staged K-major bf16 SMEM layout (rows, bk, stages) with the widest swizzle for bk."""
    atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
        sm90_utils.get_smem_layout_atom(
            utils.LayoutEnum.ROW_MAJOR, cutlass.BFloat16, bk
        ),
        cutlass.BFloat16,
    )
    return cute.tile_to_shape(atom, (rows, bk, stages), order=(0, 1, 2))


class Sm90UpSwigluKernel:
    """K1: h[r, :] = swiglu7(A[r, :] @ W13[e(r)]) for every row of every used 128-row block (h bf16 [m_max, I]).

    Weights: ``w13`` [G, 2I, D] (K-major) with the column order of ``sm90_w13_column_order`` (see ``_sm90.py``).
    """

    def __init__(
        self,
        dim: int,
        n2: int,
        *,
        bn: int = 128,
        bk: int = 64,
        cluster_m: int = 1,
        alpha: float = 1.702,
        limit: float = 7.0,
        b_stages: int = 0,
        gather_a: bool = True,
        h_vec: int = 4,
        skip_upper: bool = False,
    ):
        self.bm, self.bn, self.bk = 128, bn, bk
        self.gather_a = gather_a  # True: cp.async row gather from x via src; False: TMA from a permuted A buffer
        self.gather_threads = 64  # producer warps 1-2
        # consecutive h columns per thread and row (the W13 column order): 4 -> 8-byte stores; 2 -> 4-byte stores, the order
        # the fused kernel needs (H100, H=3: 1.51 vs 1.88 ms; 16-byte stores measured no faster than 8-byte ones)
        if h_vec not in (2, 4):
            raise ValueError(f"h_vec must be 2 or 4, got {h_vec}")
        self.h_vec = h_vec
        if dim % bk or n2 % (2 * bn) or bn % (8 * h_vec):
            raise ValueError(f"unsupported K1 shape dim={dim} n2={n2} bn={bn}")
        self.dim, self.n2, self.inter = dim, n2, n2 // 2
        self.kb = dim // bk  # k-blocks of the resident A block
        self.nt = (
            n2 // bn
        )  # N tiles per block (even: the two consumer warpgroups alternate)
        self.cluster_m = cluster_m
        self.alpha, self.limit = float(alpha), float(limit)
        a_block_bytes = self.bm * dim * 2
        self.a_bufs = (
            2 if 2 * a_block_bytes + 4 * bn * bk * 2 <= _SMEM_BYTES - 2048 else 1
        )
        stage_bytes = bn * bk * 2
        max_stages = (_SMEM_BYTES - 2048 - self.a_bufs * a_block_bytes) // stage_bytes
        self.b_stages = min(max_stages, 8) if b_stages == 0 else b_stages
        if self.b_stages < 2 or self.b_stages > max_stages:
            raise ValueError(
                f"K1 SMEM budget: a_bufs={self.a_bufs} b_stages={self.b_stages} max={max_stages}"
            )
        # D512 gathers a 128 KiB activation block. Rolling its eight K
        # panels avoids keeping unrolled TMA and WGMMA descriptors live.
        self.fast_path = (
            skip_upper
            and dim == 512
            and n2 == 4096
            and bn == 128
            and bk == 64
            and h_vec == 4
            and cluster_m in (1, 2)
            and gather_a
        )
        self.skip_upper = skip_upper
        self.threads = 384  # producer warpgroup + 2 consumer warpgroups

    def _st_coord(self, i):
        """Store i of a thread -> (m64 block, row half, column block)."""
        nblk = self.bn // (8 * self.h_vec)
        return i // (2 * nblk), (i // nblk) % 2, i % nblk

    def _store_h(self, h_base, off, i, hreg):
        """Store of this thread's ``h_vec`` consecutive h columns for store i."""
        m, rh, blk = self._st_coord(i)
        addr = (
            h_base + (off + ((64 * m + 8 * rh) * self.inter + 4 * self.h_vec * blk)) * 2
        )
        if self.h_vec == 2:
            _st_global_b32(addr, hreg[0])
        else:
            _st_global_v2_b32(addr, hreg[0], hreg[1], self.fast_path)

    def _gather_chunk(self, atom, x, target, slot, row, column, i):
        for kb in range(self.kb):
            # The flattened source array may exceed 2**31 elements.
            offset = cute.assume(
                cutlass.Int64(row) * self.dim + cutlass.Int64(column + kb * self.bk),
                divby=8,
            )
            source = cute.make_tensor(x.iterator + offset, cute.make_layout((8,)))
            cute.copy(atom, source, target[(None, i, 0, slot * self.kb + kb)])

    def _write_h(self, h_base, off, i, hreg, acc, limit, half_alpha):
        m, rh, blk = self._st_coord(i)
        for p in range(self.h_vec // 2):
            hp = [None, None]
            for e in range(2):
                idx = (self.bn // 2) * m + 2 * rh + 4 * (self.h_vec * blk + 2 * p + e)
                hp[e] = _swiglu(acc[idx], acc[idx + 1], limit, half_alpha)
            hreg[p] = _pack_bf16x2(hp[0], hp[1])
        self._store_h(h_base, off, i, hreg)

    @cute.jit
    def _stage_weight(
        self,
        tma_atom_b,
        tBgB,
        tBsB,
        tBgB_peer,
        tBsB_peer,
        n,
        kb,
        expert,
        slot,
        bar,
        shared,
        self_mask,
    ):
        if cutlass.const_expr(self.cluster_m == 1):
            cute.copy(
                tma_atom_b,
                tBgB[(None, n, kb, expert)],
                tBsB[(None, slot)],
                tma_bar_ptr=bar,
            )
        else:
            if shared:
                cute.copy(
                    tma_atom_b,
                    tBgB[(None, n, kb, expert)],
                    tBsB[(None, slot)],
                    tma_bar_ptr=bar,
                    mcast_mask=cutlass.Int16(3),
                )
            else:
                cute.copy(
                    tma_atom_b,
                    tBgB[(None, n, kb, expert)],
                    tBsB[(None, slot)],
                    tma_bar_ptr=bar,
                    mcast_mask=self_mask,
                )
                cute.copy(
                    tma_atom_b,
                    tBgB_peer[(None, n, kb, expert)],
                    tBsB_peer[(None, slot)],
                    tma_bar_ptr=bar,
                    mcast_mask=self_mask,
                )

    @cute.jit
    def _consume_panel(self, mma, acc, a, b, a_slot, b_slot, add: cutlass.Constexpr):
        for k in cutlass.range_constexpr(self.bk // 16):
            if cutlass.const_expr(k == 0 and not add):
                mma.set(warpgroup.Field.ACCUMULATE, False)
            cute.gemm(
                mma,
                acc,
                a[(None, None, k, a_slot)],
                b[(None, None, k, b_slot)],
                acc,
            )
            if cutlass.const_expr(k == 0 and not add):
                mma.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.commit_group()

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        h_ptr: cute.Pointer,
        blk_e_ptr: cute.Pointer,
        nvb_ptr: cute.Pointer,
        src_ptr: cute.Pointer,
        m_max: cutlass.Int32,
        groups: cutlass.Int32,
        a_rows: cutlass.Int32,
        num_ctas: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        # a_ptr: x rows [a_rows, D] (gather_a) or the permuted A buffer [m_max, D] (TMA)
        mA = cute.make_tensor(
            a_ptr, cute.make_layout((a_rows, self.dim), stride=(self.dim, 1))
        )
        mSrc = cute.make_tensor(src_ptr, cute.make_layout((m_max,)))
        mB = cute.make_tensor(
            w_ptr,
            cute.make_layout(
                (self.n2, self.dim, groups), stride=(self.dim, 1, self.n2 * self.dim)
            ),
        )
        mH = cute.make_tensor(
            h_ptr, cute.make_layout((m_max, self.inter), stride=(self.inter, 1))
        )
        mBlkE = cute.make_tensor(blk_e_ptr, cute.make_layout((m_max // self.bm,)))
        mNvb = cute.make_tensor(nvb_ptr, cute.make_layout((1,)))

        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _K_MAJOR,
            _K_MAJOR,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(64, self.bn),
        )
        a_smem_layout = _k_major_smem_layout(self.bm, self.bk, self.a_bufs * self.kb)
        b_smem_layout = _k_major_smem_layout(self.bn, self.bk, self.b_stages)
        tma_atom_a, tma_a = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mA,
            cute.slice_(a_smem_layout, (None, None, 0)),
            (self.bm, self.bk),
        )
        b_op = (
            cpasync.CopyBulkTensorTileG2SOp()
            if self.cluster_m == 1
            else cpasync.CopyBulkTensorTileG2SMulticastOp()
        )
        tma_atom_b, tma_b = cpasync.make_tiled_tma_atom(
            b_op,
            mB,
            cute.slice_(b_smem_layout, (None, None, 0)),
            (self.bn, self.bk),
            num_multicast=self.cluster_m,
        )

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.a_bufs * 2]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(a_smem_layout)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(b_smem_layout)], 1024
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            tma_atom_a,
            tma_a,
            mA,
            mSrc,
            tma_atom_b,
            tma_b,
            mH,
            mBlkE,
            mNvb,
            tiled_mma,
            a_smem_layout,
            b_smem_layout,
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[self.threads, 1, 1],
            cluster=[self.cluster_m, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        mA_tma: cute.Tensor,
        mX: cute.Tensor,
        mSrc: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        mH: cute.Tensor,
        mBlkE: cute.Tensor,
        mNvb: cute.Tensor,
        tiled_mma: cute.TiledMma,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
    ):
        cm = self.cluster_m
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = warp_idx // 4
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        cluster_idx = bidx // cm
        num_clusters = gdim // cm

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        if cutlass.const_expr(self.gather_a):
            a_pipe = pipeline.PipelineCpAsync.create(
                barrier_storage=storage.a_mbar.data_ptr(),
                num_stages=self.a_bufs,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, self.gather_threads
                ),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 256),
                defer_sync=True,
            )
        else:
            a_pipe = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.a_mbar.data_ptr(),
                num_stages=self.a_bufs,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 8
                ),  # 8 consumer warps, local only
                tx_count=self.bm * self.dim * 2,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
        b_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.b_mbar.data_ptr(),
            num_stages=self.b_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 4 * cm
            ),  # one warpgroup per stage, x cluster
            tx_count=self.bn * self.bk * 2,
            cta_layout_vmnk=cute.make_layout((1, cm, 1, 1)),
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(cm, 1), is_relaxed=True)

        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        gA = cute.local_tile(
            mA_tma, (self.bm, self.bk), (None, None)
        )  # (bm, bk, RestM, RestK)
        gB = cute.local_tile(
            mB, (self.bn, self.bk), (None, None, None)
        )  # (bn, bk, RestN, RestK, G)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA, 0, 2),
        )
        b_cta_layout = cute.make_layout(cm)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            cta_rank,
            b_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB, 0, 2),
        )
        tBsB_peer, tBgB_peer = tBsB, tBgB
        if cutlass.const_expr(cm == 2):
            tBsB_peer, tBgB_peer = cpasync.tma_partition(
                tma_atom_b,
                1 - cta_rank,
                b_cta_layout,
                cute.group_modes(sB, 0, 2),
                cute.group_modes(gB, 0, 2),
            )

        thr_mma = tiled_mma.get_slice(tidx % 128)
        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        acc_shape = thr_mma.partition_C(
            cute.make_identity_tensor((self.bm, self.bn))
        ).shape

        pipeline_init_wait(cluster_shape_mn=(cm, 1))
        num_tiles = mNvb[0]

        if wg_idx == 0:
            cute.arch.setmaxregister_decrease(40)
            if warp_idx == 0:
                a_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.a_bufs
                )
                b_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.b_stages
                )
                self_mask = cutlass.Int16(1) << cta_rank
                pair = cluster_idx
                while pair * cm < num_tiles:
                    tile = pair * cm + cta_rank
                    if tile >= num_tiles:
                        tile = (
                            pair * cm
                        )  # idle cluster member: mirror the peer (no stores)
                    expert = mBlkE[tile]
                    shared = cutlass.Boolean(False)
                    if cutlass.const_expr(cm == 2):
                        t1 = pair * 2 + 1
                        if t1 < num_tiles:
                            shared = mBlkE[pair * 2] == mBlkE[t1]
                    if cutlass.const_expr(not self.gather_a):
                        a_pipe.producer_acquire(a_state)
                        for kb in cutlass.range_constexpr(self.kb):
                            cute.copy(
                                tma_atom_a,
                                tAgA[(None, tile, kb)],
                                tAsA[(None, a_state.index * self.kb + kb)],
                                tma_bar_ptr=a_pipe.producer_get_barrier(a_state),
                            )
                        a_pipe.producer_commit(a_state)
                        a_state.advance()
                    for n in cutlass.range(self.nt, unroll=1):
                        if cutlass.const_expr(self.fast_path):
                            for kb in cutlass.range(self.kb, unroll=1):
                                b_pipe.producer_acquire(b_state)
                                self._stage_weight(
                                    tma_atom_b,
                                    tBgB,
                                    tBsB,
                                    tBgB_peer,
                                    tBsB_peer,
                                    n,
                                    kb,
                                    expert,
                                    b_state.index,
                                    b_pipe.producer_get_barrier(b_state),
                                    shared,
                                    self_mask,
                                )
                                b_pipe.producer_commit(b_state)
                                b_state.advance()
                        else:
                            for kb in cutlass.range_constexpr(self.kb):
                                b_pipe.producer_acquire(b_state)
                                self._stage_weight(
                                    tma_atom_b,
                                    tBgB,
                                    tBsB,
                                    tBgB_peer,
                                    tBsB_peer,
                                    n,
                                    kb,
                                    expert,
                                    b_state.index,
                                    b_pipe.producer_get_barrier(b_state),
                                    shared,
                                    self_mask,
                                )
                                b_pipe.producer_commit(b_state)
                                b_state.advance()
                    pair += num_clusters
                if cutlass.const_expr(not self.gather_a):
                    a_pipe.producer_tail(a_state)
                b_pipe.producer_tail(b_state)
            if cutlass.const_expr(self.gather_a):
                if (warp_idx == 1) | (warp_idx == 2):
                    # A row gather: thread t copies 16-byte chunk t%8 of rows t//8 + 8*i (i < 16) of every k-block,
                    # source row src[r] of x (padding rows read row 0: finite values, results never used).
                    gtid = tidx - 32
                    g_atom = cute.make_copy_atom(
                        cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                        cutlass.BFloat16,
                        num_bits_per_copy=128,
                    )
                    g_copy = cute.make_tiled_copy_tv(
                        g_atom,
                        cute.make_layout((8, 8), stride=(8, 1)),
                        cute.make_layout((1, 8), stride=(8, 1)),
                    )
                    tGsA = g_copy.get_slice(gtid).partition_D(
                        sA
                    )  # (V, RestM=16, RestK=1, slots)
                    g_row = gtid // 8
                    g_col = (gtid % 8) * 8
                    a_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.a_bufs
                    )
                    pair = cluster_idx
                    while pair * cm < num_tiles:
                        tile = pair * cm + cta_rank
                        if tile >= num_tiles:
                            tile = pair * cm
                        a_pipe.producer_acquire(a_state)
                        if cutlass.const_expr(self.fast_path):
                            for i in cutlass.range(self.bm // 8, unroll=2):
                                srow = cutlass.max(
                                    mSrc[tile * self.bm + g_row + 8 * i], 0
                                )
                                self._gather_chunk(
                                    g_atom, mX, tGsA, a_state.index, srow, g_col, i
                                )
                        else:
                            for i in cutlass.range_constexpr(self.bm // 8):
                                srow = cutlass.max(
                                    mSrc[tile * self.bm + g_row + 8 * i], 0
                                )
                                self._gather_chunk(
                                    g_atom, mX, tGsA, a_state.index, srow, g_col, i
                                )
                        a_pipe.producer_commit(a_state)
                        a_state.advance()
                        pair += num_clusters
                    a_pipe.producer_tail(a_state)

        if wg_idx > 0:
            cute.arch.setmaxregister_increase(232)
            mwg = wg_idx - 1  # consumer warpgroup 0 / 1
            lane = tidx % 32
            warp_in_wg = warp_idx % 4
            q = lane % 4
            acc = cute.make_rmem_tensor(acc_shape, cutlass.Float32)
            a_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.a_bufs
            )
            b_read = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.b_stages
            )
            if mwg == 1:
                b_read.advance(self.kb)
            pair = cluster_idx
            if mwg == 1:
                if pair * cm < num_tiles:
                    cute.arch.barrier_arrive(
                        barrier_id=1, number_of_threads=256
                    )  # warpgroup 0 goes first
            h_base = mH.iterator.toint()
            limit = cutlass.Float32(self.limit)
            half_alpha = cutlass.Float32(0.5 * self.alpha)
            n_half = self.nt // 2
            hcols = self.bn // 2
            hv = self.h_vec
            # thread stores: (m, rh, blk) -> hv consecutive h columns of one row
            n_st = (self.bm // 64) * 2 * (self.bn // (8 * hv))
            hreg = cute.make_rmem_tensor((hv // 2,), cutlass.Int32)
            row_in = 16 * warp_in_wg + lane // 4
            while pair * cm < num_tiles:
                tile = pair * cm + cta_rank
                valid = tile < num_tiles
                if cutlass.const_expr(self.fast_path):
                    row_base = cutlass.min(tile, num_tiles - 1) * self.bm
                    full = mSrc[row_base + 64] >= 0
                    first_row = row_base + 16 * warp_in_wg
                    live = (
                        mSrc[first_row] >= 0,
                        mSrc[first_row + 8] >= 0,
                        mSrc[first_row + 64] >= 0,
                        mSrc[first_row + 72] >= 0,
                    )
                more_tiles = cutlass.Int32(0)
                if (pair + num_clusters) * cm < num_tiles:
                    more_tiles = cutlass.Int32(1)
                a_pipe.consumer_wait(a_state)
                if cutlass.const_expr(self.gather_a):
                    cute.arch.fence_proxy(
                        "async.shared", space="cta"
                    )  # cp.async (generic proxy) -> wgmma (async proxy)
                a_slot = a_state.index * self.kb
                for j in cutlass.range(n_half, unroll=1):
                    n = 2 * j + mwg
                    b_rel = b_read.clone()
                    cute.arch.barrier(
                        barrier_id=1 + mwg, number_of_threads=256
                    )  # my turn on the tensor cores
                    warpgroup.fence()
                    if cutlass.const_expr(self.fast_path):
                        b_pipe.consumer_wait(b_read)
                        self._consume_panel(
                            tiled_mma, acc, tCrA, tCrB, a_slot, b_read.index, False
                        )
                        b_read.advance()
                        for k_block in cutlass.range(1, self.kb, unroll=1):
                            b_pipe.consumer_wait(b_read)
                            self._consume_panel(
                                tiled_mma,
                                acc,
                                tCrA,
                                tCrB,
                                a_slot + k_block,
                                b_read.index,
                                True,
                            )
                            warpgroup.wait_group(1)
                            b_pipe.consumer_release(b_rel)
                            b_read.advance()
                            b_rel.advance()
                    else:
                        for kb in cutlass.range_constexpr(self.kb):
                            b_pipe.consumer_wait(b_read)
                            for k in cutlass.range_constexpr(self.bk // 16):
                                if cutlass.const_expr(kb == 0 and k == 0):
                                    tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                                cute.gemm(
                                    tiled_mma,
                                    acc,
                                    tCrA[(None, None, k, a_slot + kb)],
                                    tCrB[(None, None, k, b_read.index)],
                                    acc,
                                )
                                tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                            warpgroup.commit_group()
                            if cutlass.const_expr(kb > 0):
                                warpgroup.wait_group(1)
                                b_pipe.consumer_release(b_rel)
                                b_rel.advance()
                            b_read.advance()
                    do_arrive = cutlass.Int32(
                        1
                    )  # the very last mainloop (warpgroup 1) has no partner turn to open
                    if mwg == 1:
                        if j == n_half - 1:
                            if more_tiles == 0:
                                do_arrive = cutlass.Int32(0)
                    if do_arrive == 1:
                        cute.arch.barrier_arrive(
                            barrier_id=2 - mwg, number_of_threads=256
                        )  # partner's turn
                    warpgroup.wait_group(0)
                    if cutlass.const_expr(self.fast_path):
                        # Both consumers release their share after the final
                        # WGMMA. The next gather can overlap the SwiGLU stores.
                        if j == n_half - 1:
                            a_pipe.consumer_release(a_state)
                    b_pipe.consumer_release(b_rel)
                    b_read.advance(self.kb)
                    # clamped SwiGLU on (gate, up) = (acc[2i], acc[2i+1]); h rounded once to bf16. acc flat index
                    # c + 2*rh + 4*g + (bn/2)*m <-> tile column 8g + 2q + c, row 64m + 16*warp + 8rh + lane/4; group
                    # g = hv*blk + s carries h column hv*(4*blk + q) + s of this tile (see sm90_w13_column_order).
                    off = cutlass.Int64(tile * self.bm + row_in) * self.inter + (
                        n * hcols + hv * q
                    )
                    if cutlass.const_expr(self.fast_path):
                        if valid:
                            # FC2 fetches the lower half and any partially occupied
                            # upper half in full. Only skip the entire 64-row region
                            # when both projections agree it has no live outputs.
                            # Interleave independent row groups in pairs of
                            # vector stores to overlap activation and writeback.
                            for stripe in cutlass.range_constexpr(2):
                                for group in cutlass.range_constexpr(4):
                                    if live[group]:
                                        for j_out in cutlass.range_constexpr(2):
                                            i = group * (n_st // 4) + 2 * stripe + j_out
                                            self._write_h(
                                                h_base,
                                                off,
                                                i,
                                                hreg,
                                                acc,
                                                limit,
                                                half_alpha,
                                            )
                                    elif full | (group < 2) | (not self.skip_upper):
                                        hreg[0] = cutlass.Int32(0)
                                        hreg[1] = cutlass.Int32(0)
                                        for j_out in cutlass.range_constexpr(2):
                                            self._store_h(
                                                h_base,
                                                off,
                                                j_out
                                                + group * (n_st // 4)
                                                + 2 * stripe,
                                                hreg,
                                            )
                    else:
                        if valid:
                            for i in cutlass.range_constexpr(n_st):
                                self._write_h(
                                    h_base, off, i, hreg, acc, limit, half_alpha
                                )
                if cutlass.const_expr(not self.fast_path):
                    a_pipe.consumer_release(a_state)
                a_state.advance()
                pair += num_clusters
        if cutlass.const_expr(cm > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()


class Sm90DownKernel:
    """K2 computes h[r, :] @ W_down[e(r)] for routed rows.
    Accumulate in fp32 and round once to bf16 when writing y [m_max, D].

    Weights: ``w2`` [G, D, I] (K-major, i.e. W_down transposed) with the rows in ``sm90_w2_row_order``.
    """

    def __init__(
        self,
        dim: int,
        inter: int,
        *,
        bk: int = 64,
        cluster_m: int = 1,
        stages: int = 3,
        skip_upper: bool = False,
    ):
        self.bm, self.bk = 128, bk
        self.skip_upper = skip_upper
        self.load_m = 64 if skip_upper else self.bm
        self.bn = min(dim, 256)
        if dim % self.bn or inter % bk or self.bn % 32:
            raise ValueError(f"unsupported K2 shape dim={dim} inter={inter}")
        self.dim, self.inter = dim, inter
        self.nt = dim // self.bn
        self.kt = inter // bk
        self.cluster_m = cluster_m
        stage_bytes = (self.bm + self.bn) * bk * 2
        max_stages = (_SMEM_BYTES - 2048) // stage_bytes
        self.stages = min(max_stages, 12) if stages == 0 else stages
        if self.stages < 2 or self.stages > max_stages:
            raise ValueError(f"K2 SMEM budget: stages={self.stages} max={max_stages}")
        self.threads = 384

    @cute.jit
    def __call__(
        self,
        h_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        blk_e_ptr: cute.Pointer,
        nvb_ptr: cute.Pointer,
        src_ptr: cute.Pointer,
        m_max: cutlass.Int32,
        groups: cutlass.Int32,
        num_ctas: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        mA = cute.make_tensor(
            h_ptr, cute.make_layout((m_max, self.inter), stride=(self.inter, 1))
        )
        mB = cute.make_tensor(
            w_ptr,
            cute.make_layout(
                (self.dim, self.inter, groups),
                stride=(self.inter, 1, self.dim * self.inter),
            ),
        )
        mY = cute.make_tensor(
            y_ptr, cute.make_layout((m_max, self.dim), stride=(self.dim, 1))
        )
        mBlkE = cute.make_tensor(blk_e_ptr, cute.make_layout((m_max // self.bm,)))
        mNvb = cute.make_tensor(nvb_ptr, cute.make_layout((1,)))
        mSrc = cute.make_tensor(src_ptr, cute.make_layout((m_max,)))
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _K_MAJOR,
            _K_MAJOR,
            cutlass.Float32,
            (2, 1, 1),
            tiler_mn=(64, self.bn),
        )
        a_smem_layout = _k_major_smem_layout(self.bm, self.bk, self.stages)
        b_smem_layout = _k_major_smem_layout(self.bn, self.bk, self.stages)
        # Two consecutive 64x64 K-major loads alias one 128x64 MMA stage.
        load_layout = _k_major_smem_layout(
            self.load_m, self.bk, self.stages * (self.bm // self.load_m)
        )
        tma_atom_a, tma_a = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mA,
            cute.slice_(load_layout, (None, None, 0)),
            (self.load_m, self.bk),
        )
        b_op = (
            cpasync.CopyBulkTensorTileG2SOp()
            if self.cluster_m == 1
            else cpasync.CopyBulkTensorTileG2SMulticastOp()
        )
        tma_atom_b, tma_b = cpasync.make_tiled_tma_atom(
            b_op,
            mB,
            cute.slice_(b_smem_layout, (None, None, 0)),
            (self.bn, self.bk),
            num_multicast=self.cluster_m,
        )

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(a_smem_layout)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(b_smem_layout)], 1024
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            tma_atom_a,
            tma_a,
            tma_atom_b,
            tma_b,
            mY,
            mBlkE,
            mNvb,
            mSrc,
            tiled_mma,
            load_layout,
            a_smem_layout,
            b_smem_layout,
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[self.threads, 1, 1],
            cluster=[self.cluster_m, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        mY: cute.Tensor,
        mBlkE: cute.Tensor,
        mNvb: cute.Tensor,
        mSrc: cute.Tensor,
        tiled_mma: cute.TiledMma,
        load_layout: cute.ComposedLayout,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
    ):
        cm = self.cluster_m
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = warp_idx // 4
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        cluster_idx = bidx // cm
        num_clusters = gdim // cm

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        a_bytes = self.bm * self.bk * 2
        b_bytes = self.bn * self.bk * 2
        pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8 * cm),
            tx_count=a_bytes + b_bytes,
            cta_layout_vmnk=cute.make_layout((1, cm, 1, 1)),
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(cm, 1), is_relaxed=True)

        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        sLoad = storage.sA.get_tensor(load_layout.outer, swizzle=load_layout.inner)
        gA = cute.local_tile(
            mA, (self.load_m, self.bk), (None, None)
        )  # (bm, bk, RestM, RestK)
        gB = cute.local_tile(
            mB, (self.bn, self.bk), (None, None, None)
        )  # (bn, bk, RestN, RestK, G)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sLoad, 0, 2),
            cute.group_modes(gA, 0, 2),
        )
        b_cta_layout = cute.make_layout(cm)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            cta_rank,
            b_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB, 0, 2),
        )
        tBsB_peer, tBgB_peer = tBsB, tBgB
        if cutlass.const_expr(cm == 2):
            tBsB_peer, tBgB_peer = cpasync.tma_partition(
                tma_atom_b,
                1 - cta_rank,
                b_cta_layout,
                cute.group_modes(sB, 0, 2),
                cute.group_modes(gB, 0, 2),
            )
        pipeline_init_wait(cluster_shape_mn=(cm, 1))
        num_tiles = mNvb[0]
        # Pair consecutive M tiles at a fixed N so both CTAs can read the
        # same weight panel via multicast. The last cluster may have only
        # one valid M tile. Its peer participates but never writes output.
        num_pairs = ((num_tiles + cm - 1) // cm) * self.nt
        unroll = 2 if cutlass.const_expr(self.skip_upper) else 1

        if wg_idx == 0:
            cute.arch.setmaxregister_decrease(40)
            if warp_idx == 0:
                state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.stages
                )
                self_mask = cutlass.Int16(1) << cta_rank
                pair = cluster_idx
                while pair < num_pairs:
                    first = pair // self.nt * cm
                    tile = cutlass.min(first + cta_rank, num_tiles - 1)
                    nidx = pair % self.nt
                    expert = mBlkE[tile]
                    shared = cutlass.Boolean(False)
                    if cutlass.const_expr(cm == 2):
                        shared = (
                            mBlkE[first] == mBlkE[cutlass.min(first + 1, num_tiles - 1)]
                        )
                    if cutlass.const_expr(self.skip_upper):
                        upper = mSrc[tile * self.bm + 64] >= 0
                        tx_bytes = cutlass.Int32(b_bytes + a_bytes // 2)
                        if upper:
                            tx_bytes += a_bytes // 2
                    for kt in cutlass.range(self.kt, unroll=unroll):
                        if cutlass.const_expr(self.skip_upper):
                            # Arm the barrier for exactly the copies issued below.
                            pipe.sync_object_empty.wait(state.index, state.phase)
                            pipe.sync_object_full.arrive_and_expect_tx(
                                state.index, tx_bytes
                            )
                            bar = pipe.producer_get_barrier(state)
                            cute.copy(
                                tma_atom_a,
                                tAgA[(None, tile * 2, kt)],
                                tAsA[(None, state.index * 2)],
                                tma_bar_ptr=bar,
                            )
                            if upper:
                                cute.copy(
                                    tma_atom_a,
                                    tAgA[(None, tile * 2 + 1, kt)],
                                    tAsA[(None, state.index * 2 + 1)],
                                    tma_bar_ptr=bar,
                                )
                        else:
                            pipe.producer_acquire(state)
                            bar = pipe.producer_get_barrier(state)
                            cute.copy(
                                tma_atom_a,
                                tAgA[(None, tile, kt)],
                                tAsA[(None, state.index)],
                                tma_bar_ptr=bar,
                            )
                        if cutlass.const_expr(cm == 1):
                            cute.copy(
                                tma_atom_b,
                                tBgB[(None, nidx, kt, expert)],
                                tBsB[(None, state.index)],
                                tma_bar_ptr=bar,
                            )
                        else:
                            if shared:
                                cute.copy(
                                    tma_atom_b,
                                    tBgB[(None, nidx, kt, expert)],
                                    tBsB[(None, state.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=cutlass.Int16(3),
                                )
                            else:
                                cute.copy(
                                    tma_atom_b,
                                    tBgB[(None, nidx, kt, expert)],
                                    tBsB[(None, state.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=self_mask,
                                )
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_peer[(None, nidx, kt, expert)],
                                    tBsB_peer[(None, state.index)],
                                    tma_bar_ptr=bar,
                                    mcast_mask=self_mask,
                                )
                        pipe.producer_commit(state)
                        state.advance()
                    pair += num_clusters
                pipe.producer_tail(state)

        if wg_idx > 0:
            cute.arch.setmaxregister_increase(232)
            mwg = wg_idx - 1
            thr_mma = tiled_mma.get_slice(
                tidx - 128
            )  # consumer threads 128..383 -> 0..255 (warpgroup 1 = rows 0..63)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCrA = tiled_mma.make_fragment_A(tCsA)
            tCrB = tiled_mma.make_fragment_B(tCsB)
            acc = cute.make_rmem_tensor(
                thr_mma.partition_C(
                    cute.make_identity_tensor((self.bm, self.bn))
                ).shape,
                cutlass.Float32,
            )
            lane = tidx % 32
            warp_in_wg = warp_idx % 4
            q = lane % 4
            read = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.stages
            )
            rel = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.stages
            )
            y_base = mY.iterator.toint()
            pair = cluster_idx
            while pair < num_pairs:
                row_tile = pair // self.nt * cm + cta_rank
                valid = row_tile < num_tiles
                tile = cutlass.min(row_tile, num_tiles - 1)
                nidx = pair % self.nt
                compute = cutlass.Boolean(True)
                if cutlass.const_expr(self.skip_upper):
                    compute = (mwg == 0) | (mSrc[tile * self.bm + 64] >= 0)
                if compute:
                    warpgroup.fence()
                    pipe.consumer_wait(
                        read
                    )  # first k tile peeled: it zero-initialises the accumulators
                    for k in cutlass.range_constexpr(self.bk // 16):
                        if cutlass.const_expr(k == 0):
                            tiled_mma.set(warpgroup.Field.ACCUMULATE, False)
                        cute.gemm(
                            tiled_mma,
                            acc,
                            tCrA[(None, None, k, read.index)],
                            tCrB[(None, None, k, read.index)],
                            acc,
                        )
                        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
                    warpgroup.commit_group()
                    read.advance()
                    for _kt in cutlass.range(1, self.kt, unroll=unroll):
                        pipe.consumer_wait(read)
                        for k in cutlass.range_constexpr(self.bk // 16):
                            cute.gemm(
                                tiled_mma,
                                acc,
                                tCrA[(None, None, k, read.index)],
                                tCrB[(None, None, k, read.index)],
                                acc,
                            )
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        pipe.consumer_release(rel)
                        rel.advance()
                        read.advance()
                    warpgroup.wait_group(0)
                    pipe.consumer_release(rel)
                    rel.advance()
                else:
                    # The skipped warpgroup still owes one release per stage.
                    for _kt in cutlass.range(self.kt, unroll=1):
                        pipe.consumer_wait(read)
                        pipe.consumer_release(rel)
                        rel.advance()
                        read.advance()
                if valid & compute:
                    row0 = cutlass.Int64(
                        tile * self.bm + 64 * mwg + 16 * warp_in_wg + lane // 4
                    )
                    col0 = nidx * self.bn + 8 * q
                    for rh in cutlass.range_constexpr(2):
                        rowoff = (row0 + 8 * rh) * self.dim + col0
                        for b in cutlass.range_constexpr(self.bn // 32):
                            _store_y8(
                                y_base,
                                rowoff + 32 * b,
                                acc,
                                16 * b + 2 * rh,
                                self.skip_upper,
                            )
                pair += num_clusters
        if cutlass.const_expr(cm > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()


class Sm90FusedMlpKernel:
    """Flash-MLP: y[r, :] = swiglu7(A[r, :] @ W13[e(r)]) @ W_down[e(r)] per 128-row block, h kept on chip.

    Consumer warpgroup w owns rows 64w..64w+63 of the block and their y accumulators (64 x D fp32, split in 128-column
    halves). The block's A rows are gathered once (cp.async through ``src``) and stay in SMEM while the expert's weights
    stream through one ring of [128, 64] K-major tiles in consumption order: per chunk c of 64 intermediate units, D/64 W13
    tiles (the chunk's gate/up column pairs) then D/128 W_down tiles. Per chunk: gu = A @ W13_c (SS wgmma, 64 x 128 fp32),
    h = swiglu(gu) rounded once to bf16 straight into the register A operand of y += h @ W_down_c (RS wgmma). With the
    ``h_vec=2`` W13 column order the gu accumulators of a thread hold exactly the h values of its RS A fragment, and h is
    summed in natural order in k16 steps as K2 does, so y equals the two-kernel path bit for bit.

    The two warpgroups take turns on the tensor cores (named barriers), two turns per chunk: GEMM1 of chunk c, then GEMM2 of
    chunk c, so one warpgroup's SwiGLU runs under the other's wgmmas. GEMM2(c) is retired before GEMM1(c+1) is issued, so the
    h operand and the gate/up accumulators are never live together (64 x D y + 64 x 128 gate/up fp32 per thread fit without
    wgmma serialisation). Every W tile and the A block are released only after the wgmma.wait_group that retires the
    wgmmas reading them.
    """

    def __init__(
        self,
        dim: int,
        inter: int,
        *,
        alpha: float = 1.702,
        limit: float = 7.0,
        stages: int = 0,
        a_bufs: int = 0,
    ):
        if dim not in (128, 256) or inter % 64 or inter < 128:
            raise ValueError(f"unsupported fused shape dim={dim} inter={inter}")
        self.bm, self.ic = 128, 64
        self.dim, self.inter = dim, inter
        self.kb = dim // 64  # W13 tiles per chunk (64-wide k-blocks of D)
        self.nd = dim // 128  # W_down tiles per chunk (128-row slices of D)
        self.nc = inter // self.ic  # chunks per block
        self.alpha, self.limit = float(alpha), float(limit)
        self.gather_threads = 64  # producer warps 1-2
        a_block = self.bm * dim * 2
        tile = 128 * 64 * 2
        budget = _SMEM_BYTES - 2048
        # a double-buffered A block (gather of block i+1 under block i) beats more weight stages: 1.63 vs 1.69 ms at D=256
        self.a_bufs = (
            a_bufs
            if a_bufs
            else (2 if 2 * a_block + (self.kb + self.nd) * tile <= budget else 1)
        )
        max_stages = (budget - self.a_bufs * a_block) // tile
        self.stages = min(max_stages, 12) if stages == 0 else stages
        if self.stages < self.kb + self.nd or self.stages > max_stages:
            raise ValueError(
                f"fused SMEM budget: a_bufs={self.a_bufs} stages={self.stages} max={max_stages}"
            )
        self.threads = 384

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        blk_e_ptr: cute.Pointer,
        nvb_ptr: cute.Pointer,
        src_ptr: cute.Pointer,
        m_max: cutlass.Int32,
        groups: cutlass.Int32,
        a_rows: cutlass.Int32,
        num_ctas: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        n2 = 2 * self.inter
        mX = cute.make_tensor(
            a_ptr, cute.make_layout((a_rows, self.dim), stride=(self.dim, 1))
        )
        mSrc = cute.make_tensor(src_ptr, cute.make_layout((m_max,)))
        mW13 = cute.make_tensor(
            w13_ptr,
            cute.make_layout(
                (n2, self.dim, groups), stride=(self.dim, 1, n2 * self.dim)
            ),
        )
        mW2 = cute.make_tensor(
            w2_ptr,
            cute.make_layout(
                (self.dim, self.inter, groups),
                stride=(self.inter, 1, self.dim * self.inter),
            ),
        )
        mY = cute.make_tensor(
            y_ptr, cute.make_layout((m_max, self.dim), stride=(self.dim, 1))
        )
        mBlkE = cute.make_tensor(blk_e_ptr, cute.make_layout((m_max // self.bm,)))
        mNvb = cute.make_tensor(nvb_ptr, cute.make_layout((1,)))
        mma1 = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _K_MAJOR,
            _K_MAJOR,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(64, 128),
        )
        mma2 = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _K_MAJOR,
            _K_MAJOR,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(64, 128),
            a_source=warpgroup.OperandSource.RMEM,
        )
        a_smem_layout = _k_major_smem_layout(self.bm, 64, self.a_bufs * self.kb)
        w_smem_layout = _k_major_smem_layout(128, 64, self.stages)
        w_tile = cute.slice_(w_smem_layout, (None, None, 0))
        tma_atom_13, tma_13 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mW13, w_tile, (128, 64)
        )
        tma_atom_2, tma_2 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mW2, w_tile, (128, 64)
        )

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.a_bufs * 2]
            w_mbar: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(a_smem_layout)], 1024
            ]
            sW: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(w_smem_layout)], 1024
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            mX,
            mSrc,
            tma_atom_13,
            tma_13,
            tma_atom_2,
            tma_2,
            mY,
            mBlkE,
            mNvb,
            mma1,
            mma2,
            a_smem_layout,
            w_smem_layout,
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[self.threads, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mSrc: cute.Tensor,
        tma_atom_13: cute.CopyAtom,
        mW13: cute.Tensor,
        tma_atom_2: cute.CopyAtom,
        mW2: cute.Tensor,
        mY: cute.Tensor,
        mBlkE: cute.Tensor,
        mNvb: cute.Tensor,
        mma1: cute.TiledMma,
        mma2: cute.TiledMma,
        a_smem_layout: cute.ComposedLayout,
        w_smem_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = warp_idx // 4
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_13)
            cpasync.prefetch_descriptor(tma_atom_2)
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        a_pipe = pipeline.PipelineCpAsync.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=self.a_bufs,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.gather_threads
            ),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 256),
            defer_sync=True,
        )
        w_pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.w_mbar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 8
            ),  # both consumer warpgroups read every tile
            tx_count=128 * 64 * 2,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sW = storage.sW.get_tensor(w_smem_layout.outer, swizzle=w_smem_layout.inner)
        g13 = cute.local_tile(
            mW13, (128, 64), (None, None, None)
        )  # (128, 64, chunks, D/64, G)
        g2 = cute.local_tile(
            mW2, (128, 64), (None, None, None)
        )  # (128, 64, D/128, chunks, G)
        t13s, t13g = cpasync.tma_partition(
            tma_atom_13,
            0,
            cute.make_layout(1),
            cute.group_modes(sW, 0, 2),
            cute.group_modes(g13, 0, 2),
        )
        t2s, t2g = cpasync.tma_partition(
            tma_atom_2,
            0,
            cute.make_layout(1),
            cute.group_modes(sW, 0, 2),
            cute.group_modes(g2, 0, 2),
        )
        pipeline_init_wait(cluster_shape_mn=(1, 1))
        num_tiles = mNvb[0]

        if wg_idx == 0:
            cute.arch.setmaxregister_decrease(40)
            if warp_idx == 0:  # weight tiles in consumption order
                state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.stages
                )
                tile = bidx
                while tile < num_tiles:
                    expert = mBlkE[tile]
                    for c in cutlass.range(self.nc, unroll=1):
                        for kb in cutlass.range_constexpr(self.kb):
                            w_pipe.producer_acquire(state)
                            cute.copy(
                                tma_atom_13,
                                t13g[(None, c, kb, expert)],
                                t13s[(None, state.index)],
                                tma_bar_ptr=w_pipe.producer_get_barrier(state),
                            )
                            w_pipe.producer_commit(state)
                            state.advance()
                        for n in cutlass.range_constexpr(self.nd):
                            w_pipe.producer_acquire(state)
                            cute.copy(
                                tma_atom_2,
                                t2g[(None, n, c, expert)],
                                t2s[(None, state.index)],
                                tma_bar_ptr=w_pipe.producer_get_barrier(state),
                            )
                            w_pipe.producer_commit(state)
                            state.advance()
                    tile += gdim
                w_pipe.producer_tail(state)
            if (warp_idx == 1) | (warp_idx == 2):
                # A row gather (as K1): thread t copies 16-byte chunk t%8 of rows t//8 + 8*i (i < 16) of every k-block,
                # source row src[r] of x (padding rows read row 0: finite values, results never used).
                gtid = tidx - 32
                g_atom = cute.make_copy_atom(
                    cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                    cutlass.BFloat16,
                    num_bits_per_copy=128,
                )
                g_copy = cute.make_tiled_copy_tv(
                    g_atom,
                    cute.make_layout((8, 8), stride=(8, 1)),
                    cute.make_layout((1, 8), stride=(8, 1)),
                )
                tGsA = g_copy.get_slice(gtid).partition_D(
                    sA
                )  # (V, RestM=16, RestK=1, slots)
                g_row = gtid // 8
                g_col = (gtid % 8) * 8
                a_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.a_bufs
                )
                tile = bidx
                while tile < num_tiles:
                    a_pipe.producer_acquire(a_state)
                    for i in cutlass.range_constexpr(self.bm // 8):
                        srow = cutlass.max(mSrc[tile * self.bm + g_row + 8 * i], 0)
                        for kb in cutlass.range_constexpr(self.kb):
                            off = cute.assume(  # 64-bit: x may exceed 2**31 elements
                                cutlass.Int64(srow) * self.dim
                                + cutlass.Int64(g_col + kb * 64),
                                divby=8,
                            )
                            src_view = cute.make_tensor(
                                mX.iterator + off, cute.make_layout((8,))
                            )
                            cute.copy(
                                g_atom,
                                src_view,
                                tGsA[(None, i, 0, a_state.index * self.kb + kb)],
                            )
                    a_pipe.producer_commit(a_state)
                    a_state.advance()
                    tile += gdim
                a_pipe.producer_tail(a_state)

        if wg_idx > 0:
            cute.arch.setmaxregister_increase(232)
            mwg = (
                wg_idx - 1
            )  # consumer warpgroup 0 / 1: rows 0..63 / 64..127 of the block
            lane = tidx % 32
            warp_in_wg = warp_idx % 4
            q = lane % 4
            thr1 = mma1.get_slice(tidx % 128)
            thr2 = mma2.get_slice(tidx % 128)
            sA_w = cute.local_tile(sA, (64, 64), (None, None, None))[
                (None, None, mwg, 0, None)
            ]  # my 64 rows
            tCrA = mma1.make_fragment_A(
                thr1.partition_A(sA_w)
            )  # (MMA, 1, 4, a_bufs * kb)
            tCrB1 = mma1.make_fragment_B(thr1.partition_B(sW))  # (MMA, 1, 4, stages)
            tCrB2 = mma2.make_fragment_B(thr2.partition_B(sW))
            acc_gu = thr1.make_fragment_C(thr1.partition_shape_C((64, 128)))
            acc_y = [
                thr2.make_fragment_C(thr2.partition_shape_C((64, 128)))
                for _ in range(self.nd)
            ]
            tCrH = thr2.make_fragment_A(
                thr2.partition_shape_A((64, self.ic))
            )  # bf16 ((2, 2, 2), 1, ic/16)
            h32 = cute.make_rmem_tensor(tCrH.layout, cutlass.Float32)
            read = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.stages
            )
            rel = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.stages
            )
            a_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.a_bufs
            )
            y_base = mY.iterator.toint()
            limit = cutlass.Float32(self.limit)
            half_alpha = cutlass.Float32(0.5 * self.alpha)
            row_in = 64 * mwg + 16 * warp_in_wg + lane // 4
            if mwg == 1:
                if bidx < num_tiles:
                    cute.arch.barrier_arrive(
                        barrier_id=1, number_of_threads=256
                    )  # warpgroup 0 takes the first turn
            tile = bidx
            while tile < num_tiles:
                more = cutlass.Int32(0)
                if tile + gdim < num_tiles:
                    more = cutlass.Int32(1)
                a_pipe.consumer_wait(a_state)
                cute.arch.fence_proxy(
                    "async.shared", space="cta"
                )  # cp.async (generic proxy) -> wgmma (async proxy)
                a_slot = a_state.index * self.kb
                for c in cutlass.range(self.nc, unroll=1):
                    # turn A(c): GEMM1 of chunk c, gate/up = A @ W13_c, one commit group per k-block
                    cute.arch.barrier(barrier_id=1 + mwg, number_of_threads=256)
                    warpgroup.wait_group(
                        0
                    )  # GEMM2(c-1) has retired: its h registers and W_down tiles are free
                    if c > 0:
                        for _n in cutlass.range_constexpr(self.nd):
                            w_pipe.consumer_release(rel)
                            rel.advance()
                    warpgroup.fence()
                    for kb in cutlass.range_constexpr(self.kb):
                        w_pipe.consumer_wait(read)
                        for k in cutlass.range_constexpr(4):
                            if cutlass.const_expr(kb == 0 and k == 0):
                                mma1.set(warpgroup.Field.ACCUMULATE, False)
                            cute.gemm(
                                mma1,
                                acc_gu,
                                tCrA[(None, None, k, a_slot + kb)],
                                tCrB1[(None, None, k, read.index)],
                                acc_gu,
                            )
                            mma1.set(warpgroup.Field.ACCUMULATE, True)
                        warpgroup.commit_group()
                        read.advance()
                    cute.arch.barrier_arrive(
                        barrier_id=2 - mwg, number_of_threads=256
                    )  # partner's turn
                    for kb in cutlass.range_constexpr(
                        self.kb
                    ):  # release each W13 tile once its wgmmas retired
                        warpgroup.wait_group(self.kb - 1 - kb)
                        w_pipe.consumer_release(rel)
                        rel.advance()
                    if c == self.nc - 1:
                        a_pipe.consumer_release(
                            a_state
                        )  # the block's last GEMM1 has retired
                    # SwiGLU of chunk c into the register A operand of GEMM2(c)
                    for s in cutlass.range_constexpr(self.ic // 16):
                        for v2 in cutlass.range_constexpr(2):
                            for v1 in cutlass.range_constexpr(2):
                                for v0 in cutlass.range_constexpr(2):
                                    idx = 4 * (4 * s + v0 + 2 * v2) + 2 * v1
                                    h32[((v0, v1, v2), 0, s)] = _swiglu(
                                        acc_gu[idx], acc_gu[idx + 1], limit, half_alpha
                                    )
                    tCrH.store(h32.load().to(cutlass.BFloat16))
                    # turn B(c): GEMM2 of chunk c, y += h @ W_down_c with h from registers (retired in turn A(c+1))
                    cute.arch.barrier(barrier_id=1 + mwg, number_of_threads=256)
                    warpgroup.fence()
                    for n in cutlass.range_constexpr(self.nd):
                        w_pipe.consumer_wait(read)
                        for k in cutlass.range_constexpr(self.ic // 16):
                            if cutlass.const_expr(k == 0):
                                mma2.set(warpgroup.Field.ACCUMULATE, c > 0)
                            cute.gemm(
                                mma2,
                                acc_y[n],
                                tCrH[(None, None, k)],
                                tCrB2[(None, None, k, read.index)],
                                acc_y[n],
                            )
                            mma2.set(warpgroup.Field.ACCUMULATE, True)
                        read.advance()
                    warpgroup.commit_group()
                    do_arrive = cutlass.Int32(
                        1
                    )  # warpgroup 1's very last turn has no partner turn to open
                    if mwg == 1:
                        if c == self.nc - 1:
                            if more == 0:
                                do_arrive = cutlass.Int32(0)
                    if do_arrive == 1:
                        cute.arch.barrier_arrive(
                            barrier_id=2 - mwg, number_of_threads=256
                        )
                warpgroup.wait_group(0)
                for _n in cutlass.range_constexpr(self.nd):
                    w_pipe.consumer_release(rel)
                    rel.advance()
                a_state.advance()
                # y rows of this warpgroup: 16-byte stores of 8 consecutive columns (sm90_w2_row_order)
                row = cutlass.Int64(tile * self.bm + row_in)
                for rh in cutlass.range_constexpr(2):
                    rowoff = (row + 8 * rh) * self.dim + 8 * q
                    for n in cutlass.range_constexpr(self.nd):
                        for b in cutlass.range_constexpr(4):
                            _store_y8(
                                y_base,
                                rowoff + 128 * n + 32 * b,
                                acc_y[n],
                                16 * b + 2 * rh,
                            )
                tile += gdim
