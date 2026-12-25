# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM100a fused flash-MLP expert kernel of the multi-head latent MoE: up GEMM, clamped SwiGLU and down GEMM per expert block,
with h kept on chip (2-CTA ``tcgen05.mma.cta_group::2``, M=256 tiles over pairs of same-expert 128-row blocks).

Per work unit (``_plan_cute.pair_units``: a pair of 128-row blocks of one expert, one block per CTA), for every chunk ``c`` of 128
intermediate units (256 interleaved gate/up columns of ``W13``):

- G1(c): ``acc1 = x_rows[src] @ W13[e, chunk c]^T`` (256 x 256 x D, fp32 in TMEM columns 0..255); the x rows are gathered once
  per unit by TMA gather4 in two 64-row halves using ``idx[64]``;
- epilogue warps: ``tcgen05.ld`` acc1, ``tcgen05.wait::ld``, release acc1 to the MMA warp, stream clamped SwiGLU straight to
  ``st.shared`` h(c) [128 x 128 per CTA] in the K-major 128B-swizzled operand-A layout, ``fence.proxy.async``;
- G2(c): ``y += h(c) @ W_down[e, :, chunk c]^T`` (256 x D x 128, fp32 in TMEM columns 256..511, resident for the whole unit).

MMA issue order per unit: G1(0), G1(1), G2(0), G1(2), G2(1), ..., G1(n-1), G2(n-2), G2(n-1): the SwiGLU of chunk c overlaps
G2(c-1) and G1(c+1), and h is double-buffered. One TMA ring streams the weight half-tiles (W13 then W_down, 128 x 64 bf16 per
CTA each) in that order from a warp of its own; another warp gathers the x rows; a dedicated warp issues 2-CTA multicast CLC
queries and publishes decoded unit metadata into a 4-stage shared work ring. Every ring stage, the resident A stages and the h
buffers are released only by ``tcgen05.commit``. The epilogue drains a unit's y (bf16, one rounding of the fp32 accumulators)
after the next unit's first chunk, through TMA stores staged in the h buffer of the unit's last chunk, one 32-column subtile
at a time.

Numerics equal the two-kernel path bit for bit: G1 is the up GEMM's 256x256x16 MMA sequence over D, h gets the same SwiGLU and
the same bf16 rounding, and G2 accumulates y over I in the same 16-wide K order as the down GEMM. Every y element is owned by
one CTA with a fixed order, so results are deterministic and independent of the grid.

Warps: 0-7 epilogue (two warpgroups, 128 accumulator columns each), 8 MMA, 9 weight TMA, 10 x gather, 11 2-CTA CLC scheduler.
Budget per CTA (D=256): TMEM 512 columns (acc1 256 + y 256); shared memory x block 64 KB + 2 h buffers 64 KB + 6 ring stages
x 16 KB + CLC/work ring (< 1 KB).
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ._sm100_gemm import BK, BM, SMEM_CAPACITY, _swiglu2, w13_group2_view

_RESERVED = 2048
CHUNK = 128  # intermediate units per chunk (256 accumulator columns of G1)


@dsl_user_op
def _smem_u32(ptr, *, loc=None, ip=None):
    return cutlass.Int32(llvm.ptrtoint(T.i32(), ptr.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _pack_bf16x2(lo, hi, *, loc=None, ip=None):
    """Round two fp32 to bf16 (RN) and pack them, ``lo`` at the lower address."""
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
def _st_shared_v4(addr, a, b, c, d, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Int32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def fused_b_stages(dim: int, h_stages: int = 1) -> int:
    """Weight-ring depth (128 x 64 bf16 half tiles) next to the resident x block and the h buffers, per CTA."""
    return (SMEM_CAPACITY - _RESERVED - BM * dim * 2 - h_stages * BM * CHUNK * 2) // (
        BM * BK * 2
    )


class FusedMlp2CtaSm100:
    """Persistent 12-warp 2-CTA CLC fused expert MLP (see the module docstring).

    :param dim: D (K of G1, N of G2); 256 (the y accumulator takes the other half of TMEM).
    :param inter: I, a multiple of ``CHUNK``.
    """

    def __init__(
        self,
        dim: int,
        inter: int,
        b_stages: int = 0,
        work_stages: int = 4,
        pdl: bool = True,
    ):
        if dim != 256 or inter % CHUNK:
            raise ValueError(
                f"fused kernel needs D=256 and I % {CHUNK} == 0, got D={dim} I={inter}"
            )
        self.dim, self.inter, self.pdl = dim, inter, pdl
        self.work_stages = work_stages
        self.bn = 256
        self.half_bn = self.bn // 2
        self.mma_tiler = (2 * BM, self.bn, BK)
        self.k1_tiles = dim // BK  # K tiles of G1 (resident A stages)
        self.k2_tiles = CHUNK // BK  # K tiles of G2 per chunk (h k-atoms)
        self.n_chunks = inter // CHUNK
        self.a_stages = self.k1_tiles
        self.h_stages = 2  # h buffers (CHUNK units x 128 rows each): the h write of chunk c+1 overlaps G2(c)
        self.b_stages = min(10, b_stages or fused_b_stages(dim, self.h_stages))
        # y leaves through TMA stores of (128, 32) subtiles staged in the h buffer of the unit's last chunk
        self.c_dtype = cutlass.BFloat16  # y: the fp32 accumulators rounded once
        self.y_bufs = 2  # staging buffers per epilogue warpgroup (32 KB in all)
        if self.b_stages < 4:
            raise ValueError("too little shared memory for the weight ring")
        self.epi_wgs = 2
        self.epilogue_warps = tuple(range(4 * self.epi_wgs))
        self.mma_warp = 4 * self.epi_wgs  # W8
        self.tma_warp = self.mma_warp + 1  # W9 (weights W13 + W2)
        self.gather_warp = self.tma_warp + 1  # W10 (x_rows gather4)
        self.sched_warp = self.gather_warp + 1  # W11 (2-CTA multicast CLC scheduler)
        self.threads = 32 * (self.sched_warp + 1)
        # each epilogue warpgroup owns 128 of the 256 accumulator columns: 64 h units = one 64-wide K atom of h
        self.wg_cols = self.bn // self.epi_wgs
        self.h_sub = 64  # G1 accumulator columns per SwiGLU half (32 h units); one tcgen05.ld takes 2 * h_sub
        self.y_sub = 32  # y columns per tcgen05.ld

    @cute.jit
    def _swiglu_stream_to_smem(self, rAcc, h_dst, row_in_8, half_alpha, limit):
        """Stream clamped SwiGLU outputs directly to 128B-swizzled sH without an intermediate register array."""
        for q in cutlass.range_constexpr(8):
            swz_addr = h_dst + ((q ^ row_in_8) * 16)
            base = 16 * q
            g0, u0 = rAcc[base + 0], rAcc[base + 2]
            g1, u1 = rAcc[base + 1], rAcc[base + 3]
            h0, h1 = _swiglu2(g0, u0, g1, u1, half_alpha, limit)
            w0 = _pack_bf16x2(h0, h1)

            g0, u0 = rAcc[base + 4], rAcc[base + 6]
            g1, u1 = rAcc[base + 5], rAcc[base + 7]
            h0, h1 = _swiglu2(g0, u0, g1, u1, half_alpha, limit)
            w1 = _pack_bf16x2(h0, h1)

            g0, u0 = rAcc[base + 8], rAcc[base + 10]
            g1, u1 = rAcc[base + 9], rAcc[base + 11]
            h0, h1 = _swiglu2(g0, u0, g1, u1, half_alpha, limit)
            w2 = _pack_bf16x2(h0, h1)

            g0, u0 = rAcc[base + 12], rAcc[base + 14]
            g1, u1 = rAcc[base + 13], rAcc[base + 15]
            h0, h1 = _swiglu2(g0, u0, g1, u1, half_alpha, limit)
            w3 = _pack_bf16x2(h0, h1)

            _st_shared_v4(swz_addr, w0, w1, w2, w3)

    @cute.jit
    def _store_y_subtile(
        self,
        rY,
        tRS_rC,
        tiled_r2s,
        tRS_sC,
        tma_atom_c,
        tCsC,
        tCgC,
        wg_bar,
        row_idx,
        buf,
        prev_m_blk,
        prev_store,
        col_tile,
        wait_prev,
    ):
        """Convert one 32-col y subtile fp32->bf16, stage to sC (aliasing sH), and emit TMA S2G."""
        if cutlass.const_expr(wait_prev):
            if row_idx == 0:
                cute.arch.cp_async_bulk_wait_group(self.y_bufs - 1, read=True)
            wg_bar.arrive_and_wait()
        tRS_rC.store(tiled_r2s.retile(rY).load().to(self.c_dtype))
        cute.copy(tiled_r2s, tRS_rC, tRS_sC[(None, None, None, buf)])
        cute.arch.fence_view_async_shared()
        wg_bar.arrive_and_wait()
        if row_idx == 0:
            if prev_store:
                cute.copy(
                    tma_atom_c, tCsC[(None, buf)], tCgC[(None, prev_m_blk, col_tile)]
                )
            cute.arch.cp_async_bulk_commit_group()

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mW13: cute.Tensor,
        mW2: cute.Tensor,
        mY: cute.Tensor,
        mBlkE: cute.Tensor,
        mNvb: cute.Tensor,
        mSrc: cute.Tensor,
        mUnits: cute.Tensor,
        mNumUnits: cute.Tensor,
        alpha: cutlass.Float32,
        limit: cutlass.Float32,
        num_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (2 * BM, self.bn, 16),
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_smem_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.BFloat16, self.a_stages
        )
        h_smem_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.BFloat16, self.k2_tiles * self.h_stages
        )
        c_smem_layout = sm100_utils.make_smem_layout_epi(
            self.c_dtype,
            utils.LayoutEnum.ROW_MAJOR,
            (BM, self.y_sub),
            self.h_stages * self.y_bufs * self.epi_wgs,
        )
        b_smem_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.BFloat16, self.b_stages
        )
        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((2, 1, 1)), (tiled_mma.thr_id,)
        )

        a_half_layout = cute.make_composed_layout(
            a_smem_layout.inner, 0, cute.make_layout((BM // 2, BK), stride=(BK, 1))
        )
        b_half_layout = cute.make_composed_layout(
            b_smem_layout.inner, 0, cute.make_layout((self.half_bn, BK), stride=(BK, 1))
        )
        gI = cute.make_tensor(
            mSrc.iterator, cute.make_layout((mSrc.shape[0], mA.shape[1]), stride=(1, 0))
        )
        a_tma_atom, a_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensor2DGather4G2SOp(tcgen05.CtaGroup.TWO),
            mA,
            a_half_layout,
            (BM // 2, BK),
            gmem_coord_tensor=gI,
        )
        b13_tma_atom, b13_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO),
            w13_group2_view(mW13),
            b_half_layout,
            (self.half_bn, BK),
        )
        b2_tma_atom, b2_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO),
            mW2,
            b_half_layout,
            (self.half_bn, BK),
        )
        c_tma_atom, c_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mY,
            cute.slice_(c_smem_layout, (None, None, 0)),
            (BM, self.y_sub),
        )
        self.kernel(
            tiled_mma,
            a_tma_atom,
            a_tma_tensor,
            b13_tma_atom,
            b13_tma_tensor,
            b2_tma_atom,
            b2_tma_tensor,
            c_tma_atom,
            c_tma_tensor,
            mBlkE,
            mNvb,
            mSrc,
            mUnits,
            mNumUnits,
            alpha,
            limit,
            cta_layout_vmnk,
            a_smem_layout,
            h_smem_layout,
            b_smem_layout,
            c_smem_layout,
        ).launch(
            grid=(2 * num_clusters, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b13: cute.CopyAtom,
        mW13: cute.Tensor,
        tma_atom_b2: cute.CopyAtom,
        mW2: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mY: cute.Tensor,
        mBlkE: cute.Tensor,
        mNvb: cute.Tensor,
        mSrc: cute.Tensor,
        mUnits: cute.Tensor,
        mNumUnits: cute.Tensor,
        alpha: cutlass.Float32,
        limit: cutlass.Float32,
        cta_layout_vmnk: cute.Layout,
        a_smem_layout: cute.ComposedLayout,
        h_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
        c_smem_layout: cute.ComposedLayout,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cta_rank = cute.arch.block_idx_in_cluster()
        is_leader = cta_rank == 0
        cluster_id = bidx >> 1

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b13)
            cpasync.prefetch_descriptor(tma_atom_b2)
            cpasync.prefetch_descriptor(tma_atom_c)

        @cute.struct
        class SharedStorage:
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.a_stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            y_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            h_mbar: cute.struct.MemRange[cutlass.Int64, 2 * self.h_stages]
            work_mbar: cute.struct.MemRange[cutlass.Int64, self.work_stages * 2]
            clc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            clc_response: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_addr: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        tmem_alloc_bar = pipeline.NamedBarrier(
            barrier_id=1 + self.epi_wgs,
            num_threads=32 * (1 + len(self.epilogue_warps)),
        )
        epi_all_bar = pipeline.NamedBarrier(
            barrier_id=2 + self.epi_wgs, num_threads=32 * len(self.epilogue_warps)
        )
        tmem = utils.TmemAllocator(
            storage.tmem_addr.ptr,
            barrier_for_retrieve=tmem_alloc_bar,
            allocator_warp_id=self.epilogue_warps[0],
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )

        a_stage_bytes = BM * BK * 2
        b_stage_bytes = self.half_bn * BK * 2
        b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.b_mbar.data_ptr(),
            num_stages=self.b_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=b_stage_bytes * 2,
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        a_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=self.a_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=a_stage_bytes * 2,
            cta_layout_vmnk=cta_layout_vmnk,
        )
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=2 * len(self.epilogue_warps)
            ),
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        y_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.y_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=2 * len(self.epilogue_warps)
            ),
            cta_layout_vmnk=cta_layout_vmnk,
        )
        h_producer, h_consumer = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.h_mbar.data_ptr(),
            num_stages=self.h_stages,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=2 * self.epi_wgs
            ),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        work_producer, work_consumer = pipeline.PipelineAsync.create(
            barrier_storage=storage.work_mbar.data_ptr(),
            num_stages=self.work_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=11),
            defer_sync=True,
        ).make_participants()
        clc_pipe = pipeline.PipelineClcFetchAsync.create(
            barrier_storage=storage.clc_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=64),
            tx_count=16,
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        clc_resp_ptr = storage.clc_response.data_ptr()
        sWork = smem.allocate_tensor(
            cutlass.Int32,
            cute.make_layout((self.work_stages, 4), stride=(4, 1)),
            byte_alignment=16,
        )
        pipeline_init_arrive(cluster_shape_mn=(2, 1), is_relaxed=True)

        sA = smem.allocate_tensor(
            cutlass.BFloat16,
            a_smem_layout.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout.inner,
        )
        h_bytes = cute.size_in_bytes(cutlass.BFloat16, h_smem_layout)
        h_buf = smem.allocate(h_bytes, byte_alignment=1024)
        sH = cute.make_tensor(
            cute.recast_ptr(h_buf, h_smem_layout.inner, dtype=cutlass.BFloat16),
            h_smem_layout.outer,
        )
        sC = cute.make_tensor(
            cute.recast_ptr(h_buf, c_smem_layout.inner, dtype=self.c_dtype),
            c_smem_layout.outer,
        )
        sB = smem.allocate_tensor(
            cutlass.BFloat16,
            b_smem_layout.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout.inner,
        )

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrH = tiled_mma.make_fragment_A(sH)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))

        sB_tma = cute.group_modes(
            cute.make_tensor(
                sB.iterator,
                cute.make_layout(
                    (self.half_bn, BK, self.b_stages),
                    stride=(BK, 1, self.half_bn * BK),
                ),
            ),
            0,
            2,
        )
        g13 = cute.local_tile(mW13, (self.half_bn, BK), (None, None, None))
        tBsB13, tBgB13 = cpasync.tma_partition(
            tma_atom_b13, 0, cute.make_layout(1), sB_tma, cute.group_modes(g13, 0, 2)
        )
        g2 = cute.local_tile(mW2, (self.half_bn, BK), (None, None, None))
        tBsB2, tBgB2 = cpasync.tma_partition(
            tma_atom_b2, 0, cute.make_layout(1), sB_tma, cute.group_modes(g2, 0, 2)
        )

        pipeline_init_wait(cluster_shape_mn=(2, 1))
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        num_blocks = mNvb[0]
        num_tiles = mNumUnits[0]

        # W11: 2-CTA multicast CLC scheduler -> publishes (m_blk, expert_id, store_out, valid) to sWork
        if warp_idx == self.sched_warp:
            clc_producer = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.ProducerConsumer, 1
            )
            clc_consumer = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, 1
            )
            unit_idx = cluster_id
            is_canceled = cutlass.Int32(1)
            while is_canceled != 0:
                if is_leader:
                    clc_pipe.producer_acquire(clc_producer)
                    with cute.arch.elect_one():
                        cute.arch.issue_clc_query(
                            clc_pipe.producer_get_barrier(clc_producer),
                            clc_resp_ptr,
                            multicast=True,
                        )
                    clc_producer.advance()

                if unit_idx < num_tiles:
                    wp = work_producer.acquire_and_advance()
                    b0 = mUnits[unit_idx]
                    expert_id = mBlkE[b0]
                    m_blk = b0
                    store_out = cutlass.select_(
                        is_leader, cutlass.Int32(1), cutlass.Int32(0)
                    )
                    if b0 + 1 < num_blocks:
                        if mBlkE[b0 + 1] == expert_id:
                            m_blk = b0 + cta_rank
                            store_out = cutlass.Int32(1)
                    with cute.arch.elect_one():
                        sWork[(wp.index, 0)] = m_blk
                        sWork[(wp.index, 1)] = expert_id
                        sWork[(wp.index, 2)] = store_out
                        sWork[(wp.index, 3)] = cutlass.Int32(1)
                        wp.commit()

                clc_pipe.consumer_wait(clc_consumer)
                next_first_cta, _ny, _nz, next_valid = cute.arch.clc_response(
                    clc_resp_ptr
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                clc_pipe.consumer_release(clc_consumer)
                clc_consumer.advance()
                unit_idx = next_first_cta >> 1
                is_canceled = next_valid

            wp = work_producer.acquire_and_advance()
            with cute.arch.elect_one():
                sWork[(wp.index, 0)] = cutlass.Int32(0)
                sWork[(wp.index, 1)] = cutlass.Int32(0)
                sWork[(wp.index, 2)] = cutlass.Int32(0)
                sWork[(wp.index, 3)] = cutlass.Int32(0)
                wp.commit()
            if is_leader:
                clc_pipe.producer_tail(clc_producer)
            work_producer.tail()

        # W10: x_rows gather4 producer (two 64-row halves with idx[64])
        elif warp_idx == self.gather_warp:
            lane = tidx & 31
            nblk = cutlass.Int32(0)
            gX_half = cute.local_tile(mA, (BM // 2, BK), (0, None))
            sA_half = cute.group_modes(
                cute.make_tensor(
                    sA.iterator,
                    cute.make_layout(
                        (BM // 2, BK, 2, self.a_stages),
                        stride=(BK, 1, (BM // 2) * BK, BM * BK),
                    ),
                ),
                0,
                2,
            )
            idx = cute.make_rmem_tensor(cute.make_layout((BM // 2,)), cutlass.Int32)
            gIdx = cute.make_tensor(
                idx.iterator,
                cute.make_layout((BM // 2, BK, self.k1_tiles), stride=(1, 0, 0)),
            )
            tAsA, tAgX, tAgI = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                sA_half,
                [cute.group_modes(gX_half, 0, 2), cute.group_modes(gIdx, 0, 2)],
            )
            wc = work_consumer.clone()
            wp = wc.wait_and_advance()
            m_blk = sWork[(wp.index, 0)]
            store_out = sWork[(wp.index, 2)]
            valid = sWork[(wp.index, 3)]
            with cute.arch.elect_one():
                wp.release()
            oob = cutlass.Int32(mA.shape[0])
            while valid != 0:
                pad = cutlass.select_(store_out == 0, oob, cutlass.Int32(-1))
                r0 = m_blk * BM + lane * 4
                s0 = cutlass.select_(
                    cutlass.max(mSrc[r0], pad) < 0, oob, cutlass.max(mSrc[r0], pad)
                )
                s1 = cutlass.select_(
                    cutlass.max(mSrc[r0 + 1], pad) < 0,
                    oob,
                    cutlass.max(mSrc[r0 + 1], pad),
                )
                s2 = cutlass.select_(
                    cutlass.max(mSrc[r0 + 2], pad) < 0,
                    oob,
                    cutlass.max(mSrc[r0 + 2], pad),
                )
                s3 = cutlass.select_(
                    cutlass.max(mSrc[r0 + 3], pad) < 0,
                    oob,
                    cutlass.max(mSrc[r0 + 3], pad),
                )
                for j in cutlass.range_constexpr(BM // 2):
                    idx[j] = cute.arch.shuffle_sync([s0, s1, s2, s3][j % 4], j // 4)
                for k_tile in cutlass.range_constexpr(self.k1_tiles):
                    a_state = pipeline.PipelineState(
                        self.a_stages,
                        nblk * self.a_stages + k_tile,
                        cutlass.Int32(k_tile),
                        (nblk & 1) ^ 1,
                    )
                    a_pipe.producer_acquire(a_state)
                    cute.copy(
                        tma_atom_a,
                        [tAgX[(None, k_tile)], tAgI[(None, k_tile)]],
                        tAsA[(None, 0, k_tile)],
                        tma_bar_ptr=a_pipe.producer_get_barrier(a_state),
                    )
                for j in cutlass.range_constexpr(BM // 2):
                    idx[j] = cute.arch.shuffle_sync(
                        [s0, s1, s2, s3][j % 4], 16 + j // 4
                    )
                for k_tile in cutlass.range_constexpr(self.k1_tiles):
                    a_state = pipeline.PipelineState(
                        self.a_stages,
                        nblk * self.a_stages + k_tile,
                        cutlass.Int32(k_tile),
                        (nblk & 1) ^ 1,
                    )
                    cute.copy(
                        tma_atom_a,
                        [tAgX[(None, k_tile)], tAgI[(None, k_tile)]],
                        tAsA[(None, 1, k_tile)],
                        tma_bar_ptr=a_pipe.producer_get_barrier(a_state),
                    )
                nblk += 1
                wp = wc.wait_and_advance()
                m_blk = sWork[(wp.index, 0)]
                store_out = sWork[(wp.index, 2)]
                valid = sWork[(wp.index, 3)]
                with cute.arch.elect_one():
                    wp.release()
            a_pipe.producer_tail(
                pipeline.PipelineState(
                    self.a_stages,
                    nblk * self.a_stages,
                    cutlass.Int32(0),
                    (nblk & 1) ^ 1,
                )
            )

        # W9: unified weight TMA producer (also releases CTA1's W8 slot for work_pipe parity)
        elif warp_idx == self.tma_warp:
            wc = work_consumer.clone()
            wp = wc.wait_and_advance()
            expert = sWork[(wp.index, 1)]
            valid = sWork[(wp.index, 3)]
            with cute.arch.elect_one():
                wp.release()
                if not is_leader:
                    wp.release()
            while valid != 0:
                for i_chunk in cutlass.range(self.n_chunks + 1, unroll=1):
                    if i_chunk < self.n_chunks:
                        for k_tile in cutlass.range_constexpr(self.k1_tiles):
                            b_pipe = b_producer.acquire_and_advance()
                            cute.copy(
                                tma_atom_b13,
                                tBgB13[(None, 2 * i_chunk + cta_rank, k_tile, expert)],
                                tBsB13[(None, b_pipe.index)],
                                tma_bar_ptr=b_pipe.barrier,
                            )
                    if i_chunk > 0:
                        for k_tile in cutlass.range_constexpr(self.k2_tiles):
                            b_pipe = b_producer.acquire_and_advance()
                            cute.copy(
                                tma_atom_b2,
                                tBgB2[
                                    (
                                        None,
                                        cta_rank,
                                        (i_chunk - 1) * self.k2_tiles + k_tile,
                                        expert,
                                    )
                                ],
                                tBsB2[(None, b_pipe.index)],
                                tma_bar_ptr=b_pipe.barrier,
                            )
                wp = wc.wait_and_advance()
                expert = sWork[(wp.index, 1)]
                valid = sWork[(wp.index, 3)]
                with cute.arch.elect_one():
                    wp.release()
                    if not is_leader:
                        wp.release()
            b_producer.tail()

        # W8: MMA consumer (CTA0 issues interleaved G1(i_chunk) -> G2(i_chunk-1))
        elif warp_idx == self.mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tAcc1 = tCtAcc_base[(None, None, None, 0)]
            tAccY = tCtAcc_base[(None, None, None, 1)]
            num_k_blocks = cute.size(tCrA, mode=[2])
            if is_leader:
                wc = work_consumer.clone()
                wp = wc.wait_and_advance()
                valid = sWork[(wp.index, 3)]
                with cute.arch.elect_one():
                    wp.release()
                nblk = cutlass.Int32(0)
                while valid != 0:
                    for i_chunk in cutlass.range(self.n_chunks + 1, unroll=1):
                        if i_chunk < self.n_chunks:
                            acc_empty = acc_producer.acquire_and_advance()
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for k_tile in cutlass.range_constexpr(self.k1_tiles):
                                a_state = pipeline.PipelineState(
                                    self.a_stages,
                                    nblk * self.a_stages + k_tile,
                                    cutlass.Int32(k_tile),
                                    nblk & 1,
                                )
                                if i_chunk == 0:
                                    a_pipe.consumer_wait(a_state)
                                b_pipe = b_consumer.wait_and_advance()
                                for k_blk in cutlass.range_constexpr(num_k_blocks):
                                    cute.gemm(
                                        tiled_mma,
                                        tAcc1,
                                        tCrA[(None, None, k_blk, k_tile)],
                                        tCrB[(None, None, k_blk, b_pipe.index)],
                                        tAcc1,
                                    )
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                b_pipe.release()
                                if i_chunk == self.n_chunks - 1:
                                    a_pipe.consumer_release(a_state)
                            acc_empty.commit()
                        if i_chunk > 0:
                            y_state = pipeline.PipelineState(
                                1, nblk, cutlass.Int32(0), (nblk & 1) ^ 1
                            )
                            if i_chunk == 1:
                                y_pipe.producer_acquire(y_state)
                            h_full = h_consumer.wait_and_advance()
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, i_chunk > 1)
                            for k_tile in cutlass.range_constexpr(self.k2_tiles):
                                b_pipe = b_consumer.wait_and_advance()
                                for k_blk in cutlass.range_constexpr(num_k_blocks):
                                    cute.gemm(
                                        tiled_mma,
                                        tAccY,
                                        tCrH[
                                            (
                                                None,
                                                None,
                                                k_blk,
                                                h_full.index * self.k2_tiles + k_tile,
                                            )
                                        ],
                                        tCrB[(None, None, k_blk, b_pipe.index)],
                                        tAccY,
                                    )
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                b_pipe.release()
                            h_full.release()
                            if i_chunk == self.n_chunks:
                                y_pipe.producer_commit(y_state)
                    nblk += 1
                    wp = wc.wait_and_advance()
                    valid = sWork[(wp.index, 3)]
                    with cute.arch.elect_one():
                        wp.release()
                y_pipe.producer_tail(
                    pipeline.PipelineState(1, nblk, cutlass.Int32(0), (nblk & 1) ^ 1)
                )
            acc_producer.tail()

        # W0..7: Epilogue (SwiGLU -> sH; deferred y drain -> sC -> TMA S2G)
        elif warp_idx < self.mma_warp:
            wg = warp_idx >> 2
            row_idx = tidx & 127
            wg_bar = pipeline.NamedBarrier(barrier_id=1 + wg, num_threads=128)
            tmem.allocate(512)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            def t2r(ncols):
                atom = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(ncols), tcgen05.Pack.NONE),
                    cutlass.Float32,
                )
                t0 = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, 0)], (BM, ncols))
                tiled = tcgen05.make_tmem_copy(atom, t0[(None, None, 0, 0)])
                thr = tiled.get_slice(row_idx)
                frag = thr.partition_D(cute.make_identity_tensor((BM, ncols))).shape
                return tiled, thr, frag

            tiled_h, thr_h, frag_h = t2r(2 * self.h_sub)
            tiled_y, thr_y, frag_y = t2r(self.y_sub)
            rAcc = cute.make_rmem_tensor(frag_h, cutlass.Float32)
            n_ysub = self.wg_cols // self.y_sub
            rY = cute.make_rmem_tensor(frag_y, cutlass.Float32)
            r2s_atom = sm100_utils.get_smem_store_op(
                utils.LayoutEnum.ROW_MAJOR, self.c_dtype, cutlass.Float32, tiled_y
            )
            tiled_r2s = cute.make_tiled_copy_D(r2s_atom, tiled_y)
            tRS_rC = cute.make_rmem_tensor(tiled_r2s.retile(rY).shape, self.c_dtype)

            tAcc1_epi = thr_h.partition_S(
                cute.flat_divide(
                    tCtAcc_base[((None, None), 0, 0, 0)], (BM, 2 * self.h_sub)
                )
            )
            tAccY_epi = thr_y.partition_S(
                cute.flat_divide(tCtAcc_base[((None, None), 0, 0, 1)], (BM, self.y_sub))
            )
            tRS_sC = tiled_r2s.get_slice(row_idx).partition_D(sC)
            gC_epi = cute.flat_divide(mY, (BM, self.y_sub))
            tCsC, tCgC = cpasync.tma_partition(
                tma_atom_c,
                0,
                cute.make_layout(1),
                cute.group_modes(sC, 0, 2),
                cute.group_modes(gC_epi, 0, 2),
            )

            half_alpha = alpha * cutlass.Float32(0.5)
            h_row = _smem_u32(sH.iterator) + wg * (BM * BK * 2) + row_idx * (BK * 2)
            row_in_8 = row_idx & 7

            wc = work_consumer.clone()
            wp = wc.wait_and_advance()
            m_blk = sWork[(wp.index, 0)]
            store = sWork[(wp.index, 2)] != 0
            active = sWork[(wp.index, 3)] != 0
            with cute.arch.elect_one():
                wp.release()

            nblk = cutlass.Int32(0)
            prev_m_blk = cutlass.Int32(0)
            prev_store = cta_rank == 0
            running = active
            while running:
                for i_chunk in cutlass.range(self.n_chunks, unroll=1):
                    if active:
                        acc_full = acc_consumer.wait_and_advance()
                        cute.copy(tiled_h, tAcc1_epi[(None, None, None, 0, wg)], rAcc)
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            acc_full.release()

                        if i_chunk < 2:
                            if row_idx == 0:
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                            wg_bar.arrive_and_wait()
                        h_empty = h_producer.acquire_and_advance()
                        h_dst = h_row + h_empty.index * (self.k2_tiles * BM * BK * 2)
                        self._swiglu_stream_to_smem(
                            rAcc, h_dst, row_in_8, half_alpha, limit
                        )
                        cute.arch.fence_view_async_shared()
                        wg_bar.arrive_and_wait()
                        if row_idx == 0:
                            h_empty.commit()

                    if i_chunk == 0 and nblk > 0:
                        ybuf = (nblk * self.n_chunks - 1) & (self.h_stages - 1)
                        y_state = pipeline.PipelineState(
                            1, nblk - 1, cutlass.Int32(0), (nblk - 1) & 1
                        )
                        y_pipe.consumer_wait(y_state)
                        for j in cutlass.range_constexpr(n_ysub):
                            col_tile = n_ysub * wg + j
                            cute.copy(
                                tiled_y,
                                tAccY_epi[(None, None, None, 0, col_tile)],
                                rY,
                            )
                            cute.arch.fence_view_async_tmem_load()
                            if cutlass.const_expr(j == n_ysub - 1):
                                with cute.arch.elect_one():
                                    y_pipe.consumer_release(y_state)
                            buf = (
                                ybuf * (self.y_bufs * self.epi_wgs)
                                + wg * self.y_bufs
                                + (j & (self.y_bufs - 1))
                            )
                            self._store_y_subtile(
                                rY,
                                tRS_rC,
                                tiled_r2s,
                                tRS_sC,
                                tma_atom_c,
                                tCsC,
                                tCgC,
                                wg_bar,
                                row_idx,
                                buf,
                                prev_m_blk,
                                prev_store,
                                col_tile,
                                j >= self.y_bufs,
                            )
                if active:
                    prev_m_blk = m_blk
                    prev_store = store
                    nblk += 1
                    wp = wc.wait_and_advance()
                    m_blk = sWork[(wp.index, 0)]
                    store = sWork[(wp.index, 2)] != 0
                    active = sWork[(wp.index, 3)] != 0
                    with cute.arch.elect_one():
                        wp.release()
                else:
                    running = False

            if row_idx == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
            epi_all_bar.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
