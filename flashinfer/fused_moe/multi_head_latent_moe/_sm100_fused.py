# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM100a fused flash-MLP expert kernel of the multi-head latent MoE: up GEMM, clamped SwiGLU and down GEMM per expert block,
with h kept on chip (2-CTA ``tcgen05.mma.cta_group::2``, M=256 tiles over pairs of same-expert 128-row blocks).

Per work unit (``_plan_cute.pair_units``: a pair of 128-row blocks of one expert, one block per CTA), for every chunk ``c`` of 128
intermediate units (256 interleaved gate/up columns of ``W13``):

- G1(c): ``acc1 = x_rows[src] @ W13[e, chunk c]^T`` (256 x 256 x D, fp32 in TMEM columns 0..255); the x rows are gathered once
  per unit by TMA gather4 into a resident A buffer (as in ``_sm100_gemm2cta``);
- epilogue warps: ``tcgen05.ld`` acc1, ``tcgen05.wait::ld``, release acc1 to the MMA warp, clamped SwiGLU, round to bf16 and
  ``st.shared`` h(c) [128 x 128 per CTA] straight into the K-major 128B-swizzled operand-A layout, ``fence.proxy.async``;
- G2(c): ``y += h(c) @ W_down[e, :, chunk c]^T`` (256 x D x 128, fp32 in TMEM columns 256..511, resident for the whole unit).

MMA issue order per unit: G1(0), G1(1), G2(0), G1(2), G2(1), ..., G1(n-1), G2(n-2), G2(n-1): the SwiGLU of chunk c overlaps
G2(c-1) and G1(c+1), and h is double-buffered. One TMA ring streams the weight half-tiles (W13 then W_down, 128 x 64 bf16 per
CTA each) in that order from a warp of its own; another warp gathers the x rows. Every ring stage, the resident A stages and
the h buffers are released only by ``tcgen05.commit``. The epilogue drains a unit's y (bf16, one rounding of the fp32 accumulators) after the
next unit's first chunk, through TMA stores staged in the h buffer of the unit's last chunk.

Numerics equal the two-kernel path bit for bit: G1 is the up GEMM's 256x256x16 MMA sequence over D, h gets the same SwiGLU and
the same bf16 rounding, and G2 accumulates y over I in the same 16-wide K order as the down GEMM. Every y element is owned by
one CTA with a fixed order, so results are deterministic and independent of the grid.

Warps: 0-7 epilogue (two warpgroups, 128 accumulator columns each), 8 MMA, 9 weight TMA, 10 x gather. Budget per CTA (D=256):
TMEM 512 columns (acc1 256 + y 256); shared memory x block 64 KB + 2 h buffers 64 KB + 6 ring stages x 16 KB.

Under the B200 power cap the kernel saves energy rather than only time: at H=12 it runs at ~1.38 GHz where the two GEMMs (which
round-trip h through L2/HBM) run at ~0.95 GHz, both at ~975 W.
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

from flashinfer.cute_dsl.cluster_pipeline import with_cluster_barriers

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
    """Persistent 2-CTA fused expert MLP (see the module docstring).

    :param dim: D (K of G1, N of G2); 256 (the y accumulator takes the other half of TMEM).
    :param inter: I, a multiple of ``CHUNK``.
    """

    def __init__(self, dim: int, inter: int, b_stages: int = 0, pdl: bool = True):
        if dim != 256 or inter % CHUNK:
            raise ValueError(
                f"fused kernel needs D=256 and I % {CHUNK} == 0, got D={dim} I={inter}"
            )
        self.dim, self.inter, self.pdl = dim, inter, pdl
        self.bn = 256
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
        self.mma_warp = 4 * self.epi_wgs
        self.tma_warp = self.mma_warp + 1  # weights
        self.gather_warp = self.tma_warp + 1  # x rows
        self.threads = 32 * (self.gather_warp + 1)
        # each epilogue warpgroup owns 128 of the 256 accumulator columns: 64 h units = one 64-wide K atom of h
        self.wg_cols = self.bn // self.epi_wgs
        self.h_sub = 64  # G1 accumulator columns per SwiGLU half (32 h units); one tcgen05.ld takes 2 * h_sub
        self.y_sub = 32  # y columns per tcgen05.ld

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
        c_tma_atom, c_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mY,
            cute.slice_(c_smem_layout, (None, None, 0)),
            (BM, self.y_sub),
        )
        b_smem_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.BFloat16, self.b_stages
        )
        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((2, 1, 1)), (tiled_mma.thr_id,)
        )

        slab_a = cute.make_composed_layout(
            a_smem_layout.inner, 0, cute.make_layout((BM, BK), stride=(BK, 1))
        )
        slab_b = cute.make_composed_layout(
            b_smem_layout.inner, 0, cute.make_layout((self.bn // 2, BK), stride=(BK, 1))
        )
        gI = cute.make_tensor(
            mSrc.iterator, cute.make_layout((mSrc.shape[0], mA.shape[1]), stride=(1, 0))
        )
        a_tma_atom, a_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensor2DGather4G2SOp(tcgen05.CtaGroup.TWO),
            mA,
            slab_a,
            (BM, BK),
            gmem_coord_tensor=gI,
        )
        b13_tma_atom, b13_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO),
            w13_group2_view(mW13),
            slab_b,
            (self.bn // 2, BK),
        )
        b2_tma_atom, b2_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO),
            mW2,
            slab_b,
            (self.bn // 2, BK),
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
        gdim, _, _ = cute.arch.grid_dim()
        v = cute.arch.block_idx_in_cluster()
        is_leader = v == 0
        cluster_id = bidx // 2
        num_clusters = gdim // 2

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b13)
            cpasync.prefetch_descriptor(tma_atom_b2)
            cpasync.prefetch_descriptor(tma_atom_c)

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.a_stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            y_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            h_mbar: cute.struct.MemRange[cutlass.Int64, 2 * self.h_stages]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buffer: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1 + self.epi_wgs, num_threads=32 * (1 + len(self.epilogue_warps))
        )
        epilogue_all_barrier = pipeline.NamedBarrier(
            barrier_id=2 + self.epi_wgs, num_threads=32 * len(self.epilogue_warps)
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buffer.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warps[0],
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )

        a_stage_bytes = BM * BK * 2
        b_stage_bytes = self.bn // 2 * BK * 2
        ab_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(),
            num_stages=self.b_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=b_stage_bytes * 2,
            cta_layout_vmnk=cta_layout_vmnk,
        )
        ab_producer, ab_consumer = with_cluster_barriers(ab_pipe).make_participants()
        a_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=self.a_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=a_stage_bytes * 2,
            cta_layout_vmnk=cta_layout_vmnk,
        )
        a_pipe = with_cluster_barriers(a_pipe)
        # G1 accumulator (MMA -> epilogue warps of both CTAs)
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=2 * len(self.epilogue_warps)
            ),
            cta_layout_vmnk=cta_layout_vmnk,
        )
        acc_producer, acc_consumer = with_cluster_barriers(acc_pipe).make_participants()
        # y accumulator (MMA -> epilogue warps of both CTAs), once per unit
        y_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.y_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=2 * len(self.epilogue_warps)
            ),
            cta_layout_vmnk=cta_layout_vmnk,
        )
        y_pipe = with_cluster_barriers(y_pipe)
        # h operand (epilogue warpgroups of both CTAs -> MMA; released by tcgen05.commit to both CTAs)
        h_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.h_mbar.data_ptr(),
            num_stages=self.h_stages,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=2 * self.epi_wgs
            ),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            cta_layout_vmnk=cta_layout_vmnk,
        )
        h_producer, h_consumer = with_cluster_barriers(h_pipe).make_participants()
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
        tCtAcc_fake = tiled_mma.make_fragment_C(
            cute.append(acc_shape, 2)
        )  # stage 0: G1 accumulator, stage 1: y

        sB_plain = cute.group_modes(
            cute.make_tensor(
                sB.iterator,
                cute.make_layout(
                    (self.bn // 2, BK, self.b_stages), stride=(BK, 1, self.bn // 2 * BK)
                ),
            ),
            0,
            2,
        )
        sA_plain = cute.group_modes(
            cute.make_tensor(
                sA.iterator,
                cute.make_layout((BM, BK, self.a_stages), stride=(BK, 1, BM * BK)),
            ),
            0,
            2,
        )
        g13 = cute.local_tile(
            mW13, (self.bn // 2, BK), (None, None, None)
        )  # (bn/2, BK, RestN, RestK, G)
        t13s, t13g = cpasync.tma_partition(
            tma_atom_b13, 0, cute.make_layout(1), sB_plain, cute.group_modes(g13, 0, 2)
        )
        g2 = cute.local_tile(mW2, (self.bn // 2, BK), (None, None, None))
        t2s, t2g = cpasync.tma_partition(
            tma_atom_b2, 0, cute.make_layout(1), sB_plain, cute.group_modes(g2, 0, 2)
        )

        pipeline_init_wait(cluster_shape_mn=(2, 1))
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        nvb = mNvb[0]
        num_units = mNumUnits[0]
        if warp_idx == self.gather_warp:
            # x rows of every unit: TMA gather4 into the resident A stages. A warp of its own, so the dependent loads of
            # the next unit's rows and the gather issue overlap the current unit instead of delaying the weight stream.
            gX = cute.local_tile(mA, (BM, BK), (0, None))
            idx = cute.make_rmem_tensor(cute.make_layout((BM,)), cutlass.Int32)
            lane = tidx % 32
            u = cluster_id
            nblk = cutlass.Int32(0)
            while u < num_units:
                b0 = mUnits[u]
                my_blk = b0
                # Rows nobody reads (padding rows, and the whole block of the idle CTA of a one-block unit) gather row
                # index T*H, past the end of x: TMA fills them with zeros, so the MMAs on them toggle no operand bits.
                # Under the power cap that energy goes to the clock (small T: most rows of a block are padding).
                oob = cutlass.Int32(mA.shape[0])
                pad = cutlass.select_(v == 1, oob, cutlass.Int32(-1))
                if b0 + 1 < nvb:
                    if mBlkE[b0 + 1] == mBlkE[b0]:
                        my_blk = b0 + v
                        pad = cutlass.Int32(-1)
                # 4 rows per lane (coalesced), then every lane collects all 128 by shuffles
                r0 = my_blk * BM + lane * 4
                s0 = cutlass.max(mSrc[r0], pad)
                s1 = cutlass.max(mSrc[r0 + 1], pad)
                s2 = cutlass.max(mSrc[r0 + 2], pad)
                s3 = cutlass.max(mSrc[r0 + 3], pad)
                s0 = cutlass.select_(s0 < 0, oob, s0)
                s1 = cutlass.select_(s1 < 0, oob, s1)
                s2 = cutlass.select_(s2 < 0, oob, s2)
                s3 = cutlass.select_(s3 < 0, oob, s3)
                for j in cutlass.range_constexpr(BM):
                    idx[j] = cute.arch.shuffle_sync([s0, s1, s2, s3][j % 4], j // 4)
                gIdx = cute.make_tensor(
                    idx.iterator,
                    cute.make_layout((BM, BK, self.k1_tiles), stride=(1, 0, 0)),
                )
                tAsA, tAgX, tAgI = cpasync.tma_partition(
                    tma_atom_a,
                    0,
                    cute.make_layout(1),
                    sA_plain,
                    [cute.group_modes(gX, 0, 2), cute.group_modes(gIdx, 0, 2)],
                )
                for k in cutlass.range_constexpr(self.k1_tiles):
                    a_state = pipeline.PipelineState(
                        self.a_stages,
                        nblk * self.a_stages + k,
                        cutlass.Int32(k),
                        (nblk & 1) ^ 1,
                    )
                    a_pipe.producer_acquire(a_state)
                    cute.copy(
                        tma_atom_a,
                        [tAgX[(None, k)], tAgI[(None, k)]],
                        tAsA[(None, k)],
                        tma_bar_ptr=a_pipe.producer_get_barrier(a_state),
                    )
                nblk += 1
                u += num_clusters
            a_tail = pipeline.PipelineState(
                self.a_stages, nblk * self.a_stages, cutlass.Int32(0), (nblk & 1) ^ 1
            )
            a_pipe.producer_tail(a_tail)

        elif warp_idx == self.tma_warp:
            # weight half tiles in MMA order. The expert ids are pipelined two units ahead with branch-free loads, so no
            # global load latency sits between the units' streams.
            last = cutlass.max(num_units - 1, cutlass.Int32(0))
            b_cur = cutlass.Int32(0)
            b_nxt = cutlass.Int32(0)
            if num_units > 0:
                b_cur = mUnits[cutlass.min(cluster_id, last)]
                b_nxt = mUnits[cutlass.min(cluster_id + num_clusters, last)]
            expert = mBlkE[b_cur]
            u = cluster_id
            while u < num_units:
                e_nxt = mBlkE[
                    b_nxt
                ]  # unit u + num_clusters (b_nxt was loaded a unit ago)
                b_nxt = mUnits[cutlass.min(u + 2 * num_clusters, last)]
                for c in cutlass.range(self.n_chunks + 1, unroll=1):
                    if c < self.n_chunks:
                        for k in cutlass.range_constexpr(self.k1_tiles):
                            handle = ab_producer.acquire_and_advance()
                            cute.copy(
                                tma_atom_b13,
                                t13g[(None, 2 * c + v, k, expert)],
                                t13s[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                            )
                    if c > 0:
                        for k in cutlass.range_constexpr(self.k2_tiles):
                            handle = ab_producer.acquire_and_advance()
                            cute.copy(
                                tma_atom_b2,
                                t2g[(None, v, (c - 1) * self.k2_tiles + k, expert)],
                                t2s[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                            )
                expert = e_nxt
                u += num_clusters
            ab_producer.tail()

        elif warp_idx == self.mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tAcc1 = tCtAcc_base[(None, None, None, 0)]
            tAccY = tCtAcc_base[(None, None, None, 1)]
            num_k_blocks = cute.size(tCrA, mode=[2])
            if is_leader:
                u = cluster_id
                nblk = cutlass.Int32(0)
                while u < num_units:
                    for c in cutlass.range(self.n_chunks + 1, unroll=1):
                        if c < self.n_chunks:
                            acc_empty = acc_producer.acquire_and_advance()
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for k in cutlass.range_constexpr(self.k1_tiles):
                                a_state = pipeline.PipelineState(
                                    self.a_stages,
                                    nblk * self.a_stages + k,
                                    cutlass.Int32(k),
                                    nblk & 1,
                                )
                                if c == 0:
                                    a_pipe.consumer_wait(a_state)
                                handle = ab_consumer.wait_and_advance()
                                for kb in cutlass.range_constexpr(num_k_blocks):
                                    cute.gemm(
                                        tiled_mma,
                                        tAcc1,
                                        tCrA[(None, None, kb, k)],
                                        tCrB[(None, None, kb, handle.index)],
                                        tAcc1,
                                    )
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                handle.release()
                                if c == self.n_chunks - 1:
                                    a_pipe.consumer_release(a_state)
                            acc_empty.commit()
                        if c > 0:
                            # one y stage per unit: phase from the unit count
                            y_state = pipeline.PipelineState(
                                1, nblk, cutlass.Int32(0), (nblk & 1) ^ 1
                            )
                            if c == 1:
                                y_pipe.producer_acquire(y_state)
                            h_full = h_consumer.wait_and_advance()
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, c > 1)
                            for k in cutlass.range_constexpr(self.k2_tiles):
                                handle = ab_consumer.wait_and_advance()
                                for kb in cutlass.range_constexpr(num_k_blocks):
                                    cute.gemm(
                                        tiled_mma,
                                        tAccY,
                                        tCrH[
                                            (
                                                None,
                                                None,
                                                kb,
                                                h_full.index * self.k2_tiles + k,
                                            )
                                        ],
                                        tCrB[(None, None, kb, handle.index)],
                                        tAccY,
                                    )
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                handle.release()
                            h_full.release()
                            if c == self.n_chunks:
                                y_pipe.producer_commit(y_state)
                    nblk += 1
                    u += num_clusters
                y_pipe.producer_tail(
                    pipeline.PipelineState(1, nblk, cutlass.Int32(0), (nblk & 1) ^ 1)
                )
            acc_producer.tail()

        elif warp_idx < self.mma_warp:
            wg = warp_idx // 4
            r = tidx % 128  # TMEM lane = row of this CTA's block
            wg_barrier = pipeline.NamedBarrier(barrier_id=1 + wg, num_threads=128)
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
                thr = tiled.get_slice(r)
                frag = thr.partition_D(cute.make_identity_tensor((BM, ncols))).shape
                return tiled, thr, frag

            # one tcgen05.ld of all 2 * h_sub accumulator columns of this warpgroup: the acc1 release then depends on a single
            # load, so ptxas cannot interleave half of the SwiGLU between two loads and the release (the MMA warp waits on it)
            tiled_h, thr_h, frag_h = t2r(2 * self.h_sub)
            tiled_y, thr_y, frag_y = t2r(self.y_sub)
            rAcc = cute.make_rmem_tensor(frag_h, cutlass.Float32)
            hw = cute.make_rmem_tensor(
                cute.make_layout((self.h_sub,)), cutlass.Int32
            )  # 2 x 32 packed bf16x2 words
            n_ysub = self.wg_cols // self.y_sub
            rYs = [
                cute.make_rmem_tensor(frag_y, cutlass.Float32) for _ in range(n_ysub)
            ]
            tAcc1_epi = thr_h.partition_S(
                cute.flat_divide(
                    tCtAcc_base[((None, None), 0, 0, 0)], (BM, 2 * self.h_sub)
                )
            )
            tAccY_epi = thr_y.partition_S(
                cute.flat_divide(tCtAcc_base[((None, None), 0, 0, 1)], (BM, self.y_sub))
            )

            half_alpha = alpha * cutlass.Float32(0.5)
            # this warpgroup writes K atom ``wg`` of h: row r at r * 128 B, 16-byte chunk q at (q ^ (r % 8)) * 16
            h_row = _smem_u32(sH.iterator) + wg * (BM * BK * 2) + r * (BK * 2)
            # y: TMEM -> registers -> (128, 32) staging subtiles in shared memory -> TMA store
            r2s_atom = sm100_utils.get_smem_store_op(
                utils.LayoutEnum.ROW_MAJOR, self.c_dtype, cutlass.Float32, tiled_y
            )
            tiled_r2s = cute.make_tiled_copy_D(r2s_atom, tiled_y)
            tRS_sC = tiled_r2s.get_slice(r).partition_D(sC)
            tRS_rC = cute.make_rmem_tensor(tiled_r2s.retile(rYs[0]).shape, self.c_dtype)
            gC_epi = cute.flat_divide(mY, (BM, self.y_sub))  # (BM, 32, RestM, RestN)
            tCsC, tCgC = cpasync.tma_partition(
                tma_atom_c,
                0,
                cute.make_layout(1),
                cute.group_modes(sC, 0, 2),
                cute.group_modes(gC_epi, 0, 2),
            )
            # Unit loop with one extra pass: the y of a unit is drained after the first chunk of the next unit, so the
            # next unit's G1(1) never waits on the y stores. y is staged in the h buffer of the unit's last chunk, which
            # the next unit writes again at its chunk 1 (after the staged stores have been read).
            u = cluster_id
            nblk = cutlass.Int32(0)
            pv_blk = cutlass.Int32(0)
            pv_store = v == 0
            while u < num_units + num_clusters:
                active = u < num_units
                my_blk = cutlass.Int32(0)
                store = v == 0
                if active:
                    b0 = mUnits[u]
                    expert = mBlkE[b0]
                    my_blk = b0
                    if b0 + 1 < nvb:
                        if mBlkE[b0 + 1] == expert:
                            my_blk = b0 + v
                            store = True
                for c in cutlass.range(self.n_chunks, unroll=1):
                    if active:
                        acc_full = acc_consumer.wait_and_advance()
                        cute.copy(tiled_h, tAcc1_epi[(None, None, None, 0, wg)], rAcc)
                        cute.arch.fence_view_async_tmem_load()  # tcgen05.wait::ld: the accumulator is in registers
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            acc_full.release()
                        for j in cutlass.range_constexpr(self.h_sub // 4):
                            h0, h1 = (
                                _swiglu2(  # columns 4j..4j+3: gate 2j, 2j+1, up 2j, 2j+1
                                    rAcc[4 * j],
                                    rAcc[4 * j + 2],
                                    rAcc[4 * j + 1],
                                    rAcc[4 * j + 3],
                                    half_alpha,
                                    limit,
                                )
                            )
                            hw[j] = _pack_bf16x2(h0, h1)
                            h0, h1 = _swiglu2(
                                rAcc[self.h_sub + 4 * j],
                                rAcc[self.h_sub + 4 * j + 2],
                                rAcc[self.h_sub + 4 * j + 1],
                                rAcc[self.h_sub + 4 * j + 3],
                                half_alpha,
                                limit,
                            )
                            hw[self.h_sub // 4 + j] = _pack_bf16x2(h0, h1)
                        if c < 2:
                            # the previous unit's y staging (in an h buffer) has been read by its TMA stores
                            if r == 0:
                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                            wg_barrier.arrive_and_wait()
                        h_empty = (
                            h_producer.acquire_and_advance()
                        )  # G2 of the chunk h_stages back has read this buffer
                        h_dst = h_row + h_empty.index * (self.k2_tiles * BM * BK * 2)
                        for q in cutlass.range_constexpr(8):
                            _st_shared_v4(
                                h_dst + ((q ^ (r % 8)) * 16),
                                hw[4 * q],
                                hw[4 * q + 1],
                                hw[4 * q + 2],
                                hw[4 * q + 3],
                            )
                        cute.arch.fence_view_async_shared()
                        wg_barrier.arrive_and_wait()
                        if r == 0:
                            h_empty.commit()
                    if c == 0 and nblk > 0:
                        ybuf = (nblk * self.n_chunks - 1) % self.h_stages
                        y_state = pipeline.PipelineState(
                            1, nblk - 1, cutlass.Int32(0), (nblk - 1) & 1
                        )
                        y_pipe.consumer_wait(y_state)
                        for j in cutlass.range_constexpr(n_ysub):
                            cute.copy(
                                tiled_y,
                                tAccY_epi[(None, None, None, 0, n_ysub * wg + j)],
                                rYs[j],
                            )
                        cute.arch.fence_view_async_tmem_load()  # tcgen05.wait::ld: y is in registers
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            y_pipe.consumer_release(y_state)
                        for j in cutlass.range_constexpr(n_ysub):
                            buf = (
                                ybuf * (self.y_bufs * self.epi_wgs)
                                + wg * self.y_bufs
                                + j % self.y_bufs
                            )
                            if cutlass.const_expr(j >= self.y_bufs):
                                if r == 0:
                                    cute.arch.cp_async_bulk_wait_group(
                                        self.y_bufs - 1, read=True
                                    )
                                wg_barrier.arrive_and_wait()
                            tRS_rC.store(
                                tiled_r2s.retile(rYs[j]).load().to(self.c_dtype)
                            )
                            cute.copy(
                                tiled_r2s, tRS_rC, tRS_sC[(None, None, None, buf)]
                            )
                            cute.arch.fence_view_async_shared()
                            wg_barrier.arrive_and_wait()
                            if r == 0:
                                if pv_store:
                                    cute.copy(
                                        tma_atom_c,
                                        tCsC[(None, buf)],
                                        tCgC[(None, pv_blk, n_ysub * wg + j)],
                                    )
                                cute.arch.cp_async_bulk_commit_group()
                pv_blk = my_blk
                pv_store = store
                nblk += 1
                u += num_clusters
            nblk -= 1
            if r == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
            epilogue_all_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
