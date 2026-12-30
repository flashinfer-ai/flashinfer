# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""D512/I2048 E4M3 2-CTA grouped projections based on the main BF16 path.

Keep source row scaling through TMA gather. Each expert has two scalar
weight scales, one for the interleaved gate/up tensor and one for down.
Use a shared power-of-two gain rule at both projections. The original
gain of 8 is retained outside the small-signal region.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ._route_cute import _bits_f32, _f32_bits
from ._sm100_gemm import BM, SMEM_CAPACITY, _c_bytes, _swiglu2, w13_group2_view

BK = 128
_RESERVED = 2048


def resident_b_stages_2cta(k_dim: int, bn: int = 256, c_stages: int = 4) -> int:
    """Weight-ring depth (half tiles) next to a resident K-wide A block and the up epilogue buffers, per CTA."""
    return (
        SMEM_CAPACITY - _c_bytes(1, epi_stages=c_stages) - _RESERVED - BM * k_dim
    ) // (bn // 2 * BK)


class GroupedGemm2CtaSm100:
    """Persistent 2-CTA tcgen05 grouped GEMM over pairs of 128-row expert blocks (see the module docstring).

    :param k_dim: K (D for up, I for down); a multiple of 64.
    :param n_dim: N (2I for up, D for down); a multiple of ``bn``.
    :param swiglu: up GEMM (FP8 h of width n_dim/2) or down GEMM (bf16 y of width n_dim).
    :param bn: N of the MMA (each CTA loads half of it).
    :param gather_resident: gather the A rows from ``x_rows`` by ``src`` (TMA gather4) into a resident per-block buffer.
    """

    def __init__(
        self,
        k_dim: int,
        n_dim: int,
        swiglu: bool,
        bn: int = 256,
        gather_resident: bool = False,
        epi_stages: int = 2,
        pdl: bool = True,
    ):
        if k_dim % BK or n_dim % bn or bn != 256:
            raise ValueError(
                f"unsupported 2-CTA GEMM tile: K={k_dim} N={n_dim} BN={bn}"
            )
        self.pdl = pdl  # programmatic dependent launch: prologue overlaps the previous kernel's tail
        self.k_dim, self.n_dim, self.swiglu, self.bn = k_dim, n_dim, swiglu, bn
        self.gather_resident = gather_resident
        self.mma_tiler = (2 * BM, bn, BK)
        self.num_k_tiles = k_dim // BK
        self.n_tiles = n_dim // bn
        self.split_n = (
            not swiglu and not gather_resident and (k_dim, n_dim) == (2048, 512)
        )
        self.n_tiles_per_unit = 1 if self.split_n else self.n_tiles
        self.c_dtype = cutlass.Float8E4M3FN if swiglu else cutlass.BFloat16
        self.epi_n = 32
        self.epi_acc_n = 2 * self.epi_n if swiglu else self.epi_n
        self.c_tile_n = bn // 2 if swiglu else bn
        self.num_subtiles = bn // self.epi_acc_n
        self.acc_stages = 2
        # D512/I2048 keeps all four A tiles resident. Two warpgroups handle the scaled epilogue.
        self.split_tma = gather_resident and swiglu and (k_dim, n_dim) == (512, 4096)
        self.epi_wgs = 2 if swiglu else 1
        self.epi_stages = epi_stages
        self.epilogue_warps = tuple(range(4 * self.epi_wgs))
        self.mma_warp = 4 * self.epi_wgs
        self.tma_warp = self.mma_warp + 1
        # Independently stream the weights while gather4 fetches the four
        # resident D512 activation tiles. Both pipelines already have their
        # own barriers and the MMA warp waits for each operand separately.
        self.a_warp = self.tma_warp + int(self.split_tma)
        # For D512, two gather warps fill alternate resident K stages.
        # The weight warp and each stage's single-producer protocol stay unchanged.
        self.gather_warps = 2 if self.split_tma else 1
        self.threads = 32 * (self.a_warp + self.gather_warps)
        c_bytes = _c_bytes(
            self.c_dtype.width // 8, self.epi_stages * self.epi_wgs, self.epi_n
        )
        half_b = bn // 2 * BK
        if gather_resident:
            self.a_stages = self.num_k_tiles
            self.b_stages = min(
                10, resident_b_stages_2cta(k_dim, bn, self.epi_stages * self.epi_wgs)
            )
            if self.b_stages < 4:
                raise ValueError(
                    "resident A block leaves too little shared memory for the weight ring"
                )
        else:
            self.ab_stages = min(
                8, (SMEM_CAPACITY - c_bytes - _RESERVED) // (BM * BK + half_b)
            )
            self.a_stages = self.b_stages = self.ab_stages
            if self.ab_stages < 3:
                raise ValueError("too little shared memory for the operand ring")

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mBlkE: cute.Tensor,
        mNvb: cute.Tensor,
        mSrc: cute.Tensor,
        mUnits: cute.Tensor,
        mNumUnits: cute.Tensor,
        mXScale: cute.Tensor,
        mUpScale: cute.Tensor,
        mDownScale: cute.Tensor,
        alpha: cutlass.Float32,
        limit: cutlass.Float32,
        num_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        op = tcgen05.MmaF8F6F4Op(
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            cutlass.Float32,
            (2 * BM, self.bn, 32),
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_smem_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.a_stages
        )
        b_smem_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.b_stages
        )
        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((2, 1, 1)), (tiled_mma.thr_id,)
        )

        # per-CTA boxes: the A block (BM rows) and the CTA's half of the weight tile (bn/2 rows), each one 128B-swizzle
        # atom of K wide, written as the dense row-major box (the atom applies the swizzle); 2-SM ops signal the leader
        slab_a = cute.make_composed_layout(
            a_smem_layout.inner, 0, cute.make_layout((BM, BK), stride=(BK, 1))
        )
        slab_b = cute.make_composed_layout(
            b_smem_layout.inner, 0, cute.make_layout((self.bn // 2, BK), stride=(BK, 1))
        )
        if cutlass.const_expr(self.gather_resident):
            gI = cute.make_tensor(
                mSrc.iterator,
                cute.make_layout((mSrc.shape[0], mA.shape[1]), stride=(1, 0)),
            )
            a_tma_atom, a_tma_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensor2DGather4G2SOp(tcgen05.CtaGroup.TWO),
                mA,
                slab_a,
                (BM, BK),
                gmem_coord_tensor=gI,
            )
        else:
            a_tma_atom, a_tma_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO),
                mA,
                slab_a,
                (BM, BK),
            )
        b_tma_atom, b_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO),
            w13_group2_view(mB) if self.swiglu else mB,
            slab_b,
            (self.bn // 2, BK),
        )
        epi_tile = (BM, self.epi_n)
        c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype,
            utils.LayoutEnum.ROW_MAJOR,
            epi_tile,
            self.epi_stages * self.epi_wgs,
        )
        c_tma_atom, c_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mC,
            cute.slice_(c_smem_layout_staged, (None, None, 0)),
            epi_tile,
        )
        self.kernel(
            tiled_mma,
            a_tma_atom,
            a_tma_tensor,
            b_tma_atom,
            b_tma_tensor,
            c_tma_atom,
            c_tma_tensor,
            mBlkE,
            mNvb,
            mSrc,
            mUnits,
            mNumUnits,
            mXScale,
            mUpScale,
            mDownScale,
            alpha,
            limit,
            cta_layout_vmnk,
            a_smem_layout,
            b_smem_layout,
            c_smem_layout_staged,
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
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC: cute.Tensor,
        mBlkE: cute.Tensor,
        mNvb: cute.Tensor,
        mSrc: cute.Tensor,
        mUnits: cute.Tensor,
        mNumUnits: cute.Tensor,
        mXScale: cute.Tensor,
        mUpScale: cute.Tensor,
        mDownScale: cute.Tensor,
        alpha: cutlass.Float32,
        limit: cutlass.Float32,
        cta_layout_vmnk: cute.Layout,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
        c_smem_layout_staged: cute.ComposedLayout,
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
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_c)

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.a_stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, self.acc_stages * 2]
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

        a_stage_bytes = BM * BK
        b_stage_bytes = self.bn // 2 * BK
        ring_tx = (
            b_stage_bytes
            if cutlass.const_expr(self.gather_resident)
            else a_stage_bytes + b_stage_bytes
        )
        # both CTAs' loads land on the leader's barrier
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(),
            num_stages=self.b_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=ring_tx * 2,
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
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=2 * len(self.epilogue_warps)
            ),
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        pipeline_init_arrive(cluster_shape_mn=(2, 1), is_relaxed=True)

        sA = smem.allocate_tensor(
            cutlass.Float8E4M3FN,
            a_smem_layout.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout.inner,
        )
        sB = smem.allocate_tensor(
            cutlass.Float8E4M3FN,
            b_smem_layout.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout.inner,
        )
        sC = smem.allocate_tensor(
            self.c_dtype,
            c_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=c_smem_layout_staged.inner,
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))

        # dense row-major views of the stages for the TMA boxes (the atoms apply the swizzle)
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
        # (bn/2, BK, RestN, RestK, RestL)
        gB = cute.local_tile(mB, (self.bn // 2, BK), (None, None, None))
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, cute.make_layout(1), sB_plain, cute.group_modes(gB, 0, 2)
        )
        gC = cute.local_tile(mC, (BM, self.c_tile_n), (None, None))
        gC_epi = cute.flat_divide(gC, (BM, self.epi_n))
        tCsC, tCgC = cpasync.tma_partition(
            tma_atom_c,
            0,
            cute.make_layout(1),
            cute.group_modes(sC, 0, 2),
            cute.group_modes(gC_epi, 0, 2),
        )

        pipeline_init_wait(cluster_shape_mn=(2, 1))
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()  # inputs of the previous kernels (plan, units, h) are visible from here

        nvb = mNvb[0]
        # The two 256-column output tiles of a D512 down projection
        # read the same activation block. Give consecutive tile IDs to
        # those two tiles so separate clusters can reuse A through L2.
        num_units = mNumUnits[0] * (2 if self.split_n else 1)

        if cutlass.const_expr(self.split_tma):
            # Only split the final partial cluster wave. Each assignment
            # owns an integral, disjoint range of 256-column tiles.
            rem = num_units % num_clusters
            tail = num_units - rem
            # A cluster handles 16 N tiles in a full wave. Use up to
            # eight clusters per remaining unit, with >=2 tiles per
            # cluster to amortize gathering its copy of the activation.
            shift = cutlass.select_(
                2 * rem <= num_clusters, cutlass.Int32(1), cutlass.Int32(0)
            )
            shift = cutlass.select_(4 * rem <= num_clusters, cutlass.Int32(2), shift)
            shift = cutlass.select_(8 * rem <= num_clusters, cutlass.Int32(3), shift)
            num_units = tail + (rem << shift)
            # The cluster ID is also the position within the last
            # wave. All producers, MMA and epilogue use this assignment.
            tail_block = tail + (cluster_id >> shift)
            tail_width = cutlass.Int32(self.n_tiles) >> shift
            tail_n = (cluster_id * tail_width) & (self.n_tiles - 1)

        # Preserve the original producer predicate on other shapes.
        load_a = (
            warp_idx >= self.a_warp
            if self.split_tma or self.split_n
            else warp_idx == self.tma_warp
        )
        if load_a:
            if cutlass.const_expr(self.gather_resident):
                gX = cute.local_tile(mA, (BM, BK), (0, None))
                idx = cute.make_rmem_tensor(cute.make_layout((BM,)), cutlass.Int32)
                u = cluster_id
                nblk = cutlass.Int32(0)
                while u < num_units:
                    unit = u
                    if cutlass.const_expr(self.split_tma):
                        unit = cutlass.select_(u >= tail, tail_block, u)
                    b0 = mUnits[unit]
                    expert = mBlkE[b0]
                    my_blk = b0
                    if b0 + 1 < nvb:
                        if mBlkE[b0 + 1] == expert:
                            my_blk = b0 + v
                    row0 = my_blk * BM
                    for j in cutlass.range_constexpr(BM):
                        idx[j] = cutlass.max(mSrc[row0 + j], cutlass.Int32(0))
                    gI = cute.make_tensor(
                        idx.iterator,
                        cute.make_layout((BM, BK, self.num_k_tiles), stride=(1, 0, 0)),
                    )
                    tAsA, tAgX, tAgI = cpasync.tma_partition(
                        tma_atom_a,
                        0,
                        cute.make_layout(1),
                        sA_plain,
                        [cute.group_modes(gX, 0, 2), cute.group_modes(gI, 0, 2)],
                    )
                    for n in cutlass.range(
                        1 if self.split_tma else self.n_tiles, unroll=1
                    ):
                        for ki in cutlass.range_constexpr(
                            self.num_k_tiles // self.gather_warps
                        ):
                            k = (
                                ki * self.gather_warps + warp_idx - self.a_warp
                                if self.split_tma
                                else ki
                            )
                            if n == 0:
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
                            if cutlass.const_expr(not self.split_tma):
                                handle = ab_producer.acquire_and_advance()
                                cute.copy(
                                    tma_atom_b,
                                    tBgB[(None, 2 * n + v, k, expert)],
                                    tBsB[(None, handle.index)],
                                    tma_bar_ptr=handle.barrier,
                                )
                    nblk += 1
                    u += num_clusters
                a_tail = pipeline.PipelineState(
                    self.a_stages,
                    nblk * self.a_stages,
                    cutlass.Int32(0),
                    (nblk & 1) ^ 1,
                )
                if cutlass.const_expr(self.split_tma):
                    # The tail drains the entire ring once all loads have issued.
                    done = pipeline.NamedBarrier(
                        barrier_id=8, num_threads=32 * self.gather_warps
                    )
                    done.arrive_and_wait()
                    if warp_idx == self.a_warp:
                        a_pipe.producer_tail(a_tail)
                else:
                    a_pipe.producer_tail(a_tail)
            else:
                gA = cute.local_tile(
                    mA, (BM, BK), (None, None)
                )  # (BM, BK, RestM, RestK)
                tAsA, tAgA = cpasync.tma_partition(
                    tma_atom_a,
                    0,
                    cute.make_layout(1),
                    sA_plain,
                    cute.group_modes(gA, 0, 2),
                )
                u = cluster_id
                while u < num_units:
                    b0 = mUnits[u // 2 if self.split_n else u]
                    expert = mBlkE[b0]
                    my_blk = b0
                    if b0 + 1 < nvb:
                        if mBlkE[b0 + 1] == expert:
                            my_blk = b0 + v
                    for jn in cutlass.range(self.n_tiles_per_unit, unroll=1):
                        n = (u % 2) if self.split_n else jn
                        for k in cutlass.range(self.num_k_tiles, unroll=1):
                            handle = ab_producer.acquire_and_advance()
                            cute.copy(
                                tma_atom_a,
                                tAgA[(None, my_blk, k)],
                                tAsA[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                            )
                            cute.copy(
                                tma_atom_b,
                                tBgB[(None, 2 * n + v, k, expert)],
                                tBsB[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                            )
                    u += num_clusters
            if cutlass.const_expr(not self.split_tma):
                ab_producer.tail()

        elif warp_idx == self.tma_warp:
            # A dedicated weight producer exists only when a_warp differs.
            if cutlass.const_expr(self.split_tma):
                u = cluster_id
                while u < num_units:
                    unit = cutlass.select_(u >= tail, tail_block, u)
                    width = cutlass.select_(
                        u >= tail, tail_width, cutlass.Int32(self.n_tiles)
                    )
                    first_n = cutlass.select_(u >= tail, tail_n, cutlass.Int32(0))
                    expert = mBlkE[mUnits[unit]]
                    for jn in cutlass.range(width, unroll=1):
                        n = jn + first_n
                        for k in cutlass.range_constexpr(self.num_k_tiles):
                            handle = ab_producer.acquire_and_advance()
                            cute.copy(
                                tma_atom_b,
                                tBgB[(None, 2 * n + v, k, expert)],
                                tBsB[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                            )
                    u += num_clusters
                ab_producer.tail()

        elif warp_idx == self.mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            num_k_blocks = cute.size(tCrA, mode=[2])
            if is_leader:
                u = cluster_id
                nblk = cutlass.Int32(0)
                while u < num_units:
                    width = self.n_tiles_per_unit
                    if cutlass.const_expr(self.split_tma):
                        width = cutlass.select_(
                            u >= tail, tail_width, cutlass.Int32(width)
                        )
                    for n in cutlass.range(width, unroll=1):
                        acc_empty = acc_producer.acquire_and_advance()
                        tCtAcc = tCtAcc_base[(None, None, None, acc_empty.index)]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        if cutlass.const_expr(self.gather_resident):
                            for k in cutlass.range_constexpr(self.num_k_tiles):
                                a_state = pipeline.PipelineState(
                                    self.a_stages,
                                    nblk * self.a_stages + k,
                                    cutlass.Int32(k),
                                    nblk & 1,
                                )
                                if n == 0:
                                    a_pipe.consumer_wait(a_state)
                                handle = ab_consumer.wait_and_advance()
                                for kb in cutlass.range_constexpr(num_k_blocks):
                                    cute.gemm(
                                        tiled_mma,
                                        tCtAcc,
                                        tCrA[(None, None, kb, k)],
                                        tCrB[(None, None, kb, handle.index)],
                                        tCtAcc,
                                    )
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                handle.release()
                                if n == width - 1:
                                    a_pipe.consumer_release(a_state)
                        else:
                            for _k in cutlass.range(self.num_k_tiles, unroll=1):
                                handle = ab_consumer.wait_and_advance()
                                for kb in cutlass.range_constexpr(num_k_blocks):
                                    kc = (None, None, kb, handle.index)
                                    cute.gemm(
                                        tiled_mma, tCtAcc, tCrA[kc], tCrB[kc], tCtAcc
                                    )
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                handle.release()
                        acc_empty.commit()
                    nblk += 1
                    u += num_clusters
            acc_producer.tail()

        elif warp_idx < self.mma_warp:
            wg = warp_idx // 4
            etidx = tidx % 128
            epilogue_sync_barrier = pipeline.NamedBarrier(
                barrier_id=1 + wg, num_threads=128
            )
            tmem.allocate(512)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            epi_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.epi_stages - 1,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, size=128
                ),
            )
            t2r_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(
                    tcgen05.Repetition(self.epi_acc_n), tcgen05.Pack.NONE
                ),
                cutlass.Float32,
            )
            tAcc0 = tCtAcc_base[((None, None), 0, 0, 0)]
            tAcc0_epi = cute.flat_divide(tAcc0, (BM, self.epi_acc_n))
            tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, tAcc0_epi[(None, None, 0, 0)])
            thr_t2r = tiled_t2r.get_slice(etidx)
            tTR_rAcc = cute.make_rmem_tensor(
                thr_t2r.partition_D(
                    cute.make_identity_tensor((BM, self.epi_acc_n))
                ).shape,
                cutlass.Float32,
            )
            out_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(self.epi_n), tcgen05.Pack.NONE),
                cutlass.Float32,
            )
            tAcc0_out = cute.flat_divide(tAcc0, (BM, self.epi_n))
            tiled_t2r_out = tcgen05.make_tmem_copy(
                out_atom, tAcc0_out[(None, None, 0, 0)]
            )
            thr_t2r_out = tiled_t2r_out.get_slice(etidx)
            tTR_rOut = cute.make_rmem_tensor(
                thr_t2r_out.partition_D(
                    cute.make_identity_tensor((BM, self.epi_n))
                ).shape,
                cutlass.Float32,
            )
            r2s_atom = sm100_utils.get_smem_store_op(
                utils.LayoutEnum.ROW_MAJOR, self.c_dtype, cutlass.Float32, tiled_t2r_out
            )
            tiled_r2s = cute.make_tiled_copy_D(r2s_atom, tiled_t2r_out)
            thr_r2s = tiled_r2s.get_slice(etidx)
            tRS_sC = thr_r2s.partition_D(sC)
            tRS_rOut = tiled_r2s.retile(tTR_rOut)
            tRS_rC = cute.make_rmem_tensor(tRS_rOut.shape, self.c_dtype)

            half_alpha = alpha * cutlass.Float32(0.5)
            n_local = self.num_subtiles // self.epi_wgs
            u = cluster_id
            while u < num_units:
                unit = u // 2 if self.split_n else u
                width = self.n_tiles_per_unit
                first_n = 0
                if cutlass.const_expr(self.split_tma):
                    unit = cutlass.select_(u >= tail, tail_block, u)
                    width = cutlass.select_(u >= tail, tail_width, cutlass.Int32(width))
                    first_n = cutlass.select_(u >= tail, tail_n, cutlass.Int32(first_n))
                b0 = mUnits[unit]
                expert = mBlkE[b0]
                my_blk = b0
                store = v == 0
                if b0 + 1 < nvb:
                    if mBlkE[b0 + 1] == expert:
                        my_blk = b0 + v
                        store = True
                # The shared source and expert indices recover the same
                # power of two in both projections without a separate buffer.
                src_row = cutlass.max(mSrc[my_blk * BM + etidx], cutlass.Int32(0))
                projected_scale = mUpScale[expert] * mXScale[src_row]
                # e = floor(log2(projected_scale)) + 127 for positive scales.
                # For e <= 99, B = 512*448^2*projected_scale < 49/64.
                # A gain of 2^(107-e) gives B*gain < 196, so even the
                # worst-case SwiGLU magnitude times gain is less than 347.
                e = _f32_bits(projected_scale) >> 23
                extra = cutlass.select_(
                    e < 100,
                    cutlass.min(cutlass.Int32(32), cutlass.Int32(104) - e),
                    cutlass.Int32(0),
                )
                if cutlass.const_expr(self.swiglu):
                    scale = projected_scale
                    row_gain = _bits_f32((cutlass.Int32(130) + extra) << 23)
                else:
                    inv_gain = _bits_f32((cutlass.Int32(124) - extra) << 23)
                    scale = mDownScale[expert] * inv_gain
                for jn in cutlass.range(width, unroll=1):
                    n = (u % 2) if self.split_n else jn + first_n
                    acc_full = acc_consumer.wait_and_advance()
                    tAcc = tCtAcc_base[((None, None), 0, 0, acc_full.index)]
                    tAcc_epi = cute.flat_divide(tAcc, (BM, self.epi_acc_n))
                    tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                    for i in cutlass.range_constexpr(n_local):
                        s = i * self.epi_wgs + wg
                        cute.copy(
                            tiled_t2r, tTR_tAcc[(None, None, None, 0, s)], tTR_rAcc
                        )
                        cute.arch.fence_view_async_tmem_load()  # tcgen05.wait::ld before the registers are read
                        if cutlass.const_expr(self.swiglu):
                            for j in cutlass.range_constexpr(self.epi_n // 2):
                                h0, h1 = (
                                    _swiglu2(  # columns 4j..4j+3: gate 2j, 2j+1, up 2j, 2j+1 (w13_group2_view)
                                        tTR_rAcc[4 * j] * scale,
                                        tTR_rAcc[4 * j + 2] * scale,
                                        tTR_rAcc[4 * j + 1] * scale,
                                        tTR_rAcc[4 * j + 3] * scale,
                                        half_alpha,
                                        limit,
                                    )
                                )
                                tTR_rOut[2 * j] = h0 * row_gain
                                tTR_rOut[2 * j + 1] = h1 * row_gain
                        else:
                            tTR_rOut.store(tTR_rAcc.load() * scale)
                        if cutlass.const_expr(i == n_local - 1):
                            # every tcgen05.ld of this stage has completed (waited above): hand it back to the MMA warp
                            with cute.arch.elect_one():
                                acc_full.release()
                        buf = wg * self.epi_stages + i % self.epi_stages
                        tRS_rC.store(tRS_rOut.load().to(self.c_dtype))
                        cute.copy(tiled_r2s, tRS_rC, tRS_sC[(None, None, None, buf)])
                        cute.arch.fence_view_async_shared()
                        if warp_idx % 4 == 0:
                            epi_pipeline.producer_acquire()
                        epilogue_sync_barrier.arrive_and_wait()
                        if warp_idx % 4 == 0:
                            if store:
                                cute.copy(
                                    tma_atom_c,
                                    tCsC[(None, buf)],
                                    tCgC[(None, 0, s, my_blk, n)],
                                )
                            epi_pipeline.producer_commit()
                u += num_clusters
            epi_pipeline.producer_tail()
            epilogue_all_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
