# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM100a (B200) CuTe DSL grouped GEMMs of the multi-head latent MoE routed experts.

Both GEMMs run over the expert-sorted, 128-row-block-padded rows that ``plan`` produces: every 128-row block belongs to one
(head, expert) group (``blk_e``), and blocks ``0 .. nvb-1`` are the used ones. One persistent, warp-specialized kernel class
serves both:

- ``up``   (K1): ``x_rows[src] x W13[e]^T`` with ``W13`` stored ``[G, 2I, D]`` (K-major) and gate/up interleaved on N
  (row ``2j`` = gate ``j``, ``2j+1`` = up ``j``). The epilogue loads 64 fp32 accumulator columns per thread from TMEM
  (``tcgen05.ld.32x32b``: one thread = one row), so every (gate, up) pair is thread-local, applies the clamped SwiGLU
  (``g = min(g, limit)``, ``u = clamp(u, -limit, limit)``, ``h = g * (0.5 tanh.approx(alpha/2 g) + 0.5) * (u + 1)``),
  rounds to bf16 and TMA-stores ``h [m_max, I]``.
- ``down`` (K2): ``h [m_max, I] x W2[e]^T`` with ``W2`` stored ``[G, D, I]``, fp32 accumulation, ``y [m_max, D]`` bf16 (one rounding).

Warp roles (192 threads, one CTA per SM): warps 0-3 epilogue, warp 4 MMA (``tcgen05.mma`` cta_group::1, 128xBNx16, fp32
accumulators in TMEM, two accumulator stages so a tile's epilogue overlaps the next tile's MMAs), warp 5 TMA producer.

Two operand-A modes:

- streaming (``gather_resident=False``): A and B tiles share one TMA ring; tiles ``(m_block, n_block)`` (n fastest) go
  round-robin over the CTAs. A must be the expert-sorted operand ``[m_max, K]``.
- gather + resident (``gather_resident=True``, up GEMM with small K): a CTA owns whole 128-row blocks (round-robin). The
  block's rows are gathered once straight from ``x_rows`` by TMA ``tile::gather4`` (row ``src[r]``, padding rows read row 0)
  into a K/64-stage resident A buffer that all N tiles of the block reuse, while the weight tiles stream through their own
  ring. No permuted copy of x is written, and A is read from L2 once per block instead of once per tile.

Every output element is produced by exactly one CTA with a fixed K order, so results are bitwise deterministic.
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

BM = 128  # rows per block: must equal the ``bm`` of ``plan``
BK = 64  # K per pipeline stage (128 B of bf16: one 128B-swizzle atom)
SMEM_CAPACITY = 232448  # sm_100 max dynamic shared memory per block (227 KB)
_RESERVED = 2048  # barriers, TMEM handle, alignment slack


def w13_group2_view(mW13: cute.Tensor) -> cute.Tensor:
    """Present each [gate0, up0, gate1, up1] group to the TMA load as [gate0, gate1, up0, up1].

    Swap the two low row bits in the source strides. This pairs gates and ups in TMEM
    for the packed SwiGLU instructions while keeping the original [2I, D, G] bank.
    """
    row_stride = mW13.stride[0]
    return cute.make_tensor(
        mW13.iterator,
        cute.make_layout(
            ((2, 2, mW13.shape[0] // 4), mW13.shape[1], mW13.shape[2]),
            stride=(
                (2 * row_stride, row_stride, 4 * row_stride),
                mW13.stride[1],
                mW13.stride[2],
            ),
        ),
    )


@dsl_user_op
def _swiglu2(g0, u0, g1, u1, half_alpha, limit, *, loc=None, ip=None):
    """Clamped SwiGLU of two (gate, up) pairs with packed f32x2 math (sm_100): ``g = min(g, L)``, ``u = clamp(u, -L, L)``,
    ``h = (g * fma(tanh.approx(alpha/2 * g), 0.5, 0.5)) * (u + 1)``; the same operations and roundings as the scalar form."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [
            cutlass.Float32(v).ir_value(loc=loc, ip=ip)
            for v in (g0, u0, g1, u1, half_alpha, limit)
        ],
        "{\n"
        ".reg .f32 g0, g1, u0, u1, nl, z0, z1, t0, t1;\n"
        ".reg .b64 G, U, Z, TT, S, GS, U1, HH, HA, HALF, ONE;\n"
        "min.f32 g0, $2, $7;\n"
        "min.f32 g1, $4, $7;\n"
        "neg.f32 nl, $7;\n"
        "min.f32 u0, $3, $7;\n"
        "max.f32 u0, u0, nl;\n"
        "min.f32 u1, $5, $7;\n"
        "max.f32 u1, u1, nl;\n"
        "mov.b64 G, {g0, g1};\n"
        "mov.b64 U, {u0, u1};\n"
        "mov.b64 HA, {$6, $6};\n"
        "mov.b64 HALF, {0f3F000000, 0f3F000000};\n"
        "mov.b64 ONE, {0f3F800000, 0f3F800000};\n"
        "mul.rn.f32x2 Z, HA, G;\n"
        "mov.b64 {z0, z1}, Z;\n"
        "tanh.approx.f32 t0, z0;\n"
        "tanh.approx.f32 t1, z1;\n"
        "mov.b64 TT, {t0, t1};\n"
        "fma.rn.f32x2 S, TT, HALF, HALF;\n"
        "mul.rn.f32x2 GS, G, S;\n"
        "add.rn.f32x2 U1, U, ONE;\n"
        "mul.rn.f32x2 HH, GS, U1;\n"
        "mov.b64 {$0, $1}, HH;\n"
        "}",
        "=f,=f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


def _c_bytes(elem_bytes: int, epi_stages: int = 2, epi_n: int = 32) -> int:
    return epi_stages * BM * epi_n * elem_bytes


def resident_b_stages(k_dim: int, bn: int = 256, c_stages: int = 4) -> int:
    """Weight-ring depth left next to a resident K-wide A block and ``c_stages`` up-epilogue output buffers."""
    return (
        SMEM_CAPACITY - _c_bytes(2, epi_stages=c_stages) - _RESERVED - BM * k_dim * 2
    ) // (bn * BK * 2)


class GroupedGemmSm100:
    """Persistent 1-CTA tcgen05 grouped GEMM over 128-row expert blocks.

    :param k_dim: K of the GEMM (D for up, I for down); a multiple of 64.
    :param n_dim: N of the GEMM (2I for up, D for down); a multiple of ``bn``.
    :param swiglu: True for the up GEMM (bf16 h of width n_dim/2), False for the down GEMM (bf16 y of width n_dim).
    :param bn: N tile (MMA N); 256 or 128.
    :param gather_resident: gather A rows from ``x_rows`` via ``src`` (TMA gather4) into a resident per-block buffer.
    """

    def __init__(
        self,
        k_dim: int,
        n_dim: int,
        swiglu: bool,
        bn: int = 256,
        gather_resident: bool = False,
        epi_wgs: int = 0,
        epi_stages: int = 0,
        pdl: bool = True,
    ):
        if k_dim % BK or n_dim % bn or bn not in (128, 256):
            raise ValueError(f"unsupported GEMM tile: K={k_dim} N={n_dim} BN={bn}")
        self.pdl = pdl  # programmatic dependent launch: prologue overlaps the previous kernel's tail
        self.k_dim = k_dim
        self.n_dim = n_dim
        self.swiglu = swiglu
        self.bn = bn
        self.gather_resident = gather_resident
        self.mma_tiler = (BM, bn, BK)
        self.num_k_tiles = k_dim // BK
        self.n_tiles = n_dim // bn
        self.c_dtype = (
            cutlass.BFloat16
        )  # h, or y rounded once from the fp32 accumulators
        # epilogue subtile: 32 output columns (64 accumulator columns for swiglu)
        self.epi_n = 32
        self.epi_acc_n = 2 * self.epi_n if swiglu else self.epi_n
        self.c_tile_n = bn // 2 if swiglu else bn
        self.num_subtiles = bn // self.epi_acc_n
        self.acc_stages = 2
        # epilogue warpgroups take alternate subtiles of every tile; each has epi_stages output buffers in shared memory
        self.epi_wgs = epi_wgs or (2 if swiglu else 1)
        self.epi_stages = epi_stages or 2
        if (self.num_subtiles // self.epi_wgs) % self.epi_stages or self.epi_stages < 2:
            raise ValueError(f"unsupported epilogue staging: {self.epi_stages} stages")
        self.epilogue_warps = tuple(range(4 * self.epi_wgs))
        self.mma_warp = 4 * self.epi_wgs
        self.tma_warp = self.mma_warp + 1
        self.threads = 32 * (self.tma_warp + 1)
        c_bytes = _c_bytes(
            self.c_dtype.width // 8, self.epi_stages * self.epi_wgs, self.epi_n
        )
        if gather_resident:
            self.a_stages = self.num_k_tiles
            self.b_stages = min(
                8, resident_b_stages(k_dim, bn, self.epi_stages * self.epi_wgs)
            )
            if self.b_stages < 3:
                raise ValueError(
                    "resident A block leaves too little shared memory for the weight ring"
                )
        else:
            self.ab_stages = min(
                8, (SMEM_CAPACITY - c_bytes - _RESERVED) // ((BM + bn) * BK * 2)
            )
            self.a_stages = self.b_stages = self.ab_stages
            if self.ab_stages < 2:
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
        alpha: cutlass.Float32,
        limit: cutlass.Float32,
        num_ctas: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        op = tcgen05.MmaF16BF16Op(
            cutlass.BFloat16,
            cutlass.Float32,
            (BM, self.bn, 16),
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

        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        if cutlass.const_expr(self.gather_resident):
            # gather4 over the unpermuted rows: the coordinate tensor follows src ([m_max] rows, K broadcast); the box is one
            # 128B-swizzle atom of K wide, written into the resident stage as the dense box would (the atom applies the swizzle)
            gI = cute.make_tensor(
                mSrc.iterator,
                cute.make_layout((mSrc.shape[0], mA.shape[1]), stride=(1, 0)),
            )
            slab = cute.make_composed_layout(
                a_smem_layout.inner, 0, cute.make_layout((BM, BK), stride=(BK, 1))
            )
            a_tma_atom, a_tma_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensor2DGather4G2SOp(tcgen05.CtaGroup.ONE),
                mA,
                slab,
                (BM, BK),
                gmem_coord_tensor=gI,
            )
        else:
            a_tma_atom, a_tma_tensor = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op,
                mA,
                cute.slice_(a_smem_layout, (None, None, None, 0)),
                self.mma_tiler,
                tiled_mma,
                cta_layout_vmnk.shape,
            )
        b_tma_atom, b_tma_tensor = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op,
            w13_group2_view(mB) if self.swiglu else mB,
            cute.slice_(b_smem_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cta_layout_vmnk.shape,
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
            alpha,
            limit,
            a_smem_layout,
            b_smem_layout,
            c_smem_layout_staged,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(1, 1, 1),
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
        alpha: cutlass.Float32,
        limit: cutlass.Float32,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
        c_smem_layout_staged: cute.ComposedLayout,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_c)

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.b_stages * 2]
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.a_stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, self.acc_stages * 2]
            tmem_holding_buffer: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        # named barriers: 1..epi_wgs one per epilogue warpgroup, then TMEM allocation, then all epilogue warps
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
        )

        cta_layout_vmnk = cute.make_layout((1, 1, 1, 1))
        a_stage_bytes = cute.size_in_bytes(
            cutlass.BFloat16, cute.select(a_smem_layout, mode=[0, 1, 2])
        )
        b_stage_bytes = cute.size_in_bytes(
            cutlass.BFloat16, cute.select(b_smem_layout, mode=[0, 1, 2])
        )
        # the B ring (streaming mode: A and B together)
        ring_tx = (
            b_stage_bytes
            if cutlass.const_expr(self.gather_resident)
            else a_stage_bytes + b_stage_bytes
        )
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(),
            num_stages=self.b_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=ring_tx,
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        # the resident A block (gather mode): one stage per K atom, held for all N tiles of the block
        a_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=self.a_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
            tx_count=a_stage_bytes,
            cta_layout_vmnk=cta_layout_vmnk,
        )
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=len(self.epilogue_warps)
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
        sC = smem.allocate_tensor(
            self.c_dtype,
            c_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=c_smem_layout_staged.inner,
        )

        # (bN, bK, RestN, RestK, RestL)
        gB = cute.local_tile(
            mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        thr_mma = tiled_mma.get_slice(0)
        tCgB = thr_mma.partition_B(gB)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        # output: (BM, c_tile_n, RestM, RestN) -> (BM, epi_n, 1, num_subtiles, RestM, RestN)
        gC = cute.local_tile(mC, (BM, self.c_tile_n), (None, None))
        gC_epi = cute.flat_divide(gC, (BM, self.epi_n))
        tCsC, tCgC = cpasync.tma_partition(
            tma_atom_c,
            0,
            cute.make_layout(1),
            cute.group_modes(sC, 0, 2),
            cute.group_modes(gC_epi, 0, 2),
        )

        pipeline_init_wait(cluster_shape_mn=(1, 1))
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()  # inputs of the previous kernels (plan, units, h) are visible from here

        num_blocks = mNvb[0]
        num_tiles = num_blocks * self.n_tiles

        if warp_idx == self.tma_warp:
            if cutlass.const_expr(self.gather_resident):
                # (BM, BK, KT): the K atoms of the 128 gathered rows; the rows come from the per-block index tensor
                gX = cute.local_tile(mA, (BM, BK), (0, None))
                sA_plain = cute.make_tensor(
                    sA.iterator,
                    cute.make_layout((BM, BK, self.a_stages), stride=(BK, 1, BM * BK)),
                )
                sA_plain = cute.group_modes(sA_plain, 0, 2)
                idx = cute.make_rmem_tensor(cute.make_layout((BM,)), cutlass.Int32)
                blk = bidx
                nblk = cutlass.Int32(0)
                while blk < num_blocks:
                    expert = mBlkE[blk]
                    row0 = blk * BM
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
                    for n in cutlass.range(self.n_tiles, unroll=1):
                        for k in cutlass.range_constexpr(self.num_k_tiles):
                            if n == 0:
                                # stage k is free once the previous block's last N tile has consumed it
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
                            handle = ab_producer.acquire_and_advance()
                            cute.copy(
                                tma_atom_b,
                                tBgB[(None, n, k, expert)],
                                tBsB[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                            )
                    nblk += 1
                    blk += gdim
                a_tail = pipeline.PipelineState(
                    self.a_stages,
                    nblk * self.a_stages,
                    cutlass.Int32(0),
                    (nblk & 1) ^ 1,
                )
                a_pipe.producer_tail(a_tail)
            else:
                # (bM, bK, RestM, RestK)
                gA = cute.local_tile(
                    mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None)
                )
                tCgA = thr_mma.partition_A(gA)
                tAsA, tAgA = cpasync.tma_partition(
                    tma_atom_a,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(tCgA, 0, 3),
                )
                tile = bidx
                while tile < num_tiles:
                    m_blk = tile // self.n_tiles
                    n_blk = tile - m_blk * self.n_tiles
                    expert = mBlkE[m_blk]
                    for k in cutlass.range(self.num_k_tiles, unroll=1):
                        handle = ab_producer.acquire_and_advance()
                        cute.copy(
                            tma_atom_a,
                            tAgA[(None, m_blk, k)],
                            tAsA[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                        )
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, n_blk, k, expert)],
                            tBsB[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                        )
                    tile += gdim
            ab_producer.tail()

        elif warp_idx == self.mma_warp:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            num_k_blocks = cute.size(tCrA, mode=[2])
            if cutlass.const_expr(self.gather_resident):
                blk = bidx
                nblk = cutlass.Int32(0)
                while blk < num_blocks:
                    for n in cutlass.range(self.n_tiles, unroll=1):
                        acc_empty = acc_producer.acquire_and_advance()
                        tCtAcc = tCtAcc_base[(None, None, None, acc_empty.index)]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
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
                            if n == self.n_tiles - 1:
                                a_pipe.consumer_release(a_state)
                        acc_empty.commit()
                    nblk += 1
                    blk += gdim
            else:
                tile = bidx
                while tile < num_tiles:
                    acc_empty = acc_producer.acquire_and_advance()
                    tCtAcc = tCtAcc_base[(None, None, None, acc_empty.index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _k in cutlass.range(self.num_k_tiles, unroll=1):
                        handle = ab_consumer.wait_and_advance()
                        for kb in cutlass.range_constexpr(num_k_blocks):
                            kc = (None, None, kb, handle.index)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[kc], tCrB[kc], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        handle.release()
                    acc_empty.commit()
                    tile += gdim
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
            # one barrier per subtile: before it, the issuing warp waits until at most epi_stages - 2 stores still read
            # shared memory, so the buffer the next subtile writes is free once the barrier passes
            epi_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.epi_stages - 1,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, size=128
                ),
            )
            # TMEM -> RMEM: one thread = one accumulator row, epi_acc_n consecutive fp32 columns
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
            # RMEM -> SMEM: the same thread/row ownership on an (BM, epi_n) output subtile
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
            # same tile sequence as the producer: gather mode walks whole blocks, streaming mode single tiles
            step = (
                gdim * self.n_tiles
                if cutlass.const_expr(self.gather_resident)
                else gdim
            )
            first = (
                bidx * self.n_tiles
                if cutlass.const_expr(self.gather_resident)
                else bidx
            )
            tile = first
            while tile < num_tiles:
                m_blk = tile // self.n_tiles
                n_blk = tile - m_blk * self.n_tiles
                acc_full = acc_consumer.wait_and_advance()
                tAcc = tCtAcc_base[((None, None), 0, 0, acc_full.index)]
                tAcc_epi = cute.flat_divide(tAcc, (BM, self.epi_acc_n))
                tTR_tAcc = thr_t2r.partition_S(
                    tAcc_epi
                )  # (T2R, T2R_M, T2R_N, 1, num_subtiles)
                n_local = self.num_subtiles // self.epi_wgs
                for i in cutlass.range_constexpr(n_local):
                    s = i * self.epi_wgs + wg
                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, s)], tTR_rAcc)
                    cute.arch.fence_view_async_tmem_load()  # tcgen05.wait::ld before the registers are read
                    if cutlass.const_expr(self.swiglu):
                        for j in cutlass.range_constexpr(self.epi_n // 2):
                            h0, h1 = (
                                _swiglu2(  # columns 4j..4j+3: gate 2j, 2j+1, up 2j, 2j+1 (w13_group2_view)
                                    tTR_rAcc[4 * j],
                                    tTR_rAcc[4 * j + 2],
                                    tTR_rAcc[4 * j + 1],
                                    tTR_rAcc[4 * j + 3],
                                    half_alpha,
                                    limit,
                                )
                            )
                            tTR_rOut[2 * j] = h0
                            tTR_rOut[2 * j + 1] = h1
                    else:
                        tTR_rOut.store(tTR_rAcc.load())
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
                        cute.copy(
                            tma_atom_c,
                            tCsC[(None, buf)],
                            tCgC[(None, 0, s, m_blk, n_blk)],
                        )
                        epi_pipeline.producer_commit()
                tile += 1
                if cutlass.const_expr(self.gather_resident):
                    if tile - m_blk * self.n_tiles == self.n_tiles:
                        tile += step - self.n_tiles
                else:
                    tile += gdim - 1
            epi_pipeline.producer_tail()
            epilogue_all_barrier.arrive_and_wait()  # every warpgroup is done with TMEM before it is freed
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
