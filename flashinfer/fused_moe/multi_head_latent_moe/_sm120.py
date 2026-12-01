# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM120 (RTX PRO 6000 / RTX 50xx) fused expert MLP of the multi-head latent MoE, CuTe DSL.

Expert MLPs of the multi-head latent MoE on SM120 at head dim 256: one persistent kernel computes, for every block of an expert's sorted rows,
``y = swiglu7(x @ [W_gate | W_up]) @ W_down`` with the intermediate ``h`` kept on chip (flash-MLP over the intermediate
dimension), on mma.sync m16n8k16 (bf16 operands, fp32 accumulators). Weights stream in chunks of 16 intermediate units (W1 chunk
[256 x (gate 16 | up 16)] and W2 chunk [16 x 256], 24 KB, contiguous in the prepared layout), one TMA bulk copy per chunk into a
shared-memory ring (full/empty mbarriers) that runs ahead across block boundaries. x rows are loaded once per block from global
memory straight into mma A fragments (rows via ``src``; the K order is permuted so that every thread's fragment is one 128-byte
run per row, W1 rows carry the same permutation) and stay in registers. Weights are stored as 8x8 bf16 matrices (128 contiguous
bytes each), so every ldmatrix phase reads one 128-byte line (no bank conflicts without padding or swizzle).

Two kernels (``block_m``; plan with the same ``bm``):

- 128 rows (default, ``_FusedMlpSm120Bm128``): 8 warps, each owns 16 rows x all 256 output columns. Per chunk and warp: FC1
  [16 x 256] x [256 x 32], clamped SwiGLU on the fp32 accumulators (gate and up of a unit sit in the same thread), and the C
  fragments of the 16 x 16 h tile are the A fragment of FC2 [16 x 16] x [16 x 256]: h never leaves registers. No producer warp
  (thread 0 refills the 4-stage ring after its FC1), so every thread gets 255 registers (acc2 128 + x 64). Warps whose 16 rows
  are all padding skip their MMAs; y uses streaming stores.
- 64 rows (fallback, ``_FusedMlpSm120``): 8 consumer warps (4 row groups x 2 column halves) + 1 producer warp, 3-stage ring;
  bf16 h exchanged between the two warps of a row group through a double-buffered shared tile and a named barrier.

Both compute every row with the same K order and chunk order, so their outputs are bitwise identical. Output: slot rows
``y[m_max, 256]`` in fp32 or bf16 (the fp32 accumulators rounded once; unweighted, the combine applies the routing weights in a
fixed slot order); padding rows hold unspecified values. Deterministic: fixed accumulation order everywhere.
"""

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import warp
from cutlass.cutlass_dsl import T, dsl_user_op

from ._layout import chunk_gate_up

HEAD_DIM = 256  # D
CHUNK = 16  # intermediate units per chunk
NUM_CONSUMER_WARPS = 8
BLOCK_M_128 = 128  # default kernel: rows per work unit
STAGES_128 = 4  # 4 x 24 KB weight ring (h stays in registers, no h tile)
BLOCK_M_64 = 64  # fallback kernel (8 consumer warps + 1 producer warp, h exchanged through shared memory)
STAGES = 3
THREADS = 32 * (NUM_CONSUMER_WARPS + 1)  # BM=64 kernel: + 1 producer warp
BLOCK_M = (
    BLOCK_M_128  # rows per expert block of the default kernel; plan(..., bm=BLOCK_M)
)
_W1_ELEMS = HEAD_DIM * 2 * CHUNK  # 8192
_W2_ELEMS = CHUNK * HEAD_DIM  # 4096
_STAGE_ELEMS = _W1_ELEMS + _W2_ELEMS  # 12288 bf16 = 24 KB per chunk
_HS = (
    CHUNK + 8
)  # padded h row stride (elements): ldmatrix phases hit 8 distinct 16-byte bank groups


@dsl_user_op
def _tanh_approx(a, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _smem_u32(ptr, *, loc=None, ip=None):
    return cutlass.Int32(llvm.ptrtoint(T.i32(), ptr.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _gmem_i64(ptr, *, loc=None, ip=None):
    return cutlass.Int64(llvm.ptrtoint(T.i64(), ptr.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _bulk_g2s(dst, src, nbytes, mbar, *, loc=None, ip=None):
    """cp.async.bulk global -> shared (CTA scope), completing ``nbytes`` of transaction count on the mbarrier ``mbar``."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(dst).ir_value(loc=loc, ip=ip),
            cutlass.Int64(src).ir_value(loc=loc, ip=ip),
            cutlass.Int32(nbytes).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mbar).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _st_cs_f32x2(addr, a, b, *, loc=None, ip=None):
    """Streaming (evict-first) store of two fp32 to global address ``addr``: y is never re-read, keep L2 for the weights."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _st_cs_bf16x2(addr, a, b, *, loc=None, ip=None):
    """Streaming store of (a, b) rounded to bf16 (round to nearest even, as ``.to(bf16)``), ``a`` at the lower address."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 r; cvt.rn.bf16x2.f32 r, $2, $1; st.global.cs.b32 [$0], r; }",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


def _k_perm(dim: int = HEAD_DIM) -> list:
    """MMA k index -> memory column of x (and W1 row). Thread t of a quad loads x columns [64 t, 64 t + 64) of its two rows as
    one run; column 64 t + 4 ks + j feeds k-step ks at fragment position j (k = 16 ks + 2 t + (j & 1) + 8 (j >> 1))."""
    perm = [0] * dim
    for m in range(dim):
        t, r = divmod(m, dim // 4)
        ks, j = divmod(r, 4)
        perm[16 * ks + 2 * t + (j & 1) + 8 * (j >> 1)] = m
    return perm


class _FusedMlpSm120:
    def __init__(self, inter: int, out_dtype=cutlass.Float32):
        if inter % CHUNK:
            raise ValueError(f"intermediate size {inter} must be a multiple of {CHUNK}")
        self.inter = inter
        self.chunks = inter // CHUNK
        self.out_dtype = (
            out_dtype  # slot rows: fp32, or bf16 (the fp32 accumulators rounded once)
        )

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,  # (rows, 256) bf16, token-major x rows
        mSrc: cute.Tensor,  # (m_max,) int32: sorted row -> x row, -1 = padding
        mBlk: cute.Tensor,  # (m_max / 64,) int32: expert of every block
        mNvb: cute.Tensor,  # (1,) int32: number of used blocks
        mW: cute.Tensor,  # (G * C * 12288,) bf16: prepare_sm120_weights
        mY: cute.Tensor,  # (m_max, 256) fp32 or bf16
        half_alpha: cutlass.Float32,
        limit: cutlass.Float32,
        num_ctas: cutlass.Int32,
        stream,
    ):
        @cute.struct
        class SharedStorage:
            w: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, STAGES * _STAGE_ELEMS], 128
            ]
            h: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, 2 * BLOCK_M_64 * _HS], 128
            ]
            bars: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2 * STAGES], 8]

        self.shared_storage = SharedStorage
        self.kernel(mX, mSrc, mBlk, mNvb, mW, mY, half_alpha, limit).launch(
            grid=(num_ctas, 1, 1),
            block=(THREADS, 1, 1),
            smem=SharedStorage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mSrc: cute.Tensor,
        mBlk: cute.Tensor,
        mNvb: cute.Tensor,
        mW: cute.Tensor,
        mY: cute.Tensor,
        half_alpha: cutlass.Float32,
        limit: cutlass.Float32,
    ):
        D, C = HEAD_DIM, self.chunks
        bf16, f32 = cutlass.BFloat16, cutlass.Float32
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        storage = cutlass.utils.SmemAllocator().allocate(self.shared_storage)
        full = storage.bars.data_ptr()
        empty = full + STAGES
        if tidx == 0:
            for s in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(full + s, 1)
                cute.arch.mbarrier_init(empty + s, 32 * NUM_CONSUMER_WARPS)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        nvb = mNvb[0]
        if warp_idx == NUM_CONSUMER_WARPS:
            # ---------------- producer: one bulk copy of 24 KB per chunk ----------------
            if lane == 0:
                w_base = _gmem_i64(mW.iterator)
                stage_base = _smem_u32(storage.w.data_ptr())
                full_base = _smem_u32(full)
                ntile = cutlass.Int32(0)
                for tile in cutlass.range(bidx, nvb, gdim, unroll=1):
                    src0 = w_base + cutlass.Int64(mBlk[tile]) * (C * _STAGE_ELEMS * 2)
                    for c in cutlass.range(C, unroll=1):
                        it = ntile * C + c
                        stage = it % STAGES
                        cute.arch.mbarrier_wait(empty + stage, ((it // STAGES) % 2) ^ 1)
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            full + stage, _STAGE_ELEMS * 2
                        )
                        _bulk_g2s(
                            stage_base + stage * (_STAGE_ELEMS * 2),
                            src0 + cutlass.Int64(c) * (_STAGE_ELEMS * 2),
                            _STAGE_ELEMS * 2,
                            full_base + stage * 8,
                        )
                    ntile += 1
        else:
            # ---------------- consumers ----------------
            # warp w: rows 16 * (w // 2) .. +15, column half w % 2. The two warps that exchange h are on different SM
            # sub-partitions, so each sub-partition always has a warp of another pair to issue MMAs while one waits.
            rg = warp_idx // 2
            sW1 = cute.make_tensor(
                storage.w.data_ptr(),
                cute.make_layout(
                    ((8, 4), (8, 32), STAGES), stride=((1, 64), (8, 256), _STAGE_ELEMS)
                ),
            )
            sW2 = cute.make_tensor(
                storage.w.data_ptr() + _W1_ELEMS,
                cute.make_layout(
                    ((8, 32), (8, 2), STAGES), stride=((1, 128), (8, 64), _STAGE_ELEMS)
                ),
            )
            sH = cute.make_tensor(
                storage.h.data_ptr(),
                cute.make_layout(
                    (BLOCK_M_64, CHUNK, 2), stride=(_HS, 1, BLOCK_M_64 * _HS)
                ),
            )
            # FC1 accumulator columns are the 32 chunk columns [gate 16 | up 16]; both halves map onto the 16 h columns
            sH_c = cute.make_tensor(
                storage.h.data_ptr(),
                cute.make_layout(
                    (BLOCK_M_64, (CHUNK, 2), 2), stride=(_HS, (1, 0), BLOCK_M_64 * _HS)
                ),
            )
            # N tile 32 per step = 2 warps x 2 n8 atoms: in FC1 the warp of half j holds gate units 8j..8j+7 (atom 0) and
            # the matching up units (atom 1) of the chunk, in FC2 128 of the 256 columns.
            tiled_mma = cute.make_tiled_mma(
                warp.MmaF16BF16Op(bf16, f32, (16, 8, 16)),
                cute.make_layout((4, 2, 1), stride=(2, 1, 0)),
                permutation_mnk=(BLOCK_M_64, 32, 16),
            )
            thr_mma = tiled_mma.get_slice(tidx)
            copy_a = cute.make_tiled_copy_A(
                cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), bf16), tiled_mma
            )
            copy_b = cute.make_tiled_copy_B(
                cute.make_copy_atom(warp.LdMatrix8x8x16bOp(True, 4), bf16), tiled_mma
            )
            thr_copy_a = copy_a.get_slice(tidx)
            thr_copy_b = copy_b.get_slice(tidx)

            # FC1 operands: A fragments of this warp's 16 rows over the whole K (registers), B via ldmatrix.trans
            tCrX = tiled_mma.make_fragment_A(
                thr_mma.partition_shape_A((BLOCK_M_64, D))
            )  # ((2,2,2), 1, 16)
            xa = cute.make_rmem_tensor(
                cute.make_layout((D // 4, 2), stride=(1, D // 4)), bf16
            )
            tCsW1 = thr_mma.partition_B(sW1)  # (MMA, 2, 16, stage)
            tCrW1 = tiled_mma.make_fragment_B(tCsW1[None, None, None, 0])
            tW1s = thr_copy_b.partition_S(sW1)
            tW1r = thr_copy_b.retile(tCrW1)
            acc1 = cute.make_rmem_tensor(
                thr_mma.partition_shape_C((BLOCK_M_64, 2 * CHUNK)), f32
            )  # ((2,2), 1, 2)
            tCsHc = thr_mma.partition_C(
                sH_c
            )  # ((2,2), 1, 2, buf): [.., 0, 0, buf] = this thread's h positions
            hval = cute.make_rmem_tensor(acc1[None, 0, 0].layout, f32)
            hbf = cute.make_rmem_tensor(acc1[None, 0, 0].layout, bf16)
            # FC2 operands
            tCrH = tiled_mma.make_fragment_A(
                thr_mma.partition_A(sH[None, None, 0])
            )  # (MMA, 1, 1)
            tHs = thr_copy_a.partition_S(sH)
            tHr = thr_copy_a.retile(tCrH)
            tCsW2 = thr_mma.partition_B(sW2)  # (MMA, 16, 1, stage)
            tCrW2 = tiled_mma.make_fragment_B(tCsW2[None, None, None, 0])
            tW2s = thr_copy_b.partition_S(sW2)
            tW2r = thr_copy_b.retile(tCrW2)
            acc2 = cute.make_rmem_tensor(
                thr_mma.partition_shape_C((BLOCK_M_64, D)), f32
            )  # ((2,2), 1, 16)

            # x fragment rows of this thread: 16 rg + lane // 4 (+ 8); memory columns [64 t, 64 t + 64), t = lane % 4
            xrow = 16 * rg + lane // 4
            xcol = cutlass.Int64((lane % 4) * (D // 4))
            ops = (
                tiled_mma,
                copy_a,
                copy_b,
                tCrX,
                tW1s,
                tW1r,
                tCrW1,
                acc1,
                hval,
                hbf,
                tCsHc,
                tHs,
                tHr,
                tCrH,
                tW2s,
                tW2r,
                tCrW2,
            )

            ntile = cutlass.Int32(0)
            for tile in cutlass.range(bidx, nvb, gdim, unroll=1):
                self.load_x(mX, mSrc, xa, tile, xrow, xcol)
                for ks in cutlass.range_constexpr(D // 16):
                    for half in cutlass.range_constexpr(2):
                        for j in cutlass.range_constexpr(4):
                            tCrX[(j & 1) + 2 * half + 4 * (j >> 1), 0, ks] = xa[
                                4 * ks + j, half
                            ]
                acc2.fill(0.0)
                for c in cutlass.range(C, unroll=1):
                    self.chunk(
                        ntile * C + c,
                        c > 0,
                        *ops,
                        acc2,
                        full,
                        empty,
                        rg,
                        half_alpha,
                        limit,
                    )
                gY = cute.local_tile(mY, (BLOCK_M_64, D), (tile, 0))
                if cutlass.const_expr(self.out_dtype == cutlass.Float32):
                    cute.autovec_copy(acc2, thr_mma.partition_C(gY))
                else:
                    acc_out = cute.make_rmem_tensor(acc2.layout, self.out_dtype)
                    acc_out.store(acc2.load().to(self.out_dtype))
                    cute.autovec_copy(acc_out, thr_mma.partition_C(gY))
                # release the block's last stage only now (after the loop, i.e. after the MMAs that read its W2)
                cute.arch.mbarrier_arrive(empty + (ntile * C + C - 1) % STAGES)
                ntile += 1

    @cute.jit
    def chunk(
        self,
        it,
        release_prev,
        tiled_mma: cute.TiledMma,
        copy_a: cute.TiledCopy,
        copy_b: cute.TiledCopy,
        tCrX: cute.Tensor,
        tW1s: cute.Tensor,
        tW1r: cute.Tensor,
        tCrW1: cute.Tensor,
        acc1: cute.Tensor,
        hval: cute.Tensor,
        hbf: cute.Tensor,
        tCsHc: cute.Tensor,
        tHs: cute.Tensor,
        tHr: cute.Tensor,
        tCrH: cute.Tensor,
        tW2s: cute.Tensor,
        tW2r: cute.Tensor,
        tCrW2: cute.Tensor,
        acc2: cute.Tensor,
        full,
        empty,
        rg,
        half_alpha: cutlass.Float32,
        limit: cutlass.Float32,
    ):
        """One chunk of 16 intermediate units: FC1 -> clamped SwiGLU -> h exchange -> FC2 (global chunk counter ``it``).

        The stage of chunk ``it - 1`` is released here, after this chunk's full-barrier wait: the arrive must not be issued
        before the MMAs that consume the previous stage's W2 fragments. Released right after its ldmatrix (same basic block),
        ptxas schedules SYNCS.ARRIVE without waiting on the LDSM scoreboards, so the producer's next bulk copy could
        overwrite W2 before it was read (a rare, timing-dependent race: 1 of 10 runs differed at H=3, T=28906).
        """
        stage = it % STAGES
        hb = it % 2
        cute.arch.mbarrier_wait(full + stage, (it // STAGES) % 2)
        if release_prev:
            cute.arch.mbarrier_arrive(empty + (it - 1) % STAGES)
        # FC1: [16 rows x 256] x [256 x (gate 8 | up 8)] per warp
        acc1.fill(0.0)
        for k in cutlass.range_constexpr(HEAD_DIM // 16):
            cute.copy(copy_b, tW1s[None, None, k, stage], tW1r[None, None, k])
            cute.gemm(tiled_mma, acc1, tCrX[None, None, k], tCrW1[None, None, k], acc1)
        # clamped SwiGLU on the fp32 accumulators -> bf16 h for the partner warp
        for i in cutlass.range_constexpr(4):
            g = cute.arch.fmin(acc1[i, 0, 0], limit)
            u = cute.arch.fmin(cute.arch.fmax(acc1[i, 0, 1], -limit), limit)
            sg = 0.5 * _tanh_approx(half_alpha * g) + 0.5
            hval[i] = g * sg * (u + 1.0)
        hbf.store(hval.load().to(cutlass.BFloat16))
        cute.autovec_copy(hbf, tCsHc[None, 0, 0, hb])
        cute.arch.barrier(barrier_id=1 + rg, number_of_threads=64)
        # FC2: [16 rows x 16 units] x [16 units x 128 columns] per warp (the stage is released by the next chunk)
        cute.copy(copy_a, tHs[None, None, None, hb], tHr)
        cute.copy(copy_b, tW2s[None, None, None, stage], tW2r)
        cute.gemm(tiled_mma, acc2, tCrH, tCrW2, acc2)

    @cute.jit
    def load_x(
        self, mX: cute.Tensor, mSrc: cute.Tensor, xa: cute.Tensor, tile, xrow, xcol
    ):
        """This thread's two x rows of block ``tile`` (columns [64 t, 64 t + 64)) into ``xa``; padding rows read as zeros."""
        for half in cutlass.range_constexpr(2):
            s = mSrc[tile * BLOCK_M_64 + xrow + 8 * half]
            if s >= 0:
                gx = cute.make_tensor(
                    mX.iterator
                    + cute.assume(
                        cutlass.Int64(s) * HEAD_DIM + xcol, divby=HEAD_DIM // 4
                    ),
                    cute.make_layout(HEAD_DIM // 4),
                )
                cute.autovec_copy(gx, xa[None, half])
            else:
                xa[None, half].fill(0.0)


class _FusedMlpSm120Bm128:
    """128-row blocks: 8 warps, each owns 16 rows x all 256 output columns; h stays in registers (the FC1 accumulators of a
    16 x 16 h tile are exactly the mma A fragment of FC2), so there is no h exchange and no named barrier. The weight stream
    is issued by thread 0 from inside the consumer loop (no producer warp: 8 warps get 255 registers each), 4-stage ring."""

    def __init__(self, inter: int, out_dtype=cutlass.Float32):
        if inter % CHUNK:
            raise ValueError(f"intermediate size {inter} must be a multiple of {CHUNK}")
        self.inter = inter
        self.chunks = inter // CHUNK
        self.out_dtype = out_dtype

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mSrc: cute.Tensor,
        mBlk: cute.Tensor,
        mNvb: cute.Tensor,
        mW: cute.Tensor,
        mY: cute.Tensor,
        half_alpha: cutlass.Float32,
        limit: cutlass.Float32,
        num_ctas: cutlass.Int32,
        stream,
    ):
        @cute.struct
        class SharedStorage:
            w: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, STAGES_128 * _STAGE_ELEMS], 128
            ]
            bars: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int64, 2 * STAGES_128], 8
            ]

        self.shared_storage = SharedStorage
        self.kernel(mX, mSrc, mBlk, mNvb, mW, mY, half_alpha, limit).launch(
            grid=(num_ctas, 1, 1),
            block=(32 * NUM_CONSUMER_WARPS, 1, 1),
            smem=SharedStorage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mSrc: cute.Tensor,
        mBlk: cute.Tensor,
        mNvb: cute.Tensor,
        mW: cute.Tensor,
        mY: cute.Tensor,
        half_alpha: cutlass.Float32,
        limit: cutlass.Float32,
    ):
        D, C, BM, ST = HEAD_DIM, self.chunks, BLOCK_M_128, STAGES_128
        bf16, f32 = cutlass.BFloat16, cutlass.Float32
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        storage = cutlass.utils.SmemAllocator().allocate(self.shared_storage)
        full = storage.bars.data_ptr()
        empty = full + ST
        if tidx == 0:
            for s in cutlass.range_constexpr(ST):
                cute.arch.mbarrier_init(full + s, 1)
                cute.arch.mbarrier_init(empty + s, 32 * NUM_CONSUMER_WARPS)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        nvb = mNvb[0]
        feed = (
            mBlk,
            nvb,
            bidx,
            gdim,
            _gmem_i64(mW.iterator),
            _smem_u32(storage.w.data_ptr()),
            _smem_u32(full),
            full,
            empty,
        )

        sW1 = cute.make_tensor(
            storage.w.data_ptr(),
            cute.make_layout(
                ((8, 4), (8, 32), ST), stride=((1, 64), (8, 256), _STAGE_ELEMS)
            ),
        )
        sW2 = cute.make_tensor(
            storage.w.data_ptr() + _W1_ELEMS,
            cute.make_layout(
                ((8, 32), (8, 2), ST), stride=((1, 128), (8, 64), _STAGE_ELEMS)
            ),
        )
        # one warp per 16 rows; every warp covers all N columns (FC1: 4 n8 atoms = gate 0-7, gate 8-15, up 0-7, up 8-15)
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(bf16, f32, (16, 8, 16)),
            cute.make_layout((NUM_CONSUMER_WARPS, 1, 1)),
            permutation_mnk=(BM, 32, 16),
        )
        thr_mma = tiled_mma.get_slice(tidx)
        copy_b = cute.make_tiled_copy_B(
            cute.make_copy_atom(warp.LdMatrix8x8x16bOp(True, 4), bf16), tiled_mma
        )
        thr_copy_b = copy_b.get_slice(tidx)

        tCrX = tiled_mma.make_fragment_A(
            thr_mma.partition_shape_A((BM, D))
        )  # ((2,2,2), 1, 16)
        xa = cute.make_rmem_tensor(
            cute.make_layout((D // 4, 2), stride=(1, D // 4)), bf16
        )
        tCsW1 = thr_mma.partition_B(sW1)
        tCrW1 = tiled_mma.make_fragment_B(tCsW1[None, None, None, 0])
        tW1s = thr_copy_b.partition_S(sW1)
        tW1r = thr_copy_b.retile(tCrW1)
        acc1 = cute.make_rmem_tensor(
            thr_mma.partition_shape_C((BM, 2 * CHUNK)), f32
        )  # ((2,2), 1, 4)
        tCrH = tiled_mma.make_fragment_A(
            thr_mma.partition_shape_A((BM, CHUNK))
        )  # ((2,2,2), 1, 1)
        hval = cute.make_rmem_tensor(tCrH.layout, f32)
        tCsW2 = thr_mma.partition_B(sW2)
        tCrW2 = tiled_mma.make_fragment_B(tCsW2[None, None, None, 0])
        tW2s = thr_copy_b.partition_S(sW2)
        tW2r = thr_copy_b.retile(tCrW2)
        acc2 = cute.make_rmem_tensor(
            thr_mma.partition_shape_C((BM, D)), f32
        )  # ((2,2), 1, 32)

        xrow = 16 * warp_idx + lane // 4
        xcol = cutlass.Int64((lane % 4) * (D // 4))
        ops = (
            tiled_mma,
            copy_b,
            tCrX,
            tW1s,
            tW1r,
            tCrW1,
            acc1,
            hval,
            tCrH,
            tW2s,
            tW2r,
            tCrW2,
        )

        # prologue: the first ST - 1 chunks of this CTA
        if tidx == 0:
            for g in cutlass.range_constexpr(ST - 1):
                self.issue(cutlass.Int32(g), *feed)

        ntile = cutlass.Int32(0)
        for tile in cutlass.range(bidx, nvb, gdim, unroll=1):
            self.load_x(mX, mSrc, xa, tile, xrow, xcol)
            for ks in cutlass.range_constexpr(D // 16):
                for half in cutlass.range_constexpr(2):
                    for j in cutlass.range_constexpr(4):
                        tCrX[(j & 1) + 2 * half + 4 * (j >> 1), 0, ks] = xa[
                            4 * ks + j, half
                        ]
            # a warp whose 16 rows are all padding (the tail of an expert's last block) skips its MMAs but keeps the
            # barrier protocol; its y rows stay unwritten (padding rows are unspecified)
            active = cute.arch.vote_any_sync(
                mSrc[tile * BM + 16 * warp_idx + lane % 16] >= 0
            )
            acc2.fill(0.0)
            for c in cutlass.range(C, unroll=1):
                self.chunk(
                    ntile * C + c,
                    c > 0,
                    tidx,
                    active,
                    *ops,
                    acc2,
                    full,
                    empty,
                    feed,
                    half_alpha,
                    limit,
                )
            if active:
                self.store_y(mY, acc2, tile, xrow, lane)
            cute.arch.mbarrier_arrive(empty + (ntile * C + C - 1) % ST)
            ntile += 1

    @cute.jit
    def store_y(self, mY: cute.Tensor, acc2: cute.Tensor, tile, xrow, lane):
        """This warp's 16 y rows with streaming (evict-first) stores: y is never re-read here, and keeping it out of L2 leaves
        L2 to the expert weights the CTAs on the expert's other blocks re-read (fp32 y: 13.06 -> 12.31 ms at H=12)."""
        D, BM = HEAD_DIM, BLOCK_M_128
        # thread: rows 16 w + lane // 4 (+ 8), columns 8 n + 2 (lane % 4) (+ 1) of every n8 atom
        esz = 4 if cutlass.const_expr(self.out_dtype == cutlass.Float32) else 2
        y0 = (
            _gmem_i64(mY.iterator)
            + (cutlass.Int64(tile * BM + xrow) * D + 2 * (lane % 4)) * esz
        )
        for v1 in cutlass.range_constexpr(2):
            for n in cutlass.range_constexpr(D // 8):
                a = y0 + (8 * v1 * D + 8 * n) * esz
                if cutlass.const_expr(self.out_dtype == cutlass.Float32):
                    _st_cs_f32x2(a, acc2[2 * v1, 0, n], acc2[2 * v1 + 1, 0, n])
                else:
                    _st_cs_bf16x2(a, acc2[2 * v1, 0, n], acc2[2 * v1 + 1, 0, n])

    @cute.jit
    def issue(
        self,
        g,
        mBlk: cute.Tensor,
        nvb,
        bidx,
        gdim,
        w_base,
        stage_base,
        full_base,
        full,
        empty,
    ):
        """Thread 0: bulk copy of this CTA's global chunk ``g`` (tile ``g // C`` of the CTA's tiles) once its stage is free."""
        C, ST = self.chunks, STAGES_128
        tile = bidx + (g // C) * gdim
        if tile < nvb:
            stage = g % ST
            src = w_base + (cutlass.Int64(mBlk[tile]) * C + cutlass.Int64(g % C)) * (
                _STAGE_ELEMS * 2
            )
            cute.arch.mbarrier_wait(empty + stage, ((g // ST) % 2) ^ 1)
            cute.arch.mbarrier_arrive_and_expect_tx(full + stage, _STAGE_ELEMS * 2)
            _bulk_g2s(
                stage_base + stage * (_STAGE_ELEMS * 2),
                src,
                _STAGE_ELEMS * 2,
                full_base + stage * 8,
            )

    @cute.jit
    def chunk(
        self,
        it,
        release_prev,
        tidx,
        active,
        tiled_mma: cute.TiledMma,
        copy_b: cute.TiledCopy,
        tCrX: cute.Tensor,
        tW1s: cute.Tensor,
        tW1r: cute.Tensor,
        tCrW1: cute.Tensor,
        acc1: cute.Tensor,
        hval: cute.Tensor,
        tCrH: cute.Tensor,
        tW2s: cute.Tensor,
        tW2r: cute.Tensor,
        tCrW2: cute.Tensor,
        acc2: cute.Tensor,
        full,
        empty,
        feed,
        half_alpha: cutlass.Float32,
        limit: cutlass.Float32,
    ):
        """One chunk: FC1 [16 x 256] x [256 x 32] -> SwiGLU in registers -> FC2 [16 x 16] x [16 x 256] per warp. The stage of
        chunk ``it - 1`` is released after this chunk's full wait (in another basic block than its ldmatrix, see the BM=64
        kernel); thread 0 then refills it with chunk ``it + ST - 1`` after FC1."""
        ST = STAGES_128
        stage = it % ST
        cute.arch.mbarrier_wait(full + stage, (it // ST) % 2)
        if release_prev:
            cute.arch.mbarrier_arrive(empty + (it - 1) % ST)
        if active:
            acc1.fill(0.0)
            for k in cutlass.range_constexpr(HEAD_DIM // 16):
                cute.copy(copy_b, tW1s[None, None, k, stage], tW1r[None, None, k])
                cute.gemm(
                    tiled_mma, acc1, tCrX[None, None, k], tCrW1[None, None, k], acc1
                )
        # refill after FC1 (measured: as fast as or faster than at the top of the chunk or after FC2)
        if tidx == 0:
            self.issue(it + ST - 1, *feed)
        if active:
            # gate units 8a + .. in atom a, the matching up units in atom a + 2; the C fragment of atoms (0, 1) is the A
            # fragment of a 16 x 16 tile (k = 8 a + ..)
            for a in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(4):
                    g = cute.arch.fmin(acc1[i, 0, a], limit)
                    u = cute.arch.fmin(cute.arch.fmax(acc1[i, 0, a + 2], -limit), limit)
                    sg = 0.5 * _tanh_approx(half_alpha * g) + 0.5
                    hval[i + 4 * a, 0, 0] = g * sg * (u + 1.0)
            tCrH.store(hval.load().to(cutlass.BFloat16))
            cute.copy(copy_b, tW2s[None, None, None, stage], tW2r)
            cute.gemm(tiled_mma, acc2, tCrH, tCrW2, acc2)

    @cute.jit
    def load_x(
        self, mX: cute.Tensor, mSrc: cute.Tensor, xa: cute.Tensor, tile, xrow, xcol
    ):
        for half in cutlass.range_constexpr(2):
            s = mSrc[tile * BLOCK_M_128 + xrow + 8 * half]
            if s >= 0:
                gx = cute.make_tensor(
                    mX.iterator
                    + cute.assume(
                        cutlass.Int64(s) * HEAD_DIM + xcol, divby=HEAD_DIM // 4
                    ),
                    cute.make_layout(HEAD_DIM // 4),
                )
                cute.autovec_copy(gx, xa[None, half])
            else:
                xa[None, half].fill(0.0)


def _fake_vec(dtype, align, wide=False):
    n = cute.sym_int64() if wide else cute.sym_int()
    return cute.runtime.make_fake_tensor(dtype, (n,), (1,), assumed_align=align)


_OUT_DTYPES = {torch.float32: cutlass.Float32, torch.bfloat16: cutlass.BFloat16}


_KERNELS = {BLOCK_M_64: _FusedMlpSm120, BLOCK_M_128: _FusedMlpSm120Bm128}


@functools.cache
def _compiled(
    inter: int,
    device_index: int,
    out_dtype: torch.dtype = torch.float32,
    block_m: int = BLOCK_M,
):
    major, minor = torch.cuda.get_device_capability(device_index)
    arch = f"sm_{major}{minor}a"
    out = _OUT_DTYPES[out_dtype]
    x = cute.runtime.make_fake_tensor(
        cutlass.BFloat16, (cute.sym_int(), HEAD_DIM), (HEAD_DIM, 1), assumed_align=16
    )
    y = cute.runtime.make_fake_tensor(
        out, (cute.sym_int(), HEAD_DIM), (HEAD_DIM, 1), assumed_align=16
    )
    return cute.compile(
        _KERNELS[block_m](inter, out),
        x,
        _fake_vec(cutlass.Int32, 4),
        _fake_vec(cutlass.Int32, 4),
        _fake_vec(cutlass.Int32, 4),
        _fake_vec(cutlass.BFloat16, 16, wide=True),
        y,
        cutlass.Float32(0.851),
        cutlass.Float32(7.0),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --gpu-arch={arch}",
    )


def supports_sm120(dim: int, inter: int, experts: int, device) -> bool:
    """True when this backend handles the shape on ``device`` (SM120 / SM121, head dim 256, I a multiple of 16)."""
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return (
        major == 12
        and dim == HEAD_DIM
        and inter % CHUNK == 0
        and inter > 0
        and experts > 0
    )


def prepare_sm120_weights(
    w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor
) -> torch.Tensor:
    """Checkpoint layout (``w_gate``/``w_up`` [G, D, I], ``w_down`` [G, I, D], bf16) -> [G, I/16, 12288] bf16: per chunk of 16
    intermediate units, W1 [256 k x (gate 16 | up 16)] (k rows in the kernel's K order) then W2 [16 k x 256], both stored as
    8x8 matrices of 128 contiguous bytes."""
    groups, dim, inter = w_gate.shape
    if dim != HEAD_DIM or inter % CHUNK:
        raise ValueError(
            f"need head dim {HEAD_DIM} and intermediate size a multiple of {CHUNK}"
        )
    if w_up.shape != w_gate.shape or w_down.shape != (groups, inter, dim):
        raise ValueError("w_up must be [G, D, I] and w_down [G, I, D]")
    chunks = inter // CHUNK
    perm = torch.tensor(_k_perm(dim), device=w_gate.device)
    w1 = (
        chunk_gate_up(w_gate, w_up, CHUNK)
        .reshape(groups, dim, chunks, 2 * CHUNK)
        .permute(0, 2, 1, 3)
    )
    w1 = w1.index_select(2, perm)  # [G, C, k, n]: row k holds W1 row perm[k]
    w1 = (
        w1.reshape(groups, chunks, dim // 8, 8, 2 * CHUNK // 8, 8)
        .permute(0, 1, 2, 4, 3, 5)
        .reshape(groups, chunks, -1)
    )
    w2 = (
        w_down.reshape(groups, chunks, 2, 8, dim // 8, 8)
        .permute(0, 1, 4, 2, 3, 5)
        .reshape(groups, chunks, -1)
    )
    return torch.cat((w1, w2), dim=-1).contiguous()


def run_experts_sm120(
    x_rows,
    src,
    blk_e,
    nvb,
    w,
    m_max,
    alpha,
    limit,
    num_ctas=None,
    slot_dtype=torch.float32,
    block_m=BLOCK_M,
):
    """Fused expert MLP. ``x_rows`` [T*H, 256] bf16; ``src``/``blk_e``/``nvb``/``m_max`` from ``plan(..., bm=block_m)`` (128 or 64,
    default :data:`BLOCK_M`); ``w`` from
    :func:`prepare_sm120_weights`. Returns y [m_max, 256] in ``slot_dtype`` (fp32, or bf16 = the fp32 accumulators rounded
    once) at the sorted row positions; padding rows unspecified."""
    if slot_dtype not in _OUT_DTYPES:
        raise ValueError("slot_dtype must be torch.float32 or torch.bfloat16")
    groups, chunks, stage = w.shape
    if stage != _STAGE_ELEMS or w.dtype != torch.bfloat16 or not w.is_contiguous():
        raise ValueError("w must come from prepare_sm120_weights (head dim 256)")
    if (
        x_rows.dtype != torch.bfloat16
        or x_rows.dim() != 2
        or x_rows.shape[1] != HEAD_DIM
        or not x_rows.is_contiguous()
    ):
        raise ValueError("x_rows must be contiguous bf16 [rows, 256]")
    if block_m not in _KERNELS:
        raise ValueError(f"block_m must be one of {sorted(_KERNELS)}")
    if m_max % block_m:
        raise ValueError(
            f"m_max must be a multiple of {block_m} (plan with bm={block_m})"
        )
    if (
        m_max * HEAD_DIM >= 2**31
    ):  # slot-row offsets are 32-bit in the kernel (x and weight offsets are 64-bit)
        raise ValueError("m_max * 256 must be below 2**31")
    y = torch.empty((m_max, HEAD_DIM), dtype=slot_dtype, device=x_rows.device)
    if m_max == 0:
        return y
    device = (
        x_rows.device.index
        if x_rows.device.index is not None
        else torch.cuda.current_device()
    )
    if num_ctas is None:
        num_ctas = torch.cuda.get_device_properties(device).multi_processor_count
    fn = _compiled(chunks * CHUNK, device, slot_dtype, block_m)
    fn(
        x_rows,
        src,
        blk_e,
        nvb,
        w.view(-1),
        y,
        0.5 * float(alpha),
        float(limit),
        int(num_ctas),
    )
    return y
