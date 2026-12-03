"""Paged (decode / target-verify) indexer scoring for SM90: the BF16, 4-head
scorer of the ``backend="sm90"`` paged form of
:func:`flashinfer.dsa_indexer.dsa_indexer_det_topk` (the QSA indexer geometry).

For request ``b`` with ``Q`` query rows (``Q = 1`` decode, ``Q = draft tokens + 1``
for target verify), row ``s`` sees the first ``n = lens[b * Q + s]`` keys of the
request; its scores are::

    out[b * Q + s, j] = scale * sum_h relu(q[b * Q + s, h, :] . kbar[b, j])   for j < n
    kbar[b, j] = k_cache[page_table[b, j // 16], j % 16]

One CTA streams a range of 64-key tiles of one sequence (four 16-block pages per
tile) through a ``cp.async`` ring and scores ALL of the sequence's rows with
one WGMMA per 16 of the 128 dims: keys are the M = 64 operand, the ``Q x 4``
(row, head) pairs the N = 16 columns.  The GEMM runs on the same WGMMA
instruction as SGLang's TileLang decode scorer (``m64n8k16`` there), and the
relu / head sum / scale follow the same order, so the scores are bit-identical
to it; a row's keys are read once for all of its ``Q`` rows.

The columns are head-major (``n = 8 (h // 2) + 2 s + h % 2``) so each thread's
accumulator fragment holds all four heads of one row: the head sum needs no
shuffle.
"""

import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
import cutlass.cute.nvgpu.cpasync as cpasync
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.runtime import from_dlpack

from ...jit.cute_dsl_core import build_and_load_cute_dsl_kernel

HEADS = 4
HEAD_DIM = 128
BLOCK_N = 64  # keys per tile (the WGMMA M)
PAGE_ROWS = 16  # compressed keys per page (64-token pages)
NCOL = 16  # (row, head) columns: up to 4 rows x 4 heads
MAX_Q = NCOL // HEADS
CHUNKS = BLOCK_N * HEAD_DIM // 8  # 16-byte chunks per key tile
NTHR = 128


class QsaIndexerScoreDecode:
    def __init__(self, q_rows: int, nstage: int = 3):
        assert 1 <= q_rows <= MAX_Q
        self.q_rows = q_rows
        self.nstage = nstage
        self.tile_mnk = (BLOCK_N, NCOL, HEAD_DIM)

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,  # (rows * H, 128) bf16 (heads 0..3 of each row are read)
        mK: cute.Tensor,  # (pages * 16, 128) bf16
        mTab: cute.Tensor,  # (B, max_pages) int32
        mLens: cute.Tensor,  # (B * Q,) int32 visible keys of each row
        mO: cute.Tensor,  # (rows, width) fp32
        nseq: cutlass.Int32,
        qheads: cutlass.Int32,
        max_pages: cutlass.Int32,
        width: cutlass.Int32,
        splits: cutlass.Int32,
        scale: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float32,
            (1, 1, 1),
            tiler_mn=(self.tile_mnk[0], self.tile_mnk[1]),
        )
        k_smem_layout = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.ROW_MAJOR, self.tile_mnk, cutlass.BFloat16, self.nstage
        )
        q_smem_layout = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR, self.tile_mnk, cutlass.BFloat16, 1
        )
        self.kernel(
            mQ,
            mK,
            mTab,
            mLens,
            mO,
            qheads,
            max_pages,
            width,
            splits,
            scale,
            tiled_mma,
            k_smem_layout,
            q_smem_layout,
        ).launch(grid=[nseq, splits, 1], block=[NTHR, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mTab: cute.Tensor,
        mLens: cute.Tensor,
        mO: cute.Tensor,
        qheads: cutlass.Int32,
        max_pages: cutlass.Int32,
        width: cutlass.Int32,
        splits: cutlass.Int32,
        scale: cutlass.Float32,
        tiled_mma: cute.TiledMma,
        k_smem_layout: cute.ComposedLayout,
        q_smem_layout: cute.ComposedLayout,
    ):
        Q = self.q_rows
        S = self.nstage
        tidx, _, _ = cute.arch.thread_idx()
        b, sp, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()

        max_vis = max_pages * PAGE_ROWS
        # the request's longest row bounds the tiles
        n_vis_max = cutlass.Int32(0)
        for s in cutlass.range_constexpr(Q):
            v = mLens[b * Q + s]
            if v > n_vis_max:
                n_vis_max = v
        if n_vis_max > max_vis:
            n_vis_max = max_vis
        n_tiles_b = (n_vis_max + BLOCK_N - 1) // BLOCK_N
        # table slots past the request's visible keys may hold stale page ids:
        # the loads of a partial last tile read page 0 there
        n_pages = (n_vis_max + PAGE_ROWS - 1) // PAGE_ROWS
        per = (n_tiles_b + splits - 1) // splits
        t0 = sp * per
        nt = n_tiles_b - t0
        if nt > per:
            nt = per
        if nt < 0:
            nt = cutlass.Int32(0)
        # (ptxas serializes the wgmma of a kernel whose wgmma / accumulator reads
        # sit under branches it cannot prove warp-uniform)
        nt = cute.arch.make_warp_uniform(nt)
        t0 = cute.arch.make_warp_uniform(t0)

        # visible blocks of this thread's row (thread lane owns row lane % 4)
        c4 = lane % 4
        my_vis = cutlass.Int32(0)
        if c4 < Q:
            my_vis = mLens[b * Q + c4]
            if my_vis > max_vis:
                my_vis = max_vis

        @cute.struct
        class SharedStorage:
            sK: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(k_smem_layout)], 1024
            ]
            sQ: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(q_smem_layout)], 1024
            ]

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sK = storage.sK.get_tensor(k_smem_layout.outer, swizzle=k_smem_layout.inner)
        sQ = storage.sQ.get_tensor(q_smem_layout.outer, swizzle=q_smem_layout.inner)

        # ---- Q tile, head-major columns (rows >= Q are zero) ----
        for t in cutlass.range_constexpr(NCOL * HEAD_DIM // 8 // NTHR):
            cid = tidx + NTHR * t
            n = cid // (HEAD_DIM // 8)
            kc = cid % (HEAD_DIM // 8)
            row = (n // 2) % 4
            head = 2 * (n // 8) + n % 2
            v = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            v.fill(0.0)
            if row < Q:
                src = cute.make_tensor(
                    (
                        mQ.iterator
                        + ((b * Q + row) * qheads + head) * HEAD_DIM
                        + kc * 8
                    ).align(16),
                    cute.make_layout(8),
                )
                cute.autovec_copy(src, v)
            for e in cutlass.range_constexpr(8):
                sQ[n, kc * 8 + e, 0] = v[e]

        atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            cutlass.BFloat16,
            num_bits_per_copy=128,
        )

        # prologue: tiles 0 .. S-2 in flight (one commit group per tile, empty or not)
        for st in cutlass.range_constexpr(S - 1):
            if st < nt:
                _load_tile(atom, mK, mTab, b, t0 + st, st, n_pages, sK, tidx)
            cute.arch.cp_async_commit_group()

        thr_mma = tiled_mma.get_slice(tidx)
        tCsK = thr_mma.partition_A(sK)
        tCsQ = thr_mma.partition_B(sQ)
        tCrK = tiled_mma.make_fragment_A(tCsK)
        tCrQ = tiled_mma.make_fragment_B(tCsQ)
        acc = thr_mma.make_fragment_C(
            thr_mma.partition_shape_C((self.tile_mnk[0], self.tile_mnk[1]))
        )
        cS = cute.make_identity_tensor((self.tile_mnk[0], self.tile_mnk[1]))
        m_lo = thr_mma.partition_C(cS)[0][0]
        nkb = cute.size(tCrK, mode=[2])
        mma_op = tiled_mma.op
        out_row = b * Q + c4

        for it in cutlass.range(nt, unroll=1):
            if it + S - 1 < nt:
                _load_tile(
                    atom,
                    mK,
                    mTab,
                    b,
                    t0 + it + S - 1,
                    (it + S - 1) % S,
                    n_pages,
                    sK,
                    tidx,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(S - 1)
            # every thread's chunks of tile `it` (and the Q tile) have landed; make the
            # generic-proxy writes visible to the WGMMA (async proxy)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=1, number_of_threads=NTHR)
            stage = it % S
            cute.nvgpu.warpgroup.fence()
            mma_atom = cute.make_mma_atom(mma_op)
            mma_atom.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
            for kb in cutlass.range_constexpr(nkb):
                cute.gemm(
                    mma_atom,
                    acc,
                    tCrK[(None, None, kb, stage)],
                    tCrQ[(None, None, kb, 0)],
                    acc,
                )
                mma_atom.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(0)
            # (h0 + h1) + (h2 + h3), then the scale: SGLang's order
            out_lo = (cute.arch.fmax(acc[0], 0.0) + cute.arch.fmax(acc[1], 0.0)) + (
                cute.arch.fmax(acc[4], 0.0) + cute.arch.fmax(acc[5], 0.0)
            )
            out_hi = (cute.arch.fmax(acc[2], 0.0) + cute.arch.fmax(acc[3], 0.0)) + (
                cute.arch.fmax(acc[6], 0.0) + cute.arch.fmax(acc[7], 0.0)
            )
            out_lo = out_lo * scale
            out_hi = out_hi * scale
            key_lo = (t0 + it) * BLOCK_N + m_lo
            if key_lo < my_vis:
                if key_lo < width:
                    mO[out_row, key_lo] = out_lo
            if key_lo + 8 < my_vis:
                if key_lo + 8 < width:
                    mO[out_row, key_lo + 8] = out_hi
            # the stage is refilled by the next iteration's loads
            cute.arch.barrier(barrier_id=1, number_of_threads=NTHR)


@cute.jit
def _load_tile(
    atom,
    mK: cute.Tensor,
    mTab: cute.Tensor,
    b,
    tile,
    stage,
    n_pages,
    sK: cute.Tensor,
    tidx,
):
    """cp.async this thread's 8 of the tile's 1024 16-byte key chunks into `stage`."""
    for i in cutlass.range_constexpr(CHUNKS // NTHR):
        cid = tidx + NTHR * i
        krow = cid // (HEAD_DIM // 8)
        kc = cid % (HEAD_DIM // 8)
        pslot = tile * (BLOCK_N // PAGE_ROWS) + krow // PAGE_ROWS
        page = cutlass.Int32(0)
        if pslot < n_pages:
            page = mTab[b, pslot]
        if page < 0:
            page = cutlass.Int32(0)
        src = cute.make_tensor(
            (
                mK.iterator + (page * PAGE_ROWS + krow % PAGE_ROWS) * HEAD_DIM + kc * 8
            ).align(16),
            cute.make_layout(8),
        )
        # (slicing the swizzled tensor keeps the 16-byte chunk contiguous)
        dst = cute.local_tile(sK[(krow, None, stage)], (8,), (kc,))
        cute.copy(atom, src, dst)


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
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    lens: torch.Tensor,
    out: torch.Tensor,
    rows_per_seq: int,
    splits: int,
    scale: float,
    nstage: int = 3,
) -> None:
    """``q [B * Q, 4, 128]`` bf16 (unit dim stride, head stride 128, row stride a
    multiple of 128: a head slice of a wider tensor is read in place),
    ``k_cache [pages, 16, 128]`` bf16 (rows contiguous), ``page_table
    [B, max_pages]`` int32, ``lens [B * Q]`` int32 visible keys per row,
    ``out [B * Q, width]`` fp32 (unit column stride)."""
    nseq = page_table.shape[0]
    qheads = q.stride(0) // HEAD_DIM  # head slots per row in memory
    # the [rows * qheads, 128] view ends at the last head the kernel reads
    q2 = q.as_strided(
        (max(0, (q.shape[0] - 1) * qheads + HEADS), HEAD_DIM), (HEAD_DIM, 1)
    )
    with torch.cuda.device(q.device):
        k2 = k_cache.reshape(-1, HEAD_DIM)
        key = (rows_per_seq, nstage)
        fn = _COMPILED.get(key)
        if fn is None:
            kern = QsaIndexerScoreDecode(rows_per_seq, nstage)
            args = (
                from_dlpack(
                    q2, assumed_align=16, enable_tvm_ffi=True
                ).mark_layout_dynamic(leading_dim=1),
                from_dlpack(
                    k2, assumed_align=16, enable_tvm_ffi=True
                ).mark_layout_dynamic(leading_dim=1),
                from_dlpack(
                    page_table, assumed_align=4, enable_tvm_ffi=True
                ).mark_layout_dynamic(leading_dim=1),
                from_dlpack(
                    lens, assumed_align=4, enable_tvm_ffi=True
                ).mark_layout_dynamic(leading_dim=0),
                from_dlpack(
                    out, assumed_align=4, enable_tvm_ffi=True
                ).mark_layout_dynamic(leading_dim=1),
            )
            fn = build_and_load_cute_dsl_kernel(
                "sm90_dsa_indexer_score_paged",
                f"bf16_d{HEAD_DIM}_h{HEADS}_q{rows_per_seq}_ns{nstage}",
                lambda: cute.compile(
                    kern,
                    *args,
                    cutlass.Int32(nseq),
                    cutlass.Int32(qheads),
                    cutlass.Int32(page_table.shape[1]),
                    cutlass.Int32(out.shape[1]),
                    cutlass.Int32(splits),
                    cutlass.Float32(scale),
                    _stream(q.device),
                    options="--enable-tvm-ffi",
                ),
                (__file__,),
            )
            _COMPILED[key] = fn
        fn(
            q2,
            k2,
            page_table,
            lens,
            out,
            nseq,
            qheads,
            page_table.shape[1],
            out.shape[1],
            splits,
            scale,
            _stream(q.device),
        )
