"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

BF16 MoE prefill pipeline for SM120 (CuTe DSL).

Specialized for one expert geometry: 256 experts, top-8 routing computed by the
caller, hidden 2048, intermediate 512, SwiGLU, BF16 weights, inputs and output.
The data path is the one ``cutlass_fused_moe`` serves: the SwiGLU output and each
expert's output row are rounded to BF16, and all sums are accumulated in FP32.

One call is four launches on the caller's current stream (``moe_forward``):

1. ``route_hist_kernel``: one histogram of expert ids per block of 256 tokens.
2. ``route_place_kernel``: a list of (token, slot) pairs per expert, and the
   tile map. An expert with c rows gets floor(c / 128) tiles of 128 rows and one
   remainder tile of 32, 64, 96 or 128 rows; padding rows are -1.
3. ``fc1_kernel``: x @ [gate | up]^T, then silu(gate) * up, rounded to BF16.
4. ``fc2_kernel``: intermediate @ w2^T into one row per (token, slot). The block
   that writes the last slot of a token also sums the token's slots into the
   output, in FP32 and in slot order.

FC2 is launched as a programmatic dependent of FC1 (PDL): each FC2 tile waits on
a counter that the 8 FC1 blocks of its rows increment, not on the whole FC1 grid.

Both GEMMs stream their operands with cp.async through a ring of three shared
memory stages and compute with mma.sync m16n8k16 (BF16 -> FP32). Before a stage is
read, each thread waits for its own copies into it (cp.async.wait_group), then for
the block. That barrier also shows that the previous stage has been read, so it can
be filled again. Atomics decide where a pair is stored and which block sums a
token, never a value or the order of a sum, so the output is deterministic.

An expert id outside [0, 256) marks an unused slot; a token without a used slot
gets a zero row. The weights are read in place, without a reordered copy.

The programs take the token count at run time, so they are compiled once per device
(:func:`compile_kernels`, with an on-disk cache); :func:`run` only looks them up, so
it is safe under CUDA-graph capture once they exist.
"""

import threading
from typing import Any, Callable, Dict, Tuple

import cuda.bindings.driver as cuda
import torch

import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cute.runtime import make_ptr

from ....jit.cute_dsl_core import build_and_load_cute_dsl_kernel

# The one expert geometry the kernels are written for.
NUM_EXPERTS = 256
TOP_K = 8
HIDDEN = 2048
INTER = 512

# Largest token count the pipeline was validated for.
MAX_TOKENS = 8192

# The kernels load 16 bytes at a time.
ALIGNMENT = 16

# GEMM tile of one block (rows, columns) and of one ring stage (K), ring depth.
BM = 128
BN = 128
BK = 32
STAGES = 3

# Both GEMMs: 256 threads, at least 2 blocks per SM (which caps ptxas at 128
# registers), and a warp grid along (M, N) for full and for padded tiles.
FC1_THREADS = 256
FC1_WARPS = (4, 2)
FC1_MIN_BLOCKS = 2
FC2_THREADS = 256
FC2_WARPS = (2, 4)
FC2_MIN_BLOCKS = 2
FC1_SMALL_WARPS = (2, 4)
FC2_SMALL_WARPS = (2, 4)

# One FC1 block computes 64 gate columns and the matching 64 up columns.
HALF_N = BN // 2
FC1_N_TILES = INTER // HALF_N
FC2_N_TILES = HIDDEN // BN
FC1_K_TILES = HIDDEN // BK
FC2_K_TILES = INTER // BK

# Routing: one token per thread, one expert per thread.
RT_THREADS = 256
RT_TOK = RT_THREADS
# Histogram rows that route_place_kernel loads unrolled (enough for 8192 tokens;
# more tokens continue in a loop).
PLACE_ROWS = 32
PLACE_SMEM_BYTES = (4 * NUM_EXPERTS + 2 + 2 * (NUM_EXPERTS // 32)) * 4 + 256
assert RT_THREADS == NUM_EXPERTS and RT_TOK == RT_THREADS

# The slot sum: 16 threads x 16 B cover the 128 columns of one row.
SUM_THREADS_PER_ROW = BN // 8

# Tile map entry: first row * TILE_ROW_MULT + expert * 4 + (rows / ROW_GRANULE - 1).
ROW_GRANULE = 32
TILE_ROW_MULT = 1024

CHUNKS_PER_ROW = BK // 8  # 16 B chunks per shared memory row
SWIZZLE_BITS = {16: 1, 32: 2, 64: 3}[BK]
FC2_SPIN_NS = 64  # nanosleep between two polls of an FC1 counter

# Per GEMM block: the ring (48 KiB), 128 row ids, and 256 B for small counters. Two
# blocks fit in the 100 KiB of an SM.
GEMM_SMEM_BYTES = STAGES * (BM + BN) * BK * 2 + BM * 4 + 256

# Weight layout: the canonical BF16 tensors, read in place. Strides in elements of the
# tile views below; w1 is [E, 2I, H] with the rows [up, gate], w2 is [E, H, I].
W1_STRIDE = (2 * INTER * HIDDEN, INTER * HIDDEN, HALF_N * HIDDEN, HIDDEN, 1, BK)
W2_STRIDE = (HIDDEN * INTER, BN * INTER, INTER, 1, BK)


def _smem_layout(rows: int):
    """K-major (rows, BK, STAGES) BF16 ring, swizzled so that ldmatrix has no bank conflicts."""
    atom = cute.make_composed_layout(
        cute.make_swizzle(SWIZZLE_BITS, 3, 3),
        0,
        cute.make_layout((8, BK), stride=(BK, 1)),
    )
    return cute.tile_to_shape(atom, (rows, BK, STAGES), (0, 1, 2))


def _g2s_tiled_copy(num_threads: int):
    """cp.async in 16 B chunks; one step of all threads covers (num_threads / 4) rows x BK."""
    atom = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(
            cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL
        ),
        cutlass.BFloat16,
        num_bits_per_copy=128,
    )
    thr = cute.make_layout(
        (num_threads // CHUNKS_PER_ROW, CHUNKS_PER_ROW), stride=(CHUNKS_PER_ROW, 1)
    )
    return cute.make_tiled_copy_tv(atom, thr, cute.make_layout((1, 8)))


def _tiled_mma(warps_mn, m_major: bool = False):
    """mma.sync m16n8k16 (BF16 -> FP32) over a (M, N) grid of warps.

    Warp w sits at grid row ``w % rows``, or at ``w // columns`` with
    ``m_major``. The latter puts one warp of each grid row on every SM
    sub-partition, so skipping the last row's work helps all of them."""
    wm, wn = warps_mn
    op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
    atoms = (
        cute.make_layout((wm, wn, 1), stride=(wn, 1, 0))
        if m_major
        else cute.make_layout((wm, wn, 1))
    )
    return cute.make_tiled_mma(op, atoms, permutation_mnk=(16 * wm, 16 * wn, 16))


def _ldmatrix_atom():
    return cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16
    )


def _a_copy_threads(bm_rows: int, num_threads: int) -> int:
    """Threads that copy A: all, or 128 when 64 rows per step do not divide the tile (32, 96)."""
    return (
        num_threads
        if bm_rows % (num_threads // CHUNKS_PER_ROW) == 0
        else 32 * CHUNKS_PER_ROW
    )


def _w1_tensor(ptr):
    """View of w1: (expert, up | gate, N tile, row, column in the K tile, K tile)."""
    return cute.make_tensor(
        ptr,
        cute.make_layout(
            (NUM_EXPERTS, 2, FC1_N_TILES, HALF_N, BK, FC1_K_TILES), stride=W1_STRIDE
        ),
    )


def _w2_tensor(ptr):
    """View of w2: (expert, N tile, row, column in the K tile, K tile)."""
    return cute.make_tensor(
        ptr,
        cute.make_layout(
            (NUM_EXPERTS, FC2_N_TILES, BN, BK, FC2_K_TILES), stride=W2_STRIDE
        ),
    )


def _fc1_b_tiles(mW1, e, bn):
    """The gate and the up rows of FC1's N tile ``bn``, each (HALF_N, BK, K tiles)."""
    return (mW1[e, 1, bn, None, None, None], mW1[e, 0, bn, None, None, None])


def _fc2_b_tile(mW2, e, bn):
    """The w2 rows of FC2's N tile ``bn``: (BN, BK, K tiles)."""
    return mW2[e, bn, None, None, None]


def _ir(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _red_release_add(ptr, val: int):
    """Add to a global counter with release semantics (FC1's side of the FC1 -> FC2 wait).

    PTX: one instruction for a release fence plus an atomic whose result is unused."""
    a = _ir(ptr.toint())
    _llvm.inline_asm(
        None,
        [a, _ir(cutlass.Int32(val))],
        "red.release.gpu.global.add.s32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
    )


def _spin_until_ge(ptr, target: int, sleep_ns: int):
    """Poll a global counter with acquire semantics (FC2's side of the FC1 -> FC2 wait).

    PTX: the acquire load has to be repeated by the loop."""
    a = _ir(ptr.toint())
    _llvm.inline_asm(
        None,
        [a, _ir(cutlass.Int32(target))],
        "{\n.reg .pred P1;\n.reg .s32 V1;\nLAB_SPIN:\nld.acquire.gpu.global.s32 V1, [$0];\nsetp.ge.s32 P1, V1, $1;\n@P1 bra LAB_DONE;\nnanosleep.u32 "
        + str(int(sleep_ns))
        + ";\nbra LAB_SPIN;\nLAB_DONE:\n}",
        "l,r,~{memory}",
        has_side_effects=True,
    )


def _discard_l2_line(ptr):
    """Drop one 128 B L2 line without writing it back to memory (no CuTe DSL interface)."""
    addr = ptr.toint()
    addr = addr.ir_value() if hasattr(addr, "ir_value") else addr
    _llvm.inline_asm(
        None, [addr], "discard.global.L2 [$0], 128;", "l", has_side_effects=True
    )


@cute.kernel
def route_hist_kernel(
    mIdsT: cute.Tensor,
    mHist: cute.Tensor,
    mCnt: cute.Tensor,
    mOutV: cute.Tensor,
    n: cutlass.Int32,
):
    """Count the experts of 256 tokens per block; initialize the arrival counters.

    ``mCnt[t, bn]`` starts at ``TOP_K - (used slots of t)``, so the last used
    slot of a token always reaches ``TOP_K``, whatever the number of unused slots."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    sH = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NUM_EXPERTS), 16)
    t = bid * RT_TOK + tid
    ev = cute.make_rmem_tensor(cute.make_layout(TOP_K), cutlass.Int32)
    for ja in cutlass.range_constexpr(TOP_K):
        ev[ja] = cutlass.Int32(-1)
    if t < n:
        cute.autovec_copy(mIdsT[t, None], ev)
    sH[tid] = cutlass.Int32(0)
    cute.arch.sync_threads()
    nv = cutlass.Int32(0)
    for jb in cutlass.range_constexpr(TOP_K):
        if ev[jb] >= 0:
            if ev[jb] < NUM_EXPERTS:
                nv = nv + 1
                cute.arch.atomic_add(sH.iterator + ev[jb], cutlass.Int32(1))
    if t < n:
        # a token without a used slot reaches no FC2 tile: its output row is zeroed here
        init = cute.make_rmem_tensor(cute.make_layout(FC2_N_TILES), cutlass.Int32)
        for jc in cutlass.range_constexpr(FC2_N_TILES):
            init[jc] = TOP_K - nv
        cute.autovec_copy(init, mCnt[t, None])
        if nv == 0:
            zero = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            for jz in cutlass.range_constexpr(8):
                zero[jz] = cutlass.BFloat16(0.0)
            for c in cutlass.range(HIDDEN // 8):
                cute.autovec_copy(zero, mOutV[t, c, None])
    cute.arch.sync_threads()
    mHist[bid, tid] = sH[tid]


@cute.kernel
def route_place_kernel(
    mIdsT: cute.Tensor,
    mHist: cute.Tensor,
    mSorted: cute.Tensor,
    mTile: cute.Tensor,
    mReady: cute.Tensor,
    n: cutlass.Int32,
    nb: cutlass.Int32,
    max_tiles: cutlass.Int32,
):
    """Write the pair ids (token * TOP_K + slot) of each expert, the padding and the tile map.

    Every block reduces the whole histogram itself, which is cheaper than a
    third kernel for the prefix sums (at most 32 rows for 8192 tokens)."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    sCnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NUM_EXPERTS), 16)
    sStart = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NUM_EXPERTS + 1), 16)
    sTStart = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NUM_EXPERTS + 1), 16)
    sCur = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NUM_EXPERTS), 16)
    sWarp = smem.allocate_tensor(
        cutlass.Int32, cute.make_layout(2 * (NUM_EXPERTS // 32)), 16
    )
    t = bid * RT_TOK + tid
    ev = cute.make_rmem_tensor(cute.make_layout(TOP_K), cutlass.Int32)
    for ja in cutlass.range_constexpr(TOP_K):
        ev[ja] = cutlass.Int32(-1)
    if t < n:
        cute.autovec_copy(mIdsT[t, None], ev)
    # column e of the histogram: the total, and the part of the blocks before this one
    e = tid
    hv = cute.make_rmem_tensor(cute.make_layout(PLACE_ROWS), cutlass.Int32)
    for j1 in cutlass.range_constexpr(PLACE_ROWS):
        hv[j1] = cutlass.Int32(0)
        if j1 < nb:
            hv[j1] = mHist[j1, e]
    tot = cutlass.Int32(0)
    pre = cutlass.Int32(0)
    for j2 in cutlass.range_constexpr(PLACE_ROWS):
        tot = tot + hv[j2]
        if j2 < bid:
            pre = pre + hv[j2]
    for bt in cutlass.range(PLACE_ROWS, nb):
        hx = mHist[bt, e]
        tot = tot + hx
        if bt < bid:
            pre = pre + hx
    # padded rows and tiles per expert, and their exclusive prefix sums
    sCnt[e] = tot
    rows = (tot + (ROW_GRANULE - 1)) // ROW_GRANULE * ROW_GRANULE
    tl = (tot + (BM - 1)) // BM
    lane = tid % 32
    w = tid // 32
    xr = rows
    xt = tl
    for i1 in cutlass.range_constexpr(5):
        yr = cute.arch.shuffle_sync_up(xr, 1 << i1)
        yt = cute.arch.shuffle_sync_up(xt, 1 << i1)
        if lane >= 1 << i1:
            xr = xr + yr
            xt = xt + yt
    if lane == 31:
        sWarp[w] = xr
        sWarp[NUM_EXPERTS // 32 + w] = xt
    cute.arch.sync_threads()
    pr = cutlass.Int32(0)
    pt = cutlass.Int32(0)
    for k2 in cutlass.range_constexpr(NUM_EXPERTS // 32 - 1):
        if k2 < w:
            pr = pr + sWarp[k2]
            pt = pt + sWarp[NUM_EXPERTS // 32 + k2]
    start = pr + xr - rows
    sStart[e] = start
    sTStart[e] = pt + xt - tl
    if e == NUM_EXPERTS - 1:
        sStart[NUM_EXPERTS] = pr + xr
        sTStart[NUM_EXPERTS] = pt + xt
    sCur[e] = start + pre
    cute.arch.sync_threads()
    # place this block's pairs; the order inside an expert changes no value
    for jb in cutlass.range_constexpr(TOP_K):
        if ev[jb] >= 0:
            if ev[jb] < NUM_EXPERTS:
                mSorted[
                    cute.arch.atomic_add(sCur.iterator + ev[jb], cutlass.Int32(1))
                ] = t * TOP_K + jb
    # padding rows are the last rows of an expert's segment
    if e % nb == bid:
        for r in cutlass.range(start + tot, start + rows):
            mSorted[r] = cutlass.Int32(-1)
    # tile map: binary search for the expert of each tile; unused entries are -1
    used_tiles = sTStart[NUM_EXPERTS]
    for tt in cutlass.range(bid * RT_THREADS + tid, max_tiles, nb * RT_THREADS):
        val = cutlass.Int32(-1)
        if tt < used_tiles:
            lo = cutlass.Int32(0)
            for k4 in cutlass.range_constexpr(8):
                if sTStart[lo + (1 << 7 - k4)] <= tt:
                    lo = lo + (1 << 7 - k4)
            jt = tt - sTStart[lo]
            left = sCnt[lo] - jt * BM
            trows = cutlass.Int32(BM)
            if left < BM:
                trows = (left + (ROW_GRANULE - 1)) // ROW_GRANULE * ROW_GRANULE
            val = (
                (sStart[lo] + jt * BM) * TILE_ROW_MULT
                + lo * 4
                + (trows // ROW_GRANULE - 1)
            )
        mTile[tt] = val
        mReady[tt] = cutlass.Int32(0)


@cute.jit
def _copy_a_rows(
    tiled_g2s_a, mX: cute.Tensor, sTok: cute.Tensor, tAcA, tAgDummy, tAsA, k_tile, slot
):
    """Copy this thread's chunks of the gathered x rows of one K tile; padding rows are not copied."""
    for m in cutlass.range_constexpr(cute.size(tAsA, mode=[1])):
        crd = tAcA[(0, 0), m, 0]
        row_tok = sTok[crd[0]]
        if row_tok >= 0:
            src_ptr = mX[row_tok, k_tile * CHUNKS_PER_ROW + crd[1] // 8, None].iterator
            src = cute.make_tensor(src_ptr, tAgDummy[None, m, 0].layout)
            cute.copy(tiled_g2s_a, src, tAsA[None, m, 0, slot])


@cute.jit
def _zero_a_row(sA: cute.Tensor, r: cutlass.Int32):
    """Zero a padding row in every ring stage: it is never copied, but ldmatrix may read it."""
    for st in cutlass.range_constexpr(STAGES):
        for k in cutlass.range_constexpr(BK):
            sA[r, k, st] = cutlass.BFloat16(0.0)


def _m_prefix(t, m: int):
    """The first ``m`` fragments along M of a register fragment (same registers)."""
    shp = t.layout.shape
    return cute.make_tensor(
        t.iterator,
        cute.make_layout((shp[0], m) + tuple(shp[2:]), stride=t.layout.stride),
    )


def _s2r_a(s2r_A, tXsA, tXrA, kb: int, rs, m_frags: int, mma_m: int):
    """ldmatrix of A for the first ``m_frags`` of the warp's ``mma_m`` fragments along M."""
    if m_frags == mma_m:
        cute.copy(s2r_A, tXsA[None, None, kb, rs], tXrA[None, None, kb])
    else:
        for m in range(m_frags):
            cute.copy(s2r_A, tXsA[None, m, kb, rs], tXrA[None, m, kb])


def _mma(tiled_mma, acc, tCrA, tCrB, kb: int, m_frags: int, mma_m: int):
    """mma.sync for the first ``m_frags`` of the warp's ``mma_m`` fragments along M."""
    if m_frags == mma_m:
        cute.gemm(tiled_mma, acc, tCrA[None, None, kb], tCrB[None, None, kb], acc)
    else:
        # the accumulators of the skipped fragment stay 0; its rows are dropped in the epilogue
        c = _m_prefix(acc, m_frags)
        cute.gemm(
            tiled_mma,
            c,
            _m_prefix(tCrA[None, None, kb], m_frags),
            tCrB[None, None, kb],
            c,
        )


@cute.jit
def _fc1_produce(
    mX: cute.Tensor,
    sTok: cute.Tensor,
    tiled_g2s,
    tiled_g2s_a,
    tAcA,
    tAgDummy,
    tAsA,
    tBgBg,
    tBsBg,
    tBgBu,
    tBsBu,
    nk: cutlass.Int32,
    tid: cutlass.Int32,
    a_threads: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
):
    """Load K tile ``nk`` into its ring stage as one cp.async group (empty past the last tile)."""
    if nk < FC1_K_TILES:
        ws = nk % STAGES
        if cutlass.const_expr(a_threads == num_threads):  # noqa: SIM114 (compile-time branch; the elif is a runtime check)
            _copy_a_rows(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, nk, ws)
        elif tid < a_threads:
            _copy_a_rows(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, nk, ws)
        cute.copy(tiled_g2s, tBgBg[None, None, None, nk], tBsBg[None, None, None, ws])
        cute.copy(tiled_g2s, tBgBu[None, None, None, nk], tBsBu[None, None, None, ws])
    cute.arch.cp_async_commit_group()


@cute.jit
def _fc1_step(
    mX: cute.Tensor,
    sTok: cute.Tensor,
    tiled_g2s,
    tiled_g2s_a,
    tAcA,
    tAgDummy,
    tAsA,
    tBgBg,
    tBsBg,
    tBgBu,
    tBsBu,
    kt: cutlass.Int32,
    tid: cutlass.Int32,
    tiled_mma,
    s2r_A,
    s2r_B,
    tXsA,
    tXrA,
    tXsBg,
    tXrBg,
    tXsBu,
    tXrBu,
    tCrA,
    tCrBg,
    tCrBu,
    accG: cute.Tensor,
    accU: cute.Tensor,
    a_threads: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    m_frags: cutlass.Constexpr,
    mma_m: cutlass.Constexpr,
):
    """K tile ``kt`` of FC1: compute with it and load the tile two steps ahead.

    ``m_frags < mma_m`` for the warps whose last 16 rows are all padding: they
    issue no ldmatrix and no mma.sync for them, but still load."""
    rs = kt % STAGES
    nk = kt + (STAGES - 1)
    if cutlass.const_expr(m_frags > 0):
        _s2r_a(s2r_A, tXsA, tXrA, 0, rs, m_frags, mma_m)
        cute.copy(s2r_B, tXsBg[None, None, 0, rs], tXrBg[None, None, 0])
        cute.copy(s2r_B, tXsBu[None, None, 0, rs], tXrBu[None, None, 0])
        _mma(tiled_mma, accG, tCrA, tCrBg, 0, m_frags, mma_m)
        _mma(tiled_mma, accU, tCrA, tCrBu, 0, m_frags, mma_m)
        _s2r_a(s2r_A, tXsA, tXrA, 1, rs, m_frags, mma_m)
        cute.copy(s2r_B, tXsBg[None, None, 1, rs], tXrBg[None, None, 1])
        cute.copy(s2r_B, tXsBu[None, None, 1, rs], tXrBu[None, None, 1])
    _fc1_produce(
        mX,
        sTok,
        tiled_g2s,
        tiled_g2s_a,
        tAcA,
        tAgDummy,
        tAsA,
        tBgBg,
        tBsBg,
        tBgBu,
        tBsBu,
        nk,
        tid,
        a_threads,
        num_threads,
    )
    if cutlass.const_expr(m_frags > 0):
        _mma(tiled_mma, accG, tCrA, tCrBg, 1, m_frags, mma_m)
        _mma(tiled_mma, accU, tCrA, tCrBu, 1, m_frags, mma_m)


@cute.jit
def _fc1_tile(
    mX: cute.Tensor,
    mW1: cute.Tensor,
    mSorted: cute.Tensor,
    mInter: cute.Tensor,
    sA128: cute.Tensor,
    sBg: cute.Tensor,
    sBu: cute.Tensor,
    sTok: cute.Tensor,
    sFlag: cute.Tensor,
    e: cutlass.Int32,
    row0: cutlass.Int32,
    bn: cutlass.Int32,
    tid: cutlass.Int32,
    bm_rows: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    warps_m: cutlass.Constexpr,
    warps_n: cutlass.Constexpr,
    m_major: cutlass.Constexpr,
):
    """One FC1 tile: rows [row0, row0 + bm_rows) of expert ``e``, gate and up columns
    [64 bn, 64 bn + 64). Smaller tiles use the first rows of the 128-row ring."""
    sA = cute.make_tensor(sA128.iterator, _smem_layout(bm_rows))
    # token of each row; -1 marks padding
    pad_tok = -1
    if cutlass.const_expr(num_threads == bm_rows):  # noqa: SIM114 (compile-time branch; the elif is a runtime check)
        p = mSorted[row0 + tid]
        tok = cutlass.Int32(pad_tok)
        if p >= 0:
            tok = p // TOP_K
        sTok[tid] = tok
        if p < 0:
            _zero_a_row(sA, tid)
    elif tid < bm_rows:
        p = mSorted[row0 + tid]
        tok = cutlass.Int32(pad_tok)
        if p >= 0:
            tok = p // TOP_K
        sTok[tid] = tok
        if p < 0:
            _zero_a_row(sA, tid)
    # are the last 16 rows all padding?
    if tid == bm_rows - 16:
        f = cutlass.Int32(0)
        if mSorted[row0 + bm_rows - 16] < 0:
            f = cutlass.Int32(1)
        sFlag[0] = f
    cute.arch.sync_threads()
    tiled_g2s = _g2s_tiled_copy(num_threads)
    thr_g2s = tiled_g2s.get_slice(tid)
    a_threads = _a_copy_threads(bm_rows, num_threads)
    tiled_g2s_a = _g2s_tiled_copy(a_threads)
    thr_g2s_a = tiled_g2s_a.get_slice(tid)
    tAsA = thr_g2s_a.partition_D(sA)
    tAcA = thr_g2s_a.partition_S(cute.make_identity_tensor((bm_rows, BK)))
    gDummy = cute.make_tensor(
        mX.iterator, cute.make_layout((bm_rows, BK), stride=(0, 1))
    )
    tAgDummy = thr_g2s_a.partition_S(gDummy)
    gBg, gBu = _fc1_b_tiles(mW1, e, bn)
    tBgBg = thr_g2s.partition_S(gBg)
    tBsBg = thr_g2s.partition_D(sBg)
    tBgBu = thr_g2s.partition_S(gBu)
    tBsBu = thr_g2s.partition_D(sBu)
    tiled_mma = _tiled_mma((warps_m, warps_n), m_major)
    thr_mma = tiled_mma.get_slice(tid)
    mIt = cute.make_tensor(
        mInter[row0, None].iterator,
        cute.make_layout((bm_rows, INTER), stride=(INTER, 1)),
    )
    gI = cute.local_tile(mIt, (bm_rows, HALF_N), (0, bn))
    tCgI = thr_mma.partition_C(gI)
    tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA[None, None, 0]))
    tCrBg = tiled_mma.make_fragment_B(thr_mma.partition_B(sBg[None, None, 0]))
    tCrBu = tiled_mma.make_fragment_B(thr_mma.partition_B(sBu[None, None, 0]))
    accG = tiled_mma.make_fragment_C(tCgI)
    accU = tiled_mma.make_fragment_C(tCgI)
    accG.fill(0.0)
    accU.fill(0.0)
    s2r_A = cute.make_tiled_copy_A(_ldmatrix_atom(), tiled_mma)
    s2r_B = cute.make_tiled_copy_B(_ldmatrix_atom(), tiled_mma)
    thr_s2r_A = s2r_A.get_slice(tid)
    thr_s2r_B = s2r_B.get_slice(tid)
    tXsA = thr_s2r_A.partition_S(sA)
    tXrA = thr_s2r_A.retile(tCrA)
    tXsBg = thr_s2r_B.partition_S(sBg)
    tXrBg = thr_s2r_B.retile(tCrBg)
    tXsBu = thr_s2r_B.partition_S(sBu)
    tXrBu = thr_s2r_B.retile(tCrBu)
    # fill all stages but one before the loop
    for s in cutlass.range_constexpr(STAGES - 1):
        if cutlass.const_expr(a_threads == num_threads):  # noqa: SIM114 (compile-time branch; the elif is a runtime check)
            _copy_a_rows(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, s, s)
        elif tid < a_threads:
            _copy_a_rows(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, s, s)
        cute.copy(tiled_g2s, tBgBg[None, None, None, s], tBsBg[None, None, None, s])
        cute.copy(tiled_g2s, tBgBu[None, None, None, s], tBsBu[None, None, None, s])
        cute.arch.cp_async_commit_group()
    # the last grid row of warps skips its last fragment when that holds only padding
    mma_m = bm_rows // (16 * warps_m)
    skip = cutlass.Int32(0)
    if cutlass.const_expr(m_major):
        wrow = tid // 32 // warps_n
    else:
        wrow = tid // 32 % warps_m
    if wrow == warps_m - 1:
        skip = sFlag[0]
    skip = cute.arch.make_warp_uniform(skip)
    for kt in cutlass.range(FC1_K_TILES):
        # this stage's copies have landed, and every thread has read the previous stage
        # (one barrier for the whole block, so it comes before the branch on ``skip``)
        cute.arch.cp_async_wait_group(1)
        cute.arch.sync_threads()
        if skip != 0:
            _fc1_step(
                mX,
                sTok,
                tiled_g2s,
                tiled_g2s_a,
                tAcA,
                tAgDummy,
                tAsA,
                tBgBg,
                tBsBg,
                tBgBu,
                tBsBu,
                kt,
                tid,
                tiled_mma,
                s2r_A,
                s2r_B,
                tXsA,
                tXrA,
                tXsBg,
                tXrBg,
                tXsBu,
                tXrBu,
                tCrA,
                tCrBg,
                tCrBu,
                accG,
                accU,
                a_threads,
                num_threads,
                mma_m - 1,
                mma_m,
            )
        else:
            _fc1_step(
                mX,
                sTok,
                tiled_g2s,
                tiled_g2s_a,
                tAcA,
                tAgDummy,
                tAsA,
                tBgBg,
                tBsBg,
                tBgBu,
                tBsBu,
                kt,
                tid,
                tiled_mma,
                s2r_A,
                s2r_B,
                tXsA,
                tXrA,
                tXsBg,
                tXrBg,
                tXsBu,
                tXrBu,
                tCrA,
                tCrBg,
                tCrBu,
                accG,
                accU,
                a_threads,
                num_threads,
                mma_m,
                mma_m,
            )
    # silu(gate) * up, rounded once to BF16
    g = accG.load()
    u = accU.load()
    act = g / (1.0 + cute.math.exp(-g)) * u
    tCrO = cute.make_rmem_tensor(accG.layout, cutlass.BFloat16)
    tCrO.store(act.to(cutlass.BFloat16))
    cute.autovec_copy(tCrO, tCgI)


@cute.kernel
def fc1_kernel(
    mX: cute.Tensor,
    mW1: cute.Tensor,
    mSorted: cute.Tensor,
    mTile: cute.Tensor,
    mInter: cute.Tensor,
    mReady: cute.Tensor,
    num_threads: cutlass.Constexpr,
    warps_m: cutlass.Constexpr,
    warps_n: cutlass.Constexpr,
    s_warps_m: cutlass.Constexpr,
    s_warps_n: cutlass.Constexpr,
):
    """FC1; blockIdx = (tile, N tile). Blocks beyond the used tiles return."""
    tid, _, _ = cute.arch.thread_idx()
    bm, bn, _ = cute.arch.block_idx()
    # FC2 may launch once every FC1 block has reached this point, so a waiting FC2 block
    # can never keep an FC1 block off the GPU
    cute.arch.griddepcontrol_launch_dependents()
    tile = mTile[bm]
    if tile >= 0:
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BM), 128)
        sBg = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(HALF_N), 128)
        sBu = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(HALF_N), 128)
        sTok = smem.allocate_tensor(cutlass.Int32, cute.make_layout(BM), 16)
        sFlag = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4), 16)
        row0 = tile // TILE_ROW_MULT
        e = tile // 4 % NUM_EXPERTS
        code = tile % 4
        if code == 3:
            if mSorted[row0 + BM - 16] < 0:
                _fc1_tile(
                    mX,
                    mW1,
                    mSorted,
                    mInter,
                    sA,
                    sBg,
                    sBu,
                    sTok,
                    sFlag,
                    e,
                    row0,
                    bn,
                    tid,
                    BM,
                    num_threads,
                    s_warps_m,
                    s_warps_n,
                    True,
                )
            else:
                _fc1_tile(
                    mX,
                    mW1,
                    mSorted,
                    mInter,
                    sA,
                    sBg,
                    sBu,
                    sTok,
                    sFlag,
                    e,
                    row0,
                    bn,
                    tid,
                    BM,
                    num_threads,
                    warps_m,
                    warps_n,
                    False,
                )
        elif code == 0:
            _fc1_tile(
                mX,
                mW1,
                mSorted,
                mInter,
                sA,
                sBg,
                sBu,
                sTok,
                sFlag,
                e,
                row0,
                bn,
                tid,
                ROW_GRANULE,
                num_threads,
                s_warps_m,
                s_warps_n,
                True,
            )
        elif code == 1:
            _fc1_tile(
                mX,
                mW1,
                mSorted,
                mInter,
                sA,
                sBg,
                sBu,
                sTok,
                sFlag,
                e,
                row0,
                bn,
                tid,
                2 * ROW_GRANULE,
                num_threads,
                s_warps_m,
                s_warps_n,
                True,
            )
        else:
            _fc1_tile(
                mX,
                mW1,
                mSorted,
                mInter,
                sA,
                sBg,
                sBu,
                sTok,
                sFlag,
                e,
                row0,
                bn,
                tid,
                3 * ROW_GRANULE,
                num_threads,
                s_warps_m,
                s_warps_n,
                True,
            )
        # publish the tile: all stores, then one release by thread 0
        cute.arch.sync_threads()
        if tid == 0:
            _red_release_add(mReady.iterator + bm, 1)


@cute.jit
def _fc2_copy_a_rows_pred(
    tiled_g2s_a, tAgA, tAsA, tAcA, sPair: cute.Tensor, k_tile, slot
):
    """Copy this thread's chunks of the intermediate rows of one K tile, except padding rows."""
    for m in cutlass.range_constexpr(cute.size(tAsA, mode=[1])):
        if sPair[tAcA[(0, 0), m, 0][0]] >= 0:
            cute.copy(
                tiled_g2s_a, tAgA[None, m, None, k_tile], tAsA[None, m, None, slot]
            )


@cute.jit
def _fc2_copy_a(
    tiled_g2s_a,
    tAgA,
    tAsA,
    tAcA,
    sPair,
    k_tile,
    slot,
    tid: cutlass.Int32,
    a_threads: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
):
    """``_fc2_copy_a_rows_pred`` on the threads that copy A."""
    if cutlass.const_expr(a_threads == num_threads):  # noqa: SIM114 (compile-time branch; the elif is a runtime check)
        _fc2_copy_a_rows_pred(tiled_g2s_a, tAgA, tAsA, tAcA, sPair, k_tile, slot)
    elif tid < a_threads:
        _fc2_copy_a_rows_pred(tiled_g2s_a, tAgA, tAsA, tAcA, sPair, k_tile, slot)


@cute.jit
def _fc2_produce(
    tiled_g2s,
    tiled_g2s_a,
    tAgA,
    tAsA,
    tAcA,
    sPair,
    tBgB,
    tBsB,
    nk: cutlass.Int32,
    tid: cutlass.Int32,
    a_threads: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
):
    """Load K tile ``nk`` into its ring stage as one cp.async group (empty past the last tile)."""
    if nk < FC2_K_TILES:
        ws = nk % STAGES
        _fc2_copy_a(
            tiled_g2s_a, tAgA, tAsA, tAcA, sPair, nk, ws, tid, a_threads, num_threads
        )
        cute.copy(tiled_g2s, tBgB[None, None, None, nk], tBsB[None, None, None, ws])
    cute.arch.cp_async_commit_group()


@cute.jit
def _fc2_step(
    tiled_g2s,
    tiled_g2s_a,
    tAgA,
    tAsA,
    tAcA,
    sPair,
    tBgB,
    tBsB,
    kt: cutlass.Int32,
    tid: cutlass.Int32,
    tiled_mma,
    s2r_A,
    s2r_B,
    tXsA,
    tXrA,
    tXsB,
    tXrB,
    tCrA,
    tCrB,
    acc: cute.Tensor,
    a_threads: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    m_frags: cutlass.Constexpr,
    mma_m: cutlass.Constexpr,
):
    """K tile ``kt`` of FC2; as ``_fc1_step``."""
    rs = kt % STAGES
    nk = kt + (STAGES - 1)
    if cutlass.const_expr(m_frags > 0):
        _s2r_a(s2r_A, tXsA, tXrA, 0, rs, m_frags, mma_m)
        cute.copy(s2r_B, tXsB[None, None, 0, rs], tXrB[None, None, 0])
        _mma(tiled_mma, acc, tCrA, tCrB, 0, m_frags, mma_m)
        _s2r_a(s2r_A, tXsA, tXrA, 1, rs, m_frags, mma_m)
        cute.copy(s2r_B, tXsB[None, None, 1, rs], tXrB[None, None, 1])
    _fc2_produce(
        tiled_g2s,
        tiled_g2s_a,
        tAgA,
        tAsA,
        tAcA,
        sPair,
        tBgB,
        tBsB,
        nk,
        tid,
        a_threads,
        num_threads,
    )
    if cutlass.const_expr(m_frags > 0):
        _mma(tiled_mma, acc, tCrA, tCrB, 1, m_frags, mma_m)


@cute.jit
def _last_arriver_sum(
    mSlotV: cute.Tensor,
    mOutV: cute.Tensor,
    mTw: cute.Tensor,
    mIds: cute.Tensor,
    mCnt: cute.Tensor,
    sPair: cute.Tensor,
    sNum: cute.Tensor,
    bn: cutlass.Int32,
    tid: cutlass.Int32,
    bm_rows: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
):
    """Finalize: sum the tokens whose slots are now all written for N tile ``bn``.

    Every block publishes its rows and then counts them per token. The block
    whose increment completes a token sums the slots, which are still in L2."""
    pr = cutlass.Int32(-1)
    if tid < bm_rows:
        pr = sPair[tid]
    if tid == 0:
        sNum[0] = cutlass.Int32(0)
    # release: the slot rows are visible before any arrival is counted
    cute.arch.fence_acq_rel_gpu()
    cute.arch.sync_threads()
    # arrive: the increment that returns TOP_K - 1 is the token's last slot
    if pr >= 0:
        tok = pr // TOP_K
        old = cute.arch.atomic_add(
            mCnt.iterator + tok * FC2_N_TILES + bn,
            cutlass.Int32(1),
            sem="relaxed",
            scope="gpu",
        )
        if old == TOP_K - 1:
            pos = cute.arch.atomic_add(sNum.iterator, cutlass.Int32(1))
            sPair[pos] = tok
    cute.arch.fence_acq_rel_gpu()
    cute.arch.sync_threads()
    # sum: 16 threads per token row, 8 columns each
    nl = sNum[0]
    c = tid % SUM_THREADS_PER_ROW
    chunk = bn * SUM_THREADS_PER_ROW + c
    for j in cutlass.range(
        tid // SUM_THREADS_PER_ROW, nl, num_threads // SUM_THREADS_PER_ROW
    ):
        t = sPair[j]
        vals = cute.make_rmem_tensor(
            cute.make_layout((TOP_K, 8), stride=(8, 1)), cutlass.BFloat16
        )
        for k in cutlass.range_constexpr(TOP_K):
            cute.autovec_copy(mSlotV[t * TOP_K + k, chunk, None], vals[k, None])
        res = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
        for h in cutlass.range_constexpr(8):
            acc = cutlass.Float32(0.0)
            for k in cutlass.range_constexpr(TOP_K):
                ek = mIds[t * TOP_K + k]
                if ek >= 0:
                    if ek < NUM_EXPERTS:
                        acc = acc + mTw[t, k] * vals[k, h].to(cutlass.Float32)
            res[h] = acc.to(cutlass.BFloat16)
        cute.autovec_copy(res, mOutV[t, chunk, None])
    cute.arch.sync_threads()
    # the slot rows are dead now: drop their L2 lines
    for q in cutlass.range(tid, nl * (2 * TOP_K), num_threads):
        t = sPair[q // (2 * TOP_K)]
        r = q % (2 * TOP_K)
        _discard_l2_line(
            mSlotV[
                t * TOP_K + r // 2, bn * SUM_THREADS_PER_ROW + r % 2 * 8, None
            ].iterator
        )


@cute.jit
def _fc2_tile(
    mInter: cute.Tensor,
    mW2: cute.Tensor,
    mSorted: cute.Tensor,
    mSlotW: cute.Tensor,
    mSlotV: cute.Tensor,
    mOutV: cute.Tensor,
    mTw: cute.Tensor,
    mIds: cute.Tensor,
    mCnt: cute.Tensor,
    sA128: cute.Tensor,
    sB: cute.Tensor,
    sPair: cute.Tensor,
    sNum: cute.Tensor,
    e: cutlass.Int32,
    row0: cutlass.Int32,
    bn: cutlass.Int32,
    tid: cutlass.Int32,
    bm_rows: cutlass.Constexpr,
    num_threads: cutlass.Constexpr,
    warps_m: cutlass.Constexpr,
    warps_n: cutlass.Constexpr,
    mReady: cute.Tensor,
    bm: cutlass.Int32,
    m_major: cutlass.Constexpr,
):
    """One FC2 tile: rows [row0, row0 + bm_rows) of expert ``e``, output columns [128 bn, 128 bn + 128)."""
    sA = cute.make_tensor(sA128.iterator, _smem_layout(bm_rows))
    if cutlass.const_expr(num_threads == bm_rows):  # noqa: SIM114 (compile-time branch; the elif is a runtime check)
        pp = mSorted[row0 + tid]
        sPair[tid] = pp
        if pp < 0:
            _zero_a_row(sA, tid)
    elif tid < bm_rows:
        pp = mSorted[row0 + tid]
        sPair[tid] = pp
        if pp < 0:
            _zero_a_row(sA, tid)
    if tid == 0:
        _spin_until_ge(mReady.iterator + bm, FC1_N_TILES, FC2_SPIN_NS)
    cute.arch.sync_threads()
    tiled_g2s = _g2s_tiled_copy(num_threads)
    thr_g2s = tiled_g2s.get_slice(tid)
    a_threads = _a_copy_threads(bm_rows, num_threads)
    tiled_g2s_a = _g2s_tiled_copy(a_threads)
    thr_g2s_a = tiled_g2s_a.get_slice(tid)
    mIt = cute.make_tensor(
        mInter[row0, None].iterator,
        cute.make_layout((bm_rows, INTER), stride=(INTER, 1)),
    )
    gA = cute.local_tile(mIt, (bm_rows, BK), (0, None))
    gB = _fc2_b_tile(mW2, e, bn)
    tAgA = thr_g2s_a.partition_S(gA)
    tAsA = thr_g2s_a.partition_D(sA)
    tAcA = thr_g2s_a.partition_S(cute.make_identity_tensor((bm_rows, BK)))
    tBgB = thr_g2s.partition_S(gB)
    tBsB = thr_g2s.partition_D(sB)
    tiled_mma = _tiled_mma((warps_m, warps_n), m_major)
    thr_mma = tiled_mma.get_slice(tid)
    cC = cute.make_identity_tensor((bm_rows, BN))
    tCcC = thr_mma.partition_C(cC)
    tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA[None, None, 0]))
    tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB[None, None, 0]))
    acc = tiled_mma.make_fragment_C(tCcC.shape)
    acc.fill(0.0)
    s2r_A = cute.make_tiled_copy_A(_ldmatrix_atom(), tiled_mma)
    s2r_B = cute.make_tiled_copy_B(_ldmatrix_atom(), tiled_mma)
    thr_s2r_A = s2r_A.get_slice(tid)
    thr_s2r_B = s2r_B.get_slice(tid)
    tXsA = thr_s2r_A.partition_S(sA)
    tXrA = thr_s2r_A.retile(tCrA)
    tXsB = thr_s2r_B.partition_S(sB)
    tXrB = thr_s2r_B.retile(tCrB)
    for s in cutlass.range_constexpr(STAGES - 1):
        _fc2_copy_a(
            tiled_g2s_a, tAgA, tAsA, tAcA, sPair, s, s, tid, a_threads, num_threads
        )
        cute.copy(tiled_g2s, tBgB[None, None, None, s], tBsB[None, None, None, s])
        cute.arch.cp_async_commit_group()
    # as in FC1: skip a last fragment that holds only padding
    mma_m = bm_rows // (16 * warps_m)
    skip = cutlass.Int32(0)
    if cutlass.const_expr(m_major):
        wrow = tid // 32 // warps_n
    else:
        wrow = tid // 32 % warps_m
    if wrow == warps_m - 1:
        if sPair[bm_rows - 16] < 0:
            skip = cutlass.Int32(1)
    skip = cute.arch.make_warp_uniform(skip)
    for kt in cutlass.range(FC2_K_TILES):
        # this stage's copies have landed, and every thread has read the previous stage
        cute.arch.cp_async_wait_group(1)
        cute.arch.sync_threads()
        if skip != 0:
            _fc2_step(
                tiled_g2s,
                tiled_g2s_a,
                tAgA,
                tAsA,
                tAcA,
                sPair,
                tBgB,
                tBsB,
                kt,
                tid,
                tiled_mma,
                s2r_A,
                s2r_B,
                tXsA,
                tXrA,
                tXsB,
                tXrB,
                tCrA,
                tCrB,
                acc,
                a_threads,
                num_threads,
                mma_m - 1,
                mma_m,
            )
        else:
            _fc2_step(
                tiled_g2s,
                tiled_g2s_a,
                tAgA,
                tAsA,
                tAcA,
                sPair,
                tBgB,
                tBsB,
                kt,
                tid,
                tiled_mma,
                s2r_A,
                s2r_B,
                tXsA,
                tXrA,
                tXsB,
                tXrB,
                tCrA,
                tCrB,
                acc,
                a_threads,
                num_threads,
                mma_m,
                mma_m,
            )
    # two neighboring BF16 columns are stored as one 32-bit word
    accB = cute.make_rmem_tensor(acc.layout, cutlass.BFloat16)
    accB.store(acc.load().to(cutlass.BFloat16))
    accW = cute.recast_tensor(accB, cutlass.Int32)
    for j in cutlass.range_constexpr(cute.size(accW)):
        crd = tCcC[2 * j]
        pr = sPair[crd[0]]
        if pr >= 0:
            mSlotW[pr, bn * (BN // 2) + crd[1] // 2] = accW[j]
    _last_arriver_sum(
        mSlotV, mOutV, mTw, mIds, mCnt, sPair, sNum, bn, tid, bm_rows, num_threads
    )


@cute.kernel
def fc2_kernel(
    mInter: cute.Tensor,
    mW2: cute.Tensor,
    mSorted: cute.Tensor,
    mTile: cute.Tensor,
    mSlotW: cute.Tensor,
    mSlotV: cute.Tensor,
    mOutV: cute.Tensor,
    mTw: cute.Tensor,
    mIds: cute.Tensor,
    mCnt: cute.Tensor,
    mReady: cute.Tensor,
    num_threads: cutlass.Constexpr,
    warps_m: cutlass.Constexpr,
    warps_n: cutlass.Constexpr,
    s_warps_m: cutlass.Constexpr,
    s_warps_n: cutlass.Constexpr,
):
    """FC2 and finalize; blockIdx = (tile, N tile). Blocks beyond the used tiles return."""
    tid, _, _ = cute.arch.thread_idx()
    bm, bn, _ = cute.arch.block_idx()
    tile = mTile[bm]
    if tile >= 0:
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BM), 128)
        sB = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BN), 128)
        sPair = smem.allocate_tensor(cutlass.Int32, cute.make_layout(BM), 16)
        sNum = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4), 16)
        row0 = tile // TILE_ROW_MULT
        e = tile // 4 % NUM_EXPERTS
        code = tile % 4
        if code == 3:
            if mSorted[row0 + BM - 16] < 0:
                _fc2_tile(
                    mInter,
                    mW2,
                    mSorted,
                    mSlotW,
                    mSlotV,
                    mOutV,
                    mTw,
                    mIds,
                    mCnt,
                    sA,
                    sB,
                    sPair,
                    sNum,
                    e,
                    row0,
                    bn,
                    tid,
                    BM,
                    num_threads,
                    s_warps_m,
                    s_warps_n,
                    mReady,
                    bm,
                    True,
                )
            else:
                _fc2_tile(
                    mInter,
                    mW2,
                    mSorted,
                    mSlotW,
                    mSlotV,
                    mOutV,
                    mTw,
                    mIds,
                    mCnt,
                    sA,
                    sB,
                    sPair,
                    sNum,
                    e,
                    row0,
                    bn,
                    tid,
                    BM,
                    num_threads,
                    warps_m,
                    warps_n,
                    mReady,
                    bm,
                    False,
                )
        elif code == 0:
            _fc2_tile(
                mInter,
                mW2,
                mSorted,
                mSlotW,
                mSlotV,
                mOutV,
                mTw,
                mIds,
                mCnt,
                sA,
                sB,
                sPair,
                sNum,
                e,
                row0,
                bn,
                tid,
                ROW_GRANULE,
                num_threads,
                s_warps_m,
                s_warps_n,
                mReady,
                bm,
                True,
            )
        elif code == 1:
            _fc2_tile(
                mInter,
                mW2,
                mSorted,
                mSlotW,
                mSlotV,
                mOutV,
                mTw,
                mIds,
                mCnt,
                sA,
                sB,
                sPair,
                sNum,
                e,
                row0,
                bn,
                tid,
                2 * ROW_GRANULE,
                num_threads,
                s_warps_m,
                s_warps_n,
                mReady,
                bm,
                True,
            )
        else:
            _fc2_tile(
                mInter,
                mW2,
                mSorted,
                mSlotW,
                mSlotV,
                mOutV,
                mTw,
                mIds,
                mCnt,
                sA,
                sB,
                sPair,
                sNum,
                e,
                row0,
                bn,
                tid,
                3 * ROW_GRANULE,
                num_threads,
                s_warps_m,
                s_warps_n,
                mReady,
                bm,
                True,
            )


def _launch_route(
    mIdsT, mHist, mSorted, mTile, mReady, mCnt, mOutV, n, nb, max_tiles, stream
):
    """Launch the two routing kernels."""
    route_hist_kernel(mIdsT, mHist, mCnt, mOutV, n).launch(
        grid=[nb, 1, 1],
        block=[RT_THREADS, 1, 1],
        smem=NUM_EXPERTS * 4 + 128,
        stream=stream,
    )
    route_place_kernel(mIdsT, mHist, mSorted, mTile, mReady, n, nb, max_tiles).launch(
        grid=[nb, 1, 1], block=[RT_THREADS, 1, 1], smem=PLACE_SMEM_BYTES, stream=stream
    )


@cute.jit
def moe_forward(
    x_ptr: cute.Pointer,
    w1_ptr: cute.Pointer,
    w2_ptr: cute.Pointer,
    tw_ptr: cute.Pointer,
    ids_ptr: cute.Pointer,
    out_ptr: cute.Pointer,
    sorted_ptr: cute.Pointer,
    tile_ptr: cute.Pointer,
    inter_ptr: cute.Pointer,
    slot_ptr: cute.Pointer,
    slot32_ptr: cute.Pointer,
    cnt_ptr: cute.Pointer,
    hist_ptr: cute.Pointer,
    ready_ptr: cute.Pointer,
    n: cutlass.Int32,
    max_tiles: cutlass.Int32,
    stream: cuda.CUstream,
):
    """Launch the four kernels on ``stream``.

    Compiled once per device: ``n`` and ``max_tiles`` are runtime arguments. The
    scratch buffers hold no state between calls (every call initializes what it
    reads), so a captured CUDA graph can be replayed with new inputs."""
    cap = max_tiles * BM
    mIds = cute.make_tensor(ids_ptr, cute.make_layout(n * TOP_K))
    mTw = cute.make_tensor(tw_ptr, cute.make_layout((n, TOP_K), stride=(TOP_K, 1)))
    mX = cute.make_tensor(
        x_ptr, cute.make_layout((n, HIDDEN // 8, 8), stride=(HIDDEN, 8, 1))
    )
    mW1 = _w1_tensor(w1_ptr)
    mW2 = _w2_tensor(w2_ptr)
    mSorted = cute.make_tensor(sorted_ptr, cute.make_layout(cap))
    mTile = cute.make_tensor(tile_ptr, cute.make_layout(max_tiles))
    mReady = cute.make_tensor(ready_ptr, cute.make_layout(max_tiles))
    mInter = cute.make_tensor(
        inter_ptr, cute.make_layout((cap, INTER), stride=(INTER, 1))
    )
    mSlotW = cute.make_tensor(
        slot32_ptr, cute.make_layout((n * TOP_K, HIDDEN // 2), stride=(HIDDEN // 2, 1))
    )
    mSlotV = cute.make_tensor(
        slot_ptr, cute.make_layout((n * TOP_K, HIDDEN // 8, 8), stride=(HIDDEN, 8, 1))
    )
    mOutV = cute.make_tensor(
        out_ptr, cute.make_layout((n, HIDDEN // 8, 8), stride=(HIDDEN, 8, 1))
    )
    mCnt = cute.make_tensor(
        cnt_ptr, cute.make_layout((n, FC2_N_TILES), stride=(FC2_N_TILES, 1))
    )
    nb = (n + RT_TOK - 1) // RT_TOK
    mIdsT = cute.make_tensor(ids_ptr, cute.make_layout((n, TOP_K), stride=(TOP_K, 1)))
    mHist = cute.make_tensor(
        hist_ptr, cute.make_layout((nb, NUM_EXPERTS), stride=(NUM_EXPERTS, 1))
    )
    _launch_route(
        mIdsT, mHist, mSorted, mTile, mReady, mCnt, mOutV, n, nb, max_tiles, stream
    )
    fc1_grid = [max_tiles, FC1_N_TILES, 1]
    fc1_kernel(
        mX,
        mW1,
        mSorted,
        mTile,
        mInter,
        mReady,
        FC1_THREADS,
        FC1_WARPS[0],
        FC1_WARPS[1],
        FC1_SMALL_WARPS[0],
        FC1_SMALL_WARPS[1],
    ).launch(
        grid=fc1_grid,
        block=[FC1_THREADS, 1, 1],
        smem=GEMM_SMEM_BYTES,
        stream=stream,
        min_blocks_per_mp=FC1_MIN_BLOCKS,
    )
    fc2_kernel(
        mInter,
        mW2,
        mSorted,
        mTile,
        mSlotW,
        mSlotV,
        mOutV,
        mTw,
        mIds,
        mCnt,
        mReady,
        FC2_THREADS,
        FC2_WARPS[0],
        FC2_WARPS[1],
        FC2_SMALL_WARPS[0],
        FC2_SMALL_WARPS[1],
    ).launch(
        grid=[max_tiles, FC2_N_TILES, 1],
        block=[FC2_THREADS, 1, 1],
        smem=GEMM_SMEM_BYTES,
        stream=stream,
        min_blocks_per_mp=FC2_MIN_BLOCKS,
        use_pdl=True,
    )


# ---------------------------------------------------------------------------
# Host side: workspace, compilation and the call
# ---------------------------------------------------------------------------

# One compiled function launches the four kernels.
NUM_PROGRAMS = 1

# Compiled launch sequence by device index (a runtime argument carries the token
# count). Below it is the on-disk cache of ``flashinfer/jit/cute_dsl_core.py``.
_PROGRAMS: Dict[int, Callable[..., Any]] = {}
_COMPILE_LOCK = threading.Lock()

# The pointer arguments of ``moe_forward``, in order, with their element types: the
# call's own tensors, then the workspace (``slot`` once more as 32-bit words).
_CALL_ARGS = (
    ("x", cutlass.BFloat16),
    ("w1", cutlass.BFloat16),
    ("w2", cutlass.BFloat16),
    ("topk_weights", cutlass.Float32),
    ("topk_ids", cutlass.Int32),
    ("out", cutlass.BFloat16),
)
_WORKSPACE_ARGS = (
    ("sorted", cutlass.Int32),
    ("tile", cutlass.Int32),
    ("inter", cutlass.BFloat16),
    ("slot", cutlass.BFloat16),
    ("slot", cutlass.Int32),
    ("count", cutlass.Int32),
    ("hist", cutlass.Int32),
    ("ready", cutlass.Int32),
)


def num_tiles(num_tokens: int) -> int:
    """The most M tiles a batch can need: the full ones, and one partial per expert."""
    return (TOP_K * num_tokens + BM - 1) // BM + NUM_EXPERTS


def workspace_shapes(
    num_tokens: int,
) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
    """Shape and dtype of every scratch buffer for a batch of ``num_tokens``."""
    tiles = num_tiles(num_tokens)
    return {
        "sorted": ((tiles * BM,), torch.int32),
        "tile": ((tiles,), torch.int32),
        "inter": ((tiles * BM, INTER), torch.bfloat16),
        "slot": ((num_tokens * TOP_K, HIDDEN), torch.bfloat16),
        "count": ((num_tokens, FC2_N_TILES), torch.int32),
        "hist": (((num_tokens + RT_TOK - 1) // RT_TOK, NUM_EXPERTS), torch.int32),
        "ready": ((tiles,), torch.int32),
    }


def workspace_bytes(num_tokens: int) -> int:
    """Bytes of scratch memory one call of ``num_tokens`` allocates."""
    total = 0
    for shape, dtype in workspace_shapes(num_tokens).values():
        count = dtype.itemsize
        for size in shape:
            count *= size
        total += count
    return total


def _stream(device: torch.device) -> Any:
    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


def compile_kernels(device: torch.device) -> None:
    """Compile the launch sequence for ``device``, or load it from the on-disk cache
    (idempotent, thread-safe).

    Never call this under CUDA-graph capture: it loads a module and allocates.
    """
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index in _PROGRAMS:
        return
    with _COMPILE_LOCK:
        if index in _PROGRAMS:
            return
        dev = torch.device("cuda", index)
        with torch.cuda.device(dev):
            # The compiled function takes raw addresses; compilation uses only the
            # pointer types, so any device address serves.
            anchor = torch.empty(ALIGNMENT, dtype=torch.uint8, device=dev)
            pointers = [
                make_ptr(
                    dtype,
                    anchor.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=ALIGNMENT,
                )
                for _, dtype in _CALL_ARGS + _WORKSPACE_ARGS
            ]
            _PROGRAMS[index] = build_and_load_cute_dsl_kernel(
                "bf16_moe_prefill",
                "moe_forward",
                lambda: cute.compile(
                    moe_forward,
                    *pointers,
                    1,
                    num_tiles(1),
                    _stream(dev),
                    options="--enable-tvm-ffi",
                ),
                extra_key_files=(__file__,),
            )


def is_compiled(device: torch.device) -> bool:
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    return index in _PROGRAMS


def compiled_program_count() -> int:
    """Programs compiled or loaded in this process, over all devices."""
    return NUM_PROGRAMS * len(_PROGRAMS)


@torch.no_grad()
def run(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    fc1_weights: torch.Tensor,
    fc2_weights: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Run the pipeline into ``output`` [T, 2048] bf16 on the current stream.

    ``fc1_weights`` is [256, 1024, 2048] with the rows [up, gate], ``fc2_weights``
    [256, 2048, 512]. The caller guarantees the contract (dtypes, shapes,
    contiguity, 16-byte alignment, ``1 <= T <= MAX_TOKENS``) and that
    :func:`compile_kernels` ran for the tensors' device. Raises ``RuntimeError``
    instead of compiling on a miss.
    """
    dev = hidden_states.device
    launch = _PROGRAMS.get(dev.index)
    if launch is None:
        raise RuntimeError(f"bf16 MoE prefill programs are not compiled for {dev}")
    num_tokens = hidden_states.shape[0]
    # The kernels run in stream order, as the caching allocator reuses the blocks.
    workspace = {
        name: torch.empty(shape, dtype=dtype, device=dev)
        for name, (shape, dtype) in workspace_shapes(num_tokens).items()
    }
    launch(
        hidden_states.data_ptr(),
        fc1_weights.data_ptr(),
        fc2_weights.data_ptr(),
        topk_weights.data_ptr(),
        topk_ids.data_ptr(),
        output.data_ptr(),
        *(workspace[name].data_ptr() for name, _ in _WORKSPACE_ARGS),
        num_tokens,
        num_tiles(num_tokens),
        _stream(dev),
    )
    return output
