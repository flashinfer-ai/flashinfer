# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CuTe DSL kernels of the four-head FP8 DSA indexer top-k on SM120.

    s[t, j] = k_scale[j] * sum_h w[t, h] * relu(q[t, h] . k[j])

Queries are the M and keys the N extent of the FP8 MMA, one head per MMA, so
the tensor-core work is proportional to the head count. The launches of one
block of rows, in order:

  RowRanges  each row's visible key range, from the segment boundaries.
  ScorePass  (sample=True) scores one key per block of S = 16 keys, at a
             position hashed from the block index, and stores the top 16 bits
             of each score's order key. Skipped when no row can overflow its
             list.
  Select     one CTA per row: the r-th largest sampled prefix is the row's
             threshold, with r chosen so that a list holds between top_k and
             CAP keys with high probability. A threshold of zero comes with a
             first key position, which splits the ties that relu produces.
  ScorePass  (sample=False) scores every key and appends those above the row's
             threshold, or equal to it from the tie position on.
  Finish     one CTA per row: exact radix selection over the list and a bitmap
             that writes the ids in ascending order. A list with fewer than
             top_k or more than CAP keys marks its row.
  Retry      marked rows go through ScorePass, Reselect, ScorePass and Finish
             once more, with other sample positions and whole 32-bit order keys,
             so that Reselect can split ties at any score but NaN. CUDA graphs
             need launches that depend on shapes only, so these run on every
             sampled call and exit if no row is marked.
  Fallback   rows whose second list failed too are selected exactly by
             rescoring their keys once per 8-bit digit.

The samples decide speed only: every row's result is exact. The listed keys
are the first of the row in the ranking (score, then position), so a list of at
least top_k keys holds the top_k. Atomics are integer
counters, so results do not depend on scheduling.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir as _ir
from cutlass._mlir.dialects import arith as _arith
from cutlass.cute.nvgpu import cpasync

H, D = 4, 128  # heads, head dimension
TOPK = 2048

# Scorer: a CTA scores 32 rows against tiles of 128 keys.
BM, BN = 32, 128
NUM_THREADS = 256  # 8 warps = 2 (M) x 4 (N) MMA atoms
SCORE_WARPS = NUM_THREADS // 32
PAD = 16  # bytes of padding per shared-memory row
Q_ROW = H * D + PAD
K_ROW = D + PAD
Q_CHUNKS = H * D // 16  # 16-byte chunks per q row
K_CHUNKS = D // 16
MMA_K = 32  # K extent of the m16n8k32 FP8 MMA
MMA_TN = 32  # N extent of the tiled MMA: one column group
SCORE_CTAS_PER_SM = 2
NBUF = 2  # key tile buffers; q is staged in buffer 1 before its first use
ST_ROW = BN + 8  # words per staged row of order keys
TILES_PER_CTA_MAX = 128
assert BM * Q_ROW <= BN * K_ROW and BM * ST_ROW * 4 <= BN * K_ROW

# Per-row selection.
SEL_THREADS = 512
SEL_WARPS = SEL_THREADS // 32
SEL_CTAS_PER_SM = 3
RETRY_CTAS = 512  # at most this many CTAs share the rows of a retry
NBINS = 256
ROW_WORDS = 8192  # int32 words of a row's scratch: sampled prefixes, then its list
CAP = (ROW_WORDS - NBINS) // 2  # list entries per row
LIST_PER_THREAD = (CAP + SEL_THREADS - 1) // SEL_THREADS
SEG_WORDS = 4096  # Finish: bitmap words per segment of positions
SEG_BITS = SEG_WORDS * 32
SAMPLE_BINS = 4096  # Select: bins of the leading 12 bits of a 16-bit prefix
SAMPLE_BINS_PER_THREAD = SAMPLE_BINS // SEL_THREADS
SAMPLES_PER_BIN = 2 * ROW_WORDS // SAMPLE_BINS  # Select: bins of sample positions

# 8-bit digits of an order key / a position: shift, mask, bits fixed by the
# earlier digits and, for the signed order key, the flip of the leading digit.
KEY_DIGITS = (
    (24, 255, 0, 128),
    (16, 255, -(1 << 24), 0),
    (8, 255, -(1 << 16), 0),
    (0, 255, -(1 << 8), 0),
)
POS_DIGITS = (
    (23, 255, 0),
    (15, 255, 0x7F800000),
    (7, 255, 0x7FFF8000),
    (0, 127, 0x7FFFFF80),
)
# Reselect: the same for its 12-bit digits; the last round bins positions.
RETRY_DIGITS = (
    (20, 4095, 0, 2048),
    (8, 4095, -(1 << 20), 0),
    (0, 255, -(1 << 8), 0),
    (0, 0, -1, 0),
)
PACK = 65536  # Fallback: (key == T) counts above the (key > T) counts of a scan
INT_MAX = 0x7FFFFFFF
INT_MIN = -0x80000000
NO_SAMPLE = INT_MAX  # Select: list every key

# int32 words of per-row state.
INFO = 6
I_THRESHOLD, I_MODE, I_COUNT, I_TIE = 0, 1, 2, 3
# the block's failed rows, listed for the retry: entry n in row n, their number in row 0
I_FAILED, I_NUM_FAILED = 4, 5
# A row whose list fails moves from M_LIST to M_RETRY and from there to M_FALLBACK.
M_ALL, M_LIST, M_RETRY, M_FALLBACK = 0, 1, 2, 3

# Odd multipliers of the sample-position hash, as int32.
HASH_1 = 0x9E3779B1 - (1 << 32)
HASH_2 = 0x85EBCA6B - (1 << 32)
RETRY_SEED = 0x3C6EF372  # a retry samples other positions than the first try


def _bits(x):
    """The int32 bit pattern of an fp32 value."""
    return cutlass.Int32(_arith.bitcast(_ir.IntegerType.get_signless(32), x.ir_value()))


def _order_key(x):
    """int32 key whose signed order is the order of the fp32 scores."""
    b = _bits(x)
    return b ^ ((b >> 31) & INT_MAX)


def _prefix(word, half):
    """Order-preserving 0..65535 image of a signed 16-bit prefix in a word."""
    if half == 0:
        return ((word << 16) >> 16) + 32768
    return (word >> 16) + 32768


def _sample_pos(i, shift, seed=0):
    """Key position of sample i, one per block of 1 << shift keys, hashed from
    i so that periodic text cannot line up with the samples. Increasing in i;
    in a partial last block it can lie past the last key."""
    x = i * HASH_1
    if seed:
        x = x ^ seed
    x = x ^ ((x >> 15) & 0x1FFFF)
    x = x * HASH_2
    return (i << shift) + ((x >> 17) & ((cutlass.Int32(1) << shift) - 1))


def _sample_index(p, shift, seed=0):
    """Index of the first sample at or after key position p."""
    i = p >> shift
    return i + (((_sample_pos(i, shift, seed) - p) >> 31) & 1)


def _key_row(i, shift, sample, last, seed=0):
    """Row of k holding (sampled) key i, clamped to the last row: a sample past
    the end is loaded but lies outside every row's range."""
    if not sample:
        return i
    d = _sample_pos(i, shift, seed) - last
    return last + (d & (d >> 31))


def _tiled_mma():
    return cute.make_tiled_mma(
        cute.nvgpu.warp.MmaFP8Op(cutlass.Float8E4M3FN, cutlass.Float32, (16, 8, MMA_K)),
        (2, SCORE_WARPS // 2, 1),
    )


def _load_queries(tiled_mma, thr_mma, sQ):
    """The CTA's query fragments, one per head, held in registers."""
    frags = []
    for h in range(H):
        src = thr_mma.partition_A(cute.local_tile(sQ, (BM, D), (0, h)))
        frag = tiled_mma.make_fragment_A(src)
        cute.autovec_copy(src, frag)
        frags.append(frag)
    return frags


def _score_tile(tiled_mma, thr_mma, q_frags, sK, sKsc, sW, coords):
    """Scores of the CTA's rows against one key tile, as a C fragment.

    The rounding is that of DeepGEMM's fp8_mqa_logits, and so of
    backend="sm120", for these heads followed by zero heads: the K steps of a
    dot product accumulate in order, heads are combined in pairs and each pair
    is scaled before the pairs are added. The final + 0.0 turns -0.0 into +0.0,
    which rank equal.
    """
    logit = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((BM, BN)))
    k_frag = tiled_mma.make_fragment_B(
        thr_mma.partition_B(cute.local_tile(sK, (MMA_TN, D), (0, 0)))
    )
    for n in range(BN // MMA_TN):
        cute.autovec_copy(
            thr_mma.partition_B(cute.local_tile(sK, (MMA_TN, D), (n, 0))), k_frag
        )
        dots = []
        for h in range(H):
            acc = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((BM, MMA_TN)))
            acc.fill(0.0)
            cute.gemm(tiled_mma, acc, q_frags[h], k_frag, acc)
            dots.append(acc)
        nv = cute.size(dots[0])
        for v in range(nv):
            e = n * nv + v
            row, col = coords[e]
            d = [cute.arch.fmax(dots[h][v], 0.0) for h in range(H)]
            p0 = cute.math.fma(d[0], sW[row, 0], d[1] * sW[row, 1])
            p1 = cute.math.fma(d[2], sW[row, 2], d[3] * sW[row, 3])
            # explicitly rounded products: `p0 * s + p1 * s` would become an FMA
            s = sKsc[col]
            v0, v1 = cute.arch.mul_packed_f32x2((p0, p1), (s, s))
            logit[e] = (v0 + v1) + cutlass.Float32(0.0)
    return logit


@cute.struct
class ScoreStorage:
    sK: cute.struct.Align[
        cute.struct.MemRange[cutlass.Float8E4M3FN, NBUF * BN * K_ROW], 16
    ]
    sKsc: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, NBUF * BN], 16]
    sW: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, BM * H], 16]
    sKs: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, BM], 16]
    sKe: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, BM], 16]
    sActive: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, BM], 16]
    sThr: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, BM], 16]
    sTie: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, BM], 16]
    sSpan: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]


@cute.struct
class SelectStorage:
    sHist: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, SAMPLE_BINS], 16]
    sLow: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 32], 16]
    sWarp: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, SEL_WARPS], 16]
    sRes: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]


@cute.struct
class FinishStorage:
    sBuf: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, SEG_WORDS], 16]
    sWarp: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, SEL_WARPS], 16]
    sRes: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]


@cute.struct
class FallbackStorage:
    sQ: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, BM * Q_ROW], 16]
    sK: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, BN * K_ROW], 16]
    sKsc: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, BN], 16]
    sW: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, BM * H], 16]
    sKs: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, BM], 16]
    sKe: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, BM], 16]
    sMarked: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, BM], 16]
    sThr: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, BM], 16]
    sNeed: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, BM], 16]
    sSkip: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, BM], 16]
    sGt: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, BM], 16]
    sEq: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, BM], 16]
    sHist: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, BM * NBINS], 16]
    sWarp: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, SCORE_WARPS], 16]
    sRes: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]


class RowRanges:
    """Row r's keys [ks[r], ke[r]) of k, from the segment boundaries, the
    causal offsets and the compression ratio. A segment counts as its part inside
    the num_keys keys, so that no boundary makes a later kernel leave its memory."""

    @cute.jit
    def __call__(
        self,
        mCuQ: cute.Tensor,
        mCuK: cute.Tensor,
        mOff: cute.Tensor,
        mKs: cute.Tensor,
        mKe: cute.Tensor,
        num_rows: cutlass.Int32,
        has_offsets: cutlass.Int32,
        ratio: cutlass.Int32,
        num_keys: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            mCuQ, mCuK, mOff, mKs, mKe, num_rows, has_offsets, ratio, num_keys
        ).launch(
            grid=[(num_rows + 255) // 256, 1, 1],
            block=[256, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mCuQ: cute.Tensor,
        mCuK: cute.Tensor,
        mOff: cute.Tensor,
        mKs: cute.Tensor,
        mKe: cute.Tensor,
        num_rows: cutlass.Int32,
        has_offsets: cutlass.Int32,
        ratio: cutlass.Int32,
        num_keys: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        r = bx * 256 + tidx
        if r < num_rows:
            # the last segment that starts at or before row r (skips empty ones)
            lo = cutlass.Int32(0)
            hi = cutlass.Int32(mCuQ.shape[0] - 1)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if mCuQ[mid] <= r:
                    lo = mid
                else:
                    hi = mid
            q0 = mCuQ[lo]
            k0 = cutlass.min(cutlass.max(mCuK[lo], 0), num_keys)
            len_k = cutlass.min(cutlass.max(mCuK[lo + 1], k0), num_keys) - k0
            offset = cutlass.Int64(0)
            if has_offsets != 0:
                offset = cutlass.Int64(mOff[lo])
            else:
                if ratio == 1:
                    offset = cutlass.Int64(len_k - (mCuQ[lo + 1] - q0))
            visible = cutlass.Int64(0)
            # past 2**62 every key is visible at any ratio, and the sum fits
            offset = cutlass.min(offset, cutlass.Int64(1 << 62))
            reach = offset + cutlass.Int64(r - q0 + 1)
            if reach > 0:
                visible = reach // cutlass.Int64(ratio)
                if visible > cutlass.Int64(len_k):
                    visible = cutlass.Int64(len_k)
            mKs[r] = k0
            mKe[r] = k0 + cutlass.Int32(visible)


class ScorePass:
    """One CTA scores 32 rows against a run of key tiles. sample=True stores the
    16-bit prefixes of the sampled keys, or with retry=True the whole order keys
    of a new sample; sample=False appends the keys at or above each row's
    threshold to the row's list. After the first sample only the rows in `mode`
    take part."""

    def __init__(self, sample: bool, retry: bool = False):
        self.sample = sample
        self.retry = retry
        self.seed = RETRY_SEED if retry else 0

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mW: cute.Tensor,
        mK: cute.Tensor,
        mKsc: cute.Tensor,
        mKs: cute.Tensor,
        mKe: cute.Tensor,
        mRow: cute.Tensor,
        mInfo: cute.Tensor,
        row0: cutlass.Int32,
        row_end: cutlass.Int32,
        tiles_per_cta: cutlass.Int32,
        shift: cutlass.Int32,
        mode: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        tiled_mma = _tiled_mma()
        num_keys = mK.shape[0]
        if cutlass.const_expr(self.sample):
            num_keys = (num_keys + (cutlass.Int32(1) << shift) - 1) >> shift
        num_tiles = (num_keys + (BN - 1)) // BN
        self.kernel(
            mQ,
            mW,
            mK,
            mKsc,
            mKs,
            mKe,
            mRow,
            mInfo,
            row0,
            row_end,
            tiles_per_cta,
            shift,
            mode,
            tiled_mma,
        ).launch(  # fmt: skip
            grid=[
                (row_end - row0 + (BM - 1)) // BM,
                (num_tiles + (tiles_per_cta - 1)) // tiles_per_cta,
                1,
            ],
            block=[NUM_THREADS, 1, 1],
            smem=ScoreStorage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
            min_blocks_per_mp=SCORE_CTAS_PER_SM,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mW: cute.Tensor,
        mK: cute.Tensor,
        mKsc: cute.Tensor,
        mKs: cute.Tensor,
        mKe: cute.Tensor,
        mRow: cute.Tensor,
        mInfo: cute.Tensor,
        row0: cutlass.Int32,
        row_end: cutlass.Int32,
        tiles_per_cta: cutlass.Int32,
        shift: cutlass.Int32,
        mode: cutlass.Int32,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bm, bc, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        num_keys = mK.shape[0]
        last = num_keys - 1
        if cutlass.const_expr(self.sample):
            # key i stands for sample i, at position _sample_pos(i)
            num_keys = (num_keys + (cutlass.Int32(1) << shift) - 1) >> shift
        lm0 = bm * BM  # first row of the CTA within the block of rows
        m0 = row0 + lm0
        num_tiles = (num_keys + (BN - 1)) // BN
        t0 = bc * tiles_per_cta
        t1 = t0 + tiles_per_cta
        if t1 > num_tiles:
            t1 = num_tiles

        smem = cutlass.memory.SmemAllocator()
        st = smem.allocate(ScoreStorage)
        sK = st.sK.get_tensor(
            cute.make_layout((BN, D, NBUF), stride=(K_ROW, 1, BN * K_ROW))
        )
        sKsc = st.sKsc.get_tensor(cute.make_layout((BN, NBUF), stride=(1, BN)))
        sQ = cute.make_tensor(
            sK[None, None, 1].iterator,
            cute.make_layout((BM, H * D), stride=(Q_ROW, 1)),
        )
        sW = st.sW.get_tensor(cute.make_layout((BM, H), stride=(H, 1)))
        sKs = st.sKs.get_tensor(cute.make_layout(BM))
        sKe = st.sKe.get_tensor(cute.make_layout(BM))
        sActive = st.sActive.get_tensor(cute.make_layout(BM))
        sThr = st.sThr.get_tensor(cute.make_layout(BM))
        sTie = st.sTie.get_tensor(cute.make_layout(BM))
        sSpan = st.sSpan.get_tensor(cute.make_layout(4))
        cp_k = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            cutlass.Float8E4M3FN,
            num_bits_per_copy=128,
        )
        cp_s = cute.make_copy_atom(
            cpasync.CopyG2SOp(), cutlass.Float32, num_bits_per_copy=32
        )

        # ---- the rows that take part, and the span of keys they need
        if tidx < BM:
            r = m0 + tidx
            s0 = cutlass.Int32(0)
            e0 = cutlass.Int32(0)
            active = cutlass.Int32(0)
            thr = cutlass.Int32(0)
            tie = cutlass.Int32(0)
            if r < row_end:
                s0 = mKs[r]
                e0 = mKe[r]
                if cutlass.const_expr(self.sample):
                    if cutlass.const_expr(self.retry):
                        if mInfo[(lm0 + tidx) * INFO + I_MODE] == mode:
                            active = cutlass.Int32(1)
                    else:
                        if e0 - s0 > TOPK:
                            active = cutlass.Int32(1)
                    s0 = _sample_index(s0, shift, self.seed)
                    e0 = _sample_index(e0, shift, self.seed)
                if cutlass.const_expr(not self.sample):
                    if mInfo[(lm0 + tidx) * INFO + I_MODE] == mode:
                        active = cutlass.Int32(1)
                        thr = mInfo[(lm0 + tidx) * INFO + I_THRESHOLD]
                        tie = mInfo[(lm0 + tidx) * INFO + I_TIE]
            lo = cutlass.Int32(INT_MAX)
            hi = cutlass.Int32(INT_MIN)
            if active != 0:
                if s0 < e0:
                    lo = s0
                    hi = e0
            for sh in cutlass.range_constexpr(5):
                lo_o = cute.arch.shuffle_sync_bfly(lo, offset=1 << sh)
                hi_o = cute.arch.shuffle_sync_bfly(hi, offset=1 << sh)
                if lo_o < lo:
                    lo = lo_o
                if hi_o > hi:
                    hi = hi_o
            sKs[tidx] = s0
            sKe[tidx] = e0
            sActive[tidx] = active
            sThr[tidx] = thr
            sTie[tidx] = tie
            if tidx == 0:
                sSpan[0] = lo
                sSpan[1] = hi
        cute.arch.sync_threads()
        k_lo = sSpan[0]
        k_hi = sSpan[1]
        ta = t0
        tz = t1
        if k_lo // BN > ta:
            ta = k_lo // BN
        if (k_hi + (BN - 1)) // BN < tz:
            tz = (k_hi + (BN - 1)) // BN

        if ta < tz:
            # ---- key tile ta into buffer 0, while q and w load; q goes
            #      through buffer 1 into registers
            for it in cutlass.range_constexpr(BN * K_CHUNKS // NUM_THREADS):
                ki = (tidx + it * NUM_THREADS) // K_CHUNKS
                kc = (tidx + it * NUM_THREADS) % K_CHUNKS
                kj = ta * BN + ki
                if kj >= num_keys:
                    kj = num_keys - 1
                cute.copy(
                    cp_k,
                    cute.local_tile(
                        mK[_key_row(kj, shift, self.sample, last, self.seed), None],
                        (16,),
                        (kc,),
                    ),
                    cute.local_tile(sK[ki, None, 0], (16,), (kc,)),
                )
            if tidx < BN:
                sj = ta * BN + tidx
                if sj >= num_keys:
                    sj = num_keys - 1
                cute.copy(
                    cp_s,
                    cute.local_tile(
                        mKsc, (1,), (_key_row(sj, shift, self.sample, last, self.seed),)
                    ),
                    cute.local_tile(sKsc[None, 0], (1,), (tidx,)),
                )
            cute.arch.cp_async_commit_group()
            for it in cutlass.range_constexpr(BM * Q_CHUNKS // NUM_THREADS):
                qi = (tidx + it * NUM_THREADS) // Q_CHUNKS
                qc = (tidx + it * NUM_THREADS) % Q_CHUNKS
                qr = m0 + qi
                if qr >= row_end:
                    qr = row_end - 1
                cute.autovec_copy(
                    cute.local_tile(mQ[qr, None], (16,), (qc,)),
                    cute.local_tile(sQ[qi, None], (16,), (qc,)),
                )
            if tidx < BM:
                wr = m0 + tidx
                if wr >= row_end:
                    wr = row_end - 1
                for h in cutlass.range_constexpr(H):
                    sW[tidx, h] = mW[wr, h]
            cute.arch.sync_threads()

            thr_mma = tiled_mma.get_slice(tidx)
            q_frags = _load_queries(tiled_mma, thr_mma, sQ)
            coords = thr_mma.partition_C(cute.make_identity_tensor((BM, BN)))

            for t in cutlass.range(ta, tz):
                n0 = t * BN
                buf = (t - ta) & 1
                cute.arch.cp_async_wait_group(0)
                # tile t is loaded for every thread and the other buffer is
                # free: it receives tile t + 1 while tile t is scored
                cute.arch.sync_threads()
                if t + 1 < tz:
                    nb = buf ^ 1
                    for it in cutlass.range_constexpr(BN * K_CHUNKS // NUM_THREADS):
                        ki = (tidx + it * NUM_THREADS) // K_CHUNKS
                        kc = (tidx + it * NUM_THREADS) % K_CHUNKS
                        kj = n0 + BN + ki
                        if kj >= num_keys:
                            kj = num_keys - 1
                        cute.copy(
                            cp_k,
                            cute.local_tile(
                                mK[
                                    _key_row(kj, shift, self.sample, last, self.seed),
                                    None,
                                ],
                                (16,),
                                (kc,),
                            ),
                            cute.local_tile(sK[ki, None, nb], (16,), (kc,)),
                        )
                    if tidx < BN:
                        sj = n0 + BN + tidx
                        if sj >= num_keys:
                            sj = num_keys - 1
                        cute.copy(
                            cp_s,
                            cute.local_tile(
                                mKsc,
                                (1,),
                                (_key_row(sj, shift, self.sample, last, self.seed),),
                            ),
                            cute.local_tile(sKsc[None, nb], (1,), (tidx,)),
                        )
                    cute.arch.cp_async_commit_group()

                logit = _score_tile(
                    tiled_mma,
                    thr_mma,
                    q_frags,
                    sK[None, None, buf],
                    sKsc[None, buf],
                    sW,
                    coords,
                )

                # ---- the tile's order keys replace its key rows, so that a
                #      warp can store a row's keys coalesced; a warp takes 4 rows
                cute.arch.sync_threads()
                sTile = cute.make_tensor(
                    cute.recast_ptr(sK[None, None, buf].iterator, dtype=cutlass.Int32),
                    cute.make_layout(BM * ST_ROW),
                )
                for e in cutlass.range_constexpr(cute.size(logit)):
                    em, en = coords[e]
                    v = _order_key(logit[e])
                    if cutlass.const_expr(self.sample and not self.retry):
                        v = v >> 16
                    sTile[em * ST_ROW + en] = v
                cute.arch.sync_threads()
                if cutlass.const_expr(self.retry):
                    for rr in cutlass.range_constexpr(BM // SCORE_WARPS):
                        row = warp * (BM // SCORE_WARPS) + rr
                        if sActive[row] != 0:
                            rs = sKs[row]
                            re = sKe[row]
                            dst = (lm0 + row) * ROW_WORDS
                            for c in cutlass.range_constexpr(BN // 32):
                                i0 = n0 + c * 32 + lane
                                if i0 >= rs:
                                    if i0 < re:
                                        mRow[dst + i0] = sTile[
                                            row * ST_ROW + c * 32 + lane
                                        ]
                if cutlass.const_expr(self.sample and not self.retry):
                    for rr in cutlass.range_constexpr(BM // SCORE_WARPS):
                        row = warp * (BM // SCORE_WARPS) + rr
                        if sActive[row] != 0:
                            rs = sKs[row]
                            re = sKe[row]
                            dst = (lm0 + row) * ROW_WORDS + (n0 >> 1)
                            for c in cutlass.range_constexpr(BN // 64):
                                wq = c * 32 + lane
                                i0 = n0 + 2 * wq
                                if i0 + 1 >= rs:
                                    if i0 < re:
                                        p_lo = sTile[row * ST_ROW + 2 * wq]
                                        p_hi = sTile[row * ST_ROW + 2 * wq + 1]
                                        mRow[dst + wq] = (p_lo & 0xFFFF) | (p_hi << 16)
                if cutlass.const_expr(not self.sample):
                    lane_lt = cutlass.Int32(cute.arch.lanemask_lt())
                    for rr in cutlass.range_constexpr(BM // SCORE_WARPS):
                        row = warp * (BM // SCORE_WARPS) + rr
                        if sActive[row] != 0:
                            rs = sKs[row]
                            re = sKe[row]
                            thr_row = sThr[row]
                            tie_row = sTie[row]
                            flags = []
                            ballots = []
                            total = cutlass.Int32(0)
                            for c in cutlass.range_constexpr(BN // 32):
                                j = n0 + c * 32 + lane
                                f = cutlass.Int32(0)
                                if j >= rs:
                                    if j < re:
                                        # one more than the threshold for the
                                        # keys before the tie position
                                        if sTile[
                                            row * ST_ROW + c * 32 + lane
                                        ] >= thr_row + (((j - tie_row) >> 31) & 1):
                                            f = cutlass.Int32(1)
                                bl = cute.arch.vote_ballot_sync(f != 0)
                                flags.append(f)
                                ballots.append(bl)
                                total = total + cutlass.Int32(cute.arch.popc(bl))
                            if total > 0:
                                base = cutlass.Int32(0)
                                if lane == 0:
                                    base = cute.arch.atomic_add(
                                        (
                                            mInfo.iterator
                                            + ((lm0 + row) * INFO + I_COUNT)
                                        ).llvm_ptr,
                                        total,
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                                base = cute.arch.shuffle_sync(base, 0)
                                dst = (lm0 + row) * ROW_WORDS
                                for c in cutlass.range_constexpr(BN // 32):
                                    if flags[c] != 0:
                                        slot = base + cutlass.Int32(
                                            cute.arch.popc(ballots[c] & lane_lt)
                                        )
                                        if slot < CAP:
                                            mRow[dst + slot] = n0 + c * 32 + lane - rs
                                            mRow[dst + CAP + slot] = sTile[
                                                row * ST_ROW + c * 32 + lane
                                            ]
                                    base = base + cutlass.Int32(
                                        cute.arch.popc(ballots[c])
                                    )


@cute.jit
def _find_rank(
    sHist: cute.Tensor,
    sWarp: cute.Tensor,
    sRes: cute.Tensor,
    rank: cutlass.Int32,
    tidx: cutlass.Int32,
):
    """sRes[0]: the bin that holds the rank-th largest entry of a histogram of
    SAMPLE_BINS bins; sRes[1]: the entries above that bin. Needs a barrier
    before and after."""
    lane = tidx % 32
    warp = tidx // 32
    own = cutlass.Int32(0)
    for i in cutlass.range_constexpr(SAMPLE_BINS_PER_THREAD):
        own = own + sHist[SAMPLE_BINS - 1 - SAMPLE_BINS_PER_THREAD * tidx - i]
    x = own
    for sh in cutlass.range_constexpr(5):
        y = cute.arch.shuffle_sync_up(x, offset=1 << sh)
        if lane >= (1 << sh):
            x = x + y
    if lane == 31:
        sWarp[warp] = x
    cute.arch.sync_threads()
    before = cutlass.Int32(0)
    for w in cutlass.range_constexpr(SEL_WARPS):
        c = sWarp[w]
        if w < warp:
            before = before + c
    incl = x + before
    if incl >= rank:
        if incl - own < rank:
            run = incl - own
            found = cutlass.Int32(0)
            for i in cutlass.range_constexpr(SAMPLE_BINS_PER_THREAD):
                b = SAMPLE_BINS - 1 - SAMPLE_BINS_PER_THREAD * tidx - i
                c = sHist[b]
                if found == 0:
                    if run + c >= rank:
                        sRes[0] = b
                        sRes[1] = run
                        found = cutlass.Int32(1)
                run = run + c


class Select:
    """One CTA per row: the row's list threshold from its sampled prefixes.
    Rows with at most top_k keys take every key; rows with fewer than `rank`
    samples list every key."""

    @cute.jit
    def __call__(
        self,
        mKs: cute.Tensor,
        mKe: cute.Tensor,
        mRow: cute.Tensor,
        mInfo: cute.Tensor,
        row0: cutlass.Int32,
        row_end: cutlass.Int32,
        rank: cutlass.Int32,
        shift: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(mKs, mKe, mRow, mInfo, row0, rank, shift).launch(
            grid=[row_end - row0, 1, 1],
            block=[SEL_THREADS, 1, 1],
            smem=SelectStorage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mKs: cute.Tensor,
        mKe: cute.Tensor,
        mRow: cute.Tensor,
        mInfo: cute.Tensor,
        row0: cutlass.Int32,
        rank: cutlass.Int32,
        shift: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        info = bx * INFO
        src = bx * ROW_WORDS

        smem = cutlass.memory.SmemAllocator()
        st = smem.allocate(SelectStorage)
        sHist = st.sHist.get_tensor(cute.make_layout(SAMPLE_BINS))
        sLow = st.sLow.get_tensor(cute.make_layout(32))
        sWarp = st.sWarp.get_tensor(cute.make_layout(SEL_WARPS))
        sRes = st.sRes.get_tensor(cute.make_layout(4))

        if bx == 0:
            if tidx == 0:
                mInfo[I_NUM_FAILED] = cutlass.Int32(0)
        ks = mKs[row0 + bx]
        ke = mKe[row0 + bx]
        if ke - ks <= TOPK:
            if tidx == 0:
                mInfo[info + I_MODE] = cutlass.Int32(M_ALL)
        else:
            i_lo = _sample_index(ks, shift)
            i_hi = _sample_index(ke, shift)
            thr = cutlass.Int32(INT_MIN)
            tie = cutlass.Int32(0)
            if i_hi - i_lo >= rank:
                for i in cutlass.range_constexpr(SAMPLE_BINS_PER_THREAD):
                    sHist[tidx + i * SEL_THREADS] = cutlass.Int32(0)
                if tidx < 32:
                    sLow[tidx] = cutlass.Int32(0)
                cute.arch.sync_threads()
                # the row's prefixes, two per word, in registers
                w_lo = i_lo >> 1
                w_hi = (i_hi + 1) >> 1
                words = []
                for i in cutlass.range_constexpr(ROW_WORDS // SEL_THREADS):
                    wi = tidx + i * SEL_THREADS
                    v = cutlass.Int32(0)
                    if wi >= w_lo:
                        if wi < w_hi:
                            v = mRow[src + wi]
                    words.append(v)
                # the leading 12 bits of the rank-th largest prefix
                for i in cutlass.range_constexpr(ROW_WORDS // SEL_THREADS):
                    for half in cutlass.range_constexpr(2):
                        si = 2 * (tidx + i * SEL_THREADS) + half
                        if si >= i_lo:
                            if si < i_hi:
                                cute.arch.atomic_add(
                                    (
                                        sHist.iterator + (_prefix(words[i], half) >> 4)
                                    ).llvm_ptr,
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                cute.arch.sync_threads()
                _find_rank(sHist, sWarp, sRes, rank, tidx)
                cute.arch.sync_threads()
                lead = sRes[0]
                need = rank - sRes[1]
                # its last 4 bits, among the samples with that lead
                for i in cutlass.range_constexpr(ROW_WORDS // SEL_THREADS):
                    for half in cutlass.range_constexpr(2):
                        si = 2 * (tidx + i * SEL_THREADS) + half
                        if si >= i_lo:
                            if si < i_hi:
                                u = _prefix(words[i], half)
                                if (u >> 4) == lead:
                                    cute.arch.atomic_add(
                                        (sLow.iterator + (u & 15)).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                cute.arch.sync_threads()
                if tidx < 32:
                    lv = cutlass.Int32(0)
                    if lane < 16:
                        lv = sLow[15 - lane]
                    lx = lv
                    for sh in cutlass.range_constexpr(5):
                        ly = cute.arch.shuffle_sync_up(lx, offset=1 << sh)
                        if lane >= (1 << sh):
                            lx = lx + ly
                    if lane < 16:
                        if lx >= need:
                            if lx - lv < need:
                                sRes[2] = 15 - lane
                                sRes[3] = lx - lv
                cute.arch.sync_threads()
                thr = ((lead * 16 + sRes[2]) - 32768) << 16
                if thr == 0:
                    # relu makes many scores exactly zero: cut among them by
                    # position, at the sample that completes the rank
                    need = need - sRes[3]
                    cute.arch.sync_threads()
                    for i in cutlass.range_constexpr(SAMPLE_BINS_PER_THREAD):
                        sHist[tidx + i * SEL_THREADS] = cutlass.Int32(0)
                    cute.arch.sync_threads()
                    for i in cutlass.range_constexpr(ROW_WORDS // SEL_THREADS):
                        for half in cutlass.range_constexpr(2):
                            si = 2 * (tidx + i * SEL_THREADS) + half
                            if si >= i_lo:
                                if si < i_hi:
                                    if _prefix(words[i], half) == 32768:
                                        cute.arch.atomic_add(
                                            (
                                                sHist.iterator + si // SAMPLES_PER_BIN
                                            ).llvm_ptr,
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                    cute.arch.sync_threads()
                    _find_rank(sHist, sWarp, sRes, need, tidx)
                    cute.arch.sync_threads()
                    tie = _sample_pos(sRes[0] * SAMPLES_PER_BIN, shift)
            if tidx == 0:
                mInfo[info + I_THRESHOLD] = thr
                mInfo[info + I_TIE] = tie
                mInfo[info + I_COUNT] = cutlass.Int32(0)
                mInfo[info + I_MODE] = cutlass.Int32(M_LIST)


class Reselect:
    """The thresholds of the rows that are retried, from the whole order keys of
    the second sample. The rank-th largest one is found exactly, so any keys that
    tie with it are split by position."""

    @cute.jit
    def __call__(
        self,
        mKs: cute.Tensor,
        mKe: cute.Tensor,
        mRow: cute.Tensor,
        mInfo: cute.Tensor,
        row0: cutlass.Int32,
        row_end: cutlass.Int32,
        rank: cutlass.Int32,
        shift: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        ctas = cutlass.min(row_end - row0, RETRY_CTAS)
        self.kernel(mKs, mKe, mRow, mInfo, row0, ctas, rank, shift).launch(
            grid=[ctas, 1, 1],
            block=[SEL_THREADS, 1, 1],
            smem=SelectStorage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mKs: cute.Tensor,
        mKe: cute.Tensor,
        mRow: cute.Tensor,
        mInfo: cute.Tensor,
        row0: cutlass.Int32,
        ctas: cutlass.Int32,
        rank: cutlass.Int32,
        shift: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        smem = cutlass.memory.SmemAllocator()
        st = smem.allocate(SelectStorage)
        sHist = st.sHist.get_tensor(cute.make_layout(SAMPLE_BINS))
        sWarp = st.sWarp.get_tensor(cute.make_layout(SEL_WARPS))
        sRes = st.sRes.get_tensor(cute.make_layout(4))
        for n in range(bx, mInfo[I_NUM_FAILED], ctas):
            rb = mInfo[n * INFO + I_FAILED]
            info = rb * INFO
            i_lo = _sample_index(mKs[row0 + rb], shift, RETRY_SEED)
            i_hi = _sample_index(mKe[row0 + rb], shift, RETRY_SEED)
            thr = cutlass.Int32(INT_MIN)
            tie = cutlass.Int32(0)
            if i_hi - i_lo >= rank:
                keys = []
                for i in cutlass.range_constexpr(ROW_WORDS // SEL_THREADS):
                    si = tidx + i * SEL_THREADS
                    v = cutlass.Int32(0)
                    if si >= i_lo:
                        if si < i_hi:
                            v = mRow[rb * ROW_WORDS + si]
                    keys.append(v)
                # the rank-th largest key, 12 + 12 + 8 bits, then its position
                need = rank
                cut = cutlass.Int32(0)
                for shr, mask, fixed, flip in RETRY_DIGITS:
                    for i in cutlass.range_constexpr(SAMPLE_BINS_PER_THREAD):
                        sHist[tidx + i * SEL_THREADS] = cutlass.Int32(0)
                    cute.arch.sync_threads()
                    for i in cutlass.range_constexpr(ROW_WORDS // SEL_THREADS):
                        si = tidx + i * SEL_THREADS
                        if si >= i_lo:
                            if si < i_hi:
                                if (keys[i] & fixed) == cut:
                                    b = ((keys[i] >> shr) & mask) ^ flip
                                    if cutlass.const_expr(mask == 0):
                                        b = si // (ROW_WORDS // SAMPLE_BINS)
                                    cute.arch.atomic_add(
                                        (sHist.iterator + b).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                    cute.arch.sync_threads()
                    _find_rank(sHist, sWarp, sRes, need, tidx)
                    cute.arch.sync_threads()
                    need = need - sRes[1]
                    if cutlass.const_expr(mask == 0):
                        tie = _sample_pos(
                            sRes[0] * (ROW_WORDS // SAMPLE_BINS), shift, RETRY_SEED
                        )
                    else:
                        cut = cut | ((sRes[0] ^ flip) << shr)
                    cute.arch.sync_threads()
                # a NaN's key is INT_MAX, and the scan adds one to the threshold
                thr = cutlass.min(cut, cutlass.Int32(INT_MAX - 1))
            if tidx == 0:
                mInfo[info + I_THRESHOLD] = thr
                mInfo[info + I_TIE] = tie
                mInfo[info + I_COUNT] = cutlass.Int32(0)


class Finish:
    """The exact top_k of each row's list, ids ascending. The first call (M_LIST,
    one CTA per row) also writes the rows that keep every key and lists the rows
    whose list failed; the retry (M_RETRY) goes through those."""

    @cute.jit
    def __call__(
        self,
        mKs: cute.Tensor,
        mKe: cute.Tensor,
        mRow: cute.Tensor,
        mInfo: cute.Tensor,
        mIdx: cute.Tensor,
        row0: cutlass.Int32,
        row_end: cutlass.Int32,
        ctas: cutlass.Int32,
        mode: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        num_rows = row_end - row0
        self.kernel(mKs, mKe, mRow, mInfo, mIdx, row0, num_rows, ctas, mode).launch(
            grid=[ctas, 1, 1],
            block=[SEL_THREADS, 1, 1],
            smem=FinishStorage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
            min_blocks_per_mp=SEL_CTAS_PER_SM,
        )

    @cute.kernel
    def kernel(
        self,
        mKs: cute.Tensor,
        mKe: cute.Tensor,
        mRow: cute.Tensor,
        mInfo: cute.Tensor,
        mIdx: cute.Tensor,
        row0: cutlass.Int32,
        num_rows: cutlass.Int32,
        ctas: cutlass.Int32,
        mode: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32

        smem = cutlass.memory.SmemAllocator()
        st = smem.allocate(FinishStorage)
        # digit histograms, then the bitmap of the selected positions
        sBuf = st.sBuf.get_tensor(cute.make_layout(SEG_WORDS))
        sWarp = st.sWarp.get_tensor(cute.make_layout(SEL_WARPS))
        sRes = st.sRes.get_tensor(cute.make_layout(4))

        end = num_rows
        if mode == M_RETRY:
            end = mInfo[I_NUM_FAILED]
        for n in range(bx, end, ctas):
            rb = n
            if mode == M_RETRY:
                rb = mInfo[n * INFO + I_FAILED]
            r = row0 + rb
            info = rb * INFO
            src = rb * ROW_WORDS
            row_mode = mInfo[info + I_MODE]
            num_keys = mKe[r] - mKs[r]
            if mode == M_LIST:
                if row_mode == M_ALL:
                    for it in cutlass.range_constexpr(TOPK // SEL_THREADS):
                        c = tidx + it * SEL_THREADS
                        v = cutlass.Int32(-1)
                        if c < num_keys:
                            v = c
                        mIdx[r, c] = v
            if row_mode == mode:
                count = mInfo[info + I_COUNT]
                bad = cutlass.Int32(0)
                if count > CAP:
                    bad = cutlass.Int32(1)
                if count < TOPK:
                    bad = cutlass.Int32(1)
                if bad != 0:
                    if tidx == 0:
                        mInfo[info + I_MODE] = mode + 1
                        if mode == M_LIST:
                            slot = cute.arch.atomic_add(
                                (mInfo.iterator + I_NUM_FAILED).llvm_ptr,
                                cutlass.Int32(1),
                                sem="relaxed",
                            )
                            mInfo[slot * INFO + I_FAILED] = rb
                else:
                    pos = []
                    key = []
                    for i in cutlass.range_constexpr(LIST_PER_THREAD):
                        ii = tidx + i * SEL_THREADS
                        pv = cutlass.Int32(-1)
                        kv = cutlass.Int32(0)
                        if ii < count:
                            pv = mRow[src + ii]
                            kv = mRow[src + CAP + ii]
                        pos.append(pv)
                        key.append(kv)

                    # ---- cut = the top_k-th largest order key, digit by digit;
                    #      `need` of the num_eq keys equal to it are kept
                    cut = cutlass.Int32(0)
                    need = cutlass.Int32(TOPK)
                    num_eq = cutlass.Int32(0)
                    for p in cutlass.range_constexpr(len(KEY_DIGITS)):
                        shift, mask, fixed, flip = KEY_DIGITS[p]
                        if tidx < NBINS:
                            sBuf[tidx] = cutlass.Int32(0)
                        cute.arch.sync_threads()
                        for i in cutlass.range_constexpr(LIST_PER_THREAD):
                            if pos[i] >= 0:
                                if (key[i] & fixed) == cut:
                                    digit = ((key[i] >> shift) & mask) ^ flip
                                    cute.arch.atomic_add(
                                        (sBuf.iterator + digit).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                        cute.arch.sync_threads()
                        own = cutlass.Int32(0)
                        if tidx < NBINS:
                            own = sBuf[NBINS - 1 - tidx]
                        x = own
                        for sh in cutlass.range_constexpr(5):
                            y = cute.arch.shuffle_sync_up(x, offset=1 << sh)
                            if lane >= (1 << sh):
                                x = x + y
                        if lane == 31:
                            sWarp[warp] = x
                        cute.arch.sync_threads()
                        before = cutlass.Int32(0)
                        for w in cutlass.range_constexpr(SEL_WARPS):
                            c = sWarp[w]
                            if w < warp:
                                before = before + c
                        incl = x + before
                        if tidx < NBINS:
                            if incl >= need:
                                if incl - own < need:
                                    sRes[0] = NBINS - 1 - tidx
                                    sRes[1] = incl - own
                                    sRes[2] = own
                        cute.arch.sync_threads()
                        need = need - sRes[1]
                        cut = cut | ((sRes[0] ^ flip) << shift)
                        num_eq = sRes[2]
                        cute.arch.sync_threads()

                    # ---- ties: the largest ids win, so keep the keys equal to cut
                    #      from the need-th largest of their positions on
                    pos_cut = cutlass.Int32(0)
                    if num_eq > need:
                        for p in cutlass.range_constexpr(len(POS_DIGITS)):
                            shift, mask, fixed = POS_DIGITS[p]
                            if tidx < NBINS:
                                sBuf[tidx] = cutlass.Int32(0)
                            cute.arch.sync_threads()
                            for i in cutlass.range_constexpr(LIST_PER_THREAD):
                                if pos[i] >= 0:
                                    if key[i] == cut:
                                        if (pos[i] & fixed) == pos_cut:
                                            cute.arch.atomic_add(
                                                (
                                                    sBuf.iterator
                                                    + ((pos[i] >> shift) & mask)
                                                ).llvm_ptr,
                                                cutlass.Int32(1),
                                                sem="relaxed",
                                                scope="cta",
                                            )
                            cute.arch.sync_threads()
                            own = cutlass.Int32(0)
                            if tidx < NBINS:
                                own = sBuf[NBINS - 1 - tidx]
                            x = own
                            for sh in cutlass.range_constexpr(5):
                                y = cute.arch.shuffle_sync_up(x, offset=1 << sh)
                                if lane >= (1 << sh):
                                    x = x + y
                            if lane == 31:
                                sWarp[warp] = x
                            cute.arch.sync_threads()
                            before = cutlass.Int32(0)
                            for w in cutlass.range_constexpr(SEL_WARPS):
                                c = sWarp[w]
                                if w < warp:
                                    before = before + c
                            incl = x + before
                            if tidx < NBINS:
                                if incl >= need:
                                    if incl - own < need:
                                        sRes[0] = NBINS - 1 - tidx
                                        sRes[1] = incl - own
                            cute.arch.sync_threads()
                            need = need - sRes[1]
                            pos_cut = pos_cut | (sRes[0] << shift)
                            cute.arch.sync_threads()

                    # ---- the selected positions as a bitmap, a segment at a time;
                    #      a thread writes the positions of its set bits from its
                    #      exclusive prefix count on
                    num_segs = (num_keys + (SEG_BITS - 1)) // SEG_BITS
                    out0 = cutlass.Int32(0)
                    for sg in cutlass.range(num_segs):
                        seg0 = sg * SEG_BITS
                        nb = num_keys - seg0
                        if nb > SEG_BITS:
                            nb = SEG_BITS
                        nw = (nb + 31) // 32
                        for iz in cutlass.range(tidx, nw, SEL_THREADS):
                            sBuf[iz] = cutlass.Int32(0)
                        cute.arch.sync_threads()
                        for i in cutlass.range_constexpr(LIST_PER_THREAD):
                            pv = pos[i]
                            if pv >= seg0:
                                if pv < seg0 + SEG_BITS:
                                    take = cutlass.Int32(0)
                                    if key[i] > cut:
                                        take = cutlass.Int32(1)
                                    if key[i] == cut:
                                        if pv >= pos_cut:
                                            take = cutlass.Int32(1)
                                    if take != 0:
                                        cute.arch.atomic_or(
                                            (
                                                sBuf.iterator + ((pv - seg0) >> 5)
                                            ).llvm_ptr,
                                            cutlass.Int32(1) << (pv & 31),
                                            sem="relaxed",
                                            scope="cta",
                                        )
                        cute.arch.sync_threads()
                        # warp w owns rounds * 32 consecutive words, a word a lane
                        rounds = (nw + (SEL_THREADS - 1)) // SEL_THREADS
                        w0 = warp * rounds * 32
                        csum = cutlass.Int32(0)
                        for rd in cutlass.range(rounds):
                            wq = w0 + rd * 32 + lane
                            if wq < nw:
                                csum = csum + cutlass.Int32(cute.arch.popc(sBuf[wq]))
                        for sh in cutlass.range_constexpr(5):
                            csum = csum + cute.arch.shuffle_sync_bfly(
                                csum, offset=1 << sh
                            )
                        if lane == 0:
                            sWarp[warp] = csum
                        cute.arch.sync_threads()
                        before = cutlass.Int32(0)
                        total = cutlass.Int32(0)
                        for w in cutlass.range_constexpr(SEL_WARPS):
                            c = sWarp[w]
                            if w < warp:
                                before = before + c
                            total = total + c
                        run = out0 + before
                        for rd in cutlass.range(rounds):
                            wq = w0 + rd * 32 + lane
                            word = cutlass.Int32(0)
                            if wq < nw:
                                word = sBuf[wq]
                            nbits = cutlass.Int32(cute.arch.popc(word))
                            x = nbits
                            for sh in cutlass.range_constexpr(5):
                                y = cute.arch.shuffle_sync_up(x, offset=1 << sh)
                                if lane >= (1 << sh):
                                    x = x + y
                            slot = run + x - 1
                            for _b in cutlass.range(nbits):
                                hb = 31 - cutlass.Int32(cute.arch.clz(word))
                                mIdx[r, slot] = seg0 + wq * 32 + hb
                                word = word ^ (cutlass.Int32(1) << hb)
                                slot = slot - 1
                            run = run + cute.arch.shuffle_sync(x, 31)
                        out0 = out0 + total
                        cute.arch.sync_threads()


class Fallback:
    """One CTA per 32 rows: exact selection of the rows in `mode` by rescoring."""

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mW: cute.Tensor,
        mK: cute.Tensor,
        mKsc: cute.Tensor,
        mKs: cute.Tensor,
        mKe: cute.Tensor,
        mInfo: cute.Tensor,
        mIdx: cute.Tensor,
        row0: cutlass.Int32,
        row_end: cutlass.Int32,
        mode: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        tiled_mma = _tiled_mma()
        self.kernel(
            mQ, mW, mK, mKsc, mKs, mKe, mInfo, mIdx, row0, row_end, mode, tiled_mma
        ).launch(
            grid=[(row_end - row0 + (BM - 1)) // BM, 1, 1],
            block=[NUM_THREADS, 1, 1],
            smem=FallbackStorage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mW: cute.Tensor,
        mK: cute.Tensor,
        mKsc: cute.Tensor,
        mKs: cute.Tensor,
        mKe: cute.Tensor,
        mInfo: cute.Tensor,
        mIdx: cute.Tensor,
        row0: cutlass.Int32,
        row_end: cutlass.Int32,
        mode: cutlass.Int32,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bm, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        num_keys = mK.shape[0]
        lm0 = bm * BM
        m0 = row0 + lm0

        smem = cutlass.memory.SmemAllocator()
        st = smem.allocate(FallbackStorage)
        sQ = st.sQ.get_tensor(cute.make_layout((BM, H * D), stride=(Q_ROW, 1)))
        sK = st.sK.get_tensor(cute.make_layout((BN, D), stride=(K_ROW, 1)))
        sKsc = st.sKsc.get_tensor(cute.make_layout(BN))
        sW = st.sW.get_tensor(cute.make_layout((BM, H), stride=(H, 1)))
        sKs = st.sKs.get_tensor(cute.make_layout(BM))
        sKe = st.sKe.get_tensor(cute.make_layout(BM))
        sMarked = st.sMarked.get_tensor(cute.make_layout(BM))
        sThr = st.sThr.get_tensor(cute.make_layout(BM))
        sNeed = st.sNeed.get_tensor(cute.make_layout(BM))
        sSkip = st.sSkip.get_tensor(cute.make_layout(BM))
        sGt = st.sGt.get_tensor(cute.make_layout(BM))
        sEq = st.sEq.get_tensor(cute.make_layout(BM))
        sHist = st.sHist.get_tensor(cute.make_layout(BM * NBINS))
        sWarp = st.sWarp.get_tensor(cute.make_layout(SCORE_WARPS))
        sRes = st.sRes.get_tensor(cute.make_layout(4))

        if tidx < BM:
            r = m0 + tidx
            s0 = cutlass.Int32(0)
            e0 = cutlass.Int32(0)
            marked = cutlass.Int32(0)
            if r < row_end:
                s0 = mKs[r]
                e0 = mKe[r]
                if mInfo[(lm0 + tidx) * INFO + I_MODE] == mode:
                    marked = cutlass.Int32(1)
            sKs[tidx] = s0
            sKe[tidx] = e0
            sMarked[tidx] = marked
            sThr[tidx] = cutlass.Int32(0)
            sNeed[tidx] = cutlass.Int32(TOPK)
            sSkip[tidx] = cutlass.Int32(0)
            sGt[tidx] = cutlass.Int32(0)
            sEq[tidx] = cutlass.Int32(0)
        cute.arch.sync_threads()
        any_marked = cutlass.Int32(0)
        for i in cutlass.range_constexpr(BM):
            any_marked = any_marked | sMarked[i]

        if any_marked != 0:
            for it in cutlass.range_constexpr(BM * Q_CHUNKS // NUM_THREADS):
                qi = (tidx + it * NUM_THREADS) // Q_CHUNKS
                qc = (tidx + it * NUM_THREADS) % Q_CHUNKS
                qr = m0 + qi
                if qr >= row_end:
                    qr = row_end - 1
                cute.autovec_copy(
                    cute.local_tile(mQ[qr, None], (16,), (qc,)),
                    cute.local_tile(sQ[qi, None], (16,), (qc,)),
                )
            if tidx < BM:
                wr = m0 + tidx
                if wr >= row_end:
                    wr = row_end - 1
                for h in cutlass.range_constexpr(H):
                    sW[tidx, h] = mW[wr, h]
            cute.arch.sync_threads()
            thr_mma = tiled_mma.get_slice(tidx)
            q_frags = _load_queries(tiled_mma, thr_mma, sQ)
            coords = thr_mma.partition_C(cute.make_identity_tensor((BM, BN)))
            num_tiles = (num_keys + (BN - 1)) // BN

            # one sweep over the keys per digit of the order key, then one that
            # writes the ids
            for p in cutlass.range_constexpr(len(KEY_DIGITS) + 1):
                if cutlass.const_expr(p < len(KEY_DIGITS)):
                    for i in cutlass.range_constexpr(BM * NBINS // NUM_THREADS):
                        sHist[tidx + i * NUM_THREADS] = cutlass.Int32(0)
                cute.arch.sync_threads()
                for t in cutlass.range(num_tiles):
                    n0 = t * BN
                    hit = cutlass.Int32(0)
                    for i in cutlass.range_constexpr(BM):
                        if sMarked[i] != 0:
                            if sKs[i] < n0 + BN:
                                if sKe[i] > n0:
                                    hit = cutlass.Int32(1)
                    if hit != 0:
                        for it in cutlass.range_constexpr(BN * K_CHUNKS // NUM_THREADS):
                            ki = (tidx + it * NUM_THREADS) // K_CHUNKS
                            kc = (tidx + it * NUM_THREADS) % K_CHUNKS
                            kj = n0 + ki
                            if kj >= num_keys:
                                kj = num_keys - 1
                            cute.autovec_copy(
                                cute.local_tile(mK[kj, None], (16,), (kc,)),
                                cute.local_tile(sK[ki, None], (16,), (kc,)),
                            )
                        if tidx < BN:
                            sj = n0 + tidx
                            if sj >= num_keys:
                                sj = num_keys - 1
                            sKsc[tidx] = mKsc[sj]
                        cute.arch.sync_threads()
                        logit = _score_tile(
                            tiled_mma, thr_mma, q_frags, sK, sKsc, sW, coords
                        )
                        if cutlass.const_expr(p < len(KEY_DIGITS)):
                            shift, mask, fixed, flip = KEY_DIGITS[p]
                            for e in cutlass.range_constexpr(cute.size(logit)):
                                em, en = coords[e]
                                j = n0 + en
                                if sMarked[em] != 0:
                                    if j >= sKs[em]:
                                        if j < sKe[em]:
                                            key = _order_key(logit[e])
                                            if (key & fixed) == sThr[em]:
                                                digit = ((key >> shift) & mask) ^ flip
                                                cute.arch.atomic_add(
                                                    (
                                                        sHist.iterator
                                                        + (em * NBINS + digit)
                                                    ).llvm_ptr,
                                                    cutlass.Int32(1),
                                                    sem="relaxed",
                                                    scope="cta",
                                                )
                        else:
                            for e in cutlass.range_constexpr(cute.size(logit)):
                                em, en = coords[e]
                                j = n0 + en
                                fl = cutlass.Int32(0)
                                if sMarked[em] != 0:
                                    if j >= sKs[em]:
                                        if j < sKe[em]:
                                            key = _order_key(logit[e])
                                            if key > sThr[em]:
                                                fl = cutlass.Int32(1)
                                            if key == sThr[em]:
                                                fl = cutlass.Int32(PACK)
                                sHist[em * BN + en] = fl
                            cute.arch.sync_threads()
                            for rr in cutlass.range_constexpr(BM // SCORE_WARPS):
                                row = warp * (BM // SCORE_WARPS) + rr
                                if sMarked[row] != 0:
                                    fs = []
                                    tot = cutlass.Int32(0)
                                    for c in cutlass.range_constexpr(4):
                                        fc = sHist[row * BN + 4 * lane + c]
                                        fs.append(fc)
                                        tot = tot + fc
                                    x = tot
                                    for sh in cutlass.range_constexpr(5):
                                        y = cute.arch.shuffle_sync_up(x, offset=1 << sh)
                                        if lane >= (1 << sh):
                                            x = x + y
                                    gt0 = sGt[row]
                                    eq0 = sEq[row]
                                    skip = sSkip[row]
                                    rs = sKs[row]
                                    run = x - tot
                                    for c in cutlass.range_constexpr(4):
                                        # of the keys equal to the cut, the
                                        # first `skip` lose the tie
                                        eq = eq0 + (run >> 16)
                                        eq_taken = eq - skip
                                        if eq_taken < 0:
                                            eq_taken = cutlass.Int32(0)
                                        slot = gt0 + (run & (PACK - 1)) + eq_taken
                                        j = n0 + 4 * lane + c
                                        if fs[c] == 1:
                                            mIdx[m0 + row, slot] = j - rs
                                        if fs[c] == PACK:
                                            if eq >= skip:
                                                mIdx[m0 + row, slot] = j - rs
                                        run = run + fs[c]
                                    cute.arch.sync_warp()
                                    if lane == 31:
                                        sGt[row] = gt0 + (x & (PACK - 1))
                                        sEq[row] = eq0 + (x >> 16)
                        cute.arch.sync_threads()

                if cutlass.const_expr(p < len(KEY_DIGITS)):
                    shift, mask, fixed, flip = KEY_DIGITS[p]
                    for row in cutlass.range(BM):
                        if sMarked[row] != 0:
                            need = sNeed[row]
                            own = sHist[row * NBINS + NBINS - 1 - tidx]
                            x = own
                            for sh in cutlass.range_constexpr(5):
                                y = cute.arch.shuffle_sync_up(x, offset=1 << sh)
                                if lane >= (1 << sh):
                                    x = x + y
                            if lane == 31:
                                sWarp[warp] = x
                            cute.arch.sync_threads()
                            before = cutlass.Int32(0)
                            for w in cutlass.range_constexpr(SCORE_WARPS):
                                c = sWarp[w]
                                if w < warp:
                                    before = before + c
                            incl = x + before
                            if incl >= need:
                                if incl - own < need:
                                    sRes[0] = NBINS - 1 - tidx
                                    sRes[1] = incl - own
                                    sRes[2] = own
                            cute.arch.sync_threads()
                            if tidx == 0:
                                sNeed[row] = need - sRes[1]
                                sSkip[row] = sRes[2] - (need - sRes[1])
                                sThr[row] = sThr[row] | ((sRes[0] ^ flip) << shift)
                            cute.arch.sync_threads()
