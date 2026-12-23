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

"""SM107 (Rubin) sparse MLA attention for 96 heads, D576 E4M3 Q and native E4M3 KV.

One query row is one token's 96 heads. Each row attends to the first ``lengths[row]`` entries
of its ``indices`` row (storage rows of a [rows, 576] pool; -1 and out-of-range entries are
masked). Output is BF16 ``softmax(q . k * softmax_scale) @ v * output_scale`` with
v = k[:512].

One CTA per query row is launched, and SMEM limits residency to one CTA per SM. Each CTA
serves its own row, then takes over not-yet-launched CTAs' rows through cluster launch
control (CLC); 64-key tiles:

  QK  S[head, key] = Q[head, :] . K[key, :]      M=128 (96 heads; rows 96..127 unused),
      N=64 keys. Q's 512 latent channels live in TMEM (A from TMEM: only K is fetched from
      SMEM); the 64 RoPE channels are one K64 block with A from SMEM.
  PV  O^T[d, head] += V^T[d, key] . P^T[key, head]  4 d-blocks x (M128, N96, K64); the
      d-blocks share P^T (K-major [head][key]) through the B collector.
  TMEM (576 columns): O^T 0..383 | Q latent 384..511 | S 512..575.
  SMEM: 4 KV stages (64 keys x 576 B), Q latent staging (reused as output staging),
  2 RoPE-Q A tiles, 3 P^T stages.

Warps: 0-2 / 4-6 softmax (row = head = TMEM lane, keys 0..31 / 32..63 of the tile);
8-11 correction + epilogue + Q-to-TMEM; 3, 7, 14, 15 KV gathers (16 rows each;
warp 3 also runs the CLC row scheduler); 12 MMA; 13 Q TMA loads. P is E4M3 scaled by
448 * 2**-headroom relative to a lazily updated per-head anchor (``headroom`` = the plan's
softmax_rescale_threshold_log2); O^T is rescaled only when an anchor moves.

``p_residual`` (AttentionTuning.fp8_probability_residual) also stores the E4M3 rounding
residual of P as E5M2 (3 more P^T stages) and, for tiles whose E4M3 P has subnormal entries or
entries flushed to zero with a nonzero residual, adds a second PV group with it. The headroom
shifts the E4M3 window down by T binades, so small probabilities of peaked rows fall into E4M3
subnormals or zero; the residual keeps them at E5M2 precision down to 2^-16, so a large T (rare
O^T rescales, whose TMEM store-back dominates T ~ 0) measured a lower maximum error than exact
rescaling on peaked inputs. Keys more than about 18.8 - T binades below the anchor (E4M3 zero)
keep only E5M2's 2 mantissa bits.

``scaled_pv`` serves exact rescaling (T = 0) without rescaling O^T: the row's reference is its
first exact maximum (log2 units), each tile's anchor is the reference plus the integer ceil of the
running maximum's lead over it, P = 448 * 2^(s - anchor), and PV is a block-scaled kind::mxf8f6f4
MMA whose P^T scale (UE8M0, per head and 32-key slot) is 2^(anchor - reference). O^T and the row
sum accumulate relative to the reference, so each "rescale" is applied inside the MMA and the
epilogue's 1/sum cancels the reference. The integer offset moves a later row maximum off the E4M3
grid point 448 by up to one binade, which costs peaked rows their dominant key's precision; with
``p_residual`` the E5M2 residual is added for tiles where a softmax warp's largest P exceeds 10 % of
its key half's running sum (about 5 % of the row's), which measured a lower maximum error than the
exact path on peaked inputs.
A reference that falls REF_MOVE_BINADES (32) behind the anchor moves to the new exact maximum with
a classic O^T rescale, which bounds O^T and the sum (relative to the reference) by 2^32 times their
exact-path range.
TMEM is full at 576 columns, so Q latent channels 448..511 join the RoPE-Q SMEM A tile (Q[448:576])
and their columns hold the scale factors: O^T 0..383 | Q 384..495 | SFA 496..499 | SFB 500..511
(one 4-column chunk per P stage) | S 512..575.
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
import cutlass.utils.blackwell_helpers as sm100h
from cutlass.experimental import primitives as prims
from cutlass.tensor_utils import LayoutEnum

from .....device.softmax import NEG_FLT_MAX
from ..device.math import FP8_E4M3_MAX
from .config import (
    BARRIER_OFFSET,
    BARRIER_SLOTS,
    BARRIERS,
    D_QK,
    D_ROPE,
    D_V,
    EPI_STAGES,
    EPI_TILE,
    GATHER_WARPS,
    HEADS,
    KB,
    KT,
    KV_STAGES,
    MMA_WARP,
    O_COL0,
    P_STAGES,
    Q_COL0,
    QLOAD_WARP,
    REF_MOVE_BINADES,
    ROWS_PER_GATHER,
    S_COL0,
    SFA_COL,
    SFB_COL,
    THREADS,
    TMEM_COLS,
    TOK_RING,
)
from .gather import gather8_rows, tma_load_rows
from .scheduler import active_length, next_row_id, publish_next_row, row_length


@cute.jit
def masked_row_max(sc, mask):
    """Maximum of the valid scores; invalid scores become -inf."""
    hm = -cutlass.Float32.inf
    for j in cutlass.range_constexpr(32):
        if ((mask >> j) & 1) == 0:
            sc[j] = -cutlass.Float32.inf
        hm = cute.arch.fmax(hm, sc[j])
    return hm


def q_tail_cols(scaled_pv):
    """Q channels of the SMEM A tile: RoPE only, or Q[448:576] with ``scaled_pv``."""
    return 2 * D_ROPE if scaled_pv else D_ROPE


def q_tmem_kblocks(scaled_pv):
    return (D_QK - q_tail_cols(scaled_pv)) // KB


@cute.jit
def copy_q_to_tmem(
    sqs, row, qbytes, tptr, sub_layout, tst, st_thr, ov, scaled_pv: cutlass.Constexpr
):
    """Copy query row ``row`` (a head) of the latent staging tile into the Q TMEM columns."""
    if row < HEADS:
        if cutlass.const_expr(scaled_pv):
            # Channels 384..447 into 16 columns (448..511 are in the SMEM A tile).
            src = cute.local_tile(sqs, (1, 64), (row, 6))
            cute.autovec_copy(
                src, cute.make_tensor(qbytes.iterator, cute.make_layout((1, 64)))
            )
            qw = cute.recast_tensor(qbytes, cutlass.Int32)
            addr = (tptr + Q_COL0 + 96).toint() + (((row // 32) * 32) << 16)
            prims.tcgen05_st(
                "32x32b",
                prims.make_tmem_ptr(addr, cutlass.Int8),
                cutlass.Vector.from_elements([qw[k] for k in range(16)], cutlass.Int32),
            )
        for c in cutlass.range_constexpr(3 if scaled_pv else 4):
            src = cute.local_tile(sqs, (1, 128), (row, c))
            cute.autovec_copy(
                src, cute.make_tensor(qbytes.iterator, cute.make_layout((1, 128)))
            )
            qw = cute.recast_tensor(qbytes, cutlass.Float32)
            dstq = cute.make_tensor(tptr + Q_COL0 + 32 * c, sub_layout)
            cute.copy(
                tst, cute.make_tensor(qw.iterator, ov.layout), st_thr.partition_D(dstq)
            )


@cute.jit
def serve_corrections_until(
    done,
    done_parity,
    corr_req,
    corr_done,
    ncorr,
    creq,
    tid,
    alpha,
    tptr,
    sub_layout,
    tld,
    tst,
    ld_thr,
    st_thr,
    ov,
):
    """Rescale O^T for each correction the MMA warp requests until ``done`` completes its
    phase ``done_parity``; returns the updated correction count."""
    pending = cutlass.Int32(1)
    while pending != 0:
        # One thread polls (no SMEM flood); the warpgroup meets on a hardware barrier.
        if tid == 256:
            code = cutlass.Int32(0)
            while code == 0:
                if cute.arch.mbarrier_test_wait(corr_req, ncorr % 2):
                    code = cutlass.Int32(1)
                else:
                    if cute.arch.mbarrier_test_wait(done, done_parity):
                        code = cutlass.Int32(2)
            creq[1] = code
        cute.arch.barrier(barrier_id=5, number_of_threads=128)
        code = creq[1]
        cute.arch.barrier(barrier_id=5, number_of_threads=128)
        if code == 1:
            cute.arch.mbarrier_wait(corr_req, ncorr % 2)
            prims.tcgen05_fence("after")
            ps = creq[0]
            # Column group outermost: its 32 alphas stay live across the four d-blocks
            # (all 96 at once would exceed the 128-register budget and spill).
            for cc in cutlass.range_constexpr(3):
                for blk in cutlass.range_constexpr(4):
                    ot = cute.make_tensor(
                        tptr + O_COL0 + blk * HEADS + cc * 32, sub_layout
                    )
                    cute.copy(tld, ld_thr.partition_S(ot), ov)
                    cute.arch.fence_view_async_tmem_load()
                    for j in cutlass.range_constexpr(32):
                        ov[j] = ov[j] * alpha[cc * 32 + j, ps]
                    cute.copy(tst, ov, st_thr.partition_D(ot))
            cute.arch.fence_view_async_tmem_store()
            prims.tcgen05_fence("before")
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(corr_done)
            ncorr = ncorr + 1
        else:
            cute.arch.mbarrier_wait(done, done_parity)
            pending = cutlass.Int32(0)
    return ncorr


@cute.kernel
def row_persistent_sparse_mla_kernel(
    q,
    pool,
    indices,
    lengths,
    out,
    qk_log2_scale,
    norm_scale,
    top_k_static: cutlass.Constexpr,
    headroom: cutlass.Constexpr,
    enable_pdl: cutlass.Constexpr,
    p_residual: cutlass.Constexpr,
    scaled_pv: cutlass.Constexpr,
    qk_tmem,
    qk_smem,
    pv_fill,
    pv_use,
    pv_last,
    pv2_fill,
    pv2_use,
    pv2_last,
    sub_mma,
    kv_layout,
    rope_layout,
    qstage_layout,
    qrope_layout,
    p_layout,
    qtmem_layout,
    epi_layout,
    gather_atom,
    gather_tensor,
    rope_atom,
    rope_tensor,
    qmain_atom,
    qmain_coords,
    qrope_atom,
    qrope_coords,
    out_atom,
    out_coords,
    sfa_smem_layout,
    sfb_smem_layout,
    sfa_tmem_layout,
    sfb_tmem_layout,
):
    cta, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tid % 32
    top_k = indices.shape[1]
    pool_rows = pool.shape[0]
    num_tokens = q.shape[0]  # query rows (each row = one token's 96 heads)
    fp8 = q.element_type
    # P = 448 * 2**-headroom * 2**(score - anchor): at most 448 while the anchor lags the row
    # maximum by up to ``headroom`` binades (MLAAttentionTuning.softmax_rescale_threshold_log2).
    log2_p = math.log2(FP8_E4M3_MAX) - headroom
    qa_cols = q_tail_cols(scaled_pv)
    e8 = cutlass.Float8E8M0FNU

    smem = cutlass.memory.SmemAllocator()
    skv = smem.allocate_tensor(
        fp8,
        cute.append(kv_layout.outer, cute.make_layout(KV_STAGES, stride=KT * D_V)),
        1024,
        kv_layout.inner,
    )
    srope = smem.allocate_tensor(
        fp8,
        cute.append(rope_layout.outer, cute.make_layout(KV_STAGES, stride=KT * D_ROPE)),
        1024,
        rope_layout.inner,
    )
    sqs = smem.allocate_tensor(
        fp8, qstage_layout.outer, 1024, qstage_layout.inner
    )  # (96, 512)
    # Two RoPE-Q A tiles of 128 rows each: TMA fills rows 0-95 and the M128 MMA also
    # reads rows 96-127 (S rows of the padding heads, never used), which nothing writes.
    qr_storage = smem.allocate_array(fp8, 2 * 128 * qa_cols, byte_alignment=1024)
    sqr = cute.make_tensor(
        cute.recast_ptr(qr_storage, qrope_layout.inner, fp8),
        cute.append(qrope_layout.outer, cute.make_layout(2, stride=128 * qa_cols)),
    )
    sp = smem.allocate_tensor(
        fp8,
        cute.append(p_layout.outer, cute.make_layout(P_STAGES, stride=HEADS * KT)),
        1024,
        p_layout.inner,
    )
    sp2 = sp
    if cutlass.const_expr(p_residual):
        # E5M2 rounding residual of P, the B operand of the second PV group.
        sp2 = smem.allocate_tensor(
            cutlass.Float8E5M2,
            cute.append(p_layout.outer, cute.make_layout(P_STAGES, stride=HEADS * KT)),
            1024,
            p_layout.inner,
        )
    selected = smem.allocate_tensor(cutlass.Int32, cute.make_layout((KT, KV_STAGES)))
    vmask = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4, KV_STAGES)))
    halfmax = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout((HEADS, 2, 2))
    )  # head, half, parity
    alpha = smem.allocate_tensor(cutlass.Float32, cute.make_layout((HEADS, P_STAGES)))
    cflag = smem.allocate_tensor(cutlass.Int32, cute.make_layout((3, P_STAGES)))
    rflag = cflag
    if cutlass.const_expr(p_residual):
        # Per (quadrant, key half, P stage): PV adds the residual (T > 0: the tile has
        # subnormal or flushed E4M3 P; scaled PV: it has a dominant key).
        rflag = smem.allocate_tensor(cutlass.Int32, cute.make_layout((3, 2, P_STAGES)))
    hsum = smem.allocate_tensor(cutlass.Float32, cute.make_layout((HEADS, 2)))
    # Per-head 1/sum (times the output scale), double-buffered by row parity: softmax may
    # finish a short next row before the epilogue has read this one.
    norm = smem.allocate_tensor(cutlass.Float32, cute.make_layout((HEADS, 2)))
    creq = smem.allocate_tensor(
        cutlass.Int32, cute.make_layout(2)
    )  # [0]=P stage, [1]=event code
    bars = smem.allocate_array(cutlass.Int64, BARRIER_SLOTS)
    tok_ring = smem.allocate_tensor(cutlass.Int32, cute.make_layout(TOK_RING))
    clc_resp = smem.allocate_array(cutlass.Int32, 4, byte_alignment=16)
    # Scale factors (scaled_pv): V^T's (all 2^0) and P^T's per P stage, one 512 B chunk each.
    sSFA = sp
    sSFB = sp
    if cutlass.const_expr(scaled_pv):
        sSFA = smem.allocate_tensor(e8, sfa_smem_layout, 1024)
        sSFB = smem.allocate_tensor(e8, sfb_smem_layout, 1024)
    kv_ready = bars + BARRIER_OFFSET["kv_ready"]
    kv_free = bars + BARRIER_OFFSET["kv_free"]
    s_ready = bars + BARRIER_OFFSET["s_ready"]
    s_free = bars + BARRIER_OFFSET["s_free"]
    p_ready = bars + BARRIER_OFFSET["p_ready"]
    p_free = bars + BARRIER_OFFSET["p_free"]
    corr_req = bars + BARRIER_OFFSET["corr_req"]
    corr_done = bars + BARRIER_OFFSET["corr_done"]
    o_ready = bars + BARRIER_OFFSET["o_ready"]
    o_free = bars + BARRIER_OFFSET["o_free"]
    q_stage_ready = bars + BARRIER_OFFSET["q_stage_ready"]
    q_stage_free = bars + BARRIER_OFFSET["q_stage_free"]
    q_tmem_ready = bars + BARRIER_OFFSET["q_tmem_ready"]
    q_tmem_free = bars + BARRIER_OFFSET["q_tmem_free"]
    qr_ready = bars + BARRIER_OFFSET["qr_ready"]
    qr_free = bars + BARRIER_OFFSET["qr_free"]
    norm_ready = bars + BARRIER_OFFSET["norm_ready"]
    tok_full = bars + BARRIER_OFFSET["tok_full"]
    clc_bar = bars + BARRIER_OFFSET["clc"]

    if tid == 0:
        for name, stages, arrivals, _ in BARRIERS:
            for s in cutlass.range_constexpr(stages):
                cute.arch.mbarrier_init(bars + BARRIER_OFFSET[name] + s, arrivals)
    cute.arch.mbarrier_init_fence()
    tmem = cutlass.memory.TmemAllocator(
        barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS),
        arch="sm_107",
    )
    tmem.allocate(TMEM_COLS)
    tmem.wait_for_alloc()
    tmem.relinquish_alloc_permit()
    cute.arch.sync_threads()
    if tid == 32 * GATHER_WARPS[0]:
        # The scheduler's first CLC query (row 1 of this CTA) reads no global memory,
        # so it overlaps the preceding grid.
        cute.arch.mbarrier_arrive_and_expect_tx(clc_bar, 16)
        cute.arch.issue_clc_query(clc_bar, clc_resp)
    if cutlass.const_expr(enable_pdl):
        # Everything above touches only SMEM, TMEM and grid-constant TMA descriptors;
        # every role reads the inputs (Q, pool, indices, lengths) after this wait.
        prims.griddepcontrol(kind=prims.GridDepAction.WAIT)
    tptr = tmem.retrieve_ptr(cutlass.Float32)
    sub_layout = sub_mma.make_fragment_C(sub_mma.partition_shape_C((128, 32))).layout

    is_softmax = (warp < 8) & ((warp % 4) != 3)
    if is_softmax:
        # ---------------------------------------------------------------- softmax
        half = warp // 4  # key half of the tile
        qd = warp % 4  # lane quadrant: heads 32*qd .. 32*qd+31
        head = qd * 32 + lane
        red_atom = cute.make_copy_atom(
            tcgen05.LdRed32x32bOp(
                tcgen05.Repetition.x32, redOp=tcgen05.TmemLoadRedOp.MAX, nan=True
            ),
            cutlass.Float32,
        )
        probe = cute.make_tensor(tptr + S_COL0 + half * 32, sub_layout)
        tred = tcgen05.make_tmem_copy(red_atom, probe)
        thr = tred.get_slice(qd * 32 + lane)
        coords = thr.partition_D(
            sub_mma.get_slice(0).partition_C(cute.make_identity_tensor((128, 32)))
        )
        sc = cute.make_rmem_tensor(coords.shape, cutlass.Float32)
        smax = cute.make_rmem_tensor(
            cute.make_layout((1, coords.shape[1], coords.shape[2])), cutlass.Float32
        )
        pk = cute.make_rmem_tensor(32, fp8)
        pk2 = cute.make_rmem_tensor(32, cutlass.Float8E5M2)
        sfb8 = cute.make_tensor(
            cute.recast_ptr(sSFB.iterator, dtype=cutlass.Uint8),
            cute.make_layout(512 * P_STAGES),
        )
        g = cutlass.Int32(0)
        sl_n = row_length(lengths, cta, num_tokens)
        tok = cta
        kt = cutlass.Int32(0)
        while tok < num_tokens:
            sl = sl_n
            active = active_length(sl, top_k)
            tiles = max(1, cute.ceil_div(active, KT))
            # Running anchor in dot-product units: exponents are (s - anchor) * scale, so large
            # scales cannot cancel. It moves only when a tile maximum exceeds it by ``headroom``
            # binades, and only then is O^T rescaled.
            a_init = cutlass.Float32(NEG_FLT_MAX)
            anchor = a_init
            lsum = cutlass.Float32(0.0)
            # scaled_pv: running maximum m2 and the integer reference r2 (log2 units; r2 unset = a_init).
            m2 = a_init
            r2 = a_init
            e2 = cutlass.Float32(0.0)
            for _i in cutlass.range(tiles, unroll=1):
                ks = g % KV_STAGES
                ps = g % P_STAGES
                par = g % 2
                # The tile's validity masks, published by the gather warps' kv_ready(g)
                # release; acquired before the QK wait, off the S chain. kv_ready(g) cannot
                # run a phase ahead: its stage is refilled only after PV(g), which needs P(g).
                cute.arch.mbarrier_wait(kv_ready + ks, (g // KV_STAGES) % 2)
                m_lo = vmask[2 * half, ks]
                m_hi = vmask[2 * half + 1, ks]
                cute.arch.mbarrier_wait(s_ready, g % 2)
                prims.tcgen05_fence("after")
                cute.copy(tred, thr.partition_S(probe), (sc, smax))
                cute.arch.fence_view_async_tmem_load()
                prims.tcgen05_fence("before")
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(s_free)
                hm = smax[0]
                mask = m_lo | (m_hi << 16)
                partial = cutlass.Int32(0)
                if mask != -1:
                    partial = cutlass.Int32(1)
                # A 0/1-trip loop instead of an if: ptxas if-converts the branch into ~300
                # predicated instructions that the all-valid path would execute (R100,
                # 32 x 4096 rows of top-k 2048: 16.3 ms with the if, 11.7 ms with the loop).
                for _r in cutlass.range(cute.arch.make_warp_uniform(partial), unroll=1):
                    hm = masked_row_max(sc, mask)
                # Exact row maximum: combine the two key halves of this head.
                halfmax[head, half, par] = hm
                cute.arch.barrier(barrier_id=2 + qd, number_of_threads=64)
                other = halfmax[head, 1 - half, par]
                text = cute.arch.fmax(hm, other)
                a_j = cutlass.Float32(1.0)
                if cutlass.const_expr(scaled_pv):
                    m2 = cute.arch.fmax(m2, text * qk_log2_scale)
                    seen = m2 > cutlass.Float32(NEG_FLT_MAX * 0.5)
                    # The reference is the exact row maximum when it is set, so that maximum's P is
                    # 448 exactly as on the exact path; anchors stay on its integer grid r2 + e2.
                    if seen & (r2 == a_init):
                        r2 = m2
                    e2 = cutlass.Float32(0.0)
                    if seen:
                        e2 = cute.math.ceil(m2 - r2)
                    # Reference move once the anchor is REF_MOVE_BINADES ahead (keeps scale / sum a
                    # normal float): to the new exact maximum, rescaling O^T and the sum by 2^(r2 - m2).
                    need = e2 > cutlass.Float32(REF_MOVE_BINADES)
                    if need:
                        a_j = cute.math.exp2(r2 - m2, fastmath=True)
                        r2 = m2
                        e2 = cutlass.Float32(0.0)
                    a2 = r2 + e2
                    lsum = lsum * a_j
                    # Before any valid key the anchor stays finite (a2 / scale would overflow and
                    # turn masked -inf scores into NaN on the large-anchor path below).
                    anchor = a_init
                    if seen:
                        anchor = a2 / qk_log2_scale
                    a_s = a2
                    bias = cutlass.Float32(math.log2(FP8_E4M3_MAX)) - a2
                    # The large-anchor path below replaces bias; the dominance test keeps this one.
                    bias_spv = bias
                else:
                    new = anchor
                    if (text - anchor) * qk_log2_scale > cutlass.Float32(headroom):
                        new = text
                    need = (anchor != a_init) & (new != anchor)
                    if need:
                        a_j = cute.math.exp2(
                            (anchor - new) * qk_log2_scale, fastmath=True
                        )
                    lsum = lsum * a_j
                    anchor = new
                    # Exponent = s * scale + (log2_p - anchor * scale): one FFMA, exact to 2^-11
                    # while |anchor * scale| <= 4096. Beyond that (huge scales, or a still-initial
                    # anchor after fully masked tiles) the warp subtracts the anchor first.
                    a_s = anchor * qk_log2_scale
                    bias = cutlass.Float32(log2_p) - a_s
                big = cutlass.Int32(0)
                if cute.arch.vote_any_sync(
                    (a_s > cutlass.Float32(4096.0)) | (a_s < cutlass.Float32(-4096.0))
                ):
                    big = cutlass.Int32(1)
                for _r in cutlass.range(cute.arch.make_warp_uniform(big), unroll=1):
                    for j in cutlass.range_constexpr(16):
                        sc[2 * j], sc[2 * j + 1] = cute.arch.add_packed_f32x2(
                            (sc[2 * j], sc[2 * j + 1]), (-anchor, -anchor)
                        )
                    bias = cutlass.Float32(log2_p)
                    if cutlass.const_expr(scaled_pv):
                        bias = cutlass.Float32(math.log2(FP8_E4M3_MAX))
                for j in cutlass.range_constexpr(16):
                    sc[2 * j], sc[2 * j + 1] = cute.arch.fma_packed_f32x2(
                        (sc[2 * j], sc[2 * j + 1]),
                        (qk_log2_scale, qk_log2_scale),
                        (bias, bias),
                    )
                for j in cutlass.range_constexpr(32):
                    sc[j] = cute.math.exp2(sc[j], fastmath=True)
                part = cutlass.Float32(0.0)
                for j in cutlass.range_constexpr(32):
                    part = part + sc[j]
                if cutlass.const_expr(scaled_pv):
                    part = part * cute.math.exp2(e2, fastmath=True)
                lsum = lsum + part
                pk.store(sc.load().to(fp8))
                if cutlass.const_expr(p_residual):
                    # P = E4M3(P) + E5M2(P - E4M3(P)): the residual is at most 2^-4 |P|, or the
                    # E4M3 subnormal step, and E5M2 holds it down to 2^-16.
                    pk_v = cute.make_tensor(pk.iterator, cute.make_layout(sc.shape))
                    pk2_v = cute.make_tensor(pk2.iterator, cute.make_layout(sc.shape))
                    pk2_v.store(
                        (sc.load() - pk_v.load().to(cutlass.Float32)).to(
                            cutlass.Float8E5M2
                        )
                    )
                # Correction requests (half 0 owns the alpha write for its head).
                anyneed = cute.arch.vote_any_sync(need)
                if g >= P_STAGES:
                    cute.arch.mbarrier_wait(p_free + ps, ((g // P_STAGES) % 2) ^ 1)
                if cutlass.const_expr(scaled_pv):
                    # UE8M0 2^e2 of (head, 32-key slot = half) in stage ps: byte
                    # 16 * (n % 32) + 4 * (n // 32) + slot of the BlockScaledBasicChunk.
                    sfb8[ps * 512 + 16 * lane + 4 * qd + half] = (
                        cutlass.Int32(e2) + cutlass.Int32(127)
                    ).to(cutlass.Uint8)
                if half == 0:
                    alpha[head, ps] = a_j
                    if lane == 0:
                        cflag[qd, ps] = cutlass.Int32(0)
                        if anyneed:
                            cflag[qd, ps] = cutlass.Int32(1)
                if cutlass.const_expr(p_residual and scaled_pv):
                    # Dominant keys: this half's largest P (reference units) > 10 % of its running sum.
                    pmx = cute.math.exp2(
                        hm * qk_log2_scale + bias_spv + e2, fastmath=True
                    )
                    dom = cute.arch.vote_any_sync(pmx > cutlass.Float32(0.1) * lsum)
                    if lane == 0:
                        rflag[qd, half, ps] = cutlass.Int32(0)
                        if dom:
                            rflag[qd, half, ps] = cutlass.Int32(1)
                elif cutlass.const_expr(p_residual):
                    # The residual matters where E4M3 P is subnormal or rounded to zero (bytes 0..7
                    # for P >= 0): that is where a headroom of T binades costs precision. A zero
                    # byte counts only with a nonzero residual, so all-zero tiles stay skipped.
                    # SWAR over the 32 bytes: E4M3 bytes are <= 0x7E and the residual magnitude
                    # <= 0x7F, so no byte carries into the next.
                    pw = cute.recast_tensor(pk, cutlass.Uint32)
                    rw = cute.recast_tensor(pk2, cutlass.Uint32)
                    acc = cutlass.Uint32(0)
                    for k in cutlass.range_constexpr(8):
                        w = pw[k]
                        r = rw[k] & cutlass.Uint32(0x7F7F7F7F)
                        acc = acc | (
                            (~(w + cutlass.Uint32(0x78787878)))
                            & (
                                (w + cutlass.Uint32(0x7F7F7F7F))
                                | (r + cutlass.Uint32(0x7F7F7F7F))
                            )
                        )
                    sub = cute.arch.vote_any_sync(
                        (acc & cutlass.Uint32(0x80808080)) != cutlass.Uint32(0)
                    )
                    if lane == 0:
                        rflag[qd, half, ps] = cutlass.Int32(0)
                        if sub:
                            rflag[qd, half, ps] = cutlass.Int32(1)
                dst = cute.local_tile(sp[None, None, ps], (1, 32), (head, half))
                cute.autovec_copy(
                    cute.make_tensor(pk.iterator, cute.make_layout((1, 32))), dst
                )
                if cutlass.const_expr(p_residual):
                    dst2 = cute.local_tile(sp2[None, None, ps], (1, 32), (head, half))
                    cute.autovec_copy(
                        cute.make_tensor(pk2.iterator, cute.make_layout((1, 32))), dst2
                    )
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(p_ready + ps)
                g = g + 1
            hsum[head, half] = lsum
            cute.arch.barrier(barrier_id=2 + qd, number_of_threads=64)
            if half == 0:
                tot = hsum[head, 0] + hsum[head, 1]
                nv = cutlass.Float32(0.0)
                if tot > 0:
                    nv = norm_scale / tot
                norm[head, kt % 2] = nv
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(norm_ready + kt % 2)
            tok_n = next_row_id(kt + 1, cta, tok_ring, tok_full)
            sl_n = row_length(lengths, tok_n, num_tokens)
            kt = kt + 1
            tok = tok_n

    elif (warp >= 8) & (warp < 12):
        # ---------------------------------------------------------------- correction / epilogue / Q->TMEM
        # Event loop: corrections are requested by the MMA warp (rare); Q latent moves into TMEM
        # after each token's last QK; the epilogue streams O through the Q staging buffer + TMA.
        qd = warp - 8
        row = qd * 32 + lane  # TMEM lane
        ld_atom = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), cutlass.Float32
        )
        st_atom = cute.make_copy_atom(
            tcgen05.St32x32bOp(tcgen05.Repetition.x32), cutlass.Float32
        )
        probe = cute.make_tensor(tptr, sub_layout)
        tld = tcgen05.make_tmem_copy(ld_atom, probe)
        tst = tcgen05.make_tmem_copy(st_atom, probe)
        ld_thr = tld.get_slice(row)
        st_thr = tst.get_slice(row)
        coords = ld_thr.partition_D(
            sub_mma.get_slice(0).partition_C(cute.make_identity_tensor((128, 32)))
        )
        ov = cute.make_rmem_tensor(coords.shape, cutlass.Float32)
        qbytes = cute.make_rmem_tensor(128, fp8)
        ncorr = cutlass.Int32(0)
        t_iter = cutlass.Int32(0)
        # Epilogue copies: TMEM 16x256b loads give each thread 2-column fragments that stmatrix
        # (.trans) writes as 16-byte d-contiguous rows of the M-major staging tile.
        acc_l = pv_fill.make_fragment_C(pv_fill.partition_shape_C((128, HEADS))).layout
        acc_blk0 = cute.make_tensor(tptr + O_COL0, acc_l)[((None, None), 0, 0)]
        t2r_atom = sm100h.get_tmem_load_op(
            (128, HEADS, KB),
            LayoutEnum.COL_MAJOR,
            cutlass.BFloat16,
            cutlass.Float32,
            EPI_TILE,
            False,
        )
        tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, acc_blk0)
        thr_t2r = tiled_t2r.get_slice(row)
        tTR_c = thr_t2r.partition_D(cute.make_identity_tensor(EPI_TILE))
        tTR_r = cute.make_rmem_tensor(tTR_c.shape, cutlass.Float32)
        tTR_rC = cute.make_rmem_tensor(tTR_c.shape, cutlass.BFloat16)
        r2s_atom = sm100h.get_smem_store_op(
            LayoutEnum.COL_MAJOR, cutlass.BFloat16, cutlass.Float32, tiled_t2r
        )
        tiled_r2s = cute.make_tiled_copy_D(r2s_atom, tiled_t2r)
        thr_r2s = tiled_r2s.get_slice(row)
        s_epi = cute.make_tensor(
            cute.recast_ptr(sqs.iterator, epi_layout.inner, cutlass.BFloat16),
            epi_layout.outer,
        )
        tRS_s = thr_r2s.partition_D(s_epi)
        tRS_r = tiled_r2s.retile(tTR_rC)
        bSG_s, bSG_g = cpasync.tma_partition(
            out_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(s_epi, 0, 2),
            cute.group_modes(cute.flat_divide(out_coords, EPI_TILE), 0, 2),
        )
        nrm_t = cute.make_rmem_tensor(tTR_c.shape, cutlass.Float32)
        if cta < num_tokens:
            cute.arch.mbarrier_wait(q_stage_ready, 0)
            copy_q_to_tmem(
                sqs, row, qbytes, tptr, sub_layout, tst, st_thr, ov, scaled_pv
            )
            cute.arch.fence_view_async_tmem_store()
            prims.tcgen05_fence("before")
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(q_tmem_ready)
                cute.arch.mbarrier_arrive(q_stage_free)
        tok = cta
        kt = cutlass.Int32(0)
        while tok < num_tokens:
            # ---- phase A: wait for the token's last QK, serving corrections meanwhile.
            ncorr = serve_corrections_until(
                q_tmem_free,
                t_iter % 2,
                corr_req,
                corr_done,
                ncorr,
                creq,
                tid,
                alpha,
                tptr,
                sub_layout,
                tld,
                tst,
                ld_thr,
                st_thr,
                ov,
            )
            tok_n = next_row_id(kt + 1, cta, tok_ring, tok_full)
            if tok_n < num_tokens:
                cute.arch.mbarrier_wait(q_stage_ready, (t_iter + 1) % 2)
                # The last QK of this row (q_tmem_free, observed above) precedes the overwrite.
                prims.tcgen05_fence("after")
                copy_q_to_tmem(
                    sqs, row, qbytes, tptr, sub_layout, tst, st_thr, ov, scaled_pv
                )
                cute.arch.fence_view_async_tmem_store()
                prims.tcgen05_fence("before")
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(q_tmem_ready)
            # ---- phase B: wait for the token's last PV, serving corrections meanwhile.
            ncorr = serve_corrections_until(
                o_ready,
                t_iter % 2,
                corr_req,
                corr_done,
                ncorr,
                creq,
                tid,
                alpha,
                tptr,
                sub_layout,
                tld,
                tst,
                ld_thr,
                st_thr,
                ov,
            )
            slot = t_iter % 2
            cute.arch.mbarrier_wait(norm_ready + slot, (t_iter // 2) % 2)
            # Every warp must have finished reading Q(t+1) from the staging buffer before any
            # warp overwrites it with output.
            cute.arch.barrier(barrier_id=5, number_of_threads=128)
            prims.tcgen05_fence("after")
            # ---- epilogue: O^T block -> normalized BF16 (stmatrix.trans) -> M-major staging -> TMA.
            # The fragment's heads are the same in every d-block: fetch their norms once.
            for i in cutlass.range_constexpr(cute.size(nrm_t)):
                nrm_t[i] = norm[tTR_c[i][1], slot]

            for blk in cutlass.range_constexpr(4):
                st = blk % EPI_STAGES
                acc = cute.make_tensor(tptr + O_COL0 + blk * HEADS, acc_l)[
                    ((None, None), 0, 0)
                ]
                cute.copy(tiled_t2r, thr_t2r.partition_S(acc), tTR_r)
                cute.arch.fence_view_async_tmem_load()
                if cutlass.const_expr(blk == 3):
                    prims.tcgen05_fence("before")
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(o_free)
                tTR_rC.store((tTR_r.load() * nrm_t.load()).to(cutlass.BFloat16))
                cute.copy(tiled_r2s, tRS_r, tRS_s[(None, None, None, st)])
                cute.arch.fence_view_async_shared()
                cute.arch.barrier(barrier_id=5, number_of_threads=128)
                if warp == 8:
                    cute.copy(out_atom, bSG_s[(None, st)], bSG_g[(None, blk, tok)])
                    cute.arch.cp_async_bulk_commit_group()
                    if cutlass.const_expr(blk < 3):
                        # The next block reuses the other stage: its previous store must have read it.
                        cute.arch.cp_async_bulk_wait_group(EPI_STAGES - 1, read=True)
                if cutlass.const_expr(blk < 3):
                    cute.arch.barrier(barrier_id=5, number_of_threads=128)
            if warp == 8:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
            cute.arch.barrier(barrier_id=5, number_of_threads=128)
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(q_stage_free)
            t_iter = t_iter + 1
            kt = kt + 1
            tok = tok_n

    elif warp == MMA_WARP:
        # ---------------------------------------------------------------- MMA
        qkt = qk_tmem.get_slice(0)
        qks = qk_smem.get_slice(0)
        pv = pv_fill.get_slice(0)
        tQ = cute.make_tensor(
            cute.recast_ptr(tptr + Q_COL0, dtype=fp8), qtmem_layout.outer
        )
        tCrQ = cute.make_tensor(tQ.iterator, qk_tmem.make_fragment_A(tQ).layout)
        s_layout = qk_tmem.make_fragment_C(qk_tmem.partition_shape_C((128, KT))).layout
        o_layout = pv_fill.make_fragment_C(
            pv_fill.partition_shape_C((128, HEADS))
        ).layout
        sacc = cute.make_tensor(tptr + S_COL0, s_layout)
        tsfa = sacc
        if cutlass.const_expr(scaled_pv):
            # V^T scales are 2^0 (UE8M0 127): written once and copied to TMEM SFA.
            ua = cute.make_tensor(
                cute.recast_ptr(sSFA.iterator, dtype=cutlass.Uint8),
                cute.make_layout(cute.cosize(sfa_smem_layout)),
            )
            na = cute.cosize(sfa_smem_layout) // 32
            for k in cutlass.range_constexpr(na):
                ua[lane * na + k] = cutlass.Uint8(127)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            cp_a = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), e8)
            tsfa = cute.make_tensor(
                cute.recast_ptr(tptr + SFA_COL, dtype=e8), sfa_tmem_layout
            )
            s2t_a = tcgen05.make_s2t_copy(cp_a, cute.filter_zeros(tsfa))
            thr_a = s2t_a.get_slice(0)
            src_a = tcgen05.get_s2t_smem_desc_tensor(
                s2t_a,
                thr_a.partition_S(
                    tcgen05.append_s2t_broadcast_mode(cp_a.op, cute.filter_zeros(sSFA))
                ),
            )
            cute.copy(
                s2t_a,
                src_a[(None, None, None, None, 0)],
                thr_a.partition_D(cute.filter_zeros(tsfa)),
            )
        g = cutlass.Int32(0)
        t_iter = cutlass.Int32(0)
        ncorr = cutlass.Int32(0)
        sl_n = row_length(lengths, cta, num_tokens)
        tok = cta
        kt = cutlass.Int32(0)
        while tok < num_tokens:
            sl = sl_n
            active = active_length(sl, top_k)
            tiles = max(1, cute.ceil_div(active, KT))
            qb = t_iter % 2
            cute.arch.mbarrier_wait(q_tmem_ready, t_iter % 2)
            cute.arch.mbarrier_wait(qr_ready + qb, (t_iter // 2) % 2)
            qra = qks.make_fragment_A(qks.partition_A(sqr[None, None, qb]))
            for i in cutlass.range(tiles + 1, unroll=1):
                if i < tiles:
                    ks = g % KV_STAGES
                    cute.arch.mbarrier_wait(kv_ready + ks, (g // KV_STAGES) % 2)
                    if g > 0:
                        cute.arch.mbarrier_wait(s_free, (g - 1) % 2)
                    # Orders this QK after softmax's TMEM loads of the previous S (s_free) and the
                    # correction warps' Q stores (q_tmem_ready).
                    prims.tcgen05_fence("after")
                    kb_main = qkt.make_fragment_B(qkt.partition_B(skv[None, None, ks]))
                    kb_rope = qks.make_fragment_B(
                        qks.partition_B(srope[None, None, ks])
                    )
                    tiled = cute.make_tiled_mma(qk_tmem.op)
                    tiled.set(tcgen05.Field.ACCUMULATE, False)
                    for kb in cutlass.range_constexpr(q_tmem_kblocks(scaled_pv)):
                        cute.gemm(
                            tiled,
                            sacc,
                            tCrQ[None, None, kb, 0],
                            kb_main[None, None, kb],
                            sacc,
                        )
                        tiled.set(tcgen05.Field.ACCUMULATE, True)
                    tiled_r = cute.make_tiled_mma(qk_smem.op)
                    tiled_r.set(tcgen05.Field.ACCUMULATE, True)
                    if cutlass.const_expr(scaled_pv):
                        # Q[448:512] (A from SMEM) with K's last latent block, then RoPE.
                        cute.gemm(
                            tiled_r,
                            sacc,
                            qra[None, None, 0],
                            kb_main[None, None, D_V // KB - 1],
                            sacc,
                        )
                        cute.gemm(
                            tiled_r,
                            sacc,
                            qra[None, None, 1],
                            kb_rope[None, None, 0],
                            sacc,
                        )
                    else:
                        cute.gemm(
                            tiled_r,
                            sacc,
                            qra[None, None, 0],
                            kb_rope[None, None, 0],
                            sacc,
                        )
                    with cute.arch.elect_one():
                        tcgen05.commit(s_ready)
                    if i == tiles - 1:
                        with cute.arch.elect_one():
                            tcgen05.commit(q_tmem_free)
                            tcgen05.commit(qr_free + qb)
                if i > 0:
                    gp = g - 1
                    ps = gp % P_STAGES
                    pks = gp % KV_STAGES
                    cute.arch.mbarrier_wait(p_ready + ps, (gp // P_STAGES) % 2)
                    need = (cflag[0, ps] | cflag[1, ps] | cflag[2, ps]) != 0
                    if need & (i > 1):
                        # O^T rescale between PV(gp-1) and PV(gp): PV(gp-1) must have completed.
                        gpp = gp - 1
                        cute.arch.mbarrier_wait(
                            p_free + gpp % P_STAGES, (gpp // P_STAGES) % 2
                        )
                        creq[0] = ps
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(corr_req)
                        cute.arch.mbarrier_wait(corr_done, ncorr % 2)
                        ncorr = ncorr + 1
                    if (i == 1) & (t_iter > 0):
                        cute.arch.mbarrier_wait(o_free, (t_iter - 1) % 2)
                    # Orders this PV after the O^T rescale (corr_done) and the epilogue's O^T
                    # loads (o_free).
                    prims.tcgen05_fence("after")
                    pb = pv.make_fragment_B(pv.partition_B(sp[None, None, ps]))
                    kvt = skv[None, None, pks]
                    vt = cute.make_tensor(
                        kvt.iterator, cute.select(kvt.layout, mode=[1, 0])
                    )
                    tsfb = tsfa
                    if cutlass.const_expr(scaled_pv):
                        # P(gp)'s scales: SMEM stage ps -> TMEM SFB[ps] (cp then MMA, in order). PV(gp-3),
                        # the previous reader of SFB[ps], completed before softmax refilled stage ps.
                        tsfb = cute.make_tensor(
                            cute.recast_ptr(tptr + SFB_COL + 4 * ps, dtype=e8),
                            sfb_tmem_layout,
                        )
                        cp_b = cute.make_copy_atom(
                            tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), e8
                        )
                        s2t_b = tcgen05.make_s2t_copy(cp_b, cute.filter_zeros(tsfb))
                        thr_b = s2t_b.get_slice(0)
                        src_b = tcgen05.get_s2t_smem_desc_tensor(
                            s2t_b,
                            thr_b.partition_S(
                                tcgen05.append_s2t_broadcast_mode(
                                    cp_b.op, cute.filter_zeros(sSFB)
                                )
                            ),
                        )
                        cute.copy(
                            s2t_b,
                            src_b[(None, None, None, None, ps)],
                            thr_b.partition_D(cute.filter_zeros(tsfb)),
                        )
                    for blk in cutlass.range_constexpr(4):
                        va = pv.make_fragment_A(
                            pv.partition_A(cute.local_tile(vt, (128, KT), (blk, 0)))
                        )
                        oacc = cute.make_tensor(tptr + O_COL0 + blk * HEADS, o_layout)
                        op = pv_use
                        if cutlass.const_expr(blk == 0):
                            op = pv_fill
                        if cutlass.const_expr(blk == 3):
                            op = pv_last
                        tpv = cute.make_tiled_mma(op.op)
                        tpv.set(tcgen05.Field.ACCUMULATE, i > 1)
                        if cutlass.const_expr(scaled_pv):
                            cute.gemm(
                                tpv,
                                oacc,
                                [va[None, None, 0], tsfa[(None, None, 0)]],
                                [pb[None, None, 0], tsfb[(None, None, 0)]],
                                oacc,
                            )
                        else:
                            cute.gemm(
                                tpv, oacc, va[None, None, 0], pb[None, None, 0], oacc
                            )
                    if cutlass.const_expr(p_residual):
                        # Second PV group (B = residual P^T, E5M2) only for flagged tiles (E4M3 P
                        # subnormal or flushed; scaled PV: a dominant key); it accumulates onto
                        # the first.
                        add = (
                            rflag[0, 0, ps]
                            | rflag[1, 0, ps]
                            | rflag[2, 0, ps]
                            | rflag[0, 1, ps]
                            | rflag[1, 1, ps]
                            | rflag[2, 1, ps]
                        )
                        if add != 0:
                            pv2 = pv2_fill.get_slice(0)
                            pb2 = pv2.make_fragment_B(
                                pv2.partition_B(sp2[None, None, ps])
                            )
                            for blk in cutlass.range_constexpr(4):
                                va2 = pv2.make_fragment_A(
                                    pv2.partition_A(
                                        cute.local_tile(vt, (128, KT), (blk, 0))
                                    )
                                )
                                oacc2 = cute.make_tensor(
                                    tptr + O_COL0 + blk * HEADS, o_layout
                                )
                                op2 = pv2_use
                                if cutlass.const_expr(blk == 0):
                                    op2 = pv2_fill
                                if cutlass.const_expr(blk == 3):
                                    op2 = pv2_last
                                tpv2 = cute.make_tiled_mma(op2.op)
                                tpv2.set(tcgen05.Field.ACCUMULATE, True)
                                if cutlass.const_expr(scaled_pv):
                                    cute.gemm(
                                        tpv2,
                                        oacc2,
                                        [va2[None, None, 0], tsfa[(None, None, 0)]],
                                        [pb2[None, None, 0], tsfb[(None, None, 0)]],
                                        oacc2,
                                    )
                                else:
                                    cute.gemm(
                                        tpv2,
                                        oacc2,
                                        va2[None, None, 0],
                                        pb2[None, None, 0],
                                        oacc2,
                                    )
                    with cute.arch.elect_one():
                        tcgen05.commit(kv_free + pks)
                        tcgen05.commit(p_free + ps)
                    if i == tiles:
                        with cute.arch.elect_one():
                            tcgen05.commit(o_ready)
                if i < tiles:
                    g = g + 1
            tok_n = next_row_id(kt + 1, cta, tok_ring, tok_full)
            sl_n = row_length(lengths, tok_n, num_tokens)
            t_iter = t_iter + 1
            kt = kt + 1
            tok = tok_n

    elif warp == QLOAD_WARP:
        # ---------------------------------------------------------------- Q TMA loads
        cpasync.prefetch_descriptor(qmain_atom)
        cpasync.prefetch_descriptor(qrope_atom)
        t_iter = cutlass.Int32(0)
        tok = cta
        while tok < num_tokens:
            qb = t_iter % 2
            if t_iter >= 2:
                cute.arch.mbarrier_wait(qr_free + qb, ((t_iter // 2) % 2) ^ 1)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(qr_ready + qb, HEADS * qa_cols)
            tma_load_rows(
                qrope_atom,
                qrope_coords,
                cute.local_tile(sqr[None, None, qb], (HEADS, qa_cols), (0, 0)),
                tok * HEADS,
                HEADS,
                qa_cols,
                qr_ready + qb,
            )
            if t_iter > 0:
                cute.arch.mbarrier_wait(q_stage_free, (t_iter - 1) % 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(q_stage_ready, HEADS * D_V)
            tma_load_rows(
                qmain_atom, qmain_coords, sqs, tok * HEADS, HEADS, D_V, q_stage_ready
            )
            t_iter = t_iter + 1
            tok = next_row_id(t_iter, cta, tok_ring, tok_full)

    else:
        # ---------------------------------------------------------------- KV gathers (warps 3, 7, 14, 15)
        gw = cutlass.Int32(0)
        if warp == 7:
            gw = cutlass.Int32(1)
        if warp == 14:
            gw = cutlass.Int32(2)
        if warp == 15:
            gw = cutlass.Int32(3)
        cpasync.prefetch_descriptor(gather_atom)
        cpasync.prefetch_descriptor(rope_atom)
        hs = lane // 16  # this lane serves tiles with parity hs
        row = gw * ROWS_PER_GATHER + lane % 16
        MAXT = (top_k_static + KT - 1) // KT
        MAXH = (
            MAXT + 1
        ) // 2  # index registers per lane (this lane's tiles have parity hs)
        GUARD = (top_k_static % (2 * KT)) != 0  # some (tile, lane) slots lie past top_k
        cur = cute.make_rmem_tensor(MAXH, cutlass.Int32)
        nxt = cute.make_rmem_tensor(MAXH, cutlass.Int32)
        # Indices of a whole token are fetched one token ahead (16 per lane), so the gather
        # issue never waits on an L2 index load.
        if cta < num_tokens:
            for k in cutlass.range_constexpr(MAXH):
                pos = (2 * k + hs) * KT + row
                if cutlass.const_expr(GUARD):
                    nxt[k] = cutlass.Int32(-1)
                    if pos < top_k:
                        nxt[k] = indices[cta, pos]
                else:
                    nxt[k] = indices[cta, pos]
        g = cutlass.Int32(0)
        sl_c = row_length(lengths, cta, num_tokens)
        tok = cta
        kt = cutlass.Int32(0)
        clc_live = cutlass.Int32(1)  # warp 3: every CLC query so far cancelled a CTA
        while tok < num_tokens:
            active = active_length(sl_c, top_k)
            tiles = max(1, cute.ceil_div(active, KT))
            for k in cutlass.range_constexpr(MAXH):
                cur[k] = nxt[k]
            ntok = cutlass.Int32(num_tokens)
            for t in cutlass.range_constexpr(MAXT):
                if t < tiles:
                    ks = g % KV_STAGES
                    if g >= KV_STAGES:
                        cute.arch.mbarrier_wait(
                            kv_free + ks, ((g // KV_STAGES) % 2) ^ 1
                        )
                    mine = hs == (t % 2)
                    v = cur[t // 2]
                    if (
                        (t * KT + gw * ROWS_PER_GATHER + lane % 16 >= active)
                        | (v < 0)
                        | (v >= pool_rows)
                    ):
                        v = cutlass.Int32(-1)
                    if mine:
                        selected[row, ks] = v
                    ballot = cute.arch.vote_ballot_sync(mine & (v >= 0))
                    if lane == 0:
                        vmask[gw, ks] = (ballot >> (16 * (t % 2))) & 0xFFFF
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            kv_ready + ks, ROWS_PER_GATHER * D_QK
                        )
                    for q8 in cutlass.range_constexpr(ROWS_PER_GATHER // 8):
                        r8 = gw * (ROWS_PER_GATHER // 8) + q8
                        sl = cute.local_tile(selected[None, ks], (8,), (r8,))
                        idx8 = cute.make_rmem_tensor(8, cutlass.Int32)
                        cute.autovec_copy(sl, idx8)
                        gather8_rows(
                            gather_atom,
                            gather_tensor,
                            cute.local_tile(skv[None, None, ks], (8, D_V), (r8, 0)),
                            idx8,
                            kv_ready + ks,
                            D_V,
                        )
                        gather8_rows(
                            rope_atom,
                            rope_tensor,
                            cute.local_tile(
                                srope[None, None, ks], (8, D_ROPE), (r8, 0)
                            ),
                            idx8,
                            kv_ready + ks,
                            D_ROPE,
                        )
                    g = g + 1
                if cutlass.const_expr(t == 0):
                    # After the first tile is issued: publish the next row (its CLC query was
                    # issued a row ago) and prefetch its indices.
                    if gw == 0:
                        clc_live = publish_next_row(
                            kt,
                            clc_live,
                            clc_bar,
                            clc_resp,
                            num_tokens,
                            tok_ring,
                            tok_full,
                        )
                    ntok = next_row_id(kt + 1, cta, tok_ring, tok_full)
                    sl_c = row_length(lengths, ntok, num_tokens)
                    if ntok < num_tokens:
                        # Raw values: validating here would make the prefetch wait for the load.
                        for k in cutlass.range_constexpr(MAXH):
                            pos = (2 * k + hs) * KT + row
                            if cutlass.const_expr(GUARD):
                                nxt[k] = cutlass.Int32(-1)
                                if pos < top_k:
                                    nxt[k] = indices[ntok, pos]
                            else:
                                nxt[k] = indices[ntok, pos]
            kt = kt + 1
            tok = ntok

    cute.arch.sync_threads()
    tmem.free(tmem.retrieve_ptr(cutlass.Float32))
    if cutlass.const_expr(enable_pdl):
        # A dependent's griddepcontrol.wait returns only after this whole grid has
        # completed and its stores are visible.
        if tid == 0:
            prims.griddepcontrol(kind=prims.GridDepAction.LAUNCH_DEPENDENTS)


@cute.jit
def make_fp8_mma(fp8, m, n, src, am, bm, bc, b_dtype=None):
    return cute.make_tiled_mma(
        tcgen05.SM107MmaFP8Op(
            fp8,
            fp8 if b_dtype is None else b_dtype,
            cutlass.Float32,
            (m, n, KB),
            tcgen05.CtaGroup.ONE,
            src,
            am,
            bm,
            b_collector_op=bc,
        )
    )


@cute.jit
def make_bs_mma(a_dtype, b_dtype, bc):
    """Block-scaled PV (kind::mxf8f6f4, UE8M0 per 32 K): M128 x N96 x K64, A = V^T MN-major."""
    return cute.make_tiled_mma(
        tcgen05.SM107BlockScaledMmaMXF8F6F4Op(
            a_dtype,
            b_dtype,
            cutlass.Float8E8M0FNU,
            32,
            (128, HEADS, KB),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.MN,
            OperandMajorMode.K,
            b_collector_op=bc,
        )
    )


@cute.jit
def launch_row_persistent(
    q,
    pool,
    indices,
    lengths,
    out,
    qk_scale: cutlass.Float32,
    v_scale: cutlass.Float32,
    stream: cuda.CUstream,
    headroom: cutlass.Constexpr = 4.0,
    enable_pdl: cutlass.Constexpr = False,
    p_residual: cutlass.Constexpr = False,
    scaled_pv: cutlass.Constexpr = False,
):
    import cutlass.utils.blackwell_helpers as sm100
    from cutlass.utils import blockscaled_layout as bsl

    fp8 = q.element_type
    K, MN = OperandMajorMode.K, OperandMajorMode.MN
    C = tcgen05.CollectorOp
    S, T = tcgen05.OperandSource.SMEM, tcgen05.OperandSource.TMEM
    qk_tmem = make_fp8_mma(fp8, 128, KT, T, K, K, C.DISCARD)
    qk_smem = make_fp8_mma(fp8, 128, KT, S, K, K, C.DISCARD)
    pv_fill = make_fp8_mma(fp8, 128, HEADS, S, MN, K, C.FILL)
    pv_use = make_fp8_mma(fp8, 128, HEADS, S, MN, K, C.USE)
    pv_last = make_fp8_mma(fp8, 128, HEADS, S, MN, K, C.LASTUSE)
    pv2_fill, pv2_use, pv2_last = pv_fill, pv_use, pv_last
    if cutlass.const_expr(p_residual):
        # kind::f8f6f4 takes E4M3 A (V^T) with an E5M2 B (residual P^T).
        e5m2 = cutlass.Float8E5M2
        pv2_fill = make_fp8_mma(fp8, 128, HEADS, S, MN, K, C.FILL, e5m2)
        pv2_use = make_fp8_mma(fp8, 128, HEADS, S, MN, K, C.USE, e5m2)
        pv2_last = make_fp8_mma(fp8, 128, HEADS, S, MN, K, C.LASTUSE, e5m2)
    sub_mma = make_fp8_mma(fp8, 128, 32, S, K, K, C.DISCARD)
    sfa_smem_layout = cute.make_layout(1)
    sfb_smem_layout = cute.make_layout(1)
    sfa_tmem_layout = cute.make_layout(1)
    sfb_tmem_layout = cute.make_layout(1)
    if cutlass.const_expr(scaled_pv):
        e8 = cutlass.Float8E8M0FNU
        pv_fill = make_bs_mma(fp8, fp8, C.FILL)
        pv_use = make_bs_mma(fp8, fp8, C.USE)
        pv_last = make_bs_mma(fp8, fp8, C.LASTUSE)
        if cutlass.const_expr(p_residual):
            e5m2 = cutlass.Float8E5M2
            pv2_fill = make_bs_mma(fp8, e5m2, C.FILL)
            pv2_use = make_bs_mma(fp8, e5m2, C.USE)
            pv2_last = make_bs_mma(fp8, e5m2, C.LASTUSE)
        # One SF chunk: 128 rows x 4 K slots of 32 (K = 128); a K64 PV reads slots 0-1 of it.
        sf_tiler = (128, HEADS, 2 * KB)
        sfa_smem_layout = bsl.make_smem_layout_sfa(pv_fill, sf_tiler, 32, 1)
        sfb_smem_layout = bsl.make_smem_layout_sfb(pv_fill, sf_tiler, 32, P_STAGES)
        sfa_tmem_layout = bsl.make_tmem_layout_sfa(
            pv_fill,
            sf_tiler,
            32,
            cute.select(
                sfa_smem_layout, mode=list(range(cute.rank(sfa_smem_layout) - 1))
            ),
        )
        sfb_tmem_layout = bsl.make_tmem_layout_sfb(
            pv_fill,
            sf_tiler,
            32,
            cute.select(
                sfb_smem_layout, mode=list(range(cute.rank(sfb_smem_layout) - 1))
            ),
        )
        assert (
            cute.cosize(cute.recast_layout(32, e8.width, sfa_tmem_layout)) & 0xFFFF <= 4
        )
        assert (
            cute.cosize(cute.recast_layout(32, e8.width, sfb_tmem_layout)) & 0xFFFF <= 4
        )
        # The softmax warps address SFB bytes as stage * 512 + 16 * (n % 32) + 4 * (n // 32) + slot
        # (one BlockScaledBasicChunk per stage); SFB stages must stay clear of S.
        assert cute.cosize(sfa_smem_layout) == 512
        assert cute.cosize(sfb_smem_layout) == 512 * P_STAGES
        assert SFB_COL + 4 * P_STAGES <= S_COL0
    sw64 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW64, fp8)
    sw128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, fp8)
    kv_layout = cute.tile_to_shape(sw128, (KT, D_V), order=(0, 1))
    rope_layout = cute.tile_to_shape(sw64, (KT, D_ROPE), order=(0, 1))
    qstage_layout = cute.tile_to_shape(sw128, (HEADS, D_V), order=(0, 1))
    qa_cols = q_tail_cols(scaled_pv)
    qa_atom = sw128 if scaled_pv else sw64
    qrope_layout = cute.tile_to_shape(qa_atom, (128, qa_cols), order=(0, 1))
    p_layout = cute.tile_to_shape(sw64, (HEADS, KT), order=(0, 1))
    qtmem_layout = sm100.make_smem_layout_a(qk_tmem, (128, KT, D_V), fp8, 1)
    rows_q = q.shape[0] * HEADS
    q_main = cute.make_tensor(
        q.iterator, cute.make_layout((rows_q, D_V), stride=(D_QK, 1))
    )
    q_rope = cute.make_tensor(
        q.iterator + (D_QK - qa_cols),
        cute.make_layout((rows_q, qa_cols), stride=(D_QK, 1)),
    )
    qmain_atom, qmain_coords = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), q_main, qstage_layout, (HEADS, D_V)
    )
    qrope_atom, qrope_coords = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        q_rope,
        cute.tile_to_shape(qa_atom, (HEADS, qa_cols), order=(0, 1)),
        (HEADS, qa_cols),
    )
    # Output as C[m = d][n = token * 96 + head] (M-major), matching the O^T accumulator.
    epi_layout = sm100h.make_smem_layout_epi(
        cutlass.BFloat16, LayoutEnum.COL_MAJOR, EPI_TILE, EPI_STAGES
    )
    out_mn = cute.make_tensor(
        out.iterator, cute.make_layout((D_V, rows_q), stride=(1, D_V))
    )
    out_atom, out_coords = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileS2GOp(),
        out_mn,
        cute.select(epi_layout, mode=[0, 1]),
        EPI_TILE,
    )
    map_rows = max(2, pool.shape[0])
    main_pool = cute.make_tensor(
        pool.iterator, cute.make_layout((map_rows, D_V), stride=(D_QK, 1))
    )
    rope_pool = cute.make_tensor(
        pool.iterator + D_V, cute.make_layout((map_rows, D_ROPE), stride=(D_QK, 1))
    )
    gather_atom, gather_tensor = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensor2DGather4G2SOp(),
        main_pool,
        cute.tile_to_shape(sw128, (8, D_V), order=(0, 1)),
        (8, D_V),
        gmem_coord_tensor=cute.make_tensor(
            indices.iterator, cute.make_layout((8, D_V), stride=(1, 0))
        ),
    )
    rope_atom, rope_tensor = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensor2DGather4G2SOp(),
        rope_pool,
        cute.tile_to_shape(sw64, (8, D_ROPE), order=(0, 1)),
        (8, D_ROPE),
        gmem_coord_tensor=cute.make_tensor(
            indices.iterator, cute.make_layout((8, D_ROPE), stride=(1, 0))
        ),
    )
    row_persistent_sparse_mla_kernel(
        q,
        pool,
        indices,
        lengths,
        out,
        qk_scale * math.log2(math.e),
        v_scale,
        indices.shape[1],
        headroom,
        enable_pdl,
        p_residual,
        scaled_pv,
        qk_tmem,
        qk_smem,
        pv_fill,
        pv_use,
        pv_last,
        pv2_fill,
        pv2_use,
        pv2_last,
        sub_mma,
        kv_layout,
        rope_layout,
        qstage_layout,
        qrope_layout,
        p_layout,
        qtmem_layout,
        epi_layout,
        gather_atom,
        gather_tensor,
        rope_atom,
        rope_tensor,
        qmain_atom,
        qmain_coords,
        qrope_atom,
        qrope_coords,
        out_atom,
        out_coords,
        sfa_smem_layout,
        sfb_smem_layout,
        sfa_tmem_layout,
        sfb_tmem_layout,
    ).launch(
        grid=(q.shape[0], 1, 1),
        block=(THREADS, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
        use_pdl=enable_pdl,
    )


def compile_row_persistent(
    max_topk: int,
    headroom: float,
    enable_pdl: bool,
    options: str,
    p_residual: bool = False,
    scaled_pv: bool = False,
):
    """Compile for one index capacity, softmax headroom (binades), PDL mode and P precision.

    p_residual adds the E5M2 rounding residual of P where E4M3 P is subnormal or flushed (with
    scaled_pv: where a key dominates); scaled_pv applies exact rescaling inside a block-scaled
    PV (headroom 0). Query rows, pool rows, the index row stride and both scales are runtime
    arguments."""

    def compact(dtype, shape, align=16):
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=tuple(reversed(range(len(shape)))),
            assumed_align=align,
        )

    rows = cute.sym_int()
    tensors = (
        compact(cutlass.Float8E4M3FN, (rows, HEADS, D_QK)),
        compact(cutlass.Float8E4M3FN, (cute.sym_int(), D_QK)),
        cute.runtime.make_fake_tensor(
            cutlass.Int32,
            (rows, max_topk),
            stride=(cute.sym_int64(divisibility=1), 1),
            assumed_align=4,
        ),
        compact(cutlass.Int32, (rows,), 4),
        compact(cutlass.BFloat16, (rows, HEADS, D_V)),
    )
    return cute.compile(
        launch_row_persistent,
        *tensors,
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        float(headroom),
        bool(enable_pdl),
        bool(p_residual),
        bool(scaled_pv),
        options=options,
    )
