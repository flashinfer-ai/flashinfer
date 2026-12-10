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

One persistent CTA per SM, 64-key tiles. Each CTA takes rows ``cta`` and ``cta + grid``,
then claims further rows from ``sched[0]`` (zero before every launch) with atomics:

  QK  S[head, key] = Q[head, :] . K[key, :]      M=128 (96 heads; rows 96..127 unused),
      N=64 keys. Q's 512 latent channels live in TMEM (A from TMEM: only K is fetched from
      SMEM); the 64 RoPE channels are one K64 block with A from SMEM.
  PV  O^T[d, head] += V^T[d, key] . P^T[key, head]  4 d-blocks x (M128, N96, K64); the
      d-blocks share P^T (K-major [head][key]) through the B collector.
  TMEM (576 columns): O^T 0..383 | Q latent 384..511 | S 512..575.
  SMEM: 4 KV stages (64 keys x 576 B), Q latent staging (reused as output staging),
  2 RoPE-Q A tiles, 3 P^T stages.

Warps: 0-2 / 4-6 softmax (row = head = TMEM lane, keys 0..31 / 32..63 of the tile);
8-11 correction + epilogue + Q-to-TMEM; 3, 7, 14, 15 KV gathers (16 rows each);
12 MMA; 13 Q TMA loads. P is E4M3 scaled by 448 * 2**-headroom relative to a lazily
updated per-head anchor (``headroom`` = the plan's softmax_rescale_threshold_log2); O^T is
rescaled only when an anchor moves.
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

HEADS = 96
D_QK = 576
D_V = 512
D_ROPE = D_QK - D_V
KT = 64  # selected keys per tile
KB = 64  # MMA K per instruction
KV_STAGES = 4
P_STAGES = 3
THREADS = 512
O_COL0 = 0  # O^T block b at b * HEADS
Q_COL0 = 4 * HEADS  # 384
S_COL0 = Q_COL0 + D_V // 4  # 512
TMEM_COLS = S_COL0 + KT  # 576
MMA_WARP = 12
QLOAD_WARP = 13
GATHER_WARPS = (3, 7, 14, 15)
ROWS_PER_GATHER = KT // len(GATHER_WARPS)  # 16
P_SCALE = 448.0
FLT_MAX = 3.402823466e38


@cute.jit
def gather8_rows(atom, tensor, target, idx8, barrier, width):
    gather_indices = cute.make_tensor(
        idx8.iterator, cute.make_layout((8, width), stride=(1, 0))
    )
    dst, src, coords = cpasync.tma_partition(
        atom,
        0,
        cute.make_layout(1),
        cute.group_modes(target, 0, 2),
        [
            cute.zipped_divide(tensor, (8, width)),
            cute.zipped_divide(gather_indices, (8, width)),
        ],
    )
    cute.copy(atom, [src[None, (0, 0)], coords[None, (0, 0)]], dst, tma_bar_ptr=barrier)


@cute.jit
def tma_load_rows(
    atom, coords, smem, row0, rows: cutlass.Constexpr, cols: cutlass.Constexpr, barrier
):
    window = cute.domain_offset((row0, 0), coords)
    dst, src = cpasync.tma_partition(
        atom,
        0,
        cute.make_layout(1),
        cute.group_modes(smem, 0, 2),
        cute.zipped_divide(window, (rows, cols)),
    )
    cute.copy(atom, src[None, (0, 0)], dst, tma_bar_ptr=barrier)


@cute.jit
def row_length(lengths, t, num_rows):
    """Live length of query row t (0 past the end)."""
    v = cutlass.Int32(0)
    if t < num_rows:
        v = lengths[t]
    return v


@cute.jit
def active_length(length, top_k):
    return max(0, min(top_k, length))


# Row-id ring between the scheduler (gather warp 3) and every role. It has no empty barrier:
# entry e is rewritten for row e + 8, and the gather warp cannot get that far ahead of the
# slowest reader (the epilogue, at most about two rows behind) because its stages are freed
# only by PV, which waits for the epilogue's o_free of the previous row.
TOK_RING = 8
EPI_TILE = (128, 96)  # one O^T d-block: (d, head) = (MMA M, MMA N); output is M-major
EPI_STAGES = 2  # 2 x 24 KB: the Q staging buffer


@cute.jit
def next_row_id(k, cta, grid, tok_ring, tok_full):
    """Token id of this CTA's k-th token (k >= 1). Tokens 0 and 1 are static (cta, cta + grid);
    later ones come from the dynamic scheduler: ring entry e holds the id of token e + 2."""
    t = cta + grid
    if k >= 2:
        e = k - 2
        cute.arch.mbarrier_wait(tok_full + e % TOK_RING, (e // TOK_RING) % 2)
        t = tok_ring[e % TOK_RING]
    return t


@cute.jit
def masked_row_max(sc, mask):
    """Maximum of the valid scores; invalid scores become -inf."""
    hm = -cutlass.Float32.inf
    for j in cutlass.range_constexpr(32):
        if ((mask >> j) & 1) == 0:
            sc[j] = -cutlass.Float32.inf
        hm = cute.arch.fmax(hm, sc[j])
    return hm


@cute.kernel
def rubin_h96_sparse_kernel(
    q,
    pool,
    indices,
    lengths,
    out,
    sched,
    qk_log2_scale,
    norm_scale,
    top_k_static: cutlass.Constexpr,
    headroom: cutlass.Constexpr,
    qk_tmem,
    qk_smem,
    pv_fill,
    pv_use,
    pv_last,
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
):
    cta, _, _ = cute.arch.block_idx()
    grid, _, _ = cute.arch.grid_dim()
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tid % 32
    top_k = indices.shape[1]
    pool_rows = pool.shape[0]
    num_tokens = q.shape[0]  # query rows (each row = one token's 96 heads)
    fp8 = q.element_type
    # P = 448 * 2**-headroom * 2**(score - anchor): at most 448 while the anchor lags the row
    # maximum by up to ``headroom`` binades (MLAAttentionTuning.softmax_rescale_threshold_log2).
    log2_p = math.log2(P_SCALE) - headroom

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
    # Two 96-row RoPE-Q A tiles; the M128 MMA reads 32 rows past each tile (S rows of the
    # padding heads, never used), into the next buffer / the P^T stages.
    qr_storage = smem.allocate_array(fp8, 2 * HEADS * D_ROPE, byte_alignment=1024)
    sqr = cute.make_tensor(
        cute.recast_ptr(qr_storage, qrope_layout.inner, fp8),
        cute.append(qrope_layout.outer, cute.make_layout(2, stride=HEADS * D_ROPE)),
    )
    sp = smem.allocate_tensor(
        fp8,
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
    hsum = smem.allocate_tensor(cutlass.Float32, cute.make_layout((HEADS, 2)))
    # Per-head 1/sum (times the output scale), double-buffered by row parity: softmax may
    # finish a short next row before the epilogue has read this one.
    norm = smem.allocate_tensor(cutlass.Float32, cute.make_layout((HEADS, 2)))
    creq = smem.allocate_tensor(
        cutlass.Int32, cute.make_layout(2)
    )  # [0]=P stage, [1]=event code
    bars = smem.allocate_array(cutlass.Int64, 32)
    tok_full = smem.allocate_array(cutlass.Int64, TOK_RING)
    tok_ring = smem.allocate_tensor(cutlass.Int32, cute.make_layout(TOK_RING))
    kv_ready = bars + 0  # 4
    kv_free = bars + 4  # 4 (PV commit)
    s_ready = bars + 8
    s_free = bars + 9
    p_ready = bars + 28  # 3
    p_free = bars + 10  # 3 (PV commit)
    corr_done = bars + 14
    o_ready = bars + 16
    o_free = bars + 17
    q_stage_ready = bars + 18
    q_stage_free = bars + 19
    q_tmem_ready = bars + 20
    q_tmem_free = bars + 21  # MMA commit after the token's last QK
    qr_ready = bars + 22  # 2
    qr_free = bars + 24  # 2 (MMA commit)
    norm_ready = bars + 26  # with norm_ready_odd: one per row parity
    norm_ready_odd = bars + 31
    corr_req = bars + 27

    if tid == 0:
        for s in cutlass.range_constexpr(KV_STAGES):
            cute.arch.mbarrier_init(kv_ready + s, len(GATHER_WARPS))
            cute.arch.mbarrier_init(kv_free + s, 1)
        cute.arch.mbarrier_init(s_ready, 1)
        cute.arch.mbarrier_init(s_free, 6)
        for s in cutlass.range_constexpr(P_STAGES):
            cute.arch.mbarrier_init(p_ready + s, 6)
            cute.arch.mbarrier_init(p_free + s, 1)
        for s in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(qr_ready + s, 1)
            cute.arch.mbarrier_init(qr_free + s, 1)
        cute.arch.mbarrier_init(o_ready, 1)
        cute.arch.mbarrier_init(o_free, 4)
        cute.arch.mbarrier_init(q_stage_ready, 1)
        cute.arch.mbarrier_init(q_stage_free, 4)
        cute.arch.mbarrier_init(q_tmem_ready, 4)
        cute.arch.mbarrier_init(q_tmem_free, 1)
        cute.arch.mbarrier_init(norm_ready, 6)
        cute.arch.mbarrier_init(norm_ready_odd, 6)
        cute.arch.mbarrier_init(corr_req, 1)
        cute.arch.mbarrier_init(corr_done, 4)
        for s in cutlass.range_constexpr(TOK_RING):
            cute.arch.mbarrier_init(tok_full + s, 1)
    cute.arch.mbarrier_init_fence()
    tmem = cutlass.memory.TmemAllocator(
        barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS),
        arch="sm_107",
    )
    tmem.allocate(TMEM_COLS)
    tmem.wait_for_alloc()
    tmem.relinquish_alloc_permit()
    cute.arch.sync_threads()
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
        g = cutlass.Int32(0)
        sl_n = row_length(lengths, cta, num_tokens)
        tok = cta
        kt = cutlass.Int32(0)
        while tok < num_tokens:
            sl = sl_n
            tok_n = next_row_id(kt + 1, cta, grid, tok_ring, tok_full)
            sl_n = row_length(lengths, tok_n, num_tokens)
            active = active_length(sl, top_k)
            tiles = max(1, cute.ceil_div(active, KT))
            # Running anchor in dot-product units: exponents are (s - anchor) * scale, so large
            # scales cannot cancel. It moves only when a tile maximum exceeds it by ``headroom``
            # binades, and only then is O^T rescaled.
            a_init = cutlass.Float32(-FLT_MAX)
            anchor = a_init
            lsum = cutlass.Float32(0.0)
            for _i in cutlass.range(tiles, unroll=1):
                ks = g % KV_STAGES
                ps = g % P_STAGES
                par = g % 2
                cute.arch.mbarrier_wait(s_ready, g % 2)
                prims.tcgen05_fence("after")
                cute.copy(tred, thr.partition_S(probe), (sc, smax))
                # The tile's validity masks. The gather warps stored them before releasing
                # kv_ready(g); the MMA thread acquired kv_ready(g) before issuing QK(g), and
                # s_ready(g) completes only after QK(g) completes, so the stores completed
                # long before this load. (An mbarrier acquire of kv_ready here is formally
                # tighter but sits on the per-tile chain and costs ~2% end to end.) The LDS
                # overlaps the TMEM load.
                m_lo = vmask[2 * half, ks]
                m_hi = vmask[2 * half + 1, ks]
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
                # predicated instructions that the all-valid path would execute.
                for _r in cutlass.range(cute.arch.make_warp_uniform(partial), unroll=1):
                    hm = masked_row_max(sc, mask)
                # Exact row maximum: combine the two key halves of this head.
                halfmax[head, half, par] = hm
                cute.arch.barrier(barrier_id=2 + qd, number_of_threads=64)
                other = halfmax[head, 1 - half, par]
                text = cute.arch.fmax(hm, other)
                new = anchor
                if (text - anchor) * qk_log2_scale > cutlass.Float32(headroom):
                    new = text
                a_j = cutlass.Float32(1.0)
                need = (anchor != a_init) & (new != anchor)
                if need:
                    a_j = cute.math.exp2((anchor - new) * qk_log2_scale, fastmath=True)
                lsum = lsum * a_j
                anchor = new
                # Exponent = s * scale + (log2_p - anchor * scale): one FFMA, exact to 2^-11 while
                # |anchor * scale| <= 4096. Beyond that (huge scales, or a still-initial anchor
                # after fully masked tiles) the warp subtracts the anchor first.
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
                lsum = lsum + part
                pk.store(sc.load().to(fp8))
                # Correction requests (half 0 owns the alpha write for its head).
                anyneed = cute.arch.vote_any_sync(need)
                if g >= P_STAGES:
                    cute.arch.mbarrier_wait(p_free + ps, ((g // P_STAGES) % 2) ^ 1)
                if half == 0:
                    alpha[head, ps] = a_j
                    if lane == 0:
                        cflag[qd, ps] = cutlass.Int32(0)
                        if anyneed:
                            cflag[qd, ps] = cutlass.Int32(1)
                dst = cute.local_tile(sp[None, None, ps], (1, 32), (head, half))
                cute.autovec_copy(
                    cute.make_tensor(pk.iterator, cute.make_layout((1, 32))), dst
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
                if kt % 2 == 0:
                    cute.arch.mbarrier_arrive(norm_ready)
                else:
                    cute.arch.mbarrier_arrive(norm_ready_odd)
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
            if row < HEADS:
                for c in cutlass.range_constexpr(4):
                    src = cute.local_tile(sqs, (1, 128), (row, c))
                    cute.autovec_copy(
                        src,
                        cute.make_tensor(qbytes.iterator, cute.make_layout((1, 128))),
                    )
                    qw = cute.recast_tensor(qbytes, cutlass.Float32)
                    dstq = cute.make_tensor(tptr + Q_COL0 + 32 * c, sub_layout)
                    cute.copy(
                        tst,
                        cute.make_tensor(qw.iterator, ov.layout),
                        st_thr.partition_D(dstq),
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
            tok_n = next_row_id(kt + 1, cta, grid, tok_ring, tok_full)
            # ---- phase A: wait for the token's last QK, serving corrections meanwhile.
            pending = cutlass.Int32(1)
            while pending != 0:
                # One thread polls (no SMEM flood); the warpgroup meets on a hardware barrier.
                if tid == 256:
                    code = cutlass.Int32(0)
                    while code == 0:
                        if cute.arch.mbarrier_test_wait(corr_req, ncorr % 2):
                            code = cutlass.Int32(1)
                        else:
                            if cute.arch.mbarrier_test_wait(q_tmem_free, t_iter % 2):
                                code = cutlass.Int32(2)
                    creq[1] = code
                cute.arch.barrier(barrier_id=5, number_of_threads=128)
                code = creq[1]
                cute.arch.barrier(barrier_id=5, number_of_threads=128)
                if code == 1:
                    cute.arch.mbarrier_wait(corr_req, ncorr % 2)
                    prims.tcgen05_fence("after")
                    ps = creq[0]
                    for blk in cutlass.range_constexpr(4):
                        for cc in cutlass.range_constexpr(3):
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
                    cute.arch.mbarrier_wait(q_tmem_free, t_iter % 2)
                    pending = cutlass.Int32(0)
            if tok_n < num_tokens:
                cute.arch.mbarrier_wait(q_stage_ready, (t_iter + 1) % 2)
                # The last QK of this row (q_tmem_free, observed above) precedes the overwrite.
                prims.tcgen05_fence("after")
                if row < HEADS:
                    for c in cutlass.range_constexpr(4):
                        src = cute.local_tile(sqs, (1, 128), (row, c))
                        cute.autovec_copy(
                            src,
                            cute.make_tensor(
                                qbytes.iterator, cute.make_layout((1, 128))
                            ),
                        )
                        qw = cute.recast_tensor(qbytes, cutlass.Float32)
                        dstq = cute.make_tensor(tptr + Q_COL0 + 32 * c, sub_layout)
                        cute.copy(
                            tst,
                            cute.make_tensor(qw.iterator, ov.layout),
                            st_thr.partition_D(dstq),
                        )
                cute.arch.fence_view_async_tmem_store()
                prims.tcgen05_fence("before")
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(q_tmem_ready)
            # ---- phase B: wait for the token's last PV, serving corrections meanwhile.
            pending = cutlass.Int32(1)
            while pending != 0:
                # One thread polls (no SMEM flood); the warpgroup meets on a hardware barrier.
                if tid == 256:
                    code = cutlass.Int32(0)
                    while code == 0:
                        if cute.arch.mbarrier_test_wait(corr_req, ncorr % 2):
                            code = cutlass.Int32(1)
                        else:
                            if cute.arch.mbarrier_test_wait(o_ready, t_iter % 2):
                                code = cutlass.Int32(2)
                    creq[1] = code
                cute.arch.barrier(barrier_id=5, number_of_threads=128)
                code = creq[1]
                cute.arch.barrier(barrier_id=5, number_of_threads=128)
                if code == 1:
                    cute.arch.mbarrier_wait(corr_req, ncorr % 2)
                    prims.tcgen05_fence("after")
                    ps = creq[0]
                    for blk in cutlass.range_constexpr(4):
                        for cc in cutlass.range_constexpr(3):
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
                    cute.arch.mbarrier_wait(o_ready, t_iter % 2)
                    pending = cutlass.Int32(0)
            slot = t_iter % 2
            if slot == 0:
                cute.arch.mbarrier_wait(norm_ready, (t_iter // 2) % 2)
            else:
                cute.arch.mbarrier_wait(norm_ready_odd, (t_iter // 2) % 2)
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
        g = cutlass.Int32(0)
        t_iter = cutlass.Int32(0)
        ncorr = cutlass.Int32(0)
        sl_n = row_length(lengths, cta, num_tokens)
        tok = cta
        kt = cutlass.Int32(0)
        while tok < num_tokens:
            sl = sl_n
            tok_n = next_row_id(kt + 1, cta, grid, tok_ring, tok_full)
            sl_n = row_length(lengths, tok_n, num_tokens)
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
                    for kb in cutlass.range_constexpr(D_V // KB):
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
                    cute.gemm(
                        tiled_r, sacc, qra[None, None, 0], kb_rope[None, None, 0], sacc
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
                        cute.gemm(tpv, oacc, va[None, None, 0], pb[None, None, 0], oacc)
                    with cute.arch.elect_one():
                        tcgen05.commit(kv_free + pks)
                        tcgen05.commit(p_free + ps)
                    if i == tiles:
                        with cute.arch.elect_one():
                            tcgen05.commit(o_ready)
                if i < tiles:
                    g = g + 1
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
                cute.arch.mbarrier_arrive_and_expect_tx(qr_ready + qb, HEADS * D_ROPE)
            tma_load_rows(
                qrope_atom,
                qrope_coords,
                cute.local_tile(sqr[None, None, qb], (HEADS, D_ROPE), (0, 0)),
                tok * HEADS,
                HEADS,
                D_ROPE,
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
            tok = next_row_id(t_iter, cta, grid, tok_ring, tok_full)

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
        r_id = cutlass.Int32(0)  # warp 3 lane 0: scheduler result for token kt + 2
        while tok < num_tokens:
            active = active_length(sl_c, top_k)
            tiles = max(1, cute.ceil_div(active, KT))
            for k in cutlass.range_constexpr(MAXH):
                cur[k] = nxt[k]
            # Dynamic scheduler: the id of token kt + 2 is fetched now and published at the end of
            # this token, so the atomic's latency is never waited on.
            if (gw == 0) & (lane == 0):
                r_id = 2 * grid + cute.arch.atomic_add(
                    sched.iterator, cutlass.Int32(1), scope="gpu"
                )
            ntok = next_row_id(kt + 1, cta, grid, tok_ring, tok_full)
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
            if (gw == 0) & (lane == 0):
                tok_ring[kt % TOK_RING] = r_id
                cute.arch.mbarrier_arrive(tok_full + kt % TOK_RING)
            kt = kt + 1
            tok = ntok

    cute.arch.sync_threads()
    tmem.free(tmem.retrieve_ptr(cutlass.Float32))


@cute.jit
def make_fp8_mma(fp8, m, n, src, am, bm, bc):
    return cute.make_tiled_mma(
        tcgen05.SM107MmaFP8Op(
            fp8,
            fp8,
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
def launch_rubin_h96_sparse(
    q,
    pool,
    indices,
    lengths,
    out,
    sched,
    qk_scale: cutlass.Float32,
    v_scale: cutlass.Float32,
    grid_size: cutlass.Int32,
    stream: cuda.CUstream,
    headroom: cutlass.Constexpr = 4.0,
):
    import cutlass.utils.blackwell_helpers as sm100

    fp8 = q.element_type
    K, MN = OperandMajorMode.K, OperandMajorMode.MN
    C = tcgen05.CollectorOp
    S, T = tcgen05.OperandSource.SMEM, tcgen05.OperandSource.TMEM
    qk_tmem = make_fp8_mma(fp8, 128, KT, T, K, K, C.DISCARD)
    qk_smem = make_fp8_mma(fp8, 128, KT, S, K, K, C.DISCARD)
    pv_fill = make_fp8_mma(fp8, 128, HEADS, S, MN, K, C.FILL)
    pv_use = make_fp8_mma(fp8, 128, HEADS, S, MN, K, C.USE)
    pv_last = make_fp8_mma(fp8, 128, HEADS, S, MN, K, C.LASTUSE)
    sub_mma = make_fp8_mma(fp8, 128, 32, S, K, K, C.DISCARD)
    sw64 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW64, fp8)
    sw128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, fp8)
    kv_layout = cute.tile_to_shape(sw128, (KT, D_V), order=(0, 1))
    rope_layout = cute.tile_to_shape(sw64, (KT, D_ROPE), order=(0, 1))
    qstage_layout = cute.tile_to_shape(sw128, (HEADS, D_V), order=(0, 1))
    qrope_layout = cute.tile_to_shape(sw64, (128, D_ROPE), order=(0, 1))
    p_layout = cute.tile_to_shape(sw64, (HEADS, KT), order=(0, 1))
    qtmem_layout = sm100.make_smem_layout_a(qk_tmem, (128, KT, D_V), fp8, 1)
    rows_q = q.shape[0] * HEADS
    q_main = cute.make_tensor(
        q.iterator, cute.make_layout((rows_q, D_V), stride=(D_QK, 1))
    )
    q_rope = cute.make_tensor(
        q.iterator + D_V, cute.make_layout((rows_q, D_ROPE), stride=(D_QK, 1))
    )
    qmain_atom, qmain_coords = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), q_main, qstage_layout, (HEADS, D_V)
    )
    qrope_atom, qrope_coords = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        q_rope,
        cute.tile_to_shape(sw64, (HEADS, D_ROPE), order=(0, 1)),
        (HEADS, D_ROPE),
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
    rubin_h96_sparse_kernel(
        q,
        pool,
        indices,
        lengths,
        out,
        sched,
        qk_scale * math.log2(math.e),
        v_scale,
        indices.shape[1],
        headroom,
        qk_tmem,
        qk_smem,
        pv_fill,
        pv_use,
        pv_last,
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
    ).launch(
        grid=(grid_size, 1, 1),
        block=(THREADS, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
    )


def compile_rubin_h96_sparse(max_topk: int, headroom: float):
    """Compile for one index capacity and softmax headroom (binades); query rows, pool rows,
    the index row stride and both scales are runtime arguments."""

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
        compact(cutlass.Int32, (1,), 4),
    )
    return cute.compile(
        launch_rubin_h96_sparse,
        *tensors,
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        float(headroom),
        options=COMPILE_OPTIONS,
    )


COMPILE_OPTIONS = "--enable-tvm-ffi --opt-level 3 --gpu-arch sm_107a"
