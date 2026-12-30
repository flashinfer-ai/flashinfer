# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# O is the output accumulator and l the row sum of P.
# ruff: noqa: E741
"""NVFP4 QK + FP8 PV attention for sm_120a (RTX PRO 6000), built on the warp-level MMAs (mma.sync).

o = (P V + S M) * v8_scale / l. A CTA takes 128 query rows of one (batch, head) (8 warps x 16 rows) over tiles of 128
keys; per key tile:
    * QK: S = Q' K'^T over the 192 channels of Q' and K' on the block-scaled NVFP4 MMA (kind::mxf4nvf4, m16n8k64,
      UE4M3 scales).
    * Softmax (softmax.py): online, log2 units, lazy rescale at T = 4, I-ExpCast into E4M3 P, row sum of quantized P.
    * PV: O += P V on the FP8 MMA (m16n8k32), V being the E4M3 V minus its means of every 128 keys.
    * Means term: the block sums of P times v_mean on BF16 MMAs. v_mean holds one row per 16 keys, a tile's mean in
      all 8 of its rows; the means MMA weights the rows by the 16-key block sums of P, which add up to the tile's.
Schedule:
    * MMA phase k = [PV(k - 1), means, QK(k)], k = 0 .. n (n: the key tiles of the CTA).
    * The warps are paired (w, w + 4) and the four pairs run independently. The two warps of a pair alternate in
      issuing MMAs under a named barrier of 64 threads, w first: one issues its MMA phase while the other runs the
      softmax of its scores.
    * The means of the step pair (2m, 2m + 1) take phase 2m + 2: 16 BF16 m16n8k16 (8 channel tiles x 2 query
      n-tiles), their v_mean rows in pair buffer m % 2. Those of an unpaired last step take the last phase, n.
    * Key tiles run diagonal first: the query tile's own key tile, then onward, wrapping; the partial last tile last.
Ring:
    * Stage k % 3 of the TMA ring holds exactly what phase k reads, under one full barrier: K' and its scale atoms of
      step k, V of step k - 1 and, for an even phase, the v_mean rows of its step pair in one of two pair buffers.
    * A warp waits for the barrier before its first fragment loads and its turn, so that a phase starts only when all
      of its operands are in shared memory. No warp waits for the others.
    * The softmax keeps the scores in registers, so the reads of a stage by a warp end with its MMA phase: it counts
      its release then, and the eighth warp to do so refills the stage with K' of step k + 3 and V of step k + 2.
Zero-P skipping, exact:
    * A warp-uniform mask of the 32-key quarters with a nonzero packed P byte picks the dense phase, the QK-only
      phase or, for a mixed tile, one indexed branch per quarter around its V loads and MMAs.
    * The V pass flags the key tiles with a non-finite V or v_mean (scan.py); a head with a flagged tile takes
      every quarter (0 * NaN must propagate).
Split tail:
    * One launch holds the whole units (query tile, head, batch) followed by the key-range pieces of the last
      units % nsm + nsm // 2 units of the grid (nsm: the SM count of the device; launch.split_plan).
    * A merge launch combines the FP32 partials of the pieces (epilogue.py).
"""

import math

import cutlass
import cutlass.cute as cute
from cutlass import dsl_user_op
from flashinfer.cute_dsl.attention.deco_attention.common.ptx import (
    asm,
    i32,
    i64,
)
from cutlass.cute.typing import Float32, Int32, Int64

from flashinfer.cute_dsl.attention.deco_attention.common.dsl import (
    barrier_cta_sync,
)
from flashinfer.cute_dsl.attention.deco_attention.common.mem import (
    gptr,
    load_invariant,
    mbar_wait,
    sptr,
)
from flashinfer.cute_dsl.attention.deco_attention.common.state import State
from flashinfer.cute_dsl.attention.deco_attention.sm120.ptx.fp8pv import (
    lane_zero,
    stage_next,
)
from .epilogue import inv_row_sums, store_partials, store_rows, store_zero_rows
from .._lse import store_lse
from .layout import (
    BAR_OFF,
    CNT_OFF,
    EP,
    K_BYTES,
    KT,
    LEN_OFF,
    NTHR,
    SF_OFF,
    SMEM_BYTES,
    STAGE_BYTES,
    STAGES,
    V_BYTES,
    V_OFF,
    V_PAYLOAD_BYTES,
    VM_BYTES,
    VM_PREV_OFF,
    lane_offsets,
)
from .mma import (
    DIST,
    load_q,
    means_last,
    means_pair_guarded,
    mma_phase,
    pv_sparse_quarters,
    store32,
)
from .softmax import softmax_tile
from .relx import fence_acq_rel_cta, release_issue, last_release_vote

EARLY = 4  # MMA steps before the end of a phase at which the warp hands the turn to its partner (tuning constant)


# ------------------------------------------------------------------------------------------------ CTA state


def pass_turn(st):
    pass


def take_turn(st, sw):
    mbar_wait(sw[0], sw[1])


def cta_state(
    tidx, qt, hh, bb, dist, pv_mass_skip=False, skip_v_mean_compensation=False
):
    """Return the state st of thread tidx of the CTA of unit (query tile qt, head hh, batch bb); dist: its lookahead.

    The steps of a CTA body share st; start_ring and load_operands complete it, then no step assigns a field. Fields:
        tidx, warp, lane, g, q, grp   the thread: its rows are g = lane / 4 and g + 8 of the warp, q = lane % 4 its
                                      place in the quad; grp 0: warps 0-3 (rows 0-63), 1: warps 4-7 (rows 64-127)
        qt, hh, bb, dist              the unit (query tile, head, batch) and the ldmatrix lookahead of the MMA phases
        bid_wait, bid_pass            the turn barriers of the warp pair (w, w + 4): this warp's and its partner's
        turn, turn_held               the turn of an MMA phase as mma_phase takes it: (take, pass, EARLY)
        sp, smem, fbar                shared memory: its pointer, its address, the address of the stages' full barriers
        tma, vnan                     start_ring: the TMA views, the non-finite flag of the head
        sc, lz                        load_operands: the score scale, the per-lane zero of the release count
        mma, voff, vmoff              load_operands: the thread's operands of mma_phase in its order (the Q' fragments
                                      and scale words, the per-lane offsets of the K' rows, K' scale words and V row,
                                      the lookahead), and the per-lane offsets of the V row and the v_mean rows
        O, P                          load_operands: the register tensors of the O accumulators and of the packed P
                                      with its block sums and quarter mask (softmax.py)
    """
    warp = tidx >> 5
    lane = tidx & 31
    g = lane >> 2
    q = lane & 3
    grp = warp >> 2  # 0: warps 0-3 (rows 0-63), 1: warps 4-7 (rows 64-127)
    warp & 3  # warps w and w + 4 form a pair and alternate in issuing MMAs
    st = State(
        tidx=tidx,
        qt=qt,
        hh=hh,
        bb=bb,
        warp=warp,
        lane=lane,
        g=g,
        q=q,
        grp=grp,
        dist=dist,
        pv_mass_skip=pv_mass_skip,
        skip_v_mean_compensation=skip_v_mean_compensation,
    )
    st.turn = None
    st.turn_held = None
    st.sp = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
    st.smem = Int32(st.sp.toint())
    st.fbar = st.smem + BAR_OFF
    return st


@cute.jit
def head_v_nan_128(vflags, tidx, nT):
    bad = Int32(0)
    for tile in cutlass.range(tidx, nT, 128, unroll=1):
        bad = bad | load_invariant(Int32, vflags + Int64(tile) * 4)
    return bad


@cute.jit
def start_ring(st, ops, H, nT, kv_head=None):
    """Set up the ring of the CTA before its first load: the bulk pointers, the stage barriers and counters (thread 0), st.vnan."""
    _, _, _, flags_ptr, tiles = ops
    head = st.hh if cutlass.const_expr(kv_head is None) else kv_head
    head_tiles = Int64(st.bb * H + head) * (2 * nT)
    st.k_base = tiles[0].toint() + head_tiles * K_BYTES
    st.v_base = tiles[1].toint() + head_tiles * V_PAYLOAD_BYTES
    if st.tidx == 0:
        for stage in cutlass.range_constexpr(STAGES):
            cute.arch.mbarrier_init(sptr(Int64, st.fbar + stage * 8), 1)
            cute.arch.store(sptr(Int32, st.smem + CNT_OFF + stage * 4), Int32(0))
        cute.arch.mbarrier_init_fence()
    barrier_cta_sync(Int32(0), thread_count=NTHR)
    st.vnan = Int32(0)


@cute.jit
def start_ring_early(st, ops, H, nT, kv_head, n, row, cache, first_tiles=None):
    """start_ring with the first two stages issued before the CTA barrier: thread 0 initializes the stage barriers and
    issues the copies of steps 0 and 1 with their key tiles read from the global row; then every thread loads its
    operands and caches its part of the row (cache()) before the barrier after which the phases read it."""
    _, _, _, flags_ptr, tiles = ops
    head_tiles = Int64(st.bb * H + kv_head) * (2 * nT)
    st.k_base = tiles[0].toint() + head_tiles * K_BYTES
    st.v_base = tiles[1].toint() + head_tiles * V_PAYLOAD_BYTES
    if st.tidx == 0:
        for stage in cutlass.range_constexpr(STAGES):
            cute.arch.mbarrier_init(sptr(Int64, st.fbar + stage * 8), 1)
            cute.arch.store(sptr(Int32, st.smem + CNT_OFF + stage * 4), Int32(0))
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(first_tiles is None):
            first = row(0)
            second = row(cutlass.min(1, n - 1))
        else:
            # the key tiles of steps 0 and 1, read by thread 0 before the count (the entry of step 1 is that of step
            # 0 when the row holds one tile)
            first = first_tiles[0]
            second = Int32(cutlass.select_(n > 1, first_tiles[1], first_tiles[0]))
        issue_tile(st, 0, first, first, Int32(1), Int32(0), first)
        issue_tile(st, 1, second, first, Int32(n > 1), Int32(1), first)
    st.vnan = Int32(0)


def load_operands(st, ops, S, H, nT):
    """Load what a thread keeps in registers over the key sequence."""
    q_ptr, qsf_ptr, ss_ptr, _, _ = ops
    if hasattr(st, "pre_q"):
        # loaded at the CTA start (gqa_core), the same words
        qa, sfq = st.pre_q
    else:
        qa, sfq = load_q(
            q_ptr.toint(),
            qsf_ptr,
            st.qt,
            st.warp,
            st.lane,
            st.g,
            st.q,
            st.bb,
            st.hh,
            S,
            H,
            nT,
        )
    st.sc = load_invariant(Float32, ss_ptr.toint())
    st.lz = lane_zero(st.sc, st.lane)
    koff_e, koff_o, sfoff, st.voff, st.vmoff, st.vm_pair = lane_offsets(st.lane)
    st.mma = (qa, sfq, koff_e, koff_o, sfoff, st.voff, st.dist)
    st.O = cute.make_rmem_tensor(cute.make_layout(64), Float32)
    st.O.fill(0.0)
    st.P = cute.make_rmem_tensor(cute.make_layout(21), Int32)
    st.P[16] = Int32(0)
    st.P[17] = Int32(0)


# ------------------------------------------------------------------------------------------------ stage ring


def release_count(st, stage):
    """Count the release of `stage` by this warp (its last read is behind it); return 1 on every lane when this warp
    counted last (the fourth release of the use), 0 otherwise."""
    cute.arch.sync_warp()
    return last_release_vote(
        release_issue(st.smem + CNT_OFF + stage * 4 + st.lz * 4, st.lane)
    )


@cute.jit
def rot_tile(k, rot, nm1):
    """Return the key tile of step k < nm1, diagonal first: (k + rot) mod nm1; the partial last tile stays last."""
    t = k + rot
    if t >= nm1:
        t = t - nm1
    return t


@dsl_user_op
def copy_k_bulk(dst, src, barrier, *, loc=None, ip=None):
    asm(
        f"cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [${0}], [${1}], {K_BYTES}, [${2}];",
        [i32(dst), i64(src), i32(barrier)],
        side_effects=True,
        loc=loc,
        ip=ip,
    )


def copy_bulk(nbytes):
    @dsl_user_op
    def copy(dst, src, barrier, *, loc=None, ip=None):
        asm(
            f"cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [${0}], [${1}], {nbytes}, [${2}];",
            [i32(dst), i64(src), i32(barrier)],
            side_effects=True,
            loc=loc,
            ip=ip,
        )

    return copy


copy_v_bulk = copy_bulk(V_PAYLOAD_BYTES)  # V with its v_mean rows
copy_vonly_bulk = copy_bulk(V_BYTES)  # V alone
copy_vm_bulk = copy_bulk(VM_BYTES)  # the v_mean rows alone


@cute.jit
def issue_tile(st, stage, ktile, vtile, has_k, has_v, ptile, elect=False):
    """Fill `stage` (layout.py): K' of key tile ktile (has_k) and V of vtile (has_v); stage 0 with the v_mean rows of
    vtile, and those of ptile (the step before) into the slot of stage 1, stage 1 without them, or with those of vtile
    in its K' region when it takes no K' (the last phase). elect: the whole warp calls it and elect.sync picks the
    issuing lane (otherwise lane 0 alone, the caller's branch)."""
    if cutlass.const_expr(elect):
        with cute.arch.elect_one():
            _issue_tile_body(st, stage, ktile, vtile, has_k, has_v, ptile)
    else:
        if st.lane == 0:
            _issue_tile_body(st, stage, ktile, vtile, has_k, has_v, ptile)


@cute.jit
def _issue_tile_body(st, stage, ktile, vtile, has_k, has_v, ptile):
    barrier = st.fbar + stage * 8
    dst = st.smem + stage * STAGE_BYTES
    vsrc = st.v_base + Int64(vtile) * V_PAYLOAD_BYTES
    if cutlass.const_expr(st.skip_v_mean_compensation):
        cute.arch.mbarrier_arrive_and_expect_tx(
            sptr(Int64, barrier), has_k * K_BYTES + has_v * V_BYTES
        )
        if has_k != 0:
            copy_k_bulk(dst, st.k_base + Int64(ktile) * K_BYTES, barrier)
        if has_v != 0:
            copy_vonly_bulk(dst + V_OFF, vsrc, barrier)
    elif stage == 0:
        cute.arch.mbarrier_arrive_and_expect_tx(
            sptr(Int64, barrier),
            has_k * K_BYTES + has_v * (V_PAYLOAD_BYTES + VM_BYTES),
        )
        if has_k != 0:
            copy_k_bulk(dst, st.k_base + Int64(ktile) * K_BYTES, barrier)
        if has_v != 0:
            copy_v_bulk(dst + V_OFF, vsrc, barrier)
            copy_vm_bulk(
                st.smem + VM_PREV_OFF,
                st.v_base + Int64(ptile) * V_PAYLOAD_BYTES + V_BYTES,
                barrier,
            )
    else:
        cute.arch.mbarrier_arrive_and_expect_tx(
            sptr(Int64, barrier),
            has_k * K_BYTES + has_v * (V_BYTES + (1 - has_k) * VM_BYTES),
        )
        if has_k != 0:
            copy_k_bulk(dst, st.k_base + Int64(ktile) * K_BYTES, barrier)
        if has_v != 0:
            if has_k == 0:
                copy_vm_bulk(dst, vsrc + V_BYTES, barrier)
            copy_vonly_bulk(dst + V_OFF, vsrc, barrier)


# The key range of a CTA is rng = (t0, n, rot, lim), four functions of no argument: the n() >= 1 tiles from t0(), step
# j taking tile range_tile(j) in the order of a whole unit (diagonal first with rot(), the last tile last) or, with rot
# 0, of a key-range piece; lim(): the valid keys of the last tile.


def valid_keys(st):
    """Return the valid tokens of the batch element (with lengths), stored by thread 0 before the start_ring barrier."""
    return cute.arch.load(sptr(Int32, st.smem + LEN_OFF), Int32)


@cute.jit
def range_tile(j, rng):
    """Return the key tile of step j of the range rng; a step past the last counts as the last."""
    n = rng[1]()
    return rng[4](cutlass.min(j, n - 1))


@cute.jit
def first_stages(st, rng):
    n = rng[1]()
    issue_tile(st, 0, rng[4](0), rng[4](0), Int32(1), Int32(0), rng[4](0))
    issue_tile(st, 1, range_tile(1, rng), rng[4](0), Int32(n > 1), Int32(1), rng[4](0))


@cute.jit
def refill_loop(st, old, k, stage, rng, tiles=None):
    if old != 0:
        n = rng[1]()
        j = k + 2
        ktile = rng[4](cutlass.min(j, n - 1))
        if cutlass.const_expr(tiles is None):
            vtile = rng[4](j - 1)
            ptile = rng[4](k)
        else:
            # the key tiles of steps k + 1 and k, already in registers (the loop's tile_nx and tile)
            vtile, ptile = tiles
        fence_acq_rel_cta()
        cute.arch.fence_proxy("async.shared", space="cta")
        issue_tile(st, stage, ktile, vtile, Int32(j < n), Int32(1), ptile, elect=True)


# ------------------------------------------------------------------------------------------------ phases


def qk_phase(st, base, kwait, turn, allowed):
    return mma_phase(
        st.P,
        st.O,
        None,
        base,
        base + SF_OFF,
        *st.mma,
        kwait=kwait,
        turn=turn,
        half=Int32(allowed == 2),
    )


def softmax_init():
    """Return the initial softmax state: anchors -inf, row sums 0, path 1 (-inf anchors need the safe landing path)."""
    return Float32(-math.inf), Float32(-math.inf), Float32(0.0), Float32(0.0), Int32(1)


def softmax_step(
    st, acc, sm, lim, tile, stage=None, refill=None, tail_tile=None, after_release=None
):
    release = (lambda: release_count(st, stage)) if stage is not None else None
    allowed = Int32(1) << (tile & 1)
    mask_if = None if tail_tile is None else tile == tail_tile
    return softmax_tile(
        acc,
        st.O,
        st.P,
        *sm,
        st.sc,
        st.q,
        lim,
        release,
        refill,
        allowed,
        mask_if,
        after_release,
        st.pv_mass_skip,
        not st.skip_v_mean_compensation,
    )


def pv_qk_two_quarters(st, dst, base, ready, allowed, means=None):
    # Keep the fragment lookahead across PV, means, and QK.
    acc = mma_phase(
        st.P,
        st.O,
        base + V_OFF,
        base,
        base + SF_OFF,
        *st.mma,
        swait=ready,
        vmoff=st.vmoff,
        means=means,
        half=Int32(allowed == 2),
    )
    store32(dst, acc)


@cute.jit
def loop_phase(st, k, stage, ph, nzp, sm, refill, tile, lim, kv_len=None):
    """Run phase k of 1 .. n - 2 on its stage, k % STAGES (ph: the parity of its full barrier), then the softmax of tile k.

    * PV(k - 1), for an even k the means of the step pair (k - 2, k - 1), and QK(k), in the form the quarter mask of P
      picks; the softmax counts the release of the stage and lets the eighth warp refill it (refill(count)).
    * nzp: the P of step k - 2 had a nonzero byte (or V / v_mean a non-finite value); returned for step k - 1 with
      the softmax state.
    """
    P = st.P
    O = st.O
    allowed = Int32(1) << (tile & 1)
    stk = st.smem + stage * STAGE_BYTES
    sw = (st.fbar + stage * 8, ph)
    pv_mask = P[20]
    nz = Int32(0)
    mcond = Int32(0)
    if cutlass.const_expr(not st.skip_v_mean_compensation):
        # Use the exact nonzero bits for the mean MMA, even when T800 drops PV.
        if cutlass.const_expr(st.pv_mass_skip):
            nz = Int32((pv_mask & 12) != 0)
        elif pv_mask != 0:
            nz = Int32(1)
        mpar = k & 1
        mcond = (mpar ^ 1) & (nz | nzp)
        mbase = stk + st.vm_pair
    if cutlass.const_expr(st.pv_mass_skip):
        pv_mask = pv_mask & 3
    A2 = cute.make_rmem_tensor(cute.make_layout(32), Float32)
    if pv_mask == 3:
        if cutlass.const_expr(st.skip_v_mean_compensation):
            pv_qk_two_quarters(st, A2, stk, sw, allowed)
        elif mpar == 0:
            pv_qk_two_quarters(st, A2, stk, sw, allowed, (mbase,))
        else:
            pv_qk_two_quarters(st, A2, stk, sw, allowed)
    elif (pv_mask | mcond) == 0:
        store32(A2, qk_phase(st, stk, sw, st.turn, allowed))
    else:
        take_turn(st, sw)
        if pv_mask != 0:
            pv_sparse_quarters(P, O, stk + V_OFF, st.voff, pv_mask)
        if cutlass.const_expr(not st.skip_v_mean_compensation):
            means_pair_guarded(mcond, P, O, mbase, st.vmoff)
        store32(A2, qk_phase(st, stk, None, st.turn_held, allowed))
    acc2 = [[A2[4 * n + e] for e in range(4)] for n in range(8)]
    if cutlass.const_expr(kv_len is not None):
        # the valid keys of the next step's tile, read behind the release (used in the loop tail)
        sm, length = softmax_step(
            st, acc2, sm, lim, tile, stage=stage, refill=refill, after_release=kv_len
        )
        return nz, sm, length
    sm = softmax_step(st, acc2, sm, lim, tile, stage=stage, refill=refill)
    return nz, sm


@cute.jit
def last_qk_phase(st, kl, nzp, sm, lim, tile, tail_tile):
    """Run phase kl = n - 1 >= 1 of a range, then the softmax of its last tile with the keys from lim on masked.
    PV(kl - 1), for an even kl the means of the step pair (kl - 2, kl - 1) (behind their branch on nzp when P is zero),
    and QK(kl). No phase reuses the stage, so the softmax counts no release. Returns as loop_phase."""
    P = st.P
    O = st.O
    allowed = Int32(1) << (tile & 1)
    stk = st.smem + (kl % STAGES) * STAGE_BYTES
    sw = (st.fbar + (kl % STAGES) * 8, (kl // STAGES) & 1)
    pvn = Int32(0)
    pv_mask3 = P[20]
    if cutlass.const_expr(not st.skip_v_mean_compensation):
        exact_mask = (
            (pv_mask3 & 12) if cutlass.const_expr(st.pv_mass_skip) else pv_mask3
        )
        pvn = Int32((exact_mask | st.vnan) != 0)
        mpar3 = kl & 1
        mcond3 = (mpar3 ^ 1) & (pvn | nzp)
        mbase3 = stk + st.vm_pair
    if cutlass.const_expr(st.pv_mass_skip):
        pv_mask3 = pv_mask3 & 3
    A3 = cute.make_rmem_tensor(cute.make_layout(32), Float32)
    if pv_mask3 == 3:
        # every quarter of P nonzero: the dense phase of the loop (the means of the pair for an even kl)
        if cutlass.const_expr(st.skip_v_mean_compensation):
            pv_qk_two_quarters(st, A3, stk, sw, allowed)
        elif mpar3 == 0:
            pv_qk_two_quarters(st, A3, stk, sw, allowed, (mbase3,))
        else:
            pv_qk_two_quarters(st, A3, stk, sw, allowed)
    else:
        take_turn(st, sw)
        if pv_mask3 != 0:
            pv_sparse_quarters(P, O, stk + V_OFF, st.voff, pv_mask3)
        if cutlass.const_expr(not st.skip_v_mean_compensation):
            means_pair_guarded(mcond3, P, O, mbase3, st.vmoff)
        store32(A3, qk_phase(st, stk, None, st.turn_held, allowed))
    acc3 = [[A3[4 * n + e] for e in range(4)] for n in range(8)]
    sm = softmax_step(st, acc3, sm, lim, tile, tail_tile=tail_tile)
    return pvn, sm


@cute.jit
def last_pv_phase(st, n, nzp):
    """Run phase n, the last of a CTA with n key tiles, after the wait for stage n % STAGES and for the turn.
    PV(n - 1) from the stage, skipped for a zero P, and the means of the last step pair (even n; nzp: the nonzero-P
    flag of its first step) or of the unpaired last step."""
    take_turn(st, (st.fbar + (n % STAGES) * 8, (n // STAGES) & 1))
    pv_mask = st.P[20]
    if cutlass.const_expr(st.pv_mass_skip):
        pv_mask = pv_mask & 3
    stk = st.smem + (n % STAGES) * STAGE_BYTES
    if pv_mask == 3:
        # every quarter of P nonzero: the PV MMAs of the dense phase
        mma_phase(st.P, st.O, stk + V_OFF, None, None, *st.mma, vmoff=st.vmoff)
    elif pv_mask != 0:
        pv_sparse_quarters(st.P, st.O, stk + V_OFF, st.voff, pv_mask)
    # an even n: the pair (n - 2, n - 1) from stage 0; an odd n: the unpaired step n - 1, its v_mean rows in the K'
    # region of stage 1
    if cutlass.const_expr(not st.skip_v_mean_compensation):
        exact_mask = (
            (st.P[20] & 12) if cutlass.const_expr(st.pv_mass_skip) else st.P[20]
        )
        pvl = Int32((exact_mask | st.vnan) != 0)
        means_last(
            (n & 1) ^ 1,
            pvl,
            nzp,
            st.P,
            st.O,
            stk + st.vm_pair,
            stk,
            st.vmoff,
        )


# ------------------------------------------------------------------------------------------------ CTA body
def full_phase_limit(rng, tile, tail_tile):
    # In sorted rows the partial physical tile can only be the final selected tile.
    return rng[3](tile) if tail_tile is None else KT


@cute.jit
def run_phases(st, ops, rng, S, H, tail_tile, kv=None, prologue=None):
    """Run the phases 0 .. n of a CTA over the key tiles of its range rng; return the softmax state. A single tile goes
    from its QK straight to the last phase."""
    nT = (S + KT - 1) // KT
    n = rng[1]()
    refill = lambda old, k, stage: refill_loop(st, old, k, stage, rng)  # noqa: E731
    if cutlass.const_expr(prologue is not None):
        # the first copies go out before the row is cached; the operand loads overlap both
        kv_heads, kv_head, kv_tiles = kv
        row, cache = prologue[0], prologue[1]
        start_ring_early(
            st,
            ops,
            kv_heads,
            kv_tiles,
            kv_head,
            n,
            row,
            cache,
            prologue[2] if len(prologue) > 2 else None,
        )
        load_operands(st, ops, S, H, nT)
        cache()
        # the barrier before any warp waits on a stage barrier or reads the cached row
        barrier_cta_sync(Int32(0), thread_count=NTHR)
    else:
        if cutlass.const_expr(kv is None):
            start_ring(st, ops, H, nT)
        else:
            kv_heads, kv_head, kv_tiles = kv
            start_ring(st, ops, kv_heads, kv_tiles, kv_head)
        if st.warp == 0:
            first_stages(st, rng)
        load_operands(st, ops, S, H, nT)
    sm = softmax_init()
    nzp = Int32(
        0
    )  # step k - 2's P had a nonzero byte (or V / v_mean a non-finite value)
    # ---- phase 0: QK(0)
    first = rng[4](0)
    acc = qk_phase(st, st.smem, (st.fbar, Int32(0)), st.turn, Int32(1) << (first & 1))
    if n == 1:
        sm = softmax_step(st, acc, sm, rng[3](first), first, tail_tile=tail_tile)
    else:
        # a full K64 takes the softmax traced without the key mask (as in the loop); a partial one the masked one
        lim0 = full_phase_limit(rng, first, tail_tile)
        if lim0 == KT:
            sm = softmax_step(
                st,
                acc,
                sm,
                KT,
                first,
                stage=0,
                refill=lambda old: refill_loop(st, old, 0, 0, rng),
            )
        else:
            sm = softmax_step(
                st,
                acc,
                sm,
                lim0,
                first,
                stage=0,
                refill=lambda old: refill_loop(st, old, 0, 0, rng),
            )
    sk_i = Int32(1)  # stage of step k (loop-carried: no modulo in the loop)
    ph = Int32(0)  # its full-barrier parity, (k // STAGES) & 1
    # ---- phases k = 1 .. n - 2
    if cutlass.const_expr(tail_tile is None):
        # the key tile and valid keys of the next step are read one step ahead; a full K64 (lim == KT) takes the
        # phase traced without the mask code, a partial one the masked phase
        tile_nx = range_tile(1, rng)
        lim_nx = rng[3](tile_nx)
        if cutlass.const_expr(len(rng) > 6 and rng[6] is not None):
            # the row is cached with a full-K64 flag per entry: a full tile takes the phase traced without the mask
            # code; a partial one reads its valid keys (kv_sizes) for the masked phase
            full_nx = Int32(lim_nx == KT)
            for k in cutlass.range(1, n - 1, unroll=1):
                tile = tile_nx
                full = full_nx
                entry_nx = rng[6](k + 1)
                tile_nx = entry_nx & 0x7FFF
                full_nx = entry_nx >> 15
                refill_k = lambda old: refill_loop(
                    st, old, k, sk_i, rng, (tile_nx, tile)
                )  # noqa: E731
                if full != 0:
                    nzp, sm = loop_phase(st, k, sk_i, ph, nzp, sm, refill_k, tile, KT)
                else:
                    nzp, sm = loop_phase(
                        st, k, sk_i, ph, nzp, sm, refill_k, tile, rng[3](tile)
                    )
                sk_i, ph = stage_next(sk_i, ph, STAGES)
        else:
            for k in cutlass.range(1, n - 1, unroll=1):
                tile = tile_nx
                lim = lim_nx
                tile_nx = rng[4](k + 1)
                # the valid keys of tile_nx are read in the softmax, right behind the stage release, and turned into
                # the next step's limit here, in the loop tail
                kv_len = lambda: rng[5](tile_nx)  # noqa: E731
                len_nx = Int32(64)
                if lim == KT:
                    nzp, sm, len_nx = loop_phase(
                        st,
                        k,
                        sk_i,
                        ph,
                        nzp,
                        sm,
                        lambda old: refill_loop(st, old, k, sk_i, rng, (tile_nx, tile)),
                        tile,
                        KT,
                        kv_len,
                    )
                else:
                    nzp, sm, len_nx = loop_phase(
                        st,
                        k,
                        sk_i,
                        ph,
                        nzp,
                        sm,
                        lambda old: refill_loop(st, old, k, sk_i, rng, (tile_nx, tile)),
                        tile,
                        lim,
                        kv_len,
                    )
                lim_nx = Int32(
                    cutlass.select_(len_nx == 64, KT, 64 * (tile_nx & 1) + len_nx)
                )
                sk_i, ph = stage_next(sk_i, ph, STAGES)
    else:
        for k in cutlass.range(1, n - 1, unroll=1):
            tile = rng[4](k)
            lim = full_phase_limit(rng, tile, tail_tile)
            nzp, sm = loop_phase(
                st, k, sk_i, ph, nzp, sm, lambda old: refill(old, k, sk_i), tile, lim
            )
            sk_i, ph = stage_next(sk_i, ph, STAGES)
    # ---- phase n - 1 of n >= 2: PV(n - 2), means(n - 2), QK(n - 1) with the last tile's mask
    if n >= 2:
        last = rng[4](n - 1)
        lim_last = rng[3](last)
        if cutlass.const_expr(tail_tile is None):
            # a full K64 takes the last QK phase traced without the key mask; a partial one the masked one
            if lim_last == KT:
                nzp, sm = last_qk_phase(st, n - 1, nzp, sm, KT, last, tail_tile)
            else:
                nzp, sm = last_qk_phase(st, n - 1, nzp, sm, lim_last, last, tail_tile)
        else:
            nzp, sm = last_qk_phase(st, n - 1, nzp, sm, lim_last, last, tail_tile)
    # ---- phase n: PV(n - 1) from stage n % 3 and the means of the last step pair (or unpaired last step)
    # (every phase waits for its stage, so no copy is in flight after it)
    last_pv_phase(st, n, nzp)
    return sm


@cute.jit
def run_unit(
    st,
    ops,
    rng,
    whole,
    vs_ptr,
    o_ptr,
    part_ptr,
    slot,
    S,
    H,
    valid_tokens,
    tail_tile,
    sink_ptr,
    kv=None,
    prologue=None,
    lse_ptr=None,
):
    """Run the phases of the CTA over its range rng, then store the final BF16 rows of a whole unit (those from the
    length on as zeros) or the FP32 partials of piece `slot` for the merge."""
    anc0, anc1, l0, l1, _ = run_phases(st, ops, rng, S, H, tail_tile, kv, prologue)
    if whole:
        # row sums over the quad; o = O * v8_scale / l, staged through stages 0 and 1 as bf16 rows
        if cutlass.const_expr(sink_ptr is not None):
            sink_addr = sink_ptr.toint() + Int64(st.hh) * (sink_ptr.dtype.width // 8)
            sink = Float32(load_invariant(sink_ptr.dtype, sink_addr))
            f = inv_row_sums(
                l0, l1, st.q, (anc0, anc1), sink * Float32(math.log2(math.e))
            )
        else:
            f = inv_row_sums(l0, l1, st.q)
        if cutlass.const_expr(lse_ptr is not None):
            store_lse(lse_ptr, st, S, H, valid_tokens, anc0, anc1, l0, l1)
        # the warp pairs run independently: every warp must be past its last stage read before the stages are reused
        barrier_cta_sync(Int32(0), thread_count=NTHR)
        store_rows(
            st.O,
            f,
            load_invariant(Float32, vs_ptr.toint()),
            st.smem + st.grp * STAGE_BYTES + (st.warp & 3) * (16 * EP),
            st.g,
            st.q,
            st.lane,
            st.warp,
            st.qt,
            o_ptr.toint(),
            st.bb,
            st.hh,
            S,
            H,
            valid_tokens,
        )
    else:
        store_partials(part_ptr, slot, st.tidx, st.O, anc0, anc1, l0, l1)


def key_limit(tile, valid_tokens):
    if valid_tokens is None:
        return KT
    return cutlass.min(KT, valid_tokens - (tile >> 1) * KT)


@cute.jit
def unit_body(
    ops,
    vs_ptr,
    o_ptr,
    part_ptr,
    membership_ptr,
    tile_ptr,
    counts_ptr,
    S,
    H,
    n_full,
    capacity,
    bid,
    valid_tokens,
    tail_tile,
    sink_ptr,
):
    nq = (S + 63) // 64
    tidx = Int32(cute.arch.thread_idx()[0])
    st = cta_state(tidx, bid % nq, (bid // nq) % H, bid // (nq * H), DIST)
    row = Int64(bid)
    tilebase = tile_ptr.toint() + row * capacity * 4
    n = cute.arch.load(gptr(Int32, counts_ptr.toint() + row * 4), Int32)
    cached_idx = st.smem + SMEM_BYTES
    for j in cutlass.range(tidx, n, NTHR, unroll=1):
        key = cute.arch.load(gptr(Int32, tilebase + Int64(j) * 4), Int32)
        cute.arch.store(sptr(Int32, cached_idx + j * 4), key)
    rng = (
        lambda: Int32(0),
        lambda: n,
        lambda: Int32(0),
        lambda tile: key_limit(tile, valid_tokens),
        lambda j: cute.arch.load(sptr(Int32, cached_idx + j * 4), Int32),
    )
    if n > 0:
        run_unit(
            st,
            ops,
            rng,
            True,
            vs_ptr,
            o_ptr,
            part_ptr,
            Int32(0),
            S,
            H,
            valid_tokens,
            tail_tile,
            sink_ptr,
        )
    else:
        store_zero_rows(st.lane, st.warp, st.qt, o_ptr.toint(), st.bb, st.hh, S, H)


# ------------------------------------------------------------------------------------------------ kernel
@cute.kernel
def attn_kernel(
    q_ptr: cute.Pointer,
    qsf_ptr: cute.Pointer,
    ss_ptr: cute.Pointer,
    vs_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    part_ptr: cute.Pointer,
    flags_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    S: Int32,
    H: Int32,
    n_full: Int32,
    split: Int32,
    valid_tokens,
    tail_tile,
    sink_ptr,
    membership_ptr: cute.Pointer,
    tile_ptr: cute.Pointer,
    counts_ptr: cute.Pointer,
    order_ptr: cute.Pointer,
):
    """Run the attention: CTAs 0 .. n_full - 1 take whole query tiles, the others key-range pieces of the split tail.

    * S, H: the sequence length and the heads of the call; the pieces: split per unit, of the units from n_full on
      (launch.split_plan); part_ptr: their partials.
    * ss_ptr, vs_ptr: the score scale and v8_scale; flags_ptr: the per-tile flags of the V pass.
    * lens_ptr: None, or the valid prefix lengths, which the body then reads.
    """
    launch_slot, _, _ = cute.arch.block_idx()
    bid_ = cute.arch.load(
        gptr(Int32, order_ptr.toint() + Int64(launch_slot) * 4), Int32
    )
    # what the body reads: Q', its scales, the score scale, the V flags, and the TMA atoms and tensors of K', V,
    # the K' scales and v_mean
    tiles = (k_ptr, v_ptr)
    ops = (q_ptr, qsf_ptr, ss_ptr, flags_ptr, tiles)
    unit_body(
        ops,
        vs_ptr,
        o_ptr,
        part_ptr,
        membership_ptr,
        tile_ptr,
        counts_ptr,
        S,
        H,
        n_full,
        split,
        Int32(bid_),
        valid_tokens,
        tail_tile,
        sink_ptr,
    )
