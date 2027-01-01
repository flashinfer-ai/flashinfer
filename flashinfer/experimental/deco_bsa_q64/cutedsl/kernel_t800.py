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
"""SM120a two-stage Q64/K64 attention with uncentered FP8 V and optional T800 PV skipping."""

import math

import cutlass
import cutlass.cute as cute
from cutlass import dsl_user_op
from flashinfer.cute_dsl.attention.deco_attention.common.ptx import asm, i32, i64
from cutlass.cute.typing import Float32, Int32, Int64, Uint32

from flashinfer.cute_dsl.attention.deco_attention.common.dsl import barrier_cta_sync
from flashinfer.cute_dsl.attention.deco_attention.common.mem import (
    gptr,
    load_invariant,
    mbar_wait,
    sptr,
)
from flashinfer.cute_dsl.attention.deco_attention.common.state import State
from flashinfer.cute_dsl.attention.deco_attention.sm120.ptx.fp8pv import (
    atom_add_shared_u32_lane0,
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
    lane_offsets,
)
from .mma import (
    DIST,
    load_q,
    mma_phase,
    pv_sparse_quarters,
    store32,
)
from .softmax_t800 import softmax_tile

EARLY = 4  # MMA steps before the end of a phase at which the warp hands the turn to its partner (tuning constant)


# ------------------------------------------------------------------------------------------------ CTA state


def pass_turn(st):
    pass


def take_turn(st, sw):
    mbar_wait(sw[0], sw[1])


def cta_state(tidx, qt, hh, bb, dist):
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
def start_ring(st, ops, H, nT):
    """Set up the ring of the CTA before its first load: the bulk pointers, the stage barriers and counters (thread 0), st.vnan."""
    _, _, _, flags_ptr, tiles = ops
    flags_ptr.toint() + Int64((st.bb * H + st.hh) * nT) * 4
    head_tiles = Int64(st.bb * H + st.hh) * (2 * nT)
    st.k_base = tiles[0].toint() + head_tiles * K_BYTES
    st.v_base = tiles[1].toint() + head_tiles * V_PAYLOAD_BYTES
    if st.tidx == 0:
        for stage in cutlass.range_constexpr(STAGES):
            cute.arch.mbarrier_init(sptr(Int64, st.fbar + stage * 8), 1)
            cute.arch.store(sptr(Int32, st.smem + CNT_OFF + stage * 4), Int32(0))
        cute.arch.mbarrier_init_fence()
    barrier_cta_sync(Int32(0), thread_count=NTHR)
    st.vnan = Int32(0)


def load_operands(st, ops, S, H, nT):
    """Load what a thread keeps in registers over the key sequence."""
    q_ptr, qsf_ptr, ss_ptr, _, _ = ops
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
    koff_e, koff_o, sfoff, st.voff, st.vmoff = lane_offsets(st.lane)
    st.mma = (qa, sfq, koff_e, koff_o, sfoff, st.voff, st.dist)
    st.O = cute.make_rmem_tensor(cute.make_layout(64), Float32)
    st.O.fill(0.0)
    st.P = cute.make_rmem_tensor(cute.make_layout(21), Int32)
    st.P[16] = Int32(0)
    st.P[17] = Int32(0)
    st.saved_mean = cute.make_rmem_tensor(cute.make_layout(16), Uint32)
    st.saved_mean.fill(0)


# ------------------------------------------------------------------------------------------------ stage ring


def release_count(st, stage):
    """Count the release of `stage` by this warp (its last read is behind it); return the old count on every lane."""
    cute.arch.sync_warp()
    return cute.arch.shuffle_sync(
        atom_add_shared_u32_lane0(st.smem + CNT_OFF + stage * 4 + st.lz * 4, st.lane), 0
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


@dsl_user_op
def copy_v_bulk(dst, src, barrier, *, loc=None, ip=None):
    asm(
        f"cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [${0}], [${1}], {V_BYTES}, [${2}];",
        [i32(dst), i64(src), i32(barrier)],
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@cute.jit
def issue_tile(st, stage, ktile, vtile, has_k, has_v):
    if st.lane == 0:
        barrier = st.fbar + stage * 8
        dst = st.smem + stage * STAGE_BYTES
        cute.arch.mbarrier_arrive_and_expect_tx(
            sptr(Int64, barrier),
            has_k * K_BYTES + has_v * V_BYTES,
        )
        if has_k != 0:
            copy_k_bulk(dst, st.k_base + Int64(ktile) * K_BYTES, barrier)
        if has_v != 0:
            copy_v_bulk(
                dst + V_OFF, st.v_base + Int64(vtile) * V_PAYLOAD_BYTES, barrier
            )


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
    issue_tile(st, 0, rng[4](0), rng[4](0), Int32(1), Int32(0))
    issue_tile(st, 1, range_tile(1, rng), rng[4](0), Int32(n > 1), Int32(1))


@cute.jit
def refill_loop(st, old, k, stage, rng):
    if (old & 3) == 3:
        n = rng[1]()
        j = k + 2
        ktile = rng[4](cutlass.min(j, n - 1))
        vtile = rng[4](j - 1)
        cute.arch.fence_proxy("async.shared", space="cta")
        issue_tile(st, stage, ktile, vtile, Int32(j < n), Int32(1))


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
    st,
    acc,
    sm,
    lim,
    tile,
    pv_mass_skip: cutlass.Constexpr,
    stage=None,
    refill=None,
    tail_tile=None,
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
        pv_mass_skip,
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
def loop_phase(
    st, k, stage, ph, nzp, sm, refill, tile, lim, pv_mass_skip: cutlass.Constexpr
):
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
    if pv_mask != 0:
        nz = Int32(1)
    A2 = cute.make_rmem_tensor(cute.make_layout(32), Float32)
    if pv_mask == 3:
        pv_qk_two_quarters(st, A2, stk, sw, allowed)
    elif pv_mask == 0:
        store32(A2, qk_phase(st, stk, sw, st.turn, allowed))
    else:
        take_turn(st, sw)
        pv_sparse_quarters(P, O, stk + V_OFF, st.voff, pv_mask)
        store32(A2, qk_phase(st, stk, None, st.turn_held, allowed))
    acc2 = [[A2[4 * n + e] for e in range(4)] for n in range(8)]
    sm = softmax_step(st, acc2, sm, lim, tile, pv_mass_skip, stage=stage, refill=refill)
    return nz, sm


@cute.jit
def last_qk_phase(
    st, kl, nzp, sm, lim, tile, tail_tile, pv_mass_skip: cutlass.Constexpr
):
    """Run phase kl = n - 1 >= 1 of a range, then the softmax of its last tile with the keys from lim on masked.
    PV(kl - 1), for an even kl the means of the step pair (kl - 2, kl - 1) (behind their branch on nzp when P is zero),
    and QK(kl). No phase reuses the stage, so the softmax counts no release. Returns as loop_phase."""
    P = st.P
    O = st.O
    allowed = Int32(1) << (tile & 1)
    stk = st.smem + (kl % STAGES) * STAGE_BYTES
    sw = (st.fbar + (kl % STAGES) * 8, (kl // STAGES) & 1)
    pvn = Int32((P[20] | st.vnan) != 0)
    pv_mask3 = P[20]
    take_turn(st, sw)
    if pv_mask3 != 0:
        pv_sparse_quarters(P, O, stk + V_OFF, st.voff, pv_mask3)
    acc3 = qk_phase(st, stk, None, st.turn_held, allowed)
    sm = softmax_step(st, acc3, sm, lim, tile, pv_mass_skip, tail_tile=tail_tile)
    return pvn, sm


@cute.jit
def last_pv_phase(st, n, nzp):
    """Run phase n, the last of a CTA with n key tiles, after the wait for stage n % STAGES and for the turn.
    PV(n - 1) from the stage, skipped for a zero P, and the means of the last step pair (even n; nzp: the nonzero-P
    flag of its first step) or of the unpaired last step."""
    take_turn(st, (st.fbar + (n % STAGES) * 8, (n // STAGES) & 1))
    Int32((st.P[20] | st.vnan) != 0)
    pv_mask = st.P[20]
    if pv_mask != 0:
        pv_sparse_quarters(
            st.P, st.O, st.smem + (n % STAGES) * STAGE_BYTES + V_OFF, st.voff, pv_mask
        )


# ------------------------------------------------------------------------------------------------ CTA body
def full_phase_limit(rng, tile, tail_tile):
    # In sorted rows the partial physical tile can only be the final selected tile.
    return rng[3](tile) if tail_tile is None else KT


@cute.jit
def run_phases(st, ops, rng, S, H, tail_tile, pv_mass_skip: cutlass.Constexpr):
    """Run the phases 0 .. n of a CTA over the key tiles of its range rng; return the softmax state. A single tile goes
    from its QK straight to the last phase."""
    nT = (S + KT - 1) // KT
    n = rng[1]()
    refill = lambda old, k, stage: refill_loop(st, old, k, stage, rng)  # noqa: E731
    start_ring(st, ops, H, nT)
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
        sm = softmax_step(
            st, acc, sm, rng[3](first), first, pv_mass_skip, tail_tile=tail_tile
        )
    else:
        sm = softmax_step(
            st,
            acc,
            sm,
            full_phase_limit(rng, first, tail_tile),
            first,
            pv_mass_skip,
            stage=0,
            refill=lambda old: refill_loop(st, old, 0, 0, rng),
        )
    sk_i = Int32(1)  # stage of step k (loop-carried: no modulo in the loop)
    ph = Int32(0)  # its full-barrier parity, (k // STAGES) & 1
    # ---- phases k = 1 .. n - 2
    for k in cutlass.range(1, n - 1, unroll=1):
        tile = rng[4](k)
        lim = full_phase_limit(rng, tile, tail_tile)
        nzp, sm = loop_phase(
            st,
            k,
            sk_i,
            ph,
            nzp,
            sm,
            lambda old: refill(old, k, sk_i),
            tile,
            lim,
            pv_mass_skip,
        )
        sk_i, ph = stage_next(sk_i, ph, STAGES)
    # ---- phase n - 1 of n >= 2: PV(n - 2), means(n - 2), QK(n - 1) with the last tile's mask
    if n >= 2:
        last = rng[4](n - 1)
        nzp, sm = last_qk_phase(
            st, n - 1, nzp, sm, rng[3](last), last, tail_tile, pv_mass_skip
        )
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
    pv_mass_skip: cutlass.Constexpr,
    lse_ptr=None,
):
    """Run the phases of the CTA over its range rng, then store the final BF16 rows of a whole unit (those from the
    length on as zeros) or the FP32 partials of piece `slot` for the merge."""
    anc0, anc1, l0, l1, _ = run_phases(st, ops, rng, S, H, tail_tile, pv_mass_skip)
    if whole:
        # row sums over the quad; o = O * v8_scale / l, staged through stages 0 and 1 as bf16 rows
        if cutlass.const_expr(sink_ptr is not None):
            sink_addr = sink_ptr.toint() + Int64(st.hh) * (sink_ptr.dtype.width // 8)
            sink = Float32(load_invariant(sink_ptr.dtype, sink_addr))
            f, sink_scale = inv_row_sums(
                l0, l1, st.q, (anc0, anc1), sink * Float32(math.log2(math.e))
            )
        else:
            f, sink_scale = inv_row_sums(l0, l1, st.q)
        if cutlass.const_expr(lse_ptr is not None):
            upper = S if valid_tokens is None else valid_tokens
            sink_log2 = None if sink_ptr is None else sink * Float32(math.log2(math.e))
            store_lse(lse_ptr, st, S, H, upper, anc0, anc1, l0, l1, sink_log2)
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
            sink_scale,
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
    pv_mass_skip: cutlass.Constexpr,
    lse_ptr=None,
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
            pv_mass_skip,
            lse_ptr,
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
    pv_mass_skip: cutlass.Constexpr,
    lse_ptr=None,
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
        pv_mass_skip,
        lse_ptr,
    )
