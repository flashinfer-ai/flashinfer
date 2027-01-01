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
"""SM120 indexed TMA pipeline, adapted from DeCo sm120/fp8pv/{kernel,launch}.py.

The native FP4 MMA, FP8 softmax/PV and BF16 mean correction are shared
with dense DeCo. Each CTA follows one independent KV list. Phase j loads
K[j] and V[j-1]. The default path combines eight V means per correction.
The optional PV mask uses the native two-tile correction.
"""

import math
from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import dsl_user_op

from ...cute_dsl.attention.deco_attention import inputs, runtime
from ...cute_dsl.attention.deco_attention.common.expmath import bf16x2, u2f
from ...cute_dsl.attention.deco_attention.common.mem import gptr, load_invariant, sptr
from ...cute_dsl.attention.deco_attention.common.ptx import asm, early, f32, i32, tied
from ...cute_dsl.attention.deco_attention.constants import RESCALE_THRESHOLD
from ...cute_dsl.attention.deco_attention.runtime import (
    compiled,
    current_stream,
    gmem_ptr,
)
from ...cute_dsl.attention.deco_attention.sm120 import fp8pv
from ...cute_dsl.attention.deco_attention.sm120.fp8pv import kernel as K
from ...cute_dsl.attention.deco_attention.sm120.fp8pv.layout import (
    CNT_OFF,
    EP,
    K_BYTES,
    K_STEPS,
    KA_BYTES,
    KT,
    NTHR,
    QT,
    SF_BYTES,
    SMEM_BYTES,
    STAGE_BYTES,
    STAGES,
    V_BYTES,
    VM_BYTES,
    VMP_OFF,
)
from ...cute_dsl.attention.deco_attention.sm120.fp8pv.mma import means_pair
from ...cute_dsl.attention.deco_attention.sm120.fp8pv.softmax import rescale_o, tile_max
from ...cute_dsl.attention.deco_attention.sm120.prep import chain
from ...cute_dsl.attention.deco_attention.sm120.prep.basis import basis_cta
from ...cute_dsl.attention.deco_attention.sm120.ptx.fp8pv import (
    compare,
    expcast_guard,
    land_pack,
    landed_flags,
)
from ...cute_dsl.attention.deco_attention.sm120.ptx.nvfp4pv import bulk_complete


# Only the basis CTAs are needed. The separate uncentered V encoder
# below is shared with the tcgen05 backend.
@cute.kernel
def _basis(
    q,
    k,
    v,
    rows,
    had,
    ut,
    vmax,
    done,
    B,
    S,
    H,
    qp,
    kp,
    vp,
    T,
    nqk,
    bh,
    spare,
    fused: cutlass.Constexpr,
    lens,
    mode,
):
    basis_cta(
        q,
        k,
        rows,
        had,
        ut,
        done,
        S,
        H,
        qp,
        kp,
        T,
        nqk,
        bh,
        spare,
        False,
        lambda cta, tid, sb: None,
        None,
        None,
        lens,
        mode,
    )


_host = chain.make_host(_basis, None, 0, 0)
_prep_cache: dict[tuple, Callable] = {}


def prepare_raw_v(q, k, v, workspace, module):
    b, s, h, _ = q.shape
    dev = q.device
    nsm = runtime.num_sms(dev)
    buf = runtime.carve(workspace, fp8pv.layout(b, s, h, nsm))
    rows = inputs.sample_rows(s, dev, rank=32)
    _, items, ctas, _, _, enc = chain._grids(b, s, h, nsm)
    # Compile the basis/QK/encode chain without separate V work, and
    # schedule zero spare CTAs (no V scan in the basis launch).
    fn = chain._compile(_host, _prep_cache, dev, True, False)
    fn(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        rows.data_ptr(),
        inputs.hadamard(dev).data_ptr(),
        *(buf[name].data_ptr() for name in fp8pv.prep._HOST_BUFFERS),
        0,
        b,
        s,
        h,
        *runtime.token_pitches(q, k, v),
        rows.numel(),
        s // 128,
        fp8pv.prep.MIN_SCORE_LOG2,
        0,
        items,
        ctas,
        0,
        0,
        enc,
        1,
        current_stream(dev),
    )
    buf["v_flags"].zero_()
    module.encode_v(
        v, buf["v8"].view(torch.uint8), buf["v_mean"], buf["v8_scale"], True
    )
    return buf


def _clamp_tile(t, nt):
    return cutlass.min(cutlass.max(t, Int32(0)), nt - 1)


@cute.jit
def _tile(base, j, n, nt):
    # Invalid rows are signalled in the epilogue. Even on a bad row, never
    # submit an out-of-bounds TMA, including the final V-only phase.
    pos = cutlass.min(cutlass.max(j, Int32(0)), n - 1)
    return _clamp_tile(load_invariant(Int32, base + Int64(pos) * 4), nt)


def _mean_bank(st, j):
    # Double-buffer eight means in the space of two native pair buffers.
    return st.smem + VMP_OFF + (((j - 1) >> 3) & 1) * VM_BYTES


@cute.jit
def _issue_group(st, kt, vt, j, stage, n):
    atom_k, gk, sk, atom_v, gv, sv, atom_sf, gsf, ssf, _, _, _, _, bar = st.tma
    if st.lane == 0:
        cute.arch.mbarrier_arrive_and_expect_tx(
            sptr(Int64, st.fbar + stage * 8),
            Int32(j < n) * (K_BYTES + SF_BYTES) + Int32(j > 0) * (V_BYTES + 256),
        )
        if j > 0:
            # The dense V pass repeats each mean eight times. Only the
            # first row is needed. Put its two halves in separate 1 KiB
            # regions so the native transposed ldmatrix can load them.
            dst = _mean_bank(st, j) + ((j - 1) & 7) * 128
            src = st.maddr + Int64(vt) * VM_BYTES
            bulk_complete(dst, src, 128, st.fbar + stage * 8)
            bulk_complete(dst + 1024, src + 128, 128, st.fbar + stage * 8)
    if j < n:
        cute.copy(atom_k, gk[(None, kt)], sk[(None, stage)], tma_bar_ptr=bar + stage)
        cute.copy(atom_sf, gsf[(None, kt)], ssf[(None, stage)], tma_bar_ptr=bar + stage)
    if j > 0:
        cute.copy(atom_v, gv[(None, vt)], sv[(None, stage)], tma_bar_ptr=bar + stage)


def _sum_bf16_pair(z):
    w = Uint32(z)
    return u2f(w << Uint32(16)) + u2f(w & Uint32(0xFFFF0000))


def _pack_carry(st, carry):
    # Use the two BF16 operands per tile for the high and middle parts.
    # Keep every remaining bit in FP32 until the mean is available.
    # For weights below 2^-103, route the whole weight to the FMA below
    # to keep subnormal BF16 values out of the MMA.
    for h, dst in enumerate((18, 19, 16, 17)):
        weight = carry[h]
        high = Float32(cutlass.BFloat16(weight))
        mid = Float32(cutlass.BFloat16(weight - high))
        tiny = weight.bitcast(Int32) < (24 << 23)
        high = Float32(cutlass.select_(tiny, Float32(0.0), high))
        mid = Float32(cutlass.select_(tiny, Float32(0.0), mid))
        st.P[dst] = Int32(bf16x2(high, mid))
        carry[h] = (weight - high) - mid


@cute.jit
def _finish_means(st, carry, j):
    # This runs after the stage wait and before the next rescale. Each
    # quad shares two query rows. Broadcast the residual to all channels
    # of that query using the same row mapping as the output epilogue.
    bank = _mean_bank(st, j)
    active = Int32(0)
    for h in cutlass.range_constexpr(4):
        active = active | carry[h].bitcast(Int32)
    output, q, g = st.O, st.q, st.g
    if cute.arch.vote_ballot_sync(active != 0) != 0:
        for half in cutlass.range_constexpr(2):
            for i in cutlass.range(4, unroll=1):
                row = cutlass.min(i + half * 4, (j - 1) & 7)
                weights = [
                    cute.arch.shuffle_sync(
                        carry[(r >> 1) + half * 2], 8 * q + 4 * (r & 1) + i
                    )
                    for r in range(4)
                ]
                for ct in cutlass.range_constexpr(8):
                    for h in cutlass.range_constexpr(2):
                        addr = (
                            bank
                            + row * 128
                            + (ct // 4) * 1024
                            + (ct % 4) * 32
                            + (8 * h + g) * 2
                        )
                        val = Float32(sptr(cutlass.BFloat16, addr).load())
                        for r in cutlass.range_constexpr(4):
                            idx = 8 * ct + 4 * (r >> 1) + 2 * h + (r & 1)
                            output[idx] = cute.math.fma(
                                weights[r],
                                val,
                                output[idx],
                                rounding=cute.math.RoundingMode.NEAREST_EVEN,
                            )


@cute.jit
def _issue(st, base, j, stage, n, nt, raw: cutlass.Constexpr):
    kt = _tile(base, j, n, nt)
    vt = _tile(base, j - 1, n, nt)
    if cutlass.const_expr(st.grouped):
        _issue_group(st, kt, vt, j, stage, n)
    else:
        paired = ((j & 1) == 0) & (j > 0)
        nvm = Int32(cutlass.select_(paired, Int32(2), Int32(j == n)))
        first = _tile(base, j - 1 - Int32(paired), n, nt)
        if cutlass.const_expr(raw):
            nvm = Int32(0)
        K.issue_tile(
            st,
            stage,
            kt,
            vt,
            Int32(j < n),
            Int32(j > 0),
            first,
            vt,
            nvm,
            ((j - 1) >> 1) & 1,
        )


@cute.jit
def _refill(st, base, old, k, stage, n, nt, raw: cutlass.Constexpr):
    if (old & 7) == 7:
        if k + STAGES <= n:
            cute.arch.fence_proxy("async.shared", space="cta")
            _issue(st, base, k + STAGES, stage, n, nt, raw)


def _sum4(x):
    x += cute.arch.shuffle_sync_bfly(x, offset=1)
    return x + cute.arch.shuffle_sync_bfly(x, offset=2)


@cute.jit
def _mask(st, prev, sm):
    # Each lane already owns two BF16 16-key sums per row. Vote across
    # the 16 queries of one warp, leaving the denominator and means intact.
    active = Int32(0)
    for i in cutlass.range_constexpr(2):
        w = Uint32(st.P[16 + i])
        mass = u2f(w << Uint32(16)) + u2f(w & Uint32(0xFFFF0000))
        old = _sum4(prev[2 + i]) * cute.arch.exp2(prev[i] - sm[i])
        active |= Int32(mass > Float32(0.0008) * old)
    bits = active << st.q
    for i in cutlass.range_constexpr(5):
        bits |= cute.arch.shuffle_sync_bfly(bits, offset=1 << i)
    # Bit 4 keeps the mean correction live if no PV quarter survives.
    st.P[20] = Int32(cutlass.select_((bits == 0) & (st.P[20] != 0), Int32(16), bits))


@cute.jit
def _last(st, n, nzp, raw: cutlass.Constexpr):
    stage = n % STAGES
    K.take_turn(st, (st.fbar + stage * 8, (n // STAGES) & 1))
    addr = st.smem + stage * STAGE_BYTES
    mask = st.P[20] | (st.vnan * 15)
    K.pv_sparse_quarters(st.P, st.O, addr + K.V_OFF, st.voff, mask)
    if cutlass.const_expr(not raw):
        K.means_last(
            (n & 1) ^ 1,
            Int32(mask != 0),
            nzp,
            st.P,
            st.O,
            K.pair_buffer(st, n),
            addr,
            st.vmoff,
        )


@cute.jit
def _raw_phase(st, stage, parity, sm, refill):
    # With no means MMA, the even and odd phases use the same pipeline.
    addr = st.smem + stage * STAGE_BYTES
    wait = (st.fbar + stage * 8, parity)
    mask = st.P[20] | (st.vnan * 15)
    acc = [[Float32(0.0)] * 4 for _ in range(16)]
    if mask == 15:
        acc = K.pv_qk_phase(st, addr, wait)
    else:
        K.take_turn(st, wait)
        K.pv_sparse_quarters(st.P, st.O, addr + K.V_OFF, st.voff, mask)
        acc = K.qk_phase(st, addr, None, st.turn_held)
    return K.softmax_step(st, acc, sm, KT, stage=stage, refill=refill)


@dsl_user_op
def _pack_and_sum(xs, l0, l1, *, loc=None, ip=None):
    """Pack P for PV and retain the normalizer's partial sums for V means.

    Each lane owns two rows, with two groups of 16 keys per row. Before
    updating each row's running sum, save the sum of its two FP16 partials
    in FP32. The quad finishes the reduction after the second tile.
    """
    li, bsi, xi = 16, 18, 20
    body = [
        "{",
        ".reg .b16 hl, hh, ul, uh;",
        ".reg .b32 q<32>, y<8>, c<3>, w;",
        ".reg .f32 val;",
    ]
    for i in range(4):
        for e in range(4):
            # the unpack reads the two 16-bit halves of the packed word
            xa, xb = 8 * i + 2 * e, 8 * i + 2 * e + 1
            body += [
                f"cvt.rn.satfinite.e4m3x2.f16x2 hl, ${xi + xa};",
                f"cvt.rn.satfinite.e4m3x2.f16x2 hh, ${xi + xb};",
                "mov.b32 w, {hl, hh};",
                f"mov.b32 ${4 * i + e}, w;",
                "mov.b32 {ul, uh}, w;",
                f"cvt.rn.f16x2.e4m3x2 q{xa}, ul;",
                f"cvt.rn.f16x2.e4m3x2 q{xb}, uh;",
            ]
    for row in range(2):
        for i in range(4):
            b = 8 * i + 4 * row
            body += [
                f"add.rn.f16x2 c0, q{b}, q{b + 1};",
                f"add.rn.f16x2 c1, q{b + 2}, q{b + 3};",
                f"add.rn.f16x2 y{4 * row + i}, c0, c1;",
            ]
        y = 4 * row
        body += [
            f"add.rn.f16x2 c0, y{y}, y{y + 1};",
            f"add.rn.f16x2 c1, y{y + 2}, y{y + 3};",
            "add.rn.f16x2 c2, c0, c1;",
            "mov.b32 {hl, hh}, c2;",
            "cvt.f32.f16 val, hl;",
            f"add.rn.f32.f16 ${bsi + row}, hh, val;",
            f"add.rn.f32.f16 ${li + row}, hl, ${li + row};",
            f"add.rn.f32.f16 ${li + row}, hh, ${li + row};",
        ]

    body.append("}")
    result = asm(
        "\n".join(body),
        [i32(x) for x in xs] + [tied(li, f32(l0)), tied(li + 1, f32(l1))],
        [early(Int32)] * 16 + [Float32] * 2 + [early(Float32)] * 2,
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return result[:16], result[16], result[17], result[18:20]


@cute.jit
def _grouped_softmax(st, carry, acc, sm, stage, refill):
    """Use one anchor update for the output, the pending tile and completed pairs."""
    anc0, anc1, l0, l1, exp_path = sm
    P, O, sc, q = st.P, st.O, st.sc, st.q
    acc = [list(r) for r in acc]
    na0, na1 = anc0, anc1
    old = K.release_count(st, stage)
    xs = land_pack(acc, sc, anc0, anc1, exp_path)
    refill(old)
    # Only overflow changes the anchor. All four PV fragments run.
    fl = landed_flags(xs)
    if (fl & 1) != 0:
        m0, m1 = tile_max(acc, sc)
        mv0 = compare(m0, anc0 + RESCALE_THRESHOLD, "gt", Float32)
        mv1 = compare(m1, anc1 + RESCALE_THRESHOLD, "gt", Float32)
        na0 = Float32(cutlass.select_(mv0 != 0, m0, anc0))
        na1 = Float32(cutlass.select_(mv1 != 0, m1, anc1))
        exp_path = expcast_guard(sc, na0, na1)
        al0 = Float32(
            cutlass.select_(mv0 != 0, cute.arch.exp2(anc0 - na0), Float32(1.0))
        )
        al1 = Float32(
            cutlass.select_(mv1 != 0, cute.arch.exp2(anc1 - na1), Float32(1.0))
        )
        l0 = l0 * al0
        l1 = l1 * al1
        rescale_o(O, al0, al1, q)
        # Unissued mean weights must use the same scale as the accumulator.
        carry[0] = carry[0] * al0
        carry[1] = carry[1] * al1
        carry[2] = carry[2] * al0
        carry[3] = carry[3] * al1
        P[16] = (Int32(P[16]).bitcast(Float32) * al0).bitcast(Int32)
        P[17] = (Int32(P[17]).bitcast(Float32) * al1).bitcast(Int32)
        xs = land_pack(acc, sc, na0, na1, exp_path)

    P[18], P[19] = P[16], P[17]
    packed, l0, l1, sums = _pack_and_sum(xs, l0, l1)
    for e in cutlass.range_constexpr(16):
        P[e] = packed[e]
    P[16] = Float32(sums[0]).bitcast(Int32)
    P[17] = Float32(sums[1]).bitcast(Int32)
    return na0, na1, l0, l1, exp_path


@cute.jit
def _grouped_phases(st, sm, base, n, nt):
    carry = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    # The prologue is shared with the native path. Convert its local
    # BF16 pair once. Subsequent steps write an FP32 partial directly.
    for h in cutlass.range_constexpr(2):
        st.P[16 + h] = _sum_bf16_pair(st.P[16 + h]).bitcast(Int32)
    carry.fill(0.0)
    stage, parity = Int32(1), Int32(0)
    # Rows (2i, 2i+1) read one physical mean. A quad owns two
    # query rows and two of the eight weights for each row.
    st.vmoff[2] = (
        (st.lane >> 4) * 512 + ((st.lane & 7) >> 1) * 128 + ((st.lane >> 3) & 1) * 16
    )
    for j in cutlass.range(1, n, unroll=1):
        acc = [[Float32(0.0)] * 4 for _ in range(16)]
        addr = st.smem + stage * STAGE_BYTES
        wait = (st.fbar + stage * 8, parity)
        if (j & 7) == 0:
            _pack_carry(st, carry)
            acc = K.pv_qk_phase(st, addr, wait, _mean_bank(st, j))
            _finish_means(st, carry, j)
            carry.fill(0.0)
        else:
            acc = K.pv_qk_phase(st, addr, wait)
        sm = _grouped_softmax(
            st,
            carry,
            acc,
            sm,
            stage=stage,
            refill=lambda old: _refill(st, base, old, j, stage, n, nt, False),
        )
        # The second tile may rescale the first. Reduce both only now.
        if (j & 1) != 0:
            for h in cutlass.range_constexpr(2):
                a = Int32(st.P[18 + h]).bitcast(Float32)
                b = Int32(st.P[16 + h]).bitcast(Float32)
                x = Float32(cutlass.select_((st.q & 1) == 0, a, b))
                y = Float32(cutlass.select_((st.q & 1) == 0, b, a))
                tmp = x + cute.arch.shuffle_sync_bfly(y, offset=1)
                total = tmp + cute.arch.shuffle_sync_bfly(tmp, offset=2)
                for g in cutlass.range_constexpr(2):
                    sel = ((st.q & 2) == (j & 2)) & ((j & 4) == g * 4)
                    carry[h + 2 * g] = Float32(
                        cutlass.select_(sel, total, carry[h + 2 * g])
                    )
        stage, parity = K.stage_next(stage, parity, STAGES)
    K.take_turn(st, (st.fbar + stage * 8, parity))
    K.mma_phase(
        st.P, st.O, st.smem + stage * STAGE_BYTES + K.V_OFF, None, None, *st.mma
    )
    if (n & 1) != 0:
        for h in cutlass.range_constexpr(2):
            val = _sum4(Int32(st.P[16 + h]).bitcast(Float32))
            for g in cutlass.range_constexpr(2):
                carry[h + 2 * g] = Float32(
                    cutlass.select_(
                        st.q + 4 * g == ((n - 1) & 7), val, carry[h + 2 * g]
                    )
                )
    _pack_carry(st, carry)
    # Point the unused lanes at the last real mean, with zero weight.
    row = (st.lane >> 4) * 4 + ((st.lane & 7) >> 1)
    st.vmoff[2] = cutlass.min(row, (n - 1) & 7) * 128 + ((st.lane >> 3) & 1) * 16
    means_pair(st.P, st.O, _mean_bank(st, n), st.vmoff)
    _finish_means(st, carry, n)
    return sm


@cute.jit
def _start_ring(st, ops, base, n, nt, head):
    # As in dense start_ring, publish the barriers and counters before
    # the first TMA. The row validation reduction synchronizes the CTA.
    _, _, _, flags_ptr, tiles = ops
    st.tma = K.make_tma_views(st.sp, *tiles, st.hh, st.bb)
    if st.tidx == 0:
        for stage in cutlass.range_constexpr(STAGES):
            cute.arch.mbarrier_init(sptr(Int64, st.fbar + stage * 8), 1)
            cute.arch.store(sptr(Int32, st.smem + CNT_OFF + stage * 4), Int32(0))
        cute.arch.mbarrier_init_fence()

    flags = flags_ptr.toint() + Int64(head) * nt * 4
    bad, nonfinite = Int32(0), Int32(0)
    for i in cutlass.range(st.tidx, n, NTHR):
        val = load_invariant(Int32, base + Int64(i) * 4)
        prev = load_invariant(Int32, base + Int64(cutlass.max(i - 1, Int32(0))) * 4)
        bad |= Int32((val < 0) | (val >= nt) | ((i > 0) & (prev >= val)))
        # The grouped path always executes every PV MMA. Only paths with
        # quarter skipping need to check selected tiles for nonfinite V.
        if cutlass.const_expr(not st.grouped):
            tile = _clamp_tile(val, nt)
            nonfinite |= load_invariant(Int32, flags + Int64(tile) * 4)
    bad = Int32(K.barrier_cta_red(bad != 0, 0, K.BarrierRedux.OR, thread_count=NTHR))
    if cutlass.const_expr(not st.grouped):
        st.vnan = cute.arch.make_warp_uniform(
            Int32(
                K.barrier_cta_red(
                    nonfinite != 0, 0, K.BarrierRedux.OR, thread_count=NTHR
                )
            )
        )
    return bad


@cute.jit
def _phases(
    st, ops, base, n, S, H, skip_mass: cutlass.Constexpr, raw: cutlass.Constexpr
):
    nt = S // KT
    if st.warp == 4:
        _issue(st, base, Int32(0), 0, n, nt, raw)
        _issue(st, base, Int32(1), 1, n, nt, raw)
        if n >= 2:
            _issue(st, base, Int32(2), 2, n, nt, raw)
    if st.grp == 1:
        K.pass_turn(st)
    K.load_operands(st, ops, S, H, nt)
    acc = K.qk_phase(st, st.smem, (st.fbar, Int32(0)), st.turn)
    sm = K.softmax_step(
        st,
        acc,
        K.softmax_init(),
        KT,
        stage=0,
        refill=lambda old: _refill(st, base, old, Int32(0), 0, n, nt, raw),
    )
    if cutlass.const_expr(st.grouped):
        sm = _grouped_phases(st, sm, base, n, nt)
    else:
        nzp, stage, parity = Int32(0), Int32(1), Int32(0)
        for j in cutlass.range(1, n, unroll=1):
            prev = sm
            refill = lambda old: _refill(st, base, old, j, stage, n, nt, raw)  # noqa: E731
            if cutlass.const_expr(raw):
                sm = _raw_phase(st, stage, parity, sm, refill)
            else:
                nzp, sm = K.loop_phase(st, j, stage, parity, nzp, sm, refill)
            if cutlass.const_expr(skip_mass):
                _mask(st, prev, sm)
            stage, parity = K.stage_next(stage, parity, STAGES)
        _last(st, n, nzp, raw)
    if st.grp == 0:
        K.pass_turn(st)
    return sm


@cute.kernel
def attn_kernel(
    q_ptr: cute.Pointer,
    qsf_ptr: cute.Pointer,
    ss_ptr: cute.Pointer,
    vs_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    lse_ptr: cute.Pointer,
    flags_ptr: cute.Pointer,
    vm_ptr: cute.Pointer,
    tma_atom_k: cute.CopyAtom,
    tma_k: cute.Tensor,
    tma_atom_v: cute.CopyAtom,
    tma_v: cute.Tensor,
    tma_atom_s: cute.CopyAtom,
    tma_s: cute.Tensor,
    tma_atom_m: cute.CopyAtom,
    tma_m: cute.Tensor,
    S: Int32,
    H: Int32,
    n: Int32,
    ids_ptr: cute.Pointer,
    skip_mass: cutlass.Constexpr,
    raw: cutlass.Constexpr,
):
    bid = Int32(cute.arch.block_idx()[0])
    nt = S // KT
    st = K.cta_state(
        Int32(cute.arch.thread_idx()[0]),
        bid % nt,
        (bid // nt) % H,
        bid // (nt * H),
        K.DIST,
    )
    st.grouped = not raw and not skip_mass
    st.maddr = vm_ptr.toint() + Int64(bid // nt) * nt * VM_BYTES
    base = ids_ptr.toint() + Int64(bid) * n * 4
    tiles = (tma_atom_k, tma_k, tma_atom_v, tma_v, tma_atom_s, tma_s, tma_atom_m, tma_m)
    ops = (q_ptr, qsf_ptr, ss_ptr, flags_ptr, tiles)
    bad = _start_ring(st, ops, base, n, nt, bid // nt)
    sm = _phases(st, ops, base, n, S, H, skip_mass, raw)
    for i in cutlass.range_constexpr(2):
        total = _sum4(sm[2 + i])
        if st.q == 0:
            row = Int64(bid) * QT + st.warp * 16 + st.g + i * 8
            z = (sm[i] - RESCALE_THRESHOLD + cute.math.log2(total)) * math.log(2.0)
            cute.arch.store(
                gptr(Float32, lse_ptr.toint() + row * 4),
                Float32(cutlass.select_(bad != 0, Float32(math.nan), z)),
            )
    f = K.inv_row_sums(sm[2], sm[3], st.q)
    K.barrier_cta_sync(Int32(0), thread_count=NTHR)
    scale = load_invariant(Float32, vs_ptr.toint())
    K.store_rows(
        st.O,
        f,
        Float32(cutlass.select_(bad != 0, Float32(math.nan), scale)),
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
        None,
    )


@cute.jit
def attn_launch(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    qsf_ptr: cute.Pointer,
    ksf_ptr: cute.Pointer,
    score_scale_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    vs_ptr: cute.Pointer,
    vm_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    lse_ptr: cute.Pointer,
    flags_ptr: cute.Pointer,
    ids_ptr: cute.Pointer,
    S: Int32,
    H: Int32,
    B: Int32,
    n: Int32,
    skip_mass: cutlass.Constexpr,
    raw: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    nT = (S + KT - 1) // KT
    batch = Int64(S) * H * 128
    # K' as (32 bytes, keys, K_STEPS atom columns) of [S, 128 bytes, H, B]: one box per tile of K_STEPS x 128 keys x
    # 32 bytes, atom-major in shared memory (32-byte swizzle)
    lay_k = cute.make_layout(
        (32, S, K_STEPS, H, B), stride=(1, H * 128, 32, 128, batch)
    )
    tma_atom_k, tma_k = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        cute.make_tensor(k_ptr, lay_k),
        cute.make_composed_layout(
            cute.make_swizzle(1, 4, 3),
            0,
            cute.make_layout((32, KT, K_STEPS), stride=(1, 32, KA_BYTES)),
        ),
        (32, KT, K_STEPS),
    )
    # V as [S, 128 bytes, H, B] in boxes of 128 keys x 128 bytes (128-byte swizzle)
    lay = cute.make_layout((S, 128, H, B), stride=(H * 128, 1, 128, batch))
    tma_atom_v, tma_v = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        cute.make_tensor(v_ptr, lay),
        cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout((KT, 128), stride=(128, 1))
        ),
        (KT, 128),
    )
    # the K' scale image of a (batch, head) as rows of 16 bytes (an atom is 32 rows)
    srows = 32 * K_STEPS
    lay_s = cute.make_layout(
        (nT * srows, 16, H, B), stride=(16, 1, nT * SF_BYTES, Int64(H) * nT * SF_BYTES)
    )
    tma_atom_s, tma_s = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        cute.make_tensor(ksf_ptr, lay_s),
        cute.make_layout((srows, 16), stride=(16, 1)),
        (srows, 16),
    )
    # v_mean [B, H, 8 nT, 128] BF16 as rows of 256 bytes: a tile's 8 rows in two boxes of 8 rows x 128 bytes
    lay_m = cute.make_layout(
        (128, 8 * nT, 2, H, B),
        stride=(1, 256, 128, 8 * nT * 256, Int64(H) * nT * (8 * 256)),
    )
    tma_atom_m, tma_m = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        cute.make_tensor(vm_ptr, lay_m),
        cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((128, 8, 2), stride=(1, 128, 1024)),
        ),
        (128, 8, 2),
    )
    attn_kernel(
        q_ptr,
        qsf_ptr,
        score_scale_ptr,
        vs_ptr,
        o_ptr,
        lse_ptr,
        flags_ptr,
        vm_ptr,
        tma_atom_k,
        tma_k,
        tma_atom_v,
        tma_v,
        tma_atom_s,
        tma_s,
        tma_atom_m,
        tma_m,
        S,
        H,
        n,
        ids_ptr,
        skip_mass,
        raw,
    ).launch(
        grid=[B * H * nT, 1, 1],
        block=[NTHR, 1, 1],
        smem=SMEM_BYTES,
        stream=stream,
    )


_compiled: dict[tuple, Callable] = {}


def run(buffers, ids, o, lse, skip_mass, raw):
    q4 = buffers["q4"]
    B, S, H, _ = q4.shape
    dev = q4.device
    stream = current_stream(dev)
    ops = (
        (cutlass.Uint8, q4),
        (cutlass.Uint8, buffers["k4"]),
        (cutlass.Uint8, buffers["q_sf"]),
        (cutlass.Uint8, buffers["k_sf"]),
        (cutlass.Float32, buffers["score_scale"]),
        (cutlass.Uint8, buffers["v8"]),
        (cutlass.Float32, buffers["v8_scale"]),
        (cutlass.Uint8, buffers["v_mean"]),
        (cutlass.BFloat16, o),
        (cutlass.Float32, lse),
        (cutlass.Int32, buffers["v_flags"]),
    )
    ptrs = [gmem_ptr(dt, x, 16) for dt, x in ops]
    ptrs.append(gmem_ptr(Int32, ids, 4))
    sizes = (S, H, B, ids.shape[-1])
    args = (*ptrs, *(Int32(n) for n in sizes), skip_mass, raw, stream)
    fn = compiled(_compiled, (dev.index, skip_mass, raw), lambda: attn_launch, *args)
    fn(*ptrs, *sizes, stream)
