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
"""MMA phases of the sm_120 FP8-PV attention kernel: per warp and phase PV, the means term, and QK of the next tile.

* PV: O += P V of a key tile on the FP8 MMA, transposed: O^T += V^T P^T takes A = V^T by ldmatrix.trans of the
  staged V (m16n8k32 E4M3: 16 channels x 8 queries per MMA).
* Means: O += S M on the BF16 MMA, transposed: O^T += M^T S^T takes the v_mean rows as A and the 16-key block sums
  of P as B (m16n8k16 over the 16 blocks of a step pair, m16n8k8 for an unpaired last step).
* QK: S = Q' K'^T of the next tile on the block-scaled NVFP4 MMA. Its S accumulators, landed and packed by the
  softmax, are the B fragments of the transposed MMAs without a shuffle.
* A thread holds O^T as 16 x 4 accumulators: O[4 (2 ct + h) + k] for channel tile ct (16 channels) and query
  n-tile h.
* The fragments of a phase are loaded DIST steps ahead of the MMAs that consume them (mma_phase).
* A tile whose P is zero in some 32-key quarters skips the V loads and MMAs of those quarters
  (pv_sparse_quarters), a step pair with zero P its means MMAs (means_pair_guarded): both behind warp-uniform
  indexed branches (brx.idx.uni).
"""

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import warp
from cutlass.cute.typing import BFloat16, Float8E4M3FN, Float32, Int32, Int64

from flashinfer.experimental.deco_bsa_q64._shared.common.mem import (
    load_invariant,
    load_vector,
    mbar_wait,
    sptr,
)
from flashinfer.experimental.deco_bsa_q64._shared.sm120.ptx.fp8pv import (
    ldsm_b8_x2_trans,
)
from flashinfer.experimental.deco_bsa_q64._shared.sm120.ptx.shared import (
    ldsm_b16_x4,
    ldsm_b16_x4_trans,
    mma_nvf4,
)
from .layout import K_STEPS, KA_BYTES, QT, SF_BYTES

DIST = 3  # ldmatrix lookahead in MMA steps (tuning constant)


def warp_mma(op, a, b, c):
    """Return D = A B + C by the warp-level MMA op: a, b the 32-bit fragment words of A and B, c the four f32 of C."""
    atom = cute.make_mma_atom(op)
    frag_a = cute.make_rmem_tensor(
        cute.make_layout((len(a) * 32 // op.ab_dtype.width, 1, 1)), op.ab_dtype
    )
    frag_b = cute.make_rmem_tensor(
        cute.make_layout((len(b) * 32 // op.ab_dtype.width, 1, 1)), op.ab_dtype
    )
    frag_c = cute.make_rmem_tensor(cute.make_layout((4, 1, 1)), Float32)
    words_a = cute.recast_tensor(frag_a, Int32)
    words_b = cute.recast_tensor(frag_b, Int32)
    for i, word in enumerate(a):
        words_a[i] = Int32(word)
    for i, word in enumerate(b):
        words_b[i] = Int32(word)
    for i in range(4):
        frag_c[i] = Float32(c[i])
    cute.gemm(atom, frag_c, frag_a, frag_b, frag_c)
    return [frag_c[i] for i in range(4)]


def mma_fp8(a, b0, b1, c):
    """Return D = A B + C, m16n8k32 E4M3 x E4M3 with f32 accumulation."""
    return warp_mma(warp.MmaFP8Op(Float8E4M3FN, Float32, (16, 8, 32)), a, [b0, b1], c)


def mma_bf16_k8(a0, a1, b, c):
    """Return D = A B + C, m16n8k8 BF16 x BF16 with f32 accumulation."""
    return warp_mma(warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 8)), [a0, a1], [b], c)


def mean_frag(base, vmoff, channel):
    offset = vmoff[channel & 1]
    channel_half = channel >> 1
    return ldsm_b16_x4_trans(base + (offset ^ (channel_half * 64)) + channel_half * 512)


def save_mean_fragments(saved, base, vmoff):
    """Read the first K64 mean before its stage is released."""
    for channel in range(4):
        words = mean_frag(base, vmoff, channel)
        for word in range(4):
            saved[4 * channel + word] = words[word]


def paired_mean_frag(base, vmoff, channel, saved):
    # Single-tile loads repeat their four K rows. After transposition,
    # output lane bit 1 identifies which half of the paired rows it holds.
    current = mean_frag(base, vmoff, channel)
    return tuple(
        cutlass.select_(vmoff[2], current[word], saved[4 * channel + word])
        for word in range(4)
    )


def mean_b(P, vmoff, paired):
    if not paired:
        return P[16], P[17]
    return tuple(
        cutlass.select_(
            vmoff[2], cute.arch.shuffle_sync_bfly(P[16 + h], offset=2), P[18 + h]
        )
        for h in range(2)
    )


def mean_mma(O, frag, weights, channel):
    for half in range(2):
        start = 8 * (2 * channel + half)
        out = mma_output_pair(
            frag[2 * half : 2 * half + 2],
            weights,
            [O[start + k] for k in range(8)],
            False,
        )
        for k in range(8):
            O[start + k] = out[k]


def mma_phase(
    P,
    O,
    vst,
    kst,
    sfst,
    qa,
    sfq,
    koff_e,
    koff_o,
    sfoff,
    voff,
    dist,
    kwait=None,
    turn=None,
    swait=None,
    vmoff=None,
    means=None,
    half=0,
):
    """Run one MMA phase of a warp, [PV, means, QK], each part with its operand; return S as 16 x 4 accumulators.

    * vst (the V of the stage): O += P V of the current tile. means (the current v_mean address and saved fragment): O += S M, the
      means term of a step pair. kst (the K' of the stage, its scale atoms at sfst): S = Q' K'^T of the next tile.
    * The fragments are loaded dist steps ahead of the MMAs that consume them. swait, kwait = (full barrier, parity):
      the barrier of the stage to wait for before the first load, or before the K' scale words.
    * turn = (take, pass, early): the first fragments are loaded before take() waits for the turn of this warp to
      issue MMAs, and pass() hands the turn over early steps before the end.
    """
    steps = []
    if vst is not None:
        for i in range(2):
            for cg in range(8):
                steps.append(("pv", i, cg))
    if means is not None:
        weights = mean_b(P, vmoff, True)
        for channel in range(4):
            steps.append(("m8", channel, 0))
    if kst is not None:
        for a in range(K_STEPS):
            for p in range(4):
                steps.append(("qk", a, p))
    acc = [[Float32(0.0)] * 4 for _ in range(8)]
    n_pv = sum(1 for step in steps if step[0] != "qk")
    w = None
    vrow = vst + voff if vst is not None else None

    def load(step):
        if step[0] == "pv":
            # vrow: the lane's V row address (stage base + row offset + its swizzle chunk); channel group cg flips
            # the chunk bits by XOR, the quarter is an immediate
            return ldsm_b8_x2_trans(vrow, step[2] * 16, step[1] * 32 * 128)
        if step[0] == "m8":
            return paired_mean_frag(means[0], vmoff, step[1], means[1])
        koff = koff_o if step[2] % 2 == 1 else koff_e
        return ldsm_b16_x4(
            kst + koff + ((step[2] // 2) % 2) * 32 * 32 + step[1] * KA_BYTES
        )

    def k_ready():
        # the next tile's K' and scales have landed (its full barrier); then its scale words
        if kwait is not None:
            mbar_wait(kwait[0], kwait[1])
        row = sfoff // 16
        return [
            load_vector(sptr(Int32, sfst + a * 256 + row * 8, 8), 2)
            for a in range(K_STEPS)
        ]

    frags = [None] * len(steps)
    if swait is not None:
        # the stage's full barrier (its V, v_mean and K'), before the first fragment loads and the turn
        mbar_wait(swait[0], swait[1])
    if n_pv == 0 and kst is not None:
        w = k_ready()
    for n in range(dist):
        frags[n] = load(steps[n])
    if turn is not None:
        turn[0]()
    for n, step in enumerate(steps):
        if turn is not None and n == len(steps) - turn[2]:
            turn[1]()
        if n + dist == n_pv and kst is not None:
            w = k_ready()
        if n + dist < len(steps):
            frags[n + dist] = load(steps[n + dist])
        b = frags[n]
        frags[n] = None
        if step[0] == "pv":
            # A = V^T of channels 16 ct .. + 15 (the ldmatrix.trans quad in order), B = P^T of queries 8 h .. + 7
            i, ct = step[1], step[2]
            out = mma_output_pair(
                b,
                [P[4 * i + j] for j in range(4)],
                [O[8 * ct + j] for j in range(8)],
                True,
            )
            for j in range(8):
                O[8 * ct + j] = out[j]
        elif step[0] == "m8":
            mean_mma(O, b, weights, step[1])
        else:
            a, p = step[1], step[2]
            for h in range(2):
                nt = 2 * p + h
                acc[nt] = mma_nvf4(
                    acc[nt],
                    qa[a],
                    [b[2 * h], b[2 * h + 1]],
                    sfq[a],
                    w[a][nt // 4],
                    nt % 4,
                )
    return acc


from .narrow_ptx import mma_output_pair, mma_pv_two_quarters


@cute.jit
def pv_sparse_quarters(P, O, vst, voff, mask):
    """Run the PV of the 32-key quarters whose bit is set in mask (the tiles with zero and nonzero quarters)."""
    vrow = vst + voff
    vaddrs = [vrow ^ (ct * 16) for ct in range(8)]
    out = mma_pv_two_quarters(
        [O[j] for j in range(64)], [P[j] for j in range(8)], vaddrs, mask
    )
    for j in cutlass.range_constexpr(64):
        O[j] = out[j]


def mean_tiles(P, O, base, vmoff, saved=None):
    weights = mean_b(P, vmoff, saved is not None)

    def fetch(channel):
        if saved is None:
            return mean_frag(base, vmoff, channel)
        return paired_mean_frag(base, vmoff, channel, saved)

    fragments = [fetch(channel) for channel in range(2)]
    for channel in range(4):
        if channel + 2 < 4:
            fragments.append(fetch(channel + 2))
        mean_mma(O, fragments[channel], weights, channel)


@cute.jit
def means_pair_guarded(cond, P, O, base, vmoff, saved):
    if cond != 0:
        mean_tiles(P, O, base, vmoff, saved)


@cute.jit
def means_last(pair, pvl, nzp, P, O, base, vmoff, saved):
    if pair != 0:
        if (pvl | nzp) != 0:
            mean_tiles(P, O, base, vmoff, saved)
    else:
        if pvl != 0:
            mean_tiles(P, O, base, vmoff)


def store32(A, acc):
    """Store the 32 QK accumulator words into the rmem tensor A."""
    for i in range(32):
        A[i] = acc[i // 4][i % 4]


@cute.jit
def load_q(
    qb,
    qsf_ptr,
    qt,
    wp,
    lane,
    g,
    q,
    bb,
    hh,
    S,
    H,
    nT,
):
    """Return the Q' fragments and scale words of rows g, g + 8 of warp wp in tile qt, clamped to the last query."""
    r0 = wp * 16 + g
    qi0 = qt * QT + r0
    qi1 = qi0 + 8
    if qi0 > S - 1:
        qi0 = S - 1
    if qi1 > S - 1:
        qi1 = S - 1
    qrow0 = qb + Int64((bb * S + qi0) * H + hh) * 128 + q * 4
    qrow1 = qb + Int64((bb * S + qi1) * H + hh) * 128 + q * 4
    qa = []
    for a in cutlass.range_constexpr(K_STEPS):
        qa.append(
            [
                load_invariant(Int32, qrow0 + a * 32),
                load_invariant(Int32, qrow1 + a * 32),
                load_invariant(Int32, qrow0 + a * 32 + 16),
                load_invariant(Int32, qrow1 + a * 32 + 16),
            ]
        )
    rs = r0 + (lane & 1) * 8 + (qt % 2) * 64
    qsf_addr = (
        qsf_ptr.toint()
        + Int64((bb * H + hh) * nT + qt // 2) * SF_BYTES
        + (rs % 32) * 16
        + (rs // 32) * 4
    )
    return qa, [load_invariant(Int32, qsf_addr + a * 512) for a in range(K_STEPS)]
