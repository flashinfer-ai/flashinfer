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
# l is the elimination multiplier of the inverse iteration.
# ruff: noqa: E741
"""Basis launch of the sm_120 preparation: the compensation basis of Q' and K', and the scan of V.

* One CTA per (batch, head) eigenproblem: Gram of the sampled q, k tokens, Householder tridiagonalization, multisection
  bisection of the top 32 eigenvalues, inverse iteration, MGS, back transform, U^T = (Hd^T V / sqrt(128))^T in BF16.
* The other CTAs scan V for the range of what the kernel's PV format casts (the maxima that set its tensor scale).
  When the launch has room for it (FUSED), they scan the tiles a counter hands out and then run the kernel's V pass
  on the tiles another counter hands out, joined by the eigensolver CTAs as basis_cta describes; the V pass is a
  launch of its own otherwise.
* The scan and the pass are those of the kernel package (<kernel package>/v_pass.py), whose basis kernel is basis_cta
  with them; the helpers both V passes share are here (bf16_f32, group16, stage_rows).
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int16, Int32, Int64, Uint32
from cutlass.utils import SmemAllocator

from flashinfer.cute_dsl.attention.deco_attention.common.dsl import (
    MMALayout,
    ldmatrix,
    nanosleep,
)
from flashinfer.cute_dsl.attention.deco_attention.common.expmath import (
    f2u,
    hash01,
    u2f,
    warp_max,
    warp_sum,
)
from flashinfer.cute_dsl.attention.deco_attention.common.mem import (
    cp_async16,
    gptr,
    load_invariant,
    load_vector,
    sptr,
    store_vector,
)
from flashinfer.cute_dsl.attention.deco_attention.common.state import State
from flashinfer.cute_dsl.attention.deco_attention.sm120.ptx.shared import (
    ld_global_nc_b32_hint_pred,
    mma_bf16,
)
from flashinfer.cute_dsl.attention.deco_attention.sm120.valid_len import valid_len

EIG_THREADS = 512
NIT_BIS = 6
NIT_INV = 2

# shared memory map (bytes)
SM_UHH = 0  # packed Householder vectors (8440 floats)
SM_WORK = 33792  # 32 KB: Gram staging / G half staging / Z [128][32] + PIV [128][32]
SM_UBUF = 66560  # u of the Householder step in flight (128 floats)
SM_PBUF = 67072  # p = A u of that step (128 floats)
SM_DD = 67584  # diagonal of the tridiagonal matrix (128 floats)
SM_EE = 68096  # its off-diagonal (127 floats)
SM_E2 = 68608  # the squares of the off-diagonal, floored (128 floats)
SM_LAM = 69120  # the 32 eigenvalues
SM_ZC = 69248  # the MGS column in flight: two buffers of 128 floats, used in turn
SM_RED = 70272  # per-warp parts of the sums and bounds taken over the CTA
SM_SCL = 70976  # 32 inverse-iteration scales
SM_IDX2 = 71168  # up to 512 sampled token indices (Gram)
# V pass (after the eigensolver / scan): input tiles at 0 (2 x 32 KB), output stages here
SM_VSTG = 73728
SM_TOTAL = 92160
# The eigensolver also uses the start of the buffer twice: for the two cp.async buffers of the Gram rounds, 26112 B
# each (2 x 48 rows at a 272-byte stride) at 0 and 26112, and at the end for the Hadamard matrix (32 KB at SM_UHH).


def ldsm_x4_t(addr):
    """Four 8x8 16-bit matrices by one transposed ldmatrix (matrix m from the row addresses of lanes 8m .. 8m + 7)."""
    words = ldmatrix(sptr(Int16, addr, 16).llvm_ptr, 4, MMALayout.COL)
    return [words[i] for i in range(4)]


def pow2_inv_of_max(a, b):
    """2^-e with 2^e <= max(|a|, |b|) < 2^(e+1) (a power-of-two rescale factor)."""
    m = cute.arch.fmax(cute.math.abs(a), cute.math.abs(b))
    return (Int32(0x7F000000) - (m.bitcast(Int32) & 0x7F800000)).bitcast(Float32)


@cute.jit
def _uhh_off(k: Int32) -> Int32:
    a = k >> 2
    b = k & 3
    return 512 * a - 8 * a * (a - 1) + b * (128 - 4 * a)


@cute.jit
def load_gram_rows(st, A, gram_p, bh):
    """Use the frozen diagonal reduction order to normalize separately tiled Gram matrices."""
    base = gram_p + Int64(bh) * (2 * 128 * 128 * 4)
    r = 16 * (st.warp & 7) + (st.lane >> 2)
    owner = ((st.warp >> 3) == ((st.warp & 7) >> 2)) & (
        (st.lane & 3) == ((st.lane >> 3) & 3)
    )
    trq, trk = Float32(0.0), Float32(0.0)
    if owner:
        q0 = load_invariant(Float32, base + r * 129 * 4)
        q1 = load_invariant(Float32, base + (r + 8) * 129 * 4)
        k0 = load_invariant(Float32, base + 128 * 128 * 4 + r * 129 * 4)
        k1 = load_invariant(Float32, base + 128 * 128 * 4 + (r + 8) * 129 * 4)
        trq = (Float32(0.0) + q0) + q1
        trk = (Float32(0.0) + k0) + k1
    trq = warp_sum(trq)
    trk = warp_sum(trk)
    red = st.sRed
    if st.lane == 0:
        red[st.warp] = trq
        red[16 + st.warp] = trk
    cute.arch.sync_threads()
    tq, tk = Float32(0.0), Float32(0.0)
    for wi in cutlass.range_constexpr(16):
        tq = tq + red[wi]
        tk = tk + red[16 + wi]
    iq = Float32(cutlass.select_(tq > Float32(0.0), cute.math.rcp(tq), Float32(0.0)))
    ik = Float32(cutlass.select_(tk > Float32(0.0), cute.math.rcp(tk), Float32(0.0)))
    for m in cutlass.range_constexpr(8):
        pos = base + (st.rr * 128 + 16 * m + 4 * st.qq) * 4
        q4 = load_invariant(Float32, pos, 4)
        k4 = load_invariant(Float32, pos + 128 * 128 * 4, 4)
        for e in cutlass.range_constexpr(4):
            A[4 * m + e] = q4[e] * iq + k4[e] * ik


# ------------------------------------------------------------------------------------------------ eigensolver steps
# The steps of _eig, in the order it runs them, on its thread state st and its register tensors acc, A, uu, za, zbv.
# No step contains a CTA barrier: _eig places them between the steps, and a step reads from shared memory what the
# steps before the last barrier wrote.
@cute.jit
def sampled_token(st, sidx):
    """The token of sample sidx of this batch element, from rows_p. With lengths (st.lens_p is their address) the
    batch element has st.nv valid tokens: st.rows_mode 0 is the default draw over the padded sequence,
    whose row r stands for token floor(r nv / S); modes 1 and 2 are the caller's rows, shared by the batch [NQK] or
    per batch element [B, NQK], taken as given below nv and as the last valid token from nv on."""
    if cutlass.const_expr(st.lens_p is None):
        r = Int32(load_invariant(Uint32, st.rows_p + Int64(sidx) * 4))
        return Uint32(cutlass.max(cutlass.min(r, st.S - 1), Int32(0)))
    mode = st.rows_mode
    own = Int64(cutlass.select_(mode == 2, st.b * st.NQK, Int32(0)))
    r = Int32(load_invariant(Uint32, st.rows_p + (own + Int64(sidx)) * 4))
    mapped = Int32((Int64(r) * Int64(st.nv)) // Int64(st.S))
    tok = Int32(cutlass.select_(mode == 0, mapped, cutlass.min(r, st.nv - 1)))
    return Uint32(cutlass.max(tok, Int32(0)))


@cute.jit
def preload_tokens(st):
    """Thread tid < NQK copies sampled token index tid from rows_p to SM_IDX2: the first 512 indices, which the Gram
    copies read from there (those beyond are read from rows_p per copy)."""
    sIdx = st.sIdx
    if st.tid < st.NQK:
        sIdx[st.tid] = sampled_token(st, st.tid)


@cute.jit
def round_chunk(st, it: cutlass.Constexpr):
    """A Gram round is 48 sampled rows of q, then 48 of k, as 1536 16-byte chunks of which the thread copies three:
    (mat, row, chk) of its copy `it`, chunk chk of row `row` (0..47) of q (mat 0) or k (mat 1)."""
    cidx = it * EIG_THREADS + st.tid
    mat = cidx // 768
    rem = cidx - mat * 768
    return mat, rem >> 4, rem & 15


@cute.jit
def preloaded_token(st, sidx):
    """The token index of sample sidx from SM_IDX2 (the index clamped to the last sample and to the 512 preloaded)."""
    return Int32(st.sIdx[cutlass.min(cutlass.min(sidx, st.NQK - 1), 511)])


@cute.jit
def chunk_src(st, mat, tok, chk):
    """Global address of 16-byte chunk chk of the row of token tok of q (mat 0) or k (mat 1) of this (batch, head)."""
    return (
        Int64(cutlass.select_(mat != 0, st.k_p, st.q_p))
        + (st.rowoff + Int64(tok)) * Int64(cutlass.select_(mat != 0, st.KP, st.QP))
        + Int64(st.h * cutlass.select_(mat != 0, st.KH, st.QH) + chk * 16)
    )


@cute.jit
def stage_first_rounds(st):
    """cp.async of the thread's chunks of rounds 0 and 1 into the buffers at 0 and 26112 (row r of a round at
    r * 272), one group per round; a sample past NQK copies zeros. Token indices: preload_tokens, barrier."""
    for pre in cutlass.range_constexpr(2):
        for it in cutlass.range_constexpr(3):
            mat, sm, chk = round_chunk(st, it)
            sidx = pre * 48 + sm
            ok = Int32(sidx < st.NQK)
            if cutlass.const_expr(st.lens_p is not None):
                # a batch element without a valid token copies zeros
                ok = ok & Int32(st.nv > 0)
            tok = preloaded_token(st, sidx)
            src = chunk_src(st, mat, tok, chk)
            cp_async16(
                st.sb + pre * 26112 + (mat * 48 + sm) * 272 + chk * 16,
                src,
                Int32(Uint32(cutlass.select_(ok != 0, Uint32(16), Uint32(0)))),
            )
        cute.arch.cp_async_commit_group()


@cute.jit
def gram_round(st, acc, buf):
    """Adds the 48 rows of q and of k staged at buf (their cp.async group waited for, barrier) to the warp's blocks
    of Xq^T Xq and Xk^T Xk, rows 16 mi .. 16 mi + 15, columns 8 nb .. 8 nb + 63: per 16 staged rows a 16 x 16 A
    fragment and eight 16 x 8 B fragments by transposed ldmatrix, BF16 mma.sync into f32. The thread's entries:
    acc[32 side + 4 n + 2 hh + e] = row 16 mi + g + 8 hh, column 8 (nb + n) + 2 t + e (side 0: q, 1: k)."""
    for ks in cutlass.range_constexpr(3):
        for side in cutlass.range_constexpr(2):
            xb = buf + side * 48 * 272
            a = ldsm_x4_t(
                xb
                + (16 * ks + (st.jm >> 1) * 8 + st.r8) * 272
                + (16 * st.mi + (st.jm & 1) * 8) * 2
            )
            for np2 in cutlass.range_constexpr(4):
                bq = ldsm_x4_t(
                    xb
                    + (16 * ks + (st.jm & 1) * 8 + st.r8) * 272
                    + (8 * (st.nb + 2 * np2 + (st.jm >> 1))) * 2
                )
                for hn in cutlass.range_constexpr(2):
                    base = side * 32 + (2 * np2 + hn) * 4
                    r = mma_bf16(
                        [acc[base], acc[base + 1], acc[base + 2], acc[base + 3]],
                        a,
                        [bq[2 * hn], bq[2 * hn + 1]],
                    )
                    for e in cutlass.range_constexpr(4):
                        acc[base + e] = r[e]


@cute.jit
def refill(st, buf, rd):
    """cp.async of the thread's chunks of round rd + 2 into the buffer at buf, which round rd has left (every warp
    is done with it: barrier), as one group; past the last round the group is empty, which keeps the group
    accounting of the round loop uniform. A token index beyond the 512 preloaded is read from rows_p."""
    for it in cutlass.range_constexpr(3):
        mat, sm, chk = round_chunk(st, it)
        sidx = (rd + 2) * 48 + sm
        ok = Int32(sidx < st.NQK)
        if cutlass.const_expr(st.lens_p is not None):
            ok = ok & Int32(st.nv > 0)
        tok = preloaded_token(st, sidx)
        if sidx >= 512:
            if sidx < st.NQK:
                tok = Int32(sampled_token(st, sidx))
        src = chunk_src(st, mat, tok, chk)
        cp_async16(
            buf + (mat * 48 + sm) * 272 + chk * 16,
            src,
            Int32(Uint32(cutlass.select_(ok != 0, Uint32(16), Uint32(0)))),
        )
    cute.arch.cp_async_commit_group()


@cute.jit
def publish_traces(st, acc):
    """The warp's part of the traces of Xq^T Xq and Xk^T Xk (the diagonal entries among its accumulators): lane 0
    writes them to SM_RED [warp] and [16 + warp]."""
    sRed = st.sRed
    trq = Float32(0.0)
    trk = Float32(0.0)
    for n in cutlass.range_constexpr(8):
        for hh2 in cutlass.range_constexpr(2):
            for e in cutlass.range_constexpr(2):
                on = Int32(
                    16 * st.mi + st.g + 8 * hh2 == 8 * (st.nb + n) + 2 * st.t + e
                )
                trq = trq + Float32(
                    cutlass.select_(on != 0, acc[n * 4 + 2 * hh2 + e], Float32(0.0))
                )
                trk = trk + Float32(
                    cutlass.select_(
                        on != 0, acc[32 + n * 4 + 2 * hh2 + e], Float32(0.0)
                    )
                )
    trq = warp_sum(trq)
    trk = warp_sum(trk)
    if st.lane == 0:
        sRed[st.warp] = trq
        sRed[16 + st.warp] = trk


@cute.jit
def normalize_gram(st, acc):
    """acc[0:32] = the thread's entries of G = Xq^T Xq / tr(Xq^T Xq) + Xk^T Xk / tr(Xk^T Xk) (a matrix of zero trace
    is left out), with the traces summed from the 16 warp parts (publish_traces, barrier)."""
    tq = Float32(0.0)
    tk2 = Float32(0.0)
    for wi in cutlass.range_constexpr(16):
        tq = tq + st.sRed[wi]
        tk2 = tk2 + st.sRed[16 + wi]
    iq = Float32(cutlass.select_(tq > Float32(0.0), cute.math.rcp(tq), Float32(0.0)))
    ik = Float32(cutlass.select_(tk2 > Float32(0.0), cute.math.rcp(tk2), Float32(0.0)))
    for e in cutlass.range_constexpr(32):
        acc[e] = acc[e] * iq + acc[32 + e] * ik


@cute.jit
def stage_gram_half(st, acc, half: cutlass.Constexpr):
    """The warps that hold rows 64 half .. 64 half + 63 of G write their entries to SM_WORK as f32 [64][128]."""
    sG = st.sG
    if (st.mi >> 2) == half:
        for n in cutlass.range_constexpr(8):
            col = 8 * (st.nb + n) + 2 * st.t
            row0 = 16 * st.mi + st.g - 64 * half
            sG[row0, col] = acc[n * 4 + 0]
            sG[row0, col + 1] = acc[n * 4 + 1]
            sG[row0 + 8, col] = acc[n * 4 + 2]
            sG[row0 + 8, col + 1] = acc[n * 4 + 3]


@cute.jit
def load_rows(st, A, half: cutlass.Constexpr):
    """The threads of rows 64 half .. 64 half + 63 take their part of row rr from the staged half of G
    (stage_gram_half, barrier): A[4 m + e] = G[rr][16 m + 4 qq + e]."""
    if (st.rr >> 6) == half:
        for m in cutlass.range_constexpr(8):
            v4 = load_vector(
                sptr(
                    Float32,
                    st.work + ((st.rr - 64 * half) * 128 + 16 * m + 4 * st.qq) * 4,
                    16,
                ),
                4,
            )
            for e in cutlass.range_constexpr(4):
                A[4 * m + e] = v4[e]


def _column_in_quad(A, local_col, chunk):
    low = Float32(cutlass.select_((local_col & 1) != 0, A[4 * chunk + 1], A[4 * chunk]))
    high = Float32(
        cutlass.select_((local_col & 1) != 0, A[4 * chunk + 3], A[4 * chunk + 2])
    )
    return Float32(cutlass.select_((local_col & 2) != 0, high, low))


@cute.jit
def _reflector_endpoints(st, A, k, ko: cutlass.Constexpr):
    # k is in chunk ko; k+1 can cross to the next chunk at its last row.
    diag = _column_in_quad(A, k, ko)
    next_col = k + 1
    if cutlass.const_expr(ko < 7):
        next_here = _column_in_quad(A, next_col, ko)
        next_there = _column_in_quad(A, next_col, ko + 1)
        x0 = Float32(cutlass.select_((next_col & 15) == 0, next_there, next_here))
    else:
        x0 = _column_in_quad(A, next_col, ko)
    row_lanes = st.lane & 28
    dc = cute.arch.shuffle_sync(diag, offset=row_lanes | ((k >> 2) & 3))
    x0c = cute.arch.shuffle_sync(x0, offset=row_lanes | ((next_col >> 2) & 3))
    # The previous sums added +0 even when the source element was -0.
    return x0c + Float32(0.0), dc + Float32(0.0)


@cute.jit
def row_sums(st, A, k, ko: cutlass.Constexpr):
    """Compute the same norm, and gather the diagonal and next element from their owning lane."""
    sg = Float32(0.0)
    for m in cutlass.range_constexpr(ko, 8):
        for e in cutlass.range_constexpr(4):
            j = 16 * m + 4 * st.qq + e
            xv = A[4 * m + e]
            if m == ko:
                msk = Float32(cutlass.select_(j > k, xv, Float32(0.0)))
                sg = sg + msk * msk
            else:
                sg = sg + xv * xv
    sg = sg + cute.arch.shuffle_sync_bfly(sg, offset=1)
    sg = sg + cute.arch.shuffle_sync_bfly(sg, offset=2)

    x0c, dc = _reflector_endpoints(st, A, k, ko)
    return sg, x0c, dc


@cute.jit
def write_reflector(st, A, k, ko: cutlass.Constexpr, alpha, uscale):
    """The four threads of row k: u = (x - alpha e_1) uscale from their entries of the row, to SM_UBUF (columns from
    16 ko, zeros up to column k) and, from column k & ~3, to the packed place of step k in SM_UHH."""
    start = (k >> 2) << 2
    offk = _uhh_off(k)
    for m in cutlass.range_constexpr(ko, 8):
        ov = [Float32(0.0)] * 4
        for e in cutlass.range_constexpr(4):
            j = 16 * m + 4 * st.qq + e
            xv = A[4 * m + e]
            if m <= ko + 1:
                xv = xv - Float32(cutlass.select_(j == k + 1, alpha, Float32(0.0)))
            if m == ko:
                ov[e] = Float32(cutlass.select_(j > k, xv * uscale, Float32(0.0)))
            else:
                ov[e] = xv * uscale
        jb = 16 * m + 4 * st.qq
        store_vector(sptr(Float32, st.ubuf + jb * 4, 16), (ov[0], ov[1], ov[2], ov[3]))
        if m == ko:
            if jb >= start:
                store_vector(
                    sptr(Float32, st.uhh + (offk + jb - start) * 4, 16),
                    (ov[0], ov[1], ov[2], ov[3]),
                )
        else:
            store_vector(
                sptr(Float32, st.uhh + (offk + jb - start) * 4, 16),
                (ov[0], ov[1], ov[2], ov[3]),
            )


@cute.jit
def _publish_norm(st, A, k, ko: cutlass.Constexpr, sg, x0c, dc):
    sD, sE = st.sD, st.sE
    nrm = cute.math.sqrt(sg, approx=True, ftz=True)
    alpha = Float32(cutlass.select_(x0c >= Float32(0.0), -nrm, nrm))
    doit = Int32(sg - x0c * x0c > sg * Float32(1e-30))
    uscale = Float32(
        cutlass.select_(
            doit != 0,
            cute.math.rsqrt(sg - x0c * alpha, approx=True, ftz=True),
            Float32(0.0),
        )
    )
    alpha = Float32(cutlass.select_(doit != 0, alpha, x0c))
    if st.rr == k:
        write_reflector(st, A, k, ko, alpha, uscale)
        if st.qq == 0:
            sD[k] = dc
            sE[k] = alpha


@cute.jit
def publish_reflector(st, A, k, ko: cutlass.Constexpr):
    if st.warp == (k >> 3):
        sg, x0c, dc = row_sums(st, A, k, ko)
        _publish_norm(st, A, k, ko, sg, x0c, dc)


@cute.jit
def reflector_products(st, A, uu, k, ko: cutlass.Constexpr):
    """Rows 16 ko and up (warps 2 ko and up): u from SM_UBUF (publish_reflector, barrier) into uu; p = (A u)[rr] for
    rr > k, 0 otherwise, summed over the four threads of the row, thread qq 0 writes it to SM_PBUF; lane 0 writes
    the warp's part of u . p to SM_RED [warp]. Returns (p, u[rr]); zeros in the idle warps."""
    sRed, sP = st.sRed, st.sP
    p = Float32(0.0)
    ur = Float32(0.0)
    if st.warp >= 2 * ko:
        s0a = Float32(0.0)
        s1a = Float32(0.0)
        for m in cutlass.range_constexpr(ko, 8):
            u4 = load_vector(sptr(Float32, st.ubuf + (16 * m + 4 * st.qq) * 4, 16), 4)
            for e in cutlass.range_constexpr(4):
                uu[4 * m + e] = u4[e]
            s0a = s0a + A[4 * m] * u4[0] + A[4 * m + 2] * u4[2]
            s1a = s1a + A[4 * m + 1] * u4[1] + A[4 * m + 3] * u4[3]
        sp = s0a + s1a
        sp = sp + cute.arch.shuffle_sync_bfly(sp, offset=1)
        sp = sp + cute.arch.shuffle_sync_bfly(sp, offset=2)
        p = Float32(cutlass.select_(st.rr > k, sp, Float32(0.0)))
        ur = st.sU[st.rr]
        part = Float32(cutlass.select_(st.qq == 0, ur * p, Float32(0.0)))
        part = part + cute.arch.shuffle_sync_bfly(part, offset=4)
        part = part + cute.arch.shuffle_sync_bfly(part, offset=8)
        part = part + cute.arch.shuffle_sync_bfly(part, offset=16)
        if st.lane == 0:
            sRed[st.warp] = part
        if st.qq == 0:
            sP[st.rr] = p
    return p, ur


@cute.jit
def rank2_update(
    st, A, uu, p, ur, ko: cutlass.Constexpr, k, publish_next: cutlass.Constexpr
):
    kk = Float32(0.0)
    for wi in cutlass.range_constexpr(2 * ko, 16):
        kk = kk + st.sRed[wi]
    kk = kk * Float32(0.5)
    wr = p - kk * ur
    sg = Float32(0.0)
    for m in cutlass.range_constexpr(ko, 8):
        p4 = load_vector(sptr(Float32, st.pbuf + (16 * m + 4 * st.qq) * 4, 16), 4)
        for e in cutlass.range_constexpr(4):
            u = uu[4 * m + e]
            wj = p4[e] - kk * u
            v = A[4 * m + e] - ur * wj - wr * u
            A[4 * m + e] = v
            if cutlass.const_expr(publish_next):
                if m == ko:
                    j = 16 * m + 4 * st.qq + e
                    v = Float32(cutlass.select_(j > k, v, Float32(0.0)))
                sg = sg + v * v
    if cutlass.const_expr(publish_next):
        sg = sg + cute.arch.shuffle_sync_bfly(sg, offset=1)
        sg = sg + cute.arch.shuffle_sync_bfly(sg, offset=2)
        x0c, dc = _reflector_endpoints(st, A, k, ko)
        _publish_norm(st, A, k, ko, sg, x0c, dc)


@cute.jit
def store_last_block(st, A):
    """The 2 x 2 block the 126 steps leave: the threads of rows 126 and 127 that hold them write d_126 and d_127 to
    SM_DD and e_126 to SM_EE."""
    sD, sE = st.sD, st.sE
    if st.rr >= 126:
        for m in cutlass.range_constexpr(8):
            for e in cutlass.range_constexpr(4):
                j = 16 * m + 4 * st.qq + e
                if j >= 126:
                    if j == st.rr:
                        sD[st.rr] = A[4 * m + e]
                if j == 127:
                    if st.rr == 126:
                        sE[126] = A[4 * m + e]


@cute.jit
def publish_bounds(st):
    """Thread i < 128, on the tridiagonal matrix d (SM_DD), e (SM_EE) that the barrier after store_last_block
    completes: e2_i = max(e_{i-1}^2, 1e-30) to SM_E2 (e2_0 = 0), and the Gershgorin interval of row i, reduced over
    the warp: lane 0 writes the lower bound to SM_RED [warp] and the upper bound to [4 + warp]."""
    sE2, sRed = st.sE2, st.sRed
    if st.tid < 128:
        di = st.sD[st.tid]
        ea = Float32(0.0)
        if st.tid < 127:
            ea = cute.math.abs(st.sE[st.tid])
        eb = Float32(0.0)
        if st.tid > 0:
            eb = cute.math.abs(st.sE[st.tid - 1])
            sE2[st.tid] = cute.arch.fmax(eb * eb, Float32(1e-30))
        else:
            sE2[0] = Float32(0.0)
        glo = di - ea - eb
        ghi = di + ea + eb
        glo = -warp_max(-glo)
        ghi = warp_max(ghi)
        if st.lane == 0:
            sRed[st.warp] = glo
            sRed[4 + st.warp] = ghi


@cute.jit
def spectrum_bounds(st):
    """(lo, hi): the Gershgorin bounds of the spectrum, from those of warps 0..3 (publish_bounds, barrier)."""
    sRed = st.sRed
    lo0 = cute.arch.fmin(
        cute.arch.fmin(sRed[0], sRed[1]), cute.arch.fmin(sRed[2], sRed[3])
    )
    hi0 = cute.arch.fmax(
        cute.arch.fmax(sRed[4], sRed[5]), cute.arch.fmax(sRed[6], sRed[7])
    )
    return lo0, hi0


@cute.jit
def sturm_count(st, x):
    """The number of eigenvalues of the tridiagonal matrix below x: the sign changes of the Sturm sequence
    p_i = (d_i - x) p_{i-1} - e2_i p_{i-2} over SM_DD and SM_E2 (publish_bounds, barrier), without a division; a
    power-of-two rescale of (p_i, p_{i-1}) every four terms keeps them in range."""
    pc = Float32(1.0)
    pp = Float32(0.0)
    cnt = Uint32(0)
    for i4 in cutlass.range(32, unroll=2):
        d4 = load_vector(sptr(Float32, st.dd + i4 * 16, 16), 4)
        e4 = load_vector(sptr(Float32, st.e2b + i4 * 16, 16), 4)
        for jj in cutlass.range_constexpr(4):
            pn = (d4[jj] - x) * pc - e4[jj] * pp
            cnt = cnt + ((f2u(pn) ^ f2u(pc)) >> Uint32(31))
            pp = pc
            pc = pn
        scl = pow2_inv_of_max(pc, pp)
        pc = pc * scl
        pp = pp * scl
    return cnt


@cute.jit
def _sturm_bracket(st, lo, hi, wdt, cnt):
    mtarget = 127 - st.jv
    bal = Uint32(cute.arch.vote_ballot_sync(Int32(cnt) >= mtarget + 1))
    bits = (bal >> Uint32((st.lane >> 4) * 16)) & Uint32(0xFFFF)
    first = Int32(cute.arch.popc((~bits) & (bits - Uint32(1))))
    nlo = Float32(cutlass.select_(first > 0, lo + wdt * Float32(first), lo))
    nhi = lo + wdt * Float32(first + 1)
    isnone = bits == Uint32(0)
    return (
        Float32(cutlass.select_(isnone, lo + wdt * Float32(16.0), nlo)),
        Float32(cutlass.select_(isnone, hi, nhi)),
        Int32(cutlass.select_(isnone, 16, first)),
    )


@cute.jit
def multisect(st, lo0, hi0, span):
    """Share the counts for the first two subdivision levels across all eigenvalues."""
    lo = lo0 - span * Float32(1e-6) - Float32(1e-30)
    hi = hi0 + span * Float32(1e-6) + Float32(1e-30)
    wdt = (hi - lo) * Float32(1.0 / 17.0)
    points = cute.make_tensor(
        sptr(Uint32, st.sb + SM_IDX2), cute.make_layout(16 + 17 * 16)
    )
    if st.tid < 18 * 16:
        # Slots 0..15 are the initial bracket. Each following group contains
        # the sixteen probes of one of its seventeen possible sub-brackets.
        sec = (st.tid >> 4) - 1
        x = lo + wdt * Float32(st.sv + 1)
        if sec >= 0:
            sl = Float32(cutlass.select_(sec > 0, lo + wdt * Float32(sec), lo))
            sh = Float32(cutlass.select_(sec < 16, lo + wdt * Float32(sec + 1), hi))
            child_width = (sh - sl) * Float32(1.0 / 17.0)
            x = sl + child_width * Float32(st.sv + 1)
        points[st.tid] = sturm_count(st, x)
    cute.arch.sync_threads()
    lo, hi, sec = _sturm_bracket(st, lo, hi, wdt, points[st.sv])
    wdt = (hi - lo) * Float32(1.0 / 17.0)
    lo, hi, _ = _sturm_bracket(st, lo, hi, wdt, points[16 + sec * 16 + st.sv])
    for _ in cutlass.range_constexpr(NIT_BIS - 2):
        wdt = (hi - lo) * Float32(1.0 / 17.0)
        x = lo + wdt * Float32(st.sv + 1)
        cnt = sturm_count(st, x)
        lo, hi, _ = _sturm_bracket(st, lo, hi, wdt, cnt)
    return lo, hi


@cute.jit
def publish_eigenvalue(st, lo, hi):
    """Thread sv 0 of eigenvalue jv writes the middle of its bracket to SM_LAM [jv]."""
    sLam = st.sLam
    if st.sv == 0:
        sLam[st.jv] = (lo + hi) * Float32(0.5)


@cute.jit
def floored_pivot(piv, pfl):
    """piv, or pfl with the sign of piv when |piv| < pfl."""
    return Float32(
        cutlass.select_(
            cute.math.abs(piv) < pfl,
            Float32(cutlass.select_(piv < Float32(0.0), -pfl, pfl)),
            piv,
        )
    )


@cute.jit
def _inverse_forward_tile(
    st,
    tile,
    c,
    lam,
    pfl,
    scale,
    rp,
    em,
    y,
    factor: cutlass.Constexpr,
    first: cutlass.Constexpr,
):
    """Four adjacent rows of one eigenvector, maintaining the serial recurrence."""
    offset = (tile * 128 + c * 4) * 4
    zb = st.work + offset
    pb = zb + 16384
    e4 = load_vector(sptr(Float32, st.sb + SM_EE + tile * 16, 16), 4)
    b4 = []
    d4 = []
    r4 = []
    if cutlass.const_expr(factor):
        d4 = load_vector(sptr(Float32, st.dd + tile * 16, 16), 4)
        b4 = [hash01(tile * 4 + j, c + 7) for j in range(4)]
    else:
        b4 = load_vector(sptr(Float32, zb, 16), 4)
        r4 = load_vector(sptr(Float32, pb, 16), 4)
    ys, rs = [Float32(0.0)] * 4, [Float32(0.0)] * 4
    for j in cutlass.range_constexpr(4):
        if cutlass.const_expr(first and j == 0):
            if cutlass.const_expr(factor):
                rp = cute.arch.rcp_approx(floored_pivot(d4[j] - lam, pfl))
            else:
                rp = r4[j]
            y = b4[j] * scale
        else:
            l = em * rp
            if cutlass.const_expr(factor):
                piv = (d4[j] - lam) - l * em
                rp = cute.arch.rcp_approx(floored_pivot(piv, pfl))
            else:
                rp = r4[j]
            y = b4[j] * scale - l * y
        em = e4[j]
        ys[j], rs[j] = y, rp
    store_vector(sptr(Float32, zb, 16), ys)
    if cutlass.const_expr(factor):
        store_vector(sptr(Float32, pb, 16), rs)
    return rp, em, y


@cute.jit
def _inverse_backward_tile(st, tile, c, xx, amax, last: cutlass.Constexpr):
    offset = (tile * 128 + c * 4) * 4
    zb = st.work + offset
    y4 = load_vector(sptr(Float32, zb, 16), 4)
    r4 = load_vector(sptr(Float32, zb + 16384, 16), 4)
    e4 = load_vector(sptr(Float32, st.sb + SM_EE + tile * 16, 16), 4)
    xs = [Float32(0.0)] * 4
    for j0 in cutlass.range_constexpr(4):
        j = 3 - j0
        if cutlass.const_expr(last and j == 3):
            xx = y4[j] * r4[j]
            amax = cute.math.abs(xx)
        else:
            xx = (y4[j] - e4[j] * xx) * r4[j]
            amax = cute.arch.fmax(amax, cute.math.abs(xx))
        xs[j] = xx
    store_vector(sptr(Float32, zb, 16), xs)
    return xx, amax


@cute.jit
def inverse_iteration(st, span):
    """Keep the required solve order while storing four consecutive rows per lane."""
    ss, ee = st.sScl, st.sE
    if st.warp == 0:
        c = st.lane
        lam = st.sLam[c]
        pfl = span * Float32(1e-9) + Float32(1e-30)
        if c == 0:
            ee[127] = Float32(0.0)
        cute.arch.sync_warp()
        scale = Float32(1.0)
        for iteration in cutlass.range_constexpr(NIT_INV):
            rp, em, y = _inverse_forward_tile(
                st,
                Int32(0),
                c,
                lam,
                pfl,
                scale,
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                iteration == 0,
                True,
            )
            for tile in cutlass.range(1, 32, unroll=1):
                rp, em, y = _inverse_forward_tile(
                    st, tile, c, lam, pfl, scale, rp, em, y, iteration == 0, False
                )
            xx, amax = _inverse_backward_tile(
                st, Int32(31), c, Float32(0.0), Float32(0.0), True
            )
            for j in cutlass.range(31, unroll=1):
                xx, amax = _inverse_backward_tile(st, 30 - j, c, xx, amax, False)
            scale = Float32(
                cutlass.select_(
                    amax > Float32(0.0), cute.arch.rcp_approx(amax), Float32(1.0)
                )
            )
        ss[c] = scale


@cute.jit
def load_columns(st, za, zbv):
    """Load one four-row vector for each of the warp's two eigenvectors."""
    ca = 2 * st.warp
    sa, sb = st.sScl[ca], st.sScl[ca + 1]
    offset = (st.lane * 128 + ca * 4) * 4
    a = load_vector(sptr(Float32, st.work + offset, 16), 4)
    b = load_vector(sptr(Float32, st.work + offset + 16, 16), 4)
    for j in cutlass.range_constexpr(4):
        za[j] = a[j] * sa
        zbv[j] = b[j] * sb


@cute.jit
def publish_column(st, za, zbv, c, buf):
    """Column c of the MGS, in the warp that holds it (in za or zbv): normalizes it and writes it to buf, the lane
    its four rows."""
    if st.warp == (c >> 1):
        odd = c & 1
        cv = [Float32(cutlass.select_(odd != 0, zbv[e], za[e])) for e in range(4)]
        n2 = warp_sum(cv[0] * cv[0] + cv[1] * cv[1] + cv[2] * cv[2] + cv[3] * cv[3])
        inv = cute.math.rsqrt(cute.arch.fmax(n2, Float32(1e-30)), approx=True, ftz=True)
        for e in cutlass.range_constexpr(4):
            cv[e] = cv[e] * inv
            za[e] = Float32(cutlass.select_(odd != 0, za[e], cv[e]))
            zbv[e] = Float32(cutlass.select_(odd != 0, cv[e], zbv[e]))
        store_vector(
            sptr(Float32, buf + st.lane * 16, 16), (cv[0], cv[1], cv[2], cv[3])
        )


@cute.jit
def project_out(st, za, zbv, c, buf):
    """Every warp removes from its columns behind c their component along column c, read from buf (publish_column,
    barrier)."""
    z4 = load_vector(sptr(Float32, buf + st.lane * 16, 16), 4)
    da = warp_sum(z4[0] * za[0] + z4[1] * za[1] + z4[2] * za[2] + z4[3] * za[3])
    db = warp_sum(z4[0] * zbv[0] + z4[1] * zbv[1] + z4[2] * zbv[2] + z4[3] * zbv[3])
    fa = Float32(cutlass.select_(2 * st.warp > c, da, Float32(0.0)))
    fb = Float32(cutlass.select_(2 * st.warp + 1 > c, db, Float32(0.0)))
    for e in cutlass.range_constexpr(4):
        za[e] = za[e] - fa * z4[e]
        zbv[e] = zbv[e] - fb * z4[e]


from cutlass._mlir.dialects import llvm as _hh_llvm
from cutlass.cutlass_dsl import dsl_user_op as _hh_user_op


@_hh_user_op
def _householder_active_sync(thread_count: int, *, loc=None, ip=None):
    """Synchronize just the active warps, which can differ across segments."""
    _hh_llvm.inline_asm(
        None,
        [],
        f"barrier.cta.sync 1, {thread_count};",
        "~{memory}",
        has_side_effects=True,
        asm_dialect=_hh_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ------------------------------------------------------------------------------------------------ eigensolver
@cute.jit
def _orthogonalize(st, za, zbv):
    """Drop finalized warps when the bounded input columns guarantee finite MGS arithmetic.

    With initial magnitudes <= 2, each column starts with norm <= 23. A
    normalized column has norm at most 1.001 (including FP32 and rsqrt
    rounding), so each projection increases the norm by at most a factor
    of 3. Even 31 such increases leave the FP32 squared norms finite.
    """
    good = cutlass.Boolean(True)
    for j in cutlass.range_constexpr(4):
        good = (
            good
            & (cute.math.abs(za[j]) <= Float32(2.0))
            & (cute.math.abs(zbv[j]) <= Float32(2.0))
        )
    any_bad = cute.arch.vote_any_sync(not good)
    red = st.sRed
    if st.lane == 0:
        red[st.warp] = Float32(cutlass.select_(any_bad, 1.0, 0.0))
    cute.arch.sync_threads()
    bad = Float32(0.0)
    for i in cutlass.range_constexpr(16):
        bad = bad + red[i]
    zc = st.sb + SM_ZC
    for c in cutlass.range(32, unroll=1):
        buf = zc + (c & 1) * 512
        publish_column(st, za, zbv, c, buf)
        cute.arch.sync_threads()
        if st.warp >= (c >> 1) or bad != Float32(0.0):
            project_out(st, za, zbv, c, buf)


@cute.jit
def load_combined_gram(st, A, gram_p, bh):
    base = gram_p + Int64(bh) * (128 * 128 * 4)
    for m in cutlass.range_constexpr(8):
        pos = base + (st.rr * 128 + 16 * m + 4 * st.qq) * 4
        values = load_invariant(Float32, pos, 4)
        for e in cutlass.range_constexpr(4):
            A[4 * m + e] = values[e]


@cute.jit
def _eig(
    q_p: Int64,
    k_p: Int64,
    rows_p: Int64,
    basis_p: Int64,
    bh: Int32,
    S: Int32,
    H: Int32,
    QP: Int32,
    KP: Int32,
    QH: Int32,
    KH: Int32,
    NQK: Int32,
    tid: Int32,
    sb: Int32,
    lens_p,
    rows_mode,
    gram_p=None,
    combined_gram: cutlass.Constexpr = False,
):
    """Tridiagonalize the normalized Gram matrices and export reflectors and eigenvectors for the final transform.

    * The Gram matrices come from the NQK sampled Q/K rows, either from a prior launch or computed by this CTA.
    * The body is the sequence of the steps above, by phase. Every CTA barrier of the eigensolver is in this body,
      with what it publishes, and every thread reaches it: none is under a condition, and the loops around them have
      the same trip count in all threads.
    * st gets the coordinates, the region addresses and the typed views of a phase where the phase begins. A view
      (s...) covers a regular array of one scalar type, for the scalar loads and stores that index it; the 16-byte
      vector loads and stores, the asynchronous copies, ldmatrix and the predicated loads take the region addresses.
    * QP, KP: the bytes between consecutive tokens of q and of k.
    * lens_p, rows_mode: None, or the global address of the valid prefix lengths and the rows mode of sampled_token:
      the sampled tokens then lie in the valid prefix of the batch element.
    """
    st = State(
        tid=tid,
        sb=sb,
        NQK=NQK,
        H=H,
        QP=QP,
        KP=KP,
        QH=QH,
        KH=KH,
        q_p=q_p,
        k_p=k_p,
        rows_p=rows_p,
        lens_p=lens_p,
    )
    st.rows_mode = rows_mode
    st.lane = tid & 31
    st.warp = tid >> 5
    # the lane's entries of an mma.sync accumulator fragment: rows g and g + 8, columns 2 t and 2 t + 1
    st.g = st.lane >> 2
    st.t = st.lane & 3
    b = bh // H
    st.h = bh - b * H  # head, of batch b
    st.S = S
    if cutlass.const_expr(lens_p is not None):
        st.b = b
        st.nv = valid_len(lens_p, b, S)  # the valid tokens of the batch element
    st.work = sb + SM_WORK  # also Z [128][32], once G has left it
    # the 16 warp parts of two sums or bounds (the second set at 16; at 4 for the bounds of four warps)
    st.sRed = cute.make_tensor(sptr(Float32, sb + SM_RED), cute.make_layout(32))

    st.rr = tid >> 2
    st.qq = tid & 3
    A = cute.make_rmem_tensor((32,), Float32)
    if cutlass.const_expr(combined_gram):
        load_combined_gram(st, A, gram_p, bh)
    elif cutlass.const_expr(gram_p is not None):
        load_gram_rows(st, A, gram_p, bh)
    else:
        # ------------------------------------------------ Gram matrices: rounds of 48 sampled rows in two cp.async
        # buffers, one round in flight while the previous one is multiplied (stage_first_rounds, gram_round, refill)
        # the warp's blocks of the two matrices: rows 16 mi .. 16 mi + 15, columns 8 nb .. 8 nb + 63
        st.mi = st.warp & 7
        st.nb = (st.warp >> 3) * 8
        nrounds = (NQK + 47) // 48
        st.rowoff = Int64(b) * Int64(S)  # the first token row of the batch
        st.sIdx = cute.make_tensor(sptr(Uint32, sb + SM_IDX2), cute.make_layout(512))
        acc = cute.make_rmem_tensor((64,), Float32)
        acc.fill(0.0)
        preload_tokens(st)
        cute.arch.sync_threads()  # publishes the token indices
        stage_first_rounds(st)
        # the row address a lane gives a transposed ldmatrix: row r8 of matrix jm
        st.jm = st.lane >> 3
        st.r8 = st.lane & 7
        for rd in cutlass.range(nrounds, unroll=1):
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()  # publishes round rd: every thread has waited for its copies
            buf = sb + (rd & 1) * 26112
            gram_round(st, acc, buf)
            cute.arch.sync_threads()  # every warp is done with the buffer
            refill(st, buf, rd)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        publish_traces(st, acc)
        cute.arch.sync_threads()  # publishes the warp parts of the two traces
        normalize_gram(st, acc)

        # ------------------------------------------------ redistribute G (thread: row rr, columns 16m + 4qq + e)
        # the staged half of G, f32 [64][128] in SM_WORK
        st.sG = cute.make_tensor(
            sptr(Float32, st.work), cute.make_layout((64, 128), stride=(128, 1))
        )
        A.fill(0.0)
        for half in cutlass.range_constexpr(2):
            # every thread is done with what SM_WORK held (for half 1: half 0)
            cute.arch.sync_threads()
            stage_gram_half(st, acc, half)
            cute.arch.sync_threads()  # publishes rows 64 half .. 64 half + 63 of G
            load_rows(st, A, half)

    # ------------------------------------------------ Householder tridiagonalization, 8 segments of 16 steps:
    # in segment ko the column chunks m < ko and the warps < 2 ko are idle
    st.ubuf = sb + SM_UBUF
    st.pbuf = sb + SM_PBUF
    st.dd = sb + SM_DD
    st.uhh = sb + SM_UHH  # also Hd, once the Householder vectors have been applied
    st.sU = cute.make_tensor(sptr(Float32, st.ubuf), cute.make_layout(128))
    st.sP = cute.make_tensor(sptr(Float32, st.pbuf), cute.make_layout(128))
    st.sD = cute.make_tensor(sptr(Float32, st.dd), cute.make_layout(128))
    st.sE = cute.make_tensor(sptr(Float32, sb + SM_EE), cute.make_layout(128))
    uu = cute.make_rmem_tensor((32,), Float32)
    uu.fill(0.0)
    for ko in cutlass.range_constexpr(8):
        if st.warp >= 2 * ko:
            first = 16 * ko
            end = min(first + 16, 126)
            publish_reflector(st, A, Int32(first), ko)
            for k in cutlass.range(first, end, unroll=1):
                if cutlass.const_expr(ko == 0):
                    cute.arch.sync_threads()
                else:
                    _householder_active_sync(
                        EIG_THREADS - 64 * ko
                    )  # publishes u, d_k, e_k
                p, ur = reflector_products(st, A, uu, k, ko)
                if cutlass.const_expr(ko == 0):
                    cute.arch.sync_threads()
                else:
                    _householder_active_sync(
                        EIG_THREADS - 64 * ko
                    )  # publishes p and u . p
                next_k = k + 1
                if (st.warp == (next_k >> 3)) and next_k < end:
                    rank2_update(st, A, uu, p, ur, ko, next_k, True)
                else:
                    rank2_update(st, A, uu, p, ur, ko, next_k, False)
        cute.arch.sync_threads()  # all warps rejoin before the participant count changes
    store_last_block(st, A)
    cute.arch.sync_threads()  # publishes the tridiagonal matrix d, e

    # ------------------------------------------------ e^2 (floored), Gershgorin bounds
    st.e2b = sb + SM_E2
    st.sE2 = cute.make_tensor(sptr(Float32, st.e2b), cute.make_layout(128))
    publish_bounds(st)
    cute.arch.sync_threads()  # publishes e^2 and the warp bounds
    lo0, hi0 = spectrum_bounds(st)
    span = hi0 - lo0

    # ------------------------------------------------ multisection bisection (division-free Sturm counts):
    # thread = section point sv of eigenvalue jv
    st.jv = tid >> 4
    st.sv = tid & 15
    lo, hi = multisect(st, lo0, hi0, span)
    st.sLam = cute.make_tensor(sptr(Float32, sb + SM_LAM), cute.make_layout(32))
    publish_eigenvalue(st, lo, hi)
    cute.arch.sync_threads()  # publishes the 32 eigenvalues

    # ------------------------------------------------ inverse iteration (warp 0, one eigenvector per lane)
    st.sScl = cute.make_tensor(sptr(Float32, sb + SM_SCL), cute.make_layout(32))
    inverse_iteration(st, span)
    cute.arch.sync_threads()  # publishes Z and the scales

    # ------------------------------------------------ MGS (one pass, normalizing); warp w holds columns 2w, 2w+1
    za = cute.make_rmem_tensor((4,), Float32)
    zbv = cute.make_rmem_tensor((4,), Float32)
    load_columns(st, za, zbv)
    _orthogonalize(st, za, zbv)

    # Export the packed reflectors and the two orthonormal columns owned by each warp.
    base = basis_p + Int64(bh) * (SM_WORK + 32 * 128 * 4)
    lane_row = st.lane * 4
    z = base + SM_WORK + (st.warp * 2 * 128 + lane_row) * 4
    store_vector(gptr(Float32, z, 16), tuple(za[i] for i in range(4)))
    store_vector(gptr(Float32, z + 128 * 4, 16), tuple(zbv[i] for i in range(4)))
    for it in cutlass.range_constexpr(5):
        i = tid + it * EIG_THREADS
        if i < 8440 // 4:
            u = load_vector(sptr(Float32, st.uhh + i * 16, 16), 4)
            store_vector(gptr(Float32, base + i * 16, 16), u)


@cute.kernel
def eig_only(
    q_p: Int64,
    k_p: Int64,
    rows_p: Int64,
    basis_p: Int64,
    gram_p: Int64,
    S: Int32,
    H: Int32,
    QP: Int32,
    KP: Int32,
    QH: Int32,
    KH: Int32,
    NQK: Int32,
    lens_p,
    rows_mode,
):
    # The V path reads disjoint inputs and outputs, so it can start during this solve.
    cute.arch.griddepcontrol_launch_dependents()
    tid, _, _ = cute.arch.thread_idx()
    bh, _, _ = cute.arch.block_idx()
    smem = SmemAllocator()
    sm = Int32(
        smem.allocate_array(Uint32, (SM_IDX2 + 2048) // 4, byte_alignment=128).toint()
    )
    _eig(
        q_p,
        k_p,
        rows_p,
        basis_p,
        bh,
        S,
        H,
        QP,
        KP,
        QH,
        KH,
        NQK,
        tid,
        sm,
        lens_p,
        rows_mode,
        gram_p,
    )


# ------------------------------------------------------------------------------------------------ V helpers
# What the V scans and V passes of the kernel packages share.
# V pass: the input rows of a half (128 keys x 256 B, the two halves from the start of shared memory), the offset in
# the reduction area of the word of a half (the tile it took from the counter), and the byte offset of the tile
# counter in the counters of the launch (the scan counter is first)
VIN_BYTES = 32768
RED_TILE = 192
# the words of the done buffer (zero at the start of a call): the V-scan tiles published, the V-pass tile counter, the
# V-scan tile claim counter, the bits of the V-scan maximum (a non-negative float orders as its unsigned bits)
DONE_SCAN = 0
DONE_TILES = 4
DONE_CLAIM = 8
DONE_MAX = 12
RED_SCAN = 200  # the smem word that shows a CTA's claimed scan tiles


@cute.jit
def scan_max(
    vmax_p: Int64,
    nspare: Int32,
    tid: Int32,
    red: Int32,
    cop: cutlass.Constexpr,
    NT: cutlass.Constexpr,
    SYNC: cutlass.Constexpr,
):
    """Return max|v - vbar| over all nspare scan slots (loaded with cache operator cop), reduced by the NT threads of
    the CTA through red. SYNC: wait for the CTA's earlier readers of red first."""
    c = Float32(0.0)
    for i in cutlass.range(tid, nspare, NT, unroll=1):
        c = cute.arch.fmax(
            c, u2f(cute.arch.load(gptr(Uint32, vmax_p + Int64(i) * 4), Uint32, cop=cop))
        )
    c = warp_max(c)
    if cutlass.const_expr(SYNC):
        cute.arch.sync_threads()
    if (tid & 31) == 0:
        cute.arch.store(sptr(Float32, red + (tid >> 5) * 4), c)
    cute.arch.sync_threads()
    c = Float32(0.0)
    for wi in cutlass.range_constexpr(NT // 32):
        c = cute.arch.fmax(c, cute.arch.load(sptr(Float32, red + wi * 4), Float32))
    return c


@cute.jit
def next_scan_tiles(sb: Int32, done_p: Int64, tid: Int32):
    """Return the first of the next four scan tiles of a fused scan CTA: thread 0 takes them from the claim counter,
    the CTA's smem word RED_SCAN shows them."""
    cute.arch.sync_threads()  # the CTA is done with the word's last value
    if tid == 0:
        cute.arch.store(
            sptr(Uint32, sb + SM_RED + RED_SCAN),
            cute.arch.atomic_add(
                gptr(Uint32, done_p + DONE_CLAIM), Uint32(4), sem="relaxed", scope="gpu"
            ),
        )
    cute.arch.sync_threads()
    return Int32(cute.arch.load(sptr(Uint32, sb + SM_RED + RED_SCAN), Uint32))


@cute.jit
def publish_scan(mx: Float32, scanned: Int32, tid: Int32, sb: Int32, done_p: Int64):
    """Fold the CTA's max|v - vbar| (mx: the thread's part) into the maximum word of the done buffer, then count the
    CTA's scanned tiles as published; the V pass waits for all tiles and reads the maximum after them."""
    mx = warp_max(mx)
    red = sb + SM_RED
    if (tid & 31) == 0:
        cute.arch.store(sptr(Float32, red + (tid >> 5) * 4), mx)
    cute.arch.sync_threads()
    if tid == 0:
        c2 = Float32(0.0)
        for wi in cutlass.range_constexpr(EIG_THREADS // 32):
            c2 = cute.arch.fmax(
                c2, cute.arch.load(sptr(Float32, red + wi * 4), Float32)
            )
        cute.arch.red(
            gptr(Uint32, done_p + DONE_MAX),
            f2u(c2),
            op="max",
            dtype="u32",
            sem="relaxed",
            scope="gpu",
        )
        cute.arch.fence_acq_rel_gpu()
        cute.arch.atomic_add(
            gptr(Uint32, done_p + DONE_SCAN),
            Uint32(scanned),
            sem="release",
            scope="gpu",
        )


@cute.jit
def scan_max_word(done_p: Int64):
    """Return the maximum of a fused scan, after the wait of basis_cta."""
    return u2f(
        cute.arch.load(
            gptr(Uint32, done_p + DONE_MAX), Uint32, sem="acquire", scope="gpu"
        )
    )


@cute.jit
def store_slot(mx: Float32, tid: Int32, sb: Int32, vmax_p: Int64, slot: Int32):
    """Store the max|v - vbar| of a scan CTA (mx: the thread's part) into V-scan slot `slot`."""
    mx = warp_max(mx)
    red = sb + SM_RED
    if (tid & 31) == 0:
        cute.arch.store(sptr(Float32, red + (tid >> 5) * 4), mx)
    cute.arch.sync_threads()
    if tid == 0:
        c2 = Float32(0.0)
        for wi in cutlass.range_constexpr(EIG_THREADS // 32):
            c2 = cute.arch.fmax(
                c2, cute.arch.load(sptr(Float32, red + wi * 4), Float32)
            )
        cute.arch.store(gptr(Float32, vmax_p + Int64(slot) * 4), c2)


@cute.jit
def next_tile(word, ctr, tid_h, half):
    """Return the next tile of a V-pass half: thread 0 takes it from the counter at ctr, the half's barrier shows it."""
    if tid_h == 0:
        cute.arch.store(
            sptr(Uint32, word),
            cute.arch.atomic_add(
                gptr(Uint32, ctr), Uint32(1), sem="relaxed", scope="gpu"
            ),
        )
    cute.arch.barrier(barrier_id=1 + half, number_of_threads=256)
    return Int32(cute.arch.load(sptr(Uint32, word), Uint32))


def key_count(k0, n):
    """The keys of the 16-key group from key k0 that lie below n."""
    return cutlass.max(cutlass.min(n - k0, 16), 0)


def tile_live(tl, S, H, T, lens_p):
    """Whether V tile tl (flat over (batch, head, tile)) holds a valid key: every tile without lens_p."""
    if lens_p is None:
        return True
    bh = tl // T
    return (tl - bh * T) * 128 < valid_len(lens_p, bh // H, S)


def tok_addr(p, bb, row, hh, S, pitch, head_pitch):
    """Global address of the row of token `row` of (batch bb, head hh) of a raw [B, S, H, 128] BF16 tensor at p whose
    token rows and heads are `pitch` and `head_pitch` bytes apart."""
    return (
        p
        + (Int64(bb) * Int64(S) + Int64(row)) * Int64(pitch)
        + Int64(hh) * Int64(head_pitch)
    )


def row_addr(p, bb, row, hh, S, H, pitch):
    """Global address of row `row` of (batch bb, head hh) of a [B, S, H] tensor of `pitch` bytes per row at p."""
    return p + ((Int64(bb) * Int64(S) + Int64(row)) * Int64(H) + Int64(hh)) * pitch


def bf16_f32(w, j):
    """BF16 half j (0: low, 1: high) of the word w as f32."""
    return u2f(w << Uint32(16)) if j == 0 else u2f(w & Uint32(0xFFFF0000))


def group16(base, rstride, cnt):
    """A lane's 8-channel sums, maxima and minima of V over the cnt valid keys of its 16-key group (rows rstride bytes
    apart from base)."""
    sums = [Float32(0.0)] * 8
    vmx = [Float32(-3.0e38)] * 8
    vmn = [Float32(3.0e38)] * 8
    for kk in range(16):
        ok = Int32(kk < cnt)
        w = ld_global_nc_b32_hint_pred(base + rstride * kk, ok, "evict_last", 4)
        for e in range(4):
            lo_ = bf16_f32(w[e], 0)
            hi_ = bf16_f32(w[e], 1)
            sums[2 * e] = sums[2 * e] + lo_
            sums[2 * e + 1] = sums[2 * e + 1] + hi_
            vmx[2 * e] = cute.arch.fmax(
                vmx[2 * e], Float32(cutlass.select_(ok != 0, lo_, Float32(-3.0e38)))
            )
            vmx[2 * e + 1] = cute.arch.fmax(
                vmx[2 * e + 1], Float32(cutlass.select_(ok != 0, hi_, Float32(-3.0e38)))
            )
            vmn[2 * e] = cute.arch.fmin(
                vmn[2 * e], Float32(cutlass.select_(ok != 0, lo_, Float32(3.0e38)))
            )
            vmn[2 * e + 1] = cute.arch.fmin(
                vmn[2 * e + 1], Float32(cutlass.select_(ok != 0, hi_, Float32(3.0e38)))
            )
    return sums, vmx, vmn


def stage_rows(v_p, vin, tid_h, tl, S, H, VP, VH, T, lens_p=None):
    """cp.async of the 128 x 256 B rows of V tile tl (flat over (batch, head, tile)) into the shared-memory buffer
    vin by the 256 threads of a V-pass half, thread tid_h eight of the 16-byte parts: row `key` at key * 256, its part p
    at (p ^ (key >> 4)) % 16. The keys past S are zeros, and with lens_p (the global address of the valid prefix
    lengths) those from the length of the batch element on. VP: the bytes between consecutive tokens of V."""
    bh = tl // T
    tt = tl - bh * T
    bb = bh // H
    hh = bh - bb * H
    nk = valid_len(lens_p, bb, S)
    for it in range(8):
        c = it * 256 + tid_h
        key = c >> 4
        part = c & 15
        kg = tt * 128 + key
        src = tok_addr(v_p, bb, cutlass.min(kg, S - 1), hh, S, VP, VH) + Int64(
            part * 16
        )
        cp_async16(
            vin + key * 256 + ((part ^ (key >> 4)) & 15) * 16,
            src,
            Int32(Uint32(cutlass.select_(kg < nk, Uint32(16), Uint32(0)))),
        )


@cute.jit
def vscan_tiles(v_p, done_p, S, H, VP, VH, T, ntiles, tid, sb, lens_p, lane_map, fold):
    """Scan the 128-key tiles that the claim counter of the done buffer hands out (flat over (batch, head, tile)) for
    max|v - vbar|, four tiles at a time. lane_map(u): the (16-key group, 8-channel chunk) of thread u of a tile;
    fold(sums, vmx, vmn, cnt, mx): mx raised by the group of the lane (group16), by the mean of the PV format. The
    CTA's maximum and its tile count go to the done buffer (publish_scan)."""
    grp, cc = lane_map(tid & 127)
    sub4 = tid >> 7
    rstride = Int64(VP)
    mx = Float32(0.0)
    scanned = Int32(0)
    t4 = next_scan_tiles(sb, done_p, tid)
    while t4 < ntiles:
        tile = t4 + sub4
        tv = Int32(tile < ntiles)
        tile = cutlass.min(tile, ntiles - 1)
        bh = tile // T
        tt = tile - bh * T
        bb = bh // H
        hh = bh - bb * H
        k0 = tt * 128 + 16 * grp
        nk = valid_len(lens_p, bb, S)
        cnt = key_count(k0, nk) * tv
        base = tok_addr(v_p, bb, cutlass.min(k0, S - 1), hh, S, VP, VH) + Int64(cc * 16)
        # with lengths: a tile without a valid key is skipped
        live = cutlass.const_expr(lens_p is None) or tt * 128 < nk
        if live:
            sums, vmx, vmn = group16(base, rstride, cnt)
            mx = fold(sums, vmx, vmn, cnt, mx)
        scanned = scanned + cutlass.min(Int32(4), ntiles - t4)
        t4 = next_scan_tiles(sb, done_p, tid)
    publish_scan(mx, scanned, tid, sb, done_p)


@cute.jit
def vpass_tiles(v_p, done_p, S, H, VP, VH, T, ntiles, tid, sb, lens_p, encode):
    """Run the tile loop of a V pass in the basis launch: a counter hands out the tiles in descending order to two
    256-thread halves per CTA; thread = (16-key group, 4-channel quad), the 8 groups of a quad in lanes 8 j .. 8 j + 7.
    A tile with a valid key goes through the buffer of its half (stage_rows; the next tile is staged while this one
    is encoded), then encode(wv, sv, tile, bh, tt, k0, cnt, nk, tid_h) of the PV format works on the thread's 16 x 2
    words wv and their four sums sv; k0, cnt: the first key of its group and its keys below nk, the valid keys of the
    batch element."""
    half = tid >> 8
    tid_h = tid & 255
    grp = tid_h & 7
    cq = tid_h >> 3
    vin = (
        sb + half * VIN_BYTES
    )  # next-tile input, rows of 256 B, 16-byte part ^ (row >> 4)
    word = sb + SM_RED + RED_TILE + half * 4
    ctr = done_p + DONE_TILES
    tix = next_tile(word, ctr, tid_h, half)
    if tix < ntiles:
        tl = ntiles - 1 - tix
        if tile_live(tl, S, H, T, lens_p):
            stage_rows(v_p, vin, tid_h, tl, S, H, VP, VH, T, lens_p)
    cute.arch.cp_async_commit_group()
    cute.arch.barrier(barrier_id=1 + half, number_of_threads=256)
    nix = next_tile(word, ctr, tid_h, half)
    while tix < ntiles:
        tile = ntiles - 1 - tix
        bh = tile // T
        tt = tile - bh * T
        k0 = tt * 128 + 16 * grp
        nk = valid_len(lens_p, bh // H, S)
        cnt = key_count(k0, nk)
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier(barrier_id=1 + half, number_of_threads=256)
        live = cutlass.const_expr(lens_p is None) or tt * 128 < nk
        wv = cute.make_rmem_tensor((32,), Uint32)
        sv = cute.make_rmem_tensor((4,), Float32)
        if live:
            sums = [Float32(0.0)] * 4
            for kk in cutlass.range_constexpr(16):
                w = load_vector(
                    sptr(
                        Uint32,
                        vin
                        + (16 * grp + kk) * 256
                        + (((cq >> 1) ^ grp) * 16)
                        + (cq & 1) * 8,
                        8,
                    ),
                    2,
                )
                for e in cutlass.range_constexpr(2):
                    wv[kk * 2 + e] = w[e]
                    sums[2 * e] = sums[2 * e] + bf16_f32(w[e], 0)
                    sums[2 * e + 1] = sums[2 * e + 1] + bf16_f32(w[e], 1)
            for e in cutlass.range_constexpr(4):
                sv[e] = sums[e]
        cute.arch.barrier(barrier_id=1 + half, number_of_threads=256)
        if nix < ntiles:
            tl = ntiles - 1 - nix
            if tile_live(tl, S, H, T, lens_p):
                stage_rows(v_p, vin, tid_h, tl, S, H, VP, VH, T, lens_p)
        cute.arch.cp_async_commit_group()
        if live:
            encode(wv, sv, tile, bh, tt, k0, cnt, nk, tid_h)
        tix = nix
        nix = next_tile(word, ctr, tid_h, half)


# ------------------------------------------------------------------------------------------------ launch body
@cute.jit
def basis_cta(
    q_p: Int64,
    k_p: Int64,
    rows_p: Int64,
    had_p: Int64,
    basis_p: Int64,
    done_p: Int64,
    S: Int32,
    H: Int32,
    QP: Int32,
    KP: Int32,
    QH: Int32,
    KH: Int32,
    T: Int32,
    NQK: Int32,
    BH: Int32,
    nspare: Int32,
    FUSED: cutlass.Constexpr,
    V_ONLY: cutlass.Constexpr,
    vscan_gs,
    vscan,
    vpass,
    lens_p=None,
    rows_mode=None,
):
    """The CTA of a basis launch (grid BH + nspare, EIG_THREADS threads): the CTAs below BH solve one eigenproblem
    each, the nspare others scan V with the scan of the kernel's PV format (FUSED: vscan(ntiles, tid, sb) over the
    tiles a counter hands out, then its V pass vpass(ntiles, pid, tid, sb); otherwise vscan_gs(cta, tid, sb),
    grid-stride over all of V). QP, KP: the token pitches of q and k (_eig). sb: the CTA's shared memory. lens_p,
    rows_mode: the lengths arguments of _eig."""
    tid, _, _ = cute.arch.thread_idx()
    pid, _, _ = cute.arch.block_idx()
    smem = SmemAllocator()
    buf = smem.allocate_array(Uint32, SM_TOTAL // 4, byte_alignment=128)
    sb = Int32(buf.toint())
    ntiles = BH * T
    # eigenproblems, and the V maxima in the other CTAs
    if cutlass.const_expr(V_ONLY):
        vscan(ntiles, tid, sb)
    elif pid < BH:
        _eig(
            q_p,
            k_p,
            rows_p,
            had_p,
            basis_p,
            pid,
            S,
            H,
            QP,
            KP,
            QH,
            KH,
            NQK,
            tid,
            sb,
            lens_p,
            rows_mode,
        )
    elif cutlass.const_expr(not FUSED):
        vscan_gs(pid - BH, tid, sb)
    else:
        vscan(ntiles, tid, sb)
    if cutlass.const_expr(FUSED):
        # The V pass needs the maximum of the whole scan. The scan CTAs claim their tiles from a counter and publish
        # the tiles they finished, so the wait is for tiles, every one of which a running CTA holds: a CTA that is not
        # scheduled yet claims nothing, and no CTA waits on it. An eigensolver CTA joins the V pass when it is done
        # and the scan has finished; nothing ever waits on an eigensolver CTA.
        if tid == 0:
            seen = cute.arch.load(
                gptr(Uint32, done_p + DONE_SCAN), Uint32, sem="acquire", scope="gpu"
            )
            while seen < Uint32(ntiles):
                nanosleep(Int32(200))
                seen = cute.arch.load(
                    gptr(Uint32, done_p + DONE_SCAN), Uint32, sem="acquire", scope="gpu"
                )
            cute.arch.fence_acq_rel_gpu()
        cute.arch.sync_threads()
        vpass(ntiles, pid, tid, sb)


@cute.kernel
def eig_gqa(gram_p: Int64, basis_p: Int64):
    """One top-32 solve for each already normalized, combined GQA Gram matrix."""
    tid, _, _ = cute.arch.thread_idx()
    bh, _, _ = cute.arch.block_idx()
    mem = SmemAllocator()
    sm = Int32(
        mem.allocate_array(Uint32, (SM_IDX2 + 2048) // 4, byte_alignment=128).toint()
    )
    _eig(
        Int64(0),
        Int64(0),
        Int64(0),
        basis_p,
        bh,
        Int32(1),
        Int32(1),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        tid,
        sm,
        None,
        None,
        gram_p,
        True,
    )
