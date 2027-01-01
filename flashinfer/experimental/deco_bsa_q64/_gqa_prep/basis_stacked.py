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
"""Top-32 eigensolver for precombined GQA Gram matrices, built from the steps in prep/basis_stacked.py."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.utils import SmemAllocator
from flashinfer.cute_dsl.attention.deco_attention.common.mem import (
    gptr,
    load_invariant,
    load_vector,
    sptr,
    store_vector,
)
from flashinfer.cute_dsl.attention.deco_attention.common.state import State
from flashinfer.cute_dsl.attention.deco_attention.sm120.valid_len import valid_len
from ..prep.basis_stacked import (
    EIG_THREADS,
    SM_DD,
    SM_E2,
    SM_EE,
    SM_IDX2,
    SM_LAM,
    SM_PBUF,
    SM_RED,
    SM_SCL,
    SM_UBUF,
    SM_UHH,
    SM_WORK,
    _householder_active_sync,
    _orthogonalize,
    gram_round,
    inverse_iteration,
    load_columns,
    load_gram_rows,
    load_rows,
    multisect,
    normalize_gram,
    preload_tokens,
    publish_bounds,
    publish_eigenvalue,
    publish_reflector,
    publish_traces,
    rank2_update,
    refill,
    reflector_products,
    spectrum_bounds,
    stage_first_rounds,
    stage_gram_half,
    store_last_block,
)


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
