# SPDX-License-Identifier: Apache-2.0
"""Parallel Gram matrix tiles with the eigensolver's original MMA order."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.utils import SmemAllocator

from flashinfer.cute_dsl.attention.deco_attention.common.mem import (
    cp_async16,
    gptr,
    sptr,
    store_vector,
)
from flashinfer.cute_dsl.attention.deco_attention.common.state import State
from flashinfer.cute_dsl.attention.deco_attention.sm120.ptx.shared import mma_bf16
from flashinfer.cute_dsl.attention.deco_attention.sm120.valid_len import valid_len

from .basis_stacked import chunk_src, ldsm_x4_t, sampled_token

GRAM_THREADS = 128
GRAM_BUFFER = 48 * 272
GRAM_MATS = 2 * 128 * 128


@cute.jit
def _stage(st, dst, round_no):
    for i in cutlass.range_constexpr(6):
        cp = GRAM_THREADS * i + st.tid
        j = round_no * 48 + (cp >> 4)
        jload = cutlass.min(j, st.NQK - 1)
        tok = Int32(0)
        if jload < 512:
            tok = Int32(st.sIdx[jload])
        else:
            tok = Int32(sampled_token(st, jload))
        src = chunk_src(st, st.side, tok, cp & 15)
        live = j < st.NQK
        if cutlass.const_expr(st.lens_p is not None):
            live = live & (st.nv > 0)
        cp_async16(
            dst + (cp >> 4) * 272 + (cp & 15) * 16,
            src,
            Int32(cutlass.select_(live, 16, 0)),
        )
    cute.arch.cp_async_commit_group()


@cute.kernel
def gram_tiles(
    q_p: Int64,
    k_p: Int64,
    rows_p: Int64,
    gram_p: Int64,
    done_p: Int64,
    flags_p: Int64,
    BH: Int32,
    T: Int32,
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
    tid, _, _ = cute.arch.thread_idx()
    pid, _, _ = cute.arch.block_idx()
    # This launch completes before the V scan starts. Initialize its counters and flags here.
    if pid == 0 and tid < 4:
        cute.arch.store(gptr(Int32, done_p + tid * 4), Int32(0))
    for flag in cutlass.range(
        pid * GRAM_THREADS + tid, BH * T, BH * 32 * GRAM_THREADS, unroll=1
    ):
        cute.arch.store(gptr(Int32, flags_p + flag * 4), Int32(0))
    lane = tid & 31
    bh = pid >> 5
    b = bh // H
    mi = pid & 7
    nb = ((pid >> 3) & 1) * 8 + (tid >> 5) * 2
    side = (pid >> 4) & 1
    smem = SmemAllocator()
    sm = Int32(
        smem.allocate_array(
            Uint32, (2 * GRAM_BUFFER + 2048) // 4, byte_alignment=128
        ).toint()
    )
    st = State(
        tid=tid,
        NQK=NQK,
        QP=QP,
        KP=KP,
        QH=QH,
        KH=KH,
        q_p=q_p,
        k_p=k_p,
        rows_p=rows_p,
        lens_p=lens_p,
        rows_mode=rows_mode,
        S=S,
        b=b,
        h=bh - b * H,
        side=side,
        rowoff=Int64(b) * Int64(S),
    )
    if cutlass.const_expr(lens_p is not None):
        st.nv = valid_len(lens_p, b, S)
    sidx = cute.make_tensor(sptr(Uint32, sm + 2 * GRAM_BUFFER), cute.make_layout(512))
    st.sIdx = sidx
    for i in cutlass.range_constexpr(4):
        j = tid + GRAM_THREADS * i
        if j < NQK:
            sidx[j] = sampled_token(st, j)
    cute.arch.sync_threads()
    _stage(st, sm, Int32(0))
    _stage(st, sm + GRAM_BUFFER, Int32(1))
    jm, r8 = lane >> 3, lane & 7
    acc = cute.make_rmem_tensor((8,), Float32)
    acc.fill(0.0)
    for rd in cutlass.range((NQK + 47) // 48, unroll=1):
        cute.arch.cp_async_wait_group(1)
        cute.arch.sync_threads()
        buf = sm + (rd & 1) * GRAM_BUFFER
        for ks in cutlass.range_constexpr(3):
            a = ldsm_x4_t(
                buf
                + (16 * ks + (jm >> 1) * 8 + r8) * 272
                + (16 * mi + (jm & 1) * 8) * 2
            )
            bv = ldsm_x4_t(
                buf + (16 * ks + (jm & 1) * 8 + r8) * 272 + 8 * (nb + (jm >> 1)) * 2
            )
            for hn in cutlass.range_constexpr(2):
                base = 4 * hn
                r = mma_bf16(
                    [acc[base], acc[base + 1], acc[base + 2], acc[base + 3]],
                    a,
                    [bv[2 * hn], bv[2 * hn + 1]],
                )
                for e in cutlass.range_constexpr(4):
                    acc[base + e] = r[e]
        cute.arch.sync_threads()
        _stage(st, buf, rd + 2)
    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    out = gram_p + Int64(bh * GRAM_MATS + side * 128 * 128) * 4
    g, t = lane >> 2, lane & 3
    for n in cutlass.range_constexpr(2):
        col = 8 * (nb + n) + 2 * t
        row = 16 * mi + g
        addr = out + (row * 128 + col) * 4
        store_vector(gptr(Float32, addr, 8), (acc[4 * n], acc[4 * n + 1]))
        store_vector(
            gptr(Float32, addr + 8 * 128 * 4, 8), (acc[4 * n + 2], acc[4 * n + 3])
        )
