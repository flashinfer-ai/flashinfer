# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The step kernel of the GDN class ``gdn.bf16.c64``: row ``p`` of the pinned chunked prefill from the boundary state
and the rows cached since it, one CTA per (request, v-head).

Every scalar floating-point operation is a primitive of :class:`.cute_ext.GdnF32` (explicit ``.rn`` add / sub / mul /
fma, ``neg``, the approximate ``lg2`` / ``ex2`` / ``rsqrt`` instructions, ``cvt.rn.bf16x2.f32``); every tensor-core
product is an ``mma.sync`` on registers (:mod:`.ptx`), so no multiply-add here is left to the compiler to contract or
reorder. The one operation that is a library routine rather than an instruction is the gate's ``exp`` (libdevice
``expf``, the function ``torch.exp`` applies on the prefill side).
"""

from __future__ import annotations

import contextlib
import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8

from ...gdn_kernels.device_target import (
    gdn_compile_options,
    gdn_device_target,
    target_arch,
)
from .. import jit
from . import ptx
from .cute_ext import GdnF32 as F

MODULE = "batch_invariant_gdn"

D = 128
CH = 64
NTHR = 256
#: launch bound of the one-token form: CTAs per SM
MINB = 4
SD = D + 8
SC = CH + 8
XS = CH
FS = 68
# byte offsets of the CTA's shared tiles
O_S = 0
O_K = O_S + D * SD * 2
O_Q = O_K + CH * SD * 2
O_KNROW = O_Q + 272
O_XROW = O_KNROW + 272
O_AINV = O_XROW + 144
O_WROW = O_AINV + 144
O_VROW = O_WROW + 144
O_L = O_VROW + D * 2
O_B = O_L + CH * 4
O_CS = O_B + CH * 4
O_T = O_CS + CH * 4
O_AB = O_T + CH * 4
O_KQ = O_AB + 2 * D * 4
O_NV = O_KQ + 2 * CH * 4
O_MISC = O_NV + D * 4
SMEM_BYTES = 56640
# the span form keeps the VKS, NV, X and M tiles next to the state and K tiles
SPAN_TILES_BYTES = SMEM_BYTES + 2 * CH * SD * 2 + CH * XS * 2 + CH * SC * 2
# and one staged token: the k, q and v rows and the two gates of the row after the one being computed
SPAN_SMEM_BYTES = SPAN_TILES_BYTES + 3 * D * 2 + 16
#: count cell values: bit 8 asks for a refresh of the bf16 state copy, negative marks unbuilt rows
STALE = 256
PENDING = -1

assert O_MISC + 12 <= SMEM_BYTES


def _i(cond):
    return cutlass.select_(cond, Int32(1), Int32(0))


def _sel(cond, a, b):
    return cutlass.select_(cond, a, b)


def _norm_row(raw, lane):
    """``normalize_qk``'s operation order for one 128-wide row (16 lanes of 8 elements)."""
    x = [F.widen_bits(raw[i >> 1] >> (16 * (i & 1))) for i in range(8)]
    ss = Float32(0.0)
    for i in range(8):
        ss = F.add(ss, F.mul(x[i], x[i]))
    for off in (8, 4, 2, 1):
        ss = F.add(ss, cute.arch.shuffle_sync_bfly(ss, off))
    inv = F.rsqrt_approx(F.add(ss, Float32(1e-6)))
    return tuple(
        F.bf16x2(F.mul(x[2 * i], inv), F.mul(x[2 * i + 1], inv)) for i in range(4)
    )


def _gate_scan(g0, g1, lane):
    """Hillis-Steele inclusive scan of the log2 gates over 64 positions, two per lane."""
    for off in (1, 2, 4, 8, 16):
        n0 = cute.arch.shuffle_sync_up(g0, off)
        n1 = cute.arch.shuffle_sync_up(g1, off)
        g0 = _sel(lane >= off, F.add(g0, n0), g0)
        g1 = _sel(lane >= off, F.add(g1, n1), g1)
    g1 = F.add(g1, cute.arch.shuffle_sync(g0, 31))
    return g0, g1


def _load_a(base, lane):
    """A fragments of a 16-row group for 8 k-steps of a row-major tile of row stride ``SD``."""
    p = base + ((lane & 7) + 8 * ((lane >> 3) & 1)) * (SD * 2) + (lane >> 4) * 16
    r = []
    for ks in range(8):
        r += ptx.ldmatrix_x4(p + 32 * ks)
    return r


def _load_b(row, lane):
    """B fragments for 8 k-steps: ``row`` is this lane's column vector."""
    p = row + ((lane >> 3) & 1) * 16 + (lane >> 4) * 32
    r = []
    for x in range(4):
        r += ptx.ldmatrix_x4(p + 64 * x)
    return r


def _mma128(A, B):
    d = (Float32(0.0),) * 4
    for ks in range(8):
        d = ptx.mma_m16n8k16_bf16(d, A[4 * ks : 4 * ks + 4], B[2 * ks], B[2 * ks + 1])
    return d


def _at_addr(tile, v16, lane):
    """Address of the transposed A fragments A[v][j] of a 16-value group, from a [token][value] tile."""
    return (
        tile
        + ((lane & 7) + 8 * (lane >> 4)) * (SD * 2)
        + (v16 + 8 * ((lane >> 3) & 1)) * 2
    )


def _stage_token(stage, row, warp, lane, tid, addr, on):
    """The inputs of token ``row`` to the CTA's staging rows by ``cp.async``, as a group of their own (empty when
    ``on`` is 0): no register holds them, so nothing waits for them before the next row reads them from shared memory.
    ``addr = (q, k, v, gl, gb, HQ, HV, h, kh)``."""
    q_a, k_a, v_a, gl_a, gb_a, HQ, HV, h, kh = addr
    col = Int64((lane & 15) * 16)
    src = _sel(
        warp == 2,
        v_a + ((row * Int64(HV) + Int64(h)) * (D * 2) + col),
        _sel(warp == 1, q_a, k_a) + ((row * Int64(HQ) + Int64(kh)) * (D * 2) + col),
    )
    slot = _sel(warp < 2, warp, Int32(2))
    # one writer per cell, the lane that uses it
    ptx.cp_async_shared_global_16_if(
        on & _i(warp < 3) & _i(lane < 16), stage + slot * (D * 2) + lane * 16, src
    )
    gate = (row * Int64(HV) + Int64(h)) * 4
    ptx.cp_async_shared_global_4_if(on & _i(tid == 96), stage + 3 * D * 2, gl_a + gate)
    ptx.cp_async_shared_global_4_if(
        on & _i(tid == 96), stage + 3 * D * 2 + 4, gb_a + gate
    )
    ptx.cp_async_commit_group()


def _pair(lo, hi):
    return lo | (hi << 16)


@cute.kernel
def _step_kernel(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gl: cute.Tensor,
    gb: cute.Tensor,
    idx: cute.Tensor,
    starts: cute.Tensor,
    ends: cute.Tensor,
    prefix: cute.Tensor,
    out: cute.Tensor,
    state: cute.Tensor,
    state16: cute.Tensor,
    cnt: cute.Tensor,
    ring_l: cute.Tensor,
    ring_b: cute.Tensor,
    kn: cute.Tensor,
    mc: cute.Tensor,
    xc: cute.Tensor,
    vc: cute.Tensor,
    nc: cute.Tensor,
    scale: Float32,
    SPAN: cutlass.Constexpr[bool],
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    warp = tid >> 5
    lane = tid & 31
    g = lane >> 2
    t4 = lane & 3
    HQ = Int32(q.shape[1])
    HV = Int32(v.shape[1])
    num_slots = Int32(state.shape[0])
    num_tokens = Int32(q.shape[0])
    hout = _i(Int32(out.shape[0]) != 0)
    h = bid % HV
    b = bid // HV
    kh = h // (HV // HQ)
    q_a = q.iterator.toint()
    k_a = k.iterator.toint()
    v_a = v.iterator.toint()
    gl_a = gl.iterator.toint()
    gb_a = gb.iterator.toint()
    out_a = out.iterator.toint()

    idx_cell = idx.iterator.toint() + Int64(b) * 4
    slot_raw = ptx.ld_global_s32(idx_cell)
    no_slot = _i(slot_raw < 0) | _i(slot_raw >= num_slots)
    slot = _sel(no_slot != 0, Int32(0), slot_raw)
    sh = Int64(slot) * Int64(HV) + Int64(h)
    # without a slot the load below reads the index cell: the count buffer may be empty
    cnt_cell = _sel(no_slot != 0, idx_cell, cnt.iterator.toint() + sh * 4)
    c0 = _sel(no_slot != 0, Int32(-1), ptx.ld_volatile_global_s32(cnt_cell))
    p = c0 & 63
    stale = (c0 >> 8) & 1
    bad = _i(c0 < 0)
    row0 = b
    ntok = Int32(1)
    if cutlass.const_expr(SPAN):
        row0 = ptx.ld_global_s32(starts.iterator.toint() + Int64(b) * 4)
        row1 = ptx.ld_global_s32(ends.iterator.toint() + Int64(b) * 4)
        ntok = row1 - row0
        e = ptx.ld_global_s32(prefix.iterator.toint() + Int64(b) * 4)
        ptx.exit_if(_i(row0 < 0) | _i(row1 < row0) | _i(row1 > num_tokens))
        # a launch without an output builds rows a prefill left unbuilt, and nothing else
        ptx.exit_if((1 - hout) & _i(c0 != PENDING))
        eneg = _i(e < 0)
        ez = (1 - eneg) & _i((e & 63) == 0)
        bad = _sel(
            eneg != 0,
            Int32(1),
            _sel(ez != 0, no_slot, bad | stale | _i(p != (e & 63))),
        )
        p = _sel(ez != 0, Int32(0), p)
        stale = _sel(ez != 0, Int32(1), stale)
    if bad != 0:
        # no such slot, unbuilt rows or another open-row count than the call states: NaN rows
        if tid < D and hout != 0:
            for it_ in cutlass.range(ntok):
                ptx.st_global_u16(
                    out_a
                    + ((Int64(row0 + it_) * Int64(HV) + Int64(h)) * D + Int64(tid)) * 2,
                    Int32(0x7FC0),
                )
    ptx.exit_if(bad)
    if cutlass.const_expr(SPAN):
        if ntok <= 0:
            # an empty run at a boundary: the next row refreshes the bf16 state copy
            if tid == 0 and stale != 0:
                ptx.st_global_s32(cnt_cell, Int32(STALE))
        ptx.exit_if(_i(ntok <= 0))

    sb = Int32(
        cute.arch.alloc_smem(Uint8, SPAN_SMEM_BYTES if SPAN else SMEM_BYTES, 16).toint()
    )
    Ss = sb + O_S
    Ks = sb + O_K
    Qs = sb + O_Q
    knrow = sb + O_KNROW
    xrow = sb + O_XROW
    ainv = sb + O_AINV
    wrow = sb + O_WROW
    vrow = sb + O_VROW
    lsm = sb + O_L
    bsm = sb + O_B
    cssm = sb + O_CS
    Tsm = sb + O_T
    ABs = sb + O_AB
    KQs = sb + O_KQ
    nvs = sb + O_NV
    misc = sb + O_MISC
    stage = sb + SPAN_TILES_BYTES
    addr = (q_a, k_a, v_a, gl_a, gb_a, HQ, HV, h, kh)
    if cutlass.const_expr(SPAN):
        Vs = sb + SMEM_BYTES
        Ns = Vs + CH * SD * 2
        Xs = Ns + CH * SD * 2
        Ms = Xs + CH * XS * 2
    else:
        Vs = Ss
        Ns = Ss + CH * SD * 2
        Xs = Ks
        Ms = Ks + (CH // 2) * SD * 2

    S16 = state16.iterator.toint() + sh * (D * D * 2)
    S32 = state.iterator.toint() + sh * (D * D * 4)
    krow = Int64(HV) * (D * 2)
    Kpool = kn.iterator.toint() + (Int64(slot) * CH * Int64(HV) + Int64(h)) * (D * 2)
    Mpool = mc.iterator.toint() + sh * (CH * CH * 2)
    Xpool = xc.iterator.toint() + sh * (CH * CH * 2)
    Vpool = vc.iterator.toint() + sh * (CH * D * 2)
    Npool = nc.iterator.toint() + sh * (CH * D * 2)
    Lpool = ring_l.iterator.toint() + sh * (CH * 4)
    Bpool = ring_b.iterator.toint() + sh * (CH * 4)
    tcol = Int64((lane & 15) * 16)
    Z = Float32(0.0)

    rn0 = Int32(0)
    rn1 = Int32(0)
    rn2 = Int32(0)
    rn3 = Int32(0)
    graw_n = Float32(0.0)
    braw_n = Float32(0.0)
    fresh = Int32(1)
    it = Int32(0)
    while it < ntok:
        bt = Int64(row0) + Int64(it)
        u = Int32(0)
        mlo0 = _sel(
            p >= 32,
            Int32(32),
            _sel(p >= 16, Int32(16), _sel(p >= 8, Int32(8), Int32(0))),
        )
        if cutlass.const_expr(SPAN):
            mlo = Int32(0)
        else:
            mlo = mlo0
        xhi = _sel(p == CH - 1, Int32(CH - 1), p & ~7)

        # ---- loads, all issued before the first dependent use
        lj = Float32(0.0)
        bj = Float32(0.0)
        if cutlass.const_expr(SPAN):
            # this row's inputs were staged a row ago (just here, for the first row)
            if it == 0:
                _stage_token(stage, bt, warp, lane, tid, addr, Int32(1))
            ptx.cp_async_wait_all()
            raw = ptx.ld_shared_v4_u32(
                stage + _sel(warp < 2, warp, Int32(2)) * (D * 2) + (lane & 15) * 16
            )
            graw = ptx.ld_shared_f32(stage + 3 * D * 2)
            braw = ptx.ld_shared_f32(stage + 3 * D * 2 + 4)
        if fresh != 0:
            if stale == 0:
                for i in cutlass.range_constexpr(D * 16 // NTHR):
                    u = tid + NTHR * i
                    ptx.cp_async_shared_global_16(
                        Ss + (u >> 4) * (SD * 2) + (u & 15) * 16, S16 + Int64(u) * 16
                    )
            for i in cutlass.range_constexpr(4):
                u = tid + NTHR * i
                if u < p * 16:
                    ptx.cp_async_shared_global_16(
                        Ks + (u >> 4) * (SD * 2) + (u & 15) * 16,
                        Kpool + Int64(u >> 4) * krow + Int64((u & 15) * 16),
                    )
            if cutlass.const_expr(SPAN):
                for i in cutlass.range_constexpr(4):
                    u = tid + NTHR * i
                    if u < p * 16:
                        ptx.cp_async_shared_global_16(
                            Vs + (u >> 4) * (SD * 2) + (u & 15) * 16,
                            Vpool + Int64(u) * 16,
                        )
                        ptx.cp_async_shared_global_16(
                            Ns + (u >> 4) * (SD * 2) + (u & 15) * 16,
                            Npool + Int64(u) * 16,
                        )
                for i in cutlass.range_constexpr(2):
                    u = tid + NTHR * i
                    if u < p * 8:
                        ptx.cp_async_shared_global_16(
                            Xs + (u >> 3) * (XS * 2) + (u & 7) * 16,
                            Xpool + Int64(u) * 16,
                        )
                um = tid + mlo0 * 8
                if um < p * 8:
                    ptx.cp_async_shared_global_16(
                        Ms + (um >> 3) * (SC * 2) + (um & 7) * 16,
                        Mpool + Int64(um) * 16,
                    )
            ptx.cp_async_commit_group()
            if tid < p:
                lj = ptx.ld_global_f32(Lpool + Int64(tid) * 4)
                bj = ptx.ld_global_f32(Bpool + Int64(tid) * 4)
        if cutlass.const_expr(SPAN):
            # the next row's inputs, the most recent group: the waits inside this row leave it in flight
            more = _i(it + 1 < ntok)
            _stage_token(stage, bt + Int64(more), warp, lane, tid, addr, more)
        else:
            if warp < 3:
                ta = _sel(
                    warp == 2,
                    v_a + ((bt * Int64(HV) + Int64(h)) * (D * 2) + tcol),
                    _sel(warp == 0, k_a, q_a)
                    + ((bt * Int64(HQ) + Int64(kh)) * (D * 2) + tcol),
                )
                r_ = ptx.ld_global_v4_u32(ta)
                rn0 = r_[0]
                rn1 = r_[1]
                rn2 = r_[2]
                rn3 = r_[3]
            if tid == 96:
                graw_n = ptx.ld_global_f32(gl_a + (bt * Int64(HV) + Int64(h)) * 4)
                braw_n = ptx.ld_global_f32(gb_a + (bt * Int64(HV) + Int64(h)) * 4)
            raw = (rn0, rn1, rn2, rn3)
            graw = graw_n
            braw = braw_n
        if fresh != 0 and stale != 0:
            # the bf16 copy is rebuilt from the fp32 state, four loads issued per round
            for r in cutlass.range_constexpr(4):
                f_ = [
                    ptx.ld_global_v4_f32(S32 + Int64(tid + NTHR * (4 * r + i)) * 16)
                    for i in range(4)
                ]
                for i in cutlass.range_constexpr(4):
                    el = 4 * (tid + NTHR * (4 * r + i))
                    x0 = F.bf16x2(f_[i][0], f_[i][1])
                    x1 = F.bf16x2(f_[i][2], f_[i][3])
                    ptx.st_shared_v2_u32(Ss + ((el >> 7) * SD + (el & 127)) * 2, x0, x1)
                    ptx.st_global_v2_u32(S16 + Int64(el) * 2, x0, x1)
        if fresh != 0 and tid < p:
            ptx.st_shared_f32(lsm + tid * 4, lj)
            ptx.st_shared_f32(bsm + tid * 4, bj)
        if cutlass.const_expr(SPAN):
            if fresh != 0 or (p & 15) == 0:
                # rows after p of p's 16-row group are read by the transposing loads
                nz = (15 - (p & 15)) * (SD // 2)
                for e_ in cutlass.range(tid, 2 * nz, NTHR):
                    za = _sel(e_ < nz, Vs + e_ * 4, Ns + (e_ - nz) * 4)
                    ptx.st_shared_u32(za + (p + 1) * (SD * 2), Int32(0))
        if warp < 2:
            kn_ = _norm_row(raw, lane)
            if warp == 0:
                if lane < 16:
                    ptx.st_shared_v4_u32(Ks + p * (SD * 2) + 16 * lane, *kn_)
                    ptx.st_shared_v4_u32(knrow + 16 * lane, *kn_)
                    ptx.st_global_v4_u32(
                        Kpool + Int64(p) * krow + Int64(16 * lane), *kn_
                    )
                ptx.st_shared_u32(xrow + 4 * tid, Int32(0))
            else:
                if lane < 16:
                    ptx.st_shared_v4_u32(Qs + 16 * lane, *kn_)
        if warp == 2 and lane < 16:
            ptx.st_shared_v4_u32(vrow + 16 * lane, *raw)
        if tid == 96:
            alpha = F.exp(graw)
            lp = F.lg2_approx(F.add(alpha, Float32(1e-10)))
            ptx.st_shared_f32(lsm + p * 4, lp)
            ptx.st_shared_f32(bsm + p * 4, braw)
            ptx.st_global_f32(Lpool + Int64(p) * 4, lp)
            ptx.st_global_f32(Bpool + Int64(p) * 4, braw)
        if cutlass.const_expr(SPAN):
            ptx.cp_async_wait_group_1()
        else:
            ptx.cp_async_wait_all()
        cute.arch.sync_threads()

        # ---- gate scan (warp 0), then GEMMs 1-4
        if warp == 0:
            g0 = _sel(lane <= p, ptx.ld_shared_f32(lsm + lane * 4), Z)
            g1 = _sel(lane + 32 <= p, ptx.ld_shared_f32(lsm + (lane + 32) * 4), Z)
            g0, g1 = _gate_scan(g0, g1, lane)
            c0p = cute.arch.shuffle_sync(g0, p & 31)
            c1p = cute.arch.shuffle_sync(g1, p & 31)
            csp = _sel(p < 32, c0p, c1p)
            ptx.st_shared_f32(cssm + lane * 4, g0)
            ptx.st_shared_f32(cssm + (lane + 32) * 4, g1)
            ptx.st_shared_f32(Tsm + lane * 4, _sel(lane <= p, F.ex2(F.sub(csp, g0)), Z))
            ptx.st_shared_f32(
                Tsm + (lane + 32) * 4,
                _sel(lane + 32 <= p, F.ex2(F.sub(csp, g1)), Z),
            )
            if lane == 0:
                ptx.st_shared_f32(misc, F.ex2(csp))
        Breg = _load_b(_sel((lane & 7) == 0, Ks + p * (SD * 2), Qs), lane)
        Areg = _load_a(Ss + warp * (16 * SD * 2), lane)
        if cutlass.const_expr(not SPAN):
            # the warp's state rows are in registers: VKS (warps 0-3) or NV rows take their place
            src = _sel(warp < 4, Vpool, Npool)
            j0 = 16 * (warp & 3)
            dst = Ss + warp * (16 * SD * 2)
            nr = _sel(p - j0 < 16, p - j0, Int32(16))
            for uv in cutlass.range(lane, nr * 16, 32):
                ptx.cp_async_shared_global_16(
                    dst + (uv >> 4) * (SD * 2) + (uv & 15) * 16,
                    src + Int64((j0 + (uv >> 4)) * (D * 2) + (uv & 15) * 16),
                )
            ptx.cp_async_commit_group()
            if (p >> 4) == (warp & 3):
                for e_ in cutlass.range(lane, (15 - (p & 15)) * (SD // 2), 32):
                    ptx.st_shared_u32(
                        dst + ((p & 15) + 1) * (SD * 2) + e_ * 4, Int32(0)
                    )
        d_ = _mma128(Areg, Breg)
        if t4 == 0:
            r = 16 * warp + g
            ptx.st_shared_f32(ABs + r * 4, d_[0])
            ptx.st_shared_f32(ABs + (D + r) * 4, d_[1])
            ptx.st_shared_f32(ABs + (r + 8) * 4, d_[2])
            ptx.st_shared_f32(ABs + (D + r + 8) * 4, d_[3])
        if warp < ((p + 16) >> 4):
            j = 16 * warp + g
            A2 = _load_a(Ks + warp * (16 * SD * 2), lane)
            d2_ = _mma128(A2, Breg)
            if t4 == 0:
                ptx.st_shared_f32(KQs + (2 * j) * 4, d2_[0])
                ptx.st_shared_f32(KQs + (2 * j + 1) * 4, d2_[1])
                ptx.st_shared_f32(KQs + (2 * (j + 8)) * 4, d2_[2])
                ptx.st_shared_f32(KQs + (2 * (j + 8) + 1) * 4, d2_[3])
        cute.arch.sync_threads()
        if cutlass.const_expr(not SPAN):
            # the K tile is consumed: earlier blocks' X rows and the M rows of p's block take its place
            for i in cutlass.range_constexpr(2):
                u = tid + NTHR * i
                if u < xhi * 8:
                    ptx.cp_async_shared_global_16(
                        Xs + (u >> 3) * (XS * 2) + (u & 7) * 16, Xpool + Int64(u) * 16
                    )
            um = tid + mlo * 8
            if um < p * 8:
                ptx.cp_async_shared_global_16(
                    Ms + ((um >> 3) - mlo) * (SC * 2) + (um & 7) * 16,
                    Mpool + Int64(um) * 16,
                )
            ptx.cp_async_commit_group()

        # ---- epilogues: M row p, W row p, VKS row p, scaled QS
        prodp = ptx.ld_shared_f32(misc)
        betap = ptx.ld_shared_f32(bsm + p * 4)
        mrow = Ms + (p - mlo) * (SC * 2)
        if tid < CH:
            T_ = ptx.ld_shared_f32(Tsm + tid * 4)
            m_ = _sel(
                tid < p,
                F.bf16(F.mul(F.mul(ptx.ld_shared_f32(KQs + (2 * tid) * 4), T_), betap)),
                Int32(0),
            )
            w_ = _sel(
                tid <= p,
                F.bf16(
                    F.mul(F.mul(ptx.ld_shared_f32(KQs + (2 * tid + 1) * 4), T_), scale)
                ),
                Int32(0),
            )
            ptx.st_shared_u16(mrow + tid * 2, m_)
            ptx.st_global_u16(Mpool + Int64(p * CH + tid) * 2, m_)
            ptx.st_shared_u16(wrow + tid * 2, w_)
        if tid >= CH and tid < SC:
            ptx.st_shared_u16(wrow + tid * 2, Int32(0))
        if tid >= D:
            vv = tid - D
            ks_ = F.mul(ptx.ld_shared_f32(ABs + vv * 4), prodp)
            x_ = F.bf16(
                F.sub(
                    F.widen_bits(ptx.ld_shared_u16(vrow + vv * 2)),
                    F.widen_bits(F.bf16(ks_)),
                )
            )
            ptx.st_shared_u16(Vs + p * (SD * 2) + vv * 2, x_)
            ptx.st_global_u16(Vpool + Int64(p * D + vv) * 2, x_)
            ptx.st_shared_f32(
                ABs + (D + vv) * 4,
                F.mul(F.mul(ptx.ld_shared_f32(ABs + (D + vv) * 4), prodp), scale),
            )
        if cutlass.const_expr(SPAN):
            ptx.cp_async_wait_group_1()
        else:
            ptx.cp_async_wait_all()
        cute.arch.sync_threads()

        # ---- row p of the blocked unit-lower-triangular inverse (warp 0): 8x8, then 16 / 32 / 64
        if warp == 0:
            mbase = Ms - mlo * (SC * 2)
            b8 = p & ~7
            r8 = lane & 7
            ri = b8 + r8
            row = [
                _sel(
                    _i(ri <= p) & _i(Int32(i) < r8) != 0,
                    F.widen_bits(ptx.ld_shared_u16(mbase + (ri * SC + b8 + i) * 2)),
                    Z,
                )
                for i in range(8)
            ]
            row = [_sel(r8 == i, Float32(1.0), row[i]) for i in range(8)]
            for s_ in cutlass.range_constexpr(7):
                rs = F.neg(row[s_])
                for i in cutlass.range_constexpr(s_):
                    sv = cute.arch.shuffle_sync(row[i], s_, mask_and_clamp=0x181F)
                    row[i] = _sel(r8 > s_, F.fma(rs, sv, row[i]), row[i])
                row[s_] = _sel(r8 > s_, rs, row[s_])
            if lane == (p & 7):
                for i in cutlass.range_constexpr(8):
                    if i <= r8:
                        ptx.st_shared_u16(xrow + (b8 + i) * 2, F.bf16(row[i]))
            cute.arch.sync_warp()
            if (p & 15) >= 8:
                b16 = p & ~15
                r0 = b16 + 8 + 2 * t4
                a0 = _sel(
                    g == 0, ptx.ld_shared_u32(xrow + (b16 + 8 + 2 * t4) * 2), Int32(0)
                )
                b0 = _pair(
                    _sel(
                        r0 <= p,
                        ptx.ld_shared_u16(mbase + (r0 * SC + b16 + g) * 2),
                        Int32(0),
                    ),
                    _sel(
                        r0 + 1 <= p,
                        ptx.ld_shared_u16(mbase + ((r0 + 1) * SC + b16 + g) * 2),
                        Int32(0),
                    ),
                )
                dd = ptx.mma_m16n8k8_bf16((Z, Z, Z, Z), a0, Int32(0), b0)
                a0 = _sel(g == 0, F.bf16x2(F.sub(Z, dd[0]), F.sub(Z, dd[1])), Int32(0))
                b0 = _pair(
                    ptx.ld_shared_u16(Xs + ((b16 + 2 * t4) * XS + b16 + g) * 2),
                    ptx.ld_shared_u16(Xs + ((b16 + 2 * t4 + 1) * XS + b16 + g) * 2),
                )
                ee = ptx.mma_m16n8k8_bf16((Z, Z, Z, Z), a0, Int32(0), b0)
                if g == 0:
                    ptx.st_shared_u32(xrow + (b16 + 2 * t4) * 2, F.bf16x2(ee[0], ee[1]))
                cute.arch.sync_warp()
            if (p & 31) >= 16:
                b32 = p & ~31
                db = b32 + 16
                a0 = _sel(g == 0, ptx.ld_shared_u32(xrow + (db + 2 * t4) * 2), Int32(0))
                a2 = _sel(
                    g == 0, ptx.ld_shared_u32(xrow + (db + 8 + 2 * t4) * 2), Int32(0)
                )
                dc = []
                for nt in cutlass.range_constexpr(2):
                    col = b32 + 8 * nt + g
                    bb = []
                    for hh in cutlass.range_constexpr(2):
                        r0 = db + 8 * hh + 2 * t4
                        bb.append(
                            _pair(
                                _sel(
                                    r0 <= p,
                                    ptx.ld_shared_u16(mbase + (r0 * SC + col) * 2),
                                    Int32(0),
                                ),
                                _sel(
                                    r0 + 1 <= p,
                                    ptx.ld_shared_u16(
                                        mbase + ((r0 + 1) * SC + col) * 2
                                    ),
                                    Int32(0),
                                ),
                            )
                        )
                    dd = ptx.mma_m16n8k16_bf16(
                        (Z, Z, Z, Z), (a0, Int32(0), a2, Int32(0)), bb[0], bb[1]
                    )
                    dc.append(F.bf16x2(F.neg(dd[0]), F.neg(dd[1])))
                a0 = _sel(g == 0, dc[0], Int32(0))
                a2 = _sel(g == 0, dc[1], Int32(0))
                for nt in cutlass.range_constexpr(2):
                    col = b32 + 8 * nt + g
                    bb = []
                    for hh in cutlass.range_constexpr(2):
                        r0 = b32 + 8 * hh + 2 * t4
                        bb.append(
                            _pair(
                                ptx.ld_shared_u16(Xs + (r0 * XS + col) * 2),
                                ptx.ld_shared_u16(Xs + ((r0 + 1) * XS + col) * 2),
                            )
                        )
                    ee = ptx.mma_m16n8k16_bf16(
                        (Z, Z, Z, Z), (a0, Int32(0), a2, Int32(0)), bb[0], bb[1]
                    )
                    if g == 0:
                        ptx.st_shared_u32(
                            xrow + (b32 + 8 * nt + 2 * t4) * 2, F.bf16x2(ee[0], ee[1])
                        )
                cute.arch.sync_warp()
            if p >= 32:
                aa = [
                    _sel(
                        g == 0,
                        ptx.ld_shared_u32(xrow + (32 + 8 * x + 2 * t4) * 2),
                        Int32(0),
                    )
                    for x in range(4)
                ]
                dc = []
                for nt in cutlass.range_constexpr(4):
                    col = 8 * nt + g
                    dd = (Z, Z, Z, Z)
                    for s_ in cutlass.range_constexpr(2):
                        bb = []
                        for hh in cutlass.range_constexpr(2):
                            r0 = 32 + 16 * s_ + 8 * hh + 2 * t4
                            bb.append(
                                _pair(
                                    _sel(
                                        r0 <= p,
                                        ptx.ld_shared_u16(mbase + (r0 * SC + col) * 2),
                                        Int32(0),
                                    ),
                                    _sel(
                                        r0 + 1 <= p,
                                        ptx.ld_shared_u16(
                                            mbase + ((r0 + 1) * SC + col) * 2
                                        ),
                                        Int32(0),
                                    ),
                                )
                            )
                        dd = ptx.mma_m16n8k16_bf16(
                            dd,
                            (aa[2 * s_], Int32(0), aa[2 * s_ + 1], Int32(0)),
                            bb[0],
                            bb[1],
                        )
                    dc.append(F.bf16x2(F.neg(dd[0]), F.neg(dd[1])))
                aa = [_sel(g == 0, dc[x], Int32(0)) for x in range(4)]
                for nt in cutlass.range_constexpr(4):
                    col = 8 * nt + g
                    ee = (Z, Z, Z, Z)
                    for s_ in cutlass.range_constexpr(2):
                        bb = []
                        for hh in cutlass.range_constexpr(2):
                            r0 = 16 * s_ + 8 * hh + 2 * t4
                            bb.append(
                                _pair(
                                    ptx.ld_shared_u16(Xs + (r0 * XS + col) * 2),
                                    ptx.ld_shared_u16(Xs + ((r0 + 1) * XS + col) * 2),
                                )
                            )
                        ee = ptx.mma_m16n8k16_bf16(
                            ee,
                            (aa[2 * s_], Int32(0), aa[2 * s_ + 1], Int32(0)),
                            bb[0],
                            bb[1],
                        )
                    if g == 0:
                        ptx.st_shared_u32(
                            xrow + (8 * nt + 2 * t4) * 2, F.bf16x2(ee[0], ee[1])
                        )
                cute.arch.sync_warp()
            # A_inv row p = bf16(f32(X[p][j]) * beta[j]); X row p to the pool
            for c in cutlass.range_constexpr(2):
                jx = lane + 32 * c
                xv = ptx.ld_shared_u16(xrow + jx * 2)
                ptx.st_shared_u16(
                    ainv + jx * 2,
                    _sel(
                        jx <= p,
                        F.bf16(
                            F.mul(F.widen_bits(xv), ptx.ld_shared_f32(bsm + jx * 4))
                        ),
                        Int32(0),
                    ),
                )
                ptx.st_global_u16(Xpool + Int64(p * CH + jx) * 2, xv)
                if cutlass.const_expr(SPAN):
                    if p < CH - 1:
                        ptx.st_shared_u16(Xs + (p * XS + jx) * 2, xv)
            if lane < SC - CH:
                ptx.st_shared_u16(ainv + (CH + lane) * 2, Int32(0))
        cute.arch.sync_threads()

        # ---- GEMM 5: NV row p = sum_i VKS[i] * A_inv[p][i]
        nks = (p >> 4) + 1
        pa = _at_addr(Vs, 16 * warp, lane)
        e0 = Z
        e1 = Z
        e2 = Z
        e3 = Z
        for js in cutlass.range_constexpr(4):
            if js < nks:
                ar = ptx.ldmatrix_x4_trans(pa + js * (16 * SD * 2))
                b0 = _sel(
                    g == 0, ptx.ld_shared_u32(ainv + (16 * js + 2 * t4) * 2), Int32(0)
                )
                b1 = _sel(
                    g == 0,
                    ptx.ld_shared_u32(ainv + (16 * js + 8 + 2 * t4) * 2),
                    Int32(0),
                )
                er = ptx.mma_m16n8k16_bf16((e0, e1, e2, e3), ar, b0, b1)
                e0 = er[0]
                e1 = er[1]
                e2 = er[2]
                e3 = er[3]
        if t4 == 0:
            ptx.st_shared_f32(nvs + (16 * warp + g) * 4, e0)
            ptx.st_shared_f32(nvs + (16 * warp + g + 8) * 4, e2)
        cute.arch.sync_threads()
        if tid < D:
            x_ = F.bf16(ptx.ld_shared_f32(nvs + tid * 4))
            ptx.st_shared_u16(Ns + p * (SD * 2) + tid * 2, x_)
            ptx.st_global_u16(Npool + Int64(p * D + tid) * 2, x_)
        cute.arch.sync_threads()

        # ---- GEMM 6: O row p = scaled QS + sum_j NV_bf16[j] * W[p][j]
        if hout != 0:
            pn = _at_addr(Ns, 16 * warp, lane)
            o0 = _sel(t4 == 0, ptx.ld_shared_f32(ABs + (D + 16 * warp + g) * 4), Z)
            o1 = Z
            o2 = _sel(t4 == 0, ptx.ld_shared_f32(ABs + (D + 16 * warp + g + 8) * 4), Z)
            o3 = Z
            for js in cutlass.range_constexpr(4):
                if js < nks:
                    ar = ptx.ldmatrix_x4_trans(pn + js * (16 * SD * 2))
                    b0 = _sel(
                        g == 0,
                        ptx.ld_shared_u32(wrow + (16 * js + 2 * t4) * 2),
                        Int32(0),
                    )
                    b1 = _sel(
                        g == 0,
                        ptx.ld_shared_u32(wrow + (16 * js + 8 + 2 * t4) * 2),
                        Int32(0),
                    )
                    er = ptx.mma_m16n8k16_bf16((o0, o1, o2, o3), ar, b0, b1)
                    o0 = er[0]
                    o1 = er[1]
                    o2 = er[2]
                    o3 = er[3]
            if t4 == 0:
                oa = (
                    out_a + ((bt * Int64(HV) + Int64(h)) * D + Int64(16 * warp + g)) * 2
                )
                ptx.st_global_u16(oa, F.bf16(o0))
                ptx.st_global_u16(oa + 16, F.bf16(o2))
        last = _i(it + 1 == ntok)
        if p + 1 < CH:
            if last != 0 and tid == 0:
                ptx.st_global_s32(cnt_cell, p + 1)
            p = p + 1
            fresh = Int32(0)
        else:
            # ---- chunk completion: NV refolded from VKS and A_inv, then S' = S_decayed + decayV^T K
            cute.arch.sync_threads()
            AV = []
            for js in cutlass.range_constexpr(4):
                AV += ptx.ldmatrix_x4_trans(pa + js * (16 * SD * 2))
            cs63 = ptx.ld_shared_f32(cssm + (CH - 1) * 4)
            if tid < CH:
                ptx.st_shared_f32(
                    Tsm + tid * 4,
                    F.ex2(F.add(cs63, F.neg(ptx.ld_shared_f32(cssm + tid * 4)))),
                )
            if warp == 1:
                gg = F.lg2_approx(F.add(Float32(1.0), Float32(1e-10)))
                gs0, gs1 = _gate_scan(gg, gg, lane)
                if lane == 31:
                    ptx.st_shared_f32(misc + 4, F.ex2(gs1))
                    ptx.st_shared_f32(misc + 8, F.ex2(cs63))
            cute.arch.sync_threads()
            if cutlass.const_expr(SPAN):
                blk_hi = Vs
                Kb = Ks
            else:
                blk_hi = Ks
                Kb = Ns
            blk = _sel(warp < 4, Ss, blk_hi) + (warp & 3) * (16 * FS * 4)
            Srow = S32 + Int64(warp) * (16 * D * 4)
            if warp < 4:
                for i in cutlass.range_constexpr(8):
                    uc = lane + 32 * i
                    ptx.cp_async_shared_global_16(
                        blk + (uc >> 4) * (FS * 4) + (uc & 15) * 16,
                        Srow + Int64((uc >> 4) * (D * 4) + (uc & 15) * 16),
                    )
                ptx.cp_async_commit_group()
            As = Ns
            for i in cutlass.range_constexpr(CH * CH // NTHR):
                e_ = tid + NTHR * i
                jr = e_ >> 6
                ic = e_ & 63
                xv = _sel(
                    jr == CH - 1,
                    ptx.ld_shared_u16(xrow + ic * 2),
                    ptx.ld_shared_u16(Xs + (jr * XS + ic) * 2),
                )
                ptx.st_shared_u16(
                    As + (jr * SC + ic) * 2,
                    _sel(
                        ic <= jr,
                        F.bf16(
                            F.mul(F.widen_bits(xv), ptx.ld_shared_f32(bsm + ic * 4))
                        ),
                        Int32(0),
                    ),
                )
            cute.arch.sync_threads()
            if warp >= 4:
                for i in cutlass.range_constexpr(8):
                    ud = lane + 32 * i
                    ptx.cp_async_shared_global_16(
                        blk + (ud >> 4) * (FS * 4) + (ud & 15) * 16,
                        Srow + Int64((ud >> 4) * (D * 4) + (ud & 15) * 16),
                    )
                ptx.cp_async_commit_group()
            ADV = [None] * 16
            for nt in cutlass.range_constexpr(8):
                pr = (
                    As
                    + (
                        (8 * nt + (lane & 7)) * SC
                        + 8 * ((lane >> 3) & 1)
                        + 16 * (lane >> 4)
                    )
                    * 2
                )
                bb = list(ptx.ldmatrix_x4(pr)) + list(ptx.ldmatrix_x4(pr + 64))
                dd = (Z, Z, Z, Z)
                for js in cutlass.range_constexpr(4):
                    dd = ptx.mma_m16n8k16_bf16(
                        dd, AV[4 * js : 4 * js + 4], bb[2 * js], bb[2 * js + 1]
                    )
                t0 = ptx.ld_shared_f32(Tsm + (8 * nt + 2 * t4) * 4)
                t1 = ptx.ld_shared_f32(Tsm + (8 * nt + 2 * t4 + 1) * 4)
                ADV[4 * (nt >> 1) + 2 * (nt & 1)] = F.bf16x2(
                    F.mul(dd[0], t0), F.mul(dd[1], t1)
                )
                ADV[4 * (nt >> 1) + 2 * (nt & 1) + 1] = F.bf16x2(
                    F.mul(dd[2], t0), F.mul(dd[3], t1)
                )
            cute.arch.sync_threads()
            if cutlass.const_expr(not SPAN):
                for i in cutlass.range_constexpr(4):
                    u = tid + NTHR * i
                    if u < (CH - 1) * 16:
                        ptx.cp_async_shared_global_16(
                            Ns + (u >> 4) * (SD * 2) + (u & 15) * 16,
                            Kpool + Int64(u >> 4) * krow + Int64((u & 15) * 16),
                        )
                ptx.cp_async_commit_group()
                if tid < 16:
                    ptx.st_shared_v4_u32(
                        Ns + (CH - 1) * (SD * 2) + 16 * tid,
                        *ptx.ld_shared_v4_u32(knrow + 16 * tid),
                    )
            ptx.cp_async_wait_all()
            cute.arch.sync_threads()
            cpt = ptx.ld_shared_f32(misc + 8)
            c2 = ptx.ld_shared_f32(misc + 4)
            for hf in cutlass.range_constexpr(2):
                for kq in cutlass.range_constexpr(8):
                    kg = 8 * hf + kq
                    kc = 8 * kq + 2 * t4
                    plo = blk + (g * FS + kc) * 4
                    phi = blk + ((g + 8) * FS + kc) * 4
                    lo = ptx.ld_shared_v2_f32(plo)
                    hi = ptx.ld_shared_v2_f32(phi)
                    dd = (
                        F.mul(lo[0], cpt),
                        F.mul(lo[1], cpt),
                        F.mul(hi[0], cpt),
                        F.mul(hi[1], cpt),
                    )
                    pb = Kb + (8 * kg + ((lane & 7) + 8 * ((lane >> 3) & 1)) * SD) * 2
                    bb = []
                    for js in cutlass.range_constexpr(4):
                        bb += ptx.ldmatrix_x2_trans(pb + js * (16 * SD * 2))
                    for js in cutlass.range_constexpr(4):
                        dd = ptx.mma_m16n8k16_bf16(
                            dd, ADV[4 * js : 4 * js + 4], bb[2 * js], bb[2 * js + 1]
                        )
                    ptx.st_shared_v2_f32(
                        plo, F.add(F.mul(dd[0], c2), Z), F.add(F.mul(dd[1], c2), Z)
                    )
                    ptx.st_shared_v2_f32(
                        phi, F.add(F.mul(dd[2], c2), Z), F.add(F.mul(dd[3], c2), Z)
                    )
                cute.arch.sync_warp()
                for i in cutlass.range_constexpr(8):
                    u = lane + 32 * i
                    ptx.st_global_v4_u32(
                        S32
                        + Int64(
                            ((16 * warp + (u >> 4)) * D + 64 * hf + (u & 15) * 4) * 4
                        ),
                        *ptx.ld_shared_v4_u32(blk + ((u >> 4) * FS + (u & 15) * 4) * 4),
                    )
                for i in cutlass.range_constexpr(4):
                    u = lane + 32 * i
                    fa = blk + ((u >> 3) * FS + (u & 7) * 8) * 4
                    xf = ptx.ld_shared_v4_f32(fa)
                    yf = ptx.ld_shared_v4_f32(fa + 16)
                    ptx.st_global_v4_u32(
                        S16
                        + Int64(
                            ((16 * warp + (u >> 3)) * D + 64 * hf + (u & 7) * 8) * 2
                        ),
                        F.bf16x2(xf[0], xf[1]),
                        F.bf16x2(xf[2], xf[3]),
                        F.bf16x2(yf[0], yf[1]),
                        F.bf16x2(yf[2], yf[3]),
                    )
                if cutlass.const_expr(hf == 0):
                    cute.arch.sync_warp()
                    for i in cutlass.range_constexpr(8):
                        u = lane + 32 * i
                        ptx.cp_async_shared_global_16(
                            blk + (u >> 4) * (FS * 4) + (u & 15) * 16,
                            Srow + Int64((u >> 4) * (D * 4) + 64 * 4 + (u & 15) * 16),
                        )
                    ptx.cp_async_commit_group()
                    ptx.cp_async_wait_all()
                    cute.arch.sync_warp()
            if last != 0:
                if tid == 0:
                    ptx.st_global_s32(cnt_cell, Int32(0))
            else:
                # the next chunk starts from the bf16 copy just written
                cute.arch.sync_threads()
            p = Int32(0)
            stale = Int32(0)
            fresh = Int32(1)
        it = it + 1


@cute.kernel
def _stash_kernel(
    k: cute.Tensor,
    v: cute.Tensor,
    gl: cute.Tensor,
    gb: cute.Tensor,
    idx: cute.Tensor,
    starts: cute.Tensor,
    ends: cute.Tensor,
    state: cute.Tensor,
    cnt: cute.Tensor,
    hk: cute.Tensor,
    hv: cute.Tensor,
    hg: cute.Tensor,
    hb: cute.Tensor,
):
    """One CTA per (sequence, open row): a prefill's open tail rows are kept next to their slot."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    HQ = Int32(k.shape[1])
    HV = Int32(v.shape[1])
    i = bid // (CH - 1)
    j = bid % (CH - 1)
    slot = ptx.ld_global_s32(idx.iterator.toint() + Int64(i) * 4)
    ptx.exit_if(_i(slot < 0) | _i(slot >= Int32(state.shape[0])))
    start = ptx.ld_global_s32(starts.iterator.toint() + Int64(i) * 4)
    end = ptx.ld_global_s32(ends.iterator.toint() + Int64(i) * 4)
    n = end - start
    ptx.exit_if(_i(start < 0) | _i(end < start) | _i(end > Int32(k.shape[0])))
    if j == 0:
        mark = _sel(n > 0, Int32(PENDING), Int32(STALE))
        for h in cutlass.range(tid, HV, NTHR):
            ptx.st_global_s32(
                cnt.iterator.toint() + (Int64(slot) * Int64(HV) + Int64(h)) * 4, mark
            )
    ptx.exit_if(_i(j >= n))
    src = Int64(start) + Int64(j)
    dst = Int64(slot) * CH + Int64(j)
    ks = k.iterator.toint() + src * Int64(HQ) * (D * 2)
    kd = hk.iterator.toint() + dst * Int64(HQ) * (D * 2)
    for u in cutlass.range(tid, HQ * 16, NTHR):
        ptx.st_global_v4_u32(
            kd + Int64(u) * 16, *ptx.ld_global_v4_u32(ks + Int64(u) * 16)
        )
    vs = v.iterator.toint() + src * Int64(HV) * (D * 2)
    vd = hv.iterator.toint() + dst * Int64(HV) * (D * 2)
    for u in cutlass.range(tid, HV * 16, NTHR):
        ptx.st_global_v4_u32(
            vd + Int64(u) * 16, *ptx.ld_global_v4_u32(vs + Int64(u) * 16)
        )
    for h in cutlass.range(tid, HV, NTHR):
        o_s = (src * Int64(HV) + Int64(h)) * 4
        o_d = (dst * Int64(HV) + Int64(h)) * 4
        ptx.st_global_f32(
            hg.iterator.toint() + o_d, ptx.ld_global_f32(gl.iterator.toint() + o_s)
        )
        ptx.st_global_f32(
            hb.iterator.toint() + o_d, ptx.ld_global_f32(gb.iterator.toint() + o_s)
        )


@cute.jit
def _launch_step(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gl: cute.Tensor,
    gb: cute.Tensor,
    idx: cute.Tensor,
    starts: cute.Tensor,
    ends: cute.Tensor,
    prefix: cute.Tensor,
    out: cute.Tensor,
    state: cute.Tensor,
    state16: cute.Tensor,
    cnt: cute.Tensor,
    ring_l: cute.Tensor,
    ring_b: cute.Tensor,
    kn: cute.Tensor,
    mc: cute.Tensor,
    xc: cute.Tensor,
    vc: cute.Tensor,
    nc: cute.Tensor,
    scale: Float32,
    SPAN: cutlass.Constexpr[bool],
    stream,
):
    _step_kernel(
        q, k, v, gl, gb, idx, starts, ends, prefix, out, state, state16, cnt, ring_l,
        ring_b, kn, mc, xc, vc, nc, scale, SPAN,
    ).launch(
        grid=(idx.shape[0] * v.shape[1], 1, 1),
        block=(NTHR, 1, 1),
        stream=stream,
        min_blocks_per_mp=2 if SPAN else MINB,
        preferred_smem_carveout=100,
    )  # fmt: skip


@cute.jit
def _launch_stash(
    k: cute.Tensor,
    v: cute.Tensor,
    gl: cute.Tensor,
    gb: cute.Tensor,
    idx: cute.Tensor,
    starts: cute.Tensor,
    ends: cute.Tensor,
    state: cute.Tensor,
    cnt: cute.Tensor,
    hk: cute.Tensor,
    hv: cute.Tensor,
    hg: cute.Tensor,
    hb: cute.Tensor,
    stream,
):
    _stash_kernel(k, v, gl, gb, idx, starts, ends, state, cnt, hk, hv, hg, hb).launch(
        grid=(idx.shape[0] * (CH - 1), 1, 1), block=(NTHR, 1, 1), stream=stream
    )


def _fake(dtype, ndim: int, align: int):
    return cute.runtime.make_fake_compact_tensor(
        dtype,
        tuple(cute.sym_int(64) for _ in range(ndim)),
        stride_order=tuple(reversed(range(ndim))),
        assumed_align=align,
    )


@functools.cache
def _compiled(kind: str, target_key: tuple):
    """``kind`` is ``step``, ``span`` or ``stash``; one object per device architecture."""
    device = torch.device("cuda", target_key[0])
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    options = gdn_compile_options(device, cute.EnableTVMFFI(True))
    i32 = lambda: _fake(Int32, 1, 4)  # noqa: E731
    row = lambda: _fake(BFloat16, 3, 16)  # noqa: E731
    gate = lambda: _fake(Float32, 2, 4)  # noqa: E731

    if kind == "stash":

        def compile_fn():
            return cute.compile[options](
                _launch_stash, row(), row(), gate(), gate(), i32(), i32(), i32(),
                _fake(Float32, 4, 16), _fake(Int32, 2, 4), row(), row(), gate(), gate(),
                stream,
            )  # fmt: skip

    else:

        def compile_fn():
            return cute.compile[options](
                _launch_step, row(), row(), row(), gate(), gate(), i32(), i32(), i32(),
                i32(), row(), _fake(Float32, 4, 16), _fake(BFloat16, 4, 16),
                _fake(Int32, 2, 4), _fake(Float32, 3, 4), _fake(Float32, 3, 4),
                _fake(BFloat16, 4, 16), _fake(BFloat16, 4, 16), _fake(BFloat16, 4, 16),
                _fake(BFloat16, 4, 16), _fake(BFloat16, 4, 16), Float32(1.0),
                kind == "span", stream,
            )  # fmt: skip

    name = jit.sanitize_symbol_name(f"gdn_bi_{kind}_{target_arch(target_key)}")
    # the module directory is named after the current device's architecture
    with torch.cuda.device(device):
        return jit.build_and_load(MODULE, name, compile_fn)


_KEYS: dict = {}


def _kernel(kind: str, device: torch.device):
    key = _KEYS.get(device)
    if key is None:
        key = gdn_device_target(device).compile_key
        # the first use of a device loads the three kernels and launches each once, as the one nvcc module did
        for other in ("step", "span", "stash"):
            _compiled(other, key)
        if not _first_launches(device, key):
            # inside a graph capture: the next call outside one launches them
            return _compiled(kind, key)
        _KEYS[device] = key
    return _compiled(kind, key)


def _first_launches(device: torch.device, key: tuple) -> bool:
    """One launch of each kernel on a slot that does not exist (its CTAs end at once): a kernel's first launch waits
    for the work queued on its stream, so it happens here rather than at a later call. Not inside a graph capture."""
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return False
        # without room for the dummy tensors the kernels launch first at their first call instead
        with contextlib.suppress(torch.cuda.OutOfMemoryError):
            _launch_on_no_slot(device, key)
    return True


def _launch_on_no_slot(device: torch.device, key: tuple) -> None:
    def z(*shape, dtype=torch.bfloat16):
        return torch.zeros(shape, dtype=dtype, device=device)

    f32, i32 = torch.float32, torch.int32
    row, gate, zero = z(1, 1, D), z(1, 1, dtype=f32), z(1, dtype=i32)
    none = torch.full((1,), -1, dtype=i32, device=device)
    state, cnt = z(1, 1, D, D, dtype=f32), z(1, 1, dtype=i32)
    ring = z(1, 1, CH, dtype=f32)
    side = (z(1, 1, D, D), cnt, ring, ring, z(1, CH, 1, D), z(1, 1, CH, CH), z(1, 1, CH, CH), z(1, 1, CH, D),
            z(1, 1, CH, D), 1.0)  # fmt: skip
    _compiled("step", key)(
        row, row, row, gate, gate, none, none, none, none, z(1, 1, D), state, *side
    )
    _compiled("span", key)(
        row, row, row, gate, gate, none, zero, zero, zero, z(0, 1, D), state, *side
    )
    hist = z(CH, 1, D)
    _compiled("stash", key)(
        row, row, gate, gate, none, zero, zero, state, cnt, hist, hist,
        z(CH, 1, dtype=f32), z(CH, 1, dtype=f32),
    )  # fmt: skip


def _call(fn, device: torch.device, *args) -> None:
    try:
        if device.index is None or device.index == torch.cuda.current_device():
            fn(*args)
        else:
            with torch.cuda.device(device):
                fn(*args)
    except ValueError as e:
        raise RuntimeError(str(e)) from e


def _refuse(what: str):
    raise RuntimeError(f"the gdn batch-invariant step launch: {what}")


def _check_rows(k, v, g, beta) -> tuple:
    if k.ndim != 3 or v.ndim != 3 or k.shape[2] != D or v.shape[2] != D:
        _refuse("head dim must be 128")
    T, HQ, HV = k.shape[0], k.shape[1], v.shape[1]
    if HQ <= 0 or HV <= 0 or HV % HQ:
        _refuse("the v-head count must be a multiple of the q-head count")
    if v.shape[0] != T or g.shape != (T, HV) or beta.shape != (T, HV):
        _refuse("k, v, g and beta take one row per token")
    for t in (k, v, g, beta):
        if not t.is_contiguous() or t.device != k.device:
            _refuse("inputs must be contiguous and on one device")
    return T, HQ, HV


def _check_step(q, k, v, g, beta, out, state, side, span: bool, scale) -> None:
    """The sizes the kernel indexes by: what the nvcc binding checked before launching."""
    if not isinstance(scale, (int, float)):
        raise TypeError("scale must be a Python number")
    T, _, HV = _check_rows(k, v, g, beta)
    if q.shape != k.shape or not q.is_contiguous():
        _refuse("q and k take the same contiguous shape")
    if out.shape != v.shape and not (span and out.ndim == 3 and out.shape[0] == 0):
        _refuse("the output takes v's shape")
    if not out.is_contiguous() or not state.is_contiguous():
        _refuse("the output and the pool must be contiguous")
    if state.ndim != 4 or state.shape[1:] != (HV, D, D):
        _refuse("the pool is [slots, v heads, 128, 128]")
    state_bf16, cnt, ring_l, ring_b, kn, m_rows, x_rows, vks_rows, nv_rows = side
    cap = cnt.shape[0] if cnt.ndim == 2 else -1
    if (
        cap < 0
        or state.shape[0] > cap
        or cnt.shape != (cap, HV)
        or state_bf16.shape != (cap, HV, D, D)
        or ring_l.shape != (cap, HV, CH)
        or ring_b.shape != (cap, HV, CH)
        or kn.shape != (cap, CH, HV, D)
        or m_rows.shape != (cap, HV, CH, CH)
        or x_rows.shape != (cap, HV, CH, CH)
        or vks_rows.shape != (cap, HV, CH, D)
        or nv_rows.shape != (cap, HV, CH, D)
    ):
        _refuse("the side buffers do not hold the pool's slots")
    for t in (q, out, state, *side):
        if t.device != k.device or not t.is_contiguous():
            _refuse("every tensor must be contiguous and on the inputs' device")


class StepModule:
    """The class's three launches. ``step`` / ``span`` / ``stash`` launch as they are: :class:`.pool.GdnPool` calls
    them with side buffers it sized for the pool's storage (``get_pool`` drops state kept for a storage that moved and
    refuses a pool longer than the state it holds) and tensors the public entry has checked. The entries under the
    nvcc module's names check what that module's binding checked before launching."""

    @staticmethod
    def load(device: torch.device) -> None:
        """The three kernels of ``device``, loaded and launched once."""
        _kernel("step", device)

    @staticmethod
    def step(q, k, v, g, beta, slots, out, state, *side_and_scale) -> None:
        _call(
            _kernel("step", q.device), q.device, q, k, v, g, beta, slots, slots, slots,
            slots, out, state, *side_and_scale,
        )  # fmt: skip

    @staticmethod
    def span(q, *rest) -> None:
        _call(_kernel("span", q.device), q.device, q, *rest)

    @staticmethod
    def stash(k, *rest) -> None:
        _call(_kernel("stash", k.device), k.device, k, *rest)

    @staticmethod
    def gdn_batch_invariant_decode_step(
        q, k, v, g, beta, slots, out, state, state_bf16, cnt, ring_l, ring_b, kn,
        m_rows, x_rows, vks_rows, nv_rows, scale,
    ) -> None:  # fmt: skip
        if q.ndim != 3 or slots.numel() != q.shape[0]:
            raise RuntimeError("a step takes one token per slot")
        _check_step(
            q, k, v, g, beta, out, state,
            (state_bf16, cnt, ring_l, ring_b, kn, m_rows, x_rows, vks_rows, nv_rows),
            False, scale,
        )  # fmt: skip
        StepModule.step(
            q, k, v, g, beta, slots, out, state, state_bf16, cnt, ring_l, ring_b, kn,
            m_rows, x_rows, vks_rows, nv_rows, float(scale),
        )  # fmt: skip

    @staticmethod
    def gdn_batch_invariant_decode_span(
        q, k, v, g, beta, slots, starts, ends, prefix, out, state, state_bf16, cnt,
        ring_l, ring_b, kn, m_rows, x_rows, vks_rows, nv_rows, scale,
    ) -> None:  # fmt: skip
        """Rows ``[starts[i], ends[i])`` of the inputs are appended to ``slots[i]`` (``prefix[i]`` tokens before
        them); an empty ``out`` only builds the slots' cached rows."""
        n = slots.numel()
        if starts.numel() != n or ends.numel() != n or prefix.numel() != n:
            raise RuntimeError("starts, ends and prefix take one entry per slot")
        _check_step(
            q, k, v, g, beta, out, state,
            (state_bf16, cnt, ring_l, ring_b, kn, m_rows, x_rows, vks_rows, nv_rows),
            True, scale,
        )  # fmt: skip
        StepModule.span(
            q, k, v, g, beta, slots, starts, ends, prefix, out, state, state_bf16, cnt,
            ring_l, ring_b, kn, m_rows, x_rows, vks_rows, nv_rows, float(scale),
        )  # fmt: skip

    @staticmethod
    def gdn_batch_invariant_stash(
        k,
        v,
        g,
        beta,
        slots,
        starts,
        ends,
        state,
        cnt,
        hist_k,
        hist_v,
        hist_g,
        hist_beta,
    ) -> None:
        """The raw rows ``[starts[i], ends[i])`` of a prefill's open tails are kept next to ``slots[i]``."""
        _, HQ, HV = _check_rows(k, v, g, beta)
        if state.ndim != 4 or cnt.ndim != 2:
            _refuse(
                "the pool is [slots, v heads, 128, 128] and the counts [slots, v heads]"
            )
        rows = cnt.shape[0] * CH
        if starts.numel() != slots.numel() or ends.numel() != slots.numel():
            _refuse("starts and ends take one entry per slot")
        if (
            state.shape[0] > cnt.shape[0]
            or state.shape[1] != HV
            or cnt.shape[1] != HV
            or hist_k.shape != (rows, HQ, D)
            or hist_v.shape != (rows, HV, D)
            or hist_g.shape != (rows, HV)
            or hist_beta.shape != (rows, HV)
        ):
            _refuse("the kept rows do not hold the pool's slots")
        for t in (state, cnt, hist_k, hist_v, hist_g, hist_beta):
            if t.device != k.device or not t.is_contiguous():
                _refuse("every tensor must be contiguous and on the inputs' device")
        StepModule.stash(
            k, v, g, beta, slots, starts, ends, state, cnt, hist_k, hist_v, hist_g,
            hist_beta,
        )  # fmt: skip
