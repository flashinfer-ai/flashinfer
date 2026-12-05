# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The decode step of ``kda.bf16.c16`` as a CuTe-DSL kernel: row ``p`` of the BT = 16 chunked prefill from the cached
rows of the open chunk, one launch per step, CTA = (sequence, head), 256 threads.

Every floating-point operation is pinned: the scalar chain through :class:`.cute_ext.KdaF32` (the shared
``add.rn`` / ``mul.rn`` / ``fma.rn`` plus ``sub.rn``, the approximate functions and the conversions), every tensor-core
product as ``mma.sync`` from registers in the prefill's operand order (:mod:`.ptx`). Nothing here is left to the
backend's contraction.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from ...gdn_kernels.device_target import gdn_device_target
from . import ptx
from .cute_ext import KdaF32 as F

D = 128
CH = 16
NTHR = 256
MINB = 4
SD = D + 8
FS = 68
STAMP = 8
LOG2_E = 1.4426950408889634

# shared-memory byte offsets
S_SM = 0
K_SM = S_SM + D * SD * 2
R_SM = K_SM + CH * SD * 2
U_SM = R_SM + CH * SD * 2
KD_ROW = U_SM + CH * SD * 2
QD_ROW = KD_ROW + SD * 2
L_SM = QD_ROW + SD * 2
A_INV = L_SM + CH * CH * 2
QK_ROW = A_INV + CH * 2
EG_SM = QK_ROW + CH * 2
SK_SM = EG_SM + D * 4
SQ_SM = SK_SM + D * 4
KF_ROW = SQ_SM + D * 4
MISC = KF_ROW + D * 4
SMEM_BYTES = MISC + 64
# the span kernel also stages the q / k / v / g rows of the current and the next token
TOK = SMEM_BYTES
TOK_BYTES = 4 * D * 2
SPAN_SMEM_BYTES = SMEM_BYTES + 2 * TOK_BYTES

_ZERO4 = (0.0, 0.0, 0.0, 0.0)


def _p(cond):
    return Int32(cutlass.select_(cond, Int32(1), Int32(0)))


def _sel(cond, a, b):
    return Int32(cutlass.select_(cond, Int32(a), Int32(b)))


def _self(cond, a, b):
    return Float32(cutlass.select_(cond, Float32(a), Float32(b)))


def _sel64(cond, a, b):
    return Int64(cutlass.select_(cond, Int64(a), Int64(b)))


def _next_count(c0, p):
    """The count word after a write: open rows in the low four bits, the bits above number the writes."""
    return ((((_sel(c0 < 0, 0, c0 >> 4)) + 1) & 0x7FFFFFF) << 4) | p


def _bf16_words(x, y):
    """Eight binary32 values (two loads of four) as four words of bf16 pairs."""
    return (
        F.bf16x2(x[0], x[1]),
        F.bf16x2(x[2], x[3]),
        F.bf16x2(y[0], y[1]),
        F.bf16x2(y[2], y[3]),
    )


def _stamp_diff(a, b):
    """Nonzero where the first ``STAMP`` words at ``a`` and at ``b`` differ: the test for a state the caller replaced."""
    cur = ptx.ldg(a, 4) + ptx.ldg(a + 16, 4)
    old = ptx.ldg(b, 4) + ptx.ldg(b + 16, 4)
    diff = cur[0] ^ old[0]
    for i in range(1, STAMP):
        diff = diff | (cur[i] ^ old[i])
    return diff


def _mma_bf16(d, a, b):
    return ptx.mma("bf16", d, a, b)


def _pair_mul(lhs, rhs):
    """``lhs @ rhs`` of two 16 x 16 fp16 tiles held as A-layout fragments."""
    b = [ptx.movmatrix(x) for x in rhs]
    return (
        ptx.mma("f16", _ZERO4, lhs, (b[0], b[1])),
        ptx.mma("f16", _ZERO4, lhs, (b[2], b[3])),
    )


def _pack_h(t):
    n0, n1 = t
    return (
        F.f16x2(n0[0], n0[1]),
        F.f16x2(n0[2], n0[3]),
        F.f16x2(n1[0], n1[1]),
        F.f16x2(n1[2], n1[3]),
    )


def _rnd_h(x):
    return F.widen_f16(F.f16x2(x, 0.0))


def _inv_update(inv, pw):
    """``inv += inv @ pw`` with ``inv`` rounded through fp16 first."""
    p = _pair_mul(_pack_h(inv), pw)
    return tuple(
        tuple(F.add(_rnd_h(inv[n][i]), p[n][i]) for i in range(4)) for n in range(2)
    )


class _Cta:
    """Addresses and thread coordinates of one (sequence, head) block."""

    @property
    def tid(self):
        return ptx.thread_id()

    @property
    def lane(self):
        return self.tid & 31

    @property
    def warp(self):
        return self.tid >> 5

    @property
    def g(self):
        return (self.tid & 31) >> 2

    @property
    def t4(self):
        return self.tid & 3

    def __init__(self, t, tid, bidx, sm, H, slot, row):
        self.t, self.H = t, H
        self.sm = sm
        h = bidx % H
        self.h = h
        self.bh = row * H + h
        sh = slot * H + h
        self.sh = sh
        at = ptx.At
        self.q, self.k, self.v, self.gt = (
            at(t[n], self.bh, D * 2) for n in ("q", "k", "v", "g")
        )
        self.bt = at(t["beta"], self.bh, 2)
        self.out = at(t["out"], self.bh, D * 2)
        self.a_log = at(t["a_log"], h, 4)
        self.dt_bias = at(t["dt_bias"], h, D * 4)
        self.S32 = at(t["state"], sh, D * D * 4)
        self.S16 = at(t["state16"], sh, D * D * 2)
        self.Kpool = at(t["Kc"], sh, CH * D * 2)
        self.Fpool = at(t["Kf"], sh, CH * D * 4)
        self.Rpool = at(t["Rc"], sh, CH * D * 2)
        self.Upool = at(t["Uc"], sh, CH * D * 2)
        self.Lpool = at(t["Lc"], sh, CH * CH * 2)
        self.Ppool = at(t["pref"], sh, D * 4)
        self.cnt = at(t["cnt"], sh, 4)
        self.stamp = at(t["stamp"], sh, STAMP * 4)


def _coords(c):
    tid = c.tid
    lane = tid & 31
    return tid, tid >> 5, lane, lane >> 2, lane & 3


def _dead_rows(out, tid):
    ptx.stg_u16(out + Int32(tid) * 2, 0x7FC0, _p(tid < D))


def _refresh_bf16(c):
    """The caller replaced the fp32 state: its bf16 copy (shared tile and pool) and the stamp."""
    tid = c.tid
    for it in range(D * D // 8 // (2 * NTHR)):
        e8 = [8 * (tid + (2 * it + i) * NTHR) for i in range(2)]
        # two 8-value pieces per round: their loads are issued before the first one is used
        xy = [
            (
                ptx.ldg_f(c.S32 + Int32(e) * 4, 4),
                ptx.ldg_f(c.S32 + Int32(e) * 4 + 16, 4),
            )
            for e in e8
        ]
        for e, (x, y) in zip(e8, xy, strict=True):
            w = _bf16_words(x, y)
            ptx.sts(c.sm + S_SM + ((e >> 7) * SD + (e & 127)) * 2, w)
            ptx.stg(c.S16 + Int32(e) * 2, w)
    lt = _p(tid < STAMP)
    ptx.stg_f(c.stamp + Int32(tid) * 4, [ptx.ldg_f(c.S32 + Int32(tid) * 4, 1, lt)], lt)


def _decay_rows(c, p, x, inv):
    """The decay operands of row ``p`` (lanes 0-7 of warp 0: k, lanes 8-15: q), four values at a time."""
    L, isq = c.lane & 7, _p(((c.lane >> 3) & 1) == 1)
    isk = 1 - isq
    more = isk & _p(p + 1 < CH)
    for n in range(4):
        d0 = 64 * (n >> 1) + 8 * L + 4 * (n & 1)
        e = ptx.lds_f(c.sm + EG_SM + d0 * 4, 4)
        y = [F.mul(x[4 * n + i], inv) for i in range(4)]
        kf = [F.mul(y[i], F.rcp(e[i])) for i in range(4)]
        dv = [
            F.bf16x2(F.mul(y[2 * i], e[2 * i]), F.mul(y[2 * i + 1], e[2 * i + 1]))
            for i in range(2)
        ]
        iv = [F.bf16x2(kf[2 * i], kf[2 * i + 1]) for i in range(2)]
        ptx.sts(c.sm + QD_ROW + d0 * 2, dv, isq)
        ptx.sts(c.sm + KD_ROW + d0 * 2, dv, isk)
        ptx.sts(c.sm + K_SM + (p * SD + d0) * 2, iv, isk)
        ptx.stg(c.Kpool + Int32(p * D + d0) * 2, iv, isk)
        ptx.sts_f(c.sm + KF_ROW + d0 * 4, kf, isk)
        ptx.stg_f(c.Fpool + Int32(p * D + d0) * 4, kf, more)


def _kk_qk_row(c, p):
    """KK and QK row ``p`` with the prefill's operand sides (warp 0): ``L`` row ``p``, causal QK row ``p``."""
    lane, g, t4 = c.lane, c.g, c.t4
    pa = _sel((lane & 15) == 0, KD_ROW, QD_ROW) + c.sm + 16 * (lane >> 4)
    pb = c.sm + K_SM + (((lane & 7) + 8 * (lane >> 4)) * SD + 8 * ((lane >> 3) & 1)) * 2
    n0, n1 = _ZERO4, _ZERO4
    for ks in range(8):
        a = ptx.ldsm_x4(pa + 32 * ks)
        b = ptx.ldsm_x4(pb + 32 * ks)
        n0 = _mma_bf16(n0, a, (b[0], b[1]))
        n1 = _mma_bf16(n1, a, (b[2], b[3]))
    beta = ptx.lds_f(c.sm + MISC)
    j0, j1 = 2 * t4, 8 + 2 * t4
    is0, is1 = _p(g == 0), _p(g == 1)
    l0 = F.bf16x2(
        F.mul(_self(j0 < p, n0[0], 0.0), beta),
        F.mul(_self(j0 + 1 < p, n0[1], 0.0), beta),
    )
    l1 = F.bf16x2(
        F.mul(_self(j1 < p, n1[0], 0.0), beta),
        F.mul(_self(j1 + 1 < p, n1[1], 0.0), beta),
    )
    ptx.sts(c.sm + L_SM + (p * CH + j0) * 2, [l0], is0)
    ptx.sts(c.sm + L_SM + (p * CH + j1) * 2, [l1], is0)
    ptx.stg(c.Lpool + Int32(p * CH + j0) * 2, [l0], is0)
    ptx.stg(c.Lpool + Int32(p * CH + j1) * 2, [l1], is0)
    ptx.sts(
        c.sm + QK_ROW + j0 * 2,
        [F.bf16x2(_self(j0 <= p, n0[0], 0.0), _self(j0 + 1 <= p, n0[1], 0.0))],
        is1,
    )
    ptx.sts(
        c.sm + QK_ROW + j1 * 2,
        [F.bf16x2(_self(j1 <= p, n1[0], 0.0), _self(j1 + 1 <= p, n1[1], 0.0))],
        is1,
    )


def _inverse_row(c, p):
    """Row ``p`` of the 16 x 16 inverse of ``I - L`` (warp 2), the prefill's fp16 pairwise products."""
    g, t4 = c.g, c.t4
    l = []
    for i in range(4):
        w = ptx.lds(c.sm + L_SM + ((g + 8 * (i & 1)) * CH + 8 * (i >> 1) + 2 * t4) * 2)
        l += [F.widen_lo(w), F.widen_hi(w)]
    e0 = _self(g == 2 * t4, 1.0, 0.0)
    e1 = _self(g == 2 * t4 + 1, 1.0, 0.0)
    dfr = (F.f16x2(l[0], l[1]), 0, 0, F.f16x2(l[6], l[7]))
    inv = (
        (F.sub(e0, l[0]), F.sub(e1, l[1]), Float32(0.0), Float32(0.0)),
        (F.sub(0.0, l[4]), F.sub(0.0, l[5]), F.sub(e0, l[6]), F.sub(e1, l[7])),
    )
    d2 = _pack_h(_pair_mul(dfr, dfr))
    inv = _inv_update(inv, d2)
    d4 = _pack_h(_pair_mul(d2, d2))
    inv = _inv_update(inv, d4)
    binv = (
        F.f16x2(inv[0][0], inv[0][1]),
        0,
        0,
        F.f16x2(inv[1][2], inv[1][3]),
    )
    a21 = (0, F.f16x2(l[2], l[3]), 0, 0)
    t1 = _pair_mul(binv, a21)
    t1n = (0, F.f16x2(F.sub(0.0, t1[0][2]), F.sub(0.0, t1[0][3])), 0, 0)
    x21 = _pair_mul(t1n, binv)
    lo = p < 8
    n0 = (inv[0][0], inv[0][1], x21[0][2], x21[0][3])
    mine = _p(g == (p & 7))
    ptx.sts(
        c.sm + A_INV + 4 * t4,
        [F.bf16x2(_self(lo, n0[0], n0[2]), _self(lo, n0[1], n0[3]))],
        mine,
    )
    ptx.sts(
        c.sm + A_INV + 16 + 4 * t4,
        [F.bf16x2(_self(lo, inv[1][0], inv[1][2]), _self(lo, inv[1][1], inv[1][3]))],
        mine,
    )


def _stage_half_state(c, hf):
    """One fp32 half of the 16 state rows of this warp into the room of the state tile."""
    blk = c.sm + S_SM + c.warp * (16 * FS * 4)
    srow = c.S32 + Int32(16 * c.warp) * (D * 4) + 64 * 4 * hf
    for i in range(8):
        u = c.lane + 32 * i
        ptx.cp_async16(
            blk + ((u >> 4) * FS + (u & 15) * 4) * 4,
            srow + Int32((u >> 4) * D + (u & 15) * 4) * 4,
        )
    ptx.cp_async_commit()


def _commit(c, a, then=None):
    """Chunk completion: ``S' = S * exp2(g_prefix[15]) + bf16(update) @ k_restore``; ``then`` runs after it."""
    tid, lane, g, t4, warp = c.tid, c.lane, c.g, c.t4, c.warp
    cute.arch.barrier()
    tid, warp, lane, g, t4 = _coords(c)
    n = CH * (D // 2) // NTHR
    # every load is issued before the first one is used
    kf = []
    for i in range(n):
        e2 = tid + i * NTHR
        j, dd = e2 >> 6, 2 * (e2 & 63)
        if i < n - 1:
            kf.append(ptx.ldg_f(c.Fpool + Int32(j * D + dd) * 4, 2))
        else:
            last = _p(j == CH - 1)
            x = ptx.lds_f(c.sm + KF_ROW + dd * 4, 2, last)
            y = ptx.ldg_f(c.Fpool + Int32(j * D + dd) * 4, 2, 1 - last)
            kf.append(tuple(_self(last == 1, x[m], y[m]) for m in range(2)))
    for i in range(n):
        e2 = tid + i * NTHR
        j, dd = e2 >> 6, 2 * (e2 & 63)
        eg = ptx.lds_f(c.sm + EG_SM + dd * 4, 2)
        ptx.sts(
            c.sm + K_SM + (j * SD + dd) * 2,
            [F.bf16x2(F.mul(kf[i][0], eg[0]), F.mul(kf[i][1], eg[1]))],
        )
    ptx.cp_async_wait_all()
    cute.arch.barrier()
    tid, warp, lane, g, t4 = _coords(c)
    blk = c.sm + S_SM + warp * (16 * FS * 4)
    brow = (lane & 7) + 8 * ((lane >> 3) & 1)
    for hf in range(2):
        tid, warp, lane, g, t4 = _coords(c)
        blk = c.sm + S_SM + warp * (16 * FS * 4)
        brow = (lane & 7) + 8 * ((lane >> 3) & 1)
        for kq in range(8):
            kc = 8 * kq + 2 * t4
            plo = blk + (g * FS + kc) * 4
            phi = blk + ((g + 8) * FS + kc) * 4
            lo, hi = ptx.lds_f(plo, 2), ptx.lds_f(phi, 2)
            eg = ptx.lds_f(c.sm + EG_SM + (64 * hf + kc) * 4, 2)
            dd = (
                F.mul(lo[0], eg[0]),
                F.mul(lo[1], eg[1]),
                F.mul(hi[0], eg[0]),
                F.mul(hi[1], eg[1]),
            )
            b = ptx.ldsm_x2t(c.sm + K_SM + (64 * hf + 8 * kq + brow * SD) * 2)
            dd = _mma_bf16(dd, (a[2], a[3], a[0], a[1]), (b[1], b[0]))
            ptx.sts_f(plo, dd[:2])
            ptx.sts_f(phi, dd[2:])
        ptx.sync_warp()
        for i in range(8):
            u = lane + 32 * i
            ptx.stg(
                c.S32 + Int32((16 * warp + (u >> 4)) * D + 64 * hf + (u & 15) * 4) * 4,
                ptx.lds(blk + ((u >> 4) * FS + (u & 15) * 4) * 4, 4),
            )
        for i in range(4):
            u = lane + 32 * i
            f = blk + ((u >> 3) * FS + (u & 7) * 8) * 4
            x, y = ptx.lds_f(f, 4), ptx.lds_f(f + 16, 4)
            ptx.stg(
                c.S16 + Int32((16 * warp + (u >> 3)) * D + 64 * hf + (u & 7) * 8) * 2,
                [
                    F.bf16x2(x[0], x[1]),
                    F.bf16x2(x[2], x[3]),
                    F.bf16x2(y[0], y[1]),
                    F.bf16x2(y[2], y[3]),
                ],
            )
        if hf == 0:
            ptx.sync_warp()
            tid = c.tid
            blk = c.sm + S_SM + (tid >> 5) * (16 * FS * 4)
            lt = _p(tid < STAMP)
            ptx.stg_f(c.stamp + Int32(tid) * 4, [ptx.lds_f(blk + tid * 4, 1, lt)], lt)
            _stage_half_state(c, 1)
            ptx.cp_async_wait_all()
            ptx.sync_warp()
    if then is not None:
        then()


def _state_tile(c, stride, on):
    """The bf16 state tile into shared memory, 16 bytes per copy."""
    for i in range(-(-D * 16 // stride)):
        u = c.tid + i * stride
        ptx.cp_async16(
            c.sm + S_SM + ((u >> 4) * SD + (u & 15) * 8) * 2,
            c.S16 + Int32(u) * 16,
            on & _p(u < D * 16),
        )
    ptx.cp_async_commit()


def _open_chunk(c):
    """The open-row count ``p`` and whether the caller replaced the state; the cached rows start loading."""
    tid, lane, sm = c.tid, c.lane, c.sm
    lraw = ptx.ldg_u16(c.Lpool + Int32(tid) * 2)
    # stamp mismatch: the caller replaced the state, so a new chunk starts (count < 0: never begun)
    c0 = ptx.ldg(c.cnt)
    diff = _stamp_diff(c.S32, c.stamp)
    moved = (c0 < 0) | (diff != 0)
    p = _sel(moved, 0, c0 & (CH - 1))
    rows_warp = _p(c.warp == NTHR // 32 - 1)
    for i in range(CH // 2):
        u = lane + 32 * i
        j, c8 = u >> 4, (u & 15) * 8
        on = rows_warp & _p(u < p * 16)
        for sm_off, pool in ((K_SM, c.Kpool), (R_SM, c.Rpool), (U_SM, c.Upool)):
            ptx.cp_async16(
                sm + sm_off + (j * SD + c8) * 2, pool + Int32(j * D + c8) * 2, on
            )
    ptx.cp_async_commit()
    ptx.sts_u16(sm + L_SM + tid * 2, _sel((tid >> 4) < p, lraw, 0))
    return moved, p, c0


def _row(
    c,
    p,
    r,
    vp,
    gx,
    braw,
    pprev,
    out,
    refresh,
    scale,
    half_scale,
    then=None,
    staged=None,
    keep=None,
):
    """Row ``p`` of the open chunk from one token; returns the row's log2 decay prefix. ``then`` (the span form)
    runs after a commit; without it the two load groups are awaited here."""
    tid, warp, lane, g, t4, sm = c.tid, c.warp, c.lane, c.g, c.t4, c.sm
    lt_d, lt_h = _p(tid < D), _p(tid < D // 2)
    HALF = Float32(0.5)
    t40 = _p(t4 == 0)

    # the prefill computes the gate increment as one fused multiply-add
    inc = F.fma(F.tanh(gx), half_scale, half_scale)
    pv = F.add(_self(p != 0, pprev, 0.0), inc)
    ptx.sts_f(sm + EG_SM + tid * 4, [F.ex2(pv)], lt_d)
    ptx.stg_f(c.Ppool + Int32(tid) * 4, [pv], lt_d)
    if keep is not None:
        keep(pv)
    ptx.sts_f(
        sm + MISC,
        [F.add(F.mul(F.tanh(F.mul(F.widen_lo(braw), HALF)), HALF), HALF)],
        _p(tid == D),
    )

    # q / k l2 norm (warp 0: lanes 0-7 k, lanes 8-15 q)
    x = []
    for w in r:
        x += [F.widen_lo(w), F.widen_hi(w)]
    ss = Float32(0.0)
    for xi in x:
        ss = F.add(ss, F.mul(xi, xi))
    for offset in (4, 2, 1):
        ss = F.add(ss, cute.arch.shuffle_sync_bfly(ss, offset=offset))
    inv = F.rsqrt(F.add(ss, Float32(1e-6)))

    if then is None:
        cutlass.if_generate(warp < NTHR // 32 - 1, ptx.cp_async_wait_all)
    cute.arch.barrier()
    tid, warp, lane, g, t4 = _coords(c)
    lt_d, lt_h, t40 = _p(tid < D), _p(tid < D // 2), _p(t4 == 0)
    rr = 16 * warp + g
    for i in range(-(-(CH - 1) * (SD // 2) // NTHR)):
        e = tid + i * NTHR
        on = _p(e < (CH - 1 - p) * (SD // 2))
        ptx.sts(sm + R_SM + (p + 1) * (SD * 2) + e * 4, [0], on)
        ptx.sts(sm + U_SM + (p + 1) * (SD * 2) + e * 4, [0], on)
    cutlass.if_generate(refresh, lambda: _refresh_bf16(c))
    # the span form reads its staged token again where it is used instead of holding it across the barriers
    cutlass.if_generate(
        tid < 16, lambda: _decay_rows(c, p, staged[0]() if staged else x, inv)
    )
    if then is None:
        # the cached rows are first read behind this barrier
        cutlass.if_generate(warp == NTHR // 32 - 1, ptx.cp_async_wait_all)
    cute.arch.barrier()
    tid, warp, lane, g, t4 = _coords(c)
    lt_d, lt_h, t40 = _p(tid < D), _p(tid < D // 2), _p(t4 == 0)
    rr = 16 * warp + g
    # state_k / state_q = bf16(S) . [k_decay_p, q_decay_p]; key s ^ 8 at k-position s
    row = (
        _sel((lane & 7) == 0, KD_ROW, QD_ROW)
        + sm
        + 16 * ((lane >> 3) & 1)
        + 32 * (lane >> 4)
    )
    B = []
    for i in range(4):
        B += ptx.ldsm_x4(row + 64 * i)
    pa = (
        sm
        + S_SM
        + ((16 * warp + (lane & 7) + 8 * ((lane >> 3) & 1)) * SD + 8 * (lane >> 4)) * 2
    )
    A = [ptx.ldsm_x4(pa + 32 * ks) for ks in range(8)]
    d = _ZERO4
    for ks, a in enumerate(A):
        d = _mma_bf16(d, (a[2], a[3], a[0], a[1]), (B[2 * ks + 1], B[2 * ks]))
    rr = 16 * warp + g
    ptx.sts_f(sm + SK_SM + rr * 4, [d[0]], t40)
    ptx.sts_f(sm + SQ_SM + rr * 4, [d[1]], t40)
    ptx.sts_f(sm + SK_SM + (rr + 8) * 4, [d[2]], t40)
    ptx.sts_f(sm + SQ_SM + (rr + 8) * 4, [d[3]], t40)
    cutlass.if_generate(warp == 0, lambda: _kk_qk_row(c, p))
    cute.arch.barrier()
    tid, warp, lane, g, t4 = _coords(c)
    lt_d, lt_h, t40 = _p(tid < D), _p(tid < D // 2), _p(t4 == 0)
    rr = 16 * warp + g

    # the state tile is done: on the 16th row its room takes the commit's first fp32 half-state
    last = p == CH - 1
    cutlass.if_generate(last, lambda: _stage_half_state(c, 0))

    # rhs row p = bf16(beta) * (v - bf16(state_k)) in bf16 arithmetic; the 16 x 16 inverse (warp 2)
    beta = ptx.lds_f(sm + MISC)
    sk = ptx.lds_f(sm + SK_SM + tid * 8, 2, lt_h)
    rhs = F.mul_bf16x2(
        F.bf16x2(beta, beta),
        F.sub_bf16x2(staged[1]() if staged else vp, F.bf16x2(sk[0], sk[1])),
    )
    ptx.sts(sm + R_SM + (p * SD + 2 * tid) * 2, [rhs], lt_h)
    ptx.stg(c.Rpool + Int32(p * D + 2 * tid) * 2, [rhs], lt_h)
    cutlass.if_generate(warp == 2, lambda: _inverse_row(c, p))
    cute.arch.barrier()
    tid, warp, lane, g, t4 = _coords(c)
    lt_d, lt_h, t40 = _p(tid < D), _p(tid < D // 2), _p(t4 == 0)
    rr = 16 * warp + g

    # update column p = rhs . A_inv[p]; o = bf16((state_q + bf16(update) . QK[p]) * scale)
    g0 = _p(g == 0)
    aoff = (((lane & 7) + 8 * (lane >> 4)) * SD + 16 * warp + 8 * ((lane >> 3) & 1)) * 2
    a = ptx.ldsm_x4(sm + R_SM + aoff, trans=True)
    d = _mma_bf16(
        _ZERO4,
        (a[2], a[3], a[0], a[1]),
        (ptx.lds(sm + A_INV + 16 + 4 * t4, 1, g0), ptx.lds(sm + A_INV + 4 * t4, 1, g0)),
    )
    u0 = F.bf16x2(d[0], 0.0) & 0xFFFF
    u1 = F.bf16x2(d[2], 0.0) & 0xFFFF
    ptx.sts_u16(sm + U_SM + (p * SD + rr) * 2, u0, t40)
    ptx.sts_u16(sm + U_SM + (p * SD + rr + 8) * 2, u1, t40)
    ptx.stg_u16(c.Upool + Int32(p * D + rr) * 2, u0, t40)
    ptx.stg_u16(c.Upool + Int32(p * D + rr + 8) * 2, u1, t40)
    ptx.sync_warp()
    tid, warp, lane, g, t4 = _coords(c)
    lt_d, lt_h, t40 = _p(tid < D), _p(tid < D // 2), _p(t4 == 0)
    rr = 16 * warp + g
    g0 = _p(g == 0)
    aoff = (((lane & 7) + 8 * (lane >> 4)) * SD + 16 * warp + 8 * ((lane >> 3) & 1)) * 2
    a = ptx.ldsm_x4(sm + U_SM + aoff, trans=True)
    e = _mma_bf16(
        (
            ptx.lds_f(sm + SQ_SM + rr * 4, 1, t40),
            0.0,
            ptx.lds_f(sm + SQ_SM + (rr + 8) * 4, 1, t40),
            0.0,
        ),
        (a[2], a[3], a[0], a[1]),
        (
            ptx.lds(sm + QK_ROW + 16 + 4 * t4, 1, g0),
            ptx.lds(sm + QK_ROW + 4 * t4, 1, g0),
        ),
    )
    ptx.stg_u16(out + Int32(rr) * 2, F.bf16x2(F.mul(e[0], scale), 0.0) & 0xFFFF, t40)
    ptx.stg_u16(
        out + Int32(rr + 8) * 2, F.bf16x2(F.mul(e[2], scale), 0.0) & 0xFFFF, t40
    )
    cutlass.if_generate(last, lambda: _commit(c, a, then))
    return pv


def _step(c, scale, half_scale):
    tid, lane = c.tid, c.lane
    lt_d, w0l16 = _p(tid < D), _p(tid < 16)
    # phase-independent loads first; the last warp copies the cached rows instead of the state tile
    _state_tile(c, NTHR - 32, _p(c.warp < NTHR // 32 - 1))
    src = ptx.At(
        _sel64(((lane >> 3) & 1) == 1, c.q.base, c.k.base),
        c.bh,
        D * 2,
        (lane & 7) * 16,
    )
    r = ptx.ldg(src, 4, w0l16) + ptx.ldg(src + 128, 4, w0l16)
    vp = ptx.ldg(c.v + Int32(tid) * 4, 1, _p(tid < D // 2))
    al = F.ex2(F.mul(ptx.ldg_f(c.a_log, 1, lt_d), F.const(LOG2_E)))
    gx = F.mul(
        F.mul(al, Float32(0.5)),
        F.add(
            F.widen_lo(ptx.ldg_u16(c.gt + Int32(tid) * 2, lt_d)),
            ptx.ldg_f(c.dt_bias + Int32(tid) * 4, 1, lt_d),
        ),
    )
    braw = ptx.ldg_u16(c.bt, _p(tid == D))
    pprev = ptx.ldg_f(c.Ppool + Int32(tid) * 4, 1, lt_d)
    moved, p, c0 = _open_chunk(c)
    _row(c, p, r, vp, gx, braw, pprev, c.out, moved, scale, half_scale)
    ptx.stg(c.cnt, [_next_count(c0, (p + 1) & (CH - 1))], _p(c.tid == 0))


def _stage_token(c, buf, bh, on):
    """The q / k / v / g rows of the token at packed row ``bh`` into token buffer ``buf`` (threads 0-63)."""
    tid, t = c.tid, c.t
    which = tid >> 4
    src = _sel64(
        which < 2,
        _sel64(which == 0, t["q"], t["k"]),
        _sel64(which == 2, t["v"], t["g"]),
    )
    ptx.cp_async16(
        c.sm + TOK + buf * TOK_BYTES + (which * D + (tid & 15) * 8) * 2,
        ptx.At(src, bh, D * 2, (tid & 15) * 16),
        on,
    )


def _reload_chunk(c):
    """The next chunk of a span starts from the state just committed."""
    cute.arch.barrier()
    _state_tile(c, NTHR, Int32(1))
    ptx.sts_u16(c.sm + L_SM + c.tid * 2, 0)


def _span(c, n, scale, half_scale, phist, cap):
    tid, sm, t = c.tid, c.sm, c.t
    lt_d, is_d, lt_64 = _p(tid < D), _p(tid == D), _p(tid < 64)
    _state_tile(c, NTHR - 32, _p(c.warp < NTHR // 32 - 1))
    _stage_token(c, 0, c.bh, lt_64)
    ptx.cp_async_commit()
    bnext = ptx.ldg_u16(c.bt, is_d)
    araw = ptx.ldg_f(c.a_log, 1, lt_d)
    gbias = ptx.ldg_f(c.dt_bias + Int32(tid) * 4, 1, lt_d)
    pprev = ptx.ldg_f(c.Ppool + Int32(tid) * 4, 1, lt_d)
    moved, p, c0 = _open_chunk(c)
    ghalf = F.mul(F.ex2(F.mul(araw, F.const(LOG2_E))), Float32(0.5))
    for j, (p, pprev, bnext), done in cutlass.for_generate(  # noqa: B007
        0, n, iter_args=[p, pprev, bnext]
    ):
        j = Int32(j)
        # token j is staged (with the state tile and the cached rows when j = 0); stage token j + 1
        ptx.cp_async_wait_all()
        cute.arch.barrier()
        tid = c.tid
        lane = tid & 31
        lt_d, w0l16 = _p(tid < D), _p(tid < 16)
        qk = _sel(((lane >> 3) & 1) == 1, 0, D * 2) + 16 * (lane & 7)
        cur = sm + TOK + (j & 1) * TOK_BYTES
        r = ptx.lds(cur + qk, 4, w0l16) + ptx.lds(cur + qk + 128, 4, w0l16)

        def x_again(cur=cur):
            lane = c.lane
            at = cur + _sel(((lane >> 3) & 1) == 1, 0, D * 2) + 16 * (lane & 7)
            x = []
            for w in ptx.lds(at, 4) + ptx.lds(at + 128, 4):
                x += [F.widen_lo(w), F.widen_hi(w)]
            return x

        def keep(pv, j=j):
            # a verify keeps the prefix after each of its rows
            tid = c.tid
            ptx.stg_f(
                ptx.At(phist, c.sh * cap + j, D * 4) + Int32(tid) * 4,
                [pv],
                _p((tid < D) & (j < cap)),
            )

        def vp_again(cur=cur):
            tid = c.tid
            return ptx.lds(cur + 4 * D + tid * 4, 1, _p(tid < D // 2))

        gx = F.mul(
            ghalf, F.add(F.widen_lo(ptx.lds_u16(cur + 6 * D + tid * 2, lt_d)), gbias)
        )
        bh = c.bh + j * c.H
        more = j + 1 < n
        _stage_token(c, (j + 1) & 1, bh + c.H, _p(more & (tid < 64)))
        after = ptx.ldg_u16(ptx.At(t["beta"], bh + c.H, 2), _p(more & (tid == D)))
        ptx.cp_async_commit()
        pv = _row(
            c,
            p,
            r,
            None,
            gx,
            bnext,
            pprev,
            ptx.At(t["out"], bh, D * 2),
            moved & (j == 0),
            scale,
            half_scale,
            lambda: cutlass.if_generate(more, lambda: _reload_chunk(c)),
            (x_again, vp_again),
            keep,
        )
        cutlass.yield_out([_sel(p == CH - 1, 0, p + 1), pv, after])
    ptx.stg(c.cnt, [_next_count(c0, done[0])], _p(c.tid == 0))


def _dead_span(c, n):
    for j in cutlass.for_generate(0, n):
        row = ptx.At(c.t["out"], c.bh + Int32(j) * c.H, D * 2)
        ptx.stg_u16(row + Int32(c.tid) * 2, 0x7FC0, _p(c.tid < D))
        cutlass.yield_out()


_NAMES = (
    "q",
    "k",
    "v",
    "g",
    "beta",
    "slots",
    "out",
    "state",
    "state16",
    "cnt",
    "pref",
    "Kc",
    "Kf",
    "Rc",
    "Uc",
    "Lc",
    "stamp",
    "a_log",
    "dt_bias",
)


@cute.kernel
def _step_kernel(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    g: cute.Tensor,
    beta: cute.Tensor,
    slots: cute.Tensor,
    out: cute.Tensor,
    state: cute.Tensor,
    state16: cute.Tensor,
    cnt: cute.Tensor,
    pref: cute.Tensor,
    Kc: cute.Tensor,
    Kf: cute.Tensor,
    Rc: cute.Tensor,
    Uc: cute.Tensor,
    Lc: cute.Tensor,
    stamp: cute.Tensor,
    a_log: cute.Tensor,
    dt_bias: cute.Tensor,
    scale: Float32,
    half_scale: Float32,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    room = smem.allocate_tensor(cutlass.Int32, cute.make_layout((SMEM_BYTES // 4,)), 16)
    sm = Int32(room.iterator.toint())
    tensors = (
        q,
        k,
        v,
        g,
        beta,
        slots,
        out,
        state,
        state16,
        cnt,
        pref,
        Kc,
        Kf,
        Rc,
        Uc,
        Lc,
        stamp,
        a_log,
        dt_bias,
    )
    t = {n: x.iterator.toint() for n, x in zip(_NAMES, tensors, strict=True)}
    H = Int32(q.shape[1])
    S = Int32(state.shape[0])
    slot = ptx.ldg(ptx.At(t["slots"], bidx // H, 4))
    c = _Cta(t, tid, bidx, sm, H, slot, bidx // H)
    cutlass.if_generate(
        (slot < 0) | (slot >= S),
        lambda: _dead_rows(c.out, tid),
        lambda: _step(c, scale, half_scale),
    )


@cute.jit
def _step_launch(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    g: cute.Tensor,
    beta: cute.Tensor,
    slots: cute.Tensor,
    out: cute.Tensor,
    state: cute.Tensor,
    state16: cute.Tensor,
    cnt: cute.Tensor,
    pref: cute.Tensor,
    Kc: cute.Tensor,
    Kf: cute.Tensor,
    Rc: cute.Tensor,
    Uc: cute.Tensor,
    Lc: cute.Tensor,
    stamp: cute.Tensor,
    a_log: cute.Tensor,
    dt_bias: cute.Tensor,
    scale: Float32,
    half_scale: Float32,
    stream: cuda.CUstream,
):
    _step_kernel(
        q,
        k,
        v,
        g,
        beta,
        slots,
        out,
        state,
        state16,
        cnt,
        pref,
        Kc,
        Kf,
        Rc,
        Uc,
        Lc,
        stamp,
        a_log,
        dt_bias,
        scale,
        half_scale,
    ).launch(
        grid=[cute.size(q.shape[0]) * cute.size(q.shape[1]), 1, 1],
        block=[NTHR, 1, 1],
        smem=SMEM_BYTES,
        stream=stream,
        min_blocks_per_mp=MINB,
        max_number_threads=[NTHR, 1, 1],
    )


@cute.kernel
def _span_kernel(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    g: cute.Tensor,
    beta: cute.Tensor,
    slots: cute.Tensor,
    out: cute.Tensor,
    state: cute.Tensor,
    state16: cute.Tensor,
    cnt: cute.Tensor,
    pref: cute.Tensor,
    Kc: cute.Tensor,
    Kf: cute.Tensor,
    Rc: cute.Tensor,
    Uc: cute.Tensor,
    Lc: cute.Tensor,
    stamp: cute.Tensor,
    a_log: cute.Tensor,
    dt_bias: cute.Tensor,
    starts: cute.Tensor,
    lens: cute.Tensor,
    phist: cute.Tensor,
    scale: Float32,
    half_scale: Float32,
    stride: Int32,
    cap: Int32,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    room = smem.allocate_tensor(
        cutlass.Int32, cute.make_layout((SPAN_SMEM_BYTES // 4,)), 16
    )
    sm = Int32(room.iterator.toint())
    tensors = (
        q,
        k,
        v,
        g,
        beta,
        slots,
        out,
        state,
        state16,
        cnt,
        pref,
        Kc,
        Kf,
        Rc,
        Uc,
        Lc,
        stamp,
        a_log,
        dt_bias,
    )
    t = {n: x.iterator.toint() for n, x in zip(_NAMES, tensors, strict=True)}
    H = Int32(q.shape[1])
    S = Int32(state.shape[0])
    b = bidx // H
    slot = ptx.ldg(ptx.At(t["slots"], b, 4))
    # stride > 0: every sequence appends `stride` rows from row b * stride (starts / lens unused)
    ragged = _p(stride <= 0)
    n = _sel(
        stride > 0, stride, ptx.ldg(ptx.At(lens.iterator.toint(), b, 4), 1, ragged)
    )
    first = ptx.ldg(ptx.At(starts.iterator.toint(), b, 4), 1, ragged)
    row = _sel(stride > 0, b * stride, first)
    c = _Cta(t, tid, bidx, sm, H, slot, row)
    cutlass.if_generate(
        n > 0,
        lambda: cutlass.if_generate(
            (slot < 0) | (slot >= S),
            lambda: _dead_span(c, n),
            lambda: _span(c, n, scale, half_scale, phist.iterator.toint(), cap),
        ),
    )


@cute.jit
def _span_launch(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    g: cute.Tensor,
    beta: cute.Tensor,
    slots: cute.Tensor,
    out: cute.Tensor,
    state: cute.Tensor,
    state16: cute.Tensor,
    cnt: cute.Tensor,
    pref: cute.Tensor,
    Kc: cute.Tensor,
    Kf: cute.Tensor,
    Rc: cute.Tensor,
    Uc: cute.Tensor,
    Lc: cute.Tensor,
    stamp: cute.Tensor,
    a_log: cute.Tensor,
    dt_bias: cute.Tensor,
    starts: cute.Tensor,
    lens: cute.Tensor,
    phist: cute.Tensor,
    scale: Float32,
    half_scale: Float32,
    stride: Int32,
    cap: Int32,
    stream: cuda.CUstream,
):
    _span_kernel(
        q,
        k,
        v,
        g,
        beta,
        slots,
        out,
        state,
        state16,
        cnt,
        pref,
        Kc,
        Kf,
        Rc,
        Uc,
        Lc,
        stamp,
        a_log,
        dt_bias,
        starts,
        lens,
        phist,
        scale,
        half_scale,
        stride,
        cap,
    ).launch(
        grid=[cute.size(slots.shape[0]) * cute.size(q.shape[1]), 1, 1],
        block=[NTHR, 1, 1],
        smem=SPAN_SMEM_BYTES,
        stream=stream,
        min_blocks_per_mp=MINB,
        max_number_threads=[NTHR, 1, 1],
    )


@cute.kernel
def _begin_kernel(
    slots: cute.Tensor,
    state: cute.Tensor,
    state16: cute.Tensor,
    cnt: cute.Tensor,
    stamp: cute.Tensor,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    H = Int32(state.shape[1])
    S = Int32(state.shape[0])
    slot = ptx.ldg(ptx.At(slots.iterator.toint(), bidx // H, 4))
    sh = slot * H + bidx % H
    s32 = ptx.At(state.iterator.toint(), sh, D * D * 4)
    s16 = ptx.At(state16.iterator.toint(), sh, D * D * 2)
    st = ptx.At(stamp.iterator.toint(), sh, STAMP * 4)
    cn = ptx.At(cnt.iterator.toint(), sh, 4)

    def body():
        for it in range(D * D // 8 // (4 * NTHR)):
            e8 = [8 * (tid + (4 * it + i) * NTHR) for i in range(4)]
            # four 8-value pieces per round: their loads are issued before the first one is used
            xy = [
                (
                    ptx.ldg_f(s32 + Int32(e) * 4, 4),
                    ptx.ldg_f(s32 + Int32(e) * 4 + 16, 4),
                )
                for e in e8
            ]
            for e, (x, y) in zip(e8, xy, strict=True):
                ptx.stg(s16 + Int32(e) * 2, _bf16_words(x, y))
        lt = _p(tid < STAMP)
        ptx.stg_f(st + Int32(tid) * 4, [ptx.ldg_f(s32 + Int32(tid) * 4, 1, lt)], lt)
        first = _p(tid == 0)
        ptx.stg(cn, [_next_count(ptx.ldg(cn, 1, first), 0)], first)

    cutlass.if_generate((slot >= 0) & (slot < S), body)


@cute.jit
def _begin_launch(
    slots: cute.Tensor,
    state: cute.Tensor,
    state16: cute.Tensor,
    cnt: cute.Tensor,
    stamp: cute.Tensor,
    stream: cuda.CUstream,
):
    _begin_kernel(slots, state, state16, cnt, stamp).launch(
        grid=[cute.size(slots.shape[0]) * cute.size(state.shape[1]), 1, 1],
        block=[NTHR, 1, 1],
        stream=stream,
    )


MODULE = "batch_invariant_kda"


def _fake(dtype, rank: int, align: int):
    return cute.runtime.make_fake_compact_tensor(
        dtype,
        tuple(cute.sym_int() for _ in range(rank)),
        assumed_align=align,
        stride_order=tuple(reversed(range(rank))),
    )


def _step_args(span: bool):
    bf, f32, i32 = cutlass.BFloat16, cutlass.Float32, cutlass.Int32
    return (
        *(_fake(bf, 3, 16) for _ in range(2)),
        *(_fake(bf, 3, 16 if span else a) for a in (4, 2)),
        _fake(bf, 2, 2),
        _fake(i32, 1, 4),
        _fake(bf, 3, 2),
        _fake(f32, 4, 16),
        _fake(bf, 4, 16),
        _fake(i32, 2, 4),
        _fake(f32, 3, 4),
        _fake(bf, 4, 16),
        _fake(f32, 4, 16),
        _fake(bf, 4, 16),
        _fake(bf, 4, 16),
        _fake(bf, 4, 4),
        _fake(f32, 3, 16),
        _fake(f32, 1, 4),
        _fake(f32, 2, 4),
    )


def _compile_step(arch: str, **compile_options):
    return cute.compile(
        _step_launch,
        *_step_args(False),
        Float32(1.0),
        Float32(1.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--gpu-arch {arch} --enable-tvm-ffi --opt-level 3",
        **compile_options,
    )


def _compile_span(arch: str, **compile_options):
    i32 = cutlass.Int32
    return cute.compile(
        _span_launch,
        *_step_args(True),
        _fake(i32, 1, 4),
        _fake(i32, 1, 4),
        _fake(cutlass.Float32, 4, 4),
        Float32(1.0),
        Float32(1.0),
        Int32(1),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--gpu-arch {arch} --enable-tvm-ffi --opt-level 3",
        **compile_options,
    )


def _compile_begin(arch: str, **compile_options):
    bf, f32, i32 = cutlass.BFloat16, cutlass.Float32, cutlass.Int32
    return cute.compile(
        _begin_launch,
        _fake(i32, 1, 4),
        _fake(f32, 4, 16),
        _fake(bf, 4, 16),
        _fake(i32, 2, 4),
        _fake(f32, 3, 16),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--gpu-arch {arch} --enable-tvm-ffi --opt-level 3",
        **compile_options,
    )


_COMPILE = {"step": _compile_step, "begin": _compile_begin, "span": _compile_span}


_KERNELS: dict = {}


def kernel(name: str, device: torch.device):
    """The ``step``, ``begin`` or ``span`` kernel compiled for ``device``'s architecture."""
    arch = gdn_device_target(device).arch
    fn = _KERNELS.get((name, arch))
    if fn is None:
        from .. import jit

        with torch.cuda.device(device):
            fn = jit.build_and_load(
                MODULE, name, functools.partial(_COMPILE[name], arch)
            )
        fn = _KERNELS.setdefault((name, arch), fn)
    return fn
