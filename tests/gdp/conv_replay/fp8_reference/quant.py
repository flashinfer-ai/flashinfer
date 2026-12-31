# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row quantizers of the FP8 storage contract, bit-exact to the kernels' conversions (e4m3.py).

Per row x of n values (checkpoint: one dv row, n = 128 keys; K / Q: one 128-key row; U: one 64-wide dv row):

    x32   = FP32(x)                                   (the kernel holds the value in FP32 before the store)
    amax  = max |x32|                                 (exact)
    den   = max(amax, 448 * 2^-117)                   (small-amax floor; 448 * 2^-117 = 1.75 * 2^-109, exact in FP32)
    r     = fl32(448 / den)        inv_r = fl32(den / 448)      (both correctly rounded)
    y     = fl32(x32 * r)
    checkpoint : q = SR_e4m3(y) with the launch's shared seed word (every word of the launch uses the same 32 rbits)
                 or RN_e4m3(y); s = inv_r * c with the decode-scale fit c over the row's codes:
                   "norm"  c = sqrt(sum y^2 / sum q^2)        (||s q|| = ||x||)
                   "lsq"   c = sum y q / sum q^2              (least squares: argmin_s ||x - s q||)
                 c = 1 when every code is zero.
    K / Q / U  : q = RN_e4m3(y), s = inv_r.
    decoded value = s * e4m3_value(q)  (exact in FP64)

The reference computes the sums in FP64 from the exact FP32 y and the exact code values and rounds s once to FP32; a
kernel's FP32 sums differ by a few FP32 ulps (accumulation order), which the scale checks tolerate.

SR key mapping: keys 4j, 4j+1, 4j+2, 4j+3 of a row are bytes 0, 1, 2, 3 of one little-endian 32-bit word, i.e.
operands f, e, b, a of `cvt.rs.satfinite.e4m3x4.f32 d, {a, b, e, f}, rbits`, so their 16-bit noises are rbits[15:0],
bitrev16(rbits[15:0]), rbits[31:16], bitrev16(rbits[31:16]) (e4m3.rs4_noise). Every 4-key group of every row of the
launch gets the same four noises.
"""

from __future__ import annotations

import numpy as np

from . import e4m3

E4M3_MAX = 448.0
AMAX_FLOOR = np.float32(448.0 * 2.0**-117)  # 1.75 * 2^-109, exact in FP32
TABLE64 = e4m3.TABLE_F32.astype(np.float64)


def _np(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def key_noise(rbits, n):
    """16-bit SR noise of each of n keys of a row for the launch word rbits (uint32)."""
    na, nb, ne, nf = (
        int(v) for v in e4m3.rs4_noise(np.uint32(int(rbits) & 0xFFFFFFFF))
    )
    return np.tile(
        np.array([nf, ne, nb, na], np.int64), n // 4
    )  # bytes 0..3 (little endian) = keys 4j .. 4j+3


def quantize_rows(x, *, mode="rn", rbits=0, norm=False, diag=False, fit="norm"):
    """Row quantizer over the last axis. x: float array [..., n] (n % 4 == 0 for SR). mode 'rn' (RNE) or 'sr'
    (shared-word SR). norm: the checkpoint's decode-scale fit `fit` ("norm" or "lsq"; module docstring).
    Returns (codes uint8 [..., n], scale float32 [...]) and, with diag, a dict (amax, r, inv_r, y, c)."""
    x32 = _np(x).astype(np.float32)
    if not np.isfinite(x32).all():
        raise ValueError("quantize_rows: non-finite input")
    amax = np.abs(x32).max(axis=-1)
    den = np.maximum(amax, AMAX_FLOOR)
    r = (np.float32(E4M3_MAX) / den).astype(np.float32)
    inv_r = (den / np.float32(E4M3_MAX)).astype(np.float32)
    y = (x32 * r[..., None]).astype(np.float32)
    if mode == "rn":
        codes = e4m3.rn_bits(y)
    elif mode == "sr":
        codes = e4m3.rs_bits(y, key_noise(rbits, y.shape[-1]))
    else:
        raise ValueError(mode)
    c = np.ones(amax.shape, np.float64)
    if norm:
        q = TABLE64[codes]
        sq2 = np.square(q).sum(-1)
        nz = sq2 > 0
        if fit == "lsq":
            num = (y.astype(np.float64) * q).sum(
                -1
            )  # y q >= 0 per element: > 0 whenever sum q^2 > 0
            c = np.where(nz, np.where(nz, num, 1.0) / np.where(nz, sq2, 1.0), 1.0)
        elif fit == "norm":
            sy2 = np.square(y.astype(np.float64)).sum(-1)
            c = np.where(
                nz, np.sqrt(np.where(nz, sy2, 1.0) / np.where(nz, sq2, 1.0)), 1.0
            )
        else:
            raise ValueError(fit)
    scale = (inv_r.astype(np.float64) * c).astype(np.float32)
    if diag:
        return codes, scale, dict(amax=amax, r=r, inv_r=inv_r, y=y, c=c)
    return codes, scale


def decode_rows(codes, scale):
    """FP64 values of stored rows: e4m3_value(code) * scale (exact)."""
    return (
        TABLE64[_np(codes).astype(np.uint8)] * _np(scale).astype(np.float64)[..., None]
    )


def ulp8(ref, scale):
    """E4M3 grid spacing (absolute) at |ref| on a row grid of scale `scale` ([...] per row): scale * ulp_e4m3(|ref| /
    scale), the fixed subnormal spacing 2^-9 * scale below 2^-6 * scale. ref [..., n] float64."""
    s = _np(scale).astype(np.float64)[..., None]
    return s * e4m3._grid_ulp(np.abs(_np(ref).astype(np.float64)) / s)


def rn_scale(ref):
    """The RN quantizer's row scale inv_r = fl32(max(amax, floor) / 448) of FP64 rows (used as the judging grid)."""
    amax = np.abs(_np(ref).astype(np.float32)).max(axis=-1)
    return (np.maximum(amax, AMAX_FLOOR) / np.float32(E4M3_MAX)).astype(np.float32)


def rows_relaxed_check(x, got_codes, got_scale):
    """The RN row quantizer of the FP8 kernels' U ring, which computes its rate with rcp.approx. Declared arithmetic,
    per row of x [..., n] (the kernel's own FP32 values):
        den   = max(amax, 448 x 2^-117)                 (exact)
        scale = fl32(den x fl32(1/448))                 (one FMUL: bit-exact model)
        r     = rcp.approx.ftz(scale)                   (within 1 ulp of the correctly rounded 1 / scale: modelled as
                                                         ANY of RN(1/scale) and its two FP32 neighbours)
        code  = RNE_e4m3(fl32(x r))                     (satfinite)
    A row passes iff its scale equals the model bit for bit and its codes equal RNE(fl32(x r')) for ONE r' of the three
    candidates (one rate per row). Returns (code_mismatch_rows, scale_mismatch_rows, rows, rows_off_nearest):
    rows_off_nearest counts rows that matched only a neighbour rate."""
    x32 = _np(x).astype(np.float32)
    if not np.isfinite(x32).all():
        raise ValueError("rows_relaxed_check: non-finite input")
    gc = np.asarray(got_codes).astype(np.uint8)
    gs = np.asarray(got_scale).astype(np.float32)
    amax = np.abs(x32).max(axis=-1)
    den = np.maximum(amax, AMAX_FLOOR).astype(np.float32)
    scale = (den * np.float32(1.0 / E4M3_MAX)).astype(np.float32)
    r0 = (np.float32(1.0) / scale).astype(np.float32)
    match_any = np.zeros(amax.shape, bool)
    match_nearest = np.zeros(amax.shape, bool)
    for k, r in enumerate(
        (r0, np.nextafter(r0, np.float32(np.inf)), np.nextafter(r0, np.float32(0.0)))
    ):
        y = (x32 * r.astype(np.float32)[..., None]).astype(np.float32)
        ok = (e4m3.rn_bits(y) == gc).all(axis=-1)
        match_any |= ok
        if k == 0:
            match_nearest = ok
    scale_ok = gs.view(np.int32) == scale.view(np.int32)
    return (
        int((~match_any).sum()),
        int((~scale_ok).sum()),
        int(match_any.size),
        int((match_any & ~match_nearest).sum()),
    )
