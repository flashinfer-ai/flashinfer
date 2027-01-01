# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact numpy model of the sm_100 E4M3 conversions.

E4M3 (OCP "FN"): 1 sign, 4 exponent (bias 7), 3 mantissa bits; no infinities; S.1111.111 (0x7F / 0xFF) is NaN;
max finite 448 (0x7E); min normal 2^-6 (0x08); subnormals k * 2^-9, k = 1..7 (min 2^-9 = 0x01).

  rn_bits(x)          cvt.rn.satfinite.e4m3x2.f32, per value (round to nearest even on the E4M3 grid, |v| > 448 and
                      +-inf -> +-448, NaN -> 0x7F, sign kept on zero results, FP32 subnormal inputs not flushed)
  rs_bits(x, noise16) cvt.rs.satfinite.e4m3x4.f32 per value given its 16-bit noise: t = floor(|x| / ulp * 2^16) (ulp
                      of the E4M3 grid at |x|, fixed 2^-9 below 2^-6), code = (t + noise) >> 16; same saturation / NaN
                      / sign rules as rn
  rs4_noise(rbits)    the 4 per-operand 16-bit noises of one rbits word (below)
  to_f32(codes)       exact decode

Noise mapping of cvt.rs.satfinite.e4m3x4.f32 d, {a, b, e, f}, rbits; every operand uses 16 bits:
  f (d[7:0])   : rbits[15:0]                (bit 15 = most significant noise bit)
  e (d[15:8])  : bitreverse16(rbits[15:0])  (bit 0  = most significant noise bit)
  b (d[23:16]) : rbits[31:16]               (bit 31 = most significant)
  a (d[31:24]) : bitreverse16(rbits[31:16]) (bit 16 = most significant)
"""

from __future__ import annotations

import numpy as np

MAX = 448.0
MIN_NORMAL_EXP = -6


def _grid_ulp(absx):
    """E4M3 grid spacing at |x| (float64 in, float64 out): 2^(e-3) for |x| in [2^e, 2^(e+1)), e >= -6; 2^-9 below."""
    with np.errstate(divide="ignore"):
        _, e = np.frexp(absx)  # absx = m * 2^e, m in [0.5, 1)  ->  floor(log2) = e - 1
    e = np.maximum(e - 1, MIN_NORMAL_EXP)
    return np.ldexp(1.0, e - 3)


def _encode(v):
    """Non-negative float64 v exactly on the E4M3 grid (v <= 448) -> code 0..0x7E."""
    v = np.asarray(v, np.float64)
    sub = v < 2.0**MIN_NORMAL_EXP
    m, e = np.frexp(np.where(sub, 1.0, v))
    code_n = ((e - 1 + 7) << 3) | (np.round(m * 16).astype(np.int64) - 8)
    code_s = np.round(v * 2.0**9).astype(np.int64)
    return np.where(sub, code_s, code_n).astype(np.int64)


def _finish(x, v):
    x = np.asarray(x, np.float32)
    v = np.minimum(v, MAX)  # satfinite (also +-inf)
    code = _encode(v)
    sign = (x.view(np.uint32) >> 31).astype(np.int64)
    code = code | (sign << 7)
    code = np.where(np.isnan(x), 0x7F, code)
    return code.astype(np.uint8)


def rn_bits(x):
    x = np.asarray(x, np.float32)
    a = np.abs(x.astype(np.float64))
    fin = np.isfinite(a)
    a0 = np.where(fin, a, 0.0)
    ulp = _grid_ulp(a0)
    v = np.rint(a0 / ulp) * ulp  # exact: power-of-2 scaling; rint = ties-to-even
    v = np.where(fin, v, np.inf)
    return _finish(x, v)


def rs_bits(x, noise16):
    x = np.asarray(x, np.float32)
    n = np.asarray(noise16, np.int64) & 0xFFFF
    a = np.abs(x.astype(np.float64))
    fin = np.isfinite(a)
    a0 = np.where(fin, a, 0.0)
    ulp = _grid_ulp(a0)
    t = np.floor(a0 / ulp * 65536.0).astype(np.int64)
    k = (t + n) >> 16
    v = k.astype(np.float64) * ulp
    v = np.where(fin, v, np.inf)
    return _finish(x, v)


def bitrev16(v):
    v = np.asarray(v, np.uint32) & 0xFFFF
    r = np.zeros_like(v)
    for i in range(16):
        r |= ((v >> i) & 1) << (15 - i)
    return r


def rs4_noise(rbits):
    """-> (noise_a, noise_b, noise_e, noise_f), each 16-bit."""
    r = np.asarray(rbits, np.uint32)
    lo, hi = r & 0xFFFF, r >> 16
    return bitrev16(hi), hi, bitrev16(lo), lo


def to_f32(codes):
    c = np.asarray(codes, np.uint8).astype(np.int64)
    s = np.where(c & 0x80, -1.0, 1.0)
    e = (c >> 3) & 0xF
    m = c & 7
    v = np.where(e == 0, m * 2.0**-9, (8 + m) * np.ldexp(1.0, e - 10))
    v = np.where((c & 0x7F) == 0x7F, np.nan, s * v)
    return v.astype(np.float32)


TABLE_F32 = to_f32(np.arange(256, dtype=np.uint8))  # all 256 decoded values
