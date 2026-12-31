# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FP8 per-step judge: term-magnitude limits on the kernels' stored results.

Every limit is computed by the REFERENCE from its own operands and the DECLARED kernel arithmetic (FoldArith); nothing
comes from the candidate except the values being judged. Gates (verdict): S0 unflushed checkpoints byte-identical;
S1-S3 the flushed checkpoint's values; S4a-S4c its codes; S5 its scales; U the U history; out; g the g history (report
only by default); KQ the conv's K / Q stores (conv role).

Fold error bound. For a flushed (slot, head, dv row v, key k):
  E = sum_e |w_e u_e[v] k_e[k]| (2^-11 + 2^-22 + rel_exp(g_last - g_e))     single FP16 D (RN) + its FP32 products
    + 2^-25 sum_{e: |D_e[v]| < 2^-14} |Kop_e[k]|                               D in FP16's subnormal range
    + 2 * tc_error_bound(D, Kop, f16)                                          tensor-core accumulation
    + |old[v, k]| (rel_exp(g_last) + 2^-24)                                    decay FFMA operand, old = RN(s code)
    + 2^-23 |x|                                                                FFMA rounding + the reference's fl32(x)
  rel_exp(a) = 2^-22.5 + 3 * 2^-24 |a|   (MUFU.EX2 <= 2^-22.7; RN of the difference, of x log2e and the FP32 log2e
                                          constant; ln 2 log2 e = 1)
  with D_e = w_e u_e s_k / kpre and Kop_e = code x kpre (E4M3 rings).
Grid units: r_o, y_o, inv_r_o are the reference quantizer's; rho = max_row E / max(amax, floor) + 2^-22 bounds the
candidate's r against the reference's (its amax moves by <= max E); dy = r_o (E + |x| rho)(1 + 2^-20) + 2^-22 |y_o|
bounds |y_c - y_o|; dI = dy / ulp_e4m3(max(|y_o| - dy, 0)) bounds the continuous grid-index difference.
SR with the SAME noise n (the launch word): code = floor(IT(|y|) + n / 2^16), IT the 16-bit truncated continuous grid
index (cont_index). Hence
  S4a (rigorous, per element): the candidate's code lies in [floor(I_o - dI - 2^-16 + nu), floor(I_o + dI + nu)]
      with y_o's sign (opposite-sign magnitudes up to floor(dI - I_o + nu) when |y_o| <= dy);
  S4b / S4c (statistical): with sigma_I from the FP16-D rounding variance (uniform +-ulp16 / 2 per D term) and the
      row's amax shift, P(code changes) = 1 - Phi((1 - phi) / sigma_I) + Phi(-phi / sigma_I), phi = frac(IT_o + nu);
      count <= 1.5 mu + 4.6 + sqrt(21.16 + 27.6 * 1.5 mu) per head (S4b) and per launch (S4c).
  Two-rounding D (FoldArith c16, declared per launch): S4a adds the c16 terms; S4b / S4c take the c rounding as the
      KNOWN shift delta_x = sum_e (fl16(c_e) - c_e) code_e Kop_e (c16_shift): P(code changes) =
      1 - Phi((1 - phi - m) / sigma_I) + Phi((-phi - m) / sigma_I), m = delta_x's grid-unit mean.
An RN checkpoint is judged with the same gates by the caller's own (stricter) checks; this module models SR.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from . import quant
from . import reference as R

E4 = quant.e4m3
EPS_EX2 = 2.0**-22.5
OUT_B = (2e-3, 1e-2)
U_B = (2e-3, 1e-2)
G_ABS = 1e-6
LIMITS = dict(
    S1=1.0,
    S2=2.0,
    S3=1.25 * math.sqrt(1 / 3),
    S4a=0,
    S4b=1.0,
    S4c=1.0,
    S5=2.0**-9,
    out=1.0,
    U=1.0,
)
KAPPA = 1.5  # S4c: allowed realized / predicted mismatch count (launch aggregate), before the Bernstein margin


# ------------------------------------------------------------------------------------------------ tensor-core bound
# The kernels' tensor-core accumulation (kind::f16, FP32 accumulate): per K16 instruction every product and the
# incoming C are truncated to a multiple of 2^(emax - 25) and the exact sum is converted to FP32 toward zero.
_TC_EMIN = {"f16": -14, "e4m3": -6}
_TC_GROUP = {"f16": 16, "e4m3": 32}


def _nominal_exp(v, fmt):
    """Exponent field of each value (float64 array on the format's grid): floor(log2|v|), clamped at the format's
    minimum normal exponent; zeros get a very small sentinel."""
    a = np.abs(np.asarray(v, np.float64))
    with np.errstate(divide="ignore"):
        _, e = np.frexp(a)
    e = np.maximum(e - 1, _TC_EMIN[fmt]).astype(np.int64)
    return np.where(a == 0, np.int64(-(1 << 20)), e)


def tc_error_bound(A, B, kind, C=None, group=None):
    """Rigorous per-output bound on |model result - exact sum| (FP64 operands as given). Per instruction: every term
    (n products and C) loses < 2^q = 2^(emax - 25) to truncation, with 2^emax <= max(2 |C_in|, 2^(Ea + Eb)) (a
    subnormal operand's nominal exponent can exceed its value's), plus one RZ ulp, < 2^-23 |result|. The running
    bound inflates |C_in| and |result| by the bound so far."""
    fmt = "e4m3" if kind == "e4m3" else "f16"
    g = group or _TC_GROUP[fmt]
    A = np.asarray(A, np.float64)
    B = np.asarray(B, np.float64)
    ea, eb = _nominal_exp(A, fmt), _nominal_exp(B, fmt)
    K = A.shape[-1]
    acc = (
        np.zeros(
            np.broadcast_shapes(A.shape[:-2], B.shape[:-2]) + (A.shape[-2], B.shape[-2])
        )
        if C is None
        else np.asarray(C, np.float64).copy()
    )
    bound = np.zeros_like(acc)
    for k0 in range(0, K, g):
        prod = A[..., :, None, k0 : k0 + g] * B[..., None, :, k0 : k0 + g]
        pexp = ea[..., :, None, k0 : k0 + g] + eb[..., None, :, k0 : k0 + g]
        pnom = np.where(prod == 0, 0.0, np.ldexp(1.0, np.maximum(pexp, -1000))).max(-1)
        n = prod.shape[-1]
        m = np.maximum(pnom, 2 * (np.abs(acc) + bound))
        acc = acc + prod.sum(-1)
        bound = bound + (n + 1) * 2.0**-25 * m + 2.0**-23 * (np.abs(acc) + bound)
    return bound


@dataclass(frozen=True)
class FoldArith:
    """The declared fold arithmetic: one FP16 D operand (RN), K operand exact in FP16 (E4M3 rings: code x kpre),
    kind::f16 W25/RZ accumulation, FFMA with the fast-math decay."""

    kpre: float = 2.0**-8
    d_rel: float = 2.0**-11
    d_sub: float = 2.0**-25
    # c16: the two-rounding D, D_e = fl16(fl16(c_e) code_e) (c rounded to FP16 once, then the product). S4a: +2^-11 +
    # 2^-22 (cross term) relative per D term, + 2^-25 |code_e| absolute when |c_e| < 2^-14 (c16 subnormal). S4b / S4c:
    # the known c16 shift (c16_shift). False: the single-rounding D. A caller judging a kernel that built the
    # two-rounding D declares FoldArith(c16=True) (test_fp8._fold_arith reads op.LAST_FP8_FOLD).
    c16: bool = False


DECLARED_ARITH = FoldArith()  # the default declared fold arithmetic


def _worst(acc, v):
    """max(acc, v) for an error metric, a NaN v counted as +inf: Python's max keeps acc when v is NaN (every comparison
    with NaN is false), which would hide a NaN candidate value."""
    return max(acc, math.inf if v != v else v)


def rel_exp(a):
    return EPS_EX2 + 3 * 2.0**-24 * np.abs(a)


def grid_index(c):
    c = np.asarray(c).astype(np.int64)
    return np.where(c & 0x80, -(c & 0x7F), c & 0x7F)


def bern_limit(lam):
    return lam + 4.6 + np.sqrt(21.16 + 27.6 * lam)


def _dec(t):
    return t.decoded().numpy() if isinstance(t, R.F8) else t.double().numpy()


def fold_bound(before, slot, b, p, fold_x, arith=DECLARED_ARITH, state_fp8=True):
    """E [H, 64, 128] (x units) for a flushed slot from the reference's input buffers `before`."""
    ring = before["g_ring"].shape[2]
    g = before["g_ring"][slot].double().numpy()  # [H, R]
    sl = [(b + j) % ring for j in range(p)]
    g_last = g[:, sl[-1]]
    kr, ur = before["k_ring"], before["u_ring"]
    kd, ud = _dec(kr[slot]), _dec(ur[slot])  # [H, R, 3, 128], [H, R, 3, 64]
    fp8r = isinstance(kr, R.F8)
    ks = kr.scale[slot].numpy().astype(np.float64) if fp8r else None
    Ds, Ks, rel, Cs, Us = [], [], [], [], []
    us = ur.scale[slot].numpy().astype(np.float64) if isinstance(ur, R.F8) else None
    for s in sl:
        w = np.exp(g_last - g[:, s])  # [H]
        for u in range(3):
            d = w[:, None] * ud[:, s, u]  # [H, 64]
            kop = kd[:, s, u]
            if fp8r:
                d = d * (ks[:, s, u] / arith.kpre)[:, None]
                kop = kop / ks[:, s, u][:, None] * arith.kpre
            Ds.append(d)
            Ks.append(kop)
            c_e = (
                w
                * (ks[:, s, u] / arith.kpre if fp8r else 1.0)
                * (us[:, s, u] if us is not None else 1.0)
            )  # [H]
            code = ud[:, s, u] / (
                us[:, s, u][:, None] if us is not None else 1.0
            )  # [H, 64]
            Cs.append(np.broadcast_to(np.abs(c_e)[:, None], code.shape))
            Us.append(np.abs(code))
            rel.append(
                arith.d_rel
                + 2.0**-22
                + rel_exp(g_last - g[:, s])
                + (2.0**-11 + 2.0**-22 if arith.c16 else 0.0)
            )
    D = np.stack(Ds, -1)  # [H, 64, E]
    K = np.stack(Ks, -1)  # [H, 128, E]
    relv = np.stack(rel, -1)  # [H, E]
    Dabs, Kabs = np.abs(D), np.abs(K)
    E = np.einsum("hve,hke->hvk", Dabs * relv[:, None, :], Kabs)
    E += arith.d_sub * np.einsum(
        "hve,hke->hvk", (Dabs < 2.0**-14 * (1 + 2.0**-10)).astype(np.float64), Kabs
    )
    if arith.c16:
        C = np.stack(Cs, -1)  # [H, 64, E] |c_e|
        Uc = np.stack(Us, -1)  # [H, 64, E] |code_e|
        E += 2.0**-25 * np.einsum("hve,hke->hvk", Uc * (C < 2.0**-14), Kabs)
    E += 2 * tc_error_bound(D, K, "f16")
    old = (
        _dec(before["state"][slot]) * np.exp(g_last)[:, None, None]
    )  # the decayed checkpoint term
    E += np.abs(old) * (
        rel_exp(g_last)[:, None, None] + (2.0**-24 if state_fp8 else 0.0)
    )
    E += 2.0**-23 * np.abs(fold_x) + 2.0**-148
    # statistical model (S4c): each D_e rounds RN to FP16, error ~ uniform(+-ulp16(D_e) / 2), independent
    with np.errstate(divide="ignore"):
        _, ex = np.frexp(Dabs)
    ulp16 = np.ldexp(1.0, np.maximum(ex - 1, -14) - 10)
    var = np.einsum("hve,hke->hvk", ulp16**2 / 12.0 * (Dabs > 0), K * K)
    return E, np.sqrt(var)


def c16_shift(before, slot, b, p, arith=DECLARED_ARITH):
    """The two-rounding D's known c16 shift of the fold, delta_x [H, 64, 128] (x units), and
    the extra variance [H, 64, 128] of its ambiguous terms and of the second rounding's change of binade
    (ulp16(fl16(c) code) vs ulp16(c code)); None, None when the launch did not declare it (arith.c16 False) or the
    rings are not E4M3.
    c32 is the kernel's fl32 c: |c32 / c - 1| <= rel_exp(g_last - g_e) + 2^-23 (two FP32 products; ks / kpre exact),
    taken with a 2x margin; fl16 of the two ends of that interval gives the candidate c16 values."""
    if not arith.c16:
        return None, None
    kr, ur = before["k_ring"], before["u_ring"]
    if not (isinstance(kr, R.F8) and isinstance(ur, R.F8)):
        return None, None
    ring = before["g_ring"].shape[2]
    g = before["g_ring"][slot].double().numpy()
    sl = [(b + j) % ring for j in range(p)]
    g_last = g[:, sl[-1]]
    kd, ud = _dec(kr[slot]), _dec(ur[slot])
    ks = kr.scale[slot].numpy().astype(np.float64)
    us = ur.scale[slot].numpy().astype(np.float64)
    f16 = (
        lambda a: np.asarray(a, np.float64)
        .astype(np.float32)
        .astype(np.float16)
        .astype(np.float64)
    )  # noqa: E731
    H = g.shape[0]
    bias = np.zeros((H, ud.shape[-1], kd.shape[-1]))
    var = np.zeros_like(bias)
    for s in sl:
        a = g_last - g[:, s]
        w = np.exp(a)
        eps = 2 * (rel_exp(a) + 2.0**-23)
        for u in range(3):
            c = w * ks[:, s, u] / arith.kpre * us[:, s, u]  # [H] exact c_e (> 0)
            lo, hi = f16(c * (1 - eps)), f16(c * (1 + eps))
            dmid, dhalf = 0.5 * (lo + hi) - c, 0.5 * (hi - lo)  # [H]
            code = (
                ud[:, s, u] / us[:, s, u][:, None]
            )  # [H, 64] signed E4M3 U code value
            kop = kd[:, s, u] / ks[:, s, u][:, None] * arith.kpre  # [H, 128]
            bias += np.einsum("hv,hk->hvk", dmid[:, None] * code, kop)
            var += np.einsum("hv,hk->hvk", (dhalf[:, None] * code) ** 2, kop * kop)
            # second rounding: sigma uses ulp16(c code); the kernel rounds c16 code (another binade possible)
            d0, d1 = np.abs(c[:, None] * code), np.abs(0.5 * (lo + hi)[:, None] * code)
            with np.errstate(divide="ignore"):
                _, e0 = np.frexp(d0)
                _, e1 = np.frexp(d1)
            u0 = np.ldexp(1.0, np.maximum(e0 - 1, -14) - 10) * (d0 > 0)
            u1 = np.ldexp(1.0, np.maximum(e1 - 1, -14) - 10) * (d1 > 0)
            var += np.einsum(
                "hv,hk->hvk", np.maximum(u1**2 - u0**2, 0.0) / 12.0, kop * kop
            )
    return bias, var


def cont_index(a):
    """Continuous E4M3 magnitude grid index of a >= 0 (code value k * ulp has index = its magnitude code):
    I(a) = 8 max(e, -6) + 48 + a / ulp(a), e = floor(log2 a); subnormals a / 2^-9. Also the 16-bit truncated form
    IT(a) = 8 max(e, -6) + 48 + floor(a / ulp * 2^16) / 2^16 that cvt.rs rounds (code = floor(IT + noise / 2^16))."""
    a = np.asarray(a, np.float64)
    with np.errstate(divide="ignore"):
        _, e = np.frexp(np.maximum(a, 2.0**-12))
    e = np.maximum(e - 1, -6)
    ulp = np.ldexp(1.0, e - 3)
    base = (
        8.0 * e + 48
    )  # the code of 2^e is 8 e + 56 and a / ulp = 8 there; e = -6: subnormals
    f = a / ulp
    return base + f, base + np.floor(f * 65536.0) / 65536.0


def _phi(z):
    """Standard normal CDF (float64)."""
    return torch.special.ndtr(torch.as_tensor(np.asarray(z, np.float64))).numpy()


def state_gates(x, qd, oc, cc, cs, E, sig_x, rbits, fit="norm", bias_x=None):
    """Checkpoint gates of one flushed slot. x FP64 fold [H,64,128], qd the reference quantizer diag, oc reference codes,
    cc / cs candidate codes / scales, E the fold bound, sig_x the statistical fold deviation (x units), rbits the
    launch's SR word. Returns (metrics, per-head arrays)."""
    H = x.shape[0]
    y = qd["y"].astype(np.float64)
    r = qd["r"].astype(np.float64)
    inv_r = qd["inv_r"].astype(np.float64)
    amax = qd["amax"].astype(np.float64)
    rho = E.max(-1) / np.maximum(amax, float(quant.AMAX_FLOOR)) + 2.0**-22
    dy = r[..., None] * (E + np.abs(x) * rho[..., None]) * (
        1 + 2.0**-20
    ) + 2.0**-22 * np.abs(y)
    ulp_lo = E4._grid_ulp(
        np.maximum(np.abs(y) - dy, 2.0**-12)
    )  # (grid_ulp(0) is not the 2^-9 floor)
    dI = dy / ulp_lo
    nu = (
        quant.key_noise(rbits, x.shape[-1]) / 65536.0
    )  # [128] the launch's SR noise per key
    a = np.abs(y)
    I_o, IT_o = cont_index(a)
    F = IT_o + nu
    k_o = np.minimum(np.floor(F), 126)
    go = grid_index(oc)
    assert np.array_equal(np.where(y < 0, -k_o, k_o)[k_o > 0], go[k_o > 0]), (
        "reference code != noise model"
    )
    # S4a: allowed signed code interval of a candidate whose |y_c - y_o| <= dy, with the SAME noise
    lo = np.clip(np.floor(I_o - dI - 2.0**-16 + nu), 0, 126)
    hi = np.clip(np.floor(I_o + dI + nu), 0, 126)
    cross = a <= dy
    opp = np.where(cross, np.clip(np.floor(dI - I_o + nu), 0, 126), 0)
    sgn = np.where(y < 0, -1, 1)
    gc = grid_index(cc) * sgn  # in y's orientation
    ok = ((gc >= np.where(cross, -opp, lo)) & (gc <= hi)) | ((gc == 0) & (lo == 0))
    m = {}
    mis = grid_index(cc) != go
    m["S4a_viol"] = int((~ok).sum())
    m["S4_maxstep"] = int(np.abs(grid_index(cc) - go).max())
    m["S4_share"] = float(mis.mean())
    # S4b / S4c: conditional mismatch probability given the reference's y and the noise: the candidate's deviation in
    # grid units ~ N(0, sig_I^2) moves the code iff it crosses the next rounding boundary up (1 - phi) or down (phi)
    phi = F - np.floor(F)
    ulp_y = E4._grid_ulp(np.maximum(a, 2.0**-12))
    am = np.abs(x).reshape(-1, x.shape[-1]).argmax(-1)
    sig_amax = sig_x.reshape(-1, x.shape[-1])[np.arange(am.size), am].reshape(
        x.shape[:-1]
    )
    sig_r = sig_amax / np.maximum(amax, float(quant.AMAX_FLOOR))
    sig_I = np.maximum(
        np.sqrt((sig_x * r[..., None]) ** 2 + (y * sig_r[..., None]) ** 2) / ulp_y,
        1e-300,
    )
    up_possible = k_o < 126
    if bias_x is None:
        mu_I = 0.0
    else:
        # with c16: the candidate's KNOWN mean deviation in grid units, magnitude orientation: the fold
        # shift r delta_x plus the row-scale change from the amax element's shift (r ~ 1 / amax)
        b_am = bias_x.reshape(-1, x.shape[-1])[np.arange(am.size), am].reshape(
            x.shape[:-1]
        )
        x_am = x.reshape(-1, x.shape[-1])[np.arange(am.size), am].reshape(x.shape[:-1])
        dr = (
            -np.sign(x_am) * b_am / np.maximum(amax, float(quant.AMAX_FLOOR))
        )  # delta r / r
        mu_I = np.sign(y) * (bias_x * r[..., None] + y * dr[..., None]) / ulp_y
        m_mu = np.abs(mu_I)
        m.update(S4_shift_I_max=float(m_mu.max()), S4_shift_I_mean=float(m_mu.mean()))
    p_e = np.where(up_possible, 1 - _phi((1 - phi - mu_I) / sig_I), 0.0) + _phi(
        (-phi - mu_I) / sig_I
    )
    cnt_h = mis.reshape(H, -1).sum(1)
    mu_h = p_e.reshape(H, -1).sum(1)
    m["S4b"] = float((cnt_h / bern_limit(KAPPA * mu_h)).max())  # per head, <= 1 passes
    m["S4b_head_share_max"] = float((cnt_h / mis[0].size).max())
    m["_mu"], m["_cnt"] = float(mu_h.sum()), int(cnt_h.sum())
    m["S4_mu_share"] = float(p_e.mean())
    m["S4_real_over_mu_headmax"] = float((cnt_h / np.maximum(mu_h, 1e-30)).max())
    kp = np.arange(x.shape[-1]) % 4
    m["S4_keypos_share"] = [float(mis[..., kp == i].mean()) for i in range(4)]
    m["dI_p50"], m["dI_p99"], m["dI_max"] = (
        float(np.quantile(dI, 0.5)),
        float(np.quantile(dI, 0.99)),
        float(dI.max()),
    )
    # value gates
    dec = quant.decode_rows(cc, cs)
    d = np.abs(dec - x)
    Ex = dy / r[..., None]  # x units
    tiny = 2.0**-12 * inv_r[..., None]
    u = quant.ulp8(np.maximum(np.abs(x) + Ex, tiny), inv_r)
    u0 = quant.ulp8(np.maximum(np.abs(x), tiny), inv_r)
    m["S1"] = float((d / (5e-4 + 3 * u + Ex)).max())
    dom = 3 * u >= 5e-4
    m["S2"] = float((np.maximum(d - Ex, 0) / u)[dom].max()) if dom.any() else 0.0
    m["S3"] = float(np.sqrt(np.mean((d / u) ** 2)))
    dom0 = 3 * u0 >= 5e-4
    m["S2_draft"] = float((d / u0)[dom0].max()) if dom0.any() else 0.0
    m["S3_draft"] = float(np.sqrt(np.mean((d / u0) ** 2)))
    q = quant.TABLE64[cc]
    sq2 = (q * q).sum(-1)
    cs64 = cs.astype(np.float64)
    if fit == "lsq":
        # s = inv_r sum y q / sum q^2 with the candidate's codes q and the reference's y. The candidate's y_c
        # differs by <= dy per element and its inv_r by <= rho relative, so |s_c / s_exp - 1| <= rho + sum |q| dy /
        # sum y q + the kernel arithmetic: FP32 partial sums of non-negative terms + adds (<= 2^-19.9 relative),
        # rcp.approx (1 ulp) and two FMULs (2^-18 covers them; the norm fit's sqrt halves its sums' share: 2^-20),
        # plus, where a kernel rounds y to FP16 before the y q products (gdp_stages.FP8_LSQ_Y16_T):
        # <= 2^-12 relative on sum y q (every y q >= 0). Bound term 2^-12 + 2^-18, far inside the S5 limit 2^-9.
        syq = (y * q).sum(-1)
        s_exp = np.where(sq2 > 0, inv_r * syq / np.where(sq2 > 0, sq2, 1.0), inv_r)
        m["S5"] = float(np.abs(cs64 / s_exp - 1).max())
        m["S5_bound_max"] = float(
            (
                rho
                + (np.abs(q) * dy).sum(-1) / np.maximum(syq, 1e-300)
                + 2.0**-12
                + 2.0**-18
            ).max()
        )
    else:
        s_exp = np.where(
            sq2 > 0,
            inv_r * np.sqrt((y * y).sum(-1) / np.where(sq2 > 0, sq2, 1.0)),
            inv_r,
        )
        m["S5"] = float(np.abs(cs64 / s_exp - 1).max())
        sy2 = np.maximum((y * y).sum(-1), 1e-300)
        m["S5_bound_max"] = float(
            (
                rho
                + ((np.abs(y) * dy).sum(-1) + 0.5 * (dy * dy).sum(-1)) / sy2
                + 2.0**-20
            ).max()
        )
    m["scale_ok"] = int(np.isfinite(cs64).all() and (cs64 > 0).all())
    m["c_dev_max"] = float(np.abs(qd["c"] - 1).max())
    return m, dict(cnt_h=cnt_h, mu_h=mu_h)


# ------------------------------------------------------------------------------------------------ conv role
TANH_REL = (
    2.0**-11 + 2.0**-24
)  # PTX: tanh.approx.f32 max relative error 2^-11 (+ the FP32 result rounding)
RSQ_REL = 2.0**-22.9  # MUFU.RSQ, exhaustive table (exhaustive over FP32): <= 2^-22.94
SILU_D1 = 1.1  # max |silu'(z)| = 1.0998


def conv_value_bound(z, zabs, scale_mul):
    """Per-element bound eps on |v_c - v_o| for the conv's normalized rows (declared arithmetic): z, zabs
    FP64 [..., 128] (pre-activation, sum_j |w_j s_j|), scale_mul 1 (K) or the attention scale (Q). Returns (v_o, eps).
    The attention scale may be NEGATIVE (the op accepts any finite |scale| <= 1 on the FP8 path, and a sign
    flip of q is exact): v carries the sign, the bound eps uses |scale_mul| (it must be >= 0; a negative eps would make
    every interval of the row / fixed-grid gates empty or inverted). scale_mul = 0 gives v = 0 and eps = 0."""
    h = 0.5 * z
    y = z * (0.5 + 0.5 * np.tanh(h))
    Ez = (
        3 * 2.0**-24 * zabs * (1 + 2.0**-20)
    )  # 3 FMA roundings (BF16 x BF16 products exact)
    Ey = (
        SILU_D1 * Ez
        + TANH_REL
        * (np.abs(h) + 0.5 * Ez)
        * np.minimum(1.0, np.abs(np.tanh(h)) + 0.5 * Ez)
        + 2.0**-23 * (np.abs(y) + np.abs(h))
        + 2.0**-140
    )  # MUFU.TANH, FMA rounding, FTZ crumbs
    S = (y * y).sum(-1, keepdims=True) + R.EPS
    dS = (2 * np.abs(y) * Ey + Ey * Ey).sum(-1, keepdims=True) * (
        1 + 2.0**-20
    ) + 2.0**-17 * (
        ((np.abs(y) + Ey) ** 2).sum(-1, keepdims=True) + R.EPS
    )  # 128-term FP32 sum + eps add
    rel = dS / S
    dN = (
        0.5 * rel * (1 + rel) / np.maximum(1 - rel, 0.5) + RSQ_REL + 2.0**-24
    )  # 1/sqrt, RSQ, rsqrt x scale
    N = np.sqrt(S)
    v = scale_mul * y / N
    eps = abs(scale_mul) * (Ey * (1 + dN) + np.abs(y) * dN) / N * (
        1 + 2.0**-20
    ) + 2.0**-23 * np.abs(v)
    return v, eps


def _rn_index(a):
    I, _ = cont_index(a)
    return I


def conv_row_gate_fixed(v, eps, cand):
    """The fixed-grid K / Q contract (Contract kq="e4m3_fixed"): one stored tensor on the constant E4M3 grid (scale
    fl32(1/448), no row amax). conv_row_gate's interval construction with r_o = 448 exactly (no rate uncertainty):
        y = v r_o,  dy = (r_o eps)(1 + 2^-20) + 2^-22 |y|   (the declared conv arithmetic, plus the FP32 roundings of
                                                              fl(inv_norm x 448) and of the product)
    lo / hi / cross / opposite sign as conv_row_gate; reference codes RNE(fl32(v 448)); the stored scale must equal
    fl32(1/448) bit for bit (scale 0, else inf). SATURATION FAILS: a value whose interval lies above the largest code
    (|y| - dy > 448: e.g. |q| > 1 from an attention scale > 1) is a violation whatever code was stored (the lo / hi
    clip at code index 126 would otherwise accept the saturated code)."""
    m = {}
    r_o = 448.0
    y = v * r_o
    dy = (r_o * eps) * (1 + 2.0**-20) + 2.0**-22 * np.abs(y)
    a = np.abs(y)
    lo = np.clip(np.ceil(_rn_index(np.maximum(a - dy, 0.0)) - 0.5), 0, 126)
    hi = np.clip(np.floor(_rn_index(a + dy) + 0.5), 0, 126)
    cross = a <= dy
    opp = np.where(
        cross, np.clip(np.floor(_rn_index(np.maximum(dy - a, 0.0)) + 0.5), 0, 126), 0
    )
    codes = cand.codes.numpy()
    gc = grid_index(codes) * np.where(y < 0, -1, 1)
    ok = (
        ((gc >= np.where(cross, -opp, lo)) & (gc <= hi))
        | ((gc == 0) & (lo == 0))
        | ((gc == 0) & cross)
    )
    sat = (a - dy) > 448.0
    ok &= ~sat
    oc = R.quantize_rows_fixed(v)[0]
    m["viol"] = int((~ok).sum())
    m["sat"] = int(sat.sum())
    m["mis_share"] = float((grid_index(codes) != grid_index(oc)).mean())
    m["adjacent_max"] = int(np.abs(grid_index(codes) - grid_index(oc)).max())
    s_c = cand.scale.numpy().astype(np.float32)
    s_fix = np.float32(R.KQ_FIXED_SCALE)
    m["scale"] = (
        0.0
        if bool((s_c.view(np.int32) == s_fix.view(np.int32)).all())
        else float("inf")
    )
    m["scale_rel_max"] = float(np.abs(s_c.astype(np.float64) / float(s_fix) - 1).max())
    m["scale_bound_max"] = 0.0
    m["interval_wide_share"] = float((hi - lo > 0).mean())
    return m


def conv_row_gate(v, eps, cand, fixed=False):
    """RNE contract of one stored tensor (K rows [n, H, 3, 128] or Q rows [n, H, 128]) against the pre-store FP64 value
    v with the arithmetic bound eps. cand: F8 (codes + scales). Returns metrics. fixed: the
    contract's constant grid (conv_row_gate_fixed)."""
    if fixed and isinstance(cand, R.F8):
        return conv_row_gate_fixed(v, eps, cand)
    m = {}
    floor = float(quant.AMAX_FLOOR)
    amax = np.abs(v).max(-1)
    den = np.maximum(amax, floor)
    rho_a = np.max(eps, -1) / den
    rho = rho_a * (1 + 2 * rho_a) + 2.0**-22  # |r_c / r_o - 1|
    r_o = 448.0 / den
    y = v * r_o[..., None]
    dy = (r_o[..., None] * eps * (1 + rho[..., None]) + np.abs(y) * rho[..., None]) * (
        1 + 2.0**-20
    ) + 2.0**-22 * np.abs(y)
    a = np.abs(y)
    lo = np.clip(np.ceil(_rn_index(np.maximum(a - dy, 0.0)) - 0.5), 0, 126)
    hi = np.clip(np.floor(_rn_index(a + dy) + 0.5), 0, 126)
    cross = a <= dy
    opp = np.where(
        cross, np.clip(np.floor(_rn_index(np.maximum(dy - a, 0.0)) + 0.5), 0, 126), 0
    )
    codes = cand.codes.numpy()
    gc = grid_index(codes) * np.where(y < 0, -1, 1)
    ok = (
        ((gc >= np.where(cross, -opp, lo)) & (gc <= hi))
        | ((gc == 0) & (lo == 0))
        | ((gc == 0) & cross)
    )
    oc = quant.quantize_rows(v, mode="rn")[0]  # the reference's RNE codes of fl32(v)
    m["viol"] = int((~ok).sum())
    m["mis_share"] = float((grid_index(codes) != grid_index(oc)).mean())
    m["adjacent_max"] = int(np.abs(grid_index(codes) - grid_index(oc)).max())
    s_c = cand.scale.numpy().astype(np.float64)
    s_o = den / 448.0
    rho_s = rho_a * (1 + 2 * rho_a) + 2.0**-22
    m["scale"] = (
        float((np.abs(s_c / s_o - 1) / rho_s).max())
        if np.isfinite(s_c).all()
        else float("inf")
    )
    m["scale_rel_max"] = float(np.abs(s_c / s_o - 1).max())
    m["scale_bound_max"] = float(rho_s.max())
    m["interval_wide_share"] = float((hi - lo > 0).mean())
    return m


def conv_gate(rec, cand, args, scale, fixed=False, q_full=False):
    """Conv-role K / Q gate: K from the candidate's K ring (the written positions), Q from
    cand['kq_st'][slot][1]; both against the reference's pre-store values within the declared conv arithmetic.
    q_full (Contract.q_full): Q's stored codes are the unit-q codes (scale_mul 1, judged on the constant grid
    fl32(1/448) exactly as K; kq_st's Q holds the codes with that code-grid scale); the attention scale is the GDP's
    per-layer constant, judged through the GDP role (kq_dec decodes Q with R.q_grid_scale(scale))."""
    (
        x,
        ab,
        cw,
        conv_state,
        csi,
        gp,
        state,
        k_ring,
        u_ring,
        g_ring,
        sidx,
        base,
        hist,
        valid,
    ) = args
    heads = gp.shape[1]
    ring = k_ring.shape[2]
    out = dict(
        KQ_viol=0,
        KQ_scale=0.0,
        K_mis_share=0.0,
        Q_mis_share=0.0,
        KQ_missing=0,
        KQ_adjacent_max=0,
        KQ_scale_rel_max=0.0,
        KQ_scale_bound_max=0.0,
        KQ_wide_share=0.0,
    )
    if fixed:
        out["KQ_sat"] = 0
    kq_st = cand.get("kq_st")
    shares = {"K": [], "Q": []}
    for r_ in range(sidx.shape[0]):
        s = int(sidx[r_])
        n = int(valid[r_])
        if s < 0 or n == 0:
            continue
        b, p = int(base[r_]), int(hist[r_])
        z, za = rec["conv_z"][s].numpy(), rec["conv_zabs"][s].numpy()
        kz = (
            z[:, heads * 3 * 64 : heads * 3 * (64 + 128)]
            .reshape(n, 3, heads, 128)
            .transpose(0, 2, 1, 3)
        )
        kza = (
            za[:, heads * 3 * 64 : heads * 3 * (64 + 128)]
            .reshape(n, 3, heads, 128)
            .transpose(0, 2, 1, 3)
        )
        qz = z[:, heads * 3 * (64 + 128) :].reshape(n, heads, 128)
        qza = za[:, heads * 3 * (64 + 128) :].reshape(n, heads, 128)
        kv, ke = conv_value_bound(kz, kza, 1.0)
        qv, qe = conv_value_bound(qz, qza, 1.0 if q_full else scale)
        q_pre = rec["q_unit_pre"][s] if q_full else rec["q_pre"][s]
        assert (
            np.abs(kv - rec["k_pre"][s].numpy()).max() <= 1e-12
            and np.abs(qv - q_pre.numpy()).max() <= 1e-12
        )
        pos = [(b + p + t) % ring for t in range(n)]
        kr = cand["k_ring"]
        kc = (
            R.F8(
                kr.codes[s][:, pos].transpose(0, 1), kr.scale[s][:, pos].transpose(0, 1)
            )
            if isinstance(kr, R.F8)
            else kr[s][:, pos].transpose(0, 1)
        )
        items = [("K", kv, ke, kc)]
        if kq_st is None or s not in kq_st:
            out["KQ_missing"] = 1
        else:
            items.append(("Q", qv, qe, kq_st[s][1]))
        for name, v, e, c in items:
            g = conv_row_gate(v, e, c, fixed=fixed)
            out["KQ_viol"] += g["viol"]
            if "sat" in g:
                out["KQ_sat"] += g["sat"]
            out["KQ_scale"] = _worst(out["KQ_scale"], g["scale"])
            shares[name].append(g["mis_share"])
            for k_src, k_dst in (
                ("adjacent_max", "KQ_adjacent_max"),
                ("scale_rel_max", "KQ_scale_rel_max"),
                ("scale_bound_max", "KQ_scale_bound_max"),
                ("interval_wide_share", "KQ_wide_share"),
            ):
                if k_src in g:
                    out[k_dst] = _worst(out[k_dst], g[k_src])
    out["K_mis_share"] = float(np.mean(shares["K"])) if shares["K"] else 0.0
    out["Q_mis_share"] = float(np.mean(shares["Q"])) if shares["Q"] else 0.0
    return out


def judge(
    args,
    before,
    cand,
    *,
    seed,
    contract,
    scale=128**-0.5,
    flush_min=9,
    arith=DECLARED_ARITH,
    conv_role=True,
):
    """Per-step judge. args: reference_step positional args built on `before` (the candidate's input buffers).
    cand: dict(state, k_ring, u_ring, g_ring, out[, kq_dec]) the candidate's results; kq_dec {slot: (K, Q)} = the
    decoded K / Q the candidate's GDP read (the conv's stores), fed to the reference's U / out window (GDP role); kq_st
    {slot: (K, Q) as stored} for the conv-role gate (K from the K ring, Q from kq_st). conv_role=False
    skips the conv-role gate (candidates without the conv's Q bytes; such a judgement is GDP-role only). Returns a metrics dict."""
    (
        x,
        ab,
        cw,
        conv_state,
        csi,
        gp,
        state,
        k_ring,
        u_ring,
        g_ring,
        sidx,
        base,
        hist,
        valid,
    ) = args
    rec = {}
    kw = dict(scale=scale, seed=seed, contract=contract, flush_min=flush_min)
    ref = R.reference_step(*args, record=rec, **kw)
    m = dict(flushed=0)
    st_fp8 = isinstance(state, R.F8)
    flushed = sorted(rec.get("fold", {}))
    pool = state.shape[0]
    keep = [s for s in range(pool) if s not in flushed]
    if st_fp8:
        m["S0"] = int(
            torch.equal(cand["state"].codes[keep], state.codes[keep])
            and torch.equal(
                cand["state"].scale[keep].view(torch.int32),
                state.scale[keep].view(torch.int32),
            )
        )
    else:
        m["S0"] = int(
            torch.equal(
                cand["state"][keep].view(torch.int16), state[keep].view(torch.int16)
            )
        )
    window = {}
    agg = {}
    for s in flushed:
        r_ = [i for i in range(sidx.shape[0]) if int(sidx[i]) == s][0]
        b, p = int(base[r_]), int(hist[r_])
        xf = rec["fold"][s].numpy()
        E, sig = fold_bound(before, s, b, p, xf, arith, st_fp8)
        bx, bvar = c16_shift(before, s, b, p, arith)  # None unless c16 declared
        if bvar is not None:
            sig = np.sqrt(sig * sig + bvar)
        mm, hh = state_gates(
            xf,
            rec["qdiag"][s],
            ref["state"].codes[s].numpy(),
            cand["state"].codes[s].numpy(),
            cand["state"].scale[s].numpy(),
            E,
            sig,
            R._rbits(seed),
            fit=contract.state_fit,
            bias_x=bx,
        )
        agg["_mu_sum"] = agg.get("_mu_sum", 0.0) + mm.pop("_mu")
        agg["_cnt_sum"] = agg.get("_cnt_sum", 0) + mm.pop("_cnt")
        for k, v in mm.items():
            if isinstance(v, list):
                agg.setdefault(k, []).append(v)
            else:
                agg[k] = (
                    _worst(agg.get(k, -np.inf), v)
                    if k != "scale_ok"
                    else min(agg.get(k, 1), v)
                )
        agg.setdefault("_share_sum", 0.0)
        agg["_share_sum"] += mm["S4_share"]
        window[s] = cand["state"][s].decoded() if st_fp8 else cand["state"][s].double()
        m["flushed"] += 1
    if m["flushed"]:
        mu, cnt = agg.pop("_mu_sum"), agg.pop("_cnt_sum")
        m["S4c"] = float(cnt / bern_limit(KAPPA * mu))  # <= 1 passes (launch aggregate)
        m["S4c_real_over_mu"] = float(cnt / max(mu, 1e-30))
        m["S4c_cnt"], m["S4c_mu"] = cnt, mu
    for k, v in agg.items():
        if k == "_share_sum":
            m["S4_share_mean"] = v / max(1, m["flushed"])
        elif isinstance(v, list):
            m[k] = [float(np.mean([vv[i] for vv in v])) for i in range(4)]
        else:
            m[k] = v
    # U and out from the candidate's stored checkpoint; U against the reference's PRE-STORE U
    rec45 = {}
    ref45 = R.reference_step(
        *args,
        window_state=window or None,
        record=rec45,
        window_kq=cand.get("kq_dec"),
        **kw,
    )
    ring = g_ring.shape[2]
    u_c, u_rat, o_rat, g_d, g_ref, k_mis = _dec(cand["u_ring"]), 0.0, 0.0, 0.0, 0.0, 0
    for r_ in range(sidx.shape[0]):
        s = int(sidx[r_])
        n = int(valid[r_])
        if s < 0 or n == 0:
            continue
        b, p = int(base[r_]), int(hist[r_])
        up = rec45["u_pre"][s].numpy()  # [n, H, 3, 64]
        for t in range(n):
            pos = (b + p + t) % ring
            uc = u_c[s][:, pos]  # [H, 3, 64]
            ur = up[t]
            if contract.u == "e4m3":
                half = 0.5 * (1 + 2.0**-6) * quant.ulp8(ur, quant.rn_scale(ur))
            else:
                half = 2.0**-11 * np.abs(ur) + 2.0**-25
            u_rat = _worst(
                u_rat,
                float((np.abs(uc - ur) / (U_B[0] + U_B[1] * np.abs(ur) + half)).max())
                if np.isfinite(uc).all()
                else math.inf,
            )
            gr = ref45["g_ring"][s][:, pos].double()
            gc = cand["g_ring"][s][:, pos].double()
            g_d = _worst(
                g_d,
                float((gc - gr).abs().max()) if torch.isfinite(gc).all() else math.inf,
            )
            g_ref = max(g_ref, float(gr.abs().max()))
        oc, oo = cand["out"][r_, :n].double(), ref45["out"][r_, :n]
        o_rat = _worst(
            o_rat,
            float(((oc - oo).abs() / (OUT_B[0] + OUT_B[1] * oo.abs())).max())
            if torch.isfinite(oc).all()
            else math.inf,
        )
        if isinstance(cand["k_ring"], R.F8):
            for t in range(n):
                pos = (b + p + t) % ring
                k_mis += int(
                    (
                        cand["k_ring"].codes[s][:, pos]
                        != ref45["k_ring"].codes[s][:, pos]
                    ).sum()
                )
    # g history: the 16-bit tests' rule (TOL g_ring 1e-6): max |d| / max |ref| over the step's written ring slots
    m["U"], m["out"], m["g_abs"], m["k_code_mismatch"] = (
        u_rat,
        o_rat,
        g_d / max(g_ref, 1e-30),
        k_mis,
    )
    if conv_role:
        m.update(
            conv_gate(
                rec,
                cand,
                args,
                scale,
                fixed=contract.kq == "e4m3_fixed",
                q_full=contract.q_full,
            )
        )
    m["conv_role"] = int(conv_role)
    return m


def _over(v, limit):
    """v fails a `<= limit` gate: above the limit, or NaN."""
    return not v <= limit


def verdict(m, g_gate=True):
    """Failing gate names of one step's metrics (empty = pass). g_gate=False: the g-history rule is report-only. A NaN
    metric fails its gate."""
    f = []
    if m.get("S0", 1) != 1:
        f.append("S0")
    if m.get("flushed", 0):
        for k in ("S1", "S2", "S3", "S4b", "S4c", "S5"):
            if _over(m[k], LIMITS[k]):
                f.append(k)
        if _over(m["S4a_viol"], 0):
            f.append("S4a")
        if m.get("scale_ok", 1) != 1:
            f.append("scale")
    if _over(m["out"], LIMITS["out"]):
        f.append("out")
    if _over(m["U"], LIMITS["U"]):
        f.append("U")
    if g_gate and _over(m["g_abs"], G_ABS):
        f.append("g")
    if m.get("conv_role", 0):
        if m["KQ_missing"] or _over(m["KQ_viol"], 0) or _over(m["KQ_scale"], 1.0):
            f.append("KQ")
    return f
