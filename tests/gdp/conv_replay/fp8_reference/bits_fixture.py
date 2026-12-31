# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact-fold fixture for the FP8 checkpoint-bits check: a flushing step whose FP32 fold value is exact for ANY
correct fold (every operand a power of two times a <= 4-significant-bit E4M3 value, one non-zero history term, decay 1),
and whose row amax is 448 * s_old (s_old a power of two), so r = 1 / s_old, inv_r = s_old and y = x / s_old are exact.
The stored codes are then fully determined by the SR model and the seed word; the stored scale is the norm fit
inv_r * sqrt(sum y^2 / sum q^2) up to the kernel's FP32 summation order (checked to 2^-20 relative).

Rows (dv) of the fixture checkpoint (head 0; every head identical):
  row 0       generic: key 0 = +448 (amax carrier, k code 0 so no history term), keys 1.. random normal-range old codes
              + a history term of random E4M3 fraction
  row 1       amax ties: keys 0, 17, 64 = +448, key 99 = -448 (s_old 2^-8)
  row 2       zero row: old codes 0, u = 0 -> codes 0, scale 2^-117 (the small-amax floor, 1 / r)
  row 3       tiny row: s_old = 2^-118 (amax 448 * 2^-118 < 448 * 2^-117): r capped at 2^117, codes = old codes moved
              down 1 binade (odd subnormal codes land between grid points: SR in the subnormal band), no history
              term
  row 4       subnormal row: key 0 = 448; other keys old subnormal codes (k * 2^-9) + history fractions of 2^-9
  row 5       negative amax: key 0 = -448
  rows 6..63  generic rows with s_old in 2^-12 .. 2^0
Ring entries: history slot 0 (update 0) has K codes kc[key] (scale 2^-4) and U codes uc[row] (scale 2^-10); every
other history update is k = 0, u = 0; g = 0 on every history slot (decay 1, weights 1).
"""

from __future__ import annotations

import numpy as np
import torch

from . import quant
from .reference import F8

DK, DV, NU = 128, 64, 3
E = quant.e4m3
S_K, S_U = 2.0**-4, 2.0**-10
# The fixed-grid K contract (every K-history row scale fl32(1/448)). The fixture's history term stays exact if the
# history weight c = fl32(fl32(s_k 2^8) s_u) (the declared flush weight with decay 1, w = 1) is the SAME power of two as
# with (2^-4, 2^-10), c = 2^-6: s_k = fl32(1/448) and s_u = the FP32 value found below with fl32(fl32(s_k 2^8) s_u) ==
# 2^-6 exactly. Then D = FP16(c u_code) and the fold term c u_code code_k 2^-8 are exact, so x (fold_rows) is the same
# FP32 value for any correct fold of the declared arithmetic (the FP64 product s_k s_u differs from c by < 2^-24
# relative: the fixture judges the declared form).
S_K_FIXED = float(np.float32(1.0 / 448.0))
C_HIST = 2.0**-6


def _solve_s_u_fixed():
    a = np.float32(np.float32(S_K_FIXED) * np.float32(256.0))
    s = np.float32(C_HIST / float(a))
    for cand in (
        s,
        np.nextafter(s, np.float32(1)),
        np.nextafter(s, np.float32(0)),
        np.nextafter(np.nextafter(s, np.float32(1)), np.float32(1)),
        np.nextafter(np.nextafter(s, np.float32(0)), np.float32(0)),
    ):
        if float(np.float32(a * cand)) == C_HIST:
            return float(cand)
    raise AssertionError("no FP32 s_u gives a power-of-two history weight")


S_U_FIXED = _solve_s_u_fixed()


def ring_scales(kq="row"):
    """(s_k, s_u) of the fixture's history entry: the row contract's powers of two, or the fixed-grid contract's
    (fl32(1/448), S_U_FIXED); both give the history weight c = 2^-6."""
    return (S_K, S_U) if kq == "row" else (S_K_FIXED, S_U_FIXED)


# Seeds of the bits check (the call's seed tensor; rbits = low 32 bits): the fixture default, zero, all ones, one half
# alone (lo / hi), single low bits whose bit reversal is high (0x8001 patterns), bits only above a 13-bit mask
# (0xE000E000), a high word that must be ignored, and a mid-range random word.
BITS_SEEDS = (
    7,
    0,
    -1,
    0x0000FFFF,
    0xFFFF0000,
    0x80018001,
    0x00018000,
    0xE000E000,
    (1 << 32) + 0x6B2A9E08,
    0x9E086B2A,
)


def _code(v):
    return int(E.rn_bits(np.float32(v)))


def fixture_rows(seed=20261201):
    """(q_old codes [64,128] uint8, s_old [64] float, kc [128] uint8, uc [64] uint8). Exactness asserted in fold_rows."""
    rng = np.random.default_rng(seed)
    normal_codes = [
        c for c in range(0x38, 0x58)
    ]  # 1.0 .. 15.0 (normal range, 4 significant bits)
    q_old = np.zeros((DV, DK), np.uint8)
    s_old = np.zeros(DV)
    for v in range(DV):
        q_old[v] = rng.choice(normal_codes, DK) | (rng.integers(0, 2, DK) << 7).astype(
            np.uint8
        )
        s_old[v] = 2.0**-8 if v < 6 else 2.0 ** int(rng.integers(-12, 1))
        q_old[v, 0] = 0x7E  # +448: the amax carrier
    q_old[1, [17, 64]] = 0x7E
    q_old[1, 99] = 0xFE
    q_old[2] = 0
    q_old[3] = rng.choice(
        [c for c in range(0x02, 0x40)], DK
    )  # >= 2^-8 so x = val * 2^-118 >= 2^-126
    q_old[3, 0] = 0x7E
    q_old[4, 1:] = rng.integers(1, 8, DK - 1) | (
        rng.integers(0, 2, DK - 1) << 7
    )  # subnormal codes k * 2^-9
    q_old[5, 0] = 0xFE
    s_old[3] = 2.0**-118
    # history term delta[v, k] = val(kc[k]) * S_K * val(uc[v]) * S_U, sized to a fraction of the row's grid step
    kc = np.array(
        [
            _code((1 + int(rng.integers(0, 8)) / 8) * 2.0 ** int(rng.integers(-2, 1)))
            for _ in range(DK)
        ],
        np.uint8,
    )
    kc |= (rng.integers(0, 2, DK) << 7).astype(np.uint8)
    kc[[0, 17, 64, 99]] = 0  # amax carriers / ties: no history term
    uc = np.zeros(DV, np.uint8)
    for v in range(DV):
        # target |delta| ~ 0.05 .. 0.4 of the grid step at |y| ~ 4 (ulp 0.5) in normalized coordinates
        target = 0.1 * s_old[v] / (S_K * S_U)
        if v == 4:
            target = (
                2.0**-9 * 0.4 * s_old[v] / (S_K * S_U)
            )  # fractions of the subnormal spacing
        uc[v] = _code(target * 2.0 ** float(rng.uniform(-1, 1)))
    uc[2] = uc[3] = 0
    return q_old, s_old, kc, uc


def fold_rows(q_old, s_old, kc, uc):
    """The exact fold x [64, 128] (FP64; asserted exact in FP32) and y = x * r (asserted exact)."""
    old = E.TABLE_F32[q_old].astype(np.float64) * s_old[:, None]
    # = (u_code s_u) (k_code s_k) with c = fl32(fl32(s_k 2^8) s_u) = 2^-6 for either contract (ring_scales): the
    # declared flush weight, exact
    delta = (E.TABLE_F32[uc].astype(np.float64) * C_HIST)[:, None] * (
        E.TABLE_F32[kc].astype(np.float64) * 2.0**-8
    )[None, :]
    x = old + delta
    assert np.array_equal(x.astype(np.float32).astype(np.float64), x), (
        "fold not exact in FP32"
    )
    assert (np.abs(x[x != 0]) >= 2.0**-126).all(), (
        "FP32 subnormal fold value (FTZ-sensitive)"
    )
    codes, scale, d = quant.quantize_rows(x, mode="sr", rbits=0, norm=True, diag=True)
    r = d["r"].astype(np.float64)
    assert np.array_equal(d["y"].astype(np.float64), x * r[:, None]), "y not exact"
    return x


def expected(x, seed, *, mode="sr", norm=True):
    """(codes [64,128], scale [64]) the check demands for the call's seed (rbits = seed mod 2^32), norm fit."""
    return quant.quantize_rows(x, mode=mode, rbits=int(seed) & 0xFFFFFFFF, norm=norm)


def canonical(codes):
    """Codes with negative zero (0x80) folded onto +0: a stored -0 is the same value."""
    c = np.asarray(codes).copy()
    c[c == 0x80] = 0
    return c


def compare(got_codes, got_scale, want_codes, want_scale, scale_rtol=2.0**-20):
    """The comparison: codes bit-exact (+-0 equivalent), scales within scale_rtol relative."""
    codes_ok = np.array_equal(canonical(got_codes), canonical(want_codes))
    ws, gs = np.asarray(want_scale, np.float64), np.asarray(got_scale, np.float64)
    scale_ok = bool(
        np.isfinite(gs).all() and (np.abs(gs - ws) <= scale_rtol * np.abs(ws)).all()
    )
    return codes_ok and scale_ok, dict(
        codes_differ=int((canonical(got_codes) != canonical(want_codes)).sum()),
        scale_max_rel=float(np.max(np.abs(gs - ws) / np.abs(ws))),
    )


def step_inputs(
    q_old, s_old, kc, uc, *, heads=2, ring=24, base=22, flush_min=9, seed=7, kq="row"
):
    """reference_step inputs of the fixture (batch 1, pool 2, T1, one token): slot 0 flushes with P = flush_min;
    slot 1 is unused (must stay byte-identical)."""
    g = torch.Generator().manual_seed(5)
    pool, tokens = 2, 1  # batch 1
    channels = 704 * heads
    x = (0.3 * torch.randn((tokens, channels), generator=g)).to(torch.bfloat16)
    ab = torch.randn((tokens, 4 * heads), generator=g).to(torch.bfloat16)
    w = torch.rand((channels, 4), generator=g) - 0.5
    conv_weight = (w / w.norm(dim=1, keepdim=True)).to(torch.bfloat16)
    conv_state = (0.3 * torch.randn((pool + 1, 4, channels), generator=g)).to(
        torch.bfloat16
    )
    gate_params = torch.stack([torch.full((heads,), -2.0), torch.zeros(heads)]).float()
    st = F8(
        torch.full((pool, heads, DV, DK), 0x38, dtype=torch.uint8),
        torch.full((pool, heads, DV), 3.0),
    )
    st.codes[0] = torch.from_numpy(q_old)[None]
    st.scale[0] = torch.from_numpy(s_old.astype(np.float32))[None]
    kr = F8(
        torch.zeros((pool, heads, ring, NU, DK), dtype=torch.uint8),
        torch.ones((pool, heads, ring, NU)),
    )
    ur = F8(
        torch.zeros((pool, heads, ring, NU, DV), dtype=torch.uint8),
        torch.ones((pool, heads, ring, NU)),
    )
    s0 = base % ring
    s_k, s_u = ring_scales(kq)
    if kq != "row":
        kr.scale.fill_(S_K_FIXED)  # fixed-grid contract: every K row on the 1/448 grid
    kr.codes[0, :, s0, 0] = torch.from_numpy(kc)
    kr.scale[0, :, s0, 0] = s_k
    ur.codes[0, :, s0, 0] = torch.from_numpy(uc)
    ur.scale[0, :, s0, 0] = s_u
    g_ring = torch.zeros((pool, heads, ring))
    ints = lambda *v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    return dict(
        x=x,
        ab=ab,
        conv_weight=conv_weight,
        conv_state=conv_state,
        conv_state_indices=ints(1),
        gate_params=gate_params,
        state=st,
        k_ring=kr,
        u_ring=ur,
        g_ring=g_ring,
        state_indices=ints(0),
        base=ints(base),
        hist_len=ints(flush_min),
        valid_len=ints(1),
        seed=torch.tensor([seed], dtype=torch.int64),
    )


MULTI_REQUESTS = (  # (pool slot, hist_len P, base, row permutation seed or None): batch order
    (2, 9, 22, None),  # request 0: flushes, slot 2, rows as fixture_rows
    (
        0,
        10,
        5,
        77,
    ),  # request 1: flushes, slot 0, P = flush_min + 1, rows permuted (a request mix-up
    #            or slot swap changes the bits)
    (
        3,
        2,
        11,
        None,
    ),  # request 2: does not flush (P = 2): slot 3's codes / scales must stay byte-identical
)
MULTI_POOL = 5  # slot 1 and slot 4 unused (byte-identical)


def multi_rows(perm_seed):
    q_old, s_old, kc, uc = fixture_rows()
    if perm_seed is None:
        return q_old, s_old, kc, uc
    perm = np.random.default_rng(perm_seed).permutation(DV)
    return q_old[perm], s_old[perm], kc, uc[perm]


def step_inputs_multi(*, heads=80, ring=24, flush_min=9, seed=7, kq="row"):
    """Multi-request fixture: batch 3 (MULTI_REQUESTS), T1, pool 5, every head identical. Each flushing request has one non-zero
    history term (its first history entry, update 0; g = 0, decay 1), so every fold is exact (fold_rows asserts it)
    and the stored codes are a pure function of the seed word, the same in all 80 heads; the non-flushing request's
    window reads its checkpoint without storing it."""
    g = torch.Generator().manual_seed(6)
    batch, tokens = len(MULTI_REQUESTS), 1
    channels = 704 * heads
    x = (0.3 * torch.randn((batch * tokens, channels), generator=g)).to(torch.bfloat16)
    ab = torch.randn((batch * tokens, 4 * heads), generator=g).to(torch.bfloat16)
    w = torch.rand((channels, 4), generator=g) - 0.5
    conv_weight = (w / w.norm(dim=1, keepdim=True)).to(torch.bfloat16)
    conv_state = (0.3 * torch.randn((MULTI_POOL + 1, 4, channels), generator=g)).to(
        torch.bfloat16
    )
    gate_params = torch.stack([torch.full((heads,), -2.0), torch.zeros(heads)]).float()
    st = F8(
        torch.full((MULTI_POOL, heads, DV, DK), 0x38, dtype=torch.uint8),
        torch.full((MULTI_POOL, heads, DV), 3.0),
    )
    kr = F8(
        torch.zeros((MULTI_POOL, heads, ring, NU, DK), dtype=torch.uint8),
        torch.ones((MULTI_POOL, heads, ring, NU)),
    )
    ur = F8(
        torch.zeros((MULTI_POOL, heads, ring, NU, DV), dtype=torch.uint8),
        torch.ones((MULTI_POOL, heads, ring, NU)),
    )
    g_ring = torch.zeros((MULTI_POOL, heads, ring))
    xs = {}
    for slot, p, base, perm in MULTI_REQUESTS:
        q_old, s_old, kc, uc = multi_rows(perm)
        st.codes[slot] = torch.from_numpy(q_old)[None]
        st.scale[slot] = torch.from_numpy(s_old.astype(np.float32))[None]
        s0 = base % ring
        kr.codes[slot, :, s0, 0] = torch.from_numpy(kc)
        if kq != "row":
            kr.scale[slot].fill_(S_K_FIXED)  # fixed-grid contract
        kr.scale[slot, :, s0, 0] = ring_scales(kq)[0]
        ur.codes[slot, :, s0, 0] = torch.from_numpy(uc)
        ur.scale[slot, :, s0, 0] = ring_scales(kq)[1]
        if p >= flush_min:
            xs[slot] = fold_rows(q_old, s_old, kc, uc)
    ints = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    inp = dict(
        x=x,
        ab=ab,
        conv_weight=conv_weight,
        conv_state=conv_state,
        conv_state_indices=ints([r[0] + 1 for r in MULTI_REQUESTS]),
        gate_params=gate_params,
        state=st,
        k_ring=kr,
        u_ring=ur,
        g_ring=g_ring,
        state_indices=ints([r[0] for r in MULTI_REQUESTS]),
        base=ints([r[2] for r in MULTI_REQUESTS]),
        hist_len=ints([r[1] for r in MULTI_REQUESTS]),
        valid_len=ints([1] * len(MULTI_REQUESTS)),
        seed=torch.tensor([seed], dtype=torch.int64),
    )
    return inp, xs


def compare_multi(inp, xs, got_codes, got_scale, seed, scale_rtol=2.0**-20):
    """The multi-request check: every flushed slot's codes in EVERY head equal expected(x_slot, seed) (+-0 folded), scales within
    scale_rtol; every other pool slot's codes and scales byte-identical to the input. Returns (ok, detail) with the
    per-(slot, head) failures."""
    bad = []
    for slot, x in xs.items():
        wc, ws = expected(x, seed)
        for h in range(got_codes.shape[1]):
            ok, d = compare(got_codes[slot, h], got_scale[slot, h], wc, ws, scale_rtol)
            if not ok:
                bad.append((slot, h, d))
    keep = [s for s in range(got_codes.shape[0]) if s not in xs]
    untouched = bool(
        np.array_equal(np.asarray(got_codes)[keep], inp["state"].codes.numpy()[keep])
        and np.array_equal(
            np.asarray(got_scale)[keep].view(np.int32),
            inp["state"].scale.numpy()[keep].view(np.int32),
        )
    )
    return (not bad) and untouched, dict(
        failed_slot_heads=[(s, h) for s, h, _ in bad], untouched=untouched
    )
