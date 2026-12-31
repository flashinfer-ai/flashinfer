# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FP8 standard (fp8_reference/standard.py) on the CPU: the FP64 reference judged against itself passes, and a
non-finite value in a candidate's active outputs or written U rows fails its gate (it must not be hidden by a max that
drops NaN)."""

from __future__ import annotations

import math

import pytest

from fp8_reference import bits_fixture as BF
from fp8_reference import reference as R
from fp8_reference import standard as S

ARGS = (
    "x",
    "ab",
    "conv_weight",
    "conv_state",
    "conv_state_indices",
    "gate_params",
    "state",
    "k_ring",
    "u_ring",
    "g_ring",
    "state_indices",
    "base",
    "hist_len",
    "valid_len",
)
SCALE = 128**-0.5


@pytest.fixture(scope="module")
def judged():
    """(judge(candidate) -> metrics, the reference's own results as a candidate, the step's written U ring slot) on the
    exact-fold fixture (batch 1, T1, one flushing request)."""
    inp = BF.step_inputs(*BF.fixture_rows())
    args = tuple(inp[n] for n in ARGS)
    ref = R.reference_step(*args, scale=SCALE, seed=inp["seed"], contract=R.FP8)
    cand = {n: ref[n] for n in ("state", "k_ring", "u_ring", "g_ring", "out")}
    pre = {n: inp[n] for n in ("conv_state", "state", "k_ring", "u_ring", "g_ring")}
    pos = int(inp["base"][0] + inp["hist_len"][0]) % inp["u_ring"].codes.shape[2]
    judge = lambda c: S.judge(
        args,
        pre,
        c,
        seed=inp["seed"],
        contract=R.FP8,
        scale=SCALE,  # noqa: E731
        conv_role=False,
    )
    return judge, cand, pos


def test_reference_passes(judged):
    judge, cand, _ = judged
    assert S.verdict(judge(cand)) == []


def test_nan_out_fails(judged):
    judge, cand, _ = judged
    out = cand["out"].clone()
    out[0, 0, 0, 0] = float("nan")
    m = judge(dict(cand, out=out))
    assert m["out"] == math.inf and "out" in S.verdict(m)


def test_nan_u_row_fails(judged):
    judge, cand, pos = judged
    u = R.F8(cand["u_ring"].codes.clone(), cand["u_ring"].scale.clone())
    u.codes[0, 0, pos, 0, 0] = 0x7F  # the E4M3 NaN code in the step's written U row
    m = judge(dict(cand, u_ring=u))
    assert m["U"] == math.inf and "U" in S.verdict(m)


@pytest.mark.parametrize("gate", ["out", "U", "g_abs"])
def test_verdict_fails_nan_metric(judged, gate):
    judge, cand, _ = judged
    m = judge(cand)
    m[gate] = float("nan")
    assert ("g" if gate == "g_abs" else gate) in S.verdict(m)
