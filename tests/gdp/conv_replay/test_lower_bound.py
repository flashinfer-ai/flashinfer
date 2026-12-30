# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gdp_conv_replay(..., lower_bound=-c): every gate's log_alpha (g) is max(g, -c) in FP32 (c = the model's decay
clamp value, as g.clamp_min(-c); cake_gated_delta_product_mtp's lower_bound convention). Against the FP64 reference with the same clamp, at a c that clamps some gate values and
not others, on the fused kernel and the separate pair, FP16 / BF16 / FP32 state; the banked layout's out equals the
canonical one's; norm-on equals gdp_gated_rmsnorm of the clamped output; a clamp that never binds gives the unclamped
bytes; bad values raise. Default tier: one or two cases per family (--full: the rest)."""

from __future__ import annotations

import math

import pytest
import torch

from fixtures import GPU, SCALE, bank_hist, bits, make_step
from test_gdp_conv_replay import TOL, compare, reference, written_masks
from test_hist_layout import HIST_NAMES, to_banked

import flashinfer.gdp_conv_replay_kernels as gdp_kernels

TOLS = {
    torch.float16: TOL,
    torch.bfloat16: dict(TOL, state=8e-3),
    torch.float32: dict(TOL, state=2e-6),
}


def _gates(step):
    """The step's FP32 g = -exp(A_log) softplus(a + dt_bias) of the active (request, token) gate values [n, H]."""
    heads = step.gate_params.shape[1]
    a_log, dt_bias = (
        step.gate_params[0].double().cpu(),
        step.gate_params[1].double().cpu(),
    )
    rows = [
        r * step.tokens + t
        for r in range(step.state_indices.shape[0])
        if int(step.state_indices[r]) >= 0
        for t in range(int(step.valid_len[r]))
    ]
    a = step.ab.double().cpu()[rows, 3 * heads :]
    return (
        -torch.exp(a_log) * torch.nn.functional.softplus(a + dt_bias, threshold=20)
    ).float()


def _clamp_value(step):
    """A c that binds on some gate values and not on others (the median |g|), with both asserted."""
    g = _gates(step)
    c = float(g.abs().median())
    assert bool((g < -c).any()) and bool((g > -c).any()), (
        "the clamp must bind on some gates and not on others"
    )
    return c


def _run(step, bufs, **kw):
    out = torch.zeros(
        (step.state_indices.shape[0], step.tokens, step.heads, 64),
        dtype=torch.bfloat16,
        device="cuda",
    )
    kw.setdefault("hist_layout", "canonical")
    kw.setdefault("enable_pdl", True)
    gdp_kernels.gdp_conv_replay(
        *step.args(bufs),
        scale=SCALE,
        out=out,
        stochastic_rounding="none",
        zero_inactive_out=True,
        **kw,
    )
    torch.cuda.synchronize()
    return out


CASES = [
    (8, 16, True, torch.float16),
    (4, 64, False, torch.bfloat16),
    (2, 32, False, torch.float32),
    pytest.param(4, 16, True, torch.bfloat16, marks=pytest.mark.slow),
    pytest.param(1, 8, True, torch.float16, marks=pytest.mark.slow),
    pytest.param(8, 64, False, torch.float16, marks=pytest.mark.slow),
    pytest.param(8, 4, False, torch.float32, marks=pytest.mark.slow),
]


@GPU
@pytest.mark.parametrize("tokens,batch,fused,dtype", CASES)
def test_lower_bound_matches_reference(tokens, batch, fused, dtype):
    step = make_step(tokens, batch, seed=8100 + tokens * 10 + batch, flush_share=0.5)
    c = _clamp_value(step)
    bufs = dict(step.mutable(), state=step.state.to(dtype))
    ref = reference(step, {"state": bufs["state"].cpu()}, g_clamp=c)
    out = _run(step, bufs, fused=fused, lower_bound=-c)
    compare(step, bufs, out, ref, tol=TOLS[dtype])
    # the clamp changes the result (it binds somewhere)
    plain = dict(step.mutable(), state=step.state.to(dtype))
    out_plain = _run(step, plain, fused=fused)
    rows = written_masks(step)[0]
    assert not torch.equal(bits(out)[rows], bits(out_plain)[rows])


@GPU
def test_lower_bound_load_first_gate_prep():
    """The separate pair's load-first gate-prep form (gate_params only 4-B aligned: no vector form) clamps too."""
    step = make_step(4, 64, seed=8150, flush_share=0.5)
    c = _clamp_value(step)
    storage = torch.empty(2 * step.heads + 1, dtype=torch.float32, device="cuda")
    params = storage[1:].view(2, step.heads)
    params.copy_(step.gate_params)
    assert params.data_ptr() % 8 == 4
    step.gate_params = params
    bufs = step.mutable()
    ref = reference(step, {"state": bufs["state"].cpu()}, g_clamp=c)
    out = _run(step, bufs, fused=False, lower_bound=-c)
    compare(step, bufs, out, ref, tol=TOLS[torch.float16])


@GPU
@pytest.mark.parametrize(
    "tokens,batch,fused",
    [(8, 16, True), pytest.param(4, 64, False, marks=pytest.mark.slow)],
)
def test_lower_bound_banked_matches_canonical(tokens, batch, fused):
    step = make_step(tokens, batch, seed=8200 + batch)
    c = _clamp_value(step)
    rows = gdp_kernels.conv_state_rows(tokens)
    bank = torch.randint(
        0,
        2,
        (batch,),
        generator=torch.Generator().manual_seed(batch),
        dtype=torch.int32,
    ).cuda()
    canon = dict(
        conv_state=step.conv_state.clone(),
        state=step.state.clone(),
        **{n: getattr(step, n).clone() for n in HIST_NAMES},
    )
    banked = dict(
        conv_state=step.conv_state.clone(),
        state=step.state.clone(),
        **to_banked(step, bank),
    )
    out_c = _run(step, canon, fused=fused, lower_bound=-c)
    args = list(
        step.args(
            {n: bank_hist(t) if n in HIST_NAMES else t for n, t in banked.items()}
        )
    )
    args[11] = step.ring_start % rows
    out_b = torch.zeros_like(out_c)
    gdp_kernels.gdp_conv_replay(
        *args,
        scale=SCALE,
        enable_pdl=True,
        out=out_b,
        stochastic_rounding="none",
        zero_inactive_out=True,
        fused=fused,
        hist_layout="banked",
        hist_bank=bank,
        lower_bound=-c,
    )
    torch.cuda.synchronize()
    assert torch.equal(bits(out_b), bits(out_c))


@GPU
@pytest.mark.parametrize(
    "tokens,batch,fused,placement",
    [
        (4, 16, True, "standalone"),
        pytest.param(4, 64, False, "epilogue_lanes", marks=pytest.mark.slow),
        pytest.param(8, 8, True, "epilogue_smem_rows", marks=pytest.mark.slow),
    ],
)
def test_lower_bound_norm_on(tokens, batch, fused, placement):
    """Norm-on with the bound writes gdp_gated_rmsnorm of the clamped output (every placement writes the same bytes)."""
    step = make_step(tokens, batch, seed=8300 + batch, padding=False, short=False)
    c = _clamp_value(step)
    g = torch.Generator(device="cuda").manual_seed(5)
    heads = step.heads
    z = (
        2.0 * torch.randn((batch * tokens, 64 * heads), generator=g, device="cuda")
    ).to(torch.bfloat16)
    weight = (1.0 + 0.5 * torch.randn(64 * heads, generator=g, device="cuda")).to(
        torch.bfloat16
    )
    plain = _run(step, step.mutable(), fused=fused, lower_bound=-c)
    normed = _run(
        step,
        step.mutable(),
        fused=fused,
        lower_bound=-c,
        gated_norm=(z, weight, 1e-5),
        gated_norm_placement=placement,
    )
    want = gdp_kernels.gdp_gated_rmsnorm(
        plain.view(batch * tokens, heads, 64),
        z.view(batch * tokens, heads, 64),
        weight,
        1e-5,
    ).view_as(plain)
    assert torch.equal(bits(normed), bits(want))


@GPU
@pytest.mark.parametrize("fused", [True, False])
def test_lower_bound_not_binding_is_unclamped(fused):
    """A bound below every gate value (lower_bound = -1e30) computes the unclamped bytes."""
    step = make_step(4, 16, seed=8400)
    a, b = step.mutable(), step.mutable()
    out_none = _run(step, a, fused=fused)
    out_big = _run(step, b, fused=fused, lower_bound=-1e30)
    assert torch.equal(bits(out_big), bits(out_none))
    for n in a:
        assert torch.equal(bits(a[n]), bits(b[n])), n


@pytest.mark.parametrize(
    "value,error",
    [
        (True, TypeError),
        ("-1.0", TypeError),
        (0, ValueError),
        (1.0, ValueError),
        (math.nan, ValueError),
        (math.inf, ValueError),
        (0.0, ValueError),
        (-0.0, ValueError),
        (-1e39, ValueError),
        (-(10**400), ValueError),
        (-1e-40, ValueError),
        (-1e-50, ValueError),
    ],
)
def test_lower_bound_rejects(value, error):
    with pytest.raises(error, match="lower_bound"):
        gdp_kernels.gdp_conv_replay(
            *([None] * 15), scale=SCALE, enable_pdl=True, lower_bound=value
        )


def test_lower_bound_accepts():
    """lower_bound L (cake_gated_delta_product_mtp's convention) reaches the kernels as their clamp c = -L; None and
    -inf mean no bound."""
    from flashinfer.gdp_conv_replay_kernels.host import check_lower_bound

    assert check_lower_bound(None) is None
    assert check_lower_bound(-math.inf) is None
    assert check_lower_bound(-2) == 2.0 and isinstance(check_lower_bound(-2), float)
    assert check_lower_bound(-0.25) == 0.25
    assert check_lower_bound(-float.fromhex("0x1p-126")) == float.fromhex(
        "0x1p-126"
    )  # FP32's smallest normal
