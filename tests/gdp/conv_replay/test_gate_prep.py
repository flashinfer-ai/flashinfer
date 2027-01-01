# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The separate conv's gate prep on its own: the conv launch writes log_alpha [B, T, H] and beta [B, T, H, 3] from the
in_proj logits and A_log / dt_bias, and the GDP reads them. The tests call gdp_conv_replay_kernels.conv.run_conv
directly (the op keeps the two tensors internal) and check:

- identity: log_alpha / beta are bit-identical to a Triton scalar-prep kernel of the Mamba-2 / GDN gate form
  (log_alpha = -exp(A_log) softplus(a + dt_bias), softplus threshold 20, log(1 + e) as the kernels' compensated log1p:
  log(s) with the rounding residual of s = 1 + e (while e < 1) added to the log's u term; beta = sigmoid(b), b in
  (u, h) order) on EVERY (row, token, head): padding rows and tokens >= valid_len included, because the prep writes
  them all;
- softplus accuracy: log_alpha within 2e-6 relative of a float64 softplus over the BF16 logits in [-22, 20];
- no stray writes: NaN guard words before and after both allocations are unchanged, and the call leaves its inputs
  (the in_proj buffer incl. the logits, conv_weight, A_log, dt_bias) bit-identical;
- input contract of both gate-prep forms: log_alpha / beta / A_log / dt_bias 4 B off a 16-B boundary, the logit
  block 4 elements off (8 B: an even offset, so the vector form's 4-B logit pairs stay aligned) and 1 element off (an
  odd ab_offset: the load-first scalar form), are either rejected by a host check (a ValueError naming the misaligned
  tensor) or produce the identical values.

Logit profiles: "default" (the fixtures' draw: logits N(0, 1), A_log -2 +- 0.15), "wide" (|logit| <= 40, A_log in
[-6, 3], dt_bias in [-5, 5]: crosses the threshold 20 and exp under / overflow), "binade" (every binade 2^-30 .. 2^7
of both signs), "special" (+-0, 20 and its BF16 neighbours, +-1e4, +-inf, NaN, FP32-subnormal-range values,
A_log in {-80, 50}, dt_bias +-1.5, -0).
"""

from __future__ import annotations

import pytest
import torch

from fixtures import GPU, SCALE, bits, flat_hist, make_step

from flashinfer.gdp_conv_replay_kernels import conv

triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")

NU = 3
GUARD = 64  # FP32 guard words before and after log_alpha / beta (16-B multiple)
PROFILES = ("default", "wide", "binade", "special")


@triton.jit
def _log1p_ref(e):
    """log1p(e), e >= 0 finite: __nv_logf's log(s), s = 1 + e = 2^k (1 + u), log(s) = k ln2 + u + u^2 P(u), with the
    rounding residual c = e - (s - 1) of s (kept while e < 1) added to its u term (the kernels' _ptx._LOG1P_PRE /
    _LOG_POLY). s is in [1, 2^29], so no denormal / inf branches."""
    s = 1.0 + e
    c = tl.where(e < 1.0, e - (s - 1.0), 0.0)
    si = s.to(tl.int32, bitcast=True)
    i = (si - 1059760811) & -8388608
    u = (si - i).to(tl.float32, bitcast=True) - 1.0
    k = i.to(tl.float32) * 0.00000011920928955078125  # 2^-23
    p = tl.fma(u, -0.13018856942653656, 0.1408461034297943)
    p = tl.fma(p, u, -0.12148627638816833)
    p = tl.fma(p, u, 0.1398061066865921)
    p = tl.fma(p, u, -0.16684235632419586)
    p = tl.fma(p, u, 0.20012299716472626)
    p = tl.fma(p, u, -0.24999669194221497)
    p = tl.fma(p, u, 0.333331823348999)
    p = tl.fma(p, u, -0.5)
    p = u * p
    p = tl.fma(p, u, u + c)
    return tl.fma(k, 0.6931471824645996, p)


@triton.jit
def _scalar_prep_kernel(
    proj_ptr,
    stride_row,
    off_b,
    off_a,
    a_log_ptr,
    dt_bias_ptr,
    la_ptr,
    beta_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """One in_proj row: log_alpha[r, h] = -exp(A_log[h]) softplus(a[r, h] + dt_bias[h]) (threshold 20);
    beta[r, h, u] = sigmoid(b[r, u, h]) (the logits' (u, h) columns to the op's (h, u))."""
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BLOCK_H)
    m = h < H
    base = proj_ptr + row * stride_row
    a = tl.load(base + off_a + h, mask=m, other=0.0).to(tl.float32)
    a_log = tl.load(a_log_ptr + h, mask=m, other=0.0)
    dtb = tl.load(dt_bias_ptr + h, mask=m, other=0.0)
    x = a + dtb
    e = tl.exp(tl.minimum(x, 20.0))
    sp = tl.where(x > 20.0, x, _log1p_ref(e))
    tl.store(la_ptr + row * H + h, -tl.exp(a_log) * sp, mask=m)
    for u in tl.static_range(3):
        bl = tl.load(base + off_b + u * H + h, mask=m, other=0.0).to(tl.float32)
        tl.store(
            beta_ptr + row * (3 * H) + h * 3 + u, 1.0 / (1.0 + tl.exp(-bl)), mask=m
        )


def scalar_prep(proj, logit_col, a_log, dt_bias, heads):
    """The Triton reference: (log_alpha [rows, H], beta [rows, H, 3]) for the logits at column logit_col of proj."""
    rows = proj.shape[0]
    log_alpha = torch.empty((rows, heads), dtype=torch.float32, device=proj.device)
    beta = torch.empty((rows, heads, NU), dtype=torch.float32, device=proj.device)
    if rows:
        _scalar_prep_kernel[(rows,)](
            proj,
            proj.stride(0),
            logit_col,
            logit_col + NU * heads,
            a_log,
            dt_bias,
            log_alpha,
            beta,
            H=heads,
            BLOCK_H=triton.next_power_of_2(heads),
        )
    return log_alpha, beta


def _special_values():
    v = [
        0.0,
        -0.0,
        20.0,
        19.875,
        20.125,
        -20.0,
        1e4,
        -1e4,
        float("inf"),
        float("-inf"),
        float("nan"),
        1e-39,
        -1e-39,
        5.9e-39,
        1.0,
        -1.0,
        88.0,
        -88.0,
        0.5,
        -0.5,
    ]
    return torch.tensor(v)


def apply_profile(proj, gate_params, heads, logit_col, profile, seed):
    """Overwrite the 4H logit columns at logit_col of proj and gate_params (A_log; dt_bias) with the profile's
    values (in place). "default" keeps the fixtures' draw."""
    if profile == "default":
        return
    g = torch.Generator().manual_seed(seed)
    rows = proj.shape[0]
    n = rows * 4 * heads
    if profile == "wide":
        logits = 80.0 * torch.rand(n, generator=g) - 40.0
        a_log = 9.0 * torch.rand(heads, generator=g) - 6.0
        dt_bias = 10.0 * torch.rand(heads, generator=g) - 5.0
    elif profile == "binade":
        exps = torch.randint(-30, 8, (n,), generator=g).float()
        mant = 1.0 + torch.rand(n, generator=g)
        sign = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
        logits = sign * mant * torch.exp2(exps)
        a_log = -2.0 + 0.5 * torch.randn(heads, generator=g)
        dt_bias = torch.randn(heads, generator=g)
    else:
        special = _special_values()
        logits = special[torch.randint(0, len(special), (n,), generator=g)]
        a_log = torch.tensor([-80.0, 50.0, -2.0, 0.0, -0.0, 3.0])[
            torch.randint(0, 6, (heads,), generator=g)
        ]
        dt_bias = torch.tensor([1.5, -1.5, -0.0, 0.0, 20.0])[
            torch.randint(0, 5, (heads,), generator=g)
        ]
    proj[:, logit_col : logit_col + 4 * heads] = (
        logits.view(rows, 4 * heads).to(torch.bfloat16).to(proj.device)
    )
    gate_params.copy_(torch.stack([a_log, dt_bias]).float())


def guarded(shape, device, offset_words=0):
    """A NaN-filled FP32 buffer with GUARD words before and after a contiguous view of `shape` (shifted by
    offset_words: 1 = 4 B off the 16-B boundary). Returns (buffer, view)."""
    n = 1
    for s in shape:
        n *= s
    buf = torch.full(
        (2 * GUARD + n + 4,), float("nan"), dtype=torch.float32, device=device
    )
    return buf, buf[GUARD + offset_words : GUARD + offset_words + n].view(shape)


def run_prep(
    step,
    logit_col,
    *,
    la_off=0,
    beta_off=0,
    a_log_off=0,
    dt_bias_off=0,
    hist_layout="canonical",
    graph=False,
    **cfg,
):
    """One run_conv call on step's inputs (canonical / banked history buffers) with guarded log_alpha / beta. Returns
    (log_alpha, beta, guard buffers, the inputs before the call)."""
    tokens, heads, batch = step.tokens, step.heads, step.state_indices.shape[0]
    dev = step.x.device
    la_buf, log_alpha = guarded((batch, tokens, heads), dev, la_off)
    beta_buf, beta = guarded((batch, tokens, heads, NU), dev, beta_off)
    dt_start = 4 * (-(-heads // 4)) + 4  # 16-B aligned
    params = torch.empty((dt_start + heads + 4,), dtype=torch.float32, device=dev)
    a_log = params[a_log_off : a_log_off + heads]
    dt_bias = params[dt_start + dt_bias_off : dt_start + dt_bias_off + heads]
    a_log.copy_(step.gate_params[0])
    dt_bias.copy_(step.gate_params[1])
    conv_state, k_hist = (
        step.conv_state.clone(),
        flat_hist(step.k_hist.clone()),
    )  # the kernel's [pool, H, R, ...]
    q_buf = torch.empty((batch, heads, tokens, 128), dtype=torch.float16, device=dev)
    v_buf = torch.empty(
        (batch, heads, tokens, NU * 64), dtype=torch.float16, device=dev
    )
    inputs = {
        n: bits(t)
        for n, t in (
            ("proj", step.proj),
            ("conv_weight", step.conv_weight),
            ("a_log", a_log),
            ("dt_bias", dt_bias),
        )
    }
    banked = (
        dict(ring_layout="banked", ring_bank=step.hist_bank, flush_min=9)
        if hist_layout == "banked"
        else {}
    )
    x = step.x

    def call():
        conv.run_conv(
            x,
            step.conv_weight,
            conv_state,
            q_buf,
            k_hist,
            v_buf,
            step.state_indices,
            step.conv_state_indices,
            step.ring_start,
            step.hist_len,
            step.valid_len,
            scale=SCALE,
            tokens=tokens,
            pdl_wait=False,
            trigger="none",
            a_log=a_log,
            dt_bias=dt_bias,
            log_alpha=log_alpha,
            beta=beta,
            ab_offset=logit_col - 64 * heads,
            silu="tanh",
            **banked,
            **cfg,
        )

    if graph:
        call()  # compile and warm up outside the capture
        torch.cuda.synchronize()
        la_buf.fill_(float("nan"))
        beta_buf.fill_(float("nan"))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            call()
        la_buf.fill_(float("nan"))
        beta_buf.fill_(float("nan"))
        g.replay()
    else:
        call()
    torch.cuda.synchronize()
    return (
        log_alpha,
        beta,
        (la_buf, la_off, log_alpha.numel()),
        (beta_buf, beta_off, beta.numel()),
        inputs,
        (a_log, dt_bias),
    )


def check_prep(step, logit_col, profile, **kw):
    log_alpha, beta, la_guard, beta_guard, inputs, (a_log, dt_bias) = run_prep(
        step, logit_col, **kw
    )
    heads = step.heads
    ref_la, ref_beta = scalar_prep(step.proj, logit_col, a_log, dt_bias, heads)
    # identity on every (row, token, head)
    assert torch.equal(bits(log_alpha.view(-1, heads)), bits(ref_la)), (
        f"log_alpha differs ({profile})"
    )
    assert torch.equal(bits(beta.view(-1, heads, NU)), bits(ref_beta)), (
        f"beta differs ({profile})"
    )
    # no stray writes: the guard words (and the slack after the view) stay NaN with their payload
    nan_bits = bits(torch.full((1,), float("nan")))[0]
    for buf, off, n in (la_guard, beta_guard):
        outside = torch.cat([buf[: GUARD + off], buf[GUARD + off + n :]])
        assert bool((bits(outside) == nan_bits).all()), (
            f"write outside log_alpha / beta ({profile})"
        )
    # the inputs are unchanged
    for name, t in (
        ("proj", step.proj),
        ("conv_weight", step.conv_weight),
        ("a_log", a_log),
        ("dt_bias", dt_bias),
    ):
        assert torch.equal(bits(t), inputs[name]), (
            f"{name} changed by the call ({profile})"
        )


# (T, B, H): the vector form (PH 2 at every even H; the scalar form, for an odd H or an odd ab_offset, is
# test_gate_prep_misaligned's "logits_odd" case), one to 64 requests
# (padding rows from B3, short drafts, valid_len 0 rows)
CASES = [
    (8, 1, 80),
    (8, 3, 2),
    (4, 9, 6),
    (5, 9, 80),
    (3, 3, 2),
    (8, 64, 80),
    (4, 64, 80),
    (3, 9, 80),
    (5, 3, 6),
    (1, 9, 80),
    (2, 3, 6),
    (6, 9, 80),
    (7, 3, 80),
]


def _step(tokens, batch, heads, seed, **kw):
    step = make_step(tokens, batch, heads, seed=seed, **kw)
    if batch >= 3:  # a request with valid_len 0 (the prep still writes its rows)
        step.valid_len[0] = 0
    return step


@GPU
@pytest.mark.parametrize("tokens,batch,heads", CASES)
def test_gate_prep_identity(tokens, batch, heads):
    """log_alpha / beta = the Triton scalar prep bit for bit, every row, token and head; guards and inputs intact."""
    for i, profile in enumerate(PROFILES):
        step = _step(tokens, batch, heads, seed=900 + 10 * tokens + batch + i)
        apply_profile(step.proj, step.gate_params, heads, 768 * heads, profile, seed=i)
        check_prep(step, 768 * heads, profile)


@GPU
@pytest.mark.parametrize(
    "cfg,hist_layout,graph",
    [
        (
            dict(
                channels_per_thread=4,
                token_chain_group=2,
                l2_prefetch_ahead=0,
                l2_store_hints=False,
            ),
            "canonical",
            False,
        ),
        # small launch configuration
        (
            dict(
                channels_per_thread=8,
                token_chain_group=2,
                l2_prefetch_ahead=0,
                l2_store_hints=True,
            ),
            "banked",
            False,
        ),
        # large, l2_store_hints
        (
            dict(
                channels_per_thread=8,
                token_chain_group=2,
                l2_prefetch_ahead=296,
                l2_store_hints=False,
            ),
            "banked",
            False,
        ),
        # large + forced L2 prefetch
        (
            dict(
                channels_per_thread=8,
                token_chain_group=2,
                l2_prefetch_ahead=296,
                l2_store_hints=True,
            ),
            "canonical",
            True,
        ),
        # the same in a CUDA graph replay
    ],
)
def test_gate_prep_launch_configs(cfg, hist_layout, graph):
    """The identity across launch configurations, history layouts and graph replay (T8 B64 H80 and B512 H80)."""
    for batch, profiles in ((64, PROFILES), (512, ("default", "special"))):
        for i, profile in enumerate(profiles):
            step = _step(8, batch, 80, seed=950 + batch + i, hist_layout=hist_layout)
            apply_profile(
                step.proj, step.gate_params, 80, 768 * 80, profile, seed=10 + i
            )
            check_prep(
                step, 768 * 80, profile, hist_layout=hist_layout, graph=graph, **cfg
            )


@GPU
@pytest.mark.parametrize(
    "misalign", ["log_alpha", "beta", "a_log", "dt_bias", "logits", "logits_odd"]
)
@pytest.mark.parametrize(
    "cfg,hist_layout",
    [
        (dict(channels_per_thread=4, l2_prefetch_ahead=0), "canonical"),
        (dict(channels_per_thread=8, l2_prefetch_ahead=296), "banked"),
    ],
)
def test_gate_prep_misaligned(misalign, cfg, hist_layout):
    """A tensor 4 B off its 16-B boundary (logits: 4 elements off, or 1 element off for the scalar path) is rejected
    with a ValueError naming it or gives the identical values; anything else (another error, an assert, a fault,
    different values) fails."""
    heads = 80
    logits = misalign.startswith("logits")
    pad = 8 if logits else 0
    step = _step(8, 3, heads, seed=990, pitch_pad=pad, hist_layout=hist_layout)
    logit_col = 768 * heads
    if logits:  # move the 4H logit columns 4 (odd: 1) elements on
        values = step.proj[:, logit_col : logit_col + 4 * heads].clone()
        step.proj[:, logit_col : logit_col + 4 * heads] = 0
        logit_col += 1 if misalign == "logits_odd" else 4
        step.proj[:, logit_col : logit_col + 4 * heads] = values
        # logits_odd: an odd ab_offset selects the scalar form; logits (8 B off) keeps the vector form
        ab_offset = logit_col - 64 * heads
        assert ab_offset % 2 == (misalign == "logits_odd")
        assert conv.use_gate_prep_vec(heads, ab_offset, 0, 0) == (misalign == "logits")
    kw = {
        f"{misalign}_off"
        if misalign in ("a_log", "dt_bias")
        else {"log_alpha": "la_off", "beta": "beta_off"}.get(misalign, "la_off"): int(
            not logits
        )
    }
    try:
        check_prep(step, logit_col, misalign, hist_layout=hist_layout, **kw, **cfg)
        print(f"{misalign} misaligned: identical values")
    except ValueError as e:  # rejected by a host check: the contract allows it
        assert ("logit" if logits else misalign) in str(e), (
            f"{misalign}: rejected for another reason: {e}"
        )
        print(f"{misalign} misaligned: rejected ({e})")


@GPU
@pytest.mark.parametrize("tokens,batch,heads", [(2, 128, 80), (1, 600, 8)])
def test_gate_prep_softplus_log1p(tokens, batch, heads):
    """softplus is log1p-accurate (_ptx._LOG1P_PRE / _LOG_POLY): with A_log = 0 and dt_bias = 0, log_alpha =
    -softplus(x) (ex2.approx(0) = 1), so on a stratified set of finite BF16 logits x in [-22, 20] (plus 8 values > 20,
    where softplus = x) log_alpha is within 2e-6 relative of float64 softplus (the error left is the fast exp's
    argument rounding, <= 9.8e-7 here). A plain log(1 + e) would fail it: 4e-6 near x = -4, and 100 % below x ~ -17.3, where
    1 + e rounds to 1 and the log returns 0."""
    step = _step(tokens, batch, heads, seed=4400 + tokens)
    logit_col = 768 * heads
    finite = torch.cat([torch.arange(0x0000, 0x7F80), torch.arange(0x8000, 0xFF80)]).to(
        torch.int32
    )
    x_all = (finite << 16).view(torch.float32)
    x_all = torch.sort(x_all[(x_all >= -22.0) & (x_all <= 20.0)]).values
    big = torch.tensor([20.125, 21.0, 24.0, 64.0, 1000.0, 3.0e4, 1.0e30, 3.0e38])
    n = batch * tokens * heads
    x = torch.cat([x_all[torch.linspace(0, len(x_all) - 1, n - len(big)).long()], big])
    step.proj[:, logit_col + 3 * heads : logit_col + 4 * heads] = (
        x.view(batch * tokens, heads).to(torch.bfloat16).cuda()
    )
    step.gate_params.zero_()
    log_alpha = run_prep(step, logit_col)[0]
    la = log_alpha.reshape(-1).double().cpu()
    xd = (
        step.proj[:, logit_col + 3 * heads : logit_col + 4 * heads]
        .reshape(-1)
        .double()
        .cpu()
    )
    sp = torch.where(xd > 20.0, xd, torch.log1p(torch.exp(torch.clamp(xd, max=20.0))))
    rel = (-la - sp).abs() / sp
    worst = int(rel.argmax())
    print(
        f"softplus log1p T{tokens} B{batch} H{heads}: {n} logits, max rel {float(rel.max()):.3e} at x = "
        f"{float(xd[worst]):.6g}"
    )
    assert float(rel.max()) <= 2e-6, (
        float(rel.max()),
        float(xd[worst]),
        float(la[worst]),
        float(sp[worst]),
    )
