# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gdp_conv_replay with a bfloat16 checkpoint (state.dtype == torch.bfloat16), on the separate pair and the fused
kernel. W0 loads the BF16 checkpoint by TMA and the math warps convert it to FP16 in SMEM for R = S [K; Q]^T (exact in
FP16's range). The flush fold takes the history products as one FP16 operand (no hi / lo pair, unlike the FP32 state),
accumulates in FP32, adds decay x the BF16 values in FP32, rounds to BF16 and stores from registers.

* every T1-8 at B1 / 4 / 9 / 64 / 512 / 600 (H80, as dispatched: fused at the fused cells; also forced separate / fused)
  and H8 against the FP64 reference with a BF16-stored checkpoint (round to nearest);
* the stored bits: round to nearest equals the reference fold rounded to BF16, and stochastic rounding equals
  cvt.rs.bf16x2 of it with the step's seed (rbits[15:0] for the even key of a pair, [31:16] for the odd one), on both
  kernels. The reference fold is the FP32-state GDP compiled with BF16's fold (fold_split off: each history product
  w_j u_j cast once to FP16, the fold MMA accumulating in FP32, decay x S + F in FP32 registers) from the same BF16
  values, so it is the kernel's FP32 value before the BF16 rounding;
* the conversion: without flushes, a BF16 checkpoint gives the FP16 path's bytes when both hold the same values (the
  BF16 -> FP16 conversion is exact);
* a T-switching chain against the reference, graph replay, and a long chain against FP64.
"""

from __future__ import annotations

import pytest
import torch

from fixtures import GPU, b200_fused, bits, make_step, tier
from test_fp32_state import chain_errors, reference_chain, run32
from test_gdp_conv_replay import TOL, compare, reference, written_masks

from flashinfer.gdp_conv_replay_kernels import dispatch
from flashinfer.gdp_conv_replay_kernels import gdp as gdp_module
from flashinfer.gdp_conv_replay_kernels import op as op_module
from flashinfer.gdp_conv_replay_kernels import pair as pair_module
from flashinfer.gdp_conv_replay_kernels.gdp_stages import GdpStages

pytestmark = GPU

# The stored BF16 checkpoint against the reference's round-to-nearest BF16 of the FP64 fold: the fold's FP32 / FP16-
# operand error moves a value across a BF16 rounding boundary at most (1 BF16 ulp, <= 2^-7 of the value).
TOL16 = dict(TOL, state=8e-3)
BATCHES = (1, 4, 9, 64, 512, 600)
CASES = (
    [(t, b, 80, None) for t in range(1, 9) for b in BATCHES]
    + [(t, b, 8, None) for t in (1, 4, 8) for b in BATCHES]
    + [(t, b, 80, False) for t in (1, 4, 8) for b in (4, 64)]
    + [(t, b, 80, True) for t in (1, 4, 8) for b in (64, 512)]
)


def _bf16(bufs):
    return dict(bufs, state=bufs["state"].bfloat16())


# Default tier: the first case of each T and kernel path at H80 (B200 tables), of each path at H8, and of each path at
# B >= 512.
# (The tests run the canonical layout, so the tier reads the canonical table.)
TIER = tier(
    CASES,
    lambda c: (c[0], b200_fused(*c, hist_layout="canonical")) if c[2] == 80 else None,
    lambda c: b200_fused(*c, hist_layout="canonical") if c[2] == 8 else None,
    lambda c: b200_fused(*c, hist_layout="canonical") if c[1] >= 512 else None,
)


@pytest.mark.parametrize("tokens,batch,heads,fused", TIER)
def test_bf16_step_matches_reference(tokens, batch, heads, fused):
    """One step (round to nearest), padding rows, short drafts, flushing and non-flushing rows, NaN in every history
    slot outside the window: out and the history buffers at the FP16 path's tolerances, the flushed BF16 checkpoints
    within 1 BF16 ulp, every other checkpoint bit for bit unchanged."""
    step = make_step(
        tokens, batch, heads, seed=9100 + 10 * tokens + batch + heads, flush_share=0.5
    )
    bufs = _bf16(step.mutable())
    ref = reference(step, {"state": bufs["state"].cpu()})
    is_fused = (
        fused
        if fused is not None
        else dispatch.select_kernels(
            tokens, batch, heads, "cuda", hist_layout="canonical"
        ).fused
    )
    out = run32(
        step, bufs, fused=fused, stochastic_rounding="none", zero_inactive_out=True
    )
    errs = compare(step, bufs, out, ref, zero_rows=True, tol=TOL16)
    print(
        f"T{tokens} B{batch} H{heads} fused={is_fused} bf16 state:",
        {k: f"{v:.2e}" for k, v in errs.items()},
    )


def _sr_bf16(values, seed):
    """cvt.rs.bf16x2.f32 of FP32 `values` [..., 128] with rbits = seed: even keys rounded with rbits[15:0], odd keys
    with rbits[31:16] (add to the 16 dropped bits, truncate)."""
    rbits = int(seed) & 0xFFFFFFFF
    bits = values.contiguous().view(torch.int32).long() & 0xFFFFFFFF
    noise = torch.tensor([rbits & 0xFFFF, rbits >> 16], dtype=torch.long).repeat(
        values.shape[-1] // 2
    )
    return (((bits + noise) >> 16) & 0xFFFF).to(torch.int32).to(torch.int16)


def _fp32_fold(step, start, split):
    """The flushed checkpoint values of the FP32-state GDP (separate pair) from the BF16 checkpoint `start`, with the
    FP32 hi / lo fold operand (split=True, the shipped FP32 build) or with BF16's single FP16 operand (split=False: the
    FP32 GDP compiled with GdpStages.fold_split off, in a private compile cache)."""
    bufs = dict(step.mutable(), state=start.float())
    if split:
        run32(step, bufs, fused=False)
    else:
        # The op runs the GDP inside the separate pair's compiled host function (pair.py) and keeps launchers.
        caches = (gdp_module._COMPILED, pair_module._COMPILED)
        saved = [dict(c) for c in caches]
        for c in caches:
            c.clear()
        op_module._clear_launchers()
        original = GdpStages.fold_split
        GdpStages.fold_split = property(lambda self: False)
        try:
            run32(step, bufs, fused=False)
        finally:
            GdpStages.fold_split = original
            for c, s in zip(caches, saved, strict=False):
                c.clear()
                c.update(s)
            op_module._clear_launchers()
    _, _, flushed = written_masks(step)
    return bufs["state"].cpu()[flushed]


@pytest.mark.parametrize(
    "tokens,batch,fused",
    [
        (8, 16, False),
        (4, 64, False),
        (1, 600, False),
        (8, 4, True),
        (8, 512, True),
        (2, 8, True),
    ],
)
def test_bf16_roundingbits(tokens, batch, fused):
    """The flushed BF16 checkpoint is the reference fold (each w_j u_j cast once to FP16, FP32 accumulation, decay x S
    + F in FP32: _fp32_fold(split=False)) rounded: to nearest (stochastic_rounding="none"), or stochastically with the
    step's 32 seed bits (cvt.rs.bf16x2.f32). Round to nearest differs from the FP32 hi / lo fold's rounding in some
    values (the BF16 fold has no lo pass)."""
    step = make_step(tokens, batch, seed=9300 + tokens + batch, flush_share=0.6)
    start = step.state.bfloat16()
    _, _, flushed = written_masks(step)
    assert bool(flushed.any())
    v32 = _fp32_fold(step, start, split=False)
    splitbits = bits(_fp32_fold(step, start, split=True).bfloat16())
    for sr in (False, True):
        bufs = dict(step.mutable(), state=start.clone())
        run32(
            step,
            bufs,
            fused=fused,
            stochastic_rounding="shared_value" if sr else "none",
        )
        got = bits(bufs["state"])[flushed]
        want = _sr_bf16(v32, step.seed.item()) if sr else bits(v32.bfloat16())
        assert torch.equal(got, want), (
            f"shared_value={sr}: {(got != want).sum()} values differ"
        )
        assert torch.equal(bits(bufs["state"])[~flushed], bits(start)[~flushed])
        if not sr:
            print(
                f"T{tokens} B{batch} fused={fused}: RN bits differing from the hi / lo fold's: "
                f"{int((got != splitbits).sum())} / {got.numel()}"
            )
            assert bool((got != splitbits).any()), (
                "the BF16 fold matches the hi / lo fold everywhere"
            )


@pytest.mark.parametrize(
    "tokens,batch,fused",
    [
        (8, 16, False),
        (4, 64, False),
        (1, 8, False),
        (6, 600, False),
        (8, 4, True),
        (8, 64, True),
        (3, 16, True),
    ],
)
def test_bf16_nonflush_matches_fp16_bytes(tokens, batch, fused):
    """No flush, the same checkpoint values (BF16-representable, so exact in FP16) in a BF16 and an FP16 state: out and
    the history buffers are bit-identical (R reads the exact FP16 conversion of the BF16 checkpoint)."""
    step = make_step(tokens, batch, seed=9500 + tokens + batch, flush_share=0.0)
    values = step.state.bfloat16()
    b16 = dict(step.mutable(), state=values.half())
    bb = dict(step.mutable(), state=values.clone())
    o16 = run32(
        step, b16, fused=fused, stochastic_rounding="none", zero_inactive_out=True
    )
    ob = run32(
        step, bb, fused=fused, stochastic_rounding="none", zero_inactive_out=True
    )
    assert torch.equal(bits(o16), bits(ob))
    for name in ("k_hist", "u_hist", "g_hist", "conv_state"):
        assert torch.equal(bits(b16[name]), bits(bb[name])), name
    assert torch.equal(bits(bb["state"]), bits(values))


def test_bf16_tokens_switch():
    """T8 -> T4 -> T1 -> T6 -> T2 -> T7 -> T3 -> T5 -> T8 on history buffers sized for T8, BF16 state (round to nearest,
    as dispatched), every step against the reference."""
    errors = reference_chain(
        (8, 4, 1, 6, 2, 7, 3, 5, 8),
        torch.bfloat16,
        seed=9600,
        tol=TOL16,
        stochastic_rounding="none",
        fused=None,
        zero_inactive_out=True,
    )
    assert any("state" in e for e in errors)


@pytest.mark.parametrize("fused", [False, True])
def test_bf16_graph_replay(fused):
    """Captured in a CUDA graph with stochastic rounding: a replay writes the eager run's bytes."""
    step = make_step(8, 16, seed=9700, padding=True, flush_share=0.6)
    bufs = _bf16(step.mutable())
    initial = {n: t.clone() for n, t in bufs.items()}
    out = torch.zeros((16, 8, step.heads, 64), dtype=torch.bfloat16, device="cuda")

    def call():
        import flashinfer.gdp_conv_replay_kernels as gdp_kernels

        gdp_kernels.gdp_conv_replay(
            *step.args(bufs),
            scale=128**-0.5,
            enable_pdl=True,
            out=out,
            hist_layout="canonical",
            fused=fused,
        )

    def restore():
        for n, t in bufs.items():
            t.copy_(initial[n])
        out.zero_()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    restore()
    call()
    torch.cuda.synchronize()
    eager = {n: t.clone() for n, t in bufs.items()}
    eager_out = out.clone()
    restore()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(bits(out), bits(eager_out))
    for n in bufs:
        assert torch.equal(bits(bufs[n]), bits(eager[n])), n


@pytest.mark.parametrize("stress", [False, True])
def test_bf16_chain_accuracy(stress):
    """24 chained steps against the FP64 chain (test_fp32_state.chain_errors), last 8 steps: the BF16 checkpoint's
    error stays within 5e-2 of max |ref| (BF16 storage: up to 2^-8 relative per flush with RN; several times the FP16
    checkpoint's error), and out stays within the package tolerance."""
    hist = chain_errors(stress=stress, paths=("fp16_sr", "bf16_sr", "bf16_rn"))
    tail = hist[-8:]
    worst = {k: max(r[k] for r in tail) for k in tail[0]}
    print("worst over the last 8 steps:", {k: f"{v:.2e}" for k, v in worst.items()})
    assert worst["state_bf16_sr"] <= 5e-2 and worst["state_bf16_rn"] <= 5e-2, worst
    assert worst["out_bf16_sr"] <= TOL["out"], worst
