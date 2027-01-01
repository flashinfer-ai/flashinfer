# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gdp_conv_replay against the FP64 reference (tests/reference.py): every dispatch row of every T, padding rows,
short drafts, flushing and non-flushing requests, NaN in every history slot the step must not read, and multi-step
chains.

Tolerances are relative to the reference's largest magnitude per field (max_err / max|ref|), about 5x the largest error
measured over these cases on B200: out 2e-2 (BF16 output of FP16-operand solves), U history buffer 5e-3, K history
buffer 2e-3, checkpoint 3e-3, g history buffer 1e-6. What the step must not touch (padding rows, other history slots,
other conv-state rows) is compared bit for bit, and out rows of padding requests and of tokens >= valid_len must be +0
(separate path, or the fused kernel with zero_inactive_out=True). Edge cases with fixed metadata (single requests,
history wrap, head counts, options, graphs, input checks) are in test_contract.py.
"""

from __future__ import annotations

import pytest
import torch

from fixtures import (
    GPU,
    SCALE,
    b200_fused,
    bits,
    flat_hist,
    head_to_op_channels,
    make_step,
    scale_kwargs,
    tier,
)
from reference import commit, reference_step

import flashinfer.gdp_conv_replay_kernels as gdp_kernels
from flashinfer.gdp_conv_replay_kernels import dispatch

pytestmark = GPU

TOL = dict(out=2e-2, u_hist=5e-3, k_hist=2e-3, state=3e-3, g_hist=1e-6)


def written_masks(step, flush_min=9):
    """Bool masks (host tensors) of what one step writes: out tokens [B, T], history slots [pool, H, R] (canonical slot
    math; banked buffers as their [pool, H, 2 S] views) and flushed checkpoint slots [pool]."""
    batch, tokens = step.state_indices.shape[0], step.tokens
    pool, heads = step.state.shape[:2]
    ring = step.ring_slots
    slot, n, b, p = (
        t.cpu().long()
        for t in (step.state_indices, step.valid_len, step.ring_start, step.hist_len)
    )
    live = slot >= 0
    # rows[r, :n] (a negative n counts from the end, as the slice does); slots of t in range(n) (none for n <= 0)
    stop = torch.where(n < 0, (tokens + n).clamp(min=0), n)
    rows = live[:, None] & (torch.arange(tokens)[None, :] < stop[:, None])
    span = max(int(n.max()) if batch else 0, 0)
    r, t = torch.nonzero(
        live[:, None] & (torch.arange(span)[None, :] < n[:, None]), as_tuple=True
    )
    slots = torch.zeros((pool, ring), dtype=torch.bool)
    slots[slot[r], (b[r] + p[r] + t) % ring] = True
    flushed = torch.zeros(pool, dtype=torch.bool)
    # a slot taken by several live rows takes the last such row's flush (rows in request order)
    last = torch.full((pool,), -1, dtype=torch.long).scatter_reduce(
        0, slot[live], torch.nonzero(live)[:, 0], "amax"
    )
    has = last >= 0
    flushed[has] = p[last[has]] >= flush_min
    return rows, slots[:, None, :].expand(pool, heads, ring).contiguous(), flushed


def compare(
    step, bufs, out, ref, *, zero_rows=True, flush_min=9, tol=None, before=None
):
    """Max relative errors per field; asserts the bit-exact parts. before: the op's buffers before the step (in a chain
    the untouched slots keep the op's own earlier values, which differ from the reference's by rounding); default: the
    reference's, which equal the inputs there. The comparisons run on the op's device (eager torch; the host reference
    and `before` are copied there)."""
    tol = dict(TOL, **(tol or {}))
    before = before or ref
    dev = out.device
    rows, slots, flushed = (m.to(dev) for m in written_masks(step, flush_min))
    errs = {}
    got, want = out.double(), ref["out"].to(dev)
    if rows.any():
        errs["out"] = float(
            (got[rows] - want[rows]).abs().max() / want[rows].abs().max()
        )
    if zero_rows:
        assert bool((_bits(out)[~rows] == 0).all()), (
            "out rows of padding requests / tokens >= valid_len must be +0"
        )
    for name in ("k_hist", "u_hist", "g_hist"):
        got, want = flat_hist(bufs[name].to(dev)), flat_hist(ref[name].to(dev))
        keep = ~slots[..., None, None] if got.dim() == 5 else ~slots
        keep = keep.expand(got.shape)
        assert _equal_where(got, flat_hist(before[name].to(dev)), keep), (
            f"{name}: a slot outside the window changed"
        )
        if slots.any():
            g, w = got[slots].double(), want[slots].double()
            errs[name] = float((g - w).abs().max() / w.abs().max())
    got, want = bufs["state"].to(dev), ref["state"].to(dev)
    assert _equal_where(got, before["state"].to(dev), ~flushed[:, None, None, None]), (
        "a checkpoint changed without a flush"
    )
    if flushed.any():
        g, w = got[flushed].double(), want[flushed].double()
        errs["state"] = float((g - w).abs().max() / w.abs().max())
    assert torch.equal(
        _bits(bufs["conv_state"].to(dev)), _bits(ref["conv_state"].to(dev))
    ), "conv state rows differ"
    for name, limit in tol.items():
        if name in errs:
            assert errs[name] <= limit, (
                f"{name}: max error {errs[name]:.3g} of max |ref| > {limit}"
            )
    return errs


def _bits(t):
    """t's raw bits on its own device (fixtures.bits without the host copy)."""
    return t.contiguous().view(
        {1: torch.uint8, 2: torch.int16}.get(t.element_size(), torch.int32)
    )


def _equal_where(a, b, mask):
    """The bits of a and b agree wherever mask (broadcast to their shape) is set: torch.equal of the masked
    selections, without materializing them (a boolean index of a large history buffer builds int64 coordinates per
    element)."""
    return bool(((_bits(a) == _bits(b)) | ~mask).all())


def run(step, bufs, **kw):
    """One op call on bufs (Step.mutable() or fixtures.fp8_bufs: their scales are passed too), synchronized. The
    rounding: RNE (the 16-bit reference's), or for an FP8 state the default flavour (stochastic rounding)."""
    kw.setdefault(
        "enable_pdl", True
    )  # the serving form (the op's default is enable_pdl=False)
    kw.setdefault(
        "stochastic_rounding", "shared_value" if "state_scale" in bufs else "none"
    )
    out = gdp_kernels.gdp_conv_replay(
        *step.args(bufs),
        scale=SCALE,
        hist_layout="canonical",
        **scale_kwargs(bufs),
        **kw,
    )
    torch.cuda.synchronize()
    return out


def reference(step, bufs=None, **kw):
    bufs = bufs or {}
    pick = lambda n: bufs.get(n, getattr(step, n))  # noqa: E731
    return reference_step(
        step.x,
        step.ab,
        step.conv_weight,
        pick("conv_state"),
        step.conv_state_indices,
        step.gate_params,
        pick("state"),
        pick("k_hist"),
        pick("u_hist"),
        pick("g_hist"),
        step.state_indices,
        step.ring_start,
        step.hist_len,
        step.valid_len,
        scale=SCALE,
        **kw,
    )


# Batches across the dispatch rows of each T at H = 80. On B200 most of them run the fused kernel
# (dispatch.fused_items); the separate rows run with fused=False in test_b300_rows_match_reference
# and in test_contract.py's row tables. The op runs the canonical history layout here (run(); test_hist_layout.py ties
# the default banked layout to it bit for bit). Default tier: the first case of each T and kernel path (B200 tables).
CASES = (
    [(8, b) for b in (1, 4, 8, 16, 72, 136)]
    + [(t, b) for t in (1, 2, 3, 4) for b in (1, 8, 16, 56, 64, 100, 136)]
    + [(t, b) for t in (5, 6, 7) for b in (2, 8, 12, 48, 64, 100, 136)]
)


@pytest.mark.parametrize(
    "tokens,batch",
    tier(CASES, lambda c: (c[0], b200_fused(*c, hist_layout="canonical"))),
)
def test_step_matches_reference(tokens, batch):
    step = make_step(tokens, batch, seed=1000 * tokens + batch)
    bufs = step.mutable()
    launch_plan = dispatch.select_kernels(
        tokens, batch, step.heads, step.x.device, hist_layout="canonical"
    )
    out = run(step, bufs)
    errs = compare(step, bufs, out, reference(step), zero_rows=not launch_plan.fused)
    print(
        f"T{tokens} B{batch} fused={launch_plan.fused} max errors / max |ref|:",
        {k: f"{v:.2e}" for k, v in errs.items()},
    )


def _b300_cases():
    """The first batch of every shared B300 row of each T at H = 80, and the last batch of every per-H row at its H,
    run with fused=False. Every row serves fused=False, also where B300 dispatches the fused kernel. Default tier: the
    first of each T."""
    out = []
    for tokens, rows in dispatch.SEPARATE_ROWS["sm_103"].items():
        out += [
            (tokens, b, 80) for b in [1] + [r.max_items // 80 + 1 for r in rows[:-1]]
        ]  # H80 batch bounds
    for tokens, by_h in dispatch.SEPARATE_ROWS_BY_H["sm_103"].items():
        out += [
            (tokens, r.max_items // heads, heads)
            for heads, rows in by_h.items()
            for lo, r in rows
        ]
    return out


@pytest.mark.parametrize("tokens,batch,heads", tier(_b300_cases(), lambda c: c[0]))
def test_b300_rows_match_reference(tokens, batch, heads, monkeypatch):
    """The B300 separate rows' flag sets (dispatch.SEPARATE_ROWS / SEPARATE_ROWS_BY_H["sm_103"]) run on this GPU against
    the reference: they compile for the device's architecture, so on a B200 this checks the flag combinations, not the
    sm_103a build."""
    monkeypatch.setattr(dispatch, "device_arch", lambda device: "sm_103")
    step = make_step(tokens, batch, heads, seed=7000 + 1000 * tokens + batch)
    bufs = step.mutable()
    launch_plan = dispatch.select_kernels(
        tokens, batch, step.heads, step.x.device, fused=False
    )
    assert not launch_plan.fused
    compare(step, bufs, run(step, bufs, fused=False), reference(step), zero_rows=True)


@pytest.mark.parametrize(
    "tokens,batch",
    tier(
        [
            (8, 10),
            (8, 16),
            (8, 64),
            (8, 72),
            (1, 1),
            (1, 4),
            (2, 1),
            (3, 2),
            (4, 7),
            (5, 1),
            (5, 4),
            (6, 1),
            (7, 1),
            (8, 1),
            (8, 4),
            (8, 11),
            (8, 12),
            (8, 6),
            (8, 7),
            (8, 8),
            (8, 9),
            (8, 13),
            (8, 30),
            (8, 40),
            (4, 1),
            (4, 2),
            (4, 8),
            (4, 9),
            (4, 10),
            (4, 11),
            (4, 12),
            (4, 14),
            (4, 24),
            (4, 50),
            (5, 8),
            (5, 30),
            (6, 10),
            (6, 45),
            (7, 9),
            (7, 60),
            (1, 9),
            (1, 16),
            (2, 8),
            (2, 12),
            (3, 8),
            (3, 26),
            (3, 100),
            (5, 128),
            pytest.param(1, 256, marks=pytest.mark.slow),
            pytest.param(2, 256, marks=pytest.mark.slow),
            pytest.param(8, 256, marks=pytest.mark.slow),
            pytest.param(4, 256, marks=pytest.mark.slow),
            pytest.param(6, 512, marks=pytest.mark.slow),
            pytest.param(7, 512, marks=pytest.mark.slow),
        ],
        lambda c: c[0],
    ),
)
def test_b300_fused_cells(tokens, batch, monkeypatch):
    """The B300 tables' fused knob sets at H80 (fused=True, the set the tables give the cell) against the reference
    (built for this GPU's architecture), across the knob ranges of every T; the large batches are slow."""
    monkeypatch.setattr(dispatch, "device_arch", lambda device: "sm_103")
    step = make_step(tokens, batch, seed=7100 + 1000 * (tokens - 8) + batch)
    bufs = step.mutable()
    compare(step, bufs, run(step, bufs, fused=True), reference(step), zero_rows=False)


@pytest.mark.parametrize(
    "tokens,batch,heads",
    tier(
        [
            (1, 9, 80),
            (1, 12, 80),
            (2, 8, 80),
            (2, 14, 80),
            (3, 9, 80),
            (3, 12, 80),
            (4, 18, 40),
            (4, 28, 40),
            (5, 14, 80),
            (6, 13, 80),
            (7, 10, 80),
            (7, 14, 80),
            (8, 9, 80),
            (8, 28, 40),
            (8, 11, 64),
            (1, 30, 80),
            (2, 30, 80),
            (3, 29, 40),
            (6, 24, 80),
            (7, 60, 80),
            (8, 24, 80),
            (5, 1, 48),
            (2, 1, 48),
            (1, 96, 80),
            (3, 26, 80),
            (8, 28, 80),
            (2, 60, 80),
            (6, 30, 80),
            (7, 9, 80),
            (8, 64, 80),
            pytest.param(1, 160, 80, marks=pytest.mark.slow),
            pytest.param(4, 128, 80, marks=pytest.mark.slow),
            pytest.param(5, 256, 80, marks=pytest.mark.slow),
            pytest.param(7, 384, 80, marks=pytest.mark.slow),
            pytest.param(6, 256, 80, marks=pytest.mark.slow),
            pytest.param(7, 256, 80, marks=pytest.mark.slow),
            pytest.param(5, 512, 80, marks=pytest.mark.slow),
            pytest.param(7, 512, 80, marks=pytest.mark.slow),
            pytest.param(8, 520, 80, marks=pytest.mark.slow),
            pytest.param(2, 112, 80, marks=pytest.mark.slow),
            pytest.param(5, 192, 80, marks=pytest.mark.slow),
            pytest.param(6, 128, 80, marks=pytest.mark.slow),
        ],
        lambda c: c[0],
    ),
)
def test_b200_fused_cells(tokens, batch, heads, monkeypatch):
    """B200 fused knob sets (fused=True, the set the tables give the cell) at H80 and other head counts against the
    reference. The large batches are slow."""
    monkeypatch.setattr(dispatch, "device_arch", lambda device: "sm_100")
    step = make_step(tokens, batch, heads, seed=7300 + 10 * tokens + batch)
    bufs = step.mutable()
    compare(step, bufs, run(step, bufs, fused=True), reference(step), zero_rows=False)


@pytest.mark.parametrize(
    "arch,tokens,batch,fused",
    [
        ("sm_100", 5, 24, None),
        ("sm_100", 4, 40, True),
        ("sm_100", 7, 42, True),
        ("sm_103", 3, 40, True),
        ("sm_103", 7, 8, True),
    ],
)
def test_forced_plans_match_reference(arch, tokens, batch, fused, monkeypatch):
    """Default and forced plans at H80 against the reference: a B200 T5 separate row with conv token_chain_group 4 (B24,
    1920 items) and forced fused=True calls where the default runs the separate pair or at large batches."""
    monkeypatch.setattr(dispatch, "device_arch", lambda device: arch)
    step = make_step(tokens, batch, seed=7500 + 10 * tokens + batch)
    bufs = step.mutable()
    plan = dispatch.select_kernels(
        tokens, batch, step.heads, step.x.device, fused=fused
    )
    assert plan.fused == bool(fused) and (
        plan.knobs if fused else plan.conv.get("token_chain_group") == 4
    )
    compare(step, bufs, run(step, bufs, fused=fused), reference(step), zero_rows=False)


def _force_separate_conv_vec(monkeypatch, vec=8):
    """The separate path's conv at 8 (or `vec`) channels per thread at every batch (the dispatched conv runs 4 at B * H
    <= 640, summing the K / Q norms in another order)."""
    select = dispatch.select_kernels

    def select_vec(*args, **kw):
        plan = select(*args, **kw)
        return (
            plan
            if plan.fused
            else dispatch.Plan(
                False, dict(plan.conv, channels_per_thread=vec), plan.gdp
            )
        )

    monkeypatch.setattr(gdp_kernels.op, "select_kernels", select_vec)


@pytest.mark.parametrize(
    "tokens,batch,heads",
    tier(
        [
            (8, 16, 80),
            (8, 8, 80),
            (8, 64, 24),
            (4, 16, 80),
            (4, 4, 80),
            (3, 16, 80),
            (2, 16, 80),
            (1, 16, 80),
            (5, 16, 80),
            (6, 8, 80),
            (7, 16, 80),
            pytest.param(8, 512, 80, marks=pytest.mark.slow),
            pytest.param(4, 512, 80, marks=pytest.mark.slow),
        ],
        lambda c: c[0],
        lambda c: c[2],
    ),
)
def test_fused_matches_pair_chained(tokens, batch, heads, monkeypatch):
    """The fused kernel (fused=True) and the separate pair write the same bytes: out (zero_inactive_out), checkpoints,
    K / U / g history buffers and conv state, over three chained steps with flushing and non-flushing rows, short
    drafts, padding rows and wrapping windows. The pair's conv runs 8 channels per thread, or 4 where the cell's knob
    set runs the register conv (fused_conv_engine="registers")."""
    knobs = dict(
        dispatch.select_kernels(
            tokens, batch, heads, "cuda", fused=True, hist_layout="canonical"
        ).knobs
    )
    _force_separate_conv_vec(
        monkeypatch, 4 if knobs.get("fused_conv_engine") == "registers" else 8
    )
    step = make_step(
        tokens, batch, heads, seed=4400 + 10 * tokens + batch, padding=True, short=True
    )
    bufs = {path: step.mutable() for path in (True, False)}
    g = torch.Generator().manual_seed(batch)
    for i in range(3):
        if i:
            draw = (0.3 * torch.randn(step.x.shape, generator=g)).to(torch.bfloat16)
            step.x.copy_(
                head_to_op_channels(draw, step.heads)
            )  # head-major draw, op order (fixtures)
            step.ab.copy_(torch.randn(step.ab.shape, generator=g).to(torch.bfloat16))
            step.valid_len.copy_(
                torch.randint(1, tokens + 1, (batch,), generator=g, dtype=torch.int32)
            )
        outs = {
            path: run(
                step,
                bufs[path],
                fused=path,
                zero_inactive_out=True,
                out=torch.full(
                    (batch, tokens, heads, 64),
                    float("nan"),
                    dtype=torch.bfloat16,
                    device="cuda",
                ),
            )
            for path in bufs
        }
        assert torch.equal(bits(outs[True]), bits(outs[False])), f"step {i}: out"
        for name in step.mutable():
            assert torch.equal(bits(bufs[True][name]), bits(bufs[False][name])), (
                f"step {i}: {name}"
            )
        accepted = torch.minimum(
            torch.randint(
                1, tokens + 1, (batch,), generator=g, dtype=torch.int32
            ).cuda(),
            step.valid_len,
        )
        ring_start, hist = commit(
            step.ring_start,
            step.hist_len,
            torch.where(step.state_indices >= 0, accepted, 0),
            step.state_indices,
        )
        step.ring_start.copy_(ring_start)
        step.hist_len.copy_(hist)


@pytest.mark.parametrize(
    "tokens,batch",
    tier(
        [(t, b) for t in range(1, 9) for b in (1, 4, 7)], lambda c: c[0], lambda c: c[1]
    ),
)
def test_fused_matches_pair_one_wave(tokens, batch, monkeypatch):
    """One wave (B * H <= 4 x #SM), the dispatched fused cells: the fused kernel at T writes the separate pair's bytes
    (out rows of active tokens, history buffers, checkpoints, conv state), with padding rows, short drafts and flushing
    rows, and both match the reference. The pair's conv runs the fused conv's arithmetic: 8 channels per thread (the
    SMEM conv), or its small-batch 4 where the cell's knob set runs the register conv (fused_conv_engine="registers", 4
    channels per lane)."""
    step = make_step(tokens, batch, seed=300 + 10 * tokens + batch)
    knobs = dict(
        dispatch.select_kernels(
            tokens, batch, step.heads, step.x.device, hist_layout="canonical"
        ).knobs
    )
    if knobs.get("fused_conv_engine", "smem_staged") == "smem_staged":
        _force_separate_conv_vec(monkeypatch)
    ref = reference(step)
    outs, bufs = {}, {}
    for fused in (True, False):
        bufs[fused] = step.mutable()
        outs[fused] = run(step, bufs[fused], fused=fused)
        compare(step, bufs[fused], outs[fused], ref, zero_rows=not fused)
    rows, _, _ = written_masks(step)
    assert torch.equal(bits(outs[True])[rows], bits(outs[False])[rows])
    for name in bufs[True]:
        assert torch.equal(bits(bufs[True][name]), bits(bufs[False][name])), name


# (T, B, fused): fused=None runs the dispatched kernel (on B200 the fused kernel for every such case here); fused=True
# forces the fused kernel.
CHAINS = [
    (8, 16, None),
    (4, 8, None),
    (6, 8, None),
    (3, 8, None),
    (7, 8, None),
    (8, 4, True),
    (1, 8, None),
    (2, 8, None),
    (2, 64, None),
    (1, 136, None),
    (8, 16, True),
    (4, 16, True),
    (2, 16, True),
]


@pytest.mark.parametrize(
    "tokens,batch,fused",
    tier(
        CHAINS,
        lambda c: (c[0], b200_fused(c[0], c[1], 80, c[2], "canonical")),
        lambda c: c[2],
    ),
)
def test_chain(tokens, batch, fused):
    """Four steps, each implementation carrying its own state, with short drafts; the caller commits ring_start /
    hist_len between steps. History buffers, checkpoints and conv state are compared after every step."""
    step = make_step(tokens, batch, seed=55 + tokens, padding=True, short=True)
    bufs = step.mutable()
    ref_bufs = {n: t.cpu() for n, t in step.mutable().items()}
    g = torch.Generator().manual_seed(9)
    for i in range(4):
        draw = (0.3 * torch.randn(step.x.shape, generator=g)).to(torch.bfloat16)
        step.x.copy_(
            head_to_op_channels(draw, step.heads)
        )  # head-major draw, op order (fixtures)
        step.ab.copy_(torch.randn(step.ab.shape, generator=g).to(torch.bfloat16))
        # randint's bound is at least 2 so T1 draws too; the clamp keeps T1 drafts full.
        pick_short = torch.rand(batch, generator=g) < 0.3
        valid = (
            torch.where(
                pick_short,
                torch.randint(1, max(tokens, 2), (batch,), generator=g),
                torch.full((batch,), tokens),
            )
            .to(torch.int32)
            .clamp(max=tokens)
        )
        step.valid_len.copy_(valid)
        before = {n: t.cpu() for n, t in bufs.items()}
        out = run(
            step,
            bufs,
            fused=fused,
            out=torch.zeros(
                (batch, tokens, step.heads, 64),
                dtype=torch.bfloat16,
                device=step.x.device,
            ),
        )
        ref = reference(step, ref_bufs)
        errs = compare(
            step,
            bufs,
            out,
            ref,
            zero_rows=False,
            tol={"out": 2 * TOL["out"]},
            before=before,
        )
        print(f"step {i}:", {k: f"{v:.2e}" for k, v in errs.items()})
        ref_bufs = {n: ref[n] for n in ref_bufs}
        accepted = (torch.randint(0, tokens, (batch,), generator=g) % valid + 1).to(
            torch.int32
        )
        accepted = accepted.to(step.ring_start.device)
        accepted = torch.where(step.state_indices >= 0, accepted, 0)
        ring_start, hist = commit(
            step.ring_start, step.hist_len, accepted, step.state_indices
        )
        step.ring_start.copy_(ring_start)
        step.hist_len.copy_(hist)


def test_stochastic_rounding_seed():
    """SR changes the flushed checkpoints by at most one FP16 step and depends on the seed. The window of a flushing
    request starts from the stored checkpoint, so its U rows and out move with the rounding too (within tolerance);
    the conv outputs and the g history buffer do not."""
    step = make_step(8, 16, seed=3, padding=False, flush_share=1.0)
    rn, sr1, sr2 = step.mutable(), step.mutable(), step.mutable()
    out_rn = gdp_kernels.gdp_conv_replay(
        *step.args(rn),
        scale=SCALE,
        enable_pdl=True,
        hist_layout="canonical",
        stochastic_rounding="none",
    )
    out_sr = gdp_kernels.gdp_conv_replay(
        *step.args(sr1), scale=SCALE, enable_pdl=True, hist_layout="canonical"
    )
    step.seed.add_(12345)
    gdp_kernels.gdp_conv_replay(
        *step.args(sr2), scale=SCALE, enable_pdl=True, hist_layout="canonical"
    )
    torch.cuda.synchronize()
    state_rn, state_sr1, state_sr2 = (t["state"].float() for t in (rn, sr1, sr2))
    ulp = torch.finfo(torch.float16).eps * state_rn.abs().clamp(min=2**-14)
    assert bool(((state_sr1 - state_rn).abs() <= 1.01 * ulp).all())
    assert not torch.equal(state_sr1, state_sr2)
    for name in ("k_hist", "g_hist", "conv_state"):
        assert torch.equal(bits(rn[name]), bits(sr1[name])), name
    rows, slots, _ = written_masks(step)
    u_rn, u_sr = rn["u_hist"].cpu()[slots].float(), sr1["u_hist"].cpu()[slots].float()
    assert float((u_rn - u_sr).abs().max() / u_rn.abs().max()) <= TOL["u_hist"]
    o_rn, o_sr = out_rn.float().cpu()[rows], out_sr.float().cpu()[rows]
    assert float((o_rn - o_sr).abs().max() / o_rn.abs().max()) <= TOL["out"]


@pytest.mark.parametrize(
    "tokens,batch", [(8, 1), (8, 2), (8, 4), (8, 7), (1, 4), (3, 2), (5, 7), (7, 4)]
)
def test_fused_zero_inactive_out(tokens, batch):
    """zero_inactive_out=True on the fused kernel: out rows of padding requests and of tokens >= valid_len are +0
    (from a NaN-filled out), everything else is the bytes of the default build (which leaves those rows unwritten)."""
    step = make_step(
        tokens, batch, seed=610 + 10 * tokens + batch, padding=batch > 1, short=True
    )
    assert dispatch.select_kernels(
        tokens, batch, step.heads, step.x.device, fused=True
    ).fused
    bufs_zw, bufs_off = step.mutable(), step.mutable()
    nan_out = torch.full(
        (batch, tokens, step.heads, 64),
        float("nan"),
        dtype=torch.bfloat16,
        device=step.x.device,
    )
    out_zw = run(step, bufs_zw, zero_inactive_out=True, out=nan_out.clone(), fused=True)
    out_off = run(step, bufs_off, out=nan_out.clone(), fused=True)
    compare(step, bufs_zw, out_zw, reference(step), zero_rows=True)
    rows, _, _ = written_masks(step)
    assert torch.equal(bits(out_zw)[rows], bits(out_off)[rows])
    assert bool(torch.isnan(out_off.float().cpu()[~rows]).all()), (
        "the default fused build leaves inactive rows unwritten"
    )
    for name in bufs_zw:
        assert torch.equal(bits(bufs_zw[name]), bits(bufs_off[name])), name


def test_conv_rows_need_not_divide_hist_slots():
    """R_c = 10 with R = 24 (ring_start wraps at lcm = 120): the conv position (ring_start + hist_len + 3) mod R_c and
    the history slot mod R are reduced in-kernel; checked against the reference with ring_start values up to 119."""
    step = make_step(
        8,
        4,
        seed=5,
        conv_rows=10,
        ring_start_max=gdp_kernels.ring_start_modulus(24, 10, "canonical"),
    )
    bufs = step.mutable()
    out = run(step, bufs, fused=False)
    compare(step, bufs, out, reference(step))
