# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gdp_conv_replay's contract at fixed metadata and options: single requests at the history / window edges, history
wrap, head counts other than 80, PDL off, graph replay with a refreshed seed, pools and batches past 32-bit offsets,
input checks, the SiLU and flush_min options, a longer ring, mixed T on one pool, padding rows, in_proj layouts,
determinism and the dispatch table. Tolerances and the reference are those of test_gdp_conv_replay.py.
"""

from __future__ import annotations

import inspect

import pytest
import torch

from fixtures import (
    FP8,
    GPU,
    HIST_SLOTS,
    SCALE,
    STATE_DTYPES,
    Step,
    bits,
    head_to_op_channels,
    make_step,
    scale_kwargs,
    state_bufs,
    tier,
)
from reference import commit
from test_gdp_conv_replay import compare, reference, run, written_masks

import flashinfer.gdp_conv_replay_kernels as gdp_kernels
from flashinfer.gdp_conv_replay_kernels import dispatch


def _fused(tokens, batch, heads, state_dtype=torch.float16):
    """The dispatch decision of `run` (test_gdp_conv_replay.run: canonical history buffers; the T8 fused ranges differ
    by layout; a float8_e4m3fn state has its own tables)."""
    return dispatch.select_kernels(
        tokens, batch, heads, "cuda", hist_layout="canonical", fp8=state_dtype == FP8
    ).fused


def _zeros_out(step):
    return torch.zeros(
        (step.state_indices.shape[0], step.tokens, step.heads, 64),
        dtype=torch.bfloat16,
        device=step.x.device,
    )


# --------------------------------------------------------------------------------------------- single requests
SINGLE = [
    (t, p, n, b, f)
    for t in range(1, 9)
    for p in (0, 8, 9, 8 + t)
    for n in (t, 1)
    for b in (0, 23)
    for f in (False, True)
]


@GPU
@pytest.mark.parametrize("tokens,hist_len,valid_len,ring_start,fused", SINGLE)
def test_single_request(tokens, hist_len, valid_len, ring_start, fused):
    """B = 1 at the edges: empty history, the last non-flush and first flush length, the longest history (P = 8 + T,
    a full flush window at T8), full and one-token drafts, and windows / histories that wrap around the canonical
    history buffer (ring_start 23). Every T runs both paths (the separate pair and the fused kernel; both portfolios
    dispatch the fused kernel at B1)."""
    step = make_step(
        tokens,
        1,
        seed=11 * tokens + hist_len,
        ring_start=[ring_start],
        hist_len=[hist_len],
        valid_len=[valid_len],
        state_indices=[1],
    )
    bufs = step.mutable()
    out = run(step, bufs, fused=fused, out=_zeros_out(step))
    compare(step, bufs, out, reference(step), zero_rows=not fused)


# ---------------------------------------------------------------------------------------------------- history wrap
@GPU
@pytest.mark.parametrize("tokens,batch", [(4, 8), (8, 8), (8, 4), (1, 8), (2, 8)])
def test_hist_wrap(tokens, batch):
    """Fixed wrap geometry over two steps: a history across slot R-1 -> 0, a window across it, a window starting at 0,
    a flush whose new ring_start wraps, and conv-state rows that wrap (conv_pos at R_c - 1)."""
    conv_rows = dispatch.CONV_STATE_ROWS[tokens]
    ring_start = [20, 14, 16, 20, (conv_rows - 1) % HIST_SLOTS, 5, 0, 23][:batch]
    hist = [8, 8, 8, 12, 0, 3, 9, 1][:batch]
    step = make_step(
        tokens,
        batch,
        seed=77 + tokens,
        ring_start=ring_start,
        hist_len=hist,
        valid_len=[tokens] * batch,
        state_indices=list(range(batch)),
        conv_rows=conv_rows,
    )
    bufs = step.mutable()
    ref_bufs = {n: t.cpu() for n, t in step.mutable().items()}
    is_fused = _fused(tokens, batch, step.heads)
    g = torch.Generator().manual_seed(5)
    for _ in range(2):
        before = {n: t.cpu() for n, t in bufs.items()}
        out = run(step, bufs, out=_zeros_out(step))
        ref = reference(step, ref_bufs)
        compare(step, bufs, out, ref, zero_rows=not is_fused, before=before)
        ref_bufs = {n: ref[n] for n in ref_bufs}
        accepted = torch.randint(
            1, tokens + 1, (batch,), generator=g, dtype=torch.int32
        ).to(step.ring_start.device)
        new_ring_start, new_hist = commit(
            step.ring_start, step.hist_len, accepted, step.state_indices
        )
        step.ring_start.copy_(new_ring_start)
        step.hist_len.copy_(new_hist)
        draw = (0.3 * torch.randn(step.x.shape, generator=g)).to(torch.bfloat16)
        step.x.copy_(
            head_to_op_channels(draw, step.heads)
        )  # head-major draw, op order (fixtures)


# -------------------------------------------------------------------------------------------------- head counts
# (T, H, B): H40 B2 / B14 / B15 (80 / 560 / 600 items, the B300 fused edge), CLC launches (H16 B100, H24 B30),
# H % 8 != 0 (H12; every even H runs the vector gate prep) and H8. Each case runs the dispatched kernel; _fused tells
# which.
HEADS = [
    (8, 40, 2),
    (8, 40, 14),
    (8, 40, 15),
    (8, 16, 100),
    (4, 40, 15),
    (4, 16, 100),
    (8, 24, 3),
    (4, 24, 30),
    (8, 12, 4),
    (4, 12, 8),
    (8, 8, 1),
    (8, 8, 64),
    (2, 16, 100),
    (1, 12, 8),
    (1, 40, 15),
    (2, 24, 30),
    (4, 12, 50),
    (1, 12, 50),
]


@GPU
@pytest.mark.parametrize("tokens,heads,batch", HEADS)
def test_heads(tokens, heads, batch):
    step = make_step(tokens, batch, heads, seed=heads * 100 + batch)
    bufs = step.mutable()
    is_fused = _fused(tokens, batch, heads)
    out = run(step, bufs, out=_zeros_out(step))
    compare(step, bufs, out, reference(step), zero_rows=not is_fused)


# ---------------------------------------------------------------------------------------------------------- PDL
@GPU
@pytest.mark.parametrize(
    "tokens,batch",
    [(8, 1), (8, 4), (8, 16), (4, 8), (4, 64), (6, 8), (1, 8), (2, 64), (4, 1), (6, 4)],
)
def test_no_pdl(tokens, batch):
    """pdl=False (the first kernel, separate conv or fused, without PDL; the op's internal chaining unchanged) writes
    the same bytes as pdl=True."""
    step = make_step(tokens, batch, seed=900 + tokens + batch)
    outs, states = [], []
    for pdl in (True, False):
        bufs = step.mutable()
        outs.append(run(step, bufs, enable_pdl=pdl, out=_zeros_out(step)))
        states.append(bufs)
    assert torch.equal(bits(outs[0]), bits(outs[1]))
    for name in states[0]:
        assert torch.equal(bits(states[0][name]), bits(states[1][name])), name


@GPU
@pytest.mark.parametrize(
    "fused,norm",
    [
        (False, None),
        (False, "standalone"),
        (False, "epilogue_lanes"),
        (True, None),
        (True, "standalone"),
    ],
)
def test_pdl_off_keeps_internal_chaining(monkeypatch, fused, norm):
    """pdl defaults to False (opt-in), and pdl only decides the first kernel's launch: with pdl=False the separate conv
    has no PDL wait (and is not launched as a PDL dependent) but still triggers at entry, the GDP is built and launched
    exactly as with pdl=True (PDL dependent of the conv), the fused kernel has no PDL, and the standalone norm is the
    PDL dependent of the GDP / fused kernel either way (launch_dependents toward the caller's kernel only with pdl).
    Same bytes as pdl=True."""
    from flashinfer.gdp_conv_replay_kernels import (
        conv as conv_mod,
        fused as fused_mod,
        gdp as gdp_mod,
        op as op_mod,
    )

    assert (
        inspect.signature(gdp_kernels.gdp_conv_replay).parameters["enable_pdl"].default
        is False
    )
    assert (
        inspect.signature(gdp_kernels.gdp_gated_rmsnorm)
        .parameters["enable_pdl"]
        .default
        is False
    )
    tokens, batch = 4, 8
    step = make_step(tokens, batch, seed=905)
    norm_calls = []

    def spy(real):
        def standalone(
            tokens,
            heads,
            eps,
            null_block_id,
            pdl,
            launch_dependents=False,
            rows=0,
            wide_rows=(),
        ):
            norm_calls.append((pdl, launch_dependents))
            return real(
                tokens,
                heads,
                eps,
                null_block_id,
                pdl,
                launch_dependents,
                rows,
                wide_rows,
            )

        return standalone

    monkeypatch.setattr(op_mod, "standalone_kernel", spy(op_mod.standalone_kernel))
    monkeypatch.setattr(
        fused_mod, "standalone_kernel", spy(fused_mod.standalone_kernel)
    )
    kw = dict(fused=fused)
    if norm is not None:
        g = torch.Generator(device="cuda").manual_seed(4)
        z = step.proj[:, : 64 * step.heads]
        z.copy_(
            (2.0 * torch.randn(z.shape, generator=g, device="cuda")).to(torch.bfloat16)
        )
        weight = (
            1.0 + 0.5 * torch.randn(64 * step.heads, generator=g, device="cuda")
        ).to(torch.bfloat16)
        kw.update(gated_norm=(z, weight, 1e-5), gated_norm_placement=norm)
    outs, states, launches = [], [], []
    for pdl in (True, False):
        bufs = step.mutable()
        norm_calls.clear()
        for module in (
            conv_mod,
            gdp_mod,
            fused_mod,
        ):  # (update()d per launch: drop the previous call's keys)
            module.LAST_LAUNCH.clear()
        outs.append(
            run(
                step,
                bufs,
                enable_pdl=pdl,
                launch_dependents=True,
                out=_zeros_out(step),
                **kw,
            )
        )
        states.append(bufs)
        launches.append(
            (
                dict(fused_mod.LAST_LAUNCH)
                if fused
                else (dict(conv_mod.LAST_LAUNCH), dict(gdp_mod.LAST_LAUNCH)),
                list(norm_calls),
            )
        )
    assert torch.equal(bits(outs[0]), bits(outs[1]))
    for name in states[0]:
        assert torch.equal(bits(states[0][name]), bits(states[1][name])), name
    (on, norm_on), (off, norm_off) = launches
    if fused:
        assert on["pdl"] is True and off["pdl"] is False
    else:
        conv_on, conv_off = on[0]["key"], off[0]["key"]
        assert conv_on[3:5] == (True, "entry") and conv_off[3:5] == (
            False,
            "entry",
        )  # (pdl_wait, trigger)
        assert conv_on[:3] + conv_on[5:] == conv_off[:3] + conv_off[5:]
        # the GDP: the same build, a PDL dependent of the conv; it triggers early toward the caller's kernel only with
        # pdl (launch_dependents), toward the standalone norm always
        gdp_on, gdp_off = (
            {k: v for k, v in d.items() if k != "launch_dependents"}
            for d in (on[1], off[1])
        )
        assert gdp_on == gdp_off and gdp_off["pdl"] is True
        assert on[1].get("launch_dependents") is True
        assert off[1].get("launch_dependents", False) is (norm == "standalone")
    if norm == "standalone":
        # the norm: a PDL dependent either way; its own early trigger toward the caller's kernel only with pdl
        assert norm_on == [(True, True)] and norm_off == [(True, False)]
    else:
        assert norm_on == norm_off == []


# ------------------------------------------------------------------------------------------------- graph replay
@GPU
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("tokens,batch", [(8, 4), (4, 64), (2, 64)])
def test_graph_replay(tokens, batch, state_dtype):
    """The op captured in a CUDA graph: a replay writes the eager run's bytes, and refreshing the device seed in place
    between replays changes only the flushed checkpoints (and the outputs that start from them)."""
    step = make_step(tokens, batch, seed=31 + batch, padding=False, flush_share=0.6)
    bufs = state_bufs(step, state_dtype)
    initial = {n: t.clone() for n, t in bufs.items()}
    out = _zeros_out(step)

    def restore():
        for n, t in bufs.items():
            t.copy_(initial[n])
        out.zero_()

    def call():
        gdp_kernels.gdp_conv_replay(
            *step.args(bufs),
            scale=SCALE,
            enable_pdl=True,
            hist_layout="canonical",
            out=out,
            **scale_kwargs(bufs),
        )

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
    step.seed.copy_(
        torch.randint(0, 2**31 - 1, (1,), device=step.seed.device, dtype=torch.int64)
    )
    restore()
    graph.replay()
    torch.cuda.synchronize()
    _, _, flushed = written_masks(step)
    flushed = flushed.to(bufs["state"].device)
    assert not torch.equal(
        bits(bufs["state"][flushed]), bits(eager["state"][flushed])
    ), "the new seed changed no checkpoint"
    assert torch.equal(bits(bufs["state"][~flushed]), bits(eager["state"][~flushed]))
    for n in ("k_hist", "g_hist", "conv_state"):
        assert torch.equal(bits(bufs[n]), bits(eager[n])), n


# ----------------------------------------------------------------------------------------- host fast path
def _chain(step, bufs, steps, **kw):
    """`steps` chained op calls on bufs (in_proj rows and the accepted counts redrawn between steps); returns the
    outputs."""
    g = torch.Generator().manual_seed(step.tokens * 100 + step.state_indices.shape[0])
    ring_start, hist_len, bank = (
        step.ring_start.clone(),
        step.hist_len.clone(),
        step.hist_bank,
    )
    modulus = gdp_kernels.ring_start_modulus(
        step.ring_slots, step.conv_state.shape[1], step.hist_layout
    )
    # live rows: state_indices > null_block_id (with null_block_id 0, slot 0 rows are padding too)
    live_index = torch.where(
        step.state_indices > kw.get("null_block_id", -1), step.state_indices, -1
    )
    outs = []
    for i in range(steps):
        if i:
            step.x.copy_(
                (0.3 * torch.randn(step.x.shape, generator=g)).to(torch.bfloat16)
            )
            # accepted counts 1..valid_len (the contract's c <= n)
            accepted = torch.randint(
                1, step.tokens + 1, ring_start.shape, generator=g, dtype=torch.int32
            ).cuda()
            accepted = torch.minimum(accepted, step.valid_len)
            flush = (live_index >= 0) & (hist_len >= 9)
            ring_start, hist_len = commit(
                ring_start,
                hist_len,
                torch.where(live_index >= 0, accepted, 0),
                live_index,
                modulus=modulus,
            )
            bank = None if bank is None else (bank ^ flush.to(torch.int32))
        call_step = Step(
            **{
                **step.__dict__,
                "ring_start": ring_start.clone(),
                "hist_len": hist_len.clone(),
                "hist_bank": bank,
            }
        )
        # a clone: a given out is reused by the next call
        outs.append(
            gdp_kernels.gdp_conv_replay(
                *call_step.args(bufs),
                scale=SCALE,
                stochastic_rounding="none",
                **{"enable_pdl": True, **kw},
                **call_step.layout_kwargs(),
            ).clone()
        )
    torch.cuda.synchronize()
    return outs


@GPU
@pytest.mark.parametrize(
    "tokens,batch,fused,layout",
    [
        (8, 4, None, "canonical"),
        (8, 64, False, "canonical"),
        (3, 16, True, "banked"),
        (3, 16, False, "banked"),
        (1, 8, None, "banked"),
        (4, 64, None, "canonical"),
    ],
)
def test_fast_path_matches_full_path(tokens, batch, fused, layout, monkeypatch):
    """Calls of an already validated form take the cached launcher (gdp_kernels.op._Launcher: no prepare_* call after
    the first) and write the bytes the full path (op.VALIDATE) writes: out, checkpoints, K / U / g history buffers and
    conv state, over chained steps, with out allocated by the op and given, with null_block_id 0."""
    from flashinfer.gdp_conv_replay_kernels import op

    prepared = []
    for name in ("prepare_fused", "prepare_conv", "prepare_gdp"):
        real = getattr(op, name)
        monkeypatch.setattr(
            op,
            name,
            lambda *a, _real=real, _name=name, **k: (
                prepared.append(_name),
                _real(*a, **k),
            )[1],
        )
    step = make_step(tokens, batch, seed=5100 + tokens + batch, hist_layout=layout)
    runs = {}
    for validate in (True, False):
        monkeypatch.setattr(op, "VALIDATE", validate)
        op._LAUNCHERS.clear()
        x0 = step.x.clone()
        bufs = step.mutable()
        prepared.clear()
        outs = _chain(step, bufs, 3, fused=fused)
        given = _zeros_out(step)
        outs += _chain(
            step,
            bufs,
            2,
            fused=fused,
            out=given,
            zero_inactive_out=True,
            null_block_id=0,
        )
        step.x.copy_(x0)
        runs[validate] = (outs, bufs)
        # validated: every call prepares; fast path: once per form (out allocated / given)
        assert len(prepared) == (5 if validate else 2) * (
            1 if prepared[0] == "prepare_fused" else 2
        ), prepared
    rows, _, _ = written_masks(
        step
    )  # rows of active tokens (the others are unspecified with out=None)
    for i, (a, b) in enumerate(zip(runs[True][0], runs[False][0], strict=True)):
        assert torch.equal(bits(a)[rows], bits(b)[rows]) and (
            i < 3 or torch.equal(bits(a), bits(b))
        ), f"out {i}"
    for name in runs[True][1]:
        assert torch.equal(bits(runs[True][1][name]), bits(runs[False][1][name])), name


@GPU
@pytest.mark.parametrize("tokens,batch,fused", [(8, 4, True), (8, 64, False)])
def test_fast_path_rejects_like_full_path(tokens, batch, fused):
    """After a validated call, a call of the same form with one bad tensor raises the full path's ValueError and
    changes nothing (fused: the compiled argument checks fall back to the full path; separate: the launcher's own
    checks run before the conv); a call with a valid new layout (a slot-strided state pool) runs and matches."""
    step = make_step(tokens, batch, seed=5200 + batch)
    bufs = step.mutable()
    run(step, bufs, fused=fused, out=_zeros_out(step))
    snapshot = {n: t.clone() for n, t in bufs.items()}
    bad_outs = {
        "dtype": torch.zeros(
            (batch, tokens, step.heads, 64), dtype=torch.float16, device="cuda"
        ),
        "misaligned": torch.zeros(
            batch * tokens * step.heads * 64 + 1, dtype=torch.bfloat16, device="cuda"
        )[1:].view(batch, tokens, step.heads, 64),
    }
    for name, out in bad_outs.items():
        with pytest.raises(
            ValueError,
            match="16-B aligned" if name == "misaligned" else "expected contiguous",
        ):
            run(step, bufs, fused=fused, out=out)
        for n, t in bufs.items():
            assert torch.equal(bits(t), bits(snapshot[n])), f"{name}: {n}"
    # ab of another dtype at the same offset (the separate pair's conv reads the logits through x)
    args = list(step.args(bufs))
    args[1] = step.ab.view(torch.float16)
    with pytest.raises(ValueError, match="ab must be"):
        gdp_kernels.gdp_conv_replay(
            *args,
            scale=SCALE,
            enable_pdl=True,
            hist_layout="canonical",
            stochastic_rounding="none",
            fused=fused,
            out=_zeros_out(step),
        )
    for n, t in bufs.items():
        assert torch.equal(bits(t), bits(snapshot[n])), f"ab: {n}"
    # ab from the next in_proj row (same allocation, stride and dtype): it ends past x's row pitch
    rows, heads = tokens * batch, step.heads
    spare = torch.zeros(
        (rows + 1, step.proj.shape[1]), dtype=torch.bfloat16, device="cuda"
    )
    spare[:rows] = step.proj
    args = list(step.args(bufs))
    args[0], args[1] = (
        spare[:rows, 64 * heads : 768 * heads],
        spare[1:, 768 * heads : 772 * heads],
    )
    with pytest.raises(ValueError, match="within the row pitch"):
        gdp_kernels.gdp_conv_replay(
            *args,
            scale=SCALE,
            enable_pdl=True,
            hist_layout="canonical",
            stochastic_rounding="none",
            fused=fused,
            out=_zeros_out(step),
        )
    for n, t in bufs.items():
        assert torch.equal(bits(t), bits(snapshot[n])), f"ab pitch: {n}"
    # a 2-B misaligned conv_weight: the shared host check's ValueError on the fast path too
    args = list(step.args(bufs))
    flat = step.conv_weight.flatten()
    args[2] = torch.cat([flat[:1], flat])[1:].view(step.conv_weight.shape)
    with pytest.raises(ValueError, match="conv_weight"):
        gdp_kernels.gdp_conv_replay(
            *args,
            scale=SCALE,
            enable_pdl=True,
            hist_layout="canonical",
            stochastic_rounding="none",
            fused=fused,
            out=_zeros_out(step),
        )
    for n, t in bufs.items():
        assert torch.equal(bits(t), bits(snapshot[n])), f"conv_weight: {n}"
    # uint32 metadata (the compiled checks accept unsigned for signed ints; the op does not)
    args = list(step.args(bufs))
    args[10] = step.state_indices.view(torch.uint32)
    with pytest.raises(ValueError, match="expected contiguous"):
        gdp_kernels.gdp_conv_replay(
            *args,
            scale=SCALE,
            enable_pdl=True,
            hist_layout="canonical",
            stochastic_rounding="none",
            fused=fused,
            out=_zeros_out(step),
        )
    for n, t in bufs.items():
        assert torch.equal(bits(t), bits(snapshot[n])), f"uint32: {n}"
    wide = torch.full(
        (step.state.shape[0], *step.state.shape[1:-1], 136),
        float("nan"),
        dtype=step.state.dtype,
        device="cuda",
    )
    strided = wide.view(step.state.shape[0], -1)[:, : step.state[0].numel()].view(
        step.state.shape
    )
    strided.copy_(snapshot["state"])
    ref = {n: t.clone() for n, t in snapshot.items()}
    ref_out = run(step, ref, fused=fused, out=_zeros_out(step))
    bufs = dict(snapshot, state=strided)
    out = run(step, bufs, fused=fused, out=_zeros_out(step))
    assert torch.equal(bits(out), bits(ref_out))
    for n in ref:
        assert torch.equal(bits(bufs[n]), bits(ref[n])), n


def _u_scale_for(step):
    """An FP32 [pool, H, R, 3] U row-scale tensor for the step's history buffers (valid for an FP8 state only)."""
    return torch.ones(
        (*step.u_hist.shape[:3], 3), dtype=torch.float32, device=step.u_hist.device
    )


@pytest.mark.parametrize("scale_name", ["u_scale", "state_scale"])
@pytest.mark.parametrize("fused", [True, False])
def test_fp8_scales_skip_launcher_cache(scale_name, fused, monkeypatch):
    """A 16-bit call with state_scale or u_scale never takes the cached launcher of the same call without them (the
    route key holds whether each is given; a launcher is stored only after the full path validated its form): the full
    path runs and rejects either. CPU: the call without scales maps to a stand-in launcher that would return without
    any check."""
    from flashinfer.gdp_conv_replay_kernels import op as op_module

    launches = []

    class Cached(dict):
        route = None

        def get(self, key, default=None):
            if Cached.route is None:
                Cached.route = key  # the cached form: the first call's
            return self if key == Cached.route else default

        def launch(self, *args, **kwargs):
            launches.append(kwargs)
            return "cached"

    monkeypatch.setattr(op_module, "_LAUNCHERS", Cached())
    step = make_step(8, 4, device="cpu")
    call = lambda **kw: gdp_kernels.gdp_conv_replay(
        *step.args(step.mutable()),
        scale=SCALE,  # noqa: E731
        hist_layout="canonical",
        fused=fused,
        **kw,
    )
    assert (
        call() == "cached" and len(launches) == 1
    )  # the stand-in serves a call without scales
    scale = (
        _u_scale_for(step)
        if scale_name == "u_scale"
        else torch.ones((*step.state.shape[:2], 64), dtype=torch.float32)
    )
    with pytest.raises(
        ValueError, match="u_scale" if scale_name == "u_scale" else None
    ):
        call(**{scale_name: scale})
    assert len(launches) == 1


def test_workspace_bytes_state_dtype():
    """workspace_bytes(T, B, H, state_dtype): FP16 (the default), BF16 and FP32 states take the same size, the
    float8_e4m3fn state the FP8 path's (pair.workspace_layout with E4M3 Q codes); another dtype raises ValueError."""
    from flashinfer.gdp_conv_replay_kernels.pair import workspace_layout

    for tokens, batch, heads in ((1, 1, 2), (4, 64, 80), (8, 512, 8)):
        base = gdp_kernels.workspace_bytes(tokens, batch, heads)
        assert base == workspace_layout(batch, tokens, heads, False)[1]
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            assert gdp_kernels.workspace_bytes(tokens, batch, heads, dtype) == base
        fp8 = gdp_kernels.workspace_bytes(
            tokens, batch, heads, state_dtype=torch.float8_e4m3fn
        )
        assert fp8 == workspace_layout(batch, tokens, heads, True)[1] and fp8 % 256 == 0
    for bad in (torch.float8_e5m2, torch.int8, True, "fp8"):
        with pytest.raises(ValueError, match="state_dtype"):
            gdp_kernels.workspace_bytes(4, 8, 8, bad)


@GPU
@pytest.mark.parametrize("tokens,batch,fused", [(8, 4, True), (8, 64, False)])
def test_u_scale_after_warm_call_raises(tokens, batch, fused):
    """After a validated 16-bit call has cached its launcher (fused kernel or separate pair), the same call with a
    u_scale raises the full path's ValueError and writes nothing."""
    step = make_step(tokens, batch, seed=5300 + batch)
    run(step, step.mutable(), fused=fused)
    bufs = step.mutable()
    before = {n: t.clone() for n, t in bufs.items()}
    with pytest.raises(ValueError, match="u_scale"):
        run(step, bufs, fused=fused, u_scale=_u_scale_for(step))
    for n, t in bufs.items():
        assert torch.equal(bits(t), bits(before[n])), n


class _AnyRoute(dict):
    """A launcher cache that serves `launcher` for every route (CPU stand-in for an earlier validated call)."""

    def __init__(self, launcher):
        super().__init__()
        self.launcher = launcher

    def get(self, key, default=None):
        return self.launcher


@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("fused", [True, False])
def test_launcher_checks_pool_slot_counts(fused, state_dtype, monkeypatch):
    """A cached launcher (op._Launcher) serves a call only when k_hist / u_hist / g_hist have the state's slot count:
    the compiled checks give every pool a run-time slot count of its own, and state_indices address all four. A call
    with a shorter history pool (FP8: u_hist with a u_scale of its slot count) takes the full path, which raises.
    CPU: a launcher built by hand, its compiled function a recording stand-in; the same launcher serves the call with
    matching pools."""
    from flashinfer.gdp_conv_replay_kernels import op as op_module

    step = make_step(4, 4, heads=8, device="cpu")
    bufs = step.mutable()
    scales = {}
    if state_dtype == FP8:
        bufs.update({n: bufs[n].to(FP8) for n in ("state", "k_hist", "u_hist")})
        scales = dict(
            state_scale=torch.ones((*step.state.shape[:2], 64), dtype=torch.float32),
            u_scale=_u_scale_for(step),
        )
    launches = []
    launcher = object.__new__(op_module._Launcher)
    metadata = (
        step.conv_state_indices,
        step.state_indices,
        step.ring_start,
        step.hist_len,
        step.valid_len,
        step.seed,
    )
    for name, value in dict(
        fused=fused,
        select=op_module.select_kernels,
        diagnostic_u=None,
        seed=step.seed,
        reads_seed=True,
        last=({}, {}),
        out_shape=(4, 4, 8, 64),
        ab_min=0,
        ab_diff=step.ab.data_ptr() - step.x.data_ptr(),
        ab_bytes=0,
        fn=lambda *args: launches.append(args),
        ints=(),
        workspace_bytes=0,
        gate_vec=False,
        vec_shape=False,
        int_dtypes=tuple(t.dtype for t in metadata),
        hist_layout="canonical",
        fp8=state_dtype == FP8,
        q_mul=SCALE,
        fold={},
        caches=(op_module._fused if fused else op_module._pair)._COMPILED,
    ).items():
        setattr(launcher, name, value)
    monkeypatch.setattr(op_module, "_LAUNCHERS", _AnyRoute(launcher))
    monkeypatch.setattr(
        torch.cuda, "current_device", lambda: step.x.device.index
    )  # (CPU: the launcher's device)

    def call(pools=None, **scale_over):
        return gdp_kernels.gdp_conv_replay(
            *step.args({**bufs, **(pools or {})}),
            scale=SCALE,
            hist_layout="canonical",
            fused=fused,
            **{**scales, **scale_over},
        )

    assert (
        isinstance(call(), torch.Tensor) and len(launches) == 1
    )  # matching pools: the launcher serves the call
    live = int(step.state_indices.max())
    assert live > 0
    for name in ("k_hist", "u_hist", "g_hist"):
        scale_over = (
            dict(u_scale=scales["u_scale"][:live].clone())
            if name == "u_hist" and scales
            else {}
        )
        with pytest.raises(ValueError):
            call({name: bufs[name][:live].clone()}, **scale_over)
        assert len(launches) == 1, name
    for pools, scale_over in _zero_line_forms(
        bufs, scales
    ):  # no slots / lines: the full path raises
        with pytest.raises(ValueError):
            call(pools, **scale_over)
        assert len(launches) == 1, sorted(pools)


def _zero_line_forms(bufs, scales):
    """The zero-line forms of a call's pools: every pool with no slots (state, the history pools and, FP8, the scale
    tensors), and conv_state with no lines. (pools, scale tensors) pairs."""
    yield (
        {n: bufs[n][:0] for n in ("state", "k_hist", "u_hist", "g_hist")},
        {n: t[:0] for n, t in scales.items()},
    )
    yield {"conv_state": bufs["conv_state"][:0]}, dict(scales)


@GPU
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("fused", [True, False])
def test_short_history_pool_after_warm_call_raises(fused, state_dtype):
    """After a validated call has cached its launcher, the same call with a history pool (k_hist, u_hist or g_hist;
    FP8: u_hist with a u_scale of its slot count) shorter than the state pool, while state_indices address a slot
    beyond it, raises the full path's ValueError and writes nothing."""
    step = make_step(8, 4, seed=5310)
    run(step, state_bufs(step, state_dtype), fused=fused)
    live = int(step.state_indices.max())
    assert live > 0
    for name in ("k_hist", "u_hist", "g_hist"):
        bufs = state_bufs(step, state_dtype)
        bufs[name] = bufs[name][:live].clone()
        if name == "u_hist" and "u_scale" in bufs:
            bufs["u_scale"] = bufs["u_scale"][:live].clone()
        before = {n: t.clone() for n, t in bufs.items()}
        with pytest.raises(ValueError, match="slot-dense"):
            run(step, bufs, fused=fused)
        for n, t in bufs.items():
            assert torch.equal(bits(t), bits(before[n])), (name, n)


@GPU
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("fused", [True, False])
def test_zero_line_pools_after_warm_call_raise(fused, state_dtype):
    """After a validated call has cached its launcher, the same call with every pool empty (state, k_hist, u_hist,
    g_hist and, FP8, state_scale / u_scale, each [:0]) or with an empty conv_state ([:0]) raises the full path's
    ValueError and writes nothing."""
    step = make_step(8, 4, seed=5320)
    run(step, state_bufs(step, state_dtype), fused=fused)
    full = state_bufs(step, state_dtype)
    scales = scale_kwargs(full)
    for pools, scale_over in _zero_line_forms(full, scales):
        bufs = {**state_bufs(step, state_dtype), **pools, **scale_over}
        before = {n: t.clone() for n, t in bufs.items()}
        with pytest.raises(ValueError):
            run(step, bufs, fused=fused)
        for n, t in bufs.items():
            assert torch.equal(bits(t), bits(before[n])), (sorted(pools), n)


@GPU
@pytest.mark.parametrize(
    "tokens,batches,fused",
    [(8, (1, 2, 3), True), (4, (17, 18, 19), True), (8, (64, 65, 66), False)],
)
def test_run_time_batch(tokens, batches, fused, monkeypatch):
    """B is a run-time value of the builds: batch sizes of one dispatch row and one batch plan (fused_batch_plan /
    gdp_batch_plan) share their builds: the first of them builds (fresh in-process caches: compiled, or loaded from
    the disk cache), the others build nothing; every launch matches the reference, and an `out` of another batch size
    is rejected after the shared build has run. The batches kept are those whose plan on this GPU, with the launch's
    `fused`, equals the first one's (the tables differ by architecture: on B300, T8 B3 H80 is in another row than
    B1 / B2); at least two remain."""
    from flashinfer.gdp_conv_replay_kernels import conv, gdp, host, op, pair
    from flashinfer.gdp_conv_replay_kernels import fused as fused_mod

    builds = []
    # host: pair.prepare_pair imports compile_ffi from host inside the function
    for module in (conv, fused_mod, gdp, op, pair, host):
        if hasattr(module, "compile_ffi"):
            real = module.compile_ffi
            monkeypatch.setattr(
                module,
                "compile_ffi",
                lambda *a, _real=real, **k: builds.append(k.get("cache_key"))
                or _real(*a, **k),
            )
    monkeypatch.setattr(
        fused_mod, "_COMPILED", {}
    )  # the op's cached launchers check these and rebuild
    monkeypatch.setattr(pair, "_COMPILED", {})

    def plan(b):
        return repr(
            dispatch.select_kernels(
                tokens, b, 80, "cuda", fused=fused, hist_layout="canonical"
            )
        )

    batches = [b for b in batches if plan(b) == plan(batches[0])]
    assert len(batches) >= 2, batches
    counts = []
    for i, batch in enumerate(batches):
        step = make_step(tokens, batch, seed=5300 + batch)
        bufs = step.mutable()
        before = len(builds)
        out = run(step, bufs, fused=fused, out=_zeros_out(step))
        counts.append(len(builds) - before)
        compare(step, bufs, out, reference(step), zero_rows=not fused)
        if i:
            wrong = torch.zeros(
                (batch - 1, tokens, step.heads, 64), dtype=torch.bfloat16, device="cuda"
            )
            with pytest.raises(ValueError):
                run(step, step.mutable(), fused=fused, out=wrong)
    assert counts[0] >= 1 and counts[1:] == [0] * (len(batches) - 1), counts


@GPU
@pytest.mark.parametrize(
    "tokens,batch,fused", [(8, 64, False), (3, 16, False), (8, 4, True)]
)
def test_workspace(tokens, batch, fused):
    """A caller workspace (workspace_bytes(T, B, H) bytes, or more) gives the bytes of the op's own; the fused kernel
    ignores it; a short, misaligned (16-B but not 128-B aligned included) or wrong-dtype workspace raises ValueError
    and changes nothing."""
    step = make_step(tokens, batch, seed=5300 + batch)
    need = gdp_kernels.workspace_bytes(tokens, batch, step.heads)
    ref = step.mutable()
    ref_out = run(step, ref, fused=fused, out=_zeros_out(step))
    for extra in (
        0,
        4096,
        0,
    ):  # the last call reuses the cached launcher with a caller workspace
        bufs = step.mutable()
        workspace = torch.full((need + extra,), 0xFF, dtype=torch.uint8, device="cuda")
        out = run(step, bufs, fused=fused, out=_zeros_out(step), workspace=workspace)
        assert torch.equal(bits(out), bits(ref_out)), extra
        for n in ref:
            assert torch.equal(bits(bufs[n]), bits(ref[n])), (extra, n)
    bufs = step.mutable()
    snapshot = {n: t.clone() for n, t in bufs.items()}
    bad = {
        "short": torch.empty(need - 16, dtype=torch.uint8, device="cuda"),
        "misaligned": torch.empty(need + 16, dtype=torch.uint8, device="cuda")[8:],
        "16-B aligned": torch.empty(need + 128, dtype=torch.uint8, device="cuda")[16:],
        "dtype": torch.empty(need // 2, dtype=torch.int16, device="cuda"),
    }
    for name, workspace in bad.items():
        with pytest.raises(ValueError, match="workspace"):
            run(step, bufs, fused=fused, out=_zeros_out(step), workspace=workspace)
        for n, t in bufs.items():
            assert torch.equal(bits(t), bits(snapshot[n])), (name, n)


# ------------------------------------------------------------------------------- 64-bit pool and batch offsets
def _devbits(t):
    """t's bits as an integer tensor on its own device (no host copy of the large tensors)."""
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def _untouched(t, keep, fillbits):
    """Every element of t outside the leading-mode index set `keep` still holds the fill pattern (no stray write)."""
    mask = torch.ones(t.shape[0], dtype=torch.bool, device=t.device)
    mask[keep] = False
    bits = _devbits(t)
    ok = torch.ones((), dtype=torch.bool, device=t.device)
    for rows in torch.nonzero(mask).flatten().split(256):
        ok &= (bits[rows] == fillbits).all()
    return bool(ok)


# Pool slots past every 32-bit element offset of the pool tensors at H80 / R24: K history buffer slot 6390 is element
# 4.7e9 (> 2^32), U history buffer 2.4e9, checkpoint 4.2e9, conv-state line 6391 4.3e9 (R_c 12). (T, B, short, fused):
# fused=None runs the dispatched kernel (the fused kernel in every such case here on B200); fused=False runs the
# separate pair with one item per CTA (B1).
BIG_POOL, BIG_FIRST = 6400, 6390
POOL_CASES = [
    (8, 1, True, None),
    (8, 1, False, None),
    (8, 4, True, None),
    (8, 1, True, False),
    (8, 8, True, None),
    (8, 8, False, None),
    (4, 8, True, None),
    (4, 1, True, False),
    (6, 8, True, None),
    (5, 1, True, False),
    (2, 8, True, None),
    (1, 1, True, False),
    (3, 4, True, None),
]


@GPU
@pytest.mark.slow
@pytest.mark.parametrize("tokens,batch,short,fused", POOL_CASES)
def test_pool_beyond_2_31(tokens, batch, short, fused):
    """A pool far beyond 2^31 elements per pool tensor (6400 slots, ~31 GB): requests at slots 6390.. write the same
    bytes as the same requests at slots 0..B-1, and nothing else in the pool changes (no wrapped / wrong-slot write).
    Flushing and non-flushing requests (flush_share 0.5; B1 runs once with each)."""
    for flush in (False, True) if batch == 1 else (None,):
        hist = None if flush is None else [10 if flush else 5]
        step = make_step(
            tokens,
            batch,
            seed=2 + batch + 7 * tokens,
            padding=False,
            short=short,
            flush_share=0.5,
            state_indices=list(range(batch)),
            pool=batch,
            hist_len=hist,
        )
        small = step.mutable()
        out_small = run(step, small, fused=fused, out=_zeros_out(step))
        dev = step.x.device
        big, fill = {}, {}
        for name, t in small.items():
            lines = BIG_POOL + 1 if name == "conv_state" else BIG_POOL
            big[name] = torch.full(
                (lines,) + tuple(t.shape[1:]), float("nan"), dtype=t.dtype, device=dev
            )
            fill[name] = _devbits(big[name][:1]).flatten()[0].item()
        rows = slice(BIG_FIRST, BIG_FIRST + batch)
        lines = slice(BIG_FIRST + 1, BIG_FIRST + 1 + batch)
        for name in ("state", "k_hist", "u_hist", "g_hist"):
            big[name][rows] = getattr(step, name)
        big["conv_state"][lines] = step.conv_state[1 : 1 + batch]
        step.state_indices.add_(BIG_FIRST)
        step.conv_state_indices.add_(BIG_FIRST)
        out_big = run(step, big, fused=fused, out=_zeros_out(step))
        assert torch.equal(bits(out_big), bits(out_small))
        for name in ("state", "k_hist", "u_hist", "g_hist"):
            assert torch.equal(bits(big[name][rows]), bits(small[name][:batch])), name
            assert _untouched(big[name], rows, fill[name]), (
                f"{name}: write outside the requests' slots"
            )
        assert torch.equal(
            bits(big["conv_state"][lines]), bits(small["conv_state"][1 : 1 + batch])
        )
        assert _untouched(big["conv_state"], lines, fill["conv_state"]), (
            "conv_state: write outside the lines"
        )
        del big


def _padded_batch(step, batch):
    """step's requests at the end of a batch of `batch` rows; the rows before them are padding (state_indices -1,
    conv line 0, zero in_proj rows)."""
    dev, live, tokens, heads = (
        step.x.device,
        step.state_indices.shape[0],
        step.tokens,
        step.heads,
    )
    pad = batch - live
    proj = torch.zeros(
        (batch * tokens, step.proj.shape[1]), dtype=step.proj.dtype, device=dev
    )
    proj[pad * tokens :] = step.proj

    def ints(fill, tail):
        return torch.cat(
            [torch.full((pad,), fill, dtype=torch.int32, device=dev), tail]
        )

    return Step(
        tokens,
        heads,
        proj,
        proj[:, 64 * heads : 768 * heads],
        proj[:, 768 * heads : 772 * heads],
        step.conv_weight,
        step.conv_state,
        ints(0, step.conv_state_indices),
        step.gate_params,
        step.state,
        step.k_hist,
        step.u_hist,
        step.g_hist,
        ints(-1, step.state_indices),
        ints(0, step.ring_start),
        ints(0, step.hist_len),
        ints(tokens, step.valid_len),
        step.seed,
    )


# (T, B): batch offsets past 2^31 elements in the separate path's q_buf / v_buf / out (T8 B27000: v_buf row 26999 at
# element 3.3e9, q_buf 2.2e9; T4 B53000: q_buf 2.2e9, v_buf 3.3e9, out 1.1e9), and in x / ab / z rows on every path
# (row pitch 772 H = 61760 elements: row 216000 at 1.3e10). The pair's workspace passes 2^31 bytes (a 64-bit run-time
# extent). fused: the fused kernel instead of the separate pair; norm: the gated norm's placement, explicit (the
# dispatch's choice differs by architecture), or None (no norm). The reference is the same requests at the end of a B600 batch: the same
# dispatch row and launch options (> 128 / > 9 waves), so the same bytes. zero_inactive_out=True makes the inactive
# output rows +0 on every path (otherwise unspecified, and the fused kernel leaves them as they were).
@GPU
@pytest.mark.slow
@pytest.mark.parametrize(
    "tokens,batch,fused,norm",
    [
        (8, 27000, False, None),
        (4, 53000, False, None),
        (8, 27000, True, None),
        (4, 53000, True, None),
        (8, 27000, False, "epilogue_lanes"),
        (8, 27000, True, "epilogue_lanes"),
        (4, 53000, False, "standalone"),
    ],
)
def test_batch_beyond_2_31(tokens, batch, fused, norm):
    """A huge batch of padding rows with 6 real requests at its end (short and full drafts): the real requests write
    the bytes they write at the end of a B600 batch, and every padding row's out is +0."""
    live, ref_batch = 6, 600
    step = make_step(
        tokens,
        live,
        seed=90 + tokens,
        padding=False,
        short=True,
        state_indices=list(range(live)),
        pool=live,
    )
    kw = dict(
        fused=fused, zero_inactive_out=True
    )  # +0 in the padding rows and the short drafts' tail tokens
    weight = None
    if norm:
        g = torch.Generator(device="cuda").manual_seed(91 + tokens)
        z = step.proj[:, : 64 * step.heads]
        z.copy_(
            (2.0 * torch.randn(z.shape, generator=g, device="cuda")).to(torch.bfloat16)
        )
        weight = (
            1.0 + 0.5 * torch.randn(64 * step.heads, generator=g, device="cuda")
        ).to(torch.bfloat16)

    def norm_kw(s):
        return (
            dict(
                gated_norm=(s.proj[:, : 64 * s.heads], weight, 1e-5),
                gated_norm_placement=norm,
            )
            if norm
            else {}
        )

    ref_step = _padded_batch(step, ref_batch)
    plans = [
        dispatch.select_kernels(
            tokens,
            b,
            step.heads,
            "cuda",
            fused=fused,
            hist_layout="canonical",
            gated_norm=norm,
        )
        for b in (ref_batch, batch)
    ]
    assert plans[0] == plans[1] and plans[0].gated_norm == norm
    ref_bufs = step.mutable()
    out_ref = run(ref_step, ref_bufs, **kw, **norm_kw(ref_step))[ref_batch - live :]
    bufs = step.mutable()
    big = _padded_batch(step, batch)
    out = torch.full(
        (batch, tokens, step.heads, 64),
        float("nan"),
        dtype=torch.bfloat16,
        device=step.x.device,
    )
    out = run(big, bufs, out=out, **kw, **norm_kw(big))
    assert torch.equal(bits(out[batch - live :]), bits(out_ref))
    assert bool((_devbits(out[: batch - live]) == 0).all()), (
        "padding rows' out must be +0"
    )
    for name in ref_bufs:
        assert torch.equal(bits(bufs[name]), bits(ref_bufs[name])), name


# ----------------------------------------------------------------------------------------------- input checks
def _bad_inputs():
    """(name, a function that edits gdp_conv_replay's (args, kwargs) into an invalid call)."""

    def arg(i, fn):
        def edit(args, kw, step):
            args[i] = fn(args[i], step)

        return edit

    def kwarg(name, value):
        def edit(args, kw, step):
            kw[name] = value(step) if callable(value) else value

        return edit

    heads = 8
    return [
        ("x at T2, ab at T4", arg(0, lambda x, s: x[: 2 * s.state_indices.shape[0]])),
        ("empty batch", lambda a, k, s: a.__setitem__(10, s.state_indices[:0])),
        ("ab copied", arg(1, lambda ab, s: ab.clone())),
        (
            "ab overlaps x",
            arg(
                1, lambda ab, s: s.proj[:, 64 * heads + 8 : 64 * heads + 8 + 4 * heads]
            ),
        ),
        (
            "ab other allocation",
            arg(
                1, lambda ab, s: torch.empty_like(s.proj)[:, 768 * heads : 772 * heads]
            ),
        ),
        ("gate_params shape", arg(5, lambda g, s: g[:, :-1].contiguous())),
        ("gate_params dtype", arg(5, lambda g, s: g.double())),
        ("gate_params strided", arg(5, lambda g, s: torch.stack([g[0], g[1]], 1).t())),
        ("silu", kwarg("silu", "relu")),
        ("flush_min 0", kwarg("flush_min", 0)),
        ("flush_min 10", kwarg("flush_min", 10)),
        (
            "R 15 < 8 + 2T",
            lambda a, k, s: [
                a.__setitem__(i, a[i][:, :, :15].contiguous()) for i in (7, 8, 9)
            ],
        ),
        (
            "K history 16, U / g history 24",
            lambda a, k, s: a.__setitem__(7, a[7][:, :, :16].contiguous()),
        ),
        ("conv rows 5", arg(3, lambda c, s: c[:, :5].contiguous())),
        (
            "state strided",
            arg(6, lambda st, s: st.transpose(2, 3).contiguous().transpose(2, 3)),
        ),
        (
            "out shape",
            kwarg(
                "out",
                lambda s: torch.zeros(
                    (2, 4, heads, 32), dtype=torch.bfloat16, device="cuda"
                ),
            ),
        ),
        ("ring_start misaligned", arg(11, lambda b, s: torch.cat([b[:1], b])[1:])),
        ("seed misaligned", arg(14, lambda d, s: torch.cat([d, d])[1:])),
        ("conv_state_indices int64", arg(4, lambda c, s: c.long())),
        (
            "conv_state_indices misaligned",
            arg(4, lambda c, s: torch.cat([c[:1], c])[1:]),
        ),
        ("null_block_id -2", kwarg("null_block_id", -2)),
        ("null_block_id float", kwarg("null_block_id", 0.0)),
        (
            "conv_weight misaligned",
            arg(
                2,
                lambda w, s: torch.cat([w.flatten()[:1], w.flatten()])[1:].view(
                    w.shape
                ),
            ),
        ),
        ("gate_params on the CPU", arg(5, lambda g, s: g.cpu())),
    ]


@GPU
@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("name,edit", _bad_inputs(), ids=[n for n, _ in _bad_inputs()])
def test_input_validation(name, edit, fused):
    """Every path runs the same host checks: an invalid call raises ValueError before any launch and writes no
    buffer."""
    step = make_step(4, 2, 8, seed=1, padding=False)
    args, kw = (
        list(step.args()),
        dict(scale=SCALE, hist_layout="canonical", fused=fused),
    )
    edit(args, kw, step)
    tensors = [
        t for t in args + list(kw.values()) if isinstance(t, torch.Tensor)
    ]  # out included
    before = [bits(t.clone()) for t in tensors]
    with pytest.raises(ValueError):
        gdp_kernels.gdp_conv_replay(*args, **kw)
    torch.cuda.synchronize()
    after = [bits(t) for t in tensors]
    assert all(torch.equal(x, y) for x, y in zip(before, after, strict=True))


@GPU
@pytest.mark.parametrize(
    "tokens,heads,batch,fused",
    [
        (t, h, b, f)
        for t, b in ((8, 4), (4, 100), (1, 50))
        for h in (6, 10)
        for f in (None, False)
    ],
)
def test_heads_not_multiple_of_4(tokens, heads, batch, fused):
    """H % 4 == 2 (dt_bias = gate_params[1] is 8-B but not 16-B aligned): every path runs. The separate conv's gate
    prep still takes its vector form (8-B aligned gate parameters); the scalar (load-first) form is covered by
    test_lower_bound.test_lower_bound_load_first_gate_prep."""
    step = make_step(tokens, batch, heads, seed=heads * 10 + batch)
    bufs = step.mutable()
    is_fused = fused is None and _fused(tokens, batch, heads)
    out = run(step, bufs, fused=fused, out=_zeros_out(step))
    compare(step, bufs, out, reference(step), zero_rows=not is_fused)


@GPU
@pytest.mark.parametrize(
    "tokens,batch,fused", [(4, 64, False), (8, 64, False), (2, 64, None), (8, 4, None)]
)
def test_padding_conv_state_indices_negative(tokens, batch, fused):
    """Padding rows with conv_state_indices = -1 (vLLM's PAD_SLOT_ID) on both index tensors: nothing is read or
    written for them, also on separate cells whose conv hints the next items' conv-state rows into L2 (B * H > 4096
    items)."""
    step = make_step(tokens, batch, seed=31 + batch)
    pad = step.state_indices < 0
    assert bool(pad.any())
    step.conv_state_indices.masked_fill_(pad, -1)
    bufs = step.mutable()
    is_fused = fused is None and _fused(tokens, batch, step.heads)
    out = run(step, bufs, fused=fused, out=_zeros_out(step))
    compare(step, bufs, out, reference(step), zero_rows=not is_fused)


@GPU
def test_fused_required_above_one_wave():
    """fused=True at 640 items (above one wave of resident CTAs) runs the fused kernel and matches the reference."""
    step = make_step(
        8, 8, seed=1, padding=False
    )  # B * H = 640 > 4 x 148 resident CTA slots
    assert dispatch.select_kernels(8, 8, step.heads, step.x.device, fused=True).fused
    bufs = step.mutable()
    compare(
        step,
        bufs,
        run(step, bufs, fused=True, out=_zeros_out(step)),
        reference(step),
        zero_rows=False,
    )


@GPU
def test_flush_min_edge_accepted():
    """flush_min + T - 1 = 16 is the largest allowed (9 at T8)."""
    step = make_step(8, 2, 8, seed=1, padding=False)
    gdp_kernels.gdp_conv_replay(
        *step.args(step.mutable()),
        scale=SCALE,
        enable_pdl=True,
        hist_layout="canonical",
        flush_min=9,
    )


# ------------------------------------------------------------------------------------------------------ options
@GPU
@pytest.mark.parametrize(
    "tokens,batch", [(8, 4), (8, 12), (8, 16), (4, 64), (1, 4), (1, 12)]
)
@pytest.mark.parametrize("silu", ["tanh", "ex2rcp"])
def test_silu_forms(tokens, batch, silu):
    """Each SiLU form against the FP64 reference of its function (tanh: z (0.5 + 0.5 tanh(z / 2)), the same function
    as z sigmoid(z)) at the default tolerances, on the dispatched path, the fused kernel and the separate pair; the
    fused and separate outputs are bit-identical where both convs run the same channels per thread (the separate
    conv's channels per thread: 4 at <= 640 items or with channels_per_thread=4, else 8; the fused conv 4 with the
    register conv, else 8; otherwise K / Q are within 1 ulp), and the two forms differ (the form reaches the kernels).
    The dispatch is the same for both forms (silu is the caller's, never a dispatch choice)."""
    step = make_step(tokens, batch, seed=400 + batch)
    ref = reference(step, silu=silu)
    outs = {}
    for fused in (None, True, False):
        bufs = step.mutable()
        out = run(step, bufs, silu=silu, fused=fused, out=_zeros_out(step))
        errs = compare(step, bufs, out, ref, zero_rows=True)
        print(
            f"{silu} fused={fused} max errors / max |ref|:",
            {k: f"{v:.2e}" for k, v in errs.items()},
        )
        if fused is not None:
            outs[fused] = (out, bufs)
        if fused is True:
            assert gdp_kernels.fused.LAST_LAUNCH["silu"] == silu
    select = lambda fused: dispatch.select_kernels(
        tokens,
        batch,
        step.heads,
        step.x.device,
        fused=fused,  # noqa: E731
        hist_layout="canonical",
    )
    fused_vec = (
        4 if dict(select(True).knobs).get("fused_conv_engine") == "registers" else 8
    )
    if (
        batch * step.heads > 640
        and select(False).conv.get("channels_per_thread", 8) == fused_vec
    ):
        rows, _, _ = written_masks(step)
        assert torch.equal(bits(outs[True][0])[rows], bits(outs[False][0])[rows]), (
            "out (active rows)"
        )
        for n in outs[True][1]:
            assert torch.equal(bits(outs[True][1][n]), bits(outs[False][1][n])), n
    other = run(
        step,
        step.mutable(),
        silu="ex2rcp" if silu == "tanh" else "tanh",
        fused=True,
        out=_zeros_out(step),
    )
    assert not torch.equal(bits(other), bits(outs[True][0])), (
        "the SiLU form did not reach the fused kernel"
    )


def test_silu_not_a_dispatch_choice():
    """select_kernels takes no SiLU argument (the form is the caller's), and the op's SiLU default is fixed."""
    import inspect

    assert "silu" not in inspect.signature(dispatch.select_kernels).parameters
    assert inspect.signature(gdp_kernels.gdp_conv_replay).parameters[
        "silu"
    ].default in ("ex2rcp", "tanh")


@GPU
@pytest.mark.parametrize(
    "tokens,flush_min", [(8, 1), (8, 5), (4, 1), (4, 5), (1, 1), (2, 5)]
)
def test_flush_min(tokens, flush_min):
    step = make_step(tokens, 16, seed=600 + flush_min, flush_min=flush_min)
    bufs = step.mutable()
    out = run(step, bufs, flush_min=flush_min, out=_zeros_out(step))
    # out is zeroed first: the fused kernel leaves inactive out rows unwritten, the separate pair stores +0
    compare(
        step,
        bufs,
        out,
        reference(step, flush_min=flush_min),
        flush_min=flush_min,
        zero_rows=not _fused(tokens, 16, step.heads),
    )


@GPU
@pytest.mark.parametrize(
    "tokens,batch,ring",
    [(4, 16, 23), (8, 4, 24), (2, 16, 21), (1, 16, 24), (6, 16, 22)],
)
def test_hist_slots_any(tokens, batch, ring):
    """R between the minimum 8 + 2T and the maximum 24 (the T8 size, so buffers sized for T8 serve every T)."""
    step = make_step(tokens, batch, seed=48 + batch, ring=ring)
    bufs = step.mutable()
    out = run(step, bufs, out=_zeros_out(step))
    compare(
        step,
        bufs,
        out,
        reference(step),
        zero_rows=not _fused(tokens, batch, step.heads),
    )


@GPU
def test_mixed_tokens():
    """One pool and conv-state ring (R_c 12) across steps at T8, T4, T1, T6, T2, T8, the caller committing ring_start /
    hist_len between them: positions and histories continue across the T changes."""
    batch, heads = 8, 80
    first = make_step(8, batch, heads, seed=21, conv_rows=12, padding=False)
    bufs = first.mutable()
    ref_bufs = {n: t.cpu() for n, t in first.mutable().items()}
    ring_start, hist = first.ring_start.clone(), first.hist_len.clone()
    g = torch.Generator().manual_seed(3)
    for tokens in (8, 4, 1, 6, 2, 8):
        step = make_step(
            tokens,
            batch,
            heads,
            seed=100 + tokens,
            conv_rows=12,
            padding=False,
            state_indices=first.state_indices.cpu(),
            ring_start=ring_start.cpu(),
            hist_len=hist.cpu(),
            valid_len=[tokens] * batch,
        )
        step.conv_weight, step.gate_params = first.conv_weight, first.gate_params
        step.conv_state_indices = first.conv_state_indices
        before = {n: t.cpu() for n, t in bufs.items()}
        out = run(step, bufs, out=_zeros_out(step))
        ref = reference(step, ref_bufs)
        compare(
            step,
            bufs,
            out,
            ref,
            zero_rows=not _fused(tokens, batch, heads),
            before=before,
        )
        ref_bufs = {n: ref[n] for n in ref_bufs}
        accepted = torch.randint(
            1, tokens + 1, (batch,), generator=g, dtype=torch.int32
        ).to(ring_start.device)
        ring_start, hist = commit(
            step.ring_start, step.hist_len, accepted, step.state_indices
        )


@GPU
@pytest.mark.parametrize("tokens,batch", [(8, 16), (4, 16), (1, 64)])
def test_fused_separate_alternation(tokens, batch):
    """One pool and conv-state ring across steps that alternate the fused kernel and the separate pair
    (fused=True / False / True / False / None), the caller committing ring_start / hist_len between them, with padding
    rows and short drafts: each path continues the other's history buffers, conv state and checkpoint."""
    heads = 40
    first = make_step(tokens, batch, heads, seed=41 + tokens, conv_rows=12)
    bufs = first.mutable()
    ref_bufs = {n: t.cpu() for n, t in first.mutable().items()}
    ring_start, hist = first.ring_start.clone(), first.hist_len.clone()
    g = torch.Generator().manual_seed(5)
    for i, fused in enumerate((True, False, True, False, None)):
        step = make_step(
            tokens,
            batch,
            heads,
            seed=300 + 10 * tokens + i,
            conv_rows=12,
            state_indices=first.state_indices.cpu(),
            ring_start=ring_start.cpu(),
            hist_len=hist.cpu(),
        )
        step.conv_weight, step.gate_params = first.conv_weight, first.gate_params
        step.conv_state_indices = first.conv_state_indices
        before = {n: t.cpu() for n, t in bufs.items()}
        out = run(step, bufs, fused=fused, out=_zeros_out(step))
        ref = reference(step, ref_bufs)
        compare(step, bufs, out, ref, zero_rows=True, before=before)
        ref_bufs = {n: ref[n] for n in ref_bufs}
        accepted = torch.randint(
            1, tokens + 1, (batch,), generator=g, dtype=torch.int32
        ).to(ring_start.device)
        accepted = torch.minimum(accepted, step.valid_len.clamp(min=1))
        ring_start, hist = commit(
            step.ring_start, step.hist_len, accepted, step.state_indices
        )


# ---------------------------------------------------------------------------------------------------- history sizes
@GPU
# Default tier: every T once (its R / R_c pair) and each (B, fused) form once.
@pytest.mark.parametrize(
    "tokens,batch,fused",
    tier(
        [
            (t, b, f)
            for t in range(1, 9)
            for b, f in ((3, None), (16, False), (64, True))
        ],
        lambda c: c[0],
        lambda c: c[1:],
    ),
)
def test_minimal_hist(tokens, batch, fused):
    """The smallest history buffers, R = hist_slots(T) = 8 + 2T, with the package's R_c (which need not divide R: T1 10
    / 4, T3 14 / 8, T5 18 / 8, T6 20 / 8, T7 22 / 12), over three chained steps with ring_start values anywhere in [0,
    lcm(R, R_c)) (histories and windows wrapping the ring, flushes, short drafts, padding), against the FP64
    reference."""
    ring, rows = (
        gdp_kernels.hist_slots(tokens, "canonical"),
        dispatch.CONV_STATE_ROWS[tokens],
    )
    modulus = gdp_kernels.ring_start_modulus(ring, rows, "canonical")
    step = make_step(
        tokens,
        batch,
        seed=300 * tokens + batch,
        ring=ring,
        conv_rows=rows,
        ring_start_max=modulus,
    )
    bufs = step.mutable()
    ref_bufs = {n: t.cpu() for n, t in step.mutable().items()}
    g = torch.Generator().manual_seed(tokens)
    for it in range(3):
        before = {n: t.cpu() for n, t in bufs.items()}
        out = run(step, bufs, fused=fused, out=_zeros_out(step))
        ref = reference(step, ref_bufs)
        compare(
            step,
            bufs,
            out,
            ref,
            zero_rows=not dispatch.select_kernels(
                tokens, batch, step.heads, "cuda", fused=fused, hist_layout="canonical"
            ).fused,
            before=before,
        )
        ref_bufs = {n: ref[n] for n in ref_bufs}
        accepted = torch.randint(
            1, tokens + 1, (batch,), generator=g, dtype=torch.int32
        ).to(step.ring_start.device)
        accepted = torch.minimum(accepted, step.valid_len)
        new_ring_start, new_hist = commit(
            step.ring_start,
            step.hist_len,
            accepted,
            step.state_indices,
            ring=ring,
            modulus=modulus,
        )
        nxt = make_step(
            tokens, batch, seed=300 * tokens + batch + 1 + it, ring=ring, conv_rows=rows
        )
        step.x.copy_(nxt.x)
        step.ab.copy_(nxt.ab)
        step.ring_start.copy_(new_ring_start)
        step.hist_len.copy_(new_hist)
        step.valid_len.copy_(
            torch.where(step.state_indices >= 0, nxt.valid_len, step.valid_len)
        )


@GPU
@pytest.mark.parametrize("ring,rows", [(24, 10), (24, 11)])
def test_mixed_tokens_any_allocation(ring, rows):
    """test_mixed_tokens on history buffers sized for T8 with a conv-state ring other than the package's: R_c does not
    divide R (ring_start wraps at lcm(R, R_c) = 120 / 264), T8 -> T4 -> T1 -> T6 -> T2 -> T7 -> T8 on the same
    allocations."""
    batch, heads = 8, 80
    modulus = gdp_kernels.ring_start_modulus(ring, rows, "canonical")
    first = make_step(
        8,
        batch,
        heads,
        seed=23 + ring,
        ring=ring,
        conv_rows=rows,
        padding=False,
        ring_start_max=modulus,
    )
    bufs = first.mutable()
    ref_bufs = {n: t.cpu() for n, t in first.mutable().items()}
    ring_start, hist = first.ring_start.clone(), first.hist_len.clone()
    g = torch.Generator().manual_seed(ring)
    for tokens in (8, 4, 1, 6, 2, 7, 8):
        step = make_step(
            tokens,
            batch,
            heads,
            seed=200 + tokens,
            ring=ring,
            conv_rows=rows,
            padding=False,
            state_indices=first.state_indices.cpu(),
            ring_start=ring_start.cpu(),
            hist_len=hist.cpu(),
            valid_len=[tokens] * batch,
        )
        step.conv_weight, step.gate_params = first.conv_weight, first.gate_params
        step.conv_state_indices = first.conv_state_indices
        before = {n: t.cpu() for n, t in bufs.items()}
        out = run(step, bufs, out=_zeros_out(step))
        ref = reference(step, ref_bufs)
        compare(
            step,
            bufs,
            out,
            ref,
            zero_rows=not _fused(tokens, batch, heads),
            before=before,
        )
        ref_bufs = {n: ref[n] for n in ref_bufs}
        accepted = torch.randint(
            1, tokens + 1, (batch,), generator=g, dtype=torch.int32
        ).to(ring_start.device)
        ring_start, hist = commit(
            step.ring_start,
            step.hist_len,
            accepted,
            step.state_indices,
            ring=ring,
            modulus=modulus,
        )


@GPU
@pytest.mark.parametrize("tokens", [1, 4, 8])
def test_undersized_hist_raise(tokens):
    """R < 8 + 2T or R_c < T + 2 raises before any launch (nothing written); R = 8 + 2T runs."""
    ring = gdp_kernels.hist_slots(tokens, "canonical")
    for bad_ring, bad_rows in ((ring - 1, tokens + 2), (ring, tokens + 1)):
        step = make_step(
            tokens,
            4,
            seed=9,
            ring=bad_ring,
            conv_rows=bad_rows,
            ring_start=[0, 1, 2, 3],
            hist_len=[0] * 4,
        )
        bufs = step.mutable()
        before = {n: t.clone() for n, t in bufs.items()}
        with pytest.raises(ValueError, match="hist_slots|R_c"):
            gdp_kernels.gdp_conv_replay(
                *step.args(bufs), scale=SCALE, enable_pdl=True, hist_layout="canonical"
            )
        for name in bufs:
            assert torch.equal(bits(bufs[name]), bits(before[name])), name
    step = make_step(
        tokens,
        4,
        seed=9,
        ring=ring,
        conv_rows=tokens + 2,
        ring_start=[0, 1, 2, 3],
        hist_len=[0] * 4,
    )
    gdp_kernels.gdp_conv_replay(
        *step.args(step.mutable()),
        scale=SCALE,
        enable_pdl=True,
        hist_layout="canonical",
    )


@GPU
@pytest.mark.parametrize(
    "tokens,hist_layout",
    [(1, "banked"), (8, "banked"), (1, "canonical"), (8, "canonical")],
)
def test_oversized_hist_raise(tokens, hist_layout):
    """History buffers above the maximum hist_slots(8) (banked S 16, canonical R 24) or a conv-state ring above
    conv_state_rows(8) = 12 raise before any launch (nothing written), at every T; the maxima run at every T."""
    banked = hist_layout == "banked"
    top = gdp_kernels.hist_slots(8, hist_layout)
    ring = 2 * top if banked else top  # make_step's ring: banked 2 S
    for bad_ring, bad_rows in ((ring + (2 if banked else 1), 12), (ring, 13)):
        step = make_step(
            tokens,
            4,
            seed=9,
            ring=bad_ring,
            conv_rows=bad_rows,
            ring_start=[0, 1, 2, 3],
            hist_len=[0] * 4,
            hist_layout=hist_layout,
        )
        bufs = step.mutable()
        before = {n: t.clone() for n, t in bufs.items()}
        with pytest.raises(ValueError, match="maximum"):
            gdp_kernels.gdp_conv_replay(
                *step.args(bufs), scale=SCALE, enable_pdl=True, **step.layout_kwargs()
            )
        for name in bufs:
            assert torch.equal(bits(bufs[name]), bits(before[name])), name
    step = make_step(
        tokens,
        4,
        seed=9,
        ring=ring,
        conv_rows=12,
        ring_start=[0, 1, 2, 3],
        hist_len=[0] * 4,
        hist_layout=hist_layout,
    )
    gdp_kernels.gdp_conv_replay(
        *step.args(step.mutable()), scale=SCALE, enable_pdl=True, **step.layout_kwargs()
    )


def test_banked_views():
    """CPU: banked history buffers [pool, H, 2, S, ...] reach the kernels as [pool, H, 2 S, ...] views of the same memory
    (bank k's slot s at S k + s, also for a strided pool view); the views of the last call on a set of buffers are
    reused for the same tensor objects only, are rebuilt when a buffer's memory changes, and do not keep the buffers
    alive; a non-adjacent bank or a bank dimension other than 2 raises ValueError."""
    import gc

    op = gdp_kernels.op
    op._clear_launchers()
    page = torch.zeros(6, 2 * 80 * 2 * 9 * 3 * 128, dtype=torch.float16)
    k = page[:, : 80 * 2 * 9 * 3 * 128].view(
        6, 80, 2, 9, 3, 128
    )  # slot stride 2 x the block
    u = torch.zeros(6, 80, 2, 9, 3, 64, dtype=torch.float16)
    g = torch.zeros(6, 80, 2, 9)
    views = op._banked_hists(k, u, g)
    assert [tuple(t.shape) for t in views] == [
        (6, 80, 18, 3, 128),
        (6, 80, 18, 3, 64),
        (6, 80, 18),
    ]
    assert views[0].stride() == (k.stride(0),) + k.stride()[1:2] + k.stride()[3:]
    assert all(
        v.data_ptr() == t.data_ptr() for v, t in zip(views, (k, u, g), strict=True)
    )
    k[1, 2, 1, 4, 0, 5] = 7.0  # bank 1, slot 4 -> merged slot 9 + 4
    assert float(views[0][1, 2, 13, 0, 5]) == 7.0
    again = op._banked_hists(k, u, g)
    assert all(a is b for a, b in zip(again, views, strict=True)), (
        "the cached views of the same buffers"
    )
    other = op._banked_hists(k, u.clone(), g)
    assert other[1] is not views[1] and other[1].data_ptr() != views[1].data_ptr()
    u.set_(
        torch.zeros(6, 80, 2, 9, 3, 64, dtype=torch.float16)
    )  # same object, new memory
    assert op._banked_hists(k, u, g)[1].data_ptr() == u.data_ptr()
    del k, views, again, other
    gc.collect()
    assert not op._MERGED, "a freed k_hist's views are dropped"
    for bad in (
        torch.zeros(6, 80, 3, 9, 3, 128, dtype=torch.float16),
        torch.zeros(6, 80, 2, 10, 3, 128, dtype=torch.float16)[:, :, :, :9],
    ):
        with pytest.raises(ValueError, match="adjacent banks"):
            op._banked_hists(bad, u, g)
    with pytest.raises(ValueError, match=r"\[pool, H, 2, S, 3, 128\]"):
        op._banked_hists(u.flatten(2, 3), u, g)


def test_banked_u_scale_views():
    """CPU: a banked FP8 call's u_scale [pool, H, 2, S, 3] reaches the kernels as the [pool, H, 2 S, 3] view of the
    same memory; a bank dimension other than 2 (e.g. a one-bank view of a two-bank buffer, whose stride passes the
    adjacency check) or banks that are not adjacent raise ValueError, also through the op, before any launch."""
    op = gdp_kernels.op
    backing = torch.zeros(6, 8, 2, 9, 3)
    view = op._banked_scale(backing)
    assert tuple(view.shape) == (6, 8, 18, 3) and view.data_ptr() == backing.data_ptr()
    backing[1, 2, 1, 4, 0] = 7.0  # bank 1, slot 4 -> merged slot 9 + 4
    assert float(view[1, 2, 13, 0]) == 7.0
    for bad in (
        backing[:, :, :1],
        torch.zeros(6, 8, 3, 9, 3),
        torch.zeros(6, 8, 2, 10, 3)[:, :, :, :9],
    ):
        with pytest.raises(ValueError, match="banked u_scale"):
            op._banked_scale(bad)
    step = make_step(4, 4, heads=8, device="cpu", hist_layout="banked")
    bufs = step.mutable()
    bufs.update({n: bufs[n].to(FP8) for n in ("state", "k_hist", "u_hist")})
    backing = torch.ones((*step.u_hist.shape[:4], 3), dtype=torch.float32)
    with pytest.raises(ValueError, match="banked u_scale"):
        gdp_kernels.gdp_conv_replay(
            *step.args(bufs),
            scale=SCALE,
            **step.layout_kwargs(),
            state_scale=torch.ones((*step.state.shape[:2], 64), dtype=torch.float32),
            u_scale=backing[:, :, :1],
        )


def test_hist_size_helpers():
    assert [gdp_kernels.hist_slots(t, "canonical") for t in range(1, 9)] == [
        10,
        12,
        14,
        16,
        18,
        20,
        22,
        24,
    ]
    assert [gdp_kernels.hist_slots(t, "banked") for t in range(1, 9)] == [
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
    ]  # per bank
    assert gdp_kernels.ring_start_modulus(24, 12, "canonical") == 24
    assert gdp_kernels.ring_start_modulus(10, 4, "canonical") == 20
    assert gdp_kernels.ring_start_modulus(22, 12, "canonical") == 132
    assert gdp_kernels.ring_start_modulus(16, 12, "banked") == 12
    # the package default is banked
    assert [gdp_kernels.hist_slots(t) for t in range(1, 9)] == [
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
    ]
    assert gdp_kernels.ring_start_modulus(16, 12) == 12
    with pytest.raises(ValueError):
        gdp_kernels.hist_slots(8, "banked16")


def test_odd_heads_raise():
    """An odd H per rank with the unpadded 772*H in_proj row fails host validation with the explicit message (host
    only: the check runs before any tensor is touched on a device)."""
    heads, batch, tokens = 3, 2, 1
    proj = torch.zeros((batch * tokens, 772 * heads), dtype=torch.bfloat16)
    x, ab = proj[:, 64 * heads : 768 * heads], proj[:, 768 * heads :]
    gate_params = torch.zeros((2, heads), dtype=torch.float32)
    indices = torch.zeros(batch, dtype=torch.int32)
    with pytest.raises(
        ValueError,
        match=r"H = 3 GDP heads per rank is odd: H per rank must be even.*16-B row "
        r"stride.*772\*H \+ 4 values",
    ):
        gdp_kernels.gdp_conv_replay(
            x,
            ab,
            None,
            None,
            indices,
            gate_params,
            None,
            None,
            None,
            None,
            indices,
            indices,
            indices,
            indices,
            indices,
            scale=SCALE,
        )


# ------------------------------------------------------------------------------------------------- padding rows
@GPU
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("tokens,batch", [(8, 4), (4, 16), (1, 16), (3, 4)])
def test_all_padding(tokens, batch, state_dtype):
    """A batch of padding rows changes nothing; the separate path writes +0 out rows, the fused kernel leaves out
    untouched."""
    step = make_step(tokens, batch, seed=3, state_indices=[-1] * batch)
    bufs = state_bufs(step, state_dtype)
    before = {name: bits(t) for name, t in bufs.items()}
    out = torch.full(
        (batch, tokens, step.heads, 64),
        -7.0,
        dtype=torch.bfloat16,
        device=step.x.device,
    )
    run(step, bufs, out=out)
    for name, t in bufs.items():
        assert torch.equal(bits(t), before[name]), name
    expected = -7.0 if _fused(tokens, batch, step.heads, state_dtype) else 0.0
    assert bool((out.float() == expected).all())


@GPU
@pytest.mark.parametrize("tokens,batch", [(8, 4), (8, 16), (4, 16), (2, 16), (5, 4)])
def test_padding_garbage_metadata(tokens, batch):
    """Padding rows whose ring_start / hist_len / valid_len are out of range are not read; the fused kernel leaves their
    out rows untouched (sentinel)."""
    step = make_step(tokens, batch, seed=8 + batch)
    pad = step.state_indices < 0
    assert bool(pad.any())
    step.ring_start.masked_fill_(pad, 1000)
    step.hist_len.masked_fill_(pad, 99)
    step.valid_len.masked_fill_(pad, tokens + 3)
    bufs = step.mutable()
    is_fused = _fused(tokens, batch, step.heads)
    out = torch.full(
        (batch, tokens, step.heads, 64),
        -7.0,
        dtype=torch.bfloat16,
        device=step.x.device,
    )
    out = run(step, bufs, out=out)
    compare(step, bufs, out, reference(step), zero_rows=not is_fused)
    if is_fused:
        rows, _, _ = written_masks(step)
        assert bool((out.cpu().float()[~rows] == -7.0).all())


@GPU
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize(
    "tokens,batch,fused",
    [
        (8, 4, False),
        (8, 4, True),
        (4, 64, False),
        (8, 64, False),
        (2, 64, None),
        (8, 64, True),
        (1, 16, None),
        (5, 16, True),
    ],
)
def test_null_block_id(tokens, batch, fused, state_dtype):
    """null_block_id=0 (vLLM's NULL_BLOCK_ID): padding rows with state_indices = conv_state_indices = 0 and
    out-of-range ring_start / hist_len / valid_len write the same bytes as the same rows at -1 with the default; pool
    slot 0 and conv-state line 0 are neither read (NaN there) nor written. Live rows use slots 1.. and lines 2.. .
    Cells: small and CLC launches of the separate pair (B * H > 4096: the conv's L2 hints of later items) and of the
    fused kernel. float8_e4m3fn: the same byte checks (scale pools included); its numerics are test_fp8.py's."""
    pad_rows = [r for r in range(batch) if r % 5 == 2]
    step = make_step(
        tokens,
        batch,
        seed=40 + batch + tokens,
        state_indices=[-1 if r in pad_rows else r + 1 for r in range(batch)],
    )
    pad = step.state_indices < 0
    assert bool(pad.any()) and bool((step.conv_state_indices[pad] == 0).all())
    step.ring_start.masked_fill_(pad, 1000)
    step.hist_len.masked_fill_(pad, 99)
    step.valid_len.masked_fill_(pad, tokens + 3)
    sentinel = torch.full(
        (batch, tokens, step.heads, 64),
        -7.0,
        dtype=torch.bfloat16,
        device=step.x.device,
    )
    bufs_ref = state_bufs(step, state_dtype)
    out_ref = run(step, bufs_ref, fused=fused, out=sentinel.clone())
    if state_dtype != FP8:
        compare(step, bufs_ref, out_ref, reference(step), zero_rows=False)

    step.state_indices.masked_fill_(pad, 0)
    bufs = state_bufs(step, state_dtype)
    for name in bufs:
        bufs[name][0] = float(
            "nan"
        )  # slot 0 / line 0: a read would reach out or a live slot
    nan_slot0 = {name: bits(bufs[name][0].clone()) for name in bufs}
    out = run(step, bufs, fused=fused, out=sentinel.clone(), null_block_id=0)
    assert torch.equal(bits(out), bits(out_ref))
    for name in bufs:
        assert torch.equal(bits(bufs[name][0]), nan_slot0[name]), f"{name}[0] written"
        assert torch.equal(bits(bufs[name][1:]), bits(bufs_ref[name][1:])), name


@GPU
def test_null_block_id_compile_keys():
    """null_block_id=-1 (the default) adds nothing to the compile keys, so its builds are the default builds; 0 is
    in the keys of the conv, GDP and fused builds it runs."""
    from flashinfer.gdp_conv_replay_kernels import conv, fused, gdp

    step = make_step(4, 4, seed=2)
    for null_block_id in (-1, 0):
        for f in (False, True):
            run(step, step.mutable(), fused=f, null_block_id=null_block_id)
    # conv / GDP: the kernels the op builds into the separate pair are keyed in _KERNELS (gdp_kernels.pair)
    for module, cache in (
        (conv, conv._KERNELS),
        (gdp, gdp._KERNELS),
        (fused, fused._COMPILED),
    ):
        keys = [repr(k) for k in cache]
        assert any("('null_block_id', 0)" in k for k in keys), module.__name__
        assert not any("('null_block_id', -1)" in k for k in keys), module.__name__


# ------------------------------------------------------------------------------------------------ in_proj layout
@GPU
@pytest.mark.parametrize(
    "tokens,batch,layout",
    [
        (8, 16, "padded"),
        (4, 16, "padded"),
        (8, 4, "compact"),
        (4, 16, "compact"),
        (2, 16, "padded"),
        (1, 16, "compact"),
    ],
)
def test_inproj_layout(tokens, batch, layout):
    """in_proj rows padded by 64 columns, or holding only the conv channels and the logits (pitch 708 H, x at column
    0): the row pitch is part of the compile key."""
    step = make_step(
        tokens, batch, seed=5 + batch, pitch_pad=64 if layout == "padded" else 0
    )
    if layout == "compact":
        heads = step.heads
        proj = torch.empty(
            (batch * tokens, 708 * heads), dtype=torch.bfloat16, device=step.x.device
        )
        proj[:, : 704 * heads] = step.x
        proj[:, 704 * heads :] = step.ab
        step.x, step.ab = proj[:, : 704 * heads], proj[:, 704 * heads :]
    bufs = step.mutable()
    out = run(step, bufs, out=_zeros_out(step))
    compare(
        step,
        bufs,
        out,
        reference(step),
        zero_rows=not _fused(tokens, batch, step.heads),
    )


@GPU
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize(
    "tokens,batch", [(8, 16), (4, 16), (6, 16), (8, 512), (1, 512)]
)
def test_deterministic(tokens, batch, state_dtype):
    """Two runs on identical inputs (multi-item CLC launches included) write identical bytes (out zeroed first: the
    fused kernel leaves inactive out rows unwritten)."""
    step = make_step(tokens, batch, seed=70 + batch)
    results = []
    for _ in range(2):
        bufs = state_bufs(step, state_dtype)
        out = gdp_kernels.gdp_conv_replay(
            *step.args(bufs),
            scale=SCALE,
            enable_pdl=True,
            hist_layout="canonical",
            out=_zeros_out(step),
            **scale_kwargs(bufs),
        )
        torch.cuda.synchronize()
        results.append((out, bufs))
    assert torch.equal(bits(results[0][0]), bits(results[1][0]))
    for name in results[0][1]:
        assert torch.equal(bits(results[0][1][name]), bits(results[1][1][name])), name


@GPU
@pytest.mark.slow
@pytest.mark.parametrize("tokens,batch", [(8, 1024), (4, 2048), (2, 2048)])
def test_large_batch(tokens, batch):
    """B >= 1024 (more CLC claims than any other case); 32 rows are checked against the reference on a pool built from
    their own slots (rows are independent). B200 dispatches T8 B1024 and T4 B2048 to the fused kernel (the open-ended
    top ranges above 40960 items), whose inactive out rows stay unwritten (no zero_inactive_out): their +0 check
    applies to the separate path only."""
    step = make_step(tokens, batch, seed=batch)
    fused = dispatch.select_kernels(
        tokens, batch, step.heads, step.x.device, hist_layout="canonical"
    ).fused
    bufs = step.mutable()
    out_full = run(step, bufs)
    picked = (
        torch.randperm(batch, generator=torch.Generator().manual_seed(1))[:32]
        .sort()
        .values
    )
    picked = picked[step.state_indices.cpu()[picked] >= 0]
    sub = make_step(
        tokens,
        len(picked),
        seed=0,
        padding=False,
        state_indices=list(range(len(picked))),
        ring_start=step.ring_start.cpu()[picked],
        hist_len=step.hist_len.cpu()[picked],
        valid_len=step.valid_len.cpu()[picked],
        pool=len(picked),
    )
    slots = step.state_indices[picked.to(step.x.device)].long()
    rows = (
        (picked[:, None] * tokens + torch.arange(tokens)).reshape(-1).to(step.x.device)
    )
    sub.x.copy_(step.x[rows])
    sub.ab.copy_(step.ab[rows])
    sub.conv_weight, sub.gate_params = step.conv_weight, step.gate_params
    for name in ("state", "k_hist", "u_hist", "g_hist"):
        setattr(sub, name, getattr(step, name)[slots].contiguous())
    sub.conv_state = torch.cat(
        [step.conv_state[:1], step.conv_state[slots + 1]]
    ).contiguous()
    sub.conv_state_indices = torch.arange(
        1, len(picked) + 1, dtype=torch.int32, device=step.x.device
    )
    ref = reference(sub)
    got = {name: bufs[name][slots] for name in ("state", "k_hist", "u_hist", "g_hist")}
    got["conv_state"] = torch.cat(
        [bufs["conv_state"][:1], bufs["conv_state"][slots + 1]]
    )
    compare(sub, got, out_full[picked.to(step.x.device)], ref, zero_rows=not fused)


# ---------------------------------------------------------------------------------------------- dispatch table
_ARCHS = ("sm_100", "sm_103")
# The tuned H, H1, the log-scale boundaries of the head buckets (tuned_heads, norm_off_heads, gated_norm_heads) and
# head counts above 80.
_HEADS = (
    *dispatch.TUNED_HEADS,
    1,
    3,
    4,
    5,
    6,
    7,
    8,
    11,
    12,
    14,
    15,
    16,
    21,
    22,
    24,
    28,
    29,
    30,
    31,
    56,
    57,
    64,
    96,
    128,
)


def _plan(arch, tokens, batch, heads, **kw):
    """dispatch.select_kernels on `arch`'s tables as (fused, knobs) / (fused, conv, gdp)."""
    saved, dispatch.device_arch = dispatch.device_arch, lambda device: arch
    try:
        p = dispatch.select_kernels(tokens, batch, heads, None, **kw)
    finally:
        dispatch.device_arch = saved
    return (True, dict(p.knobs)) if p.fused else (False, p.conv, p.gdp)


def test_device_arch(monkeypatch):
    """Capability 10.3 -> the sm_103 (B300) tables; 10.0, anything else and no CUDA -> the sm_100 (B200) ones."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for capability, arch in (
        ((10, 3), "sm_103"),
        ((10, 0), "sm_100"),
        ((12, 0), "sm_100"),
        ((9, 0), "sm_100"),
    ):
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device=None, c=capability: c
        )
        dispatch._arch_of_index.cache_clear()
        assert (
            dispatch.device_arch("cuda") == arch
            and dispatch.device_arch(torch.device("cuda", 0)) == arch
        )
    dispatch._arch_of_index.cache_clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert dispatch.device_arch(None) == "sm_100"
    for table in (
        dispatch.SEPARATE_ROWS,
        dispatch.SEPARATE_ROWS_BY_H,
        dispatch.FUSED_ITEMS_BY_ARCH,
        dispatch.FUSED_ITEMS_BY_H,
        dispatch.FUSED_KNOBS_BY_ARCH,
        dispatch.FUSED_KNOBS_BY_H,
    ):
        assert set(table) == set(_ARCHS)


def test_tuned_heads():
    """tuned_heads: the nearest tuned H on a log scale (H5 / H12 -> 10, H15 / H24 -> 20, H29 -> 40, H57+ -> 80); the
    per-H entries exist only for tuned H. A norm-off call whose head bucket is a tuned H reads that H's entries, with
    items = B * H of the real H. No GPU."""
    assert dispatch.TUNED_HEADS == (10, 20, 40, 80)
    assert [
        dispatch.tuned_heads(h) for h in (1, 5, 12, 14, 15, 24, 28, 29, 56, 57, 96)
    ] == [10, 10, 10, 10, 20, 20, 20, 40, 40, 80, 80]
    for tables in (
        dispatch.SEPARATE_ROWS_BY_H,
        dispatch.FUSED_ITEMS_BY_H,
        dispatch.FUSED_KNOBS_BY_H,
    ):
        for arch in _ARCHS:
            assert all(
                set(by_h) <= set(dispatch.TUNED_HEADS) for by_h in tables[arch].values()
            )
    # H16 runs H20's entries at 16 * B items: B300 T3 at 640 items runs H20's separate row, 720 items fused
    assert (
        _plan("sm_103", 3, 40, 16) == _plan("sm_103", 3, 32, 20)
        and not _plan("sm_103", 3, 40, 16)[0]
    )
    assert (
        _plan("sm_103", 3, 45, 16) == _plan("sm_103", 3, 36, 20)
        and _plan("sm_103", 3, 45, 16)[0]
    )


def test_norm_off_heads():
    """Norm-off head buckets: NORM_OFF_HEADS per arch = TUNED_HEADS plus the buckets of NORM_OFF_TABLE (3, 5, 6, 12, 24
    on both arches); a call uses the nearest on a log scale. A NORM_OFF_TABLE bucket's family / knobs / separate tables
    each cover every item count in order, and a banked norm-off call of that bucket runs its family row's choice. No
    GPU."""
    import math

    bounds = {
        3: 3,
        5: 5,
        7: 6,
        10: 10,
        15: 12,
        21: 20,
        30: 24,
        56: 40,
        2048: 80,
    }  # largest H of each bucket
    for arch in _ARCHS:
        heads = dispatch.NORM_OFF_HEADS[arch]
        own = {b for by_h in dispatch.NORM_OFF_TABLE[arch].values() for b in by_h}
        assert set(heads) == set(dispatch.TUNED_HEADS) | own and not own & set(
            dispatch.TUNED_HEADS
        )
        assert heads == (3, 5, 6, 10, 12, 20, 24, 40, 80)
        assert all(
            set(by_h) == {3, 5, 6, 12, 24}
            for by_h in dispatch.NORM_OFF_TABLE[arch].values()
        )
        assert sorted(dispatch.NORM_OFF_TABLE[arch]) == sorted(
            dispatch.SEPARATE_ROWS[arch]
        )
        assert [dispatch.norm_off_heads(h, arch) for h in range(1, 2049)] == [
            next(b for top, b in bounds.items() if h <= top) for h in range(1, 2049)
        ]
        for h in range(1, 2049):
            assert dispatch.norm_off_heads(h, arch) == min(
                heads, key=lambda b: abs(math.log(h / b))
            )
        for tokens, by_h in dispatch.NORM_OFF_TABLE[arch].items():
            for bucket, tables in by_h.items():
                for name in ("family", "knobs", "separate"):
                    rows = tables[name]
                    assert rows[0][0] == 1 and rows[-1][1] == dispatch._UNBOUNDED
                    assert all(
                        b[0] == a[1] + 1 and a[0] <= a[1]
                        for a, b in zip(rows, rows[1:], strict=False)
                    )
                for batch in (1, 3, 64, 512):
                    items = batch * bucket
                    fused = next(
                        r[2] for r in tables["family"] if r[0] <= items <= r[1]
                    )
                    plan = dispatch._select(arch, tokens, batch, bucket, None, "banked")
                    assert plan.fused == fused and plan.gated_norm is None


def _change_points(arch, tokens, heads, layout):
    """The item counts at which a decision of (arch, T, H, layout) can change: every range's lo and hi + 1 of
    fused_items / fused_knobs / separate_rows at H and of the norm-on tables of H's bucket."""
    spans = [
        (lo, hi) for lo, hi, _ in dispatch.fused_items(arch, tokens, heads, layout)
    ]
    spans += [
        (lo, hi) for lo, hi, _ in dispatch.fused_knobs(arch, tokens, heads, layout)
    ]
    spans += [
        (lo, r.max_items) for lo, r in dispatch.separate_rows(arch, tokens, heads)
    ]
    for rows in dispatch.gated_norm_tables(arch, tokens, heads, layout).values():
        spans += [(r[0], r[1]) for r in rows]
    for rows in (dispatch.norm_off_tables(arch, tokens, heads, layout) or {}).values():
        spans += [(r[0], r[1]) for r in rows]
    return {x for lo, hi in spans for x in (lo, hi + 1)}


def _merge_spans(spans):
    """Sorted (lo, hi) spans with touching or overlapping spans merged."""
    out = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return tuple(out)


def _boundary_batches(arch, tokens, heads, layout, max_batch):
    """B on both sides of every change point c (the last B with B * H < c and the first with B * H >= c, i.e. the
    items lo - 1 / lo and hi / hi + 1 mapped to B), B 1, and B 2**12-2**20; decisions are constant between them."""
    out = {1, *(1 << k for k in range(12, 21))}
    for c in _change_points(arch, tokens, heads, layout):
        first = -(-c // heads)  # ceil(c / H): the first B whose items reach c
        out.update(b for b in (first - 1, first) if 1 <= b <= max_batch)
    return sorted(out)


def test_dispatch_resolves(request):
    """Both architectures, both history layouts, norm off / on, fused None / True / False: every call resolves to a
    plan of the requested family whose fused knobs are known knob names, for the tuned H and the head counts around
    the tuned_heads / gated_norm_heads boundaries, at the batches on both sides of every table range boundary (decisions
    are piecewise constant in B * H between them) plus a random sample of B <= 4101. With --full: every B with
    B * H <= 41000 (B <= 4101; and B 2**12-2**20). No GPU."""
    import random

    full = bool(request.config.getoption("--full", default=False))
    rng = random.Random(1234)
    names = gdp_kernels.fused.FusedConvGdpKernel.KNOBS
    for arch in _ARCHS:
        for layout in ("banked", "canonical"):
            for tokens in range(1, 9):
                for heads in _HEADS:
                    top = min(41000 // heads, 4100) + 1
                    if full:
                        batches = (*range(1, top + 1), *(1 << k for k in range(12, 21)))
                    else:
                        batches = (
                            *_boundary_batches(arch, tokens, heads, layout, 1 << 20),
                            *rng.sample(range(1, top + 1), 4),
                        )
                    for batch in batches:
                        for norm in (None, True):
                            for fused in (None, True, False):
                                p = dispatch._select(
                                    arch, tokens, batch, heads, fused, layout, norm
                                )
                                assert fused is None or p.fused == fused, (
                                    arch,
                                    tokens,
                                    batch,
                                    heads,
                                    fused,
                                    layout,
                                )
                                assert set(dict(p.knobs)) <= names and (
                                    p.gated_norm is None
                                ) == (norm is None)


def test_dispatch_structure():
    """Table invariants: shared separate rows ascend and are open-ended; shared knob ranges cover every item count;
    fused=True / False always force the fused kernel / the separate pair; no reverse item order; outside B200 T8 the
    canonical history layout changes only the fused knobs of LAYOUT_FUSED_KNOBS. No GPU."""
    for arch in _ARCHS:
        for tokens in range(1, 9):
            rows = dispatch.SEPARATE_ROWS[arch][tokens]
            assert all(
                a.max_items < b.max_items for a, b in zip(rows, rows[1:], strict=False)
            )
            assert rows[-1].max_items >= 1 << 30
            knobs = dispatch.FUSED_KNOBS_BY_ARCH[arch][tokens]
            spans = _merge_spans((lo, hi) for lo, hi, _ in knobs)
            assert spans == ((1, 1 << 30),), (arch, tokens)
            for heads in (10, 20, 40, 80):
                for batch in (1, 4, 64, 512, 4096):
                    assert _plan(arch, tokens, batch, heads, fused=True)[0]
                    assert not _plan(arch, tokens, batch, heads, fused=False)[0]
                    assert (
                        "reverse_order"
                        not in _plan(arch, tokens, batch, heads, fused=False)[2]
                    )
                    if (arch, tokens) != ("sm_100", 8):
                        banked = _plan(arch, tokens, batch, heads)
                        if banked[0]:
                            banked = (
                                True,
                                banked[1] | dispatch.LAYOUT_FUSED_KNOBS["canonical"],
                            )
                        assert banked == _plan(
                            arch, tokens, batch, heads, hist_layout="canonical"
                        )


def test_dispatch_spot_checks():
    """Cells the per-H tables decide differently per H. No GPU."""
    tef_no_taps = dict(static_shape=True, l2_store_hints=True)
    # B300 T3: the separate pair at H20 B30 and H40 B31, the fused kernel at H20 B88 and H80 B15
    assert (
        _plan("sm_103", 3, 30, 20)[1] == tef_no_taps
        and _plan("sm_103", 3, 31, 40)[1] == tef_no_taps
    )
    assert _plan("sm_103", 3, 88, 20)[0] and _plan("sm_103", 3, 15, 80)[0]
    # B200 T3 H10: the fused kernel at B64, the separate pair at B104, B112 and B128
    assert _plan("sm_100", 3, 64, 10)[0] and not any(
        _plan("sm_100", 3, b, 10)[0] for b in (104, 112, 128)
    )
    # B200 T8 H80: B64 fused with the banked history layout, separate with the canonical one (2241-25600 items)
    assert (
        _plan("sm_100", 8, 64, 80)[0]
        and not _plan("sm_100", 8, 64, 80, hist_layout="canonical")[0]
    )
    # norm on, canonical: B64 H80 and B512 H24 fused (buckets 80 and 24 keep the banked family), B64 H40 separate
    for batch, heads, fused in ((64, 80, True), (512, 24, True), (64, 40, False)):
        assert (
            _plan("sm_100", 8, batch, heads, hist_layout="canonical", gated_norm=True)[
                0
            ]
            == fused
        )


def test_select_kernels_memo(monkeypatch):
    """select_kernels memoizes its plans per (T, B, H, arch, fused, hist_layout, gated_norm); a plan is read-only.
    No GPU."""
    monkeypatch.setattr(dispatch, "device_arch", lambda device: "sm_100")
    plan = dispatch.select_kernels(3, 64, 10, None, fused=False)
    assert dispatch.select_kernels(3, 64, 10, None, fused=False) is plan
    with pytest.raises(TypeError):
        plan.conv["channels_per_thread"] = 4
    with pytest.raises(AttributeError):
        plan.fused = True
    monkeypatch.setattr(
        dispatch, "device_arch", lambda device: "sm_103"
    )  # the arch is part of the key
    assert dispatch.select_kernels(3, 64, 10, None, fused=False) == dispatch._select(
        "sm_103", 3, 64, 10, False, "banked"
    )


# ---- stochastic_rounding modes: a str or None (None follows rand_seed, "shared_value", "none"); anything else raises
# (CPU: the op and the materializer check the mode before any tensor)
_BAD_MODES = [
    (True, TypeError),
    (False, TypeError),
    (1, TypeError),
    (0, TypeError),
    (1.0, TypeError),
    ("philox", ValueError),
    ("Shared_Value", ValueError),
    ("", ValueError),
    ("stochastic", ValueError),
]


@pytest.mark.parametrize("mode,error", _BAD_MODES)
def test_stochastic_rounding_rejects(mode, error):
    from flashinfer.gdp_conv_replay_kernels import host

    with pytest.raises(
        error,
        match="shared_value: one 32-bit random value per step shared by every element, from "
        "`rand_seed`; Philox is not supported",
    ):
        host.stochastic_rounding_enabled(mode)
    positional = [
        None
    ] * 15  # x .. rand_seed: never reached, the mode check comes first
    with pytest.raises(error, match="Philox is not supported"):
        gdp_kernels.gdp_conv_replay(
            *positional, scale=SCALE, enable_pdl=True, stochastic_rounding=mode
        )
    with pytest.raises(error, match="Philox is not supported"):
        gdp_kernels.gdp_conv_replay_materialize(
            *([None] * 16),
            num_heads=8,
            hist_slots=16,
            conv_rows=4,
            state_dtype=torch.float32,
            stochastic_rounding=mode,
        )


def test_stochastic_rounding_modes():
    """None (the default) follows rand_seed: stochastic with one, to nearest without; "shared_value" needs rand_seed
    with an FP16 / BF16 state; "none" never rounds stochastically; an FP32 state is never rounded."""
    from flashinfer.gdp_conv_replay_kernels import host

    seed = object()
    assert host.stochastic_rounding_enabled("shared_value") is True
    assert host.stochastic_rounding_enabled("shared_value", seed) is True
    assert host.stochastic_rounding_enabled("none") is False
    assert host.stochastic_rounding_enabled("none", seed) is False
    assert host.stochastic_rounding_enabled(None) is False
    assert host.stochastic_rounding_enabled(None, seed) is True
    for dtype in ("float16", "bfloat16"):
        assert host.check_rand_seed(True, seed, dtype) is True
        assert host.check_rand_seed(False, None, dtype) is False
        with pytest.raises(ValueError, match="needs rand_seed"):
            host.check_rand_seed(True, None, dtype)
    assert host.check_rand_seed(True, None, "float32") is False
    assert host.check_rand_seed(True, seed, "float32") is False
    import inspect

    for fn in (gdp_kernels.gdp_conv_replay, gdp_kernels.gdp_conv_replay_materialize):
        assert inspect.signature(fn).parameters["stochastic_rounding"].default is None
        assert inspect.signature(fn).parameters["rand_seed"].default is None


@GPU
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_shared_value_without_rand_seed_raises(dtype):
    """stochastic_rounding="shared_value" without rand_seed raises ValueError for an FP16 / BF16 state, before any
    launch and with no buffer written."""
    step = make_step(4, 2, 8, seed=1, padding=False)
    bufs = dict(step.mutable(), state=step.state.to(dtype))
    args = list(step.args(bufs))[:14]
    before = {n: bits(t.clone()) for n, t in bufs.items()}
    with pytest.raises(ValueError, match="needs rand_seed"):
        gdp_kernels.gdp_conv_replay(
            *args,
            scale=SCALE,
            hist_layout="canonical",
            stochastic_rounding="shared_value",
        )
    torch.cuda.synchronize()
    assert all(torch.equal(before[n], bits(t)) for n, t in bufs.items())


@GPU
@pytest.mark.parametrize("dtype,mode", [(torch.float16, "none"), (torch.float32, None)])
def test_unused_rand_seed_ignored(dtype, mode, monkeypatch):
    """A rand_seed the kernels do not read (stochastic_rounding="none", or an FP32 state) is ignored, unchecked: a CPU
    int64 [1] or a CUDA int32 [2] seed gives the bytes of rand_seed=None, on the full path and on the cached launch."""
    from flashinfer.gdp_conv_replay_kernels import op as op_module

    monkeypatch.setattr(op_module, "_LAUNCHERS", {})
    step = make_step(4, 2, 8, seed=1, padding=False)
    start = step.state.to(dtype)

    def call(seed):
        bufs = dict(step.mutable(), state=start.clone())
        args = list(step.args(bufs))[:14]
        out = gdp_kernels.gdp_conv_replay(
            *args,
            seed,
            scale=SCALE,
            hist_layout="canonical",
            stochastic_rounding=mode,
            zero_inactive_out=True,
        )
        torch.cuda.synchronize()
        return out, bufs

    ref_out, ref_bufs = call(None)
    for seed in (
        torch.tensor([7], dtype=torch.int64),
        torch.tensor([7], dtype=torch.int64),
        torch.zeros(2, dtype=torch.int32, device="cuda"),
    ):
        out, bufs = call(seed)
        assert torch.equal(bits(out), bits(ref_out))
        for n in ref_bufs:
            assert torch.equal(bits(bufs[n]), bits(ref_bufs[n])), n


@GPU
@pytest.mark.parametrize(
    "tokens,batch,fused,dtype",
    [
        (8, 4, True, torch.float16),
        (4, 64, False, torch.bfloat16),  # default: fused FP16, separate BF16
        pytest.param(8, 16, False, torch.float16, marks=pytest.mark.slow),
        pytest.param(2, 8, True, torch.bfloat16, marks=pytest.mark.slow),
        pytest.param(8, 16, False, torch.float32, marks=pytest.mark.slow),
    ],
)
def test_stochastic_rounding_modes_match_forced_flag(
    tokens, batch, fused, dtype, monkeypatch
):
    """The rounding modes reach the kernels as their effective compile-time flag: "shared_value" and None with a
    rand_seed give the bytes of the kernels run with stochastic rounding forced on; "none" and None without a rand_seed
    (the default) those with it forced off (forced here by letting True / False through the mode check, so bool(mode)
    reaches the kernels). FP32 state ignores the mode (still validated)."""
    from flashinfer.gdp_conv_replay_kernels import op as op_module

    monkeypatch.setattr(
        op_module, "_LAUNCHERS", {}
    )  # no launcher keyed on a bool mode outlives the test
    step = make_step(tokens, batch, seed=6100 + batch, flush_share=1.0)
    start = step.state.to(dtype)

    def call(mode, check=None, seeded=True):
        bufs = dict(step.mutable(), state=start.clone())
        args = list(step.args(bufs))
        if not seeded:
            args = args[:14]  # rand_seed omitted (None)
        with monkeypatch.context() as m:
            if check is not None:
                m.setattr(op_module, "stochastic_rounding_enabled", check)
            out = gdp_kernels.gdp_conv_replay(
                *args,
                scale=SCALE,
                enable_pdl=True,
                hist_layout="canonical",
                fused=fused,
                stochastic_rounding=mode,
                zero_inactive_out=True,
            )
        torch.cuda.synchronize()
        return out, bufs

    force = lambda mode, rand_seed=None: bool(mode)  # noqa: E731 (forces the kernel flag directly)
    for mode, seeded, flag in (
        ("shared_value", True, True),
        (None, True, True),
        (None, False, False),
        ("none", True, False),
    ):
        out_mode, bufs_mode = call(mode, seeded=seeded)
        out_forced, bufs_forced = call(flag, force)
        assert torch.equal(bits(out_mode), bits(out_forced)), (mode, seeded)
        for n in bufs_mode:
            assert torch.equal(bits(bufs_mode[n]), bits(bufs_forced[n])), (
                mode,
                seeded,
                n,
            )
    sr, rn = call("shared_value")[1]["state"], call("none")[1]["state"]
    if dtype == torch.float32:
        assert torch.equal(bits(sr), bits(rn)), "an FP32 state is never rounded"
    else:
        assert not torch.equal(bits(sr), bits(rn)), (
            "SR and RN flushed checkpoints should differ somewhere"
        )
