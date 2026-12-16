# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gdp_conv_replay with a float32 checkpoint state. The separate GDP compiles a float32 build: it reads the checkpoint
in FP32, narrows it to FP16 only as R's operand, and folds and stores the flushed checkpoint in FP32.

* every T1-8 at B1 / 4 / 9 / 64 / 512 / 600, H80 and H8, on the separate pair (also at batches the default dispatch
  would fuse: its one-item-per-CTA, <= 2-wave and > 2-wave CLC launches) against the FP64 reference with an
  FP32-stored checkpoint (tests/reference.py rounds the stored checkpoint to the state's dtype), flushing and
  non-flushing rows, padding rows and short drafts;
* chains against the reference: T switching on history buffers sized for T8, and fixed history-wrap geometry;
* without flushes the FP32 path writes the FP16 path's bytes (same operand, same kernels) when the FP32 state holds
  FP16 values;
* a long chain under a stress setting (decay near 1, large state): the FP32 checkpoint stays close to an FP64 chain
  that never rounds the state, the FP16 checkpoint (round-to-nearest or stochastic) drifts;
* both history layouts: the banked layout gives the canonical layout's bytes (out, FP32 checkpoint, conv state, history
  appends) over a chain with flushes and bank flips, and canonical ring_start values up to
  ring_start_modulus(R, R_c) > R work;
* graph capture, input checks, and fused requests raising NotImplementedError.
The reference and the canonical-layout tests run hist_layout="canonical" (the package default is banked).
"""

from __future__ import annotations

import pytest
import torch

from fixtures import GPU, SCALE, bits, head_to_op_channels, make_step, tier
from reference import commit
from test_gdp_conv_replay import TOL, compare, reference, written_masks
from test_hist_layout import HIST_NAMES, append_slots, decode_banked, to_banked
from test_hist_layout import _run as run_layout

import flashinfer.gdp_conv_replay_kernels as gdp_kernels

pytestmark = GPU

# The FP32 checkpoint fold: decay x the FP32 checkpoint (FP32 FMA in registers) plus the fold MMA's FP32 accumulator
# of the history, whose D operand (history weight x stored U, FP32) enters as an FP16 hi / lo pair (GdpStages._build_d
# split), so the products are carried to about 2^-22. Against the FP64 fold of the stored operands the error is a few
# FP32 ulps; the bound 2e-6 of max |ref| is about 4x the largest measured on B200. Storage is checked separately: the
# stored values are FP32, not FP16 round trips (_assert_fp32_values).
TOL32 = dict(TOL, state=2e-6)


def _assert_fp32_values(step, bufs):
    """The flushed checkpoints hold FP32 values: at most 5 % of them are exactly FP16-representable (an FP16 round
    trip would make all of them so)."""
    _, _, flushed = written_masks(step)
    values = bufs["state"].cpu()[flushed]
    if values.numel():
        share = float((values == values.half().float()).float().mean())
        assert share < 0.05, (
            f"{share:.1%} of the flushed FP32 checkpoint values are FP16 values"
        )


def _fp32(bufs):
    bufs = dict(bufs)
    bufs["state"] = bufs["state"].float()
    return bufs


def run32(step, bufs, **kw):
    kw.setdefault("hist_layout", "canonical")
    kw.setdefault("enable_pdl", True)
    kw.setdefault(
        "zero_inactive_out", True
    )  # (the separate pair zeroes them anyway; False = unspecified)
    out = gdp_kernels.gdp_conv_replay(*step.args(bufs), scale=SCALE, **kw)
    torch.cuda.synchronize()
    return out


# Every T at B1 / 4 / 9 / 64 / 512 / 600: at H80 one item per CTA (B <= 7), <= 2 waves (B9 / B64 CLC) and > 2
# waves (B512 / 600; B600 is the largest timed row); at H8 every launch is one item per CTA up to B64.
BATCHES = (1, 4, 9, 64, 512, 600)
CASES = [(t, b, 80) for t in range(1, 9) for b in BATCHES] + [
    (t, b, 8) for t in range(1, 9) for b in BATCHES
]
# Minimal canonical history buffers R = 8 + 2T with ring_start values up to ring_start_modulus(R, R_c) (> R: the fold
# reduces ring_start mod R).
MINIMAL = [(8, 16), (4, 16), (3, 16), (1, 8)]


def _minimal_step(tokens, batch, seed, **kw):
    ring, rows = (
        gdp_kernels.hist_slots(tokens, "canonical"),
        gdp_kernels.conv_state_rows(tokens),
    )
    return make_step(
        tokens,
        batch,
        seed=seed,
        ring=ring,
        conv_rows=rows,
        ring_start_max=gdp_kernels.ring_start_modulus(ring, rows, "canonical"),
        **kw,
    )


# Default tier (the FP32 state runs the separate pair only): the first case of each T at H80, the first at H8 and at
# B >= 512, and the minimal history buffers at T8 and T1.
TIER = tier(
    [c + ("default",) for c in CASES] + [c + (80, "minimal") for c in MINIMAL],
    lambda c: c[0] if c[2:] == (80, "default") else None,
    lambda c: "h8" if c[2] == 8 else None,
    lambda c: "large" if c[1] >= 512 else None,
    lambda c: c[0] if c[3] == "minimal" and c[0] in (1, 8) else None,
)


@pytest.mark.parametrize("tokens,batch,heads,hists", TIER)
def test_fp32_step_matches_reference(tokens, batch, heads, hists):
    """One step, padding rows, short drafts, flushing and non-flushing rows, NaN in every history slot outside the
    window: out, history buffers and conv state as on the FP16 path, the flushed FP32 checkpoints within 2e-6 of max
    |ref|, every other checkpoint bit for bit unchanged."""
    seed = 8100 + 10 * tokens + batch + heads
    step = (
        make_step(tokens, batch, heads, seed=seed, flush_share=0.5)
        if hists == "default"
        else _minimal_step(tokens, batch, seed + 5, flush_share=0.5)
    )
    bufs = _fp32(step.mutable())
    ref = reference(step, {"state": bufs["state"].cpu()})
    out = run32(step, bufs)
    errs = compare(step, bufs, out, ref, zero_rows=True, tol=TOL32)
    _assert_fp32_values(step, bufs)
    print(
        f"T{tokens} B{batch} H{heads} fp32 state, max errors / max |ref|:",
        {k: f"{v:.2e}" for k, v in errs.items()},
    )


def reference_chain(
    steps,
    state_dtype,
    batch=8,
    *,
    ring=24,
    conv_rows=12,
    ring_start=None,
    hist_len=None,
    seed=0,
    tol=None,
    **kw,
):
    """Chained steps of T = steps[i] on one pool and one set of history buffers (sized for the largest T), each against
    the FP64 reference run on the op's own buffers before the step (the reference stores the checkpoint in state_dtype
    with round to nearest); the caller's metadata update between steps. ring_start / hist_len: the first step's fixed
    metadata. Returns the per-step max errors."""
    first = make_step(
        steps[0],
        batch,
        seed=seed,
        ring=ring,
        conv_rows=conv_rows,
        ring_start=ring_start,
        hist_len=hist_len,
        state_indices=list(range(batch)),
        flush_share=0.5,
    )
    bufs = first.mutable()
    bufs["state"] = bufs["state"].to(state_dtype)
    meta = dict(ring_start=first.ring_start.clone(), hist_len=first.hist_len.clone())
    g = torch.Generator().manual_seed(seed)
    errors = []
    for i, tokens in enumerate(steps):
        step = make_step(
            tokens,
            batch,
            seed=seed + 10 * (i + 1),
            ring=ring,
            conv_rows=conv_rows,
            state_indices=list(range(batch)),
            ring_start=meta["ring_start"].cpu(),
            hist_len=meta["hist_len"].cpu(),
        )
        step.conv_state_indices = first.conv_state_indices
        before = {n: t.cpu() for n, t in bufs.items()}
        ref = reference(step, before)
        out = run32(step, bufs, **kw)
        errors.append(
            compare(step, bufs, out, ref, zero_rows=True, before=before, tol=tol)
        )
        accepted = torch.tensor(
            [
                int(torch.randint(1, int(v) + 1, (1,), generator=g))
                for v in step.valid_len
            ],
            dtype=torch.int32,
            device="cuda",
        )
        meta["ring_start"], meta["hist_len"] = commit(
            step.ring_start, step.hist_len, accepted, step.state_indices, ring=ring
        )
    return errors


def test_fp32_tokens_switch():
    """T8 -> T4 -> T1 -> T6 -> T2 -> T7 -> T3 -> T5 -> T8 on history buffers sized for T8 (R 24, R_c 12), FP32 state,
    every step against the reference (flushes on about half the rows of the first step, then wherever the chain reaches
    flush_min). The banked layout is tied to canonical bit for bit by test_fp32_banked_matches_canonical."""
    errors = reference_chain(
        (8, 4, 1, 6, 2, 7, 3, 5, 8), torch.float32, seed=8800, tol=TOL32
    )
    assert any("state" in e for e in errors)


@pytest.mark.parametrize("tokens", [8, 4, 1, 2])
def test_fp32_hist_wrap(tokens):
    """test_contract.test_hist_wrap's geometry with an FP32 state: a history across slot R-1 -> 0, a window across it,
    a window starting at 0, a flush whose new ring_start wraps; two chained steps against the reference."""
    rows = gdp_kernels.conv_state_rows(tokens)
    ring_start = [20, 14, 16, 20, rows - 1, 5, 0, 23]
    hist = [8, 8, 8, 12, 0, 3, 9, 1]
    errors = reference_chain(
        (tokens, tokens),
        torch.float32,
        ring_start=ring_start,
        hist_len=hist,
        seed=8900 + tokens,
        tol=TOL32,
        conv_rows=rows,
    )
    assert "state" in errors[0]


@pytest.mark.parametrize("tokens,batch", [(8, 16), (4, 64), (1, 8), (6, 8)])
def test_fp32_nonflush_matches_fp16_bytes(tokens, batch):
    """No flush and an FP32 state holding FP16 values: the GDP reads the same FP16 operand, so out and the history
    buffers are the FP16 path's bytes, and both checkpoints are unchanged."""
    step = make_step(tokens, batch, seed=8300 + 10 * tokens + batch, flush_share=0.0)
    b16 = step.mutable()
    b32 = _fp32(step.mutable())
    state32 = b32["state"].clone()
    o16 = run32(step, b16, fused=False, stochastic_rounding="none")
    o32 = run32(step, b32)
    assert torch.equal(bits(o16), bits(o32))
    for name in ("k_hist", "u_hist", "g_hist", "conv_state"):
        assert torch.equal(bits(b16[name]), bits(b32[name])), name
    assert torch.equal(bits(b32["state"]), bits(state32))


def test_fp32_fused_not_implemented():
    step = make_step(8, 4, seed=8400)
    bufs = _fp32(step.mutable())
    before = {n: t.clone() for n, t in bufs.items()}
    with pytest.raises(NotImplementedError, match="float32"):
        gdp_kernels.gdp_conv_replay(
            *step.args(bufs),
            scale=SCALE,
            enable_pdl=True,
            fused=True,
            hist_layout="canonical",
        )
    for name in bufs:
        assert torch.equal(bits(bufs[name]), bits(before[name])), name


def test_fp32_bad_state_changes_nothing():
    """A non-contiguous FP32 state raises ValueError before any launch."""
    step = make_step(8, 16, seed=8500)
    bufs = step.mutable()
    wide = torch.zeros(
        bufs["state"].shape[:-1] + (256,), dtype=torch.float32, device="cuda"
    )
    bufs["state"] = wide[..., :128]
    before = {n: t.clone() for n, t in bufs.items()}
    with pytest.raises(ValueError):
        gdp_kernels.gdp_conv_replay(
            *step.args(bufs), scale=SCALE, enable_pdl=True, hist_layout="canonical"
        )
    torch.cuda.synchronize()
    for name in bufs:
        assert torch.equal(bits(bufs[name]), bits(before[name])), name


@pytest.mark.parametrize(
    "tokens,batch,sizes",
    [
        (8, 16, "padded"),
        (8, 64, "minimal"),
        (4, 16, "minimal"),
        (1, 8, "padded"),
        (5, 12, "minimal"),
    ],
)
def test_fp32_banked_matches_canonical(tokens, batch, sizes):
    """FP32 state on both history layouts: 3 chained steps (flushes, bank flips, padding rows, short drafts; canonical
    ring_start values up to ring_start_modulus) give bit-identical out, FP32 checkpoint and conv state, the banked
    appends equal the canonical ones, no stray history writes, and the banked history decodes to the canonical one
    (test_hist_layout's helpers; there the FP16 state)."""
    ring = 24 if sizes == "padded" else gdp_kernels.hist_slots(tokens, "canonical")
    rb = (
        32 if sizes == "padded" else 2 * gdp_kernels.hist_slots(tokens, "banked")
    )  # 2 S slots
    rows = gdp_kernels.conv_state_rows(tokens)
    modulus = gdp_kernels.ring_start_modulus(ring, rows, "canonical")
    step = make_step(
        tokens,
        batch,
        seed=8700 + 10 * tokens + batch,
        ring=ring,
        conv_rows=rows,
        ring_start_max=modulus,
        flush_share=0.5,
    )
    g = torch.Generator().manual_seed(8700 + batch)
    bank = torch.randint(0, 2, (batch,), generator=g, dtype=torch.int32).cuda()
    meta = dict(
        ring_start=step.ring_start.clone(),
        hist_len=step.hist_len.clone(),
        valid_len=step.valid_len.clone(),
    )
    banked_meta = dict(meta, ring_start=meta["ring_start"] % rows)
    canon = dict(
        conv_state=step.conv_state.clone(),
        state=step.state.float(),
        **{n: getattr(step, n).clone() for n in HIST_NAMES},
    )
    banked = dict(
        conv_state=step.conv_state.clone(),
        state=step.state.float(),
        **to_banked(step, bank, rb),
    )
    flushes = 0
    for it in range(3):
        if it:
            nxt = make_step(tokens, batch, seed=8700 + 10 * tokens + batch + 7 * it)
            step.x, step.ab, step.seed = nxt.x, nxt.ab, nxt.seed
        before = {n: banked[n].clone() for n in HIST_NAMES}
        state_before = canon["state"].clone()
        out_c = run_layout(step, canon, meta, None)
        out_b = run_layout(
            step, banked, banked_meta, None, hist_layout="banked", hist_bank=bank
        )
        assert torch.equal(bits(out_c), bits(out_b)), "out"
        assert torch.equal(bits(canon["state"]), bits(banked["state"])), (
            "FP32 checkpoint"
        )
        assert torch.equal(bits(canon["conv_state"]), bits(banked["conv_state"])), (
            "conv state"
        )
        flush = (meta["hist_len"] >= 9) & (step.state_indices >= 0)
        flushes += int(flush.sum())
        changed = (canon["state"] != state_before).flatten(1).any(1).cpu()
        flushed_slots = torch.zeros_like(changed)
        flushed_slots[step.state_indices[flush].long().cpu()] = True
        assert not bool((changed & ~flushed_slots).any()), (
            "a checkpoint changed without a flush"
        )
        written = {
            n: torch.zeros(banked[n].shape[:3], dtype=torch.bool, device="cuda")
            for n in HIST_NAMES
        }
        for r in range(batch):
            slot = int(step.state_indices[r])
            if slot < 0:
                continue
            for cs, bs in append_slots(
                int(meta["ring_start"][r]),
                int(meta["hist_len"][r]),
                int(meta["valid_len"][r]),
                int(bank[r]),
                ring=ring,
                rb=rb,
            ):
                for n in HIST_NAMES:
                    written[n][slot, :, bs] = True
                    assert torch.equal(
                        bits(canon[n][slot, :, cs]), bits(banked[n][slot, :, bs])
                    ), (n, r)
        for n in HIST_NAMES:
            assert torch.equal(
                bits(banked[n][~written[n]]), bits(before[n][~written[n]])
            ), f"{n}: stray write"
        accepted = torch.tensor(
            [
                int(torch.randint(1, int(v) + 1, (1,), generator=g))
                for v in meta["valid_len"]
            ],
            dtype=torch.int32,
            device="cuda",
        )
        fl = meta["hist_len"] >= 9
        meta["ring_start"] = torch.where(
            fl, (meta["ring_start"] + meta["hist_len"]) % modulus, meta["ring_start"]
        ).to(torch.int32)
        banked_meta["ring_start"] = torch.where(
            fl,
            (banked_meta["ring_start"] + meta["hist_len"]) % rows,
            banked_meta["ring_start"],
        ).to(torch.int32)
        bank = (bank ^ fl.to(torch.int32)).to(torch.int32)
        meta["hist_len"] = (torch.where(fl, 0, meta["hist_len"]) + accepted).to(
            torch.int32
        )
        banked_meta["hist_len"] = meta["hist_len"]
        meta["valid_len"] = torch.where(
            step.state_indices >= 0,
            torch.randint(
                1, tokens + 1, (batch,), generator=g, dtype=torch.int32
            ).cuda(),
            meta["valid_len"],
        ).to(torch.int32)
        banked_meta["valid_len"] = meta["valid_len"]
        for (slot, t), entries in decode_banked(
            banked, meta, bank, step.state_indices
        ).items():
            r = step.state_indices.tolist().index(slot)
            for n, e in zip(HIST_NAMES, entries, strict=True):
                assert torch.equal(
                    bits(canon[n][slot, :, (int(meta["ring_start"][r]) + t) % ring]),
                    bits(e),
                ), (n, slot, t)
    assert flushes > 0


def test_fp32_graph_replay():
    """Captured in a CUDA graph: a replay writes the eager run's bytes."""
    step = make_step(8, 16, seed=8600, padding=True, flush_share=0.6)
    bufs = _fp32(step.mutable())
    initial = {n: t.clone() for n, t in bufs.items()}
    out = torch.zeros((16, 8, step.heads, 64), dtype=torch.bfloat16, device="cuda")

    def restore():
        for n, t in bufs.items():
            t.copy_(initial[n])
        out.zero_()

    def call():
        gdp_kernels.gdp_conv_replay(
            *step.args(bufs),
            scale=SCALE,
            enable_pdl=True,
            out=out,
            hist_layout="canonical",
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
    _, _, flushed = written_masks(step)
    assert bool(flushed.any())


PATHS = {
    "fp16_sr": (torch.float16, True),
    "fp16_rn": (torch.float16, False),
    "fp32": (torch.float32, False),
    "bf16_sr": (torch.bfloat16, True),
    "bf16_rn": (torch.bfloat16, False),
}


def chain_errors(
    tokens=8,
    batch=16,
    heads=16,
    steps=24,
    *,
    stress=True,
    seed=77,
    log=print,
    paths=("fp16_sr", "fp16_rn", "fp32"),
):
    """Run `steps` chained steps on the implementations named in `paths` (PATHS: FP16 / BF16 checkpoint with stochastic
    rounding or round-to-nearest, FP32), each carrying its own state, and an FP64 reference chain whose checkpoint is
    never rounded (history buffers still FP16 / FP32 as stored). Returns per-step max errors / max |ref| of the
    checkpoints of active requests and of the out rows. stress: decay near 1 (A_log -7) and a 10x larger initial state,
    so the history folds into a large, long-lived checkpoint."""
    step = make_step(
        tokens, batch, heads, seed=seed, padding=True, short=True, flush_share=0.5
    )
    g = torch.Generator().manual_seed(seed)
    if stress:
        step.gate_params[0].fill_(-7.0)
    initial = step.mutable()
    if stress:
        initial["state"].mul_(10)
    paths = {
        k: {
            n: (t.to(PATHS[k][0]) if n == "state" else t).clone()
            for n, t in initial.items()
        }
        for k in paths
    }
    ref_bufs = {n: t.cpu() for n, t in initial.items()}
    ref_bufs["state"] = ref_bufs["state"].double()
    active = (step.state_indices >= 0).cpu()
    slots = step.state_indices.cpu()[active].long()
    history = []
    for i in range(steps):
        draw = (0.3 * torch.randn(step.x.shape, generator=g)).to(torch.bfloat16)
        step.x.copy_(
            head_to_op_channels(draw, step.heads)
        )  # head-major draw, op order (fixtures)
        step.ab.copy_(torch.randn(step.ab.shape, generator=g).to(torch.bfloat16))
        if stress:
            step.ab[:, 3 * heads :].fill_(
                -4.0
            )  # a logits: softplus(-4 + dt_bias) small, decay near 1
        valid = torch.full((batch,), tokens, dtype=torch.int32)
        step.valid_len.copy_(valid)
        step.seed.copy_(
            torch.randint(0, 2**31 - 1, (1,), generator=g, dtype=torch.int64)
        )
        outs = {}
        for name, bufs in paths.items():
            kw = dict(
                stochastic_rounding="shared_value" if PATHS[name][1] else "none",
                fused=False,
            )
            outs[name] = run32(step, bufs, **kw)
        ref = reference(step, ref_bufs)
        ref_bufs = {n: ref[n] for n in ref_bufs}
        rows, _, _ = written_masks(step)
        want_state = ref["state"][slots]
        want_out = ref["out"][rows]
        row = {}
        for name, bufs in paths.items():
            got = bufs["state"].cpu()[slots].double()
            row[f"state_{name}"] = float(
                (got - want_state).abs().max() / want_state.abs().max()
            )
            got_out = outs[name].double().cpu()[rows]
            row[f"out_{name}"] = float(
                (got_out - want_out).abs().max() / want_out.abs().max()
            )
        history.append(row)
        log(f"step {i}: " + " ".join(f"{k} {v:.2e}" for k, v in row.items()))
        accepted = (
            (torch.randint(0, tokens, (batch,), generator=g) + 1)
            .to(torch.int32)
            .to(step.ring_start.device)
        )
        accepted = torch.where(step.state_indices >= 0, accepted, 0)
        ring_start, hist = commit(
            step.ring_start, step.hist_len, accepted, step.state_indices
        )
        step.ring_start.copy_(ring_start)
        step.hist_len.copy_(hist)
    return history


@pytest.mark.parametrize("stress", [False, True])
def test_fp32_chain_accuracy(stress):
    """Over 24 chained steps (about 10 flushes per request) against the FP64 chain, last 8 steps: the FP32 checkpoint is
    no farther than either FP16 checkpoint at every step (stress: at most half as far), and its outputs are no worse.
    The FP32 path's remaining error is not storage or fold error (test_fp32_step_matches_reference bounds one fold):
    the U values the GDP computes (FP16 tensor-core solve, FP16 U history buffer) differ from the FP64 chain's by
    rounding, and every fold adds them."""
    hist = chain_errors(stress=stress)
    tail = hist[-8:]
    ratio = 0.5 if stress else 1.0
    for row in tail:
        assert row["state_fp32"] <= ratio * min(
            row["state_fp16_rn"], row["state_fp16_sr"]
        ), row
    worst = {k: max(r[k] for r in tail) for k in tail[0]}
    assert (
        worst["out_fp32"]
        <= 1.05 * min(worst["out_fp16_rn"], worst["out_fp16_sr"]) + 1e-4
    ), worst
    assert worst["out_fp32"] <= TOL["out"], worst
