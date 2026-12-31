# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""hist_layout="banked" against the canonical layout: the same steps on both layouts give bit-identical out, checkpoint
and conv state, and the banked history buffers decode (`decode_banked`) to the canonical history buffers' appended and
retained history, bit for bit, over a multi-step chain with flushes, bank flips, padding rows, short drafts and wrapping
canonical ring_start values. The banked history buffers start NaN outside every history, and every banked slot a step
must not write is compared bit for bit. The numerics are the canonical path's (test_gdp_conv_replay.py checks those
against the FP64 reference; the fused / separate alternation over changing T here checks its canonical chain against it
too)."""

from __future__ import annotations

import pytest
import torch

from fixtures import (
    FP8,
    GPU,
    SCALE,
    STATE_DTYPES,
    b200_fused,
    bank_hist,
    bits,
    make_step,
    state_bufs,
    tier,
)

import flashinfer.gdp_conv_replay_kernels as gdp_kernels

pytestmark = GPU

R, RB = (
    24,
    32,
)  # the T8 sizes, the maxima (R >= 8 + 2T and banks >= 8 + T also work: the "minimal" cases)
HIST_NAMES = ("k_hist", "u_hist", "g_hist")
# float8_e4m3fn: the U ring's row scales are a history buffer too (banked like u_hist); the K ring's scales are implied
# (no op argument).
FP8_HIST_NAMES = HIST_NAMES + ("u_scale",)
# The banked history buffers here are the kernels' [pool, H, RB = 2 S, ...] views (slot S k + s); _run passes the op
# their [pool, H, 2, S, ...] form (fixtures.bank_hist, the same memory).


def to_banked(step, bank, rb=RB, src=None, names=HIST_NAMES):
    """Canonical history buffers (step's, or the dict src's) -> banked (rb = 2 S slots, banks of S): request r's history
    entry t < P at slot S bank[r] + t; every other slot NaN."""
    out = {}
    ring = step.k_hist.shape[2]
    get = (lambda n: getattr(step, n)) if src is None else src.__getitem__  # noqa: E731
    for name in names:
        c = get(name)
        out[name] = torch.full(
            (c.shape[0], c.shape[1], rb) + tuple(c.shape[3:]),
            float("nan"),
            dtype=c.dtype,
            device=c.device,
        )
    for r in range(step.state_indices.shape[0]):
        slot = int(step.state_indices[r])
        if slot < 0:
            continue
        ring_start, p, k = int(step.ring_start[r]), int(step.hist_len[r]), int(bank[r])
        for name in names:
            for t in range(p):
                out[name][slot, :, rb // 2 * k + t] = get(name)[
                    slot, :, (ring_start + t) % ring
                ]
    return out


def append_slots(ring_start, hist_len, valid_len, bank, flush_min=9, ring=R, rb=RB):
    """(canonical slot, banked slot) of each token a request's step appends."""
    flush = hist_len >= flush_min
    first = rb // 2 * (bank ^ int(flush)) + (0 if flush else hist_len)
    return [((ring_start + hist_len + t) % ring, first + t) for t in range(valid_len)]


def decode_banked(banked, meta, bank, state_indices, names=HIST_NAMES):
    """The logical history of every active request as {(slot, t): (K, U, g)} from banked history buffers (slot S bank +
    t)."""
    hist = {}
    bank_slots = banked["k_hist"].shape[2] // 2
    for r in range(state_indices.shape[0]):
        slot = int(state_indices[r])
        if slot >= 0:
            for t in range(int(meta["hist_len"][r])):
                hist[(slot, t)] = tuple(
                    banked[n][slot, :, bank_slots * int(bank[r]) + t] for n in names
                )
    return hist


def _run(step, bufs, meta, fused, **layout):
    """One op call; the canonical layout unless `layout` names one (the package default is banked). Banked buffers
    (bufs: the [pool, H, 2 S, ...] views) go to the op as [pool, H, 2, S, ...]; banked=False passes them as given."""
    layout.setdefault("hist_layout", "canonical")
    as_banked = layout.pop("banked", layout["hist_layout"] == "banked")
    hists = [bank_hist(bufs[n]) if as_banked else bufs[n] for n in HIST_NAMES]
    if (
        "state_scale" in bufs
    ):  # float8_e4m3fn (fixtures.fp8_bufs): the scales, u_scale in the history layout
        layout.update(
            state_scale=bufs["state_scale"],
            u_scale=bank_hist(bufs["u_scale"]) if as_banked else bufs["u_scale"],
        )
    out = torch.zeros(
        (step.state_indices.shape[0], step.tokens, step.heads, 64),
        dtype=torch.bfloat16,
        device="cuda",
    )
    gdp_kernels.gdp_conv_replay(
        step.x,
        step.ab,
        step.conv_weight,
        bufs["conv_state"],
        step.conv_state_indices,
        step.gate_params,
        bufs["state"],
        *hists,
        step.state_indices,
        meta["ring_start"],
        meta["hist_len"],
        meta["valid_len"],
        step.seed,
        scale=SCALE,
        enable_pdl=True,
        out=out,
        fused=fused,
        **layout,
    )
    torch.cuda.synchronize()
    return out


CASES = [
    (8, 64, False),
    (8, 16, True),
    (8, 4, None),
    (8, 600, False),
    (4, 16, False),
    (4, 4, None),
    (4, 64, True),
    (1, 8, True),
    (2, 3, None),
    (5, 8, False),
    (7, 2, None),
]


# Default tier: the first case of each T and kernel path (B200 tables, banked) and each (wrap, sizes) pair once per
# path.
@pytest.mark.parametrize(
    "tokens,batch,fused,wrap,sizes",
    tier(
        [
            c + (w, z)
            for z in ("padded", "minimal")
            for w in (False, True)
            for c in CASES
        ],
        lambda c: (c[0], b200_fused(*c[:2], 80, c[2])),
        lambda c: (c[3:], b200_fused(*c[:2], 80, c[2])),
    ),
)
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_banked_matches_canonical(tokens, batch, fused, wrap, sizes, state_dtype):
    """sizes "padded": canonical R 24 / banked 2 x 16; "minimal": canonical R = 8 + 2T (ring_start < lcm(R, R_c)),
    banked 2 x (8 + T). float8_e4m3fn: checkpoint codes and scales, and the U-ring scales as a history buffer."""
    fp8 = state_dtype == FP8
    names = FP8_HIST_NAMES if fp8 else HIST_NAMES
    ring = R if sizes == "padded" else gdp_kernels.hist_slots(tokens, "canonical")
    rb = (
        RB if sizes == "padded" else 2 * gdp_kernels.hist_slots(tokens, "banked")
    )  # 2 S slots
    rows = gdp_kernels.conv_state_rows(tokens)
    modulus = gdp_kernels.ring_start_modulus(ring, rows, "canonical")
    step = make_step(
        tokens,
        batch,
        seed=tokens * 1000 + batch,
        ring=ring,
        conv_rows=rows,
        ring_start_max=modulus,
    )
    g = torch.Generator().manual_seed(batch)
    if wrap:  # canonical histories and windows that wrap around the history buffer
        step.ring_start.copy_(
            torch.tensor(
                [
                    max(0, ring - int(p) - 2) + r % 3 + ring * (r % (modulus // ring))
                    for r, p in enumerate(step.hist_len.tolist())
                ],
                dtype=torch.int32,
            )
        )
        step = make_step(
            tokens,
            batch,
            seed=tokens * 1000 + batch,
            ring_start=step.ring_start.tolist(),
            ring=ring,
            conv_rows=rows,
        )
    bank = torch.randint(0, 2, (batch,), generator=g, dtype=torch.int32).cuda()
    meta = dict(
        ring_start=step.ring_start.clone(),
        hist_len=step.hist_len.clone(),
        valid_len=step.valid_len.clone(),
    )
    banked_meta = dict(
        meta, ring_start=meta["ring_start"] % rows
    )  # banked: ring_start wraps at R_c
    canon = state_bufs(step, state_dtype)
    canon.pop("k_scale", None)  # the K ring's implied scales: no op argument
    banked = {n: t.clone() for n, t in canon.items() if n not in names}
    banked.update(to_banked(step, bank, rb, src=canon, names=names))
    # The canonical run takes the banked dispatch's path (the layouts' T8 large-batch rows differ).
    canon_fused = (
        gdp_kernels.dispatch.select_kernels(
            tokens, batch, step.heads, step.x.device, fp8=fp8
        ).fused
        if fused is None
        else fused
    )
    for it in range(3):
        if it:
            nxt = make_step(tokens, batch, seed=tokens * 1000 + batch + 7 * it)
            step.x, step.ab, step.seed = nxt.x, nxt.ab, nxt.seed
        before = {n: banked[n].clone() for n in names}
        out_c = _run(step, canon, meta, canon_fused)
        out_b = _run(
            step, banked, banked_meta, fused, hist_layout="banked", hist_bank=bank
        )
        assert torch.equal(bits(out_c), bits(out_b)), "out"
        for n in (
            ("state", "state_scale", "conv_state") if fp8 else ("state", "conv_state")
        ):
            assert torch.equal(bits(canon[n]), bits(banked[n])), n
        written = {
            n: torch.zeros(banked[n].shape[:3], dtype=torch.bool, device="cuda")
            for n in names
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
                for n in names:
                    written[n][slot, :, bs] = True
                    assert torch.equal(
                        bits(canon[n][slot, :, cs]), bits(banked[n][slot, :, bs])
                    ), (n, r)
        for n in names:
            assert torch.equal(
                bits(banked[n][~written[n]]), bits(before[n][~written[n]])
            ), f"{n}: stray write"
        # the caller's update (accepted counts 1 <= c <= valid_len on active rows, 0 on padding rows), both layouts
        accepted = torch.tensor(
            [
                int(torch.randint(1, int(v) + 1, (1,), generator=g))
                if s >= 0 and v >= 1
                else 0
                for s, v in zip(
                    step.state_indices.tolist(),
                    meta["valid_len"].tolist(),
                    strict=False,
                )
            ],
            dtype=torch.int32,
            device="cuda",
        )
        flush = meta["hist_len"] >= 9
        meta["ring_start"] = torch.where(
            flush, (meta["ring_start"] + meta["hist_len"]) % modulus, meta["ring_start"]
        ).to(torch.int32)
        banked_meta["ring_start"] = torch.where(
            flush,
            (banked_meta["ring_start"] + meta["hist_len"]) % rows,
            banked_meta["ring_start"],
        ).to(torch.int32)
        bank = (bank ^ flush.to(torch.int32)).to(torch.int32)
        meta["hist_len"] = (torch.where(flush, 0, meta["hist_len"]) + accepted).to(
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
            banked, meta, bank, step.state_indices, names
        ).items():
            r = step.state_indices.tolist().index(slot)
            for n, e in zip(names, entries, strict=True):
                assert torch.equal(
                    bits(canon[n][slot, :, (int(meta["ring_start"][r]) + t) % ring]),
                    bits(e),
                ), (n, slot, t)


def test_banked_rank5_after_warm_call_raises():
    """Rank-5 [pool, H, 2 S, ...] histories with the banked layout have the shape and strides of a valid call's
    bank-merged view, so they would match its cached launcher: a warm call must raise like a cold one, with nothing
    written."""
    step = make_step(8, 4, seed=5)
    bank = torch.zeros(4, dtype=torch.int32, device="cuda")
    banked = to_banked(step, bank)
    meta = dict(
        ring_start=step.ring_start, hist_len=step.hist_len, valid_len=step.valid_len
    )
    bufs = dict(conv_state=step.conv_state.clone(), state=step.state.clone(), **banked)
    _run(
        step, dict(bufs), meta, None, hist_layout="banked", hist_bank=bank
    )  # warm: the route is cached
    before = {n: t.clone() for n, t in bufs.items()}
    with pytest.raises(ValueError, match=r"\[pool, H, 2, S, 3, 128\]"):
        _run(step, bufs, meta, None, hist_layout="banked", hist_bank=bank, banked=False)
    torch.cuda.synchronize()
    for n, t in bufs.items():
        assert torch.equal(bits(t), bits(before[n])), f"{n} written by a rejected call"


def test_banked_input_checks():
    step = make_step(8, 4, seed=3)
    bank = torch.zeros(4, dtype=torch.int32, device="cuda")
    banked = to_banked(step, bank)
    meta = dict(
        ring_start=step.ring_start, hist_len=step.hist_len, valid_len=step.valid_len
    )
    bufs = dict(conv_state=step.conv_state.clone(), state=step.state.clone(), **banked)
    with pytest.raises(ValueError, match="hist_bank"):
        _run(step, bufs, meta, None, hist_layout="banked")
    with pytest.raises(
        ValueError, match=r"\[pool, H, 2, S, 3, 128\]"
    ):  # canonical-rank buffers, banked layout
        _run(
            step,
            dict(bufs, **{n: getattr(step, n) for n in HIST_NAMES}),
            meta,
            None,
            hist_layout="banked",
            hist_bank=bank,
            banked=False,
        )
    with pytest.raises(
        ValueError, match=r"\[pool, H, R, 3, 128\]"
    ):  # banked-rank buffers, canonical layout
        _run(step, bufs, meta, None, hist_layout="canonical", banked=True)
    with pytest.raises(ValueError, match="adjacent banks"):  # a bank dimension of 3
        three = {
            n: torch.cat([banked[n]] * 3, 2).unflatten(2, (3, 32))[:, :, :, :16]
            for n in HIST_NAMES
        }
        _run(
            step,
            dict(bufs, **three),
            meta,
            None,
            hist_layout="banked",
            hist_bank=bank,
            banked=False,
        )
    with pytest.raises(
        ValueError, match="adjacent banks"
    ):  # banks of 16 slots 24 slots apart
        gap = {
            n: torch.cat([banked[n]] * 3, 2)[:, :, :48].unflatten(2, (2, 24))[
                :, :, :, :16
            ]
            for n in HIST_NAMES
        }
        _run(
            step,
            dict(bufs, **gap),
            meta,
            None,
            hist_layout="banked",
            hist_bank=bank,
            banked=False,
        )
    with pytest.raises(ValueError, match="hist_slots"):  # banks of 15 < 8 + T at T8
        small = {n: banked[n][:, :, :30].contiguous() for n in HIST_NAMES}
        _run(
            step, dict(bufs, **small), meta, None, hist_layout="banked", hist_bank=bank
        )
    with pytest.raises(ValueError, match="hist_bank"):
        _run(
            step,
            dict(bufs, **{n: getattr(step, n).clone() for n in HIST_NAMES}),
            meta,
            None,
            hist_layout="canonical",
            hist_bank=bank,
        )
    with pytest.raises(
        ValueError, match="hist_bank"
    ):  # the default layout (banked) needs hist_bank
        gdp_kernels.gdp_conv_replay(
            step.x,
            step.ab,
            step.conv_weight,
            bufs["conv_state"],
            step.conv_state_indices,
            step.gate_params,
            bufs["state"],
            *(bank_hist(bufs[n]) for n in HIST_NAMES),
            step.state_indices,
            meta["ring_start"],
            meta["hist_len"],
            meta["valid_len"],
            step.seed,
            scale=SCALE,
        )
    with pytest.raises(ValueError, match="hist_layout"):
        _run(step, bufs, meta, None, hist_layout="banked16", hist_bank=bank)


@pytest.mark.parametrize("fused", [True, False])
def test_two_layouts_one_process(fused):
    """Two sets of history buffers, one per layout, in one process: calls alternate canonical -> banked -> canonical ->
    banked on the same pools of each set (the second call of each layout takes its cached launcher) and every call
    matches the other layout's bytes (out, checkpoint, conv state)."""
    step = make_step(8, 4, seed=5)
    bank = torch.zeros(4, dtype=torch.int32, device="cuda")
    meta = dict(
        ring_start=step.ring_start, hist_len=step.hist_len, valid_len=step.valid_len
    )
    rows = step.conv_state.shape[1]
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
    for it in range(2):
        if it:  # fresh in_proj rows; the same trackers (no commit: the history is read, not advanced)
            nxt = make_step(8, 4, seed=6)
            step.x, step.ab, step.seed = nxt.x, nxt.ab, nxt.seed
        out_c = _run(step, canon, meta, fused)
        out_b = _run(
            step,
            banked,
            dict(meta, ring_start=meta["ring_start"] % rows),
            fused,
            hist_layout="banked",
            hist_bank=bank,
        )
        assert torch.equal(bits(out_c), bits(out_b)), ("out", it)
        assert torch.equal(bits(canon["state"]), bits(banked["state"])), (
            "checkpoint",
            it,
        )
        assert torch.equal(bits(canon["conv_state"]), bits(banked["conv_state"])), (
            "conv state",
            it,
        )


@pytest.mark.parametrize(
    "ring,rb,rows,fused",
    [(24, 32, 12, None), (24, 32, 10, False), (24, 32, 10, True), (24, 32, 11, False)],
)
def test_tokens_switch_same_hist(ring, rb, rows, fused):
    """History buffers sized for T8 (canonical R 24, banked banks of 16, R_c 10..12: the maxima) run T8 -> T4 -> T1 -> T6 ->
    T2 -> T7 -> T3 -> T8 steps on the same allocations, both layouts. Every step is bit-identical between them (out,
    checkpoint, conv state, appended K / U / g) and the decoded histories agree after every caller update; the
    ring_start values wrap at lcm(R, R_c) (canonical) / R_c (banked), which do not depend on T."""
    batch = 8
    modulus = gdp_kernels.ring_start_modulus(ring, rows, "canonical")
    first = make_step(
        8, batch, seed=ring + rb, ring=ring, conv_rows=rows, ring_start_max=modulus
    )
    g = torch.Generator().manual_seed(rb)
    bank = torch.randint(0, 2, (batch,), generator=g, dtype=torch.int32).cuda()
    meta = dict(ring_start=first.ring_start.clone(), hist_len=first.hist_len.clone())
    banked_ring_start = meta["ring_start"] % rows
    canon = dict(
        conv_state=first.conv_state.clone(),
        state=first.state.clone(),
        **{n: getattr(first, n).clone() for n in HIST_NAMES},
    )
    banked = dict(
        conv_state=first.conv_state.clone(),
        state=first.state.clone(),
        **to_banked(first, bank, rb),
    )
    for i, tokens in enumerate((8, 4, 1, 6, 2, 7, 3, 8)):
        step = make_step(
            tokens,
            batch,
            seed=ring + rb + 10 * i,
            ring=ring,
            conv_rows=rows,
            state_indices=first.state_indices.cpu(),
            ring_start=meta["ring_start"].cpu(),
            hist_len=meta["hist_len"].cpu(),
        )
        step.conv_state_indices = first.conv_state_indices
        canon_fused = (
            gdp_kernels.dispatch.select_kernels(
                tokens, batch, step.heads, step.x.device
            ).fused
            if fused is None
            else fused
        )
        m = dict(meta, valid_len=step.valid_len)
        before = {n: banked[n].clone() for n in HIST_NAMES}
        out_c = _run(step, canon, m, canon_fused)
        out_b = _run(
            step,
            banked,
            dict(m, ring_start=banked_ring_start),
            fused,
            hist_layout="banked",
            hist_bank=bank,
        )
        assert torch.equal(bits(out_c), bits(out_b)), ("out", tokens)
        assert torch.equal(bits(canon["state"]), bits(banked["state"])), (
            "checkpoint",
            tokens,
        )
        assert torch.equal(bits(canon["conv_state"]), bits(banked["conv_state"])), (
            "conv state",
            tokens,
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
                int(step.valid_len[r]),
                int(bank[r]),
                ring=ring,
                rb=rb,
            ):
                for n in HIST_NAMES:
                    written[n][slot, :, bs] = True
                    assert torch.equal(
                        bits(canon[n][slot, :, cs]), bits(banked[n][slot, :, bs])
                    ), (n, r, tokens)
        for n in HIST_NAMES:
            assert torch.equal(
                bits(banked[n][~written[n]]), bits(before[n][~written[n]])
            ), f"{n}: stray write"
        # accepted counts 1 <= c <= valid_len on active rows, 0 on padding rows
        accepted = torch.tensor(
            [
                int(torch.randint(1, int(v) + 1, (1,), generator=g))
                if s >= 0 and v >= 1
                else 0
                for s, v in zip(
                    step.state_indices.tolist(), step.valid_len.tolist(), strict=False
                )
            ],
            dtype=torch.int32,
            device="cuda",
        )
        flush = meta["hist_len"] >= 9
        meta["ring_start"] = torch.where(
            flush, (meta["ring_start"] + meta["hist_len"]) % modulus, meta["ring_start"]
        ).to(torch.int32)
        banked_ring_start = torch.where(
            flush, (banked_ring_start + meta["hist_len"]) % rows, banked_ring_start
        ).to(torch.int32)
        bank = (bank ^ flush.to(torch.int32)).to(torch.int32)
        meta["hist_len"] = (torch.where(flush, 0, meta["hist_len"]) + accepted).to(
            torch.int32
        )
        for (slot, t), entries in decode_banked(
            banked, meta, bank, step.state_indices
        ).items():
            r = step.state_indices.tolist().index(slot)
            for n, e in zip(HIST_NAMES, entries, strict=True):
                assert torch.equal(
                    bits(canon[n][slot, :, (int(meta["ring_start"][r]) + t) % ring]),
                    bits(e),
                ), (n, slot, t)


# (T, fused) per step: the fused kernel and the separate pair alternate while T changes (None: the dispatch's choice)
ALTERNATION = [
    (8, True),
    (4, False),
    (1, True),
    (6, False),
    (2, True),
    (7, False),
    (3, True),
    (8, False),
    (5, None),
    (8, True),
    (4, True),
    (1, False),
]


@pytest.mark.parametrize("batch,heads", [(16, 40), (6, 80)])
def test_fused_separate_alternation_mixed_tokens(batch, heads):
    """One pool, conv-state ring and K / U / g history buffers (sized for T8) across steps that alternate the fused
    kernel and the separate pair AND change T (ALTERNATION), on both layouts, with padding rows, short drafts and the
    caller's update between steps. The canonical chain matches the FP64 reference at every step (each path continues the
    other's history buffers, conv state and checkpoint at another T); the banked chain is bit-identical to it (out,
    checkpoint, conv state, appended K / U / g, no stray history writes, decoded histories)."""
    from reference import commit
    from test_gdp_conv_replay import compare, reference

    rows = 12
    modulus = gdp_kernels.ring_start_modulus(R, rows, "canonical")
    first = make_step(
        8,
        batch,
        heads,
        seed=4100 + batch,
        ring=R,
        conv_rows=rows,
        ring_start_max=modulus,
    )
    g = torch.Generator().manual_seed(4100 + batch)
    bank = torch.randint(0, 2, (batch,), generator=g, dtype=torch.int32).cuda()
    meta = dict(ring_start=first.ring_start.clone(), hist_len=first.hist_len.clone())
    banked_ring_start = meta["ring_start"] % rows
    canon = dict(
        conv_state=first.conv_state.clone(),
        state=first.state.clone(),
        **{n: getattr(first, n).clone() for n in HIST_NAMES},
    )
    banked = dict(
        conv_state=first.conv_state.clone(),
        state=first.state.clone(),
        **to_banked(first, bank, RB),
    )
    ref_bufs = {n: t.cpu() for n, t in canon.items()}
    for i, (tokens, fused) in enumerate(ALTERNATION):
        step = make_step(
            tokens,
            batch,
            heads,
            seed=4200 + 10 * i + batch,
            ring=R,
            conv_rows=rows,
            state_indices=first.state_indices.cpu(),
            ring_start=meta["ring_start"].cpu(),
            hist_len=meta["hist_len"].cpu(),
        )
        step.conv_weight, step.gate_params = first.conv_weight, first.gate_params
        step.conv_state_indices = first.conv_state_indices
        if fused is None:  # the banked dispatch's path on both layouts
            fused = gdp_kernels.dispatch.select_kernels(
                tokens, batch, heads, step.x.device
            ).fused
        m = dict(meta, valid_len=step.valid_len)
        before_c = {n: t.cpu() for n, t in canon.items()}
        before_b = {n: banked[n].clone() for n in HIST_NAMES}
        out_c = _run(step, canon, m, fused)
        ref = reference(step, ref_bufs)
        compare(step, canon, out_c, ref, zero_rows=True, before=before_c)
        ref_bufs = {n: ref[n] for n in ref_bufs}
        out_b = _run(
            step,
            banked,
            dict(m, ring_start=banked_ring_start),
            fused,
            hist_layout="banked",
            hist_bank=bank,
        )
        assert torch.equal(bits(out_c), bits(out_b)), ("out", i, tokens, fused)
        assert torch.equal(bits(canon["state"]), bits(banked["state"])), (
            "checkpoint",
            i,
            tokens,
            fused,
        )
        assert torch.equal(bits(canon["conv_state"]), bits(banked["conv_state"])), (
            "conv state",
            i,
            tokens,
            fused,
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
                int(step.valid_len[r]),
                int(bank[r]),
                ring=R,
                rb=RB,
            ):
                for n in HIST_NAMES:
                    written[n][slot, :, bs] = True
                    assert torch.equal(
                        bits(canon[n][slot, :, cs]), bits(banked[n][slot, :, bs])
                    ), (n, r, i)
        for n in HIST_NAMES:
            assert torch.equal(
                bits(banked[n][~written[n]]), bits(before_b[n][~written[n]])
            ), f"{n}: stray write"
        # the caller's update: accepted counts 1..valid_len on active rows
        accepted = torch.randint(
            1, tokens + 1, (batch,), generator=g, dtype=torch.int32
        ).cuda()
        accepted = torch.minimum(accepted, step.valid_len.clamp(min=1))
        flush = (step.state_indices >= 0) & (meta["hist_len"] >= 9)
        banked_ring_start = torch.where(
            flush, (banked_ring_start + meta["hist_len"]) % rows, banked_ring_start
        ).to(torch.int32)
        bank = (bank ^ flush.to(torch.int32)).to(torch.int32)
        meta["ring_start"], meta["hist_len"] = commit(
            meta["ring_start"],
            meta["hist_len"],
            accepted,
            step.state_indices,
            ring=R,
            modulus=modulus,
        )
        for (slot, t), entries in decode_banked(
            banked, meta, bank, step.state_indices
        ).items():
            r = step.state_indices.tolist().index(slot)
            for n, e in zip(HIST_NAMES, entries, strict=True):
                assert torch.equal(
                    bits(canon[n][slot, :, (int(meta["ring_start"][r]) + t) % R]),
                    bits(e),
                ), (n, slot, t)


LATENCY_STACK_KNOBS = (
    "fused_next_item_tap_l2_prefetch",
    "fused_k_ring_store_after_inverse",
    "fused_v_conv_unmasked_store",
    "fused_u_pad_constant_copy",
    "fused_v_conv_32_lanes",
    "fused_conv_weight_lane_offset",
)


@pytest.mark.parametrize(
    "tokens,batch,full_bank",
    [(8, 12, False), (8, 12, True), (8, 4, True), (4, 12, False)],
)
def test_latency_stack_knobs_identical(tokens, batch, full_bank, monkeypatch):
    """The fused kernel with each knob of LATENCY_STACK_KNOBS on (one at a time and all together, the others off)
    writes the all-off build's bytes on banked history buffers: out, checkpoint, K / U / g history buffers, conv state.
    Each variant is the dispatched plan with those six knobs replaced (the kernel takes its knobs from the plan, and
    they are in its compile keys, so every variant is its own build); LAST_LAUNCH confirms the launched knob values.
    full_bank: P = 8 / 16 alternating (full banks), every 3rd draft short."""
    import dataclasses
    from flashinfer.gdp_conv_replay_kernels import fused as fmod
    from flashinfer.gdp_conv_replay_kernels import op as op_module

    extra = {}
    if full_bank:
        extra = dict(
            hist_len=[8 if i % 2 == 0 else 16 for i in range(batch)],
            valid_len=[
                tokens if i % 3 != 1 else 1 + i % (tokens - 1) for i in range(batch)
            ],
        )
    step = make_step(
        tokens, batch, seed=7100 + tokens + batch, hist_layout="banked", **extra
    )
    select = op_module.select_kernels
    runs = {}
    for name, on in (
        [("off", ())]
        + [(k, (k,)) for k in LATENCY_STACK_KNOBS]
        + [("all", LATENCY_STACK_KNOBS)]
    ):
        want = {k: k in on for k in LATENCY_STACK_KNOBS}

        def select_knobs(*args, _want=want, **kw):
            plan = select(*args, **kw)
            return dataclasses.replace(
                plan, knobs=tuple(sorted({**dict(plan.knobs), **_want}.items()))
            )

        monkeypatch.setattr(op_module, "select_kernels", select_knobs)
        bufs = step.mutable()
        out = torch.zeros(
            (batch, tokens, step.heads, 64), dtype=torch.bfloat16, device="cuda"
        )
        gdp_kernels.gdp_conv_replay(
            *step.args(bufs),
            scale=SCALE,
            enable_pdl=True,
            out=out,
            fused=True,
            **step.layout_kwargs(),
        )
        torch.cuda.synchronize()
        launched = fmod.LAST_LAUNCH["knobs"]
        assert {k: launched.get(k) for k in LATENCY_STACK_KNOBS} == want, (
            name,
            launched,
        )
        runs[name] = (out, bufs)
    ref_out, ref = runs.pop("off")
    for name, (out, bufs) in runs.items():
        assert torch.equal(bits(out), bits(ref_out)), f"{name}: out"
        for n in ref:
            assert torch.equal(bits(bufs[n]), bits(ref[n])), f"{name}: {n}"
