# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gdp_conv_replay_materialize (prefix caching) against the FP64 replay oracle (reference.reference_materialize):
the published state within the checkpoint-fold tolerances of the state dtype, bit for bit for m = 0, the conv window
copy and every byte the call must not write; T 1-8, both history layouts, three state dtypes, padding, in-place
publishes, op chains restarted from the published slot, the selection walks, graph replay and input checks."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fixtures import GPU, SCALE, bits, flat_hist, make_step, tier
from reference import reference_materialize, stochastic_round
from test_bf16_state import TOL16
from test_fp32_state import TOL32
from test_gdp_conv_replay import TOL

import flashinfer.gdp_conv_replay_kernels as gdp_kernels
from flashinfer.gdp_conv_replay_kernels import materialize as materialize_module

pytestmark = GPU

STATE_TOL = {
    torch.float16: TOL["state"],
    torch.bfloat16: TOL16["state"],
    torch.float32: TOL32["state"],
}
HIST_NAMES = ("k_hist", "u_hist", "g_hist")


def _second_layer(bufs, strided=True):
    """Another layer's tensors with the same history occupancy (NaN where layer 0 is NaN) and different values; strided:
    each pool is a view of a larger per-slot page (slot stride > block), as vLLM's mamba pages."""
    vals = dict(
        state=bufs["state"].double() * -0.5,
        k_hist=-bufs["k_hist"].double(),
        u_hist=bufs["u_hist"].double() * 0.7,
        g_hist=bufs["g_hist"].double() * 0.5,
        conv_state=bufs["conv_state"].double().flip(-1),
    )
    out = {}
    for name, v in vals.items():
        dtype = bufs[name].dtype
        if strided:
            block = v[0].numel()
            per16 = 16 // torch.tensor([], dtype=dtype).element_size()
            pad = (
                4 * per16 + (-block) % per16
            )  # slot stride: block + pad, a 16-B multiple
            page = torch.full(
                (v.shape[0], block + pad), 7.0, dtype=dtype, device=v.device
            )
            view = page[:, :block].view(v.shape)
            view.copy_(v.to(dtype))
            out[name] = view
        else:
            out[name] = v.to(dtype).contiguous()
    return out


def _snap(layers):
    return [{n: t.clone() for n, t in lay.items()} for lay in layers]


def _tables(layers):
    return gdp_kernels.gdp_conv_replay_materialize_tables(
        *(
            [lay[n] for lay in layers]
            for n in ("state", "k_hist", "u_hist", "g_hist", "conv_state")
        )
    )


def _call(
    layers,
    src,
    dst,
    ring_start,
    prefix,
    active,
    *,
    layout,
    bank,
    pad=-1,
    tables=None,
    **kw,
):
    """One call; round to nearest unless the test asks for stochastic rounding."""
    tables = tables or _tables(layers)
    lay0 = layers[0]
    kw.setdefault("stochastic_rounding", "none")
    gdp_kernels.gdp_conv_replay_materialize(
        *tables,
        src,
        dst,
        ring_start,
        prefix,
        active,
        kw.pop("num_active", None),
        num_heads=lay0["state"].shape[1],
        hist_slots=_hist_slots(lay0),
        conv_rows=lay0["conv_state"].shape[1],
        state_dtype=lay0["state"].dtype,
        hist_layout=layout,
        hist_bank=bank if layout == "banked" else None,
        null_block_id=pad,
        **kw,
    )


def _hist_slots(layer):
    """The materializer's hist_slots: R = k_hist.shape[2] canonical, S = k_hist.shape[3] (per bank) banked."""
    k = layer["k_hist"]
    return k.shape[3] if k.dim() == 6 else k.shape[2]


def max_prefix(layers, layout):
    """The longest prefix the call accepts (longer: skipped): min(16, R) canonical, min(16, S) banked."""
    return min(16, _hist_slots(layers[0]))


def check(
    layers,
    before,
    src,
    dst,
    ring_start,
    prefix,
    active,
    *,
    layout,
    bank,
    pad=-1,
    num_active=None,
):
    """Compare the call's effect with the oracle; returns the max relative state error. src / dst [L, B] (CPU).
    Selected rows: active's entries up to the first -1 (Mamba-2's walk), or with num_active its first num_active
    entries other than -1 (GDN's). Rows with a slot <= pad or a prefix outside [0, max_prefix] must write nothing."""
    torch.cuda.synchronize()
    selected = [int(r) for r in active.tolist()]
    if num_active is None:
        selected = selected[: selected.index(-1)] if -1 in selected else selected
    else:
        selected = [
            r for r in selected[: max(0, min(num_active, len(selected)))] if r >= 0
        ]
    worst = 0.0
    longest = max_prefix(layers, layout)
    for l, (lay, old) in enumerate(zip(layers, before, strict=False)):
        written = set()
        conv_written = set()
        for r in selected:
            s, d = int(src[l, r]), int(dst[l, r])
            if s <= pad or d <= pad or not 0 <= int(prefix[r]) <= longest:
                continue
            want, taps = reference_materialize(
                old["state"],
                old["k_hist"],
                old["u_hist"],
                old["g_hist"],
                s,
                int(ring_start[r]),
                int(prefix[r]),
                hist_layout=layout,
                bank=int(bank[r]) if bank is not None else 0,
                conv_state=old["conv_state"],
            )
            got = lay["state"][d].cpu()
            if int(prefix[r]) == 0:
                assert torch.equal(bits(got), bits(old["state"][s])), (
                    f"layer {l} request {r}: m = 0 must copy"
                )
            else:
                rounded = want.to(got.dtype).double()
                err = float((got.double() - rounded).abs().max() / rounded.abs().max())
                worst = max(worst, err)
                assert err <= STATE_TOL[got.dtype], (
                    f"layer {l} request {r} m {int(prefix[r])}: {err:.3g}"
                )
            written.add(d)
            assert torch.equal(bits(lay["conv_state"][d, :3]), bits(taps)), (
                f"layer {l} request {r}: conv window"
            )
            conv_written.add(d)
        keep = torch.ones(lay["state"].shape[0], dtype=torch.bool)
        keep[list(written)] = False
        assert torch.equal(bits(lay["state"])[keep], bits(old["state"])[keep]), (
            f"layer {l}: stray state write"
        )
        for n in HIST_NAMES:
            assert torch.equal(bits(lay[n]), bits(old[n])), f"layer {l}: {n} changed"
        cmask = torch.ones(lay["conv_state"].shape[:2], dtype=torch.bool)
        for d in conv_written:
            cmask[d, :3] = False
        assert torch.equal(
            bits(lay["conv_state"])[cmask], bits(old["conv_state"])[cmask]
        ), f"layer {l}: conv"
    return worst


def _active(rows, batch):
    a = torch.full((batch,), -1, dtype=torch.int32)
    a[: len(rows)] = torch.tensor(rows, dtype=torch.int32)
    return a.cuda()


def _setup(
    tokens, layout, heads, batch, seed, dtype=torch.float16, conv_rows=None, **meta
):
    """(step, bufs, ring, rows, modulus); ring is hist_slots (R canonical, S per bank banked)."""
    ring = gdp_kernels.hist_slots(tokens, layout)
    rows = conv_rows or gdp_kernels.conv_state_rows(tokens)
    modulus = gdp_kernels.ring_start_modulus(ring, rows, layout)
    pool = 2 * batch + 4
    step = make_step(
        tokens,
        batch,
        heads,
        seed=seed,
        ring=2 * ring if layout == "banked" else ring,
        conv_rows=rows,
        pool=pool,
        ring_start_max=modulus,
        hist_layout=layout,
        flush_share=0.5,
        **meta,
    )
    bufs = step.mutable()
    bufs["state"] = bufs["state"].to(dtype)
    bufs["conv_state"] = bufs["conv_state"][:pool].contiguous()
    return step, bufs, ring, rows, modulus


# (T, layout, H, state dtype): every T and both layouts at H16 and H6 (FP16), H5 and the other dtypes at T4 / T8.
UNIT = (
    [
        (t, lay, h, "float16")
        for t in range(1, 9)
        for lay in ("banked", "canonical")
        for h in (16, 6)
    ]
    + [(t, lay, 5, "float16") for t in (1, 8) for lay in ("banked", "canonical")]
    + [
        (t, lay, 16, d)
        for t in (4, 8)
        for lay in ("banked", "canonical")
        for d in ("bfloat16", "float32")
    ]
)


# Default tier: every T once, each layout at each head count once, each state dtype once per layout.
@pytest.mark.parametrize(
    "tokens,layout,heads,dtype",
    tier(UNIT, lambda c: c[0], lambda c: c[1:3], lambda c: c[1::2]),
)
def test_matches_oracle(tokens, layout, heads, dtype):
    dtype = getattr(torch, dtype)
    batch = 10
    step, bufs, ring, rows, modulus = _setup(
        tokens, layout, heads, batch, seed=500 * tokens + heads, dtype=dtype
    )
    layers = [bufs, _second_layer(bufs)]
    slots = step.state_indices.cpu()
    live = [r for r in range(batch) if int(slots[r]) >= 0]
    used = set(slots.tolist())
    free = [s for s in range(2 * batch + 4) if s not in used]
    hist = step.hist_len.cpu()
    g = torch.Generator().manual_seed(tokens)
    prefix = torch.tensor(
        [int(torch.randint(0, int(p) + 1, (1,), generator=g)) for p in hist],
        dtype=torch.int32,
    )
    prefix[live[0]] = 0  # empty prefix: exact copy
    prefix[live[1]] = hist[
        live[1]
    ]  # the whole history (full history buffer at P = 8 + T)
    prefix[live[2]] = hist[
        live[2]
    ]  # in-place publish (layer 1): the whole history only
    full = max(live[1:], key=lambda r: int(hist[r]))  # never live[0], which keeps m = 0
    prefix[full] = hist[full]
    src = slots.repeat(2, 1)
    dst = torch.tensor(free[:batch], dtype=torch.int32).repeat(2, 1)
    dst[1] = torch.tensor(
        free[batch : 2 * batch] if len(free) >= 2 * batch else free[:batch],
        dtype=torch.int32,
    )
    dst[1, live[2]] = src[1, live[2]]  # in-place publish (layer 1)
    dst[0, live[3]] = -1  # destination padding (layer 0 only)
    ring_start = step.ring_start.cpu()
    bank = step.hist_bank.cpu() if layout == "banked" else None
    sels = {
        "none": [],
        "one": [live[1]],
        "two": [full, live[0]],
        "all": list(range(batch))[::-1],
    }
    for name, rows_sel in sels.items():
        before = _snap(layers)
        active = _active(rows_sel, batch)
        _call(
            layers,
            src.cuda(),
            dst.cuda(),
            step.ring_start,
            prefix.cuda(),
            active,
            layout=layout,
            bank=step.hist_bank,
        )
        err = check(
            layers,
            before,
            src,
            dst,
            ring_start,
            prefix,
            active.cpu(),
            layout=layout,
            bank=bank,
        )
        print(
            f"T{tokens} {layout} H{heads} {dtype} {name}: max state error / max |ref| {err:.2e}"
        )
        # restore for the next selection (the in-place publish changed a source)
        for lay, old in zip(layers, before, strict=False):
            for n in lay:
                lay[n].copy_(old[n])


@pytest.mark.parametrize("layout", ["banked", "canonical"])
def test_grid_stride_and_pad_zero(layout):
    """All 64 requests of 2 layers on a 3-CTA grid (each CTA walks about 680 items) with null_block_id = 0 (vLLM's
    NULL_BLOCK_ID: padding rows carry slot 0, and a request whose slot or destination is 0 is skipped). One row carries
    a negative slot, -3: skipped by the package's <= rule (Mamba-2's == pad_slot_id would read it)."""
    batch = 64
    step, bufs, ring, rows, modulus = _setup(8, layout, 16, batch, seed=77)
    layers = [bufs, _second_layer(bufs, strided=False)]
    slots = step.state_indices.cpu().clamp(min=0)
    slots[1] = -3
    free = [s for s in range(1, 2 * batch + 4) if s not in set(slots.tolist())]
    dst = torch.tensor(free[:batch], dtype=torch.int32)
    dst[5] = 0
    src2, dst2 = slots.repeat(2, 1).contiguous(), dst.repeat(2, 1).contiguous()
    prefix = step.hist_len.cpu().clone()
    prefix[::3] = prefix[::3] // 2
    before = _snap(layers)
    active = _active(list(range(batch)), batch)
    _call(
        layers,
        src2.cuda(),
        dst2.cuda(),
        step.ring_start,
        prefix.cuda(),
        active,
        layout=layout,
        bank=step.hist_bank,
        pad=0,
        max_ctas=3,
    )
    check(
        layers,
        before,
        src2,
        dst2,
        step.ring_start.cpu(),
        prefix,
        active.cpu(),
        layout=layout,
        bank=step.hist_bank.cpu() if layout == "banked" else None,
        pad=0,
    )


def _run_op(step, bufs, meta, bank, layout, x=None):
    out = gdp_kernels.gdp_conv_replay(
        step.x if x is None else x[0],
        step.ab if x is None else x[1],
        step.conv_weight,
        bufs["conv_state"],
        meta["conv_lines"],
        step.gate_params,
        bufs["state"],
        bufs["k_hist"],
        bufs["u_hist"],
        bufs["g_hist"],
        meta["slots"],
        meta["ring_start"],
        meta["hist_len"],
        meta["valid_len"],
        step.seed,
        scale=SCALE,
        enable_pdl=True,
        hist_layout=layout,
        hist_bank=bank if layout == "banked" else None,
        stochastic_rounding="none",
    )
    torch.cuda.synchronize()
    return out


CHAIN = (
    [
        (t, lay, h, "float16")
        for t in (1, 2, 4, 8)
        for lay in ("banked", "canonical")
        for h in (16, 6)
    ]
    + [(t, "banked", 16, "float16") for t in (3, 5, 6, 7)]
    + [
        (4, "banked", 16, "bfloat16"),
        (8, "canonical", 6, "bfloat16"),
        (2, "banked", 16, "float32"),
        (8, "canonical", 16, "float32"),
    ]
)


def _check_out(out_a, out_b, rows, what):
    """out rows {request: (token slice of a, token slice of b)} within TOL["out"] of max |a|."""
    for r, (ta, tb) in rows.items():
        a, b = out_a[r, ta].double().cpu(), out_b[r, tb].double().cpu()
        err = float((a - b).abs().max() / a.abs().max())
        assert err <= TOL["out"], (
            f"{what}, request {r}: out differs by {err:.3g} of max |out|"
        )


@pytest.mark.parametrize("tokens,layout,heads,dtype", CHAIN)
def test_chain_boundaries_and_restart(tokens, layout, heads, dtype):
    """gdp_conv_replay steps with the caller's commit (flushes, bank flips, wrapping ring_start values); after each
    commit every live request publishes the state at a vLLM-style block boundary m in (hist_len - accepted, hist_len]
    (oracle on the op's own buffers). After the last step:
      - requests published at m = hist_len restart from their destination slot with zero trackers and run the next
        step on the same tokens: out must match the original requests' (the published conv window included);
      - the same publish in place (dst == src, then zero trackers on that slot) must give the same;
      - requests with accepted >= 2 publish at m = hist_len - accepted + j, 1 <= j < accepted, restart from it and
        re-feed the last step's tokens j..accepted-1: out must match the last step's out of those tokens (an
        independent check of m < hist_len: no oracle, only the op)."""
    dtype = getattr(torch, dtype)
    batch, steps = 6, 4
    step, bufs, ring, rows, modulus = _setup(
        tokens, layout, heads, batch, seed=900 + 10 * tokens + heads, dtype=dtype
    )
    slots = step.state_indices.clone()
    meta = dict(
        slots=slots,
        conv_lines=slots.clamp(min=0).to(torch.int32),
        ring_start=step.ring_start.clone(),
        hist_len=step.hist_len.clone(),
        valid_len=step.valid_len.clone(),
    )
    bank = step.hist_bank.clone() if layout == "banked" else None
    live = [r for r in range(batch) if int(slots[r]) >= 0]
    free = torch.tensor(
        [s for s in range(2 * batch + 4) if s not in set(slots.tolist())][:batch],
        dtype=torch.int32,
    )
    g = torch.Generator().manual_seed(tokens * 31 + heads)
    flushes = 0
    zero = torch.zeros(batch, dtype=torch.int32, device="cuda")
    for it in range(steps):
        if it:
            nxt = make_step(tokens, batch, heads, seed=4000 + 7 * it + tokens)
            step.x, step.ab, step.seed = nxt.x, nxt.ab, nxt.seed
        last_x, last_ab = step.x, step.ab
        last_out = _run_op(step, bufs, meta, bank, layout).clone()
        accepted = torch.tensor(
            [
                int(torch.randint(1, int(v) + 1, (1,), generator=g))
                for v in meta["valid_len"]
            ],
            dtype=torch.int32,
            device="cuda",
        )
        flush = (meta["hist_len"] >= 9) & (slots >= 0)
        flushes += int(flush.sum())
        meta["ring_start"] = torch.where(
            flush, (meta["ring_start"] + meta["hist_len"]) % modulus, meta["ring_start"]
        ).to(torch.int32)
        if bank is not None:
            bank = (bank ^ flush.to(torch.int32)).to(torch.int32)
        meta["hist_len"] = (torch.where(flush, 0, meta["hist_len"]) + accepted).to(
            torch.int32
        )
        last = it == steps - 1
        hist = meta["hist_len"].cpu()
        acc = accepted.cpu()
        prefix = torch.tensor(
            [
                int(h)
                if last
                else int(torch.randint(int(h - c) + 1, int(h) + 1, (1,), generator=g))
                for h, c in zip(hist, acc, strict=False)
            ],
            dtype=torch.int32,
        )
        before = _snap([bufs])
        active = _active(live, batch)
        src, dst = slots.cpu().view(1, -1), free.view(1, -1)
        _call(
            [bufs],
            src.cuda(),
            dst.cuda(),
            meta["ring_start"],
            prefix.cuda(),
            active,
            layout=layout,
            bank=bank,
        )
        check(
            [bufs],
            before,
            src,
            dst,
            meta["ring_start"].cpu(),
            prefix,
            active.cpu(),
            layout=layout,
            bank=bank.cpu() if bank is not None else None,
        )
        if not last:
            meta["valid_len"] = torch.randint(
                1, tokens + 1, (batch,), generator=g, dtype=torch.int32
            ).cuda()
    assert flushes > 0, "the chain should flush at least once"

    # (a) m < hist_len: publish at hist_len - accepted + j into a clone, restart there with the last step's tokens
    # j..accepted-1 (rows of a fresh in_proj buffer), compare with the last step's out of those tokens
    refeed = {n: t.clone() for n, t in bufs.items()}
    cut = {
        r: int(torch.randint(1, int(acc[r]), (1,), generator=g))
        for r in live
        if int(acc[r]) >= 2
    }
    if cut:
        prefix = torch.tensor(
            [
                int(hist[r]) - int(acc[r]) + cut[r] if r in cut else 0
                for r in range(batch)
            ],
            dtype=torch.int32,
        )
        _call(
            [refeed],
            slots.view(1, -1),
            free.view(1, -1).cuda(),
            meta["ring_start"],
            prefix.cuda(),
            _active(list(cut), batch),
            layout=layout,
            bank=bank,
        )
        pitch, h = last_x.stride(0), heads
        proj = torch.zeros((batch * tokens, pitch), dtype=torch.bfloat16, device="cuda")
        x2, ab2 = proj[:, 64 * h : 768 * h], proj[:, 768 * h : 772 * h]
        valid = torch.ones(batch, dtype=torch.int32)
        for r, j in cut.items():
            n = int(acc[r]) - j
            x2[r * tokens : r * tokens + n] = last_x[
                r * tokens + j : r * tokens + j + n
            ]
            ab2[r * tokens : r * tokens + n] = last_ab[
                r * tokens + j : r * tokens + j + n
            ]
            valid[r] = n
        restart_slots = torch.tensor(
            [int(free[r]) if r in cut else -1 for r in range(batch)],
            dtype=torch.int32,
            device="cuda",
        )
        restart = dict(
            slots=restart_slots,
            conv_lines=restart_slots.clamp(min=0),
            ring_start=zero.clone(),
            hist_len=zero.clone(),
            valid_len=valid.cuda(),
        )
        out_refeed = _run_op(step, refeed, restart, zero.clone(), layout, x=(x2, ab2))
        _check_out(
            last_out,
            out_refeed,
            {
                r: (slice(j, int(acc[r])), slice(0, int(acc[r]) - j))
                for r, j in cut.items()
            },
            "re-fed tokens after a publish at m < hist_len",
        )

    # (b) restart from the published destination (m = hist_len), and (c) the same publish in place, both with zero
    # trackers, against the originals on the same next tokens
    nxt = make_step(tokens, batch, heads, seed=4999 + tokens)
    step.x, step.ab, step.seed = nxt.x, nxt.ab, nxt.seed
    meta["valid_len"] = torch.randint(
        1, tokens + 1, (batch,), generator=g, dtype=torch.int32
    ).cuda()
    inplace = {n: t.clone() for n, t in bufs.items()}
    out_orig = _run_op(
        step, {n: t.clone() for n, t in bufs.items()}, meta, bank, layout
    )
    full = {r: (slice(0, int(meta["valid_len"][r])),) * 2 for r in live}
    restart = dict(
        slots=torch.where(slots >= 0, free.cuda(), slots).to(torch.int32),
        ring_start=zero.clone(),
        hist_len=zero.clone(),
        valid_len=meta["valid_len"],
    )
    restart["conv_lines"] = restart["slots"].clamp(min=0).to(torch.int32)
    _check_out(
        out_orig,
        _run_op(
            step, {n: t.clone() for n, t in bufs.items()}, restart, zero.clone(), layout
        ),
        full,
        "restart from the published slot",
    )
    _call(
        [inplace],
        slots.view(1, -1),
        slots.view(1, -1),
        meta["ring_start"],
        meta["hist_len"],
        _active(live, batch),
        layout=layout,
        bank=bank,
    )
    in_place = dict(restart, slots=slots, conv_lines=meta["conv_lines"])
    _check_out(
        out_orig,
        _run_op(step, inplace, in_place, zero.clone(), layout),
        full,
        "restart after an in-place publish",
    )


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize(
    "tokens,layout", [(1, "banked"), (4, "banked"), (4, "canonical"), (8, "canonical")]
)
def test_in_place_conv_residues(tokens, layout, empty):
    """In-place publishes (dst == src, m = hist_len) whose window rows (ring_start + m + i) mod R_c straddle rows 0..2:
    the residue (ring_start + m) mod R_c of each request is one of 1, 2, R_c - 2, R_c - 1 (a row read that another
    thread rewrites) or 0. empty: every hist_len (so m) is 0, the path without the MMA, whose barrier before the conv
    window stores is the only one. The published conv rows 0..2 must equal the window rows before the call, bit for bit,
    and the states the oracle (check)."""
    batch = 10
    rows = gdp_kernels.conv_state_rows(tokens)
    ring = gdp_kernels.hist_slots(tokens, layout)
    modulus = gdp_kernels.ring_start_modulus(ring, rows, layout)
    g = torch.Generator().manual_seed(tokens)
    hist = [
        0 if empty else int(torch.randint(0, 9 + tokens, (1,), generator=g))
        for _ in range(batch)
    ]
    residues = [1, 2, rows - 2, rows - 1, 0]
    ring_start = [
        ((residues[r % 5] - hist[r]) % rows + rows * (r % (modulus // rows))) % modulus
        for r in range(batch)
    ]
    step, bufs, *_ = _setup(
        tokens,
        layout,
        16,
        batch,
        seed=1234 + tokens,
        ring_start=ring_start,
        hist_len=hist,
        state_indices=list(range(batch)),
    )
    assert [(b + p) % rows for b, p in zip(ring_start, hist, strict=False)] == [
        residues[r % 5] for r in range(batch)
    ]
    slots = step.state_indices.cpu()
    before = _snap([bufs])
    prefix = step.hist_len.cpu()
    active = _active(list(range(batch)), batch)
    _call(
        [bufs],
        slots.view(1, -1).cuda(),
        slots.view(1, -1).cuda(),
        step.ring_start,
        prefix.cuda(),
        active,
        layout=layout,
        bank=step.hist_bank,
    )
    check(
        [bufs],
        before,
        slots.view(1, -1),
        slots.view(1, -1),
        step.ring_start.cpu(),
        prefix,
        active.cpu(),
        layout=layout,
        bank=step.hist_bank.cpu() if layout == "banked" else None,
    )


@pytest.mark.parametrize("per_sm", [2, 4])
@pytest.mark.parametrize("layout", ["banked", "canonical"])
def test_grid_more_than_sms(layout, per_sm):
    """max_ctas above the SM count: several CTAs per SM, each with its own TMEM allocation (co-resident; the build with
    the register bound for 4 CTAs per SM), every request of 2 layers published against the oracle (512 items at H16,
    B16, more than 2 per SM on a 148-SM part)."""
    batch = 16
    step, bufs, ring, rows, modulus = _setup(4, layout, 16, batch, seed=300 + per_sm)
    layers = [bufs, _second_layer(bufs)]
    slots = step.state_indices.cpu()
    free = [s for s in range(2 * batch + 4) if s not in set(slots.tolist())]
    src = slots.repeat(2, 1).contiguous()
    dst = torch.tensor(free[:batch], dtype=torch.int32).repeat(2, 1).contiguous()
    before = _snap(layers)
    active = _active(list(range(batch)), batch)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    _call(
        layers,
        src.cuda(),
        dst.cuda(),
        step.ring_start,
        step.hist_len,
        active,
        layout=layout,
        bank=step.hist_bank,
        max_ctas=per_sm * sms,
    )
    check(
        layers,
        before,
        src,
        dst,
        step.ring_start.cpu(),
        step.hist_len.cpu(),
        active.cpu(),
        layout=layout,
        bank=step.hist_bank.cpu() if layout == "banked" else None,
    )


def test_graph_replay():
    """One captured call serves changing selections, prefixes and destinations (device-side metadata only)."""
    batch = 8
    step, bufs, ring, rows, modulus = _setup(4, "banked", 16, batch, seed=31)
    slots = step.state_indices.cpu()
    live = [r for r in range(batch) if int(slots[r]) >= 0]
    free = [s for s in range(2 * batch + 4) if s not in set(slots.tolist())]
    src = slots.view(1, -1).cuda()
    dst = torch.tensor(free[:batch], dtype=torch.int32).view(1, -1).cuda()
    prefix = step.hist_len.clone()
    active = _active([], batch)
    tables = _tables([bufs])
    # warmup
    _call(
        [bufs],
        src,
        dst,
        step.ring_start,
        prefix,
        active,
        layout="banked",
        bank=step.hist_bank,
        tables=tables,
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call(
            [bufs],
            src,
            dst,
            step.ring_start,
            prefix,
            active,
            layout="banked",
            bank=step.hist_bank,
            tables=tables,
        )
    for sel, shift in (([], 0), ([live[0]], 0), (live, 1), (live[::-1][:2], 2)):
        before = _snap([bufs])
        active.copy_(_active(sel, batch))
        prefix.copy_((step.hist_len - shift).clamp(min=0))
        dst.copy_(
            torch.tensor(free[shift : shift + batch], dtype=torch.int32).view(1, -1)
        )
        graph.replay()
        check(
            [bufs],
            before,
            src.cpu(),
            dst.cpu(),
            step.ring_start.cpu(),
            prefix.cpu(),
            active.cpu(),
            layout="banked",
            bank=step.hist_bank.cpu(),
        )


def test_input_checks():
    step, bufs, ring, rows, modulus = _setup(8, "banked", 16, 4, seed=3)
    t = _tables([bufs])
    src = step.state_indices.view(1, -1)
    dst = src.clone()
    active = _active([0], 4)
    kw = dict(
        num_heads=16,
        hist_slots=ring,
        conv_rows=rows,
        hist_layout="banked",
        hist_bank=step.hist_bank,
    )
    call = gdp_kernels.gdp_conv_replay_materialize
    with pytest.raises(ValueError, match="hist_bank"):
        call(
            *t,
            src,
            dst,
            step.ring_start,
            step.hist_len,
            active,
            **dict(kw, hist_bank=None),
        )
    with pytest.raises(ValueError, match="hist_bank"):
        call(
            *t,
            src,
            dst,
            step.ring_start,
            step.hist_len,
            active,
            **dict(kw, hist_layout="canonical"),
        )
    with pytest.raises(ValueError, match="active_request_indices"):
        call(*t, src, dst, step.ring_start, step.hist_len, active[:3], **kw)
    with pytest.raises(ValueError, match="src_slots"):
        call(*t, src.repeat(2, 1), dst, step.ring_start, step.hist_len, active, **kw)
    with pytest.raises(
        ValueError, match="tables"
    ):  # the conv window tables are required
        call(*t[:8], None, None, src, dst, step.ring_start, step.hist_len, active, **kw)
    with pytest.raises(ValueError, match="tables"):
        call(
            *t[:2],
            t[2][:0],
            *t[3:],
            src,
            dst,
            step.ring_start,
            step.hist_len,
            active,
            **kw,
        )
    with pytest.raises(ValueError, match="null_block_id"):
        call(
            *t,
            src,
            dst,
            step.ring_start,
            step.hist_len,
            active,
            **dict(kw, null_block_id=-2),
        )
    with pytest.raises(
        ValueError, match="needs rand_seed"
    ):  # "shared_value" needs a rand_seed
        call(
            *t,
            src,
            dst,
            step.ring_start,
            step.hist_len,
            active,
            **dict(kw, stochastic_rounding="shared_value"),
        )
    with pytest.raises(ValueError, match="rand_seed must be"):
        call(
            *t,
            src,
            dst,
            step.ring_start,
            step.hist_len,
            active,
            **dict(kw, rand_seed=step.seed.int()),
        )
    with pytest.raises(ValueError, match="num_active"):
        call(
            *t,
            src,
            dst,
            step.ring_start,
            step.hist_len,
            active,
            torch.zeros(2, dtype=torch.int32, device="cuda"),
            **dict(kw, stochastic_rounding="none"),
        )
    with pytest.raises(ValueError, match="ring_start must be"):
        call(*t, src, dst, step.ring_start.tolist(), step.hist_len, active, **kw)
    with pytest.raises(ValueError, match="2\\^31"):  # L * H * B: the int32 work counter
        call(
            *t,
            src,
            dst,
            step.ring_start,
            step.hist_len,
            active,
            **dict(kw, num_heads=1 << 29),
        )
    # the maxima (gdp_conv_replay's): banked S 16, canonical R 24, R_c 12 (the T8 sizes)
    for over in (
        dict(hist_slots=17),
        dict(hist_slots=25, hist_layout="canonical", hist_bank=None),
        dict(conv_rows=13),
    ):
        with pytest.raises(ValueError, match="maximum"):
            call(
                *t, src, dst, step.ring_start, step.hist_len, active, **dict(kw, **over)
            )
    # an FP32 state is never rounded: no rand_seed needed there, even with "shared_value"; round to nearest (the
    # default without rand_seed, or "none") needs none either
    wide = dict(bufs, state=bufs["state"].float())
    call(
        *_tables([wide]),
        src,
        dst,
        step.ring_start,
        step.hist_len,
        _active([], 4),
        **dict(kw, state_dtype=torch.float32, stochastic_rounding="shared_value"),
    )
    call(*t, src, dst, step.ring_start, step.hist_len, _active([], 4), **kw)
    call(
        *t,
        src,
        dst,
        step.ring_start,
        step.hist_len,
        _active([], 4),
        **dict(kw, stochastic_rounding="none"),
    )
    with pytest.raises(ValueError, match="k_hist"):
        gdp_kernels.gdp_conv_replay_materialize_tables(
            [bufs["state"]],
            [bufs["k_hist"].float()],
            [bufs["u_hist"]],
            [bufs["g_hist"]],
            [bufs["conv_state"]],
        )
    big = {
        n: torch.zeros(
            bufs[n].shape[:3] + (17,) + bufs[n].shape[4:],
            dtype=bufs[n].dtype,
            device="cuda",
        )
        for n in HIST_NAMES
    }  # S 17 > 16
    with pytest.raises(ValueError, match="S <= 16"):
        gdp_kernels.gdp_conv_replay_materialize_tables(
            [bufs["state"]],
            [big["k_hist"]],
            [big["u_hist"]],
            [big["g_hist"]],
            [bufs["conv_state"]],
        )
    conv13 = torch.zeros(
        bufs["conv_state"].shape[0],
        13,
        bufs["conv_state"].shape[2],
        dtype=torch.bfloat16,
        device="cuda",
    )  # R_c 13 > 12
    with pytest.raises(ValueError, match="R_c <= 12"):
        gdp_kernels.gdp_conv_replay_materialize_tables(
            [bufs["state"]],
            [bufs["k_hist"]],
            [bufs["u_hist"]],
            [bufs["g_hist"]],
            [conv13],
        )
    with pytest.raises(ValueError, match="adjacent banks"):  # banks 24 slots apart
        gap = {
            n: torch.cat([bufs[n]] * 2, 2)
            .flatten(2, 3)[:, :, :48]
            .unflatten(2, (2, 24))[:, :, :, :16]
            for n in HIST_NAMES
        }
        gdp_kernels.gdp_conv_replay_materialize_tables(
            [bufs["state"]],
            [gap["k_hist"]],
            [gap["u_hist"]],
            [gap["g_hist"]],
            [bufs["conv_state"]],
        )
    with pytest.raises(
        ValueError, match="adjacent banks"
    ):  # a canonical layer among banked ones
        gdp_kernels.gdp_conv_replay_materialize_tables(
            [bufs["state"]] * 2,
            [bufs["k_hist"]] * 2,
            [bufs["u_hist"], bufs["u_hist"].flatten(2, 3)],
            [bufs["g_hist"]] * 2,
            [bufs["conv_state"]] * 2,
        )
    with pytest.raises(ValueError, match="one tensor per layer"):
        gdp_kernels.gdp_conv_replay_materialize_tables(
            [bufs["state"]] * 2,
            [bufs["k_hist"]],
            [bufs["u_hist"]],
            [bufs["g_hist"]],
            [bufs["conv_state"]],
        )


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("layout", ["banked", "canonical"])
def test_stochastic_rounding_bits(dtype, layout):
    """stochastic_rounding="shared_value" with a rand_seed (gdp_conv_replay's checkpoint-fold rounding):
    the published FP16 / BF16 state equals, bit for bit, cvt.rs of the unrounded fold with the seed's low 32 bits as
    every pair's rbits (even key rbits[15:0], odd key [31:16]; FP16 their 13-bit fields), as test_bf16_state checks the
    decode flush. The unrounded fold is the same call on an FP32 copy of the checkpoint (an FP32 state is never
    rounded; compiled with the 16-bit states' single FP16 A operand, fold_split off, so the arithmetic before the final
    rounding is the same); stochastic_rounding="none" must give its
    round-to-nearest bits. Two layers (one paged), three seeds (one negative, one past 2^32: only the low 32 bits
    count), every request (m = 0 copies are exact and not rounded). FP16: values whose result is FP16-subnormal are
    excluded from the exact check (cvt.rs rounds them with more dropped bits) and must be within one FP16 subnormal
    step. Each call also passes check() (the oracle gate, the m = 0 copy, the conv window copy, no stray write)."""
    dtype = getattr(torch, dtype)
    batch = 6
    step, bufs, ring, rows, modulus = _setup(4, layout, 16, batch, seed=88, dtype=dtype)
    layers = [bufs, _second_layer(bufs)]
    slots = step.state_indices.cpu()
    used = set(slots.tolist())
    free = [s for s in range(2 * batch + 4) if s not in used]
    src = slots.repeat(2, 1).contiguous()
    dst = torch.tensor(free[:batch], dtype=torch.int32).repeat(2, 1).contiguous()
    prefix = step.hist_len.clone()
    live = [r for r in range(batch) if int(slots[r]) >= 0]
    prefix[live[0]] = (
        0  # m = 0: an exact copy, never rounded, also with stochastic rounding
    )
    active = _active(list(range(batch)), batch)
    wide = [dict(lay, state=lay["state"].float()) for lay in layers]
    # the unrounded fold of the 16-bit path: an FP32-state call compiled with the single FP16 A operand (fold_split
    # off: the FP32 state's hi / lo split is not the 16-bit states' arithmetic), in a private compile cache, as
    # test_bf16_state's _fp32_fold(split=False) does for the decode flush
    saved = dict(materialize_module._COMPILED)
    materialize_module._COMPILED.clear()
    original = materialize_module.MaterializeKernel.fold_split
    materialize_module.MaterializeKernel.fold_split = property(lambda self: False)
    try:
        _call(
            wide,
            src.cuda(),
            dst.cuda(),
            step.ring_start,
            prefix,
            active,
            layout=layout,
            bank=step.hist_bank,
        )
        torch.cuda.synchronize()
    finally:
        materialize_module.MaterializeKernel.fold_split = original
        materialize_module._COMPILED.clear()
        materialize_module._COMPILED.update(saved)
    for sr, seed in (
        (False, 0),
        (True, 123456789),
        (True, -5),
        (True, (7 << 32) + 0x1234ABCD),
    ):
        for lay in layers:
            lay["state"][dst[0].long()] = 0
        before = _snap(layers)
        _call(
            layers,
            src.cuda(),
            dst.cuda(),
            step.ring_start,
            prefix,
            active,
            layout=layout,
            bank=step.hist_bank,
            stochastic_rounding="shared_value" if sr else "none",
            rand_seed=torch.tensor([seed], dtype=torch.int64, device="cuda"),
        )
        # the oracle gate, m = 0 exact, the conv window copy and no stray write, as in every other test
        check(
            layers,
            before,
            src,
            dst,
            step.ring_start.cpu(),
            prefix.cpu(),
            active.cpu(),
            layout=layout,
            bank=step.hist_bank.cpu() if layout == "banked" else None,
        )
        rbits = torch.full((64, 64), seed & 0xFFFFFFFF, dtype=torch.int64)
        for l, (lay, ref) in enumerate(zip(layers, wide, strict=False)):
            for r in range(batch):
                s, d = int(src[l, r]), int(dst[l, r])
                if s < 0 or int(prefix[r]) == 0:
                    continue
                for h in range(step.heads):
                    v32 = ref["state"][d, h].cpu()
                    got = bits(lay["state"][d, h])
                    if not sr:
                        assert torch.equal(got, bits(v32.to(dtype))), (
                            l,
                            r,
                            h,
                            "round to nearest",
                        )
                        continue
                    want, normal = stochastic_round(v32, rbits, dtype)
                    assert torch.equal(got[normal], want[normal]), (
                        l,
                        r,
                        h,
                        seed,
                        int((got != want).sum()),
                    )
                    if not bool(normal.all()):
                        sub = lay["state"][d, h].cpu().float()[~normal] - v32[~normal]
                        assert float(sub.abs().max()) <= 2.0**-24, (
                            l,
                            r,
                            h,
                            "subnormal",
                        )


@pytest.mark.parametrize("layout", ["banked", "canonical"])
def test_out_of_range_prefix_skipped(layout):
    """A prefix outside [0, min(16, history span)] skips the row (nothing written; Mamba-2's count > max_window, GDN's
    count > 16), as do the padding rows; the other rows of the same call publish normally. T1 history buffers (canonical
    R 10, banked S 9: span < 16) and T8 (span 16)."""
    for tokens in (1, 8):
        batch = 8
        step, bufs, ring, rows, modulus = _setup(
            tokens, layout, 6, batch, seed=60 + tokens
        )
        slots = step.state_indices.cpu()
        free = [s for s in range(2 * batch + 4) if s not in set(slots.tolist())]
        src, dst = (
            slots.view(1, -1),
            torch.tensor(free[:batch], dtype=torch.int32).view(1, -1),
        )
        longest = max_prefix([bufs], layout)
        prefix = step.hist_len.cpu().clone()
        bad = [longest + 1, -1, 17, 1 << 20]
        live = [r for r in range(batch) if int(slots[r]) >= 0]
        for r, m in zip(live, bad, strict=False):
            prefix[r] = m
        before = _snap([bufs])
        active = _active(list(range(batch)), batch)
        _call(
            [bufs],
            src.cuda(),
            dst.cuda(),
            step.ring_start,
            prefix.cuda(),
            active,
            layout=layout,
            bank=step.hist_bank,
        )
        check(
            [bufs],
            before,
            src,
            dst,
            step.ring_start.cpu(),
            prefix,
            active.cpu(),
            layout=layout,
            bank=step.hist_bank.cpu() if layout == "banked" else None,
        )
        for r in live[: len(bad)]:
            assert torch.equal(
                bits(bufs["state"][int(dst[0, r])]),
                bits(before[0]["state"][int(dst[0, r])]),
            ), r


def test_walk_mamba2_and_gdn():
    """GDN's walk (num_active given): the first num_active entries of active_request_indices are walked and -1 entries
    among them are skipped, so a list with a hole publishes every live entry; num_active larger than B is clamped, 0
    publishes nothing, a negative one too. Mamba-2's walk (no num_active) on its contract's list (selected ids, then a
    full -1 suffix) publishes exactly the selected prefix. (A live entry after a -1 without num_active breaks Mamba-2's
    contract: a CTA whose first unit lies past the -1 never reads it, in Mamba-2's kernel as in this one.)"""
    batch = 8
    step, bufs, ring, rows, modulus = _setup(4, "banked", 6, batch, seed=71)
    slots = step.state_indices.cpu()
    live = [r for r in range(batch) if int(slots[r]) >= 0]
    free = [s for s in range(2 * batch + 4) if s not in set(slots.tolist())]
    src, dst = (
        slots.view(1, -1),
        torch.tensor(free[:batch], dtype=torch.int32).view(1, -1),
    )
    holed = torch.tensor(
        [live[0], -1, live[1], live[2]] + [-1] * (batch - 4), dtype=torch.int32
    )
    prefix_only = torch.tensor(
        [live[3], live[0]] + [-1] * (batch - 2), dtype=torch.int32
    )
    for active, num_active in (
        (holed, 4),
        (holed, 100),
        (holed, 0),
        (holed, -1),
        (prefix_only, None),
    ):
        before = _snap([bufs])
        kw = (
            {}
            if num_active is None
            else dict(
                num_active=torch.tensor([num_active], dtype=torch.int32, device="cuda")
            )
        )
        _call(
            [bufs],
            src.cuda(),
            dst.cuda(),
            step.ring_start,
            step.hist_len,
            active.cuda(),
            layout="banked",
            bank=step.hist_bank,
            **kw,
        )
        check(
            [bufs],
            before,
            src,
            dst,
            step.ring_start.cpu(),
            step.hist_len.cpu(),
            active,
            layout="banked",
            bank=step.hist_bank.cpu(),
            num_active=None if num_active is None else min(num_active, batch),
        )
        for lay, old in zip([bufs], before, strict=False):
            for n in lay:
                lay[n].copy_(old[n])


# ---- float8_e4m3fn state: E4M3 codes + per-dv-row scales in, E4M3 codes + scales out, judged by the FP8 standard
# (fp8_reference/standard.py: the flush's checkpoint gates, the fold bound of the two-rounding D) against
# the FP64 replay of the decoded source (checkpoint, K on the fixed grid 1/448, U with u_scale, FP32 g).
FP8 = torch.float8_e4m3fn
FP8_NAMES = (
    "state",
    "state_scale",
    "k_hist",
    "u_hist",
    "u_scale",
    "g_hist",
    "conv_state",
)
# state flavours (rounding x fp8_scale_fit), as test_fp8's: the default tier runs the op's default "sr-lsq"
FP8_FLAVOURS = ("sr-lsq", "rn-lsq", "sr-norm", "rn-norm")


def _setup8(tokens, layout, heads, batch, seed, **meta):
    """_setup with fixtures.fp8_bufs: E4M3 checkpoint codes + row scales, K codes on the fixed grid, U codes + u_scale
    (banked: [pool, H, 2, S, 3])."""
    from fixtures import fp8_bufs

    step, _, ring, rows, modulus = _setup(tokens, layout, heads, batch, seed, **meta)
    bufs = fp8_bufs(step)
    bufs["conv_state"] = bufs["conv_state"][: step.state.shape[0]].contiguous()
    bufs.pop("k_scale")
    return step, bufs, ring, rows, modulus


def _second_layer8(bufs):
    """Another FP8 layer: the first layer's codes and scales permuted over the pool slots' heads, each pool a view of a
    larger per-slot page (slot stride > block)."""
    out = {}
    for name in FP8_NAMES:
        t = bufs[name]
        v = t.flip(1) if name != "conv_state" else t.flip(-1)
        block = v[0].numel()
        per16 = 16 // t.element_size()
        pad = 4 * per16 + (-block) % per16
        page = torch.zeros(
            (v.shape[0], block + pad),
            dtype=torch.uint8 if t.dtype == FP8 else t.dtype,
            device=t.device,
        )
        view = page[:, :block].view(v.shape)
        view.copy_(v.view(torch.uint8) if t.dtype == FP8 else v)
        out[name] = view.view(FP8) if t.dtype == FP8 else view
    return out


def _call8(layers, src, dst, ring_start, prefix, active, *, layout, bank, pad=-1, **kw):
    tables = gdp_kernels.gdp_conv_replay_materialize_tables(
        *(
            [lay[n] for lay in layers]
            for n in ("state", "k_hist", "u_hist", "g_hist", "conv_state")
        )
    )
    scales = gdp_kernels.gdp_conv_replay_materialize_scale_tables(
        [lay["state_scale"] for lay in layers], [lay["u_scale"] for lay in layers]
    )
    lay0 = layers[0]
    gdp_kernels.gdp_conv_replay_materialize(
        *tables,
        src,
        dst,
        ring_start,
        prefix,
        active,
        kw.pop("num_active", None),
        num_heads=lay0["state"].shape[1],
        hist_slots=_hist_slots(lay0),
        conv_rows=lay0["conv_state"].shape[1],
        state_dtype=FP8,
        hist_layout=layout,
        hist_bank=bank if layout == "banked" else None,
        null_block_id=pad,
        **scales._asdict(),
        **kw,
    )


def _f8(codes, scale):
    from fp8_reference import reference as R8

    return R8.F8(codes.cpu().view(torch.uint8), scale.cpu().float())


def _rn_code_viol(x, qd, E, cc):
    """Round-to-nearest checkpoint codes: the S4a interval of the FP8 standard with the noise at one half (the codes
    RN gives for any |y_c - y| <= dy); returns the number of codes outside it."""
    from fp8_reference import quant, standard

    y, r = qd["y"].astype(np.float64), qd["r"].astype(np.float64)
    amax = qd["amax"].astype(np.float64)
    rho = E.max(-1) / np.maximum(amax, float(quant.AMAX_FLOOR)) + 2.0**-22
    dy = r[..., None] * (E + np.abs(x) * rho[..., None]) * (
        1 + 2.0**-20
    ) + 2.0**-22 * np.abs(y)
    a = np.abs(y)
    index = lambda v: standard.cont_index(v)[0]  # noqa: E731
    lo = np.clip(np.ceil(index(np.maximum(a - dy, 0.0)) - 0.5), 0, 126)
    hi = np.clip(np.floor(index(a + dy) + 0.5), 0, 126)
    cross = a <= dy
    opp = np.where(
        cross, np.clip(np.floor(index(np.maximum(dy - a, 0.0)) + 0.5), 0, 126), 0
    )
    gc = standard.grid_index(cc) * np.where(y < 0, -1, 1)
    ok = (
        ((gc >= np.where(cross, -opp, lo)) & (gc <= hi))
        | ((gc == 0) & (lo == 0))
        | ((gc == 0) & cross)
    )
    return int((~ok).sum())


def check8(
    layers,
    before,
    src,
    dst,
    ring_start,
    prefix,
    active,
    *,
    layout,
    bank,
    flavour,
    rbits,
    pad=-1,
):
    """check() for a float8_e4m3fn state: every published (layer, request) judged by the FP8 standard's checkpoint
    gates (S1-S3, S4a, S4b per item, S4c over the call, S5, the scale), m = 0 copies of the codes and scales bit for
    bit, the conv window copy, and no other byte written (codes, scales, history buffers, conv state). Returns the
    worst metrics."""
    from fp8_reference import quant, standard

    torch.cuda.synchronize()
    mode, fit = flavour.split("-")
    selected = [int(r) for r in active.tolist()]
    selected = selected[: selected.index(-1)] if -1 in selected else selected
    longest = max_prefix(layers, layout)
    worst, mu, cnt = {}, 0.0, 0
    for l, (lay, old) in enumerate(zip(layers, before, strict=False)):
        written = set()
        hist = {n: flat_hist(old[n]) for n in ("k_hist", "u_hist", "g_hist")}
        hist["u_scale"] = (
            old["u_scale"].flatten(2, 3)
            if old["u_scale"].dim() == 5
            else old["u_scale"]
        )
        R = hist["k_hist"].shape[2]
        kscale = torch.full(
            hist["k_hist"].shape[:4], float(np.float32(1 / 448)), dtype=torch.float32
        )
        state8 = _f8(old["state"], old["state_scale"])
        k8, u8 = _f8(hist["k_hist"], kscale), _f8(hist["u_hist"], hist["u_scale"])
        ring = dict(state=state8, k_ring=k8, u_ring=u8, g_ring=hist["g_hist"].cpu())
        dec = dict(state=state8.decoded(), k=k8.decoded(), u=u8.decoded())
        for r in selected:
            s, d, m = int(src[l, r]), int(dst[l, r]), int(prefix[r])
            if s <= pad or d <= pad or not 0 <= m <= longest:
                continue
            got_c, got_s = (
                bits(lay["state"][d]).numpy(),
                lay["state_scale"][d].cpu().numpy(),
            )
            written.add(d)
            base = (
                R // 2 * int(bank[r]) if layout == "banked" else int(ring_start[r]) % R
            )
            want, taps = reference_materialize(
                dec["state"],
                dec["k"],
                dec["u"],
                ring["g_ring"],
                s,
                int(ring_start[r]),
                m,
                hist_layout=layout,
                bank=int(bank[r]) if layout == "banked" else 0,
                conv_state=old["conv_state"],
            )
            x = want.numpy()
            assert torch.equal(bits(lay["conv_state"][d, :3]), bits(taps)), (
                f"layer {l} request {r}: conv window"
            )
            if m == 0:
                assert np.array_equal(got_c, bits(old["state"][s]).numpy()), (
                    f"layer {l} request {r}: m = 0 codes"
                )
                assert np.array_equal(
                    got_s.view(np.int32),
                    old["state_scale"][s].cpu().numpy().view(np.int32),
                ), f"layer {l} request {r}: m = 0 scales"
                continue
            codes, _, qd = quant.quantize_rows(
                x,
                mode="sr",
                rbits=rbits if mode == "sr" else 0,
                norm=True,
                diag=True,
                fit=fit,
            )
            # the decode flush's two-rounding D, D = fl16(fl16(c) code) (FoldArith c16: its known shift and variance)
            arith = standard.FoldArith(c16=True)
            E, sig = standard.fold_bound(ring, s, base, m, x, arith)
            shift, var = standard.c16_shift(ring, s, base, m, arith)
            sig = np.sqrt(sig * sig + var)
            mm, _ = standard.state_gates(
                x,
                qd,
                codes,
                got_c,
                got_s,
                E,
                sig,
                rbits if mode == "sr" else 0,
                fit=fit,
                bias_x=shift,
            )
            if mode == "sr":
                mu, cnt = mu + mm["_mu"], cnt + mm["_cnt"]
                gates = ("S1", "S2", "S3", "S4a_viol", "S4b", "S5")
            else:
                mm["S4a_viol"] = _rn_code_viol(x, qd, E, got_c)
                gates = ("S1", "S2", "S3", "S4a_viol", "S5")
            mm["m"] = m
            for k in gates:
                worst[k] = max(worst.get(k, 0.0), mm[k])
            assert mm["scale_ok"] == 1, f"layer {l} request {r}: scale"
            fails = [
                k
                for k in gates
                if not mm[k] <= (0 if k == "S4a_viol" else standard.LIMITS[k])
            ]
            assert not fails, (
                f"layer {l} request {r} m {m} {flavour}: {fails} {[mm[k] for k in fails]}"
            )
        keep = torch.ones(lay["state"].shape[0], dtype=torch.bool)
        keep[list(written)] = False
        for n in ("state", "state_scale"):
            assert torch.equal(bits(lay[n])[keep], bits(old[n])[keep]), (
                f"layer {l}: stray {n} write"
            )
        for n in ("k_hist", "u_hist", "u_scale", "g_hist"):
            assert torch.equal(bits(lay[n]), bits(old[n])), f"layer {l}: {n} changed"
        cmask = torch.ones(lay["conv_state"].shape[:2], dtype=torch.bool)
        for d in written:
            cmask[d, :3] = False
        assert torch.equal(
            bits(lay["conv_state"])[cmask], bits(old["conv_state"])[cmask]
        ), f"layer {l}: conv"
    if cnt or mu:
        worst["S4c"] = float(cnt / standard.bern_limit(standard.KAPPA * mu))
        assert worst["S4c"] <= 1, (
            f"S4c {worst['S4c']:.3g} ({cnt} code mismatches, {mu:.1f} expected)"
        )
    return worst


UNIT8 = [
    (t, lay, 16, f)
    for t in (8, 4, 1)
    for lay in ("banked", "canonical")
    for f in FP8_FLAVOURS
] + [(t, lay, 5, "sr-lsq") for t in (2, 6) for lay in ("banked", "canonical")]


@pytest.mark.parametrize(
    "tokens,layout,heads,flavour",
    tier(UNIT8, lambda c: c[0], lambda c: c[1], lambda c: c[3]),
)
def test_fp8_matches_standard(tokens, layout, heads, flavour):
    """A float8_e4m3fn state: two layers (the second on paged pools), every request selected with random prefixes, the
    empty and the whole history, an in-place publish and a destination padding row; every published row judged by
    the FP8 standard's checkpoint gates against the FP64 replay of the decoded source (check8). flavour: rounding
    ("sr": stochastic with the call's rand_seed, "rn": to nearest) and fp8_scale_fit."""
    batch = 10
    step, bufs, ring, rows, modulus = _setup8(
        tokens, layout, heads, batch, seed=700 * tokens + heads
    )
    layers = [bufs, _second_layer8(bufs)]
    slots = step.state_indices.cpu()
    live = [r for r in range(batch) if int(slots[r]) >= 0]
    free = [s for s in range(2 * batch + 4) if s not in set(slots.tolist())]
    hist = step.hist_len.cpu()
    g = torch.Generator().manual_seed(tokens)
    prefix = torch.tensor(
        [int(torch.randint(0, int(p) + 1, (1,), generator=g)) for p in hist],
        dtype=torch.int32,
    )
    prefix[live[0]] = 0
    prefix[live[1]] = hist[live[1]]
    prefix[live[2]] = hist[live[2]]
    src = slots.repeat(2, 1)
    dst = torch.tensor(free[:batch], dtype=torch.int32).repeat(2, 1)
    dst[1, live[2]] = src[1, live[2]]  # in-place publish (layer 1), the whole history
    dst[0, live[3]] = -1  # destination padding (layer 0 only)
    mode, fit = flavour.split("-")
    seed = step.seed.clone() + 12345
    before = _snap(layers)
    active = _active(list(range(batch)), batch)
    _call8(
        layers,
        src.cuda(),
        dst.cuda(),
        step.ring_start,
        prefix.cuda(),
        active,
        layout=layout,
        bank=step.hist_bank,
        fp8_scale_fit=fit,
        rand_seed=seed if mode == "sr" else None,
    )
    worst = check8(
        layers,
        before,
        src,
        dst,
        step.ring_start.cpu(),
        prefix,
        active.cpu(),
        layout=layout,
        bank=step.hist_bank.cpu() if layout == "banked" else None,
        flavour=flavour,
        rbits=int(seed) & 0xFFFFFFFF,
    )
    print(
        f"T{tokens} {layout} H{heads} {flavour}: "
        + " ".join(f"{k} {v:.3g}" for k, v in worst.items())
    )


def _run_op8(step, bufs, meta, layout, **kw):
    """One FP8 gdp_conv_replay call (separate pair unless kw says otherwise) on bufs with the metadata `meta`."""
    out = gdp_kernels.gdp_conv_replay(
        step.x,
        step.ab,
        step.conv_weight,
        bufs["conv_state"],
        meta["slots"].clamp(min=0).to(torch.int32),
        step.gate_params,
        bufs["state"],
        bufs["k_hist"],
        bufs["u_hist"],
        bufs["g_hist"],
        meta["slots"],
        meta["ring_start"],
        meta["hist_len"],
        step.valid_len,
        step.seed,
        scale=SCALE,
        hist_layout=layout,
        hist_bank=meta.get("bank") if layout == "banked" else None,
        state_scale=bufs["state_scale"],
        u_scale=bufs["u_scale"],
        **kw,
    )
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize(
    "tokens,layout", [(4, "banked"), (8, "canonical"), (1, "banked"), (2, "canonical")]
)
def test_fp8_matches_decode_flush(tokens, layout, fused):
    """A float8_e4m3fn publish at m = hist_len against the decode op's own flush of the same history (flush_min=1, so
    every request with history flushes; the same rand_seed and fp8_scale_fit). The separate pair's flush (the same
    two-rounding D and quantizer): the same codes, the row scales a few FP32 ulps apart (another summation order).
    The fused kernel (its quantizer scalars and, at some T, its D form may differ): codes rarely different, at most one
    E4M3 step apart except near zero. Then requests restarted from the published slots (zero trackers) give the
    original requests' out of the flushing step."""
    from fp8_reference import quant

    batch = 12
    step, bufs, ring, rows, modulus = _setup8(
        tokens, layout, 16, batch, seed=40 + tokens
    )
    slots = step.state_indices.cpu()
    live = [r for r in range(batch) if int(slots[r]) >= 0 and int(step.hist_len[r]) > 0]
    free = [s for s in range(2 * batch + 4) if s not in set(slots.tolist())]
    dst = torch.tensor(free[:batch], dtype=torch.int32)
    pub = {n: t.clone() for n, t in bufs.items()}
    _call8(
        [pub],
        slots.view(1, -1).cuda(),
        dst.view(1, -1).cuda(),
        step.ring_start,
        step.hist_len,
        _active(live, batch),
        layout=layout,
        bank=step.hist_bank,
        rand_seed=step.seed,
    )
    meta = dict(
        slots=step.state_indices,
        ring_start=step.ring_start,
        hist_len=step.hist_len,
        bank=step.hist_bank,
    )
    flushed = {n: t.clone() for n, t in bufs.items()}
    out_orig = _run_op8(
        step,
        flushed,
        meta,
        layout,
        flush_min=1,
        fused=fused,
        stochastic_rounding="shared_value",
    )
    mismatch, total, worst_scale, worst_value = 0, 0, 0.0, 0.0
    index = lambda c: torch.where(c >= 128, -(c & 127), c & 127)  # noqa: E731
    for r in live:
        s, d = int(slots[r]), int(dst[r])
        a = flushed["state"][s].cpu().view(torch.uint8).long()
        b = pub["state"][d].cpu().view(torch.uint8).long()
        sa, sb = (
            flushed["state_scale"][s].cpu().double(),
            pub["state_scale"][d].cpu().double(),
        )
        # codes one E4M3 step apart where they differ, except near zero (the row's fine grid there, below 2^-10 of
        # the row's amax, is finer than the two folds' accumulation-order difference)
        va, vb = a.to(torch.uint8).numpy(), b.to(torch.uint8).numpy()
        da, db = quant.decode_rows(va, sa.numpy()), quant.decode_rows(vb, sb.numpy())
        near = np.abs(da - db) <= 2.0**-10 * np.abs(da).max(-1, keepdims=True)
        far = (index(a) - index(b)).abs()[~torch.from_numpy(near)]
        assert far.numel() == 0 or int(far.max()) <= 1, (
            f"request {r}: codes {int(far.max())} E4M3 steps apart"
        )
        mismatch, total = mismatch + int((a != b).sum()), total + a.numel()
        worst_scale = max(worst_scale, float((sa / sb - 1).abs().max()))
        worst_value = max(
            worst_value, float((np.abs(da - db).max(-1) / np.abs(da).max(-1)).max())
        )
    print(
        f"T{tokens} {layout} fused={fused}: code mismatch share {mismatch / total:.2e}, scale rel {worst_scale:.2e}, "
        f"value / row amax {worst_value:.2e}"
    )
    if fused:
        # a code changed by one step at the top of a row's grid moves its least-squares scale by up to ~2^-7
        assert mismatch <= 0.01 * total and worst_scale <= 2.0**-6
    else:
        assert mismatch == 0 and worst_scale <= 2.0**-18
    # restart from the published slots: zero trackers, the same tokens (the published conv window included)
    zero = torch.zeros(batch, dtype=torch.int32, device="cuda")
    restart = dict(
        slots=torch.tensor(
            [int(dst[r]) if r in live else -1 for r in range(batch)],
            dtype=torch.int32,
            device="cuda",
        ),
        ring_start=zero,
        hist_len=zero,
        bank=zero,
    )
    out_restart = _run_op8(
        step,
        {n: t.clone() for n, t in pub.items()},
        restart,
        layout,
        flush_min=1,
        fused=fused,
        stochastic_rounding="shared_value",
    )
    for r in live:
        n = int(step.valid_len[r])
        a, b = out_orig[r, :n].double().cpu(), out_restart[r, :n].double().cpu()
        err = float((a - b).abs().max() / a.abs().max())
        assert err <= 2e-2, (
            f"request {r}: restart out differs by {err:.3g} of max |out|"
        )


def test_fp8_input_checks():
    """float8_e4m3fn arguments: the scale tables are required with an FP8 state and rejected with a 16-bit one,
    fp8_scale_fit is validated, the tables builders check the FP8 buffers and the scale tensors."""
    step, bufs, ring, rows, modulus = _setup8(4, "banked", 16, 4, seed=5)
    tables = gdp_kernels.gdp_conv_replay_materialize_tables(
        *([bufs[n]] for n in ("state", "k_hist", "u_hist", "g_hist", "conv_state"))
    )
    scales = gdp_kernels.gdp_conv_replay_materialize_scale_tables(
        [bufs["state_scale"]], [bufs["u_scale"]]
    )
    src = step.state_indices.view(1, -1)
    active = _active([], 4)
    kw = dict(
        num_heads=16,
        hist_slots=ring,
        conv_rows=rows,
        hist_layout="banked",
        hist_bank=step.hist_bank,
    )
    call = gdp_kernels.gdp_conv_replay_materialize
    with pytest.raises(ValueError, match="scale tables"):
        call(
            *tables,
            src,
            src,
            step.ring_start,
            step.hist_len,
            active,
            state_dtype=FP8,
            **kw,
        )
    with pytest.raises(ValueError, match="scale tables"):
        call(
            *tables,
            src,
            src,
            step.ring_start,
            step.hist_len,
            active,
            state_dtype=FP8,
            **dict(scales._asdict(), u_scale_ptrs=None),
            **kw,
        )
    with pytest.raises(ValueError, match="fp8_scale_fit"):
        call(
            *tables,
            src,
            src,
            step.ring_start,
            step.hist_len,
            active,
            state_dtype=FP8,
            fp8_scale_fit="l2",
            **scales._asdict(),
            **kw,
        )
    with pytest.raises(ValueError, match="needs rand_seed"):
        call(
            *tables,
            src,
            src,
            step.ring_start,
            step.hist_len,
            active,
            state_dtype=FP8,
            stochastic_rounding="shared_value",
            **scales._asdict(),
            **kw,
        )
    call(
        *tables,
        src,
        src,
        step.ring_start,
        step.hist_len,
        active,
        state_dtype=FP8,
        **scales._asdict(),
        **kw,
    )
    step16, bufs16, *_ = _setup(4, "banked", 16, 4, seed=5)
    tables16 = _tables([bufs16])
    with pytest.raises(ValueError, match="float8_e4m3fn state only"):
        call(
            *tables16,
            src,
            src,
            step.ring_start,
            step.hist_len,
            active,
            **scales._asdict(),
            **kw,
        )
    with pytest.raises(ValueError, match="k_hist"):  # FP16 K with an FP8 state
        gdp_kernels.gdp_conv_replay_materialize_tables(
            [bufs["state"]],
            [bufs16["k_hist"]],
            [bufs["u_hist"]],
            [bufs["g_hist"]],
            [bufs["conv_state"]],
        )
    with pytest.raises(ValueError, match="state_scale"):
        gdp_kernels.gdp_conv_replay_materialize_scale_tables(
            [bufs["state_scale"].double()], [bufs["u_scale"]]
        )
    with pytest.raises(ValueError, match="u_scale"):
        gdp_kernels.gdp_conv_replay_materialize_scale_tables(
            [bufs["state_scale"]], [bufs["u_scale"][:, :8]]
        )
    with pytest.raises(ValueError, match="adjacent banks"):
        gap = torch.cat([bufs["u_scale"]] * 2, 3)[:, :, :, : bufs["u_scale"].shape[3]]
        gdp_kernels.gdp_conv_replay_materialize_scale_tables(
            [bufs["state_scale"]], [gap]
        )
    with pytest.raises(ValueError, match="one tensor per layer"):
        gdp_kernels.gdp_conv_replay_materialize_scale_tables(
            [bufs["state_scale"]] * 2, [bufs["u_scale"]]
        )


@pytest.mark.parametrize("layout", ["banked", "canonical"])
def test_fp8_scale_tables_match_pools(layout):
    """gdp_conv_replay_materialize_scale_tables with the layers' states and u_hists checks each scale tensor against
    its layer's pools: a state_scale or u_scale with another H, slot count or pool size, on another device, or with a
    16-bit state raises ValueError; matching tensors give the tables built without the check."""
    step, bufs, *_ = _setup8(4, layout, 16, 4, seed=6)
    build = gdp_kernels.gdp_conv_replay_materialize_scale_tables
    ss, us, pools = (
        [bufs["state_scale"]],
        [bufs["u_scale"]],
        dict(states=[bufs["state"]], u_hists=[bufs["u_hist"]]),
    )
    plain, checked = build(ss, us), build(ss, us, **pools)
    for a, b in zip(plain, checked, strict=True):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="both or neither"):
        build(ss, us, states=pools["states"])
    with pytest.raises(ValueError, match="one tensor per layer"):
        build(ss, us, states=pools["states"] * 2, u_hists=pools["u_hists"])
    slots = 3 if layout == "banked" else 2  # (u_scale's slot dimension)
    bad = {
        "state_scale": [
            bufs["state_scale"][:, :8].clone(),  # another H
            bufs["state_scale"][:-1].clone(),  # another pool size
            bufs["state_scale"].cpu(),
        ],  # another device
        "u_scale": [
            bufs["u_scale"][:, :8].clone(),  # another H
            bufs["u_scale"]
            .narrow(slots, 0, bufs["u_scale"].shape[slots] - 1)
            .clone(),  # slot count
            bufs["u_scale"][:-1].clone(),  # another pool size
            bufs["u_scale"].cpu(),
        ],
    }  # another device
    for name, tensors in bad.items():
        for t in tensors:
            with pytest.raises(ValueError, match=rf"{name} \(layer 0\)"):
                build(
                    [t] if name == "state_scale" else ss,
                    [t] if name == "u_scale" else us,
                    **pools,
                )
    bufs16 = _setup(4, layout, 16, 4, seed=6)[1]
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        build(ss, us, states=[bufs16["state"]], u_hists=pools["u_hists"])
