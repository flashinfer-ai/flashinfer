# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""gdp_conv_replay_materialize (prefix caching) against the FP64 replay oracle (reference.reference_materialize):
the published state within the checkpoint-fold tolerances of the state dtype, bit for bit for m = 0, the conv window
copy and every byte the call must not write; T 1-8, both history layouts, three state dtypes, padding, in-place
publishes, op chains restarted from the published slot, the selection walks, graph replay and input checks."""

from __future__ import annotations

import pytest
import torch

from fixtures import GPU, SCALE, bits, make_step, tier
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
