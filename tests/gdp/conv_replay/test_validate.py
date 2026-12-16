# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDP_CONV_REPLAY_VALIDATE=1 (op.VALIDATE): the device-resident checks the default path leaves to the caller (index
and tracker ranges, one past the pool included, distinct live slots, out / workspace overlap) raise ValueError before
any launch and write nothing, and a valid call writes the default path's bytes. Also the scalar checks of the review
round: flush_min must be an int (not a bool), and gdp_gated_rmsnorm rejects a GPU other than sm_100 / sm_103."""

from __future__ import annotations

import pytest
import torch

from fixtures import GPU, SCALE, bits, make_step

import flashinfer.gdp_conv_replay_kernels as gdp_kernels
from flashinfer.gdp_conv_replay_kernels import op

TOKENS, BATCH, HEADS = 4, 6, 8


def _step(layout="canonical"):
    """B 6 (row 2 padding, the others on distinct slots), T 4, H 8."""
    return make_step(
        TOKENS,
        BATCH,
        HEADS,
        seed=4242,
        hist_layout=layout,
        ring=32 if layout == "banked" else None,
    )


def _call(step, bufs, **kw):
    kw = {"enable_pdl": True, "zero_inactive_out": True, **step.layout_kwargs(), **kw}
    out = gdp_kernels.gdp_conv_replay(*step.args(bufs), scale=SCALE, **kw)
    torch.cuda.synchronize()
    return out


def _metadata_case(name):
    """(edit(step) -> None, error match) for one bad metadata value on live row 0 (or rows 0 and 1)."""

    def setter(attr, row, value):
        def edit(step):
            t = getattr(step, attr).clone()
            t[row] = value(step) if callable(value) else value
            setattr(step, attr, t)

        return edit

    pool = lambda s: s.state.shape[0]  # noqa: E731
    lines = lambda s: s.conv_state.shape[0]  # noqa: E731
    return {
        "state_indices one past the pool": (
            setter("state_indices", 0, pool),
            "state_indices of live row 0",
        ),
        "conv_state_indices one past the lines": (
            setter("conv_state_indices", 0, lines),
            "conv_state_indices",
        ),
        "conv_state_indices negative": (
            setter("conv_state_indices", 0, -1),
            "conv_state_indices",
        ),
        "ring_start at the modulus": (
            setter(
                "ring_start",
                0,
                lambda s: op.ring_start_modulus(
                    s.ring_slots, s.conv_state.shape[1], "canonical"
                ),
            ),
            "ring_start of live row 0",
        ),
        "ring_start negative": (setter("ring_start", 0, -1), "ring_start"),
        "hist_len above min(16, R - T)": (
            setter("hist_len", 0, 17),
            "hist_len of live row 0",
        ),
        "hist_len negative": (setter("hist_len", 0, -1), "hist_len"),
        "valid_len 0": (setter("valid_len", 0, 0), "valid_len of live row 0"),
        "valid_len above T": (setter("valid_len", 0, TOKENS + 1), "valid_len"),
        "shared state slot": (
            setter("state_indices", 1, lambda s: int(s.state_indices[0])),
            "live rows 0 and 1 share state_indices",
        ),
        "shared conv line": (
            setter("conv_state_indices", 1, lambda s: int(s.conv_state_indices[0])),
            "live rows 0 and 1 share conv_state_indices",
        ),
    }[name]


_METADATA = [
    "state_indices one past the pool",
    "conv_state_indices one past the lines",
    "conv_state_indices negative",
    "ring_start at the modulus",
    "ring_start negative",
    "hist_len above min(16, R - T)",
    "hist_len negative",
    "valid_len 0",
    "valid_len above T",
    "shared state slot",
    "shared conv line",
]


def _assert_rejected(step, match, monkeypatch, **kw):
    """kw values may be callables of the call's mutable buffers (to carve out / workspace from them)."""
    monkeypatch.setattr(op, "VALIDATE", True)
    bufs = step.mutable()
    kw = {k: v(bufs) if callable(v) else v for k, v in kw.items()}
    before = {n: bits(t.clone()) for n, t in bufs.items()}
    with pytest.raises(ValueError, match=match):
        _call(step, bufs, **kw)
    torch.cuda.synchronize()
    for n, t in bufs.items():
        assert torch.equal(before[n], bits(t)), n


@GPU
@pytest.mark.parametrize("name", _METADATA)
def test_validate_metadata(name, monkeypatch):
    step = _step()
    edit, match = _metadata_case(name)
    edit(step)
    _assert_rejected(step, "GDP_CONV_REPLAY_VALIDATE: " + match, monkeypatch)


@GPU
@pytest.mark.parametrize(
    "bank,hist_len,match",
    [(2, None, "hist_bank of live row 0"), (None, 17, "hist_len of live row 0")],
)
def test_validate_banked(bank, hist_len, match, monkeypatch):
    """Banked: hist_bank 0 / 1, hist_len <= min(16, S); ring_start < R_c."""
    step = _step("banked")
    if bank is not None:
        step.hist_bank = step.hist_bank.clone()
        step.hist_bank[0] = bank
    if hist_len is not None:
        step.hist_len = step.hist_len.clone()
        step.hist_len[0] = hist_len
    _assert_rejected(step, match, monkeypatch)
    step = _step("banked")
    step.ring_start = step.ring_start.clone()
    step.ring_start[0] = step.conv_state.shape[1]
    _assert_rejected(step, "ring_start of live row 0", monkeypatch)


@GPU
def test_validate_padding_rows_unchecked(monkeypatch):
    """Padding rows (state_indices <= null_block_id) are not checked: their other metadata may hold anything, and
    they may share a conv line; the call writes the default path's bytes."""
    step = _step()
    pad = int((step.state_indices < 0).nonzero()[0])
    for name, value in (
        ("conv_state_indices", 10**6),
        ("ring_start", -5),
        ("hist_len", 99),
        ("valid_len", 0),
    ):
        t = getattr(step, name).clone()
        t[pad] = value
        setattr(step, name, t)
    want_bufs = step.mutable()
    want = _call(step, want_bufs)
    monkeypatch.setattr(op, "VALIDATE", True)
    got_bufs = step.mutable()
    got = _call(step, got_bufs)
    assert torch.equal(bits(got), bits(want))
    for n in want_bufs:
        assert torch.equal(bits(got_bufs[n]), bits(want_bufs[n])), n


@GPU
@pytest.mark.parametrize("target", ["x", "state", "k_hist", "conv_state_indices"])
def test_validate_out_overlap(target, monkeypatch):
    """out overlapping an input (here a BF16 view carved from that input's memory) raises."""
    step = _step()
    shape = (BATCH, TOKENS, HEADS, 64)
    need = BATCH * TOKENS * HEADS * 64 * 2
    if target == "x":
        out = step.proj.view(-1)[: need // 2].view(shape)
    elif (
        target == "conv_state_indices"
    ):  # a small tensor: out starts inside it and runs past it
        src = step.conv_state_indices
        base = torch.empty(need + 64, dtype=torch.uint8, device="cuda")
        step.conv_state_indices = base[: src.numel() * 4].view(torch.int32)
        step.conv_state_indices.copy_(src)
        out = base[:need].view(torch.bfloat16).view(shape)
    else:  # a pool: the call's own (cloned) buffer
        out = (
            lambda bufs: bufs[target]
            .view(-1)
            .view(torch.uint8)[:need]
            .view(torch.bfloat16)
            .view(shape)
        )  # noqa
    _assert_rejected(step, f"out overlaps {target}", monkeypatch, out=out)


@GPU
@pytest.mark.parametrize("target", ["out", "k_hist"])
def test_validate_workspace_overlap(target, monkeypatch):
    """workspace overlapping out or an input raises (the separate pair; the fused kernel takes the same check)."""
    step = _step()
    need = gdp_kernels.workspace_bytes(TOKENS, BATCH, HEADS)
    if target == "out":
        buf = torch.empty(
            need + BATCH * TOKENS * HEADS * 64 * 2, dtype=torch.uint8, device="cuda"
        )
        out = (
            buf[: BATCH * TOKENS * HEADS * 64 * 2]
            .view(torch.bfloat16)
            .view(BATCH, TOKENS, HEADS, 64)
        )
        workspace = buf[:need]
        kw = dict(out=out, workspace=workspace)
    else:
        assert step.k_hist.numel() * 2 >= need
        kw = dict(
            workspace=lambda bufs: bufs["k_hist"].view(-1).view(torch.uint8)[:need]
        )
    _assert_rejected(
        step, f"workspace overlaps {target}", monkeypatch, fused=False, **kw
    )


@GPU
@pytest.mark.parametrize("layout", ["canonical", "banked"])
def test_validate_valid_call_bytes(layout, monkeypatch):
    """A valid call under VALIDATE writes the default path's bytes (out and every buffer)."""
    step = _step(layout)
    want_bufs = step.mutable()
    want = _call(step, want_bufs)
    monkeypatch.setattr(op, "VALIDATE", True)
    got_bufs = step.mutable()
    got = _call(step, got_bufs)
    assert torch.equal(bits(got), bits(want))
    for n in want_bufs:
        assert torch.equal(bits(got_bufs[n]), bits(want_bufs[n])), n


@pytest.mark.parametrize(
    "value,error",
    [
        (8.5, TypeError),
        (9.0, TypeError),
        (True, TypeError),
        (False, TypeError),
        ("9", TypeError),
        (None, TypeError),
    ],
)
def test_flush_min_type(value, error):
    """flush_min must be an int, not a bool: 8.5 would run as 8 in the kernels while the caller's commit
    (hist_len >= 8.5) does not flush. CPU: checked before any tensor."""
    with pytest.raises(error, match="flush_min must be an int"):
        gdp_kernels.gdp_conv_replay(*([None] * 15), scale=SCALE, flush_min=value)
    from flashinfer.gdp_conv_replay_kernels.host import check_flush_min

    with pytest.raises(error, match="flush_min must be an int"):
        check_flush_min(value)
    assert check_flush_min(9) == 9


@GPU
@pytest.mark.parametrize("value", [8.5, True])
def test_flush_min_type_after_warm_call(value):
    """After a valid call has cached its launcher, a non-int flush_min still raises (the route key holds its type) and
    writes nothing."""
    step = _step()
    _call(step, step.mutable(), flush_min=9)
    bufs = step.mutable()
    before = {n: bits(t.clone()) for n, t in bufs.items()}
    with pytest.raises(TypeError, match="flush_min must be an int"):
        _call(step, bufs, flush_min=value)
    for n, t in bufs.items():
        assert torch.equal(before[n], bits(t)), n


@GPU
@pytest.mark.parametrize("capability", [(9, 0), (12, 0), (10, 1)])
def test_gdp_gated_rmsnorm_rejects_capability(capability, monkeypatch):
    """gdp_gated_rmsnorm raises ValueError on a GPU other than sm_100 / sm_103 (as gdp_conv_replay does), instead of
    a launch error."""
    x = torch.randn(4, HEADS, 64, device="cuda").to(torch.bfloat16)
    weight = torch.ones(64 * HEADS, dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: capability
    )
    with pytest.raises(ValueError, match="B200/B300 required"):
        gdp_kernels.gdp_gated_rmsnorm(x, x.clone(), weight, 1e-5)


def test_gdp_gated_rmsnorm_rejects_huge_head_count():
    """heads >= 2^25 raises ValueError before any device work (the kernel's column offsets are int32); meta tensors,
    so no memory is allocated."""
    for shape in ((1, 1 << 25, 64), (1, 64 << 25)):
        x = torch.empty(shape, dtype=torch.bfloat16, device="meta")
        with pytest.raises(ValueError, match="heads < 2\\^25"):
            gdp_kernels.gdp_gated_rmsnorm(x, x, x, 1e-5)
