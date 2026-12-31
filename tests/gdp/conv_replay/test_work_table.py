# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""the caller-built work table (gdp_conv_replay_kernels/work_table.py) on the FP8 path.

- build_work_table (one single-CTA launch) equals work_table_reference (torch) for both forms and both orders;
- an FP8 step with a work table (perm or rec, fused and separate) leaves the same bytes in every buffer it updates and
  in the out rows the caller reads (t < valid_len of active requests) as the same step without one: the table only
  replaces the in-kernel order build and the per-item metadata gathers, and any order of the independent items gives
  the same bytes;
- malformed tables raise ValueError before anything launches; a record form checks the 16-bit hist_len field;
- the op gives the table to the fused kernel only where dispatch.FP8_FUSED_WORK_TABLE has a row: the byte
  test forces every fused plan to take it (the kernels' table forms at every T), test_fused_work_table_rule checks the
  rule itself.
- a perm table of any size runs on the separate GDP at every T (ordered up to the path-order table's capacity,,
  rejected more than 2048 at T5..T8) and leaves the same bytes; test_perm_table_large.
- banked rings with the fused kernel's deferred conv-row wrap: the record's x_0 conv row is mapped to the kernel's form
  (test_work_table_banked_conv_row).
Canonical ring layout (fixtures.run8's) unless a test says otherwise."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from fixtures import GPU, bits, fp8_bufs, make_step, run8  # noqa: E402
from fixtures import fp8_workspace as workspace  # noqa: E402

import flashinfer.gdp_conv_replay_kernels as gdp_kernels  # noqa: E402
from flashinfer.gdp_conv_replay_kernels import dispatch  # noqa: E402
from flashinfer.gdp_conv_replay_kernels import op as op_module  # noqa: E402
from flashinfer.gdp_conv_replay_kernels import work_table as wt_module  # noqa: E402

pytestmark = GPU
CASES = [
    (4, 64, 8, False),
    (4, 64, 8, True),
    (8, 160, 8, False),
    (8, 160, 8, True),
    (1, 700, 8, False),
    (2, 300, 8, True),
    (8, 9, 80, False),
    (4, 300, 20, True),
    (8, 8, 8, True),
]


def _meta(step):
    return dict(
        hist_len=step.hist_len,
        valid_len=step.valid_len,
        state_indices=step.state_indices,
        conv_state_indices=step.conv_state_indices,
        base=step.ring_start,
    )


def _geo(step, form, order="two_ended"):
    return dict(
        ring_slots=step.k_hist.shape[2],
        conv_rows=step.conv_state.shape[1],
        ring_layout="canonical",
        form=form,
        order=order,
    )


class _fused_table:
    """Context: op.select_kernels with every fused plan's work_table flag forced to `use` (the op's launcher cache
    re-validates on a replaced select_kernels, so no cached launch survives the switch)."""

    def __init__(self, use):
        self.use, self.orig = use, op_module.select_kernels

    def __enter__(self):
        orig, use = self.orig, self.use

        def select(*a, **kw):
            plan = orig(*a, **kw)
            return dataclasses.replace(plan, work_table=use) if plan.fused else plan

        op_module.select_kernels = select

    def __exit__(self, *exc):
        op_module.select_kernels = self.orig


def _read_rows(step):
    """[B, T] mask of the out rows the caller reads: t < valid_len of active requests."""
    t = torch.arange(step.tokens, device=step.valid_len.device)
    return (t[None, :] < step.valid_len[:, None]) & (step.state_indices >= 0)[:, None]


@pytest.mark.parametrize("form", ["perm", "rec", "rec_aos"])
@pytest.mark.parametrize("tokens,batch,heads,fused", CASES)
def test_work_table_bytes(tokens, batch, heads, fused, form):
    step = make_step(tokens, batch, heads, seed=11, padding=True, short=True)
    for order in ("two_ended", "stable", "request"):
        got = wt_module.build_work_table(**_meta(step), **_geo(step, form, order))
        want = wt_module.work_table_reference(**_meta(step), **_geo(step, form, order))
        torch.cuda.synchronize()
        assert torch.equal(got, want), (form, order)
    ref, new = fp8_bufs(step), fp8_bufs(step)
    out_ref = run8(step, ref, workspace(step), fused=fused)
    with _fused_table(True):
        out_new = run8(step, new, workspace(step), fused=fused, work_table=got)
    if fused:
        assert gdp_kernels.fused.LAST_LAUNCH[
            "work_table"
        ] == gdp_kernels.work_table.rec_form(form, batch)
    for name in ref:
        assert torch.equal(bits(ref[name]), bits(new[name])), name
    rows = _read_rows(step).cpu()
    assert torch.equal(bits(out_ref)[rows], bits(out_new)[rows])


def test_work_table_rejects():
    step = make_step(4, 64, 8, seed=3)
    B = step.hist_len.shape[0]
    bufs = fp8_bufs(step)
    for bad in (
        torch.zeros(B + 1, dtype=torch.int32, device="cuda"),
        torch.zeros((B, 9), dtype=torch.int32, device="cuda"),
        torch.zeros(B, dtype=torch.int64, device="cuda"),
        torch.zeros((8, B), dtype=torch.int32, device="cuda")[:, ::2],
    ):
        with pytest.raises(ValueError):
            run8(step, bufs, workspace(step), fused=False, work_table=bad)


def test_work_table_hist_len_field():
    """WT_LENS holds hist_len in 16 bits. Both functions reject ring_slots > 65536 for a record form (host, no
    sync); the reference and build_work_table(check_lens=True) reject an active request's hist_len >= 65536; padding
    rows (state_indices <= null_block_id) are not checked (their hist_len is masked and never read)."""
    step = make_step(4, 64, 8, seed=5, padding=True)
    meta, geo = _meta(step), _geo(step, "rec")
    for form in ("rec", "rec_aos"):
        for fn in (wt_module.build_work_table, wt_module.work_table_reference):
            with pytest.raises(ValueError):
                fn(**meta, **dict(geo, form=form, ring_slots=65537))
    wt_module.build_work_table(**meta, **geo, check_lens=True)
    active = torch.nonzero(step.state_indices >= 0).flatten().tolist()
    padding = torch.nonzero(step.state_indices < 0).flatten().tolist()
    assert active and padding
    bad = dict(meta, hist_len=step.hist_len.clone())
    bad["hist_len"][active[0]] = 65536
    with pytest.raises(ValueError):
        wt_module.work_table_reference(**bad, **geo)
    with pytest.raises(ValueError):
        wt_module.build_work_table(**bad, **geo, check_lens=True)
    pad = dict(meta, hist_len=step.hist_len.clone())
    pad["hist_len"][padding[0]] = 70000
    want = wt_module.work_table_reference(**pad, **geo)
    got = wt_module.build_work_table(**pad, **geo, check_lens=True)
    torch.cuda.synchronize()
    assert torch.equal(got, want)


def _fused_plan_arch(arch, heads):
    """The table a fused FP8 plan comes from on `arch`: an sm_103 head bucket outside FP8_GATED_NORM_OWN_HEADS takes
    the sm_100 plan where it is fused (dispatch._select_fp8), so its work_table / pdl_trigger / norm_grid are sm_100's."""
    own = dispatch.FP8_GATED_NORM_OWN_HEADS.get(arch)
    return (
        arch
        if own is None or dispatch.gated_norm_heads(heads, arch) in own
        else "sm_100"
    )


def test_fused_work_table_rule():
    """the fused kernel takes a caller's table only where FP8_FUSED_WORK_TABLE has a row (B200, /
    T1..T5 B * H <= 40960, T7 <= 57920, T6 / T8 every item count); elsewhere the op checks the table and runs the fused kernel without it (same bytes). The separate pair and
    16-bit plans keep work_table True. On B300 a head bucket without its own FP8 rows runs the B200 fused plan
    (_fused_plan_arch), whose work_table is the B200 rule's."""
    dev = torch.device("cuda")
    arch = dispatch.device_arch(dev)
    for tokens, batch, heads in (
        (8, 64, 80),
        (8, 256, 80),
        (8, 257, 80),
        (8, 512, 80),
        (8, 2560, 8),
        (8, 2561, 8),
        (4, 64, 80),
        (1, 64, 80),
        (2, 128, 80),
        (4, 512, 80),
        (4, 513, 80),
        (3, 512, 80),
        (7, 64, 80),
        (7, 65, 80),
        (7, 512, 80),
        (7, 513, 80),
        (7, 724, 80),
        (7, 725, 80),
        (6, 512, 80),
        (8, 384, 80),
        (8, 447, 80),
        (8, 448, 80),
        (8, 513, 80),
        (8, 1024, 40),
        (4, 1024, 80),
        (6, 513, 80),
        (6, 1024, 80),
        (5, 513, 80),
    ):
        src = _fused_plan_arch(arch, heads)
        want = dispatch.fp8_fused_work_table(src, tokens, batch * heads)
        plan = dispatch.select_kernels(tokens, batch, heads, dev, fused=True, fp8=True)
        assert plan.work_table is want
        if src != arch:  # the whole fused plan is the sm_100 one
            assert plan == dispatch._select(
                src, tokens, batch, heads, True, "banked", None, True
            )
        assert (
            dispatch.select_kernels(
                tokens, batch, heads, dev, fused=False, fp8=True
            ).work_table
            is True
        )
        assert (
            dispatch.select_kernels(tokens, batch, heads, dev, fused=True).work_table
            is True
        )
        if arch == "sm_100":
            items = batch * heads
            assert want is (
                True if tokens in (6, 8) else {7: 57920}.get(tokens, 40960) >= items
            )  # rows
            assert "fused_fp8_wt_finish_gate" not in dict(
                dispatch.select_kernels(
                    tokens, batch, heads, dev, fused=True, fp8=True
                ).knobs
            )  # no finish-gate knob
    step = make_step(8, 9, 8, seed=13, padding=True, short=True)
    table = wt_module.build_work_table(**_meta(step), **_geo(step, "rec", "stable"))
    ref, on, off = fp8_bufs(step), fp8_bufs(step), fp8_bufs(step)
    out_ref = run8(step, ref, workspace(step), fused=True)
    assert gdp_kernels.fused.LAST_LAUNCH["work_table"] is None
    out_on = run8(step, on, workspace(step), fused=True, work_table=table)
    wt = dispatch.select_kernels(
        8, 9, 8, dev, fused=True, hist_layout="canonical", fp8=True
    ).work_table  # run8's call
    assert gdp_kernels.fused.LAST_LAUNCH["work_table"] == ("rec" if wt else None)
    with _fused_table(False):
        out_off = run8(step, off, workspace(step), fused=True, work_table=table)
        assert gdp_kernels.fused.LAST_LAUNCH["work_table"] is None
    rows = _read_rows(step).cpu()
    for bufs, out in ((on, out_on), (off, out_off)):
        for name in ref:
            assert torch.equal(bits(ref[name]), bits(bufs[name])), name
        assert torch.equal(bits(out_ref)[rows], bits(out)[rows])
    with (
        pytest.raises(ValueError),
        _fused_table(False),
    ):  # an ignored table is still checked
        run8(step, fp8_bufs(step), workspace(step), fused=True, work_table=table[:, :4])


class _fused_knobs:
    """Context: op.select_kernels with every fused plan's knobs updated by `knobs` and its work_table flag forced on
    (the byte test's _fused_table, plus knobs)."""

    def __init__(self, knobs):
        self.knobs, self.orig = knobs, op_module.select_kernels

    def __enter__(self):
        orig, knobs = self.orig, self.knobs

        def select(*a, **kw):
            plan = orig(*a, **kw)
            if not plan.fused:
                return plan
            return dataclasses.replace(
                plan,
                work_table=True,
                knobs=tuple(sorted({**dict(plan.knobs), **knobs}.items())),
            )

        op_module.select_kernels = select

    def __exit__(self, *exc):
        op_module.select_kernels = self.orig


@pytest.mark.parametrize("form", ["rec", "rec_aos"])
@pytest.mark.parametrize(
    "tokens,batch,heads", [(7, 24, 8), (3, 40, 8), (1, 40, 8), (8, 9, 8)]
)
def test_work_table_banked_conv_row(tokens, batch, heads, form):
    """Banked rings, fused kernel with the deferred conv-row wrap (fused_conv_defer_wrap, the banked fused plans' form):
    a record's x_0 conv row WT_ROW0 is wrapped into [0, R_c), the deferred-wrap readers take the row unwrapped in
    [3, R_c + 3), so the kernel maps a record row < 3 up by R_c. The step with the table (every ring_start residue,
    so some active records have WT_ROW0 < 3) leaves the same bytes as the step without one; taking the record row as
    is read tap rows -3..-1 (the previous conv-state line): wrong K / U ring bytes, non-finite outputs and an illegal
    address."""
    rows = gdp_kernels.conv_state_rows(tokens)
    step = make_step(
        tokens,
        batch,
        heads,
        seed=40 + tokens,
        padding=True,
        short=True,
        hist_layout="banked",
        conv_rows=rows,
        ring_start=[r % rows for r in range(batch)],
    )
    meta = dict(_meta(step), ring_bank=step.hist_bank)
    geo = dict(
        ring_slots=step.ring_slots, conv_rows=rows, ring_layout="banked", form=form
    )
    table = wt_module.build_work_table(**meta, **geo)
    want = wt_module.work_table_reference(**meta, **geo)
    torch.cuda.synchronize()
    assert torch.equal(table, want)
    words = table if wt_module.rec_form(form, batch) == "rec" else table.t()
    active = step.state_indices >= 0
    assert bool(
        (
            (words[wt_module.WT_ROW0] < 3) & active[words[wt_module.WT_REQUEST].long()]
        ).any()
    )
    knobs = dict(fused_conv_defer_wrap=True, fused_conv_row_mask=False)
    ref, new = fp8_bufs(step), fp8_bufs(step)
    with _fused_knobs(knobs):
        out_ref = run8(step, ref, workspace(step), fused=True, **step.layout_kwargs())
        assert gdp_kernels.fused.LAST_LAUNCH["work_table"] is None
        out_new = run8(
            step,
            new,
            workspace(step),
            fused=True,
            work_table=table,
            **step.layout_kwargs(),
        )
        assert gdp_kernels.fused.LAST_LAUNCH["work_table"] == wt_module.rec_form(
            form, batch
        )
    for name in ref:
        assert torch.equal(bits(ref[name]), bits(new[name])), name
    read = _read_rows(step).cpu()
    assert torch.equal(bits(out_ref)[read], bits(out_new)[read])
    assert bool(torch.isfinite(out_new.float().cpu()[read]).all())


@pytest.mark.parametrize(
    "tokens,batch",
    [
        (8, 1152),
        (8, 2048),
        (8, 2049),
        (8, 2112),
        (8, 4096),
        (8, 4100),
        (7, 2560),
        (6, 1280),
        (6, 3072),
        (5, 3072),
        (4, 2112),
        (4, 3072),
    ],
)
def test_perm_table_large(tokens, batch):
    """the separate GDP takes a "perm" table at any B: its int16 path-order table holds 4096
    requests at T1..T4 and 2048 at T5..T8 (the earlier U transpose rows take fp8_free_ss bytes 4096..); above that the
    kernel runs without an order. (..u9 overran the transpose rows above 2048 at T5..T8: illegal address;
    rejected it on the host.) B1152 / B1280 / B2112: the copy's balanced partial groups. Every case leaves the same
    bytes as the step without a table and with a record table."""
    from flashinfer.gdp_conv_replay_kernels import gdp as gdp_module

    step = make_step(tokens, batch, 2, seed=60 + tokens, padding=True, short=True)
    perm = wt_module.build_work_table(**_meta(step), **_geo(step, "perm"))
    rec = wt_module.build_work_table(**_meta(step), **_geo(step, "rec"))
    ref, new, new_rec = fp8_bufs(step), fp8_bufs(step), fp8_bufs(step)
    out_ref = run8(step, ref, workspace(step), fused=False)
    out_new = run8(step, new, workspace(step), fused=False, work_table=perm)
    assert gdp_module.LAST_LAUNCH["work_table"] == "perm"
    out_rec = run8(step, new_rec, workspace(step), fused=False, work_table=rec)
    rows = _read_rows(step).cpu()
    for bufs, out in ((new, out_new), (new_rec, out_rec)):
        for name in ref:
            assert torch.equal(bits(ref[name]), bits(bufs[name])), name
        assert torch.equal(bits(out_ref)[rows], bits(out)[rows])
