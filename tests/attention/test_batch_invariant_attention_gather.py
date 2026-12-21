# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The gather body of the batch-invariant decode step (small pages of a paged pool, up to ``engine.GATHER_PAGE_MAX`` keys
per head dim) is a placement: with the body forced and with it excluded, the same batch gives the same bits (output and LSE), which are also
the bits of the ragged prefill rows of the same tokens, eagerly and under ``use_cuda_graph=True``. Every device test checks
the launched kernels by name, so a plan that fell back to the other body fails instead of comparing a body with itself."""

import os
import re

import pytest
import torch

import flashinfer
from flashinfer.attention.batch_invariant import engine

from . import test_batch_invariant_attention as base
from .test_batch_invariant_attention import (
    LSE,
    Problem,
    _GraphDecode,
    _prefix_tables,
    _record_kernel_names,
    _repack,
    _sink_only_lse,
    bits,
    needs_device,
    run_paged_prefill,
    run_ragged_prefill,
    sink_logits,
    workspace,
)

BF16 = torch.bfloat16
DIMS = (64, 128, 256)
PAGES = (1, 2, 4)


def _implemented(D, page):
    return page <= engine.GATHER_PAGE_MAX.get(D, 0)


# the (head dim, page size) pairs the gather body takes: the device tests follow the table, the device-free tests pin its use
SHAPES = [(D, page) for D in DIMS for page in PAGES if _implemented(D, page)]


# ------------------------------------------------------------------------------------------------------ helpers
def _is_gather(name: str) -> bool:
    return re.search(r"_ga(_|$)", name) is not None


def _paged_bodies(names, fixed):
    """The attention bodies among ``names`` that load a paged pool, of fixed launches or of eager ones."""
    return [
        n
        for n in names
        if not n.startswith("attn_fixup_")
        and "_rg" not in n
        and n.endswith("_cg") is fixed
    ]


def _same(got, want, what, kv=None):
    """Bit equality of two results (a tensor, or ``(out, lse)``), naming the first element that differs (and, given the
    KV length of every row, that row's)."""
    if isinstance(got, tuple):
        assert isinstance(want, tuple) and len(got) == len(want), what
        for g, w, member in zip(got, want, ("out", "lse"), strict=False):
            _same(g, w, f"{what} [{member}]", kv)
        return
    assert got.shape == want.shape and got.dtype == want.dtype, what
    if torch.equal(bits(got), bits(want)):
        return
    diff = (bits(got) != bits(want)).reshape(got.shape[0], -1)
    rows = diff.any(1).nonzero().flatten()
    row = int(rows[0])
    col = int(diff[row].nonzero()[0])
    g = float(got.reshape(got.shape[0], -1)[row, col])
    w = float(want.reshape(got.shape[0], -1)[row, col])
    err = torch.nan_to_num((got.float() - want.float()).abs(), nan=float("inf"))
    raise AssertionError(
        f"{what}: {rows.numel()} of {got.shape[0]} rows differ ({rows[:8].tolist()}), first row {row}"
        + (f" (kv {kv[row]})" if kv is not None else "")
        + f" element {col} "
        f"({g!r} vs {w!r}), max abs diff {float(err.max())}"
    )


class _Launches:
    """The kernel names the engine asks for, and the body they belong to."""

    def __init__(self, monkeypatch):
        self.names = _record_kernel_names(monkeypatch)
        self.seen = {}

    def expect(self, body, fixed=False):
        paged = _paged_bodies(self.names, fixed)
        assert paged, (body, self.names)
        wrong = [
            n
            for n in paged
            if not n.startswith("attn_swaps_")
            or _is_gather(n) is not (body == "gather")
        ]
        assert not wrong, (body, wrong)
        self.seen[body] = sorted(set(paged))

    def run(self, body, fn, *args, **kw):
        """``fn(*args, **kw)`` planned under ``engine.decode_body(body)``; its eager launches ran that body."""
        del self.names[:]
        with engine.decode_body(body):
            res = fn(*args, **kw)
        self.expect(body)
        return res

    def same(self, got, want, what, kv=None):
        try:
            _same(got, want, what, kv)
        except AssertionError as e:
            raise AssertionError(f"{e}; kernels {self.seen}") from None


@pytest.fixture
def launches(monkeypatch):
    return _Launches(monkeypatch)


@pytest.fixture
def graph(monkeypatch, launches):
    """Inside: wrappers plan the gather body, and the eager wrapper ``_GraphDecode.check`` compares with never does. After:
    the fixed launches ran the gather body and the eager ones the others, by name."""
    real = base._eager_decode

    def eager(*args, **kw):
        with engine.decode_body("swaps"):
            return real(*args, **kw)

    monkeypatch.setattr(base, "_eager_decode", eager)
    with engine.decode_body("gather"):
        yield launches
    launches.expect("gather", fixed=True)
    launches.expect("swaps")


EDGE_LENS = (1, 2, 5, 64, 127, 128, 129, 255, 257, 511, 512, 513, 640, 1023, 1025, 1537)
SHORT_LENS = (1, 2, 3, 31, 64, 127, 128, 129, 130, 200, 256, 257)


def _kv_lens(batch, seed, lead=()):
    """KV lengths on and around the 128-key tile and the 512-key chunk boundaries, ``lead`` first."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    pool = EDGE_LENS if batch < 16 else SHORT_LENS
    lens = [pool[int(i)] for i in torch.randint(0, len(pool), (batch,), generator=g)]
    lens[: len(lead)] = lead
    return lens


def _problem(kv_lens, Hq, Hkv, D, page, seed, q_len=1, run_len=0):
    """A decode step: ``q_len`` query tokens per request, the last tokens of its ``kv_lens`` keys."""
    return Problem(
        [q_len] * len(kv_lens), kv_lens, Hq, Hkv, D, page, seed=seed, run_len=run_len
    )


def _subset(pr, idx, run_len=0, seed=None):
    """Requests ``idx`` of ``pr``, in that order, in a fresh pool and page order (``seed``: of that page order)."""
    sub = Problem(
        [pr.q_lens[i] for i in idx],
        [pr.kv_lens[i] for i in idx],
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        seed=7,
    )
    q0, kv0 = pr.qo_indptr.tolist(), pr.kv_indptr_rag.tolist()
    sub.q = torch.cat([pr.q[q0[i] : q0[i + 1]] for i in idx]).contiguous()
    sub.k_rag = torch.cat([pr.k_rag[kv0[i] : kv0[i + 1]] for i in idx]).contiguous()
    sub.v_rag = torch.cat([pr.v_rag[kv0[i] : kv0[i + 1]] for i in idx]).contiguous()
    return _repack(sub, run_len, seed)


def _rows(pr, idx):
    q0 = pr.qo_indptr.tolist()
    return torch.cat([torch.arange(q0[i], q0[i + 1], device=pr.device) for i in idx])


def _decode_wrapper(pr, layout="NHD", window_left=-1, is_causal=None, mb=512):
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device, mb), layout, batch_invariant=True
    )
    w.plan(
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        window_left=window_left,
        q_data_type=BF16,
        kv_data_type=BF16,
        q_len_per_req=pr.q_lens[0],
        is_causal=is_causal,
    )
    return w


def _decode(pr, layout="NHD", window_left=-1, is_causal=None, **run_kw):
    """The decode wrapper on every query token of ``pr`` (``q_len_per_req`` tokens per request)."""
    w = _decode_wrapper(pr, layout, window_left, is_causal)
    return w.run(pr.q, pr.cache(layout), **run_kw)


@pytest.fixture
def two_units_per_sm(monkeypatch):
    """The rule with a unit threshold of two per SM, whatever value ships: both sides of the threshold exist."""
    monkeypatch.setattr(engine, "GATHER_MIN_UNITS_PER_SM", 2)


def _auto_min_batch(Hkv, device="cuda"):
    """The smallest batch of requests with keys the selection rule gives to the gather body."""
    units = engine.GATHER_MIN_UNITS_PER_SM * engine.device_sm_count(
        torch.device(device)
    )
    return -(-units // Hkv)


# ------------------------------------------------------------------------------------------------------ names and the rule
def test_gather_kernel_names():
    """The gather body is part of a Swaps kernel's name, in the place of the box placement it replaces; one name per
    (body, page, fixed launch, sinks, mask mode), and the names without it are unchanged."""
    from flashinfer.attention.batch_invariant.swaps import compile as swaps

    assert swaps.kernel_name(128, 2, 1, 8, gather=True) == "attn_swaps_d128_g2_p1_n8_ga"
    assert (
        swaps.kernel_name(64, 4, 4, 8, gather=True, fixed=True)
        == "attn_swaps_d64_g4_p4_n8_ga_cg"
    )
    assert (
        swaps.kernel_name(
            128,
            2,
            2,
            8,
            False,
            227 << 10,
            True,
            gather=True,
            mask_mode="non_causal",
            sinks=True,
        )
        == "attn_swaps_d128_g2_p2_n8_ga_c227_pdl_nc_sink"
    )
    assert (
        swaps.kernel_name(128, 1, 1, 8, gather=True, mask_mode="non_causal", fixed=True)
        == "attn_swaps_d128_g1_p1_n8_ga_nc_cg"
    )
    assert swaps.kernel_name(128, 2, 1, 8) == "attn_swaps_d128_g2_p1_n8_spr"
    assert (
        swaps.kernel_name(128, 2, 4, 8, gather=False) == "attn_swaps_d128_g2_p4_n8_sp"
    )
    flags = (False, True)
    names = {
        swaps.kernel_name(D, 2, p, 8, gather=ga, fixed=f, sinks=s, mask_mode=m)
        for D in DIMS
        for p in PAGES
        for ga in flags
        for f in flags
        for s in flags
        for m in ("causal", "non_causal")
    }
    assert len(names) == len(DIMS) * len(PAGES) * 16
    assert sum(_is_gather(n) for n in names) == len(names) // 2


@pytest.fixture
def no_override(monkeypatch):
    monkeypatch.setattr(engine, "_decode_body", None)
    monkeypatch.delenv(engine.DECODE_BODY_ENV, raising=False)


def test_decode_body_setting(no_override, monkeypatch):
    """The setting is ``"auto"`` unless the environment or an override says otherwise; an override wins over the
    environment, ``None`` hands the choice back to it, ``decode_body`` restores what it found, and anything but the three
    names raises."""
    assert engine.decode_body_mode() == "auto"
    for mode in engine.DECODE_BODIES:
        monkeypatch.setenv(engine.DECODE_BODY_ENV, mode)
        assert engine.decode_body_mode() == mode
    monkeypatch.setenv(engine.DECODE_BODY_ENV, "gather")
    assert engine.set_decode_body("swaps") is None
    assert engine.decode_body_mode() == "swaps"
    with engine.decode_body("auto"):
        assert engine.decode_body_mode() == "auto"
        with engine.decode_body(None):
            assert engine.decode_body_mode() == "gather"
        assert engine.decode_body_mode() == "auto"
    assert engine.decode_body_mode() == "swaps"
    with pytest.raises(RuntimeError, match="inside"), engine.decode_body("auto"):
        raise RuntimeError("inside")
    assert engine.decode_body_mode() == "swaps"
    with pytest.raises(ValueError, match="decode body"):
        engine.set_decode_body("boxes")
    assert engine.decode_body_mode() == "swaps"
    assert engine.set_decode_body(None) == "swaps"
    assert engine.decode_body_mode() == "gather"
    monkeypatch.setenv(engine.DECODE_BODY_ENV, "boxes")
    with pytest.raises(ValueError, match=engine.DECODE_BODY_ENV):
        engine.decode_body_mode()


def test_gather_selection_rule_is_a_function_of_the_geometry(
    no_override, two_units_per_sm
):
    """Where the gather body is implemented (a paged pool of pages of 1 and 2 keys at head dim 64 and of 1, 2 and 4 keys at
    head dims 128 and 256, units of at most 8 live rows on the Swaps path) and when the rule selects it there
    (``GATHER_MIN_UNITS_PER_SM`` fused units per SM); ``"gather"`` drops the unit threshold only, ``"swaps"`` never
    selects it."""
    from dataclasses import replace

    cfg = {D: engine.default_config(D=D) for D in DIMS}
    assert set(engine.GATHER_PAGE_MAX) <= set(DIMS) and SHAPES
    assert all(top in PAGES for top in engine.GATHER_PAGE_MAX.values())
    sm = 148
    need = engine.GATHER_MIN_UNITS_PER_SM * sm
    sel = engine.gather_body_selected

    def where(units):
        return dict(
            shapes=[
                (D, p)
                for D in DIMS
                for p in engine.PAGE_SIZES
                if sel(D, p, False, 2, units, sm, cfg[D])
            ],
            rows=[r for r in range(18) if sel(128, 1, False, r, units, sm, cfg[128])],
            ragged=sel(128, 1, True, 2, units, sm, cfg[128]),
            rep=sel(128, 1, False, 2, units, sm, replace(cfg[128], small="rep")),
        )

    assert engine.GATHER_PAGE_MAX == {64: 2, 128: 4, 256: 4}
    shapes = [(64, 1), (64, 2)] + [(D, p) for D in (128, 256) for p in (1, 2, 4)]
    assert shapes == SHAPES
    implemented = dict(shapes=shapes, rows=list(range(1, 9)), ragged=False, rep=False)
    nowhere = dict(shapes=[], rows=[], ragged=False, rep=False)
    assert where(need) == implemented and where(need - 1) == nowhere
    assert sel(64, 2, False, 8, 2 * need, 2 * sm, cfg[64])
    assert not sel(64, 2, False, 8, 2 * need - 1, 2 * sm, cfg[64])
    with engine.decode_body("gather"):
        assert where(1) == implemented and where(need) == implemented
    with engine.decode_body("swaps"):
        assert where(1) == nowhere and where(100 * need) == nowhere


def _host_plan(
    batch, D=128, page=1, Hq=16, Hkv=8, q_len=1, sm=148, null=0, empty=0, **kw
):
    """A decode-shaped plan made without a device: ``batch`` requests of 300 keys, the first ``null`` without keys and the
    next ``empty`` with one page that holds no key."""
    i32 = dict(dtype=torch.int32)
    kv_lens = [0] * (null + empty) + [300] * (batch - null - empty)
    pages = [-(-n // page) for n in kv_lens]
    pages[null : null + empty] = [1] * empty
    return engine.plan_attention(
        torch.arange(batch + 1, **i32) * q_len,
        torch.tensor([0] + pages, **i32).cumsum(0).to(torch.int32),
        torch.tensor(
            [
                n - (p - 1) * page if p else 0
                for n, p in zip(kv_lens, pages, strict=True)
            ],
            **i32,
        ),
        Hq,
        Hkv,
        D,
        page,
        -1,
        None,
        None,
        torch.device("cpu"),
        sm_count=sm,
        null_requests=bool(null + empty),
        **kw,
    )


def test_gather_plan_records_its_body(no_override, two_units_per_sm):
    """``plan_attention`` records the body the batch runs: under the rule the gather body from the unit threshold (KV heads
    x requests with keys), under ``"gather"`` wherever it is implemented, and the existing bodies everywhere else."""
    need = -(-engine.GATHER_MIN_UNITS_PER_SM * 148 // 8)
    assert _host_plan(need).body == "gather"
    assert _host_plan(need - 1).body == "swaps"
    assert _host_plan(need + 1, null=2).body == "swaps"
    assert _host_plan(need + 2, null=2).body == "gather"
    assert (
        _host_plan(3, sm=10).body == "gather" and _host_plan(2, sm=10).body == "swaps"
    )
    assert _host_plan(2 * need, Hq=8, Hkv=4).body == "gather"
    assert _host_plan(2 * need - 1, Hq=8, Hkv=4).body == "swaps"
    assert _host_plan(need, q_len=4).body == "gather"
    assert _host_plan(need, q_len=4, causal=False).body == "gather"
    wide = dict(
        page8=dict(page=8),
        page16=dict(page=16),
        rows16=dict(q_len=8),
        g16=dict(Hq=128),
        ragged=dict(ragged=True),
    )
    for mode in engine.DECODE_BODIES:
        with engine.decode_body(mode):
            assert _host_plan(1).body == ("gather" if mode == "gather" else "swaps")
            assert _host_plan(4 * need).body == (
                "swaps" if mode == "swaps" else "gather"
            )
            got = {k: _host_plan(4 * need, **kw).body for k, kw in wide.items()}
            for D in DIMS:
                for page in PAGES:
                    body = _host_plan(4 * need, D=D, page=page).body
                    taken = mode != "swaps" and _implemented(D, page)
                    assert body == ("gather" if taken else "swaps"), (mode, D, page)
            assert got == dict(
                page8="swaps",
                page16="swaps",
                rows16="row",
                g16="row",
                ragged="swaps",
            ), mode


def test_gather_requests_with_pages_and_no_keys_are_not_units(no_override, monkeypatch):
    """A request whose pages hold no key (a last-page length of zero) has no unit, like one without pages: it changes
    neither the body of the batch nor, under a unit threshold, the count the rule compares."""
    for live in (1, 3, 37, 40):
        for mode in engine.DECODE_BODIES:
            with engine.decode_body(mode):
                want = _host_plan(live).body
                assert _host_plan(live + 2, empty=2).body == want, (live, mode)
                assert _host_plan(live + 3, null=1, empty=2).body == want, (live, mode)
    monkeypatch.setattr(engine, "GATHER_MIN_UNITS_PER_SM", 2)
    need = -(-2 * 148 // 8)
    assert _host_plan(need + 1, empty=2).body == "swaps"
    assert _host_plan(need + 2, empty=2).body == "gather"
    assert _host_plan(need + 2, null=1, empty=2).body == "swaps"
    assert _host_plan(need + 3, null=1, empty=2).body == "gather"


# ------------------------------------------------------------------------------------------------------ eager
MATRIX = [
    shape
    for shape in [(D, 16, 8, page) for D, page in SHAPES]
    + [
        (128, 32, 8, 1),
        (128, 8, 8, 1),
        (128, 64, 8, 1),
        (128, 32, 8, 4),
        (128, 64, 8, 2),
        (64, 32, 8, 2),
        (64, 8, 8, 1),
        (64, 64, 8, 1),
        (64, 8, 8, 2),
        (256, 32, 8, 1),
        (256, 8, 8, 2),
        (256, 64, 8, 4),
    ]
    # odd numbers of KV heads: odd unit counts under odd batches
    + [(128, 6, 3, 1), (64, 10, 5, 2), (128, 2, 1, 4), (64, 5, 5, 1), (256, 6, 3, 2)]
    if _implemented(shape[0], shape[3])
]
# (batch, leading KV lengths): one request (one key, across a tile, several chunks), small and large batches, odd and even
BATCHES = (
    (1, (1,)),
    (1, (129,)),
    (1, (2100,)),
    (2, (513, 1)),
    (3, ()),
    (7, (5000,)),
    (16, (1025,)),
    (33, (513, 2049)),
    (64, ()),
    (149, (1025, 513)),
    (301, (640,)),
)


@needs_device
@pytest.mark.parametrize("D,Hq,Hkv,page", MATRIX)
def test_gather_decode_equals_the_other_bodies_and_ragged(D, Hq, Hkv, page, launches):
    """A decode step over a scattered pool, batches of 1 to 301 requests whose KV lengths sit on and around the tile and
    chunk boundaries: the gather body, the bodies without it and the ragged prefill of the same tokens agree on every
    output and LSE bit."""
    for i, (batch, lead) in enumerate(BATCHES):
        pr = _problem(_kv_lens(batch, i, lead), Hq, Hkv, D, page, seed=100 + i)
        what = f"batch {batch}, kv {pr.kv_lens[:8]}"
        new = launches.run("gather", _decode, pr, **LSE)
        old = launches.run("swaps", _decode, pr, **LSE)
        launches.same(new, old, f"swaps, {what}", pr.kv_lens)
        rag = run_ragged_prefill(pr, run_kw=LSE)
        launches.same(new, rag, f"ragged, {what}", pr.kv_lens)


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
@pytest.mark.parametrize("run_len", [3, 40, 100000])
def test_gather_pools_of_consecutive_runs(D, page, run_len, launches):
    """Page indices in runs of consecutive pool pages (short runs, long runs, one run per pool), in both pool layouts: the
    bits of the bodies without the gather, of the same keys behind a scattered page table and of the ragged prefill."""
    pr = _problem(_kv_lens(37, 5, (2100, 1, 513)), 16, 8, D, page, 51, run_len=run_len)
    rag = run_ragged_prefill(pr, run_kw=LSE)
    for layout in ("NHD", "HND"):
        new = launches.run("gather", _decode, pr, layout, **LSE)
        launches.same(new, launches.run("swaps", _decode, pr, layout, **LSE), layout)
        launches.same(new, rag, f"ragged, {layout}")
    scattered = _repack(pr)
    launches.same(launches.run("gather", _decode, scattered, **LSE), rag, "scattered")


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
def test_gather_batch_permutation_subbatch_and_alone(D, page, launches):
    """On the gather body a request's step has the bits of its prefill row (paged and ragged) and keeps them when the batch
    is permuted, cut to a sub-batch, reduced to the request alone or filled with other requests, each time in another
    pool and page order."""
    kv = [700, 1, 129, 2100, 512, 33, 127, 1300, 513, 128, 5, 257, 1024, 64, 2, 1537]
    pr = _problem(kv, 16, 8, D, page, seed=61)
    full = launches.run("gather", _decode, pr)
    launches.same(full, run_ragged_prefill(pr), "ragged prefill")
    launches.same(full, run_paged_prefill(pr), "paged prefill")
    launches.same(full, launches.run("gather", _decode, pr, "HND"), "HND")
    g = torch.Generator(device="cpu").manual_seed(3)
    perm = torch.randperm(len(kv), generator=g).tolist()
    for idx in (perm, perm[:7], [3, 0], [1], [3], [8], [15]):
        got = launches.run("gather", _decode, _subset(pr, idx))
        launches.same(
            got, full[_rows(pr, idx)], f"requests {idx}", [kv[i] for i in idx]
        )
    # the requests among others: a larger batch around them
    others = _problem(_kv_lens(41, 9, (3000,)), 16, 8, D, page, seed=62)
    both = Problem([1] * 57, kv + others.kv_lens, 16, 8, D, page, seed=63)
    both.q = torch.cat([pr.q, others.q]).contiguous()
    both.k_rag = torch.cat([pr.k_rag, others.k_rag]).contiguous()
    both.v_rag = torch.cat([pr.v_rag, others.v_rag]).contiguous()
    mixed = perm + list(range(16, 57))
    mixed = mixed[5:] + mixed[:5]
    got = launches.run("gather", _decode, _subset(both, mixed))
    want = torch.cat([full, launches.run("gather", _decode, others)])
    order = torch.tensor(mixed, device=pr.device)
    launches.same(got, want[order], "among others", [both.kv_lens[i] for i in mixed])
    old = launches.run("swaps", _decode, _subset(both, mixed))
    launches.same(got, old, "among others, swaps", [both.kv_lens[i] for i in mixed])


RACE_LENS = (200, 31, 129, 64, 257, 5, 130, 1, 256, 127, 384, 2, 128, 63, 513, 3)


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
def test_gather_repeated_launches_of_many_short_units(D, page, launches):
    """Requests of one to four tiles next to longer ones, so a CTA walks many units and its gather warps cross many unit
    boundaries: 100 requests launched 150 times, then 257 requests in three pools launched 40 times each, and every launch
    gives the bits of the bodies without the gather (a load that is not ordered against the previous unit's shows here
    as one wrong row in some launches)."""
    cases = [
        (_problem([RACE_LENS[i % 16] for i in range(100)], 16, 8, D, page, 66), 150)
    ]
    pr = _problem(_kv_lens(257, 21, (2100, 1, 513, 3000, 2)), 16, 8, D, page, seed=65)
    cases += [(pool, 40) for pool in (pr, _repack(pr), _repack(pr, 40))]
    ref = {}
    for n, (pool, repeats) in enumerate(cases):
        if len(pool.kv_lens) not in ref:
            ref[len(pool.kv_lens)] = launches.run("swaps", _decode, pool, **LSE)
        del launches.names[:]
        with engine.decode_body("gather"):
            w = _decode_wrapper(pool)
        for i in range(repeats):
            got = w.run(pool.q, pool.cache("NHD"), **LSE)
            want = ref[len(pool.kv_lens)]
            launches.same(got, want, f"pool {n}, launch {i}", pool.kv_lens)
        launches.expect("gather")


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
def test_gather_sm_count_does_not_change_bits(D, page, launches, monkeypatch):
    """The planner's unit kinds and the launch grid of the gather body follow the SM count (two CTAs per SM); neither
    reaches the bits: odd and even grids, fewer CTAs than units and more."""
    pr = _problem(_kv_lens(45, 8, (2100, 1, 513, 3000)), 10, 5, D, page, seed=64)
    ref = launches.run("swaps", _decode, pr, **LSE)
    for sm in (1, 2, 3, 7, 37, 148, 1000):
        monkeypatch.setattr(engine, "_device_sm_count", lambda device, sm=sm: sm)
        launches.same(launches.run("gather", _decode, pr, **LSE), ref, f"{sm} SMs")


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
def test_gather_lse(D, page, launches):
    """The LSE member on the gather body: the bits of the bodies without it and of the ragged prefill, written in place
    into a caller's buffer, with the output bits of the run without the LSE; the prefill's base-e and ``(heads, rows)``
    forms are the declared multiply and the transposed copy of the decode step's base-2 bits."""
    from flashinfer.attention.batch_invariant.spec import LN2

    pr = _problem(_kv_lens(21, 2, (1, 2100, 513, 128)), 32, 8, D, page, seed=71)
    out, lse = launches.run("gather", _decode, pr, **LSE)
    launches.same((out, lse), launches.run("swaps", _decode, pr, **LSE), "swaps")
    launches.same(out, launches.run("gather", _decode, pr), "without the LSE")
    buf = torch.full_like(lse, float("nan"))
    res = launches.run("gather", _decode, pr, lse=buf, **LSE)
    assert res[1] is buf
    launches.same(buf, lse, "caller's buffer")
    launches.same((out, lse), run_ragged_prefill(pr, run_kw=LSE), "ragged, base 2")
    _, ln = run_ragged_prefill(pr, run_kw=dict(LSE, lse_base="ln"))
    ln2 = torch.tensor(LN2, dtype=torch.float32)
    assert torch.equal(bits(lse.cpu() * ln2), bits(ln.cpu()))
    _, hn = run_paged_prefill(pr, run_kw=dict(LSE, lse_layout="HN"))
    assert torch.equal(bits(hn), bits(lse.t().contiguous()))


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
def test_gather_sinks(D, page, launches):
    """The sink member on the gather body: output and LSE bits of the bodies without it and of the ragged prefill under
    the same sinks, read in place; without sinks the bits are another member's."""
    pr = _problem(_kv_lens(21, 4, (1, 2100, 513, 128)), 32, 8, D, page, seed=72)
    sinks = sink_logits(pr, seed=2)
    new = launches.run("gather", _decode, pr, sinks=sinks, **LSE)
    assert all("_sink" in n for n in launches.seen["gather"])
    launches.same(new, launches.run("swaps", _decode, pr, sinks=sinks, **LSE), "swaps")
    launches.same(new, run_ragged_prefill(pr, run_kw=LSE, sinks=sinks), "ragged")
    plain = launches.run("gather", _decode, pr, **LSE)
    assert not torch.equal(bits(plain[0]), bits(new[0]))
    sinks.add_(1.5)
    moved = launches.run("gather", _decode, pr, sinks=sinks, **LSE)
    launches.same(
        moved, launches.run("swaps", _decode, pr, sinks=sinks, **LSE), "moved sinks"
    )
    assert not torch.equal(bits(moved[1]), bits(new[1]))


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
@pytest.mark.parametrize("window_left", [0, 1, 100, 127, 128, 600])
def test_gather_sliding_window(D, page, window_left, launches):
    """A sliding window: the first key of a request's range is anywhere in a page run and a tile."""
    pr = _problem(_kv_lens(19, 6, (1, 2100, 513, 128, 601)), 16, 8, D, page, seed=73)
    new = launches.run("gather", _decode, pr, window_left=window_left, **LSE)
    old = launches.run("swaps", _decode, pr, window_left=window_left, **LSE)
    launches.same(new, old, "swaps")
    rag = run_ragged_prefill(pr, window_left=window_left, run_kw=LSE)
    launches.same(new, rag, "ragged")


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
def test_gather_sliding_window_ignores_nan_pages_before_the_window(D, page, launches):
    """NaN K and V in every page before a request's window (flashinfer#10195): the window-start tile reads keys before the window,
    and their V rows are zeroed on the gather body and on the box path, so output and LSE keep the bits of the clean cache."""
    kv = [1000, 1201, 2000, 601, 129, 5000]
    pr = _problem(kv, 16, 8, D, page, seed=81)
    for window_left in (127, 600):
        lo = [max(0, n - 1 - window_left) for n in kv]
        # a NaN page between the window-start tile's first key and the window's first key, in most requests
        assert sum(x // page * page > x // 128 * 128 for x in lo) >= 4
        bad = base._nan_before(pr, lo)
        for body in ("gather", "swaps"):
            want = launches.run(body, _decode, pr, window_left=window_left, **LSE)
            got = launches.run(body, _decode, bad, window_left=window_left, **LSE)
            launches.same(got, want, f"{body}, window {window_left}", kv)


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
@pytest.mark.parametrize("with_sinks", [False, True], ids=["plain", "sinks"])
def test_gather_requests_without_keys(D, page, with_sinks, launches):
    """Requests without keys in a batch on the gather body: zeros and an LSE of ``-inf`` (with sinks: of the sink alone),
    as on the other bodies, and the requests with keys keep the bits of the batch without the others."""
    kv = [300, 0, 129, 2049, 0, 1, 0, 513, 64, 0, 0]
    pr = _problem(kv, 16, 8, D, page, seed=74)
    kw = dict(LSE, sinks=sink_logits(pr, seed=4)) if with_sinks else LSE
    out, lse = launches.run("gather", _decode, pr, **kw)
    launches.same((out, lse), launches.run("swaps", _decode, pr, **kw), "swaps")
    live = [i for i, n in enumerate(kv) if n]
    rows = _rows(pr, live)
    alone = launches.run("gather", _decode, _subset(pr, live), **kw)
    launches.same((out[rows], lse[rows]), alone, "the requests with keys")
    null = _rows(pr, [i for i, n in enumerate(kv) if not n])
    assert not bits(out[null]).any()
    if with_sinks:
        want = _sink_only_lse(kw["sinks"]).expand_as(lse)[null]
        assert torch.equal(bits(lse[null]), bits(want))
    else:
        assert bool((lse[null] == float("-inf")).all())


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
@pytest.mark.parametrize(
    "Hq,q_len", [(16, 2), (16, 4), (8, 8), (8, 3), (32, 2)], ids=lambda v: str(v)
)
@pytest.mark.parametrize("is_causal", [None, False], ids=["causal", "noncausal"])
def test_gather_multi_token_decode(D, page, Hq, q_len, is_causal, launches):
    """Several query tokens per request with at most 8 live rows per unit, under both mask modes: the gather body gives the
    bits of the bodies without it and of the ragged prefill rows."""
    kv = [700, q_len, 129, 2100, 512, 33, 513, 128, 1024, 257, 1537]
    pr = _problem(kv, Hq, 8, D, page, seed=75, q_len=q_len)
    new = launches.run("gather", _decode, pr, is_causal=is_causal, **LSE)
    if is_causal is False:
        assert all("_nc" in n for n in launches.seen["gather"])
    old = launches.run("swaps", _decode, pr, is_causal=is_causal, **LSE)
    launches.same(new, old, "swaps")
    rag = run_ragged_prefill(pr, causal=is_causal is None, run_kw=LSE)
    launches.same(new, rag, "ragged")


NOT_IMPLEMENTED = [
    # (D, Hq, Hkv, page, q_len): pages and unit widths the gather body does not take
    (128, 16, 8, 8, 1),
    (64, 16, 8, 16, 1),
    (256, 16, 8, 8, 2),
    (128, 16, 8, 1, 8),
    (64, 32, 2, 2, 1),
    (128, 32, 8, 4, 3),
] + [(D, 16, 8, page, 1) for D in DIMS for page in PAGES if not _implemented(D, page)]


@needs_device
@pytest.mark.parametrize("D,Hq,Hkv,page,q_len", NOT_IMPLEMENTED)
@pytest.mark.parametrize("is_causal", [None, False], ids=["causal", "noncausal"])
def test_gather_forced_where_it_is_not_implemented_keeps_the_body(
    D, Hq, Hkv, page, q_len, is_causal, monkeypatch
):
    """Asking for the gather body where it is not implemented (pages beyond the head dim's ``GATHER_PAGE_MAX``, units of
    more than 8 live rows) plans what the other settings plan: the same kernels by name, the same bits, eagerly and as a fixed launch."""
    names = _record_kernel_names(monkeypatch)
    batch = 40
    kv = [max(n, q_len) for n in _kv_lens(batch, 11, (2100, 513, 64))]
    pr = _problem(kv, Hq, Hkv, D, page, 76, q_len)
    seen = {}
    for body in ("swaps", "gather", "auto"):
        del names[:]
        with engine.decode_body(body):
            w = _decode_wrapper(pr, is_causal=is_causal)
            out = w.run(pr.q, pr.cache("NHD"), **LSE)
            gd = _GraphDecode(pr, q_len, lse=True)
            gd.is_causal = is_causal
            gd.check(pr.kv_lens, run_kw=LSE)
        seen[body] = (list(names), w._batch_invariant._planned.body)
        assert not any(_is_gather(n) for n in names), (body, names)
        assert seen[body] == seen["swaps"], body
        assert w._batch_invariant._planned.body in ("swaps", "row")
        assert gd.w._batch_invariant._fixed.body == w._batch_invariant._planned.body
        _same(out, seen.setdefault("out", out), body)


@needs_device
@pytest.mark.parametrize("D,Hkv", [(128, 8), (64, 8), (128, 3)])
@pytest.mark.parametrize("page", [1, 2])
def test_gather_selection_rule(D, Hkv, page, monkeypatch, two_units_per_sm):
    """Under the rule the gather body takes a paged decode batch from ``GATHER_MIN_UNITS_PER_SM`` fused units per SM
    (KV heads x requests with keys) and the existing body below; ``"gather"`` and ``"swaps"`` override it either way; the
    bits are the same on both sides of the threshold."""
    names = _record_kernel_names(monkeypatch)
    need = _auto_min_batch(Hkv)
    assert need >= 2
    pr = _problem(_kv_lens(need + 1, 12, (513, 2100)), 2 * Hkv, Hkv, D, page, seed=77)
    ref = run_ragged_prefill(pr, run_kw=LSE)

    def run(body, idx):
        sub = _subset(pr, idx) if idx is not None else pr
        del names[:]
        with engine.decode_body(body):
            w = _decode_wrapper(sub)
            res = w.run(sub.q, sub.cache("NHD"), **LSE)
        rows = slice(None) if idx is None else _rows(pr, idx)
        _same(res, (ref[0][rows], ref[1][rows]), f"{body}, batch {len(sub.kv_lens)}")
        (name,) = set(_paged_bodies(names, False))
        assert _is_gather(name) is (w._batch_invariant._planned.body == "gather")
        return w._batch_invariant._planned.body

    below, at = list(range(need - 1)), list(range(need))
    assert run("auto", below) == "swaps"
    assert run("auto", at) == "gather"
    assert run("auto", None) == "gather"
    assert run("gather", below) == "gather"
    assert run("gather", [0]) == "gather"
    assert run("swaps", at) == "swaps"
    # requests without keys are not units of an eager plan
    kv = list(pr.kv_lens[:need])
    kv[1] = 0
    null = _problem(kv, 2 * Hkv, Hkv, D, page, seed=78)
    del names[:]
    with engine.decode_body("auto"):
        w = _decode_wrapper(null)
        w.run(null.q, null.cache("NHD"))
    assert w._batch_invariant._planned.body == "swaps"
    assert not any(_is_gather(n) for n in names)


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
def test_gather_paged_prefill_of_narrow_units(D, page, launches):
    """The paged prefill wrapper plans the same units for a batch of at most 8 live rows per unit (a decode step sent as a
    prefill), so the setting reaches it as well: the bits of the ragged prefill on either body."""
    kv = [max(n, 3) for n in _kv_lens(23, 13, (2100, 3, 513))]
    pr = _problem(kv, 16, 8, D, page, seed=80, q_len=3)
    rag = run_ragged_prefill(pr, run_kw=LSE)
    for body in ("gather", "swaps"):
        got = launches.run(body, run_paged_prefill, pr, run_kw=LSE)
        launches.same(got, rag, body)


@needs_device
def test_gather_selection_is_frozen_by_a_graph_wrapper(monkeypatch, two_units_per_sm):
    """A ``use_cuda_graph=True`` wrapper takes its body at the first plan, by the captured batch (KV heads x slots, whatever
    keys the slots hold), and keeps it: later plans under another setting replay the same launch."""
    names = _record_kernel_names(monkeypatch)
    need = _auto_min_batch(8)
    pr = _problem([600] * (need + 2), 16, 8, 128, 1, seed=79)
    g = torch.Generator(device="cpu").manual_seed(1)
    for first, batch, body in (
        ("auto", need, "gather"),
        ("auto", need - 1, "swaps"),
        ("gather", 2, "gather"),
        ("swaps", need + 2, "swaps"),
    ):
        del names[:]
        with engine.decode_body(first):
            gd = _GraphDecode(pr, 1, lse=True, batch=batch)
            # slots without keys count: the launch is sized for the batch
            gd.check([0] * (batch - 1) + [5], run_kw=LSE)
        fixed = gd.w._batch_invariant._fixed
        assert fixed.body == body, (first, batch)
        for later in ("gather", "swaps", "auto"):
            with engine.decode_body(later):
                for how in ("plan", "fast", "partial"):
                    kv_lens = [
                        int(x) for x in torch.randint(0, 601, (batch,), generator=g)
                    ]
                    gd.check(kv_lens, how, run_kw=LSE)
                    assert gd.w._batch_invariant._fixed is fixed and fixed.body == body
        launched = _paged_bodies(names, True)
        assert launched and all(_is_gather(n) is (body == "gather") for n in launched)


# ------------------------------------------------------------------------------------------------------ CUDA graphs
GRAPH_MATRIX = [(D, 16, 8, page, D == 128) for D, page in SHAPES] + [
    (128, 32, 8, 1, False),
    (128, 8, 8, 1, True),
    (128, 64, 8, 1, False),
    (64, 64, 8, 2, True),
    (64, 10, 5, 2, True),
]


@needs_device
@pytest.mark.parametrize("D,Hq,Hkv,page,lse", GRAPH_MATRIX)
def test_gather_cuda_graph_replan_equals_eager_swaps(D, Hq, Hkv, page, lse, graph):
    """``use_cuda_graph=True`` on the gather body: one capture, then replans with changing KV lengths (``plan``,
    ``fast_decode_plan``, the ``begin_forward`` partial) each followed by a replay give the bits of an eager wrapper
    without the gather body, output and LSE."""
    pr = _problem([5120] * 3, Hq, Hkv, D, page, seed=11)
    gd = _GraphDecode(pr, 1, lse=lse)
    kw = dict(run_kw=LSE) if lse else {}
    fixed = None
    for kv_lens, how in base.GRAPH_STEPS:
        gd.check(kv_lens, how, **kw)
        assert fixed is None or gd.w._batch_invariant._fixed is fixed
        fixed = gd.w._batch_invariant._fixed
    assert gd.w.is_cuda_graph_enabled and fixed.body == "gather"


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
@pytest.mark.parametrize("batch", [16, 149, 256])
def test_gather_cuda_graph_batches(D, page, batch, graph):
    """Captured batches of 16 to 256 slots: every slot's KV length changes at every replan, slots idle at one key or
    without keys."""
    pr = _problem([700] * batch, 16, 8, D, page, seed=12)
    gd = _GraphDecode(pr, 1, lse=True)
    g = torch.Generator(device="cpu").manual_seed(batch)
    for step, how in enumerate(("plan", "fast", "partial", "fast", "plan")):
        kv_lens = [int(x) for x in torch.randint(1, 701, (batch,), generator=g)]
        if step == 2:
            kv_lens[batch // 3 :] = [1] * (batch - batch // 3)
        if step == 3:
            kv_lens[1::2] = [0] * (batch // 2)
        gd.check(kv_lens, how, run_kw=LSE)
        first = (gd.out.clone(), gd.lse.clone())
        for i in range(20):
            gd.replay()
            _same((gd.out, gd.lse), first, f"replay {i}", kv_lens)


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
def test_gather_cuda_graph_decode_loop_token_by_token(D, page, graph):
    """A decode loop on one captured graph of the gather body: every step grows every request by one key, across the
    128-key tile and the 512-key chunk boundaries one token at a time, replans and replays; every step's output and LSE
    equal an eager wrapper's without the gather body."""
    pr = _problem([1000] * 5, 16, 8, D, page, seed=31)
    gd = _GraphDecode(pr, 1, lse=True)
    start = [1, 60, 300, 126, 509]
    gd.check(start, run_kw=LSE)
    cache = pr.cache("NHD")
    eager = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    kw = dict(q_data_type=BF16, kv_data_type=BF16)
    for step in range(1, 481):
        kv_lens = [L + step for L in start]
        gd.plan(kv_lens, "fast" if step % 2 else "plan")
        gd.graph.replay()
        with engine.decode_body("swaps"):
            eager.plan(*_prefix_tables(pr, kv_lens), 16, 8, D, page, **kw)
            ref = eager.run(gd.q, cache, **LSE)
        _same((gd.out, gd.lse), ref, f"step {step}, kv {kv_lens}")


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
def test_gather_cuda_graph_bucket_churn(D, page, graph):
    """The slots of a captured batch change hands: a finished request's slot goes to a new short one, and slots without a
    request idle at one key."""
    pr = _problem([900, 300, 2000, 40, 600, 1500], 16, 8, D, page, seed=32)
    gd = _GraphDecode(pr, 1, lse=True, batch=4)
    for reqs, kv_lens, how in (
        ([0, 1, 2, 3], [500, 200, 1500, 39], "plan"),
        ([0, 1, 2, 3], [501, 201, 1501, 40], "fast"),
        ([0, 1, 2, 4], [502, 202, 1502, 1], "fast"),
        ([0, 1, 2, 4], [503, 203, 1503, 2], "partial"),
        ([0, 5, 2, 4], [504, 7, 1504, 3], "fast"),
        ([0, 5, 0, 4], [505, 8, 1, 4], "fast"),
        ([5, 5, 0, 0], [9, 1, 1, 1], "plan"),
        ([1, 3, 5, 4], [300, 40, 1500, 600], "fast"),
    ):
        gd.check(kv_lens, how, run_kw=LSE, reqs=reqs)


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
def test_gather_cuda_graph_lse_sinks_window_and_null_requests(D, page, graph):
    """The sink member, a sliding window and requests without keys on a captured gather launch: the sinks are read in
    place at every replay, a null request's rows are zeros and the LSE of the sink alone."""
    pr = _problem([5120] * 3, 32, 8, D, page, seed=15)
    first, second = sink_logits(pr, seed=3), sink_logits(pr, seed=4)
    sinks = first.clone()
    for window_left in (-1, 300):
        gd = _GraphDecode(pr, 1, window_left=window_left, lse=True, sinks=sinks)
        for kv_lens, how, values in (
            ([300, 40, 129], "plan", first),
            ([3000, 1500, 700], "fast", first),
            ([3000, 1500, 700], "fast", second),
            ([513, 0, 64], "partial", second),
            ([0, 0, 0], "fast", second),
            ([5120, 5120, 5120], "fast", first),
        ):
            sinks.copy_(values)
            gd.check(kv_lens, how, run_kw=dict(LSE, sinks=values))
        assert gd.w._batch_invariant._fixed.body == "gather"


@needs_device
@pytest.mark.parametrize("D,page", SHAPES)
@pytest.mark.parametrize("is_causal", [None, False], ids=["causal", "noncausal"])
def test_gather_cuda_graph_multi_token_decode(D, page, is_causal, graph):
    """Four query tokens per request on a captured gather launch, under both mask modes, with requests without keys and
    (non-causal) requests of fewer keys than query tokens."""
    pr = _problem([3000] * 4, 16, 8, D, page, seed=81)
    gd = _GraphDecode(pr, 4, lse=True)
    gd.is_causal = is_causal
    short = [2, 1, 3000, 0] if is_causal is False else [4, 5, 3000, 0]
    for kv_lens, how in (
        ([300, 40, 129, 2100], "plan"),
        ([3000, 1500, 700, 5], "fast"),
        ([513, 0, 64, 2049], "partial"),
        (short, "fast"),
        ([1024, 512, 2600, 77], "plan"),
        ([0, 0, 0, 0], "fast"),
    ):
        gd.check(kv_lens, how, run_kw=LSE)
    assert gd.w._batch_invariant._fixed.body == "gather"
    if is_causal is False:
        assert all("_nc" in n for n in graph.names)


@needs_device
@pytest.mark.parametrize("page", PAGES)
def test_gather_cuda_graph_wrappers_share_one_workspace(page, launches):
    """Wrappers of several batch buckets on one float workspace, on the gather body and without it, each captured once
    then replanned and replayed in an interleaved order: every replay equals an eager wrapper without the gather body."""
    dev = torch.device("cuda")
    ws = workspace(dev)
    wrappers = []
    for i, (batch, body) in enumerate(
        ((1, "gather"), (2, "swaps"), (2, "gather"), (5, "gather"), (40, "gather"))
    ):
        pr = _problem([3000] * batch, 16, 8, 128, page, seed=40 + i)
        with engine.decode_body(body):
            gd = _GraphDecode(pr, 1, ws=ws)
            gd.plan([40 + 70 * b for b in range(batch)])
            gd.replay()
        assert gd.w._batch_invariant._fixed.body == body
        wrappers.append(gd)
    assert len({gd.w._batch_invariant._fixed.ws.data_ptr() for gd in wrappers}) == 1
    fixed = _paged_bodies(launches.names, True)
    assert {_is_gather(n) for n in fixed} == {False, True}, fixed
    g = torch.Generator(device="cpu").manual_seed(13)
    pending = []
    for step in range(30):
        gd = wrappers[int(torch.randint(0, len(wrappers), (1,), generator=g))]
        batch = len(gd.pr.kv_lens)
        kv_lens = [int(x) for x in torch.randint(1, 3000, (batch,), generator=g)]
        gd.plan(kv_lens, ("fast", "plan", "partial")[step % 3])
        if step % 4 == 3:
            continue
        gd.graph.replay()
        pending.append((gd, kv_lens, gd.out.clone()))
    torch.cuda.synchronize()
    for gd, kv_lens, out in pending:
        _, ref = launches.run("swaps", base._eager_decode, gd.pr, gd.q, kv_lens, 1)
        _same(out, ref, f"batch {len(kv_lens)}, kv {kv_lens[:5]}")


# ------------------------------------------------------------------------------------------------------ stress
# Off by default: FLASHINFER_BI_STRESS=<n> runs n randomised cases (seeds FLASHINFER_BI_STRESS_SEED .. + n - 1) on the body
# named by FLASHINFER_BI_STRESS_BODY ("gather", or "swaps" for the box placements of the same shapes).
STRESS = int(os.environ.get("FLASHINFER_BI_STRESS", "0") or 0)
STRESS_SEED = int(os.environ.get("FLASHINFER_BI_STRESS_SEED", "0") or 0)
STRESS_BODY = os.environ.get("FLASHINFER_BI_STRESS_BODY", "gather")
STRESS_LENS = (
    1,
    1,
    1,
    2,
    3,
    5,
    31,
    31,
    64,
    64,
    127,
    128,
    129,
    130,
    256,
    257,
    511,
    512,
    513,
)
STRESS_HEADS = ((16, 8), (16, 8), (32, 8), (8, 8), (64, 8), (6, 3), (10, 5), (2, 1))


def _stress_case(seed):
    """A random decode step: shape, mask mode, batch, KV lengths (mostly short and on the tile and chunk boundaries, some
    of several chunks), pool order and whether it runs eagerly or on a captured graph."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def pick(xs):
        return xs[int(torch.randint(0, len(xs), (1,), generator=g))]

    D, page, (Hq, Hkv) = pick(DIMS), pick(PAGES), pick(STRESS_HEADS)
    q_len = pick((1, 1, 1, 2, 4))
    if Hq // Hkv * q_len > 8 and pick((0, 0, 0, 1)) == 0:
        q_len = 1  # most cases stay on units of at most 8 live rows
    batch = pick((1, 2, 3, 5, 8, 16, 24, 37, 64, 100, 150, 257))
    kv_lens = []
    for _ in range(batch):
        kind = pick("ssssssssssssssssuuul")
        if kind == "s" or batch > 64 and kind == "u":
            n = pick(STRESS_LENS)
        elif kind == "u":
            n = int(torch.randint(1, 2600, (1,), generator=g))
        else:
            n = int(torch.randint(1025, 5200, (1,), generator=g))
        kv_lens.append(max(n, q_len))
    return dict(
        D=D,
        page=page,
        Hq=Hq,
        Hkv=Hkv,
        q_len=q_len,
        is_causal=None if q_len == 1 else pick((None, False)),
        kv_lens=kv_lens,
        run_len=pick((0, 0, 3, 40, 100000)),
        layout=pick(("NHD", "HND")),
        graph=pick((False, False, True)),
        g=g,
    )


@needs_device
@pytest.mark.skipif(not STRESS, reason="set FLASHINFER_BI_STRESS=<n> to run n cases")
@pytest.mark.parametrize("seed", range(STRESS_SEED, STRESS_SEED + STRESS))
def test_gather_stress(seed, monkeypatch):
    """Random batches on the body under stress: the bits of the ragged prefill and of the Swaps body, kept when the batch
    is permuted, cut to a sub-batch or to single requests in other pools and when the launch is repeated; on a captured
    graph, random replans and repeated replays against an eager wrapper of the Swaps body."""
    c = _stress_case(seed)
    g, kv, q_len, causal = c["g"], c["kv_lens"], c["q_len"], c["is_causal"]
    shape = {k: c[k] for k in ("D", "Hq", "Hkv", "page")}
    names = _record_kernel_names(monkeypatch)
    real = base._eager_decode

    def eager(*args, **kw):
        with engine.decode_body("swaps"):
            return real(*args, **kw)

    monkeypatch.setattr(base, "_eager_decode", eager)
    taken = (
        STRESS_BODY == "gather"
        and _implemented(c["D"], c["page"])
        and c["Hq"] // c["Hkv"] * q_len <= 8
    )
    what = (
        f"FLASHINFER_BI_STRESS=1 FLASHINFER_BI_STRESS_SEED={seed} FLASHINFER_BI_STRESS_BODY={STRESS_BODY}: "
        f"{shape}, q_len {q_len}, causal {causal is None}, batch {len(kv)}, run_len {c['run_len']}, "
        f"{c['layout']}, {'graph' if c['graph'] else 'eager'}"
    )

    def check(got, want, step, lens):
        try:
            _same(got, want, step, [n for n in lens for _ in range(q_len)])
        except AssertionError as e:
            launched = sorted(
                set(_paged_bodies(names, True) + _paged_bodies(names, False))
            )
            raise AssertionError(
                f"{what}: {e}; kv {lens}; kernels {launched}"
            ) from None

    launched = []

    def decode(pr):
        seen = len(names)
        with engine.decode_body(STRESS_BODY):
            res = _decode(pr, c["layout"], is_causal=causal, **LSE)
        launched.extend(_paged_bodies(names[seen:], False))
        return res

    pr = _problem(kv, seed=seed, q_len=q_len, run_len=c["run_len"], **shape)
    if not c["graph"]:
        full = decode(pr)
        check(
            full,
            run_ragged_prefill(pr, causal=causal is None, run_kw=LSE),
            "ragged",
            kv,
        )
        with engine.decode_body("swaps"):
            check(full, _decode(pr, c["layout"], is_causal=causal, **LSE), "swaps", kv)
        perm = torch.randperm(len(kv), generator=g).tolist()
        cut = 1 + int(torch.randint(0, len(kv), (1,), generator=g))
        for idx, run_len in (
            (perm, 0),
            (perm[:cut], 40),
            (perm[:1], 0),
            (perm[-1:], 3),
        ):
            rows = _rows(pr, idx)
            # the page order of the cut is the stress seed's too: the printed command rebuilds the same pools
            repack = int(torch.randint(0, 1 << 30, (1,), generator=g))
            got = decode(_subset(pr, idx, run_len, repack))
            check(
                got,
                (full[0][rows], full[1][rows]),
                f"requests {idx[:6]} (page order seed {repack})",
                [kv[i] for i in idx],
            )
        for i in range(8):
            check(decode(pr), full, f"launch {i}", kv)
    else:
        with engine.decode_body(STRESS_BODY):
            gd = _GraphDecode(pr, q_len, lse=True)
            gd.is_causal = causal
            for step in range(6):
                lens = [
                    0
                    if int(torch.randint(0, 10, (1,), generator=g)) == 0
                    else int(torch.randint(q_len, n + 1, (1,), generator=g))
                    for n in kv
                ]
                how = ("plan", "fast", "partial")[step % 3]
                try:
                    gd.check(lens if step else kv, how, run_kw=LSE)
                except AssertionError as e:
                    raise AssertionError(f"{what}: step {step} ({how}): {e}") from None
                first = (gd.out.clone(), gd.lse.clone())
                for i in range(4):
                    gd.replay()
                    check(
                        (gd.out, gd.lse),
                        first,
                        f"step {step}, replay {i}",
                        lens if step else kv,
                    )
        launched = _paged_bodies(names, True)
        assert not any(_is_gather(n) for n in _paged_bodies(names, False)), what
    wrong = sorted({n for n in launched if _is_gather(n) is not taken})
    assert launched and not wrong, (what, wrong)
