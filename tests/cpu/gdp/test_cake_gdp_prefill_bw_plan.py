# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The launch plan of the Cake GDP Blackwell prefill body (``cake_jit``, the BLACKWELL V6 LAUNCH PLAN block).

The plan is host arithmetic over Python integers: no GPU, no tensor.  The plan
a call launches is the PLAN CHOOSER's pick among candidate plans of the batch:
a deterministic, pure (cached) function of the host offsets, the head count, n,
the SM count and the arch, the plan of record unless another candidate is
modeled faster by the margin.  Every candidate must run every CTA's seed rows
before the rows that wait on them, never launch more CTAs than the device can
hold at once, run every row of its table once, and hand the kernel the offsets
it was planned from (the kernel refuses a batch that changed after the plan).
The plan of record keeps a long sequence's cuts and CTAs whatever short
sequences share its batch; a chosen candidate may cut it otherwise (the
inference builds agree with the exact recurrence within FlashInfer's tolerance
for any cut: ``tests/gdp/test_cake_gdp_prefill_bw.py``).
"""

from __future__ import annotations

import array
import collections
import functools
import itertools
import random

import pytest
import torch

from tests.cake.test_helpers.cake_package import cake_package

loader = cake_package("cake_gdp", "cake_jit")


@pytest.fixture(autouse=True)
def _no_zx_route(monkeypatch):
    """The choosers compared here are the plan's: the ZX ROUTE of a class batch (test_cake_gdp_zx_route.py) is off."""
    monkeypatch.setattr(loader, "_ZX_ON", False)


SMS = {"sm_100a": 148, "sm_103a": 152}  # B200 / GB300
N_HH = 3
# The prefill request's workloads: d one-token sequences followed by one long sequence (A), one long sequence (B),
# two long sequences (C).
A_HEADS = (10, 20, 40, 80)
A_LENGTHS = (8192, 16384, 32768, 65536)
A_SHORT = (0, 1, 4, 8, 15)
# Further batches: 1-token, short, empty and long sequences in any order, many medium sequences, all short.
MIXED = (
    [1000, 1, 70000, 3, 0, 4096],
    [65, 129, 8192, 8192],
    [5000] * 7,
    [1] * 40 + [20000] + [1] * 3,
    [0, 1, 0, 9000],
    [256] * 64,
)


def _cu(lengths):
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    return cu


def _workloads():
    for H in A_HEADS:
        for L in A_LENGTHS:
            for d in A_SHORT:
                yield f"A_H{H}_L{L}_d{d}", H, [1] * d + [min(L, 65536 - d)]
        yield f"B_H{H}", H, [65536]
        yield f"C_H{H}", H, [36864, 28672]


WORKLOADS = list(_workloads())


def _kw(H, arch, sm_count=None):
    return dict(
        num_heads=H,
        num_householder=N_HH,
        sm_count=SMS[arch] if sm_count is None else sm_count,
        arch=arch,
    )


def _seq_slots(cu, H, arch, sm_count=None):
    """Whether the batch's launch runs the SEQUENCE SLOTS layout instead of the pick's plan."""
    sm = SMS[arch] if sm_count is None else sm_count
    return loader._v6_reference_sq(*loader._v6_batch(cu, H, N_HH, sm, arch, cu[-1]))[2]


def _plan(lengths, H, arch, sm_count=None):
    return loader.prefill_v6_plan(_cu(lengths), **_kw(H, arch, sm_count))


def _record(lengths, H, arch, sm_count=None):
    return loader.prefill_v6_record_plan(_cu(lengths), **_kw(H, arch, sm_count))


def _union_cells():
    """The 147 shapes of the acceptance union set: the request's 88, a grid of 1K-32K prefills with up to 16
    one-token sequences (H 24 / 40 / 80) and 17 shapes of the short-prefill report."""
    cells = {name: (H, lengths) for name, H, lengths in WORKLOADS}

    def a_cell(H, L, d):
        cells.setdefault(f"A_H{H}_L{L}_d{d}", (H, [1] * d + [min(L, 65536 - d)]))

    for H in (24, 40, 80):
        for L in (8192, 16384, 32768):
            a_cell(H, L, 0)
        for L in (1024, 2048, 4096):
            for d in (1, 2, 4, 8, 16):
                a_cell(H, L, d)
    for H, L, d in (
        (20, 1024, 1),
        (20, 1024, 4),
        (20, 1024, 16),
        (20, 1024, 32),
        (20, 1024, 64),
        (20, 2048, 16),
        (20, 2048, 32),
        (24, 1024, 1),
        (24, 1024, 16),
        (24, 1024, 32),
        (24, 1024, 64),
        (24, 2048, 16),
        (24, 2048, 32),
        (40, 1024, 8),
        (40, 1024, 16),
        (80, 4096, 0),
        (80, 65536, 0),
    ):
        a_cell(H, L, d)
    return cells


UNION = _union_cells()


def _random_batches(seed, count):
    """Random batches: one-token, empty, short and long sequences in any order, 1 to 80 heads."""
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        lengths = []
        for _seq in range(rng.randint(1, 24)):
            kind = rng.random()
            if kind < 0.35:
                lengths.append(1)
            elif kind < 0.42:
                lengths.append(0)
            elif kind < 0.75:
                lengths.append(rng.randint(2, 3000))
            else:
                lengths.append(rng.randint(3000, 40000))
        if sum(lengths) == 0:
            lengths.append(rng.randint(1, 5000))
        out.append((rng.choice((1, 3, 8, 10, 13, 20, 24, 40, 64, 80)), lengths))
    return out


RANDOM = _random_batches(7, 120)


def _old_inference_csr(rows, cu_seqlens, n, grid):
    """``inference_csr`` as FlashInfer shipped it before the plan chooser (one row at a time, ``O(R G)``): the
    reference of the bulk placement."""
    raw = [int(x) for x in cu_seqlens]
    total = raw[-1]
    chunks = [
        loader.split_chunks(e - s, n)
        for s, e in (
            loader.split_sequence_bounds(raw[q], raw[q + 1], total)
            for q in range(len(raw) - 1)
        )
    ]
    per = {}
    for seq, head, _cut, _span in rows:
        per[(seq, head)] = per.get((seq, head), 0) + 1
    split_seqs = {seq for (seq, _head), count in per.items() if count > 1}
    lists = [[] for _ in range(grid)]
    load = [0] * grid
    for at, row in enumerate(r for r in rows if r[0] in split_seqs):
        lists[at % grid].append(row)
        load[at % grid] += loader.inference_row_cost(row, chunks[row[0]], n)
    for b in range(grid):
        lists[b].sort(key=lambda r: 0 if r[2] == 0 else 1)
    top = max(load, default=0)
    short = sorted(
        (r for r in rows if r[0] not in split_seqs),
        key=lambda r: -loader.inference_row_cost(r, chunks[r[0]], n),
    )
    for row in short:
        cost = loader.inference_row_cost(row, chunks[row[0]], n)
        room = [b for b in range(grid) if load[b] + cost <= top]
        b = min(room or range(grid), key=lambda c: (load[c], c))
        lists[b].append(row)
        load[b] += cost
        top = max(top, load[b])
    offsets = [0, *itertools.accumulate(len(x) for x in lists)]
    return [r for x in lists for r in x], offsets


def _any_plan(name, lengths, H, arch, sm_count=None):
    """The launched plan (``"chosen"``) or candidate ``name``'s plan, None when the candidate does not apply."""
    if name == "chosen":
        return _plan(lengths, H, arch, sm_count)
    if name not in loader.prefill_v6_plan_candidates(
        _cu(lengths), **_kw(H, arch, sm_count)
    ):
        return None
    return loader.prefill_v6_candidate_plan(
        name, _cu(lengths), **_kw(H, arch, sm_count)
    )


def _cta_lists(plan):
    """Each CTA's rows in the order it runs them: the split build's per-CTA lists, the block build's stride."""
    if plan.split:
        o = plan.offsets
        return [list(plan.rows[o[b] : o[b + 1]]) for b in range(plan.grid)]
    return [list(plan.rows[b :: plan.grid]) for b in range(plan.grid)]


@pytest.mark.cpu_only
def test_the_request_has_88_workloads():
    assert len(WORKLOADS) == 88


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
@pytest.mark.parametrize("name,H,lengths", WORKLOADS, ids=[w[0] for w in WORKLOADS])
def test_the_cta_lists_hold_the_split_rules_of_record(arch, name, H, lengths):
    """Every request workload is cut by the plan of record: the split build over every ``split_table`` row once (no
    pad row), as per-CTA lists of ``inference_csr`` on at most the SM count, the lists the one-row-at-a-time rule
    gives."""
    plan = _record(lengths, H, arch)
    table = loader.split_table(_cu(lengths), N_HH, H, SMS[arch], arch=arch)
    assert plan.split and loader.launch_split(table, arch)
    assert plan.grid == min(SMS[arch], len(table))
    assert sorted(plan.rows) == sorted(table)
    offsets = plan.offsets
    assert len(offsets) == plan.grid + 1 and offsets[0] == 0
    assert offsets[-1] == len(plan.rows)
    assert all(a <= b for a, b in itertools.pairwise(offsets))
    rows, csr = loader.inference_csr(table, _cu(lengths), N_HH, plan.grid)
    assert (list(plan.rows), list(offsets)) == (rows, csr)
    assert (rows, csr) == _old_inference_csr(table, _cu(lengths), N_HH, plan.grid)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
@pytest.mark.parametrize("name,H,lengths", WORKLOADS, ids=[w[0] for w in WORKLOADS])
def test_short_sequences_keep_the_long_sequences_rows_and_ctas_in_the_plan_of_record(
    arch, name, H, lengths
):
    """In the plan of record the long sequences' rows run on the same CTAs in the same order as without the one-token
    sequences, which run after them, one row per (sequence, head).  (The plan a call launches is chosen per batch and
    may cut the long sequence otherwise: see ``test_the_plan_is_a_pure_function_of_the_batch``.)"""
    shift = sum(1 for length in lengths if length == 1)
    long_lengths = lengths[shift:]
    plan = _record(lengths, H, arch)
    alone = _record(long_lengths, H, arch)
    assert plan.split == alone.split
    mine = _cta_lists(plan)
    theirs = _cta_lists(alone)
    assert plan.grid >= alone.grid
    for b in range(plan.grid):
        lead = [
            (seq - shift, head, cut, span)
            for seq, head, cut, span in mine[b]
            if seq >= shift
        ]
        assert lead == (theirs[b] if b < alone.grid else []), b
        tail = [row for row in mine[b] if row[0] < shift]
        assert mine[b][len(mine[b]) - len(tail) :] == tail, b  # the short rows run last
    short = sorted((row[0], row[1]) for cta in mine for row in cta if row[0] < shift)
    assert short == [(seq, head) for seq in range(shift) for head in range(H)]


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_short_rows_take_the_idle_ctas_first(arch):
    """A long sequence of fewer rows than SMs leaves CTAs idle: in the plan of record the first one-token rows run
    there."""
    alone = _record([8191], 10, arch)
    assert alone.grid < SMS[arch]
    plan = _record([1, 8191], 10, arch)
    lists = _cta_lists(plan)
    idle = range(alone.grid, plan.grid)
    assert idle and all([row[0] for row in lists[b]] == [0] for b in idle)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_every_cta_runs_its_seed_rows_first(arch):
    """On each CTA the cut-0 rows of the cut sequences come first: an owner waits only on a cut-0 row (which waits
    on nothing), and every CTA is resident at once, so no launch can deadlock."""
    batches = [lengths for _name, _H, lengths in WORKLOADS] + list(MIXED)
    for H, lengths in itertools.product((1, 3, 10, 24, 80), batches):
        for name in ("chosen", *loader.V6_PLAN_CANDIDATES):
            plan = _any_plan(name, lengths, H, arch)
            if plan is None:
                continue
            assert 1 <= plan.grid <= SMS[arch], (H, lengths, name)
            if not plan.split:
                continue
            per = {}
            for seq, head, _cut, _span in plan.rows:
                per[(seq, head)] = per.get((seq, head), 0) + 1
            for cta in _cta_lists(plan):
                kinds = [
                    0 if row[2] == 0 else 1 for row in cta if per[(row[0], row[1])] > 1
                ]
                assert kinds == sorted(kinds), (H, lengths, name, cta)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_grid_never_exceeds_the_sm_count(arch):
    """The split build's seed-done wait needs every CTA resident: the grid is at most the SM count on any device
    and batch, smaller devices included."""
    for sm, H, lengths in itertools.product(
        (1, 7, 64, SMS[arch]), (1, 10, 80), [*MIXED, [65536], [1] * 15 + [8192]]
    ):
        for name in ("chosen", *loader.V6_PLAN_CANDIDATES):
            plan = _any_plan(name, lengths, H, arch, sm)
            if plan is None:
                continue
            assert 1 <= plan.grid <= sm, (sm, H, lengths, name)
            if plan.split:
                assert len(plan.offsets) == plan.grid + 1
                assert plan.offsets[-1] == len(plan.rows)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_short_batches_take_the_block_build_in_the_plan_of_record(arch):
    # 64 sequences of 256 tokens (12 chunks each): no sequence is cut, so the block build runs, longest first
    plan = _record([256] * 64, 10, arch)
    assert not plan.split and plan.grid == SMS[arch]
    assert plan.rows == tuple(
        (seq, head, 0, 4) for seq in range(64) for head in range(10)
    )
    plan = _record([1, 300, 64, 1], 2, arch)
    assert not plan.split and plan.grid == 8
    assert plan.rows == (
        (1, 0, 0, 5),
        (1, 1, 0, 5),
        (0, 0, 0, 1),
        (0, 1, 0, 1),
        (2, 0, 0, 1),
        (2, 1, 0, 1),
        (3, 0, 0, 1),
        (3, 1, 0, 1),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_an_empty_sequence_takes_the_split_build(arch):
    for plan in (_plan([0, 300], 4, arch), _record([0, 300], 4, arch)):
        assert plan.split
        assert (0, 0, 0, 0) in plan.rows  # the state copy of the empty sequence
    choices = loader.prefill_v6_plan_candidates(_cu([0, 300]), **_kw(4, arch))
    assert "block" not in choices and "blockbal" not in choices


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", [*sorted(SMS), "sm_107a"])
def test_every_plan_names_a_shipped_program(arch):
    """The registry's V6 route ships, per state form (the dense FP32 programs and the FP32, BF16 and FP16
    pool programs), one program with and one without the split, all for n = 3, and the dual-layout twin of the dense
    split program; the route refuses every other n."""
    forms = loader.v6_state_forms(arch)
    assert forms == {("f32", False), ("f32", True), ("bf16", True), ("f16", True)}
    names = set(loader.ROUTES[arch][loader.PREFILL_ROUTE])
    shipped = set()
    for state_dtype, pool in forms:
        builds = loader.v6_route_builds(arch, state_dtype, pool)
        assert sorted(builds) == [False, True], f"{arch} ships {builds}"
        for split, name in builds.items():
            assert loader.v6_state_form(name) == (state_dtype, pool)
            assert loader.MODULES[name]["select_rule"]["split_items"] == split
        shipped |= set(builds.values())
    # and the dual-layout twin of the dense FP32 split program (SLOW-GATE LAYOUT), outside the per-form builds
    alt = loader.e2_alt_program(arch)
    assert alt not in shipped and loader.MODULES[alt]["build"] == {
        **loader.MODULES[loader.v6_route_builds(arch)[True]]["build"],
        "alt": loader.E2_ALT,
        "alt_grid": True,
    }
    assert shipped | {alt} == names
    expected = ["sm_100a"] if arch == "sm_100a" else ["sm_103a", "sm_107a"]
    libraries = loader.cake_build.libraries_by_name()
    for name in names:
        assert loader.MODULES[name]["body"] == loader.V6_BODY
        assert loader.MODULES[name]["arches"] == expected
        builds = [libraries[loader.library_name(name, a)] for a in expected]
        assert len({b["path"] for b in builds}) == len(expected)
        assert len({b["closure_sha256"] for b in builds}) == len(expected)
        for target, entry in zip(expected, builds, strict=True):
            assert entry["arch"] == target
            compute = target.replace("sm_", "compute_")
            assert entry["gencode"] == f"-gencode=arch={compute},code={target}"
    assert loader.v6_householders(arch) == {N_HH}
    assert loader.v6_route_builds(arch) == loader.v6_route_builds(arch, "f32", False)
    capability = {"sm_100a": (10, 0), "sm_103a": (10, 3), "sm_107a": (10, 7)}[arch]
    sm = SMS.get(arch, 212)  # SM107
    for n in (1, 2, 3, 4):
        assert loader.prefill_route_applies(
            device_capability=capability, num_householder=n
        ) == (n == N_HH)
    for lengths, H in (([65536], 80), ([1] * 4 + [8192], 10), ([256] * 64, 10)):
        plan = _plan(lengths, H, arch, sm)
        name = loader.selected_v6_module(arch, plan)
        assert loader.MODULES[name]["select_rule"]["split_items"] == plan.split
        for state_dtype, pool in forms:
            name = loader.selected_v6_module(
                arch, plan, state_dtype=state_dtype, pool=pool
            )
            assert loader.v6_state_form(name) == (state_dtype, pool)
            assert loader.MODULES[name]["select_rule"]["split_items"] == plan.split
    with pytest.raises(ValueError, match="state_dtype='bf16' and pool=False"):
        loader.selected_v6_module(
            arch, _plan([64], 4, arch, sm), state_dtype="bf16", pool=False
        )


_POOL_KEYS = ("use_state_indices", "use_output_state_indices")
_POOL_LOGICAL = (
    "state_indices",
    "output_state_indices",
    "initial_state_stride_slot",
    "output_state_stride_slot",
)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_pool_programs_are_twins_of_the_dense_programs(arch):
    """Every pool program is the dense FP32 program of its split with both slot tables, and every BF16 / FP16
    program the FP32 pool program of its split with its ``state_dtype``: the same build otherwise, the same launch.
    The pool programs bind the slot tables and the slot strides; the 16-bit ones the seed and the round count."""
    dense = loader.v6_route_builds(arch, "f32", False)
    f32_pool = loader.v6_route_builds(arch, "f32", True)
    for split in (False, True):
        base = loader.MODULES[dense[split]]
        pool = loader.MODULES[f32_pool[split]]
        assert pool["build"] == {**base["build"], **{key: True for key in _POOL_KEYS}}
        assert (
            pool["launch"] == base["launch"] and pool["grid_rule"] == base["grid_rule"]
        )
        assert all(pool["logical"][name] == name for name in _POOL_LOGICAL)
        assert not any(name in base["logical"] for name in _POOL_LOGICAL)
        for state_dtype in ("bf16", "f16"):
            low = loader.MODULES[loader.v6_route_builds(arch, state_dtype, True)[split]]
            assert low["build"] == {**pool["build"], "state_dtype": state_dtype}
            assert low["launch"] == pool["launch"]
            assert low["logical"] == {
                **pool["logical"],
                "rand_seed": "rand_seed",
                "philox_rounds": "philox_rounds",
            }
            assert low["arg_plan"][: len(pool["arg_plan"]) - 3] == pool["arg_plan"][:-3]


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_items_carry_the_offsets_the_plan_was_made_from(arch):
    """The ``items`` words: the rows, then (split build) the CTAs' row offsets, then the planned sequence count and
    offsets, which the kernel compares with the device ``cu_seqlens`` before it runs any row."""
    for lengths, H in (([1] * 4 + [8192], 10), ([256] * 64, 10), ([0, 300], 4)):
        cu = _cu(lengths)
        plan = _plan(lengths, H, arch)
        build = loader.MODULES[loader.selected_v6_module(arch, plan)]["build"]
        assert build["plan_guard"] and bool(build["csr"]) == plan.split
        words = loader.v6_item_words(arch, plan, cu)
        expect = [w for row in plan.rows for w in row]
        if plan.split:
            expect += plan.offsets
        assert list(words) == [*expect, len(lengths), *cu]
    with pytest.raises(ValueError, match="row offsets"):
        loader.v6_item_words(
            arch, _plan([0, 300], 4, arch)._replace(offsets=None), [0, 0, 300]
        )


@pytest.mark.cpu_only
def test_the_sm90a_split_tables_are_unchanged_by_the_arch_keyed_rules():
    """The arch-keyed rules default to sm_90a: its tables keep the Hopper floors and no balanced cut."""
    for H, L in itertools.product((10, 24, 80), (1024, 8192, 32768, 65536)):
        table = loader.split_table([0, L], N_HH, H, 132)
        assert table == loader.split_table([0, L], N_HH, H, 132, arch="sm_90a")
        assert all(span > 0 for _seq, _head, _cut, span in table)
    assert (
        loader.split_span_min(20) == 24 and loader.split_span_min(20, "sm_100a") == 48
    )


# ---------------------------------------------------------------------------
# the plan chooser
# ---------------------------------------------------------------------------


def _naive_lpt(loads, cost, k):
    """One row at a time to the CTA of least (load, index): the CTA of each row."""
    loads = list(loads)
    out = []
    for _ in range(k):
        b = min(range(len(loads)), key=lambda c: (loads[c], c))
        out.append(b)
        loads[b] += cost
    return out


@pytest.mark.cpu_only
def test_the_bulk_placement_is_the_one_row_at_a_time_rule():
    """``lpt_rounds`` / ``lpt_counts`` / ``lpt_place`` give each row the CTA the one-row-at-a-time least-load rule
    gives it (3000 random cases: idle and loaded CTAs, few and many rows, zero cost)."""
    rng = random.Random(0)
    for case in range(3000):
        G = rng.randint(1, 160)
        spread = rng.choice((0, 50, 900, 20000))
        loads = [rng.choice((0, rng.randint(0, spread))) for _ in range(G)]
        cost = rng.choice((0, 1, rng.randint(1, 900)))
        k = rng.randint(0, rng.choice((3, G, 6 * G)))
        want = _naive_lpt(loads, cost, k)
        head, phase, full, tail = loader.lpt_rounds(loads, cost, k)
        assert head + phase * full + tail == want, case
        counts = [0] * G
        for b in want:
            counts[b] += 1
        assert loader.lpt_counts(loads, cost, k) == counts, case
        lists = [[("x", b)] for b in range(G)]
        placed = list(loads)
        loader.lpt_place(placed, cost, list(range(k)), lists)
        assert placed == [
            load + x * cost for load, x in zip(loads, counts, strict=False)
        ], case
        for b in range(G):
            assert lists[b] == [("x", b), *(i for i in range(k) if want[i] == b)], case


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_inference_csr_is_the_one_row_at_a_time_rule(arch):
    """The bulk ``inference_csr`` returns the lists of the per-row rule it replaced, on random batches and devices."""
    rng = random.Random(1)
    for H, lengths in [*((H, lengths) for H, lengths in UNION.values()), *RANDOM]:
        sm = rng.choice((7, 64, SMS[arch]))
        table = loader.split_table(_cu(lengths), N_HH, H, sm, arch=arch)
        if not table:
            continue
        grid = max(1, min(sm, len(table)))
        assert loader.inference_csr(
            table, _cu(lengths), N_HH, grid
        ) == _old_inference_csr(table, _cu(lengths), N_HH, grid), (H, lengths, sm)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_explicit_floor_rules_at_the_record_floor_are_the_rules_of_record(arch):
    for H, sm in itertools.product((1, 10, 12, 13, 20, 40, 80), (7, 148, 152)):
        floor = loader.split_span_min(H, arch)
        for chunks in (*range(0, 400), *range(400, 6200, 37)):
            assert loader.v6_split_count(
                chunks, H, N_HH, sm, floor
            ) == loader.split_count(chunks, H, N_HH, sm, arch=arch), (H, sm, chunks)
            assert loader.v6_split_bal_slot(
                chunks, H, N_HH, arch, floor
            ) == loader.split_bal_slot(chunks, H, N_HH, arch=arch), (H, chunks)


def _all_batches():
    yield from ((H, lengths) for _name, H, lengths in WORKLOADS)
    yield from UNION.values()
    yield from itertools.product((1, 3, 10, 24, 80), MIXED)
    yield from RANDOM


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_main_candidate_is_the_plan_of_record(arch):
    for H, lengths in _all_batches():
        main = loader.prefill_v6_candidate_plan("main", _cu(lengths), **_kw(H, arch))
        assert main == _record(lengths, H, arch), (H, lengths)


def _candidate_table(name, lengths, H, arch):
    """The rows candidate ``name`` must run, from the rules: the split rules with the least span of the candidate's
    floor (V8-BAL or not), no cut (``exact``), or one block row per non-empty sequence and head."""
    if name in ("block", "blockbal"):
        return sorted(
            (q, h, 0, -(-length // 64))
            for q, length in enumerate(lengths)
            if length
            for h in range(H)
        )
    if name == "main":
        return sorted(loader.split_table(_cu(lengths), N_HH, H, SMS[arch], arch=arch))
    if name == "exact":
        return sorted(
            loader.split_table(_cu(lengths), N_HH, H, SMS[arch], "exact", arch=arch)
        )
    floor = int(name[1:].removesuffix("nb"))
    span_min = min(floor, loader.split_span_min(H, arch))
    rows = []
    for q, length in enumerate(lengths):
        chunks = loader.split_chunks(length, N_HH)
        slot = 0
        if not name.endswith("nb") and chunks >= loader.SPLIT_MIN_CHUNKS:
            slot = loader.v6_split_bal_slot(chunks, H, N_HH, arch, span_min)
        if slot:
            rows.extend(loader.split_bal_rows(q, chunks, H, N_HH, slot, arch))
            continue
        p, span = loader.v6_split_count(chunks, H, N_HH, SMS[arch], span_min)
        rows.extend((q, h, j * span, span) for j in range(p) for h in range(H))
    return sorted(rows)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_every_candidate_runs_its_table_once_on_its_build(arch):
    """Each candidate's plan runs every row of its table once: per-CTA lists (split build) or the stride layout of
    the block build's rows (a block candidate only without an empty sequence)."""
    for H, lengths in _all_batches():
        choices = loader.prefill_v6_plan_candidates(_cu(lengths), **_kw(H, arch))
        assert ("block" in choices) == (0 not in lengths)
        for name, (alias, _cost) in choices.items():
            plan = loader.prefill_v6_candidate_plan(name, _cu(lengths), **_kw(H, arch))
            assert sorted(plan.rows) == _candidate_table(alias, lengths, H, arch), (
                name,
                H,
                lengths,
            )
            if name in ("block", "blockbal") or (name == "main" and alias == "block"):
                assert not plan.split and plan.offsets is None
            else:
                assert plan.split and len(plan.offsets) == plan.grid + 1
            assert plan.grid == max(1, min(SMS[arch], len(plan.rows)))


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_modeled_time_is_the_most_loaded_cta_of_the_plan(arch):
    """A candidate's modeled time (computed from grouped rows) is its fixed cost plus the most loaded CTA of its plan
    under the arch's costs, and never below its lower bound."""
    costs = loader.V6_PLAN_COSTS[arch]
    for H, lengths in _all_batches():
        cu = _cu(lengths)
        batch = loader._V6Batch(tuple(cu), H, N_HH, SMS[arch], arch, cu[-1])
        cands, _alias = loader._v6_candidates(batch)
        for cand in cands:
            cost = cand.cost()
            assert cost >= cand.bound(), (cand.name, H, lengths)
            plan = cand.plan()
            loads = []
            for cta in _cta_lists(plan):
                if plan.split:
                    loads.append(
                        sum(
                            loader._v6_split_row_cost(
                                row,
                                batch.chunks[row[0]],
                                batch.lens[row[0]],
                                N_HH,
                                costs,
                            )
                            for row in cta
                        )
                    )
                else:
                    loads.append(
                        sum(
                            loader._v6_block_row_cost(batch.lens[row[0]], N_HH, costs)
                            for row in cta
                        )
                    )
            fixed = costs["fixed"] if plan.split else costs["block_fixed"]
            assert cost == fixed + max(loads), (cand.name, H, lengths)


def _robust(name, cu, H, arch):
    """The robustness rule of the PLAN CHOOSER for candidate ``name``, from its scenarios."""
    tol = loader.V6_PLAN_ROBUST_PERCENT
    return all(
        100 * mine <= (100 + tol) * theirs
        for _W, mine, theirs in loader.prefill_v6_plan_scenarios(
            name, cu, **_kw(H, arch)
        )
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_chooser_takes_the_least_modeled_robust_candidate(arch):
    """The launched plan is the robust candidate of least modeled time (the first in V6_PLAN_CANDIDATES order on a
    tie) among those V6_PLAN_MARGIN_PERCENT below the plan of record's time, else the plan of record; every
    candidate modeled, no pruning."""
    order = {name: at for at, name in enumerate(loader.V6_PLAN_CANDIDATES)}
    margin = loader.V6_PLAN_MARGIN_PERCENT
    picks = set()
    for H, lengths in _all_batches():
        cu = _cu(lengths)
        choices = loader.prefill_v6_plan_candidates(cu, **_kw(H, arch))
        ref = choices["main"][1]
        distinct = {alias: cost for alias, cost in choices.values()}
        fast = sorted(
            (cost, order[name])
            for name, cost in distinct.items()
            if name != choices["main"][0] and 100 * cost < (100 - margin) * ref
        )
        names = {order[name]: name for name in distinct}
        want = next(
            (names[at] for _cost, at in fast if _robust(names[at], cu, H, arch)),
            choices["main"][0],
        )
        got = loader.prefill_v6_plan_choice(cu, **_kw(H, arch))
        assert got == want, (H, lengths, choices)
        if not _seq_slots(cu, H, arch):
            assert loader.prefill_v6_plan_reference(
                cu, **_kw(H, arch)
            ) == loader.prefill_v6_candidate_plan(got, cu, **_kw(H, arch))
        picks.add(got)
    assert {"main", "f12", "f18", "f24", "f36"} <= picks, picks


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_robustness_scenarios(arch):
    """Every warm-up need W of the rule (the cuts up to V6_PLAN_WARMUP_CAP, then None) is modeled; the plan of record
    against itself is equal under every W; a cut sequence's time grows when no cut saturates, a block plan's does
    not depend on W."""
    for H, lengths in [*UNION.values(), *RANDOM[:30]]:
        cu = _cu(lengths)
        scenarios = loader.prefill_v6_plan_scenarios("main", cu, **_kw(H, arch))
        assert scenarios[-1][0] is None
        needs = [W for W, _mine, _theirs in scenarios[:-1]]
        assert needs == sorted(set(needs)) and all(
            0 < W <= loader.V6_PLAN_WARMUP_CAP for W in needs
        )
        assert all(mine == theirs for _W, mine, theirs in scenarios)
        if "block" in loader.prefill_v6_plan_candidates(cu, **_kw(H, arch)):
            block = loader.prefill_v6_plan_scenarios("block", cu, **_kw(H, arch))
            assert len({mine for _W, mine, _theirs in block}) == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
@pytest.mark.parametrize(
    "name,pick",
    [
        ("A_H20_L1024_d0", "f12"),
        ("A_H20_L1024_d1", "f12"),
        ("A_H24_L1024_d1", "f12"),
        ("A_H40_L1024_d1", "f18"),
        ("A_H40_L1024_d8", "f24"),
        ("A_H80_L2048_d4", "f48"),
        ("A_H80_L1024_d0", "block"),
        ("A_H80_L4096_d0", "main"),
        ("A_H40_L8192_d0", "main"),
        ("A_H80_L65536_d0", "main"),
        ("B_H80", "main"),
    ],
)
def test_the_calibrated_picks_of_the_short_prefill_report(arch, name, pick):
    """The picks of record on shapes of the short-prefill report: a 1K-2K prefill of few heads is cut below floor
    48 (the plan of record runs it as one serial chain per head); a wide batch whose cut rows would share CTAs
    keeps the plan of record (its time when the gates decay slowly, the robustness rule); a full-grid 64K prefill
    keeps the plan of record."""
    if name.startswith("B_"):
        H, lengths = int(name[3:]), [65536]
    else:
        H, L, d = (int(x[1:]) for x in name.split("_")[1:])
        lengths = [1] * d + [min(L, 65536 - d)]
    assert loader.prefill_v6_plan_choice(_cu(lengths), **_kw(H, arch)) == pick


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_plan_is_a_pure_function_of_the_batch(arch):
    """The launched plan depends on the host offsets, the head count, n, the SM count, the arch and the token count
    only: the same plan in any call order, from a list, a tuple or a tensor, with or without the plan cache, and the
    same as the Python reference and the uncached pick."""
    batches = [*UNION.values(), *RANDOM[:40]]
    loader.clear_plan_caches()
    first = [_plan(lengths, H, arch) for H, lengths in batches]
    loader.clear_plan_caches()
    shuffled = list(range(len(batches)))
    random.Random(3).shuffle(shuffled)
    again = {i: _plan(batches[i][1], batches[i][0], arch) for i in shuffled}
    for i, (H, lengths) in enumerate(batches):
        assert again[i] == first[i]
        cu = _cu(lengths)
        assert loader.prefill_v6_plan(tuple(cu), **_kw(H, arch)) == first[i]
        assert (
            loader.prefill_v6_plan(cu, total_tokens=cu[-1], **_kw(H, arch)) == first[i]
        )
        assert loader.prefill_v6_plan(torch.tensor(cu), **_kw(H, arch)) == first[i]
        assert loader.prefill_v6_plan_reference(cu, **_kw(H, arch)) == first[i]
        name = loader.prefill_v6_plan_choice(cu, **_kw(H, arch))
        if not _seq_slots(cu, H, arch):
            assert (
                loader.prefill_v6_candidate_plan(name, cu, **_kw(H, arch)) == first[i]
            )


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_plan_cache_keeps_the_least_recently_used_plans(arch):
    """A repeated batch is a cache hit returning the same plan object; the key holds every argument; the cache keeps
    V6_PLAN_CACHE_SIZE plans of at most V6_PLAN_CACHE_ROWS rows; clear_plan_caches empties it."""
    cache = loader._V6_PLANS
    loader.clear_plan_caches()
    lengths = [1] * 16 + [1024]
    plan = _plan(lengths, 20, arch)
    assert _plan(lengths, 20, arch) is plan
    assert loader.prefill_v6_plan(tuple(_cu(lengths)), **_kw(20, arch)) is plan
    assert len(cache) == 1
    others = (
        loader.prefill_v6_plan(_cu(lengths), **_kw(24, arch)),
        loader.prefill_v6_plan(_cu(lengths), **_kw(20, arch, sm_count=64)),
        loader.prefill_v6_plan(
            _cu(lengths), total_tokens=sum(lengths) - 1, **_kw(20, arch)
        ),
    )
    assert all(other is not plan for other in others)
    for extra in range(loader.V6_PLAN_CACHE_SIZE + 4):
        _plan([1] * (extra % 7) + [2000 + extra], 20, arch)
    assert len(cache) == loader.V6_PLAN_CACHE_SIZE
    assert cache.total == sum(cache.weights.values()) <= loader.V6_PLAN_CACHE_ROWS
    assert _plan(lengths, 20, arch) == plan  # recomputed after eviction, equal
    loader.clear_plan_caches()
    assert len(cache) == 0 and cache.total == 0
    big = _plan([1] * 1280, 80, arch)  # 102400 rows
    assert cache.total == len(big.rows)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_a_cache_hit_reads_the_offsets_the_tensor_holds_now(arch):
    """A cache hit keys a CPU tensor by the offsets it holds at the call (read through a view of its memory): the
    same plan for the same offsets in another tensor, of either width, contiguous or not; the new plan after the
    tensor's offsets change in place; the arguments as given (integer-valued NumPy / float scalars) hit the entry
    of their integer values; the views kept stay bounded."""
    import numpy as np

    loader.clear_plan_caches()
    cu_a, cu_b = _cu([1] * 4 + [3000]), _cu([1] * 4 + [2000])
    want_a = loader.prefill_v6_plan(cu_a, **_kw(20, arch))
    want_b = loader.prefill_v6_plan(cu_b, **_kw(20, arch))
    assert want_a != want_b
    for dtype in (torch.int32, torch.int64):
        t = torch.tensor(cu_a, dtype=dtype)
        assert loader.prefill_v6_plan(t, **_kw(20, arch)) == want_a
        assert loader.prefill_v6_plan(t, **_kw(20, arch)) == want_a  # a hit
        launch = loader.prefill_v6_launch(t, total_tokens=cu_a[-1], **_kw(20, arch))
        assert (launch.split, launch.grid) == (want_a.split, want_a.grid)
        t.copy_(torch.tensor(cu_b, dtype=dtype))  # the same memory, other offsets
        assert loader.prefill_v6_plan(t, **_kw(20, arch)) == want_b
        launch = loader.prefill_v6_launch(t, total_tokens=cu_b[-1], **_kw(20, arch))
        assert (launch.split, launch.grid) == (want_b.split, want_b.grid)
        wide = torch.tensor([x for c in cu_a for x in (c, -1)], dtype=dtype)[::2]
        assert not wide.is_contiguous()
        assert loader.prefill_v6_plan(wide, **_kw(20, arch)) == want_a
    plan = loader.prefill_v6_plan(torch.tensor(cu_a), **_kw(20, arch))
    kw = _kw(20, arch)
    kw.update(
        num_heads=np.int64(20), sm_count=float(kw["sm_count"]), total_tokens=cu_a[-1]
    )
    assert loader.prefill_v6_plan(torch.tensor(cu_a), **kw) is plan
    for extra in range(loader._V6_HOST_VIEWS_MAX + 8):
        loader.prefill_v6_plan(
            torch.tensor(_cu([1] * (extra % 5) + [100 + extra])), **_kw(4, arch)
        )
    assert len(loader._V6_HOST_VIEWS) <= loader._V6_HOST_VIEWS_MAX


def _record_cuts(lengths, H, arch):
    return loader.prefill_v6_record_cuts(_cu(lengths), **_kw(H, arch))


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_cut_rules_of_the_acceptance_workloads(arch):
    """The launch takes the cuts of record exactly where two near-start rows per CTA would outrun the unsplit
    sequence under a slow-gate need: of the request's workloads and the acceptance union, the H40 8K single-sequence
    batches (8K, 384 chunks, cut every 60 chunks with 280 rows on the SMs); every other long batch keeps the
    near-start rule, and no batch without a sequence past V6_NEAR_START_CHUNKS chunks sets the flag."""
    want = {f"A_H40_L8192_d{d}" for d in A_SHORT}
    got = {
        name for name, (H, lengths) in UNION.items() if _record_cuts(lengths, H, arch)
    }
    assert got == want, sorted(got ^ want)
    for H, lengths in RANDOM:
        longest = max(loader.split_chunks(x, N_HH) for x in lengths)
        if longest <= loader.V6_NEAR_START_CHUNKS:
            assert not _record_cuts(lengths, H, arch), (H, lengths)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_cut_rules_take_the_lesser_worst_regret(arch):
    """The flag is the minimax-regret rule over the needs V6_NEAR_START_NEEDS (8 to 256 chunks): the record rules'
    largest ratio to the lesser modeled time below the near-start rule's; the near-start model equals the record
    model wherever no sequence passes V6_NEAR_START_CHUNKS chunks, and under the near-start rule a long batch's time
    does not fall as the need grows."""
    assert loader.V6_NEAR_START_NEEDS == (8, 16, 32, 64, 128, 256)
    for name, H, lengths in WORKLOADS[::3] + [(None, H, x) for H, x in RANDOM[:40]]:
        cu = _cu(lengths)
        batch = loader._v6_batch(cu, H, N_HH, SMS[arch], arch, None)
        bt = loader._V6Batch(*batch)
        plan = loader._v6_reference(*batch)[1]
        cut_map = loader._v6_cut_map(plan, bt)
        near = [
            loader._v6_scenario_time(plan, bt, cut_map, W, near=True)
            for W in loader.V6_NEAR_START_NEEDS
        ]
        record = [
            loader._v6_scenario_time(plan, bt, cut_map, W)
            for W in loader.V6_NEAR_START_NEEDS
        ]
        if max(bt.chunks) <= loader.V6_NEAR_START_CHUNKS or not plan.split:
            assert near == record, (name, H)
            assert not loader._v6_record_cuts(plan, bt)
            continue
        assert near == sorted(near), (name, H, near)
        least = [min(a, b) for a, b in zip(near, record, strict=True)]
        worst_near = max(a / m for a, m in zip(near, least, strict=True))
        worst_record = max(b / m for b, m in zip(record, least, strict=True))
        want = worst_record < worst_near
        assert loader._v6_record_cuts(plan, bt) == want, (name, H)


def _record_cuts_model(plan, bt):
    """The CUT RULES OF A LAUNCH spelled out on the PLAN CHOOSER's scenario model (``_v6_scenario_time``, near-start
    and record), with float ratios."""
    if not plan.split or max(bt.chunks, default=0) <= loader.V6_NEAR_START_CHUNKS:
        return False
    cut_map = loader._v6_cut_map(plan, bt)
    near = [
        loader._v6_scenario_time(plan, bt, cut_map, W, near=True)
        for W in loader.V6_NEAR_START_NEEDS
    ]
    record = [
        loader._v6_scenario_time(plan, bt, cut_map, W)
        for W in loader.V6_NEAR_START_NEEDS
    ]
    least = [min(a, b) for a, b in zip(near, record, strict=True)]
    worst_near = max(a / m for a, m in zip(near, least, strict=True))
    worst_record = max(b / m for b, m in zip(record, least, strict=True))
    return worst_record < worst_near


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_one_pass_cut_rules_are_the_scenario_model(arch):
    """``_v6_record_cuts`` (one pass over the rows, each row's cuts from its own span) is the scenario model's rule
    on every candidate plan, uniform and V8-BAL, of the request, the union, the random and the stress batches."""
    batches = [(_cu(x), _cu(x)[-1], H, SMS[arch]) for _n, H, x in WORKLOADS]
    batches += [(_cu(x), _cu(x)[-1], H, SMS[arch]) for H, x in UNION.values()]
    batches += [(_cu(x), _cu(x)[-1], H, SMS[arch]) for H, x in RANDOM]
    batches += list(_stress_batches(31 + len(arch), 60))
    taken = 0
    for cu, total, H, sm in batches:
        bt = loader._V6Batch(tuple(cu), H, N_HH, sm, arch, total)
        for cand in loader._v6_candidates(bt)[0]:
            if not isinstance(cand, loader._V6Split):
                continue
            plan = cand.plan()
            want = _record_cuts_model(plan, bt)
            assert loader._v6_record_cuts(plan, bt) == want, (cand.name, H, sm, total)
            taken += want
    assert taken


@functools.cache
def _native():
    native = loader._v6_native_module()
    if native is None:
        pytest.skip("the native Blackwell prefill planner does not build here")
    return native


def _stress_batches(seed, count):
    """Random batches for the native chooser: lengths of every class, 1 to 96 heads, any SM count, offsets past the
    token count (clamped) and empty batches of sequences."""
    rng = random.Random(seed)
    for _ in range(count):
        lengths = []
        for _seq in range(rng.choice((1, 1, 2, 3, 5, 9, 17, 40, 70))):
            kind = rng.random()
            if kind < 0.3:
                lengths.append(1)
            elif kind < 0.36:
                lengths.append(0)
            elif kind < 0.6:
                lengths.append(rng.randint(2, 1500))
            elif kind < 0.85:
                lengths.append(rng.randint(1500, 9000))
            else:
                lengths.append(rng.randint(9000, 70000))
        if sum(lengths) == 0:
            lengths.append(rng.randint(1, 3000))
        cu = _cu(lengths)
        total = cu[-1] - (rng.randint(0, 50) if rng.random() < 0.1 else 0)
        H = rng.choice((1, 2, 4, 8, 10, 12, 13, 16, 20, 24, 32, 40, 48, 64, 80, 96))
        sm = rng.choice((8, 33, 64, 132, 148, 152))
        yield cu, max(total, 1), H, sm


@pytest.fixture
def plan_alone(monkeypatch):
    """The chooser's launches without the slow-gate layout (cake_jit SLOW-GATE LAYOUT, a pass after the chooser)."""
    monkeypatch.setattr(loader, "E2_MODE", "off")
    loader.clear_plan_caches()
    yield
    loader.clear_plan_caches()


@pytest.fixture
def seq_slots_off(monkeypatch):
    """The chooser's launches without the SEQUENCE SLOTS (cake_jit, a rule after the chooser)."""
    monkeypatch.setattr(loader, "SEQ_SLOTS_MODE", "off")
    loader.clear_plan_caches()
    yield
    loader.clear_plan_caches()


def _native_launch(cu, H, arch, sm, total, state_dtype="f32", pool=False):
    return loader.prefill_v6_launch(
        cu,
        num_heads=H,
        num_householder=N_HH,
        sm_count=sm,
        arch=arch,
        total_tokens=total,
        state_dtype=state_dtype,
        pool=pool,
    )


@pytest.mark.usefixtures("plan_alone")
@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_launch_names_the_program_of_the_state_form(arch):
    """A launch runs the program of its state form and build; its words carry the build's CTA offsets and planned
    offsets, the same for every form."""
    for H, lengths in [*UNION.values(), *itertools.product((3, 24), MIXED)]:
        cu = _cu(lengths)
        dense = _native_launch(cu, H, arch, SMS[arch], cu[-1])
        for dtype, pool in sorted(loader.v6_state_forms(arch)):
            launch = _native_launch(cu, H, arch, SMS[arch], cu[-1], dtype, pool)
            plan = loader.prefill_v6_plan(cu, **_kw(H, arch))
            assert launch.name == loader.selected_v6_module(
                arch, plan, state_dtype=dtype, pool=pool
            )
            assert launch.words == dense.words


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_launch_cache_is_bounded(arch):
    """The launch cache keeps V6_PLAN_CACHE_SIZE launches of at most V6_LAUNCH_CACHE_BYTES item words; a hit is the
    same object; clear_plan_caches empties it and every memo table of the chooser."""
    cache = loader._V6_LAUNCHES
    loader.clear_plan_caches()
    cu = _cu([1] * 8 + [3000])
    first = _native_launch(cu, 40, arch, SMS[arch], cu[-1])
    assert _native_launch(cu, 40, arch, SMS[arch], cu[-1]) is first
    assert _native_launch(tuple(cu), 40, arch, SMS[arch], cu[-1]) is first
    for extra in range(loader.V6_PLAN_CACHE_SIZE + 3):
        other = _cu([1] * (extra % 5) + [500 + extra])
        _native_launch(other, 40, arch, SMS[arch], other[-1])
    assert len(cache) == loader.V6_PLAN_CACHE_SIZE
    assert (
        cache.total
        == sum(len(x.words) for x in cache.values())
        <= loader.V6_LAUNCH_CACHE_BYTES
    )
    loader.clear_plan_caches()
    assert len(cache) == 0 and cache.total == 0
    memo = [
        fn
        for name, fn in vars(loader).items()
        if callable(getattr(fn, "cache_info", None))
        and name.startswith(("_v6_", "v6_split"))
        # the programs of a state form: per-process constants
        and name != "_v6_launch_builds"
    ]
    assert memo and all(fn.cache_info().currsize == 0 for fn in memo), [
        fn.__name__ for fn in memo if fn.cache_info().currsize
    ]


# ---------------------------------------------------------------------------
# HYBRID ROWS: one-token sequences on the prefill-rows program
# ---------------------------------------------------------------------------


def _hybrid_launch(cu, H, arch, sm, total, state_dtype="f32", pool=False):
    return loader.prefill_v6_launch(
        cu,
        num_heads=H,
        num_householder=N_HH,
        sm_count=sm,
        arch=arch,
        total_tokens=total,
        state_dtype=state_dtype,
        pool=pool,
        hybrid=True,
    )


def _hybrid_batches(arch, seed, count):
    """The union set, the mixed and random batches, all-one-token batches and random batches."""
    batches = [
        (_cu(lengths), _cu(lengths)[-1], H, SMS[arch]) for H, lengths in _all_batches()
    ]
    batches += [
        (_cu([1] * d), d, H, SMS[arch]) for d, H in ((1, 1), (64, 20), (1280, 80))
    ]
    # all-one-token batches on either side of the hybrid's margin, some with tokens past ``total``
    batches += [
        (_cu([1] * d), d - cut, H, sm)
        for d in (2, 5, 16, 200, 700)
        for H in (4, 24, 96)
        for cut in (0, d // 3)
        for sm in (8, SMS[arch])
    ]
    batches += [(_cu([1] * 3 + [0, 1]), 4, 8, SMS[arch])]
    return batches + list(_stress_batches(seed, count))


@pytest.mark.usefixtures("plan_alone")
@pytest.mark.cpu_only
@pytest.mark.parametrize("row_heads", ["calibrated", 0])
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_native_hybrid_chooser_is_the_python_hybrid_chooser(
    arch, row_heads, monkeypatch
):
    """The native HYBRID ROWS rule launches the Python rule's choice bit for bit: the candidate, the prefill launch
    (build, grid, rows, item words; none without a prefill launch) and, after the item words in the same table, the
    one-token rows with their tokens.  Also with no row-head or share floor, so the search runs on every batch."""
    _native()
    if row_heads != "calibrated":
        costs = {
            a: {**c, "row_heads": row_heads, "share": 0}
            for a, c in loader.V6_HYBRID_COSTS.items()
        }
        monkeypatch.setattr(loader, "V6_HYBRID_COSTS", costs)
    for cu, total, H, sm in _hybrid_batches(arch, 23 + len(arch), 1500):
        loader.clear_plan_caches()
        kw = dict(
            num_heads=H,
            num_householder=N_HH,
            sm_count=sm,
            arch=arch,
            total_tokens=total,
        )
        candidate, plan, ones = loader.prefill_v6_hybrid_reference(cu, **kw)
        launch = _hybrid_launch(cu, H, arch, sm, total)
        where = (cu if len(cu) < 64 else len(cu), total, H, sm)
        assert launch.candidate == candidate, where
        assert launch.num_rows == len(ones), where
        table = array.array("i", launch.words).tolist()
        if ones:
            assert table[launch.rows_at :] == [*ones, *(cu[s] for s in ones)], where
            items = table[: launch.rows_at]
        else:
            assert launch.rows_at == 0, where
            items = table
        if plan is None:
            assert (
                launch.grid,
                launch.num_items,
                items,
                launch.name,
                launch.flags,
            ) == (
                0,
                0,
                [],
                "",
                0,
            ), where
            continue
        assert (launch.split, launch.grid, launch.num_items) == (
            plan.split,
            plan.grid,
            len(plan.rows),
        ), where
        assert launch.name == loader.selected_v6_module(arch, plan), where
        assert items == list(loader.v6_item_words(arch, plan, cu)), where
        # the prefill launch's cut rules, over the call's batch (its rows name the call's sequences)
        bt = loader._V6Batch(tuple(cu), H, N_HH, sm, arch, total)
        record = not candidate.endswith("/sq") and loader._v6_record_cuts(plan, bt)
        assert launch.flags == (loader.V6_FLAG_RECORD_CUTS if record else 0), where


def _hybrid_expected(cu, total, H, arch, sm):
    """The HYBRID ROWS rule spelled out on the chooser's candidates: ``(alone candidate or None, keep)`` of the
    hybrid, or None for the whole batch's pick."""
    bt = loader._V6Batch(tuple(cu), H, N_HH, sm, arch, total)
    whole = loader._v6_choose(bt)
    ones = loader.v6_one_token_rows(cu, total)
    if not ones:
        return None
    decode = loader.v6_hybrid_cost(arch, len(ones), H)
    limit = (100 - loader.V6_HYBRID_MARGIN_PERCENT) * whole.cost()
    keep = [s for s in range(len(cu) - 1) if s not in set(ones)]
    if not keep:
        # one launch either way: the margin below the pick
        return (None, keep) if decode <= limit // 100 else None
    c = loader.V6_HYBRID_COSTS[arch]
    share = c["share"] and 1000 * decode < c["share"] * whole.cost()
    if len(ones) * H < c["row_heads"] or share:
        return None
    # the margin below the pick, and at least the hybrid's host time below it
    most = min(
        limit // 100 - decode,
        whole.cost() - decode - loader.V6_HYBRID_COSTS[arch]["host"],
    )
    if most < 0:
        return None
    kb = loader._V6Batch(
        tuple(_cu([bt.lens[s] for s in keep])),
        H,
        N_HH,
        sm,
        arch,
        sum(bt.lens[s] for s in keep),
    )
    cands, _alias = loader._v6_candidates(kb)
    ranked = sorted((c.cost(), at, c) for at, c in enumerate(cands))
    for cost, _at, cand in ranked:
        if cost > most:
            break
        # every warm-up need of either plan, then no saturated cut: the hybrid the scenario margin below the pick
        mine, ref = cand.plan(), whole.plan()
        needs = {
            cut
            for plan, batch in ((mine, kb), (ref, bt))
            for cuts in loader._v6_cut_map(plan, batch).values()
            for cut in cuts
            if 0 < cut <= loader.V6_PLAN_WARMUP_CAP
        }
        robust = 1000 - loader.V6_HYBRID_COSTS[arch]["robust"]
        if all(
            1000 * (t_mine + decode) <= robust * t_ref
            for _W, t_mine, t_ref in _scenario_pairs(mine, kb, ref, bt, sorted(needs))
        ):
            return cand, keep
    return None


def _scenario_pairs(mine, kb, ref, bt, needs):
    maps = (loader._v6_cut_map(mine, kb), loader._v6_cut_map(ref, bt))
    return [
        (
            W,
            loader._v6_scenario_time(mine, kb, maps[0], W),
            loader._v6_scenario_time(ref, bt, maps[1], W),
        )
        for W in (*needs, None)
    ]


def _cut_free(plan, batch):
    return not loader._v6_cut_map(plan, batch)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_hybrid_is_taken_only_when_modeled_faster_under_every_gate(arch):
    """The hybrid runs iff (with a prefill launch: for at least ``row_heads`` one-token row-heads, the prefill-rows
    launch at least ``share`` per mille of the pick) a candidate of the
    other sequences plus the prefill-rows launch is modeled the margin, and the hybrid's host time, below the whole
    batch's pick and the scenario margin below it under every warm-up need; its prefill launch is that
    candidate's plan renamed to the sequences' indices in the call, every one-token sequence goes to the prefill-rows
    program, and a batch without one runs as before."""
    taken = whole_only = 0
    for cu, total, H, sm in _hybrid_batches(arch, 5 + len(arch), 300):
        kw = dict(
            num_heads=H,
            num_householder=N_HH,
            sm_count=sm,
            arch=arch,
            total_tokens=total,
        )
        candidate, plan, ones = loader.prefill_v6_hybrid_reference(cu, **kw)
        bt = loader._V6Batch(tuple(cu), H, N_HH, sm, arch, total)
        whole = loader._v6_choose(bt)
        expect_ones = loader.v6_one_token_rows(cu, total)
        assert all(bt.lens[s] == 1 for s in expect_ones)
        expected = _hybrid_expected(cu, total, H, arch, sm)
        if expected is None:
            whole_only += bool(expect_ones)
            name, launched, sq = loader._v6_reference_sq(
                *loader._v6_batch(cu, H, N_HH, sm, arch, total)
            )
            assert name == whole.name
            assert (candidate, ones) == (name + ("/sq" if sq else ""), ())
            assert plan == launched and (sq or plan == whole.plan())
            continue
        taken += 1
        alone, keep = expected
        assert ones == expect_ones and candidate.startswith(loader.V6_HYBRID)
        if alone is None:
            assert plan is None and candidate == loader.V6_HYBRID
            continue
        assert candidate == f"{loader.V6_HYBRID}/{alone.name}"
        alone_plan = alone.plan()
        assert plan.rows == tuple((keep[s], h, c, p) for s, h, c, p in alone_plan.rows)
        assert {r[0] for r in plan.rows}.isdisjoint(ones)
    assert taken and whole_only, (taken, whole_only)
    # a batch without a one-token sequence: the same launch with or without the hybrid
    for H, lengths in [*MIXED_NO_ONES, *[(24, [4096]), (80, [65536])]]:
        cu = _cu(lengths)
        assert (
            _hybrid_launch(cu, H, arch, SMS[arch], cu[-1])[:6]
            == _native_launch(cu, H, arch, SMS[arch], cu[-1])[:6]
        )


MIXED_NO_ONES = [(3, [65, 129, 8192, 8192]), (24, [5000] * 7), (40, [256] * 64)]


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_hybrid_takes_the_decode_heavy_batches(arch):
    """Under the calibrated constants: an all-one-token batch runs no prefill launch; decode-heavy batches whose gain
    holds under slowly decaying gates and exceeds the hybrid's host time take the hybrid; those whose gain needs
    saturated cuts (one 1K prefill beside 64 one-token sequences at 20 / 24 heads: about 0.83x / 0.93x under the
    no-saturation scenario) or is below the host time (a 1K prefill beside 16 / 32 one-token sequences at 40 / 24
    heads) do not; every union batch follows the rule."""
    for d, H in ((64, 20), (1280, 80)):
        launch = _hybrid_launch(_cu([1] * d), H, arch, SMS[arch], d)
        assert (launch.grid, launch.num_rows, launch.candidate) == (
            0,
            d,
            loader.V6_HYBRID,
        )
    taken = set()
    for name, (H, lengths) in UNION.items():
        cu, total = _cu(lengths), sum(lengths)
        launch = _hybrid_launch(cu, H, arch, SMS[arch], total)
        expected = _hybrid_expected(cu, total, H, arch, SMS[arch])
        assert (launch.num_rows > 0) == (expected is not None), name
        if expected is not None:
            assert launch.num_rows == lengths.count(1), name
            taken.add(name)
    assert (
        not {"A_H20_L1024_d64", "A_H24_L1024_d64", "A_H40_L1024_d16", "A_H24_L1024_d32"}
        & taken
    ), sorted(taken)
    for H, L, d in ((80, 1024, 64), (80, 2048, 64), (40, 1024, 64), (40, 2048, 64)):
        cu = _cu([1] * d + [L])
        assert _hybrid_launch(cu, H, arch, SMS[arch], cu[-1]).num_rows == d, (H, L, d)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_a_form_without_a_prefill_rows_program_takes_no_hybrid(arch):
    """``hybrid=True`` on a state form whose route ships no prefill-rows program for the call's n is the whole-batch
    launch (the call's options decide, never the batch)."""
    cu = _cu([1] * 64)
    kw = dict(
        num_heads=20, sm_count=SMS[arch], arch=arch, total_tokens=cu[-1], hybrid=True
    )
    assert loader.prefill_v6_launch(cu, num_householder=N_HH, **kw).num_rows == 64
    other = next(
        x for x in (1, 2, 4) if x not in loader.prefill_rows_householders(arch)
    )
    launch = loader.prefill_v6_launch(cu, num_householder=other, **kw)
    assert (
        launch.num_rows == 0
        and launch[:6]
        == loader.prefill_v6_launch(
            cu, num_householder=other, **{**kw, "hybrid": False}
        )[:6]
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_each_state_form_has_its_prefill_rows_program(arch):
    """Every state dtype of the Blackwell prefill has a prefill-rows program of n = 3 on SM100 / SM103, so the hybrid
    depends on the call's options (state dtype, n) only; the program's build is the record's."""
    assert loader.prefill_rows_householders(arch) == {N_HH}
    names = set()
    for dtype in ("f32", "bf16", "f16"):
        name = loader.prefill_rows_module(arch, dtype)
        assert name is not None
        record = loader.MODULES[name]
        assert record["build"].get("state_dtype", "f32") == dtype
        assert record["build"]["prefill_rows"] and not record["build"]["use_qk_l2norm"]
        assert record["grid_rule"] == {"ctas_per_state": 1, "kind": "state_heads"}
        # the program binds the prefill's operand names, each to itself
        assert all(key == value for key, value in record["logical"].items()), name
        assert {"row_seq", "row_tok", "cu_seqlens", "flags"} <= set(
            record["logical"]
        ), name
        names.add(name)
    assert names == set(loader.ROUTES[arch][loader.PREFILL_ROWS_ROUTE])
    assert loader.prefill_rows_module("sm_90a") is None


def _e2_launch(lengths, H, arch, mode, monkeypatch):
    monkeypatch.setattr(loader, "E2_MODE", mode)
    loader.clear_plan_caches()
    cu = _cu(lengths)
    return loader.prefill_v6_launch(
        cu, total_tokens=cu[-1], hybrid=False, **_kw(H, arch)
    )


def _e2_lists(launch):
    """The per-CTA rows of a split launch's item table (the csr offsets after the rows)."""
    w = array.array("i", launch.words)
    count, grid = launch.num_items, launch.grid
    rows = [tuple(w[4 * i : 4 * i + 4]) for i in range(count)]
    offsets = w[4 * count : 4 * count + grid + 1]
    return [rows[offsets[b] : offsets[b + 1]] for b in range(grid)], w


def _e2_wsw_at(w, count, grid):
    """The index of ``wsw`` in a dual table's words ``w`` (``count`` rows, ``grid`` CTAs): after the rows, the csr
    offsets and the plan guard (its count word, the planned offsets and one more word)."""
    guard_at = 4 * count + grid + 1
    return guard_at + w[guard_at] + 2


def _e2_window_of(cu, wsw):
    """The SLOW-GATE PROBE's window of the offsets ``cu`` under the switch need ``wsw``: the first token of the
    longest sequence (the first of them) and the tokens of its mode window (min(wsw, E2_PROBE_CHUNKS) chunks within
    the sequence)."""
    lens = [b - a for a, b in itertools.pairwise(cu)]
    q = lens.index(max(lens))
    pm = min(wsw, loader.E2_PROBE_CHUNKS)
    return [cu[q], min((pm * 64 + N_HH - 1) // N_HH, lens[q])]


def _e2_loads_of(w, count, grid, bt):
    """The probe words a dual table (words ``w``, ``count`` rows, ``grid`` CTAs) should hold after its ``wsw``, but for
    the window (words 3 - 4, zero here): K (the most ALT_FAST / ALT_SLOW rows of a CTA), the forced layout's time (per
    CTA its ALT_ANY and ALT_SLOW rows) times (100 + E2_FORCE_PERCENT) / 100, then per CTA the cost of its ALT_ANY rows,
    then per CTA K entries (``cost << 8 | slow << 7 | head`` in row order, then 0)."""
    shift, c = loader.E2_KIND_SHIFT, bt.costs
    offsets = w[4 * count : 4 * count + grid + 1]
    bases, ents, top = [], [], 0
    for b in range(grid):
        base = forced = 0
        mine = []
        for i in range(offsets[b], offsets[b + 1]):
            q, hw, cut, span = w[4 * i : 4 * i + 4]
            kind = (hw & 0xFFFFFFFF) >> shift
            if kind == loader.E2_KIND_SLOW:
                x = loader._e2_row_cost(c, bt.chunks[q], cut, span, loader.E2_W_SLOW)
                forced += x
                mine.append(x << 8 | 128 | (hw & 0xFFFF))
            else:
                x = loader._v6_split_row_cost(
                    (q, hw & 0xFFFF, cut, span), bt.chunks[q], bt.lens[q], N_HH, c
                )
                if kind == loader.E2_KIND_ANY:
                    base += x
                else:
                    mine.append(x << 8 | (hw & 0xFFFF))
        bases.append(base)
        ents.append(mine)
        top = max(top, base + forced)
    K = max(len(e) for e in ents)
    return (
        [K, top * (100 + loader.E2_FORCE_PERCENT) // 100, 0, 0]
        + bases
        + [x for e in ents for x in e + [0] * (K - len(e))]
    )


def _e2_forces_of(loads, grid):
    """Whether the probe words ``loads`` (``_e2_loads_of``) let the probe's load model force: some CTA's ALT_ANY cost
    plus, per head, the larger of the summed costs of its ALT_FAST and its ALT_SLOW entries there (the most loaded
    per-head layout of that CTA over every slow-head set) above the forced time ``loads[1]``."""
    K, top = loads[0], loads[1]
    for b in range(grid):
        fast, slow = collections.Counter(), collections.Counter()
        for e in loads[4 + grid + b * K : 4 + grid + (b + 1) * K]:
            if e:
                (slow if e & 128 else fast)[e & 127] += e >> 8
        if (
            loads[4 + b] + sum(max(fast[h], slow[h]) for h in set(fast) | set(slow))
            > top
        ):
            return True
    return False


@pytest.mark.usefixtures("plan_alone", "seq_slots_off")
@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_native_slow_gate_layout_is_the_python_one(arch, monkeypatch):
    """The native chooser's slow-gate pass (``prefill_v6_launch`` with V6_NATIVE_E2) gives ``_e2_apply``'s table of
    the chooser's launch bit for bit (or both stay outside the band), modes auto and force, plain and hybrid calls,
    on the union set and the request's batches and on random batches of long sequences of any H and SM count, with
    the band of record and a band of 0 % (more batches in it).  Without the SEQUENCE SLOTS, which replace the
    pass on the batches they take."""
    _native()
    alt = loader.e2_alt_program(arch)
    batches = [
        (_cu(lengths), _cu(lengths)[-1], H, SMS[arch]) for H, lengths in _all_batches()
    ]
    union = len(batches)
    batches += list(_stress_batches(23 + len(arch), 1500))
    seen = taken = hybrid_seen = 0
    for at, (cu, total, H, sm) in enumerate(batches):
        for hybrid in (False, True) if at < union + 300 else (False,):
            monkeypatch.setattr(loader, "E2_MODE", "off")
            loader.clear_plan_caches()
            plain = loader.prefill_v6_launch(
                cu, total_tokens=total, hybrid=hybrid, **_kw(H, arch, sm)
            )
            if not plain.split or plain.rows_name is not None:
                continue  # a block launch, or one-token rows of a hybrid: no slow-gate pass
            for mode, band in (
                ("auto", loader.E2_BAND_PERCENT),
                ("auto", 0),
                ("force", loader.E2_BAND_PERCENT),
            ):
                monkeypatch.setattr(loader, "E2_MODE", mode)
                monkeypatch.setattr(loader, "E2_BAND_PERCENT", band)
                monkeypatch.setattr(
                    loader,
                    "_V6_NATIVE_PARAM_PARTS_E2",
                    loader._v6_native_param_parts_e2(loader._e2_native_params()),
                )
                loader.clear_plan_caches()
                got = loader.prefill_v6_launch(
                    cu, total_tokens=total, hybrid=hybrid, **_kw(H, arch, sm)
                )
                ref = loader._e2_apply(
                    tuple(cu),
                    H,
                    N_HH,
                    sm,
                    arch,
                    total,
                    plain.grid,
                    plain.num_items,
                    plain.words,
                    plain.flags,
                )
                case = (cu, total, H, sm, mode, band, hybrid)
                if ref is None:
                    assert got == plain, case
                else:
                    suffix = "/e2f" if mode == "force" else "/e2"
                    assert got == plain._replace(
                        name=alt,
                        candidate=plain.candidate + suffix,
                        grid=ref[0],
                        num_items=ref[1],
                        words=ref[2],
                        flags=ref[3],
                    ), case
                seen += 1
                taken += ref is not None
                hybrid_seen += hybrid and ref is not None
    assert seen and taken and hybrid_seen, (seen, taken, hybrid_seen)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_slow_gate_layout_holds_both_layouts_of_each_long_sequence(
    arch, monkeypatch
):
    """A launch in the slow-gate band (cake_jit SLOW-GATE LAYOUT) runs the alt program on a dual table: the plan's
    rows (a long sequence's tagged ALT_FAST), then one ALT_SLOW row per CTA at most; the slow rows of each (long
    sequence, head) cover its chunks once from cut 0; the table ends with the plan guard and the switch need (at least
    E2_WSW_MIN) and THE TABLE'S TAIL (the probe's words and flag where every slow row starts its sequence, else four
    zero words and no flag). The plan's rows keep the plan's CTA order. Outside the band the launch is the plan's,
    untagged. A batch of a whole-sequence class (E2_WHOLE) holds both layouts of its
    multi-token sequence the same way."""
    shift, mask = loader.E2_KIND_SHIFT, (1 << 16) - 1
    seen = probed = unprobed = 0
    for name, H, lengths in WORKLOADS:
        off = _e2_launch(lengths, H, arch, "off", monkeypatch)
        auto = _e2_launch(lengths, H, arch, "auto", monkeypatch)
        if not auto.candidate.endswith("/e2"):
            assert auto == off, name
            continue
        seen += 1
        assert (
            auto.name == loader.e2_alt_program(arch)
            and loader.MODULES[auto.name]["build"]["alt"] == "warm"
        )
        plain, w_off = _e2_lists(off)
        dual, w = _e2_lists(auto)
        at = _e2_wsw_at(w, auto.num_items, auto.grid)
        cu = _cu(lengths)
        bt = loader._V6Batch(
            tuple(_cu(lengths)), H, N_HH, SMS[arch], arch, sum(lengths)
        )
        if w[at] == 0:
            # Plain-alt fast-scan route for long non-E2 split launches (max_chunks >= E2_PLAIN_ALT_MIN_CHUNKS):
            # same rows and grid as off, wsw = 0, four zero tail words, no probe flag
            assert max(bt.chunks) >= loader.E2_PLAIN_ALT_MIN_CHUNKS, name
            assert auto.grid == off.grid and dual == plain, name
            assert list(w[at + 1 :]) == [0] * loader.E2_PROBE_HEAD, name
            assert not auto.flags & loader.V6_FLAG_E2_PROBE, name
            assert list(
                w[at - (len(w_off) - 4 * off.num_items - off.grid - 1) : at]
            ) == list(w_off[4 * off.num_items + off.grid + 1 :]), name
            continue
        assert w[at] >= loader.E2_WSW_MIN and auto.grid >= off.grid, name
        # THE TABLE'S TAIL after the switch need: a whole-sequence dual table, or a split dual table with at least
        # E2_SPLIT_PROBE_MIN_ROWS slow-gate rows, whose load model can force (``_e2_forces_of``) carries the probe's
        # words (K, the forced time, the mode window of the longest sequence, the rows' load words: the table's last
        # words) and its launch the probe flag; any other table four zero words (no window), no flag
        slow_rows = [r for x in dual for r in x if r[1] >> shift == loader.E2_KIND_SLOW]
        can_probe = all(r[2] == 0 for r in slow_rows) or (
            len(slow_rows) >= loader.E2_SPLIT_PROBE_MIN_ROWS
        )
        loads = _e2_loads_of(w, auto.num_items, auto.grid, bt)
        if can_probe and _e2_forces_of(loads, auto.grid):
            probed += 1
            loads[2:4] = _e2_window_of(cu, w[at])
            assert list(w[at + 1 :]) == loads, name
            assert len(w) == at + 5 + auto.grid * (w[at + 1] + 1), name
            assert auto.flags & loader.V6_FLAG_E2_PROBE, name
        else:
            unprobed += 1
            assert list(w[at + 1 :]) == [0] * loader.E2_PROBE_HEAD, name
            assert not auto.flags & loader.V6_FLAG_E2_PROBE, name
        assert list(
            w[at - (len(w_off) - 4 * off.num_items - off.grid - 1) : at]
        ) == list(w_off[4 * off.num_items + off.grid + 1 :]), name
        bt = loader._V6Batch(
            tuple(_cu(lengths)), H, N_HH, SMS[arch], arch, sum(lengths)
        )
        whole = loader._e2_whole(bt)
        long = (
            {
                q
                for q in range(len(lengths))
                if bt.chunks[q] > loader.V6_NEAR_START_CHUNKS
            }
            if whole is None
            else {whole}
        )
        slow = {}
        for b in range(auto.grid):
            mine = dual[b]
            kinds = [row[1] >> shift for row in mine]
            assert kinds.count(loader.E2_KIND_SLOW) <= 1, (name, b)
            plan_rows = [
                (r[0], r[1] & mask, r[2], r[3])
                for r in mine
                if r[1] >> shift != loader.E2_KIND_SLOW
            ]
            assert plan_rows == (plain[b] if b < off.grid else []), (name, b)
            for row, kind in zip(mine, kinds, strict=True):
                assert (kind == loader.E2_KIND_ANY) == (
                    row[0] not in long
                ) or kind == loader.E2_KIND_SLOW, name
                if kind == loader.E2_KIND_SLOW:
                    slow.setdefault((row[0], row[1] & mask), []).append(
                        (row[2], row[3])
                    )
        bt = loader._V6Batch(
            tuple(_cu(lengths)), H, N_HH, SMS[arch], arch, sum(lengths)
        )
        assert set(slow) == {(q, h) for q in long for h in range(H)}, name
        for (q, _h), cuts in slow.items():
            cuts.sort()
            assert cuts[0][0] == 0 and all(
                a + s == c for (a, s), (c, _) in itertools.pairwise(cuts)
            ), name
            assert cuts[-1][0] + cuts[-1][1] >= bt.chunks[q], name
    assert seen, "no workload in the slow-gate band"
    assert probed, (probed, unprobed)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_whole_sequence_layout_of_its_classes(arch, monkeypatch):
    """A split launch of a batch of a whole-sequence class (E2_WHOLE: heads, the length of its one multi-token sequence
    and its count of 1-token sequences) holds, after the plan's rows, one ALT_SLOW row per head ``(seq, head, 0,
    chunks)`` on the CTAs of least load of the 1-token rows (then index), its switch need E2_WHOLE_WSW, whole calls
    and hybrid ones; under "force" the plan's rows of that sequence are dropped and the switch need is 0. A batch just
    outside a class takes no whole-sequence layout."""
    shift, mask = loader.E2_KIND_SHIFT, (1 << 16) - 1
    inside = [
        (heads, length, d)
        for heads, length, least, most in loader.E2_WHOLE
        for d in sorted({least, (least + most) // 2, most})
    ]
    outside = [
        (heads, length, d)
        for heads, length, least, most in loader.E2_WHOLE
        for d in (least - 1, most + 1)
        if d >= 0
    ] + [(heads + 4, length, least) for heads, length, least, _most in loader.E2_WHOLE]
    seen = 0
    for heads, length, d in inside + outside:
        lengths = [1] * d + [length]
        cu = _cu(lengths)
        bt = loader._V6Batch(tuple(cu), heads, N_HH, SMS[arch], arch, cu[-1])
        q = len(lengths) - 1
        assert (loader._e2_whole(bt) == q) == ((heads, length, d) in inside)
        for hybrid in (False, True):
            off = _e2_launch_h(lengths, heads, arch, "off", hybrid, monkeypatch)
            if not off.split or off.rows_name is not None:
                continue
            auto = _e2_launch_h(lengths, heads, arch, "auto", hybrid, monkeypatch)
            if (heads, length, d) not in inside:
                if (
                    bt.chunks[q] <= loader.V6_NEAR_START_CHUNKS
                ):  # no long sequence either
                    assert auto == off, (heads, length, d, hybrid)
                continue
            seen += 1
            force = _e2_launch_h(lengths, heads, arch, "force", hybrid, monkeypatch)
            plain, w_off = _e2_lists(off)
            load = [
                sum(
                    loader._v6_split_row_cost(
                        r, bt.chunks[r[0]], bt.lens[r[0]], N_HH, bt.costs
                    )
                    for r in x
                    if r[0] != q
                )
                for x in plain
            ] + [0] * (SMS[arch] - off.grid)
            ctas = sorted(range(SMS[arch]), key=lambda b: (load[b], b))[:heads]
            for launch, mode in ((auto, "auto"), (force, "force")):
                assert launch.candidate == off.candidate + (
                    "/e2" if mode == "auto" else "/e2f"
                )
                assert launch.name == loader.e2_alt_program(arch)
                dual, w = _e2_lists(launch)
                at = _e2_wsw_at(w, launch.num_items, launch.grid)
                assert w[at] == (loader.E2_WHOLE_WSW if mode == "auto" else 0)
                # the probe's words and flag where its load model can force: every class of H 80 (some CTA holds a
                # slow-gate row beside another head's plan rows), not the class of H 24 (its slow-gate rows' CTAs hold
                # no other head's rows: only a call whose every head is slow would force); the force table runs its
                # slow rows whatever the gates: no probe, four zero words
                loads = _e2_loads_of(w, launch.num_items, launch.grid, bt)
                if mode == "auto" and heads == 80:
                    assert _e2_forces_of(loads, launch.grid)
                    assert list(w[at + 3 : at + 5]) == _e2_window_of(cu, w[at])
                    assert launch.flags & loader.V6_FLAG_E2_PROBE
                elif mode == "auto":
                    assert heads == 24 and not _e2_forces_of(loads, launch.grid)
                    assert list(w[at + 1 :]) == [0] * loader.E2_PROBE_HEAD
                    assert not launch.flags & loader.V6_FLAG_E2_PROBE
                else:
                    assert list(w[at + 1 :]) == [0] * loader.E2_PROBE_HEAD
                    assert not launch.flags & loader.V6_FLAG_E2_PROBE
                slow = {}
                for b, mine in enumerate(dual):
                    kept = [
                        (r[0], r[1] & mask, r[2], r[3])
                        for r in mine
                        if r[1] >> shift != loader.E2_KIND_SLOW
                    ]
                    want = plain[b] if b < off.grid else []
                    if mode == "force":
                        want = [r for r in want if r[0] != q]
                    assert kept == want, (heads, length, d, b)
                    for r in mine:
                        kind = r[1] >> shift
                        assert kind == (
                            loader.E2_KIND_SLOW
                            if r[1] >> shift == loader.E2_KIND_SLOW
                            else loader.E2_KIND_FAST
                            if r[0] == q
                            else loader.E2_KIND_ANY
                        )
                        if kind == loader.E2_KIND_SLOW:
                            slow[r[1] & mask] = (b, r)
                assert sorted(slow) == list(range(heads))
                for h, (b, r) in slow.items():
                    assert b == ctas[h] and r[0] == q and r[2:] == (0, bt.chunks[q])
    assert seen, "no whole-sequence batch took a split launch"


def _e2_launch_h(lengths, H, arch, mode, hybrid, monkeypatch):
    monkeypatch.setattr(loader, "E2_MODE", mode)
    loader.clear_plan_caches()
    cu = _cu(lengths)
    return loader.prefill_v6_launch(
        cu, total_tokens=cu[-1], hybrid=hybrid, **_kw(H, arch)
    )


# SEQUENCE SLOTS: batches of several cut sequences (the union's C rows and nearby shapes)
SEQ_SLOT_BATCHES = [
    (80, [36864, 28672]),
    (10, [36864, 28672]),
    (20, [36864, 28672]),
    (40, [36864, 28672]),
    (80, [28672, 36864]),
    (80, [32768, 32768]),
    (96, [24576, 24576]),
    (64, [36864, 16384, 12288]),
    (80, [20000, 20000, 20000]),
]


def _seq_slot_cases(arch):
    for H, lengths in SEQ_SLOT_BATCHES:
        yield H, lengths, SMS[arch]
    rng = random.Random(31 + len(arch))
    for _ in range(60):
        N = rng.choice((2, 2, 3, 4))
        H = rng.choice((8, 10, 20, 40, 64, 80, 96, 128))
        sm = rng.choice((SMS[arch], 132, 148, 152))
        yield H, [rng.randrange(4096, 40000) for _ in range(N)], sm


@pytest.mark.usefixtures("plan_alone")
@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(SMS))
def test_cut_batches_take_the_sequence_slots(arch, monkeypatch):
    """SEQUENCE SLOTS: a pick that cuts every sequence of a batch of two or more (V8-BAL slots or spans) runs one slot size for all
    sequences, one full slot of one sequence per CTA (its cut-0 pieces
    first) and the remainders on the last CTA: every chunk of every (sequence, head) exactly once, at most one cut
    piece per CTA but the last, the grid within the SM count, the near-start rule; the native chooser launches the
    Python plan bit for bit, and SEQ_SLOTS_MODE "off" keeps the pick's plan."""
    native = loader._v6_native_module()
    taken = 0
    for H, lengths, sm in _seq_slot_cases(arch):
        cu = _cu(lengths)
        batch = loader._v6_batch(cu, H, N_HH, sm, arch, None)
        bt = loader._V6Batch(*batch)
        pick = loader._v6_choose(bt)
        name, plan, sq = loader._v6_reference_sq(*batch)
        wide = len(lengths) > 1 and all(
            isinstance(pick, loader._V6Split) and pick.dec[c][0] != 1 for c in bt.chunks
        )
        if (H, lengths) in SEQ_SLOT_BATCHES and sm == SMS[arch]:
            assert sq, (H, lengths, sm)
        if not sq:
            assert plan == pick.plan(), (H, lengths, sm)
            continue
        assert wide, (H, lengths, sm)
        taken += 1
        assert plan.split and 1 <= plan.grid <= sm
        ctas = _cta_lists(plan)
        covered = {}
        slot = -plan.rows[0][3]
        for b, rows in enumerate(ctas):
            kinds = [r[2] != 0 for r in rows]
            assert kinds == sorted(kinds), (H, lengths, b)
            if b < plan.grid - 1:
                assert sum(kinds) <= 1 and len({r[0] for r in rows}) == 1, (
                    H,
                    lengths,
                    b,
                )
            for q, h, cut, span in rows:
                assert span == -slot and 0 <= cut < bt.chunks[q]
                covered.setdefault((q, h), []).append(cut)
        for q, chunks in enumerate(bt.chunks):
            pad = loader.split_align(N_HH) * (-(-chunks // loader.split_align(N_HH)))
            for h in range(H):
                # the pieces of (q, h) start at 0 and at the slot boundaries inside the head
                want = [0] + [
                    k * slot - h * pad
                    for k in range(1, (H * pad) // slot + 1)
                    if h * pad < k * slot < h * pad + chunks
                ]
                assert sorted(covered[(q, h)]) == want, (H, lengths, q, h)
        assert not loader.prefill_v6_record_cuts(cu, **_kw(H, arch, sm))
        if native is not None:
            loader.clear_plan_caches()
            assert loader.prefill_v6_plan(cu, **_kw(H, arch, sm)) == plan
            launch = _native_launch(cu, H, arch, sm, cu[-1])
            assert launch.candidate == name + "/sq" and launch.flags == 0
            words = array.array("i", launch.words).tolist()
            assert words == list(loader.v6_item_words(arch, plan, cu))
            hybrid = loader.prefill_v6_launch(
                cu, total_tokens=cu[-1], hybrid=True, **_kw(H, arch, sm)
            )
            assert hybrid[:6] == launch[:6] and hybrid.flags == 0
        monkeypatch.setattr(loader, "SEQ_SLOTS_MODE", "off")
        loader.clear_plan_caches()
        assert loader._v6_reference_sq(*batch)[1:] == (pick.plan(), False)
        if native is not None:
            assert loader.prefill_v6_plan(cu, **_kw(H, arch, sm)) == pick.plan()
            assert not _native_launch(cu, H, arch, sm, cu[-1]).candidate.endswith("/sq")
        monkeypatch.setattr(loader, "SEQ_SLOTS_MODE", "auto")
        loader.clear_plan_caches()
    assert taken >= len(SEQ_SLOT_BATCHES), taken


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "arch,sm,pieces", [("sm_100a", 148, 3), ("sm_103a", 152, 3), ("sm_107a", 212, 5)]
)
def test_checkpoint_prefix_layout(arch, sm, pieces):
    """Check the two item tables, workspace reuse and an incomplete final block."""
    split = cake_package("cake_gdp", "cake_checkpoint_split")
    heads = 40
    for total in (8192, 8193, 16383, 16384, 32769, 131071, 262144):
        seed, suffix, prefix, span = split._plans(arch, sm, total, heads)
        assert 0 < seed.grid == suffix.grid == pieces * heads <= sm
        assert prefix + pieces * span == total // 64
        # The leading states and inverse scratch occupy disjoint ranges.
        scratch = (pieces - 1) * heads * span * 3 * 8192
        assert scratch <= (total // 64 - prefix) * heads * 64 * 128 * 4
        items = array.array("i", seed.words)
        start = seed.grid * 4 + 3
        assert list(items[start : start + 4]) == [heads, 2, 0, pieces]
        for h in range(heads):
            pos = start + 4 + h * 3
            leading, inner, count = items[pos : pos + 3]
            assert count == pieces
            assert list(items[4 * leading : 4 * leading + 4]) == [
                0,
                h | loader.ZX_S0_BIT,
                0,
                prefix,
            ]
            for p in range(1, pieces):
                idx = 4 * (inner + p - 1)
                assert list(items[idx : idx + 4]) == [
                    0,
                    h | loader.ZX_ZI_BIT,
                    prefix + (p - 1) * span,
                    span,
                ]
        table = array.array("i", suffix.words)
        bases = [prefix + i * span for i in range(pieces)]
        assert list(table[-pieces:]) == bases
        assert list(table[-2 * pieces - 1 : -pieces]) == [
            *(base * 64 for base in bases),
            total,
        ]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "arch,sm", [("sm_100a", 148), ("sm_103a", 152), ("sm_107a", 212)]
)
def test_isolated_checkpoint_layout(arch, sm):
    split = cake_package("cake_gdp", "cake_checkpoint_split")
    for total in (16384, 16385, 32768, 65535, 131071, 262144):
        dense = split._plans(arch, sm, total, 40)[0]
        seed, suffix, prefix, span = split._plans(arch, sm, total, 1)
        n = seed.grid
        assert 3 <= n == suffix.grid <= dense.grid
        assert prefix + n * span == total // 64
        assert 0 < prefix <= 2 * span
        offset = dense.flag_at - seed.flag_at
        assert offset >= 0 and offset % 1024 == 0
        assert seed.flag_bytes <= dense.flag_bytes
        assert offset + seed.cws_bytes <= dense.cws_bytes
        for program in (seed, suffix):
            # The probe inserts the physical head in the low bits of each row.
            rows = array.array("i", program.words)
            assert all((h & 65535) == 0 for h in rows[1 : 4 * n : 4])
