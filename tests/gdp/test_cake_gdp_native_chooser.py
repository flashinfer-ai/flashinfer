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

"""The native Cake GDP prefill chooser against the Python chooser.

Relocated from tests/cpu/gdp/test_cake_gdp_prefill_bw_plan.py: comparing the
choosers loads the native planner module, whose JIT build requires a visible
GPU (it reads the target arch off the device), so the test could never execute
from tests/cpu, whose tree must run without one. The batch helpers below are
copies of the planning file's; keep them in sync when the acceptance set
changes.
"""

from __future__ import annotations

import array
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


def _all_batches():
    yield from ((H, lengths) for _name, H, lengths in WORKLOADS)
    yield from UNION.values()
    yield from itertools.product((1, 3, 10, 24, 80), MIXED)
    yield from RANDOM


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
@pytest.mark.parametrize("arch", sorted(SMS))
def test_the_native_chooser_is_the_python_chooser(arch):
    """The native chooser launches the Python chooser's pick, plan and item words bit for bit: on the union set, the
    request's and the mixed batches, and 1500 random batches of any H and SM count."""
    _native()
    batches = [
        (_cu(lengths), _cu(lengths)[-1], H, SMS[arch]) for H, lengths in _all_batches()
    ]
    batches += list(_stress_batches(11 + len(arch), 1500))
    for cu, total, H, sm in batches:
        loader.clear_plan_caches()
        kw = dict(
            num_heads=H,
            num_householder=N_HH,
            sm_count=sm,
            arch=arch,
            total_tokens=total,
        )
        ref = loader.prefill_v6_plan_reference(cu, **kw)
        pick = loader.prefill_v6_plan_choice(cu, **kw)
        sq = loader._v6_reference_sq(*loader._v6_batch(cu, H, N_HH, sm, arch, total))[2]
        assert loader.prefill_v6_plan(cu, **kw) == ref, (cu, total, H, sm)
        launch = _native_launch(cu, H, arch, sm, total)
        assert (launch.candidate, launch.split, launch.grid, launch.num_items) == (
            pick + ("/sq" if sq else ""),
            ref.split,
            ref.grid,
            len(ref.rows),
        ), (cu, total, H, sm)
        assert launch.name == loader.selected_v6_module(arch, ref)
        words = array.array("i", launch.words).tolist()
        assert words == list(loader.v6_item_words(arch, ref, cu)), (cu, total, H, sm)
        tensor = _native_launch(torch.tensor(cu, dtype=torch.int32), H, arch, sm, total)
        assert tensor.words == launch.words
        record = loader.prefill_v6_record_cuts(cu, **kw)
        want = loader.V6_FLAG_RECORD_CUTS if record else 0
        assert launch.flags == want, (cu, total, H, sm)
        assert tensor.flags == launch.flags
