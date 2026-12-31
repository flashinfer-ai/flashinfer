"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

The ZX ROUTE of the Cake GDP Blackwell prefill (no GPU): the switch (off unless asked), the class match and the
classes' cover of the slow-gate rows, the ZX program's table (the native ``zx_table`` bit for bit the Python
``_zx_table``, every schedule and layout) and the launch of a routed batch.
"""

from __future__ import annotations

import array
import os
import random

import pytest

from tests.cake.test_helpers.cake_package import cake_package

loader = cake_package("cake_gdp", "cake_jit")

SMS = {"sm_100a": 148, "sm_103a": 152}  # B200 / GB300
ARCHES = tuple(SMS)
# the slow-gate rows the classes cover: (heads, long sequence length, 1-token sequences)
SLOW_ROWS = (
    (10, 8192, 0),
    (10, 8192, 1),
    (10, 8192, 4),
    (10, 16384, 0),
    (10, 16384, 1),
    (10, 16384, 4),
    (10, 32768, 0),
    (10, 32768, 1),
    (20, 1024, 0),
    (20, 2048, 0),
    (20, 2048, 1),
    (20, 4096, 0),
    (20, 4096, 1),
    (20, 8192, 0),
    (20, 8192, 1),
    (20, 16384, 0),
    (24, 1024, 0),
    (24, 2048, 0),
    (24, 2048, 1),
    (24, 4096, 0),
    (24, 4096, 1),
    (24, 8192, 0),
    (24, 16384, 0),
    (40, 2048, 0),
    (40, 4096, 0),
)


@pytest.fixture
def route_on():
    """ZX ROUTE on for the test (the registry's switch), as it was afterwards."""
    was = loader._ZX_ON
    loader.set_zx_route(True)
    yield
    loader.set_zx_route(was)


def _cu(lengths):
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    return cu


def _bytes(cu):
    return array.array("q", cu).tobytes()


def test_the_route_is_on_unless_turned_off():
    assert loader._ZX_ON is (os.environ.get(loader.ZX_ROUTE_ENV, "1") != "0")


def test_a_class_batch_has_no_zx_launch_with_the_route_off():
    was = loader._ZX_ON
    loader.set_zx_route(False)
    try:
        for arch in ARCHES:
            for H, L, d in SLOW_ROWS:
                cu = _cu([1] * d + [L])
                launch = loader.prefill_v6_launch(
                    cu,
                    num_heads=H,
                    num_householder=3,
                    sm_count=SMS[arch],
                    arch=arch,
                    total_tokens=cu[-1],
                )
                assert launch.zx is None and not launch.candidate.endswith("/zx")
    finally:
        loader.set_zx_route(was)


@pytest.mark.parametrize("arch", [*ARCHES, "sm_107a"])
def test_every_class_names_a_routed_zx_program(arch):
    programs = loader._ZX_PROGRAMS[arch]
    assert programs, arch
    for key, name in programs.items():
        build = loader.MODULES[name]["build"]
        assert (
            build["zi"] == "exact"
            and build["zx_route"] is True
            and not build.get("split_items")
        )
        assert loader.v6_state_form(name) == ("f32", False)
        # a multi-item program (zx_mi) only under its key
        assert bool(build.get("zx_mi")) == bool(key & loader.ZX_MI), (key, name)
        assert build["zx_ns"] == key % loader.ZX_MI, (key, name)
    for cls in loader.ZX_CLASSES[arch]:
        assert len(cls) == 12 and loader._zx_key(cls) in programs, cls
        assert cls[8] in (loader.ZX_SCHED_RR, loader.ZX_SCHED_LS, loader.ZX_SCHED_SG), (
            cls
        )
    # a routed program is never the plan's program
    assert not set(programs.values()) & set(loader.v6_route_builds(arch).values())


def test_the_multi_item_end_times_are_the_search():
    """Every ZX_MI_ENDS entry is ``_zx_mi_end`` of its class, SM count and block count (bit for bit), and every
    cached class has its entry at the device SM count. H40 on SM100, SM103 and SM107 uses the online search."""
    for (arch, *key, sm), (b0, ends) in loader.ZX_MI_ENDS.items():
        cls = next(c for c in loader.ZX_CLASSES[arch] if list(c[:4]) == key)
        assert cls[11] & loader.ZX_MI and sm == SMS[arch], (arch, key, sm)
        H = cls[0]
        m, D = divmod(sm - H, H)
        assert b0 == -(-cls[1] // 64) and b0 + len(ends) - 1 == -(-cls[2] // 64), (
            arch,
            key,
        )
        for i, e in enumerate(ends):
            assert loader._zx_mi_end(D, H, m, b0 + i, cls, arch) == e, (
                arch,
                key,
                b0 + i,
            )
    for arch, classes in loader.ZX_CLASSES.items():
        for c in classes:
            if not c[11] & loader.ZX_MI:
                continue
            if arch in ("sm_100a", "sm_103a", "sm_107a") and c[0] == 40:
                shared, singles = {
                    "sm_100a": (28, 2),
                    "sm_103a": (32, 2),
                    "sm_107a": (52, 3),
                }[arch]
                for blocks in range(-(-c[1] // 64), -(-c[2] // 64) + 1):
                    end = loader._zx_mi_end(shared, 40, singles, blocks, c, arch)
                    assert end is not None
            else:
                assert (arch, *c[:4], SMS[arch]) in loader.ZX_MI_ENDS, (arch, c)


@pytest.mark.parametrize("arch,sm", [("sm_100a", 148), ("sm_103a", 152)])
def test_two_single_segments_can_own_both_chain_roles(arch, sm, route_on):
    """The remaining CTAs take two segments and never wait on a role they own."""
    for length in (14337, 16384, 18432):
        launch = loader.prefill_v6_launch(
            [0, length], num_heads=40, num_householder=3, sm_count=sm, arch=arch
        )
        zx = launch.zx
        assert zx.name == loader._ZX_PROGRAMS[arch][loader.ZX_MI | 2]
        assert 120 < zx.grid <= sm and zx.grid < zx.num_items <= 2 * zx.grid
        heads, ns, _, _, _, roles = _tiles(zx)
        assert (heads, ns) == (40, 2)
        assert all(r == -1 for r in roles[: zx.num_items - zx.grid])
        assert sorted(r for r in roles if r >= 0) == [
            (h << 8) | s for h in range(heads) for s in range(ns)
        ]


@pytest.mark.parametrize(
    "length", [8192, 10241, 14337, 16384, 18433, 24576, 24577, 32768]
)
def test_sm107_multi_item_grid(length, route_on):
    arch = "sm_107a"
    cls = next(
        c for c in loader.ZX_CLASSES[arch] if c[0] == 40 and c[1] <= length <= c[2]
    )
    plan = loader.prefill_v6_launch(
        [0, length], num_heads=40, num_householder=3, sm_count=212, arch=arch
    )
    zx = plan.zx
    assert zx is not None and zx.name == loader._ZX_PROGRAMS[arch][loader.ZX_MI | 2]
    assert zx.grid == 212 and 212 < zx.num_items <= 264
    reference = loader._zx_table_mi(zx.name, arch, 40, 212, 0, [0, length], length, cls)
    assert reference is not None and bytes(zx.words) == bytes(reference.words)
    words = array.array("i", bytes(zx.words))
    rows = [words[4 * i : 4 * i + 4] for i in range(zx.num_items)]
    for h in range(40):
        spans = sorted((cut, size) for _, head, cut, size in rows if head & 65535 == h)
        cursor = 0
        for start, size in spans:
            assert start == cursor and size > 0
            cursor += size
        assert cursor == (length + 63) // 64
    roles = _tiles(zx)[-1]
    assert all(role == -1 for role in roles[: zx.num_items - zx.grid])
    assert sorted(r for r in roles if r >= 0) == [
        (h << 8) | s for h in range(40) for s in range(2)
    ]


def test_sm107_prefill_uses_native_builds(route_on):
    arch = "sm_107a"
    assert loader.prefill_route_applies(device_capability=(10, 7), num_householder=3)
    for n in (1, 2, 4):
        assert not loader.prefill_route_applies(
            device_capability=(10, 7), num_householder=n
        )
    for sm in (180, 212, 224, 256):
        plan = loader.prefill_v6_launch(
            [0, 16384], num_heads=40, num_householder=3, sm_count=sm, arch=arch
        )
        assert plan.zx is not None and plan.grid <= sm and plan.zx.grid <= sm
        for name in (plan.name, plan.zx.name):
            lib = loader.library_name(name, arch)
            entry = loader.cake_build.libraries_by_name()[lib]
            assert entry["arch"] == arch and lib.endswith("_sm_107a")
            assert entry["gencode"] == "-gencode=arch=compute_107a,code=sm_107a"


@pytest.mark.parametrize("arch", ARCHES)
def test_the_classes_cover_the_slow_gate_rows(arch):
    """Each slow-gate row (its 1-token sequences first or last) is in one class whose layout fits the device."""
    for H, L, d in SLOW_ROWS:
        for lengths in ([1] * d + [L], [L] + [1] * d):
            cu = _cu(lengths)
            hits = [
                c
                for c in loader.ZX_CLASSES[arch]
                if c[0] == H and c[1] <= L <= c[2] and c[3] <= d <= c[4]
            ]
            assert len(hits) == 1, (H, L, d, hits)
            hit = loader._zx_match(_bytes(cu), 8, H, arch, cu[-1])
            assert hit is not None and hit[1] == hits[0] and lengths[hit[0]] == L, (
                lengths,
                hit,
            )
            zx = loader.zx_launch(
                arch, H, SMS[arch], hit[0], _bytes(cu), 8, cu[-1], hit[1]
            )
            assert zx is not None and zx.grid <= SMS[arch], (H, L, d)


@pytest.mark.parametrize("arch", ARCHES)
def test_the_class_match(arch):
    for cls in loader.ZX_CLASSES[arch]:
        H, lo, hi, dmin, dmax = cls[:5]
        for L in (lo, (lo + hi) // 2, hi):
            for d in range(dmin, dmax + 1):
                for at in range(d + 1):
                    lengths = [1] * at + [L] + [1] * (d - at)
                    cu = _cu(lengths)
                    hit = loader._zx_match(_bytes(cu), 8, H, arch, cu[-1])
                    assert hit is not None and hit[0] == at and hit[1] == cls, (
                        lengths,
                        hit,
                    )
        # outside: a second long sequence, an empty sequence, a length or a 1-token count of no class
        for lengths in (
            [hi, 64],
            [hi, 0],
            [0, hi],
            [1] * dmin + [hi + 1],
            [1] * dmin + [lo - 1],
        ):
            cu = _cu(lengths)
            hit = loader._zx_match(_bytes(cu), 8, H, arch, cu[-1])
            assert hit is None or hit[1] != cls, (lengths, hit)


@pytest.mark.parametrize("arch", ARCHES)
def test_the_route_pre_check_skips_no_class(arch):
    """``_zx_may_match`` is True for every batch of a class (each class at its bounds, its 1-token sequences around the
    long one, offsets that start above 0 and a total below the last offset) and False for every batch of no class
    whose key or long-sequence length no class takes; a False never hides a match."""
    rng = random.Random(23)
    heads = sorted({c[0] for c in loader.ZX_CLASSES[arch]} | {12, 80})
    for cls in loader.ZX_CLASSES[arch]:
        H, lo, hi, dmin, dmax = cls[:5]
        for L in (lo, hi):
            for d in (dmin, dmax):
                lengths = [1] * rng.randint(0, d) + [L]
                lengths += [1] * (d + 1 - len(lengths))
                cu = _cu(lengths)
                assert loader._zx_match(_bytes(cu), 8, H, arch, cu[-1]) is not None
                assert loader._zx_may_match(_bytes(cu), 8, H, arch, cu[-1]), lengths
        for lengths in (
            [1] * dmin + [hi + 1],
            [1] * dmin + [lo - 1],
            [1] * (dmax + 1) + [hi],
        ):
            cu = _cu(lengths)
            if loader._zx_match(_bytes(cu), 8, H, arch, cu[-1]) is None:
                continue
            assert loader._zx_may_match(_bytes(cu), 8, H, arch, cu[-1]), lengths
    skipped = 0
    for _ in range(3000):
        H = rng.choice(heads)
        lengths = [rng.choice((0, 1, 1, 1, 2, 64)) for _ in range(rng.randint(0, 5))]
        lengths.insert(rng.randint(0, len(lengths)), rng.randint(1, 40000))
        cu = _cu(lengths)
        shift = rng.choice((0, 0, 7))
        cu = [c + shift for c in cu]
        total = cu[-1] - rng.choice((0, 0, 0, 1, 300))
        may = loader._zx_may_match(_bytes(cu), 8, H, arch, total)
        hit = loader._zx_match(_bytes(cu), 8, H, arch, total)
        assert may or hit is None, (H, lengths, shift, total, hit)
        skipped += not may
    assert skipped >= 1000, skipped


def _rand_classes(rng, arch):
    for cls in loader.ZX_CLASSES[arch]:
        yield cls
    for _ in range(45):
        H = rng.choice((4, 8, 10, 16, 20, 24, 32, 40))
        sched = rng.choice((loader.ZX_SCHED_RR, loader.ZX_SCHED_LS, loader.ZX_SCHED_SG))
        dmin = rng.randint(0, 4)
        yield (
            H,
            1,
            1 << 20,
            dmin,
            dmin + rng.randint(0, 3),
            rng.choice((2, 4)),
            rng.randint(800, 1200),
            rng.choice((0, rng.randint(1, 5000))),
            sched,
            rng.randint(500, 3000),
            rng.randint(500, 3000),
            rng.randint(1, 6) | rng.choice((0, loader.ZX_MI)),
        )


def test_the_multi_item_schedules_are_the_list_schedule():
    """The native table of every block count of a ZX_MI_SCHEDULES class (its order and CTAs read from the schedule) is
    the Python table (the model, the sort and the list schedule), and every ZX_MI_ENDS class has its schedule."""
    native = loader._v6_native_module()
    if native is None or not hasattr(native, "zx_mi_schedule"):
        pytest.skip("the native Blackwell prefill planner does not build here")
    assert set(loader.ZX_MI_SCHEDULES) == set(loader.ZX_MI_ENDS)
    for (arch, H, least, most, ones, sm), (b0, n, _) in loader.ZX_MI_SCHEDULES.items():
        cls = next(
            c
            for c in loader.ZX_CLASSES[arch]
            if c[:4] == (H, least, most, ones) and c[11] & loader.ZX_MI
        )
        ends = loader.ZX_MI_ENDS[(arch, H, least, most, ones, sm)]
        assert (b0, n) == (ends[0], len(ends[1])), (arch, cls)
        name = loader._ZX_PROGRAMS[arch][loader._zx_key(cls)]
        for blocks in range(b0, b0 + n):
            L = min(max(blocks * 64 - (blocks % 3) * 21, least), most)
            cu = (0, L)
            want = loader._zx_table(name, arch, H, sm, 0, cu, L, cls)
            out = native.zx_table(
                _bytes(list(cu)),
                8,
                0,
                H,
                sm,
                L,
                loader._ZX_CLASS_WORDS.pack(*cls),
                loader._ZX_RATE_WORDS[arch],
            )
            grid, n_items, tcap, P, _n = loader._ZX_NATIVE_HEADER.unpack_from(out)
            got = loader._zx_result(name, H, 0, grid, n_items, tcap, P, bytes(out[20:]))
            assert got == want, (arch, cls, L)
            assert array.array("i", bytes(want.words))[1] & loader.ZX_ZI_BIT, (
                arch,
                cls,
                L,
            )


@pytest.mark.parametrize("arch", ARCHES)
def test_the_native_zx_table_is_the_python_table(arch):
    native = loader._v6_native_module()
    if native is None or not hasattr(native, "zx_table"):
        pytest.skip("the native Blackwell prefill planner does not build here")
    rng = random.Random(7)
    name = next(iter(loader._ZX_PROGRAMS[arch].values()))
    checked = fitted = multi = 0
    kinds = set()

    def check(cls, lengths, at, sm):
        """The native table of a call is the Python table (or neither fits); whether it fits, whether multi-item."""
        H = cls[0]
        cu = _cu(lengths)
        want = loader._zx_table(name, arch, H, sm, at, tuple(cu), cu[-1], cls)
        out = native.zx_table(
            _bytes(cu),
            8,
            at,
            H,
            sm,
            cu[-1],
            loader._ZX_CLASS_WORDS.pack(*cls),
            loader._ZX_RATE_WORDS[arch],
        )
        if want is None:
            assert len(out) == 0, (cls, lengths, sm)
            return False, False
        grid, n_items, tcap, P, nwords = loader._ZX_NATIVE_HEADER.unpack_from(out)
        got = loader._zx_result(name, H, at, grid, n_items, tcap, P, bytes(out[20:]))
        assert got == want, (cls, lengths, sm)
        assert nwords * 4 == len(want.words)
        # the multi-item layout: CTA 0 a double ZI CTA
        return True, bool(array.array("i", bytes(want.words))[1] & loader.ZX_ZI_BIT)

    for cls in _rand_classes(rng, arch):
        for _ in range(6):
            L = rng.choice(
                (
                    cls[2] if cls[2] < 1 << 20 else 8192,
                    rng.randint(64, 40000),
                    16384,
                    32768,
                    4097,
                    1000,
                )
            )
            d = rng.randint(cls[3], cls[4])
            at = rng.randint(0, d)
            sm = rng.choice((SMS[arch], 132, 100))
            fit, mi = check(cls, [1] * at + [L] + [1] * (d - at), at, sm)
            checked += 1
            fitted += fit
            multi += mi
            if fit and not mi:
                kinds.add((cls[8], cls[7] == 0))
    assert fitted >= checked // 3, (fitted, checked)
    # every schedule, with the staggered and the even layout
    assert kinds == {(s, e) for s in (0, 1, 2) for e in (False, True)}, kinds
    # the multi-item layout: one-sequence calls of a multi-item class with SMs left over (the shipped class's shape
    # at 148 SMs and others), every schedule's run word
    for H, sm in ((10, 148), (6, 148), (12, 152), (8, 100), (24, 132), (20, 148)):
        for L in (32768, 30000, 24577, 16384, 4096):
            run = rng.randint(1, 6) | loader.ZX_MI
            cls = (
                H,
                1,
                1 << 20,
                0,
                0,
                2,
                1050,
                2000,
                loader.ZX_SCHED_SG,
                2200,
                2200,
                run,
            )
            fit, mi = check(cls, [L], 0, sm)
            multi += mi
    assert multi >= 4, multi


@pytest.mark.parametrize("arch", ARCHES)
def test_the_native_zx_route_is_the_python_match_and_table(arch):
    """The one-call native zx_route (the launch's): the class of ``_zx_match`` and the table of ``_zx_table``, bit for
    bit, for every class at its bounds and for batches of no class."""
    native = loader._v6_native_module()
    route = loader._zx_native_route(native)[0]
    if route is None:
        pytest.skip("the native Blackwell prefill planner does not build here")
    rng = random.Random(11)
    hits = 0
    for cls in loader.ZX_CLASSES[arch]:
        H, lo, hi, dmin, dmax = cls[:5]
        batches = [
            [1] * at + [L] + [1] * (d - at)
            for L in (lo, (lo + hi) // 2, hi)
            for d in (dmin, dmax)
            for at in {0, d, rng.randint(0, d)}
        ]
        batches += [
            [hi, 64],
            [hi, 0],
            [0, hi],
            [1] * dmin + [hi + 1],
            [1] * dmin + [lo - 1],
            [1, 1],
        ]
        for lengths in batches:
            cu = _cu(lengths)
            for sm in (SMS[arch], 100):
                out = route(
                    _bytes(cu),
                    8,
                    H,
                    sm,
                    cu[-1],
                    loader._ZX_ROUTE_WORDS[arch],
                    loader._ZX_RATE_WORDS[arch],
                )
                q, k = loader._ZX_ROUTE_HEAD.unpack_from(out)
                hit = loader._zx_match(_bytes(cu), 8, H, arch, cu[-1])
                if hit is None:
                    assert q == -1 and len(out) == loader._ZX_ROUTE_HEAD.size, (
                        lengths,
                        q,
                    )
                    continue
                assert (q, loader._ZX_ROUTE_CLASSES[arch][k]) == hit, (lengths, q, k)
                name = loader._ZX_PROGRAMS[arch][loader._zx_key(hit[1])]
                want = loader._zx_table(name, arch, H, sm, q, tuple(cu), cu[-1], hit[1])
                if want is None:
                    assert len(out) == loader._ZX_ROUTE_HEAD.size, (lengths, sm)
                    continue
                hits += 1
                got = loader._zx_routed(name, H, q, out, _bytes(cu), 8, b"\0" * 12, ())
                assert got.words == want.words, (lengths, sm)
                assert got[1:10] == want[1:10], (lengths, sm)
                assert (got.q_start, got.q_end) == (cu[q], cu[q + 1])
                assert (
                    got.joint[: len(want.words)] == want.words
                    and got.joint[4 * got.at :] == b"\0" * 12
                )
    assert hits >= len(loader.ZX_CLASSES[arch]), hits


@pytest.mark.parametrize("arch", ARCHES)
def test_the_native_joint_launch_is_the_route_and_the_plan(arch):
    """The one-call native v6_zx_launch (a routed launch's): the class and ZX table of zx_route and the launch of
    v6_launch without the slow-gate pass, bit for bit, as one item table (the ZX table's words, zeros up to the
    table alignment, the plan's item words) with the plan's header last; a batch of no class returns the class words
    alone."""
    native = loader._v6_native_module()
    route, joint = loader._zx_native_route(native)
    if route is None or joint is None:
        pytest.skip("the native Blackwell prefill planner does not build here")
    _builds, flags, _rows = loader._v6_launch_builds(arch, "f32", False)
    rng = random.Random(13)
    hits = 0
    for cls in loader.ZX_CLASSES[arch]:
        H, lo, hi, dmin, dmax = cls[:5]
        head, tail = loader._V6_NATIVE_PARAM_PARTS[arch]
        params = head + loader._V6_INT64.pack(loader.split_span_min(H, arch)) + tail
        batches = [
            [1] * at + [L] + [1] * (d - at)
            for L in (lo, (lo + hi) // 2, hi)
            for d in (dmin, dmax)
            for at in {0, d, rng.randint(0, d)}
        ] + [[hi, 64], [1] * dmin + [hi + 1], [1, 1]]
        for lengths in batches:
            cu = _cu(lengths)
            for sm in (SMS[arch], 100):
                args = (_bytes(cu), 8, H, 3, sm, cu[-1], params, flags)
                got = joint(
                    *args,
                    loader._ZX_ROUTE_WORDS[arch],
                    loader._ZX_RATE_WORDS[arch],
                    loader.ZX_TABLE_ALIGN_WORDS,
                )
                want = route(
                    _bytes(cu),
                    8,
                    H,
                    sm,
                    cu[-1],
                    loader._ZX_ROUTE_WORDS[arch],
                    loader._ZX_RATE_WORDS[arch],
                )
                head_size = loader._ZX_ROUTE_HEAD.size
                assert got[:head_size] == want[:head_size], (lengths, sm)
                if len(want) == head_size:
                    assert len(got) == head_size, (lengths, sm)
                    continue
                hits += 1
                plan = native.v6_launch(*args)
                nplan = loader._V6_NATIVE_HEADER.size
                zx = want[head_size:]
                align = 4 * loader.ZX_TABLE_ALIGN_WORDS
                nzx = len(zx) - loader._ZX_NATIVE_HEADER.size
                padded = -(-nzx // align) * align
                assert got[head_size:] == (
                    zx + bytes(padded - nzx) + plan[nplan:] + plan[:nplan]
                ), (lengths, sm)
    assert hits >= len(loader.ZX_CLASSES[arch]), hits


@pytest.mark.parametrize("arch", ARCHES)
def test_a_routed_launch_is_the_launch_of_the_route_and_the_plan(arch, route_on):
    """prefill_v6_launch of a class batch from the one native call is the launch the separate route and plan calls
    give (program, candidate, grid, rows, item words, flags and every field of the ZX launch)."""
    sm = SMS[arch]
    for cls in loader.ZX_CLASSES[arch]:
        H, hi, d = cls[0], cls[2], cls[4]
        cu = _cu([1] * d + [hi])
        kw = dict(
            num_heads=H,
            num_householder=3,
            sm_count=sm,
            arch=arch,
            total_tokens=cu[-1],
            hybrid=True,
        )
        got = loader.prefill_v6_launch(cu, **kw)
        loader.clear_plan_caches()
        saved = loader._ZX_NATIVE_ROUTE[:]
        try:
            loader._ZX_NATIVE_ROUTE[:] = [
                loader._v6_native_module(),
                (loader._zx_native_route(loader._v6_native_module())[0], None),
            ]
            want = loader.prefill_v6_launch(cu, **kw)
        finally:
            loader._ZX_NATIVE_ROUTE[:] = saved
            loader.clear_plan_caches()
        assert want.zx is not None and got.zx is not None, cls
        assert got[:6] == want[:6] and got[6:10] == want[6:10], cls
        assert tuple(got.zx[:3]) == tuple(want.zx[:3]) and got.zx[4:10] == want.zx[4:10]
        assert bytes(got.zx.words) == bytes(want.zx.words)
        assert bytes(got.zx.joint) == bytes(want.zx.joint) and got.zx.at == want.zx.at
        assert got.zx[12:] == want.zx[12:]


def _tiles(zx):
    """Every correction tile word of a ZX table and each CTA's tiles."""
    words = array.array("i", bytes(zx.words))
    n = 4 * zx.num_items
    N = words[n]
    t = n + 1 + N + 1
    H, ns, ntiles, P = words[t : t + 4]
    t += 4 + 3 * H
    tiles = [words[t + 4 * i] for i in range(ntiles)]
    offs = list(words[t + 4 * ntiles : t + 4 * ntiles + zx.grid + 1])
    roles = list(words[t + 4 * ntiles + zx.grid + 1 : t + 4 * ntiles + 2 * zx.grid + 1])
    return H, ns, P, tiles, offs, roles


def _units(zx):
    """Each unit's (seg0 row, first ZI row, segment count) and its item list (the rows of segments 1 .. P - 1)."""
    words = array.array("i", bytes(zx.words))
    n = 4 * zx.num_items
    t = n + 1 + words[n] + 1
    H, _ns, ntiles, P = words[t : t + 4]
    units = [tuple(words[t + 4 + 3 * u : t + 7 + 3 * u]) for u in range(H)]
    at = t + 4 + 3 * H + 4 * ntiles + 2 * zx.grid + 1
    assert len(words) == at + H * P
    lists = [list(words[at + u * P : at + u * P + P]) for u in range(H)]
    return units, lists


@pytest.mark.parametrize("arch", ARCHES)
def test_each_table_covers_every_block_once(arch):
    """The correction tiles of a class's table cover each ZI segment's blocks of every head once; with the round
    robin no chain CTA takes a tile."""
    for cls in loader.ZX_CLASSES[arch]:
        H, L, d = cls[0], cls[2], cls[4]
        cu = _cu([1] * d + [L])
        zx = loader.zx_launch(arch, H, SMS[arch], d, _bytes(cu), 8, cu[-1], cls)
        assert zx is not None, cls
        h, ns, P, tiles, offs, roles = _tiles(zx)
        assert h == H and ns == cls[5] and offs[0] == 0 and offs[-1] == len(tiles)
        words = array.array("i", bytes(zx.words))
        rows = [tuple(words[4 * i : 4 * i + 4]) for i in range(zx.num_items)]
        if cls[11] & loader.ZX_MI:
            # the multi-item layout: CTA 0 a double ZI CTA, at most two rows per CTA
            assert rows[0][1] & loader.ZX_ZI_BIT and zx.num_items <= 2 * zx.grid, cls
        # each unit's segments in order through its item list: seg0, then ZI segments that tile the sequence
        units, lists = _units(zx)
        blocks = -(-L // 64)
        spans = {}
        for u, (s0r, z0, Pu) in enumerate(units):
            assert rows[s0r][1] == u | loader.ZX_S0_BIT and rows[s0r][2] == 0, (cls, u)
            items = lists[u][: Pu - 1]
            assert items[0] == z0 and all(x == 0 for x in lists[u][Pu - 1 :]), (cls, u)
            end = rows[s0r][3]
            for it in items:
                seq, head, cut, span = rows[it]
                assert head == u | loader.ZX_ZI_BIT and cut == end and span >= 1, (
                    cls,
                    u,
                    it,
                )
                end += span
            assert end == blocks, (cls, u)
            spans[u] = [rows[it][3] for it in items]
        seen = set()
        for w in tiles:
            u, nb, p, b = w >> 21, ((w >> 20) & 1) + 1, (w >> 12) & 255, w & 4095
            for k in range(nb):
                assert (u, p, b + k) not in seen
                seen.add((u, p, b + k))
        want = {
            (u, p, b)
            for u in range(H)
            for p in range(1, units[u][2])
            for b in range(spans[u][p - 1])
        }
        assert seen == want, cls
        if cls[8] == loader.ZX_SCHED_RR:
            for c, role in enumerate(roles):
                if role >= 0:
                    assert offs[c] == offs[c + 1], (cls, c)


@pytest.mark.parametrize("arch", ARCHES)
def test_each_routed_c_program_is_its_plan_program_with_the_grid_dependency_wait(
    arch,
):
    """Every program a route reaches has its routed twin: the same build with ``pdl_wait``, the same arguments, its
    launch programmatic (the probe's dependent); no other record launches programmatically."""
    for name in loader.v6_route_builds(arch).values():
        twin = loader._ZX_C_PROGRAMS[name]
        base, record = loader.MODULES[name], loader.MODULES[twin]
        assert record["build"] == {**base["build"], "pdl_wait": True}
        assert record["launch"] == {**base["launch"], "use_pdl": True}
        assert record["arg_plan"] == base["arg_plan"]
        assert record["logical"] == base["logical"]
        assert record["select_rule"] == base["select_rule"]
    assert {
        name for name, record in loader.MODULES.items() if record["launch"]["use_pdl"]
    } == set(loader._ZX_C_PROGRAMS.values())


@pytest.mark.parametrize("arch", ARCHES)
def test_a_routed_batch_launches_the_plan_and_the_zx_program(arch, route_on):
    """A class batch: the plan's program without the slow-gate pass or hybrid rows, its item words as the plan's, the
    ZX launch (rows of every head, a grid within the SM count) and one item table of both (the ZX program's words
    aligned after the plan's); a batch outside every class has no ZX launch."""
    sm = SMS[arch]
    for cls in loader.ZX_CLASSES[arch]:
        H, lo, hi, dmin, dmax = cls[:5]
        for d in range(dmin, dmax + 1):
            lengths = [1] * d + [hi]
            cu = _cu(lengths)
            launch = loader.prefill_v6_launch(
                cu,
                num_heads=H,
                num_householder=3,
                sm_count=sm,
                arch=arch,
                total_tokens=cu[-1],
                hybrid=True,
            )
            zx = launch.zx
            assert zx is not None and launch.candidate.endswith("/zx"), (
                lengths,
                launch.candidate,
            )
            assert launch.rows_name is None and "/e2" not in launch.candidate
            # the plan's program built with the grid dependency wait (the probe's programmatic dependent)
            assert launch.name in {
                loader._ZX_C_PROGRAMS[name]
                for name in loader.v6_route_builds(arch).values()
            }
            assert (
                zx.name == loader._ZX_PROGRAMS[arch][loader._zx_key(cls)]
                and 1 <= zx.grid <= sm
                and zx.q == d
            )
            words = array.array("i", bytes(zx.words))
            rows = [tuple(words[4 * i : 4 * i + 4]) for i in range(zx.num_items)]
            seen = {(r[0], r[1] & 0xFFFF) for r in rows}
            assert seen == {(s, h) for s in range(len(lengths)) for h in range(H)}
            # the planned offsets after the rows
            at = 4 * zx.num_items
            assert list(words[at : at + len(cu) + 1]) == [len(cu) - 1, *cu]
            # the joint table
            assert zx.at % loader.ZX_TABLE_ALIGN_WORDS == 0 and 4 * zx.at >= len(
                zx.words
            )
            assert zx.joint[: len(zx.words)] == zx.words
            assert zx.joint[4 * zx.at :] == bytes(launch.words) and not any(
                zx.joint[len(zx.words) : 4 * zx.at]
            )
    cu = _cu([20000, 20000])
    launch = loader.prefill_v6_launch(
        cu, num_heads=10, num_householder=3, sm_count=sm, arch=arch, total_tokens=cu[-1]
    )
    assert launch.zx is None and not launch.candidate.endswith("/zx")


def test_the_probe_bound_is_the_scaled_inference_threshold():
    thr = round(-14.43 * 65536)
    pacc = -(
        (-thr) * (loader.ZX_PROBE_WSW - loader.ZX_PROBE_CHUNKS) // loader.ZX_PROBE_WSW
    )
    assert loader.ZX_PROBE_BOUND == thr - pacc == -59106
    assert 2 <= loader.ZX_PROBE_WINDOWS <= 8  # one CTA per window in one cluster


@pytest.mark.parametrize("arch", [*ARCHES, "sm_107a"])
def test_long_h40_probe_domain(arch, route_on):
    """Only the single-sequence dense FP32 case on SM100, SM103 and SM107 has the long H40 probe."""

    def launch(cu, heads=40, dtype="f32", pool=False):
        return loader.prefill_v6_launch(
            cu,
            num_heads=heads,
            num_householder=3,
            sm_count=SMS.get(arch, 212),
            arch=arch,
            state_dtype=dtype,
            pool=pool,
            hybrid=True,
        ).zx

    for length in (8192, 10240, 10241, 14336, 14337, 16384, 18432, 18433, 32768):
        assert launch([0, length]) is not None
    for cu in ([0, 8191], [0, 32769], [0, 1, 16385], [0, 8192, 16384]):
        assert launch(cu) is None
    for heads in (39, 41):
        assert launch([0, 16384], heads=heads) is None
    for dtype in ("f32", "bf16"):
        assert launch([0, 16384], dtype=dtype, pool=True) is None


@pytest.mark.parametrize("arch", [*ARCHES, "sm_107a"])
def test_each_class_takes_its_probe_bound(arch, route_on):
    """Check the class bound and its adjustment for the actual cut plan."""
    sm = SMS.get(arch, 212)
    bounds = loader.ZX_PROBE_BOUNDS[arch]
    assert set(bounds) == {tuple(c[:5]) for c in loader.ZX_CLASSES[arch]}
    long_h40 = {8192: -35_500, 10241: -19_000, 14337: -13_500, 18433: -11_100}
    if arch in ("sm_100a", "sm_107a"):
        long_h40[14337] = -23_500
        long_h40[24577] = -11_100
    for cls in loader.ZX_CLASSES[arch]:
        bound = bounds[tuple(cls[:5])]
        if cls[0] == 40 and cls[1] >= 8192:
            assert bound == long_h40[cls[1]]
        else:
            assert -300_000 < bound < -22_000, (cls, bound)
        H, hi, d = cls[0], cls[2], cls[4]
        cu = _cu([1] * d + [hi])
        launch = loader.prefill_v6_launch(
            cu,
            num_heads=H,
            num_householder=3,
            sm_count=sm,
            arch=arch,
            total_tokens=cu[-1],
            hybrid=True,
        )
        assert launch.zx is not None, cls
        assert bound == loader.zx_probe_bound(arch, cls)
        if H == 40 and 8192 <= hi <= 32768:
            factor = 6 if arch == "sm_107a" and hi > 18432 else 5
            if launch.flags & loader.V6_FLAG_RECORD_CUTS:
                factor = 6 if arch == "sm_100a" else 10
            bound = min(bound, round(-14.43 * 65536) * 64 * factor // hi)
        assert launch.zx.bound == bound, cls
