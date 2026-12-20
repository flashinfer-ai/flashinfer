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

"""Host-only checks of compact split and correction schedules."""

from array import array
from itertools import accumulate, product

import pytest

from tests.cake.test_helpers.cake_package import cake_package

scan = cake_package("cake_gdp", "_packed_scan")


@pytest.mark.parametrize("heads", [10, 20, 40, 80])
def test_packed_plans(heads):
    for length, d in product((8192, 16384, 32768, 65536), (0, 1, 4, 8, 15)):
        cu = (*range(d + 1), min(65536, length + d))
        kind = scan.schedule(cu, heads, cu[-1])
        if heads == 40 and scan.j._zx_match(
            array("i", cu).tobytes(), 4, heads, "sm_100a", cu[-1]
        ):
            assert kind is None
            continue
        assert kind is not None
        result = scan.plan(cu, heads, kind)
        if result is None:
            # A build without the routed programs uses the regular planner.
            assert kind in ("routed", "fine")
            continue
        launch, prefix, fine = result
        assert prefix == d and 0 < launch.grid <= 152
        guard = [d + 1, *cu]
        for table in (launch.words, fine):
            if table is None:
                continue
            data = array("i", table)
            end = 4 * launch.num_items
            offsets = data[end : end + launch.grid + 1]
            assert offsets[0] == 0 and offsets[-1] <= launch.num_items
            assert sorted(offsets) == list(offsets)
            assert set(data[:end:4]) == {d}
            at = end + launch.grid + 1
            assert list(data[at : at + len(guard)]) == guard
        if launch.zx is not None:
            zx = launch.zx
            assert (zx.q, zx.q_start, zx.q_end) == (d, d, cu[-1])
            assert zx.joint[4 * zx.at :] == launch.words
            w = array("i", zx.words)
            at = 4 * zx.num_items
            assert set(w[:at:4]) == {d}
            assert list(w[at : at + len(guard)]) == guard
            meta = at + len(guard)
            tiles = meta + 4 + 3 * heads
            count = w[meta + 2]
            for i in range(tiles, tiles + 4 * count, 4):
                assert d <= w[i + 2] < w[i + 2] + (w[i + 3] >> 8) <= cu[-1]
                assert 0 <= w[i + 1] < zx.num_items * zx.tcap


def test_native_h40_correction_takes_precedence(monkeypatch):
    routes = {(40, 0): ((40, 8192, 32768, 0, 0),)}
    monkeypatch.setitem(scan.j._ZX_BY_KEY, "sm_100a", routes)
    for t in (8192, 16384, 32768):
        assert scan.schedule((0, t), 40, t) is None
    assert scan.schedule((0, 1, 8193), 40, 8193) == "chain"
    assert scan.schedule((0, 65536), 40, 65536) == "intervals"
    assert scan.schedule((0, 8192), 10, 8192) == "fine"


def test_intervals_cover_heads_and_seed_first():
    for lengths, h in (((36864, 28672), 10), ((65521,), 40), ((8192,), 80)):
        p = scan.place(lengths, h, 152)
        assert p.grid <= 152
        seen = set()
        for begin, end in zip(p.offsets[:-1], p.offsets[1:], strict=True):
            rows = p.rows[begin:end]
            assert rows and sum(row[2] > 0 for row in rows) <= 1
            assert all(row[2] == 0 for row in rows[:-1])
            for s, head, start, width in rows:
                assert 0 <= head < h and width < 0 and (s, head, start) not in seen
                seen.add((s, head, start))
        expected = set()
        for seq, length in enumerate(lengths):
            span = 6 * ((length + 127) // 128)
            for head in range(h):
                first = head * span
                for x in range(first, first + span, 6):
                    if x == first or x % p.spans[seq] == 0:
                        expected.add((seq, head, x - first))
        assert seen == expected


def test_dispatch_rejects_unqualified_combinations():
    for lengths, h in (
        ([8192], 24),
        ([1, 2, 8192], 10),
        ([1] * 16 + [8192], 40),
        ([0, 8192], 80),
        ([8192, 1], 40),
        ([4096], 10),
        ([36864, 28672], 40),
        ([8192, 8192], 10),
    ):
        cu = tuple(accumulate(lengths, initial=0))
        assert scan.schedule(cu, h, cu[-1]) is None
    assert scan.schedule((0, 8192), 10, 8193) is None
    assert scan.schedule((1, 8192), 10, 8192) is None
