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

"""Replay packed GDP on each route, including a stale plan and changed gates."""

import weakref

import pytest
import torch

from flashinfer import cake_gdp_backend as cake
from flashinfer.cake_gdp_backend import _packed_scan as scan
from flashinfer.utils import get_compute_capability
from tests.gdp import test_cake_gdp_prefill_bw as bw

pytestmark = pytest.mark.skipif(
    not bw._supported()
    or get_compute_capability(bw._device()) != (10, 0)
    or torch.cuda.get_device_properties(bw._device()).multi_processor_count != 152,
    reason="packed GDP schedules require a 152-SM SM100",
)


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(cake, "_PACKED_SCAN", True)


def _interruptions(g):
    """Strong, regularly spaced resets on an otherwise persistent head."""
    g.fill_(0.75)
    g[:, -1] = 0.9999
    for k in range(8):
        start = (len(g) - 64) * k // 7
        g[start : start + 64, -1] = 0.75


def test_packed_eager_workspace_lifetime(enabled, monkeypatch):
    """A packed call must not grow or evict the stream's ordinary eager cache."""
    stream = torch.cuda.Stream(device=bw._device())
    key = (bw._device().index or 0, stream.cuda_stream)
    allocate = cake._zx_buffers
    refs = []

    def observe(*args, **kwargs):
        buf = allocate(*args, **kwargs)
        refs.extend(weakref.ref(x) for x in (buf.tws, buf.cws))
        return buf

    monkeypatch.setattr(cake, "_ZX_BUFS_EAGER", {})
    monkeypatch.setattr(cake, "_zx_buffers", observe)
    with torch.cuda.stream(stream):
        inputs = bw._inputs([8192], 40, [1], seed=42)
        inputs["g"].fill_(0.75)
        bw._call(inputs, "cake")
        assert key not in cake._ZX_BUFS_EAGER
        small = allocate(bw._device(), 4, 1, 128, 128, stream, False)
        inputs["g"].fill_(0.9999)
        out, state = bw._call(inputs, "cake")
        assert cake._ZX_BUFS_EAGER[key] is small
        assert len(refs) == 4 and all(ref() is None for ref in refs)
        assert out.isfinite().all() and state.isfinite().all()


@bw.needs_cudnn
@pytest.mark.parametrize(
    "heads,lengths",
    [
        (10, [8192]),
        (10, [1] * 8 + [8192]),
        (10, [1, 16384]),
        (10, [1, 32768]),
        (10, [1] * 4 + [65532]),
        (20, [1] * 4 + [8192]),
        (20, [36864, 28672]),
        (40, [8192]),
        (40, [1, 8192]),
        (40, [10241]),
        (40, [1, 16384]),
        (40, [32768]),
        (40, [1] * 15 + [65521]),
        (40, [1] * 15 + [8192]),
        (80, [1] * 4 + [16384]),
    ],
)
@pytest.mark.parametrize("raw", [False, True])
def test_scan_replay(heads, lengths, raw, enabled):
    inputs = bw._inputs(lengths, heads, [1] * len(lengths), seed=41)
    inputs["use_qk_l2norm_in_kernel"] = raw
    if raw:
        for key in ("q", "k"):
            inputs[key].normal_()
    before = scan.plan.cache_info()
    out, state = bw._call(inputs, "cake")
    assert scan.plan.cache_info() != before, "the packed path must run"
    initial = inputs["initial_state"].clone()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        bw._call(inputs, "cake", output=out, output_state=state)
    # Exercise the three-strip layout between a correction and a regular
    # split on the same graph, including a non-aligned tail and live state.
    decays = [0.999, 0.73, 0.998]
    if heads == 40 and sum(lengths) == 65536:
        decays[1:1] = ["prefix", "interruptions"]
    for decay in decays:
        if decay == "interruptions":
            _interruptions(inputs["g"][-lengths[-1] :])
        elif decay == "prefix":
            inputs["g"].fill_(0.75)
            inputs["g"][: sum(lengths) * 33 // 100, -1] = 0.9999
        else:
            inputs["g"].fill_(decay)
        inputs["v"].neg_()
        graph.replay()
        eager = bw._call(inputs, "cake")
        expected = bw._call(inputs, "cudnn")
        for label, got, second, ref in zip(
            ("output", "state"), (out, state), eager, expected, strict=True
        ):
            assert torch.equal(got, second), label
            bw._check_close(label, got, ref, lengths)
            if lengths[0] == 1:
                bw._check_close(
                    label, got[: len(lengths) - 1], ref[: len(lengths) - 1], lengths
                )
        assert torch.equal(initial, inputs["initial_state"])
    # A changed boundary must guard all stores, even in unchanged singletons.
    out.fill_(3)
    state.fill_(7)
    inputs["cu_seqlens"][-2].add_(1)
    graph.replay()
    assert out[0, 0, :2].isnan().all() and state[0, 0, 0, 0].isnan()
    assert (out.flatten()[2:] == 3).all() and (state.flatten()[1:] == 7).all()


def test_scan_fallback(monkeypatch, enabled):
    inputs = bw._inputs([1, 8192], 10, [1, 1], seed=42)

    def fail(*args, **kwargs):
        pytest.fail("unqualified layout reached the packed planner")

    monkeypatch.setattr(scan, "plan", fail)
    bw._call(inputs, "cake", output_final_state=False)
    bw._call(inputs, "cake", initial_state=None)
    bw._call(inputs, "cake", cu_seqlens=inputs["cu_seqlens"].long())
    bw._call(inputs, "cake", output_state=inputs["initial_state"])
    bw._call(
        inputs,
        "cake",
        state_indices=torch.arange(2, device="cuda", dtype=torch.int32),
        output_state=torch.empty_like(inputs["initial_state"]),
    )


@pytest.mark.parametrize(
    "heads,t,windows,need",
    [(10, 32768, 16, 3), (10, 65535, 16, 3), (40, 16384, 8, 3), (40, 65535, 16, 6)],
)
def test_chain_probe_replay(heads, t, windows, need, enabled, monkeypatch):
    """Observe the decision and the consumer offsets inside the same graph."""
    inputs = bw._inputs([1, t], heads, [1, 1], seed=43)
    cu = (0, 1, t + 1)
    launch, _, _ = scan.plan(cu, heads, "chain", scan.j._ZX_ROUTE_WORDS.get("sm_100a"))
    out, state = bw._call(inputs, "cake")
    buffers = []
    allocate = cake._zx_buffers

    def retain(*args, **kwargs):
        buf = allocate(*args, **kwargs)
        buffers.append(buf)
        return buf

    monkeypatch.setattr(cake, "_zx_buffers", retain)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        bw._call(inputs, "cake", output=out, output_state=state)
    (buf,) = buffers
    mode = (buf.mode - buf.route.data_ptr()) // 4
    end = 4 * launch.num_items + launch.grid
    for count in (need - 1, need, 0, windows):
        inputs["g"].fill_(0.75)
        inputs["g"][1 : 1 + t * count // windows, -1] = 0.9999
        graph.replay()
        exact = count >= need
        assert buf.route[mode].item() == int(exact)
        wide = heads == 40 and t == 65535 and count == 5
        assert buf.ctab[end].item() == (
            0 if exact else 120 if wide else launch.num_items
        )
        assert out.isfinite().all() and state.isfinite().all()

    for split in (False, True):
        inputs["g"].fill_(0.75)
        for k in range(need):
            start = (windows // 2 - 1 + k) * t // windows
            stop = (windows // 2 + k) * t // windows
            head = -1 - k % 2 if split else -1
            inputs["g"][1 + start : 1 + stop, head] = 0.9999
        graph.replay()
        assert buf.route[mode].item() == int(not split)
        assert buf.ctab[end].item() == (launch.num_items if split else 0)

    if heads == 40 and t == 65535:
        inputs["g"].fill_(0.75)
        inputs["g"][1 : 1 + t * 33 // 100, -1] = 0.9999
        graph.replay()
        assert buf.route[mode].item() == 0 and buf.ctab[end].item() == 120
        assert buf.ctab[3].item() == 1026
        _interruptions(inputs["g"][1:])
        graph.replay()
        assert buf.route[mode].item() == 0 and buf.ctab[end].item() == 120
        pieces = buf.ctab[: 4 * 120].view(3, 40, 4)
        assert (pieces[:, :, 3] == 1098).all()
        for k in range(3):
            assert (pieces[k, :, 2] == k * 1098).all()
    if heads == 10:
        # Three clearly persistent windows suffice. At 75% of the
        # threshold log decay, wait for a fourth before switching.
        marginal = 2 ** (0.75 * launch.zx.bound / (64 * 65536))
        for count in (3, 4, 0):
            inputs["g"].fill_(0.75)
            inputs["g"][1 : 1 + t * count // windows, -1] = marginal
            graph.replay()
            assert buf.route[mode].item() == int(count == 4)
        for phase in (50, 62):
            inputs["g"][1:, -1] = 0.9999
            for k in range(windows):
                start = 1 + (100 * k + phase) * t // (100 * windows)
                inputs["g"][start : start + 32, -1] = 0.75
            graph.replay()
            assert buf.route[mode].item() == 1 and buf.ctab[end].item() == 0
