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

"""``chunk_gated_delta_product(..., backend="cake")`` on SM100 / SM103 / SM107 for the batches of a ZX ROUTE class (one long
sequence beside 1-token sequences), with the route switched on: each call's own gates pick the program.

* Fast gates run the plan's program (the probe's mode 0): bit for bit the call without the route when the route's plan
  is the plan of that call. Medium gates run the program the class's probe bound picks for them (the ZX program on the
  shortest classes, where it is the faster one there).
* Each class switches to ZX (mode 1) at its own decay threshold. Every gate set matches cuDNN within FlashInfer's
  tolerance, per sequence too.
* Most classes require at least one head to be slow throughout. Long H40 splits switch on a sustained slow run
  within one head, including a prefix or suffix. Slow windows on different heads do not combine.
* A CUDA graph captured as the batch's first call follows the gates of each replay (rewritten in place): each replay
  bit for bit the eager call of the same gates; two routed calls of one capture share its buffers.
"""

from __future__ import annotations

import itertools

import pytest
import torch

from flashinfer import cake_gdp_backend as pkg
from flashinfer.cake_gdp_backend import cake_jit as loader
from flashinfer.utils import get_compute_capability
from tests.gdn.test_helpers.cudnn_linear_attention import CUDNN_AVAILABLE
from tests.gdp import test_cake_gdp_prefill_bw as bw


def _supported():
    return (
        torch.cuda.is_available()
        and get_compute_capability(bw._device()) in ((10, 0), (10, 3), (10, 7))
        and pkg.is_cake_gdp_prefill_supported(bw._device(), 3)
    )


pytestmark = pytest.mark.skipif(
    not _supported(), reason="GDP ZX needs an SM100 / SM103 / SM107 prefill build"
)
needs_cudnn = pytest.mark.skipif(
    not CUDNN_AVAILABLE, reason="the cudnn python frontend is not installed"
)


def _arch():
    return loader.arch_for_capability(get_compute_capability(bw._device()))


def _shapes():
    """Each class of the device's arch at its longest length, with its least and its most 1-token sequences."""
    out = []
    if not _supported():
        return out
    for cls in loader.ZX_CLASSES.get(_arch(), ()):
        H, lo, hi, dmin, dmax = cls[:5]
        for d in sorted({dmin, dmax}):
            shape = (H, [1] * d + [hi], [1] * d + [1])
            if shape not in out:
                out.append(shape)
    return out


ZX_SHAPES = _shapes()
ZX_IDS = [f"H{H}_N{len(lengths)}_T{sum(lengths)}" for H, lengths, _ in ZX_SHAPES]
# the probe cases: a short and a long row
PROBE_SHAPES = [
    s for s in ZX_SHAPES if (s[0], s[1][-1]) in ((20, 4096), (10, 8192), (24, 2048))
]
PROBE_IDS = [f"H{H}_N{len(lengths)}_T{sum(lengths)}" for H, lengths, _ in PROBE_SHAPES]


@pytest.fixture
def route():
    """``route(on)``: ZX ROUTE on or off for the following calls (as it was after the test)."""
    was = loader._ZX_ON

    def switch(on):
        loader.set_zx_route(on)

    yield switch
    loader.set_zx_route(was)


def _launch(lengths, H):
    return loader.prefill_v6_launch(
        [0, *itertools.accumulate(lengths)],
        num_heads=H,
        num_householder=bw.N_HH,
        sm_count=loader.sm_count(bw._device().index or 0),
        arch=_arch(),
        hybrid=pkg._PREFILL_ROWS_HYBRID,
    )


def _routed(lengths, H, route):
    route(True)
    launch = _launch(lengths, H)
    if launch.zx is None:
        pytest.skip(f"{launch.candidate}: no ZX route for this batch on {_arch()}")
    return launch


def _mode(launch, stream=None):
    """The probe's mode word of the last eager routed call of ``launch`` on ``stream`` (1: the ZX program ran)."""
    torch.cuda.synchronize()
    raw = (stream or torch.cuda.current_stream()).cuda_stream
    bufs = pkg._ZX_BUFS_EAGER[(bw._device().index or 0, raw)]
    # the mode word after the tensormap slots
    return int(bufs.route[(bufs.mode - bufs.route.data_ptr()) // 4])


def _probe_mode(g, lengths, H, launch):
    """Check the fastest window within each candidate run of one head.
    A run wholly above the bound selects ZX. Allow for log2 rounding near the bound."""
    n = bw.N_HH
    rs, length = sum(lengths[:-1]), lengths[-1]
    win = min((loader.ZX_PROBE_CHUNKS * 64 + n - 1) // n, length)
    nw = loader.ZX_PROBE_WINDOWS
    terms = torch.clamp(torch.round(torch.log2(g.float() + 1e-10) * 65536.0), max=0).to(
        torch.int64
    )
    starts = [rs + (length - win) * k // max(nw - 1, 1) for k in range(nw)]
    prefix = (
        _arch() == "sm_107a"
        and launch.grid == 200
        and H == 40
        and 14337 <= length <= 32768
    )
    if prefix:
        starts[1] = rs + length // 5 - win
    sums = torch.stack([terms[start : start + win].sum(0) for start in starts])
    run = 3 if H == 40 and 8192 <= length <= 262144 else nw
    stat = int(sums.unfold(0, run, 1).amin(-1).amax())
    if prefix:
        stat = max(stat, int(sums[:2].amin(0).amax()))
    if abs(stat - launch.zx.bound) <= 64:
        return None
    return 1 if stat > launch.zx.bound else 0


def _check_all(out, state, ref_out, ref_state, lengths, what):
    bw._check_close(f"output ({what})", out, ref_out, lengths)
    bw._check_close(f"final state ({what})", state, ref_state, lengths)
    start = 0
    for seq, length in enumerate(lengths):
        bw._check_close(
            f"output of sequence {seq} ({what})",
            out[start : start + length],
            ref_out[start : start + length],
            lengths,
        )
        bw._check_close(
            f"state of sequence {seq} ({what})", state[seq], ref_state[seq], lengths
        )
        start += length


@needs_cudnn
@pytest.mark.parametrize("H,lengths,with_state", ZX_SHAPES, ids=ZX_IDS)
def test_each_call_takes_the_program_of_its_gates(H, lengths, with_state, route):
    launch = _routed(lengths, H, route)
    route(False)
    plain = _launch(lengths, H)
    same_plan = (
        plain.zx is None
        and not plain.num_rows
        and plain.name == launch.name
        and plain.words == launch.words
    )
    long_split = H == 40 and lengths[-1] >= 8192
    for shift in (2.0, 4.0, 6.0):
        inputs = bw._inputs(lengths, H, with_state, seed=31, gate_shift=shift)
        route(True)
        out, state = bw._call(inputs, "cake")
        mode = _mode(launch)
        want = _probe_mode(inputs["g"], lengths, H, launch)
        # At shift 6 a long split can fall on either side of its length-
        # dependent crossover. Check the exact gate statistic in that case.
        if shift == 2.0 or (shift == 6.0 and not long_split):
            assert want == int(shift == 6.0), (shift, want)
        assert want is None or mode == want, (shift, mode, want)
        route(False)
        plain_out, plain_state = bw._call(inputs, "cake")
        if mode == 0 and same_plan:
            assert torch.equal(out, plain_out) and torch.equal(state, plain_state), (
                shift
            )
        if shift == 6.0 and want == 1:
            assert not torch.equal(out, plain_out), "slow gates run the ZX program"
        ref_out, ref_state = bw._call(inputs, "cudnn")
        _check_all(out, state, ref_out, ref_state, lengths, f"shift {shift}")


@needs_cudnn
@pytest.mark.parametrize("length", [8192, 16384])
def test_long_split_replay_with_one_persistent_head(route, length):
    """Changing one head's gates on a captured call must change the device decision."""
    if _arch() not in ("sm_100a", "sm_103a", "sm_107a"):
        pytest.skip("the long H40 route requires SM100, SM103 or SM107")
    lengths, heads = [length], 40
    route(True)
    launch = _launch(lengths, heads)
    assert launch.zx is not None
    args = bw._inputs(lengths, heads, [1], seed=17)
    fast = args["g"].clone()
    bw._call(args, "cake")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, state = bw._call(args, "cake")
    # Vary the position as well as the length of the slow stretch.
    step = length // 8
    prefix = int(_arch() == "sm_107a" and launch.grid == 200 and length >= 14337)
    for spans, expected in (
        ([], 0),
        ([(0, 0, length)], 1),
        ([(heads - 1, 0, length)], 1),
        ([(0, 0, 6 * step)], 1),
        ([(heads - 1, 2 * step, length)], 1),
        ([(0, 0, 3 * step)], 1),
        ([(0, 0, 3 * step), (0, 5 * step, length)], 1),
        ([(0, 0, 2 * step), (0, 6 * step, length)], prefix),
        ([(0, 0, 2 * step)], prefix),
        ([(0, 0, length * 18 // 100)], 0),
        ([(0, 0, length // 5)], prefix),
        ([(i % 2, i * step, (i + 1) * step) for i in range(8)], 0),
        ([], 0),
    ):
        args["g"].copy_(fast)
        for head, start, end in spans:
            args["g"][start:end, head] = 0.9999
        graph.replay()
        eager_out, eager_state = bw._call(args, "cake")
        assert _mode(launch) == expected
        assert torch.equal(out, eager_out) and torch.equal(state, eager_state)
        ref_out, ref_state = bw._call(args, "cudnn")
        _check_all(out, state, ref_out, ref_state, lengths, f"spans={spans}")
        if expected:
            head = spans[0][0]
            bw._check_close("persistent head", out[:, head], ref_out[:, head], lengths)
            bw._check_close(
                "persistent state", state[:, head], ref_state[:, head], lengths
            )


def _mixed(lengths, H, with_state, parts):
    """Inputs whose long sequence's gates are slow (shift 6) or fast (shift 2) per part: ``parts`` [(start, end,
    fast[, heads])] as fractions of the long sequence and, optionally, of the heads (a ``(first, end)`` fraction
    pair; every head without it)."""
    slow = bw._inputs(lengths, H, with_state, seed=41, gate_shift=6.0)
    fast = bw._inputs(lengths, H, with_state, seed=41, gate_shift=2.0)
    g = slow["g"].clone()
    s0 = len(lengths) - 1
    L = lengths[-1]
    for a, b, is_fast, *heads in parts:
        lo, hi = s0 + int(a * L), s0 + int(b * L)
        h0, h1 = (0, H) if not heads else (int(heads[0][0] * H), int(heads[0][1] * H))
        h1 = max(h1, h0 + 1)  # at least one head (0.01 of 10 heads is head 0)
        g[lo:hi, h0:h1] = (fast if is_fast else slow)["g"][lo:hi, h0:h1]
    slow["g"] = g
    return slow


# (case, parts, mode): the ZX program only when some head is slow in every part
PROBE_CASES = (
    ("slow", ((0.0, 1.0, False),), 1),
    ("fast", ((0.0, 1.0, True),), 0),
    ("slow-prefix-fast-suffix", ((0.0, 0.5, False), (0.5, 1.0, True)), 0),
    ("fast-prefix-slow-suffix", ((0.0, 0.5, True), (0.5, 1.0, False)), 0),
    ("fast-tail", ((0.0, 1.0, False), (0.95, 1.0, True)), 0),
    ("fast-middle", ((0.0, 1.0, False), (0.4, 0.6, True)), 0),
    ("fast-head", ((0.0, 1.0, False), (0.0, 0.05, True)), 0),
    ("slow-first-heads", ((0.0, 1.0, True), (0.0, 1.0, False, (0.0, 0.5))), 1),
    ("slow-last-heads", ((0.0, 1.0, True), (0.0, 1.0, False, (0.5, 1.0))), 1),
    ("one-slow-head", ((0.0, 1.0, True), (0.0, 1.0, False, (0.0, 0.01))), 1),
    (
        "each-head-fast-somewhere",
        ((0.0, 1.0, False), (0.0, 0.5, True, (0.0, 0.5)), (0.5, 1.0, True, (0.5, 1.0))),
        0,
    ),
)


@needs_cudnn
@pytest.mark.parametrize(
    "case,parts,mode", PROBE_CASES, ids=[c[0] for c in PROBE_CASES]
)
@pytest.mark.parametrize("H,lengths,with_state", PROBE_SHAPES, ids=PROBE_IDS)
def test_non_uniform_gates_take_the_zx_program_only_when_slow_throughout(
    H, lengths, with_state, case, parts, mode, route
):
    launch = _routed(lengths, H, route)
    inputs = _mixed(lengths, H, with_state, parts)
    out, state = bw._call(inputs, "cake")
    assert _mode(launch) == mode, case
    ref_out, ref_state = bw._call(inputs, "cudnn")
    _check_all(out, state, ref_out, ref_state, lengths, case)


@pytest.mark.parametrize("H,lengths,with_state", ZX_SHAPES[:2], ids=ZX_IDS[:2])
def test_a_graph_captured_first_follows_the_gates_of_each_replay(
    H, lengths, with_state, route
):
    _routed(lengths, H, route)
    pkg._ITEM_TABLES_EAGER.clear()
    fast = bw._inputs(lengths, H, with_state, seed=37, gate_shift=2.0)
    slow = bw._inputs(lengths, H, with_state, seed=37, gate_shift=6.0)
    args = dict(fast)
    args["g"] = fast["g"].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out, state = bw._call(args, "cake")
    for inputs in (fast, slow, fast, slow):
        args["g"].copy_(inputs["g"])
        graph.replay()
        torch.cuda.synchronize()
        want_out, want_state = bw._call(inputs, "cake")
        assert torch.equal(out, want_out) and torch.equal(state, want_state)


def test_two_routed_calls_of_one_capture_take_buffers_of_the_graph(route):
    """Two routed calls captured into one graph (the second reads the first's output state): each takes ZX buffers of
    its own in the capture (the graph's memory: the capture keeps none and the graph retains no release word for
    them), and each replay is bit for bit the eager pair."""
    if not ZX_SHAPES:
        pytest.skip("no ZX class on this arch")
    H, lengths, with_state = ZX_SHAPES[0]
    _routed(lengths, H, route)
    slow = bw._inputs(lengths, H, with_state, seed=43, gate_shift=6.0)
    fast = bw._inputs(lengths, H, with_state, seed=43, gate_shift=2.0)
    args = dict(slow)
    args["g"] = slow["g"].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    kept = len(pkg._SPLIT_WS_IN_GRAPHS)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out1, state1 = bw._call(args, "cake")
        args2 = dict(args)
        args2["initial_state"] = state1
        out2, state2 = bw._call(args2, "cake")
    assert (bw._device().index or 0, stream.cuda_stream) not in pkg._ZX_BUFS_EAGER
    # the capture keeps no ZX buffer (at most a split workspace of a few KiB)
    assert all(buf.numel() < (1 << 20) for buf, _word in pkg._SPLIT_WS_IN_GRAPHS[kept:])
    for inputs in (slow, fast, slow):
        args["g"].copy_(inputs["g"])
        graph.replay()
        torch.cuda.synchronize()
        w1, s1 = bw._call(inputs, "cake")
        i2 = dict(inputs)
        i2["initial_state"] = s1
        w2, s2 = bw._call(i2, "cake")
        assert torch.equal(out1, w1) and torch.equal(state1, s1)
        assert torch.equal(out2, w2) and torch.equal(state2, s2)


def test_three_way_probe_preserves_csr_and_guard():
    """Only eligible H40 tables can switch to three active rows per head."""
    arch = _arch()
    if arch not in ("sm_100a", "sm_103a"):
        pytest.skip("the three-way split targets SM100 and SM103")
    device = bw._device()
    default_grid = 148 if arch == "sm_100a" else 152
    other_grid = 152 if arch == "sm_100a" else 148
    factor = 6 if arch == "sm_100a" else 10
    g = torch.full((14337, 40), 0.985, device=device, dtype=torch.float32)
    g_mid = torch.full((22529, 40), 0.994, device=device, dtype=torch.float32)
    ctab = torch.arange(1400, device=device, dtype=torch.int32)
    out = torch.empty_like(ctab)
    mode = torch.empty(1, device=device, dtype=torch.int32)
    flags = torch.empty_like(mode)

    def check(
        length,
        expected,
        *,
        rows=default_grid,
        grid=default_grid,
        guard=3,
        gate=g,
        bound=None,
        **kwargs,
    ):
        csr = 4 * rows
        size = csr + grid + 1 + guard
        out.fill_(-1)
        pkg._zx_probe.zx_probe(
            gate.data_ptr(),
            ctab.data_ptr(),
            size,
            out.data_ptr(),
            size,
            mode.data_ptr(),
            flags.data_ptr(),
            flags.numel(),
            rs=0,
            re=length,
            heads=40,
            total=length,
            window=64,
            windows=8,
            bound=(-945684 * 64 * factor // length) if bound is None else bound,
            csr_at=csr,
            csr_words=grid + 1,
            arch=arch,
            device_index=device.index or 0,
            stream=torch.cuda.current_stream().cuda_stream,
            **kwargs,
        )
        assert mode.item() == 0
        want = ctab[:size].clone()
        if expected:
            span = ((length + 383) // 384) * 6
            items = want[:480].view(3, 40, 4)
            items[:, :, 0] = 0
            items[:, :, 1] = torch.arange(40, device=device)
            items[:, :, 2] = torch.arange(3, device=device)[:, None] * span
            items[:, :, 3] = span
            want[csr : csr + grid + 1] = torch.arange(grid + 1, device=device).clamp(
                max=120
            )
        assert torch.equal(out[:size], want)

    check(8192, False)  # direct probes default to the original plan
    check(8192, True, record_cuts=True)
    check(14336, True, record_cuts=True, rows=120)
    check(8191, False, record_cuts=True)
    check(14337, False, record_cuts=True)
    check(8192, False, record_cuts=True, rows=119)
    check(8192, False, record_cuts=True, grid=default_grid - 1)
    check(8192, False, record_cuts=True, grid=other_grid)
    check(8192, False, record_cuts=True, guard=4)
    if arch == "sm_100a":
        # Seven-piece two-wave SM100 plans (280 rows, record_cuts=False) also
        # switch to three rows per head on mid-range decays.
        check(18432, True, rows=280, gate=g_mid, bound=-23500)
        check(21504, True, rows=280, gate=g_mid, bound=-14073)
        check(22528, True, rows=280, gate=g_mid, bound=-13434)
        check(22529, False, rows=280, gate=g_mid, bound=-13434)
        check(18432, False, rows=296, gate=g_mid, bound=-23500)
        check(18432, False, rows=280, record_cuts=True, gate=g_mid, bound=-23500)
        check(18432, False, rows=280, grid=other_grid, gate=g_mid, bound=-23500)
        check(18432, False, rows=280, guard=4, gate=g_mid, bound=-23500)


@needs_cudnn
def test_three_way_split_replay(route):
    """Change a single head across all three paths without recapturing the graph."""
    arch = _arch()
    expected_sm = {"sm_100a": 148, "sm_103a": 152}.get(arch)
    if expected_sm is None or loader.sm_count(bw._device().index or 0) != expected_sm:
        pytest.skip("the three-way split targets a 148-SM SM100 or 152-SM SM103 grid")
    cases = [
        (
            [8192],
            True,
            (
                (0, 8192, 0.985, 0, 120),
                (0, 2048, 0.9999, 0, 120),
                (6144, 8192, 0.9999, 0, None),
                (0, 8192, 0.9999, 1, 0),
                (0, 8192, 0.95, 0, None),
            ),
        )
    ]
    if arch == "sm_100a":
        cases.append(
            (
                [18432],
                False,
                (
                    (0, 18432, 0.994, 0, 120),
                    (0, 18432, 0.9999, 1, 0),
                    (0, 18432, 0.95, 0, None),
                ),
            )
        )
    raw = torch.cuda.current_stream().cuda_stream
    for lengths, expect_record_cuts, transitions in cases:
        launch = _routed(lengths, 40, route)
        assert bool(launch.flags & loader.V6_FLAG_RECORD_CUTS) is expect_record_cuts
        inputs = bw._inputs(lengths, 40, [1], seed=43)
        inputs["g"].fill_(0.95)
        bw._call(inputs, "cake")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, state = bw._call(inputs, "cake")
        for start, end, gate, mode, active in transitions:
            want_active = launch.num_items if active is None else active
            inputs["g"].fill_(0.95)
            inputs["g"][start:end, -1] = gate
            graph.replay()
            eager_out, eager_state = bw._call(inputs, "cake")
            assert _mode(launch) == mode
            buf = pkg._ZX_BUFS_EAGER[(bw._device().index or 0, raw)]
            assert buf.ctab[4 * launch.num_items + launch.grid].item() == want_active
            assert torch.equal(out, eager_out) and torch.equal(state, eager_state)
            ref_out, ref_state = bw._call(inputs, "cudnn")
            _check_all(
                out,
                state,
                ref_out,
                ref_state,
                lengths,
                f"T={lengths[0]} {start}:{end} g={gate}",
            )
