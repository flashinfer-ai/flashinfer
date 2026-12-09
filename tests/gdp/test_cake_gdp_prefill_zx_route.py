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

"""``chunk_gated_delta_product(..., backend="cake")`` on SM100 / SM103 for the batches of a ZX ROUTE class (one long
sequence beside 1-token sequences), with the route switched on: each call's own gates pick the program.

* Fast gates run the plan's program (the probe's mode 0): bit for bit the call without the route when the route's plan
  is the plan of that call. Medium gates run the program the class's probe bound picks for them (the ZX program on the
  shortest classes, where it is the faster one there).
* Slow gates run the ZX program (mode 1); every gate set matches cuDNN within FlashInfer's tolerance, per sequence too.
* Gates fast in any part of the long sequence (a fast prefix, suffix or middle beside slow gates) run the plan's
  program when every head has such a part: the ZX program, about twice as slow on fast gates, runs as soon as one
  head is slow in every probed part (half the heads slow, one head slow, the slow heads first or last).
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

pytestmark = pytest.mark.skipif(
    not bw._supported(),
    reason="the Cake GDP Blackwell prefill needs an SM100 / SM103 device with exported routes",
)
needs_cudnn = pytest.mark.skipif(
    not CUDNN_AVAILABLE, reason="the cudnn python frontend is not installed"
)


def _arch():
    return loader.arch_for_capability(get_compute_capability(bw._device()))


def _shapes():
    """Each class of the device's arch at its longest length, with its least and its most 1-token sequences."""
    out = []
    if not bw._supported():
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
    """The mode the probe's rule gives gates ``g`` [T, H] of a routed call of ``launch``, from the host (each head's
    fastest window of the long sequence, the call slow when the slowest of them stays above the class's bound), or
    None when that statistic lies within 64 of the bound (log2 rounding may differ there)."""
    n = bw.N_HH
    rs, length = sum(lengths[:-1]), lengths[-1]
    win = min((loader.ZX_PROBE_CHUNKS * 64 + n - 1) // n, length)
    nw = loader.ZX_PROBE_WINDOWS
    terms = torch.clamp(torch.round(torch.log2(g.float() + 1e-10) * 65536.0), max=0).to(
        torch.int64
    )
    sums = torch.stack(
        [
            terms[rs + (length - win) * k // max(nw - 1, 1) :][:win].sum(0)
            for k in range(nw)
        ]
    )
    stat = int(sums.min(0).values.max())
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
    for shift in (2.0, 4.0, 6.0):
        inputs = bw._inputs(lengths, H, with_state, seed=31, gate_shift=shift)
        route(True)
        out, state = bw._call(inputs, "cake")
        mode = _mode(launch)
        want = _probe_mode(inputs["g"], lengths, H, launch)
        if shift != 4.0:
            assert want == (1 if shift == 6.0 else 0), (shift, want)
        assert want is None or mode == want, (shift, mode, want)
        route(False)
        plain_out, plain_state = bw._call(inputs, "cake")
        if mode == 0 and same_plan:
            assert torch.equal(out, plain_out) and torch.equal(state, plain_state), (
                shift
            )
        if shift == 6.0:
            assert not torch.equal(out, plain_out), "slow gates run the ZX program"
        ref_out, ref_state = bw._call(inputs, "cudnn")
        _check_all(out, state, ref_out, ref_state, lengths, f"shift {shift}")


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
