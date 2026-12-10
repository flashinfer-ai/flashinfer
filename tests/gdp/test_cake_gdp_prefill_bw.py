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

"""``chunk_gated_delta_product(..., backend="cake")`` on SM100 / SM103: the Blackwell prefill body.

The reference is cuDNN's GDP engine (``backend="cudnn"``) on the same inputs:
the output and the final state agree within FlashInfer's kernel tolerance
(Frobenius relative error), per call and per sequence.  The batches are the
prefill request's shapes at reduced lengths: one-token sequences with a state
ahead of a long fresh sequence, one long sequence with a state, two long
sequences.  The call issues no synchronization when the host offsets are given,
so it captures into a CUDA graph; graphs of different offsets replay
independently.  State pools and BF16 / FP16 state: ``test_cake_gdp_prefill_state.py``.
"""

from __future__ import annotations

import array
import gc
import itertools
import json
import os
import subprocess
import sys
import time
import weakref

import pytest
import torch
import torch.nn.functional as F

import flashinfer
import flashinfer.cake_gdp_backend as backend
from flashinfer.cake_gdp_backend import cake_jit as loader
from flashinfer.gdp_prefill import chunk_gated_delta_product
from flashinfer.jit.env import has_flashinfer_jit_cache
from flashinfer.utils import get_compute_capability
from tests.gdn.test_helpers.cudnn_linear_attention import (
    CUDNN_AVAILABLE,
    rel_err,
)

K = 128
V = 64
N_HH = 3
TOLERANCE = 1e-2
SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))


def _device() -> torch.device:
    return torch.device("cuda:0")


def _supported() -> bool:
    return (
        torch.cuda.is_available()
        and get_compute_capability(_device()) in SUPPORTED_CAPABILITIES
        and backend.is_cake_gdp_prefill_supported(_device())
    )


pytestmark = pytest.mark.skipif(
    not _supported(),
    reason="the Cake GDP Blackwell prefill needs an SM100 / SM103 device with exported routes",
)
needs_cudnn = pytest.mark.skipif(
    not CUDNN_AVAILABLE, reason="the cudnn python frontend is not installed"
)


@pytest.fixture(autouse=not has_flashinfer_jit_cache(), scope="module")
def warmup_jit():
    if _supported():
        arch = loader.arch_for_capability(get_compute_capability(_device()))
        prefixes = tuple(
            f"{loader.library_name(name, arch)}_"
            for name in loader.ROUTES[arch][loader.PREFILL_ROUTE]
        )
        specs = [
            spec
            for spec in loader.specs_for_arch(arch)
            if any(spec.name.startswith(p) for p in prefixes)
        ]
        flashinfer.jit.build_jit_specs(specs, verbose=False)
    yield


def _inputs(lengths, H, with_state, *, seed=0, n=N_HH, gate_shift=2.0):
    """The request's inputs: L2-normalized q / k, BF16 v, FP32 gates in (0, 1) (``exp(-softplus(x / 2 -
    gate_shift))``: the larger the shift, the slower the decay), FP32 betas, a random initial state for the sequences
    of ``with_state`` and a zero one for the others."""
    g = torch.Generator(device=_device()).manual_seed(seed)
    device = _device()
    T = sum(lengths)

    def unit(rows):
        x = torch.randn(rows, H, K, generator=g, device=device)
        return F.normalize(x, dim=-1).to(torch.bfloat16)

    state = 0.1 * torch.randn(len(lengths), H, V, K, generator=g, device=device)
    state *= torch.tensor(with_state, dtype=torch.float32, device=device)[
        :, None, None, None
    ]
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    return {
        "q": unit(T),
        "k": unit(T * n),
        "v": torch.randn(T * n, H, V, generator=g, device=device).to(torch.bfloat16),
        "g": torch.exp(
            -F.softplus(
                0.5 * torch.randn(T, H, generator=g, device=device) - gate_shift
            )
        ),
        "beta": torch.rand(T * n, H, generator=g, device=device),
        "num_householder": n,
        "initial_state": state.contiguous(),
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device=device),
        "cu_seqlens_cpu": torch.tensor(cu, dtype=torch.int32),
    }


def _call(inputs, backend_name, **kwargs):
    args = dict(inputs)
    host = args.pop("cu_seqlens_cpu")
    if backend_name == "cake":
        kwargs.setdefault("cu_seqlens_cpu", host)
    args.update(kwargs)
    return chunk_gated_delta_product(
        **{"output_final_state": True, **args}, backend=backend_name
    )


def _check_close(name, actual, expected, cu):
    assert torch.isfinite(actual).all(), f"{name}: non-finite values"
    error = rel_err(actual, expected)
    assert error < TOLERANCE, f"{name}: relative error {error:.3e}"


# The request's batches at reduced lengths: (H, lengths, which sequences carry a state).
REQUEST_SHAPES = [
    *[
        (H, [1] * d + [L - d], [1] * d + [0])
        for H in (10, 80)
        for L in (2048, 8192)
        for d in (0, 1, 4, 15)
    ],
    *[(H, [8192], [1]) for H in (10, 20, 40, 80)],
    *[(H, [4608, 3584], [1, 0]) for H in (10, 40)],
]


@needs_cudnn
@pytest.mark.parametrize(
    "H,lengths,with_state",
    REQUEST_SHAPES,
    ids=[
        f"H{H}_N{len(lengths)}_T{sum(lengths)}_{''.join(map(str, s))}"
        for H, lengths, s in REQUEST_SHAPES
    ],
)
def test_matches_cudnn_on_the_request_shapes(H, lengths, with_state):
    inputs = _inputs(lengths, H, with_state, seed=sum(lengths) + H)
    out, state = _call(inputs, "cake")
    ref_out, ref_state = _call(inputs, "cudnn")
    assert out.shape == ref_out.shape and state.shape == ref_state.shape
    _check_close("output", out, ref_out, lengths)
    _check_close("final state", state, ref_state, lengths)
    # per sequence: a long sequence must not hide a wrong short one
    start = 0
    for seq, length in enumerate(lengths):
        _check_close(
            f"output of sequence {seq}",
            out[start : start + length],
            ref_out[start : start + length],
            lengths,
        )
        _check_close(f"state of sequence {seq}", state[seq], ref_state[seq], lengths)
        start += length


def _plan(lengths, H):
    return loader.prefill_v6_plan(
        [0, *itertools.accumulate(lengths)],
        num_heads=H,
        num_householder=N_HH,
        sm_count=loader.sm_count(_device().index or 0),
        arch=loader.arch_for_capability(get_compute_capability(_device())),
    )


def _record_plan(lengths, H):
    return loader.prefill_v6_record_plan(
        [0, *itertools.accumulate(lengths)],
        num_heads=H,
        num_householder=N_HH,
        sm_count=loader.sm_count(_device().index or 0),
        arch=loader.arch_for_capability(get_compute_capability(_device())),
    )


def _choice(lengths, H):
    return loader.prefill_v6_plan_choice(
        [0, *itertools.accumulate(lengths)],
        num_heads=H,
        num_householder=N_HH,
        sm_count=loader.sm_count(_device().index or 0),
        arch=loader.arch_for_capability(get_compute_capability(_device())),
    )


@needs_cudnn
@pytest.mark.parametrize(
    "H,lengths,split,record_split",
    [
        (
            20,
            [64] * 64,
            False,
            False,
        ),  # short sequences: the block build, rows past the grid
        (
            40,
            [1] * 15 + [1024],
            True,
            False,
        ),  # a 1K sequence the plan of record runs whole: the plan cuts it, the 1-token rows on the idle CTAs
        (
            10,
            [1] * 40 + [20000] + [1] * 3,
            True,
            True,
        ),  # a cut sequence: the 1-token rows stack on the CTAs with room
        (20, [0, 1, 0, 9000], True, True),  # empty sequences: their state copies
    ],
    ids=["block-wrap", "split-floor", "split-lists", "split-empty"],
)
def test_mixed_batches_of_both_builds(H, lengths, split, record_split):
    """One-token, empty and long sequences in one call, on the build the plan picks, against cuDNN."""
    plan = _plan(lengths, H)
    assert plan.split == split and plan.grid <= loader.sm_count(_device().index or 0)
    assert _record_plan(lengths, H).split == record_split
    if split:
        # every (sequence, head) of the batch in the per-CTA lists (no pad row)
        assert len(plan.offsets) == plan.grid + 1
        assert plan.offsets[-1] == len(plan.rows)
        assert {(seq, head) for seq, head, _cut, _span in plan.rows} == {
            (seq, head) for seq in range(len(lengths)) for head in range(H)
        }
    else:
        assert len(plan.rows) > plan.grid
    with_state = [int(length == 1) for length in lengths]
    inputs = _inputs(lengths, H, with_state, seed=7)
    out, state = _call(inputs, "cake")
    ref_out, ref_state = _call(inputs, "cudnn")
    _check_close("output", out, ref_out, lengths)
    _check_close("final state", state, ref_state, lengths)


# Batches the chooser plans otherwise than the plan of record (another cut floor), on both arches.
CHOSEN_SHAPES = [
    (20, [1] * 16 + [1024]),
    (40, [1] * 8 + [1024]),
    (24, [1] * 16 + [2048]),
    (80, [1] * 4 + [2048]),
    (20, [2500, 1596]),
]


@needs_cudnn
@pytest.mark.parametrize(
    "H,lengths",
    CHOSEN_SHAPES,
    ids=[f"H{H}_N{len(x)}_T{sum(x)}" for H, x in CHOSEN_SHAPES],
)
def test_the_chosen_plan_and_the_plan_of_record_agree(H, lengths, monkeypatch):
    """The plan the chooser launches and the plan of record (a different cut of the long sequence) both match
    cuDNN within FlashInfer's tolerance, and each other, per sequence."""
    assert _choice(lengths, H) != "main"
    assert _plan(lengths, H) != _record_plan(lengths, H)
    with_state = [int(length == 1) for length in lengths]
    inputs = _inputs(lengths, H, with_state, seed=13)
    out, state = _call(inputs, "cake")
    ref_out, ref_state = _call(inputs, "cudnn")

    def record_launch(cu, *, state_dtype="f32", pool=False, hybrid=False, **kw):
        # the plan of record of the whole batch (no hybrid launch)
        offsets = cu.tolist() if isinstance(cu, torch.Tensor) else list(cu)
        plan = loader.prefill_v6_record_plan(offsets, **kw)
        return loader.v6_launch_of_plan(
            kw["arch"], plan, offsets, state_dtype=state_dtype, pool=pool
        )

    monkeypatch.setattr(loader, "prefill_v6_launch", record_launch)
    rec_out, rec_state = _call(inputs, "cake")
    monkeypatch.undo()
    for name, a, b in (
        ("output", out, ref_out),
        ("final state", state, ref_state),
        ("output (plan of record)", rec_out, ref_out),
        ("final state (plan of record)", rec_state, ref_state),
        ("output (chosen vs record)", out, rec_out),
        ("final state (chosen vs record)", state, rec_state),
    ):
        _check_close(name, a, b, lengths)
    start = 0
    for seq, length in enumerate(lengths):
        _check_close(
            f"output of sequence {seq}",
            out[start : start + length],
            rec_out[start : start + length],
            lengths,
        )
        _check_close(f"state of sequence {seq}", state[seq], rec_state[seq], lengths)
        start += length


@needs_cudnn
@pytest.mark.parametrize("gate_shift", [2.0, 6.0], ids=["fast_gates", "slow_gates"])
def test_the_cuts_of_record_and_the_near_start_rule_agree(gate_shift, monkeypatch):
    """H40 with an 8K prefill beside one-token sequences, a batch whose launch takes the cuts of record
    (V6_FLAG_RECORD_CUTS): that launch and the same plan under the near-start rule (the flag cleared) both match
    cuDNN within FlashInfer's tolerance, and each other, with fast gates and with slow ones (whose cuts saturate only
    past 128 chunks of warm-up: under the cuts of record the 8K sequence runs unsplit)."""
    H, lengths = 40, [1] * 4 + [8192]
    cu = [0, *itertools.accumulate(lengths)]
    arch = loader.arch_for_capability(get_compute_capability(_device()))
    sm = loader.sm_count(_device().index or 0)
    launch = loader.prefill_v6_launch(
        cu, num_heads=H, num_householder=N_HH, sm_count=sm, arch=arch
    )
    assert launch.split and launch.flags == (
        loader.V6_FLAG_RECORD_CUTS | loader.V6_FLAG_E2_PROBE
    )
    inputs = _inputs(lengths, H, [1] * 4 + [0], seed=17, gate_shift=gate_shift)
    out, state = _call(inputs, "cake")
    ref_out, ref_state = _call(inputs, "cudnn")
    real = loader.prefill_v6_launch

    def near_start_launch(*args, **kwargs):
        return real(*args, **kwargs)._replace(flags=0)

    monkeypatch.setattr(loader, "prefill_v6_launch", near_start_launch)
    near_out, near_state = _call(inputs, "cake")
    monkeypatch.undo()
    for name, a, b in (
        ("output", out, ref_out),
        ("final state", state, ref_state),
        ("output (near-start)", near_out, ref_out),
        ("final state (near-start)", near_state, ref_state),
        ("output (record vs near-start)", out, near_out),
        ("final state (record vs near-start)", state, near_state),
    ):
        _check_close(name, a, b, lengths)


def _cuts(plan, seq):
    return sorted({cut for s, head, cut, span in plan.rows if s == seq and head == 0})


@needs_cudnn
def test_a_sequence_agrees_alone_and_in_a_batch():
    """A sequence the chooser cuts one way alone and another way in a batch (the batch's one-token sequences change
    the plan) gives the same output and state within FlashInfer's tolerance."""
    found = None
    for H, L, d in (
        (20, 2048, 16),
        (20, 1024, 64),
        (24, 2048, 32),
        (40, 1024, 16),
        (20, 2048, 64),
    ):
        alone, batch = _plan([L], H), _plan([1] * d + [L], H)
        if _cuts(alone, 0) != _cuts(batch, d):
            found = (H, L, d)
            break
    assert found is not None, "no batch changes the long sequence's cuts"
    H, L, d = found
    long_in = _inputs([L], H, [1], seed=17)
    short_in = _inputs([1] * d, H, [1] * d, seed=18)
    cu = [0, *itertools.accumulate([1] * d + [L])]
    batch_in = {
        key: torch.cat([short_in[key], long_in[key]])
        for key in ("q", "k", "v", "g", "beta", "initial_state")
    }
    batch_in.update(
        num_householder=N_HH,
        cu_seqlens=torch.tensor(cu, dtype=torch.int32, device=_device()),
        cu_seqlens_cpu=torch.tensor(cu, dtype=torch.int32),
    )
    out_alone, state_alone = _call(long_in, "cake")
    out_batch, state_batch = _call(batch_in, "cake")
    _check_close("output alone vs in the batch", out_batch[d:], out_alone, [L])
    _check_close("state alone vs in the batch", state_batch[d], state_alone[0], [L])
    ref_out, ref_state = _call(batch_in, "cudnn")
    _check_close("output in the batch", out_batch, ref_out, cu)
    _check_close("state in the batch", state_batch, ref_state, cu)


def _graph(inputs, out, state):
    stream = torch.cuda.Stream(device=_device())
    stream.wait_stream(torch.cuda.current_stream(_device()))
    with torch.cuda.stream(stream):
        _call(inputs, "cake", output=out, output_state=state)  # warm-up, eager
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _call(inputs, "cake", output=out, output_state=state)
    return graph


def test_graphs_of_different_offsets_replay_independently():
    """Graphs captured over the same token count with different sequence offsets (a long sequence alone, 8 and 15
    one-token sequences ahead of it, two long sequences, short sequences on the block build) replay in any order,
    and a replay after new input values matches an eager call on those values."""
    H, T = 20, 4096
    batches = {
        "alone": ([T], [0]),
        "mixed": ([1] * 8 + [T - 8], [1] * 8 + [0]),
        "d15": ([1] * 15 + [T - 15], [1] * 15 + [0]),
        "two": ([2500, T - 2500], [1, 0]),
        "block": ([64] * 64, [1] * 64),
    }
    assert not _plan(*batches["block"][:1], H).split
    runs = {}
    for name, (lengths, with_state) in batches.items():
        inputs = _inputs(lengths, H, with_state, seed=11)
        out = torch.empty(T, H, V, dtype=torch.bfloat16, device=_device())
        state = torch.empty(len(lengths), H, V, K, device=_device())
        runs[name] = (inputs, out, state, _graph(inputs, out, state))
    for name in (
        "alone",
        "mixed",
        "d15",
        "two",
        "block",
        "alone",
        "d15",
        "mixed",
        "block",
        "two",
    ):
        inputs, out, state, graph = runs[name]
        out.fill_(float("nan"))
        state.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        eager_out, eager_state = _call(inputs, "cake")
        assert torch.equal(out, eager_out), name
        assert torch.equal(state, eager_state), name
    # new values in the captured input buffers
    inputs, out, state, graph = runs["mixed"]
    fresh = _inputs(batches["mixed"][0], H, batches["mixed"][1], seed=12)
    for key in ("q", "k", "v", "g", "beta", "initial_state"):
        inputs[key].copy_(fresh[key])
    graph.replay()
    torch.cuda.synchronize()
    eager_out, eager_state = _call(inputs, "cake")
    assert torch.equal(out, eager_out) and torch.equal(state, eager_state)


def test_a_graph_keeps_its_item_table_after_many_eager_batches():
    """A graph captured after an eager call of its batch reuses that call's device item table; eager calls of
    more distinct batches than the eager cache holds afterwards leave the graph's table intact."""
    H, T = 10, 3000
    lengths = [1] * 3 + [T - 3]
    inputs = _inputs(lengths, H, [1] * 3 + [0], seed=21)
    out = torch.empty(T, H, V, dtype=torch.bfloat16, device=_device())
    state = torch.empty(len(lengths), H, V, K, device=_device())
    graph = _graph(inputs, out, state)
    for extra in range(backend._ITEM_TABLES_EAGER_MAX + 8):
        other = [1] * (extra % 5) + [T - extra % 5 - extra - 1, extra + 1]
        _call(_inputs(other, H, [0] * len(other), seed=extra), "cake")
    out.fill_(float("nan"))
    state.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    eager_out, eager_state = _call(inputs, "cake")
    assert torch.equal(out, eager_out) and torch.equal(state, eager_state)


@needs_cudnn
@pytest.mark.parametrize(
    "H,lengths",
    [(10, [1] * 4 + [8192]), (20, [1] * 15 + [4085])],
    ids=["H10_d4", "H20_d15"],
)
def test_an_eager_call_after_a_cold_capture_of_its_batch(H, lengths):
    """The first call of a split batch is a CUDA graph capture (no eager warm-up of that batch; the program was
    loaded by another batch), so its item table is first seen during capture and filled only by a replay.  An
    eager call of that batch before any replay must not read that table: it matches cuDNN, then the replay and
    a later eager call equal it bitwise."""
    with_state = [1] * (len(lengths) - 1) + [0]
    _call(_inputs([1, 1, 2046], 10, [1, 1, 0], seed=99), "cake")  # another batch
    inputs = _inputs(lengths, H, with_state, seed=7)
    assert _plan(lengths, H).split
    T = sum(lengths)
    out = torch.empty(T, H, V, dtype=torch.bfloat16, device=_device())
    state = torch.empty(len(lengths), H, V, K, device=_device())
    stream = torch.cuda.Stream(device=_device())
    stream.wait_stream(torch.cuda.current_stream(_device()))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):  # the first call of this batch
        _call(inputs, "cake", output=out, output_state=state)
    torch.cuda.synchronize()
    eager_out, eager_state = _call(inputs, "cake")  # before any replay
    ref_out, ref_state = _call(inputs, "cudnn")
    _check_close("eager output before replay", eager_out, ref_out, lengths)
    _check_close("eager final state before replay", eager_state, ref_state, lengths)
    out.fill_(float("nan"))
    state.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager_out) and torch.equal(state, eager_state)
    again_out, again_state = _call(inputs, "cake")
    assert torch.equal(again_out, eager_out) and torch.equal(again_state, eager_state)


# A graph replayed after the caller rewrote cu_seqlens in place with other lengths (same N and T): the captured
# plan no longer matches the batch.  The kernel compares the planned offsets with the device ones and then runs no
# item: it writes NaN to o[0, 0, :2] (one 32-bit word) and final state [0, 0, 0, 0] and leaves every other value as it was,
# with no out-of-bounds read and the CUDA context intact; replayed again on the restored batch, the same graph
# gives the eager call's outputs bit for bit.  Each case runs in its own process with CUDA_LAUNCH_BLOCKING=1.
_STALE_CHILD = """
import json, sys, torch
from tests.gdp.test_cake_gdp_prefill_bw import K, V, _call, _device, _graph, _inputs
x, y = json.loads(sys.argv[1])
H, T = 10, sum(x)
ix, iy = _inputs(x, H, [1] * len(x), seed=31), _inputs(y, H, [1] * len(y), seed=32)
keys = ("q", "k", "v", "g", "beta", "initial_state", "cu_seqlens", "cu_seqlens_cpu")
kept = {key: ix[key].clone() for key in keys}
out = torch.zeros(T, H, V, dtype=torch.bfloat16, device=_device())
state = torch.zeros(len(x), H, V, K, device=_device())
graph = _graph(ix, out, state)
for key in keys:
    ix[key].copy_(iy[key])
out.fill_(0.5)
state.fill_(0.5)
result = {"error": None}
try:
    graph.replay()
    torch.cuda.synchronize()
    result["marker"] = bool(out[0, 0, :2].isnan().all() and state[0, 0, 0, 0].isnan())
    out[0, 0, :2] = 0.5
    state[0, 0, 0, 0] = 0.5
    result["rest_kept"] = bool((out == 0.5).all() and (state == 0.5).all())
    for key in keys:
        ix[key].copy_(kept[key])
    graph.replay()
    torch.cuda.synchronize()
    eager_out, eager_state = _call(ix, "cake")
    result["restored"] = bool(torch.equal(out, eager_out) and torch.equal(state, eager_state))
except Exception as exc:
    result["error"] = str(exc).splitlines()[0]
try:
    result["context_alive"] = float(torch.ones(4, device=_device()).sum()) == 4.0
except Exception:
    result["context_alive"] = False
print("STALE " + json.dumps(result))
"""


@pytest.mark.parametrize(
    "captured,replayed",
    [
        ([1] * 4 + [4092], [4092] + [1] * 4),
        ([3996, 100], [100, 3996]),
        ([2048, 2048], [3000, 1096]),
        ([2048, 2048], [0, 4096]),
        ([256] * 16, [255] + [256] * 14 + [257]),
        ([36864, 28672], [28672, 36864]),
    ],
    ids=[
        "tiny-moves",
        "long-shrinks",
        "rebalance",
        "to-empty",
        "block-shift",
        "slow-gate-swap",
    ],
)
def test_a_graph_replayed_on_other_lengths_fails_explicitly(captured, replayed):
    env = {**os.environ, "CUDA_LAUNCH_BLOCKING": "1"}
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc = subprocess.run(
        [sys.executable, "-c", _STALE_CHILD, json.dumps([captured, replayed])],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        cwd=root,
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("STALE ")]
    assert lines, (
        f"the child process died (exit {proc.returncode}): {proc.stderr[-2000:]}"
    )
    result = json.loads(lines[-1][len("STALE ") :])
    assert result == {
        "error": None,
        "marker": True,
        "rest_kept": True,
        "restored": True,
        "context_alive": True,
    }, result


def test_back_to_back_eager_calls_of_new_batches():
    """Eager calls of batches the process has not planned, issued back to back without a synchronization: each
    call uploads its item table on the copy stream while the previous call's kernel still runs (a split build's
    workspace is the stream's resident one).  The upload never lands in memory that kernel still uses (its
    workspaces freed on the compute stream), so every call equals the same call made alone, bit for bit."""
    H = 10
    batches = [[1] * (i % 3) + [24576 - 192 * i] for i in range(8)]
    inputs = [
        _inputs(b, H, [1] * (len(b) - 1) + [0], seed=40 + i)
        for i, b in enumerate(batches)
    ]

    def cold():
        backend._ITEM_TABLES_EAGER.clear()
        loader.clear_plan_caches()

    alone = []
    for x in inputs:
        cold()
        alone.append(_call(x, "cake"))
        torch.cuda.synchronize()
    for _ in range(3):
        cold()
        together = [_call(x, "cake") for x in inputs]
        torch.cuda.synchronize()
        for i, (a, b) in enumerate(zip(alone, together, strict=True)):
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), f"batch {i}"


def _resident(stream):
    """The resident split workspace (buffer, zero words) of ``stream`` on the test device."""
    return backend._SPLIT_WS_EAGER[(_device().index or 0, stream.cuda_stream)]


def test_the_split_workspace_is_resident_and_left_zero():
    """Split launches of batches of growing and shrinking N x H, slow gates (no cut saturates: every owner waits for
    its seed-done count) and an initial state on every sequence: every launch on a stream reuses its resident
    workspace (no fill, the same buffer while it fits), leaves the buffer's zero words zero, and gives bit for bit the
    output and state of the same call on a fresh zeroed workspace."""
    stream = torch.cuda.current_stream(_device())
    batches = [
        (10, [8192]),
        (20, [1] * 15 + [4085]),
        (10, [1] * 3 + [5000, 3189]),
        (40, [8192]),
        (10, [1] * 7 + [8185]),
        (24, [4096]),
        (80, [4096]),
    ]
    batches = [(H, lengths) for H, lengths in batches if _plan(lengths, H).split]
    assert len(batches) >= 5, batches
    runs = [
        _inputs(lengths, H, [1] * len(lengths), seed=60 + i, gate_shift=6.0)
        for i, (H, lengths) in enumerate(batches)
    ]
    fresh = []
    for inputs in runs:
        backend._SPLIT_WS_EAGER.clear()
        fresh.append(_call(inputs, "cake"))
        torch.cuda.synchronize()
    backend._SPLIT_WS_EAGER.clear()
    held = None
    for sweep in range(2):
        for i, inputs in enumerate(runs):
            got = _call(inputs, "cake")
            torch.cuda.synchronize()
            buf, zero = _resident(stream)
            assert not buf[: 4 * zero].any(), f"batch {i}: a seed-done word stayed set"
            if sweep == 1:
                # the first sweep grew the buffer to every batch: the second reuses it
                assert buf.data_ptr() == held, f"batch {i}: the workspace was replaced"
            assert torch.equal(got[0], fresh[i][0]), f"batch {i}: output"
            assert torch.equal(got[1], fresh[i][1]), f"batch {i}: state"
        held = _resident(stream)[0].data_ptr()


def test_the_tensormap_workspace_is_resident():
    """Eager launches of batches of growing and shrinking grids on one stream take the stream's resident tensormap
    workspace (the same buffer once it fits every grid, the same view for the same grid) and give bit for bit the
    output and state of the same call on a fresh workspace."""
    stream = torch.cuda.current_stream(_device())
    key = (_device().index or 0, stream.cuda_stream)
    batches = [
        (10, [8192]),
        (20, [1] * 15 + [4085]),
        (40, [8192]),
        (24, [4096]),
        (80, [4096]),
    ]
    runs = [
        _inputs(lengths, H, [1] * len(lengths), seed=90 + i, gate_shift=4.0)
        for i, (H, lengths) in enumerate(batches)
    ]
    fresh = []
    for inputs in runs:
        backend._TMAP_WS_EAGER.clear()
        fresh.append(_call(inputs, "cake"))
        torch.cuda.synchronize()
    backend._TMAP_WS_EAGER.clear()
    held, views = None, {}
    for sweep in range(2):
        for i, inputs in enumerate(runs):
            got = _call(inputs, "cake")
            torch.cuda.synchronize()
            assert torch.equal(got[0], fresh[i][0]), f"batch {i}: output"
            assert torch.equal(got[1], fresh[i][1]), f"batch {i}: state"
            if key not in backend._TMAP_WS_EAGER:
                continue  # a routed call (ZX ROUTE) takes the route's buffers
            buf, kept = backend._TMAP_WS_EAGER[key]
            if sweep == 1:
                # the first sweep took the buffer and a view for every grid: the second takes the same ones
                assert buf.data_ptr() == held, f"batch {i}: the workspace was replaced"
                assert all(views[n] is v for n, v in kept.items()), (
                    f"batch {i}: a new view"
                )
        assert key in backend._TMAP_WS_EAGER, (
            "no eager launch took the resident workspace"
        )
        held = backend._TMAP_WS_EAGER[key][0].data_ptr()
        views = dict(backend._TMAP_WS_EAGER[key][1])


def test_split_workspaces_of_streams_and_graphs_are_their_own():
    """Two streams run split batches concurrently (no synchronization between them) while a graph captured on a third
    stream replays: each stream has its own resident workspace, the capture took its stream's warmed one (an eager
    call on that stream afterwards gets a new one), and every result equals the same call made alone, bit for bit."""
    H = 10
    a_in = _inputs([1] * 4 + [8188], H, [1] * 5, seed=71, gate_shift=6.0)
    b_in = _inputs([3000, 5192], H, [1, 1], seed=72, gate_shift=4.0)
    g_in = _inputs([1] * 2 + [6142], H, [1] * 3, seed=73, gate_shift=6.0)
    alone = {
        name: _call(x, "cake") for name, x in (("a", a_in), ("b", b_in), ("g", g_in))
    }
    torch.cuda.synchronize()
    T = 6144
    out = torch.empty(T, H, V, dtype=torch.bfloat16, device=_device())
    state = torch.empty(3, H, V, K, device=_device())
    graph = _graph(g_in, out, state)
    s_a, s_b = torch.cuda.Stream(device=_device()), torch.cuda.Stream(device=_device())
    s_g = torch.cuda.Stream(device=_device())
    for s in (s_a, s_b, s_g):
        s.wait_stream(torch.cuda.current_stream(_device()))
    for round_ in range(4):
        out.fill_(float("nan"))
        state.fill_(float("nan"))
        for s in (s_a, s_b, s_g):
            s.wait_stream(torch.cuda.current_stream(_device()))
        with torch.cuda.stream(s_a):
            got_a = _call(a_in, "cake")
        with torch.cuda.stream(s_b):
            got_b = _call(b_in, "cake")
        with torch.cuda.stream(s_g):
            graph.replay()
        torch.cuda.synchronize()
        assert _resident(s_a)[0].data_ptr() != _resident(s_b)[0].data_ptr()
        for name, got in (("a", got_a), ("b", got_b), ("g", (out, state))):
            assert torch.equal(got[0], alone[name][0]), (round_, name, "output")
            assert torch.equal(got[1], alone[name][1]), (round_, name, "state")
    graphs = {t.data_ptr() for t, _word in backend._SPLIT_WS_IN_GRAPHS}
    for s in (s_a, s_b):
        assert _resident(s)[0].data_ptr() not in graphs


def test_a_small_captured_split_workspace_takes_no_release_word(monkeypatch):
    """Within the keep budget a capture's split workspace is kept for the life of the process and its graph retains
    no user object (no release word); past the budget the graph takes one."""
    H = 10
    lens = [1] * 3 + [8189]
    assert _plan(lens, H).split
    x = _inputs(lens, H, [1] * len(lens), seed=91, gate_shift=6.0)
    want = _call(x, "cake")
    torch.cuda.synchronize()
    out = torch.empty(sum(lens), H, V, dtype=torch.bfloat16, device=_device())
    state = torch.empty(len(lens), H, V, K, device=_device())
    monkeypatch.setattr(backend, "_graph_kept_bytes", 0)
    graph = _graph(x, out, state)
    buf, word = backend._SPLIT_WS_IN_GRAPHS[-1]
    assert word is None and backend._graph_kept_bytes == buf.numel()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, want[0]) and torch.equal(state, want[1])
    monkeypatch.setattr(backend, "_GRAPH_KEEP_BYTES", 0)
    graph2 = _graph(x, out, state)
    assert backend._SPLIT_WS_IN_GRAPHS[-1][1] is not None, (
        "no release word past the budget: the user-object hook is not available"
    )
    del graph, graph2


def test_a_graphs_split_workspace_is_released_with_the_graph(monkeypatch):
    """Each graph keeps the split workspace it took while it lives: destroying one graph releases its buffer alone
    (dropped at the next capture or workspace growth, with its capture entry), the other graph keeps its buffer and
    replays bit for bit, and a graph captured afterwards takes a workspace of its own.  (No keep budget, so every
    graph takes a release word.)"""
    monkeypatch.setattr(backend, "_GRAPH_KEEP_BYTES", 0)
    H = 10
    lengths = {"a": [1] * 3 + [8189], "b": [1] * 5 + [6139], "c": [7168]}
    assert all(_plan(lens, H).split for lens in lengths.values())
    ins = {
        name: _inputs(lens, H, [1] * len(lens), seed=81 + i, gate_shift=6.0)
        for i, (name, lens) in enumerate(lengths.items())
    }
    alone = {name: _call(x, "cake") for name, x in ins.items()}
    torch.cuda.synchronize()
    bufs = {
        name: (
            torch.empty(sum(lens), H, V, dtype=torch.bfloat16, device=_device()),
            torch.empty(len(lens), H, V, K, device=_device()),
        )
        for name, lens in lengths.items()
    }
    graphs, taken = {}, {}
    for name in ("a", "b"):
        graphs[name] = _graph(ins[name], *bufs[name])
        taken[name] = backend._SPLIT_WS_IN_GRAPHS[-1]
        assert taken[name][1] is not None, (
            "no release word: the user-object hook is not available"
        )
    refs = {name: weakref.ref(buf) for name, (buf, _word) in taken.items()}
    words = {name: word for name, (_buf, word) in taken.items()}
    del taken
    graphs.pop("b")
    gc.collect()
    torch.cuda.synchronize()
    deadline = time.monotonic() + 30.0
    while not words["b"].value and time.monotonic() < deadline:
        time.sleep(0.01)
    assert words["b"].value == 1, "the destroyed graph's release word was not set"
    assert words["a"].value == 0, "a live graph's release word was set"
    # the next capture drops the released buffer
    graphs["c"] = _graph(ins["c"], *bufs["c"])
    gc.collect()
    assert refs["b"]() is None, "the destroyed graph's workspace is still held"
    assert refs["a"]() is not None, "a live graph's workspace was dropped"
    held = {buf.data_ptr() for buf, _word in backend._SPLIT_WS_IN_GRAPHS}
    assert refs["a"]().data_ptr() in held
    assert not any(
        buf is refs["a"]() for buf, _zero in backend._SPLIT_WS_EAGER.values()
    )
    for name in ("a", "c"):
        out, state = bufs[name]
        out.fill_(float("nan"))
        state.fill_(float("nan"))
        graphs[name].replay()
        torch.cuda.synchronize()
        assert torch.equal(out, alone[name][0]), (name, "output")
        assert torch.equal(state, alone[name][1]), (name, "state")


def test_repeated_calls_are_bitwise_equal():
    inputs = _inputs([1] * 4 + [3000], 10, [1] * 4 + [0], seed=3)
    first = _call(inputs, "cake")
    second = _call(inputs, "cake")
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])


@needs_cudnn
def test_flag_sets_and_input_forms():
    """No initial state, no final state, unit gates / betas, int64 offsets and an FP16 output all take the one
    launch of the plan's build."""
    lengths = [1, 1, 2000]
    inputs = _inputs(lengths, 8, [1, 1, 0], seed=5)
    ref_out, ref_state = _call(inputs, "cudnn")
    # int64 offsets
    out, state = _call(
        {
            **inputs,
            "cu_seqlens": inputs["cu_seqlens"].long(),
            "cu_seqlens_cpu": inputs["cu_seqlens_cpu"].long(),
        },
        "cake",
    )
    _check_close("output (int64 offsets)", out, ref_out, lengths)
    _check_close("state (int64 offsets)", state, ref_state, lengths)
    # no final state: the output alone, the same values
    alone = _call(inputs, "cake", output_final_state=False)
    assert torch.equal(alone, out)
    # no initial state == a zero initial state
    zero = {**inputs, "initial_state": torch.zeros_like(inputs["initial_state"])}
    none_out, none_state = _call({**inputs, "initial_state": None}, "cake")
    zero_out, zero_state = _call(zero, "cake")
    assert torch.equal(none_out, zero_out) and torch.equal(none_state, zero_state)
    # unit gates / unit betas == tensors of ones
    ones_g = torch.ones_like(inputs["g"])
    ones_b = torch.ones_like(inputs["beta"])
    for kwargs, given in (
        ({"g": None}, {"g": ones_g}),
        ({"beta": None}, {"beta": ones_b}),
    ):
        a = _call({**inputs, **kwargs}, "cake")
        b = _call({**inputs, **given}, "cake")
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    # an FP16 call: converted in and out
    half = {
        **inputs,
        **{key: inputs[key].to(torch.float16) for key in ("q", "k", "v")},
    }
    half_out, _ = _call(half, "cake")
    assert half_out.dtype == torch.float16
    _check_close("output (fp16)", half_out, ref_out, lengths)


def test_empty_sequences():
    inputs = _inputs([0, 300, 0], 4, [1, 1, 1], seed=9)
    out, state = _call(inputs, "cake")
    assert torch.equal(state[0], inputs["initial_state"][0])
    assert torch.equal(state[2], inputs["initial_state"][2])
    assert torch.isfinite(out).all() and torch.isfinite(state).all()
    empty = _inputs([0, 0], 4, [1, 1], seed=10)
    out, state = _call(empty, "cake")
    assert out.shape[0] == 0 and torch.equal(state, empty["initial_state"])


@pytest.mark.parametrize("n", [1, 2, 4])
def test_other_householder_counts_are_refused(n):
    """The Blackwell programs are built for ``num_householder=3``; any other count is refused, not approximated."""
    inputs = _inputs([64], 4, [1], seed=2, n=n)
    with pytest.raises(ValueError, match=f"num_householder={n}"):
        _call(inputs, "cake")


# The slow-gate layout (cake_jit SLOW-GATE LAYOUT): batches whose long sequences the host gives two layouts in one
# item table, the device running the slow-gate rows of a (sequence, head) iff its gates decay slowly; the last four
# are batches of a whole-sequence class (E2_WHOLE: one slow-gate row per head over the whole sequence).
E2_SHAPES = [
    (10, [36864, 28672], [1, 0]),
    (40, [1] * 8 + [8192], [1] * 8 + [0]),
    (80, [4096], [0]),
    (80, [1, 1, 4096], [1, 1, 0]),
    (80, [1] * 32 + [4096], [1] * 32 + [0]),
    (24, [1] * 8 + [4096], [1] * 8 + [0]),
]
E2_IDS = [
    "C_H10",
    "H40_d8",
    "H80_L4096",
    "H80_L4096_d2",
    "H80_L4096_d32",
    "H24_L4096_d8",
]


def _e2_mode(monkeypatch, mode):
    # the slow-gate layout itself: without the SEQUENCE SLOTS, which replace it on the batches they take
    monkeypatch.setattr(loader, "SEQ_SLOTS_MODE", "off")
    monkeypatch.setattr(loader, "E2_MODE", mode)
    loader.clear_plan_caches()
    backend._ITEM_TABLES_EAGER.clear()


def _e2_launch(lengths, H):
    return loader.prefill_v6_launch(
        [0, *itertools.accumulate(lengths)],
        num_heads=H,
        num_householder=N_HH,
        sm_count=loader.sm_count(_device().index or 0),
        arch=loader.arch_for_capability(get_compute_capability(_device())),
    )


def _e2_band(lengths, H, monkeypatch):
    _e2_mode(monkeypatch, "auto")
    launch = _e2_launch(lengths, H)
    if not launch.candidate.endswith("/e2"):
        pytest.skip(f"{launch.candidate}: the batch is outside the slow-gate band here")
    return launch


# The SLOW-GATE PROBE (cake_jit, E2_PROBE) as the alt program's grid decides it: its threshold is the inference split
# builds' (log2 -14.43, fixed point 65536), scaled like the window scan of the program's rows.
E2_PROBE_THR_Q = round(-14.43 * 65536)
# the least distance of a head's window sum to the threshold for which a case's expected layout is exact here (the
# device's log2 is the approximate one: a few units per token from torch's)
E2_PROBE_MARGIN = 1024


def _e2_probe_pick(gates, launch):
    """The layout the slow-gate probe picks for the gates ``gates`` ([T, H]) on the dual table of ``launch``, and the
    least distance of a head's window sum to the threshold: "unprobed" (each head its own rows) or "force" (every
    head's slow-gate rows). The words after the table's wsw: K, the forced time, the window (the longest sequence's
    first token and its tokens), the per-CTA base loads and K load entries per CTA (``cost << 8 | slow << 7 | head``).
    A head is slow when the window's sum of min(0, rn(log2(g + 1e-10) 65536)), plus the window's scaling term, is
    above the threshold. No head slow keeps the table; every head slow forces; some slow forces iff the busiest CTA of
    the per-head layout (its base plus its entries of the heads' own modes) is modeled above the forced time."""
    w = array.array("i", launch.words)
    count, grid = launch.num_items, launch.grid
    guard_at = 4 * count + grid + 1
    at = guard_at + w[guard_at] + 2
    wsw, k, forced, rs, win = w[at : at + 5]
    # the table carries the probe (its words, the launch flag) iff wsw is not 0 and the probe's load model can force:
    # of E2_SHAPES every dual table except H 24 (where no slow-head set but every head makes its per-head layout
    # slower than the forced one); any other table four zero words: no window, its own rows
    probed = bool(launch.flags & loader.V6_FLAG_E2_PROBE)
    assert probed == (wsw != 0 and gates.shape[1] != 24), (
        probed,
        wsw,
        gates.shape[1],
    )
    if not probed:
        assert (k, forced, rs, win) == (0, 0, 0, 0), (k, forced, rs, win)
        return "unprobed", None
    H = gates.shape[1]
    assert win > 0 and H <= 128 and grid <= 256, (win, H, grid)
    window = gates[rs : rs + win].float()
    sums = (
        torch.round(torch.log2(window + 1e-10) * 65536.0)
        .clamp(max=0)
        .to(torch.int64)
        .sum(0)
        .tolist()
    )
    pacc = -(-E2_PROBE_THR_Q * (wsw - 12) // wsw) if wsw > 12 else 0
    margins = [pacc + x - E2_PROBE_THR_Q for x in sums]
    slow = [int(m > 0) for m in margins]
    margin = min(abs(m) for m in margins)
    if sum(slow) == 0:
        return "unprobed", margin
    if sum(slow) == H:
        return "force", margin
    base = w[at + 5 : at + 5 + grid]
    ents = w[at + 5 + grid : at + 5 + grid + grid * k]
    top = max(
        base[b]
        + sum(
            e >> 8 for e in ents[b * k : (b + 1) * k] if ((e >> 7) & 1) == slow[e & 127]
        )
        for b in range(grid)
    )
    return ("force" if top > forced else "unprobed"), margin


def _e2_halves(lengths, first, second):
    """Gates of ``first`` on the first half of each sequence and of ``second`` on its second half."""
    g = second["g"].clone()
    start = 0
    for length in lengths:
        g[start : start + length // 2] = first["g"][start : start + length // 2]
        start += length
    return g


@needs_cudnn
@pytest.mark.parametrize("H,lengths,with_state", E2_SHAPES, ids=E2_IDS)
def test_the_slow_gate_layout_follows_the_gates(H, lengths, with_state, monkeypatch):
    """A band batch: with fast gates the dual table runs the plan's layout, bit for bit the plan alone (E2 off);
    with slow gates it runs the slow-gate layout, bit for bit that layout alone (E2 force); both match cuDNN."""
    _e2_band(lengths, H, monkeypatch)
    for shift in (2.0, 6.0):
        inputs = _inputs(lengths, H, with_state, seed=23, gate_shift=shift)
        _e2_mode(monkeypatch, "auto")
        out, state = _call(inputs, "cake")
        _e2_mode(monkeypatch, "off" if shift == 2.0 else "force")
        same_out, same_state = _call(inputs, "cake")
        assert torch.equal(out, same_out) and torch.equal(state, same_state), shift
        ref_out, ref_state = _call(inputs, "cudnn")
        _check_close(f"output (shift {shift})", out, ref_out, lengths)
        _check_close(f"final state (shift {shift})", state, ref_state, lengths)


@needs_cudnn
@pytest.mark.parametrize(
    "shift", [2.5, 3.0, 4.0, 6.0], ids=["g25", "g3", "gmid", "gslow"]
)
@pytest.mark.parametrize("H,lengths,with_state", E2_SHAPES, ids=E2_IDS)
def test_the_slow_gate_layout_alone_matches_cudnn(
    H, lengths, with_state, shift, monkeypatch
):
    """The slow-gate layout forced whatever the gates (E2 force) matches cuDNN within FlashInfer's tolerance, per
    sequence too, including gates that decay too fast for it to be chosen."""
    _e2_band(lengths, H, monkeypatch)
    _e2_mode(monkeypatch, "force")
    inputs = _inputs(lengths, H, with_state, seed=29, gate_shift=shift)
    out, state = _call(inputs, "cake")
    ref_out, ref_state = _call(inputs, "cudnn")
    _check_close("output", out, ref_out, lengths)
    _check_close("final state", state, ref_state, lengths)
    start = 0
    for seq, length in enumerate(lengths):
        _check_close(
            f"output of sequence {seq}",
            out[start : start + length],
            ref_out[start : start + length],
            lengths,
        )
        _check_close(f"state of sequence {seq}", state[seq], ref_state[seq], lengths)
        start += length


@needs_cudnn
@pytest.mark.parametrize("H,lengths,with_state", E2_SHAPES, ids=E2_IDS)
def test_the_slow_gate_layout_is_chosen_per_head(H, lengths, with_state, monkeypatch):
    """Fast gates on the even heads and slow gates on the odd ones. Without the slow-gate probe each head takes its
    own layout, so the even heads equal the plan alone and the odd heads the slow-gate layout alone, bit for bit;
    with it (some head is slow throughout) the call runs exactly the layout of the probe's load model
    (``_e2_probe_pick``; a table without the probe each head's own rows), bit for bit. All match cuDNN."""
    launch = _e2_band(lengths, H, monkeypatch)
    inputs = _inputs(lengths, H, with_state, seed=37, gate_shift=2.0)
    slow = _inputs(lengths, H, with_state, seed=37, gate_shift=6.0)
    inputs["g"][:, 1::2] = slow["g"][:, 1::2]
    _e2_mode(monkeypatch, "auto")
    probed_out, probed_state = _call(inputs, "cake")
    monkeypatch.setattr(loader, "E2_PROBE", False)
    _e2_mode(monkeypatch, "auto")
    out, state = _call(inputs, "cake")
    _e2_mode(monkeypatch, "off")
    off_out, off_state = _call(inputs, "cake")
    _e2_mode(monkeypatch, "force")
    force_out, force_state = _call(inputs, "cake")
    assert torch.equal(out[:, 0::2], off_out[:, 0::2]) and torch.equal(
        state[:, 0::2], off_state[:, 0::2]
    )
    assert torch.equal(out[:, 1::2], force_out[:, 1::2]) and torch.equal(
        state[:, 1::2], force_state[:, 1::2]
    )
    pick, margin = _e2_probe_pick(inputs["g"], launch)
    assert margin is None or margin > E2_PROBE_MARGIN, margin
    want_out, want_state = (force_out, force_state) if pick == "force" else (out, state)
    assert torch.equal(probed_out, want_out) and torch.equal(
        probed_state, want_state
    ), pick
    ref_out, ref_state = _call(inputs, "cudnn")
    _check_close("output", out, ref_out, lengths)
    _check_close("final state", state, ref_state, lengths)


@needs_cudnn
@pytest.mark.parametrize("H,lengths,with_state", E2_SHAPES, ids=E2_IDS)
def test_the_slow_gate_probe_runs_the_layout_its_window_picks(
    H, lengths, with_state, monkeypatch
):
    """The slow-gate probe reads the mode window of the longest sequence (its first tokens) and runs exactly the
    layout its rule picks, bit for bit that layout alone: every head fast -> each head its own rows (unprobed: the
    dual table without the probe); every head slow -> the slow-gate layout alone (E2 force); each head fast on the
    first half of every sequence and slow on the second (time-varying gates: the window sees fast gates) -> unprobed;
    slow then fast (the window sees slow gates) -> force; one head slow throughout, and slow gates with a fast first
    half on the first heads and a fast second half on the others (the last heads slow in the window) -> the layout of
    the probe's load model (``_e2_probe_pick``). A table whose load model cannot force (the whole-sequence class of
    H 24) carries no probe and runs each head's own rows in every case. All match cuDNN."""
    launch = _e2_band(lengths, H, monkeypatch)
    fast = _inputs(lengths, H, with_state, seed=43, gate_shift=2.0)
    slow = _inputs(lengths, H, with_state, seed=43, gate_shift=6.0)
    q = lengths.index(max(lengths))  # the probed sequence: the longest
    s0, L = sum(lengths[:q]), lengths[q]
    one = {**fast, "g": fast["g"].clone()}
    one["g"][s0:, 0] = slow["g"][s0:, 0]
    each = {**slow, "g": slow["g"].clone()}
    each["g"][s0 : s0 + L // 2, : H // 2] = fast["g"][s0 : s0 + L // 2, : H // 2]
    each["g"][s0 + L // 2 :, H // 2 :] = fast["g"][s0 + L // 2 :, H // 2 :]
    cases = {
        "fast": (fast, "unprobed"),
        "every": (slow, "force"),
        "late": ({**fast, "g": _e2_halves(lengths, fast, slow)}, "unprobed"),
        "early": ({**fast, "g": _e2_halves(lengths, slow, fast)}, "force"),
        "one": (one, None),
        "each": (each, None),
    }
    for case, (inputs, pinned) in cases.items():
        want, margin = _e2_probe_pick(inputs["g"], launch)
        if margin is None:  # a table without the probe: every case runs its own rows
            assert want == "unprobed", (case, want)
        else:
            assert margin > E2_PROBE_MARGIN, (case, margin)
            assert pinned is None or want == pinned, (case, want)
        _e2_mode(monkeypatch, "auto")
        out, state = _call(inputs, "cake")
        if want == "force":
            _e2_mode(monkeypatch, "force")
        else:
            monkeypatch.setattr(loader, "E2_PROBE", False)
            _e2_mode(monkeypatch, "auto")
        same_out, same_state = _call(inputs, "cake")
        monkeypatch.setattr(loader, "E2_PROBE", True)
        assert torch.equal(out, same_out) and torch.equal(state, same_state), (
            case,
            want,
        )
        ref_out, ref_state = _call(inputs, "cudnn")
        _check_close(f"output ({case}: {want})", out, ref_out, lengths)
        _check_close(f"final state ({case}: {want})", state, ref_state, lengths)


@pytest.mark.parametrize("H,lengths,with_state", E2_SHAPES, ids=E2_IDS)
def test_a_slow_gate_graph_follows_the_gates_of_each_replay(
    H, lengths, with_state, monkeypatch
):
    """One graph of a band batch, replayed after its gates are rewritten in place (fast, slow, fast): each replay
    takes the layout its gates choose and equals the eager call on the same gates, bit for bit."""
    _e2_band(lengths, H, monkeypatch)
    T = sum(lengths)
    fast = _inputs(lengths, H, with_state, seed=41, gate_shift=2.0)
    slow = _inputs(lengths, H, with_state, seed=41, gate_shift=6.0)
    out = torch.zeros(T, H, V, dtype=torch.bfloat16, device=_device())
    state = torch.zeros(len(lengths), H, V, K, device=_device())
    inputs = {**fast, "g": fast["g"].clone()}
    graph = _graph(inputs, out, state)
    for gates in (fast, slow, fast):
        inputs["g"].copy_(gates["g"])
        graph.replay()
        torch.cuda.synchronize()
        eager_out, eager_state = _call({**inputs, "g": gates["g"]}, "cake")
        assert torch.equal(out, eager_out) and torch.equal(state, eager_state)


# ``use_qk_l2norm_in_kernel=True``: one pre-pass launch normalizes the raw q / k rows (FP32 sum and product, one
# rounding to BF16), then the prefill runs on the normalized operands.
L2NORM_EPS = 1e-6


# SEQUENCE SLOTS (cake_jit): batches of several cut sequences
SEQ_SLOT_SHAPES = [
    (10, [36864, 28672], [1, 0]),
    (20, [36864, 28672], [1, 0]),
    (96, [16384, 12288], [1, 0]),
    (80, [36864, 28672], [1, 0]),
]


def _seq_slots_mode(monkeypatch, mode):
    monkeypatch.setattr(loader, "SEQ_SLOTS_MODE", mode)
    loader.clear_plan_caches()
    backend._ITEM_TABLES_EAGER.clear()


@needs_cudnn
@pytest.mark.parametrize(
    "gates", ["fast", "slow", "mixh", "mixa", "one_slow"], ids=lambda x: x
)
@pytest.mark.parametrize(
    "H,lengths,with_state",
    SEQ_SLOT_SHAPES,
    ids=[f"H{H}_T{sum(x)}" for H, x, _s in SEQ_SLOT_SHAPES],
)
def test_the_sequence_slots_match_cudnn(H, lengths, with_state, gates, monkeypatch):
    """A batch of several cut sequences takes the sequence slots; under fast, slow and per-head mixed gates (the first
    half of the heads fast, the rest slow; alternating heads; one slow head) it matches cuDNN within FlashInfer's
    tolerance, per sequence too, and the pick's own plan (SEQ_SLOTS_MODE "off")."""
    _seq_slots_mode(monkeypatch, "auto")
    if not _e2_launch(lengths, H).candidate.endswith("/sq"):
        pytest.skip("the batch does not take the sequence slots on this device")
    inputs = _inputs(lengths, H, with_state, seed=41, gate_shift=2.0)
    if gates != "fast":
        slow = _inputs(lengths, H, with_state, seed=41, gate_shift=6.0)["g"]
        heads = {
            "slow": slice(None),
            "mixh": slice(H // 2, None),
            "mixa": slice(1, None, 2),
            "one_slow": slice(0, 1),
        }[gates]
        inputs["g"][:, heads] = slow[:, heads]
    out, state = _call(inputs, "cake")
    _seq_slots_mode(monkeypatch, "off")
    off_out, off_state = _call(inputs, "cake")
    _seq_slots_mode(monkeypatch, "auto")
    ref_out, ref_state = _call(inputs, "cudnn")
    _check_close("output", out, ref_out, lengths)
    _check_close("final state", state, ref_state, lengths)
    _check_close("output vs the pick's plan", out, off_out, lengths)
    _check_close("final state vs the pick's plan", state, off_state, lengths)
    start = 0
    for seq, length in enumerate(lengths):
        _check_close(
            f"output of sequence {seq}",
            out[start : start + length],
            ref_out[start : start + length],
            lengths,
        )
        _check_close(f"state of sequence {seq}", state[seq], ref_state[seq], lengths)
        start += length


def _raw_qk(inputs, *, seed):
    """Un-normalized q / k: the unit rows of ``inputs`` scaled per row by a magnitude in [0.05, 20)."""
    g = torch.Generator(device=_device()).manual_seed(seed)
    out = dict(inputs)
    for key in ("q", "k"):
        x = inputs[key].float()
        magnitude = 0.05 + 20 * torch.rand(x.shape[:-1], generator=g, device=_device())
        out[key] = (x * magnitude[..., None]).to(torch.bfloat16)
    return out


def _l2norm_ref(x):
    """The normalization the pre-pass computes: ``x * rsqrt(sum(x^2) + eps)`` in FP32, rounded once to BF16."""
    y = x.float()
    return (y * torch.rsqrt((y * y).sum(-1, keepdim=True) + L2NORM_EPS)).to(
        torch.bfloat16
    )


def _assert_within_one_ulp(name, actual, expected):
    """BF16 rows equal to the FP32 reference within one BF16 unit in the last place (the reference's rsqrt and
    summation order may differ in the last FP32 bits)."""
    assert actual.dtype == torch.bfloat16 and actual.is_contiguous(), name
    a, e = actual.float(), expected.float()
    ulp = torch.where(
        e == 0,
        torch.zeros_like(e),
        torch.ldexp(torch.ones_like(e), torch.frexp(e)[1] - 8),
    )
    assert ((a - e).abs() <= ulp).all(), f"{name}: max diff {(a - e).abs().max()}"
    assert (a != e).float().mean() < 1e-3, (
        f"{name}: {(a != e).float().mean():.2e} of the values differ"
    )


def _normalizer():
    arch = loader.arch_for_capability(get_compute_capability(_device()))
    return lambda q, k: backend._qk_l2norm.qk_l2norm(q, k, arch)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_l2norm_pre_pass_matches_the_fp32_normalization(dtype):
    """Dense and strided rows (q a view into a wider projection), BF16 and FP16, row counts that leave partial
    tiles, a zero row: every output row is the FP32 normalization within one BF16 ulp."""
    normalize = _normalizer()
    g = torch.Generator(device=_device()).manual_seed(31)
    for T, H in ((1, 1), (3, 5), (257, 6), (4099, 20)):
        q = (torch.randn(T, H, K, generator=g, device=_device()) * 7).to(dtype)
        k = (torch.randn(T * N_HH, H, K, generator=g, device=_device()) * 0.01).to(
            dtype
        )
        q[0, 0].zero_()
        q_out, k_out = normalize(q, k)
        _assert_within_one_ulp(f"q T={T} H={H}", q_out, _l2norm_ref(q))
        _assert_within_one_ulp(f"k T={T} H={H}", k_out, _l2norm_ref(k))
        assert torch.equal(q_out[0, 0], torch.zeros_like(q_out[0, 0]))
        # strided: q and k as head slices of one [T, 2H(+pad), K] projection buffer, rows in place
        wide = torch.randn(T * N_HH, 2 * H + 1, K, generator=g, device=_device()).to(
            dtype
        )
        qs, ks = wide[:T, :H], wide[:, H + 1 :]
        assert T == 1 or not (qs.is_contiguous() or ks.is_contiguous())
        q_s, k_s = normalize(qs, ks)
        q_d, k_d = normalize(qs.contiguous(), ks.contiguous())
        assert torch.equal(q_s, q_d) and torch.equal(k_s, k_d)


def test_the_l2norm_pre_pass_is_batch_invariant():
    """A batch above the streaming size (q + k over 128 MiB: 8 threads a row, streaming loads and stores) and a few
    of its rows alone (16 threads a row) give the same bits for every row."""
    normalize = _normalizer()
    g = torch.Generator(device=_device()).manual_seed(41)
    T, H = 8192, 20
    q = (torch.randn(T, H, K, generator=g, device=_device()) * 3).to(torch.bfloat16)
    k = torch.randn(T * N_HH, H, K, generator=g, device=_device()).to(torch.bfloat16)
    assert (q.numel() + k.numel()) * 2 > 128 << 20
    q_all, k_all = normalize(q, k)
    for lo, hi in ((0, 1), (77, 300), (T - 5, T)):
        q_few, k_few = normalize(q[lo:hi], k[lo * N_HH : hi * N_HH])
        assert torch.equal(q_few, q_all[lo:hi])
        assert torch.equal(k_few, k_all[lo * N_HH : hi * N_HH])
    _assert_within_one_ulp("q (streaming)", q_all, _l2norm_ref(q))
    _assert_within_one_ulp("k (streaming)", k_all, _l2norm_ref(k))


@needs_cudnn
@pytest.mark.parametrize(
    "H,lengths,with_state",
    [
        (10, [1] * 4 + [3000], [1] * 4 + [0]),
        (20, [8192], [1]),
        (20, [64] * 64, [1] * 64),
        (40, [4608, 3584], [1, 0]),
    ],
    ids=["mixed", "long", "block", "two"],
)
def test_qk_l2norm_in_kernel_matches_cudnn(H, lengths, with_state):
    """Raw q / k with ``use_qk_l2norm_in_kernel=True`` against cuDNN's in-kernel normalization, and equal to the
    call on the pre-normalized operands with the flag off."""
    inputs = _raw_qk(_inputs(lengths, H, with_state, seed=sum(lengths) + H), seed=H)
    out, state = _call(inputs, "cake", use_qk_l2norm_in_kernel=True)
    ref_out, ref_state = _call(inputs, "cudnn", use_qk_l2norm_in_kernel=True)
    _check_close("output", out, ref_out, lengths)
    _check_close("final state", state, ref_state, lengths)
    q_n, k_n = _normalizer()(inputs["q"], inputs["k"])
    pre_out, pre_state = _call({**inputs, "q": q_n, "k": k_n}, "cake")
    assert torch.equal(out, pre_out) and torch.equal(state, pre_state)


@needs_cudnn
def test_qk_l2norm_in_kernel_with_fp16_and_strided_inputs():
    """FP16 q / k / v and q / k as views into wider projection buffers take the one pre-pass launch."""
    lengths, H = [1, 1, 2000], 8
    inputs = _raw_qk(_inputs(lengths, H, [1, 1, 0], seed=5), seed=6)
    ref_out, ref_state = _call(inputs, "cudnn", use_qk_l2norm_in_kernel=True)
    half = {key: inputs[key].to(torch.float16) for key in ("q", "k", "v")}
    out, state = _call({**inputs, **half}, "cake", use_qk_l2norm_in_kernel=True)
    assert out.dtype == torch.float16
    _check_close("output (fp16)", out, ref_out, lengths)
    _check_close("state (fp16)", state, ref_state, lengths)
    T = sum(lengths)
    wq = torch.zeros(T, 2 * H, K, dtype=torch.bfloat16, device=_device())
    wk = torch.zeros(T * N_HH, 3 * H, K, dtype=torch.bfloat16, device=_device())
    wq[:, H:] = inputs["q"]
    wk[:, :H] = inputs["k"]
    strided = {**inputs, "q": wq[:, H:], "k": wk[:, :H]}
    s_out, s_state = _call(strided, "cake", use_qk_l2norm_in_kernel=True)
    d_out, d_state = _call(inputs, "cake", use_qk_l2norm_in_kernel=True)
    assert torch.equal(s_out, d_out) and torch.equal(s_state, d_state)


def test_qk_l2norm_in_kernel_captures_into_a_graph():
    """The pre-pass and the prefill capture into one CUDA graph; a replay over new raw q / k values equals an
    eager call on them."""
    lengths, H = [1] * 3 + [4093], 20
    inputs = _raw_qk(_inputs(lengths, H, [1] * 3 + [0], seed=21), seed=22)
    out = torch.empty(sum(lengths), H, V, dtype=torch.bfloat16, device=_device())
    state = torch.empty(len(lengths), H, V, K, device=_device())
    stream = torch.cuda.Stream(device=_device())
    stream.wait_stream(torch.cuda.current_stream(_device()))
    with torch.cuda.stream(stream):
        _call(
            inputs, "cake", output=out, output_state=state, use_qk_l2norm_in_kernel=True
        )
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _call(
            inputs, "cake", output=out, output_state=state, use_qk_l2norm_in_kernel=True
        )
    fresh = _raw_qk(_inputs(lengths, H, [1] * 3 + [0], seed=23), seed=24)
    for key in ("q", "k", "v", "g", "beta", "initial_state"):
        inputs[key].copy_(fresh[key])
    out.fill_(float("nan"))
    state.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    eager_out, eager_state = _call(inputs, "cake", use_qk_l2norm_in_kernel=True)
    assert torch.equal(out, eager_out) and torch.equal(state, eager_state)


@needs_cudnn
@pytest.mark.parametrize(
    "mode,state_dtype,use_l2norm",
    [
        ("dense", torch.float32, False),
        ("dense", torch.float32, True),
        ("dense", torch.bfloat16, False),
        ("pool_inplace", torch.float32, False),
        ("pool_disjoint", torch.float32, True),
        ("pool_inplace", torch.bfloat16, False),
        ("pool_inplace", torch.bfloat16, True),
    ],
    ids=[
        "dense_fp32",
        "dense_fp32_l2norm",
        "dense_bf16",
        "pool_fp32_inplace",
        "pool_fp32_disjoint_l2norm",
        "pool_bf16_inplace",
        "pool_bf16_inplace_l2norm",
    ],
)
def test_auto_routes_qualified_calls_to_cake_bitwise(
    monkeypatch, mode, state_dtype, use_l2norm
):
    """On SM100 / SM103, ``backend="auto"`` with ``cu_seqlens_cpu`` routes qualified dense, state-pool and
    in-kernel L2-norm calls to Cake: bitwise equal to ``backend="cake"`` and within tolerance of ``backend="cudnn"``."""
    import flashinfer.cudnn as cudnn_mod

    lengths, H = [1, 1, 1024], 8
    inputs = _inputs(lengths, H, [1, 1, 0], seed=301 + int(use_l2norm))
    if use_l2norm:
        inputs = _raw_qk(inputs, seed=302)
    device = _device()

    extra: dict = {
        "cu_seqlens_cpu": inputs["cu_seqlens_cpu"],
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": use_l2norm,
    }
    base = {k: v for k, v in inputs.items() if k != "cu_seqlens_cpu"}

    if mode == "dense":
        init = inputs["initial_state"].to(state_dtype).contiguous()

        def run(bname):
            out_s = torch.empty_like(init)
            return chunk_gated_delta_product(
                **{**base, "initial_state": init},
                output_state=out_s,
                backend=bname,
                **extra,
            )

    else:
        n_pool = 7
        slot_stride = H * V * K + 16
        gen = torch.Generator(device=device).manual_seed(303)
        raw = (
            0.1 * torch.randn(n_pool * slot_stride, generator=gen, device=device)
        ).to(state_dtype)
        slots = torch.tensor([5, 2, 4], dtype=torch.int32, device=device)

        def run(bname):
            init_p = raw.clone().as_strided(
                (n_pool, H, V, K), (slot_stride, V * K, K, 1)
            )
            out_p = (
                init_p
                if mode == "pool_inplace"
                else torch.zeros_like(raw).as_strided(
                    (n_pool, H, V, K), (slot_stride, V * K, K, 1)
                )
            )
            return chunk_gated_delta_product(
                **{**base, "initial_state": init_p},
                output_state=out_p,
                state_indices=slots,
                backend=bname,
                **extra,
            )

    ref_out, ref_state = run("cudnn")
    cake_out, cake_state = run("cake")

    called: list[str] = []
    orig_cake = backend.cake_chunk_gated_delta_product

    def spy_cake(*a, **kw):
        called.append("cake")
        return orig_cake(*a, **kw)

    monkeypatch.setattr(backend, "cake_chunk_gated_delta_product", spy_cake)
    monkeypatch.setattr(
        cudnn_mod,
        "cudnn_chunk_gated_delta_product",
        lambda *a, **kw: pytest.fail("qualified auto call must not reach cuDNN"),
    )
    auto_out, auto_state = run("auto")
    assert called == ["cake"]
    assert torch.equal(auto_out, cake_out) and torch.equal(auto_state, cake_state)
    _check_close("auto output vs cudnn", auto_out, ref_out, lengths)
    _check_close("auto state vs cudnn", auto_state, ref_state, lengths)


@needs_cudnn
def test_auto_falls_back_to_cudnn_when_unqualified(monkeypatch):
    """Calls omitting ``cu_seqlens_cpu`` or outside Cake's qualified contract stay on cuDNN, including dense BF16
    ``initial_state`` without ``output_state`` (whose return dtype stays bfloat16)."""
    import flashinfer.cudnn as cudnn_mod

    lengths, H = [128, 64], 4
    inputs = _inputs(lengths, H, [1, 1], seed=401)
    base = {k: v for k, v in inputs.items() if k != "cu_seqlens_cpu"}
    host = inputs["cu_seqlens_cpu"]

    called: list[str] = []
    orig_cudnn = cudnn_mod.cudnn_chunk_gated_delta_product

    def spy_cudnn(*a, **kw):
        called.append("cudnn")
        return orig_cudnn(*a, **kw)

    monkeypatch.setattr(cudnn_mod, "cudnn_chunk_gated_delta_product", spy_cudnn)
    monkeypatch.setattr(
        backend,
        "cake_chunk_gated_delta_product",
        lambda *a, **kw: pytest.fail("unqualified auto call must not reach Cake"),
    )

    # 1. Missing cu_seqlens_cpu
    chunk_gated_delta_product(**base, output_final_state=True, backend="auto")
    # 2. Both g and beta omitted
    chunk_gated_delta_product(
        **{**base, "g": None, "beta": None},
        cu_seqlens_cpu=host,
        output_final_state=True,
        backend="auto",
    )
    # 3. FP16 activations
    half = {k: base[k].to(torch.float16) for k in ("q", "k", "v")}
    chunk_gated_delta_product(
        **{**base, **half},
        cu_seqlens_cpu=host,
        output_final_state=True,
        backend="auto",
    )
    # 4. Dense BF16 initial_state with output_state=None keeps bfloat16 return dtype
    _, bf16_state = chunk_gated_delta_product(
        **{**base, "initial_state": base["initial_state"].to(torch.bfloat16)},
        cu_seqlens_cpu=host,
        output_final_state=True,
        backend="auto",
    )
    assert bf16_state.dtype == torch.bfloat16
    # 5. num_householder != 3
    inputs_n2 = _inputs(lengths, H, [1, 1], seed=402, n=2)
    base_n2 = {k: v for k, v in inputs_n2.items() if k != "cu_seqlens_cpu"}
    chunk_gated_delta_product(
        **base_n2,
        cu_seqlens_cpu=inputs_n2["cu_seqlens_cpu"],
        output_final_state=True,
        backend="auto",
    )
    assert len(called) == 5


@needs_cudnn
@pytest.mark.parametrize("with_cu_cpu", [True, False], ids=["cake_auto", "cudnn_auto"])
def test_auto_cuda_graph_capture_is_consistent(with_cu_cpu):
    """Warm-up and CUDA graph capture under ``backend="auto"`` stay on the same backend: Cake with
    ``cu_seqlens_cpu`` (zero D2H sync) and cuDNN without it."""
    lengths, H = [1, 1, 1024], 8
    inputs = _inputs(lengths, H, [1, 1, 0], seed=501)
    base = {k: v for k, v in inputs.items() if k != "cu_seqlens_cpu"}
    extra = {"cu_seqlens_cpu": inputs["cu_seqlens_cpu"]} if with_cu_cpu else {}
    out = torch.empty(sum(lengths), H, V, dtype=torch.bfloat16, device=_device())
    state = torch.empty(len(lengths), H, V, K, dtype=torch.float32, device=_device())

    def invoke():
        return chunk_gated_delta_product(
            **base,
            output=out,
            output_state=state,
            output_final_state=True,
            backend="auto",
            **extra,
        )

    stream = torch.cuda.Stream(device=_device())
    stream.wait_stream(torch.cuda.current_stream(_device()))
    with torch.cuda.stream(stream):
        invoke()
    stream.synchronize()
    eager_out, eager_state = out.clone(), state.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        invoke()

    out.fill_(float("nan"))
    state.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager_out) and torch.equal(state, eager_state)
    if with_cu_cpu:
        old_sync = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            invoke()
        finally:
            torch.cuda.set_sync_debug_mode(old_sync)
        torch.cuda.synchronize()
    expected_backend = "cake" if with_cu_cpu else "cudnn"
    ref_out, ref_state = _call(inputs, expected_backend)
    assert torch.equal(out, ref_out) and torch.equal(state, ref_state)
