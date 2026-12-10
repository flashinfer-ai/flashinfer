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

"""``chunk_gated_delta_product(..., backend="cake")`` on SM100 / SM103: the hybrid launch (the registry's HYBRID
ROWS), the one-token sequences of a batch on the prefill-rows program and the others on the prefill body.

* One-token sequences at the start, in the middle, at the end, interleaved, and a batch of one-token sequences only
  (no prefill launch): the output and the final state agree with cuDNN and with the whole-batch launch within
  FlashInfer's tolerance, per sequence.
* State pools of FP32, BF16 and FP16 with read and write slots apart, a read slot and a write slot of -1 and past the
  pool, in place or disjoint: the output and the stored rows agree with the whole-batch launch within the tolerance,
  every pool row no valid write slot names stays bit for bit, and a 16-bit state is its FP32 twin's (the same call on
  the exactly widened pools) rounded to nearest even or by the stochastic model (rounds 5 and 16) with no mismatch.
* CUDA graphs: a captured hybrid call replays the eager call bit for bit; replayed on a batch rewritten in place
  (every sequence's offsets moved) it runs no row, leaves the plan guard's NaN marker in the output and keeps every
  other value.  The prefill launch guards the whole batch; a prefill-rows row guards its own offsets.
* A call whose options have no prefill-rows program (none shipped for its state dtype) runs the whole-batch launch.
"""

from __future__ import annotations

import itertools

import pytest
import torch

import flashinfer.cake_gdp_backend as backend
from flashinfer.cake_gdp_backend import cake_jit as loader
from tests.gdn.test_helpers.cudnn_linear_attention import CUDNN_AVAILABLE, rel_err
from tests.gdp.test_cake_gdp_prefill_state import (
    DTYPES,
    _call,
    _equal_bits,
    _inputs,
    _mismatches,
    _pool,
    _supported,
    _twin,
    _valid,
    _arch,
    _device,
)

K = 128
V = 64
N_HH = 3
TOLERANCE = 1e-2

pytestmark = pytest.mark.skipif(
    not _supported(),
    reason="the Cake GDP Blackwell prefill needs an SM100 / SM103 device with exported routes",
)
needs_cudnn = pytest.mark.skipif(
    not CUDNN_AVAILABLE, reason="the cudnn python frontend is not installed"
)


@pytest.fixture
def mode(monkeypatch):
    """``mode("on")``: every batch with a one-token sequence takes the hybrid; ``mode("off")``: none does; the
    planner caches are emptied around each switch."""

    margin, costs = loader.V6_HYBRID_MARGIN_PERCENT, loader.V6_HYBRID_COSTS

    def switch(which):
        loader.clear_plan_caches()
        loader._v6_launch_builds.cache_clear()
        monkeypatch.setattr(backend, "_PREFILL_ROWS_HYBRID", which != "off")
        # "on": a prefill-rows launch modeled far below any plan, so every robustness scenario holds too
        on = which == "on"
        monkeypatch.setattr(
            loader, "V6_HYBRID_MARGIN_PERCENT", -(10**9) if on else margin
        )
        monkeypatch.setattr(
            loader,
            "V6_HYBRID_COSTS",
            {
                arch: {**c, "fixed": -(10**12), "row_heads": 0, "share": 0}
                for arch, c in costs.items()
            }
            if on
            else costs,
        )

    yield switch
    loader.clear_plan_caches()
    loader._v6_launch_builds.cache_clear()


def _launch(lengths, H, state_dtype="f32", pool=False):
    cu = [0, *itertools.accumulate(lengths)]
    return loader.prefill_v6_launch(
        cu,
        num_heads=H,
        num_householder=N_HH,
        sm_count=loader.sm_count(_device().index or 0),
        arch=_arch(),
        total_tokens=cu[-1],
        state_dtype=state_dtype,
        pool=pool,
        hybrid=True,
    )


def _dense(lengths, H, seed):
    inputs = _inputs(lengths, H, seed=seed)
    g = torch.Generator(device=_device()).manual_seed(seed + 1)
    state = 0.1 * torch.randn(len(lengths), H, V, K, generator=g, device=_device())
    return inputs, state


def _check(name, actual, expected):
    assert torch.isfinite(actual.float()).all(), f"{name}: non-finite values"
    error = rel_err(actual.float(), expected.float())
    assert error < TOLERANCE, f"{name}: relative error {error:.3e}"


# (id, H, lengths): one-token sequences at the start, in the middle, at the end, interleaved; one-token only.
LAYOUTS = {
    "start": (20, [1] * 16 + [1024]),
    "middle": (8, [700, 1, 1, 1, 333]),
    "end": (24, [2048] + [1] * 32),
    "interleaved": (10, [1, 129, 1, 1, 4000, 1, 0, 65, 1]),
    "ones": (40, [1] * 64),
}


@needs_cudnn
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_one_token_rows_anywhere_match_cudnn_and_the_whole_batch(layout, mode):
    H, lengths = LAYOUTS[layout]
    inputs, state = _dense(lengths, H, seed=len(lengths) + H)
    mode("on")
    launch = _launch(lengths, H)
    assert launch.num_rows == lengths.count(1)
    assert (launch.grid == 0) == all(x == 1 for x in lengths)
    out, final = _call(inputs, initial_state=state, output_final_state=True)
    mode("off")
    whole_out, whole_final = _call(inputs, initial_state=state, output_final_state=True)
    ref_out, ref_final = chunk_cudnn(inputs, state)
    start = 0
    for seq, length in enumerate(lengths):
        for label, expected_out, expected_state in (
            ("cuDNN", ref_out, ref_final),
            ("whole batch", whole_out, whole_final),
        ):
            if length:
                _check(
                    f"{label}: output of sequence {seq}",
                    out[start : start + length],
                    expected_out[start : start + length],
                )
            _check(f"{label}: state of sequence {seq}", final[seq], expected_state[seq])
        start += length


def chunk_cudnn(inputs, state):
    from flashinfer.gdp_prefill import chunk_gated_delta_product

    args = {k: v for k, v in inputs.items() if k != "cu_seqlens_cpu"}
    return chunk_gated_delta_product(
        **args, initial_state=state, output_final_state=True, backend="cudnn"
    )


def _pool_problem(lengths, H, dtype, case, seed):
    """A pool call: read slots apart from the write slots, one read and one write slot of -1 and one past the pool,
    in place (``inplace``: the read slots written) or disjoint pools, a padded slot stride."""
    N = len(lengths)
    rows = N + 3
    g = torch.Generator().manual_seed(seed)
    reads = torch.randperm(rows, generator=g)[:N].tolist()
    writes = torch.randperm(rows, generator=g)[:N].tolist()
    reads[1], reads[3] = -1, rows
    writes[0], writes[3] = -1, rows + 2
    initial = _pool(rows, H, DTYPES[dtype], pad=12, seed=seed + 1)
    if case == "inplace":
        writes, output, out_slots = list(reads), initial, None
    else:
        output = _pool(rows, H, DTYPES[dtype], pad=12, seed=seed + 2)
        out_slots = torch.tensor(writes, dtype=torch.int32, device=_device())
    kwargs = {
        "initial_state": initial,
        "output_state": output,
        "output_final_state": True,
        "state_indices": torch.tensor(reads, dtype=torch.int32, device=_device()),
        "output_state_indices": out_slots,
    }
    return _inputs(lengths, H, seed=seed), kwargs, reads, writes


POOL_BATCH = (12, [1, 1, 300, 1, 1, 2000, 1])
SEED = 0x1234_5678_9ABC


@pytest.mark.parametrize("rounds", [0, 5, 16])
@pytest.mark.parametrize("case", ["disjoint", "inplace"])
@pytest.mark.parametrize("dtype", ["f32", "bf16", "f16"])
def test_pools_and_16bit_states_on_the_hybrid(dtype, case, rounds, mode):
    if dtype == "f32" and rounds:
        pytest.skip("an FP32 state has no rounding")
    H, lengths = POOL_BATCH
    seed = 3 + rounds
    mode("on")
    assert _launch(lengths, H, dtype, True).num_rows == lengths.count(1)
    inputs, kwargs, reads, writes = _pool_problem(lengths, H, dtype, case, seed)
    rounding = {}
    if rounds:
        rounding = {
            "rand_seed": torch.tensor(
                [SEED + rounds], dtype=torch.int64, device=_device()
            ),
            "philox_rounds": rounds,
        }
    before = kwargs["output_state"].clone()
    twin = _twin(inputs, kwargs) if dtype != "f32" else None
    out, final = _call(inputs, **kwargs, **rounding)
    torch.cuda.synchronize()
    assert final is kwargs["output_state"]
    pool_rows = int(final.shape[0])
    written = {w for w in writes if _valid(w, pool_rows)}
    for row in range(pool_rows):
        if row not in written:
            assert _equal_bits(final[row], before[row]), f"pool row {row} changed"
    if twin is not None:
        twin_out, twin_final = twin
        assert _equal_bits(out, twin_out), "the output differs from the FP32 twin's"
        if rounds:
            bad = _mismatches(
                final, twin_final, kwargs, reads, writes, SEED + rounds, rounds, dtype
            )
            assert bad == 0, f"{bad} stochastic stores differ from the model"
            assert _mismatches(
                final,
                twin_final,
                kwargs,
                reads,
                writes,
                SEED + rounds,
                rounds - 1,
                dtype,
            )
        else:
            for w in written:
                assert _equal_bits(final[w], twin_final[w].to(DTYPES[dtype])), (
                    f"slot {w}"
                )
    # the whole-batch launch of the same call (fresh pools of the same values)
    mode("off")
    inputs2, kwargs2, _, _ = _pool_problem(lengths, H, dtype, case, seed)
    whole_out, whole_final = _call(inputs2, **kwargs2, **rounding)
    _check("output against the whole batch", out, whole_out)
    for w in written:
        _check(f"slot {w} against the whole batch", final[w], whole_final[w])


def _graph(inputs, state, out, final):
    stream = torch.cuda.Stream(device=_device())
    stream.wait_stream(torch.cuda.current_stream(_device()))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _call(
            inputs,
            initial_state=state,
            output=out,
            output_state=final,
            output_final_state=True,
        )
    torch.cuda.synchronize()
    return graph


@pytest.mark.parametrize(
    "captured,replayed",
    [
        ([1] * 8, [8] + [0] * 7),
        ([1] * 4 + [1020], [1020] + [1] * 4),
        ([300, 1, 1, 200], [300, 2, 0, 200]),
    ],
    ids=["ones", "ones-move", "middle"],
)
def test_a_hybrid_graph_replays_the_eager_call_and_fails_explicitly_on_a_changed_batch(
    captured, replayed, mode
):
    H = 8
    mode("on")
    assert _launch(captured, H).num_rows == captured.count(1)
    inputs, state = _dense(captured, H, seed=61)
    T, N = sum(captured), len(captured)
    out = torch.zeros(T, H, V, dtype=torch.bfloat16, device=_device())
    final = torch.zeros(N, H, V, K, device=_device())
    graph = _graph(inputs, state, out, final)
    graph.replay()
    torch.cuda.synchronize()
    eager_out, eager_final = _call(inputs, initial_state=state, output_final_state=True)
    assert torch.equal(out, eager_out) and torch.equal(final, eager_final)
    # the batch rewritten in place (same N and T): no row runs, one NaN marker, every other value kept
    other = torch.tensor([0, *itertools.accumulate(replayed)], dtype=torch.int32)
    inputs["cu_seqlens"].copy_(other.to(_device()))
    out.fill_(0.5)
    final.fill_(0.5)
    graph.replay()
    torch.cuda.synchronize()
    assert bool(out[0, 0, :2].isnan().all())
    out[0, 0, :2] = 0.5
    if final[0, 0, 0, 0].isnan():
        final[0, 0, 0, 0] = 0.5  # the prefill launch's marker, when the batch has one
    assert bool((out == 0.5).all() and (final == 0.5).all())
    inputs["cu_seqlens"].copy_(
        torch.tensor(
            [0, *itertools.accumulate(captured)], dtype=torch.int32, device=_device()
        )
    )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager_out) and torch.equal(final, eager_final)


def test_a_call_without_a_prefill_rows_program_runs_the_whole_batch(mode, monkeypatch):
    H, lengths = LAYOUTS["start"]
    inputs, state = _dense(lengths, H, seed=5)
    mode("on")
    hybrid_out, hybrid_final = _call(
        inputs, initial_state=state, output_final_state=True
    )
    routes = {arch: dict(table) for arch, table in loader.ROUTES.items()}
    for table in routes.values():
        table.pop(loader.PREFILL_ROWS_ROUTE, None)
    monkeypatch.setattr(loader, "ROUTES", routes)
    loader._v6_launch_builds.cache_clear()
    loader.clear_plan_caches()
    launched = []
    run = loader.run_module
    monkeypatch.setattr(
        loader,
        "run_module",
        lambda name, values, **kw: (launched.append(name), run(name, values, **kw))[1],
    )
    monkeypatch.setattr(
        loader, "run_hybrid", lambda *a, **kw: launched.append("hybrid")
    )
    out, final = _call(inputs, initial_state=state, output_final_state=True)
    assert len(launched) == 1 and loader.MODULES[launched[0]]["role"] == "prefill"
    _check("output", out, hybrid_out)
    _check("state", final, hybrid_final)
