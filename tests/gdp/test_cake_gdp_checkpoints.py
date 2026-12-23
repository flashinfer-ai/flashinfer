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

"""Intermediate GDP states at expanded Householder boundaries."""

from __future__ import annotations

import pytest
import torch

from flashinfer import cake_gdp_backend, plan_gdp_prefill
from flashinfer.gdp_prefill import chunk_gated_delta_product
from flashinfer.utils import get_compute_capability
from tests.gdn.test_helpers.cudnn_linear_attention import (
    assert_rel_close,
    requires_cudnn_linear_attention,
    serial_delta_rule,
)
from tests.gdp import test_cake_gdp_prefill_bw as bw

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and get_compute_capability(bw._device()) in ((10, 0), (10, 3), (10, 7))
        and cake_gdp_backend.is_cake_gdp_prefill_supported(bw._device(), 3)
    ),
    reason="requires an SM100 / SM103 / SM107 Cake GDP prefill route",
)


@pytest.fixture(scope="module")
def ragged():
    """Run the FP32 recurrence once, saving each sequence's state every 64 steps."""
    lengths = [1, 21, 0, 22, 64, 65, 128]
    inputs = bw._inputs(lengths, 4, [1, 1, 1, 0, 1, 1, 0], seed=13)
    n = inputs["num_householder"]
    q = inputs["q"]
    expanded_q = q.new_zeros((len(q) * n, *q.shape[1:]))
    expanded_q[n - 1 :: n] = q
    alpha = inputs["g"].new_ones((len(q) * n, q.shape[1]))
    alpha[::n] = inputs["g"]
    rows, outputs, finals = [], [], []
    for i, start in enumerate(inputs["cu_seqlens_cpu"].tolist()[:-1]):
        state = inputs["initial_state"][i : i + 1]
        snapshots = [state[0]]
        end = (start + lengths[i]) * n
        for pos in range(start * n, end, 64):
            count = min(64, end - pos)
            block = slice(pos, pos + count)
            out, state = serial_delta_rule(
                expanded_q[block],
                inputs["k"][block],
                inputs["v"][block],
                torch.tensor([0, count]),
                alpha=alpha[block],
                beta=inputs["beta"][block],
                initial_state=state,
                scale=bw.K**-0.5,
            )
            outputs.append(out)
            if count == 64:
                snapshots.append(state[0])
        rows.append(snapshots)
        finals.append(state[0])
    return inputs, lengths, rows, torch.cat(outputs)[n - 1 :: n], torch.stack(finals)


@pytest.mark.parametrize("interval", [64, 128, 192])
@pytest.mark.parametrize("after", [False, True])
def test_ragged_checkpoints(ragged, interval, after):
    inputs, lengths, rows, output_ref, final_ref = ragged
    # Exercise the default placement and dtype, and request FP32 explicitly.
    options = {}
    if after:
        options = dict(checkpoint_after_block=True, checkpoint_dtype=torch.float32)
    output, final, checkpoints = bw._call(
        inputs, "cake", checkpoint_every_n_tokens=interval, **options
    )
    assert_rel_close("output", output, output_ref, 5e-2)
    assert_rel_close("final", final, final_ref, 5e-2)
    assert checkpoints.dtype == (torch.float32 if after else inputs["q"].dtype)
    capacity = sum(lengths) * 3 // interval + (0 if after else len(lengths))
    assert checkpoints.shape == (capacity, *final.shape[1:])
    row = 0
    for length, snapshots in zip(lengths, rows, strict=True):
        steps = length * 3
        positions = (
            range(interval, steps + 1, interval) if after else range(0, steps, interval)
        )
        for pos in positions:
            expected = snapshots[pos // 64]
            assert_rel_close(f"checkpoint {row}", checkpoints[row], expected, 5e-2)
            row += 1


@pytest.mark.parametrize("lengths", [[0, 0], [21, 0, 22]])
def test_no_complete_interval(lengths):
    inputs = bw._inputs(lengths, 4, [1] * len(lengths))
    final = torch.empty_like(inputs["initial_state"])
    out, state, checkpoints = bw._call(
        inputs,
        "cake",
        checkpoint_every_n_tokens=192,
        checkpoint_after_block=True,
        output_state=final,
    )
    assert checkpoints.shape == (1, 4, bw.V, bw.K)
    assert state.data_ptr() == final.data_ptr()
    assert out.shape == (sum(lengths), 4, bw.V)
    ref_out, ref_final = bw._call(inputs, "cake", checkpoint_every_n_tokens=0)
    assert_rel_close("output", out, ref_out, 1e-2)
    assert_rel_close("final", final, ref_final, 1e-2)


@requires_cudnn_linear_attention
@pytest.mark.parametrize("after", [False, True])
def test_matches_cudnn(after):
    lengths = [63, 65, 128]
    inputs = bw._inputs(lengths, 4, [1, 1, 0], seed=42)
    options = dict(
        checkpoint_every_n_tokens=192,
        checkpoint_after_block=after,
        checkpoint_dtype=torch.float32,
    )
    capacity = sum(lengths) // 64 + (0 if after else len(lengths))
    # A contiguous view one scalar into an allocation is not pair-aligned.
    storage = inputs["initial_state"].new_full(
        (capacity * 4 * bw.V * bw.K + 1,), float("nan")
    )
    buffer = storage[1:].view(capacity, 4, bw.V, bw.K)
    out, final, checkpoints = bw._call(
        inputs, "cake", state_checkpoints=buffer, **options
    )
    ref_out, ref_final, ref_checkpoints = bw._call(inputs, "cudnn", **options)
    assert_rel_close("output", out, ref_out, 1e-2)
    assert_rel_close("final", final, ref_final, 1e-2)
    valid = sum((length + (0 if after else 63)) // 64 for length in lengths)
    assert checkpoints.data_ptr() == buffer.data_ptr()
    assert torch.isnan(storage[0])
    assert torch.isnan(buffer[valid:]).all()
    for i in range(valid):
        assert_rel_close(f"checkpoint {i}", checkpoints[i], ref_checkpoints[i], 1e-2)


@requires_cudnn_linear_attention
def test_checkpoints_at_split_boundaries():
    inputs = bw._inputs([8192], 40, [1], seed=5)
    inputs["g"][:, 17] = 0.9999
    options = dict(
        checkpoint_every_n_tokens=192,
        checkpoint_after_block=True,
        checkpoint_dtype=torch.float32,
        output_final_state=False,
    )
    out, final, states = bw._call(inputs, "cake", **options)
    ref, ref_final, expected = bw._call(inputs, "cudnn", **options)
    assert final is ref_final is None
    assert_rel_close("output", out, ref, 1e-2)
    rel = (states - expected).flatten(1).norm(dim=1) / expected.flatten(1).norm(dim=1)
    assert torch.all(rel < 1e-2)


def test_preallocated_prefix_resume_and_graph_replay():
    """Resume at a cached prefix including after the captured gates change."""
    inputs = bw._inputs([512], 4, [1], seed=47)
    output = torch.empty_like(inputs["v"][::3], memory_format=torch.contiguous_format)
    checkpoints = inputs["initial_state"].new_empty((8, 4, bw.V, bw.K))

    def run():
        return chunk_gated_delta_product(
            **inputs,
            backend="cake",
            output=output,
            output_final_state=False,
            checkpoint_every_n_tokens=192,
            checkpoint_after_block=True,
            state_checkpoints=checkpoints,
        )

    out, final, saved = run()
    assert out.data_ptr() == output.data_ptr()
    assert final is None
    assert saved.data_ptr() == checkpoints.data_ptr()
    previous = saved[3].clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for decay in (0.999, 0.95):
        inputs["g"].fill_(decay)
        checkpoints.fill_(float("nan"))
        graph.replay()
        assert torch.isfinite(checkpoints).all()
        assert not torch.equal(previous, checkpoints[3])
        previous = checkpoints[3].clone()
        full_out, full_final = bw._call(inputs, "cake")
        assert_rel_close("replayed output", output, full_out, 1e-2)
        assert_rel_close("last checkpoint", checkpoints[-1], full_final[0], 1e-2)
        suffix = dict(inputs, initial_state=checkpoints[3:4])
        for key in ("q", "g"):
            suffix[key] = inputs[key][256:]
        for key in ("k", "v", "beta"):
            suffix[key] = inputs[key][3 * 256 :]
        for key in ("cu_seqlens", "cu_seqlens_cpu"):
            suffix[key] = inputs[key] // 2
        resumed, state = bw._call(suffix, "cake")
        assert_rel_close("resumed output", resumed, full_out[256:], 1e-2)
        assert_rel_close("resumed state", state, full_final, 1e-2)


@pytest.mark.parametrize("interval", [-64, 96])
def test_reject_bad_interval(interval):
    inputs = bw._inputs([64], 4, [1])
    with pytest.raises(ValueError, match="checkpoint_every_n_tokens"):
        bw._call(inputs, "cake", checkpoint_every_n_tokens=interval)
    with pytest.raises(ValueError, match="checkpoint_every_n_tokens"):
        plan_gdp_prefill(**inputs, checkpoint_every_n_tokens=interval)


def test_checkpoint_buffer_cannot_overwrite_input():
    inputs = bw._inputs([64], 4, [1])
    with pytest.raises(ValueError, match="checkpoint"):
        bw._call(
            inputs,
            "cake",
            checkpoint_every_n_tokens=192,
            checkpoint_after_block=True,
            state_checkpoints=inputs["initial_state"],
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"checkpoint_after_block": True},
        {"checkpoint_dtype": torch.float32},
        {"checkpoint_every_n_tokens": 64, "checkpoint_dtype": torch.int32},
    ],
)
def test_reject_inconsistent_options(kwargs):
    with pytest.raises(ValueError, match="checkpoint"):
        bw._call(bw._inputs([64], 4, [1]), "cake", **kwargs)


def test_reject_short_checkpoint_buffer():
    inputs = bw._inputs([128], 4, [1])
    with pytest.raises(ValueError, match="state_checkpoints"):
        bw._call(
            inputs,
            "cake",
            checkpoint_every_n_tokens=192,
            checkpoint_after_block=True,
            state_checkpoints=torch.empty_like(inputs["initial_state"]),
        )


@requires_cudnn_linear_attention
@pytest.mark.parametrize("total", [8193, 16385])
def test_checkpoint_prefix_graph_switch_and_stale_offsets(total):
    """An aligned prefix, partial last piece, changing gates and a cached plan."""
    if get_compute_capability(bw._device()) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("parallel checkpoint prefixes target SM100, SM103 and SM107")
    inputs = bw._inputs([total], 40, [1], seed=37)
    states = inputs["initial_state"].new_empty((total // 64, 40, bw.V, bw.K))
    final = torch.empty_like(inputs["initial_state"])
    out = inputs["v"].new_empty((total, 40, bw.V))
    options = dict(
        checkpoint_every_n_tokens=192,
        checkpoint_after_block=True,
        checkpoint_dtype=torch.float32,
    )

    def run():
        bw._call(
            inputs,
            "cake",
            output=out,
            output_state=final,
            state_checkpoints=states,
            **options,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for decay, slow in [
        (0.95, ()),
        (0.95, (39,)),
        (1.0, ()),
        (0.95, (0,)),
        (0.95, (0, 39)),
        (0.95, ()),
    ]:
        inputs["g"].fill_(decay)
        for h in slow:
            inputs["g"][:, h] = 0.9999
        states.fill_(float("nan"))
        final.fill_(float("nan"))
        out.fill_(float("nan"))
        graph.replay()
        o, f, c = bw._call(inputs, "cudnn", **options)
        assert_rel_close("output", out, o, 1e-2)
        assert_rel_close("final", final, f, 1e-2)
        rel = (states - c).flatten(1).norm(dim=1) / c.flatten(1).norm(dim=1)
        assert torch.all(rel < 1e-2)
        for h in slow:
            rel_h = (states[:, h] - c[:, h]).flatten(1).norm(dim=1) / c[:, h].flatten(
                1
            ).norm(dim=1)
            assert torch.all(rel_h < 1e-2)
            assert_rel_close("slow final", final[:, h], f[:, h], 1e-2)
    inputs["g"].fill_(0.95)
    inputs["g"][:, 17] = 1.0
    inputs["cu_seqlens"][1] = total - 1
    states.fill_(0.25)
    graph.replay()
    assert out[0, 0, :2].isnan().all()
    assert final[0, 0, 0, 0].isnan()
    assert (states == 0.25).all()


def test_slow_half_of_long_checkpoint_sequence():
    """Three slow windows on the same head suffice, even past 32K."""
    device = bw._device()
    arch = cake_gdp_backend.arch_for_capability(get_compute_capability(device))
    length = 65536
    gates = torch.full((length, 40), 0.95, device=device)
    table = torch.arange(12, device=device, dtype=torch.int32)
    copy = torch.empty_like(table)
    mode = torch.empty(1, device=device, dtype=torch.int32)
    flags = torch.empty_like(mode)
    for first, last, expected in (
        (0, length // 2, 1),
        (length // 2, length, 1),
        (0, length // 4, 0),
    ):
        gates.fill_(0.95)
        gates[first:last, 17] = 0.9999
        cake_gdp_backend._zx_probe.zx_probe(
            gates.data_ptr(),
            table.data_ptr(),
            table.numel(),
            copy.data_ptr(),
            copy.numel(),
            mode.data_ptr(),
            flags.data_ptr(),
            flags.numel(),
            rs=0,
            re=length,
            heads=40,
            total=length,
            window=64,
            windows=8,
            bound=-945684 * 3 // 256,
            csr_at=4,
            csr_words=4,
            arch=arch,
            device_index=device.index or 0,
            stream=torch.cuda.current_stream().cuda_stream,
        )
        assert mode.item() == expected
        if expected:
            assert (copy[4:8] == 0).all()
        else:
            assert torch.equal(copy, table)


def test_probe_assigns_only_an_isolated_slow_head():
    device = bw._device()
    arch = cake_gdp_backend.arch_for_capability(get_compute_capability(device))
    length = 16384
    gates = torch.full((length, 40), 0.95, device=device)
    # Two rows for the candidate head plus an unrelated head. The header
    # after the regular plan points to two one-row tables with head 0.
    rows = [0, 39, 0, 384, 0, 1, 0, 0, 0, 39, 384, 384]
    csr = [0, 1, 2, 3]
    seed = [0, 1 << 30, 2, 4]
    suffix = [0, 0, 0, 0]
    words = rows + csr + [1, 0, length, 0, 1, len(seed)] + seed + suffix
    table = torch.tensor(words, device=device, dtype=torch.int32)
    copy = torch.empty_like(table)
    mode = torch.empty(1, device=device, dtype=torch.int32)
    flags = torch.empty_like(mode)
    for decay, slow, expected in [
        (0.95, (39,), 2),
        (0.95, (39, 1), 1),
        (0.996, (39,), 1),
        (0.95, (1,), 2),
        (0.95, (), 0),
    ]:
        gates.fill_(decay)
        for h in slow:
            gates[:, h] = 0.9999
        cake_gdp_backend._zx_probe.zx_probe(
            gates.data_ptr(),
            table.data_ptr(),
            table.numel(),
            copy.data_ptr(),
            copy.numel(),
            mode.data_ptr(),
            flags.data_ptr(),
            flags.numel(),
            rs=0,
            re=length,
            heads=40,
            total=length,
            window=64,
            windows=8,
            bound=-945684 * 3 // 153,
            csr_at=len(rows),
            csr_words=len(csr),
            arch=arch,
            device_index=device.index or 0,
            stream=torch.cuda.current_stream().cuda_stream,
            isolate=True,
        )
        assert mode.item() == expected
        want = words.copy()
        if expected == 2:
            for i in range(0, len(rows), 4):
                if rows[i + 1] == slow[0]:
                    want[i + 2 : i + 4] = [768, -6]
            want[-7] |= slow[0]
            want[-3] |= slow[0]
        elif expected == 1:
            want[12:16] = [0] * 4
        assert copy.tolist() == want


@pytest.mark.parametrize("interval", [0, 192])
@pytest.mark.parametrize("backend", ["auto", "cake"])
def test_dense_replay_changes_gates_and_buffers(interval, backend):
    if backend == "auto" and get_compute_capability(bw._device()) == (10, 7):
        pytest.skip("SM107 requires explicit Cake selection")
    plan = None
    for seed in range(2):
        inputs = bw._inputs([16384], 40, [1], seed=seed)
        if seed:
            inputs["g"][:, 0] = 0.9999
        if plan is None:
            plan = plan_gdp_prefill(
                **inputs,
                output=None,
                checkpoint_every_n_tokens=interval,
                backend=backend,
            )
            assert plan is not None
        ref = chunk_gated_delta_product(
            **inputs,
            backend=backend,
            output_final_state=True,
            checkpoint_every_n_tokens=interval,
            checkpoint_after_block=bool(interval),
            checkpoint_dtype=torch.float32 if interval else None,
        )
        buffer = torch.empty_like(ref[2]) if interval else None
        args = (
            inputs["q"],
            inputs["k"],
            inputs["v"],
            inputs["g"],
            inputs["beta"],
            inputs["initial_state"],
            inputs["cu_seqlens"],
            torch.empty_like(ref[0]),
        )
        if interval:
            args += (buffer,)
        out, last = plan(*args)
        actual = (out, last, buffer) if interval else (out, last)
        for result, expected in zip(actual, ref, strict=True):
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
        if seed == 0:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = plan(*args)
            static = args
        for dst, src in zip(static[:7], args[:7], strict=True):
            dst.copy_(src)
        graph.replay()
        actual = (*captured, static[-1]) if interval else captured
        for result, expected in zip(actual, ref, strict=True):
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_dense_replay_packs_strided_inputs():
    """Plan conversion once, then rebind fresh data with the same layout."""
    if get_compute_capability(bw._device()) == (10, 7):
        pytest.skip("SM107 requires explicit Cake selection")
    plan = None
    for seed in (3, 7):
        inputs = bw._inputs([65, 127], 4, [1, 1], seed=seed)
        for name in ("q", "k", "v", "initial_state"):
            x = inputs[name]
            inputs[name] = x.transpose(-1, -2).contiguous().transpose(-1, -2)
        inputs["g"] = inputs["g"].bfloat16()
        inputs["beta"] = inputs["beta"].bfloat16()
        inputs["cu_seqlens"] = inputs["cu_seqlens"].long()
        if plan is None:
            plan = plan_gdp_prefill(**inputs)
            assert plan is not None
        ref = chunk_gated_delta_product(**inputs, output_final_state=True)
        got = plan(
            inputs["q"],
            inputs["k"],
            inputs["v"],
            inputs["g"],
            inputs["beta"],
            inputs["initial_state"],
            inputs["cu_seqlens"],
            None,
        )
        for result, expected in zip(got, ref, strict=True):
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("interval", [0, 192])
@pytest.mark.parametrize("padded", [False, True])
def test_dense_replay_empty_batch(interval, padded):
    if get_compute_capability(bw._device()) == (10, 7):
        pytest.skip("SM107 requires explicit Cake selection")
    if padded:
        inputs = bw._inputs([5], 2, [1])
        for name in ("cu_seqlens", "cu_seqlens_cpu"):
            inputs[name] = inputs[name][:1]
        inputs["initial_state"] = inputs["initial_state"][:0]
    else:
        inputs = bw._inputs([0, 0], 2, [1, 1])
    output = torch.ones_like(inputs["v"][: inputs["q"].shape[0]])
    plan = plan_gdp_prefill(**inputs, output=output, checkpoint_every_n_tokens=interval)
    assert plan is not None
    args = (
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["g"],
        inputs["beta"],
        inputs["initial_state"],
        inputs["cu_seqlens"],
        output,
    )
    buffer = inputs["initial_state"].new_ones((1, 2, bw.V, bw.K))
    with pytest.raises(TypeError):
        plan(*(args if interval else (*args, buffer)))
    if interval:
        args += (buffer,)
    out, final = plan(*args)
    assert out is output
    torch.testing.assert_close(final, inputs["initial_state"], rtol=0, atol=0)
    assert torch.all(output == 1)
    assert torch.all(buffer == 1)
