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

from flashinfer import cake_gdp_backend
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
