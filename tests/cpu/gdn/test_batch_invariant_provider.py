# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Verify the FlashInfer GDN adapter without allocating device memory."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import flashinfer
from flashinfer.batch_invariant import BatchInvariantUnsupportedError
from flashinfer.batch_invariant.gdn import (
    api,
    training_state_rows,
    training_state_slots,
)

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def forward(monkeypatch):
    monkeypatch.setattr(api, "check_device", lambda *args: None)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    ops = SimpleNamespace(gated_delta_net_forward=Mock())
    monkeypatch.setattr(api, "_cudnn_ops", lambda: ops)
    return ops.gated_delta_net_forward


def _run(**kwargs):
    q = torch.empty(2, 1, 128, dtype=torch.bfloat16)
    g = torch.empty(2, 1)
    return flashinfer.chunk_gated_delta_rule(
        q,
        q,
        q,
        g,
        g,
        batch_invariant=True,
        gate_domain="log",
        use_qk_l2norm_in_kernel=True,
        **kwargs,
    )


def test_state_pool_and_output_identity(forward):
    pool = torch.empty(2, 1, 128, 128)
    out = torch.empty(2, 1, 128, dtype=torch.bfloat16)
    forward.return_value = {"output": out, "final_state": pool}
    indices = torch.tensor([1, 0], dtype=torch.int32)
    offsets = torch.tensor([0, 1, 2], dtype=torch.int32)
    host = [0, 1, 2]
    got, state = _run(
        initial_state=pool,
        state_indices=indices,
        output=out,
        output_state=pool,
        output_final_state=True,
        scale=0.25,
        cu_seqlens=offsets,
        cu_seqlens_cpu=host,
    )
    assert got is out and state is pool
    forward.assert_called_once()
    kw = forward.call_args.kwargs
    assert kw["batch_invariant"] is True
    assert kw["output_final_state"] is True and kw["scale"] == 0.25
    assert kw["use_qk_l2norm_in_kernel"] is True and kw["gate_domain"] == "log"
    assert kw["initial_state"] is kw["output_state"] is pool
    assert kw["output"] is out and kw["state_indices"] is indices
    assert kw["cu_seqlens"] is offsets and kw["cu_seqlens_cpu"] is host


def test_stateless_training(forward):
    states = torch.empty(1, 1, 128, 128)
    out = torch.empty(2, 1, 128, dtype=torch.bfloat16)
    forward.return_value = {"output": out}
    assert _run(train_states=states) is out
    assert forward.call_args.kwargs["train_states"] is states
    assert forward.call_args.kwargs["initial_state"] is None


@pytest.mark.parametrize(
    "options",
    [
        {"backend": "cudnn"},
        {"use_cp": True},
        {"checkpoint_every_n_tokens": 64},
    ],
)
def test_flashinfer_options_are_checked_before_dispatch(forward, options):
    with pytest.raises(BatchInvariantUnsupportedError):
        _run(**options)
    forward.assert_not_called()


@pytest.mark.parametrize("error", [ImportError, NotImplementedError, ValueError])
def test_provider_refusals_are_typed(forward, error):
    forward.side_effect = error("provider limit")
    with pytest.raises(
        BatchInvariantUnsupportedError, match="gdn.bf16.c64.*provider limit"
    ):
        _run()


def test_capture_errors_keep_their_type(forward):
    forward.side_effect = RuntimeError("capture failed")
    with pytest.raises(RuntimeError, match="capture failed"):
        _run()


@pytest.mark.parametrize("lengths", [[1, 63, 64, 65], [128, 129, 320]])
def test_checkpoint_layout_matches_provider(lengths):
    from cudnn.linear_attention.batch_invariant import gdn

    assert training_state_rows(lengths) == gdn.training_state_rows(lengths)
    assert training_state_slots(lengths) == gdn.training_state_slots(lengths)


@pytest.mark.parametrize("name", ["state_indices", "cu_seqlens", "prefix_lens"])
def test_strided_metadata_cannot_alias_writable_buffers(forward, name):
    pool = torch.empty(2, 1, 128, 128)
    metadata = pool.view(torch.int32).flatten()[:4:2]
    with pytest.raises(BatchInvariantUnsupportedError, match="overlaps"):
        _run(initial_state=pool, **{name: metadata})
    forward.assert_not_called()


def test_only_pool_calls_switch_to_inference_mode_for_inference_buffers(forward):
    with torch.inference_mode():
        output = torch.empty(2, 1, 128, dtype=torch.bfloat16)
    pool = torch.zeros(2, 1, 128, 128)
    version = pool._version

    def call(*args, **kwargs):
        if kwargs["initial_state"] is None:
            assert not torch.is_inference_mode_enabled()
            raise ValueError("stateless inference output")
        assert torch.is_inference_mode_enabled()
        torch.autograd.graph.increment_version(kwargs["initial_state"])
        return {"output": kwargs["output"]}

    forward.side_effect = call
    with pytest.raises(
        BatchInvariantUnsupportedError, match="stateless inference output"
    ):
        _run(output=output)
    assert _run(initial_state=pool, output=output) is output
    assert pool._version > version and not torch.is_inference_mode_enabled()
