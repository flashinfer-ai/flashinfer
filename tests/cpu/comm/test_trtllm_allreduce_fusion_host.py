# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

"""Host-side TRT-LLM allreduce fusion tests with a stand-in CUDA launcher."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashinfer.comm import allreduce as ar, trtllm_ar
from flashinfer.comm.trtllm_ar import AllReduceFusionPattern as Pattern


@pytest.fixture
def metadata():
    return {
        "tp_size": 8,
        "max_token_num": 512,
        "hidden_dim": 4096,
        "use_fp32_lamport": False,
    }


@pytest.fixture
def workspace(monkeypatch, metadata):
    monkeypatch.setattr(ar, "is_confidential_compute", lambda: False)
    monkeypatch.setattr(
        ar,
        "trtllm_create_ipc_workspace_for_all_reduce_fusion",
        lambda **kwargs: ([], torch.empty(0, dtype=torch.int64), [], metadata),
    )
    workspace = ar.TRTLLMAllReduceFusionWorkspace(
        metadata["tp_size"], 0, metadata["max_token_num"], metadata["hidden_dim"]
    )
    yield workspace
    workspace.destroy()


@pytest.fixture
def launch(monkeypatch):
    launch = Mock()
    module = SimpleNamespace(trtllm_allreduce_fusion=launch)
    monkeypatch.setattr(trtllm_ar, "get_trtllm_comm_module", lambda: module)
    return launch


@pytest.fixture
def empty_like(monkeypatch):
    empty_like = Mock(wraps=torch.empty_like)
    monkeypatch.setattr(torch, "empty_like", empty_like)
    return empty_like


@pytest.mark.parametrize("preallocated", [False, True])
def test_allreduce_output_allocation(workspace, launch, empty_like, preallocated):
    x = torch.empty((16, 32), dtype=torch.bfloat16)
    output = torch.empty(x.shape, dtype=x.dtype) if preallocated else None

    result = ar.allreduce_fusion(x, workspace, Pattern.kAllReduce, output=output)

    assert empty_like.call_count == int(not preallocated)
    assert result.shape == x.shape and result.dtype == x.dtype
    if preallocated:
        assert result is output
    launch.assert_called_once()
    flat = launch.call_args.kwargs["allreduce_out"]
    assert flat.shape == (x.numel(),)
    assert flat.data_ptr() == result.data_ptr()


@pytest.mark.parametrize("has_residual_out", [False, True])
@pytest.mark.parametrize("has_norm_out", [False, True])
def test_rmsnorm_output_allocation(
    workspace, launch, empty_like, has_residual_out, has_norm_out
):
    x = torch.empty((16, 32), dtype=torch.bfloat16)
    residual_out = torch.empty(x.shape, dtype=x.dtype) if has_residual_out else None
    norm_out = torch.empty(x.shape, dtype=x.dtype) if has_norm_out else None

    result = ar.allreduce_fusion(
        x,
        workspace,
        Pattern.kARResidualRMSNorm,
        residual_in=torch.empty(x.shape, dtype=x.dtype),
        rms_gamma=torch.ones(x.shape[1], dtype=x.dtype),
        residual_out=residual_out,
        norm_out=norm_out,
    )

    assert empty_like.call_count == 2 - has_residual_out - has_norm_out
    assert result.shape == x.shape and result.dtype == x.dtype
    if has_norm_out:
        assert result is norm_out
    launch.assert_called_once()
    args = launch.call_args.kwargs
    assert args["allreduce_out"] is None
    assert args["residual_out"].shape == (x.numel(),)
    assert args["residual_out"].dtype == x.dtype
    if has_residual_out:
        assert args["residual_out"].data_ptr() == residual_out.data_ptr()
    assert args["norm_out"].shape == (x.numel(),)
    assert args["norm_out"].data_ptr() == result.data_ptr()


@pytest.mark.parametrize("missing", ["residual_in", "rms_gamma"])
def test_rmsnorm_requires_inputs(workspace, launch, empty_like, missing):
    x = torch.empty((16, 32), dtype=torch.bfloat16)
    inputs = {"residual_in": torch.empty(x.shape, dtype=x.dtype), "rms_gamma": x[0]}
    del inputs[missing]
    with pytest.raises(ValueError, match=missing):
        ar.allreduce_fusion(x, workspace, Pattern.kARResidualRMSNorm, **inputs)
    launch.assert_not_called()
    empty_like.assert_not_called()


@pytest.mark.parametrize(
    ("pattern", "has_norm_out"),
    [
        (Pattern.kARResidualRMSNormFP8Quant, False),
        (Pattern.kARResidualRMSNormOutFP8Quant, True),
    ],
)
def test_fp8_quant_output_allocation(
    workspace, launch, empty_like, pattern, has_norm_out
):
    x = torch.empty((16, 32), dtype=torch.bfloat16)
    norm_out = torch.empty(x.shape, dtype=x.dtype) if has_norm_out else None
    quant_out = torch.empty(x.shape, dtype=torch.float8_e4m3fn)

    result = ar.allreduce_fusion(
        x,
        workspace,
        pattern,
        residual_in=torch.empty(x.shape, dtype=x.dtype),
        rms_gamma=torch.ones(x.shape[1], dtype=x.dtype),
        residual_out=torch.empty(x.shape, dtype=x.dtype),
        norm_out=norm_out,
        quant_out=quant_out,
        scale_factor=torch.ones(1),
    )

    empty_like.assert_not_called()
    launch.assert_called_once()
    args = launch.call_args.kwargs
    assert args["allreduce_out"] is None
    assert result is quant_out
    assert args["quant_out"].shape == (x.numel(),)
    assert args["quant_out"].data_ptr() == quant_out.data_ptr()
    if has_norm_out:
        assert args["norm_out"].shape == (x.numel(),)
        assert args["norm_out"].data_ptr() == norm_out.data_ptr()
    else:
        assert args["norm_out"] is None


@pytest.mark.parametrize(
    ("world_size", "dtype", "sm90_tp8", "boundary", "inclusive"),
    [
        (8, torch.bfloat16, True, 128, True),
        (8, torch.float16, True, 128, True),
        (8, torch.bfloat16, False, 336, True),
        (4, torch.bfloat16, True, 1024, True),
        (8, torch.float32, True, 168, True),
        (16, torch.bfloat16, True, 168, True),
    ],
)
def test_oneshot_boundary(world_size, dtype, sm90_tp8, boundary, inclusive):
    for tokens, expected in (
        (boundary - 1, True),
        (boundary, inclusive),
        (boundary + 1, False),
    ):
        assert (
            trtllm_ar._should_use_oneshot(
                tokens, 4096, dtype, world_size, sm90_tp8=sm90_tp8
            )
            is expected
        )


def test_narrow_hidden_dim_stays_oneshot_and_rejects_forced_twoshot(
    workspace, launch, monkeypatch
):
    assert trtllm_ar._should_use_oneshot(16384, 32, torch.bfloat16, 8, sm90_tp8=True)
    assert trtllm_ar._should_use_oneshot(16385, 32, torch.bfloat16, 8, sm90_tp8=True)

    x = torch.empty((16, 32), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="hidden_dim"):
        ar.allreduce_fusion(x, workspace, Pattern.kAllReduce, use_oneshot=False)
    launch.assert_not_called()

    monkeypatch.setattr(trtllm_ar, "MAX_COMM_SIZE", 0)
    with pytest.raises(ValueError, match="hidden_dim"):
        ar.allreduce_fusion(x, workspace, Pattern.kAllReduce, use_oneshot=True)
    launch.assert_not_called()


def test_deprecated_api_heuristic_is_independent_of_optional_metadata(launch):
    ws = torch.empty(25, dtype=torch.int64)
    x = torch.empty((128, 7168), dtype=torch.bfloat16)
    out = torch.empty_like(x)
    meta = {
        "tp_size": 8,
        "max_token_num": 512,
        "hidden_dim": 7168,
        "use_fp32_lamport": False,
        "sm90_tp8": True,
    }
    for md, ws_arg in ((meta, ws), (None, ws.clone())):
        trtllm_ar.trtllm_allreduce_fusion(
            allreduce_in=x.reshape(-1),
            world_size=8,
            world_rank=0,
            token_num=128,
            hidden_dim=7168,
            workspace_ptrs=ws_arg,
            launch_with_pdl=False,
            use_oneshot=None,
            trigger_completion_at_end=True,
            fp32_acc=False,
            pattern_code=Pattern.kAllReduce,
            allreduce_out=out.reshape(-1),
            residual_in=None,
            residual_out=None,
            norm_out=None,
            quant_out=None,
            scale_out=None,
            rms_gamma=None,
            rms_eps=None,
            scale_factor=None,
            layout_code=None,
            metadata=md,
        )
    assert [c.kwargs["use_oneshot"] for c in launch.call_args_list] == [True, True]


@pytest.mark.parametrize(
    ("sm90_tp8", "override", "expected"),
    [(None, None, True), (True, None, False), (True, True, True), (None, False, False)],
)
def test_dispatch_uses_workspace_metadata(
    workspace, launch, sm90_tp8, override, expected
):
    if sm90_tp8 is not None:
        workspace.metadata["sm90_tp8"] = sm90_tp8
    x = torch.empty((128, 7168), dtype=torch.bfloat16)

    ar.allreduce_fusion(x, workspace, Pattern.kAllReduce, use_oneshot=override)

    launch.assert_called_once()
    assert launch.call_args.kwargs["use_oneshot"] is expected


def test_lamport_fallback_checks_two_shot_token_minimum(workspace, launch, monkeypatch):
    x = torch.empty((workspace.world_size, 32), dtype=torch.bfloat16)
    monkeypatch.setattr(trtllm_ar, "MAX_COMM_SIZE", 0)

    with pytest.raises(
        ValueError, match="sequence length should be larger than tp_size"
    ):
        ar.allreduce_fusion(x, workspace, Pattern.kAllReduce, use_oneshot=True)
    launch.assert_not_called()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_workspace_metadata_accepts_equal_capacity(metadata, dtype):
    metadata["use_fp32_lamport"] = dtype == torch.float32
    trtllm_ar.check_trtllm_allreduce_fusion_workspace_metadata(
        256, 8192, 8, dtype, metadata
    )


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("tp_size", None, "missing required key: tp_size"),
        ("tp_size", 4, "does not match workspace tp_size"),
        ("max_token_num", 255, "exceeds workspace max_token_num"),
        ("use_fp32_lamport", True, "does not match allreduce_in.dtype"),
    ],
)
def test_workspace_metadata_rejects_invalid_values(metadata, key, value, message):
    if value is None:
        del metadata[key]
    else:
        metadata[key] = value
    with pytest.raises(ValueError, match=message):
        trtllm_ar.check_trtllm_allreduce_fusion_workspace_metadata(
            256, 4096, 8, torch.bfloat16, metadata
        )
