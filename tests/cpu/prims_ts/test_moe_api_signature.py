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

import inspect
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock

import pytest
import torch

from flashinfer.fused_moe.backends.prims_ts.bf16_op import (
    prims_ts_bf16_moe,
    prims_ts_bf16_moe_partitioned,
    prims_ts_bf16_routed_moe,
)
from flashinfer.fused_moe.backends.prims_ts.fp4_op import (
    prims_ts_fp4_block_scale_moe,
    prims_ts_fp4_block_scale_moe_partitioned,
    prims_ts_fp4_block_scale_routed_moe,
)
from flashinfer.fused_moe.backends.prims_ts.fp8_op import (
    _fake_prims_ts_fp8_per_tensor_scale_moe,
    prims_ts_fp8_block_scale_moe,
    prims_ts_fp8_block_scale_moe_partitioned,
    prims_ts_fp8_block_scale_routed_moe,
    prims_ts_fp8_per_tensor_scale_moe,
    prims_ts_fp8_per_tensor_scale_moe_partitioned,
)
from flashinfer.fused_moe.core import trtllm_fp8_per_tensor_scale_moe


@pytest.mark.cpu_only
def test_prims_ts_fp8_positional_contract_matches_trtllm():
    trtllm_params = list(
        inspect.signature(trtllm_fp8_per_tensor_scale_moe).parameters.values()
    )
    prims_ts_params = list(
        inspect.signature(prims_ts_fp8_per_tensor_scale_moe).parameters.values()
    )

    assert [parameter.name for parameter in prims_ts_params[: len(trtllm_params)]] == [
        parameter.name for parameter in trtllm_params
    ]
    assert all(
        parameter.kind == expected.kind
        for parameter, expected in zip(prims_ts_params, trtllm_params, strict=False)
    )

    backend_params = prims_ts_params[len(trtllm_params) :]
    assert [parameter.name for parameter in backend_params] == [
        "weight_layout",
        "fc1_per_channel_weight_scale",
        "fc2_per_channel_weight_scale",
    ]
    assert all(
        parameter.kind == inspect.Parameter.KEYWORD_ONLY for parameter in backend_params
    )
    assert inspect.signature(
        _fake_prims_ts_fp8_per_tensor_scale_moe
    ) == inspect.signature(prims_ts_fp8_per_tensor_scale_moe)


_ORDINARY_OPS = (
    prims_ts_bf16_moe,
    prims_ts_bf16_routed_moe,
    prims_ts_fp4_block_scale_moe,
    prims_ts_fp4_block_scale_routed_moe,
    prims_ts_fp8_per_tensor_scale_moe,
    prims_ts_fp8_block_scale_moe,
    prims_ts_fp8_block_scale_routed_moe,
)
_PARTITIONED_OPS = (
    prims_ts_bf16_moe_partitioned,
    prims_ts_fp4_block_scale_moe_partitioned,
    prims_ts_fp8_per_tensor_scale_moe_partitioned,
    prims_ts_fp8_block_scale_moe_partitioned,
)


@pytest.mark.cpu_only
def test_partition_resources_only_appear_on_partitioned_ops():
    for op in _ORDINARY_OPS:
        assert "partition" not in inspect.signature(op).parameters
        assert "partition_resources" not in inspect.signature(op).parameters

    for op in _PARTITIONED_OPS:
        parameters = inspect.signature(op).parameters
        assert "partition_resources" in parameters
        assert "partition_strategy" in parameters
        assert parameters["enable_pdl"].default is None
        assert (
            not {
                "gemm1_bias",
                "gemm2_bias",
                "gemm1_lora_delta",
                "num_fused_shared_experts",
            }
            & parameters.keys()
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "op", _ORDINARY_OPS + _PARTITIONED_OPS, ids=lambda op: op.__name__
)
def test_moe_exports_default_enable_pdl_to_none(op):
    parameter = inspect.signature(op).parameters["enable_pdl"]
    assert parameter.default is None
    assert parameter.annotation in ("Optional[bool]", Optional[bool])


def _routing_args():
    return dict(
        routing_logits=torch.empty((4, 8)),
        routing_bias=None,
        topk_ids=None,
        expert_weights=None,
    )


def _moe_shape_args():
    return dict(
        num_experts=8,
        top_k=2,
        n_group=None,
        topk_group=None,
        intermediate_size=128,
        local_expert_offset=0,
        local_num_experts=8,
    )


@pytest.mark.cpu_only
def test_partitioned_ops_require_resources_with_strategy():
    bf16_weight = torch.empty((8, 256, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="partition_resources is required"):
        prims_ts_bf16_moe_partitioned(
            **_routing_args(),
            hidden_states=torch.empty((4, 128), dtype=torch.bfloat16),
            gemm1_weights=[bf16_weight, bf16_weight],
            gemm2_weights=[bf16_weight, bf16_weight],
            **_moe_shape_args(),
            partition_resources=None,
            partition_strategy="tp_n_tp_n",
        )

    fp8_weight = torch.empty((8, 256, 128), dtype=torch.float8_e4m3fn)
    scale = torch.ones(8)
    with pytest.raises(ValueError, match="partition_resources is required"):
        prims_ts_fp8_per_tensor_scale_moe_partitioned(
            **_routing_args(),
            hidden_states=torch.empty((4, 128), dtype=torch.float8_e4m3fn),
            gemm1_weights=[fp8_weight, fp8_weight],
            output1_scales_scalar=scale,
            output1_scales_gate_scalar=scale,
            gemm2_weights=[fp8_weight, fp8_weight],
            output2_scales_scalar=scale,
            **_moe_shape_args(),
            partition_resources=None,
            partition_strategy="tp_n_tp_n",
        )


@pytest.mark.cpu_only
def test_partitioned_op_rejects_wrong_shard_count():
    weight = torch.empty((8, 256, 128), dtype=torch.float8_e4m3fn)
    scale = torch.empty(0, dtype=torch.uint8)
    with pytest.raises(ValueError, match="gemm1_weights must contain exactly 2"):
        prims_ts_fp8_block_scale_moe_partitioned(
            **_routing_args(),
            hidden_states=torch.empty((4, 128), dtype=torch.float8_e4m3fn),
            hidden_states_scale=torch.empty(0),
            gemm1_weights=[weight],
            gemm1_weights_scale=[scale, scale],
            gemm2_weights=[weight, weight],
            gemm2_weights_scale=[scale, scale],
            **_moe_shape_args(),
            partition_resources=SimpleNamespace(),
            partition_strategy="tp_n_tp_n",
        )


@pytest.mark.cpu_only
def test_prims_ts_fp4_fake_signature_matches_public_api():
    from flashinfer.fused_moe.backends.prims_ts.fp4_op import (
        _fake_prims_ts_fp4_block_scale_moe,
    )

    assert inspect.signature(_fake_prims_ts_fp4_block_scale_moe) == inspect.signature(
        prims_ts_fp4_block_scale_moe
    )


def _bf16_moe(enable_pdl):
    weight = torch.empty((8, 256, 128), dtype=torch.bfloat16)
    prims_ts_bf16_moe(
        routing_logits=torch.empty((4, 8)),
        routing_bias=None,
        hidden_states=torch.empty((4, 128), dtype=torch.bfloat16),
        gemm1_weights=weight,
        gemm2_weights=weight,
        **_moe_shape_args(),
        enable_pdl=enable_pdl,
    )


def _fp8_per_tensor_scale_moe(enable_pdl):
    weight = torch.empty((8, 256, 128), dtype=torch.float8_e4m3fn)
    scale = torch.ones(8)
    prims_ts_fp8_per_tensor_scale_moe(
        routing_logits=torch.empty((4, 8)),
        routing_bias=None,
        hidden_states=torch.empty((4, 128), dtype=torch.float8_e4m3fn),
        gemm1_weights=weight,
        output1_scales_scalar=scale,
        output1_scales_gate_scalar=scale,
        gemm2_weights=weight,
        output2_scales_scalar=scale,
        **_moe_shape_args(),
        routed_scaling_factor=None,
        use_routing_scales_on_input=False,
        enable_pdl=enable_pdl,
    )


def _fp8_block_scale_moe(enable_pdl):
    weight = torch.empty((8, 256, 128), dtype=torch.float8_e4m3fn)
    scale = torch.empty(0)
    prims_ts_fp8_block_scale_moe(
        routing_logits=torch.empty((4, 8)),
        routing_bias=None,
        hidden_states=torch.empty((4, 128), dtype=torch.float8_e4m3fn),
        hidden_states_scale=torch.empty(0),
        gemm1_weights=weight,
        gemm1_weights_scale=scale,
        gemm2_weights=weight,
        gemm2_weights_scale=scale,
        **_moe_shape_args(),
        routed_scaling_factor=None,
        enable_pdl=enable_pdl,
    )


def _fp4_block_scale_moe(enable_pdl, output=None):
    weight = torch.empty((8, 256, 64), dtype=torch.uint8)
    scale = torch.empty(0, dtype=torch.uint8)
    ones = torch.ones(8)
    prims_ts_fp4_block_scale_moe(
        routing_logits=torch.empty((4, 8)),
        routing_bias=None,
        hidden_states=torch.empty((4, 128), dtype=torch.bfloat16),
        hidden_states_scale=None,
        gemm1_weights=weight,
        gemm1_weights_scale=scale,
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=weight,
        gemm2_weights_scale=scale,
        gemm2_bias=None,
        output1_scale_scalar=ones,
        output1_scale_gate_scalar=ones,
        output2_scale_scalar=ones,
        **_moe_shape_args(),
        routed_scaling_factor=None,
        enable_pdl=enable_pdl,
        output=output,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("padding", [0, 8])
def test_fp4_finalize_layout_before_tuning(monkeypatch, padding):
    from flashinfer.fused_moe.backends.prims_ts import fp4_op

    runner = MagicMock()
    runner.forward.return_value = []
    monkeypatch.setattr(fp4_op, "_get_moe_op", lambda: None)
    monkeypatch.setattr(fp4_op, "PrimsTsMxfp4Bf16MoERunner", lambda *a, **kw: runner)
    monkeypatch.setattr(
        fp4_op, "is_prims_ts_mxfp4_bf16_supported", lambda *a, **kw: (True, "")
    )
    monkeypatch.setattr(
        fp4_op.AutoTuner.get(), "choose_one", lambda *a, **kw: (runner, -1)
    )
    output = torch.empty((4, 128 + padding), dtype=torch.bfloat16)[:, :128]
    _fp4_block_scale_moe(False, output)
    for call in (runner.set_cache_key_static_extras, runner.forward):
        assert call.call_args.kwargs["use_fused_finalize"] is (padding == 0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("stride", [(120, 1), (256, 2)])
def test_fp4_rejects_invalid_output_layout(stride):
    output = torch.empty_strided((4, 128), stride, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="non-overlapping, contiguous rows"):
        _fp4_block_scale_moe(False, output)


def _fp4_block_scale_moe_partitioned(enable_pdl):
    weight = torch.empty((8, 256, 64), dtype=torch.uint8)
    scale = torch.empty(0, dtype=torch.uint8)
    ones = torch.ones(8)
    prims_ts_fp4_block_scale_moe_partitioned(
        routing_logits=torch.empty((4, 8)),
        routing_bias=None,
        topk_ids=None,
        topk_weights=None,
        hidden_states=torch.empty((4, 128), dtype=torch.bfloat16),
        hidden_states_scale=None,
        gemm1_weights=[weight, weight],
        gemm1_weights_scale=[scale, scale],
        gemm2_weights=[weight, weight],
        gemm2_weights_scale=[scale, scale],
        output1_scale_scalar=ones,
        output1_scale_gate_scalar=ones,
        output2_scale_scalar=ones,
        **_moe_shape_args(),
        partition_resources=SimpleNamespace(),
        partition_strategy="tp_n_tp_n",
        enable_pdl=enable_pdl,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("enable_pdl", (1, "true"))
@pytest.mark.parametrize(
    "call",
    (
        _bf16_moe,
        _fp8_per_tensor_scale_moe,
        _fp8_block_scale_moe,
        _fp4_block_scale_moe,
        _fp4_block_scale_moe_partitioned,
    ),
    ids=lambda call: call.__name__.lstrip("_"),
)
def test_moe_ops_reject_non_bool_enable_pdl(call, enable_pdl):
    with pytest.raises(TypeError, match="enable_pdl must be a bool or None"):
        call(enable_pdl)
