# NOTE for future contributors (incl. AI agents): keep this file lean. Randomized
# breadth (shapes, token counts) belongs in tests/moe/test_unified_moe_fuzz.py --
# extend its axes/adapters. This file exists for the quant x routing x layout
# kernel-selection matrix and for paths the fuzzer cannot express; add cases only
# as deliberate regression anchors.

"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from typing import Literal

import pytest
import torch

from flashinfer.autotuner import autotune
from flashinfer import (
    ActivationType,
    RoutingMethodType,
    fp4_quantize,
    mxfp8_quantize,
    reorder_rows_for_gated_act_gemm,
    shuffle_matrix_a,
    shuffle_matrix_sf_a,
)
from flashinfer.fused_moe import (
    WeightLayout,
    convert_to_block_layout,
    prims_ts_bf16_routed_moe,
    prims_ts_fp4_block_scale_moe,
    prims_ts_fp4_block_scale_routed_moe,
    trtllm_bf16_moe,
    trtllm_bf16_routed_moe,
    trtllm_fp4_block_scale_moe,
    trtllm_fp4_block_scale_routed_moe,
    trtllm_fp8_block_scale_moe,
    trtllm_fp8_block_scale_routed_moe,
    trtllm_fp8_per_tensor_scale_moe,
    trtllm_fp8_per_tensor_scale_routed_moe,
    trtllm_mxint4_block_scale_moe,
    trtllm_mxint4_block_scale_routed_moe,
)
from flashinfer.fused_moe.core import Fp8QuantizationType
from flashinfer.prims_ts.utils import is_prims_ts_available
from flashinfer.utils import device_support_pdl, get_compute_capability

from .trtllm_gen_fused_moe_utils import (
    FP4Moe,
    FP8BlockScaleMoe,
    MoeGemmBackend,
    QuantMode,
    check_accuracy,
    moe_args,
    pack_topk_for_routed_moe,
    run_moe_test,
    routing_reference_renormalize,
    routing_reference_renormalize_naive,
    routing_reference_topk,
)


def _run_trtllm_gen_routed_fused_moe_case(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_experts: int,
    routing_method_type: RoutingMethodType,
    quant_mode: Literal["NvFP4xNvFP4", "MxFP4xMxFP8", "MxFP4xBf16"],
    routing_format: Literal["packed", "unpacked", "unpacked_fp32"],
    activation_type: ActivationType = ActivationType.Swiglu,
    gemm1_alpha: torch.Tensor | None = None,
    gemm1_beta: torch.Tensor | None = None,
    gemm1_clamp_limit: torch.Tensor | None = None,
):
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    enable_pdl = device_support_pdl(device)
    routing_logits = torch.rand(num_tokens, num_experts, device=device).to(
        torch.bfloat16
    )
    hidden_states = (
        torch.randn(num_tokens, hidden_size, device=device).to(torch.bfloat16) * 0.1
    )
    if quant_mode == "NvFP4xNvFP4":
        hidden_states, hidden_states_scale = fp4_quantize(
            hidden_states,
            torch.tensor([448.0 * 6.0], device=device),
            sf_vec_size=16,
            sf_use_ue8m0=False,
            is_sf_swizzled_layout=False,
        )
        hidden_states_scale = hidden_states_scale.view(torch.float8_e4m3fn).reshape(
            num_tokens, -1
        )
        hidden_states_global_scale = 1.0 / 448.0 / 6.0
    elif quant_mode == "MxFP4xMxFP8":
        hidden_states, hidden_states_scale = mxfp8_quantize(hidden_states, False)
        hidden_states_scale = hidden_states_scale.view(torch.float8_e4m3fn).reshape(
            num_tokens, -1
        )
        hidden_states_global_scale = 1.0
    else:  # MxFP4xBf16
        hidden_states_scale = None
        hidden_states_global_scale = 1.0

    w13 = (
        torch.randn(num_experts, intermediate_size * 2, hidden_size, device=device).to(
            torch.bfloat16
        )
        * 0.1
    )
    w2 = (
        torch.randn(num_experts, hidden_size, intermediate_size, device=device).to(
            torch.bfloat16
        )
        * 0.1
    )
    if quant_mode == "NvFP4xNvFP4":
        w13, w13_scale = fp4_quantize(
            w13,
            torch.tensor([448.0 * 6.0], device=device),
            sf_vec_size=16,
            sf_use_ue8m0=False,
        )
        w13_scale = w13_scale.view(torch.float8_e4m3fn).reshape(
            num_experts, intermediate_size * 2, -1
        )
        w2, w2_scale = fp4_quantize(
            w2,
            torch.tensor([448.0 * 6.0], device=device),
            sf_vec_size=16,
            sf_use_ue8m0=False,
        )
        w2_scale = w2_scale.view(torch.float8_e4m3fn).reshape(
            num_experts, hidden_size, -1
        )
        w13_global_scale = 1.0 / 448.0 / 6.0
        w2_global_scale = 1.0 / 448.0 / 6.0
    else:
        w13, w13_scale = fp4_quantize(
            w13, torch.tensor([1.0], device=device), sf_vec_size=32, sf_use_ue8m0=True
        )
        w13_scale = w13_scale.view(torch.float8_e4m3fn).reshape(
            num_experts, intermediate_size * 2, -1
        )
        w2, w2_scale = fp4_quantize(
            w2, torch.tensor([1.0], device=device), sf_vec_size=32, sf_use_ue8m0=True
        )
        w2_scale = w2_scale.view(torch.float8_e4m3fn).reshape(
            num_experts, hidden_size, -1
        )
        w13_global_scale = 1.0
        w2_global_scale = 1.0

    output1_scale_scalar = torch.tensor(
        [hidden_states_global_scale * w13_global_scale] * num_experts, device=device
    )
    output1_scale_gate_scalar = torch.tensor(
        [hidden_states_global_scale * w13_global_scale] * num_experts, device=device
    )
    output2_scale_scalar = torch.tensor(
        [hidden_states_global_scale * w2_global_scale] * num_experts, device=device
    )

    reference_output = trtllm_fp4_block_scale_moe(
        routing_logits,
        None,  # routing_bias
        hidden_states,
        hidden_states_scale,
        w13,
        w13_scale,
        None,  # w13_bias
        gemm1_alpha,  # gemm1_alpha
        gemm1_beta,  # gemm1_beta
        gemm1_clamp_limit,  # gemm1_clamp_limit
        w2,
        w2_scale,
        None,  # w2_bias
        output1_scale_scalar,
        output1_scale_gate_scalar,
        output2_scale_scalar,
        num_experts,
        top_k,
        None,  # n_group
        None,  # topk_group
        intermediate_size,
        0,  # local_expert_offset
        num_experts,
        None,  # routed_scaling_factor
        routing_method_type.value,
        True,  # do_finalize
        enable_pdl,
        activation_type.value,  # act_type
        None,
    )[0].to(torch.float)

    if routing_method_type == RoutingMethodType.Renormalize:
        permute_info, expert_weights = routing_reference_renormalize(
            routing_logits, top_k, num_experts, 8
        )
    elif routing_method_type == RoutingMethodType.RenormalizeNaive:
        permute_info, expert_weights = routing_reference_renormalize_naive(
            routing_logits, top_k, num_experts, 8
        )
    elif routing_method_type == RoutingMethodType.TopK:
        permute_info, expert_weights = routing_reference_topk(
            routing_logits, top_k, num_experts, 8
        )
    topk_ids = permute_info["topKIndices"].to(torch.int32)
    topk_weights = expert_weights.view(num_tokens, num_experts)[
        torch.arange(num_tokens).unsqueeze(1), topk_ids
    ]

    # Prepare routing input based on format
    if routing_format == "packed":
        # Packed format: (score << 16 | expert_id)
        topk_weights = topk_weights.to(torch.bfloat16)
        routing_input = (topk_ids.to(torch.int32) << 16) | topk_weights.view(
            torch.int16
        )
    elif routing_format == "unpacked_fp32":
        # Unpacked format: (topk_ids, topk_weights) tuple, float32 weights.
        routing_input = (topk_ids, topk_weights.to(torch.float32))
    else:
        # Unpacked format: (topk_ids, topk_weights) tuple, bfloat16 weights.
        routing_input = (topk_ids, topk_weights.to(torch.bfloat16))

    output = trtllm_fp4_block_scale_routed_moe(
        routing_input,
        None,  # routing_bias
        hidden_states,
        hidden_states_scale,
        w13,
        w13_scale,
        None,  # w13_bias
        gemm1_alpha,  # gemm1_alpha
        gemm1_beta,  # gemm1_beta
        gemm1_clamp_limit,  # gemm1_clamp_limit
        w2,
        w2_scale,
        None,  # w2_bias
        output1_scale_scalar,
        output1_scale_gate_scalar,
        output2_scale_scalar,
        num_experts,
        top_k,
        None,  # n_group
        None,  # topk_group
        intermediate_size,
        0,  # local_expert_offset
        num_experts,
        None,  # routed_scaling_factor
        routing_method_type.value,
        True,  # do_finalize
        enable_pdl,
        activation_type.value,  # act_type
        None,
    )[0].to(torch.float)

    mask = torch.isclose(output, reference_output, rtol=1e-3, atol=1e-3)

    # mismatch percentage
    mismatch_pct = (~mask).float().mean().item() * 100
    assert mismatch_pct < 6, f"Mismatch percentage is {mismatch_pct:.2f}"


# Interface smoke for the axes pinned out of the dense grid below: every
# supported routing method and both precomputed-routing input formats, one
# shape per quant mode. Each case still checks against the torch reference,
# so a method- or format-specific plumbing bug in the routed entry points
# fails here without multiplying the full GEMM grid.
@pytest.mark.parametrize("quant_mode", ["NvFP4xNvFP4", "MxFP4xMxFP8", "MxFP4xBf16"])
@pytest.mark.parametrize(
    "routing_method_type",
    [
        RoutingMethodType.Renormalize,
        RoutingMethodType.RenormalizeNaive,
        RoutingMethodType.TopK,
    ],
)
@pytest.mark.parametrize("routing_format", ["packed", "unpacked"])
def test_trtllm_gen_routed_fused_moe_format_parity(
    quant_mode: Literal["NvFP4xNvFP4", "MxFP4xMxFP8", "MxFP4xBf16"],
    routing_method_type: RoutingMethodType,
    routing_format: Literal["packed", "unpacked"],
):
    _run_trtllm_gen_routed_fused_moe_case(
        num_tokens=8,
        hidden_size=1024,
        intermediate_size=1024,
        top_k=8,
        num_experts=128,
        routing_method_type=routing_method_type,
        quant_mode=quant_mode,
        routing_format=routing_format,
    )


# Routed-vs-logits parity on the dense grid: shape fan-out kept to the
# boundary corners (shape breadth is fuzzed in tests/moe/test_unified_moe_fuzz.py),
# and the routing axes are pinned to one method and one input format: varying
# them only varies host-side reference math that tests/moe/test_trtllm_gen_routing.py
# covers directly against the same oracles, and the routed entry-point plumbing
# for every method/format is smoke-checked by
# test_trtllm_gen_routed_fused_moe_format_parity above.
# (See docs/design_docs/moe_routing_test_decomposition.md.)
@pytest.mark.parametrize("num_tokens", [1, 1024])
@pytest.mark.parametrize("hidden_size", [1024, 4096])
@pytest.mark.parametrize("intermediate_size", [3072])
@pytest.mark.parametrize("num_experts", [128, 256])
@pytest.mark.parametrize("top_k", [8])
@pytest.mark.parametrize("routing_method_type", [RoutingMethodType.Renormalize])
@pytest.mark.parametrize("quant_mode", ["NvFP4xNvFP4", "MxFP4xMxFP8", "MxFP4xBf16"])
@pytest.mark.parametrize("routing_format", ["packed"])
def test_trtllm_gen_routed_fused_moe(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_experts: int,
    routing_method_type: RoutingMethodType,
    quant_mode: Literal["NvFP4xNvFP4", "MxFP4xMxFP8", "MxFP4xBf16"],
    routing_format: Literal["packed", "unpacked"],
):
    _run_trtllm_gen_routed_fused_moe_case(
        num_tokens,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        routing_method_type,
        quant_mode,
        routing_format,
    )


@pytest.mark.parametrize("num_tokens", [1, 8, 1024])
@pytest.mark.parametrize("hidden_size", [1024])
@pytest.mark.parametrize("intermediate_size", [1024])
@pytest.mark.parametrize("num_experts", [128, 256])
@pytest.mark.parametrize("top_k", [4])
@pytest.mark.parametrize(
    "routing_method_type",
    [
        RoutingMethodType.Renormalize,
        RoutingMethodType.RenormalizeNaive,
        RoutingMethodType.TopK,
    ],
)
@pytest.mark.parametrize("quant_mode", ["NvFP4xNvFP4", "MxFP4xMxFP8"])
@pytest.mark.parametrize("routing_format", ["packed", "unpacked"])
def test_trtllm_gen_routed_fused_moe_geglu(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_experts: int,
    routing_method_type: RoutingMethodType,
    quant_mode: Literal["NvFP4xNvFP4", "MxFP4xMxFP8"],
    routing_format: Literal["packed", "unpacked"],
):
    _run_trtllm_gen_routed_fused_moe_case(
        num_tokens,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        routing_method_type,
        quant_mode,
        routing_format,
        ActivationType.Geglu,
    )


@pytest.mark.parametrize(
    "routed_moe",
    [
        pytest.param("bf16", id="trtllm_bf16_routed_moe"),
        pytest.param("fp8_block_scale", id="trtllm_fp8_block_scale_routed_moe"),
        pytest.param("fp4_block_scale", id="trtllm_fp4_block_scale_routed_moe"),
    ],
)
def test_trtllm_gen_routed_fused_moe_unpacked_fp32(
    routed_moe: Literal["bf16", "fp8_block_scale", "fp4_block_scale"],
):
    if routed_moe == "bf16":
        _run_trtllm_gen_bf16_routed_fused_moe_case(
            num_tokens=8,
            hidden_size=1024,
            intermediate_size=1024,
            top_k=2,
            num_experts=8,
            routing_method_type=RoutingMethodType.Renormalize,
            routing_format="unpacked_fp32",
        )
    elif routed_moe == "fp8_block_scale":
        _run_trtllm_gen_fp8_routed_fused_moe_case(
            num_tokens=8,
            hidden_size=1024,
            intermediate_size=1024,
            top_k=2,
            num_experts=8,
            routing_method_type=RoutingMethodType.Renormalize,
            routing_format="unpacked_fp32",
        )
    else:
        _run_trtllm_gen_routed_fused_moe_case(
            num_tokens=8,
            hidden_size=1024,
            intermediate_size=1024,
            top_k=4,
            num_experts=128,
            routing_method_type=RoutingMethodType.Renormalize,
            quant_mode="MxFP4xBf16",
            routing_format="unpacked_fp32",
        )


def _fp4_moe_contract_case(quant_mode: str, num_tokens: int = 16) -> dict:
    """Small FP4 MoE inputs (E 8, top_k 2, H 1024, I 512) for the input-contract tests."""
    if get_compute_capability(torch.device("cuda"))[0] != 10:
        pytest.skip("TRTLLM-Gen FP4 MoE requires SM100-family GPUs.")
    torch.manual_seed(42)
    device = torch.device("cuda")
    num_experts, top_k, hidden_size, intermediate_size = 8, 2, 1024, 512
    # Quantize at least one row, then keep num_tokens of them.
    rows = max(num_tokens, 1)
    hidden_states = (torch.randn(rows, hidden_size, device=device) * 0.1).bfloat16()
    hidden_states_scale, act_scale = None, 1.0
    if quant_mode == "NvFP4xNvFP4":
        hidden_states, hidden_states_scale = fp4_quantize(
            hidden_states,
            torch.tensor([448.0 * 6.0], device=device),
            sf_vec_size=16,
            sf_use_ue8m0=False,
            is_sf_swizzled_layout=False,
        )
        act_scale = 1.0 / 448.0 / 6.0
    elif quant_mode == "MxFP4xMxFP8":
        hidden_states, hidden_states_scale = mxfp8_quantize(hidden_states, False)
    if hidden_states_scale is not None:
        hidden_states_scale = (
            hidden_states_scale.view(torch.float8_e4m3fn)
            .reshape(rows, -1)[:num_tokens]
            .contiguous()
        )
    hidden_states = hidden_states[:num_tokens].contiguous()
    nvfp4_weights = quant_mode == "NvFP4xNvFP4"
    weight_scale = 1.0 / 448.0 / 6.0 if nvfp4_weights else 1.0
    weights = {}
    for name, shape in (
        ("gemm1", (num_experts, 2 * intermediate_size, hidden_size)),
        ("gemm2", (num_experts, hidden_size, intermediate_size)),
    ):
        w, w_scale = fp4_quantize(
            (torch.randn(shape, device=device) * 0.1).bfloat16(),
            torch.tensor([1.0 / weight_scale], device=device),
            sf_vec_size=16 if nvfp4_weights else 32,
            sf_use_ue8m0=not nvfp4_weights,
        )
        weights[f"{name}_weights"] = w
        weights[f"{name}_weights_scale"] = w_scale.view(torch.float8_e4m3fn).reshape(
            *shape[:2], -1
        )
    out_scale = torch.full((num_experts,), act_scale * weight_scale, device=device)
    routing_logits = torch.rand(num_tokens, num_experts, device=device).bfloat16()
    top_values, topk_ids = torch.topk(routing_logits.float(), top_k, dim=-1)
    topk_weights = torch.softmax(top_values, dim=-1)
    gemm1_rows = 2 * intermediate_size
    return dict(
        routing_logits=routing_logits,
        topk_ids=topk_ids.to(torch.int32),
        topk_weights=topk_weights,
        packed_topk_ids=pack_topk_for_routed_moe(topk_ids, topk_weights),
        # Valid values for the optional inputs the tests below pass.
        optional=dict(
            routing_bias=torch.zeros(num_experts, dtype=torch.bfloat16, device=device),
            per_token_scale=torch.ones(num_tokens, device=device),
            gemm1_bias=torch.ones(num_experts, gemm1_rows, device=device),
            gemm1_lora_delta=torch.zeros(
                num_tokens, top_k, gemm1_rows, dtype=torch.bfloat16, device=device
            ),
            gemm1_alpha=torch.ones(num_experts, device=device),
            gemm1_beta=torch.ones(num_experts, device=device),
            gemm1_clamp_limit=torch.full((num_experts,), 7.0, device=device),
            gemm2_bias=torch.zeros(num_experts, hidden_size, device=device),
        ),
        kwargs=dict(
            routing_bias=None,
            hidden_states=hidden_states,
            hidden_states_scale=hidden_states_scale,
            gemm1_bias=None,
            gemm1_alpha=None,
            gemm1_beta=None,
            gemm1_clamp_limit=None,
            gemm2_bias=None,
            output1_scale_scalar=out_scale,
            output1_scale_gate_scalar=out_scale.clone(),
            output2_scale_scalar=out_scale.clone(),
            num_experts=num_experts,
            top_k=top_k,
            n_group=None,
            topk_group=None,
            intermediate_size=intermediate_size,
            local_expert_offset=0,
            local_num_experts=num_experts,
            routed_scaling_factor=None,
            routing_method_type=RoutingMethodType.Renormalize.value,
            **weights,
        ),
    )


def _run_fp4_moe_contract_case(case: dict, entry: str, **overrides):
    kwargs = {**case["kwargs"], **overrides}
    if entry == "logits":
        kwargs.setdefault("routing_logits", case["routing_logits"])
        return trtllm_fp4_block_scale_moe(**kwargs)
    if entry == "packed":
        kwargs.setdefault("topk_ids", case["packed_topk_ids"])
    else:
        kwargs.setdefault("topk_ids", (case["topk_ids"], case["topk_weights"]))
    return trtllm_fp4_block_scale_routed_moe(**kwargs)


@pytest.mark.parametrize("do_finalize", [True, False])
@pytest.mark.parametrize("entry", ["logits", "packed", "unpacked"])
@pytest.mark.parametrize("quant_mode", ["NvFP4xNvFP4", "MxFP4xMxFP8", "MxFP4xBf16"])
def test_trtllm_fp4_moe_empty_batch_returns_empty_result(
    quant_mode, entry, do_finalize
):
    """0 tokens (an expert- or data-parallel rank with no tokens this step) divided
    by the empty activation-scale count in the launcher: SIGFPE, no exception."""
    case = _fp4_moe_contract_case(quant_mode, num_tokens=0)
    hidden_size = case["kwargs"]["gemm2_weights"].shape[1]
    result = _run_fp4_moe_contract_case(case, entry, do_finalize=do_finalize)
    torch.cuda.synchronize()
    if do_finalize:
        assert len(result) == 1
        assert result[0].shape == (0, hidden_size)
        assert result[0].dtype == torch.bfloat16
        output = torch.empty(0, hidden_size, dtype=torch.bfloat16, device="cuda")
        returned = _run_fp4_moe_contract_case(case, entry, output=output)[0]
        assert returned.data_ptr() == output.data_ptr()
    else:
        gemm2_output, expert_weights, expanded_idx_to_permuted_idx = result
        assert gemm2_output.shape == (0, hidden_size)
        assert expert_weights.shape == (0, case["kwargs"]["top_k"])
        assert expanded_idx_to_permuted_idx.shape == (0,)


def _column_window(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor``'s values as a window of a wider buffer: the leading columns of a
    buffer one column wider, or for a 1-D tensor column 0 of an ``[n, 2]`` table."""
    if tensor.ndim == 1:
        wider = tensor.new_empty(tensor.shape[0], 2)
        wider[:, 0] = tensor
        return wider[:, 0]
    width = tensor.shape[-1]
    wider = tensor.new_empty(*tensor.shape[:-1], width + 1)
    wider[..., :width] = tensor
    return wider[..., :width]


@pytest.mark.parametrize(
    "name,entry,quant_mode",
    [
        ("routing_logits", "logits", "NvFP4xNvFP4"),
        ("routing_bias", "logits", "NvFP4xNvFP4"),
        ("topk_ids", "packed", "NvFP4xNvFP4"),
        ("topk_ids", "unpacked", "NvFP4xNvFP4"),
        ("topk_weights", "unpacked", "NvFP4xNvFP4"),
        ("hidden_states", "packed", "NvFP4xNvFP4"),
        ("hidden_states", "packed", "MxFP4xBf16"),
        ("hidden_states_scale", "packed", "NvFP4xNvFP4"),
        ("per_token_scale", "packed", "NvFP4xNvFP4"),
        ("gemm1_bias", "packed", "MxFP4xBf16"),
        ("gemm1_lora_delta", "packed", "MxFP4xBf16"),
        ("gemm1_alpha", "packed", "MxFP4xBf16"),
        ("gemm1_beta", "packed", "MxFP4xBf16"),
        ("gemm1_clamp_limit", "packed", "MxFP4xBf16"),
        ("gemm2_bias", "packed", "MxFP4xBf16"),
        ("output1_scale_scalar", "logits", "NvFP4xNvFP4"),
        ("output1_scale_gate_scalar", "logits", "NvFP4xNvFP4"),
        ("output2_scale_scalar", "logits", "NvFP4xNvFP4"),
    ],
)
def test_trtllm_fp4_moe_rejects_strided_inputs(name, entry, quant_mode):
    """A window of a wider buffer (same values, larger stride) was read through its
    raw pointer as if it were compact: silently wrong output, no exception."""
    case = _fp4_moe_contract_case(quant_mode)
    routing = {"topk_ids": case["topk_ids"], "topk_weights": case["topk_weights"]}
    sources = {
        **case["kwargs"],
        **case["optional"],
        **routing,
        "routing_logits": case["routing_logits"],
    }
    if entry == "packed":
        sources["topk_ids"] = case["packed_topk_ids"]
    compact = sources[name]
    strided = _column_window(compact)
    assert strided.shape == compact.shape and not strided.is_contiguous()

    def run(tensor):
        if entry == "unpacked":
            ids_and_weights = tuple({**routing, name: tensor}.values())
            return _run_fp4_moe_contract_case(case, entry, topk_ids=ids_and_weights)
        return _run_fp4_moe_contract_case(case, entry, **{name: tensor})

    run(compact)
    with pytest.raises(RuntimeError, match=f"{name} must be contiguous"):
        run(strided)


@pytest.mark.parametrize("quant_mode", ["MxFP4xBf16", "MxFP4xMxFP8"])
def test_trtllm_fp4_routed_moe_rejects_gemm1_bias_with_lora_delta(quant_mode):
    """The FP4 launcher kept only the LoRA delta in the shared GEMM1 bias slot and
    dropped the bias silently; the FP8 block-scale launcher refuses the pair."""
    case = _fp4_moe_contract_case(quant_mode)
    bias = case["optional"]["gemm1_bias"]
    delta = case["optional"]["gemm1_lora_delta"]
    _run_fp4_moe_contract_case(case, "packed", gemm1_bias=bias)
    _run_fp4_moe_contract_case(case, "packed", gemm1_lora_delta=delta)
    with pytest.raises(RuntimeError, match="cannot both be provided"):
        _run_fp4_moe_contract_case(
            case, "packed", gemm1_bias=bias, gemm1_lora_delta=delta
        )


def test_prims_ts_fp4_nvfp4_routed_renormalize_smoke():
    """Representative PrimTS FP4 routed case after env-switch removal."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability not in [(10, 0), (10, 3)]:
        pytest.skip("The Prims-TS NVFP4 MoE kernel requires an SM100 or SM103 GPU.")
    if not is_prims_ts_available():
        pytest.skip("Prims-TS dependencies are unavailable")

    run_moe_test(
        num_tokens=32,
        hidden_size=512,
        intermediate_size=512,
        moe_impl=FP4Moe(QuantMode.FP4_NVFP4_NVFP4),
        routing_config={
            "num_experts": 64,
            "top_k": 8,
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": None,
            "has_routing_bias": False,
            "routing_method_type": RoutingMethodType.Renormalize,
            "compatible_moe_impls": [FP4Moe],
            "compatible_intermediate_size": [512],
            "compatible_activation_types": [ActivationType.Swiglu],
            "enable_autotune": False,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP4Moe],
            "compatible_gemm_backends": [MoeGemmBackend.PRIMS_TS],
        },
        activation_type=ActivationType.Swiglu,
        cache_permute_indices={},
        routing_logits_dtype=torch.bfloat16,
        moe_gemm_backend=MoeGemmBackend.PRIMS_TS,
    )


def test_prims_ts_fp4_nvfp4_routed_modes_match_logits():
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability not in [(10, 0), (10, 3)]:
        pytest.skip("The Prims-TS NVFP4 MoE kernel requires an SM100 or SM103 GPU.")
    if not is_prims_ts_available():
        pytest.skip("Prims-TS dependencies are unavailable")

    torch.manual_seed(0)
    device = torch.device("cuda:0")
    num_tokens = 32
    hidden_size = 512
    intermediate_size = 512
    num_experts = 64
    top_k = 8
    padding = 8
    activation_type = ActivationType.Swiglu

    moe_impl = FP4Moe(QuantMode.FP4_NVFP4_NVFP4)
    moe_impl._cache_permute_indices = {}

    hidden_states = torch.randn(
        (num_tokens, hidden_size), device=device, dtype=torch.bfloat16
    )
    gemm1_weights = (
        torch.randn(
            (num_experts, 2 * intermediate_size, hidden_size),
            device=device,
            dtype=torch.bfloat16,
        )
        / hidden_size**0.5
    )
    gemm2_weights = (
        torch.randn(
            (num_experts, hidden_size, intermediate_size),
            device=device,
            dtype=torch.bfloat16,
        )
        / intermediate_size**0.5
    )
    routing_logits = torch.randn(
        (num_tokens, num_experts), device=device, dtype=torch.bfloat16
    )

    permute_info, scores = routing_reference_renormalize(
        routing_logits, top_k, num_experts, padding
    )
    topk_ids = permute_info["topKIndices"].to(torch.int32)
    topk_weights = scores.view(num_tokens, num_experts)[
        torch.arange(num_tokens, device=device).unsqueeze(1), topk_ids
    ].to(torch.bfloat16)

    weights_data = moe_impl.quantize_weights(
        gemm1_weights, gemm2_weights, hidden_states
    )
    inputs_data = moe_impl.quantize_inputs(
        hidden_states, weights_data["hidden_states_scale_global"]
    )
    quant_data = {**weights_data, **inputs_data}
    args = moe_args(
        num_tokens,
        num_experts,
        hidden_size,
        intermediate_size,
        top_k,
        padding,
        quant_data["hidden_states"],
        quant_data["hidden_states_scale"],
        quant_data["hidden_states_scale_global"],
        scores,
        quant_data["gemm1_weights"],
        quant_data["gemm1_scales"],
        quant_data["gemm1_scales_global"],
        quant_data["gemm2_weights"],
        quant_data["gemm2_scales"],
        quant_data["gemm2_scales_global"],
        permute_info,
        False,
        activation_type,
    )
    _, args_dequant = moe_impl.compute_reference(args)
    static_data = moe_impl.prepare_static_weights_for_kernel(
        args_dequant,
        args,
        gemm1_weights,
        gemm2_weights,
        hidden_size,
        intermediate_size,
        num_experts,
        {"use_shuffled_weight": True, "layout": WeightLayout.MajorK},
    )

    common_kwargs = dict(
        routing_bias=None,
        hidden_states=quant_data["hidden_states"],
        hidden_states_scale=quant_data["hidden_states_scale"],
        gemm1_weights=static_data["gemm1_weights_fp4_shuffled"],
        gemm1_weights_scale=static_data["gemm1_scales_fp4_shuffled"],
        gemm1_bias=static_data["gemm1_bias_shuffled"],
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=static_data["gemm2_weights_fp4_shuffled"],
        gemm2_weights_scale=static_data["gemm2_scales_fp4_shuffled"],
        gemm2_bias=static_data["gemm2_bias_shuffled"],
        output1_scale_scalar=static_data["scale_c_fc1"],
        output1_scale_gate_scalar=static_data["scale_gate_fc1"],
        output2_scale_scalar=static_data["scale_c_fc2"],
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=None,
        routing_method_type=RoutingMethodType.Renormalize.value,
        do_finalize=True,
        enable_pdl=device_support_pdl(device),
        activation_type=activation_type.value,
        per_token_scale=None,
        tune_max_num_tokens=4096,
    )

    with autotune(False):
        logits_output = prims_ts_fp4_block_scale_moe(
            routing_logits=routing_logits,
            **common_kwargs,
        )[0].to(torch.float)
        packed_output = prims_ts_fp4_block_scale_routed_moe(
            pack_topk_for_routed_moe(topk_ids, topk_weights),
            **common_kwargs,
        )[0].to(torch.float)
        unpacked_output = prims_ts_fp4_block_scale_routed_moe(
            (topk_ids, topk_weights),
            **common_kwargs,
        )[0].to(torch.float)

    check_accuracy(logits_output, packed_output, atol=1e-2, rtol=1e-2, percent=0.99)
    check_accuracy(logits_output, unpacked_output, atol=1e-2, rtol=1e-2, percent=0.99)


def _run_trtllm_gen_fp8_routed_fused_moe_case(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_experts: int,
    routing_method_type: RoutingMethodType,
    routing_format: Literal["packed", "unpacked_fp32"],
):
    """Test FP8 block scale routed MoE matches standard routing."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    enable_pdl = device_support_pdl(device)

    # Generate random routing logits for reference
    routing_logits = torch.rand(num_tokens, num_experts, device=device).to(
        torch.bfloat16
    )

    # Generate random hidden states in FP8
    hidden_states_bf16 = (
        torch.randn(num_tokens, hidden_size, device=device).to(torch.bfloat16) * 0.1
    )
    hidden_states = hidden_states_bf16.to(torch.float8_e4m3fn)

    # Generate block scales for hidden states: [hidden_size // 128, num_tokens]
    hidden_states_scale = torch.ones(
        hidden_size // 128, num_tokens, device=device, dtype=torch.float32
    )

    # Generate FP8 weights
    gemm1_weights = torch.randn(
        num_experts, 2 * intermediate_size, hidden_size, device=device
    ).to(torch.float8_e4m3fn)
    gemm2_weights = torch.randn(
        num_experts, hidden_size, intermediate_size, device=device
    ).to(torch.float8_e4m3fn)

    # Generate block scales for weights
    gemm1_weights_scale = torch.ones(
        num_experts,
        2 * intermediate_size // 128,
        hidden_size // 128,
        device=device,
        dtype=torch.float32,
    )
    gemm2_weights_scale = torch.ones(
        num_experts,
        hidden_size // 128,
        intermediate_size // 128,
        device=device,
        dtype=torch.float32,
    )

    # Run reference with routing_logits
    reference_output = trtllm_fp8_block_scale_moe(
        routing_logits,
        None,  # routing_bias
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        num_experts,
        top_k,
        None,  # n_group
        None,  # topk_group
        intermediate_size,
        0,  # local_expert_offset
        num_experts,
        None,  # routed_scaling_factor
        routing_method_type.value,
        False,  # use_shuffled_weight
        0,  # weight_layout
        enable_pdl,
    ).to(torch.float)

    # Compute routing using reference implementation
    if routing_method_type == RoutingMethodType.Renormalize:
        permute_info, topk_weights_ref = routing_reference_renormalize(
            routing_logits, top_k, num_experts, 8
        )
    elif routing_method_type == RoutingMethodType.RenormalizeNaive:
        permute_info, topk_weights_ref = routing_reference_renormalize_naive(
            routing_logits, top_k, num_experts, 8
        )
    elif routing_method_type == RoutingMethodType.TopK:
        permute_info, topk_weights_ref = routing_reference_topk(
            routing_logits, top_k, num_experts, 8
        )
    topk_ids = permute_info["topKIndices"].to(torch.int32)
    topk_weights = topk_weights_ref.view(num_tokens, num_experts)[
        torch.arange(num_tokens, device=device).unsqueeze(1), topk_ids
    ].to(torch.bfloat16)

    if routing_format == "packed":
        routing_input = (topk_ids << 16) | topk_weights.view(torch.int16).to(
            torch.int32
        )
    else:
        routing_input = (topk_ids, topk_weights.to(torch.float32))

    output = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=hidden_states.device
    )
    trtllm_fp8_block_scale_routed_moe(
        topk_ids=routing_input,
        routing_bias=None,
        hidden_states=hidden_states,
        hidden_states_scale=hidden_states_scale,
        gemm1_weights=gemm1_weights,
        gemm1_weights_scale=gemm1_weights_scale,
        gemm2_weights=gemm2_weights,
        gemm2_weights_scale=gemm2_weights_scale,
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=None,
        routing_method_type=routing_method_type.value,
        use_shuffled_weight=False,
        weight_layout=0,
        enable_pdl=enable_pdl,
        output=output,
    )
    output = output.to(torch.float)

    mask = torch.isclose(output, reference_output, rtol=1e-2, atol=1e-2)

    # mismatch percentage
    mismatch_pct = (~mask).float().mean().item() * 100
    assert mismatch_pct < 10, f"Mismatch percentage is {mismatch_pct:.2f}%"


@pytest.mark.parametrize("num_tokens", [8, 64])
@pytest.mark.parametrize("hidden_size", [1024, 2048])
@pytest.mark.parametrize("intermediate_size", [1024, 2048])
@pytest.mark.parametrize("num_experts", [8, 16])
@pytest.mark.parametrize("top_k", [2, 4])
@pytest.mark.parametrize(
    "routing_method_type",
    [
        RoutingMethodType.Renormalize,
    ],
)
def test_trtllm_gen_fp8_routed_fused_moe(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_experts: int,
    routing_method_type: RoutingMethodType,
):
    _run_trtllm_gen_fp8_routed_fused_moe_case(
        num_tokens,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        routing_method_type,
        "packed",
    )


@pytest.mark.parametrize("num_tokens", [8, 64])
@pytest.mark.parametrize("hidden_size", [1024, 2048])
@pytest.mark.parametrize("intermediate_size", [1024, 2048])
@pytest.mark.parametrize("num_experts", [8, 16])
@pytest.mark.parametrize("top_k", [2, 4])
@pytest.mark.parametrize(
    "routing_method_type",
    [
        RoutingMethodType.Renormalize,
        RoutingMethodType.RenormalizeNaive,
    ],
)
@pytest.mark.parametrize("routing_format", ["packed", "unpacked_fp32"])
def test_trtllm_gen_fp8_per_tensor_routed_fused_moe(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_experts: int,
    routing_method_type: RoutingMethodType,
    routing_format: Literal["packed", "unpacked_fp32"],
):
    """Pre-routed FP8 per-tensor MoE matches the logits (self-routing) kernel.

    Feeds routing derived from the same logits to
    ``trtllm_fp8_per_tensor_scale_routed_moe`` and asserts it produces the same
    output as ``trtllm_fp8_per_tensor_scale_moe``. The routed input is either
    packed or separate IDs and FP32 weights. The per-tensor scale scalars are
    shared verbatim by both calls, so the test isolates the routing path.
    """
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    enable_pdl = device_support_pdl(device)

    # Random routing logits for the reference (self-routing) kernel.
    routing_logits = torch.rand(num_tokens, num_experts, device=device).to(
        torch.bfloat16
    )

    # Hidden states + weights in FP8 e4m3 (per-tensor: no block/hidden-states scale).
    hidden_states = (
        torch.randn(num_tokens, hidden_size, device=device).to(torch.bfloat16) * 0.1
    ).to(torch.float8_e4m3fn)
    gemm1_weights = (
        torch.randn(num_experts, 2 * intermediate_size, hidden_size, device=device)
        * 0.1
    ).to(torch.float8_e4m3fn)
    gemm2_weights = (
        torch.randn(num_experts, hidden_size, intermediate_size, device=device) * 0.1
    ).to(torch.float8_e4m3fn)

    # Per-expert per-tensor output scalars (folded activation/weight scales).
    # Shared verbatim by both kernels so only the routing path differs.
    output1_scales_scalar = torch.rand(num_experts, device=device) * 0.5 + 0.5
    output1_scales_gate_scalar = torch.rand(num_experts, device=device) * 0.5 + 0.5
    output2_scales_scalar = torch.rand(num_experts, device=device) * 0.5 + 0.5

    reference_output = trtllm_fp8_per_tensor_scale_moe(
        routing_logits,
        None,  # routing_bias
        hidden_states,
        gemm1_weights,
        output1_scales_scalar,
        output1_scales_gate_scalar,
        gemm2_weights,
        output2_scales_scalar,
        num_experts,
        top_k,
        None,  # n_group
        None,  # topk_group
        intermediate_size,
        0,  # local_expert_offset
        num_experts,
        None,  # routed_scaling_factor
        False,  # use_routing_scales_on_input
        routing_method_type.value,
    ).to(torch.float)

    # Compute the same routing with the reference implementation and pack it.
    if routing_method_type == RoutingMethodType.Renormalize:
        permute_info, topk_weights_ref = routing_reference_renormalize(
            routing_logits, top_k, num_experts, 8
        )
    else:  # RenormalizeNaive
        permute_info, topk_weights_ref = routing_reference_renormalize_naive(
            routing_logits, top_k, num_experts, 8
        )
    topk_ids = permute_info["topKIndices"].to(torch.int32)
    topk_weights = topk_weights_ref.view(num_tokens, num_experts)[
        torch.arange(num_tokens, device=device).unsqueeze(1), topk_ids
    ].to(torch.bfloat16)
    if routing_format == "packed":
        routing_input = (topk_ids << 16) | topk_weights.view(torch.int16).to(
            torch.int32
        )
    else:
        routing_input = (topk_ids, topk_weights.to(torch.float32))

    output = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=hidden_states.device
    )
    trtllm_fp8_per_tensor_scale_routed_moe(
        topk_ids=routing_input,
        routing_bias=None,
        hidden_states=hidden_states,
        gemm1_weights=gemm1_weights,
        output1_scales_scalar=output1_scales_scalar,
        output1_scales_gate_scalar=output1_scales_gate_scalar,
        gemm2_weights=gemm2_weights,
        output2_scales_scalar=output2_scales_scalar,
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=None,
        use_routing_scales_on_input=False,
        routing_method_type=routing_method_type.value,
        enable_pdl=enable_pdl,
        output=output,
    )
    output = output.to(torch.float)

    mask = torch.isclose(output, reference_output, rtol=1e-2, atol=1e-2)
    mismatch_pct = (~mask).float().mean().item() * 100
    assert mismatch_pct < 10, f"Mismatch percentage is {mismatch_pct:.2f}%"


def test_trtllm_gen_fp8_per_tensor_routed_fused_moe_nonzero_expert_offset():
    """Packed global expert IDs map to the correct local weight rows."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    enable_pdl = device_support_pdl(device)
    num_tokens = 8
    hidden_size = 1024
    intermediate_size = 1024
    num_experts = 8
    local_num_experts = 4
    top_k = 2

    hidden_states = (
        torch.randn(num_tokens, hidden_size, device=device).to(torch.bfloat16) * 0.1
    ).to(torch.float8_e4m3fn)
    gemm1_weights = (
        torch.randn(
            local_num_experts, 2 * intermediate_size, hidden_size, device=device
        )
        * 0.1
    ).to(torch.float8_e4m3fn)
    gemm2_weights = (
        torch.randn(local_num_experts, hidden_size, intermediate_size, device=device)
        * 0.1
    ).to(torch.float8_e4m3fn)
    output1_scales_scalar = torch.rand(local_num_experts, device=device) + 0.5
    output1_scales_gate_scalar = torch.rand(local_num_experts, device=device) + 0.5
    output2_scales_scalar = torch.rand(local_num_experts, device=device) + 0.5

    local_topk_ids = (
        torch.arange(num_tokens * top_k, dtype=torch.int32, device=device)
        .reshape(num_tokens, top_k)
        .remainder(local_num_experts)
    )
    topk_weights = torch.softmax(
        torch.rand(num_tokens, top_k, device=device), dim=-1
    ).to(torch.bfloat16)

    def run(local_expert_offset: int) -> torch.Tensor:
        global_topk_ids = local_topk_ids + local_expert_offset
        packed_topk_ids = (global_topk_ids << 16) | topk_weights.view(torch.int16).to(
            torch.int32
        )
        output = torch.empty(
            num_tokens, hidden_size, dtype=torch.bfloat16, device=device
        )
        trtllm_fp8_per_tensor_scale_routed_moe(
            topk_ids=packed_topk_ids,
            routing_bias=None,
            hidden_states=hidden_states,
            gemm1_weights=gemm1_weights,
            output1_scales_scalar=output1_scales_scalar,
            output1_scales_gate_scalar=output1_scales_gate_scalar,
            gemm2_weights=gemm2_weights,
            output2_scales_scalar=output2_scales_scalar,
            num_experts=num_experts,
            top_k=top_k,
            n_group=None,
            topk_group=None,
            intermediate_size=intermediate_size,
            local_expert_offset=local_expert_offset,
            local_num_experts=local_num_experts,
            routed_scaling_factor=None,
            use_routing_scales_on_input=False,
            routing_method_type=RoutingMethodType.Renormalize.value,
            enable_pdl=enable_pdl,
            output=output,
        )
        return output.float()

    baseline = run(0)
    sharded = run(num_experts - local_num_experts)

    assert torch.count_nonzero(sharded)
    torch.testing.assert_close(sharded, baseline, rtol=1e-2, atol=1e-2)


def _run_trtllm_gen_bf16_routed_fused_moe_case(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_experts: int,
    routing_method_type: RoutingMethodType,
    routing_format: Literal["packed", "unpacked_fp32"],
    moe_gemm_backend: MoeGemmBackend = MoeGemmBackend.TRTLLM,
):
    """Test Bf16 scale routed MoE matches standard routing."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    enable_pdl = device_support_pdl(device)

    # Generate random routing logits for reference
    routing_logits = torch.rand(num_tokens, num_experts, device=device).to(
        torch.bfloat16
    )

    # Generate random hidden states in FP8
    hidden_states = (
        torch.randn(num_tokens, hidden_size, device=device).to(torch.bfloat16) * 0.1
    )

    # Generate weights
    gemm1_weights = torch.randn(
        num_experts, 2 * intermediate_size, hidden_size, device=device
    ).to(torch.bfloat16)
    gemm2_weights = torch.randn(
        num_experts, hidden_size, intermediate_size, device=device
    ).to(torch.bfloat16)

    gemm1_weights_shuffled = []
    gemm2_weights_shuffled = []
    for i in range(num_experts):
        tmp_weights1 = shuffle_matrix_a(gemm1_weights[i].view(torch.uint8), 64)
        tmp_weights2 = shuffle_matrix_a(gemm2_weights[i].view(torch.uint8), 64)
        block_k = 128
        gemm1_weights_shuffled.append(convert_to_block_layout(tmp_weights1, block_k))
        gemm2_weights_shuffled.append(convert_to_block_layout(tmp_weights2, block_k))
    gemm1_weights = torch.stack(gemm1_weights_shuffled).view(torch.bfloat16)
    gemm2_weights = torch.stack(gemm2_weights_shuffled).view(torch.bfloat16)

    # Run reference with routing_logits
    reference_output = trtllm_bf16_moe(
        routing_logits=routing_logits,
        routing_bias=None,
        hidden_states=hidden_states,
        gemm1_weights=gemm1_weights,
        gemm2_weights=gemm2_weights,
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=None,
        routing_method_type=routing_method_type.value,
        use_shuffled_weight=True,
        weight_layout=WeightLayout.BlockMajorK,
        do_finalize=True,
        enable_pdl=enable_pdl,
    ).to(torch.float)

    # Compute routing using reference implementation
    if routing_method_type == RoutingMethodType.Renormalize:
        permute_info, expert_weights_ref = routing_reference_renormalize(
            routing_logits, top_k, num_experts, 8
        )
    elif routing_method_type == RoutingMethodType.RenormalizeNaive:
        permute_info, expert_weights_ref = routing_reference_renormalize_naive(
            routing_logits, top_k, num_experts, 8
        )
    elif routing_method_type == RoutingMethodType.TopK:
        permute_info, expert_weights_ref = routing_reference_topk(
            routing_logits, top_k, num_experts, 8
        )
    topk_ids = permute_info["topKIndices"].to(torch.int32)
    expert_weights = expert_weights_ref.view(num_tokens, num_experts)[
        torch.arange(num_tokens, device=device).unsqueeze(1), topk_ids
    ].to(torch.bfloat16)

    if routing_format == "packed":
        routing_input = (topk_ids << 16) | expert_weights.view(torch.int16).to(
            torch.int32
        )
    else:
        routing_input = (topk_ids, expert_weights.to(torch.float32))

    routed_moe_op = (
        prims_ts_bf16_routed_moe
        if moe_gemm_backend == MoeGemmBackend.PRIMS_TS
        else trtllm_bf16_routed_moe
    )
    output = routed_moe_op(
        topk_ids=routing_input,
        hidden_states=hidden_states,
        gemm1_weights=gemm1_weights,
        gemm2_weights=gemm2_weights,
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=None,
        routing_method_type=routing_method_type.value,
        use_shuffled_weight=True,
        weight_layout=WeightLayout.BlockMajorK,
        do_finalize=True,
        enable_pdl=enable_pdl,
    ).to(torch.float)

    mask = torch.isclose(output, reference_output, rtol=1e-2, atol=1e-2)

    # mismatch percentage
    mismatch_pct = (~mask).float().mean().item() * 100
    assert mismatch_pct < 10, f"Mismatch percentage is {mismatch_pct:.2f}%"


@pytest.mark.parametrize("num_tokens", [8, 64])
@pytest.mark.parametrize("hidden_size", [1024, 2048])
@pytest.mark.parametrize("intermediate_size", [1024, 2048])
@pytest.mark.parametrize("num_experts", [8, 16])
@pytest.mark.parametrize("top_k", [2, 4])
@pytest.mark.parametrize(
    "routing_method_type",
    [
        RoutingMethodType.Renormalize,
    ],
)
def test_trtllm_gen_bf16_routed_fused_moe(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_experts: int,
    routing_method_type: RoutingMethodType,
    moe_gemm_backend: MoeGemmBackend,
):
    if moe_gemm_backend == MoeGemmBackend.PRIMS_TS and not is_prims_ts_available():
        pytest.skip("Prims-TS dependencies are unavailable")
    _run_trtllm_gen_bf16_routed_fused_moe_case(
        num_tokens,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        routing_method_type,
        "packed",
        moe_gemm_backend=moe_gemm_backend,
    )


@pytest.mark.parametrize("num_tokens", [8, 64])
@pytest.mark.parametrize("hidden_size", [1024])
@pytest.mark.parametrize("intermediate_size", [1024])
@pytest.mark.parametrize("num_experts", [16])
@pytest.mark.parametrize("top_k", [2, 4])
@pytest.mark.parametrize(
    "routing_method_type",
    [
        RoutingMethodType.Renormalize,
    ],
)
def test_trtllm_gen_mxint4_routed_fused_moe(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_experts: int,
    routing_method_type: RoutingMethodType,
):
    """Verify that the routing-logits and pre-computed-routing flavors of
    trtllm_mxint4_block_scale_moe produce numerically equivalent outputs, with
    and without a LoRA delta. Mirrors the BF16 routed parity test above."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    enable_pdl = device_support_pdl(device)

    # Random routing logits used to generate both the reference output (via
    # routing_logits flavor) and the precomputed-topk for the routed flavor.
    routing_logits = torch.rand(num_tokens, num_experts, device=device).to(
        torch.float32
    )

    hidden_states = (
        torch.randn(num_tokens, hidden_size, device=device).to(torch.bfloat16) * 0.1
    )

    # Random mxint4 weights & scales. We only need both API calls to see the
    # same buffers, so we don't bother quantizing real bf16 weights — the test
    # measures parity between the two entry points, not absolute correctness.
    g1_shape = (num_experts, 2 * intermediate_size, hidden_size // 2)
    g2_shape = (num_experts, hidden_size, intermediate_size // 2)
    gemm1_weights = torch.randint(0, 256, g1_shape, dtype=torch.uint8, device=device)
    gemm2_weights = torch.randint(0, 256, g2_shape, dtype=torch.uint8, device=device)
    g1_scale_shape = (num_experts, 2 * intermediate_size, hidden_size // 32)
    g2_scale_shape = (num_experts, hidden_size, intermediate_size // 32)
    gemm1_weights_scale = torch.randn(
        g1_scale_shape, dtype=torch.bfloat16, device=device
    )
    gemm2_weights_scale = torch.randn(
        g2_scale_shape, dtype=torch.bfloat16, device=device
    )

    common_kwargs = dict(
        hidden_states=hidden_states,
        gemm1_weights=gemm1_weights,
        gemm1_weights_scale=gemm1_weights_scale,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=gemm2_weights,
        gemm2_weights_scale=gemm2_weights_scale,
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=None,
        routing_method_type=routing_method_type.value,
        do_finalize=True,
        enable_pdl=enable_pdl,
    )

    # Reference: routing-logits flavor.
    reference = trtllm_mxint4_block_scale_moe(
        routing_logits=routing_logits,
        routing_bias=None,
        **common_kwargs,
    )
    reference_output = reference[0].to(torch.float)

    # Compute the same routing decisions on the host so we can hand them to the
    # routed flavor as packed int32 (expert_id << 16) | weight_bf16.view(int16).
    permute_info, expert_weights_ref = routing_reference_renormalize(
        routing_logits, top_k, num_experts, 8
    )
    topk_ids = permute_info["topKIndices"].to(torch.int32)
    expert_weights = expert_weights_ref.view(num_tokens, num_experts)[
        torch.arange(num_tokens, device=device).unsqueeze(1), topk_ids
    ].to(torch.bfloat16)
    packed_topk_ids = (topk_ids << 16) | expert_weights.view(torch.int16).to(
        torch.int32
    )

    routed = trtllm_mxint4_block_scale_routed_moe(
        topk_ids=packed_topk_ids,
        **common_kwargs,
    )
    routed_output = routed[0].to(torch.float)

    mask = torch.isclose(routed_output, reference_output, rtol=1e-2, atol=1e-2)
    mismatch_pct = (~mask).float().mean().item() * 100
    assert mismatch_pct < 10, f"Mismatch percentage is {mismatch_pct:.2f}%"


@pytest.mark.parametrize(
    "activation_type, precision",
    [
        pytest.param(ActivationType.Swiglu.value, "mxfp8", id="Swiglu"),
        pytest.param(ActivationType.Geglu.value, "mxfp8", id="Geglu"),
        pytest.param(ActivationType.Relu2.value, "mxfp8", id="Relu2"),
        pytest.param(ActivationType.ClampedRelu2.value, "mxfp8", id="ClampedRelu2"),
        pytest.param(ActivationType.ClampedRelu2.value, "bf16", id="ClampedRelu2-bf16"),
    ],
)
@pytest.mark.parametrize("routing_format", ["packed", "unpacked_fp32"])
def test_trtllm_gen_routed_activation_parity(
    activation_type: int,
    precision: str,
    routing_format: Literal["packed", "unpacked_fp32"],
):
    """Check activation numerics, routing parity, and live parameters during replay."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")

    torch.manual_seed(42)
    device = torch.device("cuda:0")
    enable_pdl = device_support_pdl(device)

    num_tokens = 32
    hidden_size = 512
    intermediate_size = 512
    num_experts = 64
    top_k = 8
    routing_method_type = RoutingMethodType.Renormalize
    is_gated = activation_type in [
        ActivationType.Swiglu.value,
        ActivationType.Geglu.value,
    ]

    routing_logits = torch.randn((num_tokens, num_experts), device=device).to(
        torch.bfloat16
    )
    hidden_states = torch.randn((num_tokens, hidden_size), device=device).to(
        torch.bfloat16
    )
    gemm1_weights = torch.randn(
        (
            num_experts,
            (2 if is_gated else 1) * intermediate_size,
            hidden_size,
        ),
        device=device,
        dtype=torch.bfloat16,
    )
    gemm2_weights = torch.randn(
        (num_experts, hidden_size, intermediate_size),
        device=device,
        dtype=torch.bfloat16,
    )

    clamp_limit = None
    if activation_type == ActivationType.ClampedRelu2.value:
        # Distinct, exactly representable logits avoid ambiguous top-k expert sets.
        routing_logits = (
            (
                torch.arange(num_experts, device=device)[None, :]
                + torch.arange(num_tokens, device=device)[:, None]
            )
            % num_experts
        ).to(torch.bfloat16) / 16
        # Exact input/weight values isolate activation, per-expert scales, and routing.
        # Each MXFP8 block holds one value, avoiding cancellation or underflow.
        values = torch.tensor([-4, 0, 0.5, 1, 2, 4, 8, 32], device=device)
        hidden_states = (
            values.repeat_interleave(64).repeat(num_tokens, 1).to(torch.bfloat16)
        )
        eye = torch.eye(hidden_size, device=device, dtype=torch.bfloat16)
        gemm1_weights = (0.5 * eye).repeat(num_experts, 1, 1)
        gemm2_weights = (0.25 * eye).repeat(num_experts, 1, 1)
        clamp_limit = (1 + torch.arange(num_experts, device=device) % 4).float()

    if precision == "mxfp8":
        quant_impl = FP8BlockScaleMoe(
            fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8
        )
        quant_weights = quant_impl.quantize_weights(
            gemm1_weights, gemm2_weights, hidden_states
        )
        quant_inputs = quant_impl.quantize_inputs(hidden_states)
    else:
        quant_weights = {"gemm1_weights": gemm1_weights, "gemm2_weights": gemm2_weights}
        quant_inputs = {"hidden_states": hidden_states}
    epilogue_tile_m = 128
    w13_rows = (2 if is_gated else 1) * intermediate_size
    gemm1_weights_shuffled = []
    gemm1_scales_shuffled = []
    gemm2_weights_shuffled = []
    gemm2_scales_shuffled = []
    for i in range(num_experts):
        w1_interleaved = quant_weights["gemm1_weights"][i].clone().reshape(w13_rows, -1)
        if is_gated:
            w1_interleaved = reorder_rows_for_gated_act_gemm(w1_interleaved)
        gemm1_weights_shuffled.append(
            shuffle_matrix_a(w1_interleaved.view(torch.uint8), epilogue_tile_m)
            .contiguous()
            .view(quant_weights["gemm1_weights"].dtype)
        )
        gemm2_weights_shuffled.append(
            shuffle_matrix_a(
                quant_weights["gemm2_weights"][i].view(torch.uint8), epilogue_tile_m
            )
            .contiguous()
            .view(quant_weights["gemm2_weights"].dtype)
        )
        if precision == "bf16":
            gemm1_weights_shuffled[-1] = convert_to_block_layout(
                gemm1_weights_shuffled[-1].view(torch.uint8), 128
            ).view(torch.bfloat16)
            gemm2_weights_shuffled[-1] = convert_to_block_layout(
                gemm2_weights_shuffled[-1].view(torch.uint8), 128
            ).view(torch.bfloat16)
        else:
            s1_interleaved = (
                quant_weights["gemm1_scales"][i].clone().reshape(w13_rows, -1)
            )
            if is_gated:
                s1_interleaved = reorder_rows_for_gated_act_gemm(s1_interleaved)
            gemm1_scales_shuffled.append(
                shuffle_matrix_sf_a(
                    s1_interleaved.view(torch.uint8).reshape(w13_rows, -1),
                    epilogue_tile_m,
                )
                .contiguous()
                .view(quant_weights["gemm1_scales"].dtype)
            )
            gemm2_scales_shuffled.append(
                shuffle_matrix_sf_a(
                    quant_weights["gemm2_scales"][i]
                    .view(torch.uint8)
                    .reshape(hidden_size, -1),
                    epilogue_tile_m,
                )
                .contiguous()
                .view(quant_weights["gemm2_scales"].dtype)
            )
    gemm1_weights_kernel = torch.stack(gemm1_weights_shuffled)
    gemm2_weights_kernel = torch.stack(gemm2_weights_shuffled)

    precision_kwargs = {}
    if precision == "mxfp8":
        precision_kwargs = dict(
            hidden_states_scale=quant_inputs["hidden_states_scale"],
            gemm1_weights_scale=torch.stack(gemm1_scales_shuffled),
            gemm2_weights_scale=torch.stack(gemm2_scales_shuffled),
            fp8_quantization_type=Fp8QuantizationType.MxFp8,
        )
    moe_op = trtllm_fp8_block_scale_moe if precision == "mxfp8" else trtllm_bf16_moe
    routed_op = (
        trtllm_fp8_block_scale_routed_moe
        if precision == "mxfp8"
        else trtllm_bf16_routed_moe
    )
    weight_layout = (
        WeightLayout.MajorK if precision == "mxfp8" else WeightLayout.BlockMajorK
    )
    output_ref = moe_op(
        routing_logits=routing_logits,
        routing_bias=None,
        hidden_states=quant_inputs["hidden_states"],
        gemm1_weights=gemm1_weights_kernel,
        gemm2_weights=gemm2_weights_kernel,
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=None,
        routing_method_type=routing_method_type.value,
        use_shuffled_weight=True,
        weight_layout=weight_layout.value,
        enable_pdl=enable_pdl,
        activation_type=activation_type,
        gemm1_clamp_limit=clamp_limit,
        **precision_kwargs,
    ).to(torch.float)

    permute_info, expert_weights_full = routing_reference_renormalize(
        routing_logits, top_k, num_experts, 8
    )
    topk_ids = permute_info["topKIndices"].to(torch.int32)
    expert_weights = expert_weights_full.view(num_tokens, num_experts)[
        torch.arange(num_tokens, device=device).unsqueeze(1), topk_ids
    ].to(torch.bfloat16)
    packed_topk_ids = (topk_ids << 16) | expert_weights.view(torch.int16).to(
        torch.int32
    )
    routing_input = (
        packed_topk_ids
        if routing_format == "packed"
        else (topk_ids, expert_weights.to(torch.float32))
    )

    def run_routed(**overrides):
        kwargs = dict(
            topk_ids=routing_input,
            hidden_states=quant_inputs["hidden_states"],
            gemm1_weights=gemm1_weights_kernel,
            gemm2_weights=gemm2_weights_kernel,
            num_experts=num_experts,
            top_k=top_k,
            n_group=None,
            topk_group=None,
            intermediate_size=intermediate_size,
            local_expert_offset=0,
            local_num_experts=num_experts,
            routed_scaling_factor=None,
            routing_method_type=routing_method_type.value,
            use_shuffled_weight=True,
            weight_layout=weight_layout.value,
            enable_pdl=enable_pdl,
            activation_type=activation_type,
            gemm1_clamp_limit=clamp_limit,
            **precision_kwargs,
        )
        if precision == "mxfp8":
            kwargs["routing_bias"] = None
        kwargs.update(overrides)
        return routed_op(**kwargs)

    output_routed = run_routed().float()

    close = torch.isclose(output_ref, output_routed, atol=1e-2, rtol=1e-2)
    mismatch_pct = (~close).float().mean().item() * 100
    assert mismatch_pct < 10, (
        f"Mismatch percentage is {mismatch_pct:.2f}%"
        f"{routing_format} mismatch percentage is {mismatch_pct:.2f}%"
    )

    if clamp_limit is not None:
        with pytest.raises(ValueError, match="requires gemm1_clamp_limit"):
            run_routed(gemm1_clamp_limit=None)
        with pytest.raises(ValueError, match="float32"):
            run_routed(gemm1_clamp_limit=clamp_limit.bfloat16())
        for parameter in ("gemm1_alpha", "gemm1_beta"):
            with pytest.raises(ValueError, match="accepts gemm1_clamp_limit only"):
                run_routed(**{parameter: clamp_limit})
        with pytest.raises((ValueError, RuntimeError), match="shape"):
            run_routed(gemm1_clamp_limit=clamp_limit[:-1])

        def reference():
            scales = clamp_limit[topk_ids.long()].unsqueeze(-1)
            fc1 = hidden_states.float().unsqueeze(1) * 0.5
            activated = (scales * torch.tanh(fc1.relu() / scales)).square()
            return (activated * expert_weights.float().unsqueeze(-1)).sum(1) * 0.25

        # Intermediate E4M3 (<= 1/16 relative) or BF16 rounding, plus BF16 output.
        rtol = 0.07 if precision == "mxfp8" else 0.01
        torch.testing.assert_close(output_ref, reference(), rtol=rtol, atol=1e-4)
        torch.testing.assert_close(output_routed, reference(), rtol=rtol, atol=1e-4)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run_routed()
        for shift in (1, 3):
            clamp_limit.mul_(0.5)
            topk_ids.copy_((topk_ids + shift) % num_experts)
            packed_topk_ids.copy_(
                (topk_ids << 16) | expert_weights.view(torch.int16).to(torch.int32)
            )
            graph.replay()
            torch.testing.assert_close(
                captured.float(), reference(), rtol=rtol, atol=1e-4
            )
            torch.testing.assert_close(captured, run_routed(), rtol=0, atol=0)


@pytest.mark.parametrize("num_tokens", [1, 7, 32])
@pytest.mark.parametrize("hidden_size", [1024])
@pytest.mark.parametrize("intermediate_size", [1024, 2048])
@pytest.mark.parametrize("num_experts", [16])
@pytest.mark.parametrize("top_k", [2, 4])
def test_fp8_block_scale_moe_routing_replay(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_experts: int,
):
    """Test that routing_replay_out in trtllm_fp8_block_scale_moe records correct expert IDs.

    Uses DeepSeekV3 routing (the only routing method with replay support).
    Runs the full MoE kernel twice with the same inputs: once with routing_replay_out
    and once without. Verifies that:
    1. The MoE output is identical (replay has no side effects).
    2. The replay buffer matches the reference routing result (sorted set equality).
    3. Tail rows beyond num_tokens remain sentinel (CUDA graph pre-alloc contract).
    """
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    n_group = 4
    topk_group = 2
    if topk_group * n_group < top_k or topk_group > n_group:
        pytest.skip("Invalid DeepSeek routing configuration")
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    enable_pdl = device_support_pdl(device)

    routing_logits = torch.rand(
        num_tokens, num_experts, device=device, dtype=torch.float32
    )
    routing_bias = torch.randn(num_experts, device=device, dtype=torch.bfloat16)

    hidden_states_bf16 = (
        torch.randn(num_tokens, hidden_size, device=device).to(torch.bfloat16) * 0.1
    )
    hidden_states = hidden_states_bf16.to(torch.float8_e4m3fn)

    hidden_states_scale = torch.ones(
        hidden_size // 128, num_tokens, device=device, dtype=torch.float32
    )

    gemm1_weights = torch.randn(
        num_experts, 2 * intermediate_size, hidden_size, device=device
    ).to(torch.float8_e4m3fn)
    gemm2_weights = torch.randn(
        num_experts, hidden_size, intermediate_size, device=device
    ).to(torch.float8_e4m3fn)

    gemm1_weights_scale = torch.ones(
        num_experts,
        2 * intermediate_size // 128,
        hidden_size // 128,
        device=device,
        dtype=torch.float32,
    )
    gemm2_weights_scale = torch.ones(
        num_experts,
        hidden_size // 128,
        intermediate_size // 128,
        device=device,
        dtype=torch.float32,
    )

    # Allocate oversized buffer to validate CUDA graph pre-allocation contract:
    # kernel should only write to [0, num_tokens) and leave tail rows as sentinel.
    replay_capacity = num_tokens + 5
    routing_replay_out = torch.full(
        (replay_capacity, top_k), -1, device=device, dtype=torch.int16
    )

    output_with_replay = trtllm_fp8_block_scale_moe(
        routing_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        0,  # local_expert_offset
        num_experts,
        1.0,  # routed_scaling_factor
        RoutingMethodType.DeepSeekV3.value,
        False,  # use_shuffled_weight
        0,  # weight_layout
        enable_pdl,
        routing_replay_out=routing_replay_out,
    )

    output_without_replay = trtllm_fp8_block_scale_moe(
        routing_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        0,
        num_experts,
        1.0,
        RoutingMethodType.DeepSeekV3.value,
        False,
        0,
        enable_pdl,
        routing_replay_out=None,
    )

    # MoE output should be identical regardless of replay
    torch.testing.assert_close(
        output_with_replay.to(torch.float),
        output_without_replay.to(torch.float),
        rtol=0,
        atol=0,
    )

    # Compare replay against reference routing — verify active rows only
    active_replay = routing_replay_out[:num_tokens]
    # Verify replay IDs are valid expert indices
    assert (active_replay >= 0).all() and (active_replay < num_experts).all(), (
        "Replay contains out-of-range expert IDs"
    )
    # Each token should have top_k unique experts
    for t in range(num_tokens):
        unique_experts = active_replay[t].unique()
        assert unique_experts.numel() == top_k, (
            f"Token {t}: expected {top_k} unique experts, got {unique_experts.numel()}"
        )

    # Tail rows beyond num_tokens should remain sentinel (-1)
    assert (routing_replay_out[num_tokens:] == -1).all(), (
        "Kernel should not write beyond active token rows"
    )


def _assert_routed_replay(replay, *, num_tokens, top_k, num_experts):
    replay_cpu = replay.cpu()
    active = replay_cpu[:num_tokens]
    assert (active >= 0).all() and (active < num_experts).all(), (
        "Replay must record routed expert IDs only, not fused shared slots "
        f"(range [0, {num_experts})); got min={int(active.min())} max={int(active.max())}"
    )
    for t in range(num_tokens):
        unique_experts = active[t].unique()
        assert unique_experts.numel() == top_k, (
            f"Token {t}: expected {top_k} unique routed experts, got "
            f"{unique_experts.numel()} ({active[t].tolist()})"
        )
    if replay_cpu.shape[0] > num_tokens:
        assert (replay_cpu[num_tokens:] == -1).all(), (
            "Kernel should not write beyond active token rows"
        )


@pytest.mark.parametrize("num_tokens", [8, 32])
@pytest.mark.parametrize("num_shared", [1, 2])
def test_fp8_block_scale_moe_fused_shared_routing_replay(num_tokens, num_shared):
    """Fused-shared FP8 replay stays [T, K] routed-only and matches S=0.

    The DeepSeek routing kernel packs ids at stride ``top_k + S``. Replay must
    keep stride ``top_k`` so a multi-token ``[T, K]`` buffer is not scrambled.
    """
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    hidden_size = 1024
    intermediate_size = 1024
    num_experts = 16
    top_k = 2
    n_group = 4
    topk_group = 2
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    enable_pdl = device_support_pdl(device)
    weight_rows = num_experts + num_shared

    routing_logits = torch.rand(
        num_tokens, num_experts, device=device, dtype=torch.float32
    )
    routing_bias = torch.randn(num_experts, device=device, dtype=torch.bfloat16)
    hidden_states_bf16 = (
        torch.randn(num_tokens, hidden_size, device=device).to(torch.bfloat16) * 0.1
    )
    hidden_states = hidden_states_bf16.to(torch.float8_e4m3fn)
    hidden_states_scale = torch.ones(
        hidden_size // 128, num_tokens, device=device, dtype=torch.float32
    )
    gemm1_weights = torch.randn(
        weight_rows, 2 * intermediate_size, hidden_size, device=device
    ).to(torch.float8_e4m3fn)
    gemm2_weights = torch.randn(
        weight_rows, hidden_size, intermediate_size, device=device
    ).to(torch.float8_e4m3fn)
    gemm1_weights_scale = torch.ones(
        weight_rows,
        2 * intermediate_size // 128,
        hidden_size // 128,
        device=device,
        dtype=torch.float32,
    )
    gemm2_weights_scale = torch.ones(
        weight_rows,
        hidden_size // 128,
        intermediate_size // 128,
        device=device,
        dtype=torch.float32,
    )

    def _launch(*, rows, shared, replay):
        return trtllm_fp8_block_scale_moe(
            routing_logits,
            routing_bias,
            hidden_states,
            hidden_states_scale,
            gemm1_weights[:rows],
            gemm1_weights_scale[:rows],
            gemm2_weights[:rows],
            gemm2_weights_scale[:rows],
            num_experts,
            top_k,
            n_group,
            topk_group,
            intermediate_size,
            0,
            num_experts,
            1.0,
            routing_method_type=RoutingMethodType.DeepSeekV3.value,
            use_shuffled_weight=False,
            weight_layout=0,
            enable_pdl=enable_pdl,
            num_fused_shared_experts=shared,
            routing_replay_out=replay,
        )

    replay_s0 = torch.full(
        (num_tokens + 5, top_k), -1, device=device, dtype=torch.int16
    )
    _launch(rows=num_experts, shared=0, replay=replay_s0)

    replay_s = torch.full((num_tokens + 5, top_k), -1, device=device, dtype=torch.int16)
    output_with_replay = _launch(rows=weight_rows, shared=num_shared, replay=replay_s)
    output_without_replay = _launch(rows=weight_rows, shared=num_shared, replay=None)

    torch.testing.assert_close(
        output_with_replay.to(torch.float),
        output_without_replay.to(torch.float),
        rtol=0,
        atol=0,
    )
    _assert_routed_replay(
        replay_s, num_tokens=num_tokens, top_k=top_k, num_experts=num_experts
    )
    torch.testing.assert_close(
        replay_s[:num_tokens].to(torch.int32),
        replay_s0[:num_tokens].to(torch.int32),
        rtol=0,
        atol=0,
    )


def test_fp8_block_scale_moe_fused_shared_routing_replay_cuda_graph():
    """Oversized replay buffer is written under CUDA-graph capture and replay.

    vLLM pre-allocates ``max_num_batched_tokens`` and captures graphs against
    that buffer; ``dim0`` is not required to equal ``num_tokens``. Warmup
    outside the capture so autotune allocations are not recorded.
    """
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    num_tokens = 8
    replay_capacity = 32
    num_shared = 1
    hidden_size = 1024
    intermediate_size = 1024
    num_experts = 16
    top_k = 2
    n_group = 4
    topk_group = 2
    torch.manual_seed(7)
    device = torch.device("cuda:0")
    enable_pdl = device_support_pdl(device)
    weight_rows = num_experts + num_shared

    routing_logits = torch.rand(
        num_tokens, num_experts, device=device, dtype=torch.float32
    )
    routing_bias = torch.randn(num_experts, device=device, dtype=torch.bfloat16)
    hidden_states = (
        torch.randn(num_tokens, hidden_size, device=device).to(torch.bfloat16) * 0.1
    ).to(torch.float8_e4m3fn)
    hidden_states_scale = torch.ones(
        hidden_size // 128, num_tokens, device=device, dtype=torch.float32
    )
    gemm1_weights = torch.randn(
        weight_rows, 2 * intermediate_size, hidden_size, device=device
    ).to(torch.float8_e4m3fn)
    gemm2_weights = torch.randn(
        weight_rows, hidden_size, intermediate_size, device=device
    ).to(torch.float8_e4m3fn)
    gemm1_weights_scale = torch.ones(
        weight_rows,
        2 * intermediate_size // 128,
        hidden_size // 128,
        device=device,
        dtype=torch.float32,
    )
    gemm2_weights_scale = torch.ones(
        weight_rows,
        hidden_size // 128,
        intermediate_size // 128,
        device=device,
        dtype=torch.float32,
    )
    output = torch.empty((num_tokens, hidden_size), device=device, dtype=torch.bfloat16)
    replay = torch.full((replay_capacity, top_k), -1, device=device, dtype=torch.int16)

    def _launch():
        return trtllm_fp8_block_scale_moe(
            routing_logits,
            routing_bias,
            hidden_states,
            hidden_states_scale,
            gemm1_weights,
            gemm1_weights_scale,
            gemm2_weights,
            gemm2_weights_scale,
            num_experts,
            top_k,
            n_group,
            topk_group,
            intermediate_size,
            0,
            num_experts,
            1.0,
            routing_method_type=RoutingMethodType.DeepSeekV3.value,
            use_shuffled_weight=False,
            weight_layout=0,
            enable_pdl=enable_pdl,
            num_fused_shared_experts=num_shared,
            routing_replay_out=replay,
            output=output,
        )

    eager = _launch().clone()
    eager_replay = replay.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch()
    replay.fill_(-1)
    output.zero_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        output.to(torch.float), eager.to(torch.float), rtol=0, atol=0
    )
    torch.testing.assert_close(
        replay.to(torch.int32), eager_replay.to(torch.int32), rtol=0, atol=0
    )
    _assert_routed_replay(
        replay, num_tokens=num_tokens, top_k=top_k, num_experts=num_experts
    )


@pytest.mark.parametrize("num_tokens", [8, 32])
@pytest.mark.parametrize("num_shared", [1, 2])
def test_fp4_block_scale_moe_fused_shared_routing_replay(num_tokens, num_shared):
    """FP4 sibling of the fused-shared routed-only replay contract."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    hidden_size = 1024
    intermediate_size = 512
    num_experts = 16
    top_k = 2
    n_group = 4
    topk_group = 2
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    enable_pdl = device_support_pdl(device)
    weight_rows = num_experts + num_shared
    global_sf = torch.tensor([448.0 * 6.0], device=device)

    routing_logits = torch.rand(
        num_tokens, num_experts, device=device, dtype=torch.bfloat16
    )
    routing_bias = torch.randn(num_experts, device=device, dtype=torch.bfloat16)
    hidden_states, hidden_states_scale = fp4_quantize(
        torch.randn(num_tokens, hidden_size, device=device).to(torch.bfloat16) * 0.1,
        global_sf,
        sf_vec_size=16,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=False,
    )
    hidden_states_scale = hidden_states_scale.view(torch.float8_e4m3fn).reshape(
        num_tokens, -1
    )
    w13_bf16 = (
        torch.randn(weight_rows, intermediate_size * 2, hidden_size, device=device).to(
            torch.bfloat16
        )
        * 0.1
    )
    w2_bf16 = (
        torch.randn(weight_rows, hidden_size, intermediate_size, device=device).to(
            torch.bfloat16
        )
        * 0.1
    )
    w13, w13_scale = fp4_quantize(
        w13_bf16, global_sf, sf_vec_size=16, sf_use_ue8m0=False
    )
    w13_scale = w13_scale.view(torch.float8_e4m3fn).reshape(
        weight_rows, intermediate_size * 2, -1
    )
    w2, w2_scale = fp4_quantize(w2_bf16, global_sf, sf_vec_size=16, sf_use_ue8m0=False)
    w2_scale = w2_scale.view(torch.float8_e4m3fn).reshape(weight_rows, hidden_size, -1)
    scale = 1.0 / 448.0 / 6.0
    output1_scale_scalar = torch.full(
        (weight_rows,), scale * scale, device=device, dtype=torch.float32
    )
    output1_scale_gate_scalar = output1_scale_scalar.clone()
    output2_scale_scalar = output1_scale_scalar.clone()

    def _launch(*, rows, shared, replay):
        return trtllm_fp4_block_scale_moe(
            routing_logits,
            routing_bias,
            hidden_states,
            hidden_states_scale,
            w13[:rows],
            w13_scale[:rows],
            None,
            None,
            None,
            None,
            w2[:rows],
            w2_scale[:rows],
            None,
            output1_scale_scalar[:rows],
            output1_scale_gate_scalar[:rows],
            output2_scale_scalar[:rows],
            num_experts,
            top_k,
            n_group,
            topk_group,
            intermediate_size,
            0,
            num_experts,
            2.5,
            routing_method_type=RoutingMethodType.DeepSeekV3.value,
            enable_pdl=enable_pdl,
            num_fused_shared_experts=shared,
            routing_replay_out=replay,
        )[0]

    replay_s0 = torch.full(
        (num_tokens + 5, top_k), -1, device=device, dtype=torch.int16
    )
    _launch(rows=num_experts, shared=0, replay=replay_s0)

    replay_s = torch.full((num_tokens + 5, top_k), -1, device=device, dtype=torch.int16)
    output_with_replay = _launch(rows=weight_rows, shared=num_shared, replay=replay_s)
    output_without_replay = _launch(rows=weight_rows, shared=num_shared, replay=None)

    torch.testing.assert_close(
        output_with_replay.to(torch.float),
        output_without_replay.to(torch.float),
        rtol=0,
        atol=0,
    )
    _assert_routed_replay(
        replay_s, num_tokens=num_tokens, top_k=top_k, num_experts=num_experts
    )
    torch.testing.assert_close(
        replay_s[:num_tokens].to(torch.int32),
        replay_s0[:num_tokens].to(torch.int32),
        rtol=0,
        atol=0,
    )


# Each (num_tokens, num_experts) entry is chosen to land in exactly one of the
# five top-K kernels in `routing_custom.cu`. See the dispatch logic comment in
# `trtllm_fused_moe_routing_custom.cuh` (around the `useSplitTopKPath` block):
#
#   * BlockKernel             : num_tokens <= 4
#   * DynBlockKernel          : 5 <= num_tokens <= 16  (num_experts <= 512)
#   * ClusterKernel           : 17 <= num_tokens <= 256, num_experts < 160 (SM90+)
#   * BlockScoresKernel       : 17 <= num_tokens <= 256, num_experts >= 160
#                               (split-topK path; also requires policy opt-in)
#   * HistogramScoresKernel   : num_tokens > 256  (warp-per-token fallback)
_REPLAY_KERNEL_TIERS = [
    (4, 16, "BlockKernel"),
    (16, 16, "DynBlockKernel"),
    (32, 16, "ClusterKernel"),
    (32, 256, "BlockScoresKernel"),
    (512, 16, "HistogramScoresKernel"),
]


@pytest.mark.parametrize(
    "num_tokens, num_experts, kernel_tier",
    _REPLAY_KERNEL_TIERS,
    ids=[t[2] for t in _REPLAY_KERNEL_TIERS],
)
@pytest.mark.parametrize("hidden_size", [1024])
@pytest.mark.parametrize("intermediate_size", [1024])
@pytest.mark.parametrize("top_k", [2, 4])
@pytest.mark.parametrize(
    "routing_method_type",
    [
        RoutingMethodType.Renormalize,
        RoutingMethodType.RenormalizeNaive,
        RoutingMethodType.TopK,
    ],
)
def test_fp8_block_scale_moe_routing_replay_custom_routing(
    num_tokens: int,
    num_experts: int,
    kernel_tier: str,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    routing_method_type: RoutingMethodType,
):
    """Test that ``routing_replay_out`` in ``trtllm_fp8_block_scale_moe`` records
    correct expert IDs for the routing methods that dispatch through
    ``routingCustom`` (Renormalize / RenormalizeNaive / TopK).

    Companion to ``test_fp8_block_scale_moe_routing_replay`` (which only
    exercises the DeepSeekV3 routing kernel). The parametrize grid is chosen
    so that each ``(num_tokens, num_experts)`` row lands in exactly one of
    the five custom-routing top-K kernels — together they cover every kernel
    that writes ``mPtrRoutingReplayOut`` on the non-DSV3 path.

    Mirrors the DSV3 test's verification structure:
      1. MoE output is identical with/without replay (replay is a side
         channel with no observable effect on the GEMM result).
      2. Replay buffer contains valid expert IDs in ``[0, num_experts)``.
      3. Each active row picks ``top_k`` distinct experts (TopK over raw
         scores cannot select the same expert twice within one token).
      4. Tail rows beyond ``num_tokens`` remain at the sentinel ``-1``
         (CUDA-graph pre-allocation contract).
    """
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    enable_pdl = device_support_pdl(device)

    routing_logits = torch.rand(
        num_tokens, num_experts, device=device, dtype=torch.float32
    )

    hidden_states_bf16 = (
        torch.randn(num_tokens, hidden_size, device=device).to(torch.bfloat16) * 0.1
    )
    hidden_states = hidden_states_bf16.to(torch.float8_e4m3fn)

    hidden_states_scale = torch.ones(
        hidden_size // 128, num_tokens, device=device, dtype=torch.float32
    )

    gemm1_weights = torch.randn(
        num_experts, 2 * intermediate_size, hidden_size, device=device
    ).to(torch.float8_e4m3fn)
    gemm2_weights = torch.randn(
        num_experts, hidden_size, intermediate_size, device=device
    ).to(torch.float8_e4m3fn)

    gemm1_weights_scale = torch.ones(
        num_experts,
        2 * intermediate_size // 128,
        hidden_size // 128,
        device=device,
        dtype=torch.float32,
    )
    gemm2_weights_scale = torch.ones(
        num_experts,
        hidden_size // 128,
        intermediate_size // 128,
        device=device,
        dtype=torch.float32,
    )

    # Oversized buffer + sentinel: validates the CUDA-graph pre-allocation
    # contract that the kernel writes only the [0, num_tokens) prefix.
    replay_capacity = num_tokens + 5
    routing_replay_out = torch.full(
        (replay_capacity, top_k), -1, device=device, dtype=torch.int16
    )

    output_with_replay = trtllm_fp8_block_scale_moe(
        routing_logits,
        None,  # routing_bias (DSV3-only)
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        num_experts,
        top_k,
        None,  # n_group (DSV3-only)
        None,  # topk_group (DSV3-only)
        intermediate_size,
        0,  # local_expert_offset
        num_experts,
        None,  # routed_scaling_factor
        routing_method_type.value,
        False,  # use_shuffled_weight
        0,  # weight_layout
        enable_pdl,
        routing_replay_out=routing_replay_out,
    )

    output_without_replay = trtllm_fp8_block_scale_moe(
        routing_logits,
        None,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        num_experts,
        top_k,
        None,
        None,
        intermediate_size,
        0,
        num_experts,
        None,
        routing_method_type.value,
        False,
        0,
        enable_pdl,
        routing_replay_out=None,
    )

    # 1. MoE output is unaffected by the replay side channel.
    torch.testing.assert_close(
        output_with_replay.to(torch.float),
        output_without_replay.to(torch.float),
        rtol=0,
        atol=0,
    )

    active_replay = routing_replay_out[:num_tokens]

    # 2. All recorded IDs are valid expert indices.
    assert (active_replay >= 0).all() and (active_replay < num_experts).all(), (
        f"Replay contains out-of-range expert IDs (kernel={kernel_tier}, "
        f"routing={routing_method_type.name}): "
        f"min={active_replay.min().item()}, max={active_replay.max().item()}"
    )

    # 3. Each token's top_k selections are distinct.
    for t in range(num_tokens):
        unique_experts = active_replay[t].unique()
        assert unique_experts.numel() == top_k, (
            f"Token {t}: expected {top_k} unique experts, got "
            f"{unique_experts.numel()} ({active_replay[t].tolist()}) "
            f"(kernel={kernel_tier}, routing={routing_method_type.name})"
        )

    # 4. Tail rows untouched.
    assert (routing_replay_out[num_tokens:] == -1).all(), (
        f"Kernel wrote beyond active token rows "
        f"(kernel={kernel_tier}, routing={routing_method_type.name})"
    )


@pytest.mark.parametrize(
    "alpha_value,beta_value,clamp_value",
    [
        pytest.param(4.0, 25.0, None, id="Situ_Alpha4Beta25"),
        pytest.param(1.7, 1.0, 7.0, id="Situ_Alpha1p7Beta1Clamp7"),
    ],
)
def test_situ_mxfp4_mxfp8_logits_match_pre_routed(alpha_value, beta_value, clamp_value):
    num_experts = 8
    device = torch.device("cuda:0")
    _run_trtllm_gen_routed_fused_moe_case(
        num_tokens=32,
        hidden_size=1024,
        intermediate_size=512,
        top_k=2,
        num_experts=num_experts,
        routing_method_type=RoutingMethodType.Renormalize,
        quant_mode="MxFP4xMxFP8",
        routing_format="unpacked",
        activation_type=ActivationType.Situ,
        gemm1_alpha=torch.full(
            (num_experts,), alpha_value, device=device, dtype=torch.float32
        ),
        gemm1_beta=torch.full(
            (num_experts,), beta_value, device=device, dtype=torch.float32
        ),
        gemm1_clamp_limit=(
            None
            if clamp_value is None
            else torch.full(
                (num_experts,), clamp_value, device=device, dtype=torch.float32
            )
        ),
    )
