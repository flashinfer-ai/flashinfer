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

from contextlib import nullcontext

import pytest
import torch

from flashinfer import autotune, mxfp8_dequantize_host, mxfp8_quantize
from flashinfer.utils import get_compute_capability, is_sm100a_supported
from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config
from flashinfer.fused_moe import (
    convert_to_block_layout,
    prims_ts_fp4_block_scale_moe,
    prims_ts_fp4_block_scale_routed_moe,
    fill_w_ptr,
)

from tests.moe.trtllm_gen_fused_moe_utils import (
    ActivationType,
    BF16Moe,
    FP4Moe,
    FP8BlockScaleMoe,
    FP8PerTensorMoe,
    Fp8QuantizationType,
    MoeGemmBackend,
    MxInt4BlockScaleMoe,
    QuantMode,
    RoutingMethodType,
    WeightLayout,
    check_accuracy,
    moe_args,
    moe_parametrize,
    one_intermediate_size,
    pack_topk_for_routed_moe,
    routing_reference_renormalize,
    run_moe_test,
    trtllm_bf16_moe,
    trtllm_bf16_routed_moe,
    trtllm_fp4_block_scale_moe,
    trtllm_fp8_block_scale_moe,
    trtllm_fp8_block_scale_routed_moe,
)

# Peak host RSS 11.6-17.7 GiB on B200/GB200/GB300 (flashinfer-ci nightlies,
# 2026-12), so this file does not take the host-heavy slot. It runs for
# 1.5-2.5 h; holding that slot made other host-heavy files wait behind it and
# left the remaining GPUs idle at the end of the shard.
pytestmark = pytest.mark.long_running


# Regular-lane pairwise covers keep every (quant, weight layout, activation) kernel
# combination intact and pair it with each routing config and token count.
_KERNEL_KEYS = ("moe_impl", "weight_processing", "activation_type")
_KERNEL_KEYS_OA = (
    "moe_impl",
    "weight_processing",
    "activation_type,alpha_value,beta_value,clamp_value",
)


@pytest.fixture(scope="module")
def cache_permute_indices():
    return {}


# Test: Sigmoid routing (Sigmoid -> TopK) and TopKSigmoid routing (TopK -> Sigmoid),
# neither of which renormalizes the top-K weights.
# Shape fan-out kept minimal (boundary tokens/intermediate only): the quant x
# weight-layout x activation matrix is the coverage; shape breadth lives in
# tests/moe/test_unified_moe_fuzz.py.
@moe_parametrize(
    {
        "num_tokens": [8, 3072],
        "hidden_size": [1024],
        "intermediate_size": [1024, 768, 384],
        "moe_impl": [
            pytest.param(BF16Moe(), id="BF16xBF16"),
            pytest.param(
                FP8BlockScaleMoe(
                    fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_DEEPSEEK
                ),
                id="FP8_Block_DeepSeek",
            ),
            pytest.param(
                FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8),
                id="FP8_Block_MxFp8",
            ),
            pytest.param(FP8PerTensorMoe(), id="FP8_Tensor"),
            pytest.param(
                FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4), id="NvFP4xNvFP4"
            ),
            pytest.param(
                FP4Moe(quant_mode=QuantMode.FP4_MXFP4_MXFP8), id="MxFP4xMxFP8"
            ),
            pytest.param(FP4Moe(quant_mode=QuantMode.FP4_MXFP4_Bf16), id="MxFP4xBf16"),
            pytest.param(MxInt4BlockScaleMoe(), id="MxInt4xBf16"),
        ],
        "routing_config": [
            pytest.param(
                {
                    "num_experts": 128,
                    "top_k": 8,
                    "padding": 8,
                    "n_groups": None,
                    "top_k_groups": None,
                    "routed_scaling": None,
                    "has_routing_bias": False,
                    "routing_method_type": RoutingMethodType.Sigmoid,
                    "compatible_moe_impls": [
                        FP8PerTensorMoe,
                        FP8BlockScaleMoe,
                        FP4Moe,
                        BF16Moe,
                        MxInt4BlockScaleMoe,
                    ],
                    "compatible_intermediate_size": [384, 768, 1024],
                    "enable_autotune": True,
                },
                id="Sigmoid_128e_top8",
            ),
            pytest.param(
                {
                    "num_experts": 128,
                    "top_k": 8,
                    "padding": 8,
                    "n_groups": None,
                    "top_k_groups": None,
                    "routed_scaling": None,
                    "has_routing_bias": False,
                    "routing_method_type": RoutingMethodType.TopKSigmoid,
                    "compatible_moe_impls": [
                        FP8PerTensorMoe,
                        FP8BlockScaleMoe,
                        FP4Moe,
                        BF16Moe,
                        MxInt4BlockScaleMoe,
                    ],
                    "compatible_intermediate_size": [384, 768, 1024],
                    "enable_autotune": True,
                },
                id="TopKSigmoid_128e_top8",
            ),
        ],
        "weight_processing": [
            pytest.param(
                {
                    "use_shuffled_weight": False,
                    "layout": WeightLayout.MajorK,
                    "compatible_moe_impls": [FP8BlockScaleMoe],
                },
                id="NoShuffle_MajorK",
            ),
            pytest.param(
                {
                    "use_shuffled_weight": True,
                    "layout": WeightLayout.MajorK,
                    "compatible_moe_impls": [FP4Moe, FP8PerTensorMoe, FP8BlockScaleMoe],
                    "compatible_gemm_backends": [MoeGemmBackend.TRTLLM],
                },
                id="Shuffled_MajorK",
            ),
            pytest.param(
                {
                    "use_shuffled_weight": True,
                    "layout": WeightLayout.BlockMajorK,
                    "compatible_moe_impls": [
                        FP8BlockScaleMoe,
                        BF16Moe,
                        MxInt4BlockScaleMoe,
                    ],
                    "compatible_gemm_backends": [
                        MoeGemmBackend.TRTLLM,
                        MoeGemmBackend.PRIMS_TS,
                    ],
                },
                id="Shuffled_BlockMajorK",
            ),
        ],
        "activation_type": [
            pytest.param(ActivationType.Swiglu, id="Swiglu"),
            pytest.param(ActivationType.Geglu, id="Geglu"),
        ],
    },
    regular=one_intermediate_size(768),
    pairwise=_KERNEL_KEYS,
)
def test_sigmoid_routing(
    num_tokens,
    hidden_size,
    intermediate_size,
    moe_impl,
    routing_config,
    weight_processing,
    activation_type,
    moe_gemm_backend,
    cache_permute_indices,
):
    """Test the unnormalized sigmoid routing configurations, in both selection orders
    (Sigmoid -> TopK and TopK -> Sigmoid)."""
    run_moe_test(
        num_tokens,
        hidden_size,
        intermediate_size,
        moe_impl,
        routing_config,
        weight_processing,
        activation_type,
        cache_permute_indices,
        moe_gemm_backend=moe_gemm_backend,
    )


# Test: logit-space bias routing (TopK(logits + bias) -> Sigmoid(logits)), with and
# without renormalization. One routing config per method across the quant matrix;
# kernel-path and shape breadth live in tests/moe/test_trtllm_gen_routing.py.
@moe_parametrize(
    {
        "num_tokens": [8, 3072],
        "hidden_size": [1024],
        "intermediate_size": [768],
        "moe_impl": [
            pytest.param(BF16Moe(), id="BF16xBF16"),
            pytest.param(
                FP8BlockScaleMoe(
                    fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_DEEPSEEK
                ),
                id="FP8_Block_DeepSeek",
            ),
            pytest.param(
                FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8),
                id="FP8_Block_MxFp8",
            ),
            pytest.param(FP8PerTensorMoe(), id="FP8_Tensor"),
            pytest.param(
                FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4), id="NvFP4xNvFP4"
            ),
            pytest.param(
                FP4Moe(quant_mode=QuantMode.FP4_MXFP4_MXFP8), id="MxFP4xMxFP8"
            ),
            pytest.param(FP4Moe(quant_mode=QuantMode.FP4_MXFP4_Bf16), id="MxFP4xBf16"),
            pytest.param(MxInt4BlockScaleMoe(), id="MxInt4xBf16"),
        ],
        "routing_config": [
            pytest.param(
                {
                    "num_experts": 128,
                    "top_k": 8,
                    "padding": 8,
                    "n_groups": None,
                    "top_k_groups": None,
                    "routed_scaling": 2.5,
                    "has_routing_bias": True,
                    "routing_method_type": RoutingMethodType.LogitBiasSigmoidRenorm,
                    "compatible_moe_impls": [
                        FP8PerTensorMoe,
                        FP8BlockScaleMoe,
                        FP4Moe,
                        BF16Moe,
                        MxInt4BlockScaleMoe,
                    ],
                    "compatible_intermediate_size": [768],
                    "enable_autotune": True,
                },
                id="LogitBiasSigmoidRenorm_128e_top8",
            ),
            pytest.param(
                {
                    "num_experts": 128,
                    "top_k": 6,
                    "padding": 8,
                    "n_groups": None,
                    "top_k_groups": None,
                    "routed_scaling": 2.5,
                    "has_routing_bias": True,
                    "routing_method_type": RoutingMethodType.LogitBiasSigmoid,
                    "compatible_moe_impls": [
                        FP8PerTensorMoe,
                        FP8BlockScaleMoe,
                        FP4Moe,
                        BF16Moe,
                        MxInt4BlockScaleMoe,
                    ],
                    "compatible_intermediate_size": [768],
                    "enable_autotune": True,
                },
                id="LogitBiasSigmoid_128e_top6",
            ),
        ],
        "weight_processing": [
            pytest.param(
                {
                    "use_shuffled_weight": True,
                    "layout": WeightLayout.MajorK,
                    "compatible_moe_impls": [FP4Moe, FP8PerTensorMoe, FP8BlockScaleMoe],
                    "compatible_gemm_backends": [MoeGemmBackend.TRTLLM],
                },
                id="Shuffled_MajorK",
            ),
            pytest.param(
                {
                    "use_shuffled_weight": True,
                    "layout": WeightLayout.BlockMajorK,
                    "compatible_moe_impls": [
                        FP8BlockScaleMoe,
                        BF16Moe,
                        MxInt4BlockScaleMoe,
                    ],
                    "compatible_gemm_backends": [
                        MoeGemmBackend.TRTLLM,
                        MoeGemmBackend.PRIMS_TS,
                    ],
                },
                id="Shuffled_BlockMajorK",
            ),
        ],
        "activation_type": [pytest.param(ActivationType.Swiglu, id="Swiglu")],
    },
)
def test_logit_bias_sigmoid_routing(
    num_tokens,
    hidden_size,
    intermediate_size,
    moe_impl,
    routing_config,
    weight_processing,
    activation_type,
    moe_gemm_backend,
    cache_permute_indices,
):
    """Test logit-space bias routing (bias added to the logits for selection only),
    with and without renormalization, across the quantization formats."""
    run_moe_test(
        num_tokens,
        hidden_size,
        intermediate_size,
        moe_impl,
        routing_config,
        weight_processing,
        activation_type,
        cache_permute_indices,
        moe_gemm_backend=moe_gemm_backend,
    )


# Test: DeepSeekV3 routing
# Shape fan-out kept minimal: intermediate values form a hitting set of every
# routing config's compatible_intermediate_size (so each config still runs), and
# token counts are the boundary pair. Shape breadth lives in
# tests/moe/test_unified_moe_fuzz.py; the impl x routing x layout matrix is the
# coverage this grid exists for.
@moe_parametrize(
    {
        "num_tokens": [8, 3072],
        "hidden_size": [1024],
        "intermediate_size": [2688, 2048, 1024, 512],
        "moe_impl": [
            pytest.param(FP8PerTensorMoe(), id="FP8_PerTensor"),
            pytest.param(
                FP8BlockScaleMoe(
                    fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_DEEPSEEK
                ),
                id="FP8_Block_DeepSeek",
            ),
            pytest.param(
                FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8),
                id="FP8_Block_MxFp8",
            ),
            pytest.param(
                FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4), id="NvFP4xNvFP4"
            ),
            pytest.param(
                FP4Moe(quant_mode=QuantMode.FP4_MXFP4_MXFP8), id="MxFP4xMxFP8"
            ),
            pytest.param(FP4Moe(quant_mode=QuantMode.FP4_MXFP4_Bf16), id="MxFP4xBf16"),
            pytest.param(MxInt4BlockScaleMoe(), id="MxInt4xBf16"),
            pytest.param(BF16Moe(), id="Bf16xBf16"),
        ],
        "routing_config": [
            pytest.param(
                {
                    "num_experts": 512,
                    "top_k": 22,
                    "padding": 8,
                    "n_groups": 1,
                    "top_k_groups": 1,
                    "routed_scaling": 2.5,
                    "has_routing_bias": True,
                    "routing_method_type": RoutingMethodType.DeepSeekV3,
                    "compatible_moe_impls": [BF16Moe, FP8PerTensorMoe, FP4Moe],
                    "compatible_intermediate_size": [2688],
                    "compatible_activation_types": [ActivationType.Relu2],
                    "enable_autotune": True,
                },
                id="nemotron_3_super",
            ),
            # Routing-shape variety (kimi_k2 384/8, DSLite 72/6, GLM4_MoE 160/8 —
            # all n_groups=1) moved to tests/moe/test_trtllm_gen_routing.py::
            # test_deepseekv3_routing; multiplying those configs against the full
            # quant x layout x activation grid added no GEMM coverage beyond the
            # DSv3 and nemotron_3_super representatives kept here. See
            # docs/design_docs/moe_routing_test_decomposition.md.
            pytest.param(
                {
                    "num_experts": 256,
                    "top_k": 8,
                    "padding": 8,
                    "n_groups": 8,
                    "top_k_groups": 4,
                    "routed_scaling": 2.5,
                    "has_routing_bias": True,
                    "routing_method_type": RoutingMethodType.DeepSeekV3,
                    "compatible_moe_impls": [
                        FP4Moe,
                        FP8BlockScaleMoe,
                        MxInt4BlockScaleMoe,
                        BF16Moe,
                    ],
                    "compatible_intermediate_size": [512, 1024, 2048],
                    "compatible_activation_types": [
                        ActivationType.Swiglu,
                        ActivationType.Geglu,
                    ],
                    "enable_autotune": True,
                },
                id="DSv3",
            ),
            pytest.param(
                {
                    "num_experts": 256,
                    "top_k": 8,
                    "padding": 8,
                    "n_groups": 8,
                    "top_k_groups": 4,
                    "routed_scaling": 2.5,
                    "has_routing_bias": True,
                    "routing_method_type": RoutingMethodType.DeepSeekV3,
                    "compatible_moe_impls": [
                        FP4Moe,
                        FP8BlockScaleMoe,
                        MxInt4BlockScaleMoe,
                        BF16Moe,
                    ],
                    "compatible_intermediate_size": [512, 1024, 2048],
                    "compatible_activation_types": [
                        ActivationType.Swiglu,
                        ActivationType.Geglu,
                    ],
                    "enable_autotune": True,
                    "enable_da_moe": True,
                },
                id="DSv3_DA",
            ),
            pytest.param(
                {
                    "num_experts": 256,
                    "top_k": 8,
                    "padding": 8,
                    "n_groups": 8,
                    "top_k_groups": 4,
                    "routed_scaling": 2.5,
                    "has_routing_bias": True,
                    "routing_method_type": RoutingMethodType.DeepSeekV3,
                    "num_fused_shared_experts": 1,
                    "compatible_moe_impls": [FP4Moe, FP8BlockScaleMoe],
                    "compatible_intermediate_size": [512],
                    "compatible_activation_types": [ActivationType.Swiglu],
                    "enable_autotune": False,
                },
                id="DSv3_fused_shared_1",
            ),
            pytest.param(
                {
                    "num_experts": 256,
                    "top_k": 8,
                    "padding": 8,
                    "n_groups": 8,
                    "top_k_groups": 4,
                    "routed_scaling": 2.5,
                    "has_routing_bias": True,
                    "routing_method_type": RoutingMethodType.DeepSeekV3,
                    "num_fused_shared_experts": 2,
                    "compatible_moe_impls": [FP4Moe, FP8BlockScaleMoe],
                    "compatible_intermediate_size": [512],
                    "compatible_activation_types": [ActivationType.Swiglu],
                    "enable_autotune": False,
                },
                id="DSv3_fused_shared_2",
            ),
        ],
        "weight_processing": [
            pytest.param(
                {
                    "use_shuffled_weight": False,
                    "layout": WeightLayout.MajorK,
                    "compatible_moe_impls": [FP8BlockScaleMoe],
                },
                id="NoShuffle_MajorK",
            ),
            pytest.param(
                {
                    "use_shuffled_weight": True,
                    "layout": WeightLayout.MajorK,
                    "compatible_moe_impls": [FP4Moe, FP8PerTensorMoe, FP8BlockScaleMoe],
                    "compatible_gemm_backends": [MoeGemmBackend.TRTLLM],
                },
                id="Shuffled_MajorK",
            ),
            pytest.param(
                {
                    "use_shuffled_weight": True,
                    "layout": WeightLayout.BlockMajorK,
                    "compatible_moe_impls": [
                        FP8BlockScaleMoe,
                        MxInt4BlockScaleMoe,
                        BF16Moe,
                    ],
                    "compatible_gemm_backends": [
                        MoeGemmBackend.TRTLLM,
                        MoeGemmBackend.PRIMS_TS,
                    ],
                },
                id="Shuffled_BlockMajorK",
            ),
        ],
        "activation_type,alpha_value,beta_value,clamp_value": [
            pytest.param(ActivationType.Swiglu, None, None, None, id="Swiglu"),
            pytest.param(ActivationType.Geglu, None, None, None, id="Geglu"),
            pytest.param(ActivationType.Relu2, None, None, None, id="Relu2"),
            pytest.param(
                ActivationType.Situ,
                None,
                None,
                None,
                id="Situ_Defaults",
            ),
            pytest.param(
                ActivationType.Situ,
                4.0,
                25.0,
                None,
                id="Situ_kimi-k3",
            ),
        ],
        "routing_logits_dtype": [
            pytest.param(torch.float32, id="FP32_logits"),
        ],
    },
    regular=one_intermediate_size(1024),
    pairwise=_KERNEL_KEYS_OA,
)
def test_deepseekv3_routing(
    num_tokens,
    hidden_size,
    intermediate_size,
    moe_impl,
    routing_config,
    weight_processing,
    activation_type,
    alpha_value,
    beta_value,
    clamp_value,
    routing_logits_dtype,
    moe_gemm_backend,
    cache_permute_indices,
    monkeypatch,
):
    """Test DeepSeekV3 routing configurations against independent references."""
    uses_oa = (
        activation_type == ActivationType.Situ
        or alpha_value is not None
        or beta_value is not None
        or clamp_value is not None
    )
    if uses_oa and moe_gemm_backend != MoeGemmBackend.TRTLLM:
        pytest.skip(
            "Situ/OA activation params are covered for MoeGemmBackend.TRTLLM; "
            f"{moe_gemm_backend} does not yet advertise the same combo"
        )
    enable_da_moe = routing_config.get("enable_da_moe", False)
    monkeypatch.setenv("FLASHINFER_DIST_AWARE_AUTOTUNE", "1" if enable_da_moe else "0")
    if enable_da_moe:
        monkeypatch.setenv("FLASHINFER_DA_DISTRIBUTIONS", "uniform,ddist:1.1")
        monkeypatch.setenv("FLASHINFER_DA_BASELINE_GUARD", "0")
    num_experts = routing_config["num_experts"]
    gemm1_alpha = (
        None
        if alpha_value is None
        else torch.full((num_experts,), alpha_value, device="cuda", dtype=torch.float32)
    )
    gemm1_beta = (
        None
        if beta_value is None
        else torch.full((num_experts,), beta_value, device="cuda", dtype=torch.float32)
    )
    gemm1_clamp_limit = (
        None
        if clamp_value is None
        else torch.full((num_experts,), clamp_value, device="cuda", dtype=torch.float32)
    )
    run_moe_test(
        num_tokens,
        hidden_size,
        intermediate_size,
        moe_impl,
        routing_config,
        weight_processing,
        activation_type,
        cache_permute_indices,
        routing_logits_dtype,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        moe_gemm_backend=moe_gemm_backend,
    )


# Test: TopK routing
@moe_parametrize(
    {
        "num_tokens": [8, 128],
        "hidden_size": [1024],
        "intermediate_size": [384, 512, 768, 1024],
        "moe_impl": [
            pytest.param(
                FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4), id="NvFP4xNvFP4"
            ),
            pytest.param(
                FP4Moe(quant_mode=QuantMode.FP4_MXFP4_MXFP8), id="MxFP4xMxFP8"
            ),
        ],
        "routing_config": [
            pytest.param(
                {
                    "num_experts": 16,
                    "top_k": 2,
                    "padding": 8,
                    "n_groups": None,
                    "top_k_groups": None,
                    "routed_scaling": None,
                    "has_routing_bias": False,
                    "routing_method_type": RoutingMethodType.TopK,
                    "compatible_moe_impls": [FP4Moe],
                    "compatible_intermediate_size": [512, 768, 1024],
                    "enable_autotune": True,
                },
                id="TopK",
            ),
            pytest.param(
                {
                    "num_experts": 16,
                    "top_k": 2,
                    "padding": 8,
                    "n_groups": None,
                    "top_k_groups": None,
                    "routed_scaling": None,
                    "has_routing_bias": False,
                    "routing_method_type": RoutingMethodType.TopK,
                    "compatible_moe_impls": [FP4Moe],
                    "compatible_intermediate_size": [512, 768, 1024],
                    "enable_autotune": True,
                    "enable_da_moe": True,
                },
                id="TopK_DA",
            ),
        ],
        "weight_processing": [
            pytest.param(
                {
                    "use_shuffled_weight": True,
                    "layout": WeightLayout.MajorK,
                    "compatible_moe_impls": [FP4Moe, FP8PerTensorMoe, FP8BlockScaleMoe],
                    "compatible_gemm_backends": [MoeGemmBackend.TRTLLM],
                },
                id="Shuffled_MajorK",
            ),
        ],
        "activation_type,alpha_value,beta_value,clamp_value": [
            pytest.param(ActivationType.Swiglu, None, None, None, id="Swiglu"),
            pytest.param(ActivationType.Geglu, None, None, None, id="Geglu"),
            pytest.param(
                ActivationType.Situ,
                None,
                None,
                None,
                id="Situ_Defaults",
            ),
            pytest.param(
                ActivationType.Situ,
                4.0,
                25.0,
                None,
                id="Situ_kimi-k3",
            ),
        ],
        "routing_logits_dtype": [
            pytest.param(torch.float32, id="FP32_logits"),
            pytest.param(torch.bfloat16, id="BF16_logits"),
        ],
    },
    regular=one_intermediate_size(768),
    pairwise=_KERNEL_KEYS_OA,
)
def test_topk_routing(
    num_tokens,
    hidden_size,
    intermediate_size,
    moe_impl,
    routing_config,
    weight_processing,
    activation_type,
    alpha_value,
    beta_value,
    clamp_value,
    routing_logits_dtype,
    moe_gemm_backend,
    cache_permute_indices,
    monkeypatch,
):
    """Test TopK routing configurations against independent references."""
    uses_oa = (
        activation_type == ActivationType.Situ
        or alpha_value is not None
        or beta_value is not None
        or clamp_value is not None
    )
    if uses_oa and moe_gemm_backend != MoeGemmBackend.TRTLLM:
        pytest.skip(
            "Situ/OA activation params are covered for MoeGemmBackend.TRTLLM; "
            f"{moe_gemm_backend} does not yet advertise the same combo"
        )
    enable_da_moe = routing_config.get("enable_da_moe", False)
    monkeypatch.setenv("FLASHINFER_DIST_AWARE_AUTOTUNE", "1" if enable_da_moe else "0")
    if enable_da_moe:
        monkeypatch.setenv("FLASHINFER_DA_DISTRIBUTIONS", "uniform,ddist:1.1")
        monkeypatch.setenv("FLASHINFER_DA_BASELINE_GUARD", "0")
    num_experts = routing_config["num_experts"]
    gemm1_alpha = (
        None
        if alpha_value is None
        else torch.full((num_experts,), alpha_value, device="cuda", dtype=torch.float32)
    )
    gemm1_beta = (
        None
        if beta_value is None
        else torch.full((num_experts,), beta_value, device="cuda", dtype=torch.float32)
    )
    gemm1_clamp_limit = (
        None
        if clamp_value is None
        else torch.full((num_experts,), clamp_value, device="cuda", dtype=torch.float32)
    )
    run_moe_test(
        num_tokens,
        hidden_size,
        intermediate_size,
        moe_impl,
        routing_config,
        weight_processing,
        activation_type,
        cache_permute_indices,
        routing_logits_dtype,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        moe_gemm_backend=moe_gemm_backend,
    )


# Test: Llama4 routing
@moe_parametrize(
    {
        "num_tokens": [8, 768, 3072],
        "hidden_size": [1024],
        "intermediate_size": [1024, 2048],
        "moe_impl": [
            pytest.param(FP8PerTensorMoe(), id="FP8_Tensor"),
            pytest.param(FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4), id="FP4_MoE"),
        ],
        "routing_config": [
            pytest.param(
                {
                    "num_experts": 128,
                    "top_k": 1,
                    "padding": 8,
                    "n_groups": 0,
                    "top_k_groups": 0,
                    "routed_scaling": 2.5,
                    "has_routing_bias": True,
                    "routing_method_type": RoutingMethodType.Llama4,
                    "compatible_moe_impls": [FP4Moe, FP8PerTensorMoe],
                    "compatible_intermediate_size": [1024, 2048],
                    "enable_autotune": True,
                },
                id="Llama4",
            ),
        ],
        "weight_processing": [
            pytest.param(
                {
                    "use_shuffled_weight": True,
                    "layout": WeightLayout.MajorK,
                    "compatible_moe_impls": [FP4Moe, FP8PerTensorMoe],
                    "compatible_gemm_backends": [MoeGemmBackend.TRTLLM],
                },
                id="Shuffled_MajorK",
            ),
        ],
        "activation_type": [
            pytest.param(ActivationType.Swiglu, id="Swiglu"),
        ],
        "routing_logits_dtype": [
            pytest.param(torch.bfloat16, id="BF16_logits"),
        ],
    },
    regular=lambda kw: kw["num_tokens"] != 768 and kw["intermediate_size"] == 1024,
)
def test_llama4_routing(
    num_tokens,
    hidden_size,
    intermediate_size,
    moe_impl,
    routing_config,
    weight_processing,
    activation_type,
    routing_logits_dtype,
    moe_gemm_backend,
    cache_permute_indices,
):
    """Test Llama4 routing configuration with FP8 per-tensor."""
    run_moe_test(
        num_tokens,
        hidden_size,
        intermediate_size,
        moe_impl,
        routing_config,
        weight_processing,
        activation_type,
        cache_permute_indices,
        routing_logits_dtype,
        moe_gemm_backend=moe_gemm_backend,
    )


@moe_parametrize(
    {
        "num_tokens": [32, 768, 3072],
        "hidden_size": [1024],
        # Swiglu skips intermediate_size > 1024.
        "intermediate_size": [1024, 768, 512],
        "bias": ["gemm2", "gemm1", "gemm1_and_gemm2"],
    },
    pairwise=True,
)
def test_mxfp4_moe_gemm_bias(
    num_tokens, hidden_size, intermediate_size, bias, cache_permute_indices
):
    """Test MXFP4 MoE with GEMM bias support."""
    # TODO NVFP4 is currently broken
    num_experts = 8
    top_k = 2
    device = "cuda"

    gemm1_bias = None
    gemm2_bias = None
    if "gemm1" in bias:
        gemm1_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=device, dtype=torch.float32
        )
    if "gemm2" in bias:
        gemm2_bias = torch.randn(
            (num_experts, hidden_size), device=device, dtype=torch.float32
        )

    run_moe_test(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        moe_impl=FP4Moe(quant_mode=QuantMode.FP4_MXFP4_MXFP8),
        routing_config={
            "num_experts": num_experts,
            "top_k": top_k,
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": None,
            "has_routing_bias": False,
            "routing_method_type": RoutingMethodType.Renormalize,
            "compatible_moe_impls": [FP4Moe],
            "compatible_intermediate_size": [512, 768, 1024, 2048],
            "enable_autotune": True,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP4Moe, FP8PerTensorMoe, FP8BlockScaleMoe],
        },
        activation_type=ActivationType.Swiglu,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.bfloat16,
        gemm1_bias=gemm1_bias,
        gemm2_bias=gemm2_bias,
    )


@pytest.mark.parametrize("bias", ["gemm2", "gemm1", "gemm1_and_gemm2"])
@pytest.mark.parametrize(
    "moe_impl",
    [
        pytest.param(FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4), id="NvFP4xNvFP4"),
        pytest.param(FP4Moe(quant_mode=QuantMode.FP4_MXFP4_MXFP8), id="MxFP4xMxFP8"),
        pytest.param(FP4Moe(quant_mode=QuantMode.FP4_MXFP4_Bf16), id="MxFP4xBF16"),
    ],
)
def test_fp4_moe_gemm_bias_prims_ts(bias, moe_impl, cache_permute_indices):
    """Test FP4-family Prims-TS MoE with FC1 and FC2 GEMM bias."""
    num_tokens = 32
    hidden_size = 1024
    intermediate_size = 512
    num_experts = 8
    top_k = 2
    device = "cuda"

    gemm1_bias = None
    gemm2_bias = None
    if "gemm1" in bias:
        gemm1_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=device, dtype=torch.float32
        )
    if "gemm2" in bias:
        gemm2_bias = torch.randn(
            (num_experts, hidden_size), device=device, dtype=torch.float32
        )

    run_moe_test(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        moe_impl=moe_impl,
        routing_config={
            "num_experts": num_experts,
            "top_k": top_k,
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": None,
            "has_routing_bias": False,
            "routing_method_type": RoutingMethodType.Renormalize,
            "compatible_moe_impls": [FP4Moe],
            "compatible_intermediate_size": [intermediate_size],
            "enable_autotune": False,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP4Moe],
            "compatible_gemm_backends": [MoeGemmBackend.PRIMS_TS],
        },
        activation_type=ActivationType.Swiglu,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.bfloat16,
        moe_gemm_backend=MoeGemmBackend.PRIMS_TS,
        gemm1_bias=gemm1_bias,
        gemm2_bias=gemm2_bias,
    )


@pytest.mark.parametrize("hidden_size", [768])
def test_mxfp4_mxfp8_prims_ts_unpadded_scale_row(hidden_size, cache_permute_indices):
    """Compact MXFP8 activation scales whose row (hidden_size // 32) is not a
    multiple of 16 bytes go through the flat Prims-TS op correctly."""
    intermediate_size = 512
    run_moe_test(
        num_tokens=32,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        moe_impl=FP4Moe(quant_mode=QuantMode.FP4_MXFP4_MXFP8),
        routing_config={
            "num_experts": 8,
            "top_k": 2,
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": None,
            "has_routing_bias": False,
            "routing_method_type": RoutingMethodType.Renormalize,
            "compatible_moe_impls": [FP4Moe],
            "compatible_intermediate_size": [intermediate_size],
            "enable_autotune": False,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP4Moe],
            "compatible_gemm_backends": [MoeGemmBackend.PRIMS_TS],
        },
        activation_type=ActivationType.Swiglu,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.bfloat16,
        moe_gemm_backend=MoeGemmBackend.PRIMS_TS,
    )


def test_mxfp4_mxfp8_kimi_k3_situ_reference(moe_gemm_backend, cache_permute_indices):
    """Kimi K3 SiTU matches the dequantized reference on both backends."""
    num_tokens = 32
    hidden_size = 1024
    intermediate_size = 512
    num_experts = 8
    top_k = 2
    device = torch.device("cuda")

    run_moe_test(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        moe_impl=FP4Moe(quant_mode=QuantMode.FP4_MXFP4_MXFP8),
        routing_config={
            "num_experts": num_experts,
            "top_k": top_k,
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": None,
            "has_routing_bias": False,
            "routing_method_type": RoutingMethodType.Renormalize,
            "compatible_moe_impls": [FP4Moe],
            "compatible_intermediate_size": [intermediate_size],
            "compatible_activation_types": [ActivationType.Situ],
            "enable_autotune": False,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP4Moe],
            "compatible_gemm_backends": [
                MoeGemmBackend.TRTLLM,
                MoeGemmBackend.PRIMS_TS,
            ],
        },
        activation_type=ActivationType.Situ,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.bfloat16,
        gemm1_alpha=torch.full((num_experts,), 4.0, device=device, dtype=torch.float32),
        gemm1_beta=torch.full((num_experts,), 25.0, device=device, dtype=torch.float32),
        moe_gemm_backend=moe_gemm_backend,
    )


def test_fp4_prims_ts_routed_modes_match_logits(cache_permute_indices):
    """Packed and unpacked Prims-TS routed inputs match the logits path."""
    from flashinfer.autotuner import autotune
    from flashinfer.prims_ts.utils import is_prims_ts_available
    from flashinfer.utils import device_support_pdl

    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("These tests require Prims-TS FP4 MoE on SM100, SM103, or SM107.")
    if not is_prims_ts_available():
        pytest.skip("Prims-TS dependencies are unavailable")

    torch.manual_seed(0)
    device = torch.device("cuda:0")
    num_tokens = 32
    hidden_size = 1024
    intermediate_size = 512
    num_experts = 8
    top_k = 2
    padding = 8
    activation_type = ActivationType.Swiglu

    moe_impl = FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4)
    moe_impl._cache_permute_indices = cache_permute_indices
    hidden_states = 2 * torch.randn(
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
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=static_data["gemm2_weights_fp4_shuffled"],
        gemm2_weights_scale=static_data["gemm2_scales_fp4_shuffled"],
        gemm2_bias=None,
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


def test_bf16_prims_ts_identity_activation(cache_permute_indices):
    """Smoke-test non-gated Identity activation through the Prims-TS MoE path."""
    num_tokens = 32
    hidden_size = 1024
    intermediate_size = 512
    num_experts = 8
    top_k = 2

    run_moe_test(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        moe_impl=BF16Moe(),
        routing_config={
            "num_experts": num_experts,
            "top_k": top_k,
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": None,
            "has_routing_bias": False,
            "routing_method_type": RoutingMethodType.Renormalize,
            "compatible_moe_impls": [BF16Moe],
            "compatible_intermediate_size": [intermediate_size],
            "enable_autotune": False,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [BF16Moe],
            "compatible_gemm_backends": [MoeGemmBackend.PRIMS_TS],
        },
        activation_type=ActivationType.Identity,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.bfloat16,
        moe_gemm_backend=MoeGemmBackend.PRIMS_TS,
    )


@pytest.mark.parametrize("entry", ["logits", "routed"])
def test_bf16_prims_ts_rejects_noncontiguous_hidden_states(entry):
    """A row-strided hidden_states view must be rejected, not read as packed rows."""
    from flashinfer.fused_moe import prims_ts_bf16_moe, prims_ts_bf16_routed_moe
    from flashinfer.prims_ts.utils import is_prims_ts_available

    if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)):
        pytest.skip("Prims-TS BF16 MoE requires SM100 or SM103")
    if not is_prims_ts_available():
        pytest.skip("Prims-TS dependencies are unavailable")

    torch.manual_seed(0)
    device = torch.device("cuda")
    num_tokens, hidden_size, intermediate_size = 64, 1024, 512
    num_experts, top_k = 8, 2
    gemm1_weights = 0.05 * torch.randn(
        num_experts, 2 * intermediate_size, hidden_size, device=device
    ).to(torch.bfloat16)
    gemm2_weights = 0.05 * torch.randn(
        num_experts, hidden_size, intermediate_size, device=device
    ).to(torch.bfloat16)
    routing_logits = torch.randn(num_tokens, num_experts, device=device)
    topk_logits, topk_indices = routing_logits.topk(top_k, dim=-1)
    packed_topk_ids = pack_topk_for_routed_moe(
        topk_indices, torch.softmax(topk_logits, dim=-1)
    )

    def run(hidden_states):
        common = dict(
            gemm1_weights=gemm1_weights,
            gemm2_weights=gemm2_weights,
            num_experts=num_experts,
            top_k=top_k,
            n_group=None,
            topk_group=None,
            intermediate_size=intermediate_size,
            local_expert_offset=0,
            local_num_experts=num_experts,
            routing_method_type=RoutingMethodType.Renormalize,
            use_shuffled_weight=True,
            weight_layout=WeightLayout.MajorK,
        )
        if entry == "logits":
            return prims_ts_bf16_moe(
                routing_logits, None, hidden_states=hidden_states, **common
            )
        return prims_ts_bf16_routed_moe(
            packed_topk_ids, hidden_states=hidden_states, **common
        )

    # x[:, :H] of a [T, 2H] buffer: row stride is 2H, not H.
    wide = torch.randn(num_tokens, 2 * hidden_size, device=device).to(torch.bfloat16)
    hidden_states = wide[:, :hidden_size]
    assert not hidden_states.is_contiguous()

    run(hidden_states.contiguous())
    with pytest.raises(ValueError, match="hidden_states must be contiguous"):
        run(hidden_states)


def _strided_view(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor``'s values as a non-contiguous view: the leading columns of a buffer
    one column wider, or for a 1-D tensor column 0 of an ``[n, 2]`` table. The rest
    of the buffer is zero, so a read at the compact pitch sees other values."""
    if tensor.ndim == 1:
        wider = tensor.new_zeros(tensor.shape[0], 2)
        wider[:, 0] = tensor
        return wider[:, 0]
    width = tensor.shape[-1]
    wider = tensor.new_zeros(*tensor.shape[:-1], width + 1)
    wider[..., :width] = tensor
    return wider[..., :width]


def _trtllm_gen_moe_case(entry: str, name: str):
    """Valid inputs of one TRTLLM-Gen MoE entry (T 16, H 1024, I 512, E 8, top_k 2),
    keyed by argument name, and a function that runs the entry on such inputs."""
    from flashinfer.fused_moe import (
        trtllm_fp8_per_channel_scale_moe,
        trtllm_fp8_per_channel_scale_routed_moe,
        trtllm_fp8_per_tensor_scale_moe,
        trtllm_fp8_per_tensor_scale_routed_moe,
        trtllm_mxint4_block_scale_moe,
        trtllm_mxint4_block_scale_routed_moe,
    )

    if get_compute_capability(torch.device("cuda"))[0] != 10:
        pytest.skip("TRTLLM-Gen MoE requires SM100-family GPUs.")
    torch.manual_seed(0)
    T, H, I, E, K = 16, 1024, 512, 8, 2
    family, _, routed = entry.partition("_routed")
    routed = entry != family

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda") * scale

    def uniform(*shape, low, high):
        return torch.rand(*shape, device="cuda") * (high - low) + low

    def fp8(*shape):
        return randn(*shape, scale=0.5).to(torch.float8_e4m3fn)

    def block_major_k(weights):  # [E, M, K] -> [E, K / 128, M, 128]
        e, m, k = weights.shape
        return weights.reshape(e, m, k // 128, 128).transpose(1, 2).contiguous()

    logits = randn(T, E)
    top_values, top_ids = torch.topk(logits, K, dim=-1)
    t = {}
    if routed:
        ids = top_ids.to(torch.int32)
        weights = torch.softmax(top_values, dim=-1).bfloat16()
        if family in ("fp8_per_channel", "mxint4"):
            # These routed entries take only the packed (id << 16) | bf16 weight form.
            t["topk_ids"] = (ids << 16) | (
                weights.view(torch.int16).to(torch.int32) & 0xFFFF
            )
        else:
            t["topk_ids"], t["topk_weights"] = ids, weights
    else:
        t["routing_logits"] = logits
    # Renormalize does not read routing_bias; LogitBiasSigmoidRenorm does.
    with_bias = name == "routing_bias"
    if with_bias:
        t["routing_bias"] = randn(E)
    if name == "gemm1_lora_delta":
        t["gemm1_lora_delta"] = randn(T, K, 2 * I, scale=0.1).bfloat16()
    common = dict(
        num_experts=E,
        top_k=K,
        n_group=None,
        topk_group=None,
        intermediate_size=I,
        local_expert_offset=0,
        local_num_experts=E,
        routed_scaling_factor=1.0 if with_bias else None,
        routing_method_type=(
            RoutingMethodType.LogitBiasSigmoidRenorm
            if with_bias
            else RoutingMethodType.Renormalize
        ).value,
    )

    def routing(t):
        if routed and "topk_weights" in t:
            return dict(topk_ids=(t["topk_ids"], t["topk_weights"]))
        if routed:
            return dict(topk_ids=t["topk_ids"])
        return dict(routing_logits=t["routing_logits"])

    if family == "prims_ts_bf16":
        # Prims-TS runs its routing through the same launcher checks.
        from flashinfer.fused_moe import prims_ts_bf16_moe
        from flashinfer.prims_ts.utils import is_prims_ts_available

        if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)):
            pytest.skip("Prims-TS BF16 MoE requires SM100 or SM103")
        if not is_prims_ts_available():
            pytest.skip("Prims-TS dependencies are unavailable")
        t["hidden_states"] = randn(T, H).bfloat16()
        t["gemm1_weights"] = randn(E, 2 * I, H, scale=0.05).bfloat16()
        t["gemm2_weights"] = randn(E, H, I, scale=0.05).bfloat16()
        names = ("hidden_states", "gemm1_weights", "gemm2_weights")
        return t, lambda t: prims_ts_bf16_moe(
            **routing(t),
            routing_bias=t.get("routing_bias"),
            **{n: t[n] for n in names},
            **common,
            weight_layout=WeightLayout.MajorK,
        )
    if family == "bf16":
        t["hidden_states"] = randn(T, H).bfloat16()
        t["gemm1_weights"] = block_major_k(randn(E, 2 * I, H, scale=0.05).bfloat16())
        t["gemm2_weights"] = block_major_k(randn(E, H, I, scale=0.05).bfloat16())
        names = ("hidden_states", "gemm1_weights", "gemm2_weights")
        if routed:
            return t, lambda t: trtllm_bf16_routed_moe(
                **routing(t),
                **{n: t[n] for n in names},
                gemm1_lora_delta=t.get("gemm1_lora_delta"),
                **common,
            )
        return t, lambda t: trtllm_bf16_moe(
            **routing(t),
            routing_bias=t.get("routing_bias"),
            **{n: t[n] for n in names},
            **common,
        )
    if family == "fp8_per_tensor":
        t["hidden_states"] = fp8(T, H)
        t["gemm1_weights"] = fp8(E, 2 * I, H)
        t["gemm2_weights"] = fp8(E, H, I)
        t["output1_scales_scalar"] = uniform(E, low=0.01, high=0.03)
        t["output1_scales_gate_scalar"] = uniform(E, low=0.01, high=0.03)
        t["output2_scales_scalar"] = uniform(E, low=0.01, high=0.03)
        fn = (
            trtllm_fp8_per_tensor_scale_routed_moe
            if routed
            else trtllm_fp8_per_tensor_scale_moe
        )
        names = (
            "hidden_states",
            "gemm1_weights",
            "output1_scales_scalar",
            "output1_scales_gate_scalar",
            "gemm2_weights",
            "output2_scales_scalar",
        )
        return t, lambda t: fn(
            **routing(t),
            routing_bias=t.get("routing_bias"),
            **{n: t[n] for n in names},
            **common,
            use_routing_scales_on_input=False,
        )
    if family == "fp8_per_channel":
        t["hidden_states"] = fp8(T, H)
        t["hidden_states_scale"] = uniform(T, 1, low=0.5, high=1.0)
        t["gemm1_weights"] = fp8(E, 2 * I, H)
        t["gemm1_per_channel_weight_scale"] = uniform(E, 2 * I, low=0.01, high=0.03)
        t["gemm2_weights"] = fp8(E, H, I)
        t["gemm2_per_channel_weight_scale"] = uniform(E, H, low=0.01, high=0.03)
        ones = torch.ones(E, device="cuda")
        fn = (
            trtllm_fp8_per_channel_scale_routed_moe
            if routed
            else trtllm_fp8_per_channel_scale_moe
        )
        names = (
            "hidden_states",
            "hidden_states_scale",
            "gemm1_weights",
            "gemm1_per_channel_weight_scale",
            "gemm2_weights",
            "gemm2_per_channel_weight_scale",
        )
        return t, lambda t: fn(
            **routing(t),
            routing_bias=t.get("routing_bias"),
            **{n: t[n] for n in names},
            output1_scale_scalar=ones,
            output1_scale_gate_scalar=ones,
            output2_scale_scalar=ones,
            **common,
            use_routing_scales_on_input=False,
        )
    if family in ("fp8_deepseek", "fp8_mxfp8"):
        mxfp8 = family == "fp8_mxfp8"
        t["hidden_states"] = fp8(T, H)
        t["gemm1_weights"] = fp8(E, 2 * I, H)
        t["gemm2_weights"] = fp8(E, H, I)
        if mxfp8:  # UE8M0 exponents, 32-element blocks along K

            def ue8m0(*shape):
                return torch.randint(118, 128, shape, dtype=torch.uint8, device="cuda")

            t["hidden_states_scale"] = ue8m0(T, H // 32)
            t["gemm1_weights_scale"] = ue8m0(E, 2 * I, H // 32)
            t["gemm2_weights_scale"] = ue8m0(E, H, I // 32)
            t["gemm1_bias"] = randn(E, 2 * I, scale=0.1)
            t["gemm2_bias"] = randn(E, H, scale=0.1)
            layout = dict(
                use_shuffled_weight=True,
                weight_layout=WeightLayout.MajorK,
                fp8_quantization_type=Fp8QuantizationType.MxFp8,
            )
        else:  # float32 scales of 128 x 128 blocks, [H / 128, T] for the activations
            t["hidden_states_scale"] = uniform(H // 128, T, low=0.5, high=1.0)
            t["gemm1_weights_scale"] = uniform(
                E, 2 * I // 128, H // 128, low=0.01, high=0.03
            )
            t["gemm2_weights_scale"] = uniform(
                E, H // 128, I // 128, low=0.01, high=0.03
            )
            layout = dict(fp8_quantization_type=Fp8QuantizationType.DeepSeekFp8)
        names = (
            "hidden_states",
            "hidden_states_scale",
            "gemm1_weights",
            "gemm1_weights_scale",
            "gemm2_weights",
            "gemm2_weights_scale",
        )
        if routed:
            return t, lambda t: trtllm_fp8_block_scale_routed_moe(
                **routing(t),
                routing_bias=t.get("routing_bias"),
                **{n: t[n] for n in names},
                gemm1_lora_delta=t.get("gemm1_lora_delta"),
                **common,
                **layout,
            )
        return t, lambda t: trtllm_fp8_block_scale_moe(
            **routing(t),
            routing_bias=t.get("routing_bias"),
            **{n: t[n] for n in names},
            gemm1_bias=t.get("gemm1_bias"),
            gemm2_bias=t.get("gemm2_bias"),
            **common,
            **layout,
        )
    assert family == "mxint4", entry
    t["hidden_states"] = randn(T, H).bfloat16()
    # Two 4-bit weights per byte, BlockMajorK with 128-byte blocks; bf16 scales
    # of 32-element blocks.
    t["gemm1_weights"] = block_major_k(
        torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device="cuda")
    )
    t["gemm1_weights_scale"] = uniform(
        E, 2 * I, H // 32, low=0.005, high=0.01
    ).bfloat16()
    t["gemm2_weights"] = block_major_k(
        torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device="cuda")
    )
    t["gemm2_weights_scale"] = uniform(E, H, I // 32, low=0.005, high=0.01).bfloat16()
    t["gemm1_alpha"] = uniform(E, low=0.5, high=1.5)
    t["gemm1_beta"] = uniform(E, low=0.1, high=0.5)
    t["gemm1_clamp_limit"] = uniform(E, low=1.0, high=2.0)
    names = (
        "hidden_states",
        "gemm1_weights",
        "gemm1_weights_scale",
        "gemm1_alpha",
        "gemm1_beta",
        "gemm1_clamp_limit",
        "gemm2_weights",
        "gemm2_weights_scale",
    )
    if routed:
        return t, lambda t: trtllm_mxint4_block_scale_routed_moe(
            **routing(t),
            **{n: t[n] for n in names},
            gemm1_lora_delta=t.get("gemm1_lora_delta"),
            **common,
        )
    return t, lambda t: trtllm_mxint4_block_scale_moe(
        **routing(t),
        routing_bias=t.get("routing_bias"),
        **{n: t[n] for n in names},
        **common,
    )


_TRTLLM_GEN_MOE_STRIDED_INPUTS = [
    *(
        (entry, name)
        for entry in (
            "bf16",
            "fp8_per_tensor",
            "fp8_per_channel",
            "fp8_deepseek",
            "mxint4",
        )
        for name in (
            "routing_logits",
            "routing_bias",
            "hidden_states",
            "gemm1_weights",
            "gemm2_weights",
        )
    ),
    *(
        (entry, name)
        for entry in ("bf16_routed", "fp8_deepseek_routed")
        for name in ("topk_ids", "topk_weights")
    ),
    ("fp8_per_tensor_routed", "topk_weights"),
    ("fp8_per_channel_routed", "topk_ids"),
    ("mxint4_routed", "topk_ids"),
    ("prims_ts_bf16", "routing_logits"),
    ("prims_ts_bf16", "routing_bias"),
    ("bf16_routed", "gemm1_lora_delta"),
    ("fp8_mxfp8_routed", "gemm1_lora_delta"),
    ("mxint4_routed", "gemm1_lora_delta"),
    ("fp8_per_tensor", "output1_scales_scalar"),
    ("fp8_per_tensor", "output1_scales_gate_scalar"),
    ("fp8_per_tensor", "output2_scales_scalar"),
    ("fp8_per_channel", "gemm1_per_channel_weight_scale"),
    ("fp8_per_channel", "gemm2_per_channel_weight_scale"),
    ("fp8_deepseek", "hidden_states_scale"),
    ("fp8_deepseek", "gemm1_weights_scale"),
    ("fp8_deepseek", "gemm2_weights_scale"),
    ("fp8_mxfp8", "hidden_states_scale"),
    ("fp8_mxfp8", "gemm1_weights_scale"),
    ("fp8_mxfp8", "gemm2_weights_scale"),
    ("fp8_mxfp8", "gemm1_bias"),
    ("fp8_mxfp8", "gemm2_bias"),
    ("mxint4", "gemm1_weights_scale"),
    ("mxint4", "gemm2_weights_scale"),
    ("mxint4", "gemm1_alpha"),
    ("mxint4", "gemm1_beta"),
    ("mxint4", "gemm1_clamp_limit"),
]

# Strided inputs the entry copies into the compact layout instead of refusing: the
# documented [hidden_size // 128, num_tokens] DeepSeek scales are what the transpose
# of per-token-group scales has as a view.
_TRTLLM_GEN_MOE_STRIDED_INPUTS_COPIED = {("fp8_deepseek", "hidden_states_scale")}


@pytest.mark.parametrize("entry,name", _TRTLLM_GEN_MOE_STRIDED_INPUTS)
def test_trtllm_gen_moe_never_misreads_strided_inputs(entry, name):
    """A strided view of an input (the same values at a wider pitch) was read through
    its raw pointer as if it were compact: silently wrong output, no exception. Each
    such input is refused with an error naming it, or read as the compact copy of its
    values is; an input the entry copies into the compact layout must be read so."""
    tensors, run = _trtllm_gen_moe_case(entry, name)

    def output(tensors):
        result = run(tensors)
        result = result[0] if isinstance(result, (list, tuple)) else result
        torch.cuda.synchronize()
        return result

    expected = output(tensors)
    strided = {**tensors, name: _strided_view(tensors[name])}
    assert torch.equal(strided[name], tensors[name])
    assert not strided[name].is_contiguous()
    # The routed launchers name the routing tensors expert_indices / expert_weights.
    launcher_name = {"topk_ids": "expert_indices", "topk_weights": "expert_weights"}
    if (entry, name) in _TRTLLM_GEN_MOE_STRIDED_INPUTS_COPIED:
        # A refusal here is a regression, not an accepted outcome.
        torch.testing.assert_close(output(strided), expected, rtol=0, atol=0)
        return
    try:
        got = output(strided)
    except ValueError as err:
        assert f"{launcher_name.get(name, name)} must be contiguous" in str(err)
        return
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize("num_tokens", [32])
@pytest.mark.parametrize("hidden_size", [1024])
@pytest.mark.parametrize("intermediate_size", [512])
@pytest.mark.parametrize("bias", ["gemm2", "gemm1"])
@pytest.mark.parametrize(
    "moe_impl",
    [
        pytest.param(FP4Moe(quant_mode=QuantMode.FP4_MXFP4_MXFP8), id="MxFP4xMxFP8"),
    ],
)
def test_fp4_moe_gemm_bias_changes_output(
    num_tokens,
    hidden_size,
    intermediate_size,
    bias,
    moe_impl,
    cache_permute_indices,
):
    """Test FP4 MoE GEMM bias support changes the kernel output."""
    num_experts = 8
    top_k = 2
    device = "cuda"
    routing_config = {
        "num_experts": num_experts,
        "top_k": top_k,
        "padding": 8,
        "n_groups": None,
        "top_k_groups": None,
        "routed_scaling": None,
        "has_routing_bias": False,
        "routing_method_type": RoutingMethodType.Renormalize,
        "compatible_moe_impls": [FP4Moe],
        "compatible_intermediate_size": [512, 768, 1024, 2048],
        "enable_autotune": True,
    }
    weight_processing = {
        "use_shuffled_weight": True,
        "layout": WeightLayout.MajorK,
        "compatible_moe_impls": [FP4Moe, FP8PerTensorMoe, FP8BlockScaleMoe],
    }

    gemm1_bias = None
    gemm2_bias = None
    if "gemm1" in bias:
        gemm1_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=device, dtype=torch.float32
        )
    if "gemm2" in bias:
        gemm2_bias = torch.randn(
            (num_experts, hidden_size), device=device, dtype=torch.float32
        )

    _, output_with_bias, _ = run_moe_test(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        moe_impl=moe_impl,
        routing_config=routing_config,
        weight_processing=weight_processing,
        activation_type=ActivationType.Swiglu,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.bfloat16,
        gemm1_bias=gemm1_bias,
        gemm2_bias=gemm2_bias,
    )
    _, output_without_bias, _ = run_moe_test(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        moe_impl=moe_impl,
        routing_config=routing_config,
        weight_processing=weight_processing,
        activation_type=ActivationType.Swiglu,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.bfloat16,
    )

    # Sanity check to ensure the bias is actually changing the output
    # If the weights and activations are too large we might not see a difference which would invalidate the tests
    # Also useful for debugging if the bias is skipped vs incorrect
    assert not torch.allclose(
        output_with_bias, output_without_bias, atol=1e-3, rtol=1e-3
    )


@moe_parametrize(
    {
        "num_tokens": [32, 768, 3072],
        "hidden_size": [1024],
        # Swiglu skips intermediate_size > 1024.
        "intermediate_size": [1024, 768, 512],
        "bias": ["gemm2", "gemm1", "gemm1_and_gemm2"],
        "quant_mode": [
            pytest.param(QuantMode.FP4_MXFP4_MXFP8, id="MxFP4xMxFP8"),
            pytest.param(QuantMode.FP4_NVFP4_NVFP4, id="NvFP4xNvFP4"),
        ],
    },
    pairwise=True,
)
def test_fp4_moe_gemm_bias(
    num_tokens, hidden_size, intermediate_size, bias, quant_mode, cache_permute_indices
):
    """Test FP4 MoE with GEMM bias support."""
    num_experts = 8
    top_k = 2
    device = "cuda"

    gemm1_bias = None
    gemm2_bias = None
    if "gemm1" in bias:
        gemm1_bias = torch.randn(
            (num_experts, 2 * intermediate_size), device=device, dtype=torch.float32
        )
    if "gemm2" in bias:
        gemm2_bias = torch.randn(
            (num_experts, hidden_size), device=device, dtype=torch.float32
        )

    routing_config = {
        "num_experts": num_experts,
        "top_k": top_k,
        "padding": 8,
        "n_groups": None,
        "top_k_groups": None,
        "routed_scaling": None,
        "has_routing_bias": False,
        "routing_method_type": RoutingMethodType.Renormalize,
        "compatible_moe_impls": [FP4Moe],
        "compatible_intermediate_size": [512, 768, 1024, 2048],
        "enable_autotune": True,
    }
    weight_processing = {
        "use_shuffled_weight": True,
        "layout": WeightLayout.MajorK,
        "compatible_moe_impls": [FP4Moe, FP8PerTensorMoe, FP8BlockScaleMoe],
    }
    moe_impl = FP4Moe(quant_mode=quant_mode)

    _, output_with_bias, _ = run_moe_test(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        moe_impl=moe_impl,
        routing_config=routing_config,
        weight_processing=weight_processing,
        activation_type=ActivationType.Swiglu,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.bfloat16,
        gemm1_bias=gemm1_bias,
        gemm2_bias=gemm2_bias,
    )
    _, output_without_bias, _ = run_moe_test(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        moe_impl=moe_impl,
        routing_config=routing_config,
        weight_processing=weight_processing,
        activation_type=ActivationType.Swiglu,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.bfloat16,
    )

    # Sanity check to ensure the bias is actually changing the output
    # If the weights and activations are too large we might not see a difference which would invalidate the tests
    # Also useful for debugging if the bias is skipped vs incorrect
    assert not torch.allclose(
        output_with_bias, output_without_bias, atol=1e-3, rtol=1e-3
    )


@moe_parametrize(
    {
        "num_tokens": [1, 16, 64, 256, 1000, 4000],
        "hidden_size": [512, 1024],
        "intermediate_size": [512, 1024],
        "zero_hidden_states": [
            pytest.param(True, id="ZeroHiddenStates"),
            pytest.param(False, id="RandomHiddenStates"),
        ],
        "routing_config": [
            pytest.param(
                {
                    "num_experts": 32,
                    "top_k": 4,
                    "padding": 8,
                    "n_groups": None,
                    "top_k_groups": None,
                    "routed_scaling": None,
                    "has_routing_bias": False,
                    "routing_method_type": RoutingMethodType.Renormalize,
                    "compatible_moe_impls": [FP8BlockScaleMoe],
                    "compatible_intermediate_size": [512, 1024],
                    "compatible_activation_types": [ActivationType.Relu2],
                    "enable_autotune": False,
                },
                id="E32_K4",
            ),
            pytest.param(
                {
                    "num_experts": 64,
                    "top_k": 8,
                    "padding": 8,
                    "n_groups": None,
                    "top_k_groups": None,
                    "routed_scaling": None,
                    "has_routing_bias": False,
                    "routing_method_type": RoutingMethodType.Renormalize,
                    "compatible_moe_impls": [FP8BlockScaleMoe],
                    "compatible_intermediate_size": [512, 1024],
                    "compatible_activation_types": [ActivationType.Relu2],
                    "enable_autotune": False,
                },
                id="E64_K8",
            ),
        ],
        "weight_processing": [
            pytest.param(
                {
                    "use_shuffled_weight": True,
                    "layout": WeightLayout.MajorK,
                    "compatible_moe_impls": [FP8BlockScaleMoe],
                },
                id="Shuffled_MajorK",
            ),
        ],
    },
    pairwise=True,
)
def test_mxfp8_block_scale_moe_relu2_non_gated(
    num_tokens,
    hidden_size,
    intermediate_size,
    zero_hidden_states,
    routing_config,
    weight_processing,
    cache_permute_indices,
):
    """Test MXFP8 block-scale TRTLLM MoE with non-gated RELU2."""
    run_moe_test(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        moe_impl=FP8BlockScaleMoe(
            fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8
        ),
        routing_config=routing_config,
        weight_processing=weight_processing,
        activation_type=ActivationType.Relu2,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.bfloat16,
        zero_hidden_states=zero_hidden_states,
    )


def test_mxfp8_block_scale_moe_relu2_deepseekv3_topk22(cache_permute_indices):
    """Targeted coverage for MXFP8 non-gated Relu2 with DeepSeekV3 routing top_k=22."""
    run_moe_test(
        num_tokens=128,
        hidden_size=1024,
        intermediate_size=512,
        moe_impl=FP8BlockScaleMoe(
            fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8
        ),
        routing_config={
            # top_k=22 is only supported when num_experts > NumKimiK2Experts (384)
            "num_experts": 512,
            "top_k": 22,
            "padding": 8,
            "n_groups": 1,
            "top_k_groups": 1,
            "routed_scaling": 2.5,
            "has_routing_bias": True,
            "routing_method_type": RoutingMethodType.DeepSeekV3,
            "compatible_moe_impls": [FP8BlockScaleMoe],
            "compatible_intermediate_size": [512],
            "compatible_activation_types": [ActivationType.Relu2],
            "enable_autotune": False,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP8BlockScaleMoe],
        },
        activation_type=ActivationType.Relu2,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.float32,
    )


@pytest.mark.parametrize(
    "autotune_case",
    [
        pytest.param(
            {
                "num_tokens": 1,
                "hidden_size": 1024,
                "intermediate_size": 1024,
                "quant_mode": QuantMode.FP8_BLOCK_SCALE_MXFP8,
                "activation_type": ActivationType.Relu2,
                "num_experts": 64,
                "top_k": 8,
                "routing_method_type": RoutingMethodType.Renormalize,
                "n_groups": None,
                "top_k_groups": None,
                "routed_scaling": None,
                "has_routing_bias": False,
            },
            id="MxFp8_Relu2_T1_H1024_I1024_K8",
        ),
        pytest.param(
            {
                "num_tokens": 64,
                "hidden_size": 512,
                "intermediate_size": 512,
                "quant_mode": QuantMode.FP8_BLOCK_SCALE_MXFP8,
                "activation_type": ActivationType.Relu2,
                "num_experts": 512,
                "top_k": 22,
                # top_k=22 is only valid on DeepSeekV3 routing path for large expert counts.
                "routing_method_type": RoutingMethodType.DeepSeekV3,
                "n_groups": 1,
                "top_k_groups": 1,
                "routed_scaling": 2.5,
                "has_routing_bias": True,
            },
            id="MxFp8_Relu2_T64_H512_I512_K22",
        ),
        pytest.param(
            {
                "num_tokens": 256,
                "hidden_size": 1024,
                "intermediate_size": 512,
                "quant_mode": QuantMode.FP8_BLOCK_SCALE_DEEPSEEK,
                "activation_type": ActivationType.Swiglu,
                "num_experts": 256,
                "top_k": 8,
                "routing_method_type": RoutingMethodType.Renormalize,
                "n_groups": None,
                "top_k_groups": None,
                "routed_scaling": None,
                "has_routing_bias": False,
            },
            id="DeepSeek_Swiglu_T256_H1024_I512_K8",
        ),
    ],
)
def test_fp8_block_scale_autotune_valid_configs(autotune_case, cache_permute_indices):
    """Autotune smoke matrix to exercise C++ getValidConfigs across FP8 modes/shapes."""
    run_moe_test(
        num_tokens=autotune_case["num_tokens"],
        hidden_size=autotune_case["hidden_size"],
        intermediate_size=autotune_case["intermediate_size"],
        moe_impl=FP8BlockScaleMoe(fp8_quantization_type=autotune_case["quant_mode"]),
        routing_config={
            "num_experts": autotune_case["num_experts"],
            "top_k": autotune_case["top_k"],
            "padding": 8,
            "n_groups": autotune_case["n_groups"],
            "top_k_groups": autotune_case["top_k_groups"],
            "routed_scaling": autotune_case["routed_scaling"],
            "has_routing_bias": autotune_case["has_routing_bias"],
            "routing_method_type": autotune_case["routing_method_type"],
            "compatible_moe_impls": [FP8BlockScaleMoe],
            "compatible_intermediate_size": [autotune_case["intermediate_size"]],
            "compatible_activation_types": [autotune_case["activation_type"]],
            "enable_autotune": True,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP8BlockScaleMoe],
        },
        activation_type=autotune_case["activation_type"],
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.float32,
        zero_hidden_states=False,
    )


@pytest.mark.parametrize(
    "autotune_case",
    [
        pytest.param(
            {
                "num_tokens": 64,
                "hidden_size": 1024,
                "intermediate_size": 1024,
                "activation_type": ActivationType.Swiglu,
                "num_experts": 64,
                "top_k": 8,
            },
            id="PerTensor_Swiglu_T64_H1024_I1024_K8",
        ),
        pytest.param(
            {
                "num_tokens": 32,
                "hidden_size": 512,
                "intermediate_size": 512,
                "activation_type": ActivationType.Relu2,
                "num_experts": 64,
                "top_k": 8,
            },
            id="PerTensor_Relu2_T32_H512_I512_K8",
        ),
    ],
)
def test_fp8_per_tensor_autotune_valid_configs_nonefp8(
    autotune_case, cache_permute_indices
):
    """Exercise per-tensor autotune path that uses NoneFp8 in valid-config dispatch."""
    run_moe_test(
        num_tokens=autotune_case["num_tokens"],
        hidden_size=autotune_case["hidden_size"],
        intermediate_size=autotune_case["intermediate_size"],
        moe_impl=FP8PerTensorMoe(),
        routing_config={
            "num_experts": autotune_case["num_experts"],
            "top_k": autotune_case["top_k"],
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": None,
            "has_routing_bias": False,
            "routing_method_type": RoutingMethodType.Renormalize,
            "compatible_moe_impls": [FP8PerTensorMoe],
            "compatible_intermediate_size": [autotune_case["intermediate_size"]],
            "compatible_activation_types": [autotune_case["activation_type"]],
            "enable_autotune": True,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP8PerTensorMoe],
        },
        activation_type=autotune_case["activation_type"],
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.bfloat16,
        zero_hidden_states=False,
    )


@pytest.mark.parametrize(
    "moe_impl",
    [
        pytest.param(BF16Moe(), id="BF16xBF16"),
        pytest.param(FP8PerTensorMoe(), id="FP8_PerTensor"),
        pytest.param(
            FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_DEEPSEEK),
            id="FP8_Block_DeepSeek",
        ),
        pytest.param(
            FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8),
            id="FP8_Block_MxFp8",
        ),
        pytest.param(FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4), id="NvFP4xNvFP4"),
        pytest.param(FP4Moe(quant_mode=QuantMode.FP4_MXFP4_MXFP8), id="MxFP4xMxFP8"),
        pytest.param(FP4Moe(quant_mode=QuantMode.FP4_MXFP4_Bf16), id="MxFP4xBf16"),
    ],
)
def test_prims_ts_block_major_k_all_dtypes(moe_impl, cache_permute_indices):
    """Prims-TS accepts BlockMajorK weights for every supported MoE dtype."""
    hidden_size = 1024
    intermediate_size = 512
    run_moe_test(
        num_tokens=32,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        moe_impl=moe_impl,
        routing_config={
            "num_experts": 8,
            "top_k": 2,
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": None,
            "has_routing_bias": False,
            "routing_method_type": RoutingMethodType.Renormalize,
            "compatible_moe_impls": [
                BF16Moe,
                FP8PerTensorMoe,
                FP8BlockScaleMoe,
                FP4Moe,
            ],
            "compatible_intermediate_size": [intermediate_size],
            "enable_autotune": False,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.BlockMajorK,
            "compatible_moe_impls": [
                BF16Moe,
                FP8PerTensorMoe,
                FP8BlockScaleMoe,
                FP4Moe,
            ],
            "compatible_gemm_backends": [MoeGemmBackend.PRIMS_TS],
        },
        activation_type=ActivationType.Swiglu,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.bfloat16,
        moe_gemm_backend=MoeGemmBackend.PRIMS_TS,
    )


@pytest.mark.parametrize(
    "moe_impl",
    [
        pytest.param(
            FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4),
            id="NvFP4xNvFP4",
        ),
        pytest.param(
            FP4Moe(quant_mode=QuantMode.FP4_MXFP4_MXFP8),
            id="MxFP4xMxFP8",
        ),
    ],
)
def test_prims_ts_nemotron_ultra_relu2_block_scaled_fc1(
    moe_impl, cache_permute_indices
):
    """Nemotron-Ultra-v3 ReLU² shape with a block-scaled FC1 output."""
    intermediate_size = 1280
    run_moe_test(
        num_tokens=64,
        hidden_size=2048,
        intermediate_size=intermediate_size,
        moe_impl=moe_impl,
        routing_config={
            "num_experts": 512,
            "top_k": 22,
            "padding": 8,
            "n_groups": 1,
            "top_k_groups": 1,
            "routed_scaling": 2.5,
            "has_routing_bias": True,
            "routing_method_type": RoutingMethodType.DeepSeekV3,
            "compatible_moe_impls": [FP4Moe],
            "compatible_intermediate_size": [intermediate_size],
            "compatible_activation_types": [ActivationType.Relu2],
            "enable_autotune": False,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.BlockMajorK,
            "compatible_moe_impls": [FP4Moe],
            "compatible_gemm_backends": [MoeGemmBackend.PRIMS_TS],
        },
        activation_type=ActivationType.Relu2,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.bfloat16,
        moe_gemm_backend=MoeGemmBackend.PRIMS_TS,
    )


@pytest.mark.parametrize(
    "num_tokens",
    [5, 8, 12, 16],
    ids=lambda t: f"T{t}",
)
@pytest.mark.parametrize("hidden_size", [512])
@pytest.mark.parametrize("intermediate_size", [512])
@pytest.mark.parametrize(
    "moe_impl",
    [
        pytest.param(
            FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_DEEPSEEK),
            id="FP8_Block_DeepSeek",
        ),
    ],
)
@pytest.mark.parametrize(
    "routing_config",
    [
        pytest.param(
            {
                "num_experts": 64,
                "top_k": 4,
                "padding": 8,
                "n_groups": None,
                "top_k_groups": None,
                "routed_scaling": None,
                "has_routing_bias": False,
                "routing_method_type": RoutingMethodType.Renormalize,
                "compatible_moe_impls": [FP8BlockScaleMoe],
                "compatible_intermediate_size": [512],
                "enable_autotune": False,
            },
            id="Renormalize_64e_top4",
        ),
    ],
)
@pytest.mark.parametrize(
    "weight_processing",
    [
        pytest.param(
            {
                "use_shuffled_weight": False,
                "layout": WeightLayout.MajorK,
                "compatible_moe_impls": [FP8BlockScaleMoe],
            },
            id="NoShuffle_MajorK",
        ),
    ],
)
@pytest.mark.parametrize("activation_type", [ActivationType.Swiglu])
def test_dyn_block_kernel_routing(
    num_tokens,
    hidden_size,
    intermediate_size,
    moe_impl,
    routing_config,
    weight_processing,
    activation_type,
):
    """Test token counts 5-16 that exercise the dynamic block kernel path (BlockKernelMaxNumTokens < tokens <= DynBlockKernelMaxNumTokens)."""
    run_moe_test(
        num_tokens,
        hidden_size,
        intermediate_size,
        moe_impl,
        routing_config,
        weight_processing,
        activation_type,
        cache_permute_indices=False,
    )


@pytest.mark.parametrize("num_tokens", [8])
@pytest.mark.parametrize("hidden_size", [512])
@pytest.mark.parametrize("intermediate_size", [512])
@pytest.mark.parametrize(
    "moe_impl",
    [
        pytest.param(
            FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_DEEPSEEK),
            id="FP8_Block_DeepSeek",
        ),
    ],
)
@pytest.mark.parametrize(
    "routing_config",
    [
        pytest.param(
            {
                "num_experts": 1024,
                "top_k": 8,
                "padding": 8,
                "n_groups": 1,
                "top_k_groups": 1,
                "routed_scaling": 1.0,
                "has_routing_bias": True,
                "routing_method_type": RoutingMethodType.DeepSeekV3,
                "compatible_moe_impls": [FP8BlockScaleMoe],
                "compatible_intermediate_size": [512],
                "enable_autotune": False,
            },
            id="DeepSeekV3_1024e_top8",
        ),
    ],
)
@pytest.mark.parametrize(
    "weight_processing",
    [
        pytest.param(
            {
                "use_shuffled_weight": False,
                "layout": WeightLayout.MajorK,
                "compatible_moe_impls": [FP8BlockScaleMoe],
            },
            id="NoShuffle_MajorK",
        ),
    ],
)
@pytest.mark.parametrize("activation_type", [ActivationType.Swiglu])
def test_tier_1024_experts_routing(
    num_tokens,
    hidden_size,
    intermediate_size,
    moe_impl,
    routing_config,
    weight_processing,
    activation_type,
):
    """Test 1024-expert routing to exercise Tier<1024, 32> in SigmoidBias+ScaledSumNormalize policy."""
    run_moe_test(
        num_tokens,
        hidden_size,
        intermediate_size,
        moe_impl,
        routing_config,
        weight_processing,
        activation_type,
        cache_permute_indices=False,
    )


# num_tokens is chosen to straddle the dispatch thresholds in routingCustom::run
# (see trtllm_fused_moe_routing_custom.cuh):
#   - tokens == 8  : dyn-block kernel path (tokens <= DynBlockKernelMaxNumTokens=16,
#                    numExperts <= DynBlockKernelMaxNumExperts=512)
#   - tokens == 32 : block-per-token "split" path on the single-cluster kernel
#                    (17 <= tokens <= 256, numExperts >= 160, policy pair opts into
#                    PolicyPairSupportsBlockPerToken) — exercises the
#                    routingIndicesBlockScoresKernel path added for this feature.
@moe_parametrize(
    {
        "num_tokens": [8, 32],
        "hidden_size": [512],
        "intermediate_size": [512],
        "moe_impl": [
            pytest.param(
                FP8BlockScaleMoe(
                    fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_DEEPSEEK
                ),
                id="FP8_Block_DeepSeek",
            ),
            pytest.param(BF16Moe(), id="BF16xBF16"),
            pytest.param(FP8PerTensorMoe(), id="FP8_PerTensor"),
            pytest.param(
                FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4),
                id="NvFP4xNvFP4",
            ),
        ],
        "routing_config": [
            # DeepSeekV3 + nGroup == 1 routes through routingCustom with
            # (SigmoidBiasPreprocess, ScaledSumNormalizePostprocess) — the policy pair
            # that opts into the block-per-token BlockScores kernel.
            pytest.param(
                {
                    "num_experts": 384,
                    "top_k": 6,
                    "padding": 8,
                    "n_groups": 1,
                    "top_k_groups": 1,
                    "routed_scaling": 2.5,
                    "has_routing_bias": True,
                    "routing_method_type": RoutingMethodType.DeepSeekV3,
                    "compatible_moe_impls": [
                        FP8BlockScaleMoe,
                        BF16Moe,
                        FP8PerTensorMoe,
                        FP4Moe,
                    ],
                    "compatible_intermediate_size": [512],
                    "enable_autotune": False,
                },
                id="DeepSeekV3_ngroup1_384e_top6",
            ),
            pytest.param(
                {
                    # top_k=22 requires num_experts > NumKimiK2Experts (384).
                    "num_experts": 512,
                    "top_k": 22,
                    "padding": 8,
                    "n_groups": 1,
                    "top_k_groups": 1,
                    "routed_scaling": 2.5,
                    "has_routing_bias": True,
                    "routing_method_type": RoutingMethodType.DeepSeekV3,
                    "compatible_moe_impls": [
                        FP8BlockScaleMoe,
                        BF16Moe,
                        FP8PerTensorMoe,
                        FP4Moe,
                    ],
                    "compatible_intermediate_size": [512],
                    "enable_autotune": False,
                },
                id="DeepSeekV3_ngroup1_512e_top22",
            ),
        ],
        "weight_processing": [
            pytest.param(
                {
                    "use_shuffled_weight": False,
                    "layout": WeightLayout.MajorK,
                    "compatible_moe_impls": [FP8BlockScaleMoe],
                },
                id="NoShuffle_MajorK",
            ),
            pytest.param(
                {
                    "use_shuffled_weight": True,
                    "layout": WeightLayout.MajorK,
                    "compatible_moe_impls": [FP4Moe, FP8PerTensorMoe, FP8BlockScaleMoe],
                    "compatible_gemm_backends": [MoeGemmBackend.TRTLLM],
                },
                id="Shuffled_MajorK",
            ),
            pytest.param(
                {
                    "use_shuffled_weight": True,
                    "layout": WeightLayout.BlockMajorK,
                    "compatible_moe_impls": [
                        FP8BlockScaleMoe,
                        MxInt4BlockScaleMoe,
                        BF16Moe,
                    ],
                    "compatible_gemm_backends": [
                        MoeGemmBackend.TRTLLM,
                        MoeGemmBackend.PRIMS_TS,
                    ],
                },
                id="Shuffled_BlockMajorK",
            ),
        ],
        "activation_type": [
            pytest.param(ActivationType.Swiglu, id="Swiglu"),
            pytest.param(ActivationType.Relu2, id="Relu2"),
        ],
    },
)
def test_deepseek_ngroup1_block_per_token_routing(
    num_tokens,
    hidden_size,
    intermediate_size,
    moe_impl,
    routing_config,
    weight_processing,
    activation_type,
    moe_gemm_backend,
    cache_permute_indices,
):
    """Exercise the block-per-token BlockScores kernel in routingCustom.

    DeepSeekV3 with n_group == 1 dispatches to routingCustom with the
    (SigmoidBiasPreprocess, ScaledSumNormalizePostprocess) policy pair, which opts
    into PolicyPairSupportsBlockPerToken. For num_experts >= 160 and
    17 <= num_tokens <= 256, routingIndicesBlockScoresKernel replaces the
    fused single-cluster kernel. We intentionally use independent
    parametrization here; incompatible combinations are filtered by skip_checks.

    Covered tiers:
      - Tier<384, 8>  via num_experts=384, top_k=6
      - Tier<512, 22> via num_experts=512, top_k=22
    """
    run_moe_test(
        num_tokens,
        hidden_size,
        intermediate_size,
        moe_impl,
        routing_config,
        weight_processing,
        activation_type,
        cache_permute_indices=cache_permute_indices,
        moe_gemm_backend=moe_gemm_backend,
    )


@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize(
    "num_tokens, num_experts, top_k, hidden_size, intermediate_size",
    [
        pytest.param(8, 384, 6, 512, 512, id="array-topk"),
        pytest.param(1025, 896, 16, 128, 128, id="lane-owned-topk"),
    ],
)
def test_deepseek_ngroup1_sigmoid_bias_output_uses_unbiased_sigmoid(
    num_tokens,
    num_experts,
    top_k,
    hidden_size,
    intermediate_size,
    enable_pdl,
    cache_permute_indices,
):
    """DeepSeek no-group warp routes use sigmoid(raw), not biased top-k keys."""
    if not torch.cuda.is_available():
        pytest.skip("TRT-LLM Gen BF16 MoE test requires CUDA.")

    device = torch.device("cuda:0")
    if not is_sm100a_supported(device):
        pytest.skip("TRT-LLM Gen BF16 MoE requires SM100a and CUDA 12.8+.")

    # The two shapes cover the array TopK route and the high-expert lane-owned
    # HistogramScores route. Block-per-token paths already carry sigmoid(raw).
    padding = 8
    routed_scaling = 2.5
    activation_type = ActivationType.Relu2
    weight_processing = {
        "use_shuffled_weight": True,
        "layout": WeightLayout.BlockMajorK,
    }

    # This is below fp32 ULP at bias=12, so sigmoid(raw)+bias rounds back to
    # the bias. A key-minus-bias recovery path therefore loses the nonzero
    # selected weights, while recomputing sigmoid(raw) remains stable.
    tiny_sigmoid = torch.tensor(2e-7, device=device, dtype=torch.float32)
    routing_logits = (
        torch.logit(tiny_sigmoid).expand(num_tokens, num_experts).contiguous()
    )
    routing_bias = torch.full((num_experts,), 12.0, device=device, dtype=torch.float32)
    hidden_states = torch.zeros(
        (num_tokens, hidden_size), device=device, dtype=torch.bfloat16
    )
    hidden_states[:, 0] = 1
    gemm1_weights = torch.zeros(
        (num_experts, intermediate_size, hidden_size),
        device=device,
        dtype=torch.bfloat16,
    )
    gemm2_weights = torch.zeros(
        (num_experts, hidden_size, intermediate_size),
        device=device,
        dtype=torch.bfloat16,
    )
    gemm1_weights[:, 0, 0] = 1
    gemm2_weights[:, 0, 0] = 1

    moe_impl = BF16Moe()
    moe_impl._cache_permute_indices = cache_permute_indices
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
        routing_logits,
        quant_data["gemm1_weights"],
        quant_data["gemm1_scales"],
        quant_data["gemm1_scales_global"],
        quant_data["gemm2_weights"],
        quant_data["gemm2_scales"],
        quant_data["gemm2_scales_global"],
        {},
        False,
        activation_type,
    )
    static_data = moe_impl.prepare_static_weights_for_kernel(
        None,
        args,
        gemm1_weights,
        gemm2_weights,
        hidden_size,
        intermediate_size,
        num_experts,
        weight_processing,
    )

    routing_replay_out = torch.full(
        (num_tokens, top_k), -1, device=device, dtype=torch.int16
    )
    output = trtllm_bf16_moe(
        routing_logits=routing_logits,
        routing_bias=routing_bias,
        hidden_states=quant_data["hidden_states"],
        gemm1_weights=static_data["gemm1_weights"],
        gemm2_weights=static_data["gemm2_weights"],
        num_experts=num_experts,
        top_k=top_k,
        n_group=1,
        topk_group=1,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=routed_scaling,
        routing_method_type=RoutingMethodType.DeepSeekV3.value,
        use_shuffled_weight=static_data["use_shuffled_weight"],
        weight_layout=static_data["weight_layout"],
        do_finalize=True,
        enable_pdl=enable_pdl,
        activation_type=activation_type.value,
        norm_topk_prob=True,
        routing_replay_out=routing_replay_out,
    )

    assert torch.all((routing_replay_out >= 0) & (routing_replay_out < num_experts))
    assert torch.isfinite(output).all()

    expected = torch.full((num_tokens,), routed_scaling, device=device)
    # The finalized output is BF16. The topK=6 case cannot represent each
    # normalized route weight exactly, so allow one BF16-scale rounding step.
    torch.testing.assert_close(
        output[:, 0].to(torch.float32), expected, rtol=1e-2, atol=1e-2
    )
    torch.testing.assert_close(
        output[:, 1:].to(torch.float32),
        torch.zeros_like(output[:, 1:].to(torch.float32)),
    )


def _bf16_moe_route_probe(
    routing_logits,
    routing_method_type,
    num_tokens,
    num_experts,
    top_k,
    enable_pdl,
):
    """Run a BF16 MoE rigged so its output exposes the routing decision.

    ``hidden_states[:, 0] = 1`` and the only nonzero GEMM entries are
    ``w1[e, 0, 0] = w2[e, 0, 0] = 1``, so under Relu2 every selected expert
    contributes exactly its route weight: ``output[:, 0]`` is the sum of the
    selected weights and ``routing_replay_out`` records the selected experts.
    """
    device = routing_logits.device
    hidden_size = 512
    intermediate_size = 512
    padding = 8
    activation_type = ActivationType.Relu2
    weight_processing = {
        "use_shuffled_weight": True,
        "layout": WeightLayout.BlockMajorK,
    }

    hidden_states = torch.zeros(
        (num_tokens, hidden_size), device=device, dtype=torch.bfloat16
    )
    hidden_states[:, 0] = 1
    gemm1_weights = torch.zeros(
        (num_experts, intermediate_size, hidden_size),
        device=device,
        dtype=torch.bfloat16,
    )
    gemm2_weights = torch.zeros(
        (num_experts, hidden_size, intermediate_size),
        device=device,
        dtype=torch.bfloat16,
    )
    gemm1_weights[:, 0, 0] = 1
    gemm2_weights[:, 0, 0] = 1

    moe_impl = BF16Moe()
    moe_impl._cache_permute_indices = {}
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
        routing_logits,
        quant_data["gemm1_weights"],
        quant_data["gemm1_scales"],
        quant_data["gemm1_scales_global"],
        quant_data["gemm2_weights"],
        quant_data["gemm2_scales"],
        quant_data["gemm2_scales_global"],
        {},
        False,
        activation_type,
    )
    static_data = moe_impl.prepare_static_weights_for_kernel(
        None,
        args,
        gemm1_weights,
        gemm2_weights,
        hidden_size,
        intermediate_size,
        num_experts,
        weight_processing,
    )

    routing_replay_out = torch.full(
        (num_tokens, top_k), -1, device=device, dtype=torch.int16
    )
    output = trtllm_bf16_moe(
        routing_logits=routing_logits,
        routing_bias=None,
        hidden_states=quant_data["hidden_states"],
        gemm1_weights=static_data["gemm1_weights"],
        gemm2_weights=static_data["gemm2_weights"],
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=None,
        routing_method_type=routing_method_type.value,
        use_shuffled_weight=static_data["use_shuffled_weight"],
        weight_layout=static_data["weight_layout"],
        do_finalize=True,
        enable_pdl=enable_pdl,
        activation_type=activation_type.value,
        norm_topk_prob=False,
        routing_replay_out=routing_replay_out,
    )
    return output, routing_replay_out


@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize(
    # Each shape steers routing to a different kernel: <=4 tokens is the static
    # block kernel, <=16 the dynamic block kernel, <=256 the fused cluster
    # kernel below 160 experts and the split block-per-token path at or above
    # it, and larger batches the block-per-token or warp-per-token scores
    # kernel depending on the expert count.
    "num_tokens, num_experts",
    [
        pytest.param(4, 128, id="static_block"),
        pytest.param(8, 128, id="dyn_block"),
        pytest.param(64, 128, id="cluster"),
        pytest.param(64, 256, id="block_per_token_split"),
        pytest.param(768, 256, id="block_per_token_large_bs"),
        pytest.param(768, 128, id="histogram_scores"),
    ],
)
def test_topk_sigmoid_selects_on_raw_logits(num_tokens, num_experts, enable_pdl):
    """TopKSigmoid ranks raw logits, so it orders experts that sigmoid saturates.

    Four experts get logits far above the point where fp32 sigmoid rounds to
    exactly 1.0. Sigmoid -> TopK therefore sees a four-way tie and falls back to
    tie-breaking by expert index, while TopK -> Sigmoid still ranks them by raw
    magnitude. The indices are picked so the raw-magnitude answer differs from
    the tie-broken one whichever index direction the tie-break favors.
    """
    if not torch.cuda.is_available():
        pytest.skip("TRT-LLM Gen BF16 MoE test requires CUDA.")
    device = torch.device("cuda:0")
    if not is_sm100a_supported(device):
        pytest.skip("TRT-LLM Gen BF16 MoE requires SM100a and CUDA 12.8+.")

    top_k = 2
    saturating = {
        0: 25.0,
        num_experts // 2: 40.0,
        num_experts - 8: 30.0,
        num_experts - 1: 26.0,
    }
    routing_logits = torch.zeros(
        (num_tokens, num_experts), device=device, dtype=torch.float32
    )
    for expert_idx, logit in saturating.items():
        routing_logits[:, expert_idx] = logit

    topk_output, topk_replay = _bf16_moe_route_probe(
        routing_logits,
        RoutingMethodType.TopKSigmoid,
        num_tokens,
        num_experts,
        top_k,
        enable_pdl,
    )
    _, sigmoid_replay = _bf16_moe_route_probe(
        routing_logits,
        RoutingMethodType.Sigmoid,
        num_tokens,
        num_experts,
        top_k,
        enable_pdl,
    )

    expected = {num_experts // 2, num_experts - 8}  # the two largest raw logits
    topk_selected = [set(row.tolist()) for row in topk_replay.cpu()]
    assert all(selected == expected for selected in topk_selected), (
        f"TopKSigmoid selected {topk_selected[:4]}, expected {expected} for every token"
    )

    # Sigmoid cannot rank saturated scores, so it must land somewhere else. If
    # this ever matches, TopKSigmoid has silently become an alias of Sigmoid.
    sigmoid_selected = [set(row.tolist()) for row in sigmoid_replay.cpu()]
    assert all(selected != expected for selected in sigmoid_selected), (
        "Sigmoid -> TopK reproduced the raw-logit ranking, so this input no longer "
        "distinguishes the two selection orders"
    )

    # Both survivors saturate, so each contributes a route weight of 1.0.
    torch.testing.assert_close(
        topk_output[:, 0].to(torch.float32),
        torch.full((num_tokens,), 2.0, device=device),
        rtol=1e-2,
        atol=1e-2,
    )


@pytest.mark.parametrize("num_tokens", [8])
def test_topk_sigmoid_weights_are_unnormalized(num_tokens):
    """TopKSigmoid emits sigmoid(raw logit) per expert, with no renormalization."""
    if not torch.cuda.is_available():
        pytest.skip("TRT-LLM Gen BF16 MoE test requires CUDA.")
    device = torch.device("cuda:0")
    if not is_sm100a_supported(device):
        pytest.skip("TRT-LLM Gen BF16 MoE requires SM100a and CUDA 12.8+.")

    top_k = 2
    num_experts = 128
    routing_logits = torch.full(
        (num_tokens, num_experts), -20.0, device=device, dtype=torch.float32
    )
    routing_logits[:, 7] = 2.0
    routing_logits[:, 91] = 1.0

    output, routing_replay_out = _bf16_moe_route_probe(
        routing_logits,
        RoutingMethodType.TopKSigmoid,
        num_tokens,
        num_experts,
        top_k,
        enable_pdl=False,
    )

    selected = [set(row.tolist()) for row in routing_replay_out.cpu()]
    assert all(row == {7, 91} for row in selected), selected

    # Renormalized routing would instead sum to 1.0.
    weight_sum = torch.sigmoid(torch.tensor([2.0, 1.0])).sum().item()
    torch.testing.assert_close(
        output[:, 0].to(torch.float32),
        torch.full((num_tokens,), weight_sum, device=device),
        rtol=1e-2,
        atol=1e-2,
    )
    torch.testing.assert_close(
        output[:, 1:].to(torch.float32),
        torch.zeros_like(output[:, 1:].to(torch.float32)),
    )


@pytest.mark.parametrize("num_tokens", [8])
@pytest.mark.parametrize("hidden_size", [512])
@pytest.mark.parametrize("intermediate_size", [512])
@pytest.mark.parametrize(
    "moe_impl",
    [
        pytest.param(
            FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_DEEPSEEK),
            id="FP8_Block_DeepSeek",
        ),
    ],
)
@pytest.mark.parametrize(
    "routing_config",
    [
        pytest.param(
            {
                "num_experts": 256,
                "top_k": 6,
                "padding": 8,
                "n_groups": 8,
                "top_k_groups": 4,
                "routed_scaling": 2.5,
                "has_routing_bias": True,
                "routing_method_type": RoutingMethodType.DeepSeekV3,
                "compatible_moe_impls": [FP8BlockScaleMoe],
                "compatible_intermediate_size": [512],
                "enable_autotune": False,
            },
            id="DeepSeekV3_256e",
        ),
        pytest.param(
            {
                "num_experts": 128,
                "top_k": 8,
                "padding": 8,
                "n_groups": None,
                "top_k_groups": None,
                "routed_scaling": None,
                "has_routing_bias": False,
                "routing_method_type": RoutingMethodType.Renormalize,
                "compatible_moe_impls": [FP8BlockScaleMoe],
                "compatible_intermediate_size": [512],
                "enable_autotune": False,
            },
            id="Renormalize_128e",
        ),
        pytest.param(
            {
                "num_experts": 128,
                "top_k": 8,
                "padding": 8,
                "n_groups": None,
                "top_k_groups": None,
                "routed_scaling": None,
                "has_routing_bias": False,
                "routing_method_type": RoutingMethodType.Default,
                "compatible_moe_impls": [FP8BlockScaleMoe],
                "compatible_intermediate_size": [512],
                "enable_autotune": False,
            },
            id="Default_128e",
        ),
        pytest.param(
            {
                "num_experts": 128,
                "top_k": 8,
                "padding": 8,
                "n_groups": None,
                "top_k_groups": None,
                "routed_scaling": None,
                "has_routing_bias": False,
                "routing_method_type": RoutingMethodType.SigmoidRenorm,
                "compatible_moe_impls": [FP8BlockScaleMoe],
                "compatible_intermediate_size": [512],
                "enable_autotune": False,
            },
            id="SigmoidRenorm_128e",
        ),
        pytest.param(
            {
                "num_experts": 128,
                "top_k": 8,
                "padding": 8,
                "n_groups": None,
                "top_k_groups": None,
                "routed_scaling": None,
                "has_routing_bias": False,
                "routing_method_type": RoutingMethodType.TopKSigmoid,
                "compatible_moe_impls": [FP8BlockScaleMoe],
                "compatible_intermediate_size": [512],
                "enable_autotune": False,
            },
            id="TopKSigmoid_128e",
        ),
        pytest.param(
            {
                "num_experts": 256,
                "top_k": 8,
                "padding": 8,
                "n_groups": None,
                "top_k_groups": None,
                "routed_scaling": None,
                "has_routing_bias": False,
                "routing_method_type": RoutingMethodType.TopKSigmoid,
                "compatible_moe_impls": [FP8BlockScaleMoe],
                "compatible_intermediate_size": [512],
                "enable_autotune": False,
            },
            id="TopKSigmoid_256e",
        ),
        pytest.param(
            {
                "num_experts": 256,
                "top_k": 6,
                "padding": 8,
                "n_groups": None,
                "top_k_groups": None,
                "routed_scaling": None,
                "has_routing_bias": True,
                "routing_method_type": RoutingMethodType.MiniMax2,
                "compatible_moe_impls": [FP8BlockScaleMoe],
                "compatible_intermediate_size": [512],
                "enable_autotune": False,
            },
            id="MiniMax2_256e",
        ),
        pytest.param(
            {
                "num_experts": 512,
                "top_k": 22,
                "padding": 8,
                "n_groups": None,
                "top_k_groups": None,
                "routed_scaling": 2.5,
                "has_routing_bias": True,
                "routing_method_type": RoutingMethodType.LogitBiasSigmoidRenorm,
                "compatible_moe_impls": [FP8BlockScaleMoe],
                "compatible_intermediate_size": [512],
                "enable_autotune": False,
            },
            id="LogitBiasSigmoidRenorm_512e",
        ),
        pytest.param(
            {
                "num_experts": 128,
                "top_k": 6,
                "padding": 8,
                "n_groups": None,
                "top_k_groups": None,
                "routed_scaling": 2.5,
                "has_routing_bias": True,
                "routing_method_type": RoutingMethodType.LogitBiasSigmoid,
                "compatible_moe_impls": [FP8BlockScaleMoe],
                "compatible_intermediate_size": [512],
                "enable_autotune": False,
            },
            id="LogitBiasSigmoid_128e",
        ),
    ],
)
@pytest.mark.parametrize(
    "weight_processing",
    [
        pytest.param(
            {
                "use_shuffled_weight": False,
                "layout": WeightLayout.MajorK,
                "compatible_moe_impls": [FP8BlockScaleMoe],
            },
            id="NoShuffle_MajorK",
        ),
    ],
)
@pytest.mark.parametrize("activation_type", [ActivationType.Swiglu])
@pytest.mark.parametrize(
    "routing_logits_dtype",
    [
        pytest.param(torch.bfloat16, id="BF16_logits"),
        pytest.param(torch.float32, id="FP32_logits"),
    ],
)
@pytest.mark.parametrize(
    "routing_bias_dtype",
    [
        pytest.param(None, id="default_bias"),
        pytest.param(torch.float32, id="FP32_bias"),
    ],
)
def test_routing_dtype_flexibility(
    num_tokens,
    hidden_size,
    intermediate_size,
    moe_impl,
    routing_config,
    weight_processing,
    activation_type,
    routing_logits_dtype,
    routing_bias_dtype,
):
    """Test that routing works with both bfloat16 and float32 logits/bias across all routing methods."""
    run_moe_test(
        num_tokens,
        hidden_size,
        intermediate_size,
        moe_impl,
        routing_config,
        weight_processing,
        activation_type,
        cache_permute_indices=False,
        routing_logits_dtype=routing_logits_dtype,
        routing_bias_dtype=routing_bias_dtype,
    )


def test_bf16_moe_swiglu_oa_activation_param_validation():
    """BF16 SwiGLU OA params are rejected before dispatch for non-SwiGLU activations."""
    kwargs = {
        "routing_logits": torch.empty((1, 1), dtype=torch.bfloat16),
        "routing_bias": None,
        "hidden_states": torch.empty((1, 128), dtype=torch.bfloat16),
        "gemm1_weights": torch.empty((1, 2, 128), dtype=torch.bfloat16),
        "gemm2_weights": torch.empty((1, 128, 1), dtype=torch.bfloat16),
        "num_experts": 1,
        "top_k": 1,
        "n_group": None,
        "topk_group": None,
        "intermediate_size": 1,
        "local_expert_offset": 0,
        "local_num_experts": 1,
        "routed_scaling_factor": None,
        "routing_method_type": RoutingMethodType.Renormalize.value,
        "activation_type": ActivationType.Geglu.value,
    }
    per_expert = torch.ones((1,), dtype=torch.float32)

    with pytest.raises(ValueError, match=r"ActivationType\.Swiglu"):
        trtllm_bf16_moe(**kwargs, gemm1_alpha=per_expert)

    routed_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key not in ("routing_logits", "routing_bias")
    }
    routed_kwargs["topk_ids"] = torch.empty((1, 1), dtype=torch.int32)

    with pytest.raises(ValueError, match=r"ActivationType\.Swiglu"):
        trtllm_bf16_routed_moe(**routed_kwargs, gemm1_clamp_limit=per_expert)


def test_bf16_moe_swiglu_oa_activation_params(cache_permute_indices):
    """TRT-LLM Gen BF16 MoE applies raw fused FC1 SwiGLU OA params."""
    if not torch.cuda.is_available():
        pytest.skip("TRT-LLM Gen BF16 MoE test requires CUDA.")
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] != 10:
        pytest.skip("TRT-LLM Gen BF16 MoE requires SM10.x.")

    num_experts = 64
    num_tokens = 8
    hidden_size = 512
    intermediate_size = 512
    top_k = 1
    padding = 8
    routing_method_type = RoutingMethodType.Renormalize
    weight_processing = {
        "use_shuffled_weight": True,
        "layout": WeightLayout.BlockMajorK,
    }

    selected_experts = torch.arange(num_tokens, device="cuda", dtype=torch.long)
    routing_logits = torch.full(
        (num_tokens, num_experts), -80.0, device="cuda", dtype=torch.bfloat16
    )
    routing_logits[torch.arange(num_tokens, device="cuda"), selected_experts] = 80.0
    permute_info, scores = routing_reference_renormalize(
        routing_logits, top_k, num_experts, padding
    )

    hidden_states = torch.zeros(
        (num_tokens, hidden_size), device="cuda", dtype=torch.bfloat16
    )
    hidden_states[:, 0] = torch.tensor(
        [-3.0, -1.0, 0.25, 1.0, 3.0, -4.0, 2.0, 0.5],
        device="cuda",
        dtype=torch.bfloat16,
    )
    hidden_states[:, 1] = torch.tensor(
        [-3.0, -0.5, 0.75, 2.5, 4.0, 6.0, -8.0, 1.5],
        device="cuda",
        dtype=torch.bfloat16,
    )

    gemm1_weights = torch.zeros(
        (num_experts, 2 * intermediate_size, hidden_size),
        device="cuda",
        dtype=torch.bfloat16,
    )
    gemm2_weights = torch.zeros(
        (num_experts, hidden_size, intermediate_size),
        device="cuda",
        dtype=torch.bfloat16,
    )
    for expert_idx in range(num_tokens):
        gemm1_weights[expert_idx, 0, 0] = 1.0
        gemm1_weights[expert_idx, intermediate_size, 1] = 1.0
        gemm2_weights[expert_idx, 0, 0] = 1.0

    moe_impl = BF16Moe()
    moe_impl._cache_permute_indices = cache_permute_indices

    def per_expert(value):
        return torch.full((num_experts,), value, device="cuda", dtype=torch.float32)

    def run_case(gemm1_alpha=None, gemm1_beta=None, gemm1_clamp_limit=None):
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
            ActivationType.Swiglu,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=gemm1_clamp_limit,
        )
        output_ref, args_dequant = moe_impl.compute_reference(args)
        output_actual = moe_impl.compute_production(
            args_dequant,
            args,
            expert_logits=routing_logits,
            routing_bias=None,
            hidden_states_orig=hidden_states,
            gemm1_weights_orig=gemm1_weights,
            gemm2_weights_orig=gemm2_weights,
            n_groups=None,
            top_k_groups=None,
            routed_scaling=None,
            routing_method_type=routing_method_type,
            weight_processing=weight_processing,
            enable_pdl=True,
            hidden_states_quant=inputs_data["hidden_states"],
            enable_autotune=False,
            norm_topk_prob=True,
        )
        return output_ref.to(torch.float), output_actual.to(torch.float)

    output_default_ref, output_default = run_case()
    output_noop_ref, output_noop = run_case(
        gemm1_alpha=per_expert(1.0),
        gemm1_beta=per_expert(0.0),
        gemm1_clamp_limit=per_expert(1.0e9),
    )

    alpha = per_expert(1.702)
    beta = per_expert(1.0)
    clamp_limit = per_expert(2.0)
    output_oa_ref, output_oa = run_case(
        gemm1_alpha=alpha,
        gemm1_clamp_limit=clamp_limit,
    )
    output_beta_oa_ref, output_beta_oa = run_case(
        gemm1_alpha=alpha,
        gemm1_beta=beta,
        gemm1_clamp_limit=clamp_limit,
    )

    torch.testing.assert_close(output_default, output_default_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(output_noop, output_noop_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(output_oa, output_oa_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(output_beta_oa, output_beta_oa_ref, atol=1e-2, rtol=1e-2)
    assert torch.allclose(output_default, output_noop, atol=1e-2, rtol=1e-2)
    assert not torch.allclose(output_default, output_oa, atol=1e-2, rtol=1e-2)
    assert not torch.allclose(output_oa, output_beta_oa, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    ("moe_impl", "weight_layout"),
    [
        pytest.param(BF16Moe(), WeightLayout.BlockMajorK, id="bf16"),
        pytest.param(
            FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4),
            WeightLayout.MajorK,
            id="nvfp4",
        ),
        pytest.param(FP8PerTensorMoe(), WeightLayout.MajorK, id="fp8-per-tensor"),
        pytest.param(
            FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8),
            WeightLayout.MajorK,
            id="mxfp8-block",
        ),
    ],
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_swiglu_step_mixed_expert_limits(
    moe_impl, weight_layout, cache_permute_indices
):
    """The fused GEMM caps SiLU and up independently for per-expert 7/16 limits.

    The larger inputs make both limits effective. NVFP4 and per-tensor FP8
    have non-unit FC1 dequant scales, so this also checks their raw-limit
    conversion; the reference consumes physical limits.
    """
    num_experts = 32
    intermediate_size = 512
    limits = torch.tensor(
        [7.0 if expert % 2 == 0 else 16.0 for expert in range(num_experts)],
        device="cuda",
        dtype=torch.float32,
    )
    run_moe_test(
        num_tokens=32,
        hidden_size=512,
        intermediate_size=intermediate_size,
        moe_impl=moe_impl,
        routing_config={
            "num_experts": num_experts,
            "top_k": 2,
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": None,
            "has_routing_bias": False,
            "routing_method_type": RoutingMethodType.Renormalize,
            "compatible_moe_impls": [
                BF16Moe,
                FP4Moe,
                FP8PerTensorMoe,
                FP8BlockScaleMoe,
            ],
            "compatible_intermediate_size": [intermediate_size],
            "enable_autotune": False,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": weight_layout,
            "compatible_moe_impls": [
                BF16Moe,
                FP4Moe,
                FP8PerTensorMoe,
                FP8BlockScaleMoe,
            ],
        },
        activation_type=ActivationType.SwigluStep,
        cache_permute_indices=cache_permute_indices,
        hidden_state_amplitude=12.0,
        gemm1_clamp_limit=limits,
    )


@pytest.mark.parametrize(
    "moe_impl",
    [
        pytest.param(FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4), id="nvfp4"),
        pytest.param(
            FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8),
            id="mxfp8-block",
        ),
    ],
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_swiglu_step_fused_shared_limit_16(moe_impl, cache_permute_indices):
    """A fused shared expert reads its own cap after the routed expert rows."""
    num_routed_experts = 32
    limits = torch.tensor(
        [7.0] * num_routed_experts + [16.0],
        device="cuda",
        dtype=torch.float32,
    )
    run_moe_test(
        num_tokens=32,
        hidden_size=512,
        intermediate_size=512,
        moe_impl=moe_impl,
        routing_config={
            "num_experts": num_routed_experts,
            "top_k": 4,
            "padding": 8,
            "n_groups": 8,
            "top_k_groups": 4,
            "routed_scaling": 2.5,
            "has_routing_bias": True,
            "routing_method_type": RoutingMethodType.DeepSeekV3,
            "num_fused_shared_experts": 1,
            "compatible_moe_impls": [FP4Moe, FP8BlockScaleMoe],
            "compatible_intermediate_size": [512],
            "enable_autotune": False,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP4Moe, FP8BlockScaleMoe],
        },
        activation_type=ActivationType.SwigluStep,
        cache_permute_indices=cache_permute_indices,
        hidden_state_amplitude=12.0,
        gemm1_clamp_limit=limits,
    )


@pytest.mark.parametrize("limit", [0.25, 7.0, 16.0])
@pytest.mark.parametrize("from_logits", [False, True], ids=["pre-routed", "logits"])
def test_bf16_swiglu_step_clamps_after_silu_and_graph_replay(limit, from_logits):
    """Sparse projections distinguish post-SiLU capping and both signs of up."""
    from flashinfer.fused_moe import (
        BackendOptions,
        ExpertConfig,
        MoEActivationPack,
        MoEConfig,
        MoELayer,
        MoEWeightPack,
        QuantConfig,
        QuantFormat,
        RoutingConfig,
        RoutingInputMode,
        SwiGLUStep,
        TrtllmBf16Config,
    )

    if not torch.cuda.is_available() or get_compute_capability(
        torch.device("cuda")
    ) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("Requires a TRTLLM Blackwell or Rubin MoE kernel")
    device = torch.device("cuda")
    experts, hidden, intermediate, tokens = 8, 512, 512, 8
    up = torch.tensor([-32.0, -8.0, -2.0, 0.5, 8.0, 32.0, 1.0, -4.0], device=device)
    gate = torch.tensor([32.0, 16.0, 8.0, 7.0, 6.0, 1.0, -1.0, -4.0], device=device)
    x = torch.zeros(tokens, hidden, device=device, dtype=torch.bfloat16)
    x[:, 0], x[:, 1] = up, gate
    w1 = torch.zeros(experts, 2 * intermediate, hidden, device=device, dtype=x.dtype)
    w2 = torch.zeros(experts, hidden, intermediate, device=device, dtype=x.dtype)
    w1[:, 0, 0] = w1[:, intermediate, 1] = w2[:, 0, 0] = 1
    ids = torch.arange(tokens, device=device, dtype=torch.int32).reshape(-1, 1)
    logits = torch.full((tokens, experts), -80.0, device=device)
    logits.scatter_(1, ids.long(), 80.0)
    activation = SwiGLUStep(limit=limit)
    config = MoEConfig(
        routing=RoutingConfig(num_experts=experts, top_k=1),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=intermediate),
        activation=activation,
        backend=BackendOptions(candidates=(TrtllmBf16Config(),)),
    )
    act = MoEActivationPack(
        hidden_states_q=x,
        hidden_states_scale=None,
        topk_ids=None if from_logits else ids,
        topk_weights=None if from_logits else torch.ones(tokens, 1, device=device),
        routing_logits=logits if from_logits else None,
        routing_input_mode=(
            RoutingInputMode.FromLogits
            if from_logits
            else RoutingInputMode.UnpackedPrecomputed
        ),
    )
    layer = MoELayer(config)
    weights = MoEWeightPack()
    weights.prepare_for(
        "trtllm_bf16_routed",
        TrtllmBf16Config.prepare_weights(
            w1,
            w2,
            num_local_experts=experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
            activation=activation,
        ),
    )
    actual = layer(act, weights).clone()
    expected = torch.zeros_like(actual)
    expected[:, 0] = (
        torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(-limit, limit)
    ).to(x.dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if limit == 0.25:
        wrong = torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(
            -limit, limit
        )
        assert not torch.allclose(actual[:, 0].float(), wrong, rtol=0.01, atol=0.001)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = layer(act, weights)
    graph.replay()
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)


def test_fp8_block_scale_routed_activation_type_relu2_smoke():
    """Smoke test routed FP8 block-scale call path with explicit non-gated activation_type."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")

    torch.manual_seed(0)
    device = torch.device("cuda:0")

    num_tokens = 32
    hidden_size = 512
    intermediate_size = 512
    num_experts = 64
    top_k = 8
    routing_method_type = RoutingMethodType.Renormalize
    activation_type = ActivationType.Relu2.value
    fp8_quantization_type = Fp8QuantizationType.MxFp8

    routing_logits = torch.randn((num_tokens, num_experts), device=device).to(
        torch.bfloat16
    )
    hidden_states = torch.randn((num_tokens, hidden_size), device=device).to(
        torch.bfloat16
    )
    gemm1_weights = torch.randn(
        (num_experts, intermediate_size, hidden_size),
        device=device,
        dtype=torch.bfloat16,
    )
    gemm2_weights = torch.randn(
        (num_experts, hidden_size, intermediate_size),
        device=device,
        dtype=torch.bfloat16,
    )

    quant_impl = FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8)
    quant_weights = quant_impl.quantize_weights(
        gemm1_weights, gemm2_weights, hidden_states
    )
    quant_inputs = quant_impl.quantize_inputs(hidden_states)

    output_ref = trtllm_fp8_block_scale_moe(
        routing_logits=routing_logits,
        routing_bias=None,
        hidden_states=quant_inputs["hidden_states"],
        hidden_states_scale=quant_inputs["hidden_states_scale"],
        gemm1_weights=quant_weights["gemm1_weights"],
        gemm1_weights_scale=quant_weights["gemm1_scales"],
        gemm2_weights=quant_weights["gemm2_weights"],
        gemm2_weights_scale=quant_weights["gemm2_scales"],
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
        weight_layout=WeightLayout.MajorK.value,
        enable_pdl=True,
        fp8_quantization_type=fp8_quantization_type,
        activation_type=activation_type,
    ).to(torch.float)

    permute_info, expert_weights_full = routing_reference_renormalize(
        routing_logits, top_k, num_experts, 8
    )
    topk_ids = permute_info["topKIndices"].to(torch.int32)
    expert_weights = expert_weights_full.view(num_tokens, num_experts)[
        torch.arange(num_tokens, device=device).unsqueeze(1), topk_ids
    ].to(torch.bfloat16)
    # expert_weights_full is bfloat16, so redo the reference softmax in fp32 to
    # get routing weights that are not bfloat16-representable.
    topk_values, topk_idx = torch.topk(routing_logits, k=top_k, dim=-1)
    scores_fp32 = torch.zeros(
        (num_tokens, num_experts), device=device, dtype=torch.float32
    )
    scores_fp32.scatter_(-1, topk_idx, torch.softmax(topk_values.float(), dim=-1))
    expert_weights_fp32 = scores_fp32[
        torch.arange(num_tokens, device=device).unsqueeze(1), topk_ids
    ].contiguous()
    packed_topk_ids = pack_topk_for_routed_moe(topk_ids, expert_weights)

    output_routed = trtllm_fp8_block_scale_routed_moe(
        topk_ids=packed_topk_ids,
        routing_bias=None,
        hidden_states=quant_inputs["hidden_states"],
        hidden_states_scale=quant_inputs["hidden_states_scale"],
        gemm1_weights=quant_weights["gemm1_weights"],
        gemm1_weights_scale=quant_weights["gemm1_scales"],
        gemm2_weights=quant_weights["gemm2_weights"],
        gemm2_weights_scale=quant_weights["gemm2_scales"],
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
        weight_layout=WeightLayout.MajorK.value,
        enable_pdl=True,
        fp8_quantization_type=fp8_quantization_type,
        activation_type=activation_type,
    ).to(torch.float)

    close = torch.isclose(output_ref, output_routed, atol=1e-2, rtol=1e-2)
    mismatch_pct = (~close).float().mean().item() * 100
    assert mismatch_pct < 10, f"Mismatch percentage is {mismatch_pct:.2f}%"

    for weights in (expert_weights, expert_weights_fp32):
        output_unpacked = trtllm_fp8_block_scale_routed_moe(
            topk_ids=(topk_ids, weights),
            routing_bias=None,
            hidden_states=quant_inputs["hidden_states"],
            hidden_states_scale=quant_inputs["hidden_states_scale"],
            gemm1_weights=quant_weights["gemm1_weights"],
            gemm1_weights_scale=quant_weights["gemm1_scales"],
            gemm2_weights=quant_weights["gemm2_weights"],
            gemm2_weights_scale=quant_weights["gemm2_scales"],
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
            weight_layout=WeightLayout.MajorK.value,
            enable_pdl=True,
            fp8_quantization_type=fp8_quantization_type,
            activation_type=activation_type,
        ).to(torch.float)
        close = torch.isclose(output_ref, output_unpacked, atol=1e-2, rtol=1e-2)
        mismatch_pct = (~close).float().mean().item() * 100
        assert mismatch_pct < 10, (
            f"{weights.dtype} unpacked mismatch percentage is {mismatch_pct:.2f}%"
        )


@pytest.mark.parametrize(
    "routing_method_type", [RoutingMethodType.Renormalize, RoutingMethodType.DeepSeekV3]
)
@pytest.mark.parametrize("num_tokens", [1, 300])
def test_mxfp8_block_scale_moe_routing_replay_out(routing_method_type, num_tokens):
    """MXFP8 block-scale MoE writes the selected experts into routing_replay_out."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")

    torch.manual_seed(0)
    device = torch.device("cuda:0")
    hidden_size = 512
    intermediate_size = 512
    num_experts = 128
    top_k = 6
    is_dsv3 = routing_method_type == RoutingMethodType.DeepSeekV3

    planted = torch.rand((num_tokens, num_experts), device=device).argsort(dim=-1)[
        :, :top_k
    ]
    routing_logits = 0.1 * torch.randn((num_tokens, num_experts), device=device)
    routing_logits.scatter_add_(
        -1, planted, torch.full(planted.shape, 10.0, device=device)
    )
    routing_logits = routing_logits.to(torch.float32 if is_dsv3 else torch.bfloat16)
    routing_bias = (
        torch.zeros(num_experts, device=device, dtype=torch.bfloat16)
        if is_dsv3
        else None
    )

    hidden_states = torch.randn(
        (num_tokens, hidden_size), device=device, dtype=torch.bfloat16
    )
    gemm1_weights = torch.randn(
        (num_experts, intermediate_size, hidden_size),
        device=device,
        dtype=torch.bfloat16,
    )
    gemm2_weights = torch.randn(
        (num_experts, hidden_size, intermediate_size),
        device=device,
        dtype=torch.bfloat16,
    )
    quant_impl = FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8)
    quant_weights = quant_impl.quantize_weights(
        gemm1_weights, gemm2_weights, hidden_states
    )
    quant_inputs = quant_impl.quantize_inputs(hidden_states)

    routing_replay_out = torch.full(
        (num_tokens, top_k), -1, device=device, dtype=torch.int16
    )
    output = trtllm_fp8_block_scale_moe(
        routing_logits=routing_logits,
        routing_bias=routing_bias,
        hidden_states=quant_inputs["hidden_states"],
        hidden_states_scale=quant_inputs["hidden_states_scale"],
        gemm1_weights=quant_weights["gemm1_weights"],
        gemm1_weights_scale=quant_weights["gemm1_scales"],
        gemm2_weights=quant_weights["gemm2_weights"],
        gemm2_weights_scale=quant_weights["gemm2_scales"],
        num_experts=num_experts,
        top_k=top_k,
        n_group=1 if is_dsv3 else None,
        topk_group=1 if is_dsv3 else None,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=2.5 if is_dsv3 else None,
        routing_method_type=routing_method_type.value,
        use_shuffled_weight=True,
        weight_layout=WeightLayout.MajorK.value,
        enable_pdl=True,
        fp8_quantization_type=Fp8QuantizationType.MxFp8,
        activation_type=ActivationType.Relu2.value,
        routing_replay_out=routing_replay_out,
    )

    assert torch.isfinite(output).all()
    torch.testing.assert_close(
        routing_replay_out.long().sort(dim=-1).values,
        planted.sort(dim=-1).values,
        rtol=0,
        atol=0,
    )


def test_minimax2_single_cta_routing_replay_and_inverse_map(cache_permute_indices):
    """MiniMax2 128-expert top-4 at 16 tokens exercises mPtrRoutingReplayOut and
    mPtrPermutedIdxToExpandedIdx (via NVFP4 fused-finalize staged routing)."""
    from flashinfer.jit.fused_moe import gen_trtllm_gen_fused_moe_sm100_module

    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability not in [(10, 0), (10, 3)]:
        pytest.skip("MiniMax2 single-CTA routing specialization targets SM100/SM103.")

    torch.manual_seed(0)
    device = torch.device("cuda:0")
    num_tokens, hidden_size, intermediate_size = 16, 512, 512
    num_experts, top_k = 128, 4

    planted = torch.rand((num_tokens, num_experts), device=device).argsort(dim=-1)[
        :, :top_k
    ]
    routing_logits = -6.0 * torch.ones(
        (num_tokens, num_experts), device=device, dtype=torch.float32
    )
    routing_logits.scatter_(
        -1, planted, torch.full(planted.shape, 6.0, device=device, dtype=torch.float32)
    )
    routing_bias = torch.zeros(num_experts, device=device, dtype=torch.float32)

    hidden_states = torch.randn(
        (num_tokens, hidden_size), device=device, dtype=torch.bfloat16
    )
    gemm1_weights = torch.randn(
        (num_experts, intermediate_size, hidden_size),
        device=device,
        dtype=torch.bfloat16,
    )
    gemm2_weights = torch.randn(
        (num_experts, hidden_size, intermediate_size),
        device=device,
        dtype=torch.bfloat16,
    )
    quant_impl = FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8)
    quant_weights = quant_impl.quantize_weights(
        gemm1_weights, gemm2_weights, hidden_states
    )
    quant_inputs = quant_impl.quantize_inputs(hidden_states)

    routing_replay_out = torch.full(
        (num_tokens, top_k), -1, device=device, dtype=torch.int16
    )
    output = trtllm_fp8_block_scale_moe(
        routing_logits=routing_logits,
        routing_bias=routing_bias,
        hidden_states=quant_inputs["hidden_states"],
        hidden_states_scale=quant_inputs["hidden_states_scale"],
        gemm1_weights=quant_weights["gemm1_weights"],
        gemm1_weights_scale=quant_weights["gemm1_scales"],
        gemm2_weights=quant_weights["gemm2_weights"],
        gemm2_weights_scale=quant_weights["gemm2_scales"],
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=None,
        routing_method_type=RoutingMethodType.MiniMax2.value,
        use_shuffled_weight=True,
        weight_layout=WeightLayout.MajorK.value,
        enable_pdl=True,
        fp8_quantization_type=Fp8QuantizationType.MxFp8,
        activation_type=ActivationType.Relu2.value,
        routing_replay_out=routing_replay_out,
    )
    assert torch.isfinite(output).all()
    torch.testing.assert_close(
        routing_replay_out.long().sort(dim=-1).values,
        planted.sort(dim=-1).values,
        rtol=0,
        atol=0,
    )

    # Staged NVFP4 fused-finalize routing allocates permuted_idx_to_expanded_idx from logits
    # and returns it as the final element of the routing output list.
    packed_hs = torch.zeros(
        (num_tokens, hidden_size // 2), device=device, dtype=torch.uint8
    )
    hs_scale = torch.ones(
        (num_tokens, hidden_size // 16), device=device, dtype=torch.float8_e4m3fn
    )
    empty_idx = torch.empty(0, device=device, dtype=torch.int32)
    empty_w = torch.empty(0, device=device, dtype=torch.bfloat16)
    one_scalar = torch.ones(num_experts, device=device, dtype=torch.float32)
    staged_replay = torch.full(
        (num_tokens, top_k), -1, device=device, dtype=torch.int16
    )
    staged = (
        gen_trtllm_gen_fused_moe_sm100_module()
        .build_and_load()
        .trtllm_moe_run_routing_fp4_nvfp4_fused_finalize(
            routing_logits,
            routing_bias,
            empty_idx,
            empty_w,
            packed_hs,
            hs_scale,
            None,
            None,
            None,
            None,
            one_scalar,
            one_scalar,
            one_scalar,
            num_experts,
            top_k,
            None,
            None,
            intermediate_size,
            0,
            num_experts,
            1.0,
            RoutingMethodType.MiniMax2.value,
            True,
            [-1, -1],
            WeightLayout.MajorK.value,
            ActivationType.Swiglu.value,
            True,
            [],
            staged_replay,
        )
    )
    e2p = staged[1].flatten().long()
    padded_count = int(staged[6].item())
    p2e = staged[-1].long()
    assert torch.equal(
        p2e[e2p], torch.arange(num_tokens * top_k, device=device, dtype=torch.long)
    )
    unused = torch.ones(padded_count, device=device, dtype=torch.bool)
    unused[e2p] = False
    assert (p2e[:padded_count][unused] == -1).all()
    torch.testing.assert_close(
        staged_replay.long().sort(dim=-1).values,
        planted.sort(dim=-1).values,
        rtol=0,
        atol=0,
    )

    run_moe_test(
        num_tokens=num_tokens,
        hidden_size=1024,
        intermediate_size=intermediate_size,
        moe_impl=FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4),
        routing_config={
            "num_experts": num_experts,
            "top_k": top_k,
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": 1.0,
            "has_routing_bias": True,
            "routing_method_type": RoutingMethodType.MiniMax2,
            "compatible_moe_impls": [FP4Moe],
            "compatible_intermediate_size": [intermediate_size],
            "enable_autotune": False,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP4Moe],
        },
        activation_type=ActivationType.Swiglu,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.float32,
        routing_bias_dtype=torch.float32,
    )


def test_fp8_block_scale_moe_swiglu_oa_activation_param_validation():
    """FP8 block-scale OA params are scoped to the block-scale recipes with SwiGLU.

    MxFp8 applies them in the fused FC1 epilogue and DeepSeekFp8 in its separate
    activation kernel; every other quantization type, and every non-SwiGLU
    activation, would silently drop them.
    """
    kwargs = {
        "routing_logits": torch.empty((1, 1), dtype=torch.bfloat16),
        "routing_bias": None,
        "hidden_states": torch.empty((1, 1), dtype=torch.bfloat16),
        "hidden_states_scale": torch.empty((1, 1), dtype=torch.float32),
        "gemm1_weights": torch.empty((1, 2, 1), dtype=torch.bfloat16),
        "gemm1_weights_scale": torch.empty((1, 1, 1), dtype=torch.float32),
        "gemm2_weights": torch.empty((1, 1, 1), dtype=torch.bfloat16),
        "gemm2_weights_scale": torch.empty((1, 1, 1), dtype=torch.float32),
        "num_experts": 1,
        "top_k": 1,
        "n_group": None,
        "topk_group": None,
        "intermediate_size": 1,
        "local_expert_offset": 0,
        "local_num_experts": 1,
        "routed_scaling_factor": None,
        "routing_method_type": RoutingMethodType.Renormalize.value,
    }
    per_expert = torch.ones((1,), dtype=torch.float32)

    with pytest.raises(ValueError, match=r"Fp8QuantizationType\.MxFp8"):
        trtllm_fp8_block_scale_moe(
            **kwargs,
            fp8_quantization_type=Fp8QuantizationType.NoneFp8,
            activation_type=ActivationType.Swiglu.value,
            gemm1_alpha=per_expert,
        )

    with pytest.raises(ValueError, match=r"ActivationType\.Swiglu"):
        trtllm_fp8_block_scale_moe(
            **kwargs,
            fp8_quantization_type=Fp8QuantizationType.MxFp8,
            activation_type=ActivationType.Geglu.value,
            gemm1_clamp_limit=per_expert,
        )

    routed_kwargs = {
        key: value for key, value in kwargs.items() if key != "routing_logits"
    }
    routed_kwargs["topk_ids"] = torch.empty((1, 1), dtype=torch.int32)

    with pytest.raises(ValueError, match=r"Fp8QuantizationType\.MxFp8"):
        trtllm_fp8_block_scale_routed_moe(
            **routed_kwargs,
            fp8_quantization_type=Fp8QuantizationType.NoneFp8,
            activation_type=ActivationType.Swiglu.value,
            gemm1_beta=per_expert,
        )

    with pytest.raises(ValueError, match=r"ActivationType\.Swiglu"):
        trtllm_fp8_block_scale_routed_moe(
            **routed_kwargs,
            fp8_quantization_type=Fp8QuantizationType.DeepSeekFp8,
            activation_type=ActivationType.Geglu.value,
            gemm1_alpha=per_expert,
        )


def test_fp4_block_scale_deepseekv3_unfinalized_weight_dtype(cache_permute_indices):
    """Regression for #3595.

    With fp32 DeepSeekV3 routing logits and ``do_finalize=False``, the returned
    ``expert_weights`` must be bfloat16: the trtllm-gen routing kernel always
    emits bf16 expert weights, and the FP4 op returns that buffer verbatim.
    Before the fix the buffer was allocated with ``routing_logits.dtype`` (fp32),
    so callers received bf16 data mislabeled as fp32.
    """
    run_moe_test(
        num_tokens=128,
        hidden_size=1024,
        intermediate_size=1024,
        moe_impl=FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4),
        routing_config={
            "num_experts": 256,
            "top_k": 8,
            "padding": 8,
            "n_groups": 8,
            "top_k_groups": 4,
            "routed_scaling": 2.5,
            "has_routing_bias": True,
            "routing_method_type": RoutingMethodType.DeepSeekV3,
            "compatible_moe_impls": [FP4Moe],
            "compatible_intermediate_size": [1024],
            "compatible_activation_types": [ActivationType.Swiglu],
            "enable_autotune": False,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP4Moe],
        },
        activation_type=ActivationType.Swiglu,
        cache_permute_indices=cache_permute_indices,
        routing_logits_dtype=torch.float32,
        verify_unfinalized_weight_dtype=True,
    )


def test_fp8_block_scale_moe_fused_shared_experts_reject_ep():
    """Fused shared experts must reject expert-parallel (EP) configurations.

    The routing kernel maps a shared expert's global id ``num_experts + k`` to a
    weight row as ``global_id - local_expert_offset``, which only lands at the
    intended local slot when all routed experts are local. EP configurations
    (non-zero ``local_expert_offset`` or ``local_num_experts < num_experts``)
    must therefore raise instead of silently producing wrong results. The guard
    is a cheap host-side check, so this test does not require a GPU.
    """
    num_experts = 4
    base_kwargs = {
        "routing_logits": torch.empty((1, num_experts), dtype=torch.bfloat16),
        "routing_bias": None,
        "hidden_states": torch.empty((1, 1), dtype=torch.bfloat16),
        "hidden_states_scale": torch.empty((1, 1), dtype=torch.float32),
        "gemm1_weights": torch.empty((1, 2, 1), dtype=torch.bfloat16),
        "gemm1_weights_scale": torch.empty((1, 1, 1), dtype=torch.float32),
        "gemm2_weights": torch.empty((1, 1, 1), dtype=torch.bfloat16),
        "gemm2_weights_scale": torch.empty((1, 1, 1), dtype=torch.float32),
        "num_experts": num_experts,
        "top_k": 1,
        "n_group": None,
        "topk_group": None,
        "intermediate_size": 1,
        "routed_scaling_factor": None,
        "routing_method_type": RoutingMethodType.DeepSeekV3.value,
        "num_fused_shared_experts": 1,
    }

    # Non-zero local_expert_offset (this rank does not own the first expert).
    with pytest.raises(ValueError, match="expert parallelism"):
        trtllm_fp8_block_scale_moe(
            **base_kwargs, local_expert_offset=2, local_num_experts=num_experts
        )

    # Sharded experts: local_num_experts < num_experts.
    with pytest.raises(ValueError, match="expert parallelism"):
        trtllm_fp8_block_scale_moe(
            **base_kwargs, local_expert_offset=0, local_num_experts=num_experts // 2
        )


def test_fp4_block_scale_moe_fused_shared_experts_reject_ep():
    """FP4 sibling of the FP8 EP-rejection guard test above.

    Fused shared experts must reject expert-parallel (EP) configurations. The
    guard is a cheap host-side check, so this test does not require a GPU.
    """
    num_experts = 4
    base_kwargs = {
        "routing_logits": torch.empty((1, num_experts), dtype=torch.bfloat16),
        "routing_bias": None,
        "hidden_states": torch.empty((1, 2), dtype=torch.bfloat16),
        "hidden_states_scale": None,
        "gemm1_weights": torch.empty((1, 2, 1), dtype=torch.uint8),
        "gemm1_weights_scale": torch.empty((1, 1, 1), dtype=torch.float8_e4m3fn),
        "gemm1_bias": None,
        "gemm1_alpha": None,
        "gemm1_beta": None,
        "gemm1_clamp_limit": None,
        "gemm2_weights": torch.empty((1, 1, 1), dtype=torch.uint8),
        "gemm2_weights_scale": torch.empty((1, 1, 1), dtype=torch.float8_e4m3fn),
        "gemm2_bias": None,
        "output1_scale_scalar": None,
        "output1_scale_gate_scalar": None,
        "output2_scale_scalar": None,
        "num_experts": num_experts,
        "top_k": 1,
        "n_group": None,
        "topk_group": None,
        "intermediate_size": 1,
        "routed_scaling_factor": None,
        "routing_method_type": RoutingMethodType.DeepSeekV3.value,
        "num_fused_shared_experts": 1,
    }

    # Non-zero local_expert_offset (this rank does not own the first expert).
    with pytest.raises(ValueError, match="expert parallelism"):
        trtllm_fp4_block_scale_moe(
            **base_kwargs, local_expert_offset=2, local_num_experts=num_experts
        )

    # Sharded experts: local_num_experts < num_experts.
    with pytest.raises(ValueError, match="expert parallelism"):
        trtllm_fp4_block_scale_moe(
            **base_kwargs, local_expert_offset=0, local_num_experts=num_experts // 2
        )


def test_prims_ts_fp4_block_scale_moe_fused_shared_experts_reject_ep():
    """Prims-TS rejects fused shared experts with expert parallelism."""
    num_experts = 4
    base_kwargs = {
        "routing_logits": torch.empty((1, num_experts), dtype=torch.bfloat16),
        "routing_bias": None,
        "hidden_states": torch.empty((1, 2), dtype=torch.bfloat16),
        "hidden_states_scale": None,
        "gemm1_weights": torch.empty((1, 2, 1), dtype=torch.uint8),
        "gemm1_weights_scale": torch.empty((1, 1, 1), dtype=torch.float8_e4m3fn),
        "gemm1_bias": None,
        "gemm1_alpha": None,
        "gemm1_beta": None,
        "gemm1_clamp_limit": None,
        "gemm2_weights": torch.empty((1, 1, 1), dtype=torch.uint8),
        "gemm2_weights_scale": torch.empty((1, 1, 1), dtype=torch.float8_e4m3fn),
        "gemm2_bias": None,
        "output1_scale_scalar": None,
        "output1_scale_gate_scalar": None,
        "output2_scale_scalar": None,
        "num_experts": num_experts,
        "top_k": 1,
        "n_group": None,
        "topk_group": None,
        "intermediate_size": 1,
        "routed_scaling_factor": None,
        "routing_method_type": RoutingMethodType.DeepSeekV3.value,
        "num_fused_shared_experts": 1,
    }

    with pytest.raises(ValueError, match="expert parallelism"):
        prims_ts_fp4_block_scale_moe(
            **base_kwargs, local_expert_offset=2, local_num_experts=num_experts
        )

    with pytest.raises(ValueError, match="expert parallelism"):
        prims_ts_fp4_block_scale_moe(
            **base_kwargs, local_expert_offset=0, local_num_experts=num_experts // 2
        )


def test_fp4_block_scale_moe_pinned_4over6_requires_per_token_nvfp4():
    """A pinned recipe off the per-token NVFP4 path is refused, not dropped.

    Only the per-token NVFP4 kernel requantizes the GEMM2 input with a 4over6
    variant: the standard path's GEMM1 epilogue emits NVFP4 directly, and the
    MXFP8 per-token path requantizes to FP8. Host-side check, no GPU.
    """
    num_experts = 4
    kwargs = {
        "routing_logits": torch.empty((1, num_experts), dtype=torch.bfloat16),
        "routing_bias": None,
        "hidden_states": torch.empty((1, 2), dtype=torch.uint8),
        "hidden_states_scale": torch.empty((1, 1), dtype=torch.float8_e4m3fn),
        "gemm1_weights": torch.empty((num_experts, 2, 1), dtype=torch.uint8),
        "gemm1_weights_scale": torch.empty(
            (num_experts, 1, 1), dtype=torch.float8_e4m3fn
        ),
        "gemm1_bias": None,
        "gemm1_alpha": None,
        "gemm1_beta": None,
        "gemm1_clamp_limit": None,
        "gemm2_weights": torch.empty((num_experts, 1, 1), dtype=torch.uint8),
        "gemm2_weights_scale": torch.empty(
            (num_experts, 1, 1), dtype=torch.float8_e4m3fn
        ),
        "gemm2_bias": None,
        "output1_scale_scalar": None,
        "output1_scale_gate_scalar": None,
        "output2_scale_scalar": None,
        "num_experts": num_experts,
        "top_k": 1,
        "n_group": None,
        "topk_group": None,
        "intermediate_size": 1,
        "local_expert_offset": 0,
        "local_num_experts": num_experts,
        "routed_scaling_factor": None,
        "routing_method_type": RoutingMethodType.Renormalize.value,
        "per_token_scale": None,
    }
    with pytest.raises(ValueError, match="per_token_scale"):
        trtllm_fp4_block_scale_moe(**kwargs, nvfp4_4over6=NVFP44Over6Config())

    # MXFP8 activations with per-token scales take the FP8 requantization,
    # which never reads the recipe.
    kwargs["hidden_states"] = torch.empty((1, 2), dtype=torch.float8_e4m3fn)
    kwargs["per_token_scale"] = torch.ones((1,), dtype=torch.float32)
    with pytest.raises(ValueError, match="uint8"):
        trtllm_fp4_block_scale_moe(**kwargs, nvfp4_4over6=NVFP44Over6Config())


def test_fused_shared_experts_reject_non_deepseek_routing():
    """Fused shared experts must reject non-DeepSeekV3 routing.

    Only the DeepSeekV3 routing branch implements the fused shared-expert
    slots (the C++ runner rejects every other method). This guard is a cheap
    host-side check, so this test does not require a GPU. Routing replay with
    fused shared experts is covered by the GPU tests in
    ``test_trtllm_gen_routed_fused_moe.py``.
    """
    num_experts = 4
    fp8_kwargs = {
        "routing_logits": torch.empty((1, num_experts), dtype=torch.bfloat16),
        "routing_bias": None,
        "hidden_states": torch.empty((1, 1), dtype=torch.bfloat16),
        "hidden_states_scale": torch.empty((1, 1), dtype=torch.float32),
        "gemm1_weights": torch.empty((1, 2, 1), dtype=torch.bfloat16),
        "gemm1_weights_scale": torch.empty((1, 1, 1), dtype=torch.float32),
        "gemm2_weights": torch.empty((1, 1, 1), dtype=torch.bfloat16),
        "gemm2_weights_scale": torch.empty((1, 1, 1), dtype=torch.float32),
    }
    fp4_kwargs = {
        "routing_logits": torch.empty((1, num_experts), dtype=torch.bfloat16),
        "routing_bias": None,
        "hidden_states": torch.empty((1, 2), dtype=torch.bfloat16),
        "hidden_states_scale": None,
        "gemm1_weights": torch.empty((1, 2, 1), dtype=torch.uint8),
        "gemm1_weights_scale": torch.empty((1, 1, 1), dtype=torch.float8_e4m3fn),
        "gemm1_bias": None,
        "gemm1_alpha": None,
        "gemm1_beta": None,
        "gemm1_clamp_limit": None,
        "gemm2_weights": torch.empty((1, 1, 1), dtype=torch.uint8),
        "gemm2_weights_scale": torch.empty((1, 1, 1), dtype=torch.float8_e4m3fn),
        "gemm2_bias": None,
        "output1_scale_scalar": None,
        "output1_scale_gate_scalar": None,
        "output2_scale_scalar": None,
    }
    common_kwargs = {
        "num_experts": num_experts,
        "top_k": 1,
        "n_group": None,
        "topk_group": None,
        "intermediate_size": 1,
        "local_expert_offset": 0,
        "local_num_experts": num_experts,
        "routed_scaling_factor": None,
        "num_fused_shared_experts": 1,
    }

    for op, op_kwargs in (
        (trtllm_fp8_block_scale_moe, fp8_kwargs),
        (trtllm_fp4_block_scale_moe, fp4_kwargs),
    ):
        # Only DeepSeekV3 routing implements the fused shared-expert slots.
        for method in (
            RoutingMethodType.MiniMax2,
            RoutingMethodType.Renormalize,
            RoutingMethodType.LogitBiasSigmoidRenorm,
            RoutingMethodType.LogitBiasSigmoid,
        ):
            with pytest.raises(ValueError, match=r"only supported .* DeepSeekV3"):
                op(
                    **op_kwargs,
                    **common_kwargs,
                    routing_method_type=method.value,
                )


def test_routing_replay_out_rejects_undersized_dim0():
    """An undersized replay buffer must be rejected, not written out of bounds.

    Routing launches one block per token and writes row ``blockIdx.x``
    unconditionally, so ``dim0 < num_tokens`` is a device-side buffer overflow
    rather than a truncated result. Oversized buffers stay legal for CUDA-graph
    pre-allocation, hence the ``>=`` bound. Host-side check, so no GPU needed.
    """
    num_experts = 4
    num_tokens = 4
    top_k = 1
    fp8_kwargs = {
        "routing_logits": torch.empty((num_tokens, num_experts), dtype=torch.bfloat16),
        "routing_bias": None,
        "hidden_states": torch.empty((num_tokens, 1), dtype=torch.bfloat16),
        "hidden_states_scale": torch.empty((1, 1), dtype=torch.float32),
        "gemm1_weights": torch.empty((1, 2, 1), dtype=torch.bfloat16),
        "gemm1_weights_scale": torch.empty((1, 1, 1), dtype=torch.float32),
        "gemm2_weights": torch.empty((1, 1, 1), dtype=torch.bfloat16),
        "gemm2_weights_scale": torch.empty((1, 1, 1), dtype=torch.float32),
    }
    fp4_kwargs = {
        "routing_logits": torch.empty((num_tokens, num_experts), dtype=torch.bfloat16),
        "routing_bias": None,
        "hidden_states": torch.empty((num_tokens, 2), dtype=torch.bfloat16),
        "hidden_states_scale": None,
        "gemm1_weights": torch.empty((1, 2, 1), dtype=torch.uint8),
        "gemm1_weights_scale": torch.empty((1, 1, 1), dtype=torch.float8_e4m3fn),
        "gemm1_bias": None,
        "gemm1_alpha": None,
        "gemm1_beta": None,
        "gemm1_clamp_limit": None,
        "gemm2_weights": torch.empty((1, 1, 1), dtype=torch.uint8),
        "gemm2_weights_scale": torch.empty((1, 1, 1), dtype=torch.float8_e4m3fn),
        "gemm2_bias": None,
        "output1_scale_scalar": None,
        "output1_scale_gate_scalar": None,
        "output2_scale_scalar": None,
    }
    common_kwargs = {
        "num_experts": num_experts,
        "top_k": top_k,
        "n_group": None,
        "topk_group": None,
        "intermediate_size": 1,
        "local_expert_offset": 0,
        "local_num_experts": num_experts,
        "routed_scaling_factor": None,
        "routing_method_type": RoutingMethodType.DeepSeekV3.value,
    }

    for op, op_kwargs in (
        (trtllm_fp8_block_scale_moe, fp8_kwargs),
        (trtllm_fp4_block_scale_moe, fp4_kwargs),
    ):
        with pytest.raises(ValueError, match=r"dim0 must be >= num_tokens"):
            op(
                **op_kwargs,
                **common_kwargs,
                routing_replay_out=torch.empty(
                    (num_tokens - 1, top_k), dtype=torch.int16
                ),
            )


def test_fused_shared_experts_replay_width_is_routed_topk():
    """Replay ``dim1`` stays ``top_k`` when fused shared experts are enabled."""
    num_experts = 4
    top_k = 1
    kwargs = {
        "routing_logits": torch.empty((1, num_experts), dtype=torch.bfloat16),
        "routing_bias": None,
        "hidden_states": torch.empty((1, 1), dtype=torch.bfloat16),
        "hidden_states_scale": torch.empty((1, 1), dtype=torch.float32),
        "gemm1_weights": torch.empty((1, 2, 1), dtype=torch.bfloat16),
        "gemm1_weights_scale": torch.empty((1, 1, 1), dtype=torch.float32),
        "gemm2_weights": torch.empty((1, 1, 1), dtype=torch.bfloat16),
        "gemm2_weights_scale": torch.empty((1, 1, 1), dtype=torch.float32),
        "num_experts": num_experts,
        "top_k": top_k,
        "n_group": None,
        "topk_group": None,
        "intermediate_size": 1,
        "local_expert_offset": 0,
        "local_num_experts": num_experts,
        "routed_scaling_factor": None,
        "routing_method_type": RoutingMethodType.DeepSeekV3.value,
        "num_fused_shared_experts": 2,
    }
    with pytest.raises(ValueError, match="dim1 must equal top_k"):
        trtllm_fp8_block_scale_moe(
            **kwargs,
            routing_replay_out=torch.empty((1, top_k + 2), dtype=torch.int16),
        )


def test_fp4_block_scale_moe_fused_shared_experts_reject_routed_only_tensors():
    """Routed-only expert-major tensors must fail host-side, not OOB on the GPU.

    With ``num_fused_shared_experts > 0`` the batched GEMMs index batch entries up
    to ``local_num_experts + num_fused_shared_experts - 1``, so every expert-major
    tensor must carry the fused shared rows. The C++ launcher validates this in
    ``check_moe()`` before any MoE kernel launch; each case below truncates exactly
    one tensor to the routed-only extent and expects the host-side reject.
    """
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("These tests require TRTLLM FP4 MoE on SM100, SM103, or SM107.")

    device = torch.device("cuda")
    num_tokens = 2
    num_experts = 32
    num_fused_shared_experts = 1
    total_experts = num_experts + num_fused_shared_experts
    top_k = 8
    n_group, topk_group = 8, 4
    hidden_size = 256
    intermediate_size = 256
    sf_vec_size = 32  # bf16 activation x MxE2m1 weights

    # Tensor contents are irrelevant: every case throws in the host-side shape
    # validation before the MoE GEMMs consume any data.
    base_kwargs = {
        "routing_logits": torch.randn(
            num_tokens, num_experts, dtype=torch.float32, device=device
        ),
        "routing_bias": torch.zeros(num_experts, dtype=torch.bfloat16, device=device),
        "hidden_states": torch.zeros(
            num_tokens, hidden_size, dtype=torch.bfloat16, device=device
        ),
        "hidden_states_scale": None,
        "gemm1_weights": torch.zeros(
            total_experts,
            2 * intermediate_size,
            hidden_size // 2,
            dtype=torch.uint8,
            device=device,
        ),
        "gemm1_weights_scale": torch.zeros(
            total_experts,
            2 * intermediate_size,
            hidden_size // sf_vec_size,
            dtype=torch.float8_e4m3fn,
            device=device,
        ),
        "gemm1_bias": torch.zeros(
            total_experts, 2 * intermediate_size, dtype=torch.float32, device=device
        ),
        "gemm1_alpha": torch.ones(total_experts, dtype=torch.float32, device=device),
        "gemm1_beta": None,
        "gemm1_clamp_limit": None,
        "gemm2_weights": torch.zeros(
            total_experts,
            hidden_size,
            intermediate_size // 2,
            dtype=torch.uint8,
            device=device,
        ),
        "gemm2_weights_scale": torch.zeros(
            total_experts,
            hidden_size,
            intermediate_size // sf_vec_size,
            dtype=torch.float8_e4m3fn,
            device=device,
        ),
        "gemm2_bias": torch.zeros(
            total_experts, hidden_size, dtype=torch.float32, device=device
        ),
        "output1_scale_scalar": torch.ones(
            total_experts, dtype=torch.float32, device=device
        ),
        "output1_scale_gate_scalar": torch.ones(
            total_experts, dtype=torch.float32, device=device
        ),
        "output2_scale_scalar": torch.ones(
            total_experts, dtype=torch.float32, device=device
        ),
        "num_experts": num_experts,
        "top_k": top_k,
        "n_group": n_group,
        "topk_group": topk_group,
        "intermediate_size": intermediate_size,
        "local_expert_offset": 0,
        "local_num_experts": num_experts,
        "routed_scaling_factor": 2.5,
        "routing_method_type": RoutingMethodType.DeepSeekV3.value,
        "num_fused_shared_experts": num_fused_shared_experts,
    }

    routed_only_cases = [
        ("gemm1_weights", "gemm1 weights dim 0"),
        ("gemm2_weights", "gemm2 weights dim 0"),
        ("gemm1_weights_scale", "weight scale tensor too small"),
        ("output1_scale_scalar", "output1_scales_scalar dim 0"),
        ("output1_scale_gate_scalar", "output1_scales_gate_scalar dim 0"),
        ("output2_scale_scalar", "output2_scales_scalar dim 0"),
        ("gemm1_alpha", "gemm1_alpha must have shape"),
        ("gemm1_bias", "gemm1_bias dim 0"),
        ("gemm2_bias", "gemm2_bias dim 0"),
    ]
    for arg_name, match in routed_only_cases:
        kwargs = dict(base_kwargs)
        kwargs[arg_name] = kwargs[arg_name][:num_experts]
        with pytest.raises(RuntimeError, match=match):
            trtllm_fp4_block_scale_moe(**kwargs)


def _mxfp8_sparse_swiglu_case(cache_permute_indices):
    """Sparse MxFp8 MoE whose output column 0 is the SwiGLU of input columns 0, 1."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("These tests require TRTLLM FP8 MoE on SM100, SM103, or SM107.")

    num_experts = 64
    num_tokens = 8
    hidden_size = 512
    intermediate_size = 512
    top_k = 1
    padding = 8
    routing_method_type = RoutingMethodType.Renormalize
    weight_processing = {
        "use_shuffled_weight": True,
        "layout": WeightLayout.MajorK,
        "compatible_moe_impls": [FP8BlockScaleMoe],
    }

    hidden_states = torch.zeros(
        (num_tokens, hidden_size), device="cuda", dtype=torch.bfloat16
    )
    hidden_states[:, 0] = torch.tensor(
        [-3.0, -1.0, 0.25, 1.0, 3.0, -4.0, 2.0, 0.5],
        device="cuda",
        dtype=torch.bfloat16,
    )
    hidden_states[:, 1] = torch.tensor(
        [-3.0, -0.5, 0.75, 2.5, 4.0, 6.0, -8.0, 1.5],
        device="cuda",
        dtype=torch.bfloat16,
    )

    selected_experts = torch.arange(num_tokens, device="cuda", dtype=torch.long)
    expert_logits = torch.full(
        (num_tokens, num_experts), -80.0, device="cuda", dtype=torch.bfloat16
    )
    expert_logits[torch.arange(num_tokens, device="cuda"), selected_experts] = 80.0
    permute_info, scores = routing_reference_renormalize(
        expert_logits, top_k, num_experts, padding
    )

    gemm1_weights = torch.zeros(
        (num_experts, 2 * intermediate_size, hidden_size),
        device="cuda",
        dtype=torch.bfloat16,
    )
    gemm2_weights = torch.zeros(
        (num_experts, hidden_size, intermediate_size),
        device="cuda",
        dtype=torch.bfloat16,
    )
    for expert_idx in range(num_tokens):
        gemm1_weights[expert_idx, 0, 0] = 1.0
        gemm1_weights[expert_idx, intermediate_size, 1] = 1.0
        gemm2_weights[expert_idx, 0, 0] = 1.0

    moe_impl = FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8)
    moe_impl._cache_permute_indices = cache_permute_indices

    def per_expert(value):
        return torch.full((num_experts,), value, device="cuda", dtype=torch.float32)

    def run_case(gemm1_alpha=None, gemm1_beta=None, gemm1_clamp_limit=None):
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
            ActivationType.Swiglu,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=gemm1_clamp_limit,
        )

        output_ref, args_dequant = moe_impl.compute_reference(args)
        static_data = moe_impl.prepare_static_weights_for_kernel(
            args_dequant,
            args,
            gemm1_weights,
            gemm2_weights,
            hidden_size,
            intermediate_size,
            num_experts,
            weight_processing,
        )
        output_actual = moe_impl.call_moe(
            static_data,
            hidden_states,
            None,
            expert_logits=expert_logits,
            routing_bias=None,
            num_experts=num_experts,
            top_k=top_k,
            n_groups=None,
            top_k_groups=None,
            intermediate_size=intermediate_size,
            routed_scaling=None,
            routing_method_type=routing_method_type,
            do_finalize=True,
            activation_type=ActivationType.Swiglu,
            hidden_states_scale=inputs_data["hidden_states_scale"],
            hidden_states_quant=inputs_data["hidden_states"],
            enable_autotune=False,
            enable_pdl=True,
            gemm1_bias=None,
            gemm2_bias=None,
            gemm1_lora_delta=None,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=gemm1_clamp_limit,
            permute_info=permute_info,
            norm_topk_prob=True,
        )
        return output_ref, output_actual

    return hidden_states, per_expert, run_case


def test_mxfp8_block_scale_moe_swiglu_oa_activation_params(cache_permute_indices):
    """TRT-LLM Gen MxFp8 MoE applies raw fused FC1 SwiGLU OA params."""
    _, per_expert, run_case = _mxfp8_sparse_swiglu_case(cache_permute_indices)

    output_default_ref, output_default = run_case()
    output_noop_ref, output_noop = run_case(
        gemm1_alpha=per_expert(1.0), gemm1_clamp_limit=per_expert(1.0e9)
    )

    torch.testing.assert_close(output_default, output_default_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(output_noop, output_noop_ref, atol=1e-2, rtol=1e-2)
    assert torch.allclose(output_default, output_noop, atol=1e-2, rtol=1e-2)

    alpha = per_expert(1.702)
    beta = per_expert(1.0)
    clamp_limit = per_expert(2.0)
    output_oa_ref, output_oa = run_case(
        gemm1_alpha=alpha, gemm1_clamp_limit=clamp_limit
    )
    output_beta_oa_ref, output_beta_oa = run_case(
        gemm1_alpha=alpha, gemm1_beta=beta, gemm1_clamp_limit=clamp_limit
    )

    # Match the existing MXFP8xMXFP8 MoE test tolerance. This deterministic
    # identity-like setup still exercises MxFp8 quantization, block scales, and
    # the fused SwiGLU epilogue, so exact arithmetic parity is not expected.
    torch.testing.assert_close(output_oa, output_oa_ref, atol=1e-1, rtol=1e-1)
    torch.testing.assert_close(output_beta_oa, output_beta_oa_ref, atol=1e-1, rtol=1e-1)
    assert not torch.allclose(output_default, output_oa, atol=1e-2, rtol=1e-2)
    assert not torch.allclose(output_oa, output_beta_oa, atol=1e-2, rtol=1e-2)


def megatron_glu_reference(gate, linear, clamp_value, linear_offset):
    """Megatron-Core ``glu_inputs`` (``activation_func_clamp_value``, ``glu_linear_offset``) followed by SwiGLU."""
    gate = torch.minimum(gate, torch.full_like(gate, clamp_value))
    linear = torch.clamp(linear, min=-clamp_value, max=clamp_value) + linear_offset
    return torch.nn.functional.silu(gate) * linear


@pytest.mark.parametrize(
    ("clamp_value", "linear_offset"),
    [(2.0, 1.0), (7.0, 0.5)],
    ids=["clamp2-offset1", "clamp7-offset0.5"],
)
def test_mxfp8_block_scale_moe_matches_megatron_glu_clamp_offset(
    clamp_value, linear_offset, cache_permute_indices
):
    """``gemm1_clamp_limit=v, gemm1_beta=o, gemm1_alpha=1`` is Megatron's ``glu_inputs(v, o)``."""
    hidden_states, per_expert, run_case = _mxfp8_sparse_swiglu_case(
        cache_permute_indices
    )
    _, output = run_case(
        gemm1_alpha=per_expert(1.0),
        gemm1_beta=per_expert(linear_offset),
        gemm1_clamp_limit=per_expert(clamp_value),
    )

    linear = hidden_states[:, 0].float()
    gate = hidden_states[:, 1].float()
    activation = megatron_glu_reference(gate, linear, clamp_value, linear_offset)
    assert not torch.allclose(activation, torch.nn.functional.silu(gate) * linear)
    expected = torch.zeros_like(output, dtype=torch.bfloat16)
    expected[:, 0] = activation
    # GEMM2 consumes the activation as MXFP8, so round the reference the same way.
    expected_q, expected_sf = mxfp8_quantize(expected, False)
    expected = mxfp8_dequantize_host(
        expected_q.cpu().view(torch.uint8),
        expected_sf.cpu().view(torch.uint8).reshape(-1),
        False,
    )

    torch.testing.assert_close(
        output.float().cpu(), expected.float(), atol=1e-2, rtol=1e-2
    )


def test_dsfp8_block_scale_moe_swiglu_oa_activation_params(cache_permute_indices):
    """DeepSeekFp8 MoE applies the SwiGLU OA params in its unfused activation kernel.

    Unlike MxFp8 there is no fused FC1 epilogue here: the activation kernel reads the
    per-expert entries itself, resolving the local expert from the permuted token
    index. Random inputs are used instead of the near-identity setup of the MxFp8 test
    above, whose mostly-zero 128-element blocks degenerate under DeepSeek block scales.

    ``run_moe_test``'s dequantized reference applies alpha/beta/clamp itself, so a
    kernel that dropped them would not match it. FC1 outputs land around unit scale
    for this data generator, so a limit of 2.0 clamps a meaningful fraction of both
    halves rather than being a no-op.
    """
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("These tests require TRTLLM FP8 MoE on SM100, SM103, or SM107.")

    num_tokens = 64
    hidden_size = 512
    intermediate_size = 512
    routing_config = {
        "num_experts": 32,
        "top_k": 2,
        "padding": 8,
        "n_groups": None,
        "top_k_groups": None,
        "routed_scaling": None,
        "has_routing_bias": False,
        "routing_method_type": RoutingMethodType.Renormalize,
        "compatible_moe_impls": [FP8BlockScaleMoe],
        "compatible_intermediate_size": [intermediate_size],
        "enable_autotune": False,
    }
    weight_processing = {
        "use_shuffled_weight": True,
        "layout": WeightLayout.MajorK,
        "compatible_moe_impls": [FP8BlockScaleMoe],
    }
    num_experts = routing_config["num_experts"]

    def per_expert(value):
        return torch.full((num_experts,), value, device="cuda", dtype=torch.float32)

    run_moe_test(
        num_tokens,
        hidden_size,
        intermediate_size,
        FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_DEEPSEEK),
        routing_config,
        weight_processing,
        ActivationType.Swiglu,
        cache_permute_indices,
        gemm1_alpha=per_expert(1.702),
        gemm1_beta=per_expert(1.0),
        gemm1_clamp_limit=per_expert(2.0),
    )

    # Distinct values per expert: the reference applies each expert's own alpha, beta and
    # clamp, so an activation kernel that resolved the wrong expert for a row would not match.
    # Neighbouring experts get values far apart (a lookup off by one GEMM tile lands on a
    # neighbour), well beyond the FP8 block-scale tolerance of the comparison.
    expert_ids = torch.arange(num_experts, device="cuda", dtype=torch.float32)
    run_moe_test(
        num_tokens,
        hidden_size,
        intermediate_size,
        FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_DEEPSEEK),
        routing_config,
        weight_processing,
        ActivationType.Swiglu,
        cache_permute_indices,
        gemm1_alpha=0.5 + 0.5 * (expert_ids % 4),
        gemm1_beta=0.25 * (expert_ids % 3),
        gemm1_clamp_limit=1.0 + 1.0 * (expert_ids % 5),
    )


# ====================================================================================
# MoE LoRA: gemm1_lora_delta
# ====================================================================================
#
# These tests ride on the shared `run_moe_test` path: the delta is threaded
# through moe_args → run_moe_dequant (which applies it before SwiGlu) and the
# matching kernel argument, and the dequant reference vs kernel comparison
# uses the same `check_accuracy` tolerances as the rest of the suite.


def _build_w_ptr_table(weights, num_experts):
    """Pack LoRA weight banks into a [num_slices, num_experts] int64 base-pointer
    table (+ shared stride) for bgmv_moe_gemm1_lora_delta."""
    w_ptr = torch.zeros(len(weights), num_experts, dtype=torch.int64, device="cuda")
    stride = 0
    for s, w in enumerate(weights):
        stride = fill_w_ptr(w_ptr, w, num_experts, s)
    return w_ptr, stride


def _lora_skip_reason(
    moe_impl, activation_type, delta_mode, num_tokens, weight_processing
):
    if activation_type == ActivationType.Situ and (
        not isinstance(moe_impl, FP4Moe)
        or moe_impl.quant_mode != QuantMode.FP4_MXFP4_MXFP8
    ):
        return "SiTU LoRA coverage targets MXFP4 x MXFP8"
    if delta_mode == "performant" and not (
        num_tokens == 128
        and weight_processing["layout"] == WeightLayout.BlockMajorK
        and isinstance(moe_impl, (BF16Moe, FP8BlockScaleMoe))
    ):
        return "performant LoRA is covered on a reduced matrix"
    return None


def _lora_case_runs(kw):
    return (
        _lora_skip_reason(
            kw["moe_impl"],
            kw["activation_type"],
            kw["delta_mode"],
            kw["num_tokens"],
            kw["weight_processing"],
        )
        is None
    )


@moe_parametrize(
    {
        "num_tokens": [8, 128],
        "hidden_size": [1024],
        "intermediate_size": [1024],
        "moe_impl": [
            pytest.param(MxInt4BlockScaleMoe(), id="MxInt4xBf16"),
            pytest.param(BF16Moe(), id="BF16xBF16"),
            pytest.param(
                FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8),
                id="MxFp8",
            ),
            pytest.param(
                FP8BlockScaleMoe(
                    fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_DEEPSEEK
                ),
                id="DSFp8",
            ),
            pytest.param(
                FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4),
                id="NvFp4",
            ),
            pytest.param(
                FP4Moe(quant_mode=QuantMode.FP4_MXFP4_MXFP8),
                id="MxFp4xMxFp8",
            ),
            pytest.param(
                FP4Moe(quant_mode=QuantMode.FP4_MXFP4_Bf16),
                id="MxFp4xBf16",
            ),
        ],
        "routing_config": [
            pytest.param(
                {
                    "num_experts": 128,
                    "top_k": 8,
                    "padding": 8,
                    "n_groups": None,
                    "top_k_groups": None,
                    "routed_scaling": None,
                    "has_routing_bias": False,
                    "routing_method_type": RoutingMethodType.Renormalize,
                    "compatible_moe_impls": [
                        BF16Moe,
                        MxInt4BlockScaleMoe,
                        FP8BlockScaleMoe,
                        FP4Moe,
                    ],
                    "compatible_intermediate_size": [1024],
                    "enable_autotune": False,
                },
                id="Renorm",
            ),
        ],
        "weight_processing": [
            pytest.param(
                {
                    "use_shuffled_weight": True,
                    "layout": WeightLayout.BlockMajorK,
                    "compatible_moe_impls": [
                        BF16Moe,
                        MxInt4BlockScaleMoe,
                        FP8BlockScaleMoe,
                    ],
                    "compatible_gemm_backends": [
                        MoeGemmBackend.TRTLLM,
                        MoeGemmBackend.PRIMS_TS,
                    ],
                },
                id="Shuffled_BlockMajorK",
            ),
            pytest.param(
                {
                    "use_shuffled_weight": True,
                    "layout": WeightLayout.MajorK,
                    "compatible_moe_impls": [FP8BlockScaleMoe, FP4Moe],
                    "compatible_gemm_backends": [
                        MoeGemmBackend.TRTLLM,
                        MoeGemmBackend.PRIMS_TS,
                    ],
                },
                id="Shuffled_MajorK",
            ),
        ],
        "activation_type,alpha_value,beta_value": [
            pytest.param(ActivationType.Swiglu, None, None, id="Swiglu"),
            pytest.param(ActivationType.Situ, None, None, id="Situ"),
            pytest.param(ActivationType.Situ, 4.0, 25.0, id="Situ_kimi-k3"),
        ],
        "delta_mode": [
            pytest.param("fake", id="fake_delta"),
            pytest.param("real", id="real_delta"),
            pytest.param("performant", id="performant_delta"),
        ],
    },
    valid=_lora_case_runs,
)
def test_moe_lora_delta(
    num_tokens,
    hidden_size,
    intermediate_size,
    moe_impl,
    routing_config,
    weight_processing,
    activation_type,
    alpha_value,
    beta_value,
    delta_mode,
    moe_gemm_backend,
    cache_permute_indices,
):
    """MoE reference/kernel comparison with `gemm1_lora_delta` threaded through
    run_moe_test. `delta_mode` selects:
      * "fake": zero vs constant delta, so the test fails if LoRA is silently dropped;
      * "real": regular 2-slice delta built by bgmv_moe_gemm1_lora_delta inside run_moe_test;
      * "performant": shared-A + horizontally-fused-B delta via 1D [E] w_ptr tables."""
    # Kept at runtime: test_moe_situ_lora_large_token_bucket calls this directly.
    reason = _lora_skip_reason(
        moe_impl, activation_type, delta_mode, num_tokens, weight_processing
    )
    if reason:
        pytest.skip(reason)

    top_k = routing_config["top_k"]
    activation_kwargs = {
        name: torch.full(
            (routing_config["num_experts"],), value, device="cuda", dtype=torch.float32
        )
        for name, value in (("gemm1_alpha", alpha_value), ("gemm1_beta", beta_value))
        if value is not None
    }
    zero_delta = torch.zeros(
        num_tokens, top_k, 2 * intermediate_size, dtype=torch.bfloat16, device="cuda"
    )

    # Zero-delta baseline shared by all modes (proves the delta changes the output).
    zero_reference, _, _ = run_moe_test(
        num_tokens,
        hidden_size,
        intermediate_size,
        moe_impl,
        routing_config,
        weight_processing,
        activation_type,
        cache_permute_indices,
        gemm1_lora_delta=zero_delta,
        moe_gemm_backend=moe_gemm_backend,
        **activation_kwargs,
    )

    if delta_mode == "fake":
        delta = torch.full_like(zero_delta, 4)
        delta_reference, _, delta_args_dequant = run_moe_test(
            num_tokens,
            hidden_size,
            intermediate_size,
            moe_impl,
            routing_config,
            weight_processing,
            activation_type,
            cache_permute_indices,
            gemm1_lora_delta=delta,
            moe_gemm_backend=moe_gemm_backend,
            **activation_kwargs,
        )
        torch.testing.assert_close(delta_args_dequant.gemm1_lora_delta, delta)
        assert (delta_reference - zero_reference).abs().max().item() > 0.05
        return

    # Real / performant delta: built inside run_moe_test from the generated hidden + routing.
    num_experts = routing_config["num_experts"]
    rank, num_loras = 16, 4
    # Default SiTU attenuates the adapter effect; keep the nontrivial-output check.
    lora_scale = 2.0 if activation_type == ActivationType.Situ else 0.5
    torch.manual_seed(1234)
    lora_ids = torch.randint(
        0, num_loras, (num_tokens,), dtype=torch.int64, device="cuda"
    )
    lora_ids[num_tokens // 2 :] = -1  # some tokens have no adapter

    if delta_mode == "performant":
        a_shared = (
            torch.randn(
                num_loras,
                num_experts,
                rank,
                hidden_size,
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.02
        )
        b_fused = (
            torch.randn(
                num_loras,
                num_experts,
                2 * intermediate_size,
                rank,
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.02
        )
        w_ptr_a, stride_a = _build_w_ptr_table([a_shared], num_experts)
        w_ptr_b, stride_b = _build_w_ptr_table([b_fused], num_experts)
        w_ptr_a, w_ptr_b = (
            w_ptr_a.reshape(-1),
            w_ptr_b.reshape(-1),
        )  # drop slice dim -> [E]
    else:
        lora_a = [
            torch.randn(
                num_loras,
                num_experts,
                rank,
                hidden_size,
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.02
            for _ in range(2)
        ]
        lora_b = [
            torch.randn(
                num_loras,
                num_experts,
                intermediate_size,
                rank,
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.02
            for _ in range(2)
        ]
        w_ptr_a, stride_a = _build_w_ptr_table(lora_a, num_experts)
        w_ptr_b, stride_b = _build_w_ptr_table(lora_b, num_experts)

    real_reference, real_actual, real_args = run_moe_test(
        num_tokens,
        hidden_size,
        intermediate_size,
        moe_impl,
        routing_config,
        weight_processing,
        activation_type,
        cache_permute_indices,
        gemm1_lora_args={
            "w_ptr_a": w_ptr_a,
            "lora_stride_a": stride_a,
            "w_ptr_b": w_ptr_b,
            "lora_stride_b": stride_b,
            "lora_ids": lora_ids,
            "rank": rank,
            "scale": lora_scale,
        },
        moe_gemm_backend=moe_gemm_backend,
        **activation_kwargs,
    )

    # Sanity: delta is non-trivial and changes the output vs no LoRA.
    assert real_args.gemm1_lora_delta.abs().max().item() > 0
    assert (real_reference - zero_reference).abs().max().item() > 0.05
    # Kernel matches the dequant reference (delta injected on both sides).
    check_accuracy(real_reference, real_actual, **moe_impl.get_tolerances())


@pytest.mark.parametrize(
    "activation_type", [ActivationType.Swiglu, ActivationType.Situ]
)
def test_moe_situ_lora_large_token_bucket(cache_permute_indices, activation_type):
    # Exercise the throughput tiles against the independent dequantized reference.
    test_moe_lora_delta(
        num_tokens=4096,
        hidden_size=1024,
        intermediate_size=1024,
        moe_impl=FP4Moe(quant_mode=QuantMode.FP4_MXFP4_MXFP8),
        routing_config={
            "num_experts": 128,
            "top_k": 8,
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": None,
            "has_routing_bias": False,
            "routing_method_type": RoutingMethodType.Renormalize,
            "compatible_moe_impls": [FP4Moe],
            "compatible_intermediate_size": [1024],
            "enable_autotune": False,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP4Moe],
            "compatible_gemm_backends": [MoeGemmBackend.TRTLLM],
        },
        activation_type=activation_type,
        alpha_value=4.0 if activation_type == ActivationType.Situ else None,
        beta_value=25.0 if activation_type == ActivationType.Situ else None,
        delta_mode="fake",
        moe_gemm_backend=MoeGemmBackend.TRTLLM,
        cache_permute_indices=cache_permute_indices,
    )


# ---------------------------------------------------------------------------
# Device-side token count (num_active_tokens) on the FP8 block-scale and BF16 MoE
# ---------------------------------------------------------------------------
_NAT_FILL = 7.0
_NAT_QUANTS = ["mxfp8", "bf16"]


def _skip_unless_sm100_family():
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10]:
        pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.")


def _routed_num_active_tokens_case(
    quant, num_tokens, num_active, *, num_experts=64, top_k=8, seed=0, routing="ids"
):
    """A case for the device token count on the MXFP8 op (ReLU²), the DeepSeek FP8 op (SwiGLU)
    or the BF16 op (SwiGLU): ``num_experts`` experts with 16 local on this rank. ``routing`` is
    "ids" for the routed entries; "renormalize", "deepseek" or "deepseek_grouped" for the
    entries that route from logits. Rows at or beyond ``num_active`` carry stale routing that
    names a local expert, so a kernel that reads them does extra work and writes their rows. The
    last live row routes only to remote experts, so the finalize has to produce the zero row of
    a live token without a local expert."""
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    hidden_size, intermediate_size = 512, 512
    local_expert_offset, local_num_experts = 16, 16
    assert top_k <= local_expert_offset, "the remote-only row uses experts 0 .. top_k-1"

    routing_logits = torch.randn((num_tokens, num_experts), device=device).to(
        torch.bfloat16
    )
    hidden_states = torch.randn((num_tokens, hidden_size), device=device).to(
        torch.bfloat16
    )
    common = dict(
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=local_expert_offset,
        local_num_experts=local_num_experts,
        routed_scaling_factor=None,
        routing_method_type=RoutingMethodType.Renormalize.value,
        use_shuffled_weight=True,
        enable_pdl=True,
    )
    columnar = {}  # tensors whose tokens run along dim 1
    if quant in ("mxfp8", "deepseek_fp8"):
        mxfp8 = quant == "mxfp8"
        # FC1 is [E, I, H] for ReLU² and [E, 2I, H] for the DeepSeek op's SwiGLU.
        gemm1_weights = torch.randn(
            (
                num_experts,
                intermediate_size if mxfp8 else 2 * intermediate_size,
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
        quant_impl = FP8BlockScaleMoe(
            fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8
            if mxfp8
            else QuantMode.FP8_BLOCK_SCALE_DEEPSEEK
        )
        quant_weights = quant_impl.quantize_weights(
            gemm1_weights, gemm2_weights, hidden_states
        )
        quant_inputs = quant_impl.quantize_inputs(hidden_states)
        local_slice = slice(
            local_expert_offset, local_expert_offset + local_num_experts
        )
        ops = (trtllm_fp8_block_scale_routed_moe, trtllm_fp8_block_scale_moe)
        rows = dict(hidden_states=quant_inputs["hidden_states"])
        # MXFP8 scales are [tokens, hidden / 32], DeepSeek FP8 scales [hidden / 128, tokens].
        (rows if mxfp8 else columnar)["hidden_states_scale"] = quant_inputs[
            "hidden_states_scale"
        ]
        common.update(
            routing_bias=None,
            gemm1_weights=quant_weights["gemm1_weights"][local_slice].contiguous(),
            gemm1_weights_scale=quant_weights["gemm1_scales"][local_slice].contiguous(),
            gemm2_weights=quant_weights["gemm2_weights"][local_slice].contiguous(),
            gemm2_weights_scale=quant_weights["gemm2_scales"][local_slice].contiguous(),
            weight_layout=WeightLayout.MajorK.value,
        )
        if mxfp8:
            common.update(
                fp8_quantization_type=Fp8QuantizationType.MxFp8,
                activation_type=ActivationType.Relu2.value,
            )
        else:
            common.update(
                fp8_quantization_type=Fp8QuantizationType.DeepSeekFp8,
                use_shuffled_weight=False,
            )
    else:
        # The BF16 kernels take the block layout (128-byte blocks along K). The weight values are
        # arbitrary: every check below compares the op with itself.
        def block_layout_weights(rows_per_expert, cols):
            weights = torch.randn(
                (local_num_experts, rows_per_expert, cols), device=device
            ).to(torch.bfloat16)
            return torch.stack(
                [convert_to_block_layout(w.view(torch.uint8), 128) for w in weights]
            ).view(torch.bfloat16)

        ops = (trtllm_bf16_routed_moe, trtllm_bf16_moe)
        rows = dict(hidden_states=hidden_states)
        common.update(
            gemm1_weights=block_layout_weights(2 * intermediate_size, hidden_size),
            gemm2_weights=block_layout_weights(hidden_size, intermediate_size),
        )

    if routing == "ids":
        op = ops[0]
        permute_info, expert_weights_full = routing_reference_renormalize(
            routing_logits, top_k, num_experts, 8
        )
        topk_ids = permute_info["topKIndices"].to(torch.int32)
        expert_weights = expert_weights_full.view(num_tokens, num_experts)[
            torch.arange(num_tokens, device=device).unsqueeze(1), topk_ids
        ].to(torch.bfloat16)
        # The last live row routes to experts 0 .. top_k-1, all on another rank.
        topk_ids[num_active - 1] = torch.arange(top_k, device=device, dtype=torch.int32)
        # Stale rows beyond the live prefix route to a local expert; they must not be read.
        topk_ids[num_active:] = local_expert_offset
        rows["topk_ids"] = pack_topk_for_routed_moe(topk_ids, expert_weights)
    else:
        op = ops[1]
        common.setdefault("routing_bias", None)
        if routing != "renormalize":
            # DeepSeek-V3 routing: without groups it is the sigmoid-and-bias policy of the
            # custom routing kernels, with 8 groups the DeepSeek routing kernel. A zero bias
            # keeps the scores the logits' sigmoid.
            grouped = routing == "deepseek_grouped"
            routing_logits = routing_logits.float()
            common.update(
                routing_method_type=RoutingMethodType.DeepSeekV3.value,
                n_group=8 if grouped else 1,
                topk_group=4 if grouped else 1,
                routed_scaling_factor=2.5,
                routing_bias=torch.zeros(
                    num_experts, device=device, dtype=torch.bfloat16
                ),
            )
        # The same two rows as with ids, stated in logits: the last live row prefers experts
        # 0 .. top_k-1, the stale rows the first top_k local experts.
        routing_logits[num_active - 1] = -50.0
        routing_logits[num_active - 1, :top_k] = 50.0
        routing_logits[num_active:] = -50.0
        routing_logits[
            num_active:, local_expert_offset : local_expert_offset + top_k
        ] = 50.0
        rows["routing_logits"] = routing_logits

    return dict(
        op=op,
        rows=rows,
        columnar=columnar,
        num_tokens=num_tokens,
        num_active=num_active,
        hidden_size=hidden_size,
        count=torch.tensor([num_active], dtype=torch.int32, device=device),
        common=common,
        device=device,
    )


def _routed_call(case, output_dtype, rows=None, **overrides):
    """Run the case's kernel on its first ``rows`` rows (all when None) into a pre-filled output
    of ``output_dtype``."""
    n = case["num_tokens"] if rows is None else rows
    out = torch.full(
        (n, case["hidden_size"]), _NAT_FILL, dtype=output_dtype, device=case["device"]
    )
    result = case["op"](
        **{name: tensor[:n].contiguous() for name, tensor in case["rows"].items()},
        **{
            name: tensor[:, :n].contiguous()
            for name, tensor in case["columnar"].items()
        },
        output=out,
        **dict(case["common"], **overrides),
    )
    assert result is out
    return out


def _routed_check(case, out, ref):
    """The contract: live rows match the unbounded kernel, rows past the count are untouched,
    and a live row without a local expert is zeroed. A zero or negative count has no live row,
    so every row is untouched."""
    n = max(case["num_active"], 0)
    if n > 0:
        live = out[:n].to(torch.bfloat16).to(torch.float)
        close = torch.isclose(ref.to(torch.float), live, atol=1e-2, rtol=1e-2)
        mismatch_pct = (~close).float().mean().item() * 100
        assert mismatch_pct < 10, f"Mismatch percentage is {mismatch_pct:.2f}%"
        assert torch.equal(out[n - 1], torch.zeros_like(out[n - 1])), (
            "live row without a local expert"
        )
    assert torch.equal(out[n:], torch.full_like(out[n:], _NAT_FILL)), (
        "rows past the count written"
    )


@pytest.mark.parametrize("quant", _NAT_QUANTS)
@pytest.mark.parametrize(
    "num_tokens,num_active,num_experts,top_k,use_autotune",
    [
        (64, 40, 64, 8, False),
        (64, 40, 64, 12, False),
        (1024, 700, 64, 8, False),
        (1024, 700, 64, 8, True),
        (64, 0, 64, 8, False),
        (64, -5, 64, 8, False),
        (12, 7, 256, 8, False),
        (40, 30, 256, 8, False),
        (40, 12, 256, 8, False),
        (40, 0, 256, 8, False),
    ],
)
def test_routed_moe_num_active_tokens(
    quant, num_tokens, num_active, num_experts, top_k, use_autotune
):
    """Routed MXFP8 and BF16 MoE with a device token count: rows at or beyond it carry stale
    local ids and are ignored and left untouched, the live rows match the unbounded call, and
    the fp32 output is the bf16 output's accumulation before its final rounding.

    With 64 experts: (64, 40) runs the ordered small-batch finalize at top-k 8 and the split
    small-batch finalize at top-k 12; (1024, 700) the warp-per-token finalize on its persistent
    grid, once plain and once under autotuning, which runs the tuner's runner with the count; a
    zero count (a rank without live tokens inside a replayed graph) and a negative one, clamped
    to zero, leave every row untouched.

    With 256 experts and top-k 8 the routing is one of the single-launch small-batch kernels:
    (12, 7) the single-CTA kernel; 40 rows the 2-CTA cluster kernel, whose second CTA owns rows
    20 .. 39, with live rows in both CTAs (30), in the first only (12) and in neither (0)."""
    _skip_unless_sm100_family()
    case = _routed_num_active_tokens_case(
        quant, num_tokens, num_active, num_experts=num_experts, top_k=top_k
    )
    n = max(num_active, 0)
    ref = _routed_call(case, torch.bfloat16, rows=n) if n > 0 else None
    with autotune(True) if use_autotune else nullcontext():
        out_bf16 = _routed_call(case, torch.bfloat16, num_active_tokens=case["count"])
        out_fp32 = _routed_call(case, torch.float32, num_active_tokens=case["count"])
    torch.cuda.synchronize()
    _routed_check(case, out_bf16, ref)
    _routed_check(case, out_fp32, ref)
    assert torch.equal(out_fp32[:n].to(torch.bfloat16), out_bf16[:n])


@pytest.mark.parametrize(
    "quant,routing,num_tokens,num_active,num_experts",
    [
        ("mxfp8", "renormalize", 64, 40, 64),
        ("bf16", "renormalize", 1024, 700, 64),
        ("mxfp8", "deepseek", 40, 30, 256),
        ("bf16", "deepseek", 12, 7, 256),
        ("bf16", "deepseek_grouped", 40, 30, 256),
        ("deepseek_fp8", "ids", 64, 40, 64),
    ],
)
def test_moe_num_active_tokens_from_logits_and_deepseek_fp8(
    quant, routing, num_tokens, num_active, num_experts
):
    """The same contract on the entries that route from logits and on the DeepSeek FP8 op.

    From logits the routing kernels score the live rows only: Renormalize at 64 and at 1024
    rows; DeepSeek-V3 routing without groups at the 256-expert, top-8 shape of the single-launch
    small-batch kernels (40 rows the 2-CTA kernel, 12 rows the single-CTA one) and with 8
    groups, which runs the DeepSeek routing kernel. The routed DeepSeek FP8 case runs the
    activation kernel that requantizes the live rows between the two GEMMs."""
    _skip_unless_sm100_family()
    case = _routed_num_active_tokens_case(
        quant, num_tokens, num_active, num_experts=num_experts, routing=routing
    )
    ref = _routed_call(case, torch.bfloat16, rows=num_active)
    out_bf16 = _routed_call(case, torch.bfloat16, num_active_tokens=case["count"])
    out_fp32 = _routed_call(case, torch.float32, num_active_tokens=case["count"])
    torch.cuda.synchronize()
    _routed_check(case, out_bf16, ref)
    _routed_check(case, out_fp32, ref)
    assert torch.equal(out_fp32[:num_active].to(torch.bfloat16), out_bf16[:num_active])


@pytest.mark.parametrize("quant", _NAT_QUANTS)
@pytest.mark.parametrize(
    "num_tokens,first,second,num_experts",
    [(1024, 700, 300, 64), (40, 30, 12, 256)],
)
def test_routed_moe_num_active_tokens_cuda_graph_replay(
    quant, num_tokens, first, second, num_experts
):
    """One captured graph replayed at two counts over rewritten inputs: each replay equals the
    eager bounded call, rows between the second and the first count keep the first replay's
    values, rows past the first count keep the fill. The count is the fixed-address int32 scalar
    the API is for. The 40-row shape replays the 2-CTA small-batch routing kernel, whose second
    CTA has live rows at the first count and none at the second."""
    _skip_unless_sm100_family()
    case = _routed_num_active_tokens_case(
        quant, num_tokens, first, num_experts=num_experts
    )
    out = torch.full(
        (num_tokens, case["hidden_size"]), _NAT_FILL, dtype=torch.float32, device="cuda"
    )

    def captured_call():
        result = case["op"](
            **case["rows"],
            output=out,
            num_active_tokens=case["count"],
            **case["common"],
        )
        assert result is out

    for _ in range(2):  # runner construction and allocator warm-up outside the capture
        captured_call()
    torch.cuda.synchronize()
    out.fill_(_NAT_FILL)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_call()
    torch.cuda.synchronize()

    def rewrite_inputs(seed, num_active):
        fresh = _routed_num_active_tokens_case(
            quant, num_tokens, num_active, num_experts=num_experts, seed=seed
        )
        for name, tensor in case["rows"].items():
            tensor.copy_(fresh["rows"][name])
        case["count"].fill_(num_active)
        case["num_active"] = num_active

    rewrite_inputs(1, first)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(
        out, _routed_call(case, torch.float32, num_active_tokens=case["count"])
    )
    after_first = out.clone()

    rewrite_inputs(2, second)
    graph.replay()
    torch.cuda.synchronize()
    expected = _routed_call(case, torch.float32, num_active_tokens=case["count"])
    assert torch.equal(out[:second], expected[:second])
    assert torch.equal(out[second:], after_first[second:])


@pytest.mark.parametrize("quant", _NAT_QUANTS)
def test_routed_moe_num_active_tokens_zero_dim_count(quant):
    """A zero-dimensional count is the same scalar as a one-element vector."""
    _skip_unless_sm100_family()
    case = _routed_num_active_tokens_case(quant, 64, 40)
    expected = _routed_call(case, torch.bfloat16, num_active_tokens=case["count"])
    out = _routed_call(
        case, torch.bfloat16, num_active_tokens=case["count"].reshape(())
    )
    torch.cuda.synchronize()
    assert torch.equal(out, expected)


@pytest.mark.parametrize("quant", _NAT_QUANTS)
@pytest.mark.parametrize(
    "bad_count,message",
    [
        (lambda count: count.cpu(), "Invalid device of num_active_tokens"),
        (lambda count: count.to(torch.int64), "Invalid dtype of num_active_tokens"),
        (lambda count: count.repeat(2), "Invalid shape of num_active_tokens"),
    ],
    ids=["cpu", "int64", "two_elements"],
)
def test_routed_moe_num_active_tokens_rejections(quant, bad_count, message):
    """The count is validated before any kernel work."""
    _skip_unless_sm100_family()
    case = _routed_num_active_tokens_case(quant, 64, 40)
    with pytest.raises(ValueError, match=message):
        _routed_call(case, torch.bfloat16, num_active_tokens=bad_count(case["count"]))


def test_moe_num_active_tokens_rejects_num_sms():
    """The SM-capped Cake MXFP8 route does not take num_active_tokens."""
    _skip_unless_sm100_family()
    case = _routed_num_active_tokens_case("mxfp8", 64, 40, routing="renormalize")
    with pytest.raises(ValueError, match="num_sms does not take num_active_tokens"):
        case["op"](
            **case["rows"],
            num_active_tokens=case["count"],
            num_sms=64,
            **case["common"],
        )
