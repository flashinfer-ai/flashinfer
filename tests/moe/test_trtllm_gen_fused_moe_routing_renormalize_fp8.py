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

import pytest
import torch

from flashinfer import shuffle_matrix_a
from flashinfer.fused_moe import (
    reorder_rows_for_gated_act_gemm,
    trtllm_fp8_per_channel_scale_moe,
    trtllm_fp8_per_channel_scale_routed_moe,
)
from flashinfer.utils import get_compute_capability
from tests.moe.trtllm_gen_fused_moe_utils import (
    ActivationType,
    FP8BlockScaleMoe,
    FP8PerChannelMoe,
    FP8PerTensorMoe,
    QuantMode,
    RENORMALIZE_ACTIVATION_TYPES,
    RENORMALIZE_HIDDEN_SIZES,
    RENORMALIZE_INTERMEDIATE_SIZES,
    RENORMALIZE_NUM_TOKENS,
    RENORMALIZE_PAIRWISE,
    RENORMALIZE_REGULAR,
    RENORMALIZE_ROUTING_CONFIGS,
    RENORMALIZE_ROUTING_LOGITS_DTYPES,
    RENORMALIZE_WEIGHT_PROCESSING,
    RENORMALIZE_ZERO_HIDDEN_STATES,
    RoutingMethodType,
    WeightLayout,
    moe_parametrize,
    run_moe_test,
)

pytestmark = pytest.mark.long_running


@pytest.fixture(scope="module")
def cache_permute_indices():
    return {}


MOE_IMPLS = [
    pytest.param(
        FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_DEEPSEEK),
        id="FP8_Block_DeepSeek",
    ),
    pytest.param(
        FP8BlockScaleMoe(fp8_quantization_type=QuantMode.FP8_BLOCK_SCALE_MXFP8),
        id="FP8_Block_MxFp8",
    ),
    pytest.param(FP8PerTensorMoe(), id="FP8_Tensor"),
]


@moe_parametrize(
    {
        "zero_hidden_states": RENORMALIZE_ZERO_HIDDEN_STATES,
        "num_tokens": RENORMALIZE_NUM_TOKENS,
        "hidden_size": RENORMALIZE_HIDDEN_SIZES,
        "intermediate_size": RENORMALIZE_INTERMEDIATE_SIZES,
        "moe_impl": MOE_IMPLS,
        "routing_config": RENORMALIZE_ROUTING_CONFIGS,
        "weight_processing": RENORMALIZE_WEIGHT_PROCESSING,
        "activation_type": RENORMALIZE_ACTIVATION_TYPES,
        "routing_logits_dtype": RENORMALIZE_ROUTING_LOGITS_DTYPES,
    },
    regular=RENORMALIZE_REGULAR,
    pairwise=RENORMALIZE_PAIRWISE,
)
def test_renormalize_routing(
    num_tokens,
    hidden_size,
    intermediate_size,
    moe_impl,
    routing_config,
    weight_processing,
    activation_type,
    cache_permute_indices,
    routing_logits_dtype,
    zero_hidden_states,
):
    """Test Renormalize routing configurations."""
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
        zero_hidden_states=zero_hidden_states,
    )


@moe_parametrize(
    {
        "num_tokens": [8, 768, 3072],
        "hidden_size": [1024],
        "intermediate_size": [384, 512, 768, 1024],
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
                    "compatible_moe_impls": [FP8PerChannelMoe],
                    "compatible_intermediate_size": [384, 512, 768, 1024],
                    "enable_autotune": True,
                },
                id="Renorm_128e",
            ),
        ],
        "activation_type": [
            pytest.param(ActivationType.Swiglu, id="Swiglu"),
            pytest.param(ActivationType.Relu2, id="Relu2"),
        ],
    },
    regular=lambda kw: kw["num_tokens"] != 768 and kw["intermediate_size"] == 768,
)
def test_fp8_per_channel_renormalize(
    num_tokens,
    hidden_size,
    intermediate_size,
    routing_config,
    activation_type,
    cache_permute_indices,
):
    run_moe_test(
        num_tokens,
        hidden_size,
        intermediate_size,
        FP8PerChannelMoe(),
        routing_config,
        {
            "use_shuffled_weight": True,
            "layout": WeightLayout.MajorK,
            "compatible_moe_impls": [FP8PerChannelMoe],
        },
        activation_type,
        cache_permute_indices,
    )


@pytest.mark.parametrize(
    "scalar",
    [None, "output1_scale_scalar", "output1_scale_gate_scalar", "output2_scale_scalar"],
)
@pytest.mark.parametrize(
    "activation_type",
    [
        pytest.param(ActivationType.Swiglu, id="Swiglu"),
        pytest.param(ActivationType.Relu2, id="Relu2"),
    ],
)
@pytest.mark.parametrize("routed", [False, True], ids=["logits", "routed"])
def test_fp8_per_channel_applies_output_scalars(routed, activation_type, scalar):
    """Each per-expert output scalar scales the result as in the FP8 per-tensor MoE;
    ``None`` scalars mean 1."""
    if get_compute_capability(torch.device("cuda"))[0] != 10:
        pytest.skip("FP8 per-channel MoE requires SM100-family GPUs.")
    num_tokens, hidden_size, intermediate_size, num_experts, top_k = 37, 1024, 512, 8, 2
    gated = activation_type == ActivationType.Swiglu
    rows = (2 if gated else 1) * intermediate_size
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0)

    def randn(*shape):
        return torch.randn(*shape, device=device, generator=generator)

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    # FC1 rows are [up; gate] for a gated activation.
    w1 = randn(num_experts, rows, hidden_size).to(torch.float8_e4m3fn)
    w2 = randn(num_experts, hidden_size, intermediate_size).to(torch.float8_e4m3fn)
    w1_scale = (0.75 + 0.5 * rand(num_experts, rows)) / hidden_size**0.5
    w2_scale = (0.75 + 0.5 * rand(num_experts, hidden_size)) / intermediate_size**0.5
    x = randn(num_tokens, hidden_size).to(torch.float8_e4m3fn)
    x_scale = 0.75 + 0.5 * rand(num_tokens, 1)
    logits = randn(num_tokens, num_experts)
    names = (
        "output1_scale_scalar",
        "output1_scale_gate_scalar",
        "output2_scale_scalar",
    )
    scalars = {
        name: None if scalar is None else torch.ones(num_experts, device=device)
        for name in names
    }
    if scalar is not None:
        # A different factor per expert, below and above one.
        scalars[scalar] = torch.linspace(0.5, 2.0, num_experts, device=device)

    def shuffle_rows(t, gated_rows):
        if gated_rows:
            t = reorder_rows_for_gated_act_gemm(t)
        return shuffle_matrix_a(t, 128)

    def shuffle_weights(w, gated_rows):
        return torch.stack(
            [shuffle_rows(e.view(torch.uint8), gated_rows) for e in w]
        ).view(torch.float8_e4m3fn)

    def shuffle_scales(scale, gated_rows):
        return torch.stack(
            [shuffle_rows(e.unsqueeze(-1), gated_rows).squeeze(-1) for e in scale]
        )

    topk_logits, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(topk_logits, dim=-1)
    common = dict(
        routing_bias=None,
        hidden_states=x,
        hidden_states_scale=x_scale,
        gemm1_weights=shuffle_weights(w1, gated),
        gemm1_per_channel_weight_scale=shuffle_scales(w1_scale, gated),
        gemm2_weights=shuffle_weights(w2, False),
        gemm2_per_channel_weight_scale=shuffle_scales(w2_scale, False),
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=None,
        routing_method_type=RoutingMethodType.Renormalize.value,
        activation_type=activation_type.value,
        **scalars,
    )
    if routed:
        packed = (topk_ids.to(torch.int32) << 16) | topk_weights.to(
            torch.bfloat16
        ).view(torch.int16).to(torch.int32)
        output = trtllm_fp8_per_channel_scale_routed_moe(topk_ids=packed, **common)
    else:
        output = trtllm_fp8_per_channel_scale_moe(
            routing_logits=logits, use_routing_scales_on_input=False, **common
        )

    def reference(o1, o1g, o2):
        # fp64 MoE with the per-tensor kernels' meaning of the scalars: the gate
        # scale inside the activation, the FC1 output scale on its output.
        hidden = x.double() * x_scale.double()
        out = torch.zeros(num_tokens, hidden_size, dtype=torch.float64, device=device)
        for e in range(num_experts):
            tok, slot = (topk_ids == e).nonzero(as_tuple=True)
            fc1 = hidden[tok] @ (w1[e].double() * w1_scale[e].double()[:, None]).t()
            if gated:
                up, gate = fc1[:, :intermediate_size], fc1[:, intermediate_size:]
                act = torch.nn.functional.silu(o1g[e] * gate) * (o1[e] * up)
            else:
                act = o1[e] * torch.relu(o1g[e] * fc1).square()
            fc2 = act @ (w2[e].double() * w2_scale[e].double()[:, None]).t()
            out.index_add_(0, tok, o2[e] * fc2 * topk_weights[tok, slot, None].double())
        return out

    def rel_l2(a, b):
        return float((a.double() - b).norm() / b.norm())

    ones = torch.ones(num_experts, dtype=torch.float64, device=device)
    expected = reference(
        *(ones if scalars[name] is None else scalars[name].double() for name in names)
    )
    if scalar is not None:
        # The scalar moves the result well beyond the tolerance, so dropping it fails.
        assert rel_l2(reference(ones, ones, ones), expected) > 0.3
    # FC1's output is requantized to FP8 per row before FC2.
    assert rel_l2(output.float(), expected) < 0.1
