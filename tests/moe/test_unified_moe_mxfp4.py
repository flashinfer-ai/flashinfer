"""
Copyright (c) 2026 by FlashInfer team.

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

from flashinfer.autotuner import autotune
from flashinfer.fp4_quantization import fp4_quantize
from flashinfer.fused_moe import (
    # Typed activation values
    GeGLU,
    ReLU2,
    SiTU,
    SwiGLU,
    # Unified configs, packs, and runners
    BackendOptions,
    ExecutionConfig,
    ExpertConfig,
    MoEActivationPack,
    MoEConfig,
    MoELayer,
    MoEWeightPack,
    QuantConfig,
    QuantFormat,
    RoutingConfig,
    RoutingInputMode,
    RoutingMethodType,
    TrtllmFp4Config,
    TrtllmFp4RoutedRunner,
    trtllm_fp4_block_scale_moe,
)
from flashinfer.fused_moe.core import (
    _maybe_get_cached_w3_w1_permute_indices,
    get_w2_permute_indices_with_cache,
)
from flashinfer.quantization.fp4_quantization import block_scale_interleave
from flashinfer.utils import get_compute_capability
from tests.moe.test_cute_dsl_fused_moe import (
    check_accuracy,
    compute_reference_moe_fp4,
)
from tests.moe.utils import quant_id


def _sm100_family() -> bool:
    return torch.cuda.is_available() and get_compute_capability(
        torch.device("cuda")
    ) in ((10, 0), (10, 3), (10, 7))


pytestmark = pytest.mark.skipif(
    not _sm100_family(),
    reason="TRTLLM MXFP4 unified tests require SM100, SM103, or SM107",
)


def _xfail_w4a16_sm103(variant: QuantConfig) -> None:
    if variant.pair == (QuantFormat.MXFP4, QuantFormat.BF16) and get_compute_capability(
        torch.device("cuda")
    ) == (10, 3):
        pytest.xfail("TRTLLM MXFP4×BF16 is currently disabled on SM103")


def _expected_mxfp4_weight_view(w1_bf16, w2_bf16):
    """Independent composition of the TRTLLM shuffled-MajorK MXFP4 layout."""
    num_experts, gemm1_rows, hidden_size = w1_bf16.shape
    intermediate_size = w2_bf16.shape[2]
    one = torch.ones(1, device=w1_bf16.device, dtype=torch.float32)
    w1_q, w1_sf = fp4_quantize(
        w1_bf16.reshape(num_experts * gemm1_rows, hidden_size),
        global_scale=one,
        sf_vec_size=32,
        sf_use_ue8m0=True,
        is_sf_swizzled_layout=False,
    )
    w2_q, w2_sf = fp4_quantize(
        w2_bf16.reshape(num_experts * hidden_size, intermediate_size),
        global_scale=one,
        sf_vec_size=32,
        sf_use_ue8m0=True,
        is_sf_swizzled_layout=False,
    )
    w1_q = w1_q.reshape(num_experts, gemm1_rows, hidden_size // 2).view(torch.uint8)
    w2_q = w2_q.reshape(num_experts, hidden_size, intermediate_size // 2).view(
        torch.uint8
    )
    w1_sf = w1_sf.view(torch.uint8).reshape(num_experts, gemm1_rows, hidden_size // 32)
    w2_sf = w2_sf.view(torch.uint8).reshape(
        num_experts, hidden_size, intermediate_size // 32
    )

    cache = {}
    expected_w1, expected_w1_sf, expected_w2, expected_w2_sf = [], [], [], []
    for expert in range(num_experts):
        w1_permute = _maybe_get_cached_w3_w1_permute_indices(
            cache, w1_q[expert], 128, is_gated_act_gemm=True
        )
        w1_sf_permute = _maybe_get_cached_w3_w1_permute_indices(
            cache,
            w1_sf[expert],
            128,
            num_elts_per_sf=16,
            is_gated_act_gemm=True,
        )
        w2_permute = get_w2_permute_indices_with_cache(cache, w2_q[expert], 128)
        w2_sf_permute = get_w2_permute_indices_with_cache(
            cache, w2_sf[expert], 128, num_elts_per_sf=16
        )
        expected_w1.append(w1_q[expert][w1_permute.to(w1_q.device)].contiguous())
        expected_w1_sf.append(
            block_scale_interleave(
                w1_sf[expert][w1_sf_permute.to(w1_sf.device)].contiguous()
            )
        )
        expected_w2.append(w2_q[expert][w2_permute.to(w2_q.device)].contiguous())
        expected_w2_sf.append(
            block_scale_interleave(
                w2_sf[expert][w2_sf_permute.to(w2_sf.device)].contiguous()
            )
        )
    return {
        "gemm1_weights": torch.stack(expected_w1),
        "gemm1_weights_scale": torch.stack(expected_w1_sf)
        .reshape(num_experts, gemm1_rows, hidden_size // 32)
        .view(torch.float8_e4m3fn),
        "gemm2_weights": torch.stack(expected_w2),
        "gemm2_weights_scale": torch.stack(expected_w2_sf)
        .reshape(num_experts, hidden_size, intermediate_size // 32)
        .view(torch.float8_e4m3fn),
    }


def _make_runtime_case(
    variant: QuantConfig,
    *,
    num_tokens: int = 8,
    global_experts: int = 8,
    local_experts: int = 8,
    expert_offset: int = 0,
):
    generator = torch.Generator(device="cuda").manual_seed(20260727)
    device = torch.device("cuda")
    hidden_size, intermediate_size, top_k = 1024, 512, 2
    x = (
        torch.randn(
            num_tokens,
            hidden_size,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.1
    )
    w1 = (
        torch.randn(
            local_experts,
            2 * intermediate_size,
            hidden_size,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.1
    )
    w2 = (
        torch.randn(
            local_experts,
            hidden_size,
            intermediate_size,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.1
    )
    ids = (
        torch.arange(num_tokens, device=device, dtype=torch.int32)[:, None]
        + torch.arange(top_k, device=device, dtype=torch.int32)[None, :]
    ) % local_experts + expert_offset
    route_weights = torch.full(
        (num_tokens, top_k),
        1.0 / top_k,
        device=device,
        dtype=torch.float32,
    )
    x_q, x_sf = TrtllmFp4Config.prepare_activations(x, quant=variant)
    act = MoEActivationPack(
        hidden_states_q=x_q,
        hidden_states_scale=x_sf,
        topk_ids=ids,
        topk_weights=route_weights,
    )
    weights = MoEWeightPack()
    weights.prepare_for(
        "trtllm_fp4_routed",
        TrtllmFp4Config.prepare_weights(
            w1,
            w2,
            quant=variant,
            num_local_experts=local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            device=device,
        ),
    )
    config = MoEConfig(
        routing=RoutingConfig(num_experts=global_experts, top_k=top_k),
        quant=variant,
        experts=ExpertConfig(
            intermediate_size=intermediate_size,
            local_expert_offset=expert_offset,
            local_num_experts=local_experts,
        ),
        activation=SwiGLU(),
        backend=BackendOptions(candidates=(TrtllmFp4Config(),)),
        execution=ExecutionConfig(tune_max_num_tokens=num_tokens),
    )
    return act, weights, config


@pytest.mark.parametrize(
    "variant",
    [
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
    ],
)
def test_trtllm_mxfp4_unified_matches_reference(variant: QuantConfig):
    _xfail_w4a16_sm103(variant)

    torch.manual_seed(42)
    device = torch.device("cuda")
    num_tokens = 8
    hidden_size = 1024
    intermediate_size = 512
    num_experts = 8
    top_k = 2

    hidden_states_bf16 = (
        torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16) * 0.1
    )
    w1_bf16 = (
        torch.randn(
            num_experts,
            2 * intermediate_size,
            hidden_size,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.1
    )
    w2_bf16 = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.1
    )
    topk_ids = (
        torch.arange(num_tokens, device=device, dtype=torch.int32)[:, None]
        + torch.arange(top_k, device=device, dtype=torch.int32)[None, :]
    ) % num_experts
    topk_weights = torch.full(
        (num_tokens, top_k),
        1.0 / top_k,
        device=device,
        dtype=torch.float32,
    )

    hidden_states_q, hidden_states_scale = TrtllmFp4Config.prepare_activations(
        hidden_states_bf16,
        quant=variant,
    )
    act_pack = MoEActivationPack(
        hidden_states_q=hidden_states_q,
        hidden_states_scale=hidden_states_scale,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
    )
    weight_pack = MoEWeightPack()
    prepared_weights = TrtllmFp4Config.prepare_weights(
        w1_bf16,
        w2_bf16,
        quant=variant,
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        device=device,
    )
    expected_weights = _expected_mxfp4_weight_view(w1_bf16, w2_bf16)
    for name, expected in expected_weights.items():
        torch.testing.assert_close(
            prepared_weights[name].view(torch.uint8),
            expected.view(torch.uint8),
            rtol=0,
            atol=0,
        )
    weight_pack.prepare_for(
        "trtllm_fp4_routed",
        prepared_weights,
    )
    config = MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=variant,
        experts=ExpertConfig(intermediate_size=intermediate_size),
        activation=SwiGLU(),
        backend=BackendOptions(candidates=(TrtllmFp4Config(),)),
    )

    output = MoELayer(config, device=device)(act_pack, weight_pack)
    ones = torch.ones(num_experts, device=device, dtype=torch.float32)
    reference = compute_reference_moe_fp4(
        hidden_states=hidden_states_bf16.float(),
        gemm1_weights=w1_bf16.float(),
        gemm2_weights=w2_bf16.float(),
        gemm1_alpha=ones,
        gemm2_alpha=ones,
        token_selected_experts=topk_ids,
        token_final_scales=topk_weights,
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        fc2_input_scale=torch.ones(1, device=device, dtype=torch.float32),
    )
    passed, pct, atol = check_accuracy(output, reference)
    assert passed, (
        f"{variant.weight.name}×{variant.activation.name}: only "
        f"{pct * 100:.2f}% values within tolerance "
        f"(atol={atol:.4f})"
    )


def _make_fp4_shared_case(variant, num_shared, *, activation=None, shared_scale=1.0):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(42)
    num_tokens, hidden_size, intermediate_size = 8, 1024, 512
    num_experts, top_k = 8, 2
    num_weight_rows = num_experts + num_shared

    hidden_states = (
        torch.randn(
            num_tokens,
            hidden_size,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.1
    )
    activation = activation or SwiGLU()
    gemm1_rows = intermediate_size * (2 if activation.is_gated else 1)
    w1 = (
        torch.randn(
            num_weight_rows,
            gemm1_rows,
            hidden_size,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.1
    )
    w2 = (
        torch.randn(
            num_weight_rows,
            hidden_size,
            intermediate_size,
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.1
    )
    w1[num_experts:] *= shared_scale
    w2[num_experts:] *= shared_scale
    hidden_states_q, hidden_states_scale = TrtllmFp4Config.prepare_activations(
        hidden_states, quant=variant
    )
    view = TrtllmFp4Config.prepare_weights(
        w1,
        w2,
        quant=variant,
        num_local_experts=num_weight_rows,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=activation,
        device=device,
    )
    weights = MoEWeightPack()
    weights.prepare_for("trtllm_fp4_routed", view)

    routing_logits = torch.randn(
        num_tokens,
        num_experts,
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    routing_bias = torch.zeros(num_experts, device=device, dtype=torch.bfloat16)
    act = MoEActivationPack(
        hidden_states_q=hidden_states_q,
        hidden_states_scale=hidden_states_scale,
        routing_logits=routing_logits,
        routing_bias=routing_bias,
        routing_input_mode=RoutingInputMode.FromLogits,
    )
    config = MoEConfig(
        routing=RoutingConfig(
            num_experts=num_experts,
            top_k=top_k,
            method=RoutingMethodType.DeepSeekV3,
            n_group=2,
            topk_group=1,
            routed_scaling_factor=2.5,
        ),
        quant=variant,
        experts=ExpertConfig(
            intermediate_size=intermediate_size,
            num_fused_shared_experts=num_shared,
        ),
        activation=activation,
        backend=BackendOptions(candidates=(TrtllmFp4Config(),)),
        execution=ExecutionConfig(tune_max_num_tokens=num_tokens),
    )
    return act, weights, config, view, (routing_logits, routing_bias)


@pytest.mark.parametrize(
    "variant,num_shared",
    [
        pytest.param(
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            1,
            id="nvfp4-s1",
        ),
        pytest.param(
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
            2,
            id="mxfp4-s2",
        ),
        pytest.param(
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
            1,
            id="w4a16-s1",
        ),
    ],
)
def test_trtllm_fp4_fused_shared_experts_match_legacy(variant, num_shared):
    """All FP4 contracts must forward routed E and physical E + S consistently."""
    _xfail_w4a16_sm103(variant)
    act, weights, config, view, (routing_logits, routing_bias) = _make_fp4_shared_case(
        variant, num_shared
    )

    actual = MoELayer(config, device=torch.device("cuda"))(act, weights).clone()
    expected = trtllm_fp4_block_scale_moe(
        routing_logits=routing_logits,
        routing_bias=routing_bias,
        hidden_states=act.hidden_states_q,
        hidden_states_scale=act.hidden_states_scale,
        gemm1_weights=view["gemm1_weights"],
        gemm1_weights_scale=view["gemm1_weights_scale"],
        gemm1_bias=None,
        gemm1_alpha=view.get("gemm1_alpha"),
        gemm1_beta=view.get("gemm1_beta"),
        gemm1_clamp_limit=view.get("gemm1_clamp_limit"),
        gemm2_weights=view["gemm2_weights"],
        gemm2_weights_scale=view["gemm2_weights_scale"],
        gemm2_bias=None,
        output1_scale_scalar=view.get("output1_scale_scalar"),
        output1_scale_gate_scalar=view.get("output1_scale_gate_scalar"),
        output2_scale_scalar=view.get("output2_scale_scalar"),
        num_experts=config.routing.num_experts,
        top_k=config.routing.top_k,
        n_group=2,
        topk_group=1,
        intermediate_size=config.experts.intermediate_size,
        local_expert_offset=0,
        local_num_experts=config.routing.num_experts,
        routed_scaling_factor=2.5,
        routing_method_type=RoutingMethodType.DeepSeekV3,
        activation_type=int(config.activation.type),
        tune_max_num_tokens=act.num_tokens,
        num_fused_shared_experts=num_shared,
    )[0]
    torch.testing.assert_close(actual, expected, rtol=0.05, atol=0.05)


_FP4_PREP_SHAPE_CASES = [
    *[
        (variant, activation)
        for variant in (
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
        )
        for activation in (SwiGLU(), GeGLU(), SiTU(), ReLU2())
    ],
    (QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16), SwiGLU()),
]


@pytest.mark.parametrize(
    "variant,activation",
    _FP4_PREP_SHAPE_CASES,
)
def test_trtllm_fp4_preparation_shape_for_declared_activations(variant, activation):
    _xfail_w4a16_sm103(variant)
    _, _, config, view, _ = _make_fp4_shared_case(variant, 0, activation=activation)
    expected_rows = config.experts.intermediate_size * (2 if activation.is_gated else 1)
    assert view["gemm1_weights"].shape[1] == expected_rows
    assert view["gemm1_weights_scale"].shape[1] == expected_rows


@pytest.mark.parametrize(
    "activation",
    (
        GeGLU(),
        SiTU(gate_scale=2.0, linear_scale=3.0, clamp_limit=4.0),
        ReLU2(),
    ),
)
@pytest.mark.parametrize(
    "variant",
    (
        QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
    ),
)
def test_trtllm_fp4_new_activations_match_flat_launcher(variant, activation):
    _xfail_w4a16_sm103(variant)
    if get_compute_capability(torch.device("cuda")) == (10, 7) and isinstance(
        activation, SiTU
    ):
        pytest.skip("TRTLLM FP4 SiTU is not implemented on SM107")
    act, weights, config, view, (routing_logits, routing_bias) = _make_fp4_shared_case(
        variant,
        0,
        activation=activation,
    )
    actual = MoELayer(config, device=torch.device("cuda"))(act, weights).clone()
    expected = trtllm_fp4_block_scale_moe(
        routing_logits=routing_logits,
        routing_bias=routing_bias,
        hidden_states=act.hidden_states_q,
        hidden_states_scale=act.hidden_states_scale,
        gemm1_weights=view["gemm1_weights"],
        gemm1_weights_scale=view["gemm1_weights_scale"],
        gemm1_bias=None,
        gemm1_alpha=view.get("gemm1_alpha"),
        gemm1_beta=view.get("gemm1_beta"),
        gemm1_clamp_limit=view.get("gemm1_clamp_limit"),
        gemm2_weights=view["gemm2_weights"],
        gemm2_weights_scale=view["gemm2_weights_scale"],
        gemm2_bias=None,
        output1_scale_scalar=view.get("output1_scale_scalar"),
        output1_scale_gate_scalar=view.get("output1_scale_gate_scalar"),
        output2_scale_scalar=view.get("output2_scale_scalar"),
        num_experts=config.routing.num_experts,
        top_k=config.routing.top_k,
        n_group=config.routing.n_group,
        topk_group=config.routing.topk_group,
        intermediate_size=config.experts.intermediate_size,
        local_expert_offset=0,
        local_num_experts=config.routing.num_experts,
        routed_scaling_factor=config.routing.routed_scaling_factor,
        routing_method_type=int(config.routing.method),
        activation_type=int(activation.type),
        tune_max_num_tokens=act.num_tokens,
        num_fused_shared_experts=0,
    )[0]
    torch.testing.assert_close(actual, expected, rtol=0.05, atol=0.05)


def test_trtllm_fp4_fused_shared_experts_contribute():
    live_act, live_weights, live_config, _, _ = _make_fp4_shared_case(
        QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4), 1
    )
    live = MoELayer(live_config)(live_act, live_weights).clone()

    muted_act, muted_weights, muted_config, _, _ = _make_fp4_shared_case(
        QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        1,
        shared_scale=0.0,
    )
    muted = MoELayer(muted_config)(muted_act, muted_weights).clone()

    rel = (live.float() - muted.float()).abs().max() / (
        muted.float().abs().max() + 1e-6
    )
    assert rel > 0.1, (
        f"zeroing the shared row moved the output by only {rel:.4f}; "
        "the shared expert is not being applied."
    )


def test_trtllm_fp4_fused_shared_experts_cuda_graph_replay():
    act, weights, config, _, _ = _make_fp4_shared_case(
        QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4), 1
    )
    layer = MoELayer(config)
    eager = layer(act, weights).clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = layer(act, weights)
    captured.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()

    assert torch.isfinite(captured).all()
    torch.testing.assert_close(captured, eager, rtol=0.05, atol=0.05)


@pytest.mark.parametrize(
    "name",
    [
        "gemm1_alpha",
        "gemm1_beta",
        "gemm1_clamp_limit",
        "output1_scale_scalar",
        "output1_scale_gate_scalar",
        "output2_scale_scalar",
    ],
)
def test_trtllm_fp4_validates_optional_physical_expert_rows(name):
    T, H, I, rows = 2, 256, 128, 9
    runner = TrtllmFp4RoutedRunner.__new__(TrtllmFp4RoutedRunner)
    runner._pair = (QuantFormat.NVFP4, QuantFormat.NVFP4)
    runner._num_weight_rows = rows
    runner._intermediate_size = I
    # _validate_fp4_tensors derives the expected GEMM1 row count from the
    # activation's gating, so the bare runner needs a config to validate against.
    runner.config = MoEConfig(
        routing=RoutingConfig(num_experts=rows, top_k=2),
        quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        experts=ExpertConfig(intermediate_size=I),
        activation=SwiGLU(),
        backend=BackendOptions(candidates=(TrtllmFp4Config(),)),
    )
    act = MoEActivationPack(
        hidden_states_q=torch.zeros(T, H // 2, dtype=torch.uint8, device="cuda"),
        hidden_states_scale=torch.ones(
            T, H // 16, dtype=torch.float8_e4m3fn, device="cuda"
        ),
        topk_ids=torch.zeros(T, 2, dtype=torch.int32, device="cuda"),
        topk_weights=torch.ones(T, 2, dtype=torch.float32, device="cuda"),
    )
    view = {
        "gemm1_weights": torch.zeros(
            rows, 2 * I, H // 2, dtype=torch.uint8, device="cuda"
        ),
        "gemm1_weights_scale": torch.ones(
            rows, 2 * I, H // 16, dtype=torch.float8_e4m3fn, device="cuda"
        ),
        "gemm2_weights": torch.zeros(rows, H, I // 2, dtype=torch.uint8, device="cuda"),
        "gemm2_weights_scale": torch.ones(
            rows, H, I // 16, dtype=torch.float8_e4m3fn, device="cuda"
        ),
        name: torch.ones(rows - 1, dtype=torch.float32, device="cuda"),
    }

    with pytest.raises(ValueError, match=rf"{name} must have shape \({rows},\)"):
        runner._validate_fp4_tensors(act, view, H)


@pytest.mark.parametrize(
    "variant",
    [
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
    ],
)
def test_trtllm_mxfp4_from_logits_matches_prerouted(variant: QuantConfig):
    _xfail_w4a16_sm103(variant)
    act, weights, config = _make_runtime_case(variant)
    logits = torch.randn(
        act.num_tokens,
        config.routing.num_experts,
        device="cuda",
        dtype=torch.bfloat16,
    )
    topk_weights, topk_ids = torch.topk(
        torch.softmax(logits.float(), dim=-1), config.routing.top_k, dim=-1
    )
    prerouted = MoEActivationPack(
        hidden_states_q=act.hidden_states_q,
        hidden_states_scale=act.hidden_states_scale,
        topk_ids=topk_ids.to(torch.int32),
        topk_weights=topk_weights,
    )
    from_logits = MoEActivationPack(
        hidden_states_q=act.hidden_states_q,
        hidden_states_scale=act.hidden_states_scale,
        routing_input_mode=RoutingInputMode.FromLogits,
        routing_logits=logits,
    )
    layer = MoELayer(config)
    expected = layer(prerouted, weights).clone()
    actual = layer(from_logits, weights)
    torch.testing.assert_close(actual, expected, rtol=0.05, atol=0.05)


@pytest.mark.parametrize(
    "variant",
    [
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
    ],
)
@pytest.mark.parametrize("weights_dtype", [torch.bfloat16, torch.float32])
def test_trtllm_mxfp4_unpacked_matches_packed(
    variant: QuantConfig, weights_dtype: torch.dtype
):
    _xfail_w4a16_sm103(variant)
    packed, weights, config = _make_runtime_case(variant)
    unpacked = MoEActivationPack(
        hidden_states_q=packed.hidden_states_q,
        hidden_states_scale=packed.hidden_states_scale,
        topk_ids=packed.topk_ids,
        topk_weights=packed.topk_weights.to(weights_dtype),
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
    )
    layer = MoELayer(config)
    expected = layer(packed, weights).clone()
    actual = layer(unpacked, weights)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "variant",
    [
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
    ],
)
def test_trtllm_mxfp4_nonzero_expert_offset(variant: QuantConfig):
    _xfail_w4a16_sm103(variant)
    baseline_act, baseline_weights, baseline_config = _make_runtime_case(
        variant,
        global_experts=4,
        local_experts=4,
    )
    offset_act, offset_weights, offset_config = _make_runtime_case(
        variant,
        global_experts=12,
        local_experts=4,
        expert_offset=8,
    )
    baseline = MoELayer(baseline_config)(baseline_act, baseline_weights)
    actual = MoELayer(offset_config)(offset_act, offset_weights)
    assert torch.count_nonzero(actual)
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)


@pytest.mark.parametrize(
    "variant",
    [
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
    ],
)
def test_trtllm_mxfp4_cuda_graph_and_autotune(variant: QuantConfig):
    _xfail_w4a16_sm103(variant)
    act, weights, config = _make_runtime_case(variant)
    with autotune(True):
        layer = MoELayer(config)
        for _ in range(3):
            layer(act, weights)
    assert layer.winner_backend == "trtllm_fp4_routed"
    eager = layer(act, weights).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = layer(act, weights)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, eager, rtol=0, atol=0)


@pytest.mark.parametrize(
    "variant",
    [
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
    ],
)
@pytest.mark.parametrize(
    "hidden_size,intermediate_size",
    [(160, 128), (128, 160)],
)
def test_trtllm_mxfp4_rejects_unaligned_weights(
    variant: QuantConfig, hidden_size: int, intermediate_size: int
):
    w1 = torch.zeros(
        1, 2 * intermediate_size, hidden_size, dtype=torch.bfloat16, device="cuda"
    )
    w2 = torch.zeros(
        1, hidden_size, intermediate_size, dtype=torch.bfloat16, device="cuda"
    )
    with pytest.raises(ValueError, match="divisible by 128"):
        TrtllmFp4Config.prepare_weights(
            w1,
            w2,
            quant=variant,
            num_local_experts=1,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        )


_FP4_ARCH_GATES = [
    (
        QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        (10, 0),
        True,
    ),
    (
        QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        (10, 3),
        True,
    ),
    (
        QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        (10, 7),
        True,
    ),
    (
        QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        (12, 0),
        False,
    ),
    (
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
        (10, 0),
        True,
    ),
    (
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
        (10, 3),
        True,
    ),
    (
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
        (10, 7),
        True,
    ),
    (
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
        (12, 0),
        False,
    ),
    (
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
        (10, 0),
        True,
    ),
    (
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
        (10, 3),
        False,
    ),
    (
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
        (10, 7),
        True,
    ),
    (
        QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
        (12, 0),
        False,
    ),
]


@pytest.mark.parametrize(
    "variant,compute_capability,supported",
    _FP4_ARCH_GATES,
    ids=[
        f"{quant_id(quant)}-sm{cc[0]}{cc[1]}-{supported}"
        for quant, cc, supported in _FP4_ARCH_GATES
    ],
)
def test_trtllm_fp4_variant_architecture_gates(
    monkeypatch, variant, compute_capability, supported
):
    monkeypatch.setattr(
        "flashinfer.utils.get_compute_capability",
        lambda _device: compute_capability,
    )
    config = MoEConfig(
        routing=RoutingConfig(num_experts=8, top_k=2),
        quant=variant,
        experts=ExpertConfig(intermediate_size=128),
        activation=SwiGLU(),
    )
    runner = TrtllmFp4RoutedRunner.__new__(TrtllmFp4RoutedRunner)
    runner.config = config
    runner.device = torch.device("cuda")
    if supported:
        runner.check_support()
    else:
        with pytest.raises(NotImplementedError, match="unsupported"):
            runner.check_support()


# ---------------------------------------------------------------------------
# MXFP4 x MXFP4 (W4A4) on SM100 / SM103 through MoELayer: the specialized
# kernel that owns its weight view (``mxfp4_w4a4_sm100``) and, for every layer
# outside its envelope, ``BatchInvariantFp4Config``. The choice is made once per
# layer, when the weights are prepared; each layer holds exactly one weight view
# and one MoELayer configuration (both backends as candidates) serves either.
# ---------------------------------------------------------------------------

_W4A4 = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4)
_GLM_E, _GLM_H, _GLM_K = 256, 6144, 8
# GLM-5.3's router: DeepSeek-V3 sigmoid routing, one group, routed scaling 2.5
_GLM_ROUTING = dict(n_group=1, topk_group=1, routed_scaling_factor=2.5)
_W4A4_MAX_REL_L2 = 0.01
# The batch-invariant class has its own MXFP4 chain (a BF16 intermediate, BF16
# expert outputs): about 0.03-0.06 from the reference here, cosine above 0.998.
_W4A4_BI_MAX_REL_L2 = 0.1


def _w4a4_arch() -> bool:
    return torch.cuda.is_available() and get_compute_capability(
        torch.device("cuda")
    ) in ((10, 0), (10, 3))


def _w4a4_kernel_device() -> bool:
    if not _w4a4_arch():
        return False
    from flashinfer.cute_dsl import is_cute_dsl_available

    return is_cute_dsl_available()


w4a4_arch = pytest.mark.skipif(
    not _w4a4_arch(), reason="the MXFP4 x MXFP4 layer choice is made on SM100 / SM103"
)
w4a4_kernel = pytest.mark.skipif(
    not _w4a4_kernel_device(),
    reason="the MXFP4 x MXFP4 specialized kernel needs SM100 / SM103 and the CuTe DSL",
)


def _e2m1_round(v: torch.Tensor) -> torch.Tensor:
    """Nearest E2M1 value of ``|v| <= 6`` (ties to the even mantissa), sign kept."""
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=v.device)
    # Midpoints between neighbours: a tie goes to the neighbour whose mantissa
    # bit is 0 (0, 1, 2, 4), i.e. down at 0.25 / 1.25 / 2.5 / 5 and up at
    # 0.75 / 1.75 / 3.5.
    down_ties = torch.tensor([0.25, 1.25, 2.5, 5.0], device=v.device)
    up_ties = torch.tensor([0.75, 1.75, 3.5], device=v.device)
    a = v.abs().contiguous()
    index = torch.bucketize(a, down_ties, right=False) + torch.bucketize(
        a, up_ties, right=True
    )
    return torch.copysign(grid[index], v)


def _mx_snap(t: torch.Tensor) -> torch.Tensor:
    """``t`` (FP32 or BF16, blocks of 32 along the last dim) on the MXFP4 grid,
    as FP32: one UE8M0 scale per block, the smallest power of two at least
    ``amax / 6``, and E2M1 values rounded to nearest even; a block whose scale
    would be at most 2^-127 (UE8M0 byte 0: ``amax <= 6 * 2^-127``) is all zeros
    (the ``mxfp4_quantize`` rule; ``test_w4a4_reference_quantizer_is_mxfp4_quantize``
    pins it, tiny and subnormal blocks included)."""
    blocks = t.float().reshape(-1, 32)
    amax = blocks.abs().amax(dim=1, keepdim=True)
    mantissa, exponent = torch.frexp(amax / 6.0)
    # amax / 6 = m * 2^e with m in [0.5, 1): the scale is 2^e, or 2^(e - 1) at m = 0.5
    exponent = exponent - (mantissa == 0.5).int()
    zero = (amax == 0) | (exponent <= -127)
    scale = torch.where(zero, 1.0, torch.ldexp(torch.ones_like(amax), exponent))
    snapped = torch.where(zero, 0.0, _e2m1_round(blocks / scale) * scale)
    return snapped.reshape(t.shape)


# MXFP4 blocks around the smallest scale bytes. Activation blocks (BF16): scale
# byte 0 (amax <= 6 * 2^-127) is stored as zeros, byte 1 starts just above it,
# also where amax / 6 is an FP32 subnormal, and BF16 subnormals appear in both.
_TINY_ACTIVATION_BLOCKS = (
    [1.5 * 2**-125, -(2**-125), 2**-126, -1.5 * 2**-126, 2**-127, -3 * 2**-130],
    [1.5078125 * 2**-125, -(2**-125), 1.5 * 2**-126, -(2**-126), 2**-127]
    + [-3 * 2**-129, 2**-128, -(2**-130)],
    [2**-125, -(2**-126), 3 * 2**-128, -(2**-133)],
    [-3 * 2**-125, 2**-124, -1.5 * 2**-125, 2**-126, -(2**-127), 3 * 2**-128],
    [2**-127, -3 * 2**-130, 2**-133, -(2**-131)],
    [2**-123, -1.5 * 2**-124, 2**-126, -(2**-128)],
    [],
)
# Normal BF16 blocks x whose GEMM1 -> GEMM2 intermediate is x * 2^-127 in
# test_w4a4_tiny_blocks_quantize_alike_on_every_pipeline: intermediate amax
# 2^-125 and 1.5 * 2^-126 (scale byte 0), 2^-124 (byte 1), 2^-123 (byte 2).
_TINY_INTERMEDIATE_BLOCKS = (
    [4.0, -2.0, 3.0, -4.0, 2.0, -3.0],
    [3.0, -2.0, 2.0, -3.0],
    [8.0, -4.0, 2.0, -6.0, 3.0, -2.0],
    [16.0, -8.0, 4.0, -12.0, 6.0],
    [],
)


def _tiny_blocks(patterns, num_blocks: int, row: int) -> torch.Tensor:
    """``num_blocks`` blocks of 32 values (FP64, flattened), block ``b`` holding
    ``patterns[(b + row) % len(patterns)]`` at spread positions, negated on odd
    rows."""
    out = torch.zeros(num_blocks, 32, dtype=torch.float64)
    sign = -1.0 if row % 2 else 1.0
    for b in range(num_blocks):
        for i, v in enumerate(patterns[(b + row) % len(patterns)]):
            out[b, (3 * i + row) % 32] = sign * v
    return out.flatten()


def _w4a4_reference(
    x, w1, w2, ids, weights, *, local_expert_offset=0, intermediate=torch.float32
):
    """The MXFP4 x MXFP4 MoE on dequantized operands in FP32 (the rule of
    ``tests.moe.utils.compute_reference_moe_mxfp4_w4a4``, expert by expert on the
    GPU, for the local experts ``[offset, offset + w1.shape[0])`` only): the
    tokens, both weights and the SwiGLU intermediate (rounded to
    ``intermediate`` first) snapped to MXFP4. ``w1`` is ``[EL, 2I, H]`` with rows
    ``[up; gate]``."""
    inter = w2.shape[2]
    xs = _mx_snap(x)
    out = torch.zeros(x.shape[0], w2.shape[1], dtype=torch.float32, device=x.device)
    for e in range(w1.shape[0]):
        tok, slot = torch.where(ids == e + local_expert_offset)
        if tok.numel() == 0:
            continue
        fc1 = xs[tok] @ _mx_snap(w1[e]).T
        h = torch.nn.functional.silu(fc1[:, inter:]) * fc1[:, :inter]
        y = _mx_snap(h.to(intermediate)) @ _mx_snap(w2[e]).T
        out.index_add_(0, tok, weights[tok, slot].float().unsqueeze(1) * y)
    return out


def _dsv3_reference_routing(logits, bias, top_k, n_group, topk_group, scale):
    """DeepSeek-V3 routing: sigmoid scores, the bias in the choice only, the
    group limit (a group scores the sum of its two best choices), the chosen
    scores renormalized and times the routed scaling factor."""
    scores = torch.sigmoid(logits.float())
    choice = scores + (0.0 if bias is None else bias.float())
    num_tokens, num_experts = choice.shape
    if n_group > 1:
        groups = choice.view(num_tokens, n_group, num_experts // n_group)
        group_score = groups.topk(2, dim=-1).values.sum(dim=-1)
        keep = torch.zeros_like(group_score, dtype=torch.bool)
        keep.scatter_(1, group_score.topk(topk_group, dim=-1).indices, True)
        mask = keep.repeat_interleave(num_experts // n_group, dim=1)
        choice = choice.masked_fill(~mask, float("-inf"))
    ids = choice.topk(top_k, dim=-1).indices
    w = scores.gather(1, ids)
    w = w / w.sum(dim=-1, keepdim=True) * scale
    return ids.to(torch.int32), w


def _w4a4_experts(num_local, hidden, inter, seed=0):
    """Canonical BF16 experts: ``w1 [EL, 2I, H]`` (rows ``[up; gate]``), ``w2 [EL, H, I]``."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    shapes = ((num_local, 2 * inter, hidden), (num_local, hidden, inter))
    return tuple(
        torch.randn(shape, generator=g, device="cuda", dtype=torch.bfloat16) * 0.05
        for shape in shapes
    )


def _w4a4_tokens(num_tokens, hidden, num_experts, top_k, seed=0):
    """BF16 tokens and distinct random experts per token with positive weights."""
    g = torch.Generator(device="cuda").manual_seed(1000 + seed)
    x = torch.randn(num_tokens, hidden, generator=g, device="cuda").bfloat16()
    scores = torch.rand(num_tokens, num_experts, generator=g, device="cuda")
    ids = scores.topk(top_k, dim=-1).indices.to(torch.int32)
    w = torch.rand(num_tokens, top_k, generator=g, device="cuda") + 0.1
    return x, ids, (w / w.sum(dim=-1, keepdim=True)).float()


def _w4a4_config(
    *,
    num_experts=_GLM_E,
    top_k=_GLM_K,
    inter=512,
    local_num_experts=None,
    local_expert_offset=0,
    tune_max_num_tokens=8192,
    dsv3=False,
    routing=None,
):
    from flashinfer.fused_moe import BatchInvariantFp4Config, SpecializedMoEConfig

    method = RoutingMethodType.DeepSeekV3 if dsv3 else RoutingMethodType.Renormalize
    return MoEConfig(
        routing=RoutingConfig(
            num_experts=num_experts,
            top_k=top_k,
            method=method,
            **(routing or (_GLM_ROUTING if dsv3 else {})),
        ),
        quant=_W4A4,
        experts=ExpertConfig(
            intermediate_size=inter,
            local_num_experts=local_num_experts,
            local_expert_offset=local_expert_offset,
        ),
        activation=SwiGLU(),
        backend=BackendOptions((SpecializedMoEConfig(), BatchInvariantFp4Config())),
        execution=ExecutionConfig(tune_max_num_tokens=tune_max_num_tokens),
    )


def _w4a4_weights(w1, w2, config, *, build=True):
    """A layer's weights as a serving framework prepares them: the specialized
    kernel's own view when it serves the layer, else (``NotImplementedError``
    from ``SpecializedMoEConfig.prepare_weights``) the batch-invariant view.
    Returns the pack and the backend key of the one view it holds."""
    from flashinfer.fused_moe import BatchInvariantFp4Config, SpecializedMoEConfig

    local, hidden, inter = w1.shape[0], w1.shape[2], w2.shape[2]
    weights = MoEWeightPack()
    try:
        view = SpecializedMoEConfig.prepare_weights(
            w1,
            w2,
            quant=_W4A4,
            num_local_experts=local,
            hidden_size=hidden,
            intermediate_size=inter,
            activation=SwiGLU(),
            config=config if build else None,
        )
        key = "specialized"
    except NotImplementedError:
        view = BatchInvariantFp4Config.prepare_weights(
            w1,
            w2,
            quant=_W4A4,
            num_local_experts=local,
            hidden_size=hidden,
            intermediate_size=inter,
            activation=SwiGLU(),
        )
        key = "batch_invariant_fp4"
    weights.prepare_for(key, view)
    assert list(weights.native_views) == [key]
    return weights, key


def _w4a4_act(x, *, ids=None, w=None, logits=None, bias=None):
    if logits is not None:
        return MoEActivationPack(
            hidden_states_q=x,
            hidden_states_scale=None,
            routing_input_mode=RoutingInputMode.FromLogits,
            routing_logits=logits,
            routing_bias=bias,
        )
    return MoEActivationPack(
        hidden_states_q=x, hidden_states_scale=None, topk_ids=ids, topk_weights=w
    )


def _rel_l2(out, ref):
    out, ref = out.float(), ref.float()
    return ((out - ref).norm() / ref.norm().clamp_min(1e-30)).item()


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0
    ).item()


def _unrouted(ids, offset, local):
    """Tokens none of whose top-k experts is local (``[offset, offset + local)``):
    an expert-parallel shard's output row is exactly zero there."""
    return ~((ids >= offset) & (ids < offset + local)).any(dim=1)


def _check_w4a4(out, ref, label, *, max_rel_l2=_W4A4_MAX_REL_L2, unrouted=None):
    assert torch.isfinite(out.float()).all(), f"{label}: non-finite output"
    if unrouted is not None and unrouted.any():
        assert not out[unrouted].any(), (
            f"{label}: nonzero output for a token with no local expert"
        )
    if not ref.any():
        # e.g. an expert-parallel token whose experts are all on other ranks
        assert not out.any(), f"{label}: nonzero output where no local expert runs"
        return
    rel = _rel_l2(out, ref)
    assert rel < max_rel_l2, f"{label}: rel L2 {rel:.4f} vs the MXFP4 reference"
    ok, within, atol = check_accuracy(out, ref)
    assert ok, f"{label}: {within:.4f} within atol {atol:.3f}"


@pytest.fixture
def w4a4_stats(monkeypatch):
    from flashinfer.fused_moe.backends.specialized.kernel import KILL_SWITCH_ENV
    from flashinfer.fused_moe.backends.specialized.kernels.mxfp4_w4a4_sm100 import (
        dispatch,
        kernel,
    )

    monkeypatch.delenv(KILL_SWITCH_ENV, raising=False)
    kernel._reset_for_tests()
    yield kernel
    kernel._reset_for_tests()
    dispatch._groups.clear()  # free this test's workspaces (tests only)
    torch.cuda.empty_cache()


@w4a4_arch
def test_w4a4_reference_quantizer_is_mxfp4_quantize():
    """The reference's MXFP4 rule is FlashInfer's (``mxfp4_quantize``, as main's
    W4A4 reference dequantizes it), exact ties, all-zero blocks and blocks at
    the smallest scale bytes (tiny and subnormal values) included."""
    from tests.moe.utils import _mxfp4_quant_dequant_linear

    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(64, 512, generator=g, device="cuda") * torch.exp2(
        torch.randint(-6, 6, (64, 1), generator=g, device="cuda").float()
    )
    x[0] = 0.0
    # exact E2M1 ties and a block maximum of 6 (scale 1)
    x[1, :32] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * 4)
    x[1, 32:64] = -x[1, :32]
    for row in range(4):
        x[2 + row] = _tiny_blocks(_TINY_ACTIVATION_BLOCKS, 16, row).float()
        x[6 + row] = (
            _tiny_blocks(_TINY_INTERMEDIATE_BLOCKS, 16, row) * 2**-127
        ).float()
    x = x.bfloat16()
    assert torch.equal(_mx_snap(x), _mxfp4_quant_dequant_linear(x).float().cuda())


@w4a4_arch
def test_w4a4_reference_matches_mains_w4a4_reference():
    """``_w4a4_reference`` with a BF16 intermediate is
    ``compute_reference_moe_mxfp4_w4a4`` (all experts local) up to FP32
    summation order."""
    from tests.moe.utils import (
        _mxfp4_quant_dequant_linear,
        compute_reference_moe_mxfp4_w4a4,
    )

    num_experts, hidden, inter = 8, 256, 128
    w1, w2 = _w4a4_experts(num_experts, hidden, inter, seed=1)
    x, ids, w = _w4a4_tokens(16, hidden, num_experts, 2, seed=1)
    snapped = [
        torch.stack([_mxfp4_quant_dequant_linear(m).float().cuda() for m in t])
        for t in (w1, w2)
    ]
    want = compute_reference_moe_mxfp4_w4a4(
        x,
        snapped[0],
        snapped[1],
        ids,
        w,
        num_experts=num_experts,
        top_k=2,
        intermediate_size=inter,
    )
    got = _w4a4_reference(x, w1, w2, ids, w, intermediate=torch.bfloat16)
    assert _rel_l2(got, want) < 1e-5


@w4a4_kernel
def test_w4a4_view_holds_the_mxfp4_quantization(w4a4_stats):
    """The kernel's view holds ``mxfp4_quantize``'s bytes in the one layout
    every pipeline reads."""
    from flashinfer.fused_moe.backends.specialized.kernels.mxfp4_w4a4_sm100 import (
        dispatch,
    )
    from flashinfer.quantization import SfLayout, mxfp4_quantize

    num_experts, hidden, inter = 128, 4096, 768
    w1, w2 = _w4a4_experts(num_experts, hidden, inter, seed=5)
    config = _w4a4_config(num_experts=num_experts, inter=inter)
    weights, key = _w4a4_weights(w1, w2, config, build=False)
    assert key == "specialized"
    view = weights.get_view(key)
    assert view["kernel"] == "mxfp4_w4a4_sm100"
    assert (view["hidden_size"], view["intermediate_size"]) == (hidden, inter)

    def quantize(w):
        q, sf = mxfp4_quantize(
            w.reshape(-1, w.shape[-1]), sfLayout=SfLayout.layout_linear
        )
        return (
            q.view(torch.uint8).view(*w.shape[:2], -1),
            sf.view(torch.uint8).view(*w.shape[:2], -1),
        )

    want = dispatch.prepare_weights(*quantize(w1), *quantize(w2), inter)
    keys = {"w1_weight": "w13", "w1_weight_sf": "w13_sf", "w2_weight": "w2"}
    keys["w2_weight_sf"] = "w2_sf"
    for name, pipeline_name in keys.items():
        assert torch.equal(view[name], want[pipeline_name]), name


# (id, experts, hidden, intermediate, local experts, offset, token counts):
# GLM-5.3 (H 6144, 256 experts, top-8) at MoE TP1/2/4/8 and EP2/8 slices, and the
# envelope's other end (384 experts, H 7168); every pipeline is reached.
_W4A4_GEOMETRIES = [
    (
        "glm53_tp4",
        256,
        6144,
        512,
        None,
        0,
        (1, 4, 16, 24, 48, 64, 300, 2048, 3237, 8192),
    ),
    ("glm53_tp8", 256, 6144, 256, None, 0, (1, 6, 12, 100, 1024, 3162)),
    ("glm53_tp2", 256, 6144, 1024, None, 0, (1, 8, 24, 128, 2048)),
    ("glm53_tp1", 256, 6144, 2048, None, 0, (1, 16, 256, 1024)),
    ("glm53_ep8", 256, 6144, 2048, 32, 64, (1, 8, 256, 4096)),
    # wide EP and TP x EP: token counts high enough that a token reaches a local expert
    ("glm53_ep16", 256, 6144, 2048, 16, 240, (1, 16, 256, 4099)),
    ("glm53_ep64", 256, 6144, 2048, 4, 128, (64, 1024, 4096)),
    ("glm53_tp2_ep4", 256, 6144, 1024, 64, 192, (8, 256, 2048)),
    ("glm53_tp4_ep8", 256, 6144, 512, 32, 224, (8, 64, 512, 1024)),
    ("glm53_tp8_ep2", 256, 6144, 256, 128, 128, (8, 24, 25, 256, 1024)),
    ("glm53_ep2", 256, 6144, 512, 128, 128, (4, 64, 512, 1024)),
    ("e384_h7168", 384, 7168, 512, None, 0, (16, 600)),
]


@w4a4_kernel
@pytest.mark.parametrize(
    "geometry", _W4A4_GEOMETRIES, ids=[g[0] for g in _W4A4_GEOMETRIES]
)
def test_w4a4_layer_runs_every_token_count_on_the_kernel(geometry, w4a4_stats):
    """A layer inside the envelope holds the kernel's view and runs every call
    on it, on each pipeline, matching the MXFP4 reference."""
    name, num_experts, hidden, inter, local, offset, token_counts = geometry
    local = local or num_experts
    w1, w2 = _w4a4_experts(local, hidden, inter)
    config = _w4a4_config(
        num_experts=num_experts,
        inter=inter,
        local_num_experts=local if local != num_experts else None,
        local_expert_offset=offset,
        tune_max_num_tokens=max(token_counts),
    )
    weights, key = _w4a4_weights(w1, w2, config, build=False)
    assert key == "specialized"
    layer = MoELayer(config)
    for i, num_tokens in enumerate(token_counts):
        x, ids, w = _w4a4_tokens(num_tokens, hidden, num_experts, _GLM_K, seed=i)
        out = layer(_w4a4_act(x, ids=ids, w=w), weights)
        assert layer.winner_backend == "specialized"
        assert out.shape == (num_tokens, hidden) and out.dtype == torch.bfloat16
        ref = _w4a4_reference(x, w1, w2, ids, w, local_expert_offset=offset)
        _check_w4a4(
            out,
            ref,
            f"{name} T={num_tokens}",
            unrouted=_unrouted(ids, offset, local),
        )
    stats = w4a4_stats.stats()
    assert stats["dispatch_count"] >= len(token_counts)
    assert stats["run_errors"] == [] and stats["precompile_errors"] == []
    (group,) = stats["groups"]
    assert group["state"] == "ready" and group["max_tokens"] == max(token_counts)


# (id, intermediate, local experts, offset, token counts): together every pipeline
# of the kernel, the decode ones (one row per token and expert) at several sizes.
_W4A4_REPEATED_ID_CASES = [
    ("glm53_tp4", 512, None, 0, (1, 8, 16, 17, 24, 32, 40, 48, 64, 300, 1024)),
    ("glm53_tp2", 1024, None, 0, (8, 24, 32, 128, 300)),
    ("glm53_tp8", 256, None, 0, (12, 100)),
    ("glm53_tp4_ep8", 512, 32, 224, (8, 64, 600)),
    ("glm53_ep8", 2048, 32, 64, (8, 64, 600)),
]


@w4a4_kernel
@pytest.mark.parametrize(
    "case", _W4A4_REPEATED_ID_CASES, ids=[c[0] for c in _W4A4_REPEATED_ID_CASES]
)
def test_w4a4_repeated_expert_ids_within_a_token(case, w4a4_stats):
    """Pre-routed top-k ids need not be distinct within a token: every slot
    counts with its own weight (as in the reference), on every pipeline. One
    call repeats experts in some tokens (three slots of one local expert, a
    pair, a token with every slot on one expert); another puts every slot of
    every token on one local expert."""
    name, inter, local, offset, token_counts = case
    num_local = local or _GLM_E
    w1, w2 = _w4a4_experts(num_local, _GLM_H, inter, seed=4)
    config = _w4a4_config(
        inter=inter,
        local_num_experts=local,
        local_expert_offset=offset,
        tune_max_num_tokens=max(token_counts),
    )
    weights, key = _w4a4_weights(w1, w2, config, build=False)
    assert key == "specialized"
    layer = MoELayer(config)
    for i, num_tokens in enumerate(token_counts):
        x, ids, w = _w4a4_tokens(num_tokens, _GLM_H, _GLM_E, _GLM_K, seed=20 + i)
        rows = torch.arange(num_tokens, device="cuda")
        mixed = ids.clone()
        three = (offset + rows % num_local).to(torch.int32)
        mixed[0::2, 0:3] = three[0::2, None]
        mixed[1::3, 5] = mixed[1::3, 4]
        mixed[0, :] = mixed[0, 0]
        one_expert = torch.full_like(ids, offset)
        for label, routed in (("mixed", mixed), ("one expert", one_expert)):
            out = layer(_w4a4_act(x, ids=routed, w=w), weights)
            assert layer.winner_backend == "specialized"
            ref = _w4a4_reference(x, w1, w2, routed, w, local_expert_offset=offset)
            _check_w4a4(out, ref, f"{name} T={num_tokens} {label}")
    stats = w4a4_stats.stats()
    assert stats["run_errors"] == [] and stats["precompile_errors"] == []


def _tiny_block_row(row: int, inter: int) -> torch.Tensor:
    """A hidden row (FP64) for test_w4a4_tiny_blocks_quantize_alike_on_every_pipeline:
    1.0 in column 0, tiny activation blocks in columns 32 .. 32 + inter / 2 and
    normal blocks with a tiny intermediate in the next inter / 2 columns."""
    half = inter // 2
    x = torch.zeros(_GLM_H, dtype=torch.float64)
    x[0] = 1.0
    x[32 : 32 + half] = _tiny_blocks(_TINY_ACTIVATION_BLOCKS, half // 32, row)
    x[32 + half : 32 + inter] = _tiny_blocks(_TINY_INTERMEDIATE_BLOCKS, half // 32, row)
    return x


@w4a4_kernel
@pytest.mark.parametrize(
    "case", _W4A4_REPEATED_ID_CASES, ids=[c[0] for c in _W4A4_REPEATED_ID_CASES]
)
def test_w4a4_tiny_blocks_quantize_alike_on_every_pipeline(case, w4a4_stats):
    """Every pipeline quantizes the activations and the GEMM1 -> GEMM2
    intermediate by the ``mxfp4_quantize`` rule, also at the smallest scale
    bytes: subnormal and tiny values, and a block of scale byte 0 stored as
    zeros. The experts carry each quantized value to an output element of its
    own (one nonzero power of two per weight row, SwiGLU gates of 2^12 or
    2^-60): output column j < I / 2 is the quantized activation in hidden column
    32 + j times 2^132, re-quantized as a normal intermediate; output column
    I / 2 <= j < I is hidden column 32 + j (normal) times 2^-127, quantized as a
    tiny intermediate, times 2^120. Each pipeline's output must equal the
    reference's bit for bit, so the same rows get the same scale bytes and
    codes on every pipeline."""
    from flashinfer.fused_moe.backends.specialized.kernels.mxfp4_w4a4_sm100 import (
        dispatch,
    )

    name, inter, local, offset, token_counts = case
    num_local = local or _GLM_E
    half = inter // 2
    cols = torch.arange(inter, device="cuda")
    first = cols < half
    w1 = torch.zeros(num_local, 2 * inter, _GLM_H, dtype=torch.bfloat16, device="cuda")
    w1[:, cols, 32 + cols] = torch.where(first, 2.0**120, 2.0**-66).bfloat16()
    w1[:, inter + cols, 0] = torch.where(first, 2.0**12, 2.0**-60).bfloat16()
    w2 = torch.zeros(num_local, _GLM_H, inter, dtype=torch.bfloat16, device="cuda")
    w2[:, cols, cols] = torch.where(first, 1.0, 2.0**120).bfloat16()
    config = _w4a4_config(
        inter=inter,
        local_num_experts=local,
        local_expert_offset=offset,
        tune_max_num_tokens=max(token_counts),
    )
    weights, key = _w4a4_weights(w1, w2, config, build=False)
    assert key == "specialized"
    del w1, w2
    layer = MoELayer(config)
    geometry = dispatch.Geometry(_GLM_E, _GLM_K, _GLM_H, inter, num_local)
    for num_tokens in token_counts:
        x = torch.stack([_tiny_block_row(t, inter) for t in range(num_tokens)])
        x = x.float().bfloat16().cuda()
        slots = torch.arange(_GLM_K) * 5 + torch.arange(num_tokens)[:, None]
        ids = (offset + slots % num_local).to(torch.int32).cuda()
        w = torch.full((num_tokens, _GLM_K), 1.0 / _GLM_K, device="cuda")
        out = layer(_w4a4_act(x, ids=ids, w=w), weights)
        assert layer.winner_backend == "specialized"
        xs = _mx_snap(x)
        h = torch.cat(
            (
                xs[:, 32 : 32 + half] * 2.0**120 * 2.0**12,
                xs[:, 32 + half : 32 + inter] * 2.0**-61 * 2.0**-66,
            ),
            dim=1,
        )
        hs = _mx_snap(h)
        want = torch.zeros(num_tokens, _GLM_H, device="cuda")
        want[:, :half] = hs[:, :half]
        want[:, half:inter] = hs[:, half:] * 2.0**120
        assert want[:, :half].any() and want[:, half:inter].any()
        bad = (out.float() != want).nonzero()
        label = f"{name} T={num_tokens} ({dispatch.pipeline_for(num_tokens, geometry)})"
        assert bad.numel() == 0, (
            f"{label}: {bad.shape[0]} outputs differ, first {bad[0].tolist()}: "
            f"{out[tuple(bad[0])].item()} vs {want[tuple(bad[0])].item()}"
        )
    stats = w4a4_stats.stats()
    assert stats["run_errors"] == [] and stats["precompile_errors"] == []
    assert set(stats["dispatch_by_pipeline"]) == {
        dispatch.pipeline_for(t, geometry) for t in token_counts
    }


@w4a4_kernel
def test_w4a4_serving_pattern(w4a4_stats):
    """Serving's call pattern on GLM-5.3 TP4: two layers (different weights)
    share one workspace, token counts jump across pipelines and back, router
    logits and pre-routed calls interleave, warm-up style all-zero logits send
    every token to the same experts, and all-zero tokens give a zero output."""
    hidden, inter = _GLM_H, 512
    config = _w4a4_config(inter=inter, tune_max_num_tokens=4096, dsv3=True)
    layers = []
    for seed in (0, 1):
        w1, w2 = _w4a4_experts(_GLM_E, hidden, inter, seed=seed)
        weights, key = _w4a4_weights(w1, w2, config)
        assert key == "specialized"
        layers.append((MoELayer(config), weights, w1, w2))
    g = torch.Generator(device="cuda").manual_seed(3)
    # distinct bias values, so all-zero logits select by the bias alone, untied
    bias = torch.randperm(_GLM_E, generator=g, device="cuda").float() / _GLM_E * 0.2
    sequence = (7, 1, 300, 24, 7, 2048, 1, 16, 4096, 48, 300, 1, 1024, 3, 36, 2)
    for i, num_tokens in enumerate(sequence):
        layer, weights, w1, w2 = layers[i % 2]
        x = torch.randn(num_tokens, hidden, generator=g, device="cuda").bfloat16()
        if i % 3 == 0:
            logits = torch.randn(num_tokens, _GLM_E, generator=g, device="cuda")
            if i % 6 == 0:
                logits.zero_()
            out = layer(_w4a4_act(x, logits=logits, bias=bias), weights)
            ids, w = _dsv3_reference_routing(logits, bias, _GLM_K, 1, 1, 2.5)
        else:
            _, ids, w = _w4a4_tokens(num_tokens, hidden, _GLM_E, _GLM_K, seed=i)
            out = layer(_w4a4_act(x, ids=ids, w=w), weights)
        ref = _w4a4_reference(x, w1, w2, ids, w)
        _check_w4a4(out, ref, f"call {i} T={num_tokens}")
    layer, weights, _, _ = layers[0]
    zeros = torch.zeros(64, hidden, dtype=torch.bfloat16, device="cuda")
    _, ids, w = _w4a4_tokens(64, hidden, _GLM_E, _GLM_K, seed=99)
    assert not layer(_w4a4_act(zeros, ids=ids, w=w), weights).any()
    stats = w4a4_stats.stats()
    assert stats["run_errors"] == []
    assert len(stats["dispatch_by_pipeline"]) >= 4, stats["dispatch_by_pipeline"]


@w4a4_kernel
def test_w4a4_cuda_graphs(w4a4_stats):
    """vLLM's pattern: one eager call builds every token count, many batch
    sizes are captured into one graph pool and replayed with new tokens; each
    replay matches eager and the reference. Nothing compiles in a capture."""
    hidden, inter = _GLM_H, 512
    w1, w2 = _w4a4_experts(_GLM_E, hidden, inter)
    config = _w4a4_config(inter=inter, tune_max_num_tokens=512)
    weights, _ = _w4a4_weights(w1, w2, config, build=False)
    layer = MoELayer(config)
    x, ids, w = _w4a4_tokens(512, hidden, _GLM_E, _GLM_K)
    layer(_w4a4_act(x, ids=ids, w=w), weights)  # the eager build
    built = w4a4_stats.stats()["compiled_variants"]

    sizes = (1, 2, 4, 8, 16, 24, 32, 48, 64, 128, 256, 512)
    pool = torch.cuda.graph_pool_handle()
    graphs, acts, outs = {}, {}, {}
    for num_tokens in sizes:
        x, ids, w = _w4a4_tokens(num_tokens, hidden, _GLM_E, _GLM_K, seed=1)
        act = _w4a4_act(x.clone(), ids=ids.clone(), w=w.clone())
        layer(act, weights)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            outs[num_tokens] = layer(act, weights)
        graphs[num_tokens], acts[num_tokens] = graph, act
    assert w4a4_stats.stats()["compiled_variants"] == built
    assert w4a4_stats.stats()["capture_dispatch_count"] == len(sizes)
    for num_tokens in reversed(sizes):
        x, ids, w = _w4a4_tokens(num_tokens, hidden, _GLM_E, _GLM_K, seed=7)
        act = acts[num_tokens]
        act.hidden_states_q.copy_(x)
        act.topk_ids.copy_(ids)
        act.topk_weights.copy_(w)
        graphs[num_tokens].replay()
        replayed = outs[num_tokens].clone()
        eager = layer(_w4a4_act(x, ids=ids, w=w), weights)
        assert _cos(replayed, eager) > 0.99999, f"T={num_tokens}: replay vs eager"
        _check_w4a4(replayed, _w4a4_reference(x, w1, w2, ids, w), f"T={num_tokens}")


@w4a4_kernel
def test_w4a4_never_builds_inside_a_capture(monkeypatch, w4a4_stats):
    """A layer captured before any eager call raises instead of compiling."""
    num_experts, hidden, inter = 128, 4096, 256
    w1, w2 = _w4a4_experts(num_experts, hidden, inter, seed=2)
    config = _w4a4_config(num_experts=num_experts, inter=inter, tune_max_num_tokens=64)
    weights, _ = _w4a4_weights(w1, w2, config, build=False)
    layer = MoELayer(config)
    (runner,) = [r for r in layer.runners if r.backend_key == "specialized"]
    (kernel,) = runner.kernels
    view = weights.get_view("specialized")
    x, ids, w = _w4a4_tokens(8, hidden, num_experts, _GLM_K)
    act = _w4a4_act(x, ids=ids, w=w)
    monkeypatch.setattr(w4a4_stats, "is_capturing", lambda device=None: True)
    assert kernel.accepts(act, view)  # admitted, not built
    with pytest.raises(RuntimeError, match="eager call"):
        kernel.forward(kernel.pack_inputs(act, view))
    assert w4a4_stats.stats()["dispatch_count"] == 0


@w4a4_kernel
def test_w4a4_builds_under_a_bfloat16_default_dtype(w4a4_stats):
    """A serving framework loads weights with the model's dtype as torch's
    default (vLLM: BF16): preparing the kernel's view with the layer's
    MoEConfig compiles and warms up every token count, and the layer then runs,
    whatever the default dtype."""
    num_experts, hidden, inter = 128, 4096, 256
    w1, w2 = _w4a4_experts(num_experts, hidden, inter, seed=2)
    config = _w4a4_config(num_experts=num_experts, inter=inter, tune_max_num_tokens=64)
    x, ids, w = _w4a4_tokens(24, hidden, num_experts, _GLM_K, seed=2)
    ref = _w4a4_reference(x, w1, w2, ids, w)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        weights, key = _w4a4_weights(w1, w2, config)  # compiles + warms up here
        layer = MoELayer(config)
        out = layer(_w4a4_act(x, ids=ids, w=w), weights)
    finally:
        torch.set_default_dtype(previous)
    assert key == "specialized" and layer.winner_backend == "specialized"
    stats = w4a4_stats.stats()
    (group,) = stats["groups"]
    assert group["state"] == "ready" and stats["precompile_errors"] == []
    _check_w4a4(out, ref, "BF16 default dtype")


@w4a4_kernel
@pytest.mark.parametrize("ep", [False, True], ids=["glm53_tp4", "glm53_ep8"])
def test_w4a4_router_logits(ep, w4a4_stats):
    """GLM-5.3's router (single-group DeepSeek-V3, FP32 logits, BF16 bias,
    routed scaling 2.5) runs in-kernel and matches the reference routing."""
    inter, local, offset = (2048, 32, 64) if ep else (512, _GLM_E, 0)
    w1, w2 = _w4a4_experts(local, _GLM_H, inter)
    config = _w4a4_config(
        inter=inter,
        local_num_experts=local if ep else None,
        local_expert_offset=offset,
        tune_max_num_tokens=1024,
        dsv3=True,
    )
    weights, key = _w4a4_weights(w1, w2, config)  # builds every token count
    assert key == "specialized" and w4a4_stats.stats()["groups"]
    layer = MoELayer(config)
    g = torch.Generator(device="cuda").manual_seed(7)
    bias = (0.1 * torch.randn(_GLM_E, generator=g, device="cuda")).bfloat16()
    for num_tokens in (1, 6, 40, 1024):
        x = torch.randn(num_tokens, _GLM_H, generator=g, device="cuda").bfloat16()
        logits = torch.randn(num_tokens, _GLM_E, generator=g, device="cuda")
        out = layer(_w4a4_act(x, logits=logits, bias=bias), weights)
        assert layer.winner_backend == "specialized"
        ids, w = _dsv3_reference_routing(logits, bias, _GLM_K, 1, 1, 2.5)
        ref = _w4a4_reference(x, w1, w2, ids, w, local_expert_offset=offset)
        _check_w4a4(
            out,
            ref,
            f"router logits T={num_tokens}",
            unrouted=_unrouted(ids, offset, local),
        )


@w4a4_kernel
def test_w4a4_routing_inputs_on_another_device_are_refused(w4a4_stats):
    """Every routing tensor the call's mode reads must be on the layer's device:
    a pack changed after it was built to hold a CPU bias, CPU top-k ids or CPU
    weights is refused by the kernel's guard (the layer then has no backend for
    the call) instead of reaching a launch."""
    w1, w2 = _w4a4_experts(_GLM_E, _GLM_H, 512)
    config = _w4a4_config(inter=512, tune_max_num_tokens=16, dsv3=True)
    weights, key = _w4a4_weights(w1, w2, config, build=False)
    assert key == "specialized"
    layer = MoELayer(config)
    x, ids, w = _w4a4_tokens(4, _GLM_H, _GLM_E, _GLM_K)
    logits = torch.randn(4, _GLM_E, device="cuda")
    bias = torch.zeros(_GLM_E, device="cuda", dtype=torch.bfloat16)
    packs = [
        (_w4a4_act(x, logits=logits, bias=bias), "routing_bias"),
        (_w4a4_act(x, logits=logits, bias=bias), "routing_logits"),
        (_w4a4_act(x, ids=ids, w=w), "topk_ids"),
        (_w4a4_act(x, ids=ids, w=w), "topk_weights"),
    ]
    for act, name in packs:
        setattr(act, name, getattr(act, name).cpu())
        with pytest.raises(NotImplementedError):
            layer(act, weights)
    stats = w4a4_stats.stats()
    assert stats["rejects"].get("device", 0) >= len(packs), stats["rejects"]
    assert stats["dispatch_count"] == 0


def _off_16_bytes(t):
    """A contiguous copy of ``t`` that starts one element past a 16-byte
    boundary (a view into a larger buffer)."""
    buf = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
    view = buf[1:].view(t.shape)
    view.copy_(t)
    assert view.is_contiguous() and view.data_ptr() % 16 != 0
    return view


@w4a4_kernel
def test_w4a4_inputs_off_a_16_byte_boundary(w4a4_stats):
    """Hidden states and routing tensors that start off a 16-byte boundary
    (views at an odd element offset) are copied to aligned buffers and match
    the reference, pre-routed and from router logits, on the compact decode,
    decode multibox and blocked prefill pipelines."""
    w1, w2 = _w4a4_experts(_GLM_E, _GLM_H, 512)
    pre_routed = _w4a4_config(inter=512, tune_max_num_tokens=64)
    from_logits = _w4a4_config(inter=512, tune_max_num_tokens=64, dsv3=True)
    weights, key = _w4a4_weights(w1, w2, pre_routed, build=False)
    assert key == "specialized"
    g = torch.Generator(device="cuda").manual_seed(11)
    bias = 0.1 * torch.randn(_GLM_E, generator=g, device="cuda")
    for num_tokens in (1, 40, 64):
        x, ids, w = _w4a4_tokens(num_tokens, _GLM_H, _GLM_E, _GLM_K, seed=num_tokens)
        act = _w4a4_act(_off_16_bytes(x), ids=_off_16_bytes(ids), w=_off_16_bytes(w))
        out = MoELayer(pre_routed)(act, weights)
        _check_w4a4(out, _w4a4_reference(x, w1, w2, ids, w), f"T={num_tokens}")
        logits = torch.randn(num_tokens, _GLM_E, generator=g, device="cuda")
        act = _w4a4_act(
            _off_16_bytes(x), logits=_off_16_bytes(logits), bias=_off_16_bytes(bias)
        )
        out = MoELayer(from_logits)(act, weights)
        ids, w = _dsv3_reference_routing(logits, bias, _GLM_K, 1, 1, 2.5)
        ref = _w4a4_reference(x, w1, w2, ids, w)
        _check_w4a4(out, ref, f"router logits T={num_tokens}")
    stats = w4a4_stats.stats()
    assert stats["dispatch_count"] == 6 and stats["run_errors"] == []
    assert set(stats["dispatch_by_pipeline"]) == {
        "compact_decode",
        "decode_multibox",
        "prefill_blocked",
    }


@w4a4_kernel
@pytest.mark.parametrize(
    "num_tokens,logits",
    [(32768, False), (65536, False), (40000, True)],
    ids=["t32768", "t65536", "t40000_logits"],
)
def test_w4a4_calls_above_the_launch_ceiling_run_in_slices(
    num_tokens, logits, w4a4_stats
):
    """Above 16384 tokens a call runs as slices of at most 16384 on the
    pipelines and workspaces built for 16384: the output matches the reference
    of the whole call and the same slices run as separate calls."""
    hidden, inter = _GLM_H, 512
    w1, w2 = _w4a4_experts(_GLM_E, hidden, inter)
    config = _w4a4_config(inter=inter, tune_max_num_tokens=num_tokens, dsv3=logits)
    weights, key = _w4a4_weights(w1, w2, config)
    assert key == "specialized"
    ceiling = w4a4_stats.load_envelope()["max_tokens"]
    (group,) = w4a4_stats.stats()["groups"]
    assert group["max_tokens"] == ceiling  # no workspace beyond the ceiling
    workspace = group["workspace_bytes"]
    layer = MoELayer(config)
    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    x = torch.randn(num_tokens, hidden, generator=g, device="cuda").bfloat16()
    if logits:
        router = torch.randn(num_tokens, _GLM_E, generator=g, device="cuda")
        bias = (0.1 * torch.randn(_GLM_E, generator=g, device="cuda")).bfloat16()
        act = _w4a4_act(x, logits=router, bias=bias)
        ids, w = _dsv3_reference_routing(router, bias, _GLM_K, 1, 1, 2.5)
    else:
        _, ids, w = _w4a4_tokens(num_tokens, hidden, _GLM_E, _GLM_K, seed=3)
        act = _w4a4_act(x, ids=ids, w=w)
    out = layer(act, weights)
    assert layer.winner_backend == "specialized"
    stats = w4a4_stats.stats()
    assert stats["sliced_calls"] == 1 and stats["run_errors"] == []
    (group,) = stats["groups"]
    assert group["workspace_bytes"] == workspace
    _check_w4a4(out, _w4a4_reference(x, w1, w2, ids, w), f"T={num_tokens}")
    for start, end in w4a4_stats.token_slices(num_tokens, ceiling):
        rows = slice(start, end)
        if logits:
            part = _w4a4_act(x[rows], logits=router[rows], bias=bias)
        else:
            part = _w4a4_act(x[rows], ids=ids[rows], w=w[rows])
        alone = layer(part, weights)
        assert _cos(out[rows], alone) > 0.99999, f"rows {start}..{end}"


@w4a4_kernel
def test_w4a4_sliced_call_in_a_cuda_graph(w4a4_stats):
    """A call above the launch ceiling records its slices into a CUDA graph
    and replays with new tokens."""
    hidden, inter, num_tokens = _GLM_H, 512, 20000
    w1, w2 = _w4a4_experts(_GLM_E, hidden, inter, seed=4)
    config = _w4a4_config(inter=inter, tune_max_num_tokens=num_tokens)
    weights, _ = _w4a4_weights(w1, w2, config)
    layer = MoELayer(config)
    x, ids, w = _w4a4_tokens(num_tokens, hidden, _GLM_E, _GLM_K, seed=4)
    act = _w4a4_act(x.clone(), ids=ids.clone(), w=w.clone())
    layer(act, weights)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = layer(act, weights)
    x, ids, w = _w4a4_tokens(num_tokens, hidden, _GLM_E, _GLM_K, seed=5)
    act.hidden_states_q.copy_(x)
    act.topk_ids.copy_(ids)
    act.topk_weights.copy_(w)
    graph.replay()
    _check_w4a4(captured.clone(), _w4a4_reference(x, w1, w2, ids, w), "replay")
    assert w4a4_stats.stats()["capture_dispatch_count"] == 1


# Layers the kernel does not serve, each prepared for BatchInvariantFp4Config:
# (id, MoEConfig overrides, weight geometry (local experts, intermediate)).
_W4A4_FALLBACKS = [
    # GLM-5.3 at MoE TP16 (intermediate 2048 / 16): served by the batch-invariant
    # fallback, not by the kernel (its envelope starts at intermediate 256)
    ("glm53_tp16_i128", dict(inter=128), (256, 128)),
    ("top_k_6", dict(top_k=6), (256, 512)),
    ("e512", dict(num_experts=512, inter=256), (512, 256)),
    (
        "grouped_dsv3",
        dict(
            dsv3=True,
            routing=dict(n_group=8, topk_group=4, routed_scaling_factor=2.5),
        ),
        (256, 512),
    ),
]


@w4a4_arch
@pytest.mark.parametrize("case", _W4A4_FALLBACKS, ids=[c[0] for c in _W4A4_FALLBACKS])
def test_w4a4_layers_outside_the_envelope_take_the_batch_invariant_backend(
    case, monkeypatch
):
    """``SpecializedMoEConfig.prepare_weights`` declines the layer, it is
    prepared for ``BatchInvariantFp4Config``, and the same MoELayer
    configuration runs it there. The batch-invariant class quantizes by its own
    MXFP4 chain (a BF16 intermediate, BF16 expert outputs), so it is held to
    FlashInfer's FP4 accuracy check and a looser L2 against the reference."""
    from flashinfer.fused_moe.backends.specialized.kernel import KILL_SWITCH_ENV

    monkeypatch.delenv(KILL_SWITCH_ENV, raising=False)
    name, overrides, (local, inter) = case
    config = _w4a4_config(tune_max_num_tokens=1024, **overrides)
    num_experts, top_k = config.routing.num_experts, config.routing.top_k
    w1, w2 = _w4a4_experts(local, _GLM_H, inter, seed=6)
    weights, key = _w4a4_weights(w1, w2, config)
    assert key == "batch_invariant_fp4", name
    layer = MoELayer(config)
    assert [r.backend_key for r in layer.runners] == ["batch_invariant_fp4"]
    g = torch.Generator(device="cuda").manual_seed(8)
    # the router's score-correction bias (DeepSeek-V3 selects on sigmoid + bias)
    bias = (0.1 * torch.randn(num_experts, generator=g, device="cuda")).bfloat16()
    for num_tokens in (1, 37, 1024):
        x = torch.randn(num_tokens, _GLM_H, generator=g, device="cuda").bfloat16()
        if config.routing.method == RoutingMethodType.DeepSeekV3:
            logits = torch.randn(num_tokens, num_experts, generator=g, device="cuda")
            out = layer(_w4a4_act(x, logits=logits, bias=bias), weights)
            routing = config.routing
            ids, w = _dsv3_reference_routing(
                logits,
                bias,
                top_k,
                routing.n_group,
                routing.topk_group,
                routing.routed_scaling_factor,
            )
        else:
            _, ids, w = _w4a4_tokens(num_tokens, _GLM_H, num_experts, top_k, seed=8)
            out = layer(_w4a4_act(x, ids=ids, w=w), weights)
        assert layer.winner_backend == "batch_invariant_fp4"
        ref = _w4a4_reference(x, w1, w2, ids, w)
        _check_w4a4(out, ref, f"{name} T={num_tokens}", max_rel_l2=_W4A4_BI_MAX_REL_L2)
        assert _cos(out, ref) > 0.99, f"{name} T={num_tokens}"


@w4a4_kernel
def test_w4a4_kill_switch_is_read_once_per_layer(monkeypatch, w4a4_stats):
    """With ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` at weight preparation a
    layer inside the envelope is prepared for the batch-invariant backend and
    runs there; a layer prepared for the kernel keeps running on it when the
    switch is set afterwards (it holds no other weight copy)."""
    from flashinfer.fused_moe.backends.specialized.kernel import KILL_SWITCH_ENV

    hidden, inter = _GLM_H, 512
    w1, w2 = _w4a4_experts(_GLM_E, hidden, inter, seed=9)
    config = _w4a4_config(inter=inter, tune_max_num_tokens=256, dsv3=True)
    g = torch.Generator(device="cuda").manual_seed(9)
    x = torch.randn(96, hidden, generator=g, device="cuda").bfloat16()
    logits = torch.randn(96, _GLM_E, generator=g, device="cuda")
    bias = (0.1 * torch.randn(_GLM_E, generator=g, device="cuda")).bfloat16()
    ids, w = _dsv3_reference_routing(logits, bias, _GLM_K, 1, 1, 2.5)
    ref = _w4a4_reference(x, w1, w2, ids, w)

    monkeypatch.setenv(KILL_SWITCH_ENV, "1")
    killed, key = _w4a4_weights(w1, w2, config)
    assert key == "batch_invariant_fp4"
    stock = MoELayer(config)
    fallback = stock(_w4a4_act(x, logits=logits, bias=bias), killed)
    assert stock.winner_backend == "batch_invariant_fp4"
    _check_w4a4(fallback, ref, "kill switch", max_rel_l2=_W4A4_BI_MAX_REL_L2)
    monkeypatch.delenv(KILL_SWITCH_ENV)

    weights, key = _w4a4_weights(w1, w2, config)
    assert key == "specialized"
    layer = MoELayer(config)
    out = layer(_w4a4_act(x, logits=logits, bias=bias), weights)
    _check_w4a4(out, ref, "kernel")
    assert _cos(out, fallback) > 0.99
    monkeypatch.setenv(KILL_SWITCH_ENV, "1")
    again = layer(_w4a4_act(x, logits=logits, bias=bias), weights)
    assert layer.winner_backend == "specialized"
    assert _cos(again, out) > 0.99999


@w4a4_kernel
def test_w4a4_expert_parallel_shard_without_a_backend_fails_at_load(
    monkeypatch, w4a4_stats
):
    """No MXFP4 x MXFP4 backend but the kernel serves expert-parallel shards on
    SM100 / SM103 (the batch-invariant backend serves the full expert set only).
    A shard the kernel declines -- thinner than its envelope, or any shard while
    the kill switch is set -- fails when its weights are prepared (given the
    layer's MoEConfig), with ``NoEligibleBackend`` naming the reason, never at its
    first call; building its MoELayer also raises with both backends' reasons."""
    from flashinfer.fused_moe.backends.specialized.kernel import KILL_SWITCH_ENV
    from flashinfer.fused_moe.layer import NoEligibleBackend

    split = w4a4_stats.load_envelope()["expert_parallel_max_split"]
    local = _GLM_E // (2 * split)
    config = _w4a4_config(inter=512, local_num_experts=local, local_expert_offset=local)
    w1, w2 = _w4a4_experts(local, _GLM_H, 512)
    with pytest.raises(NoEligibleBackend, match=f"1/{split}") as error:
        _w4a4_weights(w1, w2, config)
    assert "BatchInvariantFp4Runner" in str(error.value)
    with pytest.raises(NoEligibleBackend) as error:
        MoELayer(config)
    message = str(error.value)
    assert "SpecializedMoERunner" in message and f"1/{split}" in message
    assert "BatchInvariantFp4Runner" in message and "expert-parallel" in message

    # GLM-5.3 EP8, inside the envelope: the kill switch leaves it no backend
    ep8 = _w4a4_config(inter=512, local_num_experts=32, local_expert_offset=64)
    w1, w2 = _w4a4_experts(32, _GLM_H, 512, seed=3)
    monkeypatch.setenv(KILL_SWITCH_ENV, "1")
    with pytest.raises(NoEligibleBackend, match=KILL_SWITCH_ENV):
        _w4a4_weights(w1, w2, ep8)
    # (its MoELayer itself builds, on the kernel alone: without the check above
    # the layer would only fail at its first call, holding no view it can read)
    assert [r.backend_key for r in MoELayer(ep8).runners] == ["specialized"]
