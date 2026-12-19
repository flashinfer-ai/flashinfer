# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

import pytest
import torch

from flashinfer import fused_moe
from flashinfer.fused_moe import (
    BackendOptions,
    ExpertConfig,
    ExecutionConfig,
    MoEActivationPack,
    MoEConfig,
    MoELayer,
    MoEWeightPack,
    QuantConfig,
    QuantFormat,
    RoutingConfig,
    SiTU,
    TrtllmBf16Config,
)
from flashinfer.tllm_enums import ActivationType, RoutingMethodType, WeightLayout


@pytest.fixture
def bf16_case():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("BF16 TRTLLM/PrimsTS MoE requires SM100, SM103, or SM107")
    tokens, experts, hidden = 7, 4, 128
    x = (
        torch.linspace(-6, 6, tokens * hidden, device="cuda")
        .to(torch.bfloat16)
        .reshape(tokens, hidden)
    )
    eye = torch.eye(hidden, device="cuda", dtype=torch.bfloat16)
    # Powers of two make the BF16 FC1 intermediate exact, isolating activation
    # semantics and the interleaved weight layout from GEMM rounding differences.
    up = torch.stack([eye * (2**expert) for expert in range(experts)])
    gate = torch.stack([eye * (2.0**-expert) for expert in range(experts)])
    w1, w2 = torch.cat((up, gate), dim=1), eye.expand(experts, -1, -1).contiguous()
    ids = (torch.arange(tokens, device="cuda") % experts).to(torch.int32).unsqueeze(1)
    return x, w1, w2, ids


def _reference(x, ids, alpha=None, beta=None, limit=None):
    experts = ids[:, 0].long()
    powers = 2.0 ** experts.float().unsqueeze(1)
    up, gate = x.float() * powers, x.float() / powers
    if limit is not None:
        clamp = limit[experts].unsqueeze(1)
        up, gate = up.clamp(-clamp, clamp), torch.minimum(gate, clamp)
    a = 1.0 if alpha is None else alpha[experts].unsqueeze(1)
    b = 1.0 if beta is None else beta[experts].unsqueeze(1)
    return (
        (a * torch.tanh(gate / a) * torch.sigmoid(gate)) * (b * torch.tanh(up / b))
    ).to(torch.bfloat16)


@pytest.mark.parametrize("backend", ["trtllm", "prims_ts"])
@pytest.mark.parametrize("from_logits", [False, True])
@pytest.mark.parametrize("parameters", [False, True], ids=["defaults", "per-expert"])
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_bf16_situ_reference_and_graph(
    bf16_case, backend, from_logits, parameters, enable_pdl
):
    x, w1, w2, ids = bf16_case
    tokens, hidden = x.shape
    experts = w1.shape[0]
    view = TrtllmBf16Config.prepare_weights(
        w1,
        w2,
        num_local_experts=experts,
        hidden_size=hidden,
        intermediate_size=hidden,
        activation=SiTU(),
        device=x.device,
    )
    alpha = torch.tensor([2.0, 3.0, 4.0, 5.0], device=x.device) if parameters else None
    beta = torch.tensor([5.0, 9.0, 13.0, 25.0], device=x.device) if parameters else None
    limit = torch.tensor([2.0, 3.0, 4.0, 6.0], device=x.device) if parameters else None
    kwargs = dict(
        hidden_states=x,
        gemm1_weights=view["gemm1_weights"],
        gemm2_weights=view["gemm2_weights"],
        num_experts=experts,
        top_k=1,
        n_group=None,
        topk_group=None,
        intermediate_size=hidden,
        local_expert_offset=0,
        local_num_experts=experts,
        routed_scaling_factor=None,
        routing_method_type=RoutingMethodType.Default.value,
        weight_layout=WeightLayout.BlockMajorK.value,
        activation_type=ActivationType.Situ.value,
        tune_max_num_tokens=tokens,
        enable_pdl=enable_pdl,
        gemm1_alpha=alpha,
        gemm1_beta=beta,
        gemm1_clamp_limit=limit,
    )
    if from_logits:
        entry = getattr(fused_moe, f"{backend}_bf16_moe")
        logits = torch.full(
            (tokens, experts), -80.0, device=x.device, dtype=torch.bfloat16
        )
        logits.scatter_(1, ids.long(), 80.0)
        kwargs.update(routing_logits=logits, routing_bias=None)
    else:
        entry = getattr(fused_moe, f"{backend}_bf16_routed_moe")
        weights = torch.ones_like(ids, dtype=torch.bfloat16)
        kwargs["topk_ids"] = (
            (ids << 16) | (weights.view(torch.int16).int() & 0xFFFF)
        ).contiguous()
    for _ in range(3):
        eager = entry(**kwargs)
    torch.testing.assert_close(
        eager, _reference(x, ids, alpha, beta, limit), atol=0.02, rtol=0.02
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = entry(**kwargs)
    x.mul_(0.5)
    if parameters:
        alpha.mul_(1.25)
        beta.mul_(0.75)
        limit.mul_(1.5)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        captured, _reference(x, ids, alpha, beta, limit), atol=0.02, rtol=0.02
    )


@pytest.mark.parametrize(
    "activation", [SiTU(), SiTU(gate_scale=2.0, linear_scale=5.0, clamp_limit=3.0)]
)
def test_unified_bf16_situ(bf16_case, activation):
    x, w1, w2, ids = bf16_case
    hidden, experts = x.shape[1], w1.shape[0]
    view = TrtllmBf16Config.prepare_weights(
        w1,
        w2,
        num_local_experts=experts,
        hidden_size=hidden,
        intermediate_size=hidden,
        activation=activation,
        device=x.device,
    )
    weights = MoEWeightPack()
    weights.prepare_for("trtllm_bf16_routed", view)
    pack = MoEActivationPack(
        hidden_states_q=x,
        hidden_states_scale=None,
        topk_ids=ids,
        topk_weights=torch.ones_like(ids, dtype=torch.float32),
    )
    config = MoEConfig(
        routing=RoutingConfig(num_experts=experts, top_k=1),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=hidden, local_num_experts=experts),
        activation=activation,
        backend=BackendOptions(candidates=(TrtllmBf16Config(),)),
        execution=ExecutionConfig(tune_max_num_tokens=x.shape[0]),
    )
    actual = MoELayer(config)(pack, weights)
    expected = _reference(
        x, ids, view["gemm1_alpha"], view["gemm1_beta"], view.get("gemm1_clamp_limit")
    )
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("backend", ["TRTLLM", "PRIMS_TS"])
def test_bf16_situ_dense_reference(bf16_case, backend):
    from tests.moe.trtllm_gen_fused_moe_utils import (
        BF16Moe,
        MoeGemmBackend,
        run_moe_test,
    )

    run_moe_test(
        num_tokens=16,
        hidden_size=512,
        intermediate_size=512,
        moe_impl=BF16Moe(),
        routing_config={
            "num_experts": 32,
            "top_k": 2,
            "padding": 8,
            "n_groups": None,
            "top_k_groups": None,
            "routed_scaling": None,
            "has_routing_bias": False,
            "routing_method_type": RoutingMethodType.Renormalize,
            "compatible_moe_impls": [BF16Moe],
            "compatible_intermediate_size": [512],
            "compatible_activation_types": [ActivationType.Situ],
            "enable_autotune": False,
        },
        weight_processing={
            "use_shuffled_weight": True,
            "layout": WeightLayout.BlockMajorK,
            "compatible_moe_impls": [BF16Moe],
            "compatible_gemm_backends": [
                MoeGemmBackend.TRTLLM,
                MoeGemmBackend.PRIMS_TS,
            ],
        },
        activation_type=ActivationType.Situ,
        cache_permute_indices={},
        routing_logits_dtype=torch.bfloat16,
        gemm1_alpha=torch.full((32,), 4.0, device="cuda"),
        gemm1_beta=torch.full((32,), 25.0, device="cuda"),
        gemm1_clamp_limit=torch.full((32,), 6.0, device="cuda"),
        moe_gemm_backend=MoeGemmBackend[backend],
    )


@pytest.mark.parametrize("backend", ["trtllm", "prims_ts"])
def test_bf16_situ_expert_parallel(bf16_case, backend):
    x, w1, w2, ids = bf16_case
    hidden = x.shape[1]
    view = TrtllmBf16Config.prepare_weights(
        w1[2:].contiguous(),
        w2[2:].contiguous(),
        num_local_experts=2,
        hidden_size=hidden,
        intermediate_size=hidden,
        activation=SiTU(),
        device=x.device,
    )
    weights = torch.ones_like(ids, dtype=torch.bfloat16)
    packed = ((ids << 16) | (weights.view(torch.int16).int() & 0xFFFF)).contiguous()
    actual = getattr(fused_moe, f"{backend}_bf16_routed_moe")(
        hidden_states=x,
        gemm1_weights=view["gemm1_weights"],
        gemm2_weights=view["gemm2_weights"],
        topk_ids=packed,
        num_experts=4,
        top_k=1,
        n_group=None,
        topk_group=None,
        intermediate_size=hidden,
        local_expert_offset=2,
        local_num_experts=2,
        routed_scaling_factor=None,
        routing_method_type=RoutingMethodType.Default.value,
        weight_layout=WeightLayout.BlockMajorK.value,
        activation_type=ActivationType.Situ.value,
        tune_max_num_tokens=x.shape[0],
        enable_pdl=True,
    )
    expected = _reference(x, ids)
    expected[ids[:, 0] < 2] = 0
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
