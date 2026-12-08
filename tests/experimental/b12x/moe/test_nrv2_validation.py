"""CPU controls for BF16 stage checks and exact route reconstruction."""

from types import SimpleNamespace

import pytest
import torch

from tests.experimental.b12x.moe.nrv2_validation import (
    check_prefill_stages,
    projection_interval,
)


def _case():
    x = torch.full((2, 4), 0.25, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    weights = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
    up = torch.stack([torch.ones(4, 4), torch.full((4, 4), 2.0)]).bfloat16()
    down = torch.full((2, 4, 4), 0.25, dtype=torch.bfloat16)
    activations = torch.empty(2, 2, 4, dtype=torch.bfloat16)
    contributions = torch.empty_like(activations)
    for row in range(2):
        for slot in range(2):
            expert = ids[row, slot]
            projected = (x[row].float() @ up[expert].float().T).bfloat16()
            activations[row, slot] = projected.float().relu().square().bfloat16()
            contribution = (
                activations[row, slot].float() @ down[expert].float().T
            ).bfloat16()
            contributions[row, slot] = (
                contribution.float() * weights[row, slot].bfloat16().float()
            ).bfloat16()
    total = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(2):
        total.add_(contributions[:, slot].float())
    # The last entries exceed the initialized launch capacity.
    packed = torch.full((193,), 4, dtype=torch.int32)
    packed[:2] = torch.tensor([3, 0])
    packed[64:66] = torch.tensor([1, 2])
    packed[192] = 777
    binding = SimpleNamespace(
        fused_launch=SimpleNamespace(
            weight_layout="nrv2",
            element_dtype="bf16",
            activation="relu2",
            direct_topk_routes=False,
            tc_decode_fused_sum=False,
            prefill_fused_sum_fp32=False,
            moe_block_size=64,
            hidden_size=4,
            intermediate_size=4,
            num_experts=2,
            top_k=2,
            apply_router_weight_on_input=False,
        ),
        route_block_size_m=64,
        route_pack_launches=SimpleNamespace(
            block_size=64,
            num_experts=2,
            numel_capacity=4,
            max_packed_routes=192,
            max_route_blocks=3,
        ),
        route_expert_map=None,
        output_expert_map=None,
        apply_router_weight_on_input=False,
        intermediate_cache2=activations.flatten(),
        intermediate_cache13=contributions.flatten(),
        packed_route_indices=packed,
        block_expert_ids=torch.tensor([0, 1, -1, 777], dtype=torch.int32),
        expert_counts=torch.tensor([2, 2], dtype=torch.int32),
        expert_offsets=torch.tensor([2, 66, 128], dtype=torch.int32),
        packed_route_count=torch.tensor([128], dtype=torch.int32),
    )
    return dict(
        binding=binding,
        x=x,
        ids=ids,
        weights=weights,
        actual=total.bfloat16(),
        decode=lambda expert: (up[expert], down[expert]),
        num_experts=2,
        intermediate_size=4,
    )


def test_bf16_stage_contract_accepts_reordered_packing():
    case = _case()
    check_prefill_stages(**case)
    case["binding"].packed_route_indices[:2] = torch.tensor([0, 3])
    check_prefill_stages(**case)
    # The prepared binding can omit its optional arena block-size hint.
    case["binding"].route_block_size_m = None
    check_prefill_stages(**case)


@pytest.mark.parametrize(
    "corruption,message",
    [
        ("route", "route membership differs"),
        ("padding", "unused packed routes"),
        ("block", "unused block expert IDs"),
        ("activation", "FC1 activation: .*outside the stage interval"),
        ("contribution", "FC2 weighted contribution: .*outside the stage interval"),
        ("sum", "exact slot-order sum"),
        ("nan", "FC1 activations contains nonfinite"),
        ("shape", "output or route-weight shape"),
    ],
)
def test_bf16_stage_contract_rejects_corruption(corruption, message):
    case = _case()
    binding = case["binding"]
    if corruption == "route":
        binding.packed_route_indices[0] = 1
    elif corruption == "padding":
        binding.packed_route_indices[128] = 0
    elif corruption == "block":
        binding.block_expert_ids[2] = 0
    elif corruption == "activation":
        binding.intermediate_cache2[0] += 0.125
    elif corruption == "contribution":
        binding.intermediate_cache13[0] += 0.125
        contributions = binding.intermediate_cache13.view(2, 2, 4)
        total = torch.zeros_like(case["actual"], dtype=torch.float32)
        for slot in range(2):
            total.add_(contributions[:, slot].float())
        case["actual"] = total.bfloat16()
    elif corruption == "sum":
        case["actual"][0, 0] += 0.125
    elif corruption == "nan":
        binding.intermediate_cache2[0] = float("nan")
    else:
        case["actual"] = case["actual"][:, :3]
    with pytest.raises((AssertionError, ValueError), match=message):
        check_prefill_stages(**case)


def test_projection_budget_spans_bf16_midpoint():
    inputs = torch.tensor([[1.0, 1 / 256]], dtype=torch.bfloat16)
    weight = torch.ones(1, 2, dtype=torch.bfloat16)
    lower, upper = projection_interval(inputs, weight)
    assert lower.item() < 1.00390625 < upper.item()
    assert lower.bfloat16().item() == 1.0
    assert upper.bfloat16().item() == 1.0078125


def test_nrv2_nvfp4_control_preserves_exact_payload_and_scale_bytes():
    from tests.experimental.b12x.moe.nrv2_validation import expand_nrv2_projection

    e, n, k = 2, 128, 256
    seeds = torch.arange(e * n * k // 8).reshape(e, n, k // 8).to(torch.uint16)
    scale_bytes = torch.tensor([0, 128, 1, 129, 24, 152, 40, 168], dtype=torch.uint8)
    scales = scale_bytes.repeat(e * n * k // 128 // 8).reshape(e, n, k // 128)
    payload, swizzled = expand_nrv2_projection(seeds, scales.view(torch.float8_e4m3fn))
    restored = (
        swizzled.reshape(e, n // 128, k // 64, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(e, n, k // 16)
    )
    assert torch.equal(restored, (scales & 127).repeat_interleave(8, -1))
    # Test the sign bits, including negative zero and negative subnormal scales.
    words = sum(payload[..., j::4].long() << (8 * j) for j in range(4))
    original = (seeds.long() * 1664525 + 1013904223) & 0xFFFFFFFF
    assert torch.equal(
        words, original ^ ((scales.long() >> 7).repeat_interleave(16, -1) * 0x88888888)
    )


def test_a4_bf16_order_check_accepts_two_local_ulps_and_zero():
    from tests.experimental.b12x.moe.nrv2_validation import check_a4_equivalence

    reference = torch.full((32,), 0.06640625, dtype=torch.bfloat16)
    reference[0] = 0.25
    actual = reference.clone()
    actual[1] += 0.0009765625
    # The existing NVFP4 policy uses max(8e-4, 3*amplitude*2**-8).
    bound = max(8e-4, 3 * float(reference.abs().max()) * 2**-8)
    metrics = check_a4_equivalence(actual, reference, absolute_bound=bound)
    assert metrics["relative_l2"] < 0.01
    check_a4_equivalence(torch.zeros(4), torch.zeros(4), absolute_bound=8e-4)


def test_a4_bf16_order_check_rejects_aggregate_drift_and_large_outlier():
    from tests.experimental.b12x.moe.nrv2_validation import check_a4_equivalence

    reference = torch.full((32,), 0.03125, dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="aggregate error"):
        check_a4_equivalence(reference + 0.00048828125, reference, absolute_bound=8e-4)
    reference = torch.full((4096,), 0.25, dtype=torch.bfloat16)
    actual = reference.clone()
    actual[0] += 0.00390625
    with pytest.raises(AssertionError, match="BF16 bound"):
        check_a4_equivalence(actual, reference, absolute_bound=3 * 0.25 * 2**-8)


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("corruption", [None, "count", "route", "weight", "pointer"])
def test_a4_route_check_keeps_exact_live_state(corruption, deterministic):
    from tests.experimental.b12x.moe.nrv2_validation import check_a4_dynamic_routes

    x = torch.ones(2, 4, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    weights = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
    token_map = torch.zeros(32, dtype=torch.int32)
    token_map[:2], token_map[16:18] = (
        (torch.tensor([0, 3]), torch.tensor([2, 1]))
        if deterministic
        else (torch.tensor([0, 1]), torch.tensor([1, 0]))
    )
    token_weights = torch.zeros(32)
    token_weights[:2], token_weights[16:18] = (
        torch.tensor([0.25, 0.5]),
        torch.tensor([0.5, 0.75]),
    )
    binding = SimpleNamespace(
        a=x,
        topk_ids=ids,
        topk_weights=weights,
        deterministic_output=deterministic,
        row_counts=torch.tensor([2, 2]),
        expert_tile_base=torch.tensor([0, 1, 2]),
        token_map=token_map,
        token_weights=token_weights,
    )
    if corruption == "count":
        binding.row_counts[0] += 1
    elif corruption == "route":
        binding.token_map[0] = 1
    elif corruption == "weight":
        binding.token_weights[0] += 0.001
    elif corruption == "pointer":
        binding.a = x.clone()
    if corruption is None:
        check_a4_dynamic_routes(binding, x, ids, weights, num_experts=2, tile_m=16)
    else:
        with pytest.raises(AssertionError):
            check_a4_dynamic_routes(binding, x, ids, weights, num_experts=2, tile_m=16)
