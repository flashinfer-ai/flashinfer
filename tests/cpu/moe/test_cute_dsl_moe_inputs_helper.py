"""Host-side checks of the CuTe DSL MoE autotune profile inputs.

``CuteDslMoEInputsHelper`` draws seeded token permutations while the CuTe DSL
MoE runner is autotuned. The draw must not touch the caller's random state:
reseeding the global generators would set every CUDA device's default
generator to the helper's seed, so all ranks would draw the same stream after
tuning. No GPU work: the CUDA checks are in
``tests/moe/test_cute_dsl_moe_inputs_helper_cuda.py`` because GPU lanes skip
``tests/cpu``.
"""

import pytest
import torch

from flashinfer.fused_moe.cute_dsl._inputs_helper import CuteDslMoEInputsHelper

NUM_TOKENS = 64


def _helper():
    return CuteDslMoEInputsHelper(
        num_experts=256, top_k=8, num_local_experts=16, local_expert_offset=0
    )


def _profile_tse(helper):
    per_expert = helper.generate_num_tokens_per_expert(NUM_TOKENS, approx_max_load=True)
    return helper.generate_token_selected_experts(
        num_tokens=NUM_TOKENS,
        num_tokens_per_expert=per_expert,
        device=torch.device("cpu"),
        dtype=torch.int32,
    )


def test_profile_inputs_do_not_reseed_device_generators(monkeypatch):
    reseeded = []
    monkeypatch.setattr(
        torch.cuda, "manual_seed_all", lambda seed: reseeded.append(("all", seed))
    )
    monkeypatch.setattr(
        torch.cuda, "manual_seed", lambda seed: reseeded.append(("one", seed))
    )
    _profile_tse(_helper())
    assert reseeded == []


def test_profile_inputs_leave_cpu_stream_alone():
    torch.manual_seed(1234)
    expected = torch.rand(8)
    torch.manual_seed(1234)
    _profile_tse(_helper())
    assert torch.initial_seed() == 1234
    assert torch.equal(torch.rand(8), expected)


def test_profile_inputs_do_not_depend_on_global_seed():
    torch.manual_seed(0)
    first = _profile_tse(_helper())
    torch.manual_seed(99)
    second = _profile_tse(_helper())
    assert torch.equal(first, second)
    # Every token still gets distinct experts in its filled slots.
    for row in first.tolist():
        picked = [e for e in row if e >= 0]
        assert len(picked) == len(set(picked))


@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("num_tokens", [1, 3])
def test_profile_uses_first_route_prefix(top_k, num_tokens):
    # Include remote experts, padding, and an unused second sample.
    routes = torch.full((2, 4, 2), -1, dtype=torch.int32)
    routes[0, :3] = torch.tensor([[5, 0], [5, 6], [7, 4]])
    routes = routes[:, :, :top_k]
    helper = CuteDslMoEInputsHelper(8, top_k, 4, local_expert_offset=4, routes=routes)
    inputs = [torch.empty(0), None, torch.zeros(num_tokens, top_k, dtype=torch.int32)]
    profiled = helper.inputs_pre_hook(inputs)
    assert profiled[0] is inputs[0] and profiled[1] is None
    assert torch.equal(profiled[2], routes[0, :num_tokens])
    assert profiled[2].is_contiguous()
    profiled[2].fill_(-1)
    assert routes[0, 0, 0] == 5
    assert (inputs[2] == 0).all()


@pytest.mark.parametrize("shape", [(2, 2), (0, 2, 2), (1, 0, 2), (1, 2, 1)])
def test_profile_rejects_invalid_route_shape(shape):
    with pytest.raises(ValueError, match="tune_expert_routes"):
        CuteDslMoEInputsHelper(8, 2, 8, routes=torch.empty(shape, dtype=torch.int32))


def test_profile_requires_int32_routes():
    with pytest.raises(TypeError, match="int32"):
        CuteDslMoEInputsHelper(8, 2, 8, routes=torch.empty(1, 2, 2))


@pytest.mark.parametrize("row", [[0, -1], [8, 1], [4, 4]])
def test_profile_validates_only_used_route_rows(row):
    routes = torch.tensor([[[0, 7], row]], dtype=torch.int32)
    helper = CuteDslMoEInputsHelper(8, 2, 8, routes=routes)
    helper.inputs_pre_hook([None, None, routes[0, :1]])
    with pytest.raises(ValueError, match="distinct global expert IDs"):
        helper.inputs_pre_hook([None, None, routes[0]])
    with pytest.raises(ValueError, match="at least 3 rows"):
        helper.inputs_pre_hook([None, None, torch.empty(3, 2, dtype=torch.int32)])


@pytest.mark.parametrize("quant_mode", ["w4a4", "w4a8"])
def test_profile_routes_preserve_tactic_cache_keys(quant_mode):
    pytest.importorskip("cutlass")
    from flashinfer.fused_moe.cute_dsl.tuner import CuteDslFusedMoERunner

    kwargs = dict(
        forward_impl=lambda *args, **kwargs: None,
        num_experts=8,
        top_k=2,
        num_local_experts=4,
        local_expert_offset=4,
        quant_mode=quant_mode,
    )
    routes = torch.tensor([[[5, 0], [5, 6]]], dtype=torch.int32)
    default = CuteDslFusedMoERunner(**kwargs)
    sampled = CuteDslFusedMoERunner(**kwargs, tune_expert_routes=routes)
    assert hash(default) == hash(sampled)
    assert default.get_cache_key_extras([]) == sampled.get_cache_key_extras([])
    inputs = [None, None, torch.zeros_like(routes[0])]
    profiled = sampled.tuning_config.inputs_pre_hook(inputs)
    assert torch.equal(profiled[2], routes[0])
