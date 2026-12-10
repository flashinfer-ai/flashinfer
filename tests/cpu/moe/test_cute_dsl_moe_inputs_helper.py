"""Host-side checks of the CuTe DSL MoE autotune profile inputs.

``CuteDslMoEInputsHelper`` draws seeded token permutations while the CuTe DSL
MoE runner is autotuned. The draw must not touch the caller's random state:
reseeding the global generators would set every CUDA device's default
generator to the helper's seed, so all ranks would draw the same stream after
tuning. No GPU work.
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_profile_inputs_leave_cuda_stream_alone():
    torch.manual_seed(1234)
    expected = torch.rand(8, device="cuda")
    torch.manual_seed(1234)
    _profile_tse(_helper())
    assert torch.cuda.initial_seed() == 1234
    assert torch.equal(torch.rand(8, device="cuda"), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_profile_inputs_under_cuda_default_device():
    # The permutations come from a CPU generator, so they must be drawn on the
    # CPU even when the caller's default device is CUDA.
    expected = _profile_tse(_helper())
    with torch.device("cuda"):
        actual = _profile_tse(_helper())
    assert torch.equal(actual.cpu(), expected)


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
