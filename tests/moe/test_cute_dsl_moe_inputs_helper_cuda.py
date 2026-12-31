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

"""CUDA checks of the CuTe DSL MoE autotune profile inputs.

``CuteDslMoEInputsHelper`` must leave the caller's CUDA random state alone and
draw its permutations on the CPU even under a CUDA default device. These checks
need a GPU, so they live here: the CPU lane that runs ``tests/cpu`` has no GPU,
and GPU lanes skip ``tests/cpu``. The host-side checks stay in
``tests/cpu/moe/test_cute_dsl_moe_inputs_helper.py``.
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
