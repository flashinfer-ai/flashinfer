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

from tests.moe.trtllm_gen_fused_moe_utils import (
    FP4Moe,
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
    moe_parametrize,
    run_moe_test,
)

pytestmark = pytest.mark.long_running


@pytest.fixture(scope="module")
def cache_permute_indices():
    return {}


MOE_IMPLS = [
    pytest.param(FP4Moe(quant_mode=QuantMode.FP4_NVFP4_NVFP4), id="NvFP4xNvFP4"),
    pytest.param(FP4Moe(quant_mode=QuantMode.FP4_MXFP4_MXFP8), id="MxFP4xMxFP8"),
    pytest.param(FP4Moe(quant_mode=QuantMode.FP4_MXFP4_Bf16), id="MxFP4xBf16"),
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
