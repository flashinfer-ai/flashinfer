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

"""GPU staged-routing checks for the Prims-TS MoE runner.

Relocated from tests/cpu/prims_ts/test_moe_runner_ffi_tensors.py: these
tests drive ``trtllm_moe_run_routing`` on an SM100-family GPU, while the
tests/cpu tree must stay runnable without one (pytest.ini: cpu_only
identifies tests that do not use any GPU), so they could never execute
from their old home.
"""

import pytest
import torch

from flashinfer.prims_ts.moe.config_mapper import (
    map_trtllm_bf16_moe_tactic,
    map_trtllm_deepseek_fp8_moe_tactic,
)
from flashinfer.prims_ts.moe.runner import _torch_views_of_ffi_tensors
from flashinfer.prims_ts.utils import is_prims_ts_available
from flashinfer.tllm_enums import (
    ActivationType,
    Fp8QuantizationType,
    RoutingMethodType,
    WeightLayout,
)
from flashinfer.utils import get_compute_capability


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_deepseek_staged_buffers_share_token_axis():
    """DeepSeek fp8: all staged buffers must use the same padded token extent.

    The 128-KiB allocation minimum can pad narrow FP8 FC1 buffers to more rows
    than the wider BF16 FC2 output. Prims-TS also uses the FP32 scale width as
    its token extent, so mismatched allocations make FC2 write past its buffer.
    """
    major, minor = get_compute_capability(torch.device("cuda"))
    if major != 10:
        pytest.skip("Prims-TS MoE requires an SM100-family GPU")
    if not is_prims_ts_available():
        pytest.skip("Prims-TS dependencies are unavailable")

    from flashinfer.fused_moe.core import get_trtllm_moe_sm100_module

    device = torch.device("cuda")
    num_tokens = 32
    num_experts = 8
    top_k = 2
    hidden_size = 1024
    intermediate_size = 512
    pair = map_trtllm_deepseek_fp8_moe_tactic(
        [-1, -1],
        sm_arch=major * 10 + minor,
        num_tokens=num_tokens,
        top_k=top_k,
        num_local_experts=num_experts,
        weight_layout=int(WeightLayout.MajorK),
        enable_pdl=False,
    )
    empty_indices = torch.empty(0, dtype=torch.int32, device=device)
    empty_weights = torch.empty(0, dtype=torch.bfloat16, device=device)
    locality_counters = (
        torch.full((64,), 0x7FFFFFFF, dtype=torch.int32, device=device),
        torch.full((64,), 0x7FFFFFFF, dtype=torch.int32, device=device),
    )

    routing_out = (
        get_trtllm_moe_sm100_module().moe_op.trtllm_moe_run_routing_fp8_block_scale(
            torch.zeros((num_tokens, num_experts), dtype=torch.bfloat16, device=device),
            None,
            empty_indices,
            empty_weights,
            torch.zeros(
                (num_tokens, hidden_size),
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            torch.ones(
                (hidden_size // 128, num_tokens),
                dtype=torch.float32,
                device=device,
            ),
            torch.zeros(
                (num_experts, 2 * intermediate_size, hidden_size),
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            torch.ones(
                (num_experts, 2 * intermediate_size // 128, hidden_size // 128),
                dtype=torch.float32,
                device=device,
            ),
            torch.zeros(
                (num_experts, hidden_size, intermediate_size),
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            torch.ones(
                (num_experts, hidden_size // 128, intermediate_size // 128),
                dtype=torch.float32,
                device=device,
            ),
            num_experts,
            top_k,
            None,
            None,
            intermediate_size,
            0,
            num_experts,
            None,
            int(RoutingMethodType.Renormalize),
            False,
            [int(pair.tile_n), int(pair.moe_config_index)],
            int(WeightLayout.MajorK),
            int(ActivationType.Swiglu),
            int(Fp8QuantizationType.DeepSeekFp8),
            True,
            None,
            *locality_counters,
        )
    )
    torch.cuda.synchronize()
    for counters in locality_counters:
        assert counters[0].item() == 0
        assert counters[32].item() == 0
    (
        _expert_weights,
        _expanded_idx_to_permuted_idx,
        _permuted_idx_to_token_idx,
        _tile_idx,
        _mn_limit,
        _num_non_exiting_ctas,
        _total_num_padded_tokens,
        gemm1_output,
        gemm1_output_scale,
        activation_output,
        activation_output_scale,
        gemm2_output,
    ) = _torch_views_of_ffi_tensors(routing_out)

    token_extents = {
        int(gemm1_output.shape[0]),
        int(gemm1_output_scale.shape[1]),
        int(activation_output.shape[0]),
        int(activation_output_scale.shape[1]),
        int(gemm2_output.shape[0]),
    }
    assert len(token_extents) == 1
    assert token_extents.pop() >= 256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_unpartitioned_staged_routing_checks_full_weight_shape():
    major, minor = get_compute_capability(torch.device("cuda"))
    if major != 10:
        pytest.skip("Prims-TS MoE requires an SM100-family GPU")
    if not is_prims_ts_available():
        pytest.skip("Prims-TS dependencies are unavailable")

    from flashinfer.fused_moe.core import get_trtllm_moe_sm100_module

    device = torch.device("cuda")
    num_tokens, num_experts, top_k = 1, 8, 2
    hidden_size, intermediate_size = 512, 256
    pair = map_trtllm_bf16_moe_tactic(
        [-1, -1],
        sm_arch=major * 10 + minor,
        activation_type=int(ActivationType.Swiglu),
        num_tokens=num_tokens,
        top_k=top_k,
        num_local_experts=num_experts,
        weight_layout=int(WeightLayout.MajorK),
        fc1_has_bias=False,
        fc2_has_bias=False,
        enable_pdl=False,
        has_gemm1_alpha=False,
        has_gemm1_beta=False,
        has_gemm1_clamp_limit=False,
    )
    empty_indices = torch.empty(0, dtype=torch.int32, device=device)
    empty_weights = torch.empty(0, dtype=torch.bfloat16, device=device)
    wrong_fc1 = torch.empty(
        (num_experts, 2 * intermediate_size - 32, hidden_size),
        dtype=torch.bfloat16,
        device=device,
    )
    fc2 = torch.empty(
        (num_experts, hidden_size, intermediate_size),
        dtype=torch.bfloat16,
        device=device,
    )

    with pytest.raises(RuntimeError, match="intermediate_size has incorrect shape"):
        get_trtllm_moe_sm100_module().moe_op.trtllm_moe_run_routing(
            torch.zeros((num_tokens, num_experts), dtype=torch.bfloat16, device=device),
            None,
            empty_indices,
            empty_weights,
            torch.zeros((num_tokens, hidden_size), dtype=torch.bfloat16, device=device),
            wrong_fc1,
            fc2,
            num_experts,
            top_k,
            None,
            None,
            intermediate_size,
            0,
            num_experts,
            None,
            int(RoutingMethodType.Renormalize),
            True,
            int(WeightLayout.MajorK),
            False,
            [int(pair.tile_n), int(pair.moe_config_index)],
            int(ActivationType.Swiglu),
            True,
            None,
            None,
            None,
        )
