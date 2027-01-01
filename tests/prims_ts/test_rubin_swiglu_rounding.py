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

from dataclasses import replace

from unittest import SkipTest
from unittest.mock import patch

import torch


def test_rubin_nvfp4_swiglu_scope():
    from flashinfer.prims_ts.moe.config_mapper import map_trtllm_nvfp4_moe_tactic
    from flashinfer.prims_ts.batched_gemm.config_types import ActKind, DType

    pair = map_trtllm_nvfp4_moe_tactic([64, 6], sm_arch=107)
    cfg = pair.fc1.cfg.build()
    assert cfg.is_rubin_nvfp4_swiglu_output
    assert not pair.fc2.cfg.build().is_rubin_nvfp4_swiglu_output
    for override in (
        dict(sm_arch=100),
        dict(dtype_c=int(DType.BF16)),
        dict(act_kind=int(ActKind.GEGLU)),
        dict(has_gemm1_alpha=1),
        dict(use_global_scales=0),
        dict(use_per_token_sf_b=1),
    ):
        assert not replace(cfg, **override).is_rubin_nvfp4_swiglu_output


def test_rubin_nvfp4_swiglu_rounding():
    """Exercise FP4 and block-scale boundaries on identical packed inputs."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        raise SkipTest("Requires SM107")
    from flashinfer.autotuner import AutoTuner
    from flashinfer.fused_moe import (
        prims_ts_fp4_block_scale_moe,
        trtllm_fp4_block_scale_moe,
    )
    from flashinfer.tllm_enums import ActivationType, RoutingMethodType

    gen = torch.Generator(device="cuda").manual_seed(91027)
    m, h, i, e = 768, 2048, 384, 128

    def packed(*size):
        return torch.randint(256, size, device="cuda", generator=gen, dtype=torch.uint8)

    def scales(*size):
        # Positive finite E4M3 scales, including non-powers of two.
        return torch.randint(
            48, 96, size, device="cuda", generator=gen, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)

    args = dict(
        routing_bias=None,
        gemm1_weights=packed(e, 2 * i, h // 2),
        gemm1_weights_scale=scales(e, 2 * i, h // 16),
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=packed(e, h, i // 2),
        gemm2_weights_scale=scales(e, h, i // 16),
        gemm2_bias=None,
        output1_scale_scalar=torch.linspace(0.0011, 0.0037, e, device="cuda"),
        output1_scale_gate_scalar=torch.linspace(0.00011, 0.00037, e, device="cuda"),
        output2_scale_scalar=torch.linspace(0.007, 0.011, e, device="cuda"),
        num_experts=e,
        top_k=8,
        n_group=0,
        topk_group=0,
        intermediate_size=i,
        local_expert_offset=0,
        local_num_experts=e,
        routed_scaling_factor=1.0,
        routing_method_type=int(RoutingMethodType.RenormalizeNaive),
        do_finalize=True,
        activation_type=int(ActivationType.Swiglu),
    )
    # Pin the native token-64 kernels. Use separate finalization on both sides.
    tuner = AutoTuner.get()

    def choose(name, runners, config, inputs, **kwargs):
        return runners[0], tactic

    with patch.object(tuner, "choose_one", choose):
        for _ in range(32):
            args.update(
                hidden_states=packed(m, h // 2),
                hidden_states_scale=scales(m, h // 16),
                routing_logits=torch.rand(m, e, device="cuda", generator=gen)
                .argsort(-1)
                .to(torch.bfloat16)
                / 32,
            )
            tactic = [64, 2]
            expected = trtllm_fp4_block_scale_moe(**args)
            expected = (
                expected if isinstance(expected, torch.Tensor) else expected[0]
            ).clone()
            tactic = [64, 6]
            actual = prims_ts_fp4_block_scale_moe(**args, use_fused_finalize=False)
            actual = actual if isinstance(actual, torch.Tensor) else actual[0]
            assert expected.shape == (m, h)
            assert torch.isfinite(expected).all() and torch.count_nonzero(expected) > 0
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
