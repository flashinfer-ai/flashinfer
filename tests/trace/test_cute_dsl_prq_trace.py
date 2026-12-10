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

"""Trace schema and reference of the CuTe DSL MoE PRQ quant modes."""

import pytest
import torch

from flashinfer.tllm_enums import ActivationType
from flashinfer.trace.templates.moe import cute_dsl_fused_moe_trace
from tests.moe.test_helpers.prq2_reference import (
    expand_prq_to_nvfp4,
    make_prq_weights,
)

E, H, I, TOP_K, TOKENS = 3, 256, 384, 2, 5


def _inputs(quant_mode, group, device="cpu", scale_span=(-12, 4)):
    fmt = quant_mode[:4]
    gen = torch.Generator().manual_seed(group)
    w = dict(generator=gen, device=device, group=group, scale_span=scale_span)
    w1, s1 = make_prq_weights(fmt, E, I, H, **w)
    w2, s2 = make_prq_weights(fmt, E, H, I, **w)
    a4 = quant_mode.endswith("a4")
    if a4:
        x = torch.randint(0, 256, (TOKENS, H // 2), generator=gen, dtype=torch.uint8)
        x_sf = (
            torch.ldexp(
                torch.ones(TOKENS, H // 16), torch.randint(-4, 2, (TOKENS, H // 16))
            )
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
    else:
        x = (torch.randn(TOKENS, H, generator=gen) * 0.5).to(torch.bfloat16)
        x_sf = None
    ids = torch.rand(TOKENS, E, generator=gen).topk(TOP_K, -1).indices.int()
    to = dict(device=device)
    return dict(
        x=x.to(**to),
        x_sf=None if x_sf is None else x_sf.to(**to),
        token_selected_experts=ids.to(**to),
        token_final_scales=torch.softmax(
            torch.randn(TOKENS, TOP_K, generator=gen), -1
        ).to(**to),
        w1_weight=w1,
        w1_weight_sf=s1,
        w1_alpha=(0.5 + torch.rand(E, generator=gen)).to(**to),
        fc2_input_scale=torch.ones(1, **to) if a4 else None,
        w2_weight=w2,
        w2_weight_sf=s2,
        w2_alpha=(0.5 + torch.rand(E, generator=gen)).to(**to),
        num_experts=E,
        top_k=TOP_K,
        activation_type=ActivationType.Relu2.value,
        quant_mode=quant_mode,
        swap_ab=True,
        use_fused_finalize=False,
    )


@pytest.mark.parametrize("group", [128, 32, 16])
@pytest.mark.parametrize(
    "quant_mode",
    ["prq1_w1a4", "prq2_w2a4", "prq3_w3a4", "prq1_w1a16", "prq2_w2a16", "prq3_w3a16"],
)
def test_prq_trace_schema_and_exported_reference(quant_mode, group):
    from flashinfer import cute_dsl_fused_moe

    inputs = _inputs(quant_mode, group)
    definition = cute_dsl_fused_moe.fi_trace(**inputs)
    assert definition["name"].startswith(f"cute_dsl_fused_moe_{quant_mode}_")
    assert definition["inputs"]["w1_weight"]["shape"] == [
        "num_local_experts",
        "gemm1_out_size",
        "w1_seed_bytes",
    ]
    assert definition["inputs"]["w2_weight_sf"]["shape"] == [
        "num_local_experts",
        "hidden_size",
        "w2_scale_groups",
    ]
    namespace = {}
    exec(compile(definition["reference"], "<exported-reference>", "exec"), namespace)
    actual = namespace["_cute_dsl_fused_moe_reference"](**inputs)
    # The same weights as NVFP4 (sign folded into the E2M1 values) through the
    # W4A4 / W4A16 reference give the same output.
    fmt = quant_mode[:4]
    w1, s1 = expand_prq_to_nvfp4(fmt, inputs["w1_weight"], inputs["w1_weight_sf"])
    w2, s2 = expand_prq_to_nvfp4(fmt, inputs["w2_weight"], inputs["w2_weight_sf"])
    expected = cute_dsl_fused_moe_trace.reference(
        **{
            **inputs,
            "w1_weight": w1,
            "w1_weight_sf": s1,
            "w2_weight": w2,
            "w2_weight_sf": s2,
            "quant_mode": "w4a4" if quant_mode.endswith("a4") else "w4a16",
        }
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("quant_mode", ["prq3_w3a4", "prq3_w3a16"])
def test_prq3_kernel_matches_trace_reference(quant_mode):
    from flashinfer import cute_dsl_fused_moe
    from flashinfer.cute_dsl import is_cute_dsl_available
    from flashinfer.trace.templates.moe import cute_dsl_fused_moe_prq_traces
    from flashinfer.utils import get_compute_capability

    if not is_cute_dsl_available() or not torch.cuda.is_available():
        pytest.skip("Requires CuTe DSL and CUDA")
    if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)):
        pytest.skip("Requires SM100 or SM103")
    # Weight scales near 2^-5 keep the FC2 input far below the NVFP4 range.
    inputs = _inputs(quant_mode, 32, device="cuda", scale_span=(-6, -4))
    actual = cute_dsl_fused_moe(**inputs)
    trace = cute_dsl_fused_moe_prq_traces[quant_mode]
    expected = trace.reference(**inputs)
    # The reference runs FC1 and FC2 in FP32 without the kernel's BF16 FC1
    # output; A4 also skips the kernel's NVFP4 quantization of the FC2 input.
    if quant_mode.endswith("a16"):
        thresholds = dict(max_mismatch_pct=2.0, min_cos_sim=0.999)
    else:
        # NVFP4 FC2 input: only the direction of the output is compared.
        thresholds = dict(max_mismatch_pct=100.0, min_cos_sim=0.98)
    assert trace.check(expected, actual, **thresholds)
