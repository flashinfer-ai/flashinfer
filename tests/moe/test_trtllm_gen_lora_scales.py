# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Block scales for the quantized FC1 output of routed FP4 MoE."""

from unittest.mock import MagicMock

import pytest
import torch

import flashinfer.fused_moe.core as core
from flashinfer.tllm_enums import RoutingMethodType, SfLayout
from flashinfer.utils import get_compute_capability


def _inputs(device, mx, tokens):
    # Zero weights isolate the LoRA delta. Give each route and column block a
    # different magnitude so that an incorrect swizzle changes the result.
    experts, top_k, width = 32, 4, 1024
    vec = 32 if mx else 16
    rows = torch.arange(tokens * top_k, device=device).view(tokens, top_k, 1)
    cols = torch.arange(width // vec, device=device)
    x = (0.5 * (1 + (rows + cols) % 7)).repeat_interleave(vec, dim=-1)
    ids = (rows.squeeze(-1) % experts).int()
    weights = torch.full(ids.shape, 1 / top_k, device=device, dtype=torch.bfloat16)
    scalar = torch.ones(experts, device=device)

    def scales(*shape):
        # E8M0 and E4M3 encodings of 1.0.
        return torch.full(
            shape, 127 if mx else 56, device=device, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)

    return dict(
        topk_ids=(ids, weights),
        routing_bias=None,
        hidden_states=torch.zeros(
            tokens,
            width if mx else width // 2,
            device=device,
            dtype=torch.float8_e4m3fn if mx else torch.uint8,
        ),
        hidden_states_scale=scales(tokens, width // vec),
        hidden_states_scale_layout=SfLayout.layout_linear,
        gemm1_weights=torch.zeros(
            experts, 2 * width, width // 2, device=device, dtype=torch.uint8
        ),
        gemm1_weights_scale=scales(experts, 2 * width, width // vec),
        gemm1_bias=None,
        gemm1_lora_delta=torch.cat((x, x), dim=-1).bfloat16(),
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=torch.zeros(
            experts, width, width // 2, device=device, dtype=torch.uint8
        ),
        gemm2_weights_scale=scales(experts, width, width // vec),
        gemm2_bias=None,
        output1_scale_scalar=scalar,
        output1_scale_gate_scalar=scalar,
        output2_scale_scalar=scalar,
        num_experts=experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=width,
        local_expert_offset=0,
        local_num_experts=experts,
        routed_scaling_factor=None,
        routing_method_type=RoutingMethodType.Renormalize.value,
        enable_pdl=False,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("finalize", [True, False])
def test_lora_scale_output_order(monkeypatch, finalize):
    kwargs = _inputs("cpu", mx=True, tokens=2)
    module = MagicMock()
    native = module.build_and_load.return_value
    namespace = core._build_trtllm_moe_namespace(module)
    monkeypatch.setattr(core, "get_trtllm_moe_sm100_module", lambda: namespace)
    monkeypatch.setattr(core.AutoTuner.get(), "choose_one", lambda *a, **kw: (None, -1))
    mapping = torch.arange(8, dtype=torch.int32)
    activation = torch.empty(8, 1024, dtype=torch.uint8)
    scales = torch.empty(1, 8, 8, 1, 4, dtype=torch.uint8)
    prefix = [None] if finalize else [torch.empty(8, 1024, dtype=torch.bfloat16), None]
    op = native.trtllm_fp4_block_scale_moe
    op.return_value = [*prefix, mapping, activation]
    call = core.trtllm_fp4_block_scale_routed_moe
    default = call(**kwargs, do_finalize=finalize)
    assert op.call_args.args[-1] is False
    assert len(default) == (3 if finalize else 4)
    op.return_value = [*prefix, mapping, activation, scales]
    result = call(**kwargs, do_finalize=finalize, return_activation_scale=True)
    assert op.call_args.args[-1] is True
    assert len(result) == len(default) + 1
    if not finalize:
        assert result[1] is kwargs["topk_ids"][1]
    for actual, expected in zip(
        result[-3:], (mapping, activation, scales), strict=True
    ):
        assert actual.data_ptr() == expected.data_ptr()
        assert actual.shape == expected.shape


@pytest.mark.cpu_only
def test_lora_scale_requires_quantized_activation():
    kw = _inputs("cpu", mx=False, tokens=2)
    call = core.trtllm_fp4_block_scale_routed_moe
    with pytest.raises(ValueError, match="static NVFP4"):
        call(**kw, per_token_scale=torch.ones(2), return_activation_scale=True)
    kw["hidden_states"] = torch.empty(2, 1024, dtype=torch.bfloat16)
    kw["hidden_states_scale"] = None
    with pytest.raises(ValueError, match="MXFP8"):
        call(**kw, return_activation_scale=True)
    kw["gemm1_lora_delta"] = None
    with pytest.raises(ValueError, match="gemm1_lora_delta"):
        call(**kw, return_activation_scale=True)


@pytest.mark.parametrize("mx", [True, False], ids=["mxfp8", "nvfp4"])
@pytest.mark.parametrize("tile", [16, 128])
@pytest.mark.parametrize("finalize", [True, False])
def test_dequantize_lora_activation(monkeypatch, mx, tile, finalize):
    if not torch.cuda.is_available() or get_compute_capability(
        torch.device("cuda")
    ) not in ((10, 0), (10, 3)):
        pytest.skip("Requires SM100 or SM103")
    # Pin a tile with its default configuration to exercise both scale layouts.
    kw = _inputs("cuda", mx, tokens=1024)
    monkeypatch.setattr(
        core.AutoTuner.get(), "choose_one", lambda *a, **kw: (None, [tile, -1])
    )
    result = core.trtllm_fp4_block_scale_routed_moe(
        **kw, do_finalize=finalize, return_activation_scale=True
    )
    mapping, activation, scales = result[-3:]
    assert scales.shape[2:] == ((8, 1, 4) if tile == 16 else (32, 4, 4))
    rows = mapping.flatten().long()
    assert (rows >= 0).all()
    # Sample the first value of every block. The two halves of the FC1
    # delta are identical, so the expected post-activation is x * SiLU(x).
    vec = 32 if mx else 16
    x = kw["gemm1_lora_delta"].flatten(0, 1)[:, :1024:vec].float()
    scale_bytes = scales.permute(0, 3, 2, 1, 4).reshape(-1, scales.size(1) * 4)[rows]
    if mx:
        values = activation[rows, ::vec].view(torch.float8_e4m3fn).float()
        decoded = values * torch.exp2(scale_bytes.float() - 127)
    else:
        codes = activation[rows, :: vec // 2] & 15
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
        decoded = levels[codes.long()] * scale_bytes.view(torch.float8_e4m3fn).float()
    torch.testing.assert_close(
        decoded, x * torch.nn.functional.silu(x), rtol=0.08, atol=0.002
    )
