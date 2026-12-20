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

from contextlib import nullcontext
import math
import os
import struct

import pytest
from flashinfer.fused_moe.core import ActivationType, get_cutlass_fused_moe_module
from flashinfer.tllm_enums import DEFAULT_SITU_BETA, DEFAULT_SITU_LINEAR_BETA
import torch
from torch.nn import functional as F

import flashinfer.fused_moe as fused_moe
from flashinfer.jit.cpp_ext import is_cuda_version_at_least
from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config
from flashinfer.utils import (
    get_compute_capability,
    is_sm90a_supported,
    is_sm100a_supported,
    is_sm12x_supported,
)
from flashinfer import (
    autotune,
    fp4_quantize,
    mxfp4_dequantize,
    mxfp4_quantize,
    mxfp8_dequantize_host,
    mxfp8_quantize,
    mxfp4_dequantize_host,
)
from tests.quantization.test_helpers.utils_fp4 import nvfp4_global_encode_scale_te

from . import utils as moe_utils

_CUTLASS_MOE_SUPPORTED_ARCHES = {
    (8, 9),
    (9, 0),
    (10, 0),
    (10, 3),
    (10, 7),
    (11, 0),
    (12, 0),
    (12, 1),
}
_CUTLASS_MOE_ARCH_SKIP = pytest.mark.skipif(
    get_compute_capability(torch.device("cuda")) not in _CUTLASS_MOE_SUPPORTED_ARCHES,
    reason="CUTLASS fused MoE is not supported on this architecture",
)

# Peak host RSS 139-210 GiB on B200/GB200/GB300, 286 GiB on VR200 and up to
# 119 GiB on H100 (flashinfer-ci nightlies, 2026-10), when compiling cold.
# The host-heavy slot keeps that away from other host-heavy files without
# idling the other GPUs, as for test_unified_moe_cutlass.py.
pytestmark = pytest.mark.host_memory_heavy

FLOAT4_E2M1_MAX = 6.0
FLOAT8_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max
FP8_DTYPE = torch.float8_e4m3fn

set_nvfp4_4over6_env = moe_utils.set_nvfp4_4over6_env


def make_situ_scales(num_experts):
    """Per-expert SiTU-GLU tanh scales, deliberately different from DEFAULT_SITU_BETA /
    DEFAULT_SITU_LINEAR_BETA so a kernel silently falling back to those would fail."""
    return {
        "situ_beta": torch.full((num_experts,), 5.0, dtype=torch.float32).cuda(),
        "situ_linear_beta": torch.full(
            (num_experts,), 18.0, dtype=torch.float32
        ).cuda(),
    }


def dynamic_per_tensor_fp8_quant(x: torch.tensor) -> tuple[torch.tensor, torch.tensor]:
    fp8_traits_max = FLOAT8_E4M3_MAX
    fp8_traits_min = -FLOAT8_E4M3_MAX
    fp8_max = torch.tensor(fp8_traits_max).float()
    one = torch.tensor(1.0).float()

    x_max = x.abs().max().float()
    scale = x_max / fp8_max
    iscale = one / scale
    out = (x.float() * iscale).clamp(fp8_traits_min, fp8_traits_max).to(FP8_DTYPE)
    return out, scale.view((1,))


def gen_tensor(shape, dtype, stype=None, scale=1.0):
    x = torch.randn(*shape, dtype=dtype).cuda() * scale
    return x.to(stype) if stype else x


def cast_to_representable(x):
    x_q, x_scale = dynamic_per_tensor_fp8_quant(x)
    x = x_q.to(x.dtype) * x_scale.to(x.dtype)
    return x


def convert_swizzled_to_linear(a_sf_swizzled: torch.Tensor, m, k, block_size):
    m_tiles = (m + 128 - 1) // 128
    f = block_size * 4
    k_tiles = (k + f - 1) // f
    tmp = torch.reshape(a_sf_swizzled, (1, m_tiles, k_tiles, 32, 4, 4))
    tmp = torch.permute(tmp, (0, 1, 4, 3, 2, 5))
    out = tmp.reshape(m_tiles * 128, k_tiles * f // block_size)
    return out[0:m, 0 : k // block_size]


def dequantize_nvfp4_to_dtype(
    tensor_fp4, tensor_sf, global_scale, dtype, device, block_size=16
):
    """Dequantize the fp4 tensor back to high precision."""
    # Two fp4 values are packed into one uint8.
    assert tensor_fp4.dtype == torch.uint8
    m, packed_k = tensor_fp4.shape
    k = packed_k * 2
    tensor_f32 = break_fp4_bytes(tensor_fp4, dtype)
    tensor_f32 = tensor_f32.reshape(m, k // block_size, block_size)
    tensor_sf = tensor_sf.view(torch.float8_e4m3fn)
    tensor_sf = convert_swizzled_to_linear(tensor_sf, m, k, block_size)
    tensor_sf_dtype = tensor_sf.to(torch.float32) / global_scale

    # scale the tensor
    out = (tensor_f32 * tensor_sf_dtype.unsqueeze(-1)).reshape(m, k)
    return out.to(dtype=dtype)


def break_fp4_bytes(a, dtype):
    assert a.dtype == torch.uint8
    m, n = a.shape

    # Vectorized nibble processing
    a_flat = a.flatten()
    high = (a_flat & 0xF0) >> 4  # Upper nibbles
    low = a_flat & 0x0F  # Lower nibbles

    # Combine nibbles for batch processing
    combined = torch.stack((low, high), dim=1).flatten()

    # Vectorized sign and magnitude extraction
    signs = (combined & 0x08).to(torch.bool)  # Sign bits
    abs_vals = (combined & 0x07).to(torch.long)  # Magnitude indices

    # Device-aware lookup and sign application
    kE2M1ToFloat = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32
    )
    kE2M1 = kE2M1ToFloat.to(device=a.device)
    values = kE2M1[abs_vals] * torch.where(signs, -1.0, 1.0)

    # Reshape to final form
    return values.reshape(m, n * 2).to(dtype=dtype)


def break_int4_bytes_to_int8(packed):
    low = (packed & 0x0F).to(torch.int8)
    high = ((packed >> 4) & 0x0F).to(torch.int8)
    low = torch.where(low >= 8, low - 16, low)
    high = torch.where(high >= 8, high - 16, high)
    return torch.stack([low, high], dim=-1).reshape(packed.shape[0], -1)


def dequantize_int4_to_dtype(
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int,
    dtype: torch.dtype,
    weight_scale_2: torch.Tensor = None,
) -> torch.Tensor:
    # unpack: [N, K//2] -> [N, K]
    unpacked = break_int4_bytes_to_int8(packed_weight)
    scale_expanded = weight_scale.repeat_interleave(group_size, dim=1)
    dequant = unpacked.float() * scale_expanded.float()
    if weight_scale_2 is not None:
        dequant = dequant / weight_scale_2.float()
    return dequant.to(dtype)


def compute_routing(
    router_logits: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute routing weights and selected experts from router logits.

    Args:
        router_logits (torch.Tensor): Router logits of shape [batch_size, num_experts]
        top_k (int): Number of experts to route to per token

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple containing:
            - routing_weights: Expert weights of shape [batch_size, top_k]
            - selected_experts: Expert indices of shape [batch_size, top_k]
    """
    routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
    routing_weights, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
    routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
    routing_weights = routing_weights.float()
    return routing_weights, selected_experts


def torch_moe_nvfp4(
    a, w1, w2, topk, topk_weight, topk_ids, activation_type, swiglu_limit=None
):
    B, D = a.shape
    a = a.view(B, -1, D).repeat(1, topk, 1).reshape(-1, D)
    out = torch.zeros(B * topk, w2.shape[1], dtype=a.dtype, device=a.device)
    # score = torch.softmax(score, dim=-1, dtype=torch.float32)
    # topk_weight, topk_ids = torch.topk(score, topk)
    topk_weight = topk_weight.view(-1)
    topk_ids = topk_ids.view(-1)
    # w1 needs to be swapped in terms of gate and up_proj

    if activation_type == ActivationType.Swiglu:

        def act(weight, mask):
            m = weight.shape[0]
            assert m % 2 == 0
            w1_expert, w3_expert = weight[m // 2 :, :], weight[: m // 2, :]
            return F.silu(a[mask] @ w1_expert.t()) * (a[mask] @ w3_expert.t())

    elif activation_type == ActivationType.SwigluStep:
        # Step-3 clipped SwiGLU: min(silu(gate), limit) * clamp(up, -limit, limit).
        # Matches vLLM's SwigluStepAndMul reference (limit defaults to 7.0).
        assert swiglu_limit is not None, "SwigluStep requires swiglu_limit"
        limit = float(swiglu_limit)

        def act(weight, mask):
            m = weight.shape[0]
            assert m % 2 == 0
            w1_expert, w3_expert = weight[m // 2 :, :], weight[: m // 2, :]
            gate = F.silu(a[mask] @ w1_expert.t()).clamp(max=limit)
            up = (a[mask] @ w3_expert.t()).clamp(min=-limit, max=limit)
            return gate * up

    elif activation_type == ActivationType.Relu2:

        def act(weight, mask):
            return F.relu(a[mask] @ weight.t()) ** 2

    else:
        raise ValueError(f"Unsupported activation type {activation_type}")

    for i in range(w1.shape[0]):
        mask = topk_ids == i
        if mask.sum():
            inter = act(w1[i], mask)
            inter_gs = torch.tensor(1.0).cuda()
            inter_q, inter_blockscale = fp4_quantize(inter, inter_gs)
            inter = dequantize_nvfp4_to_dtype(
                inter_q,
                inter_blockscale,
                inter_gs,
                dtype=inter.dtype,
                device=inter.device,
                block_size=16,
            ).cuda()
            out[mask] = inter @ w2[i].transpose(0, 1)
    return (
        out.view(B, -1, w2.shape[1]) * topk_weight.view(B, -1, 1).to(out.dtype)
    ).sum(dim=1)


def torch_moe_w4a8(
    num_experts,
    x,
    w31_weight,
    w2_weight,
    selected_experts,
    routing_weights,
    fc1_input_scale,
    fc2_input_scale,
    fc1_pre_quant_scale,
    fc2_pre_quant_scale,
    fc1_weight_scale_2,
    fc2_weight_scale_2,
):
    dtype = x.dtype
    results = torch.zeros_like(x)

    for expert_id in range(num_experts):
        mask = selected_experts == expert_id
        if not mask.sum():
            continue
        batch_idx, nth_expert = torch.where(mask)

        w31_expert = w31_weight[expert_id]  # [2N, K]
        w2_expert = w2_weight[expert_id]  # [K, N]
        w3_expert, w1_expert = torch.chunk(w31_expert, 2, dim=0)

        expert_inputs = x[batch_idx]
        if fc1_input_scale is not None:
            scale1 = fc1_input_scale[expert_id]

        if fc1_pre_quant_scale is not None:
            expert_inputs_scaled = expert_inputs * fc1_pre_quant_scale
        else:
            expert_inputs_scaled = expert_inputs
        inp_q = (
            torch.clamp(expert_inputs_scaled / scale1, -448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .to(dtype)
        )
        x1 = (inp_q @ w1_expert.t()) * scale1
        x2 = (inp_q @ w3_expert.t()) * scale1
        if fc1_weight_scale_2 is not None:
            ws2 = fc1_weight_scale_2[expert_id]
            x1 = x1 * ws2.to(dtype)
            x2 = x2 * ws2.to(dtype)

        inter = F.silu(x1) * x2

        if fc2_input_scale is not None:
            scale2 = fc2_input_scale[expert_id]
        if fc2_pre_quant_scale is not None:
            inter_scaled = inter * fc2_pre_quant_scale
        else:
            inter_scaled = inter
        inter_q = (
            torch.clamp(inter_scaled / scale2, -448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .to(dtype)
        )
        output = (inter_q @ w2_expert.t()) * scale2

        if fc2_weight_scale_2 is not None:
            ws2 = fc2_weight_scale_2[expert_id]
            output = output * ws2.to(dtype)

        results[batch_idx] += routing_weights[batch_idx, nth_expert, None] * output

    return results.view_as(x)


def compute_with_experts(
    num_experts,
    x,
    w31_weight,
    w2_weight,
    selected_experts,
    routing_weights,
    alpha=None,
    beta=None,
    limit=None,
    activation_type=ActivationType.Swiglu,
    situ_beta=DEFAULT_SITU_BETA,
    situ_linear_beta=DEFAULT_SITU_LINEAR_BETA,
):
    results = torch.zeros_like(x)
    for expert_id in range(num_experts):
        mask = selected_experts == expert_id
        if not mask.sum():
            continue
        batch_idx, nth_expert = torch.where(mask)
        w31_expert = w31_weight[expert_id]  # [2 * intermediate_size, hidden_size]
        w2_expert = w2_weight[expert_id]  # [hidden_size, intermediate_size]

        # Split w13 into w1 and w3
        w3_expert, w1_expert = torch.chunk(w31_expert, 2, dim=0)

        expert_inputs = x[batch_idx]
        if activation_type == ActivationType.SwigluStep:
            # Step-3 clipped SwiGLU: min(silu(gate), limit) * clamp(up, -limit, limit).
            # Defaults to the kernel's default limit (7.0) when not otherwise specified.
            # swiglu_limit is per-expert, so index by expert_id when a tensor/list is given.
            if limit is None:
                step_limit = 7.0
            elif hasattr(limit, "__getitem__"):
                step_limit = limit[expert_id]
            else:
                step_limit = limit
            x1 = F.silu(expert_inputs @ w1_expert.t()).clamp(max=step_limit)
            x2 = (expert_inputs @ w3_expert.t()).clamp(min=-step_limit, max=step_limit)
            inter = x1 * x2
        elif alpha is not None and limit is not None and beta is not None:
            # SwiGLUBias
            x1 = expert_inputs @ w1_expert.t()
            x1 = x1.clamp_(min=None, max=limit)
            x1_scaled = x1 * torch.sigmoid(alpha * x1)
            x2 = expert_inputs @ w3_expert.t()
            x2 = x2.clamp_(min=-limit, max=limit) + beta

            inter = x1_scaled * x2
        elif activation_type == ActivationType.Situ:
            # SiTU-GLU, computed in fp32; see SituAdaptor in cutlass_fused_moe_kernels.cuh.
            # situ_beta / situ_linear_beta are per-expert when given as a tensor/list.
            sb = float(
                situ_beta[expert_id] if hasattr(situ_beta, "__getitem__") else situ_beta
            )
            slb = float(
                situ_linear_beta[expert_id]
                if hasattr(situ_linear_beta, "__getitem__")
                else situ_linear_beta
            )
            gate = (expert_inputs @ w1_expert.t()).float()
            up = (expert_inputs @ w3_expert.t()).float()
            out_glu = sb * torch.tanh(gate / sb) * torch.sigmoid(gate)
            out_linear = slb * torch.tanh(up / slb)
            inter = (out_glu * out_linear).to(x.dtype)
        else:
            inter = F.silu(expert_inputs @ w1_expert.t()) * (
                expert_inputs @ w3_expert.t()
            )
        output = inter @ w2_expert.t()
        results[batch_idx] += routing_weights[batch_idx, nth_expert, None] * output
    return results.view_as(x)


# Test configurations
BATCH_SIZES = [
    1,
]
HIDDEN_SIZES = [
    128,
]
NUM_EXPERTS = [2]
TOP_K_VALUES = [2]
INTERMEDIATE_SIZES = [
    128,
]
EP_NUM_EXPERTS = [8]
EP_TOP_K = [2]


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("top_k", TOP_K_VALUES)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@pytest.mark.parametrize(
    "activation_type, situ_per_expert",
    [
        (ActivationType.Swiglu, False),
        (ActivationType.SwigluStep, False),
        (ActivationType.Situ, False),
        (ActivationType.Situ, True),
    ],
    ids=["swiglu", "swiglustep", "situ_default", "situ_per_expert"],
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe(
    batch_size,
    hidden_size,
    num_experts,
    top_k,
    intermediate_size,
    activation_type,
    situ_per_expert,
):
    # Skip invalid configurations
    if top_k > num_experts:
        pytest.skip(
            f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})"
        )

    torch.manual_seed(42)
    # SwigluStep clamps silu(gate) and up at limit=7.0. Use larger (seeded, deterministic)
    # activations for that case so the clamp actually engages — this validates the clamp math
    # and the default-limit (Option B) behavior, not just the activation wiring. Standard SwiGLU
    # keeps the usual small inputs.
    x_scale = 3.5 if activation_type == ActivationType.SwigluStep else 1.0 / 5
    x = torch.randn(batch_size, hidden_size, dtype=torch.float16).cuda() * x_scale
    router_logits = torch.randn(batch_size, num_experts, dtype=torch.float32).cuda()
    w31_weight = (
        torch.randn(
            num_experts, 2 * intermediate_size, hidden_size, dtype=torch.float16
        ).cuda()
        / 5
    )
    w2_weight = (
        torch.randn(
            num_experts, hidden_size, intermediate_size, dtype=torch.float16
        ).cuda()
        / 5
    )

    routing_weights, selected_experts = compute_routing(router_logits, top_k)

    # When situ_per_expert is off the kernel must fall back to its compile-time defaults, which is
    # what compute_with_experts() uses by default. The per-expert scales below are deliberately
    # non-default so the test fails if the kernel ignores the tensors and falls back anyway.
    situ_kwargs = make_situ_scales(num_experts) if situ_per_expert else {}
    ref_situ_kwargs = {k: v.tolist() for k, v in situ_kwargs.items()}

    ref_output = compute_with_experts(
        num_experts,
        x,
        w31_weight,
        w2_weight,
        selected_experts,
        routing_weights,
        activation_type=activation_type,
        **ref_situ_kwargs,
    )
    flash_output = torch.empty_like(ref_output)
    flash_output = fused_moe.cutlass_fused_moe(
        x,
        selected_experts.to(torch.int),
        routing_weights,
        w31_weight,
        w2_weight,
        flash_output.dtype,
        output=flash_output,
        quant_scales=None,
        activation_type=activation_type,
        **situ_kwargs,
    )

    torch.testing.assert_close(ref_output, flash_output[0], rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] != 10,
    reason="BF16 ClampedRelu2 activation epilogue fusion is only supported on SM10x",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_bf16_clamped_relu2_epilogue_repeated():
    """BF16 GEMM1 applies bounded ReLU2 in its epilogue on every invocation."""
    m, k, top_k = 32, 512, 1
    dtype = torch.bfloat16
    clamp_scale = 16.0

    probe_values = torch.tensor(
        [-64.0, -16.0, -1.0, 0.0, 1.0, 8.0, 16.0, 64.0],
        dtype=dtype,
        device="cuda",
    )
    x = probe_values.repeat(ceil_div(m * k, probe_values.numel()))[: m * k].view(m, k)
    identity = torch.eye(k, dtype=dtype, device="cuda").unsqueeze(0).contiguous()
    selected_experts = torch.zeros((m, top_k), dtype=torch.int32, device="cuda")
    routing_weights = torch.ones((m, top_k), dtype=torch.float32, device="cuda")
    limit = torch.tensor([clamp_scale], dtype=torch.float32, device="cuda")
    expected = (
        (clamp_scale * torch.tanh(torch.relu(x.float()) / clamp_scale))
        .square()
        .to(dtype)
    )

    outputs = []
    with autotune(True):
        for _ in range(2):
            output = torch.empty_like(x)
            fused_moe.cutlass_fused_moe(
                x,
                selected_experts,
                routing_weights,
                identity,
                identity,
                dtype,
                clamped_relu2_limit=limit,
                quant_scales=None,
                activation_type=ActivationType.ClampedRelu2,
                use_fused_finalize=False,
                output=output,
            )
            outputs.append(output.clone())

    torch.testing.assert_close(outputs[0], expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] != 10,
    reason="BF16 ClampedRelu2 activation epilogue fusion is only supported on SM10x",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_bf16_clamped_relu2_epilogue_multi_expert():
    """Exercise the model-wide fused activation across multiple experts."""
    e, m, k, top_k = 4, 32, 512, 1
    dtype = torch.bfloat16
    clamp_scale = 16.0

    probe_values = torch.tensor(
        [-64.0, -16.0, -1.0, 0.0, 1.0, 8.0, 16.0, 64.0],
        dtype=dtype,
        device="cuda",
    )
    x = probe_values.repeat(ceil_div(m * k, probe_values.numel()))[: m * k].view(m, k)
    expert_scales = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=dtype, device="cuda")
    identity = torch.eye(k, dtype=dtype, device="cuda")
    w1 = (expert_scales[:, None, None] * identity[None, :, :]).contiguous()
    w2 = identity[None, :, :].expand(e, -1, -1).contiguous()
    selected_experts = (torch.arange(m, dtype=torch.int32, device="cuda") % e).view(
        m, top_k
    )
    routing_weights = torch.ones((m, top_k), dtype=torch.float32, device="cuda")
    limit = torch.tensor([clamp_scale], dtype=torch.float32, device="cuda")

    row_scales = expert_scales[selected_experts[:, 0].long()].float().unsqueeze(1)
    pre_activation = x.float() * row_scales
    expected = (
        (clamp_scale * torch.tanh(torch.relu(pre_activation) / clamp_scale))
        .square()
        .to(dtype)
    )

    actual = torch.empty_like(x)
    fused_moe.cutlass_fused_moe(
        x,
        selected_experts.to(torch.int),
        routing_weights,
        w1,
        w2,
        dtype,
        clamped_relu2_limit=limit,
        quant_scales=None,
        activation_type=ActivationType.ClampedRelu2,
        use_fused_finalize=False,
        output=actual,
    )

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@_CUTLASS_MOE_ARCH_SKIP
def test_moe_clamped_relu2_requires_scalar_limit():
    m, hidden, inter, e, top_k = 1, 128, 128, 2, 1
    x = torch.randn(m, hidden, dtype=torch.bfloat16, device="cuda")
    w1 = torch.randn(e, inter, hidden, dtype=x.dtype, device=x.device)
    w2 = torch.randn(e, hidden, inter, dtype=x.dtype, device=x.device)
    selected_experts = torch.zeros((m, top_k), dtype=torch.int32, device=x.device)
    routing_weights = torch.ones((m, top_k), dtype=torch.float32, device=x.device)

    kwargs = dict(
        input=x,
        token_selected_experts=selected_experts,
        token_final_scales=routing_weights,
        fc1_expert_weights=w1,
        fc2_expert_weights=w2,
        output_dtype=x.dtype,
        quant_scales=None,
        activation_type=ActivationType.ClampedRelu2,
    )
    with pytest.raises(ValueError, match="requires a one-element"):
        fused_moe.cutlass_fused_moe(**kwargs)
    with pytest.raises(ValueError, match=r"shape \(1,\)"):
        fused_moe.cutlass_fused_moe(
            **kwargs,
            clamped_relu2_limit=torch.full(
                (e,), 16.0, dtype=torch.float32, device=x.device
            ),
        )
    with pytest.raises(ValueError, match="does not accept SwiGLU"):
        fused_moe.cutlass_fused_moe(
            **kwargs,
            clamped_relu2_limit=torch.tensor(
                [16.0], dtype=torch.float32, device=x.device
            ),
            swiglu_alpha=torch.ones(e, dtype=torch.float32, device=x.device),
        )
    with pytest.raises(ValueError, match="does not accept SwiGLU"):
        fused_moe.cutlass_fused_moe(
            **kwargs,
            clamped_relu2_limit=torch.tensor(
                [16.0], dtype=torch.float32, device=x.device
            ),
            swiglu_limit=torch.ones(e, dtype=torch.float32, device=x.device),
        )
    with pytest.raises(ValueError, match="supported only with"):
        fused_moe.cutlass_fused_moe(
            **{**kwargs, "activation_type": ActivationType.Relu2},
            clamped_relu2_limit=torch.tensor(
                [16.0], dtype=torch.float32, device=x.device
            ),
        )


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] != 9,
    reason="DeepSeek FP8 block scaling is supported only on SM90",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_raw_op_rejects_clamped_relu2_on_deepseek_blockscale():
    """The registered op must reject unsupported activations before kernel dispatch."""
    m, hidden, inter, e, top_k = 1, 128, 128, 1, 1
    x = torch.zeros((m, hidden), dtype=torch.bfloat16, device="cuda")
    selected_experts = torch.zeros((m, top_k), dtype=torch.int32, device="cuda")
    routing_weights = torch.ones((m, top_k), dtype=torch.float32, device="cuda")
    w1 = torch.empty((e, inter, hidden), dtype=torch.float8_e4m3fn, device="cuda")
    w2 = torch.empty((e, hidden, inter), dtype=torch.float8_e4m3fn, device="cuda")
    w1_scales = torch.ones((e, 1, 1), dtype=torch.float32, device="cuda")
    w2_scales = torch.ones((e, 1, 1), dtype=torch.float32, device="cuda")

    with pytest.raises(RuntimeError, match="supported only for SM10x"):
        get_cutlass_fused_moe_module("90").cutlass_fused_moe(
            output=torch.empty_like(x),
            input=x,
            token_selected_experts=selected_experts,
            token_final_scales=routing_weights,
            fc1_expert_weights=w1,
            fc1_expert_biases=None,
            fc2_expert_weights=w2,
            fc2_expert_biases=None,
            output_dtype=torch.bfloat16,
            quant_scales=[w1_scales, w2_scales],
            clamped_relu2_limit=torch.tensor(
                [16.0], dtype=torch.float32, device="cuda"
            ),
            use_deepseek_fp8_block_scale=True,
            activation_type=ActivationType.ClampedRelu2,
            profile_ids=[-1, -1],
        )


@pytest.mark.parametrize(
    "argument",
    [
        "input",
        "token_selected_experts",
        "token_final_scales",
        "fc1_expert_weights",
        "fc2_expert_weights",
        "fc1_expert_biases",
        "fc2_expert_biases",
        "output",
    ],
)
@pytest.mark.parametrize("layout", ["padded_rows", "strided_columns"])
@pytest.mark.parametrize("entrypoint", ["public", "registered"])
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_rejects_noncontiguous_operands(argument, layout, entrypoint):
    torch.manual_seed(0)
    tokens, hidden, inter, experts, top_k = 16, 128, 128, 4, 2
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16) / 5
    w1 = torch.randn(experts, 2 * inter, hidden, device="cuda", dtype=x.dtype) / 5
    w2 = torch.randn(experts, hidden, inter, device="cuda", dtype=x.dtype) / 5
    weights, ids = compute_routing(torch.randn(tokens, experts, device="cuda"), top_k)
    ids = ids.to(torch.int32)
    expected = compute_with_experts(experts, x, w1, w2, ids, weights)
    args = dict(
        input=x,
        token_selected_experts=ids,
        token_final_scales=weights,
        fc1_expert_weights=w1,
        fc2_expert_weights=w2,
        fc1_expert_biases=None,
        fc2_expert_biases=None,
        output=torch.empty_like(x),
        output_dtype=x.dtype,
        quant_scales=[],
        enable_pdl=False,
        profile_ids=[-1, -1],
    )
    major, minor = get_compute_capability(x.device)
    call = (
        fused_moe.cutlass_fused_moe
        if entrypoint == "public"
        else get_cutlass_fused_moe_module(f"{major * 10 + minor}").cutlass_fused_moe
    )
    if argument in ("fc1_expert_biases", "fc2_expert_biases"):
        args["fc1_expert_biases"] = torch.zeros(
            experts, 2 * inter, device=x.device, dtype=x.dtype
        )
        args["fc2_expert_biases"] = torch.zeros(
            experts, hidden, device=x.device, dtype=x.dtype
        )
    call(**args)
    torch.testing.assert_close(args["output"], expected, rtol=1e-2, atol=1e-2)

    original = args[argument]
    storage = torch.empty(
        (*original.shape[:-1], original.shape[-1] * 2),
        device=original.device,
        dtype=original.dtype,
    )
    view = (
        storage[..., : original.shape[-1]]
        if layout == "padded_rows"
        else storage[..., ::2]
    )
    view.copy_(original)
    assert not view.is_contiguous()
    args[argument] = view
    with pytest.raises(
        (ValueError, RuntimeError), match=f"{argument}.*must be contiguous"
    ):
        call(**args)

    args[argument] = view.contiguous()
    call(**args)
    torch.testing.assert_close(args["output"], expected, rtol=1e-2, atol=1e-2)


def compute_with_experts_gelu_tanh(
    num_experts,
    x,
    w31_weight,
    w2_weight,
    selected_experts,
    routing_weights,
):
    """Reference for gated tanh-GELU MoE.

    Mirrors ``compute_with_experts`` (the SwiGLU reference) exactly, including
    the gated weight split convention: ``w31`` is split along dim 0 into
    ``(w3, w1)`` where ``w3`` is the first half and ``w1`` is the second half.
    The gate branch (``w1``) is activated and multiplied by the linear branch
    (``w3``). The only difference vs SwiGLU is the activation:
    ``F.gelu(gate, approximate="tanh")`` instead of ``F.silu(gate)``.
    """
    results = torch.zeros_like(x)
    for expert_id in range(num_experts):
        mask = selected_experts == expert_id
        if not mask.sum():
            continue
        batch_idx, nth_expert = torch.where(mask)
        w31_expert = w31_weight[expert_id]  # [2 * intermediate_size, hidden_size]
        w2_expert = w2_weight[expert_id]  # [hidden_size, intermediate_size]

        # Same split as compute_with_experts: w3 = first half, w1 = second half.
        w3_expert, w1_expert = torch.chunk(w31_expert, 2, dim=0)

        expert_inputs = x[batch_idx]
        gate = expert_inputs @ w1_expert.t()
        linear = expert_inputs @ w3_expert.t()
        inter = F.gelu(gate, approximate="tanh") * linear
        output = inter @ w2_expert.t()
        results[batch_idx] += routing_weights[batch_idx, nth_expert, None] * output
    return results.view_as(x)


def compute_with_experts_powlu(
    num_experts,
    x,
    w31_weight,
    w2_weight,
    selected_experts,
    routing_weights,
    m=2.5,
    limit=None,
):
    """Reference for the PowLU-GLU MoE.

    Same shapes and gated weight-split convention as ``compute_with_experts``:
    ``w31`` splits along dim 0 into ``(w3, w1)`` with ``w3`` the first half
    (linear/up branch) and ``w1`` the second half (gate branch). The activation
    is ``min(PowLU(gate), limit) * clamp(linear, -limit, limit)`` -- the clamp
    runs *after* the nonlinearity, which is SGLang's ``gemm1_clamp_limit``
    semantics and what ``powlu_and_mul`` computes.

    Returns ``(results, gate_clip_fraction)``; the caller asserts on the second
    value so a limit that silently fails to reach the kernel cannot pass.
    """
    results = torch.zeros_like(x)
    clipped = 0
    total = 0
    for expert_id in range(num_experts):
        mask = selected_experts == expert_id
        if not mask.sum():
            continue
        batch_idx, nth_expert = torch.where(mask)
        w31_expert = w31_weight[expert_id]  # [2 * intermediate_size, hidden_size]
        w2_expert = w2_weight[expert_id]  # [hidden_size, intermediate_size]

        w3_expert, w1_expert = torch.chunk(w31_expert, 2, dim=0)

        expert_inputs = x[batch_idx]
        gate = expert_inputs @ w1_expert.t()
        linear = (expert_inputs @ w3_expert.t()).float()
        act = moe_utils.powlu_ref(gate, m)
        if limit is not None:
            clipped += int((act > limit).sum())
            total += act.numel()
            act = act.clamp(max=limit)
            linear = linear.clamp(min=-limit, max=limit)
        # The kernel writes the activation output in the GEMM dtype before GEMM2.
        inter = (act * linear).to(x.dtype)
        output = inter @ w2_expert.t()
        results[batch_idx] += routing_weights[batch_idx, nth_expert, None] * output
    return results.view_as(x), (clipped / total if total else 0.0)


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("top_k", TOP_K_VALUES)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_powlu(batch_size, hidden_size, num_experts, top_k, intermediate_size):
    """Default PowLU (m=2.5, unclamped) on the bf16 CUTLASS MoE path.

    Same shapes and weight-split convention as the SwiGLU ``test_moe``; only the
    activation differs. With no per-expert tensors the kernel must fall back to
    PowLUAdaptor's compile-time m and an infinite limit.
    """
    if top_k > num_experts:
        pytest.skip(
            f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})"
        )

    torch.manual_seed(42)
    dtype = torch.bfloat16
    x = torch.randn(batch_size, hidden_size, dtype=dtype).cuda() / 5
    router_logits = torch.randn(batch_size, num_experts, dtype=torch.float32).cuda()
    w31_weight = (
        torch.randn(num_experts, 2 * intermediate_size, hidden_size, dtype=dtype).cuda()
        / 5
    )
    w2_weight = (
        torch.randn(num_experts, hidden_size, intermediate_size, dtype=dtype).cuda() / 5
    )

    routing_weights, selected_experts = compute_routing(router_logits, top_k)
    ref_output, _ = compute_with_experts_powlu(
        num_experts, x, w31_weight, w2_weight, selected_experts, routing_weights
    )
    flash_output = torch.empty_like(ref_output)
    flash_output = fused_moe.cutlass_fused_moe(
        x,
        selected_experts.to(torch.int),
        routing_weights,
        w31_weight,
        w2_weight,
        flash_output.dtype,
        output=flash_output,
        quant_scales=None,
        activation_type=ActivationType.PowLU,
    )

    torch.testing.assert_close(ref_output, flash_output[0], rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("top_k", TOP_K_VALUES)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_powlu_per_expert_m_and_limit(
    batch_size, hidden_size, num_experts, top_k, intermediate_size
):
    """PowLU with per-expert m and clamp.

    ``m`` rides swiglu_alpha and the clamp rides swiglu_limit (PowLUAdaptor
    reuses those generic slots). ``m=3.5`` exercises a non-default exponent.
    The limit is deliberately far below PowLU's peak -- 7.02 at m=3.5 --
    so the clamp demonstrably engages; the assertion on the clip fraction keeps
    this test from passing if the limit never reaches the kernel.
    """
    if top_k > num_experts:
        pytest.skip(
            f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})"
        )

    torch.manual_seed(42)
    dtype = torch.bfloat16
    m = 3.5
    limit = 0.5
    # Gate-up weights are left unscaled (no /5) so the gate reaches well past
    # the clamp; the clip-fraction assert below depends on it.
    x = torch.randn(batch_size, hidden_size, dtype=dtype).cuda() / 5
    router_logits = torch.randn(batch_size, num_experts, dtype=torch.float32).cuda()
    w31_weight = torch.randn(
        num_experts, 2 * intermediate_size, hidden_size, dtype=dtype
    ).cuda()
    w2_weight = (
        torch.randn(num_experts, hidden_size, intermediate_size, dtype=dtype).cuda() / 5
    )

    routing_weights, selected_experts = compute_routing(router_logits, top_k)
    ref_output, clip_fraction = compute_with_experts_powlu(
        num_experts,
        x,
        w31_weight,
        w2_weight,
        selected_experts,
        routing_weights,
        m=m,
        limit=limit,
    )
    assert clip_fraction > 0.05, (
        f"the clamp barely engaged ({clip_fraction:.3%} of gate values); this "
        "configuration would not detect a dropped swiglu_limit"
    )

    flash_output = torch.empty_like(ref_output)
    flash_output = fused_moe.cutlass_fused_moe(
        x,
        selected_experts.to(torch.int),
        routing_weights,
        w31_weight,
        w2_weight,
        flash_output.dtype,
        output=flash_output,
        quant_scales=None,
        activation_type=ActivationType.PowLU,
        swiglu_alpha=torch.full((num_experts,), m, dtype=torch.float32).cuda(),
        swiglu_limit=torch.full((num_experts,), limit, dtype=torch.float32).cuda(),
    )

    torch.testing.assert_close(ref_output, flash_output[0], rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("top_k", TOP_K_VALUES)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_gelu_tanh(batch_size, hidden_size, num_experts, top_k, intermediate_size):
    """Gated tanh-GELU activation (ActivationType.GegluTanh) on the bf16 CUTLASS
    MoE path. Same shapes / weight-split convention as the SwiGLU ``test_moe``,
    but activation = GELU_tanh(gate) * linear, compared against a torch
    ``F.gelu(..., approximate="tanh")`` gated reference.
    """
    # Skip invalid configurations
    if top_k > num_experts:
        pytest.skip(
            f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})"
        )

    torch.manual_seed(42)
    dtype = torch.bfloat16
    x = torch.randn(batch_size, hidden_size, dtype=dtype).cuda() / 5
    router_logits = torch.randn(batch_size, num_experts, dtype=torch.float32).cuda()
    w31_weight = (
        torch.randn(num_experts, 2 * intermediate_size, hidden_size, dtype=dtype).cuda()
        / 5
    )
    w2_weight = (
        torch.randn(num_experts, hidden_size, intermediate_size, dtype=dtype).cuda() / 5
    )

    routing_weights, selected_experts = compute_routing(router_logits, top_k)
    ref_output = compute_with_experts_gelu_tanh(
        num_experts, x, w31_weight, w2_weight, selected_experts, routing_weights
    )
    flash_output = torch.empty_like(ref_output)
    flash_output = fused_moe.cutlass_fused_moe(
        x,
        selected_experts.to(torch.int),
        routing_weights,
        w31_weight,
        w2_weight,
        flash_output.dtype,
        output=flash_output,
        quant_scales=None,
        activation_type=ActivationType.GegluTanh,
    )

    torch.testing.assert_close(ref_output, flash_output[0], rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("top_k", TOP_K_VALUES)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_unfused_finalize(
    batch_size, hidden_size, num_experts, top_k, intermediate_size
):
    """``use_fused_finalize=False`` selects the non-fused finalize path.

    Unlike the fused GEMM2 epilogue (which reduces expert outputs via non-associative
    atomics), this path must be bit-wise reproducible run-to-run while still matching
    the reference.
    """
    if top_k > num_experts:
        pytest.skip(
            f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})"
        )

    torch.manual_seed(42)
    x = torch.randn(batch_size, hidden_size, dtype=torch.float16).cuda() / 5
    router_logits = torch.randn(batch_size, num_experts, dtype=torch.float32).cuda()
    w31_weight = (
        torch.randn(
            num_experts, 2 * intermediate_size, hidden_size, dtype=torch.float16
        ).cuda()
        / 5
    )
    w2_weight = (
        torch.randn(
            num_experts, hidden_size, intermediate_size, dtype=torch.float16
        ).cuda()
        / 5
    )

    routing_weights, selected_experts = compute_routing(router_logits, top_k)
    ref_output = compute_with_experts(
        num_experts,
        x,
        w31_weight,
        w2_weight,
        selected_experts,
        routing_weights,
    )

    def run_unfused():
        out = torch.empty_like(ref_output)
        return fused_moe.cutlass_fused_moe(
            x,
            selected_experts.to(torch.int),
            routing_weights,
            w31_weight,
            w2_weight,
            out.dtype,
            output=out,
            quant_scales=None,
            use_fused_finalize=False,
        )[0]

    out1 = run_unfused()
    out2 = run_unfused()

    torch.testing.assert_close(ref_output, out1, rtol=1e-2, atol=1e-2)
    assert torch.equal(out1, out2), (
        "non-fused finalize path must produce deterministic results"
    )


@_CUTLASS_MOE_ARCH_SKIP
def test_moe_deterministic_mode_selects_unfused_finalize():
    """Under ``torch.use_deterministic_algorithms(True)`` the default finalize is unfused.

    Two autotuned runs of the same routed BF16 batch, with ``use_fused_finalize``
    left at its default, must be bit-identical, and no fused-finalize runner may be
    built for the call.
    """
    batch_size, hidden_size, intermediate_size, num_experts, top_k = (
        256,
        1024,
        1024,
        8,
        4,
    )
    dtype = torch.bfloat16
    torch.manual_seed(42)
    x = torch.randn(batch_size, hidden_size, dtype=dtype).cuda() / 5
    router_logits = torch.randn(batch_size, num_experts, dtype=torch.float32).cuda()
    w31_weight = (
        torch.randn(num_experts, 2 * intermediate_size, hidden_size, dtype=dtype).cuda()
        / 10
    )
    w2_weight = (
        torch.randn(num_experts, hidden_size, intermediate_size, dtype=dtype).cuda()
        / 10
    )
    routing_weights, selected_experts = compute_routing(router_logits, top_k)
    selected_experts = selected_experts.to(torch.int)
    ref_output = compute_with_experts(
        num_experts,
        x.float(),
        w31_weight.float(),
        w2_weight.float(),
        selected_experts,
        routing_weights,
    )

    major, minor = get_compute_capability(torch.device("cuda"))
    runner_dict = get_cutlass_fused_moe_module(
        f"{major * 10 + minor}"
    ).MoERunner.runner_dict
    runners_before = set(runner_dict)

    def run_default():
        out = torch.empty(batch_size, hidden_size, dtype=dtype, device="cuda")
        return fused_moe.cutlass_fused_moe(
            x,
            selected_experts,
            routing_weights,
            w31_weight,
            w2_weight,
            dtype,
            output=out,
            quant_scales=None,
        )[0]

    was_deterministic = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with autotune(True):
            out1 = run_default()
            out2 = run_default()
        ws_default = fused_moe.cutlass_fused_moe_workspace_size(
            batch_size,
            hidden_size,
            intermediate_size,
            num_experts,
            top_k,
            x_dtype=dtype,
            weight_dtype=dtype,
            output_dtype=dtype,
        )
    finally:
        torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn_only)

    ws_unfused = fused_moe.cutlass_fused_moe_workspace_size(
        batch_size,
        hidden_size,
        intermediate_size,
        num_experts,
        top_k,
        x_dtype=dtype,
        weight_dtype=dtype,
        output_dtype=dtype,
        use_fused_finalize=False,
    )

    torch.testing.assert_close(ref_output, out1.float(), rtol=2e-2, atol=2e-2)
    assert torch.equal(out1, out2), "deterministic mode must give bit-identical outputs"
    assert ws_default == ws_unfused
    new_runners = set(runner_dict) - runners_before
    assert all(key[7] is False for key in new_runners), new_runners


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("top_k", TOP_K_VALUES)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@pytest.mark.parametrize("otype, wtype", [(torch.float16, torch.float8_e4m3fn)])
@pytest.mark.parametrize(
    "activation_type",
    [ActivationType.Swiglu, ActivationType.SwigluStep, ActivationType.Situ],
    ids=["swiglu", "swiglustep", "situ"],
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_fp8(
    batch_size,
    hidden_size,
    num_experts,
    top_k,
    intermediate_size,
    otype,
    wtype,
    activation_type,
):
    # Skip invalid configurations
    if top_k > num_experts:
        pytest.skip(
            f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})"
        )

    torch.manual_seed(42)
    input_shape = (batch_size, hidden_size)
    w31_shape = (num_experts, 2 * intermediate_size, hidden_size)
    w2_shape = (num_experts, hidden_size, intermediate_size)
    x = cast_to_representable(gen_tensor(input_shape, otype))
    router_logits = gen_tensor((batch_size, num_experts), otype)

    # Create weight tensors
    w31_weight = gen_tensor(w31_shape, otype, wtype)
    w2_weight = gen_tensor(w2_shape, otype, wtype)
    w31_scales = torch.empty(num_experts, 2, dtype=otype).cuda()
    w2_scales = torch.empty(num_experts, 1, dtype=otype).cuda()

    w31_dequantized = gen_tensor(w31_shape, otype)
    w2_dequantized = gen_tensor(w2_shape, otype)
    for expert_id in range(num_experts):
        w31 = cast_to_representable(gen_tensor(w31_shape[1:], otype, scale=0.1))
        w2 = cast_to_representable(gen_tensor(w2_shape[1:], otype, scale=0.09))

        w31_quant, s31 = dynamic_per_tensor_fp8_quant(w31)
        w2_quant, s2 = dynamic_per_tensor_fp8_quant(w2)

        w31_weight.data[expert_id].copy_(w31_quant)
        w2_weight.data[expert_id].copy_(w2_quant)
        w31_scales.data[expert_id].copy_(s31)
        w2_scales.data[expert_id].copy_(s2)
        w31_dequantized.data[expert_id].copy_(torch.mul(w31_quant.to(dtype=otype), s31))
        w2_dequantized.data[expert_id].copy_(torch.mul(w2_quant.to(dtype=otype), s2))

    situ_kwargs = (
        make_situ_scales(num_experts) if activation_type == ActivationType.Situ else {}
    )
    ref_situ_kwargs = {k: v.tolist() for k, v in situ_kwargs.items()}

    routing_weights, selected_experts = compute_routing(router_logits, top_k)
    ref_output = compute_with_experts(
        num_experts,
        x,
        w31_dequantized,
        w2_dequantized,
        selected_experts,
        routing_weights,
        activation_type=activation_type,
        **ref_situ_kwargs,
    )
    flash_output = torch.empty_like(ref_output)
    # For fp8, the hidden_state expects quantized.
    _, w1_scales = torch.chunk(w31_scales, 2, dim=-1)
    x_quant, hidden_states_scale = dynamic_per_tensor_fp8_quant(x)
    hidden_states_scale = torch.tensor(hidden_states_scale[0]).cuda()
    quant_scales = [
        torch.squeeze(w1_scales * hidden_states_scale).float(),
        torch.tensor(1.0).cuda(),
        torch.squeeze(1.0 * w2_scales).float(),
        hidden_states_scale,
    ]

    _ = fused_moe.cutlass_fused_moe(
        x_quant,
        selected_experts.to(torch.int),
        routing_weights,
        w31_weight,
        w2_weight,
        otype,
        quant_scales=quant_scales,
        output=flash_output,
        activation_type=activation_type,
        **situ_kwargs,
    )
    torch.testing.assert_close(ref_output, flash_output, rtol=1e-1, atol=1e-1)


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("top_k", TOP_K_VALUES)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@pytest.mark.parametrize(
    "otype, wtype",
    [(torch.float16, torch.float8_e4m3fn), (torch.bfloat16, torch.float8_e4m3fn)],
)
@pytest.mark.parametrize("quantized_input", [False, True])
@pytest.mark.parametrize(
    "activation_type",
    [ActivationType.Swiglu, ActivationType.SwigluStep, ActivationType.Relu2],
    ids=["swiglu", "swiglustep", "relu2"],
)
@pytest.mark.parametrize("use_4over6", [False, True])
# use_autotune=True is regression coverage for issue #4003 (NVFP4 autotune crash).
@pytest.mark.parametrize("use_autotune", [False, True])
@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] not in [10, 11, 12],
    reason="NVFP4 is only supported on SM100, SM110 and SM120/SM121",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_nvfp4(
    batch_size,
    hidden_size,
    num_experts,
    top_k,
    intermediate_size,
    otype,
    wtype,
    quantized_input,
    activation_type,
    use_4over6,
    use_autotune,
):
    _run_moe_nvfp4(
        batch_size,
        hidden_size,
        num_experts,
        top_k,
        intermediate_size,
        otype,
        wtype,
        quantized_input,
        activation_type,
        use_4over6,
        use_autotune,
    )


def _run_moe_nvfp4(
    batch_size,
    hidden_size,
    num_experts,
    top_k,
    intermediate_size,
    otype,
    wtype,
    quantized_input,
    activation_type,
    use_4over6,
    use_autotune,
):
    # Skip invalid configurations
    if top_k > num_experts:
        pytest.skip(
            f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})"
        )

    torch.manual_seed(42)
    quant_blocksize = 16
    round_up = lambda x, y: (x + y - 1) // y * y
    e = num_experts
    m = batch_size
    n = intermediate_size
    k = hidden_size

    gated = activation_type in (ActivationType.Swiglu, ActivationType.SwigluStep)
    w1_n = 2 * n if gated else n
    w1 = torch.randn((e, w1_n, k), device="cuda", dtype=otype) / 10

    # SwigluStep clamps to a per-expert limit. We intentionally do NOT pass swiglu_limit here so
    # that the kernel's default (7.0, the Step-3 model value) is exercised; the reference below
    # uses the same 7.0. Passing an explicit per-expert tensor reuses the SwigluBias limit path.
    swiglu_limit = None

    sf_w1_2n = round_up(w1_n, 128)
    sf_w1_k = round_up(k // quant_blocksize, 4)
    w1_blockscale = torch.empty(
        (e, sf_w1_2n, sf_w1_k), device="cuda", dtype=torch.float8_e4m3fn
    )
    w1_blockscale_cutlass = torch.empty(
        (e, sf_w1_2n, sf_w1_k), device="cuda", dtype=torch.float8_e4m3fn
    )

    w2 = torch.randn((e, k, n), device="cuda", dtype=otype) / 10
    sf_w2_k = round_up(k, 128)
    sf_w2_n = round_up(n // quant_blocksize, 4)
    w2_blockscale = torch.empty(
        (e, sf_w2_k, sf_w2_n), device="cuda", dtype=torch.float8_e4m3fn
    )
    w1_q = torch.empty((e, w1_n, k // 2), device="cuda", dtype=torch.uint8)
    w1_q_cutlass = torch.empty((e, w1_n, k // 2), device="cuda", dtype=torch.uint8)
    w2_q = torch.empty((e, k, n // 2), device="cuda", dtype=torch.uint8)
    w1_gs = torch.empty((e,), device="cuda", dtype=torch.float32)
    w2_gs = torch.empty((e,), device="cuda", dtype=torch.float32)
    nvfp4_4over6_config = NVFP44Over6Config() if use_4over6 else None

    for expert in range(e):
        w1_amax = torch.abs(w1[expert]).max().to(torch.float32)
        w2_amax = torch.abs(w2[expert]).max().to(torch.float32)
        w1_gs[expert] = nvfp4_global_encode_scale_te(w1_amax, nvfp4_4over6_config)
        w2_gs[expert] = nvfp4_global_encode_scale_te(w2_amax, nvfp4_4over6_config)

        w1_q[expert], w1_blockscale[expert] = fp4_quantize(w1[expert], w1_gs[expert])

        w1_q_cutlass[expert], w1_blockscale_cutlass[expert] = fp4_quantize(
            w1[expert], w1_gs[expert]
        )

        w2_q[expert], w2_blockscale[expert] = fp4_quantize(w2[expert], w2_gs[expert])

    x = torch.randn(m, k, dtype=otype).cuda()
    a1_gs = (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / torch.abs(x).max().to(
        torch.float32
    ).cuda()
    a1_gs = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    a2_gs = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    router_logits = torch.randn(m, e, dtype=otype).cuda()
    routing_weights, selected_experts = compute_routing(router_logits, top_k)

    # quant_scales format
    # auto const fc1_act_global = quant_scales.value()[0];
    # auto const fc1_weight_block = quant_scales.value()[1];
    # auto const fc1_global = quant_scales.value()[2];
    # auto const fc2_act_global = quant_scales.value()[3];
    # auto const fc2_weight_block = quant_scales.value()[4];
    # auto const fc2_global = quant_scales.value()[5];
    flash_output = torch.zeros_like(x)

    quant_scales = [
        a1_gs,
        w1_blockscale.view(torch.int32),
        1.0 / (a1_gs * w1_gs),
        a2_gs,
        w2_blockscale.view(torch.int32),
        1.0 / (a2_gs * w2_gs),
    ]
    hidden_states = x
    input_sf = None
    if quantized_input:
        hidden_states, input_sf = fp4_quantize(x, a1_gs)
    with autotune(True) if use_autotune else nullcontext():
        _ = fused_moe.cutlass_fused_moe(
            hidden_states,
            selected_experts.to(torch.int),
            routing_weights,
            w1_q.contiguous().view(torch.long),
            w2_q.contiguous().view(torch.long),
            otype,
            quant_scales=quant_scales,
            input_sf=input_sf,
            output=flash_output,
            activation_type=activation_type,
            swiglu_limit=swiglu_limit,
        )

    # Ref check
    a_fp4, a_scale_interleaved = fp4_quantize(x, a1_gs)
    _, m_k = a_fp4.shape
    a_in_dtype = dequantize_nvfp4_to_dtype(
        a_fp4,
        a_scale_interleaved,
        a1_gs,
        dtype=otype,
        device=x.device,
        block_size=quant_blocksize,
    )

    w1_d = torch.empty((e, w1_n, k), device="cuda", dtype=otype)
    w2_d = torch.empty((e, k, n), device="cuda", dtype=otype)

    for idx in range(0, e):
        w1_d[idx] = dequantize_nvfp4_to_dtype(
            w1_q[idx],
            w1_blockscale[idx],
            w1_gs[idx],
            dtype=w1.dtype,
            device=w1.device,
            block_size=quant_blocksize,
        )
        w2_d[idx] = dequantize_nvfp4_to_dtype(
            w2_q[idx],
            w2_blockscale[idx],
            w2_gs[idx],
            dtype=w2.dtype,
            device=w2.device,
            block_size=quant_blocksize,
        )

    ref_output = torch_moe_nvfp4(
        a_in_dtype,
        w1_d,
        w2_d,
        top_k,
        routing_weights,
        selected_experts,
        activation_type,
        swiglu_limit=7.0 if activation_type == ActivationType.SwigluStep else None,
    )
    torch.testing.assert_close(ref_output, flash_output, rtol=2e-1, atol=2e-1)


@pytest.mark.skipif(
    get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)),
    reason="FINALIZE profiling coverage requires Blackwell SM100 or SM103",
)
def test_moe_nvfp4_autotune_profiles_finalize(monkeypatch):
    """Cold autotuning must profile a real GEMM2 FINALIZE specialization."""
    import math

    from flashinfer.autotuner import AutoTuner
    from torch.profiler import ProfilerActivity, profile

    # Probe CUPTI separately so an unavailable profiler does not masquerade as
    # a missing FINALIZE kernel. The original numerical tests still run normally.
    probe = torch.ones(1, device="cuda")
    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        probe.add_(1)
        torch.cuda.synchronize()
    if not any(
        event.device_type == torch.autograd.DeviceType.CUDA for event in trace.events()
    ):
        pytest.skip("torch.profiler records no CUDA activity on this device")

    # Isolate this cold-cache assertion from earlier tests and persisted winners.
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
    original_profile = AutoTuner._profile_single_kernel
    finalized_tactics = set()
    successful_profiles = 0
    successful_cuda_profiles = 0

    def observe_profile(self, runner, inputs, tactic, tuning_config, *args, **kwargs):
        nonlocal successful_profiles, successful_cuda_profiles

        if (
            kwargs.get("gemm_idx") != 2
            or not getattr(runner, "use_fused_finalize", False)
            or finalized_tactics
        ):
            return original_profile(
                self, runner, inputs, tactic, tuning_config, *args, **kwargs
            )
        # Observe the actual profiling invocation, not a later forward or an
        # inference from tactic IDs. Keep candidates and returned timings intact.
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as trace:
            elapsed = original_profile(
                self, runner, inputs, tactic, tuning_config, *args, **kwargs
            )
        if not math.isfinite(elapsed):
            return elapsed
        successful_profiles += 1
        cuda_events = [
            event
            for event in trace.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        ]
        successful_cuda_profiles += bool(cuda_events)
        if any(
            # These are the two SwapAB variants of the Blackwell FINALIZE
            # fusion op; an unfused finalizeMoeRoutingKernel must not count.
            any(
                fusion_op in event.name
                for fusion_op in (
                    "ScaledAccPerRowBiasPerColScaleScatter",
                    "ScaledAccPerColBiasPerRowScaleScatter",
                )
            )
            for event in cuda_events
        ):
            finalized_tactics.add(tactic)
        return elapsed

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", observe_profile)
    was_deterministic = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        # Reuse the existing quantization-aware numerical oracle. One real token
        # bucket is sufficient; the workspace bound also depends on the tactics.
        with autotune(True, tuning_buckets=(1,)):
            _run_moe_nvfp4(
                batch_size=1,
                hidden_size=128,
                num_experts=2,
                top_k=2,
                intermediate_size=128,
                otype=torch.float16,
                wtype=torch.float8_e4m3fn,
                quantized_input=False,
                activation_type=ActivationType.Swiglu,
                use_4over6=False,
                use_autotune=True,
            )
    finally:
        torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn_only)

    # A long JIT build can invalidate the initial probe. Wait until all tactics
    # and the numerical check finish before treating empty traces as unavailable.
    if not finalized_tactics and successful_profiles and not successful_cuda_profiles:
        pytest.skip(
            "torch.profiler records no CUDA activity during successful GEMM2 profiling"
        )
    assert finalized_tactics, "Cold GEMM2 autotuning did not profile a FINALIZE kernel"


def test_moe_nvfp4_pinned_4over6_requires_nvfp4():
    """A pinned recipe on a non-NVFP4 call is refused before any device work."""
    num_experts, hidden, inter = 4, 64, 32
    with pytest.raises(ValueError, match="NVFP4"):
        fused_moe.cutlass_fused_moe(
            torch.empty((2, hidden), dtype=torch.bfloat16),
            torch.zeros((2, 1), dtype=torch.int32),
            torch.ones((2, 1), dtype=torch.float32),
            torch.empty((num_experts, 2 * inter, hidden), dtype=torch.bfloat16),
            torch.empty((num_experts, hidden, inter), dtype=torch.bfloat16),
            torch.bfloat16,
            quant_scales=[],
            nvfp4_4over6=NVFP44Over6Config(),
        )


def _nvfp4_recipe_case(device):
    """Small NVFP4×NVFP4 call with unquantized BF16 input, so both CUTLASS
    activation quantizations (GEMM1 input and GEMM2 input) run in-kernel."""
    torch.manual_seed(42)
    e, m, n, k = 8, 64, 512, 1024
    w1 = torch.randn((e, 2 * n, k), device=device, dtype=torch.bfloat16) / 10
    w2 = torch.randn((e, k, n), device=device, dtype=torch.bfloat16) / 10
    w1_q = torch.empty((e, 2 * n, k // 2), device=device, dtype=torch.uint8)
    w2_q = torch.empty((e, k, n // 2), device=device, dtype=torch.uint8)
    w1_sf = torch.empty((e, 2 * n, k // 16), device=device, dtype=torch.float8_e4m3fn)
    w2_sf = torch.empty((e, k, n // 16), device=device, dtype=torch.float8_e4m3fn)
    w1_gs = torch.empty((e,), device=device, dtype=torch.float32)
    w2_gs = torch.empty((e,), device=device, dtype=torch.float32)
    # Weights are caller-quantized, so their recipe is independent of the
    # in-kernel one; quantize them with 4over6 off.
    with moe_utils.nvfp4_4over6_env(False):
        for expert in range(e):
            w1_gs[expert] = nvfp4_global_encode_scale_te(
                w1[expert].abs().max().float(), None
            )
            w2_gs[expert] = nvfp4_global_encode_scale_te(
                w2[expert].abs().max().float(), None
            )
            w1_q[expert], w1_sf[expert] = fp4_quantize(w1[expert], w1_gs[expert])
            w2_q[expert], w2_sf[expert] = fp4_quantize(w2[expert], w2_gs[expert])
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    a1_gs = torch.tensor(1.0, device=device, dtype=torch.float32)
    a2_gs = torch.tensor(1.0, device=device, dtype=torch.float32)
    routing_weights, selected_experts = compute_routing(
        torch.randn((m, e), device=device, dtype=torch.bfloat16), 2
    )
    return dict(
        input=x,
        token_selected_experts=selected_experts.to(torch.int),
        token_final_scales=routing_weights,
        fc1_expert_weights=w1_q.view(torch.long),
        fc2_expert_weights=w2_q.view(torch.long),
        output_dtype=torch.bfloat16,
        quant_scales=[
            a1_gs,
            w1_sf.view(torch.int32),
            1.0 / (a1_gs * w1_gs),
            a2_gs,
            w2_sf.view(torch.int32),
            1.0 / (a2_gs * w2_gs),
        ],
    )


# The autouse fixture keys on ``use_4over6`` and pins every
# FLASHINFER_NVFP4_4OVER6* variable, so the environment legs differ only in
# the on/off switch (and E4M3_USE_256 for the second recipe).
@pytest.mark.parametrize("use_4over6", [True])
@pytest.mark.parametrize(
    "recipe",
    [
        pytest.param(NVFP44Over6Config(), id="e4m3_max448"),
        pytest.param(NVFP44Over6Config(e4m3_max=256), id="e4m3_max256"),
    ],
)
@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] not in [10, 11, 12],
    reason="NVFP4 is only supported on SM100, SM110 and SM120/SM121",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_nvfp4_pinned_recipe_matches_env(recipe, use_4over6):
    """``nvfp4_4over6=`` selects, bit for bit, the quantizer the environment
    selects, and ``None`` ignores an environment that turns 4over6 on."""
    device = torch.device("cuda:0")
    kwargs = _nvfp4_recipe_case(device)

    def run(**extra):
        # The flat call returns [output, ...]; read the caller-owned buffer.
        out = torch.empty_like(kwargs["input"])
        fused_moe.cutlass_fused_moe(**kwargs, output=out, **extra)
        torch.cuda.synchronize()
        return out

    e4m3_use_256 = "1" if recipe.e4m3_max == 256 else "0"
    with moe_utils.env_var("FLASHINFER_NVFP4_4OVER6_E4M3_USE_256", e4m3_use_256):
        env_on = run()
        none_under_env_on = run(nvfp4_4over6=None)
    with moe_utils.nvfp4_4over6_env(False):
        env_off = run()
        pinned_under_env_off = run(nvfp4_4over6=recipe)

    # The recipe must change the output, or the equalities below are vacuous.
    assert not torch.equal(env_on, env_off)
    assert torch.equal(pinned_under_env_off, env_on)
    assert torch.equal(none_under_env_on, env_off)


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", EP_NUM_EXPERTS)
@pytest.mark.parametrize("top_k", EP_TOP_K)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_expert_parallel(
    batch_size, hidden_size, num_experts, top_k, intermediate_size
):
    """
    Test expert parallelism with X GPUs and Y experts.
    Each GPU handles one expert and results are reduced.

    Args:
        batch_size: Batch size for the input
        hidden_size: Hidden dimension size
        num_experts: Number of experts (must be 2 for this test)
        top_k: Number of experts to route to per token
        intermediate_size: Intermediate dimension size
        activation: Activation function type
    """
    # This test is specifically for 2 GPUs and 2 experts
    # GPU 0 (ep_rank=0) handles expert 0
    # GPU 1 (ep_rank=1) handles expert 1
    ep_size = num_experts // 2
    torch.manual_seed(42)

    # Create input tensors
    x = torch.randn(batch_size, hidden_size, dtype=torch.float16).cuda()

    # Create weight tensors - each GPU will have one expert
    w31_weight = (
        torch.randn(
            num_experts, 2 * intermediate_size, hidden_size, dtype=torch.float16
        ).cuda()
        / 10
    )
    w2_weight = (
        torch.randn(
            num_experts, hidden_size, intermediate_size, dtype=torch.float16
        ).cuda()
        / 10
    )

    selected_experts = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(batch_size)]
    ).cuda()

    routing_weights = torch.randn((batch_size, top_k)).cuda()
    routing_weights = F.softmax(routing_weights, dim=1)
    ref_output = compute_with_experts(
        num_experts, x, w31_weight, w2_weight, selected_experts, routing_weights
    )

    outputs = []
    flash_output = torch.zeros_like(ref_output)
    for ep_rank in range(ep_size):
        # Create output tensor for this GPU
        out_hidden_states_local = torch.zeros_like(x)

        # Compute expert start and end positions for this rank
        experts_per_rank = (
            num_experts // ep_size
        )  # 2 GPUs, so each gets half the experts
        expert_start = ep_rank * experts_per_rank
        expert_end = expert_start + experts_per_rank  # if ep_rank < 1 else num_experts

        w31_weight_local = w31_weight[
            expert_start:expert_end, :
        ]  # Get only the experts for this rank
        w2_weight_local = w2_weight[
            expert_start:expert_end, :
        ]  # Get only the experts for this rank

        _ = fused_moe.cutlass_fused_moe(
            x.contiguous(),
            selected_experts.to(torch.int),
            routing_weights,
            w31_weight_local.contiguous(),
            w2_weight_local.contiguous(),
            x.dtype,
            ep_size=ep_size,
            ep_rank=ep_rank,
            quant_scales=None,
            output=out_hidden_states_local,
        )
        outputs.append(out_hidden_states_local)

    # Reduce results from all GPUs
    for ep_rank in range(ep_size):
        flash_output += outputs[ep_rank]  # [batch_size, num_experts]
    torch.testing.assert_close(ref_output, flash_output, rtol=1e-1, atol=1e-1)


TP_SIZES = [2, 4]


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("tp_size", TP_SIZES)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_tensor_parallel(
    batch_size, hidden_size, num_experts, tp_size, intermediate_size
):
    """
    Test tensor parallelism with:
    - w31 sharded along second dimension (non-contracting)
    - w2 sharded along third dimension (contracting)
    - All-reduce to sum partial results

    Args:
        batch_size: Batch size for the input
        hidden_size: Hidden dimension size
        num_experts: Number of experts
        top_k: Number of experts to route to per token
        intermediate_size: Intermediate dimension size
        activation: Activation function type
    """
    # Set random seed for reproducibility
    torch.manual_seed(42)
    top_k = 2
    # Create input tensors
    x = torch.randn(batch_size, hidden_size, dtype=torch.float16).cuda()

    # Create weight tensors
    w31_weight = (
        torch.randn(
            num_experts, 2 * intermediate_size, hidden_size, dtype=torch.float16
        ).cuda()
        / 10
    )
    w2_weight = (
        torch.randn(
            num_experts, hidden_size, intermediate_size, dtype=torch.float16
        ).cuda()
        / 10
    )

    # Generate unique random expert indices for each token
    selected_experts = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(batch_size)]
    ).cuda()

    routing_weights = torch.randn((batch_size, top_k)).cuda()
    routing_weights = F.softmax(routing_weights, dim=1)

    # Run reference implementation (no parallelism)
    ref_output = compute_with_experts(
        num_experts, x, w31_weight, w2_weight, selected_experts, routing_weights
    )

    # Simulate tensor parallelism on # TP GPUs
    outputs = []
    for tp_rank in range(tp_size):
        # Create output tensor for this GPU
        out_hidden_states_local = torch.zeros_like(x)

        # Shard w31 along second dimension (intermediate_size)
        # First split w31 into w3 and w1
        w3_weight, w1_weight = torch.chunk(
            w31_weight, 2, dim=1
        )  # [num_experts, intermediate_size, hidden_size] each

        # Shard w3 and w1 separately
        w3_shard_size = intermediate_size // tp_size
        w3_start = tp_rank * w3_shard_size
        w3_end = w3_start + w3_shard_size
        w3_weight_local = w3_weight[:, w3_start:w3_end, :]

        w1_shard_size = intermediate_size // tp_size
        w1_start = tp_rank * w1_shard_size
        w1_end = w1_start + w1_shard_size
        w1_weight_local = w1_weight[:, w1_start:w1_end, :]

        # Stack the sharded weights back together
        w31_weight_local = torch.cat([w3_weight_local, w1_weight_local], dim=1)

        # Shard w2 along third dimension (intermediate_size)
        w2_shard_size = intermediate_size // tp_size
        w2_start = tp_rank * w2_shard_size
        w2_end = w2_start + w2_shard_size
        w2_weight_local = w2_weight[:, :, w2_start:w2_end]

        _ = fused_moe.cutlass_fused_moe(
            x.contiguous(),
            selected_experts.to(torch.int),
            routing_weights,
            w31_weight_local.contiguous(),
            w2_weight_local.contiguous(),
            x.dtype,
            tp_size=tp_size,
            tp_rank=tp_rank,
            quant_scales=None,
            output=out_hidden_states_local,
        )
        outputs.append(out_hidden_states_local)

    # All-reduce to sum partial results from all GPUs
    flash_output = sum(outputs)
    torch.testing.assert_close(ref_output, flash_output, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", EP_NUM_EXPERTS)
@pytest.mark.parametrize("top_k", EP_TOP_K)
@pytest.mark.parametrize("tp_size", TP_SIZES)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_tensor_expert_parallel(
    batch_size, hidden_size, num_experts, top_k, tp_size, intermediate_size
):
    """
    Test combined tensor parallelism and expert parallelism:
    - Expert parallelism: Distribute experts across GPUs
    - Tensor parallelism: For each expert's weights:
        - w31 sharded along second dimension (non-contracting)
        - w2 sharded along third dimension (contracting)
    - All-reduce to sum partial results

    Args:
        batch_size: Batch size for the input
        hidden_size: Hidden dimension size
        num_experts: Number of experts
        tp_size: Number of GPUs for tensor parallelism
        intermediate_size: Intermediate dimension size
    """
    torch.manual_seed(42)
    x = torch.randn(batch_size, hidden_size, dtype=torch.float16).cuda()
    w31_weight = (
        torch.randn(
            num_experts, 2 * intermediate_size, hidden_size, dtype=torch.float16
        ).cuda()
        / 10
    )
    w2_weight = (
        torch.randn(
            num_experts, hidden_size, intermediate_size, dtype=torch.float16
        ).cuda()
        / 10
    )

    # Generate unique random expert indices for each token
    selected_experts = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(batch_size)]
    ).cuda()

    routing_weights = torch.randn((batch_size, top_k)).cuda()
    routing_weights = F.softmax(routing_weights, dim=1)

    # Run reference implementation (no parallelism)
    ref_output = compute_with_experts(
        num_experts, x, w31_weight, w2_weight, selected_experts, routing_weights
    )

    # Simulate combined parallelism
    ep_size = num_experts // 2  # Number of GPUs for expert parallelism
    outputs = []

    # For each expert parallel rank
    for ep_rank in range(ep_size):
        # Get experts for this rank
        experts_per_rank = num_experts // ep_size
        expert_start = ep_rank * experts_per_rank
        expert_end = expert_start + experts_per_rank

        # Get expert weights for this rank
        w31_weight_ep = w31_weight[
            expert_start:expert_end, :
        ]  # [experts_per_rank, 2*intermediate_size, hidden_size]
        w2_weight_ep = w2_weight[
            expert_start:expert_end, :
        ]  # [experts_per_rank, hidden_size, intermediate_size]

        # For each tensor parallel rank
        for tp_rank in range(tp_size):
            # Create output tensor for this GPU
            out_hidden_states_local = torch.zeros_like(x)

            # Split w31 into w3 and w1
            w3_weight, w1_weight = torch.chunk(w31_weight_ep, 2, dim=1)

            # Shard w3 and w1 separately
            w3_shard_size = intermediate_size // tp_size
            w3_start = tp_rank * w3_shard_size
            w3_end = w3_start + w3_shard_size
            w3_weight_local = w3_weight[:, w3_start:w3_end, :]

            w1_shard_size = intermediate_size // tp_size
            w1_start = tp_rank * w1_shard_size
            w1_end = w1_start + w1_shard_size
            w1_weight_local = w1_weight[:, w1_start:w1_end, :]

            # Stack the sharded weights back together
            w31_weight_local = torch.cat([w3_weight_local, w1_weight_local], dim=1)

            # Shard w2 along third dimension
            w2_shard_size = intermediate_size // tp_size
            w2_start = tp_rank * w2_shard_size
            w2_end = w2_start + w2_shard_size
            w2_weight_local = w2_weight_ep[:, :, w2_start:w2_end]

            # Call flashinfer implementation with both parallelisms
            out_hidden_states_local = fused_moe.cutlass_fused_moe(
                x.contiguous(),
                selected_experts.to(torch.int),
                routing_weights,
                w31_weight_local.contiguous(),
                w2_weight_local.contiguous(),
                x.dtype,
                tp_size=tp_size,
                tp_rank=tp_rank,
                ep_size=ep_size,
                ep_rank=ep_rank,
                quant_scales=None,
            )
            outputs.append(out_hidden_states_local[0])

    # All-reduce to sum partial results from all GPUs
    flash_output = sum(outputs)
    torch.testing.assert_close(ref_output, flash_output, rtol=1e-2, atol=1e-2)


def ceil_div(a: int, b: int) -> int:
    return -(a // -b)


def per_block_cast_to_fp8(
    x: torch.Tensor, block_size_n: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    m, n = x.shape
    x_padded = torch.zeros(
        (ceil_div(m, 128) * 128, ceil_div(n, block_size_n) * block_size_n),
        dtype=x.dtype,
        device=x.device,
    )
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, 128, x_padded.size(1) // 128, block_size_n)
    x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    x_scaled = (x_view * (448.0 / x_amax)).to(torch.float8_e4m3fn)
    x_scaled_sub = x_scaled.view_as(x_padded)[:m, :n].contiguous()
    scales = (x_amax / 448.0).view(x_view.size(0), x_view.size(2))
    return x_scaled_sub, scales


def per_token_group_quant_fp8(x, group_size, eps=1e-10, dtype=torch.float8_e4m3fn):
    """Function to perform per-token-group quantization on an input tensor
    `x` using native torch."""
    assert x.shape[-1] % group_size == 0, (
        "the last dimension of `x` cannot be divisible by `group_size`"
    )
    assert x.is_contiguous(), "`x` is not contiguous"

    finfo = torch.finfo(dtype)
    fp8_min = finfo.min
    fp8_max = finfo.max

    x_ = x.reshape(x.numel() // group_size, group_size)
    amax = x_.abs().max(dim=-1, keepdim=True)[0].clamp(min=eps).to(torch.float32)
    x_s = amax / fp8_max
    x_q = (x_ / x_s).clamp(min=fp8_min, max=fp8_max).to(dtype)
    x_q = x_q.reshape(x.shape)
    x_s = x_s.reshape(x.shape[:-1] + (x.shape[-1] // group_size,))

    return x_q, x_s


def dequantize_block(
    x_quant: torch.Tensor,
    scales: torch.Tensor,
    dtype: torch.dtype,
    original_shape: tuple,
) -> torch.Tensor:
    """
    Dequantize a block-quantized tensor.

    Args:
        x_quant: Quantized tensor
        scales: Block scaling factors
        dtype: Target dtype for dequantization
        original_shape: Original shape of the tensor before padding

    Returns:
        torch.Tensor: Dequantized tensor
    """
    # Reshape scales to match block structure

    def transform_dim(a: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # Move target dim to last position if not already last
        if dim != -1:
            a = a.transpose(dim, -1)
        # Broadcast and reshape
        a_broadcasted = a.unsqueeze(-1).expand(*a.shape, 128)
        a_reshaped = a_broadcasted.reshape(*a.shape[:-1], a.shape[-1] * 128)
        # Move back if needed
        if dim != -1:
            a_reshaped = a_reshaped.transpose(dim, -1)
        return a_reshaped

    if x_quant.dim() == 2:  # For activation tensors [batch_size, hidden_size]
        batch_size, hidden_size = x_quant.shape
        num_blocks = (hidden_size + 127) // 128
        scales = scales.view(batch_size, num_blocks, 1).expand(-1, -1, 128)
        scales = scales[:, :, : hidden_size % 128] if hidden_size % 128 != 0 else scales
    else:  # For weight tensors [..., in_dim, out_dim]
        *_dims, in_dim, out_dim = x_quant.shape

        # Transform both dimensions
        scales = transform_dim(scales, -1)  # Last dim
        scales = transform_dim(scales, -2)  # Second-to-last dim

        # Handle padding
        if in_dim % 128 != 0:
            scales = scales[..., : in_dim % 128, :]
        if out_dim % 128 != 0:
            scales = scales[..., :, : out_dim % 128]

    x_dequant = x_quant.to(dtype) * scales.to(dtype)
    return x_dequant.view(original_shape)


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("top_k", TOP_K_VALUES)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_fp8_block_scaling(
    batch_size, hidden_size, num_experts, top_k, intermediate_size
):
    """
    Test MoE with FP8 block scaling (Deepseek style):
    - Activation: BF16 (unquantized)
    - Weights: FP8 with 128x128 block scaling
    - Each block has its own scaling factor

    Args:
        batch_size: Batch size for the input
        hidden_size: Hidden dimension size
        num_experts: Number of experts
        top_k: Number of experts to route to per token
        intermediate_size: Intermediate dimension size
    """
    torch.manual_seed(42)
    otype = torch.bfloat16

    x = torch.randn(batch_size, hidden_size, dtype=otype).cuda()

    w31_weight = (
        torch.randn(num_experts, 2 * intermediate_size, hidden_size, dtype=otype).cuda()
        / 10
    )
    w2_weight = (
        torch.randn(num_experts, hidden_size, intermediate_size, dtype=otype).cuda()
        / 10
    )

    # Generate unique random expert indices for each token
    selected_experts = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(batch_size)]
    ).cuda()

    routing_weights = torch.randn((batch_size, top_k)).cuda()
    routing_weights = F.softmax(routing_weights, dim=1)

    # Quantize input and weights
    x_quant, x_scales = per_token_group_quant_fp8(x, group_size=128)

    w31_dequant = torch.empty_like(w31_weight)
    w2_dequant = torch.empty_like(w2_weight)
    w31_quant = torch.empty_like(w31_weight).to(torch.float8_e4m3fn)
    w2_quant = torch.empty_like(w2_weight).to(torch.float8_e4m3fn)
    w31_scales = torch.zeros(
        num_experts,
        ceil_div(2 * intermediate_size, 128),
        ceil_div(hidden_size, 128),
        dtype=torch.float32,
    ).cuda()
    w2_scales = torch.zeros(
        num_experts,
        ceil_div(hidden_size, 128),
        ceil_div(intermediate_size, 128),
        dtype=torch.float32,
    ).cuda()

    for expert_id in range(num_experts):
        w31, w31_s = per_block_cast_to_fp8(w31_weight[expert_id, :])
        w2, w2_s = per_block_cast_to_fp8(w2_weight[expert_id, :])
        w31_quant.data[expert_id].copy_(w31)
        w31_scales.data[expert_id].copy_(w31_s)
        w2_quant.data[expert_id].copy_(w2)
        w2_scales.data[expert_id].copy_(w2_s)
    # Dequantize for verification
    x_dequant = dequantize_block(x_quant, x_scales, x.dtype, x.shape)
    w31_dequant = dequantize_block(
        w31_quant, w31_scales, w31_weight.dtype, w31_weight.shape
    )
    w2_dequant = dequantize_block(w2_quant, w2_scales, w2_weight.dtype, w2_weight.shape)

    # Run reference implementation with dequantized tensors
    ref_output = compute_with_experts(
        num_experts,
        x_dequant,
        w31_dequant,
        w2_dequant,
        selected_experts,
        routing_weights,
    )

    flash_output = torch.zeros_like(x)

    execption_context = (
        pytest.raises(NotImplementedError)
        if torch.cuda.get_device_capability()[0] != 9
        else nullcontext()
    )

    with execption_context:
        _ = fused_moe.cutlass_fused_moe(
            x.contiguous(),
            selected_experts.to(torch.int),
            routing_weights,
            w31_quant.contiguous(),
            w2_quant.contiguous(),
            otype,
            use_deepseek_fp8_block_scale=True,
            quant_scales=[w31_scales.contiguous(), w2_scales.contiguous()],
            output=flash_output,
        )

        torch.testing.assert_close(flash_output, ref_output, rtol=1e-1, atol=1e-1)


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] != 9 or not is_cuda_version_at_least("12.8"),
    reason="DeepSeek FP8 block-scale MoE requires SM90 and CUDA 12.8+",
)
def test_moe_fp8_block_scaling_fused_quant_and_workspace():
    """Verify SM90 fused pre-FC1/FC2 1x128 activation quantization (SwiGLU, non-gated
    Relu2, empty local EP rank padding) and shrunk workspace sizing (no weight-shaped
    internal runner workspace)."""
    torch.manual_seed(321)
    otype = torch.bfloat16
    num_experts, top_k, hidden_size, intermediate_size = 8, 2, 256, 256

    for activation_type in (ActivationType.Swiglu, ActivationType.Relu2):
        is_gated = activation_type == ActivationType.Swiglu
        fc1_rows = 2 * intermediate_size if is_gated else intermediate_size
        w31_weight = (
            torch.randn(num_experts, fc1_rows, hidden_size, dtype=otype, device="cuda")
            / 10
        )
        # Differentiate the two 128-channel FC2 activation blocks so multi-column
        # scale indexing is exercised without inflating Relu2 output magnitudes.
        w31_weight[:, :128] *= 0.25
        w2_weight = (
            torch.randn(
                num_experts, hidden_size, intermediate_size, dtype=otype, device="cuda"
            )
            / 10
        )
        w31_quant = torch.empty_like(w31_weight, dtype=torch.float8_e4m3fn)
        w2_quant = torch.empty_like(w2_weight, dtype=torch.float8_e4m3fn)
        w31_scales = torch.zeros(
            num_experts,
            ceil_div(fc1_rows, 128),
            ceil_div(hidden_size, 128),
            dtype=torch.float32,
            device="cuda",
        )
        w2_scales = torch.zeros(
            num_experts,
            ceil_div(hidden_size, 128),
            ceil_div(intermediate_size, 128),
            dtype=torch.float32,
            device="cuda",
        )
        for expert_id in range(num_experts):
            w31, w31_s = per_block_cast_to_fp8(w31_weight[expert_id])
            w2, w2_s = per_block_cast_to_fp8(w2_weight[expert_id])
            w31_quant[expert_id].copy_(w31)
            w31_scales[expert_id].copy_(w31_s)
            w2_quant[expert_id].copy_(w2)
            w2_scales[expert_id].copy_(w2_s)
        w31_dequant = dequantize_block(w31_quant, w31_scales, otype, w31_weight.shape)
        w2_dequant = dequantize_block(w2_quant, w2_scales, otype, w2_weight.shape)

        # Start with a large batch (512) and step down to 1 on the same cached runner so
        # TMA descriptor extents cannot silently rely on a retained high-water mark.
        for batch_size in (512, 1, 19, 128):
            x = torch.randn(batch_size, hidden_size, dtype=otype, device="cuda") * 0.25
            selected_experts = torch.stack(
                [
                    torch.randperm(num_experts, device="cuda")[:top_k]
                    for _ in range(batch_size)
                ]
            ).to(torch.int32)
            routing_weights = F.softmax(
                torch.randn((batch_size, top_k), dtype=torch.float32, device="cuda"),
                dim=1,
            )
            x_quant, x_scales = per_token_group_quant_fp8(x, group_size=128)
            x_dequant = (
                x_quant.to(otype).view(batch_size, -1, 128)
                * x_scales.to(otype).unsqueeze(-1)
            ).reshape_as(x)
            ref_output = torch.zeros_like(x_dequant)
            for eid in range(num_experts):
                mask = selected_experts == eid
                if mask.sum():
                    tok_idx, k_idx = torch.where(mask)
                    fc1 = x_dequant[tok_idx].float() @ w31_dequant[eid].float().T
                    if is_gated:
                        up, gate = fc1.chunk(2, dim=-1)
                        h = (F.silu(gate) * up).to(otype)
                    else:
                        h = F.relu(fc1).square().to(otype)
                    h_q, h_s = per_token_group_quant_fp8(h, group_size=128)
                    h_dq = (
                        h_q.to(otype).view(h.shape[0], -1, 128)
                        * h_s.to(otype).unsqueeze(-1)
                    ).reshape_as(h)
                    out_e = h_dq @ w2_dequant[eid].T
                    ref_output.index_add_(
                        0,
                        tok_idx,
                        (out_e.float() * routing_weights[tok_idx, k_idx, None]).to(
                            otype
                        ),
                    )

            flash_output = torch.zeros_like(x)
            fused_moe.cutlass_fused_moe(
                x.contiguous(),
                selected_experts,
                routing_weights,
                w31_quant.contiguous(),
                w2_quant.contiguous(),
                otype,
                use_deepseek_fp8_block_scale=True,
                quant_scales=[w31_scales.contiguous(), w2_scales.contiguous()],
                activation_type=activation_type,
                output=flash_output,
            )
            torch.testing.assert_close(flash_output, ref_output, rtol=1e-1, atol=1e-1)
            cos = F.cosine_similarity(
                flash_output.float().flatten(), ref_output.float().flatten(), dim=0
            )
            assert cos > 0.999, f"Cosine similarity too low: {cos}"

        # Empty local EP rank (ep_size=2, ep_rank=1 with all tokens routed to rank 0):
        # use T=11 (> small-T cutoff 8) so this continues to exercise
        # padEmptyFp8BlockScaleMoeInput on the grouped FP8 + scale layout.
        if is_gated:
            half_e = num_experts // 2
            x_ep = torch.randn(11, hidden_size, dtype=otype, device="cuda")
            sel_ep = torch.zeros((11, top_k), dtype=torch.int32, device="cuda")
            sel_ep[:, 1] = (
                1  # both experts in [0, half_e) -> 0 local tokens on ep_rank=1
            )
            rw_ep = torch.full((11, top_k), 0.5, dtype=torch.float32, device="cuda")
            out_ep = torch.ones_like(x_ep)
            fused_moe.cutlass_fused_moe(
                x_ep,
                sel_ep,
                rw_ep,
                w31_quant[half_e:].contiguous(),
                w2_quant[half_e:].contiguous(),
                otype,
                ep_size=2,
                ep_rank=1,
                use_deepseek_fp8_block_scale=True,
                quant_scales=[
                    w31_scales[half_e:].contiguous(),
                    w2_scales[half_e:].contiguous(),
                ],
                output=out_ep,
            )
            assert torch.equal(out_ep, torch.zeros_like(x_ep))

    # Workspace size check: on SM90 prequantized runner, internal weight-shaped workspace is 0
    # (for m=1, e=32, h=7168, inter=2048, unfused needed >220 MiB; fused needs <2 MiB).
    mod = get_cutlass_fused_moe_module("90")
    runner = mod.MoERunner(
        x_dtype=otype,
        weight_dtype=torch.float8_e4m3fn,
        output_dtype=otype,
        top_k=8,
        tp_size=1,
        tp_rank=0,
        ep_size=1,
        ep_rank=0,
        cluster_size=1,
        cluster_rank=0,
        enable_alltoall=False,
        use_deepseek_fp8_block_scale=True,
        use_w4_group_scaling=False,
        use_mxfp8_act_scaling=False,
        min_latency_mode=False,
        enable_pdl=False,
        activation_type=ActivationType.Swiglu,
        use_packed_weights=False,
        use_fused_finalize=False,
        use_wfp4afp8_humming=False,
    )
    ws_bytes = runner.fused_moe_runner.get_workspace_size(
        1, 7168, 2048, 32, 8, 1, 0, 1, 0, False, int(ActivationType.Swiglu)
    )
    assert ws_bytes < 4 * 1024 * 1024, (
        f"Expected shrunk fused workspace (<4 MiB), got {ws_bytes}"
    )


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] != 9,
    reason="DeepSeek FP8 block-scale MoE is only supported on SM90",
)
def test_moe_fp8_block_scaling_dynamic_expected_m():
    """Verify FP8 block-scale MoE across batch sizes spanning the SwapAB threshold
    (expected_tokens_per_expert < 32 vs >= 32) on a single cached runner instance,
    including pre-allocated workspace reuse from large M down to small M."""
    torch.manual_seed(123)
    otype = torch.bfloat16
    num_experts, top_k, hidden_size, intermediate_size = 32, 4, 256, 128

    w31_weight = (
        torch.randn(
            num_experts, 2 * intermediate_size, hidden_size, dtype=otype, device="cuda"
        )
        / 10
    )
    w2_weight = (
        torch.randn(
            num_experts, hidden_size, intermediate_size, dtype=otype, device="cuda"
        )
        / 10
    )
    w31_quant = torch.empty_like(w31_weight, dtype=torch.float8_e4m3fn)
    w2_quant = torch.empty_like(w2_weight, dtype=torch.float8_e4m3fn)
    w31_scales = torch.zeros(
        num_experts,
        ceil_div(2 * intermediate_size, 128),
        ceil_div(hidden_size, 128),
        dtype=torch.float32,
        device="cuda",
    )
    w2_scales = torch.zeros(
        num_experts,
        ceil_div(hidden_size, 128),
        ceil_div(intermediate_size, 128),
        dtype=torch.float32,
        device="cuda",
    )
    for expert_id in range(num_experts):
        w31, w31_s = per_block_cast_to_fp8(w31_weight[expert_id])
        w2, w2_s = per_block_cast_to_fp8(w2_weight[expert_id])
        w31_quant[expert_id].copy_(w31)
        w31_scales[expert_id].copy_(w31_s)
        w2_quant[expert_id].copy_(w2)
        w2_scales[expert_id].copy_(w2_s)
    w31_dequant = dequantize_block(w31_quant, w31_scales, otype, w31_weight.shape)
    w2_dequant = dequantize_block(w2_quant, w2_scales, otype, w2_weight.shape)

    # Run large M first (expected_m = 512 * 4 / 32 = 64 >= 32, normal tile), then
    # small M (expected_m = 64 * 4 / 32 = 8 < 32, SwapAB tile; T = 1 uses the direct path).
    for batch_size in (512, 64, 1, 256):
        x = torch.randn(batch_size, hidden_size, dtype=otype, device="cuda") * 0.5
        selected_experts = torch.stack(
            [
                torch.randperm(num_experts, device="cuda")[:top_k]
                for _ in range(batch_size)
            ]
        ).to(torch.int32)
        routing_weights = F.softmax(
            torch.randn((batch_size, top_k), dtype=torch.float32, device="cuda"), dim=1
        )
        x_quant, x_scales = per_token_group_quant_fp8(x, group_size=128)
        x_dequant = (
            x_quant.to(otype).view(batch_size, -1, 128)
            * x_scales.to(otype).unsqueeze(-1)
        ).reshape_as(x)
        ref_output = torch.zeros_like(x_dequant)
        for eid in range(num_experts):
            mask = selected_experts == eid
            if mask.sum():
                tok_idx, k_idx = torch.where(mask)
                fc1 = x_dequant[tok_idx].float() @ w31_dequant[eid].float().T
                up, gate = fc1.chunk(2, dim=-1)
                h = (F.silu(gate) * up).to(otype)
                h_q, h_s = per_token_group_quant_fp8(h, group_size=128)
                h_dq = (
                    h_q.to(otype).view(h.shape[0], -1, 128)
                    * h_s.to(otype).unsqueeze(-1)
                ).reshape_as(h)
                out_e = h_dq @ w2_dequant[eid].T
                ref_output.index_add_(
                    0,
                    tok_idx,
                    (out_e.float() * routing_weights[tok_idx, k_idx, None]).to(otype),
                )
        flash_output = torch.zeros_like(x)
        fused_moe.cutlass_fused_moe(
            x.contiguous(),
            selected_experts,
            routing_weights,
            w31_quant.contiguous(),
            w2_quant.contiguous(),
            otype,
            use_deepseek_fp8_block_scale=True,
            quant_scales=[w31_scales.contiguous(), w2_scales.contiguous()],
            output=flash_output,
        )
        torch.testing.assert_close(flash_output, ref_output, rtol=1e-1, atol=1e-1)
        cos = F.cosine_similarity(
            flash_output.float().flatten(), ref_output.float().flatten(), dim=0
        )
        assert cos > 0.999, (
            f"Cosine similarity too low for batch_size={batch_size}: {cos}"
        )


_SM90_FP8_BS_SMALLT_SKIP = pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] != 9 or not is_cuda_version_at_least("12.8"),
    reason="SM90 FP8 block-scale small-T path requires SM90 and CUDA 12.8+",
)


def _fp8_block_scale_moe_fp32_ref(
    x: torch.Tensor,
    w31_quant: torch.Tensor,
    w31_scales: torch.Tensor,
    w2_quant: torch.Tensor,
    w2_scales: torch.Tensor,
    selected_experts: torch.Tensor,
    routing_weights: torch.Tensor | None,
    ep_size: int = 1,
    ep_rank: int = 0,
    enable_alltoall: bool = False,
    initial_output: torch.Tensor | None = None,
) -> torch.Tensor:
    """DeepSeek 1x128 FP8-activation + 128x128 FP8-weight reference for block-scale MoE."""
    num_tokens, hidden_size = x.shape
    num_local_experts = w31_quant.shape[0]
    inter_size = w2_quant.shape[2]
    start_expert = ep_rank * num_local_experts
    end_expert = start_expert + num_local_experts
    skip_nonlocal_write = ep_size > 1 and enable_alltoall

    if skip_nonlocal_write and initial_output is not None:
        ref_out = initial_output.clone()
    else:
        ref_out = torch.zeros((num_tokens, hidden_size), dtype=x.dtype, device=x.device)

    x_q, x_s = per_token_group_quant_fp8(x, group_size=128)
    x_dq = (x_q.float().view(num_tokens, -1, 128) * x_s.unsqueeze(-1)).reshape(
        num_tokens, hidden_size
    )

    sel_cpu = selected_experts.cpu().tolist()
    active_ids = sorted(
        {
            gid - start_expert
            for row in sel_cpu
            for gid in row
            if start_expert <= gid < end_expert
        }
    )
    if active_ids:
        idx_t = torch.tensor(active_ids, dtype=torch.long, device=x.device)
        w31_active = dequantize_block(
            w31_quant[idx_t],
            w31_scales[idx_t],
            torch.float32,
            (len(active_ids), 2 * inter_size, hidden_size),
        )
        w2_active = dequantize_block(
            w2_quant[idx_t],
            w2_scales[idx_t],
            torch.float32,
            (len(active_ids), hidden_size, inter_size),
        )
        w31_deq_cache = {eid: w31_active[i] for i, eid in enumerate(active_ids)}
        w2_deq_cache = {eid: w2_active[i] for i, eid in enumerate(active_ids)}
    else:
        w31_deq_cache = {}
        w2_deq_cache = {}

    for t in range(num_tokens):
        acc = torch.zeros(hidden_size, dtype=torch.float32, device=x.device)
        any_local = False
        x_t = x_dq[t]
        for k_idx, gid in enumerate(sel_cpu[t]):
            if not (start_expert <= gid < end_expert):
                continue
            any_local = True
            eid = gid - start_expert
            fc1 = x_t @ w31_deq_cache[eid].T
            up, gate = fc1.chunk(2, dim=-1)
            h_bf16 = (F.silu(gate) * up).to(x.dtype).unsqueeze(0)
            h_q, h_s = per_token_group_quant_fp8(h_bf16, group_size=128)
            h_dq = (h_q.float().view(1, -1, 128) * h_s.unsqueeze(-1)).reshape(
                inter_size
            )
            out_e = h_dq @ w2_deq_cache[eid].T
            scale = (
                1.0 if routing_weights is None else routing_weights[t, k_idx].float()
            )
            acc = acc + scale * out_e
        if any_local or not skip_nonlocal_write:
            ref_out[t] = acc.to(x.dtype)
    return ref_out


def _make_random_fp8_block_weights(
    num_local_experts: int,
    hidden_size: int,
    inter_size: int,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate FP8 E4M3 weights with randomized [128, 128] FP32 block scales."""
    w31_q = (
        torch.randn(
            num_local_experts,
            2 * inter_size,
            hidden_size,
            dtype=torch.float16,
            device=device,
        )
        * 12.0
    ).to(torch.float8_e4m3fn)
    w2_q = (
        torch.randn(
            num_local_experts,
            hidden_size,
            inter_size,
            dtype=torch.float16,
            device=device,
        )
        * 12.0
    ).to(torch.float8_e4m3fn)
    # Vary per-block scales across ~20x to exercise block-scale indexing.
    w31_s = torch.exp(
        torch.empty(
            num_local_experts,
            ceil_div(2 * inter_size, 128),
            ceil_div(hidden_size, 128),
            dtype=torch.float32,
            device=device,
        ).uniform_(-5.5, -2.5)
    )
    w2_s = torch.exp(
        torch.empty(
            num_local_experts,
            ceil_div(hidden_size, 128),
            ceil_div(inter_size, 128),
            dtype=torch.float32,
            device=device,
        ).uniform_(-5.5, -2.5)
    )
    return w31_q.contiguous(), w31_s.contiguous(), w2_q.contiguous(), w2_s.contiguous()


def _make_random_routing(
    batch_size: int,
    num_experts: int,
    top_k: int,
    weighted: bool = True,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    selected_experts = torch.stack(
        [torch.randperm(num_experts, device=device)[:top_k] for _ in range(batch_size)]
    ).to(torch.int32)
    routing_weights = (
        F.softmax(
            torch.randn((batch_size, top_k), dtype=torch.float32, device=device), dim=1
        )
        if weighted
        else None
    )
    return selected_experts, routing_weights


def _assert_per_token_close(
    out: torch.Tensor,
    ref: torch.Tensor,
    label: str = "",
    rtol: float = 5e-2,
    min_cos: float = 0.999,
) -> None:
    assert torch.isfinite(out).all(), f"{label}: non-finite output"
    for t in range(out.shape[0]):
        out_t = out[t].float()
        ref_t = ref[t].float()
        ref_max = ref_t.abs().max().item()
        if ref_max == 0.0:
            assert torch.equal(out[t], torch.zeros_like(out[t])), (
                f"{label} token {t}: expected exact zeros"
            )
            continue
        cos = F.cosine_similarity(out_t, ref_t, dim=0).item()
        assert cos > min_cos, (
            f"{label} token {t}: cosine similarity {cos:.6f} <= {min_cos}"
        )
        rel_l2 = (out_t - ref_t).norm().item() / max(ref_t.norm().item(), 1e-12)
        assert rel_l2 < rtol, (
            f"{label} token {t}: relative L2 error {rel_l2:.5f} >= {rtol}"
        )
        abs_tol = max(2e-2, rtol * ref_max)
        torch.testing.assert_close(out[t], ref[t], rtol=rtol, atol=abs_tol)


def _run_and_check_smallt(
    x: torch.Tensor,
    selected_experts: torch.Tensor,
    routing_weights: torch.Tensor | None,
    w31_q: torch.Tensor,
    w31_s: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s: torch.Tensor,
    *,
    ep_size: int = 1,
    ep_rank: int = 0,
    enable_alltoall: bool = False,
    enable_pdl: bool | None = None,
    use_fused_finalize: bool | None = None,
    workspace_buffer: torch.Tensor | None = None,
    initial_output: torch.Tensor | None = None,
    label: str = "",
) -> torch.Tensor:
    ref = _fp8_block_scale_moe_fp32_ref(
        x,
        w31_q,
        w31_s,
        w2_q,
        w2_s,
        selected_experts,
        routing_weights,
        ep_size=ep_size,
        ep_rank=ep_rank,
        enable_alltoall=enable_alltoall,
        initial_output=initial_output,
    )
    out = initial_output.clone() if initial_output is not None else torch.empty_like(x)
    fused_moe.cutlass_fused_moe(
        x.contiguous(),
        selected_experts.contiguous(),
        routing_weights.contiguous() if routing_weights is not None else None,
        w31_q,
        w2_q,
        x.dtype,
        ep_size=ep_size,
        ep_rank=ep_rank,
        enable_alltoall=enable_alltoall,
        use_deepseek_fp8_block_scale=True,
        quant_scales=[w31_s, w2_s],
        output=out,
        enable_pdl=enable_pdl,
        use_fused_finalize=use_fused_finalize,
        workspace_buffer=workspace_buffer,
    )
    _assert_per_token_close(out, ref, label=label)
    return out


def _cuda_kernel_names(call) -> list[str] | None:
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    try:
        prof = profile(activities=[ProfilerActivity.CUDA])
        prof.__enter__()
    except Exception:  # noqa: BLE001 - profiler unavailable on this host
        call()
        torch.cuda.synchronize()
        return None
    try:
        call()
        torch.cuda.synchronize()
    finally:
        prof.__exit__(None, None, None)
    names = [
        e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    return names or None


@_SM90_FP8_BS_SMALLT_SKIP
@pytest.mark.parametrize(
    "case_name,num_experts,top_k,hidden_size,inter_size,batch_sizes",
    [
        ("dsv3_tp8", 256, 8, 7168, 256, (1, 2, 4)),
        ("glm_tp8", 256, 9, 6144, 256, (1, 4)),
        ("medium_lanes32", 16, 4, 2048, 1024, (1, 2)),
        ("small_k1_lanes8", 16, 1, 384, 128, (1, 2, 8)),
        ("non512_lanes8", 16, 4, 640, 384, (1, 4, 8)),
        ("max_topk16", 32, 16, 512, 256, (1, 4)),
        ("streaming_hb_exact", 16, 12, 512, 2048, (1, 2)),
        ("streaming_hb_partial", 16, 8, 512, 2560, (1, 2)),
    ],
)
def test_moe_fp8_block_scaling_smallt_shapes(
    case_name, num_experts, top_k, hidden_size, inter_size, batch_sizes
):
    torch.manual_seed(700)
    otype = torch.bfloat16
    w31_q, w31_s, w2_q, w2_s = _make_random_fp8_block_weights(
        num_experts, hidden_size, inter_size
    )

    for batch_size in batch_sizes:
        x = torch.randn(batch_size, hidden_size, dtype=otype, device="cuda") * 0.5
        x[0, :128] *= 64.0
        if hidden_size >= 256:
            x[0, 128:256] *= 1e-4
        if batch_size >= 2:
            x[-1].zero_()

        selected_experts, routing_weights = _make_random_routing(
            batch_size, num_experts, top_k
        )
        _run_and_check_smallt(
            x,
            selected_experts,
            routing_weights,
            w31_q,
            w31_s,
            w2_q,
            w2_s,
            label=f"{case_name} T={batch_size}",
        )


@_SM90_FP8_BS_SMALLT_SKIP
@pytest.mark.parametrize("enable_alltoall", [False, True])
def test_moe_fp8_block_scaling_smallt_ep_and_unweighted(enable_alltoall):
    torch.manual_seed(909)
    otype = torch.bfloat16
    ep_size = 4
    num_local_experts = 8
    full_num_experts = ep_size * num_local_experts
    top_k = 8
    hidden_size = 2048
    inter_size = 512

    w31_q, w31_s, w2_q, w2_s = _make_random_fp8_block_weights(
        num_local_experts, hidden_size, inter_size
    )

    for batch_size in (1, 4, 8):
        x = torch.randn(batch_size, hidden_size, dtype=otype, device="cuda") * 0.4
        selected_experts, routing_weights = _make_random_routing(
            batch_size,
            full_num_experts,
            top_k,
            weighted=(batch_size not in (1, 8)),
        )
        # Route token 0 exclusively to rank 0 so rank 2 has zero local experts for token 0.
        selected_experts[0] = torch.arange(top_k, dtype=torch.int32, device="cuda")

        for ep_rank in (0, 2):
            sentinel = torch.full_like(x, 3.25)
            out = _run_and_check_smallt(
                x,
                selected_experts,
                routing_weights,
                w31_q,
                w31_s,
                w2_q,
                w2_s,
                ep_size=ep_size,
                ep_rank=ep_rank,
                enable_alltoall=enable_alltoall,
                use_fused_finalize=False,
                initial_output=sentinel,
                label=f"ep_rank={ep_rank} a2a={enable_alltoall} T={batch_size}",
            )
            # With alltoall enabled, non-local rows must preserve the caller's sentinel;
            # otherwise they are zero-filled.
            if ep_rank == 2:
                expected_row0 = (
                    sentinel[0] if enable_alltoall else torch.zeros_like(out[0])
                )
                assert torch.equal(out[0], expected_row0)

            if batch_size == 4 and ep_rank == 0:
                out_repeat = _run_and_check_smallt(
                    x,
                    selected_experts,
                    routing_weights,
                    w31_q,
                    w31_s,
                    w2_q,
                    w2_s,
                    ep_size=ep_size,
                    ep_rank=ep_rank,
                    enable_alltoall=enable_alltoall,
                    use_fused_finalize=False,
                    initial_output=sentinel,
                    label="determinism_repeat",
                )
                assert torch.equal(out, out_repeat)


@_SM90_FP8_BS_SMALLT_SKIP
@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize(
    "batch_size,num_experts,top_k,hidden_size,inter_size",
    [
        (1, 256, 8, 7168, 256),
        (4, 256, 9, 6144, 256),
    ],
)
def test_moe_fp8_block_scaling_smallt_cuda_graph(
    enable_pdl, batch_size, num_experts, top_k, hidden_size, inter_size
):
    torch.manual_seed(2026)
    otype = torch.bfloat16
    w31_q, w31_s, w2_q, w2_s = _make_random_fp8_block_weights(
        num_experts, hidden_size, inter_size
    )

    # Persistent device buffers mutated in place across replays of the captured graph.
    x_buf = torch.randn(batch_size, hidden_size, dtype=otype, device="cuda") * 0.5
    sel_buf, rw_buf = _make_random_routing(batch_size, num_experts, top_k)
    assert rw_buf is not None
    out_buf = torch.empty_like(x_buf)

    ws_bytes = fused_moe.cutlass_fused_moe_workspace_size(
        batch_size,
        hidden_size,
        inter_size,
        num_experts,
        top_k,
        x_dtype=otype,
        weight_dtype=torch.float8_e4m3fn,
        output_dtype=otype,
        use_deepseek_fp8_block_scale=True,
        device=x_buf.device,
    )
    workspace = torch.empty(ws_bytes, dtype=torch.uint8, device="cuda")

    def run_once():
        fused_moe.cutlass_fused_moe(
            x_buf,
            sel_buf,
            rw_buf,
            w31_q,
            w2_q,
            otype,
            use_deepseek_fp8_block_scale=True,
            quant_scales=[w31_s, w2_s],
            output=out_buf,
            enable_pdl=enable_pdl,
            workspace_buffer=workspace,
        )

    run_once()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_once()

    for replay_idx in range(2):
        torch.manual_seed(3000 + replay_idx)
        x_buf.copy_(
            torch.randn(batch_size, hidden_size, dtype=otype, device="cuda") * 0.5
        )
        new_sel, new_rw = _make_random_routing(batch_size, num_experts, top_k)
        assert new_rw is not None
        sel_buf.copy_(new_sel)
        rw_buf.copy_(new_rw)
        out_buf.zero_()
        graph.replay()
        torch.cuda.synchronize()

        ref = _fp8_block_scale_moe_fp32_ref(
            x_buf, w31_q, w31_s, w2_q, w2_s, sel_buf, rw_buf
        )
        _assert_per_token_close(
            out_buf,
            ref,
            label=f"cuda_graph replay={replay_idx} T={batch_size} pdl={enable_pdl}",
        )


@_SM90_FP8_BS_SMALLT_SKIP
@pytest.mark.parametrize(
    "case_name,num_experts,top_k,hidden_size,inter_size,batch_size,expect_direct",
    [
        # 5 * 8 * 3 * 7168 * 256 = 210 MiB <= 224 MiB cutoff -> direct path
        ("dsv3_tp8_t5_direct", 256, 8, 7168, 256, 5, True),
        # 6 * 8 * 3 * 7168 * 256 = 252 MiB > 224 MiB cutoff -> falls back to grouped GEMM
        ("dsv3_tp8_t6_fallback", 256, 8, 7168, 256, 6, False),
        # 8 * 8 * 3 * 7168 * 256 = 336 MiB > 224 MiB cutoff -> falls back to grouped GEMM
        ("dsv3_tp8_t8_fallback", 256, 8, 7168, 256, 8, False),
        # 1 * 8 * 3 * 7168 * 2048 = 336 MiB > 224 MiB cutoff -> falls back to grouped GEMM
        ("dsv3_ep8_t1_fallback", 32, 8, 7168, 2048, 1, False),
        # T=9 > kMaxTokens (8) -> falls back to grouped GEMM
        ("token_cutoff_t9_fallback", 16, 4, 2048, 512, 9, False),
    ],
)
def test_moe_fp8_block_scaling_smallt_budget_and_dispatch(
    case_name, num_experts, top_k, hidden_size, inter_size, batch_size, expect_direct
):
    torch.manual_seed(1234 + batch_size)
    otype = torch.bfloat16
    w31_q, w31_s, w2_q, w2_s = _make_random_fp8_block_weights(
        num_experts, hidden_size, inter_size
    )
    x = torch.randn(batch_size, hidden_size, dtype=otype, device="cuda") * 0.5
    selected_experts, routing_weights = _make_random_routing(
        batch_size, num_experts, top_k
    )
    assert routing_weights is not None

    out = _run_and_check_smallt(
        x,
        selected_experts,
        routing_weights,
        w31_q,
        w31_s,
        w2_q,
        w2_s,
        label=case_name,
    )
    names = _cuda_kernel_names(
        lambda: fused_moe.cutlass_fused_moe(
            x.contiguous(),
            selected_experts.contiguous(),
            routing_weights.contiguous(),
            w31_q,
            w2_q,
            otype,
            use_deepseek_fp8_block_scale=True,
            quant_scales=[w31_s, w2_s],
            output=out,
        )
    )
    if names is not None:
        hit_direct = any("sm90_fp8_bs_smallt" in name for name in names)
        assert hit_direct == expect_direct, (
            f"{case_name}: expected direct={expect_direct}, got kernels={names}"
        )


@_SM90_FP8_BS_SMALLT_SKIP
def test_moe_fp8_block_scaling_smallt_workspace_monotonic_and_parity():
    torch.manual_seed(1400)
    otype = torch.bfloat16
    device = torch.device("cuda")

    # Crossing token-count cutoff (T=8 direct vs T=9 grouped) and budget cutoff (T=5 vs T=6).
    for num_experts, top_k, hidden_size, inter_size, token_counts, alloc_t, run_ts in [
        (8, 1, 2048, 1024, (1, 2, 4, 8, 9, 16), 9, (1, 8, 9)),
        (256, 8, 7168, 256, (1, 4, 5, 6, 8, 9), 6, (1, 5, 6)),
    ]:
        ws_sizes = [
            fused_moe.cutlass_fused_moe_workspace_size(
                t,
                hidden_size,
                inter_size,
                num_experts,
                top_k,
                x_dtype=otype,
                weight_dtype=torch.float8_e4m3fn,
                output_dtype=otype,
                use_deepseek_fp8_block_scale=True,
                device=device,
            )
            for t in token_counts
        ]
        for prev_t, next_t, prev_ws, next_ws in zip(
            token_counts[:-1],
            token_counts[1:],
            ws_sizes[:-1],
            ws_sizes[1:],
            strict=True,
        ):
            assert next_ws >= prev_ws, (
                f"non-monotonic workspace for E={num_experts},k={top_k},H={hidden_size},"
                f"I={inter_size}: T={prev_t} ({prev_ws} B) > T={next_t} ({next_ws} B)"
            )

        alloc_ws = ws_sizes[token_counts.index(alloc_t)]
        workspace = torch.empty(alloc_ws, dtype=torch.uint8, device=device)
        w31_q, w31_s, w2_q, w2_s = _make_random_fp8_block_weights(
            num_experts, hidden_size, inter_size
        )
        max_run_t = max(run_ts)
        x_all = torch.randn(max_run_t, hidden_size, dtype=otype, device=device) * 0.5
        sel_all, rw_all = _make_random_routing(max_run_t, num_experts, top_k)
        assert rw_all is not None
        outputs = {}
        for t in run_ts:
            outputs[t] = _run_and_check_smallt(
                x_all[:t],
                sel_all[:t],
                rw_all[:t],
                w31_q,
                w31_s,
                w2_q,
                w2_s,
                workspace_buffer=workspace,
                label=f"monotonic E={num_experts} T={t} alloc_T={alloc_t}",
            )
        # Direct-vs-grouped parity on shared tokens using the same weights and routing.
        direct_t = run_ts[-2]
        grouped_t = run_ts[-1]
        _assert_per_token_close(
            outputs[direct_t],
            outputs[grouped_t][:direct_t],
            label=f"direct_vs_grouped E={num_experts} T={direct_t}_vs_{grouped_t}",
        )


@_SM90_FP8_BS_SMALLT_SKIP
def test_moe_fp8_block_scaling_smallt_large_scale_zero_dot_and_inf():
    otype = torch.bfloat16
    num_experts, hidden_size, inter_size = 2, 256, 256
    device = "cuda"

    w31_q = torch.zeros(
        num_experts, 2 * inter_size, hidden_size, dtype=torch.float16, device=device
    ).to(torch.float8_e4m3fn)
    w2_q = torch.zeros(
        num_experts, hidden_size, inter_size, dtype=torch.float16, device=device
    ).to(torch.float8_e4m3fn)
    w31_s = torch.ones(
        num_experts,
        2 * inter_size // 128,
        hidden_size // 128,
        dtype=torch.float32,
        device=device,
    )
    w2_s = torch.ones(
        num_experts,
        hidden_size // 128,
        inter_size // 128,
        dtype=torch.float32,
        device=device,
    )

    # Token 0 -> expert 0: FC1 sees amax=2^80 with w31_s=2^52 and opposing +/-1 weights across
    # lanes 0 and 1 (exact zero block dot product; scaling before block reduction would give NaN).
    # Token 1 -> expert 1: FC1 outputs 2^80 at inter indices 0 and 16 so FC2 sees amax=2^80 with
    # w2_s=2^52 and opposing +/-1 weights across lanes 0 and 1 (exact zero block dot product).
    fp8_pos1 = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device=device)
    fp8_neg1 = torch.tensor(-1.0, dtype=torch.float8_e4m3fn, device=device)
    x = torch.zeros(2, hidden_size, dtype=otype, device=device)
    x[0, 0] = float(2**80)
    x[0, 16] = float(2**80)
    w31_q[0, :, 0] = fp8_pos1
    w31_q[0, :, 16] = fp8_neg1
    w31_s[0].fill_(float(2**52))

    x[1, 0] = 1.0
    for idx in (0, 16):
        w31_q[1, idx, 0] = fp8_pos1
        w31_q[1, inter_size + idx, 0] = fp8_pos1
    w31_s[1].fill_(float(2**40))
    w2_q[1, :, 0] = fp8_pos1
    w2_q[1, :, 16] = fp8_neg1
    w2_s[1].fill_(float(2**52))

    sel = torch.tensor([[0], [1]], dtype=torch.int32, device=device)
    rw = torch.ones((2, 1), dtype=torch.float32, device=device)
    out = torch.empty_like(x)
    fused_moe.cutlass_fused_moe(
        x,
        sel,
        rw,
        w31_q,
        w2_q,
        otype,
        use_deepseek_fp8_block_scale=True,
        quant_scales=[w31_s, w2_s],
        output=out,
    )
    assert torch.isfinite(out).all(), f"unexpected non-finite output: {out}"
    assert torch.equal(out, torch.zeros_like(out))

    # +Inf activations must not silently saturate to finite 448.0.
    w31_ones = torch.ones(
        num_experts, 2 * inter_size, hidden_size, dtype=torch.float16, device=device
    ).to(torch.float8_e4m3fn)
    w2_ones = torch.ones(
        num_experts, hidden_size, inter_size, dtype=torch.float16, device=device
    ).to(torch.float8_e4m3fn)
    s_ones_31 = torch.ones_like(w31_s)
    s_ones_2 = torch.ones_like(w2_s)
    x_inf = torch.zeros(1, hidden_size, dtype=otype, device=device)
    x_inf[0, 0] = float("inf")
    out_inf = torch.empty_like(x_inf)
    fused_moe.cutlass_fused_moe(
        x_inf,
        sel[:1],
        rw[:1],
        w31_ones,
        w2_ones,
        otype,
        use_deepseek_fp8_block_scale=True,
        quant_scales=[s_ones_31, s_ones_2],
        output=out_inf,
    )
    assert not torch.isfinite(out_inf).all()


def quant_mxfp4_batches(a, num_experts):
    quant_a = []
    sfs = []
    for i in range(num_experts):
        a_fp4, a_sf = mxfp4_quantize(a[i].cuda())
        quant_a.append(a_fp4)
        sfs.append(a_sf)

    result_quant_a = torch.stack(quant_a)
    result_sfs = torch.stack(sfs)

    return result_quant_a, result_sfs


def quant_mxfp8_batches(a, num_experts):
    quant_a = []
    sfs = []
    for i in range(num_experts):
        a_fp8, a_sf = mxfp8_quantize(a[i].cuda(), True, 32)
        quant_a.append(a_fp8)
        sfs.append(a_sf)

    result_quant_a = torch.stack(quant_a)
    result_sfs = torch.stack(sfs)

    return result_quant_a, result_sfs


def pack_mxfp8_scales_u8_to_int32_batches(
    scale_u8: torch.Tensor, rows: int, cols: int
) -> torch.Tensor:
    num_experts = scale_u8.size(0)
    aligned_rows = ceil_div(rows, 128) * 128
    k_scales = cols // 32
    aligned_k_scales = ceil_div(k_scales, 4) * 4
    return (
        scale_u8.contiguous()
        .view(num_experts, aligned_rows, aligned_k_scales)
        .view(torch.int32)
        .contiguous()
    )


def dequant_mxfp4_batches(
    mat_fp4: torch.Tensor,
    scale_tensor: torch.Tensor,
):
    num_batches = mat_fp4.size(0)

    scale_tensor = scale_tensor.view(num_batches, -1)

    return torch.stack(
        [
            mxfp4_dequantize(mat_fp4[b, :, :], scale_tensor[b, :])
            for b in range(num_batches)
        ]
    )


def dequant_mxfp8_batches(
    mat_fp8: torch.Tensor,
    scale_tensor: torch.Tensor,
):
    num_batches = mat_fp8.size(0)

    scale_tensor = scale_tensor.view(num_batches, -1)

    return torch.stack(
        [
            mxfp8_dequantize_host(
                mat_fp8[b, :, :].cpu().view(torch.uint8),
                scale_tensor[b, :].cpu().view(torch.uint8).reshape(-1),
                True,
            )
            for b in range(num_batches)
        ]
    )


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("top_k", TOP_K_VALUES)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@pytest.mark.parametrize("otype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("alpha", "beta", "limit"), [(None, None, None), (0.5, 0.0, 7.0), (1.702, 1.0, 7.0)]
)
@pytest.mark.parametrize("use_autotune", [False, True])
@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] not in [10, 11, 12],
    reason="MXFP8xMXFP4 is only supported on SM100, SM110 and SM120/SM121",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_mxfp8_mxfp4(
    batch_size,
    hidden_size,
    num_experts,
    top_k,
    intermediate_size,
    otype,
    alpha,
    beta,
    limit,
    use_autotune,
):
    """
    Test MoE with MXFP8 activations and MXFP4 weights.
    Uses mxfp8_quantize for activations and fp4_quantize for weights.
    """
    # Skip invalid configurations
    if top_k > num_experts:
        pytest.skip(
            f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})"
        )

    torch.manual_seed(42)
    e = num_experts
    m = batch_size
    n = intermediate_size
    k = hidden_size

    x = torch.randn(m, k, dtype=otype).cuda()
    w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=otype) / 10
    w2 = torch.randn((e, k, n), device="cuda", dtype=otype) / 10

    mxfp8_x, mxfp8_x_sf = mxfp8_quantize(x, True, 32)

    mxfp4_w1, mxfp4_w1_scale = quant_mxfp4_batches(w1, e)
    mxfp4_w2, mxfp4_w2_scale = quant_mxfp4_batches(w2, e)

    router_logits = torch.randn(m, e, dtype=otype).cuda()
    routing_weights, selected_experts = compute_routing(router_logits, top_k)

    fake_input_scale = torch.ones(e, device=x.device)

    quant_scales = [
        mxfp4_w1_scale.view(torch.int32),
        fake_input_scale,
        mxfp4_w2_scale.view(torch.int32),
        fake_input_scale,
    ]

    flash_output = torch.zeros_like(x)

    if alpha is not None and limit is not None and beta is not None:
        alpha_t = torch.ones(e, device=x.device) * alpha
        limit_t = torch.ones(e, device=x.device) * limit
        beta_t = torch.ones(e, device=x.device) * beta
    else:
        alpha_t = None
        limit_t = None
        beta_t = None

    # Call cutlass_fused_moe with MXFP8 activations and MXFP4 weights
    with autotune(True) if use_autotune else nullcontext():
        _ = fused_moe.cutlass_fused_moe(
            mxfp8_x,
            selected_experts.to(torch.int),
            routing_weights,
            mxfp4_w1.contiguous().view(torch.long),
            mxfp4_w2.contiguous().view(torch.long),
            otype,
            swiglu_alpha=alpha_t,
            swiglu_limit=limit_t,
            swiglu_beta=beta_t,
            quant_scales=quant_scales,
            input_sf=mxfp8_x_sf,
            use_mxfp8_act_scaling=True,
            output=flash_output,
        )

    dq_mxfp8_x = (
        mxfp8_dequantize_host(
            mxfp8_x.cpu().view(torch.uint8),
            mxfp8_x_sf.cpu().view(torch.uint8).reshape(-1),
            True,
        )
        .cuda()
        .to(otype)
    )

    dq_mfxp4_w1 = (
        dequant_mxfp4_batches(
            mxfp4_w1.cpu().view(torch.uint8),
            mxfp4_w1_scale.cpu().view(torch.uint8).reshape(-1),
        )
        .cuda()
        .to(otype)
    )

    dq_mfxp4_w2 = (
        dequant_mxfp4_batches(
            mxfp4_w2.cpu().view(torch.uint8),
            mxfp4_w2_scale.cpu().view(torch.uint8).reshape(-1),
        )
        .cuda()
        .to(otype)
    )

    # Use original weights for reference computation
    ref_output = compute_with_experts(
        e,
        dq_mxfp8_x,
        dq_mfxp4_w1,
        dq_mfxp4_w2,
        selected_experts,
        routing_weights,
        alpha,
        beta,
        limit,
    )

    torch.testing.assert_close(ref_output, flash_output, rtol=1e-1, atol=1e-1)


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("top_k", TOP_K_VALUES)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@pytest.mark.parametrize("otype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("alpha", "beta", "limit"), [(None, None, None), (0.5, 0.0, 7.0), (1.702, 1.0, 7.0)]
)
# use_autotune=True is the regression coverage for issue #3558: the gemm
# profiler used to prepare per-tensor FP8 quant params and a null
# activation-SF buffer for MXFP8xMXFP8, crashing the tuning pass.
@pytest.mark.parametrize("use_autotune", [False, True])
@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] not in [10],
    reason="MXFP8xMXFP8 is only supported on SM100 for now",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_mxfp8_mxfp8(
    batch_size,
    hidden_size,
    num_experts,
    top_k,
    intermediate_size,
    otype,
    alpha,
    beta,
    limit,
    use_autotune,
):
    """Test MoE with MXFP8 activations and MXFP8 weights."""
    if top_k > num_experts:
        pytest.skip(
            f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})"
        )

    torch.manual_seed(42)
    e = num_experts
    m = batch_size
    n = intermediate_size
    k = hidden_size

    x = torch.randn(m, k, dtype=otype).cuda()
    w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=otype) / 10
    w2 = torch.randn((e, k, n), device="cuda", dtype=otype) / 10

    mxfp8_x, mxfp8_x_sf = mxfp8_quantize(x, True, 32)
    mxfp8_w1, mxfp8_w1_scale = quant_mxfp8_batches(w1, e)
    mxfp8_w2, mxfp8_w2_scale = quant_mxfp8_batches(w2, e)
    mxfp8_w1_scale_i32 = pack_mxfp8_scales_u8_to_int32_batches(mxfp8_w1_scale, 2 * n, k)
    mxfp8_w2_scale_i32 = pack_mxfp8_scales_u8_to_int32_batches(mxfp8_w2_scale, k, n)

    router_logits = torch.randn(m, e, dtype=otype).cuda()
    routing_weights, selected_experts = compute_routing(router_logits, top_k)

    fake_input_scale = torch.ones(e, device=x.device, dtype=torch.float32)
    quant_scales = [
        mxfp8_w1_scale_i32,
        fake_input_scale,
        mxfp8_w2_scale_i32,
        fake_input_scale,
    ]

    flash_output = torch.zeros_like(x)

    if alpha is not None and limit is not None and beta is not None:
        alpha_t = torch.ones(e, device=x.device) * alpha
        limit_t = torch.ones(e, device=x.device) * limit
        beta_t = torch.ones(e, device=x.device) * beta
    else:
        alpha_t = None
        limit_t = None
        beta_t = None

    with autotune(True) if use_autotune else nullcontext():
        _ = fused_moe.cutlass_fused_moe(
            mxfp8_x,
            selected_experts.to(torch.int),
            routing_weights,
            mxfp8_w1.contiguous(),
            mxfp8_w2.contiguous(),
            otype,
            swiglu_alpha=alpha_t,
            swiglu_limit=limit_t,
            swiglu_beta=beta_t,
            quant_scales=quant_scales,
            input_sf=mxfp8_x_sf,
            use_mxfp8_act_scaling=True,
            output=flash_output,
        )

    dq_mxfp8_x = (
        mxfp8_dequantize_host(
            mxfp8_x.cpu().view(torch.uint8),
            mxfp8_x_sf.cpu().view(torch.uint8).reshape(-1),
            True,
        )
        .cuda()
        .to(otype)
    )
    dq_mxfp8_w1 = dequant_mxfp8_batches(mxfp8_w1, mxfp8_w1_scale).cuda().to(otype)
    dq_mxfp8_w2 = dequant_mxfp8_batches(mxfp8_w2, mxfp8_w2_scale).cuda().to(otype)

    ref_output = compute_with_experts(
        e,
        dq_mxfp8_x,
        dq_mxfp8_w1,
        dq_mxfp8_w2,
        selected_experts,
        routing_weights,
        alpha,
        beta,
        limit,
    )

    torch.testing.assert_close(ref_output, flash_output, rtol=1e-1, atol=1e-1)


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] != 10,
    reason="MXFP8xMXFP8 activation epilogue fusion is only supported on SM10x",
)
@pytest.mark.parametrize("otype", [torch.float16, torch.bfloat16])
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_mxfp8_mxfp8_clamped_relu2_epilogue_identity(otype):
    """Isolate the fused activation and MXFP8 quantization from MoE routing.

    Identity FC1/FC2 weights make both GEMMs one-product copies.  A single
    expert with unit routing weight removes routing/finalize arithmetic.  The
    remaining comparison exercises bounded ReLU2 followed by MXFP8 block-scale
    generation in the GEMM1 epilogue.
    """
    e, m, n, k, top_k = 1, 32, 512, 512, 1
    clamp_scale = 16.0

    probe_values = torch.tensor(
        [
            -64.0,
            -32.0,
            -16.0,
            -8.0,
            -2.0,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            2.0,
            8.0,
            16.0,
            32.0,
            64.0,
        ],
        dtype=otype,
        device="cuda",
    )
    x = probe_values.repeat(ceil_div(m * k, probe_values.numel()))[: m * k].view(m, k)
    for row in range(m):
        x[row] = torch.roll(x[row], shifts=row)

    identity = torch.eye(k, dtype=otype, device="cuda")
    w1 = identity.unsqueeze(0).contiguous()
    w2 = identity.unsqueeze(0).contiguous()

    mxfp8_x, mxfp8_x_sf = mxfp8_quantize(x, True, 32)
    mxfp8_w1, mxfp8_w1_scale = quant_mxfp8_batches(w1, e)
    mxfp8_w2, mxfp8_w2_scale = quant_mxfp8_batches(w2, e)
    mxfp8_w1_scale_i32 = pack_mxfp8_scales_u8_to_int32_batches(mxfp8_w1_scale, n, k)
    mxfp8_w2_scale_i32 = pack_mxfp8_scales_u8_to_int32_batches(mxfp8_w2_scale, k, n)

    selected_experts = torch.zeros((m, top_k), dtype=torch.int32, device="cuda")
    routing_weights = torch.ones((m, top_k), dtype=torch.float32, device="cuda")
    fake_input_scale = torch.ones(e, dtype=torch.float32, device="cuda")
    limits = torch.tensor([clamp_scale], dtype=torch.float32, device="cuda")
    flash_output = torch.zeros_like(x)

    def run_fused_moe():
        fused_moe.cutlass_fused_moe(
            mxfp8_x,
            selected_experts,
            routing_weights,
            mxfp8_w1,
            mxfp8_w2,
            otype,
            clamped_relu2_limit=limits,
            quant_scales=[
                mxfp8_w1_scale_i32,
                fake_input_scale,
                mxfp8_w2_scale_i32,
                fake_input_scale,
            ],
            input_sf=mxfp8_x_sf,
            use_mxfp8_act_scaling=True,
            activation_type=ActivationType.ClampedRelu2,
            use_fused_finalize=False,
            output=flash_output,
        )

    with autotune(True):
        run_fused_moe()
        first_output = flash_output.clone()
        flash_output.fill_(float("nan"))
        run_fused_moe()
    torch.testing.assert_close(first_output, flash_output, rtol=0.0, atol=0.0)

    dq_x = (
        mxfp8_dequantize_host(
            mxfp8_x.cpu().view(torch.uint8),
            mxfp8_x_sf.cpu().view(torch.uint8).reshape(-1),
            True,
        )
        .cuda()
        .float()
    )
    dq_w1 = dequant_mxfp8_batches(mxfp8_w1, mxfp8_w1_scale).cuda().float()
    dq_w2 = dequant_mxfp8_batches(mxfp8_w2, mxfp8_w2_scale).cuda().float()

    pre_activation = dq_x @ dq_w1[0].t()
    activated = (
        clamp_scale * torch.tanh(torch.relu(pre_activation) / clamp_scale)
    ).square()
    activated_q, activated_sf = mxfp8_quantize(
        activated.contiguous(),
        is_sf_swizzled_layout=True,
        alignment=32,
        backend="cute-dsl",
    )
    activated_dq = (
        mxfp8_dequantize_host(
            activated_q.cpu().view(torch.uint8),
            activated_sf.cpu().view(torch.uint8).reshape(-1),
            True,
        )
        .cuda()
        .float()
    )
    ref_output = (activated_dq @ dq_w2[0].t()).to(otype)

    torch.testing.assert_close(ref_output, flash_output, rtol=0.0, atol=0.0)


def dequant_mxfp4_batches_host(
    mat_fp4: torch.Tensor,
    scale_tensor: torch.Tensor,
):
    return torch.stack(
        [
            mxfp4_dequantize_host(mat_fp4[b, :, :], scale_tensor[b, :, :])
            for b in range(mat_fp4.size(0))
        ]
    )


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("top_k", TOP_K_VALUES)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@pytest.mark.parametrize(
    ("alpha", "beta", "limit"), [(None, None, None), (0.5, 0.0, 7.0), (1.702, 1.0, 7.0)]
)
@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] != 9,
    reason="BF16xMXFP4 is only supported on SM90",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_bf16_mxfp4(
    batch_size,
    hidden_size,
    num_experts,
    top_k,
    intermediate_size,
    alpha,
    beta,
    limit,
):
    """
    Test MoE with bf16 activations and MXFP4 weights.
    Uses bf16 for activations and fp4_quantize for weights.
    """
    # Skip invalid configurations
    if top_k > num_experts:
        pytest.skip(
            f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})"
        )

    torch.manual_seed(42)
    e = num_experts
    m = batch_size
    n = intermediate_size
    k = hidden_size

    x = torch.randn(m, k, dtype=torch.bfloat16).cuda()
    w1 = torch.randint(0, 256, (e, 2 * n, k // 2), device="cuda", dtype=torch.uint8)
    w2 = torch.randint(0, 256, (e, k, n // 2), device="cuda", dtype=torch.uint8)

    w1_scale = torch.randint(
        118, 123, (e, 2 * n, k // 32), device="cuda", dtype=torch.uint8
    )
    w2_scale = torch.randint(
        118, 123, (e, k, n // 32), device="cuda", dtype=torch.uint8
    )

    router_logits = torch.randn(m, e, dtype=torch.bfloat16).cuda()
    routing_weights, selected_experts = compute_routing(router_logits, top_k)

    flash_output = torch.zeros_like(x)

    if alpha is not None and limit is not None and beta is not None:
        alpha_t = torch.ones(e, device=x.device) * alpha
        limit_t = torch.ones(e, device=x.device) * limit
        beta_t = torch.ones(e, device=x.device) * beta
    else:
        alpha_t = None
        limit_t = None
        beta_t = None

    pad_size = hidden_size - x.shape[1]
    x_pad = torch.nn.functional.pad(x, (0, pad_size))

    # SM90 mixed-input path reads weights / scales in an interleaved byte
    # layout (see ``interleave_moe_{weights,scales}_for_sm90_mixed_gemm``
    # and the LDSM + LUT pipeline ported from TRT-LLM PR #12451). Raw
    # weights produce stale output.
    w1_il = fused_moe.interleave_moe_weights_for_sm90_mixed_gemm(
        w1.contiguous().view(torch.uint8), "fp4"
    )
    w2_il = fused_moe.interleave_moe_weights_for_sm90_mixed_gemm(
        w2.contiguous().view(torch.uint8), "fp4"
    )
    w1_scale_il = fused_moe.interleave_moe_scales_for_sm90_mixed_gemm(w1_scale)
    w2_scale_il = fused_moe.interleave_moe_scales_for_sm90_mixed_gemm(w2_scale)

    quant_scales = [
        w1_scale_il.view(torch.int32),
        w2_scale_il.view(torch.int32),
    ]

    # Call cutlass_fused_moe with BF16 activations and MXFP4 weights
    _ = fused_moe.cutlass_fused_moe(
        x_pad,
        selected_experts.to(torch.int),
        routing_weights,
        w1_il,
        w2_il,
        torch.bfloat16,
        swiglu_alpha=alpha_t,
        swiglu_limit=limit_t,
        swiglu_beta=beta_t,
        quant_scales=quant_scales,
        use_w4_group_scaling=True,
        output=flash_output,
    )

    dq_mfxp4_w1 = _dequant_mxfp4_on_device(w1, w1_scale)
    dq_mfxp4_w2 = _dequant_mxfp4_on_device(w2, w2_scale)

    # Use original weights for reference computation
    ref_output = compute_with_experts(
        e,
        x,
        dq_mfxp4_w1,
        dq_mfxp4_w2,
        selected_experts,
        routing_weights,
        alpha,
        beta,
        limit,
    )

    torch.testing.assert_close(ref_output, flash_output, rtol=1e-1, atol=1e-1)


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("top_k", TOP_K_VALUES)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_SIZES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_autotune", [False, True])
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_w4a8(
    batch_size: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    dtype: torch.dtype,
    use_autotune: bool,
):
    """Test MoE with W4A8 quantization (INT4 weights, FP8 activations)."""
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("W4A8 is only supported on SM90")
    if top_k > num_experts:
        pytest.skip("top_k must be <= num_experts")

    torch.manual_seed(42)
    group_size = 128
    e = num_experts
    m = batch_size
    n = intermediate_size
    k = hidden_size
    affine_coeff = 0.005

    x = torch.randn(m, k, dtype=dtype, device="cuda")
    router_logits = torch.randn(m, e, dtype=dtype, device="cuda")
    w1_weight = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device="cuda")
    w2_weight = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, device="cuda")
    w3_weight = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device="cuda")

    # per group weight
    w1_scale = (
        torch.randn(e, n, k // group_size, dtype=dtype, device="cuda") * affine_coeff
    )
    w2_scale = (
        torch.randn(e, k, n // group_size, dtype=dtype, device="cuda") * affine_coeff
    )
    w3_scale = (
        torch.randn(e, n, k // group_size, dtype=dtype, device="cuda") * affine_coeff
    )

    # The current W4A8 contract shares prequant scales across experts.
    w1_pre_quant_scale = torch.rand(k, dtype=dtype, device="cuda") * 0.1 + 0.95
    w2_pre_quant_scale = torch.rand(n, dtype=dtype, device="cuda") * 0.1 + 0.95
    w3_pre_quant_scale = torch.rand(k, dtype=dtype, device="cuda") * 0.1 + 0.95

    input_scale = torch.rand(1, dtype=torch.float32, device="cuda") * 0.2 + 0.1
    weight_scale_2 = torch.ones(e, 1, dtype=torch.float32, device="cuda")

    fc1_weights = torch.cat([w3_weight, w1_weight], dim=1)
    fc2_weights = w2_weight

    # Weight byte interleave required by the SM90 mixed-input GEMM
    # (ported from TRT-LLM PR #12451). Scale reshape+permute is done below.
    fc1_weights_il = fused_moe.interleave_moe_weights_for_sm90_mixed_gemm(
        fc1_weights.contiguous().view(torch.uint8), "int4"
    )
    fc2_weights_il = fused_moe.interleave_moe_weights_for_sm90_mixed_gemm(
        fc2_weights.contiguous().view(torch.uint8), "int4"
    )

    w3_w1_scales = torch.cat([w3_scale, w1_scale], dim=1)

    # act scales
    w3_w1_pre_quant_max = torch.max(w1_pre_quant_scale, w3_pre_quant_scale)
    w3_w1_input_scale_max = input_scale.max()
    fc31_act_scale = (w3_w1_pre_quant_max / w3_w1_input_scale_max).to(dtype)
    fc2_act_scale = (w2_pre_quant_scale / input_scale).to(dtype)

    fc31_alpha = (weight_scale_2.squeeze(-1) * w3_w1_input_scale_max).float()
    fc2_alpha = (weight_scale_2.squeeze(-1) * input_scale.squeeze(-1)).float()

    zero_1 = torch.empty(0, dtype=dtype, device="cuda")
    zero_2 = torch.empty(0, dtype=dtype, device="cuda")

    # SM90 mixed-input kernels read INT4 weight scales as bf16 bit patterns in
    # folded 64x128 scale blocks.
    w3_w1_scales_out = fused_moe.interleave_moe_scales_for_sm90_mixed_gemm(
        w3_w1_scales.to(torch.bfloat16).view(dtype), group_size
    )
    w2_scales_out = fused_moe.interleave_moe_scales_for_sm90_mixed_gemm(
        w2_scale.to(torch.bfloat16).view(dtype), group_size
    )
    fc31_act_out = fc31_act_scale.to(torch.bfloat16).view(dtype)
    fc2_act_out = fc2_act_scale.to(torch.bfloat16).view(dtype)

    quant_scales = (
        w3_w1_scales_out,
        w2_scales_out,
        fc31_act_out,
        fc2_act_out,
        zero_1,
        zero_2,
        fc31_alpha,
        fc2_alpha,
    )

    routing_weights, selected_experts = compute_routing(router_logits, top_k)
    selected_experts_int32 = selected_experts.to(torch.int32)

    flash_output = torch.zeros_like(x)
    with autotune(True) if use_autotune else nullcontext():
        _ = fused_moe.cutlass_fused_moe(
            x,
            selected_experts_int32,
            routing_weights,
            fc1_weights_il,
            fc2_weights_il,
            dtype,
            quant_scales=quant_scales,
            use_w4_group_scaling=True,
            output=flash_output,
            use_packed_weights=True,
        )

    w31_weight_list = []
    w2_weight_list = []

    for e_idx in range(num_experts):
        w1_w = w1_weight[e_idx]  # [N, K//2]
        w3_w = w3_weight[e_idx]  # [N, K//2]
        w2_w = w2_weight[e_idx]  # [K, N//2]
        w1_s = w1_scale[e_idx]  # [N, K//group_size]
        w3_s = w3_scale[e_idx]  # [N, K//group_size]
        w2_s = w2_scale[e_idx]  # [K, N//group_size]
        ws2 = weight_scale_2[e_idx]  # [1]

        # dequant w1 and w3: [N, K//2] -> [N, K]
        w1_dequant = dequantize_int4_to_dtype(w1_w, w1_s, group_size, dtype, ws2)
        w3_dequant = dequantize_int4_to_dtype(w3_w, w3_s, group_size, dtype, ws2)

        # dequant w2: [K, N//2] -> [K, N]
        w2_dequant = dequantize_int4_to_dtype(w2_w, w2_s, group_size, dtype, ws2)

        w31 = torch.cat([w3_dequant, w1_dequant], dim=0)  # [2N, K]

        w31_weight_list.append(w31)
        w2_weight_list.append(w2_dequant)

    w31_weight_dequant = torch.stack(w31_weight_list, dim=0)  # [e, 2N, K]
    w2_weight_dequant = torch.stack(w2_weight_list, dim=0)  # [e, K, N]

    input_scale_for_ref = torch.full(
        (num_experts,),
        input_scale.item(),
        dtype=input_scale.dtype,
        device=input_scale.device,
    )
    ref_output = torch_moe_w4a8(
        num_experts,
        x,
        w31_weight_dequant,
        w2_weight_dequant,
        selected_experts,
        routing_weights,
        fc1_input_scale=input_scale_for_ref,
        fc2_input_scale=input_scale_for_ref,
        fc1_pre_quant_scale=torch.max(w1_pre_quant_scale, w3_pre_quant_scale),
        fc2_pre_quant_scale=w2_pre_quant_scale,
        fc1_weight_scale_2=weight_scale_2.squeeze(-1),
        fc2_weight_scale_2=weight_scale_2.squeeze(-1),
    )
    torch.testing.assert_close(ref_output, flash_output, rtol=1e-2, atol=1e-1)


@pytest.mark.skipif(
    not is_sm100a_supported(torch.device("cuda")),
    reason="NVFP4 is only supported on SM100+",
)
@_CUTLASS_MOE_ARCH_SKIP
@pytest.mark.parametrize("hidden_size", [128, 96, 160])
def test_moe_nvfp4_unswizzled_input_sf(hidden_size):
    """Test cutlass_fused_moe with swizzled_input_sf=False (linear layout input_sf).

    In FP4 allgather/alltoall scenarios, the input scaling factors received after
    communication are in linear layout (not swizzled). This test verifies that
    passing swizzled_input_sf=False produces the same output as first swizzling
    the input_sf and passing swizzled_input_sf=True.

    hidden_size 96 and 160 are not multiples of 64: the kernel pads its own
    scale-factor block to 64 columns, while a linear input row keeps
    hidden_size / 16 scale factors.
    """
    torch.manual_seed(42)
    batch_size = 32
    intermediate_size = 128
    num_experts = 4
    top_k = 2
    otype = torch.float16
    quant_blocksize = 16

    def round_up(x, y):
        return (x + y - 1) // y * y

    e = num_experts
    m = batch_size
    n = intermediate_size
    k = hidden_size
    w1_n = 2 * n  # Swiglu

    w1 = torch.randn((e, w1_n, k), device="cuda", dtype=otype) / 10
    w2 = torch.randn((e, k, n), device="cuda", dtype=otype) / 10

    sf_w1_2n = round_up(w1_n, 128)
    sf_w1_k = round_up(k // quant_blocksize, 4)
    sf_w2_k = round_up(k, 128)
    sf_w2_n = round_up(n // quant_blocksize, 4)

    w1_blockscale = torch.empty(
        (e, sf_w1_2n, sf_w1_k), device="cuda", dtype=torch.float8_e4m3fn
    )
    w2_blockscale = torch.empty(
        (e, sf_w2_k, sf_w2_n), device="cuda", dtype=torch.float8_e4m3fn
    )
    w1_q = torch.empty((e, w1_n, k // 2), device="cuda", dtype=torch.uint8)
    w2_q = torch.empty((e, k, n // 2), device="cuda", dtype=torch.uint8)
    w1_gs = torch.empty((e,), device="cuda", dtype=torch.float32)
    w2_gs = torch.empty((e,), device="cuda", dtype=torch.float32)

    for expert in range(e):
        w1_amax = torch.abs(w1[expert]).max().to(torch.float32)
        w2_amax = torch.abs(w2[expert]).max().to(torch.float32)
        w1_gs[expert] = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / w1_amax
        w2_gs[expert] = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / w2_amax
        w1_q[expert], w1_blockscale[expert] = fp4_quantize(w1[expert], w1_gs[expert])
        w2_q[expert], w2_blockscale[expert] = fp4_quantize(w2[expert], w2_gs[expert])

    x = torch.randn(m, k, dtype=otype).cuda()
    a1_gs = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    a2_gs = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    router_logits = torch.randn(m, e, dtype=otype).cuda()
    routing_weights, selected_experts = compute_routing(router_logits, top_k)

    quant_scales = [
        a1_gs,
        w1_blockscale.view(torch.int32),
        1.0 / (a1_gs * w1_gs),
        a2_gs,
        w2_blockscale.view(torch.int32),
        1.0 / (a2_gs * w2_gs),
    ]

    # Quantize input with swizzled layout (default)
    hidden_states_swizzled, input_sf_swizzled = fp4_quantize(
        x, a1_gs, is_sf_swizzled_layout=True
    )
    # Quantize input with linear layout (as received after allgather/alltoall)
    hidden_states_linear, input_sf_linear = fp4_quantize(
        x, a1_gs, is_sf_swizzled_layout=False
    )

    # Both quantizations should produce the same quantized values
    assert torch.equal(hidden_states_swizzled, hidden_states_linear)
    # The SF buffers must differ — otherwise the test would pass trivially
    # even if fp4_quantize ignored is_sf_swizzled_layout
    assert not torch.equal(input_sf_swizzled, input_sf_linear), (
        "input_sf_swizzled and input_sf_linear should have different layouts"
    )

    output_swizzled = torch.zeros(m, k, dtype=otype, device="cuda")
    output_linear = torch.zeros(m, k, dtype=otype, device="cuda")

    # swizzled_input_sf=True with swizzled input_sf (default behavior)
    fused_moe.cutlass_fused_moe(
        hidden_states_swizzled,
        selected_experts.to(torch.int),
        routing_weights,
        w1_q.contiguous().view(torch.long),
        w2_q.contiguous().view(torch.long),
        otype,
        quant_scales=quant_scales,
        input_sf=input_sf_swizzled,
        swizzled_input_sf=True,
        output=output_swizzled,
    )

    # swizzled_input_sf=False with linear input_sf (post-allgather scenario)
    fused_moe.cutlass_fused_moe(
        hidden_states_linear,
        selected_experts.to(torch.int),
        routing_weights,
        w1_q.contiguous().view(torch.long),
        w2_q.contiguous().view(torch.long),
        otype,
        quant_scales=quant_scales,
        input_sf=input_sf_linear,
        swizzled_input_sf=False,
        output=output_linear,
    )

    torch.testing.assert_close(output_swizzled, output_linear, rtol=1e-3, atol=1e-3)


def _build_prequantized_nvfp4_moe_case(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    otype: torch.dtype = torch.bfloat16,
    seed: int = 0,
):
    """Build pre-quantized NVFP4 MoE inputs (both swizzled and linear SF) and weights."""
    torch.manual_seed(seed)
    quant_blocksize = 16
    round_up = lambda val, align: (val + align - 1) // align * align

    w1_n = 2 * intermediate_size
    w1 = (
        torch.randn((num_experts, w1_n, hidden_size), device="cuda", dtype=otype) * 0.05
    )
    w2 = (
        torch.randn(
            (num_experts, hidden_size, intermediate_size), device="cuda", dtype=otype
        )
        * 0.05
    )

    sf_w1_2n = round_up(w1_n, 128)
    sf_w1_k = round_up(hidden_size // quant_blocksize, 4)
    sf_w2_k = round_up(hidden_size, 128)
    sf_w2_n = round_up(intermediate_size // quant_blocksize, 4)

    w1_bs = torch.empty(
        (num_experts, sf_w1_2n, sf_w1_k), device="cuda", dtype=torch.float8_e4m3fn
    )
    w2_bs = torch.empty(
        (num_experts, sf_w2_k, sf_w2_n), device="cuda", dtype=torch.float8_e4m3fn
    )
    w1_q = torch.empty(
        (num_experts, w1_n, hidden_size // 2), device="cuda", dtype=torch.uint8
    )
    w2_q = torch.empty(
        (num_experts, hidden_size, intermediate_size // 2),
        device="cuda",
        dtype=torch.uint8,
    )
    w1_gs = torch.empty((num_experts,), device="cuda", dtype=torch.float32)
    w2_gs = torch.empty((num_experts,), device="cuda", dtype=torch.float32)

    for expert in range(num_experts):
        w1_amax = w1[expert].abs().max().float().clamp_min(1e-6)
        w2_amax = w2[expert].abs().max().float().clamp_min(1e-6)
        w1_gs[expert] = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / w1_amax
        w2_gs[expert] = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / w2_amax
        w1_q[expert], w1_bs[expert] = fp4_quantize(w1[expert], w1_gs[expert])
        w2_q[expert], w2_bs[expert] = fp4_quantize(w2[expert], w2_gs[expert])

    x = torch.randn((num_tokens, hidden_size), device="cuda", dtype=otype)
    a1_gs = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    a2_gs = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    x_q_swiz, x_sf_swiz = fp4_quantize(x, a1_gs, is_sf_swizzled_layout=True)
    x_q_lin, x_sf_lin = fp4_quantize(x, a1_gs, is_sf_swizzled_layout=False)
    assert torch.equal(x_q_swiz, x_q_lin)

    quant_scales = [
        a1_gs,
        w1_bs.view(torch.int32),
        1.0 / (a1_gs * w1_gs),
        a2_gs,
        w2_bs.view(torch.int32),
        1.0 / (a2_gs * w2_gs),
    ]
    return {
        "x": x,
        "x_q": x_q_swiz,
        "x_sf_swiz": x_sf_swiz,
        "x_sf_lin": x_sf_lin,
        "w1_q": w1_q.contiguous().view(torch.long),
        "w2_q": w2_q.contiguous().view(torch.long),
        "w1_q_u8": w1_q,
        "w2_q_u8": w2_q,
        "w1_bs": w1_bs,
        "w2_bs": w2_bs,
        "w1_gs": w1_gs,
        "w2_gs": w2_gs,
        "a1_gs": a1_gs,
        "a2_gs": a2_gs,
        "quant_scales": quant_scales,
        "otype": otype,
    }


def _nvfp4_two_step_num_tokens(top_k: int) -> int:
    """Return a token count that forces every CTA in expandPrequantizedFp4RowsKernel to run >= 2 steps."""
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    threads_per_block = 256
    max_blocks_per_sm = props.max_threads_per_multi_processor // threads_per_block
    max_grid = props.multi_processor_count * max_blocks_per_sm
    # Strictly more than threads_per_block rows per CTA at maximum occupancy.
    expanded_rows = max_grid * (threads_per_block + 8)
    return math.ceil(expanded_rows / top_k)


@pytest.mark.skipif(
    not is_sm100a_supported(torch.device("cuda"))
    and not is_sm12x_supported(torch.device("cuda")),
    reason="NVFP4 is only supported on SM100+",
)
@_CUTLASS_MOE_ARCH_SKIP
@pytest.mark.parametrize(
    "swizzled_input_sf", [True, False], ids=["swizzled_sf", "linear_sf"]
)
@pytest.mark.parametrize("num_tokens", [1, 3, 8192, "two_steps_per_block"])
def test_moe_nvfp4_prequantized_skewed_routing(num_tokens, swizzled_input_sf):
    """Test pre-quantized NVFP4 row expansion with skewed routing, empty experts, and multi-step CTAs."""
    num_experts, top_k, hidden_size, intermediate_size = 64, 4, 256, 256
    single_row_tokens = ((7, 3), (15, 5))
    if num_tokens == "two_steps_per_block":
        num_tokens = _nvfp4_two_step_num_tokens(top_k)

    case = _build_prequantized_nvfp4_moe_case(
        num_tokens,
        hidden_size,
        intermediate_size,
        num_experts,
        otype=torch.bfloat16,
        seed=0,
    )

    # 7/8 of tokens route to experts 0, 7, 8, 40; others route to 41-63 except tokens 7 and 15
    # which send a single row each to experts 3 and 5. Experts 1, 2, 4, 6, 9-39 receive 0 rows.
    router_logits = torch.randn(
        (num_tokens, num_experts), device="cuda", dtype=torch.bfloat16
    )
    token = torch.arange(num_tokens, device="cuda")
    hot = token % 8 != 7
    router_logits[
        hot.nonzero().flatten()[:, None], torch.tensor([0, 7, 8, 40], device="cuda")
    ] += 20.0
    router_logits[
        (~hot).nonzero().flatten()[:, None], torch.arange(41, 64, device="cuda")
    ] += 20.0
    for single_token, expert in single_row_tokens:
        if single_token < num_tokens:
            router_logits[single_token, expert] += 40.0

    routing_weights, selected_experts = compute_routing(router_logits, top_k)
    counts = torch.bincount(selected_experts.flatten(), minlength=num_experts)
    if num_tokens >= 8192:
        empty_experts = [1, 2, 4, 6, *range(9, 40)]
        assert counts[empty_experts].sum() == 0
        assert counts[3] == 1 and counts[5] == 1

    x_sf = case["x_sf_swiz"] if swizzled_input_sf else case["x_sf_lin"]
    output = torch.empty((num_tokens, hidden_size), device="cuda", dtype=case["otype"])
    fused_moe.cutlass_fused_moe(
        case["x_q"],
        selected_experts.to(torch.int),
        routing_weights,
        case["w1_q"],
        case["w2_q"],
        case["otype"],
        quant_scales=case["quant_scales"],
        input_sf=x_sf,
        swizzled_input_sf=swizzled_input_sf,
        output=output,
    )
    assert torch.isfinite(output).all()

    # Cross-check swizzled vs linear layout bitwise on the same quantized input.
    other_sf = case["x_sf_lin"] if swizzled_input_sf else case["x_sf_swiz"]
    other_output = torch.empty_like(output)
    fused_moe.cutlass_fused_moe(
        case["x_q"],
        selected_experts.to(torch.int),
        routing_weights,
        case["w1_q"],
        case["w2_q"],
        case["otype"],
        quant_scales=case["quant_scales"],
        input_sf=other_sf,
        swizzled_input_sf=not swizzled_input_sf,
        output=other_output,
    )
    torch.testing.assert_close(output, other_output, rtol=0, atol=0)

    # Check dequantized reference on representative rows (all rows when small, plus single-row expert tokens).
    if num_tokens <= 8192:
        check_rows = (
            list(range(num_tokens))
            if num_tokens <= 32
            else [0, 1, 7, 15, 255, 256, num_tokens - 1]
        )
    else:
        check_rows = [0, 7, 15, 256, num_tokens // 2, num_tokens - 1]
    a_dequant = dequantize_nvfp4_to_dtype(
        case["x_q"],
        case["x_sf_swiz"],
        case["a1_gs"],
        dtype=case["otype"],
        device="cuda",
        block_size=16,
    )
    w1_d = torch.empty(
        (num_experts, 2 * intermediate_size, hidden_size),
        device="cuda",
        dtype=case["otype"],
    )
    w2_d = torch.empty(
        (num_experts, hidden_size, intermediate_size),
        device="cuda",
        dtype=case["otype"],
    )
    for e_idx in range(num_experts):
        w1_d[e_idx] = dequantize_nvfp4_to_dtype(
            case["w1_q_u8"][e_idx],
            case["w1_bs"][e_idx],
            case["w1_gs"][e_idx],
            dtype=case["otype"],
            device="cuda",
            block_size=16,
        )
        w2_d[e_idx] = dequantize_nvfp4_to_dtype(
            case["w2_q_u8"][e_idx],
            case["w2_bs"][e_idx],
            case["w2_gs"][e_idx],
            dtype=case["otype"],
            device="cuda",
            block_size=16,
        )
    idx = torch.tensor(check_rows, device="cuda")
    ref_sub = torch_moe_nvfp4(
        a_dequant[idx],
        w1_d,
        w2_d,
        top_k,
        routing_weights[idx],
        selected_experts[idx],
        ActivationType.Swiglu,
    )
    torch.testing.assert_close(
        output[idx].float(), ref_sub.float(), rtol=1e-1, atol=1e-1
    )


@pytest.mark.skipif(
    not is_sm100a_supported(torch.device("cuda"))
    and not is_sm12x_supported(torch.device("cuda")),
    reason="NVFP4 is only supported on SM100+",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_nvfp4_prequantized_partial_sf_group_empty_expert():
    """Pre-quantized NVFP4 rows ending in a partial 4-SF group with an empty expert between active ones."""
    num_experts, hidden_size, intermediate_size, num_tokens = 4, 96, 128, 300
    case = _build_prequantized_nvfp4_moe_case(
        num_tokens,
        hidden_size,
        intermediate_size,
        num_experts,
        otype=torch.bfloat16,
        seed=0,
    )
    selected = (
        torch.arange(num_tokens, device="cuda", dtype=torch.int32) % 2 * 2
    ).unsqueeze(1)
    assert torch.bincount(selected.flatten(), minlength=num_experts).tolist() == [
        150,
        0,
        150,
        0,
    ]
    weights = torch.ones((num_tokens, 1), device="cuda", dtype=torch.float32)

    out_swiz = torch.empty(
        (num_tokens, hidden_size), device="cuda", dtype=case["otype"]
    )
    out_lin = torch.empty((num_tokens, hidden_size), device="cuda", dtype=case["otype"])
    for swiz, x_sf, out in (
        (True, case["x_sf_swiz"], out_swiz),
        (False, case["x_sf_lin"], out_lin),
    ):
        fused_moe.cutlass_fused_moe(
            case["x_q"],
            selected,
            weights,
            case["w1_q"],
            case["w2_q"],
            case["otype"],
            quant_scales=case["quant_scales"],
            input_sf=x_sf,
            swizzled_input_sf=swiz,
            output=out,
        )

    assert torch.isfinite(out_swiz).all()
    torch.testing.assert_close(out_lin, out_swiz, rtol=0, atol=0)

    a_dequant = dequantize_nvfp4_to_dtype(
        case["x_q"],
        case["x_sf_swiz"],
        case["a1_gs"],
        dtype=case["otype"],
        device="cuda",
        block_size=16,
    )
    w1_d = torch.empty(
        (num_experts, 2 * intermediate_size, hidden_size),
        device="cuda",
        dtype=case["otype"],
    )
    w2_d = torch.empty(
        (num_experts, hidden_size, intermediate_size),
        device="cuda",
        dtype=case["otype"],
    )
    for e_idx in range(num_experts):
        w1_d[e_idx] = dequantize_nvfp4_to_dtype(
            case["w1_q_u8"][e_idx],
            case["w1_bs"][e_idx],
            case["w1_gs"][e_idx],
            dtype=case["otype"],
            device="cuda",
            block_size=16,
        )
        w2_d[e_idx] = dequantize_nvfp4_to_dtype(
            case["w2_q_u8"][e_idx],
            case["w2_bs"][e_idx],
            case["w2_gs"][e_idx],
            dtype=case["otype"],
            device="cuda",
            block_size=16,
        )
    ref_out = torch_moe_nvfp4(
        a_dequant, w1_d, w2_d, 1, weights, selected, ActivationType.Swiglu
    )
    torch.testing.assert_close(out_swiz.float(), ref_out.float(), rtol=1e-1, atol=1e-1)


@pytest.mark.skipif(
    not is_sm100a_supported(torch.device("cuda"))
    and not is_sm12x_supported(torch.device("cuda")),
    reason="NVFP4 is only supported on SM100+",
)
@_CUTLASS_MOE_ARCH_SKIP
@pytest.mark.parametrize(
    "swizzled_input_sf", [True, False], ids=["swizzled_sf", "linear_sf"]
)
@pytest.mark.parametrize("num_experts", [1, 4])
def test_moe_nvfp4_prequantized_per_expert_fc1_act_scale(
    num_experts, swizzled_input_sf
):
    """Pre-quantized NVFP4 accepts a broadcast [num_experts] FC1 activation scale matching scalar."""
    hidden_size, intermediate_size, num_tokens = 128, 128, 64
    case = _build_prequantized_nvfp4_moe_case(
        num_tokens,
        hidden_size,
        intermediate_size,
        num_experts,
        otype=torch.bfloat16,
        seed=0,
    )
    selected = (
        torch.arange(num_tokens, device="cuda", dtype=torch.int32) % num_experts
    ).unsqueeze(1)
    weights = torch.ones((num_tokens, 1), device="cuda", dtype=torch.float32)
    x_sf = case["x_sf_swiz"] if swizzled_input_sf else case["x_sf_lin"]

    per_expert_scales = list(case["quant_scales"])
    per_expert_scales[0] = case["a1_gs"].repeat(num_experts)

    out_per_expert = torch.empty(
        (num_tokens, hidden_size), device="cuda", dtype=case["otype"]
    )
    out_scalar = torch.empty_like(out_per_expert)
    fused_moe.cutlass_fused_moe(
        case["x_q"],
        selected,
        weights,
        case["w1_q"],
        case["w2_q"],
        case["otype"],
        quant_scales=case["quant_scales"],
        input_sf=x_sf,
        swizzled_input_sf=swizzled_input_sf,
        output=out_scalar,
    )
    fused_moe.cutlass_fused_moe(
        case["x_q"],
        selected,
        weights,
        case["w1_q"],
        case["w2_q"],
        case["otype"],
        quant_scales=per_expert_scales,
        input_sf=x_sf,
        swizzled_input_sf=swizzled_input_sf,
        output=out_per_expert,
    )
    assert torch.isfinite(out_per_expert).all()
    torch.testing.assert_close(out_per_expert, out_scalar, rtol=0, atol=0)


@pytest.mark.skipif(
    not is_sm100a_supported(torch.device("cuda"))
    and not is_sm12x_supported(torch.device("cuda")),
    reason="NVFP4 is only supported on SM100+",
)
@_CUTLASS_MOE_ARCH_SKIP
@pytest.mark.parametrize("misaligned", ["rows", "scale_factors"])
def test_moe_nvfp4_prequantized_misaligned_input_raises(misaligned):
    """Pre-quantized NVFP4 row expansion rejects misaligned row/SF pointers cleanly on host."""
    num_experts, top_k, hidden_size, intermediate_size, num_tokens = 8, 2, 512, 512, 16
    case = _build_prequantized_nvfp4_moe_case(
        num_tokens,
        hidden_size,
        intermediate_size,
        num_experts,
        otype=torch.bfloat16,
        seed=0,
    )
    router_logits = torch.randn(
        (num_tokens, num_experts), device="cuda", dtype=case["otype"]
    )
    routing_weights, selected_experts = compute_routing(router_logits, top_k)

    def run(x_q, x_sf):
        out = torch.empty((num_tokens, hidden_size), device="cuda", dtype=case["otype"])
        fused_moe.cutlass_fused_moe(
            x_q,
            selected_experts.to(torch.int),
            routing_weights,
            case["w1_q"],
            case["w2_q"],
            case["otype"],
            quant_scales=case["quant_scales"],
            input_sf=x_sf,
            swizzled_input_sf=False,
            output=out,
        )
        return out

    offset, aligned_to, tensor = (
        (4, 16, case["x_q"]) if misaligned == "rows" else (1, 4, case["x_sf_lin"])
    )
    storage = torch.empty(tensor.numel() + 64, device="cuda", dtype=tensor.dtype)
    moved = storage[offset : offset + tensor.numel()].view(tensor.shape).copy_(tensor)
    assert moved.data_ptr() % aligned_to != 0
    with pytest.raises(RuntimeError, match=f"must be {aligned_to}-byte aligned"):
        if misaligned == "rows":
            run(moved, case["x_sf_lin"])
        else:
            run(case["x_q"], moved)

    # Subsequent valid call still succeeds cleanly.
    out = run(case["x_q"], case["x_sf_lin"])
    assert torch.isfinite(out).all()


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] not in [10],
    reason="MXFP8xMXFP8 is only supported on SM100 for now",
)
@_CUTLASS_MOE_ARCH_SKIP
@pytest.mark.parametrize("hidden_size", [128, 64, 192])
def test_moe_mxfp8_mxfp8_unswizzled_input_sf(hidden_size):
    """MXFP8xMXFP8 with linear input_sf must match the swizzled input_sf result.

    hidden_size 64 and 192 are not multiples of 128: the kernel pads its own
    scale-factor block to 128 columns, while a linear input row keeps
    hidden_size / 32 scale factors.
    """
    torch.manual_seed(42)
    otype = torch.bfloat16
    e, m, n, k, top_k = 4, 32, 128, hidden_size, 2

    x = torch.randn(m, k, dtype=otype).cuda()
    w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=otype) / 10
    w2 = torch.randn((e, k, n), device="cuda", dtype=otype) / 10
    mxfp8_w1, mxfp8_w1_scale = quant_mxfp8_batches(w1, e)
    mxfp8_w2, mxfp8_w2_scale = quant_mxfp8_batches(w2, e)

    router_logits = torch.randn(m, e, dtype=otype).cuda()
    routing_weights, selected_experts = compute_routing(router_logits, top_k)

    fake_input_scale = torch.ones(e, device=x.device, dtype=torch.float32)
    quant_scales = [
        pack_mxfp8_scales_u8_to_int32_batches(mxfp8_w1_scale, 2 * n, k),
        fake_input_scale,
        pack_mxfp8_scales_u8_to_int32_batches(mxfp8_w2_scale, k, n),
        fake_input_scale,
    ]

    outputs = {}
    hidden_states = {}
    for swizzled in (True, False):
        hidden_states[swizzled], input_sf = mxfp8_quantize(x, swizzled, 32)
        outputs[swizzled] = torch.zeros_like(x)
        fused_moe.cutlass_fused_moe(
            hidden_states[swizzled],
            selected_experts.to(torch.int),
            routing_weights,
            mxfp8_w1.contiguous(),
            mxfp8_w2.contiguous(),
            otype,
            quant_scales=quant_scales,
            input_sf=input_sf,
            swizzled_input_sf=swizzled,
            use_mxfp8_act_scaling=True,
            output=outputs[swizzled],
        )

    assert torch.equal(hidden_states[True], hidden_states[False])
    torch.testing.assert_close(outputs[True], outputs[False], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize(
    "hidden_size, intermediate_size",
    [
        # hidden_size=288: 288/16=18 scale cols, round_up(18,4)=20 -> padding.
        # Exercises the weight_scale_vec_size snap fix (issue #2847).
        (288, 128),
        # Non-aligned hidden AND intermediate — exercises K-dim padding in BOTH
        # expandInputRows (FC1 SFs, hidden→padded_hidden) and doActivation (FC2 SFs,
        # inter→padded_inter).
        (288, 192),  # hidden 288→384, inter 192→256: K-dim padding in both kernels
        (160, 192),  # hidden 160→256, inter 192→256: K-dim padding in both kernels
        (320, 160),  # hidden 320→384, inter 160→256: K-dim padding in both kernels
        # Aligned hidden, non-aligned intermediate — only doActivation K-dim padding
        (
            256,
            192,
        ),  # hidden 256→256 (no pad), inter 192→256: K-dim padding in doActivation only
    ],
)
@pytest.mark.parametrize("num_experts", [2])
@pytest.mark.parametrize("top_k", [2])
@pytest.mark.parametrize(
    "otype, wtype",
    [(torch.bfloat16, torch.float8_e4m3fn)],
)
@pytest.mark.parametrize("quantized_input", [False])
@pytest.mark.parametrize(
    "activation_type",
    [ActivationType.Swiglu],
    ids=["swiglu"],
)
@pytest.mark.parametrize("use_4over6", [False, True])
@pytest.mark.skipif(
    not is_sm100a_supported(torch.device("cuda"))
    and not is_sm12x_supported(torch.device("cuda")),
    reason="NVFP4 is only supported on SM100+",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_nvfp4_unaligned_hidden_size(
    batch_size,
    hidden_size,
    num_experts,
    top_k,
    intermediate_size,
    otype,
    wtype,
    quantized_input,
    activation_type,
    use_4over6,
):
    """Test NVFP4 MoE with hidden_size not aligned to sf_block_size * 4.

    When hidden_size/sf_block_size is not a multiple of 4, block_scale_interleave
    pads the scale columns, inflating numel(). This caused weight_scale_vec_size
    to be computed incorrectly (e.g. 31 instead of 32). See issue #2847.
    """
    if top_k > num_experts:
        pytest.skip(
            f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})"
        )

    torch.manual_seed(42)
    quant_blocksize = 16

    def round_up(x, y):
        return (x + y - 1) // y * y

    e = num_experts
    m = batch_size
    n = intermediate_size
    k = hidden_size

    w1_n = 2 * n if activation_type == ActivationType.Swiglu else n
    w1 = torch.randn((e, w1_n, k), device="cuda", dtype=otype) / 10

    sf_w1_2n = round_up(w1_n, 128)
    sf_w1_k = round_up(k // quant_blocksize, 4)
    w1_blockscale = torch.empty(
        (e, sf_w1_2n, sf_w1_k), device="cuda", dtype=torch.float8_e4m3fn
    )

    w2 = torch.randn((e, k, n), device="cuda", dtype=otype) / 10
    sf_w2_k = round_up(k, 128)
    sf_w2_n = round_up(n // quant_blocksize, 4)
    w2_blockscale = torch.empty(
        (e, sf_w2_k, sf_w2_n), device="cuda", dtype=torch.float8_e4m3fn
    )
    w1_q = torch.empty((e, w1_n, k // 2), device="cuda", dtype=torch.uint8)
    w2_q = torch.empty((e, k, n // 2), device="cuda", dtype=torch.uint8)
    w1_gs = torch.empty((e,), device="cuda", dtype=torch.float32)
    w2_gs = torch.empty((e,), device="cuda", dtype=torch.float32)
    nvfp4_4over6_config = NVFP44Over6Config() if use_4over6 else None

    for expert in range(e):
        w1_amax = torch.abs(w1[expert]).max().to(torch.float32)
        w2_amax = torch.abs(w2[expert]).max().to(torch.float32)
        w1_gs[expert] = nvfp4_global_encode_scale_te(w1_amax, nvfp4_4over6_config)
        w2_gs[expert] = nvfp4_global_encode_scale_te(w2_amax, nvfp4_4over6_config)

        w1_q[expert], w1_blockscale[expert] = fp4_quantize(w1[expert], w1_gs[expert])
        w2_q[expert], w2_blockscale[expert] = fp4_quantize(w2[expert], w2_gs[expert])

    x = torch.randn(m, k, dtype=otype).cuda()
    a1_gs = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    a2_gs = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    router_logits = torch.randn(m, e, dtype=otype).cuda()
    routing_weights, selected_experts = compute_routing(router_logits, top_k)

    quant_scales = [
        a1_gs,
        w1_blockscale.view(torch.int32),
        1.0 / (a1_gs * w1_gs),
        a2_gs,
        w2_blockscale.view(torch.int32),
        1.0 / (a2_gs * w2_gs),
    ]

    hidden_states = x
    input_sf = None
    if quantized_input:
        hidden_states, input_sf = fp4_quantize(x, a1_gs)
    flash_output = torch.zeros_like(x)
    _ = fused_moe.cutlass_fused_moe(
        hidden_states,
        selected_experts.to(torch.int),
        routing_weights,
        w1_q.contiguous().view(torch.long),
        w2_q.contiguous().view(torch.long),
        otype,
        quant_scales=quant_scales,
        input_sf=input_sf,
        output=flash_output,
        activation_type=activation_type,
    )

    # Ref check
    a_fp4, a_scale_interleaved = fp4_quantize(x, a1_gs)
    a_in_dtype = dequantize_nvfp4_to_dtype(
        a_fp4,
        a_scale_interleaved,
        a1_gs,
        dtype=otype,
        device=x.device,
        block_size=quant_blocksize,
    )

    w1_d = torch.empty((e, w1_n, k), device="cuda", dtype=otype)
    w2_d = torch.empty((e, k, n), device="cuda", dtype=otype)

    for idx in range(0, e):
        w1_d[idx] = dequantize_nvfp4_to_dtype(
            w1_q[idx],
            w1_blockscale[idx],
            w1_gs[idx],
            dtype=w1.dtype,
            device=w1.device,
            block_size=quant_blocksize,
        )
        w2_d[idx] = dequantize_nvfp4_to_dtype(
            w2_q[idx],
            w2_blockscale[idx],
            w2_gs[idx],
            dtype=w2.dtype,
            device=w2.device,
            block_size=quant_blocksize,
        )

    ref_output = torch_moe_nvfp4(
        a_in_dtype,
        w1_d,
        w2_d,
        top_k,
        routing_weights,
        selected_experts,
        activation_type,
    )
    torch.testing.assert_close(ref_output, flash_output, rtol=2e-1, atol=2e-1)


# NOTE: No MXFP8xMXFP4 unaligned-hidden_size test here because the MXFP4 MoE
# kernel requires hidden_size % 128 == 0, and when that holds, hidden_size / 32
# is always a multiple of 4, so the block_scale_interleave column-padding that
# triggers the weight_scale_vec_size bug cannot occur.


# ============================================================================
# Tests for N-dim SF padding removal safety
# ============================================================================
# The N-dim SF padding (zeroing extra token rows beyond tokens_to_expert up to
# MinNDimAlignment) was removed because CUTLASS grouped GEMM sets gemm_m =
# tokens_to_expert per expert and never reads scale factors for rows beyond
# that. These tests exercise configurations where empty experts and uninitialized
# SF padding rows could cause incorrect results if the GEMM did read them.
#
# Key configurations that stress-test the removal:
# - num_experts >> top_k: many empty experts with uninitialized SF regions
# - Various batch sizes: different amounts of N-dim padding per expert
# - Large hidden/intermediate sizes: more SF buffer area at risk
# - Non-aligned intermediate sizes: confirms K-dim padding (still present) works

NDIM_PADDING_BATCH_SIZES = [1, 4, 8]
NDIM_PADDING_HIDDEN_SIZES = [2048]
NDIM_PADDING_NUM_EXPERTS = [128]
NDIM_PADDING_TOP_K = [8]
NDIM_PADDING_INTERMEDIATE_SIZES = [768, 1024]


@pytest.mark.parametrize("batch_size", NDIM_PADDING_BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", NDIM_PADDING_HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NDIM_PADDING_NUM_EXPERTS)
@pytest.mark.parametrize("top_k", NDIM_PADDING_TOP_K)
@pytest.mark.parametrize("intermediate_size", NDIM_PADDING_INTERMEDIATE_SIZES)
@pytest.mark.parametrize("quantized_input", [False, True])
@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] not in [10, 11, 12],
    reason="NVFP4 is only supported on SM100, SM110 and SM120/SM121",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_nvfp4_ndim_padding_safety(
    batch_size,
    hidden_size,
    num_experts,
    top_k,
    intermediate_size,
    quantized_input,
):
    """Test that N-dim SF padding removal is safe with many empty experts.

    With num_experts=128 and top_k=8, 120 experts have no tokens. Their SF
    buffer regions contain uninitialized data. This test verifies the CUTLASS
    grouped GEMM produces correct results despite those uninitialized regions.
    """
    if top_k > num_experts:
        pytest.skip(
            f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})"
        )

    torch.manual_seed(42)
    otype = torch.bfloat16
    quant_blocksize = 16
    round_up = lambda x, y: (x + y - 1) // y * y
    e = num_experts
    m = batch_size
    n = intermediate_size
    k = hidden_size

    w1_n = 2 * n  # Swiglu gated
    w1 = torch.randn((e, w1_n, k), device="cuda", dtype=otype) / 10

    sf_w1_2n = round_up(w1_n, 128)
    sf_w1_k = round_up(k // quant_blocksize, 4)
    w1_blockscale = torch.empty(
        (e, sf_w1_2n, sf_w1_k), device="cuda", dtype=torch.float8_e4m3fn
    )

    w2 = torch.randn((e, k, n), device="cuda", dtype=otype) / 10
    sf_w2_k = round_up(k, 128)
    sf_w2_n = round_up(n // quant_blocksize, 4)
    w2_blockscale = torch.empty(
        (e, sf_w2_k, sf_w2_n), device="cuda", dtype=torch.float8_e4m3fn
    )
    w1_q = torch.empty((e, w1_n, k // 2), device="cuda", dtype=torch.uint8)
    w2_q = torch.empty((e, k, n // 2), device="cuda", dtype=torch.uint8)
    w1_gs = torch.empty((e,), device="cuda", dtype=torch.float32)
    w2_gs = torch.empty((e,), device="cuda", dtype=torch.float32)

    for expert in range(e):
        w1_amax = torch.abs(w1).max().to(torch.float32)
        w2_amax = torch.abs(w2).max().to(torch.float32)
        w1_gs[expert] = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / w1_amax
        w2_gs[expert] = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / w2_amax
        w1_q[expert], w1_blockscale[expert] = fp4_quantize(w1[expert], w1_gs[expert])
        w2_q[expert], w2_blockscale[expert] = fp4_quantize(w2[expert], w2_gs[expert])

    x = torch.randn(m, k, dtype=otype).cuda()
    a1_gs = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    a2_gs = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    router_logits = torch.randn(m, e, dtype=otype).cuda()
    routing_weights, selected_experts = compute_routing(router_logits, top_k)

    flash_output = torch.zeros_like(x)

    quant_scales = [
        a1_gs,
        w1_blockscale.view(torch.int32),
        1.0 / (a1_gs * w1_gs),
        a2_gs,
        w2_blockscale.view(torch.int32),
        1.0 / (a2_gs * w2_gs),
    ]
    hidden_states = x
    input_sf = None
    if quantized_input:
        hidden_states, input_sf = fp4_quantize(x, a1_gs)

    _ = fused_moe.cutlass_fused_moe(
        hidden_states,
        selected_experts.to(torch.int),
        routing_weights,
        w1_q.contiguous().view(torch.long),
        w2_q.contiguous().view(torch.long),
        otype,
        quant_scales=quant_scales,
        input_sf=input_sf,
        output=flash_output,
    )

    # Reference: dequantize and compute in high precision
    a_fp4, a_scale_interleaved = fp4_quantize(x, a1_gs)
    a_in_dtype = dequantize_nvfp4_to_dtype(
        a_fp4,
        a_scale_interleaved,
        a1_gs,
        dtype=otype,
        device=x.device,
        block_size=quant_blocksize,
    )

    w1_d = torch.empty((e, w1_n, k), device="cuda", dtype=otype)
    w2_d = torch.empty((e, k, n), device="cuda", dtype=otype)

    for idx in range(0, e):
        w1_d[idx] = dequantize_nvfp4_to_dtype(
            w1_q[idx],
            w1_blockscale[idx],
            w1_gs[idx],
            dtype=w1.dtype,
            device=w1.device,
            block_size=quant_blocksize,
        )
        w2_d[idx] = dequantize_nvfp4_to_dtype(
            w2_q[idx],
            w2_blockscale[idx],
            w2_gs[idx],
            dtype=w2.dtype,
            device=w2.device,
            block_size=quant_blocksize,
        )

    ref_output = torch_moe_nvfp4(
        a_in_dtype,
        w1_d,
        w2_d,
        top_k,
        routing_weights,
        selected_experts,
        ActivationType.Swiglu,
    )
    # Two-tier tolerance for FP4 at larger K dimensions (2048 vs 128 in existing tests):
    # 1. Tight: most elements within atol=0.5. SM100/SM120 use a 95% bar; SM107
    #    uses 90% because hardware-dependent reduction order shifts the
    #    batch_size=1 match rate. If N-dim padding corruption occurs, this drops
    #    dramatically either way.
    # 2. Relaxed: 100% within atol=2.0. Catches catastrophic NaN/corruption.
    abs_diff = (ref_output - flash_output).abs()
    tight_match_rate = (abs_diff <= 0.5).float().mean().item()
    is_sm107 = get_compute_capability(torch.device("cuda")) == (10, 7)
    tight_bar = 0.90 if is_sm107 else 0.95
    assert tight_match_rate >= tight_bar, (
        f"Only {tight_match_rate * 100:.1f}% of elements within tight tolerance (0.5). "
        f"Expected >={tight_bar * 100:.0f}%."
    )
    assert abs_diff.max().item() <= 2.0, (
        f"Max absolute difference {abs_diff.max().item():.4f} exceeds relaxed tolerance (2.0)."
    )


@pytest.mark.parametrize("batch_size", NDIM_PADDING_BATCH_SIZES)
@pytest.mark.parametrize("hidden_size", NDIM_PADDING_HIDDEN_SIZES)
@pytest.mark.parametrize("num_experts", NDIM_PADDING_NUM_EXPERTS)
@pytest.mark.parametrize("top_k", NDIM_PADDING_TOP_K)
@pytest.mark.parametrize("intermediate_size", NDIM_PADDING_INTERMEDIATE_SIZES)
@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] not in [10, 11, 12],
    reason="MXFP8xMXFP4 is only supported on SM100, SM110 and SM120/SM121",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_mxfp8_mxfp4_ndim_padding_safety(
    batch_size,
    hidden_size,
    num_experts,
    top_k,
    intermediate_size,
):
    """Test that N-dim SF padding removal is safe for MXFP8xMXFP4 with many empty experts.

    Same rationale as test_moe_nvfp4_ndim_padding_safety but for the MXFP8 activation +
    MXFP4 weight path, which also had N-dim SF padding that was removed.
    """
    if top_k > num_experts:
        pytest.skip(
            f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})"
        )

    torch.manual_seed(42)
    otype = torch.bfloat16
    e = num_experts
    m = batch_size
    n = intermediate_size
    k = hidden_size

    x = torch.randn(m, k, dtype=otype).cuda()
    w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=otype) / 10
    w2 = torch.randn((e, k, n), device="cuda", dtype=otype) / 10

    mxfp8_x, mxfp8_x_sf = mxfp8_quantize(x, True, 32)

    mxfp4_w1, mxfp4_w1_scale = quant_mxfp4_batches(w1, e)
    mxfp4_w2, mxfp4_w2_scale = quant_mxfp4_batches(w2, e)

    router_logits = torch.randn(m, e, dtype=otype).cuda()
    routing_weights, selected_experts = compute_routing(router_logits, top_k)

    fake_input_scale = torch.ones(e, device=x.device)

    quant_scales = [
        mxfp4_w1_scale.view(torch.int32),
        fake_input_scale,
        mxfp4_w2_scale.view(torch.int32),
        fake_input_scale,
    ]

    flash_output = torch.zeros_like(x)

    _ = fused_moe.cutlass_fused_moe(
        mxfp8_x,
        selected_experts.to(torch.int),
        routing_weights,
        mxfp4_w1.contiguous().view(torch.long),
        mxfp4_w2.contiguous().view(torch.long),
        otype,
        quant_scales=quant_scales,
        input_sf=mxfp8_x_sf,
        use_mxfp8_act_scaling=True,
        output=flash_output,
    )

    # Reference: dequantize and compute in high precision
    dq_mxfp8_x = (
        mxfp8_dequantize_host(
            mxfp8_x.cpu().view(torch.uint8),
            mxfp8_x_sf.cpu().view(torch.uint8).reshape(-1),
            True,
        )
        .cuda()
        .to(otype)
    )

    dq_mfxp4_w1 = (
        dequant_mxfp4_batches(
            mxfp4_w1.cpu().view(torch.uint8),
            mxfp4_w1_scale.cpu().view(torch.uint8).reshape(-1),
        )
        .cuda()
        .to(otype)
    )

    dq_mfxp4_w2 = (
        dequant_mxfp4_batches(
            mxfp4_w2.cpu().view(torch.uint8),
            mxfp4_w2_scale.cpu().view(torch.uint8).reshape(-1),
        )
        .cuda()
        .to(otype)
    )

    ref_output = compute_with_experts(
        e,
        dq_mxfp8_x,
        dq_mfxp4_w1,
        dq_mfxp4_w2,
        selected_experts,
        routing_weights,
    )

    # Two-tier tolerance — MXFP8×MXFP4 has significantly higher error than NVFP4 due to
    # two levels of block scaling. Baseline on SM120 is ~76-85% at atol=0.5.
    # 1. Tight: >=95% within atol=1.0. 2. Relaxed: 100% within atol=3.0.
    abs_diff = (ref_output - flash_output).abs()
    ref_mag = ref_output.abs()
    tight_match_rate = (abs_diff <= 1.0 + 0.05 * ref_mag).float().mean().item()
    assert tight_match_rate >= 0.95, (
        f"Only {tight_match_rate * 100:.1f}% of elements within tight tolerance "
        f"(1.0 + 5%*|ref|). Expected >=95%."
    )
    assert (abs_diff <= 3.0 + 0.10 * ref_mag).all().item(), (
        f"Max absolute difference {abs_diff.max().item():.4f} exceeds relaxed tolerance "
        f"(3.0 + 10%*|ref|)."
    )


_MXFP4_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _dequant_mxfp4_on_device(
    w_fp4: torch.Tensor, w_scale: torch.Tensor
) -> torch.Tensor:
    """GPU dequant for a batched MXFP4 tensor. Avoids the host round-trip
    of ``dequant_mxfp4_batches_host`` and — crucially — allows the caller to
    pass only the active-expert slice, which at e=256 / h=4096 / n=2048 is
    the difference between fitting and OOMing a reference dequant on H200.
    """
    lut = torch.tensor(_MXFP4_LUT, dtype=torch.float32, device=w_fp4.device)
    lo = w_fp4 & 0x0F
    hi = (w_fp4 >> 4) & 0x0F
    nib = torch.stack([lo, hi], dim=-1).reshape(*w_fp4.shape[:-1], -1)
    values = lut[nib.long()]
    scale = torch.exp2(w_scale.to(torch.float32) - 127.0)
    scale = scale.repeat_interleave(32, dim=-1)
    return (values * scale).to(torch.bfloat16)


def _dequant_mxfp4_humming_prescale_on_device(
    w_fp4: torch.Tensor, exp_offset: torch.Tensor
) -> torch.Tensor:
    """Reference for the Humming-style MXFP4 fast path.

    ``exp_offset`` is not the original e8m0 scale. It is the preprocessed
    offset byte consumed by the pre-MMA FP4->E4M3 conversion.
    """
    lo = w_fp4 & 0x0F
    hi = (w_fp4 >> 4) & 0x0F
    fp4_code = torch.stack([lo, hi], dim=-1).reshape(*w_fp4.shape[:-1], -1)
    offset = exp_offset.repeat_interleave(32, dim=-1).to(torch.int32)
    em_code = (fp4_code & 0x07).to(torch.int32)
    em = torch.zeros_like(em_code)
    em = torch.where(em_code == 1, offset * 8, em)
    em = torch.where(em_code == 2, offset * 8 + 0x08, em)
    em = torch.where(em_code == 3, offset * 8 + 0x0C, em)
    em = torch.where(em_code >= 4, offset * 8 + 0x10 + (em_code - 4) * 4, em)
    sign = (fp4_code.to(torch.int32) & 0x08) << 4
    fp8_raw = (sign | em).to(torch.uint8).contiguous()
    return fp8_raw.view(torch.float8_e4m3fn).to(torch.float32)


def _make_humming_e8m0_weight_scale(
    shape: tuple[int, ...],
    device: torch.device,
    low: int = 114,
    high: int = 128,
    per_expert_exponent_offsets: bool = False,
) -> torch.Tensor:
    """Generate deterministic raw E8M0 scale bytes for Humming preprocessing.

    The default global sequence preserves the numerical envelope used by the
    broad tactic tests.  Focused expert-map tests add ``expert_id % 3`` to a
    shared within-expert pattern, producing residual-scale ratios of 1:2:4.
    """
    if not per_expert_exponent_offsets:
        numel = 1
        for dim in shape:
            numel *= dim
        values = torch.arange(numel, device=device, dtype=torch.int32)
        return (low + values.remainder(high - low)).to(torch.uint8).reshape(shape)

    elements_per_expert = 1
    for dim in shape[1:]:
        elements_per_expert *= dim
    values = torch.arange(
        elements_per_expert, device=device, dtype=torch.int32
    ).reshape((1, *shape[1:]))
    expert_offsets = torch.arange(shape[0], device=device, dtype=torch.int32).remainder(
        3
    )
    expert_offsets = expert_offsets.reshape((shape[0], *((1,) * (len(shape) - 1))))
    return (low + values.remainder(high - low) + expert_offsets).to(torch.uint8)


def _reference_humming_e8m0_weight_scale(
    raw_scale: torch.Tensor,
    max_range: int = 11,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Self-contained reference for the Humming-style scale clamp."""
    num_experts = raw_scale.shape[0]
    scale_view = raw_scale.contiguous().view(num_experts, -1)
    scale_max = scale_view.max(dim=1, keepdim=True).values
    scale_min = scale_view.min(dim=1, keepdim=True).values
    max_range_tensor = torch.tensor(
        max_range, dtype=torch.uint8, device=raw_scale.device
    )
    scale_range = torch.minimum(scale_max - scale_min, max_range_tensor)
    scale_min_new = scale_max - scale_range

    clamped_scale = scale_view.maximum(scale_min_new)
    delta_scale_offsets = (clamped_scale - scale_view).to(torch.uint8)
    offset = torch.bitwise_and(clamped_scale - scale_min_new + 1, 0x0F).to(torch.uint8)
    residual = torch.exp2(scale_min_new.squeeze(1).to(torch.float32) - 127.0) * 0.5
    return (
        offset.view_as(raw_scale).contiguous(),
        residual.contiguous(),
        delta_scale_offsets.view_as(raw_scale).contiguous(),
    )


def _humming_payload_rewrite_lut(device: torch.device) -> torch.Tensor:
    def float_from_bits(bits: int) -> float:
        return struct.unpack("f", struct.pack("I", bits & 0xFFFFFFFF))[0]

    def bits_from_float(value: float) -> int:
        return struct.unpack("I", struct.pack("f", value))[0]

    def dequant_fp4_val(code: int) -> float:
        sign = (code & 0x8) << 28
        other = (code & 0x7) << 22
        return float_from_bits(sign | other)

    def quant_to_fp4_val(value: float) -> int:
        value_bits = bits_from_float(value)
        mask = 0x81C00000
        rz_bits = value_bits & mask
        ru_bits = (value_bits + 0x00200000) & mask
        rz_value = float_from_bits(rz_bits)
        ru_value = float_from_bits(ru_bits)
        rounded_bits = (
            ru_bits if abs(value - rz_value) >= abs(value - ru_value) else rz_bits
        )
        return ((rounded_bits & 0x80000000) >> 28) | ((rounded_bits & 0x01C00000) >> 22)

    lut = torch.empty((256, 16), dtype=torch.uint8)
    for delta in range(256):
        scale_factor = float_from_bits(0x3F800000 - (delta << 23))
        for code in range(16):
            normalized_code = 0 if code == 8 else code
            if delta:
                normalized_code = quant_to_fp4_val(
                    dequant_fp4_val(normalized_code) * scale_factor
                )
            lut[delta, code] = normalized_code
    return lut.to(device)


def _reference_humming_payload_rewrite(
    weight: torch.Tensor,
    delta_scale_offsets: torch.Tensor,
) -> torch.Tensor:
    lut = _humming_payload_rewrite_lut(weight.device)
    lo = weight & 0x0F
    hi = (weight >> 4) & 0x0F
    fp4_codes = torch.stack([lo, hi], dim=-1).reshape(*weight.shape[:-1], -1)
    delta = delta_scale_offsets.repeat_interleave(32, dim=-1).to(torch.long)
    rewritten = lut[delta, fp4_codes.to(torch.long)]
    return (rewritten[..., 0::2] | (rewritten[..., 1::2] << 4)).contiguous()


def _assert_humming_payload_rewrite_bit_equal(
    weight: torch.Tensor,
    delta_scale_offsets: torch.Tensor,
    processed_weight: torch.Tensor,
) -> None:
    reference_weight = _reference_humming_payload_rewrite(
        weight, delta_scale_offsets.contiguous()
    )
    if not torch.equal(processed_weight, reference_weight):
        raise AssertionError("Humming-style payload rewrite is not bit-exact")


PHASE3_HUMMING_E2E_CASES = {
    "small": {
        "seed": 7,
        "e": 2,
        "m": 4,
        "n": 512,
        "k": 512,
        "top_k": 2,
        "raw_scale": (118, 122),
        "torch_ref_tolerance": (5e-2, 1e-3),
        "torch_ref_max_bad": 0,
        "check_expert_residual_mapping": True,
        "description": "default small smoke, offset range 1..4",
    },
    "ep_rank1": {
        "seed": 29,
        "e": 2,
        "m": 4,
        "n": 512,
        "k": 512,
        "top_k": 2,
        "raw_scale": (118, 122),
        "torch_ref_tolerance": (5e-2, 1e-3),
        "torch_ref_max_bad": 0,
        "ep_size": 2,
        "ep_rank": 1,
        "skip_autotune": True,
        "check_expert_residual_mapping": True,
        "description": "EP rank 1 maps global route IDs to local residual arrays",
    },
    "wide_offset": {
        "seed": 7,
        "e": 2,
        "m": 4,
        "n": 512,
        "k": 512,
        "top_k": 2,
        "raw_scale": (114, 128),
        "torch_ref_tolerance": (2e-1, 5e-1),
        # The PyTorch dequant reference is not the golden for this wider dynamic
        # range.  This small bad-count budget prevents sparse BF16/FP8
        # accumulation differences from hiding broad correctness failures.
        "torch_ref_max_bad": 8,
        "description": "small smoke with full Humming offset range 1..12",
    },
    "small_k384": {
        "seed": 17,
        "e": 8,
        "m": 16,
        "n": 384,
        "k": 384,
        "top_k": 2,
        "raw_scale": (118, 122),
        "torch_ref_tolerance": (5e-2, 1e-3),
        "torch_ref_max_bad": 0,
        "description": "single-warpgroup prefill-all boundary at three K128 tiles",
    },
    "small_k768": {
        "seed": 19,
        "e": 8,
        "m": 16,
        "n": 768,
        "k": 768,
        "top_k": 2,
        "raw_scale": (118, 122),
        "torch_ref_tolerance": (5e-2, 1e-3),
        "torch_ref_max_bad": 0,
        "description": "single-warpgroup rolling-refill coverage at six K128 tiles",
    },
    "e256_config": {
        "seed": 11,
        "e": 256,
        "m": 8,
        "n": 256,
        "k": 4096,
        "top_k": 1,
        "raw_scale": (118, 122),
        "torch_ref_tolerance": (5e-2, 1e-3),
        "torch_ref_max_bad": 0,
        "description": "E256-style FC1 N512/K4096 full-tactic coverage",
    },
    "e32_config": {
        "seed": 13,
        "e": 32,
        "m": 8,
        "n": 2048,
        "k": 4096,
        "top_k": 1,
        "raw_scale": (118, 122),
        "torch_ref_tolerance": (5e-2, 1e-3),
        "torch_ref_max_bad": 0,
        "description": "E32-style FC1 N4096/K4096 full-tactic coverage",
    },
}


def _assert_close_with_error_stats(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    label: str,
    rtol: float,
    atol: float,
    max_bad: int = 0,
    print_stats: bool = False,
) -> None:
    actual_f = actual.to(torch.float32)
    expected_f = expected.to(torch.float32)
    abs_error = (actual_f - expected_f).abs()
    allowed = atol + rtol * expected_f.abs()
    bad = abs_error > allowed
    bad_count = int(bad.sum().item())
    flat = abs_error.flatten()
    stats = {
        "max_abs": float(flat.max().item()) if flat.numel() else 0.0,
        "mean_abs": float(flat.mean().item()) if flat.numel() else 0.0,
        "p95_abs": float(torch.quantile(flat, 0.95).item()) if flat.numel() else 0.0,
        "p99_abs": float(torch.quantile(flat, 0.99).item()) if flat.numel() else 0.0,
        "bad_count": bad_count,
        "total": flat.numel(),
    }
    if print_stats:
        print(
            f"{label}: max_abs={stats['max_abs']:.6g} "
            f"mean_abs={stats['mean_abs']:.6g} p95_abs={stats['p95_abs']:.6g} "
            f"p99_abs={stats['p99_abs']:.6g} bad={bad_count}/{flat.numel()}"
        )
    if bad_count > max_bad:
        raise AssertionError(
            f"{label} exceeded tolerance: bad={bad_count}/{flat.numel()} "
            f"(max_bad={max_bad}), max_abs={stats['max_abs']:.6g}, "
            f"mean_abs={stats['mean_abs']:.6g}, p95_abs={stats['p95_abs']:.6g}, "
            f"p99_abs={stats['p99_abs']:.6g}, rtol={rtol}, atol={atol}"
        )


def _compute_with_active_experts(
    active_experts,
    x,
    w31_by_expert,
    w2_by_expert,
    selected_experts,
    routing_weights,
    alpha=None,
    beta=None,
    limit=None,
):
    results = torch.zeros_like(x)
    for expert_id in active_experts.tolist():
        mask = selected_experts == expert_id
        if not mask.any():
            continue
        batch_idx, nth_expert = torch.where(mask)
        w3_expert, w1_expert = torch.chunk(w31_by_expert[expert_id], 2, dim=0)
        w2_expert = w2_by_expert[expert_id]
        expert_inputs = x[batch_idx]
        if alpha is not None and limit is not None and beta is not None:
            x1 = expert_inputs @ w1_expert.t()
            x1 = x1.clamp_(min=None, max=limit)
            x1_scaled = x1 * torch.sigmoid(alpha * x1)
            x2 = expert_inputs @ w3_expert.t()
            x2 = x2.clamp_(min=-limit, max=limit) + beta
            inter = x1_scaled * x2
        else:
            inter = F.silu(expert_inputs @ w1_expert.t()) * (
                expert_inputs @ w3_expert.t()
            )
        output = inter @ w2_expert.t()
        results[batch_idx] += routing_weights[batch_idx, nth_expert, None] * output
    return results


W4A16_CORRECTNESS_CONFIGS = [
    (1, 128, 2, 2, 128),
    (4, 128, 4, 2, 128),
    (4, 768, 8, 2, 512),
    (4, 2048, 8, 4, 1024),
    (4, 4096, 8, 4, 2048),
]

W4A16_COVERAGE_CONFIGS = [
    (1, 4096, 256, 6, 2048),
    (4, 2048, 256, 6, 1024),
    (4, 4096, 8, 2, 2048),
    (4, 4096, 256, 1, 2048),
    (4, 4096, 256, 8, 2048),
]

W4A16_ACTIVATION_CONFIGS = [
    (4, 4096, 8, 4, 2048, None, None, None),
    (4, 4096, 8, 4, 2048, 0.5, 0.0, 7.0),
    (4, 4096, 8, 4, 2048, 1.702, 1.0, 7.0),
]


def _run_w4a16_moe_hopper(
    batch_size,
    hidden_size,
    num_experts,
    top_k,
    intermediate_size,
    alpha=None,
    beta=None,
    limit=None,
    strict_correctness=True,
):
    torch.manual_seed(42)
    device = torch.device("cuda")
    e, m, n, k = num_experts, batch_size, intermediate_size, hidden_size

    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    w1 = torch.randint(0, 256, (e, 2 * n, k // 2), device=device, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (e, k, n // 2), device=device, dtype=torch.uint8)
    w1_scale = torch.randint(
        118, 123, (e, 2 * n, k // 32), device=device, dtype=torch.uint8
    )
    w2_scale = torch.randint(
        118, 123, (e, k, n // 32), device=device, dtype=torch.uint8
    )

    router_logits = torch.randn(m, e, dtype=torch.bfloat16, device=device)
    routing_weights, selected_experts = compute_routing(router_logits, top_k)

    if alpha is not None:
        alpha_t = torch.ones(e, device=device) * alpha
        limit_t = torch.ones(e, device=device) * limit
        beta_t = torch.ones(e, device=device) * beta
    else:
        alpha_t = limit_t = beta_t = None

    w1_il = fused_moe.interleave_moe_weights_for_sm90_mixed_gemm(w1, "fp4")
    w2_il = fused_moe.interleave_moe_weights_for_sm90_mixed_gemm(w2, "fp4")
    w1_scale_il = fused_moe.interleave_moe_scales_for_sm90_mixed_gemm(w1_scale)
    w2_scale_il = fused_moe.interleave_moe_scales_for_sm90_mixed_gemm(w2_scale)

    flash_output = torch.zeros_like(x)
    fused_moe.cutlass_fused_moe(
        x,
        selected_experts.to(torch.int),
        routing_weights,
        w1_il,
        w2_il,
        torch.bfloat16,
        swiglu_alpha=alpha_t,
        swiglu_limit=limit_t,
        swiglu_beta=beta_t,
        quant_scales=[w1_scale_il.view(torch.int32), w2_scale_il.view(torch.int32)],
        use_w4_group_scaling=True,
        output=flash_output,
    )

    active = torch.unique(selected_experts.flatten())
    active_w1 = _dequant_mxfp4_on_device(w1[active], w1_scale[active])
    active_w2 = _dequant_mxfp4_on_device(w2[active], w2_scale[active])
    w31_by_expert = {eid: active_w1[i] for i, eid in enumerate(active.tolist())}
    w2_by_expert = {eid: active_w2[i] for i, eid in enumerate(active.tolist())}
    ref_output = _compute_with_active_experts(
        active,
        x,
        w31_by_expert,
        w2_by_expert,
        selected_experts,
        routing_weights,
        alpha,
        beta,
        limit,
    )
    if strict_correctness:
        torch.testing.assert_close(ref_output, flash_output, rtol=1e-1, atol=1e-1)
    else:
        diff = (ref_output.float() - flash_output.float()).abs()
        tol = 0.1 + 1e-1 * ref_output.float().abs()
        close_pct = (diff <= tol).float().mean().item()
        assert close_pct >= 0.999, (
            f"Only {close_pct:.4%} of elements within tolerance (need >= 99.9%). "
            f"max_abs_err={diff.max().item():.4f}"
        )


@pytest.mark.skipif(
    not is_sm90a_supported(torch.device("cuda")),
    reason="W4A16 MoE (Hopper mixed-input) requires SM90",
)
@pytest.mark.parametrize(
    "batch_size,hidden_size,num_experts,top_k,intermediate_size",
    W4A16_CORRECTNESS_CONFIGS,
    ids=[f"m{c[0]}_h{c[1]}_e{c[2]}_k{c[3]}" for c in W4A16_CORRECTNESS_CONFIGS],
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_bf16_mxfp4_hopper_correctness(
    batch_size, hidden_size, num_experts, top_k, intermediate_size
):
    _run_w4a16_moe_hopper(
        batch_size, hidden_size, num_experts, top_k, intermediate_size
    )


@pytest.mark.skipif(
    not is_sm90a_supported(torch.device("cuda")),
    reason="Mixed-input MoE epilogue policies require SM90",
)
@pytest.mark.parametrize("intermediate_size", [3072, 3200])
def test_moe_bf16_mxfp4_hopper_epilogue_k_boundary(intermediate_size):
    # FC1 stays above the H20 threshold while FC2 exercises the threshold and
    # an aligned K above it. Both share the maximum-workspace allocation.
    # Use the same numerical coverage criterion as the other large W4A16
    # cases: BF16 cancellation near zero can exceed the strict per-element
    # reference tolerance even in the unmodified generic implementation.
    _run_w4a16_moe_hopper(16, 4096, 4, 2, intermediate_size, strict_correctness=False)


@pytest.mark.skipif(
    not is_sm90a_supported(torch.device("cuda")),
    reason="W4A16 MoE (Hopper mixed-input) requires SM90",
)
@pytest.mark.parametrize(
    "batch_size,hidden_size,num_experts,top_k,intermediate_size",
    W4A16_COVERAGE_CONFIGS,
    ids=[f"m{c[0]}_h{c[1]}_e{c[2]}_k{c[3]}_n{c[4]}" for c in W4A16_COVERAGE_CONFIGS],
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_bf16_mxfp4_hopper_coverage(
    batch_size, hidden_size, num_experts, top_k, intermediate_size
):
    if top_k > num_experts:
        pytest.skip(f"top_k ({top_k}) > num_experts ({num_experts})")
    _run_w4a16_moe_hopper(
        batch_size,
        hidden_size,
        num_experts,
        top_k,
        intermediate_size,
        strict_correctness=False,
    )


@pytest.mark.skipif(
    not is_sm90a_supported(torch.device("cuda")),
    reason="W4A16 MoE (Hopper mixed-input) requires SM90",
)
@pytest.mark.parametrize(
    "batch_size,hidden_size,num_experts,top_k,intermediate_size,alpha,beta,limit",
    W4A16_ACTIVATION_CONFIGS,
    ids=["swiglu_default", "alpha_0.5", "alpha_1.702"],
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_bf16_mxfp4_hopper_activations(
    batch_size, hidden_size, num_experts, top_k, intermediate_size, alpha, beta, limit
):
    _run_w4a16_moe_hopper(
        batch_size,
        hidden_size,
        num_experts,
        top_k,
        intermediate_size,
        alpha,
        beta,
        limit,
    )


@pytest.mark.skipif(
    not is_sm90a_supported(torch.device("cuda")),
    reason="FP8xMXFP4 pre-MMA scale MoE (Hopper mixed-input) requires SM90",
)
@pytest.mark.parametrize(
    "case_name,case",
    list(PHASE3_HUMMING_E2E_CASES.items()),
    ids=list(PHASE3_HUMMING_E2E_CASES.keys()),
)
@pytest.mark.parametrize("use_autotune", [False, True])
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_fp8_mxfp4_humming_prescale_hopper_correctness(
    case_name, case, use_autotune
):
    if use_autotune and case.get("skip_autotune", False):
        pytest.skip(
            "autotune is covered by other Humming cases; "
            "this case only checks EP expert mapping"
        )
    torch.manual_seed(case["seed"])
    device = torch.device("cuda")
    e, m, n, k, top_k = (
        case["e"],
        case["m"],
        case["n"],
        case["k"],
        case["top_k"],
    )
    ep_size = case.get("ep_size", 1)
    ep_rank = case.get("ep_rank", 0)
    check_expert_residual_mapping = case.get("check_expert_residual_mapping", False)
    start_expert = e * ep_rank
    end_expert = start_expert + e
    output_dtype = torch.bfloat16

    x_fp32 = torch.randn(m, k, dtype=torch.float32, device=device) * 0.05
    x = x_fp32.to(output_dtype)
    w1 = torch.randint(0, 256, (e, 2 * n, k // 2), device=device, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (e, k, n // 2), device=device, dtype=torch.uint8)

    # Humming-style preprocessing constrains the original E8M0 scale range and
    # stores only a small exponent offset for the pre-MMA FP4->E4M3 conversion.
    # The per-expert residual is combined with each routed row's activation
    # dequantization scale before that combined scale reaches the GEMM epilogue.
    raw_scale_low, raw_scale_high = case["raw_scale"]
    w1_raw_scale = _make_humming_e8m0_weight_scale(
        (e, 2 * n, k // 32),
        device,
        low=raw_scale_low,
        high=raw_scale_high,
        per_expert_exponent_offsets=check_expert_residual_mapping,
    )
    w2_raw_scale = _make_humming_e8m0_weight_scale(
        (e, k, n // 32),
        device,
        low=raw_scale_low,
        high=raw_scale_high,
        per_expert_exponent_offsets=check_expert_residual_mapping,
    )
    if check_expert_residual_mapping:
        # Shift FC2 by one E8M0 exponent so its residual differs from FC1. This
        # makes the focused check fail if quant-scale slots 1 and 4 are swapped.
        w2_raw_scale = (w2_raw_scale.to(torch.int16) + 1).to(torch.uint8)
    w1_processed, w1_exp_offset, w1_residual = (
        fused_moe.preprocess_moe_weights_for_sm90_mixed_gemm_humming(
            w1, w1_raw_scale, interleave=False
        )
    )
    w2_processed, w2_exp_offset, w2_residual = (
        fused_moe.preprocess_moe_weights_for_sm90_mixed_gemm_humming(
            w2, w2_raw_scale, interleave=False
        )
    )
    if case_name == "small":
        w1_api_il, w1_api_scale_il, w1_api_residual = (
            fused_moe.preprocess_moe_weights_for_sm90_mixed_gemm_humming(
                w1, w1_raw_scale
            )
        )
        w2_api_il, w2_api_scale_il, w2_api_residual = (
            fused_moe.preprocess_moe_weights_for_sm90_mixed_gemm_humming(
                w2, w2_raw_scale
            )
        )
    w1_ref_offset, w1_ref_residual, w1_delta_scale_offsets = (
        _reference_humming_e8m0_weight_scale(w1_raw_scale)
    )
    w2_ref_offset, w2_ref_residual, w2_delta_scale_offsets = (
        _reference_humming_e8m0_weight_scale(w2_raw_scale)
    )
    torch.testing.assert_close(w1_exp_offset, w1_ref_offset)
    torch.testing.assert_close(w2_exp_offset, w2_ref_offset)
    torch.testing.assert_close(w1_residual, w1_ref_residual)
    torch.testing.assert_close(w2_residual, w2_ref_residual)
    if check_expert_residual_mapping:
        # E8M0 stores only an exponent, so the uniform +1 applied to W2 above
        # doubles its residual while leaving its folded offsets unchanged.
        torch.testing.assert_close(w2_residual, w1_residual * 2.0)
    expected_max_offset = min(raw_scale_high - raw_scale_low, 12)
    assert 1 <= int(w1_exp_offset.min().item()) <= expected_max_offset
    assert 1 <= int(w2_exp_offset.min().item()) <= expected_max_offset
    assert int(w1_exp_offset.max().item()) == expected_max_offset
    assert int(w2_exp_offset.max().item()) == expected_max_offset
    clamp_probe = _make_humming_e8m0_weight_scale((1, 64, 16), device)
    clamp_offset, clamp_residual, clamp_delta = _reference_humming_e8m0_weight_scale(
        clamp_probe
    )
    assert int(clamp_offset.max().item()) == 12
    assert int(clamp_delta.max().item()) == 2
    torch.testing.assert_close(
        clamp_residual.cpu(), torch.tensor([2.0**-12], dtype=torch.float32)
    )
    # Humming mode currently shares the FP8MXFP4 5-slot quant_scales contract;
    # slot 2 is reserved for the future post-MMA activation scale and is not
    # consumed by the runtime per-token FP8 activation quantization path.
    fc2_act_global = torch.ones((), device=device, dtype=torch.float32)

    _assert_humming_payload_rewrite_bit_equal(w1, w1_delta_scale_offsets, w1_processed)
    _assert_humming_payload_rewrite_bit_equal(w2, w2_delta_scale_offsets, w2_processed)

    w1_il = fused_moe.interleave_moe_weights_for_sm90_mixed_gemm(
        w1_processed, "fp4_fp8"
    )
    w2_il = fused_moe.interleave_moe_weights_for_sm90_mixed_gemm(
        w2_processed, "fp4_fp8"
    )
    w1_scale_il = fused_moe.interleave_moe_scales_for_sm90_mixed_gemm(w1_exp_offset)
    w2_scale_il = fused_moe.interleave_moe_scales_for_sm90_mixed_gemm(w2_exp_offset)
    if case_name == "small":
        torch.testing.assert_close(w1_il, w1_api_il)
        torch.testing.assert_close(w2_il, w2_api_il)
        torch.testing.assert_close(w1_scale_il, w1_api_scale_il)
        torch.testing.assert_close(w2_scale_il, w2_api_scale_il)
        torch.testing.assert_close(w1_residual, w1_api_residual)
        torch.testing.assert_close(w2_residual, w2_api_residual)

    router_logits = torch.randn(m, e, dtype=output_dtype, device=device)
    routing_weights, selected_local_experts = compute_routing(router_logits, top_k)
    selected_experts = selected_local_experts + start_expert
    assert int(selected_experts.min().item()) >= start_expert
    assert int(selected_experts.max().item()) < end_expert
    if ep_rank > 0:
        assert int(selected_experts.min().item()) >= e
    # Humming keeps the FP4->FP8 exponent-bias compensation in the epilogue for
    # this FP8 x MXFP4 path. Slots 1 and 4 are per-local-expert residuals; the
    # runtime maps each expert-permuted routed row to its expert before folding
    # the residual into that row's dynamic activation dequantization scale.
    humming_epilogue_compensation = 64.0
    fc1_residual_expert_scale = (
        w1_residual * humming_epilogue_compensation
    ).contiguous()
    fc2_residual_expert_scale = (
        w2_residual * humming_epilogue_compensation
    ).contiguous()
    assert fc1_residual_expert_scale.shape == (e,)
    assert fc2_residual_expert_scale.shape == (e,)
    if check_expert_residual_mapping and e > 1:
        assert torch.unique(fc1_residual_expert_scale).numel() > 1
        assert torch.unique(fc2_residual_expert_scale).numel() > 1
    quant_scales = [
        w1_scale_il.view(torch.int32),
        fc1_residual_expert_scale,
        fc2_act_global,
        w2_scale_il.view(torch.int32),
        fc2_residual_expert_scale,
    ]

    def run_flash(profile_ids=None):
        flash_output = torch.zeros(m, k, device=device, dtype=output_dtype)
        fused_moe.cutlass_fused_moe(
            x,
            selected_experts.to(torch.int32),
            routing_weights,
            w1_il,
            w2_il,
            output_dtype,
            quant_scales=quant_scales,
            use_w4_group_scaling=True,
            use_wfp4afp8_humming=True,
            ep_size=ep_size,
            ep_rank=ep_rank,
            output=flash_output,
            profile_ids=profile_ids,
        )
        return flash_output

    w1_ref = _dequant_mxfp4_humming_prescale_on_device(w1_processed, w1_exp_offset)
    w2_ref = _dequant_mxfp4_humming_prescale_on_device(w2_processed, w2_exp_offset)
    x_ref = x.to(torch.float32)
    ref_output = torch.zeros(m, k, dtype=torch.float32, device=device)
    print_ref_stats = os.environ.get("FLASHINFER_PRINT_PHASE3_REF_STATS", "0") == "1"
    for local_expert_id in range(e):
        global_expert_id = start_expert + local_expert_id
        mask = selected_experts == global_expert_id
        if not mask.any():
            continue
        batch_idx, nth_expert = torch.where(mask)
        w3_expert, w1_expert = torch.chunk(w1_ref[local_expert_id], 2, dim=0)
        x_rows = x_ref[batch_idx]
        fc1_amax = x_rows.abs().amax(dim=1)
        fc1_quant = torch.where(
            fc1_amax > 0,
            torch.full_like(fc1_amax, 448.0) / fc1_amax,
            torch.ones_like(fc1_amax),
        )
        x_fp8_tensor = (x_rows * fc1_quant[:, None]).to(torch.float8_e4m3fn)
        x_fp8 = x_fp8_tensor.to(torch.float32)
        route_fc1_scale = (1.0 / fc1_quant) * fc1_residual_expert_scale[local_expert_id]
        # FC1 token scale is applied in the GEMM epilogue before activation, so
        # both gated branches must be scaled before the SiLU/product.
        fc1_w1 = (x_fp8 @ w1_expert.t()) * route_fc1_scale[:, None]
        fc1_w3 = (x_fp8 @ w3_expert.t()) * route_fc1_scale[:, None]
        fc1 = F.silu(fc1_w1) * fc1_w3

        fc2_amax = fc1.abs().amax(dim=1)
        fc2_quant = torch.where(
            fc2_amax > 0,
            torch.full_like(fc2_amax, 448.0) / fc2_amax,
            torch.ones_like(fc2_amax),
        )
        fc1_fp8_tensor = (fc1 * fc2_quant[:, None]).to(torch.float8_e4m3fn)
        fc1_fp8 = fc1_fp8_tensor.to(torch.float32)
        route_fc2_scale = (1.0 / fc2_quant) * fc2_residual_expert_scale[local_expert_id]
        fc2 = (fc1_fp8 @ w2_ref[local_expert_id].t()) * route_fc2_scale[:, None]
        ref_output[batch_idx] += routing_weights[batch_idx, nth_expert, None] * fc2

    torch_ref_rtol, torch_ref_atol = case["torch_ref_tolerance"]
    ref_output = ref_output.to(output_dtype)

    def assert_flash_output(profile_label, flash_output):
        _assert_close_with_error_stats(
            flash_output,
            ref_output,
            label=f"{case_name}/{profile_label}: FlashInfer vs PyTorch reference",
            rtol=torch_ref_rtol,
            atol=torch_ref_atol,
            max_bad=case["torch_ref_max_bad"],
            print_stats=print_ref_stats,
        )

    profile_label = "autotune" if use_autotune else "default"
    with autotune(True) if use_autotune else nullcontext():
        assert_flash_output(profile_label, run_flash())


@pytest.mark.skipif(
    not is_sm90a_supported(torch.device("cuda")),
    reason="FP8xMXFP4 Humming tiny-amax regression requires SM90",
)
@pytest.mark.parametrize("tiny_stage", ["input", "post_activation"])
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_fp8_mxfp4_humming_tiny_amax_stays_finite(tiny_stage):
    """A tiny nonzero row must not overflow its dynamic FP8 scale."""
    torch.manual_seed(29)
    device = torch.device("cuda")
    e, m, n, k = 1, 1, 512, 512

    if tiny_stage == "input":
        x = torch.full((m, k), 3e-37, device=device, dtype=torch.bfloat16)
        fc1_expert_residual_scale = torch.ones(e, device=device)
    else:
        x = (torch.randn(m, k, device=device) * 0.05).to(torch.bfloat16)
        fc1_expert_residual_scale = torch.full((e,), 3e-18, device=device)
    w1 = torch.randint(0, 256, (e, 2 * n, k // 2), device=device, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (e, k, n // 2), device=device, dtype=torch.uint8)
    w1_raw_scale = torch.full(
        (e, 2 * n, k // 32), 122, device=device, dtype=torch.uint8
    )
    w2_raw_scale = torch.full((e, k, n // 32), 122, device=device, dtype=torch.uint8)

    w1_processed, w1_exp_offset, _ = (
        fused_moe.preprocess_moe_weights_for_sm90_mixed_gemm_humming(
            w1, w1_raw_scale, interleave=False
        )
    )
    w2_processed, w2_exp_offset, w2_residual = (
        fused_moe.preprocess_moe_weights_for_sm90_mixed_gemm_humming(
            w2, w2_raw_scale, interleave=False
        )
    )
    w1_il = fused_moe.interleave_moe_weights_for_sm90_mixed_gemm(
        w1_processed, "fp4_fp8"
    )
    w2_il = fused_moe.interleave_moe_weights_for_sm90_mixed_gemm(
        w2_processed, "fp4_fp8"
    )
    w1_scale_il = fused_moe.interleave_moe_scales_for_sm90_mixed_gemm(w1_exp_offset)
    w2_scale_il = fused_moe.interleave_moe_scales_for_sm90_mixed_gemm(w2_exp_offset)

    selected_experts = torch.zeros((m, 1), device=device, dtype=torch.int32)
    routing_weights = torch.ones((m, 1), device=device, dtype=torch.float32)
    output = torch.zeros((m, k), device=device, dtype=torch.bfloat16)
    fused_moe.cutlass_fused_moe(
        x,
        selected_experts,
        routing_weights,
        w1_il,
        w2_il,
        torch.bfloat16,
        quant_scales=[
            w1_scale_il.view(torch.int32),
            fc1_expert_residual_scale,
            torch.ones((), device=device, dtype=torch.float32),
            w2_scale_il.view(torch.int32),
            w2_residual * 64.0,
        ],
        use_w4_group_scaling=True,
        use_wfp4afp8_humming=True,
        output=output,
    )

    assert torch.isfinite(output).all()


# W4A8 Hopper interleaved path.
#
# Strict-tolerance envelope: h == intermediate_size == 512 with e == 2 only.
# Larger shapes exceed assert_close(rtol=1e-2, atol=2e-1) because of FP8 + INT4
# accumulation noise. The slightly wider absolute tolerance keeps sparse
# Hopper/toolchain-dependent mismatches inside the test envelope while still
# rejecting broad correctness failures.
W4A8_CORRECTNESS_CONFIGS = [
    (1, 512, 2, 2, 512),
    (4, 512, 2, 2, 512),
    (4097, 512, 2, 2, 512),  # expanded_num_rows=8194 -> kProcessRows=4 tail check
]


def _run_w4a8_moe_hopper(
    batch_size,
    hidden_size,
    num_experts,
    top_k,
    intermediate_size,
    dtype=torch.bfloat16,
    use_autotune=False,
    use_workspace=False,
):
    torch.manual_seed(42)
    group_size = 128
    e, m, n, k = num_experts, batch_size, intermediate_size, hidden_size
    affine_coeff = 0.005
    device = torch.device("cuda")

    x = torch.randn(m, k, dtype=dtype, device=device)
    router_logits = torch.randn(m, e, dtype=dtype, device=device)
    w1_weight = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=device)
    w2_weight = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, device=device)
    w3_weight = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=device)

    w1_scale = (
        torch.randn(e, n, k // group_size, dtype=dtype, device=device) * affine_coeff
    )
    w2_scale = (
        torch.randn(e, k, n // group_size, dtype=dtype, device=device) * affine_coeff
    )
    w3_scale = (
        torch.randn(e, n, k // group_size, dtype=dtype, device=device) * affine_coeff
    )
    w1_pre_quant_scale = torch.rand(k, dtype=dtype, device=device) * 0.1 + 0.95
    w2_pre_quant_scale = torch.rand(n, dtype=dtype, device=device) * 0.1 + 0.95
    w3_pre_quant_scale = torch.rand(k, dtype=dtype, device=device) * 0.1 + 0.95
    input_scale = torch.rand(1, dtype=torch.float32, device=device) * 0.2 + 0.1
    weight_scale_2 = torch.ones(e, 1, dtype=torch.float32, device=device)

    fc1_weights = torch.cat([w3_weight, w1_weight], dim=1)
    fc2_weights = w2_weight
    fc1_weights_il = fused_moe.interleave_moe_weights_for_sm90_mixed_gemm(
        fc1_weights.contiguous().view(torch.uint8), "int4"
    )
    fc2_weights_il = fused_moe.interleave_moe_weights_for_sm90_mixed_gemm(
        fc2_weights.contiguous().view(torch.uint8), "int4"
    )

    # Weight scales: bf16 bit-pattern trick; act scales stay in native dtype.
    w3_w1_scales = torch.cat([w3_scale, w1_scale], dim=1)
    w3_w1_scales_out = fused_moe.interleave_moe_scales_for_sm90_mixed_gemm(
        w3_w1_scales.to(torch.bfloat16).view(dtype), group_size
    )
    w2_scales_out = fused_moe.interleave_moe_scales_for_sm90_mixed_gemm(
        w2_scale.to(torch.bfloat16).view(dtype), group_size
    )

    w3_w1_input_scale_max = input_scale.max()
    fc31_act_scale = (
        torch.max(w1_pre_quant_scale, w3_pre_quant_scale) / w3_w1_input_scale_max
    ).to(dtype)
    fc2_act_scale = (w2_pre_quant_scale / input_scale).to(dtype)
    fc31_alpha = (weight_scale_2.squeeze(-1) * w3_w1_input_scale_max).float()
    fc2_alpha = (weight_scale_2.squeeze(-1) * input_scale.squeeze(-1)).float()
    zero_1 = torch.empty(0, dtype=dtype, device=device)
    zero_2 = torch.empty(0, dtype=dtype, device=device)

    quant_scales = (
        w3_w1_scales_out,
        w2_scales_out,
        fc31_act_scale,
        fc2_act_scale,
        zero_1,
        zero_2,
        fc31_alpha,
        fc2_alpha,
    )

    routing_weights, selected_experts = compute_routing(router_logits, top_k)
    flash_output = torch.zeros_like(x)
    workspace_buffer = None
    if use_workspace:
        workspace_bytes = fused_moe.cutlass_fused_moe_workspace_size(
            m,
            k,
            n,
            e,
            top_k,
            x_dtype=dtype,
            weight_dtype=fc1_weights_il.dtype,
            output_dtype=dtype,
            use_w4_group_scaling=True,
            use_packed_weights=True,
            device=device,
        )
        workspace_buffer = torch.empty(
            workspace_bytes, dtype=torch.uint8, device=device
        )
    with autotune(True) if use_autotune else nullcontext():
        fused_moe.cutlass_fused_moe(
            x,
            selected_experts.to(torch.int32),
            routing_weights,
            fc1_weights_il,
            fc2_weights_il,
            dtype,
            quant_scales=quant_scales,
            use_w4_group_scaling=True,
            output=flash_output,
            use_packed_weights=True,
            workspace_buffer=workspace_buffer,
        )

    w31_list, w2_list = [], []
    for e_idx in range(num_experts):
        ws2 = weight_scale_2[e_idx]
        w1_dq = dequantize_int4_to_dtype(
            w1_weight[e_idx], w1_scale[e_idx], group_size, dtype, ws2
        )
        w3_dq = dequantize_int4_to_dtype(
            w3_weight[e_idx], w3_scale[e_idx], group_size, dtype, ws2
        )
        w2_dq = dequantize_int4_to_dtype(
            w2_weight[e_idx], w2_scale[e_idx], group_size, dtype, ws2
        )
        w31_list.append(torch.cat([w3_dq, w1_dq], dim=0))
        w2_list.append(w2_dq)

    input_scale_for_ref = torch.full(
        (num_experts,),
        input_scale.item(),
        dtype=input_scale.dtype,
        device=input_scale.device,
    )
    ref_output = torch_moe_w4a8(
        num_experts,
        x,
        torch.stack(w31_list, dim=0),
        torch.stack(w2_list, dim=0),
        selected_experts,
        routing_weights,
        fc1_input_scale=input_scale_for_ref,
        fc2_input_scale=input_scale_for_ref,
        fc1_pre_quant_scale=torch.max(w1_pre_quant_scale, w3_pre_quant_scale),
        fc2_pre_quant_scale=w2_pre_quant_scale,
        fc1_weight_scale_2=weight_scale_2.squeeze(-1),
        fc2_weight_scale_2=weight_scale_2.squeeze(-1),
    )
    torch.testing.assert_close(ref_output, flash_output, rtol=1e-2, atol=2e-1)


@pytest.mark.skipif(
    not is_sm90a_supported(torch.device("cuda")),
    reason="W4A8 MoE (Hopper mixed-input) requires SM90",
)
@pytest.mark.parametrize(
    "batch_size,hidden_size,num_experts,top_k,intermediate_size",
    W4A8_CORRECTNESS_CONFIGS,
    ids=[f"m{c[0]}_h{c[1]}_e{c[2]}_k{c[3]}" for c in W4A8_CORRECTNESS_CONFIGS],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_w4a8_hopper_correctness(
    batch_size, hidden_size, num_experts, top_k, intermediate_size, dtype
):
    _run_w4a8_moe_hopper(
        batch_size, hidden_size, num_experts, top_k, intermediate_size, dtype=dtype
    )


@pytest.mark.skipif(
    not is_sm90a_supported(torch.device("cuda")),
    reason="W4A8 MoE (Hopper mixed-input) requires SM90",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_w4a8_hopper_autotune():
    _run_w4a8_moe_hopper(4, 512, 2, 2, 512, dtype=torch.bfloat16, use_autotune=True)


@pytest.mark.skipif(
    not is_sm90a_supported(torch.device("cuda")),
    reason="W4A8 MoE (Hopper mixed-input) requires SM90",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_workspace_exact_size_accepted_with_packed_weights():
    _run_w4a8_moe_hopper(
        1,
        512,
        2,
        2,
        512,
        dtype=torch.bfloat16,
        use_workspace=True,
    )


# ---------------------------------------------------------------------------
# Workspace buffer tests (issue #3364, Option A)
# ---------------------------------------------------------------------------
_WS_CFG = dict(
    hidden_size=256,
    intermediate_size=512,
    num_experts=8,
    top_k=2,
    dtype=torch.bfloat16,
)


def _make_ws_inputs(num_tokens, cfg=_WS_CFG):
    E, K, H = cfg["num_experts"], cfg["top_k"], cfg["hidden_size"]
    I = cfg["intermediate_size"]
    dtype = cfg["dtype"]
    x = torch.randn(num_tokens, H, dtype=dtype, device="cuda")
    topk_ids = torch.stack(
        [torch.randperm(E, device="cuda")[:K] for _ in range(num_tokens)]
    ).to(torch.int32)
    topk_w = torch.softmax(torch.randn(num_tokens, K, device="cuda"), dim=1)
    w1 = torch.randn(E, 2 * I, H, dtype=dtype, device="cuda") * 0.01
    w2 = torch.randn(E, H, I, dtype=dtype, device="cuda") * 0.01
    return x, topk_ids, topk_w, w1, w2


def _call_ws(x, topk_ids, topk_w, w1, w2, workspace_buffer=None, **kwargs):
    from flashinfer.fused_moe.core import cutlass_fused_moe

    return cutlass_fused_moe(
        x,
        topk_ids,
        topk_w,
        w1,
        w2,
        output_dtype=x.dtype,
        quant_scales=[],
        use_fused_finalize=False,
        tune_max_num_tokens=max(x.shape[0], 256),
        workspace_buffer=workspace_buffer,
        **kwargs,
    )


def _ws_size(num_tokens, cfg=_WS_CFG, *, ep_size=1, ep_rank=0, device=None):
    from flashinfer.fused_moe.core import cutlass_fused_moe_workspace_size

    return cutlass_fused_moe_workspace_size(
        num_tokens,
        cfg["hidden_size"],
        cfg["intermediate_size"],
        cfg["num_experts"] * ep_size,
        cfg["top_k"],
        x_dtype=cfg["dtype"],
        weight_dtype=cfg["dtype"],
        ep_size=ep_size,
        ep_rank=ep_rank,
        use_fused_finalize=False,
        device=device,
    )


@_CUTLASS_MOE_ARCH_SKIP
def test_workspace_size_positive_and_monotonic():
    sizes = [_ws_size(n) for n in [256, 1024, 4096, 8192]]
    assert all(s > 0 for s in sizes)
    assert all(sizes[i] <= sizes[i + 1] for i in range(len(sizes) - 1))


@_CUTLASS_MOE_ARCH_SKIP
def test_workspace_buffered_matches_unbuffered():
    inputs = _make_ws_inputs(256)
    out_unbuf = _call_ws(*inputs)[0]
    ws = torch.empty(_ws_size(256), dtype=torch.uint8, device="cuda")
    out_buf = _call_ws(*inputs, workspace_buffer=ws)[0]
    torch.testing.assert_close(out_unbuf, out_buf, rtol=0, atol=0)


@_CUTLASS_MOE_ARCH_SKIP
def test_workspace_exact_size_accepted():
    inputs = _make_ws_inputs(256)
    ws = torch.empty(_ws_size(256), dtype=torch.uint8, device="cuda")
    _call_ws(*inputs, workspace_buffer=ws)  # must not raise


@_CUTLASS_MOE_ARCH_SKIP
def test_workspace_exact_size_accepted_with_ep():
    inputs = _make_ws_inputs(256)
    ws = torch.empty(
        _ws_size(256, ep_size=2, ep_rank=0),
        dtype=torch.uint8,
        device="cuda",
    )
    _call_ws(*inputs, workspace_buffer=ws, ep_size=2, ep_rank=0)


@_CUTLASS_MOE_ARCH_SKIP
def test_workspace_undersized_rejected():
    inputs = _make_ws_inputs(256)
    ws = torch.empty(1, dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match="workspace_buffer too small"):
        _call_ws(*inputs, workspace_buffer=ws)


@_CUTLASS_MOE_ARCH_SKIP
def test_workspace_wrong_dtype_rejected():
    inputs = _make_ws_inputs(256)
    ws = torch.empty(_ws_size(256), dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="dtype must be int8 or uint8"):
        _call_ws(*inputs, workspace_buffer=ws)


@_CUTLASS_MOE_ARCH_SKIP
def test_workspace_cpu_tensor_rejected():
    inputs = _make_ws_inputs(256)
    ws = torch.empty(_ws_size(256), dtype=torch.uint8, device="cpu")
    with pytest.raises(RuntimeError, match="CUDA tensor"):
        _call_ws(*inputs, workspace_buffer=ws)


@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="workspace device-guard test requires two CUDA devices",
)
@_CUTLASS_MOE_ARCH_SKIP
@pytest.mark.gpu_resources(count=2)
def test_workspace_device_tracks_input_not_current_device():
    with torch.cuda.device(1):
        inputs = _make_ws_inputs(64)
        n = _ws_size(64, device=torch.device("cuda:1"))
        ws = torch.empty(n, dtype=torch.uint8, device="cuda:1")

    with torch.cuda.device(0):
        _call_ws(*inputs, workspace_buffer=ws)
        torch.cuda.synchronize(1)
        assert torch.cuda.current_device() == 0

        wrong_device_ws = torch.empty(n, dtype=torch.uint8, device="cuda:0")
        with pytest.raises(RuntimeError, match="does not match input device"):
            _call_ws(*inputs, workspace_buffer=wrong_device_ws)


@_CUTLASS_MOE_ARCH_SKIP
def test_workspace_wrong_ndim_rejected():
    inputs = _make_ws_inputs(256)
    n = _ws_size(256)
    ws = torch.empty(n // 2, 2, dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match="1-D"):
        _call_ws(*inputs, workspace_buffer=ws)


@_CUTLASS_MOE_ARCH_SKIP
def test_workspace_noncontiguous_rejected():
    inputs = _make_ws_inputs(64)
    n = _ws_size(64)
    # stride-2 slice: 1-D but non-contiguous
    ws = torch.empty(n * 2, dtype=torch.uint8, device="cuda")[::2]
    assert not ws.is_contiguous()
    with pytest.raises(RuntimeError, match="contiguous"):
        _call_ws(*inputs, workspace_buffer=ws)


@_CUTLASS_MOE_ARCH_SKIP
def test_workspace_size_rejects_nonpositive_dims():
    from flashinfer.fused_moe.core import cutlass_fused_moe_workspace_size

    base = dict(
        hidden_size=256,
        intermediate_size=512,
        num_experts_total=8,
        top_k=2,
        x_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
    )
    with pytest.raises(ValueError, match="max_num_tokens"):
        cutlass_fused_moe_workspace_size(0, **base)
    with pytest.raises(ValueError, match="max_num_tokens"):
        cutlass_fused_moe_workspace_size(-1, **base)
    with pytest.raises(ValueError, match="hidden_size"):
        cutlass_fused_moe_workspace_size(64, **{**base, "hidden_size": -1})
    with pytest.raises(ValueError, match="intermediate_size"):
        cutlass_fused_moe_workspace_size(64, **{**base, "intermediate_size": -1})
    with pytest.raises(ValueError, match="num_experts_total"):
        cutlass_fused_moe_workspace_size(64, **{**base, "num_experts_total": 0})
    with pytest.raises(ValueError, match="top_k"):
        cutlass_fused_moe_workspace_size(64, **{**base, "top_k": 0})
    with pytest.raises(ValueError, match="divisible"):
        cutlass_fused_moe_workspace_size(
            64, **{**base, "num_experts_total": 7}, ep_size=2
        )


@_CUTLASS_MOE_ARCH_SKIP
def test_workspace_no_alloc_during_buffered_call():
    inputs = _make_ws_inputs(512)
    ws = torch.empty(_ws_size(512), dtype=torch.uint8, device="cuda")
    # warm tactic cache
    _call_ws(*inputs)
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    _call_ws(*inputs, workspace_buffer=ws)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()

    # only the output tensor (~H * num_tokens * 2 bytes) should appear
    max_expected = 512 * _WS_CFG["hidden_size"] * 2 * 4  # 4x slack
    assert peak - before <= max_expected, (
        f"workspace_peak={peak - before} exceeds output-only budget {max_expected}"
    )


@_CUTLASS_MOE_ARCH_SKIP
def test_workspace_cuda_graph_capture_replay():
    num_tokens = 128
    inputs = _make_ws_inputs(num_tokens)
    ws = torch.empty(_ws_size(num_tokens), dtype=torch.uint8, device="cuda")

    # warm up outside the graph
    for _ in range(3):
        _call_ws(*inputs, workspace_buffer=ws)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _call_ws(*inputs, workspace_buffer=ws)
    graph.replay()
    torch.cuda.synchronize()

    out_eager = _call_ws(*inputs, workspace_buffer=ws)
    out_t = out[0] if isinstance(out, (list, tuple)) else out
    out_e = out_eager[0] if isinstance(out_eager, (list, tuple)) else out_eager
    torch.testing.assert_close(out_t, out_e, rtol=0, atol=0)


def _small_moe_inputs(m, hidden, inter, e, top_k, dtype=torch.bfloat16):
    w31 = torch.randn(e, 2 * inter, hidden, dtype=dtype, device="cuda") / 10
    w2 = torch.randn(e, hidden, inter, dtype=dtype, device="cuda") / 10
    logits = torch.randn(m, e, dtype=torch.float32, device="cuda")
    weights, ids = torch.topk(torch.softmax(logits, -1), top_k)
    return w31, w2, weights.float().contiguous(), ids.to(torch.int)


@_CUTLASS_MOE_ARCH_SKIP
def test_vectorized_kernel_rejects_misaligned_input():
    """The vectorized expand/activation kernels need 16B-aligned rows; a
    misaligned input base must fail fast on the host with a clear diagnostic
    instead of an IMA (device asserts are compiled out in release builds)."""
    torch.manual_seed(42)
    m, hidden, inter, e, top_k = 4, 128, 128, 8, 2
    w31, w2, weights, ids = _small_moe_inputs(m, hidden, inter, e, top_k)

    # Contiguous view whose base is 2B- but not 16B-aligned.
    buf = torch.randn(m * hidden + 8, dtype=torch.bfloat16, device="cuda")
    x = buf[1 : 1 + m * hidden].view(m, hidden)
    assert x.is_contiguous() and x.data_ptr() % 16 != 0

    with pytest.raises(Exception, match="16B-aligned"):
        fused_moe.cutlass_fused_moe(
            x,
            ids,
            weights,
            w31,
            w2,
            torch.bfloat16,
            quant_scales=None,
            output=torch.empty_like(x),
        )


def _load_prequant_scale_test_module():
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import gen_jit_spec
    from flashinfer.jit.utils import write_if_different

    gen_dir = jit_env.FLASHINFER_GEN_SRC_DIR / "test_prequant_scale_bounds"
    gen_dir.mkdir(parents=True, exist_ok=True)
    binding = gen_dir / "prequant_scale_test_binding.cu"
    src = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <tvm/ffi/container/tensor.h>
#include "tvm_ffi_utils.h"
#include "tensorrt_llm/kernels/preQuantScaleKernel.h"

using tvm::ffi::Optional;
using tvm::ffi::TensorView;

void run_prequant_scale(TensorView out, TensorView act, TensorView scale,
                        int64_t rows, int64_t cols, Optional<TensorView> valid_tokens) {
  cudaStream_t stream = get_stream(act.device());
  int64_t const* valid_ptr =
      valid_tokens.has_value() ? static_cast<int64_t const*>(valid_tokens.value().data_ptr())
                               : nullptr;
  auto in_dt = act.dtype();
  auto out_dt = out.dtype();
  if (in_dt.code == kDLBfloat && in_dt.bits == 16 && out_dt.code == kDLBfloat && out_dt.bits == 16) {
    tensorrt_llm::kernels::apply_per_channel_scale_kernel_launcher<__nv_bfloat16, __nv_bfloat16>(
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<__nv_bfloat16 const*>(act.data_ptr()),
        static_cast<__nv_bfloat16 const*>(scale.data_ptr()),
        static_cast<int>(rows), static_cast<int>(cols), valid_ptr, stream);
  } else if (in_dt.code == kDLFloat && in_dt.bits == 16 && out_dt.code == kDLFloat && out_dt.bits == 16) {
    tensorrt_llm::kernels::apply_per_channel_scale_kernel_launcher<half, half>(
        static_cast<half*>(out.data_ptr()),
        static_cast<half const*>(act.data_ptr()),
        static_cast<half const*>(scale.data_ptr()),
        static_cast<int>(rows), static_cast<int>(cols), valid_ptr, stream);
  } else {
    tensorrt_llm::kernels::apply_per_channel_scale_kernel_launcher<__nv_bfloat16, __nv_fp8_e4m3>(
        static_cast<__nv_fp8_e4m3*>(out.data_ptr()),
        static_cast<__nv_bfloat16 const*>(act.data_ptr()),
        static_cast<__nv_bfloat16 const*>(scale.data_ptr()),
        static_cast<int>(rows), static_cast<int>(cols), valid_ptr, stream);
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_prequant_scale, run_prequant_scale);
"""
    write_if_different(binding, src)
    spec = gen_jit_spec(
        "test_prequant_scale_bounds",
        [
            binding,
            jit_env.FLASHINFER_CSRC_DIR
            / "nv_internal/tensorrt_llm/kernels/preQuantScaleKernel.cu",
        ],
        extra_cuda_cflags=["-DENABLE_BF16", "-DENABLE_FP8"],
        extra_include_paths=[
            jit_env.FLASHINFER_CSRC_DIR / "nv_internal",
            jit_env.FLASHINFER_CSRC_DIR / "nv_internal/include",
        ],
    )
    return spec.build_and_load()


@_CUTLASS_MOE_ARCH_SKIP
@pytest.mark.parametrize(
    "rows,cols",
    [
        (1025, 4096),  # kProcessRows = 4, 1 valid row in last block
        (4099, 4096),  # kProcessRows = 8, 3 valid rows in last block
        (16389, 4096),  # kProcessRows = 16, 5 valid rows in last block
    ],
)
@pytest.mark.parametrize(
    "in_dtype,out_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float8_e4m3fn),
    ],
)
def test_prequant_scale_kernel_row_bounds(rows, cols, in_dtype, out_dtype):
    """Regression test for #23011: apply_per_channel_scale must not read or
    write past `rows` or `*num_valid_tokens_ptr` when kProcessRows > 1."""
    if out_dtype == torch.float8_e4m3fn and get_compute_capability(
        torch.device("cuda")
    ) < (8, 9):
        pytest.skip("FP8 E4M3 requires SM89+")
    torch.manual_seed(0)
    mod = _load_prequant_scale_test_module()
    guard_rows = 16
    act = torch.randn(rows, cols, dtype=in_dtype, device="cuda")
    scale = torch.rand(cols, dtype=in_dtype, device="cuda") * 0.5 + 0.75

    # 1. Exact `rows` bound with 16 canary rows immediately past `rows`.
    canary_val = 7.0
    out_full = torch.full(
        (rows + guard_rows, cols), canary_val, dtype=in_dtype, device="cuda"
    )
    if out_dtype == torch.float8_e4m3fn:
        out_full = out_full.to(out_dtype)
    mod.run_prequant_scale(out_full[:rows], act, scale, rows, cols, None)
    expected_canary = torch.full(
        (guard_rows, cols), canary_val, dtype=in_dtype, device="cuda"
    )
    if out_dtype == torch.float8_e4m3fn:
        expected_canary = expected_canary.to(out_dtype)
        assert torch.equal(
            out_full[rows:].view(torch.uint8), expected_canary.view(torch.uint8)
        )
        ref = (act * scale).to(out_dtype)
        assert torch.equal(out_full[:rows].view(torch.uint8), ref.view(torch.uint8))
    else:
        assert torch.equal(out_full[rows:], expected_canary)
        ref = act * scale
        assert torch.equal(out_full[:rows], ref)

    # 2. Dynamic `*num_valid_tokens_ptr` smaller than `rows` and non-multiple of kProcessRows.
    valid_n = rows - 2
    valid_tensor = torch.tensor([valid_n], dtype=torch.int64, device="cuda")
    out_dyn = expected_canary[:1].expand(rows, cols).clone()
    mod.run_prequant_scale(out_dyn, act, scale, rows, cols, valid_tensor)
    tail_ref = expected_canary[:1].expand(rows - valid_n, cols)
    if out_dtype == torch.float8_e4m3fn:
        assert torch.equal(
            out_dyn[valid_n:].view(torch.uint8), tail_ref.view(torch.uint8)
        )
    else:
        assert torch.equal(out_dyn[valid_n:], tail_ref)


# ---------------------------------------------------------------------------
# Device-side token count (num_active_tokens) and fp32 output
# ---------------------------------------------------------------------------
_NAT_FILL = 7.0
_NAT_HIDDEN, _NAT_INTER, _NAT_EXPERTS, _NAT_TOP_K = 256, 256, 8, 2


def _num_active_tokens_case(
    num_rows,
    num_active,
    *,
    seed=0,
    ep_size=2,
    ep_rank=1,
    bias=False,
    dtype=torch.bfloat16,
):
    """An expert-parallel case for the device token count. Rows at or beyond ``num_active``
    carry stale routing ids that name a local expert, so a kernel that reads them does extra
    work and writes those rows. The last live row routes only to the other rank's experts, so
    the finalize has to handle a live token without a local expert."""
    torch.manual_seed(seed)
    local = _NAT_EXPERTS // ep_size
    x = torch.randn(num_rows, _NAT_HIDDEN, dtype=dtype, device="cuda") / 5
    w31 = (
        torch.randn(local, 2 * _NAT_INTER, _NAT_HIDDEN, dtype=dtype, device="cuda") / 5
    )
    w2 = torch.randn(local, _NAT_HIDDEN, _NAT_INTER, dtype=dtype, device="cuda") / 5
    router_logits = torch.randn(
        num_rows, _NAT_EXPERTS, dtype=torch.float32, device="cuda"
    )
    routing_weights, selected_experts = compute_routing(router_logits, _NAT_TOP_K)
    selected_experts = selected_experts.to(torch.int32)
    other_rank = (ep_rank + 1) % ep_size
    selected_experts[num_active - 1] = (
        torch.arange(_NAT_TOP_K, dtype=torch.int32, device="cuda") + other_rank * local
    )
    selected_experts[num_active:] = ep_rank * local
    kwargs = dict(quant_scales=None, ep_size=ep_size, ep_rank=ep_rank)
    if bias:
        kwargs["fc1_expert_biases"] = (
            torch.randn(local, 2 * _NAT_INTER, dtype=dtype, device="cuda") / 5
        )
        kwargs["fc2_expert_biases"] = (
            torch.randn(local, _NAT_HIDDEN, dtype=dtype, device="cuda") / 5
        )
    return dict(
        x=x,
        selected_experts=selected_experts,
        routing_weights=routing_weights,
        w31=w31,
        w2=w2,
        count=torch.tensor([num_active], dtype=torch.int32, device="cuda"),
        num_active=num_active,
        kwargs=kwargs,
    )


def _nat_call(case, output_dtype, out, rows=None, **overrides):
    """Run the kernel on the first ``rows`` rows of the case (all when None) into ``out``."""
    n = case["x"].shape[0] if rows is None else rows
    fused_moe.cutlass_fused_moe(
        case["x"][:n].contiguous(),
        case["selected_experts"][:n].contiguous(),
        case["routing_weights"][:n].contiguous(),
        case["w31"],
        case["w2"],
        output_dtype,
        output=out,
        **dict(case["kwargs"], **overrides),
    )
    return out


def _nat_bounded(case, output_dtype, **overrides):
    """The bounded call: the whole buffer with ``num_active_tokens``, output pre-filled."""
    out = torch.full(case["x"].shape, _NAT_FILL, dtype=output_dtype, device="cuda")
    return _nat_call(
        case, output_dtype, out, num_active_tokens=case["count"], **overrides
    )


def _nat_reference(case, **overrides):
    """The unbounded kernel on the live prefix alone, in the case's dtype, unfused finalize,
    pre-filled."""
    n, dtype = case["num_active"], case["x"].dtype
    out = torch.full((n, _NAT_HIDDEN), _NAT_FILL, dtype=dtype, device="cuda")
    return _nat_call(case, dtype, out, rows=n, use_fused_finalize=False, **overrides)


def _nat_check(case, out, ref, *, enable_alltoall=False):
    """The contract: live rows match the unbounded kernel, rows past the count are untouched,
    and a live row without a local expert is zeroed (left alone under all-to-all)."""
    n = case["num_active"]
    torch.testing.assert_close(out[:n].to(ref.dtype), ref, rtol=1e-2, atol=1e-2)
    assert torch.equal(out[n:], torch.full_like(out[n:], _NAT_FILL)), (
        "rows past the count written"
    )
    expected = _NAT_FILL if enable_alltoall else 0.0
    assert torch.equal(out[n - 1], torch.full_like(out[n - 1], expected))


@pytest.mark.parametrize(
    "num_rows,num_active,dtype",
    [(128, 50, torch.bfloat16), (512, 300, torch.bfloat16), (128, 50, torch.float16)],
)
@pytest.mark.parametrize("enable_alltoall", [False, True])
@pytest.mark.parametrize("bias", [False, True])
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_num_active_tokens(num_rows, num_active, dtype, enable_alltoall, bias):
    """Rows at or beyond ``num_active_tokens`` are ignored (stale routing ids included) and left
    untouched, the live rows match the unbounded kernel, and the fp32 output is the bf16 or fp16
    output's accumulation before its final rounding: both bounded calls take the default tactic
    and the unfused finalize. (128, 50) takes the fused single-block expert-map prologue,
    (512, 300) the three-step one. Biases are read in the GEMM dtype for both output dtypes."""
    case = _num_active_tokens_case(num_rows, num_active, bias=bias, dtype=dtype)
    ref = _nat_reference(case, enable_alltoall=enable_alltoall, profile_ids=[-1, -1])
    out_half = _nat_bounded(
        case, dtype, enable_alltoall=enable_alltoall, profile_ids=[-1, -1]
    )
    out_fp32 = _nat_bounded(
        case, torch.float32, enable_alltoall=enable_alltoall, profile_ids=[-1, -1]
    )
    _nat_check(case, out_half, ref, enable_alltoall=enable_alltoall)
    _nat_check(case, out_fp32, ref, enable_alltoall=enable_alltoall)
    assert torch.equal(out_fp32[:num_active].to(dtype), out_half[:num_active])


@_CUTLASS_MOE_ARCH_SKIP
def test_moe_num_active_tokens_cuda_graph_replay():
    """One captured graph replayed at two counts over rewritten inputs: each replay equals the
    eager bounded call, rows between the second and the first count keep the first replay's
    values, rows past the first count keep the fill. The count tensor is the fixed-address int32
    scalar the API is for, and the workspace is the pre-sized buffer a graph needs."""
    num_rows, first, second = 512, 300, 100
    case = _num_active_tokens_case(num_rows, first)
    workspace = torch.empty(
        fused_moe.cutlass_fused_moe_workspace_size(
            num_rows,
            _NAT_HIDDEN,
            _NAT_INTER,
            _NAT_EXPERTS,
            _NAT_TOP_K,
            x_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            output_dtype=torch.float32,
            ep_size=2,
            ep_rank=1,
            use_fused_finalize=False,
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    out = torch.full(
        (num_rows, _NAT_HIDDEN), _NAT_FILL, dtype=torch.float32, device="cuda"
    )
    overrides = dict(
        num_active_tokens=case["count"],
        workspace_buffer=workspace,
        profile_ids=[-1, -1],
    )
    for _ in range(2):  # runner construction and allocator warm-up outside the capture
        _nat_call(case, torch.float32, out, **overrides)
    torch.cuda.synchronize()
    out.fill_(_NAT_FILL)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _nat_call(case, torch.float32, out, **overrides)
    torch.cuda.synchronize()

    def rewrite_inputs(seed, num_active):
        fresh = _num_active_tokens_case(num_rows, num_active, seed=seed)
        for name in ("x", "selected_experts", "routing_weights", "w31", "w2"):
            case[name].copy_(fresh[name])
        case["count"].fill_(num_active)
        case["num_active"] = num_active

    rewrite_inputs(1, first)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, _nat_bounded(case, torch.float32, profile_ids=[-1, -1]))
    after_first = out.clone()

    rewrite_inputs(2, second)
    graph.replay()
    torch.cuda.synchronize()
    expected = _nat_bounded(case, torch.float32, profile_ids=[-1, -1])
    assert torch.equal(out[:second], expected[:second])
    assert torch.equal(out[second:], after_first[second:])


@_CUTLASS_MOE_ARCH_SKIP
def test_moe_num_active_tokens_every_gemm2_tactic():
    """With the count every GEMM2 tactic the runner offers leaves the rows past the count alone,
    and no runner with the fused finalize is built for a bounded call: the FINALIZE epilogue,
    which zero-fills the whole output, is not in the tactic list it can select from."""
    case = _num_active_tokens_case(128, 50)
    major, minor = get_compute_capability(torch.device("cuda"))
    runner_dict = get_cutlass_fused_moe_module(
        f"{major * 10 + minor}"
    ).MoERunner.runner_dict
    runners_before = set(runner_dict)
    ref = _nat_reference(case, profile_ids=[-1, -1])
    _nat_check(case, _nat_bounded(case, torch.bfloat16, profile_ids=[-1, -1]), ref)
    # (x, weight, output, deepseek_fp8, w4_group, mxfp8_act, packed, fused_finalize, humming)
    runner = runner_dict[
        (
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            False,
            False,
            False,
            False,
            False,
            False,
        )
    ]
    gemm1_count = runner.get_gemm1_tactic_count()
    gemm2_count = runner.get_gemm2_tactic_count()
    assert gemm2_count > 0
    ran, rejected = 0, []
    for tactic in range(gemm2_count):
        try:
            out = _nat_bounded(
                case, torch.bfloat16, profile_ids=[-1, gemm1_count + tactic]
            )
            torch.cuda.synchronize()
        except (
            RuntimeError
        ) as err:  # a tactic this shape cannot run says nothing about the count
            rejected.append((tactic, str(err).splitlines()[0][:120]))
            continue
        ran += 1
        _nat_check(case, out, ref)
    assert ran, rejected
    new_runners = set(runner_dict) - runners_before
    assert all(key[7] is False for key in new_runners), new_runners


@_CUTLASS_MOE_ARCH_SKIP
def test_moe_num_active_tokens_autotune():
    """Autotuning a bounded fp32 call profiles the unfused runner (GEMM2 buffers in the GEMM
    dtype) and keeps the contract; the call outside the tuning context reuses the winner."""
    case = _num_active_tokens_case(512, 300)
    ref = _nat_reference(case)
    with autotune(True):
        _nat_check(case, _nat_bounded(case, torch.float32), ref)
    _nat_check(case, _nat_bounded(case, torch.float32), ref)


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] not in [10],
    reason="MXFP8xMXFP8 is only supported on SM100 for now",
)
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_num_active_tokens_mxfp8_fp32_output():
    """MXFP8 activations with the count and fp32 output: the GEMMs produce bf16 and the finalize
    stores the fp32 accumulation. Live rows match the unbounded bf16 kernel, rows past the count
    are untouched, and fp32 rounded to bf16 equals the bounded bf16 output."""
    torch.manual_seed(0)
    num_rows, num_active = 256, 100
    hidden, inter, e, top_k = _NAT_HIDDEN, _NAT_INTER, _NAT_EXPERTS, _NAT_TOP_K
    x = torch.randn(num_rows, hidden, dtype=torch.bfloat16, device="cuda")
    w1 = torch.randn((e, 2 * inter, hidden), device="cuda", dtype=torch.bfloat16) / 10
    w2 = torch.randn((e, hidden, inter), device="cuda", dtype=torch.bfloat16) / 10
    mxfp8_w1, w1_scale = quant_mxfp8_batches(w1, e)
    mxfp8_w2, w2_scale = quant_mxfp8_batches(w2, e)
    quant_scales = [
        pack_mxfp8_scales_u8_to_int32_batches(w1_scale, 2 * inter, hidden),
        torch.ones(e, device="cuda", dtype=torch.float32),
        pack_mxfp8_scales_u8_to_int32_batches(w2_scale, hidden, inter),
        torch.ones(e, device="cuda", dtype=torch.float32),
    ]
    router_logits = torch.randn(num_rows, e, dtype=torch.float32, device="cuda")
    routing_weights, selected_experts = compute_routing(router_logits, top_k)
    selected_experts = selected_experts.to(torch.int32)
    selected_experts[num_active:] = 3  # stale ids past the count name an expert
    count = torch.tensor([num_active], dtype=torch.int32, device="cuda")

    def run(rows, output_dtype, **overrides):
        # A prefix quantizes to the same fp8 values row by row; its block scales come from its
        # own quantization, in the swizzled layout the kernel expects for that many rows.
        x_fp8, x_sf = mxfp8_quantize(x[:rows].contiguous(), True, 32)
        out = torch.full((rows, hidden), _NAT_FILL, dtype=output_dtype, device="cuda")
        fused_moe.cutlass_fused_moe(
            x_fp8,
            selected_experts[:rows].contiguous(),
            routing_weights[:rows].contiguous(),
            mxfp8_w1.contiguous(),
            mxfp8_w2.contiguous(),
            output_dtype,
            quant_scales=quant_scales,
            input_sf=x_sf,
            use_mxfp8_act_scaling=True,
            output=out,
            profile_ids=[-1, -1],
            **overrides,
        )
        return out

    ref = run(num_active, torch.bfloat16, use_fused_finalize=False)
    out_bf16 = run(num_rows, torch.bfloat16, num_active_tokens=count)
    out_fp32 = run(num_rows, torch.float32, num_active_tokens=count)
    for out in (out_bf16, out_fp32):
        torch.testing.assert_close(
            out[:num_active].to(torch.bfloat16), ref, rtol=1e-2, atol=1e-2
        )
        assert torch.equal(
            out[num_active:], torch.full_like(out[num_active:], _NAT_FILL)
        )
    assert torch.equal(out_fp32[:num_active].to(torch.bfloat16), out_bf16[:num_active])


@pytest.mark.parametrize("ep_size", [1, 2])
@_CUTLASS_MOE_ARCH_SKIP
def test_moe_num_active_tokens_zero(ep_size):
    """A zero count is a legitimate step (a rank without live tokens inside a replayed graph): the
    kernels run with no local row and leave the output untouched, on a single rank as on an
    expert-parallel one. A negative count is clamped to zero. The grouped GEMMs take their
    problem shapes from the device offsets, so no padding is involved."""
    case = _num_active_tokens_case(128, 1, ep_size=ep_size, ep_rank=ep_size - 1)
    case["num_active"] = 0
    for count in (0, -5):
        case["count"].fill_(count)
        for output_dtype in (torch.bfloat16, torch.float32):
            out = _nat_bounded(case, output_dtype, profile_ids=[-1, -1])
            torch.cuda.synchronize()
            assert torch.equal(out, torch.full_like(out, _NAT_FILL))


@_CUTLASS_MOE_ARCH_SKIP
def test_moe_num_active_tokens_zero_dim_count():
    """A zero-dimensional count is the same scalar as a one-element vector."""
    case = _num_active_tokens_case(128, 50)
    expected = _nat_bounded(case, torch.bfloat16, profile_ids=[-1, -1])
    out = torch.full(case["x"].shape, _NAT_FILL, dtype=torch.bfloat16, device="cuda")
    _nat_call(
        case,
        torch.bfloat16,
        out,
        num_active_tokens=case["count"].reshape(()),
        profile_ids=[-1, -1],
    )
    torch.cuda.synchronize()
    assert torch.equal(out, expected)


@_CUTLASS_MOE_ARCH_SKIP
def test_moe_num_active_tokens_rejections():
    """The contract checks on the count and on fp32 output fire before any kernel work."""
    case = _num_active_tokens_case(128, 50)
    count = case["count"]

    def call(output_dtype=torch.bfloat16, **overrides):
        out = torch.empty(case["x"].shape, dtype=output_dtype, device="cuda")
        return _nat_call(case, output_dtype, out, **overrides)

    with pytest.raises(ValueError, match="use_fused_finalize=True cannot be combined"):
        call(num_active_tokens=count, use_fused_finalize=True)
    with pytest.raises(ValueError, match="use_fused_finalize=True cannot be combined"):
        call(output_dtype=torch.float32, use_fused_finalize=True)
    with pytest.raises(
        ValueError, match="backend='cake' does not take num_active_tokens"
    ):
        call(num_active_tokens=count, backend="cake")
    with pytest.raises(ValueError, match="not supported in min_latency_mode"):
        call(num_active_tokens=count, min_latency_mode=True)
    with pytest.raises(
        ValueError, match="not supported with use_deepseek_fp8_block_scale"
    ):
        call(num_active_tokens=count, use_deepseek_fp8_block_scale=True)
    with pytest.raises(ValueError, match="Invalid dtype of num_active_tokens"):
        call(num_active_tokens=count.to(torch.int64))
    with pytest.raises(ValueError, match="Invalid device of num_active_tokens"):
        call(num_active_tokens=count.cpu())
    with pytest.raises(ValueError, match="Invalid shape of num_active_tokens"):
        call(num_active_tokens=torch.tensor([50, 50], dtype=torch.int32, device="cuda"))


@_CUTLASS_MOE_ARCH_SKIP
def test_moe_fp32_output_rejects_quantized_activations():
    """fp32 output is a finalize-side conversion of the bf16/fp16 runners and of the MXFP8
    runner; a per-tensor fp8 runner rejects it when it is built, before any kernel work."""
    m, hidden, inter, e, top_k = 8, 128, 128, 2, 1
    x = torch.zeros((m, hidden), dtype=torch.float8_e4m3fn, device="cuda")
    w31 = torch.zeros((e, 2 * inter, hidden), dtype=torch.float8_e4m3fn, device="cuda")
    w2 = torch.zeros((e, hidden, inter), dtype=torch.float8_e4m3fn, device="cuda")
    per_expert = torch.ones(e, dtype=torch.float32, device="cuda")
    scalar = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="float32 output is supported for"):
        fused_moe.cutlass_fused_moe(
            x,
            torch.zeros((m, top_k), dtype=torch.int32, device="cuda"),
            torch.ones((m, top_k), dtype=torch.float32, device="cuda"),
            w31,
            w2,
            torch.float32,
            quant_scales=[per_expert, scalar, per_expert, scalar],
            output=torch.empty((m, hidden), dtype=torch.float32, device="cuda"),
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
