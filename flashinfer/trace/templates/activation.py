# Copyright (c) 2025 by FlashInfer team.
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

"""TraceTemplates for activation functions."""

import math
from typing import Any, cast

import torch
import torch.nn.functional as F

from ..template import Const, Scalar, Tensor, TraceTemplate, Var

# ── SiLU and Mul ─────────────────────────────────────────────────────────────


@torch.no_grad()
def _silu_and_mul_reference(input):
    """Fused SiLU + Mul: silu(input[..., :H]) * input[..., H:]"""
    half = input.shape[-1] // 2
    return F.silu(input[..., :half]) * input[..., half:]


def _gated_act_init(
    *,
    num_tokens: int,
    hidden_size: int = 16384,
    hidden_div_2: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for any silu/gelu_and_mul-style gated activation.

    ``hidden_size`` is the full gated input width (``2 * H_out``). Default
    16384 mirrors LLaMA FFN (H_out=8192). Sourced from
    ``tests/utils/test_activation.py`` and the example call in
    ``tests/trace/example.py``.
    """
    del hidden_div_2  # derived from hidden_size
    torch.manual_seed(seed)
    return {
        "input": torch.randn(
            num_tokens, hidden_size, dtype=torch.bfloat16, device=device
        ),
    }


silu_and_mul_trace = TraceTemplate(
    op_type="activation",
    name_prefix="silu_and_mul",
    description="Fused SiLU + Mul: silu(x[:H]) * x[H:]. Used in LLaMA/Mistral FFN.",
    axes={
        "num_tokens": Var(description="Total number of tokens (batch_size * seq_len)."),
        "hidden_size": Const(
            abbrev="h", description="Gated input width (2 * output hidden size)."
        ),
        "hidden_div_2": Var(
            description="Output hidden size, derived as hidden_size // 2."
        ),
    },
    inputs={
        "input": Tensor(
            ["num_tokens", "hidden_size"],
            param="input",
            description="Gated input tensor of shape [num_tokens, hidden_size].",
        ),
    },
    outputs={
        "output": Tensor(["num_tokens", "hidden_div_2"], dtype_from="input"),
    },
    constraints=["hidden_size == 2 * hidden_div_2"],
    tags=["status:verified", "fused"],
    reference=_silu_and_mul_reference,
    init=_gated_act_init,
)


@torch.no_grad()
def _situ_and_mul_reference(input, beta=1.0, linear_beta=None):
    # Keep tiny quotients and sigmoid tails until the final multiplication.
    gate, up = input.double().chunk(2, dim=-1)
    if linear_beta is not None:
        up = linear_beta * torch.tanh(up / linear_beta)
    return (beta * torch.tanh(gate / beta) * torch.sigmoid(gate) * up).to(input.dtype)


class _SituTrace(TraceTemplate):
    def _build_axis_extractors(self):
        extractors = super()._build_axis_extractors()
        # Replay arbitrary leading dimensions as a single row dimension.
        extractors["num_tokens"] = lambda kw: math.prod(kw["input"].shape[:-1])
        extractors["hidden_size"] = lambda kw: kw["input"].shape[-1]
        extractors["hidden_div_2"] = lambda kw: kw["input"].shape[-1] // 2
        return extractors


def _situ_init(
    *,
    num_tokens: int,
    hidden_size: int = 16384,
    hidden_div_2: int = 0,
    device: str = "cuda",
    seed: int = 0,
):
    torch.manual_seed(seed)
    return {
        "input": torch.randn(
            num_tokens, hidden_size, dtype=torch.bfloat16, device=device
        )
    }


cast(Any, _situ_init)._trace_init_const_axes = ("hidden_size",)


situ_and_mul_trace = _SituTrace(
    op_type="activation",
    name_prefix="situ_and_mul",
    description="Fused SiTU gate and multiplication with optional up-projection clipping.",
    axes=silu_and_mul_trace.axes,
    inputs={
        **silu_and_mul_trace.inputs,
        "beta": Scalar("float32", optional=True),
        "linear_beta": Scalar("float32", optional=True),
    },
    outputs=silu_and_mul_trace.outputs,
    constraints=["hidden_size == 2 * hidden_div_2"],
    tags=["status:verified", "fused"],
    reference=_situ_and_mul_reference,
    init=_situ_init,
)

# ── GeLU Tanh and Mul ────────────────────────────────────────────────────────


@torch.no_grad()
def _gelu_tanh_and_mul_reference(input):
    """Fused GeLU (tanh approx) + Mul: gelu_tanh(x[:H]) * x[H:]"""
    half = input.shape[-1] // 2
    return F.gelu(input[..., :half], approximate="tanh") * input[..., half:]


gelu_tanh_and_mul_trace = TraceTemplate(
    op_type="activation",
    name_prefix="gelu_tanh_and_mul",
    description="Fused GeLU (tanh approx) + Mul: gelu_tanh(x[:H]) * x[H:]. Used in BERT/GPT FFN.",
    axes={
        "num_tokens": Var(description="Total number of tokens."),
        "hidden_size": Const(
            abbrev="h", description="Gated input width (2 * output hidden size)."
        ),
        "hidden_div_2": Var(
            description="Output hidden size, derived as hidden_size // 2."
        ),
    },
    inputs={
        "input": Tensor(
            ["num_tokens", "hidden_size"],
            param="input",
            description="Gated input tensor of shape [num_tokens, hidden_size].",
        ),
    },
    outputs={
        "output": Tensor(["num_tokens", "hidden_div_2"], dtype_from="input"),
    },
    constraints=["hidden_size == 2 * hidden_div_2"],
    tags=["status:verified", "fused"],
    reference=_gelu_tanh_and_mul_reference,
    init=_gated_act_init,
)

# ── GeLU and Mul ─────────────────────────────────────────────────────────────


@torch.no_grad()
def _gelu_and_mul_reference(input):
    """Fused GeLU (exact) + Mul: gelu(x[:H]) * x[H:]"""
    half = input.shape[-1] // 2
    return F.gelu(input[..., :half]) * input[..., half:]


gelu_and_mul_trace = TraceTemplate(
    op_type="activation",
    name_prefix="gelu_and_mul",
    description="Fused GeLU (exact) + Mul: gelu(x[:H]) * x[H:].",
    axes={
        "num_tokens": Var(description="Total number of tokens."),
        "hidden_size": Const(
            abbrev="h", description="Gated input width (2 * output hidden size)."
        ),
        "hidden_div_2": Var(
            description="Output hidden size, derived as hidden_size // 2."
        ),
    },
    inputs={
        "input": Tensor(
            ["num_tokens", "hidden_size"],
            param="input",
            description="Gated input tensor of shape [num_tokens, hidden_size].",
        ),
    },
    outputs={
        "output": Tensor(["num_tokens", "hidden_div_2"], dtype_from="input"),
    },
    constraints=["hidden_size == 2 * hidden_div_2"],
    tags=["status:verified", "fused"],
    reference=_gelu_and_mul_reference,
    init=_gated_act_init,
)


# ── SiLU+mul + masked NVFP4 quantize (MoE expert path) ───────────────────────


@torch.no_grad()
def _silu_and_mul_scaled_nvfp4_experts_quantize_reference(
    a, mask, a_global_sf, **_unused
):
    """Reference for silu_and_mul_scaled_nvfp4_experts_quantize.

    Models the math (SiLU+mul → scale → FP4 nibble pack) but does NOT
    reproduce the kernel's expert-mask routing layout precisely; the
    masked layout is a dispatch detail captured by trace JSON via input
    shapes. Returns ``(a_fp4_packed_uint8, a_sf_e4m3fn)``.
    """
    last = a.shape[-1]
    half = last // 2
    x1 = a[..., :half].to(torch.float32)
    x2 = a[..., half:].to(torch.float32)
    out_f = x1 * torch.sigmoid(x1) * x2
    if mask is not None and mask.shape == out_f.shape:
        out_f = out_f * mask.to(torch.float32)
    inv = (
        1.0 / float(a_global_sf.item())
        if isinstance(a_global_sf, torch.Tensor) and a_global_sf.numel() == 1
        else 1.0
    )
    scaled = (out_f * inv).clamp(-6.0, 6.0)
    nibbles = (scaled * 2).round().to(torch.int32) & 0xF
    lo = nibbles[..., 0::2]
    hi = nibbles[..., 1::2]
    packed = (lo | (hi << 4)).to(torch.uint8)
    sf_shape = list(scaled.shape)
    sf_shape[-1] = scaled.shape[-1] // 16
    sf = torch.ones(sf_shape, dtype=torch.float8_e4m3fn, device=a.device)
    return packed, sf


def _silu_and_mul_scaled_nvfp4_experts_quantize_init(
    *,
    B: int,
    M: int,
    K_doubled: int,
    K_div_2: int = 0,  # derived from K_doubled
    K_div_block_size: int = 0,  # derived from K_doubled
    scalar: int = 0,  # always (B,) per-expert global scale per the unit test
    device: str = "cuda",
    seed: int = 0,
):
    """Build inputs for ``silu_and_mul_scaled_nvfp4_experts_quantize``.

    Sourced from
    ``tests/utils/test_fp4_quantize.py::test_silu_and_mul_scaled_nvfp4_experts_quantize``.
    The mask is per-expert token count (shape ``(B,)``) — *not* a 3-D
    boolean mask despite the trace template's ``dim_names``. The global
    scale is per-expert (shape ``(B,)``) computed from the absmax of the
    SiLU-mul output.

    The ``K_div_2``, ``K_div_block_size``, and ``scalar`` axes are derived
    from ``K_doubled`` and ignored if non-zero — they exist on the
    template only to make those dimensions appear in the dumped JSON.
    """
    del K_div_2, K_div_block_size, scalar  # derived
    torch.manual_seed(seed)
    a = torch.randn((B, M, K_doubled), dtype=torch.bfloat16, device=device)
    mask = torch.randint(low=1, high=M + 1, size=(B,), dtype=torch.int32, device=device)
    # Per-expert global_sf computed from amax of silu_and_mul(a), matching
    # ``tests/utils/test_fp4_quantize.py::test_silu_and_mul_scaled_nvfp4_experts_quantize``:
    #   ref_y       = silu_and_mul(a)               # [B, M, K]
    #   tensor_amax = ref_y.abs().amax(dim=(1, 2))  # [B]
    #   global_sf   = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax
    half = K_doubled // 2
    x1 = a[..., :half].to(torch.float32)
    x2 = a[..., half:].to(torch.float32)
    ref_y = (x1 * torch.sigmoid(x1)) * x2  # silu_and_mul output
    tensor_amax = ref_y.abs().amax(dim=(1, 2)).to(torch.float32).clamp(min=1e-12)
    a_global_sf = (448.0 * 6.0 / tensor_amax).contiguous()
    return {"a": a, "mask": mask, "a_global_sf": a_global_sf}


silu_and_mul_scaled_nvfp4_experts_quantize_trace = TraceTemplate(
    op_type="activation_quantize",
    name_prefix="silu_and_mul_scaled_nvfp4_experts_quantize",
    description=(
        "Fused SiLU+mul activation followed by masked NVFP4 (e2m1, "
        "block_size=16) quantization, used in MoE expert FC1 outputs. "
        "Operates on a 3-D batched tensor [B, M, 2K] and emits packed "
        "FP4 [B, M, K/2] uint8 plus per-block scales."
    ),
    axes={
        "B": Var(description="Number of experts."),
        "M": Var(description="Tokens per expert."),
        "K_doubled": Var(description="2 * K (gated input dim)."),
        "K_div_2": Var(description="K // 2 (FP4 packed dim)."),
        "K_div_block_size": Var(description="K // 16 (NVFP4 block scale dim)."),
        "scalar": Var(description="Global SF tensor length (typically 1)."),
    },
    inputs={
        "a": Tensor(["B", "M", "K_doubled"]),
        "mask": Tensor(["B", "M", "K_doubled"], optional=True),
        "a_global_sf": Tensor(["scalar"], dtype="float32"),
    },
    outputs={
        "a_fp4": Tensor(["B", "M", "K_div_2"], dtype="uint8"),
        "a_sf": Tensor(["B", "M", "K_div_block_size"], dtype="float8_e4m3fn"),
    },
    tags=["status:verified", "fused", "quantize:fp4", "moe"],
    reference=_silu_and_mul_scaled_nvfp4_experts_quantize_reference,
    init=_silu_and_mul_scaled_nvfp4_experts_quantize_init,
)
