"""First-class weight-preparation helpers for the unified MoE API.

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

Backends consume different native weight layouts (quantization + swizzle +
MMA reorder).  These helpers turn canonical or checkpoint expert weights into
backend-native ``MoEWeightPack`` views, so that preparation lives in the
implementation surface rather than being copy-pasted into tests and benchmarks
(design doc CR2/CR7; reviewer comments C6, C7, C31, C32).

The canonical TRTLLM FP4 and BF16 helpers are exposed as
``TrtllmFp4Config.prepare_weights(...)`` /
``CuteDslConfig.prepare_weights(...)`` /
``TrtllmBf16Config.prepare_weights(...)`` / ... static helpers (see ``api.py``).
CUTLASS fused-MoE paths (BF16, NVFP4, per-tensor FP8, DeepSeek block FP8,
MXFP8, W4A16, W4A8, Humming) have matching ``Cutlass*Config.prepare_weights``
helpers in this module.
"""

from __future__ import annotations

import functools
import struct
import warnings
from typing import TYPE_CHECKING, Dict, Optional, Tuple, Union

import torch

from ..api_logging import flashinfer_api
from ..tllm_enums import ActivationType
from ..quantization.nvfp4_quantization_utils import (
    NVFP44Over6Config,
    make_nvfp4_global_scale,
    resolve_nvfp4_4over6,
)
from ..trace.templates.moe import (
    sm90_mixed_gemm_humming_weight_preprocess_trace_dispatch,
    sm90_mixed_gemm_scale_interleave_trace,
    sm90_mixed_gemm_weight_interleave_trace,
)
from ..utils import check_shape_dtype_device, get_compute_capability, round_up

if TYPE_CHECKING:
    from .api import QuantConfig

# Module-level permute-index caches. Permute indices depend on weight geometry
# and layout parameters, so matching keys are safe to reuse across calls.
_TRTLLM_PERMUTE_CACHE: dict = {}
_TRTLLM_FP8_PERMUTE_CACHE: dict = {}
_TRTLLM_FP8_PER_TENSOR_PERMUTE_CACHE: dict = {}
_TRTLLM_MXINT4_PERMUTE_CACHE: dict = {}


def _normalize_activation(activation=None):
    from .api import ActivationConfig, SwiGLU

    activation = SwiGLU() if activation is None else activation
    if not isinstance(activation, ActivationConfig):
        raise TypeError(
            f"activation must be an ActivationConfig value, got {type(activation).__name__}."
        )
    return activation


def _gemm1_rows(intermediate_size: int, activation=None) -> int:
    activation = _normalize_activation(activation)
    return intermediate_size * (2 if activation.is_gated else 1)


def _activation_param_view(
    activation, num_expert_rows: int, device: torch.device
) -> Dict[str, torch.Tensor]:
    """Expand typed scalar semantics into the existing per-expert launcher ABI."""
    from .api import SiTU, SwiGLU, SwiGLUStep

    activation = _normalize_activation(activation)
    values: Dict[str, torch.Tensor] = {}
    params: Tuple[Tuple[str, Optional[float]], ...]
    if isinstance(activation, SwiGLU) and activation != SwiGLU():
        params = (
            ("gemm1_alpha", activation.alpha),
            ("gemm1_beta", activation.beta),
            ("gemm1_clamp_limit", activation.limit),
        )
    elif isinstance(activation, SiTU):
        params = (
            ("gemm1_alpha", activation.gate_scale),
            ("gemm1_beta", activation.linear_scale),
            ("gemm1_clamp_limit", activation.clamp_limit),
        )
    elif isinstance(activation, SwiGLUStep) and activation != SwiGLUStep():
        params = (("gemm1_clamp_limit", activation.limit),)
    else:
        params = ()
    for name, value in params:
        if value is not None:
            values[name] = torch.full(
                (num_expert_rows,), value, dtype=torch.float32, device=device
            )
    return values


# The E8M0 range clamp and residual-scale factorization are adapted from
# Humming's HummingLayer.may_process_fused_e8m0_scale:
# https://github.com/inclusionAI/humming/blob/f6241bba8d507c19ca9ce4e5958a5d0641fc8eb4/humming/layer.py#L322-L362
def _preprocess_humming_e8m0_weight_scale(
    raw_scale: torch.Tensor,
    max_range: int = 11,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clamp Humming fused-E8M0 scales into offset, residual, and FP4 delta.

    The Humming layer computes this range clamp independently per expert.  The
    offset tensor is consumed by the pre-MMA FP4->E4M3 conversion; residual is
    one FP32 scale per expert; delta rewrites clamped FP4 payload values.
    """
    if raw_scale.dim() != 3:
        raise ValueError(
            "raw_scale must be 3D (num_experts, rows, K/32); "
            f"got shape {tuple(raw_scale.shape)}"
        )
    if raw_scale.dtype != torch.uint8:
        raise ValueError(f"raw_scale must be uint8 E8M0 bytes; got {raw_scale.dtype}")
    if not raw_scale.is_cuda:
        raise ValueError("raw_scale must live on CUDA")
    # The fused conversion adds max_range + 1 to FP4 exponent code 3;
    # E4M3 exponent code 15 therefore limits max_range to 11.
    if max_range < 0 or max_range > 11:
        raise ValueError(f"max_range must be in [0, 11]; got {max_range}")

    num_experts = raw_scale.shape[0]
    scale_view = raw_scale.contiguous().view(num_experts, -1)
    scale_max = scale_view.max(dim=1, keepdim=True).values
    scale_min = scale_view.min(dim=1, keepdim=True).values
    scale_range = scale_max - scale_min
    max_range_tensor = torch.tensor(
        max_range, dtype=torch.uint8, device=raw_scale.device
    )
    scale_range = torch.minimum(scale_range, max_range_tensor)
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


# The delta-scale FP4 payload rewrite semantics are adapted from Humming's
# process_mxfp4_w4a8 implementation:
# https://github.com/inclusionAI/humming/blob/f6241bba8d507c19ca9ce4e5958a5d0641fc8eb4/humming/include/humming/kernel/process_mxfp4.cuh#L6-L69
@functools.cache
def _humming_mxfp4_w4a8_rewrite_lut_cpu() -> torch.Tensor:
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
    return lut


def _process_humming_mxfp4_w4a8_payload(
    weight: torch.Tensor,
    delta_scale_offsets: torch.Tensor,
) -> torch.Tensor:
    if weight.dim() != 3:
        raise ValueError(
            "weight must be 3D (num_experts, rows, K/2); "
            f"got shape {tuple(weight.shape)}"
        )
    if weight.dtype != torch.uint8:
        raise ValueError(f"weight must be packed uint8 FP4 payload; got {weight.dtype}")
    if not weight.is_cuda:
        raise ValueError("weight must live on CUDA")
    if delta_scale_offsets.shape[0] != weight.shape[0]:
        raise ValueError(
            "delta_scale_offsets and weight must have the same num_experts; "
            f"got {delta_scale_offsets.shape[0]} and {weight.shape[0]}"
        )
    expected_delta_shape = (
        weight.shape[0],
        weight.shape[1],
        weight.shape[2] * 2 // 32,
    )
    if tuple(delta_scale_offsets.shape) != expected_delta_shape:
        raise ValueError(
            "delta_scale_offsets must have shape "
            f"{expected_delta_shape}; got {tuple(delta_scale_offsets.shape)}"
        )
    if delta_scale_offsets.dtype != torch.uint8:
        raise ValueError(
            f"delta_scale_offsets must be uint8; got {delta_scale_offsets.dtype}"
        )

    lut = _humming_mxfp4_w4a8_rewrite_lut_cpu().to(weight.device)
    lo = weight & 0x0F
    hi = (weight >> 4) & 0x0F
    fp4_codes = torch.stack([lo, hi], dim=-1).reshape(*weight.shape[:-1], -1)
    delta = delta_scale_offsets.repeat_interleave(32, dim=-1).to(torch.long)
    rewritten = lut[delta, fp4_codes.to(torch.long)]
    processed = rewritten[..., 0::2] | (rewritten[..., 1::2] << 4)
    return processed.contiguous()


@flashinfer_api(trace=sm90_mixed_gemm_humming_weight_preprocess_trace_dispatch)
def preprocess_moe_weights_for_sm90_mixed_gemm_humming(
    weight: torch.Tensor,
    raw_scale: torch.Tensor,
    max_range: int = 11,
    *,
    interleave: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare MXFP4 weights for the SM90 Humming-style FP8 activation path.

    Parameters
    ----------
    weight : torch.Tensor
        ``[num_experts, rows, K // 2]`` CUDA uint8 tensor containing packed
        MXFP4 payload values.
    raw_scale : torch.Tensor
        ``[num_experts, rows, K // 32]`` CUDA uint8 tensor containing original
        E8M0 MXFP4 weight scales.
    max_range : int
        Maximum per-expert E8M0 exponent range kept in the pre-MMA FP4->E4M3
        offset.  Humming uses 11 for FP8 activation.
    interleave : bool
        If true, return tensors ready for ``cutlass_fused_moe``.  If false,
        return the logical processed weight and logical offset scale; this is
        useful for validation against a dequantized or Humming reference.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ``(weight_out, scale_out, residual)``.  With ``interleave=True``,
        ``weight_out`` is the SM90 mixed-input weight layout and ``scale_out``
        is the folded scale layout.  With ``interleave=False``, they are the
        logical processed packed weight and logical offset scale.  ``residual``
        is one FP32 value per local expert.  For ``cutlass_fused_moe``, multiply
        it by Humming's fixed ``2^6`` compensation and pass the resulting
        ``[num_local_experts]`` tensor in quant-scale slot 1 (FC1) or 4 (FC2).
        The runtime maps each routed row to its local expert and folds the
        residual into that row's dynamic activation dequantization scale.

    Notes
    -----
    The E8M0 range clamp, residual-scale factorization, and FP4 payload-rewrite
    scheme are adapted from `Humming <https://github.com/inclusionAI/humming>`_.
    """
    if weight.dim() != 3:
        raise ValueError(
            "weight must be 3D (num_experts, rows, K/2); "
            f"got shape {tuple(weight.shape)}"
        )
    k = weight.shape[2] * 2
    if k % 32 != 0:
        raise ValueError(f"weight K dimension must be divisible by 32; got K={k}")
    expected_scale_shape = (
        weight.shape[0],
        weight.shape[1],
        k // 32,
    )
    if tuple(raw_scale.shape) != expected_scale_shape:
        raise ValueError(
            f"raw_scale must have shape {expected_scale_shape}; "
            f"got {tuple(raw_scale.shape)}"
        )
    if raw_scale.device != weight.device:
        raise ValueError(
            "raw_scale and weight must be on the same device; "
            f"got {raw_scale.device} and {weight.device}"
        )

    offset, residual, delta_scale_offsets = _preprocess_humming_e8m0_weight_scale(
        raw_scale, max_range
    )
    processed_weight = _process_humming_mxfp4_w4a8_payload(
        weight.contiguous(), delta_scale_offsets
    )
    if not interleave:
        return processed_weight, offset, residual

    return (
        interleave_moe_weights_for_sm90_mixed_gemm(processed_weight, "fp4_fp8"),
        interleave_moe_scales_for_sm90_mixed_gemm(offset),
        residual,
    )


@flashinfer_api(trace=sm90_mixed_gemm_scale_interleave_trace)
def interleave_moe_scales_for_sm90_mixed_gemm(
    scales: torch.Tensor,
    group_size: int = 32,
) -> torch.Tensor:
    """Fold weight scales for the SM90 mixed-input MoE GEMM.

    Parameters
    ----------
    scales : torch.Tensor
        ``[num_experts, rows, K // group_size]`` tensor of scalar weight scales.
        MXFP4 uses uint8 E8M0 scales with ``group_size=32``; W4A8 uses bf16
        bit-pattern scales with ``group_size=128``.
    group_size : int
        Weight quantization group size.

    Returns
    -------
    torch.Tensor
        Contiguous tensor with shape
        ``[num_experts, rows // 64, K // 128, folded_m, physical_cols]``.
        ``physical_cols`` is the number of scale elements in 16B and
        ``folded_m`` is derived so each 64x128 logical scale block is stored as
        a 16B-contiguous folded block.
    """
    if scales.dim() != 3:
        raise ValueError(
            f"scales must be 3D (num_experts, rows, K/group_size); got {tuple(scales.shape)}"
        )

    if group_size <= 0 or 128 % group_size != 0:
        raise ValueError(f"group_size={group_size} must be positive and divide 128")
    scale_groups_per_k128 = 128 // group_size
    element_bits = scales.element_size() * 8
    physical_cols = 128 // element_bits
    if physical_cols < 1 or 128 % element_bits != 0:
        raise ValueError(
            f"scale dtype {scales.dtype} has unsupported element size {element_bits} bits"
        )
    if physical_cols % scale_groups_per_k128 != 0:
        raise ValueError(
            f"scale dtype {scales.dtype} and group_size={group_size} do not form "
            "an integer folded M slice"
        )
    m_slices_per_m64 = physical_cols // scale_groups_per_k128
    if 64 % m_slices_per_m64 != 0:
        raise ValueError(
            f"folded M slices {m_slices_per_m64} must divide the logical M64 block"
        )
    folded_m = 64 // m_slices_per_m64

    e, rows, kgs = scales.shape
    if rows % 64 != 0:
        raise ValueError(f"scale rows={rows} must be divisible by 64")
    if kgs % scale_groups_per_k128 != 0:
        raise ValueError(
            f"K/group_size={kgs} must be divisible by scale groups per K128 block "
            f"{scale_groups_per_k128}"
        )
    k128_blocks = kgs // scale_groups_per_k128
    return (
        scales.reshape(
            e,
            rows // 64,
            m_slices_per_m64,
            folded_m,
            k128_blocks,
            scale_groups_per_k128,
        )
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(e, rows // 64, k128_blocks, folded_m, physical_cols)
    )


@flashinfer_api(trace=sm90_mixed_gemm_weight_interleave_trace)
def interleave_moe_weights_for_sm90_mixed_gemm(
    weight: torch.Tensor,
    quant_type: str = "fp4",
) -> torch.Tensor:
    """Interleave 4-bit packed MoE weights for the SM90 mixed-input GEMM.

    The SM90 mixed-dtype MoE GEMM (used by ``cutlass_fused_moe`` with
    ``use_w4_group_scaling=True``) expects weights in a specific interleaved
    layout; without preprocessing, the LUT-based FP4->BF16 conversion reads
    bytes from the wrong positions and the output diverges from a dequantized
    reference for any K > 128. TensorRT-LLM's W4A16 MoE runs the equivalent
    preprocessing at weight-load time (see
    ``interleave_4bit_weights_for_Hopper_mixed_gemm`` in TRT-LLM PR #12451).

    Parameters
    ----------
    weight : torch.Tensor
        ``[num_experts, n, k // 2]`` uint8 CUDA tensor (4-bit values packed
        two-per-byte).
    quant_type : str
        ``"fp4"`` for MXFP4 (the W4A16 path), ``"fp4_fp8"`` for MXFP4 consumed
        by the FP8/Humming-style pre-MMA-scale path, or ``"int4"`` for INT4
        (the W4A8 path).

    Returns
    -------
    torch.Tensor
        A new uint8 tensor with the same shape as ``weight`` holding the
        interleaved layout. Feed this directly as ``fc1_expert_weights`` /
        ``fc2_expert_weights`` to :func:`cutlass_fused_moe`.
    """
    if weight.dim() != 3:
        raise ValueError(
            f"weight must be 3D (num_experts, n, k/2); got shape {tuple(weight.shape)}"
        )
    if weight.dtype != torch.uint8:
        raise ValueError(f"weight must be uint8 (packed 4-bit); got {weight.dtype}")
    if not weight.is_cuda:
        raise ValueError("weight must live on CUDA")

    qtype_map = {"fp4": 1, "fp4_fp8": 2, "int4": 0}
    if quant_type not in qtype_map:
        raise ValueError(
            f"quant_type must be one of {list(qtype_map)}; got {quant_type!r}"
        )

    weight = weight.contiguous()
    out = torch.empty_like(weight)

    from .core import get_cutlass_fused_moe_module

    major, minor = get_compute_capability(weight.device)
    device_arch = f"{major * 10 + minor}"
    module = get_cutlass_fused_moe_module(device_arch)
    module.interleave_moe_weights_for_sm90_mixed_gemm(
        weight, out, qtype_map[quant_type]
    )
    return out


def _resolve_nvfp4_expert_global_scales(
    scales,
    *,
    num_local_experts: int,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    """Normalize an NVFP4 global scale to contiguous float32 ``[E]``."""
    if scales is None:
        return torch.ones(num_local_experts, device=device, dtype=torch.float32)
    if not isinstance(scales, torch.Tensor):
        scales = torch.tensor(scales, device=device, dtype=torch.float32)
    else:
        scales = scales.to(device=device, dtype=torch.float32)
    scales = scales.reshape(-1)
    if scales.numel() == 1:
        scales = scales.expand(num_local_experts)
    elif scales.numel() != num_local_experts:
        raise ValueError(
            f"{name} must be scalar or have {num_local_experts} elements, "
            f"got {scales.numel()}."
        )
    if not bool(torch.isfinite(scales).all().item()) or not bool(
        (scales > 0).all().item()
    ):
        raise ValueError(f"{name} must contain only finite positive values.")
    return scales.contiguous()


def _resolve_nvfp4_scalar_global_scale(
    scale,
    *,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    """Normalize an NVFP4 global scale to a positive float32 ``[1]`` tensor."""
    resolved = _resolve_nvfp4_expert_global_scales(
        scale, num_local_experts=1, device=device, name=name
    )
    return resolved.reshape(1)


def prepare_trtllm_fp4_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    quant: QuantConfig,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
    permute_cache: Optional[dict] = None,
    gemm1_scales_global=None,
    gemm2_scales_global=None,
    intermediate_scale_global=None,
) -> Dict[str, torch.Tensor]:
    """Build a TRTLLM FP4 ``trtllm_fp4_routed`` weight view.

    NVFP4×NVFP4 uses 16-element E4M3 scale blocks. MXFP4×MXFP8 (W4A8) and
    MXFP4×BF16 (TRTLLM W4A16) use the same MXFP4 weights with 32-element UE8M0
    scale blocks. All pairs use per-expert gated-act reorder + MMA shuffle on
    the packed weights and ``block_scale_interleave`` on the block scales.

    Parameters
    ----------
    w1_bf16 : Tensor
        Expert weights for GEMM1. Gated activations use
        ``[num_local_experts, 2*intermediate_size, hidden_size]`` in ``[up, gate]``
        order; non-gated activations (ReLU2) use
        ``[num_local_experts, intermediate_size, hidden_size]``.
    w2_bf16 : Tensor
        Down-projection expert weights ``[num_local_experts, hidden_size, intermediate_size]``.
    quant : QuantConfig
        MMA pair: NVFP4×NVFP4, MXFP4×MXFP8, or MXFP4×BF16 (TRTLLM W4A16).
    num_local_experts, hidden_size, intermediate_size : int
        Expert geometry.
    device : torch.device, optional
        Target device; defaults to ``w1_bf16.device``.
    permute_cache : dict, optional
        Shape-keyed permute-index cache; defaults to a module-level cache.

    Returns
    -------
    dict
        Keys expected by ``TrtllmFp4RoutedRunner.pack_inputs``: ``gemm1_weights``,
        ``gemm1_weights_scale``, ``gemm2_weights``, ``gemm2_weights_scale``,
        ``output1_scale_scalar``, ``output1_scale_gate_scalar``,
        ``output2_scale_scalar``, and, for NVFP4 only, ``gemm1_alpha``.
    """
    from ..fp4_quantization import fp4_quantize
    from ..quantization.fp4_quantization import block_scale_interleave
    from .api import QuantFormat
    from .core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )

    allowed = {
        (QuantFormat.NVFP4, QuantFormat.NVFP4),
        (QuantFormat.MXFP4, QuantFormat.MXFP8),
        (QuantFormat.MXFP4, QuantFormat.BF16),
    }
    if quant.pair not in allowed:
        raise ValueError(
            "TRTLLM FP4 weight preparation requires NVFP4×NVFP4, MXFP4×MXFP8, "
            f"or MXFP4×BF16; got {quant!r}."
        )
    is_mxfp4 = quant.weight is QuantFormat.MXFP4
    calibrated_scales = (
        gemm1_scales_global,
        gemm2_scales_global,
        intermediate_scale_global,
    )
    if any(scale is not None for scale in calibrated_scales) and quant.pair != (
        QuantFormat.NVFP4,
        QuantFormat.NVFP4,
    ):
        raise ValueError("Calibrated global scales are supported only for NVFP4×NVFP4.")
    sf_vec_size = 32 if is_mxfp4 else 16
    required_alignment = 128 if is_mxfp4 else sf_vec_size
    if (
        hidden_size % required_alignment != 0
        or intermediate_size % required_alignment != 0
    ):
        raise ValueError(
            f"{quant.weight.name}×{quant.activation.name} requires hidden_size and intermediate_size divisible "
            f"by {required_alignment}."
        )

    if device is None:
        device = w1_bf16.device
    # Honor the documented device target: move canonical weights there (no-op if
    # already resident). Otherwise CPU weights + device="cuda" hit mixed-device
    # ops inside quantization.
    w1_bf16 = w1_bf16.to(device)
    w2_bf16 = w2_bf16.to(device)
    if permute_cache is None:
        permute_cache = _TRTLLM_PERMUTE_CACHE

    epilogue_tile_m = 128  # TRTLLM kernel-internal constant

    activation = _normalize_activation(activation)
    gemm1_rows = _gemm1_rows(intermediate_size, activation)
    # The alignment check above bounds intermediate_size, but the scale
    # permutation tiles GEMM1 by epilogue_tile_m rows. A gated activation
    # doubles the row count, so intermediate_size=64 is fine for SwiGLU (128
    # rows) and short for ReLU2 (64). Without this the shortfall surfaces as a
    # bare AssertionError from inside the permutation.
    if gemm1_rows % epilogue_tile_m != 0:
        raise ValueError(
            f"{quant.weight.name}×{quant.activation.name} requires GEMM1 rows divisible by {epilogue_tile_m}; "
            f"{type(activation).__name__} gives {gemm1_rows} rows for "
            f"intermediate_size={intermediate_size}."
        )
    g1_gs = _resolve_nvfp4_expert_global_scales(
        gemm1_scales_global,
        num_local_experts=num_local_experts,
        device=device,
        name="gemm1_scales_global",
    )
    g2_gs = _resolve_nvfp4_expert_global_scales(
        gemm2_scales_global,
        num_local_experts=num_local_experts,
        device=device,
        name="gemm2_scales_global",
    )
    c_gs = _resolve_nvfp4_scalar_global_scale(
        intermediate_scale_global,
        device=device,
        name="intermediate_scale_global",
    )

    if gemm1_scales_global is None:
        w1_flat = w1_bf16.view(num_local_experts * gemm1_rows, hidden_size)
        w1_q_flat, w1_sf_flat = fp4_quantize(
            w1_flat,
            global_scale=torch.ones(1, device=device, dtype=torch.float32),
            sf_vec_size=sf_vec_size,
            sf_use_ue8m0=is_mxfp4,
            is_sf_swizzled_layout=False,
        )
        g1_w = w1_q_flat.view(num_local_experts, gemm1_rows, hidden_size // 2).view(
            torch.uint8
        )
        g1_s = w1_sf_flat.view(torch.float8_e4m3fn).reshape(
            num_local_experts, gemm1_rows, hidden_size // sf_vec_size
        )
    else:
        w1_q, w1_sf = [], []
        for expert in range(num_local_experts):
            q, sf = fp4_quantize(
                w1_bf16[expert],
                global_scale=g1_gs[expert : expert + 1],
                sf_vec_size=sf_vec_size,
                sf_use_ue8m0=False,
                is_sf_swizzled_layout=False,
            )
            w1_q.append(q)
            w1_sf.append(sf)
        g1_w = torch.stack(w1_q).view(torch.uint8)
        g1_s = (
            torch.stack(w1_sf)
            .view(torch.float8_e4m3fn)
            .reshape(num_local_experts, gemm1_rows, hidden_size // sf_vec_size)
        )

    if gemm2_scales_global is None:
        w2_flat = w2_bf16.view(num_local_experts * hidden_size, intermediate_size)
        w2_q_flat, w2_sf_flat = fp4_quantize(
            w2_flat,
            global_scale=torch.ones(1, device=device, dtype=torch.float32),
            sf_vec_size=sf_vec_size,
            sf_use_ue8m0=is_mxfp4,
            is_sf_swizzled_layout=False,
        )
        g2_w = w2_q_flat.view(
            num_local_experts, hidden_size, intermediate_size // 2
        ).view(torch.uint8)
        g2_s = w2_sf_flat.view(torch.float8_e4m3fn).reshape(
            num_local_experts, hidden_size, intermediate_size // sf_vec_size
        )
    else:
        w2_q, w2_sf = [], []
        for expert in range(num_local_experts):
            q, sf = fp4_quantize(
                w2_bf16[expert],
                global_scale=g2_gs[expert : expert + 1],
                sf_vec_size=sf_vec_size,
                sf_use_ue8m0=False,
                is_sf_swizzled_layout=False,
            )
            w2_q.append(q)
            w2_sf.append(sf)
        g2_w = torch.stack(w2_q).view(torch.uint8)
        g2_s = (
            torch.stack(w2_sf)
            .view(torch.float8_e4m3fn)
            .reshape(num_local_experts, hidden_size, intermediate_size // sf_vec_size)
        )

    g1_w_sh, g1_s_sh, g2_w_sh, g2_s_sh = [], [], [], []
    for i in range(num_local_experts):
        p = _maybe_get_cached_w3_w1_permute_indices(
            permute_cache,
            g1_w[i],
            epilogue_tile_m,
            is_gated_act_gemm=activation.is_gated,
        )
        g1_w_sh.append(g1_w[i][p.to(device)].contiguous())

        p_sf = _maybe_get_cached_w3_w1_permute_indices(
            permute_cache,
            g1_s[i].view(torch.uint8),
            epilogue_tile_m,
            num_elts_per_sf=16,
            is_gated_act_gemm=activation.is_gated,
        )
        g1_s_sh.append(
            block_scale_interleave(
                g1_s[i].view(torch.uint8)[p_sf.to(device)].contiguous()
            )
        )

        p = get_w2_permute_indices_with_cache(
            permute_cache,
            g2_w[i],
            epilogue_tile_m,
            is_gated_act_gemm=activation.is_gated,
        )
        g2_w_sh.append(g2_w[i][p.to(device)].contiguous())

        p_sf = get_w2_permute_indices_with_cache(
            permute_cache,
            g2_s[i].view(torch.uint8),
            epilogue_tile_m,
            num_elts_per_sf=16,
            is_gated_act_gemm=activation.is_gated,
        )
        g2_s_sh.append(
            block_scale_interleave(
                g2_s[i].view(torch.uint8)[p_sf.to(device)].contiguous()
            )
        )

    ones = torch.ones(num_local_experts, device=device, dtype=torch.float32)
    gemm1_scale = torch.stack(g1_s_sh).reshape(
        num_local_experts, gemm1_rows, hidden_size // sf_vec_size
    )
    gemm2_scale = torch.stack(g2_s_sh).reshape(
        num_local_experts, hidden_size, intermediate_size // sf_vec_size
    )
    # The FP4 launcher requires float8 tensor metadata for both E4M3 and
    # UE8M0 scale bytes; the dtype pair/scale length selects the interpretation.
    gemm1_scale = gemm1_scale.view(torch.float8_e4m3fn)
    gemm2_scale = gemm2_scale.view(torch.float8_e4m3fn)
    result = {
        "gemm1_weights": torch.stack(g1_w_sh),
        "gemm1_weights_scale": gemm1_scale,
        "gemm2_weights": torch.stack(g2_w_sh),
        "gemm2_weights_scale": gemm2_scale,
        "output1_scale_scalar": (c_gs / g1_gs).contiguous(),
        "output1_scale_gate_scalar": (1.0 / g1_gs).contiguous(),
        "output2_scale_scalar": (1.0 / (c_gs * g2_gs)).contiguous(),
    }
    from .api import SwiGLUStep

    if not is_mxfp4 and activation.is_gated and not isinstance(activation, SwiGLUStep):
        # NVFP4 gated kernels consume a per-expert gate alpha; non-gated
        # activations do not, so ReLU2 must not receive this placeholder.
        result["gemm1_alpha"] = ones
    result.update(_activation_param_view(activation, num_local_experts, device))
    return result


def prepare_trtllm_fp4_activations(
    hidden_states_bf16: torch.Tensor,
    *,
    quant: QuantConfig,
    hidden_states_scale_global=None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Prepare activations for a unified TRTLLM FP4 MMA pair."""
    from .api import QuantFormat

    if hidden_states_bf16.ndim != 2:
        raise ValueError(
            "hidden_states_bf16 must be 2D [num_tokens, hidden_size], got "
            f"{tuple(hidden_states_bf16.shape)}."
        )
    if hidden_states_bf16.dtype != torch.bfloat16:
        raise TypeError(
            f"hidden_states_bf16 must be torch.bfloat16, got {hidden_states_bf16.dtype}."
        )

    if hidden_states_scale_global is not None and quant.pair != (
        QuantFormat.NVFP4,
        QuantFormat.NVFP4,
    ):
        raise ValueError(
            "hidden_states_scale_global is supported only for NVFP4×NVFP4."
        )

    if quant.pair == (QuantFormat.MXFP4, QuantFormat.BF16):
        return hidden_states_bf16, None
    if quant.pair == (QuantFormat.MXFP4, QuantFormat.MXFP8):
        from ..quantization.fp8_quantization import mxfp8_quantize

        if hidden_states_bf16.shape[1] % 32 != 0:
            raise ValueError("MXFP4 requires hidden_size divisible by 32.")
        q, sf = mxfp8_quantize(hidden_states_bf16, is_sf_swizzled_layout=False)
        return q, sf.view(torch.float8_e4m3fn).reshape(hidden_states_bf16.shape[0], -1)
    if quant.pair == (QuantFormat.NVFP4, QuantFormat.NVFP4):
        from ..fp4_quantization import fp4_quantize

        if hidden_states_bf16.shape[1] % 16 != 0:
            raise ValueError("NVFP4 requires hidden_size divisible by 16.")
        global_scale = _resolve_nvfp4_scalar_global_scale(
            hidden_states_scale_global,
            device=hidden_states_bf16.device,
            name="hidden_states_scale_global",
        )
        q, sf = fp4_quantize(
            hidden_states_bf16,
            global_scale=global_scale,
            sf_vec_size=16,
            sf_use_ue8m0=False,
            is_sf_swizzled_layout=False,
        )
        return q, sf.view(torch.float8_e4m3fn).reshape(hidden_states_bf16.shape[0], -1)
    raise ValueError(
        "TRTLLM FP4 activation preparation requires NVFP4×NVFP4, MXFP4×MXFP8, "
        f"or MXFP4×BF16; got {quant!r}."
    )


def _deepseek_fp8_quantize_activations(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[M, K]`` BF16 per 1x128 block.

    TRTLLM's DeepSeek path consumes scales transposed as ``[K // 128, M]``.
    """
    block = 128
    m, k = x.shape
    blocks = x.float().reshape(m, k // block, block)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    scales = (blocks.abs().amax(dim=-1, keepdim=True) / fp8_max).clamp(min=1e-12)
    quantized = (blocks / scales).clamp(-fp8_max, fp8_max)
    return (
        quantized.reshape(m, k).to(torch.float8_e4m3fn),
        scales.squeeze(-1).transpose(0, 1).contiguous(),
    )


def _deepseek_fp8_quantize_weights(
    weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[E, N, K]`` BF16 per 128x128 block."""
    block = 128
    e, n, k = weights.shape
    blocks = (
        weights.float()
        .reshape(e, n // block, block, k // block, block)
        .permute(0, 1, 3, 2, 4)
    )
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    scales = (blocks.abs().amax(dim=(-1, -2), keepdim=True) / fp8_max).clamp(min=1e-12)
    quantized = (blocks / scales).clamp(-fp8_max, fp8_max)
    quantized = quantized.permute(0, 1, 3, 2, 4).reshape(e, n, k)
    return quantized.to(torch.float8_e4m3fn), scales[..., 0, 0].contiguous()


def _validate_trtllm_fp8_block_inputs(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
) -> None:
    if w1_bf16.dtype != torch.bfloat16 or w2_bf16.dtype != torch.bfloat16:
        raise ValueError(
            "prepare_trtllm_fp8_block_weights expects BF16 weights, got "
            f"w1={w1_bf16.dtype}, w2={w2_bf16.dtype}."
        )
    expected_w1 = (
        num_local_experts,
        _gemm1_rows(intermediate_size, activation),
        hidden_size,
    )
    expected_w2 = (num_local_experts, hidden_size, intermediate_size)
    if tuple(w1_bf16.shape) != expected_w1 or tuple(w2_bf16.shape) != expected_w2:
        raise ValueError(
            f"weight shapes {tuple(w1_bf16.shape)}/{tuple(w2_bf16.shape)} != "
            f"expected {expected_w1}/{expected_w2}."
        )


def prepare_trtllm_fp8_block_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    quant: QuantConfig,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Prepare canonical BF16 expert weights for TRTLLM block-FP8 MoE.

    DeepSeek FP8 uses E4M3 payloads with FP32 128x128 block scales. MXFP8
    uses E4M3 payloads with linear UE8M0 scales over 32-element K blocks.
    Both native views remain in ``MajorK`` layout; the unified runner records
    the MMA pair and passes the corresponding kernel enum. Shuffled
    MXFP8 preparation requires ``hidden_size`` and ``intermediate_size`` to be
    divisible by 128 because the returned scales use TRTLLM's unpadded 128x4
    physical layout.
    """
    from .api import QuantFormat

    allowed = {
        (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8),
        (QuantFormat.MXFP8, QuantFormat.MXFP8),
    }
    if quant.pair not in allowed:
        raise ValueError(
            f"quant must be DeepSeekFp8×DeepSeekFp8 or MXFP8×MXFP8, got {quant!r}."
        )
    activation = _normalize_activation(activation)
    gemm1_rows = _gemm1_rows(intermediate_size, activation)
    _validate_trtllm_fp8_block_inputs(
        w1_bf16,
        w2_bf16,
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=activation,
    )
    if device is None:
        device = w1_bf16.device
    w1_bf16 = w1_bf16.to(device).contiguous()
    w2_bf16 = w2_bf16.to(device).contiguous()

    if quant.pair == (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8):
        for name, dim in (
            ("hidden_size", hidden_size),
            ("intermediate_size", intermediate_size),
            ("gemm1_rows", gemm1_rows),
        ):
            if dim % 128 != 0:
                raise ValueError(f"DeepSeek FP8 requires {name} divisible by 128.")
        w1_q, w1_sf = _deepseek_fp8_quantize_weights(w1_bf16)
        w2_q, w2_sf = _deepseek_fp8_quantize_weights(w2_bf16)
    else:
        if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
            raise ValueError(
                "MXFP8 shuffled MajorK preparation requires hidden_size and "
                "intermediate_size divisible by 128."
            )
        from ..quantization.fp4_quantization import block_scale_interleave
        from ..quantization.fp8_quantization import mxfp8_quantize
        from .core import (
            _maybe_get_cached_w3_w1_permute_indices,
            get_w2_permute_indices_with_cache,
        )

        w1_q, w1_sf, w2_q, w2_sf = [], [], [], []
        for expert in range(num_local_experts):
            q, sf = mxfp8_quantize(w1_bf16[expert], is_sf_swizzled_layout=False)
            sf = sf.view(torch.uint8).reshape(gemm1_rows, hidden_size // 32)
            permute = _maybe_get_cached_w3_w1_permute_indices(
                _TRTLLM_FP8_PERMUTE_CACHE,
                q.view(torch.uint8),
                128,
                is_gated_act_gemm=activation.is_gated,
            )
            permute_sf = _maybe_get_cached_w3_w1_permute_indices(
                _TRTLLM_FP8_PERMUTE_CACHE,
                sf,
                128,
                num_elts_per_sf=32,
                is_gated_act_gemm=activation.is_gated,
            )
            w1_q.append(q.view(torch.uint8)[permute.to(device)].view(q.dtype))
            w1_sf.append(
                block_scale_interleave(
                    sf[permute_sf.to(device)].contiguous()
                ).reshape_as(sf)
            )

            q, sf = mxfp8_quantize(w2_bf16[expert], is_sf_swizzled_layout=False)
            sf = sf.view(torch.uint8).reshape(hidden_size, intermediate_size // 32)
            permute = get_w2_permute_indices_with_cache(
                _TRTLLM_FP8_PERMUTE_CACHE,
                q.view(torch.uint8),
                128,
                is_gated_act_gemm=activation.is_gated,
            )
            permute_sf = get_w2_permute_indices_with_cache(
                _TRTLLM_FP8_PERMUTE_CACHE,
                sf,
                128,
                num_elts_per_sf=32,
                is_gated_act_gemm=activation.is_gated,
            )
            w2_q.append(q.view(torch.uint8)[permute.to(device)].view(q.dtype))
            w2_sf.append(
                block_scale_interleave(
                    sf[permute_sf.to(device)].contiguous()
                ).reshape_as(sf)
            )
        w1_q, w1_sf = torch.stack(w1_q), torch.stack(w1_sf)
        w2_q, w2_sf = torch.stack(w2_q), torch.stack(w2_sf)

    result = {
        "gemm1_weights": w1_q,
        "gemm1_weights_scale": w1_sf,
        "gemm2_weights": w2_q,
        "gemm2_weights_scale": w2_sf,
    }
    result.update(_activation_param_view(activation, num_local_experts, device))
    return result


def prepare_trtllm_fp8_block_activations(
    hidden_states_bf16: torch.Tensor,
    *,
    quant: QuantConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[M, H]`` BF16 activations for TRTLLM block-FP8 MoE."""
    from .api import QuantFormat

    if hidden_states_bf16.dtype != torch.bfloat16 or hidden_states_bf16.dim() != 2:
        raise ValueError(
            "prepare_trtllm_fp8_block_activations expects a 2D BF16 tensor, "
            f"got shape={tuple(hidden_states_bf16.shape)}, "
            f"dtype={hidden_states_bf16.dtype}."
        )
    hidden_states_bf16 = hidden_states_bf16.contiguous()
    if quant.pair == (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8):
        if hidden_states_bf16.shape[1] % 128 != 0:
            raise ValueError("DeepSeek FP8 hidden_size must be divisible by 128.")
        return _deepseek_fp8_quantize_activations(hidden_states_bf16)
    if quant.pair == (QuantFormat.MXFP8, QuantFormat.MXFP8):
        from ..quantization.fp8_quantization import mxfp8_quantize

        q, sf = mxfp8_quantize(hidden_states_bf16, is_sf_swizzled_layout=False)
        return q, sf.view(torch.uint8).reshape(hidden_states_bf16.shape[0], -1)
    raise ValueError(
        f"quant must be DeepSeekFp8×DeepSeekFp8 or MXFP8×MXFP8, got {quant!r}."
    )


def _fp8_per_tensor_scale(
    scale: Union[float, torch.Tensor],
    *,
    name: str,
    device: torch.device,
    validate: bool = True,
) -> torch.Tensor:
    """Return ``scale`` as a 0-dim float32 tensor on ``device``.

    ``validate=False`` skips the finite / positive checks, which read the value
    back to the host. Weight preparation always validates; activation
    preparation passes ``validate=False`` for a scale that is already a device
    tensor, so the per-step path launches no sync and can be graph-captured.
    """
    value = torch.as_tensor(scale, dtype=torch.float32, device=device)
    if value.numel() != 1:
        raise ValueError(f"{name} must be one FP32 value, got {scale!r}.")
    if validate and (not bool(torch.isfinite(value).all()) or value.item() <= 0):
        raise ValueError(
            f"{name} must be one finite positive FP32 value, got {scale!r}."
        )
    return value.reshape(())


def _quantize_fp8_per_expert(
    weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize each expert tensor with one E4M3 multiplier."""
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    weights_f32 = weights.float()
    amax = weights_f32.abs().amax(dim=(-1, -2))
    # Weight preparation runs once at model load. Fail here instead of silently
    # sanitizing a corrupted checkpoint or surfacing NaNs much later in inference.
    # Reuse the required per-expert reduction to avoid another full tensor scan.
    if not bool(torch.isfinite(amax).all()):
        raise ValueError(
            "FP8 per-tensor weight preparation requires finite checkpoint weights."
        )
    scales = torch.where(amax > 0, fp8_max / amax, torch.ones_like(amax))
    quantized = (weights_f32 * scales[:, None, None]).clamp(-fp8_max, fp8_max)
    return quantized.to(torch.float8_e4m3fn), scales.to(torch.float32)


def prepare_trtllm_fp8_per_tensor_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    hidden_states_scale_global: Union[float, torch.Tensor],
    intermediate_scale_global: Union[float, torch.Tensor],
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the TRTLLM per-tensor-FP8 MajorK weight view.

    ``hidden_states_scale_global`` and ``intermediate_scale_global`` are the
    E4M3 quantization multipliers obtained during PTQ/QAT calibration. Weight
    multipliers are computed independently for each local expert.
    """
    if device is None:
        device = w1_bf16.device
    device = torch.device(device)
    if w1_bf16.dtype != torch.bfloat16 or w2_bf16.dtype != torch.bfloat16:
        raise ValueError(
            "prepare_trtllm_fp8_per_tensor_weights expects BF16 weights, got "
            f"w1={w1_bf16.dtype}, w2={w2_bf16.dtype}."
        )
    activation = _normalize_activation(activation)
    gemm1_rows = _gemm1_rows(intermediate_size, activation)
    expected_w1 = (num_local_experts, gemm1_rows, hidden_size)
    expected_w2 = (num_local_experts, hidden_size, intermediate_size)
    if tuple(w1_bf16.shape) != expected_w1 or tuple(w2_bf16.shape) != expected_w2:
        raise ValueError(
            f"weight shapes {tuple(w1_bf16.shape)}/{tuple(w2_bf16.shape)} != "
            f"expected {expected_w1}/{expected_w2}."
        )

    input_scale = _fp8_per_tensor_scale(
        hidden_states_scale_global,
        name="hidden_states_scale_global",
        device=device,
    )
    intermediate_scale = _fp8_per_tensor_scale(
        intermediate_scale_global,
        name="intermediate_scale_global",
        device=device,
    )
    w1_q, w1_scale = _quantize_fp8_per_expert(w1_bf16.to(device).contiguous())
    w2_q, w2_scale = _quantize_fp8_per_expert(w2_bf16.to(device).contiguous())

    from .core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )

    w1_shuffled, w2_shuffled = [], []
    for expert in range(num_local_experts):
        permute = _maybe_get_cached_w3_w1_permute_indices(
            _TRTLLM_FP8_PER_TENSOR_PERMUTE_CACHE,
            w1_q[expert].view(torch.uint8),
            128,
            is_gated_act_gemm=activation.is_gated,
        )
        w1_shuffled.append(
            w1_q[expert]
            .view(torch.uint8)[permute.to(device)]
            .contiguous()
            .view(torch.float8_e4m3fn)
        )
        permute = get_w2_permute_indices_with_cache(
            _TRTLLM_FP8_PER_TENSOR_PERMUTE_CACHE,
            w2_q[expert].view(torch.uint8),
            128,
            is_gated_act_gemm=activation.is_gated,
        )
        w2_shuffled.append(
            w2_q[expert]
            .view(torch.uint8)[permute.to(device)]
            .contiguous()
            .view(torch.float8_e4m3fn)
        )

    output1_scale = (
        intermediate_scale / (w1_scale * input_scale)
        if activation.is_gated
        else torch.ones_like(w1_scale) * intermediate_scale
    )
    result = {
        "gemm1_weights": torch.stack(w1_shuffled),
        "gemm2_weights": torch.stack(w2_shuffled),
        "output1_scales_scalar": output1_scale.contiguous(),
        "output1_scales_gate_scalar": (1.0 / (w1_scale * input_scale)).contiguous(),
        "output2_scales_scalar": (1.0 / (intermediate_scale * w2_scale)).contiguous(),
        # Calibration metadata is retained for callers preparing activations or
        # constructing an independent reference; the runner ignores these keys.
        "hidden_states_scale_global": input_scale,
        "intermediate_scale_global": intermediate_scale,
    }
    from .api import SwiGLUStep

    if isinstance(activation, SwiGLUStep) and activation != SwiGLUStep():
        # The exported BMM ABI clamps raw GEMM accumulators. Gate scale is the
        # FC1 dequant scale, so convert the typed physical limit per expert.
        result["gemm1_clamp_limit"] = (
            activation.limit / result["output1_scales_gate_scalar"]
        ).contiguous()
    return result


def prepare_trtllm_fp8_per_tensor_activations(
    hidden_states_bf16: torch.Tensor,
    *,
    hidden_states_scale_global: Union[float, torch.Tensor],
) -> Tuple[torch.Tensor, None]:
    """Quantize ``[M, H]`` BF16 activations with one calibrated E4M3 scale.

    A ``hidden_states_scale_global`` that is already a CUDA tensor (the value
    ``prepare_weights`` validated and stored in the view) is used as-is, so
    this is a pure device op that can run under CUDA graph capture. A Python
    float or CPU tensor is validated and copied to the device.
    """
    if hidden_states_bf16.dtype != torch.bfloat16 or hidden_states_bf16.dim() != 2:
        raise ValueError(
            "prepare_trtllm_fp8_per_tensor_activations expects a 2D BF16 tensor, "
            f"got shape={tuple(hidden_states_bf16.shape)}, "
            f"dtype={hidden_states_bf16.dtype}."
        )
    scale = _fp8_per_tensor_scale(
        hidden_states_scale_global,
        name="hidden_states_scale_global",
        device=hidden_states_bf16.device,
        validate=not (
            isinstance(hidden_states_scale_global, torch.Tensor)
            and hidden_states_scale_global.is_cuda
        ),
    )
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    quantized = (hidden_states_bf16.float() * scale).clamp(-fp8_max, fp8_max)
    return quantized.to(torch.float8_e4m3fn), None


def _mxint4_quantize(
    weights: torch.Tensor, sf_vec_size: int = 32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize the last dimension to signed packed INT4 with BF16 block scales."""
    blocks = weights.reshape(-1, sf_vec_size)
    block_max = blocks.amax(dim=-1, keepdim=True).to(torch.float32)
    block_min = blocks.amin(dim=-1, keepdim=True).to(torch.float32)
    block_max = block_max * (8.0 / 7.0)
    amax = torch.where(block_max > -block_min, block_max, -block_min)
    scales = amax / 8.0
    scales = torch.where(scales > 0, scales, torch.ones_like(scales))
    quantized = (
        (blocks * scales.reciprocal())
        .round()
        .clamp(-8, 7)
        .to(torch.int8)
        .reshape(-1, sf_vec_size // 2, 2)
    )
    nibbles = (quantized & 0x0F).to(torch.uint8)
    packed = nibbles[..., 0] | (nibbles[..., 1] << 4)
    return (
        packed.reshape(*weights.shape[:-1], weights.shape[-1] // 2),
        scales.to(torch.bfloat16),
    )


def prepare_trtllm_mxint4_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
    permute_cache: Optional[dict] = None,
) -> Dict[str, torch.Tensor]:
    """Build the TRTLLM MxInt4 ``trtllm_mxint4_routed`` weight view.

    Canonical BF16 expert weights are quantized in 32-element K blocks, then
    shuffled for fused SwiGLU / transposed-MMA output. Packed INT4 payloads use
    BlockMajorK while BF16 scale tensors use TRTLLM's block-scale interleave.
    """
    from ..quantization.fp4_quantization import block_scale_interleave
    from .core import (
        _maybe_get_cached_w3_w1_permute_indices,
        convert_to_block_layout,
        get_w2_permute_indices_with_cache,
    )

    if device is None:
        device = w1_bf16.device
    device = torch.device(device)
    if w1_bf16.dtype != torch.bfloat16 or w2_bf16.dtype != torch.bfloat16:
        raise ValueError(
            "prepare_trtllm_mxint4_weights expects BF16 weights, got "
            f"w1={w1_bf16.dtype}, w2={w2_bf16.dtype}."
        )
    activation = _normalize_activation(activation)
    gemm1_rows = _gemm1_rows(intermediate_size, activation)
    expected_w1 = (num_local_experts, gemm1_rows, hidden_size)
    expected_w2 = (num_local_experts, hidden_size, intermediate_size)
    if tuple(w1_bf16.shape) != expected_w1 or tuple(w2_bf16.shape) != expected_w2:
        raise ValueError(
            f"weight shapes {tuple(w1_bf16.shape)}/{tuple(w2_bf16.shape)} != "
            f"expected {expected_w1}/{expected_w2}."
        )
    if hidden_size % 256 != 0 or intermediate_size % 256 != 0:
        raise ValueError(
            "TRTLLM MxInt4 requires hidden_size and intermediate_size divisible by 256."
        )

    w1 = w1_bf16.to(device).contiguous()
    w2 = w2_bf16.to(device).contiguous()
    w1_q, w1_sf = _mxint4_quantize(w1)
    w2_q, w2_sf = _mxint4_quantize(w2)
    w1_sf = w1_sf.reshape(num_local_experts, gemm1_rows, hidden_size // 32)
    w2_sf = w2_sf.reshape(num_local_experts, hidden_size, intermediate_size // 32)

    if permute_cache is None:
        permute_cache = _TRTLLM_MXINT4_PERMUTE_CACHE
    epilogue_tile_m = 128
    block_k = 128
    w1_views, w1_scale_views, w2_views, w2_scale_views = [], [], [], []
    for expert in range(num_local_experts):
        w1_permute = _maybe_get_cached_w3_w1_permute_indices(
            permute_cache,
            w1_q[expert],
            epilogue_tile_m,
            is_gated_act_gemm=activation.is_gated,
        )
        w1_scale_permute = _maybe_get_cached_w3_w1_permute_indices(
            permute_cache,
            w1_sf[expert],
            epilogue_tile_m,
            num_elts_per_sf=32,
            is_gated_act_gemm=activation.is_gated,
        )
        w2_permute = get_w2_permute_indices_with_cache(
            permute_cache,
            w2_q[expert],
            epilogue_tile_m,
            is_gated_act_gemm=activation.is_gated,
        )
        # Keep the established flat-test MxInt4 scale permutation contract;
        # preparation parity tests cover this asymmetric GEMM1/GEMM2 setting.
        w2_scale_permute = get_w2_permute_indices_with_cache(
            permute_cache,
            w2_sf[expert],
            epilogue_tile_m,
            num_elts_per_sf=16,
            is_gated_act_gemm=activation.is_gated,
        )

        w1_views.append(
            convert_to_block_layout(
                w1_q[expert][w1_permute.to(device)].contiguous(), block_k
            )
        )
        w1_scale_views.append(
            block_scale_interleave(
                w1_sf[expert][w1_scale_permute.to(device)].contiguous()
            )
        )
        w2_views.append(
            convert_to_block_layout(
                w2_q[expert][w2_permute.to(device)].contiguous(), block_k
            )
        )
        w2_scale_views.append(
            block_scale_interleave(
                w2_sf[expert][w2_scale_permute.to(device)].contiguous()
            )
        )

    result = {
        "gemm1_weights": torch.stack(w1_views),
        "gemm1_weights_scale": torch.stack(w1_scale_views).view(torch.bfloat16),
        "gemm2_weights": torch.stack(w2_views),
        "gemm2_weights_scale": torch.stack(w2_scale_views).view(torch.bfloat16),
    }
    result.update(_activation_param_view(activation, num_local_experts, device))
    return result


def prepare_trtllm_bf16_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
    permute_cache: Optional[dict] = None,
) -> Dict[str, torch.Tensor]:
    """Build the TRTLLM BF16 ``trtllm_bf16_routed`` weight view.

    Layout is ``BlockMajorK`` — the only layout the bf16 trtllm-gen entry points
    accept: per-expert fused-gated-activation row reorder chained with the
    ``epilogue_tile_m=128`` MMA shuffle for gemm1 (the w3_w1 permute), plain
    shuffle for gemm2, then ``block_k=128`` K-blocking on the uint8 view.  No
    quantization — weights stay bf16.  The gated-act reorder on gemm1 is
    required for SwiGLU: the kernel pairs gate/linear rows interleaved, and a
    shuffle-only layout mis-pairs them (systematically wrong output that still
    passes kernel-vs-same-kernel parity checks).

    Parameters
    ----------
    w1_bf16 : Tensor
        Expert weights for GEMM1. Gated activations use
        ``[num_local_experts, 2*intermediate_size, hidden_size]`` in ``[up, gate]``
        order; non-gated activations (ReLU2) use
        ``[num_local_experts, intermediate_size, hidden_size]``.
    w2_bf16 : Tensor
        Down-projection expert weights ``[num_local_experts, hidden_size, intermediate_size]``.
    num_local_experts, hidden_size, intermediate_size : int
        Expert geometry.
    device : torch.device, optional
        Target device; defaults to ``w1_bf16.device``.
    permute_cache : dict, optional
        Shape-keyed permute-index cache; defaults to a module-level cache.

    Returns
    -------
    dict
        Keys expected by ``TrtllmBf16RoutedRunner.pack_inputs``:
        ``gemm1_weights``, ``gemm2_weights`` (both bf16, BlockMajorK).
    """
    from .core import (
        _maybe_get_cached_w3_w1_permute_indices,
        convert_to_block_layout,
        get_w2_permute_indices_with_cache,
    )

    if device is None:
        device = w1_bf16.device
    if w1_bf16.dtype != torch.bfloat16 or w2_bf16.dtype != torch.bfloat16:
        raise ValueError(
            f"prepare_trtllm_bf16_weights expects bf16 weights, got "
            f"w1={w1_bf16.dtype}, w2={w2_bf16.dtype} (the uint8 byte-view below "
            f"would silently reinterpret other dtypes)"
        )
    activation = _normalize_activation(activation)
    gemm1_rows = _gemm1_rows(intermediate_size, activation)
    expect_w1 = (num_local_experts, gemm1_rows, hidden_size)
    expect_w2 = (num_local_experts, hidden_size, intermediate_size)
    if tuple(w1_bf16.shape) != expect_w1 or tuple(w2_bf16.shape) != expect_w2:
        raise ValueError(
            f"weight shapes {tuple(w1_bf16.shape)}/{tuple(w2_bf16.shape)} != "
            f"expected {expect_w1}/{expect_w2}"
        )
    # Honor the documented device target (no-op if already resident); contiguity
    # is required for the uint8 view below.
    w1_bf16 = w1_bf16.to(device).contiguous()
    w2_bf16 = w2_bf16.to(device).contiguous()
    if permute_cache is None:
        permute_cache = _TRTLLM_PERMUTE_CACHE

    epilogue_tile_m = 128  # TRTLLM kernel-internal constant
    block_k = 128

    w1_views, w2_views = [], []
    for i in range(num_local_experts):
        w1_u8 = w1_bf16[i].view(torch.uint8)
        p1 = _maybe_get_cached_w3_w1_permute_indices(
            permute_cache,
            w1_u8,
            epilogue_tile_m,
            is_gated_act_gemm=activation.is_gated,
        )
        w1_views.append(
            convert_to_block_layout(w1_u8[p1.to(device)].contiguous(), block_k)
        )

        w2_u8 = w2_bf16[i].view(torch.uint8)
        p2 = get_w2_permute_indices_with_cache(
            permute_cache,
            w2_u8,
            epilogue_tile_m,
            is_gated_act_gemm=activation.is_gated,
        )
        w2_views.append(
            convert_to_block_layout(w2_u8[p2.to(device)].contiguous(), block_k)
        )

    result = {
        "gemm1_weights": torch.stack(w1_views).view(torch.bfloat16),
        "gemm2_weights": torch.stack(w2_views).view(torch.bfloat16),
    }
    result.update(_activation_param_view(activation, num_local_experts, device))
    return result


def prepare_cutlass_bf16_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the canonical BF16 view consumed by ``CutlassBf16Runner``.

    ``w1_bf16`` is ``[E, 2*I, H]`` in semantic ``[up, gate]`` order for gated
    activations, or ``[E, I, H]`` for non-gated ones (ReLU2); the row
    count follows ``activation.is_gated``. ``w2_bf16`` is ``[E, H, I]``.
    CUTLASS BF16 paths consume these dense tensors directly; preparation
    validates the source contract and materializes contiguous tensors on the
    requested device.
    """
    if device is None:
        device = w1_bf16.device
    device = torch.device(device)
    if w1_bf16.dtype != torch.bfloat16 or w2_bf16.dtype != torch.bfloat16:
        raise TypeError(
            "prepare_cutlass_bf16_weights expects BF16 weights, got "
            f"w1={w1_bf16.dtype}, w2={w2_bf16.dtype}."
        )
    activation = _normalize_activation(activation)
    expected_w1 = (
        num_local_experts,
        _gemm1_rows(intermediate_size, activation),
        hidden_size,
    )
    expected_w2 = (num_local_experts, hidden_size, intermediate_size)
    if tuple(w1_bf16.shape) != expected_w1 or tuple(w2_bf16.shape) != expected_w2:
        raise ValueError(
            f"weight shapes {tuple(w1_bf16.shape)}/{tuple(w2_bf16.shape)} != "
            f"expected {expected_w1}/{expected_w2}."
        )
    return {
        "fc1_expert_weights": w1_bf16.to(device).contiguous(),
        "fc2_expert_weights": w2_bf16.to(device).contiguous(),
    }


def _swizzle_cutile_fp4_scales(
    scale: torch.Tensor, *, scale_block_size: int
) -> torch.Tensor:
    """Convert logical FP4 scales to the layout consumed by scaled MMA.

    Keeping this layout for both W4A4 and W4A16 lets a prepared weight view
    switch activation precision without retaining a second scale tensor.
    """
    num_experts, n, k_groups = scale.shape
    if scale_block_size not in (16, 32):
        raise ValueError(f"unsupported FP4 scale block size {scale_block_size}.")
    padded_n = (n + 127) // 128 * 128
    padded_k_groups = (k_groups + 3) // 4 * 4
    if padded_n != n or padded_k_groups != k_groups:
        padded = scale.new_zeros((num_experts, padded_n, padded_k_groups))
        padded[:, :n, :k_groups] = scale
        scale = padded
    reshaped = scale.reshape(num_experts * padded_n, padded_k_groups)
    reshaped = reshaped.reshape(
        num_experts * padded_n // 128, 4, 32, padded_k_groups // 4, 4
    )
    return (
        reshaped.permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(num_experts, padded_n // 128, padded_k_groups // 4, 32, 16)
    )


def _prepare_cutile_fp4_scales(
    scale: torch.Tensor,
    *,
    scale_block_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Select the FP4 scale layout for the target architecture.

    SM89/SM90 only run the W4A16 path, so retaining logical row-major scales
    avoids undoing the W4A4 scaled-MMA swizzle in every GEMM tile. SM12x keeps
    the swizzle so one prepared view remains usable by both W4A4 and W4A16.
    Both layouts retain the checkpoint scale dtype and element count (apart
    from the padding required by the W4A4 layout).
    """
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        if major < 10:
            return scale.contiguous()
    return _swizzle_cutile_fp4_scales(scale, scale_block_size=scale_block_size)


def prepare_cutile_nvfp4_weights(
    w1_fp4: torch.Tensor,
    w1_block_scale: torch.Tensor,
    w1_global_scale: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_block_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation_type: ActivationType = ActivationType.Swiglu,
    source_format: str = "modelopt",
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build checkpoint-native NVFP4 views for the cuTile MoE runners.

    Packed values use two E2M1 elements per byte along K. Block scales are
    E4M3 with a 16-element K group, and global scales are per expert or, for a
    gated GEMM1, optionally per ``[up, gate]`` shard. On SM12x, the shared
    W4A4/W4A16 scaled-MMA layout pads outer scale rows to a multiple of 128.
    """
    from .api import _CUTILE_SUPPORTED_ACTIVATIONS

    activation_type = ActivationType(activation_type)
    if activation_type not in _CUTILE_SUPPORTED_ACTIVATIONS:
        raise ValueError(f"unsupported cuTile NVFP4 activation {activation_type!r}.")
    if hidden_size % 64 != 0 or intermediate_size % 64 != 0:
        raise ValueError(
            "cuTile NVFP4 requires hidden_size and intermediate_size divisible by 64."
        )
    if device is None:
        device = w1_fp4.device
    device = torch.device(device)
    tensors = (
        w1_fp4,
        w1_block_scale,
        w1_global_scale,
        w2_fp4,
        w2_block_scale,
        w2_global_scale,
    )
    if any(t.device != tensors[0].device for t in tensors):
        raise ValueError("cuTile NVFP4 checkpoint tensors must share one device.")
    if w1_fp4.dtype != torch.uint8 or w2_fp4.dtype != torch.uint8:
        raise TypeError("cuTile NVFP4 packed weights must use torch.uint8.")
    if (
        w1_block_scale.dtype != torch.float8_e4m3fn
        or w2_block_scale.dtype != torch.float8_e4m3fn
    ):
        raise TypeError("cuTile NVFP4 block scales must use torch.float8_e4m3fn.")
    if w1_global_scale.dtype != torch.float32 or w2_global_scale.dtype != torch.float32:
        raise TypeError("cuTile NVFP4 global scales must use torch.float32.")

    w1_rows = intermediate_size * (2 if activation_type.is_gated else 1)
    expected_w1 = (num_local_experts, w1_rows, hidden_size // 2)
    expected_w1_scale = (num_local_experts, w1_rows, hidden_size // 16)
    expected_w2 = (num_local_experts, hidden_size, intermediate_size // 2)
    expected_w2_scale = (num_local_experts, hidden_size, intermediate_size // 16)
    if tuple(w1_fp4.shape) != expected_w1 or tuple(w2_fp4.shape) != expected_w2:
        raise ValueError(
            f"cuTile NVFP4 weight shapes {tuple(w1_fp4.shape)}/{tuple(w2_fp4.shape)} "
            f"!= expected {expected_w1}/{expected_w2}."
        )
    if (
        tuple(w1_block_scale.shape) != expected_w1_scale
        or tuple(w2_block_scale.shape) != expected_w2_scale
    ):
        raise ValueError(
            "cuTile NVFP4 block-scale shapes "
            f"{tuple(w1_block_scale.shape)}/{tuple(w2_block_scale.shape)} != "
            f"expected {expected_w1_scale}/{expected_w2_scale}."
        )
    allowed_w1_global_shapes: set[tuple[int, ...]] = {(num_local_experts,)}
    if activation_type.is_gated:
        allowed_w1_global_shapes.add((num_local_experts, 2))
    if tuple(w1_global_scale.shape) not in allowed_w1_global_shapes:
        raise ValueError(
            "cuTile NVFP4 GEMM1 global scale must be [E] or [E, 2] for a gated activation."
        )
    if tuple(w2_global_scale.shape) != (num_local_experts,):
        raise ValueError("cuTile NVFP4 GEMM2 global scale must have shape [E].")

    source = source_format.lower().replace("-", "_")
    if source not in ("modelopt", "modelopt_nvfp4", "compressed_tensors"):
        raise ValueError(
            "source_format must be 'modelopt' or 'compressed_tensors', "
            f"got {source_format!r}."
        )
    if source == "compressed_tensors":
        w1_global_scale = 1.0 / w1_global_scale
        w2_global_scale = 1.0 / w2_global_scale

    w1_fp4 = w1_fp4.to(device)
    w1_block_scale = w1_block_scale.to(device)
    w1_global_scale = w1_global_scale.to(device)
    w2_fp4 = w2_fp4.to(device)
    w2_block_scale = w2_block_scale.to(device)
    w2_global_scale = w2_global_scale.to(device)
    if activation_type.is_gated:
        up, gate = w1_fp4.chunk(2, dim=1)
        w1_fp4 = torch.cat((gate, up), dim=1)
        up_scale, gate_scale = w1_block_scale.chunk(2, dim=1)
        w1_block_scale = torch.cat((gate_scale, up_scale), dim=1)
        if w1_global_scale.ndim == 2:
            w1_global_scale = w1_global_scale[:, [1, 0]]

    result = {
        "w1": w1_fp4.contiguous(),
        "w1_scale": w1_block_scale.contiguous(),
        "w1_global_scale": w1_global_scale.contiguous(),
        "w2": w2_fp4.contiguous(),
        "w2_scale": w2_block_scale.contiguous(),
        "w2_global_scale": w2_global_scale.contiguous(),
    }
    result["w1_scale"] = _prepare_cutile_fp4_scales(
        result["w1_scale"],
        scale_block_size=16,
        device=device,
    )
    result["w2_scale"] = _prepare_cutile_fp4_scales(
        result["w2_scale"],
        scale_block_size=16,
        device=device,
    )
    return result


def prepare_cutile_mxfp4_weights(
    w1_fp4: torch.Tensor,
    w1_block_scale: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_block_scale: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation_type: ActivationType = ActivationType.Swiglu,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build an architecture-native MXFP4 weight view for cuTile.

    Packed values remain checkpoint-native E2M1 pairs. Logical UE8M0 scales
    use 32-element K groups. SM12x converts them once to the scaled-MMA layout
    shared by W4A4 and W4A16; SM89/SM90 retain a compact row-major layout for
    W4A16.
    """
    from .api import _CUTILE_SUPPORTED_ACTIVATIONS

    activation_type = ActivationType(activation_type)
    if activation_type not in _CUTILE_SUPPORTED_ACTIVATIONS:
        raise ValueError(f"unsupported cuTile MXFP4 activation {activation_type!r}.")
    if hidden_size % 32 != 0 or intermediate_size % 32 != 0:
        raise ValueError(
            "cuTile MXFP4 requires hidden_size and intermediate_size divisible by 32."
        )
    if device is None:
        device = w1_fp4.device
    device = torch.device(device)
    tensors = (w1_fp4, w1_block_scale, w2_fp4, w2_block_scale)
    if any(t.device != tensors[0].device for t in tensors):
        raise ValueError("cuTile MXFP4 checkpoint tensors must share one device.")
    if w1_fp4.dtype != torch.uint8 or w2_fp4.dtype != torch.uint8:
        raise TypeError("cuTile MXFP4 packed weights must use torch.uint8.")
    e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
    if e8m0_dtype is None:
        raise RuntimeError("cuTile MXFP4 requires torch.float8_e8m0fnu support.")
    if w1_block_scale.dtype not in (
        torch.uint8,
        e8m0_dtype,
    ) or w2_block_scale.dtype not in (
        torch.uint8,
        e8m0_dtype,
    ):
        raise TypeError("cuTile MXFP4 block scales must use uint8 or float8_e8m0fnu.")

    w1_rows = intermediate_size * (2 if activation_type.is_gated else 1)
    expected_w1 = (num_local_experts, w1_rows, hidden_size // 2)
    expected_w1_scale = (num_local_experts, w1_rows, hidden_size // 32)
    expected_w2 = (num_local_experts, hidden_size, intermediate_size // 2)
    expected_w2_scale = (num_local_experts, hidden_size, intermediate_size // 32)
    if tuple(w1_fp4.shape) != expected_w1 or tuple(w2_fp4.shape) != expected_w2:
        raise ValueError(
            f"cuTile MXFP4 weight shapes {tuple(w1_fp4.shape)}/{tuple(w2_fp4.shape)} "
            f"!= expected {expected_w1}/{expected_w2}."
        )
    if (
        tuple(w1_block_scale.shape) != expected_w1_scale
        or tuple(w2_block_scale.shape) != expected_w2_scale
    ):
        raise ValueError(
            "cuTile MXFP4 block-scale shapes "
            f"{tuple(w1_block_scale.shape)}/{tuple(w2_block_scale.shape)} != "
            f"expected {expected_w1_scale}/{expected_w2_scale}."
        )

    w1_fp4 = w1_fp4.to(device)
    w2_fp4 = w2_fp4.to(device)
    w1_block_scale = w1_block_scale.to(device).contiguous().view(e8m0_dtype)
    w2_block_scale = w2_block_scale.to(device).contiguous().view(e8m0_dtype)
    if activation_type.is_gated:
        up, gate = w1_fp4.chunk(2, dim=1)
        w1_fp4 = torch.cat((gate, up), dim=1)
        up_scale, gate_scale = w1_block_scale.chunk(2, dim=1)
        w1_block_scale = torch.cat(
            (gate_scale.view(torch.uint8), up_scale.view(torch.uint8)), dim=1
        ).view(e8m0_dtype)

    return {
        "w1": w1_fp4.contiguous(),
        "w1_scale": _prepare_cutile_fp4_scales(
            w1_block_scale.contiguous(),
            scale_block_size=32,
            device=device,
        ),
        "w1_global_scale": torch.ones(
            num_local_experts, dtype=torch.float32, device=device
        ),
        "w2": w2_fp4.contiguous(),
        "w2_scale": _prepare_cutile_fp4_scales(
            w2_block_scale.contiguous(),
            scale_block_size=32,
            device=device,
        ),
        "w2_global_scale": torch.ones(
            num_local_experts, dtype=torch.float32, device=device
        ),
    }


def prepare_cutile_fp8_weights(
    w1_fp8: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    block_scaled: bool,
    activation_type: ActivationType = ActivationType.Swiglu,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Prepare checkpoint E4M3 weights without requantizing or expanding them.

    Per-tensor scales are FP32, one per expert GEMM (shape ``[E]``).
    MXFP8 scales are E8M0 bytes in logical ``[E, N, K/32]`` order.
    Both A16 and A8 consume the same prepared tensors on every supported GPU.
    Canonical gated GEMM1 rows arrive as ``[up, gate]`` and are prepared in the
    kernel-consumed ``[gate, up]`` order.
    """
    from .api import _CUTILE_SUPPORTED_ACTIVATIONS

    activation_type = ActivationType(activation_type)
    if activation_type not in _CUTILE_SUPPORTED_ACTIVATIONS:
        raise ValueError(f"unsupported cuTile FP8 activation {activation_type!r}.")
    if (
        min(hidden_size, intermediate_size) <= 0
        or hidden_size % 32
        or intermediate_size % 32
    ):
        raise ValueError(
            "cuTile FP8 requires positive hidden/intermediate sizes divisible by 32."
        )
    if device is None:
        device = w1_fp8.device
    device = torch.device(device)
    rows = intermediate_size * (2 if activation_type.is_gated else 1)
    result = {}
    for name, weight, scale, n, k in (
        ("w1", w1_fp8, w1_scale, rows, hidden_size),
        ("w2", w2_fp8, w2_scale, hidden_size, intermediate_size),
    ):
        if weight.dtype != torch.float8_e4m3fn:
            raise TypeError("cuTile FP8 weights must use torch.float8_e4m3fn.")
        if tuple(weight.shape) != (num_local_experts, n, k):
            raise ValueError(f"{name} must have shape {(num_local_experts, n, k)}.")
        shape = (
            (num_local_experts, n, k // 32) if block_scaled else (num_local_experts,)
        )
        if tuple(scale.shape) != shape:
            raise ValueError(f"{name}_scale must have shape {shape}.")
        dtype = torch.float8_e8m0fnu if block_scaled else torch.float32
        if scale.dtype not in ((dtype, torch.uint8) if block_scaled else (dtype,)):
            raise TypeError(f"{name}_scale must use {dtype}.")
        weight = weight.to(device).contiguous()
        scale = scale.to(device).contiguous().view(dtype)
        if name == "w1" and activation_type.is_gated:
            up, gate = weight.view(torch.uint8).chunk(2, dim=1)
            weight = torch.cat((gate, up), dim=1).view(torch.float8_e4m3fn)
            if block_scaled:
                up, gate = scale.view(torch.uint8).chunk(2, dim=1)
                scale = torch.cat((gate, up), dim=1).view(dtype)
        result[name] = weight
        result[f"{name}_scale"] = scale
    return result


def prepare_cutile_bf16_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation_type: ActivationType = ActivationType.Swiglu,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the native BF16 weight view for ``CuTileBf16Runner``.

    Gated canonical GEMM1 weights use ``[E, 2I, H]`` in semantic
    ``[up, gate]`` order; preparation swaps the halves before transposing.
    Non-gated weights use ``[E, I, H]`` and need only the transpose. GEMM2
    changes from ``[E, H, I]`` to ``[E, I, H]`` for both activation families.
    """
    from .api import _CUTILE_SUPPORTED_ACTIVATIONS

    if device is None:
        device = w1_bf16.device
    device = torch.device(device)
    if w1_bf16.dtype != torch.bfloat16 or w2_bf16.dtype != torch.bfloat16:
        raise TypeError(
            "prepare_cutile_bf16_weights expects BF16 weights, got "
            f"w1={w1_bf16.dtype}, w2={w2_bf16.dtype}."
        )
    activation_type = ActivationType(activation_type)
    if activation_type not in _CUTILE_SUPPORTED_ACTIVATIONS:
        raise ValueError(f"unsupported cuTile BF16 activation {activation_type!r}.")
    expected_w1 = (
        num_local_experts,
        intermediate_size * (2 if activation_type.is_gated else 1),
        hidden_size,
    )
    expected_w2 = (num_local_experts, hidden_size, intermediate_size)
    if tuple(w1_bf16.shape) != expected_w1 or tuple(w2_bf16.shape) != expected_w2:
        raise ValueError(
            f"weight shapes {tuple(w1_bf16.shape)}/{tuple(w2_bf16.shape)} != "
            f"expected {expected_w1}/{expected_w2}."
        )

    w1 = w1_bf16.to(device)
    if activation_type.is_gated:
        up, gate = w1.chunk(2, dim=1)
        w1 = torch.cat((gate, up), dim=1)
    return {
        "w1": w1.transpose(1, 2).contiguous(),
        "w2": w2_bf16.to(device).transpose(1, 2).contiguous(),
    }


@torch.no_grad()
def _quantize_mxfp4_linear(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize rows to packed E2M1 with linear per-32 UE8M0 scales.

    The generic CUDA ``fp4_quantize`` kernel currently produces incorrect
    MXFP4 output on SM90, so the Hopper W4A16 preparation path uses this
    architecture-independent Torch implementation. Work is chunked by rows to
    keep temporary FP32 storage bounded for model-sized expert tensors.
    """
    if weight.ndim != 2 or weight.shape[1] % 32 != 0:
        raise ValueError(
            "MXFP4 linear quantization requires a 2D tensor with K divisible by 32."
        )
    rows, columns = weight.shape
    packed = torch.empty((rows, columns // 2), dtype=torch.uint8, device=weight.device)
    scales = torch.empty((rows, columns // 32), dtype=torch.uint8, device=weight.device)
    # Midpoints between the positive E2M1 values
    # [0, .5, 1, 1.5, 2, 3, 4, 6]. ``right=False`` keeps midpoint ties on the
    # lower value, matching argmin over the ordered code-point table.
    boundaries = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
        dtype=torch.float32,
        device=weight.device,
    )
    max_chunk_elements = 8 * 1024 * 1024
    chunk_rows = max(1, max_chunk_elements // columns)
    for begin in range(0, rows, chunk_rows):
        end = min(begin + chunk_rows, rows)
        blocks = weight[begin:end].to(torch.float32).reshape(-1, columns // 32, 32)
        block_scale = blocks.abs().amax(dim=-1) / 6.0
        nonzero = block_scale > 0
        safe_scale = torch.where(nonzero, block_scale, torch.ones_like(block_scale))
        # MX block scales round upward so every finite value remains within the
        # E2M1 magnitude range. E8M0 byte 255 is NaN; finite exponents stop at
        # 127 (byte 254). All-zero blocks use the minimum scale byte 0.
        exponent = torch.ceil(torch.log2(safe_scale)).to(torch.int64)
        exponent = exponent.clamp(-127, 127)
        exponent = torch.where(nonzero, exponent, -127)
        scales[begin:end].copy_((exponent + 127).to(torch.uint8))
        actual_scale = torch.exp2(exponent.to(torch.float32)).unsqueeze(-1)
        scaled = blocks / actual_scale
        magnitude_code = torch.bucketize(scaled.abs(), boundaries, right=False)
        nibbles = magnitude_code | ((scaled < 0).to(torch.int64) << 3)
        nibbles = nibbles.reshape(end - begin, columns)
        packed[begin:end].copy_(
            (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).to(torch.uint8)
        )
    return packed, scales


def prepare_cutlass_w4a16_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the SM90 mixed-input MXFP4 view for ``CutlassW4A16Runner``.

    An SM90-safe Torch quantizer first produces logical packed E2M1 weights and
    linear UE8M0 scales. Both are then folded into the byte layouts consumed by
    the Hopper mixed-input GEMM.
    """
    if w1_bf16.dtype != torch.bfloat16 or w2_bf16.dtype != torch.bfloat16:
        raise TypeError(
            "prepare_cutlass_w4a16_weights expects BF16 weights, got "
            f"w1={w1_bf16.dtype}, w2={w2_bf16.dtype}."
        )
    if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
        raise ValueError(
            "Cutlass W4A16 requires hidden_size and intermediate_size divisible by 128."
        )
    activation = _normalize_activation(activation)
    gemm1_rows = _gemm1_rows(intermediate_size, activation)
    expected_w1 = (num_local_experts, gemm1_rows, hidden_size)
    expected_w2 = (num_local_experts, hidden_size, intermediate_size)
    if tuple(w1_bf16.shape) != expected_w1 or tuple(w2_bf16.shape) != expected_w2:
        raise ValueError(
            f"weight shapes {tuple(w1_bf16.shape)}/{tuple(w2_bf16.shape)} != "
            f"expected {expected_w1}/{expected_w2}."
        )
    if device is None:
        device = w1_bf16.device
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"Cutlass W4A16 preparation requires CUDA, got {device}.")

    def quantize(weight: torch.Tensor, rows: int, cols: int):
        weight = weight.to(device).contiguous().view(num_local_experts * rows, cols)
        packed, scales = _quantize_mxfp4_linear(weight)
        packed = packed.view(num_local_experts, rows, cols // 2)
        scales = scales.view(num_local_experts, rows, cols // 32)
        return (
            interleave_moe_weights_for_sm90_mixed_gemm(packed, "fp4"),
            interleave_moe_scales_for_sm90_mixed_gemm(scales),
        )

    w1, w1_scale = quantize(w1_bf16, gemm1_rows, hidden_size)
    w2, w2_scale = quantize(w2_bf16, hidden_size, intermediate_size)
    return {
        "fc1_expert_weights": w1,
        "fc1_expert_scales": w1_scale,
        "fc2_expert_weights": w2,
        "fc2_expert_scales": w2_scale,
    }


_NVFP4_SF_VEC_SIZE = 16
# MinKDimAlignmentNVFP4 of the CUTLASS expand kernel: the row stride of the
# linear activation block scale is padded to hidden_size / 16 rounded up to
# this alignment / 16, so hidden_size itself must be a multiple of it.
_CUTLASS_NVFP4_HIDDEN_ALIGNMENT = 64
_NVFP4_SF_SWIZZLE_ROWS = 128


def _nvfp4_swizzled_scale_shape(rows: int, cols: int) -> Tuple[int, int]:
    """CUTLASS 128x4 swizzled NVFP4 scale layout for an ``[N, K]`` matrix."""
    return (
        round_up(rows, _NVFP4_SF_SWIZZLE_ROWS),
        round_up(cols // _NVFP4_SF_VEC_SIZE, 4),
    )


def prepare_cutlass_nvfp4_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the CUTLASS NVFP4 view consumed by ``CutlassNvfp4Runner``.

    Canonical source is BF16 ``w1_bf16 [E, rows, H]``, where ``rows`` is
    ``2*I`` in semantic ``[up, gate]`` order for gated activations and ``I``
    for non-gated activations, plus ``w2_bf16 [E, H, I]``. Each expert is quantized
    independently with ``fp4_quantize`` (``sf_vec_size=16``, swizzled scales)
    so 128-row swizzle tiles never cross expert boundaries. Global scales are
    fixed at 1.0 to match the other unified NVFP4 prepares; the kernel still
    receives the six-tensor CUTLASS ``quant_scales`` contract.

    Do not reuse TRTLLM shuffled or BlockMajorK tensors: CUTLASS consumes the
    packed uint8 payload plus the swizzled ``fp4_quantize`` scale buffer.
    """
    from ..quantization.fp4_quantization import fp4_quantize

    if w1_bf16.dtype != torch.bfloat16 or w2_bf16.dtype != torch.bfloat16:
        raise TypeError(
            "prepare_cutlass_nvfp4_weights expects BF16 weights, got "
            f"w1={w1_bf16.dtype}, w2={w2_bf16.dtype}."
        )
    # The expand kernel reads the canonical linear input_sf with a row stride
    # padded to MinKDimAlignmentNVFP4 (64), so a compact [M, H / 16] pack is
    # only correct for H % 64 == 0. GEMM2's input is quantized in-kernel, so
    # I only needs the 16-element block. Reject here, at load time, rather
    # than on the first forward.
    if hidden_size % _CUTLASS_NVFP4_HIDDEN_ALIGNMENT != 0:
        raise ValueError(
            "Cutlass NVFP4 requires hidden_size divisible by "
            f"{_CUTLASS_NVFP4_HIDDEN_ALIGNMENT}, got {hidden_size}."
        )
    if intermediate_size % _NVFP4_SF_VEC_SIZE != 0:
        raise ValueError(
            "Cutlass NVFP4 requires intermediate_size divisible by "
            f"{_NVFP4_SF_VEC_SIZE}, got {intermediate_size}."
        )
    activation = _normalize_activation(activation)
    gemm1_rows = _gemm1_rows(intermediate_size, activation)
    expected_w1 = (num_local_experts, gemm1_rows, hidden_size)
    expected_w2 = (num_local_experts, hidden_size, intermediate_size)
    if tuple(w1_bf16.shape) != expected_w1 or tuple(w2_bf16.shape) != expected_w2:
        raise ValueError(
            f"weight shapes {tuple(w1_bf16.shape)}/{tuple(w2_bf16.shape)} != "
            f"expected {expected_w1}/{expected_w2}."
        )
    if device is None:
        device = w1_bf16.device
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"Cutlass NVFP4 preparation requires CUDA, got {device}.")

    w1_bf16 = w1_bf16.to(device).contiguous()
    w2_bf16 = w2_bf16.to(device).contiguous()
    # Unit global scale keeps prepare aligned with the other unified NVFP4
    # backends. Per-expert amax scales remain a flat-API concern.
    global_scale = torch.ones(1, device=device, dtype=torch.float32)

    def quantize_experts(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        packed_rows = []
        scale_rows = []
        scale_shape = _nvfp4_swizzled_scale_shape(weight.shape[1], weight.shape[2])
        for expert in range(num_local_experts):
            packed, scale = fp4_quantize(
                weight[expert],
                global_scale=global_scale,
                sf_vec_size=_NVFP4_SF_VEC_SIZE,
                sf_use_ue8m0=False,
                is_sf_swizzled_layout=True,
            )
            packed_rows.append(packed)
            scale_rows.append(scale.view(*scale_shape))
        return torch.stack(packed_rows), torch.stack(scale_rows)

    w1_q, w1_block_scale = quantize_experts(w1_bf16)
    w2_q, w2_block_scale = quantize_experts(w2_bf16)
    ones = torch.ones(num_local_experts, device=device, dtype=torch.float32)
    act_global = torch.ones((), device=device, dtype=torch.float32)
    return {
        "fc1_expert_weights": w1_q,
        "fc2_expert_weights": w2_q,
        "fc1_act_global_scale": act_global,
        "fc1_weight_block_scale": w1_block_scale,
        "fc1_dequant_scale": ones,
        "fc2_act_global_scale": act_global.clone(),
        "fc2_weight_block_scale": w2_block_scale,
        "fc2_dequant_scale": ones.clone(),
    }


def _require_canonical_cutlass_bf16_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    name: str,
    activation=None,
    alignment: Optional[int] = None,
    require_cuda: bool = False,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.device]:
    """Validate canonical BF16 expert weights and move them onto ``device``."""
    if w1_bf16.dtype != torch.bfloat16 or w2_bf16.dtype != torch.bfloat16:
        raise TypeError(
            f"{name} expects BF16 weights, got w1={w1_bf16.dtype}, w2={w2_bf16.dtype}."
        )
    if alignment is not None and (
        hidden_size % alignment != 0 or intermediate_size % alignment != 0
    ):
        raise ValueError(
            f"{name} requires hidden_size and intermediate_size divisible by "
            f"{alignment}."
        )
    activation = _normalize_activation(activation)
    expected_w1 = (
        num_local_experts,
        _gemm1_rows(intermediate_size, activation),
        hidden_size,
    )
    expected_w2 = (num_local_experts, hidden_size, intermediate_size)
    if tuple(w1_bf16.shape) != expected_w1 or tuple(w2_bf16.shape) != expected_w2:
        raise ValueError(
            f"weight shapes {tuple(w1_bf16.shape)}/{tuple(w2_bf16.shape)} != "
            f"expected {expected_w1}/{expected_w2}."
        )
    if device is None:
        device = w1_bf16.device
    device = torch.device(device)
    if require_cuda and device.type != "cuda":
        raise ValueError(f"{name} requires CUDA, got {device}.")
    return w1_bf16.to(device).contiguous(), w2_bf16.to(device).contiguous(), device


def prepare_cutlass_fp8_per_tensor_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    hidden_states_scale_global: Union[float, torch.Tensor],
    intermediate_scale_global: Union[float, torch.Tensor],
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the unshuffled per-tensor FP8 view for ``CutlassFp8PerTensorRunner``.

    Each expert uses one E4M3 multiplier. ``hidden_states_scale_global`` and
    ``intermediate_scale_global`` are the same static calibration
    *multipliers* the TRTLLM per-tensor view carries (``q = x * scale``);
    activations are quantized with the former by
    ``prepare_trtllm_fp8_per_tensor_activations`` and carry no pack scale, and
    GEMM1 output is requantized with the latter before GEMM2.

    The flat CUTLASS ``quant_scales`` ABI is folded here, once at load time:
    ``fc1_dequant_scale = fc1_dequant / hidden_states_scale_global`` (``[E]``),
    ``fc2_act_quant_scale = intermediate_scale_global`` (0-dim),
    ``fc2_dequant_scale = fc2_dequant / intermediate_scale_global`` (``[E]``),
    ``fc1_act_dequant_scale = 1 / hidden_states_scale_global`` (0-dim). The
    runner passes these four through unchanged. ``fc1_dequant`` /
    ``fc2_dequant`` (per-expert weight dequant, ``amax / fp8_max``) and the two
    global multipliers are kept as calibration metadata for callers preparing
    activations or building a reference; the runner ignores them. To
    re-calibrate, call this function again.
    """
    w1_bf16, w2_bf16, device = _require_canonical_cutlass_bf16_weights(
        w1_bf16,
        w2_bf16,
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        name="prepare_cutlass_fp8_per_tensor_weights",
        activation=activation,
        device=device,
    )
    w1_q, w1_mult = _quantize_fp8_per_expert(w1_bf16)
    w2_q, w2_mult = _quantize_fp8_per_expert(w2_bf16)
    act_scale = _fp8_per_tensor_scale(
        hidden_states_scale_global, name="hidden_states_scale_global", device=device
    )
    inter_scale = _fp8_per_tensor_scale(
        intermediate_scale_global, name="intermediate_scale_global", device=device
    )
    fc1_dequant = (1.0 / w1_mult).contiguous()
    fc2_dequant = (1.0 / w2_mult).contiguous()
    return {
        "fc1_expert_weights": w1_q,
        "fc2_expert_weights": w2_q,
        # Flat quant_scales ABI, in slot order.
        "fc1_dequant_scale": (fc1_dequant / act_scale).contiguous(),
        "fc2_act_quant_scale": inter_scale.clone(),
        "fc2_dequant_scale": (fc2_dequant / inter_scale).contiguous(),
        "fc1_act_dequant_scale": act_scale.reciprocal(),
        # Calibration metadata; the runner ignores these keys.
        "fc1_dequant": fc1_dequant,
        "fc2_dequant": fc2_dequant,
        # Copies, so the view never aliases a caller tensor that may be written
        # in place after preparation.
        "hidden_states_scale_global": act_scale.clone(),
        "intermediate_scale_global": inter_scale.clone(),
    }


def prepare_cutlass_fp8_block_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the DeepSeek 128x128 FP8 block-scale view for CUTLASS.

    Reuses the unified DeepSeek weight quantizer and leaves tensors unshuffled.
    ``hidden_size`` and ``intermediate_size`` must be divisible by 128.
    """
    w1_bf16, w2_bf16, _device = _require_canonical_cutlass_bf16_weights(
        w1_bf16,
        w2_bf16,
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        name="prepare_cutlass_fp8_block_weights",
        activation=activation,
        alignment=128,
        device=device,
    )
    w1_q, w1_scale = _deepseek_fp8_quantize_weights(w1_bf16)
    w2_q, w2_scale = _deepseek_fp8_quantize_weights(w2_bf16)
    return {
        "fc1_expert_weights": w1_q.contiguous(),
        "fc2_expert_weights": w2_q.contiguous(),
        "fc1_block_scale": w1_scale.contiguous(),
        "fc2_block_scale": w2_scale.contiguous(),
    }


def prepare_cutlass_mxfp8_activations(
    hidden_states_bf16: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[M, H]`` BF16 activations to MXFP8 with swizzled scales."""
    from ..quantization.fp8_quantization import mxfp8_quantize

    if hidden_states_bf16.dtype != torch.bfloat16 or hidden_states_bf16.dim() != 2:
        raise ValueError(
            "prepare_cutlass_mxfp8_activations expects a 2D BF16 tensor, "
            f"got shape={tuple(hidden_states_bf16.shape)}, "
            f"dtype={hidden_states_bf16.dtype}."
        )
    if hidden_states_bf16.shape[1] % 32 != 0:
        raise ValueError(
            "MXFP8 activations require hidden_size divisible by 32, got "
            f"{hidden_states_bf16.shape[1]}."
        )
    return mxfp8_quantize(hidden_states_bf16, is_sf_swizzled_layout=True, alignment=32)


def _quantize_mxfp4_experts(
    weight: torch.Tensor, num_local_experts: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    from ..quantization.fp4_quantization import mxfp4_quantize

    packed_rows = []
    scale_rows = []
    for expert in range(num_local_experts):
        packed, scale = mxfp4_quantize(weight[expert])
        packed_rows.append(packed)
        scale_rows.append(scale)
    return torch.stack(packed_rows), torch.stack(scale_rows)


def prepare_cutlass_mxfp8_mxfp4_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the CUTLASS MXFP4 weight view consumed with MXFP8 activations.

    MXFP4 block scales are 32-wide, but the fused-MoE binding still requires
    ``hidden_size`` and ``intermediate_size`` divisible by 128.
    """
    w1_bf16, w2_bf16, device = _require_canonical_cutlass_bf16_weights(
        w1_bf16,
        w2_bf16,
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        name="prepare_cutlass_mxfp8_mxfp4_weights",
        activation=activation,
        alignment=128,
        require_cuda=True,
        device=device,
    )
    w1_q, w1_scale = _quantize_mxfp4_experts(w1_bf16, num_local_experts)
    w2_q, w2_scale = _quantize_mxfp4_experts(w2_bf16, num_local_experts)
    fake_input_scale = torch.ones(num_local_experts, device=device, dtype=torch.float32)
    return {
        "fc1_expert_weights": w1_q.contiguous(),
        "fc2_expert_weights": w2_q.contiguous(),
        "fc1_expert_scales": w1_scale.contiguous(),
        "fc2_expert_scales": w2_scale.contiguous(),
        "fc1_input_scale": fake_input_scale,
        "fc2_input_scale": fake_input_scale.clone(),
    }


def _pack_mxfp8_weight_scales(
    scale_u8: torch.Tensor, rows: int, cols: int
) -> torch.Tensor:
    # CUTLASS MXFP8 SF N-dim is alignToSfDim(N, 128). Callers must pass the
    # already-gated row count (2 * round_up(I, 128) for SwiGLU fc1); combining
    # as round_up(2*I, 128) is smaller when I % 128 != 0.
    num_experts = scale_u8.size(0)
    aligned_rows = round_up(rows, 128)
    aligned_k_scales = round_up(cols // 32, 4)
    return (
        scale_u8.contiguous()
        .view(num_experts, aligned_rows, aligned_k_scales)
        .view(torch.int32)
        .contiguous()
    )


def _quantize_mxfp8_experts(
    weight: torch.Tensor, num_local_experts: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    from ..quantization.fp8_quantization import mxfp8_quantize

    packed_rows = []
    scale_rows = []
    for expert in range(num_local_experts):
        packed, scale = mxfp8_quantize(
            weight[expert], is_sf_swizzled_layout=True, alignment=32
        )
        packed_rows.append(packed)
        scale_rows.append(scale)
    return torch.stack(packed_rows), torch.stack(scale_rows)


def prepare_cutlass_mxfp8_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the CUTLASS MXFP8 weight view consumed with MXFP8 activations.

    MXFP8 block scales are 32-wide, but the fused-MoE binding requires
    ``hidden_size`` and ``intermediate_size`` divisible by 128. The gated fc1
    SF N-dim is ``2 * round_up(I, 128)``, which only matches
    ``mxfp8_quantize``'s ``round_up(2*I, 128)`` output when ``I % 128 == 0``.
    """
    w1_bf16, w2_bf16, device = _require_canonical_cutlass_bf16_weights(
        w1_bf16,
        w2_bf16,
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        name="prepare_cutlass_mxfp8_weights",
        activation=activation,
        alignment=128,
        require_cuda=True,
        device=device,
    )
    activation = _normalize_activation(activation)
    gemm1_rows = _gemm1_rows(intermediate_size, activation)
    w1_q, w1_scale = _quantize_mxfp8_experts(w1_bf16, num_local_experts)
    w2_q, w2_scale = _quantize_mxfp8_experts(w2_bf16, num_local_experts)
    fake_input_scale = torch.ones(num_local_experts, device=device, dtype=torch.float32)
    return {
        "fc1_expert_weights": w1_q.contiguous(),
        "fc2_expert_weights": w2_q.contiguous(),
        "fc1_expert_scales": _pack_mxfp8_weight_scales(
            w1_scale, gemm1_rows, hidden_size
        ),
        "fc2_expert_scales": _pack_mxfp8_weight_scales(
            w2_scale, hidden_size, intermediate_size
        ),
        "fc1_input_scale": fake_input_scale,
        "fc2_input_scale": fake_input_scale.clone(),
    }


def _quantize_int4_grouped(
    weight: torch.Tensor, group_size: int = 128
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT4 pack with per-group BF16 scales along the last dimension."""
    if weight.ndim != 3 or weight.shape[-1] % group_size != 0:
        raise ValueError(
            "INT4 grouped quantization requires a 3D tensor whose last dim is "
            f"divisible by {group_size}; got {tuple(weight.shape)}."
        )
    experts, rows, cols = weight.shape
    blocks = weight.to(torch.float32).reshape(
        experts, rows, cols // group_size, group_size
    )
    amax = blocks.abs().amax(dim=-1)
    scale = torch.where(amax > 0, amax / 7.0, torch.ones_like(amax))
    quantized = (blocks / scale.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)
    quantized = quantized.reshape(experts, rows, cols)
    even = (quantized[..., 0::2] & 0xF).to(torch.uint8)
    odd = (quantized[..., 1::2] & 0xF).to(torch.uint8)
    packed = even | (odd << 4)
    return packed.contiguous(), scale.to(torch.bfloat16).contiguous()


def prepare_cutlass_w4a8_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the SM90 packed INT4 view for ``CutlassW4A8Runner``.

    Canonical BF16 weights are quantized in groups of 128, then folded with the
    mixed-input INT4 interleave. Activation prequant scales are identity so the
    kernel can quantize BF16 activations internally.
    """
    group_size = 128
    w1_bf16, w2_bf16, device = _require_canonical_cutlass_bf16_weights(
        w1_bf16,
        w2_bf16,
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        name="prepare_cutlass_w4a8_weights",
        activation=activation,
        alignment=group_size,
        require_cuda=True,
        device=device,
    )
    w1_packed, w1_scale = _quantize_int4_grouped(w1_bf16, group_size)
    w2_packed, w2_scale = _quantize_int4_grouped(w2_bf16, group_size)
    w1_il = interleave_moe_weights_for_sm90_mixed_gemm(w1_packed, "int4")
    w2_il = interleave_moe_weights_for_sm90_mixed_gemm(w2_packed, "int4")
    w1_scale_il = interleave_moe_scales_for_sm90_mixed_gemm(w1_scale, group_size)
    w2_scale_il = interleave_moe_scales_for_sm90_mixed_gemm(w2_scale, group_size)
    ones_h = torch.ones(hidden_size, device=device, dtype=torch.bfloat16)
    ones_i = torch.ones(intermediate_size, device=device, dtype=torch.bfloat16)
    ones_e = torch.ones(num_local_experts, device=device, dtype=torch.float32)
    empty = torch.empty(0, device=device, dtype=torch.bfloat16)
    return {
        "fc1_expert_weights": w1_il,
        "fc2_expert_weights": w2_il,
        "fc1_expert_scales": w1_scale_il,
        "fc2_expert_scales": w2_scale_il,
        "fc1_act_scale": ones_h,
        "fc2_act_scale": ones_i,
        "fc1_zero": empty,
        "fc2_zero": empty.clone(),
        "fc1_alpha": ones_e,
        "fc2_alpha": ones_e.clone(),
    }


def prepare_cutlass_humming_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the Humming MXFP4 x FP8 mixed-input view for SM90 CUTLASS.

    Logical MXFP4 is produced with the architecture-independent Torch
    quantizer, then rewritten and interleaved by
    :func:`preprocess_moe_weights_for_sm90_mixed_gemm_humming`.
    """
    humming_epilogue_compensation = 64.0
    w1_bf16, w2_bf16, device = _require_canonical_cutlass_bf16_weights(
        w1_bf16,
        w2_bf16,
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        name="prepare_cutlass_humming_weights",
        activation=activation,
        alignment=128,
        require_cuda=True,
        device=device,
    )

    def quantize(weight: torch.Tensor, rows: int, cols: int):
        packed, scales = _quantize_mxfp4_linear(
            weight.view(num_local_experts * rows, cols)
        )
        return (
            packed.view(num_local_experts, rows, cols // 2),
            scales.view(num_local_experts, rows, cols // 32),
        )

    activation = _normalize_activation(activation)
    gemm1_rows = _gemm1_rows(intermediate_size, activation)
    w1_packed, w1_scale = quantize(w1_bf16, gemm1_rows, hidden_size)
    w2_packed, w2_scale = quantize(w2_bf16, hidden_size, intermediate_size)
    w1_il, w1_scale_il, w1_residual = (
        preprocess_moe_weights_for_sm90_mixed_gemm_humming(w1_packed, w1_scale)
    )
    w2_il, w2_scale_il, w2_residual = (
        preprocess_moe_weights_for_sm90_mixed_gemm_humming(w2_packed, w2_scale)
    )
    reserved = torch.ones((), device=device, dtype=torch.float32)
    return {
        "fc1_expert_weights": w1_il,
        "fc2_expert_weights": w2_il,
        "fc1_expert_scales": w1_scale_il,
        "fc2_expert_scales": w2_scale_il,
        "fc1_residual_scale": (
            w1_residual * humming_epilogue_compensation
        ).contiguous(),
        "fc2_residual_scale": (
            w2_residual * humming_epilogue_compensation
        ).contiguous(),
        "fc2_act_global": reserved,
    }


def _cute_dsl_gated_weight_group_size(
    device: torch.device, swap_ab: bool = False, pair=None
) -> int:
    """Resolve the gated row layout and reject unsupported swap-AB targets.

    ``pair``: the (weight, activation) ``QuantFormat`` pair, given by the
    weight preparation and the runner: SM107 takes swap-AB for NVFP4×NVFP4
    only, so the other pairs are rejected before any weight is quantized
    (None: the layout only, no pair check)."""
    if not isinstance(swap_ab, bool):
        raise TypeError("swap_ab must be a bool")
    if not swap_ab:
        return 64
    arch = get_compute_capability(torch.device(device))
    if arch in ((10, 0), (10, 3)):
        return 16
    if arch == (10, 7):
        from .api import QuantFormat

        if pair is None or pair == (QuantFormat.NVFP4, QuantFormat.NVFP4):
            return 16
        raise ValueError(
            "CuTe DSL MoE swap_ab=True on SM107 supports NVFP4×NVFP4 only, "
            f"got {pair[0].name}×{pair[1].name}"
        )
    raise ValueError("CuTe DSL MoE swap_ab=True requires SM100, SM103 or SM107")


def _interleave_linear_and_gate(
    x: torch.Tensor, group_size: int = 64, dim: int = -1
) -> torch.Tensor:
    """Interleave the linear and gate halves of a SwiGLU gemm1 weight."""
    sizes = x.size()
    dim = dim % x.dim()
    assert sizes[dim] % (group_size * 2) == 0
    prev_sizes = sizes[:dim]
    post_sizes = sizes[dim + 1 :]
    x = x.view(*prev_sizes, 2, sizes[dim] // (group_size * 2), group_size, *post_sizes)
    x = x.transpose(dim, dim + 1).contiguous().view(*sizes)
    return x


@flashinfer_api
def interleave_cute_dsl_moe_weights(
    weight: torch.Tensor, block_scales: torch.Tensor, swap_ab: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Interleave gated FC1 weights and row-major scales for split CuTe DSL MoE.

    Inputs have shape ``[experts, 2 * intermediate_size, packed_k]`` and
    ``[experts, 2 * intermediate_size, scale_k]``, with contiguous ``[up, gate]``
    halves. ``swap_ab`` must match the execution API: False uses 64-row groups;
    True uses 16-row groups for SM100/SM103. CPU and CUDA tensors are supported.
    Use this before scale swizzling and MMA-layout conversion, once per
    checkpoint load.

    Returns tensors with the same shapes and dtypes. This only permutes rows;
    it does not requantize weights or change global/input scales. It applies to
    gated FC1 in W4A4, W4A8, W4A16 and MXFP8 modes, not FC2 or non-gated FC1.

    Parameters
    ----------
    weight : torch.Tensor
        Expert weights with contiguous ``[up, gate]`` halves.
    block_scales : torch.Tensor
        Corresponding row-major block scales on the same device as ``weight``.
    swap_ab : bool
        Use the 16-row swap-AB layout instead of the original 64-row layout.
    """
    if weight.ndim != 3 or block_scales.ndim != 3:
        raise ValueError("Expected 3D expert weights and row-major block scales")
    if weight.shape[:2] != block_scales.shape[:2]:
        raise ValueError(
            "Weights and block scales must have matching expert/row dimensions"
        )
    if weight.device != block_scales.device:
        raise ValueError("Weights and block scales must be on the same device")
    if not isinstance(swap_ab, bool):
        raise TypeError("swap_ab must be a bool")
    group_size = 16 if swap_ab else 64
    if weight.shape[1] % (2 * group_size):
        raise ValueError(f"Each up/gate half must have a multiple of {group_size} rows")
    return (
        _interleave_linear_and_gate(weight, group_size=group_size, dim=1),
        _interleave_linear_and_gate(block_scales, group_size=group_size, dim=1),
    )


def prepare_cute_dsl_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    quant: QuantConfig,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
    nvfp4_4over6: Optional[NVFP44Over6Config] = None,
    gemm1_scales_global=None,
    gemm2_scales_global=None,
    intermediate_scale_global=None,
    swap_ab: bool = False,
) -> Dict[str, Union[torch.Tensor, int]]:
    """Build the CuteDSL ``cute_dsl`` weight view.

    Gemm1 weights get the linear/gate interleave only for gated activations;
    non-gated ones (ReLU2) skip it and keep their ``[E, I, H]`` rows as-is.
    The default preserves 64-row up/gate groups. ``swap_ab=True`` selects
    16-row groups on SM100/SM103 (and on SM107 for NVFP4×NVFP4 only; other
    pairs are rejected there before anything is quantized) and must match the
    execution configuration.
    ``quant`` selects NVFP4×NVFP4, MXFP4×MXFP8, MXFP8×MXFP8, or NVFP4×BF16
    (CuTe-DSL W4A16). Starts from the same canonical bf16 expert weights as
    :func:`prepare_trtllm_fp4_weights`, so a single weight set can feed both
    backends and a shared reference.

    Parameters
    ----------
    w1_bf16, w2_bf16 : torch.Tensor
        Canonical BF16 expert weights.
    num_local_experts, hidden_size, intermediate_size : int
        Expert geometry.
    device : torch.device, optional
        Target device; defaults to ``w1_bf16.device``.
    swap_ab : bool
        Select the Blackwell activations-on-B layout; defaults to False.
    nvfp4_4over6 : NVFP44Over6Config or None
        The 4over6 recipe the runtime activation quantizer will be given.
        Selects ``fc2_input_scale`` only (``1 / (6 * e4m3_max)``, the value
        the GEMM2-input candidate search requires). The weights are quantized
        standard-NVFP4 either way. ``None`` keeps the historical
        ``fc2_input_scale = 1.0``.

    Returns
    -------
    dict
        Keys expected by ``CuteDslRunner.pack_inputs``: ``w1_weight``,
        ``w1_weight_sf``, ``w1_alpha``, ``fc2_input_scale``, ``w2_weight``,
        ``w2_weight_sf``, ``w2_alpha``. Gated views also record
        ``gated_weight_group_size`` for layout validation.
    """
    from ..cute_dsl.utils import convert_sf_to_mma_layout
    from ..fp4_quantization import fp4_quantize
    from ..quantization.fp8_quantization import mxfp8_quantize
    from .api import QuantFormat

    allowed = {
        (QuantFormat.NVFP4, QuantFormat.NVFP4),
        (QuantFormat.MXFP4, QuantFormat.MXFP8),
        (QuantFormat.MXFP8, QuantFormat.MXFP8),
        (QuantFormat.NVFP4, QuantFormat.BF16),
    }
    if quant.pair not in allowed:
        raise ValueError(f"CuTe-DSL FP4 weight preparation does not support {quant!r}")
    calibrated_scales = (
        gemm1_scales_global,
        gemm2_scales_global,
        intermediate_scale_global,
    )
    if any(scale is not None for scale in calibrated_scales) and quant.pair != (
        QuantFormat.NVFP4,
        QuantFormat.NVFP4,
    ):
        raise ValueError("Calibrated global scales are supported only for NVFP4×NVFP4.")

    nvfp4_recipe = resolve_nvfp4_4over6(nvfp4_4over6)
    if intermediate_scale_global is not None and (
        quant.per_token_scale or nvfp4_recipe is not None
    ):
        raise ValueError(
            "intermediate_scale_global requires per-tensor NVFP4 GEMM2 input "
            "quantization without a pinned nvfp4_4over6 recipe."
        )

    if device is None:
        device = w1_bf16.device
    group_size = _cute_dsl_gated_weight_group_size(device, swap_ab, quant.pair)
    # Honor the documented device target (no-op if already resident); avoids
    # mixed-device ops when canonical weights are on CPU.
    w1_bf16 = w1_bf16.to(device)
    w2_bf16 = w2_bf16.to(device)

    is_mxfp4 = quant.pair == (QuantFormat.MXFP4, QuantFormat.MXFP8)
    is_mxfp8 = quant.pair == (QuantFormat.MXFP8, QuantFormat.MXFP8)
    if (is_mxfp4 or is_mxfp8) and (hidden_size % 128 or intermediate_size % 128):
        raise ValueError(
            f"CuTe-DSL {quant.weight.name} requires hidden and intermediate sizes "
            "divisible by 128"
        )
    sf_vec_size = 32 if is_mxfp4 or is_mxfp8 else 16
    # FP4 packs two elements per byte; MXFP8 weights are one E4M3 byte each.
    elems_per_byte = 1 if is_mxfp8 else 2
    g1_gs = _resolve_nvfp4_expert_global_scales(
        gemm1_scales_global,
        num_local_experts=num_local_experts,
        device=device,
        name="gemm1_scales_global",
    )
    g2_gs = _resolve_nvfp4_expert_global_scales(
        gemm2_scales_global,
        num_local_experts=num_local_experts,
        device=device,
        name="gemm2_scales_global",
    )
    c_gs = _resolve_nvfp4_scalar_global_scale(
        intermediate_scale_global,
        device=device,
        name="intermediate_scale_global",
    )

    def quantize(flat: torch.Tensor):
        if is_mxfp8:
            return mxfp8_quantize(flat, is_sf_swizzled_layout=True)
        return fp4_quantize(
            flat,
            global_scale=gs,
            sf_vec_size=sf_vec_size,
            sf_use_ue8m0=is_mxfp4,
            is_sf_swizzled_layout=True,
        )

    gs = torch.tensor([1.0], device=device, dtype=torch.float32)

    activation = _normalize_activation(activation)
    gemm1_rows = _gemm1_rows(intermediate_size, activation)
    w1_interleaved = (
        _interleave_linear_and_gate(w1_bf16, group_size=group_size, dim=1)
        if activation.is_gated
        else w1_bf16
    )
    if gemm1_scales_global is None:
        w1_flat = w1_interleaved.view(num_local_experts * gemm1_rows, hidden_size)
        w1_q_flat, w1_sf_flat = quantize(w1_flat)
        w1_weight = w1_q_flat.view(
            num_local_experts, gemm1_rows, hidden_size // elems_per_byte
        )
    else:
        w1_q, w1_sf = [], []
        for expert in range(num_local_experts):
            q, sf = fp4_quantize(
                w1_interleaved[expert],
                global_scale=g1_gs[expert : expert + 1],
                sf_vec_size=sf_vec_size,
                sf_use_ue8m0=False,
                is_sf_swizzled_layout=True,
            )
            w1_q.append(q)
            w1_sf.append(sf)
        w1_weight = torch.stack(w1_q)
        w1_sf_flat = torch.cat([sf.reshape(-1) for sf in w1_sf])
    w1_weight_sf = convert_sf_to_mma_layout(
        w1_sf_flat,
        m=gemm1_rows,
        k=hidden_size,
        num_groups=num_local_experts,
        sf_vec_size=sf_vec_size,
    )

    if gemm2_scales_global is None:
        w2_flat = w2_bf16.view(num_local_experts * hidden_size, intermediate_size)
        w2_q_flat, w2_sf_flat = quantize(w2_flat)
        w2_weight = w2_q_flat.view(
            num_local_experts, hidden_size, intermediate_size // elems_per_byte
        )
    else:
        w2_q, w2_sf = [], []
        for expert in range(num_local_experts):
            q, sf = fp4_quantize(
                w2_bf16[expert],
                global_scale=g2_gs[expert : expert + 1],
                sf_vec_size=sf_vec_size,
                sf_use_ue8m0=False,
                is_sf_swizzled_layout=True,
            )
            w2_q.append(q)
            w2_sf.append(sf)
        w2_weight = torch.stack(w2_q)
        w2_sf_flat = torch.cat([sf.reshape(-1) for sf in w2_sf])
    w2_weight_sf = convert_sf_to_mma_layout(
        w2_sf_flat,
        m=hidden_size,
        k=intermediate_size,
        num_groups=num_local_experts,
        sf_vec_size=sf_vec_size,
    )

    view: Dict[str, Union[torch.Tensor, int]] = {
        "w1_weight": w1_weight,
        "w1_weight_sf": w1_weight_sf,
        "w1_alpha": (1.0 / g1_gs).contiguous(),
        "w2_weight": w2_weight,
        "w2_weight_sf": w2_weight_sf,
        "w2_alpha": (1.0 / (c_gs * g2_gs)).contiguous(),
    }
    if activation.is_gated:
        view["gated_weight_group_size"] = group_size
    if not (is_mxfp4 or is_mxfp8):
        if intermediate_scale_global is not None:
            # Calibrated intermediate global scale drives the GEMM2-input scale.
            view["fc2_input_scale"] = c_gs
        else:
            # A pinned recipe fixes the GEMM2-input scale to 1 / (6 * e4m3_max).
            # w2_bf16 is passed for its device only.
            view["fc2_input_scale"] = (
                gs
                if nvfp4_recipe is None
                else make_nvfp4_global_scale(
                    w2_bf16,
                    per_token_activation=True,
                    nvfp4_4over6_config=nvfp4_recipe,
                )
            )
    return view


def _quantize_b12x_expert_weights(
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize canonical expert weights in the b12x non-interleaved layout."""
    from ..cute_dsl.utils import convert_sf_to_mma_layout
    from ..fp4_quantization import fp4_quantize

    num_experts, rows, columns = weights.shape
    weight_q, weight_sf = fp4_quantize(
        weights.reshape(num_experts * rows, columns),
        global_scale=torch.ones(1, device=weights.device, dtype=torch.float32),
        sf_vec_size=16,
        is_sf_swizzled_layout=True,
    )
    weight_q = weight_q.reshape(num_experts, rows, columns // 2)
    weight_sf = convert_sf_to_mma_layout(
        weight_sf,
        m=rows,
        k=columns,
        num_groups=num_experts,
        sf_vec_size=16,
    )
    return weight_q, weight_sf


def prepare_b12x_nvfp4_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation: str = "silu",
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the SM12x NVFP4 ``b12x_nvfp4`` weight view.

    Both gemms are NVFP4 block-quantized in the b12x non-interleaved layout.
    ``B12xMoEWrapper`` handles ragged padding and kernel weight-view caching.

    Parameters
    ----------
    w1_bf16 : Tensor
        Up+gate expert weights ``[E, 2*I, H]`` stored as ``[up, gate]``, or
        ReLU2 weights ``[E, I, H]``.
    w2_bf16 : Tensor
        Down-projection expert weights ``[E, H, I]``.
    num_local_experts, hidden_size, intermediate_size : int
        Expert geometry.
    activation : str
        Kernel activation name: ``"silu"``, ``"gelu_tanh"``, or ``"relu2"``.
    device : torch.device, optional
        Target device; defaults to ``w1_bf16.device``.

    Returns
    -------
    dict
        Keys expected by ``B12xNvfp4Runner.pack_inputs``: ``w1_weight``,
        ``w1_weight_sf``, ``w1_alpha``, ``fc2_input_scale``, ``w2_weight``,
        ``w2_weight_sf``, ``w2_alpha``.
    """
    from .cute_dsl.blackwell_sm12x.moe_activation import is_gated_activation

    supported_activations = {"silu", "gelu_tanh", "relu2"}
    if activation not in supported_activations:
        raise ValueError(
            f"unsupported b12x NVFP4 activation {activation!r}; expected one of "
            f"{sorted(supported_activations)}."
        )

    if device is None:
        device = w1_bf16.device
    device = torch.device(device)
    w1_bf16 = w1_bf16.to(device)
    w2_bf16 = w2_bf16.to(device)
    if w1_bf16.dtype != torch.bfloat16 or w2_bf16.dtype != torch.bfloat16:
        raise TypeError("b12x canonical weights must use torch.bfloat16.")

    is_gated = is_gated_activation(activation)
    w1_rows = intermediate_size * (2 if is_gated else 1)
    expected_w1 = (num_local_experts, w1_rows, hidden_size)
    expected_w2 = (num_local_experts, hidden_size, intermediate_size)
    if tuple(w1_bf16.shape) != expected_w1:
        raise ValueError(
            f"expected w1_bf16 shape {expected_w1}, got {tuple(w1_bf16.shape)}"
        )
    if tuple(w2_bf16.shape) != expected_w2:
        raise ValueError(
            f"expected w2_bf16 shape {expected_w2}, got {tuple(w2_bf16.shape)}"
        )
    if hidden_size % 16 != 0 or intermediate_size % 16 != 0:
        raise ValueError("b12x NVFP4 dimensions must be multiples of 16.")

    w1_alpha = torch.ones(num_local_experts, device=device, dtype=torch.float32)
    w2_alpha = torch.ones(num_local_experts, device=device, dtype=torch.float32)
    fc2_input_scale = torch.ones(1, device=device, dtype=torch.float32)
    w1_weight, w1_weight_sf = _quantize_b12x_expert_weights(w1_bf16)
    w2_weight, w2_weight_sf = _quantize_b12x_expert_weights(w2_bf16)

    return {
        "w1_weight": w1_weight,
        "w1_weight_sf": w1_weight_sf,
        "w1_alpha": w1_alpha,
        "fc2_input_scale": fc2_input_scale.contiguous(),
        "w2_weight": w2_weight,
        "w2_weight_sf": w2_weight_sf,
        "w2_alpha": w2_alpha,
    }


def prepare_specialized_w4a16_weights(
    w1_fp4: torch.Tensor,
    w1_blockscale: torch.Tensor,
    w1_global_scale: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_blockscale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    *,
    activation: str,
    source_format: str = "modelopt",
) -> Dict[str, Union[torch.Tensor, str]]:
    """Build the SM120 ``specialized_w4a16`` weight view.

    The specialized module's documented contract: ROW-MAJOR group-16 block
    scales at the exact unpadded geometry (``w1_weight_sf`` is
    ``[E, I, H/16]``, ``w2_weight_sf`` is ``[E, H, I/16]``), fixed to
    E=128, top_k=6, H=2688, I=1856, non-gated ReLU^2. This is NOT the stock
    b12x layout — the stock path stores scales in 128-row-padded swizzled
    form (``[E, 1920, 168]`` for w1 at this geometry) — so the two views are
    not interchangeable and neither runner aliases the other's.

    No conversion is performed: checkpoint tensors already in the row-major
    group-16 layout are validated and returned (the per-expert global scales
    are normalized to FP32 alphas, with the ``compressed_tensors``
    reciprocal convention applied). A layout mismatch raises here, at
    preparation time, instead of at the first forward. Deliberately
    independent of the stock CuTe-DSL machinery: the specialized backend
    needs neither that package nor the swizzled scale cache.

    Register the result with
    ``MoEWeightPack.prepare_for("specialized_w4a16", ...)``.
    """
    from .specialized_moe_nvfp4_w4a16_sm120 import _C

    E = int(_C["num_experts"])
    H = int(_C["hidden_size"])
    I = int(_C["intermediate_size"])
    if activation != _C["activation"]:
        raise ValueError(
            f"the specialized W4A16 kernels serve only "
            f"activation={_C['activation']!r}; got {activation!r}"
        )
    source_format = source_format.lower()
    if source_format not in ("modelopt", "compressed_tensors"):
        raise ValueError(
            "the specialized W4A16 view takes source_format 'modelopt' or "
            f"'compressed_tensors', got {source_format!r}"
        )

    def _source_global_scale(global_scale, *, source_format):
        # Same convention as the stock path: compressed_tensors stores the
        # reciprocal of the modelopt per-expert alpha.
        if source_format == "compressed_tensors":
            return (1.0 / global_scale).to(torch.float32).contiguous()
        return global_scale.contiguous()

    def _checked(name, t, shape, dtype):
        if not isinstance(t, torch.Tensor) or t.dtype != dtype:
            raise TypeError(f"{name} must be a {dtype} tensor")
        if tuple(t.shape) != shape:
            raise ValueError(
                f"{name} must have the specialized row-major shape "
                f"{shape} (unpadded group-16 layout; the swizzled "
                f"128-row-padded b12x storage is a different view), got "
                f"{tuple(t.shape)}"
            )
        return t.contiguous()

    w1_alpha = _source_global_scale(w1_global_scale, source_format=source_format)
    w2_alpha = _source_global_scale(w2_global_scale, source_format=source_format)
    if tuple(w1_alpha.shape) != (E,) or tuple(w2_alpha.shape) != (E,):
        raise ValueError(
            f"global scales must be per-expert [{E}] tensors, got "
            f"{tuple(w1_alpha.shape)} / {tuple(w2_alpha.shape)}"
        )
    return {
        "w1_weight": _checked("w1_fp4", w1_fp4, (E, I, H // 2), torch.uint8),
        "w1_weight_sf": _checked(
            "w1_blockscale", w1_blockscale, (E, I, H // 16), torch.float8_e4m3fn
        ),
        "w1_alpha": w1_alpha.to(torch.float32).contiguous(),
        "w2_weight": _checked("w2_fp4", w2_fp4, (E, H, I // 2), torch.uint8),
        "w2_weight_sf": _checked(
            "w2_blockscale", w2_blockscale, (E, H, I // 16), torch.float8_e4m3fn
        ),
        "w2_alpha": w2_alpha.to(torch.float32).contiguous(),
        "scale_layout": "rowmajor_group16",
    }


def prepare_b12x_w4a16_weights(
    w1_fp4: torch.Tensor,
    w1_blockscale: torch.Tensor,
    w1_global_scale: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_blockscale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    *,
    activation: str,
    source_format: str = "modelopt",
) -> Dict[str, torch.Tensor]:
    """Build the SM12x W4A16 ``b12x_w4a16`` weight view.

    The existing b12x packed-weight cache is populated for bf16 activations.
    Returned tensors retain the ``B12xMoEWrapper.run`` input layout.

    Parameters
    ----------
    w1_fp4, w2_fp4 : Tensor
        Packed checkpoint expert weights.
    w1_blockscale, w2_blockscale : Tensor
        Per-block checkpoint scales.
    w1_global_scale, w2_global_scale : Tensor
        Per-expert checkpoint scales.
    activation : str
        Kernel activation name: ``"silu"`` or ``"relu2"``.
    source_format : str
        Checkpoint scale convention: ``"modelopt"`` or
        ``"compressed_tensors"``.

    Returns
    -------
    dict
        Keys expected by ``B12xMoEWrapper.run``: ``w1_weight``,
        ``w1_weight_sf``, ``w1_alpha``, ``w2_weight``, ``w2_weight_sf``,
        ``w2_alpha``.
    """
    from .cute_dsl.blackwell_sm12x.moe_dispatch import (
        _get_w4a16_packed_weights,
    )
    from .cute_dsl.blackwell_sm12x.moe_w4a16_prepare import (
        _normalize_source_format,
        _source_global_scale,
    )

    source_format = _normalize_source_format(source_format)
    w1_global_scale = _source_global_scale(w1_global_scale, source_format=source_format)
    w2_global_scale = _source_global_scale(w2_global_scale, source_format=source_format)
    _get_w4a16_packed_weights(
        w1_weight=w1_fp4,
        w1_weight_sf=w1_blockscale,
        w1_alpha=w1_global_scale,
        w2_weight=w2_fp4,
        w2_weight_sf=w2_blockscale,
        w2_alpha=w2_global_scale,
        activation=activation,
        params_dtype=torch.bfloat16,
        source_format="modelopt",
    )
    return {
        "w1_weight": w1_fp4,
        "w1_weight_sf": w1_blockscale,
        "w1_alpha": w1_global_scale,
        "w2_weight": w2_fp4,
        "w2_weight_sf": w2_blockscale,
        "w2_alpha": w2_global_scale,
    }


# On SM8x W4A16 MoE runs on packed weights (csrc/w4a16_moe_sm80.cu), kept in views. A tile
# covers one expert, 128 output columns and 128 K: 8192 B of E2M1 codes in MMA fragment order, then
# 1024 B of U5 block scale bytes; a K tail of at most 64 takes a 5120 B tile.
# (m0, e0, e1, sign) bit positions per output register in a 16-bit half (hi half = +16).
_W4A16_CODE_BITS = ((0, 1, 2, 9), (3, 4, 5, 12), (6, 7, 8, 15), (13, 10, 11, 14))

# On SM8x the SM80 W4A16 kernels' (csrc/w4a16_moe_sm80.cu) tactics: row tile, GEMM1 and GEMM2
# variant. Variants: 0 the row tile's own; at row tile 64, 1 GEMM1 at 2 stages (GEMM2 as 0), 2 GEMM2
# at 2 stages, 3 GEMM1 and 4 GEMM2 over two 128-column weight tiles per CTA, 5 GEMM2 as 4 with
# vector scale loads; at row tile 96, 6 and 7 the 2-stage paths, 7 with 12 row parts. Untuned: row
# tile 64.
W4A16_SM80_TACTICS = (
    (8, 0, 0), (16, 0, 0), (32, 0, 0), (64, 0, 0), (96, 0, 0), (64, 1, 1), (64, 1, 2),
    (64, 3, 2), (64, 3, 4), (64, 1, 4), (64, 3, 5), (64, 1, 5), (96, 6, 6), (96, 7, 7),
)  # fmt: skip


# Wide block scales (prepare_sm80_mxfp4_weights) end each expert's packed weights in this many bytes
# the kernels never read: the size tells the scale encodings apart, as the kernels' module differs.
# A multiple of 128 keeps every expert's weights on the 128 B lines the GEMMs' cp.async read
# (a 16 B shift costs them 3 to 7 %).
_SM80_WIDE_SCALE_PAD = 128


def _w4a16_sm80_geometry(
    n: int, k: int, gated: bool, wide: bool = False
) -> Tuple[int, int, bool, int]:
    """Packed columns, K steps of 128, whether the last is a 5120 B tile, an expert's bytes."""
    cols = 2 * round_up(n // 2, 64) if gated else round_up(n, 128)
    steps = (k + 127) // 128
    half = k % 128 != 0 and k - 128 * (steps - 1) <= 64
    size = cols // 128 * ((steps - 1) * 9216 + (5120 if half else 9216))
    return cols, steps, half, size + _SM80_WIDE_SCALE_PAD * wide


def _sm80_wide_scales(w1: torch.Tensor, rows: int, hidden: int, gated: bool) -> bool:
    """Whether FC1's packed weights ``w1`` [E, bytes] hold wide block scales: a tensor of any other
    rank is left to the callers' shape checks."""
    return (
        w1.ndim == 2
        and w1.shape[-1] == _w4a16_sm80_geometry(rows, hidden, gated, True)[3]
    )


def _sm80_pack_weights(
    w: torch.Tensor,
    scale: torch.Tensor,
    gated: bool,
    u5: bool = False,
    wide: bool = False,
) -> torch.Tensor:
    """Packed NVFP4 [E, N, K / 2] (low nibble = even K; gated: up rows, then gate rows) and its
    linear E4M3 block scales [E, N, K / 16] (or with ``u5`` their U5 bytes, 0 a zero block) as
    packed weights [E, columns / 128 x K steps x tile]: codes [half 2][warp 8][lane 32][4 words],
    3 + 1 bits each; scales [warp 8][g 8][16 B] U5 bytes, byte 4 j2 + 2 hi + jl; padding zero.
    ``wide`` (with ``u5``): the scale bytes are BF16 exponents, see ``_mxfp4_scales_to_u5``."""
    if wide and not u5:
        raise ValueError("Wide block scales are U5 bytes: pass u5=True.")
    w = w.view(torch.uint8)
    num_experts, n, half_k = w.shape
    k, dev = 2 * half_k, w.device
    sf, rows_from = scale.view(torch.uint8), None
    if gated:  # to 64 up rows, then 64 gate rows, alternating
        rows_from = (
            torch.arange(n, device=dev).view(2, -1, 64).transpose(0, 1).flatten()
        )
    cols, steps, half, size = _w4a16_sm80_geometry(n, k, gated, wide)
    chunks, kf = cols // 128, 128 * steps
    # Up to two int32 copies of an expert's padded codes live at once: cp and x.
    chunk = max(1, (1 << 30) // (2 * 4 * cols * kf))
    r = torch.arange(n, device=dev)
    # Packed column of each weight row (gated: stored rows alternate 64 up and 64 gate rows, and
    # each warp's 16 packed columns take 8 gate rows, then the matching 8 up rows).
    col = r.view(-1, 8, 2, 8).flip(2).transpose(1, 2).flatten() if gated else r
    # U5 byte of each E4M3 magnitude byte s (0..127): f(5) m(3), f = floor(log2 s) + 22. 0 -> 0 (the
    # block's codes are zeroed), 0x7F (NaN) -> 0xFF (BF16 NaN). The kernels decode U5 u as the BF16
    # bits 0x7000 | u << 4, s x 2^119. Built on the device, so CUDA graphs can capture it.
    b = torch.arange(128, dtype=torch.uint8, device=dev)
    # s = mant x 2^exp, mant >= 0.5
    mant, exp = torch.frexp(b.view(torch.float8_e4m3fn).float())
    enc = (exp + 21) << 3 | ((mant * 2 - 1) * 8).int()
    u5_table = torch.where(b == 0, 0, torch.where(b == 127, 0xFF, enc))
    body = size - _SM80_WIDE_SCALE_PAD * wide
    out = torch.empty(num_experts, size, dtype=torch.uint8, device=dev)
    out[:, body:] = 0
    for e0 in range(0, num_experts, chunk):
        q, sb = w[e0 : e0 + chunk, :, : k // 2], sf[e0 : e0 + chunk, :, : k // 16]
        if rows_from is not None:
            q, sb = q[:, rows_from], sb[:, rows_from]
        sb = sb.to(torch.int32)
        m = q.shape[0]
        codes = torch.stack((q & 0xF, q >> 4), dim=-1).view(m, n, k).to(torch.int32)
        mag = sb if u5 else sb & 0x7F
        # The scale's sign moves into the codes; a zero scale zeroes the magnitudes, keeping signs.
        if not u5:
            codes = codes ^ ((sb >> 7) << 3).repeat_interleave(16, dim=-1)
        codes = torch.where((mag == 0).repeat_interleave(16, dim=-1), codes & 8, codes)
        cp = torch.zeros(m, cols, kf, dtype=torch.int32, device=dev)
        cp[:, col, :k] = codes
        mp = torch.zeros(m, cols, kf // 16, dtype=torch.int32, device=dev)
        mp[:, col, : k // 16] = mag
        del codes, sb, mag
        # (m, C, S, Jhi, W, g, t, Jlo, kh, hi, kl); i = 4 kh + 2 hi + kl -> reg i >> 1, half i & 1
        x = cp.view(m, chunks, 8, 2, 8, steps, 2, 4, 2, 4, 2)
        x = x.permute(0, 1, 5, 6, 2, 4, 9, 7, 8, 3, 10).contiguous()
        x = x.view(m, chunks, steps, 2048, 8)
        word = torch.zeros(m, chunks, steps, 2048, dtype=torch.int32, device=dev)
        for i in range(8):
            v, sh = x[..., i], 16 * (i & 1)
            for bit, pos in enumerate(_W4A16_CODE_BITS[i >> 1]):
                word |= ((v >> bit) & 1) << (pos + sh)
        del x, cp
        # (m, C, W, hi, g, S, Jhi, Jlo) -> (m, C, S, W, g, Jhi, hi, Jlo)
        ub = (mp if u5 else u5_table[mp]).view(m, chunks, 8, 2, 8, steps, 4, 2)
        sbytes = ub.permute(0, 1, 5, 2, 4, 6, 3, 7).contiguous().to(torch.uint8)
        rec = torch.cat([word.view(torch.uint8), sbytes.flatten(3)], dim=-1)
        if half:
            tail = torch.cat([rec[:, :, -1, :4096], rec[:, :, -1, 8192:]], dim=-1)
            rec = torch.cat([rec[:, :, :-1].reshape(m, chunks, -1), tail], dim=-1)
        out[e0 : e0 + m, :body] = rec.reshape(m, -1)
        del mp, word, ub, sbytes, rec
    return out


@flashinfer_api
def prepare_sm80_nvfp4_weights(
    w1_fp4: torch.Tensor,
    w1_block_scale: torch.Tensor,
    w1_global_scale: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_block_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation_type: ActivationType = ActivationType.Swiglu,
    source_format: str = "modelopt",
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the packed-weight view of the SM8x NVFP4 runners from checkpoint NVFP4 weights.

    Takes packed E2M1 ``w1_fp4 [E, rows, H / 2]`` (``rows`` ``2 * I`` in ``[up, gate]`` order
    for a gated activation, else ``I``) and ``w2_fp4 [E, H, I / 2]``, their linear E4M3 block
    scales (16-element K groups) and per-expert FP32 global scales. ``w1``/``w2`` of the view
    are uint8 packed weights (codes and block scales together, see ``csrc/w4a16_moe_sm80.cu``), so
    the checkpoint tensors can be freed once it is built.

    Parameters
    ----------
    w1_fp4, w2_fp4 : torch.Tensor
        Packed E2M1 FC1 and FC2 weights, uint8.
    w1_block_scale, w2_block_scale : torch.Tensor
        Their linear float8_e4m3fn block scales.
    w1_global_scale, w2_global_scale : torch.Tensor
        Per-expert FP32 global scales ``[E]``.
    num_local_experts, hidden_size, intermediate_size : int
        ``E``, ``H`` and ``I``.
    activation_type : ActivationType
        A gated activation (``[up, gate]`` FC1 rows) or a plain one.
    source_format : str
        ``"modelopt"``, or ``"compressed_tensors"``, whose global scales are inverted.
    device : Optional[torch.device]
        Device of the packed weights, by default that of ``w1_fp4``.

    Returns
    -------
    Dict[str, torch.Tensor]
        ``w1`` and ``w2`` packed weights with ``w1_global_scale`` and ``w2_global_scale``.
    """
    activation_type = ActivationType(activation_type)
    gated = activation_type.is_gated
    if activation_type == ActivationType.InvalidType:
        raise ValueError(f"unsupported SM80 NVFP4 activation {activation_type!r}.")
    if hidden_size % 16 or intermediate_size % (64 if gated else 16):
        raise ValueError(
            "SM80 NVFP4 requires hidden_size % 16 == 0 and intermediate_size % 64 == 0 "
            "(16 not gated)."
        )
    experts, rows = num_local_experts, intermediate_size * (2 if gated else 1)
    for name, t, dtype, shape in (
        ("w1_fp4", w1_fp4, torch.uint8, (experts, rows, hidden_size // 2)),
        ("w1_block_scale", w1_block_scale, torch.float8_e4m3fn, (experts, rows, hidden_size // 16)),
        ("w1_global_scale", w1_global_scale, torch.float32, (experts,)),
        ("w2_fp4", w2_fp4, torch.uint8, (experts, hidden_size, intermediate_size // 2)),
        ("w2_block_scale", w2_block_scale, torch.float8_e4m3fn, (experts, hidden_size, intermediate_size // 16)),
        ("w2_global_scale", w2_global_scale, torch.float32, (experts,)),
    ):  # fmt: skip
        check_shape_dtype_device(t, shape, dtype, None, name)
    source = source_format.lower().replace("-", "_")
    if source not in ("modelopt", "modelopt_nvfp4", "compressed_tensors"):
        raise ValueError(
            f"source_format must be 'modelopt' or 'compressed_tensors', got {source_format!r}."
        )
    if source == "compressed_tensors":
        w1_global_scale, w2_global_scale = 1.0 / w1_global_scale, 1.0 / w2_global_scale
    device = torch.device(device if device is not None else w1_fp4.device)
    return {
        "w1": _sm80_pack_weights(w1_fp4.to(device), w1_block_scale.to(device), gated),
        "w1_global_scale": w1_global_scale.to(device).contiguous(),
        "w2": _sm80_pack_weights(w2_fp4.to(device), w2_block_scale.to(device), False),
        "w2_global_scale": w2_global_scale.to(device).contiguous(),
    }


# The U5 codes of a nonzero block scale (0 is a zero block): the code of an expert's (row half's)
# largest one, the lowest, and the code's shift into the byte. Narrow: the 5-bit f (30 binades,
# byte f << 3). Wide: the BF16 exponent (127 binades, the byte itself; codes below 128 would leave
# the BF16 normal range).
_MXFP4_U5_CODES = {False: (30, 1, 3), True: (254, 128, 0)}


def _mxfp4_scale_groups(
    w: torch.Tensor, scale: torch.Tensor, halves: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """E8M0 bytes of ``scale`` [E, N, K / 32] by (expert, row half) [E, halves, N K / 32 / halves],
    their nonzero blocks (of MXFP4 ``w`` [E, N, K / 2]), and each group's largest and lowest
    nonzero byte (-1, 255: none)."""
    b = scale.view(torch.uint8).to(torch.int32)
    e, n, kb = b.shape
    nonzero = (w.view(torch.uint8) & 0x77).view(e, n, kb, 16).amax(-1).bool()
    if (b == 255).any():
        raise ValueError("SM80 MXFP4: E8M0 byte 255 (NaN) in the weight scales.")
    grouped = b.reshape(e, halves, -1)  # a strided (e.g. transposed) scale copies here
    nz = nonzero.view(e, halves, -1)
    top = torch.where(nz, grouped, -1).amax(-1)
    low = torch.where(nz, grouped, 255).amin(-1)
    return grouped, nz, top, low


def _mxfp4_groups_fit(top: torch.Tensor, low: torch.Tensor, wide: bool) -> torch.Tensor:
    """Which groups' nonzero scales (largest ``top``, lowest ``low``) the encoding holds."""
    top_code, low_code, _ = _MXFP4_U5_CODES[wide]
    return (top < 0) | (top - low <= top_code - low_code)


def _mxfp4_scales_fit(
    w: torch.Tensor, scale: torch.Tensor, halves: int, wide: bool
) -> bool:
    """Whether every expert's (``halves`` row halves') nonzero block scales fit the encoding."""
    _, _, top, low = _mxfp4_scale_groups(w, scale, halves)
    return bool(_mxfp4_groups_fit(top, low, wide).all())


def _mxfp4_scales_to_u5(
    w: torch.Tensor, scale: torch.Tensor, halves: int, wide: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """U5 bytes [E, N, K / 16] of MXFP4 ``w`` [E, N, K / 2] under E8M0 ``scale`` [E, N, K / 32],
    and the FP32 alphas [E, halves] that restore them: in each expert's row half (``halves``
    of N) the largest nonzero block, E8M0 byte top, gets the U5 code ``top_code`` and a block of
    byte b the code b - top + top_code, 2^(top - 135) going to the alpha (``_MXFP4_U5_CODES``).
    Scales beyond the encoding's binades raise."""
    top_code, low_code, shift = _MXFP4_U5_CODES[wide]
    grouped, nz, top, low = _mxfp4_scale_groups(w, scale, halves)
    fits = _mxfp4_groups_fit(top, low, wide)
    if not fits.all():
        bad = torch.nonzero(~fits)[0].tolist()
        binades = top_code - low_code + 1
        raise ValueError(
            f"SM80 MXFP4: expert {bad[0]} spans more than {binades} binades of nonzero block "
            f"scales; the packed weights hold {binades} per expert (and gated half)."
        )
    base = torch.where(top >= 0, top - top_code, 135 - top_code)  # code = b - base
    e, n, kb = scale.shape
    code = grouped - base.unsqueeze(-1)
    u5 = torch.where(nz, code << shift, 0).view(e, n, kb).repeat_interleave(2, dim=-1)
    return u5.to(torch.uint8), torch.exp2((base + top_code - 135).float())


def _mxfp4_expert_scales(
    w: torch.Tensor, scale: torch.Tensor, gated: bool, wide: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``_mxfp4_scales_to_u5`` with one alpha per expert, else (``gated``, the halves apart) per
    row half."""
    halves = 2 if gated and not _mxfp4_scales_fit(w, scale, 1, wide) else 1
    u5, alpha = _mxfp4_scales_to_u5(w, scale, halves, wide)
    if halves == 1:
        return u5, alpha
    # An all-zero half's packed weights are zeros under any alpha: it takes the other's
    nz = (w.view(torch.uint8) & 0x77).view(w.shape[0], 2, -1).amax(-1).bool()
    return u5, torch.where(nz, alpha, alpha.flip(-1))


@flashinfer_api
def prepare_sm80_mxfp4_weights(
    w1_fp4: torch.Tensor,
    w1_block_scale: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_block_scale: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation_type: ActivationType = ActivationType.Swiglu,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the packed-weight view of the SM8x MXFP4 runners from checkpoint MXFP4 weights.

    Takes packed E2M1 ``w1_fp4 [E, rows, H / 2]`` (``rows`` ``2 * I`` in ``[up, gate]`` order
    for a gated activation, else ``I``) and ``w2_fp4 [E, H, I / 2]`` with their linear E8M0 block
    scales (uint8, 32-element K groups). The packed weights hold 30 binades of block scales per
    expert, the expert's power of two going to the FP32 ``w1_global_scale`` ([E], or [E, 2] up then
    gate when a gated expert's halves need their own) and ``w2_global_scale`` [E] that scale the
    GEMMs as NVFP4's global scales do. All-zero blocks hold no scale. BF16 activations restore all
    30 binades exactly; FP16 ones restore the top 24 exactly and round blocks further below to
    FP16 subnormals. If an expert (or gated half) spans more, both weights are stored with the
    block scales as BF16 exponents instead: 127 binades per expert (and gated half), exact for
    BF16 activations, the same alphas, 128 more bytes per expert, and a BF16-only kernel module
    (selected by the packed weights' size; FP16 activations raise). More than 127 raises.

    Parameters
    ----------
    w1_fp4, w2_fp4 : torch.Tensor
        Packed E2M1 FC1 and FC2 weights, uint8.
    w1_block_scale, w2_block_scale : torch.Tensor
        Their linear E8M0 block scales, uint8.
    num_local_experts, hidden_size, intermediate_size : int
        ``E``, ``H`` and ``I``.
    activation_type : ActivationType
        A gated activation (``[up, gate]`` FC1 rows) or a plain one.
    device : Optional[torch.device]
        Device of the packed weights, by default that of ``w1_fp4``.

    Returns
    -------
    Dict[str, torch.Tensor]
        ``w1`` and ``w2`` packed weights with ``w1_global_scale`` and ``w2_global_scale``.
    """
    activation_type = ActivationType(activation_type)
    gated = activation_type.is_gated
    if activation_type == ActivationType.InvalidType:
        raise ValueError(f"unsupported SM80 MXFP4 activation {activation_type!r}.")
    if hidden_size % 32 or intermediate_size % (64 if gated else 32):
        raise ValueError(
            "SM80 MXFP4 requires hidden_size % 32 == 0 and intermediate_size % 64 == 0 "
            "(32 not gated)."
        )
    experts, rows = num_local_experts, intermediate_size * (2 if gated else 1)
    for name, t, shape in (
        ("w1_fp4", w1_fp4, (experts, rows, hidden_size // 2)),
        ("w1_block_scale", w1_block_scale, (experts, rows, hidden_size // 32)),
        ("w2_fp4", w2_fp4, (experts, hidden_size, intermediate_size // 2)),
        ("w2_block_scale", w2_block_scale, (experts, hidden_size, intermediate_size // 32)),
    ):  # fmt: skip
        if t.element_size() != 1 or t.dtype == torch.bool or tuple(t.shape) != shape:
            raise ValueError(  # their bytes, as uint8 or a byte type
                f"{name} must be uint8 {shape}, got {t.dtype} {tuple(t.shape)}."
            )
    device = torch.device(device if device is not None else w1_fp4.device)
    w1, s1, w2, s2 = (
        t.to(device) for t in (w1_fp4, w1_block_scale, w2_fp4, w2_block_scale)
    )
    # The narrow encoding while every expert (gated: row half) fits its 30 binades, else the
    # BF16 exponent in both GEMMs' weights
    wide = not (
        _mxfp4_scales_fit(w1, s1, 1 + gated, False)
        and _mxfp4_scales_fit(w2, s2, 1, False)
    )
    u1, a1 = _mxfp4_expert_scales(w1, s1, gated, wide)
    u2, a2 = _mxfp4_expert_scales(w2, s2, False, wide)
    return {
        "w1": _sm80_pack_weights(w1, u1, gated, u5=True, wide=wide),
        "w1_global_scale": a1.view(experts, -1).squeeze(-1).contiguous(),
        "w2": _sm80_pack_weights(w2, u2, False, u5=True, wide=wide),
        "w2_global_scale": a2.view(experts).contiguous(),
    }


def _checked_cudnn_grouped_gemm_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    name: str,
    activation=None,
    device: Optional[torch.device] = None,
    alignment: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Validate canonical BF16 expert weights (``w1 [E, 2*I | I, H]`` in
    ``[up, gate]`` order, ``w2 [E, H, I]``) and return them on ``device``; each
    aliases its input when it is already contiguous there.
    """
    if w1_bf16.ndim != 3 or w2_bf16.ndim != 3:
        raise ValueError(
            f"{name} expects 3D (num_experts, n, k) weights, got "
            f"w1.ndim={w1_bf16.ndim}, w2.ndim={w2_bf16.ndim}."
        )
    w1, w2, device = _require_canonical_cutlass_bf16_weights(
        w1_bf16,
        w2_bf16,
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        name=name,
        activation=activation,
        alignment=alignment if alignment > 1 else None,
        device=device,
    )
    return w1, w2


def prepare_cudnn_grouped_gemm_bf16_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the weight view consumed by ``CudnnGroupedGemmBf16Runner``.

    Returns ``{"fc1_expert_weights", "fc2_expert_weights"}``: the two
    ``grouped_mm_bf16`` operands, contiguous BF16 on ``device`` (each aliases its
    input when it already is). GEMM1 computes
    ``permuted_tokens @ fc1_expert_weights[e].T`` and GEMM2 computes
    ``intermediate @ fc2_expert_weights[e].T``. Gated ``fc1_expert_weights`` rows
    keep the canonical ``[up, gate]`` order.
    """
    w1, w2 = _checked_cudnn_grouped_gemm_weights(
        w1_bf16,
        w2_bf16,
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        name="prepare_cudnn_grouped_gemm_bf16_weights",
        activation=activation,
        device=device,
    )
    return {"fc1_expert_weights": w1, "fc2_expert_weights": w2}


def prepare_cudnn_grouped_gemm_fp8_per_tensor_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    hidden_states_scale_global: Union[float, torch.Tensor],
    intermediate_scale_global: Union[float, torch.Tensor],
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the weight view consumed by ``CudnnGroupedGemmFp8PerTensorRunner``.

    Each expert is quantized with one E4M3 multiplier; the static calibration
    multipliers are folded into
    ``fc1_dequant_scale = fc1_dequant / hidden_states_scale_global``,
    ``fc2_act_quant_scale = intermediate_scale_global`` and
    ``fc2_dequant_scale = fc2_dequant / intermediate_scale_global``. The
    unfolded values stay in the view as calibration metadata. Gated
    ``fc1_expert_weights`` rows keep the canonical ``[up, gate]`` order.
    """
    w1, w2 = _checked_cudnn_grouped_gemm_weights(
        w1_bf16,
        w2_bf16,
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        name="prepare_cudnn_grouped_gemm_fp8_per_tensor_weights",
        activation=activation,
        device=device,
    )
    w1_q, w1_mult = _quantize_fp8_per_expert(w1)
    w2_q, w2_mult = _quantize_fp8_per_expert(w2)
    act_scale = _fp8_per_tensor_scale(
        hidden_states_scale_global, name="hidden_states_scale_global", device=w1.device
    )
    inter_scale = _fp8_per_tensor_scale(
        intermediate_scale_global, name="intermediate_scale_global", device=w1.device
    )
    fc1_dequant = (1.0 / w1_mult).contiguous()
    fc2_dequant = (1.0 / w2_mult).contiguous()
    return {
        "fc1_expert_weights": w1_q,
        "fc2_expert_weights": w2_q,
        "fc1_dequant_scale": (fc1_dequant / act_scale).contiguous(),
        "fc2_act_quant_scale": inter_scale.clone(),
        "fc2_dequant_scale": (fc2_dequant / inter_scale).contiguous(),
        # Calibration metadata; the runner ignores these keys.
        "fc1_dequant": fc1_dequant,
        "fc2_dequant": fc2_dequant,
        "hidden_states_scale_global": act_scale.clone(),
        "intermediate_scale_global": inter_scale.clone(),
    }


def _quantize_mxfp8_rows(values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """MXFP8-quantize ``[rows, k]`` BF16 rows for the cuDNN block-scaled grouped GEMMs.

    Returns E4M3 values and the UE8M0 block scales as ``uint8 [rows, k // 32]``
    in cuDNN's swizzled 128x4 layout; ``rows`` and ``k`` must be multiples of
    128 so the scales fill whole tiles.
    """
    from ..quantization.fp8_quantization import mxfp8_quantize

    _require_swizzled_scale_tiles(values, "_quantize_mxfp8_rows")
    q, sf = mxfp8_quantize(values, is_sf_swizzled_layout=True, alignment=32)
    return q, sf.view(torch.uint8).reshape(values.shape[0], values.shape[1] // 32)


def _quantize_mxfp8_per_expert(
    weight: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """MXFP8-quantize ``[E, n, k]`` BF16 expert weights.

    :func:`_quantize_mxfp8_rows` runs on the flattened ``[E * n, k]`` tensor;
    with ``n`` and ``k`` multiples of 128, whole 128-row scale tiles keep each
    expert's swizzled scales contiguous, so the result equals quantizing every
    expert on its own. Returns E4M3 ``[E, n, k]`` and ``uint8 [E, n, k // 32]``.
    """
    num_experts, rows, k = weight.shape
    quantized, scale = _quantize_mxfp8_rows(weight.reshape(num_experts * rows, k))
    return (
        quantized.reshape(num_experts, rows, k),
        scale.reshape(num_experts, rows, k // 32),
    )


def prepare_cudnn_grouped_gemm_mxfp8_activations(
    hidden_states_bf16: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[M, H]`` BF16 activations into the MXFP8 activation pack.

    Returns E4M3 ``[M, H]`` values and token-major ``uint8 [M, H // 32]`` UE8M0
    block scales, the unified API's MXFP8 activation encoding. ``H`` must be a
    multiple of 128, the row tile of the cuDNN block-scaled grouped GEMM.
    """
    if hidden_states_bf16.dtype is not torch.bfloat16 or hidden_states_bf16.ndim != 2:
        raise ValueError(
            "prepare_cudnn_grouped_gemm_mxfp8_activations expects a 2D BF16 tensor, "
            f"got shape={tuple(hidden_states_bf16.shape)}, "
            f"dtype={hidden_states_bf16.dtype}."
        )
    if hidden_states_bf16.shape[1] % 128:
        raise ValueError(
            "cuDNN MXFP8 activations require hidden_size divisible by 128, got "
            f"{hidden_states_bf16.shape[1]}."
        )
    from .api import QuantConfig, QuantFormat

    return prepare_trtllm_fp8_block_activations(
        hidden_states_bf16,
        quant=QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8),
    )


def prepare_cudnn_grouped_gemm_mxfp8_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the weight view consumed by ``CudnnGroupedGemmMxfp8Runner``.

    Each expert is quantized to MXFP8 (E4M3 values, UE8M0 scales per 32-wide
    block). Returns the ``grouped_mm_mxfp8`` operands ``fc1_expert_weights``
    / ``fc2_expert_weights`` (E4M3, same shapes as the BF16 view) and
    ``fc1_weight_scale`` / ``fc2_weight_scale`` (``uint8 [E_local, n, k // 32]``
    swizzled 128x4 block scales). ``hidden_size`` and ``intermediate_size``
    must be multiples of 128. Gated ``fc1_expert_weights`` rows keep the
    canonical ``[up, gate]`` order.
    """
    w1, w2 = _checked_cudnn_grouped_gemm_weights(
        w1_bf16,
        w2_bf16,
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        name="prepare_cudnn_grouped_gemm_mxfp8_weights",
        activation=activation,
        device=device,
        alignment=128,
    )
    w1_q, w1_scale = _quantize_mxfp8_per_expert(w1)
    w2_q, w2_scale = _quantize_mxfp8_per_expert(w2)
    return {
        "fc1_expert_weights": w1_q,
        "fc2_expert_weights": w2_q,
        "fc1_weight_scale": w1_scale,
        "fc2_weight_scale": w2_scale,
    }


def _require_swizzled_scale_tiles(values: torch.Tensor, name: str) -> None:
    """Fail unless ``[rows, k]`` ``values`` fill whole 128x4 block-scale tiles."""
    rows, k = values.shape
    if rows % 128 or k % 128:
        raise ValueError(
            f"{name} needs rows and k divisible by 128 for cuDNN's swizzled "
            f"block-scale layout, got {rows} x {k}."
        )


def _quantize_nvfp4_rows(
    values: torch.Tensor, *, amax: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """NVFP4-quantize ``[rows, k]`` BF16 rows for the cuDNN block-scaled grouped GEMMs.

    The global scale is one, or ``(448 * 6) / amax`` for a 0-dim or ``[rows]``
    float32 ``amax``. Returns packed E2M1 ``uint8 [rows, k // 2]``, E4M3 block
    scales ``[rows, k // 16]`` in cuDNN's swizzled 128x4 layout (``rows`` and
    ``k`` multiples of 128) and the float32 global dequant, ``[1]`` or ``[rows]``.
    """
    from ..quantization.fp4_quantization import fp4_quantize

    _require_swizzled_scale_tiles(values, "_quantize_nvfp4_rows")
    if amax is None:
        global_scale = torch.ones(1, dtype=torch.float32, device=values.device)
    else:
        nvfp4_max = 6.0  # largest E2M1 magnitude
        nvfp4_scale_max = 448.0  # largest E4M3 block scale
        global_scale = torch.where(
            amax > 0, (nvfp4_scale_max * nvfp4_max) / amax, torch.ones_like(amax)
        ).reshape(-1)
    quantized, scale = fp4_quantize(
        values, global_scale=global_scale, sf_vec_size=16, is_sf_swizzled_layout=True
    )
    return (
        quantized.view(torch.uint8),
        scale.view(torch.float8_e4m3fn).reshape(values.shape[0], values.shape[1] // 16),
        1.0 / global_scale,
    )


def prepare_cudnn_grouped_gemm_nvfp4_activations(
    hidden_states_bf16: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[M, H]`` BF16 activations into the NVFP4 activation pack.

    Returns packed E2M1 ``uint8 [M, H // 2]`` values and token-major
    ``float8_e4m3fn [M, H // 16]`` block scales with a global scale of one, the
    unified API's NVFP4 activation encoding. ``H`` must be a multiple of 128,
    the row tile of the cuDNN block-scaled grouped GEMM.
    Each block's E4M3 scale is its largest magnitude over 6: blocks below about
    0.09 in magnitude get subnormal scales with reduced precision and blocks
    below about 0.006 quantize to zero.
    """
    if hidden_states_bf16.dtype is not torch.bfloat16 or hidden_states_bf16.ndim != 2:
        raise ValueError(
            "prepare_cudnn_grouped_gemm_nvfp4_activations expects a 2D BF16 tensor, "
            f"got shape={tuple(hidden_states_bf16.shape)}, "
            f"dtype={hidden_states_bf16.dtype}."
        )
    hidden_size = hidden_states_bf16.shape[1]
    if hidden_size % 128:
        raise ValueError(
            "cuDNN NVFP4 activations require hidden_size divisible by 128, got "
            f"{hidden_size}."
        )
    from .api import QuantConfig, QuantFormat

    quantized, scale = prepare_trtllm_fp4_activations(
        hidden_states_bf16.contiguous(),
        quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
    )
    assert scale is not None
    return quantized, scale


def _quantize_nvfp4_per_expert(
    weight: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """NVFP4-quantize each expert of ``[E, n, k]`` BF16 weights with its own
    global scale in one launch.

    Expert ``e`` uses the global scale ``(448 * 6) / amax_e`` (1 for an
    all-zero expert): :func:`_quantize_nvfp4_rows` runs once on the flattened
    ``[E * n, k]`` tensor with that scale on every row of the expert. Returns
    packed E2M1 ``uint8 [E, n, k // 2]``, E4M3 block scales ``[E, n, k // 16]``
    in cuDNN's swizzled 128x4 layout and the ``float32 [E]`` global dequant
    factors (the inverse global scales). ``n`` and ``k`` must be multiples of
    128 so whole 128-row scale tiles keep each expert's swizzled scales
    contiguous; the result equals quantizing every expert on its own.
    """
    num_experts, rows, k = weight.shape
    _require_swizzled_scale_tiles(weight[0], "_quantize_nvfp4_per_expert")
    amax = torch.linalg.vector_norm(weight, float("inf"), dim=(1, 2)).float()
    quantized, scale, dequant = _quantize_nvfp4_rows(
        weight.reshape(num_experts * rows, k), amax=amax.repeat_interleave(rows)
    )
    return (
        quantized.reshape(num_experts, rows, k // 2),
        scale.reshape(num_experts, rows, k // 16),
        dequant[::rows].contiguous(),
    )


def prepare_cudnn_grouped_gemm_nvfp4_weights(
    w1_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation=None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Build the weight view consumed by ``CudnnGroupedGemmNvfp4Runner``.

    Each expert is quantized to NVFP4 with its own global scale ``(448 * 6) /
    amax`` and E4M3 scales per 16-wide block. Returns the ``grouped_mm_fp4``
    operands ``fc1_expert_weights`` / ``fc2_expert_weights`` (packed E2M1
    ``uint8 [E_local, n, k // 2]``), ``fc1_weight_scale`` / ``fc2_weight_scale``
    (``float8_e4m3fn [E_local, n, k // 16]`` swizzled 128x4 block scales) and
    ``fc1_dequant`` / ``fc2_dequant`` (``float32 [E_local]``, the inverse global
    scale the runner applies per output row). ``hidden_size`` and
    ``intermediate_size`` must be multiples of 128. Gated ``fc1_expert_weights``
    rows keep the canonical ``[up, gate]`` order.
    """
    w1, w2 = _checked_cudnn_grouped_gemm_weights(
        w1_bf16,
        w2_bf16,
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        name="prepare_cudnn_grouped_gemm_nvfp4_weights",
        activation=activation,
        device=device,
        alignment=128,
    )
    w1_q, w1_scale, w1_dequant = _quantize_nvfp4_per_expert(w1)
    w2_q, w2_scale, w2_dequant = _quantize_nvfp4_per_expert(w2)
    return {
        "fc1_expert_weights": w1_q,
        "fc2_expert_weights": w2_q,
        "fc1_weight_scale": w1_scale,
        "fc2_weight_scale": w2_scale,
        "fc1_dequant": w1_dequant,
        "fc2_dequant": w2_dequant,
    }


def __getattr__(name: str):
    if name == "prepare_cute_dsl_nvfp4_weights":
        warnings.warn(
            "prepare_cute_dsl_nvfp4_weights is deprecated; use "
            "prepare_cute_dsl_weights with NVFP4×NVFP4 instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return prepare_cute_dsl_weights
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
