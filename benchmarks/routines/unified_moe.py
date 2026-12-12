"""Apples-to-apples benchmarks for unified CUTLASS, cuTile, b12x, SM12x, cuDNN grouped-GEMM, TRTLLM, CuTe-DSL, Prims-TS and cuDNN Frost MoE runners."""

from __future__ import annotations

import argparse
import functools
import inspect
import subprocess
from collections import defaultdict
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

import flashinfer
from flashinfer import ActivationType
from flashinfer.autotuner import AutoTuner, autotune
from flashinfer.fused_moe import (
    ActivationConfig,
    BackendOptions,
    B12xNvfp4Config,
    B12xW4A16Config,
    CakeStepFunConfig,
    ClampedReLU2,
    ColonelsBf16Config,
    ColonelsFp8BlockConfig,
    CudnnFrostBf16Config,
    CudnnFrostMxfp8Config,
    CudnnFrostMxfp8Mxfp4Config,
    CudnnFrostNvfp4Config,
    CudnnGroupedGemmBf16Config,
    CudnnGroupedGemmFp8PerTensorConfig,
    CudnnGroupedGemmMxfp8Config,
    CudnnGroupedGemmNvfp4Config,
    CutlassBf16Config,
    CutlassFp8BlockConfig,
    CutlassFp8PerTensorConfig,
    CutlassMxfp8Config,
    CutlassMxfp8Mxfp4Config,
    CutlassNvfp4Config,
    CutlassW4A16Config,
    CuteDslConfig,
    CuTileBf16Config,
    CuTileFp8PerTensorBf16Config,
    CuTileFp8PerTensorConfig,
    CuTileMxfp4Bf16Config,
    CuTileMxfp4Config,
    CuTileMxfp4Fp8PerTensorConfig,
    CuTileMxfp4Mxfp8Config,
    CuTileMxfp8Bf16Config,
    CuTileMxfp8Config,
    CuTileNvfp4Bf16Config,
    CuTileNvfp4Config,
    ExecutionConfig,
    ExpertConfig,
    FrostLowLatencyConfig,
    GELU,
    GeGLU,
    GeGLUTanh,
    Identity,
    MoEActivationPack,
    MoEConfig,
    MoEFinalizeConfig,
    MoELayer,
    MoEWeightPack,
    PowLU,
    PrimsTsConfig,
    QuantConfig,
    QuantFormat,
    ReLU,
    ReLU2,
    RoutingConfig,
    RoutingInputMode,
    SM12xNvfp4Bf16Config,
    SM12xNvfp4Config,
    SiLU,
    SiTU,
    SwiGLU,
    SwiGLUStep,
    TrtllmBf16Config,
    TrtllmFp4Config,
    TrtllmFp8BlockConfig,
    TrtllmFp8PerTensorConfig,
    TrtllmMxInt4Config,
)
from flashinfer.fused_moe.prepare import (
    _quantize_mxfp4_linear,
    _swizzle_cutile_fp4_scales,
)
from flashinfer.testing.utils import bench_gpu_time
from flashinfer.tllm_enums import RoutingMethodType
from flashinfer.utils import get_compute_capability

from .flashinfer_benchmark_utils import (
    dtype_str_to_torch_dtype,
    enum_type,
    get_device,
    print_perf_metrics,
)
from .moe_utils import (
    add_common_moe_args,
    calculate_moe_kernel_bandwidth,
    calculate_moe_tflops,
)


_BACKEND_CONFIGS = {
    ("bf16", "cutlass"): CutlassBf16Config,
    ("bf16", "cutile"): CuTileBf16Config,
    ("bf16", "cudnn"): CudnnGroupedGemmBf16Config,
    ("bf16", "trtllm"): TrtllmBf16Config,
    ("bf16", "prims_ts"): PrimsTsConfig,
    ("bf16", "frost_low_latency"): FrostLowLatencyConfig,
    ("bf16", "cake_stepfun"): CakeStepFunConfig,
    ("bf16", "cudnn_frost"): CudnnFrostBf16Config,
    ("bf16", "colonels"): ColonelsBf16Config,
    ("nvfp4", "cutlass"): CutlassNvfp4Config,
    ("nvfp4", "cutile"): CuTileNvfp4Config,
    ("nvfp4", "b12x"): B12xNvfp4Config,
    ("nvfp4", "sm12x"): SM12xNvfp4Config,
    ("nvfp4", "cudnn"): CudnnGroupedGemmNvfp4Config,
    ("nvfp4_w4a16", "cutile"): CuTileNvfp4Bf16Config,
    ("nvfp4_w4a16", "b12x"): B12xW4A16Config,
    ("nvfp4_w4a16", "sm12x"): SM12xNvfp4Bf16Config,
    ("mxfp4", "cutile"): CuTileMxfp4Config,
    ("mxfp4_w4a16", "cutlass"): CutlassW4A16Config,
    ("mxfp4_w4a16", "cutile"): CuTileMxfp4Bf16Config,
    ("fp8", "cutile"): CuTileFp8PerTensorConfig,
    ("fp8", "cutlass"): CutlassFp8PerTensorConfig,
    ("fp8", "cudnn"): CudnnGroupedGemmFp8PerTensorConfig,
    ("deepseek_fp8", "cutlass"): CutlassFp8BlockConfig,
    ("deepseek_fp8", "trtllm"): TrtllmFp8BlockConfig,
    ("deepseek_fp8", "prims_ts"): PrimsTsConfig,
    ("deepseek_fp8", "colonels"): ColonelsFp8BlockConfig,
    ("fp8_w8a16", "cutile"): CuTileFp8PerTensorBf16Config,
    ("mxfp8", "cutile"): CuTileMxfp8Config,
    ("mxfp8", "cutlass"): CutlassMxfp8Config,
    ("mxfp8", "cudnn"): CudnnGroupedGemmMxfp8Config,
    ("mxfp8", "trtllm"): TrtllmFp8BlockConfig,
    ("mxfp8", "cute_dsl"): CuteDslConfig,
    ("mxfp8_w8a16", "cutile"): CuTileMxfp8Bf16Config,
    ("mxfp4_fp8", "cutile"): CuTileMxfp4Fp8PerTensorConfig,
    ("mxfp4_w4a8", "cutile"): CuTileMxfp4Mxfp8Config,
    ("mxfp4_w4a8", "cutlass"): CutlassMxfp8Mxfp4Config,
}

# Pairs that take the canonical-pack path: weights come from the shared BF16
# weights through the config's own ``prepare_weights``, and activations are the
# canonical pack of the quant pair (``MoEActivationPack`` docstring), built once
# outside the timed region. Every pair above keeps its original path.
_CANONICAL_PACK_CONFIGS = {
    ("nvfp4", "trtllm"): TrtllmFp4Config,
    ("nvfp4", "cute_dsl"): CuteDslConfig,
    ("nvfp4", "prims_ts"): PrimsTsConfig,
    ("nvfp4", "cudnn_frost"): CudnnFrostNvfp4Config,
    ("nvfp4_w4a16", "cute_dsl"): CuteDslConfig,
    ("mxfp4_w4a8", "trtllm"): TrtllmFp4Config,
    ("mxfp4_w4a8", "cute_dsl"): CuteDslConfig,
    ("mxfp4_w4a8", "prims_ts"): PrimsTsConfig,
    ("mxfp4_w4a8", "cudnn_frost"): CudnnFrostMxfp8Mxfp4Config,
    ("mxfp4_w4a16", "trtllm"): TrtllmFp4Config,
    ("mxfp4_w4a16", "prims_ts"): PrimsTsConfig,
    ("fp8", "trtllm"): TrtllmFp8PerTensorConfig,
    ("fp8", "prims_ts"): PrimsTsConfig,
    ("mxfp8", "prims_ts"): PrimsTsConfig,
    ("mxfp8", "cudnn_frost"): CudnnFrostMxfp8Config,
    ("mxint4_w4a16", "trtllm"): TrtllmMxInt4Config,
    # Frost low-latency decode MoE (1-8 tokens) beyond the BF16 pair above.
    ("nvfp4", "frost_low_latency"): FrostLowLatencyConfig,
    ("nvfp4_w4a16", "frost_low_latency"): FrostLowLatencyConfig,
    ("mxfp4_w4a8", "frost_low_latency"): FrostLowLatencyConfig,
    ("mxfp4_w4a16", "frost_low_latency"): FrostLowLatencyConfig,
    ("fp8", "frost_low_latency"): FrostLowLatencyConfig,
    ("fp8_w8a16", "frost_low_latency"): FrostLowLatencyConfig,
    ("deepseek_fp8", "frost_low_latency"): FrostLowLatencyConfig,
    ("mxfp8", "frost_low_latency"): FrostLowLatencyConfig,
    ("mxint4_w4a16", "frost_low_latency"): FrostLowLatencyConfig,
}
assert not _BACKEND_CONFIGS.keys() & _CANONICAL_PACK_CONFIGS.keys()
_BACKEND_CONFIGS.update(_CANONICAL_PACK_CONFIGS)

# Bandwidth-model name of each canonical activation pack (None = BF16 bytes).
_CANONICAL_INPUT_FORMAT = {
    QuantFormat.BF16: None,
    QuantFormat.NVFP4: "nvfp4",
    QuantFormat.MXFP8: "mxfp8",
    QuantFormat.FP8PerTensor: "fp8",
    QuantFormat.DeepSeekFp8: "fp8_block_scale",
}

# Backends consuming a pre-quantized activation pack built once, outside the
# timed region, by their config's ``prepare_activations``. The other quantized
# backends read BF16 and quantize in-kernel, or (_TIMED_INPUT_QUANTIZATION)
# quantize inside the timed region through ``input_quantizer``.
_PREQUANTIZED_ACTIVATIONS = (
    ColonelsFp8BlockConfig,
    CutlassNvfp4Config,
    CutlassMxfp8Config,
    CudnnGroupedGemmMxfp8Config,
    CudnnGroupedGemmNvfp4Config,
    TrtllmFp8BlockConfig,
    CuteDslConfig,
    PrimsTsConfig,
)
# Backends whose weight and activation preparers take the layer's ``quant``.
_QUANT_AWARE_PREPARERS = (
    TrtllmFp8BlockConfig,
    CuteDslConfig,
    PrimsTsConfig,
    CakeStepFunConfig,
)
# Backends taking pre-quantized activations whose BF16 conversion is timed, to
# match the API boundary of the backends that quantize in-kernel.
_TIMED_INPUT_QUANTIZATION = (
    CutlassFp8PerTensorConfig,
    CudnnGroupedGemmFp8PerTensorConfig,
    CutlassMxfp8Mxfp4Config,
)
# Per-tensor FP8 backends taking the static multipliers as ``prepare_weights`` inputs.
_STATIC_FP8_PER_TENSOR = (CutlassFp8PerTensorConfig, CudnnGroupedGemmFp8PerTensorConfig)


def _fp8_per_tensor_static_scales(
    hidden_states: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Static multipliers: ``fp8_max / amax`` of the activations and a fixed 32."""
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    amax = hidden_states.float().abs().amax()
    return {
        "hidden_states_scale_global": torch.where(
            amax > 0, fp8_max / amax, torch.ones_like(amax)
        ),
        "intermediate_scale_global": torch.tensor(32.0, device=hidden_states.device),
    }


_ACTIVATIONS = {
    ActivationType.Swiglu: SwiGLU,
    ActivationType.SwigluStep: SwiGLUStep,
    ActivationType.Geglu: GeGLU,
    ActivationType.GegluTanh: GeGLUTanh,
    ActivationType.Situ: SiTU,
    ActivationType.Relu2: ReLU2,
    ActivationType.ClampedRelu2: ClampedReLU2,
    ActivationType.Identity: Identity,
    ActivationType.Gelu: GELU,
    ActivationType.Relu: ReLU,
    ActivationType.Silu: SiLU,
    ActivationType.PowLU: PowLU,
}


def parse_unified_moe_args(line, parser: argparse.ArgumentParser):
    """Add arguments for the unified MoE comparison routine."""
    add_common_moe_args(parser)
    parser.add_argument("--intermediate_size", type=int, required=True)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=(
            "cutlass",
            "cutile",
            "b12x",
            "sm12x",
            "cudnn",
            "trtllm",
            "cute_dsl",
            "prims_ts",
            "frost_low_latency",
            "cake_stepfun",
            "cudnn_frost",
            "colonels",
        ),
        default=["cutlass", "cutile"],
        help="Unified MoE backends to benchmark with the same inputs.",
    )
    parser.add_argument(
        "--quant-variant",
        "--quant_variant",
        dest="quant_variant",
        choices=tuple(dict.fromkeys(mode for mode, _ in _BACKEND_CONFIGS)),
        default="bf16",
        help="Precision mode: mxfp4 means MXFP4 weights and MXFP4 activations.",
    )
    parser.add_argument(
        "--activation-type",
        type=enum_type(ActivationType),
        metavar=str([member.name for member in _ACTIVATIONS]),
        default=ActivationType.Swiglu,
    )
    parser.add_argument(
        "--swiglu-limit",
        type=float,
        default=None,
        help="Optional finite positive SwiGLU clamp limit.",
    )
    parser.add_argument(
        "--routed-scaling-factor",
        type=float,
        default=1.0,
        help="Scale applied to normalized precomputed top-k weights.",
    )
    parser.add_argument(
        "--capture-telemetry",
        action="store_true",
        help="Print GPU clock/power/throttle state around each timed backend.",
    )
    parser.add_argument(
        "--autotune",
        action="store_true",
        default=False,
        help="Autotune each backend independently before measuring it.",
    )
    args = parser.parse_args(line)
    if not np.isfinite(args.routed_scaling_factor) or args.routed_scaling_factor <= 0:
        raise ValueError("routed_scaling_factor must be positive and finite")
    args.backends = list(dict.fromkeys(args.backends))
    if args.verbose >= 1:
        print(f"[INFO] {args = }")
    return args


def _canonical_inputs(args, activation, device: torch.device):
    if args.num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if args.hidden_size <= 0 or args.intermediate_size <= 0:
        raise ValueError("hidden_size and intermediate_size must be positive")
    if args.num_experts <= 0 or not 0 < args.top_k <= args.num_experts:
        raise ValueError("require 0 < top_k <= num_experts")

    torch.manual_seed(args.random_seed)
    w1_rows = args.intermediate_size * (2 if activation.is_gated else 1)
    hidden_states = torch.randn(
        args.num_tokens,
        args.hidden_size,
        dtype=torch.bfloat16,
        device=device,
    )
    w1 = (
        torch.randn(
            args.num_experts,
            w1_rows,
            args.hidden_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / args.hidden_size**0.5
    )
    w2 = (
        torch.randn(
            args.num_experts,
            args.hidden_size,
            args.intermediate_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / args.intermediate_size**0.5
    )
    topk_ids = (
        torch.arange(
            args.num_tokens * args.top_k,
            dtype=torch.int32,
            device=device,
        ).reshape(args.num_tokens, args.top_k)
        % args.num_experts
    )
    topk_weights = torch.rand(
        args.num_tokens, args.top_k, dtype=torch.float32, device=device
    )
    topk_weights /= topk_weights.sum(dim=1, keepdim=True)
    topk_weights *= args.routed_scaling_factor
    activations = MoEActivationPack(
        hidden_states_q=hidden_states,
        hidden_states_scale=None,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
    )
    return activations, w1, w2


def _quantize_cutile_nvfp4_source(weight: torch.Tensor):
    """Quantize canonical BF16 weights into cuTile's checkpoint input layout."""
    num_experts, rows, cols = weight.shape
    global_scales = torch.ones(num_experts, dtype=torch.float32, device=weight.device)
    flat_weight = weight.reshape(-1, cols)
    packed = torch.empty(
        flat_weight.shape[0], cols // 2, dtype=torch.uint8, device=weight.device
    )
    scale = torch.empty(
        flat_weight.shape[0],
        cols // 16,
        dtype=torch.float8_e4m3fn,
        device=weight.device,
    )
    boundaries = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
        dtype=torch.float32,
        device=weight.device,
    )
    chunk_rows = max(1, 8 * 1024 * 1024 // cols)
    for begin in range(0, flat_weight.shape[0], chunk_rows):
        end = min(begin + chunk_rows, flat_weight.shape[0])
        groups = flat_weight[begin:end].float().reshape(-1, cols // 16, 16)
        chunk_scale = (groups.abs().amax(dim=-1) / 6.0).to(torch.float8_e4m3fn)
        values = groups / chunk_scale.float().clamp_min(2.0**-9).unsqueeze(-1)
        codes = torch.bucketize(values.abs(), boundaries, right=False)
        codes |= (values < 0).to(torch.int64) << 3
        codes = codes.reshape(end - begin, cols)
        packed[begin:end].copy_(
            (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
        )
        scale[begin:end].copy_(chunk_scale)
    return (
        packed.reshape(num_experts, rows, cols // 2),
        scale.reshape(num_experts, rows, cols // 16),
        global_scales,
    )


def _quantize_cutile_mxfp4_source(weight: torch.Tensor):
    """Quantize canonical BF16 weights into logical MXFP4 checkpoint tensors."""
    num_experts, rows, cols = weight.shape
    packed, scale = _quantize_mxfp4_linear(weight.reshape(-1, cols))
    return (
        packed.reshape(num_experts, rows, cols // 2),
        scale.view(torch.float8_e8m0fnu).reshape(num_experts, rows, cols // 32),
    )


def _quantize_cutile_fp8_source(weight: torch.Tensor, *, block_scaled: bool):
    """Create checkpoint-style E4M3 weights, bounded to one expert at a time."""
    q = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    scale = torch.empty(
        (*weight.shape[:-1], weight.shape[-1] // 32)
        if block_scaled
        else (weight.shape[0],),
        device=weight.device,
        dtype=torch.float8_e8m0fnu if block_scaled else torch.float32,
    )
    for expert in range(weight.shape[0]):
        x = weight[expert].float()
        if block_scaled:
            x = x.reshape(x.shape[0], -1, 32)
            s = torch.exp2(
                torch.ceil(torch.log2((x.abs().amax(-1) / 448).clamp_min(2.0**-127)))
            )
            scale[expert].copy_(s)
            x = x / s.unsqueeze(-1)
        else:
            s = (x.abs().amax() / 448).clamp_min(2.0**-126)
            scale[expert].copy_(s)
            x = x / s
        q[expert].copy_(x.clamp(-448, 448).reshape(weight.shape[1:]))
    return q, scale


def _prepare_weight_view(
    backend: str,
    quant_variant: str,
    config_type,
    w1: torch.Tensor,
    w2: torch.Tensor,
    activation,
    args,
    device: torch.device,
    fp8_static_scales: dict[str, torch.Tensor],
    nvfp4_source=None,
    nvfp4_mma_source=None,
):
    common = {
        "num_local_experts": args.num_experts,
        "hidden_size": args.hidden_size,
        "intermediate_size": args.intermediate_size,
        "activation": activation,
        "device": device,
    }
    if config_type in _STATIC_FP8_PER_TENSOR:
        common.update(fp8_static_scales)
    if config_type is FrostLowLatencyConfig:
        return config_type.prepare_bf16_weights(w1, w2, activation=activation)
    if config_type in _QUANT_AWARE_PREPARERS:
        return config_type.prepare_weights(w1, w2, quant=_quant_config(args), **common)
    if quant_variant == "bf16" or backend in ("cutlass", "cudnn", "colonels"):
        return config_type.prepare_weights(w1, w2, **common)

    if quant_variant.startswith(("fp8", "mxfp8")):
        block_scaled = quant_variant.startswith("mxfp8")
        q1, s1 = _quantize_cutile_fp8_source(w1, block_scaled=block_scaled)
        q2, s2 = _quantize_cutile_fp8_source(w2, block_scaled=block_scaled)
        return config_type.prepare_weights(q1, s1, q2, s2, **common)

    if quant_variant.startswith("nvfp4"):
        if nvfp4_source is None:
            nvfp4_source = (
                *_quantize_cutile_nvfp4_source(w1),
                *_quantize_cutile_nvfp4_source(w2),
            )
        w1_q, w1_scale, w1_global, w2_q, w2_scale, w2_global = nvfp4_source
        if backend == "b12x" and quant_variant == "nvfp4":
            assert nvfp4_mma_source is not None
            (
                w1_q,
                w1_scale_storage,
                w1_scale_mma,
                w1_global,
                w2_q,
                w2_scale_storage,
                w2_scale_mma,
                w2_global,
            ) = nvfp4_mma_source
            return {
                "w1_weight": w1_q,
                "w1_weight_sf": w1_scale_mma,
                "w1_alpha": w1_global,
                "w2_weight": w2_q,
                "w2_weight_sf": w2_scale_mma,
                "w2_alpha": w2_global,
                "fc2_input_scale": torch.ones(1, device=device),
            }
        if backend == "b12x":
            common = {"activation": activation}
        return config_type.prepare_weights(
            w1_q,
            w1_scale,
            w1_global,
            w2_q,
            w2_scale,
            w2_global,
            **common,
        )

    w1_q, w1_scale = _quantize_cutile_mxfp4_source(w1)
    w2_q, w2_scale = _quantize_cutile_mxfp4_source(w2)
    return config_type.prepare_weights(w1_q, w1_scale, w2_q, w2_scale, **common)


def _canonical_prepare_weights(config_type, w1, w2, common, quant, fp8_static_scales):
    """Call ``config_type.prepare_weights`` with the keywords it declares."""
    if config_type is FrostLowLatencyConfig:
        return _frost_ll_prepare_weights(w1, w2, common, quant, fp8_static_scales)
    params = inspect.signature(config_type.prepare_weights).parameters
    kwargs = {k: v for k, v in common.items() if k in params}
    if "quant" in params:
        kwargs["quant"] = quant
    for name, value in fp8_static_scales.items():
        if name in params:
            kwargs[name] = value
    return config_type.prepare_weights(w1, w2, **kwargs)


def _quantize_fp8_block128(weight: torch.Tensor):
    """E4M3 weights with FP32 128x128 block scales (DeepSeek FP8 checkpoint)."""
    e, rows, cols = weight.shape
    x = weight.float().reshape(e, rows // 128, 128, cols // 128, 128)
    scale = (x.abs().amax(dim=(2, 4)) / 448.0).clamp_min(1e-12)
    q = (x / scale[:, :, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.reshape(e, rows, cols), scale.contiguous()


def _quantize_mxint4(weight: torch.Tensor):
    """Signed INT4 (even K in the low nibble) with BF16 scales per 32 K values."""
    e, rows, cols = weight.shape
    x = weight.float().reshape(e, rows, cols // 32, 32)
    scale = (x.abs().amax(-1) / 7.0).clamp_min(1e-8).to(torch.bfloat16)
    q = torch.round(x / scale.float().unsqueeze(-1)).clamp(-8, 7).to(torch.int32)
    q = (q & 0xF).reshape(e, rows, cols)
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).to(torch.uint8)
    return packed, scale


def _frost_ll_prepare_weights(w1, w2, common, quant, fp8_static_scales):
    """Frost low-latency weight view for each supported quant pair.

    Uses the matching ``FrostLowLatencyConfig.prepare_*`` helper on checkpoint-
    style tensors quantized from the canonical BF16 weights.
    """
    activation = common["activation"]
    pair = quant.pair
    if pair == (QuantFormat.NVFP4, QuantFormat.NVFP4):
        return FrostLowLatencyConfig.prepare_nvfp4_weights(
            w1, w2, activation=activation
        )
    if pair == (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor):
        return FrostLowLatencyConfig.prepare_fp8_per_tensor_weights(
            w1,
            w2,
            **fp8_static_scales,
            num_local_experts=common["num_local_experts"],
            hidden_size=common["hidden_size"],
            intermediate_size=common["intermediate_size"],
            activation=activation,
            device=common["device"],
        )
    if pair == (QuantFormat.FP8PerTensor, QuantFormat.BF16):
        q1, s1 = _quantize_cutile_fp8_source(w1, block_scaled=False)
        q2, s2 = _quantize_cutile_fp8_source(w2, block_scaled=False)
        return FrostLowLatencyConfig.prepare_fp8_weight_only_weights(
            q1, s1, q2, s2, activation=activation
        )
    if pair == (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8):
        q1, s1 = _quantize_fp8_block128(w1)
        q2, s2 = _quantize_fp8_block128(w2)
        return FrostLowLatencyConfig.prepare_deepseek_fp8_weights(
            q1, s1, q2, s2, activation=activation
        )
    if pair in (
        (QuantFormat.MXFP8, QuantFormat.MXFP8),
        (QuantFormat.MXFP4, QuantFormat.MXFP8),
    ):
        quantize = (
            _quantize_cutile_mxfp4_source
            if quant.weight == QuantFormat.MXFP4
            else functools.partial(_quantize_cutile_fp8_source, block_scaled=True)
        )
        q1, s1 = quantize(w1)
        q2, s2 = quantize(w2)
        return FrostLowLatencyConfig.prepare_weights(
            q1,
            s1.view(torch.uint8),
            q2,
            s2.view(torch.uint8),
            activation=activation,
        )
    if pair == (QuantFormat.MXFP4, QuantFormat.BF16):
        q1, s1 = _quantize_cutile_mxfp4_source(w1)
        q2, s2 = _quantize_cutile_mxfp4_source(w2)
        return FrostLowLatencyConfig.prepare_mxfp4_weight_only_weights(
            q1, s1, q2, s2, activation=activation
        )
    if pair == (QuantFormat.NVFP4, QuantFormat.BF16):
        q1, s1, g1 = _quantize_cutile_nvfp4_source(w1)
        q2, s2, g2 = _quantize_cutile_nvfp4_source(w2)
        return FrostLowLatencyConfig.prepare_nvfp4_weight_only_weights(
            q1, s1, g1, q2, s2, g2, activation=activation
        )
    if pair == (QuantFormat.MXINT4, QuantFormat.BF16):
        q1, s1 = _quantize_mxint4(w1)
        q2, s2 = _quantize_mxint4(w2)
        return FrostLowLatencyConfig.prepare_mxint4_weight_only_weights(
            q1, s1, q2, s2, activation=activation
        )
    raise ValueError(f"frost_low_latency has no weight preparation for {quant!r}")


def _canonical_activation_pack(quant: QuantConfig, hidden_states, fp8_static_scales):
    """Canonical activation pack of a quant pair (MoEActivationPack docstring).

    Returns ``(hidden_states_q, hidden_states_scale)``; built once, outside the
    timed region, as for the other pre-quantized backends.
    """
    if quant.activation == QuantFormat.BF16:
        return hidden_states, None
    if quant.activation in (QuantFormat.NVFP4,) or quant.pair == (
        QuantFormat.MXFP4,
        QuantFormat.MXFP8,
    ):
        return TrtllmFp4Config.prepare_activations(hidden_states, quant=quant)
    if quant.activation in (QuantFormat.MXFP8, QuantFormat.DeepSeekFp8):
        return TrtllmFp8BlockConfig.prepare_activations(hidden_states, quant=quant)
    if quant.activation == QuantFormat.FP8PerTensor:
        return TrtllmFp8PerTensorConfig.prepare_activations(
            hidden_states,
            hidden_states_scale_global=fp8_static_scales["hidden_states_scale_global"],
        )
    raise ValueError(f"no canonical activation pack for {quant!r}")


def _reference_moe(
    activations: MoEActivationPack,
    w1: torch.Tensor,
    w2: torch.Tensor,
    activation,
) -> torch.Tensor:
    hidden_states = activations.hidden_states_q
    topk_ids = activations.topk_ids
    topk_weights = activations.topk_weights
    assert topk_ids is not None and topk_weights is not None
    intermediate_size = w2.shape[2]
    result = torch.zeros_like(hidden_states, dtype=torch.float32)
    for expert in range(w1.shape[0]):
        token_ids, slots = torch.where(topk_ids == expert)
        if token_ids.numel() == 0:
            continue
        gemm1 = (hidden_states[token_ids].float() @ w1[expert].float().T).to(
            torch.bfloat16
        )
        intermediate = _reference_activation(gemm1, activation, intermediate_size)
        expert_output = intermediate.float() @ w2[expert].float().T
        result.index_add_(
            0,
            token_ids,
            expert_output * topk_weights[token_ids, slots, None],
        )
    return result.to(torch.bfloat16)


def _reference_activation(
    values: torch.Tensor,
    activation: ActivationConfig,
    intermediate_size: int,
) -> torch.Tensor:
    """Apply a unified MoE activation at the BF16 GEMM precision boundary."""
    if activation.is_gated:
        up, gate = values.split(intermediate_size, dim=-1)
        gate = gate.float()
        up = up.float()
        if isinstance(activation, SwiGLU):
            gate = gate.clamp(max=activation.limit)
            up = up.clamp(min=-activation.limit, max=activation.limit)
            result = (
                gate * torch.sigmoid(activation.alpha * gate) * (up + activation.beta)
            )
        elif isinstance(activation, SwiGLUStep):
            result = F.silu(gate).clamp(max=activation.limit) * up.clamp(
                min=-activation.limit, max=activation.limit
            )
        elif isinstance(activation, GeGLU):
            result = F.gelu(gate, approximate="none") * up
        elif isinstance(activation, GeGLUTanh):
            result = F.gelu(gate, approximate="tanh") * up
        elif isinstance(activation, SiTU):
            if activation.clamp_limit is not None:
                gate = gate.clamp(max=activation.clamp_limit)
                up = up.clamp(
                    min=-activation.clamp_limit,
                    max=activation.clamp_limit,
                )
            gate = (
                activation.gate_scale
                * torch.tanh(gate / activation.gate_scale)
                * torch.sigmoid(gate)
            )
            if activation.linear_scale is not None:
                up = activation.linear_scale * torch.tanh(up / activation.linear_scale)
            result = gate * up
        elif isinstance(activation, PowLU):
            positive = gate.clamp_min(1e-30)
            gate = torch.where(
                gate > 0,
                positive.pow(activation.m / (positive.sqrt() + 1))
                * torch.sigmoid(gate),
                F.silu(gate),
            )
            if activation.limit is not None:
                gate = gate.clamp(max=activation.limit)
                up = up.clamp(min=-activation.limit, max=activation.limit)
            result = gate * up
        else:
            raise ValueError(f"unsupported gated activation {activation!r}")
    else:
        values = values.float()
        if isinstance(activation, ReLU2):
            result = F.relu(values).square()
        elif isinstance(activation, ClampedReLU2):
            result = (
                activation.limit * torch.tanh(F.relu(values) / activation.limit)
            ).square()
        elif isinstance(activation, Identity):
            result = values
        elif isinstance(activation, GELU):
            result = F.gelu(values, approximate="none")
        elif isinstance(activation, ReLU):
            result = F.relu(values)
        elif isinstance(activation, SiLU):
            result = F.silu(values)
        else:
            raise ValueError(f"unsupported non-gated activation {activation!r}")
    return result.to(torch.bfloat16)


def _quant_config(args) -> QuantConfig:
    weight_format, activation_format = {
        "bf16": (QuantFormat.BF16, QuantFormat.BF16),
        "nvfp4": (QuantFormat.NVFP4, QuantFormat.NVFP4),
        "nvfp4_w4a16": (QuantFormat.NVFP4, QuantFormat.BF16),
        "mxfp4": (QuantFormat.MXFP4, QuantFormat.MXFP4),
        "mxfp4_w4a16": (QuantFormat.MXFP4, QuantFormat.BF16),
        "fp8": (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor),
        "deepseek_fp8": (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8),
        "fp8_w8a16": (QuantFormat.FP8PerTensor, QuantFormat.BF16),
        "mxfp8": (QuantFormat.MXFP8, QuantFormat.MXFP8),
        "mxfp8_w8a16": (QuantFormat.MXFP8, QuantFormat.BF16),
        "mxfp4_fp8": (QuantFormat.MXFP4, QuantFormat.FP8PerTensor),
        "mxfp4_w4a8": (QuantFormat.MXFP4, QuantFormat.MXFP8),
        "mxint4_w4a16": (QuantFormat.MXINT4, QuantFormat.BF16),
    }[args.quant_variant]
    return QuantConfig(weight=weight_format, activation=activation_format)


def _config_for_backend(args, activation, backend_config) -> MoEConfig:
    return MoEConfig(
        routing=RoutingConfig(
            num_experts=args.num_experts,
            top_k=args.top_k,
            method=(
                RoutingMethodType.Renormalize
                if isinstance(backend_config, CakeStepFunConfig)
                else RoutingMethodType.Default
            ),
            routed_scaling_factor=args.routed_scaling_factor,
        ),
        quant=_quant_config(args),
        experts=ExpertConfig(intermediate_size=args.intermediate_size),
        activation=activation,
        backend=BackendOptions((backend_config,)),
        finalize=MoEFinalizeConfig(do_finalize=True, use_fused_finalize=True),
        execution=ExecutionConfig(
            enable_pdl=args.enable_pdl,
            tune_max_num_tokens=args.num_tokens,
        ),
    )


def _set_b12x_benchmark_swiglu(runner, activation, args, device) -> None:
    runner.activation = "swigluoai_uninterleave"
    runner._inner = runner._wrapper_cls(
        num_experts=args.num_experts,
        top_k=args.top_k,
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        use_cuda_graph=True,
        max_num_tokens=max(1, args.num_tokens),
        num_local_experts=args.num_experts,
        expert_map=None,
        device=device,
        activation=runner.activation,
        quant_mode="nvfp4",
        source_format="modelopt",
        swiglu_alpha=activation.alpha,
        swiglu_beta=activation.beta,
        swiglu_limit=activation.limit,
    )


def _choose_tactic(args, runner, inputs: list[torch.Tensor]):
    if not args.autotune and args.autotune_cache is None:
        return -1
    with autotune(args.autotune, cache=args.autotune_cache):
        _, tactic = AutoTuner.get().choose_one(
            custom_op=f"moe_{runner.backend_key}",
            runners=[runner],
            tuning_config=runner.tuning_config_for(inputs),
            inputs=inputs,
            # Profiling builds plain input lists; stateful runners (TRTLLM)
            # take their launch state from the packed call instead.
            **runner.launch_kwargs_for(inputs),
        )
    return tactic


def _measure_runner(
    args,
    runner,
    inputs: list[torch.Tensor],
    tactic: Any,
    *,
    input_quantizer=None,
    bf16_input=None,
    hidden_index: int = 1,
):
    # Rebuilt input lists below drop the packed call's launch state.
    launch_kwargs = runner.launch_kwargs_for(inputs)
    runner.forward(inputs, tactic=tactic, do_preparation=True, **launch_kwargs)
    torch.cuda.synchronize()

    def run(*profile_inputs):
        if input_quantizer is None:
            packed = list(profile_inputs)
        else:
            # Prequantized input: include its public BF16 conversion in the
            # timed graph to match cuTile's API boundary.
            packed = list(profile_inputs[1:])
            quantized, scale = input_quantizer(profile_inputs[0])
            packed[hidden_index] = quantized
            if scale is not None:  # per-tensor FP8 keeps its scale in the view
                packed[-1] = scale
        return runner.forward(packed, tactic=tactic, **launch_kwargs)

    profile_inputs = tuple(inputs) if input_quantizer is None else (bf16_input, *inputs)
    output = run(*profile_inputs).detach().clone()

    times = bench_gpu_time(
        fn=run,
        dry_run_iters=args.dry_run_iters,
        repeat_iters=args.num_iters,
        sleep_after_run=False,
        enable_cupti=args.use_cupti,
        use_cuda_graph=not args.no_cuda_graph,
        num_iters_within_graph=1,
        cold_l2_cache=True,
        input_args=profile_inputs,
    )
    return output, float(np.median(times)), float(np.std(times))


def _print_gpu_telemetry(label: str) -> None:
    print(f"TELEMETRY {label}")
    commands = (
        (
            "nvidia-smi",
            "--query-gpu=pstate,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ),
        ("nvidia-smi", "-q", "-d", "PERFORMANCE"),
    )
    for command in commands:
        output = subprocess.run(
            command, check=True, capture_output=True, text=True
        ).stdout
        if command[1] == "-q":
            begin = output.index("    Clocks Event Reasons")
            end = output.index("    Sparse Operation Mode", begin)
            output = output[begin:end]
        print(output.rstrip())


def run_unified_moe_test(args):
    """Benchmark each supported unified MoE backend on identical inputs."""
    if args.verbose >= 1:
        print("[INFO] Running unified_moe")
        print(f"[INFO] FlashInfer version: {flashinfer.__version__}")
    if args.generate_repro_command:
        print(f"[INFO] To reproduce this test case, run: {args.repro_command}")
    device = get_device(args)
    input_dtype = dtype_str_to_torch_dtype(args.input_dtype)
    if input_dtype is not torch.bfloat16:
        raise ValueError("unified_moe currently requires --input_dtype bfloat16")
    try:
        activation = _ACTIVATIONS[args.activation_type]()
    except KeyError:
        supported = ", ".join(member.name for member in _ACTIVATIONS)
        raise ValueError(
            f"unified_moe supports activations [{supported}], got "
            f"{args.activation_type.name}"
        ) from None
    if args.swiglu_limit is not None:
        if not isinstance(activation, SwiGLU):
            raise ValueError("--swiglu-limit is valid only with SwiGLU")
        activation = SwiGLU(limit=args.swiglu_limit)

    activations, w1, w2 = _canonical_inputs(args, activation, device)
    reference = (
        _reference_moe(activations, w1, w2, activation) if args.refcheck else None
    )
    major, minor = get_compute_capability(device)
    arch = major * 10 + minor
    assert activations.topk_ids is not None
    active_experts = int(activations.topk_ids.unique().numel())
    fp8_static_scales = _fp8_per_tensor_static_scales(activations.hidden_states_q)
    nvfp4_source = None
    nvfp4_mma_source = None
    if args.quant_variant == "nvfp4":
        from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

        w1_q, w1_scale, w1_global = _quantize_cutile_nvfp4_source(w1)
        w2_q, w2_scale, w2_global = _quantize_cutile_nvfp4_source(w2)
        nvfp4_source = (
            w1_q,
            w1_scale,
            w1_global,
            w2_q,
            w2_scale,
            w2_global,
        )
        w1_scale = _swizzle_cutile_fp4_scales(w1_scale, scale_block_size=16)
        w2_scale = _swizzle_cutile_fp4_scales(w2_scale, scale_block_size=16)
        nvfp4_mma_source = (
            w1_q,
            w1_scale,
            convert_sf_to_mma_layout(
                w1_scale,
                m=w1.shape[1],
                k=w1.shape[2],
                num_groups=args.num_experts,
                sf_vec_size=16,
            ),
            w1_global,
            w2_q,
            w2_scale,
            convert_sf_to_mma_layout(
                w2_scale,
                m=w2.shape[1],
                k=w2.shape[2],
                num_groups=args.num_experts,
                sf_vec_size=16,
            ),
            w2_global,
        )
    results = []
    outputs = {}

    for backend in args.backends:
        config_type = _BACKEND_CONFIGS.get((args.quant_variant, backend))
        if config_type is None:
            print(
                f"[INFO] {backend} has no {args.quant_variant} unified MoE "
                "comparison backend; skipping."
            )
            continue
        if not config_type.supported(arch):
            print(
                f"[INFO] {backend} does not support {args.quant_variant} "
                f"unified MoE on SM{arch}; skipping."
            )
            continue

        backend_config = (
            config_type(max_num_tokens=8)
            if config_type is FrostLowLatencyConfig
            else config_type()
        )
        backend_activation = activation
        b12x_swiglu_override = (
            backend == "b12x"
            and isinstance(activation, SwiGLU)
            and activation.limit != SwiGLU().limit
        )
        if b12x_swiglu_override:
            backend_activation = SwiGLU()
        config = _config_for_backend(args, backend_activation, backend_config)
        try:
            if (
                isinstance(backend_config, FrostLowLatencyConfig)
                and args.num_tokens > backend_config.max_num_tokens
            ):
                raise NotImplementedError(
                    f"Frost low-latency supports at most {backend_config.max_num_tokens} tokens"
                )
            backend_activations = activations
            prepare_activations = getattr(config_type, "prepare_activations", None)
            if config_type in _STATIC_FP8_PER_TENSOR:
                prepare_activations = functools.partial(
                    prepare_activations,
                    hidden_states_scale_global=fp8_static_scales[
                        "hidden_states_scale_global"
                    ],
                )
            if config_type in _QUANT_AWARE_PREPARERS:
                prepare_activations = functools.partial(
                    prepare_activations, quant=config.quant
                )
            canonical = (args.quant_variant, backend) in _CANONICAL_PACK_CONFIGS
            if canonical:
                x_q, x_sf = _canonical_activation_pack(
                    config.quant, activations.hidden_states_q, fp8_static_scales
                )
                backend_activations = MoEActivationPack(
                    hidden_states_q=x_q,
                    hidden_states_scale=x_sf,
                    topk_ids=activations.topk_ids,
                    topk_weights=activations.topk_weights,
                )
            elif config_type in _PREQUANTIZED_ACTIVATIONS:
                # Inside the guard so an unaligned hidden_size skips this
                # backend like any other unsupported configuration.
                x_q, x_sf = prepare_activations(activations.hidden_states_q)
                backend_activations = MoEActivationPack(
                    hidden_states_q=x_q,
                    hidden_states_scale=x_sf,
                    topk_ids=activations.topk_ids,
                    topk_weights=activations.topk_weights,
                )
            layer = MoELayer(config, device=device)
            runner = layer.runners[0]
            if canonical:
                view = _canonical_prepare_weights(
                    config_type,
                    w1,
                    w2,
                    {
                        "num_local_experts": args.num_experts,
                        "hidden_size": args.hidden_size,
                        "intermediate_size": args.intermediate_size,
                        "activation": activation,
                        "device": device,
                    },
                    config.quant,
                    fp8_static_scales,
                )
            else:
                view = _prepare_weight_view(
                    backend,
                    args.quant_variant,
                    config_type,
                    w1,
                    w2,
                    backend_activation,
                    args,
                    device,
                    fp8_static_scales,
                    nvfp4_source,
                    nvfp4_mma_source,
                )
            weights = MoEWeightPack()
            weights.prepare_for(runner.backend_key, view)
            input_quantizer = None
            if config_type in _TIMED_INPUT_QUANTIZATION:
                input_quantizer = prepare_activations
                quantized, scale = input_quantizer(activations.hidden_states_q)
                backend_activations = MoEActivationPack(
                    hidden_states_q=quantized,
                    hidden_states_scale=scale,
                    topk_ids=activations.topk_ids,
                    topk_weights=activations.topk_weights,
                )
            if isinstance(backend_config, CakeStepFunConfig):
                # Cake's precomputed router consumes separate IDs and scores.
                backend_activations = replace(
                    backend_activations,
                    routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
                )
            inputs = runner.pack_inputs(backend_activations, weights)
            if b12x_swiglu_override:
                _set_b12x_benchmark_swiglu(runner, activation, args, device)
            hidden_index = 1
            if input_quantizer is not None:
                # The packed slot the timed input conversion rewrites.
                hidden_index = next(
                    i
                    for i, tensor in enumerate(inputs)
                    if tensor is backend_activations.hidden_states_q
                )
            # Like mm_fp4, execute the fallback once to reject configurations
            # that pass the coarse architecture check but fail at runtime.
            runner.forward(
                inputs,
                tactic=-1,
                do_preparation=True,
                **runner.launch_kwargs_for(inputs),
            )
            torch.cuda.synchronize()
        except (NotImplementedError, RuntimeError, TypeError, ValueError) as error:
            print(
                f"[INFO] {backend} does not support this configuration: "
                f"{type(error).__name__}: {error}"
            )
            continue

        tactic = _choose_tactic(args, runner, inputs)
        prequantized_median: float | str = ""
        prequantized_std: float | str = ""
        if input_quantizer is not None:
            _, prequantized_median, prequantized_std = _measure_runner(
                args, runner, inputs, tactic
            )
        if args.capture_telemetry:
            _print_gpu_telemetry(f"{backend} before")
        output, median_time, std_time = _measure_runner(
            args,
            runner,
            inputs,
            tactic,
            input_quantizer=input_quantizer,
            bf16_input=activations.hidden_states_q,
            hidden_index=hidden_index,
        )
        if args.capture_telemetry:
            _print_gpu_telemetry(f"{backend} after")
        outputs[backend] = output
        backend_label = f"{backend}_autotune" if args.autotune else backend

        refcheck_passed: bool | str = ""
        relative_l2: float | str = ""
        if reference is not None:
            # Quantized modes are compared with the original BF16 weights, so
            # their tolerance includes the expected FP4 weight error.
            rtol, atol = (3e-2, 5e-1) if args.quant_variant == "bf16" else (0.25, 1.0)
            try:
                torch.testing.assert_close(output, reference, rtol=rtol, atol=atol)
                refcheck_passed = True
            except AssertionError:
                refcheck_passed = False
                print(f"[ERROR] {runner.backend_key} failed the shared reference check")
                if not args.allow_output_mismatch:
                    raise
            relative_l2 = float(
                (
                    (output.float() - reference.float()).norm()
                    / reference.float().norm().clamp_min(1e-12)
                ).item()
            )
            print(f"[PRECISION] {backend_label}:: relative_l2 {relative_l2:.8e}")

        tflops = calculate_moe_tflops(
            args.num_tokens,
            args.hidden_size,
            args.intermediate_size,
            args.num_experts,
            args.top_k,
            median_time,
            is_gated=activation.is_gated,
        )
        weight_format = (
            None
            if args.quant_variant == "bf16"
            else ("nvfp4" if args.quant_variant.startswith("nvfp4") else "mxfp4")
        )
        if args.quant_variant.startswith(("fp8", "mxfp8")):
            weight_format = "mxfp8" if args.quant_variant.startswith("mxfp8") else "fp8"
        if args.quant_variant == "deepseek_fp8":
            weight_format = "fp8_block_scale"
        elif args.quant_variant == "mxint4_w4a16":
            weight_format = "mxint4"
        if canonical:
            # Canonical packs are read in their quantized activation format.
            input_format = _CANONICAL_INPUT_FORMAT[config.quant.activation]
        else:
            input_format = (
                weight_format if config_type in _PREQUANTIZED_ACTIVATIONS else None
            )
        weight_dtype = torch.uint8 if weight_format else torch.bfloat16
        tb_per_sec = calculate_moe_kernel_bandwidth(
            args.num_tokens,
            args.hidden_size,
            args.intermediate_size,
            args.num_experts,
            args.top_k,
            median_time,
            torch.bfloat16,
            weight_dtype,
            # Pre-quantized packs are read in their quantized format; the
            # other backends read BF16.
            input_format=input_format,
            weight_format=weight_format,
            routing_logits_dtype=None,
            active_experts=active_experts,
            verbose=args.verbose,
            is_gated=activation.is_gated,
        )
        print_perf_metrics(backend_label, median_time, std_time, tflops, tb_per_sec)

        current = defaultdict(str)
        current.update(
            routine=args.routine,
            median_time=median_time,
            std_time=std_time,
            tflops=tflops,
            tb_per_sec=tb_per_sec,
            backend=backend_label,
            resolved_backend=backend,
            num_tokens=args.num_tokens,
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            num_experts=args.num_experts,
            top_k=args.top_k,
            routed_scaling_factor=args.routed_scaling_factor,
            routing_method="precomputed",
            input_dtype=args.input_dtype,
            weight_dtype=weight_format or "bfloat16",
            activation_type=activation.type.name,
            swiglu_limit=(activation.limit if isinstance(activation, SwiGLU) else ""),
            quant_variant=args.quant_variant,
            autotune=args.autotune,
            tactic=repr(tuple(tactic) if isinstance(tactic, (tuple, list)) else tactic),
            refcheck_passed=refcheck_passed,
            relative_l2=relative_l2,
            runner_backend_key=runner.backend_key,
            capture_telemetry=args.capture_telemetry,
            fp4_mode=weight_format or "",
            cold_l2_cache=True,
            prequantized_median_time=prequantized_median,
            prequantized_std_time=prequantized_std,
        )
        results.append(current)

    if "sm12x" in outputs and "b12x" in outputs:
        pairwise_relative_l2 = float(
            (
                (outputs["sm12x"].float() - outputs["b12x"].float()).norm()
                / outputs["b12x"].float().norm().clamp_min(1e-12)
            ).item()
        )
        print(
            "[PRECISION] sm12x_vs_b12x:: pairwise_relative_l2 "
            f"{pairwise_relative_l2:.8e}"
        )
        for current in results:
            if current["resolved_backend"] in ("sm12x", "b12x"):
                current["pairwise_relative_l2"] = pairwise_relative_l2

    if not results:
        print("[ERROR] No unified MoE backends passed runtime validation.")
    return results
