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

import importlib
import warnings

# Unified MoE API
from .backends.colonels.tactics import get_colonels_tactics as get_colonels_tactics
from .api import (
    ColonelsBf16Config,
    ColonelsFp8BlockConfig,
    ColonelsTactic,
    ClampedReLU2,  # noqa: F401
    # Typed activation values
    ActivationConfig,
    GELU,
    GeGLU,
    GeGLUTanh,
    Identity,
    PowLU,
    ReLU,
    ReLU2,
    SiLU,
    SiTU,
    SwiGLU,
    SwiGLUStep,
    # Unified configs and packs
    B12xNvfp4Config,
    B12xW4A16Config,
    SM80Nvfp4Bf16Config,
    SM80Nvfp4Config,
    SM80Mxfp4Config,
    SpecializedW4A16Config,
    BackendOptions,
    CakeStepFunConfig,
    CudnnFrostBf16Config,
    CudnnFrostMxfp8Config,
    CudnnFrostNvfp4Config,
    CudnnFrostMxfp8Mxfp4Config,
    CakeWarpDecodeConfig,
    CudnnGroupedGemmBf16Config,
    CudnnGroupedGemmFp8PerTensorConfig,
    CudnnGroupedGemmMxfp8Config,
    CudnnGroupedGemmNvfp4Config,
    CuteDslConfig,
    FireflyNvfp4Config,
    BatchInvariantBf16Config,
    BatchInvariantW4A16Config,
    BatchInvariantFp8BlockConfig,
    BatchInvariantFp4Config,
    BatchInvariantFp8PerTensorConfig,
    FrostLowLatencyConfig,
    PrimsTsConfig,
    CutlassBf16Config,
    CutlassFp8BlockConfig,
    SpecializedFp8BlockSmallTConfig,
    CutlassFp8PerTensorConfig,
    CutlassHummingConfig,
    CutlassMxfp8Config,
    CutlassMxfp8Mxfp4Config,
    CutlassNvfp4Config,
    CutlassW4A16Config,
    CutlassW4A8Config,
    CuTileBf16Config,
    CuTileFp8PerTensorBf16Config,
    CuTileFp8PerTensorConfig,
    CuTileMxfp4Bf16Config,
    CuTileMxfp4Config,
    CuTileMxfp4Mxfp8Config,
    CuTileMxfp8Bf16Config,
    CuTileMxfp8Config,
    CuTileNvfp4Bf16Config,
    CuTileNvfp4Config,
    ExecutionConfig,
    ExpertConfig,
    MoEActivationPack,
    MoEConfig,
    MoEFinalizeConfig,
    MoEWeightPack,
    NVFP44Over6Config,
    NVFP44Over6ErrMode,
    QuantConfig,
    QuantFormat,
    RoutingConfig,
    SM12xFp8Config,
    SpecializedFp8BlockConfig,
    SM12xMxfp8Mxfp4Config,
    SM12xNvfp4Bf16Config,
    SM12xNvfp4Config,
    SpecializedMoEConfig,
    TrtllmBf16Config,
    TrtllmFp4Config,
    TrtllmFp8BlockConfig,
    TrtllmFp8PerTensorConfig,
    TrtllmMxInt4Config,
    W4A16MxFp4LatentConfig,
)
from .layer import MoELayer  # noqa: F401
from .da_runtime import (  # noqa: F401
    trtllm_moe_acquire_da_graph_leases,
    trtllm_moe_da_diagnostics,
    trtllm_moe_release_da_resources,
)
from .runners import (  # noqa: F401
    B12xNvfp4Runner,
    B12xW4A16Runner,
    SpecializedW4A16Runner,
    CakeStepFunRunner,
    CakeWarpDecodeRunner,
    CudnnGroupedGemmBf16Runner,
    CudnnGroupedGemmFp8PerTensorRunner,
    CudnnGroupedGemmMxfp8Runner,
    CudnnGroupedGemmNvfp4Runner,
    CutlassBf16Runner,
    PrimsTsRunner,
    CutlassFp8BlockRunner,
    SpecializedFp8BlockSmallTRunner,
    CutlassFp8PerTensorRunner,
    CutlassHummingRunner,
    CutlassMxfp8Mxfp4Runner,
    CutlassMxfp8Runner,
    CutlassNvfp4Runner,
    CutlassW4A16Runner,
    CutlassW4A8Runner,
    CuTileBf16Runner,
    CuTileFp8PerTensorBf16Runner,
    CuTileFp8PerTensorRunner,
    CuTileMxfp4Bf16Runner,
    CuTileMxfp4Runner,
    CuTileMxfp4Mxfp8Runner,
    CuTileMxfp8Bf16Runner,
    CuTileMxfp8Runner,
    CuTileNvfp4Bf16Runner,
    CuTileNvfp4Runner,
    CuteDslRunner,
    FireflyNvfp4Runner,
    SM80Mxfp4Runner,
    SM80Nvfp4Bf16Runner,
    SM80Nvfp4Runner,
    SM12xFp8Runner,
    SpecializedFp8BlockRunner,
    SM12xMxfp8Mxfp4Runner,
    SM12xNvfp4Bf16Runner,
    SM12xNvfp4Runner,
    TrtllmBf16RoutedRunner,
    TrtllmFp4RoutedRunner,
    TrtllmFp8BlockRunner,
    TrtllmFp8PerTensorRunner,
    TrtllmMxInt4RoutedRunner,
    W4A16MxFp4LatentRunner,
)

# Legacy flat-argument Prims-TS APIs are imported on first use. Keeping them
# lazy prevents a plain ``import flashinfer`` from importing CUTLASS Task
# Scheduling and applying its process-wide WorkTileInfo customization.
_PRIMS_TS_LAZY_EXPORTS = {
    "prims_ts_bf16_moe": ".backends.prims_ts.bf16_op",
    "prims_ts_bf16_moe_partitioned": ".backends.prims_ts.bf16_op",
    "prims_ts_bf16_routed_moe": ".backends.prims_ts.bf16_op",
    "prims_ts_fp8_block_scale_moe": ".backends.prims_ts.fp8_op",
    "prims_ts_fp8_block_scale_moe_partitioned": ".backends.prims_ts.fp8_op",
    "prims_ts_fp8_block_scale_routed_moe": ".backends.prims_ts.fp8_op",
    "prims_ts_fp8_per_tensor_scale_moe": ".backends.prims_ts.fp8_op",
    "prims_ts_fp8_per_tensor_scale_moe_partitioned": ".backends.prims_ts.fp8_op",
    "prims_ts_fp4_block_scale_moe": ".backends.prims_ts.fp4_op",
    "prims_ts_fp4_block_scale_moe_partitioned": ".backends.prims_ts.fp4_op",
    "prims_ts_fp4_block_scale_routed_moe": ".backends.prims_ts.fp4_op",
    "prims_ts_fp4_block_scale_moe_routing_tile_n": ".backends.prims_ts.fp4_op",
}

# Specialized flat ops are likewise imported on first use. Their modules run
# the api-logging decorator and load a trace template at import time, so a
# plain ``import flashinfer`` must not execute them: the MoELayer backend
# registration (W4A16MxFp4LatentConfig in api.py, its runner mapping in
# layer.py) stays eager because it is pure Python with no kernel-side
# imports, while the flat entry point resolves lazily through
# ``__getattr__`` below.
_SPECIALIZED_FLAT_OP_LAZY_EXPORTS = {
    "w4a16_mxfp4_latent_routed_moe": ".w4a16_mxfp4_moe",
}


def __dir__() -> list[str]:
    return sorted(
        set(globals())
        | _PRIMS_TS_LAZY_EXPORTS.keys()
        | _SPECIALIZED_FLAT_OP_LAZY_EXPORTS.keys()
    )


# Other legacy flat-argument APIs (unchanged, not deprecated)
from .core import (
    RoutingInputMode,
    TrtllmMoERoutingMetadata,
    TrtllmMoERoutingMetadataSlot,
    TrtllmMoePaddedWeights,
    convert_to_block_layout,
    cutlass_fused_moe,
    cutlass_fused_moe_workspace_size,
    cake_fused_moe_prepare_workspace,
    gen_cutlass_fused_moe_sm120_module,
    gen_cutlass_fused_moe_sm103_module,
    gen_cutlass_fused_moe_sm100_module,
    gen_cutlass_fused_moe_sm90_module,
    gen_trtllm_gen_fused_moe_sm100_module,
    deinterleave_gated_rows,
    pad_trtllm_moe_weights,
    reorder_rows_for_gated_act_gemm,
    trtllm_fp4_block_scale_moe,
    trtllm_fp4_block_scale_routed_moe,
    split_fp4_moe_weights_by_locality_domain,
    trtllm_fp8_block_scale_moe,
    trtllm_fp8_block_scale_routed_moe,
    trtllm_fp8_per_channel_scale_moe,
    trtllm_fp8_per_channel_scale_routed_moe,
    trtllm_fp8_per_tensor_scale_moe,
    trtllm_fp8_per_tensor_scale_routed_moe,
    trtllm_fused_moe_workspace_size,
    trtllm_moe_allocate_routing_metadata,
    trtllm_moe_allocate_routing_metadata_multi_tile,
    trtllm_fp4_block_scale_moe_routing_tile_n,
    populate_trtllm_moe_routing_metadata_,
    trtllm_bf16_moe,
    trtllm_bf16_routed_moe,
    trtllm_mxint4_block_scale_moe,
    trtllm_mxint4_block_scale_routed_moe,
)

from .prepare import (
    interleave_cute_dsl_moe_weights,
    interleave_moe_scales_for_sm90_mixed_gemm,
    interleave_moe_weights_for_sm90_mixed_gemm,
    prepare_sm80_mxfp4_weights,
    prepare_sm80_nvfp4_weights,
    preprocess_moe_weights_for_sm90_mixed_gemm_humming,
)

from ..tllm_enums import (
    ActivationType,
    Fp8QuantizationType,
    WeightLayout,
    RoutingMethodType,
)

from .alphamoe_sm100 import (  # noqa: F401
    alphamoe_fp8_block_scale_aligned_moe as alphamoe_fp8_block_scale_aligned_moe,
    alphamoe_interleave_gated_weights as alphamoe_interleave_gated_weights,
)

from .fused_routing_dsv3 import (  # noqa: F401
    fused_topk_deepseek as fused_topk_deepseek,
)

from .alphamoe_fused_router import (  # noqa: F401
    AlphaMoERoutePlan as AlphaMoERoutePlan,
    allocate_alphamoe_route_plan as allocate_alphamoe_route_plan,
    alphamoe_fused_router as alphamoe_fused_router,
)

from .kimi_k3_fused_router import (  # noqa: F401
    allocate_kimi_k3_route_plan as allocate_kimi_k3_route_plan,
    kimi_k3_fused_router as kimi_k3_fused_router,
    prepare_kimi_k3_fused_router as prepare_kimi_k3_fused_router,
)

from .hash_topk import (  # noqa: F401
    hash_topk as hash_topk,
)

from .trtllm_gen_routing import (  # noqa: F401
    TrtllmGenRoutingResult as TrtllmGenRoutingResult,
    trtllm_gen_routing as trtllm_gen_routing,
)
from .cudnn_frost_selected import (  # noqa: F401
    cudnn_frost_grouped_gemm1_swiglu,
    cudnn_frost_grouped_gemm1_swiglu_workspace_size,
)

from .alphamoe_nvfp4_sm100 import (  # noqa: F401
    alphamoe_nvfp4_aligned_moe as alphamoe_nvfp4_aligned_moe,
    alphamoe_nvfp4_routed_moe as alphamoe_nvfp4_routed_moe,
    AlphaMoeNvfp4DeferredOutput as AlphaMoeNvfp4DeferredOutput,
    alphamoe_nvfp4_routed_moe_deferred as alphamoe_nvfp4_routed_moe_deferred,
    alphamoe_nvfp4_finalize_deferred as alphamoe_nvfp4_finalize_deferred,
    prepare_nvfp4_w1_scales as prepare_nvfp4_w1_scales,
    prepare_nvfp4_w1_data as prepare_nvfp4_w1_data,
    prepare_nvfp4_w2_data as prepare_nvfp4_w2_data,
    prepare_nvfp4_w2_data_k256 as prepare_nvfp4_w2_data_k256,
    prepare_nvfp4_w2_scales_k256 as prepare_nvfp4_w2_scales_k256,
    prepare_nvfp4_w1_gate_up_data as prepare_nvfp4_w1_gate_up_data,
    prepare_nvfp4_w1_gate_up_scales as prepare_nvfp4_w1_gate_up_scales,
    prepare_nvfp4_w2_scales as prepare_nvfp4_w2_scales,
)

from .bgmv_moe import (  # noqa: F401
    BGMVMoECakePlan as BGMVMoECakePlan,
    BGMVMoEPortablePlan as BGMVMoEPortablePlan,
    bgmv_moe as bgmv_moe,
    bgmv_moe_shrink as bgmv_moe_shrink,
    bgmv_moe_expand as bgmv_moe_expand,
    fill_w_ptr as fill_w_ptr,
    has_bgmv_moe as has_bgmv_moe,
    prepare_bgmv_moe as prepare_bgmv_moe,
)
from .moe_lora_delta import (  # noqa: F401
    bgmv_moe_gemm1_lora_delta as bgmv_moe_gemm1_lora_delta,
    bgmv_moe_gemm2_lora_delta as bgmv_moe_gemm2_lora_delta,
)
from .monomoe import (  # noqa: F401
    mono_moe as mono_moe,
    has_monomoe as has_monomoe,
    alloc_scratchpad as alloc_scratchpad,
    get_scratchpad_size_bytes as get_scratchpad_size_bytes,
    interleave_for_tma_wgmma_up as interleave_for_tma_wgmma_up,
)

# CuteDSL MoE APIs (conditionally imported if cute_dsl available)
try:
    from .cute_dsl import (
        cute_dsl_fused_moe,
        CuteDslMoEWrapper,
        cute_dsl_fused_moe_nvfp4,
        cute_dsl_fused_moe_mxfp8_mxfp4,
        CuteDslMxfp8Mxfp4MoEWrapper,
        b12x_fused_moe,
        B12xMoEWrapper,
        cute_dsl_fused_moe_bf16,
        CuteDslBf16MoEWrapper,
        cute_dsl_sm12x_moe_gemm_fp8,
        cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4,
        cute_dsl_sm12x_fc1_act_fp8,
        cute_dsl_sm12x_fc1_act_mxfp8_mxfp4,
        cute_dsl_sm12x_fc1_act_q1_fp8,
        cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4,
        cute_dsl_sm12x_fc2_finalize_fp8,
        cute_dsl_sm12x_fc2_finalize_mxfp8_mxfp4,
    )
    from .multi_head_latent_moe import (
        MultiHeadLatentMoELayer,
        MultiHeadLatentMoELayerWeights,
        MultiHeadLatentMoEWeights,
        compute_modality_runs,
        multi_head_latent_moe,
        prepare_multi_head_latent_moe_weights,
    )

    _cute_dsl_available = True
except ImportError:
    _cute_dsl_available = False


def __getattr__(name: str):
    module_name = _PRIMS_TS_LAZY_EXPORTS.get(
        name
    ) or _SPECIALIZED_FLAT_OP_LAZY_EXPORTS.get(name)
    if module_name is not None:
        value = getattr(importlib.import_module(module_name, __name__), name)
        globals()[name] = value
        return value
    if name == "CuteDslNvfp4Runner":
        warnings.warn(
            "CuteDslNvfp4Runner is deprecated; use CuteDslRunner instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return CuteDslRunner
    if name == "BGMVMoEBlackwellPlan":
        warnings.warn(
            "BGMVMoEBlackwellPlan is deprecated; use BGMVMoECakePlan instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return BGMVMoECakePlan
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ColonelsBf16Config",
    "ColonelsFp8BlockConfig",
    "ColonelsTactic",
    "ClampedReLU2",
    "get_colonels_tactics",
    "alphamoe_fp8_block_scale_aligned_moe",
    "alphamoe_interleave_gated_weights",
    # Typed activation values
    "ActivationConfig",
    "GELU",
    "SwiGLU",
    "SiTU",
    "GeGLU",
    "ReLU",
    "ReLU2",
    "SiLU",
    "GeGLUTanh",
    "SwiGLUStep",
    "PowLU",
    "Identity",
    # Unified configs, packs, and runners
    "B12xNvfp4Config",
    "B12xNvfp4Runner",
    "B12xW4A16Config",
    "B12xW4A16Runner",
    "SM80Nvfp4Bf16Config",
    "SM80Nvfp4Bf16Runner",
    "SM80Nvfp4Config",
    "SM80Nvfp4Runner",
    "SM80Mxfp4Config",
    "SM80Mxfp4Runner",
    "SpecializedW4A16Config",
    "SpecializedW4A16Runner",
    "BackendOptions",
    "CakeStepFunConfig",
    "CudnnFrostBf16Config",
    "CudnnFrostMxfp8Config",
    "CudnnFrostNvfp4Config",
    "CudnnFrostMxfp8Mxfp4Config",
    "CakeWarpDecodeConfig",
    "CakeStepFunRunner",
    "CakeWarpDecodeRunner",
    "PrimsTsConfig",
    "PrimsTsRunner",
    "CudnnGroupedGemmBf16Config",
    "CudnnGroupedGemmBf16Runner",
    "CudnnGroupedGemmFp8PerTensorConfig",
    "CudnnGroupedGemmFp8PerTensorRunner",
    "CudnnGroupedGemmMxfp8Config",
    "CudnnGroupedGemmMxfp8Runner",
    "CudnnGroupedGemmNvfp4Config",
    "CudnnGroupedGemmNvfp4Runner",
    "CuteDslConfig",
    "FireflyNvfp4Config",
    "BatchInvariantBf16Config",
    "BatchInvariantW4A16Config",
    "BatchInvariantFp8BlockConfig",
    "BatchInvariantFp4Config",
    "BatchInvariantFp8PerTensorConfig",
    "FrostLowLatencyConfig",
    "CutlassBf16Config",
    "CutlassBf16Runner",
    "CutlassFp8BlockConfig",
    "CutlassFp8BlockRunner",
    "CutlassFp8PerTensorConfig",
    "CutlassFp8PerTensorRunner",
    "CutlassHummingConfig",
    "CutlassHummingRunner",
    "CutlassMxfp8Config",
    "CutlassMxfp8Mxfp4Config",
    "CutlassMxfp8Mxfp4Runner",
    "CutlassMxfp8Runner",
    "CutlassNvfp4Config",
    "CutlassNvfp4Runner",
    "CutlassW4A16Config",
    "CutlassW4A16Runner",
    "W4A16MxFp4LatentConfig",
    "W4A16MxFp4LatentRunner",
    "CutlassW4A8Config",
    "CutlassW4A8Runner",
    "CuTileBf16Config",
    "CuTileBf16Runner",
    "CuTileFp8PerTensorBf16Config",
    "CuTileFp8PerTensorBf16Runner",
    "CuTileFp8PerTensorConfig",
    "CuTileFp8PerTensorRunner",
    "CuTileMxfp4Bf16Config",
    "CuTileMxfp4Bf16Runner",
    "CuTileMxfp4Config",
    "CuTileMxfp4Runner",
    "CuTileMxfp4Mxfp8Config",
    "CuTileMxfp4Mxfp8Runner",
    "CuTileMxfp8Bf16Config",
    "CuTileMxfp8Bf16Runner",
    "CuTileMxfp8Config",
    "CuTileMxfp8Runner",
    "CuTileNvfp4Bf16Config",
    "CuTileNvfp4Bf16Runner",
    "CuTileNvfp4Config",
    "CuTileNvfp4Runner",
    "ExecutionConfig",
    "ExpertConfig",
    "CuteDslRunner",
    "FireflyNvfp4Runner",
    "CuteDslNvfp4Runner",
    "MoEActivationPack",
    "RoutingInputMode",
    "TrtllmMoERoutingMetadata",
    "TrtllmMoERoutingMetadataSlot",
    "trtllm_moe_allocate_routing_metadata",
    "trtllm_moe_allocate_routing_metadata_multi_tile",
    "trtllm_fp4_block_scale_moe_routing_tile_n",
    "populate_trtllm_moe_routing_metadata_",
    "trtllm_moe_acquire_da_graph_leases",
    "trtllm_moe_da_diagnostics",
    "trtllm_moe_release_da_resources",
    "MoEConfig",
    "MoEFinalizeConfig",
    "MoELayer",
    "MoEWeightPack",
    "TrtllmBf16RoutedRunner",
    "NVFP44Over6Config",
    "NVFP44Over6ErrMode",
    "TrtllmFp4RoutedRunner",
    "TrtllmFp8BlockRunner",
    "TrtllmFp8PerTensorRunner",
    "TrtllmMxInt4RoutedRunner",
    "QuantConfig",
    "QuantFormat",
    "RoutingConfig",
    "SM12xFp8Config",
    "SpecializedFp8BlockConfig",
    "SM12xFp8Runner",
    "SpecializedFp8BlockRunner",
    "SM12xMxfp8Mxfp4Config",
    "SM12xNvfp4Bf16Config",
    "SM12xNvfp4Config",
    "SM12xMxfp8Mxfp4Runner",
    "SM12xNvfp4Bf16Runner",
    "SM12xNvfp4Runner",
    "SpecializedFp8BlockSmallTConfig",
    "SpecializedFp8BlockSmallTRunner",
    "SpecializedMoEConfig",
    "TrtllmBf16Config",
    "TrtllmFp4Config",
    "TrtllmFp8BlockConfig",
    "TrtllmFp8PerTensorConfig",
    "TrtllmMxInt4Config",
    # Legacy flat APIs
    "ActivationType",
    "Fp8QuantizationType",
    "RoutingMethodType",
    "WeightLayout",
    "convert_to_block_layout",
    "cutlass_fused_moe",
    "cutlass_fused_moe_workspace_size",
    "interleave_moe_scales_for_sm90_mixed_gemm",
    "interleave_cute_dsl_moe_weights",
    "interleave_moe_weights_for_sm90_mixed_gemm",
    "prepare_sm80_mxfp4_weights",
    "prepare_sm80_nvfp4_weights",
    "preprocess_moe_weights_for_sm90_mixed_gemm_humming",
    "gen_cutlass_fused_moe_sm120_module",
    "gen_cutlass_fused_moe_sm103_module",
    "gen_cutlass_fused_moe_sm100_module",
    "gen_cutlass_fused_moe_sm90_module",
    "gen_trtllm_gen_fused_moe_sm100_module",
    "deinterleave_gated_rows",
    "pad_trtllm_moe_weights",
    "TrtllmMoePaddedWeights",
    "reorder_rows_for_gated_act_gemm",
    "trtllm_bf16_moe",
    "prims_ts_bf16_moe",
    "prims_ts_bf16_moe_partitioned",
    "prims_ts_bf16_routed_moe",
    "prims_ts_fp4_block_scale_moe",
    "prims_ts_fp4_block_scale_moe_partitioned",
    "prims_ts_fp4_block_scale_routed_moe",
    "prims_ts_fp4_block_scale_moe_routing_tile_n",
    "prims_ts_fp8_block_scale_moe",
    "prims_ts_fp8_block_scale_moe_partitioned",
    "prims_ts_fp8_block_scale_routed_moe",
    "prims_ts_fp8_per_tensor_scale_moe",
    "prims_ts_fp8_per_tensor_scale_moe_partitioned",
    "trtllm_bf16_routed_moe",
    "trtllm_fp4_block_scale_moe",
    "trtllm_fp4_block_scale_routed_moe",
    "split_fp4_moe_weights_by_locality_domain",
    "trtllm_fp8_block_scale_moe",
    "trtllm_fp8_block_scale_routed_moe",
    "trtllm_fp8_per_channel_scale_moe",
    "trtllm_fp8_per_channel_scale_routed_moe",
    "trtllm_fp8_per_tensor_scale_moe",
    "trtllm_fp8_per_tensor_scale_routed_moe",
    "trtllm_fused_moe_workspace_size",
    "trtllm_mxint4_block_scale_moe",
    "trtllm_mxint4_block_scale_routed_moe",
    "fused_topk_deepseek",
    "AlphaMoERoutePlan",
    "allocate_alphamoe_route_plan",
    "alphamoe_fused_router",
    "allocate_kimi_k3_route_plan",
    "kimi_k3_fused_router",
    "prepare_kimi_k3_fused_router",
    "hash_topk",
    "alphamoe_nvfp4_aligned_moe",
    "alphamoe_nvfp4_routed_moe",
    "AlphaMoeNvfp4DeferredOutput",
    "alphamoe_nvfp4_routed_moe_deferred",
    "alphamoe_nvfp4_finalize_deferred",
    "prepare_nvfp4_w1_scales",
    "prepare_nvfp4_w1_data",
    "prepare_nvfp4_w2_data",
    "prepare_nvfp4_w2_data_k256",
    "prepare_nvfp4_w2_scales_k256",
    "prepare_nvfp4_w1_gate_up_data",
    "prepare_nvfp4_w1_gate_up_scales",
    "prepare_nvfp4_w2_scales",
    "TrtllmGenRoutingResult",
    "trtllm_gen_routing",
    "cudnn_frost_grouped_gemm1_swiglu",
    "cudnn_frost_grouped_gemm1_swiglu_workspace_size",
    "bgmv_moe",
    "BGMVMoEBlackwellPlan",
    "BGMVMoECakePlan",
    "BGMVMoEPortablePlan",
    "bgmv_moe_shrink",
    "bgmv_moe_expand",
    "bgmv_moe_gemm1_lora_delta",
    "bgmv_moe_gemm2_lora_delta",
    "fill_w_ptr",
    "has_bgmv_moe",
    "prepare_bgmv_moe",
    "mono_moe",
    "has_monomoe",
    "alloc_scratchpad",
    "get_scratchpad_size_bytes",
    "interleave_for_tma_wgmma_up",
]

# Add CuteDSL exports if available
if _cute_dsl_available:
    __all__ += [
        "cute_dsl_fused_moe",
        "cute_dsl_fused_moe_nvfp4",
        "cute_dsl_fused_moe_mxfp8_mxfp4",
        "CuteDslMoEWrapper",
        "CuteDslMxfp8Mxfp4MoEWrapper",
        "b12x_fused_moe",
        "B12xMoEWrapper",
        "cute_dsl_fused_moe_bf16",
        "CuteDslBf16MoEWrapper",
        "cute_dsl_sm12x_moe_gemm_fp8",
        "cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4",
        "cute_dsl_sm12x_fc1_act_fp8",
        "cute_dsl_sm12x_fc1_act_mxfp8_mxfp4",
        "cute_dsl_sm12x_fc1_act_q1_fp8",
        "cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4",
        "cute_dsl_sm12x_fc2_finalize_fp8",
        "cute_dsl_sm12x_fc2_finalize_mxfp8_mxfp4",
        "MultiHeadLatentMoELayer",
        "MultiHeadLatentMoELayerWeights",
        "MultiHeadLatentMoEWeights",
        "compute_modality_runs",
        "multi_head_latent_moe",
        "prepare_multi_head_latent_moe_weights",
    ]
