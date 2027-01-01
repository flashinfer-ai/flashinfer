from .gemm_base import SegmentGEMMWrapper as SegmentGEMMWrapper
from .gemm_base import bmm_bf16 as bmm_bf16
from .gemm_base import bmm_fp8 as bmm_fp8
from .gemm_base import bmm_mxfp8 as bmm_mxfp8
from .gemm_base import gemm_alpha_beta as gemm_alpha_beta
from .gemm_base import is_mm_bf16_tactic_supported as is_mm_bf16_tactic_supported
from .gemm_base import masked_bmm as masked_bmm
from .gemm_base import masked_scaled_bmm as masked_scaled_bmm
from .gemm_base import mm_bf16 as mm_bf16
from .gemm_base import ragged_bmm as ragged_bmm
from .gemm_base import ragged_block_scaled_bmm as ragged_block_scaled_bmm
from .gemm_base import ragged_scaled_bmm as ragged_scaled_bmm
from .fp4_gelu import mm_fp4_gelu_quantize as mm_fp4_gelu_quantize
from .gemm_base import mm_fp4 as mm_fp4
from .gemm_base import mm_fp8 as mm_fp8
from .gemm_base import mm_mxfp8 as mm_mxfp8
from .gemm_base import mm_tf32 as mm_tf32
from .gemm_base import tgv_gemm_sm100 as tgv_gemm_sm100
from .gemm_base import group_gemm_mxfp4_nt_groupwise as group_gemm_mxfp4_nt_groupwise
from .gemm_base import (
    group_gemm_mxfp8_mxfp4_nt_groupwise as group_gemm_mxfp8_mxfp4_nt_groupwise,
)
from .gemm_base import group_gemm_nvfp4_nt_groupwise as group_gemm_nvfp4_nt_groupwise
from .gemm_base import (
    batch_deepgemm_fp8_nt_groupwise as batch_deepgemm_fp8_nt_groupwise,
)
from .gemm_base import (
    group_deepgemm_fp8_nt_groupwise as group_deepgemm_fp8_nt_groupwise,
)
from .gemm_base import gemm_fp8_nt_blockscaled as gemm_fp8_nt_blockscaled
from .gemm_base import gemm_fp8_nt_groupwise as gemm_fp8_nt_groupwise
from .gemm_base import group_gemm_fp8_nt_groupwise as group_gemm_fp8_nt_groupwise
from .gemm_base import (
    group_gemm_fp8_nt_groupwise_contiguous as group_gemm_fp8_nt_groupwise_contiguous,
)
from .gemm_base import fp8_blockscale_gemm_sm90 as fp8_blockscale_gemm_sm90
from .fp8_blockscale_front import (
    FP8_BLOCKSCALE_GEMM_BACKENDS as FP8_BLOCKSCALE_GEMM_BACKENDS,
)
from .fp8_blockscale_front import fp8_blockscale_gemm as fp8_blockscale_gemm
from .gemm_bf16_fp8 import mm_bf16_fp8 as mm_bf16_fp8
from .gemm_bf16_fp8 import (
    mm_bf16_fp8_workspace_bytes as mm_bf16_fp8_workspace_bytes,
)
from .gemm_bf16_fp8 import mm_fp16_fp8 as mm_fp16_fp8
from .gemm_bf16_fp8 import (
    mm_fp16_fp8_workspace_bytes as mm_fp16_fp8_workspace_bytes,
)
from .cake_grouped_fp8_gemm import (
    PreparedGroupGemmFp8NtGroupwiseContiguous as PreparedGroupGemmFp8NtGroupwiseContiguous,
)
from .cake_grouped_fp8_gemm import (
    prepare_group_gemm_fp8_nt_groupwise_contiguous as prepare_group_gemm_fp8_nt_groupwise_contiguous,
)
from .cake_grouped_fp8_fused_silu_quant import (
    PreparedGroupGemmFp8NtGroupwiseContiguousSiluQuant as PreparedGroupGemmFp8NtGroupwiseContiguousSiluQuant,
)
from .cake_grouped_fp8_fused_silu_quant import (
    prepare_group_gemm_fp8_nt_groupwise_contiguous_silu_quant as prepare_group_gemm_fp8_nt_groupwise_contiguous_silu_quant,
)
from .cake_batch_deepgemm_fp8 import (
    PreparedBatchDeepGemmFp8NtGroupwise as PreparedBatchDeepGemmFp8NtGroupwise,
)
from .cake_batch_deepgemm_fp8 import (
    prepare_batch_deepgemm_fp8_nt_groupwise as prepare_batch_deepgemm_fp8_nt_groupwise,
)
from .kimi_k3_fp8_projection import (
    allocate_kimi_k3_fp8_projection_workspace as allocate_kimi_k3_fp8_projection_workspace,
)
from .kimi_k3_fp8_projection import kimi_k3_fp8_projection as kimi_k3_fp8_projection
from .kimi_k3_fp8_projection import (
    kimi_k3_fp8_projection_launcher as kimi_k3_fp8_projection_launcher,
)
from .kimi_k3_fp8_projection import (
    prepare_kimi_k3_fp8_projection as prepare_kimi_k3_fp8_projection,
)
from .kimi_k3_fp8_projection import (
    prepare_kimi_k3_fp8_projection_weights as prepare_kimi_k3_fp8_projection_weights,
)

from .gemm_bf16_fp4 import (
    mm_bf16_fp4 as mm_bf16_fp4,
    prepare_bf16_fp4_weights as prepare_bf16_fp4_weights,
)
from .gemm_bf16_fp4_gather import gemv_bf16_fp4_gather as gemv_bf16_fp4_gather
from .gemm_mxfp8_mxfp4 import mm_mxfp8_mxfp4 as mm_mxfp8_mxfp4

from .gemm_svdquant import (
    mm_nvfp4_svdquant as mm_nvfp4_svdquant,
    nvfp4_quantize_smooth as nvfp4_quantize_smooth,
    svdquant_linear as svdquant_linear,
)
from .cake_quant_lora_gemm import (
    PreparedNvFp4LoraAdapter as PreparedNvFp4LoraAdapter,
    StaleAdapterError as StaleAdapterError,
    mm_fp8_lora as mm_fp8_lora,
    mm_nvfp4_lora as mm_nvfp4_lora,
    prepare_nvfp4_lora_adapter as prepare_nvfp4_lora_adapter,
)

# Dense PrimsTS FP8/NVFP4 GEMMs are imported lazily enough that installations
# without the experimental CuTe DSL can still import flashinfer.gemm.  The DSL
# is required only when one of these APIs is launched.
from ..prims_ts.gemm import fp4_linear as fp4_linear
from ..prims_ts.gemm import fp4_linear_swiglu as fp4_linear_swiglu
from ..prims_ts.gemm import fp4_qkv_qknorm_rope as fp4_qkv_qknorm_rope
from ..prims_ts.gemm import fp8_linear as fp8_linear
from ..prims_ts.gemm import fp8_linear_swiglu as fp8_linear_swiglu
from ..prims_ts.gemm import fp8_qkv_qknorm_rope as fp8_qkv_qknorm_rope

from .routergemm import (
    mm_M1_16_K6144_N256 as mm_M1_16_K6144_N256,
    mm_M1_16_K7168_N128 as mm_M1_16_K7168_N128,
    mm_M1_16_K7168_N256 as mm_M1_16_K7168_N256,
    mm_M1_16_K7168_N256_bf16 as mm_M1_16_K7168_N256_bf16,
    mm_M1_16_K7168_N384 as mm_M1_16_K7168_N384,
    mm_M1_16_K7168_N384_bf16 as mm_M1_16_K7168_N384_bf16,
    mm_M1_16_K7168_N896 as mm_M1_16_K7168_N896,
    mm_M1_16_K7168_N896_bf16 as mm_M1_16_K7168_N896_bf16,
    tinygemm_bf16 as tinygemm_bf16,
)

# Import CuTe-DSL kernels if available
# Unified GEMM API (design: docs/design_docs/flashinfer_gemm_api.md).
from .api import (
    BackendReport as BackendReport,
    BackendUnsupported as BackendUnsupported,
    CublasGemmConfig as CublasGemmConfig,
    CudnnGemmConfig as CudnnGemmConfig,
    CuteDslGemmConfig as CuteDslGemmConfig,
    CutlassGemmConfig as CutlassGemmConfig,
    DEFAULT_GEMM_BACKENDS as DEFAULT_GEMM_BACKENDS,
    EpilogueConfig as EpilogueConfig,
    ExecutionConfig as ExecutionConfig,
    GemmActivationPack as GemmActivationPack,
    GemmConfig as GemmConfig,
    GemmProblem as GemmProblem,
    GemmWeightPack as GemmWeightPack,
    TrtllmGemmConfig as TrtllmGemmConfig,
    prepare_activations as prepare_activations,
    prepare_weight_pack as prepare_weight_pack,
)
from .layer import GemmLayer as GemmLayer, supported_backends as supported_backends
from .nn import Linear as Linear, gemm as gemm, linear as linear

_cute_dsl_kernels = []
try:
    from flashinfer.cute_dsl.availability import (
        is_cute_dsl_available,
        is_cute_dsl_experimental_available,
        is_rubin_cute_dsl_available,
    )

    if is_cute_dsl_available():
        from .kernels.grouped_gemm_masked_wrapper import (
            grouped_gemm_nt_masked as grouped_gemm_nt_masked,
        )
        from .kernels.grouped_gemm_masked_blackwell import (
            Sm100BlockScaledPersistentDenseGemmKernel as Sm100BlockScaledPersistentDenseGemmKernel,
            create_scale_factor_tensor as create_scale_factor_tensor,
        )
        from .kernels.cute_dsl.low_latency_blockscaled_gemm import (
            LowLatencyBlockscaledGemmKernel as LowLatencyBlockscaledGemmKernel,
        )
        from .kernels.dense_bf16_gemm_direct import (
            DirectTactic as DirectTactic,
        )

        _cute_dsl_kernels = [
            "grouped_gemm_nt_masked",
            "Sm100BlockScaledPersistentDenseGemmKernel",
            "create_scale_factor_tensor",
            "LowLatencyBlockscaledGemmKernel",
            "DirectTactic",
        ]

        if is_cute_dsl_experimental_available():
            from .kernels.dense_bf16_gemm_sm100_splitk import (
                SplitKTactic as SplitKTactic,
            )
            from .kernels.dense_bf16_gemm_warp_splitk import (
                WarpSplitKTactic as WarpSplitKTactic,
            )

            _cute_dsl_kernels.extend(["SplitKTactic", "WarpSplitKTactic"])

        # The SM107 kernel imports cutlass.utils.rubin_helpers at module scope,
        # which only exists from CuTe DSL 4.8. Gate it separately and extend the
        # export list incrementally: sharing the try/except above would let an
        # older DSL take the Blackwell exports down with it.
        if is_rubin_cute_dsl_available():
            from .kernels.grouped_gemm_masked_rubin import (
                Sm107BlockScaledPersistentDenseGemmKernel as Sm107BlockScaledPersistentDenseGemmKernel,
            )

            _cute_dsl_kernels.append("Sm107BlockScaledPersistentDenseGemmKernel")
except ImportError:
    pass

try:
    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    if is_cute_dsl_available():
        from .kernels.dense_blockscaled_gemm_sm120_b12x import (
            Sm120B12xBlockScaledDenseGemmKernel as Sm120B12xBlockScaledDenseGemmKernel,
        )

        _cute_dsl_kernels.append("Sm120B12xBlockScaledDenseGemmKernel")
except ImportError:
    pass

# is_cuda_tile_available is always importable: flashinfer.cutile.cutile_common
# has no cuda.tile imports by design, so this never fails even when cuda-tile is
# absent. Mirrors how is_cute_dsl_available is exported unconditionally
# from flashinfer.cute_dsl.
from ..cutile import (
    is_cuda_tile_available as is_cuda_tile_available,
)

# Do not probe/import cuTile at import time — can create a CUDA context
# (#4889); make_bmm_bf16_tune_cache is resolved lazily below. It stays out of
# __all__ because __getattr__ raises AttributeError when cuTile is missing,
# which would break ``from flashinfer.gemm import *``.
_cuda_tile_kernels = ["is_cuda_tile_available"]


def __getattr__(name: str):
    if name == "make_bmm_bf16_tune_cache":
        try:
            from .kernels.cutile.bmm_bf16_cutile import make_bmm_bf16_tune_cache
        except ImportError as e:
            raise AttributeError(
                f"module {__name__!r} has no attribute {name!r}"
            ) from e
        globals()[name] = make_bmm_bf16_tune_cache
        return make_bmm_bf16_tune_cache
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = (
    [
        "SegmentGEMMWrapper",
        "bmm_bf16",
        "bmm_fp8",
        "bmm_mxfp8",
        "is_mm_bf16_tactic_supported",
        "mm_bf16",
        "mm_fp4",
        "mm_fp8",
        "mm_mxfp8",
        "mm_tf32",
        "tgv_gemm_sm100",
        "group_gemm_mxfp4_nt_groupwise",
        "group_gemm_mxfp8_mxfp4_nt_groupwise",
        "group_gemm_nvfp4_nt_groupwise",
        "batch_deepgemm_fp8_nt_groupwise",
        "group_deepgemm_fp8_nt_groupwise",
        "gemm_fp8_nt_blockscaled",
        "gemm_fp8_nt_groupwise",
        "group_gemm_fp8_nt_groupwise",
        "group_gemm_fp8_nt_groupwise_contiguous",
        "prepare_group_gemm_fp8_nt_groupwise_contiguous",
        "PreparedGroupGemmFp8NtGroupwiseContiguous",
        "prepare_group_gemm_fp8_nt_groupwise_contiguous_silu_quant",
        "PreparedGroupGemmFp8NtGroupwiseContiguousSiluQuant",
        "prepare_batch_deepgemm_fp8_nt_groupwise",
        "PreparedBatchDeepGemmFp8NtGroupwise",
        "allocate_kimi_k3_fp8_projection_workspace",
        "kimi_k3_fp8_projection",
        "kimi_k3_fp8_projection_launcher",
        "prepare_kimi_k3_fp8_projection",
        "prepare_kimi_k3_fp8_projection_weights",
        "fp8_blockscale_gemm_sm90",
        "fp8_blockscale_gemm",
        "FP8_BLOCKSCALE_GEMM_BACKENDS",
        "PreparedNvFp4LoraAdapter",
        "StaleAdapterError",
        "mm_fp8_lora",
        "mm_nvfp4_lora",
        "prepare_nvfp4_lora_adapter",
        "mm_bf16_fp4",
        "prepare_bf16_fp4_weights",
        "gemv_bf16_fp4_gather",
        "mm_mxfp8_mxfp4",
        "fp8_linear",
        "fp8_linear_swiglu",
        "fp8_qkv_qknorm_rope",
        "fp4_linear",
        "fp4_linear_swiglu",
        "fp4_qkv_qknorm_rope",
        "mm_M1_16_K6144_N256",
        "mm_M1_16_K7168_N128",
        "mm_M1_16_K7168_N256",
        "mm_M1_16_K7168_N256_bf16",
        "mm_M1_16_K7168_N384",
        "mm_M1_16_K7168_N384_bf16",
        "mm_M1_16_K7168_N896",
        "mm_M1_16_K7168_N896_bf16",
        "tinygemm_bf16",
        "BackendReport",
        "BackendUnsupported",
        "CublasGemmConfig",
        "CudnnGemmConfig",
        "CuteDslGemmConfig",
        "CutlassGemmConfig",
        "DEFAULT_GEMM_BACKENDS",
        "EpilogueConfig",
        "ExecutionConfig",
        "GemmActivationPack",
        "GemmConfig",
        "GemmLayer",
        "GemmProblem",
        "GemmWeightPack",
        "Linear",
        "TrtllmGemmConfig",
        "gemm",
        "linear",
        "prepare_activations",
        "prepare_weight_pack",
        "supported_backends",
        "mm_bf16_fp8",
        "mm_bf16_fp8_workspace_bytes",
        "mm_fp16_fp8",
        "mm_fp16_fp8_workspace_bytes",
    ]
    + _cute_dsl_kernels
    + _cuda_tile_kernels
)
