"""MoE expert parallelism with split and whole-layer kernel backends.

``backends/mega/kernel/<sm>/`` selects whole-layer implementations and adapts
weights and inputs to the framework interfaces. Split mode selects compute and
communication backends independently under ``backends/split/``.

``kernels/`` groups source implementations by their update owner. Provider
exports keep their recorded revisions and dependencies; ``kernels/flashinfer``
contains implementations maintained here. ``shims/<sm>/`` adapts provider APIs,
prepares workspaces and owns compilation and tuning integration. SM dispatch
belongs to the backend and shim even when a source family supports several SMs.

The layer, modes and core consume backend interfaces. Backends consume shim
package exports or FI-owned implementation APIs. Only shims import provider
source modules. Numerical oracle tests may exercise sources directly. Direct
imports from the removed ``kernel_src`` and ``cute_dsl`` packages must use the
new paths documented in ``docs/design_docs/moe_ep_architecture.md``.

``sm90_routing`` is a pure host routing leaf shared by backends, adapters and
benchmarks. It must not import backend implementations, PyTorch or CUDA.
"""

from __future__ import annotations

import os
from pathlib import Path

from .errors import (
    MoEEpFaultToleranceUnsupportedError,
    MoEEpNotBuiltError,
    MoEEpRankEvictedError,
    MoEEpTransportError,
)
from .algo_knobs import (
    AlgoKnob,
    FleetAlgoKnobAllocator,
    FleetAlgoKnobFaultTolerance,
    FleetAlgoKnobNcclEpConfig,
    FleetAlgoKnobNumChannelsPerRank,
    FleetAlgoKnobNumQpsPerRank,
    FleetAlgoKnobQuantization,
    FleetAlgoKnobRdmaBufferSize,
    FleetAlgoKnobTopologyCapacity,
    HandleAlgoKnobNumReceivedTokens,
    HandleAlgoKnobSplitOperation,
    HandleAlgoKnobTopKWeights,
    HandleAlgoKnobUserStream,
)
from .backends.mega.kernel.sm100.fp8_fp4_bf16_deepgemm import (
    Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig,
    preprocess_mega_weights,
)
from .backends.mega.kernel.sm100.bf16_bf16_bf16_cutedsl import (
    Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig,
    preprocess_mega_weights as preprocess_bf16_cutedsl_mega_weights,
)
from .backends.mega.kernel.sm100.bf16_bf16_bf16_rank_major_cuda import (
    Sm100_Bf16_Bf16_Bf16_RankMajorCuda_MegaMoeConfig,
    preprocess_mega_weights as preprocess_bf16_rank_major_cuda_mega_weights,
)
from .backends.mega.kernel.sm100.bf16_nvfp4_bf16_cutedsl import (
    Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
    preprocess_mega_weights as preprocess_bf16_nvfp4_cutedsl_mega_weights,
)
from .backends.mega.kernel.sm100.mxfp8_mxfp8_bf16_cutedsl import (
    Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    preprocess_mega_weights as preprocess_mxfp8_cutedsl_mega_weights,
)
from .backends.mega.kernel.sm100.mxfp8_mxfp4_bf16_cutedsl import (
    Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
)
from .backends.mega.kernel.sm100.kimi_k3 import Sm100_KimiK3_MegaMoeConfig
from .backends.mega.kernel.sm100.bf16_mxfp8_bf16_cutedsl import (
    Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
)
from .backends.mega.kernel.sm100.nvfp4_nvfp4_bf16_cutedsl import (
    Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
    preprocess_standard_mega_weights as preprocess_nvfp4_cutedsl_mega_weights,
)
from .backends.mega.kernel.sm103.bf16_nvfp4_bf16_cake import (
    Sm103_Bf16_Nvfp4_Bf16_Cake_MegaMoeConfig,
)
from .backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cake import (
    CakePrequantizedMoEWeightsWithSharedExpert,
    Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig,
    TransformedCakeMegaWeights,
    preprocess_mega_weights as preprocess_sm120_mxfp4_mxfp8_cake_mega_weights,
)
from .backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cutedsl import (
    Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    preprocess_mega_weights as preprocess_sm120_mxfp4_mxfp8_cutedsl_mega_weights,
)
from .backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_nosync import (
    Nvfp4MoEWeights,
    Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig,
    preprocess_mega_weights as preprocess_sm120_mxfp4_mxfp8_nosync_mega_weights,
)
from .backends.mega.kernel.sm120.mxfp4_fused_ep import (
    EpWeights as Sm120FusedEpWeights,
    ReturnCodec as Sm120FusedEpReturnCodec,
    Sm120_Mxfp4_FusedEp_MegaMoeConfig,
    UnifiedFusedEpLayer as Sm120UnifiedFusedEpLayer,
    preprocess_mega_weights as preprocess_sm120_mxfp4_fused_ep_mega_weights,
)
from .backends.mega.kernel.sm120.mxfp8_mxfp8_bf16_cutedsl import (
    Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    preprocess_mega_weights as preprocess_sm120_mxfp8_cutedsl_mega_weights,
)
from .backends.mega.kernel.sm120.nvfp4_nvfp4_bf16_cutedsl import (
    Sm120_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
    preprocess_mega_weights as preprocess_sm120_nvfp4_cutedsl_mega_weights,
)
from .backends.mega.kernel.sm90.bf16_bf16_bf16_pull_cutedsl import (
    Sm90_Bf16_Bf16_Bf16_PullCutedsl_MegaMoeConfig,
    preprocess_mega_weights as preprocess_sm90_pull_bf16_mega_weights,
)
from .backends.mega.kernel.sm90.bf16_bf16_bf16_push_cake import (
    Sm90_Bf16_Bf16_Bf16_PushCake_MegaMoeConfig,
    preprocess_mega_weights as preprocess_sm90_push_cake_bf16_mega_weights,
)
from .backends.mega.kernel.sm90.fp8_fp8_bf16_pull_cutedsl import (
    Sm90_Fp8_Fp8_Bf16_PullCutedsl_MegaMoeConfig,
    preprocess_mega_weights as preprocess_sm90_pull_fp8_mega_weights,
)
from .backends.mega.kernel.sm90.fp8_mxfp4_bf16_pull_cutedsl import (
    Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig,
    preprocess_mega_weights as preprocess_sm90_pull_mxfp4_mega_weights,
)
from .backends.mega.kernel.sm90.fp8_int4_bf16_pull_cutedsl import (
    Sm90_Fp8_Int4_Bf16_PullCutedsl_MegaMoeConfig,
    preprocess_mega_weights as preprocess_sm90_pull_int4_mega_weights,
)
from .backends.mega.kernel.sm90.fp8_nvfp4_bf16_pull_cutedsl import (
    Nvfp4WeightPack,
    Sm90_Fp8_Nvfp4_Bf16_PullCutedsl_MegaMoeConfig,
    preprocess_mega_weights as preprocess_sm90_pull_nvfp4_mega_weights,
)
from .backends.mega.kernel.sm90.fp8_fp8_bf16_push_cuda import (
    Sm90_Fp8_Fp8_Bf16_PushCuda_MegaMoeConfig,
    preprocess_mega_weights as preprocess_sm90_push_fp8_mega_weights,
)
from .backends.mega.kernel.sm107.cutedsl_internal import (
    Sm107_Mxfp4_Mxfp4_Bf16_CutedslInternal_MegaMoeConfig,
    Sm107_Mxfp8_Mxfp4_Bf16_CutedslInternal_MegaMoeConfig,
    Sm107_Mxfp8_Mxfp8_Bf16_CutedslInternal_MegaMoeConfig,
    Sm107_Nvfp4_Nvfp4_Bf16_CutedslInternal_MegaMoeConfig,
)
from .backends.mega.kernel.sm107.mxfp4_mxfp4_bf16_cutedsl import (
    Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
)
from .backends.mega.kernel.sm107.mxfp8_mxfp4_bf16_cutedsl import (
    Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
    preprocess_mega_weights as preprocess_sm107_mxfp4_mega_weights,
)
from .backends.mega.kernel.sm107.mxfp8_mxfp8_bf16_cutedsl import (
    Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    preprocess_mega_weights as preprocess_sm107_mxfp8_mega_weights,
)
from .backends.mega.kernel.sm107.nvfp4_nvfp4_bf16_cake import (
    Sm107_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig,
)
from .backends.mega.kernel.sm107.nvfp4_nvfp4_bf16_cutedsl import (
    Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
    preprocess_mega_weights as preprocess_sm107_nvfp4_mega_weights,
)

# Deprecated config-class aliases. Use the SM-qualified classes in new code.
# The old NVFP4 and MXFP8 kernel_name aliases have been removed.
Bf16CutedslMegaMoeConfig = Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig
DeepGemmMegaMoeConfig = Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig
Mxfp8CutedslMegaMoeConfig = Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
Nvfp4CutedslMegaMoeConfig = Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
Sm90PullFp8MegaMoeConfig = Sm90_Fp8_Fp8_Bf16_PullCutedsl_MegaMoeConfig
Sm90PushFp8MegaMoeConfig = Sm90_Fp8_Fp8_Bf16_PushCuda_MegaMoeConfig

from .cake_mxfp8_megamoe_ep16 import (
    CakeMxfp8MegaMoeEp16,
    CakeMxfp8MegaMoeEp16Weights,
    preprocess_cake_mxfp8_megamoe_ep16_weights,
)

# Experimental backend behind the stable MoEEpMegaLayer API (explicit opt-in by
# kernel_name; see flashinfer/experimental/cake_w8a8_megamoe_ep16/README.md).
# The experimental package imports only ``moe_ep`` submodules (``weights``,
# ``config``, ``core.*``), so this import resolves while this package is still
# initializing; its backend module registers through backends/mega/kernel/sm103
# and is lightweight at import time (no tvm-ffi, JIT or NVSHMEM imports).
from ..experimental.cake_w8a8_megamoe_ep16.cake_config import (
    Sm103_Mxfp8_Mxfp8_Bf16_Cake_MegaMoeConfig,
)
from ..experimental.cake_w8a8_megamoe_ep16.cake_weights import (
    TransformedCakeW8a8MegaWeights,
    preprocess_mega_weights as preprocess_sm103_mxfp8_cake_mega_weights,
)
from .config import (
    BootstrapConfig,
    CombineInputParams,
    CombineOutput,
    DispatchInputParams,
    DispatchOutput,
    EpAlgorithm,
    EpLayout,
    FinalizeMode,
    FleetParams,
    HandleParams,
    QuantType,
    Sm100SharedExpertConfig,
)
from .core.bootstrap_utils import (
    bootstrap_comm_group,
    bootstrap_ep_rank_world,
    bootstrap_ep_world_size,
)
from .core.comm.communication import (
    MoEEpCommParams,
    MoEEpCommunication,
    MoEEpDispatchResult,
    available_communication_backends,
    create_communication,
    register_communication,
)
from .core.comm.fleet import Fleet, create_fleet, register_fleet
from .core.comm.handle import Handle
from .core.runtime import (
    bootstrap_moe_ep_runtime,
    ensure_moe_ep_cuda_device,
    finalize_moe_ep_runtime,
)
from .core.validation import (
    MoEEpArchError,
    MoEEpConfigError,
    ensure_bootstrap_dist_validated,
    validate_arch_for_backend,
    validate_bootstrap_process_group_ready,
    validate_bootstrap_world_size,
    validate_fleet_params,
    validate_fleet_weights,
    validate_mega_arch,
    validate_mega_fleet_params,
    validate_mega_forward_inputs,
    validate_split_forward_inputs,
)
from .layer import MoEEpLayer, MoEEpNosyncLayer, NosyncOptions
from .modes import (
    AutoConfig,
    MoEEpAutoLayer,
    MoEEpAutoWorkspace,
    CakeAlltoAllConfig,
    FusedMoeKernelConfig,
    IdentityConfig,
    MegaConfig,
    MoEEpMegaLayer,
    MoEEpMegaWorkspace,
    MoEEpSplitGraphState,
    MoEEpSplitLayer,
    NCCLEPConfig,
    NVLinkOneSidedConfig,
    NVLinkTwoSidedConfig,
    NcclEpConfig,
    NvepConfig,
    SplitConfig,
    SplitKernelContext,
    kernel_requires_weights,
    run_split_kernel,
)
from .tensors import EplbRouting, MoEEpTensors
from .weights import (
    MoEWeightPack,
    PrequantizedMoEWeights,
    UnquantizedMoEWeights,
    dummy_moe_weights,
)

__all__ = [
    "Sm100SharedExpertConfig",
    "Sm100SharedExpertWeights",
    "Sm107SharedExpertConfig",
    "Sm107SharedExpertWeights",
    "AutoConfig",
    "MoEEpAutoLayer",
    "MoEEpAutoWorkspace",
    "AlgoKnob",
    "BootstrapConfig",
    "CakeAlltoAll",
    "CakeAlltoAllConfig",
    "CakeMxfp8MegaMoeEp16",
    "CakeMxfp8MegaMoeEp16Weights",
    "preprocess_cake_mxfp8_megamoe_ep16_weights",
    "Bf16CutedslMegaMoeConfig",
    "Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig",
    "Sm100_Bf16_Bf16_Bf16_RankMajorCuda_MegaMoeConfig",
    "Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig",
    "CombineInputParams",
    "CombineOutput",
    "Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig",
    "DeepGemmMegaMoeConfig",
    "Mxfp8CutedslMegaMoeConfig",
    "Nvfp4CutedslMegaMoeConfig",
    "Sm90PullFp8MegaMoeConfig",
    "Sm90PushFp8MegaMoeConfig",
    "Sm90_Bf16_Bf16_Bf16_PullCutedsl_MegaMoeConfig",
    "Sm90_Bf16_Bf16_Bf16_PushCake_MegaMoeConfig",
    "Sm90_Fp8_Fp8_Bf16_PushCuda_MegaMoeConfig",
    "DispatchInputParams",
    "DispatchOutput",
    "EpAlgorithm",
    "FinalizeMode",
    "EpLayout",
    "Fleet",
    "FleetAlgoKnobAllocator",
    "FleetAlgoKnobNcclEpConfig",
    "FleetAlgoKnobFaultTolerance",
    "FleetAlgoKnobNumChannelsPerRank",
    "FleetAlgoKnobNumQpsPerRank",
    "FleetAlgoKnobQuantization",
    "FleetAlgoKnobRdmaBufferSize",
    "FleetAlgoKnobTopologyCapacity",
    "FleetParams",
    "FusedMoeKernelConfig",
    "Handle",
    "HandleAlgoKnobNumReceivedTokens",
    "HandleAlgoKnobSplitOperation",
    "HandleAlgoKnobTopKWeights",
    "HandleAlgoKnobUserStream",
    "HandleParams",
    "IdentityConfig",
    "MegaConfig",
    "MoEEpArchError",
    "MoEEpCommParams",
    "MoEEpCommunication",
    "MoEEpConfigError",
    "MoEEpDispatchResult",
    "MoEEpFaultToleranceUnsupportedError",
    "MoEEpLayer",
    "MoEEpNosyncLayer",
    "MoEEpMegaLayer",
    "MoEEpMegaWorkspace",
    "MoEEpNotBuiltError",
    "MoEEpRankEvictedError",
    "MoEEpSplitGraphState",
    "MoEEpSplitLayer",
    "MoEEpTransportError",
    "MoEEpTensors",
    "EplbRouting",
    "MoEWeightPack",
    "PrequantizedMoEWeights",
    "UnquantizedMoEWeights",
    "Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig",
    "Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig",
    "Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig",
    "Sm100_KimiK3_MegaMoeConfig",
    "NCCLEPConfig",
    "NVLinkOneSidedAlltoAll",
    "NVLinkOneSidedConfig",
    "NVLinkTwoSidedAlltoAll",
    "NVLinkTwoSidedConfig",
    "NcclEpConfig",
    "Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig",
    "CakePrequantizedMoEWeightsWithSharedExpert",
    "NvepConfig",
    "QuantType",
    "Sm107_Mxfp4_Mxfp4_Bf16_CutedslInternal_MegaMoeConfig",
    "Sm107_Mxfp8_Mxfp4_Bf16_CutedslInternal_MegaMoeConfig",
    "Sm107_Mxfp8_Mxfp8_Bf16_CutedslInternal_MegaMoeConfig",
    "Sm107_Nvfp4_Nvfp4_Bf16_CutedslInternal_MegaMoeConfig",
    "Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig",
    "Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig",
    "Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig",
    "Sm107_Nvfp4_Nvfp4_Bf16_Cake_MegaMoeConfig",
    "Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig",
    "Sm90_Fp8_Fp8_Bf16_PullCutedsl_MegaMoeConfig",
    "Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig",
    "Sm90_Fp8_Nvfp4_Bf16_PullCutedsl_MegaMoeConfig",
    "Sm90_Fp8_Int4_Bf16_PullCutedsl_MegaMoeConfig",
    "Nvfp4WeightPack",
    "Sm103_Bf16_Nvfp4_Bf16_Cake_MegaMoeConfig",
    "Sm103_Mxfp8_Mxfp8_Bf16_Cake_MegaMoeConfig",
    "Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig",
    "Sm120_Mxfp4_Mxfp8_Bf16_Cutedsl_MegaMoeConfig",
    "Nvfp4MoEWeights",
    "Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig",
    "Sm120_Mxfp4_FusedEp_MegaMoeConfig",
    "Sm120FusedEpReturnCodec",
    "Sm120FusedEpWeights",
    "Sm120UnifiedFusedEpLayer",
    "preprocess_sm120_mxfp4_fused_ep_mega_weights",
    "NosyncOptions",
    "Sm120_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig",
    "Sm120_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig",
    "TransformedCakeMegaWeights",
    "TransformedCakeW8a8MegaWeights",
    "SplitConfig",
    "SplitKernelContext",
    "available_backends",
    "available_communication_backends",
    "bootstrap_comm_group",
    "bootstrap_ep_rank_world",
    "bootstrap_ep_world_size",
    "bootstrap_moe_ep_runtime",
    "create_communication",
    "create_fleet",
    "dummy_moe_weights",
    "ensure_bootstrap_dist_validated",
    "ensure_moe_ep_cuda_device",
    "finalize_moe_ep_runtime",
    "have_nccl_ep",
    "have_nixl_ep",
    "kernel_requires_weights",
    "preprocess_mega_weights",
    "preprocess_bf16_cutedsl_mega_weights",
    "preprocess_bf16_rank_major_cuda_mega_weights",
    "preprocess_bf16_nvfp4_cutedsl_mega_weights",
    "preprocess_mxfp8_cutedsl_mega_weights",
    "preprocess_nvfp4_cutedsl_mega_weights",
    "preprocess_sm103_mxfp8_cake_mega_weights",
    "preprocess_sm120_mxfp4_mxfp8_cake_mega_weights",
    "preprocess_sm120_mxfp4_mxfp8_cutedsl_mega_weights",
    "preprocess_sm120_mxfp4_mxfp8_nosync_mega_weights",
    "preprocess_sm120_mxfp8_cutedsl_mega_weights",
    "preprocess_sm120_nvfp4_cutedsl_mega_weights",
    "preprocess_sm107_mxfp4_mega_weights",
    "preprocess_sm107_mxfp8_mega_weights",
    "preprocess_sm107_nvfp4_mega_weights",
    "preprocess_sm90_pull_bf16_mega_weights",
    "preprocess_sm90_pull_fp8_mega_weights",
    "preprocess_sm90_pull_mxfp4_mega_weights",
    "preprocess_sm90_pull_int4_mega_weights",
    "preprocess_sm90_pull_nvfp4_mega_weights",
    "preprocess_sm90_push_cake_bf16_mega_weights",
    "preprocess_sm90_push_fp8_mega_weights",
    "register_communication",
    "register_fleet",
    "run_split_kernel",
    "supports_fault_tolerance",
    "validate_arch_for_backend",
    "validate_bootstrap_process_group_ready",
    "validate_bootstrap_world_size",
    "validate_fleet_params",
    "validate_fleet_weights",
    "validate_mega_arch",
    "validate_mega_fleet_params",
    "validate_mega_forward_inputs",
    "validate_split_forward_inputs",
]


_pkg_dir = Path(__file__).parent
_REBUILD_HINT = (
    "flashinfer.moe_ep transport libs are not built. They build by default;\n"
    "rebuild with:\n"
    "    pip install -e .\n"
    "from the FlashInfer source tree (use BUILD_NIXL_EP=1 to turn missing\n"
    "build deps into hard errors instead of skip-with-warning; libs stage\n"
    "under flashinfer/moe_ep/backends/split/comm/*/_libs/)."
)


def _nccl_libs_dir() -> Path:
    return _pkg_dir / "backends" / "split" / "comm" / "nccl_ep" / "_libs"


def _nixl_libs_dir() -> Path:
    return _pkg_dir / "backends" / "split" / "comm" / "nixl_ep" / "_libs"


def _probe_nccl_ep() -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec("nccl.ep") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _probe_nixl_ep() -> bool:
    libs = _nixl_libs_dir()
    return libs.is_dir() and any(libs.glob("nixl_ep_cpp*.so"))


def have_nccl_ep() -> bool:
    return _probe_nccl_ep()


def have_nixl_ep() -> bool:
    return _probe_nixl_ep()


def available_backends() -> list[str]:
    out: list[str] = []
    if have_nccl_ep():
        out.append("nccl_ep")
    if have_nixl_ep():
        out.append("nixl_ep")
    return out


def supports_fault_tolerance(backend: str) -> bool:
    """True when ``backend`` is built AND can serve the Fleet FT API here.

    Rank masking needs more than the backend being present:

    * ``nccl_ep`` also needs an nccl-extensions whose ``GroupConfig`` carries
      ``enable_mask`` and a libnccl exporting the ``ncclEpMask*`` symbols.
      Both are feature-detected, never version-pinned.
    * ``nixl_ep``'s mask buffer is allocated unconditionally by
      ``update_memory_buffers``, so a staged backend always supports it.

    Never raises — safe to call on a host with no transport at all.
    """
    if backend == "nccl_ep":
        if not have_nccl_ep():
            return False
        try:
            import dataclasses

            import nccl.ep

            from .backends.split.comm.nccl_ep._mask_ffi import mask_ffi

            has_field = "enable_mask" in {
                f.name for f in dataclasses.fields(nccl.ep.GroupConfig)
            }
            return has_field and mask_ffi().available
        except Exception:
            return False
    if backend == "nixl_ep":
        return have_nixl_ep()
    return False


def _require_built(backend: str) -> None:
    probe = {"nccl_ep": _probe_nccl_ep, "nixl_ep": _probe_nixl_ep}.get(backend)
    if probe is None:
        raise ValueError(
            f"unknown moe_ep backend {backend!r}; expected one of nccl_ep, nixl_ep"
        )
    if not probe():
        raise MoEEpNotBuiltError(
            f"moe_ep backend {backend!r} is not built.\n\n{_REBUILD_HINT}"
        )


_set_build_flags = [
    name
    for name in ("BUILD_NVEP", "BUILD_NCCL_EP", "BUILD_NIXL_EP")
    if os.environ.get(name, "").lower() in ("1", "true", "yes", "on")
]
if _set_build_flags and not available_backends():
    import warnings

    warnings.warn(
        f"{'/'.join(_set_build_flags)} was set, but no moe_ep backend "
        f"libraries were found. Check the build log "
        "for pre-flight probe misses (meson/make/nvcc/git on PATH, "
        "ucx/libibverbs via pkg-config, nixl-cu13 / nvidia-nccl-cu13 "
        "wheels importable) or meson/make compile failures.",
        RuntimeWarning,
        stacklevel=2,
    )

from . import backends as _backends  # noqa: E402,F401
from .backends.split.comm.nccl_ep import fleet as _nccl_ep_fleet  # noqa: E402,F401
from .backends.split.comm.nixl_ep import fleet as _nixl_ep_fleet  # noqa: E402,F401
from .backends.split.comm.nvlink_one_sided.communication import (  # noqa: E402
    NVLinkOneSidedAlltoAll,
)
from .backends.split.comm.cake.communication import (  # noqa: E402
    CakeAlltoAll,
)
from .backends.split.comm.nvlink_two_sided.communication import (  # noqa: E402
    NVLinkTwoSidedAlltoAll,
)

from .backends.mega.kernel.sm100.shared_expert import Sm100SharedExpertWeights
from .backends.mega.kernel.sm107.shared_expert import (
    Sm107SharedExpertConfig,
    Sm107SharedExpertWeights,
)
