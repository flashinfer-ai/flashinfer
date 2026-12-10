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

"""
Auto-tuner for CuteDSL block-scaled MoE kernels.

This module provides TunableRunner implementations for CuteDSL MoE kernels,
enabling automatic performance tuning across different GEMM tactics.

Tactic format follows TRT-LLM's style and is architecture-dependent:
- Blackwell (SM100): tactic = (mma_tiler_mn, cluster_shape_mn, raster_along_m)
  for both GEMM1 (Gather + FC1 activation) and GEMM2 (Finalize). A GEMM2
  tactic may carry a 4th element, the store-warp/swizzle epilogue
  (num_c_stage, num_store_warps, swizzle_size[, use_l2_hints]).
- Rubin (SM107): tactic = (mma_tiler, mma_inst_shape, cluster_shape_mn, raster_along_m)

Reference: TensorRT-LLM/tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py
"""

import itertools
import logging
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from ...autotuner import (
    DynamicTensorSpec,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
)
from ...tllm_enums import (
    ActivationType,
    DEFAULT_SWIGLU_ALPHA,
    DEFAULT_SWIGLU_BETA,
    DEFAULT_SWIGLU_LIMIT,
)
from ...utils import get_compute_capability
from ..utils import (
    get_hybrid_num_tokens_buckets,
    map_to_hybrid_bucket_uncapped,
)
from ._inputs_helper import CuteDslMoEInputsHelper
from .blackwell.moe_w4a16 import launch_w4a16_moe
from .blackwell.moe_w4a16_kernel import Sm100W4A16GroupedGemmKernel
from .moe_utils import (
    PRQ_A4_MODES,
    W4A16_CUTE_DSL_MOE_ACTIVATION_TYPES,
    canonicalize_prq_name,
    prq_reduction_size,
    prq_weight_dtype,
    deprecated_alias_property,
    take_deprecated_kwarg,
    normalize_cute_dsl_moe_activation_type,
    rubin_moe_cluster_covers_one_tile,
    validate_cute_dsl_moe_clamped_relu2_config,
    validate_pre_fc2_routing,
    validate_cute_dsl_moe_situ_config,
)

logger = logging.getLogger(__name__)


def _seeded_activation(shapes, dtype, device):
    generator = torch.Generator(device=device).manual_seed(515)
    if dtype is torch.float8_e4m3fn:
        return torch.randn(shapes, device=device, generator=generator).to(dtype)
    return torch.randint(
        0, 256, shapes, dtype=dtype, device=device, generator=generator
    )


# =============================================================================
# Blackwell (SM100) Tactics
# =============================================================================


def get_blackwell_gemm1_valid_tactics(tile_size: int) -> List[Tuple]:
    """Get valid Blackwell tactics for GEMM1 (Gather + SwiGLU Fusion).

    Format: (mma_tiler_mn, cluster_shape_mn, raster_along_m)
    """
    mma_tiler_mn_candidates = [(tile_size, 128), (tile_size, 256)]
    cluster_shape_mn_candidates = [(tile_size // 128, 1)]
    raster_along_m_candidates = [False]

    return [
        (mma_tiler_mn, cluster_shape_mn, raster_along_m)
        for mma_tiler_mn, cluster_shape_mn, raster_along_m in itertools.product(
            mma_tiler_mn_candidates,
            cluster_shape_mn_candidates,
            raster_along_m_candidates,
        )
    ]


def get_blackwell_gemm2_valid_tactics(tile_size: int) -> List[Tuple]:
    """Get valid Blackwell tactics for GEMM2 (Finalize Fusion).

    The finalize kernel's MMA shape must match tile_size because it consumes
    the upstream gemm1 output layout. At tile_size=128 it uses 1-CTA mma_m=128;
    at tile_size=256 it uses 2-CTA mma_m=256 (use_2cta_instrs=True). Returning a
    1-CTA tactic at tile_size=256 yields a layout mismatch and incorrect output
    (bug #3067, fixed upstream by #3171).

    Format: (mma_tiler_mn, cluster_shape_mn, raster_along_m), optionally followed
    by an epilogue (num_c_stage, num_store_warps, swizzle_size[, use_l2_hints]);
    see BLACKWELL_GEMM2_EPILOGUE_CANDIDATES.
    """
    mma_tiler_mn_candidates = [(tile_size, 128), (tile_size, 256)]
    cluster_shape_mn_candidates = [
        (tile_size // 128, 1),
        (tile_size // 128, 2),
    ]
    raster_along_m_candidates = [False]

    tactics: List[Tuple] = [
        (mma_tiler_mn, cluster_shape_mn, raster_along_m)
        for mma_tiler_mn, cluster_shape_mn, raster_along_m in itertools.product(
            mma_tiler_mn_candidates,
            cluster_shape_mn_candidates,
            raster_along_m_candidates,
        )
    ]
    if tile_size == 256:
        tactics += [
            ((256, 256), (2, 1), True, epilogue)
            for epilogue in BLACKWELL_GEMM2_EPILOGUE_CANDIDATES
        ]
    return tactics


# GEMM2 epilogue variants (num_c_stage, num_store_warps, swizzle_size[,
# use_l2_hints]), offered only on the (256, 256) 2-CTA tile with
# raster_along_m=True.
BLACKWELL_GEMM2_EPILOGUE_CANDIDATES: Tuple[Tuple[int, ...], ...] = (
    (1, 0, 2),
    (1, 0, 4),
    (2, 2, 2),
    (2, 2, 4),
    (2, 4, 4),
    (2, 2, 2, True),
    (2, 2, 4, True),
    (2, 4, 4, True),
)


def get_blackwell_moe_valid_tactics() -> List[Tuple]:
    """Get all valid Blackwell MoE tactic combinations.

    Returns: List of (tile_size, gemm1_tactic, gemm2_tactic)
    """
    tactics = []
    # tile_size=256 (2-CTA) is enabled: the gemm1(2-CTA)/gemm2(1-CTA) layout
    # mismatch that caused incorrect results (#3067) is fixed by parameterizing
    # get_blackwell_gemm2_valid_tactics on tile_size (#3171). Mirrors main's
    # get_moe_valid_tactics over VALID_TILE_SIZES.
    for tile_size in VALID_TILE_SIZES:
        gemm1_tactics = get_blackwell_gemm1_valid_tactics(tile_size)
        gemm2_tactics = get_blackwell_gemm2_valid_tactics(tile_size)
        for gemm1_tactic, gemm2_tactic in itertools.product(
            gemm1_tactics, gemm2_tactics
        ):
            tactics.append((tile_size, gemm1_tactic, gemm2_tactic))
    return tactics


def get_w4a8_moe_valid_tactics() -> List[Tuple]:
    """Get the Blackwell tactics for W4A8 mixed-format MoE.

    The mixed finalize kernel also supports N tiles 64 and 192. Keep its
    tactic space distinct so W4A8 does not change W4A4 tuning results.
    GEMM1 N=192 is valid for non-gated activations whose intermediate size is a
    multiple of 192 (GEMM1 has no partial-N-tile store); ``get_valid_tactics``
    filters other configs out through ``can_implement``.
    """
    return [
        (
            tile,
            ((tile, gemm1_n), (tile // 128, 1), False),
            ((tile, gemm2_n), (tile // 128, cluster_n), False),
        )
        for tile, gemm1_n, gemm2_n, cluster_n in itertools.product(
            VALID_TILE_SIZES, (128, 192, 256), (64, 128, 192, 256), (1, 2)
        )
    ]


# Canonical list of tile_sizes the autotuner is allowed to pick.  Used by
# ``CuteDslMoEWrapper`` to size its preallocated kernel-output buffers so
# every tactic in the arch-specific tactic lists can reuse the prealloc,
# regardless of which tile_size the autotuner picks at runtime.  Adding a
# new tile_size here automatically widens the prealloc.
VALID_TILE_SIZES: Tuple[int, ...] = (128, 256)


# =============================================================================
# Rubin (SM107) Tactics
# =============================================================================
# Rubin tactics use 3-tuple mma_tiler/mma_inst_shape and support B-reuse.
# Fixed K dimensions for FP4: mma_tiler_k=256, mma_inst_k=128
#
# Format: (mma_tiler, mma_inst_shape, cluster_shape_mn, raster_along_m)
# where mma_tiler = (M, N, K) and mma_inst_shape = (M', N, K')
def get_rubin_gemm1_valid_tactics(tile_size: int) -> List[Tuple]:
    """Get valid Rubin tactics for GEMM1 (Gather + SwiGLU Fusion).

    Format: (mma_tiler, mma_inst_shape, cluster_shape_mn, raster_along_m)
    """
    mma_tiler_k = 256
    mma_inst_k = 128

    # (mma_tiler_m, mma_inst_m) candidates — B-reuse when tiler_m = 2 * inst_m
    #
    # rubin_moe_cluster_covers_one_tile decides which of these are reachable at
    # a given tile_size: tile_size=128 keeps the 1-CTA 128x128 MMA, while
    # tile_size=256 offers both the 1-CTA B-reuse MMA (cluster (1, 1)) and the
    # 2-CTA 256xN MMA with cluster (2, 1), whose two CTAs share one routing
    # tile. (512, 256) needs tile_size=512, which is not enumerated.
    mma_m_candidates = [
        (128, 128),  # no B-reuse, 1CTA
        (256, 256),  # no B-reuse, 2CTA
        (256, 128),  # B-reuse, 1CTA
        (512, 256),  # B-reuse, 2CTA
    ]
    mma_n_candidates = [128, 256]
    cluster_shape_mn_candidates = [(1, 1), (2, 1)]
    raster_along_m_candidates = [False]

    valid_tactics = []
    for (
        mma_tiler_m,
        mma_inst_m,
    ), mma_n, cluster_shape_mn, raster_along_m in itertools.product(
        mma_m_candidates,
        mma_n_candidates,
        cluster_shape_mn_candidates,
        raster_along_m_candidates,
    ):
        mma_tiler = (mma_tiler_m, mma_n, mma_tiler_k)
        mma_inst_shape = (mma_inst_m, mma_n, mma_inst_k)
        # GEMM1 is a gather GEMM: one cluster must cover exactly one moe_sort
        # tile in the M dimension (mma_tiler_m == tile_size, cluster_shape_m
        # equal to the MMA CTA group size). Smaller mma_tiler_m causes
        # incorrect gather indexing; a cluster over several routing tiles
        # would need rounded/padded routing metadata.
        if not rubin_moe_cluster_covers_one_tile(
            tile_size, mma_tiler, mma_inst_shape, cluster_shape_mn
        ):
            continue

        valid_tactics.append(
            (mma_tiler, mma_inst_shape, cluster_shape_mn, raster_along_m)
        )

    return valid_tactics


def get_rubin_gemm2_valid_tactics(tile_size: int) -> List[Tuple]:
    """Get valid Rubin tactics for GEMM2 (Finalize Fusion).

    Format: (mma_tiler, mma_inst_shape, cluster_shape_mn, raster_along_m)
    """
    mma_tiler_k = 256
    mma_inst_k = 128

    # As in get_rubin_gemm1_valid_tactics, rubin_moe_cluster_covers_one_tile
    # decides which of these are reachable at a given tile_size: tile_size=256
    # offers the 1-CTA B-reuse MMA and the 2-CTA 256xN MMA with cluster (2, 1).
    mma_m_candidates = [
        (128, 128),
        (256, 256),
        (256, 128),
        (512, 256),
    ]
    mma_n_candidates = [128, 256]
    # cluster_shape_n=2 multicasts the A/SFA tile to the two CTAs of a
    # cluster, which compute adjacent N tiles of the same routing tile (1-CTA
    # MMA only: a 2-CTA MMA needs cluster_shape_m == 2). With an odd N tile
    # count the scheduler adds a padding CTA, whose finalize reduction is
    # clipped to the output width. (2, 1) is unreachable at tile_size=128 (it
    # would span two routing tiles).
    cluster_shape_mn_candidates = [(1, 1), (2, 1), (1, 2)]
    raster_along_m_candidates = [False]

    valid_tactics = []
    for (
        mma_tiler_m,
        mma_inst_m,
    ), mma_n, cluster_shape_mn, raster_along_m in itertools.product(
        mma_m_candidates,
        mma_n_candidates,
        cluster_shape_mn_candidates,
        raster_along_m_candidates,
    ):
        mma_tiler = (mma_tiler_m, mma_n, mma_tiler_k)
        mma_inst_shape = (mma_inst_m, mma_n, mma_inst_k)
        # tile_idx_to_expert_idx has one entry per routing tile (tile_size
        # rows). One cluster must cover exactly that routing tile (the
        # mma_tiler_m == tile_size part matches TRT-LLM's enforcement).
        if not rubin_moe_cluster_covers_one_tile(
            tile_size, mma_tiler, mma_inst_shape, cluster_shape_mn
        ):
            continue

        valid_tactics.append(
            (mma_tiler, mma_inst_shape, cluster_shape_mn, raster_along_m)
        )

    return valid_tactics


def get_rubin_moe_valid_tactics() -> List[Tuple]:
    """Get all valid Rubin MoE tactic combinations.

    Returns: List of (tile_size, gemm1_tactic, gemm2_tactic)
    """
    tactics = []
    # tile_size=256 is enabled, mirroring get_blackwell_moe_valid_tactics: the
    # gemm1(2CTA)/gemm2(1CTA) layout mismatch that motivated the restriction
    # (#3067) was fixed by parameterizing the gemm2 candidates on tile_size
    # (#3171), which get_rubin_gemm2_valid_tactics already does.
    for tile_size in VALID_TILE_SIZES:
        gemm1_tactics = get_rubin_gemm1_valid_tactics(tile_size)
        gemm2_tactics = get_rubin_gemm2_valid_tactics(tile_size)
        for gemm1_tactic, gemm2_tactic in itertools.product(
            gemm1_tactics, gemm2_tactics
        ):
            tactics.append((tile_size, gemm1_tactic, gemm2_tactic))
    return tactics


# =============================================================================
# Pre-generated tactic sets
# =============================================================================

ALL_BLACKWELL_MOE_TACTICS = get_blackwell_moe_valid_tactics()
ALL_W4A8_MOE_TACTICS = get_w4a8_moe_valid_tactics()
ALL_RUBIN_MOE_TACTICS = get_rubin_moe_valid_tactics()

# Backwards-compatible alias.  Before the tactic space became
# architecture-dependent, the Blackwell list was simply ALL_MOE_TACTICS.
# Use _get_arch_tactics() for new code.
ALL_MOE_TACTICS = ALL_BLACKWELL_MOE_TACTICS


DEFAULT_BLACKWELL_MOE_TACTIC = (
    128,
    ((128, 128), (1, 1), False),
    ((128, 128), (1, 1), False),
)

DEFAULT_RUBIN_MOE_TACTIC = (
    128,
    ((128, 128, 256), (128, 128, 128), (1, 1), False),
    ((128, 128, 256), (128, 128, 128), (1, 1), False),
)


def canonicalize_w4a8_tactic(tactic: Any) -> Tuple:
    """Canonicalize and validate a W4A8 tactic from Python or JSON."""
    if not isinstance(tactic, (tuple, list)) or len(tactic) != 3:
        raise ValueError("tactic must be (tile_size, gemm1_tactic, gemm2_tactic)")

    def as_tuple(value: Any) -> Any:
        if isinstance(value, (tuple, list)):
            return tuple(as_tuple(item) for item in value)
        return value

    result = as_tuple(tactic)
    if result not in ALL_W4A8_MOE_TACTICS:
        raise ValueError(f"unsupported W4A8 MoE tactic: {result!r}")
    return result


# =============================================================================
# Tactic parameter extraction
# =============================================================================


def _is_rubin_tactic(tactic: Tuple) -> bool:
    """Detect whether a tactic is Rubin format by checking sub-tactic length.

    Blackwell sub-tactic: (mma_tiler_mn, cluster_shape_mn, raster_along_m) — 3 elements
    Rubin sub-tactic: (mma_tiler, mma_inst_shape, cluster_shape_mn, raster_along_m) — 4 elements
    """
    _, gemm1_tactic, _ = tactic
    return len(gemm1_tactic) == 4


def _extract_tactic_params(tactic: Tuple) -> Dict[str, Any]:
    """Extract parameters from a MoE tactic tuple.

    Handles both Blackwell and Rubin formats transparently.

    Returns:
        Dictionary with all tactic parameters. For Rubin tactics, includes
        'gemm1_mma_tiler', 'gemm1_mma_inst_shape', etc. in addition to
        the standard keys.
    """
    tile_size, gemm1_tactic, gemm2_tactic = tactic

    if _is_rubin_tactic(tactic):
        (
            gemm1_mma_tiler,
            gemm1_mma_inst_shape,
            gemm1_cluster_shape_mn,
            gemm1_raster_along_m,
        ) = gemm1_tactic
        (
            gemm2_mma_tiler,
            gemm2_mma_inst_shape,
            gemm2_cluster_shape_mn,
            gemm2_raster_along_m,
        ) = gemm2_tactic
        return {
            "tile_size": tile_size,
            "is_rubin": True,
            "gemm1_mma_tiler_mn": (gemm1_mma_tiler[0], gemm1_mma_tiler[1]),
            "gemm1_cluster_shape_mn": gemm1_cluster_shape_mn,
            "gemm1_raster_along_m": gemm1_raster_along_m,
            "gemm1_mma_tiler": gemm1_mma_tiler,
            "gemm1_mma_inst_shape": gemm1_mma_inst_shape,
            "gemm2_mma_tiler_mn": (gemm2_mma_tiler[0], gemm2_mma_tiler[1]),
            "gemm2_cluster_shape_mn": gemm2_cluster_shape_mn,
            "gemm2_raster_along_m": gemm2_raster_along_m,
            "gemm2_mma_tiler": gemm2_mma_tiler,
            "gemm2_mma_inst_shape": gemm2_mma_inst_shape,
            "gemm2_epilogue": None,
        }
    else:
        gemm1_mma_tiler_mn, gemm1_cluster_shape_mn, gemm1_raster_along_m = gemm1_tactic
        (
            gemm2_mma_tiler_mn,
            gemm2_cluster_shape_mn,
            gemm2_raster_along_m,
            *gemm2_extra,
        ) = gemm2_tactic
        return {
            "tile_size": tile_size,
            "is_rubin": False,
            "gemm1_mma_tiler_mn": gemm1_mma_tiler_mn,
            "gemm1_cluster_shape_mn": gemm1_cluster_shape_mn,
            "gemm1_raster_along_m": gemm1_raster_along_m,
            "gemm1_mma_tiler": None,
            "gemm1_mma_inst_shape": None,
            "gemm2_mma_tiler_mn": gemm2_mma_tiler_mn,
            "gemm2_cluster_shape_mn": gemm2_cluster_shape_mn,
            "gemm2_raster_along_m": gemm2_raster_along_m,
            "gemm2_mma_tiler": None,
            "gemm2_mma_inst_shape": None,
            "gemm2_epilogue": tuple(gemm2_extra[0]) if gemm2_extra else None,
        }


def _get_arch_tactics() -> List[Tuple]:
    """Return the tactic list appropriate for the current GPU architecture."""
    if not torch.cuda.is_available():
        return ALL_BLACKWELL_MOE_TACTICS
    major, minor = get_compute_capability(torch.device("cuda"))
    if major == 10 and minor == 7:
        return ALL_RUBIN_MOE_TACTICS
    return ALL_BLACKWELL_MOE_TACTICS


def _get_default_tactic() -> Tuple:
    """Return the default tactic for the current GPU architecture."""
    if not torch.cuda.is_available():
        return DEFAULT_BLACKWELL_MOE_TACTIC
    major, minor = get_compute_capability(torch.device("cuda"))
    if major == 10 and minor == 7:
        return DEFAULT_RUBIN_MOE_TACTIC
    return DEFAULT_BLACKWELL_MOE_TACTIC


# =============================================================================
# TunableRunner
# =============================================================================


class CuteDslFusedMoERunner(TunableRunner):
    """TunableRunner for CuteDSL W4A4 and W4A8 MoE kernels.

    This runner enables auto-tuning of the W4A4 and W4A8 MoE pipelines by
    trying different combinations of GEMM tactics.

    Tactic format follows TRT-LLM style:
        (tile_size, gemm1_tactic, gemm2_tactic)
    where:
        - tile_size: 128 or 256
        - gemm1_tactic: (mma_tiler_mn, cluster_shape_mn, raster_along_m)
        - gemm2_tactic: (mma_tiler_mn, cluster_shape_mn, raster_along_m)

    Input tensor indices (for dynamic_tensor_specs):
        0: x (num_tokens, hidden_size//2) - FP4 packed input
        1: x_sf (num_tokens, hidden_size//sf_vec_size) - input scale factors
        2: token_selected_experts (num_tokens, top_k) - expert assignments
        3: token_final_scales (num_tokens, top_k) - routing weights
        4-10: weight tensors (fixed size, don't depend on num_tokens)
        11: moe_output, or per_token_scale when per-token activation is enabled
        12: moe_output when per-token activation is enabled

    Args:
        forward_impl: The actual MoE implementation function.
        num_experts: Total number of experts.
        top_k: Number of experts selected per token.
        num_local_experts: Number of local experts (for expert parallelism).
        local_expert_offset: Starting expert index for this partition.
        use_fused_finalize: Whether to use fused finalize (default: True).
        output_dtype: Output data type (default: torch.bfloat16).
        use_per_token_activation: Whether inputs include per-token row scales
            for GEMM1.
        use_cuda_graph: Whether autotuning profiles CUDA Graph replay.
        localized_weights: Optional per-locality-domain weight shards.
        localized_streams: One green-context stream per localized shard.
        localized_sm_count: SM count assigned to each localized shard.
        localized_memset_stream: Optional stream used to overlap output zeroing.
        situ_beta: When set with ActivationType.Swiglu, use the SiTU gate.
        situ_linear_beta: Optional SiTU tanh clamp for the up branch.
        clamped_relu2_limit: One-element float32 CUDA tensor holding the
            ActivationType.ClampedRelu2 limit (required with it, rejected
            otherwise). Kept as a runner attribute like the other activation
            parameters and read by the kernel at runtime, so its value is not
            part of the cache key; the activation type is.

    Also supports Rubin (SM107): tactic format is architecture-dependent —
    see _extract_tactic_params.
    """

    def __init__(
        self,
        forward_impl: Callable,
        num_experts: int,
        top_k: int,
        num_local_experts: int,
        local_expert_offset: int = 0,
        use_fused_finalize: bool = True,
        output_dtype: torch.dtype = torch.bfloat16,
        enable_pdl: bool = True,
        activation_type: int = ActivationType.Swiglu.value,
        swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
        swiglu_beta: float = DEFAULT_SWIGLU_BETA,
        swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
        situ_beta: Optional[float] = None,
        situ_linear_beta: Optional[float] = None,
        clamped_relu2_limit: Optional[torch.Tensor] = None,
        use_per_token_activation: bool = False,
        quant_mode: str = "w4a4",
        use_cuda_graph: bool = False,
        localized_weights: Optional[list] = None,
        localized_streams: Optional[list] = None,
        localized_sm_count: Optional[int] = None,
        localized_memset_stream: Optional[torch.cuda.Stream] = None,
        swap_ab: bool = False,
        routing_weights_before_fc2: bool = False,
        localized_options: Optional[dict] = None,
        prq1_codebook: str = "dual32",
        nrv1_codebook: Optional[str] = None,
    ):
        prq1_codebook = take_deprecated_kwarg(
            "nrv1_codebook", nrv1_codebook, "prq1_codebook", prq1_codebook, "dual32"
        )
        activation_type, gated = normalize_cute_dsl_moe_activation_type(activation_type)
        validate_cute_dsl_moe_clamped_relu2_config(activation_type, clamped_relu2_limit)
        validate_cute_dsl_moe_situ_config(activation_type, situ_beta, situ_linear_beta)
        quant_mode = canonicalize_prq_name(quant_mode.lower(), "quant_mode")
        if quant_mode not in ("w4a4", "w4a8", "mxfp8", *PRQ_A4_MODES):
            raise ValueError(f"unsupported CuTe-DSL quant_mode {quant_mode!r}")
        if quant_mode in PRQ_A4_MODES and (not swap_ab or use_per_token_activation):
            raise ValueError(
                f"quant_mode={quant_mode!r} requires swap_ab=True and per-tensor scales"
            )
        if quant_mode in ("w4a8", "mxfp8") and use_per_token_activation:
            raise ValueError(
                f"per-token activation scaling is not supported for {quant_mode}"
            )
        if localized_weights is not None and quant_mode not in ("w4a4", "mxfp8"):
            raise ValueError(
                "localized runner supports quant_mode='w4a4' and 'mxfp8' only"
            )
        validate_pre_fc2_routing(
            routing_weights_before_fc2,
            quant_mode,
            activation_type,
            output_dtype,
            swap_ab,
            per_token_scale=use_per_token_activation,
            localized_weights=localized_weights is not None,
        )
        self.routing_weights_before_fc2 = routing_weights_before_fc2
        self.forward_impl = forward_impl
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_local_experts = num_local_experts
        self.local_expert_offset = local_expert_offset
        self.use_fused_finalize = use_fused_finalize
        self.output_dtype = output_dtype
        self.enable_pdl = enable_pdl
        self.activation_type = activation_type
        self.gated = gated
        self.swiglu_alpha = swiglu_alpha
        self.swiglu_beta = swiglu_beta
        self.swiglu_limit = swiglu_limit
        self.situ_beta = situ_beta
        self.situ_linear_beta = situ_linear_beta
        self.clamped_relu2_limit = clamped_relu2_limit
        self.use_per_token_activation = use_per_token_activation
        self.quant_mode = quant_mode
        self.swap_ab = swap_ab
        # PRQ1 seed expansion ("dual32" or "lcg64"); see cute_dsl_fused_moe.
        # Other quant modes keep the neutral "dual32" (no codebook tag in the keys).
        if prq1_codebook not in ("lcg64", "dual32"):
            raise ValueError(f"Unsupported PRQ1 codebook {prq1_codebook!r}")
        self.prq1_codebook = prq1_codebook if quant_mode == "prq1_w1a4" else "dual32"
        self.use_cuda_graph = use_cuda_graph
        self.localized_weights = localized_weights
        self.localized_streams = localized_streams
        self.localized_sm_count = localized_sm_count
        self.localized_memset_stream = localized_memset_stream
        self.localized_options = localized_options

        if localized_weights is not None and (
            len(localized_weights) != 2
            or localized_streams is None
            or len(localized_streams) != len(localized_weights)
            or localized_sm_count is None
        ):
            raise ValueError(
                "localized runner requires exactly two weight shards, one stream "
                "per shard, and localized_sm_count"
            )

        # Helper that builds a deterministic balanced approx-max-load
        # assignment for token_selected_experts during autotune profiling.
        # See _inputs_helper.py for rationale -- the random tensor_initializer
        # for input #2 produces non-deterministic and unrealistic per-expert
        # load distributions, biasing autotune picks at marginal cells.
        self._inputs_helper = CuteDslMoEInputsHelper(
            num_experts, top_k, num_local_experts, local_expert_offset
        )

        # Instance-level so dummy expert IDs span all local experts
        # (randint(0, num_experts)) for realistic profiling.
        self.tuning_config = TuningConfig(
            dynamic_tensor_specs=(
                DynamicTensorSpec(
                    input_idx=(0, 1, 2, 3, 11)
                    + ((12,) if use_per_token_activation else ()),
                    dim_idx=(0,) * (6 if use_per_token_activation else 5),
                    # Bare callables: autotuner adapts the bucket set to
                    # the actual input dim (matches the
                    # _FP8_GEMM_SM100_TUNING_CONFIG pattern in
                    # `gemm/gemm_base.py`).
                    gen_tuning_buckets=get_hybrid_num_tokens_buckets,
                    map_to_tuning_buckets=map_to_hybrid_bucket_uncapped,
                ),
            ),
            # Per-input initializer closures, keyed by input index. Indices
            # match input_idx above: 11 is per_token_scale when per-token
            # activation is enabled (else moe_output), 12 is moe_output.
            tensor_initializers=(
                # 0: x — packed FP4 or MXFP8 activation. Seeded
                # for cross-process determinism of autotune picks
                # (matches trt-llm's seed=515 convention).
                (
                    0,
                    _seeded_activation,
                ),
                # 1: x_sf — FP8 scale factors (uint8). Seeded.
                (
                    1,
                    lambda shapes, dtype, device: torch.randint(
                        1,
                        128,
                        shapes,
                        dtype=torch.uint8,
                        device=device,
                        generator=torch.Generator(device=device).manual_seed(515),
                    ),
                ),
                # 2: token_selected_experts — output is overwritten
                # by inputs_pre_hook (CuteDslMoEInputsHelper), but
                # seed the initializer too in case the hook is ever
                # disabled.
                (
                    2,
                    lambda shapes, dtype, device: torch.randint(
                        0,
                        max(num_experts, 1),
                        shapes,
                        dtype=torch.int32,
                        device=device,
                        generator=torch.Generator(device=device).manual_seed(515),
                    ),
                ),
                # 3: token_final_scales — softmax-normalized. Seeded.
                (
                    3,
                    lambda shapes, dtype, device: torch.softmax(
                        torch.randn(
                            shapes,
                            device=device,
                            generator=torch.Generator(device=device).manual_seed(515),
                        ),
                        dim=-1,
                    ).to(torch.float32),
                ),
                *(
                    [
                        # 11: per_token_scale — ones.
                        (
                            11,
                            lambda shapes, dtype, device: torch.ones(
                                shapes, dtype=torch.float32, device=device
                            ),
                        ),
                        # 12: moe_output — empty.
                        (
                            12,
                            lambda shapes, dtype, device: torch.empty(
                                shapes, dtype=dtype, device=device
                            ),
                        ),
                    ]
                    if use_per_token_activation
                    else [
                        # 11: moe_output — empty.
                        (
                            11,
                            lambda shapes, dtype, device: torch.empty(
                                shapes, dtype=dtype, device=device
                            ),
                        )
                    ]
                ),
            ),
            inputs_pre_hook=self._inputs_helper.inputs_pre_hook,
            # Cold-L2 measurement matches TRT-LLM's
            # CuteDslFusedMoERunner.tuning_config; flushing L2
            # between profile iterations yields autotune timings
            # representative of production cold-cache conditions.
            use_cold_l2_cache=True,
            use_cuda_graph=use_cuda_graph,
        )

    def _localization_signature(self) -> tuple:
        if self.localized_weights is None:
            return ()
        shard_shapes = tuple(
            (
                tuple(shard["w1_weight"].shape),
                tuple(shard["w2_weight"].shape),
            )
            for shard in self.localized_weights
        )
        options = self.localized_options or {}
        return (
            "localized",
            self.localized_sm_count,
            shard_shapes,
            self.localized_memset_stream is not None,
            options.get("fc2_split", "n"),
            options.get("fc2_accumulator", "float32"),
            options.get("output_memset", "overlap_fc1"),
        )

    def __hash__(self):
        return hash(
            (
                self.num_experts,
                self.top_k,
                self.num_local_experts,
                self.local_expert_offset,
                self.use_fused_finalize,
                self.output_dtype,
                int(self.activation_type),
                self.swiglu_alpha,
                self.swiglu_beta,
                self.swiglu_limit,
                self.situ_beta,
                self.situ_linear_beta,
                self.use_per_token_activation,
                self.quant_mode,
                self.use_cuda_graph,
                self._localization_signature(),
            )
            + (("swap_ab",) if self.swap_ab else ())
            + (
                ("routing_weights_before_fc2",)
                if self.routing_weights_before_fc2
                else ()
            )
            + ((self.prq1_codebook,) if self.prq1_codebook != "dual32" else ())
        )

    nrv1_codebook = deprecated_alias_property("nrv1_codebook", "prq1_codebook")

    def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
        # No local_expert_offset: EP ranks must share persisted entries (#6082).
        extras: tuple[Any, ...] = (
            self.quant_mode,
            int(self.activation_type),
            self.swiglu_alpha,
            self.swiglu_beta,
            self.swiglu_limit,
            self.situ_beta,
            self.situ_linear_beta,
            self.num_experts,
            self.use_fused_finalize,
            self.output_dtype,
            self.enable_pdl,
        )
        if self.routing_weights_before_fc2:
            extras += ("routing_weights_before_fc2",)
        if self.swap_ab:
            extras += ("swap_ab",)
        if self.use_cuda_graph:
            extras += ("cuda_graph",)
        if self.prq1_codebook != "dual32":
            extras += (self.prq1_codebook,)
        return extras + self._localization_signature()

    def _weights_for_tuning(
        self, inputs: List[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.localized_weights is None:
            return inputs[4], inputs[8]
        shard = self.localized_weights[0]
        return shard["w1_weight"], shard["w2_weight"]

    def get_valid_tactics(  # type: ignore[override]
        self,
        inputs: List[torch.Tensor],
        profile: OptimizationProfile,
    ) -> List[Tuple[Any, ...]]:
        """Return valid tactics filtered by can_implement checks.

        Validates each candidate tactic against both GEMM1 and GEMM2 kernel
        can_implement methods using the actual problem dimensions from inputs.
        Supports both Blackwell and Rubin architectures.
        """
        if self.routing_weights_before_fc2:
            return [DEFAULT_BLACKWELL_MOE_TACTIC]
        if self.swap_ab:
            from .blackwell.moe_swap_ab_tuner import get_valid_swap_ab_tactics

            return get_valid_swap_ab_tactics(self, inputs)

        import cutlass
        from ...cute_dsl.utils import torch_to_cutlass_dtype
        from .moe_utils import get_max_num_permuted_tokens

        x = inputs[0]
        w1_weight, w2_weight = self._weights_for_tuning(inputs)

        gated = self.gated
        num_tokens = x.shape[0]
        # MXFP8 activations (E4M3 + E8M0, block 32) in both the W4A8 and MXFP8 modes.
        is_mxfp8 = self.quant_mode in ("w4a8", "mxfp8")
        hidden_size = x.shape[1] * (1 if is_mxfp8 else 2)
        num_local_experts = w1_weight.shape[0]
        # Gated SwiGLU fuses gate+up (2*intermediate rows); non-gated ReLU^2
        # has a single intermediate-row projection.
        gemm1_n = w1_weight.shape[1]
        intermediate_size = gemm1_n // 2 if gated else gemm1_n
        gemm2_n = w2_weight.shape[1]
        # Packed FP4 weights hold two elements per byte; MXFP8 weights one.
        gemm2_k = w2_weight.shape[2] * (1 if self.quant_mode == "mxfp8" else 2)

        a_dtype = cutlass.Float8E4M3FN if is_mxfp8 else cutlass.Float4E2M1FN
        b_dtype = (
            cutlass.Float8E4M3FN if self.quant_mode == "mxfp8" else cutlass.Float4E2M1FN
        )
        sf_dtype = cutlass.Float8E8M0FNU if is_mxfp8 else cutlass.Float8E4M3FN
        sf_vec_size = 32 if is_mxfp8 else 16

        if self.use_per_token_activation:
            if self.output_dtype == torch.float16:
                gemm1_c_dtype = cutlass.Float16
            elif self.output_dtype == torch.bfloat16:
                gemm1_c_dtype = cutlass.BFloat16
            else:
                return []
        else:
            gemm1_c_dtype = cutlass.Float8E4M3FN if is_mxfp8 else cutlass.Float4E2M1FN
        gemm2_out_dtype = torch_to_cutlass_dtype(self.output_dtype)

        all_tactics = ALL_W4A8_MOE_TACTICS if is_mxfp8 else _get_arch_tactics()

        token_final_scales = inputs[3]
        if token_final_scales.dtype == torch.float32:
            final_scale_dtype = cutlass.Float32
        elif token_final_scales.dtype == torch.bfloat16:
            final_scale_dtype = cutlass.BFloat16
        else:
            final_scale_dtype = cutlass.Float16

        def _tactic_ok(tactic):
            """Return whether both GEMM kernels can run ``tactic`` at this shape."""
            tile_size, gemm1_tactic, gemm2_tactic = tactic
            permuted_m = get_max_num_permuted_tokens(
                num_tokens, self.top_k, self.num_local_experts, tile_size
            )

            if _is_rubin_tactic(tactic):
                # The Rubin (SM107) gather kernel implements SwiGLU (and its
                # SiTU variant) plus Relu2, but not GeGLU-tanh or ClampedRelu2;
                # skip Rubin tactics for the unimplemented activations.
                if ActivationType(int(self.activation_type)) in (
                    ActivationType.GegluTanh,
                    ActivationType.ClampedRelu2,
                ):
                    return False

                # The SM107 kernels need cutlass.utils.rubin_helpers, which only
                # exists from CuTe DSL 4.8. Without this probe the import below
                # raises ModuleNotFoundError instead of merely declining the
                # tactic, aborting autotuning rather than falling back.
                #
                # Imported inside the function because ``cute_dsl/utils`` pulls in
                # cutlass at module scope and this module deliberately does not.
                from ...cute_dsl.utils import is_rubin_cute_dsl_available

                if not is_rubin_cute_dsl_available():
                    return False

                from .rubin import (
                    Sm107BlockScaledContiguousGatherGroupedGemmSwigluFusionKernel,
                    Sm107BlockScaledContiguousGroupedGemmFinalizeFusionKernel,
                )

                gemm1_mma_tiler, gemm1_mma_inst_shape, gemm1_cluster_shape_mn, _ = (
                    gemm1_tactic
                )
                gemm2_mma_tiler, gemm2_mma_inst_shape, gemm2_cluster_shape_mn, _ = (
                    gemm2_tactic
                )

                # A cluster must cover exactly one routing tile along M (a
                # 2-CTA MMA with cluster_shape_m == 2 does); see
                # rubin_moe_cluster_covers_one_tile.
                if not (
                    rubin_moe_cluster_covers_one_tile(
                        tile_size,
                        gemm1_mma_tiler,
                        gemm1_mma_inst_shape,
                        gemm1_cluster_shape_mn,
                    )
                    and rubin_moe_cluster_covers_one_tile(
                        tile_size,
                        gemm2_mma_tiler,
                        gemm2_mma_inst_shape,
                        gemm2_cluster_shape_mn,
                    )
                ):
                    return False

                gemm1_ok = Sm107BlockScaledContiguousGatherGroupedGemmSwigluFusionKernel.can_implement(
                    a_dtype=a_dtype,
                    b_dtype=b_dtype,
                    sf_dtype=sf_dtype,
                    sf_vec_size=sf_vec_size,
                    c_dtype=gemm1_c_dtype,
                    mma_inst_shape=gemm1_mma_inst_shape,
                    mma_tiler=gemm1_mma_tiler,
                    cluster_shape_mn=gemm1_cluster_shape_mn,
                    m=permuted_m,
                    n=2 * intermediate_size,
                    k=hidden_size,
                    l=num_local_experts,
                    a_major="k",
                    b_major="k",
                    c_major="n",
                )
                gemm2_ok = Sm107BlockScaledContiguousGroupedGemmFinalizeFusionKernel.can_implement(
                    a_dtype=a_dtype,
                    b_dtype=b_dtype,
                    sf_dtype=sf_dtype,
                    sf_vec_size=sf_vec_size,
                    c_dtype=gemm2_out_dtype,
                    mma_inst_shape=gemm2_mma_inst_shape,
                    mma_tiler=gemm2_mma_tiler,
                    cluster_shape_mn=gemm2_cluster_shape_mn,
                    m=permuted_m,
                    n=gemm2_n,
                    k=gemm2_k,
                    l=num_local_experts,
                    a_major="k",
                    b_major="k",
                    c_major="n",
                )
            else:
                from .blackwell import (
                    BlockScaledContiguousGatherGroupedGemmKernel,
                    Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel,
                )

                gemm1_mma_tiler_mn, gemm1_cluster_shape_mn, _ = gemm1_tactic
                gemm2_mma_tiler_mn, gemm2_cluster_shape_mn = gemm2_tactic[:2]

                # Two C stages of a 32-bit output tile leave no shared memory
                # for the A/B pipeline.
                if (
                    len(gemm2_tactic) > 3
                    and gemm2_tactic[3][0] > 1
                    and gemm2_out_dtype.width > 16
                ):
                    return False
                # The L2 hints apply only to the fused BF16 reduce.
                if (
                    len(gemm2_tactic) > 3
                    and len(gemm2_tactic[3]) > 3
                    and gemm2_tactic[3][3]
                    and not (
                        self.use_fused_finalize and gemm2_out_dtype == cutlass.BFloat16
                    )
                ):
                    return False

                gemm1_ok = BlockScaledContiguousGatherGroupedGemmKernel.can_implement(
                    a_dtype=a_dtype,
                    b_dtype=b_dtype,
                    sf_dtype=sf_dtype,
                    sf_vec_size=sf_vec_size,
                    c_dtype=gemm1_c_dtype,
                    mma_tiler_mn=gemm1_mma_tiler_mn,
                    cluster_shape_mn=gemm1_cluster_shape_mn,
                    m=permuted_m,
                    n=gemm1_n,
                    k=hidden_size,
                    l=num_local_experts,
                    a_major="k",
                    b_major="k",
                    c_major="n",
                    gated=gated,
                )
                gemm2_ok = Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel.can_implement(
                    a_dtype=a_dtype,
                    b_dtype=b_dtype,
                    sf_dtype=sf_dtype,
                    sf_vec_size=sf_vec_size,
                    out_dtype=gemm2_out_dtype,
                    final_scale_dtype=final_scale_dtype,
                    mma_tiler_mn=gemm2_mma_tiler_mn,
                    cluster_shape_mn=gemm2_cluster_shape_mn,
                    m=permuted_m,
                    n=gemm2_n,
                    k=gemm2_k,
                    l=num_local_experts,
                    a_major="k",
                    b_major="k",
                    out_major="n",
                )

            return gemm1_ok and gemm2_ok

        valid_tactics = [t for t in all_tactics if _tactic_ok(t)]

        if not valid_tactics:
            # The default tactic is a member of the arch tactic list, so an empty
            # list means even the default fails can_implement -- do not fall
            # back to it unvalidated (gh #3957). This early refusal is
            # diagnostics/defense-in-depth: the kernel wrappers re-validate
            # can_implement at launch and raise, so an unvalidated tactic
            # cannot reach the device -- but refusing here avoids pointless
            # profiling of a tactic that can only throw, and says why.
            logger.warning(
                "No valid tactics found for problem dims "
                "(tokens=%d, hidden=%d, intermediate=%d, experts=%d, top_k=%d).",
                num_tokens,
                hidden_size,
                intermediate_size,
                num_local_experts,
                self.top_k,
            )

        return valid_tactics

    def forward(  # type: ignore[override]
        self,
        inputs: List[torch.Tensor],
        tactic: Tuple[Any, ...] = None,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Execute the MoE forward pass with the specified tactic.

        Args:
            inputs: List of input tensors:
                [x, x_sf, token_selected_experts, token_final_scales,
                 w1_weight, w1_weight_sf, w1_alpha, fc2_input_scale,
                 w2_weight, w2_weight_sf, w2_alpha, per_token_scale (optional),
                 moe_output (optional)]
            tactic: Tactic tuple (tile_size, gemm1_tactic, gemm2_tactic), with
                k_steps_pair and use_clc appended for swap-AB, or None for default.
            do_preparation: If True, perform one-time setup (not used).
            **kwargs: Additional keyword arguments passed to forward_impl.

        Returns:
            Output tensor from the MoE computation.
        """
        if self.routing_weights_before_fc2:
            if tactic is None or tactic == -1:
                tactic = DEFAULT_BLACKWELL_MOE_TACTIC
            if tactic != DEFAULT_BLACKWELL_MOE_TACTIC:
                raise ValueError(
                    "Pre-FC2 routing weighting requires single-CTA 128x128 tactics"
                )
        if self.swap_ab:
            from .blackwell.moe_swap_ab_tuner import (
                DEFAULT_SWAP_AB_MOE_TACTIC,
                canonicalize_swap_ab_tactic,
            )

            if tactic is None or tactic == -1:
                tactic = DEFAULT_SWAP_AB_MOE_TACTIC
            (
                tile_size,
                gemm1,
                gemm2,
                k_steps,
                use_clc,
                operand_a,
                fc1_epilogue_warps,
            ) = canonicalize_swap_ab_tactic(tactic)
            kwargs.update(
                gemm1_k_steps=k_steps[0],
                gemm2_k_steps=k_steps[1],
                gemm1_use_clc_scheduler=use_clc,
                gemm2_use_clc_scheduler=use_clc,
                gemm1_epilogue_warps=fc1_epilogue_warps,
            )
            if self.quant_mode in PRQ_A4_MODES:
                kwargs.update(prq2_operand_a=operand_a)
            tactic = (tile_size, gemm1, gemm2)
        else:
            if tactic is None or tactic == -1:
                tactic = (
                    DEFAULT_BLACKWELL_MOE_TACTIC
                    if self.quant_mode in ("w4a8", "mxfp8")
                    else _get_default_tactic()
                )
            elif self.quant_mode in ("w4a8", "mxfp8"):
                tactic = canonicalize_w4a8_tactic(tactic)

        params = _extract_tactic_params(tactic)

        (
            x,
            x_sf,
            token_selected_experts,
            token_final_scales,
            w1_weight,
            w1_weight_sf,
            w1_alpha,
            fc2_input_scale,
            w2_weight,
            w2_weight_sf,
            w2_alpha,
            *optional_inputs,
        ) = inputs

        if self.use_per_token_activation:
            if not optional_inputs:
                raise ValueError(
                    "per_token_scale is required when use_per_token_activation=True"
                )
            per_token_scale = optional_inputs[0]
            moe_output = optional_inputs[1] if len(optional_inputs) > 1 else None
        else:
            per_token_scale = None
            moe_output = optional_inputs[0] if optional_inputs else None

        if self.localized_weights is not None:
            kwargs.update(
                localized_weights=self.localized_weights,
                localized_streams=self.localized_streams,
                localized_memset_stream=self.localized_memset_stream,
                sm_count=self.localized_sm_count,
                localized_options=self.localized_options,
            )
        if params["gemm2_epilogue"] is not None:
            # Only forwarded when requested, so forward_impls without these
            # parameters keep working with the plain 3-element tactics.
            kwargs.update(
                gemm2_raster_along_m=params["gemm2_raster_along_m"],
                gemm2_epilogue=params["gemm2_epilogue"],
            )

        if self.routing_weights_before_fc2:
            kwargs["routing_weights_before_fc2"] = True

        return self.forward_impl(
            x=x,
            x_sf=x_sf,
            token_selected_experts=token_selected_experts,
            token_final_scales=token_final_scales,
            w1_weight=w1_weight,
            w1_weight_sf=w1_weight_sf,
            w1_alpha=w1_alpha,
            fc2_input_scale=fc2_input_scale,
            w2_weight=w2_weight,
            w2_weight_sf=w2_weight_sf,
            w2_alpha=w2_alpha,
            num_experts=self.num_experts,
            top_k=self.top_k,
            num_local_experts=self.num_local_experts,
            local_expert_offset=self.local_expert_offset,
            tile_size=params["tile_size"],
            gemm1_mma_tiler_mn=params["gemm1_mma_tiler_mn"],
            gemm1_cluster_shape_mn=params["gemm1_cluster_shape_mn"],
            gemm2_mma_tiler_mn=params["gemm2_mma_tiler_mn"],
            gemm2_cluster_shape_mn=params["gemm2_cluster_shape_mn"],
            gemm1_mma_tiler=params["gemm1_mma_tiler"],
            gemm1_mma_inst_shape=params["gemm1_mma_inst_shape"],
            gemm2_mma_tiler=params["gemm2_mma_tiler"],
            gemm2_mma_inst_shape=params["gemm2_mma_inst_shape"],
            output_dtype=self.output_dtype,
            use_fused_finalize=self.use_fused_finalize,
            moe_output=moe_output,
            per_token_scale=per_token_scale,
            enable_pdl=self.enable_pdl,
            activation_type=int(self.activation_type),
            swiglu_alpha=self.swiglu_alpha,
            swiglu_beta=self.swiglu_beta,
            swiglu_limit=self.swiglu_limit,
            situ_beta=self.situ_beta,
            situ_linear_beta=self.situ_linear_beta,
            clamped_relu2_limit=self.clamped_relu2_limit,
            swap_ab=self.swap_ab,
            **(
                {"weight_dtype": prq_weight_dtype(self.quant_mode, self.prq1_codebook)}
                if self.quant_mode in PRQ_A4_MODES
                else {}
            ),
            **kwargs,
        )


_W4A16_ROUTE_TILES = (8, 16, 32, 64, 128, 192)
_W4A16_K_TILE = 256
# W4A16 maps output channels to M and routed rows to N. Preserve the current
# M-major static scheduler order; CLC scheduling owns its traversal order.
_W4A16_RASTER_ALONG_M = True
# Grouped expert scheduling requires cluster N=1 when multiple routed rows
# target the same expert.
_W4A16_GEMM_TOPOLOGY_PAIRS = (
    ((128, (1, 1)), (128, (1, 1))),
    ((128, (2, 1)), (128, (2, 1))),
    ((256, (2, 1)), (256, (2, 1))),
    ((128, (2, 1)), (256, (2, 1))),
    ((256, (2, 1)), (128, (2, 1))),
    ((128, (2, 1)), (128, (1, 1))),
    ((128, (1, 1)), (128, (2, 1))),
    ((256, (2, 1)), (128, (1, 1))),
    ((128, (1, 1)), (256, (2, 1))),
)


def get_w4a16_moe_valid_tactics() -> List[Tuple]:
    """Get valid W4A16 GEMM1/GEMM2 tactic pairs."""
    tactics: List[Tuple] = []
    for route_tile in _W4A16_ROUTE_TILES:
        for gemm1_topology, gemm2_topology in _W4A16_GEMM_TOPOLOGY_PAIRS:
            gemm1_m, gemm1_cluster_shape = gemm1_topology
            gemm2_m, gemm2_cluster_shape = gemm2_topology
            if route_tile < 16 and (gemm1_m == 256 or gemm2_m == 256):
                continue
            # A 128x192x256 tile cannot retain the two load and transform
            # stages required by the warp-specialized pipeline.
            if route_tile == 192 and (gemm1_m == 128 or gemm2_m == 128):
                continue
            gemm1_tactic = (
                (gemm1_m, route_tile, _W4A16_K_TILE),
                gemm1_cluster_shape,
                _W4A16_RASTER_ALONG_M,
            )
            gemm2_tactic = (
                (gemm2_m, route_tile, _W4A16_K_TILE),
                gemm2_cluster_shape,
                _W4A16_RASTER_ALONG_M,
            )
            tactics.append((gemm1_tactic, gemm2_tactic))
    return tactics


W4A16_MOE_TACTICS = tuple(get_w4a16_moe_valid_tactics())


class CuteDslFusedMoEW4A16Runner(TunableRunner):
    """Tunable runner for the BF16-activation, NVFP4-weight MoE pipeline.

    With ``use_fused_finalize=False`` and a fixed ``tactic``, a token's output
    is bitwise independent of the other tokens in the batch. The fused
    finalize path is not batch invariant.

    Inputs:
        [x, token_selected_experts, token_final_scales,
         w1_weight, w1_weight_sf, w1_alpha,
         w2_weight, w2_weight_sf, w2_alpha, moe_output]
    """

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        num_local_experts: int,
        local_expert_offset: int = 0,
        use_fused_finalize: bool = True,
        output_dtype: torch.dtype = torch.bfloat16,
        enable_pdl: bool = True,
        activation_type: int = ActivationType.Swiglu.value,
        swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
        swiglu_beta: float = DEFAULT_SWIGLU_BETA,
        swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
        situ_beta: Optional[float] = None,
        situ_linear_beta: Optional[float] = None,
        swap_ab: bool = False,
        prq2_weights: bool = False,
        prq1_weights: bool = False,
        prq1_codebook: str = "dual32",
        nrv2_weights: Optional[bool] = None,
        nrv1_weights: Optional[bool] = None,
        nrv1_codebook: Optional[str] = None,
        prq3_weights: bool = False,
    ):
        prq2_weights = take_deprecated_kwarg(
            "nrv2_weights", nrv2_weights, "prq2_weights", prq2_weights, False
        )
        prq1_weights = take_deprecated_kwarg(
            "nrv1_weights", nrv1_weights, "prq1_weights", prq1_weights, False
        )
        prq1_codebook = take_deprecated_kwarg(
            "nrv1_codebook", nrv1_codebook, "prq1_codebook", prq1_codebook, "dual32"
        )
        activation_type, _ = normalize_cute_dsl_moe_activation_type(
            activation_type, W4A16_CUTE_DSL_MOE_ACTIVATION_TYPES, backend="W4A16"
        )
        if prq2_weights and not swap_ab:
            raise ValueError("PRQ2 W2A16 requires swap_ab=True")
        # PRQ2 W2A16: int32 seed pairs [E, N, K/16] and signed G128 scales
        # [E, N, K/128]; one-CTA M128 tactics only.
        self.prq2_weights = prq2_weights
        # PRQ1 W1A16: uint16 seeds [E, N, K/16] (lcg64), same scales.
        self.prq1_weights = prq1_weights
        self.prq1_codebook = prq1_codebook if prq1_weights else "dual32"
        if prq1_weights and (prq2_weights or not swap_ab):
            raise ValueError("PRQ1 W1A16 requires swap_ab=True and excludes PRQ2")
        # PRQ3 W3A16: uint8 seeds [E, N, 3K/8], same scales.
        if prq3_weights and (prq2_weights or prq1_weights or not swap_ab):
            raise ValueError("PRQ3 W3A16 requires swap_ab=True and excludes PRQ1/2")
        self.prq3_weights = prq3_weights
        validate_cute_dsl_moe_situ_config(activation_type, situ_beta, situ_linear_beta)
        if output_dtype != torch.bfloat16:
            raise ValueError("W4A16 only supports BF16 output")
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_local_experts = num_local_experts
        self.local_expert_offset = local_expert_offset
        self.use_fused_finalize = use_fused_finalize
        self.output_dtype = output_dtype
        self.enable_pdl = enable_pdl
        self.activation_type = activation_type
        self.swiglu_alpha = swiglu_alpha
        self.swiglu_beta = swiglu_beta
        self.swiglu_limit = swiglu_limit
        self.situ_beta = situ_beta
        self.situ_linear_beta = situ_linear_beta
        self.swap_ab = swap_ab
        # Match production EP routing density while retaining seeded load
        # variance around route-tile boundaries.
        self.tuning_config = TuningConfig(
            dynamic_tensor_specs=(
                DynamicTensorSpec(
                    input_idx=(0, 1, 2, 9),
                    dim_idx=(0, 0, 0, 0),
                    gen_tuning_buckets=get_hybrid_num_tokens_buckets,
                    map_to_tuning_buckets=map_to_hybrid_bucket_uncapped,
                ),
            ),
            tensor_initializers=(
                (
                    0,
                    lambda shapes, dtype, device: torch.randn(
                        shapes,
                        dtype=dtype,
                        device=device,
                        generator=torch.Generator(device=device).manual_seed(515),
                    ),
                ),
                (
                    1,
                    lambda shapes, dtype, device: torch.randint(
                        0,
                        max(num_experts, 1),
                        shapes,
                        dtype=torch.int32,
                        device=device,
                        generator=torch.Generator(device=device).manual_seed(515),
                    ),
                ),
                (
                    2,
                    lambda shapes, dtype, device: torch.softmax(
                        torch.randn(
                            shapes,
                            device=device,
                            generator=torch.Generator(device=device).manual_seed(515),
                        ),
                        dim=-1,
                    ).to(torch.float32),
                ),
                (
                    9,
                    lambda shapes, dtype, device: torch.empty(
                        shapes, dtype=dtype, device=device
                    ),
                ),
            ),
            use_cold_l2_cache=True,
        )

    def __hash__(self):
        return hash(
            (
                self.num_experts,
                self.top_k,
                self.num_local_experts,
                self.local_expert_offset,
                self.use_fused_finalize,
                self.output_dtype,
                self.enable_pdl,
                int(self.activation_type),
                self.swiglu_alpha,
                self.swiglu_beta,
                self.swiglu_limit,
                self.situ_beta,
                self.situ_linear_beta,
            )
            + (("swap_ab",) if self.swap_ab else ())
            + (("prq2",) if self.prq2_weights else ())
            + (("prq1",) if self.prq1_weights else ())
            + (("prq3",) if self.prq3_weights else ())
            + ((self.prq1_codebook,) if self.prq1_codebook != "dual32" else ())
        )

    nrv2_weights = deprecated_alias_property("nrv2_weights", "prq2_weights")
    nrv1_weights = deprecated_alias_property("nrv1_weights", "prq1_weights")
    nrv1_codebook = deprecated_alias_property("nrv1_codebook", "prq1_codebook")

    def get_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
        return (
            (
                self.num_experts,
                self.top_k,
                self.num_local_experts,
                self.use_fused_finalize,
                self.output_dtype,
                self.enable_pdl,
                int(self.activation_type),
                self.swiglu_alpha,
                self.swiglu_beta,
                self.swiglu_limit,
                self.situ_beta,
                self.situ_linear_beta,
            )
            + (("swap_ab",) if self.swap_ab else ())
            + (("prq2",) if self.prq2_weights else ())
            + (("prq1",) if self.prq1_weights else ())
            + (("prq3",) if self.prq3_weights else ())
            + ((self.prq1_codebook,) if self.prq1_codebook != "dual32" else ())
        )

    def get_valid_tactics(  # type: ignore[override]
        self,
        inputs: List[torch.Tensor],
        profile: OptimizationProfile,
    ) -> List[Tuple[Any, ...]]:
        import cutlass

        from .moe_utils import get_max_num_permuted_tokens

        w1_weight = inputs[3]
        w2_weight = inputs[6]
        num_tokens = inputs[0].shape[0]

        def can_implement(
            weight: torch.Tensor,
            route_slots: int,
            gemm_tactic: Tuple,
        ) -> bool:
            m = weight.shape[1]
            seeds = self.prq2_weights or self.prq1_weights or self.prq3_weights
            fmt = (
                "prq1" if self.prq1_weights else "prq3" if self.prq3_weights else "prq2"
            )
            k = (
                prq_reduction_size(fmt, weight.shape[2])
                if seeds
                else weight.shape[2] * 2
            )
            mma_tiler_mnk, cluster_shape_mn, _ = gemm_tactic
            if seeds and mma_tiler_mnk[0] != 128:
                return False
            # A PRQ1/PRQ3 seed row of a K64 tile is not a multiple of 16 bytes.
            if (self.prq1_weights or self.prq3_weights) and mma_tiler_mnk[2] < 128:
                return False
            mma_tiler_m = mma_tiler_mnk[0]
            return Sm100W4A16GroupedGemmKernel.can_implement(
                mnkl=(m, route_slots, k, self.num_local_experts),
                a_dtype=cutlass.Float4E2M1FN,
                b_dtype=cutlass.BFloat16,
                c_dtype=cutlass.BFloat16,
                a_major="k",
                b_major="k",
                c_major="m",
                mma_tiler=mma_tiler_mnk,
                cluster_shape_mn=cluster_shape_mn,
                use_2cta_instrs=mma_tiler_m == 256,
            )

        valid_tactics = []
        for tactic in W4A16_MOE_TACTICS:
            gemm1_tactic, gemm2_tactic = tactic
            route_tile = gemm1_tactic[0][1]
            route_slots = get_max_num_permuted_tokens(
                num_tokens,
                self.top_k,
                self.num_local_experts,
                route_tile,
            )
            if can_implement(w1_weight, route_slots, gemm1_tactic) and can_implement(
                w2_weight, route_slots, gemm2_tactic
            ):
                valid_tactics.append(tactic)
        return valid_tactics

    def forward(  # type: ignore[override]
        self,
        inputs: List[torch.Tensor],
        tactic: Optional[Tuple] = None,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        (
            x,
            token_selected_experts,
            token_final_scales,
            w1_weight,
            w1_weight_sf,
            w1_alpha,
            w2_weight,
            w2_weight_sf,
            w2_alpha,
            moe_output,
        ) = inputs
        if x.dtype != torch.bfloat16:
            raise TypeError(f"W4A16 requires x.dtype=torch.bfloat16, got {x.dtype}")
        if token_final_scales.dtype != torch.float32:
            raise TypeError(
                "W4A16 requires token_final_scales.dtype=torch.float32, "
                f"got {token_final_scales.dtype}"
            )
        num_tokens = int(token_selected_experts.size(0))
        hidden_size = int(w2_weight.size(1))
        if tuple(x.shape) != (num_tokens, hidden_size):
            raise ValueError(
                f"x must have shape {(num_tokens, hidden_size)} for W4A16, "
                f"got {tuple(x.shape)}"
            )
        if tuple(moe_output.shape) != (num_tokens, hidden_size):
            raise ValueError(
                f"moe_output must have shape {(num_tokens, hidden_size)}, "
                f"got {tuple(moe_output.shape)}"
            )
        return launch_w4a16_moe(
            x=x,
            token_selected_experts=token_selected_experts,
            token_final_scales=token_final_scales,
            w1_weight=w1_weight,
            w1_weight_sf=w1_weight_sf,
            w1_alpha=w1_alpha,
            w2_weight=w2_weight,
            w2_weight_sf=w2_weight_sf,
            w2_alpha=w2_alpha,
            num_experts=self.num_experts,
            num_local_experts=self.num_local_experts,
            local_expert_offset=self.local_expert_offset,
            use_fused_finalize=self.use_fused_finalize,
            moe_output=moe_output,
            enable_pdl=self.enable_pdl,
            activation_type=self.activation_type,
            swiglu_alpha=self.swiglu_alpha,
            swiglu_beta=self.swiglu_beta,
            swiglu_limit=self.swiglu_limit,
            situ_beta=self.situ_beta,
            situ_linear_beta=self.situ_linear_beta,
            tactic=None if tactic is None or tactic == -1 else tactic,
            swap_ab=self.swap_ab,
            prq2_weights=self.prq2_weights,
            prq1_weights=self.prq1_weights,
            prq1_codebook=self.prq1_codebook,
            prq3_weights=self.prq3_weights,
        )


# =============================================================================
# Utility Functions
# =============================================================================


def print_all_tactics():
    """Print all valid MoE tactics for debugging."""
    for label, tactics in [
        ("Blackwell", ALL_BLACKWELL_MOE_TACTICS),
        ("Rubin", ALL_RUBIN_MOE_TACTICS),
    ]:
        logger.info("%s MoE tactics: %d", label, len(tactics))
        for i, tactic in enumerate(tactics):
            tile_size, gemm1_tactic, gemm2_tactic = tactic
            logger.info(
                "  Tactic %d: tile_size=%s, gemm1=%s, gemm2=%s",
                i,
                tile_size,
                gemm1_tactic,
                gemm2_tactic,
            )


def __getattr__(name: str):
    if name == "CuteDslFusedMoENvfp4Runner":
        warnings.warn(
            "CuteDslFusedMoENvfp4Runner is deprecated; use "
            "CuteDslFusedMoERunner instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return CuteDslFusedMoERunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
