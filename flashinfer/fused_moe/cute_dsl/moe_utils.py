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

import ctypes
import functools
import math
from enum import IntEnum
from typing import Dict, Optional, Tuple, Union

import torch

from ...jit.moe_utils import gen_moe_utils_module
from ...tllm_enums import ActivationType, is_gated_activation, normalize_activation_type
from ...api_logging import _warn_from_external_caller
from ...utils import check_shape_dtype_device, get_compute_capability


# PRQ was called NRV before; the old spellings stay accepted as deprecated aliases.
_DEPRECATED_NRV_NAMES = {
    "nrv2_w2a4": "prq2_w2a4",
    "nrv1_w1a4": "prq1_w1a4",
    "nrv2_w2a16": "prq2_w2a16",
    "nrv1_w1a16": "prq1_w1a16",
    "nrv2": "prq2",
    # The NRV1 weight dtype expanded with lcg64; PRQ1 defaults to dual32.
    "nrv1": "prq1_lcg64",
    "nrv1_dual32": "prq1_dual32",
}


def canonicalize_prq_name(value, what: str):
    """Map a deprecated NRV quant mode or weight dtype string to its PRQ name."""
    if isinstance(value, str) and value.lower() in _DEPRECATED_NRV_NAMES:
        new = _DEPRECATED_NRV_NAMES[value.lower()]
        _warn_from_external_caller(
            f"{what}={value!r} is deprecated; use {what}={new!r}.", DeprecationWarning
        )
        return new
    return value


def deprecated_alias_property(old_name: str, new_name: str) -> property:
    """Read-only attribute ``old_name`` that returns ``new_name`` with a
    DeprecationWarning (NRV attribute spellings of the PRQ runners)."""

    def get(self):
        _warn_from_external_caller(
            f"{old_name} is deprecated; use {new_name}.", DeprecationWarning
        )
        return getattr(self, new_name)

    return property(get)


def take_deprecated_kwarg(old_name: str, old_value, new_name: str, new_value, default):
    """Return the value of keyword ``new_name``, accepting its deprecated NRV
    spelling ``old_name`` (``old_value`` is None when the caller did not pass it).

    The old keyword wins when the new one is left at ``default``; different
    non-default values for both raise TypeError.
    """
    if old_value is None:
        return new_value
    _warn_from_external_caller(
        f"{old_name} is deprecated; use {new_name}.", DeprecationWarning
    )
    if new_value != default and new_value != old_value:
        raise TypeError(f"pass {new_name} or {old_name}, not both")
    return old_value


# PRQ seeds are one uint8 bitstream per weight row, low bits first (the ModelOpt
# export layout): PRQ1 [N, K/8], PRQ2 [N, K/4], PRQ3 [N, 3K/8]. The kernels read
# the same bytes as little-endian words: PRQ1 uint16 (one seed per 16 weights),
# PRQ2 int32 (two seeds per 16 weights), PRQ3 int32 (three words per 32 weights).
# Name: (seed bytes per 32 weights, kernel word dtype, row layout).
PRQ_SEED_FORMATS = {
    "prq1": (4, torch.uint16, "K/8"),
    "prq2": (8, torch.int32, "K/4"),
    "prq3": (12, torch.int32, "3K/8"),
}
# _moe_core_impl / launcher weight dtypes of the PRQ quant modes. PRQ1 expands
# with dual32 ("prq1", or "prq1_dual32") or lcg64 ("prq1_lcg64").
PRQ_WEIGHT_DTYPES = ("prq2", "prq3", "prq1", "prq1_dual32", "prq1_lcg64")
# PRQ quant modes with NVFP4 activations (swap-AB) and with BF16 activations.
PRQ_A4_MODES = ("prq2_w2a4", "prq1_w1a4", "prq3_w3a4")
PRQ_A16_MODES = ("prq2_w2a16", "prq1_w1a16", "prq3_w3a16")


def prq_weight_dtype(quant_mode: str, prq1_codebook: str = "dual32"):
    """The weight dtype of a PRQ quant mode, or None for the other modes."""
    if quant_mode.startswith("prq1"):
        return "prq1_lcg64" if prq1_codebook == "lcg64" else "prq1"
    if quant_mode.startswith("prq"):
        return quant_mode[:4]
    return None


# Scale group sizes along K (one signed E4M3 scale per group).
PRQ_GROUP_SIZES = (128, 32, 16)


def prq_scale_group(scales: torch.Tensor, seeds: torch.Tensor, k: int, name="w") -> int:
    """Group size G of PRQ scales ``[E, N, K/G]`` (signed E4M3 bytes), checked.

    G is K / scales.shape[2]; G must be 128, 32 or 16. The kernels read the
    scales of 128 weights as one uint8 (G128), int32 (G32) or int64 (G16)
    element, so G32 and G16 scales need 4- and 8-byte alignment.
    """
    if (
        scales.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or scales.dim() != 3
        or not scales.is_contiguous()
        or tuple(scales.shape[:2]) != tuple(seeds.shape[:2])
        or scales.shape[2] == 0
        or k % scales.shape[2]
        or k // scales.shape[2] not in PRQ_GROUP_SIZES
        or scales.device != seeds.device
    ):
        raise ValueError(
            f"PRQ scales {name} must be contiguous signed E4M3 bytes [E, N, K/G] "
            f"with G in {PRQ_GROUP_SIZES} (K = {k}) on the seeds' device, got "
            f"{scales.dtype} {tuple(scales.shape)}"
        )
    group = k // scales.shape[2]
    if scales.data_ptr() % (128 // group):
        raise ValueError(
            f"PRQ G{group} scales {name} must be {128 // group}-byte aligned"
        )
    return group


def prq_reduction_size(fmt: str, seed_bytes: int) -> int:
    """Logical K of a PRQ row of ``seed_bytes`` uint8 seed bytes."""
    per32 = PRQ_SEED_FORMATS[fmt][0]
    if seed_bytes % per32:
        raise ValueError(
            f"{fmt.upper()} seed rows must hold a multiple of {per32} bytes"
        )
    return seed_bytes // per32 * 32


def prq_seed_words(seeds: torch.Tensor, fmt: str, name: str = "w") -> torch.Tensor:
    """View uint8 PRQ seed bytes ``[E, N, bytes]`` as the kernel word dtype.

    No copy. Seeds of any other dtype are refused: earlier releases took the
    uint16/int32 words; ``words.view(torch.uint8)`` gives the bytes.
    """
    per32, word, layout = PRQ_SEED_FORMATS[fmt]
    if seeds.dtype != torch.uint8:
        raise TypeError(
            f"{fmt.upper()} seeds {name} must be uint8 seed bytes [E, N, {layout}] "
            f"(the row bitstream, low bits first), got {seeds.dtype}; "
            "pass uint16/int32 seed words as words.view(torch.uint8)"
        )
    if seeds.dim() != 3 or not seeds.is_contiguous():
        raise ValueError(
            f"{fmt.upper()} seeds {name} must be contiguous uint8 [E, N, {layout}]"
        )
    prq_reduction_size(fmt, seeds.shape[2])
    if seeds.data_ptr() % 32:
        raise ValueError(f"{fmt.upper()} seeds {name} must be 32-byte aligned")
    # Flatten first: a singleton dimension may have a stride the dtype view rejects.
    return seeds.reshape(-1).view(word).view(seeds.shape[0], seeds.shape[1], -1)


# NVFP4 stores two E2M1 values per byte and one E4M3 scale per block.
NVFP4_VALUES_PER_BYTE = 2
NVFP4_BLOCK_SIZE = 16
# MMA scale tiles contain 128 rows in four groups of 32, and four columns.
NVFP4_SF_TILE_ROWS = 128
NVFP4_SF_TILE_COLS = 4
NVFP4_SF_ROW_GROUP_SIZE = 32

PRE_FC2_DIM_ALIGNMENT = 128
PRE_FC2_TILE_SIZE = 128
PRE_FC2_MMA_SHAPE = (PRE_FC2_TILE_SIZE, PRE_FC2_TILE_SIZE)
PRE_FC2_CLUSTER_SHAPE = (1, 1)


def _get_cuda_stream_ptr() -> int:
    """Get the current PyTorch CUDA stream pointer.

    This is needed for CUDA graph compatibility - the kernel must run on
    PyTorch's current stream, not TVM's default stream.
    """
    return torch.cuda.current_stream().cuda_stream


def _is_finite_fp32(value: float, *, positive: bool = False) -> bool:
    """Whether ``value`` is finite (and positive, if requested) after fp32 rounding.

    The kernels consume these constants (and, for the SiTU scales, their
    reciprocals) as fp32, so a Python float that rounds to ``0.0`` or ``inf``
    in fp32 is unusable even though it is finite and positive in f64.
    """
    if not math.isfinite(value) or (positive and value <= 0):
        return False
    value_f32 = ctypes.c_float(value).value
    return math.isfinite(value_f32) and (not positive or value_f32 > 0)


# ============================ Helper Functions ============================


SUPPORTED_CUTE_DSL_MOE_ACTIVATION_TYPES = (
    ActivationType.Swiglu,
    ActivationType.GegluTanh,
    ActivationType.Relu2,
    ActivationType.ClampedRelu2,
)

# The SM90 and W4A16 epilogues have no ClampedRelu2 variant.
SM90_CUTE_DSL_MOE_ACTIVATION_TYPES = (
    ActivationType.Swiglu,
    ActivationType.GegluTanh,
    ActivationType.Relu2,
)
W4A16_CUTE_DSL_MOE_ACTIVATION_TYPES = SM90_CUTE_DSL_MOE_ACTIVATION_TYPES


def normalize_cute_dsl_moe_activation_type(
    activation_type: Union[int, ActivationType],
    supported: Tuple[ActivationType, ...] = SUPPORTED_CUTE_DSL_MOE_ACTIVATION_TYPES,
    backend: Optional[str] = None,
) -> Tuple[ActivationType, bool]:
    """Normalize ``activation_type`` and return it with its gatedness.

    ``supported`` narrows the accepted activations for a backend that
    implements only a subset; ``backend`` names it in the error message.
    """
    activation_type = normalize_activation_type(activation_type)
    if activation_type not in supported:
        expected = " or ".join(repr(t) for t in supported)
        where = f" for {backend}" if backend else ""
        raise ValueError(
            f"Unsupported activation_type {activation_type!r}{where}; "
            f"expected {expected}"
        )
    return activation_type, is_gated_activation(activation_type)


def validate_cute_dsl_moe_swiglu_config(
    swiglu_alpha: float,
    swiglu_beta: float,
    swiglu_limit: float,
) -> None:
    """Validate the SwiGLU epilogue constants."""
    if not _is_finite_fp32(swiglu_alpha):
        raise ValueError("swiglu_alpha must be finite in fp32")
    if not _is_finite_fp32(swiglu_beta):
        raise ValueError("swiglu_beta must be finite in fp32")
    if not _is_finite_fp32(swiglu_limit, positive=True):
        raise ValueError("swiglu_limit must be positive and finite in fp32")


def validate_cute_dsl_moe_situ_config(
    activation_type: ActivationType,
    situ_beta: Optional[float],
    situ_linear_beta: Optional[float],
) -> None:
    """Validate the optional SiTU variant of the SwiGLU epilogue."""
    if situ_beta is None:
        if situ_linear_beta is not None:
            raise ValueError("situ_linear_beta requires situ_beta")
        return
    if activation_type != ActivationType.Swiglu:
        raise ValueError("SiTU parameters require ActivationType.Swiglu")
    if not _is_finite_fp32(situ_beta, positive=True):
        raise ValueError("situ_beta must be positive and finite in fp32")
    if situ_linear_beta is not None and not _is_finite_fp32(
        situ_linear_beta, positive=True
    ):
        raise ValueError(
            "situ_linear_beta must be positive and finite in fp32 when set"
        )


def rubin_moe_cluster_covers_one_tile(
    tile_size: int,
    mma_tiler: Tuple[int, int, int],
    mma_inst_shape: Tuple[int, int, int],
    cluster_shape_mn: Tuple[int, int],
) -> bool:
    """Return whether a Rubin (SM107) MoE GEMM tactic maps one cluster to one
    ``moe_sort`` routing tile along M.

    ``moe_sort`` writes one metadata entry (expert index, M limit) per
    ``tile_size``-row routing tile, for ``[0, num_non_exiting_tiles)`` only;
    both Rubin GEMMs bound their metadata reads by that count. A CTA's routing
    tile is its M tile coordinate divided by ``atom_cta_m``, the MMA CTA
    group size along M (2 for the 2-CTA ``mma_inst_shape[0] == 256`` MMA,
    else 1). With ``mma_tiler[0] == tile_size`` and ``cluster_shape_mn[0] ==
    atom_cta_m`` every CTA of a cluster resolves to the same routing tile, so
    the CTAs agree on whether the tile is valid and reach the cluster barrier
    together: no rounding of the tile count and no initialization of the
    metadata past the active prefix is needed. A cluster spanning several
    routing tiles (``cluster_shape_mn[0] > atom_cta_m``) would need both, and
    is not supported. Cluster N only multicasts A/SFA among CTAs of the same
    routing tile and does not affect this property.
    """
    atom_cta_m = 2 if mma_inst_shape[0] == 256 else 1
    return mma_tiler[0] == tile_size and cluster_shape_mn[0] == atom_cta_m


def validate_cute_dsl_moe_clamped_relu2_config(
    activation_type: ActivationType,
    clamped_relu2_limit: Optional[torch.Tensor],
    device: Optional[torch.device] = None,
) -> None:
    """Validate the ClampedRelu2 limit: a (1,) float32 tensor, as in
    ``cutlass_fused_moe``, required with ClampedRelu2 and rejected otherwise."""
    if activation_type == ActivationType.ClampedRelu2:
        if clamped_relu2_limit is None:
            raise ValueError(
                "ActivationType.ClampedRelu2 requires a one-element "
                "clamped_relu2_limit tensor"
            )
        if clamped_relu2_limit.ndim != 1 or clamped_relu2_limit.numel() != 1:
            raise ValueError(
                "ActivationType.ClampedRelu2 requires model-wide "
                "clamped_relu2_limit with shape (1,), got "
                f"{tuple(clamped_relu2_limit.shape)}"
            )
        check_shape_dtype_device(
            clamped_relu2_limit,
            (1,),
            torch.float32,
            device,
            "ClampedRelu2 clamped_relu2_limit",
        )
    elif clamped_relu2_limit is not None:
        raise ValueError(
            "clamped_relu2_limit is supported only with ActivationType.ClampedRelu2"
        )


def validate_pre_fc2_options(
    enabled: bool, *, per_token_scale: bool = False, localized_weights: bool = False
) -> None:
    """Reject per-call options that the pre-FC2 weighting path does not support."""
    if enabled and per_token_scale:
        raise ValueError("Pre-FC2 routing weighting does not support per_token_scale")
    if enabled and localized_weights:
        raise ValueError("Pre-FC2 routing weighting does not support localized weights")


def validate_pre_fc2_routing(
    enabled: bool,
    quant_mode: str,
    activation: ActivationType,
    output_dtype: torch.dtype,
    swap_ab: bool = False,
    *,
    per_token_scale: bool = False,
    localized_weights: bool = False,
) -> None:
    """Reject modes that cannot preserve the pre-FC2 NVFP4 weighting contract."""
    validate_pre_fc2_options(
        enabled, per_token_scale=per_token_scale, localized_weights=localized_weights
    )
    if enabled and (
        quant_mode != "w4a4"
        or activation != ActivationType.ClampedRelu2
        or output_dtype != torch.bfloat16
        or swap_ab
    ):
        raise ValueError(
            "routing_weights_before_fc2 requires W4A4, ClampedRelu2, "
            "BF16 output, and swap_ab=False"
        )


def get_max_num_tiles(
    num_tokens: int,
    top_k: int,
    num_local_experts: int,
    tile_size: int,
) -> int:
    """
    Calculate the tight upper bound on the number of tiles produced by
    moe_sort for a given (num_tokens, top_k, num_local_experts, tile_size).

    Mirrors TRT-LLM's ``GroupedGemmInputsHelper.get_max_num_tiles()`` in
    ``tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py``. The compact
    closed-form expression is the tight worst-case bound on
    ``sum_e ceil(K_e / tile_size)`` subject to ``sum_e K_e = E`` (where E
    = num_tokens * top_k and K_e is the per-local-expert token count).

    The worst case is achieved when (L-1) experts each have exactly 1
    token (each contributing 1 fully-padded tile) and one expert has the
    remaining ``E - L + 1`` tokens. Using the identity
    ``ceil((X+1)/T) = floor(X/T) + 1`` (valid for non-negative integer X),
    that worst case simplifies to ``L + floor((E - L) / T)``, which is
    algebraically equal to ``(E + (T - 1) * L) // T``.

    Args:
        num_tokens: Number of input tokens.
        top_k: Number of experts per token.
        num_local_experts: Number of local experts (for expert parallelism).
        tile_size: Tile size for scheduling (moe_sort's mPaddingLog2 /
            mTileTokensDim).

    Returns:
        Maximum number of tiles. Sized to fit any routing distribution
        of ``num_tokens * top_k`` expanded tokens across ``num_local_experts``
        local experts.
    """
    num_expanded_tokens = num_tokens * top_k

    if num_expanded_tokens <= num_local_experts:
        return num_expanded_tokens

    return (num_expanded_tokens + (tile_size - 1) * num_local_experts) // tile_size


def get_max_num_permuted_tokens(
    num_tokens: int,
    top_k: int,
    num_local_experts: int,
    tile_size: int,
) -> int:
    """
    Calculate the maximum number of permuted tokens.

    This follows the same logic as TRT-LLM's GroupedGemmInputsHelper.get_max_num_permuted_tokens().

    Args:
        num_tokens: Number of input tokens.
        top_k: Number of experts per token.
        num_local_experts: Number of local experts (for expert parallelism).
        tile_size: Tile size for scheduling.

    Returns:
        Maximum number of permuted tokens.
    """
    max_num_tiles = get_max_num_tiles(num_tokens, top_k, num_local_experts, tile_size)
    return max_num_tiles * tile_size


class MoeActivationType(IntEnum):
    """Activation types for MoE layers.

    Note: Must match MoeActivationType enum in moeUtils.h
    """

    Gelu = 0
    Relu = 1
    Silu = 2
    Swiglu = 3
    Geglu = 4
    Identity = 5


@functools.lru_cache(maxsize=1)
def _get_moe_utils_module():
    """Lazily load and cache the MoE utils JIT module."""
    spec = gen_moe_utils_module()
    return spec.build_and_load()


def _get_dtype_suffix(dtype: torch.dtype) -> str:
    """Get the dtype suffix for function dispatch."""
    if dtype == torch.float16:
        return "fp16"
    elif dtype == torch.bfloat16:
        return "bf16"
    elif dtype == torch.float8_e4m3fn:
        return "fp8"
    elif dtype == torch.uint8:  # Used for FP4 (packed)
        return "fp4"
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


def moe_permute(
    input: torch.Tensor,
    permuted_output: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    permuted_idx_to_expanded_idx: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    max_num_permuted_tokens: int,
    top_k: int,
    tile_size: int,
    enable_pdl: bool = False,
    input_sf: Optional[torch.Tensor] = None,
    permuted_sf: Optional[torch.Tensor] = None,
) -> None:
    """
    Permute input activations according to MoE routing decisions.

    This function reorders input tokens based on expert assignments, preparing
    them for batched expert computation.

    Args:
        input: Input activations tensor of shape [num_tokens, hidden_size].
               Supported dtypes: float16, bfloat16, float8_e4m3fn, uint8 (FP4).
        permuted_output: Output tensor for permuted activations of shape
                        [max_num_permuted_tokens, hidden_size].
        tile_idx_to_mn_limit: Tensor mapping tile indices to M/N limits.
                             Shape: [num_tiles].
        permuted_idx_to_expanded_idx: Mapping from permuted indices to expanded indices.
                                      Shape: [max_num_permuted_tokens].
        num_non_exiting_tiles: Number of non-exiting tiles (scalar on device).
        max_num_permuted_tokens: Maximum number of permuted tokens.
        top_k: Number of experts per token.
        tile_size: Size of each tile for scheduling.
        enable_pdl: Enable Programmatic Dependent Launch for better kernel overlap.
                    Default is False.
        input_sf: Optional block scales for FP4 input.
                  Shape: [num_tokens, hidden_size // 16].
        permuted_sf: Optional output block scales for permuted FP4 data.
                     Shape: [max_num_permuted_tokens, hidden_size // 16].

    Note:
        - For FP4 inputs, pass both input_sf and permuted_sf to permute the
          scales too, or neither to permute only the packed values.
        - The permuted_sf output uses a swizzled layout for efficient TMA access.
    """
    dtype_suffix = _get_dtype_suffix(input.dtype)

    hidden_size = input.shape[-1]
    if dtype_suffix == "fp4":
        # For FP4, hidden_size is halved due to packing
        hidden_size = hidden_size * NVFP4_VALUES_PER_BYTE
        if (input_sf is None) != (permuted_sf is None):
            raise ValueError(
                "FP4 permutation requires both input_sf and permuted_sf, or neither"
            )
    if dtype_suffix == "fp4" and input_sf is not None and permuted_sf is not None:
        # Without scale buffers, only the packed values are permuted and the
        # caller permutes the scales itself.
        if (
            hidden_size % (NVFP4_BLOCK_SIZE * NVFP4_SF_TILE_COLS)
            or max_num_permuted_tokens % NVFP4_SF_TILE_ROWS
        ):
            raise ValueError(
                "FP4 permutation requires K divisible by 64 and padded rows divisible by 128"
            )
        if input_sf.shape != (input.shape[0], hidden_size // NVFP4_BLOCK_SIZE):
            raise ValueError("input_sf must have shape (tokens, K // 16)")
        if permuted_sf.shape != (
            max_num_permuted_tokens,
            hidden_size // NVFP4_BLOCK_SIZE,
        ):
            raise ValueError("permuted_sf must have shape (padded rows, K // 16)")
        if input_sf.dtype not in (
            torch.uint8,
            torch.float8_e4m3fn,
        ) or permuted_sf.dtype not in (torch.uint8, torch.float8_e4m3fn):
            raise TypeError("FP4 scales must be uint8 or float8_e4m3fn")
        if any(
            not t.is_contiguous() or t.device != input.device
            for t in (input, permuted_output, input_sf, permuted_sf)
        ):
            raise ValueError(
                "FP4 values and scales must be contiguous on the same device"
            )

    if max_num_permuted_tokens == 0:
        return
    module = _get_moe_utils_module()

    func_name = f"flashinfer_moe_permute_{dtype_suffix}"
    func = module[func_name]

    input_sf_ptr = input_sf.data_ptr() if input_sf is not None else 0
    permuted_sf_ptr = permuted_sf.data_ptr() if permuted_sf is not None else 0

    func(
        input.data_ptr(),
        permuted_output.data_ptr(),
        input_sf_ptr,
        permuted_sf_ptr,
        tile_idx_to_mn_limit.data_ptr(),
        permuted_idx_to_expanded_idx.data_ptr(),
        num_non_exiting_tiles.data_ptr(),
        max_num_permuted_tokens,
        hidden_size,
        top_k,
        tile_size,
        enable_pdl,
        _get_cuda_stream_ptr(),
    )


def moe_unpermute(
    permuted_input: torch.Tensor,
    output: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    topk_scales: torch.Tensor,
    num_tokens: int,
    top_k: int,
    enable_pdl: bool = False,
    input_is_expanded: bool = False,
) -> None:
    """
    Unpermute and scale outputs after expert computation.

    This function reverses the permutation done by moe_permute and applies
    top-k scaling weights to combine expert outputs.

    Args:
        permuted_input: Permuted expert outputs of shape [num_permuted_tokens, hidden_size].
                        Supported dtypes: float16, bfloat16.
        output: Output tensor of shape [num_tokens, hidden_size].
        expanded_idx_to_permuted_idx: Mapping from expanded indices to permuted indices.
                                       Shape: [num_tokens, top_k].
                                       -1 indicates a masked expert.
        topk_scales: Scaling weights for each expert per token.
                     Shape: [num_tokens, top_k].
                     Supported dtypes: float32, float16, bfloat16.
        num_tokens: Number of original tokens.
        top_k: Number of experts per token.
        enable_pdl: Enable Programmatic Dependent Launch for better kernel overlap.
                    Default is False.
        input_is_expanded: Whether input rows use expanded (token, top-k slot)
            order instead of expert-permuted order.

    Note:
        Output is the weighted sum of expert contributions:
        output[i] = sum(topk_scales[i, k] * expert_output[i, k] for k in range(top_k))
    """
    module = _get_moe_utils_module()
    input_dtype_suffix = _get_dtype_suffix(permuted_input.dtype)

    hidden_size = permuted_input.shape[-1]

    # Determine scale dtype suffix
    if topk_scales.dtype == torch.float32:
        scale_suffix = "float"
    elif topk_scales.dtype == torch.float16:
        scale_suffix = "half"
    elif topk_scales.dtype == torch.bfloat16:
        scale_suffix = "bf16"
    else:
        raise ValueError(f"Unsupported scale dtype: {topk_scales.dtype}")

    func_name = f"flashinfer_moe_unpermute_{input_dtype_suffix}_{scale_suffix}_scale"
    func = module[func_name]

    func(
        permuted_input.data_ptr(),
        output.data_ptr(),
        expanded_idx_to_permuted_idx.data_ptr(),
        topk_scales.data_ptr(),
        num_tokens,
        hidden_size,
        top_k,
        input_is_expanded,
        enable_pdl,
        _get_cuda_stream_ptr(),
    )


def moe_output_memset(
    output: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    permuted_idx_to_expanded_idx: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    max_num_permuted_tokens: int,
    top_k: int,
    tile_size: int,
    enable_pdl: bool = False,
) -> None:
    """
    Zero-initialize output buffer for tokens that will receive scattered writes.

    This function sets output locations to zero for tokens that are first in their
    top-k sequence, preparing the buffer for accumulation during unpermutation.

    Args:
        output: Output tensor to zero-initialize. Shape: [num_tokens, hidden_size].
                Supported dtypes: float16, bfloat16.
        tile_idx_to_mn_limit: Tensor mapping tile indices to M/N limits.
                             Shape: [num_tiles].
        expanded_idx_to_permuted_idx: Mapping from expanded indices to permuted indices.
                                       Shape: [num_tokens, top_k].
        permuted_idx_to_expanded_idx: Mapping from permuted indices to expanded indices.
                                      Shape: [max_num_permuted_tokens].
        num_non_exiting_tiles: Number of non-exiting tiles (scalar on device).
        max_num_permuted_tokens: Maximum number of permuted tokens.
        top_k: Number of experts per token.
        tile_size: Size of each tile for scheduling.
        enable_pdl: Enable Programmatic Dependent Launch for better kernel overlap.
                    Default is False.
    """
    module = _get_moe_utils_module()
    dtype_suffix = _get_dtype_suffix(output.dtype)

    hidden_size = output.shape[-1]

    func_name = f"flashinfer_moe_output_memset_{dtype_suffix}"
    func = module[func_name]

    func(
        output.data_ptr(),
        tile_idx_to_mn_limit.data_ptr(),
        expanded_idx_to_permuted_idx.data_ptr(),
        permuted_idx_to_expanded_idx.data_ptr(),
        num_non_exiting_tiles.data_ptr(),
        max_num_permuted_tokens,
        hidden_size,
        top_k,
        tile_size,
        enable_pdl,
    )


def moe_output_memset_inplace(output: torch.Tensor) -> None:
    """
    Zero the active MoE output slice via ``cudaMemsetAsync`` on the current
    CUDA stream.

    Dense-only port of TRT-LLM's
    ``torch.ops.trtllm.moe_output_memset_inplace`` Path A
    (``cuteDslMoeUtilsOp.cpp:moe_output_memset_inplace`` at the
    ``!enable_alltoall || ep_size <= top_k`` branch). Functionally
    equivalent to ``output.zero_()`` but with lower per-call launch overhead
    (one ``cudaMemsetAsync`` vs PyTorch's ``FillFunctor`` kernel launch —
    saves ~2-3 µs per call at the cells where memset cost is visible).

    This entry point exposes only Path A. Current callers of the
    monolithic CuteDSL MoE API handle all-to-all outside this function,
    so TRT-LLM's internal-alltoall Path B (the sparse
    ``moeOutputMemset`` kernel) is not part of this API. The existing
    sparse ``moe_output_memset`` binding remains available if a future
    internal-alltoall integration needs it.

    The wrapper passes PyTorch's current CUDA stream pointer explicitly
    to the C++ binding (via ``_get_cuda_stream_ptr()``). This is
    required because the underlying ``get_current_stream()`` C++ helper
    resolves through ``TVMFFIEnvGetStream``, which does NOT track
    PyTorch's ``torch.cuda.stream(...)`` Python context — without the
    explicit pointer the memset would queue on TVM's env stream and
    would not overlap aux-stream memset with surrounding GEMM work.
    Same pattern as ``moe_sort`` in this file.

    Args:
        output: Output tensor to zero. Shape: ``[num_tokens, hidden_size]``.
                Supported dtypes: ``torch.float16``, ``torch.bfloat16``.
    """
    if output.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            "moe_output_memset_inplace only supports torch.float16 and "
            f"torch.bfloat16, got {output.dtype}"
        )
    if output.dim() != 2:
        raise ValueError(
            "moe_output_memset_inplace expects a 2D tensor, "
            f"got shape {tuple(output.shape)}"
        )
    if not output.is_contiguous():
        raise ValueError(
            "moe_output_memset_inplace requires a contiguous tensor; "
            "cudaMemsetAsync zeros a dense byte range from data_ptr()"
        )

    module = _get_moe_utils_module()
    dtype_suffix = _get_dtype_suffix(output.dtype)

    num_tokens, hidden_size = output.shape

    func_name = f"flashinfer_moe_output_memset_inplace_{dtype_suffix}"
    func = module[func_name]

    func(output.data_ptr(), num_tokens, hidden_size, _get_cuda_stream_ptr())


# ============================ moe_sort ============================


def allocate_moe_sort_buffers(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    num_local_experts: Optional[int] = None,
    tile_tokens_dim: int = 128,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    """
    Pre-allocate output buffers for moe_sort for CUDA graph compatibility.

    When using CUDA graphs, allocate these buffers BEFORE graph capture and pass
    them to moe_sort via the out_* parameters. This ensures the same memory
    addresses are used during capture and replay.

    Args:
        num_tokens: Number of tokens.
        num_experts: Total number of experts.
        top_k: Number of experts per token.
        num_local_experts: Number of local experts. Default: num_experts.
        tile_tokens_dim: Tile size for scheduling. Default: 128.
        device: Device to allocate on. Default: "cuda".

    Returns:
        Dictionary with pre-allocated buffers that can be unpacked as kwargs to moe_sort:
            - out_tile_idx_to_expert_idx
            - out_tile_idx_to_mn_limit
            - out_expanded_idx_to_permuted_idx
            - out_permuted_idx_to_expanded_idx
            - out_total_num_padded_tokens
            - out_num_non_exiting_tiles

    Example:
        >>> # Pre-allocate before CUDA graph capture
        >>> buffers = allocate_moe_sort_buffers(num_tokens, num_experts, top_k)
        >>>
        >>> # Warmup
        >>> for _ in range(3):
        ...     moe_sort(experts, scales, ..., **buffers)
        >>>
        >>> # Capture
        >>> g = torch.cuda.CUDAGraph()
        >>> with torch.cuda.graph(g):
        ...     results = moe_sort(experts, scales, ..., **buffers)
    """
    if num_local_experts is None:
        num_local_experts = num_experts

    max_num_tiles = get_max_num_tiles(
        num_tokens, top_k, num_local_experts, tile_tokens_dim
    )
    max_num_permuted_tokens = get_max_num_permuted_tokens(
        num_tokens, top_k, num_local_experts, tile_tokens_dim
    )

    return {
        "out_tile_idx_to_expert_idx": torch.empty(
            (max_num_tiles,), dtype=torch.int32, device=device
        ),
        "out_tile_idx_to_mn_limit": torch.empty(
            (max_num_tiles,), dtype=torch.int32, device=device
        ),
        "out_expanded_idx_to_permuted_idx": torch.empty(
            (num_tokens, top_k), dtype=torch.int32, device=device
        ),
        "out_permuted_idx_to_expanded_idx": torch.empty(
            (max_num_permuted_tokens,), dtype=torch.int32, device=device
        ),
        "out_total_num_padded_tokens": torch.empty(
            (1,), dtype=torch.int32, device=device
        ),
        "out_num_non_exiting_tiles": torch.empty(
            (1,), dtype=torch.int32, device=device
        ),
    }


def moe_sort(
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    num_experts: int,
    top_k: int,
    local_expert_offset: int = 0,
    num_local_experts: Optional[int] = None,
    tile_tokens_dim: int = 128,
    enable_pdl: bool = False,
    # CUDA graph support: pre-allocated output buffers
    out_tile_idx_to_expert_idx: Optional[torch.Tensor] = None,
    out_tile_idx_to_mn_limit: Optional[torch.Tensor] = None,
    out_expanded_idx_to_permuted_idx: Optional[torch.Tensor] = None,
    out_permuted_idx_to_expanded_idx: Optional[torch.Tensor] = None,
    out_total_num_padded_tokens: Optional[torch.Tensor] = None,
    out_num_non_exiting_tiles: Optional[torch.Tensor] = None,
    padding: int | None = None,
) -> Tuple[
    torch.Tensor,  # tile_idx_to_expert_idx
    torch.Tensor,  # tile_idx_to_mn_limit
    torch.Tensor,  # expanded_idx_to_permuted_idx
    torch.Tensor,  # permuted_idx_to_expanded_idx
    torch.Tensor,  # total_num_padded_tokens [1], int32 (device tensor for CUDA graph compatibility)
    torch.Tensor,  # num_non_exiting_tiles
]:
    """
    Sort tokens by expert assignment and generate mapping tensors.

    This function performs token sorting and index mapping computation required
    for grouped GEMM operations in MoE. It uses the same algorithm as TRT-LLM's
    moe_sort with DeepSeekV3 routing method.

    Note: This function does NOT physically reorder data - use moe_permute() for that.

    CUDA Graph Compatibility:
        For CUDA graph capture, pre-allocate output buffers BEFORE capture using
        allocate_moe_sort_buffers() and pass them via the out_* parameters. This
        ensures the same memory addresses are used during capture and replay.

        Example:
            >>> buffers = allocate_moe_sort_buffers(num_tokens, num_experts, top_k, ...)
            >>> # Warmup before capture
            >>> for _ in range(3):
            ...     moe_sort(..., **buffers)
            >>> # Capture
            >>> with torch.cuda.graph(g):
            ...     moe_sort(..., **buffers)

    Args:
        token_selected_experts: Expert assignments of shape [num_tokens, top_k].
                               Data type: torch.int32.
        token_final_scales: Routing weights of shape [num_tokens, top_k].
                           Data type: torch.float32 or torch.bfloat16.
        num_experts: Total number of experts.
        top_k: Number of experts per token.
        local_expert_offset: Expert offset for expert parallelism. Default: 0.
        num_local_experts: Number of local experts. Default: num_experts.
        tile_tokens_dim: Tile size for scheduling. Default: 128.
        enable_pdl: Enable Programmatic Dependent Launch for better kernel overlap.
                    Default is False.
        out_tile_idx_to_expert_idx: Pre-allocated buffer for tile_idx_to_expert_idx.
        out_tile_idx_to_mn_limit: Pre-allocated buffer for tile_idx_to_mn_limit.
        out_expanded_idx_to_permuted_idx: Pre-allocated buffer for expanded_idx_to_permuted_idx.
        out_permuted_idx_to_expanded_idx: Pre-allocated buffer for permuted_idx_to_expanded_idx.
        out_total_num_padded_tokens: Pre-allocated buffer for total_num_padded_tokens.
        out_num_non_exiting_tiles: Pre-allocated buffer for num_non_exiting_tiles.
        padding: Optional int32 value for unused rows within active tiles of
            permuted_idx_to_expanded_idx. None leaves those rows untouched.
            Entries beyond total_num_padded_tokens are always left untouched.

    Returns:
        tuple: A tuple of 6 elements:
            - tile_idx_to_expert_idx: [max_num_tiles], int32
                Mapping from tile index to local expert index (0 to num_local_experts-1).
            - tile_idx_to_mn_limit: [max_num_tiles], int32
                M/N limit for each tile (cumulative token count).
            - expanded_idx_to_permuted_idx: [num_tokens, top_k], int32
                Mapping from expanded index to permuted index.
                -1 indicates a masked/non-local expert.
            - permuted_idx_to_expanded_idx: [max_num_permuted_tokens], int32
                Mapping from permuted index to expanded index. Unused rows within
                active tiles are filled with padding when provided; otherwise they
                are untouched. Entries beyond total_num_padded_tokens are untouched.
            - total_num_padded_tokens: [1], int32 (device tensor)
                Total number of padded tokens. Returned as tensor for CUDA graph compatibility.
            - num_non_exiting_tiles: [1], int32 (device tensor)
                Number of non-exiting (active) tiles.

    Example:
        >>> import torch
        >>> from flashinfer.cute_dsl_moe_utils import moe_sort
        >>> from flashinfer.fused_moe.utils import make_random_topk_ids
        >>>
        >>> num_tokens, num_experts, top_k = 128, 8, 2
        >>> token_selected_experts = make_random_topk_ids(num_experts, num_tokens, top_k, device="cuda")
        >>> token_final_scales = torch.randn(num_tokens, top_k, device="cuda")
        >>>
        >>> (tile_idx_to_expert_idx, tile_idx_to_mn_limit,
        ...  expanded_idx_to_permuted_idx, permuted_idx_to_expanded_idx,
        ...  total_num_padded_tokens, num_non_exiting_tiles) = moe_sort(
        ...     token_selected_experts, token_final_scales,
        ...     num_experts=num_experts, top_k=top_k)
    """
    # Validate inputs
    assert token_selected_experts.dim() == 2, "token_selected_experts must be 2D"
    assert token_final_scales.dim() == 2, "token_final_scales must be 2D"

    num_tokens = token_selected_experts.size(0)
    assert token_selected_experts.size(1) == top_k, (
        "token_selected_experts.size(1) must equal top_k"
    )
    assert token_final_scales.size(0) == num_tokens, (
        "token_final_scales.size(0) must equal num_tokens"
    )
    assert token_final_scales.size(1) == top_k, (
        "token_final_scales.size(1) must equal top_k"
    )

    if num_local_experts is None:
        num_local_experts = num_experts

    device = token_selected_experts.device

    # Calculate buffer sizes
    max_num_tiles = get_max_num_tiles(
        num_tokens, top_k, num_local_experts, tile_tokens_dim
    )
    max_num_permuted_tokens = get_max_num_permuted_tokens(
        num_tokens, top_k, num_local_experts, tile_tokens_dim
    )

    # Ensure inputs are contiguous and correct dtypes
    token_selected_experts = token_selected_experts.contiguous()
    if token_selected_experts.dtype != torch.int32:
        token_selected_experts = token_selected_experts.to(torch.int32)

    token_final_scales = token_final_scales.contiguous()

    # Use pre-allocated buffers if provided, otherwise allocate new ones
    # Pre-allocation is required for CUDA graph compatibility
    #
    # Entries outside the active prefix are intentionally uninitialized.
    # Routing writes [0, num_non_exiting_tiles), and both GEMMs consume exactly
    # that count. This also holds for Rubin 2-CTA and cluster_shape_n > 1
    # tactics, whose clusters cover exactly one routing tile; tactics with a
    # cluster spanning several routing tiles, which would require
    # rounded/padded metadata entries, are rejected before moe_sort (see
    # rubin_moe_cluster_covers_one_tile).
    if out_tile_idx_to_expert_idx is not None:
        tile_idx_to_expert_idx = out_tile_idx_to_expert_idx
    else:
        tile_idx_to_expert_idx = torch.empty(
            (max_num_tiles,), dtype=torch.int32, device=device
        )

    if out_tile_idx_to_mn_limit is not None:
        tile_idx_to_mn_limit = out_tile_idx_to_mn_limit
    else:
        tile_idx_to_mn_limit = torch.empty(
            (max_num_tiles,), dtype=torch.int32, device=device
        )

    if out_expanded_idx_to_permuted_idx is not None:
        expanded_idx_to_permuted_idx = out_expanded_idx_to_permuted_idx
    else:
        expanded_idx_to_permuted_idx = torch.empty(
            (num_tokens, top_k), dtype=torch.int32, device=device
        )

    if out_permuted_idx_to_expanded_idx is not None:
        permuted_idx_to_expanded_idx = out_permuted_idx_to_expanded_idx
    else:
        permuted_idx_to_expanded_idx = torch.empty(
            (max_num_permuted_tokens,), dtype=torch.int32, device=device
        )

    if out_total_num_padded_tokens is not None:
        total_num_padded_tokens_tensor = out_total_num_padded_tokens
    else:
        total_num_padded_tokens_tensor = torch.empty(
            (1,), dtype=torch.int32, device=device
        )

    if out_num_non_exiting_tiles is not None:
        num_non_exiting_tiles = out_num_non_exiting_tiles
    else:
        num_non_exiting_tiles = torch.empty((1,), dtype=torch.int32, device=device)

    # Expert counts buffer, required by the cooperative and multi-kernel routing
    # paths. The block, dynamic-block and (SM90+ only) single-cluster kernels
    # route small batches without it; 1024 tokens on SM90+ and 4 tokens before
    # SM90 are conservative bounds of those kernels' limits.
    # Required size: 2 * num_experts. The kernel zeros this internally via
    # launchInitExpertCounts before reading, so no Python-side init is needed
    # (matching trt-llm's torch::empty allocation pattern).
    expert_counts_min_tokens = 1024 if get_compute_capability(device)[0] >= 9 else 4
    if num_tokens > expert_counts_min_tokens:
        expert_counts = torch.empty(
            (2 * num_experts,), dtype=torch.int32, device=device
        )
        expert_counts_ptr = expert_counts.data_ptr()
    else:
        expert_counts_ptr = 0  # Will be set to nullptr in kernel

    # Get the JIT module and call the kernel
    module = _get_moe_utils_module()
    func = module["flashinfer_moe_sort"]

    # Get PyTorch's current stream for CUDA graph compatibility
    cuda_stream_ptr = _get_cuda_stream_ptr()

    func(
        # Inputs
        token_selected_experts.data_ptr(),
        token_final_scales.data_ptr(),
        num_tokens,
        num_experts,
        top_k,
        local_expert_offset,
        num_local_experts,
        tile_tokens_dim,
        enable_pdl,
        # Outputs
        tile_idx_to_expert_idx.data_ptr(),
        tile_idx_to_mn_limit.data_ptr(),
        expanded_idx_to_permuted_idx.data_ptr(),
        permuted_idx_to_expanded_idx.data_ptr(),
        total_num_padded_tokens_tensor.data_ptr(),
        num_non_exiting_tiles.data_ptr(),
        # Optional buffer
        expert_counts_ptr,
        # CUDA stream for CUDA graph compatibility
        cuda_stream_ptr,
        padding,
    )

    # Return total_num_padded_tokens as tensor for CUDA graph compatibility
    # (avoiding .item() which causes CPU-GPU sync)
    return (
        tile_idx_to_expert_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens_tensor,
        num_non_exiting_tiles,
    )


# ============================== Activation Functions ==============================


def moe_activation(
    input: torch.Tensor,
    output: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    activation_type: MoeActivationType,
    max_num_permuted_tokens: int,
    tile_size: int,
    enable_pdl: bool = False,
) -> None:
    """
    Apply activation function to MoE intermediate outputs.

    This is a generic activation function that supports multiple activation types.
    For convenience, use the specific wrappers like moe_swiglu(), moe_gelu(), etc.
    Only rows below their tile's ``tile_idx_to_mn_limit``, in the first
    ``num_non_exiting_tiles`` tiles, are written.

    Args:
        input: Input tensor. For GLU activations (Swiglu, Geglu), shape is
               [num_permuted_tokens, 2 * interm_size] where first half is linear
               projection and second half is gate. For non-GLU activations,
               shape is [num_permuted_tokens, interm_size].
               Supported dtypes: float16, bfloat16.
        output: Output tensor of shape [num_permuted_tokens, interm_size].
        tile_idx_to_mn_limit: Valid token count per tile from moe_sort.
                             Shape: [num_tiles].
        num_non_exiting_tiles: Number of valid tiles (scalar on device).
        activation_type: Type of activation to apply. See MoeActivationType.
        max_num_permuted_tokens: Maximum number of permuted tokens.
        tile_size: Tile size for scheduling.
        enable_pdl: Enable Programmatic Dependent Launch for better kernel overlap.
                    Default is False.
    """
    module = _get_moe_utils_module()
    dtype_suffix = _get_dtype_suffix(input.dtype)

    interm_size = output.shape[-1]

    func_name = f"flashinfer_moe_activation_{dtype_suffix}"
    func = module[func_name]

    func(
        input.data_ptr(),
        output.data_ptr(),
        tile_idx_to_mn_limit.data_ptr(),
        num_non_exiting_tiles.data_ptr(),
        int(activation_type),
        max_num_permuted_tokens,
        interm_size,
        tile_size,
        enable_pdl,
        _get_cuda_stream_ptr(),
    )


def moe_swiglu(
    input: torch.Tensor,
    output: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    max_num_permuted_tokens: int,
    tile_size: int,
    enable_pdl: bool = False,
) -> None:
    """
    Apply SwiGLU activation for MoE intermediate outputs.

    SwiGLU(x, gate) = SiLU(gate) * x = gate * sigmoid(gate) * x

    Args:
        input: Input tensor of shape [num_permuted_tokens, 2 * interm_size].
               First half is the linear projection, second half is the gate.
               Supported dtypes: float16, bfloat16.
        output: Output tensor of shape [num_permuted_tokens, interm_size].
        tile_idx_to_mn_limit: Valid token count per tile from moe_sort.
                             Shape: [num_tiles].
        num_non_exiting_tiles: Number of valid tiles (scalar on device).
        max_num_permuted_tokens: Maximum number of permuted tokens.
        tile_size: Tile size for scheduling.
        enable_pdl: Enable Programmatic Dependent Launch for better kernel overlap.
                    Default is False.
    """
    moe_activation(
        input=input,
        output=output,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        num_non_exiting_tiles=num_non_exiting_tiles,
        activation_type=MoeActivationType.Swiglu,
        max_num_permuted_tokens=max_num_permuted_tokens,
        tile_size=tile_size,
        enable_pdl=enable_pdl,
    )


def moe_geglu(
    input: torch.Tensor,
    output: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    max_num_permuted_tokens: int,
    tile_size: int,
    enable_pdl: bool = False,
) -> None:
    """
    Apply GeGLU activation for MoE intermediate outputs.

    GeGLU(x, gate) = GELU(gate) * x

    Args:
        input: Input tensor of shape [num_permuted_tokens, 2 * interm_size].
               First half is the linear projection, second half is the gate.
               Supported dtypes: float16, bfloat16.
        output: Output tensor of shape [num_permuted_tokens, interm_size].
        tile_idx_to_mn_limit: Valid token count per tile from moe_sort.
                             Shape: [num_tiles].
        num_non_exiting_tiles: Number of valid tiles (scalar on device).
        max_num_permuted_tokens: Maximum number of permuted tokens.
        tile_size: Tile size for scheduling.
        enable_pdl: Enable Programmatic Dependent Launch for better kernel overlap.
                    Default is False.
    """
    moe_activation(
        input=input,
        output=output,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        num_non_exiting_tiles=num_non_exiting_tiles,
        activation_type=MoeActivationType.Geglu,
        max_num_permuted_tokens=max_num_permuted_tokens,
        tile_size=tile_size,
        enable_pdl=enable_pdl,
    )


def moe_gelu(
    input: torch.Tensor,
    output: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    max_num_permuted_tokens: int,
    tile_size: int,
    enable_pdl: bool = False,
) -> None:
    """
    Apply GELU activation for MoE intermediate outputs.

    GELU(x) = x * Phi(x) where Phi is the CDF of standard normal distribution.

    Args:
        input: Input tensor of shape [num_permuted_tokens, interm_size].
               Supported dtypes: float16, bfloat16.
        output: Output tensor of shape [num_permuted_tokens, interm_size].
        tile_idx_to_mn_limit: Valid token count per tile from moe_sort.
                             Shape: [num_tiles].
        num_non_exiting_tiles: Number of valid tiles (scalar on device).
        max_num_permuted_tokens: Maximum number of permuted tokens.
        tile_size: Tile size for scheduling.
        enable_pdl: Enable Programmatic Dependent Launch for better kernel overlap.
                    Default is False.
    """
    moe_activation(
        input=input,
        output=output,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        num_non_exiting_tiles=num_non_exiting_tiles,
        activation_type=MoeActivationType.Gelu,
        max_num_permuted_tokens=max_num_permuted_tokens,
        tile_size=tile_size,
        enable_pdl=enable_pdl,
    )


def moe_silu(
    input: torch.Tensor,
    output: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    max_num_permuted_tokens: int,
    tile_size: int,
    enable_pdl: bool = False,
) -> None:
    """
    Apply SiLU (Swish) activation for MoE intermediate outputs.

    SiLU(x) = x * sigmoid(x)

    Args:
        input: Input tensor of shape [num_permuted_tokens, interm_size].
               Supported dtypes: float16, bfloat16.
        output: Output tensor of shape [num_permuted_tokens, interm_size].
        tile_idx_to_mn_limit: Valid token count per tile from moe_sort.
                             Shape: [num_tiles].
        num_non_exiting_tiles: Number of valid tiles (scalar on device).
        max_num_permuted_tokens: Maximum number of permuted tokens.
        tile_size: Tile size for scheduling.
        enable_pdl: Enable Programmatic Dependent Launch for better kernel overlap.
                    Default is False.
    """
    moe_activation(
        input=input,
        output=output,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        num_non_exiting_tiles=num_non_exiting_tiles,
        activation_type=MoeActivationType.Silu,
        max_num_permuted_tokens=max_num_permuted_tokens,
        tile_size=tile_size,
        enable_pdl=enable_pdl,
    )


def moe_relu(
    input: torch.Tensor,
    output: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    max_num_permuted_tokens: int,
    tile_size: int,
    enable_pdl: bool = False,
) -> None:
    """
    Apply ReLU activation for MoE intermediate outputs.

    ReLU(x) = max(0, x)

    Args:
        input: Input tensor of shape [num_permuted_tokens, interm_size].
               Supported dtypes: float16, bfloat16.
        output: Output tensor of shape [num_permuted_tokens, interm_size].
        tile_idx_to_mn_limit: Valid token count per tile from moe_sort.
                             Shape: [num_tiles].
        num_non_exiting_tiles: Number of valid tiles (scalar on device).
        max_num_permuted_tokens: Maximum number of permuted tokens.
        tile_size: Tile size for scheduling.
        enable_pdl: Enable Programmatic Dependent Launch for better kernel overlap.
                    Default is False.
    """
    moe_activation(
        input=input,
        output=output,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        num_non_exiting_tiles=num_non_exiting_tiles,
        activation_type=MoeActivationType.Relu,
        max_num_permuted_tokens=max_num_permuted_tokens,
        tile_size=tile_size,
        enable_pdl=enable_pdl,
    )
