# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Workspace, descriptor construction, compilation and launch for Blackwell inference.

The Blackwell frontend supplies native device checks and compiler targets.
Provider imports stay lazy and use the descriptor types from the selected package.
"""

from __future__ import annotations

import dataclasses
import math
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Optional, Tuple

import torch

from flashinfer.moe_ep._compat import deprecated_aliases
from flashinfer.moe_ep.config import Sm100SharedExpertConfig

from flashinfer.moe_ep.core.tuning_state import AutoTuningState

from flashinfer.moe_ep.shims.cutedsl_provider import (
    CuTeDslProviderName,
    kernel_entry_point,
    load_cutedsl_provider,
)
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import comm
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.kernel_helpers import (
    Mxfp8BlockSize,
    Nvfp4BlockSize,
    swizzled_flat_sf_size,
)

if TYPE_CHECKING:
    from flashinfer.moe_ep.tensors import MoEEpTensors

BlockScaledQuantKind = Literal["nvfp4", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4_mxfp8"]
BlockScaledTokenBackMode = Literal[
    "epi_warps", "standalone_warps", "reuse_dispatch_warps"
]
BlockScaledWorkIdMode = Literal["grid_stride", "atomic_counter"]
BlockScaledScheduleMode = Literal["grouped", "phase_interleave"]

# (act data dtype, act SF dtype, sf_vec_size, 2x-mode instruction K) per kind.
# The mxf8f6f4 UMMA path has instruction K 32 (64 in 2x mode); the fp4 pair
# kinds have 64 (128 in 2x mode) — see quant_def.QuantKind.instruction_k.
_KIND_TABLE: dict = {
    "nvfp4": (None, torch.float8_e4m3fn, Nvfp4BlockSize, 128),
    "mxfp8_e4m3": (torch.float8_e4m3fn, torch.float8_e8m0fnu, Mxfp8BlockSize, 64),
    "mxfp8_e5m2": (torch.float8_e5m2, torch.float8_e8m0fnu, Mxfp8BlockSize, 64),
    "mxfp4_mxfp8": (torch.float8_e4m3fn, torch.float8_e8m0fnu, Mxfp8BlockSize, 64),
}

TransformedBlockScaledWeights = Tuple[torch.Tensor, torch.Tensor]


def _fp4_storage_dtype() -> torch.dtype:
    return getattr(torch, "float4_e2m1fn_x2", torch.uint8)


def _to_cute(
    tensor: torch.Tensor, assumed_align: int = 16, dynamic_leading: bool = True
):
    """torch -> cute tensor via dlpack; leading dim marked dynamic by default."""
    import cutlass.torch as cutlass_torch

    cute_tensor = cutlass_torch.from_dlpack(tensor, assumed_align=assumed_align)
    if not dynamic_leading:
        return cute_tensor
    leading_dim = cutlass_torch.get_leading_dim(tensor)
    return cute_tensor.mark_layout_dynamic(leading_dim=leading_dim)


def _to_cute_ptr(tensor: torch.Tensor, assumed_align: int = 128):
    """Raw cute ``Uint8`` gmem pointer at ``tensor``'s base (opaque workspaces)."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.typing import AddressSpace

    return cute.runtime.make_ptr(
        cutlass.Uint8, tensor.data_ptr(), AddressSpace.gmem, assumed_align=assumed_align
    )


def _cu_stream(stream: torch.cuda.Stream):
    import cuda.bindings.driver as cuda

    return cuda.CUstream(stream.cuda_stream)


_MAX_ACTIVE_CLUSTERS_CACHE: dict = {}


def _max_active_clusters(cluster_size: int) -> int:
    """Occupancy probe, cached per device and cluster size."""
    key = (torch.cuda.current_device(), cluster_size)
    cached = _MAX_ACTIVE_CLUSTERS_CACHE.get(key)
    if cached is None:
        import cutlass.utils as cutlass_utils

        cached = int(cutlass_utils.HardwareInfo().get_max_active_clusters(cluster_size))
        _MAX_ACTIVE_CLUSTERS_CACHE[key] = cached
    return cached


@deprecated_aliases(apply_topk_at_fc1="apply_routing_weights_before_fc2")
@dataclasses.dataclass(frozen=True)
class BlockScaledMoeConfig:
    """Validated construction parameters for block-scaled inference and GenPhase."""

    num_total_experts: int
    max_tokens_per_rank: int
    num_topk: int
    hidden: int
    intermediate: int  # width after activation; the FC1 GEMM N is 2*intermediate
    rank: int
    world_size: int
    quant_kind: BlockScaledQuantKind = "mxfp8_e4m3"
    mma_tiler_mnk: Optional[Tuple[int, int, int]] = None  # None -> (256, 128, 2*ik)
    cluster_shape_mn: Tuple[int, int] = (2, 1)
    # Mixed-CGA launch: alongside the preferred clusters, fill leftover SMs with
    # smaller fallback clusters. None = uniform launch.
    fallback_cluster_shape_mn: Optional[Tuple[int, int]] = None
    # ("grouped" | "phase_interleave", optional hint); typed loosely so backend
    # configs can carry it as a plain (str, int|None) tuple.
    schedule_policy: Tuple[str, Optional[int]] = ("grouped", None)
    work_id_mode: BlockScaledWorkIdMode = "grid_stride"
    fc2_use_bulk: bool = False
    fc2_tma_stages: Optional[int] = None
    epi_flag_batches: Tuple[int, int] = (4, 2)
    token_in_flag_batch: int = 1
    token_padding_block: int = 64
    sf_padding_block: int = 128
    gate_up_clamp: Optional[float] = None
    reduce_topk_in_kernel: bool = False
    token_back_mode: BlockScaledTokenBackMode = "epi_warps"
    apply_routing_weights_before_fc2: bool = True
    max_sm_count: Optional[int] = None
    activation: Literal["swiglu", "situ"] = "swiglu"
    situ_beta: Optional[float] = None
    situ_linear_beta: Optional[float] = None
    swiglu_alpha: Optional[float] = dataclasses.field(default=None, kw_only=True)
    swiglu_beta: Optional[float] = dataclasses.field(default=None, kw_only=True)

    kernel_variant: Literal["inference", "genphase"] = "inference"
    combine_dtype: Literal["bf16", "nvfp4", "mxfp8"] = "bf16"
    batch_invariant: bool = dataclasses.field(default=False, kw_only=True)
    input_norm_const: float = dataclasses.field(default=1.0, kw_only=True)
    has_fc1_alpha: bool = dataclasses.field(default=True, kw_only=True)
    has_fc2_alpha: bool = dataclasses.field(default=True, kw_only=True)
    has_fc1_norm_const: bool = dataclasses.field(default=True, kw_only=True)
    shared_expert: Sm100SharedExpertConfig | None = dataclasses.field(
        default=None, kw_only=True
    )
    provider: CuTeDslProviderName = dataclasses.field(
        default="cutedsl_megamoe", kw_only=True
    )

    def __post_init__(self) -> None:
        """Validate dtype, geometry, epilogue and architecture-specific constraints."""
        if self.provider not in ("cutedsl_megamoe", "cutedsl_internal"):
            raise ValueError(f"unsupported CuTe DSL provider {self.provider!r}.")
        if self.provider == "cutedsl_internal" and self.batch_invariant:
            raise ValueError("cutedsl_internal does not support batch invariance.")
        if self.quant_kind not in _KIND_TABLE:
            raise ValueError(f"unsupported quant_kind {self.quant_kind!r}.")
        if self.kernel_variant not in ("inference", "genphase"):
            raise ValueError(f"unsupported kernel_variant {self.kernel_variant!r}.")
        if self.combine_dtype not in ("bf16", "nvfp4", "mxfp8"):
            raise ValueError(f"unsupported combine_dtype {self.combine_dtype!r}.")
        if self.shared_expert is not None:
            if not isinstance(self.shared_expert, Sm100SharedExpertConfig):
                raise ValueError(
                    "shared_expert must be Sm100SharedExpertConfig or None."
                )
            if (
                self.provider == "cutedsl_internal"
                and self.kernel_variant == "inference"
            ):
                raise ValueError(
                    "cutedsl_internal Blackwell Standard does not support a shared "
                    "expert. Select kernel_variant='genphase'."
                )
            if self.hidden % 128 or self.activation != "swiglu":
                raise ValueError(
                    "Shared fusion requires SwiGLU and 128-aligned hidden size."
                )
            if self.swiglu_alpha is not None or self.swiglu_beta is not None:
                raise ValueError("Shared fusion requires default SwiGLU constants.")
            if (
                self.batch_invariant
                or self.reduce_topk_in_kernel
                or self.combine_dtype != "bf16"
                or getattr(self, "use_custom_finalize", False)
                or getattr(self, "use_persistent_finalize_kernel", False)
                or getattr(self, "enable_fc1_activation_per_token_scale", False)
            ):
                raise ValueError(
                    "Shared fusion requires ordinary separate BF16 reduction."
                )
        if self.kernel_variant == "genphase" and self.combine_dtype != "bf16":
            raise ValueError("GenPhase requires BF16 combine.")
        if self.combine_dtype != "bf16" and self.reduce_topk_in_kernel:
            raise ValueError("Quantized combine requires separate top-k reduction.")
        if (
            self.combine_dtype == "nvfp4"
            and self.fc2_use_bulk
            and self.token_back_mode == "epi_warps"
        ):
            raise ValueError(
                "NVFP4 combine bulk stores require a token-back data path."
            )
        if (
            not self.batch_invariant
            and type(self).__name__ != "Sm100BlockScaledMoeConfig"
            and (self.swiglu_alpha is not None or self.swiglu_beta is not None)
        ):
            raise ValueError("custom activation constants require batch_invariant=True")
        if self.activation not in ("swiglu", "situ"):
            raise ValueError("activation must be 'swiglu' or 'situ'.")
        if self.activation == "situ" and not self.batch_invariant:
            for name in ("situ_beta", "situ_linear_beta"):
                value = getattr(self, name)
                if name == "situ_linear_beta" and value is None:
                    continue
                if value is None or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"SiTU requires positive, finite {name}.")
            if self.gate_up_clamp is not None:
                raise ValueError("SiTU does not support gate_up_clamp.")
        elif self.activation != "situ" and (
            self.situ_beta is not None or self.situ_linear_beta is not None
        ):
            raise ValueError("SiTU beta parameters require activation='situ'.")
        for name in (
            "num_total_experts",
            "max_tokens_per_rank",
            "num_topk",
            "hidden",
            "intermediate",
            "world_size",
            "token_padding_block",
            "sf_padding_block",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive Python integer.")
        if type(self.rank) is not int or not (0 <= self.rank < self.world_size):
            raise ValueError(f"invalid rank/world_size {self.rank}/{self.world_size}.")
        for name in (
            "fc2_use_bulk",
            "reduce_topk_in_kernel",
            "apply_routing_weights_before_fc2",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a Python bool.")
        if self.num_total_experts > 16384:
            raise ValueError(
                "block-scaled routing supports at most 16384 global experts."
            )
        if self.num_topk > self.num_total_experts:
            raise ValueError("num_topk must not exceed num_total_experts.")
        if self.padded_tokens_per_rank * self.num_topk > 2097152:
            raise ValueError(
                "block-scaled routing supports at most 2097152 routes per rank."
            )
        if self.num_total_experts % self.world_size != 0:
            raise ValueError(
                f"num_total_experts ({self.num_total_experts}) must divide evenly "
                f"across world_size ({self.world_size})."
            )
        vec = self.sf_vec_size
        if self.hidden % self.hidden_alignment != 0:
            raise ValueError(
                f"hidden ({self.hidden}) must be a multiple of {self.hidden_alignment} "
                f"for {self.quant_kind}."
            )
        if self.intermediate % (2 * vec) != 0 or self.intermediate % 32 != 0:
            raise ValueError(
                f"intermediate ({self.intermediate}) must be a multiple of "
                f"{max(2 * vec, 32)} (gate/up interleave + SF blocks) for "
                f"{self.quant_kind}."
            )
        if self.quant_kind == "mxfp4_mxfp8" and self.intermediate % 128:
            raise ValueError("mxfp4_mxfp8 intermediate must be a multiple of 128.")
        tiler = self.resolved_mma_tiler_mnk
        instruction_k = self.instruction_k
        if len(tiler) != 3:
            raise ValueError("mma_tiler_mnk must be a 3-tuple.")
        if any(type(dim) is not int or dim <= 0 for dim in tiler):
            raise ValueError(
                "mma_tiler_mnk dimensions must be positive Python integers."
            )
        if tiler[0] not in (128, 256):
            raise ValueError(
                f"block-scaled instruction M must be 128 or 256, got {tiler[0]}."
            )
        if tiler[1] not in (64, 128, 256):
            raise ValueError(
                f"block-scaled instruction N must be 64, 128, or 256, got {tiler[1]}."
            )
        allowed_k: tuple[int, ...] = (2 * instruction_k, 4 * instruction_k)
        if (
            self.batch_invariant
            and self.kernel_variant == "inference"
            and self.quant_kind != "nvfp4"
        ):
            # Blackwell MX's canonical K128 stage may also group eight K32 atoms.
            allowed_k += (256,)
        if tiler[2] not in allowed_k:
            raise ValueError(
                f"block-scaled {self.quant_kind} tile K must be {2 * instruction_k} or "
                f"{4 * instruction_k}, got {tiler[2]}."
            )
        if (
            self.quant_kind == "nvfp4"
            and tiler[1] == 256
            and tiler[2] == 4 * instruction_k
        ):
            raise ValueError("nvfp4 does not support (N=256, K=4x-instruction) tiles.")
        if len(self.cluster_shape_mn) != 2:
            raise ValueError("cluster_shape_mn must be a 2-tuple.")
        cm, cn = self.cluster_shape_mn
        if type(cm) is not int or cm <= 0 or cm > 16 or cm & (cm - 1):
            raise ValueError("cluster M must be a power of two no greater than 16.")
        if type(cn) is not int or cn != 1:
            raise ValueError("the swap-AB FC12 path requires cluster N=1.")
        if tiler[0] == 256 and self.cluster_shape_mn[0] % 2 != 0:
            raise ValueError("instruction M 256 requires an even cluster M.")
        # Each CTA of a cluster loads 1/M of the token scale-factor tile (N
        # rounded up to 128 rows, one byte per K / sf_vec_size block) and
        # multicasts it. TMA needs each slice's shared-memory destination
        # 128-byte aligned, so a smaller slice faults with a misaligned
        # address. Fallback clusters divide M and load whole multiples.
        sfb_tile_bytes = -(-tiler[1] // 128) * 128 * (tiler[2] // vec)
        if sfb_tile_bytes % (128 * cm) != 0:
            raise ValueError(
                f"cluster M {cm} splits the {sfb_tile_bytes}-byte token "
                f"scale-factor tile of {self.quant_kind} tile {tiler} into "
                "slices smaller than 128 bytes; use cluster M <= "
                f"{sfb_tile_bytes // 128}."
            )
        if self.fallback_cluster_shape_mn is not None:
            fallback = tuple(self.fallback_cluster_shape_mn)
            if fallback == tuple(self.cluster_shape_mn):
                # Kernel-side NonClcMixedCgaConfig collapses this to a uniform
                # launch; normalize here so downstream logic sees one spelling.
                object.__setattr__(self, "fallback_cluster_shape_mn", None)
            else:
                if len(fallback) != 2:
                    raise ValueError("fallback_cluster_shape_mn must be a 2-tuple.")
                if any(type(dim) is not int or dim <= 0 for dim in fallback):
                    raise ValueError(
                        "fallback_cluster_shape_mn dimensions must be positive."
                    )
                if fallback[1] != 1:
                    raise ValueError(
                        "the swap-AB FC12 fallback path requires cluster N=1."
                    )
                if any(
                    preferred % fb != 0
                    for preferred, fb in zip(
                        self.cluster_shape_mn, fallback, strict=True
                    )
                ):
                    raise ValueError(
                        "every preferred cluster dimension must be divisible by "
                        "its fallback dimension."
                    )
                if tiler[0] == 256 and fallback[0] % 2 != 0:
                    raise ValueError(
                        "instruction M 256 requires an even fallback cluster M."
                    )
                if self.max_sm_count is not None:
                    raise ValueError(
                        "max_sm_count is not supported together with "
                        "fallback_cluster_shape_mn (mixed-CGA occupancy is "
                        "resolved from the hardware probe)."
                    )
        if (
            self.shared_expert is not None
            and self.fallback_cluster_shape_mn is not None
            and self.kernel_variant != "inference"
        ):
            raise ValueError("GenPhase shared fusion requires uniform clusters.")
        if self.token_padding_block % 64 != 0:
            raise ValueError("token_padding_block must be a multiple of 64.")
        if self.sf_padding_block % 128 != 0:
            raise ValueError("sf_padding_block must be a multiple of 128.")
        if tiler[1] % self.token_padding_block != 0:
            raise ValueError(
                f"mma tiler N ({tiler[1]}) must be a whole number of token "
                f"padding blocks ({self.token_padding_block})."
            )
        if len(self.schedule_policy) != 2:
            raise ValueError("schedule_policy requires (mode, hint).")
        mode, hint = self.schedule_policy
        if mode not in ("grouped", "phase_interleave"):
            raise ValueError(f"unknown schedule mode {mode!r}.")
        if hint is not None and (type(hint) is not int or hint <= 0):
            raise ValueError("schedule hint must be a positive Python integer or None.")
        if self.work_id_mode not in ("grid_stride", "atomic_counter"):
            raise ValueError(f"unknown work_id_mode {self.work_id_mode!r}.")
        if self.token_back_mode not in (
            "epi_warps",
            "standalone_warps",
            "reuse_dispatch_warps",
        ):
            raise ValueError(f"unknown token_back_mode {self.token_back_mode!r}.")
        if mode == "phase_interleave" and self.work_id_mode != "atomic_counter":
            raise ValueError(
                "schedule_policy 'phase_interleave' requires "
                "work_id_mode='atomic_counter'."
            )
        if len(self.epi_flag_batches) != 2:
            raise ValueError("epi_flag_batches requires (FC1, FC2) values.")
        if any(
            type(batch) is not int or not 1 <= batch <= 4
            for batch in self.epi_flag_batches
        ):
            raise ValueError("block-scaled epi_flag_batches values must be in [1, 4].")
        if (
            type(self.token_in_flag_batch) is not int
            or not 1 <= self.token_in_flag_batch <= 32
        ):
            raise ValueError("token_in_flag_batch must be in [1, 32].")
        if self.max_sm_count is not None and (
            type(self.max_sm_count) is not int or self.max_sm_count < cm
        ):
            raise ValueError("max_sm_count must accommodate at least one cluster.")
        if (
            not self.batch_invariant
            and self.gate_up_clamp is not None
            and (not math.isfinite(self.gate_up_clamp) or self.gate_up_clamp < 0)
        ):
            raise ValueError("gate_up_clamp must be finite and nonnegative.")
        if self.fc2_tma_stages is not None and not (
            type(self.fc2_tma_stages) is int
            and 1 <= self.fc2_tma_stages <= tiler[1] // 64
        ):
            raise ValueError(
                f"fc2_tma_stages must be in [1, {tiler[1] // 64}] for tiler N "
                f"{tiler[1]}."
            )
        if self.reduce_topk_in_kernel and not self.apply_routing_weights_before_fc2:
            raise ValueError(
                "reduce_topk_in_kernel requires "
                "apply_routing_weights_before_fc2=True (the in-kernel reduce "
                "red-adds already-weighted terms)."
            )

        if self.kernel_variant == "genphase":
            if self.padded_tokens_per_rank > 1024:
                raise ValueError("GenPhase supports at most 1024 tokens per rank.")
            n64_decode = (
                self.cluster_shape_mn in ((2, 1), (4, 1))
                and tiler == (256, 64, 128)
                and (
                    self.quant_kind in ("mxfp8_e4m3", "mxfp8_e5m2")
                    or (
                        self.quant_kind == "mxfp4_mxfp8"
                        and self.cluster_shape_mn == (4, 1)
                    )
                )
            )
            if (
                self.cluster_shape_mn != (4, 1) and not n64_decode
            ) or self.fallback_cluster_shape_mn is not None:
                raise ValueError(
                    "GenPhase requires uniform cluster (4, 1), or an admitted N64 decode geometry at (2, 1) or (4, 1)."
                )
            if not self.fc2_use_bulk:
                raise ValueError("GenPhase requires fc2_use_bulk=True.")
            if tiler[1] not in (128, 256) and not n64_decode:
                raise ValueError(
                    "GenPhase requires tile N 128 or 256, or an admitted N64 decode geometry."
                )
            if n64_decode and self.world_size > 1 and mode == "phase_interleave":
                # EP1 phase-interleave coverage does not establish multirank
                # liveness: an EP2 dense/replay case stalls with this geometry.
                # Reject before allocation or compilation; autotune applies
                # this same config validation before compilation.
                raise ValueError(
                    "GenPhase N64 with world_size > 1 requires grouped scheduling; "
                    "multirank phase_interleave is not qualified."
                )
            gather_tile_k = 2 * _KIND_TABLE[self.quant_kind][3]
            if tiler[2] != gather_tile_k:
                raise ValueError(
                    f"GenPhase {self.quant_kind} requires tile K {gather_tile_k} "
                    "so each gathered row occupies one 128-byte swizzle atom."
                )
            if self.sf_padding_block != 128 or 128 % self.token_padding_block:
                raise ValueError(
                    "GenPhase requires SF padding 128 and token padding 64 or 128."
                )
            if self.token_back_mode != "epi_warps" or self.token_in_flag_batch != 1:
                raise ValueError(
                    "GenPhase does not use token-back or token-in flag knobs."
                )

        from flashinfer.moe_ep.backends.mega.kernel.sm100.common.block_scaled_batch_invariant import (
            validate_block_scaled_batch_invariant,
        )

        if type(self.batch_invariant) is not bool:
            raise ValueError("batch_invariant must be a bool.")
        if self.batch_invariant:
            # NVFP4 binds three expert scalars; MX modes have no such operands.
            expected_scalars = self.quant_kind == "nvfp4"
            for name in ("has_fc1_alpha", "has_fc2_alpha", "has_fc1_norm_const"):
                if getattr(self, name) is not expected_scalars:
                    raise ValueError(
                        f"batch_invariant workspace requires {name}={expected_scalars}."
                    )
        validate_block_scaled_batch_invariant(self)

    @property
    def experts_per_rank(self) -> int:
        return self.num_total_experts // self.world_size

    @property
    def padded_tokens_per_rank(self) -> int:
        """Physical capacity keeps the router's four-int vector loads in bounds."""
        multiple = 4 // math.gcd(self.num_topk, 4)
        return (self.max_tokens_per_rank + multiple - 1) // multiple * multiple

    @property
    def sf_vec_size(self) -> int:
        return _KIND_TABLE[self.quant_kind][2]

    @property
    def hidden_alignment(self) -> int:
        return 4 * self.sf_vec_size

    @property
    def instruction_k(self) -> int:
        return _KIND_TABLE[self.quant_kind][3]

    @property
    def resolved_mma_tiler_mnk(self) -> Tuple[int, int, int]:
        if self.mma_tiler_mnk is not None:
            return self.mma_tiler_mnk
        return (256, 128, 2 * self.instruction_k)

    @property
    def torch_act_data_dtype(self) -> torch.dtype:
        dtype = _KIND_TABLE[self.quant_kind][0]
        return _fp4_storage_dtype() if dtype is None else dtype

    @property
    def torch_weight_data_dtype(self) -> torch.dtype:
        if self.quant_kind in ("nvfp4", "mxfp4_mxfp8"):
            return _fp4_storage_dtype()
        return self.torch_act_data_dtype

    @property
    def torch_act_sf_dtype(self) -> torch.dtype:
        return _KIND_TABLE[self.quant_kind][1]


class BlockScaledSymmBuffer:
    """Shared session workspace for the block-scaled inference mega kernel.

    Owns the staging tensors the backend fills (``x``, ``x_sf``, ``topk_idx``,
    ``topk_weights``), the kernel + device workspaces, and the compile cache.
    Construct through an architecture-specific subclass.
    """

    _architecture: str
    device: torch.device
    kernel: Any
    sf_cols: int
    local_workspace: torch.Tensor
    tmp_workspace: torch.Tensor | None
    shared_workspace: torch.Tensor | None
    x: torch.Tensor
    x_sf: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor
    _pre_reduced_activation: torch.Tensor | None
    _pre_reduced_activation_sf: torch.Tensor | None
    output_activation: torch.Tensor
    fc1_alpha: torch.Tensor | None
    fc2_alpha: torch.Tensor | None
    fc1_norm_const: torch.Tensor | None
    fc1_activation_per_token_scale: torch.Tensor | None
    shared_x: torch.Tensor
    shared_x_sf: torch.Tensor
    shared_x_sf_linear: torch.Tensor
    shared_output: torch.Tensor

    @staticmethod
    def _require_device() -> None:
        raise NotImplementedError("An architecture adapter must validate the device.")

    @staticmethod
    def _configure_dsl() -> None:
        raise NotImplementedError(
            "An architecture adapter must select the compiler target."
        )

    def __init__(
        self, config: BlockScaledMoeConfig, *, process_group=None, _prepared=None
    ) -> None:
        """Allocate staging, output and kernel storage collectively before capture."""
        self.config = config
        self._process_group = process_group
        self._shared_scratch = _prepared is not None
        if _prepared is None:
            _prepared = comm.prepare_local(
                lambda: self._prepare_session_local(config),
                config.world_size,
                process_group,
                phase="session local allocation",
            )
        self.__dict__.update(_prepared)
        self._tuning_state = AutoTuningState()
        self._allocate_session_symmetric(grouped=self._shared_scratch)

        self._compiled: Optional[Any] = None
        self._launch_key: Optional[tuple] = None
        self._launch_kwargs: Optional[dict] = None
        self._launch_weights: Optional[
            Tuple[TransformedBlockScaledWeights, TransformedBlockScaledWeights]
        ] = None
        self._shared_weights: (
            tuple[TransformedBlockScaledWeights, TransformedBlockScaledWeights] | None
        ) = None
        self._staged_tokens: Optional[int] = None
        self._tuning_inputs: tuple[MoEEpTensors, bool] | None = None
        self._destroyed = False

    @classmethod
    def _prepare_device(cls) -> torch.device:
        comm.ensure_not_capturing("block-scaled mega workspace allocation")
        cls._require_device()
        cls._configure_dsl()
        device = torch.device("cuda", torch.cuda.current_device())
        # The driver occupancy query needs a current primary context.
        torch.cuda.current_stream(device)
        return device

    @classmethod
    def _prepare_session_local(
        cls, cfg, *, device=None, kernel=None, scratch=None
    ) -> dict:
        """Finish every local allocation before entering the symmetric heap."""
        if kernel is None:
            device = cls._prepare_device()
            kernel = cls._build_kernel(cfg)
        prepared = dict(
            device=device,
            kernel=kernel,
            sf_cols=int(
                kernel.token_comm.plain_activation_sf_row_elements
                if cfg.kernel_variant == "genphase"
                else kernel.token_comm.activation_sf_hidden_padded
            ),
            topk_idx=torch.full(
                (cfg.padded_tokens_per_rank, cfg.num_topk),
                -1,
                dtype=torch.int32,
                device=device,
            ),
            output_activation=(
                None
                if cfg.reduce_topk_in_kernel
                else torch.zeros(
                    (cfg.padded_tokens_per_rank, cfg.hidden),
                    dtype=torch.bfloat16,
                    device=device,
                )
            ),
            local_workspace=cls._prepare_kernel_workspace_local(kernel),
            tmp_workspace=(
                cls._prepare_kernel_tmp_local(cfg, kernel)
                if scratch is None
                else scratch
            ),
        )
        if cfg.shared_expert is not None:
            tokens, hidden = cfg.padded_tokens_per_rank, cfg.hidden
            dtype, scale_dtype, vector_size, _ = _KIND_TABLE[cfg.shared_expert.kind]
            sf_columns = hidden // vector_size
            prepared.update(
                shared_x=torch.empty((tokens, hidden), dtype=dtype, device=device),
                shared_x_sf_linear=torch.empty(
                    (tokens, sf_columns), dtype=scale_dtype, device=device
                ),
                shared_x_sf=torch.empty(
                    (swizzled_flat_sf_size(tokens, sf_columns),),
                    dtype=scale_dtype,
                    device=device,
                ),
                shared_output=torch.empty(
                    (tokens, hidden), dtype=torch.bfloat16, device=device
                ),
            )
        for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const"):
            prepared[name] = (
                torch.ones(cfg.experts_per_rank, dtype=torch.float32, device=device)
                if cfg.quant_kind == "nvfp4"
                else None
            )
            if cfg.batch_invariant and getattr(cfg, f"has_{name}") is not (
                prepared[name] is not None
            ):
                raise ValueError(
                    f"batch_invariant scale presence does not match {name}."
                )
        if prepared["topk_idx"].data_ptr() % 16:
            raise RuntimeError("routing index tensor must be 16-byte aligned.")
        return prepared

    @classmethod
    def _prepare_shared_scratch_group(cls, configs, process_group) -> tuple[dict, ...]:
        def prepare():
            device = cls._prepare_device()
            kernels = tuple(
                cls._build_kernel(config, separate_tmp=True) for config in configs
            )
            if any(
                not getattr(kernel, "separate_tmp_buffer", False) for kernel in kernels
            ):
                raise ValueError(
                    "shared scratch requires separate NVLink temporary storage"
                )
            sizes = tuple(
                max(int(kernel.get_tmp_buffer_bytes()), 1) for kernel in kernels
            )
            scratch = torch.empty((max(sizes),), dtype=torch.uint8, device=device)
            return tuple(
                cls._prepare_session_local(
                    cfg, device=device, kernel=kernel, scratch=scratch[:nbytes]
                )
                for cfg, kernel, nbytes in zip(configs, kernels, sizes, strict=True)
            )

        return comm.prepare_local(
            prepare,
            configs[0].world_size,
            process_group,
            phase="shared scratch allocation",
        )

    def _allocate_session_symmetric(self, *, grouped: bool) -> None:
        cfg = self.config
        tokens = cfg.padded_tokens_per_rank
        columns = cfg.hidden // 2 if cfg.quant_kind == "nvfp4" else cfg.hidden
        sizes: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
            "x": ((tokens, columns), cfg.torch_act_data_dtype),
            "x_sf": ((tokens, self.sf_cols), cfg.torch_act_sf_dtype),
            "topk_weights": ((tokens, cfg.num_topk), torch.float32),
        }
        if cfg.reduce_topk_in_kernel:
            sizes["output_activation"] = ((tokens, cfg.hidden), torch.bfloat16)
        self.fc1_activation_per_token_scale = None
        if getattr(cfg, "enable_fc1_activation_per_token_scale", False):
            sizes["fc1_activation_per_token_scale"] = ((tokens,), torch.float32)
        shared_bytes = int(self.kernel._device_workspace.total_bytes("shared"))
        sizes["shared_workspace"] = ((max(shared_bytes, 1),), torch.uint8)

        def bind():
            if self.fc1_activation_per_token_scale is not None:
                self.fc1_activation_per_token_scale.fill_(1)
            self._bind_kernel_workspace(self.kernel)
            self._validate_batch_invariant_scalars()

        if not grouped:
            for name, (shape, dtype) in sizes.items():
                setattr(self, name, comm.sym_zeros(shape, dtype))
            comm.prepare_local(
                bind,
                cfg.world_size,
                self._process_group,
                phase="symmetric workspace binding",
            )
            return

        byte_sizes = {
            name: math.prod(shape) * dtype.itemsize
            for name, (shape, dtype) in sizes.items()
        }
        roots: dict[str, Any] = {}

        def bind_group():
            for name, (shape, dtype) in sizes.items():
                setattr(
                    self,
                    name,
                    comm.zero_sym_view(roots[name], shape, dtype, byte_sizes[name]),
                )
            bind()

        try:
            # Keep each raw root before rank-local conversion and pointer binding.
            for name, nbytes in byte_sizes.items():
                roots[name] = comm.prepare_local(
                    partial(comm.sym_empty_bytes, nbytes),
                    cfg.world_size,
                    self._process_group,
                    phase=f"symmetric workspace allocation ({name})",
                )
            comm.prepare_local(
                bind_group,
                cfg.world_size,
                self._process_group,
                phase="symmetric workspace binding",
            )
        except Exception:
            torch.cuda.synchronize()
            self._pre_reduced_activation = self._pre_reduced_activation_sf = None
            for name, root in reversed(tuple(roots.items())):
                setattr(self, name, None)
                comm.free_sym_root(root)
            raise

    def _validate_batch_invariant_scalars(self) -> None:
        if not self.config.batch_invariant:
            return
        for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const"):
            if getattr(self.config, f"has_{name}") is not (
                getattr(self, name) is not None
            ):
                raise ValueError(
                    f"batch_invariant scale presence does not match {name}."
                )

    @property
    def batch_invariant_fingerprint(self) -> Optional[str]:
        if not self.config.batch_invariant:
            return None
        from flashinfer.moe_ep.backends.mega.kernel.sm100.common.block_scaled_batch_invariant import (
            block_scaled_batch_invariant_fingerprint,
        )

        self._validate_batch_invariant_scalars()
        return block_scaled_batch_invariant_fingerprint(self.config)

    @staticmethod
    def _prepare_kernel_workspace_local(kernel) -> torch.Tensor:
        workspace = kernel._device_workspace
        local_bytes = int(workspace.total_bytes("local"))
        local = torch.zeros((max(local_bytes, 1),), dtype=torch.uint8, device="cuda")
        if local.data_ptr() % 128:
            raise RuntimeError("block-scaled mega workspaces must be 128-byte aligned.")
        return local

    @staticmethod
    def _prepare_kernel_tmp_local(cfg, kernel) -> torch.Tensor | None:
        if cfg.kernel_variant != "inference":
            return None
        return torch.empty(
            (max(int(kernel.get_tmp_buffer_bytes()), 1),),
            dtype=torch.uint8,
            device="cuda",
        )

    def _allocate_kernel_workspace(self, kernel, *, local_workspace=None) -> None:
        """Allocate kernel-owned storage; staging and output pointers stay stable."""
        cfg = self.config
        workspace = kernel._device_workspace
        shared_bytes = int(workspace.total_bytes("shared"))
        # Allocated fully zeroed, which covers require_zero_workspace_leading_bytes.
        if local_workspace is None:
            local_workspace, self.tmp_workspace = comm.prepare_local(
                lambda: (
                    self._prepare_kernel_workspace_local(kernel),
                    self._prepare_kernel_tmp_local(cfg, kernel),
                ),
                cfg.world_size,
                getattr(self, "_process_group", None),
                phase="kernel local allocation",
            )
        self.local_workspace = local_workspace
        self.shared_workspace = comm.sym_zeros((max(shared_bytes, 1),), torch.uint8)
        comm.prepare_local(
            lambda: self._bind_kernel_workspace(kernel),
            cfg.world_size,
            getattr(self, "_process_group", None),
            phase="symmetric workspace binding",
        )

    def _bind_kernel_workspace(self, kernel) -> None:
        cfg = self.config
        tokens = cfg.padded_tokens_per_rank
        workspace = kernel._device_workspace
        self._pre_reduced_activation = None
        self._pre_reduced_activation_sf = None
        if not cfg.reduce_topk_in_kernel:
            region = (
                kernel.pre_reduced_activation_region
                if cfg.kernel_variant == "genphase"
                else kernel.token_comm.pre_reduced_activation_region
            )
            start = workspace.offset(region)
            end = start + workspace.nbytes(region)
            # Byte views also cover packed FP4/FP8 payloads, which do not
            # support Torch masked_fill directly.
            self._pre_reduced_activation = self.shared_workspace[start:end].view(
                tokens, cfg.num_topk, -1
            )
            if cfg.combine_dtype != "bf16":
                region = kernel.token_comm.pre_reduced_activation_sf_region
                start = workspace.offset(region)
                end = start + workspace.nbytes(region)
                self._pre_reduced_activation_sf = self.shared_workspace[start:end].view(
                    tokens, cfg.num_topk, -1
                )
        if (
            self.local_workspace.data_ptr() % 128 != 0
            or self.shared_workspace.data_ptr() % 128 != 0
            or (
                self.tmp_workspace is not None
                and self.tmp_workspace.data_ptr() % 128 != 0
            )
        ):
            raise RuntimeError("block-scaled mega workspaces must be 128-byte aligned.")

        base, peer_offsets = comm.compute_peer_offsets(
            self.shared_workspace, cfg.world_size
        )
        self._symmetric_base = base
        self._peer_offsets = peer_offsets

    @classmethod
    def _build_kernel(cls, cfg: BlockScaledMoeConfig, *, separate_tmp: bool = False):
        import cutlass
        from cutlass.cute.nvgpu import OperandMajorMode

        from flashinfer.moe_ep.backends.mega.kernel.sm100.common.block_scaled_batch_invariant import (
            validate_block_scaled_batch_invariant,
        )

        if (
            cfg.provider == "cutedsl_internal"
            and cfg.kernel_variant == "genphase"
            and separate_tmp
        ):
            raise ValueError(
                "cutedsl_internal Blackwell GenPhase does not support shared scratch."
            )
        provider = load_cutedsl_provider(cfg.provider)
        ProblemDesc = provider.api.ProblemDesc
        ImplDesc = provider.api.ImplDesc
        CombineFormat = provider.quant_def.CombineFormat

        validate_block_scaled_batch_invariant(cfg)
        tiler = cfg.resolved_mma_tiler_mnk
        cluster_size = cfg.cluster_shape_mn[0] * cfg.cluster_shape_mn[1]
        preferred_count: Optional[int] = None
        fallback_count: Optional[int] = None
        if cfg.fallback_cluster_shape_mn is None:
            launch_clusters = _max_active_clusters(cluster_size)
            if cfg.max_sm_count is not None:
                requested = cfg.max_sm_count // cluster_size
                if requested <= 0:
                    raise ValueError(
                        "max_sm_count must cover at least one full cluster."
                    )
                launch_clusters = min(launch_clusters, requested)
        else:
            # Mirror the drop's launch_cluster_configuration()/max_active_clusters()
            # mixed recipe (tester/host_utils.py): pack preferred clusters at their
            # occupancy limit, then convert the leftover fallback CTA capacity into
            # whole preferred-sized groups of fallback clusters.
            fallback_size = (
                cfg.fallback_cluster_shape_mn[0] * cfg.fallback_cluster_shape_mn[1]
            )
            if cluster_size % fallback_size != 0:
                raise ValueError(
                    "preferred cluster size must be a multiple of the fallback "
                    "cluster size."
                )
            preferred_count = _max_active_clusters(cluster_size)
            fallback_occupancy = _max_active_clusters(fallback_size)
            fallback_capacity = fallback_occupancy * fallback_size
            preferred_capacity = preferred_count * cluster_size
            if fallback_capacity < preferred_capacity:
                raise ValueError(
                    "fallback cluster CTA capacity must not be smaller than "
                    "preferred cluster CTA capacity."
                )
            split_factor = cluster_size // fallback_size
            remaining = (fallback_capacity - preferred_capacity) // fallback_size
            fallback_count = remaining // split_factor * split_factor
            launch_clusters = preferred_count + fallback_count // split_factor

        from flashinfer.moe_ep.backends.mega.kernel.sm100.common.activation_batch_invariant import (
            batch_invariant_activation,
        )

        activation_variant = (
            batch_invariant_activation(cfg, family="next100", nondefault_only=True)
            if cfg.batch_invariant
            else None
        )
        problem_desc = ProblemDesc(
            {
                "expert_count": cfg.num_total_experts,
                "batch_invariant": cfg.batch_invariant,
                **(
                    {"batch_invariant_activation": activation_variant}
                    if activation_variant is not None
                    else {}
                ),
                "intermediate_gateup_size": 2 * cfg.intermediate,
                "hidden_size": cfg.hidden,
                "quant_kind": cfg.quant_kind,
                "a_major_mode": OperandMajorMode.K,
                "b_major_mode": OperandMajorMode.K,
                "combine_format": CombineFormat.parse(
                    {
                        "bf16": "bf16",
                        "nvfp4": "16e2m1xbf16",
                        "mxfp8": "32e4m3xe8m0",
                    }[cfg.combine_dtype]
                ),
                "gate_up_clamp": None
                if activation_variant is not None
                else cfg.gate_up_clamp,
                "situ_beta": None if activation_variant is not None else cfg.situ_beta,
                "situ_linear_beta": None
                if activation_variant is not None
                else cfg.situ_linear_beta,
                "world_size": cfg.world_size,
                "topk": cfg.num_topk,
                "topk_index_dtype": cutlass.Int32,
                "max_tokens_per_rank": cfg.padded_tokens_per_rank,
                "apply_topk_at_fc1": cfg.apply_routing_weights_before_fc2,
                **(
                    {
                        "shared_expert": True,
                        "shared_quant_kind": cfg.shared_expert.kind,
                        "shared_hidden_size": cfg.hidden,
                        "shared_intermediate_gateup_size": 2
                        * cfg.shared_expert.intermediate_size,
                        "shared_output_size": cfg.hidden,
                        "reduce_shared_output": True,
                    }
                    if cfg.shared_expert is not None
                    else {}
                ),
            }
        )
        impl_fields = {
            "architecture": cls._architecture,
            "mma_instruction_mnk": (tiler[0], tiler[1], cfg.instruction_k),
            "mma_tiler_mnk": tiler,
            "mma_k_mode": "1x",
            "cluster_shape_mn": tuple(cfg.cluster_shape_mn),
            "use_2cta_instrs": tiler[0] == 256,
            "schedule_policy": tuple(cfg.schedule_policy),
            "token_padding_block": cfg.token_padding_block,
            "sf_padding_block": cfg.sf_padding_block,
            "work_id_mode": cfg.work_id_mode,
            "fc2_use_bulk": cfg.fc2_use_bulk,
            "epi_flag_batches": tuple(cfg.epi_flag_batches),
            "launch_cluster_count": launch_clusters,
            "token_in_flag_batch": cfg.token_in_flag_batch,
            "token_back_mode": cfg.token_back_mode,
            "reduce_topk_in_kernel": cfg.reduce_topk_in_kernel,
        }
        if cfg.shared_expert is not None:
            for name in ("l2_position", "work_id_mode", "fc1_swizzle"):
                value = getattr(cfg.shared_expert, name)
                if value is not None:
                    impl_fields[f"shared_{name}"] = value
        if cfg.fc2_tma_stages is not None:
            impl_fields["fc2_tma_stages"] = cfg.fc2_tma_stages
        elif cfg.kernel_variant == "genphase":
            impl_fields["fc2_tma_stages"] = min(2, tiler[1] // 64)
        if cfg.fallback_cluster_shape_mn is not None:
            impl_fields["fallback_cluster_shape_mn"] = tuple(
                cfg.fallback_cluster_shape_mn
            )
            impl_fields["preferred_cluster_count"] = preferred_count
            impl_fields["fallback_cluster_count"] = fallback_count
        if cfg.kernel_variant == "inference":
            fields = dict(problem_desc)
            fields["fc1_activation_per_token_scale"] = getattr(
                cfg, "enable_fc1_activation_per_token_scale", False
            )
            fields["swiglu_alpha"] = (
                None
                if activation_variant is not None
                else getattr(cfg, "swiglu_alpha", None)
            )
            fields["swiglu_beta"] = (
                None
                if activation_variant is not None
                else getattr(cfg, "swiglu_beta", None)
            )
            problem_desc = ProblemDesc(fields)
            impl_fields["skip_topk_reduce"] = getattr(cfg, "use_custom_finalize", False)
            impl_fields["topk_reduce_persistent"] = getattr(
                cfg, "use_persistent_finalize_kernel", False
            )
        impl_desc = ImplDesc(impl_fields)
        if cfg.kernel_variant == "genphase":
            kernel = kernel_entry_point(cfg.provider, "sm100", "genphase")
            options = {"separate_tmp_buffer": True} if separate_tmp else {}
            return kernel(problem_desc, impl_desc, **options)
        kernel = kernel_entry_point(cfg.provider, "sm100", "inference")
        return kernel(problem_desc, impl_desc)

    def note_staged_tokens(self, num_tokens: int) -> None:
        self._staged_tokens = int(num_tokens)

    def staged_tokens(self) -> Optional[int]:
        return self._staged_tokens

    @property
    def _bounds_shared_rows(self) -> bool:
        return getattr(self.kernel, "supports_shared_execution_rows", False)

    def shared_staging_rows(self, num_tokens: int) -> int:
        """Leading rows of the shared input buffers that a launch on ``num_tokens`` rows reads.

        A kernel that takes the live row count runs whole token tiles up to that
        count. Rounding to the widest token tile of any launch keeps the staged
        extent valid when tuning replaces the kernel after the inputs are staged.
        """
        capacity = self.shared_x.shape[0]
        if not self._bounds_shared_rows:
            return capacity
        tile_rows = max(256, self.config.resolved_mma_tiler_mnk[1])
        return min(capacity, -(-int(num_tokens) // tile_rows) * tile_rows)

    def _peer_mapper(self):
        provider = load_cutedsl_provider(self.config.provider)
        return provider.symmetric_buffer.SymmetricBufferHost(
            base_address=self._symmetric_base,
            offsets=tuple(self._peer_offsets),
            rank=self.config.rank,
            max_ranks=self.config.world_size,
        )

    def bind_shared_weights(self, weights) -> None:
        """Bind the prepared replicated FC1 and FC2 weights for this launch."""
        if weights is not self._shared_weights:
            validate_shared_weights(weights, self.config, self.device)
            self._shared_weights = weights
        elif weights is None and self.config.shared_expert is not None:
            raise ValueError(
                "shared fusion requires prepared shared FC1 and FC2 weights"
            )

    def _shared_runtime_kwargs(self) -> dict:
        if self.config.shared_expert is None:
            return {}
        if self._shared_weights is None:
            raise ValueError("bind shared weights before preparing shared fusion")
        fc1, fc2 = self._shared_weights
        operands = dict(
            shared_activation=_to_cute(self.shared_x),
            shared_activation_sf=_to_cute(self.shared_x_sf),
            shared_fc1_weight=_to_cute(fc1[0]),
            shared_fc1_weight_sf=_to_cute(fc1[1]),
            shared_fc2_weight=_to_cute(fc2[0]),
            shared_fc2_weight_sf=_to_cute(fc2[1]),
            shared_output=_to_cute(self.shared_output, assumed_align=32),
        )
        if self._bounds_shared_rows:
            from cutlass import Int32

            # Replaced with the staged row count at every launch.
            operands["shared_execution_rows"] = Int32(self.config.max_tokens_per_rank)
        return operands

    def _runtime_kwargs(
        self,
        transformed_l1: TransformedBlockScaledWeights,
        transformed_l2: TransformedBlockScaledWeights,
    ) -> dict:
        stream = torch.cuda.current_stream()
        output_alignment = (
            32
            if self.config.provider == "cutedsl_internal"
            and self.config.kernel_variant == "genphase"
            else 16
        )
        return {
            "activation": _to_cute(self.x),
            "activation_sf": _to_cute(self.x_sf),
            "topk_indices": _to_cute(self.topk_idx),
            "topk_scores": _to_cute(self.topk_weights, assumed_align=4),
            "fc1_weight": _to_cute(transformed_l1[0]),
            "fc1_weight_sf": _to_cute(transformed_l1[1]),
            "fc2_weight": _to_cute(transformed_l2[0]),
            "fc2_weight_sf": _to_cute(transformed_l2[1]),
            "output_activation": _to_cute(
                self.output_activation, assumed_align=output_alignment
            ),
            "local_workspace": _to_cute_ptr(self.local_workspace),
            "shared_workspace": _to_cute_ptr(self.shared_workspace),
            "peer_rank_ptr_mapper_host": self._peer_mapper(),
            "stream": _cu_stream(stream),
            **(
                {"tmp_buffer": _to_cute_ptr(self.tmp_workspace)}
                if self.tmp_workspace is not None
                else {}
            ),
            **{
                name: _to_cute(getattr(self, name), assumed_align=4)
                for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const")
                if self.config.quant_kind == "nvfp4"
            },
            **self._shared_runtime_kwargs(),
        }

    def prepare(
        self,
        transformed_l1: TransformedBlockScaledWeights,
        transformed_l2: TransformedBlockScaledWeights,
    ) -> None:
        """Compile and bind the kernel without launching it."""
        import cutlass.cute as cute

        if self._destroyed:
            raise RuntimeError("cannot launch a destroyed block-scaled workspace.")
        if (
            self.device.type == "cuda"
            and self.device.index != torch.cuda.current_device()
        ):
            raise RuntimeError(
                "block-scaled workspace must launch on the CUDA device that owns it."
            )
        self._validate_batch_invariant_scalars()
        key: tuple[Any, ...] = (
            self.batch_invariant_fingerprint,
            transformed_l1[0].data_ptr(),
            transformed_l1[1].data_ptr(),
            transformed_l2[0].data_ptr(),
            transformed_l2[1].data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if self._shared_weights is not None:
            key += tuple(t.data_ptr() for leg in self._shared_weights for t in leg)
        if self._compiled is None or self._launch_key != key:
            if self._compiled is None:
                comm.ensure_not_capturing("block-scaled mega kernel compile")
            # DLPack metadata binding and stream conversion are host-only.
            # A warmed workspace may bind another layer or stream in capture.
            kwargs = self._runtime_kwargs(transformed_l1, transformed_l2)
            if self._compiled is None:
                self._compiled = cute.compile(self.kernel, **kwargs)
            self._launch_key = key
            self._launch_kwargs = kwargs
            # Keep pointers alive until the cached bindings are replaced.
            self._launch_weights = (transformed_l1, transformed_l2)

    def launch(self, transformed_l1, transformed_l2) -> None:
        """Launch a prepared kernel and retain capture ownership."""
        if torch.cuda.is_current_stream_capturing():
            self._tuning_state.graph_captured = True
        self.prepare(transformed_l1, transformed_l2)
        if "shared_execution_rows" in self._launch_kwargs:
            from cutlass import Int32

            # The shared FFN runs on the staged rows only; the buffers keep the workspace capacity.
            rows = self._staged_tokens
            if rows is None:
                rows = self.config.max_tokens_per_rank
            self._launch_kwargs["shared_execution_rows"] = Int32(rows)
        if self.config.batch_invariant and getattr(
            self.config, "use_custom_finalize", False
        ):
            assert self._pre_reduced_activation is not None
            self._pre_reduced_activation.zero_()
        if self.config.reduce_topk_in_kernel:
            # red.add accumulation base: zero the output every launch.
            self.output_activation.zero_()
        elif not (
            getattr(self.kernel, "masks_invalid_combine_slots", False)
            or (
                self.config.provider == "cutedsl_internal"
                and self.config.kernel_variant == "genphase"
            )
        ):
            # Invalid routes do not write a combine slot. Clear those slots on
            # every launch so a masked route cannot reuse an earlier result.
            invalid = (self.topk_idx < 0) | (
                self.topk_idx >= self.config.num_total_experts
            )
            assert self._pre_reduced_activation is not None
            self._pre_reduced_activation.masked_fill_(invalid.unsqueeze(-1), 0)
            if self.config.combine_dtype != "bf16":
                # Clear BF16 amax for NVFP4; E8M0 byte 127 is unit scale for MXFP8.
                sf_byte = 0 if self.config.combine_dtype == "nvfp4" else 127
                assert self._pre_reduced_activation_sf is not None
                self._pre_reduced_activation_sf.masked_fill_(
                    invalid.unsqueeze(-1), sf_byte
                )
        self._compiled(**self._launch_kwargs)

    def install_tuned_knobs(self, knobs, transformed_l1, transformed_l2) -> None:
        """Replace execution scratch before capture, keeping staged inputs alive."""
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.tuning import (
            is_valid_sm100_knobs,
        )

        def prepare_replacement():
            comm.ensure_not_capturing("Blackwell tuning winner installation")
            if self._shared_scratch:
                raise RuntimeError(
                    "cannot retune a Blackwell workspace with shared scratch"
                )
            if self._destroyed or self._tuning_state.graph_captured:
                raise RuntimeError(
                    "cannot tune a destroyed or captured Blackwell workspace"
                )
            if not is_valid_sm100_knobs(knobs, self.config):
                raise ValueError("invalid Blackwell tuning knobs")
            config = dataclasses.replace(self.config, **knobs)
            if config == self.config:
                return None
            kernel = self._build_kernel(config)
            sf_cols = int(
                kernel.token_comm.plain_activation_sf_row_elements
                if config.kernel_variant == "genphase"
                else kernel.token_comm.activation_sf_hidden_padded
            )
            if sf_cols != self.sf_cols:
                raise ValueError("tuning cannot change the staged scale layout")
            local = self._prepare_kernel_workspace_local(kernel)
            tmp = self._prepare_kernel_tmp_local(config, kernel)
            output = self.output_activation
            if config.reduce_topk_in_kernel != self.config.reduce_topk_in_kernel:
                output = (
                    None
                    if config.reduce_topk_in_kernel
                    else torch.zeros(
                        (config.padded_tokens_per_rank, config.hidden),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                )
            torch.cuda.synchronize()
            return config, kernel, local, tmp, output

        prepared = comm.prepare_local(
            prepare_replacement,
            self.config.world_size,
            self._process_group,
            phase="winner local allocation",
        )
        if prepared is not None:
            config, kernel, local, tmp, output = prepared
            self._compiled = self._launch_key = self._launch_kwargs = None
            self._launch_weights = None
            self._pre_reduced_activation = self._pre_reduced_activation_sf = None
            comm.free_sym_tensor(self.shared_workspace)
            self.shared_workspace = self.local_workspace = None
            if config.reduce_topk_in_kernel != self.config.reduce_topk_in_kernel:
                if self.config.reduce_topk_in_kernel:
                    comm.free_sym_tensor(self.output_activation)
                self.output_activation = (
                    comm.sym_zeros(
                        (config.padded_tokens_per_rank, config.hidden), torch.bfloat16
                    )
                    if config.reduce_topk_in_kernel
                    else output
                )
            self.config, self.kernel = config, kernel
            self.tmp_workspace = tmp
            self._allocate_kernel_workspace(kernel, local_workspace=local)
        comm.prepare_local(
            lambda: self.prepare(transformed_l1, transformed_l2),
            self.config.world_size,
            self._process_group,
            phase="winner compilation",
        )

    def destroy(self) -> None:
        if self._destroyed:
            return
        comm.ensure_not_capturing("block-scaled mega workspace free")
        # nvshmem free is collective and does not wait for in-flight work;
        # drain this rank's device before releasing symmetric memory that a
        # still-running launch (ours or a peer's dispatch pull) may touch.
        torch.cuda.synchronize()
        self._compiled = None
        self._launch_kwargs = None
        self._launch_weights = None
        self._shared_weights = None
        self._pre_reduced_activation = None
        self._pre_reduced_activation_sf = None
        for name in ("x", "x_sf", "topk_weights", "shared_workspace"):
            comm.free_sym_tensor(getattr(self, name, None))
            setattr(self, name, None)
        if self.config.reduce_topk_in_kernel:
            comm.free_sym_tensor(self.output_activation)
        self.output_activation = None
        self.local_workspace = None
        self.tmp_workspace = None
        self.topk_idx = None
        self.fc1_alpha = self.fc2_alpha = self.fc1_norm_const = None
        for name in ("shared_x", "shared_x_sf", "shared_x_sf_linear", "shared_output"):
            setattr(self, name, None)
        self._destroyed = True


def _expected_weight_shapes(
    cfg: BlockScaledMoeConfig,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], int, int]:
    """(fc1 shape, fc2 shape, fc1 SF numel/expert, fc2 SF numel/expert)."""
    experts = cfg.experts_per_rank
    fc1_out = 2 * cfg.intermediate
    vec = cfg.sf_vec_size
    if cfg.quant_kind in ("nvfp4", "mxfp4_mxfp8"):
        fc1_shape = (experts, cfg.hidden // 2, fc1_out)
        fc2_shape = (experts, cfg.intermediate // 2, cfg.hidden)
    else:
        fc1_shape = (experts, cfg.hidden, fc1_out)
        fc2_shape = (experts, cfg.intermediate, cfg.hidden)
    fc1_sf = swizzled_flat_sf_size(fc1_out, cfg.hidden // vec)
    fc2_sf = swizzled_flat_sf_size(cfg.hidden, cfg.intermediate // vec)
    return fc1_shape, fc2_shape, fc1_sf, fc2_sf


def _validate_weight_leg(
    name: str,
    leg: TransformedBlockScaledWeights,
    expected_weight_shape: Tuple[int, ...],
    expected_sf_numel: int,
    cfg: BlockScaledMoeConfig,
    device: torch.device,
    *,
    quant_kind: BlockScaledQuantKind | None = None,
) -> None:
    if (
        not isinstance(leg, tuple)
        or len(leg) != 2
        or not all(isinstance(t, torch.Tensor) for t in leg)
    ):
        raise ValueError(f"{name} must be a (weight, scale) tensor pair.")
    weight, scale = leg
    if tuple(weight.shape) != expected_weight_shape:
        raise ValueError(
            f"{name} weight shape {tuple(weight.shape)} != expected "
            f"{expected_weight_shape}."
        )
    if tuple(scale.shape) != (expected_weight_shape[0], expected_sf_numel):
        raise ValueError(
            f"{name} scale numel {scale.numel()} != expected "
            f"{expected_sf_numel * expected_weight_shape[0]}."
        )
    if quant_kind is None:
        weight_dtype, scale_dtype = cfg.torch_weight_data_dtype, cfg.torch_act_sf_dtype
    else:
        weight_dtype, scale_dtype, _, _ = _KIND_TABLE[quant_kind]
    if weight.dtype != weight_dtype or scale.dtype != scale_dtype:
        raise ValueError(
            f"{name} requires {weight_dtype} weights and {scale_dtype} scales."
        )
    if not weight.permute(0, 2, 1).is_contiguous() or not scale.is_contiguous():
        raise ValueError(
            f"{name} requires K-major weights and contiguous scale planes."
        )
    if any(t.device != device or t.data_ptr() % 16 for t in leg):
        raise ValueError(f"{name} must be on {device} with 16-byte aligned storage.")


def validate_shared_weights(transformed, config, device: torch.device) -> None:
    """Check the replicated expert's native MXFP8 weight and scale layouts."""
    shared = config.shared_expert
    if shared is None:
        if transformed is not None:
            raise ValueError("shared weights require shared_expert configuration")
        return
    if not isinstance(transformed, tuple) or len(transformed) != 2:
        raise ValueError("shared fusion requires prepared shared FC1 and FC2 weights")
    hidden, intermediate = config.hidden, shared.intermediate_size
    for name, leg, rows, reduction in (
        ("shared_fc1", transformed[0], 2 * intermediate, hidden),
        ("shared_fc2", transformed[1], hidden, intermediate),
    ):
        _validate_weight_leg(
            name,
            leg,
            (1, reduction, rows),
            swizzled_flat_sf_size(rows, reduction // Mxfp8BlockSize),
            config,
            device,
            quant_kind=shared.kind,
        )


def block_scaled_mega_moe(
    y: Optional[torch.Tensor],
    transformed_l1: TransformedBlockScaledWeights,
    transformed_l2: TransformedBlockScaledWeights,
    symm_buffer: BlockScaledSymmBuffer,
    *,
    num_tokens: Optional[int] = None,
    fast_math: bool = True,  # accepted for mega API parity; the kernel has no toggle
    sync: bool = False,
) -> Optional[torch.Tensor]:
    """Fused dispatch, FC1, SwiGLU/SiTU, FC2, and combine; writes ``y[:num_tokens]``.

    The caller must have staged ``symm_buffer.x`` / ``.x_sf`` and the routing
    slices first. With ``y=None`` returns a workspace view (valid under stream
    ordering until the next launch).
    """
    if not fast_math:
        import warnings

        warnings.warn(
            "fast_math=False is a no-op for the block-scaled kernel.",
            stacklevel=2,
        )
    cfg = symm_buffer.config
    if getattr(cfg, "use_custom_finalize", False):
        raise ValueError(
            "Custom finalization requires the launch thunk and borrowed partial outputs."
        )
    if y is not None and (
        y.ndim != 2
        or y.shape[1] != cfg.hidden
        or y.dtype != torch.bfloat16
        or y.device != symm_buffer.device
    ):
        raise ValueError(
            f"y must be a BF16 matrix with {cfg.hidden} columns on {symm_buffer.device}."
        )
    if num_tokens is None:
        num_tokens = int(y.shape[0]) if y is not None else symm_buffer.staged_tokens()
    if num_tokens is None:
        raise ValueError(
            "num_tokens unset and no tokens were staged; call the backend's "
            "stage_inputs (or note_staged_tokens) first."
        )
    if not (0 <= num_tokens <= cfg.max_tokens_per_rank):
        raise ValueError(
            f"num_tokens ({num_tokens}) out of range [0, {cfg.max_tokens_per_rank}]."
        )
    if y is not None and y.shape[0] < num_tokens:
        raise ValueError("y does not have enough rows for num_tokens.")

    fc1_shape, fc2_shape, fc1_sf, fc2_sf = _expected_weight_shapes(cfg)
    _validate_weight_leg(
        "fc1", transformed_l1, fc1_shape, fc1_sf, cfg, symm_buffer.device
    )
    _validate_weight_leg(
        "fc2", transformed_l2, fc2_shape, fc2_sf, cfg, symm_buffer.device
    )

    symm_buffer.launch(transformed_l1, transformed_l2)
    out = symm_buffer.output_activation[:num_tokens]
    if y is None:
        if sync:
            torch.cuda.synchronize()
        return out
    y[:num_tokens].copy_(out)
    if sync:
        torch.cuda.synchronize()
    return None


def block_scaled_mega_launch_thunk(
    transformed_l1: TransformedBlockScaledWeights,
    transformed_l2: TransformedBlockScaledWeights,
    symm_buffer: BlockScaledSymmBuffer,
):
    """Zero-arg relauncher over pre-staged inputs, for steady-state timing loops."""
    cfg = symm_buffer.config
    fc1_shape, fc2_shape, fc1_sf, fc2_sf = _expected_weight_shapes(cfg)
    _validate_weight_leg(
        "fc1", transformed_l1, fc1_shape, fc1_sf, cfg, symm_buffer.device
    )
    _validate_weight_leg(
        "fc2", transformed_l2, fc2_shape, fc2_sf, cfg, symm_buffer.device
    )

    def _thunk() -> None:
        symm_buffer.launch(transformed_l1, transformed_l2)

    return _thunk


__all__ = [
    "BlockScaledMoeConfig",
    "BlockScaledSymmBuffer",
    "BlockScaledQuantKind",
    "TransformedBlockScaledWeights",
    "block_scaled_mega_launch_thunk",
    "block_scaled_mega_moe",
    "validate_shared_weights",
]
