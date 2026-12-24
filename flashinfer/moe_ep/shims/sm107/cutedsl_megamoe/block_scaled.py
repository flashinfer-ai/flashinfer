# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM107 (Rubin) block-scaled swap-AB inference mega-MoE frontend.

Wraps the vendored generic inference and GenPhase kernels behind the standard
two-entry-point mega contract:

- :func:`get_symm_buffer_for_sm107_block_scaled_mega_moe` — workspace allocator
- :func:`sm107_block_scaled_mega_moe` — fused dispatch + FC1 + activation +
  FC2 + combine compute entry, with SwiGLU or SiTU

The kernel is generic over the drop's ``QuantKind``; this shim wires up the
``nvfp4``, ``mxfp4``, ``mxfp8_e4m3``, ``mxfp8_e5m2``, and ``mxfp4_mxfp8`` kinds.
The mixed kind uses packed FP4 weights and E4M3 activations, both with
E8M0 scales per 32 values.

All ``sources`` / ``cutlass`` imports are function-local so importing this
module stays CPU-safe (the package ``__init__`` re-exports from here).

Input activations, block scales, routing scores, and the shared workspace
live on the symmetric heap, as does the output for in-kernel reduction.
Routing indices are local int32 tensors aligned to 16 bytes. Workspaces are
128-byte aligned with their leading bytes zeroed before the first launch.
"""

from __future__ import annotations

import dataclasses
import math
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Protocol, Tuple

import torch

from flashinfer.moe_ep._compat import deprecated_aliases
from flashinfer.moe_ep.shims.cutedsl_provider import (
    CuTeDslProviderName,
    kernel_entry_point,
    load_cutedsl_provider,
)
from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import comm
from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.activation import (
    fc1_rows_per_intermediate,
)
from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.dependencies import require_sm107_dsl
from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.kernel_helpers import (
    Mxfp8BlockSize,
    Nvfp4BlockSize,
    ceil_div,
    swizzled_flat_sf_size,
)
from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.shared_expert import (
    Sm107SharedExpertConfig,
    validate_feature_config,
)
from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.tuning_state import AutoTuningState

if TYPE_CHECKING:
    from flashinfer.moe_ep.tensors import MoEEpTensors

Sm107QuantKind = Literal["nvfp4", "mxfp4", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4_mxfp8"]
Sm107TokenBackMode = Literal["epi_warps", "standalone_warps", "reuse_dispatch_warps"]
Sm107WorkIdMode = Literal["grid_stride", "atomic_counter"]
Sm107ScheduleMode = Literal["grouped", "phase_interleave", "decode"]

# (act data dtype, act SF dtype, sf_vec_size, 2x-mode instruction K) per kind.
# The mxf8f6f4 UMMA path has instruction K 32 (64 in 2x mode); the fp4 pair
# kinds have 64 (128 in 2x mode) — see quant_def.QuantKind.instruction_k.
_KIND_TABLE: dict = {
    "nvfp4": (None, torch.float8_e4m3fn, Nvfp4BlockSize, 128),
    "mxfp4": (None, torch.float8_e8m0fnu, Mxfp8BlockSize, 128),
    "mxfp8_e4m3": (torch.float8_e4m3fn, torch.float8_e8m0fnu, Mxfp8BlockSize, 64),
    "mxfp8_e5m2": (torch.float8_e5m2, torch.float8_e8m0fnu, Mxfp8BlockSize, 64),
    "mxfp4_mxfp8": (torch.float8_e4m3fn, torch.float8_e8m0fnu, Mxfp8BlockSize, 64),
}

TransformedBlockScaledWeights = Tuple[torch.Tensor, torch.Tensor]

_SCALAR_NAMES = ("fc1_alpha", "fc2_alpha", "fc1_norm_const")


def _require_sm107() -> None:
    cc = torch.cuda.get_device_capability()
    if cc != (10, 7):
        raise RuntimeError(
            f"the SM107 block-scaled mega kernel requires compute capability "
            f"(10, 7) (Rubin); this device reports {cc}."
        )


def _configure_dsl_arch() -> None:
    require_sm107_dsl()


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
class Sm107BlockScaledMoeConfig:
    """Validated construction parameters for Rubin inference and GenPhase."""

    num_total_experts: int
    max_tokens_per_rank: int
    num_topk: int
    hidden: int
    intermediate: int  # FC1 N is I for clamped_relu2, otherwise 2*I
    rank: int
    world_size: int
    quant_kind: Sm107QuantKind = "mxfp8_e4m3"
    provider: CuTeDslProviderName = dataclasses.field(
        default="cutedsl_megamoe", kw_only=True
    )
    mma_tiler_mnk: Optional[Tuple[int, int, int]] = None  # None -> (256, 128, 2*ik)
    cluster_shape_mn: Tuple[int, int] = (2, 1)
    # Mixed-CGA launch: alongside the preferred clusters, fill leftover SMs with
    # smaller fallback clusters. None = uniform launch.
    fallback_cluster_shape_mn: Optional[Tuple[int, int]] = None
    # ("grouped" | "phase_interleave" | "decode", optional hint/lead); typed loosely so backend
    # configs can carry it as a plain (str, int|None) tuple.
    schedule_policy: Tuple[str, Optional[int]] = ("grouped", None)
    work_id_mode: Sm107WorkIdMode = "grid_stride"
    fc2_use_bulk: bool = False
    fc2_tma_stages: Optional[int] = None
    epi_flag_batches: Tuple[int, int] = (4, 2)
    token_in_flag_batch: int = 1
    token_padding_block: int = 64
    sf_padding_block: int = 128
    gate_up_clamp: Optional[float] = None
    reduce_topk_in_kernel: bool = False
    token_back_mode: Sm107TokenBackMode = "epi_warps"
    apply_routing_weights_before_fc2: bool = True
    max_sm_count: Optional[int] = None
    activation: Literal["swiglu", "situ", "clamped_relu2"] = "swiglu"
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

    use_tanh_sigmoid: bool = False
    epilogue_warpgroups: int = 1
    shared_expert: Sm107SharedExpertConfig | None = None
    combine_dedup: bool = False
    # GenPhase decode only: "on" (die-major weight halves, n_split) or
    # "expert_half" (each die half the local experts); see die_id.py.
    die_aware: str = "off"
    genphase_pusher_ctas: tuple[int, int] | None = dataclasses.field(
        default=None, kw_only=True
    )
    fc2_scale_tma: bool = dataclasses.field(default=False, kw_only=True)
    comm_stage_depths: tuple[int, int] = dataclasses.field(default=(1, 1), kw_only=True)
    dispatch_sf_group: int = dataclasses.field(default=1, kw_only=True)
    token_back_ready_granularity: str = dataclasses.field(
        default="expert", kw_only=True
    )
    dedup_copies_per_fill: int | None = dataclasses.field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        validate_feature_config(self)
        if self.provider == "cutedsl_internal":
            if self.batch_invariant or self.activation == "clamped_relu2":
                raise ValueError(
                    "The internal Rubin provider does not support batch invariance or clamped_relu2."
                )
            if (
                self.kernel_variant == "inference"
                and not self.apply_routing_weights_before_fc2
            ):
                raise ValueError(
                    "Internal Rubin Inference requires early routing weights. "
                    "Select kernel_variant='genphase' for late routing weights."
                )
        if self.die_aware not in ("off", "on", "expert_half"):
            raise ValueError(f"unknown die_aware {self.die_aware!r}.")
        if self.shared_expert is not None:
            if self.hidden % 128:
                raise ValueError("shared fusion requires hidden size divisible by 128")
            if self.reduce_topk_in_kernel:
                raise ValueError(
                    "shared fusion adds its output through separate reduction"
                )
        if self.combine_dedup and (
            self.kernel_variant != "inference"
            or self.combine_dtype != "bf16"
            or not self.apply_routing_weights_before_fc2
            or not self.fc2_use_bulk
            or self.token_back_mode not in ("reuse_dispatch_warps", "standalone_warps")
            or self.reduce_topk_in_kernel
            or self.world_size > 32
        ):
            raise ValueError(
                "combine_dedup requires standard inference, early weights, BF16 bulk "
                "combine, separate reduction, at most 32 ranks, "
                "and reuse_dispatch_warps or standalone_warps"
            )
        if self.quant_kind not in _KIND_TABLE:
            raise ValueError(f"unsupported quant_kind {self.quant_kind!r}.")
        if self.kernel_variant not in ("inference", "genphase"):
            raise ValueError(f"unsupported kernel_variant {self.kernel_variant!r}.")
        if self.combine_dtype not in ("bf16", "nvfp4", "mxfp8"):
            raise ValueError(f"unsupported combine_dtype {self.combine_dtype!r}.")
        if self.genphase_pusher_ctas is not None:
            counts = self.genphase_pusher_ctas
            if (
                self.kernel_variant != "genphase"
                or type(counts) is not tuple
                or len(counts) != 2
                or any(type(count) is not int for count in counts)
                or not 0 < counts[1] < counts[0]
            ):
                raise ValueError(
                    "genphase_pusher_ctas requires GenPhase and a (total, scale) pair "
                    "with 0 < scale < total."
                )
        if type(self.fc2_scale_tma) is not bool:
            raise ValueError("fc2_scale_tma must be a bool.")
        if self.fc2_scale_tma and (
            self.kernel_variant != "inference"
            or self.combine_dtype != "nvfp4"
            or not self.fc2_use_bulk
            or self.token_back_mode not in ("standalone_warps", "reuse_dispatch_warps")
        ):
            raise ValueError(
                "fc2_scale_tma requires inference, NVFP4 combine, fc2_use_bulk, "
                "and standalone_warps or reuse_dispatch_warps."
            )
        if self.dedup_copies_per_fill is not None and (
            not self.combine_dedup
            or type(self.dedup_copies_per_fill) is not int
            or not 1 <= self.dedup_copies_per_fill <= 4
        ):
            raise ValueError(
                "dedup_copies_per_fill requires combine_dedup and an integer in [1, 4]."
            )
        if (
            self.comm_stage_depths != (1, 1)
            or self.dispatch_sf_group != 1
            or self.token_back_ready_granularity != "expert"
        ) and not (
            (
                self.fc2_scale_tma
                and self.token_back_mode == "standalone_warps"
                or self.combine_dedup
                and self.quant_kind == "nvfp4"
            )
            and self.work_id_mode == "atomic_counter"
            and self.token_back_ready_granularity in ("expert", "token_tile")
            and self.comm_stage_depths in ((1, 1), (2, 1), (4, 1))
            and self.dispatch_sf_group == (1 if self.comm_stage_depths == (1, 1) else 4)
        ):
            raise ValueError(
                "The fused dispatch tactic requires NVFP4 TMA scale stores with standalone warps or NVFP4 with BF16 combine dedup."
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
        if type(self.use_tanh_sigmoid) is not bool:
            raise ValueError("use_tanh_sigmoid must be a bool.")
        if type(
            self.epilogue_warpgroups
        ) is not int or self.epilogue_warpgroups not in (1, 2):
            raise ValueError("epilogue_warpgroups must be 1 or 2.")
        if self.epilogue_warpgroups == 2 and (
            self.kernel_variant != "inference"
            or not self.fc2_use_bulk
            or not (
                self.combine_dtype == "bf16"
                and self.token_back_mode == "epi_warps"
                or self.fc2_scale_tma
                or self.combine_dedup
                and self.quant_kind == "nvfp4"
            )
        ):
            raise ValueError(
                "Two epilogue warpgroups require BF16 epilogue bulk combine, "
                "NVFP4 with BF16 combine dedup, or local NVFP4 TMA scale stores."
            )
        if self.activation not in ("swiglu", "situ", "clamped_relu2"):
            raise ValueError("activation must be 'swiglu', 'situ', or 'clamped_relu2'.")
        if self.activation == "situ" and not self.batch_invariant:
            for name in ("situ_beta", "situ_linear_beta"):
                value = getattr(self, name)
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
            raise ValueError("SM107 routing supports at most 16384 global experts.")
        if self.num_topk > self.num_total_experts:
            raise ValueError("num_topk must not exceed num_total_experts.")
        if self.padded_tokens_per_rank * self.num_topk > 2097152:
            raise ValueError("SM107 routing supports at most 2097152 routes per rank.")
        if self.num_total_experts % self.world_size != 0:
            raise ValueError(
                f"num_total_experts ({self.num_total_experts}) must divide evenly "
                f"across world_size ({self.world_size})."
            )
        vec = self.sf_vec_size
        if fc1_rows_per_intermediate(self.activation) == 1 and self.intermediate % (
            4 * vec
        ):
            raise ValueError("clamped_relu2 intermediate must be a multiple of 128.")
        if self.hidden % (4 * vec) != 0:
            raise ValueError(
                f"hidden ({self.hidden}) must be a multiple of {4 * vec} "
                f"for {self.quant_kind}."
            )
        if self.intermediate % (2 * vec) != 0 or self.intermediate % 32 != 0:
            raise ValueError(
                f"intermediate ({self.intermediate}) must be a multiple of "
                f"{max(2 * vec, 32)} (gate/up interleave + SF blocks) for "
                f"{self.quant_kind}."
            )
        if self.quant_kind in ("mxfp4", "mxfp4_mxfp8") and self.intermediate % 128:
            raise ValueError(
                f"{self.quant_kind} intermediate must be a multiple of 128."
            )
        tiler = self.resolved_mma_tiler_mnk
        instruction_k = self.instruction_k
        if len(tiler) != 3:
            raise ValueError("mma_tiler_mnk must be a 3-tuple.")
        if any(type(dim) is not int or dim <= 0 for dim in tiler):
            raise ValueError(
                "mma_tiler_mnk dimensions must be positive Python integers."
            )
        if tiler[0] not in (128, 256):
            raise ValueError(f"Rubin instruction M must be 128 or 256, got {tiler[0]}.")
        if self.token_back_ready_granularity == "token_tile" and (
            self.quant_kind != "nvfp4" or tiler[0] != 256
        ):
            raise ValueError(
                "token_tile return-ready requires NVFP4 input and two-CTA MMA."
            )
        if tiler[1] not in (64, 128, 256):
            raise ValueError(
                f"Rubin instruction N must be 64, 128, or 256, got {tiler[1]}."
            )
        if tiler[2] not in (2 * instruction_k, 4 * instruction_k):
            raise ValueError(
                f"Rubin {self.quant_kind} tile K must be {2 * instruction_k} or "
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
        if (
            self.provider == "cutedsl_internal"
            and self.kernel_variant == "genphase"
            and mode != "decode"
        ):
            raise ValueError(
                "The internal Rubin GenPhase kernel requires Decode scheduling."
            )
        if mode not in ("grouped", "phase_interleave", "decode"):
            raise ValueError(f"unknown schedule mode {mode!r}.")
        if self.die_aware != "off" and (
            self.kernel_variant != "genphase" or mode != "decode"
        ):
            raise ValueError(
                "die_aware requires GenPhase with schedule_policy 'decode'."
            )
        if self.die_aware == "on":
            # Each die's half of every expert's weight rows must be whole
            # cluster tiles (128 rows per CTA), so that no tile straddles the
            # dies and each die computes exactly the half in its own memory.
            tile_rows = 128 * self.cluster_shape_mn[0]
            fc1_half = fc1_rows_per_intermediate(self.activation) * self.intermediate
            fc1_half //= 2
            if fc1_half % tile_rows or (self.hidden // 2) % tile_rows:
                raise ValueError(
                    f"die_aware 'on' needs each die's half of the weight rows "
                    f"(FC1 {fc1_half}, FC2 {self.hidden // 2}) to be whole "
                    f"cluster tiles ({tile_rows} rows at cluster "
                    f"{tuple(self.cluster_shape_mn)})."
                )
        if hint is not None:
            if mode == "decode":
                if type(hint) is not int or not 0 <= hint < 65536:
                    raise ValueError(
                        "Decode FC1 lead must be an int in [0, 65535] or None."
                    )
            elif type(hint) is not int or hint <= 0:
                raise ValueError(
                    "schedule hint must be a positive Python integer or None."
                )
        if self.work_id_mode not in ("grid_stride", "atomic_counter"):
            raise ValueError(f"unknown work_id_mode {self.work_id_mode!r}.")
        if self.token_back_mode not in (
            "epi_warps",
            "standalone_warps",
            "reuse_dispatch_warps",
        ):
            raise ValueError(f"unknown token_back_mode {self.token_back_mode!r}.")
        if (
            mode in ("phase_interleave", "decode")
            and self.work_id_mode != "atomic_counter"
        ):
            raise ValueError(
                f"schedule_policy {mode!r} requires work_id_mode='atomic_counter'."
            )
        if mode == "decode" and (
            self.kernel_variant != "genphase" or self.batch_invariant
        ):
            raise ValueError(
                "schedule_policy 'decode' requires GenPhase and batch_invariant=False."
            )
        if len(self.epi_flag_batches) != 2:
            raise ValueError("epi_flag_batches requires (FC1, FC2) values.")
        if any(
            type(batch) is not int or not 1 <= batch <= 4
            for batch in self.epi_flag_batches
        ):
            raise ValueError("Rubin epi_flag_batches values must be in [1, 4].")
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
                and tiler == (256, 64, 2 * instruction_k)
                and (
                    self.quant_kind == "mxfp8_e4m3"
                    or (
                        self.cluster_shape_mn == (4, 1)
                        and (
                            self.quant_kind in ("mxfp4_mxfp8", "nvfp4")
                            or (
                                mode == "decode"
                                and self.quant_kind in ("mxfp4", "mxfp8_e5m2")
                            )
                        )
                    )
                )
            )
            wide_decode = (
                mode == "decode"
                and self.cluster_shape_mn == (2, 1)
                and tiler[1] in (128, 256)
            )
            if self.fallback_cluster_shape_mn is not None or (
                self.cluster_shape_mn != (4, 1) and not (n64_decode or wide_decode)
            ):
                raise ValueError(
                    "GenPhase requires a uniform cluster. Cluster (2, 1) is supported "
                    "for Decode at N128/N256 and MXFP8 E4M3 at N64."
                )
            if not self.fc2_use_bulk:
                raise ValueError("GenPhase requires fc2_use_bulk=True.")
            if tiler[1] not in (128, 256) and not n64_decode:
                raise ValueError(
                    "GenPhase requires tile N 128 or 256, or an admitted N64 decode geometry."
                )
            if (
                n64_decode
                and self.world_size > 1
                and mode == "decode"
                and self.shared_expert is not None
            ):
                raise ValueError(
                    "Multirank GenPhase Decode with shared experts requires tile N128 or N256."
                )
            # An EP2 N64 phase-interleave run stalled in changing-route qualification.
            # The provider's N64 Decode schedule uses a uniform (4, 1) cluster.
            if (
                n64_decode
                and self.world_size > 1
                and (
                    mode == "phase_interleave"
                    or (mode == "decode" and self.cluster_shape_mn != (4, 1))
                )
            ):
                raise ValueError(
                    "Multirank GenPhase N64 requires grouped scheduling "
                    "or Decode with cluster (4, 1)."
                )
            if tiler[2] != 2 * instruction_k:
                raise ValueError(
                    f"GenPhase {self.quant_kind} requires tile K {2 * instruction_k} "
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
        validate_block_scaled_batch_invariant(self, arch="sm_107")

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
        if self.quant_kind in ("nvfp4", "mxfp4", "mxfp4_mxfp8"):
            return _fp4_storage_dtype()
        return self.torch_act_data_dtype

    @property
    def torch_act_sf_dtype(self) -> torch.dtype:
        return _KIND_TABLE[self.quant_kind][1]


class Sm107BlockScaledSymmBuffer:
    """Session workspace for the SM107 block-scaled inference mega kernel.

    Owns the staging tensors the backend fills (``x``, ``x_sf``, ``topk_idx``,
    ``topk_weights``), the kernel + device workspaces, and the compile cache.
    Create via :func:`get_symm_buffer_for_sm107_block_scaled_mega_moe`.
    """

    x: torch.Tensor
    x_sf: torch.Tensor
    topk_weights: torch.Tensor
    shared_workspace: torch.Tensor
    _pre_reduced_activation: Optional[torch.Tensor]
    _pre_reduced_activation_sf: Optional[torch.Tensor]
    shared_x: torch.Tensor
    shared_x_sf: torch.Tensor
    shared_x_sf_linear: torch.Tensor

    def __init__(
        self,
        config: Sm107BlockScaledMoeConfig,
        *,
        process_group=None,
        _prepared=None,
    ) -> None:
        """Allocate session buffers, including independent NVFP4 default scalars."""
        self.config = config
        self._process_group = process_group
        prepared = _prepared
        if prepared is None:
            prepared = comm.prepare_local(
                lambda: self._prepare_session_local(config),
                config.world_size,
                process_group,
                phase="session local allocation",
            )
        execution = prepared.pop("execution")
        self.device = prepared.pop("device")
        self.kernel = prepared.pop("kernel")
        self.sf_cols = prepared.pop("sf_cols")
        self.topk_idx = prepared.pop("topk_idx")
        self.__dict__.update(prepared)
        self._staged_tokens: Optional[int] = None
        self._shared_staged_rows: Optional[int] = None
        self._destroyed = False
        self._tuning_state = AutoTuningState()
        self._tuning_inputs: tuple[MoEEpTensors, bool] | None = None
        self._routing_checks: dict[tuple, Any] = {}
        # Missing scalar bindings use the workspace's own tensors.
        self._bound_scalars: dict = {}
        self._shared_weights: (
            tuple[TransformedBlockScaledWeights, TransformedBlockScaledWeights] | None
        ) = None
        # die_aware "on": the streams the ranks agreed reach every SM, by the
        # driver's stream ID (a new stream can get a destroyed one's handle).
        self._agreed_streams: set[int] = set()

        self._allocate_execution_state(prepared=execution, allocate_staging=True)

    @staticmethod
    def _prepare_device() -> None:
        comm.ensure_not_capturing("SM107 mega workspace allocation")
        _require_sm107()
        _configure_dsl_arch()

    @classmethod
    def _prepare_session_local(cls, cfg, kernel=None, scratch=None) -> dict:
        """Finish every local allocation before entering the symmetric heap."""
        if kernel is None:
            cls._prepare_device()
            kernel = cls._build_kernel(cfg)
        device = torch.device("cuda", torch.cuda.current_device())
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
            execution=cls._prepare_execution_local(cfg, kernel, scratch),
        )
        if cfg.shared_expert is not None:
            kind = cfg.shared_expert.kind
            dtype = torch.float8_e4m3fn if kind == "mxfp8_e4m3" else torch.float8_e5m2
            tokens = cfg.padded_tokens_per_rank
            prepared.update(
                shared_x=torch.empty((tokens, cfg.hidden), dtype=dtype, device=device),
                shared_x_sf_linear=torch.empty(
                    (tokens, cfg.hidden // 32),
                    dtype=torch.float8_e8m0fnu,
                    device=device,
                ),
                shared_x_sf=torch.empty(
                    (swizzled_flat_sf_size(tokens, cfg.hidden // 32),),
                    dtype=torch.float8_e8m0fnu,
                    device=device,
                ),
            )
        for name in (*_SCALAR_NAMES, "_default_scalar"):
            prepared[name] = (
                torch.ones(cfg.experts_per_rank, dtype=torch.float32, device=device)
                if cfg.quant_kind == "nvfp4"
                else None
            )
            if (
                name in _SCALAR_NAMES
                and cfg.batch_invariant
                and getattr(cfg, f"has_{name}") is not (prepared[name] is not None)
            ):
                raise ValueError(
                    f"batch_invariant scale presence does not match {name}."
                )
        if prepared["topk_idx"].data_ptr() % 16:
            raise RuntimeError("routing index tensor must be 16-byte aligned.")
        if cfg.die_aware != "off":
            # Here, inside the collective preparation, so that a rank that
            # cannot tell its SMs' dies, or (for "on") cannot use every SM,
            # fails every rank before any of them launches the cross-rank kernel.
            cls._require_die_ids(device)
            if cfg.die_aware == "on":
                cls._require_whole_device(torch.cuda.current_stream())
        return prepared

    @staticmethod
    def _require_whole_device(stream) -> None:
        """die_aware "on" (n_split) needs a resident cluster on each die: its
        decode schedule never lets a die take the other's FC1 work (the
        scheduler's K6). A launch from a context that cannot use every SM (a
        green context, an MPS share) could leave a die without one and stall,
        so the stream must be known to reach every SM: an SM count the driver
        cannot report is refused too."""
        from .die_id import usable_sm_count

        total = torch.cuda.get_device_properties(stream.device).multi_processor_count
        usable = usable_sm_count(stream.cuda_stream)
        if usable is None or usable < total:
            reach = (
                "the driver cannot report how many SMs it can use"
                if usable is None
                else f"it has {usable} of {total} (a green context or an MPS share)"
            )
            raise RuntimeError(
                "die_aware='on' needs a resident cluster on each die, so the "
                f"launching stream must be able to use every SM; {reach}. Use "
                "die_aware='expert_half' or 'off' there."
            )

    def _prepare_launch_stream(self, stream, prepare: Callable[[], None]) -> None:
        """die_aware "on": ``prepare()`` (the launch's :meth:`prepare`; the
        workspace's compile on its first launch), then the check that the
        launching stream reaches every SM. The ranks agree on each eager launch
        stream once, with that launch's preparation (each rank's first eager
        launch on a stream is a collective step, so ranks must take up their
        launch streams in the same order; a stream is told by the driver's
        stream ID, and one whose ID the driver cannot report is refused in that
        step), so that a rank that cannot launch stops every rank before any of
        them launches: a peer already in the kernel would wait for it (with
        in-kernel top-k reduction, in the cross-rank barrier). Under capture
        nothing executes (nor compiles): each capture checks the rank's own
        stream, and records no agreement."""
        if torch.cuda.is_current_stream_capturing():
            prepare()
            self._require_whole_device(stream)
            return
        from .die_id import stream_id

        key = stream_id(stream.cuda_stream)
        if key is not None and key in self._agreed_streams:
            prepare()
            return

        def agreed() -> None:
            if key is None:
                raise RuntimeError(
                    "die_aware='on' agrees on each launching stream by its ID, "
                    "which the driver cannot report here (cuStreamGetId)."
                )
            prepare()
            self._require_whole_device(stream)

        comm.prepare_local(
            agreed,
            self.config.world_size,
            self._process_group,
            phase="die_aware launch preparation (compile, stream check)",
        )
        assert key is not None
        self._agreed_streams.add(key)

    @staticmethod
    def _require_die_ids(device) -> None:
        from .die_id import ensure_locality_domain_id

        if not ensure_locality_domain_id(device):
            raise RuntimeError(
                "die_aware needs the die of each SM: this CuTe DSL has no "
                "locality_domain_id and the GPU no probed SM-to-die table."
            )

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
        return block_scaled_batch_invariant_fingerprint(self.config, arch="sm_107")

    @staticmethod
    def _prepare_execution_local(cfg, kernel, scratch=None) -> dict:
        workspace = kernel._device_workspace
        local = torch.zeros(
            (max(int(workspace.total_bytes("local")), 1),),
            dtype=torch.uint8,
            device="cuda",
        )
        if local.data_ptr() % 128:
            raise RuntimeError("SM107 mega workspaces must be 128-byte aligned.")
        tmp = scratch
        if tmp is None and getattr(kernel, "separate_tmp_buffer", False):
            tmp = torch.empty(
                (max(int(kernel.get_tmp_buffer_bytes()), 1),),
                dtype=torch.uint8,
                device=local.device,
            )
        return dict(
            local_workspace=local,
            shared_output=(
                torch.empty(
                    (cfg.padded_tokens_per_rank, cfg.hidden),
                    dtype=torch.bfloat16,
                    device=local.device,
                )
                if cfg.shared_expert is not None
                else None
            ),
            tmp_workspace=tmp,
            output_activation=(
                None
                if cfg.reduce_topk_in_kernel
                else torch.zeros(
                    (cfg.padded_tokens_per_rank, cfg.hidden),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
            ),
        )

    @classmethod
    def _allocate_shared_scratch_group(
        cls, configs: tuple[Sm107BlockScaledMoeConfig, ...], group
    ) -> tuple[Sm107BlockScaledSymmBuffer, ...]:
        def prepare():
            cls._prepare_device()
            kernels = tuple(
                cls._build_kernel(config, separate_tmp=True) for config in configs
            )
            sizes = tuple(max(kernel.get_tmp_buffer_bytes(), 1) for kernel in kernels)
            scratch = torch.empty((max(sizes),), dtype=torch.uint8, device="cuda")
            return tuple(
                cls._prepare_session_local(config, kernel, scratch[:size])
                for config, kernel, size in zip(configs, kernels, sizes, strict=True)
            )

        prepared = comm.prepare_local(
            prepare, configs[0].world_size, group, phase="shared scratch allocation"
        )
        workspaces = []
        try:
            for config, local in zip(configs, prepared, strict=True):
                workspaces.append(cls(config, process_group=group, _prepared=local))
        except Exception:
            for workspace in reversed(workspaces):
                workspace.destroy()
            raise
        return tuple(workspaces)

    def _allocate_execution_state(
        self, *, prepared=None, allocate_staging=False
    ) -> None:
        """Allocate reduction buffers and scratch, then reset cached bindings.

        Peer-written buffers use symmetric allocations; separate-reduce output
        stays local and may be replaced by a caller output at launch time.
        """
        cfg, kernel = self.config, self.kernel
        tokens = cfg.padded_tokens_per_rank
        if prepared is None:
            prepared = comm.prepare_local(
                lambda: self._prepare_execution_local(cfg, kernel),
                cfg.world_size,
                getattr(self, "_process_group", None),
                phase="kernel local allocation",
            )
        specs: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        if allocate_staging:
            columns = (
                cfg.hidden // 2 if cfg.quant_kind in ("nvfp4", "mxfp4") else cfg.hidden
            )
            specs["x"] = ((tokens, columns), cfg.torch_act_data_dtype)
            specs["x_sf"] = ((tokens, self.sf_cols), cfg.torch_act_sf_dtype)
            specs["topk_weights"] = ((tokens, cfg.num_topk), torch.float32)
        # In-kernel reduction adds directly to the peer's output.
        if cfg.reduce_topk_in_kernel:
            specs["output_activation"] = ((tokens, cfg.hidden), torch.bfloat16)
        else:
            self.output_activation = prepared["output_activation"]

        shared_bytes = int(kernel._device_workspace.total_bytes("shared"))
        specs["shared_workspace"] = ((max(shared_bytes, 1),), torch.uint8)
        self.local_workspace = prepared["local_workspace"]
        self.tmp_workspace = prepared["tmp_workspace"]
        self.shared_output = prepared["shared_output"]
        sizes = {
            name: math.prod(shape) * dtype.itemsize
            for name, (shape, dtype) in specs.items()
        }
        roots: dict[str, Any] = {}
        group = getattr(self, "_process_group", None)

        def bind():
            for name, (shape, dtype) in specs.items():
                setattr(
                    self,
                    name,
                    comm.zero_sym_view(roots[name], shape, dtype, sizes[name]),
                )
            self._bind_execution_state()

        try:
            # Only retain roots allocated successfully on every rank. DLPack
            # conversion can fail locally after the raw allocation succeeded.
            for name, nbytes in sizes.items():
                roots[name] = comm.prepare_local(
                    partial(comm.sym_empty_bytes, nbytes),
                    cfg.world_size,
                    group,
                    phase=f"symmetric workspace allocation ({name})",
                )
            comm.prepare_local(
                bind,
                cfg.world_size,
                group,
                phase="symmetric workspace binding",
            )
        except Exception:
            torch.cuda.synchronize()
            self._pre_reduced_activation = None
            self._pre_reduced_activation_sf = None
            for name, root in reversed(roots.items()):
                setattr(self, name, None)
                comm.free_sym_root(root)
            raise

    def _bind_execution_state(self) -> None:
        cfg, kernel = self.config, self.kernel
        tokens = cfg.padded_tokens_per_rank
        workspace = kernel._device_workspace
        self._pre_reduced_activation = None
        self._pre_reduced_activation_sf = None
        if not cfg.reduce_topk_in_kernel and not cfg.combine_dedup:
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
            raise RuntimeError("SM107 mega workspaces must be 128-byte aligned.")

        base, peer_offsets = comm.compute_peer_offsets(
            self.shared_workspace, cfg.world_size
        )
        self._symmetric_base = base
        self._peer_offsets = peer_offsets

        self._compiled: Optional[Any] = None
        self._launch_key: Optional[tuple] = None
        self._launch_kwargs: Optional[dict] = None
        self._launch_weights: Optional[
            Tuple[TransformedBlockScaledWeights, TransformedBlockScaledWeights]
        ] = None
        self._launch_output: Optional[torch.Tensor] = None

    @staticmethod
    def _build_kernel(cfg: Sm107BlockScaledMoeConfig, *, separate_tmp: bool = False):
        import cutlass
        from cutlass.cute.nvgpu import OperandMajorMode

        from flashinfer.moe_ep.backends.mega.kernel.sm100.common.block_scaled_batch_invariant import (
            validate_block_scaled_batch_invariant,
        )

        provider = load_cutedsl_provider(cfg.provider)
        if separate_tmp and cfg.provider == "cutedsl_internal":
            raise ValueError(
                "The internal Rubin provider requires independent workspaces."
            )

        validate_block_scaled_batch_invariant(cfg, arch="sm_107")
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
            batch_invariant_activation(cfg, family="next107", nondefault_only=True)
            if cfg.batch_invariant
            else None
        )
        problem_desc = provider.api.ProblemDesc(
            {
                "expert_count": cfg.num_total_experts,
                "batch_invariant": cfg.batch_invariant,
                **(
                    {"batch_invariant_activation": activation_variant}
                    if activation_variant is not None
                    else {}
                ),
                "intermediate_gateup_size": (
                    fc1_rows_per_intermediate(cfg.activation) * cfg.intermediate
                ),
                "hidden_size": cfg.hidden,
                "quant_kind": cfg.quant_kind,
                "a_major_mode": OperandMajorMode.K,
                "b_major_mode": OperandMajorMode.K,
                "combine_format": provider.quant_def.CombineFormat.parse(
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
                "use_tanh_sigmoid": cfg.use_tanh_sigmoid,
                **(
                    {"gate_activation": "clamped_relu2"}
                    if cfg.activation == "clamped_relu2"
                    else {}
                ),
                "world_size": cfg.world_size,
                "topk": cfg.num_topk,
                "topk_index_dtype": cutlass.Int32,
                "max_tokens_per_rank": cfg.padded_tokens_per_rank,
                "apply_topk_at_fc1": cfg.apply_routing_weights_before_fc2,
                **(
                    dict(
                        shared_expert=True,
                        shared_quant_kind=cfg.shared_expert.kind,
                        shared_hidden_size=cfg.hidden,
                        shared_intermediate_gateup_size=2
                        * cfg.shared_expert.intermediate_size,
                        shared_output_size=cfg.hidden,
                        reduce_shared_output=True,
                    )
                    if cfg.shared_expert is not None
                    else {}
                ),
            }
        )
        impl_fields = {
            "mma_instruction_mnk": (tiler[0], tiler[1], cfg.instruction_k),
            "mma_tiler_mnk": tiler,
            "mma_k_mode": "2x",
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
        if cfg.die_aware != "off":
            impl_fields["die_aware"] = cfg.die_aware
        if cfg.kernel_variant == "inference":
            impl_fields["epilogue_warpgroups"] = cfg.epilogue_warpgroups
            impl_fields["combine_dedup"] = cfg.combine_dedup
            if cfg.fc2_scale_tma:
                impl_fields["fc2_scale_tma"] = True
            if cfg.fc2_scale_tma or cfg.combine_dedup:
                impl_fields["comm_stage_depths"] = cfg.comm_stage_depths
                impl_fields["dispatch_sf_group"] = cfg.dispatch_sf_group
                impl_fields["token_back_ready_granularity"] = (
                    cfg.token_back_ready_granularity
                )
            if cfg.dedup_copies_per_fill is not None:
                impl_fields["dedup_copies_per_fill"] = cfg.dedup_copies_per_fill
        elif cfg.genphase_pusher_ctas is not None:
            (impl_fields["pusher_cta_count"], impl_fields["sf_pusher_cta_count"]) = (
                cfg.genphase_pusher_ctas
            )
        if cfg.shared_expert is not None:
            for name, value in (
                ("shared_l2_position", cfg.shared_expert.l2_position),
                ("shared_work_id_mode", cfg.shared_expert.work_id_mode),
                ("shared_fc1_swizzle", cfg.shared_expert.fc1_swizzle),
            ):
                if value is not None:
                    impl_fields[name] = value
        if cfg.fc2_tma_stages is not None:
            impl_fields["fc2_tma_stages"] = cfg.fc2_tma_stages
        if cfg.fallback_cluster_shape_mn is not None:
            impl_fields["fallback_cluster_shape_mn"] = tuple(
                cfg.fallback_cluster_shape_mn
            )
            impl_fields["preferred_cluster_count"] = preferred_count
            impl_fields["fallback_cluster_count"] = fallback_count
        impl_desc = provider.api.ImplDesc(impl_fields)
        if cfg.kernel_variant == "genphase":
            kernel_type = kernel_entry_point(cfg.provider, "sm107", "genphase")
            if cfg.provider == "cutedsl_internal":
                return kernel_type(problem_desc, impl_desc)
            return kernel_type(
                problem_desc, impl_desc, separate_tmp_buffer=separate_tmp
            )
        kernel_type = kernel_entry_point(cfg.provider, "sm107", "inference")
        return kernel_type(problem_desc, impl_desc)

    def note_staged_tokens(self, num_tokens: int) -> None:
        self._staged_tokens = int(num_tokens)

    def staged_tokens(self) -> Optional[int]:
        return self._staged_tokens

    @property
    def _bounds_shared_rows(self) -> bool:
        return getattr(self.kernel, "supports_shared_execution_rows", False)

    def shared_staging_rows(self, num_tokens: int) -> int:
        capacity = self.shared_x.shape[0]
        if not self._bounds_shared_rows:
            return capacity
        tile_rows = self.kernel.cta_tile_n
        return min(capacity, ceil_div(num_tokens, tile_rows) * tile_rows)

    def _extend_shared_staging(self, num_tokens: int) -> None:
        # A tuned tactic may consume a wider final tile, or the whole workspace.
        previous = self._shared_staged_rows
        if previous is None:
            return
        rows = self.shared_staging_rows(num_tokens)
        if rows <= previous:
            return
        self.shared_x[previous:rows].view(torch.uint8).zero_()
        self.shared_x_sf_linear[previous:rows].view(torch.uint8).zero_()
        sf_cols = self.shared_x_sf_linear.shape[1]
        start = swizzled_flat_sf_size(previous, sf_cols)
        end = swizzled_flat_sf_size(rows, sf_cols)
        if start < end:
            self.shared_x_sf[start:end].view(torch.uint8).zero_()
        self._shared_staged_rows = rows

    def bind_scalars(self, values: dict) -> None:
        """Bind per-call NVFP4 scalar tensors (``fc1_alpha`` / ``fc2_alpha`` /
        ``fc1_norm_const``: contiguous fp32 ``[experts_per_rank]`` CUDA tensors) as
        the launch arguments, instead of copying them into the workspace tensors
        every call. ``None`` (or a missing name) selects the workspace tensor.
        The tensors must stay alive while launches (or captured graphs) use them."""
        bound = {}
        for name in _SCALAR_NAMES:
            value = values.get(name)
            if value is not None:
                bound[name] = value
        self._bound_scalars = bound

    def _scalar_tensor(self, name: str):
        bound = getattr(self, "_bound_scalars", None) or {}
        value = bound.get(name)
        return value if value is not None else getattr(self, name)

    def _peer_mapper(self):
        provider = load_cutedsl_provider(self.config.provider)
        return provider.symmetric_buffer.SymmetricBufferHost(
            base_address=self._symmetric_base,
            offsets=tuple(self._peer_offsets),
            rank=self.config.rank,
            max_ranks=self.config.world_size,
        )

    def bind_shared_weights(self, weights) -> None:
        """Retain prepared shared weights and rebind pointers when they change."""
        shared = self.config.shared_expert
        if shared is None:
            if weights is not None:
                raise ValueError("shared weights require shared_expert configuration")
            return
        if not isinstance(weights, tuple) or len(weights) != 2:
            raise ValueError(
                "shared fusion requires prepared shared FC1 and FC2 weights"
            )
        from types import SimpleNamespace

        fmt = SimpleNamespace(
            torch_weight_data_dtype=(
                torch.float8_e4m3fn
                if shared.kind == "mxfp8_e4m3"
                else torch.float8_e5m2
            ),
            torch_act_sf_dtype=torch.float8_e8m0fnu,
        )
        hidden, intermediate = self.config.hidden, shared.intermediate_size
        for name, leg, shape, scale_size in (
            (
                "shared_fc1",
                weights[0],
                (1, hidden, 2 * intermediate),
                swizzled_flat_sf_size(2 * intermediate, hidden // 32),
            ),
            (
                "shared_fc2",
                weights[1],
                (1, intermediate, hidden),
                swizzled_flat_sf_size(hidden, intermediate // 32),
            ),
        ):
            _validate_weight_leg(name, leg, shape, scale_size, fmt, self.device)
        self._shared_weights = weights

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

            operands["shared_execution_rows"] = Int32(self.config.max_tokens_per_rank)
        return operands

    @property
    def output_alignment(self) -> int:
        return 32 if self.config.provider == "cutedsl_internal" else 16

    def _runtime_kwargs(
        self,
        transformed_l1: TransformedBlockScaledWeights,
        transformed_l2: TransformedBlockScaledWeights,
        output: Optional[torch.Tensor] = None,
    ) -> dict:
        """Bind weights, workspaces, scalars, and output on the current stream.

        Output defaults to the workspace buffer. Its dynamic row extent lets
        one compiled kernel serve caller outputs with different live lengths.
        """
        stream = torch.cuda.current_stream()
        if output is None:
            output = self.output_activation
        # Separate reduction can write only the live rows, directly into the
        # caller's output. Keep the row extent dynamic so warmed kernels also
        # accept another batch size during CUDA graph capture.
        output_cute = _to_cute(
            output,
            assumed_align=self.output_alignment,
            dynamic_leading=False,
        )
        output_cute.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
        return {
            **self._shared_runtime_kwargs(),
            "activation": _to_cute(self.x),
            "activation_sf": _to_cute(self.x_sf),
            "topk_indices": _to_cute(self.topk_idx),
            "topk_scores": _to_cute(self.topk_weights, assumed_align=4),
            "fc1_weight": _to_cute(transformed_l1[0]),
            "fc1_weight_sf": _to_cute(transformed_l1[1]),
            "fc2_weight": _to_cute(transformed_l2[0]),
            "fc2_weight_sf": _to_cute(transformed_l2[1]),
            "output_activation": output_cute,
            "local_workspace": _to_cute_ptr(self.local_workspace),
            "shared_workspace": _to_cute_ptr(self.shared_workspace),
            **(
                {"tmp_buffer": _to_cute_ptr(self.tmp_workspace)}
                if self.tmp_workspace is not None
                else {}
            ),
            "peer_rank_ptr_mapper_host": self._peer_mapper(),
            "stream": _cu_stream(stream),
            **{
                name: _to_cute(self._scalar_tensor(name), assumed_align=4)
                for name in _SCALAR_NAMES
                if self.config.quant_kind == "nvfp4"
            },
        }

    def prepare(
        self,
        transformed_l1: TransformedBlockScaledWeights,
        transformed_l2: TransformedBlockScaledWeights,
        *,
        output: Optional[torch.Tensor] = None,
    ) -> None:
        """Compile and bind the selected kernel without launching it."""
        import cutlass.cute as cute

        if self._destroyed:
            raise RuntimeError("cannot launch a destroyed SM107 workspace.")
        if output is not None and (
            self.config.reduce_topk_in_kernel
            or output.ndim != 2
            or not (0 < output.shape[0] <= self.config.max_tokens_per_rank)
            or output.shape[1] != self.config.hidden
            or output.dtype != torch.bfloat16
            or output.device != self.device
            or not output.is_contiguous()
            or output.data_ptr() % self.output_alignment
        ):
            raise ValueError(
                "Direct output requires separate reduction and an aligned, "
                "contiguous BF16 matrix with live rows on the workspace device."
            )
        if (
            self.device.type == "cuda"
            and self.device.index != torch.cuda.current_device()
        ):
            raise RuntimeError(
                "SM107 workspace must launch on the CUDA device that owns it."
            )
        self._validate_batch_invariant_scalars()
        key = (
            self.batch_invariant_fingerprint,
            tuple(t.data_ptr() for leg in self._shared_weights for t in leg)
            if self.config.shared_expert is not None
            and self._shared_weights is not None
            else None,
            transformed_l1[0].data_ptr(),
            transformed_l1[1].data_ptr(),
            transformed_l2[0].data_ptr(),
            transformed_l2[1].data_ptr(),
            # Bound per-call scalars: a new tensor re-binds the launch arguments
            # (host-only, no recompile).
            *(
                self._scalar_tensor(name).data_ptr()
                for name in _SCALAR_NAMES
                if self.config.quant_kind == "nvfp4"
            ),
            None
            if output is None
            else (output.data_ptr(), output.shape, output.stride()),
            torch.cuda.current_stream().cuda_stream,
        )
        if self._compiled is None or self._launch_key != key:
            if self._compiled is None:
                comm.ensure_not_capturing("SM107 mega kernel compile")
            # DLPack metadata binding and stream conversion are host-only.
            # A warmed workspace may bind another layer or stream in capture.
            kwargs = (
                self._runtime_kwargs(transformed_l1, transformed_l2)
                if output is None
                else self._runtime_kwargs(transformed_l1, transformed_l2, output)
            )
            if self._compiled is None:
                if self.config.die_aware != "off":
                    # the die stand-in (if any) for this device's SM table,
                    # probed at the collective preparation
                    self._require_die_ids(self.device)
                self._compiled = cute.compile(self.kernel, **kwargs)
            self._launch_key = key
            self._launch_kwargs = kwargs
            # Keep pointers alive until the cached bindings are replaced.
            self._launch_weights = (transformed_l1, transformed_l2)
            self._launch_output = output

    def launch(
        self,
        transformed_l1: TransformedBlockScaledWeights,
        transformed_l2: TransformedBlockScaledWeights,
        *,
        output: Optional[torch.Tensor] = None,
        num_tokens: Optional[int] = None,
    ) -> None:
        """Compile on first use, then launch the fused mega kernel."""
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            self._tuning_state.graph_captured = True
        if self.config.die_aware == "on":
            self._prepare_launch_stream(
                torch.cuda.current_stream(),
                lambda: self.prepare(transformed_l1, transformed_l2, output=output),
            )
        else:
            self.prepare(transformed_l1, transformed_l2, output=output)
        if "shared_execution_rows" in self._launch_kwargs:
            from cutlass import Int32

            rows = self._staged_tokens if num_tokens is None else num_tokens
            if rows is None:
                rows = (
                    self.config.max_tokens_per_rank
                    if output is None
                    else output.shape[0]
                )
            self._launch_kwargs["shared_execution_rows"] = Int32(rows)
        if self.config.reduce_topk_in_kernel:
            # red.add accumulation base: zero the output every launch.
            self.output_activation.zero_()
        elif not self.config.combine_dedup and not (
            getattr(self.kernel, "masks_invalid_combine_slots", False)
            or (
                self.config.provider == "cutedsl_internal"
                and self.config.kernel_variant == "genphase"
            )
        ):
            # Invalid routes do not write a combine slot. Clear those slots on
            # every launch so a masked route cannot reuse an earlier result.
            indices = self.topk_idx
            slots = self._pre_reduced_activation
            scales = self._pre_reduced_activation_sf
            if output is not None and self.config.provider == "cutedsl_internal":
                # The reducer only reads rows covered by its bound output.
                rows = output.shape[0]
                indices = indices[:rows]
                slots = slots[:rows]
                if scales is not None:
                    scales = scales[:rows]
            invalid = (
                (indices < 0) | (indices >= self.config.num_total_experts)
            ).unsqueeze(-1)
            slots.masked_fill_(invalid, 0)
            if self.config.combine_dtype != "bf16":
                # Clear BF16 amax for NVFP4; E8M0 byte 127 is unit scale for MXFP8.
                sf_byte = 0 if self.config.combine_dtype == "nvfp4" else 127
                scales.masked_fill_(invalid, sf_byte)
        self._compiled(**self._launch_kwargs)

    def forget_launch_binding(self) -> None:
        """Drop the cached launch arguments and the tensors they reference; the
        next launch binds its own (the compiled kernel stays)."""
        self._launch_key = None
        self._launch_kwargs = None
        self._launch_weights = None
        self._launch_output = None

    def _release_execution_state(self) -> None:
        """Drop cached tensor references and free owned symmetric buffers."""
        self._compiled = None
        self.forget_launch_binding()
        self._pre_reduced_activation = None
        self._pre_reduced_activation_sf = None
        comm.free_sym_tensor(getattr(self, "shared_workspace", None))
        if self.config.reduce_topk_in_kernel:
            comm.free_sym_tensor(self.output_activation)
        self.output_activation = None
        self.shared_workspace = None
        self.local_workspace = None
        self.tmp_workspace = None
        self.shared_output = None

    def install_tuned_knobs(
        self,
        knobs: dict[str, Any],
        transformed_l1: TransformedBlockScaledWeights,
        transformed_l2: TransformedBlockScaledWeights,
    ) -> None:
        """Replace output and scratch before capture, retaining staged inputs."""
        import dataclasses

        def prepare_replacement():
            comm.ensure_not_capturing("SM107 tuning winner installation")
            if self._destroyed or self._tuning_state.graph_captured:
                raise RuntimeError(
                    "cannot tune a destroyed or captured SM107 workspace"
                )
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
            local = self._prepare_execution_local(config, kernel)
            torch.cuda.synchronize()
            return config, kernel, local

        prepared = comm.prepare_local(
            prepare_replacement,
            self.config.world_size,
            self._process_group,
            phase="winner local allocation",
        )
        if prepared is not None:
            config, kernel, local = prepared
            self._release_execution_state()
            self.config, self.kernel = config, kernel
            self._allocate_execution_state(prepared=local)

        def prepare_winner():
            if self._staged_tokens is not None:
                self._extend_shared_staging(self._staged_tokens)
            self.prepare(transformed_l1, transformed_l2)

        comm.prepare_local(
            prepare_winner,
            self.config.world_size,
            self._process_group,
            phase="winner compilation",
        )

    def destroy(self) -> None:
        """Drain outstanding work and collectively release the session buffers."""
        if self._destroyed:
            return
        comm.ensure_not_capturing("SM107 mega workspace free")
        # Symmetric free is collective and does not wait for in-flight kernels.
        torch.cuda.synchronize()
        self._release_execution_state()
        self._routing_checks.clear()
        self._tuning_inputs = None
        self._bound_scalars = {}
        self._shared_weights = None
        self._shared_staged_rows = None
        for name in ("shared_x", "shared_x_sf", "shared_x_sf_linear"):
            setattr(self, name, None)
        for name in ("x", "x_sf", "topk_weights"):
            comm.free_sym_tensor(getattr(self, name, None))
            setattr(self, name, None)
        if self.config.quant_kind == "nvfp4":
            from flashinfer.moe_ep.backends.mega.kernel.quant_stage import (
                forget_staged_tokens,
            )

            forget_staged_tokens(self.topk_idx)
        self.topk_idx = None
        self.fc1_alpha = self.fc2_alpha = self.fc1_norm_const = None
        self._default_scalar = None
        self._destroyed = True


@deprecated_aliases(apply_topk_at_fc1="apply_routing_weights_before_fc2")
def get_symm_buffer_for_sm107_block_scaled_mega_moe(
    num_total_experts: int,
    num_max_tokens: int,
    num_topk: int,
    hidden: int,
    intermediate: int,
    rank: int,
    world_size: int,
    *,
    quant_kind: Sm107QuantKind = "mxfp8_e4m3",
    kernel_variant: Literal["inference", "genphase"] = "inference",
    combine_dtype: Literal["bf16", "nvfp4", "mxfp8"] = "bf16",
    mma_tiler_mnk: Optional[Tuple[int, int, int]] = None,
    cluster_shape_mn: Tuple[int, int] = (2, 1),
    fallback_cluster_shape_mn: Optional[Tuple[int, int]] = None,
    schedule_policy: Tuple[str, Optional[int]] = ("grouped", None),
    work_id_mode: Sm107WorkIdMode = "grid_stride",
    fc2_use_bulk: bool = False,
    fc2_tma_stages: Optional[int] = None,
    epi_flag_batches: Tuple[int, int] = (4, 2),
    token_in_flag_batch: int = 1,
    token_padding_block: int = 64,
    sf_padding_block: int = 128,
    gate_up_clamp: Optional[float] = None,
    reduce_topk_in_kernel: bool = False,
    token_back_mode: Sm107TokenBackMode = "epi_warps",
    apply_routing_weights_before_fc2: bool = True,
    max_sm_count: Optional[int] = None,
    activation: Literal["swiglu", "situ", "clamped_relu2"] = "swiglu",
    situ_beta: Optional[float] = None,
    situ_linear_beta: Optional[float] = None,
    swiglu_alpha: Optional[float] = None,
    swiglu_beta: Optional[float] = None,
    batch_invariant: bool = False,
    input_norm_const: float = 1.0,
    has_fc1_alpha: bool = True,
    has_fc2_alpha: bool = True,
    has_fc1_norm_const: bool = True,
    process_group=None,
    use_tanh_sigmoid: bool = False,
    epilogue_warpgroups: int = 1,
    shared_expert: Sm107SharedExpertConfig | None = None,
    combine_dedup: bool = False,
    genphase_pusher_ctas: tuple[int, int] | None = None,
) -> Sm107BlockScaledSymmBuffer:
    """Allocate the SM107 block-scaled mega session workspace.

    Problem sizes positional, tuning knobs keyword-only (the standard mega
    allocator contract). ``intermediate`` is the width after activation. Expert
    weights are NOT owned by the workspace; they are passed per launch.
    """
    config = Sm107BlockScaledMoeConfig(
        num_total_experts=num_total_experts,
        max_tokens_per_rank=num_max_tokens,
        num_topk=num_topk,
        hidden=hidden,
        intermediate=intermediate,
        rank=rank,
        world_size=world_size,
        quant_kind=quant_kind,
        kernel_variant=kernel_variant,
        combine_dtype=combine_dtype,
        batch_invariant=batch_invariant,
        input_norm_const=input_norm_const,
        has_fc1_alpha=has_fc1_alpha,
        has_fc2_alpha=has_fc2_alpha,
        has_fc1_norm_const=has_fc1_norm_const,
        mma_tiler_mnk=mma_tiler_mnk,
        cluster_shape_mn=cluster_shape_mn,
        fallback_cluster_shape_mn=fallback_cluster_shape_mn,
        schedule_policy=schedule_policy,
        work_id_mode=work_id_mode,
        fc2_use_bulk=fc2_use_bulk,
        fc2_tma_stages=fc2_tma_stages,
        epi_flag_batches=epi_flag_batches,
        token_in_flag_batch=token_in_flag_batch,
        token_padding_block=token_padding_block,
        sf_padding_block=sf_padding_block,
        gate_up_clamp=gate_up_clamp,
        reduce_topk_in_kernel=reduce_topk_in_kernel,
        token_back_mode=token_back_mode,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        max_sm_count=max_sm_count,
        activation=activation,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        use_tanh_sigmoid=use_tanh_sigmoid,
        epilogue_warpgroups=epilogue_warpgroups,
        shared_expert=shared_expert,
        combine_dedup=combine_dedup,
        genphase_pusher_ctas=genphase_pusher_ctas,
    )
    return Sm107BlockScaledSymmBuffer(config, process_group=process_group)


def _expected_weight_shapes(
    cfg: Sm107BlockScaledMoeConfig,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], int, int]:
    """(fc1 shape, fc2 shape, fc1 SF numel/expert, fc2 SF numel/expert)."""
    experts = cfg.experts_per_rank
    fc1_out = fc1_rows_per_intermediate(cfg.activation) * cfg.intermediate
    vec = cfg.sf_vec_size
    if cfg.quant_kind in ("nvfp4", "mxfp4", "mxfp4_mxfp8"):
        fc1_shape = (experts, cfg.hidden // 2, fc1_out)
        fc2_shape = (experts, cfg.intermediate // 2, cfg.hidden)
    else:
        fc1_shape = (experts, cfg.hidden, fc1_out)
        fc2_shape = (experts, cfg.intermediate, cfg.hidden)
    fc1_sf = swizzled_flat_sf_size(fc1_out, cfg.hidden // vec)
    fc2_sf = swizzled_flat_sf_size(cfg.hidden, cfg.intermediate // vec)
    if cfg.die_aware == "on":
        # Die-major halves: entry half * E + e holds expert e's half of the
        # weight rows (and of its 128-row scale blocks).
        fc1_shape = (2 * experts, fc1_shape[1], fc1_out // 2)
        fc2_shape = (2 * experts, fc2_shape[1], cfg.hidden // 2)
        fc1_sf = swizzled_flat_sf_size(fc1_out // 2, cfg.hidden // vec)
        fc2_sf = swizzled_flat_sf_size(cfg.hidden // 2, cfg.intermediate // vec)
    return fc1_shape, fc2_shape, fc1_sf, fc2_sf


class _WeightFormat(Protocol):
    @property
    def torch_weight_data_dtype(self) -> torch.dtype: ...

    @property
    def torch_act_sf_dtype(self) -> torch.dtype: ...


def _validate_weight_leg(
    name: str,
    leg: TransformedBlockScaledWeights,
    expected_weight_shape: Tuple[int, ...],
    expected_sf_numel: int,
    cfg: _WeightFormat,
    device: torch.device,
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
    if (
        weight.dtype != cfg.torch_weight_data_dtype
        or scale.dtype != cfg.torch_act_sf_dtype
    ):
        raise ValueError(
            f"{name} requires {cfg.torch_weight_data_dtype} weights and {cfg.torch_act_sf_dtype} scales."
        )
    if not weight.permute(0, 2, 1).is_contiguous() or not scale.is_contiguous():
        raise ValueError(
            f"{name} requires K-major weights and contiguous scale planes."
        )
    if any(t.device != device or t.data_ptr() % 16 for t in leg):
        raise ValueError(f"{name} must be on {device} with 16-byte aligned storage.")


def sm107_block_scaled_mega_moe(
    y: Optional[torch.Tensor],
    transformed_l1: TransformedBlockScaledWeights,
    transformed_l2: TransformedBlockScaledWeights,
    symm_buffer: Sm107BlockScaledSymmBuffer,
    *,
    num_tokens: Optional[int] = None,
    fast_math: bool = True,  # accepted for mega API parity; the kernel has no toggle
    sync: bool = False,
) -> Optional[torch.Tensor]:
    """Fused dispatch, FC1, SwiGLU/SiTU, FC2, and combine; writes ``y[:num_tokens]``.

    The caller must have staged ``symm_buffer.x`` / ``.x_sf`` and the routing
    slices first. Record the full input count with ``note_staged_tokens`` when
    requesting a prefix of a shared Decode batch. With ``y=None`` returns a
    workspace view (valid under stream ordering until the next launch).
    """
    if not fast_math:
        import warnings

        warnings.warn(
            "fast_math=False is a no-op for the SM107 block-scaled kernel.",
            stacklevel=2,
        )
    cfg = symm_buffer.config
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

    execution_rows = num_tokens
    if cfg.shared_expert is not None and symm_buffer._bounds_shared_rows:
        staged_rows = symm_buffer.staged_tokens()
        if staged_rows is not None:
            # The reducer clears the combine slot for every staged route.
            execution_rows = staged_rows

    # A shorter output uses workspace storage so reduction still consumes the
    # entire staged batch. REDG also requires its symmetric destination.
    target = (
        y[:num_tokens]
        if y is not None
        and num_tokens > 0
        and execution_rows <= num_tokens
        and not cfg.reduce_topk_in_kernel
        and y.is_contiguous()
        and y.data_ptr() % symm_buffer.output_alignment == 0
        else None
    )
    symm_buffer.launch(
        transformed_l1, transformed_l2, output=target, num_tokens=execution_rows
    )
    out = symm_buffer.output_activation[:num_tokens] if target is None else target
    if execution_rows < num_tokens:
        out[execution_rows:].zero_()
    if y is not None and target is None:
        y[:num_tokens].copy_(out)
    if sync:
        torch.cuda.synchronize()
    return out if y is None else None


def sm107_block_scaled_mega_launch_thunk(
    transformed_l1: TransformedBlockScaledWeights,
    transformed_l2: TransformedBlockScaledWeights,
    symm_buffer: Sm107BlockScaledSymmBuffer,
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
    "Sm107BlockScaledMoeConfig",
    "Sm107BlockScaledSymmBuffer",
    "Sm107QuantKind",
    "TransformedBlockScaledWeights",
    "get_symm_buffer_for_sm107_block_scaled_mega_moe",
    "sm107_block_scaled_mega_launch_thunk",
    "sm107_block_scaled_mega_moe",
]
