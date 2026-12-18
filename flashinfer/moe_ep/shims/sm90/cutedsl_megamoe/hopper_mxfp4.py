# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM90 Humming MXFP4-weight x FP8-activation fused MegaMoE frontend.

This module is deliberately separate from :mod:`.hopper_fp8`: ordinary FP8
and Humming MXFP4 have different weight, scale, and cache identities even
though they share the same communication/session lifecycle and launch ABI.
The implementation reuses the established FP8 frontend's launch cache,
workspace teardown, CUDA-graph guards, tensor conversion, and high-level
symmetric-heap conventions while selecting only
``Sm90MegaMoESwapABMxfp4Fp8Kernel``.

Numerical/storage contract (E=local experts, T=tokens, H=hidden, I=post-SwiGLU
width):

* activation: E4M3 ``[T, H]``;
* activation scale wire: one FP32 scale replicated to ``[T, 4]``;
* FC1 packed E2M1 payload: uint8 ``[E, H/2, 2I]``, storage-K stride 1;
* FC2 packed E2M1 payload: uint8 ``[E, I/2, H]``, storage-K stride 1;
* folded K32 Humming offsets: uint8
  ``[E, N/64, logical_K/128, 16, 16]``;
* per-expert weight scale: FP32 Humming residual multiplied by 64.

The packed weights are never materialized as persistent E4M3 tensors.  The
kernel forms E4M3 bit patterns from E2M1 payloads and folded exponent offsets
in the WGMMA input path, then applies the common residual compensation in the
epilogue.
"""

from __future__ import annotations

import dataclasses
import math
import os
import warnings
from dataclasses import dataclass, field
from operator import attrgetter
from typing import (
    Any,
    Callable,
    Dict,
    Literal,
    Optional,
    Protocol,
    Tuple,
    ClassVar,
    TypeVar,
    cast,
)

import torch

from flashinfer.moe_ep._compat import deprecated_aliases
from flashinfer.moe_ep.sm90_routing import (
    SM90_ROUTING_PROFILE_BLOCK_PERMUTATION,
    normalize_sm90_routing_profile,
)

from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.mxfp4_policy import (
    resolve_mxfp4_optimizations,
)
from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.comm import (
    _CompiledMega,
    _compute_peer_offsets,
    ensure_not_capturing,
    free_sym_tensor,
    resolve_gate_up_clamp,
    sym_zeros,
)
from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_fp8 import (
    MegaMoEHopperFp8Config,
    MegaMoEHopperFp8Frontend,
    MegaMoEHopperFp8Inputs,
    _kind_to_cutlass_dtype,
    _sym_zeros_byte_view_1b,
)
from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_launch_cache import (
    adopt_launch,
    launch_cached,
)

_Fp4Buffer = TypeVar("_Fp4Buffer", bound="MegaMoEHopperMxfp4SymmBuffer")
_Fp4Inputs = TypeVar("_Fp4Inputs", bound="MegaMoEHopperMxfp4Inputs")

_MXFP4_MMA_TILER_DEFAULT = (128, 32, 128)
# Manual-mode tile when fc2_act_scale_k=128 (one h block per M=256 task tile).
_MXFP4_H128_MMA_TILER_DEFAULT = (256, 32, 128)
_MXFP4_CLUSTER_SHAPE_DEFAULT = (1, 1, 1)

_MXFP4_GROUP_SIZE = 32

_MXFP4_FOLD_M = 64
_MXFP4_FOLD_K = 128
_MXFP4_GATE_UP_INTERLEAVE = 8
_MXFP4_HUMMING_MAX_RANGE = 11
_MXFP4_EPILOGUE_COMPENSATION = 64
# Fp8Mxfp4HybridFc2ActivationScaleK: the hybrid FC2 activation keeps 1x64
# scale blocks (blockwise FP8 moved to 1x128).
_MXFP4_FC2_ACTIVATION_SCALE_K = 64
# Relu2Fc2ActivationScaleK: ReLU^2 forms one h block per epilogue warpgroup.
_RELU2_FC2_ACTIVATION_SCALE_K = 128


def default_fp4_fc2_act_scale_k(
    num_total_experts: int, num_topk: int, fc1_activation: str = "swiglu"
) -> int:
    """FC2 activation scale block for ``fc2_act_scale_k=None``.

    ReLU^2 has one block size. For SwiGLU, 1x128 h scales run 2-4.5% faster
    than 1x64 on the tuned shape (384 experts, top-6) at 2048 / 8192 tokens
    per rank (EP4 / EP8 H100, 2026-11-28) and tie below; Qwen3.8 Flash Next
    (512 experts, top-10, intermediate 640) runs 1-4% slower with them, so
    other shapes keep 1x64.
    """
    if fc1_activation == "relu2":
        return _RELU2_FC2_ACTIVATION_SCALE_K
    return 128 if (num_total_experts, num_topk) == (384, 6) else 64


# This tuple is intentionally human-readable and embedded verbatim in every
# compile key.  Changing preprocessing/layout semantics must create a new
# identity rather than reusing an ordinary FP8 or older MXFP4 specialization.
_MXFP4_COMPILE_IDENTITY = (
    "e2m1_k32",
    "humming_v1",
    "fold64x128",
    "residual64",
    "gateup8",
    "fused_layout_v2",
    "fused_local_v1",
)

# Encode the Humming weight/activation layout in the cache dtype so
# incompatible layouts cannot share winners. Tactic geometry remains in
# the cached value and problem geometry in the key.
_MXFP4_TUNING_DTYPE_ID = (
    "sm90_w_mxfp4_e2m1_k32_a_fp8_e4m3_per_token_full_hidden_"
    "humming_v1_fold_m64_k128_gateup8_packedk2_residual64_"
    "swapab_fused_layout_v2_fused_local_v2"
)


# Optional tactic fields that only travel from the config to the kernel.
_OPTIONAL_FIELDS = (
    "solo_dispatch_preamble",
    "early_cta_exit",
    "warpgroup_reg_budget",
    "k128_mainloop_prefetch",
    "skip_empty_epilogue",
    "dispatch_choose_unroll",
    "dispatch_count_loop",
    "tail_width_select",
    "dispatch_count_exchange",
)
_OPTIONAL_VALUES = attrgetter(*_OPTIONAL_FIELDS)


def _validate_complete_mxfp4_tactic(
    knobs: Dict[str, Any], *, source: str
) -> Dict[str, Any]:
    """Validate one complete external fused tactic through the tuner schema."""

    if not isinstance(knobs, dict):
        raise ValueError(f"{source} must provide an MXFP4 knob dict.")
    from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_optimization import (
        normalize_mxfp4_optimization_tactic,
    )

    try:
        return normalize_mxfp4_optimization_tactic(knobs)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: {exc}") from exc


class _HybridBlockwiseProxyConfig(MegaMoEHopperFp8Config):
    """Blockwise FP8 config that runs the shared FP8 validation for hybrid.

    The hybrid kernel follows the blockwise ABI except for its 1x64 FC2
    activation scale blocks, which every swap-AB task tile can form.
    """

    _fc2_activation_scale_k: ClassVar[int] = _MXFP4_FC2_ACTIVATION_SCALE_K


@dataclasses.dataclass(frozen=True)
class MegaMoEHopperMxfp4Config(MegaMoEHopperFp8Config):
    """Compile/launch configuration for fused Humming MXFP4 x FP8.

    The inherited communication and scheduling knobs remain available, but
    the numerical format is fixed: E4M3 activation, packed E2M1/K32 weights,
    hybrid per-token activation scaling, one FP32 accumulator, and swap-AB.
    """

    kind: Literal["fp8_e4m3"] = "fp8_e4m3"
    # The frozen dataclass subclass narrows the inherited runtime contract,
    # but mypy treats dataclass field overrides as mutable/invariant.
    fp8_scale_mode: Literal["mxfp4_hybrid"] = "mxfp4_hybrid"  # type: ignore[assignment]
    fp8_accum_mode: Literal["1xacc"] = "1xacc"
    swap_ab: bool = True
    # Preserve the qualified MXFP4 layout when the FP8 base gains new features.
    # The compact pull buffer (one dispatch slot per active warp) and the
    # dispatch-pull batch/rotation below are tactic fields; omitted fields
    # select the full 4-slot buffer and the serial, static pull.
    compact_pull_buffer: bool = False
    # Dispatch-pull rows in flight per active dispatch warp, and the per-pass
    # rotation of the warp -> row assignment (output-invariant).
    dispatch_pull_batch: int = 1
    dispatch_pull_rotate: bool = False
    generate_c: Literal[False] = False
    mma_tiler_mnk: Tuple[int, int, int] = _MXFP4_MMA_TILER_DEFAULT
    # Local layout improvements are derived defaults, not tuning axes.
    # Only these two bounded performance strategies are optional.
    fc2_tail_n8: bool = field(default=False, kw_only=True)
    fc1_ready_mode: Literal["tile", "k256"] = field(default="tile", kw_only=True)
    # FC1-output channels per FC2-activation (h) scale.  128 (the default)
    # forms one scale per M256 task tile (the FP8 blockwise rule: no M128 /
    # ping-pong tiles) and promotes FC2 once per K128 instead of per K64;
    # 64 admits every tactic.
    fc2_act_scale_k: Literal[64, 128] = field(default=128, kw_only=True)
    # FC2 token-back as 128-byte chunks of one combine row (same bytes). A
    # tactic field, on when omitted; the kernel builds it only on the layouts
    # its fc2_row_store_blocker admits and is unchanged elsewhere.
    fc2_row_store: bool = field(default=True, kw_only=True)
    # "relu2": non-gated relu(x)^2 with intermediate FC1 rows.
    fc1_activation: Literal["swiglu", "relu2"] = field(default="swiglu", kw_only=True)
    # Skip TopkReduce; the caller reduces unreduced_expert_output().
    defer_topk_reduce: bool = field(default=False, kw_only=True)
    routing_profile: str = field(
        default=SM90_ROUTING_PROFILE_BLOCK_PERMUTATION,
        kw_only=True,
    )
    # Optional tactic fields (MXFP4_PULL_DEFAULTS).
    solo_dispatch_preamble: bool = field(default=False, kw_only=True)
    early_cta_exit: bool = field(default=False, kw_only=True)
    warpgroup_reg_budget: Optional[Tuple[int, int, int]] = field(
        default=None, kw_only=True
    )
    k128_mainloop_prefetch: bool = field(default=True, kw_only=True)
    skip_empty_epilogue: bool = field(default=False, kw_only=True)
    dispatch_choose_unroll: int = field(default=-1, kw_only=True)
    dispatch_count_loop: bool = field(default=False, kw_only=True)
    tail_width_select: bool = field(default=False, kw_only=True)
    dispatch_count_exchange: bool = field(default=False, kw_only=True)
    # Not a tactic field: megakernel + a separate reduce tail that can add
    # an ``output_addend``.
    split_reduce_tail: bool = field(default=False, kw_only=True)

    _weight_format: ClassVar[str] = "MXFP4"

    def _validate_active_dispatch_warps(self) -> None:
        if isinstance(
            self.active_dispatch_warps, bool
        ) or self.active_dispatch_warps not in (1, 2, 4):
            raise ValueError("active_dispatch_warps must be 1, 2, or 4.")

    def _validate_conversion_layout(self) -> None:
        """Validate format-specific conversion metadata before common flags."""

    def _validate_weight_schedule(self) -> None:
        """Format-specific validation after the common geometry checks."""

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "routing_profile",
            normalize_sm90_routing_profile(self.routing_profile),
        )
        self._validate_conversion_layout()
        if self.kind != "fp8_e4m3":
            raise ValueError(
                f"Hopper {self._weight_format} x FP8 requires kind='fp8_e4m3'; got {self.kind!r}."
            )
        if self.fp8_scale_mode != "mxfp4_hybrid":
            raise ValueError(
                f"Hopper {self._weight_format} x FP8 requires "
                "fp8_scale_mode='mxfp4_hybrid'; "
                f"got {self.fp8_scale_mode!r}."
            )
        if self.fp8_accum_mode != "1xacc":
            raise ValueError(
                f"Hopper {self._weight_format} x FP8 supports only fp8_accum_mode='1xacc'; "
                f"got {self.fp8_accum_mode!r}."
            )
        if not isinstance(self.compact_pull_buffer, bool):
            raise ValueError("compact_pull_buffer must be a bool.")
        if self.generate_c is not False:
            raise ValueError(f"{self._weight_format} requires generate_c=False")
        if self.tail_split_pairs and self.fc1_ready_mode != "tile":
            raise ValueError(
                f"{self._weight_format} tail_split_pairs requires fc1_ready_mode='tile'"
            )
        if not self.swap_ab:
            raise ValueError(
                f"Hopper {self._weight_format} x FP8 supports only the swap-AB kernel; "
                "ordinary FP8/native-layout fallback is forbidden."
            )
        for field_name in (
            "swap_ab",
            "pingpong",
            "in_kernel_fc2_reduce",
            "dedup_dispatch",
            "grouped_token_back",
            "fc1_store_offload",
            "fc1_early_done_publish",
            "fold_producer_warps",
            "tail_split_pairs",
            "fc2_row_store",
            "defer_topk_reduce",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise ValueError(f"{field_name} must be a bool.")
        self._validate_active_dispatch_warps()
        if self.fold_producer_warps and self.active_dispatch_warps != 1:
            raise ValueError(
                "fold_producer_warps=True requires active_dispatch_warps=1."
            )
        if self.grouped_token_back:
            raise ValueError(
                f"the production {self._weight_format} BF16-combine profile does not support "
                "grouped_token_back."
            )
        if self.effective_rank_dedup not in ("off", "dispatch"):
            raise ValueError(
                f"{self._weight_format} supports rank_dedup 'off' or 'dispatch' "
                f"(dedup_dispatch); got {self.effective_rank_dedup!r}."
            )
        if self.combine_format != "bf16":
            raise ValueError(
                f"the production {self._weight_format} profile requires combine_format='bf16'."
            )
        if self.deterministic:
            raise ValueError(
                f"the production {self._weight_format} profile does not implement "
                "deterministic dispatch slots."
            )
        if isinstance(self.fc2_act_scale_k, bool) or self.fc2_act_scale_k not in (
            64,
            128,
        ):
            raise ValueError(
                f"fc2_act_scale_k must be 64 or 128, got {self.fc2_act_scale_k!r}."
            )
        if self.fc1_activation not in ("swiglu", "relu2"):
            raise ValueError(
                "fc1_activation must be 'swiglu' or 'relu2', got "
                f"{self.fc1_activation!r}."
            )
        relu2 = self.fc1_activation == "relu2"
        if relu2 and self.fc2_act_scale_k != _RELU2_FC2_ACTIVATION_SCALE_K:
            raise ValueError(
                f"{self._weight_format} fc1_activation='relu2' needs "
                f"fc2_act_scale_k={_RELU2_FC2_ACTIVATION_SCALE_K}; "
                f"got {self.fc2_act_scale_k!r}."
            )
        if relu2 and self.fc1_ready_mode != "tile":
            raise ValueError(
                f"{self._weight_format} fc1_activation='relu2' needs "
                "fc1_ready_mode='tile'."
            )
        if self.defer_topk_reduce and (
            self.in_kernel_fc2_reduce
            or self.grouped_token_back
            or self.effective_rank_dedup != "off"
            or self.split_reduce_tail
        ):
            raise ValueError(
                "defer_topk_reduce needs the per-topk FC2 staging rows: "
                "in_kernel_fc2_reduce, grouped_token_back, rank dedup and "
                "split_reduce_tail must be off."
            )
        if (
            not relu2
            and self.fc2_act_scale_k == 128
            and (self.mma_tiler_mnk[0] != 256 or self.pingpong)
        ):
            # One h block is the output of one M=256 task tile (both epilogue
            # warpgroups); a cached or default M=128 tactic does not qualify.
            raise ValueError(
                f"{self._weight_format} fc2_act_scale_k=128 needs swap-AB "
                "mma_tiler M=256 without ping-pong; got "
                f"mma_tiler_mnk={self.mma_tiler_mnk}, pingpong={self.pingpong}."
            )

        # Reuse the target FP8 config's rank, shape, scheduler, cluster,
        # ping-pong, token-back, and flag validation.  The generic base does
        # not recognize the dedicated hybrid string, so validate an otherwise
        # identical blockwise proxy (the common divisibility requirements are
        # the same; its FC2 activation scale block is fc2_act_scale_k) and
        # apply MXFP4-only constraints below.
        base_kwargs = {
            item.name: getattr(self, item.name)
            for item in dataclasses.fields(MegaMoEHopperFp8Config)
        }
        base_kwargs["fp8_scale_mode"] = "blockwise"
        tile_m, tile_n, tile_k = self.mma_tiler_mnk
        # The packed FP4 constraints below check the actual N and K geometry.
        base_kwargs["mma_tiler_mnk"] = (
            tile_m,
            64 if tile_n in (72, 80) else tile_n,
            128,
        )
        proxy_cls = (
            _HybridBlockwiseProxyConfig
            # ReLU^2's h block is per warpgroup: the 64-channel tile rule.
            if self.fc2_act_scale_k == _MXFP4_FC2_ACTIVATION_SCALE_K or relu2
            else MegaMoEHopperFp8Config
        )
        proxy_cls(**base_kwargs)
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_optimization import (
            _normalize_pull_fields,
        )

        _normalize_pull_fields(
            {
                "compact_pull_buffer": self.compact_pull_buffer,
                "dispatch_pull_batch": self.dispatch_pull_batch,
                "dispatch_pull_rotate": self.dispatch_pull_rotate,
                **{name: getattr(self, name) for name in _OPTIONAL_FIELDS},
            },
            {
                "token_back_mode": self.resolved_token_back_mode,
                "dedup_dispatch": self.dedup_dispatch,
                "grouped_token_back": self.grouped_token_back,
                "active_dispatch_warps": self.active_dispatch_warps,
            },
        )

        if tile_n in (72, 80) and tile_m != 256:
            raise ValueError(
                f"Hopper {self._weight_format} x FP8 token tiles N72/N80 require M=256; "
                f"got mma_tiler_mnk={self.mma_tiler_mnk}."
            )
        if tile_m not in (128, 256):
            raise ValueError(
                f"Hopper {self._weight_format} x FP8 requires swap-AB MMA tile M=128 or 256; "
                f"got mma_tiler_mnk={self.mma_tiler_mnk}."
            )
        if tile_k not in (128, 256):
            raise ValueError(
                f"Hopper {self._weight_format} x FP8 requires MMA tile K=128 or 256; "
                f"got mma_tiler_mnk={self.mma_tiler_mnk}."
            )
        for name, logical_k in (
            ("hidden", self.hidden),
            ("intermediate", self.intermediate),
        ):
            if logical_k % tile_k:
                raise ValueError(
                    f"Hopper {self._weight_format} x FP8 requires {name} ({logical_k}) "
                    f"divisible by MMA tile K={tile_k}."
                )
        # Validate the final model/layout/protocol before any symmetric input
        # or kernel workspace is allocated.
        self._validate_weight_schedule()
        _ = self.optimizations

    @property
    def optimizations(self):
        folded = self.fold_producer_warps and self.active_dispatch_warps == 1
        return resolve_mxfp4_optimizations(
            fp8_scale_mode=self.fp8_scale_mode,
            mma_tiler_mnk=self.mma_tiler_mnk,
            cluster_shape_mnk=self.cluster_shape_mnk,
            static_expert_shape=(self.num_experts_per_rank, self.fc1_out, self.hidden),
            world_size=self.world_size,
            pingpong=self.pingpong,
            token_back_by_dispatch=self.resolved_token_back_mode != "epi_warps",
            fc2_in_kernel_topk_reduce=self.in_kernel_fc2_reduce,
            fc1_early_done_publish=folded or self.fc1_early_done_publish,
            fc1_store_offload=False if folded else self.fc1_store_offload,
            fc2_tail_n8=self.fc2_tail_n8,
            fc1_ready_mode=self.fc1_ready_mode,
        )

    @property
    def mxfp4_hybrid(self) -> bool:
        return True

    @property
    def fc1_out(self) -> int:
        if self.fc1_activation == "relu2":
            return self.intermediate
        return 2 * self.intermediate


@dataclasses.dataclass
class MegaMoEHopperMxfp4Inputs(MegaMoEHopperFp8Inputs):
    """Per-rank tensors for one fused Humming MXFP4 x FP8 launch.

    Field names intentionally match :class:`MegaMoEHopperFp8Inputs` because
    the composite kernel keeps the same thirteen-tensor runtime ABI.  Their
    dtypes/shapes have the MXFP4 meanings documented at module scope.
    """

    _weight_format: ClassVar[str] = "MXFP4"


class MegaMoEHopperMxfp4Frontend(MegaMoEHopperFp8Frontend):
    """Lazy-compile frontend for ``Sm90MegaMoESwapABMxfp4Fp8Kernel`` only."""

    _weight_format = "MXFP4"
    _config_type: type[MegaMoEHopperMxfp4Config] = MegaMoEHopperMxfp4Config
    _inputs_type: type[MegaMoEHopperMxfp4Inputs] = MegaMoEHopperMxfp4Inputs
    _folded_scale_rows = 16
    _folded_scale_cols = 16
    _folded_scale_dtype = torch.uint8
    _validate_tactic = staticmethod(_validate_complete_mxfp4_tactic)

    def _conversion_tactic(self, kernel) -> Dict[str, Any]:
        return {"compact_pull_buffer": bool(kernel.token_comm.compact_pull_buffer)}

    def _dispatch_tactic(self, kernel) -> Dict[str, Any]:
        return {
            "dispatch_pull_batch": int(kernel.token_comm.pull_batch),
            "dispatch_pull_rotate": bool(kernel.token_comm.pull_rotate),
        }

    _config: MegaMoEHopperMxfp4Config
    _mega_key: Optional[tuple]
    _mega: Optional[_CompiledMega]

    def apply_knobs(self, knobs: Optional[dict]) -> None:
        """Apply declared packed-FP4 tactics; reject stale/cache-only fields."""
        if knobs is None:
            return
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_optimization import (
            MXFP4_PULL_DEFAULTS,
        )

        validated = self._validate_tactic(
            knobs,
            source=f"{self._weight_format} frontend.apply_knobs()",
        )
        # Normalized tactics omit default pull fields; reset them so a tactic
        # never inherits the previous tactic's pull buffer or batch.
        new_config = dataclasses.replace(
            self.config, **{**MXFP4_PULL_DEFAULTS, **validated}
        )
        if new_config == self.config:
            return
        ensure_not_capturing(f"{self._weight_format} apply_knobs (config change)")
        self._release_workspace()
        self._config = new_config

    def _mega_key_matches_config(self) -> bool:
        if self._mega_key is None:
            return False
        expected = self._mega_compile_key()
        return self._mega_key == expected or (
            len(self._mega_key) == len(expected) + 1
            and self._mega_key[:-1] == expected
            and isinstance(self._mega_key[-1], tuple)
            and len(self._mega_key[-1]) == 2
            and self._mega_key[-1][0] == "stream_max_active_clusters"
        )

    def effective_tactic(self) -> Dict[str, Any]:
        """Return the complete tactic of the current compiled kernel.

        The kernel may normalize warp-layout knobs while it establishes a
        register-feasible schedule. Cache and benchmark identities therefore
        have to use these effective values, not merely the requested config.
        """

        mega = self._mega
        if mega is None or mega.compiled is None or not self._mega_key_matches_config():
            raise RuntimeError(
                f"{self._weight_format} effective tactic requires the current frontend config "
                "to have an actual compiled kernel"
            )
        kernel = mega.kernel
        c = self.config
        return self._validate_tactic(
            {
                "swap_ab": c.swap_ab,
                "pingpong": c.pingpong,
                "mma_tiler_mnk": tuple(c.mma_tiler_mnk),
                "cluster_shape_mnk": tuple(c.cluster_shape_mnk),
                "fp8_accum_mode": c.fp8_accum_mode,
                "load_balance_mode": c.load_balance_mode,
                "token_back_mode": c.resolved_token_back_mode,
                "in_kernel_fc2_reduce": c.in_kernel_fc2_reduce,
                "group_hint": kernel.group_hint,
                "num_sched_stages": kernel.num_sched_stages,
                "dedup_dispatch": bool(kernel.rank_dedup),
                "grouped_token_back": bool(kernel.grouped_token_back),
                "combine_format": str(kernel.combine_format),
                "active_dispatch_warps": int(kernel.token_comm.active_dispatch_warps),
                "fc1_store_offload": bool(kernel.fc1_store_offload),
                "fc1_early_done_publish": bool(kernel.fc1_early_done_publish),
                "fold_producer_warps": bool(kernel.fold_producer_warps),
                "tail_split_pairs": bool(kernel.tail_split_pairs),
                "fc2_tail_n8": kernel.mxfp4_optimizations.fc2_tail_n8,
                "fc1_ready_mode": kernel.mxfp4_optimizations.fc1_ready_mode,
                # The request, not what the kernel built: a layout outside
                # the allow-list must not turn into an opt-out when this
                # tactic is applied again, tuned again or cached.
                "fc2_row_store": bool(c.fc2_row_store),
                # As requested, like fc2_row_store.
                **{name: getattr(c, name) for name in _OPTIONAL_FIELDS},
                **self._dispatch_tactic(kernel),
                **self._conversion_tactic(kernel),
            },
            source=f"{self._weight_format} frontend effective tactic",
        )

    @property
    def config(self) -> MegaMoEHopperMxfp4Config:
        config = super().config
        if (
            not isinstance(config, self._config_type)
            or type(config)._weight_format != self._weight_format
        ):
            raise RuntimeError(
                f"{self._weight_format} frontend lost its format-specific config."
            )
        return config

    def _mega_compile_key(self) -> tuple:
        c = self.config
        return (
            "sm90_mxfp4_fp8_megamoe",
            *_MXFP4_COMPILE_IDENTITY,
            ("optimization_policy", c.optimizations.identity()),
            # Make logical-K versus packed storage-K explicit.  Shape fields
            # later in the inherited key would distinguish these in practice,
            # but naming both protects against future generic packed formats.
            ("fc1_logical_storage_k", c.hidden, c.hidden // 2),
            ("fc2_logical_storage_k", c.intermediate, c.intermediate // 2),
            ("compact_pull_buffer", c.compact_pull_buffer),
            ("fc2_act_scale_k", c.fc2_act_scale_k),
            ("dispatch_pull", c.dispatch_pull_batch, c.dispatch_pull_rotate),
            ("fc2_row_store", c.fc2_row_store),
            ("optional_fields", _OPTIONAL_VALUES(c)),
            ("split_reduce_tail", c.split_reduce_tail),
            ("fc1_activation", c.fc1_activation),
            ("defer_topk_reduce", c.defer_topk_reduce),
            *super()._mega_compile_key(),
        )

    @staticmethod
    def _assert_mirrored_constants() -> None:
        """Fail closed if the clean vendor drop changes the Humming layout."""
        MegaMoEHopperFp8Frontend._assert_mirrored_constants()

        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.common.megamoe_constants import (
            Fp8Mxfp4HybridFc2ActivationScaleK,
        )
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.mxfp4_cutedsl import (
            MXFP4_FOLD_M,
            MXFP4_GROUP_SIZE,
            MXFP4_K_TILE,
        )

        mirrored = (
            ("MXFP4_GROUP_SIZE", MXFP4_GROUP_SIZE, _MXFP4_GROUP_SIZE),
            ("MXFP4_FOLD_M", MXFP4_FOLD_M, _MXFP4_FOLD_M),
            ("MXFP4_K_TILE", MXFP4_K_TILE, _MXFP4_FOLD_K),
            (
                "Fp8Mxfp4HybridFc2ActivationScaleK",
                Fp8Mxfp4HybridFc2ActivationScaleK,
                _MXFP4_FC2_ACTIVATION_SCALE_K,
            ),
        )
        for name, source_value, expected in mirrored:
            if source_value != expected:
                raise RuntimeError(
                    f"kernel drop changed {name} ({source_value} != {expected}); "
                    "bump the MXFP4 compile identity and re-audit preprocessing, "
                    "folded-offset shapes, and launch validation."
                )

    def _prepare_compile(self, key: tuple) -> Optional[_CompiledMega]:
        ensure_not_capturing("MXFP4 cute.compile + symmetric-heap allocation")
        self._release_workspace()
        return None

    @staticmethod
    def _kernel_class():
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.megamoe_kernel_fp8 import (
            Sm90MegaMoESwapABMxfp4Fp8Kernel,
        )

        return Sm90MegaMoESwapABMxfp4Fp8Kernel

    @staticmethod
    def _push_kernel_class():
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.push_megamoe_kernel_fp8 import (
            Sm90MegaMoESwapABMxfp4Fp8PushKernel,
        )

        return Sm90MegaMoESwapABMxfp4Fp8PushKernel

    def _kernel_extra_kwargs(self) -> Dict[str, Any]:
        c = self.config
        extra = {
            **{name: getattr(c, name) for name in _OPTIONAL_FIELDS},
            "split_reduce_tail": c.split_reduce_tail,
        }
        if c.fc1_activation != "swiglu":
            extra["fc1_activation"] = c.fc1_activation
        return extra

    def unreduced_expert_output(self, num_tokens: int) -> torch.Tensor:
        """``[num_tokens, num_topk, hidden]`` BF16 per-topk FC2 rows.

        With ``defer_topk_reduce`` the launch stops before the top-k
        reduction; row ``[t, k]`` is the output of expert ``topk_idx[t, k]``
        for this rank's token ``t``, without the routing weight when
        ``apply_routing_weights_before_fc2`` is False.  The view aliases the
        symmetric workspace: consume it before the next launch.
        """
        mega = self._mega
        if mega is None or mega.kernel is None:
            raise RuntimeError("unreduced_expert_output needs a compiled launch.")
        offset, nbytes, _, shape = mega.kernel.region_view(
            "unreduced_expert_output", shared=True
        )
        rows = mega.shared_workspace[offset : offset + nbytes]
        return rows.view(torch.bfloat16).view(shape)[:num_tokens]

    def _push_kernel_extra_kwargs(self) -> Dict[str, Any]:
        return {}

    def _allocate_compiled_workspace(self, kernel) -> _CompiledMega:
        c = self.config
        local_ws_bytes, shared_ws_bytes = kernel.get_workspace_sizes()
        local_workspace = torch.zeros(
            (local_ws_bytes,), dtype=torch.uint8, device="cuda"
        )
        shared_workspace = sym_zeros((shared_ws_bytes,), torch.uint8)
        # Publish ownership immediately after the collective allocation so
        # peer-offset or compile failures can use the all-rank discard path.
        mega = _CompiledMega(
            compiled=None,
            kernel=kernel,
            local_workspace=local_workspace,
            shared_workspace=shared_workspace,
            symmetric_base=0,
            peer_offsets_list=(),
        )
        self._mega = mega
        self._mega_key = None
        symmetric_base, peer_offsets_list = _compute_peer_offsets(
            shared_workspace, c.world_size
        )
        mega.symmetric_base = symmetric_base
        mega.peer_offsets_list = tuple(peer_offsets_list)
        return mega

    def _after_compile(self, mega: _CompiledMega, key: tuple) -> None:
        self._mega_key = key

    _REDUCE_TAIL_ARGS = (
        "topk_idx",
        "topk_weights",
        "output_activation",
        "shared_workspace",
        "stream",
    )

    def _compile_reduce_tails(self, mega: _CompiledMega, compile_kwargs: dict) -> None:
        """Compile the reduce tail a split megakernel leaves out, without and
        with an addend."""
        import cutlass.cute as cute
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.moe_hopper_fp8.mxfp4_reduce_tail import (
            Sm90Mxfp4ReduceTail,
        )

        tail = Sm90Mxfp4ReduceTail(mega.kernel)
        args = {name: compile_kwargs[name] for name in self._REDUCE_TAIL_ARGS}
        mega.reduce_tail = cute.compile(tail, output_addend=None, **args)
        # The output doubles as the example addend (same dtype and layout).
        mega.reduce_tail_addend = cute.compile(
            tail, output_addend=compile_kwargs["output_activation"], **args
        )

    def run(
        self,
        inputs: MegaMoEHopperFp8Inputs,
        *,
        num_tokens: Optional[int] = None,
        sync: bool = True,
        reset_counters: bool = False,
    ) -> Optional[torch.Tensor]:
        if not self._config.split_reduce_tail:
            # No split tail (first term of _has_split_reduce_tail).
            # MegaMoEHopperNvfp4Frontend.run repeats this branch.
            return super().run(
                inputs, num_tokens=num_tokens, sync=sync, reset_counters=reset_counters
            )
        return self.run_with_addend(
            inputs, num_tokens=num_tokens, sync=sync, reset_counters=reset_counters
        )

    def run_with_addend(
        self,
        inputs: MegaMoEHopperFp8Inputs,
        *,
        num_tokens: Optional[int] = None,
        sync: bool = True,
        reset_counters: bool = False,
        output_addend: Optional[torch.Tensor] = None,
        before_reduce: Optional[Callable[[], None]] = None,
    ) -> Optional[torch.Tensor]:
        """``MegaMoEHopperFp8Frontend.run``; a split kernel then launches
        ``before_reduce()`` and its reduce tail, which adds ``output_addend``."""
        if not _has_split_reduce_tail(self.config):
            if output_addend is not None or before_reduce is not None:
                raise ValueError(
                    "output_addend / before_reduce need a kernel with the "
                    "split reduce tail"
                )
            return super().run(
                inputs, num_tokens=num_tokens, sync=sync, reset_counters=reset_counters
            )
        out = super().run(
            inputs, num_tokens=num_tokens, sync=False, reset_counters=reset_counters
        )
        if out is None:
            return None
        mega = self._mega
        if before_reduce is not None:
            before_reduce()
        args = {name: mega.launch_kwargs[name] for name in self._REDUCE_TAIL_ARGS}
        if output_addend is None:
            mega.reduce_tail(output_addend=None, **args)
        else:
            mega.reduce_tail_addend(output_addend=self._to_cute(output_addend), **args)
        if sync and not torch.cuda.is_current_stream_capturing():
            torch.cuda.synchronize()
        return out

    def make_launch_thunk(
        self,
        inputs: MegaMoEHopperFp8Inputs,
        *,
        num_tokens: Optional[int] = None,
    ) -> Callable[[], None]:
        """The inherited thunk, followed by the plain reduce tail if split."""
        thunk = super().make_launch_thunk(inputs, num_tokens=num_tokens)
        if not _has_split_reduce_tail(self.config):
            return thunk
        mega = self._mega
        tail = None if mega is None else mega.reduce_tail
        launch_inputs = self._prepare_launch_inputs(inputs, num_tokens=num_tokens)
        if tail is None or launch_inputs is None:
            return thunk
        runtime_kwargs = self._build_mega_runtime_kwargs(launch_inputs, mega)
        args = {name: runtime_kwargs[name] for name in self._REDUCE_TAIL_ARGS}

        def split_thunk() -> None:
            thunk()
            tail(output_addend=None, **args)

        return split_thunk

    def _ensure_mega_compiled(self, inputs: MegaMoEHopperFp8Inputs) -> _CompiledMega:
        if (
            not isinstance(inputs, self._inputs_type)
            or type(inputs)._weight_format != self._weight_format
        ):
            raise TypeError(
                f"{self._weight_format} frontend requires {self._inputs_type.__name__}."
            )
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.comm import (
            get_stream_max_active_clusters,
        )

        c = self.config
        cluster_size = c.cluster_shape_mnk[0] * c.cluster_shape_mnk[1]
        max_active_clusters = get_stream_max_active_clusters(cluster_size)
        key = (
            *self._mega_compile_key(),
            ("stream_max_active_clusters", max_active_clusters),
        )
        if self._mega is not None and self._mega_key == key:
            return self._mega

        cached = self._prepare_compile(key)
        if cached is not None:
            return cached

        import cutlass.cute as cute
        from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.common.megamoe_constants import (
            Fp8E8M0SfVecSize,
            SfPaddingBlock,
        )

        self._assert_mirrored_constants()
        if not c.swap_ab:
            # Redundant with config validation by design: never let a mutated
            # object silently select the ordinary FP8/native class.
            raise RuntimeError(f"{self._weight_format} frontend requires swap_ab=True.")

        static_expert_shape = (
            c.num_experts_per_rank,
            c.fc1_out,
            c.hidden,
        )
        token_padding_block = c.mma_tiler_mnk[1]

        if c.dispatch_mode == "push":
            from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.hopper.workload import (
                validate_hopper_dispatch_mode,
                wave_aligned_swapab_group_hint,
            )

            validate_hopper_dispatch_mode(
                "push", generate_c=False, deterministic=c.deterministic
            )
            eff_clusters = max(1, int(max_active_clusters * c.cluster_scale))
            if c.push_sm_reserve in ("all", "resident"):
                comm_ctas = (
                    c.world_size + 1 + c.push_sf_pushers + c.push_data_pushers
                    if c.push_sm_reserve == "all"
                    else 1 + c.push_sf_pushers + c.push_data_pushers
                )
                avail_sms = max(
                    cluster_size, max_active_clusters * cluster_size - comm_ctas
                )
                eff_clusters = min(eff_clusters, avail_sms // cluster_size)
            group_hint = c.group_hint
            if group_hint is None:
                routed_per_rank = c.num_tokens_per_rank * c.num_topk
                group_hint = wave_aligned_swapab_group_hint(
                    max_active_clusters=eff_clusters,
                    intermediate_gateup=c.fc1_out,
                    tile_m=c.mma_tiler_mnk[0],
                    token_tile=c.mma_tiler_mnk[1],
                    cluster_m=c.cluster_shape_mnk[0],
                    experts_per_rank=c.num_experts_per_rank,
                    mean_tokens_per_expert=routed_per_rank / c.num_experts_per_rank,
                    routed_tokens_per_rank=routed_per_rank,
                )
            kernel = self._push_kernel_class()(
                mma_tiler_mnk=c.mma_tiler_mnk,
                cluster_shape_mnk=c.cluster_shape_mnk,
                use_2cta_instrs=c.use_2cta_instrs,
                group_hint=group_hint,
                token_padding_block=token_padding_block,
                sf_padding_block=math.lcm(SfPaddingBlock, token_padding_block),
                static_expert_shape=static_expert_shape,
                ab_dtype=_kind_to_cutlass_dtype(c.kind),
                fp8_scale_mode="mxfp4_hybrid",
                fp8_accum_mode="1xacc",
                world_size=c.world_size,
                local_rank=c.rank,
                num_topk=c.num_topk,
                max_tokens_per_rank=c.num_tokens_per_rank,
                hidden=c.hidden,
                fc2_in_kernel_topk_reduce=c.in_kernel_fc2_reduce,
                apply_topk_in_fc1=c.apply_routing_weights_before_fc2,
                epi_flag_batch=c.epi_flag_batch,
                gate_up_clamp=self._gate_up_clamp,
                sf_pusher_cta_count=c.push_sf_pushers,
                data_pusher_cta_count=c.push_data_pushers,
                compact_activation=c.push_compact_activation,
                use_pdl=c.push_use_pdl,
                load_balance_mode=c.load_balance_mode,
                mxfp4_fc2_tail_n8=c.fc2_tail_n8,
                mxfp4_fc1_ready_mode=c.fc1_ready_mode,
                mxfp4_fc2_act_scale_k=c.fc2_act_scale_k,
                mxfp4_fc2_row_store=False,
                **self._push_kernel_extra_kwargs(),
            )
            launch_clusters = eff_clusters
        else:
            group_hint = (
                c.group_hint if c.group_hint is not None else max_active_clusters
            )
            # There is intentionally no conditional class selection or fallback.
            kernel = self._kernel_class()(
                mma_tiler_mnk=c.mma_tiler_mnk,
                cluster_shape_mnk=c.cluster_shape_mnk,
                use_2cta_instrs=c.use_2cta_instrs,
                group_hint=group_hint,
                token_padding_block=token_padding_block,
                # The activation-SF TMA addresses a token tile as (expert SF base +
                # tile * N) // N, so every expert's SF base must be a multiple of N.
                sf_padding_block=-(-SfPaddingBlock // token_padding_block)
                * token_padding_block,
                load_balance_mode=c.load_balance_mode,
                static_expert_shape=static_expert_shape,
                force_static_sched=c.force_static_sched,
                clc_bundle_size=c.clc_bundle_size,
                num_sched_stages=c.num_sched_stages,
                ab_dtype=_kind_to_cutlass_dtype(c.kind),
                sf_vec_size=Fp8E8M0SfVecSize,
                fp8_scale_mode="mxfp4_hybrid",
                # The kernel derives the h block from mxfp4_fc2_act_scale_k.
                fp8_accum_mode="1xacc",
                pingpong=c.pingpong,
                world_size=c.world_size,
                local_rank=c.rank,
                num_topk=c.num_topk,
                max_tokens_per_rank=c.num_tokens_per_rank,
                hidden=c.hidden,
                fc2_in_kernel_topk_reduce=c.in_kernel_fc2_reduce,
                apply_topk_in_fc1=c.apply_routing_weights_before_fc2,
                token_back_mode=c.resolved_token_back_mode,
                epi_flag_batch=c.epi_flag_batch,
                flag_batch=c.flag_batch,
                gate_up_clamp=(
                    None if c.fc1_activation == "relu2" else self._gate_up_clamp
                ),
                grouped_token_back=c.grouped_token_back,
                rank_dedup=c.effective_rank_dedup,
                combine_format=c.combine_format,
                active_dispatch_warps=c.active_dispatch_warps,
                compact_pull_buffer=c.compact_pull_buffer,
                dispatch_pull_rows=c.dispatch_pull_batch,
                dispatch_pull_rotate=c.dispatch_pull_rotate,
                fc1_store_offload=c.fc1_store_offload,
                fc1_early_done_publish=c.fc1_early_done_publish,
                fold_producer_warps=c.fold_producer_warps,
                generate_c=False,
                mxfp4_fc2_tail_n8=c.fc2_tail_n8,
                mxfp4_fc1_ready_mode=c.fc1_ready_mode,
                mxfp4_fc2_act_scale_k=c.fc2_act_scale_k,
                mxfp4_fc2_row_store=c.fc2_row_store,
                tail_split_pairs=c.tail_split_pairs,
                **self._kernel_extra_kwargs(),
            )
            kernel.defer_reductions = c.defer_topk_reduce
            launch_clusters = max(1, int(max_active_clusters * c.cluster_scale))

        mega = self._allocate_compiled_workspace(kernel)
        compile_kwargs = self._build_mega_runtime_kwargs(inputs, mega)
        compile_kwargs["max_active_clusters"] = launch_clusters
        if c.enable_iket:
            compile_kwargs["options"] = "iket"
        mega.compiled = cute.compile(kernel, **compile_kwargs)
        if getattr(kernel, "_split_reduce_tail", False):
            self._compile_reduce_tails(mega, compile_kwargs)
        self._after_compile(mega, key)
        return mega

    @classmethod
    def _slice_inputs(
        cls,
        inputs: MegaMoEHopperFp8Inputs,
        num_tokens: int,
    ) -> MegaMoEHopperMxfp4Inputs:
        if (
            not isinstance(inputs, cls._inputs_type)
            or type(inputs)._weight_format != cls._weight_format
        ):
            raise TypeError(
                f"{cls._weight_format} frontend requires {cls._inputs_type.__name__}."
            )
        tok = slice(None, num_tokens)
        return cls._inputs_type(
            activation=inputs.activation[tok],
            activation_sf=inputs.activation_sf[tok],
            topk_idx=inputs.topk_idx[tok],
            topk_weights=inputs.topk_weights[tok],
            fc1_weight=inputs.fc1_weight,
            fc1_weight_sf=inputs.fc1_weight_sf,
            fc1_activation_dequant_scale=inputs.fc1_activation_dequant_scale,
            fc1_weight_dequant_scale=inputs.fc1_weight_dequant_scale,
            fc2_weight=inputs.fc2_weight,
            fc2_weight_sf=inputs.fc2_weight_sf,
            fc2_activation_dequant_scale=inputs.fc2_activation_dequant_scale,
            fc2_weight_dequant_scale=inputs.fc2_weight_dequant_scale,
            output_activation=inputs.output_activation[tok],
        )

    def _validate_inputs(
        self,
        inputs: MegaMoEHopperFp8Inputs,
        *,
        num_tokens: int,
    ) -> None:
        if (
            not isinstance(inputs, self._inputs_type)
            or type(inputs)._weight_format != self._weight_format
        ):
            raise TypeError(
                f"{self._weight_format} frontend requires {self._inputs_type.__name__}."
            )
        c = self.config
        buf_tokens = int(inputs.activation.shape[0])
        if num_tokens > buf_tokens:
            raise ValueError(
                f"num_tokens ({num_tokens}) exceeds activation buffer size "
                f"({buf_tokens})."
            )
        if num_tokens > c.num_tokens_per_rank:
            raise ValueError(
                f"num_tokens ({num_tokens}) exceeds config.num_tokens_per_rank "
                f"({c.num_tokens_per_rank})."
            )

        current_device = torch.cuda.current_device()

        def require_cuda(name: str, tensor: torch.Tensor) -> None:
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"{name} must be a torch.Tensor.")
            if not tensor.is_cuda:
                raise ValueError(f"{name} must be a CUDA tensor.")
            if tensor.device.index != current_device:
                raise ValueError(
                    f"{name} must be on current cuda:{current_device}, "
                    f"got {tensor.device}."
                )

        require_cuda("activation", inputs.activation)
        if tuple(inputs.activation.shape) != (buf_tokens, c.hidden):
            raise ValueError(
                f"activation must have shape ({buf_tokens}, {c.hidden}), "
                f"got {tuple(inputs.activation.shape)}."
            )
        if inputs.activation.dtype != torch.float8_e4m3fn:
            raise ValueError(
                f"{self._weight_format} MegaMoE activation must be torch.float8_e4m3fn, "
                f"got {inputs.activation.dtype}."
            )
        if inputs.activation.stride(-1) != 1:
            raise ValueError("activation must have contiguous hidden dimension.")

        require_cuda("activation_sf", inputs.activation_sf)
        if tuple(inputs.activation_sf.shape) != (buf_tokens, 4):
            raise ValueError(
                f"{self._weight_format} hybrid activation_sf must have exact shape "
                f"({buf_tokens}, 4), got {tuple(inputs.activation_sf.shape)}."
            )
        if inputs.activation_sf.dtype != torch.float32:
            raise ValueError(
                f"{self._weight_format} hybrid activation_sf must be float32, "
                f"got {inputs.activation_sf.dtype}."
            )
        if not inputs.activation_sf.is_contiguous():
            raise ValueError("activation_sf [T,4] must be contiguous.")
        if inputs.activation_sf.data_ptr() % 16:
            raise ValueError("activation_sf rows must start at 16-byte alignment.")

        token_contracts = (
            (
                "topk_idx",
                inputs.topk_idx,
                (buf_tokens, c.num_topk),
                torch.int64,
            ),
            (
                "topk_weights",
                inputs.topk_weights,
                (buf_tokens, c.num_topk),
                torch.float32,
            ),
            (
                "output_activation",
                inputs.output_activation,
                (buf_tokens, c.hidden),
                torch.bfloat16,
            ),
        )
        for name, tensor, token_shape, dtype in token_contracts:
            require_cuda(name, tensor)
            shape = tuple(tensor.shape)
            if (
                name == "output_activation"
                and not c.in_kernel_fc2_reduce
                and len(shape) == 2
                and 0 < shape[0] <= buf_tokens
            ):
                # Direct output: the reducer's grid follows the rows of the
                # caller's tensor.
                shape = (buf_tokens, shape[1])
            if shape != token_shape:
                raise ValueError(
                    f"{name} must have shape {token_shape}, got {tuple(tensor.shape)}."
                )
            if tensor.dtype != dtype:
                raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}.")

        e = c.num_experts_per_rank
        packed_weight_contracts = (
            (
                "fc1_weight",
                inputs.fc1_weight,
                (e, c.hidden // 2, c.fc1_out),
            ),
            (
                "fc2_weight",
                inputs.fc2_weight,
                (e, c.intermediate // 2, c.hidden),
            ),
        )
        for name, tensor, weight_shape in packed_weight_contracts:
            require_cuda(name, tensor)
            if tensor.dtype != torch.uint8 or tuple(tensor.shape) != weight_shape:
                raise ValueError(
                    f"{name} must be packed {self._weight_format} uint8 with shape "
                    f"{weight_shape}; "
                    f"got {tensor.dtype} {tuple(tensor.shape)}."
                )
            if tensor.stride(1) != 1:
                raise ValueError(
                    f"{name} must have packed storage-K stride 1 on dim 1; "
                    f"got strides {tuple(tensor.stride())}."
                )
            if tensor.data_ptr() % 16:
                raise ValueError(f"{name} must be 16-byte aligned.")

        offset_contracts = (
            (
                "fc1_weight_sf",
                inputs.fc1_weight_sf,
                (
                    e,
                    c.fc1_out // 64,
                    c.hidden // 128,
                    self._folded_scale_rows,
                    self._folded_scale_cols,
                ),
            ),
            (
                "fc2_weight_sf",
                inputs.fc2_weight_sf,
                (
                    e,
                    c.hidden // 64,
                    c.intermediate // 128,
                    self._folded_scale_rows,
                    self._folded_scale_cols,
                ),
            ),
        )
        for name, tensor, offset_shape in offset_contracts:
            require_cuda(name, tensor)
            if (
                tensor.dtype != self._folded_scale_dtype
                or tuple(tensor.shape) != offset_shape
            ):
                raise ValueError(
                    f"{name} must be folded {self._weight_format} scales "
                    f"with dtype {self._folded_scale_dtype} and shape "
                    f"{offset_shape}; got {tensor.dtype} {tuple(tensor.shape)}."
                )
            if not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous.")
            if tensor.data_ptr() % 16:
                raise ValueError(f"{name} must be 16-byte aligned.")

        scale_contracts = (
            (
                "fc1_activation_dequant_scale",
                inputs.fc1_activation_dequant_scale,
                (1,),
            ),
            (
                "fc1_weight_dequant_scale",
                inputs.fc1_weight_dequant_scale,
                (e,),
            ),
            (
                "fc2_activation_dequant_scale",
                inputs.fc2_activation_dequant_scale,
                (1,),
            ),
            (
                "fc2_weight_dequant_scale",
                inputs.fc2_weight_dequant_scale,
                (e,),
            ),
        )
        for name, tensor, scale_shape in scale_contracts:
            require_cuda(name, tensor)
            if tensor.dtype != torch.float32 or tuple(tensor.shape) != scale_shape:
                raise ValueError(
                    f"{name} must be float32 with shape {scale_shape}; "
                    f"got {tensor.dtype} {tuple(tensor.shape)}."
                )
            if not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous.")


# Kernel-ready leg: processed packed payload, folded offset, static unit
# activation placeholder, and per-expert Humming residual * 64.
TransformedMxfp4Weights = Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


@dataclass
class MegaMoEHopperMxfp4SymmBuffer:
    """Symmetric staging/workspace owner for one fused MXFP4 session."""

    num_total_experts: int
    num_max_tokens: int
    num_topk: int
    hidden: int
    intermediate: int
    rank: int
    world_size: int

    x: torch.Tensor
    x_sf: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor
    output_activation: torch.Tensor

    _frontend: MegaMoEHopperMxfp4Frontend
    _sym_roots: list[torch.Tensor] = field(default_factory=list)
    _destroyed: bool = False

    @property
    def kind(self) -> str:
        return "fp8_e4m3"

    @property
    def fp8_scale_mode(self) -> str:
        return "mxfp4_hybrid"

    @property
    def num_experts_per_rank(self) -> int:
        return self.num_total_experts // self.world_size

    def destroy(self) -> None:
        """Release compiled workspaces before symmetric input buffers."""
        if self._destroyed:
            return
        self._frontend.release()
        for root in self._sym_roots:
            free_sym_tensor(root)
        self._sym_roots.clear()
        self._destroyed = True


def resolve_hopper_mxfp4_knobs(
    knobs: Optional[Any],
    *,
    world_size: int,
    hidden: int,
    intermediate: int,
    num_total_experts: int,
    num_topk: int,
    num_max_tokens: int,
    gate_up_clamp: Optional[float] = None,
    routing_profile: str = SM90_ROUTING_PROFILE_BLOCK_PERMUTATION,
    fc2_act_scale_k: Optional[int] = None,
    fc1_activation: Literal["swiglu", "relu2"] = "swiglu",
    defer_topk_reduce: bool = False,
) -> Dict[str, Any]:
    """Resolve only MXFP4-keyed knobs; never consult FP8 heuristics/cache.

    Cache entries are keyed by the h block and the FC1 activation, and the
    heuristic falls back only to tactics that can form the h block (M=256
    cooperative for SwiGLU 1x128). ReLU^2 needs ``fc1_ready_mode='tile'``.
    ``defer_topk_reduce`` keeps one FC2 row per route, which rank-deduplicated
    dispatch does not: a cached, default or heuristic tactic resolves with
    ``dedup_dispatch=False`` and is otherwise unchanged.
    """
    if fc2_act_scale_k is None:
        fc2_act_scale_k = default_fp4_fc2_act_scale_k(
            num_total_experts, num_topk, fc1_activation
        )
    routing_profile = normalize_sm90_routing_profile(routing_profile)
    if isinstance(knobs, dict):
        return _validate_complete_mxfp4_tactic(
            knobs,
            source="explicit MXFP4 knobs",
        )
    if knobs == "auto":
        raise ValueError(
            "direct MXFP4 knob resolution cannot execute collective autotune; "
            "pass knobs='auto' through Sm90PullMxfp4MegaKernelBackend"
        )
    if knobs is not None:
        raise ValueError("knobs must be None or an MXFP4 knob dict.")

    from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.knob_cache import lookup_knobs
    from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_tuner import (
        _ordered_base_candidates,
        hopper_mxfp4_cache_provenance_sha256,
        is_hopper_mxfp4_tactic_h_block_compatible,
        is_hopper_mxfp4_tactic_shape_compatible,
        require_hopper_mxfp4_fused_tuning_device,
    )

    require_hopper_mxfp4_fused_tuning_device()
    cached = lookup_knobs(
        dtype=_MXFP4_TUNING_DTYPE_ID,
        fp8_scale_mode="mxfp4_hybrid",
        world_size=world_size,
        hidden=hidden,
        intermediate=intermediate,
        num_experts=num_total_experts,
        topk=num_topk,
        max_tokens=num_max_tokens,
        gate_up_clamp=gate_up_clamp,
        routing_profile=routing_profile,
        tuning_provenance_sha256=hopper_mxfp4_cache_provenance_sha256(
            routing_profile=routing_profile,
            fc2_act_scale_k=fc2_act_scale_k,
            fc1_activation=fc1_activation,
        ),
    )
    if cached is not None:
        tactic = _validate_complete_mxfp4_tactic(
            cached,
            source="MXFP4 tuning-cache entry",
        )
        if not is_hopper_mxfp4_tactic_shape_compatible(
            tactic,
            hidden=hidden,
            intermediate=intermediate,
        ) or not is_hopper_mxfp4_tactic_h_block_compatible(
            tactic, fc2_act_scale_k=fc2_act_scale_k, fc1_activation=fc1_activation
        ):
            raise ValueError(
                "MXFP4 tuning-cache tactic is incompatible with "
                f"hidden={hidden}, intermediate={intermediate}, "
                f"fc2_act_scale_k={fc2_act_scale_k}, "
                f"fc1_activation={fc1_activation!r}"
            )
        return _without_dedup_if_deferred(tactic, defer_topk_reduce)

    from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_optimization import (
        hopper_fp4_shared_default_tactic,
        hopper_mxfp4_fused_default_tactic,
        select_mxfp4_density_default_tactic,
    )

    default = hopper_mxfp4_fused_default_tactic(
        num_max_tokens,
        hidden=hidden,
        intermediate=intermediate,
        num_experts=num_total_experts,
        world_size=world_size,
        routing_profile=routing_profile,
        num_topk=num_topk,
    )
    if default is None:
        default = hopper_fp4_shared_default_tactic(
            num_max_tokens,
            hidden=hidden,
            intermediate=intermediate,
            num_experts=num_total_experts,
            world_size=world_size,
            routing_profile=routing_profile,
            num_topk=num_topk,
            fc2_act_scale_k=fc2_act_scale_k,
        )
    if default is None:
        default = select_mxfp4_density_default_tactic(
            num_max_tokens,
            hidden=hidden,
            intermediate=intermediate,
            num_experts=num_total_experts,
            world_size=world_size,
            num_topk=num_topk,
            routing_profile=routing_profile,
            fc2_act_scale_k=fc2_act_scale_k,
            fc1_activation=fc1_activation,
        )
    if default is not None:
        if fc1_activation == "relu2" and default.get("fc1_ready_mode") == "k256":
            # The K256 readiness map assumes folded SwiGLU output; the tile
            # mode runs the same geometry.
            default = {**default, "fc1_ready_mode": "tile"}
        return _without_dedup_if_deferred(
            _validate_complete_mxfp4_tactic(default, source="MXFP4 per-bucket default"),
            defer_topk_reduce,
        )
    # Otherwise prefer the legacy bucket winner when legal; smaller shapes may
    # require the first legal tactic in the stable manifest union instead.
    return _without_dedup_if_deferred(
        _validate_complete_mxfp4_tactic(
            _ordered_base_candidates(
                num_max_tokens,
                hidden=hidden,
                intermediate=intermediate,
                routing_profile=routing_profile,
                fc2_act_scale_k=fc2_act_scale_k,
                fc1_activation=fc1_activation,
            )[0],
            source="MXFP4 legacy heuristic",
        ),
        defer_topk_reduce,
    )


def _without_dedup_if_deferred(
    tactic: Dict[str, Any], defer_topk_reduce: bool
) -> Dict[str, Any]:
    if defer_topk_reduce and tactic.get("dedup_dispatch"):
        return {**tactic, "dedup_dispatch": False}
    return tactic


_Fp4Cfg = TypeVar("_Fp4Cfg", bound=MegaMoEHopperMxfp4Config)


def _apply_fp4_push_policy(
    config: _Fp4Cfg,
    *,
    dispatch_mode: Literal["auto", "pull", "push"],
    manual_selector: bool,
    knobs: Optional[Any],
    token_back_mode: Optional[str],
    weight_format: str,
) -> _Fp4Cfg:
    """Resolve and apply Hopper FP4 Push dispatch overrides onto a validated config."""
    env_dispatch_mode = (
        os.environ.get("FLASHINFER_MOE_EP_DISPATCH_MODE", "").strip().lower()
    )
    requested = (
        env_dispatch_mode
        if (dispatch_mode == "auto" and env_dispatch_mode in ("auto", "pull", "push"))
        else dispatch_mode
    )
    if requested not in ("auto", "pull", "push"):
        raise ValueError(
            f"dispatch_mode must be 'auto', 'pull', or 'push', got {requested!r}"
        )
    if requested == "pull":
        return config
    # The Push kernel has SwiGLU FC1 only and always reduces the top-k rows.
    if config.fc1_activation != "swiglu" or config.defer_topk_reduce:
        if requested == "push":
            raise ValueError(
                "dispatch_mode='push' supports neither fc1_activation='relu2' "
                "nor defer_topk_reduce=True."
            )
        return config

    from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.hopper.workload import (
        select_hopper_fp4_push_policy,
        validate_hopper_dispatch_mode,
        workload_from_forward_context,
    )

    wl = workload_from_forward_context(
        config.num_tokens_per_rank,
        num_topk=config.num_topk,
        world_size=config.world_size,
        num_total_experts=config.num_total_experts,
        hidden=config.hidden,
        intermediate_gateup=2 * config.intermediate,
    )
    dev_name = (
        torch.cuda.get_device_name(torch.cuda.current_device())
        if torch.cuda.is_available()
        else ""
    )
    push_policy = select_hopper_fp4_push_policy(
        wl,
        weight_format=weight_format,
        device_name=dev_name,
        generate_c=False,
        deterministic=config.deterministic,
    )
    push_eligible = (
        config.world_size > 1
        and not config.deterministic
        and not manual_selector
        and not isinstance(knobs, dict)
        and knobs != "auto"
        and not config.in_kernel_fc2_reduce
        and not config.grouped_token_back
        and not config.split_reduce_tail
        and config.combine_format == "bf16"
        and token_back_mode in (None, "epi_warps")
    )
    if requested == "push":
        validate_hopper_dispatch_mode(
            "push", generate_c=False, deterministic=config.deterministic
        )
        if config.split_reduce_tail:
            raise ValueError(
                "dispatch_mode='push' does not support split_reduce_tail=True."
            )
        use_push = True
    else:
        use_push = push_eligible and push_policy is not None

    if not use_push:
        return config

    t = config.num_tokens_per_rank
    data_pushers = (
        push_policy.data_pushers
        if push_policy is not None
        else (1 if t <= 4 else (2 if t <= 16 else 4))
    )
    sm_reserve: Literal["all", "resident", "none"] = (
        push_policy.sm_reserve if push_policy is not None else "resident"
    )
    updates: Dict[str, Any] = dict(
        dispatch_mode="push",
        push_compact_activation=False,
        push_data_pushers=data_pushers,
        push_sf_pushers=1,
        push_sm_reserve=sm_reserve,
        push_use_pdl=True,
        dedup_dispatch=False,
        rank_dedup="off",
        active_dispatch_warps=1,
        fold_producer_warps=True,
        fc1_store_offload=False,
        fc1_early_done_publish=True,
        compact_pull_buffer=False,
        dispatch_pull_batch=1,
        dispatch_pull_rotate=False,
        fc2_row_store=False,
        fc2_tail_n8=False,
        fc1_ready_mode="tile",
        tail_split_pairs=False,
        token_back_mode="epi_warps",
        load_balance_mode="static",
    )
    if not manual_selector and push_policy is not None:
        updates.update(
            swap_ab=True,
            pingpong=False,
            mma_tiler_mnk=push_policy.mma_tiler_mnk,
            cluster_shape_mnk=push_policy.cluster_shape_mnk,
            group_hint=None,
        )
    final_tile = updates.get("mma_tiler_mnk", config.mma_tiler_mnk)
    if hasattr(config, "nvfp4_fc1_k256_overlap"):
        nv_conv = getattr(config, "nvfp4_conversion", None)
        if final_tile[2] != 256:
            updates["nvfp4_fc1_k256_overlap"] = False
            if nv_conv is not None and nv_conv.sf_stages != 0:
                updates["nvfp4_conversion"] = dataclasses.replace(nv_conv, sf_stages=0)
        elif not manual_selector:
            updates["nvfp4_fc1_k256_overlap"] = True
            if nv_conv is not None and nv_conv.sf_stages != 0:
                updates["nvfp4_conversion"] = dataclasses.replace(nv_conv, sf_stages=0)
    return dataclasses.replace(config, **updates)


@deprecated_aliases(apply_topk_in_fc1="apply_routing_weights_before_fc2")
def _resolve_hopper_mxfp4_mega_moe_config(
    num_total_experts: int,
    num_max_tokens: int,
    num_topk: int,
    hidden: int,
    intermediate: int,
    rank: int,
    world_size: int,
    *,
    kind: Literal["fp8_e4m3"] = "fp8_e4m3",
    fp8_scale_mode: Literal["mxfp4_hybrid"] = "mxfp4_hybrid",
    fp8_accum_mode: Literal["1xacc"] = "1xacc",
    knobs: Optional[Any] = None,
    swap_ab: Optional[bool] = None,
    pingpong: Optional[bool] = None,
    mma_tiler_mnk: Optional[Tuple[int, int, int]] = None,
    cluster_shape_mnk: Optional[Tuple[int, int, int]] = None,
    load_balance_mode: Optional[Literal["static", "atomic_counter"]] = None,
    gate_up_clamp: Optional[float] = None,
    activation_clamp: Optional[float] = None,
    in_kernel_fc2_reduce: bool = False,
    token_back_mode: Optional[
        Literal["epi_warps", "standalone_warps", "reuse_dispatch_warps"]
    ] = None,
    dedup_dispatch: Optional[bool] = None,
    grouped_token_back: bool = False,
    combine_format: str = "bf16",
    active_dispatch_warps: Optional[int] = None,
    fc1_store_offload: Optional[bool] = None,
    fc1_early_done_publish: Optional[bool] = None,
    fold_producer_warps: Optional[bool] = None,
    compact_pull_buffer: Optional[bool] = None,
    dispatch_pull_batch: Optional[int] = None,
    dispatch_pull_rotate: Optional[bool] = None,
    apply_routing_weights_before_fc2: bool = True,
    group_hint: Optional[int] = None,
    clc_bundle_size: Optional[int] = None,
    num_sched_stages: Optional[int] = None,
    flag_batch: int = 1,
    epi_flag_batch: Tuple[int, int] = (2, 4),
    cluster_scale: Optional[float] = None,
    routing_profile: str = SM90_ROUTING_PROFILE_BLOCK_PERMUTATION,
    fc2_act_scale_k: Optional[int] = None,
    dispatch_mode: Literal["auto", "pull", "push"] = "auto",
    split_reduce_tail: bool = False,
    fc1_activation: Literal["swiglu", "relu2"] = "swiglu",
    defer_topk_reduce: bool = False,
) -> MegaMoEHopperMxfp4Config:
    """Resolve the complete MXFP4 constructor request without allocation."""
    if fc2_act_scale_k is None:
        fc2_act_scale_k = default_fp4_fc2_act_scale_k(
            num_total_experts, num_topk, fc1_activation
        )

    routing_profile = normalize_sm90_routing_profile(routing_profile)
    manual_geometry = any(
        value is not None
        for value in (
            swap_ab,
            pingpong,
            mma_tiler_mnk,
            cluster_shape_mnk,
            group_hint,
            num_sched_stages,
        )
    )
    manual_execution = any(
        value is not None
        for value in (
            load_balance_mode,
            dedup_dispatch,
            active_dispatch_warps,
            fc1_store_offload,
            fc1_early_done_publish,
            fold_producer_warps,
        )
    )
    manual_selector = manual_geometry or manual_execution
    if manual_selector and knobs is not None:
        raise ValueError(
            "pass either explicit fused geometry/execution axes or knobs=, not both."
        )

    clamp = resolve_gate_up_clamp(
        gate_up_clamp=gate_up_clamp,
        activation_clamp=activation_clamp,
    )
    if manual_selector:
        # Every explicit geometry/execution selector is completely local: do
        # not consult a cache and accidentally inherit the remaining choices
        # from a tuned session. Omitted fields use the historical manual-mode
        # defaults below.
        resolved: Dict[str, Any] = dict(
            swap_ab=True if swap_ab is None else swap_ab,
            pingpong=False if pingpong is None else pingpong,
            mma_tiler_mnk=(
                (
                    _MXFP4_H128_MMA_TILER_DEFAULT
                    if fc2_act_scale_k == 128
                    else _MXFP4_MMA_TILER_DEFAULT
                )
                if mma_tiler_mnk is None
                else tuple(mma_tiler_mnk)
            ),
            cluster_shape_mnk=(
                _MXFP4_CLUSTER_SHAPE_DEFAULT
                if cluster_shape_mnk is None
                else tuple(cluster_shape_mnk)
            ),
        )
    else:
        resolved = resolve_hopper_mxfp4_knobs(
            knobs,
            world_size=world_size,
            hidden=hidden,
            intermediate=intermediate,
            num_total_experts=num_total_experts,
            num_topk=num_topk,
            num_max_tokens=num_max_tokens,
            gate_up_clamp=clamp,
            routing_profile=routing_profile,
            fc2_act_scale_k=fc2_act_scale_k,
            fc1_activation=fc1_activation,
            defer_topk_reduce=defer_topk_reduce,
        )
        # Match the established FP8 shim's precedence rule: an explicit
        # caller token-back choice wins over a cache entry.
        if token_back_mode is not None:
            resolved.pop("token_back_mode", None)
        # Pull-buffer fields are tactic fields omitted at their defaults; an
        # explicit caller value wins over the tactic in the same way.
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_optimization import (
            MXFP4_PULL_DEFAULTS,
        )

        resolved = {**MXFP4_PULL_DEFAULTS, **resolved}
        for name, value in (
            ("compact_pull_buffer", compact_pull_buffer),
            ("dispatch_pull_batch", dispatch_pull_batch),
            ("dispatch_pull_rotate", dispatch_pull_rotate),
        ):
            if value is not None:
                resolved.pop(name)
        # A tactic's pull batch keeps rows in the idle slots of the full
        # 4-slot buffer of the serial epi_warps dispatch. When an explicit
        # token-back mode or compact buffer rules that out, keep the rest of
        # the tactic with one row in flight; the batch never changes outputs.
        if resolved.get("dispatch_pull_batch", 1) > 1 and (
            compact_pull_buffer or token_back_mode not in (None, "epi_warps")
        ):
            resolved["dispatch_pull_batch"] = 1
        # Dispatch-side token-back keeps the unrotated serial pull loop, so an
        # explicit dispatch-side mode also drops the tactic's rotation.
        if (
            token_back_mode not in (None, "epi_warps")
            and "dispatch_pull_rotate" in resolved
        ):
            resolved["dispatch_pull_rotate"] = False
        # Symmetrically, an explicit batch > 1 needs the full buffer and drops
        # the tactic's compact one. It cannot override the tactic's token-back,
        # dedup or dispatch-warp layout, so a conflict there is an error. Other
        # values fall through to the config's validation.
        if type(dispatch_pull_batch) is int and dispatch_pull_batch > 1:
            if compact_pull_buffer is None:
                resolved["compact_pull_buffer"] = False
            mode = token_back_mode or resolved.get("token_back_mode", "epi_warps")
            warps = resolved.get("active_dispatch_warps", 1)
            if (
                mode != "epi_warps"
                or resolved.get("dedup_dispatch", False)
                or resolved.get("grouped_token_back", False)
                or dispatch_pull_batch * warps > 4
            ):
                source = "requested" if token_back_mode is not None else "the tactic's"
                raise ValueError(
                    f"dispatch_pull_batch={dispatch_pull_batch} needs "
                    "token_back_mode='epi_warps' without dedup_dispatch or "
                    "grouped_token_back, and dispatch_pull_batch * "
                    f"active_dispatch_warps <= 4; got {source} "
                    f"token_back_mode={mode!r} and the tactic's "
                    f"dedup_dispatch={resolved.get('dedup_dispatch', False)}, "
                    f"grouped_token_back={resolved.get('grouped_token_back', False)}, "
                    f"active_dispatch_warps={warps}. Choose a tactic that allows "
                    "it or leave dispatch_pull_batch unset."
                )

    config = MegaMoEHopperMxfp4Config(
        rank=rank,
        world_size=world_size,
        num_tokens_per_rank=num_max_tokens,
        num_topk=num_topk,
        num_total_experts=num_total_experts,
        hidden=hidden,
        intermediate=intermediate,
        kind=kind,
        fp8_scale_mode=fp8_scale_mode,
        fp8_accum_mode=fp8_accum_mode,
        swap_ab=True,
        pingpong=False,
        mma_tiler_mnk=_MXFP4_MMA_TILER_DEFAULT,
        cluster_shape_mnk=_MXFP4_CLUSTER_SHAPE_DEFAULT,
        load_balance_mode=(
            "static" if load_balance_mode is None else load_balance_mode
        ),
        gate_up_clamp=clamp,
        in_kernel_fc2_reduce=in_kernel_fc2_reduce,
        token_back_mode=token_back_mode,
        dedup_dispatch=False if dedup_dispatch is None else dedup_dispatch,
        grouped_token_back=grouped_token_back,
        combine_format=combine_format,
        active_dispatch_warps=(
            1 if active_dispatch_warps is None else active_dispatch_warps
        ),
        fc1_store_offload=(True if fc1_store_offload is None else fc1_store_offload),
        fc1_early_done_publish=(
            False if fc1_early_done_publish is None else fc1_early_done_publish
        ),
        fold_producer_warps=(
            active_dispatch_warps in (None, 1)
            if fold_producer_warps is None
            else fold_producer_warps
        ),
        compact_pull_buffer=(
            False if compact_pull_buffer is None else compact_pull_buffer
        ),
        dispatch_pull_batch=1 if dispatch_pull_batch is None else dispatch_pull_batch,
        dispatch_pull_rotate=(
            False if dispatch_pull_rotate is None else dispatch_pull_rotate
        ),
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        group_hint=group_hint,
        clc_bundle_size=clc_bundle_size,
        num_sched_stages=num_sched_stages,
        flag_batch=flag_batch,
        epi_flag_batch=epi_flag_batch,
        cluster_scale=1.0 if cluster_scale is None else cluster_scale,
        routing_profile=routing_profile,
        # Placeholder valid for the M=128 base geometry; the requested h
        # block is applied together with the resolved geometry below.
        fc2_act_scale_k=cast(Literal[64, 128], _MXFP4_FC2_ACTIVATION_SCALE_K),
        split_reduce_tail=split_reduce_tail,
    )
    if cluster_scale is not None:
        resolved.pop("cluster_scale", None)
    # Applied with the final geometry: ReLU^2 relaxes the 1x128 tile rule.
    activation_fields: Dict[str, Any] = {}
    if fc1_activation != "swiglu":
        activation_fields["fc1_activation"] = fc1_activation
    if defer_topk_reduce:
        activation_fields["defer_topk_reduce"] = True
    if resolved or activation_fields or fc2_act_scale_k != config.fc2_act_scale_k:
        # External knob/cache/heuristic dicts were already validated as a
        # complete tactic (legacy 17/19-field inputs reset omitted strategies).
        # Manual selection uses an internal geometry
        # mapping assembled above; the concrete config performs value
        # validation without pretending it is a complete external tactic.
        # The h scale block is validated against the final geometry.
        config = dataclasses.replace(
            config,
            **resolved,
            **activation_fields,
            fc2_act_scale_k=cast(Literal[64, 128], fc2_act_scale_k),
        )
        if not isinstance(config, MegaMoEHopperMxfp4Config):
            raise RuntimeError("MXFP4 knob application changed config type.")
    config = _apply_fp4_push_policy(
        config,
        dispatch_mode=dispatch_mode,
        manual_selector=manual_selector,
        knobs=knobs,
        token_back_mode=token_back_mode,
        weight_format="mxfp4",
    )
    return config


@deprecated_aliases(apply_topk_in_fc1="apply_routing_weights_before_fc2")
def get_symm_buffer_for_hopper_mxfp4_mega_moe(
    num_total_experts: int,
    num_max_tokens: int,
    num_topk: int,
    hidden: int,
    intermediate: int,
    rank: int,
    world_size: int,
    *,
    kind: Literal["fp8_e4m3"] = "fp8_e4m3",
    fp8_scale_mode: Literal["mxfp4_hybrid"] = "mxfp4_hybrid",
    fp8_accum_mode: Literal["1xacc"] = "1xacc",
    knobs: Optional[Any] = None,
    swap_ab: Optional[bool] = None,
    pingpong: Optional[bool] = None,
    mma_tiler_mnk: Optional[Tuple[int, int, int]] = None,
    cluster_shape_mnk: Optional[Tuple[int, int, int]] = None,
    load_balance_mode: Optional[Literal["static", "atomic_counter"]] = None,
    gate_up_clamp: Optional[float] = None,
    activation_clamp: Optional[float] = None,
    in_kernel_fc2_reduce: bool = False,
    token_back_mode: Optional[
        Literal["epi_warps", "standalone_warps", "reuse_dispatch_warps"]
    ] = None,
    dedup_dispatch: Optional[bool] = None,
    grouped_token_back: bool = False,
    combine_format: str = "bf16",
    active_dispatch_warps: Optional[int] = None,
    fc1_store_offload: Optional[bool] = None,
    fc1_early_done_publish: Optional[bool] = None,
    fold_producer_warps: Optional[bool] = None,
    compact_pull_buffer: Optional[bool] = None,
    dispatch_pull_batch: Optional[int] = None,
    dispatch_pull_rotate: Optional[bool] = None,
    apply_routing_weights_before_fc2: bool = True,
    group_hint: Optional[int] = None,
    clc_bundle_size: Optional[int] = None,
    num_sched_stages: Optional[int] = None,
    flag_batch: int = 1,
    epi_flag_batch: Tuple[int, int] = (2, 4),
    cluster_scale: Optional[float] = None,
    routing_profile: str = SM90_ROUTING_PROFILE_BLOCK_PERMUTATION,
    fc2_act_scale_k: Optional[int] = None,
    dispatch_mode: Literal["auto", "pull", "push"] = "auto",
    split_reduce_tail: bool = False,
    fc1_activation: Literal["swiglu", "relu2"] = "swiglu",
    defer_topk_reduce: bool = False,
) -> MegaMoEHopperMxfp4SymmBuffer:
    """Allocate symmetric inputs and a fused Humming MXFP4 frontend.

    ``knobs=None`` performs a lookup using a dedicated, versioned MXFP4
    fused identity, then uses the manifest-derived per-token heuristic on a
    cache miss. Supplying any fused geometry or execution axis instead uses
    cache-free manual defaults. Collective ``knobs="auto"`` is owned by the production
    backend because it requires live weights, staged routing, and every EP
    rank in lockstep. Explicit geometry/execution axes and ``knobs=`` are
    mutually exclusive. An explicit token-back mode retains its established
    precedence over a cached tactic, and so do explicit pull-buffer fields
    (``compact_pull_buffer``, ``dispatch_pull_batch``,
    ``dispatch_pull_rotate``); ``None`` leaves them to the tactic.
    """
    config = _resolve_hopper_mxfp4_mega_moe_config(
        num_total_experts,
        num_max_tokens,
        num_topk,
        hidden,
        intermediate,
        rank,
        world_size,
        kind=kind,
        fp8_scale_mode=fp8_scale_mode,
        fp8_accum_mode=fp8_accum_mode,
        knobs=knobs,
        swap_ab=swap_ab,
        pingpong=pingpong,
        mma_tiler_mnk=mma_tiler_mnk,
        cluster_shape_mnk=cluster_shape_mnk,
        load_balance_mode=load_balance_mode,
        gate_up_clamp=gate_up_clamp,
        activation_clamp=activation_clamp,
        in_kernel_fc2_reduce=in_kernel_fc2_reduce,
        token_back_mode=token_back_mode,
        dedup_dispatch=dedup_dispatch,
        grouped_token_back=grouped_token_back,
        combine_format=combine_format,
        active_dispatch_warps=active_dispatch_warps,
        fc1_store_offload=fc1_store_offload,
        fc1_early_done_publish=fc1_early_done_publish,
        fold_producer_warps=fold_producer_warps,
        compact_pull_buffer=compact_pull_buffer,
        dispatch_pull_batch=dispatch_pull_batch,
        dispatch_pull_rotate=dispatch_pull_rotate,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        group_hint=group_hint,
        clc_bundle_size=clc_bundle_size,
        num_sched_stages=num_sched_stages,
        flag_batch=flag_batch,
        epi_flag_batch=epi_flag_batch,
        cluster_scale=cluster_scale,
        routing_profile=routing_profile,
        fc2_act_scale_k=fc2_act_scale_k,
        dispatch_mode=dispatch_mode,
        split_reduce_tail=split_reduce_tail,
        fc1_activation=fc1_activation,
        defer_topk_reduce=defer_topk_reduce,
    )
    return _get_symm_buffer_for_hopper_mxfp4_mega_moe_from_resolved_config(config)


def _get_symm_buffer_for_hopper_mxfp4_mega_moe_from_resolved_config(
    config: MegaMoEHopperMxfp4Config,
) -> MegaMoEHopperMxfp4SymmBuffer:
    return _allocate_fp4_symm_buffer(
        config, MegaMoEHopperMxfp4Frontend, MegaMoEHopperMxfp4SymmBuffer
    )


def _allocate_fp4_symm_buffer(
    config: MegaMoEHopperMxfp4Config,
    frontend_type,
    buffer_type: Callable[..., _Fp4Buffer],
) -> _Fp4Buffer:
    """Allocate a fused workspace from one already-resolved immutable config."""
    frontend = frontend_type(config)
    num_total_experts = config.num_total_experts
    num_max_tokens = config.num_tokens_per_rank
    num_topk = config.num_topk
    hidden = config.hidden
    intermediate = config.intermediate
    rank = config.rank
    world_size = config.world_size
    sym_roots: list[torch.Tensor] = []
    x, x_root = _sym_zeros_byte_view_1b((num_max_tokens, hidden), torch.float8_e4m3fn)
    sym_roots.append(x_root)

    # One logical token scale repeated into four FP32 words.  The staging
    # layer writes all four lanes; keeping the allocation exact makes an
    # accidental generic blockwise [T,H/128] wire fail validation.
    x_sf = sym_zeros((num_max_tokens, 4), torch.float32)
    sym_roots.append(x_sf)
    topk_idx = sym_zeros((num_max_tokens, num_topk), torch.int64)
    topk_idx.fill_(-1)
    sym_roots.append(topk_idx)
    topk_weights = sym_zeros((num_max_tokens, num_topk), torch.float32)
    sym_roots.append(topk_weights)
    output_activation = sym_zeros((num_max_tokens, hidden), torch.bfloat16)
    sym_roots.append(output_activation)

    return buffer_type(
        num_total_experts=num_total_experts,
        num_max_tokens=num_max_tokens,
        num_topk=num_topk,
        hidden=hidden,
        intermediate=intermediate,
        rank=rank,
        world_size=world_size,
        x=x,
        x_sf=x_sf,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        output_activation=output_activation,
        _frontend=frontend,
        _sym_roots=sym_roots,
    )


def _resolve_transformed_mxfp4_weights(
    transformed: TransformedMxfp4Weights,
    leg: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    try:
        weight, folded_offset, activation_placeholder, residual_x64 = transformed
    except (TypeError, ValueError):
        raise ValueError(
            f"transformed_{leg} must be a strict four-slot tuple "
            "(packed_weight, folded_offset, unit_activation_placeholder, "
            "residual_x64)."
        ) from None
    if any(
        item is None
        for item in (weight, folded_offset, activation_placeholder, residual_x64)
    ):
        raise ValueError(
            f"transformed_{leg} cannot contain None; MXFP4 metadata does not "
            "use ordinary-FP8 unit-scale substitution."
        )
    return weight, folded_offset, activation_placeholder, residual_x64


class _Mxfp4InputBuffer(Protocol):
    x: torch.Tensor
    x_sf: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor
    output_activation: torch.Tensor


def _build_mxfp4_inputs(
    symm_buffer: _Mxfp4InputBuffer,
    transformed_l1: TransformedMxfp4Weights,
    transformed_l2: TransformedMxfp4Weights,
) -> MegaMoEHopperMxfp4Inputs:
    return _build_fp4_inputs(
        symm_buffer,
        transformed_l1,
        transformed_l2,
        MegaMoEHopperMxfp4Inputs,
        _resolve_transformed_mxfp4_weights,
    )


def _build_fp4_inputs(
    symm_buffer: _Mxfp4InputBuffer,
    transformed_l1: TransformedMxfp4Weights,
    transformed_l2: TransformedMxfp4Weights,
    inputs_type: Callable[..., _Fp4Inputs],
    resolve_weights,
) -> _Fp4Inputs:
    (
        fc1_weight,
        fc1_weight_sf,
        fc1_activation_dequant_scale,
        fc1_weight_dequant_scale,
    ) = resolve_weights(transformed_l1, "l1")
    (
        fc2_weight,
        fc2_weight_sf,
        fc2_activation_dequant_scale,
        fc2_weight_dequant_scale,
    ) = resolve_weights(transformed_l2, "l2")
    return inputs_type(
        activation=symm_buffer.x,
        activation_sf=symm_buffer.x_sf,
        topk_idx=symm_buffer.topk_idx,
        topk_weights=symm_buffer.topk_weights,
        fc1_weight=fc1_weight,
        fc1_weight_sf=fc1_weight_sf,
        fc1_activation_dequant_scale=fc1_activation_dequant_scale,
        fc1_weight_dequant_scale=fc1_weight_dequant_scale,
        fc2_weight=fc2_weight,
        fc2_weight_sf=fc2_weight_sf,
        fc2_activation_dequant_scale=fc2_activation_dequant_scale,
        fc2_weight_dequant_scale=fc2_weight_dequant_scale,
        output_activation=symm_buffer.output_activation,
    )


def _reducer_can_write(
    y: Optional[torch.Tensor],
    n: int,
    frontend: MegaMoEHopperFp8Frontend,
) -> bool:
    """Whether the standalone top-k reducer may store into the caller's ``y``:
    contiguous, 16-byte aligned, on the launch device, at least one row."""
    return (
        y is not None
        and n > 0
        and not frontend.config.in_kernel_fc2_reduce
        and y.is_cuda
        and y.device.index == torch.cuda.current_device()
        and y.is_contiguous()
        and y.data_ptr() % 16 == 0
    )


def _forget_caller_output_launch(frontend: MegaMoEHopperFp8Frontend) -> None:
    """Drop the frontend's launch entry: it holds the caller's output, which a
    pooled frontend must not keep alive."""
    mega = frontend._mega
    if mega is not None:
        mega.launch_key = None
        mega.launch_kwargs = None
        mega.launch_output = None
        mega.launch_exe = None


def _tensor_byte_span(t: torch.Tensor) -> Tuple[int, int]:
    """``[first, last)`` byte addresses a (possibly strided) tensor can touch."""
    if t.numel() == 0:
        return (t.data_ptr(), t.data_ptr())
    last = sum(
        (size - 1) * stride for size, stride in zip(t.shape, t.stride(), strict=True)
    )
    return (t.data_ptr(), t.data_ptr() + (last + 1) * t.element_size())


def _has_split_reduce_tail(config: MegaMoEHopperMxfp4Config) -> bool:
    """The kernel's rule: no split tail with in-kernel reduce or grouped
    token-back. Its other terms (internode GIN, whole-token return, combine
    dedup, deferred reductions) are options this frontend refuses or never
    passes to its kernel (defer_topk_reduce rejects split_reduce_tail)."""
    return (
        config.split_reduce_tail
        and not config.in_kernel_fc2_reduce
        and not config.grouped_token_back
    )


def _reducer_takes_addend(
    addend: torch.Tensor, frontend: MegaMoEHopperMxfp4Frontend
) -> bool:
    """Whether the split reduce tail of a direct launch can read ``addend``
    (validated against the output by ``_check_output_addend``)."""
    return (
        _has_split_reduce_tail(frontend.config)
        and addend.is_contiguous()
        and addend.data_ptr() % 16 == 0
    )


def hopper_mxfp4_mega_moe(
    y: Optional[torch.Tensor],
    transformed_l1: TransformedMxfp4Weights,
    transformed_l2: TransformedMxfp4Weights,
    symm_buffer: MegaMoEHopperMxfp4SymmBuffer,
    *,
    num_tokens: Optional[int] = None,
    gate_up_clamp: Optional[float] = None,
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    sync: bool = False,
    direct_output: bool = False,
    output_addend: Optional[torch.Tensor] = None,
    before_reduce: Optional[Callable[[], None]] = None,
) -> Optional[torch.Tensor]:
    """Launch fused dispatch + MXFP4 FC1/FC2 + combine with no fallback.

    ``direct_output``, ``output_addend`` and ``before_reduce`` are those of
    ``MoEEpMegaLayer.forward``: the reducer writes ``y`` only where
    ``_reducer_can_write`` holds (a direct launch leaves the workspace output
    unwritten), and the addend is added by the split reduce tail of a direct
    launch, else by a separate add.
    """
    if not fast_math:
        warnings.warn(
            "fast_math=False has no effect in the CuTeDSL SM90 MXFP4 path.",
            UserWarning,
            stacklevel=2,
        )
    if symm_buffer._destroyed:
        raise RuntimeError("symm_buffer.destroy() was already called.")

    n = num_tokens if num_tokens is not None else symm_buffer.num_max_tokens
    if n < 0 or n > symm_buffer.num_max_tokens:
        raise ValueError(
            f"num_tokens must be in [0, {symm_buffer.num_max_tokens}], got {n}."
        )
    if n == 0 and symm_buffer._frontend.config.in_kernel_fc2_reduce:
        if output_addend is not None or before_reduce is not None:
            _check_output_addend(y, output_addend, n, symm_buffer)
            _add_output_addend(y, output_addend, before_reduce)
        return symm_buffer.output_activation[:0] if y is None else None
    if y is not None:
        if tuple(y.shape) != (n, symm_buffer.hidden):
            raise ValueError(
                f"y must have shape ({n}, {symm_buffer.hidden}), got {tuple(y.shape)}."
            )
        if y.dtype != torch.bfloat16:
            raise ValueError(f"y must be bfloat16, got {y.dtype}.")
    if output_addend is not None or before_reduce is not None:
        _check_output_addend(y, output_addend, n, symm_buffer)

    clamp = resolve_gate_up_clamp(
        gate_up_clamp=gate_up_clamp,
        activation_clamp=activation_clamp,
    )
    if clamp is not None:
        symm_buffer._frontend.set_gate_up_clamp(clamp)

    inputs = _build_mxfp4_inputs(symm_buffer, transformed_l1, transformed_l2)
    frontend = symm_buffer._frontend
    direct = direct_output and _reducer_can_write(y, n, frontend)
    fold = False
    # Launch the full padded workspace.  topk_idx[n:] == -1 masks tail rows;
    # this matches the kernel-team fused driver and keeps compile shape stable.
    if frontend.config.defer_topk_reduce:
        # The top-k axis is still open: return [n, topk, hidden] rows.  No
        # reduce runs, so there is no caller output or addend to write.
        if y is not None or output_addend is not None or direct_output:
            raise ValueError(
                "defer_topk_reduce returns the unreduced [tokens, topk, hidden] "
                "rows; pass y=None, no output_addend and direct_output=False."
            )
        frontend.run(inputs, num_tokens=None, sync=False)
        result = frontend.unreduced_expert_output(n)
        if sync and not torch.cuda.is_current_stream_capturing():
            torch.cuda.synchronize()
        return result
    if not direct:
        if output_addend is not None and n > 0:
            # The launch stores into the workspace output before the addend is read.
            a0, a1 = _tensor_byte_span(output_addend)
            w0, w1 = _tensor_byte_span(symm_buffer.output_activation)
            if a0 < w1 and w0 < a1:
                raise ValueError("output_addend must not overlap the workspace output.")
        out = frontend.run(inputs, num_tokens=None, sync=False)
    else:
        inputs.output_activation = y
        # The reduce tail adds the addend where it can; else a separate add.
        fold = output_addend is not None and _reducer_takes_addend(
            output_addend, frontend
        )
        tail_args = (output_addend, before_reduce) if fold else (None, None)
        if launch_cached(frontend, inputs, *tail_args):
            out = y
        else:
            try:
                if fold:
                    out = frontend.run_with_addend(
                        inputs,
                        num_tokens=None,
                        sync=False,
                        output_addend=output_addend,
                        before_reduce=before_reduce,
                    )
                else:
                    out = frontend.run(inputs, num_tokens=None, sync=False)
                fold = fold and out is not None
                adopt_launch(frontend, inputs)
            finally:
                _forget_caller_output_launch(frontend)
    if y is None:
        result = out[:n] if out is not None else symm_buffer.output_activation[:0]
    else:
        result = None
        if out is not None and not direct:
            y.copy_(out[:n])
    if output_addend is not None and not fold:
        _add_output_addend(y, output_addend, before_reduce)
    if sync and not torch.cuda.is_current_stream_capturing():
        torch.cuda.synchronize()
    return result


def _check_output_addend(
    y: Optional[torch.Tensor],
    output_addend: Optional[torch.Tensor],
    n: int,
    symm_buffer: MegaMoEHopperMxfp4SymmBuffer,
) -> None:
    """Validate the ``output_addend`` / ``before_reduce`` keywords of a launch."""
    if output_addend is None:
        raise ValueError("before_reduce is only used together with output_addend.")
    if y is None:
        raise ValueError("output_addend requires a caller output y.")
    if tuple(output_addend.shape) != (n, symm_buffer.hidden):
        raise ValueError(
            f"output_addend must have shape ({n}, {symm_buffer.hidden}), "
            f"got {tuple(output_addend.shape)}."
        )
    if output_addend.dtype != torch.bfloat16:
        raise ValueError(f"output_addend must be bfloat16, got {output_addend.dtype}.")
    if output_addend.device != y.device:
        raise ValueError(
            f"output_addend must be on the device of y ({y.device}), "
            f"got {output_addend.device}."
        )
    a0, a1 = _tensor_byte_span(output_addend)
    y0, y1 = _tensor_byte_span(y)
    if a0 < y1 and y0 < a1:
        raise ValueError("output_addend must not overlap y.")


def _add_output_addend(
    y: torch.Tensor,
    output_addend: torch.Tensor,
    before_reduce: Optional[Callable[[], None]],
) -> None:
    """``y += output_addend`` as one BF16 add, after the caller's hook."""
    if before_reduce is not None:
        before_reduce()
    y.add_(output_addend)


def hopper_mxfp4_mega_launch_thunk(
    transformed_l1: TransformedMxfp4Weights,
    transformed_l2: TransformedMxfp4Weights,
    symm_buffer: MegaMoEHopperMxfp4SymmBuffer,
) -> Callable[[], None]:
    """Build a zero-argument steady-state fused MXFP4 launch thunk."""
    if symm_buffer._destroyed:
        raise RuntimeError("symm_buffer.destroy() was already called.")
    inputs = _build_mxfp4_inputs(symm_buffer, transformed_l1, transformed_l2)
    return symm_buffer._frontend.make_launch_thunk(inputs)


__all__ = [
    "MegaMoEHopperMxfp4Config",
    "MegaMoEHopperMxfp4Frontend",
    "MegaMoEHopperMxfp4Inputs",
    "MegaMoEHopperMxfp4SymmBuffer",
    "TransformedMxfp4Weights",
    "get_symm_buffer_for_hopper_mxfp4_mega_moe",
    "hopper_mxfp4_mega_launch_thunk",
    "hopper_mxfp4_mega_moe",
]
