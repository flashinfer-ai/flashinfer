"""SM90 FP8-activation / MXFP4-weight pull-style MegaMoE config.

This config describes the fixed numerical contract of the production Hopper
Humming path. Keeping the format invariants here prevents an ordinary FP8
tactic from being selected as a silent fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, ClassVar

from flashinfer.moe_ep.config import FinalizeMode, validate_finalize_mode
from flashinfer.moe_ep.sm90_routing import (
    SM90_ROUTING_PROFILE_BLOCK_PERMUTATION,
    normalize_sm90_routing_profile,
)

from .weights import MXFP4_FC1_ACTIVATIONS, RELU2_FC2_ACT_SCALE_K


@dataclass
class Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig:
    """Configuration for packed E2M1 MXFP4 weights and E4M3 activations.

    ``intermediate_size`` is the post-SwiGLU width; canonical FC1 weights have
    ``2 * intermediate_size`` rows (gate followed by up).  Humming's exponent
    range, fold, and epilogue compensation are part of the weight ABI rather
    than tunable kernel tactics.
    """

    intermediate_size: int
    top_k: int
    kernel_name: str = "sm90_fp8_mxfp4_bf16_pull_cutedsl"

    # Fixed numerical/format contract.  Literal annotations document it and
    # __post_init__ enforces it at runtime (dataclasses do not enforce Literal).
    kind: Literal["fp8_e4m3"] = "fp8_e4m3"
    fp8_scale_mode: Literal["mxfp4_hybrid"] = "mxfp4_hybrid"
    fp8_accum_mode: Literal["1xacc"] = "1xacc"
    humming_max_range: Literal[11] = 11
    preprocess_expert_chunk_size: int = 4

    # None means cache lookup then heuristic; "auto" runs the bounded
    # collective union; a dict is a complete fused frontend tactic.
    knobs: dict | str | None = None
    swap_ab: bool | None = None
    pingpong: bool | None = None
    mma_tiler_mnk: tuple[int, int, int] | None = None
    cluster_shape_mnk: tuple[int, int, int] | None = None
    # ``None`` means the cache/heuristic owns this axis. Supplying any one of
    # these six execution axes selects the shim's cache-free manual defaults;
    # this preserves the distinction between an omitted selector and an
    # explicit value equal to the manual default.
    load_balance_mode: Literal["static", "atomic_counter"] | None = None
    # Canonical MXFP4 tuning/benchmark contract. Callers may pass None
    # explicitly to disable it or fall back to the legacy activation alias.
    gate_up_clamp: float | None = 10.0
    activation_clamp: float | None = None
    fast_math: bool = True
    enable_in_kernel_fc2_reduce: Literal[False] = False
    # Build megakernel + a separate reduce tail that can add the caller's
    # ``forward(output_addend=...)`` tensor (MXFP4).
    enable_output_addend: bool = field(default=False, kw_only=True)
    token_back_mode: (
        Literal["epi_warps", "standalone_warps", "reuse_dispatch_warps"] | None
    ) = None
    # Latest PR4688 communication/warp-layout knobs. The production MXFP4
    # profile keeps BF16 combine; grouped/quantized combine remains outside
    # this correctness contract.
    dedup_dispatch: bool | None = None
    grouped_token_back: Literal[False] = False
    combine_format: Literal["bf16"] = "bf16"
    active_dispatch_warps: int | None = None
    fc1_store_offload: bool | None = None
    fc1_early_done_publish: bool | None = None
    fold_producer_warps: bool | None = None
    # One dispatch pull slot per active warp instead of four (frees shared
    # memory for AB stages when active_dispatch_warps < 4). A tactic field:
    # None follows the selected tactic, an explicit bool overrides a cached or
    # default tactic (knobs="auto" measures each candidate's own buffer).
    compact_pull_buffer: bool | None = None
    routing_profile: str = field(
        default=SM90_ROUTING_PROFILE_BLOCK_PERMUTATION,
        kw_only=True,
    )
    # FC1-output channels per FC2-activation scale: 128 forms one scale per
    # M256 task tile and promotes FC2 once per K128, so only M256 cooperative
    # tactics apply (knobs="auto" tunes those, under their own cache
    # identity); 64 admits every tactic.  None picks 128 for 384 experts /
    # top-6 and 64 otherwise (default_fp4_fc2_act_scale_k).  Not a tactic
    # field.
    fc2_act_scale_k: int | None = field(default=None, kw_only=True)
    # "relu2": non-gated relu(x)^2 with intermediate_size FC1 rows.
    activation: Literal["swiglu", "relu2"] = field(default="swiglu", kw_only=True)
    # False: the top-k reduction (or the caller) applies the routing weights.
    apply_routing_weights_before_fc2: bool = field(default=True, kw_only=True)
    # NONE: forward_unfinalized returns per-route FC2 rows, unreduced.
    finalize_mode: FinalizeMode = field(default=FinalizeMode.AUTO, kw_only=True)

    _weight_format: ClassVar[str] = "MXFP4"
    _kind_contract: ClassVar[str] = "MXFP4 x FP8 Humming"
    # Only the MXFP4 kernel implements ReLU^2 and the unreduced output.
    _supports_relu2_and_unfinalized: ClassVar[bool] = True

    def _validate_weight_format(self) -> None:
        if self.humming_max_range != 11:
            raise ValueError(
                "the production Humming ABI fixes humming_max_range=11; "
                f"got {self.humming_max_range}"
            )

    def _validate_active_dispatch_warps(self) -> None:
        if self.active_dispatch_warps is not None and (
            isinstance(self.active_dispatch_warps, bool)
            or self.active_dispatch_warps not in (1, 2, 4)
        ):
            raise ValueError("active_dispatch_warps must be 1, 2, or 4")

    def __post_init__(self) -> None:
        self.routing_profile = normalize_sm90_routing_profile(self.routing_profile)
        if self.intermediate_size <= 0:
            raise ValueError(
                f"intermediate_size must be positive, got {self.intermediate_size}"
            )
        if self.top_k <= 0:
            raise ValueError(f"top_k must be positive, got {self.top_k}")
        if self.kind != "fp8_e4m3":
            raise ValueError(
                f"SM90 {self._kind_contract} requires kind='fp8_e4m3'; got {self.kind!r}"
            )
        if self.fp8_scale_mode != "mxfp4_hybrid":
            raise ValueError(
                f"SM90 {self._weight_format} x FP8 requires fp8_scale_mode='mxfp4_hybrid'; "
                f"got {self.fp8_scale_mode!r}"
            )
        if self.fp8_accum_mode != "1xacc":
            raise ValueError(
                f"SM90 {self._weight_format} x FP8 currently requires fp8_accum_mode='1xacc'; "
                f"got {self.fp8_accum_mode!r}"
            )
        self._validate_weight_format()
        if self.preprocess_expert_chunk_size <= 0:
            raise ValueError(
                "preprocess_expert_chunk_size must be positive, got "
                f"{self.preprocess_expert_chunk_size}"
            )
        for field_name in ("swap_ab", "pingpong"):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{field_name} must be a bool when set")
        if self.swap_ab is False:
            raise ValueError(
                f"SM90 {self._weight_format} x FP8 supports only the swap-AB kernel"
            )
        if not isinstance(self.enable_in_kernel_fc2_reduce, bool):
            raise ValueError("enable_in_kernel_fc2_reduce must be a bool")
        if not isinstance(self.enable_output_addend, bool):
            raise ValueError("enable_output_addend must be a bool")
        if self.enable_output_addend and self._weight_format != "MXFP4":
            raise ValueError("enable_output_addend is supported for MXFP4 only")
        if self.enable_in_kernel_fc2_reduce:
            raise ValueError(
                f"SM90 {self._weight_format} x FP8 currently requires standalone top-k reduce"
            )
        if self.load_balance_mode is not None and self.load_balance_mode not in (
            "static",
            "atomic_counter",
        ):
            raise ValueError(
                "load_balance_mode must be 'static' or 'atomic_counter', got "
                f"{self.load_balance_mode!r}"
            )
        for field_name in (
            "dedup_dispatch",
            "fc1_store_offload",
            "fc1_early_done_publish",
            "fold_producer_warps",
        ):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{field_name} must be a bool when set")
        if not isinstance(self.grouped_token_back, bool):
            raise ValueError("grouped_token_back must be a bool")
        if self.compact_pull_buffer is not None and not isinstance(
            self.compact_pull_buffer, bool
        ):
            raise ValueError("compact_pull_buffer must be a bool when set")
        if self.grouped_token_back:
            raise ValueError(
                f"the production {self._weight_format} BF16-combine profile does not support "
                "grouped_token_back"
            )
        if self.combine_format != "bf16":
            raise ValueError(
                f"the production {self._weight_format} profile requires combine_format='bf16'"
            )
        self._validate_active_dispatch_warps()
        if (
            self.fold_producer_warps is True
            and self.active_dispatch_warps is not None
            and self.active_dispatch_warps != 1
        ):
            raise ValueError(
                "fold_producer_warps=True requires active_dispatch_warps=1"
            )
        if self.knobs is not None and not (
            isinstance(self.knobs, dict) or self.knobs == "auto"
        ):
            raise ValueError(
                f"knobs must be None, a dict, or 'auto'; got {self.knobs!r}"
            )
        manual_fused_selector = any(
            value is not None
            for value in (
                self.swap_ab,
                self.pingpong,
                self.mma_tiler_mnk,
                self.cluster_shape_mnk,
                self.load_balance_mode,
                self.dedup_dispatch,
                self.active_dispatch_warps,
                self.fc1_store_offload,
                self.fc1_early_done_publish,
                self.fold_producer_warps,
            )
        )
        if self.knobs is not None and manual_fused_selector:
            raise ValueError(
                "knobs= is mutually exclusive with explicit fused geometry or "
                "execution axes"
            )
        if self.fc2_act_scale_k is not None and (
            type(self.fc2_act_scale_k) is not int
            or self.fc2_act_scale_k not in (64, 128)
        ):
            raise ValueError(
                f"fc2_act_scale_k must be 64 or 128; got {self.fc2_act_scale_k!r}"
            )
        if self.activation not in MXFP4_FC1_ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {MXFP4_FC1_ACTIVATIONS}, "
                f"got {self.activation!r}"
            )
        if not isinstance(self.apply_routing_weights_before_fc2, bool):
            raise ValueError("apply_routing_weights_before_fc2 must be a bool")
        validate_finalize_mode(
            self.finalize_mode,
            (FinalizeMode.AUTO, FinalizeMode.DEFAULT, FinalizeMode.NONE),
        )
        if not self._supports_relu2_and_unfinalized and (
            self.activation != "swiglu"
            or self.finalize_mode is FinalizeMode.NONE
            or not self.apply_routing_weights_before_fc2
        ):
            raise ValueError(
                f"SM90 {self._weight_format} x FP8 supports only "
                "activation='swiglu', apply_routing_weights_before_fc2=True "
                "and a finalized output"
            )
        if self.activation == "relu2":
            if self.fc2_act_scale_k not in (None, RELU2_FC2_ACT_SCALE_K):
                raise ValueError(
                    "activation='relu2' needs fc2_act_scale_k="
                    f"{RELU2_FC2_ACT_SCALE_K}; got {self.fc2_act_scale_k!r}"
                )
            # gate_up_clamp defaults to the SwiGLU contract value; ReLU^2
            # ignores that default but rejects any other clamp.
            default_clamp = type(self).__dataclass_fields__["gate_up_clamp"].default
            if self.activation_clamp is not None or self.gate_up_clamp not in (
                None,
                default_clamp,
            ):
                raise ValueError(
                    "activation='relu2' has no gate/up clamp; leave "
                    "gate_up_clamp and activation_clamp unset"
                )
        if self.finalize_mode is FinalizeMode.NONE and self.knobs == "auto":
            raise ValueError("finalize_mode=NONE requires fixed/offline-tuned knobs.")
        if self.finalize_mode is FinalizeMode.NONE and self.enable_output_addend:
            raise ValueError(
                "finalize_mode=NONE has no top-k reduction to add an output_addend to."
            )


__all__ = ["Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig"]
