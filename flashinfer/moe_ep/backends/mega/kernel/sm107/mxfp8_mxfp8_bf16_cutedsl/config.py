"""User-facing config for the SM107 (Rubin) mxfp8 block-scaled mega kernel."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple

from flashinfer.moe_ep._compat import deprecated_aliases

from ..shared_expert import Sm107SharedExpertConfig, validate_feature_config

Sm107Mxfp8Kind = Literal["mxfp8_e4m3", "mxfp8_e5m2"]

_MANUAL_LAUNCH_DEFAULTS = {
    "schedule_policy": ("grouped", None),
    "work_id_mode": "grid_stride",
    "fc2_use_bulk": False,
    "epi_flag_batches": (4, 2),
}


@deprecated_aliases(apply_topk_in_fc1="apply_routing_weights_before_fc2")
@dataclass
class Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig:
    """Configure Rubin inference with MXFP8 E4M3/E5M2 activations and weights.

    The kernel fuses dispatch, FC1, activation, FC2, and combine with BF16 output.
    It uses E8M0 scales per 32 values and 16-row gate/up stripes. SwiGLU is the default;
    SiTU requires both positive, finite beta parameters. 'clamped_relu2' is
    nongated: ``(16*tanh(relu(x)/16))**2`` using hardware tanh. It requires
    MXFP8 E4M3 GenPhase and FC1 weights [E, I, H], with no gate/up interleave.
    Inputs must be finite; hardware fmax maps NaN FC1 values to zero.

    Distributed SwiGLU inference with BF16 or quantized combine uses a
    capacity-based schedule when launch controls are omitted, with separate
    or in-kernel top-k reduction as configured. An explicit schedule, work
    assignment, bulk FC2 setting, epilogue flags, or fixed knob dictionary
    keeps the manual defaults for the remaining controls.
    """

    intermediate_size: int  # FC1 N is I for clamped_relu2, otherwise 2*I
    top_k: int
    kernel_name: str = "sm107_mxfp8_mxfp8_bf16_cutedsl"
    kind: Sm107Mxfp8Kind = "mxfp8_e4m3"
    batch_invariant: bool = field(default=False, kw_only=True)
    gate_up_clamp: Optional[float] = None
    activation_clamp: Optional[float] = None  # deprecated alias of gate_up_clamp
    fast_math: bool = True  # accepted for mega API parity; no kernel toggle
    in_kernel_fc2_reduce: bool = False
    token_back_mode: Literal[
        "epi_warps", "standalone_warps", "reuse_dispatch_warps"
    ] = "epi_warps"
    apply_routing_weights_before_fc2: bool = True
    schedule_policy: Optional[Tuple[str, Optional[int]]] = None
    work_id_mode: Optional[Literal["grid_stride", "atomic_counter"]] = None
    fc2_use_bulk: Optional[bool] = None
    fc2_tma_stages: Optional[int] = None
    epi_flag_batches: Optional[Tuple[int, int]] = None
    token_in_flag_batch: int = 1
    mma_tiler_mnk: Optional[Tuple[int, int, int]] = None  # None -> (256, 128, 128)
    cluster_shape_mn: Optional[Tuple[int, int]] = None  # None -> (2, 1)
    # Mixed-CGA launch: fill leftover SMs with smaller fallback clusters
    # (e.g. preferred (4, 1) + fallback (2, 1)). None keeps manual launches uniform.
    fallback_cluster_shape_mn: Optional[Tuple[int, int]] = None
    # None uses the configured fields and their defaults; a dict overrides KNOB_KEYS.
    # "cache" uses an offline winner or heuristic; "auto" also permits a
    # search during an enabled FlashInfer autotune warmup, before capture.
    knobs: dict | str | None = None
    max_sm_count: Optional[int] = None
    activation: Literal["swiglu", "situ", "clamped_relu2"] = "swiglu"
    situ_beta: Optional[float] = None
    situ_linear_beta: Optional[float] = None
    swiglu_alpha: Optional[float] = field(default=None, kw_only=True)
    swiglu_beta: Optional[float] = field(default=None, kw_only=True)
    # "auto" compares eligible variants with knobs="auto" during warmup.
    # GenPhase requires cluster (4, 1), fc2_use_bulk=True, and <=1024 tokens/rank.
    kernel_variant: Literal["inference", "genphase", "auto"] = "inference"
    # Quantizes the FC2 return payload; the operator still returns BF16.
    combine_dtype: Literal["bf16", "nvfp4", "mxfp8"] = "bf16"
    use_tanh_sigmoid: bool = False
    epilogue_warpgroups: int = 1
    shared_expert: Sm107SharedExpertConfig | None = None
    combine_dedup: bool = False

    def __post_init__(self):
        validate_feature_config(self)
        if self.batch_invariant:
            for name, value in _MANUAL_LAUNCH_DEFAULTS.items():
                if getattr(self, name) is None:
                    setattr(self, name, value)
        if not self.batch_invariant and (
            self.swiglu_alpha is not None or self.swiglu_beta is not None
        ):
            raise ValueError(
                "custom Rubin activation constants require batch_invariant=True"
            )
        from ...sm100.common.mxfp8_batch_invariant import validate_mxfp8_batch_invariant

        if (
            self.batch_invariant
            and self.kernel_name != "sm107_mxfp8_mxfp8_bf16_cutedsl"
        ):
            raise ValueError("batch_invariant requires the SM107 MXFP8 backend")
        validate_mxfp8_batch_invariant(self, arch="sm_107")
