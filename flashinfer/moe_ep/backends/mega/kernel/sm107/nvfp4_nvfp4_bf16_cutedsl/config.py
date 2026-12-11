"""User-facing config for the SM107 (Rubin) nvfp4 block-scaled mega kernel."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Optional, Tuple

from flashinfer.moe_ep._compat import deprecated_aliases
from ..shared_expert import Sm107SharedExpertConfig, validate_feature_config

if TYPE_CHECKING:
    import torch

_MANUAL_LAUNCH_DEFAULTS = {
    "schedule_policy": ("grouped", None),
    "work_id_mode": "grid_stride",
    "fc2_use_bulk": False,
    "epi_flag_batches": (4, 2),
}


@deprecated_aliases(apply_topk_in_fc1="apply_routing_weights_before_fc2")
@dataclass
class Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig:
    """Configure Rubin inference with NVFP4 activations and weights.

    The kernel fuses dispatch, FC1, activation, FC2, and combine with BF16 output.
    It uses E4M3 scales per 16 values and 16-row gate/up stripes. SwiGLU is the default;
    SiTU requires both positive, finite beta parameters.

    input_norm_const controls BF16 input staging. Per-expert alpha tensors
    correct GEMM accumulators; fc1_norm_const scales intermediate quantization.

    Distributed SwiGLU inference with BF16 or quantized combine uses a
    capacity-based schedule when launch controls are omitted, with separate
    or in-kernel top-k reduction as configured. An explicit schedule, work
    assignment, bulk FC2 setting, epilogue flags, or fixed knob dictionary
    keeps the manual defaults for the remaining controls.
    """

    intermediate_size: int  # width after activation; FC1 N is 2*intermediate_size
    top_k: int
    kernel_name: str = "sm107_nvfp4_nvfp4_bf16_cutedsl"
    batch_invariant: bool = field(default=False, kw_only=True)
    gate_up_clamp: Optional[float] = None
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
    mma_tiler_mnk: Optional[Tuple[int, int, int]] = None  # None -> (256, 128, 256)
    cluster_shape_mn: Optional[Tuple[int, int]] = None  # None -> (2, 1)
    # Mixed-CGA launch: fill leftover SMs with smaller fallback clusters
    # (e.g. preferred (4, 1) + fallback (2, 1)). None keeps manual launches uniform.
    fallback_cluster_shape_mn: Optional[Tuple[int, int]] = None
    # None uses the configured fields and their defaults; a dict overrides KNOB_KEYS.
    # "cache" uses an offline winner or heuristic; "auto" also permits a
    # search during an enabled FlashInfer autotune warmup, before capture.
    knobs: dict | str | None = None
    max_sm_count: Optional[int] = None
    activation: Literal["swiglu", "situ"] = "swiglu"
    situ_beta: Optional[float] = None
    situ_linear_beta: Optional[float] = None
    swiglu_alpha: Optional[float] = field(default=None, kw_only=True)
    swiglu_beta: Optional[float] = field(default=None, kw_only=True)
    input_norm_const: float = 1.0
    fc1_alpha: Optional["torch.Tensor"] = None
    fc2_alpha: Optional["torch.Tensor"] = None
    fc1_norm_const: Optional["torch.Tensor"] = None
    # "auto" compares eligible variants with knobs="auto" during warmup.
    # GenPhase requires cluster (4, 1), fc2_use_bulk=True, and <=1024 tokens/rank.
    kernel_variant: Literal["inference", "genphase", "auto"] = "inference"
    # Quantizes the FC2 return payload; the operator still returns BF16.
    combine_dtype: Literal["bf16", "nvfp4", "mxfp8"] = "bf16"
    use_tanh_sigmoid: bool = False
    epilogue_warpgroups: int = 1
    shared_expert: Sm107SharedExpertConfig | None = None
    combine_dedup: bool = False
    # Split the GenPhase work between the GPU's two dies (two locality domains,
    # each die reading its own memory at about twice the bandwidth of the
    # other's). "on" halves every expert's weight rows between the dies' memory
    # (die-major) and each die's clusters claim their own half first;
    # "expert_half" homes the first and the second half of the local experts on
    # one die each (weights in the standard layout). The backend places the
    # weights when it prepares them (from standard-layout weights, one copy),
    # and the layer runs GenPhase's decode schedule, the only schedule of these
    # forms: kernel_variant "genphase", no shared expert, not batch invariant.
    # Placed weights slow the die-blind schedules (they read each tile from one
    # die's memory), so the option suits layers that run GenPhase only. Weights
    # this backend already placed for the mode, in its layout (another layer's
    # get_transformed_weights()), are used as they are; workspace tuning
    # searches GenPhase only. Both forms launch more CTAs than the larger die
    # has SMs, so an SM budget (max_sm_count) must leave that many (the kernel
    # refuses a smaller one). "on" needs a resident cluster on each die: it
    # refuses a stream that cannot use every SM (a green context, an MPS share)
    # or whose SM count the driver cannot report; concurrent work holding one
    # die's SMs delays its launch until that work ends. Each rank's first eager
    # launch on a stream is a collective check of that stream (ranks take up
    # their launch streams in the same order); under capture the check is the
    # rank's own.
    # The placed weights are driver memory (flashinfer.locality_domain):
    # MoEEpMegaLayer.destroy() returns the layer's own copy (with no CUDA graph
    # capture underway on the device, on any stream). Memory that other
    # references kept alive (aliases from get_transformed_weights()) returns at
    # the next placement on the device, or with
    # flashinfer.locality_domain.release_deferred(device), called after those
    # references are dropped and the CUDA graphs reading them have retired (not
    # from a finalizer).
    die_aware: Literal["off", "on", "expert_half"] = "off"

    def __post_init__(self) -> None:
        validate_feature_config(self)
        if self.die_aware not in ("off", "on", "expert_half"):
            raise ValueError(f"unknown die_aware {self.die_aware!r}")
        if self.die_aware != "off" and (
            self.kernel_variant != "genphase"
            or self.shared_expert is not None
            or self.batch_invariant
        ):
            raise ValueError(
                "die_aware requires kernel_variant='genphase', no shared expert "
                "and batch_invariant=False"
            )
        if not self.batch_invariant and (
            self.swiglu_alpha is not None or self.swiglu_beta is not None
        ):
            raise ValueError(
                "custom Rubin activation constants require batch_invariant=True"
            )
        if type(self.batch_invariant) is not bool:
            raise ValueError("batch_invariant must be a bool.")
        if self.batch_invariant:
            for name, value in _MANUAL_LAUNCH_DEFAULTS.items():
                if getattr(self, name) is None:
                    setattr(self, name, value)
            from ...sm100.common.nvfp4_batch_invariant import (
                validate_nvfp4_batch_invariant,
            )

            if self.kernel_name != "sm107_nvfp4_nvfp4_bf16_cutedsl":
                raise ValueError(
                    "batch_invariant requires the specified SM107 NVFP4 backend"
                )
            validate_nvfp4_batch_invariant(self, arch="sm_107")
