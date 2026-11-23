"""CuTeDSL MXFP8 mega-MoE kernel config."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Optional

from flashinfer.moe_ep.config import FinalizeMode, validate_finalize_mode

if TYPE_CHECKING:
    import torch


@dataclass
class Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig:
    """MXFP8 expert configuration for the sources-backed Blackwell kernels.

    ``intermediate_size`` is the post-SwiGLU width, matching NVFP4 and SGLang.
    The MXFP8 kernel's full FC1 gate+up width is derived internally as
    ``2 * intermediate_size``.

    Expert weights must be MXFP8 at kernel launch; supply bf16 ``MoEWeightPack``
    and enable ``MegaConfig.preprocess_weights`` (default), or pass pre-quantized
    fp8 weights with ``w13_scale`` / ``w2_scale``.

    ``kernel_variant="genphase"`` opts into the Blackwell decoding pipeline.
    It supports E4M3, E5M2 and ``kind="mxfp4_mxfp8"`` (packed MXFP4 weights
    with E4M3 activations). The latter requires 128-aligned intermediate size.
    Its ``knobs="cache"`` selects a compatible cached profile or a host heuristic;
    dictionaries and explicit tile/cluster/schedule fields constrain selection.
    GenPhase and standard inference use ``knobs="auto"``
    with ``autotune_v2()`` for collective warmup before graph capture.
    Set ``kernel_variant="auto", knobs="auto"`` to compare their complete
    forwards during warmup. Both variants support independent handles through
    ``create_workspace()``.

    ``kernel_name="sm100_mxfp8_mxfp8_bf16_cutedsl"`` selects the standard
    provider export for E4M3 or E5M2. ``kernel_variant="genphase"`` selects
    decoding, including mixed MXFP4/MXFP8. With ``kernel_variant="inference"``,
    use default, fixed or automatic ``knobs``. Activation controls and
    late routing weights are available through this selector.
    """

    intermediate_size: int
    top_k: int
    kernel_name: str = "sm100_mxfp8_mxfp8_bf16_cutedsl"
    batch_invariant: bool = field(default=False, kw_only=True)
    combine_dtype: Literal["bf16", "nvfp4", "mxfp8"] = field(
        default="bf16", kw_only=True
    )
    kind: Literal["mxfp8_e4m3", "mxfp8_e5m2", "mxfp4_mxfp8"] = "mxfp8_e4m3"
    gate_up_clamp: float | None = None
    activation_clamp: float | None = None
    fast_math: bool = True
    # Enables in_kernel_fc2_reduce, autotune may still disable this if it is faster
    enable_in_kernel_fc2_reduce: bool = False
    # NONE exposes per-route outputs through forward_unfinalized().
    finalize_mode: FinalizeMode = field(default=FinalizeMode.AUTO, kw_only=True)
    # Caller-owned CUDA int32 (1,) live-token count the PERSISTENT finalize kernel
    # reads; the workspace borrows it and never writes it. Update before every
    # forward.
    num_valid_tokens_tensor: Optional["torch.Tensor"] = field(
        default=None, kw_only=True
    )
    # None uses configured fields and built-in defaults without cache lookup.
    # "cache" uses compatible offline tuning, then heuristics; dictionaries
    # constrain native knobs. "auto" searches within autotune_v2().
    knobs: dict | str | None = None
    # Select standard inference or the GenPhase decoding pipeline.
    kernel_variant: Literal["inference", "genphase", "auto"] = "inference"
    # GenPhase only: None uses geometry-based defaults for this field.
    # Explicit fields constrain the heuristic and automatic candidate sweep.
    mma_tiler_mnk: tuple[int, int, int] | None = None
    cluster_shape_mn: tuple[int, int] | None = None
    # GenPhase only: None uses the geometry-based scheduling heuristic. An explicit
    # ("grouped", None) preserves the kernel's original launch-cluster hint;
    # ("grouped", positive_int) overrides it for offline tuning.
    schedule_policy: tuple[str, int | None] | None = None

    activation: Literal["swiglu", "situ"] = field(default="swiglu", kw_only=True)
    situ_beta: float | None = field(default=None, kw_only=True)
    situ_linear_beta: float | None = field(default=None, kw_only=True)
    swiglu_alpha: float | None = field(default=None, kw_only=True)
    swiglu_beta: float | None = field(default=None, kw_only=True)
    apply_routing_weights_before_fc2: bool = field(default=True, kw_only=True)
    # Per-(token, top_k) bf16 FC1 LoRA delta (Mn-bias) + bf16 post-SwiGLU activation snapshot.
    enable_fc1_lora_delta: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if self.combine_dtype not in ("bf16", "nvfp4", "mxfp8"):
            raise ValueError("unsupported combine_dtype")
        if self.combine_dtype != "bf16" and self.kernel_variant == "genphase":
            raise ValueError(
                "quantized combine requires the standard inference provider"
            )
        if type(self.batch_invariant) is not bool:
            raise ValueError("batch_invariant must be a bool")
        if type(self.enable_fc1_lora_delta) is not bool:
            raise ValueError("enable_fc1_lora_delta must be a bool")
        if self.enable_fc1_lora_delta:
            if self.kernel_variant != "inference":
                raise ValueError(
                    "enable_fc1_lora_delta requires kernel_variant='inference'."
                )
            if self.batch_invariant:
                raise ValueError(
                    "enable_fc1_lora_delta is not supported with batch_invariant=True."
                )
            if self.finalize_mode is FinalizeMode.NONE:
                raise ValueError(
                    "enable_fc1_lora_delta is not supported with finalize_mode=NONE."
                )
        if self.batch_invariant:
            from ..common.block_scaled_batch_invariant import (
                validate_block_scaled_batch_invariant,
            )

            if self.kind not in ("mxfp8_e4m3", "mxfp8_e5m2", "mxfp4_mxfp8"):
                raise ValueError("unsupported batch_invariant MX quantization kind")
            if self.kernel_name not in (
                "sm100_mxfp8_mxfp4_bf16_cutedsl",
                "sm100_mxfp8_mxfp8_bf16_cutedsl",
            ):
                raise ValueError(
                    "batch_invariant only supports the specified block-scaled backends"
                )
            if (
                self.kind in ("mxfp8_e4m3", "mxfp8_e5m2")
                and self.kernel_name == "sm100_mxfp8_mxfp4_bf16_cutedsl"
            ):
                raise ValueError(
                    "batch_invariant W8A8 requires the MXFP8-weight backend"
                )
            validate_block_scaled_batch_invariant(self, arch="sm_100")
        if (
            self.kind == "mxfp4_mxfp8"
            and self.kernel_variant != "genphase"
            and self.kernel_name
            not in (
                "sm100_mxfp8_mxfp8_bf16_cutedsl",
                "sm100_mxfp8_mxfp4_bf16_cutedsl",
            )
        ):
            raise ValueError(
                "MXFP4/MXFP8 requires GenPhase or the standard provider export."
            )
        if (self.swiglu_alpha is None) != (self.swiglu_beta is None):
            raise ValueError("swiglu_alpha and swiglu_beta must be set together.")
        if self.swiglu_alpha is not None and self.swiglu_beta is not None:
            if not all(math.isfinite(x) for x in (self.swiglu_alpha, self.swiglu_beta)):
                raise ValueError("SwiGLU constants must be finite.")
        if self.activation not in ("swiglu", "situ"):
            raise ValueError("activation must be 'swiglu' or 'situ'.")
        if self.activation == "situ":
            if self.swiglu_alpha is not None:
                raise ValueError("SwiGLU constants are not supported with SiTU.")
            if (
                self.situ_beta is None
                or not math.isfinite(self.situ_beta)
                or self.situ_beta <= 0
            ):
                raise ValueError("SiTU requires a positive, finite situ_beta.")
            if self.situ_linear_beta is not None and (
                not math.isfinite(self.situ_linear_beta) or self.situ_linear_beta <= 0
            ):
                raise ValueError(
                    "situ_linear_beta must be positive and finite when set."
                )
            if not self.batch_invariant and (
                self.gate_up_clamp is not None or self.activation_clamp is not None
            ):
                raise ValueError("Activation clamps are not supported with SiTU.")
        elif self.situ_beta is not None or self.situ_linear_beta is not None:
            raise ValueError("SiTU parameters require activation='situ'.")
        validate_finalize_mode(
            self.finalize_mode,
            (
                FinalizeMode.AUTO,
                FinalizeMode.DEFAULT,
                FinalizeMode.PERSISTENT,
                FinalizeMode.NONE,
            ),
            self.num_valid_tokens_tensor,
        )
        if self.finalize_mode is FinalizeMode.NONE:
            if self.enable_in_kernel_fc2_reduce:
                raise ValueError(
                    "finalize_mode=NONE requires enable_in_kernel_fc2_reduce=False."
                )
            if self.knobs == "auto" and self.kernel_name not in (
                "sm100_mxfp8_mxfp8_bf16_cutedsl",
                "sm100_mxfp8_mxfp4_bf16_cutedsl",
            ):
                raise ValueError(
                    "finalize_mode=NONE requires fixed/offline-tuned knobs."
                )

    @property
    def resolved_finalize_mode(self) -> FinalizeMode:
        if self.finalize_mode is FinalizeMode.AUTO:
            return (
                FinalizeMode.DEFAULT
                if self.num_valid_tokens_tensor is None
                else FinalizeMode.PERSISTENT
            )
        return self.finalize_mode
