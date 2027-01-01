"""CuTeDSL BF16 MegaMoE kernel configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from flashinfer.moe_ep._compat import legacy_finalize
from flashinfer.moe_ep.config import FinalizeMode, validate_finalize_mode

from ..common.bf16_config import Sm100_Bf16_Cutedsl_MegaMoeConfigBase


@legacy_finalize
@dataclass
class Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig(Sm100_Bf16_Cutedsl_MegaMoeConfigBase):
    """Parameters for the SM100 BF16 CuTeDSL MegaMoE kernel.

    ``batch_invariant=True`` uses the cuDNN MoeEp BF16 forward. The caller
    supplies routing IDs and weights. Computing them lies outside this guarantee.
    Single-projection experts use one FC1 matrix per expert, apply routing
    weights before FC2 and can retain the FP32 final sum. Only
    ``clamped_relu2`` takes a positive ``tanh_clamp_scale``.
    """

    kernel_name: str = "sm100_bf16_bf16_bf16_cutedsl"
    # NONE makes MoEEpMegaLayer.forward return per-route outputs.
    finalize_mode: FinalizeMode = FinalizeMode.AUTO
    # False weights the rounded BF16 FC2 rows in the FP32 top-k finalizer.
    apply_routing_weights_before_fc2: bool = True
    batch_invariant: bool = field(default=False, kw_only=True)
    activation: Literal["swiglu", "identity", "relu2", "clamped_relu2"] = field(
        default="swiglu", kw_only=True
    )
    tanh_clamp_scale: float | None = field(default=None, kw_only=True)
    output_dtype: Literal["bf16", "fp32"] = field(default="bf16", kw_only=True)
    swiglu_alpha: float | None = field(default=None, kw_only=True)
    swiglu_beta: float | None = field(default=None, kw_only=True)
    situ_beta: float | None = field(default=None, kw_only=True)
    situ_linear_beta: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.batch_invariant is not False:
            from ...cudnn_config import cudnn_contract

            cudnn_contract(self)
            return
        if self.tanh_clamp_scale is not None or self.output_dtype != "bf16":
            raise ValueError(
                "tanh_clamp_scale and FP32 output require batch_invariant=True"
            )
        if (
            self.activation != "swiglu"
            or self.swiglu_alpha is not None
            or self.swiglu_beta is not None
            or self.situ_beta is not None
            or self.situ_linear_beta is not None
        ):
            raise ValueError("BF16 MegaMoE requires standard SwiGLU")
        validate_finalize_mode(
            self.finalize_mode,
            (FinalizeMode.AUTO, FinalizeMode.DEFAULT, FinalizeMode.NONE),
        )
        if self.finalize_mode is FinalizeMode.NONE:
            if self.enable_in_kernel_fc2_reduce:
                raise ValueError(
                    "finalize_mode=NONE requires enable_in_kernel_fc2_reduce=False."
                )
            if self.knobs == "auto":
                raise ValueError(
                    "finalize_mode=NONE requires fixed/offline-tuned knobs."
                )
