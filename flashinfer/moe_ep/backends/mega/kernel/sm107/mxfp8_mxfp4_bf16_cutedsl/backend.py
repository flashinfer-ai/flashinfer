"""Rubin MegaMoE with MXFP4 weights and MXFP8 E4M3 activations."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..mxfp4_mxfp4_bf16_cutedsl.config import (
        Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
    )

from ......core.kernel.registry import register_mega_kernel
from ......shims.cutedsl_provider import provider_from_kernel_name
from ..mxfp8_mxfp8_bf16_cutedsl.backend import Sm107Mxfp8BlockScaledMegaKernelBackend
from ..shared_expert import (
    prepare_shared_weights,
    validate_shared_weights,
)
from .config import (
    _MANUAL_LAUNCH_DEFAULTS,
    Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
)
from .weights import preprocess_mega_weights, validate_transformed_mega_weights


@register_mega_kernel("sm107_mxfp8_mxfp4_bf16_cutedsl")
class Sm107Mxfp8Mxfp4MegaKernelBackend(Sm107Mxfp8BlockScaledMegaKernelBackend):
    """Reuse MXFP8 staging and communication with packed FP4 expert weights."""

    def __init__(
        self,
        config: Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig
        | Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
    ) -> None:
        super().__init__(config)

    @classmethod
    def kernel_name(cls) -> str:
        return "sm107_mxfp8_mxfp4_bf16_cutedsl"

    def _knob_overrides(self, fleet_params):
        config = self._kernel_config
        overrides = super()._knob_overrides(fleet_params)
        if not isinstance(config, Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig) or (
            config.kernel_variant == "genphase"
            and provider_from_kernel_name(config.kernel_name) == "cutedsl_internal"
        ):
            return overrides

        manual_defaults = {
            name: value
            for name, value in _MANUAL_LAUNCH_DEFAULTS.items()
            if getattr(config, name) is None
        }
        if (
            config.knobs is None
            and config.kernel_variant == "inference"
            and self.ep_world_size > 1
            and config.activation == "swiglu"
            and config.combine_dtype == "bf16"
            and not config.batch_invariant
            and not config.combine_dedup
            and not config.in_kernel_fc2_reduce
            and config.epilogue_warpgroups == 1
            and config.token_back_mode == "epi_warps"
            and config.token_in_flag_batch == 1
            and config.max_sm_count is None
            and config.mma_tiler_mnk is None
            and config.cluster_shape_mn is None
            and config.fallback_cluster_shape_mn is None
            and config.fc2_tma_stages is None
            and manual_defaults == _MANUAL_LAUNCH_DEFAULTS
        ):
            from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import default_knobs

            return default_knobs(
                fleet_params.max_tokens_per_rank,
                quant_kind=config.kind,
                kernel_variant=config.kernel_variant,
                combine_dtype=config.combine_dtype,
            )
        return manual_defaults | overrides

    def preprocess_weights(self, weights, fleet_params):
        routed = preprocess_mega_weights(
            weights,
            intermediate_size=self._kernel_config.intermediate_size,
            hidden_size=fleet_params.token_hidden_size,
        )
        return prepare_shared_weights(
            self._kernel_config, weights, routed, fleet_params
        )

    def validate_transformed_weights(
        self, transformed_weights, bootstrap, fleet_params
    ):
        transformed_weights = validate_shared_weights(
            self._kernel_config, transformed_weights, fleet_params
        )
        validate_transformed_mega_weights(
            transformed_weights,
            intermediate_size=self._kernel_config.intermediate_size,
            hidden_size=fleet_params.token_hidden_size,
            world_size=self.ep_world_size,
            num_experts=fleet_params.num_experts,
        )
