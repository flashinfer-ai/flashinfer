"""SM107 MXFP8 MegaMoE backend.

Calls the Rubin package API for fused dispatch, both GEMMs, and combine.
CUDA and CuTe DSL imports are deferred until the backend is used.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch

from ......config import BootstrapConfig, FleetParams
from ......core.kernel.base import MegaKernelBackend
from ......core.kernel.registry import register_mega_kernel
from ......core.runtime import sm107_block_scaled_runtime_requirements
from ......shims.cutedsl_provider import provider_from_kernel_name
from ......core.validation.common import (
    MoEEpConfigError,
    validate_mega_arch_sm107,
    validate_mega_fleet_params,
)
from ......weights import MoEWeightPack
from ..shared_expert import (
    bind_shared_weights,
    prepare_shared_weights,
    stage_shared_inputs,
    validate_shared_inputs,
    validate_shared_weights,
)
from ..validation import (
    validate_eplb_staging,
    validate_routing_values,
    validate_unit_scalars,
)
from .config import (
    _MANUAL_LAUNCH_DEFAULTS,
    Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    Sm107Mxfp8Kind,
)
from .staging import stage_mega_moe_inputs, validate_sm107_forward_inputs
from .weights import (
    TransformedMegaWeights,
    preprocess_mega_weights,
    validate_transformed_mega_weights,
)

if TYPE_CHECKING:
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.block_scaled import (
        Sm107BlockScaledSymmBuffer,
    )

    from ......tensors import EplbRouting, MoEEpTensors
    from ..mxfp4_mxfp4_bf16_cutedsl.config import (
        Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
    )
    from ..mxfp8_mxfp4_bf16_cutedsl.config import (
        Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
    )


def _resolve_gate_up_clamp(
    config: Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
    | Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig
    | Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
) -> float | None:
    if config.gate_up_clamp is not None:
        return config.gate_up_clamp
    return config.activation_clamp


@register_mega_kernel("sm107_mxfp8_mxfp8_bf16_cutedsl")
class Sm107Mxfp8BlockScaledMegaKernelBackend(MegaKernelBackend):
    """Fused Rubin mxfp8 block-scaled inference MoE over the NVLink symmetric heap."""

    # compute(output=None) returns a view into the workspace.
    supports_shared_expert = True
    supports_output_view = True
    supports_auto_workspaces = True
    supports_variant_tuning = True

    def __init__(
        self,
        config: Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
        | Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig
        | Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
    ) -> None:
        super().__init__(config)
        self._kernel_config = config
        self._arithmetic_arch = "sm_107"

    def ep_weight_pack(self, weights):
        from ..automatic import ep_weight_pack

        return ep_weight_pack(self, weights)

    def ep_selected_config(self, workspace):
        from ..automatic import ep_selected_config

        return ep_selected_config(self, workspace)

    def ep_prepare_fixed(self, workspace, weights):
        bind_shared_weights(workspace, weights)
        workspace.prepare(*weights)

    def ep_force_tune(self, workspace, tensors, weights, output):
        from ..automatic import ep_force_tune

        ep_force_tune(self, workspace, tensors, weights, output)

    def ep_tuning_contract(self, fleet_params):
        from ..automatic import ep_tuning_contract

        return ep_tuning_contract(self, fleet_params)

    @classmethod
    def create(cls, config):
        if config.kernel_variant == "auto":
            from ..variant_selection import RubinVariantBackend

            return RubinVariantBackend(config, cls)
        return cls(config)

    def coordinate_workspace_replacement(
        self,
        workspace: Sm107BlockScaledSymmBuffer,
        *,
        num_tokens=None,
        output_mode=None,
    ) -> bool:
        from ..automatic import coordinate_workspace_replacement

        return coordinate_workspace_replacement(self, workspace)

    def get_tuned_knobs(
        self, workspace: Sm107BlockScaledSymmBuffer | None = None
    ) -> dict[str, Any]:
        from ..automatic import get_tuned_knobs

        return get_tuned_knobs(workspace)

    @classmethod
    def kernel_name(cls) -> str:
        return "sm107_mxfp8_mxfp8_bf16_cutedsl"

    def runtime_requirements(self, bootstrap: BootstrapConfig):
        return sm107_block_scaled_runtime_requirements(bootstrap)

    def validate_init(
        self, bootstrap: BootstrapConfig, fleet_params: FleetParams
    ) -> None:
        validate_mega_arch_sm107()
        if getattr(self._kernel_config, "batch_invariant", False):
            from ...sm100.common.block_scaled_batch_invariant import (
                validate_block_scaled_batch_invariant,
            )

            validate_block_scaled_batch_invariant(self._kernel_config, arch="sm_107")
        from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import require_sm107_dsl

        self._ensure_ep_bootstrap(bootstrap)
        self._resolved_config(fleet_params)
        if torch.cuda.is_available():
            require_sm107_dsl()
        validate_mega_fleet_params(
            fleet_params,
            bootstrap.world_size,
            intermediate_size=self._kernel_config.intermediate_size,
            top_k=self._kernel_config.top_k,
            alignment=64,
        )

    def preprocess_weights(
        self, weights: MoEWeightPack, fleet_params: FleetParams
    ) -> TransformedMegaWeights:
        # The MXFP4 subclass overrides both weight methods below.
        routed = preprocess_mega_weights(
            weights,
            intermediate_size=self._kernel_config.intermediate_size,
            hidden_size=fleet_params.token_hidden_size,
            kind=cast(Sm107Mxfp8Kind, self._kernel_config.kind),
            activation=self._kernel_config.activation,
        )
        return prepare_shared_weights(
            self._kernel_config, weights, routed, fleet_params
        )

    def validate_transformed_weights(
        self,
        transformed_weights: TransformedMegaWeights,
        bootstrap: BootstrapConfig,
        fleet_params: FleetParams,
    ) -> None:
        transformed_weights = validate_shared_weights(
            self._kernel_config, transformed_weights, fleet_params
        )
        validate_transformed_mega_weights(
            transformed_weights,
            intermediate_size=self._kernel_config.intermediate_size,
            hidden_size=fleet_params.token_hidden_size,
            kind=cast(Sm107Mxfp8Kind, self._kernel_config.kind),
            activation=self._kernel_config.activation,
            world_size=self.ep_world_size,
            num_experts=fleet_params.num_experts,
        )

    def _resolved_config(self, fleet_params: FleetParams):
        from ..validation import make_workspace_config

        return make_workspace_config(
            self._kernel_config,
            fleet_params,
            rank=self.ep_rank,
            world_size=self.ep_world_size,
            quant_kind=self._kernel_config.kind,
            gate_up_clamp=_resolve_gate_up_clamp(self._kernel_config),
            overrides=self._knob_overrides(fleet_params),
        )

    supports_live_token_tuning = True
    _knob_cache_module = "flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.knob_cache"

    def _tuning_key(self, fleet_params: FleetParams) -> dict:
        k = self._kernel_config
        from ...sm100.common.block_scaled_batch_invariant import (
            block_scaled_batch_invariant_version,
        )

        return dict(
            provider=provider_from_kernel_name(k.kernel_name),
            dtype=k.kind,
            world_size=self.ep_world_size,
            hidden=fleet_params.token_hidden_size,
            intermediate=k.intermediate_size,
            num_experts=fleet_params.num_experts,
            topk=k.top_k,
            max_tokens=fleet_params.max_tokens_per_rank,
            allow_nondeterministic=k.in_kernel_fc2_reduce,
            apply_routing_weights_before_fc2=k.apply_routing_weights_before_fc2,
            activation=k.activation,
            kernel_variant=k.kernel_variant,
            combine_dtype=k.combine_dtype,
            situ_beta=k.situ_beta,
            situ_linear_beta=k.situ_linear_beta,
            swiglu_alpha=getattr(k, "swiglu_alpha", None),
            swiglu_beta=getattr(k, "swiglu_beta", None),
            use_tanh_sigmoid=k.use_tanh_sigmoid,
            epilogue_warpgroups=k.epilogue_warpgroups,
            shared_expert=k.shared_expert,
            combine_dedup=k.combine_dedup,
            gate_up_clamp=_resolve_gate_up_clamp(k),
            batch_invariant=getattr(k, "batch_invariant", False),
            batch_invariant_version=block_scaled_batch_invariant_version(k)
            if getattr(k, "batch_invariant", False)
            else None,
        )

    def batch_invariant_fingerprint(self, fleet_params):
        if not getattr(self._kernel_config, "batch_invariant", False):
            return None
        from ...sm100.common.block_scaled_batch_invariant import (
            block_scaled_batch_invariant_fingerprint,
        )

        return block_scaled_batch_invariant_fingerprint(
            self._resolved_config(fleet_params), arch="sm_107"
        )

    def live_token_buckets(self, fleet_params: FleetParams) -> list[int]:
        if self._kernel_config.knobs != "cache":
            return []
        return super().live_token_buckets(fleet_params)

    def _allocate_workspace(self, fleet_params: FleetParams) -> Any:
        from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
            Sm107BlockScaledSymmBuffer,
        )

        return Sm107BlockScaledSymmBuffer(
            self._resolved_config(fleet_params),
            process_group=self.ep_comm_group if self.ep_world_size > 1 else None,
        )

    def _knob_overrides(self, fleet_params: FleetParams) -> dict:
        """Resolve the launch controls that override the configured fields."""
        k = self._kernel_config
        if (
            k.kernel_variant == "genphase"
            and provider_from_kernel_name(k.kernel_name) == "cutedsl_internal"
        ):
            # The internal GenPhase provider fills unset controls from its own defaults.
            return self._configured_knobs(fleet_params)
        manual_defaults = {
            name: value
            for name, value in _MANUAL_LAUNCH_DEFAULTS.items()
            if getattr(k, name) is None
        }
        if (
            k.knobs is None
            and k.kernel_variant == "inference"
            and self.ep_world_size > 1
            and k.activation == "swiglu"
            and not k.batch_invariant
            and not k.combine_dedup
            and k.epilogue_warpgroups == 1
            and k.token_back_mode == "epi_warps"
            and k.token_in_flag_batch == 1
            and k.max_sm_count is None
            and k.mma_tiler_mnk is None
            and k.cluster_shape_mn is None
            and k.fallback_cluster_shape_mn is None
            and k.fc2_tma_stages is None
            and manual_defaults == _MANUAL_LAUNCH_DEFAULTS
        ):
            from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import default_knobs

            knobs = default_knobs(
                fleet_params.max_tokens_per_rank,
                quant_kind=k.kind,
                kernel_variant=k.kernel_variant,
                combine_dtype=k.combine_dtype,
            )
            # The schedule selects separate reduction; keep the configured choice.
            knobs["reduce_topk_in_kernel"] = k.in_kernel_fc2_reduce
            return knobs
        return manual_defaults | self._configured_knobs(fleet_params)

    def _configured_knobs(self, fleet_params: FleetParams) -> dict:
        """Resolve fixed overrides or the automatic workspace's initial heuristic."""
        from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import KNOB_KEYS

        k = self._kernel_config
        if getattr(k, "batch_invariant", False):
            from ...sm100.common.block_scaled_batch_invariant import (
                block_scaled_batch_invariant_default_knobs,
                validate_block_scaled_batch_invariant,
            )

            selected = block_scaled_batch_invariant_default_knobs(
                k,
                "genphase" if k.kernel_variant == "genphase" else "standard",
                arch="sm_107",
            )
            for name in selected:
                configured = getattr(k, name, None)
                if configured is not None:
                    selected[name] = configured
            if isinstance(k.knobs, dict):
                selected.update(k.knobs)
            elif k.knobs == "cache":
                selected.update(self._workspace_knobs(fleet_params))
            elif k.knobs not in (None, "auto"):
                raise MoEEpConfigError(
                    "knobs must be None, 'cache', 'auto', or a dictionary"
                )
            validate_block_scaled_batch_invariant(k, selected, arch="sm_107")
            return selected
        if k.knobs is None:
            return {}
        if isinstance(k.knobs, dict):
            unknown = set(k.knobs) - set(KNOB_KEYS)
            if unknown:
                raise MoEEpConfigError(
                    f"unknown SM107 knob keys: {sorted(unknown)} "
                    f"(valid: {sorted(KNOB_KEYS)})"
                )
            return dict(k.knobs)
        if k.knobs == "auto":
            from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import default_knobs

            # Cache selection must be collective before it affects allocation.
            selected = default_knobs(
                fleet_params.max_tokens_per_rank,
                quant_kind=k.kind,
                kernel_variant=k.kernel_variant,
                combine_dtype=k.combine_dtype,
                provider=provider_from_kernel_name(k.kernel_name),
            )
            if k.combine_dedup:
                selected.update(
                    fc2_use_bulk=True,
                    token_back_mode=k.token_back_mode,
                    reduce_topk_in_kernel=False,
                )
            return selected
        if k.knobs == "cache":
            knobs = self._workspace_knobs(fleet_params)
            assert knobs is not None
            source = "offline cache or heuristic"
            if self.ep_rank == 0:
                print(
                    f"[{self.kernel_name()}] knobs='cache' resolved via "
                    f"{source}: {knobs}",
                    flush=True,
                )
            return knobs
        raise MoEEpConfigError("knobs must be None, 'cache', 'auto', or a dictionary")

    def validate_forward(
        self,
        t: "MoEEpTensors",
        fleet_params: FleetParams,
        *,
        quantize_input: bool,
    ) -> None:
        validate_shared_inputs(
            self._kernel_config, t, fleet_params, quantize_input=quantize_input
        )
        validate_unit_scalars(t)
        validate_sm107_forward_inputs(
            t.hidden_states,
            t.topk_ids,
            t.topk_weights,
            fleet_params,
            top_k=self._kernel_config.top_k,
            quantize_input=quantize_input,
            kind=self._kernel_config.kind,
            scales=t.scales,
        )

    def validate_eplb_routing(
        self,
        t: MoEEpTensors,
        fleet_params: FleetParams,
        eplb_routing: EplbRouting,
        *,
        quantize_input: bool,
    ) -> None:
        validate_eplb_staging(self._kernel_config, t, fleet_params, eplb_routing)

    def stage_inputs_with_eplb(
        self,
        t: MoEEpTensors,
        workspace: Any,
        eplb_routing: EplbRouting,
        *,
        quantize_input: bool,
    ) -> None:
        self.stage_inputs(
            t, workspace, quantize_input=quantize_input, eplb_routing=eplb_routing
        )

    def stage_inputs(
        self,
        t: "MoEEpTensors",
        workspace: Any,
        *,
        quantize_input: bool,
        eplb_routing: EplbRouting | None = None,
    ) -> None:
        """Stage validated MX activations and routes, masking unused rows.

        BF16 inputs may fuse validation with quantization; prequantized inputs
        are validated before copying their payload and logical scale columns.
        """
        stage_shared_inputs(t, workspace, quantize_input=quantize_input)
        if self._kernel_config.knobs == "auto":
            workspace._tuning_inputs = (t, quantize_input)
        if quantize_input:
            staged = stage_mega_moe_inputs(
                t.hidden_states,
                t.topk_weights,
                t.topk_ids,
                workspace.x,
                workspace.x_sf,
                workspace.topk_idx,
                workspace.topk_weights,
                kind=self._kernel_config.kind,
                num_experts=workspace.config.num_total_experts,
                workspace=workspace,
                eplb_routing=eplb_routing,
                batch_invariant=self._kernel_config.batch_invariant,
            )
            workspace.note_staged_tokens(staged)
            return

        validate_routing_values(
            t.topk_ids,
            t.topk_weights,
            workspace.config.num_total_experts,
            workspace=workspace,
        )

        num_tokens = t.hidden_states.shape[0]
        capacity = workspace.x.shape[0]
        if num_tokens > 0:
            from ..routing_staging import stage_packed_inputs, stage_routes

            scales = t.scales
            assert scales is not None
            sf_cols = scales.shape[1]
            if stage_packed_inputs(
                t, workspace, scale_cols=sf_cols, eplb_routing=eplb_routing
            ):
                workspace.note_staged_tokens(num_tokens)
                return

            workspace.x[:num_tokens].view(torch.uint8).copy_(
                t.hidden_states.view(torch.uint8)
            )
            workspace.x_sf[:num_tokens].view(torch.uint8).zero_()
            workspace.x_sf[:num_tokens, :sf_cols].view(torch.uint8).copy_(
                scales.view(torch.uint8)
            )

            stage_routes(
                t.topk_ids,
                t.topk_weights,
                workspace.topk_idx,
                workspace.topk_weights,
                workspace=workspace,
                eplb_routing=eplb_routing,
            )
        if num_tokens < capacity:
            workspace.topk_idx[num_tokens:capacity].fill_(-1)
        workspace.note_staged_tokens(num_tokens)

    def compute(
        self,
        workspace: Any,
        transformed_weights: TransformedMegaWeights,
        *,
        output: torch.Tensor | None,
    ) -> torch.Tensor:
        from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
            sm107_block_scaled_mega_moe,
        )

        if output is not None and self._kernel_config.shared_expert is None:
            num_tokens = int(output.shape[0])
        else:
            num_tokens = workspace.staged_tokens()
            if num_tokens is None:
                raise RuntimeError(
                    "compute() called before stage_inputs(); no token count is staged."
                )
            if output is not None:
                num_tokens = min(num_tokens, int(output.shape[0]))

        from ..automatic import prepare_auto_configuration

        bind_shared_weights(workspace, transformed_weights)
        prepare_auto_configuration(
            self, workspace, transformed_weights, output, num_tokens
        )
        view = sm107_block_scaled_mega_moe(
            output,
            transformed_weights[0],
            transformed_weights[1],
            workspace,
            num_tokens=num_tokens,
            fast_math=self._kernel_config.fast_math,
        )
        return output if output is not None else view

    def _workspace_pool_key(self, fleet_params: FleetParams):
        if self._kernel_config.knobs == "auto":
            return None
        from ......core.kernel.workspace_pool import knobs_pool_key

        k = self._kernel_config
        fp = fleet_params
        return (
            self.kernel_name(),
            getattr(k, "batch_invariant", False),
            self.batch_invariant_fingerprint(fleet_params),
            torch.cuda.current_device(),
            self.ep_rank,
            self.ep_world_size,
            id(self._ep_comm_group),
            fp.num_experts,
            fp.max_tokens_per_rank,
            k.top_k,
            fp.token_hidden_size,
            k.intermediate_size,
            k.activation,
            k.kernel_variant,
            k.combine_dtype,
            k.situ_beta,
            k.situ_linear_beta,
            k.kind,
            _resolve_gate_up_clamp(k),
            k.in_kernel_fc2_reduce,
            k.token_back_mode,
            k.apply_routing_weights_before_fc2,
            k.schedule_policy,
            k.work_id_mode,
            k.fc2_use_bulk,
            k.fc2_tma_stages,
            k.epi_flag_batches,
            k.token_in_flag_batch,
            k.mma_tiler_mnk,
            k.cluster_shape_mn,
            k.fallback_cluster_shape_mn,
            k.max_sm_count,
            k.use_tanh_sigmoid,
            k.epilogue_warpgroups,
            k.shared_expert,
            k.combine_dedup,
            knobs_pool_key(self._knob_overrides(fleet_params)),
        )

    def _forget_workspace_state(self, workspace: Any) -> None:
        workspace.note_staged_tokens(0)
        workspace._staged_tokens = None
