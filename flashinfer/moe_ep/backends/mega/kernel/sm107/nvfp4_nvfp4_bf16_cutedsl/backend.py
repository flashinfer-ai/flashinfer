"""SM107 NVFP4 MegaMoE backend.

Calls the Rubin package API for fused dispatch, both GEMMs, and combine.
CUDA and CuTe DSL imports are deferred until the backend is used.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, Callable, TypeVar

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
from ..validation import (
    validate_eplb_staging,
    validate_input_norm_const,
    validate_nvfp4_scalars,
    validate_routing_values,
)
from ..shared_expert import (
    bind_shared_weights,
    prepare_shared_weights,
    validate_shared_weights,
    stage_shared_inputs,
    validate_shared_inputs,
)
from .config import (
    _MANUAL_LAUNCH_DEFAULTS,
    Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
)
from .staging import stage_mega_moe_inputs, validate_sm107_nvfp4_forward_inputs
from .weights import (
    TransformedMegaWeights,
    check_die_aware_experts,
    preprocess_mega_weights,
    validate_transformed_mega_weights,
)

if TYPE_CHECKING:
    from ......tensors import EplbRouting, MoEEpTensors
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.block_scaled import (
        Sm107BlockScaledSymmBuffer,
    )

_T = TypeVar("_T")


@register_mega_kernel("sm107_nvfp4_nvfp4_bf16_cutedsl")
class Sm107Nvfp4BlockScaledMegaKernelBackend(MegaKernelBackend):
    """Fused Rubin nvfp4 block-scaled inference MoE over the NVLink symmetric heap."""

    # compute(output=None) returns a view into the workspace.
    supports_shared_expert = True
    supports_output_view = True
    supports_auto_workspaces = True
    supports_variant_tuning = True

    def __init__(self, config: Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig) -> None:
        super().__init__(config)
        self._kernel_config = config
        self._arithmetic_arch = "sm_107"
        # die_aware: the devices of the placed weights, whose release queues
        # hold their memory once freed (the device numbers, not the tensors)
        self._placed_devices: set[int] = set()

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

    def workspace_tuning_backend(self, config, kernel_variant):
        """A die-aware layer runs GenPhase only (its config requires it): its
        selector searches GenPhase's knobs, for kernel_variant "auto" too."""
        if config.die_aware == "off":
            return super().workspace_tuning_backend(config, kernel_variant)
        from ..variant_selection import RubinVariantBackend

        return RubinVariantBackend(
            dataclasses.replace(config, knobs="auto"), type(self)
        )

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
        return "sm107_nvfp4_nvfp4_bf16_cutedsl"

    def runtime_requirements(self, bootstrap: BootstrapConfig):
        return sm107_block_scaled_runtime_requirements(bootstrap)

    def validate_init(
        self, bootstrap: BootstrapConfig, fleet_params: FleetParams
    ) -> None:
        validate_mega_arch_sm107()
        if self._kernel_config.batch_invariant:
            from ...sm100.common.nvfp4_batch_invariant import (
                validate_nvfp4_batch_invariant,
            )

            validate_nvfp4_batch_invariant(self._kernel_config, arch="sm_107")
        from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import require_sm107_dsl

        self._ensure_ep_bootstrap(bootstrap)
        self._resolved_config(fleet_params)
        # every weight path (preprocessed, placed here or placed before)
        check_die_aware_experts(
            self._kernel_config.die_aware,
            fleet_params.num_experts // self.ep_world_size,
        )
        if self._kernel_config.die_aware == "off":
            self._validate_config_scalars(fleet_params)
        # die_aware: these rank-local tensors are checked in the agreed weight
        # preparation instead (:meth:`agree_on_weights`), so that a rank whose
        # tensors are rejected fails every rank rather than leaving them there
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
        """The kernel's layout of ``weights`` (routed, then shared). With
        ``die_aware``, preprocessing and placement are one step on every rank
        together (:meth:`agree_on_weights`): a rank whose weights are rejected does not
        leave the others waiting."""

        def preprocess() -> TransformedMegaWeights:
            routed = preprocess_mega_weights(
                weights,
                intermediate_size=self._kernel_config.intermediate_size,
                hidden_size=fleet_params.token_hidden_size,
            )
            return prepare_shared_weights(
                self._kernel_config, weights, routed, fleet_params
            )

        if self._kernel_config.die_aware == "off":
            return preprocess()

        def place() -> TransformedMegaWeights:
            self._validate_config_scalars(fleet_params)
            return self._place(preprocess())

        return self.agree_on_weights(place)

    def prepare_transformed_weights(
        self,
        transformed_weights: TransformedMegaWeights,
        bootstrap: BootstrapConfig,
        fleet_params: FleetParams,
    ) -> TransformedMegaWeights:
        """Validate the weights. With ``die_aware``, weights already placed for
        the mode, in its layout (:func:`.weights.placed_by_die`, e.g. another
        layer's ``get_transformed_weights()``), are used as they are; other
        standard-layout weights, wherever they reside, are copied into the
        placement."""
        mode = self._kernel_config.die_aware
        if mode == "off":
            self.validate_transformed_weights(
                transformed_weights, bootstrap, fleet_params
            )
            return transformed_weights
        from .weights import placed_by_die

        def prepare() -> TransformedMegaWeights:
            self._validate_config_scalars(fleet_params)
            experts = fleet_params.num_experts // self.ep_world_size
            if placed_by_die(transformed_weights, mode, experts):
                self.validate_transformed_weights(
                    transformed_weights, bootstrap, fleet_params, die_major=mode == "on"
                )
                self._note_placed(transformed_weights)
                return transformed_weights
            self.validate_transformed_weights(
                transformed_weights, bootstrap, fleet_params
            )
            return self._place(transformed_weights)

        return self.agree_on_weights(prepare)

    def release_weights(self) -> None:
        """Weights placed by die are driver memory: release the mappings whose
        tensors are gone on the devices the weights were placed on
        (``flashinfer.locality_domain``), whatever the current device."""
        if not self._placed_devices:
            return
        from flashinfer.locality_domain import release_deferred

        for index in sorted(self._placed_devices):
            release_deferred(index)

    def _note_placed(self, transformed: TransformedMegaWeights) -> None:
        self._placed_devices.update(
            t.device.index for pair in transformed for t in pair if t.is_cuda
        )

    def _place(self, transformed: TransformedMegaWeights) -> TransformedMegaWeights:
        """Copies of ``transformed`` placed by die, on the devices noted first, so
        that ``release_weights()`` also releases what was placed when this or
        another rank's preparation fails."""
        from .weights import place_weights_by_die

        self._note_placed(transformed)
        return place_weights_by_die(transformed, self._kernel_config.die_aware)

    def agree_on_weights(self, step: Callable[[], _T]) -> _T:
        """With ``die_aware``, run a step of the weight preparation (validating
        the weight pack and the config's NVFP4 scalars, preprocessing, placing)
        on every rank together: the layer's construction is then a collective
        step, and if the step fails on any rank (e.g. a pack with the wrong
        expert count, an ``fc1_alpha`` of the wrong shape, no locality-domain
        memory left on one device), every rank raises here, before any
        continues into the collective setup alone, and the ranks that
        succeeded drop what they placed. Off: locally."""
        if self._kernel_config.die_aware == "off":
            return step()
        from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import comm

        return comm.prepare_local(
            step,
            self.ep_world_size,
            self.ep_comm_group if self.ep_world_size > 1 else None,
            phase="die_aware weight preparation",
        )

    def validate_transformed_weights(
        self,
        transformed_weights: TransformedMegaWeights,
        bootstrap: BootstrapConfig,
        fleet_params: FleetParams,
        *,
        die_major: bool = False,
    ) -> None:
        transformed_weights = validate_shared_weights(
            self._kernel_config, transformed_weights, fleet_params
        )
        validate_transformed_mega_weights(
            transformed_weights,
            intermediate_size=self._kernel_config.intermediate_size,
            hidden_size=fleet_params.token_hidden_size,
            world_size=self.ep_world_size,
            num_experts=fleet_params.num_experts,
            die_major=die_major,
        )

    def _resolved_config(self, fleet_params: FleetParams):
        from ..validation import make_workspace_config

        validate_input_norm_const(self._kernel_config.input_norm_const)
        return make_workspace_config(
            self._kernel_config,
            fleet_params,
            rank=self.ep_rank,
            world_size=self.ep_world_size,
            quant_kind="nvfp4",
            gate_up_clamp=self._kernel_config.gate_up_clamp,
            overrides=self._knob_overrides(fleet_params),
        )

    supports_live_token_tuning = True
    _knob_cache_module = "flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.knob_cache"

    def _tuning_key(self, fleet_params: FleetParams) -> dict:
        k = self._kernel_config
        from ...sm100.common.nvfp4_batch_invariant import NVFP4_BATCH_INVARIANT_VERSION

        return dict(
            provider=provider_from_kernel_name(k.kernel_name),
            dtype="nvfp4",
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
            die_aware=k.die_aware,
            gate_up_clamp=k.gate_up_clamp,
            batch_invariant=k.batch_invariant,
            batch_invariant_version=NVFP4_BATCH_INVARIANT_VERSION
            if k.batch_invariant
            else None,
            input_norm_const=k.input_norm_const,
        )

    def batch_invariant_fingerprint(self, fleet_params):
        if not self._kernel_config.batch_invariant:
            return None
        from ...sm100.common.nvfp4_batch_invariant import (
            nvfp4_batch_invariant_fingerprint,
        )

        return nvfp4_batch_invariant_fingerprint(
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
                quant_kind="nvfp4",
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
        if k.batch_invariant:
            from ...sm100.common.nvfp4_batch_invariant import (
                nvfp4_batch_invariant_default_knobs,
                nvfp4_batch_invariant_implementation,
                validate_nvfp4_batch_invariant,
            )

            selected = nvfp4_batch_invariant_default_knobs(
                nvfp4_batch_invariant_implementation(k), arch="sm_107"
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
            validate_nvfp4_batch_invariant(k, selected, arch="sm_107")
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
                quant_kind="nvfp4",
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
        validate_nvfp4_scalars(
            self._scalar_values(t),
            num_local_experts=fleet_params.num_experts // self.ep_world_size,
            device=t.hidden_states.device,
        )
        validate_sm107_nvfp4_forward_inputs(
            t.hidden_states,
            t.topk_ids,
            t.topk_weights,
            fleet_params,
            top_k=self._kernel_config.top_k,
            quantize_input=quantize_input,
            scales=t.scales,
        )

    def _validate_config_scalars(self, fleet_params: FleetParams) -> None:
        """The config's NVFP4 scalars (``fc1_alpha``, ``fc2_alpha``,
        ``fc1_norm_const``), tensors of this rank's local experts."""
        validate_nvfp4_scalars(
            self._scalar_values(),
            num_local_experts=fleet_params.num_experts // self.ep_world_size,
            device=torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cuda"),
        )

    def _scalar_values(self, t=None):
        """Resolve per-call scalar tensors ahead of configuration defaults."""
        values = {}
        for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const"):
            override = getattr(t, name, None)
            values[name] = (
                override if override is not None else getattr(self._kernel_config, name)
            )
        return values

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
        t: MoEEpTensors,
        workspace: Any,
        *,
        quantize_input: bool,
        eplb_routing: EplbRouting | None = None,
    ) -> None:
        """Stage NVFP4 inputs, fusing eligible route checks with quantization."""
        stage_shared_inputs(t, workspace, quantize_input=quantize_input)
        if self._kernel_config.knobs == "auto":
            workspace._tuning_inputs = (t, quantize_input)
        self._stage_scalars(t, workspace)
        if quantize_input:
            staged = stage_mega_moe_inputs(
                t.hidden_states,
                t.topk_weights,
                t.topk_ids,
                workspace.x,
                workspace.x_sf,
                workspace.topk_idx,
                workspace.topk_weights,
                input_norm_const=self._kernel_config.input_norm_const,
                batch_invariant=self._kernel_config.batch_invariant,
                num_experts=workspace.config.num_total_experts,
                workspace=workspace,
                eplb_routing=eplb_routing,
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

    def _stage_scalars(self, t: "MoEEpTensors", workspace: Any) -> None:
        """Per-call NVFP4 epilogue scalars.

        Contiguous fp32 ``[E_local]`` tensors on the workspace device are BOUND as
        the launch arguments (``workspace.bind_scalars``): no per-call DtoD copies
        into the pooled workspace tensors (3 launches per MoE layer). ``None``
        binds a separate, stable ones tensor, preserving defaults after other
        layers or captured graphs modify the workspace's mutable scalar tensors.
        Other layouts retain the workspace-copy path."""
        values = self._scalar_values(t)
        bind = hasattr(workspace, "bind_scalars")
        default = getattr(workspace, "_default_scalar", None)
        bound = {}
        for name, value in values.items():
            target = getattr(workspace, name)
            if bind and value is None and default is not None:
                bound[name] = default
                continue
            if (
                bind
                and isinstance(value, torch.Tensor)
                and value.dtype == torch.float32
                and value.is_contiguous()
                and value.device == target.device
                and value.shape == target.shape
            ):
                bound[name] = value
                continue
            if value is None:
                target.fill_(1.0)
            else:
                target.copy_(value)
        if bind:
            workspace.bind_scalars(bound)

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
            k.batch_invariant,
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
            k.gate_up_clamp,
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
            k.die_aware,
            knobs_pool_key(self._knob_overrides(fleet_params)),
        )

    def _forget_local_workspace_state(self, workspace: Any) -> None:
        # A pooled workspace keeps the last launch's bindings, which reference
        # that layer's weights: dropped at every owner's release, so that the
        # layers still sharing the workspace do not keep a released layer's
        # weights (die_aware: its placed memory). The next launch rebinds.
        workspace.forget_launch_binding()

    def _forget_workspace_state(self, workspace: Any) -> None:
        workspace.note_staged_tokens(0)
        workspace._staged_tokens = None
