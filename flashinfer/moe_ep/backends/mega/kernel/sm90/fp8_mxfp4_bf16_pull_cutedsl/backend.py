"""Production SM90 pull-style Humming MXFP4 x FP8 MegaMoE backend."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable

import torch

from ......config import BootstrapConfig, FinalizeMode, FleetParams
from ......core.kernel.base import MegaKernelBackend
from ......core.kernel.registry import register_mega_kernel
from ......core.runtime import sm90_pull_fp8_runtime_requirements
from ......core.validation.common import (
    validate_mega_arch_sm90,
    validate_mega_fleet_params,
)
from ......weights import MoEWeightPack
from .config import Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig
from .staging import (
    stage_mega_moe_inputs,
    staged_tokens,
    validate_sm90_mxfp4_forward_inputs,
)
from .weights import (
    HUMMING_EPILOGUE_COMPENSATION,
    HUMMING_FOLD_K,
    HUMMING_FOLD_M,
    HUMMING_GROUP_SIZE,
    MXFP4_GATE_UP_INTERLEAVE,
    TransformedMegaWeights,
    preprocess_mega_weights,
    validate_transformed_mega_weights,
)

if TYPE_CHECKING:
    from ......tensors import MoEEpTensors


_MXFP4_WEIGHT_FORMAT_ID = "mxfp4_e2m1"
_MXFP4_ACTIVATION_FORMAT_ID = "fp8_e4m3_per_token_full_hidden"
_HUMMING_LAYOUT_ID = "humming_sm90_m64_k128_gateup8_residual_x64_v1"
_FUSED_EXECUTION_MODE = "fused"


@dataclass(slots=True)
class _EagerFlatPlan:
    """Backend half of the layer's flat path for one workspace."""

    frontend: Any
    config: Any
    weights: Any
    inputs: Any  # the launcher's input record of the workspace with ``weights``
    fold: bool  # the reduce tail takes an output addend
    launch_cached: Callable[..., bool]


def _resolve_gate_up_clamp(
    config: Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig,
) -> float | None:
    if config.activation == "relu2":
        return None
    if config.gate_up_clamp is not None:
        return config.gate_up_clamp
    return config.activation_clamp


@register_mega_kernel("sm90_fp8_mxfp4_bf16_pull_cutedsl")
class Sm90PullMxfp4MegaKernelBackend(MegaKernelBackend):
    """Fused Humming MXFP4 MegaMoE on Hopper."""

    _autotune_output_error = (
        "compute(output=None) is incompatible with knobs='auto' "
        "(the collective MXFP4 sweep needs a caller output buffer)"
    )
    _weight_format = "MXFP4"
    _frontend_format = "mxfp4"
    _autotune_warning = (
        "MXFP4 knobs='auto' runs a COLLECTIVE compile+timing sweep at "
        "the first forward; tune offline for serving "
        "(python -m flashinfer.moe_ep.tune --dtype sm90_mxfp4). "
        "Rank 0 persists the winner and knobs=None performs only a "
        "cache lookup with manifest-heuristic fallback."
    )
    # Format validators share the call below; their optional ABI checks differ.
    _validate_transformed: Callable[..., None] = staticmethod(
        validate_transformed_mega_weights
    )
    _validate_forward_inputs = staticmethod(validate_sm90_mxfp4_forward_inputs)

    def _frontend_function(self, template: str):
        from flashinfer.moe_ep.shims.sm90 import cutedsl_megamoe as pkg

        return getattr(pkg, template.format(self._frontend_format))

    def _format_config_kwargs(self) -> dict[str, Any]:
        k = self._kernel_config
        return {
            "compact_pull_buffer": k.compact_pull_buffer,
            "fc2_act_scale_k": k.fc2_act_scale_k,
            "split_reduce_tail": k.enable_output_addend,
            "fc1_activation": k.activation,
            "defer_topk_reduce": k.finalize_mode is FinalizeMode.NONE,
            "apply_routing_weights_before_fc2": k.apply_routing_weights_before_fc2,
        }

    def _knob_resolver_kwargs(self) -> dict[str, Any]:
        k = self._kernel_config
        return {
            "fc2_act_scale_k": k.fc2_act_scale_k,
            "fc1_activation": k.activation,
            "defer_topk_reduce": k.finalize_mode is FinalizeMode.NONE,
        }

    def _staging_kwargs(self) -> dict[str, Any]:
        return {}

    supports_output_view = True
    supports_direct_output = True
    # MoEEpLocalExperts: one-rank sessions over a rank's slice of the experts.
    supports_local_experts = True

    def rank_local_allocation(self):
        """Scope in which this backend allocates plain CUDA workspaces."""
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe import rank_local_allocation

        return rank_local_allocation()

    def default_workspace_capacities(
        self, fleet_params: FleetParams
    ) -> tuple[int, ...] | None:
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_optimization import (
            hopper_mxfp4_default_capacities,
        )

        k = self._kernel_config
        return hopper_mxfp4_default_capacities(
            hidden=fleet_params.token_hidden_size,
            intermediate=k.intermediate_size,
            num_experts=fleet_params.num_experts,
            world_size=self.ep_world_size,
            num_topk=k.top_k,
            routing_profile=k.routing_profile,
        )

    def eager_flat_plan(
        self, workspace: Any, transformed_weights: TransformedMegaWeights
    ) -> Any:
        """State of ``_compute_eager_flat`` for ``workspace``; None where a launch
        can do more than a launch-cache hit into the caller's output."""
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe import (
            hopper_mxfp4,
            mxfp4_launch_cache,
        )

        k = self._kernel_config
        frontend = workspace._frontend
        config = frontend.config
        build_inputs = self._eager_flat_builder(frontend, transformed_weights)
        if (
            build_inputs is None
            or self.supports_unfinalized_output
            or not k.fast_math
            or k.activation_clamp is not None
            or len(transformed_weights) != 2
            or type(transformed_weights[0]) is not tuple
            or type(transformed_weights[1]) is not tuple
        ):
            return None
        inputs = build_inputs(workspace, transformed_weights[0], transformed_weights[1])
        inputs.output_activation = None
        return _EagerFlatPlan(
            frontend=frontend,
            config=config,
            weights=transformed_weights,
            inputs=inputs,
            fold=hopper_mxfp4._has_split_reduce_tail(config),
            launch_cached=mxfp4_launch_cache.launch_cached,
        )

    def _eager_flat_builder(self, frontend: Any, transformed_weights: Any) -> Any:
        """The launcher's input builder for the flat path, or None."""
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe import hopper_mxfp4

        if type(transformed_weights) is not tuple:
            return None
        return hopper_mxfp4._build_mxfp4_inputs

    def _forget_local_workspace_state(self, workspace: Any) -> None:
        # Kept launches hold this owner's weight tensors.
        from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe import mxfp4_launch_cache

        mxfp4_launch_cache.forget_launches(workspace._frontend)

    def _compute_eager_flat(
        self,
        plan: Any,
        workspace: Any,
        transformed_weights: TransformedMegaWeights,
        output: torch.Tensor,
        output_addend: torch.Tensor | None = None,
        before_reduce: Callable[[], None] | None = None,
    ) -> torch.Tensor | None:
        """``compute(output=output, direct_output=True)`` as a launch-cache hit;
        None = nothing was launched and ``before_reduce`` was not called.

        The layer has checked ``output`` (2D BF16, staged rows, hidden size,
        device); the remaining tests of ``compute`` and the launcher are made
        here or are the identity of an object ``eager_flat_plan`` tested.
        """
        k = self._kernel_config
        frontend = workspace._frontend
        inputs = plan.inputs
        clamp = _resolve_gate_up_clamp(k)
        if (
            transformed_weights is not plan.weights
            or workspace._destroyed
            or frontend is not plan.frontend
            or workspace.x is not inputs.activation
            or workspace.x_sf is not inputs.activation_sf
            or workspace.topk_idx is not inputs.topk_idx
            or workspace.topk_weights is not inputs.topk_weights
            or (clamp is not None and frontend._gate_up_clamp != clamp)
            or frontend.config is not plan.config
            or output.device.index != torch.cuda.current_device()
            or not output.is_contiguous()
            or output.data_ptr() % 16 != 0
        ):
            return None
        if output_addend is not None and (
            not plan.fold
            or output_addend.shape != output.shape
            or output_addend.dtype != torch.bfloat16
            or output_addend.device != output.device
            or not output_addend.is_contiguous()
            or output_addend.data_ptr() % 16 != 0
            # the two BF16 tensors overlap
            or abs(output_addend.data_ptr() - output.data_ptr())
            < 2 * output.shape[0] * output.shape[1]
        ):
            return None
        inputs.output_activation = output
        try:
            hit = plan.launch_cached(frontend, inputs, output_addend, before_reduce)
        finally:
            inputs.output_activation = None
        if not hit:
            return None
        return output

    def __init__(
        self,
        config: Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig,
    ) -> None:
        super().__init__(config)
        self._kernel_config = config
        self.supports_output_addend = config.enable_output_addend
        self.supports_unfinalized_output = config.finalize_mode is FinalizeMode.NONE
        # knobs="auto": the fused workspace starts from its token-bucket
        # heuristic, then the first compute collectively measures only the
        # compact offline candidate union and applies the winner in place.
        self._autotune_pending = config.knobs == "auto"
        if self._autotune_pending:
            import warnings

            warnings.warn(
                self._autotune_warning,
                UserWarning,
                stacklevel=3,
            )

    @classmethod
    def kernel_name(cls) -> str:
        return "sm90_fp8_mxfp4_bf16_pull_cutedsl"

    def runtime_requirements(self, bootstrap: BootstrapConfig) -> frozenset[str]:
        return sm90_pull_fp8_runtime_requirements(bootstrap)

    def validate_init(
        self,
        bootstrap: BootstrapConfig,
        fleet_params: FleetParams,
    ) -> None:
        validate_mega_arch_sm90()
        validate_mega_fleet_params(
            fleet_params,
            bootstrap.world_size,
            intermediate_size=self._kernel_config.intermediate_size,
            top_k=self._kernel_config.top_k,
            alignment=HUMMING_FOLD_K,
        )
        k = self._kernel_config
        hidden = fleet_params.token_hidden_size
        intermediate = k.intermediate_size

        manual_selector = any(
            value is not None
            for value in (
                k.swap_ab,
                k.pingpong,
                k.mma_tiler_mnk,
                k.cluster_shape_mnk,
                k.load_balance_mode,
                k.dedup_dispatch,
                k.active_dispatch_warps,
                k.fc1_store_offload,
                k.fc1_early_done_publish,
                k.fold_producer_warps,
            )
        )
        if manual_selector:
            fused_tile = k.mma_tiler_mnk or (128, 32, 128)
        else:
            tactic = self._frontend_function("resolve_hopper_{}_knobs")(
                k.knobs if isinstance(k.knobs, dict) else None,
                world_size=bootstrap.world_size,
                hidden=hidden,
                intermediate=intermediate,
                num_total_experts=fleet_params.num_experts,
                num_topk=k.top_k,
                num_max_tokens=fleet_params.max_tokens_per_rank,
                gate_up_clamp=_resolve_gate_up_clamp(k),
                routing_profile=k.routing_profile,
                **self._knob_resolver_kwargs(),
            )
            fused_tile = tactic.get("mma_tiler_mnk", (128, 32, 128))
        fused_tile_k = int(fused_tile[2])
        if hidden % fused_tile_k or intermediate % fused_tile_k:
            raise ValueError(
                f"hidden/intermediate ({hidden}/{intermediate}) must both be "
                f"divisible by resolved fused MMA K={fused_tile_k}"
            )

    def preprocess_weights(
        self,
        weights: MoEWeightPack,
        fleet_params: FleetParams,
    ) -> TransformedMegaWeights:
        k = self._kernel_config
        return preprocess_mega_weights(
            weights,
            intermediate_size=k.intermediate_size,
            hidden_size=fleet_params.token_hidden_size,
            humming_max_range=k.humming_max_range,
            expert_chunk_size=k.preprocess_expert_chunk_size,
            fc1_activation=k.activation,
        )

    def _validate_transformed_kwargs(self) -> dict[str, Any]:
        return {"fc1_activation": self._kernel_config.activation}

    def validate_transformed_weights(
        self,
        transformed_weights: TransformedMegaWeights,
        bootstrap: BootstrapConfig,
        fleet_params: FleetParams,
    ) -> None:
        self._validate_transformed(
            transformed_weights,
            intermediate_size=self._kernel_config.intermediate_size,
            hidden_size=fleet_params.token_hidden_size,
            world_size=self.ep_world_size,
            num_experts=fleet_params.num_experts,
            **self._validate_transformed_kwargs(),
        )

    def _fused_frontend_config_kwargs(
        self, fleet_params: FleetParams
    ) -> dict[str, Any]:
        """Return the single complete fused frontend request."""

        k = self._kernel_config
        return {
            "num_total_experts": fleet_params.num_experts,
            "num_max_tokens": fleet_params.max_tokens_per_rank,
            "num_topk": k.top_k,
            "hidden": fleet_params.token_hidden_size,
            "intermediate": k.intermediate_size,
            "rank": self.ep_rank,
            "world_size": self.ep_world_size,
            "kind": k.kind,
            "fp8_scale_mode": k.fp8_scale_mode,
            "fp8_accum_mode": k.fp8_accum_mode,
            # "auto" is a backend lifecycle request, not a static tactic.
            # Allocate from cache/heuristic, then tune on first compute.
            "knobs": k.knobs if isinstance(k.knobs, dict) else None,
            "swap_ab": k.swap_ab,
            "pingpong": k.pingpong,
            "mma_tiler_mnk": k.mma_tiler_mnk,
            "cluster_shape_mnk": k.cluster_shape_mnk,
            "load_balance_mode": k.load_balance_mode,
            "gate_up_clamp": _resolve_gate_up_clamp(k),
            "activation_clamp": k.activation_clamp,
            "in_kernel_fc2_reduce": k.enable_in_kernel_fc2_reduce,
            "token_back_mode": k.token_back_mode,
            "dedup_dispatch": k.dedup_dispatch,
            "grouped_token_back": k.grouped_token_back,
            "combine_format": k.combine_format,
            "active_dispatch_warps": k.active_dispatch_warps,
            "fc1_store_offload": k.fc1_store_offload,
            "fc1_early_done_publish": k.fc1_early_done_publish,
            "fold_producer_warps": k.fold_producer_warps,
            **self._format_config_kwargs(),
            "routing_profile": k.routing_profile,
        }

    def _allocate_workspace(self, fleet_params: FleetParams) -> Any:
        return self._frontend_function("get_symm_buffer_for_hopper_{}_mega_moe")(
            **self._fused_frontend_config_kwargs(fleet_params)
        )

    def validate_forward(
        self,
        t: "MoEEpTensors",
        fleet_params: FleetParams,
        *,
        quantize_input: bool,
    ) -> None:
        self._validate_forward_inputs(
            t.hidden_states,
            t.topk_ids,
            t.topk_weights,
            fleet_params,
            top_k=self._kernel_config.top_k,
            quantize_input=quantize_input,
            scales=t.scales,
        )

    def stage_inputs(
        self,
        t: "MoEEpTensors",
        workspace: Any,
        *,
        quantize_input: bool,
    ) -> None:
        stage_mega_moe_inputs(
            t.hidden_states,
            t.topk_weights,
            t.topk_ids,
            workspace.x,
            workspace.x_sf,
            workspace.topk_idx,
            workspace.topk_weights,
            quantize_input=quantize_input,
            scales=t.scales,
            safe_quantization=True,
            expert_range=self._local_expert_range,
            **self._staging_kwargs(),
        )

    def compute(
        self,
        workspace: Any,
        transformed_weights: TransformedMegaWeights,
        *,
        output: torch.Tensor | None,
        direct_output: bool = False,
        output_addend: torch.Tensor | None = None,
        before_reduce: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        """Launch the fused kernel; see :meth:`MegaKernelBackend.compute`.

        ``direct_output``, ``output_addend`` and ``before_reduce`` are those of
        ``MoEEpMegaLayer.forward``.
        """
        k = self._kernel_config
        if self.supports_unfinalized_output:
            raise ValueError("finalize_mode=NONE requires compute_unfinalized()")
        if output is None:
            if self._autotune_pending:
                raise ValueError(self._autotune_output_error)
            num_tokens = staged_tokens(workspace.topk_idx)
            if num_tokens is None:
                raise ValueError(
                    "compute(output=None) requires stage_inputs() to stage "
                    f"this {self._weight_format} workspace first"
                )
        else:
            num_tokens = output.shape[0]

        launch = self._frontend_function("hopper_{}_mega_moe")

        if self._autotune_pending:
            # COLLECTIVE: every EP rank reaches this first compute together.
            # The wrapper uses rank-local median then all-rank MAX.
            autotune = self._frontend_function("autotune_hopper_{}_mega_moe")

            self._autotune_winner = autotune(
                output,
                transformed_weights[0],
                transformed_weights[1],
                workspace,
                num_tokens=num_tokens,
                gate_up_clamp=_resolve_gate_up_clamp(k),
                activation_clamp=k.activation_clamp,
                process_group=(
                    self._ep_comm_group
                    if self._ep_comm_group is not None
                    else (self.ep_comm_group if self.ep_world_size > 1 else None)
                ),
            )
            # Clear only after a successful collective sweep so a coordinated
            # retry does not silently continue with an unmeasured tactic.
            self._autotune_pending = False

        if direct_output and output is not None:
            launch = partial(launch, direct_output=True)
        if output_addend is not None or before_reduce is not None:
            if not self.supports_output_addend:
                raise ValueError(
                    f"output_addend is not supported by this {self._weight_format} "
                    "backend (MXFP4 with enable_output_addend only)"
                )
            launch = partial(
                launch, output_addend=output_addend, before_reduce=before_reduce
            )
        view = launch(
            output,
            transformed_weights[0],
            transformed_weights[1],
            workspace,
            num_tokens=num_tokens,
            gate_up_clamp=_resolve_gate_up_clamp(k),
            activation_clamp=k.activation_clamp,
            fast_math=k.fast_math,
        )
        if output is not None:
            return output
        if view is None:
            raise RuntimeError(
                f"{self._weight_format} zero-copy launch did not return an output view"
            )
        return view

    def compute_unfinalized(
        self,
        workspace: Any,
        transformed_weights: TransformedMegaWeights,
        *,
        zero_masked_routes: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-route FC2 rows ``[T * top_k, hidden]``, weights, route map.

        Row ``t * top_k + k`` is expert ``topk_ids[t, k]``'s output for token
        ``t``. The weights are the staged routing weights, or ones when
        ``apply_routing_weights_before_fc2`` already applied them. A masked
        route (``topk_ids < 0``) returns a zero row and weight; with
        ``zero_masked_routes=False`` its row and weight are unspecified and no
        masking kernels run, for callers that skip masked routes themselves.
        All three borrow workspace storage until the next launch on this
        workspace.
        """
        if not self.supports_unfinalized_output:
            raise ValueError("compute_unfinalized() requires finalize_mode=NONE")
        k = self._kernel_config
        num_tokens = staged_tokens(workspace.topk_idx)
        if num_tokens is None:
            raise ValueError("compute_unfinalized() requires stage_inputs() first")
        rows = self._frontend_function("hopper_{}_mega_moe")(
            None,
            transformed_weights[0],
            transformed_weights[1],
            workspace,
            num_tokens=num_tokens,
            gate_up_clamp=_resolve_gate_up_clamp(k),
            activation_clamp=k.activation_clamp,
            fast_math=k.fast_math,
        )
        route_map = getattr(workspace, "_unfinalized_route_map", None)
        if route_map is None:
            # Identity map and weight buffer, built once (warm up before CUDA
            # graph capture).
            capacity = workspace.topk_idx.shape[0]
            route_map = torch.arange(
                capacity * k.top_k, dtype=torch.int32, device=rows.device
            ).view(capacity, k.top_k)
            workspace._unfinalized_route_map = route_map
            workspace._unfinalized_weights = torch.empty_like(workspace.topk_weights)
        rows = rows.reshape(num_tokens * k.top_k, rows.shape[-1])
        if not zero_masked_routes:
            weights = workspace.topk_weights[:num_tokens]
            if k.apply_routing_weights_before_fc2:
                weights = workspace._unfinalized_weights[:num_tokens].fill_(1.0)
            return rows, weights, route_map[:num_tokens]
        # Dispatch skips masked routes: their rows keep the previous launch's
        # output and their staged score may be NaN.
        masked = workspace.topk_idx[:num_tokens] < 0
        rows.masked_fill_(masked.reshape(-1, 1), 0)
        weights = workspace._unfinalized_weights[:num_tokens]
        if k.apply_routing_weights_before_fc2:
            weights.fill_(1.0)
        else:
            weights.copy_(workspace.topk_weights[:num_tokens])
        weights.masked_fill_(masked, 0)
        return rows, weights, route_map[:num_tokens]

    def _workspace_pool_key(self, fleet_params: FleetParams) -> Any:
        request = self._workspace_pool_request(fleet_params)
        return request[0] if request is not None else None

    def _workspace_pool_key_from_config(self, resolved_config: Any) -> Any:
        k = self._kernel_config
        return (
            "sm90_fp8_mxfp4_bf16_pull_cutedsl",
            _FUSED_EXECUTION_MODE,
            _MXFP4_WEIGHT_FORMAT_ID,
            _MXFP4_ACTIVATION_FORMAT_ID,
            _HUMMING_LAYOUT_ID,
            k.humming_max_range,
            HUMMING_GROUP_SIZE,
            HUMMING_FOLD_M,
            HUMMING_FOLD_K,
            MXFP4_GATE_UP_INTERLEAVE,
            HUMMING_EPILOGUE_COMPENSATION,
            torch.cuda.current_device(),
            id(self._ep_comm_group),
            # Rank-local sessions own plain CUDA storage, never symmetric heap.
            self._rank_local,
            resolved_config,
        )

    def _workspace_pool_request(self, fleet_params: FleetParams) -> Any:
        if self._kernel_config.knobs == "auto":
            # Autotuning mutates the frontend; keep these sessions unpooled.
            return None
        resolved_config = self._frontend_function("_resolve_hopper_{}_mega_moe_config")(
            **self._fused_frontend_config_kwargs(fleet_params)
        )
        key = self._workspace_pool_key_from_config(resolved_config)
        allocate = self._frontend_function(
            "_get_symm_buffer_for_hopper_{}_mega_moe_from_resolved_config"
        )
        return key, lambda: allocate(resolved_config)


__all__ = ["Sm90PullMxfp4MegaKernelBackend"]
