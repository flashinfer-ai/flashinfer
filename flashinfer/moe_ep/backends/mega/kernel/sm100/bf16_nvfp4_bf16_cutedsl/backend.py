"""Fused EP with packed NVFP4 weights and BF16 token transport."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch

from ......config import BootstrapConfig, FinalizeMode, FleetParams
from ......core.kernel.base import MegaKernelBackend
from ......core.kernel.registry import register_mega_kernel
from ......core.kernel.workspace_pool import epilogue_pool_key, knobs_pool_key
from ......core.runtime import bf16_cutedsl_runtime_requirements
from ......core.validation.common import (
    MoEEpArchError,
    MoEEpConfigError,
    validate_mega_fleet_params,
)
from ......weights import MoEWeightPack
from ..ep_tuning import BlackwellEpTuningMixin
from ..common.bf16_staging import validate_bf16_forward_inputs
from .config import Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
from .weights import (
    TransformedMegaWeights,
    preprocess_mega_weights,
    validate_transformed_mega_weights,
)

if TYPE_CHECKING:
    from ......tensors import MoEEpTensors


def _resolve_gate_up_clamp(config):
    return (
        config.gate_up_clamp
        if config.gate_up_clamp is not None
        else config.activation_clamp
    )


@register_mega_kernel("sm100_bf16_nvfp4_bf16_cutedsl")
class Bf16Nvfp4CutedslMegaKernelBackend(BlackwellEpTuningMixin, MegaKernelBackend):
    @classmethod
    def kernel_name(cls) -> str:
        return "sm100_bf16_nvfp4_bf16_cutedsl"

    def __init__(self, config: Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig) -> None:
        super().__init__(config)
        self._kernel_config = config
        self.supports_unfinalized_output = config.finalize_mode is FinalizeMode.NONE
        self._autotune_pending = config.knobs == "auto"

    def runtime_requirements(self, bootstrap: BootstrapConfig) -> frozenset[str]:
        return bf16_cutedsl_runtime_requirements(bootstrap)

    def validate_init(
        self, bootstrap: BootstrapConfig, fleet_params: FleetParams
    ) -> None:
        if torch.cuda.is_available():
            cc = torch.cuda.get_device_capability()
            if cc not in (
                ((10, 0), (10, 3), (10, 7))
                if self._kernel_config.batch_invariant
                else ((10, 0), (10, 3))
            ):
                raise MoEEpArchError("W4A16 MegaMoE architecture is unsupported")
        config = self._kernel_config
        if config.batch_invariant:
            from ..common.batch_invariant import (
                bf16_batch_invariant_arch,
                validate_bf16_batch_invariant_device,
            )

            validate_bf16_batch_invariant_device()
            self._arithmetic_arch = bf16_batch_invariant_arch()
        validate_mega_fleet_params(
            fleet_params,
            bootstrap.world_size,
            intermediate_size=config.intermediate_size,
            top_k=config.top_k,
            alignment=32,
        )
        if config.intermediate_size % 64:
            raise MoEEpConfigError(
                "W4A16 MegaMoE requires intermediate size divisible by 64"
            )
        if config.top_k > min(32, fleet_params.num_experts):
            raise MoEEpConfigError(
                "W4A16 MegaMoE top_k must not exceed 32 or num_experts"
            )

    def preprocess_weights(
        self, weights: MoEWeightPack, fleet_params: FleetParams
    ) -> TransformedMegaWeights:
        return preprocess_mega_weights(
            weights,
            intermediate_size=self._kernel_config.intermediate_size,
            hidden_size=fleet_params.token_hidden_size,
        )

    def validate_transformed_weights(
        self,
        transformed_weights: TransformedMegaWeights,
        bootstrap: BootstrapConfig,
        fleet_params: FleetParams,
    ) -> None:
        validate_transformed_mega_weights(
            transformed_weights,
            intermediate_size=self._kernel_config.intermediate_size,
            hidden_size=fleet_params.token_hidden_size,
            world_size=bootstrap.world_size,
            num_experts=fleet_params.num_experts,
        )

    supports_live_token_tuning = True
    _knob_cache_module = (
        "flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.knob_cache"
    )

    def _tuning_key(self, fleet_params: FleetParams) -> dict[str, Any]:
        k = self._kernel_config
        return dict(
            dtype="bf16_nvfp4",
            world_size=self.ep_world_size,
            hidden=fleet_params.token_hidden_size,
            intermediate=k.intermediate_size,
            num_experts=fleet_params.num_experts,
            topk=k.top_k,
            max_tokens=fleet_params.max_tokens_per_rank,
            enable_in_kernel_fc2_reduce=k.enable_in_kernel_fc2_reduce,
            apply_routing_weights_before_fc2=k.apply_routing_weights_before_fc2,
            use_custom_finalize=k.finalize_mode is FinalizeMode.NONE,
            batch_invariant=k.batch_invariant,
            batch_invariant_version=(1 if k.batch_invariant else None),
            gate_up_clamp=_resolve_gate_up_clamp(k),
            activation=k.activation,
            swiglu_alpha=k.swiglu_alpha,
            swiglu_beta=k.swiglu_beta,
            situ_beta=k.situ_beta,
            situ_linear_beta=k.situ_linear_beta,
            handoff_norm=k.fc1_norm_const is not None,
        )

    def batch_invariant_fingerprint(self, fleet_params: FleetParams) -> str | None:
        if not self._kernel_config.batch_invariant:
            return None
        from ..common.a16_batch_invariant import a16_batch_invariant_fingerprint

        return a16_batch_invariant_fingerprint(
            self._kernel_config,
            hidden=fleet_params.token_hidden_size,
            num_experts=fleet_params.num_experts,
            arch=self._arithmetic_arch,
        )

    def _allocate_workspace(self, fleet_params: FleetParams) -> Any:
        from flashinfer.moe_ep.kernels.flashinfer.bf16_nvfp4 import (
            get_symm_buffer_for_bf16_nvfp4_mega_moe,
        )

        config = self._kernel_config
        workspace = get_symm_buffer_for_bf16_nvfp4_mega_moe(
            fleet_params.num_experts,
            fleet_params.max_tokens_per_rank,
            config.top_k,
            fleet_params.token_hidden_size,
            config.intermediate_size,
            self.ep_rank,
            self.ep_world_size,
            gate_up_clamp=config.gate_up_clamp,
            activation_clamp=config.activation_clamp,
            apply_routing_weights_before_fc2=(config.apply_routing_weights_before_fc2),
            enable_in_kernel_fc2_reduce=config.enable_in_kernel_fc2_reduce,
            use_custom_finalize=config.finalize_mode is FinalizeMode.NONE,
            fc1_alpha=config.fc1_alpha,
            fc2_alpha=config.fc2_alpha,
            fc1_norm_const=config.fc1_norm_const,
            swiglu_alpha=config.swiglu_alpha,
            swiglu_beta=config.swiglu_beta,
            activation=config.activation,
            situ_beta=config.situ_beta,
            situ_linear_beta=config.situ_linear_beta,
            knobs=self._workspace_knobs(fleet_params),
            batch_invariant=config.batch_invariant,
        )
        workspace._epilogue_default_ones = torch.ones_like(workspace.fc1_alpha)
        workspace._epilogue_scalar_buffers = {
            (1.0, 1.0): workspace._epilogue_default_ones
        }
        for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const"):
            value = getattr(config, name)
            if isinstance(value, (int, float)):
                scalar_value = float(value)
                if math.isfinite(scalar_value):
                    key = (scalar_value, math.copysign(1.0, scalar_value))
                    if key not in workspace._epilogue_scalar_buffers:
                        workspace._epilogue_scalar_buffers[key] = torch.full_like(
                            workspace.fc1_alpha, scalar_value
                        )
        if config.finalize_mode is FinalizeMode.NONE:
            workspace._unfinalized_route_map = torch.arange(
                fleet_params.max_tokens_per_rank * config.top_k,
                dtype=torch.int32,
                device=workspace.topk_idx.device,
            ).view(fleet_params.max_tokens_per_rank, config.top_k)
            workspace._unfinalized_weights = (
                torch.ones_like(workspace.topk_weights)
                if config.apply_routing_weights_before_fc2
                else workspace.topk_weights
            )
            if config.batch_invariant:
                workspace._unfinalized_weights = torch.empty_like(
                    workspace.topk_weights
                )
        return workspace

    def _workspace_pool_key(self, fleet_params: FleetParams) -> Any:
        config = self._kernel_config
        if config.knobs == "auto":
            # Tuning mutates this session's frontend; never share it with a
            # separately tuned layer (same rule as the NVFP4 Mega backend).
            return None
        return (
            self.kernel_name(),
            torch.cuda.current_device(),
            self.ep_rank,
            self.ep_world_size,
            id(self._ep_comm_group),
            fleet_params.num_experts,
            fleet_params.max_tokens_per_rank,
            fleet_params.token_hidden_size,
            config.intermediate_size,
            config.top_k,
            _resolve_gate_up_clamp(config),
            config.apply_routing_weights_before_fc2,
            config.enable_in_kernel_fc2_reduce,
            config.finalize_mode,
            config.batch_invariant,
            self.batch_invariant_fingerprint(fleet_params),
            epilogue_pool_key(config.fc1_alpha),
            epilogue_pool_key(config.fc2_alpha),
            epilogue_pool_key(config.fc1_norm_const),
            config.swiglu_alpha,
            config.swiglu_beta,
            config.activation,
            config.situ_beta,
            config.situ_linear_beta,
            knobs_pool_key(self._workspace_knobs(fleet_params)),
        )

    def validate_forward(
        self, t: MoEEpTensors, fleet_params: FleetParams, *, quantize_input: bool
    ) -> None:
        del quantize_input
        if t.scales is not None:
            raise MoEEpConfigError(
                "W4A16 MegaMoE does not accept activation quantization fields"
            )
        if t.hidden_states.ndim != 2 or t.topk_ids.ndim != 2:
            raise MoEEpConfigError("W4A16 activations and routing must be 2D")
        validate_bf16_forward_inputs(
            t.hidden_states,
            t.topk_ids,
            t.topk_weights,
            fleet_params,
            top_k=self._kernel_config.top_k,
            scales=t.scales,
        )
        if t.topk_ids.dtype not in (torch.int32, torch.int64):
            raise MoEEpConfigError("W4A16 MegaMoE topk_ids must be int32 or int64")
        if t.topk_weights.dtype != torch.float32:
            raise MoEEpConfigError("W4A16 MegaMoE topk_weights must be FP32")
        if (
            not t.hidden_states.is_cuda
            or t.topk_ids.device != t.hidden_states.device
            or t.topk_weights.device != t.hidden_states.device
        ):
            raise MoEEpConfigError(
                "W4A16 activations and routing must share a CUDA device"
            )
        for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const"):
            alpha = getattr(t, name)
            if alpha is not None and (
                alpha.dtype != torch.float32
                or alpha.shape != (fleet_params.num_experts // self.ep_world_size,)
                or alpha.device != t.hidden_states.device
            ):
                raise MoEEpConfigError(
                    f"{name} must be FP32 [local_experts] on the activation device"
                )
        if (
            self._kernel_config.batch_invariant
            and t.fc1_norm_const is not None
            and self._kernel_config.fc1_norm_const is None
        ):
            raise MoEEpConfigError(
                "BI handoff normalization must be selected when constructing the layer"
            )

    def validate_capture_ready(
        self, workspace: Any, transformed_weights: TransformedMegaWeights
    ) -> None:
        if not workspace._frontend.staging_variants_ready(
            workspace._use_fc1_norm_const
        ):
            raise RuntimeError(
                "MegaMoE workspace is not warmed for CUDA graph capture; "
                "call layer.warmup(..., workspace=workspace) first"
            )

    def _forget_workspace_state(self, workspace: Any) -> None:
        workspace._staging_inputs = None
        workspace._live_fc1_alpha = None
        workspace._live_fc2_alpha = None
        workspace._live_fc1_norm_const = None
        workspace._frontend._launch_inputs = None
        mega = workspace._frontend._mega
        if mega is not None:
            mega.launch_key = None
            mega.launch_kwargs = None

    def stage_inputs(
        self, t: MoEEpTensors, workspace: Any, *, quantize_input: bool
    ) -> None:
        del quantize_input
        workspace._staging_inputs = None
        sources = (t.hidden_states, t.topk_ids, t.topk_weights)
        target_storage = {
            tensor.untyped_storage().data_ptr()
            for tensor in (workspace.x, workspace.topk_idx, workspace.topk_weights)
        }
        if any(
            tensor.numel() != 0
            and tensor.untyped_storage().data_ptr() in target_storage
            for tensor in sources
        ):
            raise MoEEpConfigError(
                "MegaMoE inputs must not alias its staging workspace"
            )
        if t.fc1_norm_const is not None:
            # A new optional-pointer specialization must be warmed before capture.
            # Previously captured variants retain their code and workspace storage.
            if (
                torch.cuda.is_available()
                and torch.cuda.is_current_stream_capturing()
                and not (workspace._frontend.staging_variants_ready(True))
            ):
                raise RuntimeError(
                    "MegaMoE normalization is not warmed for CUDA graph capture; "
                    "call layer.warmup(...) with fc1_norm_const first"
                )
        mutable_workspace_buffers = tuple(
            buf
            for buf in (
                workspace.fc1_alpha,
                workspace.fc2_alpha,
                workspace.fc1_norm_const,
                workspace.x,
                workspace.topk_idx,
                workspace.topk_weights,
                workspace.combine_output,
            )
            if buf is not None
        )
        destinations = []
        epilogue_sources = []
        for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const"):
            source = getattr(t, name)
            if source is None:
                source = getattr(self._kernel_config, name)
            if source is None:
                # Bind read-only ones directly (unused fc1_norm_const passes None
                # via _use_fc1_norm_const=False) to avoid a per-forward copy launch.
                setattr(workspace, f"_live_{name}", workspace._epilogue_default_ones)
            elif isinstance(source, (int, float)):
                scalar_value = float(source)
                scalar_buffers = getattr(workspace, "_epilogue_scalar_buffers", None)
                key = (
                    (scalar_value, math.copysign(1.0, scalar_value))
                    if math.isfinite(scalar_value)
                    else None
                )
                cached = (
                    scalar_buffers.get(key)
                    if scalar_buffers is not None and key is not None
                    else None
                )
                if cached is not None:
                    # Bind an immutable scalar buffer so fallback copies into
                    # getattr(workspace, name) (including graph replays) cannot
                    # overwrite it.
                    setattr(workspace, f"_live_{name}", cached)
                elif (
                    torch.cuda.is_available()
                    and torch.cuda.is_current_stream_capturing()
                ):
                    destination = getattr(workspace, name)
                    destination.fill_(scalar_value)
                    setattr(workspace, f"_live_{name}", destination)
                else:
                    buffer = torch.full_like(getattr(workspace, name), scalar_value)
                    if scalar_buffers is not None and key is not None:
                        scalar_buffers[key] = buffer
                    setattr(workspace, f"_live_{name}", buffer)
            else:
                destination = getattr(workspace, name)
                if (
                    source.device == destination.device
                    and source.is_contiguous()
                    and not source.is_neg()
                    and source.dtype == destination.dtype
                    and source.shape == destination.shape
                    and not any(
                        torch._C._overlaps(source, ws_buf)
                        for ws_buf in mutable_workspace_buffers
                    )
                ):
                    # Bind contiguous workspace-device FP32 scales directly so
                    # eager forwards and captured graphs observe live values
                    # without a copy kernel. Sources overlapping mutable
                    # workspace buffers (epilogue or token staging/output) stay
                    # on the ordered fallback-copy path.
                    setattr(workspace, f"_live_{name}", source)
                else:
                    destinations.append(destination)
                    epilogue_sources.append(source)
                    setattr(workspace, f"_live_{name}", destination)
        if epilogue_sources:
            # Workspace aliases preserve the ordering of the individual copies,
            # and peer/host tensors stay on copy_() rather than _foreach_copy_.
            if any(
                source.device != destination.device
                or torch._C._overlaps(source, destination)
                for source in epilogue_sources
                for destination in destinations
            ):
                for destination, source in zip(
                    destinations, epilogue_sources, strict=True
                ):
                    destination.copy_(source)
            else:
                # Batch fallback copies into one launch.
                torch._foreach_copy_(destinations, epilogue_sources)
        workspace._use_fc1_norm_const = (
            t.fc1_norm_const is not None
            or self._kernel_config.fc1_norm_const is not None
        )
        # Keep the same sources through every autotune capture and final call.
        workspace._staging_inputs = sources

    def compute(
        self,
        workspace: Any,
        transformed_weights: TransformedMegaWeights,
        *,
        output: torch.Tensor,
    ) -> torch.Tensor:
        from flashinfer.moe_ep.kernels.flashinfer.bf16_nvfp4 import bf16_nvfp4_mega_moe

        if self.supports_unfinalized_output:
            raise ValueError("finalize_mode=NONE requires compute_unfinalized()")
        try:
            if self._autotune_pending:
                from flashinfer.moe_ep.kernels.flashinfer.bf16_nvfp4 import (
                    autotune_bf16_nvfp4_mega_moe,
                )

                self._autotune_winner = dict(
                    autotune_bf16_nvfp4_mega_moe(
                        output,
                        transformed_weights[0],
                        transformed_weights[1],
                        workspace,
                        num_tokens=output.shape[0],
                        gate_up_clamp=_resolve_gate_up_clamp(self._kernel_config),
                        process_group=(
                            self.ep_comm_group
                            if torch.distributed.is_initialized()
                            else None
                        ),
                    )
                )
                self._autotune_pending = False
            bf16_nvfp4_mega_moe(
                output,
                transformed_weights[0],
                transformed_weights[1],
                workspace,
                num_tokens=output.shape[0],
                gate_up_clamp=_resolve_gate_up_clamp(self._kernel_config),
                swiglu_alpha=self._kernel_config.swiglu_alpha,
                swiglu_beta=self._kernel_config.swiglu_beta,
            )
            workspace._frontend._warm_staging_variants()
            return output
        finally:
            workspace._staging_inputs = None
            workspace._live_fc1_alpha = None
            workspace._live_fc2_alpha = None
            workspace._live_fc1_norm_const = None

    def compute_unfinalized(
        self,
        workspace: Any,
        transformed_weights: TransformedMegaWeights,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from flashinfer.moe_ep.kernels.flashinfer.bf16_nvfp4 import bf16_nvfp4_mega_moe

        if not self.supports_unfinalized_output:
            raise ValueError("compute_unfinalized() requires finalize_mode=NONE")
        if workspace._staging_inputs is None:
            raise ValueError("compute_unfinalized() requires stage_inputs() first")
        num_tokens = workspace._staging_inputs[0].shape[0]
        try:
            # Fused staging and EP still launch at full capacity for T=0.
            partials = bf16_nvfp4_mega_moe(
                None,
                transformed_weights[0],
                transformed_weights[1],
                workspace,
                num_tokens=num_tokens,
                gate_up_clamp=_resolve_gate_up_clamp(self._kernel_config),
                swiglu_alpha=self._kernel_config.swiglu_alpha,
                swiglu_beta=self._kernel_config.swiglu_beta,
            )
            workspace._frontend._warm_staging_variants()
            assert partials is not None
            if self._kernel_config.batch_invariant:
                ids = workspace.topk_idx[:num_tokens]
                valid = (ids >= 0) & (ids < workspace.num_total_experts)
                scores = (
                    torch.ones_like(workspace.topk_weights[:num_tokens])
                    if self._kernel_config.apply_routing_weights_before_fc2
                    else workspace.topk_weights[:num_tokens]
                )
                workspace._unfinalized_weights[:num_tokens].copy_(
                    torch.where(valid, scores, 0.0)
                )
            return (
                partials.view(num_tokens * self._kernel_config.top_k, workspace.hidden),
                workspace._unfinalized_weights[:num_tokens],
                workspace._unfinalized_route_map[:num_tokens],
            )
        finally:
            workspace._staging_inputs = None
            workspace._live_fc1_alpha = None
            workspace._live_fc2_alpha = None
            workspace._live_fc1_norm_const = None
