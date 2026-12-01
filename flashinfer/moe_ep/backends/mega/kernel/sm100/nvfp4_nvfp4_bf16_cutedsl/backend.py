"""CuTeDSL NVFP4 mega-MoE kernel backend.

The fused kernel consumes NVFP4 expert weights in kernel-ready layout (packed
weights + atom-swizzled scale factors). ``MoEWeightPack`` supplies canonical
bf16 ``w13``/``w2`` by default; ``preprocess_weights()`` quantizes and swizzles
them. Pass pre-quantized NVFP4 weights via ``w13``/``w2`` + ``w13_scale``/``w2_scale``
to skip re-quantization.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from ......config import BootstrapConfig, FinalizeMode, FleetParams
from ......core.kernel.base import MegaKernelBackend
from ......core.kernel.registry import register_mega_kernel
from ......core.runtime import nvfp4_cutedsl_runtime_requirements
from ......core.validation.common import (
    MoEEpConfigError,
    validate_mega_arch,
    validate_mega_fleet_params,
)
from ......weights import MoEWeightPack
from ..ep_tuning import BlackwellEpTuningMixin
from .config import Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
from .staging import (
    stage_mega_moe_inputs,
    validate_fc1_activation_per_token_scale,
    validate_nvfp4_forward_inputs,
)
from .weights import (
    TransformedMegaWeights,
    preprocess_mega_weights,
    validate_transformed_mega_weights,
)

from flashinfer.moe_ep.backends.mega.kernel.sm100.common.activation_batch_invariant import (
    batch_invariant_variant_kwargs,
)

if TYPE_CHECKING:
    from ......tensors import MoEEpTensors


def _resolve_gate_up_clamp(
    config: Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
) -> float | None:
    if config.gate_up_clamp is not None:
        return config.gate_up_clamp
    return config.activation_clamp


def _cake_reducer_supported(k, fleet_params: FleetParams) -> bool:
    from flashinfer.jit.cake_megamoe_topk_reduce import supports_device

    return (
        fleet_params.max_tokens_per_rank in (256, 4096)
        and fleet_params.token_hidden_size == 4096
        and k.top_k == 6
        and not k.enable_in_kernel_fc2_reduce
        and k.combine_dtype == "bf16"
        and k.apply_routing_weights_before_fc2
        and supports_device()
    )


@register_mega_kernel("sm100_nvfp4_nvfp4_bf16_cutedsl_legacy")
class Nvfp4CutedslMegaKernelBackend(BlackwellEpTuningMixin, MegaKernelBackend):
    supports_output_view = True

    def __init__(self, config: Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig) -> None:
        """Initialize the retained legacy NVFP4 implementation."""
        super().__init__(config)
        if config.kernel_variant != "inference":
            raise MoEEpConfigError(
                "NVFP4 GenPhase requires kernel_name='sm100_nvfp4_nvfp4_bf16_cutedsl'."
            )
        self._kernel_config: Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig = config
        if config.batch_invariant:
            from ..common.nvfp4_batch_invariant import nvfp4_batch_invariant_arch

            self._arithmetic_arch = nvfp4_batch_invariant_arch()
        self.supports_unfinalized_output = config.finalize_mode is FinalizeMode.NONE
        self._thunk_states: dict[tuple, tuple] = {}
        # knobs="auto": tune at the first compute() (weights + staged inputs
        # exist there), then keep the winner for the session.
        self._autotune_pending = config.knobs == "auto"
        if self._autotune_pending:
            import warnings

            warnings.warn(
                "knobs='auto' runs a COLLECTIVE multi-minute compile+timing "
                "sweep at the first forward — never use it inside a serving "
                "engine. Tune offline instead (python -m flashinfer.moe_ep.tune"
                "); winners persist in the knob cache and knobs='cache' then "
                "resolves them with a pure lookup.",
                UserWarning,
                stacklevel=3,
            )

    @classmethod
    def kernel_name(cls) -> str:
        return "sm100_nvfp4_nvfp4_bf16_cutedsl_legacy"

    def runtime_requirements(self, bootstrap: BootstrapConfig) -> frozenset[str]:
        return nvfp4_cutedsl_runtime_requirements(bootstrap)

    def validate_init(
        self,
        bootstrap: BootstrapConfig,
        fleet_params: FleetParams,
    ) -> None:
        validate_mega_arch()
        if self._kernel_config.batch_invariant:
            from ..common.nvfp4_batch_invariant import (
                nvfp4_batch_invariant_arch,
                validate_nvfp4_batch_invariant,
            )

            self._arithmetic_arch = nvfp4_batch_invariant_arch()
            validate_nvfp4_batch_invariant(
                self._kernel_config, arch=self._arithmetic_arch
            )
        validate_mega_fleet_params(
            fleet_params,
            bootstrap.world_size,
            intermediate_size=self._kernel_config.intermediate_size,
            top_k=self._kernel_config.top_k,
            # cutedsl tiles are tail-safe (ceil-div + predicated epilogue);
            # the binding bound is TMA row alignment, not the dg SF word.
            alignment=64,
        )
        if (
            self._kernel_config.finalize_mode is FinalizeMode.CAKE
            and not self._cake_reducer_supported(fleet_params)
        ):
            raise ValueError(
                "finalize_mode=CAKE requires a supported device, "
                "max_tokens_per_rank in (256, 4096), hidden=4096, top_k=6, "
                "enable_in_kernel_fc2_reduce=False, combine_dtype='bf16' and "
                "apply_routing_weights_before_fc2=True."
            )

    def preprocess_weights(
        self,
        weights: MoEWeightPack,
        fleet_params: FleetParams,
    ) -> TransformedMegaWeights:
        return preprocess_mega_weights(
            weights,
            intermediate_size=self._kernel_config.intermediate_size,
            hidden_size=fleet_params.token_hidden_size,
            gate_up_clamp=_resolve_gate_up_clamp(self._kernel_config),
            activation_clamp=self._kernel_config.activation_clamp,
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
            world_size=self.ep_world_size,
            num_experts=fleet_params.num_experts,
        )

    supports_live_token_tuning = True
    _knob_cache_module = (
        "flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.knob_cache"
    )

    def _tuning_key(self, fleet_params: FleetParams) -> dict[str, Any]:
        k = self._kernel_config
        from ..common.nvfp4_batch_invariant import NVFP4_BATCH_INVARIANT_VERSION

        return dict(
            dtype="nvfp4",
            world_size=self.ep_world_size,
            hidden=fleet_params.token_hidden_size,
            intermediate=2 * k.intermediate_size,
            num_experts=fleet_params.num_experts,
            topk=k.top_k,
            max_tokens=fleet_params.max_tokens_per_rank,
            combine_dtype=k.combine_dtype,
            enable_in_kernel_fc2_reduce=k.enable_in_kernel_fc2_reduce,
            apply_routing_weights_before_fc2=k.apply_routing_weights_before_fc2,
            use_custom_finalize=self._finalize_mode(fleet_params)
            in (FinalizeMode.NONE, FinalizeMode.CAKE),
            batch_invariant=k.batch_invariant,
            batch_invariant_version=NVFP4_BATCH_INVARIANT_VERSION
            if k.batch_invariant
            else None,
            gate_up_clamp=_resolve_gate_up_clamp(k),
            input_norm_const=k.input_norm_const,
            **(batch_invariant_variant_kwargs(k) if k.batch_invariant else {}),
        )

    def _workspace_knobs(self, fleet_params):
        from ..common.nvfp4_batch_invariant import (
            nvfp4_batch_invariant_default_knobs,
            validate_nvfp4_batch_invariant,
        )

        selected = super()._workspace_knobs(fleet_params)
        if not self._kernel_config.batch_invariant:
            return selected
        if selected is None:
            selected = nvfp4_batch_invariant_default_knobs("legacy")
            if self._kernel_config.combine_dtype != "bf16":
                selected["token_back_mode"] = "reuse_dispatch_warps"
        validate_nvfp4_batch_invariant(
            self._kernel_config,
            selected,
            implementation="legacy",
            arch=self._arithmetic_arch,
        )
        return selected

    def batch_invariant_fingerprint(self, fleet_params):
        if not self._kernel_config.batch_invariant:
            return None
        from ..common.nvfp4_batch_invariant import (
            nvfp4_batch_invariant_fingerprint,
            validate_nvfp4_batch_invariant,
        )

        validate_nvfp4_batch_invariant(
            self._kernel_config,
            self._workspace_knobs(fleet_params),
            arch=self._arithmetic_arch,
        )
        return nvfp4_batch_invariant_fingerprint(
            self._kernel_config,
            hidden=fleet_params.token_hidden_size,
            num_experts=fleet_params.num_experts,
            arch=self._arithmetic_arch,
            public_inputs=True,
        )

    def _allocate_workspace(self, fleet_params: FleetParams) -> Any:
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
            get_symm_buffer_for_mega_moe,
        )
        from ..common.nvfp4_batch_invariant import nvfp4_batch_invariant_metadata

        k = self._kernel_config
        fp = fleet_params
        mode = self._finalize_mode(fleet_params)
        workspace = get_symm_buffer_for_mega_moe(
            fp.num_experts,
            fp.max_tokens_per_rank,
            k.top_k,
            fp.token_hidden_size,
            2 * k.intermediate_size,
            self.ep_rank,
            self.ep_world_size,
            **nvfp4_batch_invariant_metadata(k),
            gate_up_clamp=_resolve_gate_up_clamp(k),
            swiglu_alpha=k.swiglu_alpha,
            swiglu_beta=k.swiglu_beta,
            activation_clamp=k.activation_clamp,
            activation=k.activation,
            situ_beta=k.situ_beta,
            situ_linear_beta=k.situ_linear_beta,
            apply_routing_weights_before_fc2=k.apply_routing_weights_before_fc2,
            enable_in_kernel_fc2_reduce=k.enable_in_kernel_fc2_reduce,
            use_custom_finalize=mode in (FinalizeMode.NONE, FinalizeMode.CAKE),
            use_persistent_finalize_kernel=mode is FinalizeMode.PERSISTENT,
            num_valid_tokens_tensor=k.num_valid_tokens_tensor,
            combine_dtype=k.combine_dtype,
            fc1_alpha=k.fc1_alpha,
            fc2_alpha=k.fc2_alpha,
            fc1_norm_const=k.fc1_norm_const,
            enable_fc1_activation_per_token_scale=(
                k.enable_fc1_activation_per_token_scale
            ),
            knobs=self._workspace_knobs(fleet_params),
        )
        workspace._epilogue_default_ones = torch.ones_like(workspace.fc1_alpha)
        if mode is FinalizeMode.NONE:
            workspace._unfinalized_route_map = torch.arange(
                fp.max_tokens_per_rank * k.top_k,
                dtype=torch.int32,
                device=workspace.topk_idx.device,
            ).view(fp.max_tokens_per_rank, k.top_k)
            workspace._unfinalized_weights = (
                torch.ones_like(workspace.topk_weights)
                if workspace._frontend.config.apply_routing_weights_before_fc2
                else (
                    torch.empty_like(workspace.topk_weights)
                    if k.batch_invariant
                    else workspace.topk_weights
                )
            )
        return workspace

    def _finalize_mode(self, fleet_params: FleetParams) -> FinalizeMode:
        k = self._kernel_config
        if k.finalize_mode is not FinalizeMode.AUTO:
            return k.finalize_mode
        if self._cake_reducer_supported(fleet_params):
            return FinalizeMode.CAKE
        if k.num_valid_tokens_tensor is not None:
            return FinalizeMode.PERSISTENT
        return FinalizeMode.DEFAULT

    def _uses_native_topk_reduce(self, fleet_params: FleetParams) -> bool:
        return self._finalize_mode(fleet_params) is FinalizeMode.CAKE

    def _cake_reducer_supported(self, fleet_params: FleetParams) -> bool:
        return not self._kernel_config.batch_invariant and _cake_reducer_supported(
            self._kernel_config, fleet_params
        )

    def validate_forward(
        self,
        t: "MoEEpTensors",
        fleet_params: FleetParams,
        *,
        quantize_input: bool,
    ) -> None:
        validate_nvfp4_forward_inputs(
            t.hidden_states,
            t.topk_ids,
            t.topk_weights,
            fleet_params,
            top_k=self._kernel_config.top_k,
            quantize_input=quantize_input,
            scales=t.scales,
        )
        validate_fc1_activation_per_token_scale(
            t.fc1_activation_per_token_scale,
            num_tokens=t.hidden_states.shape[0],
            enabled=self._kernel_config.enable_fc1_activation_per_token_scale,
        )

    def stage_inputs(
        self,
        t: "MoEEpTensors",
        workspace: Any,
        *,
        quantize_input: bool,
    ) -> None:
        num_tokens = t.hidden_states.shape[0]
        # The layer runs validate_forward() only for the first forward of a
        # workspace (later forwards are gated on a stable input signature that
        # does not cover this optional tensor).  Presence and metadata of the
        # per-token scale are per-forward facts -- a forward that omits it
        # would otherwise silently reuse the previous batch's scales -- so
        # re-check them here on every staging.  Metadata only; no device work.
        validate_fc1_activation_per_token_scale(
            t.fc1_activation_per_token_scale,
            num_tokens=num_tokens,
            enabled=self._kernel_config.enable_fc1_activation_per_token_scale,
        )
        if quantize_input:
            stage_mega_moe_inputs(
                t.hidden_states,
                t.topk_weights,
                t.topk_ids,
                workspace.x,
                workspace.x_sf,
                workspace.topk_idx,
                workspace.topk_weights,
                norm_const=self._kernel_config.input_norm_const,
                batch_invariant=self._kernel_config.batch_invariant,
            )
        else:
            from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
                Nvfp4BlockSize,
                ceil_div,
                round_up,
            )

            hidden = workspace.hidden
            hidden_sf_cols = ceil_div(hidden, Nvfp4BlockSize)
            hidden_sf_cols_padded = round_up(hidden_sf_cols, 4)

            workspace.x[:num_tokens].copy_(t.hidden_states)
            assert t.scales is not None
            workspace.x_sf[:num_tokens].zero_()
            workspace.x_sf[:num_tokens, :hidden_sf_cols].copy_(
                t.scales[:num_tokens, :hidden_sf_cols]
            )
            if t.scales.shape[1] >= hidden_sf_cols_padded:
                workspace.x_sf[
                    :num_tokens, hidden_sf_cols:hidden_sf_cols_padded
                ].zero_()
            workspace.topk_idx[:num_tokens].copy_(t.topk_ids)
            workspace.topk_weights[:num_tokens].copy_(t.topk_weights)
            capacity = workspace.x.shape[0]
            if num_tokens < capacity:
                workspace.topk_idx[num_tokens:capacity].fill_(-1)
            from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
                note_staged_tokens,
            )

            note_staged_tokens(workspace.topk_idx, num_tokens)

        destinations = []
        sources = []
        for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const"):
            source = getattr(t, name)
            if source is None:
                source = getattr(self._kernel_config, name)
            destination = getattr(workspace, name)
            if source is None:
                source = workspace._epilogue_default_ones
            if isinstance(source, (int, float)):
                destination.fill_(source)
            else:
                # Workspace scalars own their storage; per-call overrides must
                # never overwrite the caller's configuration defaults.
                destinations.append(destination)
                sources.append(source)
        if t.fc1_activation_per_token_scale is not None:
            # Validated above (shape (num_tokens,), fp32, enabled); only the live
            # [:num_tokens] rows of the per-token plane are staged.  Strided
            # sources are fine here: copy_ honours the source stride and the
            # workspace plane is contiguous.
            destinations.append(workspace.fc1_activation_per_token_scale[:num_tokens])
            sources.append(t.fc1_activation_per_token_scale)
        if sources:
            # Workspace aliases preserve the ordering of the individual copies.
            if any(
                torch._C._overlaps(source, destination)
                for source in sources
                for destination in destinations
            ):
                for destination, source in zip(destinations, sources, strict=True):
                    destination.copy_(source)
            else:
                # Batch the common contiguous CUDA copies into one launch.
                torch._foreach_copy_(destinations, sources)

    def validate_capture_ready(
        self,
        workspace: Any,
        transformed_weights: TransformedMegaWeights,
    ) -> None:
        frontend = workspace._frontend
        mega = frontend._mega
        if mega is None or mega.compiled is None:
            raise RuntimeError(
                "MegaMoE workspace is not warmed for CUDA graph capture; "
                "call layer.warmup(..., workspace=workspace) first"
            )
        if frontend.config.use_custom_finalize and not self.supports_unfinalized_output:
            from flashinfer.jit.cake_megamoe_topk_reduce import (
                is_cake_megamoe_topk_reduce_module_loaded,
            )

            if not is_cake_megamoe_topk_reduce_module_loaded():
                raise RuntimeError(
                    "MegaMoE terminal reducer is not warmed for CUDA graph capture; "
                    "call layer.warmup(..., workspace=workspace) first"
                )
        # Materialize the thunk for the current capture stream before staging
        # mutates workspace buffers or records any graph node.
        self._prepared_thunk_state(workspace, transformed_weights)

    @staticmethod
    def _mega_inputs(
        workspace: Any,
        transformed_weights: TransformedMegaWeights,
    ) -> Any:
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
            MegaMoENvfp4Inputs,
        )

        return MegaMoENvfp4Inputs(
            activation=workspace.x,
            activation_sf=workspace.x_sf,
            topk_idx=workspace.topk_idx,
            topk_weights=workspace.topk_weights,
            fc1_weight=transformed_weights[0][0],
            fc1_weight_sf=transformed_weights[0][1],
            fc2_weight=transformed_weights[1][0],
            fc2_weight_sf=transformed_weights[1][1],
            fc1_alpha=workspace.fc1_alpha,
            fc2_alpha=workspace.fc2_alpha,
            fc1_norm_const=workspace.fc1_norm_const,
            output_activation=workspace.output_activation,
            fc1_activation_per_token_scale=workspace.fc1_activation_per_token_scale,
            num_valid_tokens=workspace.num_valid_tokens,
        )

    def _prepared_thunk_state(
        self,
        workspace: Any,
        transformed_weights: TransformedMegaWeights,
    ) -> tuple:
        kcfg = self._kernel_config
        fe = workspace._frontend
        fe.set_swiglu_params(kcfg.swiglu_alpha, kcfg.swiglu_beta)
        clamp = _resolve_gate_up_clamp(kcfg)
        if clamp is not None:
            fe.set_gate_up_clamp(clamp)
        mega = fe._mega
        stream = torch.cuda.current_stream().cuda_stream
        weight_identity = tuple(
            id(tensor) for transformed in transformed_weights for tensor in transformed
        )
        key = (
            id(workspace),
            weight_identity,
            id(mega.compiled) if mega is not None and mega.compiled else None,
            stream,
        )
        state = self._thunk_states.get(key)
        if state is None or key[2] is None:
            # A pooled frontend can be recompiled by another layer. Release
            # thunks retaining the old compiled session and its freed scratch.
            self._thunk_states = {
                cached_key: cached_state
                for cached_key, cached_state in self._thunk_states.items()
                if cached_key[0] != key[0] or cached_key[2] == key[2]
            }
            inputs = self._mega_inputs(workspace, transformed_weights)
            # Full validation happens inside make_launch_thunk's
            # _prepare_launch_inputs (run()'s slow-path validator).
            thunk = fe.make_launch_thunk(inputs)
            mega = fe._mega
            assert mega is not None and mega.compiled is not None
            key = (key[0], key[1], id(mega.compiled), stream)
            state = (key, thunk, workspace.output_activation)
            self._thunk_states[key] = state
        return state

    def compute(
        self,
        workspace: Any,
        transformed_weights: TransformedMegaWeights,
        *,
        output: torch.Tensor | None,
    ) -> torch.Tensor:
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
            staged_tokens,
        )

        if self.supports_unfinalized_output:
            raise ValueError("finalize_mode=NONE requires compute_unfinalized()")
        if output is not None:
            num_tokens = output.shape[0]
        else:
            if self._autotune_pending:
                raise ValueError(
                    "compute(output=None) is incompatible with knobs='auto' "
                    "(the autotune sweep needs a caller output buffer)"
                )
            staged = staged_tokens(workspace.topk_idx)
            if staged is None:
                raise ValueError(
                    "compute(output=None) requires stage_inputs() to have "
                    "staged this workspace first"
                )
            num_tokens = staged

        kcfg = self._kernel_config
        if self._autotune_pending:
            # COLLECTIVE: every EP rank reaches this first compute() together,
            # so the candidate sweep stays in lockstep (see shim/autotune.py).
            from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
                autotune_nvfp4_mega_moe,
            )

            self._autotune_winner = autotune_nvfp4_mega_moe(
                output,
                transformed_weights[0],
                transformed_weights[1],
                workspace,
                num_tokens=num_tokens,
                swiglu_alpha=kcfg.swiglu_alpha,
                swiglu_beta=kcfg.swiglu_beta,
                gate_up_clamp=_resolve_gate_up_clamp(kcfg),
                activation_clamp=kcfg.activation_clamp,
            )
            # Cleared only on success: if the collective tune raises, a retried
            # compute() re-attempts it (all ranks fail together, so lockstep holds).
            self._autotune_pending = False
        # Steady-state launch thunk: nvfp4_mega_moe re-validates, re-resolves
        # the clamp, and rebuilds the 12-field inputs bundle on every call.
        # Build once per (workspace, weights, compiled-session, STREAM) and
        # reuse. The stream is part of the key because the thunk's launch
        # kwargs bind it at build time — a graph capture runs on a capture
        # stream and must get its own thunk or the kernel launch escapes the
        # graph. A knobs/activation change nulls the compiled session,
        # changing the key and forcing a rebuild through the validated path.
        state = self._prepared_thunk_state(workspace, transformed_weights)
        key, thunk, out_buf = state
        reducer_state = None
        if workspace._frontend.config.use_custom_finalize:
            partials, workspace_root, _region = (
                workspace._frontend.custom_finalize_workspace()
            )
            # Resolve/load the native module and borrowed view before the
            # upstream launch.  The terminal interval below must contain only
            # the two same-stream device launches—no lazy compilation,
            # allocation, copy, event, or synchronization.
            from flashinfer.jit.cake_megamoe_topk_reduce import (
                get_cake_megamoe_topk_reduce_module,
            )

            reducer_state = (
                get_cake_megamoe_topk_reduce_module(partials.device),
                partials,
                workspace_root,
                key[3],
            )
        thunk()
        if reducer_state is not None:
            reducer, partials, workspace_root, stream = reducer_state
            reducer.run(partials, out_buf, num_tokens, stream)
            del workspace_root
        if output is not None:
            output.copy_(out_buf[:num_tokens])
            return output
        # Zero-copy: the caller consumes the [:n] view under stream ordering
        # (valid until the next launch on this session's buffers).
        return out_buf[:num_tokens]

    def compute_unfinalized(
        self,
        workspace: Any,
        transformed_weights: TransformedMegaWeights,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
            staged_tokens,
        )

        if not self.supports_unfinalized_output:
            raise ValueError("compute_unfinalized() requires finalize_mode=NONE")
        num_tokens = staged_tokens(workspace.topk_idx)
        if num_tokens is None:
            raise ValueError("compute_unfinalized() requires stage_inputs() first")
        _, thunk, _ = self._prepared_thunk_state(workspace, transformed_weights)
        partials, _workspace_root, _region = (
            workspace._frontend.custom_finalize_workspace()
        )
        top_k, hidden = partials.shape[1:]
        gemm2_permuted = partials[:num_tokens].view(num_tokens * top_k, hidden)
        weights = workspace._unfinalized_weights[:num_tokens]
        expanded_idx_to_permuted_idx = workspace._unfinalized_route_map[:num_tokens]
        if self._kernel_config.batch_invariant:
            weights = workspace._unfinalized_weights[:num_tokens]
            if self._kernel_config.apply_routing_weights_before_fc2:
                weights.fill_(1.0)
            else:
                weights.copy_(workspace.topk_weights[:num_tokens])
            weights.masked_fill_(
                (workspace.topk_idx[:num_tokens] < 0)
                | (workspace.topk_idx[:num_tokens] >= workspace.num_total_experts),
                0,
            )
        # The full-capacity communication launch is required even for T=0.
        thunk()
        return gemm2_permuted, weights, expanded_idx_to_permuted_idx

    def _workspace_pool_key(self, fleet_params: FleetParams) -> Any:
        k = self._kernel_config
        if k.knobs == "auto":
            # Autotune retunes (and recompiles) the workspace's shared
            # frontend at first compute; give each session its own buffer.
            return None
        import torch

        from ......core.kernel.workspace_pool import epilogue_pool_key, knobs_pool_key

        fp = fleet_params
        return (
            "sm100_nvfp4_nvfp4_bf16_cutedsl",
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
            2 * k.intermediate_size,
            _resolve_gate_up_clamp(k),
            k.swiglu_alpha,
            k.swiglu_beta,
            k.activation,
            k.situ_beta,
            k.situ_linear_beta,
            k.apply_routing_weights_before_fc2,
            k.enable_in_kernel_fc2_reduce,
            self._finalize_mode(fleet_params),
            epilogue_pool_key(k.num_valid_tokens_tensor),
            k.combine_dtype,
            epilogue_pool_key(k.fc1_alpha),
            epilogue_pool_key(k.fc2_alpha),
            epilogue_pool_key(k.fc1_norm_const),
            k.enable_fc1_activation_per_token_scale,
            knobs_pool_key(self._workspace_knobs(fleet_params)),
        )

    def _forget_local_workspace_state(self, workspace) -> None:
        # Launch thunks close over this backend owner's workspace tensors.
        # Drop them on every release, not only the final pooled release.
        workspace_id = id(workspace)
        self._thunk_states = {
            key: state
            for key, state in self._thunk_states.items()
            if key[0] != workspace_id
        }

    def _forget_workspace_state(self, workspace) -> None:
        # The fused-stage memo is process-global and keys on
        # topk_idx.data_ptr(); evict only before the final physical free.
        import sys

        quant_stage = sys.modules.get(
            "flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.quant_stage"
        )
        topk_idx = getattr(workspace, "topk_idx", None)
        if quant_stage is not None and topk_idx is not None:
            quant_stage.forget_staged_tokens(topk_idx)
