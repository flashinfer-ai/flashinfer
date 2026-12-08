"""Automatic tuning shared by the Rubin MegaMoE backend adapters."""

from __future__ import annotations

import dataclasses
from copy import deepcopy
from typing import TYPE_CHECKING, Any, TypeAlias

from .....core.tuning_state import prepared_for_serving, record_prepared

if TYPE_CHECKING:
    import torch

    from flashinfer.autotuner import TuningContext
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.block_scaled import (
        Sm107BlockScaledSymmBuffer,
        TransformedBlockScaledWeights,
    )
    from .mxfp8_mxfp8_bf16_cutedsl.backend import Sm107Mxfp8BlockScaledMegaKernelBackend
    from .nvfp4_nvfp4_bf16_cutedsl.backend import Sm107Nvfp4BlockScaledMegaKernelBackend

    RubinBackend: TypeAlias = (
        Sm107Mxfp8BlockScaledMegaKernelBackend | Sm107Nvfp4BlockScaledMegaKernelBackend
    )


def tuning_context() -> TuningContext:
    from flashinfer.autotuner import AutoTuner
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.tuning_protocol import (
        NAMESPACE,
        validate_context,
    )

    context = AutoTuner.get().protocol_context(NAMESPACE)
    validate_context(context)
    return context


def needs_selection(
    workspace: Sm107BlockScaledSymmBuffer, context: TuningContext
) -> bool:
    state = workspace._tuning_state
    if state.cache_identity != context.cache_identity:
        return True
    if context.tuning_enabled:
        return state.tuned_identity != tuning_identity(context)
    return state.winner is None and state.lookup_scope != (
        context.scope,
        context.cache_identity,
    )


def tuning_identity(context: TuningContext) -> tuple:
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.tuning_measurement import (
        measurement_settings,
    )

    return context.cache_identity, measurement_settings(context)


def coordinate_workspace_replacement(
    backend: RubinBackend, workspace: Sm107BlockScaledSymmBuffer
) -> bool:
    """Agree on replacement before any rank allocates new symmetric storage."""
    import torch

    if backend._kernel_config.knobs != "auto":
        return False
    context = tuning_context()
    state = workspace._tuning_state
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        if state.cache_identity != context.cache_identity:
            raise RuntimeError(
                "Warm up Rubin automatic selection after changing the cache "
                "or measurement policy, before CUDA graph capture."
            )
        return False
    if prepared_for_serving(state, context):
        return False
    replace = (
        state.graph_captured
        and needs_selection(workspace, context)
        and (context.tuning_enabled or state.cache_identity != context.cache_identity)
    )
    if backend.ep_world_size > 1:
        import torch.distributed as dist

        # A rank-local cache invalidation can require replacement on a peer.
        # Even a locally settled workspace must participate in this decision.
        decisions = [(False, False)] * backend.ep_world_size
        dist.all_gather_object(
            decisions, (context.tuning_enabled, replace), group=backend.ep_comm_group
        )
        if any(enabled != context.tuning_enabled for enabled, _ in decisions):
            raise ValueError("EP ranks disagree on whether MegaMoE tuning is enabled")
        replace = any(decision for _, decision in decisions)
    return replace


def get_tuned_knobs(workspace: Sm107BlockScaledSymmBuffer | None) -> dict[str, Any]:
    if workspace is None or workspace._tuning_state.winner is None:
        raise RuntimeError(
            "MegaMoE has no completed automatic tuning result for this workspace; "
            "warm it up with knobs='auto' in an autotune_v2() context first"
        )
    return deepcopy(workspace._tuning_state.winner)


def prepare_auto_configuration(
    backend: RubinBackend,
    workspace: Sm107BlockScaledSymmBuffer,
    weights: tuple[TransformedBlockScaledWeights, TransformedBlockScaledWeights],
    output: torch.Tensor | None,
    num_tokens: int,
) -> None:
    """Select and install cached or tuned knobs, or restore the initial fallback.

    Selection is collective across EP ranks and can replace scratch and output
    storage before capture. Captured explicit workspaces retain their storage.
    """
    if backend._kernel_config.knobs != "auto":
        return
    inputs = getattr(workspace, "_tuning_inputs", None)
    workspace._tuning_inputs = None
    context = tuning_context()
    state = workspace._tuning_state
    if prepared_for_serving(state, context):
        return
    select = needs_selection(workspace, context)
    import torch

    capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    if backend.ep_world_size > 1 and not capturing:
        import torch.distributed as dist

        # A peer may have invalidated its cache even when this rank is settled.
        decisions = [(False, False)] * backend.ep_world_size
        dist.all_gather_object(
            decisions, (context.tuning_enabled, select), group=backend.ep_comm_group
        )
        if any(enabled != context.tuning_enabled for enabled, _ in decisions):
            raise ValueError("EP ranks disagree on whether MegaMoE tuning is enabled")
        select = any(pending for _, pending in decisions)
    if not select:
        record_prepared(state, context)
        return
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
        KNOB_KEYS,
        sm107_candidates,
    )

    cfg = workspace.config
    if state.initial_knobs is None:
        state.initial_knobs = {name: getattr(cfg, name) for name in KNOB_KEYS}
    candidates = sm107_candidates(
        cfg.quant_kind,
        provider=cfg.provider,
        batch_invariant=getattr(cfg, "batch_invariant", False),
        kernel_variant=cfg.kernel_variant,
        allow_in_kernel_fc2_reduce=backend._kernel_config.in_kernel_fc2_reduce
        and cfg.combine_dtype == "bf16",
        combine_dedup=cfg.combine_dedup,
        token_back_mode=cfg.token_back_mode,
        die_aware=getattr(cfg, "die_aware", "off"),
    )
    from .forward_tuning import ForwardExecution

    if inputs is None:
        raise RuntimeError("Stage inputs before automatic Rubin tuning")
    tensors, quantize_input = inputs
    execution = ForwardExecution(
        backend,
        tensors,
        quantize_input=quantize_input,
        output=output,
        shared_weights=getattr(workspace, "_shared_weights", None),
    )
    winner = execution.tune(
        weights[0],
        weights[1],
        workspace,
        num_tokens=num_tokens,
        candidates=candidates,
        process_group=backend.ep_comm_group if backend.ep_world_size > 1 else None,
        force_tune=False,
        install_winner=True,
        allow_nondeterministic=backend._kernel_config.in_kernel_fc2_reduce,
    )
    if winner is None and state.graph_captured:
        # Captured explicit handles retain their prepared configuration.
        record_prepared(state, context)
        return
    if winner is None and state.winner is not None:
        from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.autotune import (
            _prepare_collectively,
        )

        # A miss in another store must not relabel the previous store's winner.
        _prepare_collectively(
            lambda: workspace.install_tuned_knobs(
                state.initial_knobs, weights[0], weights[1]
            ),
            backend.ep_world_size,
            backend.ep_comm_group if backend.ep_world_size > 1 else None,
        )
    state.record_selection(
        winner,
        context.cache_identity,
        tuning_identity(context)
        if winner is not None and context.tuning_enabled
        else None,
    )
    record_prepared(state, context)


def ep_tuning_contract(backend, fleet_params):
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import knob_cache

    cfg = backend._resolved_config(fleet_params)
    return {
        "revision": knob_cache.backend_revision(cfg.provider),
        "quantization": cfg.quant_kind,
        "intermediate": cfg.intermediate,
        "top_k": cfg.num_topk,
        "activation": cfg.activation,
        "gate_up_clamp": cfg.gate_up_clamp,
        "situ_beta": cfg.situ_beta,
        "situ_linear_beta": cfg.situ_linear_beta,
        **({"use_tanh_sigmoid": True} if cfg.use_tanh_sigmoid else {}),
        **(
            {"epilogue_warpgroups": cfg.epilogue_warpgroups}
            if cfg.epilogue_warpgroups != 1
            else {}
        ),
        **(
            {"shared_expert": dataclasses.asdict(cfg.shared_expert)}
            if cfg.shared_expert is not None
            else {}
        ),
        **({"combine_dedup": True} if cfg.combine_dedup else {}),
        "per_token_activation": False,
        "nvfp4_4over6": None,
        "apply_routing_weights_before_fc2": cfg.apply_routing_weights_before_fc2,
        "combine_dtype": cfg.combine_dtype,
        **(
            {
                "batch_invariant_fingerprint": backend.batch_invariant_fingerprint(
                    fleet_params
                )
            }
            if getattr(cfg, "batch_invariant", False)
            else {}
        ),
    }


def ep_selected_config(backend, workspace):
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import KNOB_KEYS

    cfg = workspace.config
    knob_keys = KNOB_KEYS
    if cfg.batch_invariant:
        from ..sm100.common.block_scaled_batch_invariant import (
            block_scaled_batch_invariant_default_knobs,
        )

        implementation = "genphase" if cfg.kernel_variant == "genphase" else "standard"
        knob_keys = tuple(
            block_scaled_batch_invariant_default_knobs(
                cfg, implementation, arch="sm_107"
            )
        )
    return dataclasses.replace(
        backend._kernel_config,
        kernel_variant=cfg.kernel_variant,
        knobs={name: getattr(cfg, name) for name in knob_keys},
    )


def ep_force_tune(backend, workspace, tensors, weights, output):
    from flashinfer.autotuner import AutoTuner
    from .forward_tuning import ForwardExecution
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import sm107_candidates
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.tuning_protocol import (
        NAMESPACE,
        RubinTuningProtocol,
    )

    from .shared_expert import bind_shared_weights

    bind_shared_weights(workspace, weights)
    execution = ForwardExecution(
        backend,
        tensors,
        quantize_input=True,
        output=output,
        shared_weights=getattr(workspace, "_shared_weights", None),
    )
    cfg = workspace.config
    backend.stage_inputs(tensors, workspace, quantize_input=True)
    AutoTuner.get().choose_with_protocol(
        NAMESPACE,
        RubinTuningProtocol(
            output,
            weights[0],
            weights[1],
            workspace,
            num_tokens=tensors.num_tokens,
            candidates=sm107_candidates(
                cfg.quant_kind,
                provider=cfg.provider,
                kernel_variant=cfg.kernel_variant,
                batch_invariant=getattr(cfg, "batch_invariant", False),
                allow_in_kernel_fc2_reduce=backend._kernel_config.in_kernel_fc2_reduce
                and cfg.combine_dtype == "bf16",
                combine_dedup=cfg.combine_dedup,
                token_back_mode=cfg.token_back_mode,
                die_aware=getattr(cfg, "die_aware", "off"),
            ),
            process_group=backend.ep_comm_group if backend.ep_world_size > 1 else None,
            install_winner=True,
            allow_nondeterministic=backend._kernel_config.in_kernel_fc2_reduce,
            make_trial=execution.make_trial,
            execution_contract=execution.contract(),
        ),
        force_tune=True,
    )


def ep_weight_pack(backend, weights):
    import torch
    from .....weights import MoEWeightPack

    intermediate = backend._kernel_config.intermediate_size
    if weights.w13.shape[1] != 2 * intermediate:
        raise ValueError("Gated EP weights must have 2 * intermediate_size FC1 rows")
    return MoEWeightPack(
        torch.cat(
            (weights.w13[:, intermediate:], weights.w13[:, :intermediate]), dim=1
        ),
        weights.w2,
        shared_expert=getattr(weights, "shared_expert", None),
    )
