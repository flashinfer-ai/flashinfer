# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Workspace-local v2 selection for retained Blackwell frontends."""

from __future__ import annotations

from copy import deepcopy

from .....core.tuning_state import (
    AutoTuningState,
    prepared_for_serving,
    record_prepared,
)
from .ep_tuning import BlackwellEpTuningMixin, _legacy_knobs


def tuning_context():
    from flashinfer.autotuner import AutoTuner
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.tuning_protocol import (
        NAMESPACE,
        validate_context,
    )

    context = AutoTuner.get().protocol_context(NAMESPACE)
    validate_context(context)
    return context


def tuning_identity(context, workspace, num_tokens=None, output_mode=None):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.tuning_protocol import (
        measurement_settings,
    )

    return (
        context.cache_identity,
        measurement_settings(
            context,
            graph=type(workspace._frontend.config).__name__ == "MegaMoEBf16Nvfp4Config",
        ),
        num_tokens,
        output_mode,
    )


def needs_selection(workspace, context, num_tokens=None, output_mode=None):
    state = workspace._tuning_state
    if state.cache_identity != context.cache_identity:
        return True
    if context.tuning_enabled:
        expected = tuning_identity(context, workspace, num_tokens, output_mode)
        tuned = state.tuned_identity
        return (
            tuned is None
            or len(tuned) != len(expected)
            or tuned[:2] != expected[:2]
            or (num_tokens is not None and tuned[2] != num_tokens)
            or (output_mode is not None and tuned[3] != output_mode)
        )
    return state.winner is None and state.lookup_scope != (
        context.scope,
        context.cache_identity,
    )


class RetainedBlackwellTuningMixin(BlackwellEpTuningMixin):
    supports_auto_workspaces = True

    def _workspace_knobs(self, fleet_params):
        if self._config.knobs != "auto":
            return super()._workspace_knobs(fleet_params)
        # Selection owns all disk lookup; allocation needs a cache-free fallback.
        return self._tuning_cache().resolve_knobs(
            **self._tuning_key(fleet_params),
            live_tokens=fleet_params.tuning_live_tokens,
            use_cache=False,
        )[0]

    def prepare_workspace(self, bootstrap, fleet_params):
        workspace = super().prepare_workspace(bootstrap, fleet_params)
        if self._config.knobs == "auto" and not hasattr(workspace, "_tuning_state"):
            workspace._tuning_state = AutoTuningState(
                initial_knobs=_legacy_knobs(workspace._frontend.config),
            )
        return workspace

    def get_tuned_knobs(self, workspace=None):
        state = getattr(workspace, "_tuning_state", None)
        if state is None or state.winner is None:
            raise RuntimeError(
                "MegaMoE has no completed automatic tuning result for this workspace; "
                "warm it up with knobs='auto' in an autotune_v2() context first"
            )
        return deepcopy(state.winner)

    def coordinate_workspace_replacement(
        self, workspace, *, num_tokens=None, output_mode=None
    ):
        import torch

        if self._config.knobs != "auto":
            return False
        context, state = tuning_context(), workspace._tuning_state
        if state.selection_failed:
            raise RuntimeError(
                "Create another workspace after failed MegaMoE selection"
            )
        if prepared_for_serving(state, context):
            return False
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            if state.cache_identity != context.cache_identity:
                raise RuntimeError(
                    "Warm up retained Blackwell selection after changing the cache or measurement policy, before CUDA graph capture"
                )
            return False
        replace = (
            state.graph_captured
            and needs_selection(workspace, context, num_tokens, output_mode)
            and (
                context.tuning_enabled or state.cache_identity != context.cache_identity
            )
        )
        if self.ep_world_size > 1:
            import torch.distributed as dist

            decisions = [None] * self.ep_world_size
            dist.all_gather_object(
                decisions, (context.tuning_enabled, replace), group=self.ep_comm_group
            )
            if any(enabled != context.tuning_enabled for enabled, _ in decisions):
                raise ValueError(
                    "EP ranks disagree on whether MegaMoE tuning is enabled"
                )
            replace = any(value for _, value in decisions)
        return replace

    def _select_retained_knobs(
        self, workspace, weights, output, num_tokens, *, force_tune=False
    ):
        if self._config.knobs != "auto" and not force_tune:
            return
        import torch
        import torch.distributed as dist
        from flashinfer.autotuner import AutoTuner
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.tuning_protocol import (
            NAMESPACE,
        )

        context = AutoTuner.get().protocol_context(NAMESPACE, force_tune=force_tune)
        state = workspace._tuning_state
        if state.selection_failed:
            raise RuntimeError(
                "Create another workspace after failed MegaMoE selection"
            )
        capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        if prepared_for_serving(state, context):
            if capturing:
                state.graph_captured = True
            return
        select = force_tune or needs_selection(
            workspace, context, num_tokens, "view" if output is None else "copy"
        )
        if capturing:
            if state.cache_identity != context.cache_identity or (
                context.tuning_enabled and select
            ):
                raise RuntimeError(
                    "Warm up pending retained Blackwell autotuning before CUDA graph capture"
                )
            state.graph_captured = True
            return
        if self.ep_world_size > 1:
            decisions = [None] * self.ep_world_size
            dist.all_gather_object(
                decisions, (context.tuning_enabled, select), group=self.ep_comm_group
            )
            if any(enabled != context.tuning_enabled for enabled, _ in decisions):
                raise ValueError(
                    "EP ranks disagree on whether MegaMoE tuning is enabled"
                )
            select = any(value for _, value in decisions)
        if not select:
            record_prepared(state, context)
            return
        if state.graph_captured:
            if context.tuning_enabled or (context.skipped and state.winner is not None):
                raise RuntimeError(
                    "Create another automatic workspace before changing a captured explicit workspace"
                )
            record_prepared(state, context)
            return
        self._run_retained_tuner(
            workspace, weights, output, num_tokens, force_tune=force_tune
        )
        record_prepared(state, context)

    def _run_retained_tuner(
        self, workspace, weights, output, num_tokens, *, force_tune
    ):
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe import (
            pre_unification as native,
        )

        cfg = self._config
        clamp = (
            cfg.gate_up_clamp if cfg.gate_up_clamp is not None else cfg.activation_clamp
        )
        extra = {"gate_up_clamp": clamp}
        kind = type(workspace._frontend.config).__name__
        if kind == "MegaMoEBf16Nvfp4Config":
            from flashinfer.moe_ep.kernels.flashinfer.bf16_nvfp4 import (
                autotune_bf16_nvfp4_mega_moe,
            )

            fn = autotune_bf16_nvfp4_mega_moe
            extra.update(swiglu_alpha=cfg.swiglu_alpha, swiglu_beta=cfg.swiglu_beta)
        elif kind == "MegaMoENvfp4Config":
            fn = native.autotune_nvfp4_mega_moe
            extra.update(
                swiglu_alpha=cfg.swiglu_alpha,
                swiglu_beta=cfg.swiglu_beta,
                activation_clamp=cfg.activation_clamp,
            )
            if workspace._frontend.config.use_custom_finalize:
                extra.update(
                    prepare_candidate=lambda *,
                    sync=True: self._prepare_finalized_tuning_launch(
                        workspace, weights, output, num_tokens, sync=sync
                    ),
                    execution_contract={
                        "finalizer": "cake",
                        "output": "view" if output is None else "copy",
                    },
                )
        elif kind == "MegaMoEBf16Config":
            fn = native.autotune_bf16_mega_moe
            extra["activation_clamp"] = cfg.activation_clamp
        else:
            fn = native.autotune_bf16_mxfp8_mega_moe
        return fn(
            output,
            *weights,
            workspace,
            num_tokens=num_tokens,
            process_group=self.ep_comm_group
            if self.ep_world_size > 1
            else self._ep_comm_group,
            force_tune=force_tune,
            **extra,
        )

    def ep_force_tune(self, workspace, tensors, weights, output):
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.autotune import (
            _prepare_collectively,
        )

        if not hasattr(workspace, "_tuning_state"):
            workspace._tuning_state = AutoTuningState(
                initial_knobs=_legacy_knobs(workspace._frontend.config)
            )
        _prepare_collectively(
            lambda: self.stage_inputs(tensors, workspace, quantize_input=True),
            self.ep_world_size,
            self.ep_comm_group if self.ep_world_size > 1 else self._ep_comm_group,
        )
        self._select_retained_knobs(
            workspace, weights, output, tensors.num_tokens, force_tune=True
        )
