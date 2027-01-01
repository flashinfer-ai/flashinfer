# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Complete-forward selection between Blackwell MegaMoE variants."""

from __future__ import annotations

import dataclasses
import math
from copy import deepcopy

import torch

from flashinfer.autotuner import TuningResult
from flashinfer.moe_ep.shims._cache_compat import (
    is_native_record,
    normalized_contract,
    previous_variant_contract,
)
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import knob_cache
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.autotune import (
    NoPassingCandidate,
    PreparationFailed,
    _prepare_collectively,
    _sweep_sm100_mega_moe,
)
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.measurement import (
    measurement_settings,
)
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.tuning import (
    knob_keys,
    sm100_genphase_candidates,
    sm100_standard_candidates,
)
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.tuning_protocol import (
    NAMESPACE as NATIVE_NAMESPACE,
    BlackwellTuningProtocol,
    validate_context,
)

from .....config import FinalizeMode
from .....core.selection import Collective, plain, record_key
from .....core.validation.common import MoEEpConfigError
from ..variant_selection import VariantBackend
from .forward_tuning import ForwardExecution

NAMESPACE = "moe_ep.sm100.cutedsl.variants.v1"


def _workspace_type(variant):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
        Sm100BlockScaledSymmBuffer,
        Sm100GenphaseSymmBuffer,
    )

    return (
        Sm100GenphaseSymmBuffer if variant == "genphase" else Sm100BlockScaledSymmBuffer
    )


def _candidates(cfg, live_tokens, *, allow_nondeterministic=False, constraints=None):
    if cfg.kernel_variant == "genphase":
        return sm100_genphase_candidates(
            cfg,
            sm_count=torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count,
            live_tokens=live_tokens,
            constraints=constraints,
        )
    return sm100_standard_candidates(cfg, allow_nondeterministic=allow_nondeterministic)


class BlackwellVariantBackend(VariantBackend):
    supports_shared_expert = True
    variant_namespace = NAMESPACE
    native_namespace = NATIVE_NAMESPACE
    _validate_context = staticmethod(validate_context)
    _measurement_settings = staticmethod(measurement_settings)

    def __init__(self, config, backend_type, *, genphase_pins=None):
        if config.finalize_mode is FinalizeMode.NONE:
            raise MoEEpConfigError(
                "Unfinalized execution requires an explicit kernel_variant"
            )
        if config.kernel_variant == "auto" and any(
            getattr(config, name) is not None
            for name in ("mma_tiler_mnk", "cluster_shape_mn", "schedule_policy")
        ):
            raise MoEEpConfigError(
                "GenPhase geometry overrides require kernel_variant='genphase'"
            )
        super().__init__(config, backend_type)
        # A pinned GenPhase layer searching both variants passes its pins here.
        # They constrain the GenPhase candidates; Standard takes its geometry
        # from knobs and is searched without them.
        self._genphase_pins = dict(genphase_pins or {})

    def _backend(self, variant, knobs="auto"):
        if variant != "genphase" or not self._genphase_pins:
            return super()._backend(variant, knobs)
        backend = self._backend_type(
            dataclasses.replace(
                self._config,
                kernel_variant=variant,
                knobs=deepcopy(knobs),
                **self._genphase_pins,
            )
        )
        backend.bind_ep_bootstrap(self._ep_bootstrap)
        return backend

    def _protocol(
        self, workspace, weights, output, *, install_winner=True, kernel_variant="auto"
    ):
        return _VariantProtocol(
            self,
            workspace,
            weights,
            output,
            install_winner=install_winner,
            kernel_variant=kernel_variant,
        )

    def _eligible(self, fleet, kernel_variant="auto"):
        configs = {}
        variants = (
            ("inference", "genphase") if kernel_variant == "auto" else (kernel_variant,)
        )
        for variant in variants:
            cfg, error = None, None
            try:
                kernel = self._backend(variant)
                # GenPhase's collective configuration check belongs to
                # workspace preparation, after ranks agree on eligibility.
                cfg = (
                    kernel._genphase_config(fleet)
                    if variant == "genphase"
                    else kernel._workspace_config(fleet)
                )
                _workspace_type(variant)._build_kernel(cfg)
            except Exception as exc:
                error = (
                    f"{type(exc).__name__}: {exc}",
                    isinstance(exc, (TypeError, ValueError, NotImplementedError)),
                )
            errors = [error for error in self._gather(error) if error is not None]
            if not errors:
                configs[variant] = cfg
            elif any(not unsupported for _, unsupported in errors):
                raise RuntimeError(f"Blackwell {variant} preparation failed: {errors}")
            elif variant == "inference" or kernel_variant != "auto":
                raise MoEEpConfigError(f"Blackwell {variant} is unsupported: {errors}")
        return configs


class _VariantProtocol:
    def __init__(
        self,
        backend,
        owner,
        weights,
        output,
        *,
        candidates=None,
        warmup_iters=8,
        timed_iters=32,
        calls_per_sample=8,
        install_winner=True,
        kernel_variant="auto",
    ):
        if owner.tensors is None:
            raise RuntimeError("Stage inputs before selecting a variant")
        self.backend = backend
        self.owner = owner
        self.weights = weights
        self.output = output
        self.tensors = owner.tensors
        self.candidates = candidates
        self.warmup_iters = warmup_iters
        self.timed_iters = timed_iters
        self.calls_per_sample = calls_per_sample
        self.install_winner = install_winner
        self.kernel_variant = kernel_variant
        self.collective = Collective(backend._ep_bootstrap)
        self.constraints = (
            owner.kernel._genphase_constraints()
            if kernel_variant == "genphase"
            else dict(getattr(backend, "_genphase_pins", None) or {})
        )

    def _constraints(self, variant):
        return self.constraints if variant == "genphase" else {}

    def _execution(self, kernel):
        return ForwardExecution(
            kernel,
            self.tensors,
            quantize_input=self.owner.quantize_input,
            output=self.output,
        )

    def _execution_contract(self, execution, variant="genphase"):
        contract = execution.contract()
        if constraints := self._constraints(variant):
            contract["genphase_constraints"] = plain(constraints)
        return contract

    def _compatible(self, record, contract, configs, measurement, context):
        if (
            not isinstance(record, dict)
            or not is_native_record(record)
            or record.get("contract") != contract
        ):
            return False
        if context.tuning_enabled and record.get("measurement") != measurement:
            return False
        variant = record.get("variant")
        if not isinstance(variant, str) or variant not in configs:
            return False
        try:
            knobs = knob_cache._decode(
                record, configs[variant], self._constraints(variant)
            )
            allow_ikr = (
                variant == "inference"
                and contract["execution"]["allow_nondeterministic"]
            )
            if knobs is None or (
                knobs.get("reduce_topk_in_kernel", False) and not allow_ikr
            ):
                return False
            inner = record.get("knob_record")
            if inner is not None:
                key = contract["kernels"][variant]
                layouts = contract["execution"]["layouts"]
                if not self._constraints(variant):
                    # The native search of a variant without pins recorded its
                    # layouts without them; the outer identity keeps them.
                    layouts = [
                        {
                            name: value
                            for name, value in layout.items()
                            if name != "genphase_constraints"
                        }
                        for layout in layouts
                    ]
                if (
                    not isinstance(inner, dict)
                    or not is_native_record(inner)
                    or contract["native_skipped"]
                    or any(inner.get(name) != value for name, value in key.items())
                    or inner.get("timing_boundary") != "complete_forward"
                    or inner.get("protocol_contract")
                    != {"kernel": key, "execution": layouts}
                    or inner.get("live_tokens") != max(contract["inputs"])
                    or knob_cache.allows_nondeterministic(inner) != allow_ikr
                    or knob_cache._decode(inner, configs[variant]) != knobs
                    or not math.isfinite(inner["p50_us"])
                    or inner["p50_us"] <= 0
                ):
                    return False
            _workspace_type(variant)._build_kernel(
                dataclasses.replace(configs[variant], **knobs)
            )
        except Exception:
            # Every rank must report whether it can use this saved configuration.
            return False
        return True

    def _install(self, record, configs):
        variant = record["variant"]
        kernel = self.backend._backend(
            variant, knob_cache._decode(record, configs[variant])
        )
        workspace = kernel._allocate_workspace(self.owner.fleet)
        try:
            _prepare_collectively(
                lambda: kernel.ep_prepare_fixed(workspace, self.weights),
                self.collective.world,
                self.collective.group,
            )
        except PreparationFailed:
            workspace.destroy()
            raise
        self.owner.kernel.destroy(self.owner.workspace)
        self.owner.kernel, self.owner.workspace = kernel, workspace

    def _restore_fallback(self, context):
        owner, backend = self.owner, self.backend
        state = owner._tuning_state
        if state.winner is not None:
            replacement = backend._allocate_workspace(owner.fleet)
            owner.kernel.destroy(owner.workspace)
            owner.kernel, owner.workspace = replacement.kernel, replacement.workspace
        identity = backend._cache_identity(context)
        state.record_selection(None, identity, None)
        state.lookup_scope = context.scope, identity
        return TuningResult(None)

    def _measure_variant(self, variant, native, live_tokens, measurement):
        backend, owner = self.backend, self.owner
        kernel = backend._backend(variant)
        workspace = kernel._allocate_workspace(owner.fleet)
        cfg = workspace.config
        execution = self._execution(kernel)

        def prepare_inputs():
            execution.prepare_trial_output()
            kernel.stage_inputs(
                self.tensors, workspace, quantize_input=owner.quantize_input
            )
            if cfg.shared_expert is not None:
                workspace.bind_shared_weights(self.weights.shared)

        try:
            _prepare_collectively(
                prepare_inputs, self.collective.world, self.collective.group
            )
        except PreparationFailed:
            workspace.destroy()
            raise
        counts = dict(
            num_tokens=self.tensors.num_tokens,
            warmup_iters=self.warmup_iters,
            timed_iters=self.timed_iters,
            calls_per_sample=self.calls_per_sample,
            process_group=self.collective.group,
            make_trial=execution.make_trial,
        )
        allow_nondeterministic = (
            variant == "inference" and backend._config.enable_in_kernel_fc2_reduce
        )
        knob_record = None
        try:
            if native.skipped:
                # Still compare the two heuristic variants when inner tuning is skipped.
                default = {name: getattr(cfg, name) for name in knob_keys(cfg)}
                knobs, score, _ = _sweep_sm100_mega_moe(
                    execution.output,
                    *self.weights,
                    workspace,
                    candidates=[default],
                    measurement=measurement,
                    **counts,
                )
            else:
                choices = (
                    self.candidates[variant]
                    if self.candidates is not None
                    else _candidates(
                        cfg,
                        live_tokens,
                        allow_nondeterministic=allow_nondeterministic,
                        constraints=self._constraints(variant),
                    )
                )
                protocol = BlackwellTuningProtocol(
                    execution.output,
                    *self.weights,
                    workspace,
                    candidates=choices,
                    execution_contract=self._execution_contract(execution, variant),
                    allow_nondeterministic=allow_nondeterministic,
                    constraints=self._constraints(variant),
                    remeasure_cached=True,
                    **counts,
                )
                knobs = protocol.run(native).value
                score = protocol.latency_us
                knob_record = protocol.selected_record
        except NoPassingCandidate:
            workspace.destroy()
            return None
        except PreparationFailed:
            workspace.destroy()
            raise
        workspace.destroy()
        if knobs is None or score is None:
            raise RuntimeError("Blackwell variant measurement did not return a winner")
        result = {"variant": variant, "knobs": knobs, "p50_us": score}
        if knob_record is not None:
            result["knob_record"] = knob_record
        return result

    def run(self, context):
        backend, owner = self.backend, self.owner
        native = context.tuner.protocol_context(
            NATIVE_NAMESPACE, force_tune=context.force_tune
        )
        validate_context(context)
        measurement = measurement_settings(
            context, self.calls_per_sample, self.warmup_iters
        )
        self.collective.agree(
            (
                context.tuning_enabled,
                context.force_tune,
                context.skipped,
                context.disk_cache_enabled,
                native.skipped,
                measurement,
                self.candidates,
                self.constraints,
                self.timed_iters,
                self.install_winner,
                self.kernel_variant,
            ),
            "Blackwell variant tuning controls",
        )
        if context.skipped:
            return self._restore_fallback(context)
        validate_context(native)
        if min(self.warmup_iters, self.timed_iters, self.calls_per_sample) < 1:
            raise ValueError("Variant tuning requires positive iteration counts")

        configs = backend._eligible(owner.fleet, self.kernel_variant)
        policies = {variant: knob_cache._key(cfg) for variant, cfg in configs.items()}
        self.collective.agree(policies, "Blackwell variant workload or device")
        live_tokens = self.collective.gather(self.tensors.num_tokens)
        contract = {
            "kernels": policies,
            "inputs": live_tokens,
            "execution": {
                "allow_nondeterministic": backend._config.enable_in_kernel_fc2_reduce,
                "layouts": self.collective.gather(
                    self._execution_contract(self._execution(owner.kernel))
                ),
            },
            "native_skipped": native.skipped,
            "measurement_policy": context.measurement_policy.manifest_fields()
            if context.measurement_policy is not None
            else {},
        }
        if backend._config.enable_in_kernel_fc2_reduce:
            # Earlier winners could reuse a narrower deterministic search.
            contract["ikr_search_version"] = 1
        key = record_key(contract)
        record = None
        if not context.force_tune:
            record = self.collective.lookup(
                context,
                key,
                lambda r: self._compatible(r, contract, configs, measurement, context),
            )
            if record is None and (previous := previous_variant_contract(contract)):
                record = self.collective.lookup(
                    context,
                    record_key(previous),
                    lambda r: self._compatible(
                        r, previous, configs, measurement, context
                    ),
                )
        cache_hit = record is not None
        successful = 0
        if record is None:
            if not context.tuning_enabled:
                return self._restore_fallback(context)
            options = []
            for variant in configs:
                result = self._measure_variant(
                    variant, native, max(live_tokens), measurement
                )
                if result is not None:
                    options.append(result)
            if not options:
                raise MoEEpConfigError(
                    "No Blackwell MegaMoE variant has a passing tuning candidate"
                )
            successful = len(options)
            record = {
                **min(options, key=lambda result: result["p50_us"]),
                "contract": contract,
                "measurement": measurement,
            }
        record = {
            **record,
            "contract": contract,
            "knobs": knob_cache._decode(record, configs[record["variant"]]),
        }
        # A replayed or remeasured inner winner can predate the outer key.
        if record.get("knob_record") is not None:
            kernel = policies[record["variant"]]
            inner = normalized_contract(record["knob_record"], kernel)
            if "protocol_contract" in inner:
                inner = {
                    **inner,
                    "protocol_contract": normalized_contract(
                        inner["protocol_contract"], {"kernel": kernel}
                    ),
                }
            record["knob_record"] = inner
        if self.install_winner:
            self._install(record, configs)
            owner._tuning_state.record_selection(
                record,
                backend._cache_identity(context),
                backend._identity(context) if context.tuning_enabled else None,
            )
        if not cache_hit or owner.workspace is not None:
            self.collective.publish(context, key, record)
        if (
            owner.workspace is not None
            and cache_hit
            and context.disk_cache_enabled
            and record.get("knob_record") is not None
        ):

            def restore_knob_record():
                if self.collective.rank == 0:
                    knob_cache.write_record(record["knob_record"], overwrite=False)

            self.collective.prepare(restore_knob_record)
        return TuningResult(
            record,
            cache_hit=cache_hit,
            candidates=0 if cache_hit else len(configs),
            successful_candidates=successful,
        )
