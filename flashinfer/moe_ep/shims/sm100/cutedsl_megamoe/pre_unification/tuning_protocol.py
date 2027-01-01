# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Managed selection around the retained Blackwell candidate sweeps."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import statistics
from types import SimpleNamespace

from flashinfer.autotuner import AutoTuner, TuningContext, TuningResult
from flashinfer.jit.core import logger
from flashinfer.moe_ep.core.selection import plain
from flashinfer.moe_ep.core.tuning_state import AutoTuningState
from flashinfer.moe_ep.shims._cache_compat import normalized_contract
from . import knob_cache

NAMESPACE = "moe_ep.sm100.retained_cutedsl.native.v1"
IMPLEMENTATION_VERSION = 1


def validate_context(context: TuningContext) -> None:
    if context.skipped:
        return
    if context.tuning_buckets is not None or context.round_up:
        raise NotImplementedError(
            "Retained Blackwell MegaMoE uses workspace capacity and live-token "
            "profiles; tuning_buckets and round_up=True are not supported."
        )
    policy = context.measurement_policy
    if policy is not None and policy.graph_timing is not None:
        raise NotImplementedError(
            "Retained Blackwell MegaMoE does not support graph_timing overrides."
        )


def measurement_settings(context, *, graph: bool):
    policy = context.measurement_policy
    fields = policy.manifest_fields() if policy is not None else {}
    return {
        "native": not fields and context.cuda_graph_profile_replays is None,
        "graph": graph,
        "policy": fields,
        "cuda_graph_profile_replays": context.cuda_graph_profile_replays,
    }


def _json(value):
    return json.dumps(
        plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _current_knobs(cfg):
    from flashinfer.moe_ep.backends.mega.kernel.sm100.ep_tuning import _frontend_knobs

    return _frontend_knobs(cfg)


class RetainedTuningProtocol:
    def __init__(
        self,
        frontend,
        launch,
        candidates,
        *,
        workspace,
        record_fields,
        num_tokens,
        label,
        warmup_iters,
        timed_iters,
        prepare_launch,
        config_overrides=None,
        candidate_filter=None,
        process_group=None,
        measure_launch=None,
        prepare_async=None,
        valid_knobs=None,
        execution_contract=None,
    ):
        self.frontend, self.workspace = frontend, workspace
        self.launch, self.prepare_launch = launch, prepare_launch
        self.prepare_async = prepare_async or prepare_launch
        self.candidates, self.record_fields = candidates, record_fields
        self.num_tokens, self.label = num_tokens, label
        self.warmup_iters, self.timed_iters = warmup_iters, timed_iters
        self.overrides, self.candidate_filter = config_overrides, candidate_filter
        self.group, self.native_measure = process_group, measure_launch
        self.valid_knobs = valid_knobs
        self.launch_contract = execution_contract
        self.cfg = frontend.config
        if not hasattr(workspace, "_tuning_state"):
            workspace._tuning_state = AutoTuningState()
        self.state = workspace._tuning_state
        self.selected_record = None
        self.execution_contract = None

    def gather(self, value):
        import torch.distributed as dist

        if self.cfg.world_size == 1:
            return [value]
        values = [None] * self.cfg.world_size
        dist.all_gather_object(values, value, group=self.group)
        return values

    def contract(self):
        knobs = set(_current_knobs(self.cfg)) | {"token_back_by_dispatch"}
        fields = {
            f.name: getattr(self.cfg, f.name)
            for f in dataclasses.fields(self.cfg)
            if f.name not in knobs | {"rank", "num_tokens_per_rank"}
        }
        fields.update(self.overrides or {})
        if self.native_measure is not None:
            # W4A16 can bind normalization from staged inputs at runtime.
            fields["has_fc1_norm_const"] = bool(
                getattr(self.workspace, "_use_fc1_norm_const", False)
            )
        return plain(
            {
                "version": IMPLEMENTATION_VERSION,
                "frontend": type(self.cfg).__name__,
                "configuration": fields,
            }
        )

    def _execution_contract(self):
        # W4A16's native wrapper can include fused staging and normalization.
        if self.native_measure is None:
            return self.launch_contract
        sources = getattr(self.workspace, "_staging_inputs", None)
        return plain(
            {
                "launch": self.launch_contract,
                "staging": None
                if sources is None
                else {
                    "specialization": self.frontend._staging_key(sources),
                    "layouts": [
                        [str(t.dtype), list(t.shape[1:]), list(t.stride())]
                        for t in sources
                    ],
                },
                "fc1_norm_const": bool(
                    getattr(self.workspace, "_use_fc1_norm_const", False)
                ),
            }
        )

    def _lookup(
        self, records, query, contract, context, policy, profiling, *, fallback=False
    ):
        entries = {}
        for rank_records in self.gather(records):
            for entry in rank_records:
                try:
                    entries.setdefault(_json(entry), entry)
                except (TypeError, ValueError):
                    continue
        candidates = list(entries.values())
        valid = []
        for entry in candidates:
            try:
                if not isinstance(entry, dict):
                    valid.append(False)
                    continue
                knobs = knob_cache._knobs_from_json(entry["knobs"])
                admitted = (
                    normalized_contract(entry.get("protocol_contract"), contract)
                    in (None, contract)
                    and entry.get("measurement_policy", {}) == policy
                    and (self.valid_knobs is None or self.valid_knobs(self.cfg, knobs))
                )
                if not fallback:
                    admitted = admitted and (
                        entry.get("max_tokens") == query["max_tokens"]
                        and entry.get("live_tokens", entry.get("max_tokens"))
                        == query["live_tokens"]
                    )
                if context.tuning_enabled:
                    admitted = admitted and (
                        entry.get("profiling_policy") == profiling
                        and entry.get("execution_contract") == self.execution_contract
                        and entry.get("allow_nondeterministic", False)
                        == bool(self.cfg.enable_in_kernel_fc2_reduce)
                    )
                valid.append(bool(admitted))
            except Exception:
                valid.append(False)
        ranks = self.gather(valid)
        candidates = [e for i, e in enumerate(candidates) if all(v[i] for v in ranks)]
        # Preserve capacity/bucket precedence; prefer the matching staging path on ties.
        candidates.sort(
            key=lambda e: e.get("execution_contract") != self.execution_contract
        )
        return knob_cache.lookup_record(entries=candidates, **query)

    def _invalidate_selection(self):
        self.state.winner = None
        self.state.tuned_identity = None
        self.state.lookup_scope = None
        self.state.selection_failed = True

    def run(self, context: TuningContext) -> TuningResult:
        import torch
        import torch.distributed as dist
        from .autotune import autotune_knobs, prepare_tuning_knobs, _preparation_phase

        validate_context(context)
        cache_identity = context.cache_identity
        cfg, state = self.cfg, self.state
        if state.selection_failed:
            raise RuntimeError(
                "A failed retained Blackwell selection invalidated this workspace; "
                "create another workspace. Restart the EP job after a collective launch failure."
            )
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Warm up retained Blackwell selection before CUDA graph capture"
            )
        if state.graph_captured:
            if context.tuning_enabled or (context.skipped and state.winner is not None):
                raise RuntimeError(
                    "Retained Blackwell tuning cannot replace a captured explicit "
                    "workspace; create another workspace and tune it before capture."
                )
            return TuningResult(None)
        # Direct low-level calls can change an already prepared layer's workspace.
        state.serving_generation = None
        if dist.is_initialized() and (
            dist.get_world_size(self.group) != cfg.world_size
            or dist.get_rank(self.group) != cfg.rank
        ):
            raise ValueError(
                "autotune process_group must match the workspace EP rank and world size"
            )
        if cfg.world_size > 1 and not dist.is_initialized():
            raise ValueError(
                "collective autotuning requires an initialized EP process group"
            )
        settings = measurement_settings(context, graph=self.native_measure is not None)
        policy = settings["policy"]
        profiling = {
            "measurement": settings,
            "warmup_iters": self.warmup_iters,
            "timed_iters": self.timed_iters,
            "candidate_grid": hashlib.sha256(
                _json(self.candidates).encode()
            ).hexdigest(),
        }
        contract = self.contract()
        proposal = (
            self.label,
            contract,
            self.candidates,
            self.warmup_iters,
            self.timed_iters,
            cfg.num_tokens_per_rank,
            context.tuning_enabled,
            context.force_tune,
            context.disk_cache_enabled,
            context.skipped,
            settings,
        )
        if any(_json(p) != _json(proposal) for p in self.gather(proposal)):
            raise ValueError(
                "EP ranks disagree on retained Blackwell tuning geometry, candidates or controls"
            )
        counts = self.gather(
            cfg.num_tokens_per_rank if self.num_tokens is None else self.num_tokens
        )
        if any(
            type(n) is not int or not 0 <= n <= cfg.num_tokens_per_rank for n in counts
        ):
            raise ValueError(
                "num_tokens must be within the workspace capacity on every EP rank"
            )
        if context.skipped:
            if state.winner is not None:
                self._invalidate_selection()
                prepare_tuning_knobs(
                    self.frontend,
                    state.initial_knobs,
                    self.launch,
                    self.prepare_launch,
                    label=self.label,
                    config_overrides=self.overrides,
                    process_group=self.group,
                )
            state.record_selection(None, cache_identity, None)
            state.selection_failed = False
            state.lookup_scope = (context.scope, cache_identity)
            return TuningResult(None)
        execution = self.gather(self._execution_contract())
        self.execution_contract = (
            execution if any(e is not None for e in execution) else None
        )
        fields = self.record_fields()
        query = {
            **{k: v for k, v in fields.items() if k != "source"},
            "enable_in_kernel_fc2_reduce": cfg.enable_in_kernel_fc2_reduce,
            "live_tokens": max(counts),
        }
        query.update({k: v for k, v in (self.overrides or {}).items() if k in query})
        if state.initial_knobs is None:
            state.initial_knobs = _current_knobs(cfg)
        record = None
        if not context.force_tune:
            memory_entries = list(context.records().values())
            disk_entries = []
            record = self._lookup(
                memory_entries, query, contract, context, policy, profiling
            )
            if record is None and context.disk_cache_enabled:
                try:
                    path = knob_cache._cache_path()
                    if path is not None:
                        disk_entries = knob_cache._load_entries(path)
                except Exception as exc:
                    logger.warning(
                        f"[Autotuner]: Cannot read MegaMoE cache file: {exc}"
                    )
                record = self._lookup(
                    disk_entries, query, contract, context, policy, profiling
                )
            if record is None and not context.tuning_enabled:
                record = self._lookup(
                    [*memory_entries, *disk_entries],
                    query,
                    contract,
                    context,
                    policy,
                    profiling,
                    fallback=True,
                )
        cache_hit = record is not None
        if record is None and not context.tuning_enabled:
            if state.winner is not None:
                self._invalidate_selection()
                prepare_tuning_knobs(
                    self.frontend,
                    state.initial_knobs,
                    self.launch,
                    self.prepare_launch,
                    label=self.label,
                    config_overrides=self.overrides,
                    process_group=self.group,
                )
            state.record_selection(None, cache_identity, None)
            state.selection_failed = False
            state.lookup_scope = (context.scope, cache_identity)
            return TuningResult(None)
        scores: list[float] = []
        self._invalidate_selection()
        if record is None:
            measured = []

            def on_winner(knobs, seconds):
                measured.append((knobs, seconds))

            prepare = self.prepare_launch
            measure = self.native_measure
            if not settings["native"]:
                from flashinfer.moe_ep.core.tuning_measurement import (
                    measurement_settings as resolve_measurement,
                    measure_samples,
                    CaptureUnsupported,
                )

                explicit = resolve_measurement(
                    context,
                    native_graph_calls=1 if settings["graph"] else None,
                    native_warmups=self.warmup_iters,
                )
                prepare = self.prepare_async

                def measure(launch):
                    for _ in range(max(1, self.warmup_iters)):
                        launch()
                    torch.cuda.synchronize()
                    trial = SimpleNamespace(
                        config=self.frontend.config,
                        device=self.workspace.x.device,
                        launch=launch,
                    )
                    try:
                        samples = measure_samples(
                            trial, (), self.timed_iters, explicit, self.group
                        )
                    except CaptureUnsupported as exc:
                        logger.warning(
                            f"[Autotuner]: Skipping capture-unsafe MegaMoE candidate: {exc}"
                        )
                        return math.inf
                    return statistics.median(samples) / 1e6

            winner = autotune_knobs(
                self.frontend,
                self.launch,
                self.candidates,
                label=self.label,
                warmup_iters=self.warmup_iters,
                timed_iters=self.timed_iters,
                on_winner=on_winner,
                prepare_launch=prepare,
                config_overrides=self.overrides,
                candidate_filter=self.candidate_filter,
                process_group=self.group,
                measure_launch=measure,
                on_scores=scores.extend,
            )
            record = knob_cache.make_record(
                winner,
                **self.record_fields(),
                live_tokens=max(counts),
                p50_us=measured[0][1] * 1e6,
            )
            record.update(
                protocol_contract=contract,
                execution_contract=self.execution_contract,
                measurement_policy=policy,
                profiling_policy=profiling,
                allow_nondeterministic=bool(cfg.enable_in_kernel_fc2_reduce),
            )
        else:
            winner = knob_cache._knobs_from_json(record["knobs"])
            prepare_tuning_knobs(
                self.frontend,
                winner,
                self.launch,
                self.prepare_launch,
                label=self.label,
                config_overrides=self.overrides,
                process_group=self.group,
            )
        # Keep installed state even if publication fails; retrying must not start another sweep.
        state.record_selection(
            dict(winner),
            cache_identity,
            (
                cache_identity,
                settings,
                cfg.num_tokens_per_rank if self.num_tokens is None else self.num_tokens,
                (self.launch_contract or {}).get("output"),
            )
            if context.tuning_enabled
            else None,
        )
        state.selection_failed = False
        state.lookup_scope = (context.scope, cache_identity)
        self.selected_record = record

        def publish():
            if cfg.rank == 0 and context.cache_identity == cache_identity:
                key = {
                    k: v
                    for k, v in record.items()
                    if k
                    not in (
                        "knobs",
                        "p50_us",
                        "source",
                        "tuned_at",
                        "measurement_policy",
                        "profiling_policy",
                    )
                }
                context.publish(hashlib.sha256(_json(key).encode()).hexdigest(), record)
                if context.disk_cache_enabled:
                    knob_cache.write_record(record, overwrite=not cache_hit)

        _preparation_phase(
            "result publication", publish, label=self.label, process_group=self.group
        )
        return TuningResult(
            winner,
            cache_hit=cache_hit,
            candidates=0 if cache_hit else len(scores),
            successful_candidates=0
            if cache_hit
            else sum(math.isfinite(s) for s in scores),
        )


def choose_knobs(*args, force_tune=True, **kwargs):
    """Explicit low-level calls search afresh; layer calls follow their v2 context."""
    return AutoTuner.get().choose_with_protocol(
        NAMESPACE,
        RetainedTuningProtocol(*args, **kwargs),
        force_tune=force_tune,
    )
