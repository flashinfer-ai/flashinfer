# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Explicit full-prefix collective tuning through FlashInfer protocol records."""

from contextlib import nullcontext, suppress
from copy import deepcopy
import itertools
from statistics import median

import torch
import torch.distributed as dist

from ...autotuner import AutoTuner, autotune
from ...autotuner.protocol import TuningResult
from .config import (
    _validate_plan,
    ce_ring_min_tokens,
    supports_colband_ce,
)


def _namespace(layer):
    cfg = layer.config
    return f"sm12x_moe_tp.tp.{cfg.input_layout}.{cfg.output_layout}.v1"


def _lookup_plan(layer, tokens):
    context = AutoTuner.get().protocol_context(_namespace(layer))
    record = context.lookup(layer._plan_key(tokens))
    if not isinstance(record, dict) or record.get("version") != 1:
        return None
    try:
        return _validate_plan(record["plan"], layer.config)
    except (KeyError, TypeError, ValueError):
        return None


def _control_group(layer, supplied):
    ranks = dist.get_process_group_ranks(layer.group)
    if supplied is None:
        if layer._tune_group is None:
            if len(ranks) != dist.get_world_size():
                raise ValueError(
                    "a strict TP subgroup needs an explicit ordered Gloo tune_group"
                )
            layer._tune_group = dist.new_group(ranks=ranks, backend="gloo")
        supplied = layer._tune_group
    if (
        dist.get_backend(supplied) != "gloo"
        or dist.get_process_group_ranks(supplied) != ranks
    ):
        raise ValueError("tune_group must be Gloo with the TP group's ordered ranks")
    return supplied


def _policy_error(context):
    if context.tuning_buckets is not None or context.round_up:
        return "SM120 TP tuning uses exact token counts and does not support bucket overrides"
    if context.cuda_graph_profile_replays not in (None, 20):
        return "SM120 TP tuning requires 20 calls per candidate Graph"
    policy = context.measurement_policy
    if policy is not None:
        if (
            policy.execution_mode not in ("auto", "cuda_graph")
            or policy.cold_l2 is True
        ):
            return "SM120 TP tuning supports aggregate CUDA Graph timing without per-call cold eviction"
        if policy.timer not in (
            "events",
            "events_no_delay",
        ) or policy.graph_timing not in (None, "amortized"):
            return "SM120 TP tuning supports amortized CUDA Event timing"
    return None


class _TpTuningProtocol:
    def __init__(self, layer, inputs, shared, group, warmup, repeat):
        self.layer, self.inputs, self.shared = layer, inputs, shared
        self.group, self.warmup, self.repeat = group, warmup, repeat
        self.tokens = inputs[0].shape[0]

    def _agree(self, value):
        values = [None] * self.layer.world_size
        dist.all_gather_object(values, value, group=self.group)
        return values

    def _capture(self):
        graph = torch.cuda.CUDAGraph()
        first, last = (
            torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)
        )
        with torch.cuda.graph(graph):
            first.record()
            for _call in range(20):
                self.layer.forward(*self.inputs, self.shared)
            last.record()
        return graph, first, last

    def _measure(self, graph, first, last):
        for _iteration in range(self.warmup):
            dist.barrier(group=self.group)
            graph.replay()
            last.synchronize()
        durations = []
        for _iteration in range(self.repeat):
            dist.barrier(group=self.group)
            graph.replay()
            last.synchronize()
            duration = torch.tensor(
                [first.elapsed_time(last) * 1000 / 20], dtype=torch.float64
            )
            dist.all_reduce(duration, op=dist.ReduceOp.MAX, group=self.group)
            durations.append(float(duration.item()))
        return median(durations)

    def run(self, context):
        layer, tokens = self.layer, self.tokens
        if layer._fixed_plan is not None:
            layer._warmup_plan(tokens, layer._fixed_plan, self.shared is not None)
            return TuningResult(deepcopy(layer._fixed_plan))
        record = context.lookup(layer._plan_key(tokens))
        cached = None
        if isinstance(record, dict) and record.get("version") == 1:
            with suppress(KeyError, ValueError, TypeError):
                cached = _validate_plan(record["plan"], layer.config)
        records = self._agree(cached)
        if (
            not context.force_tune
            and cached is not None
            and all(r == cached for r in records)
        ):
            layer._warmup_plan(tokens, cached, self.shared is not None)
            return TuningResult(deepcopy(cached), cache_hit=True)
        if not context.tuning_enabled or context.skipped:
            fallback = layer._default_plan(tokens)
            layer._joint(None, "selecting tuning fallback", plan=fallback)
            layer._warmup_plan(tokens, fallback, self.shared is not None)
            return TuningResult(deepcopy(fallback))
        error = _policy_error(context)
        layer._joint(error, "validating measurement policy")
        fixed_fc1 = layer._default_plan(tokens)["fc1"]
        measured, rejected = [], []
        previous = deepcopy(layer._plans.get(tokens))
        try:
            candidates = [
                (bm, width, 1)
                for bm, width in itertools.product((8, 16), (512, 1024, 2048))
            ]
            if tokens >= ce_ring_min_tokens(
                getattr(layer, "world_size", 2)
            ) and supports_colband_ce(layer.config.hidden_size, 4):
                if layer.config.output_layout == "replicated" and layer.world_size > 2:
                    candidates = [
                        (128, layer.config.hidden_size, rb)
                        for rb in (1, 2, 3, 4)
                        if rb == 1 or tokens // rb >= 512
                    ] + [(128, layer.config.hidden_size // 4, 1)]
                else:
                    candidates = [
                        (128, layer.config.hidden_size // b, 1) for b in (1, 2, 4)
                    ]
            for bm, width, row_bands in candidates:
                fc2_plan = {"bm": bm, "release_columns": width}
                if row_bands > 1:
                    fc2_plan["row_bands"] = row_bands
                plan = {
                    "version": 1,
                    "kind": "tp",
                    "fc1": deepcopy(fixed_fc1),
                    "fc2": fc2_plan,
                }
                layer._warmup_plan(tokens, plan, self.shared is not None)
                capture, error = None, None
                try:
                    capture = self._capture()
                except Exception as exception:
                    error = f"{type(exception).__name__}: {exception}"
                outcomes = self._agree(error)
                if any(outcomes):
                    layer._workspace._prepared = None
                    layer._workspace._ce_prepared = None
                    sync_error = None
                    try:
                        torch.cuda.synchronize(layer.device)
                    except Exception as exception:
                        sync_error = f"{type(exception).__name__}: {exception}"
                    layer._joint(sync_error, "recovering rejected capture")
                    rejected.append(dict(plan=plan, errors=outcomes))
                    del capture
                    continue
                graph, first, last = capture
                score = self._measure(graph, first, last)
                measured.append(dict(plan=plan, p50_us=score))
                del graph, first, last, capture
            if not measured:
                raise RuntimeError(
                    f"all FC2 tuning candidates rejected capture: {rejected}"
                )
            winner = min(measured, key=lambda item: item["p50_us"])["plan"]
            layer._joint(None, "adopting tuned plan", plan=winner)
            layer._warmup_plan(tokens, winner, self.shared is not None)
            context.publish(
                layer._plan_key(tokens),
                dict(
                    version=1,
                    plan=winner,
                    measurement=dict(
                        calls=20,
                        warmup=self.warmup,
                        repeat=self.repeat,
                        objective="median of rank-MAX aggregate CUDA Event latency",
                    ),
                    candidates=measured,
                    capture_rejected=rejected,
                ),
            )
            return TuningResult(
                deepcopy(winner),
                candidates=len(candidates),
                successful_candidates=len(measured),
            )
        except BaseException:
            if previous is None:
                layer._plans.pop(tokens, None)
            else:
                layer._plans[tokens] = previous
            raise


def _tune(layer, x, ids, weights, shared, *, tune_group, warmup, repeat, force):
    tuner = AutoTuner.get()
    with torch.cuda.device(layer.device):
        error, tokens = None, None
        try:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("tune must run outside CUDA Graph capture")
            layer._validate_inputs(x, ids, weights, shared, None)
            tokens = x.shape[0]
            if (
                type(warmup) is not int
                or warmup < 0
                or type(repeat) is not int
                or repeat <= 0
                or type(force) is not bool
            ):
                raise ValueError(
                    "warmup must be nonnegative, repeat positive, and force bool"
                )
            if tuner._v2_local.replay_report is not None:
                raise RuntimeError(
                    "replay diagnostics forbid explicit collective tuning"
                )
            if force and tuner._in_v2_context and not tuner.is_tuning_mode:
                raise ValueError(
                    "force tuning requires a tuning context, not v2 replay"
                )
            if tune_group is not None and (
                dist.get_backend(tune_group) != "gloo"
                or dist.get_process_group_ranks(tune_group)
                != dist.get_process_group_ranks(layer.group)
            ):
                raise ValueError("tune_group must be ordered Gloo over the TP ranks")
            if (
                tune_group is None
                and len(dist.get_process_group_ranks(layer.group))
                != dist.get_world_size()
            ):
                raise ValueError(
                    "a strict TP subgroup needs an explicit Gloo tune_group"
                )
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        layer._joint(
            error,
            "validating tune inputs",
            tokens=tokens,
            warmup=warmup,
            repeat=repeat,
            force=force,
            fixed=layer._fixed_plan,
            group_supplied=tune_group is not None,
        )
        group = _control_group(layer, tune_group)
        initial = tuner.protocol_context(_namespace(layer), force_tune=force)
        manager = autotune(True) if initial.scope is None else nullcontext()
        with manager:
            context = tuner.protocol_context(_namespace(layer), force_tune=force)
            policy = context.measurement_policy
            layer._joint(
                None,
                "agreeing tuning controls",
                enabled=context.tuning_enabled,
                skipped=context.skipped,
                policy=repr(policy),
                calls=context.cuda_graph_profile_replays,
                buckets=context.tuning_buckets,
                round_up=context.round_up,
            )
            return tuner.choose_with_protocol(
                _namespace(layer),
                _TpTuningProtocol(
                    layer, (x, ids, weights), shared, group, warmup, repeat
                ),
                force_tune=force,
            )
