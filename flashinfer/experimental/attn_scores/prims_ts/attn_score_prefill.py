# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Build the PrimsTS candidate stage over the selective prefill buffers."""

from dataclasses import replace

import cutlass.cute as cute
import torch

from flashinfer.autotuner import AutoTuner

from .attn_score_compile_cache import (
    _decode_compile_spec,
    candidate_signature,
    compile_or_load,
    signature_arguments,
)
from .attn_score_config import TacticRejected, attn_score_arch
from .attn_score_kernel import PrimsTSFP8MQASelectiveLogitsKernel
from . import attn_score_prefill_binding as prefill_binding
from .attn_score_plans import prefill_candidate_kernel


def bind_uniform_stages(stages, weight, rebound=None):
    """Bind the FP8 scalar in a private launch list, leaving shared tactics intact."""
    from cutlass import testing

    def bind(name, stage):
        if name not in ("K1", "K2", "K4"):
            return stage
        if rebound is not None and id(stage) in rebound:
            return rebound[id(stage)]
        args = stage.arguments.args
        # Banked recovery packs the GEMM operands before its CTA count.
        packed = name == "K4" and isinstance(args[0], tuple)
        operands = list(args[0] if packed else args)
        operands[2 if name == "K2" else 3] = weight
        args = (tuple(operands), *args[1:]) if packed else operands
        launch = replace(
            stage, arguments=testing.JitArguments(*args, **stage.arguments.kwargs)
        )
        if rebound is not None:
            rebound[id(stage)] = launch
        return launch

    return [(name, bind(name, stage)) for name, stage in stages]


def _prepare_prefill_chain(engine, choice):
    rebind = getattr(engine, "_candidate_rebind", None)
    candidate = replace(choice, sampler=None)
    if candidate not in engine._candidate_chains:
        chain = engine._candidate_build(candidate)
        if rebind is not None:
            chain = [(name, rebind(stage)) for name, stage in chain]
        engine._candidate_chains[candidate] = chain
    if getattr(engine, "sample_bounds", None) is not None:
        # A sparse plan may replace its default sampler with live supplied bounds.
        sampler = next(stage for stage in engine.stages if stage[0] == "K1")
        prepared = None
    else:
        sampler, prepared = engine._candidate_sample(choice.sampler)
        if rebind is not None:
            name, stage = sampler
            sampler = name, rebind(stage)
    stages = [sampler, *engine._candidate_chains[candidate]]
    # Builders and cached launches can belong to a different pool binding.
    if (weight := getattr(engine, "_uniform_query_weight", None)) is not None:
        stages = bind_uniform_stages(stages, weight)
    return stages, prepared


def select_prefill_candidate(engine, choice):
    if getattr(engine, "_candidate_plan", None) == choice:
        return
    stages, sampler = _prepare_prefill_chain(engine, choice)
    if sampler is not None:
        engine.sampler_tactic = sampler.tactic
        engine.sampler_config = sampler.config
        engine._sampler_variant = sampler.variant_name
        engine._sampler_build = sampler.build
        engine._sampler_args = stages[0][1].arguments.args
    engine.stages = stages
    engine.candidate_split_kv = choice.split_kv
    engine.glm_kv_parts = choice.selector_kv_parts
    if hasattr(engine, "_default_candidates"):
        engine.candidates = dict(stages)["K3"].arguments.args[0]
        engine.candidate_banks = choice.raw_segments
    engine._candidate_plan = choice
    engine.tactic = engine._table_candidate_indices[choice]
    if hasattr(engine, "_candidate_configs"):
        engine._candidate_config = engine._candidate_configs[
            replace(choice, sampler=None)
        ]
    if bind_rows := getattr(engine, "_bind_candidate_rows", None):
        bind_rows()


def _prefill_tuning_config(rows, keys, key, num_choices):
    from flashinfer.autotuner import TuningConfig

    # Chunked prefill projects Q and gathers the live K prefix (history
    # included) into dense buffers just before scoring. Don't flush those
    # writes. Time repeated graph calls with events to amortize host launches.
    est_ms = max(0.10, (2 * rows * keys * key.num_heads * key.head_dim) / 2.56e12)
    replays = 2
    per_tactic_ms = min(80.0, 1800.0 / num_choices)
    repeat = max(10, min(128, int(round(per_tactic_ms / (2 * replays * est_ms)))))
    return TuningConfig(
        use_cuda_graph=True,
        cuda_graph_profile_replays=replays,
        profiling_repeat=repeat,
    )


def _trial_counts(engine, choice, candidate):
    """Read the private admission state after K3, before K1 reuses the arena."""
    args = candidate.arguments.args
    # K2 encodes bank overflow using the actual writer spans (including raster
    # offsets). For pooled publication K3 publishes the same negative sentinel.
    overflow = engine.counts < 0
    # A deterministic selector can zero the total for tie recovery. Only a
    # shortfall in the raw cursors on a nontrivial row is an underfill.
    if choice.publication == "pooled":
        cursors = args[5][:, 1:]
    else:
        cursors = args[3][:, : choice.raw_segments]
    visible = args[6] - args[8]
    underfill = (cursors.sum(dim=1) < engine.top_k) & (visible > engine.top_k)
    over, under, tiles = torch.stack(
        (overflow.sum(), (underfill & ~overflow).sum(), engine.recovery_queue[0])
    ).tolist()
    return dict(overflow=over, underfill=under, recovery_tiles=tiles)


def _select_prefill_offer(engine, *, lookup_only):
    from .runner import PrimsTsAttnScoreRunner

    tuner = AutoTuner.get()
    rows, keys, device = engine._candidate_workload
    offers = getattr(engine, "_candidate_tuning_offers", None)
    if offers is None:
        choices = prefill_binding.prefill_tuning_tactics(
            engine._candidate_choices, engine.max_partitions
        )
        tactic_keys = tuple(plan.key() for plan in choices)
        tactic_indices = tuple(
            getattr(engine, "_table_candidate_indices", {}).get(plan, index)
            for index, plan in enumerate(choices)
        )
        offers = (choices, tactic_keys, tactic_indices)
        engine._candidate_tuning_offers = offers
    choices, tactic_keys, tactic_indices = offers
    choice = choices[0]
    if len(choices) > 1:
        trial = None
        trial_choices = ()

        def prepare_trial(index):
            nonlocal trial, trial_choices
            if trial is None:
                trial = engine._capacity_profile()
                trial_choices = prefill_binding.prefill_tuning_tactics(
                    trial._candidate_choices,
                    trial.max_partitions,
                )
                assert tuple(plan.key() for plan in trial_choices) == tactic_keys, (
                    "capacity profile changed prefill tactic keys"
                )
                engine._prefill_tuning_receipt = {"trials": runner.profile_observations}
            plan = trial_choices[index]
            chain, _ = _prepare_prefill_chain(trial, plan)
            stages = dict(chain)
            sample, candidate, select = (stages[name] for name in ("K1", "K2", "K3"))

            def launch():
                sample.run()
                candidate.run()
                select.run()

            # Serving runs K4, but its recovery queue depends on the live
            # chunk's scores. A synthetic capacity trial cannot predict that
            # work. Record it outside the graph and rank on K1-K3 alone.
            launch()
            runner.profile_observations[runner.tactic_indices[index]] = _trial_counts(
                trial, plan, candidate
            )
            return launch

        runner = PrimsTsAttnScoreRunner(
            "prims_ts_prefill_chain",
            choices,
            prepare_trial,
            (
                engine._candidate_key.as_tuple(),
                engine.max_partitions,
                rows,
                keys,
                *engine._candidate_context,
                "max-keys",
                "k1-k3",
            ),
            tactic_keys=tactic_keys,
            tactic_indices=tactic_indices,
            tuning_config=_prefill_tuning_config(
                rows, keys, engine._candidate_key, len(choices)
            ),
        )
        try:
            choice = runner.tactic(
                runner.choose_index(tuner, device, lookup_only=lookup_only)
            )
        finally:
            trial = None
    select_prefill_candidate(engine, choice)


def run_prefill_candidate(engine, *, lookup_only=False):
    """Run the selected serving chain, including recovery regardless of tuning."""
    if not torch.cuda.is_current_stream_capturing() and engine._candidate_choices:
        tuner = AutoTuner.get()
        if tuner.is_tuning_mode or not getattr(
            engine, "_candidate_offer_selected", False
        ):
            _select_prefill_offer(engine, lookup_only=lookup_only)
            if not (lookup_only and tuner.is_tuning_mode):
                engine._candidate_offer_selected = True
    for _, stage in engine.stages:
        stage.run()
    return engine.output


def direct_prefill_shape_supported(heads):
    """Check the direct stages' query-column geometry."""
    return (
        heads >= 4
        and heads % 4 == 0
        and 128 % heads == 0
        and heads * max(4, 128 // heads) <= 256
    )


def build_prefill_candidate(
    engine,
    q,
    k,
    weights,
    starts,
    ends,
    k_scale,
    score_ends,
    math_mode,
    num_sms,
    *,
    split_kv=1,
    tile_q=None,
    tactic=None,
    use_family_defaults=False,
    resident=False,
    kv_per_work_item=None,
    packed_kv_origin=False,
    resolved_config=None,
    expected_config=None,
    uniform_query_weight=False,
):
    """Compile the candidate stage against the caller-owned buffers."""
    heads, m, n, sms = q.shape[1], q.shape[0], k.shape[0], num_sms
    arch = attn_score_arch(torch.cuda.get_device_capability(q.device))
    if arch is None:
        raise ValueError("PrimsTS candidate requires an SM10x device")
    raster = resolved_config is not None and resolved_config.banked_raster
    values = getattr(engine, "_default_candidates", engine.candidates)
    if raster:
        capacity = prefill_binding.raster_capacity(
            resolved_config, engine.top_k, getattr(engine, "_max_candidates", None)
        )
        width = capacity + resolved_config.candidate_header_words
        if hasattr(engine, "_raster_candidates"):
            values = engine._raster_candidates(m, width)
        else:
            values = engine._candidate_arena[: m * width].view(m, width)
    else:
        capacity = values.shape[1] - 8
    if resolved_config is None:
        kernel = prefill_candidate_kernel(
            heads,
            m,
            sms,
            capacity,
            math_mode,
            arch,
            split_kv=split_kv,
            tile_q=tile_q,
            tactic=tactic,
            pdl=engine.pdl,
            keys=n,
            top_k=engine.top_k,
            qkv_dtype=engine.qkv_dtype,
            prefer_eager=use_family_defaults,
            packed_kv_origin=packed_kv_origin,
            uniform_query_weight=uniform_query_weight,
        )
    else:
        if packed_kv_origin:
            resolved_config = replace(resolved_config, packed_kv_origin=True)
        kernel = PrimsTSFP8MQASelectiveLogitsKernel.from_config(resolved_config, sms)
    if expected_config is not None and kernel.cfg != replace(
        expected_config, packed_kv_origin=packed_kv_origin
    ):
        raise RuntimeError(
            f"Built prefill candidate {kernel.cfg.variant_name} does not match "
            f"shortlist offer {expected_config.variant_name}"
        )
    tile = kernel.cfg.tile_q
    if kv_per_work_item is None:
        kv_per_work_item = prefill_binding.work_item_length(
            kernel.cfg, m, sms, arch.name, tactic
        )
    if getattr(engine, "fp16_acc", False) and kernel.cfg.math_mode != "native_fp16":
        engine._geometry_config = kernel.cfg
        cfg, _ = prefill_binding.fp16_prefill_offer(
            kernel.cfg,
            unit_scale=engine._unit_scale,
            resident=resident and use_family_defaults,
        )
        kernel = PrimsTSFP8MQASelectiveLogitsKernel.from_config(cfg, sms)
    cfg = engine._candidate_config = kernel.cfg
    buffers = cfg.candidate_buffers(m, capacity)
    if cfg.banked_candidates:
        counts, thresholds = engine.counts, engine.thresholds
    else:
        # Segmented records follow the selector's eight header words.
        values = values[:, 8:]
        counts = torch.empty(buffers.counts, dtype=torch.int32, device=q.device)
        thresholds = engine.thresholds.view(torch.int32)
        k_scale = k_scale.view(1, -1)
    raster_table, raster_offsets = (
        engine._raster_plan(cfg) if raster else (starts, starts)
    )
    filter_args = (
        k.view(torch.uint8),
        q.view(torch.uint8).reshape(-1, cfg.head_dim, 1),
        weights,
        values,
        raster_offsets,
        counts,
        ends if score_ends is None else score_ends,
        raster_table,
        starts,
        thresholds,
        k_scale,
        n,
        (m + tile - 1) // tile,
        capacity,
        buffers.segment_capacity,
        cfg.work_item_length(kv_per_work_item),
    )
    kernel.capacity_staged = getattr(engine, "_capacity_staged", True)
    filt = _compile_prefill_candidate(kernel, filter_args, arch)
    return filt, filter_args


def _compile_prefill_candidate(kernel, arguments, arch):
    # SASS: sm_103a schedules up to 61 of 64 packed max/FMA instructions
    # with one stall and no yield. The family schedule improves tensor activity.
    target = "sm_100f" if arch.name == "sm_103a" and kernel.cfg.rescale_q else arch.name
    options = f"--enable-tvm-ffi --gpu-arch {target}"
    if kernel.ptxas_max_registers is not None:
        options += f" --ptxas-options=--maxrregcount={kernel.ptxas_max_registers}"
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    if type(kernel) is PrimsTSFP8MQASelectiveLogitsKernel:
        kernel, signature = candidate_signature(kernel, arguments)
    else:
        signature = kernel.tensor_signature(arguments)

    def compile_kernel():
        return cute.compile(
            kernel, *signature_arguments(signature), stream, options=options
        )

    return compile_or_load(
        kernel,
        (stream,),
        options,
        target,
        compile_kernel,
        enable_tvm_ffi=True,
        tensor_specs=_decode_compile_spec(kernel, signature)[1:],
    )


def build_pooled_prefill_candidate(
    engine,
    q,
    k,
    weights,
    starts,
    ends,
    k_scale,
    score_ends,
    cfg,
    num_sms,
    *,
    kv_per_work_item=None,
    packed_kv_origin=False,
):
    """Bind a pooled store kernel to row bounds without a metadata launch."""
    if packed_kv_origin:
        cfg = replace(cfg, packed_kv_origin=True)
    if cfg.global_pooled:
        raise TacticRejected(
            "pooled prefill bindings use segmented publication; "
            "global reservations require a global arena and selector"
        )
    if cfg.banked_candidates or not cfg.has_store_wg or not cfg.contiguous_kv:
        raise TacticRejected(
            "pooled prefill requires contiguous KV and a store warpgroup"
        )
    if cfg.sched not in ("clc", "grid_stride") or cfg.causal_bounds:
        raise TacticRejected(
            "pooled prefill requires explicit row bounds and clc/grid_stride"
        )
    _, heads, dim = q.shape
    if (heads, dim, cfg.pdl) != (cfg.num_heads, cfg.head_dim, engine.pdl):
        raise TacticRejected(
            "pooled config does not match the caller's Q or PDL contract"
        )
    compiled, arguments = build_prefill_candidate(
        engine,
        q,
        k,
        weights,
        starts,
        ends,
        k_scale,
        score_ends,
        cfg.math_mode,
        num_sms,
        kv_per_work_item=kv_per_work_item,
        resolved_config=cfg,
    )
    # Pooled recovery also consumes K2's count cursors.
    cursors = arguments[5]
    return compiled, arguments, cursors
