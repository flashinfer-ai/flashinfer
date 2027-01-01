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

from flashinfer.autotuner import AutoTuner, autotuner as _autotuner_mod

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
    return [sampler, *engine._candidate_chains[candidate]], prepared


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
    engine._candidate_plan = choice
    engine.tactic = engine._table_candidate_indices[choice]
    if hasattr(engine, "_candidate_configs"):
        engine._candidate_config = engine._candidate_configs[
            replace(choice, sampler=None)
        ]
    if bind_rows := getattr(engine, "_bind_candidate_rows", None):
        bind_rows()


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
            chain, _ = _prepare_prefill_chain(trial, trial_choices[index])

            def launch():
                for _, stage in chain:
                    stage.run()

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
            ),
            tactic_keys=tactic_keys,
            tactic_indices=tactic_indices,
        )
        try:
            choice = runner.tactic(
                runner.choose_index(tuner, device, lookup_only=lookup_only)
            )
        finally:
            trial = None
    select_prefill_candidate(engine, choice)


def ensure_prefill_candidate(engine, *, lookup_only=False):
    """Select the active prefill candidate chain when tuner sources change."""
    if not torch.cuda.is_current_stream_capturing() and engine._candidate_choices:
        tuner = AutoTuner.get()
        generation = _autotuner_mod._winner_sources_generation
        v2_local = tuner._v2_local
        transient = (
            tuner._has_active_tactic_overrides()
            or tuner._active_managed_store is not None
            or v2_local.replay_report is not None
            or v2_local.strict_replay
        )
        if (
            tuner.is_tuning_mode
            or transient
            or getattr(engine, "_candidate_offer_generation", None) != generation
        ):
            _select_prefill_offer(engine, lookup_only=lookup_only)
            engine._candidate_offer_generation = (
                None
                if transient or (lookup_only and tuner.is_tuning_mode)
                else (
                    _autotuner_mod._winner_sources_generation
                    if tuner.is_tuning_mode
                    else generation
                )
            )


def run_prefill_candidate(engine, *, lookup_only=False):
    """Select a joint sampler and candidate plan with recovery included in tuning."""
    ensure_prefill_candidate(engine, lookup_only=lookup_only)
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
    kv_per_work_item=None,
    packed_kv_origin=False,
    resolved_config=None,
    expected_config=None,
):
    """Compile the candidate stage against the caller-owned buffers."""
    heads, m, n, sms = q.shape[1], q.shape[0], k.shape[0], num_sms
    arch = attn_score_arch(torch.cuda.get_device_capability(q.device))
    if arch is None:
        raise ValueError("PrimsTS candidate requires an SM10x device")
    # Eight selector header words precede the banks.
    capacity = engine.candidates.shape[1] - 8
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
    unit = kernel.cfg.work_item_length(kv_per_work_item)
    bank_span = kernel.cfg.candidate_buffers(m, capacity).segment_capacity
    engine._candidate_config = kernel.cfg
    score_ends = ends if score_ends is None else score_ends
    # Views bind the origin buffers directly; no payload is reformatted.
    filter_args = (
        k.view(torch.uint8),
        q.view(torch.uint8).reshape(-1, 128, 1),
        weights,
        engine.candidates,
        starts,
        engine.counts,
        score_ends,
        starts,
        starts,
        engine.thresholds,
        k_scale,
        n,
        (m + tile - 1) // tile,
        capacity,
        bank_span,
        unit,
    )
    kernel.capacity_staged = getattr(engine, "_capacity_staged", True)
    filt = _compile_prefill_candidate(kernel, filter_args, arch)
    return filt, filter_args


def _compile_prefill_candidate(kernel, arguments, arch):
    options = f"--enable-tvm-ffi --gpu-arch {arch.name}"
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
        arch.name,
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
    rows, heads, dim = q.shape
    if (heads, dim, cfg.pdl) != (cfg.num_heads, cfg.head_dim, engine.pdl):
        raise TacticRejected(
            "pooled config does not match the caller's Q or PDL contract"
        )
    # Segmented records follow the selector's eight header words.
    capacity = engine.candidates.shape[1] - 8
    buffers = cfg.candidate_buffers(rows, capacity)
    arch = attn_score_arch(torch.cuda.get_device_capability(q.device))
    if arch is None:
        raise ValueError("PrimsTS candidate requires an SM10x device")
    if kv_per_work_item is None:
        kv_per_work_item = prefill_binding.work_item_length(
            cfg, rows, num_sms, arch.name
        )
    cursors = torch.empty(buffers.counts, dtype=torch.int32, device=q.device)
    score_ends = ends if score_ends is None else score_ends
    arguments = (
        k.view(torch.uint8),
        q.view(torch.uint8).reshape(-1, dim, 1),
        weights,
        engine.candidates[:, 8:],
        starts,
        cursors,
        score_ends,
        starts,
        starts,
        engine.thresholds.view(torch.int32),
        k_scale.view(1, -1),
        k.shape[0],
        (rows + cfg.tile_q - 1) // cfg.tile_q,
        capacity,
        buffers.segment_capacity,
        cfg.work_item_length(kv_per_work_item),
    )
    kernel = PrimsTSFP8MQASelectiveLogitsKernel.from_config(cfg, num_sms)
    engine._candidate_config = cfg
    kernel.capacity_staged = getattr(engine, "_capacity_staged", True)
    return _compile_prefill_candidate(kernel, arguments, arch), arguments, cursors
