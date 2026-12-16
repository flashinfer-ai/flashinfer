# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.

"""Bind the prefill scorer to the public workspace and selector."""

from dataclasses import replace

import torch
from cutlass.cute.arch import WARP_SIZE

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.candidate_publication import (
    candidate_records_per_row,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.sample_count_policy import (
    sampler_reference_policy,
)

from .attn_score_config import WorkloadKey, candidate_role_registers, is_sm100_family
from .attn_score_math import ATTN_SCORE_TILING
from .attn_score_tactics import (
    AttnScoreTactic,
    CandidatePlan,
    validate_max_partitions,
)


def _candidate_tiling(heads, rows, num_sms, math_mode, arch, tactic=None):
    if tactic is not None and (
        tactic.store_warpgroup is True
        or tactic.query_interleaved is True
        or (tactic.epi_wg_kv or 1) != 1
        or (tactic.epi_wg_q or 4) != 4
    ):
        return None
    if not is_sm100_family(arch) or math_mode not in ("relu_fast", "relu_strict"):
        return None
    columns = 256
    if columns % heads:
        return None
    tile = columns // heads
    slices = 4
    registers = candidate_role_registers(
        WorkloadKey(scorer="candidate", num_heads=heads, epi_wg_kv=1, epi_wg_q=slices),
        store_warpgroup=False,
    )[0]
    # The full TMEM fragment overlaps six publisher-state registers per query.
    # Exhausting the math budget spills bounds and thresholds into local memory.
    fragment = columns // slices
    publication = 6 * (tile // slices)
    # SASS overlaps independent row chains when their columns share one TMEM load.
    width = fragment if tile > slices else min(32, fragment)
    if fragment + publication >= registers:
        # SASS spills the full fragment; narrow chunks leave room for reduction state.
        width = 16
        reduction = {"relu_fast": 16, "relu_strict": 32}[math_mode]
        if min(fragment, 2 * width) + publication + reduction >= registers:
            return None
    # A wider MMA amortizes issue and scale-ring work across a full query wave.
    if (rows + tile - 1) // tile >= num_sms:
        return tile, width
    return None


def pooled_options(plan, heads):
    """Return the baseline pooled stage and epilogue settings."""
    registers = 128
    return dict(
        tile_kv=128,
        stage_unroll=2,
        epi_wg_q=1,
        store_warpgroup=True,
        num_q_stages=2,
        num_kv_stages=3,
        num_umma_stages=2,
        query_interleaved=False,
        math_registers=registers,
        store_registers=96,
        specialized_registers=32,
        tmem_ld_wait="chunk",
        tmem_ld_width=16,
        # SASS: cached weights overlapping a full reduction fragment spill at this budget.
        weight_in_smem=plan.query_columns + heads >= registers,
        sched_mode="clc" if plan.split_kv == 2 else "grid_stride",
    )


def work_item_length(cfg, rows, num_sms, arch, tactic=None):
    """Choose the prepared KV quantum from query geometry and wave size."""
    requested = getattr(tactic, "kv_per_work_item", None)
    if requested is not None:
        return cfg.work_item_length(requested)
    unroll = cfg.unroll_tokens
    if cfg.epi_wg_kv != 1 or getattr(tactic, "stage_unroll", None) is not None:
        return cfg.work_item_length()
    quantum = 512
    if cfg.banked_candidates and cfg.tile_q != cfg.epi_wg_q:
        tiling = _candidate_tiling(
            cfg.num_heads, rows, num_sms, cfg.math_mode, arch, tactic
        )
        if tiling is None or tiling[0] != cfg.tile_q:
            quantum = 256
    return cfg.work_item_length((quantum + unroll - 1) // unroll * unroll)


def capacity_profile_engine(
    constructor,
    q,
    weights,
    live_starts,
    live_ends,
    *,
    k,
    k_scale,
    compression_ratio,
    score_bounds,
    sampler_tactic,
    score_dtype=None,
    **options,
):
    """Prepare private stages for a full contiguous, causal K extent."""
    from .attn_score_tactics import use_tactic
    from .runner import _fill_profile_fp8

    # A zero serving weight makes every candidate tie, even at full capacity.
    if options["uniform_query_weight"]:
        weights = 128**-0.5
    rows, keys = q.shape[0], k.shape[0]
    starts = torch.zeros_like(live_starts)
    ends = torch.arange(1, rows + 1, dtype=torch.int32, device=q.device)
    ends.add_(keys * compression_ratio - rows).floor_divide_(compression_ratio)
    ends.clamp_min_(0)
    if not (torch.equal(live_starts, starts) and torch.equal(live_ends, ends)):
        # Live prefixes can leave Q and K padding uninitialized.
        generator = torch.Generator(device=q.device).manual_seed(0)
        q, k = torch.empty_like(q), torch.empty_like(k)
        _fill_profile_fp8(q, generator)
        _fill_profile_fp8(k, generator)
        if isinstance(weights, torch.Tensor):
            weights = torch.full_like(weights, 128**-0.5)
        k_scale = torch.ones_like(k_scale)
    score_ends = (
        torch.where(ends > options["top_k"], ends, starts) if score_bounds else None
    )
    if score_dtype is not None:
        options["_token_score_buffers"] = (
            torch.empty((rows, options["top_k"]), dtype=score_dtype, device=q.device),
            torch.empty_like(starts),
        )
    with use_tactic(None, sampler=sampler_tactic):
        return constructor(
            q,
            k,
            weights,
            starts,
            ends,
            k_scale=k_scale,
            compression_ratio=compression_ratio,
            _score_ends=score_ends,
            **options,
        )


def prefill_tuning_tactics(tactics, max_partitions):
    """Keep eligible offers in the order provided by the shortlist."""
    validate_max_partitions(max_partitions)
    plans = {}
    for tactic in tactics:
        if max_partitions is None or tactic.partitions <= max_partitions:
            plans.setdefault(tactic.key(), tactic)
    return tuple(plans.values())


def default_plan(split_kv, max_partitions):
    """Build the geometry-derived plan before applying a shortlist offer."""
    validate_max_partitions(max_partitions)
    return CandidatePlan(
        split_kv=min(split_kv, max_partitions // 4),
        tactic=AttnScoreTactic(),
    )


def resolved_drain(plan, cfg):
    """Represent the chosen drain as an offer that can be compiled again."""
    if (
        plan.publication == "banked"
        and cfg.tmem_ld_wait == "eager"
        and plan.tactic.tmem_ld_wait != "eager"
        and (
            plan.tactic.tmem_ld_wait is not None
            or plan.tactic.tmem_ld_width is not None
        )
    ):
        return replace(
            plan,
            tactic=replace(
                plan.tactic, tmem_ld_wait="eager", tmem_ld_width=cfg.tmem_ld_width
            ),
        )
    return plan


def kv_parts(rows, tile_q, num_sms):
    """Split underfilled queries across two KV parts."""
    tiles = (rows + tile_q - 1) // tile_q
    return 2 if tiles * 2 <= num_sms else 1


def default_split(heads, rows, sms, math_mode, arch):
    tile = candidate_tile(heads, rows, sms, math_mode=math_mode, arch=arch)
    return kv_parts(rows, tile, sms)


def prefill_capacity(heads, top_k, keys):
    """Candidate arena for the plain FP8 benchmark and compile fixtures."""
    cols = ((keys + 255) // 256) * 256
    if keys <= 4 * top_k:
        return cols
    capacity = candidate_records_per_row(cols, heads, top_k, 3 * cols // 16)
    if heads == 32 and top_k != 2048 and 32 * top_k <= cols <= 64 * top_k:
        capacity = max(capacity, min(cols, 10 * top_k))
    if heads in (32, 64) and top_k == 2048 and keys <= 8 * top_k:
        capacity = max(capacity, min(cols, 3 * top_k))
    return capacity


def candidate_tile(
    heads,
    rows,
    num_sms,
    *,
    math_mode="relu_fast",
    arch=None,
    tactic=None,
):
    """Reduce the natural query tile until it can fill the device or reaches 16."""
    if tactic is not None and tactic.tile_q is not None:
        return tactic.tile_q
    tile = max(4, 128 // heads)
    while tile > 16 and (rows + tile - 1) // tile < num_sms:
        tile //= 2
    policy = _candidate_tiling(heads, rows, num_sms, math_mode, arch, tactic)
    return policy[0] if policy is not None else tile


def banked_tiling(heads, rows, num_sms, math_mode, arch, tile, streams, tactic):
    """Resolve default banked stage depths, drain width and work unit."""
    wide_tile, width = _candidate_tiling(
        heads, rows, num_sms, math_mode, arch.name, tactic
    ) or (None, 32)
    wide = tile == wide_tile and streams == 1
    tiling = replace(
        ATTN_SCORE_TILING,
        tile_q=tile,
        num_q_stages=2,
        num_kv_stages=4 if wide else 3,
        num_umma_stages=2,
        tmem_ld_width=width if wide else 32,
    )
    if wide:
        requested = tactic or AttnScoreTactic()
        if requested.stage_unroll is None:
            blocks = max(1, (requested.tile_kv or tiling.mma_m) // tiling.mma_m)
            tactic = replace(
                requested, stage_unroll=max(1, tiling.num_kv_stages // blocks)
            )
    return tiling, tactic


def stream_tiling(tiling, arch, tile, heads, streams):
    """Cap the accumulator stages at the TMEM fit across independent streams."""
    return replace(
        tiling,
        num_umma_stages=min(
            tiling.num_umma_stages, arch.tmem_columns // (tile * heads * streams)
        ),
    )


def eager_drain(cfg, *, arch, qkv_dtype, keys, top_k, tactic, prefer_eager):
    """Release the accumulator before reduction and bank publication.

    With more rows per group, the chunk drain can start reducing a row
    while the eager drain is still collecting accumulator values and scales.
    """
    # The range of 32 to 64 held values is fitted from eager-drain timings.
    if (
        qkv_dtype == "fp8"
        and keys is not None
        and top_k is not None
        and keys > top_k
        and (
            prefer_eager
            or tactic is None
            or (tactic.tmem_ld_wait is None and tactic.tmem_ld_width is None)
        )
        and is_sm100_family(arch.name)
        and cfg.sched in ("grid_stride", "clc")
        and cfg.epi_wg_kv == 1
        and cfg.queries_per_epi_wg <= 2
        and 32 <= cfg.eager_fragment_values <= 64
        and not cfg.has_store_wg
        and not cfg.query_interleaved
        and cfg.tmem_ld_wait != "eager"
    ):
        return dict(tmem_ld_wait="eager", tmem_ld_width=32)
    return None


def paired_append(cfg, *, arch, qkv_dtype, keys, top_k, tactic, capacity):
    """Skip empty banked pairs when both density bounds are sparse."""
    return (
        qkv_dtype == "fp8"
        and is_sm100_family(arch.name)
        and cfg.can_pair_banked_appends
        and (tactic is None or tactic.skip_popc is None)
        and keys is not None
        and top_k is not None
        # At TopK density, two warp-sized rows contain at most one candidate on average.
        and keys >= cfg.bank_append_pair_rows * WARP_SIZE * top_k
        and keys >= cfg.bank_append_keys_per_slot * capacity
    )


def selector(kv_parts, split_kv):
    """Select the precounted variant matching the banked publication topology."""
    if split_kv != kv_parts:
        return "paired"
    return "single" if kv_parts == 1 else None


def sampler_config_options(attrs):
    """Use the reference sampling policy and default PrimsTS pipeline."""
    policy = sampler_reference_policy(attrs)
    return dict(
        epi_wg_q=4,
        epi_wg_kv=1,
        tile_kv=128,
        num_q_stages=1,
        num_kv_stages=2,
        num_umma_stages=2,
        k_scale_load_role="load",
        num_scale_stages=2,
        # SASS spills proposal loop state under a uniform register ceiling.
        # Give math more registers while ingress returns its unused CTA pool.
        math_registers=104,
        specialized_registers=None,
        static_register_pool=False,
        store_registers=32,
        sched_mode="grid_stride",
        store_warpgroup=False,
        sample_shape_keys=policy["shape_keys"],
        sample_coverage=policy["coverage"],
        sample_parallel_proposal=policy["parallel_proposal"],
        sample_extend_short=policy["extend_short"],
    )


def bind_prefill_sampler_tactic(sampler_backend, requested, *, has_sample_config):
    """Resolve the sampler in the current prefill offer."""
    from .attn_score_tactics import active_sampler_tactic, uses_reference_sampler
    from .sample.attn_score_tactics import SamplerTactic

    if sampler_backend == "cutedsl":
        return None
    if requested:
        return SamplerTactic(**dict(requested))
    if sampler_backend == "primsts":
        return SamplerTactic()
    if not has_sample_config or uses_reference_sampler():
        return None
    return active_sampler_tactic() or SamplerTactic()


def sampler_launch_options(cfg, arch, num_sms, groups, options):
    """Default to one persistent wave and fit its scale and accumulator rings."""
    if arch is None or not is_sm100_family(arch.name):
        return options
    if groups > num_sms * cfg.sample_occupancy_multiplier:
        # The math warpgroups alone occupy over half the register file.
        # Run one resident wave ahead of K2 once the direct grid needs persistence.
        options.setdefault("sample_occupancy_multiplier", 1)
    scale_stages = options.get("num_scale_stages", cfg.resolved_num_scale_stages)
    accumulator_stages = options.get("num_umma_stages", cfg.num_umma_stages)
    if (
        groups > num_sms
        and (cfg.sample_fixed == 0 or cfg.sample_fixed > cfg.tile_kv)
        and scale_stages == accumulator_stages
    ):
        # Local-memory spills appear before accumulator and scale barrier waits.
        # Share the accumulator barrier and shorten the LDTM chunks.
        options.update(
            k_scale_load_role="mma",
            num_scale_stages=None,
            scale_before_kv_wait=False,
            tmem_ld_width=16,
        )
    return options
