# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.

"""Bind the paged scorer and its metadata to a decode workload."""

import dataclasses
import math
from contextlib import suppress
from dataclasses import replace

import cutlass
from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP

from . import attn_score_prefill_binding as prefill_binding
from .attn_score_config import (
    TacticRejected,
    AttnScoreArchitectures,
    ScaleLoadSmemBudgetError,
    is_sm100_family,
    decode_request_work_unit,
)
from .attn_score_math import ATTN_SCORE_TILING
from .sample.attn_score_config import decode_sample_capacity
from .sample.gmem_out_resources import ThresholdOutLayout

# The single-stream buffered scorer has service, math and store warpgroups.
_PAGED_SINGLE_STREAM_THREADS = 3 * WARPS_PER_WARPGROUP * WARP_SIZE


def single_stream_tactic(
    kernel,
    *,
    global_pooled,
    balanced_kv,
    tile_q,
    math_mode,
    expected_units,
    requested,
    num_sms,
    small_units_per_cta,
):
    from .attn_score_tactics import AttnScoreTactic

    tactic = None
    automatic_scale_interleave = False
    if (
        global_pooled
        and balanced_kv
        and tile_q == 1
        and math_mode == "relu_fast"
        and expected_units is not None
        and kernel.cfg.buffered_store
        and kernel.cfg.num_umma_stages >= 2
        and not kernel.cfg.publish_pipeline
        and (
            requested is None
            or all(
                getattr(requested, name) is None
                for name in ("tile_kv", "stage_unroll", "epi_wg_kv")
            )
        )
    ):
        cfg = kernel.cfg
        depth = requested.num_umma_stages if requested is not None else None
        automatic_depth = depth is None
        # Keep scale interleaving's full-grid cutoff when joining item rounds.
        automatic_scale_interleave = (
            automatic_depth and expected_units >= num_sms * small_units_per_cta
        )
        if automatic_depth:
            depth = 4 if _balanced_paired_kv(expected_units, num_sms) else 2
        stage_limit, slots = 256, 2
        if (
            automatic_depth
            and _balanced_paired_kv(expected_units, num_sms)
            and expected_units <= 16 * num_sms
        ):
            # Preserve the selected accumulator depth when widening a stage.
            stage_limit, slots = 512, depth
        blocks = min(cfg.tmem_columns, 512) // (slots * cfg.tmem_slice_cols)
        stage = min(stage_limit, cfg.mma_m * (1 << (blocks.bit_length() - 1)))
        if automatic_depth:
            stage_cols = stage // cfg.mma_m * cfg.tmem_slice_cols
            slots = min(cfg.tmem_columns, 512) // stage_cols
            depth = min(depth, 1 << (slots.bit_length() - 1))
        # With two prepared rounds, four KV peers can read a complete
        # score row. Pick the warp layout before grouping the MMA stages.
        store_keys = 2 * cfg.mma_m
        if 2 * expected_units > num_sms * small_units_per_cta:
            store_keys *= 2
        store_warps = cfg.store_warps_for_blocks(store_keys // cfg.mma_m, 1)
        tactic = AttnScoreTactic(
            tile_kv=stage,
            stage_unroll=(store_warps * cfg.mma_m + stage - 1) // stage,
            epi_wg_kv=1,
            num_umma_stages=depth,
            store_warps_kv=store_warps if store_warps > stage // cfg.mma_m else None,
        )
    return tactic, automatic_scale_interleave


def _balanced_paired_kv(total_units, num_sms):
    # Minimum prepared 512-key work units per SM for the paired-stream tactic.
    return total_units is not None and total_units >= 13 * num_sms


def _balanced_kv_per_work_item(total_units, num_sms, small_units_per_cta):
    return 256 if total_units // num_sms < small_units_per_cta else 512


def decode_work_item(
    plan, *, max_keys, override=None, fixed_group=False, automatic_stage=True
):
    """Resolve the prepared launch quantum in keys."""
    cfg = plan.kernel.cfg
    prepared = getattr(plan.kernel, "work_size_identity", None)
    if override is None and fixed_group and cfg.sched != "grid_stride":
        override = cfg.unroll_tokens
    if override is None and cfg.banked_candidates and cfg.tile_q == cfg.epi_wg_q == 1:
        override = max(cfg.unroll_tokens, 4 * cfg.mma_m)
    return _resolve_work_item_length(
        cfg,
        query_tiles=plan.query_tiles,
        max_keys=max_keys,
        num_sms=plan.kernel.num_sms,
        # Without prepared counts, preserve the minimum cold launch quantum.
        prepared_units=prepared[0] if prepared is not None else 0,
        small_units_per_cta=prepared[2] if prepared is not None else 1,
        automatic_stage=automatic_stage,
        override=override,
    )


def _resolve_work_item_length(
    cfg,
    *,
    query_tiles,
    max_keys,
    num_sms,
    override=None,
    prepared_units=None,
    small_units_per_cta=1,
    automatic_stage=True,
):
    if (
        override is None
        and cfg.global_pooled
        and cfg.sched == "grid_stride"
        and cfg.cta_shards is None
        and cfg.kv_splits == 1
    ):
        # Keep a whole query tile on its CTA by default. Smaller runtime
        # quanta trade input setup for more frequent publication.
        quantum = cfg.unroll_tokens
        groups = max(1, (max_keys + quantum - 1) // quantum)
        override = min(groups, 0x7FFFFFFF // quantum) * quantum
    if override is not None or not cfg.runtime_work_units:
        return cfg.work_item_length(override)
    units = (
        query_tiles * ((max_keys + 511) // 512)
        if prepared_units is None
        else prepared_units
    )
    # A single-row buffered stream can join two rounds once there is
    # enough work to amortize its first-item setup.
    unit = _balanced_kv_per_work_item(units, num_sms, small_units_per_cta)
    if (
        automatic_stage
        and cfg.tile_q == cfg.epi_wg_kv == 1
        and cfg.buffered_store
        and cfg.math_mode == "relu_fast"
        and 2 * units > num_sms * small_units_per_cta
    ):
        unit = max(unit, 512)
    unit = max(unit, cfg.unroll_tokens)
    if cfg.inline_balanced:
        unit = _shorten_decode_work_item(
            cfg,
            unit,
            query_tiles=query_tiles,
            max_keys=max_keys,
            num_sms=num_sms,
        )
    return cfg.work_item_length(max(unit, cfg.unroll_tokens))


def _long_stage_run(stages, num_sms):
    """Whether prepared stages give each SM a long run (48 or more stages)."""
    return stages >= 48 * num_sms


def _shorten_decode_work_item(cfg, unit, *, query_tiles, max_keys, num_sms):
    """Shorten prepared BALANCE items when the store can amortize the refills."""

    # Keep the unroll and its banks while shortening the scheduler quantum.
    if not (
        cfg.runtime_work_units
        and cfg.buffered_store
        and cfg.epi_wg_kv == cfg.blocks_per_unit == 1
        and unit == 4 * cfg.tile_kv
        and cfg.num_kv_ring_stages % 4 != 0
        and cfg.num_umma_stages % 4 != 0
    ):
        return unit

    stage_tokens = cfg.tile_kv
    shorter = 2 * stage_tokens
    prepared_stages = query_tiles * ((max_keys + stage_tokens - 1) // stage_tokens)
    if not cfg.warp_local_store or cfg.resolved_store_warps_kv != 2:
        return unit

    # SASS unrolls the drain for every compiled stage and query group.
    # NCU shows instruction-fetch stalls on long runs with that expansion.
    # Halving the item doubles first-block page metadata loads, so require
    # multiple groups to pay for the refills and multiple slots per bank
    # to overlap the shorter items.
    if (
        cfg.store_q_groups > 1
        and cfg.cols_per_epi_wg > cfg.tmem_ld_width
        and cfg.num_umma_stages > 2
        and _long_stage_run(prepared_stages, num_sms)
    ):
        return shorter

    # With one TMEM load per drain and up to four items per CTA, saving half
    # an item reduces the longest CTA's prepared work by at least one eighth.
    if cfg.cols_per_epi_wg <= cfg.tmem_ld_width:
        current = unit
        current_items = query_tiles * ((max_keys + current - 1) // current)
        short_items = query_tiles * ((max_keys + shorter - 1) // shorter)
        items_per_cta = (current_items + num_sms - 1) // num_sms
        short_items_per_cta = (short_items + num_sms - 1) // num_sms
        if items_per_cta <= 4 and short_items_per_cta < 2 * items_per_cta:
            return shorter
    return unit


def store_layout(global_pooled, publish_pipeline):
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        active_tactic,
    )

    tactic = active_tactic()
    requested = tactic.store_warpgroup if tactic is not None else None
    pipeline = (
        _decode_publish_pipeline(global_pooled)
        if publish_pipeline is None
        else publish_pipeline
    )
    store = not pipeline if requested is None else requested
    groups = (tactic.epi_wg_q or 1) if tactic is not None else 1
    return store, (groups if store else None), pipeline


def paired_kv(
    *,
    tile_q,
    balanced_kv,
    math_mode,
    store,
    query_groups,
    requested,
    publish_pipeline,
    global_pooled,
    tactic,
    staging_bytes,
    queued_buffer_bytes,
    expected_units,
    num_sms,
):
    return (
        tile_q == 1
        and balanced_kv
        and math_mode == "relu_fast"
        and store
        and query_groups == 1
        and (
            requested is None
            or (
                requested.epi_wg_kv in (None, 2) and requested.stage_unroll in (None, 2)
            )
        )
        and not (
            _decode_publish_pipeline(global_pooled)
            if publish_pipeline is None
            else publish_pipeline
        )
        and (tactic.buffered_store is True or staging_bytes <= queued_buffer_bytes)
        and _balanced_paired_kv(expected_units, num_sms)
    )


def pad_q_collectors(cfg, *, global_pooled, balanced_kv, page_size, requested):
    padding = (
        global_pooled
        and balanced_kv
        and page_size > 0
        and cfg.tile_q == 1
        and cfg.epi_wg_kv == 1
        and cfg.buffered_store
    )
    if requested is not None and requested.pad_q_collectors is not None:
        padding = requested.pad_q_collectors
    return padding


def candidate_tune_config(
    plan,
    cfg,
    *,
    use_default_epilogue,
    balanced_kv,
    requested_inline,
    requested,
    store_fields,
    store_overrides,
    arch,
    max_keys,
    next_n,
    num_sms,
    expected_units,
):
    if (
        use_default_epilogue
        and balanced_kv
        and requested_inline is not True
        and getattr(requested, "cta_shards", None) is None
        and getattr(requested, "_auto_shards", None) is not False
    ):
        cfg = _default_sharded_decode_config(plan, arch.name, max_keys, num_sms)
    explicit_store_layout = requested is not None and any(
        getattr(requested, field) is not None for field in store_fields
    )
    explicit_pipeline = requested is not None and any(
        getattr(requested, field) is not None
        for field in (
            "num_q_stages",
            "num_kv_stages",
            "num_umma_stages",
            "tmem_ld_width",
            "weight_in_smem",
            "math_registers",
        )
    )
    tune_store_rounds = False
    if (
        use_default_epilogue
        and next_n > 1
        and cfg.tile_q > 1
        and cfg.buffered_store
        and not explicit_store_layout
    ):
        stages = plan.query_tiles * ((max_keys + cfg.tile_kv - 1) // cfg.tile_kv)
        # Preserve the short-work topology before changing the
        # publication and accumulator pipeline budgets.
        if stages >= 4 * num_sms:
            # Use another slot once a CTA has a longer stage run to overlap.
            depth = 3 if _long_stage_run(stages, num_sms) else 2
            cfg = _decode_multirow_epilogue(
                cfg, max_accumulator_stages=depth, tune_pipeline=not explicit_pipeline
            )
            tune_store_rounds = not store_overrides
    if store_overrides:
        cfg = replace(cfg, **store_overrides)
    if tune_store_rounds:
        store_keys = _balanced_kv_per_work_item(expected_units or 0, num_sms, 1)
        if cfg.inline_balanced:
            store_keys = _shorten_decode_work_item(
                cfg,
                store_keys,
                query_tiles=plan.query_tiles,
                max_keys=max_keys,
                num_sms=num_sms,
            )
        cfg = _fit_decode_store_rounds(
            cfg,
            blocks=max(cfg.blocks_per_unit, store_keys // cfg.mma_m),
            query_tiles=plan.query_tiles,
            num_sms=num_sms,
        )
    return cfg


def workspace_metadata(sampler, *, inline_balanced, sharded):
    # A sharded K2 needs only tile bounds, which the pipeline sampler publishes.
    return (inline_balanced or sharded) and _decode_sample_pipeline_omits_metadata(
        sampler
    )


def _decode_sample_pipeline_omits_metadata(tactic):
    from flashinfer.experimental.attn_scores.selective_decode import (
        _has_decode_sample_pipeline,
    )

    if not _has_decode_sample_pipeline(tactic):
        return False
    return tactic.sched_mode not in ("balanced", "regular")


def _default_sharded_decode_config(plan, arch, max_keys, num_sms):
    from flashinfer.experimental.attn_scores.selective_decode import (
        _sharded_decode_config,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        AttnScoreTactic,
    )
    from flashinfer.experimental.attn_scores.prims_ts.tmem_acc_resources import (
        _reuse_q_collectors,
    )

    cfg = plan.kernel.cfg
    if not (
        is_sm100_family(arch)
        and cfg.cta_shards is None
        and cfg.global_pooled
        and cfg.buffered_store
        and cfg.has_store_wg
        and not cfg.publish_pipeline
    ):
        return cfg
    reuse_collectors = _reuse_q_collectors(cfg)
    # Two and three CTAs are the supported resident launch bounds.
    for residency in (3, 2):
        with suppress(ValueError):
            layout = _sharded_decode_config(
                cfg, AttnScoreTactic(cta_shards=1, ctas_per_sm=residency)
            )
            # With two resident CTAs, keep collector reuse unless the shard
            # can issue a narrower MMA than the padded collector layout.
            if (
                residency == 2
                and reuse_collectors
                and layout.padded_mma_n >= cfg.padded_mma_n
            ):
                continue
            if layout.tile_q == 1 and not layout.smem_weights:
                # The single-row drain keeps the weights, one TMEM load and
                # four partial sums and four head terms live per thread.
                drain_registers = layout.cols_per_epi_wg + layout.tmem_chunk_cols(0) + 8
                if drain_registers > layout.math_registers:
                    continue
            shards = decode_shard_count(
                layout,
                query_tiles=plan.query_tiles,
                max_keys=max_keys,
                num_sms=num_sms,
            )
            if shards is not None:
                return replace(layout, cta_shards=shards)
    return cfg


def _decode_multirow_epilogue(cfg, *, max_accumulator_stages, tune_pipeline):
    """Resolve resource-bounded epilogue choices for a multi-row query tile."""
    from flashinfer.experimental.attn_scores.selective_decode import (
        _fit_decode_epilogue,
    )

    # Give live query rows up to half the warpgroup. Additional KV peers
    # help only when the publication unit contains more than one block.
    if cfg.epi_wg_kv in (1, 2):
        live_queries = min(cfg.tile_q, cfg.next_n or cfg.tile_q)
        reserved_query_warps = min(live_queries, cfg.num_store_warps // 2)
        kv_warps = cfg.store_warps_for_blocks(
            cfg.store_tile_blocks, reserved_query_warps
        )
        axes = (
            dict(
                store_warps_kv=kv_warps,
                store_warps_q=cfg.num_store_warps // kv_warps,
            )
            if kv_warps > 1
            else {}
        )
        layout = _fit_decode_epilogue(cfg, warp_local_store=True, **axes)
        if layout is None and axes:
            layout = _fit_decode_epilogue(cfg, warp_local_store=True)
        if layout is not None:
            cfg = layout

    if not tune_pipeline:
        return cfg

    # The accumulator allocation is rounded to a power of two; account for
    # the full rounded allocation when several CTAs share one SM.
    tmem = min(cfg.tmem_columns, 512) // (cfg.ctas_per_sm or 1)
    tmem = 1 << (tmem.bit_length() - 1)
    slots = min(max_accumulator_stages, tmem // (cfg.epi_wg_kv * cfg.tmem_stage_cols))
    for depth in range(slots, 1, -1):
        updated = _fit_decode_epilogue(cfg, num_umma_stages=depth)
        if updated is not None:
            cfg = updated
            break

    # Keep a chunk of TMEM load destinations and the reduction's temporary
    # registers alongside the weights, as in the paged direct-store budget.
    required = cfg.cols_per_epi_wg + cfg.tmem_chunk_cols(0) + WARP_SIZE
    registers = max(cfg.math_registers or 0, (required + 7) // 8 * 8)
    if registers <= 256:
        chunk_width = cfg.tmem_ld_width
        # Budget the register weights, one LDTM chunk, and reduction state.
        launch_registers = (
            AttnScoreArchitectures.default.registers_per_sm
            // _PAGED_SINGLE_STREAM_THREADS
        )
        if (
            cfg.cta_shards is None
            and cfg.epi_wg_q == cfg.epi_wg_kv == 1
            and cfg.cols_per_epi_wg > chunk_width
            and required > launch_registers
        ):
            chunk_width = min(chunk_width, 16)
        updated = _fit_decode_epilogue(
            cfg,
            math_registers=registers,
            weight_in_smem=False,
            tmem_ld_width=chunk_width,
        )
        if updated is not None:
            return updated
    if not cfg.weight_in_smem:
        updated = _fit_decode_epilogue(cfg, weight_in_smem=True)
        if updated is not None:
            return updated
    return cfg


def _fit_decode_store_rounds(cfg, *, blocks, query_tiles, num_sms):
    from flashinfer.experimental.attn_scores.selective_decode import (
        _fit_decode_epilogue,
    )
    from flashinfer.utils import ceil_div

    warps = cfg.num_store_warps
    kv_warps = cfg.resolved_store_warps_kv
    row_publishers = query_tiles * cfg.resolved_store_warps_q
    # NCU shows more cursor atomics and narrower stores with four KV
    # warps. Keep the query-axis groups when the current row publishers
    # cannot cover the persistent CTA grid.
    if not (
        cfg.sched == "balanced"
        and cfg.warp_local_store
        and cfg.epi_wg_kv == 1
        and kv_warps < warps <= blocks
        and row_publishers >= num_sms
    ):
        return cfg
    # SASS still loads a score vector and executes compaction for padded
    # query slots. Give all store warps one row if it removes a round.
    rounds = cfg.store_q_groups * ceil_div(blocks, kv_warps)
    if cfg.tile_q * ceil_div(blocks, warps) >= rounds:
        return cfg
    # Each KV warp owns an MMA block in the group it reads.
    unroll = max(cfg.stage_unroll, ceil_div(warps, cfg.blocks_per_unit))
    layout = _fit_decode_epilogue(
        cfg, stage_unroll=unroll, store_warps_kv=warps, store_warps_q=1
    )
    return cfg if layout is None else layout


def _balanced_scale_interleave(cfg):
    """Interleave later scale setup in multi-stage items with a two-slot ring."""
    return (
        cfg.k_scale_load_role == "mma"
        and cfg.epi_wg_kv == 1
        and cfg.num_umma_stages == 2
        and cfg.blocks_per_unit > 1
        and cfg.stage_unroll > 1
    )


def _decode_candidate_dispatch(
    next_n,
    num_heads,
    *,
    global_pooled=True,
    publish_pipeline=False,
):
    """Choose a request-local tile supported by the publication topology."""
    from flashinfer.experimental.attn_scores.selective_decode import (
        _decode_store_layout,
    )

    tight = _decode_candidate_tile(next_n, num_heads)
    store, _ = _decode_store_layout(global_pooled, publish_pipeline)
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        AttnScoreConfig,
    )

    padded = 1 if next_n == 1 else max(4, min(16, 128 // num_heads))
    if store:
        # Count padded MMA columns across all tiles of one request.
        compact_columns = max(8, (tight * num_heads + 7) // 8 * 8)
        padded_columns = max(8, (padded * num_heads + 7) // 8 * 8)
        compact_work = (next_n + tight - 1) // tight * compact_columns
        padded_work = (next_n + padded - 1) // padded * padded_columns
        # Prefer a single logical row, or remove padded MMA columns across a request.
        removes_padding = tight == 1 or compact_work < padded_work
        # Each store row needs one score chunk of 8-byte candidate records.
        fits_staging = (
            tight * AttnScoreConfig.mma_m * 8
            <= AttnScoreConfig.PAGED_PUBLISH_STAGE_BYTES
        )
        request_local = removes_padding and fits_staging
        return (tight if request_local else padded), request_local
    query_warpgroups = next(w for w in (4, 2, 1) if tight % w == 0)
    request_local = query_warpgroups == tight
    return (tight if request_local else padded), request_local


def _decode_publish_pipeline(global_pooled):
    if not global_pooled:
        return False
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        active_tactic,
    )

    tactic = active_tactic()
    return tactic.publish_pipeline is True if tactic is not None else False


def _decode_publish_buffer_bytes(global_pooled, tile_q, *, request_local=True):
    """Resolve the staging tactic before choosing a prepared workspace."""
    if not global_pooled:
        return None
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        AttnScoreConfig,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        active_tactic,
    )

    tactic = active_tactic()
    return (
        tactic.publish_buffer_bytes
        if tactic is not None and tactic.publish_buffer_bytes is not None
        # Bound one staging half across all logical rows in the tile.
        else min(
            2048,
            AttnScoreConfig.PAGED_PUBLISH_STAGE_BYTES
            // (1 << (tile_q - 1).bit_length()),
        )
        if request_local
        else 1024
    )


def _decode_candidate_tile(next_n, num_heads):
    """Keep a query tile inside one request and one 256-column MMA."""
    return min(next_n, 256 // num_heads)


def _decode_candidate_splits(query_tiles, num_sms, *, global_pooled):
    """Choose static KV splits for the prepared query-tile count."""

    return 1 if global_pooled else prefill_binding.kv_parts(query_tiles, 1, num_sms)


def decode_l2_raster_eligible(
    *,
    cfg,
    batch,
    max_keys,
    query_tiles_per_request,
    num_sms,
    l2_cache_bytes,
):
    """Pair query-tile readers when prepared FP8 K and FP32 scales exceed L2.

    Prepared capacity keeps the schedule ABI fixed during shorter graph replays.
    Whole CTA groups retain one balanced range per query-tile reader.
    """
    # NCU shows unchanged K TMA demand with fewer DRAM reads for paired readers.
    # Cache-resident KV does not need the additional query-stride metadata.
    return (
        cfg.runtime_work_units
        and query_tiles_per_request > 1
        and num_sms % query_tiles_per_request == 0
        and l2_cache_bytes > 0
        and batch * max_keys * (cfg.head_dim + cutlass.Float32.width // 8)
        > l2_cache_bytes
    )


def decode_scale_config(cfg, *, query_tiles, max_keys, num_sms):
    """Move scale transfers off the MMA issue warp for wide paged stages."""

    if not (
        cfg.runtime_work_units
        and cfg.inline_balanced
        and cfg.tile_q == cfg.next_n == 1
        and cfg.buffered_store
        and cfg.epi_wg_kv == 1
        # Four scale transfers per stage leave too little issue work to
        # amortize the extra barrier.
        and cfg.pages_per_block * cfg.blocks_per_unit >= 8
        and cfg.accumulator_stages_per_bank > 1
        and cfg.k_scale_load_role == "mma"
    ):
        return cfg
    # Require a prepared stage per SM before adding a producer to every CTA.
    prepared_stages = query_tiles * ((max_keys + cfg.tile_kv - 1) // cfg.tile_kv)
    if prepared_stages < num_sms:
        return cfg
    # The accumulator full barrier waits for both scale TMA bytes and UMMA.
    # NCU samples that wait before the scale LDS. Issue the stage's scale
    # transfers from the spare ingress warp. Each bank needs another slot
    # to issue scales for the next stage while the current stage drains.
    try:
        return replace(
            cfg, k_scale_load_role="load", num_scale_stages=cfg.num_umma_stages
        )
    except ScaleLoadSmemBudgetError:
        return cfg


def decode_shard_count(cfg, *, query_tiles, max_keys, num_sms):
    """Distribute whole scoring stages across the validated resident layout."""

    stages = (max_keys + cfg.mma_m - 1) // cfg.mma_m
    # A short tile pays the same CTA setup and final drain as a long tile.
    # Use the 256-stage lower bound qualified for sampled decode.
    if stages < 256:
        return None
    residency = cfg.ctas_per_sm
    # A shard needs a full KV ring and a stage to overlap after startup.
    stages_per_shard = cfg.num_kv_stages + 1
    if query_tiles * stages < 2 * stages_per_shard * num_sms * residency:
        return None
    # Fill one resident cohort and leave a smaller cohort to drain the tail.
    slots = num_sms * (2 * residency - 1)
    shards = min(stages // stages_per_shard, (slots + query_tiles - 1) // query_tiles)
    # With few independent query tiles, the repeated narrow drain on long
    # two-CTA shards outweighs the saved BALANCE setup. Keep short spans.
    if residency == 2 and query_tiles * residency < num_sms and stages > 32 * shards:
        return None
    resident_shards = num_sms * residency // query_tiles
    # A single wave reduces CTA and item setup (barrier and global-load instructions) at
    # unchanged MMA count. Bound the serial span per capped shard and
    # keep two SMs' worth of readers for single-row tiles without KV reuse.
    fits_wave = stages <= 128 * resident_shards and (
        cfg.tile_q > 1 or resident_shards >= 2 * residency
    )
    # Keep the uncapped grid when one wave would leave only one shard.
    if resident_shards >= 2 and (fits_wave or (residency == 3 and cfg.tile_q > 1)):
        shards = min(shards, resident_shards)
    return shards if shards > 1 else None


def decode_query_tile(
    cfg,
    *,
    arch,
    batch,
    max_keys,
    next_n,
    num_sms,
):
    """Balance rows across request-local decode tiles."""
    tile_q = cfg.tile_q
    # SASS shows Q collector reuse at N 256. Narrower tiles remove padded
    # accumulator columns while retaining the request's tile count.
    if (
        next_n > tile_q
        and tile_q * cfg.num_heads == 256
        and 8192 <= max_keys <= 262144
        and cfg.math_mode == "relu_fast"
        and cfg.page_size in (32, 64, 128)
        and is_sm100_family(arch)
        and num_sms == AttnScoreArchitectures.targets["sm_100f"].num_sms
    ):
        tiles = (next_n + tile_q - 1) // tile_q
        query_tiles = batch * tiles
        unit = decode_request_work_unit(
            max_keys, query_tiles, num_sms, cfg.tile_kv, cfg.unroll_tokens
        )
        # Below one wave, narrower tiles add per-tile work while prepared
        # units still leave SMs idle.
        if query_tiles * ((max_keys + unit - 1) // unit) >= num_sms:
            return (next_n + tiles - 1) // tiles
    return tile_q


_NARROW_MAX_CTAS_ITEMS_PER_SHARD = 2


def max_ctas_proposal_warps(tactic, capacity):
    from .sample.attn_score_sample_max_ctas_kernel import (
        _REFERENCE_PROPOSAL_SCORE_VECTOR,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_config import (
        _MAX_REFERENCE_PROPOSAL_WARPS,
        _PROPOSAL_CACHED_SCORES_PER_THREAD,
    )

    warps = tactic.proposal_warps or WARPS_PER_WARPGROUP
    if tactic.proposal != "reference":
        return warps
    draws_per_warp = WARP_SIZE * _PROPOSAL_CACHED_SCORES_PER_THREAD
    narrow_cache = WARPS_PER_WARPGROUP * draws_per_warp
    can_widen = (
        tactic.pdl_trigger in (None, "early", "score_complete")
        and narrow_cache <= capacity <= _MAX_REFERENCE_PROPOSAL_WARPS * draws_per_warp
    )
    if can_widen and capacity > narrow_cache and tactic.proposal_warps is None:
        # The adaptive histogram keeps each lane's vectors across the
        # CTA extrema reduction, then combines one histogram per warpgroup.
        warps = capacity // draws_per_warp
    if warps > WARPS_PER_WARPGROUP and (
        not can_widen
        or capacity > warps * draws_per_warp
        or capacity % (warps * WARP_SIZE * _REFERENCE_PROPOSAL_SCORE_VECTOR)
    ):
        raise TacticRejected(
            "wide reference proposals require overlapping parallel sampling "
            "and a score plane that fits the register cache"
        )
    return warps


def bind_decode_sampler_tactic(
    *,
    rows,
    smem_capacity,
    candidate,
    num_pages=None,
    inline_candidate=False,
    **workload,
):
    """Choose the PrimsTS scorer for a prepared paged decode binding."""
    next_n = workload.get("next_n", 1)
    tactic = _decode_sampler_offer(
        rows,
        inline_candidate=inline_candidate,
        workload=workload,
        candidate=candidate,
    )
    if tactic.tma_gather is False:
        return tactic
    try:
        tactic.validate_decode_gather4(
            arch=workload["arch"],
            head_dim=workload["head_dim"],
            page_size=workload["page_size"],
            smem_capacity=smem_capacity,
            num_pages=num_pages,
            rows=rows,
            next_n=next_n,
        )
    except TacticRejected:
        if tactic.tma_gather:
            raise
        return tactic
    return prefer_gather4(tactic)


def _decode_sampler_offer(rows, *, inline_candidate, workload, candidate):
    from .attn_score_tactics import active_sampler_tactic
    from .sample.attn_score_tactics import SamplerTactic

    explicit = active_sampler_tactic()
    if explicit is not None:
        explicit.validate_backend("decode")
        return explicit
    next_n = workload.get("next_n", 1)
    arch_name = workload["arch"]
    arch = AttnScoreArchitectures.targets.get(arch_name, AttnScoreArchitectures.default)
    sms = workload.get("device_sms") or workload.get("num_sms") or arch.num_sms
    abi = dict(workload, phase="decode", next_n=next_n)
    default = None
    if next_n > 1:
        if arch_name in AttnScoreArchitectures.targets or arch_name == "sm_100a":
            default = _shared_decode_sampler_default(
                rows, abi, arch=arch, sms=sms, candidate=candidate
            )
    elif (
        next_n == 1
        and (is_sm100_family(arch_name) or arch_name == "sm_100a")
        and rows > 0
        and workload["head_dim"] == 128
        and workload.get("balanced")
    ):
        geometry = dict(abi, arch=arch.name)
        default = _resident_decode_sampler_default(
            rows, geometry, arch=arch, sms=sms, candidate=candidate
        ) or _pipeline_decode_sampler_default(rows, geometry, sms=sms)
    default = default or SamplerTactic()
    return SamplerTactic(
        **_decode_proposal_fields(
            dict(default.key()),
            abi=abi,
            rows=rows,
            keys=abi["keys"],
            sms=sms,
            inline_candidate=inline_candidate,
            candidate=candidate,
        )
    )


def share_draws(tactic, next_n):
    return next_n > 1 and tactic.row_aligned and not tactic.score_tile_extrema


def max_ctas_query_tile(tactic, heads, next_n, smem_capacity):
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_config import (
        SampleConfigMaxCtas,
    )

    if tactic.tile_q is not None:
        return tactic.tile_q
    tile_q = SampleConfigMaxCtas.query_group_size(heads, next_n)
    columns = SampleConfigMaxCtas.padded_heads(heads)
    mma_n = tile_q * columns
    kv_stages = tactic.num_kv_stages or 1
    umma_stages = tactic.num_umma_stages or 1
    if mma_n * umma_stages > 512 or not SampleConfigMaxCtas.shared_tiles_fit(
        next_n,
        tile_q,
        mma_n,
        kv_stages,
        umma_stages,
        smem_capacity,
        query_columns=columns,
    ):
        return None
    return tile_q


def shared_sample_bounds(
    tactic,
    capacity,
    *,
    arch,
    math_mode,
    next_n,
    rows,
    score_rows,
    slots,
    sms,
    request_aligned,
):
    # Reuse bounds across tiles after an unrolled scan over query rows.
    min_window_tiles, max_bound_rows = 2, 8
    # Start the proposal after scoring when each grid fills an SM wave.
    return (
        is_sm100_family(arch)
        and math_mode == "relu_fast"
        and request_aligned
        and next_n <= max_bound_rows
        and tactic.tma_gather
        and tactic.proposal == "reference"
        and tactic.pdl_trigger is None
        and min(rows, slots) >= sms
        and capacity // ATTN_SCORE_TILING.mma_m
        >= min_window_tiles * (slots // score_rows)
    )


def cache_reference_proposal(tactic, rows, sms, capacity):
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_config import (
        _PROPOSAL_CACHED_SCORES_PER_THREAD,
    )

    from .sample.attn_score_sample_max_ctas_kernel import _REFERENCE_PROPOSAL_THREADS

    # Each reference proposal CTA caches one row's scores across its
    # extrema reduction when the grid fits in one SM wave.
    return (
        tactic.proposal == "reference"
        and rows <= sms
        and capacity <= _PROPOSAL_CACHED_SCORES_PER_THREAD * _REFERENCE_PROPOSAL_THREADS
    )


def max_ctas_slots(
    rows, score_rows, *, capacity, sms, tactic, balanced, request_aligned
):
    tiles_per_row = capacity // ATTN_SCORE_TILING.mma_m
    score_slots = _parallel_sampler_slots(
        score_rows, tiles_per_row, sms, balanced=balanced
    )
    if tactic.ctas_per_sm is not None:
        score_slots = min(tactic.ctas_per_sm * sms, score_rows * tiles_per_row)
    if tactic.cta_shards is not None:
        score_slots = score_rows * min(tactic.cta_shards, tiles_per_row)
    options = {"num_sms": sms, "_score_slots": score_slots}
    slots = options["_score_slots"] or max(1, sms // score_rows) * score_rows
    if request_aligned:
        slots = max(1, slots // score_rows) * score_rows
    umma = tactic.num_umma_stages or (1 if request_aligned else 2)
    keys = tactic.num_kv_stages or (umma if options["_score_slots"] is None else 1)
    return options, slots, umma, keys


def pipeline_sampler_grid(tactic, capacity, *, rows, sms, work_item_tokens):
    sample_units = (capacity + work_item_tokens - 1) // work_item_tokens
    grid = min((tactic.ctas_per_sm or 2) * sms, rows * sample_units)
    if tactic.cta_shards is not None:
        grid = rows * min(tactic.cta_shards, sample_units)
    return grid


def _wide_reference_fits_candidate(candidate, warps):
    from .sample.attn_score_sample_max_ctas_kernel import (
        _WIDE_REFERENCE_PROPOSAL_REGISTER_CAP,
    )

    # A single-MMA stage uses the shorter drain sequence in SASS. Apply
    # the co-residency register budget only to the multi-MMA stage path.
    if not candidate.cfg.pdl or candidate.cfg.tile_kv <= ATTN_SCORE_TILING.mma_m:
        return True
    granularity = AttnScoreArchitectures.default.register_granularity
    bound = max(candidate.threads, candidate.launch_thread_bound[0])
    register_cap = candidate.ptxas_max_registers
    if register_cap is None:
        register_cap = (
            AttnScoreArchitectures.default.registers_per_sm // bound // granularity
        ) * granularity
    rounded = ((register_cap + granularity - 1) // granularity) * granularity
    proposal_registers = warps * WARP_SIZE * _WIDE_REFERENCE_PROPOSAL_REGISTER_CAP
    return (
        candidate.threads * rounded + proposal_registers
        <= AttnScoreArchitectures.default.registers_per_sm
    )


def _co_resident_reference_proposal(
    tactic, capacity, candidate, *, rows, next_n, num_sms
):
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_config import (
        _PROPOSAL_CACHED_SCORES_PER_THREAD,
    )

    from .sample.attn_score_sample_max_ctas_kernel import (
        _REFERENCE_PROPOSAL_THREADS,
    )

    if tactic.implementation != "max_ctas" or tactic.proposal_warps is not None:
        return tactic
    score_tiles = capacity // ATTN_SCORE_TILING.mma_m
    static_row_wave = (
        tactic.cta_shards == score_tiles and rows * (score_tiles + 1) <= num_sms
    )
    # Two warpgroups halve the cached draws per lane. Keep the wider
    # proposal to two waves so the extra warps do not grow with batch size.
    # A single-query or static per-row scorer also feeds independent proposals.
    if (
        tactic.proposal == "reference"
        and tactic.pdl_trigger in (None, "early", "score_complete")
        and (next_n == 1 or tactic.row_aligned or static_row_wave)
        and not tactic.score_tile_extrema
        and capacity == _REFERENCE_PROPOSAL_THREADS * _PROPOSAL_CACHED_SCORES_PER_THREAD
        and rows <= 2 * num_sms
    ):
        tactic = dataclasses.replace(tactic, proposal_warps=2 * WARPS_PER_WARPGROUP)
    if not candidate.cfg.pdl or candidate.cfg.tile_kv <= ATTN_SCORE_TILING.mma_m:
        return tactic
    warps = max_ctas_proposal_warps(tactic, capacity)
    if warps != WARPS_PER_WARPGROUP and not _wide_reference_fits_candidate(
        candidate, warps
    ):
        return dataclasses.replace(tactic, proposal_warps=WARPS_PER_WARPGROUP)
    return tactic


def _legal_decode_sampler(tactic, abi, rows, sms):
    from .sample.attn_score_sample_max_ctas_kernel import (
        _validate_decode_sampler_geometry,
    )

    try:
        _validate_decode_sampler_geometry(tactic, abi, rows, abi["keys"], sms)
    except TacticRejected:
        return None
    return tactic


def _pipeline_decode_sampler_default(rows, workload, *, sms):
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_sample_max_ctas_kernel import (
        _PAGED_SAMPLE_ITEM_TILES,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tactics import (
        SamplerTactic,
    )

    tile_keys = ATTN_SCORE_TILING.mma_m
    samples = decode_sample_capacity(workload["keys"], workload["top_k"])
    tiles = samples // tile_keys
    # Keep query reuse when four-tile work already fits one SM wave. Splitting
    # that scorer into two waves can delay admission of its PDL-dependent K2.
    coalesced_items = math.ceil(tiles / _PAGED_SAMPLE_ITEM_TILES)
    if rows * coalesced_items <= sms:
        return None
    # Fill the two-slot scorer grid when the prepared sample work allows.
    # Use the largest power-of-two item up to four tiles to reuse the query.
    items_per_row = math.ceil(2 * sms / rows)
    item_limit = max(1, min(_PAGED_SAMPLE_ITEM_TILES, tiles // items_per_row))
    item_tiles = 1 << (item_limit.bit_length() - 1)
    if item_tiles == 2:
        return None
    tactic = SamplerTactic(
        backend="primsts",
        stage_unroll=item_tiles,
        num_kv_stages=2,
        num_umma_stages=1,
        allow_serial_accumulator=item_tiles > 1,
    )
    return _legal_decode_sampler(tactic, workload, rows, sms)


def _resident_decode_sampler_default(rows, workload, *, arch, sms, candidate):
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_sample_max_ctas_kernel import (
        _PAGED_SAMPLE_ITEM_TILES,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_config import (
        SampleConfigMaxCtas,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tactics import (
        SamplerTactic,
    )

    columns = SampleConfigMaxCtas.padded_heads(workload["num_heads"])
    min_tmem_columns = SampleConfigMaxCtas.min_tmem_columns
    # Two 64-column accumulators per CTA allow four CTAs in 512 TMEM columns.
    # The fit check below also budgets the actual accumulator and shared rings.
    target_residents = 4
    if rows > target_residents * sms:
        return None

    samples = decode_sample_capacity(workload["keys"], workload["top_k"])
    tile_keys = ATTN_SCORE_TILING.mma_m
    sample_tiles = samples // tile_keys
    # A single sample tile per CTA fills more SMs than the pipeline's
    # multi-tile items without adding another wave of Q and weight loads.
    if sample_tiles > 1 and rows * sample_tiles <= sms:
        tactic = _legal_decode_sampler(
            _static_row_sample_tactic(sample_tiles), workload, rows, sms
        )
        if tactic is not None:
            return tactic

    half_width = columns < min_tmem_columns
    # Partitions reload Q and weights. The measured small-grid bounds
    # amortize that replication and the separate proposal.
    min_query_columns = 2048
    min_sample_tiles = 32
    if 4 * rows < 3 * sms and (
        half_width
        or rows * columns < min_query_columns
        or sample_tiles < min_sample_tiles
    ):
        return None
    per_row = target_residents * sms // rows
    parts = min(1 << (per_row.bit_length() - 1), sample_tiles)
    # Supply at least two CTAs per SM so another CTA can run during a gather wait.
    if rows * parts < 2 * sms:
        return None
    # Two half-width accumulators fit one TMEM allocation. Use the measured
    # draw density for the separate proposer, up to the 8192-draw plane cap.
    keys_per_draw = 16
    min_draws = min(8192, (workload["keys"] + keys_per_draw - 1) // keys_per_draw)
    if half_width and (parts < 2 or samples < min_draws):
        return None
    item_tiles = _PAGED_SAMPLE_ITEM_TILES
    # Narrow head groups use less than half the minimum TMEM allocation.
    if 2 * columns < min_tmem_columns:
        # Static KV shards need no BALANCE prefix. The max_ctas scorer can
        # publish their bounds without adding a metadata or schedule node.
        if candidate.cfg.cta_shards is None:
            return None
        # Bound per-CTA gather work while the candidate store waits.
        if sample_tiles > parts * item_tiles * _NARROW_MAX_CTAS_ITEMS_PER_SHARD:
            return None
    umma_stages = 2 if sample_tiles <= parts * item_tiles else 1
    tmem = SampleConfigMaxCtas.tmem_allocation(columns, umma_stages)
    if (
        target_residents * tmem > arch.tmem_columns
        or not SampleConfigMaxCtas.shared_tiles_fit(
            1, 1, columns, 2, umma_stages, arch.smem_capacity // target_residents
        )
    ):
        return None

    # max_ctas partitions each row itself and publishes thresholds separately.
    # A pipeline's fused sample schedule and proposal are bypassed.
    tactic = SamplerTactic(
        backend="primsts",
        cta_shards=parts,
        gather_completion="mbarrier",
        gather_lookahead=1,
        implementation="max_ctas",
        mode="parallel",
        num_kv_stages=2,
        num_umma_stages=umma_stages,
        row_aligned=True,
    )
    return _legal_decode_sampler(tactic, workload, rows, sms)


def _shared_decode_sampler_default(rows, workload, *, arch, sms, candidate):
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_sample_max_ctas_kernel import (
        _DRIVER_SHARED_MEMORY_PER_BLOCK,
        DEFAULT_PROPOSAL_CTAS,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_config import (
        SampleConfigMaxCtas,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tactics import (
        SamplerTactic,
    )

    next_n = workload["next_n"]
    if rows < next_n or rows % next_n:
        return None

    requests = rows // next_n
    head_count = workload["num_heads"]
    if head_count <= 0:
        return None
    query_columns = SampleConfigMaxCtas.padded_heads(head_count)
    group = SampleConfigMaxCtas.query_group_size(head_count, next_n)
    columns = group * query_columns
    samples = decode_sample_capacity(workload["keys"], workload["top_k"])
    sample_tiles = samples // ATTN_SCORE_TILING.mma_m
    # Split by whole sample tiles across a few waves of request-aligned CTAs.
    parts = 1 << max(0, (4 * sms // requests).bit_length() - 1)
    if requests > sms:
        parts = max(parts, 8)
    parts = max(1, min(parts, sample_tiles))
    kv_stages = 2
    umma_stages = 2 if group == next_n and columns <= 64 and requests <= sms else 1

    # The accumulator drain keeps one score fragment per query column.
    # Wider drains have room for only three CTAs in the register pool.
    wide_drain = query_columns > SampleConfigMaxCtas.min_tmem_columns
    target_residents = 3 if wide_drain else 4
    columns_budget = arch.tmem_columns // target_residents
    allocation = 1 << max(0, columns_budget.bit_length() - 1)
    compact_group = allocation // query_columns
    resident_parts = 1 << max(0, (target_residents * sms // requests).bit_length() - 1)
    resident_parts = max(1, min(resident_parts, sample_tiles))
    # Demand enough work for half the target residency. With wider drains,
    # the smaller tile also needs to reduce padding and avoid a long shard.
    if (
        0 < compact_group < group
        and 2 * requests * resident_parts >= target_residents * sms
        and (
            not wide_drain
            or (
                2 * resident_parts >= parts
                and compact_group * math.ceil(next_n / compact_group)
                < group * math.ceil(next_n / group)
            )
        )
    ):
        # Include the per-block driver reservation reported by Nsight Compute.
        smem_budget = (
            arch.smem_capacity // target_residents - _DRIVER_SHARED_MEMORY_PER_BLOCK
        )
        # Use one instruction width for every group. Balance the rows across
        # the same number of groups so the final group needs less padding.
        compact_group = math.ceil(next_n / math.ceil(next_n / compact_group))
        for depth in (kv_stages, 1):
            if SampleConfigMaxCtas.shared_tiles_fit(
                next_n,
                compact_group,
                compact_group * query_columns,
                depth,
                1,
                smem_budget,
                query_columns=query_columns,
            ):
                group, parts = compact_group, resident_parts
                kv_stages, umma_stages = depth, 1
                break
    tactic = SamplerTactic(
        backend="primsts",
        cta_shards=parts,
        gather_completion="mbarrier",
        gather_lookahead=kv_stages - 1,
        implementation="max_ctas",
        mode="parallel",
        num_kv_stages=kv_stages,
        num_umma_stages=umma_stages,
        row_aligned=True,
        tile_q=group,
    )
    abi = dict(workload, arch=arch.name, balanced=workload.get("balanced", False))
    if abi["balanced"] and abi["head_dim"] == 128 and is_sm100_family(arch.name):
        independent = _underfilled_decode_sampler(
            rows, group, samples, requests * parts, sms
        )
        if independent is not None and _legal_decode_sampler(
            independent, abi, rows, sms
        ):
            # The two-wave grid can place two scorer CTAs per SM.
            # Reserve TMEM for both alongside the earlier K2 launch.
            cluster = DEFAULT_PROPOSAL_CTAS
            portable_slots = sms // cluster * cluster
            max_scorer_waves = 2
            if (
                independent.score_tile_extrema
                and rows * (independent.cta_shards + cluster)
                <= max_scorer_waves * portable_slots
                and candidate.cfg.num_tmem_cols
                + max_scorer_waves
                * SampleConfigMaxCtas.tmem_allocation(
                    query_columns, independent.num_umma_stages
                )
                <= candidate.cfg.tmem_columns
            ):
                clustered = dataclasses.replace(
                    independent,
                    proposal_cluster_size=cluster,
                    proposal_warps=(ThresholdOutLayout.histogram_bins // WARP_SIZE),
                )
                return _legal_decode_sampler(clustered, abi, rows, sms) or independent
            return independent
    return _legal_decode_sampler(tactic, abi, rows, sms)


def _underfilled_decode_sampler(rows, group, samples, shared_grid, sms):
    """Use independent rows when they can fill more of the first wave."""
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_sample_max_ctas_kernel import (
        _PAGED_HISTOGRAM_DRAWS_PER_PART,
        DEFAULT_PROPOSAL_CTAS,
    )

    # A one-row query tile has no shared group to split into independent rows.
    if group == 1 or shared_grid >= sms:
        return None
    tile_keys = ATTN_SCORE_TILING.mma_m
    sample_tiles = samples // tile_keys
    if shared_grid < rows * sample_tiles <= sms:
        # Give each CTA a static row and one sample tile. The static row
        # lets query setup overlap the METADATA that publishes its bounds.
        return _static_row_sample_tactic(sample_tiles)
    tiles_per_cta = 2
    parts = sample_tiles // tiles_per_cta
    two_tile_grid = rows * parts
    # Budget the actual two-tile launch at two CTA slots per SM.
    if (
        samples >= DEFAULT_PROPOSAL_CTAS * _PAGED_HISTOGRAM_DRAWS_PER_PART
        and 2 * shared_grid < two_tile_grid <= 2 * sms
    ):
        # The pipeline's key-phase wait repeats across its four tiles.
        # Two-tile max_ctas CTAs use fewer key slots and a smaller warp pool
        # alongside the dependent candidate scorer.
        return _static_row_sample_tactic(parts, tiles_per_cta=tiles_per_cta)
    return None


def _static_row_sample_tactic(parts, *, tiles_per_cta=1):
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tactics import (
        SamplerTactic,
    )

    split_histogram = tiles_per_cta > 1
    return SamplerTactic(
        backend="primsts",
        cta_shards=parts,
        implementation="max_ctas",
        mode="parallel",
        num_kv_stages=tiles_per_cta,
        num_umma_stages=tiles_per_cta,
        pdl_prologue=None if split_histogram else "metadata",
        proposal="parallel_histogram" if split_histogram else "reference",
        row_aligned=split_histogram,
        score_tile_extrema=split_histogram,
    )


def _decode_proposal_fields(
    fields, *, abi, rows, keys, sms, candidate, inline_candidate=False
):
    """Fill the proposal choices for a prepared PrimsTS paged sample plane."""
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_sample_max_ctas_kernel import (
        _CACHED_HISTOGRAM_DRAWS_PER_BIN,
        _PAGED_HISTOGRAM_DRAWS_PER_PART,
        _REFERENCE_PROPOSAL_THREADS,
        DEFAULT_PROPOSAL_CTAS,
        sample_stage_unroll,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_config import (
        _MAX_REFERENCE_PROPOSAL_WARPS,
        _PROPOSAL_CACHED_SCORES_PER_THREAD,
        SampleConfigMaxCtas,
    )

    from .sample.attn_score_tactics import SamplerTactic

    if (
        fields.get("backend") != "primsts"
        or rows <= 0
        or not (is_sm100_family(abi["arch"]) or abi["arch"] == "sm_100a")
        or fields.get("pdl_trigger") not in (None, "early")
        or fields.get("proposal") not in (None, "parallel_histogram")
    ):
        return fields

    draws = decode_sample_capacity(keys, abi["top_k"], abi.get("spec"))
    # Keep several draws per bin to amortize zeroing and merging each histogram.
    # A new split needs at least four CTAs per row to distribute enough of the
    # scan to pay for the extra merge launch.
    min_parts = 4
    max_ctas = fields.get("implementation") == "max_ctas"
    unit = ATTN_SCORE_TILING.mma_m
    if not max_ctas:
        tactic = SamplerTactic(**fields)
        unit = (
            tactic.samples_per_stage or tactic.tile_kv or unit
        ) * sample_stage_unroll(tactic)
    tile_keys = fields.get("tile_kv") or 128
    units = (draws + unit - 1) // unit
    parts = min(
        DEFAULT_PROPOSAL_CTAS,
        max(min_parts, draws // _PAGED_HISTOGRAM_DRAWS_PER_PART),
    )
    if unit < tile_keys:
        parts = DEFAULT_PROPOSAL_CTAS
    # Bound the histogram queue to two SM waves so it can finish without a
    # long CTA admission tail ahead of the merge and the dependent scorer.
    wave_parts = max(1, 2 * sms // rows)
    parts = min(parts, 1 << (wave_parts.bit_length() - 1))
    explicit = fields.get("proposal") is not None
    extrema = fields.get("score_tile_extrema")
    # A one-tile max_ctas scorer can emit the range during its drain. Use the
    # cached split when the two grids fit one wave. Sparse per-part bins
    # do not amortize the separate histogram and merge.
    if (
        extrema is None
        and not explicit
        and fields.get("proposal_ctas") is None
        and fields.get("proposal_cluster_size") is None
        and max_ctas
        and abi["next_n"] == 1
        and fields.get("cta_shards") == units
        and rows * (units + parts) <= sms
        and draws
        >= _CACHED_HISTOGRAM_DRAWS_PER_BIN * parts * ThresholdOutLayout.histogram_bins
    ):
        extrema = True
    if (
        not explicit
        and not extrema
        and (
            draws < DEFAULT_PROPOSAL_CTAS * _PAGED_HISTOGRAM_DRAWS_PER_PART
            or parts < min_parts
        )
    ):
        partitions = fields.get("cta_shards")
        score_slots = (
            rows * min(partitions, units)
            if partitions is not None
            else (fields.get("ctas_per_sm") or 2) * sms
        )
        if (
            abi["next_n"] == 1
            and not max_ctas
            and units > 1
            and rows * units > score_slots
        ):
            # The fused scorer's SASS releases scores and joins per CTA-row
            # span. A one-wave proposer caches the scores across the two
            # histogram passes and frees those registers in the scorer.
            cache_warps = max(
                2 * WARPS_PER_WARPGROUP,
                draws // (WARP_SIZE * _PROPOSAL_CACHED_SCORES_PER_THREAD),
            )
            if (
                rows <= sms
                and draws
                >= _REFERENCE_PROPOSAL_THREADS * _PROPOSAL_CACHED_SCORES_PER_THREAD
                # KV shards own fixed ranges and require no BALANCE
                # predecessor, so the proposer can release K2 directly.
                and (inline_candidate or candidate.cfg.cta_shards is not None)
                and _wide_reference_fits_candidate(candidate, cache_warps)
            ):
                return fields | {
                    "proposal": "standalone",
                    "proposal_warps": cache_warps,
                }
            if inline_candidate:
                return fields | {"proposal": "standalone"}
        return fields

    # The wide proposal's SASS retains scores across extrema and histogram
    # passes. For small draw planes, bypass the partial-bin handoff when
    # the one-tile scorers and one reference CTA per row fit in one wave.
    cache_lanes = draws // _PROPOSAL_CACHED_SCORES_PER_THREAD
    static_row_wave = fields.get("cta_shards") == units and rows * (units + 1) <= sms
    short_cached = (
        fields.get("score_tile_extrema") is None
        and static_row_wave
        and cache_lanes == _REFERENCE_PROPOSAL_THREADS
    )
    # For longer planes, match the split's scan lanes if it needs another
    # wave. Smaller split or clustered grids can keep more SMs on the scan.
    split_needs_wave = (
        not extrema
        and abi["next_n"] > 1
        and fields.get("row_aligned")
        and rows * parts > sms
        and parts * _REFERENCE_PROPOSAL_THREADS <= cache_lanes
    )
    reference_warps = (
        2 * WARPS_PER_WARPGROUP if short_cached else cache_lanes // WARP_SIZE
    )
    if (
        not explicit
        and max_ctas
        and fields.get("proposal_ctas") is None
        and fields.get("proposal_cluster_size") is None
        and fields.get("proposal_warps") is None
        and rows <= sms
        and cache_lanes <= WARP_SIZE * _MAX_REFERENCE_PROPOSAL_WARPS
        and (short_cached or split_needs_wave)
        and _wide_reference_fits_candidate(candidate, reference_warps)
    ):
        return fields | {"proposal": "reference"}

    parts = fields.get("proposal_ctas") or fields.get("proposal_cluster_size") or parts
    result = {"proposal": "parallel_histogram", **fields}
    if parts != DEFAULT_PROPOSAL_CTAS:
        result.setdefault("proposal_ctas", parts)
    if explicit:
        return result

    # Shared draws need their existing request-aligned scoring geometry.
    if extrema is None:
        extrema = not (max_ctas and abi["next_n"] > 1 and fields.get("row_aligned"))
    result["score_tile_extrema"] = extrema
    # A histogram lane per bin removes a clear pass. Use the wider CTA when
    # the cached histogram has enough draws per lane and both grids fit one wave.
    if (
        abi["next_n"] == 1
        and max_ctas
        and extrema
        and fields.get("cta_shards") == units
        and fields.get("proposal_warps") is None
        and rows * (units + parts) <= sms
        and draws >= parts * _PAGED_HISTOGRAM_DRAWS_PER_PART
    ):
        result["proposal_warps"] = ThresholdOutLayout.histogram_bins // WARP_SIZE

    cluster = DEFAULT_PROPOSAL_CTAS
    # Leave a portable cluster free beside the scorer wave. Limit scorer work
    # per slot to one minimum-width MMA tile: another tile or a wider drain
    # can hold its slots past the launch latency saved by folding the merge.
    score_waves = 1 if max_ctas else 2
    score_slots = fields.get("ctas_per_sm") or score_waves
    slots_per_row = min(
        units, fields.get("cta_shards") or max(1, score_slots * sms // rows)
    )
    tiles_per_cta = ((units + slots_per_row - 1) // slots_per_row) * (
        (unit + tile_keys - 1) // tile_keys
    )
    columns = SampleConfigMaxCtas.padded_heads(abi["num_heads"])
    min_mma_columns = SampleConfigMaxCtas.padded_heads(1)
    portable_slots = sms // cluster * cluster
    if (
        extrema
        and parts == cluster
        and (slots_per_row + cluster) * rows <= portable_slots
        and tiles_per_cta * columns <= min_mma_columns
    ):
        result.setdefault("proposal_cluster_size", cluster)
    return result


def prefer_gather4(tactic):
    if tactic.tma_gather:
        return tactic
    return replace(tactic, tma_gather=True, gather_completion=None)


def _parallel_sampler_slots(rows, tiles_per_row, sms, *, balanced=False, ctas_per_sm=4):
    # Split multi-row sample tiles across CTAs and cap the grid by the work.
    # Keep one row on its row-aligned grid, which already gives one tile per CTA.
    if balanced and 1 < rows < sms and tiles_per_row >= 2:
        return min(ctas_per_sm * sms, rows * tiles_per_row)
    return None
