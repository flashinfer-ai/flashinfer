# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Decode selective stages over the shared candidate-bank ABI."""

import logging
from copy import copy
from dataclasses import dataclass, fields as dataclass_fields, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import torch

from flashinfer.experimental.attn_scores._selective_math_policy import (
    base_relu_math_mode,
)
from flashinfer.experimental.attn_scores.indexer_config import (
    validate_uniform_query_weight,
)
from flashinfer.experimental.attn_scores.prims_ts import (
    attn_score_decode_binding as decode_binding,
)
from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
    TacticRejected,
)

if TYPE_CHECKING:
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_kernel import (
        PrimsTSFP8MQASelectiveLogitsKernel,
    )

# NOTE: Do NOT add global constants here.


def _decode_store_layout(global_pooled, publish_pipeline=None):
    """Resolve the publication roles used by a prepared paged workspace."""
    if not global_pooled:
        return False, None
    store, groups, pipeline = decode_binding.store_layout(
        global_pooled, publish_pipeline
    )
    if not store and not pipeline:
        raise TacticRejected(
            "global_pooled requires store_warpgroup or publish_pipeline"
        )
    return store, groups


def _decode_balanced_smem_bytes(num_heads, max_batch_size, max_chunk_size):
    """Exact BALANCE footprint over bindings with batch * next_n <= row budget."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_decode import (
        BalancedCandidateSchedule,
    )

    pipeline = decode_binding._decode_publish_pipeline(True)

    def footprint(batch, next_n):
        tile, _ = decode_binding._decode_candidate_dispatch(
            next_n, num_heads, global_pooled=True, publish_pipeline=pipeline
        )
        return BalancedCandidateSchedule.smem_bytes(
            batch * ((next_n + tile - 1) // tile)
        )

    # Before the tight tile saturates, padding can change the chosen tile.
    tight = decode_binding._decode_candidate_tile(max_chunk_size, num_heads)
    largest = max(
        footprint(min(max_batch_size, max_chunk_size // n), n)
        for n in range(1, tight + 1)
    )
    # Beyond saturation the dispatch tile is fixed. For each distinct row
    # quotient, the largest legal batch maximizes its prefix; visit only those
    # endpoints rather than every possible batch or query length.
    batch, last_batch = 1, min(max_batch_size, max_chunk_size // (tight + 1))
    while batch <= last_batch:
        next_n = max_chunk_size // batch
        batch = min(last_batch, max_chunk_size // next_n)
        largest = max(largest, footprint(batch, next_n))
        batch += 1
    return largest


def _candidate_kernel(
    *,
    num_heads,
    tile_q,
    page_size,
    num_sms,
    capacity,
    split_kv,
    math_mode,
    arch,
    uniform_query_weight=False,
    global_pooled=False,
    publish_buffer_bytes=None,
    publish_pipeline=None,
    balanced_kv=False,
    expected_units=None,
    small_units_per_cta=1,
    next_n=None,
):
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        AttnScoreConfig,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_kernel import (
        PrimsTSFP8MQASelectiveLogitsKernel,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_math import (
        ATTN_SCORE_TILING,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        AttnScoreTactic,
        active_tactic,
    )
    from flashinfer.experimental.attn_scores.prims_ts.smem_out_resources import (
        ThrowawayOutLayout,
    )

    requested = active_tactic()
    if requested is not None and requested.cta_shards is not None:
        # Resolve the pooled base tactic before assigning the shard grid.
        requested = replace(requested, cta_shards=None, ctas_per_sm=None)
    if (
        requested is not None
        and requested.epi_wg_kv is not None
        and requested.epi_wg_kv > 2
    ):
        if not global_pooled:
            raise TacticRejected("four KV streams require global_pooled=True")
        if tile_q != 1:
            raise TacticRejected("four KV streams require tile_q=1")
        required = {
            "epi_wg_q": 1,
            "store_warpgroup": True,
            "query_interleaved": False,
            "buffered_store": True,
            "publish_pipeline": False,
        }
        for field, value in required.items():
            explicit = getattr(requested, field)
            if explicit is not None and explicit != value:
                raise TacticRejected(f"four KV streams require {field}={value}")
        if publish_pipeline:
            raise TacticRejected("four KV streams require publish_pipeline=False")
        minimum_buffer_bytes = (
            requested.epi_wg_kv
            * AttnScoreConfig.mma_m
            * ThrowawayOutLayout.record_bytes
        )
        if (
            requested.publish_buffer_bytes is not None
            and requested.publish_buffer_bytes < minimum_buffer_bytes
        ):
            raise TacticRejected(
                f"four KV streams require publish_buffer_bytes >= {minimum_buffer_bytes}"
            )
    if publish_pipeline is None:
        publish_pipeline = decode_binding._decode_publish_pipeline(global_pooled)
    store, query_groups = _decode_store_layout(global_pooled, publish_pipeline)
    requested_groups = requested.epi_wg_q if requested is not None else None
    if store and requested_groups is not None and tile_q % requested_groups:
        raise TacticRejected("epi_wg_q must divide the resolved paged tile_q")
    query_warpgroups = next(w for w in (4, 2, 1) if tile_q % w == 0)
    tactic = AttnScoreTactic(
        tile_kv=requested.tile_kv if requested is not None else None,
        skip_popc=requested.skip_popc if requested is not None else None,
        stage_unroll=requested.stage_unroll if requested is not None else None,
        buffered_store=requested.buffered_store if requested is not None else None,
        num_q_stages=requested.num_q_stages if requested is not None else None,
        num_kv_stages=requested.num_kv_stages if requested is not None else None,
        num_umma_stages=(requested.num_umma_stages if requested is not None else None),
        num_w_stages=requested.num_w_stages if requested is not None else None,
        tmem_ld_wait=requested.tmem_ld_wait if requested is not None else None,
        tmem_ld_width=requested.tmem_ld_width if requested is not None else None,
        math_registers=requested.math_registers if requested is not None else None,
        weight_in_smem=requested.weight_in_smem if requested is not None else None,
        epi_wg_q=query_warpgroups,
        query_interleaved=False,
        relu_alu_count=requested.relu_alu_count if requested is not None else None,
        relu_alu_period=requested.relu_alu_period if requested is not None else None,
        relu_alu_slot_period=(
            requested.relu_alu_slot_period if requested is not None else None
        ),
        scale_before_kv_wait=(
            requested.scale_before_kv_wait if requested is not None else None
        ),
        interleave_mma_scales=(
            requested.interleave_mma_scales if requested is not None else None
        ),
        k_scale_load_role=(
            requested.k_scale_load_role if requested is not None else None
        ),
        num_scale_stages=(
            requested.num_scale_stages if requested is not None else None
        ),
        split_qw_pipelines=(
            requested.split_qw_pipelines if requested is not None else None
        ),
        early_store_reservation=(
            requested.early_store_reservation if requested is not None else None
        ),
        precompute_store_bounds=(
            requested.precompute_store_bounds if requested is not None else None
        ),
        inline_balanced=requested.inline_balanced if requested is not None else None,
        static_register_pool=(
            requested.static_register_pool if requested is not None else None
        ),
        store_warps_kv=requested.store_warps_kv if requested is not None else None,
        store_warps_q=requested.store_warps_q if requested is not None else None,
        warp_local_store=(
            requested.warp_local_store if requested is not None else None
        ),
    )
    requested_store = requested.store_warpgroup if requested is not None else None
    if global_pooled and (requested_store is not None or store):
        tactic = replace(
            tactic,
            store_warpgroup=store,
            epi_wg_q=query_groups if store else tactic.epi_wg_q,
        )
    paired_kv = False
    if global_pooled:
        # Use the prepared staging size, or resolve the direct-call default.
        staging_bytes = (
            decode_binding._decode_publish_buffer_bytes(
                True, tile_q, request_local=tile_q == 1
            )
            if publish_buffer_bytes is None
            else publish_buffer_bytes
        )
        if type(staging_bytes) is not int or staging_bytes < 256 or staging_bytes % 256:
            raise TacticRejected(
                "publish_buffer_bytes must be a positive multiple of 256 bytes"
            )
        if tile_q * staging_bytes > AttnScoreConfig.PAGED_PUBLISH_STAGE_BYTES:
            raise TacticRejected(
                "publish_buffer_bytes times tile_q must fit one 16 KiB staging half"
            )
        queued_buffer_bytes = (
            ATTN_SCORE_TILING.mma_m
            * AttnScoreConfig.num_store_warps
            * ThrowawayOutLayout.record_bytes
        )
        paired_kv = decode_binding.paired_kv(
            tile_q=tile_q,
            balanced_kv=balanced_kv,
            math_mode=math_mode,
            store=store,
            query_groups=query_groups,
            requested=requested,
            publish_pipeline=publish_pipeline,
            global_pooled=global_pooled,
            tactic=tactic,
            staging_bytes=staging_bytes,
            queued_buffer_bytes=queued_buffer_bytes,
            expected_units=expected_units,
            num_sms=num_sms,
        )
        if paired_kv:
            if requested is None or requested.publish_buffer_bytes is None:
                # Reserve 512 eight-byte records for the paired row staging buffer.
                buffered_decode_bytes = 4096
                staging_bytes = max(staging_bytes, buffered_decode_bytes)
            if requested is not None:
                if requested.stage_unroll is not None and requested.epi_wg_kv != 2:
                    raise TacticRejected(
                        "an explicit stage_unroll on paired decode requires epi_wg_kv=2; "
                        "pass epi_wg_kv=1 to keep one stream"
                    )
        tactic = replace(tactic, publish_buffer_bytes=staging_bytes)
    if publish_pipeline:
        tactic = replace(tactic or AttnScoreTactic(), publish_pipeline=True)

    explicit_pair = (
        global_pooled
        and store
        and requested is not None
        and requested.buffered_store is False
        and requested.epi_wg_kv == 2
    )

    kernel = PrimsTSFP8MQASelectiveLogitsKernel(
        num_heads=num_heads,
        head_dim=128,
        phys_block_kv=page_size,
        num_sms=num_sms,
        capacity=capacity,
        # The balanced schedule splits rows across CTAs; one static split is "auto".
        split_kv="auto" if balanced_kv and split_kv == 1 else split_kv,
        num_count_segments=None if global_pooled else 4 * split_kv,
        count_segment_span=None if global_pooled else 32,
        candidate_uses_causal_bounds=False,
        math_mode=math_mode,
        uniform_query_weight=uniform_query_weight,
        tiling=replace(
            ATTN_SCORE_TILING,
            tile_q=tile_q,
            num_q_stages=2,
            num_kv_stages=3,
            num_umma_stages=2,
            tmem_ld_width=32,
        ),
        sched_mode="balanced"
        if balanced_kv
        else "clc"
        if split_kv == 2
        else "grid_stride",
        # Apply the unbuffered comparison only after its two-stream geometry.
        tactic=replace(tactic, buffered_store=None)
        if (paired_kv or explicit_pair) and tactic.buffered_store is False
        else tactic,
        query_group_multiquery=True,
        banked_candidates=not global_pooled,
        global_pooled=global_pooled,
        schedule_has_sentinel=global_pooled,
        next_n=next_n,
        arch=arch,
    )
    if paired_kv or explicit_pair:
        paired = replace(
            requested or tactic,
            buffered_store=tactic.buffered_store,
            epi_wg_kv=2,
            epi_wg_q=1,
            tile_kv=(
                requested.tile_kv
                if requested is not None and requested.tile_kv is not None
                else 128
            ),
            stage_unroll=(
                requested.stage_unroll
                if requested is not None and requested.stage_unroll is not None
                else max(
                    1,
                    256
                    // ((requested.tile_kv if requested is not None else None) or 128),
                )
            ),
            store_warpgroup=True,
            query_interleaved=False,
            publish_buffer_bytes=staging_bytes,
            publish_pipeline=False,
        ).apply_to_config(kernel.cfg)
        minimum_buffer_bytes = _decode_publish_minimum(paired)
        if (
            requested is not None
            and requested.publish_buffer_bytes is not None
            and requested.publish_buffer_bytes < minimum_buffer_bytes
        ):
            resource = (
                "SmemBufferedThrowawayOutResource"
                if paired.buffered_store
                else "GmemThrowawayOutResource"
            )
            raise TacticRejected(
                "paired decode requires publish_buffer_bytes >= "
                f"{minimum_buffer_bytes} for {resource}; "
                "pass epi_wg_kv=1 to keep one stream"
            )
        kernel = type(kernel).from_config(
            replace(
                paired,
                publish_buffer_bytes=max(staging_bytes, minimum_buffer_bytes),
                epi_ldtm_layout=None,
                weight_in_smem=(
                    requested.weight_in_smem if requested is not None else None
                ),
            ),
            num_sms,
        )
    if (
        requested is not None
        and requested.epi_wg_kv is not None
        and requested.epi_wg_kv > 2
    ):
        streamed = replace(
            requested,
            epi_wg_q=1,
            tile_kv=requested.tile_kv or kernel.cfg.mma_m,
            stage_unroll=requested.stage_unroll
            or max(
                1,
                requested.epi_wg_kv
                * kernel.cfg.mma_m
                // (requested.tile_kv or kernel.cfg.mma_m),
            ),
            store_warpgroup=True,
            query_interleaved=False,
            buffered_store=True,
            publish_pipeline=False,
        ).apply_to_config(kernel.cfg)
        kernel = type(kernel).from_config(streamed, num_sms)
    if requested is not None and (
        requested.tile_kv is not None or requested.epi_wg_kv in (1, 2)
    ):
        kernel = type(kernel).from_config(
            AttnScoreTactic(
                tile_kv=requested.tile_kv,
                stage_unroll=requested.stage_unroll,
                epi_wg_kv=requested.epi_wg_kv,
            ).apply_to_config(kernel.cfg),
            num_sms,
        )
    stream_tactic, automatic_scale_interleave = decode_binding.single_stream_tactic(
        kernel,
        global_pooled=global_pooled,
        balanced_kv=balanced_kv,
        tile_q=tile_q,
        math_mode=math_mode,
        expected_units=expected_units,
        requested=requested,
        num_sms=num_sms,
        small_units_per_cta=small_units_per_cta,
    )
    if stream_tactic is not None:
        kernel = type(kernel).from_config(
            stream_tactic.apply_to_config(kernel.cfg), num_sms
        )
    if global_pooled:
        if (
            kernel.cfg.tile_q * kernel.cfg.publish_buffer_bytes
            > AttnScoreConfig.PAGED_PUBLISH_STAGE_BYTES
        ):
            raise TacticRejected(
                "publish_buffer_bytes times tile_q must fit one 16 KiB staging half"
            )
    kernel = type(kernel).from_config(replace(kernel.cfg, pdl=True), num_sms)
    padding = decode_binding.pad_q_collectors(
        kernel.cfg,
        global_pooled=global_pooled,
        balanced_kv=balanced_kv,
        page_size=page_size,
        requested=requested,
    )
    kernel = type(kernel).from_config(
        replace(kernel.cfg, pad_q_collectors=padding), num_sms
    )
    if automatic_scale_interleave and (
        requested is None or requested.interleave_mma_scales is None
    ):
        kernel = type(kernel).from_config(
            replace(
                kernel.cfg,
                interleave_mma_scales=decode_binding._balanced_scale_interleave(
                    kernel.cfg
                ),
            ),
            num_sms,
        )
    if balanced_kv and expected_units is not None:
        kernel.work_size_identity = (expected_units, num_sms, small_units_per_cta)
    return kernel


def _decode_publish_minimum(cfg):
    """Bytes needed by one complete store-group append in a paged row."""
    from flashinfer.experimental.attn_scores.prims_ts.smem_out_resources import (
        ThrowawayOutLayout,
    )

    # Buffered publication combines the stream warps into one row cursor;
    # direct publication reserves staging for the complete store warpgroup.
    warps = cfg.resolved_store_warps_kv if cfg.buffered_store else cfg.num_store_warps
    return cfg.mma_m * warps * ThrowawayOutLayout.record_bytes


def validate_decode_candidate_config(cfg):
    """Validate paged publication after explicit configuration overrides."""
    if cfg.banked_candidates and cfg.epi_wg_kv != 1:
        raise TacticRejected("banked paged publication requires epi_wg_kv=1")
    if cfg.global_pooled and cfg.has_store_wg and cfg.epi_wg_kv > 1:
        minimum = _decode_publish_minimum(cfg)
        if cfg.publish_buffer_bytes < minimum:
            raise TacticRejected(
                f"paired decode requires publish_buffer_bytes >= {minimum}; "
                "pass epi_wg_kv=1 to keep one stream"
            )


def _fit_decode_epilogue(cfg, **changes):
    # Optional epilogue changes must fit without shortening the KV ring.
    try:
        updated = replace(cfg, **changes)
    except TacticRejected:
        return None
    if (
        updated.tile_q * updated.publish_buffer_bytes
        > updated.PAGED_PUBLISH_STAGE_BYTES
        or updated.num_kv_stages != cfg.num_kv_stages
    ):
        return None
    return updated


def _sharded_decode_config(cfg, tactic):
    """Resolve a fixed launch grid and a per-CTA resource budget."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        AttnScoreArchitectures,
    )

    if tactic.cta_shards is None:
        if tactic.ctas_per_sm is not None:
            raise TacticRejected("ctas_per_sm requires cta_shards")
        return cfg
    residency = 2 if tactic.ctas_per_sm is None else tactic.ctas_per_sm
    if type(residency) is not int or residency not in (2, 3):
        raise TacticRejected("sharded decode requires ctas_per_sm=2 or 3")
    if not cfg.global_pooled or not cfg.has_store_wg or cfg.publish_pipeline:
        raise TacticRejected("sharded decode requires buffered store publication")
    threads = decode_binding._PAGED_SINGLE_STREAM_THREADS
    arch = AttnScoreArchitectures.default
    granularity = arch.register_granularity
    registers = (
        (arch.registers_per_sm // (threads * residency)) // granularity * granularity
    )
    return replace(
        cfg,
        cta_shards=tactic.cta_shards,
        ctas_per_sm=residency,
        sched_mode="grid_stride",
        inline_balanced=False,
        split_kv=1,
        sched_reverse_q=False,
        tile_kv=cfg.mma_m,
        stage_unroll=1,
        epi_wg_q=1,
        epi_wg_kv=1,
        epi_ldtm_layout=None,
        query_interleaved=False,
        weight_in_smem=None,
        math_registers=registers,
        specialized_registers=registers,
        store_registers=registers,
        static_register_pool=True,
        num_q_stages=tactic.num_q_stages or 1,
        num_w_stages=tactic.num_w_stages,
        num_kv_stages=tactic.num_kv_stages or 3,
        num_umma_stages=tactic.num_umma_stages or 2,
        tmem_ld_width=tactic.tmem_ld_width or 16,
        pad_q_collectors=False,
        interleave_mma_scales=False,
        publish_buffer_bytes=tactic.publish_buffer_bytes or 1024,
        buffered_store=True,
        store_warps_kv=tactic.store_warps_kv,
        store_warps_q=tactic.store_warps_q,
        warp_local_store=(
            tactic.warp_local_store
            if tactic.warp_local_store is not None
            else cfg.tile_q > 1
        ),
    )


@dataclass(frozen=True)
class DecodeDispatch:
    """Private publication and scheduling choices for a wrapper capacity."""

    global_pooled: bool
    balanced_kv: bool
    l2_raster: bool


def decode_dispatch(
    *,
    num_heads,
    max_batch_size,
    max_chunk_size,
    arch,
    global_pooled=None,
    balanced_kv=None,
    l2_raster=None,
):
    """Bound the BALANCE prefix at construction, before preparing any tensors."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        active_tactic,
    )

    tactic = active_tactic()

    def choice(explicit, field):
        value = explicit if explicit is not None else getattr(tactic, field, None)
        if value is not None and type(value) is not bool:
            raise TacticRejected(f"{field} must be a boolean")
        return True if value is None else value

    pooled = choice(global_pooled, "_global_pooled")
    balanced = choice(balanced_kv, "_balanced_kv") and pooled
    balanced = (
        balanced
        and _decode_balanced_smem_bytes(num_heads, max_batch_size, max_chunk_size)
        <= arch.smem_capacity
    )
    return DecodeDispatch(
        pooled, balanced, balanced and choice(l2_raster, "_l2_raster")
    )


@dataclass(frozen=True)
class DecodeCandidatePlan:
    """Host-resolved candidate kernel and its prepared workspace geometry."""

    kernel: "PrimsTSFP8MQASelectiveLogitsKernel"
    capacity: int
    tile_q: int
    query_tiles: int
    split_kv: int
    dispatch: DecodeDispatch
    batch: int
    top_k: int
    kv_per_work_item: int | None = None
    sampler: object = None
    metadata_mode: str | None = None

    def __post_init__(self):
        if self.kv_per_work_item is not None:
            self.kernel.cfg.work_item_length(self.kv_per_work_item)

    @property
    def tiles_per_request(self) -> int:
        return self.query_tiles // self.batch


def _resolve_decode_plan_sampler(
    plan,
    *,
    next_n,
    max_keys,
    arch,
    compression_ratio,
    num_pages=None,
    spec=None,
):
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_decode_binding import (
        bind_decode_sampler_tactic,
    )

    cfg = plan.kernel.cfg
    rows = plan.batch * next_n
    sms = plan.kernel.num_sms
    return bind_decode_sampler_tactic(
        smem_capacity=cfg.smem_capacity,
        num_pages=num_pages,
        inline_candidate=cfg.inline_balanced,
        candidate=plan.kernel,
        num_heads=cfg.num_heads,
        head_dim=cfg.head_dim,
        top_k=plan.top_k,
        math_mode=cfg.math_mode,
        arch=arch.name,
        page_size=cfg.page_size,
        compression_ratio=compression_ratio,
        rows=rows,
        keys=max_keys,
        balanced=plan.dispatch.balanced_kv or cfg.cta_shards is not None,
        next_n=next_n,
        num_sms=sms,
        spec=spec,
    )


def _has_decode_sample_pipeline(tactic):
    return tactic is not None and tactic.implementation == "pipeline"


def _final_decode_candidate_plan(
    candidate,
    capacity,
    dispatch,
    *,
    batch,
    next_n,
    max_keys,
    top_k,
    num_sms,
    l2_cache_bytes,
    resolve_inline_default,
):
    """Resolve workspace geometry and raster eligibility from the final kernel."""

    cfg = candidate.cfg
    validate_decode_candidate_config(cfg)
    cfg.candidate_buffers(batch * next_n, capacity)
    tiles_per_request = (next_n + cfg.tile_q - 1) // cfg.tile_q
    if cfg.cta_shards is not None and (
        batch * tiles_per_request * cfg.cta_shards >= 1 << 31
    ):
        raise TacticRejected("CTA shard grid exceeds the Int32 launch range")
    balanced = cfg.sched == "balanced"
    dispatch = replace(
        dispatch,
        global_pooled=cfg.global_pooled,
        balanced_kv=balanced,
    )
    plan = DecodeCandidatePlan(
        candidate,
        capacity,
        cfg.tile_q,
        batch * tiles_per_request,
        cfg.kv_splits,
        dispatch,
        batch,
        top_k,
    )
    if resolve_inline_default and balanced and not cfg.inline_balanced:
        cfg = replace(cfg, inline_balanced=True)
        candidate = copy(candidate)
        candidate.cfg = cfg
        plan = replace(plan, kernel=candidate)
    return replace(
        plan,
        dispatch=replace(
            dispatch,
            l2_raster=dispatch.l2_raster
            and decode_binding.decode_l2_raster_eligible(
                cfg=cfg,
                batch=batch,
                max_keys=max_keys,
                query_tiles_per_request=tiles_per_request,
                num_sms=num_sms,
                l2_cache_bytes=l2_cache_bytes,
            ),
        ),
    )


def decode_candidate_plan(
    *,
    batch,
    num_heads,
    next_n,
    page_size,
    max_keys,
    top_k,
    math_mode,
    num_sms,
    arch,
    uniform_query_weight=False,
    global_pooled=None,
    publish_buffer_bytes=None,
    publish_pipeline=None,
    balanced_kv=None,
    max_batch_size=None,
    max_chunk_size=None,
    l2_raster=None,
    l2_cache_bytes=0,
    compression_ratio=1,
    tile_q=None,
    kernel_cfg=None,
    kernel_capacity=None,
    kv_per_work_item=None,
    offline=True,
):
    """Build the public decode candidate from prepared capacity, without CUDA reads.

    Live sequence lengths are deliberately absent: the prepared max_keys fixes
    dispatch and the compile identity across shorter CUDA graph replays.
    """
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        active_tactic,
        use_tactic,
    )

    requested = active_tactic()
    if kv_per_work_item is None:
        kv_per_work_item = getattr(requested, "kv_per_work_item", None)
    requested_inline = getattr(requested, "inline_balanced", None)
    store_fields = ("store_warps_kv", "store_warps_q", "warp_local_store")
    store_overrides = {}
    if requested is not None:
        if requested.store_warps_kv is not None or requested.store_warps_q is not None:
            store_overrides.update(
                store_warps_kv=requested.store_warps_kv,
                store_warps_q=requested.store_warps_q,
            )
        if requested.warp_local_store is not None:
            store_overrides["warp_local_store"] = requested.warp_local_store
    if tile_q is None and requested is not None:
        tile_q = requested.tile_q
    use_default_epilogue = (
        (
            requested is None
            or all(
                field.name in ("name", "inline_balanced", *store_fields)
                or field.metadata.get("wrapper")
                or field.metadata.get("launch")
                or getattr(requested, field.name) is None
                for field in dataclass_fields(requested)
            )
        )
        and publish_buffer_bytes is None
        and publish_pipeline is None
    )
    offline = (
        offline
        and kernel_cfg is None
        and use_default_epilogue
        and max_batch_size in (None, batch)
        and max_chunk_size in (None, batch * next_n)
    )
    if kernel_cfg is not None:
        for field, expected in (
            ("num_heads", num_heads),
            ("page_size", page_size),
            ("math_mode", math_mode),
            ("uniform_query_weight", uniform_query_weight),
            ("next_n", next_n),
        ):
            if getattr(kernel_cfg, field) != expected:
                raise TacticRejected(f"resolved K2 plan has a different {field}")
        if kernel_capacity is None:
            raise TacticRejected("an explicit kernel_cfg requires kernel_capacity")
        global_pooled = kernel_cfg.global_pooled
        balanced_kv = kernel_cfg.sched == "balanced"
    dispatch = decode_dispatch(
        num_heads=num_heads,
        max_batch_size=max_batch_size or batch,
        max_chunk_size=max_chunk_size or batch * next_n,
        arch=arch,
        global_pooled=global_pooled,
        balanced_kv=balanced_kv,
        l2_raster=l2_raster,
    )
    global_pooled, balanced_kv = dispatch.global_pooled, dispatch.balanced_kv
    if global_pooled and max_keys >= 1 << 31:
        raise TacticRejected(
            "global candidate reservations require fewer than 2**31 keys per row"
        )
    if kernel_cfg is not None:
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_kernel import (
            PrimsTSFP8MQASelectiveLogitsKernel,
        )

        candidate = PrimsTSFP8MQASelectiveLogitsKernel.from_config(kernel_cfg, num_sms)
        plan = _final_decode_candidate_plan(
            candidate,
            kernel_capacity,
            dispatch,
            batch=batch,
            next_n=next_n,
            max_keys=max_keys,
            top_k=top_k,
            num_sms=num_sms,
            l2_cache_bytes=l2_cache_bytes,
            resolve_inline_default=False,
        )
        return replace(
            plan,
            kv_per_work_item=decode_binding.decode_work_item(
                plan,
                max_keys=max_keys,
                override=kv_per_work_item,
                fixed_group=kernel_cfg.sched != "grid_stride",
            ),
        )
    candidate_tile, request_local = decode_binding._decode_candidate_dispatch(
        next_n,
        num_heads,
        global_pooled=global_pooled,
        publish_pipeline=decode_binding._decode_publish_pipeline(global_pooled)
        if publish_pipeline is None
        else publish_pipeline,
    )
    if tile_q is not None:
        if tile_q <= 0:
            raise TacticRejected("tile_q must be positive")
        candidate_tile = tile_q
    if publish_buffer_bytes is None:
        publish_buffer_bytes = decode_binding._decode_publish_buffer_bytes(
            global_pooled,
            candidate_tile,
            request_local=request_local,
        )
    query_tiles = batch * ((next_n + candidate_tile - 1) // candidate_tile)
    split_kv = decode_binding._decode_candidate_splits(
        query_tiles, num_sms, global_pooled=global_pooled
    )
    banks = 4 * split_kv
    capacity = banks * (4 * top_k // split_kv)
    # Prepared capacity fixes the compute tile across shorter CUDA graph replays.
    kernel_options = dict(
        num_heads=num_heads,
        page_size=page_size,
        num_sms=num_sms,
        capacity=capacity,
        split_kv=split_kv,
        math_mode=math_mode,
        arch=arch,
        uniform_query_weight=uniform_query_weight,
        global_pooled=global_pooled,
        publish_buffer_bytes=publish_buffer_bytes,
        publish_pipeline=publish_pipeline,
        balanced_kv=balanced_kv,
        expected_units=query_tiles * ((max_keys + 511) // 512)
        if request_local
        else None,
        next_n=next_n,
    )
    planning_tactic = (
        replace(requested, **dict.fromkeys(store_fields))
        if store_overrides
        else requested
    )
    with use_tactic(planning_tactic):
        candidate = _candidate_kernel(tile_q=candidate_tile, **kernel_options)
        if tile_q is None and offline and balanced_kv:
            packed_tile = decode_binding.decode_query_tile(
                candidate.cfg,
                arch=arch.name,
                batch=batch,
                max_keys=max_keys,
                next_n=next_n,
                num_sms=num_sms,
            )
            if packed_tile != candidate_tile:
                # Packing keeps tile count, publication staging and the BALANCE minimum.
                candidate = _candidate_kernel(tile_q=packed_tile, **kernel_options)
    if requested is not None:
        sharded = _sharded_decode_config(candidate.cfg, requested)
        if sharded is not candidate.cfg:
            candidate = type(candidate).from_config(sharded, num_sms)
    plan_arguments = dict(
        batch=batch,
        next_n=next_n,
        max_keys=max_keys,
        top_k=top_k,
        num_sms=num_sms,
        l2_cache_bytes=l2_cache_bytes,
        resolve_inline_default=requested_inline is None,
    )
    plan = _final_decode_candidate_plan(candidate, capacity, dispatch, **plan_arguments)
    cfg = decode_binding.candidate_tune_config(
        plan,
        candidate.cfg,
        use_default_epilogue=use_default_epilogue,
        balanced_kv=balanced_kv,
        requested_inline=requested_inline,
        requested=requested,
        store_fields=store_fields,
        store_overrides=store_overrides,
        arch=arch,
        max_keys=max_keys,
        next_n=next_n,
        num_sms=num_sms,
        expected_units=kernel_options["expected_units"],
    )
    if cfg != candidate.cfg:
        kernel = type(candidate).from_config(cfg, num_sms)
        if hasattr(candidate, "work_size_identity"):
            kernel.work_size_identity = candidate.work_size_identity
        plan = _final_decode_candidate_plan(
            kernel, capacity, dispatch, **plan_arguments
        )
    kernel = plan.kernel
    if use_default_epilogue:
        cfg = decode_binding.decode_scale_config(
            kernel.cfg, query_tiles=plan.query_tiles, max_keys=max_keys, num_sms=num_sms
        )
        if cfg is not kernel.cfg:
            scorer = type(kernel).from_config(cfg, num_sms)
            if hasattr(kernel, "work_size_identity"):
                scorer.work_size_identity = kernel.work_size_identity
            plan = replace(plan, kernel=scorer)
    automatic_stage = all(
        getattr(requested, field, None) is None for field in ("tile_kv", "epi_wg_kv")
    )
    # A geometry override keeps the explicit group's paired-stream publication.
    fixed_group = (not automatic_stage and plan.kernel.cfg.epi_wg_kv > 1) or getattr(
        requested, "stage_unroll", None
    ) is not None
    return replace(
        plan,
        kv_per_work_item=decode_binding.decode_work_item(
            plan,
            max_keys=max_keys,
            override=kv_per_work_item,
            fixed_group=fixed_group,
            automatic_stage=automatic_stage,
        ),
    )


@dataclass(frozen=True)
class DecodeMetadataPlan:
    kernel: object
    balance: object
    sampler_inline: bool

    @property
    def mode(self):
        if self.sampler_inline:
            return "none"
        return "regular"

    def stage_type(self, *, query_tiles, smem_capacity):
        """Return the kernel class the workspace launches as METADATA, if any."""
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_decode import (
            DecodeMetadataSchedule,
            fused_metadata_schedule,
        )

        if self.sampler_inline:
            return None
        if fused_metadata_schedule(
            self.balance,
            query_tiles=query_tiles,
            smem_capacity=smem_capacity,
        ):
            return DecodeMetadataSchedule
        return type(self.kernel)


def decode_metadata_plan(plan, cfg, sampler, *, next_n, max_keys):
    """Bind METADATA and BALANCE from the selected chain's layout."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_decode import (
        BalancedCandidateSchedule,
        DecodeMetadata,
        DecodeMetadataSchedule,
        PdlDecodeMetadata,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_sample_max_ctas_kernel import (
        max_ctas_owns_decode_bounds,
    )

    tiles, sms = plan.query_tiles, plan.kernel.num_sms
    sharded = cfg.cta_shards is not None
    balanced = plan.dispatch.balanced_kv
    if plan.metadata_mode in (None, "none") and max_ctas_owns_decode_bounds(
        sampler, cfg
    ):
        return DecodeMetadataPlan(None, None, True)
    trigger_early = (
        cfg.global_pooled and sampler is not None and sampler.pdl_prologue == "metadata"
    )
    # A fused balanced builder acquires the previous replay before reusing
    # its buffers. Keep that edge with an inline candidate schedule.
    pdl = sharded or (
        cfg.inline_balanced
        and DecodeMetadataSchedule.fits(tiles, smem_capacity=cfg.smem_capacity)
    )
    metadata_type = PdlDecodeMetadata if pdl else DecodeMetadata
    options = {"trigger_sampler_early": trigger_early} if pdl else {}
    kernel = metadata_type(
        next_n=next_n, tile_q=plan.tile_q, max_keys=max_keys, **options
    )
    balance = None
    if balanced and not cfg.inline_balanced:
        balance = BalancedCandidateSchedule(
            tile_kv=cfg.tile_kv,
            num_sms=sms,
            query_tiles_per_request=plan.tiles_per_request,
            l2_raster=plan.dispatch.l2_raster,
        )
    if plan.metadata_mode is None:
        sampler_inline = decode_binding.workspace_metadata(
            sampler, inline_balanced=cfg.inline_balanced, sharded=sharded
        )
    else:
        sampler_inline = plan.metadata_mode == "none"
        if sampler_inline and not (
            (cfg.inline_balanced or sharded) and _has_decode_sample_pipeline(sampler)
        ):
            raise TacticRejected(
                "inline METADATA needs an inline or sharded candidate schedule and "
                "a pipeline sampler"
            )
    return DecodeMetadataPlan(kernel, balance, sampler_inline)


def _map_arguments(value, transform):
    """Preserve the nested argument layouts shared by all decode stages."""
    if isinstance(value, tuple):
        return tuple(_map_arguments(item, transform) for item in value)
    if isinstance(value, list):
        return [_map_arguments(item, transform) for item in value]
    return transform(value)


def _map_stages(stages, convert):
    """Apply ``convert`` to each stage's arguments and launch-held metadata.

    A sampler launch builds its inline-bounds operand from its own
    ``local_metadata`` when called, so that tuple is converted with the
    arguments.
    """
    mapped = []
    for name, stage, arguments in stages:
        metadata = getattr(stage, "local_metadata", None)
        if metadata is not None:
            stage = replace(stage, local_metadata=convert(metadata))
        mapped.append((name, stage, convert(arguments)))
    return tuple(mapped)


def _effective_layout(tensor):
    """Dtype, shape and strides on non-singleton dimensions.

    Matches ``torch.Tensor.is_contiguous()``, which ignores strides of
    size-1 and empty dimensions.
    """
    strides = (
        ()
        if tensor.numel() == 0
        else tuple(
            stride
            for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
            if size != 1
        )
    )
    return (tensor.dtype, tuple(tensor.shape), strides)


@dataclass(frozen=True, kw_only=True, eq=False)
class DecodeInputs:
    """Caller tensors for one paged decode layer. Output storage is bound separately."""

    q: torch.Tensor
    weights: torch.Tensor | float | None
    pages: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor

    def named_tensors(self):
        # dataclasses.asdict would deep-copy the caller's tensors.
        return tuple(
            (name, tensor)
            for name, tensor in vars(self).items()
            if isinstance(tensor, torch.Tensor)
        )

    def layout(self):
        def describe(t):
            if isinstance(t, torch.Tensor):
                return _effective_layout(t)
            return None if t is None else "f32"

        return tuple((name, describe(t)) for name, t in vars(self).items())

    def canonical_views(self):
        """Use canonical singleton strides when compiling a reusable template."""
        return replace(
            self, **{name: t.view(t.shape) for name, t in self.named_tensors()}
        )


_SCALAR_WEIGHT = object()


@dataclass(frozen=True)
class _InputView:
    """A launch operand relative to a caller tensor, without owning its storage."""

    source: str
    byte_offset: int
    dtype: torch.dtype
    shape: tuple[int, ...]
    stride: tuple[int, ...]

    def bind(self, inputs: DecodeInputs):
        source = getattr(inputs, self.source)
        storage = source.untyped_storage()
        offset = source.data_ptr() - storage.data_ptr() + self.byte_offset
        # A fresh tensor shares storage without retaining the watched Python object.
        view = source.new_empty(0, dtype=self.dtype)
        index, remainder = divmod(offset, view.element_size())
        if remainder:
            raise ValueError("an input view is misaligned for its dtype")
        return view.set_(storage, index, self.shape, self.stride)


class _DecodeOperands:
    """Track which caller tensor supplies each launch argument during construction."""

    def __init__(self, inputs: DecodeInputs):
        self.inputs = inputs
        # Inputs may share storage, even at the same byte offset.
        self._sources = {t: name for name, t in inputs.named_tensors()}

    def view(self, source: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
        self._sources[view] = self._sources[source]
        return view

    def describe(self, tensor: torch.Tensor) -> _InputView | None:
        from ._topk_runtime import _byte_range

        source = self._sources.get(tensor)
        if source is None:
            return None
        low, high = _byte_range(getattr(self.inputs, source))
        begin, end = _byte_range(tensor)
        if not low <= begin <= end <= high:
            raise ValueError("an input view extends past its input")
        return _InputView(
            source=source,
            byte_offset=begin - low,
            dtype=tensor.dtype,
            shape=tuple(tensor.shape),
            stride=tuple(tensor.stride()),
        )


class DecodeSelectiveWorkspace:
    """Own stage buffers and queued recovery for one bound set of inputs."""

    def __init__(
        self,
        inputs: DecodeInputs,
        *,
        page_size,
        max_keys,
        next_n,
        top_k,
        math_mode,
        uniform_query_weight=False,
        global_pooled=None,
        publish_buffer_bytes=None,
        publish_pipeline=None,
        balanced_kv=None,
        l2_raster=None,
        max_batch_size=None,
        max_chunk_size=None,
        candidate_plan=None,
        spec=None,
        compression_ratio=1,
        out=None,
        deterministic=False,
        sort=False,
        return_topk_scores=False,
    ):
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack

        from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.crossing_precounted import (
            compile_selector,
        )
        from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.crossing_precounted_mxfp4 import (
            compile_selector as compile_private_selector,
        )
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
            AttnScoreBindingEnvelope,
            attn_score_arch,
        )
        from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_config import (
            decode_sample_capacity,
        )
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_plans import (
            resolve_bound_decode,
        )
        from flashinfer.experimental.attn_scores.prims_ts.attn_score_decode import (
            BalancedCandidateSchedule,
            build_decode_metadata_stages,
            inline_candidate_schedule,
        )

        q, weights = inputs.q, inputs.weights
        pages = inputs.pages
        seq_lens, block_table = inputs.seq_lens, inputs.block_table
        warp_size = cute.arch.WARP_SIZE
        batch, heads = seq_lens.numel(), q.shape[-2]
        if batch > AttnScoreBindingEnvelope.decode_batch:
            raise ValueError(
                f"PrimsTS paged decode supports at most {AttnScoreBindingEnvelope.decode_batch} requests"
            )
        rows = batch * next_n
        if global_pooled and max_keys >= 1 << 31:
            raise TacticRejected(
                "global candidate reservations require fewer than 2**31 keys per row"
            )
        device = q.device
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        arch = attn_score_arch(torch.cuda.get_device_capability(device))
        if arch is None:
            raise ValueError("backend='primsts' requires an SM10x device")
        if uniform_query_weight:
            weights = validate_uniform_query_weight(
                weights, uniform_query_weight=True, math_mode=math_mode
            )
            inputs = replace(inputs, weights=weights)
        elif not isinstance(weights, torch.Tensor):
            raise ValueError("weights must be a tensor when uniform_query_weight=False")
        plan = candidate_plan or decode_candidate_plan(
            compression_ratio=compression_ratio,
            batch=batch,
            num_heads=heads,
            next_n=next_n,
            page_size=page_size,
            max_keys=max_keys,
            top_k=top_k,
            math_mode=math_mode,
            uniform_query_weight=uniform_query_weight,
            num_sms=sms,
            arch=arch,
            global_pooled=global_pooled,
            publish_buffer_bytes=publish_buffer_bytes,
            publish_pipeline=publish_pipeline,
            balanced_kv=balanced_kv,
            max_batch_size=max_batch_size,
            max_chunk_size=max_chunk_size,
            l2_raster=l2_raster,
            l2_cache_bytes=torch.cuda.get_device_properties(device).L2_cache_size,
        )
        if plan.kernel.cfg.uniform_query_weight != uniform_query_weight:
            raise ValueError(
                "candidate_plan uniform_query_weight must match uniform_query_weight"
            )
        if plan.kernel.cfg.math_mode != math_mode:
            raise ValueError("candidate_plan math_mode must match math_mode")
        # Reuse base FP8 ReLU mode for shared K1/K4/score helpers; K1/K4 take FP16 math from the plan.
        relu_mode = base_relu_math_mode(math_mode)
        global_pooled, balanced_kv = (
            plan.dispatch.global_pooled,
            plan.dispatch.balanced_kv,
        )
        candidate, capacity = plan.kernel, plan.capacity
        candidate_tile, query_tiles, split_kv = (
            plan.tile_q,
            plan.query_tiles,
            plan.split_kv,
        )
        self.candidate_plan = plan
        self.sampler_tactic = plan.sampler
        if self.sampler_tactic is None:
            self.sampler_tactic = _resolve_decode_plan_sampler(
                plan,
                next_n=next_n,
                max_keys=max_keys,
                arch=arch,
                compression_ratio=compression_ratio,
                num_pages=pages.shape[0],
                spec=spec,
            )
        # K2, METADATA and K1 come from the resolver the tuner and AOT use.
        size = dict(rows=rows, next_n=next_n, keys=max_keys, arch=arch)
        resolved = resolve_bound_decode(
            plan, self.sampler_tactic, num_pages=pages.shape[0], spec=spec, **size
        )
        if resolved.k2 is not candidate.cfg:
            candidate = copy(candidate)
            candidate.cfg = resolved.k2
        l2_raster = plan.dispatch.l2_raster
        inline_balanced = candidate.cfg.inline_balanced
        self.l2_raster = l2_raster
        self.work_size_identity = getattr(candidate, "work_size_identity", None)
        buffers = candidate.cfg.candidate_buffers(rows, capacity)
        if max_keys > (1 << 31) - candidate.cfg.tile_kv:
            raise ValueError("max_keys exceeds the Int32 KV-tile range")
        if (
            balanced_kv
            and not inline_balanced
            and BalancedCandidateSchedule.smem_bytes(
                query_tiles,
            )
            > candidate.cfg.smem_capacity
        ):
            raise TacticRejected("balanced prefix exceeds the shared-memory budget")
        operands = _DecodeOperands(inputs)
        self._operands: _DecodeOperands | None = operands
        # Bindings without a caller out write this one.
        self._own_out = torch.empty((rows, top_k), device=device, dtype=torch.int32)
        self.out = self._own_out if out is None else out
        self.scores = None
        if return_topk_scores:
            self.scores = torch.full(
                (rows, top_k), -float("inf"), device=device, dtype=torch.float32
            )
            score_ready = torch.zeros(rows, device=device, dtype=torch.int32)
        starts = torch.empty(rows, device=device, dtype=torch.int32)
        ends = torch.empty_like(starts)
        counts = torch.empty_like(starts) if global_pooled else torch.zeros_like(starts)
        reservations = (
            torch.zeros(buffers.counts, device=device, dtype=torch.int32)
            if global_pooled
            else counts
        )
        queue = torch.zeros(rows + 2, device=device, dtype=torch.int32)
        sample_capacity = decode_sample_capacity(max_keys, top_k, spec)
        values = torch.empty(
            (rows, sample_capacity), device=device, dtype=torch.float32
        )
        upper = torch.empty((rows, 288), device=device, dtype=torch.float32)
        thresholds = torch.empty(
            ((rows + warp_size - 1) // warp_size) * warp_size + rows * heads,
            device=device,
            dtype=torch.float32,
        )
        # Eight selector header words precede the dense 8-byte record prefix.
        # Its payload and row stride are both 16-byte aligned; counts stay exact.
        candidates = torch.empty(buffers.values, device=device, dtype=torch.int64)
        if global_pooled:
            assert reservations.dtype == torch.int32
            assert reservations.shape == buffers.counts and reservations.is_contiguous()
            assert candidates.dtype == torch.int64 and candidates.stride(1) == 1
            assert candidates.stride(0) % 2 == 0 and candidates.data_ptr() % 16 == 0
        if inline_balanced:
            schedule = operands.view(
                seq_lens, inline_candidate_schedule(seq_lens, l2_raster=l2_raster)
            )
        elif global_pooled:
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_decode import (
                make_candidate_schedule,
            )

            schedule = make_candidate_schedule(
                query_tiles,
                sms,
                device,
                prepared_first_item=balanced_kv,
                query_tiles_per_request=(next_n + candidate_tile - 1) // candidate_tile,
                l2_raster=l2_raster,
            )
        else:
            schedule = torch.empty((sms + 1, 2), device=device, dtype=torch.int32)
        qview = operands.view(q, q.view(torch.uint8).reshape(-1, 128, 1))
        wview = (
            weights
            if uniform_query_weight
            else operands.view(weights, weights.reshape(rows, heads))
        )
        pageview = operands.view(
            pages, pages.view(torch.uint8).reshape(pages.shape[0], -1)
        )
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        options = f"--enable-tvm-ffi --gpu-arch {arch.name}"

        def cv(x):
            if isinstance(x, torch.Tensor):
                return from_dlpack(x, assumed_align=16)
            if isinstance(x, tuple):
                return tuple(cv(y) for y in x)
            if isinstance(x, float):
                return cutlass.Float32(x)
            return None if x is None else cutlass.Int32(x)

        def compile_stage(
            stage,
            args,
            *,
            registers=False,
            persistent=False,
            signature=None,
            fallback_stage=None,
        ):
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_compile_cache import (
                candidate_signature,
                compile_spill_free_decode_scorer,
                metadata_signature,
                pooled_selector_signature,
                ptxas_register_flags,
                signature_arguments,
            )
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_kernel import (
                PrimsTSFP8MQASelectiveLogitsKernel,
            )

            flags = options
            if type(stage) is PrimsTSFP8MQASelectiveLogitsKernel:
                stage, signature = candidate_signature(stage, args)
            elif signature is None:
                stage, signature = metadata_signature(stage, args)
                if signature is None:
                    stage, signature = pooled_selector_signature(stage, args)
                persistent |= signature is not None
            if registers:
                flags += ptxas_register_flags(stage)

            def compile_kernel(build_flags=flags, target=stage):
                operands = (
                    signature_arguments(signature)
                    if signature is not None
                    else tuple(cv(x) for x in args)
                )
                return cute.compile(target, *operands, stream, options=build_flags)

            if fallback_stage is not None:
                return compile_spill_free_decode_scorer(
                    stage,
                    signature,
                    options,
                    arch.name,
                    compile_kernel,
                    fallback_fn=lambda: compile_kernel(options, fallback_stage),
                )
            if persistent:
                from flashinfer.experimental.attn_scores.prims_ts.attn_score_compile_cache import (
                    compile_decode_stage,
                )

                return compile_decode_stage(
                    stage,
                    args if signature is None else signature,
                    flags,
                    arch.name,
                    compile_kernel,
                )
            return compile_kernel()

        from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.decode_queue_recovery import (
            DecodeQueueRecovery,
        )

        self._request_recovery = next_n > 1
        self._recovery = DecodeQueueRecovery(
            operands=operands,
            uniform_query_weight=uniform_query_weight,
            starts=starts,
            ends=ends,
            thresholds=thresholds[:rows],
            counts=counts,
            upper=upper,
            row_queue=queue,
            out=self.out,
            page_size=page_size,
            max_keys=max_keys,
            next_n=next_n,
            top_k=top_k,
            math_mode=relu_mode,
            sms=sms,
            request_recovery=self._request_recovery,
            recycle=True,
            reset_counts=None if global_pooled else counts,
            deterministic=deterministic,
            sort=sort if deterministic else True,
            fp16_rescale=(
                candidate.cfg.rescale_q
                if candidate.cfg.math_mode == "native_fp16"
                else None
            ),
        )

        sharded = candidate.cfg.cta_shards is not None
        # Static shards change K2's scheduler. K1 keeps the sampler policy
        # for the pooled balanced path, including shared request draws.
        sampler_balanced = balanced_kv or sharded
        self._sampler_overlap = None
        trigger_sampler_early = (
            global_pooled
            and self.sampler_tactic is not None
            and self.sampler_tactic.pdl_prologue == "metadata"
        )

        metadata = resolved.metadata
        self.metadata_mode = metadata.mode
        if plan.metadata_mode is not None and metadata.mode != plan.metadata_mode:
            raise TacticRejected("the packaged METADATA mode does not fit this binding")
        metadata_kernel, balance_kernel = metadata.kernel, metadata.balance
        inline_chain = metadata.sampler_inline
        inline_sample_schedule = _has_decode_sample_pipeline(self.sampler_tactic)
        ctiles = query_tiles
        cctx = torch.empty(ctiles, device=device, dtype=torch.int32)
        cmeta = torch.empty(
            (ctiles, 4 + 2 * candidate_tile), device=device, dtype=torch.int32
        )
        cmdargs = (seq_lens, starts, ends, cctx, cmeta)
        # An inline-METADATA K1 publishes the step's bounds when its flag is
        # set: in the step's first run only.
        publish_bounds = torch.ones(1, device=device, dtype=torch.int32)
        reuse_bounds = torch.zeros(1, device=device, dtype=torch.int32)
        prefix = (
            torch.empty(ctiles + 1, device=device, dtype=torch.int64)
            if balance_kernel is not None
            else None
        )
        max_ctas_inline = (
            inline_chain and self.sampler_tactic.implementation == "max_ctas"
        )
        if inline_chain and sharded:
            schedule = inline_candidate_schedule(seq_lens, l2_raster=False)
        if inline_chain:
            metadata_stages = ()
        else:
            metadata_stages = build_decode_metadata_stages(
                metadata_kernel,
                cmdargs,
                balance=balance_kernel,
                prefix=prefix,
                schedule=schedule,
                kv_per_work_item=plan.kv_per_work_item,
                smem_capacity=candidate.cfg.smem_capacity,
                compile_stage=lambda _name, kernel, args: compile_stage(kernel, args),
                trigger_sampler_early=trigger_sampler_early,
            )
        sample_args = (
            pageview,
            qview,
            wview,
            block_table,
            starts,
            ends,
            values,
            upper,
            thresholds,
            reservations if global_pooled else None,
        )
        self._sampler_args = sample_args
        from dataclasses import asdict

        from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_sample_max_ctas_kernel import (
            decode_sample_overlap,
        )

        from .prims_ts.sample.attn_score_sample_kernel import build_prims_decode_sampler

        # Only bind shape and compilation options here. The sampler arguments
        # and inline metadata refer to the current layer's input storage.
        self._sampler_factory = partial(
            build_prims_decode_sampler,
            heads=heads,
            page_size=page_size,
            next_n=next_n,
            top_k=top_k,
            math_mode=relu_mode,
            sms=sms,
            arch=arch,
            compile_stage=compile_stage,
            tactic=self.sampler_tactic,
            balanced=sampler_balanced,
            candidate=candidate,
            sample_rows_capacity=min(
                max_chunk_size or rows, (max_batch_size or batch) * next_n
            ),
        )
        local_metadata = (
            (seq_lens, cctx, cmeta, publish_bounds) if inline_chain else None
        )
        sampler = self._sampler_build(
            bound=resolved.sampler, local_metadata=local_metadata
        )
        # A later layer's chain-head K1 (see ``_layer_stages``) is its own
        # kernel and capture symbol.
        layer_bound = resolved.layer_sampler(arch)
        layer_sampler = (
            sampler
            if layer_bound is resolved.sampler
            else self._sampler_build(bound=layer_bound, local_metadata=local_metadata)
        )
        self._layer_sampler_overlap = None
        if global_pooled and candidate.cfg.pdl:
            from flashinfer.experimental.attn_scores.prims_ts.attn_score_graph import (
                CandidatePlacement,
                CaptureKernelSpec,
            )

            self._sampler_overlap, self._layer_sampler_overlap = (
                decode_sample_overlap(chain, self.sampler_tactic, values, sms)
                for chain in (sampler, layer_sampler)
            )
            self._candidate_placement = CandidatePlacement(
                kernel=CaptureKernelSpec(
                    symbol=f"kernel_cutlass_primsts_{candidate.cfg.variant_name}",
                    tmem_columns=candidate.cfg.num_tmem_cols,
                ),
                smem_capacity=candidate.cfg.smem_capacity,
                tmem_capacity=candidate.cfg.tmem_columns,
            )
        sampler_stages = sampler.stages(sample_args)
        self._sampler_kind = "decode_primsts"
        self._sampler_variant = sampler.score.variant_name
        self.sampler_config = asdict(sampler.score.cfg)
        self.sampler_config["score_ctas"] = sampler.score.grid_ctas
        if _has_decode_sample_pipeline(self.sampler_tactic):
            self.sampler_config["kv_per_work_item"] = sampler.score.work_item
        if self.sampler_tactic.proposal != "reference":
            self.sampler_config["proposal"] = self.sampler_tactic.proposal
            if sampler.partials is not None:
                self.sampler_config["proposal_ctas"] = sampler.partials.shape[1]
        if self.sampler_tactic.score_tile_extrema:
            self.sampler_config["score_tile_extrema"] = True
        if inline_sample_schedule:
            self.sampler_config["inline_schedule"] = True
            self.sampler_config["metadata_schedule"] = False
        if max_ctas_inline:
            self.sampler_config["inline_metadata"] = True
        self.sampler_config["balanced_kv"] = sampler_balanced
        candidate_args = (
            pageview,
            qview,
            wview,
            candidates,
            block_table,
            reservations,
            cctx,
            schedule,
            (cmeta,) if inline_chain else cmeta,
            thresholds[:rows]
            if candidate.cfg.float_thresholds
            else thresholds[:rows].view(torch.int32),
            None,
            pages.shape[0],
            ctiles,
            capacity,
            buffers.segment_capacity,
            plan.kv_per_work_item,
        )
        scorer = compile_stage(
            candidate, candidate_args, registers=True, persistent=True
        )
        selector_options: dict[str, Any] = {}
        selector_output = self.out
        if deterministic:
            selector_options.update(det_capacity=max_keys, sort=sort)
        elif return_topk_scores:
            selector_options["score_dtype"] = self.scores.dtype
            selector_output = (self.out, self.scores, score_ready)

        selector_queue = (
            (queue, self._recovery.marks, self._recovery.queue, next_n)
            if self._request_recovery
            else queue
        )

        def selector_args(output, recovery, *, samples=upper):
            banks = (candidates, reservations) if global_pooled else (candidates,)
            return (
                *banks,
                counts,
                starts,
                ends,
                output,
                thresholds[:rows],
                samples,
                recovery,
            )

        select_args = selector_args(selector_output, selector_queue)
        selector_builder = (
            compile_private_selector if split_kv == 2 else compile_selector
        )
        if candidate.cfg.unit_scale and global_pooled:
            from .kernels.selective_topk.prefill.pooled_selection import PooledSelector
            from .prims_ts.attn_score_decode import decode_boundary_scores

            assert not selector_options
            selector = PooledSelector(
                top_k,
                1,
                1,
                pdl=True,
                recover_failed_row=True,
                boundary_scores=decode_boundary_scores,
            )
            select_args = selector_args(
                selector_output,
                selector_queue,
                samples=(upper, qview, pageview, (block_table, wview)),
            )
            selector = compile_stage(selector, select_args, persistent=True)
        elif global_pooled:
            from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.pooled_selection import (
                compile_pooled_selector,
            )

            selector = compile_pooled_selector(
                top_k,
                1,
                1,
                pdl=True,
                arena_cols=candidates.shape[1],
                request_recovery=self._request_recovery,
                recover_failed_row=True,
                **selector_options,
            )
        else:
            # The compiler expands the output and queue from the base tensor
            # signature using score_dtype and request_recovery.
            signature = tuple((t.dtype, t.ndim) for t in selector_args(self.out, queue))
            selector = selector_builder(
                top_k,
                cutlass.Float32,
                15,
                signature,
                1,
                True,
                arena_cols=candidates.shape[1],
                pdl=True,
                request_recovery=self._request_recovery,
                **selector_options,
            )

        # K2 reads Q/W/K and the schedule before its PDL wait. K1 must wait
        # for METADATA/BALANCE before triggering K2; only thresholds and K2's
        # global writes may remain pending when K2 starts.
        self._stages = (
            *metadata_stages,
            *sampler_stages,
            ("K2", scorer, candidate_args),
            ("K3", selector, select_args),
        )
        # METADATA, BALANCE and K1's inline bounds read only the step's
        # lengths, and no later stage writes them, so later layers skip
        # METADATA and BALANCE and reuse them. A later layer's K2 reads them
        # before its PDL wait: every chain grid waits before it can exit and
        # K1 waits before it triggers, so the publishing grid has completed.
        # A K1 with a PDL prologue reads Q before acquiring its predecessor,
        # which is valid only behind METADATA; later layers launch the same
        # K1 without the prologue.
        layer_sampler_stages = sampler_stages
        if layer_sampler is not sampler:
            layer_sampler_stages = layer_sampler.stages(sample_args)
        elif inline_chain:
            layer_sampler_stages = _map_stages(
                sampler_stages,
                lambda args: _map_arguments(
                    args,
                    lambda value: reuse_bounds if value is publish_bounds else value,
                ),
            )
        self._layer_stages = (
            *layer_sampler_stages,
            *self._stages[len(metadata_stages) + len(sampler_stages) :],
        )
        self._reset = (values, upper, thresholds, candidates, counts, queue)
        post = []
        if sort and not deterministic:
            from .kernels.selective_topk.prefill.deterministic import (
                compile_output_sort,
            )

            words = (max_keys + 8191) // 8192 if max_keys <= 65536 else 0
            score_dtype = cutlass.Float32 if return_topk_scores else None
            args = (self.out, self.scores) if return_topk_scores else (self.out,)
            post.append(("sort", compile_output_sort(top_k, words, score_dtype), args))
        if return_topk_scores:
            from .kernels.selective_topk.prefill.selected_scores import (
                bind_paged_scores,
            )

            score, args = bind_paged_scores(
                operands, score_ready, self.out, self.scores, sms, relu_mode
            )
            post.append(("scores", score, args))
        self._post_stages = tuple(post)
        self._template: DecodeSelectiveWorkspace | None = None
        self._closed = False

    def _sampler_build(self, *, pdl=True, bound=None, local_metadata=None):
        return self._sampler_factory(
            sample_args=self._sampler_args,
            pdl=pdl,
            local_metadata=local_metadata,
            resolved=bound,
        )

    def run(self, *, step_metadata=True):
        """Launch the chain; ``step_metadata=False`` reuses the step's bounds.

        The chain then skips METADATA and BALANCE, or an inline-METADATA K1
        skips publishing the step's bounds; pass it only after a run of this
        workspace published them for the current lengths.
        """
        if self._closed:
            raise RuntimeError("paged workspace is closed")
        # K1 overwrites consumed proposal fields, K3 publishes pooled counts,
        # and K3/K4 overwrite every output row. K4 retires the recovery queues.
        overlap = (
            self._sampler_overlap if step_metadata else self._layer_sampler_overlap
        )
        if overlap is not None and not torch.cuda.is_current_stream_capturing():
            overlap = None
        sample = None
        stages = self._stages if step_metadata else self._layer_stages
        for name, stage, arguments in stages:
            stage(*arguments)
            if overlap is None:
                continue
            if name == "K1":
                from flashinfer.experimental.attn_scores.prims_ts.attn_score_graph import (
                    captured_kernel,
                )

                sample = captured_kernel(overlap)
            elif name == "K2" and sample is not None:
                placement = self._candidate_placement
                scorer = captured_kernel(placement.kernel)
                if scorer is not None and sample.cta.fits_with(
                    scorer.cta,
                    smem_capacity=placement.smem_capacity,
                    tmem_capacity=placement.tmem_capacity,
                ):
                    if not sample.prefer_shared_memory():
                        logging.getLogger(__name__).debug(
                            "CUDA declined the shared-memory hint for %s",
                            overlap.symbol,
                        )
        if self._recovery is not None:
            self._recovery.run(
                reset_scratch=False,
                request_recovery=self._request_recovery,
            )
        for _, stage, arguments in self._post_stages:
            stage(*arguments)
        if self.scores is not None:
            return self.out, self.scores
        return self.out

    def _map_launch_args(self, transform):
        """Apply the same operand transform when detaching and binding a template."""

        def convert(args):
            return _map_arguments(args, transform)

        self._stages = _map_stages(self._stages, convert)
        self._layer_stages = _map_stages(self._layer_stages, convert)
        self._post_stages = _map_stages(self._post_stages, convert)
        self._sampler_args = convert(self._sampler_args)
        if self._recovery is not None:
            for name in (
                "_owners",
                "_args",
                "_row_args",
                "_metadata",
                "_chain_metadata",
            ):
                setattr(self._recovery, name, convert(getattr(self._recovery, name)))

    def detach_inputs(self):
        """Keep scratch on the template and describe caller operands by layout."""
        operands = self._operands
        if operands is None:
            raise RuntimeError("workspace inputs are already detached")
        self._input_layouts = operands.inputs.layout()
        owned = {id(self._own_out): self._own_out}

        def describe(value):
            if isinstance(value, float) and value is operands.inputs.weights:
                return _SCALAR_WEIGHT
            if not isinstance(value, torch.Tensor) or not value.numel():
                return value
            view = operands.describe(value)
            if view is not None:
                return view
            owned[id(value)] = value
            return value

        self._map_launch_args(describe)
        self._operands = None
        self.owned_tensors = tuple(owned.values())

    def rebind(self, inputs: DecodeInputs, *, out=None):
        """Bind a detached template. All bindings share scratch and run serially."""
        if inputs.layout() != self._input_layouts:
            raise ValueError("rebind needs the workspace's input layouts")

        bound = copy(self)
        bound._template = self
        # The wrapper validates out and returns the caller's exact object.
        # Launch with the canonical strides even for a single-row slice.
        if out is not None:
            bound.out = out.detach().as_strided(
                self._own_out.shape, self._own_out.stride()
            )
        views: dict[_InputView, torch.Tensor] = {}

        def bind(value):
            if value is self._own_out:
                return bound.out
            if value is _SCALAR_WEIGHT:
                return inputs.weights
            if isinstance(value, _InputView):
                if value not in views:
                    views[value] = value.bind(inputs)
                return views[value]
            return value

        # Only the template owns the recovery finalizer. Bindings share its scratch.
        bound._recovery = copy(self._recovery)
        bound._map_launch_args(bind)
        return bound

    def close(self):
        if not self._closed:
            # Explicit close retires buffers and modules used by every stream.
            torch.cuda.synchronize(self.out.device)
            if self._recovery is not None:
                self._recovery.close()
            self._closed = True
