# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.

"""Bind the prefill scorer to the public workspace and selector."""

from dataclasses import replace
from itertools import accumulate

import torch
from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.candidate_publication import (
    candidate_records_per_row,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.sample_count_policy import (
    sampler_reference_policy,
)

from .attn_score_config import (
    AttnScoreConfig,
    TacticRejected,
    WorkloadKey,
    candidate_role_registers,
    is_sm100_family,
)
from .attn_score_math import ATTN_SCORE_TILING
from .attn_score_tactics import (
    AttnScoreTactic,
    CandidatePlan,
    validate_max_partitions,
)


def banked_raster_config(
    arch, heads, math_mode, pdl, uniform_query_weight=False, *, tactic=None
):
    """One warp-local score tile per writer, two warpgroups per Q commit."""
    cfg = AttnScoreConfig(
        num_heads=heads,
        head_dim=128,
        math_mode=math_mode,
        pdl=pdl,
        uniform_query_weight=uniform_query_weight,
        banked_candidates=True,
        causal_bounds=False,
        page_size=0,
        count_segment_span=WARP_SIZE,
        split_kv="auto",
        sched_mode="balanced",
        schedule_has_sentinel=True,
        tile_q=(
            tactic.tile_q
            if tactic is not None and tactic.tile_q is not None
            else 4 * 128 // heads
        ),
        epi_wg_kv=1,
        epi_wg_q=4,
        num_q_stages=1,
        num_kv_stages=4,
        num_umma_stages=1,
        stage_unroll=1,
        # SASS: wider packed loads move the accumulator release earlier.
        tmem_ld_width=64 if math_mode == "native_fp16" else 16,
        tmem_ld_wait="stage",
        math_registers=112,
        specialized_registers=32,
        store_registers=None,
        store_warpgroup=False,
        query_interleaved=False,
        raster_direct_publish=bool(tactic is not None and tactic.raster_direct_publish),
        raster_parts=None if tactic is None else tactic.raster_parts,
        smem_capacity=arch.smem_capacity,
        tmem_columns=arch.tmem_columns,
    )
    return cfg if tactic is None else tactic.apply_to_config(cfg)


# Fields of the schedule itself. Promoting a stored scorer to the balanced
# schedule replaces only these; its tiles, stages and drain stay as tuned.
SCHEDULE_FIELDS = frozenset(
    {
        "cluster_q",
        "cta_shards",
        "ctas_per_sm",
        "kv_per_work_item",
        "sched_mode",
        "sched_reverse_q",
        "skip_popc",
    }
)


def balanced_scorer(k2_candidate):
    """The same stored K2 scorer on the balanced schedule."""
    kept = {
        name: value
        for name, value in k2_candidate.items()
        if name not in SCHEDULE_FIELDS
    }
    return {**kept, "sched_mode": "balanced"}


def balanced_direct_scorer(k2_candidate):
    """The stored K2 scorer on the 1-stream direct-publish 2-part balanced schedule."""
    return {
        **balanced_scorer(k2_candidate),
        "raster_q_streams": 1,
        "raster_direct_publish": True,
        "raster_wide_tma": True,
        "raster_parts": 2,
    }


def raster_geometry(cfg):
    """What a raster table and its writer offsets are built from."""
    return (
        cfg.tile_q,
        cfg.tile_kv,
        cfg.num_count_segments,
        cfg.selector_kv_parts,
        cfg.capacity_multiple,
        cfg.candidate_header_words,
    )


def _try_raster_table(stages, prefix, total, active_ctas, max_pieces):
    """Assign balanced causal pieces to ``active_ctas`` if each tile fits ``max_pieces``."""
    table = []
    q = part = 0
    for cta in range(active_ctas):
        start = cta * total // active_ctas
        end = (cta + 1) * total // active_ctas
        row = []
        while start < end:
            if part >= max_pieces:
                return None
            limit = min(end, prefix[q + 1])
            row.extend((q, start - prefix[q], limit - prefix[q], part))
            part += 1
            start = limit
            if start == prefix[q + 1]:
                q += 1
                part = 0
        table.append(row)
    table.append([q, 0, 0, 0])
    # Rows list every piece a CTA runs; unused slots hold no query tile.
    width = max(8, *(len(row) for row in table))
    for row in table:
        row.extend((-1, 0, 0, 0) * ((width - len(row)) // 4))
    return table


def _banked_raster(
    cfg,
    rows,
    keys,
    ctas,
    compression_ratio,
    *,
    max_partitions=None,
    max_num_banks=None,
    require_full_grid=False,
):
    """Balance nominal causal stages. The queue clips to live bounds on replay.

    Each row lists a CTA's (query tile, first stage, exclusive limit, bank
    group) pieces, padded to the widest row. Consecutive CTA rows determine
    the final owner, including at the sentinel. Every CTA must therefore have
    a nonempty first slot. When a high-SM-count device would slice a query
    tile past its piece or bank limit, use the largest legal CTA count <= ctas.
    """
    if max_partitions is not None and cfg.num_count_segments > max_partitions:
        raise TacticRejected("banked raster exceeds max_partitions")
    if rows % cfg.tile_q:
        raise TacticRejected("banked raster requires full query tiles")
    if keys > 0x7FFF * cfg.tile_kv:
        raise TacticRejected("banked raster live stages exceed the work tile encoding")
    ends = (
        (keys * compression_ratio - rows + i) // compression_ratio
        if compression_ratio
        else keys
        for i in range(cfg.tile_q, rows + 1, cfg.tile_q)
    )
    stages = [max(1, (end + cfg.tile_kv - 1) // cfg.tile_kv) for end in ends]
    prefix = list(accumulate(stages, initial=0))
    total = prefix[-1]
    if total < (ctas if require_full_grid else 1) or ctas < 1:
        raise TacticRejected("banked raster needs a stage per CTA")
    # K2 assigns consecutive segments to each piece's writer warps.
    # The selector reserves space for all pieces, including unused ones.
    piece_limit = None
    if max_num_banks is not None:
        segments_per_piece = cfg.num_count_segments // cfg.selector_kv_parts
        piece_limit = max_num_banks // segments_per_piece
        if piece_limit < 2:
            raise TacticRejected("balanced raster exceeds max_num_banks")
    max_pieces = (
        cfg.selector_kv_parts
        if piece_limit is None
        else min(cfg.selector_kv_parts, piece_limit)
    )
    if max_pieces < 2:
        raise TacticRejected("banked raster exceeds query piece capacity")
    active_ctas = min(ctas, total)
    table = _try_raster_table(stages, prefix, total, active_ctas, max_pieces)
    if table is not None:
        return table
    if require_full_grid:
        if piece_limit is not None and piece_limit < cfg.selector_kv_parts:
            raise TacticRejected("balanced raster exceeds max_num_banks")
        raise TacticRejected("banked raster exceeds query piece capacity")
    max_stage = max(stages)
    # Any CTA width >= ceil((max_stage - 1) / (max_pieces - 1)) guarantees at
    # most max_pieces pieces per query tile; search downward from a tight upper
    # bound to use the largest legal CTA count on high-SM-count devices.
    min_width = max(1, (max_stage - 1 + max_pieces - 2) // (max_pieces - 1))
    safe_ctas = max(1, total // min_width)
    upper_ctas = min(
        active_ctas - 1,
        max(safe_ctas, total * max_pieces // max(1, max_stage - 1) + 1),
    )
    for candidate_ctas in range(upper_ctas, safe_ctas - 1, -1):
        table = _try_raster_table(stages, prefix, total, candidate_ctas, max_pieces)
        if table is not None:
            return table
    if piece_limit is not None and piece_limit < cfg.selector_kv_parts:
        raise TacticRejected("balanced raster exceeds max_num_banks")
    raise TacticRejected("banked raster exceeds query piece capacity")


def fits_bank_limit(cfg, max_num_banks):
    """Raster bank usage was checked while assigning pieces on the host."""
    return (
        max_num_banks is None
        or cfg.banked_raster
        or cfg.num_count_segments <= max_num_banks
    )


def raster_capacity(cfg, top_k, max_candidates=None):
    if max_candidates is not None:
        if max_candidates % cfg.capacity_multiple:
            raise TacticRejected(
                f"max_candidates must be a multiple of {cfg.capacity_multiple} for this raster"
            )
        return max_candidates
    # A private cursor cannot borrow another piece's slack.
    return cfg.num_count_segments * (2 * top_k)


def raster_cuts(table):
    """Exclusive logical stage limits of each query tile's planned pieces."""
    cuts = [[] for _ in range(table[-1][0])]
    for row in table[:-1]:
        for tile, _, end, _ in zip(*[iter(row)] * 4, strict=True):
            if tile >= 0:
                cuts[tile].append(end)
    return cuts


def raster_offsets(cfg, table, capacity):
    """Size private writer segments by planned KV stages, not live replay lengths."""
    cuts = raster_cuts(table)
    segments = cfg.num_count_segments
    writers = WARPS_PER_WARPGROUP
    equal_share = capacity // segments
    # Real loads peak both in long middle pieces and in the short tail beside the
    # causal diagonal, so every piece keeps half the equal share before pro-rating.
    floor = (equal_share // 2) & ~1
    offsets = []
    for ends in cuts:
        remaining = capacity // writers
        bounds = [0]
        start = 0
        for piece, end in enumerate(ends):
            # Reserve a floor for each planned piece, then apportion whole
            # record pairs. The final piece absorbs any rounding residue.
            pairs = (remaining - (len(ends) - piece) * floor) // 2
            span = floor + 2 * (pairs * (end - start) // (ends[-1] - start))
            if piece == 0:
                # A short replay can put the entire live prefix in this piece.
                span = max(span, equal_share)
            for _ in range(writers):
                bounds.append(bounds[-1] + span)
            remaining -= span
            start = end
        bounds.extend([capacity] * (segments + 1 - len(bounds)))
        offsets.append(bounds)
    return offsets


def raster_offer(
    arch,
    heads,
    rows,
    keys,
    top_k,
    math_mode,
    sms,
    compression_ratio,
    pdl,
    uniform_query_weight,
    max_partitions=None,
    *,
    max_num_banks=None,
    rescale_q=False,
):
    """Offer a balanced raster wherever it binds; autotune decides where it wins."""
    if (
        not is_sm100_family(arch.name)
        or heads not in (4, 8)
        or math_mode != "relu_fast"
    ):
        return None, None, False
    try:
        cfg = banked_raster_config(arch, heads, math_mode, pdl, uniform_query_weight)
        if rows > sms * cfg.tile_q:
            return None, None, False
        table = _banked_raster(
            cfg,
            rows,
            keys,
            sms,
            compression_ratio,
            max_partitions=max_partitions,
            max_num_banks=max_num_banks,
            require_full_grid=True,
        )
    except TacticRejected:
        # A serving band can include partial tiles and over-split schedules.
        return None, None, False
    if rescale_q or top_k != 512:
        pieces = stages = 0
        for row in table[:-1]:
            pieces += 1 + (row[4] >= 0)
            stages += row[2] - row[1] + row[6] - row[5]
        if rescale_q:
            # NCU: distributing rescaled weights removes the raster's spill cost.
            # Keep enough keys per piece to amortize its private candidate banks.
            if stages * cfg.tile_kv < pieces * cfg.num_count_segments * top_k:
                return None, None, False
        else:
            # SASS: the half-warp FP32 transpose spills its schedule state. The
            # wider selector spills bank cursors too, so amortize the entire
            # private arena per piece before trading cluster slots for a raster.
            if (
                cfg.raster_words < WARP_SIZE
                or stages * cfg.tile_kv < pieces * raster_capacity(cfg, top_k)
            ):
                return None, None, False
            return cfg, table, True
    return cfg, table, False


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
    if cfg.banked_raster:
        # The table supplies both stage bounds; the launch still takes a quantum.
        return cfg.work_item_length()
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


def fp16_prefill_offer(cfg, *, unit_scale, resident):
    """Bind the packed drain before a tactic is offered or compiled."""
    cfg = cfg.fp16_twin(unit_scale=unit_scale)
    if cfg.banked_raster and (cfg.rescale_q or cfg.raster_words < WARP_SIZE):
        # SASS: rescaled and half-warp rasters spill the schedule pointer at 32
        # registers. Give the specialized group the spare math registers.
        cfg = replace(cfg, math_registers=104, specialized_registers=64)
    if (
        cfg.rescale_q
        and cfg.banked_candidates
        and cfg.split_kv == 1
        and cfg.sched == "grid_stride"
        and cfg.cols_per_epi_wg > 2 * cfg.tmem_ld_width
    ):
        # SASS: x16.PACK16BIT leaves a second load behind the first stores.
        # Drain up to 64 half columns with one x32 load instead.
        cfg = replace(cfg, tmem_ld_width=32)
    return resident_prefill_offer(cfg) if resident else (cfg, None)


def resident_prefill_offer(cfg):
    """Retile a direct CLC slot without changing its sampler or work size."""
    if (
        (cfg.rescale_q or cfg.math_mode == "relu_fast")
        and cfg.banked_candidates
        and cfg.contiguous_kv
        and not cfg.packed_kv_origin
        and not cfg.has_store_wg
        and not cfg.publish_pipeline
        and cfg.split_kv == 1
        and cfg.epi_wg_kv == 1
        and cfg.queries_per_epi_wg == 1
        and cfg.sched == "clc"
        and cfg.cluster_q == 1
        and cfg.epi_wg_q == 4
        and cfg.mma_n == 128
        and cfg.blocks_per_unit == 2
        and cfg.stage_unroll == 2
        and cfg.num_q_stages == cfg.num_umma_stages == 2
        and cfg.num_kv_stages == 4
        and not cfg.uses_separate_scale_pipeline
    ):
        # NCU: two resident CTAs raise issue activity from 62% to 72%.
        # One 128-key slice per stage halves TMEM; unroll four to keep 512 keys.
        resident_tactic = AttnScoreTactic(
            ctas_per_sm=2,
            epi_wg_q=2,
            math_registers=104,
            skip_popc=False,
            specialized_registers=32,
            stage_unroll=4,
            static_register_pool=False,
            tile_kv=cfg.mma_m,
        )
        return resident_tactic.apply_to_config(cfg), resident_tactic
    return cfg, None


def prefill_choices(cell_choices, unit_scale, sampler_identity, *, resident, packed):
    unique = {}
    for choice, (index, source) in cell_choices.items():
        try:
            if packed:
                twin, layout = fp16_prefill_offer(
                    source, unit_scale=unit_scale, resident=resident
                )
            else:
                twin, layout = resident_prefill_offer(source)
        except TacticRejected:
            continue
        # Keep the actual layout rather than an obsolete total WG count.
        fields = {
            name: getattr(twin, name)
            for name in sorted(twin.TACTIC_FIELDS)
            if name != "epi_wg_kv"
            and hasattr(choice.tactic, name)
            and (
                getattr(choice.tactic, name) is not None
                or getattr(layout, name, None) is not None
                or getattr(twin, name) != getattr(source, name)
            )
        }
        if choice.tactic.num_epi_wg is not None:
            fields["num_epi_wg"] = twin.epi_wg_kv * twin.epi_wg_q
        choice = replace(choice, tactic=replace(choice.tactic, **fields))
        identity = (twin, choice.kv_per_work_item, sampler_identity(choice.sampler))
        unique.setdefault(identity, (choice, (index, twin)))
    return dict(unique.values())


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
        and (
            cfg.sample_fixed == 0
            or cfg.sample_fixed > cfg.tile_kv
            or cfg.shared_sample_cols
        )
        and scale_stages == accumulator_stages
    ):
        # NCU: the shared fixed draw also avoids recomputing the scale
        # positions and reduces long scoreboard stalls with MMA-owned scales.
        # Local-memory spills appear before accumulator and scale barrier waits.
        # Share the accumulator barrier and shorten the LDTM chunks.
        options.update(
            k_scale_load_role="mma",
            num_scale_stages=None,
            scale_before_kv_wait=False,
            tmem_ld_width=16,
        )
    return options
