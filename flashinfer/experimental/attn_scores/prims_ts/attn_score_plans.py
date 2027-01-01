# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.

"""Bind serving shortlist tactics to decode and contiguous prefill plans."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, fields, replace
from functools import cache, partial
from operator import attrgetter
from typing import TYPE_CHECKING

from .._selective_math_policy import base_relu_math_mode
from . import attn_score_prefill_binding as prefill_binding
from .attn_score_config import (
    AttnScoreArchitectures,
    AttnScoreBindingEnvelope,
    AttnScoreConfig,
    TacticRejected,
)
from .attn_score_tactics import (
    AttnScoreTactic,
    CandidatePlan,
    use_tactic,
)

if TYPE_CHECKING:
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tactics import (
        SamplerTactic,
    )


@dataclass(frozen=True, kw_only=True)
class BindingShape:
    """The FP8/FP32 scoring ABI and exact prepared capacity of either phase."""

    # Device architecture used to resolve offers.
    arch: str
    # Elements per query or key head.
    head_dim: int
    # Query heads per row.
    heads: int
    # Prepared compressed-key capacity.
    keys: int
    # Score reduction arithmetic contract.
    math_mode: str
    # SM count used by the scheduler.
    num_sms: int
    # Total logical query rows.
    rows: int
    # Selected keys per row.
    top_k: int
    # Apply one uniform head weight after ReLU instead of reading a weight tensor.
    uniform_query_weight: bool = False

    def band(self, *, next_n=None, qkv_dtype="fp8", allow_outside=False):
        from .attn_score_shortlists import serving_key

        return serving_key(
            self.arch,
            self.heads,
            self.head_dim,
            self.keys,
            rows=self.rows,
            sms=self.num_sms,
            top_k=self.top_k,
            math_mode=self.math_mode,
            next_n=next_n,
            qkv_dtype=qkv_dtype,
            uniform_query_weight=self.uniform_query_weight,
            allow_outside=allow_outside,
        )


@dataclass(frozen=True, kw_only=True)
class DecodeShape(BindingShape):
    # Backend scope of the serving binding.
    backend_scope: str = "primsts"
    # Use the balanced partition when the workspace fits.
    balanced: bool
    # Original tokens per compressed key.
    compression_ratio: int
    # Whether the shape fills the prepared workspace.
    full_workspace: bool = True
    # Whether candidate records share one global arena.
    global_pooled: bool
    # Device L2 capacity for the raster policy.
    l2_cache_bytes: int
    # Whether query tiles may share the same KV traversal.
    l2_raster: bool
    # Optional maximum request count of the workspace.
    max_batch_size: InitVar[int | None] = None
    # Optional maximum total query rows of the workspace.
    max_chunk_size: InitVar[int | None] = None
    # Query rows per request.
    next_n: int
    # Compressed keys per page.
    page_size: int
    # Optional page-table columns per request.
    page_table_extent: InitVar[int | None] = None

    def __post_init__(self, max_batch_size, max_chunk_size, page_table_extent):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is int and value < 1:
                raise TacticRejected(f"decode shortlist {field.name} must be positive")
        if self.rows % self.next_n:
            raise TacticRejected("decode shortlist rows must fit the request layout")
        AttnScoreBindingEnvelope.validate_context(self.keys)
        pages = (self.keys + self.page_size - 1) // self.page_size
        if page_table_extent is not None and (
            type(page_table_extent) is not int or page_table_extent < pages
        ):
            raise TacticRejected(
                "decode page-table extent must cover the context capacity"
            )
        batch = self.rows // self.next_n
        if not (
            self.next_n <= AttnScoreBindingEnvelope.decode_query_rows
            and batch <= AttnScoreBindingEnvelope.decode_batch
        ):
            raise TacticRejected(
                "decode shortlist binding is outside the serving envelope"
            )
        if max_batch_size is not None or max_chunk_size is not None:
            if (
                type(max_batch_size) is not int
                or type(max_chunk_size) is not int
                or batch > max_batch_size
                or self.rows > max_chunk_size
            ):
                raise TacticRejected("decode binding exceeds its workspace capacity")
            # Capacity profiles bind the full allocation.
            object.__setattr__(
                self,
                "full_workspace",
                batch == max_batch_size and self.rows == max_chunk_size,
            )

    def tuning_key(self):
        """Identify the exact workload while sharing offers across page sizes."""
        key = _decode_tuning_key(self)
        return (*key, "uniform_query_weight") if self.uniform_query_weight else key


# Winner caches serialize these values in this order across page sizes.
_DECODE_TUNING_KEY_FIELDS = (
    "arch",
    "num_sms",
    "heads",
    "head_dim",
    "rows",
    "keys",
    "top_k",
    "math_mode",
    "next_n",
    "compression_ratio",
    "l2_cache_bytes",
    "global_pooled",
    "balanced",
    "l2_raster",
    "full_workspace",
    "backend_scope",
)
if sorted(_DECODE_TUNING_KEY_FIELDS) != sorted(
    field.name
    for field in fields(DecodeShape)
    if field.name not in ("page_size", "uniform_query_weight")
):
    raise RuntimeError("DecodeShape fields and its persisted tuning key disagree")
_decode_tuning_key = attrgetter(*_DECODE_TUNING_KEY_FIELDS)


@dataclass(frozen=True, kw_only=True)
class DecodePlanOffer:
    # Candidate record capacity per row.
    capacity: int
    # Resolved candidate scorer configuration.
    k2: AttnScoreConfig
    # Runtime scheduler quantum in keys.
    kv_per_work_item: int | None = None
    # Whether the schedule groups readers of the same KV.
    l2_raster: bool
    # Bound METADATA launch mode.
    metadata: str
    # Bound K1 sampler tactic.
    sampler: SamplerTactic
    # Resolved scheduler and work-item identity.
    work_size_identity: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.sampler is None:
            raise TacticRejected("a decode offer needs a sampler")
        if self.capacity < 1:
            raise TacticRejected("invalid decode publication capacity")
        if self.metadata not in ("none", "regular"):
            raise TacticRejected(
                f"invalid decode METADATA mode {self.metadata!r}; expected none or regular"
            )
        self.sampler.validate_backend("decode")

    def key(self):
        return (
            self.k2.variant_name,
            self.capacity,
            self.metadata,
            self.l2_raster,
            self.sampler,
            self.kv_per_work_item,
            self.work_size_identity,
        )


def decode_seed_limits(shape):
    """Choose legal constructor limits for checks without caller tensors."""
    batch = shape.rows // shape.next_n
    rows = (
        shape.rows
        if shape.full_workspace
        else (shape.rows + 1 if shape.balanced else 1 << 24)
    )
    return dict(max_batch_size=batch, max_chunk_size=rows)


def resolve_decode_offer(
    shape,
    *,
    num_pages,
    limits=None,
    compression_ratio=None,
    tactic=None,
    cell_sampler=None,
    spec=None,
):
    """Resolve the chosen overrides using exact caller geometry."""
    from flashinfer.experimental.attn_scores.selective_decode import (
        _resolve_decode_plan_sampler,
        decode_candidate_plan,
        decode_metadata_plan,
    )

    arch = AttnScoreArchitectures.targets[shape.arch]
    limits = decode_seed_limits(shape) if limits is None else limits
    ratio = shape.compression_ratio if compression_ratio is None else compression_ratio
    options = dict(
        arch=arch,
        num_sms=shape.num_sms,
        compression_ratio=ratio,
        batch=shape.rows // shape.next_n,
        num_heads=shape.heads,
        next_n=shape.next_n,
        page_size=shape.page_size,
        max_keys=shape.keys,
        top_k=shape.top_k,
        math_mode=shape.math_mode,
        uniform_query_weight=shape.uniform_query_weight,
        l2_cache_bytes=shape.l2_cache_bytes,
        global_pooled=shape.global_pooled,
        balanced_kv=shape.balanced,
        l2_raster=shape.l2_raster,
        **limits,
    )
    if tactic == AttnScoreTactic():
        tactic = None
    fixed_grid = (
        tactic is not None
        and tactic.sched_mode == "grid_stride"
        and tactic.stage_unroll is not None
    )
    if fixed_grid:
        # Fixed-unit offers use the resolved candidate layout with static KV cuts.
        with use_tactic(None):
            base = decode_candidate_plan(**options)
        cfg = replace(
            base.kernel.cfg,
            sched_mode="grid_stride",
            split_kv=1,
            inline_balanced=False,
            cta_shards=None,
            ctas_per_sm=None,
            stage_unroll=tactic.stage_unroll,
        )
        cfg = tactic.apply_to_config(cfg)
        options.update(kernel_cfg=cfg, kernel_capacity=base.capacity, offline=False)
    with use_tactic(tactic):
        plan = decode_candidate_plan(**options)

        def resolve_sampler():
            return _resolve_decode_plan_sampler(
                plan,
                next_n=shape.next_n,
                max_keys=shape.keys,
                arch=arch,
                compression_ratio=ratio,
                num_pages=num_pages,
                spec=spec,
            )

        sampler = resolve_sampler()
        if cell_sampler and any(
            getattr(sampler, field) != value for field, value in cell_sampler.items()
        ):
            from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tactics import (
                SamplerTactic,
            )

            from . import attn_score_decode_binding as sampler_binding
            from .sample.attn_score_sample_max_ctas_kernel import (
                validate_max_ctas_tactic,
            )

            choices = {"backend": sampler.backend}
            if (
                cell_sampler.get("implementation", sampler.implementation)
                == sampler.implementation
            ):
                choices = dict(sampler.key())
                for field in (
                    "proposal_ctas",
                    "proposal_warps",
                    "proposal_cluster_size",
                    "score_tile_extrema",
                ):
                    choices.pop(field, None)
            choices = sampler_binding._decode_proposal_fields(
                choices | cell_sampler,
                abi=dict(
                    arch=shape.arch,
                    next_n=shape.next_n,
                    num_heads=shape.heads,
                    top_k=shape.top_k,
                ),
                rows=shape.rows,
                keys=shape.keys,
                sms=shape.num_sms,
                inline_candidate=plan.kernel.cfg.inline_balanced,
                candidate=plan.kernel,
            )
            choice = SamplerTactic(**choices)
            if choice.implementation == "max_ctas":
                validate_max_ctas_tactic(choice)
            with use_tactic(sampler=choice):
                sampler = resolve_sampler()
        cfg = plan.kernel.cfg
        metadata = decode_metadata_plan(
            plan, cfg, sampler, next_n=shape.next_n, max_keys=shape.keys
        )
    # Size the ring after planning: extra slots should not enlarge the
    # scheduler's KV work item or change the sampler paired with this drain.
    return DecodePlanOffer(
        k2=cfg.with_store_depth(tactic),
        capacity=plan.capacity,
        metadata=metadata.mode,
        l2_raster=plan.dispatch.l2_raster,
        sampler=sampler,
        kv_per_work_item=plan.kv_per_work_item,
        work_size_identity=getattr(plan.kernel, "work_size_identity", None),
    )


def bind_decode_offer(shape, offer, *, num_pages):
    """Validate the frozen offer on the current workspace without compiling."""
    from flashinfer.experimental.attn_scores.selective_decode import (
        DecodeCandidatePlan,
        DecodeDispatch,
        decode_metadata_plan,
        validate_decode_candidate_config,
    )

    from . import attn_score_decode_binding as decode_binding
    from .attn_score_kernel import PrimsTSFP8MQASelectiveLogitsKernel

    cfg = offer.k2
    validate_decode_candidate_config(cfg)
    batch = shape.rows // shape.next_n
    tiles = batch * ((shape.next_n + cfg.tile_q - 1) // cfg.tile_q)
    cfg.candidate_buffers(shape.rows, offer.capacity)
    if offer.sampler.tma_gather:
        offer.sampler.validate_decode_gather4(
            arch=shape.arch,
            head_dim=shape.head_dim,
            page_size=shape.page_size,
            smem_capacity=cfg.smem_capacity,
            num_pages=num_pages,
            rows=shape.rows,
            next_n=shape.next_n,
        )
    kernel = PrimsTSFP8MQASelectiveLogitsKernel.from_config(cfg, shape.num_sms)
    if offer.work_size_identity is not None:
        kernel.work_size_identity = offer.work_size_identity
    plan = DecodeCandidatePlan(
        kernel=kernel,
        capacity=offer.capacity,
        tile_q=cfg.tile_q,
        query_tiles=tiles,
        split_kv=cfg.kv_splits,
        dispatch=DecodeDispatch(
            cfg.global_pooled, cfg.sched == "balanced", offer.l2_raster
        ),
        batch=batch,
        top_k=shape.top_k,
        sampler=offer.sampler,
        metadata_mode=offer.metadata,
    )
    plan = replace(
        plan,
        kv_per_work_item=decode_binding.decode_work_item(
            plan, max_keys=shape.keys, override=offer.kv_per_work_item
        ),
    )
    metadata = decode_metadata_plan(
        plan, cfg, offer.sampler, next_n=shape.next_n, max_keys=shape.keys
    )
    if metadata.mode != offer.metadata:
        raise TacticRejected("the packaged METADATA mode does not fit this binding")
    return plan


def k2_matches_incumbent(cfg, fields):
    """Match explicit K2 geometry fields against the fully resolved incumbent.

    Work-item length is a launch override. Both binders can preserve the
    incumbent geometry while applying it.
    """
    return all(
        value
        == getattr(cfg, "has_store_wg" if name == "store_warpgroup" else name, ...)
        for name, value in fields.items()
        if name != "kv_per_work_item"
    )


def bind_decode_cell_tactic(
    shape,
    tactic,
    incumbent,
    *,
    num_pages,
    limits=None,
    compression_ratio=None,
    spec=None,
):
    options = dict(
        num_pages=num_pages,
        limits=limits,
        compression_ratio=compression_ratio,
        spec=spec,
    )
    fields = tactic.get("k2_candidate", {})
    if k2_matches_incumbent(incumbent.k2, fields):
        # Passing redundant geometry overrides would disable default epilogue
        # tuning, including automatic sharding, on sampler-only offers.
        fields = (
            {"kv_per_work_item": unit}
            if (unit := fields.get("kv_per_work_item")) is not None
            else {}
        )
    sampler = tactic.get("k1_sample")
    if not fields and (
        not sampler
        or all(
            getattr(incumbent.sampler, key) == value for key, value in sampler.items()
        )
    ):
        offer = incumbent
    else:
        offer = resolve_decode_offer(
            shape,
            tactic=AttnScoreTactic(**fields),
            cell_sampler=sampler,
            **options,
        )
    if tactic.get("inline_meta") is False:
        # Apply METADATA after binding the inline twin's K2 geometry.
        offer = replace(
            offer,
            metadata="regular",
            k2=replace(offer.k2, inline_balanced=False),
        )
    return offer, bind_decode_offer(shape, offer, num_pages=num_pages)


def _decode_one_wave_geometry(shape, *, max_tile_q):
    """Return a balanced one-wave query-tile geometry for multi-row decode, or None."""
    if not (shape.balanced and shape.global_pooled and shape.next_n > 1):
        return None
    cap = min(shape.next_n, 256 // shape.heads)
    if max_tile_q is not None:
        cap = min(cap, max_tile_q)
    if cap < 1:
        return None
    min_tiles = (shape.next_n + cap - 1) // cap
    batch = shape.rows // shape.next_n
    sms = shape.num_sms
    for wi in (256, 512):
        kv_items = (shape.keys + wi - 1) // wi
        max_tiles_per_req = sms // (batch * kv_items)
        if max_tiles_per_req < min_tiles:
            continue
        tiles = min(shape.next_n, max_tiles_per_req)
        tile_q = (shape.next_n + tiles - 1) // tiles
        if tile_q < cap:
            return {"tile_q": tile_q, "kv_per_work_item": wi}
        if wi > 256:
            return {"kv_per_work_item": wi}
    return None


def _decode_base_shortlist(shape):
    from .attn_score_shortlists import shortlist

    return shortlist(shape.band(next_n=shape.next_n, allow_outside=True))


def _score_complete_pdl_tactic(tactic):
    k1 = dict(tactic.get("k1_sample", {}))
    if (
        k1.get("pdl_trigger") is not None
        or k1.get("implementation") == "pipeline"
        or k1.get("proposal") == "parallel_histogram"
    ):
        return None
    return {**tactic, "k1_sample": {**k1, "pdl_trigger": "score_complete"}}


def _decode_fp32_shortlist(shape, *, max_tile_q=None, base=None):
    """Shortlist tactics, then a one-wave variant of each distinct stored offer."""
    from .attn_score_shortlists import append_variants

    if base is None:
        base = _decode_base_shortlist(shape)
    if not base or not (
        geometry := _decode_one_wave_geometry(shape, max_tile_q=max_tile_q)
    ):
        return base

    def one_wave(record):
        offer = dict(record)
        offer.pop("inline_meta", None)
        k2 = dict(offer.get("k2_candidate", {}))
        k2.pop("tile_q", None)
        if geometry.get("tile_q") == 1:
            k2.pop("tile_kv", None)
        offer["k2_candidate"] = {**k2, **geometry}
        return offer

    return append_variants(base, base, one_wave)


def decode_shortlist_with_one_wave(shape, *, max_tile_q=None, base=None):
    """Shortlist tactics plus generated offers and the indices of one-wave offers."""
    native = shape.math_mode == "native_fp16"
    source = replace(shape, math_mode="relu_fast") if native else shape
    base_choices = _decode_base_shortlist(source) if base is None else tuple(base)
    choices = _decode_fp32_shortlist(source, max_tile_q=max_tile_q, base=base_choices)
    one_wave = set(range(len(base_choices), len(choices)))
    # SASS/NCU: in native_fp16 decode, K1 and K2 both saturate the FP16 tcgen05
    # MMA, packed TMEM load, and HFMA2/HADD2 pipes, so overlapping K1 under early
    # PDL dilates both stages; score_complete drains K1's FP16 pipes before K2
    # starts. FP32 K1 uses FP32 MMA, unpacked TMEM loads, and FADD2 and overlaps
    # cleanly without it.
    if not native or not choices:
        return choices, frozenset(one_wave)
    combined = list(choices)
    for idx, tactic in enumerate(choices):
        late = _score_complete_pdl_tactic(tactic)
        if late is not None:
            if idx in one_wave:
                one_wave.add(len(combined))
            combined.append(late)
    return tuple(combined), frozenset(one_wave)


def decode_shortlist(shape, *, max_tile_q=None, base=None):
    """Shortlist tactics plus the generated offers that decode autotuning appends."""
    return decode_shortlist_with_one_wave(shape, max_tile_q=max_tile_q, base=base)[0]


def one_wave_fits(shape, plan):
    """An appended one-wave offer is served only if it fills at most one wave."""
    kv_items = (shape.keys + plan.kv_per_work_item - 1) // plan.kv_per_work_item
    return plan.query_tiles * kv_items <= shape.num_sms


def table_decode_offers(
    shape,
    *,
    num_pages,
    limits=None,
    compression_ratio=None,
    alternates=False,
    spec=None,
    unit_scale=False,
):
    native = shape.math_mode == "native_fp16"
    source = replace(shape, math_mode="relu_fast") if native else shape
    base = _decode_base_shortlist(source)
    if not base:
        return
    found = set()
    early_offers = []
    for index, offer, plan in _fp32_decode_offers(
        source,
        num_pages=num_pages,
        limits=limits,
        compression_ratio=compression_ratio,
        spec=spec,
        base=base,
    ):
        try:
            cfg = offer.k2
            if native:
                cfg = cfg.fp16_twin(unit_scale=unit_scale)
            offer, plan = _fit_decode_offer(source, offer, plan, cfg, num_pages)
            if offer in found:
                continue
            resolved = None
            if native or plan.kernel.cfg is not cfg:
                resolved = resolve_shape_decode(
                    source, plan, num_pages=num_pages, spec=spec
                )
        except TacticRejected:
            continue
        found.add(offer)
        yield index, offer, plan
        if not alternates:
            return
        if native:
            early_offers.append((index, offer, resolved))
    # Native FP16 only (see decode_shortlist_with_one_wave): K1 and K2 share the
    # FP16 tcgen05 MMA, packed TMEM, and HFMA2 pipes, whereas FP32 K1 overlaps cleanly.
    if native and early_offers:
        fp32_choices = _decode_fp32_shortlist(
            source, max_tile_q=early_offers[0][1].k2.tile_q
        )
        late_indices = {}
        next_index = len(fp32_choices)
        for base_index, tactic in enumerate(fp32_choices):
            if _score_complete_pdl_tactic(tactic) is not None:
                late_indices[base_index] = next_index
                next_index += 1
        for base_index, offer, resolved in early_offers:
            late_index = late_indices.get(base_index)
            sampler = offer.sampler
            if (
                late_index is None
                or resolved is None
                or resolved.sampler is None
                or sampler.implementation != "max_ctas"
                or sampler.proposal != "reference"
                or sampler.pdl_trigger not in (None, "early")
                or resolved.sampler[0].cfg.pdl_trigger != "early"
            ):
                continue
            try:
                late_offer = replace(
                    offer,
                    sampler=replace(sampler, pdl_trigger="score_complete"),
                )
                if late_offer in found:
                    continue
                late_plan = bind_decode_offer(source, late_offer, num_pages=num_pages)
                resolve_shape_decode(source, late_plan, num_pages=num_pages, spec=spec)
            except TacticRejected:
                continue
            found.add(late_offer)
            yield late_index, late_offer, late_plan
    if native and not found:
        raise TacticRejected("no FP16 twin binds this paged shortlist")


def resolve_fp16_decode_planner_plan(
    shape,
    *,
    num_pages,
    limits=None,
    compression_ratio=None,
    spec=None,
    unit_scale=False,
):
    """Derive the single untuned FP16 decode plan from the FP32 planner."""
    source = replace(shape, math_mode="relu_fast")
    offer = resolve_decode_offer(
        source,
        num_pages=num_pages,
        limits=limits,
        compression_ratio=compression_ratio,
        spec=spec,
    )
    cfg = offer.k2.fp16_twin(unit_scale=unit_scale)
    _, plan = _fit_decode_offer(source, offer, None, cfg, num_pages)
    resolve_shape_decode(source, plan, num_pages=num_pages, spec=spec)
    return plan


def _fit_decode_offer(shape, offer, plan, cfg, num_pages):
    # FP16 inherits FP32 geometry, not the FP32 weight register footprint.
    cfg = cfg.fit_decode_drain()
    if cfg is offer.k2:
        return offer, plan
    offer = replace(offer, k2=cfg)
    return offer, bind_decode_offer(shape, offer, num_pages=num_pages)


def _fp32_decode_offers(
    shape, *, num_pages, limits, compression_ratio, spec, base=None
):
    if base is None:
        base = _decode_base_shortlist(shape)
    if not base:
        return

    options = dict(
        num_pages=num_pages,
        limits=limits,
        compression_ratio=compression_ratio,
        spec=spec,
    )
    # The incumbent only resolves sparse tactic fields; it is never served.
    incumbent = resolve_decode_offer(shape, **options)
    choices = decode_shortlist(shape, base=base, max_tile_q=incumbent.k2.tile_q)
    found = set()
    for index, tactic in enumerate(choices):
        try:
            offer, plan = bind_decode_cell_tactic(shape, tactic, incumbent, **options)
            cfg = offer.k2
            if cfg.inline_balanced and cfg.buffered_store:
                cfg = cfg.with_inline_store(tactic.get("k2_candidate", {}))
            if cfg is not offer.k2:
                offer = replace(offer, k2=cfg)
                plan = bind_decode_offer(shape, offer, num_pages=num_pages)
            resolve_shape_decode(shape, plan, num_pages=num_pages, spec=spec)
        except TacticRejected:
            # The first tactic that binds this shape serves it.
            continue
        if index >= len(base) and not one_wave_fits(shape, plan):
            continue
        if offer in found:
            continue
        yield index, offer, plan
        found.add(offer)
    if not found:
        if spec is not None and spec.max_num_banks is not None:
            raise TacticRejected("no decode tactic binds this shape with max_num_banks")
        raise TacticRejected("no shortlist tactic binds this decode shape")


@dataclass(frozen=True)
class ResolvedDecodePlan:
    """One decode plan bound the way the workspace binds it, without buffers.

    ``sampler`` is the PrimsTS K1 ``(scorer, grid, tactic)``, or None for a
    reference sampler.
    """

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Resolved K2 candidate scorer config.
    k2: object
    # METADATA and BALANCE plan the workspace launches, if any.
    metadata: object
    # Bound decode candidate plan: kernel, capacity, dispatch and batch.
    plan: object
    # PrimsTS K1 as (scorer, grid, tactic); None for a reference sampler.
    sampler: tuple | None

    def layer_sampler(self, arch):
        """Resolve K1 when a later layer reuses separately published metadata."""
        bound = self.sampler
        if self.metadata.sampler_inline or bound is None:
            return bound
        scorer, grid, tactic = bound
        if not getattr(scorer.cfg, "pdl_prologue", False):
            return bound
        # With METADATA omitted, K1 must acquire its predecessor before reading Q.
        config = replace(
            scorer.cfg, pdl_prologue=False, smem_capacity=arch.smem_capacity
        )
        return type(scorer)(config), grid, tactic

    @property
    def kernel_names(self):
        from .attn_score_shortlists import resolved_kernel_names

        stage = self.metadata.stage_type(
            query_tiles=self.plan.query_tiles, smem_capacity=self.k2.smem_capacity
        )
        return resolved_kernel_names(
            k1=None if self.sampler is None else self.sampler[0].cfg.variant_name,
            k2=self.k2,
            metadata=None if stage is None else stage.__name__,
        )


def resolve_bound_decode(
    plan, sampler, *, rows, next_n, keys, arch, num_pages, spec=None
):
    """Bind K2, METADATA and K1 for a bound decode plan.

    The workspace and every CPU caller (offer filters, tuner previews and the
    AOT inventory) resolve a plan here, so they agree on the launched kernels.
    Heads, page size, math mode, TopK and SMs come from the plan.
    """
    from flashinfer.experimental.attn_scores.selective_decode import (
        decode_metadata_plan,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_sample_kernel import (
        prims_decode_sample_scorer,
    )

    from . import attn_score_decode_binding as sampler_binding
    from .sample.attn_score_config import decode_sample_capacity

    k2 = plan.kernel.cfg
    if (
        spec is not None
        and spec.max_num_banks is not None
        and k2.num_count_segments > spec.max_num_banks
    ):
        raise TacticRejected("decode candidate segments exceed max_num_banks")
    metadata = decode_metadata_plan(plan, k2, sampler, next_n=next_n, max_keys=keys)
    if sampler is None or sampler.backend != "primsts":
        if spec is not None:
            raise TacticRejected("spec requires a PrimsTS decode sampler")
        return ResolvedDecodePlan(plan=plan, k2=k2, sampler=None, metadata=metadata)
    cfg, num_sms = plan.kernel.cfg, plan.kernel.num_sms
    capacity = decode_sample_capacity(keys, plan.top_k, spec)
    tactic = sampler_binding._co_resident_reference_proposal(
        sampler, capacity, plan.kernel, rows=rows, next_n=next_n, num_sms=num_sms
    )
    tactic.validate_decode_proposal_cluster(arch=arch.name, sample_capacity=capacity)
    scorer, grid = prims_decode_sample_scorer(
        rows=rows,
        capacity=capacity,
        heads=cfg.num_heads,
        page_size=cfg.page_size,
        next_n=next_n,
        top_k=plan.top_k,
        math_mode=base_relu_math_mode(cfg.math_mode),
        fp16_rescale=cfg.rescale_q if cfg.math_mode == "native_fp16" else None,
        uniform_query_weight=cfg.uniform_query_weight,
        sms=num_sms,
        arch=arch,
        tactic=tactic,
        pdl=True,
        balanced=plan.dispatch.balanced_kv or cfg.cta_shards is not None,
        num_pages=num_pages,
        inline_metadata=metadata.sampler_inline,
        sample_limit=spec._sample_limit if spec is not None else None,
        sample_rank_sigma=spec.sample_rank_sigma if spec is not None else None,
    )
    if (
        cfg.uniform_query_weight
        and (
            arch.name,
            rows,
            next_n,
            cfg.num_heads,
            cfg.page_size,
            plan.top_k,
            cfg.math_mode,
        )
        == ("sm_103a", 8, 1, 4, 64, 512, "relu_fast")
        and tactic.implementation == "pipeline"
        and tactic.proposal == "parallel_histogram"
        and tactic.tma_gather
        and tactic.score_tile_extrema
        and scorer.threads == 384
        and grid <= num_sms
        and scorer.cfg.stage_unroll == 4
        and k2.global_pooled
        and k2.sched_mode == "grid_stride"
        and k2.cta_shards == 55
        and k2.tile_kv == 128
        and k2.stage_unroll == 1
    ):
        # The implicit K1 fits next to two K2 CTAs in the SM register file.
        # Reserve SMEM to allow the same one K2 CTA alongside K1 as explicit W.
        scorer.launch_smem_bytes = 128 * 1024
    tactic = replace(tactic, tma_gather=bool(tactic.tma_gather))
    return ResolvedDecodePlan(
        plan=plan, k2=k2, sampler=(scorer, grid, tactic), metadata=metadata
    )


def resolve_shape_decode(shape, plan, *, num_pages, spec=None):
    """Resolve a bound plan at a benchmark or envelope shape."""
    arch = AttnScoreArchitectures.targets[shape.arch]
    size = dict(rows=shape.rows, next_n=shape.next_n, keys=shape.keys, arch=arch)
    return resolve_bound_decode(
        plan, plan.sampler, num_pages=num_pages, spec=spec, **size
    )


def resolve_decode_plan(shape, record, incumbent, *, num_pages, unit_scale=False):
    """Bind a shortlist record through K2, METADATA and K1 on the CPU."""
    native = shape.math_mode == "native_fp16"
    source = replace(shape, math_mode="relu_fast") if native else shape
    offer, plan = bind_decode_cell_tactic(
        source, record, incumbent, num_pages=num_pages
    )
    cfg = offer.k2.fp16_twin(unit_scale=unit_scale) if native else offer.k2
    _, plan = _fit_decode_offer(source, offer, plan, cfg, num_pages)
    return resolve_shape_decode(source, plan, num_pages=num_pages)


@dataclass(frozen=True)
class PrefillBinding:
    """The prepared prefill dispatch that table offers bind against."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Target AttnScoreArch of the binding.
    arch: object
    # Candidate records per query row in the publication arena.
    capacity: int
    # Query heads per token.
    heads: int
    # Default (K2 config, plan) pair; sparse table offer fields resolve on top of it.
    incumbent: tuple
    # Compressed keys of the prefill context.
    keys: int
    # Score math policy, e.g. relu_fast or relu_strict.
    math_mode: str
    # Upper bound on KV partitions of the candidate publication.
    max_partitions: int
    # Optional second arena view for a balanced candidate.
    raster: AttnScoreConfig | None
    # Plans the raster table of a balanced config for this workload; raises TacticRejected.
    raster_planner: object
    # Query rows in the prefill chunk.
    rows: int
    # Selected keys per query row.
    top_k: int
    # Apply one uniform head weight after ReLU instead of reading a weight tensor.
    uniform_query_weight: bool
    # Fund a second arena view from the automatic cluster search budget.
    exchange_cluster: bool = False


@dataclass(frozen=True)
class ResolvedPrefillPlan:
    """One prefill offer bound through the wrapper's table binder."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Resolved K2 candidate scorer config.
    k2: object
    # Bound prefill candidate plan: publication, KV split and tactic.
    plan: object

    @property
    def kernel_names(self):
        from .attn_score_shortlists import resolved_kernel_names

        return resolved_kernel_names(k2=self.k2)


def prefill_binding_for(
    arch,
    *,
    heads,
    rows,
    keys,
    top_k,
    math_mode,
    compression_ratio,
    capacity=None,
    uniform_query_weight=False,
):
    """Prepare the standalone FP8 prefill dispatch at a benchmark shape."""
    capacity = capacity or prefill_binding.prefill_capacity(heads, top_k, keys)
    incumbent = prefill_dispatch_config(
        heads,
        rows,
        keys,
        arch.num_sms,
        capacity,
        math_mode,
        arch,
        top_k,
        uniform_query_weight=uniform_query_weight,
    )
    raster, _, exchange_cluster = prefill_binding.raster_offer(
        arch,
        heads,
        rows,
        keys,
        top_k,
        math_mode,
        arch.num_sms,
        compression_ratio,
        True,
        uniform_query_weight,
    )
    return PrefillBinding(
        arch=arch,
        raster_planner=partial(
            prefill_binding._banked_raster,
            rows=rows,
            keys=keys,
            ctas=arch.num_sms,
            compression_ratio=compression_ratio,
        ),
        uniform_query_weight=uniform_query_weight,
        heads=heads,
        rows=rows,
        keys=keys,
        top_k=top_k,
        math_mode=math_mode,
        capacity=capacity,
        max_partitions=incumbent[1].partitions,
        raster=raster,
        exchange_cluster=exchange_cluster,
        incumbent=incumbent,
    )


def prefill_offers(binding, *, table=None):
    """The band's packaged offers in rank order, as autotune profiles them."""
    tactics, _ = _prefill_table(
        **vars(binding), pdl=True, allow_outside=True, table=table
    )
    return tactics


def resolve_prefill_plan(binding, *, index=0, records=None):
    """Bind one prefill offer with the binder the public wrapper uses."""
    choices = table_prefill_choices(
        **vars(binding),
        pdl=True,
        records=records,
        indices=(index,),
    )
    if not choices:
        raise TacticRejected("prefill offer does not bind to this workload")
    plan, (_, cfg) = next(iter(choices.items()))
    return ResolvedPrefillPlan(plan=plan, k2=cfg)


def decode_shape(
    arch,
    *,
    rows,
    keys,
    heads,
    next_n,
    page_size,
    top_k,
    math_mode,
    compression_ratio,
    full_workspace=True,
    uniform_query_weight=False,
):
    from flashinfer.experimental.attn_scores.selective_decode import (
        decode_dispatch,
    )

    batch = rows // next_n
    limits = dict(max_batch_size=batch, max_chunk_size=rows + (not full_workspace))
    dispatch = decode_dispatch(arch=arch, num_heads=heads, **limits)
    return DecodeShape(
        arch=arch.name,
        uniform_query_weight=uniform_query_weight,
        num_sms=arch.num_sms,
        heads=heads,
        head_dim=128,
        next_n=next_n,
        rows=rows,
        keys=keys,
        page_size=page_size,
        top_k=top_k,
        math_mode=math_mode,
        compression_ratio=compression_ratio,
        l2_cache_bytes=132644864,
        global_pooled=dispatch.global_pooled,
        balanced=dispatch.balanced_kv,
        l2_raster=dispatch.l2_raster,
        full_workspace=full_workspace,
    )


def pool_pages(shape):
    return shape.rows // shape.next_n * (-(-shape.keys // shape.page_size))


_PREFILL_RELU_RATIO_FIELDS = (
    "relu_alu_count",
    "relu_alu_period",
    "relu_alu_slot_period",
)


def prefill_mixed_incumbent(cfg, incumbent, work_item, incumbent_work_item):
    """Return the mixed kernel when the FMA-only offer reuses the incumbent."""
    if not cfg.relu_alu_count or work_item != incumbent_work_item:
        return None
    ratio = {name: getattr(incumbent, name) for name in _PREFILL_RELU_RATIO_FIELDS}
    return cfg if replace(cfg, **ratio) == incumbent else None


def _prefill_table(
    arch,
    *,
    heads,
    rows,
    keys,
    top_k,
    math_mode,
    capacity,
    pdl,
    max_partitions,
    raster=None,
    raster_planner=None,
    exchange_cluster=False,
    qkv_dtype="fp8",
    num_sms=None,
    incumbent=None,
    allow_outside=False,
    records=None,
    uniform_query_weight=None,
    table=None,
):
    from .attn_score_shortlists import (
        SAMPLER_FIELDS,
        SCORER_FIELDS,
        append_variants,
        chain_product,
        shortlist,
    )
    from .sample.attn_score_tactics import SamplerTactic

    num_sms = num_sms or arch.num_sms
    if uniform_query_weight is None:
        uniform_query_weight = bool(
            incumbent is not None and incumbent[0].uniform_query_weight
        )
    tactics = records
    if records is None:
        shape = BindingShape(
            arch=arch.name,
            uniform_query_weight=uniform_query_weight,
            num_sms=num_sms,
            heads=heads,
            head_dim=128,
            rows=rows,
            keys=keys,
            top_k=top_k,
            math_mode=math_mode,
        )
        tactics = shortlist(
            shape.band(qkv_dtype=qkv_dtype, allow_outside=allow_outside), table
        )
    if not tactics:
        return tactics, None
    if incumbent is None:
        incumbent = prefill_dispatch_config(
            heads,
            rows,
            keys,
            num_sms,
            capacity,
            math_mode,
            arch,
            top_k,
            max_partitions=max_partitions,
            pdl=pdl,
            qkv_dtype=qkv_dtype,
            uniform_query_weight=uniform_query_weight,
        )
    base, baseline_plan = incumbent
    if uniform_query_weight and not base.uniform_query_weight:
        base = replace(base, uniform_query_weight=True)

    # Cluster eligibility probes the same indices as serving; new records only append.
    @cache
    def bind(index):
        record = tactics[index]
        sampler = None
        if options := record.get("k1_sample"):
            sampler = SamplerTactic(backend="primsts", **options)
            sampler.validate_backend("prefill")
        fields = dict(record.get("k2_candidate", {}))
        ratio = {}
        for name in _PREFILL_RELU_RATIO_FIELDS:
            value = fields.pop(name, None)
            if value is not None:
                ratio[name] = value
        override = fields.get("kv_per_work_item")
        if fields.get("sched_mode") == "balanced":
            if raster is None or base.packed_kv_origin or qkv_dtype != "fp8":
                raise TacticRejected("no balanced raster for this prefill binding")
            # The ALU ReLU ratio decides the balanced weight placement.
            tactic = AttnScoreTactic(**fields, **ratio)
            cfg = tactic.apply_to_config(raster)
            if prefill_binding.raster_geometry(cfg) != prefill_binding.raster_geometry(
                raster
            ):
                # The wrapper plans one raster table per tile geometry.
                if raster_planner is None:
                    raise TacticRejected("no raster plan for this scorer's tiles")
                raster_planner(cfg)
            choice = CandidatePlan(
                # Stream topology belongs to the plan, not the scheduling tactic.
                epi_wg_kv=cfg.epi_wg_kv,
                split_kv=cfg.split_kv,
                tactic=replace(tactic, epi_wg_kv=None),
                kv_per_work_item=prefill_binding.work_item_length(
                    cfg, rows, num_sms, arch.name, tactic
                ),
            )
        elif k2_matches_incumbent(base, fields):
            choice, cfg = baseline_plan, base
            if override is not None:
                choice = replace(
                    choice, kv_per_work_item=cfg.work_item_length(override)
                )
        else:
            choice, cfg = bind_prefill_offer(
                arch,
                AttnScoreTactic(**fields),
                heads=heads,
                rows=rows,
                keys=keys,
                top_k=top_k,
                math_mode=math_mode,
                capacity=capacity,
                pdl=pdl,
                max_partitions=max_partitions,
                qkv_dtype=qkv_dtype,
                num_sms=num_sms,
                uniform_query_weight=uniform_query_weight,
            )
        if any(getattr(cfg, name) != value for name, value in ratio.items()):
            cfg = replace(cfg, **ratio)
            choice = replace(choice, tactic=replace(choice.tactic, **ratio))
        return replace(choice, sampler=sampler), cfg

    if records is None and not base.packed_kv_origin and raster is not None:
        if exchange_cluster:
            cluster = [
                index
                for index, record in enumerate(tactics)
                if record.get("k2_candidate", {}).get("cluster_q")
            ]
            if len(cluster) >= 2:
                # Spend two stored cluster slots on one alternate writer. Leave
                # non-cluster tactics and all other sampler indices in place.
                first, last = cluster[0], cluster[-1]
                balanced = dict(tactics[first], k2_candidate={"sched_mode": "balanced"})
                tactics = tuple(
                    balanced if index == first else record
                    for index, record in enumerate(tactics)
                    if index != last
                )
        else:
            first = tactics[0]
            # Pair the geometry-derived scorer with the band's existing samplers.
            balanced = dict(first, k2_candidate={"sched_mode": "balanced"})
            sampler = {name: first[name] for name in SAMPLER_FIELDS if name in first}

            def promoted(record):
                # Like uniform-weight promotion, each stored scorer kernel is also tried
                # on the balanced schedule, once, with the default offer's sampler.
                scorer = {
                    name: record[name] for name in SCORER_FIELDS if name in record
                }
                k2 = prefill_binding.balanced_scorer(scorer.get("k2_candidate", {}))
                return {**sampler, **scorer, "k2_candidate": k2}

            def promoted_direct(record):
                scorer = {
                    name: record[name] for name in SCORER_FIELDS if name in record
                }
                k2 = prefill_binding.balanced_direct_scorer(
                    scorer.get("k2_candidate", {})
                )
                return {**sampler, **scorer, "k2_candidate": k2}

            base_tactics = tactics
            tactics = append_variants(
                chain_product(tactics, fallback=(balanced,)), base_tactics, promoted
            )
            if base.num_heads == 8:
                tactics = append_variants(tactics, base_tactics, promoted_direct)
    return tactics, bind


def table_prefill_choices(
    arch, *, indices=None, sampler_identity=None, spec=None, **options
):
    max_num_banks = spec.max_num_banks if spec is not None else None
    tactics, bind = _prefill_table(arch, **options)
    if not tactics:
        return {}
    choices = {}
    for index in range(len(tactics)):
        if indices is not None and index not in indices:
            continue
        try:
            choice, cfg = bind(index)
            if not prefill_binding.fits_bank_limit(cfg, max_num_banks):
                continue
            sampler = choice.sampler
            if sampler_identity is not None:
                sampler = sampler_identity(sampler)
        except TacticRejected:
            # The first tactic that binds this shape serves it.
            continue
        # Sparse stage and launch fields can resolve to the same pair on this shape.
        identity = (
            cfg,
            choice.partitions,
            choice.raw_segments,
            choice.kv_per_work_item,
            sampler,
        )
        choices.setdefault(identity, (choice, (index, cfg)))
    if not choices and indices is None:
        # A layout cap can rule out every table entry. The wrapper has
        # already bound a compatible incumbent, so keep it without tuning.
        if (
            options.get("incumbent") is not None
            and spec is not None
            and (max_num_banks is not None or spec.max_candidates is not None)
        ):
            return {}
        raise TacticRejected("no shortlist tactic binds this prefill shape")
    return dict(choices.values())


def bind_prefill_offer(
    arch,
    tactic,
    *,
    heads,
    rows,
    keys,
    top_k,
    math_mode,
    capacity,
    pdl,
    max_partitions,
    qkv_dtype="fp8",
    num_sms=None,
    uniform_query_weight=False,
):
    """Bind an alternate against the prepared publication and selector ABI."""
    num_sms = num_sms or arch.num_sms
    if tactic.tile_q is None:
        tactic = replace(
            tactic,
            tile_q=prefill_binding.candidate_tile(
                heads, rows, num_sms, math_mode=math_mode, arch=arch.name, tactic=tactic
            ),
        )
    streams = tactic.epi_wg_kv or 1
    pooled = tactic.store_warpgroup is True
    split = prefill_binding.kv_parts(rows, tactic.tile_q, num_sms)
    if not pooled:
        split = (
            1
            if streams > 1 or tactic.cluster_q not in (None, 1)
            else min(split, max_partitions // 4)
        )
    plan = CandidatePlan(
        epi_wg_kv=streams,
        split_kv=split,
        publication="pooled" if pooled else "banked",
        query_columns=tactic.tile_q * heads if pooled else None,
        tactic=replace(tactic, epi_wg_kv=None),
    )
    if plan.partitions > max_partitions:
        raise TacticRejected(
            "prefill geometry exceeds the prepared selector partitions"
        )
    cfg = (
        pooled_prefill_config(
            plan, heads, 128, math_mode, pdl, uniform_query_weight=uniform_query_weight
        )
        if pooled
        else prefill_candidate_kernel(
            heads,
            rows,
            num_sms,
            capacity,
            math_mode,
            arch,
            split_kv=split,
            tactic=tactic,
            pdl=pdl,
            keys=keys,
            top_k=top_k,
            qkv_dtype=qkv_dtype,
            uniform_query_weight=uniform_query_weight,
        ).cfg
    )
    cfg.candidate_buffers(rows, capacity)
    unit = prefill_binding.work_item_length(cfg, rows, num_sms, arch.name, tactic)
    return replace(plan, kv_per_work_item=unit), cfg


def _validate_prefill_stage_pair(split_kv):
    """Keep publication within the selector's eight-header contract."""
    if split_kv not in (1, 2):
        raise TacticRejected("banked publication requires one or two logical splits")


def prefill_dispatch_config(
    heads,
    rows,
    keys,
    num_sms,
    capacity,
    math_mode,
    arch,
    top_k,
    *,
    max_partitions=None,
    pdl=True,
    offline=True,
    qkv_dtype="fp8",
    uniform_query_weight=False,
):
    """Resolve the offline public prefill plan and its candidate configuration."""
    split = prefill_binding.default_split(heads, rows, num_sms, math_mode, arch.name)
    plan = prefill_binding.default_plan(split, max_partitions or 4 * split)
    cfg = prefill_candidate_kernel(
        heads,
        rows,
        num_sms,
        capacity,
        math_mode,
        arch,
        split_kv=plan.split_kv,
        tactic=plan.tactic,
        pdl=pdl,
        keys=keys,
        top_k=top_k,
        qkv_dtype=qkv_dtype,
        prefer_eager=offline,
        uniform_query_weight=uniform_query_weight,
    ).cfg
    return cfg, replace(
        plan,
        kv_per_work_item=prefill_binding.work_item_length(
            cfg, rows, num_sms, arch.name, plan.tactic
        ),
    )


def prefill_candidate_kernel(
    heads,
    rows,
    num_sms,
    capacity,
    math_mode,
    arch,
    *,
    split_kv=1,
    tile_q=None,
    tactic=None,
    pdl=True,
    keys=None,
    top_k=None,
    qkv_dtype=None,
    prefer_eager=False,
    packed_kv_origin=False,
    uniform_query_weight=False,
):
    """Resolve the public banked prefill kernel without compiling or allocating."""
    from .attn_score_kernel import PrimsTSFP8MQASelectiveLogitsKernel

    m, sms = rows, num_sms
    tile = (
        prefill_binding.candidate_tile(
            heads,
            m,
            sms,
            math_mode=math_mode,
            arch=arch.name,
            tactic=tactic,
        )
        if tile_q is None
        else tile_q
    )
    streams = 1 if tactic is None or tactic.epi_wg_kv is None else tactic.epi_wg_kv
    tiling, tactic = prefill_binding.banked_tiling(
        heads, m, sms, math_mode, arch, tile, streams, tactic
    )
    if streams > 1:
        if split_kv != 1 or tactic.store_warpgroup is not False:
            raise TacticRejected(
                "direct KV streams require one physical split and no store warpgroup"
            )
        tiling = prefill_binding.stream_tiling(tiling, arch, tile, heads, streams)
    _validate_prefill_stage_pair(split_kv * streams)
    banks = 4 * split_kv * streams
    kernel = PrimsTSFP8MQASelectiveLogitsKernel(
        num_heads=heads,
        head_dim=128,
        phys_block_kv=0,
        num_sms=sms,
        capacity=capacity,
        split_kv=split_kv,
        num_count_segments=banks,
        count_segment_span=32,
        candidate_uses_causal_bounds=False,
        math_mode=math_mode,
        uniform_query_weight=uniform_query_weight,
        tiling=tiling,
        sched_mode="grid_stride",
        banked_candidates=True,
        arch=arch,
        pdl=pdl,
        tactic=tactic,
    )
    _validate_prefill_stage_pair(kernel.cfg.selector_kv_parts)
    cfg = kernel.cfg.with_store_depth(tactic)
    drain = prefill_binding.eager_drain(
        cfg,
        arch=arch,
        qkv_dtype=qkv_dtype,
        keys=keys,
        top_k=top_k,
        tactic=tactic,
        prefer_eager=prefer_eager,
    )
    if drain is not None:
        cfg = replace(cfg, **drain)
    if prefill_binding.paired_append(
        cfg,
        arch=arch,
        qkv_dtype=qkv_dtype,
        keys=keys,
        top_k=top_k,
        tactic=tactic,
        capacity=capacity,
    ):
        cfg = replace(cfg, skip_popc=True)
    if packed_kv_origin:
        cfg = replace(cfg, packed_kv_origin=True)
    return kernel if cfg is kernel.cfg else type(kernel).from_config(cfg, sms)


def pooled_prefill_config(
    plan, heads, head_dim, math_mode, pdl, *, uniform_query_weight=False
):
    """Resolve the pooled store layout independently of the banked default."""
    if plan.publication != "pooled" or plan.query_columns % heads:
        raise TacticRejected("pooled query columns must contain whole query rows")
    cfg = AttnScoreConfig(
        num_heads=heads,
        head_dim=head_dim,
        page_size=0,
        tile_q=plan.query_columns // heads,
        epi_wg_kv=plan.epi_wg_kv,
        banked_candidates=False,
        count_segment_span=128,
        split_kv=plan.split_kv,
        causal_bounds=False,
        math_mode=math_mode,
        uniform_query_weight=uniform_query_weight,
        pdl=pdl,
        **prefill_binding.pooled_options(plan, heads),
    )
    cfg = plan.tactic.apply_to_config(cfg).with_store_depth(plan.tactic)
    if cfg.num_count_segments != plan.raw_segments:
        raise TacticRejected(
            f"pooled layout derives {cfg.num_count_segments} count segments; "
            f"the plan's buffers hold {plan.raw_segments}"
        )
    return cfg
