# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tunable tactics of the PrimsTS attention-score kernels.

A tactic overrides pipeline depths, accumulator drains, work assignment and
publication topology. Direct KV streams own four banks each; the planner
matches the selector to that topology. ``None`` keeps the kernel's default.

The selective-logits wrapper builds the PrimsTS kernels with the tactic active
in the calling context (``use_tactic``). The compiled scorer is keyed by its
resolved configuration. A launch can supply a different work-item length.
"""

import contextlib
import contextvars
import dataclasses
import math
from typing import (
    TYPE_CHECKING,
    Iterator,
    Optional,
    Tuple,
    Union,
    get_args,
    get_type_hints,
)


from .attn_score_config import (
    AttnScoreConfig,
    KScaleLoadRole,
    SchedMode,
    StrEnum,
    TacticRejected,
    TmemLdWait,
    WorkloadKey,
    candidate_role_registers,
    validate_cluster_q,
    validate_relu_alu_mask,
)

# NOTE: Do NOT add global constants here.


def validate_max_partitions(value):
    """Four banks per selector split; None preserves the planned topology."""
    if value is not None and (type(value) is not int or value < 4 or value % 4):
        raise TacticRejected("max_partitions must be a positive multiple of four")
    return value


def _with_config_overrides(cls, *, config=AttnScoreConfig):
    """Add nullable overrides from the marked kernel configuration fields."""
    annotations = cls.__annotations__
    hints = get_type_hints(config)
    for configured in dataclasses.fields(config):
        metadata = dict(configured.metadata)
        if not metadata.pop("tactic_override", False):
            continue
        if configured.name in annotations:
            continue
        annotation = hints[configured.name]
        kinds = get_args(annotation) or (annotation,)
        types = tuple(
            str if isinstance(kind, type) and issubclass(kind, StrEnum) else kind
            for kind in kinds
        )
        annotations[configured.name] = Optional[Union[types]]
        setattr(
            cls,
            configured.name,
            dataclasses.field(default=None, repr=configured.repr, metadata=metadata),
        )

    # Serialize the fixed work unit immediately after its tunable counterpart.
    names = sorted(
        annotations,
        key=lambda name: (name.removeprefix("_fixed_"), name.startswith("_fixed_")),
    )
    cls.__annotations__ = {name: annotations[name] for name in names}
    return cls


if TYPE_CHECKING:
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tactics import (
        SamplerTactic,
    )


@dataclasses.dataclass(frozen=True)
@_with_config_overrides
class AttnScoreTactic:
    """Scheduling and publication overrides for one candidate kernel."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Private paged shard override; False keeps the resolved BALANCE layout.
    _auto_shards: Optional[bool] = dataclasses.field(
        default=None, metadata={"tunable": False, "wrapper": True}
    )
    # Private paged scheduling override; None uses capacity-bounded dispatch.
    _balanced_kv: Optional[bool] = dataclasses.field(
        default=None, metadata={"tunable": False, "wrapper": True}
    )
    # Private paged publication override; None uses pooled reservations.
    _global_pooled: Optional[bool] = dataclasses.field(
        default=None, metadata={"tunable": False, "wrapper": True}
    )
    # Private query-tile raster override; None uses the physical-L2 rule.
    _l2_raster: Optional[bool] = dataclasses.field(
        default=None, metadata={"tunable": False, "wrapper": True}
    )
    # Private prefill selector-bank ceiling; None uses the planner default.
    _max_partitions: Optional[int] = dataclasses.field(
        default=None, metadata={"tunable": False, "wrapper": True}
    )
    # KV keys per work item, resolved for the launch independently of the kernel.
    kv_per_work_item: Optional[int] = dataclasses.field(
        default=None, metadata={"launch": True}
    )
    # Total epilogue warpgroups, partitioned by epi_wg_kv and epi_wg_q.
    num_epi_wg: Optional[int] = None

    @classmethod
    def configurable_annotations(cls):
        """Field types for tools accepting resolved values and sparse overrides."""
        fields = {field.name: field for field in dataclasses.fields(AttnScoreConfig)}
        fields.update((field.name, field) for field in dataclasses.fields(cls))
        return {
            name: field.type
            for name, field in fields.items()
            if field.metadata.get("tunable", True)
        }

    def __post_init__(self):
        self._validate_optional_flags(
            "_auto_shards",
            "_balanced_kv",
            "_global_pooled",
            "_l2_raster",
        )
        validate_max_partitions(self._max_partitions)
        validate_relu_alu_mask(
            0 if self.relu_alu_count is None else self.relu_alu_count,
            0 if self.relu_alu_period is None else self.relu_alu_period,
            0 if self.relu_alu_slot_period is None else self.relu_alu_slot_period,
        )
        if self.cluster_q is not None:
            validate_cluster_q(self.cluster_q)
        self._validate_optional_flags("interleave_mma_scales", "pad_q_collectors")
        if self.stage_unroll is not None and (
            type(self.stage_unroll) is not int or self.stage_unroll <= 0
        ):
            raise TacticRejected("stage_unroll must be a positive integer")
        if self.kv_per_work_item is not None and (
            type(self.kv_per_work_item) is not int
            or not 0 < self.kv_per_work_item <= 0x7FFFFFFF
        ):
            raise TacticRejected("kv_per_work_item must be a positive Int32 key count")
        for name, enum in (
            ("k_scale_load_role", KScaleLoadRole),
            ("sched_mode", SchedMode),
            ("tmem_ld_wait", TmemLdWait),
        ):
            options = tuple(option.value for option in enum)
            value = getattr(self, name)
            if enum is SchedMode:
                SchedMode.reject_removed(value)
            if value is not None and value not in options:
                raise TacticRejected(
                    f"{name} must be one of {options} or None; got {value!r}"
                )
        for field in ("store_warps_kv", "store_warps_q"):
            value = getattr(self, field)
            if value is not None and (type(value) is not int or value < 1):
                raise TacticRejected(f"{field} must be a positive integer")
        self._validate_optional_flags(
            "warp_local_store",
            "skip_popc",
            "scale_before_kv_wait",
            "early_store_reservation",
            "precompute_store_bounds",
            "buffered_store",
            "split_qw_pipelines",
            "static_register_pool",
        )
        if self.mma_m is not None and self.mma_m != AttnScoreConfig.mma_m:
            raise TacticRejected("the scorer implements mma_m=128")
        self._validate_optional_flags("weight_in_smem")
        for name in (
            "math_registers",
            "num_epi_wg",
            "num_w_stages",
            "specialized_registers",
            "tile_q",
        ):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise TacticRejected(f"{name} must be a positive integer")
        if self.epi_wg_kv is not None:
            self.query_warpgroups()
        self._validate_optional_flags("publish_pipeline")
        if self.tmem_ld_width is not None and (
            type(self.tmem_ld_width) is not int
            or self.tmem_ld_width not in (16, 32, 64)
        ):
            raise TacticRejected("tmem_ld_width must be 16, 32 or 64")
        if self.tmem_ld_width == 64 and (
            self.store_warpgroup is True or self.query_interleaved is True
        ):
            raise TacticRejected(
                "x64 TMEM loads require a non-interleaved banked drain"
            )

    def _validate_optional_flags(self, *names):
        for name in names:
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                raise TacticRejected(f"{name} must be a boolean")

    def query_warpgroups(self, streams=None):
        """Resolve total epilogue groups into query slices per KV stream."""
        if self.num_epi_wg is None:
            return self.epi_wg_q
        streams = self.epi_wg_kv or streams or 1
        if self.num_epi_wg % streams:
            raise TacticRejected("num_epi_wg must divide evenly across KV streams")
        queries = self.num_epi_wg // streams
        if self.epi_wg_q is not None and self.epi_wg_q != queries:
            raise TacticRejected("num_epi_wg differs from epi_wg_kv * epi_wg_q")
        return queries

    def validate_tuning_fields(self):
        """Reject caller-interface overrides in a tuning shortlist."""
        overrides = sorted(
            name
            for name in AttnScoreConfig.ABI_FIELDS
            if getattr(self, name, None) is not None
        )
        if overrides:
            raise TacticRejected(
                f"a tuned tactic cannot override the caller ABI: {overrides}"
            )

    def kernel_override(self) -> Optional["AttnScoreTactic"]:
        """Keep wrapper controls from disabling the packaged compute plan."""
        private = {
            field.name: None
            for field in dataclasses.fields(self)
            if field.metadata.get("wrapper") or field.metadata.get("launch")
        }
        if not any(getattr(self, name) is not None for name in private):
            return self
        compute = dataclasses.replace(self, **private)
        return None if compute.key() == type(self)().key() else compute

    def key(self) -> Tuple:
        """Identity of the tactic offered to the runtime tuner."""

        def optional(name):
            value = getattr(self, name)
            return () if value is None else (name, value)

        # NOTE: must sort field names alphabetically.
        return (
            *optional("_auto_shards"),
            self._balanced_kv,
            self._global_pooled,
            self._l2_raster,
            self._max_partitions,
            self.buffered_store,
            *optional("cluster_q"),
            *optional("cta_shards"),
            *optional("ctas_per_sm"),
            self.early_store_reservation,
            self.epi_wg_kv,
            self.epi_wg_q,
            *optional("inline_balanced"),
            self.interleave_mma_scales,
            self.k_scale_load_role,
            *optional("kv_per_work_item"),
            *optional("math_registers"),
            self.mma_m,
            self.num_epi_wg,
            self.num_kv_stages,
            self.num_q_stages,
            self.num_scale_stages,
            self.num_umma_stages,
            self.num_w_stages,
            self.pad_q_collectors,
            self.precompute_store_bounds,
            self.publish_buffer_bytes,
            self.publish_pipeline,
            self.query_interleaved,
            *optional("raster_direct_publish"),
            *optional("raster_parts"),
            *optional("raster_q_streams"),
            *optional("raster_wide_tma"),
            *optional("relu_alu_count"),
            *optional("relu_alu_period"),
            *optional("relu_alu_slot_period"),
            self.scale_before_kv_wait,
            self.sched_mode,
            self.sched_reverse_q,
            self.skip_popc,
            *optional("specialized_registers"),
            self.split_qw_pipelines,
            self.stage_unroll,
            self.static_register_pool,
            self.store_warpgroup,
            *optional("store_warps_kv"),
            *optional("store_warps_q"),
            self.tile_kv,
            self.tile_q,
            self.tmem_ld_wait,
            self.tmem_ld_width,
            *optional("warp_local_store"),
            *optional("weight_in_smem"),
        )

    def apply_to_tiling(self, tiling):
        """``tiling`` with this tactic's stage and TMEM load-width overrides."""
        changes = {
            name: value
            for name in (
                "mma_m",
                "tile_q",
                "num_q_stages",
                "num_kv_stages",
                "num_umma_stages",
                "tmem_ld_wait",
                "tmem_ld_width",
            )
            if (value := getattr(self, name)) is not None
        }
        return dataclasses.replace(tiling, **changes) if changes else tiling

    def apply_to_config(self, cfg, *, allow_serial_accumulator=False):
        """Resolve execution and layout choices over the fixed caller contract.

        The candidate plan prepares producer and selector stages from this
        configuration; its layout validators reject incompatible choices.
        A tuned tactic keeps two
        accumulator slots; ``allow_serial_accumulator`` admits one for
        explicit experiments.
        """
        self.validate_tuning_fields()
        if cfg.banked_raster and (
            (
                self.skip_popc is not None
                and not (self.raster_direct_publish or cfg.raster_direct_publish)
            )
            or self.kv_per_work_item is not None
        ):
            raise TacticRejected(
                "banked raster does not use skip_popc or kv_per_work_item"
            )
        changes = {
            name: value
            for name in sorted(cfg.TACTIC_FIELDS)
            if (value := getattr(self, name, None)) is not None
        }
        if self.buffered_store is None and any(
            name in changes and changes[name] != getattr(cfg, name)
            for name in ("epi_wg_kv", "store_warpgroup", "publish_pipeline", "tile_q")
        ):
            changes["buffered_store"] = None
        queries = self.query_warpgroups(changes.get("epi_wg_kv", cfg.epi_wg_kv))
        if queries is not None:
            changes["epi_wg_q"] = queries
        streams = changes.get("epi_wg_kv", cfg.epi_wg_kv)
        if streams > 2:
            if "stage_unroll" not in changes:
                tile = changes.get("tile_kv", cfg.tile_kv)
                if tile <= 0 or tile % cfg.mma_m:
                    raise TacticRejected("tile_kv must contain whole MMA blocks")
                period_keys = math.lcm(tile, streams * cfg.mma_m)
                keys = cfg.stage_unroll * cfg.tile_kv
                changes["stage_unroll"] = (
                    (keys + period_keys - 1) // period_keys * period_keys // tile
                )
            if streams != cfg.epi_wg_kv:
                changes["weight_in_smem"] = None
        if "query_interleaved" in changes:
            changes["epi_ldtm_layout"] = None
            if self.query_interleaved:
                # This drain consumes lane-specific register weights.
                changes["weight_in_smem"] = False
        if (
            cfg.banked_raster
            and self.weight_in_smem is None
            and changes.get("relu_alu_count", cfg.relu_alu_count)
        ):
            # Re-derive the balanced weight placement for the ALU ReLU mask.
            changes["weight_in_smem"] = None

        def value(name):
            return changes.get(name, getattr(cfg, name))

        unroll_tokens = value("stage_unroll") * value("tile_kv")
        store = value("store_warpgroup")
        store = streams > 1 if store is None else store
        buffered = value("buffered_store")
        if buffered is None:
            buffered = (
                store
                and cfg.global_pooled
                and not value("publish_pipeline")
                and (streams == 1 or value("tile_q") == 1)
            )
        if not buffered or any(
            value(field) != getattr(cfg, field) for field in ("epi_wg_kv", "tile_q")
        ):
            changes.setdefault("store_warps_kv", None)
            changes.setdefault("store_warps_q", None)
        if not buffered:
            changes.setdefault("warp_local_store", False)
        if (
            store != cfg.has_store_wg
            or value("publish_pipeline") != cfg.publish_pipeline
            or any(
                value(axis) != getattr(cfg, axis) for axis in ("epi_wg_q", "epi_wg_kv")
            )
            or (store and streams > 1 and unroll_tokens != cfg.unroll_tokens)
            or (
                store
                and streams == 1
                and value("buffered_store") is False
                and any(
                    value(axis) != getattr(cfg, axis)
                    for axis in ("tile_q", "buffered_store", "tmem_ld_width")
                )
            )
        ):

            def register_budget(field, has_store, blocks):
                return candidate_role_registers(
                    WorkloadKey(
                        scorer="candidate",
                        num_heads=field("num_heads"),
                        head_dim=field("head_dim"),
                        tile_q=field("tile_q"),
                        epi_wg_kv=field("epi_wg_kv"),
                        epi_wg_q=field("epi_wg_q"),
                        split_kv=cfg.kv_splits,
                        num_count_segments=field("num_count_segments"),
                        count_segment_span=field("count_segment_span"),
                    ),
                    store_warpgroup=has_store,
                    buffered_store=field("buffered_store"),
                    tmem_ld_width=field("tmem_ld_width"),
                    blocks_per_epi_wg=blocks,
                )

            registers = register_budget(
                value, store, unroll_tokens // (streams * cfg.mma_m)
            )
            if store and unroll_tokens != cfg.unroll_tokens:
                previous = register_budget(
                    lambda name: getattr(cfg, name),
                    cfg.has_store_wg,
                    cfg.unroll_blocks_per_epi_wg,
                )
                current = (
                    cfg.math_registers,
                    cfg.store_registers,
                    cfg.specialized_registers,
                )
                if current != previous:
                    registers = current
            for name, budget in zip(
                ("math_registers", "store_registers", "specialized_registers"),
                registers,
                strict=True,
            ):
                changes.setdefault(name, budget)
        resolved = dataclasses.replace(cfg, **changes) if changes else cfg
        if (
            resolved.epi_wg_kv > 2
            and resolved.epi_wg_kv != cfg.epi_wg_kv
            and self.num_umma_stages is None
        ):
            resolved = dataclasses.replace(
                resolved, num_umma_stages=resolved.budgeted_umma_stages()
            )
        for name, memory in (("num_kv_stages", "SMEM"), ("num_umma_stages", "TMEM")):
            if (requested := getattr(self, name)) is not None and (
                getattr(resolved, name) != requested
            ):
                raise TacticRejected(f"{name} exceeds the {memory} budget")
        if self.tmem_ld_width == 64 and (
            resolved.has_store_wg or resolved.epi_qi or resolved.queries_per_epi_wg < 2
        ):
            # SASS: full fragments overlap cached weights in store and single-row drains.
            raise TacticRejected(
                "x64 TMEM loads require multiple query rows per banked slice"
            )
        if resolved.abi_key() != cfg.abi_key():
            raise TacticRejected("a tuned tactic must preserve the caller ABI")
        if not allow_serial_accumulator:
            resolved.require_accumulator_overlap()
        return resolved


@dataclasses.dataclass(frozen=True, kw_only=True)
class CandidatePlan:
    """Publication topology paired with an internal scheduling tactic."""

    # Independent epilogue streams; publication determines their partition count.
    epi_wg_kv: int = 1
    # Banked: per-epilogue-partition banks with separate cursors. Pooled: one store-WG
    # record per query row, with per-row raw segment cursors read natively by K3/K4.
    publication: str = "banked"
    # MMA query columns for a pooled store layout; None keeps banked resolution.
    query_columns: Optional[int] = None
    # Optional PrimsTS sampler paired with this publication plan.
    sampler: Optional["SamplerTactic"] = None
    # Physical KV slices, or "auto" for a banked raster with private piece cursors.
    split_kv: Union[int, str]
    # Resolved launch quantum for this execution and publication geometry.
    kv_per_work_item: Optional[int] = None
    # Scheduling overrides within this plan's publication contract.
    tactic: AttnScoreTactic

    def __post_init__(self):
        if self.tactic.epi_wg_kv is not None:
            raise TacticRejected("candidate stream topology belongs to the plan")
        if self.split_kv == "auto":
            if (
                self.publication != "banked"
                or self.query_columns is not None
                or self.epi_wg_kv != 1
                or self.tactic.sched_mode != "balanced"
            ):
                raise TacticRejected("automatic splits require a banked raster")
            return
        if type(self.split_kv) is not int or type(self.epi_wg_kv) is not int:
            raise TacticRejected("candidate splits and streams must be integers")
        if self.publication == "pooled":
            if (
                type(self.query_columns) is not int
                or not 8 <= self.query_columns <= 128
                or self.query_columns % 8
            ):
                raise TacticRejected(
                    "pooled query columns require multiples of eight from 8 to 128 "
                    "for the MMA and two-stage TMEM ring"
                )
            if (
                self.split_kv not in (1, 2)
                or self.epi_wg_kv not in (1, 2)
                or self.tactic.epi_wg_q not in (None, 1)
                or self.tactic.store_warpgroup not in (None, True)
                or self.tactic.query_interleaved not in (None, False)
                or self.tactic.stage_unroll
                not in ((None, 2, 4) if self.epi_wg_kv == 1 else (None, 2))
                or self.tactic.sched_mode not in (None, "clc", "grid_stride")
            ):
                raise TacticRejected(
                    "pooled candidate plans require a one- or two-stream store layout"
                )
        elif self.publication != "banked" or self.query_columns is not None:
            raise TacticRejected("candidate publication must be banked or pooled")
        elif (
            self.split_kv not in (1, 2)
            or self.epi_wg_kv not in (1, 2)
            or self.partitions not in (4, 8)
        ):
            raise TacticRejected(
                "candidate plan requires four or eight selector partitions"
            )

    @property
    def partitions(self):
        if self.split_kv == "auto":
            return 4 * AttnScoreConfig.raster_kv_parts()
        return (
            self.split_kv * self.epi_wg_kv * (4 if self.publication == "banked" else 1)
        )

    @property
    def raw_segments(self):
        return self.partitions if self.publication == "banked" else self.split_kv

    @property
    def selector_kv_parts(self):
        return self.partitions // 4 if self.publication == "banked" else self.epi_wg_kv

    def key(self):
        return (
            self.split_kv,
            self.epi_wg_kv,
            self.partitions,
            self.tactic.key(),
            self.kv_per_work_item,
            self.publication,
            self.query_columns,
            self.raw_segments,
            None if self.sampler is None else self.sampler.key(),
        )


_ACTIVE = contextvars.ContextVar(
    "prims_ts_attn_score_tactic", default=(None, None, False)
)


def active_tactic() -> Optional[AttnScoreTactic]:
    """Candidate overrides for the current whole-chain offer."""
    return _ACTIVE.get()[0]


def active_sampler_tactic() -> "SamplerTactic | None":
    """Sampler overrides for the current whole-chain offer."""
    return _ACTIVE.get()[1]


def uses_reference_sampler() -> bool:
    return _ACTIVE.get()[2]


@contextlib.contextmanager
def use_tactic(tactic=..., *, sampler=..., reference_sampler=...) -> Iterator[None]:
    """Scope one chain offer. Omitted fields inherit from the surrounding offer."""
    candidate, sampling, reference = _ACTIVE.get()
    if sampler is not ... and sampler is not None:
        from .sample.attn_score_tactics import SamplerTactic

        if not isinstance(sampler, SamplerTactic):
            raise TypeError("expected SamplerTactic or None")
        reference = False
    if sampler is not ...:
        sampling = sampler
    if reference_sampler is not ...:
        reference = reference_sampler
    if sampling is not None and reference:
        raise TacticRejected("an explicit sampler requires the PrimsTS provider")
    token = _ACTIVE.set((candidate if tactic is ... else tactic, sampling, reference))
    try:
        yield
    finally:
        _ACTIVE.reset(token)
