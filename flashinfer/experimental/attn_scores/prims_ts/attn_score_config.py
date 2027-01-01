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

"""Static configuration of the PrimsTS attention-score (selective logits) kernels."""

from dataclasses import MISSING, asdict, dataclass, field, fields, replace
from enum import Enum
from functools import cache
import hashlib
import json
import math
from typing import ClassVar, Mapping, NamedTuple, Optional, Sequence, Tuple, Union
import warnings

from cutlass import Float16, Float32, Int32, Int64, Uint32
from cutlass.cute.arch import WARPS_PER_WARPGROUP, WARP_SIZE, clz


# NOTE: Do NOT add global constants here.


class StrEnum(str, Enum):
    """String-valued options with Python 3.10-compatible formatting."""

    def __str__(self) -> str:
        return self.value

    def __format__(self, format_spec: str) -> str:
        return format(self.value, format_spec)


class MathMode(StrEnum):
    RELU_STRICT = "relu_strict"
    RELU_FAST = "relu_fast"
    NATIVE_FP16 = "native_fp16"


class KScaleLoadRole(StrEnum):
    MMA = "mma"
    LOAD = "load"


class EpiLdtmLayout(StrEnum):
    ROW = "32x32b"
    INTERLEAVED = "16x256b"


class SchedMode(StrEnum):
    GRID_STRIDE = "grid_stride"
    CLC = "clc"
    BALANCED = "balanced"

    @staticmethod
    def reject_removed(value):
        if value == "metadata":
            raise TacticRejected('sched_mode="metadata" was removed')


class TmemLdWait(StrEnum):
    CHUNK = "chunk"
    STAGE = "stage"
    EAGER = "eager"


@dataclass(frozen=True)
class AttnScoreArch:
    """Static capacities of one GPU architecture.

    Kernel builders and the request-tile selection read these instead of
    querying the device, so an AOT build of every config.json entry needs no
    GPU; a launch only requires the device to be of this arch.
    """

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Required CuTe target string; registry: sm_100f (SM10x), sm_103a (B300), sm_107a (Rubin).
    name: str
    # SMs per whole device; launches use the live prepared.num_sms count.
    num_sms: int
    # Registers per thread are allocated in multiples of this count.
    register_granularity: int
    # 32-bit registers in one SM's register file, shared by its resident CTAs.
    registers_per_sm: int
    # Per-CTA shared-memory budget in bytes.
    smem_capacity: int
    # Tensor-memory capacity per SM, in 32-bit columns.
    tmem_columns: int


# Build targets: sm_100f (SM10x family fallback), sm_103a (B300), sm_107a (Rubin).
# sm_107a uses a 232448-byte SMEM budget: the CuTe-DSL launch does not request
# oversized shared memory.
class AttnScoreArchitectures:
    """Build targets and their static hardware capacities."""

    targets = {
        "sm_100f": AttnScoreArch(
            name="sm_100f",
            num_sms=148,
            register_granularity=8,
            registers_per_sm=65536,
            smem_capacity=232448,
            tmem_columns=512,
        ),
        "sm_103a": AttnScoreArch(
            name="sm_103a",
            num_sms=148,
            register_granularity=8,
            registers_per_sm=65536,
            smem_capacity=232448,
            tmem_columns=512,
        ),
        "sm_107a": AttnScoreArch(
            name="sm_107a",
            num_sms=224,
            register_granularity=8,
            registers_per_sm=65536,
            smem_capacity=232448,  # TODO: SM107 can opt in for larger SMEM capacity
            tmem_columns=576,
        ),
    }
    # Builders given no arch use the family target's capacities.
    default = targets["sm_100f"]


def score_config_dict(config):
    """Serialize the score policy, keeping the existing weighted cache keys."""
    values = asdict(config)
    for name in ("sample_limit", "sample_rank_sigma"):
        if values.get(name) is None:
            values.pop(name, None)
    if values.get("uniform_query_weight") is False:
        del values["uniform_query_weight"]
    if values.get("rescale_q") is False:
        del values["rescale_q"]
    return values


def validate_cluster_q(size: int) -> None:
    if type(size) is not int or size not in (1, 2, 4, 8):
        raise TacticRejected("cluster_q must be 1, 2, 4 or 8")


def _tactic_field(default=MISSING, *, repr=True, tunable=True):
    """Declare a config field that also accepts a sparse tactic override."""
    metadata = {"tactic_override": True}
    if not tunable:
        metadata["tunable"] = False
    return field(default=default, repr=repr, metadata=metadata)


@dataclass(frozen=True, kw_only=True)
class AttnScoreConfig:
    """Compile-time topology of one PrimsTS attention-score specialization.

    ABI fields describe the caller-visible data and launch contract. Tactic
    fields select the kernel's execution and layout; candidate plans prepare
    matching producer and selector stages. Architecture fields set capacities.
    """

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.
    # Must group by ABI (ABI_FIELDS: caller-visible data and launch contract), tuned_tactic
    # (TACTIC_FIELDS: execution and layout choices tuning may change), and arch (fixed per
    # AttnScoreArch). Sort within each group; never move a field across groups.

    # ---------------------------------------------------------------------------
    # ABI
    # ---------------------------------------------------------------------------

    # Banked publication gives each math-warp cursor a private candidate bank and header;
    # pooled publication shares an arena and exposes raw count cursors to its selector.
    banked_candidates: bool = False
    # Per-row causal bounds read from the tile metadata. ABI.
    causal_bounds: bool
    # KV-lane writers per count segment (1, 32 or 128); None resolves to 128 for global pooled. ABI.
    count_segment_span: Optional[int] = None
    # One global candidate arena and reservation counter per row, across all KV splits.
    global_pooled: bool = False
    # Q/K head dim, in FP8 elements; 128 only. ABI.
    head_dim: int
    # "relu_strict": explicit FP32 ReLU; "relu_fast": x + abs(x) with scaled weights.
    # Both FP32 modes sum signed weighted head contributions.
    # "native_fp16": packed FP16 accumulation and head reduction. ABI.
    math_mode: MathMode
    # Request-local affine query metadata; None keeps the explicit row/request loads.
    next_n: Optional[int] = field(default=None, metadata={"tunable": False})
    # Indexer heads per query. ABI.
    num_heads: int
    # Rank-one contiguous KV bounds have monotone absolute starts across the packed pool.
    packed_kv_origin: bool = field(default=False, repr=False)
    # Keys per physical page: 32/64/128; 0 selects contiguous keys and FP32 scales. ABI.
    # A KV block reads mma_m // page_size pages when paged.
    page_size: int = 128
    # Enable programmatic dependent launch ordering.
    pdl: bool = False
    # Rescale the FP8 query stage before packed accumulation.
    rescale_q: bool = field(default=False, repr=False, metadata={"tunable": False})
    # Rank-two schedule includes an initialized active-tile sentinel at num_sms. ABI.
    schedule_has_sentinel: bool = False
    # Power-of-two splits 1..64 (banked: 1 or 2); "auto" requires sched_mode="balanced".
    # "auto" lets the balanced scheduler split live KV units across CTAs. Required ABI.
    split_kv: Union[int, str]
    # Accepted symbolic split policy; numeric splits retain their ABI validation.
    SPLIT_KV_OPTIONS: ClassVar[Tuple[str, ...]] = ("auto",)
    # Apply one runtime scalar head weight after the ReLU sum.
    uniform_query_weight: bool = field(default=False, repr=False)

    # ---------------------------------------------------------------------------
    # Tuned tactic
    # ---------------------------------------------------------------------------

    # Store-warpgroup-owned candidate buffers; None preserves the publication default.
    buffered_store: Optional[bool] = _tactic_field(None)
    # Math, store and specialized register budgets of a store-warp scorer.
    CANDIDATE_REGISTERS: ClassVar[Tuple[int, int, int]] = (168, 152, 24)
    # Next-item ring depth; fixed at 2, distinct from the single CLC claim-response slot.
    clc_stages: int = 2
    # CTAs per query cluster (1, 2, 4 or 8); >1 multicasts K across adjacent tiles.
    cluster_q: int = _tactic_field(1)
    # Static KV shards per query tile. Each shard launches one CTA.
    cta_shards: Optional[int] = _tactic_field(None)
    # Minimum K2 residency for sharded decode or direct banked prefill.
    ctas_per_sm: Optional[int] = _tactic_field(None)
    # Reserve before the final buffered copies; warp-private stores batch query groups.
    early_store_reservation: bool = _tactic_field(True)
    # "32x32b": row-wise drain; "16x256b": whole-query interleaved drain.
    # None chooses from query_interleaved; an explicit layout must match it.
    epi_ldtm_layout: Optional[EpiLdtmLayout] = None
    # Math warpgroups along KV; each owns every epi_wg_kv-th block and its scale ring.
    epi_wg_kv: int = _tactic_field()
    # Math warpgroups along Q; each owns tile_q // epi_wg_q queries.
    # See candidate_epi_wg for accumulator and publication ownership.
    epi_wg_q: int = _tactic_field()
    # Resolve the balanced partition in the load warp from live KV lengths.
    inline_balanced: bool = _tactic_field(False)
    # Interleave later scale TMAs with single-stream MMA; False for load ownership.
    interleave_mma_scales: bool = _tactic_field(False)
    # "mma" uses accumulator slots; "load" uses an independent scale ring.
    k_scale_load_role: KScaleLoadRole = _tactic_field(KScaleLoadRole.MMA)
    # Math-warpgroup register budget per thread; None keeps the launch budget.
    math_registers: Optional[int] = _tactic_field()
    # Largest paged decode work unit, in keys, that a request may run.
    MAX_PAGED_WORK_UNIT: ClassVar[int] = 8192
    # Keys per KV compute block; fixed at 128 for TMA, UMMA and scale tiles.
    mma_m: int = _tactic_field(128)
    # Full tile_kv stages in the shared KV ring, bounded by shared memory.
    num_kv_stages: int = _tactic_field()
    # Query shared-memory ring depth, in query tiles within smem_capacity.
    num_q_stages: int = _tactic_field()
    # Load-role scale stages per stream; None rounds 4 up to whole banks.
    num_scale_stages: Optional[int] = _tactic_field(None)
    # Store warps per CTA; query r belongs to warp r % num_store_warps. Fixed at 4.
    num_store_warps: int = 4
    # TMEM stages per stream. Single-chunk drains can overlap multiple store groups.
    num_umma_stages: int = _tactic_field()
    # Weight ring depth in query tiles; None follows num_q_stages, including overrides.
    num_w_stages: Optional[int] = _tactic_field(None)
    # Opt in to banked Q-collector reuse and pad MMA N when the rings fit.
    pad_q_collectors: bool = _tactic_field(False)
    # Maximum bytes in one paged publication staging half.
    PAGED_PUBLISH_STAGE_BYTES: ClassVar[int] = 16 * 1024
    # Prepare buffered-store key bounds before waiting for the score plane.
    precompute_store_bounds: Optional[bool] = _tactic_field(None)
    # Bytes per row buffer half; buffered_store widens it to fit one score chunk.
    publish_buffer_bytes: int = _tactic_field(1024)
    # Async smem_out stages consumed by query-group global publication warps.
    publish_pipeline: bool = _tactic_field(False)
    # Explicit layout and scheduling choices; None resolves the workload tactic.
    query_interleaved: Optional[bool] = _tactic_field(None)
    # Publish banked-raster scores directly from registers without shared-memory transpose.
    raster_direct_publish: bool = _tactic_field(False)
    # Override maximum raster pieces per query tile (None uses the default 4).
    raster_parts: Optional[int] = _tactic_field(None)
    # Independently committed query streams of the balanced raster layout: 2 slices each UMMA
    # per epilogue warpgroup; 1 issues one UMMA over the whole query tile.
    raster_q_streams: int = _tactic_field(2)
    # Load full 128-key raster blocks in one TMA instead of four 32-key stripes.
    raster_wide_tma: bool = _tactic_field(False)
    # Leading heads in each period that use the ALU ReLU.
    relu_alu_count: int = _tactic_field(0)
    # Head period of the ALU ReLU mask; zero disables it.
    relu_alu_period: int = _tactic_field(0)
    # Apply the ALU mask to the first KV block of each per-stream period.
    relu_alu_slot_period: int = _tactic_field(0)
    # Acquire the accumulator before the KV wait for MMA-owned scales; False for load.
    scale_before_kv_wait: bool = _tactic_field(True)
    # "grid_stride": static stride; "clc": hardware claims;
    # "balanced": device-balanced KV units; None selects the layout default.
    sched_mode: Optional[SchedMode] = _tactic_field(None)
    # Q-descending unit order for grid_stride / clc (None: yes). Not a
    # choice for balanced scheduling, whose ranges the device balances.
    sched_reverse_q: Optional[bool] = _tactic_field(None)
    # Skip ballot population counts for empty and full candidate append masks.
    skip_popc: bool = _tactic_field(False)
    # Load/MMA-warp register budget per thread; None keeps the launch budget.
    specialized_registers: Optional[int] = _tactic_field()
    # Give query weights independent full and empty pipeline barriers.
    split_qw_pipelines: bool = _tactic_field(False)
    # Pipeline stages in one statically scheduled loop iteration.
    stage_unroll: int | None = _tactic_field(None)
    # Use one static CTA register pool when all active role ceilings fit simultaneously.
    static_register_pool: bool = _tactic_field(True)
    # Store-warpgroup register budget per thread; None keeps the launch budget.
    store_registers: Optional[int]
    # Separate score-plane consumer; None preserves the existing stream layout.
    store_warpgroup: Optional[bool] = _tactic_field(None)
    # Store warps along the KV and query axes of a buffered score stage.
    store_warps_kv: Optional[int] = _tactic_field(None)
    # Store warps along the query axis of one buffered score stage.
    store_warps_q: Optional[int] = _tactic_field(None)
    # Use task-local KV ranges; None resolves the workload tactic.
    task_range_local: Optional[bool] = None
    # KV tokens per pipeline stage; each stream consumes whole mma_m slices.
    tile_kv: int = _tactic_field(128)
    # Logical query rows per CTA tile; their head columns are padded to the MMA N extent.
    # Set by the request-tile selection.
    tile_q: int = _tactic_field()
    # "chunk" (default): wait after each TMEM load chunk; "stage": wait at stage release;
    # "eager": load the whole stage, wait and release it, then reduce from registers.
    tmem_ld_wait: TmemLdWait = _tactic_field(TmemLdWait.CHUNK)
    # Maximum FP32 columns per 32x32b TMEM load; a partial final chunk may use x16.
    tmem_ld_width: int = _tactic_field(32)
    # Give each publishing warp a private staging slice and flush.
    warp_local_store: bool = _tactic_field(False)
    # Keep query weights in shared memory; None resolves the workload tactic.
    weight_in_smem: Optional[bool] = _tactic_field(None)

    # ---------------------------------------------------------------------------
    # Architecture
    # ---------------------------------------------------------------------------

    # Shared memory one CTA may use, in bytes (the task manager's SMEM
    # budget). Fixed per arch (AttnScoreArch.smem_capacity).
    smem_capacity: int = AttnScoreArchitectures.default.smem_capacity
    # Tensor memory per SM, in 32-bit columns (the task manager's TMEM
    # budget). Fixed per arch (AttnScoreArch.tmem_columns).
    tmem_columns: int = AttnScoreArchitectures.default.tmem_columns

    # Caller-visible data and launch contract.
    ABI_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "banked_candidates",
            "causal_bounds",
            "count_segment_span",
            "global_pooled",
            "head_dim",
            "math_mode",
            "num_heads",
            "packed_kv_origin",
            "page_size",
            "next_n",
            "pdl",
            "rescale_q",
            "schedule_has_sentinel",
            "split_kv",
            "uniform_query_weight",
        }
    )
    # Execution and layout choices resolved before preparing the stages.
    TACTIC_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "mma_m",
            "buffered_store",
            "clc_stages",
            "cluster_q",
            "cta_shards",
            "ctas_per_sm",
            "early_store_reservation",
            "epi_ldtm_layout",
            "epi_wg_kv",
            "epi_wg_q",
            "inline_balanced",
            "k_scale_load_role",
            "interleave_mma_scales",
            "math_registers",
            "num_kv_stages",
            "num_q_stages",
            "num_scale_stages",
            "num_store_warps",
            "num_umma_stages",
            "num_w_stages",
            "pad_q_collectors",
            "precompute_store_bounds",
            "publish_buffer_bytes",
            "publish_pipeline",
            "query_interleaved",
            "raster_direct_publish",
            "raster_parts",
            "raster_q_streams",
            "raster_wide_tma",
            "relu_alu_count",
            "relu_alu_period",
            "relu_alu_slot_period",
            "scale_before_kv_wait",
            "sched_mode",
            "sched_reverse_q",
            "skip_popc",
            "specialized_registers",
            "split_qw_pipelines",
            "stage_unroll",
            "static_register_pool",
            "store_registers",
            "store_warpgroup",
            "store_warps_kv",
            "store_warps_q",
            "task_range_local",
            "tile_kv",
            "tile_q",
            "tmem_ld_wait",
            "tmem_ld_width",
            "warp_local_store",
            "weight_in_smem",
        }
    )
    # Target capacities, independent of the caller interface.
    ARCH_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "smem_capacity",
            "tmem_columns",
        }
    )

    def abi_key(self) -> Tuple:
        """Caller-visible data and launch contract, independent of the tactic.

        The count-segment width of the counts buffer is derived, partly from
        tactic fields, and is part of that contract.
        """
        return (
            *(
                getattr(self, name)
                for name in sorted(self.ABI_FIELDS)
                if (name != "packed_kv_origin" or self.packed_kv_origin)
                and (name != "rescale_q" or self.rescale_q)
            ),
            self.num_count_segments,
        )

    def with_inline_store(self, requested):
        """Tune the inline slot after binding, leaving its regular twin alone."""
        changes = {}
        # SASS: private slices remove repeated store-group BAR.SYNCs.
        # With one row they expand the store tail for just one counter.
        if (
            self.tile_q > 1
            and not self.warp_local_store
            and requested.get("warp_local_store") is None
        ):
            changes["warp_local_store"] = True
        if (
            self.store_q_groups == 1
            and self.kv_banks < self.stage_unroll < self.num_kv_stages
            and requested.get("num_kv_stages") is None
        ):
            # SASS: fitting the KV ring to the unroll removes rotating-bank
            # USELs and reduces shared memory while the sampler is resident.
            changes["num_kv_stages"] = self.stage_unroll
        return replace(self, **changes) if changes else self

    def fp16_twin(self, *, unit_scale: bool):
        """Keep one packed drain for each eligible FP32 geometry."""
        inline_store = unit_scale and self.inline_balanced and self.buffered_store
        return replace(
            self,
            math_mode="native_fp16",
            rescale_q=not unit_scale,
            query_interleaved=False,
            tmem_ld_wait="stage",
            tmem_ld_width=64
            if self.banked_raster and unit_scale
            else self.tmem_ld_width,
            weight_in_smem=self.banked_raster,
            relu_alu_count=0,
            relu_alu_period=0,
            relu_alu_slot_period=0,
            split_qw_pipelines=self.split_qw_pipelines and unit_scale,
            num_w_stages=self.num_w_stages if unit_scale else None,
            # SASS: private slices avoid the store-group BAR.SYNCs after K1.
            warp_local_store=self.warp_local_store or inline_store,
        )

    @property
    def acc_dtype(self):
        return Float16 if self.math_mode == "native_fp16" else Float32

    @property
    def unit_scale(self) -> bool:
        return self.math_mode == "native_fp16" and not self.rescale_q

    def cache_fields(self) -> dict:
        """Serialize the cache key, omitting the default packed-window specialization.

        Explicit head weights also keep their existing key without ``uniform_query_weight``.
        """
        config = score_config_dict(self)
        if not self.packed_kv_origin:
            del config["packed_kv_origin"]
        if self.cluster_q == 1:
            del config["cluster_q"]
        return config

    @staticmethod
    def resolve_count_layout(
        global_pooled: bool,
        count_segment_span: Optional[int],
        num_count_segments: Optional[int],
    ) -> Tuple[int, int]:
        """Resolve a caller's candidate output layout before choosing its topology.

        The kernel builder starts from the caller's counts buffer; the config
        then derives the same count from the topology it chose.
        """
        span = AttnScoreConfig.resolve_count_span(global_pooled, count_segment_span)
        if global_pooled:
            if num_count_segments is not None and num_count_segments != 1:
                raise TacticRejected(
                    f"global_pooled requires num_count_segments=1; got {num_count_segments!r}"
                )
            return span, 1
        if num_count_segments is None:
            raise TacticRejected("segmented publication requires num_count_segments")
        return span, num_count_segments

    @staticmethod
    def resolve_count_span(
        global_pooled: bool, count_segment_span: Optional[int]
    ) -> int:
        """KV-lane writers per count segment; global pooled fixes one 128-lane cursor."""
        if global_pooled:
            if count_segment_span is not None and (
                type(count_segment_span) is not int
                or count_segment_span != 4 * WARP_SIZE
            ):
                raise TacticRejected(
                    f"global_pooled requires count_segment_span={4 * WARP_SIZE}; "
                    f"got {count_segment_span!r}"
                )
            return 4 * WARP_SIZE
        if count_segment_span is None:
            raise TacticRejected("segmented publication requires count_segment_span")
        return count_segment_span

    @staticmethod
    def store_warpgroup_defaults(requested: Mapping[str, object]) -> dict:
        """ABI fields an explicit store-warpgroup request implies.

        Store warps publish pooled rows, one cursor per row and split:
        banked_candidates=False and count_segment_span=128 unless ``requested``
        names them. Returns {} without store_warpgroup=True.
        """
        if requested.get("store_warpgroup") is not True:
            return {}
        defaults = dict(banked_candidates=False, count_segment_span=4 * WARP_SIZE)
        return {
            name: value
            for name, value in defaults.items()
            if requested.get(name) is None
        }

    def __post_init__(self):
        if type(self.uniform_query_weight) is not bool:
            raise TacticRejected("uniform_query_weight must be bool")
        if self.next_n is not None:
            if type(self.next_n) is not int or self.next_n < 1:
                raise TacticRejected("next_n must be a positive integer")
            if self.contiguous_kv or self.causal_bounds:
                raise TacticRejected("next_n requires noncausal paged metadata")
        object.__setattr__(
            self,
            "count_segment_span",
            self.resolve_count_span(self.global_pooled, self.count_segment_span),
        )
        for name, enum, optional in (
            ("math_mode", MathMode, False),
            ("k_scale_load_role", KScaleLoadRole, False),
            ("epi_ldtm_layout", EpiLdtmLayout, True),
            ("sched_mode", SchedMode, True),
            ("tmem_ld_wait", TmemLdWait, False),
        ):
            value = getattr(self, name)
            if enum is SchedMode:
                SchedMode.reject_removed(value)
            if optional and value is None:
                continue
            try:
                object.__setattr__(self, name, enum(value))
            except (TypeError, ValueError):
                options = tuple(option.value for option in enum)
                suffix = " or None" if optional else ""
                raise TacticRejected(
                    f"{name} must be one of {options}{suffix}; got {value!r}"
                ) from None
        if (
            isinstance(self.split_kv, str)
            and self.split_kv not in self.SPLIT_KV_OPTIONS
        ):
            raise TacticRejected(
                "split_kv must be a power-of-two integer or one of "
                f"{self.SPLIT_KV_OPTIONS}; got {self.split_kv!r}"
            )
        validate_cluster_q(self.cluster_q)
        if type(self.interleave_mma_scales) is not bool:
            raise TacticRejected("interleave_mma_scales must be boolean")
        if type(self.skip_popc) is not bool:
            raise TacticRejected("skip_popc must be boolean")
        if type(self.scale_before_kv_wait) is not bool:
            raise TacticRejected("scale_before_kv_wait must be boolean")
        if self.uses_separate_scale_pipeline:
            # MMA issue ordering does not apply to the independent scale pipeline.
            object.__setattr__(self, "interleave_mma_scales", False)
            object.__setattr__(self, "scale_before_kv_wait", False)
        if type(self.pad_q_collectors) is not bool:
            raise TacticRejected("pad_q_collectors must be boolean")
        if self.num_scale_stages is not None:
            if not self.uses_separate_scale_pipeline:
                raise TacticRejected(
                    "num_scale_stages requires k_scale_load_role='load'"
                )
            if type(self.num_scale_stages) is not int or self.num_scale_stages < 1:
                raise TacticRejected("num_scale_stages must be a positive integer")
        if type(self.split_qw_pipelines) is not bool:
            raise TacticRejected("split_qw_pipelines must be boolean")
        if self.num_w_stages is not None and not self.split_qw_pipelines:
            raise TacticRejected("num_w_stages requires split_qw_pipelines=True")
        if type(self.static_register_pool) is not bool:
            raise TacticRejected("static_register_pool must be a boolean")
        if self.num_w_stages is not None and (
            type(self.num_w_stages) is not int or self.num_w_stages < 1
        ):
            raise TacticRejected("num_w_stages must be a positive integer")
        if type(self.num_umma_stages) is not int or self.num_umma_stages < 1:
            raise TacticRejected("num_umma_stages must be a positive integer")
        if self.sched_mode == "balanced" and self.split_kv != "auto":
            raise TacticRejected(
                "split_kv is automatic under balanced scheduling; do not set it"
            )
        if self.split_kv == "auto" and self.sched_mode != "balanced":
            raise TacticRejected("split_kv='auto' requires sched_mode='balanced'")
        if type(self.inline_balanced) is not bool:
            raise TacticRejected("inline_balanced must be boolean")
        if self.inline_balanced and (self.next_n is None or self.sched != "balanced"):
            raise TacticRejected("inline_balanced requires balanced request tiles")
        if self.buffered_store is None:
            object.__setattr__(
                self,
                "buffered_store",
                self.has_store_wg
                and (self.epi_wg_kv == 1 or (self.epi_wg_kv > 1 and self.tile_q == 1))
                and self.global_pooled
                and not self.publish_pipeline,
            )
        elif type(self.buffered_store) is not bool:
            raise TacticRejected("buffered_store must be boolean or None")
        if self.precompute_store_bounds is None:
            # Only buffered stores use the split validity/threshold ballot.
            object.__setattr__(self, "precompute_store_bounds", not self.buffered_store)
        elif type(self.precompute_store_bounds) is not bool:
            raise TacticRejected("precompute_store_bounds must be boolean or None")
        if type(self.early_store_reservation) is not bool:
            raise TacticRejected("early_store_reservation must be boolean")
        if self.buffered_store and self.publish_pipeline:
            raise TacticRejected("buffered_store is incompatible with publish_pipeline")
        if self.buffered_store and not self.has_store_wg:
            raise TacticRejected("buffered_store requires store_warpgroup")
        if self.buffered_store and not self.global_pooled:
            raise TacticRejected("buffered_store requires global_pooled")
        if type(self.publish_pipeline) is not bool or (
            self.publish_pipeline and not self.global_pooled
        ):
            raise TacticRejected("publish_pipeline requires global_pooled")
        if self.global_pooled and not self.has_store_wg and not self.publish_pipeline:
            raise TacticRejected(
                "global_pooled requires store_warpgroup or publish_pipeline"
            )
        if self.has_store_wg and self.epi_wg_kv == 1 and self.publish_pipeline:
            raise TacticRejected(
                "single-stream store publication owns its record buffers"
            )
        if self.publish_pipeline and self.causal_bounds:
            raise TacticRejected("pipelined publication does not support causal bounds")
        if type(self.schedule_has_sentinel) is not bool:
            raise TacticRejected("schedule_has_sentinel must be boolean")
        if self.global_pooled and self.has_store_wg and not self.schedule_has_sentinel:
            raise TacticRejected(
                "global pooled store warpgroup requires an initialized schedule sentinel"
            )
        if self.global_pooled and (
            type(self.publish_buffer_bytes) is not int
            or self.publish_buffer_bytes < 256
            or self.publish_buffer_bytes % 256
        ):
            raise TacticRejected(
                "global publication staging requires multiples of 256 bytes per half"
            )
        if self.banked_candidates and self.global_pooled:
            raise TacticRejected(
                "banked_candidates and global_pooled are mutually exclusive"
            )
        if self.raster_q_streams not in (1, 2):
            raise TacticRejected("raster_q_streams must be 1 or 2")
        if type(self.raster_direct_publish) is not bool:
            raise TacticRejected("raster_direct_publish must be boolean")
        if type(self.raster_wide_tma) is not bool:
            raise TacticRejected("raster_wide_tma must be boolean")
        if self.raster_parts is not None and (
            type(self.raster_parts) is not int or self.raster_parts not in (2, 4)
        ):
            raise TacticRejected("raster_parts must be None or in (2, 4)")
        if self.rescale_q and self.math_mode != "native_fp16":
            raise TacticRejected("query rescaling requires native_fp16")
        if self.math_mode == "native_fp16" and (
            self.epi_qi
            or self.tmem_ld_wait != "stage"
            or self.relu_alu_count
            or (self.rescale_q and self.split_qw_pipelines)
            or (
                not self.rescale_q
                and not (self.uniform_query_weight and self.num_heads == 4)
            )
        ):
            raise TacticRejected(
                "packed accumulation needs a row-major stage drain and a joint load for scaled queries"
            )
        if self.banked_raster:
            # Limits of the balanced scorer itself: two Q streams of two math
            # warpgroups, each warp draining 32 lanes of an M128 block and
            # publishing quads of its query rows. Tiles, UMMA stages, unroll,
            # TMEM loads and weight placement are checked with every layout below.
            allowed_queries = (
                (1, 2, 4, 8, WARP_SIZE // 2, WARP_SIZE)
                if self.raster_direct_publish
                else (4, 8, WARP_SIZE // 2, WARP_SIZE)
            )
            collector_ok = not self.pad_q_collectors or (
                self.raster_direct_publish and self.epi_stream_q == 1
            )
            if not (
                self.contiguous_kv
                and self.next_n is None
                and self.schedule_has_sentinel
                and not self.inline_balanced
                and not self.packed_kv_origin
                and self.mma_m == 128
                and self.queries_per_epi_wg in allowed_queries
                and (self.queries_per_epi_wg * self.num_heads) % 16 == 0
                and (self.epi_wg_q, self.epi_wg_kv) == (4, 1)
                and not self.epi_qi
                and collector_ok
                and not self.has_store_wg
                and not self.publish_pipeline
                and self.math_mode in ("relu_fast", "native_fp16")
                and self.k_scale_load_role == "mma"
                and not self.interleave_mma_scales
                and self.cta_shards is None
                and not self.split_qw_pipelines
            ):
                raise TacticRejected(
                    "balanced banked publication requires the two-stream prefill layout"
                )
            if self.paired_raster:
                if self.queries_per_epi_wg != WARP_SIZE:
                    raise TacticRejected(
                        "packed FP16 raster requires 32 queries per math warpgroup"
                    )
                if self.epi_stream_q < 2:
                    raise TacticRejected(
                        "packed FP16 raster requires two Q streams (raster_q_streams=2)"
                    )
        if self.banked_candidates:
            # Each static split or raster piece owns four warp cursors.
            for invalid, reason in (
                (
                    self.has_store_wg,
                    "a store warpgroup publishes pooled rows, not per-math-warp "
                    "banks; set banked_candidates=false or store_warpgroup=false",
                ),
                (
                    self.kv_splits not in (1, 2),
                    f"split_kv={self.split_kv} exceeds the two KV splits a bank "
                    "header holds",
                ),
                (
                    self.selector_kv_parts > 2 and not self.banked_raster,
                    f"split_kv={self.kv_splits} x epi_wg_kv={self.epi_wg_kv} KV "
                    "parts exceed the two a bank header holds",
                ),
                (
                    self.count_segment_span != WARP_SIZE,
                    f"count_segment_span={self.count_segment_span}; each math warp "
                    f"owns one {WARP_SIZE}-lane cursor (count_segment_span={WARP_SIZE})",
                ),
                (
                    self.causal_bounds,
                    "causal_bounds=true is unsupported; set causal_bounds=false",
                ),
                (
                    self.sched not in ("grid_stride", "clc", "balanced"),
                    f"sched_mode={self.sched} splits rows across CTAs; banks need "
                    "whole splits (grid_stride or clc)",
                ),
            ):
                if invalid:
                    raise TacticRejected(f"banked_candidates=true: {reason}")
        if self.store_warps_kv is not None or self.store_warps_q is not None:
            self._validate_store_warp_layout()
        if self.buffered_store:
            object.__setattr__(
                self,
                "publish_buffer_bytes",
                max(
                    self.publish_buffer_bytes,
                    self.mma_m * self.resolved_store_warps_kv * 8,
                ),
            )
        if type(self.warp_local_store) is not bool:
            raise TacticRejected("warp_local_store must be boolean")
        if self.warp_local_store and not self.buffered_store:
            raise TacticRejected("warp_local_store requires buffered_store")
        _ = self.count_partitions
        interleave = self.query_interleaved
        if interleave is None:
            interleave = False
            object.__setattr__(self, "query_interleaved", interleave)
        if interleave and not self.has_store_wg:
            raise TacticRejected("query-interleaved drain requires a store warpgroup")
        drain_layout = EpiLdtmLayout.INTERLEAVED if interleave else EpiLdtmLayout.ROW
        if self.epi_ldtm_layout is None:
            object.__setattr__(self, "epi_ldtm_layout", drain_layout)
        elif self.epi_ldtm_layout != drain_layout:
            raise TacticRejected(
                f"TMEM drain requires epi_ldtm_layout={drain_layout.value!r}; "
                f"got {self.epi_ldtm_layout.value!r}"
            )
        if self.weight_in_smem is None:
            object.__setattr__(
                self,
                "weight_in_smem",
                # The ALU ReLU mask reads weights from registers.
                (
                    self.banked_raster
                    and (not self.raster_direct_publish or self.cols_per_epi_wg > 64)
                    and not self.relu_alu_count
                )
                or bool(
                    not interleave
                    and self.epi_wg_kv > 2
                    and self.has_store_wg
                    and self.math_registers is not None
                    and self.cols_per_epi_wg + self.tmem_chunk_cols(0)
                    > self.math_registers
                ),
            )
        validate_relu_alu_mask(
            self.relu_alu_count,
            self.relu_alu_period,
            self.relu_alu_slot_period,
            heads=self.num_heads,
        )
        if self.relu_alu_count and (
            self.math_mode != "relu_fast" or self.weight_in_smem
        ):
            raise TacticRejected(
                "the ALU ReLU mask needs relu_fast with register weights"
            )
        if self.banked_candidates and self.epi_wg_kv > 1 and self.weight_in_smem:
            raise TacticRejected("direct KV streams require register weights")
        if (
            self.tmem_ld_wait == "eager"
            and self.weight_in_smem
            and self.epi_wg_q > 1
            and not self.has_store_wg
            and self.queries_per_epi_wg == 1
            and self.math_mode == "relu_strict"
        ):
            raise TacticRejected(
                "the strict single-row drain reads its halving flag from register weights"
            )
        if self.task_range_local is None:
            object.__setattr__(
                self,
                "task_range_local",
                False,
            )
        if self.num_epi_wg not in (1, 2, 4) or self.epi_wg_kv not in (1, 2, 4):
            raise TacticRejected("epi_wg_kv and num_epi_wg must be 1, 2 or 4")
        if self.epi_wg_kv > 2 and not (
            self.global_pooled
            and self.buffered_store
            and self.has_store_wg
            and self.tile_q == 1
            and self.epi_wg_q == 1
        ):
            raise TacticRejected(
                "four KV streams require one-row buffered global pooled store publication"
            )
        if self.tile_q % self.epi_wg_q:
            raise TacticRejected("epi_wg_q must divide tile_q")
        if (
            self.epi_wg_kv == 1
            and self.kv_splits > 1
            and self.sched != "clc"
            and not self.banked_candidates
            and not self.has_store_wg
        ):
            raise TacticRejected(
                "split query-group publication requires CLC work ownership"
            )
        if type(self.tmem_ld_width) is not int or self.tmem_ld_width not in (
            16,
            32,
            64,
        ):
            raise TacticRejected("tmem_ld_width must be 16, 32 or 64 FP32 columns")
        if self.tmem_ld_wait == "eager" and self.eager_fragment_values > 128:
            raise TacticRejected(
                f"eager TMEM drain holds {self.eager_fragment_values} FP32 values "
                "per thread; at most 128 fit the register budget"
            )
        if (
            not self.epi_qi
            and not self.smem_weights
            and self.epi_wg_q == 1
            and not self.has_store_wg
            and self.math_registers is not None
        ):
            # Reserve reduction sums and publication state beside the fragment.
            while self.tmem_ld_width > 16:
                width = self.tmem_ld_width
                reduction_publication_registers = 32
                if self.cols_per_epi_wg > width:
                    reduction_publication_registers = {
                        "native_fp16": 16,
                        "relu_fast": 16,
                        "relu_strict": 32,
                    }[self.math_mode]
                live_registers = (
                    self.cols_per_epi_wg
                    + self.tmem_chunk_cols(0)
                    + reduction_publication_registers
                )
                if live_registers <= self.math_registers:
                    break
                object.__setattr__(self, "tmem_ld_width", width // 2)
        if self.num_heads % 4:
            raise TacticRejected(
                "TMEM head reduction requires complete four-head groups"
            )
        if self.instruction_n > 256:
            raise TacticRejected("MMA N exceeds 256 columns")
        # A 16x256b load gives each lane eight columns. Whole queries keep
        # the head reduction in-lane, with four-column head chains.
        if self.query_interleaved:
            if self.num_heads < 4 or 8 % self.num_heads:
                raise TacticRejected(
                    "query-interleaved drain needs whole four-head groups "
                    "dividing eight columns per lane"
                )
            query_rows_per_group = 32 // self.num_heads
            if (
                self.queries_per_epi_wg < query_rows_per_group
                or self.queries_per_epi_wg % query_rows_per_group
            ):
                raise TacticRejected(
                    "query-interleaved drain needs whole 32-column query groups"
                )
        if self.tile_kv <= 0 or self.tile_kv % self.mma_m:
            raise TacticRejected("tile_kv must contain whole MMA blocks")
        if self.packed_kv_origin and (
            not self.contiguous_kv
            or self.causal_bounds
            or self.sched not in ("grid_stride", "clc")
            or self.tile_kv % 4
        ):
            raise TacticRejected(
                "packed KV origin requires contiguous window bounds and aligned KV stages"
            )
        if max(self.blocks_per_unit, self.epi_wg_kv) % min(
            self.blocks_per_unit, self.epi_wg_kv
        ):
            raise TacticRejected(
                "pipeline slices and KV streams must divide one another"
            )
        if self.stage_unroll is None:
            object.__setattr__(self, "stage_unroll", self.stream_stage_stride)
        if (
            type(self.stage_unroll) is not int
            or self.stage_unroll <= 0
            or self.stage_unroll % self.stream_stage_stride
        ):
            raise TacticRejected("stage_unroll must visit every KV stream")
        if self.runtime_work_units:
            validate_decode_work_unit_geometry(self.tile_kv, self.unroll_tokens)
        available = min(self.tmem_columns, 512) // (
            self.epi_wg_kv * self.tmem_stage_cols
        )
        if available < 1:
            raise TacticRejected("tile_kv accumulator stage exceeds the TMEM columns")
        if self.num_umma_stages > available:
            object.__setattr__(
                self, "num_umma_stages", 1 << (available.bit_length() - 1)
            )
        if (
            self.num_scale_stages is not None
            and self.num_scale_stages % self.accumulator_banks
        ):
            raise TacticRejected(
                "num_scale_stages must be a multiple of accumulator_banks"
            )
        if self.num_tmem_cols > min(self.tmem_columns, 512):
            # tcgen05.alloc: a power of two of at most 512 columns.
            raise TacticRejected("the accumulator ring exceeds the TMEM columns")
        if (
            not self.global_pooled
            and not self.has_store_wg
            and self.epi_wg_kv == 1
            and self.num_count_segments % self.epi_wg_q
        ):
            raise TacticRejected(
                "Q warpgroups that publish split the count segments evenly"
            )
        if self.head_dim != 128:
            raise TacticRejected("head_dim must be 128")
        if self.page_size not in (0, 32, 64, 128):
            raise TacticRejected("page_size must be 32, 64 or 128, or 0 (contiguous)")
        if self.sched == "balanced" and not (self.global_pooled or self.banked_raster):
            raise TacticRejected(
                "balanced scheduling requires global_pooled or banked prefill"
            )
        if self.sched_reverse_q is not None and self.sched == "balanced":
            raise TacticRejected("balanced scheduling does not support sched_reverse_q")
        if self.clc_stages < 2:
            raise TacticRejected("the CLC next-item ring takes at least 2 stages")
        if self.cta_shards is not None:
            self._validate_shard_layout()
        elif self.ctas_per_sm is not None:
            if not (
                type(self.ctas_per_sm) is int
                and self.ctas_per_sm == 2
                and self.contiguous_kv
                and self.banked_candidates
                and (self.rescale_q or self.math_mode == "relu_fast")
                and self.split_kv == 1
                and self.queries_per_epi_wg == 2
                and self.sched == "clc"
                and self.cluster_q == 1
                and self.epi_wg_q == 2
                and self.epi_wg_kv == 1
                and not self.has_store_wg
                and not self.publish_pipeline
                and not self.static_register_pool
            ):
                raise TacticRejected(
                    "ctas_per_sm requires sharded decode or two direct CLC math warpgroups"
                )
            if (
                self.smem_bytes * self.ctas_per_sm > self.smem_capacity
                or self.num_tmem_cols * self.ctas_per_sm > self.tmem_columns
            ):
                raise TacticRejected(
                    "prefill rings exceed the resident SMEM or TMEM budget"
                )
        if self.cluster_q > 1:
            if not self.contiguous_kv or self.tile_q == 1:
                raise TacticRejected(
                    "cluster_q > 1 requires contiguous prefill query tiles"
                )
            if self.sched not in ("grid_stride", "clc"):
                raise TacticRejected(
                    "cluster_q > 1 requires grid_stride or clc scheduling; "
                    f"{self.sched!r} has no cluster work handshake"
                )
            if (
                self.kv_splits != 1
                or self.global_pooled
                or self.prepared_sample_ranges
                or self.packed_kv_origin
                or self.epi_wg_kv != 1
            ):
                raise TacticRejected(
                    "cluster_q > 1 requires non-pooled split_kv=1 single-stream "
                    "contiguous prefill"
                )
        self._validate_register_split()
        if self.uses_separate_scale_pipeline and self.smem_bytes > self.smem_capacity:
            raise ScaleLoadSmemBudgetError(
                f"num_scale_stages={self.resolved_num_scale_stages} with "
                f"num_kv_stages={self.num_kv_stages} needs {self.smem_bytes} shared "
                f"bytes, exceeding the {self.smem_capacity}-byte SMEM budget; "
                "choose a smaller scale or KV ring depth explicitly"
            )
        while self.smem_bytes > self.smem_capacity and self.num_kv_stages > 1:
            object.__setattr__(self, "num_kv_stages", self.num_kv_stages - 1)
        if self.smem_bytes > self.smem_capacity:
            raise TacticRejected(
                f"pipeline rings and publication need {self.smem_bytes} shared bytes, "
                f"exceeding the {self.smem_capacity}-byte SMEM budget"
            )
        # Ring fitting can shorten both bank periods. Validate the final depths.
        if self.stage_unroll not in (1, 2, 3, 4, 6, 8) or (
            self.stage_unroll % 3 == 0
            and self.num_kv_stages % 3 != 0
            and self.num_umma_stages % 3 != 0
        ):
            raise TacticRejected("stage_unroll must match a small structural group")
        if (
            self.stage_unroll == 8
            and max(self.kv_banks, self.accumulator_banks * self.stream_stage_stride)
            < 8
        ):
            raise TacticRejected(
                "eight unrolled stages require an eight-stage bank period"
            )
        _ = self.variant_name

    def _validate_shard_layout(self):
        if type(self.cta_shards) is not int or not 1 <= self.cta_shards <= 65535:
            raise TacticRejected("cta_shards must be an integer in [1, 65535]")
        if type(self.ctas_per_sm) is not int or self.ctas_per_sm not in (2, 3):
            raise TacticRejected("sharded decode requires ctas_per_sm=2 or 3")
        if not (
            self.page_size
            and self.next_n is not None
            and self.global_pooled
            and self.buffered_store
            and self.epi_wg_q == self.epi_wg_kv == 1
            and self.sched == "grid_stride"
            and self.kv_splits == 1
            and self.tile_kv == self.mma_m
            and self.stage_unroll == 1
        ):
            raise TacticRejected(
                "cta_shards requires sampled paged pooled buffered scoring "
                "with one math warpgroup and a fixed 128-key stage"
            )
        if self.smem_bytes * self.ctas_per_sm > self.smem_capacity:
            raise TacticRejected(
                "sharded KV and publication rings exceed the resident SMEM budget"
            )
        if self.num_tmem_cols * self.ctas_per_sm > self.tmem_columns:
            raise TacticRejected(
                "sharded accumulator rings exceed the resident TMEM budget"
            )
        roles = (self.math_registers, self.specialized_registers, self.store_registers)
        if any(role is None for role in roles) or (
            self.static_register_pool
            and max(roles) * 3 * WARPS_PER_WARPGROUP * WARP_SIZE * self.ctas_per_sm
            > 65536
        ):
            raise TacticRejected(
                "sharded register budgets must fit the requested residency"
            )

    def _validate_register_split(self):
        from .attn_score_tasks import _assign_task_warps

        for role in ("math_registers", "store_registers", "specialized_registers"):
            budget = getattr(self, role)
            if budget is not None and (budget < 24 or budget > 256 or budget % 8):
                raise TacticRejected(
                    f"{role} must be a multiple of 8 in [24, 256]; got {budget}"
                )
        warps = _assign_task_warps(
            self.epi_wg_q, self.epi_wg_kv, self.has_store_wg, self.publish_pipeline
        )
        registers_per_cta = 65536 // (self.ctas_per_sm or 1)
        allocation_granularity = 8
        cap = registers_per_cta // warps.threads // allocation_granularity
        cap *= allocation_granularity
        if self.publish_pipeline or not self.has_store_wg:
            cap = min(96, cap)
        requested = self.num_epi_wg * (self.math_registers or cap)
        requested += self.specialized_registers or cap
        if self.has_store_wg:
            requested += self.store_registers or cap
        if self.publish_pipeline:
            requested += (
                warps.publish_warps
                // WARPS_PER_WARPGROUP
                * max(64, self.specialized_registers or cap)
            )
        requested *= WARPS_PER_WARPGROUP * WARP_SIZE
        available = cap * warps.threads
        if requested > available:
            raise TacticRejected(
                f"role register split requires {requested} registers, exceeding "
                f"the CTA register pool of {available}; reduce math_registers, "
                "store_registers or specialized_registers"
            )

    def require_accumulator_overlap(self) -> None:
        """Reject configs whose MMA cannot overlap the previous stage's drain.

        One accumulator slot is a valid pipeline, but the MMA of stage n+1 waits
        for math to release stage n. Production builders and tuned tactics keep
        two slots; explicit experiments may build one.
        """
        if self.num_accumulator_slots < 2:
            raise TacticRejected(
                "the accumulator ring needs at least 2 accumulator slots"
            )

    @property
    def eager_block_values(self) -> int:
        """FP32 accumulator values per thread and M128 block in an eager drain.

        Both drains hold this warpgroup's columns: the row-wise drain's 32x32b
        chunks, or the query-interleaved drain's two 16-value 16x256b loads
        per 32-column group.
        """
        return self.cols_per_epi_wg

    @property
    def eager_fragment_values(self) -> int:
        """FP32 accumulator values per thread that an eager drain holds per stage."""
        return self.blocks_per_epi_wg * self.eager_block_values

    @property
    def eager_scales_per_block(self) -> int:
        """KV scales per thread and block: four rows when the drain interleaves queries."""
        return 4 if self.epi_qi else 1

    @property
    def kv_splits(self) -> int:
        """Static logical KV splits: split_kv, or 1 when the balanced schedule splits rows."""
        return 1 if self.split_kv == "auto" else self.split_kv

    @property
    def capacity_multiple(self) -> int:
        """Records per row that a candidate capacity must be a multiple of.

        The capacity divides evenly into count segments. Selectors load records
        in pairs from 16-byte aligned bases: banked spans are even, and the
        pooled selector of a store warpgroup or global publication reads whole
        16-record groups.
        """
        if self.banked_candidates:
            return 2 * self.num_count_segments
        if self.global_pooled:
            return 16
        if self.has_store_wg:
            return math.lcm(self.num_count_segments, 16)
        return self.num_count_segments

    @property
    def float_thresholds(self) -> bool:
        """Banked publication reads float32 thresholds; the others read int32 FP32 bits."""
        return self.banked_candidates

    @property
    def candidate_header_words(self) -> int:
        if self.banked_raster:
            return self.num_count_segments
        return 8 if self.banked_candidates or self.global_pooled else 0

    def candidate_buffers(
        self, rows: int, capacity: int, request_offsets: Sequence[int] = (0,)
    ) -> "CandidateBuffers":
        """Host buffer contract of a launch over ``rows`` output rows.

        ``capacity`` is the records per row; ``request_offsets`` are the first
        tokens of contiguous requests. Raises ValueError for a contract the
        kernel cannot publish into.
        """
        if (
            type(capacity) is not int
            or capacity <= 0
            or capacity % self.capacity_multiple
        ):
            raise TacticRejected(
                f"capacity must be a positive multiple of {self.capacity_multiple} "
                "records: whole count segments and aligned selector ranges"
            )
        if self.contiguous_kv:
            if self.banked_candidates and len(request_offsets) != 1:
                raise TacticRejected(
                    "banked publication on contiguous KV reads row bounds of one request"
                )
            if any(offset % 4 for offset in request_offsets):
                raise TacticRejected(
                    "contiguous requests must start at multiples of 4 tokens "
                    "(16-byte aligned scale boxes)"
                )
        if self.banked_candidates:
            counts = (rows,)
        elif self.global_pooled:
            counts = (rows, 2)
        else:
            counts = (rows, 1 + self.num_count_segments)
        header = self.candidate_header_words
        return CandidateBuffers(
            counts=counts,
            reset_reservations=self.global_pooled,
            segment_capacity=capacity // self.num_count_segments,
            values=(rows, header + capacity),
        )

    @property
    def contiguous_kv(self) -> bool:
        """Contiguous KV: no page table, per-request token offsets."""
        return self.page_size == 0

    @property
    def pages_per_block(self) -> int:
        """Physical pages of one KV block (1 for contiguous KV)."""
        return 1 if self.contiguous_kv else max(1, self.mma_m // self.page_size)

    @property
    def kv_page_rows(self) -> int:
        """Keys of one KV TMA box: the block, cut at page boundaries."""
        if self.banked_raster and not self.raster_wide_tma:
            return WARP_SIZE
        if self.contiguous_kv:
            return self.mma_m
        return min(self.page_size, self.mma_m)

    @property
    def scale_page_rows(self) -> int:
        """Scales of one scale TMA box: one page's, or the whole block's."""
        return self.kv_page_rows

    @property
    def banked_raster(self) -> bool:
        return self.banked_candidates and self.split_kv == "auto"

    @property
    def uses_raster_exchange(self) -> bool:
        """Whether banked-raster math warps transpose reduced scores through SMEM."""
        return self.banked_raster and not self.raster_direct_publish

    @property
    def paired_raster(self) -> bool:
        return (
            self.uses_raster_exchange
            and self.math_mode == "native_fp16"
            and not self.rescale_q
        )

    @property
    def raster_words(self) -> int:
        return self.queries_per_epi_wg // (2 if self.paired_raster else 1)

    @property
    def epi_stream_q(self) -> int:
        """Independently committed Q ranges sharing one KV stage."""
        return self.raster_q_streams if self.banked_raster else 1

    @property
    def accumulator_streams(self) -> int:
        return self.epi_wg_kv * self.epi_stream_q

    @property
    def stream_n(self) -> int:
        return self.padded_mma_n // self.epi_stream_q

    @property
    def instruction_n(self) -> int:
        # Each warpgroup drains one slice of the shared commit.
        return self.cols_per_epi_wg if self.epi_stream_q > 1 else self.padded_mma_n

    @property
    def mma_slices_per_stream(self) -> int:
        return self.stream_n // self.instruction_n

    @property
    def transpose_floats(self) -> int:
        # CTA total after head reduction, partitioned across Q streams.
        # Four 32-key stripes x tile_q FP32 scores = 64 KiB for 128 rows,
        # 32 KiB for 64 rows. Each warp reuses its stripe every KV stage.
        return (
            self.tile_q * WARPS_PER_WARPGROUP * WARP_SIZE
            if self.uses_raster_exchange
            else 0
        )

    @property
    def mma_n(self) -> int:
        """Actual columns computed by one UMMA: query rows times heads."""
        return self.tile_q * self.num_heads

    @property
    def padded_mma_n(self) -> int:
        """Instruction columns after hardware and Q-collector padding."""
        columns = max(8, (self.mma_n + 7) // 8 * 8)
        if not self.pad_q_collectors or not self.q_collector_reuse_eligible:
            return columns
        padded = next((n for n in (64, 128, 256) if n >= columns), columns)
        if padded == columns:
            return columns
        # The wider first Q fill must cost less than reloading the original
        # operand for every KV block owned by one stream in the work item.
        if padded >= columns * self.unroll_blocks_per_epi_wg:
            return columns
        # Preserve the chosen stage and ring depths instead of trading them
        # for collector reuse when the wider operands exceed either budget.
        if (
            self._tmem_columns(padded) > min(self.tmem_columns, 512)
            or self._smem_bytes(padded) > self.smem_capacity
        ):
            return columns
        return padded

    @property
    def q_collector_reuse_eligible(self) -> bool:
        """Whether one work tile can retain Q across multiple MMA blocks."""
        banked_prefill = (
            self.pad_q_collectors
            and self.banked_candidates
            and self.page_size == 0
            and self.epi_wg_kv == 1
            and (
                not self.skips_work_item_tail
                or (
                    self.banked_raster
                    and self.raster_direct_publish
                    and self.epi_stream_q == 1
                )
            )
        )
        return (
            (self.has_store_wg or banked_prefill)
            and (not self.global_pooled or not self.publish_pipeline)
            and self.mma_m == 128
            and self.head_dim % 32 == 0
            and self.head_dim <= 128
            and self.blocks_per_unroll > 1
        )

    @property
    def resolved_num_w_stages(self) -> int:
        """Use Q's current ring depth unless the tactic fixes a W depth."""
        return self.num_q_stages if self.num_w_stages is None else self.num_w_stages

    @property
    def preferred_cluster(self) -> Tuple[int, int, int]:
        """Preferred launch cluster shape along adjacent query tiles."""
        return (self.cluster_q, 1, 1)

    @property
    def fallback_cluster(self) -> Optional[Tuple[int, int, int]]:
        """Coexisting 2x1 fallback cluster when preferred cluster_q > 2 cannot fit a GPC."""
        return (2, 1, 1) if self.cluster_q > 2 else None

    @property
    def uses_separate_scale_pipeline(self) -> bool:
        """Whether K scales use their own TMA-async pipeline instead of the accumulator barrier."""
        return self.k_scale_load_role == "load"

    @property
    def resolved_num_scale_stages(self) -> int:
        """Load role defaults to four stages; MMA-owned scales match accumulator stages."""
        if self.num_scale_stages is not None:
            return self.num_scale_stages
        if self.uses_separate_scale_pipeline:
            banks = self.accumulator_banks
            return ((4 + banks - 1) // banks) * banks
        return self.num_umma_stages

    @property
    def scale_stages_per_bank(self) -> int:
        return self.resolved_num_scale_stages // self.accumulator_banks

    @property
    def smem_bytes(self) -> int:
        """Mirror the scorer allocator's data, alignment and barrier requirements."""
        return self._smem_bytes(self.padded_mma_n)

    def _smem_bytes(self, padded_mma_n: int) -> int:
        q_bytes = padded_mma_n * self.head_dim
        q = self.num_q_stages * ((q_bytes + 1023) // 1024 * 1024)
        w = self.resolved_num_w_stages * ((self.w_stage_bytes + 127) // 128 * 128)
        kv = self.num_kv_ring_stages * self.kv_stage_bytes
        scale_stages = self.accumulator_streams * self.resolved_num_scale_stages
        scales = scale_stages * self.scale_stage_bytes
        stages = (
            self.num_q_stages
            + self.resolved_num_w_stages
            + self.num_kv_ring_stages
            + self.num_accumulator_slots
        )
        if self.rescale_q:
            stages += self.num_q_stages
        if self.uses_separate_scale_pipeline:
            stages += scale_stages
        data = q + w + kv + scales + Int64.width // 8
        if self.uses_raster_exchange:
            data += self.transpose_floats * (Float32.width // 8)
        if self.has_store_wg:
            data += (
                self.epi_wg_kv
                * self.num_score_ring_stages
                * self.score_stage_floats
                * 4
            )
            stages += self.epi_wg_kv * self.num_score_ring_stages
        if self.buffered_store:
            records = max(
                self.publish_buffer_bytes // 8,
                self.mma_m * self.resolved_store_warps_kv,
            )
            data += self.tile_q * 2 * (records + (2 if self.epi_wg_kv > 1 else 0)) * 8
            data += 3 * self.num_store_warps * (Int32.width // 8)
        elif self.publish_pipeline:
            outputs = 1 if self.has_store_wg else self.epi_wg_kv
            row_bytes = (self.kv_pair_tokens if self.has_store_wg else self.mma_m) * 8
            data += (
                outputs
                * self.tile_q
                * (
                    2 * (row_bytes + 32)
                    + 3 * (max(self.publish_buffer_bytes, row_bytes) + 16)
                )
            )
            stages += outputs * 2
        elif self.global_pooled:
            data += self.tile_q * 2 * (self.publish_buffer_bytes + 16)
        if self.clc_queue:
            data += 16 + 4 * self.clc_stages * (Int32.width // 8)
            stages += 1 + self.clc_stages
        if self.sched == "balanced" and not self.banked_raster:
            data += 8 * (Int32.width // 8)
        # The 8-byte TMEM pointer follows the aligned data regions.
        # The group allocator reserves a full/empty pair per group barrier.
        barriers = stages * 2
        if not self.split_qw_pipelines:
            barriers += 2 * self.num_q_stages
        return data + barriers * (Int64.width // 8)

    @property
    def q_stage_bytes(self) -> int:
        return self.padded_mma_n * self.head_dim

    @property
    def odd_flat_w(self) -> bool:
        """H4 FP16 decode items whose flat W transfer can start 8 bytes off.

        A 4-head FP16 row is 8 bytes, and a 1D TMA load needs a 16-byte
        aligned start. Decode K2 starts at ``request * next_n + t * tile_q``
        (odd when ``next_n`` is odd or a request spans tiles of odd
        ``tile_q``), and the pipeline decode sampler (``prepared_sample_ranges``)
        starts each ``tile_q == 1`` item directly at ``tile_idx[0]`` (odd for
        every odd query row).
        """
        return (
            self.rescale_q
            and self.num_heads == 4
            and not self.uniform_query_weight
            and (
                self.prepared_sample_ranges
                or (
                    self.next_n is not None
                    and (
                        self.next_n % 2 == 1
                        or (self.tile_q % 2 == 1 and self.tile_q < self.next_n)
                    )
                )
            )
        )

    @property
    def w_stage_bytes(self) -> int:
        if self.uniform_query_weight:
            return 0
        if self.rescale_q:
            # H4 needs a flat transfer rounded up to TMA's 16-byte minimum; an
            # odd decode row loads from the aligned row before it.
            return (self.mma_n + 4 * self.odd_flat_w + 7) // 8 * 16
        return self.mma_n * (Float32.width // 8)

    @property
    def kv_stage_bytes(self) -> int:
        return self.tile_kv * self.head_dim

    @property
    def scale_stage_bytes(self) -> int:
        return self.blocks_per_epi_wg * self.mma_m * (Float32.width // 8)

    @property
    def kv_pair_tokens(self) -> int:
        # Tokens of one KV pair (the generic scorer's even/odd blocks).
        return 2 * self.mma_m

    @property
    def runtime_work_units(self) -> bool:
        """Paged pooled BALANCE aligns cuts to live request work units."""
        return (
            self.page_size > 0 and self.global_pooled and self.sched_mode == "balanced"
        )

    @property
    def sched(self) -> str:
        """Resolved work assignment: sched_mode, or the layout's default."""
        if self.sched_mode is not None:
            return self.sched_mode
        return "clc" if self.kv_splits > 1 else "grid_stride"

    @property
    def prepared_sample_ranges(self) -> bool:
        return False

    @property
    def reverse_q(self) -> bool:
        """Q-descending unit order (grid_stride / clc; their default)."""
        if self.sched_reverse_q is not None:
            return self.sched_reverse_q
        return self.sched != "balanced"

    @property
    def clc_queue(self) -> bool:
        return self.sched == "clc"

    @property
    def epi_qi(self) -> bool:
        """Whether the accumulator drain interleaves query rows."""
        return self.query_interleaved

    @property
    def smem_weights(self) -> bool:
        """Whether the epilogue reads weights from shared memory."""
        return self.weight_in_smem

    @property
    def num_epi_wg(self) -> int:
        """Epilogue (math) warpgroups: epi_wg_kv * epi_wg_q."""
        return self.epi_wg_kv * self.epi_wg_q

    @property
    def queries_per_epi_wg(self) -> int:
        """Query rows one epilogue warpgroup owns."""
        return self.tile_q // self.epi_wg_q

    bank_append_pair_rows: ClassVar[int] = 2

    @property
    def bank_append_keys_per_slot(self) -> int:
        """Minimum live row length relative to the reserved bank slots."""
        # Streaming drains can overlap row publication with the next TMEM
        # load. They need more empty pairs to amortize the extra dependency.
        return 4 if self.tmem_ld_wait == "eager" else 12

    @property
    def can_pair_banked_appends(self) -> bool:
        """Whether the warp can consume adjacent rows together."""
        if (
            not self.banked_candidates
            or self.has_store_wg
            or self.publish_pipeline
            or self.queries_per_epi_wg % self.bank_append_pair_rows
        ):
            return False
        if self.tmem_ld_wait == "eager":
            return True
        pair_columns = self.bank_append_pair_rows * self.num_heads
        return self.tmem_ld_width % pair_columns == 0 and (
            self.tmem_ld_width >= self.cols_per_epi_wg
            # Stage drains defer the wait across loads. Split launches also
            # shorten the per-CTA KV span over which paired stores can stall loads.
            or (self.tmem_ld_wait == "stage" and self.kv_splits > 1)
        )

    @property
    def cols_per_epi_wg(self) -> int:
        """Accumulator columns of one epilogue warpgroup's query rows."""
        return self.queries_per_epi_wg * self.num_heads

    @property
    def blocks_per_epi_wg(self) -> int:
        """M128 slices of one pipeline stage per epilogue warpgroup."""
        return max(1, self.blocks_per_unit // self.epi_wg_kv)

    @property
    def has_store_wg(self) -> bool:
        """Whether a separate warpgroup publishes the reduced score plane."""
        if self.store_warpgroup is None:
            return self.epi_wg_kv > 1
        return self.store_warpgroup

    @property
    def count_partitions(self) -> Tuple[int, int, int]:
        """KV splits, row-writer warps and cursors per writer warp.

        A store warp owns a row: 32 lane-local cursors, four striped
        cursors, or one pooled cursor. Otherwise four math warps publish
        independently. Selector headers subdivide these cursors separately.
        """
        splits, writers, per_warp = self._count_factors()
        if not per_warp:
            raise TacticRejected(
                f"count_segment_span={self.count_segment_span} has no cursor layout "
                + ("for a store warp" if self.has_store_wg else "for math warps")
            )
        return splits, writers, per_warp

    @property
    def num_count_segments(self) -> int:
        """Count cursors per row: logical splits x row writers x cursors per writer.

        Splits include the KV streams of banked publication; global pooled has
        one cursor. The counts buffer is ``[rows, 1 + num_count_segments]``.
        """
        splits, writers, per_warp = self.count_partitions
        return splits * writers * per_warp

    def _count_factors(self) -> Tuple[int, int, int]:
        """Unvalidated count_partitions factors; 0 cursors marks an invalid span."""
        if self.global_pooled:
            return 1, 1, 1
        writers = 4
        per_warp = int(self.count_segment_span == WARP_SIZE)
        if self.has_store_wg:
            writers = 1
            per_warp = {
                1: WARP_SIZE,
                WARP_SIZE: 4,
                4 * WARP_SIZE: 1,
            }.get(self.count_segment_span, 0)
        splits = self.selector_kv_parts if self.banked_candidates else self.kv_splits
        return splits, writers, per_warp

    @staticmethod
    def raster_kv_parts() -> int:
        """Maximum number of pieces the host raster assigns to a Q tile."""
        return 4

    @property
    def selector_kv_parts(self) -> int:
        """Private-bank selector splits, including independent KV streams."""
        if self.banked_raster:
            return (
                self.raster_kv_parts()
                if self.raster_parts is None
                else self.raster_parts
            )
        return (
            self.kv_splits * self.epi_wg_kv
            if self.banked_candidates
            else self.kv_splits
        )

    @property
    def variant_name(self) -> str:
        """Readable specialization shared by symbols, cache files and reports.

        Grammar: ``indexer_cand_hH_dD_segsSEGS_tTxN_m[ws]MxN`` followed
        by ``_qQ_kvK_uU_eExF_wgG_wUNIT_ldtmWIDTH_sS_ewgWxV_scSCHED``
        and ``_mMODE_aluCpP_pgPAGE_PUB``, then optional ``_kslDEPTH``,
        ``_storewarp``, ``_pipe``, ``_pdl`` and ``_causal``, and last
        ``_cHASH``.
        The device method supplies ``kernel_cutlass_primsts_`` before this
        specialization; CuTe DSL may append mangled argument types.

        H/D are heads/dimension; SEGS is num_count_segments, the candidate
        count segments per row that the selector reads, and the token is
        absent for global pooled publication. A banked raster uses bare
        ``segs`` and ``qs2`` for the two independent Q commits. T/N are pipeline-stage
        keys/padded MMA columns; M is mma_m, the physical MMA's key
        dimension. ``mws`` denotes the collector-reuse instruction selected
        by _reuse_q_collectors; otherwise the token is ``m``. Q/K/U count
        query, KV and accumulator ring stages. E/F are mma_m and the
        epilogue columns per math warpgroup; G is launch warpgroups.
        UNIT is the resolved work-item width, WIDTH the TMEM drain width,
        S split_kv (auto for balanced), W/V the KV/Q math warpgroups.
        SCHED is gs/clc/bal/meta; MODE fast/strict; C/P are relu_alu_count
        and relu_alu_period, and the token is absent while relu_alu_period
        is zero; PAGE 0 for contiguous K
        or the physical page size; PUB banked/pooled/segmented.

        Directly spelled-out config fields are num_heads, head_dim,
        tile_kv, mma_m, num_q_stages, num_kv_stages, num_umma_stages,
        epi_wg_q, epi_wg_kv, tmem_ld_width, split_kv, math_mode,
        relu_alu_count, relu_alu_period, page_size, global_pooled,
        banked_candidates, publish_pipeline, pdl and
        causal_bounds. HASH is the first eight hex digits of SHA256 over
        every other dataclass field, serialized as sorted compact JSON.
        It covers buffered_store, publish_buffer_bytes, capacity/count
        contracts, register ceilings, architecture budgets, and choices
        whose resolved values have readable tokens (scheduler, work unit,
        scale ring and store warpgroup). New config fields are hashed
        automatically. Default skip_popc and warp_local_store preserve existing names.
        The short hash labels specializations; the disk
        cache still appends architecture and its full compile-identity
        SHA256. Construction rejects names whose object filename exceeds
        255 ASCII bytes including that suffix.
        """
        from .attn_score_tasks import _assign_task_warps
        from .tmem_acc_resources import _reuse_q_collectors

        readable = {
            "num_heads",
            "head_dim",
            "tile_kv",
            "mma_m",
            "num_q_stages",
            "num_kv_stages",
            "num_umma_stages",
            "epi_wg_q",
            "epi_wg_kv",
            "tmem_ld_width",
            "split_kv",
            "math_mode",
            "relu_alu_count",
            "relu_alu_period",
            "page_size",
            "global_pooled",
            "banked_candidates",
            "publish_pipeline",
            "pdl",
            "causal_bounds",
        }
        hidden = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in readable
            and f.name not in ("store_warps_kv", "store_warps_q")
            and (f.name != "cluster_q" or getattr(self, f.name) != 1)
            and (f.name != "raster_q_streams" or getattr(self, f.name) != 2)
            and (
                f.name not in ("cta_shards", "ctas_per_sm", "raster_parts")
                or getattr(self, f.name) is not None
            )
            and (
                f.name
                not in (
                    "inline_balanced",
                    "packed_kv_origin",
                    "raster_direct_publish",
                    "raster_wide_tma",
                    "relu_alu_slot_period",
                    "rescale_q",
                    "skip_popc",
                    "uniform_query_weight",
                    "warp_local_store",
                )
                or getattr(self, f.name)
            )
        }
        if (
            self.buffered_store
            and self.resolved_store_warps_kv != self._default_store_warps_kv
        ):
            hidden["store_warps_kv"] = self.resolved_store_warps_kv
        digest = hashlib.sha256(
            json.dumps(
                hidden, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("ascii")
        ).hexdigest()[:8]
        mma = "mws" if _reuse_q_collectors(self) else "m"
        warps = _assign_task_warps(
            self.epi_wg_q, self.epi_wg_kv, self.has_store_wg, self.publish_pipeline
        )
        parts = [
            "indexer_cand",
            f"h{self.num_heads}",
            f"d{self.head_dim}",
            *(
                []
                if self.global_pooled
                else [
                    "segs"
                    if self.epi_stream_q > 1
                    else f"segs{self.num_count_segments}"
                ]
            ),
            f"t{self.tile_kv}x{self.padded_mma_n}",
            f"{mma}{self.mma_m}x{self.instruction_n}",
            *([f"qs{self.epi_stream_q}"] if self.epi_stream_q > 1 else []),
            f"q{self.num_q_stages}",
            f"kv{self.num_kv_stages}",
            f"u{self.num_umma_stages}",
            f"e{self.mma_m}x{self.cols_per_epi_wg}",
            f"wg{warps.threads // (WARPS_PER_WARPGROUP * WARP_SIZE)}",
            f"unroll{self.stage_unroll}",
            f"ldtm{self.tmem_ld_width}",
            f"s{self.split_kv}",
            f"ewg{self.epi_wg_kv}x{self.epi_wg_q}",
            "sc"
            + {
                "grid_stride": "gs",
                "clc": "clc",
                "balanced": "bal",
            }[self.sched],
            f"m{self.math_mode.removeprefix('relu_')}",
            *(
                [f"alu{self.relu_alu_count}p{self.relu_alu_period}"]
                if self.relu_alu_period
                else []
            ),
            f"pg{self.page_size}",
            "pooled"
            if self.global_pooled
            else "banked"
            if self.banked_candidates
            else "segmented",
        ]
        if self.uses_separate_scale_pipeline:
            parts.append(f"ksl{self.resolved_num_scale_stages}")
        if self.has_store_wg:
            parts.append("storewarp")
        if self.publish_pipeline:
            parts.append("pipe")
        if self.pdl:
            parts.append("pdl")
        if self.causal_bounds:
            parts.append("causal")
        # The hash closes the name, after every readable token.
        parts.append(f"c{digest}")
        name = "_".join(parts)
        arch_bytes = max(len(arch) for arch in AttnScoreArchitectures.targets)
        suffix_bytes = 1 + arch_bytes + 1 + 64 + len(".o")
        if len(name.encode("ascii")) + suffix_bytes > 255:
            raise TacticRejected(
                "variant_name exceeds the 255-byte symbol/cache filename limit "
                f"with architecture and SHA256 suffix: {name}"
            )
        return name

    @property
    def blocks_per_unit(self) -> int:
        """M128 slices per pipeline stage (tile_kv / mma_m)."""
        return self.tile_kv // self.mma_m

    @property
    def unroll_tokens(self) -> int:
        return self.stage_unroll * self.tile_kv

    def work_item_length(self, kv_per_work_item: int | None = None) -> int:
        if kv_per_work_item is None:
            kv_per_work_item = self.unroll_tokens
        if (
            type(kv_per_work_item) is not int
            or kv_per_work_item < self.unroll_tokens
            or kv_per_work_item > 0x7FFFFFFF
            or kv_per_work_item % self.unroll_tokens
        ):
            raise TacticRejected("kv_per_work_item must contain whole stage unrolls")
        if self.cta_shards is not None and kv_per_work_item != self.tile_kv:
            raise TacticRejected(
                "cta_shards requires a work item of exactly one KV stage"
            )
        if self.runtime_work_units:
            validate_decode_work_unit_geometry(self.tile_kv, kv_per_work_item)
        return kv_per_work_item

    @property
    def num_accumulator_slots(self) -> int:
        """Independent slots across all stream rings, before banking."""
        return self.accumulator_streams * self.num_umma_stages

    @property
    def accumulator_stages_per_bank(self) -> int:
        """Slots owned by one resource bank of a stream's ring."""
        return self.num_umma_stages // self.accumulator_banks

    @property
    def skips_work_item_tail(self) -> bool:
        """Only tunable work units stop their final stage sequence early."""
        return schedule_skips_work_item_tail(self.sched)

    @property
    def accumulator_banks(self) -> int:
        # SASS: one shared phase restores the 16-TMA run for 512-key fixed units.
        if not self.skips_work_item_tail:
            return 1
        return math.gcd(
            self.stage_unroll // self.stream_stage_stride, self.num_umma_stages
        )

    @property
    def kv_banks(self) -> int:
        if not self.skips_work_item_tail:
            return 1
        return math.gcd(self.stage_unroll, self.num_kv_ring_stages)

    @property
    def blocks_per_unroll(self) -> int:
        return self.stage_unroll * self.blocks_per_unit

    @property
    def unroll_blocks_per_epi_wg(self) -> int:
        return self.blocks_per_unroll // self.epi_wg_kv

    @property
    def num_kv_ring_stages(self) -> int:
        return self.num_kv_stages * self.stream_stage_stride

    @property
    def stream_stage_stride(self) -> int:
        """Consecutive stages needed to visit every KV stream."""
        return max(1, self.epi_wg_kv // self.blocks_per_unit)

    def stage_has_stream(self, stage: int, stream: int) -> bool:
        first = (stage * self.blocks_per_unit) % self.epi_wg_kv
        return first <= stream < first + min(self.epi_wg_kv, self.blocks_per_unit)

    def stage_accumulator_bank(self, stage: int) -> int:
        return (stage // self.stream_stage_stride) % self.accumulator_banks

    @property
    def num_score_ring_stages(self) -> int:
        # NCU samples the score-pipeline waits in SASS. Buffer the first
        # tiles while the store task waits for the sampler's threshold.
        if self.cta_shards is not None and self.tile_q == 1:
            return 16
        return 2

    @property
    def score_stage_floats(self) -> int:
        columns = self.stage_unroll * self.tile_kv // self.epi_wg_kv
        return self.tile_q * columns

    @property
    def _default_store_warps_kv(self) -> int:
        if self.buffered_store and self.epi_wg_kv > 1:
            return min(self.epi_wg_kv, max(1, self.num_store_warps // self.tile_q))
        return self.store_warps_for_blocks(self.store_tile_blocks, self.tile_q)

    @property
    def store_tile_blocks(self) -> int:
        """The one-block shard or the KV pair used by the default store."""
        if self.cta_shards is not None:
            return self.blocks_per_unit
        if (
            self.buffered_store
            and self.global_pooled
            and self.sched == "grid_stride"
            and self.tile_q == 1
            and self.blocks_per_unit > 1
        ):
            # A whole-query CTA gives the store warpgroup to the one row.
            return self.num_store_warps
        return max(2, self.blocks_per_unit)

    def store_warps_for_blocks(self, blocks: int, queries: int) -> int:
        query_warps = min(queries, self.num_store_warps)
        limit = min(blocks, self.num_store_warps // query_warps)
        return max(
            warps for warps in range(1, limit + 1) if self.num_store_warps % warps == 0
        )

    def _validate_store_warp_layout(self) -> None:
        if not self.buffered_store:
            raise TacticRejected(
                "store_warps_kv and store_warps_q require buffered_store"
            )
        for name in ("store_warps_kv", "store_warps_q"):
            axis = getattr(self, name)
            if axis is not None and (
                type(axis) is not int or axis < 1 or self.num_store_warps % axis
            ):
                raise TacticRejected(
                    f"{name} must be a positive divisor of num_store_warps"
                )
        if (
            self.store_warps_kv is not None
            and self.store_warps_q is not None
            and self.store_warps_kv * self.store_warps_q != self.num_store_warps
        ):
            raise TacticRejected(
                "store_warps_kv * store_warps_q must equal num_store_warps"
            )
        if self.epi_wg_kv > 1 and self.resolved_store_warps_kv not in (
            1,
            self.epi_wg_kv,
        ):
            raise TacticRejected(
                "store_warps_kv must be 1 or match epi_wg_kv for multiple streams"
            )

    @property
    def resolved_store_warps_kv(self) -> int:
        """Store warps cooperating on one query row."""
        if self.store_warps_kv is not None:
            return self.store_warps_kv
        if self.store_warps_q is not None:
            return self.num_store_warps // self.store_warps_q
        return self._default_store_warps_kv

    @property
    def resolved_store_warps_q(self) -> int:
        """Number of query rows served in parallel by the store warps."""
        return self.num_store_warps // self.resolved_store_warps_kv

    def store_item_fits_bounds(self, begin, latest_start, earliest_end):
        """Whether a complete buffered store unit fits the tile's common key range."""
        return (begin >= latest_start) & (
            earliest_end - begin >= self.stage_unroll * self.tile_kv
        )

    def store_chunk_block(self, warp, chunk):
        """KV block in the score plane for an active store warp and chunk."""
        kv_warps = self.resolved_store_warps_kv
        # The reader folds query warps onto KV warps.
        return warp % kv_warps + chunk * kv_warps

    def store_query_group_has_padding(self, group: int) -> bool:
        return (group + 1) * self.resolved_store_warps_q > self.tile_q

    def store_owns_block(self, warp, block, group=0):
        """Whether this store warp owns both the query row and the KV block."""
        owns_block = block < self.blocks_per_unroll
        if self.store_query_group_has_padding(group):
            live_rows = self.tile_q - group * self.resolved_store_warps_q
            owns_block = owns_block & (warp < live_rows * self.resolved_store_warps_kv)
        return owns_block

    @property
    def store_q_groups(self) -> int:
        return (
            self.tile_q + self.resolved_store_warps_q - 1
        ) // self.resolved_store_warps_q

    @property
    def num_q_groups(self) -> int:
        return (self.tile_q + self.num_store_warps - 1) // self.num_store_warps

    @property
    def tmem_stage_cols(self) -> int:
        """Columns for all M128 slices owned by one stream in a stage."""
        return self.blocks_per_epi_wg * self.tmem_slice_cols

    @property
    def tmem_slice_cols(self) -> int:
        """Stage stride covering the MMA and each query slice's final load."""
        return self._tmem_slice_cols(self.padded_mma_n)

    def _tmem_slice_cols(self, padded_mma_n: int) -> int:
        if self.epi_qi:
            return padded_mma_n
        last = (self.cols_per_epi_wg - 1) // self.tmem_ld_width * self.tmem_ld_width
        padding = last + self.tmem_chunk_cols(last) - self.cols_per_epi_wg
        columns = max(padded_mma_n, self.mma_n + padding)
        return (columns + 31) // 32 * 32

    def tmem_chunk_cols(self, first: int) -> int:
        """Round the final chunk to a supported x16, x32 or x64 load."""
        columns = min(self.tmem_ld_width, self.cols_per_epi_wg - first)
        return max(16, 1 << (columns - 1).bit_length())

    @property
    def num_tmem_cols(self) -> int:
        return self._tmem_columns(self.padded_mma_n)

    def _tmem_columns(self, padded_mma_n: int) -> int:
        # tcgen05.alloc takes a power of two of at least 32 columns (Q5 tiles
        # use 2 x 40 x 2 = 160).
        used = (
            self.epi_wg_kv
            * self.blocks_per_epi_wg
            * self._tmem_slice_cols(padded_mma_n)
            * self.num_umma_stages
        )
        return max(32, 1 << (used - 1).bit_length())

    def budgeted_umma_stages(self, maximum: int = 4) -> int:
        """Largest power-of-two ring fitting all independent stream tiles."""
        stages = min(
            maximum,
            min(self.tmem_columns, 512) // (self.epi_wg_kv * self.tmem_stage_cols),
        )
        if stages < 1:
            raise TacticRejected("one accumulator stage per KV stream exceeds TMEM")
        return 1 << (stages.bit_length() - 1)

    def fit_decode_drain(self):
        """Budget the final drain after choosing the weight representation."""
        if self.uniform_query_weight or self.smem_weights or not self.math_registers:
            return self
        weights = self.cols_per_epi_wg // (2 if self.rescale_q else 1)
        if (
            self.cta_shards is not None
            and self.queries_per_epi_wg == 1
            and self.static_register_pool
            and weights + self.tmem_chunk_cols(0) + 8 == self.math_registers
            and self.math_registers
            == self.specialized_registers
            == self.store_registers
        ):
            # SASS: four scaled weights spill across a TMEM load when sums and
            # head terms exhaust the pool. Transfer one allocation quantum.
            step = AttnScoreArchitectures.default.register_granularity
            return replace(
                self,
                static_register_pool=False,
                math_registers=self.math_registers + step,
                specialized_registers=self.specialized_registers - step,
            )
        if (
            self.sched == "balanced"
            and self.buffered_store
            and not self.warp_local_store
            and self.num_epi_wg == 1
        ):
            # SASS: adjacent TMEM loads overlap cached weights and spill the
            # balanced bounds and barrier phases. Reserve 16 for loop state.
            available = self.math_registers - weights - 16
            if 2 * 16 <= available < 2 * self.tmem_ld_width:
                return replace(self, tmem_ld_width=16)
        return self

    def with_store_depth(self, tactic):
        """Fit the accumulator ring after resolving the store-warp layout."""
        if self.store_q_groups == 1 or (
            tactic is not None and tactic.num_umma_stages is not None
        ):
            return self
        # SASS: when a drain needs multiple loads, extra slots add bank
        # selects and barrier setup without reducing the phase checks.
        if self.cols_per_epi_wg > self.tmem_ld_width:
            return self
        # NCU: the final barrier stalls K2 while store warps drain successive
        # query groups. Let MMA run ahead without shrinking the KV ring.
        depth = self.budgeted_umma_stages()
        if depth <= self.num_umma_stages:
            return self
        try:
            deeper = replace(self, num_umma_stages=depth)
        except TacticRejected:
            # The score planes and scale stages must also fit at CTA residency.
            return self
        return deeper if deeper.num_kv_stages == self.num_kv_stages else self

    @property
    def kv_producer_warps(self) -> int:
        return 1


@dataclass(frozen=True, kw_only=True)
class WorkloadKey:
    """Problem and layout coordinates of one candidate scorer launch."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # CuTe target name; None leaves the architecture open.
    arch: str | None = None
    # KV-lane writers per count segment; None when the scorer publishes no segments.
    count_segment_span: int | None = None
    # Epilogue math warpgroups along KV.
    epi_wg_kv: int | None = None
    # Epilogue math warpgroups along the query tile.
    epi_wg_q: int | None = None
    # Head dimension; None when the scorer fixes it.
    head_dim: int | None = None
    # Score math policy, e.g. relu_fast or relu_strict.
    math_mode: str | None = None
    # Count segments per query row in the publication arena.
    num_count_segments: int | None = None
    # Query heads per token.
    num_heads: int
    # Scorer family; "candidate" is the K2 scorer.
    scorer: str
    # Logical KV splits per query tile.
    split_kv: int | None = None
    # Query rows per scorer tile.
    tile_q: int | None = None


class TacticRejected(ValueError):
    """A tactic, config or binding that is not legal for the workload.

    Offer filters skip only this rejection. Any other exception raised while
    binding an offer is a bug and propagates.
    """


def validate_relu_alu_mask(
    count: int, period: int, slot_period: int = 0, heads: int | None = None
) -> None:
    """Validate the repeating head mask and optional KV slot period.

    With ``heads``, the period must divide the head count so that every query
    row repeats the same count-to-period ratio.
    """
    if (
        type(count) is not int
        or type(period) is not int
        or count % 2
        or period % 2
        or not 0 <= count <= period
        or bool(count) != bool(period)
    ):
        raise TacticRejected(
            "the ALU ReLU mask needs 0/0 or positive head pairs with count <= period"
        )
    if (
        type(slot_period) is not int
        or slot_period < 0
        or slot_period == 1
        or slot_period
        and not count
    ):
        raise TacticRejected(
            "the ALU ReLU slot period needs an enabled head mask and at least two slots"
        )
    if heads is not None and period and heads % period:
        raise TacticRejected("the ALU ReLU period must divide the head count")


class ScaleLoadSmemBudgetError(TacticRejected):
    """The scale-load ring exceeds the shared-memory budget."""


def schedule_skips_work_item_tail(sched: Optional[str]) -> bool:
    """Schedules whose tunable work units stop after their last live stage."""
    return sched in ("balanced", "clc")


def validate_decode_work_unit_geometry(tile_kv: int, min_work_unit: int) -> None:
    if (
        tile_kv <= 0
        or tile_kv & (tile_kv - 1)
        or not 0 < min_work_unit <= AttnScoreConfig.MAX_PAGED_WORK_UNIT
        or min_work_unit & (min_work_unit - 1)
    ):
        raise TacticRejected(
            "paged BALANCE requires a power-of-two stage and a power-of-two "
            f"minimum work unit no larger than {AttnScoreConfig.MAX_PAGED_WORK_UNIT} keys"
        )


def decode_request_work_unit(
    keys, query_tiles, num_sms, tile_kv, min_work_unit=0, index_type=int
):
    """Choose per-request boundary keys independently of the compiled stage loop.

    Five powers-of-two work thresholds admit 256 through 8192 keys. The
    integer adapter shares this rule between host planning and BALANCE. Units
    contain whole compiled loop quanta, preserving the page-gather alignment
    visible in the K2 SASS without changing its stage loop.
    """
    work = query_tiles * ((keys + 511) // 512)
    level = (
        index_type(work >= num_sms)
        + index_type(work >= 4 * num_sms)
        + index_type(work >= 16 * num_sms)
        + index_type(work >= 64 * num_sms)
        + index_type(work >= 256 * num_sms)
    )
    unit = index_type(256) << level
    minimum = tile_kv + index_type(min_work_unit > tile_kv) * (min_work_unit - tile_kv)
    return unit + index_type(unit < minimum) * (minimum - unit)


def decode_work_units_differ(unit_mask):
    """Power-of-two unit codes have multiple set bits only in a mixed-unit batch."""
    return (unit_mask & (unit_mask - 1)) != 0


def decode_work_unit_shift(work_unit: Int32) -> Int32:
    """Convert a validated power-of-two runtime work unit to a shift."""
    return Int32(31) - Int32(clz(Uint32(work_unit)))


def decode_load_bounded_work_unit(
    keys,
    query_tiles,
    num_sms,
    tile_kv,
    min_work_unit,
    prefix_start,
    prefix_end,
    total_steps,
    index_type=int,
):
    """Coarsen request cuts without exceeding the fixed schedule's CTA load."""
    proposed = decode_request_work_unit(
        keys, query_tiles, num_sms, tile_kv, min_work_unit, index_type
    )
    base = total_steps // num_sms
    extra = total_steps % num_sms
    load = base + index_type(extra > 0)
    last_key = prefix_end - 1
    last_key += index_type(last_key < 0) * -last_key
    pivot = extra * (base + 1)
    early = index_type(last_key < pivot)
    last = early * (last_key // (base + 1)) + (1 - early) * (
        extra + (last_key - pivot) // (base + index_type(base == 0))
    )
    last_cut = base * last + last - index_type(last >= extra) * (last - extra)
    slack = load - base - index_type(last < extra)
    selected = index_type(min_work_unit)
    # A stride dividing the load bounds every within-request interval. At
    # the request edge, the cut's rounding deficit must fit that CTA's slack;
    # rounding the following request's cut can only reduce this interval.
    for stride in (2, 4, 8, 16, 32):
        unit = min_work_unit * stride
        allowed = (
            (unit <= proposed)
            & (unit <= AttnScoreConfig.MAX_PAGED_WORK_UNIT)
            & (stride <= load // 4)
            & ((load & (stride - 1)) == 0)
            & (
                (last_cut < prefix_start)
                | (last_cut >= prefix_end)
                | (((last_cut - prefix_start) & (stride - 1)) <= slack)
            )
        )
        selected += index_type(allowed) * (unit - selected)
    return selected


class AttnScoreBindingEnvelope:
    """Supported serving capacities for the PrimsTS shortlist."""

    max_keys = 1 << 20
    decode_batch = 256
    decode_query_rows = 8
    prefill_query_rows = 8192

    @classmethod
    def validate_context(cls, keys: int) -> None:
        """Prefill and decode share one compressed-key limit."""
        if not 1 <= keys <= cls.max_keys:
            raise TacticRejected(
                f"PrimsTS shortlist supports 1 to {cls.max_keys} compressed keys"
            )


def attn_score_arch(capability) -> Optional[AttnScoreArch]:
    """The static arch of a ``(major, minor)`` compute capability: its exact
    entry, else the sm_100f family entry for SM10x, else None."""
    exact = AttnScoreArchitectures.targets.get(f"sm_{capability[0]}{capability[1]}a")
    if exact is not None:
        return exact
    return AttnScoreArchitectures.targets["sm_100f"] if capability[0] == 10 else None


@cache
def warn_untuned_attn_score(capability: tuple[int, int]) -> None:
    if capability == (10, 7):
        warnings.warn(
            "PrimsTS attention scoring is currently tuned only for B200/B300. "
            "Performance on sm_107a is untuned.",
            stacklevel=3,
        )


def is_sm100_family(arch: Optional[str]) -> bool:
    """Whether a resolved target shares the SM100 scheduling policies.

    SM107 retains its separate TMEM capacity and tuning policies.
    """
    return arch in ("sm_100f", "sm_103a")


if (
    AttnScoreConfig.ABI_FIELDS & AttnScoreConfig.TACTIC_FIELDS
    or (AttnScoreConfig.ABI_FIELDS | AttnScoreConfig.TACTIC_FIELDS)
    & AttnScoreConfig.ARCH_FIELDS
    or {field.name for field in fields(AttnScoreConfig)}
    != AttnScoreConfig.ABI_FIELDS
    | AttnScoreConfig.TACTIC_FIELDS
    | AttnScoreConfig.ARCH_FIELDS
):
    raise TypeError("AttnScoreConfig fields must belong to exactly one field group")


class CandidateBuffers(NamedTuple):
    """Host buffers of one candidate launch (see AttnScoreConfig.candidate_buffers)."""

    # int32 counts: banked row totals, global [rows, 2] reservations, or count
    # segment s in column 1 + s.
    counts: Tuple[int, ...]
    # Global reservations (column 1) must be zero before each launch.
    reset_reservations: bool
    # Records per count segment: the launch's segment_capacity argument.
    segment_capacity: int
    # int64 records; banked and global publication put eight header words first.
    values: Tuple[int, int]


def candidate_role_registers(
    key: WorkloadKey,
    *,
    store_warpgroup: bool,
    buffered_store: Optional[bool] = None,
    tmem_ld_width: int = 32,
    blocks_per_epi_wg: int = 1,
):
    """Register redistribution for the selected math/publication topology."""
    if not store_warpgroup:
        return 112, None, 32
    if key.epi_wg_kv == 1:
        groups = key.epi_wg_q
        registers_per_sm, threads_per_warpgroup = 65536, 4 * WARP_SIZE
        allocation_granularity, store_registers, specialized_registers = 8, 168, 32
        cap = registers_per_sm // (threads_per_warpgroup * (groups + 2))
        cap = cap // allocation_granularity * allocation_granularity
        math = min(
            store_registers,
            ((cap * (groups + 2) - store_registers - specialized_registers) // groups)
            // allocation_granularity
            * allocation_granularity,
        )
        if buffered_store is False:
            # SASS keeps cached query weights beside TMEM load destinations and
            # loop state when publication is explicitly unbuffered.
            columns = key.tile_q * key.num_heads // groups
            reduction_registers = 32
            live_registers = columns + min(columns, tmem_ld_width) + reduction_registers
            math = max(
                math,
                (live_registers + allocation_granularity - 1)
                // allocation_granularity
                * allocation_granularity,
            )
        return math, store_registers, specialized_registers
    if key.epi_wg_kv * key.epi_wg_q > 2:
        math, store, specialized = 80, 136, 24
    else:
        math, store, specialized = AttnScoreConfig.CANDIDATE_REGISTERS
    # SASS keeps page/scale addresses live across unrolled KV blocks. The
    # baseline covers four blocks; each extra block needs two 64-bit addresses.
    address_registers = 2 * (Int64.width // Int32.width)
    extra = max(0, blocks_per_epi_wg * key.epi_wg_kv - 4) * address_registers
    extra = (extra + 7) // 8 * 8
    store, specialized = store - extra, specialized + extra
    if store < 24 or specialized > 256:
        raise TacticRejected(
            "blocks per epilogue stream exceed the specialized/store register pool"
        )
    return math, store, specialized


def candidate_epi_wg(
    num_heads: int,
    head_dim: int,
    tile_q: int,
    split_kv: int,
    num_count_segments: int,
    count_segment_span: int,
    *,
    query_group_multiquery: bool = False,
    global_pooled: bool = False,
    query_warpgroups: Optional[int] = None,
    kv_streams: Optional[int] = None,
) -> Optional[Tuple[int, int]]:
    """Epilogue layout ``(epi_wg_kv, epi_wg_q)`` of a CANDIDATE launch, from
    its prepared tile and publication contract; None when no PrimsTS layout
    publishes that contract.

    One accumulator stage holds one KV block, with 128 KV-token lanes
    and mma_n columns (tile_q query rows x num_heads heads)::

                       | row 0 heads | row 1 heads | ... | row tile_q-1 |
        KV lanes   0-31|             |             |     |              |
        KV lanes  32-63|             |             |     |              |
        KV lanes  64-95|             |             |     |              |
        KV lanes 96-127|             |             |     |              |

    (2, 1): two KV streams, one query slice::

        KV blocks of a unit:  b0           b1           b2           b3
        math WG 0:            [all rows]                [all rows]
        math WG 1:                         [all rows]                [all rows]
        store WG: publishes both streams per row, to a segment per lane and
                  split (lane-local), or one segment per row and split (pooled)

    (1, 2): one KV stream, two query slices (illustrative topology)::

        KV blocks of a unit:  b0                   b1
        math WG 0:            [first half queries]  [first half queries]
        math WG 1:            [last half queries]   [last half queries]
        store WG: publishes each query's candidates; warp w owns KV lanes
                  32w..32w+31 and count segment w (span 32)

    The current query-group builder selects (1, 4): four query slices, with
    each math WG owning tile_q // 4 queries in every KV block.

    The query-interleaved drain can remap math lanes across query rows; the
    KV-lane labels above describe the accumulator, not every thread's work.
    """
    # The query-group tiling launches four math warpgroups, one per query row.
    # Its exact-halving test reads at most two weights per lane. The drain
    # consumes weights in groups of four columns.
    streams = 1 if kv_streams is None else kv_streams
    if streams not in (1, 2, 4):
        return None
    query_group_warpgroups = (
        4 // streams if query_warpgroups is None else query_warpgroups
    )
    if query_group_warpgroups not in (1, 2, 4):
        return None
    warps_per_warpgroup = 4
    checked_weights_per_lane = 2
    mma_n = tile_q * num_heads
    if (
        tile_q > 0
        and tile_q % query_group_warpgroups == 0
        and mma_n <= 256
        and 0 < num_heads <= WARP_SIZE * checked_weights_per_lane
        and num_heads % 4 == 0
        and (
            query_group_multiquery
            or (
                split_kv == 1
                and tile_q == query_group_warpgroups
                and mma_n // tile_q == WARP_SIZE * checked_weights_per_lane
            )
        )
        and (streams == 1 or split_kv == 1)
        and streams * query_group_warpgroups <= 4
        and (
            global_pooled
            or (
                (
                    num_count_segments == warps_per_warpgroup * split_kv * streams
                    or (
                        streams > 2
                        and num_count_segments == warps_per_warpgroup * split_kv
                    )
                )
                and count_segment_span == WARP_SIZE
            )
        )
    ):
        return streams, query_group_warpgroups
    if (global_pooled and not query_group_multiquery) or (
        count_segment_span,
        num_count_segments,
    ) in (
        (1, WARP_SIZE * split_kv),
        (128, split_kv),
    ):
        slices = 1 if query_warpgroups is None else query_warpgroups
        pooled_streams = 2 if kv_streams is None else streams
        if pooled_streams * slices > 4 or tile_q % slices:
            return None
        return pooled_streams, slices
    return None
