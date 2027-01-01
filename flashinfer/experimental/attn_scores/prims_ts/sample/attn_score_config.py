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

"""Static geometry and resource budgets for PrimsTS samplers."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from copy import copy
from dataclasses import InitVar, dataclass
from typing import ClassVar

from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.sample_count_policy import (
    sampler_reference_policy,
)
from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
    AttnScoreArch,
    AttnScoreArchitectures,
    AttnScoreConfig,
    TacticRejected,
    _tactic_field,
    validate_relu_alu_mask,
)
from flashinfer.experimental.attn_scores.prims_ts.attn_score_tasks import (
    _assign_task_warps,
)
from flashinfer.experimental.attn_scores.prims_ts.sample.gmem_out_resources import (
    ThresholdOutLayout,
)


def _sample_fields(cfg):
    return {
        field.name: getattr(cfg, field.name)
        for field in dataclasses.fields(cfg)
        if (field.name != "uniform_query_weight" or cfg.uniform_query_weight)
        and (field.name != "rescale_q" or cfg.rescale_q)
        and (field.name != "cluster_q" or cfg.cluster_q != 1)
        and (
            field.name not in ("fp16_rescale", "sample_limit", "sample_rank_sigma")
            or getattr(cfg, field.name) is not None
        )
    }


def _sample_scorer_name(cfg, parts, *, readable):
    """Finish a scorer name with a hash of the remaining static fields."""
    hidden = {
        name: value
        for name, value in _sample_fields(cfg).items()
        if name not in readable
        and (name not in ("relu_alu_count", "relu_alu_period") or value)
    }
    digest = hashlib.sha256(
        json.dumps(
            hidden, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("ascii")
    ).hexdigest()[:8]
    name = "_".join((*parts, f"c{digest}"))
    arch_bytes = max(len(arch) for arch in AttnScoreArchitectures.targets)
    suffix_bytes = 1 + arch_bytes + 1 + 64 + len(".o")
    if len(name.encode("ascii")) + suffix_bytes > 255:
        raise TacticRejected(
            "sample scorer variant name exceeds the 255-byte object filename "
            f"limit with architecture and SHA256 suffix: {name}"
        )
    return name


def _sample_warpgroups(threads):
    groups, warps = divmod(threads // WARP_SIZE, WARPS_PER_WARPGROUP)
    return f"wg{groups}r{warps}" if warps else f"wg{groups}"


def _sample_name_parts(prefix, tile, query, stages, threads, *suffix, extrema):
    """Return the K1 name tokens both sampler families share.

    ``tile`` is (heads, head dim, KV tile, MMA prefix, MMA N), ``query`` the
    optional query tile and work-item draws, ``stages`` the query, KV and
    accumulator stages, and ``suffix`` the loader, proposal, METADATA
    placement, math mode and page size. Each family appends its PDL tokens.
    """
    heads, head_dim, tile_kv, mma, mma_n = tile
    parts = [prefix, f"h{heads}", f"d{head_dim}", f"t{tile_kv}x{mma_n}"]
    parts += [f"{mma}x{mma_n}"]
    parts += [f"{t}{v}" for t, v in zip("qw", query, strict=True) if v is not None]
    parts += [f"qr{stages[0]}", f"kv{stages[1]}", f"u{stages[2]}"]
    loader, proposal, metadata, math_mode, page_size = suffix
    parts += [_sample_warpgroups(threads), loader, proposal, f"meta{metadata}"]
    parts += [f"m{math_mode.removeprefix('relu_')}", f"pg{page_size}"]
    return parts + ["ext"] if extrema else parts


def decode_sample_capacity(max_keys, top_k, spec=None):
    """Size a decode row's sample plane from its key capacity and TopK.

    Round ceil(32 * max_keys / top_k) up to a power of two in [512, 8192]
    and respect the optional per-window cap.
    """
    target = max(512, min(8192, (max_keys * 32 + top_k - 1) // top_k))
    capacity = 1 << (target - 1).bit_length()
    if spec is not None and spec.max_samples is not None:
        return min(capacity, spec._sample_limit)
    return capacity


def sample_proposal_token(proposal, parts=None, cluster_size=None):
    if proposal == "parallel_histogram":
        return f"histc{cluster_size}" if cluster_size else f"histp{parts}"
    return proposal


_CTA_SHARED_MEMORY_ALLOC_GRANULARITY = 256


@dataclass(frozen=True, kw_only=True)
class PipelineSampleConfig(AttnScoreConfig):
    """Key and proposal capacity shared by pipeline sample scorers."""

    # Capacity of the sampled-score plane.
    sample_capacity: int
    # Selected keys per logical query row.
    sample_top_k: int

    def _scorer_variant_name(
        self, *, threads, completion, proposal, metadata="sep", extrema=False, unit=None
    ):
        """Name a K1 pipeline specialization for symbols, cache files and reports.

        Grammar is ``indexer_samp_hH_dD_tTxN_mma[ws]MxN[_qQ][_wUNIT]_qrR_kvK_uU_wgG[rW]``
        followed by the loader, proposal, ``_metaS_mMODE_pgPAGE`` and optional
        ``_ext_pdl_causal``, ending in ``_cHASH``. H/D are heads and head dimension.
        T/M are the KV stage and physical MMA key widths, N is the padded MMA
        width, and ``mmaws`` indicates collector reuse. Q is the query tile size.
        UNIT is the draw count for a partial work item. R/K/U count query, KV
        and accumulator stages. G/W are whole warpgroups and any remaining warps. Loaders are g4 (TMA gather4), cpasyncwg (wait
        groups) and cpasyncmb (mbarrier). Proposals are serial, hist (CTA-local),
        histpPARTS, histcCLUSTER or standalone. S is inline or sep.
        PAGE is physical page size, with zero for contiguous prefill. HASH is the
        first eight SHA256 hex digits of sorted compact JSON over the remaining
        static config fields. CuTe DSL supplies the device prefix and mangles
        argument types. The cache appends architecture and compile identity.
        """
        from flashinfer.experimental.attn_scores.prims_ts.tmem_acc_resources import (
            _reuse_q_collectors,
        )

        mma = ("mmaws" if _reuse_q_collectors(self) else "mma") + str(self.mma_m)
        loader = {"tma": "g4", "wait_group": "cpasyncwg", "mbarrier": "cpasyncmb"}
        tile = (self.num_heads, self.head_dim, self.tile_kv, mma, self.padded_mma_n)
        stages = (self.num_q_stages, self.num_kv_stages, self.num_umma_stages)
        suffix = (
            loader[completion],
            proposal,
            metadata,
            self.math_mode,
            self.page_size,
        )
        query = (self.tile_q if self.tile_q > 1 else None, unit)
        parts = _sample_name_parts(
            "indexer_samp", tile, query, stages, threads, *suffix, extrema=extrema
        )
        if self.pdl:
            parts.append("pdl")
        if self.causal_bounds:
            parts.append("causal")
        return _sample_scorer_name(
            self,
            parts,
            readable=(
                "num_heads",
                "head_dim",
                "tile_kv",
                "mma_m",
                "tile_q",
                "num_q_stages",
                "num_kv_stages",
                "num_umma_stages",
                "math_mode",
                "page_size",
                "pdl",
                "causal_bounds",
                "sample_gather_completion",
                "sample_unit_tokens",
                "sample_proposal_name",
                "sample_metadata",
                "sample_extrema",
            ),
        )


@dataclass(frozen=True, kw_only=True)
class PrefillSampleConfig(PipelineSampleConfig):
    """Dense sample-output ABI and the reference sampler's proposal policy."""

    # Whether a query group draws from one common domain.
    sample_common_domain: bool
    # Explicit draw count selected by the reference policy.
    sample_count_override: int
    # Reference sampler's target coverage for threshold selection.
    sample_coverage: int
    # Use the DSV4 reference draw policy.
    sample_dsv4: bool
    # Extend the sample policy for short rows.
    sample_extend_short: bool
    # Fixed draw count selected by the reference policy.
    sample_fixed: int
    # Optional power-of-two ceiling on adaptive draws.
    sample_limit: int | None = None
    # Persistent scorer CTA slots per SM.
    sample_occupancy_multiplier: int = 2
    # Storage type of sampled scores.
    sample_output_dtype: str = "float32"
    # Whether the prefill sampler uses parallel proposal work.
    sample_parallel_proposal: bool
    # Reference proposal's rank margin in standard deviations.
    sample_rank_sigma: float
    # Use shape-derived sample counts.
    sample_shape_keys: bool
    # Reference proposal's threshold margin in standard deviations.
    sample_sigma: float

    def __post_init__(self):
        if self.mma_m != self.tile_kv:
            raise TacticRejected("sample scoring requires mma_m == tile_kv")
        if self.math_registers is None:
            object.__setattr__(self, "math_registers", 104)
        if self.specialized_registers is None:
            object.__setattr__(
                self,
                "specialized_registers",
                min(64, self.sample_specialized_register_limit),
            )
        super().__post_init__()
        if self.specialized_registers > self.sample_specialized_register_limit:
            raise TacticRejected(
                "sample gather and math roles exceed the CTA register pool"
            )
        if (
            self.tile_kv != 128
            or self.epi_wg_kv != 1
            or self.split_kv != 1
            or self.sched != "grid_stride"
            or self.has_store_wg
            or self.global_pooled
            or self.banked_candidates
            or self.publish_pipeline
            or self.sample_capacity < 128
            or self.sample_capacity % 128
        ):
            raise TacticRejected(
                "sample scoring requires M128 stages, one stream, grid-stride query tiles and a complete sample arena"
            )

        if (
            type(self.sample_occupancy_multiplier) is not int
            or self.sample_occupancy_multiplier <= 0
        ):
            raise TacticRejected(
                "sample occupancy multiplier must be a positive integer"
            )
        if self.sample_output_dtype != "float32":
            raise TacticRejected("sample scoring requires FP32 sample outputs")
        reference_policy = sampler_reference_policy({"num_heads": self.num_heads})
        if self.sample_dsv4 and (
            self.sample_shape_keys
            or not self.sample_parallel_proposal
            or not reference_policy["parallel_proposal"]
        ):
            raise TacticRejected(
                "dsv4 requires the reference parallel individual-key policy"
            )
        if self.sample_common_domain and (
            not self.sample_dsv4 or self.sample_shape_keys
        ):
            raise TacticRejected("common-domain sampling requires dsv4 individual keys")
        if (
            self.sample_shape_keys != reference_policy["shape_keys"]
            or self.sample_parallel_proposal != reference_policy["parallel_proposal"]
            or self.sample_coverage != reference_policy["coverage"]
        ):
            raise TacticRejected(
                "sample flags must match the reference query-tile geometry"
            )
        if any(
            value < 0 or value % self.tile_kv
            for value in (self.sample_fixed, self.sample_count_override)
        ):
            raise TacticRejected(
                "fixed sample counts must be nonnegative complete sample stages"
            )
        if self.sample_fixed > self.sample_capacity or (
            self.sample_count_override
            and self.sample_count_override != self.sample_fixed
        ):
            raise TacticRejected(
                "sample overrides must match the fixed count and fit the arena"
            )

    @property
    def sample_copy_warps(self):
        return self.mma_m // WARP_SIZE

    @property
    def sample_threads(self):
        return (
            self.num_epi_wg + 1
        ) * WARPS_PER_WARPGROUP * WARP_SIZE + self.sample_copy_warps * WARP_SIZE

    @property
    def sample_register_cap(self):
        return min(96, (65536 // self.sample_threads) // 8 * 8)

    @property
    def sample_specialized_register_limit(self):
        math_threads = self.num_epi_wg * WARPS_PER_WARPGROUP * WARP_SIZE
        pool = self.sample_register_cap * self.sample_threads
        return (
            (pool - self.math_registers * math_threads)
            // (self.sample_threads - math_threads)
            // 8
            * 8
        )

    @property
    def shared_sample_cols(self) -> int:
        # One fixed draw tile fits in the retained prefix consumed by K3.
        if (
            self.sample_fixed == self.tile_kv
            and self.sample_limit is None
            and not self.sample_parallel_proposal
            and self.sample_fixed <= ThresholdOutLayout.retained_scores
        ):
            return self.sample_fixed
        return 0

    @property
    def smem_bytes(self):
        return (
            super().smem_bytes
            + ThresholdOutLayout.storage_bytes(
                self.tile_q, self.sample_parallel_proposal
            )
            + self.tile_q * self.shared_sample_cols * ThresholdOutLayout.word_bytes
        )

    @property
    def variant_name(self):
        return self._scorer_variant_name(
            threads=self.sample_threads,
            completion="tma",
            proposal="hist" if self.sample_parallel_proposal else "serial",
        )


def _proposal_warp_choices(proposal):
    if proposal in ("parallel_histogram", "reference"):
        return (WARPS_PER_WARPGROUP, 2 * WARPS_PER_WARPGROUP, 4 * WARPS_PER_WARPGROUP)
    return (WARPS_PER_WARPGROUP,)


def _validate_max_ctas_options(options, *, allow_unset=False):
    """Validate shared scorer options before or after binding the defaults."""
    proposal = getattr(options, "proposal", "reference")
    for name, choices in (
        ("gather_completion", ("wait_group", "mbarrier")),
        ("gather_bytes", (4, 8, 16)),
        ("gather_warps", (1, 2, 4)),
        ("proposal_warps", _proposal_warp_choices(proposal)),
        ("pdl_trigger", ("early", "score_complete", "proposal_complete")),
        ("num_kv_stages", (1, 2, 3, 4, 8)),
        ("num_umma_stages", (1, 2, 4)),
    ):
        value = getattr(options, name)
        if allow_unset and value is None:
            continue
        if value not in choices:
            raise TacticRejected(f"max_ctas sampler {name} must be one of {choices}")
    tile_q = options.tile_q
    next_n = getattr(options, "next_n", None)
    if tile_q is not None and (
        not options.row_aligned
        or getattr(options, "score_tile_extrema", False)
        or (next_n is not None and (next_n <= 1 or not 1 <= tile_q <= next_n))
    ):
        raise TacticRejected("sampler tile_q requires aligned multi-row scoring")


@dataclass(frozen=True, kw_only=True)
class SampleConfigMaxCtas:
    head_dim: ClassVar[int] = 128
    min_tmem_columns: ClassVar[int] = 32
    # A gather warpgroup and one scheduler warp.
    threads: ClassVar[int] = (WARPS_PER_WARPGROUP + 1) * WARP_SIZE
    # The gather4 scorer is qualified down to this 4-CTA register cap.
    min_four_cta_registers: ClassVar[int] = 96

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # ---------------------------------------------------------------------------
    # ABI
    # ---------------------------------------------------------------------------
    # FP16 accumulation: None uses FP32; False skips Q rescale (unit k_scale); True scales Q by 2^-9.
    fp16_rescale: bool | None = dataclasses.field(default=None, repr=False)
    # Query heads per token.
    heads: int
    # K1 implementation name; always "max_ctas" here.
    implementation: str = "max_ctas"
    # Score math policy: relu_fast or relu_strict.
    math_mode: str
    # Query rows per request (MTP rows).
    next_n: int
    # Tokens per KV page.
    page_size: int
    # The compiled K1 waits on PDL before reading its inputs.
    pdl: bool = False
    # CTAs per cluster of the histogram proposal; None runs it unclustered.
    proposal_cluster_size: int | None = None
    # Optional power-of-two ceiling on adaptive draws.
    sample_limit: int | None = None
    # Bounds come from METADATA ("sep") or K1 computes them ("inline").
    sample_metadata: str = "sep"
    # Explicit proposal margin, independent of the scorer schedule.
    sample_rank_sigma: float | None = None
    # Scorer CTAs (grid slots) that partition the sample plane.
    score_slots: int
    # Selected keys per query row.
    top_k: int
    # Apply one runtime scalar head weight after the ReLU sum.
    uniform_query_weight: bool = dataclasses.field(default=False, repr=False)

    # ---------------------------------------------------------------------------
    # Tuned tactic
    # ---------------------------------------------------------------------------
    # Reference proposal keeps the row's scores in registers across its range pass.
    cache_proposal_scores: bool = False
    # Bytes copied per lane by max_ctas cp.async gathers.
    gather_bytes: int = _tactic_field(16)
    # Wait-group or mbarrier completion for async gathers.
    gather_completion: str = _tactic_field("wait_group")
    # Sample tiles prefetched ahead by the max_ctas scorer.
    gather_lookahead: int = _tactic_field(0)
    # Warps that gather sampled keys.
    gather_warps: int = _tactic_field(WARPS_PER_WARPGROUP)
    # Number of stages in the key ring.
    num_kv_stages: int = _tactic_field(1)
    # Number of accumulator stages.
    num_umma_stages: int = _tactic_field(2)
    # max_ctas scorer prologue policy for the PDL acquire.
    pdl_prologue: bool = _tactic_field(False)
    # Point at which the scorer signals dependent launch.
    pdl_trigger: str = _tactic_field("early")
    # Warps per CTA in a wide threshold proposal.
    proposal_warps: int = _tactic_field(WARPS_PER_WARPGROUP)
    # Leading heads in each period that use the ALU ReLU.
    relu_alu_count: int = _tactic_field(0)
    # Head period of the ALU ReLU mask; zero disables it.
    relu_alu_period: int = _tactic_field(0)
    # Keep max_ctas scoring work aligned to request rows.
    row_aligned: bool = _tactic_field(False)
    # Share computed sample bounds across scorer warps.
    shared_sample_bounds: bool = _tactic_field(False)
    # Query rows per score tile.
    tile_q: int | None = _tactic_field(None)
    # A paged binding can choose the loader unless a tactic fixes it.
    tma_gather: bool = _tactic_field(False)

    # ---------------------------------------------------------------------------
    # Architecture
    # ---------------------------------------------------------------------------
    # Target hardware capacities for register and TMEM residency checks.
    arch: InitVar[AttnScoreArch] = AttnScoreArchitectures.default
    # Candidate cap for the gather4 scorer, subject to a spill-free compile.
    scorer_register_cap: int | None = dataclasses.field(init=False, default=None)
    # Per-CTA shared-memory budget the layout is validated against; not stored.
    smem_capacity: InitVar[int]

    def __post_init__(self, arch, smem_capacity):
        if self.sample_metadata not in ("sep", "inline"):
            raise TacticRejected("max_ctas sampler METADATA is sep or inline")
        if self.heads < 4 or self.heads % 4 or self.heads > 64:
            raise TacticRejected("sample heads must be a multiple of four in [4,64]")
        if self.page_size not in (32, 64, 128) or self.next_n < 1 or self.top_k < 1:
            raise TacticRejected("invalid paged sample geometry")
        if type(self.uniform_query_weight) is not bool:
            raise TacticRejected("uniform_query_weight must be bool")
        if self.math_mode not in ("relu_fast", "relu_strict"):
            raise TacticRejected("sample math_mode must be relu_fast or relu_strict")
        validate_relu_alu_mask(
            self.relu_alu_count, self.relu_alu_period, heads=self.heads
        )
        if self.relu_alu_count and self.math_mode != "relu_fast":
            raise TacticRejected("the ALU ReLU mask needs relu_fast")
        _validate_max_ctas_options(self)
        if self.tma_gather and self.gather_warps != WARPS_PER_WARPGROUP:
            raise TacticRejected("max_ctas TMA gather4 requires four gather warps")
        if not 0 <= self.gather_lookahead < self.num_kv_stages:
            raise TacticRejected(
                "sample gather_lookahead must be smaller than the KV ring"
            )
        if self.score_slots < 1:
            raise TacticRejected("sample slots must be positive")
        if self.shared_sample_bounds and not self.request_aligned:
            raise TacticRejected("shared sample bounds require request-aligned scoring")
        if self.request_aligned:
            if self.mma_n > 256:
                raise TacticRejected("sampler tile_q exceeds 256 MMA columns")
            if self.mma_n * self.num_umma_stages > 512:
                raise TacticRejected("shared sample accumulators exceed TMEM")
            if not self.shared_tiles_fit(
                self.next_n,
                self.tile_q,
                self.mma_n,
                self.num_kv_stages,
                self.num_umma_stages,
                smem_capacity,
                query_columns=self.query_columns,
            ):
                raise TacticRejected("shared sample query and key tiles exceed SMEM")
        if not (self.can_stage_scales and self.needs_scale_cap):
            return
        # Wide multi-stage drains stage scales only with four resident CTAs.
        staged_scale_smem = (
            (self.num_kv_stages * 128 + self.mma_n) * self.head_dim
            + 128 * 4 * (self.gather_lookahead + 1)
            + 1024
        )
        if (
            4 * self.num_tmem_cols > arch.tmem_columns
            or 4 * staged_scale_smem > smem_capacity
        ):
            return
        granularity = arch.register_granularity
        budget = arch.registers_per_sm // (4 * self.threads)
        cap = budget // granularity * granularity
        if cap >= self.min_four_cta_registers:
            object.__setattr__(self, "scorer_register_cap", cap)

    @property
    def can_stage_scales(self):
        return (
            self.tma_gather and not self.request_aligned and self.gather_lookahead == 1
        )

    @property
    def needs_scale_cap(self):
        return self.num_umma_stages > 1 and self.mma_n > 32

    def with_scorer_spill_check(self, spill_free):
        if spill_free or self.scorer_register_cap is None:
            return self
        cfg = copy(self)
        object.__setattr__(cfg, "scorer_register_cap", None)
        return cfg

    @classmethod
    def tmem_allocation(cls, mma_columns, umma_stages):
        used = mma_columns * umma_stages
        return max(cls.min_tmem_columns, 1 << (used - 1).bit_length())

    @property
    def num_tmem_cols(self) -> int:
        return self.tmem_allocation(self.mma_n, self.num_umma_stages)

    @property
    def query_columns(self):
        return self.padded_heads(self.heads)

    @staticmethod
    def padded_heads(heads):
        return max(8, 1 << (heads - 1).bit_length())

    @property
    def request_aligned(self):
        return self.tile_q is not None

    @classmethod
    def query_group_size(cls, heads, next_n):
        return min(next_n, 256 // cls.padded_heads(heads))

    @classmethod
    def shared_tiles_fit(
        cls,
        next_n,
        tile_q,
        mma_n,
        kv_stages,
        umma_stages,
        smem_capacity,
        *,
        query_columns=None,
    ):
        key_bytes = kv_stages * 128 * 128
        groups = (next_n + tile_q - 1) // tile_q
        if query_columns is None:
            # Q1 planning retains its existing reserve.
            return (
                key_bytes
                + mma_n * groups * (128 + 4)
                + 16 * (kv_stages + umma_stages)
                + 256
                <= smem_capacity
            )
        stride = cls._query_group_stride(next_n, tile_q, groups)
        query_bytes = (mma_n + (groups - 1) * stride * query_columns) * 128
        weight_bytes = next_n * query_columns * 4
        # The ring barriers and TMEM address precede the SW128-aligned tiles.
        state_bytes = 16 * (kv_stages + umma_stages) + 4
        smem_bytes = (
            key_bytes + query_bytes + weight_bytes + (state_bytes + 127) // 128 * 128
        )
        # Residency uses the hardware's rounded per-CTA SMEM allocation.
        granularity = _CTA_SHARED_MEMORY_ALLOC_GRANULARITY
        return (
            smem_bytes + granularity - 1
        ) // granularity * granularity <= smem_capacity

    @property
    def mma_n(self):
        return (
            self.query_columns * self.tile_q
            if self.request_aligned
            else max(8, self.heads)
        )

    @property
    def groups_per_request(self):
        return (
            (self.next_n + self.tile_q - 1) // self.tile_q
            if self.request_aligned
            else 1
        )

    @property
    def query_group_stride(self):
        """Return the row stride of a request-aligned query group."""
        return self._query_group_stride(
            self.next_n, self.tile_q, self.groups_per_request
        )

    @staticmethod
    def _query_group_stride(next_n, tile_q, groups):
        # With two groups, end the second operand at the last live row.
        return next_n - tile_q if groups == 2 else tile_q

    def query_group_publish_offsets(self, group):
        """Return the half-open range of offsets owned by this group."""
        group_start = group * self.query_group_stride
        first = group * self.tile_q - group_start
        last = min(self.tile_q, self.next_n - group_start)
        return first, last

    @property
    def variant_name(self):
        """Use the K1 grammar, marked ``max_ctas`` before the hash like K2's flag tokens.

        The name reads ``indexer_samp_hH_d128_t128xN_mma128xN[_qQ]_qr1_kvK_uU_wgG``
        followed by the loader, proposal, ``_metaS_mMODE_pgPAGE`` and optional
        ``_ext``. With PDL, the trigger token is pdlearly, pdlscore or pdlproposal,
        followed by pdlpro when query prefetch runs before the dependency wait.
        ``_max_ctas`` and ``_cHASH`` close the name. The proposal token is
        refsep, histpPARTS or histcCLUSTER; the device method supplies
        ``kernel_cutlass_primsts_`` as it does for K2's ``indexer_cand_`` names.
        """
        loader = (
            "g4"
            if self.tma_gather
            else {"wait_group": "cpasyncwg", "mbarrier": "cpasyncmb"}[
                self.gather_completion
            ]
        )
        proposal = sample_proposal_token(
            getattr(self, "proposal", "refsep"),
            getattr(self, "proposal_ctas", None),
            self.proposal_cluster_size,
        )
        tile = (self.heads, 128, 128, "mma128", self.mma_n)
        query = (self.tile_q if self.request_aligned else None, None)
        stages = (1, self.num_kv_stages, self.num_umma_stages)
        suffix = (
            loader,
            proposal,
            self.sample_metadata,
            self.math_mode,
            self.page_size,
        )
        parts = _sample_name_parts(
            "indexer_samp",
            tile,
            query,
            stages,
            self.threads,
            *suffix,
            extrema=getattr(self, "score_tile_extrema", False),
        )
        if self.pdl:
            parts.append("pdl" + self.pdl_trigger.removesuffix("_complete"))
            if self.pdl_prologue:
                parts.append("pdlpro")
        parts.append("max_ctas")
        readable = {
            "heads",
            "score_slots",
            "tile_q",
            "num_kv_stages",
            "num_umma_stages",
            "math_mode",
            "page_size",
            "tma_gather",
            "gather_completion",
            "proposal",
            "proposal_ctas",
            "score_tile_extrema",
            "pdl",
            "sample_metadata",
            "proposal_cluster_size",
            "scorer_register_cap",
        }
        if not self.shared_sample_bounds:
            readable.add("shared_sample_bounds")
        if not self.cache_proposal_scores:
            readable.add("cache_proposal_scores")
        return _sample_scorer_name(self, parts, readable=readable)


@dataclass(frozen=True)
class ParallelSampleConfigMaxCtas(SampleConfigMaxCtas):
    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Threshold proposal kind; parallel_histogram splits the histogram across CTAs.
    proposal: str = "parallel_histogram"
    # CTAs per row in the parallel histogram proposal.
    proposal_ctas: int = 8


@dataclass(frozen=True)
class ParallelSampleExtremaConfigMaxCtas(ParallelSampleConfigMaxCtas):
    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # The scorer records per-tile score extrema so the proposal skips its range pass.
    score_tile_extrema: bool = True


_PROPOSAL_CACHED_SCORES_PER_THREAD = 16


_MAX_REFERENCE_PROPOSAL_WARPS = 4 * WARPS_PER_WARPGROUP


@dataclass(frozen=True, kw_only=True)
class DecodeSampleConfig(PipelineSampleConfig):
    """Paged scorer pipeline and its sampled-output ABI."""

    # Capacity of the sampled-score plane.
    sample_capacity: int = 2048
    # Warps gathering sampled keys.
    sample_copy_warps: int = 4
    # Whether scoring emits per-tile extrema.
    sample_extrema: bool = False
    # Synchronization used by the sampled-key copies.
    sample_gather_completion: str = "wait_group"
    # The pipeline sampler always builds its own schedule.
    sample_metadata: str = "inline"
    # Query rows per request.
    sample_next_n: int = 1
    # Optional power-of-two ceiling on adaptive draws.
    sample_limit: int | None = None
    # Threshold proposal implementation name.
    sample_proposal_name: str = "serial"
    # Explicit proposal margin, independent of the scorer schedule.
    sample_rank_sigma: float | None = None
    # Emit the sample plane for a separate proposal kernel.
    sample_separate_proposal: bool = False
    # Selected keys per logical query row.
    sample_top_k: int = 512
    # Draws per pipeline stage when below a full tile.
    sample_unit_tokens: int | None = None

    def __post_init__(self):
        super().__post_init__()
        width = self.sample_capacity
        if width < 1 or width & (width - 1):
            raise TacticRejected(
                "paged pipeline sampling requires a power-of-two plane width"
            )

    @property
    def prepared_sample_ranges(self) -> bool:
        return True

    @property
    def reverse_q(self) -> bool:
        return False

    @property
    def variant_name(self):
        warps = _assign_task_warps(
            self.epi_wg_q,
            self.epi_wg_kv,
            self.has_store_wg,
            self.publish_pipeline,
            load_sfk=self.k_scale_load_role == "load",
        )
        return self._scorer_variant_name(
            threads=warps.threads + self.sample_copy_warps * WARP_SIZE,
            completion=self.sample_gather_completion,
            proposal=self.sample_proposal_name,
            metadata=self.sample_metadata,
            extrema=self.sample_extrema,
            unit=self.sample_unit_tokens,
        )

    @property
    def samples_per_stage(self):
        return (
            self.tile_kv if self.sample_unit_tokens is None else self.sample_unit_tokens
        )

    @property
    def samples_per_work_item(self):
        return self.samples_per_stage * self.stage_unroll
