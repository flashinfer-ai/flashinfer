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

"""Sampling tactics for the attention-score chain."""

from __future__ import annotations

import dataclasses
from functools import partial

from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP

from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
    TacticRejected,
    is_sm100_family,
    validate_relu_alu_mask,
)
from flashinfer.experimental.attn_scores.prims_ts.attn_score_math import (
    ATTN_SCORE_TILING,
)

from ..attn_score_tactics import _with_config_overrides
from .attn_score_config import SampleConfigMaxCtas, _proposal_warp_choices


_GATHER_DEPTH_UNSET = object()
GATHER_DEPTH_REMOVED = "gather_depth was removed; use num_kv_stages"


@dataclasses.dataclass(frozen=True, kw_only=True)
@partial(_with_config_overrides, config=SampleConfigMaxCtas)
class SamplerTactic:
    """Scheduling overrides for PrimsTS sample scoring and proposal."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Allow scoring without accumulator overlap.
    allow_serial_accumulator: bool = False
    # PrimsTS provider in serialized offers.
    backend: str = "primsts"
    # Scoring CTAs assigned per row.
    cta_shards: int | None = None
    # Scale the parallel scoring grid by the SM count.
    ctas_per_sm: int | None = None
    # Constructor-only diagnostic for the retired alias.
    gather_depth: dataclasses.InitVar[object] = _GATHER_DEPTH_UNSET
    # PrimsTS scorer implementation, pipeline or max_ctas.
    implementation: str = "pipeline"
    # Sampled keys per scoring work item, resolved for the launch.
    kv_per_work_item: int | None = dataclasses.field(
        default=None, metadata={"launch": True}
    )
    # Automatic or parallel scoring.
    mode: str = "auto"
    # Warpgroups performing score math.
    num_epi_wg: int | None = None
    # Number of stages in the query ring.
    num_q_stages: int | None = None
    # max_ctas scorer prologue policy for the PDL acquire.
    pdl_prologue: str | None = None
    # Algorithm that proposes the admission threshold.
    proposal: str = "reference"
    # CTAs in a clustered histogram proposal.
    proposal_cluster_size: int | None = None
    # Histogram partitions per row in the parallel proposal.
    proposal_ctas: int | None = None
    # Keep max_ctas scoring work aligned to request rows.
    row_aligned: bool = False
    # Live draws per MMA stage when using a masked partial tile.
    samples_per_stage: int | None = None
    # Schedule placement. None lets the binding pick inline or written bounds.
    sched_mode: str | None = None
    # Emit per-tile score extrema for histogram proposal.
    score_tile_extrema: bool = False
    # Stages in one compiled pipeline iteration.
    stage_unroll: int | None = None
    # Sampled keys per score tile.
    tile_kv: int | None = None

    def __post_init__(self, gather_depth):
        if gather_depth is not _GATHER_DEPTH_UNSET:
            raise TacticRejected(GATHER_DEPTH_REMOVED)
        if self.implementation not in ("pipeline", "max_ctas"):
            raise TacticRejected("sampler implementation must be pipeline or max_ctas")
        if self.pdl_prologue not in (None, "local", "metadata"):
            raise TacticRejected("sampler pdl_prologue must be local or metadata")
        if self.pdl_trigger not in (
            None,
            "early",
            "score_complete",
            "proposal_complete",
        ):
            raise TacticRejected(
                "sampler pdl_trigger must be early, score_complete or proposal_complete"
            )
        if type(self.allow_serial_accumulator) is not bool:
            raise TacticRejected("sampler allow_serial_accumulator must be boolean")
        if type(self.row_aligned) is not bool:
            raise TacticRejected("sampler row_aligned must be boolean")
        if type(self.score_tile_extrema) is not bool:
            raise TacticRejected("sampler score_tile_extrema must be boolean")
        if (
            self.shared_sample_bounds is not None
            and type(self.shared_sample_bounds) is not bool
        ):
            raise TacticRejected(
                "sampler shared_sample_bounds must be a boolean or None"
            )
        if self.tma_gather is not None and type(self.tma_gather) is not bool:
            raise TacticRejected("sampler tma_gather must be a boolean or None")
        if self.backend != "primsts":
            raise TacticRejected("sampler tactics require the PrimsTS backend")
        if self.sched_mode not in (
            None,
            "inline_balanced",
            "balanced",
            "regular",
        ):
            raise TacticRejected(
                f"invalid sampler sched_mode {self.sched_mode!r}; expected "
                "inline_balanced, balanced, regular or None"
            )
        if self.mode not in ("auto", "parallel"):
            raise TacticRejected("sampler mode must be auto or parallel")
        if self.proposal not in (
            "reference",
            "standalone",
            "parallel_histogram",
        ):
            raise TacticRejected(
                "sampler proposal must be reference, standalone or parallel_histogram"
            )
        if self.proposal != "parallel_histogram" and self.proposal_ctas is not None:
            raise TacticRejected("proposal_ctas requires parallel_histogram")
        if self.gather_completion not in (None, "wait_group", "mbarrier"):
            raise TacticRejected(
                "sampler gather_completion must be wait_group or mbarrier"
            )
        if self.tma_gather and self.gather_completion is not None:
            raise TacticRejected(
                "sampler tma_gather cannot be combined with gather_completion"
            )
        validate_relu_alu_mask(
            0 if self.relu_alu_count is None else self.relu_alu_count,
            0 if self.relu_alu_period is None else self.relu_alu_period,
        )
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if (
                field.name
                not in (
                    "allow_serial_accumulator",
                    "backend",
                    "gather_completion",
                    "implementation",
                    "mode",
                    "pdl_prologue",
                    "pdl_trigger",
                    "proposal",
                    "relu_alu_count",
                    "relu_alu_period",
                    "row_aligned",
                    "sched_mode",
                    "score_tile_extrema",
                    "shared_sample_bounds",
                    "tma_gather",
                )
                and value is not None
            ):
                if field.name == "gather_lookahead":
                    if type(value) is not int or value < 0:
                        raise TacticRejected(
                            "sampler gather_lookahead must be nonnegative"
                        )
                elif type(value) is not int or value <= 0:
                    raise TacticRejected(
                        f"sampler {field.name} must be a positive integer"
                    )
        if self.proposal_ctas is not None and (
            self.proposal_ctas > 32 or self.proposal_ctas & (self.proposal_ctas - 1)
        ):
            raise TacticRejected(
                "sampler proposal_ctas must be a power of two at most 32"
            )
        if self.proposal_cluster_size not in (None, 8, 16):
            raise TacticRejected("sampler proposal cluster size must be 8 or 16")
        if self.proposal_cluster_size is not None and self.proposal_ctas not in (
            None,
            self.proposal_cluster_size,
        ):
            raise TacticRejected("proposal_ctas must match the proposal cluster size")
        if self.cta_shards is not None and self.ctas_per_sm is not None:
            raise TacticRejected("choose sampler cta_shards or ctas_per_sm")

    def validate_decode_proposal_cluster(self, *, arch, sample_capacity):
        if self.proposal_cluster_size is None:
            return
        if not is_sm100_family(arch):
            raise TacticRejected("sampler proposal clusters require the SM100 family")
        if sample_capacity < 512:
            raise TacticRejected("sampler proposal clusters require at least 512 draws")

    def validate_decode_gather4(
        self, *, arch, head_dim, page_size, smem_capacity, num_pages, rows, next_n
    ):
        """Check the packed source and warp geometry for a gather4 launch."""
        if not (is_sm100_family(arch) or arch == "sm_100a"):
            raise TacticRejected("paged gather4 requires PrimsTS on the SM100 family")
        if next_n < 1 or rows % next_n:
            raise TacticRejected("paged gather4 requires complete query groups")
        page_bytes = page_size * (head_dim + 4)
        if head_dim != 128 or page_bytes <= 0 or page_bytes % head_dim:
            raise TacticRejected(
                "paged gather4 requires a whole number of 128-byte rows per page"
            )
        # The max_ctas and pipeline K rings start at a 128-byte aligned
        # address or better, and their key offsets are whole rows.
        tile_rows = ATTN_SCORE_TILING.mma_m
        if smem_capacity <= head_dim * tile_rows:
            raise TacticRejected("paged gather4 needs shared memory for a key stage")

        warps = self.gather_warps or WARPS_PER_WARPGROUP
        if self.implementation == "max_ctas" and warps != WARPS_PER_WARPGROUP:
            raise TacticRejected("max_ctas TMA gather4 requires four gather warps")
        rows_per_warp, remainder = divmod(tile_rows, warps)
        if remainder or not 4 <= rows_per_warp <= WARP_SIZE or rows_per_warp % 4:
            raise TacticRejected(
                "paged gather4 requires 4 to 32 rows per warp in groups of 4"
            )
        live_rows = self.samples_per_stage or tile_rows
        live_warps = (live_rows + rows_per_warp - 1) // rows_per_warp
        if 2 * live_warps <= warps:
            raise TacticRejected(
                "paged gather4 requires live rows for a majority of gather warps"
            )

        if (
            num_pages is not None
            and not 0 < num_pages * (page_bytes // head_dim) <= 1 << 31
        ):
            raise TacticRejected(
                "paged gather4 pool exceeds the signed row-coordinate range"
            )

    def key(self):
        # Preserve the PrimsTS offer identity when its backend is implicit.
        return tuple(
            (f.name, getattr(self, f.name))
            for f in dataclasses.fields(self)
            if f.name == "backend" or getattr(self, f.name) != f.default
        )

    def validate_backend(self, phase):
        if phase not in ("prefill", "decode"):
            raise TacticRejected("sampler phase must be prefill or decode")
        if self.proposal_cluster_size is not None and (
            phase != "decode" or self.proposal != "parallel_histogram"
        ):
            raise TacticRejected(
                "sampler proposal clusters require PrimsTS decode histograms"
            )
        if self.sched_mode is not None and phase != "decode":
            raise TacticRejected("sampler sched_mode requires paged decode")
        max_ctas = self.implementation == "max_ctas"
        if self.tma_gather and phase != "decode":
            raise TacticRejected("TMA gather4 requires PrimsTS decode sampling")
        if max_ctas and phase != "decode":
            raise TacticRejected(
                "max_ctas implementation requires PrimsTS decode sampling"
            )
        if self.tile_q is not None and not max_ctas:
            raise TacticRejected("sampler tile_q requires max_ctas scoring")
        if self.row_aligned and (not max_ctas or self.cta_shards is None):
            raise TacticRejected(
                "row_aligned requires max_ctas parallel scoring with cta_shards"
            )
        max_ctas_fields = (
            "gather_bytes",
            "gather_lookahead",
            "pdl_prologue",
            "pdl_trigger",
        )
        if not max_ctas and any(
            getattr(self, field) is not None for field in max_ctas_fields
        ):
            raise TacticRejected(
                "sampler gather_bytes, gather_lookahead, pdl_prologue, pdl_trigger "
                "require max_ctas PrimsTS decode"
            )
        if (
            not max_ctas
            and self.proposal_warps is not None
            and (
                self.proposal != "standalone"
                or self.proposal_warps not in _proposal_warp_choices("reference")[1:]
            )
        ):
            raise TacticRejected(
                "pipeline proposal_warps requires a wide standalone proposal"
            )
        if self.shared_sample_bounds and not max_ctas:
            raise TacticRejected(
                "shared_sample_bounds requires max_ctas PrimsTS decode"
            )
        if self.allow_serial_accumulator and phase != "decode":
            raise TacticRejected(
                "sampler allow_serial_accumulator requires paged PrimsTS"
            )
        if self.proposal != "reference" and phase != "decode":
            raise TacticRejected(
                f"{self.proposal} requires paged parallel scoring; got phase={phase}, backend={self.backend}, mode={self.mode}"
            )
        if self.score_tile_extrema and (
            phase != "decode" or self.proposal != "parallel_histogram"
        ):
            raise TacticRejected("score tile extrema require paged parallel_histogram")
        if phase == "prefill":
            _primsts_prefill_options(self)
        else:
            from .attn_score_sample_max_ctas_kernel import validate_prims_decode_tactic

            validate_prims_decode_tactic(self)

    def prefill_options(self, num_sms):
        self.validate_backend("prefill")
        return _primsts_prefill_options(self)


def _primsts_prefill_options(tactic):
    fixed = (
        "cta_shards",
        "gather_completion",
        "gather_warps",
        "kv_per_work_item",
        "num_epi_wg",
        "samples_per_stage",
        "stage_unroll",
    )
    if tactic.mode != "auto" or any(
        getattr(tactic, field) is not None for field in fixed
    ):
        raise TacticRejected(
            "PrimsTS prefill sampler fixes its gather and proposal topology"
        )
    if tactic.tile_kv not in (None, 128):
        raise TacticRejected("PrimsTS prefill sampler uses 128-key sample stages")
    options = {
        field: getattr(tactic, field)
        for field in (
            "num_q_stages",
            "num_kv_stages",
            "num_umma_stages",
            "relu_alu_count",
            "relu_alu_period",
        )
        if getattr(tactic, field) is not None
    }
    if tactic.num_kv_stages is not None:
        options["num_scale_stages"] = tactic.num_kv_stages
    if tactic.ctas_per_sm is not None:
        options["sample_occupancy_multiplier"] = tactic.ctas_per_sm
    return options
