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

"""Request tilings and scalar math of the PrimsTS attention-score kernels.

The PrimsTS scorers produce the same bits as the hand-scheduled selective
scorers (flashinfer.attn_scores.kernels), so these follow that kernels'
tiling policy and score arithmetic; they live here so that no PrimsTS module
imports the hand-scheduled kernels. Change them together with the hand
kernels' copies when the score contract changes.
"""

from dataclasses import dataclass, replace

import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass.cutlass_dsl import dsl_user_op
from .attn_score_config import TacticRejected


def validate_uniform_query_weight(
    weight: float | None, *, uniform_query_weight: bool
) -> float | None:
    """Validate a runtime scalar uniform head weight for uniform_query_weight."""
    if not uniform_query_weight:
        if weight is not None:
            raise ValueError("scalar weights require uniform_query_weight=True")
        return None
    if weight is None:
        return 1.0
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        import torch

        if isinstance(weight, torch.Tensor):
            raise ValueError(
                "weights must be a finite float or None with uniform_query_weight=True"
            )
        raise TypeError("uniform query weight must be a finite float or None")
    fp32_max = float.fromhex("0x1.fffffep127")
    if not -fp32_max <= weight <= fp32_max:
        raise ValueError("uniform query weight must be finite and fit in FP32")
    return float(weight)


@dataclass(frozen=True, kw_only=True)
class AttnScoreTiling:
    """Request tiling and pipeline policy of one scorer specialization."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Request early accumulator copies in tiling-compatible schedules.
    early_tmem_copy: bool = False
    # Keys per KV compute block, along the TMA/UMMA tile.
    mma_m: int
    # KV shared-memory pipeline depth, in compute blocks.
    num_kv_stages: int
    # Query shared-memory pipeline depth, in query tiles.
    num_q_stages: int
    # Accumulator pipeline depth, in TMEM tiles.
    num_umma_stages: int
    # Skip a redundant KV wait after the accumulator is ready.
    remove_kv_wait_in_epilogue: bool = False
    # Enable the tiling policy for shared-memory subpartitions.
    smem_subpartition_opt: bool = False
    # Query rows per CTA; tile_q * num_heads is the accumulator column extent.
    tile_q: int
    # "chunk" (default): wait per TMEM load chunk; "stage": wait at accumulator release.
    tmem_ld_wait: str = "chunk"
    # FP32 columns per non-interleaved TMEM load.
    tmem_ld_width: int = 32

    def __post_init__(self):
        from .attn_score_config import TmemLdWait

        options = tuple(option.value for option in TmemLdWait)
        if self.tmem_ld_wait not in options:
            raise TacticRejected(
                f"tmem_ld_wait must be one of {options}; got {self.tmem_ld_wait!r}"
            )


# The selective scorers' default tiling; the request-tile selection sets
# tile_q and num_umma_stages per launch.
# One accumulator stage is a KV-by-query/head tile in TMEM:
#
#                  columns: query 0 heads | ... | query tile_q-1 heads
#   KV token lanes       [             subtile slices             ]
#   0 .. mma_m-1      [     each math warpgroup drains its slice ]
#
# The epilogue drains fixed-width chunks, retaining four partial head sums per row.
ATTN_SCORE_TILING = AttnScoreTiling(
    mma_m=128,
    tile_q=16,
    num_q_stages=3,
    num_kv_stages=3,
    num_umma_stages=2,
    tmem_ld_width=32,
    remove_kv_wait_in_epilogue=True,
)
# The four-row tile with one query row per epilogue warpgroup: N=256, one KV
# stream and two UMMA stages.
# The one-stream query-group layout partitions those columns by warpgroup:
#
#                  query 0  | query 1  | query 2  | query 3
#   KV token lanes   WG 0   |   WG 1   |   WG 2   |   WG 3
#                    fixed-width chunks walk each warpgroup's columns
QUERY_GROUP_CANDIDATE_TILING = replace(
    ATTN_SCORE_TILING,
    tile_q=4,
    num_q_stages=2,
    num_kv_stages=4,
    num_umma_stages=2,
    tmem_ld_width=32,
)


@dsl_user_op
def fp32_to_i32_bits(value, *, loc=None, ip=None) -> Int32:
    """Return the IEEE-754 payload without changing any score bits."""
    return cutlass.Float32(value).bitcast(Int32, loc=loc, ip=ip)


@dsl_user_op
def i32_bits_to_fp32(value, *, loc=None, ip=None) -> cutlass.Float32:
    """Interpret an Int32 metadata word as an IEEE-754 float."""
    return Int32(value).bitcast(cutlass.Float32, loc=loc, ip=ip)


def relu_alu_head(cfg, column: int) -> bool:
    """Resolve the compile-time mask within one query row."""
    if not cfg.relu_alu_count:
        return False
    heads = getattr(cfg, "num_heads", None) or cfg.heads
    return column % heads % cfg.relu_alu_period < cfg.relu_alu_count


def relu_alu_weight_index(cfg, column: int, alu_slot: bool) -> int:
    """Select the staged full weight for a head that takes the ALU path."""
    if (
        not getattr(cfg, "relu_alu_slot_period", 0)
        or not alu_slot
        or not relu_alu_head(cfg, column)
    ):
        return column
    columns = cfg.cols_per_epi_wg // 4 if cfg.epi_qi else cfg.cols_per_epi_wg
    return columns + sum(relu_alu_head(cfg, i) for i in range(column))


@cute.jit
def stage_sample_relu_weight(value, head, cfg: cutlass.Constexpr):
    """Stage the compensated head weight for a mixed-ReLU sample reduction."""
    if cutlass.const_expr(cfg.relu_alu_count):
        value = cutlass.Float32(value) * cutlass.Float32(0.5)
        if head % cfg.relu_alu_period < cfg.relu_alu_count:
            value *= cutlass.Float32(2.0)
    return value


@dsl_user_op
def relu_f32(a: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Apply range-safe, NaN-propagating ReLU before signed head weights."""
    return cute.arch.fmax(a, 0.0, nan=True, loc=loc, ip=ip)


@dsl_user_op
def abs_f32(a: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Return the magnitude of an FP32 value."""
    return abs(cutlass.Float32(a))


@dsl_user_op
def selective_score_f32(a: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """Rank NaN as -inf while preserving finite scores and subnormals."""
    return cute.arch.fmax(a, cutlass.Float32(float("-inf")), loc=loc, ip=ip)


@cute.jit
def make_warp_uniform_i64(value) -> cutlass.Int64:
    """Materialize one warp-uniform 64-bit value as two uniform halves."""
    bits = cutlass.Uint64(value)
    lo = cute.arch.make_warp_uniform(cutlass.Int32(bits & 0xFFFFFFFF))
    hi = cute.arch.make_warp_uniform(cutlass.Int32(bits >> 32))
    return cutlass.Int64(
        cutlass.Uint64(cutlass.Uint32(lo)) | (cutlass.Uint64(cutlass.Uint32(hi)) << 32)
    )
