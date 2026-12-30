# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Hopper FP8 MegaMoE launch selection.

With complete shape / EP context the workload policy (``hopper.workload``)
selects the launch.  The token-bucket tables below (four-rank H200
DeepSeek-V4 sweeps plus eight- / sixteen-rank overrides) serve the internode
path and callers without full shape context.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Optional, Tuple

from ..hopper.workload import (
    classify_hopper_board,
    compact_reducing_projection,
    HopperMoeWorkload,
    HopperPushDispatchPolicy,
    select_fp8_forward_geometry,
    select_hopper_fp8_push_policy,
    use_h200_high_topk_dispatch,
    workload_from_forward_context,
)
from ..common.grouping_policy import WHOLE_GROUP_HINT


def use_per_tensor_dispatch(workload: HopperMoeWorkload) -> bool:
    """Select measured per-tensor dispatch windows for balanced Hopper routes."""
    if workload.world_size == 8:
        return (
            workload.mean_tokens_per_expert == 2560 and workload.num_topk > workload.world_size
            and 2048 <= workload.hidden <= 2560 and workload.hidden == 4 * workload.intermediate
        )
    return (
        workload.world_size == 4 and workload.num_topk > 2 * workload.world_size
        and workload.hidden <= 2560 and 4096 <= workload.tokens_per_rank <= 8192
        and 320 <= workload.mean_tokens_per_expert <= 2048
    )


def _compact_reducing_workload(workload: HopperMoeWorkload) -> bool:
    return (
        workload.world_size in (4, 8)
        and workload.world_size <= workload.num_topk <= 2 * workload.world_size
        and compact_reducing_projection(workload)
    )


def use_h200_repaired_combine(workload: HopperMoeWorkload) -> bool:
    if not (workload.world_size <= workload.num_topk <= 2 * workload.world_size
            and 128 < workload.num_total_experts <= 256):
        return False
    density = workload.mean_tokens_per_expert
    if workload.world_size == 4:
        return (density == 4096 and workload.hidden >= 4 * workload.intermediate
                and workload.intermediate % 128 == 0
                and workload.hidden * workload.intermediate <= 2 * 1024**2)
    return (
        workload.world_size == 8 and density in (4096, 8192) and _compact_reducing_workload(workload)
    )


def use_h100_warp_route_masks(workload: HopperMoeWorkload) -> bool:
    return (
        workload.world_size == 8 and 32 < workload.experts_per_rank <= 64
        and workload.num_topk == 10 and workload.mean_tokens_per_expert == 5120
        and workload.hidden == 4 * workload.intermediate and 512 < workload.intermediate < 1024
    )


def use_h200_residual_combine(workload: HopperMoeWorkload) -> bool:
    return (
        workload.world_size in (4, 8) and workload.num_topk >= 2 * workload.world_size
        and 1024 * workload.world_size <= workload.mean_tokens_per_expert < 2048 * workload.world_size
        and workload.intermediate <= workload.hidden <= 2 * workload.intermediate
    )


def use_h100_repaired_combine(workload: HopperMoeWorkload) -> bool:
    """Select checked BF16 rank partials for dense, preweighted blockwise inference."""
    return (
        workload.world_size == 4
        and workload.num_topk == 2 * workload.world_size
        and 32 < workload.experts_per_rank <= 64
        and workload.mean_tokens_per_expert == 4096
        and workload.intermediate >= 1024
        and workload.hidden >= 2 * workload.intermediate
    )


def use_h100_high_fanout_dispatch(workload: HopperMoeWorkload) -> bool:
    # Each source supplies enough rows per expert to amortize route inversion.
    return (
        workload.world_size in (4, 8) and workload.num_topk >= 12
        and workload.mean_tokens_per_expert >= 48 * workload.world_size
    )


def use_parallel_short_row_scales(workload: HopperMoeWorkload) -> bool:
    """Publish four scale words per 512-byte inference row across the dispatch warp."""
    return (
        workload.world_size == 8 and 16 < workload.experts_per_rank <= 32
        and workload.mean_tokens_per_expert == 384
        # The specialized store writes four scale words per row.
        and workload.hidden == 512
        and workload.intermediate >= 2 * workload.hidden
    )


def use_blockwise_striped_dispatch(workload: HopperMoeWorkload) -> bool:
    """Use one-row source stripes for the measured balanced EP8 inference density."""
    return (
        _compact_reducing_workload(workload) and workload.world_size == 8
        and 16 < workload.experts_per_rank <= 32 and workload.mean_tokens_per_expert == 2048
    )


def use_per_tensor_fp32_combine(workload: HopperMoeWorkload) -> bool:
    """Select FP32 rank partials for the measured high-density inference window."""
    return (
        _compact_reducing_workload(workload) and 8192 <= workload.tokens_per_rank <= 32768
        and 256 * workload.world_size <= workload.mean_tokens_per_expert <= 1024 * workload.world_size
    )


def rank_source_stripe_rows(
    tokens_per_rank: int, topk: int, ep: int, experts: int, hidden: int,
    intermediate: Optional[int] = None,
) -> int:
    """Return rows per source stripe, or zero to keep source-major ordering."""
    routes = tokens_per_rank * topk
    if ep == 4:
        if topk == 2 * ep:
            if routes * hidden >= 4 * 1024**2 * experts:
                return 1
            if routes * hidden >= 1024**2 * experts:
                return 8
        return 0
    if ep != 8 or topk > ep:
        return 0
    if topk == ep:
        # A row carries one FP8 byte per hidden element. At medium density,
        # both peer-segment length and total routed payload matter.
        if routes >= 128 * experts:
            if routes * hidden >= 96 * 1024**2:
                return 1
            if intermediate is not None and 4 * intermediate <= hidden:
                return 2
        return 0
    return int(routes >= 512 * experts)


@dataclass(frozen=True)
class RankDedupPolicy:
    group_hint: Optional[int] = None
    min_copies: int = 3
    ragged_stripe_rows: int = 0
    native_token_tile: bool = False
    whole_token_return: bool = False


def use_balanced_native_token_tile(
    rows_per_expert: float, topk: int, ep: int,
    hidden: Optional[int], intermediate: Optional[int], *, deduplicated: bool,
) -> bool:
    """The non-dedup A/B establishes the 32-row point; dedup covers a band."""
    density_matches = 32 <= rows_per_expert < 64 if deduplicated else rows_per_expert == 32
    return (
        ep == 8 and topk < ep and density_matches
        and hidden is not None and hidden >= 4096
        and intermediate is not None and intermediate >= 2048
    )


def use_direct_training_return(
    tokens_per_rank: int, topk: int, ep: int, experts_per_rank: int, hidden: int,
) -> bool:
    """At high expert density, return small groups directly from the FC2 epilogue."""
    return (
        ep in (4, 8) and topk <= 2 * ep and 512 <= hidden <= 3072
        and tokens_per_rank * topk >= 8192 * experts_per_rank
    )


def use_h200_training_whole_return(workload: HopperMoeWorkload) -> bool:
    return (
        workload.world_size == 4 and workload.num_topk == 6
        and workload.experts_per_rank == 96 and workload.mean_tokens_per_expert == 512
        and workload.hidden >= 4096 and workload.intermediate >= 2048
    )


def use_dense_whole_token_return(
    rows_per_expert: float, topk: int, ep: int, hidden: Optional[int], intermediate: Optional[int],
) -> bool:
    """Use one FC1 wave and combine only complete tokens for dense, wide EP8 inference."""
    return (
        ep == 8 and topk < ep and 2048 <= rows_per_expert <= 4096
        and hidden is not None and hidden >= 4096
        and intermediate is not None and intermediate >= 2048
    )


def balanced_rank_dedup_policy(
    tokens_per_rank: int, topk: int, ep: int, experts_per_rank: int,
    clusters_per_wave: int, *, hidden: Optional[int] = None,
    intermediate: Optional[int] = None, exact_bf16_return: bool = False,
) -> RankDedupPolicy:
    """Choose scheduling and return work for the balanced Hopper inference path."""
    rows_per_expert = tokens_per_rank * topk / experts_per_rank
    if ep == 8 and topk < ep:
        if use_balanced_native_token_tile(rows_per_expert, topk, ep, hidden, intermediate, deduplicated=True):
            return RankDedupPolicy(
                group_hint=2 * clusters_per_wave, min_copies=4, native_token_tile=True,
            )
        if 256 <= rows_per_expert < 512:
            return RankDedupPolicy(group_hint=clusters_per_wave, min_copies=5)
        if 1024 <= rows_per_expert < 2048:
            return RankDedupPolicy(
                group_hint=2 * clusters_per_wave, min_copies=4, ragged_stripe_rows=1,
            )
        if exact_bf16_return and use_dense_whole_token_return(rows_per_expert, topk, ep, hidden, intermediate):
            return RankDedupPolicy(
                group_hint=clusters_per_wave, min_copies=topk,
                ragged_stripe_rows=2, whole_token_return=True,
            )
        if rows_per_expert >= 2048:
            return RankDedupPolicy(
                group_hint=WHOLE_GROUP_HINT, min_copies=4, ragged_stripe_rows=2,
            )
        if 512 <= rows_per_expert < 1024:
            return RankDedupPolicy(group_hint=WHOLE_GROUP_HINT)
    if (
        ep == 8 and topk == ep and 1024 <= rows_per_expert < 2048
        and hidden is not None and intermediate is not None and 4 * intermediate <= hidden
    ):
        return RankDedupPolicy(group_hint=clusters_per_wave, min_copies=4)
    if ep == 4 and ep < topk < 2 * ep and rows_per_expert >= 256:
        # Smaller return groups write their BF16 rows directly from FC2.
        if rows_per_expert < 512:
            return RankDedupPolicy(
                group_hint=clusters_per_wave, min_copies=4, ragged_stripe_rows=4,
            )
        if rows_per_expert < 1024:
            return RankDedupPolicy(
                group_hint=2 * clusters_per_wave, min_copies=5, ragged_stripe_rows=1,
            )
        return RankDedupPolicy(min_copies=5)
    return RankDedupPolicy()


DEFAULT_MMA_TILER_MNK = (64, 128, 128)
DEFAULT_CLUSTER_SHAPE_MNK = (1, 1, 1)
DEFAULT_ACCUM_MODE = "1xacc"


DEFAULT_TOKEN_BACK_MODE = "epi_warps"
# group_hint that puts every expert into one scheduler group.
ALL_EXPERTS_GROUP = 1 << 20
TOKEN_BUCKETS = tuple(1 << power for power in range(3, 16))
# FP8_TAIL_SPLIT=1 turns tail-split pair tasks on for every selected config
# with a 2-CTA token cluster; other geometries keep the workload policy value.
TAIL_SPLIT_ENV = "FP8_TAIL_SPLIT"


@dataclass(frozen=True)
class HopperFp8Config:
    swap_ab: bool
    pingpong: bool
    mma_tiler_mnk: Tuple[int, int, int]
    cluster_shape_mnk: Tuple[int, int, int]
    accum_mode: str = DEFAULT_ACCUM_MODE
    # Cross-rank FC2 write-back placement selected by the workload policy.
    token_back_mode: str = DEFAULT_TOKEN_BACK_MODE
    # Static FC1 tile budget; None selects one wave of clusters.
    # Several experts per group keep FC2 tiles from spinning on fc1_done right
    # behind their FC1 tiles; only matters for small experts.
    group_hint: Optional[int] = None
    # Load-aware grouping (grouping_policy): the GPU puts every expert into one
    # group on balanced, moderately loaded ranks and keeps group_hint otherwise.
    adaptive_grouping: bool = False
    # Tail-split pair tasks (see fc1_fc2_fuse_sched); legal only with a 2-CTA
    # token cluster: swap-AB cga (1,2,1) or non-swap cga (2,1,1).
    # FP8_TAIL_SPLIT=1 turns it on for every such geometry.
    tail_split_pairs: bool = False
    epi_flag_batch: Tuple[int, int] = (2, 4)
    cluster_scale: float = 1.0
    # Measured narrow-hidden training dispatch parallelism; inference stays 1.
    active_dispatch_warps: int = 1
    dispatch_pull_depth: int = 1
    training_direct_min_copies: Optional[int] = None
    h100_training_group_hint: Optional[int] = None

    @property
    def token_cluster(self) -> int:
        """CTAs along the token axis (N after swapping A/B, M otherwise)."""
        return (
            self.cluster_shape_mnk[1]
            if self.swap_ab
            else self.cluster_shape_mnk[0]
        )

    @property
    def weight_cluster(self) -> int:
        """CTAs along the weight axis (M after swapping A/B, N otherwise)."""
        return (
            self.cluster_shape_mnk[0]
            if self.swap_ab
            else self.cluster_shape_mnk[1]
        )

    @property
    def tail_split_geometry(self) -> bool:
        """True when the kernel accepts ``tail_split_pairs``.

        The scheduler pairs the two CTAs of a token cluster on adjacent
        weight tiles, so exactly two CTAs along the tokens and one along the
        weights: swap-AB cga (1,2,1) or non-swap cga (2,1,1).
        """
        return self.token_cluster == 2 and self.weight_cluster == 1


@dataclass(frozen=True)
class HopperFp8ConfigSelection:
    config: HopperFp8Config
    source: str
    token_bucket: Optional[int]
    tokens_per_expert: Optional[float] = None


def tail_split_env_enabled() -> bool:
    """Parse ``FP8_TAIL_SPLIT``; unset / ``0`` is off, ``1`` is on."""
    value = os.environ.get(TAIL_SPLIT_ENV, "0").strip()
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise ValueError(f"{TAIL_SPLIT_ENV} must be 0 or 1, got {value!r}.")


def _apply_tail_split_env_override(config: HopperFp8Config) -> HopperFp8Config:
    """Turn the split on when the env asks for it and the geometry allows it.

    Configs without exactly two CTAs along the tokens and one along the
    weights are returned unchanged (the kernel validator would reject the
    flag there), so a token sweep that crosses cga(1,1,1), cga(2,2,1) or swap
    cga(2,1,1) buckets keeps running.
    """
    if not tail_split_env_enabled() or config.tail_split_pairs:
        return config
    if not config.tail_split_geometry:
        return config
    return replace(config, tail_split_pairs=True)


def _config(
    *,
    swap_ab: bool,
    pingpong: bool,
    tile: Tuple[int, int, int],
    cga: Tuple[int, int, int],
    token_back: str = DEFAULT_TOKEN_BACK_MODE,
    group_hint: Optional[int] = None,
    tail_split_pairs: bool = False,
) -> HopperFp8Config:
    return HopperFp8Config(
        swap_ab=swap_ab,
        pingpong=pingpong,
        mma_tiler_mnk=tile,
        cluster_shape_mnk=cga,
        token_back_mode=token_back,
        group_hint=group_hint,
        tail_split_pairs=tail_split_pairs,
    )


HEURISTIC_CONFIGS = {
    "per_tensor": {
        # 8-256 (4x H200, two interleaved rounds): group_hint 264
        # keeps FC2 tiles from spinning on fc1_done right behind their FC1
        # tiles (the one-wave default made that spin 25% of the TMA producer):
        # -2/-15/-3/-11/-12/-4%.
        8: _config(swap_ab=True, pingpong=False, tile=(256, 16, 128), cga=(2, 1, 1),
                   group_hint=264),
        16: _config(swap_ab=True, pingpong=True, tile=(128, 16, 128), cga=(1, 2, 1),
                    group_hint=264),
        32: _config(swap_ab=True, pingpong=False, tile=(256, 8, 128), cga=(2, 1, 1),
                    group_hint=264),
        64: _config(swap_ab=True, pingpong=False, tile=(128, 8, 128), cga=(1, 2, 1),
                    group_hint=264),
        128: _config(swap_ab=True, pingpong=True, tile=(128, 8, 128), cga=(1, 2, 1),
                     group_hint=264),
        256: _config(swap_ab=True, pingpong=False, tile=(256, 32, 128), cga=(2, 1, 1),
                     group_hint=264),
        # 512 / 1024 (4x H200, two interleaved rounds): group_hint
        # 264 -3% / -10%; 1024 with tail-split pair tasks on top -15%.
        512: _config(swap_ab=True, pingpong=False, tile=(256, 64, 128), cga=(1, 1, 1),
                     group_hint=264),
        1024: _config(swap_ab=True, pingpong=True, tile=(128, 64, 128), cga=(1, 2, 1),
                      group_hint=264, tail_split_pairs=True),
        # 2048-32768 (4x H200, two interleaved rounds): swap-AB
        # ping-pong M128N128 cga(1,2,1) with tail-split pair tasks beats the
        # previous entries by 25/25/20% (2048/4096/8192, with group_hint 264)
        # and 9/13% (16384/32768).  The tuned shape returns tokens with
        # reuse_dispatch_warps there (TUNED_SHAPE_OVERRIDES).
        2048: _config(swap_ab=True, pingpong=True, tile=(128, 128, 128), cga=(1, 2, 1),
                      group_hint=264, tail_split_pairs=True),
        4096: _config(swap_ab=True, pingpong=True, tile=(128, 128, 128), cga=(1, 2, 1),
                      group_hint=264, tail_split_pairs=True),
        8192: _config(swap_ab=True, pingpong=True, tile=(128, 128, 128), cga=(1, 2, 1),
                      group_hint=264, tail_split_pairs=True),
        16384: _config(swap_ab=True, pingpong=True, tile=(128, 128, 128), cga=(1, 2, 1),
                       tail_split_pairs=True),
        32768: _config(swap_ab=True, pingpong=True, tile=(128, 128, 128), cga=(1, 2, 1),
                       tail_split_pairs=True),
    },
    # per_tensor 8 -> cooperative swap M256N16 and 64 -> basic swap M128N64
    # (fold layout): each +3..+4% over the ping-pong twin the previous
    # table selected, consistent across three interleaved runs on
    # two H200 nodes.
    # Swap-AB token tile N=8 (wgmma m64n8k32, same-node
    # interleaved A/B x2 vs the N>=16 rows, 1830 MHz): per_tensor 64 basic
    # M128N8 +13.5% (16 tokens/expert fill two N=8 tiles instead of one N=64
    # tile that is 3/4 padding) and per_tensor 128 ping-pong M128N8 +4.6%.
    # per_tensor 32 moved from non-swap M64N256 to cooperative swap M256N8
    # CGA2x1 (+5.7% / +6.4% e2e over two rounds, compute +7%; the ping-pong
    # swap M128N8 twin only ties the non-swap tile).  Not switched: per_tensor
    # 16 (+1.8%) and blockwise 64 (+1.7..+2.9%) -- measurable but judged too
    # small to move the table; pt8 / bw8 / bw16 / bw32 (+0.2..+1.2%, within
    # the +-1% run noise); bw128 / bw256 / pt256 (-15..-42%: twice the tile
    # count outweighs the padding win once every N>=16 tile is full).
    # blockwise non-swap 512-32768: cooperative M64N256 (two epilogue WGs on
    # one tile), 4x H200 under the fold_producer_warps layout:
    # +11..+30% over both the basic M64N128 tile and its ping-pong twin at the
    # same cluster shape / token-back (geomean +15.8%).  Under the old
    # producer-warpgroup layout the same cooperative tile ran 14% BEHIND
    # basic, which is why it was never selected before; the layout, not the
    # register refit, is what makes the 2-WG modes viable here.
    "blockwise": {
        # 8-256 (4x H200, two interleaved rounds): group_hint 264
        # -2/-1/-17/-4/-3/-20% (see per_tensor); 32 also tail-split -3%.
        8: _config(swap_ab=True, pingpong=False, tile=(256, 16, 128), cga=(2, 1, 1),
                   group_hint=264),
        16: _config(swap_ab=True, pingpong=False, tile=(256, 16, 128), cga=(1, 1, 1),
                    group_hint=264),
        # 32 / 256 (4x H200 1830 MHz, group_hint 264 everywhere):
        # the 1x128 h scale block needs 128 output channels per task tile, so
        # the swap-AB M128 ping-pong rows had to move to M256 cooperative
        # tiles.  32: M256N8 CGA1x1 1327 / 1329 us vs M256N16 CGA2x1 1334 /
        # 1341 and M256N8 CGA2x1 1333 / 1320 (old M128N16 pp 1311 / 1322,
        # ~1% lost).  256: M256N32 CGA2x1 1580 / 1583 us (old M128N32 pp
        # 1608 / 1609); without the hint M256N32 CGA1x1 was within 0.2%.
        32: _config(swap_ab=True, pingpong=False, tile=(256, 8, 128), cga=(1, 1, 1),
                    group_hint=264),
        64: _config(swap_ab=True, pingpong=False, tile=(256, 32, 128), cga=(2, 1, 1),
                    group_hint=264),
        128: _config(swap_ab=True, pingpong=False, tile=(256, 16, 128), cga=(2, 1, 1),
                     group_hint=264),
        256: _config(swap_ab=True, pingpong=False, tile=(256, 32, 128), cga=(2, 1, 1),
                     group_hint=264),
        # 512-8192 (4x H200, two interleaved rounds): group_hint
        # 264 -3% (512); epi_warps + group_hint 264 -21% / -16% (1024 / 2048);
        # epi_warps -3% (4096); tail-split + group_hint 264 + epi_warps -8%
        # (8192).  Swap-AB M128N128 is 5x slower than M64N256 under blockwise.
        512: _config(swap_ab=False, pingpong=False, tile=(64, 256, 128), cga=(1, 1, 1),
                     group_hint=264),
        1024: _config(swap_ab=False, pingpong=False, tile=(64, 256, 128), cga=(2, 2, 1),
                      group_hint=264),
        2048: _config(swap_ab=False, pingpong=False, tile=(64, 256, 128), cga=(2, 2, 1),
                      group_hint=264),
        # 4096 (4x H200 1830 MHz, 1x128 h scales): M64N256 CGA2x1 + group_hint
        # 264 4090 us vs CGA1x1 5220-5314 (CGA2x2 4249, CGA1x2 4919); tail
        # split on top 3920 / 3958 us.
        4096: _config(swap_ab=False, pingpong=False, tile=(64, 256, 128), cga=(2, 1, 1),
                      group_hint=264, tail_split_pairs=True),
        8192: _config(swap_ab=False, pingpong=False, tile=(64, 256, 128), cga=(2, 1, 1),
                      group_hint=264, tail_split_pairs=True),
        16384: _config(
            swap_ab=False,
            pingpong=False,
            tile=(64, 256, 128),
            cga=(1, 2, 1),
            token_back="reuse_dispatch_warps",
        ),
        32768: _config(
            swap_ab=False,
            pingpong=False,
            tile=(64, 256, 128),
            cga=(2, 1, 1),
            token_back="reuse_dispatch_warps",
        ),
    },
}


HEURISTIC_CONFIGS_64 = {
    "per_tensor": {
        # 8-256 (2026-09-19, 4x H200, two interleaved rounds): group_hint 264
        # keeps FC2 tiles from spinning on fc1_done right behind their FC1
        # tiles (the one-wave default made that spin 25% of the TMA producer):
        # -2/-15/-3/-11/-12/-4%.
        8: _config(swap_ab=True, pingpong=False, tile=(256, 16, 128), cga=(2, 1, 1),
                   group_hint=264),
        16: _config(swap_ab=True, pingpong=True, tile=(128, 16, 128), cga=(1, 2, 1),
                    group_hint=264),
        32: _config(swap_ab=True, pingpong=False, tile=(256, 8, 128), cga=(2, 1, 1),
                    group_hint=264),
        64: _config(swap_ab=True, pingpong=False, tile=(128, 8, 128), cga=(1, 2, 1),
                    group_hint=264),
        128: _config(swap_ab=True, pingpong=True, tile=(128, 8, 128), cga=(1, 2, 1),
                     group_hint=264),
        256: _config(swap_ab=True, pingpong=False, tile=(256, 32, 128), cga=(2, 1, 1),
                     group_hint=264),
        # 512 / 1024 (2026-09-18, 4x H200, two interleaved rounds): group_hint
        # 264 -3% / -10%; 1024 with tail-split pair tasks on top -15%.
        512: _config(swap_ab=True, pingpong=False, tile=(256, 64, 128), cga=(1, 1, 1),
                     group_hint=264),
        1024: _config(swap_ab=True, pingpong=True, tile=(128, 64, 128), cga=(1, 2, 1),
                      group_hint=264, tail_split_pairs=True),
        # 2048-32768 (2026-09-18, 4x H200, two interleaved rounds): swap-AB
        # ping-pong M128N128 cga(1,2,1) with tail-split pair tasks beats the
        # previous entries by 25/25/20% (2048/4096/8192, with group_hint 264)
        # and 9/13% (16384/32768); epi_warps ties reuse_dispatch_warps there.
        2048: _config(swap_ab=True, pingpong=True, tile=(128, 128, 128), cga=(1, 2, 1),
                      group_hint=264, tail_split_pairs=True),
        4096: _config(swap_ab=True, pingpong=True, tile=(128, 128, 128), cga=(1, 2, 1),
                      group_hint=264, tail_split_pairs=True),
        8192: _config(swap_ab=True, pingpong=True, tile=(128, 128, 128), cga=(1, 2, 1),
                      group_hint=264, tail_split_pairs=True),
        16384: _config(swap_ab=True, pingpong=True, tile=(128, 128, 128), cga=(1, 2, 1),
                       tail_split_pairs=True),
        32768: _config(swap_ab=True, pingpong=True, tile=(128, 128, 128), cga=(1, 2, 1),
                       tail_split_pairs=True),
    },
    # per_tensor 8 -> cooperative swap M256N16 and 64 -> basic swap M128N64
    # (2026-09-02, fold layout): each +3..+4% over the ping-pong twin the
    # 2026-08-19 table selected, consistent across three interleaved runs on
    # two H200 nodes.
    # Swap-AB token tile N=8 (2026-09-10, wgmma m64n8k32, same-node
    # interleaved A/B x2 vs the N>=16 rows, 1830 MHz): per_tensor 64 basic
    # M128N8 +13.5% (16 tokens/expert fill two N=8 tiles instead of one N=64
    # tile that is 3/4 padding) and per_tensor 128 ping-pong M128N8 +4.6%.
    # per_tensor 32 moved from non-swap M64N256 to cooperative swap M256N8
    # CGA2x1 (+5.7% / +6.4% e2e over two rounds, compute +7%; the ping-pong
    # swap M128N8 twin only ties the non-swap tile).  Not switched: per_tensor
    # 16 (+1.8%) and blockwise 64 (+1.7..+2.9%) -- measurable but judged too
    # small to move the table; pt8 / bw8 / bw16 / bw32 (+0.2..+1.2%, within
    # the +-1% run noise); bw128 / bw256 / pt256 (-15..-42%: twice the tile
    # count outweighs the padding win once every N>=16 tile is full).
    # blockwise non-swap 512-32768: cooperative M64N256 (two epilogue WGs on
    # one tile), 2026-09-02 4x H200 under the fold_producer_warps layout:
    # +11..+30% over both the basic M64N128 tile and its ping-pong twin at the
    # same cluster shape / token-back (geomean +15.8%).  Under the old
    # producer-warpgroup layout the same cooperative tile ran 14% BEHIND
    # basic, which is why it was never selected before; the layout, not the
    # register refit, is what makes the 2-WG modes viable here.
    "blockwise": {
        # 8-256 (2026-09-19, 4x H200, two interleaved rounds): group_hint 264
        # -2/-1/-17/-4/-3/-20% (see per_tensor); 32 also tail-split -3%.
        8: _config(swap_ab=True, pingpong=False, tile=(256, 16, 128), cga=(2, 1, 1),
                   group_hint=264),
        16: _config(swap_ab=True, pingpong=False, tile=(256, 16, 128), cga=(1, 1, 1),
                    group_hint=264),
        32: _config(swap_ab=True, pingpong=True, tile=(128, 16, 128), cga=(1, 2, 1),
                    group_hint=264, tail_split_pairs=True),
        64: _config(swap_ab=True, pingpong=False, tile=(256, 32, 128), cga=(2, 1, 1),
                    group_hint=264),
        128: _config(swap_ab=True, pingpong=False, tile=(256, 16, 128), cga=(2, 1, 1),
                     group_hint=264),
        256: _config(swap_ab=True, pingpong=True, tile=(128, 32, 128), cga=(1, 2, 1),
                     group_hint=264),
        # 512-8192 (2026-09-18, 4x H200, two interleaved rounds): group_hint
        # 264 -3% (512); epi_warps + group_hint 264 -21% / -16% (1024 / 2048);
        # epi_warps -3% (4096); tail-split + group_hint 264 + epi_warps -8%
        # (8192).  Swap-AB M128N128 is 5x slower than M64N256 under blockwise.
        512: _config(swap_ab=False, pingpong=False, tile=(64, 256, 128), cga=(1, 1, 1),
                     group_hint=264),
        1024: _config(swap_ab=False, pingpong=False, tile=(64, 256, 128), cga=(2, 2, 1),
                      group_hint=264),
        2048: _config(swap_ab=False, pingpong=False, tile=(64, 256, 128), cga=(2, 2, 1),
                      group_hint=264),
        4096: _config(swap_ab=False, pingpong=False, tile=(64, 256, 128), cga=(1, 1, 1)),
        8192: _config(swap_ab=False, pingpong=False, tile=(64, 256, 128), cga=(2, 1, 1),
                      group_hint=264, tail_split_pairs=True),
        16384: _config(
            swap_ab=False,
            pingpong=False,
            tile=(64, 256, 128),
            cga=(1, 2, 1),
            token_back="reuse_dispatch_warps",
        ),
        32768: _config(
            swap_ab=False,
            pingpong=False,
            tile=(64, 256, 128),
            cga=(2, 1, 1),
            token_back="reuse_dispatch_warps",
        ),
    },
}


# The tables were tuned on four ranks with 384 experts and top-6.  The rank
# overrides below were measured with 1x128 h scales (HEURISTIC_CONFIGS) and
# apply to that table only.
_TUNED_WORLD_SIZE = 4
_TUNED_NUM_EXPERTS = 384
_TUNED_NUM_TOPK = 6

# The tuned shape at any rank count: per_tensor 2048-32768 return tokens with
# reuse_dispatch_warps, 3.9-5.1% e2e over epi_warps (two ABBA rounds, 1830 MHz
# H200; EP4 / EP8 H100 2026-11-28: -5..-7%).  Qwen3.8 Flash Next (2560 hidden,
# 512 experts, top-10) loses 30-50% with it at 2048 / 8192 on four and eight
# H100s, so other shapes keep epi_warps.
_PT_REUSE = {
    bucket: replace(HEURISTIC_CONFIGS["per_tensor"][bucket],
                    token_back_mode="reuse_dispatch_warps")
    for bucket in (2048, 4096, 8192, 16384, 32768)
}
TUNED_SHAPE_OVERRIDES = {"per_tensor": _PT_REUSE, "blockwise": {}}

# The same model on eight ranks (two nodes x four H100, NCCL GIN; 2026-10-25,
# interleaved A/B rounds) halves the experts per rank and doubles their rows.
# Buckets whose measured best beats the four-rank row by >= 3%, reproduced in
# two rounds: pt 256 -26%, pt 1024 -11%, bw 1024 -4%, bw 4096 -13%.  Blockwise
# wants weight multicast (cga 2,1,1) with the one-wave group; per-tensor 1024
# takes the four-rank 2048 row.  Other eight-rank buckets were within noise.
# Blockwise 128 / 256 / 512 on one node of eight H100 (2026-11-03, two rounds
# on each of two nodes) take the 1024 row too: -23% / -31% against the
# swap-AB M256N16 / M256N32 rows, which re-read every expert's weights per
# token tile (16 / 32 rows per expert; the M128N32 ping-pong row 256 ran
# before the 1x128 scale sync is no longer legal and the M256 row lost 39% to
# it), -28% against the M64N256 CGA1x1 row at 512.  Blockwise 16384 (same
# nodes, two rounds on each) takes it as well: 16.3 ms against 21.4 ms on the
# four-rank row (cga 1x2, reuse_dispatch_warps), -24%; 32768 keeps its row
# (epi_warps / tail split within 1% there).
_EP8_BW_ROW = _config(swap_ab=False, pingpong=False, tile=(64, 256, 128), cga=(2, 1, 1),
                      tail_split_pairs=True)
EP8_OVERRIDES = {
    "per_tensor": {
        256: _config(swap_ab=True, pingpong=True, tile=(128, 32, 128), cga=(1, 2, 1),
                     group_hint=264),
        1024: _config(swap_ab=True, pingpong=True, tile=(128, 128, 128), cga=(1, 2, 1),
                      group_hint=264, tail_split_pairs=True,
                      token_back="reuse_dispatch_warps"),
    },
    "blockwise": {
        128: _EP8_BW_ROW,
        256: _EP8_BW_ROW,
        512: _EP8_BW_ROW,
        1024: _config(swap_ab=False, pingpong=False, tile=(64, 256, 128), cga=(2, 1, 1),
                      tail_split_pairs=True),
        4096: _config(swap_ab=False, pingpong=False, tile=(64, 256, 128), cga=(2, 1, 1),
                      tail_split_pairs=True),
        16384: _EP8_BW_ROW,
    },
}

# Sixteen ranks (two nodes x eight H100, NCCL GIN; 2026-10-29, two
# interleaved rounds) give every expert four times the four-rank rows of a
# bucket.  Blockwise 128 / 256 (32 / 64 rows per expert) take the four-rank 1024
# row (64 rows per expert): the swap-AB N16 / N32 rows re-read every expert's
# weights once per token tile (1487-1513 -> 782-791 us, 1569-1605 -> 859-891 us).
# 512-4096 take the eight-rank row (cga 2x1, tail split, one-wave group):
# -29% / -6% / -7% / -3..-4%.  8 / 64 measured within noise; per_tensor and
# the other buckets were not measured.  32 (2 x 8 H100, 2026-11-03, two rounds)
# takes the 16-token row: the swap-AB M256N8 CGA1x1 row ran 910 us against
# 715 / 761 at 16 / 64 tokens, the M256N16 row 732 us (-19.5%).  8192 / 16384
# take the 512-4096 row: -4.2% / -39.8% (16384's four-rank row returns tokens
# with reuse_dispatch_warps, which keeps the early return off).  32768 does
# not fit an 80 GB GPU at sixteen ranks (worst-case pool), so it keeps its row.
_EP16_BW_SMALL = HEURISTIC_CONFIGS["blockwise"][1024]
_EP16_BW_LARGE = EP8_OVERRIDES["blockwise"][1024]
EP16_OVERRIDES = {
    "per_tensor": {},
    "blockwise": {
        32: HEURISTIC_CONFIGS["blockwise"][16],
        128: _EP16_BW_SMALL,
        256: _EP16_BW_SMALL,
        512: _EP16_BW_LARGE,
        1024: _EP16_BW_LARGE,
        2048: _EP16_BW_LARGE,
        4096: _EP16_BW_LARGE,
        8192: _EP16_BW_LARGE,
        16384: _EP16_BW_LARGE,
    },
}

_RANK_OVERRIDES = {8: EP8_OVERRIDES, 16: EP16_OVERRIDES}


def token_bucket(tokens_per_rank: int) -> int:
    """Map a positive token count to the next measured power-of-two bucket."""
    if tokens_per_rank <= 0:
        raise ValueError("tokens_per_rank must be positive")
    for bucket in TOKEN_BUCKETS:
        if tokens_per_rank <= bucket:
            return bucket
    return TOKEN_BUCKETS[-1]


def _select_table_config(
    scale_mode: str,
    tokens_per_rank: int,
    *,
    fc2_activation_scale_k: int = 128,
    world_size: int = _TUNED_WORLD_SIZE,
    num_experts: int = _TUNED_NUM_EXPERTS,
    num_topk: int = _TUNED_NUM_TOPK,
) -> HopperFp8ConfigSelection:
    if fc2_activation_scale_k not in (64, 128):
        raise ValueError("fc2_activation_scale_k must be 64 or 128")
    profiles = HEURISTIC_CONFIGS_64 if fc2_activation_scale_k == 64 else HEURISTIC_CONFIGS
    normalized_scale_mode = scale_mode.replace("-", "_")
    try:
        configs = profiles[normalized_scale_mode]
    except KeyError as error:
        raise ValueError(f"Unsupported FP8 scale mode: {scale_mode!r}") from error
    bucket = token_bucket(tokens_per_rank)
    config = configs[bucket]
    if fc2_activation_scale_k == 128 and (num_experts, num_topk) == (
        _TUNED_NUM_EXPERTS,
        _TUNED_NUM_TOPK,
    ):
        config = TUNED_SHAPE_OVERRIDES[normalized_scale_mode].get(bucket, config)
        overrides = _RANK_OVERRIDES.get(world_size)
        if overrides is not None:
            config = overrides[normalized_scale_mode].get(bucket, config)
    return HopperFp8ConfigSelection(
        config=_apply_tail_split_env_override(config),
        source="heuristic",
        token_bucket=bucket,
    )


def select_heuristic_config(
    scale_mode: str,
    tokens_per_rank: int,
    *,
    fc2_activation_scale_k: int = 128,
    generate_c: bool = False,
    deterministic: bool = False,
    hidden: Optional[int] = None,
    intermediate: Optional[int] = None,
    world_size: Optional[int] = None,
    num_total_experts: Optional[int] = None,
    num_topk: Optional[int] = None,
    num_experts: Optional[int] = None,
    ranks_per_node: Optional[int] = None,
    max_active_clusters: Optional[int] = None,
) -> HopperFp8ConfigSelection:
    """Select a launch; ``intermediate`` is the FC1 gate/up width.

    The workload policy needs the full shape context and the 1x128 FC2
    activation scale block; the internode path (``ranks_per_node`` below
    ``world_size``), 1x64 scale blocks and partial context use the tables.
    """
    if num_total_experts is None:
        num_total_experts = num_experts
    normalized_scale_mode = scale_mode.replace("-", "_")
    if normalized_scale_mode not in ("blockwise", "per_tensor"):
        raise ValueError(f"Unsupported FP8 scale mode: {scale_mode!r}")
    internode = (
        ranks_per_node is not None and world_size is not None
        and ranks_per_node < world_size
    )
    if (
        internode
        and normalized_scale_mode == "blockwise"
        and fc2_activation_scale_k == 128
        and (num_total_experts, num_topk)
        != (_TUNED_NUM_EXPERTS, _TUNED_NUM_TOPK)
    ):
        internode_workload = workload_from_forward_context(
            tokens_per_rank, num_topk=num_topk, world_size=world_size,
            num_total_experts=num_total_experts, hidden=hidden,
            intermediate_gateup=intermediate,
        )
        if internode_workload is not None:
            mu = internode_workload.mean_tokens_per_expert
            if mu >= 32:
                if internode_workload.hidden < 4096:
                    # Narrow internode blockwise rows (e.g. H=2560/I=640) match
                    # the EP8 workload policy: native N256 without a 2-CTA token
                    # cluster avoids cluster sync overhead and keeps 64-row
                    # ready/segment granularity.
                    config = _config(
                        swap_ab=False,
                        pingpong=False,
                        tile=(64, 256, 128),
                        cga=(1, 1, 1),
                    )
                else:
                    config = _EP16_BW_LARGE
            elif mu > 12:
                config = HEURISTIC_CONFIGS["blockwise"][64]
            elif mu > 4:
                config = HEURISTIC_CONFIGS["blockwise"][16]
            else:
                config = HEURISTIC_CONFIGS["blockwise"][8]
            return HopperFp8ConfigSelection(
                config=_apply_tail_split_env_override(config),
                source="heuristic",
                token_bucket=token_bucket(tokens_per_rank),
            )
    workload = None
    if not internode and fc2_activation_scale_k == 128:
        workload = workload_from_forward_context(
            tokens_per_rank, num_topk=num_topk, world_size=world_size,
            num_total_experts=num_total_experts, hidden=hidden,
            intermediate_gateup=intermediate,
        )
    if workload is None:
        table_kwargs = dict(fc2_activation_scale_k=fc2_activation_scale_k)
        if world_size is not None:
            table_kwargs["world_size"] = world_size
        if num_total_experts is not None:
            table_kwargs["num_experts"] = num_total_experts
        if num_topk is not None:
            table_kwargs["num_topk"] = num_topk
        return _select_table_config(normalized_scale_mode, tokens_per_rank, **table_kwargs)
    geometry = select_fp8_forward_geometry(
        workload, generate_c=generate_c, deterministic=deterministic,
        scale_mode=normalized_scale_mode,
        max_active_clusters=max_active_clusters,
    )
    config = HopperFp8Config(**geometry.config_kwargs(fp8=True))
    if (
        normalized_scale_mode == "per_tensor" and generate_c and deterministic
        and config.active_dispatch_warps == 4 and config.group_hint == 264
        and workload.hidden <= 512 and workload.intermediate >= 2 * workload.hidden
        and workload.world_size in (4, 8) and workload.world_size < workload.num_topk <= 3 * workload.world_size
        and workload.routed_tokens_per_rank == 384 * workload.num_total_experts
    ):
        config = replace(config, h100_training_group_hint=config.group_hint // 2)
    if (
        generate_c and deterministic and geometry.active_dispatch_warps == 4
        and workload.world_size == 8 and workload.world_size < workload.num_topk <= 2 * workload.world_size
        and workload.hidden <= 512 and workload.intermediate >= 2 * workload.hidden
        and workload.mean_tokens_per_expert == 3072
    ):
        config = replace(config, training_direct_min_copies=4)

    if (
        normalized_scale_mode == "per_tensor" and generate_c and deterministic
        and workload.world_size == 4 and workload.num_topk == 6
        and workload.hidden == 7168 and workload.intermediate == 3072
        and workload.experts_per_rank == 96 and workload.mean_tokens_per_expert == 2048
    ):
        config = replace(config, training_direct_min_copies=workload.num_topk)

    return HopperFp8ConfigSelection(
        config=_apply_tail_split_env_override(config),
        source="workload_heuristic", token_bucket=None,
        tokens_per_expert=workload.mean_tokens_per_expert,
    )




def resolve_hopper_fp8_config(
    scale_mode: str,
    tokens_per_rank: int,
    *,
    swap_ab: Optional[bool] = None,
    pingpong: Optional[bool] = None,
    mma_tiler_mnk: Optional[Tuple[int, int, int]] = None,
    cluster_shape_mnk: Optional[Tuple[int, int, int]] = None,
    accum_mode: Optional[str] = None,
    fc2_activation_scale_k: int = 128,
    generate_c: bool = False,
    deterministic: bool = False,
    hidden: Optional[int] = None,
    intermediate: Optional[int] = None,
    world_size: Optional[int] = None,
    num_total_experts: Optional[int] = None,
    num_topk: Optional[int] = None,
    num_experts: Optional[int] = None,
    ranks_per_node: Optional[int] = None,
    max_active_clusters: Optional[int] = None,
) -> HopperFp8ConfigSelection:
    """Select the heuristic unless geometry or scheduling was set manually."""
    manual = any(
        value is not None
        for value in (swap_ab, pingpong, mma_tiler_mnk, cluster_shape_mnk)
    )
    resolved_accum_mode = accum_mode or DEFAULT_ACCUM_MODE
    if not manual:
        selection = select_heuristic_config(
            scale_mode, tokens_per_rank, fc2_activation_scale_k=fc2_activation_scale_k,
            generate_c=generate_c, deterministic=deterministic,
            hidden=hidden, intermediate=intermediate, world_size=world_size,
            num_total_experts=num_total_experts, num_topk=num_topk,
            num_experts=num_experts, ranks_per_node=ranks_per_node,
            max_active_clusters=max_active_clusters,
        )
        if resolved_accum_mode == selection.config.accum_mode:
            return selection
        return HopperFp8ConfigSelection(
            config=replace(selection.config, accum_mode=resolved_accum_mode),
            source=selection.source,
            token_bucket=selection.token_bucket,
            tokens_per_expert=selection.tokens_per_expert,
        )

    resolved_swap_ab = bool(swap_ab)
    resolved_pingpong = bool(pingpong)
    if scale_mode == "blockwise" and fc2_activation_scale_k == 128 and resolved_pingpong:
        # The 1x128 h scale block needs 128 output channels per task tile;
        # ping-pong is an N128 / M128 schedule (64 channels).
        raise ValueError("blockwise FP8 has no ping-pong geometry (1x128 h scales need N256 / M256 tiles)")
    resolved_tile = mma_tiler_mnk or DEFAULT_MMA_TILER_MNK
    if resolved_swap_ab and resolved_tile == DEFAULT_MMA_TILER_MNK:
        resolved_tile = (128, 32, 128) if resolved_pingpong else (256, 32, 128)
    elif scale_mode == "blockwise" and fc2_activation_scale_k == 128 and resolved_tile == DEFAULT_MMA_TILER_MNK:
        resolved_tile = (64, 256, 128)
    return HopperFp8ConfigSelection(
        config=_apply_tail_split_env_override(
            HopperFp8Config(
                swap_ab=resolved_swap_ab,
                pingpong=resolved_pingpong,
                mma_tiler_mnk=resolved_tile,
                cluster_shape_mnk=(
                    cluster_shape_mnk or DEFAULT_CLUSTER_SHAPE_MNK
                ),
                accum_mode=resolved_accum_mode,
            )
        ),
        source="manual",
        token_bucket=None,
    )


@dataclass(frozen=True)
class HopperFp8CommPolicy:
    """Resolved balanced-route rank-dedup / token-back policy for Hopper FP8."""

    rank_dedup: str = "off"
    token_back_mode: Optional[str] = None
    striped_dispatch: bool = False
    parallel_short_scales: bool = False
    whole_training: bool = False


def select_hopper_fp8_comm_policy(
    workload: Optional[HopperMoeWorkload],
    *,
    scale_mode: str,
    device_name: str,
    automatic_rank_dedup: bool = True,
    rank_return_dtype: str = "bf16",
    generate_c: bool = False,
    deterministic: bool = False,
    gate_up_clamp: Optional[float] = None,
    training_direct_min_copies: Optional[int] = None,
    explicit_training_combine: bool = False,
) -> HopperFp8CommPolicy:
    """Select balanced-route rank-dedup and token-back overrides by Hopper board tier."""
    if workload is None:
        return HopperFp8CommPolicy()
    board = classify_hopper_board(device_name)
    normalized_scale = scale_mode.replace("-", "_")
    if board == "h200":
        if not (
            (automatic_rank_dedup or explicit_training_combine)
            and rank_return_dtype == "bf16"
            and (
                gate_up_clamp is None
                or (normalized_scale == "blockwise" and gate_up_clamp == 10.0)
            )
        ):
            return HopperFp8CommPolicy()
        if (
            workload.world_size == 4
            and normalized_scale == "blockwise"
            and not generate_c
            and gate_up_clamp is None
            and use_h200_residual_combine(workload)
        ):
            return HopperFp8CommPolicy("both", "reuse_dispatch_warps")
        if gate_up_clamp is None and use_h200_high_topk_dispatch(
            workload.world_size,
            workload.num_topk,
            workload.mean_tokens_per_expert,
            blockwise_training=generate_c and normalized_scale == "blockwise",
        ):
            return HopperFp8CommPolicy("dispatch")
        if (
            normalized_scale == "blockwise"
            and not generate_c
            and gate_up_clamp is None
            and use_h200_repaired_combine(workload)
        ):
            return HopperFp8CommPolicy("both", "reuse_dispatch_warps")
        if (
            generate_c
            and gate_up_clamp == 10.0
            and use_h200_training_whole_return(workload)
        ):
            return HopperFp8CommPolicy("both", "reuse_dispatch_warps", whole_training=True)
        if (
            not generate_c
            and gate_up_clamp == 10.0
            and use_dense_whole_token_return(
                workload.mean_tokens_per_expert,
                workload.num_topk,
                workload.world_size,
                workload.hidden,
                workload.intermediate,
            )
        ):
            return HopperFp8CommPolicy("both", "reuse_dispatch_warps")
        return HopperFp8CommPolicy()

    if board != "h100":
        return HopperFp8CommPolicy()

    if normalized_scale == "blockwise":
        if (
            automatic_rank_dedup
            and rank_return_dtype == "bf16"
            and not generate_c
            and gate_up_clamp is None
            and (
                use_h100_repaired_combine(workload)
                or use_h100_warp_route_masks(workload)
            )
        ):
            return HopperFp8CommPolicy("both", "reuse_dispatch_warps")
        striped_dispatch = (
            rank_return_dtype == "bf16"
            and not generate_c
            and gate_up_clamp is None
            and use_blockwise_striped_dispatch(workload)
        )
        if striped_dispatch or (
            automatic_rank_dedup
            and rank_return_dtype == "bf16"
            and not generate_c
            and gate_up_clamp is None
            and use_h100_high_fanout_dispatch(workload)
        ):
            return HopperFp8CommPolicy(
                "dispatch",
                striped_dispatch=striped_dispatch,
                parallel_short_scales=automatic_rank_dedup
                and use_parallel_short_row_scales(workload),
            )
        return HopperFp8CommPolicy()

    if (
        rank_return_dtype == "fp32"
        and not generate_c
        and gate_up_clamp is None
        and use_per_tensor_fp32_combine(workload)
    ):
        return HopperFp8CommPolicy("both", "reuse_dispatch_warps")
    if (
        rank_return_dtype == "bf16"
        and gate_up_clamp == 10.0
        and training_direct_min_copies == workload.num_topk
    ):
        return HopperFp8CommPolicy("both", "reuse_dispatch_warps")
    if use_per_tensor_dispatch(workload):
        return HopperFp8CommPolicy("dispatch")
    return HopperFp8CommPolicy()


__all__ = [
    "EP16_OVERRIDES",
    "EP8_OVERRIDES",
    "HEURISTIC_CONFIGS",
    "HopperFp8CommPolicy",
    "HopperFp8Config",
    "HopperFp8ConfigSelection",
    "HopperPushDispatchPolicy",
    "RankDedupPolicy",
    "TAIL_SPLIT_ENV",
    "TOKEN_BUCKETS",
    "TUNED_SHAPE_OVERRIDES",
    "balanced_rank_dedup_policy",
    "rank_source_stripe_rows",
    "resolve_hopper_fp8_config",
    "select_heuristic_config",
    "select_hopper_fp8_comm_policy",
    "select_hopper_fp8_push_policy",
    "tail_split_env_enabled",
    "token_bucket",
]
