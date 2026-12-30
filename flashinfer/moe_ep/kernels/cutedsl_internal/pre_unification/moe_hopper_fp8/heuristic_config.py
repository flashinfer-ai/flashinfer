# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Workload-based Hopper FP8 launch selection.

Automatic selection requires complete shape/EP context. Explicit manual
geometry remains supported; there is no token-only table or fallback path.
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
    value = os.environ.get("FP8_TAIL_SPLIT", "0").strip()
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


def select_heuristic_config(
    scale_mode: str,
    tokens_per_rank: int,
    *,
    generate_c: bool = False,
    deterministic: bool = False,
    hidden: Optional[int] = None,
    intermediate: Optional[int] = None,
    world_size: Optional[int] = None,
    num_total_experts: Optional[int] = None,
    num_topk: Optional[int] = None,
    max_active_clusters: Optional[int] = None,
) -> HopperFp8ConfigSelection:
    """Select a launch; intermediate is the FC1 gate/up width.

    max_active_clusters is the effective budget for the selected cluster
    shape, not an SM count. None preserves the hardware-independent estimate.
    """
    normalized_scale_mode = scale_mode.replace("-", "_")
    if normalized_scale_mode not in ("blockwise", "per_tensor"):
        raise ValueError(f"Unsupported FP8 scale mode: {scale_mode!r}")
    workload = workload_from_forward_context(
        tokens_per_rank, num_topk=num_topk, world_size=world_size,
        num_total_experts=num_total_experts, hidden=hidden,
        intermediate_gateup=intermediate,
    )
    if workload is None:
        raise ValueError(
            "Automatic Hopper FP8 selection requires hidden, intermediate "
            "(gate/up width), world_size, num_total_experts and num_topk. "
            "Provide the full workload or explicitly select a manual geometry."
        )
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
    generate_c: bool = False,
    deterministic: bool = False,
    hidden: Optional[int] = None,
    intermediate: Optional[int] = None,
    world_size: Optional[int] = None,
    num_total_experts: Optional[int] = None,
    num_topk: Optional[int] = None,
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
            scale_mode, tokens_per_rank, generate_c=generate_c, deterministic=deterministic,
            hidden=hidden, intermediate=intermediate, world_size=world_size,
            num_total_experts=num_total_experts, num_topk=num_topk,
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
    if scale_mode == "blockwise" and resolved_pingpong:
        # The 1x128 h scale block needs 128 output channels per task tile;
        # ping-pong is an N128 / M128 schedule (64 channels).
        raise ValueError("blockwise FP8 has no ping-pong geometry (1x128 h scales need N256 / M256 tiles)")
    resolved_tile = mma_tiler_mnk or DEFAULT_MMA_TILER_MNK
    if resolved_swap_ab and resolved_tile == DEFAULT_MMA_TILER_MNK:
        resolved_tile = (128, 32, 128) if resolved_pingpong else (256, 32, 128)
    elif scale_mode == "blockwise" and resolved_tile == DEFAULT_MMA_TILER_MNK:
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
    "HopperFp8CommPolicy",
    "HopperFp8Config",
    "HopperFp8ConfigSelection",
    "HopperPushDispatchPolicy",
    "RankDedupPolicy",
    "TAIL_SPLIT_ENV",
    "balanced_rank_dedup_policy",
    "rank_source_stripe_rows",
    "resolve_hopper_fp8_config",
    "select_heuristic_config",
    "select_hopper_fp8_comm_policy",
    "select_hopper_fp8_push_policy",
    "tail_split_env_enabled",
]
