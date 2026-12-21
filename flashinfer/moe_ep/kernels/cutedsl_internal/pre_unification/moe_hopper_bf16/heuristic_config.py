# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Workload-based Hopper BF16 launch selection.

Automatic selection requires complete shape/EP context. Explicit manual
geometry remains supported; there is no token-only table or fallback path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Optional, Tuple

from ..hopper.workload import (
    classify_hopper_board,
    HopperMoeWorkload,
    HopperPushDispatchPolicy,
    select_bf16_forward_geometry,
    select_hopper_bf16_push_policy,
    use_h200_high_topk_dispatch,
    workload_from_forward_context,
)

DEFAULT_MMA_TILER_MNK = (64, 128, 64)
DEFAULT_CLUSTER_SHAPE_MNK = (1, 1, 1)


DEFAULT_TOKEN_BACK_MODE = "epi_warps"
# BF16_TAIL_SPLIT=1 turns tail-split pair tasks on for every selected config
# with a 2-CTA token cluster; other geometries keep the workload policy value.
TAIL_SPLIT_ENV = "BF16_TAIL_SPLIT"


@dataclass(frozen=True)
class HopperBf16Config:
    swap_ab: bool
    pingpong: bool
    mma_tiler_mnk: Tuple[int, int, int]
    cluster_shape_mnk: Tuple[int, int, int]
    # Cross-rank fc2 write-back placement; epi_warps won every bucket
    # (4x H200 SXM, 5-6% ahead of reuse_dispatch_warps at 16384+).
    token_back_mode: str = DEFAULT_TOKEN_BACK_MODE
    # Scheduler group size in FC1 cluster tiles (None = one wave of clusters).
    # Several experts per group keep FC2 tiles from spinning on fc1_done right
    # behind their FC1 tiles; only matters for small experts.
    group_hint: Optional[int] = None
    # Tail-split pair tasks (see fc1_fc2_fuse_sched); legal only with a 2-CTA
    # token cluster: swap-AB cga (1,2,1) or non-swap cga (2,1,1).
    tail_split_pairs: bool = False
    epi_flag_batch: Tuple[int, int] = (2, 4)
    cluster_scale: float = 1.0
    inference_dispatch_stripe_rows: int = 0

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
class HopperBf16ConfigSelection:
    config: HopperBf16Config
    source: str
    token_bucket: Optional[int]
    tokens_per_expert: Optional[float] = None


def tail_split_env_enabled() -> bool:
    """Parse ``BF16_TAIL_SPLIT``; unset / ``0`` is off, ``1`` is on."""
    value = os.environ.get("BF16_TAIL_SPLIT", "0").strip()
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise ValueError(f"{TAIL_SPLIT_ENV} must be 0 or 1, got {value!r}.")


def _apply_tail_split_env_override(config: HopperBf16Config) -> HopperBf16Config:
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
    tokens_per_rank: int, *, hidden: Optional[int] = None,
    intermediate: Optional[int] = None, world_size: Optional[int] = None,
    num_total_experts: Optional[int] = None, num_topk: Optional[int] = None,
    generate_c: bool = False, deterministic: bool = False,
) -> HopperBf16ConfigSelection:
    """Select a launch; intermediate is the forward gate/up width."""
    workload = workload_from_forward_context(
        tokens_per_rank, num_topk=num_topk, world_size=world_size,
        num_total_experts=num_total_experts, hidden=hidden,
        intermediate_gateup=intermediate,
    )
    if workload is None:
        raise ValueError(
            "Automatic Hopper BF16 selection requires hidden, intermediate "
            "(gate/up width), world_size, num_total_experts and num_topk. "
            "Provide the full workload or explicitly select a manual geometry."
        )
    config = HopperBf16Config(**select_bf16_forward_geometry(
        workload, generate_c=generate_c, deterministic=deterministic,
    ).config_kwargs())
    # Interleave balanced source segments for narrow-intermediate H100 inference.
    # The runner enables this candidate only for opt-in automatic rank dedup.
    if (
        not generate_c and not deterministic and workload.world_size in (4, 8)
        and workload.world_size <= workload.num_topk <= 2 * workload.world_size
        and 2560 <= workload.hidden <= 3072
        and 2 * workload.intermediate <= workload.hidden <= 3 * workload.intermediate
        and 128 * workload.num_total_experts <= workload.routed_tokens_per_rank <= 512 * workload.num_total_experts
    ):
        config = replace(config, inference_dispatch_stripe_rows=1)

    return HopperBf16ConfigSelection(
        config=_apply_tail_split_env_override(config),
        source="workload_heuristic", token_bucket=None,
        tokens_per_expert=workload.mean_tokens_per_expert,
    )


def resolve_hopper_bf16_config(
    tokens_per_rank: int,
    *,
    swap_ab: Optional[bool] = None,
    pingpong: Optional[bool] = None,
    mma_tiler_mnk: Optional[Tuple[int, int, int]] = None,
    cluster_shape_mnk: Optional[Tuple[int, int, int]] = None,
    hidden: Optional[int] = None, intermediate: Optional[int] = None,
    world_size: Optional[int] = None, num_total_experts: Optional[int] = None,
    num_topk: Optional[int] = None, generate_c: bool = False,
    deterministic: bool = False,
) -> HopperBf16ConfigSelection:
    """Select the heuristic unless geometry or scheduling was set manually."""
    manual = any(
        value is not None
        for value in (swap_ab, pingpong, mma_tiler_mnk, cluster_shape_mnk)
    )
    if not manual:
        return select_heuristic_config(
            tokens_per_rank, hidden=hidden, intermediate=intermediate,
            world_size=world_size, num_total_experts=num_total_experts,
            num_topk=num_topk, generate_c=generate_c, deterministic=deterministic,
        )

    resolved_swap_ab = bool(swap_ab)
    resolved_pingpong = bool(pingpong)
    resolved_tile = mma_tiler_mnk or DEFAULT_MMA_TILER_MNK
    if resolved_swap_ab and resolved_tile == DEFAULT_MMA_TILER_MNK:
        resolved_tile = (128, 32, 64) if resolved_pingpong else (256, 32, 64)
    return HopperBf16ConfigSelection(
        config=_apply_tail_split_env_override(
            HopperBf16Config(
                swap_ab=resolved_swap_ab,
                pingpong=resolved_pingpong,
                mma_tiler_mnk=resolved_tile,
                cluster_shape_mnk=(
                    cluster_shape_mnk or DEFAULT_CLUSTER_SHAPE_MNK
                ),
            )
        ),
        source="manual",
        token_bucket=None,
    )


@dataclass(frozen=True)
class HopperBf16CommPolicy:
    """Resolved balanced-route rank-dedup policy for Hopper BF16."""

    rank_dedup: str = "off"
    rank_source_stripe_rows: int = 0


def select_hopper_bf16_comm_policy(
    workload: Optional[HopperMoeWorkload],
    *,
    device_name: str,
    inference_dispatch_stripe_rows: int = 0,
    generate_c: bool = False,
    deterministic: bool = False,
    rank_return_dtype: str = "bf16",
) -> HopperBf16CommPolicy:
    """Select balanced-route rank-dedup overrides by Hopper board tier."""
    if workload is None:
        return HopperBf16CommPolicy()
    board = classify_hopper_board(device_name)
    if board == "h100" and inference_dispatch_stripe_rows:
        return HopperBf16CommPolicy("dispatch", inference_dispatch_stripe_rows)
    if (
        board == "h200"
        and generate_c == deterministic
        and rank_return_dtype == "bf16"
        and use_h200_high_topk_dispatch(
            workload.world_size, workload.num_topk, workload.mean_tokens_per_expert
        )
    ):
        return HopperBf16CommPolicy("dispatch", 0)
    return HopperBf16CommPolicy()


__all__ = [
    "HopperBf16CommPolicy",
    "HopperBf16Config",
    "HopperBf16ConfigSelection",
    "HopperPushDispatchPolicy",
    "TAIL_SPLIT_ENV",
    "resolve_hopper_bf16_config",
    "select_heuristic_config",
    "select_hopper_bf16_comm_policy",
    "select_hopper_bf16_push_policy",
    "tail_split_env_enabled",
]
