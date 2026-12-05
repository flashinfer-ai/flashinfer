# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Host-side scheduling policy for an explicitly enabled Hopper shared MLP.

H200 EP8 scheduling and dense shared geometry. This policy never enables
fusion or changes a routed-only launch. Shared geometry uses the actual
dense row count and resident grid instead of inheriting a routed expert tile.
"""
from typing import Optional, Tuple

from .workload import HopperMoeWorkload

SHARED_EXPERT_SCHEDULES = ("auto", "shared_first", "split")


def select_shared_expert_tile(
    workload: Optional[HopperMoeWorkload],
    shared_intermediate: int,
    *,
    shared_precision: str,
    routed_precision: Optional[str] = None,
    backward: bool,
    resident_ctas: int,
    epilogue_warps: int,
    gpu_name: str = "",
    swap_ab: bool = False,
    canonical_weights: bool = True,
    pingpong: bool = False,
) -> Optional[Tuple[int, int, int]]:
    """Choose a dense BF16 shared tile independently of the routed tile.

    Shared rows are actual tokens/rank; routed rows are divided among experts.
    Use native BF16 K64 and M128 from half a resident CTA wave in either
    direction. None retains the owner's geometry. Explicit schedules bypass
    this automatic policy.
    """
    device = gpu_name.upper().split()
    if (workload is None or shared_precision != "bf16" or swap_ab
            or not canonical_weights or "H200" not in device
            or "MIG" in device or "NVL" in device or workload.world_size != 8
            or pingpong or resident_ctas <= 0 or epilogue_warps not in (4, 8)
            or (backward and epilogue_warps != 4)):
        return None
    hidden, intermediate = workload.hidden, workload.intermediate
    if (shared_intermediate != intermediate or not 2048 <= hidden <= 8192
            or 4 * intermediate < hidden or 2 * intermediate > hidden
            or workload.num_total_experts < 2 * workload.world_size * workload.num_topk):
        return None
    tile_n = 128 if epilogue_warps == 4 else 256
    if (not backward and routed_precision == "bf16" and epilogue_warps == 4
            and 3 * shared_intermediate > hidden
            and workload.tokens_per_rank % 128 == 0):
        wide_tasks = (workload.tokens_per_rank // 128) * (
            (2 * shared_intermediate + 255) // 256)
        if wide_tasks >= 4 * resident_ctas:
            tile_n = 256
    channels = shared_intermediate if backward else 2 * shared_intermediate
    tiles = ((workload.tokens_per_rank + 127) // 128) * ((channels + tile_n - 1) // tile_n)
    if 2 * tiles < resident_ctas:
        return None if backward else (64, tile_n, 64)
    return (128, tile_n, 64)


def select_shared_expert_schedule(
    workload: Optional[HopperMoeWorkload],
    shared_intermediate: int,
    *,
    routed_precision: str,
    shared_precision: str,
    backward: bool = False,
    gpu_name: str = "",
    schedule: str = "auto",
    swap_ab: bool = False,
    canonical_weights: bool = True,
    shared_tile: Optional[Tuple[int, int, int]] = None,
    resident_ctas: Optional[int] = None,
) -> str:
    """Resolve a shared-only schedule, preserving explicit overrides.

    The workload must describe the actual local token count, not the owner's
    allocation capacity. Missing metadata, other GPUs/EP sizes or weight
    layouts, uncalibrated width ratios and a different shared width retain
    shared_first. The measured layout is non-SwapAB with canonical W1.

    All density boundaries use integer cross-products of the *mean* expert
    load; rounding the load up would incorrectly admit fractional boundaries.
    """
    if schedule not in SHARED_EXPERT_SCHEDULES:
        raise ValueError(f"Unknown shared expert schedule: {schedule!r}")
    if shared_intermediate <= 0:
        raise ValueError("shared intermediate must be positive")
    if routed_precision not in ("bf16", "fp8_blockwise"):
        raise ValueError("shared scheduling supports BF16/FP8 blockwise routed")
    if shared_precision not in ("bf16", "fp8_blockwise"):
        raise ValueError("shared precision must be bf16 or fp8_blockwise")
    if shared_precision == "fp8_blockwise" and routed_precision != "fp8_blockwise":
        raise ValueError("FP8 shared requires FP8 blockwise routed")
    if schedule != "auto":
        return schedule
    if (workload is None or shared_precision == "fp8_blockwise"
            or swap_ab or not canonical_weights):
        return "shared_first"
    device = gpu_name.upper().split()
    if ("H200" not in device or "MIG" in device or "NVL" in device
            or workload.world_size != 8):
        return "shared_first"
    hidden, intermediate = workload.hidden, workload.intermediate
    if (shared_intermediate != intermediate or not 2048 <= hidden <= 8192
            or 4 * intermediate < hidden or 2 * intermediate > hidden):
        return "shared_first"

    narrow = 3 * shared_intermediate <= hidden
    if backward:
        if (shared_tile in ((128, 128, 64), (128, 256, 64))
                and resident_ctas is not None and resident_ctas > 0):
            shared_tasks = ((workload.tokens_per_rank + 127) // 128) * (
                (shared_intermediate + shared_tile[1] - 1) // shared_tile[1])
            if (2 * shared_tasks >= resident_ctas and shared_tasks < (4 if narrow else 16) * resident_ctas
                    and (routed_precision == "fp8_blockwise" or narrow)):
                return "split"
        return "shared_first"

    if shared_tile is not None:
        if routed_precision == "bf16":
            return "split" if narrow and shared_tile[0] == 128 else "shared_first"
        if (shared_tile[0] == 128 and resident_ctas is not None and resident_ctas > 0):
            shared_tasks = ((workload.tokens_per_rank + 127) // 128) * (
                (2 * shared_intermediate + shared_tile[1] - 1) // shared_tile[1])
            if 2 * shared_tasks >= resident_ctas and shared_tasks < 4 * resident_ctas:
                return "split"
        return "shared_first"

    routes = workload.tokens_per_rank * workload.num_topk * workload.world_size
    experts = workload.num_total_experts
    if routed_precision == "fp8_blockwise":
        # Short routed queues can hide the deferred shared FC2 in combine.
        if routes <= 32 * experts and (narrow or routes >= 16 * experts):
            return "split"
    return "shared_first"
