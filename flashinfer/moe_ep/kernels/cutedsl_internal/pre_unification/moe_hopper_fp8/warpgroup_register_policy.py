# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Host policy for complete SM90 warpgroup register allocations."""


def fit_uniform_warpgroup_registers(
    n_epi, threads, desired_epi, dispatch, n_token_back, token_back,
    producer_min, offload, offload_regs, budget=65536,
):
    """Fit whole producer, math, dispatch and optional token-back groups.

    ``setmaxnreg`` must execute uniformly across all four warps in a group.
    A dedicated store warp therefore reserves its register count for its
    whole producer group. Fall back to inline stores when that reservation
    would take registers away from the requested math allocation.
    """
    if n_epi <= 0 or n_epi % 4 or n_token_back not in (0, 4):
        raise ValueError("Register roles must cover complete four-warp groups")
    if threads != 32 * (n_epi + 8 + n_token_back) or threads > 1024:
        raise ValueError("CTA thread count does not match its register roles")
    counts = (desired_epi, dispatch, token_back, producer_min, offload_regs)
    if any(count < 24 or count > 256 or count % 8 for count in counts):
        raise ValueError("Register counts must be multiples of eight in [24, 256]")

    entry = min(256, budget // threads) // 8 * 8
    pool = entry * threads
    other = 32 * (4 * dispatch + n_token_back * token_back)
    producer = max(producer_min, offload_regs) if offload else producer_min
    available = (pool - other - 128 * producer) // (32 * n_epi) // 8 * 8
    keep_offload = bool(offload and available >= desired_epi)
    if offload and not keep_offload:
        producer = producer_min
        available = (pool - other - 128 * producer) // (32 * n_epi) // 8 * 8
    epilogue = min(desired_epi, available)
    if not 24 <= epilogue <= 256 or epilogue < entry:
        raise ValueError("No valid math register increase fits the CTA pool")
    required = 32 * (n_epi * epilogue + 4 * producer) + other
    if required > pool or pool > budget:
        raise ValueError("Warpgroup register allocations exceed the CTA pool")
    return dict(
        epilogue=epilogue, producer=producer, entry=entry, pool=pool,
        required=required, offload=keep_offload,
        enable_early=bool(offload and not keep_offload),
    )
