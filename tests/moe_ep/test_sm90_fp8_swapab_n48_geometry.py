# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for SM90 blockwise FP8 Swap-AB N=48 decode geometry."""

import pytest

from flashinfer.moe_ep.kernels.cutedsl_megamoe.pre_unification.hopper.workload import (
    HopperMoeWorkload,
    select_fp8_forward_geometry,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "tokens,ep,topk,total_experts,hidden,intermediate",
    [
        # DeepSeek-V4.1 M=256 (mu=32.0)
        (256, 8, 6, 384, 5120, 2304),
        # GLM-5.3 M=128 (mu=32.0)
        (128, 8, 8, 256, 6144, 2048),
        # DeepSeek-V4-Pro M=256 (mu=32.0)
        (256, 8, 6, 384, 7168, 6144),
        # Narrow intermediate M=64 (mu=32.0, I<=1024 -> spill-free N=48)
        (64, 8, 8, 128, 4096, 1024),
        # Upper edge of Poisson-tail band (mu=37.5)
        (150, 8, 8, 256, 6144, 2048),
        # Lower edge of Poisson-tail band (mu=30.0)
        (120, 8, 8, 256, 6144, 2048),
    ],
)
def test_poisson_tail_band_selects_spill_free_swapab_n48(
    tokens, ep, topk, total_experts, hidden, intermediate
):
    wl = HopperMoeWorkload(
        tokens_per_rank=tokens,
        world_size=ep,
        num_topk=topk,
        num_total_experts=total_experts,
        hidden=hidden,
        intermediate=intermediate,
    )
    geom = select_fp8_forward_geometry(
        wl, generate_c=False, deterministic=False, scale_mode="blockwise"
    )
    assert geom.swap_ab is True
    assert geom.mma_tiler_mnk == (256, 48, 128)
    assert geom.cluster_shape_mnk == (2, 1, 1)
    assert geom.group_hint is not None


def test_below_and_above_band_boundaries_preserved():
    # mu=28.44 < 30 stays on Swap-AB N=32.
    wl_below = HopperMoeWorkload(
        tokens_per_rank=128,
        num_topk=8,
        world_size=8,
        num_total_experts=288,
        hidden=4096,
        intermediate=2048,
    )
    g_below = select_fp8_forward_geometry(
        wl_below, generate_c=False, deterministic=False, scale_mode="blockwise"
    )
    assert g_below.swap_ab is True
    assert g_below.mma_tiler_mnk == (256, 32, 128)

    # mu > 38 stays on Non-Swap-AB [64, 256, 128].
    for wl_above in (
        HopperMoeWorkload(
            tokens_per_rank=256,
            num_topk=8,
            world_size=8,
            num_total_experts=288,
            hidden=4096,
            intermediate=2048,
        ),
        HopperMoeWorkload(
            tokens_per_rank=256,
            num_topk=8,
            world_size=8,
            num_total_experts=256,
            hidden=6144,
            intermediate=2048,
        ),
        HopperMoeWorkload(
            tokens_per_rank=512,
            num_topk=6,
            world_size=8,
            num_total_experts=384,
            hidden=5120,
            intermediate=2304,
        ),
    ):
        g_above = select_fp8_forward_geometry(
            wl_above, generate_c=False, deterministic=False, scale_mode="blockwise"
        )
        assert g_above.swap_ab is False
        assert g_above.mma_tiler_mnk == (64, 256, 128)


def test_training_and_per_tensor_unaffected():
    wl = HopperMoeWorkload(
        tokens_per_rank=128,
        num_topk=8,
        world_size=8,
        num_total_experts=256,
        hidden=6144,
        intermediate=2048,
    )
    g_train = select_fp8_forward_geometry(
        wl, generate_c=True, deterministic=True, scale_mode="blockwise"
    )
    # Deterministic training keeps its non-clustered _short_fp8_token_tile path.
    assert g_train.cluster_shape_mnk == (1, 1, 1)
    assert g_train.group_hint == 264
    g_pt = select_fp8_forward_geometry(
        wl, generate_c=False, deterministic=False, scale_mode="per_tensor"
    )
    assert g_pt.mma_tiler_mnk != (256, 48, 128)
