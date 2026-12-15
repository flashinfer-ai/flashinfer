# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for analytical density-driven SM90 MXFP4 decode defaults."""

from pathlib import Path

from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.mxfp4_optimization import (
    hopper_mxfp4_fused_default_tactic,
    select_mxfp4_density_default_tactic,
)


def test_density_defaults_tile_progression_k256():
    # Generic EP8 MoE shape (H=5120, I=2304, E=384, K=6 -> E_local=48).
    common = dict(
        hidden=5120, intermediate=2304, num_experts=384, world_size=8, num_topk=6
    )

    # mu <= 4 -> native N=8 single-CTA dynamic schedule with decode flags
    for m in (4, 8, 16, 32):
        t = select_mxfp4_density_default_tactic(m, **common)
        assert t is not None
        assert t["mma_tiler_mnk"] == (256, 8, 256)
        assert t["cluster_shape_mnk"] == (1, 1, 1)
        assert t["load_balance_mode"] == "atomic_counter"
        assert t["active_dispatch_warps"] == 1
        assert t["solo_dispatch_preamble"] is True
        assert t["early_cta_exit"] is True
        assert t["skip_empty_epilogue"] is True

    # 4 < mu <= 8 -> N=16
    t64 = select_mxfp4_density_default_tactic(64, **common)
    assert t64 is not None
    assert t64["mma_tiler_mnk"] == (256, 16, 256)
    assert t64["solo_dispatch_preamble"] is True
    assert t64["early_cta_exit"] is True

    # 8 < mu <= 40 -> N=32 + compact pull buffer for 5 AB stages
    for m in (128, 256):
        t = select_mxfp4_density_default_tactic(m, **common)
        assert t is not None
        assert t["mma_tiler_mnk"] == (256, 32, 256)
        assert t["compact_pull_buffer"] is True
        assert t["active_dispatch_warps"] == 1
        assert t.get("early_cta_exit", False) is (m <= 128)

    # mu > 40 -> returns None so prefill keeps legacy folded N=64 fallback
    for m in (512, 2048):
        assert select_mxfp4_density_default_tactic(m, **common) is None


def test_density_defaults_k128_and_guards():
    # Non-256-divisible hidden/intermediate falls back to K=128 cleanly.
    t = select_mxfp4_density_default_tactic(
        16, hidden=2560, intermediate=640, num_experts=512, world_size=8, num_topk=10
    )
    assert t is not None
    assert t["mma_tiler_mnk"] == (256, 8, 128)

    # Single-rank world_size=1 and invalid/non-positive inputs return None cleanly.
    assert (
        select_mxfp4_density_default_tactic(
            16, hidden=5120, intermediate=2304, num_experts=48, world_size=1, num_topk=6
        )
        is None
    )
    assert (
        select_mxfp4_density_default_tactic(
            0, hidden=5120, intermediate=2304, num_experts=384, world_size=8, num_topk=6
        )
        is None
    )
    assert (
        select_mxfp4_density_default_tactic(
            16, hidden=0, intermediate=2304, num_experts=384, world_size=8, num_topk=6
        )
        is None
    )
    assert (
        select_mxfp4_density_default_tactic(
            16,
            hidden=5120,
            intermediate=2304,
            num_experts=384,
            world_size=8,
            num_topk=6,
            fc1_activation="relu2",
            fc2_act_scale_k=64,
        )
        is None
    )

    # Existing measured tables still take precedence.
    measured = hopper_mxfp4_fused_default_tactic(
        64, hidden=7168, intermediate=3072, num_experts=384, world_size=8, num_topk=6
    )
    assert measured is not None


def test_kernel_overlap_and_fc2_h128_gate_invariants():
    root = Path(__file__).resolve().parents[2]
    mk_src = (
        root / "flashinfer/moe_ep/kernels/cutedsl_megamoe/pre_unification/"
        "moe_hopper_fp8/megamoe_kernel_fp8.py"
    ).read_text()
    assert "and not tc.compact_pull_buffer" not in mk_src
    assert "not self.rank_dedup and not self.token_back_standalone" in mk_src
    assert "skip_empty_epilogue=True," in mk_src

    km_src = (
        root / "flashinfer/moe_ep/kernels/cutedsl_megamoe/pre_unification/"
        "moe_hopper_fp8/kernel_mxfp4_fp8_glu_fc12_swapab.py"
    ).read_text()
    assert "self.enable_token_comm" in km_src
    assert "self.epi_reg_cnt >= 176" in km_src
    assert "self.wgmma_tile_n <= 32" in km_src

    tc_src = (
        root / "flashinfer/moe_ep/kernels/cutedsl_megamoe/pre_unification/"
        "comm/token_comm.py"
    ).read_text()
    assert "fail_sleep_cycles=20," in tc_src
