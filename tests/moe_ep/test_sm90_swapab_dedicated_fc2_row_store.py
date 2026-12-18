# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for zero-stage-loss dedicated 4 KiB SMEM FC2 row stores on N=8/N=16."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest

pytestmark = pytest.mark.cpu_only


def _load_mxfp4_fc2_row_methods():
    path = (
        Path(__file__).resolve().parents[2]
        / "flashinfer/moe_ep/kernels/cutedsl_megamoe/pre_unification/"
        "moe_hopper_fp8/kernel_mxfp4_fp8_glu_fc12_swapab.py"
    )
    src = path.read_text()
    tree = ast.parse(src)
    ns = {"Optional": Optional}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in (
            "fc2_row_store_blocker",
            "_fc2_row_store_apply",
        ):
            mod = ast.Module(body=[node], type_ignores=[])
            ast.fix_missing_locations(mod)
            exec(compile(mod, str(path), "exec"), ns)
    return ns["fc2_row_store_blocker"], ns["_fc2_row_store_apply"]


def _make_stub(*, tile_n: int, bytes_per_stage: int, dedicated_fits: bool):
    blocker, apply_fn = _load_mxfp4_fc2_row_methods()
    epilogue = SimpleNamespace(
        bytes_per_stage=bytes_per_stage,
        _fc2_row_stores=False,
        _fc2_row_group8=False,
        _fc2_row_dedicated_smem=False,
    )
    stub = SimpleNamespace(
        enable_token_comm=True,
        fp8_scale_mode="mxfp4_hybrid",
        fc1_activation="swiglu",
        enable_nccl_gin=False,
        combine_format=SimpleNamespace(is_quantized=False),
        pingpong=False,
        token_back_by_dispatch=False,
        fc2_in_kernel_topk_reduce=False,
        tail_split_pairs=False,
        dedup_combine=False,
        grouped_token_back=False,
        whole_token_return=False,
        mma_tiler_mnk=(256, tile_n, 256),
        static_expert_shape=(48, 4608, 5120),
        epilogue=epilogue,
        _mxfp4_fc2_row_store=True,
        _fc2_row_dedicated_smem_fits=dedicated_fits,
    )
    stub.fc2_row_store_blocker = lambda: blocker(stub)
    apply_fn(stub)
    return stub


def test_dedicated_fc2_row_store_n8_and_n16_when_zero_stage_loss():
    for tile_n, bps in ((8, 512), (16, 1024)):
        ok = _make_stub(tile_n=tile_n, bytes_per_stage=bps, dedicated_fits=True)
        assert ok.fc2_row_store_blocker() is None
        assert ok.epilogue._fc2_row_stores is True
        assert ok.epilogue._fc2_row_dedicated_smem is True
        assert ok.epilogue._fc2_row_group8 is True

        blocked = _make_stub(tile_n=tile_n, bytes_per_stage=bps, dedicated_fits=False)
        assert blocked.fc2_row_store_blocker() is not None
        assert blocked.epilogue._fc2_row_stores is False
        assert blocked.epilogue._fc2_row_dedicated_smem is False

    # N=32 (2048 B) keeps shared sC reuse without dedicated SMEM.
    n32 = _make_stub(tile_n=32, bytes_per_stage=2048, dedicated_fits=False)
    assert n32.epilogue._fc2_row_stores is True
    assert n32.epilogue._fc2_row_dedicated_smem is False
    assert n32.epilogue._fc2_row_group8 is True


def test_epilogue_and_kernel_dedicated_sfc2row_wiring():
    root = Path(__file__).resolve().parents[2]
    epi_src = (
        root / "flashinfer/moe_ep/kernels/cutedsl_megamoe/pre_unification/"
        "moe_hopper_fp8/epilogue_fp8_swapab.py"
    ).read_text()
    assert "def fc2_row_stage_bytes" in epi_src
    assert "self.fc2_row_stage_bytes" in epi_src
    assert "smem_fc2_row_buffer=None" in epi_src
    assert "not self._fc2_row_dedicated_smem" in epi_src

    k_src = (
        root / "flashinfer/moe_ep/kernels/cutedsl_megamoe/pre_unification/"
        "moe_hopper_fp8/kernel_fp8_glu_fc12_swapab.py"
    ).read_text()
    assert "c_bytes_total + self.num_c_stage * 2048 + 128" in k_src
    assert "ab_with_fc2_row == self.num_ab_stage" in k_src
    assert "except ValueError:" in k_src
    assert "self.nvfp4_smem_budget = _saved_nvfp4_budget" in k_src
    assert "sFc2Row = smem.allocate_tensor(" in k_src
    assert '_run_kwargs["smem_fc2_row_buffer"] = sFc2Row' in k_src

    hm_src = (
        root / "flashinfer/moe_ep/shims/sm90/cutedsl_megamoe/hopper_mxfp4.py"
    ).read_text()
    assert "mxfp4_fc2_row_store=c.fc2_row_store," in hm_src
    assert "fc2_row_store=config.fc2_row_store," in hm_src
