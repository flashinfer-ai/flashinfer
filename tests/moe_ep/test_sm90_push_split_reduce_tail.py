# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for SM90 Push TopkReduce topk_idx forwarding and split_reduce_tail."""

from pathlib import Path

import pytest


def test_push_topk_reduce_passes_combine_sf_none_and_topk_idx_kwarg():
    root = Path(__file__).resolve().parents[2]
    src = (
        root / "flashinfer/moe_ep/kernels/cutedsl_megamoe/pre_unification/"
        "moe_hopper_fp8/push_megamoe_kernel_fp8.py"
    ).read_text()
    # combine_sf (2nd positional arg) must stay None; pass topk_idx by keyword.
    assert (
        "combine_target,\n"
        "                None,\n"
        "                output_activation,\n"
        "                score,\n"
        "                stream,\n"
        "                topk_idx=topk_idx,"
    ) in src
    assert "def _view_shared(self, base, name: str):" in src
    assert "split_reduce_tail: bool = False," in src
    assert 'not getattr(self, "_split_reduce_tail", False)' in src


def test_mxfp4_and_nvfp4_push_forward_split_reduce_tail():
    root = Path(__file__).resolve().parents[2]
    hm_src = (
        root / "flashinfer/moe_ep/shims/sm90/cutedsl_megamoe/hopper_mxfp4.py"
    ).read_text()
    assert 'return {"split_reduce_tail": self.config.split_reduce_tail}' in hm_src
    assert "does not support split_reduce_tail=True" not in hm_src

    hnv_src = (
        root / "flashinfer/moe_ep/shims/sm90/cutedsl_megamoe/hopper_nvfp4.py"
    ).read_text()
    assert "**super()._push_kernel_extra_kwargs()," in hnv_src
    assert '("split_reduce_tail", c.split_reduce_tail),' in hnv_src
    assert "def run_with_addend(" in hnv_src


def test_mxfp4_addend_m1_resolves_push_with_split_reduce_tail():
    pytest.importorskip("torch")
    from flashinfer.moe_ep.shims.sm90.cutedsl_megamoe.hopper_mxfp4 import (
        _resolve_hopper_mxfp4_mega_moe_config,
    )

    cfg = _resolve_hopper_mxfp4_mega_moe_config(
        384, 1, 6, 5120, 2304, 0, 8, split_reduce_tail=True
    )
    assert cfg.dispatch_mode == "push"
    assert cfg.split_reduce_tail is True
