# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for SM90 MXFP4 universal runtime dynamic narrow-N WGMMA."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_only


def _load_tail_widths_fn():
    path = (
        Path(__file__).resolve().parents[2]
        / "flashinfer/moe_ep/kernels/cutedsl_megamoe/pre_unification/"
        "moe_hopper_fp8/megamoe_kernel_fp8.py"
    )
    tree = ast.parse(path.read_text())
    ns = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ClassDef)
            and node.name == "Sm90MegaMoESwapABMxfp4Fp8Kernel"
        ):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_tail_widths":
                    mod = ast.Module(body=[item], type_ignores=[])
                    ast.fix_missing_locations(mod)
                    exec(compile(mod, str(path), "exec"), ns)
                    return ns["_tail_widths"]
    raise AssertionError("_tail_widths not found on Sm90MegaMoESwapABMxfp4Fp8Kernel")


class Sm90MegaMoESwapABMxfp4Fp8Kernel(SimpleNamespace):
    pass


def _make_mxfp4_stub(
    *,
    mma_tiler_mnk=(256, 64, 256),
    wgmma_tile_m=128,
    wgmma_tile_n=None,
    fp8_scale_mode="mxfp4_hybrid",
    fc1_ready_mode="tile",
    pingpong=False,
    tail_split_pairs=False,
    fold_producer_warps=True,
    fc2_in_kernel_topk_reduce=False,
    rank_dedup=False,
    grouped_token_back=False,
    token_back_standalone=False,
    enable_token_back=False,
):
    return Sm90MegaMoESwapABMxfp4Fp8Kernel(
        mma_tiler_mnk=mma_tiler_mnk,
        wgmma_tile_m=wgmma_tile_m,
        wgmma_tile_n=mma_tiler_mnk[1] if wgmma_tile_n is None else wgmma_tile_n,
        fp8_scale_mode=fp8_scale_mode,
        _mxfp4_fc1_ready_mode=fc1_ready_mode,
        pingpong=pingpong,
        tail_split_pairs=tail_split_pairs,
        fold_producer_warps=fold_producer_warps,
        fc2_in_kernel_topk_reduce=fc2_in_kernel_topk_reduce,
        rank_dedup=rank_dedup,
        token_comm=SimpleNamespace(
            grouped_token_back=grouped_token_back,
            token_back_standalone=token_back_standalone,
            enable_token_back=enable_token_back,
        ),
    )


@pytest.mark.parametrize(
    "tiler,expected",
    [
        ((256, 8, 128), ()),
        ((256, 8, 256), ()),
        ((256, 16, 128), ()),
        ((256, 16, 256), ()),
        ((256, 32, 128), (8, 16)),
        ((256, 32, 256), (8, 16)),
        ((256, 48, 128), (8, 16, 32)),
        ((256, 64, 128), (8, 16, 32)),
        ((256, 64, 256), (8, 16, 32)),
        ((256, 72, 128), (8, 16, 32)),
        ((256, 80, 128), (8, 16, 32)),
    ],
)
def test_mxfp4_tail_widths_by_tile_shape(tiler, expected):
    tail_widths = _load_tail_widths_fn()
    for folded in (False, True):
        stub = _make_mxfp4_stub(mma_tiler_mnk=tiler, fold_producer_warps=folded)
        assert tail_widths(stub) == expected


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        dict(mma_tiler_mnk=(128, 64, 256), wgmma_tile_m=64),
        dict(mma_tiler_mnk=(256, 64, 256), wgmma_tile_m=64),
        dict(mma_tiler_mnk=(256, 64, 256), wgmma_tile_n=32),
        dict(mma_tiler_mnk=(256, 64, 64)),
        dict(fp8_scale_mode="blockwise"),
        dict(fc1_ready_mode="k256"),
        dict(pingpong=True),
        dict(tail_split_pairs=True),
        dict(fc2_in_kernel_topk_reduce=True),
        dict(rank_dedup=True),
        dict(grouped_token_back=True),
        dict(token_back_standalone=True),
        dict(enable_token_back=True),
    ],
)
def test_mxfp4_tail_widths_safety_guards(bad_kwargs):
    tail_widths = _load_tail_widths_fn()
    stub = _make_mxfp4_stub(**bad_kwargs)
    assert tail_widths(stub) == ()


def test_mxfp4_k256_narrow_layer_dispatch_present():
    src = (
        Path(__file__).resolve().parents[2]
        / "flashinfer/moe_ep/kernels/cutedsl_megamoe/pre_unification/"
        "moe_hopper_fp8/kernel_mxfp4_fp8_glu_fc12_swapab.py"
    ).read_text()
    assert "_mma_mxfp4_hybrid_fc1_k256" in src
    assert "_mma_mxfp4_hybrid_fc2_k256_half" in src
    assert "_mma_mxfp4_hybrid_narrow_layer" in src
    assert "len(widths) == 1" in src
    assert "len(widths) == 2" in src
    assert "widths[2]" in src
