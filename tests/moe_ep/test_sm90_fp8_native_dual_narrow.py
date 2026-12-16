"""CPU-only contract tests for SM90 Native FP8 dual-orientation narrow-N fast path."""

from __future__ import annotations

import ast
from pathlib import Path


def _base() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "flashinfer/moe_ep/kernels/cutedsl_megamoe/pre_unification/moe_hopper_fp8"
    )


def test_shared_epilogue_helpers_hoisted_without_duplication():
    common = (_base() / "epilogue_fp8_common.py").read_text()
    swapab = (_base() / "epilogue_fp8_swapab.py").read_text()
    native = (_base() / "epilogue_fp8.py").read_text()

    for sym in (
        "stmatrix_x4_trans_b16",
        "opaque_copy_b32",
        "lds_stg_128b",
        "transpose_token_group_bf16x8",
    ):
        assert f"def {sym}(" in common
        assert f"def {sym}(" not in swapab
        assert sym in swapab
        assert sym in native


def test_native_dual_swapab_capability_guards_smem_probe_and_zero_token_drain():
    kern = (_base() / "kernel_fp8_glu_fc12.py").read_text()
    epi = (_base() / "epilogue_fp8.py").read_text()

    tree = ast.parse(kern)
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "Sm90SwigluFp8Fc12Kernel"
    )
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    elig = ast.get_source_segment(kern, methods["_dual_swapab_eligible"])
    assert elig is not None
    for guard in (
        'self.fp8_scale_mode == "blockwise"',
        "== (64, 256, 128)",
        "not self.pingpong",
        "not self.m_wg_split",
        "not self.generate_c",
        "not self.use_fc2_tma_store",
        "not self.fc2_in_kernel_topk_reduce",
        "not self.fc1_store_offload",
        "% 128 == 0",
    ):
        assert guard in elig

    run_dual = ast.get_source_segment(kern, methods["run_dual_swapab_wgmma_task_tile"])
    assert run_dual is not None
    assert "work_tile_info.valid_tokens_in_cta_tile == cutlass.Int32(0)" in run_dual
    assert 'cute.arch.fence_proxy("async.shared", space="cta")' in run_dual

    assert "ab_with_w48 == self.num_ab_stage" in kern
    assert "ab_with_w32 == self.num_ab_stage" in kern
    assert "widths = (16, 32, 48)" in kern
    assert "widths = (16, 32)" in kern
    assert "widths = (16,)" in kern

    assert "def _run_fc1_epilogue_dual_swapab(" in epi
    assert "def _run_fc2_epilogue_dual_swapab(" in epi
    assert "def _run_fc1_dual_swapab_half(" in epi
    assert "def _run_fc2_dual_swapab_half(" in epi
    assert "def set_dual_swapab_widths(" in epi


def test_native_dual_swapab_places_full_m64_hot_path_first():
    epi = (_base() / "epilogue_fp8.py").read_text()
    tree = ast.parse(epi)
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "Fp8GluEpilogue"
    )
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    for name in ("_run_fc1_half_tile", "_run_fc2_half_tile"):
        seg = ast.get_source_segment(epi, methods[name])
        assert seg is not None
        idx_gt = seg.index("work_tile_info.valid_tokens_in_cta_tile > cutlass.Int32(w_max)")
        idx_le = seg.index("work_tile_info.valid_tokens_in_cta_tile <= cutlass.Int32(w0)")
        assert idx_gt < idx_le
