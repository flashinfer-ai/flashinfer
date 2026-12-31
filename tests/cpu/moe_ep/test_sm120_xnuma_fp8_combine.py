"""CPU unit tests for SM120 MegaMoE P0-2/P0-3 xnuma layout & defaults across W4A8, W8A8, and NVFP4."""

from __future__ import annotations

import pytest


def _layout_modules():
    from flashinfer.moe_ep.kernels.flashinfer.sm120_nvfp4_split.moe_sm120_nvfp4_split.transport import (
        xnuma_layout as nvfp4_xl,
    )
    from flashinfer.moe_ep.kernels.flashinfer.sm120_split.moe_sm120_mxfp4mxfp8_split.transport import (
        xnuma_layout as w4a8_xl,
    )
    from flashinfer.moe_ep.kernels.flashinfer.sm120_split.moe_sm120_mxfp8_split.transport import (
        xnuma_layout as w8a8_xl,
    )

    return [
        pytest.param(w4a8_xl, id="w4a8"),
        pytest.param(w8a8_xl, id="w8a8"),
        pytest.param(nvfp4_xl, id="nvfp4"),
    ]


def _layout_classes():
    return [
        pytest.param(p.values[0].XnumaLayout, id=p.id) for p in _layout_modules()
    ]


@pytest.mark.parametrize("layout_cls", _layout_classes())
def test_fp8_combine_layout_row_bytes_and_strides(layout_cls):
    bf16 = layout_cls(
        world=16,
        n_cross=12,
        experts_per_rank=24,
        tokens_per_rank=4096,
        topk=6,
        hidden=5120,
        fsplit=1,
        chunks=4,
        rlc=True,
        fp8_combine=False,
    )
    fp8 = layout_cls(
        world=16,
        n_cross=12,
        experts_per_rank=24,
        tokens_per_rank=4096,
        topk=6,
        hidden=5120,
        fsplit=1,
        chunks=4,
        rlc=True,
        fp8_combine=True,
    )
    assert bf16.ret_row_bytes == 10240
    assert fp8.ret_row_bytes == 5120 + (5120 // 32) * 4 == 5760
    assert fp8.ret_stride < bf16.ret_stride
    assert fp8.reserved_bytes < bf16.reserved_bytes


@pytest.mark.parametrize("layout_cls", _layout_classes())
def test_fp8_combine_requires_rlc_and_block32_hidden(layout_cls):
    with pytest.raises(ValueError):
        layout_cls(
            world=8,
            n_cross=4,
            experts_per_rank=48,
            tokens_per_rank=1024,
            topk=6,
            hidden=5120,
            fsplit=1,
            rlc=False,
            fp8_combine=True,
        )
    with pytest.raises(ValueError):
        layout_cls(
            world=8,
            n_cross=4,
            experts_per_rank=48,
            tokens_per_rank=1024,
            topk=6,
            hidden=5136,
            fsplit=1,
            rlc=True,
            fp8_combine=True,
        )


@pytest.mark.parametrize("xl_mod", _layout_modules())
def test_p0_3_fp8_combine_default_on_and_opt_out(xl_mod, monkeypatch):
    monkeypatch.delenv("MEGAMOE_XNUMA_FP8_COMBINE", raising=False)
    assert xl_mod.select_xnuma_fp8_combine(rlc=True, direct_ret=False, hidden=5120) is True
    assert xl_mod.select_xnuma_fp8_combine(rlc=False, direct_ret=False, hidden=5120) is False
    assert xl_mod.select_xnuma_fp8_combine(rlc=True, direct_ret=True, hidden=5120) is False
    for off in ("0", "false", "no", "off"):
        monkeypatch.setenv("MEGAMOE_XNUMA_FP8_COMBINE", off)
        assert xl_mod.select_xnuma_fp8_combine(rlc=True, direct_ret=False, hidden=5120) is False


@pytest.mark.parametrize("xl_mod", _layout_modules())
def test_p0_2_compact_shadow_co_default_on_and_opt_out(xl_mod, monkeypatch):
    monkeypatch.delenv("MEGAMOE_XNUMA_COMPACT_SHADOW_CO", raising=False)
    assert xl_mod.select_xnuma_compact_shadow_co(rlc=True) is True
    assert xl_mod.select_xnuma_compact_shadow_co(rlc=False) is False
    for off in ("0", "false", "no", "off"):
        monkeypatch.setenv("MEGAMOE_XNUMA_COMPACT_SHADOW_CO", off)
        assert xl_mod.select_xnuma_compact_shadow_co(rlc=True) is False


@pytest.mark.parametrize("layout_cls", _layout_classes())
def test_p0_3_mixed_bucket_min_ret_stride(layout_cls):
    small_non_rlc = layout_cls(
        world=8,
        n_cross=7,
        experts_per_rank=48,
        tokens_per_rank=128,
        topk=6,
        hidden=5120,
        fsplit=2,
        chunks=8,
        rlc=False,
        fp8_combine=False,
    )
    large_fp8 = layout_cls(
        world=8,
        n_cross=7,
        experts_per_rank=48,
        tokens_per_rank=8192,
        topk=6,
        hidden=5120,
        fsplit=2,
        chunks=8,
        rlc=True,
        fp8_combine=True,
        min_ret_stride=small_non_rlc.ret_stride,
    )
    assert large_fp8.ret_stride >= small_non_rlc.ret_stride
    # Forced min_ret_stride larger than natural FP8 stride expands ret_stride
    forced = small_non_rlc.ret_stride * 100
    expanded = layout_cls(
        world=8,
        n_cross=7,
        experts_per_rank=48,
        tokens_per_rank=512,
        topk=6,
        hidden=5120,
        fsplit=2,
        chunks=8,
        rlc=True,
        fp8_combine=True,
        min_ret_stride=forced,
    )
    assert expanded.ret_stride >= forced


def test_p0_3_shim_fp8_combine_default_on(monkeypatch):
    from flashinfer.moe_ep.shims.sm120.nvfp4_split_cutedsl import runtime as nvfp4_rt
    from flashinfer.moe_ep.shims.sm120.split_cutedsl import runtime as w4a8_rt
    from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import runtime as w8a8_rt

    monkeypatch.delenv("MEGAMOE_XNUMA_FP8_COMBINE", raising=False)
    for rt in (w8a8_rt, w4a8_rt, nvfp4_rt):
        assert rt._xnuma_fp8_combine_enabled() is True
    monkeypatch.setenv("MEGAMOE_XNUMA_FP8_COMBINE", "0")
    for rt in (w8a8_rt, w4a8_rt, nvfp4_rt):
        assert rt._xnuma_fp8_combine_enabled() is False
