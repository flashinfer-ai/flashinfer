"""CPU unit tests for SM120 MegaMoE opt-in FP8 cross-NUMA RLC combine layout across W4A8, W8A8, and NVFP4."""

from __future__ import annotations

import pytest


def _layout_classes():
    from flashinfer.moe_ep.kernels.flashinfer.sm120_nvfp4_split.moe_sm120_nvfp4_split.transport.xnuma_layout import (
        XnumaLayout as Nvfp4XnumaLayout,
    )
    from flashinfer.moe_ep.kernels.flashinfer.sm120_split.moe_sm120_mxfp4mxfp8_split.transport.xnuma_layout import (
        XnumaLayout as W4a8XnumaLayout,
    )
    from flashinfer.moe_ep.kernels.flashinfer.sm120_split.moe_sm120_mxfp8_split.transport.xnuma_layout import (
        XnumaLayout as W8a8XnumaLayout,
    )

    return [
        pytest.param(W4a8XnumaLayout, id="w4a8"),
        pytest.param(W8a8XnumaLayout, id="w8a8"),
        pytest.param(Nvfp4XnumaLayout, id="nvfp4"),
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
