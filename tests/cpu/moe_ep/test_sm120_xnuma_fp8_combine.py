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
    assert fp8.ret_row_bytes == 5120 + (5120 // 32) * 2 == 5440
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


@pytest.mark.parametrize("xl_mod", _layout_modules())
def test_p1_2_stage_ring_defaults_and_mixed_bucket_min_stage_stride(xl_mod, monkeypatch):
    monkeypatch.delenv("MEGAMOE_XNUMA_STAGE_RING_SLOTS", raising=False)
    layout_cls = xl_mod.XnumaLayout
    full = layout_cls(
        world=8,
        n_cross=7,
        experts_per_rank=48,
        tokens_per_rank=8192,
        topk=6,
        hidden=5120,
        fsplit=1,
        chunks=8,
        rlc=True,
        fp8_combine=True,
        stage_ring_slots=0,
    )
    ring = layout_cls(
        world=8,
        n_cross=7,
        experts_per_rank=48,
        tokens_per_rank=8192,
        topk=6,
        hidden=5120,
        fsplit=1,
        chunks=8,
        rlc=True,
        fp8_combine=True,
    )
    assert ring.effective_stage_ring_slots == xl_mod.DEFAULT_STAGE_RING_SLOTS == 512
    assert ring.stage_stride == 512 * ring.slot_bytes
    assert ring.stage_stride < full.stage_stride
    assert full.reserved_bytes - ring.reserved_bytes > 250 * 1024 * 1024

    # Opt-out via env var restores full stage_stride == ret_stride.
    monkeypatch.setenv("MEGAMOE_XNUMA_STAGE_RING_SLOTS", "0")
    opt_out = layout_cls(
        world=8,
        n_cross=7,
        experts_per_rank=48,
        tokens_per_rank=8192,
        topk=6,
        hidden=5120,
        fsplit=1,
        chunks=8,
        rlc=True,
        fp8_combine=True,
    )
    assert opt_out.effective_stage_ring_slots == 0
    assert opt_out.stage_stride == opt_out.ret_stride

    # Mixed-bucket min_stage_stride expands region.stage_stride to cover non-RLC buckets.
    monkeypatch.delenv("MEGAMOE_XNUMA_STAGE_RING_SLOTS", raising=False)
    non_rlc = layout_cls(
        world=8,
        n_cross=7,
        experts_per_rank=48,
        tokens_per_rank=128,
        topk=6,
        hidden=5120,
        fsplit=1,
        chunks=8,
        rlc=False,
        fp8_combine=False,
    )
    mixed = layout_cls(
        world=8,
        n_cross=7,
        experts_per_rank=48,
        tokens_per_rank=8192,
        topk=6,
        hidden=5120,
        fsplit=1,
        chunks=8,
        rlc=True,
        fp8_combine=True,
        min_ret_stride=non_rlc.ret_stride,
        min_stage_stride=non_rlc.stage_stride,
    )
    assert mixed.stage_stride >= non_rlc.stage_stride


@pytest.mark.parametrize("xl_mod", _layout_modules())
def test_p1_4_compact_same_numa_combine_k(xl_mod, monkeypatch):
    monkeypatch.delenv("MEGAMOE_XNUMA_FUSE_SCATTER_K3", raising=False)
    monkeypatch.delenv("MEGAMOE_XNUMA_COMPACT_SAME_NUMA_CO", raising=False)
    assert xl_mod.select_xnuma_fuse_scatter_k3(16, 8, 5120, ocomb=False) is False
    assert xl_mod.select_xnuma_fuse_scatter_k3(32, 8, 5120, ocomb=False) is True
    assert xl_mod.select_xnuma_fuse_scatter_k3(64, 8, 5120, ocomb=False) is True
    assert xl_mod.select_xnuma_fuse_scatter_k3(8192, 8, 5120, ocomb=False) is True
    assert xl_mod.select_xnuma_fuse_scatter_k3(8192, 8, 5120, ocomb=True) is False
    # EP8 self (n_cross=7, n_same=1): combine_k shrinks 6 -> 1
    assert (
        xl_mod.select_xnuma_combine_k(
            rlc=True,
            ocomb=False,
            direct_ret=False,
            fuse_scatter_k3=True,
            compact_shadow_co=True,
            world=8,
            n_cross=7,
            topk=6,
        )
        == 1
    )
    # EP8 2-NUMA (n_cross=4, n_same=4): combine_k shrinks 6 -> 4
    assert (
        xl_mod.select_xnuma_combine_k(
            rlc=True,
            ocomb=False,
            direct_ret=False,
            fuse_scatter_k3=True,
            compact_shadow_co=True,
            world=8,
            n_cross=4,
            topk=6,
        )
        == 4
    )
    # Non-RLC or non-fused falls back to full topk
    assert (
        xl_mod.select_xnuma_combine_k(
            rlc=False,
            ocomb=False,
            direct_ret=False,
            fuse_scatter_k3=True,
            compact_shadow_co=True,
            world=8,
            n_cross=7,
            topk=6,
        )
        == 6
    )
    assert (
        xl_mod.select_xnuma_combine_k(
            rlc=True,
            ocomb=False,
            direct_ret=False,
            fuse_scatter_k3=False,
            compact_shadow_co=True,
            world=8,
            n_cross=7,
            topk=6,
        )
        == 6
    )
    # Opt-out via env var restores full topk
    monkeypatch.setenv("MEGAMOE_XNUMA_COMPACT_SAME_NUMA_CO", "0")
    assert (
        xl_mod.select_xnuma_combine_k(
            rlc=True,
            ocomb=False,
            direct_ret=False,
            fuse_scatter_k3=True,
            compact_shadow_co=True,
            world=8,
            n_cross=7,
            topk=6,
        )
        == 6
    )


def test_p1_1_and_p1_3_kernel_workspace_contracts(monkeypatch):
    import cutlass
    from flashinfer.moe_ep.kernels.flashinfer.sm120_nvfp4_split.moe_sm120_nvfp4_split.megamoe_kernel import (
        Sm120MegaMoENvfp4SwapABKernel,
    )
    from flashinfer.moe_ep.kernels.flashinfer.sm120_split.moe_sm120_mxfp4mxfp8_split.megamoe_kernel import (
        Sm120MegaMoEMxfp8SwapABKernel as Sm120MegaMoEW4A8SwapABKernel,
    )
    from flashinfer.moe_ep.kernels.flashinfer.sm120_split.moe_sm120_mxfp8_split.megamoe_kernel import (
        Sm120MegaMoEMxfp8SwapABKernel,
    )

    common_pos = ((128, 64, 128), (1, 1, 1), False, 48, 64, 64)
    common_kw = dict(
        static_expert_shape=(48, 9216, 5120),
        dispatch_compute_overlap=True,
        world_size=8,
        local_rank=0,
        num_topk=6,
        max_tokens_per_rank=8192,
        hidden=5120,
        comm_backend="p2p_direct",
        ibgda_dispatch_chunk_tokens=32,
        fc2_output_dtype=cutlass.BFloat16,
        rank_local_combine=True,
        split_role="k1",
    )
    for k_cls, extra_kw, expected_alias_h in (
        (Sm120MegaMoEW4A8SwapABKernel, {}, 2560),
        (Sm120MegaMoEMxfp8SwapABKernel, {}, 2560),
        (Sm120MegaMoENvfp4SwapABKernel, {"sf_vec_size": 16}, 1280),
    ):
        monkeypatch.delenv("MEGAMOE_RLC_ALIAS_L1_BUF", raising=False)
        k_on = k_cls(*common_pos, **extra_kw, **common_kw)
        assert k_on.rlc_alias_hidden_elems == expected_alias_h
        # P1-3: src_token_topk_idx is [E_loc, W, T] (not [E_loc, W, T * K])
        src_spec = k_on._shared_region_by_name["src_token_topk_idx"]
        assert tuple(src_spec.shape) == (48, 8, 8192)
        loc_on, _ = k_on.get_workspace_sizes()

        monkeypatch.setenv("MEGAMOE_RLC_ALIAS_L1_BUF", "0")
        k_off = k_cls(*common_pos, **extra_kw, **common_kw)
        assert k_off.rlc_alias_hidden_elems == 0
        loc_off, _ = k_off.get_workspace_sizes()
        # P1-1 saves pool_capacity * alias_h * 2 bytes of local_workspace
        assert loc_off - loc_on >= k_on.pool_token_capacity * expected_alias_h * 2 - 4096


@pytest.mark.parametrize("xl_mod", _layout_modules())
def test_p1_c1_fp8_scale_bytes_bf16_default_and_fp32_opt_out(xl_mod, monkeypatch):
    monkeypatch.delenv("MEGAMOE_XNUMA_FP8_SCALE_FMT", raising=False)
    assert xl_mod.select_xnuma_fp8_scale_bytes() == 2
    bf16_sc = xl_mod.XnumaLayout(
        world=8, n_cross=7, experts_per_rank=48, tokens_per_rank=4096,
        topk=6, hidden=5120, fsplit=1, rlc=True, fp8_combine=True,
    )
    assert bf16_sc.fp8_scale_bytes == 2
    assert bf16_sc.ret_row_bytes == 5440
    assert bf16_sc.slot_bytes == 5456

    monkeypatch.setenv("MEGAMOE_XNUMA_FP8_SCALE_FMT", "fp32")
    assert xl_mod.select_xnuma_fp8_scale_bytes() == 4
    fp32_sc = xl_mod.XnumaLayout(
        world=8, n_cross=7, experts_per_rank=48, tokens_per_rank=4096,
        topk=6, hidden=5120, fsplit=1, rlc=True, fp8_combine=True,
    )
    assert fp32_sc.fp8_scale_bytes == 4
    assert fp32_sc.ret_row_bytes == 5760
    assert fp32_sc.slot_bytes == 5776
    assert bf16_sc.reserved_bytes < fp32_sc.reserved_bytes
