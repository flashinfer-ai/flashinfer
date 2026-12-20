# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for batch-invariant MoE weight lifecycle APIs:
- ``BACKEND_KEY`` on all five ``BatchInvariant*Config`` classes
- ``prepare_weights`` / ``prepare_quantized_weights`` flags (``inplace``, ``gate_first``, ``prepared``, ``out``)
- ``BatchInvariantFp8BlockConfig.prepare_quantized_weights`` (DeepSeekFp8-128/32 & MXFP8)
- Symmetric ``restore_weights`` (including 128x4 swizzled scale unswizzling & padding truncation)
"""

from __future__ import annotations

import pytest
import torch

from flashinfer.fused_moe import (
    BatchInvariantBf16Config,
    BatchInvariantFp4Config,
    BatchInvariantFp8BlockConfig,
    BatchInvariantFp8PerTensorConfig,
    BatchInvariantW4A16Config,
    MoEWeightPack,
    QuantConfig,
    QuantFormat,
    ReLU2,
)
from flashinfer.fused_moe.batch_invariant.runner import BatchInvariantBf16Runner
from flashinfer.fused_moe.batch_invariant.runner_fp4 import BatchInvariantFp4Runner
from flashinfer.fused_moe.batch_invariant.runner_fp8 import (
    BatchInvariantFp8PerTensorRunner,
)
from flashinfer.fused_moe.batch_invariant.runner_fp8_block import (
    BatchInvariantFp8BlockRunner,
)
from flashinfer.fused_moe.batch_invariant.runner_w4a16 import (
    BatchInvariantW4A16Runner,
)


def _swap_halves(w: torch.Tensor) -> torch.Tensor:
    half = w.shape[1] // 2
    return torch.cat([w[:, half:], w[:, :half]], dim=1).contiguous()


def _rand_e4m3(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.bfloat16).to(torch.float8_e4m3fn)


# ----------------------------------------------------------------------------- BACKEND_KEY


def test_backend_keys_match_runners_and_weight_pack():
    pairs = [
        (BatchInvariantBf16Config, BatchInvariantBf16Runner),
        (BatchInvariantFp8BlockConfig, BatchInvariantFp8BlockRunner),
        (BatchInvariantFp8PerTensorConfig, BatchInvariantFp8PerTensorRunner),
        (BatchInvariantFp4Config, BatchInvariantFp4Runner),
        (BatchInvariantW4A16Config, BatchInvariantW4A16Runner),
    ]
    for cfg_cls, runner_cls in pairs:
        assert runner_cls.backend_key == cfg_cls.BACKEND_KEY
        pack = MoEWeightPack()
        sentinel = {"dummy": 1}
        pack.prepare_for(cfg_cls.BACKEND_KEY, sentinel)
        assert pack.get_view(runner_cls.backend_key) is sentinel


# ----------------------------------------------------------------------------- BF16


@pytest.mark.parametrize("gate_first", [False, True])
def test_bf16_prepare_inplace_prepared_and_restore(gate_first: bool):
    E, I, H = 4, 32, 64
    g = torch.Generator().manual_seed(10 + int(gate_first))
    w1_up_gate = torch.randn(E, 2 * I, H, generator=g, dtype=torch.bfloat16)
    w2 = torch.randn(E, H, I, generator=g, dtype=torch.bfloat16)
    w1_in = _swap_halves(w1_up_gate) if gate_first else w1_up_gate.clone()

    ref_view = BatchInvariantBf16Config.prepare_weights(w1_up_gate, w2)
    out_view = BatchInvariantBf16Config.prepare_weights(
        w1_in.clone(), w2, gate_first=gate_first
    )
    assert torch.equal(out_view["w1i"], ref_view["w1i"])
    assert torch.equal(out_view["w2"], w2)

    w1_ip = w1_in.clone()
    ptr_before = w1_ip.data_ptr()
    ip_view = BatchInvariantBf16Config.prepare_weights(
        w1_ip, w2, inplace=True, gate_first=gate_first
    )
    assert ip_view["w1i"].data_ptr() == ptr_before
    assert w1_ip.data_ptr() == ptr_before
    assert torch.equal(ip_view["w1i"], ref_view["w1i"])

    # prepared=True aliases already-interleaved storage with no re-permutation
    prep_view = BatchInvariantBf16Config.prepare_weights(w1_ip, w2, prepared=True)
    assert prep_view["w1i"].data_ptr() == ptr_before
    assert prep_view["w2"].data_ptr() == w2.data_ptr()
    assert torch.equal(prep_view["w1i"], ref_view["w1i"])

    # out-of-place restore
    restored_oop = BatchInvariantBf16Config.restore_weights(
        w1_ip, inplace=False, gate_first=gate_first
    )
    assert restored_oop.data_ptr() != ptr_before
    assert torch.equal(restored_oop, w1_in)

    # in-place restore preserves data_ptr and recovers original order bit-for-bit
    restored_ip = BatchInvariantBf16Config.restore_weights(
        w1_ip, inplace=True, gate_first=gate_first
    )
    assert restored_ip.data_ptr() == ptr_before
    assert torch.equal(w1_ip, w1_in)


def test_bf16_ungated_and_mutually_exclusive_flags():
    E, I, H = 2, 16, 32
    w1 = torch.randn(E, I, H, dtype=torch.bfloat16)
    w2 = torch.randn(E, H, I, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="mutually exclusive"):
        BatchInvariantBf16Config.prepare_weights(w1, w2, inplace=True, prepared=True)

    ptr = w1.data_ptr()
    view = BatchInvariantBf16Config.prepare_weights(
        w1, w2, activation=ReLU2(), inplace=True, gate_first=True
    )
    assert view["w1i"].data_ptr() == ptr
    assert not view["gated"]
    restored = BatchInvariantBf16Config.restore_weights(
        w1, activation=ReLU2(), inplace=True, gate_first=True
    )
    assert restored.data_ptr() == ptr


# ----------------------------------------------------------------------------- FP8 Per-Tensor


@pytest.mark.parametrize("gate_first", [False, True])
def test_fp8_per_tensor_lifecycle_and_out_buffer_reuse(gate_first: bool):
    E, I, H = 4, 32, 64
    w1_up_gate = _rand_e4m3((E, 2 * I, H), seed=21)
    w2 = _rand_e4m3((E, H, I), seed=22)
    w1_in = _swap_halves(w1_up_gate) if gate_first else w1_up_gate.clone()
    s_w1 = torch.linspace(0.5, 1.5, E, dtype=torch.float32)
    s_w2 = torch.linspace(0.25, 1.25, E, dtype=torch.float32)
    s_x = torch.tensor([0.5], dtype=torch.float32)
    s_inter = torch.tensor([0.25], dtype=torch.float32)

    ref_view = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
        w1_up_gate, s_w1, w2, s_w2, w1_input_scale=s_x, w2_input_scale=s_inter
    )

    w1_ip = w1_in.clone()
    ptr_w1 = w1_ip.data_ptr()
    v1 = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
        w1_ip,
        s_w1,
        w2,
        s_w2,
        w1_input_scale=s_x,
        w2_input_scale=s_inter,
        inplace=True,
        gate_first=gate_first,
    )
    assert v1["w1q"].data_ptr() == ptr_w1
    assert torch.equal(v1["w1q"].view(torch.uint8), ref_view["w1q"].view(torch.uint8))

    # Reload new scales into existing view buffers via out=v1 (CUDA graph / memory_saver safe)
    scale_keys = ("s_w1", "s_w2", "s_x", "s_inter", "m_x", "m_inter")
    ptrs_before = {k: v1[k].data_ptr() for k in scale_keys}
    new_s_w1 = s_w1 * 2.0
    new_s_w2 = s_w2 * 3.0
    new_s_x = torch.tensor([2.0], dtype=torch.float32)
    new_s_inter = torch.tensor([4.0], dtype=torch.float32)
    v2 = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
        w1_ip,
        new_s_w1,
        w2,
        new_s_w2,
        w1_input_scale=new_s_x,
        w2_input_scale=new_s_inter,
        prepared=True,
        out=v1,
    )
    for k in scale_keys:
        assert v2[k].data_ptr() == ptrs_before[k], f"{k} changed address"
    assert torch.equal(v2["s_w1"], new_s_w1)
    assert torch.equal(v2["m_x"], torch.tensor([0.5], dtype=torch.float32))
    assert torch.equal(v2["m_inter"], torch.tensor([0.25], dtype=torch.float32))
    assert v2["w1q"].data_ptr() == ptr_w1

    # Restore w1 in-place back to original order
    BatchInvariantFp8PerTensorConfig.restore_weights(
        w1_ip, inplace=True, gate_first=gate_first
    )
    assert w1_ip.data_ptr() == ptr_w1
    assert torch.equal(w1_ip.view(torch.uint8), w1_in.view(torch.uint8))

    with pytest.raises(ValueError, match="mutually exclusive"):
        BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
            w1_ip,
            s_w1,
            w2,
            s_w2,
            w1_input_scale=s_x,
            w2_input_scale=s_inter,
            inplace=True,
            prepared=True,
        )


# ----------------------------------------------------------------------------- FP8 Block (DeepSeekFp8 & MXFP8)


@pytest.mark.parametrize("block", [128, 32])
@pytest.mark.parametrize("gate_first", [False, True])
def test_fp8_block_deepseek_prepare_quantized_and_restore(block: int, gate_first: bool):
    E, I, H = 2, 128, 128
    quant = QuantConfig(
        weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
    )
    w1_up_gate = _rand_e4m3((E, 2 * I, H), seed=30 + block)
    w2 = _rand_e4m3((E, H, I), seed=31 + block)
    g = torch.Generator().manual_seed(32 + block)
    s1_up_gate = torch.rand(E, (2 * I) // block, H // block, generator=g) + 0.1
    s2 = torch.rand(E, H // block, I // block, generator=g) + 0.1

    w1_in = _swap_halves(w1_up_gate) if gate_first else w1_up_gate.clone()
    s1_in = _swap_halves(s1_up_gate) if gate_first else s1_up_gate.clone()

    ref = BatchInvariantFp8BlockConfig.prepare_quantized_weights(
        w1_up_gate, s1_up_gate, w2, s2, quant=quant
    )
    assert ref["quant"] == "deepseek_fp8"
    assert ref["deepseek_fp8_block_size"] == block

    w1_ip = w1_in.clone()
    s1_ip = s1_in.clone()
    ptr_w1, ptr_s1 = w1_ip.data_ptr(), s1_ip.data_ptr()
    v1 = BatchInvariantFp8BlockConfig.prepare_quantized_weights(
        w1_ip,
        s1_ip,
        w2,
        s2,
        quant=quant,
        deepseek_fp8_block_size=block,
        inplace=True,
        gate_first=gate_first,
    )
    assert v1["w1"].data_ptr() == ptr_w1
    assert v1["w1_sf"].data_ptr() == ptr_s1
    assert torch.equal(v1["w1"].view(torch.uint8), ref["w1"].view(torch.uint8))
    assert torch.equal(v1["w1_sf"], ref["w1_sf"])
    assert torch.equal(v1["w2_sf"], s2)

    # prepared=True + out=v1 keeps every pointer fixed
    s1_new = s1_ip * 2.0
    s2_new = s2 * 3.0
    ptr_s2 = v1["w2_sf"].data_ptr()
    v2 = BatchInvariantFp8BlockConfig.prepare_quantized_weights(
        w1_ip, s1_new, w2, s2_new, quant=quant, prepared=True, out=v1
    )
    assert v2["w1"].data_ptr() == ptr_w1
    assert v2["w1_sf"].data_ptr() == ptr_s1
    assert v2["w2_sf"].data_ptr() == ptr_s2
    assert torch.equal(v2["w1_sf"], s1_new)
    assert torch.equal(v2["w2_sf"], s2_new)

    # Restore back to canonical order (with original s1_ip values restored first)
    s1_ip.copy_(ref["w1_sf"])
    w1_rest, s1_rest = BatchInvariantFp8BlockConfig.restore_weights(
        w1_ip,
        quant=quant,
        w1_block_scale=s1_ip,
        inplace=True,
        gate_first=gate_first,
    )
    assert w1_rest.data_ptr() == ptr_w1
    assert s1_rest.data_ptr() == ptr_s1
    assert torch.equal(w1_rest.view(torch.uint8), w1_in.view(torch.uint8))
    assert torch.equal(s1_rest, s1_in)


@pytest.mark.parametrize("I,H", [(64, 96), (128, 128)])
@pytest.mark.parametrize("gate_first", [False, True])
def test_fp8_block_mxfp8_prepare_quantized_swizzle_out_and_restore(
    I: int, H: int, gate_first: bool
):
    """Covers both padded (H=96, I=64 -> 128x4 swizzle expands storage) and exact shapes."""
    E = 3
    quant = QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8)
    w1_up_gate = _rand_e4m3((E, 2 * I, H), seed=40 + I)
    w2 = _rand_e4m3((E, H, I), seed=41 + H)
    g = torch.Generator().manual_seed(42 + I + H)
    s1_up_gate = torch.randint(
        1, 250, (E, 2 * I, H // 32), generator=g, dtype=torch.uint8
    )
    s2 = torch.randint(1, 250, (E, H, I // 32), generator=g, dtype=torch.uint8)

    w1_in = _swap_halves(w1_up_gate) if gate_first else w1_up_gate.clone()
    s1_in = _swap_halves(s1_up_gate) if gate_first else s1_up_gate.clone()

    ref = BatchInvariantFp8BlockConfig.prepare_quantized_weights(
        w1_up_gate, s1_up_gate, w2, s2, quant=quant
    )
    assert ref["quant"] == "mxfp8"

    w1_ip = w1_in.clone()
    ptr_w1 = w1_ip.data_ptr()
    v1 = BatchInvariantFp8BlockConfig.prepare_quantized_weights(
        w1_ip, s1_in, w2, s2, quant=quant, inplace=True, gate_first=gate_first
    )
    assert v1["w1"].data_ptr() == ptr_w1
    assert torch.equal(v1["w1"].view(torch.uint8), ref["w1"].view(torch.uint8))
    assert torch.equal(v1["w1_sf"], ref["w1_sf"])
    assert torch.equal(v1["w2_sf"], ref["w2_sf"])

    # prepared=True accepts already-interleaved w1 and 128x4 swizzled scales zero-copy
    v_prep = BatchInvariantFp8BlockConfig.prepare_quantized_weights(
        v1["w1"], v1["w1_sf"], v1["w2"], v1["w2_sf"], quant=quant, prepared=True
    )
    assert v_prep["w1"].data_ptr() == ptr_w1
    assert v_prep["w1_sf"].data_ptr() == v1["w1_sf"].data_ptr()
    assert v_prep["w2_sf"].data_ptr() == v1["w2_sf"].data_ptr()

    # out=v1 rewrites swizzled scale buffers in place with new linear scales
    ptr_sf1, ptr_sf2 = v1["w1_sf"].data_ptr(), v1["w2_sf"].data_ptr()
    s1_mod = ((s1_in.to(torch.int32) + 7) % 250 + 1).to(torch.uint8)
    s2_mod = ((s2.to(torch.int32) + 11) % 250 + 1).to(torch.uint8)
    v_out = BatchInvariantFp8BlockConfig.prepare_quantized_weights(
        w1_in.clone(), s1_mod, w2, s2_mod, quant=quant, gate_first=gate_first, out=v1
    )
    assert v_out["w1_sf"].data_ptr() == ptr_sf1
    assert v_out["w2_sf"].data_ptr() == ptr_sf2

    # restore_weights unswizzles + truncates 128x4 padding back to exact linear shape!
    w1_r, s1_r, s2_r = BatchInvariantFp8BlockConfig.restore_weights(
        w1_ip,
        quant=quant,
        w1_block_scale=v_out["w1_sf"],
        w2_block_scale=v_out["w2_sf"],
        hidden_size=H,
        intermediate_size=I,
        inplace=True,
        gate_first=gate_first,
    )
    assert w1_r.data_ptr() == ptr_w1
    assert torch.equal(w1_r.view(torch.uint8), w1_in.view(torch.uint8))
    assert s1_r.shape == s1_mod.shape
    assert s2_r.shape == s2_mod.shape
    assert torch.equal(s1_r, s1_mod)
    assert torch.equal(s2_r, s2_mod)


# ----------------------------------------------------------------------------- FP4 (NVFP4 / MXFP4 / MXFP4xMXFP8)


@pytest.mark.parametrize(
    "quant,intermediate,block,I,H",
    [
        (None, "per_token", 16, 64, 96),
        (None, "static", 16, 64, 96),
        (
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4),
            "per_token",
            32,
            64,
            96,
        ),
        (
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
            "per_token",
            32,
            128,
            128,
        ),
    ],
)
@pytest.mark.parametrize("gate_first", [False, True])
def test_fp4_lifecycle_out_and_restore(
    quant, intermediate: str, block: int, I: int, H: int, gate_first: bool
):
    E = 3
    is_nvfp4 = quant is None
    g = torch.Generator().manual_seed(60 + block + int(gate_first))
    w1_up_gate = torch.randint(
        0, 256, (E, 2 * I, H // 2), generator=g, dtype=torch.uint8
    )
    w2 = torch.randint(0, 256, (E, H, I // 2), generator=g, dtype=torch.uint8)
    s1_up_gate = torch.randint(
        1, 200, (E, 2 * I, H // block), generator=g, dtype=torch.uint8
    )
    s2 = torch.randint(1, 200, (E, H, I // block), generator=g, dtype=torch.uint8)
    w1_in = _swap_halves(w1_up_gate) if gate_first else w1_up_gate.clone()
    s1_in = _swap_halves(s1_up_gate) if gate_first else s1_up_gate.clone()

    extra = {}
    if is_nvfp4:
        extra["w1_global_scale"] = torch.linspace(0.5, 1.5, E, dtype=torch.float32)
        extra["w2_global_scale"] = torch.linspace(0.25, 0.75, E, dtype=torch.float32)
        if intermediate == "static":
            extra["intermediate_scales"] = torch.linspace(
                1.0, 2.0, E, dtype=torch.float32
            )

    ref = BatchInvariantFp4Config.prepare_quantized_weights(
        w1_up_gate,
        s1_up_gate,
        w2,
        s2,
        quant=quant,
        intermediate=intermediate,
        **extra,
    )

    w1_ip = w1_in.clone()
    ptr_w1 = w1_ip.data_ptr()
    v1 = BatchInvariantFp4Config.prepare_quantized_weights(
        w1_ip,
        s1_in,
        w2,
        s2,
        quant=quant,
        intermediate=intermediate,
        inplace=True,
        gate_first=gate_first,
        **extra,
    )
    assert v1["gemm1_weights"].data_ptr() == ptr_w1
    assert torch.equal(v1["gemm1_weights"], ref["gemm1_weights"])
    assert torch.equal(v1["gemm1_weights_scale"], ref["gemm1_weights_scale"])
    assert torch.equal(v1["gemm2_weights_scale"], ref["gemm2_weights_scale"])

    # prepared=True aliases already-prepared weights & 128x4 swizzled scales zero-copy
    v_prep = BatchInvariantFp4Config.prepare_quantized_weights(
        v1["gemm1_weights"],
        v1["gemm1_weights_scale"],
        v1["gemm2_weights"],
        v1["gemm2_weights_scale"],
        quant=quant,
        intermediate=intermediate,
        prepared=True,
        **extra,
    )
    assert v_prep["gemm1_weights"].data_ptr() == ptr_w1
    assert (
        v_prep["gemm1_weights_scale"].data_ptr() == v1["gemm1_weights_scale"].data_ptr()
    )

    # out=v1 refreshes swizzled scales and NVFP4 derived scalars in place (CUDA graph safe)
    tracked = ["gemm1_weights_scale", "gemm2_weights_scale"]
    if is_nvfp4:
        tracked.extend(["gemm1_alpha", "gemm2_alpha"])
        if intermediate == "static":
            tracked.extend(["intermediate_scale", "intermediate_inv_scale"])
    ptrs = {k: v1[k].data_ptr() for k in tracked}

    s1_mod = ((s1_in.to(torch.int32) + 5) % 200 + 1).to(torch.uint8)
    s2_mod = ((s2.to(torch.int32) + 9) % 200 + 1).to(torch.uint8)
    extra_mod = dict(extra)
    if is_nvfp4:
        extra_mod["w1_global_scale"] = extra["w1_global_scale"] * 2.0
        extra_mod["w2_global_scale"] = extra["w2_global_scale"] * 4.0
        if intermediate == "static":
            extra_mod["intermediate_scales"] = torch.full(
                (E,), 4.0, dtype=torch.float32
            )

    v2 = BatchInvariantFp4Config.prepare_quantized_weights(
        w1_in.clone(),
        s1_mod,
        w2,
        s2_mod,
        quant=quant,
        intermediate=intermediate,
        gate_first=gate_first,
        out=v1,
        **extra_mod,
    )
    for k in tracked:
        assert v2[k].data_ptr() == ptrs[k], f"{k} changed address"
    if is_nvfp4:
        assert torch.equal(v2["gemm1_alpha"], extra_mod["w1_global_scale"])
        assert torch.equal(v2["gemm2_alpha"], extra_mod["w2_global_scale"])
        if intermediate == "static":
            assert torch.equal(
                v2["intermediate_scale"], extra_mod["intermediate_scales"]
            )
            assert torch.allclose(v2["intermediate_inv_scale"], torch.full((E,), 0.25))

    # restore_weights recovers exact linear scales (even for non-128-multiple H=96, I=64) & original w1
    w1_r, s1_r, s2_r = BatchInvariantFp4Config.restore_weights(
        w1_ip,
        quant=quant,
        w1_block_scale=v2["gemm1_weights_scale"],
        w2_block_scale=v2["gemm2_weights_scale"],
        hidden_size=H,
        intermediate_size=I,
        inplace=True,
        gate_first=gate_first,
    )
    assert w1_r.data_ptr() == ptr_w1
    assert torch.equal(w1_r, w1_in)
    assert s1_r.shape == s1_mod.shape and torch.equal(s1_r, s1_mod)
    assert s2_r.shape == s2_mod.shape and torch.equal(s2_r, s2_mod)


# ----------------------------------------------------------------------------- W4A16


@pytest.mark.parametrize("gate_first", [False, True])
def test_w4a16_lifecycle_out_and_restore(gate_first: bool):
    E, I, H = 2, 128, 128
    g = torch.Generator().manual_seed(80 + int(gate_first))
    w1_up_gate = torch.randint(
        0, 256, (E, 2 * I, H // 2), generator=g, dtype=torch.uint8
    )
    w2 = torch.randint(0, 256, (E, H, I // 2), generator=g, dtype=torch.uint8)
    s1_up_gate = torch.randint(
        1, 200, (E, 2 * I, H // 32), generator=g, dtype=torch.uint8
    )
    s2 = torch.randint(1, 200, (E, H, I // 32), generator=g, dtype=torch.uint8)
    w1_in = _swap_halves(w1_up_gate) if gate_first else w1_up_gate.clone()
    s1_in = _swap_halves(s1_up_gate) if gate_first else s1_up_gate.clone()

    ref = BatchInvariantW4A16Config.prepare_quantized_weights(
        w1_up_gate, s1_up_gate, w2, s2
    )

    w1_ip = w1_in.clone()
    ptr_w1 = w1_ip.data_ptr()
    v1 = BatchInvariantW4A16Config.prepare_quantized_weights(
        w1_ip, s1_in, w2, s2, inplace=True, gate_first=gate_first
    )
    assert v1["w1i"].data_ptr() == ptr_w1
    assert torch.equal(v1["w1i"], ref["w1i"])
    assert torch.equal(v1["s1t"], ref["s1t"])
    assert torch.equal(v1["s2t"], ref["s2t"])

    # prepared=True accepts already-interleaved w1 and k-tile-major int32 scales zero-copy
    v_prep = BatchInvariantW4A16Config.prepare_quantized_weights(
        v1["w1i"], v1["s1t"], v1["w2"], v1["s2t"], prepared=True
    )
    assert v_prep["w1i"].data_ptr() == ptr_w1
    assert v_prep["s1t"].data_ptr() == v1["s1t"].data_ptr()
    assert v_prep["s2t"].data_ptr() == v1["s2t"].data_ptr()

    # out=v1 refreshes s1t/s2t in place
    ptr_s1t, ptr_s2t = v1["s1t"].data_ptr(), v1["s2t"].data_ptr()
    s1_mod = ((s1_in.to(torch.int32) + 3) % 200 + 1).to(torch.uint8)
    s2_mod = ((s2.to(torch.int32) + 7) % 200 + 1).to(torch.uint8)
    v2 = BatchInvariantW4A16Config.prepare_quantized_weights(
        w1_in.clone(), s1_mod, w2, s2_mod, gate_first=gate_first, out=v1
    )
    assert v2["s1t"].data_ptr() == ptr_s1t
    assert v2["s2t"].data_ptr() == ptr_s2t

    # restore_weights restores packed w1 and converts k-tile-major int32 scales back to row-major uint8
    w1_r, s1_r, s2_r = BatchInvariantW4A16Config.restore_weights(
        w1_ip,
        w1_block_scale=v2["s1t"],
        w2_block_scale=v2["s2t"],
        inplace=True,
        gate_first=gate_first,
    )
    assert w1_r.data_ptr() == ptr_w1
    assert torch.equal(w1_r, w1_in)
    assert s1_r.dtype == torch.uint8 and torch.equal(s1_r, s1_mod)
    assert s2_r.dtype == torch.uint8 and torch.equal(s2_r, s2_mod)

    with pytest.raises(ValueError, match="mutually exclusive"):
        BatchInvariantW4A16Config.prepare_quantized_weights(
            w1_ip, s1_in, w2, s2, inplace=True, prepared=True
        )


def test_validation_errors_and_float8_scale_dtypes():
    # Non-contiguous w1 rejected before mutation when inplace=True
    w1_nc = torch.randn(2, 64, 32, dtype=torch.bfloat16).transpose(1, 2)
    w2 = torch.randn(2, 64, 16, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="contiguous"):
        BatchInvariantBf16Config.prepare_weights(w1_nc, w2, inplace=True)

    # DeepSeekFp8 block-size mismatch & non-finite scale rejection
    E, I, H = 2, 128, 128
    q_ds = QuantConfig(
        weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
    )
    w1_fp8 = _rand_e4m3((E, 2 * I, H), seed=91)
    w2_fp8 = _rand_e4m3((E, H, I), seed=92)
    s1 = torch.ones(E, 2 * I // 128, H // 128, dtype=torch.float32)
    s2 = torch.ones(E, H // 128, I // 128, dtype=torch.float32)
    with pytest.raises(ValueError, match="does not match"):
        BatchInvariantFp8BlockConfig.prepare_quantized_weights(
            w1_fp8, s1, w2_fp8, s2, quant=q_ds, deepseek_fp8_block_size=32
        )
    s1_bad = s1.clone()
    s1_bad[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite positive"):
        BatchInvariantFp8BlockConfig.prepare_quantized_weights(
            w1_fp8, s1_bad, w2_fp8, s2, quant=q_ds
        )

    # MXFP8 refuses non-128 deepseek_fp8_block_size
    q_mx = QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8)
    s1_mx = torch.ones(E, 2 * I, H // 32, dtype=torch.uint8)
    s2_mx = torch.ones(E, H, I // 32, dtype=torch.uint8)
    with pytest.raises(ValueError, match="DeepSeekFp8 pair only"):
        BatchInvariantFp8BlockConfig.prepare_quantized_weights(
            w1_fp8, s1_mx, w2_fp8, s2_mx, quant=q_mx, deepseek_fp8_block_size=32
        )

    # Mismatched out buffer shape raises ValueError
    v_ds = BatchInvariantFp8BlockConfig.prepare_quantized_weights(
        w1_fp8, s1, w2_fp8, s2, quant=q_ds
    )
    bad_out = dict(v_ds)
    bad_out["w1_sf"] = torch.ones(E, 1, 1, dtype=torch.float32)
    with pytest.raises(ValueError, match="out\\['w1_sf'\\]"):
        BatchInvariantFp8BlockConfig.prepare_quantized_weights(
            w1_fp8, s1, w2_fp8, s2, quant=q_ds, out=bad_out
        )

    # NVFP4 with float8_e4m3fn linear scales round-trips dtype & values through restore_weights
    w1_fp4 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)
    w2_fp4 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    s1_e4m3 = torch.randint(1, 120, (E, 2 * I, H // 16), dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    s2_e4m3 = torch.randint(1, 120, (E, H, I // 16), dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    gs = torch.ones(E, dtype=torch.float32)
    v_fp4 = BatchInvariantFp4Config.prepare_quantized_weights(
        w1_fp4,
        s1_e4m3,
        w2_fp4,
        s2_e4m3,
        w1_global_scale=gs,
        w2_global_scale=gs,
        gate_first=True,
    )
    _, s1_r, s2_r = BatchInvariantFp4Config.restore_weights(
        v_fp4["gemm1_weights"],
        w1_block_scale=v_fp4["gemm1_weights_scale"].view(torch.float8_e4m3fn),
        w2_block_scale=v_fp4["gemm2_weights_scale"].view(torch.float8_e4m3fn),
        inplace=False,
        gate_first=True,
    )
    assert s1_r.dtype == torch.float8_e4m3fn
    assert s2_r.dtype == torch.float8_e4m3fn
    assert torch.equal(s1_r.view(torch.uint8), s1_e4m3.view(torch.uint8))
    assert torch.equal(s2_r.view(torch.uint8), s2_e4m3.view(torch.uint8))


def test_integer_scales_and_swizzled_error_wording_and_layout_monkeypatch(monkeypatch):
    from flashinfer.batch_invariant.quantization import layout as q_layout
    from flashinfer.batch_invariant.support import BatchInvariantUnsupportedError

    E, I, H = 4, 32, 64
    w1_fp8 = _rand_e4m3((E, 2 * I, H), seed=101)
    w2_fp8 = _rand_e4m3((E, H, I), seed=102)
    s_ok = torch.ones(E, dtype=torch.float32)
    s_in = torch.tensor([0.5], dtype=torch.float32)

    # Integer scales raise TypeError("... floating ...") in FP8 per-tensor and FP4
    with pytest.raises(TypeError, match="floating"):
        BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
            w1_fp8,
            torch.ones(E, dtype=torch.int32),
            w2_fp8,
            s_ok,
            w1_input_scale=s_in,
            w2_input_scale=s_in,
        )
    with pytest.raises(TypeError, match="floating"):
        BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
            w1_fp8,
            s_ok,
            w2_fp8,
            s_ok,
            w1_input_scale=torch.tensor([1], dtype=torch.int64),
            w2_input_scale=s_in,
        )

    w1_fp4 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)
    w2_fp4 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    s1_fp4 = torch.randint(1, 120, (E, 2 * I, H // 16), dtype=torch.uint8)
    s2_fp4 = torch.randint(1, 120, (E, H, I // 16), dtype=torch.uint8)
    with pytest.raises(TypeError, match="floating"):
        BatchInvariantFp4Config.prepare_quantized_weights(
            w1_fp4,
            s1_fp4,
            w2_fp4,
            s2_fp4,
            w1_global_scale=torch.ones(E, dtype=torch.int32),
            w2_global_scale=s_ok,
        )

    # Non-linear FP4 block scale error preserves "swizzled or flattened" wording
    swizzled = torch.zeros(
        E, q_layout.sf_numel(2 * I, H, 16, "128x4"), dtype=torch.uint8
    )
    with pytest.raises(BatchInvariantUnsupportedError, match="swizzled or flattened"):
        BatchInvariantFp4Config.prepare_quantized_weights(
            w1_fp4,
            swizzled,
            w2_fp4,
            s2_fp4,
            w1_global_scale=s_ok,
            w2_global_scale=s_ok,
        )

    # Monkeypatching layout._offsets is observed by weight_layout (exception-safe inplace)
    def fail(*args, **kwargs):
        raise RuntimeError("simulated allocation failure")

    mine = w1_fp4.clone()
    with monkeypatch.context() as mp:
        mp.setattr(q_layout, "_offsets", fail)
        with pytest.raises(RuntimeError, match="simulated allocation failure"):
            BatchInvariantFp4Config.prepare_quantized_weights(
                mine,
                s1_fp4,
                w2_fp4,
                s2_fp4,
                w1_global_scale=s_ok,
                w2_global_scale=s_ok,
                inplace=True,
            )
    assert torch.equal(mine, w1_fp4)


def test_prepared_true_zero_copy_inverse_scales_and_strict_shape(monkeypatch):
    from flashinfer.batch_invariant.support import BatchInvariantUnsupportedError

    E, I, H = 4, 64, 128

    def no_reciprocal(*args, **kwargs):
        raise AssertionError(
            "torch.reciprocal must not be called when inv scales are provided"
        )

    # FP8 per-tensor: prepared=True with precomputed inv scales aliases EVERY tensor zero-copy
    w1_fp8 = _rand_e4m3((E, 2 * I, H), seed=111)
    w2_fp8 = _rand_e4m3((E, H, I), seed=112)
    s_w1 = torch.linspace(0.5, 1.5, E, dtype=torch.float32)
    s_w2 = torch.linspace(0.25, 1.25, E, dtype=torch.float32)
    s_x = torch.tensor([0.5], dtype=torch.float32)
    s_inter = torch.tensor([0.25], dtype=torch.float32)
    m_x = torch.tensor([2.0], dtype=torch.float32)
    m_inter = torch.tensor([4.0], dtype=torch.float32)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "reciprocal", no_reciprocal)
        v_fp8 = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
            w1_fp8,
            s_w1,
            w2_fp8,
            s_w2,
            w1_input_scale=s_x,
            w2_input_scale=s_inter,
            w1_input_scale_inv=m_x,
            w2_input_scale_inv=m_inter,
            prepared=True,
        )
    assert v_fp8["w1q"].data_ptr() == w1_fp8.data_ptr()
    assert v_fp8["w2q"].data_ptr() == w2_fp8.data_ptr()
    assert v_fp8["s_w1"].data_ptr() == s_w1.data_ptr()
    assert v_fp8["s_w2"].data_ptr() == s_w2.data_ptr()
    assert v_fp8["s_x"].data_ptr() == s_x.data_ptr()
    assert v_fp8["s_inter"].data_ptr() == s_inter.data_ptr()
    assert v_fp8["m_x"].data_ptr() == m_x.data_ptr()
    assert v_fp8["m_inter"].data_ptr() == m_inter.data_ptr()

    # Shape [1] broadcast scale is rejected under prepared=True (no hidden clone)
    with pytest.raises(ValueError, match="prepared=True"):
        BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
            w1_fp8,
            torch.tensor([1.0], dtype=torch.float32),
            w2_fp8,
            s_w2,
            w1_input_scale=s_x,
            w2_input_scale=s_inter,
            w1_input_scale_inv=m_x,
            w2_input_scale_inv=m_inter,
            prepared=True,
        )

    # NVFP4 static: prepared=True with precomputed intermediate_scales_inv aliases zero-copy
    w1_fp4 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)
    w2_fp4 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    s1_lin = torch.randint(1, 120, (E, 2 * I, H // 16), dtype=torch.uint8)
    s2_lin = torch.randint(1, 120, (E, H, I // 16), dtype=torch.uint8)
    g1 = torch.linspace(0.5, 1.5, E, dtype=torch.float32)
    g2 = torch.linspace(0.25, 0.75, E, dtype=torch.float32)
    gi = torch.linspace(1.0, 2.0, E, dtype=torch.float32)
    gi_inv = torch.reciprocal(gi).contiguous()

    v_init = BatchInvariantFp4Config.prepare_quantized_weights(
        w1_fp4,
        s1_lin,
        w2_fp4,
        s2_lin,
        w1_global_scale=g1,
        w2_global_scale=g2,
        intermediate="static",
        intermediate_scales=gi,
    )
    with monkeypatch.context() as mp:
        mp.setattr(torch, "reciprocal", no_reciprocal)
        v_prep = BatchInvariantFp4Config.prepare_quantized_weights(
            v_init["gemm1_weights"],
            v_init["gemm1_weights_scale"],
            v_init["gemm2_weights"],
            v_init["gemm2_weights_scale"],
            w1_global_scale=g1,
            w2_global_scale=g2,
            intermediate="static",
            intermediate_scales=gi,
            intermediate_scales_inv=gi_inv,
            prepared=True,
        )
    assert v_prep["gemm1_weights"].data_ptr() == v_init["gemm1_weights"].data_ptr()
    assert v_prep["gemm1_alpha"].data_ptr() == g1.data_ptr()
    assert v_prep["gemm2_alpha"].data_ptr() == g2.data_ptr()
    assert v_prep["intermediate_scale"].data_ptr() == gi.data_ptr()
    assert v_prep["intermediate_inv_scale"].data_ptr() == gi_inv.data_ptr()

    # Shape [1] broadcast global scale is rejected under prepared=True (no hidden clone)
    with pytest.raises(BatchInvariantUnsupportedError, match="prepared=True"):
        BatchInvariantFp4Config.prepare_quantized_weights(
            v_init["gemm1_weights"],
            v_init["gemm1_weights_scale"],
            v_init["gemm2_weights"],
            v_init["gemm2_weights_scale"],
            w1_global_scale=torch.tensor([1.0], dtype=torch.float32),
            w2_global_scale=g2,
            intermediate="static",
            intermediate_scales=gi,
            intermediate_scales_inv=gi_inv,
            prepared=True,
        )


def test_transactional_out_prepared_guards_and_restore_safety():
    """Verify transactional out= validation, prepared=True zero-copy checks, cross-slot scale overlap,
    strict DeepSeek block size validation, restore dimension/atomicity checks, and W4A16 scale alignment."""
    E, I, H = 2, 128, 128

    # 1. prepared=True refuses non-contiguous w1 / w2 without silently copying
    w1_bf16 = torch.randn(E, 2 * I, H, dtype=torch.bfloat16)
    w2_bf16 = torch.randn(E, H, I, dtype=torch.bfloat16)
    w1_noncontig = torch.randn(E, H, 2 * I, dtype=torch.bfloat16).transpose(1, 2)
    assert not w1_noncontig.is_contiguous()
    with pytest.raises(ValueError, match="prepared=True"):
        BatchInvariantBf16Config.prepare_weights(
            w1_noncontig,
            w2_bf16,
            prepared=True,
        )
    w2_noncontig = torch.randn(E, I, H, dtype=torch.bfloat16).transpose(1, 2)
    assert not w2_noncontig.is_contiguous()
    with pytest.raises(ValueError, match="prepared=True"):
        BatchInvariantBf16Config.prepare_weights(w1_bf16, w2_noncontig, prepared=True)

    # 2. FP8 per-tensor: invalid second out slot leaves first out slot untouched; cross-slot swap preserves values
    w1_fp8 = _rand_e4m3((E, 2 * I, H), seed=131)
    w2_fp8 = _rand_e4m3((E, H, I), seed=132)
    s_w1 = torch.full((E,), 1.0, dtype=torch.float32)
    s_w2 = torch.full((E,), 2.0, dtype=torch.float32)
    s_x = torch.tensor([0.5], dtype=torch.float32)
    s_inter = torch.tensor([0.25], dtype=torch.float32)
    v_fp8 = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
        w1_fp8, s_w1, w2_fp8, s_w2, w1_input_scale=s_x, w2_input_scale=s_inter
    )
    bad_out = dict(v_fp8)
    bad_out["s_w2"] = torch.zeros(E + 1, dtype=torch.float32)
    with pytest.raises(ValueError, match="out\\['s_w2'\\]"):
        BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
            w1_fp8,
            torch.full((E,), 9.0, dtype=torch.float32),
            w2_fp8,
            s_w2,
            w1_input_scale=s_x,
            w2_input_scale=s_inter,
            out=bad_out,
        )
    assert torch.equal(v_fp8["s_w1"], s_w1)

    # Cross-slot overlap: pass s_inter as w1_input_scale and s_x as w2_input_scale into out=v_fp8
    v_swapped = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
        v_fp8["w1q"],
        v_fp8["s_w1"],
        v_fp8["w2q"],
        v_fp8["s_w2"],
        w1_input_scale=v_fp8["s_inter"],
        w2_input_scale=v_fp8["s_x"],
        prepared=True,
        out=v_fp8,
    )
    assert torch.equal(v_swapped["s_x"], torch.tensor([0.25]))
    assert torch.equal(v_swapped["m_x"], torch.tensor([4.0]))
    assert torch.equal(v_swapped["s_inter"], torch.tensor([0.5]))
    assert torch.equal(v_swapped["m_inter"], torch.tensor([2.0]))

    # 3. DeepSeek: fractional block size rejected; bad out['w2_sf'] leaves inplace w1 & w1_block_scale untouched
    q_ds = QuantConfig(
        weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
    )
    s1_ds = torch.full((E, (2 * I) // 32, H // 32), 0.5, dtype=torch.float32)
    s2_ds = torch.full((E, H // 32, I // 32), 0.5, dtype=torch.float32)
    with pytest.raises(ValueError, match="deepseek_fp8_block_size"):
        BatchInvariantFp8BlockConfig.prepare_quantized_weights(
            w1_fp8,
            s1_ds,
            w2_fp8,
            s2_ds,
            quant=q_ds,
            deepseek_fp8_block_size=32.5,  # type: ignore[arg-type]
        )
    w1_ds_ip = w1_fp8.clone()
    s1_ds_ip = s1_ds.clone()
    w1_ds_before = w1_ds_ip.clone()
    s1_ds_before = s1_ds_ip.clone()
    bad_ds_out = {"w2_sf": torch.zeros(E, 1, 1, dtype=torch.float32)}
    with pytest.raises(ValueError, match="out\\['w2_sf'\\]"):
        BatchInvariantFp8BlockConfig.prepare_quantized_weights(
            w1_ds_ip,
            s1_ds_ip,
            w2_fp8,
            s2_ds,
            quant=q_ds,
            inplace=True,
            gate_first=True,
            out=bad_ds_out,
        )
    assert torch.equal(w1_ds_ip.view(torch.uint8), w1_ds_before.view(torch.uint8))
    assert torch.equal(s1_ds_ip, s1_ds_before)

    # 4. MXFP8 & FP4 restore_weights: reject mismatched hidden_size and preserve w1 on bad scale
    I_pad, H_pad = 64, 96
    q_mx = QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8)
    w1_mx = _rand_e4m3((E, 2 * I_pad, H_pad), seed=133)
    w2_mx = _rand_e4m3((E, H_pad, I_pad), seed=134)
    s1_mx = torch.randint(1, 200, (E, 2 * I_pad, H_pad // 32), dtype=torch.uint8)
    s2_mx = torch.randint(1, 200, (E, H_pad, I_pad // 32), dtype=torch.uint8)
    v_mx = BatchInvariantFp8BlockConfig.prepare_quantized_weights(
        w1_mx, s1_mx, w2_mx, s2_mx, quant=q_mx
    )
    w1_mx_before = v_mx["w1"].clone()
    with pytest.raises(ValueError, match="hidden_size"):
        BatchInvariantFp8BlockConfig.restore_weights(
            v_mx["w1"],
            quant=q_mx,
            w1_block_scale=v_mx["w1_sf"],
            hidden_size=128,
            inplace=True,
        )
    assert torch.equal(v_mx["w1"].view(torch.uint8), w1_mx_before.view(torch.uint8))
    with pytest.raises(ValueError, match="swizzled scale buffer"):
        BatchInvariantFp8BlockConfig.restore_weights(
            v_mx["w1"],
            quant=q_mx,
            w2_block_scale=v_mx["w2_sf"][:, :-1].contiguous(),
            inplace=True,
        )
    assert torch.equal(v_mx["w1"].view(torch.uint8), w1_mx_before.view(torch.uint8))

    # FP4 restore dimension mismatch and bad scale atomicity
    q_mxfp4 = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4)
    w1_fp4 = torch.randint(0, 256, (E, 2 * I_pad, H_pad // 2), dtype=torch.uint8)
    w2_fp4 = torch.randint(0, 256, (E, H_pad, I_pad // 2), dtype=torch.uint8)
    s1_fp4 = torch.randint(1, 200, (E, 2 * I_pad, H_pad // 32), dtype=torch.uint8)
    s2_fp4 = torch.randint(1, 200, (E, H_pad, I_pad // 32), dtype=torch.uint8)
    v_fp4 = BatchInvariantFp4Config.prepare_quantized_weights(
        w1_fp4, s1_fp4, w2_fp4, s2_fp4, quant=q_mxfp4
    )
    w1_fp4_before = v_fp4["gemm1_weights"].clone()
    with pytest.raises(ValueError, match="hidden_size"):
        BatchInvariantFp4Config.restore_weights(
            v_fp4["gemm1_weights"],
            quant=q_mxfp4,
            w1_block_scale=v_fp4["gemm1_weights_scale"],
            hidden_size=128,
            inplace=True,
        )
    assert torch.equal(v_fp4["gemm1_weights"], w1_fp4_before)
    with pytest.raises(ValueError, match="swizzled scale buffer"):
        BatchInvariantFp4Config.restore_weights(
            v_fp4["gemm1_weights"],
            quant=q_mxfp4,
            w2_block_scale=v_fp4["gemm2_weights_scale"][:, :-1].contiguous(),
            inplace=True,
        )
    assert torch.equal(v_fp4["gemm1_weights"], w1_fp4_before)

    # 5. W4A16: misaligned prepared scale rejected; failed restore leaves w1 untouched
    w1_w4 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)
    w2_w4 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    s1_w4 = torch.randint(1, 200, (E, 2 * I, H // 32), dtype=torch.uint8)
    s2_w4 = torch.randint(1, 200, (E, H, I // 32), dtype=torch.uint8)
    v_w4 = BatchInvariantW4A16Config.prepare_quantized_weights(
        w1_w4, s1_w4, w2_w4, s2_w4
    )
    flat_pad = torch.empty(v_w4["s1t"].numel() + 1, dtype=torch.int32)
    misaligned_s1t = flat_pad[1:].view(v_w4["s1t"].shape)
    assert misaligned_s1t.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte-aligned"):
        BatchInvariantW4A16Config.prepare_quantized_weights(
            v_w4["w1i"],
            misaligned_s1t,
            v_w4["w2"],
            v_w4["s2t"],
            prepared=True,
        )
    w1_w4_before = v_w4["w1i"].clone()
    with pytest.raises(ValueError):
        BatchInvariantW4A16Config.restore_weights(
            v_w4["w1i"],
            w2_block_scale=torch.zeros(E, 2, dtype=torch.int32),
            inplace=True,
        )
    assert torch.equal(v_w4["w1i"], w1_w4_before)

    # 6. Odd gated FC1 rows rejected for BF16 & W4A16 even under prepared=True
    with pytest.raises(ValueError, match="does not match"):
        BatchInvariantBf16Config.prepare_weights(
            torch.randn(E, 2 * I + 1, H, dtype=torch.bfloat16), w2_bf16, prepared=True
        )
    with pytest.raises(ValueError, match="does not match"):
        BatchInvariantW4A16Config.prepare_quantized_weights(
            torch.randint(0, 256, (E, 2 * I + 1, H // 2), dtype=torch.uint8),
            torch.zeros(E, H // 128, 2 * I + 1, dtype=torch.int32),
            w2_w4,
            v_w4["s2t"],
            prepared=True,
        )

    # 7. Restore rejects expert-count mismatch and non-contiguous inplace scale without mutating w1
    with pytest.raises(ValueError, match="expert count"):
        BatchInvariantFp8BlockConfig.restore_weights(
            v_mx["w1"], quant=q_mx, w2_block_scale=v_mx["w2_sf"][:1], inplace=True
        )
    with pytest.raises(ValueError, match="expert count"):
        BatchInvariantFp4Config.restore_weights(
            v_fp4["gemm1_weights"],
            quant=q_mxfp4,
            w2_block_scale=v_fp4["gemm2_weights_scale"][:1],
            inplace=True,
        )
    with pytest.raises(ValueError, match="expert count"):
        BatchInvariantW4A16Config.restore_weights(
            v_w4["w1i"], w2_block_scale=v_w4["s2t"][:1], inplace=True
        )
    s1_ds_noncontig = s1_ds.transpose(1, 2).contiguous().transpose(1, 2)
    assert not s1_ds_noncontig.is_contiguous()
    w1_ds_nc = w1_fp8.clone()
    with pytest.raises(ValueError, match="contiguous"):
        BatchInvariantFp8BlockConfig.restore_weights(
            w1_ds_nc,
            quant=q_ds,
            w1_block_scale=s1_ds_noncontig,
            inplace=True,
            gate_first=True,
        )
    assert torch.equal(w1_ds_nc.view(torch.uint8), w1_fp8.view(torch.uint8))

    # 8. Overlapping out destinations rejected; partial single-entry overlap & aliased swizzle out preserved
    overlap_out = dict(v_fp8)
    overlap_out["s_inter"] = overlap_out["s_x"]
    with pytest.raises(ValueError, match="overlapping storage"):
        BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
            v_fp8["w1q"],
            v_fp8["s_w1"],
            v_fp8["w2q"],
            v_fp8["s_w2"],
            w1_input_scale=torch.tensor([0.25]),
            w2_input_scale=torch.tensor([0.125]),
            prepared=True,
            out=overlap_out,
        )
    buf3 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    part_out = dict(v_fp8)
    part_out["s_w2"] = buf3[1:]
    v_part = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
        v_fp8["w1q"],
        v_fp8["s_w1"],
        v_fp8["w2q"],
        buf3[:2],
        w1_input_scale=v_fp8["s_x"],
        w2_input_scale=v_fp8["s_inter"],
        prepared=True,
        out=part_out,
    )
    assert torch.equal(v_part["s_w2"], torch.tensor([1.0, 2.0]))

    s2_exact = torch.randint(1, 200, (E, H, I // 32), dtype=torch.uint8)
    v_mx_exact = BatchInvariantFp8BlockConfig.prepare_quantized_weights(
        w1_fp8,
        torch.randint(1, 200, (E, 2 * I, H // 32), dtype=torch.uint8),
        w2_fp8,
        s2_exact,
        quant=q_mx,
    )
    aliased_s2 = v_mx_exact["w2_sf"].view(E, H, I // 32)
    aliased_s2.copy_(s2_exact)
    v_mx_refreshed = BatchInvariantFp8BlockConfig.prepare_quantized_weights(
        w1_fp8,
        torch.randint(1, 200, (E, 2 * I, H // 32), dtype=torch.uint8),
        w2_fp8,
        aliased_s2,
        quant=q_mx,
        out=v_mx_exact,
    )
    assert int(v_mx_refreshed["w2_sf"].sum()) == int(s2_exact.sum())
