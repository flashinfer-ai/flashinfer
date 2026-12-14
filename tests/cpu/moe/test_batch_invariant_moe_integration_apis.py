# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for batch-invariant MoE serving-engine integration APIs:
- ``BatchInvariant*Config.BACKEND_KEY``
- ``BatchInvariant*Config.interleave_w13_`` / ``uninterleave_w13_``
- ``prepared=True`` zero-copy weight views (BF16, FP8PerTensor, FP4)
- ``BatchInvariant*Config.unsupported_reason`` pure-Python static checks
- ``_resolve_output_buffer`` validation for ``MoEActivationPack.output``
"""

from __future__ import annotations

import pytest
import torch

from flashinfer import batch_invariant as bi
from flashinfer.fused_moe import (
    GELU,
    SiLU,
    ReLU,
    GeGLU,
    PowLU,
    ReLU2,
    SwiGLU,
    SiTU,
    Identity,
    GeGLUTanh,
    SwiGLUStep,
    ClampedReLU2,
    QuantConfig,
    QuantFormat,
    NVFP44Over6Config,
    MoEActivationPack,
    BatchInvariantBf16Config,
    BatchInvariantFp4Config,
    BatchInvariantFp8BlockConfig,
    BatchInvariantFp8PerTensorConfig,
)
from flashinfer.fused_moe.batch_invariant.api import (
    interleave_fc1,
    interleave_w13_,
    uninterleave_w13_,
)
from flashinfer.fused_moe.batch_invariant.runner import (
    BatchInvariantMoeRunner,
    _resolve_output_buffer,
)
from flashinfer.fused_moe.batch_invariant.runner_fp4 import BatchInvariantFp4Runner
from flashinfer.fused_moe.batch_invariant.runner_fp8 import (
    BatchInvariantFp8PerTensorRunner,
)
from flashinfer.fused_moe.batch_invariant.runner_fp8_block import (
    BatchInvariantFp8BlockRunner,
)

E4M3 = torch.float8_e4m3fn


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    if t.element_size() == 1:
        return t.view(torch.uint8)
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _same_view(a: dict, b: dict) -> None:
    assert set(a.keys()) == set(b.keys())
    for k in a:
        va, vb = a[k], b[k]
        if isinstance(va, torch.Tensor):
            assert isinstance(vb, torch.Tensor), k
            assert va.dtype == vb.dtype and va.shape == vb.shape, k
            assert torch.equal(_bits(va), _bits(vb)), k
        else:
            assert va == vb, k


# ---- BACKEND_KEY ------------------------------------------------------------


def test_backend_keys_match_runners():
    assert BatchInvariantMoeRunner.backend_key == BatchInvariantBf16Config.BACKEND_KEY
    assert (
        BatchInvariantFp8BlockRunner.backend_key
        == BatchInvariantFp8BlockConfig.BACKEND_KEY
    )
    assert (
        BatchInvariantFp8PerTensorRunner.backend_key
        == BatchInvariantFp8PerTensorConfig.BACKEND_KEY
    )
    assert BatchInvariantFp4Runner.backend_key == BatchInvariantFp4Config.BACKEND_KEY


# ---- interleave_w13_ / uninterleave_w13_ ------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, E4M3, torch.uint8, torch.float32])
@pytest.mark.parametrize("gate_first", [False, True])
def test_interleave_uninterleave_roundtrip_and_matches_interleave_fc1(
    dtype: torch.dtype, gate_first: bool
):
    E, I, K = 3, 24, 16
    g = torch.Generator().manual_seed(42)
    raw = torch.randint(0, 120, (E, 2 * I, K), generator=g, dtype=torch.int32)
    if dtype == E4M3:
        up_gate = raw.to(torch.uint8).view(E4M3)
    elif dtype == torch.uint8:
        up_gate = raw.to(torch.uint8)
    else:
        up_gate = raw.to(dtype)

    expected = interleave_fc1(
        up_gate.view(torch.uint8) if dtype == E4M3 else up_gate
    ).view(dtype)

    if gate_first:
        inp = torch.cat([up_gate[:, I:], up_gate[:, :I]], dim=1).contiguous()
    else:
        inp = up_gate.clone()
    orig = inp.clone()
    ptr_before = inp.data_ptr()
    storage_before = inp.untyped_storage().data_ptr()

    ret = BatchInvariantBf16Config.interleave_w13_(inp, gate_first=gate_first)
    assert ret is inp
    assert inp.data_ptr() == ptr_before
    assert inp.untyped_storage().data_ptr() == storage_before
    assert torch.equal(_bits(inp), _bits(expected))

    ret2 = BatchInvariantFp4Config.uninterleave_w13_(inp, gate_first=gate_first)
    assert ret2 is inp
    assert inp.data_ptr() == ptr_before
    assert inp.untyped_storage().data_ptr() == storage_before
    assert torch.equal(_bits(inp), _bits(orig))


def test_interleave_w13_exposed_on_all_configs_and_api():
    w = torch.arange(2 * 16 * 8, dtype=torch.bfloat16).reshape(2, 16, 8).contiguous()
    orig = w.clone()
    for cfg_cls in (
        BatchInvariantBf16Config,
        BatchInvariantFp8BlockConfig,
        BatchInvariantFp8PerTensorConfig,
        BatchInvariantFp4Config,
    ):
        cfg_cls.interleave_w13_(w, gate_first=True)
        cfg_cls.uninterleave_w13_(w, gate_first=True)
        assert torch.equal(w, orig)
    interleave_w13_(w, gate_first=False)
    uninterleave_w13_(w, gate_first=False)
    assert torch.equal(w, orig)


def test_interleave_w13_validation_and_empty():
    empty = torch.empty((0, 16, 8), dtype=torch.bfloat16)
    assert BatchInvariantBf16Config.interleave_w13_(empty) is empty
    assert BatchInvariantBf16Config.uninterleave_w13_(empty) is empty

    with pytest.raises(ValueError, match="3-D"):
        BatchInvariantBf16Config.interleave_w13_(torch.empty((16, 8)))
    with pytest.raises(ValueError, match="contiguous"):
        BatchInvariantBf16Config.interleave_w13_(
            torch.empty((2, 8, 16)).transpose(1, 2)
        )
    with pytest.raises(ValueError, match="multiple of 16"):
        BatchInvariantBf16Config.interleave_w13_(torch.empty((2, 12, 8)))
    with pytest.raises(ValueError, match="multiple of 16"):
        BatchInvariantBf16Config.uninterleave_w13_(torch.empty((2, 0, 8)))


# ---- prepared=True (CPU) ----------------------------------------------------


@pytest.mark.parametrize("activation", [SwiGLU(), ReLU2()])
def test_bf16_prepare_weights_prepared_true_aliases_and_matches(activation):
    E, H, I = 4, 32, 24
    gated = isinstance(activation, SwiGLU)
    n1 = 2 * I if gated else I
    w1_raw = torch.randn(E, n1, H, dtype=torch.bfloat16)
    w2 = torch.randn(E, H, I, dtype=torch.bfloat16)
    ref = BatchInvariantBf16Config.prepare_weights(w1_raw, w2, activation=activation)

    w1_prep = w1_raw.clone()
    if gated:
        BatchInvariantBf16Config.interleave_w13_(w1_prep)
    view = BatchInvariantBf16Config.prepare_weights(
        w1_prep, w2, activation=activation, prepared=True
    )
    _same_view(view, ref)
    assert view["w1i"] is w1_prep
    assert view["w2"] is w2

    # In-place mutation is immediately visible through the aliased view.
    w1_prep.fill_(1.5)
    assert torch.all(view["w1i"] == 1.5)


def test_bf16_prepare_weights_prepared_true_rejects_bad_inputs():
    w1 = torch.randn(2, 16, 16, dtype=torch.bfloat16)
    w2 = torch.randn(2, 16, 8, dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="bfloat16"):
        BatchInvariantBf16Config.prepare_weights(w1.float(), w2, prepared=True)
    with pytest.raises(ValueError, match="contiguous"):
        BatchInvariantBf16Config.prepare_weights(w1.transpose(1, 2), w2, prepared=True)


@pytest.mark.parametrize("activation", [SwiGLU(), ReLU2()])
@pytest.mark.parametrize("scalar_shape", [(), (1,)])
def test_fp8_per_tensor_prepared_true_aliases_and_matches(activation, scalar_shape):
    E, H, I = 4, 32, 32
    gated = isinstance(activation, SwiGLU)
    n1 = 2 * I if gated else I
    g = torch.Generator().manual_seed(7)
    w1_raw = (
        torch.randint(1, 100, (E, n1, H), generator=g, dtype=torch.int32)
        .to(torch.uint8)
        .view(E4M3)
    )
    w2 = (
        torch.randint(1, 100, (E, H, I), generator=g, dtype=torch.int32)
        .to(torch.uint8)
        .view(E4M3)
    )
    s_w1 = torch.linspace(0.01, 0.04, E, dtype=torch.float32)
    s_w2 = torch.linspace(0.02, 0.05, E, dtype=torch.float32)
    s_x = torch.tensor(0.03, dtype=torch.float32).reshape(scalar_shape)
    s_inter = torch.tensor(0.07, dtype=torch.float32).reshape(scalar_shape)

    ref = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
        w1_raw,
        s_w1,
        w2,
        s_w2,
        w1_input_scale=s_x,
        w2_input_scale=s_inter,
        activation=activation,
    )

    w1_prep = w1_raw.clone()
    if gated:
        BatchInvariantFp8PerTensorConfig.interleave_w13_(w1_prep)
    m_x_buf = ref["m_x"].clone().reshape(scalar_shape)
    m_inter_buf = ref["m_inter"].clone().reshape(scalar_shape)

    view = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
        w1_prep,
        s_w1,
        w2,
        s_w2,
        w1_input_scale=s_x,
        w2_input_scale=s_inter,
        activation=activation,
        prepared=True,
        w1_input_scale_inv=m_x_buf,
        w2_input_scale_inv=m_inter_buf,
    )
    _same_view(view, ref)
    assert view["w1q"] is w1_prep
    assert view["w2q"] is w2
    assert view["s_w1"] is s_w1
    assert view["s_w2"] is s_w2
    assert view["s_x"].untyped_storage().data_ptr() == s_x.untyped_storage().data_ptr()
    assert (
        view["s_inter"].untyped_storage().data_ptr()
        == s_inter.untyped_storage().data_ptr()
    )
    assert (
        view["m_x"].untyped_storage().data_ptr() == m_x_buf.untyped_storage().data_ptr()
    )
    assert (
        view["m_inter"].untyped_storage().data_ptr()
        == m_inter_buf.untyped_storage().data_ptr()
    )

    # Also works without explicit *_inv (computes reciprocals on device without D2H sync).
    view_auto_inv = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
        w1_prep,
        s_w1,
        w2,
        s_w2,
        w1_input_scale=s_x,
        w2_input_scale=s_inter,
        activation=activation,
        prepared=True,
    )
    _same_view(view_auto_inv, ref)


def test_fp8_per_tensor_prepared_true_validation():
    E, H, I = 2, 16, 16
    w1 = torch.zeros((E, 2 * I, H), dtype=torch.uint8).view(E4M3)
    w2 = torch.zeros((E, H, I), dtype=torch.uint8).view(E4M3)
    sw = torch.ones(E, dtype=torch.float32)
    si = torch.ones(1, dtype=torch.float32)

    with pytest.raises(ValueError, match="cannot be combined"):
        BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
            w1,
            sw,
            w2,
            sw,
            w1_input_scale=si,
            w2_input_scale=si,
            inplace=True,
            prepared=True,
        )
    with pytest.raises(ValueError, match="require prepared=True"):
        BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
            w1,
            sw,
            w2,
            sw,
            w1_input_scale=si,
            w2_input_scale=si,
            w2_input_scale_inv=si,
        )
    with pytest.raises(TypeError, match="float32 Tensor"):
        BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
            w1,
            sw,
            w2,
            sw,
            w1_input_scale=0.5,
            w2_input_scale=si,
            prepared=True,
        )


@pytest.mark.parametrize(
    "quant,intermediate",
    [
        (None, "per_token"),
        (QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4), "static"),
        (
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4),
            "per_token",
        ),
        (
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
            "per_token",
        ),
    ],
)
def test_fp4_prepared_true_aliases_and_matches(quant, intermediate):
    E, H, I = 2, 128, 128
    is_nvfp4 = quant is None or quant.weight == QuantFormat.NVFP4
    block = 16 if is_nvfp4 else 32
    sf_dtype = E4M3 if is_nvfp4 else torch.uint8
    g = torch.Generator().manual_seed(11)

    w1_raw = torch.randint(
        0, 256, (E, 2 * I, H // 2), generator=g, dtype=torch.int32
    ).to(torch.uint8)
    w2 = torch.randint(0, 256, (E, H, I // 2), generator=g, dtype=torch.int32).to(
        torch.uint8
    )
    s1_lin = (
        torch.randint(40, 80, (E, 2 * I, H // block), generator=g, dtype=torch.int32)
        .to(torch.uint8)
        .view(sf_dtype)
    )
    s2_lin = (
        torch.randint(40, 80, (E, H, I // block), generator=g, dtype=torch.int32)
        .to(torch.uint8)
        .view(sf_dtype)
    )
    gs1 = torch.tensor([0.1, 0.2], dtype=torch.float32) if is_nvfp4 else None
    gs2 = torch.tensor([0.3, 0.4], dtype=torch.float32) if is_nvfp4 else None
    inter_s = (
        torch.tensor([1.5, 2.5], dtype=torch.float32)
        if intermediate == "static"
        else None
    )

    ref = BatchInvariantFp4Config.prepare_quantized_weights(
        w1_raw,
        s1_lin,
        w2,
        s2_lin,
        quant=quant,
        w1_global_scale=gs1,
        w2_global_scale=gs2,
        intermediate=intermediate,
        intermediate_scales=inter_s,
    )

    w1_prep = w1_raw.clone()
    BatchInvariantFp4Config.interleave_w13_(w1_prep)
    # Test passing swizzled scales both as [E, sf_numel] and flat 1-D with sf_dtype.
    w1_sf_prep = ref["gemm1_weights_scale"].clone().view(sf_dtype)
    w2_sf_prep = ref["gemm2_weights_scale"].clone().reshape(-1).view(sf_dtype)
    inter_inv = (
        ref["intermediate_inv_scale"].clone() if intermediate == "static" else None
    )

    view = BatchInvariantFp4Config.prepare_quantized_weights(
        w1_prep,
        w1_sf_prep,
        w2,
        w2_sf_prep,
        quant=quant,
        w1_global_scale=gs1,
        w2_global_scale=gs2,
        intermediate=intermediate,
        intermediate_scales=inter_s,
        intermediate_scales_inv=inter_inv,
        prepared=True,
    )
    _same_view(view, ref)
    assert view["gemm1_weights"] is w1_prep
    assert view["gemm2_weights"] is w2
    assert (
        view["gemm1_weights_scale"].untyped_storage().data_ptr()
        == w1_sf_prep.untyped_storage().data_ptr()
    )
    assert (
        view["gemm2_weights_scale"].untyped_storage().data_ptr()
        == w2_sf_prep.untyped_storage().data_ptr()
    )
    if is_nvfp4:
        assert view["gemm1_alpha"] is gs1
        assert view["gemm2_alpha"] is gs2
    if intermediate == "static":
        assert view["intermediate_scale"] is inter_s
        assert view["intermediate_inv_scale"] is inter_inv


def test_fp4_prepared_true_validation():
    E, H, I = 2, 64, 64
    w1 = torch.zeros((E, 2 * I, H // 2), dtype=torch.uint8)
    w2 = torch.zeros((E, H, I // 2), dtype=torch.uint8)
    s1_lin = torch.ones((E, 2 * I, H // 16), dtype=torch.uint8)
    s2_lin = torch.ones((E, H, I // 16), dtype=torch.uint8)
    gs = torch.ones(E, dtype=torch.float32)

    with pytest.raises(ValueError, match="cannot be combined"):
        BatchInvariantFp4Config.prepare_quantized_weights(
            w1,
            s1_lin,
            w2,
            s2_lin,
            w1_global_scale=gs,
            w2_global_scale=gs,
            inplace=True,
            prepared=True,
        )
    with pytest.raises(ValueError, match="requires prepared=True"):
        BatchInvariantFp4Config.prepare_quantized_weights(
            w1,
            s1_lin,
            w2,
            s2_lin,
            w1_global_scale=gs,
            w2_global_scale=gs,
            intermediate="static",
            intermediate_scales=gs,
            intermediate_scales_inv=gs,
        )
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="128x4 swizzled"):
        BatchInvariantFp4Config.prepare_quantized_weights(
            w1,
            torch.zeros((E, 10), dtype=torch.uint8),
            w2,
            s2_lin,
            w1_global_scale=gs,
            w2_global_scale=gs,
            prepared=True,
        )


# ---- unsupported_reason (pure Python static checks) -------------------------


@pytest.mark.parametrize(
    "act",
    [
        SwiGLU(),
        SwiGLU(alpha=1.5, beta=0.5, limit=7.0),
        SwiGLUStep(limit=4.0),
        GeGLU(),
        GeGLUTanh(),
        SiTU(),
        PowLU(),
        ReLU2(),
        Identity(),
        GELU(),
        ReLU(),
        SiLU(),
    ],
)
def test_unsupported_reason_accepts_all_typed_activations(act):
    assert (
        BatchInvariantBf16Config.unsupported_reason(
            arch=100,
            hidden_size=128,
            intermediate_size=128,
            num_experts=8,
            top_k=2,
            activation=act,
        )
        is None
    )


def test_unsupported_reason_bf16():
    ok = dict(arch=100, hidden_size=64, intermediate_size=32, num_experts=8, top_k=2)
    assert BatchInvariantBf16Config.unsupported_reason(**ok) is None
    assert BatchInvariantBf16Config.unsupported_reason(**ok, do_finalize=False) is None
    assert (
        BatchInvariantBf16Config.unsupported_reason(
            **ok, local_expert_offset=2, local_num_experts=4
        )
        is None
    )
    assert (
        BatchInvariantBf16Config.unsupported_reason(
            arch=103, intermediate_size=8, num_experts=1024, top_k=16
        )
        is None
    )

    assert BatchInvariantBf16Config.unsupported_reason(**{**ok, "arch": 90}) is not None
    assert (
        BatchInvariantBf16Config.unsupported_reason(**{**ok, "hidden_size": 12})
        is not None
    )
    assert (
        BatchInvariantBf16Config.unsupported_reason(**{**ok, "intermediate_size": 4})
        is not None
    )
    assert (
        BatchInvariantBf16Config.unsupported_reason(**{**ok, "num_experts": 1025})
        is not None
    )
    assert (
        BatchInvariantBf16Config.unsupported_reason(**{**ok, "top_k": 17}) is not None
    )
    assert BatchInvariantBf16Config.unsupported_reason(**{**ok, "top_k": 9}) is not None
    assert (
        BatchInvariantBf16Config.unsupported_reason(**ok, activation=ClampedReLU2())
        is not None
    )
    assert (
        BatchInvariantBf16Config.unsupported_reason(**ok, num_fused_shared_experts=1)
        is not None
    )
    assert (
        BatchInvariantBf16Config.unsupported_reason(
            **ok, local_expert_offset=6, local_num_experts=4
        )
        is not None
    )
    assert (
        BatchInvariantBf16Config.unsupported_reason(
            **ok,
            quant=QuantConfig(
                weight=QuantFormat.FP8PerTensor, activation=QuantFormat.FP8PerTensor
            ),
        )
        is not None
    )


def test_unsupported_reason_fp8_per_tensor():
    ok = dict(arch=100, hidden_size=64, intermediate_size=32, num_experts=8, top_k=2)
    assert BatchInvariantFp8PerTensorConfig.unsupported_reason(**ok) is None
    assert (
        BatchInvariantFp8PerTensorConfig.unsupported_reason(**{**ok, "hidden_size": 24})
        is not None
    )
    assert (
        BatchInvariantFp8PerTensorConfig.unsupported_reason(**ok, do_finalize=False)
        is not None
    )
    assert (
        BatchInvariantFp8PerTensorConfig.unsupported_reason(**ok, local_expert_offset=1)
        is not None
    )


def test_unsupported_reason_fp8_block():
    q_mx = QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8)
    q_ds = QuantConfig(
        weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
    )

    assert (
        BatchInvariantFp8BlockConfig.unsupported_reason(
            arch=100, hidden_size=128, intermediate_size=128, num_experts=8, top_k=2
        )
        is not None  # quant required
    )
    assert (
        BatchInvariantFp8BlockConfig.unsupported_reason(
            arch=100,
            hidden_size=64,
            intermediate_size=32,
            num_experts=8,
            top_k=2,
            quant=q_mx,
        )
        is None
    )
    assert (
        BatchInvariantFp8BlockConfig.unsupported_reason(
            arch=100,
            hidden_size=128,
            intermediate_size=128,
            num_experts=8,
            top_k=2,
            quant=q_ds,
            deepseek_fp8_block_size=32,
        )
        is None
    )
    # Alignment & block size & swizzled flag checks
    assert (
        BatchInvariantFp8BlockConfig.unsupported_reason(
            arch=100,
            hidden_size=64,
            intermediate_size=64,
            num_experts=8,
            top_k=2,
            quant=q_ds,
        )
        is not None
    )
    assert (
        BatchInvariantFp8BlockConfig.unsupported_reason(
            arch=100,
            hidden_size=128,
            intermediate_size=128,
            num_experts=8,
            top_k=2,
            quant=q_ds,
            deepseek_fp8_block_size=64,
        )
        is not None
    )
    assert (
        BatchInvariantFp8BlockConfig.unsupported_reason(
            arch=100,
            hidden_size=128,
            intermediate_size=128,
            num_experts=8,
            top_k=2,
            quant=q_mx,
            deepseek_fp8_block_size=32,
        )
        is not None
    )
    assert (
        BatchInvariantFp8BlockConfig.unsupported_reason(
            arch=100,
            hidden_size=128,
            intermediate_size=128,
            num_experts=8,
            top_k=2,
            quant=QuantConfig(
                weight=QuantFormat.MXFP8,
                activation=QuantFormat.MXFP8,
                swizzled_scale_factors=True,
            ),
        )
        is not None
    )
    # K-split shape rejected for MXFP8 (very narrow N, huge K)
    assert (
        BatchInvariantFp8BlockConfig.unsupported_reason(
            arch=100,
            hidden_size=32768,
            intermediate_size=32,
            num_experts=4,
            top_k=2,
            quant=q_mx,
        )
        is not None
    )


def test_unsupported_reason_fp4():
    q_nv = QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4)
    q_nv_pts = QuantConfig(
        weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4, per_token_scale=True
    )
    q_mx4 = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4)
    q_mix = QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8)

    assert (
        BatchInvariantFp4Config.unsupported_reason(
            arch=100,
            hidden_size=128,
            intermediate_size=64,
            num_experts=8,
            top_k=2,
            quant=q_nv_pts,
            intermediate="static",
        )
        is None
    )
    assert (
        BatchInvariantFp4Config.unsupported_reason(
            arch=100,
            hidden_size=64,
            intermediate_size=64,
            num_experts=8,
            top_k=2,
            quant=q_mx4,
        )
        is None
    )
    # MXFP4 x MXFP8: SM100/103 requires 128-element granule, SM107 allows 32.
    assert (
        BatchInvariantFp4Config.unsupported_reason(
            arch=100,
            hidden_size=64,
            intermediate_size=64,
            num_experts=8,
            top_k=2,
            quant=q_mix,
        )
        is not None
    )
    assert (
        BatchInvariantFp4Config.unsupported_reason(
            arch=107,
            hidden_size=64,
            intermediate_size=64,
            num_experts=8,
            top_k=2,
            quant=q_mix,
        )
        is None
    )
    assert (
        BatchInvariantFp4Config.unsupported_reason(
            arch=100,
            hidden_size=128,
            intermediate_size=128,
            num_experts=8,
            top_k=2,
            quant=q_mix,
        )
        is None
    )
    # Rejections: static intermediate / per_token_scale on MX, nvfp4_4over6, swizzled on mixed, K-split
    assert (
        BatchInvariantFp4Config.unsupported_reason(
            arch=100,
            hidden_size=128,
            intermediate_size=128,
            num_experts=8,
            top_k=2,
            quant=q_mx4,
            intermediate="static",
        )
        is not None
    )
    assert (
        BatchInvariantFp4Config.unsupported_reason(
            arch=100,
            hidden_size=128,
            intermediate_size=128,
            num_experts=8,
            top_k=2,
            quant=QuantConfig(
                weight=QuantFormat.MXFP4,
                activation=QuantFormat.MXFP4,
                per_token_scale=True,
            ),
        )
        is not None
    )
    assert (
        BatchInvariantFp4Config.unsupported_reason(
            arch=100,
            hidden_size=128,
            intermediate_size=128,
            num_experts=8,
            top_k=2,
            quant=QuantConfig(
                weight=QuantFormat.NVFP4,
                activation=QuantFormat.NVFP4,
                nvfp4_4over6=NVFP44Over6Config(),
            ),
        )
        is not None
    )
    assert (
        BatchInvariantFp4Config.unsupported_reason(
            arch=100,
            hidden_size=128,
            intermediate_size=128,
            num_experts=8,
            top_k=2,
            quant=QuantConfig(
                weight=QuantFormat.MXFP4,
                activation=QuantFormat.MXFP8,
                swizzled_scale_factors=True,
            ),
        )
        is not None
    )
    assert (
        BatchInvariantFp4Config.unsupported_reason(
            arch=100,
            hidden_size=32768,
            intermediate_size=32,
            num_experts=4,
            top_k=2,
            quant=q_nv,
        )
        is not None
    )


# ---- _resolve_output_buffer (act.output validation) -------------------------


def test_resolve_output_buffer_valid_and_invalid():
    dev = torch.device("cpu")
    x = torch.zeros((4, 32), dtype=torch.bfloat16, device=dev)
    ids = torch.zeros((4, 2), dtype=torch.int32, device=dev)
    wts = torch.ones((4, 2), dtype=torch.float32, device=dev)

    # None -> allocates fresh buffer
    act_none = MoEActivationPack(x, None, ids, wts)
    out = _resolve_output_buffer(act_none, 4, 32, dev, True, "TestRunner")
    assert out.shape == (4, 32) and out.dtype == torch.bfloat16

    # Valid output -> returned directly (same object)
    buf = torch.empty((4, 32), dtype=torch.bfloat16, device=dev)
    if buf.data_ptr() % 16 == 0:
        act_buf = MoEActivationPack(x, None, ids, wts, output=buf)
        assert _resolve_output_buffer(act_buf, 4, 32, dev, True, "TestRunner") is buf

    # do_finalize=False -> ignores act.output even if malformed
    bad_buf = torch.empty((2, 2), dtype=torch.float32, device=dev)
    act_unfin = MoEActivationPack(x, None, ids, wts, output=bad_buf)
    out_unfin = _resolve_output_buffer(act_unfin, 4, 32, dev, False, "TestRunner")
    assert out_unfin is not bad_buf and out_unfin.shape == (4, 32)

    # Malformed buffers with do_finalize=True raise ValueError
    with pytest.raises(ValueError, match="output must be"):
        _resolve_output_buffer(
            MoEActivationPack(
                x, None, ids, wts, output=torch.empty((4, 32), dtype=torch.float32)
            ),
            4,
            32,
            dev,
            True,
            "TestRunner",
        )
    with pytest.raises(ValueError, match="output must be"):
        _resolve_output_buffer(
            MoEActivationPack(
                x, None, ids, wts, output=torch.empty((4, 16), dtype=torch.bfloat16)
            ),
            4,
            32,
            dev,
            True,
            "TestRunner",
        )
    with pytest.raises(ValueError, match="output must be"):
        _resolve_output_buffer(
            MoEActivationPack(
                x,
                None,
                ids,
                wts,
                output=torch.empty((32, 4), dtype=torch.bfloat16).transpose(0, 1),
            ),
            4,
            32,
            dev,
            True,
            "TestRunner",
        )
    # Misaligned storage offset (2-byte bf16 element -> +1 element = +2 bytes)
    big = torch.empty(4 * 32 + 16, dtype=torch.bfloat16, device=dev)
    off = 1 if big.data_ptr() % 16 == 0 else 0
    misaligned = big[off : off + 4 * 32].reshape(4, 32)
    assert misaligned.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="output must be"):
        _resolve_output_buffer(
            MoEActivationPack(x, None, ids, wts, output=misaligned),
            4,
            32,
            dev,
            True,
            "TestRunner",
        )
