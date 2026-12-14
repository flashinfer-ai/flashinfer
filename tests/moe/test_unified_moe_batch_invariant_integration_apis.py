# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""GPU integration tests for batch-invariant MoE serving-engine APIs:
- Zero-D2H, zero-copy ``prepared=True`` views verified under
  ``torch.cuda.set_sync_debug_mode("error")`` with in-place weight/scale updates
- ``MoEActivationPack.output`` bit-exact in-place writeback across BF16,
  FP8PerTensor, DeepSeekFp8, MXFP8, NVFP4 (per_token & static), MXFP4, MXFP4xMXFP8
"""

from __future__ import annotations

import pytest
import torch

from flashinfer import batch_invariant as bi
from flashinfer.fused_moe import (
    BackendOptions,
    BatchInvariantBf16Config,
    BatchInvariantFp4Config,
    BatchInvariantFp8BlockConfig,
    BatchInvariantFp8PerTensorConfig,
    ExecutionConfig,
    ExpertConfig,
    MoEActivationPack,
    MoEConfig,
    MoEFinalizeConfig,
    MoELayer,
    MoEWeightPack,
    QuantConfig,
    QuantFormat,
    RoutingConfig,
    RoutingInputMode,
    SwiGLU,
)
from flashinfer.fused_moe.batch_invariant.runner import MOE_BF16_ARCHS

_supported = torch.cuda.is_available() and bi.is_supported_device(
    torch.device("cuda"), MOE_BF16_ARCHS
)
pytestmark = pytest.mark.skipif(
    not _supported,
    reason="needs a CUDA device of SM100 / SM103 / SM107 with the CuTe DSL",
)


def _pack(key: str, view: dict) -> MoEWeightPack:
    p = MoEWeightPack()
    p.prepare_for(key, view)
    return p


def _routing(T: int, E: int, k: int, device: torch.device, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = (
        torch.argsort(torch.rand(T, E, generator=g), dim=-1)[:, :k]
        .to(device=device, dtype=torch.int32)
        .contiguous()
    )
    wts = (
        torch.softmax(torch.randn(T, k, generator=g), dim=-1)
        .to(device=device, dtype=torch.float32)
        .contiguous()
    )
    return ids, wts


def _check_output_writeback(
    layer: MoELayer, act_alloc: MoEActivationPack, pack: MoEWeightPack
):
    """Run with newly allocated output vs caller-provided ``act.output`` and verify bit-for-bit equality."""
    ref = layer(act_alloc, pack)
    out_buf = torch.full_like(ref, float("nan"))
    act_inplace = MoEActivationPack(
        act_alloc.hidden_states_q,
        act_alloc.hidden_states_scale,
        act_alloc.topk_ids,
        act_alloc.topk_weights,
        per_token_scale=act_alloc.per_token_scale,
        routing_input_mode=act_alloc.routing_input_mode,
        output=out_buf,
    )
    got = layer(act_inplace, pack)
    assert got is out_buf
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))

    # Misaligned CUDA output buffer must be rejected.
    T, H = ref.shape
    big = torch.empty(T * H + 8, dtype=torch.bfloat16, device=ref.device)
    misaligned = big[1 : 1 + T * H].reshape(T, H)
    assert misaligned.data_ptr() % 16 != 0
    act_bad = MoEActivationPack(
        act_alloc.hidden_states_q,
        act_alloc.hidden_states_scale,
        act_alloc.topk_ids,
        act_alloc.topk_weights,
        per_token_scale=act_alloc.per_token_scale,
        routing_input_mode=act_alloc.routing_input_mode,
        output=misaligned,
    )
    with pytest.raises(ValueError, match="output must be"):
        layer(act_bad, pack)


def test_bf16_prepared_zero_sync_reload_and_output_buffer():
    device = torch.device("cuda")
    T, E, k, H, I = 8, 4, 2, 128, 128
    g = torch.Generator(device="cpu").manual_seed(1)
    w1_gate_up = (torch.randn(E, 2 * I, H, generator=g) * 0.1).to(
        device, torch.bfloat16
    )
    w2 = (torch.randn(E, H, I, generator=g) * 0.1).to(device, torch.bfloat16)
    w1_up_gate = torch.cat([w1_gate_up[:, I:], w1_gate_up[:, :I]], dim=1).contiguous()

    ref_view = BatchInvariantBf16Config.prepare_weights(w1_up_gate, w2)

    w1_buf = w1_gate_up.clone()
    BatchInvariantBf16Config.interleave_w13_(w1_buf, gate_first=True)
    w2_buf = w2.clone()

    torch.cuda.set_sync_debug_mode("error")
    try:
        prep_view = BatchInvariantBf16Config.prepare_weights(
            w1_buf, w2_buf, prepared=True
        )
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert prep_view["w1i"] is w1_buf
    assert prep_view["w2"] is w2_buf

    cfg = MoEConfig(
        routing=RoutingConfig(num_experts=E, top_k=k),
        quant=QuantConfig(),
        experts=ExpertConfig(intermediate_size=I),
        activation=SwiGLU(),
        backend=BackendOptions((BatchInvariantBf16Config(),)),
        execution=ExecutionConfig(tune_max_num_tokens=64),
        finalize=MoEFinalizeConfig(do_finalize=True),
    )
    layer = MoELayer(cfg, device=device)
    x = torch.randn(T, H, generator=g).to(device, torch.bfloat16)
    ids, wts = _routing(T, E, k, device)
    act = MoEActivationPack(
        x, None, ids, wts, routing_input_mode=RoutingInputMode.UnpackedPrecomputed
    )

    ref_pack = _pack(BatchInvariantBf16Config.BACKEND_KEY, ref_view)
    prep_pack = _pack(BatchInvariantBf16Config.BACKEND_KEY, prep_view)
    out_ref = layer(act, ref_pack)
    out_prep = layer(act, prep_pack)
    assert torch.equal(out_prep.view(torch.int16), out_ref.view(torch.int16))

    _check_output_writeback(layer, act, prep_pack)

    # In-place RL refit round-trip: uninterleave -> mutate expert 0 -> interleave
    BatchInvariantBf16Config.uninterleave_w13_(w1_buf, gate_first=True)
    w1_buf[0].mul_(2.0)
    BatchInvariantBf16Config.interleave_w13_(w1_buf, gate_first=True)
    out_after = layer(act, prep_pack)
    assert not torch.equal(out_after.view(torch.int16), out_prep.view(torch.int16))


def test_fp8_per_tensor_prepared_zero_sync_and_output_buffer():
    device = torch.device("cuda")
    T, E, k, H, I = 8, 4, 2, 128, 128
    g = torch.Generator(device="cpu").manual_seed(2)
    w1_bf16 = (torch.randn(E, 2 * I, H, generator=g) * 0.1).to(device, torch.bfloat16)
    w2_bf16 = (torch.randn(E, H, I, generator=g) * 0.1).to(device, torch.bfloat16)
    ref_view = BatchInvariantFp8PerTensorConfig.prepare_weights(
        w1_bf16,
        w2_bf16,
        hidden_states_scale_global=2.0,
        intermediate_scale_global=3.0,
    )

    w1_buf = ref_view["w1q"].clone()
    w2_buf = ref_view["w2q"].clone()
    sw1 = ref_view["s_w1"].clone()
    sw2 = ref_view["s_w2"].clone()
    sx = ref_view["s_x"].clone()
    sinter = ref_view["s_inter"].clone()
    mx = ref_view["m_x"].clone()
    minter = ref_view["m_inter"].clone()

    torch.cuda.set_sync_debug_mode("error")
    try:
        prep_view = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
            w1_buf,
            sw1,
            w2_buf,
            sw2,
            w1_input_scale=sx,
            w2_input_scale=sinter,
            prepared=True,
            w1_input_scale_inv=mx,
            w2_input_scale_inv=minter,
        )
    finally:
        torch.cuda.set_sync_debug_mode("default")

    cfg = MoEConfig(
        routing=RoutingConfig(num_experts=E, top_k=k),
        quant=QuantConfig(
            weight=QuantFormat.FP8PerTensor, activation=QuantFormat.FP8PerTensor
        ),
        experts=ExpertConfig(intermediate_size=I),
        activation=SwiGLU(),
        backend=BackendOptions((BatchInvariantFp8PerTensorConfig(),)),
        execution=ExecutionConfig(tune_max_num_tokens=64),
        finalize=MoEFinalizeConfig(do_finalize=True),
    )
    layer = MoELayer(cfg, device=device)
    x_bf16 = torch.randn(T, H, generator=g).to(device, torch.bfloat16)
    x_q, _ = BatchInvariantFp8PerTensorConfig.prepare_activations(
        x_bf16, hidden_states_scale_global=prep_view["m_x"]
    )
    ids, wts = _routing(T, E, k, device)
    act = MoEActivationPack(
        x_q, None, ids, wts, routing_input_mode=RoutingInputMode.UnpackedPrecomputed
    )
    ref_pack = _pack(BatchInvariantFp8PerTensorConfig.BACKEND_KEY, ref_view)
    prep_pack = _pack(BatchInvariantFp8PerTensorConfig.BACKEND_KEY, prep_view)
    assert torch.equal(
        layer(act, prep_pack).view(torch.int16),
        layer(act, ref_pack).view(torch.int16),
    )
    _check_output_writeback(layer, act, prep_pack)


@pytest.mark.parametrize(
    "quant",
    [
        QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8),
        QuantConfig(weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8),
    ],
    ids=["mxfp8", "deepseek_fp8"],
)
def test_fp8_block_output_buffer(quant: QuantConfig):
    device = torch.device("cuda")
    T, E, k, H, I = 8, 4, 2, 128, 128
    g = torch.Generator(device="cpu").manual_seed(3)
    w1_bf16 = (torch.randn(E, 2 * I, H, generator=g) * 0.1).to(device, torch.bfloat16)
    w2_bf16 = (torch.randn(E, H, I, generator=g) * 0.1).to(device, torch.bfloat16)
    view = BatchInvariantFp8BlockConfig.prepare_weights(w1_bf16, w2_bf16, quant=quant)

    cfg = MoEConfig(
        routing=RoutingConfig(num_experts=E, top_k=k),
        quant=quant,
        experts=ExpertConfig(intermediate_size=I),
        activation=SwiGLU(),
        backend=BackendOptions((BatchInvariantFp8BlockConfig(),)),
        execution=ExecutionConfig(tune_max_num_tokens=64),
        finalize=MoEFinalizeConfig(do_finalize=True),
    )
    layer = MoELayer(cfg, device=device)
    x_bf16 = torch.randn(T, H, generator=g).to(device, torch.bfloat16)
    x_q, x_sf = BatchInvariantFp8BlockConfig.prepare_activations(x_bf16, quant=quant)
    ids, wts = _routing(T, E, k, device)
    act = MoEActivationPack(
        x_q, x_sf, ids, wts, routing_input_mode=RoutingInputMode.UnpackedPrecomputed
    )
    pack = _pack(BatchInvariantFp8BlockConfig.BACKEND_KEY, view)
    _check_output_writeback(layer, act, pack)


@pytest.mark.parametrize(
    "quant,intermediate",
    [
        (
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            "per_token",
        ),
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
    ids=["nvfp4", "nvfp4_static", "mxfp4", "mxfp4w8a"],
)
def test_fp4_prepared_zero_sync_and_output_buffer(
    quant: QuantConfig, intermediate: str
):
    device = torch.device("cuda")
    T, E, k, H, I = 8, 4, 2, 128, 128
    g = torch.Generator(device="cpu").manual_seed(4)
    w1_bf16 = (torch.randn(E, 2 * I, H, generator=g) * 0.1).to(device, torch.bfloat16)
    w2_bf16 = (torch.randn(E, H, I, generator=g) * 0.1).to(device, torch.bfloat16)
    inter_s = (
        torch.full((E,), 1.5, dtype=torch.float32, device=device)
        if intermediate == "static"
        else None
    )
    ref_view = BatchInvariantFp4Config.prepare_weights(
        w1_bf16,
        w2_bf16,
        quant=quant,
        intermediate=intermediate,
        intermediate_scales=inter_s,
    )

    w1_buf = ref_view["gemm1_weights"].clone()
    w1_sf_buf = ref_view["gemm1_weights_scale"].clone()
    w2_buf = ref_view["gemm2_weights"].clone()
    w2_sf_buf = ref_view["gemm2_weights_scale"].clone()
    gs1 = ref_view["gemm1_alpha"].clone() if "gemm1_alpha" in ref_view else None
    gs2 = ref_view["gemm2_alpha"].clone() if "gemm2_alpha" in ref_view else None
    inter_s_buf = (
        ref_view["intermediate_scale"].clone() if intermediate == "static" else None
    )
    inter_inv_buf = (
        ref_view["intermediate_inv_scale"].clone() if intermediate == "static" else None
    )

    torch.cuda.set_sync_debug_mode("error")
    try:
        prep_view = BatchInvariantFp4Config.prepare_quantized_weights(
            w1_buf,
            w1_sf_buf,
            w2_buf,
            w2_sf_buf,
            quant=quant,
            w1_global_scale=gs1,
            w2_global_scale=gs2,
            intermediate=intermediate,
            intermediate_scales=inter_s_buf,
            intermediate_scales_inv=inter_inv_buf,
            prepared=True,
        )
    finally:
        torch.cuda.set_sync_debug_mode("default")

    cfg = MoEConfig(
        routing=RoutingConfig(num_experts=E, top_k=k),
        quant=quant,
        experts=ExpertConfig(intermediate_size=I),
        activation=SwiGLU(),
        backend=BackendOptions((BatchInvariantFp4Config(intermediate=intermediate),)),
        execution=ExecutionConfig(tune_max_num_tokens=64),
        finalize=MoEFinalizeConfig(do_finalize=True),
    )
    layer = MoELayer(cfg, device=device)
    x_bf16 = torch.randn(T, H, generator=g).to(device, torch.bfloat16)
    x_q, x_sf = BatchInvariantFp4Config.prepare_activations(x_bf16, quant=quant)
    ids, wts = _routing(T, E, k, device)
    act = MoEActivationPack(
        x_q, x_sf, ids, wts, routing_input_mode=RoutingInputMode.UnpackedPrecomputed
    )
    ref_pack = _pack(BatchInvariantFp4Config.BACKEND_KEY, ref_view)
    prep_pack = _pack(BatchInvariantFp4Config.BACKEND_KEY, prep_view)
    assert torch.equal(
        layer(act, prep_pack).view(torch.int16),
        layer(act, ref_pack).view(torch.int16),
    )
    _check_output_writeback(layer, act, prep_pack)
