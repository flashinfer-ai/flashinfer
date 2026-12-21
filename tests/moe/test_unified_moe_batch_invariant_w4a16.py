# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Unified W4A16 MoE through cuDNN, checked against FlashInfer's BF16 backend on independently decoded weights."""

import gc
import inspect
import io
import weakref
from functools import wraps

import numpy as np
import pytest
import torch

from flashinfer.batch_invariant import BatchInvariantUnsupportedError
from flashinfer.fused_moe import (
    BackendOptions,
    BatchInvariantBf16Config,
    BatchInvariantW4A16Config,
    ExecutionConfig,
    ExpertConfig,
    GELU,
    GeGLU,
    GeGLUTanh,
    Identity,
    MoEActivationPack,
    MoEConfig,
    MoEFinalizeConfig,
    MoELayer,
    MoEWeightPack,
    PowLU,
    QuantConfig,
    ReLU,
    ReLU2,
    RoutingConfig,
    RoutingInputMode,
    SiLU,
    SiTU,
    SwiGLU,
    SwiGLUStep,
)
from flashinfer.fused_moe.api import QuantFormat
from flashinfer.fused_moe.batch_invariant.reference_w4a16 import (
    decode_mxfp4,
    scales_row_major,
)
from flashinfer.fused_moe.batch_invariant.runner_w4a16 import BatchInvariantW4A16Runner
from flashinfer.fused_moe.layer import NoEligibleBackend
from flashinfer.tllm_enums import RoutingMethodType
from flashinfer.utils import get_compute_capability

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3), (10, 7)),
    reason="the batch-invariant MoE classes run on SM100 / SM103 / SM107",
)

# Kimi-K3 routed experts: hidden 3584, intermediate 3072, top-16 of 896 (112 per rank at EP8), SiTU (4, 25)
KIMI = dict(H=3584, I=3072, k=16, E=112)
SITU_KIMI = SiTU(gate_scale=4.0, linear_scale=25.0)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def _mx(E, N, K, g, lo=118, hi=130):
    w4 = torch.randint(0, 256, (E, N, K // 2), generator=g, dtype=torch.uint8)
    sf = torch.randint(lo, hi, (E, N, K // 32), generator=g, dtype=torch.uint8)
    return w4.cuda(), sf.cuda()


def _routing(T, k, E, g):
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).to(
        torch.int32
    )
    w = torch.rand(T, k, generator=g)
    w = (w / w.sum(-1, keepdim=True)).float()
    return ids.cuda(), w.cuda()


def _layer(
    E,
    k,
    I,
    act,
    offset=0,
    e_local=None,
    finalize=True,
    tune_max=1024,
    quant=None,
    hidden_size=None,
    *,
    bf16=False,
    routing=None,
):
    backend = BatchInvariantBf16Config() if bf16 else BatchInvariantW4A16Config()
    if quant is None:
        quant = QuantConfig() if bf16 else QuantConfig(weight=QuantFormat.MXFP4)
    if routing is None:
        routing = RoutingConfig(
            num_experts=E, top_k=k, method=RoutingMethodType.Renormalize
        )
    cfg = MoEConfig(
        routing=routing,
        quant=quant,
        experts=ExpertConfig(
            intermediate_size=I,
            local_expert_offset=offset,
            local_num_experts=E if e_local is None else e_local,
            hidden_size=hidden_size,
        ),
        activation=act,
        backend=BackendOptions((backend,)),
        execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=tune_max),
        finalize=MoEFinalizeConfig(do_finalize=finalize),
    )
    dev = torch.device("cuda")
    layer = MoELayer(cfg, device=dev)
    cc = torch.cuda.get_device_capability(dev)
    assert backend.supported(cc[0] * 10 + cc[1], cfg)
    return layer


def _w4_pack(w1, s1, w2, s2, act):
    p = MoEWeightPack({})
    p.prepare_for(
        BatchInvariantW4A16Runner.backend_key,
        BatchInvariantW4A16Config.prepare_quantized_weights(
            w1, s1, w2, s2, activation=act
        ),
    )
    return p


def _bf16_pack(w1, s1, w2, s2, act):
    # Start with the checkpoint bytes, before either backend permutes the FC1 rows.
    pack = MoEWeightPack({})
    pack.prepare_for(
        BatchInvariantBf16Config.BACKEND_KEY,
        BatchInvariantBf16Config.prepare_weights(
            decode_mxfp4(w1, s1), decode_mxfp4(w2, s2), activation=act
        ),
    )
    return pack


def _prerouted(x, ids, weights, mode=RoutingInputMode.UnpackedPrecomputed):
    return MoEActivationPack(
        x, None, topk_ids=ids, topk_weights=weights, routing_input_mode=mode
    )


def _spy_cudnn_op(monkeypatch, name):
    """Observe calls while running the real cuDNN implementation."""
    import cudnn

    op = getattr(cudnn.ops, name)
    signature = inspect.signature(op)
    calls = []

    @wraps(op)
    def observed(*args, **kwargs):
        calls.append(signature.bind(*args, **kwargs).arguments)
        return op(*args, **kwargs)

    monkeypatch.setattr(cudnn.ops, name, observed)
    return calls


def test_prepare_from_bf16_matches_mxfp4_quant_then_prepare_quantized(monkeypatch):
    """The two preparation paths delegate to cuDNN and produce identical checkpoint bytes."""
    from flashinfer.batch_invariant.quantization.mx_api import mx_quantize
    from flashinfer.batch_invariant.quantization.mx_spec import MXFP4
    from flashinfer.fused_moe.batch_invariant.api import interleave_fc1

    calls = _spy_cudnn_op(monkeypatch, "moe_prepare_weights")
    g = torch.Generator().manual_seed(2)
    E, H, I = 2, 256, 128
    fc1 = (torch.randn(E, 2 * I, H, generator=g) * 0.05).to(torch.bfloat16).cuda()
    fc2 = (torch.randn(E, H, I, generator=g) * 0.05).to(torch.bfloat16).cuda()
    prepared = BatchInvariantW4A16Config.prepare_weights(fc1, fc2)
    cpu = BatchInvariantW4A16Config.prepare_weights(fc1.cpu(), fc2.cpu())
    c1, q1 = mx_quantize(fc1.reshape(-1, H), MXFP4, "linear")
    c2, q2 = mx_quantize(fc2.reshape(-1, I), MXFP4, "linear")
    s1, s2 = q1.view(E, 2 * I, H // 32), q2.view(E, H, I // 32)
    checkpoint = BatchInvariantW4A16Config.prepare_quantized_weights(
        c1.view(E, 2 * I, H // 2), s1, c2.view(E, H, I // 2), s2
    )
    assert len(calls) == 3
    for call in calls:
        assert call["recipe"] == "mxfp4_bf16" and call["batch_invariant"] is True
    assert calls[0].get("block_scales") is None and calls[1].get("block_scales") is None
    scales = calls[2]["block_scales"]
    assert torch.equal(scales[0], s1) and torch.equal(scales[1], s2)
    assert torch.equal(checkpoint["w1i"], interleave_fc1(c1.view(E, 2 * I, H // 2)))
    assert torch.equal(scales_row_major(checkpoint["s1t"]), interleave_fc1(s1))
    assert torch.equal(checkpoint["w2"], c2.view(E, H, I // 2))
    assert torch.equal(scales_row_major(checkpoint["s2t"]), s2)
    for key in ("w1i", "s1t", "w2", "s2t"):
        assert torch.equal(prepared[key], checkpoint[key]), key
        assert cpu[key].is_cuda and torch.equal(cpu[key], checkpoint[key]), key


def test_prepare_quantized_weights_from_mixed_devices():
    """An explicit pack device allows checkpoint codes and scales to come from different devices."""
    g = torch.Generator().manual_seed(7)
    config = BatchInvariantW4A16Config
    w1, s1 = _mx(2, 256, 128, g)
    w2, s2 = _mx(2, 128, 128, g)
    packed = config.prepare_quantized_weights(w1, s1, w2, s2)
    mixed = config.prepare_quantized_weights(w1, s1.cpu(), w2, s2.cpu(), device="cuda")
    assert mixed["w2"].data_ptr() == w2.data_ptr()
    for key in ("w1i", "s1t", "w2", "s2t"):
        assert torch.equal(mixed[key], packed[key]), key


@pytest.mark.parametrize(
    "d1,d2,gate_first",
    [
        ("cpu", "cuda", False),
        ("cuda", "cpu", False),
        ("cuda", "cuda", True),
        ("cpu", "cuda", True),
    ],
)
def test_floating_weight_staging_is_bounded(d1, d2, gate_first):
    """Transfers and FC1 reordering must not stage a full floating tensor on CUDA."""
    prepare = BatchInvariantW4A16Config.prepare_weights
    E, H, I = 32, 512, 512
    g = torch.Generator().manual_seed(7)
    fc1 = torch.randn(E, 2 * I, H, generator=g, dtype=torch.bfloat16)
    fc2 = torch.randn(E, H, I, generator=g, dtype=torch.bfloat16)
    expected = prepare(fc1, fc2)  # Also warm up the cuDNN quantizer.
    w1 = (fc1.roll(I, 1) if gate_first else fc1).to(d1)
    w2 = fc2.to(d2)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    actual = prepare(w1, w2, gate_first=gate_first)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    keys = ("w1i", "s1t", "w2", "s2t")
    packed = sum(actual[key].nbytes for key in keys)
    # Allow several per-expert temporaries, but no second packed model or
    # whole-device copy of either source tensor.
    assert peak - packed < min(packed, fc1.nbytes, fc2.nbytes)
    for key in keys:
        assert torch.equal(actual[key], expected[key]), key


@pytest.mark.parametrize("E", [1, 3])
def test_gate_first_streams_cpu_rows(monkeypatch, E):
    """CUDA peak statistics cannot detect a full copy of FC1 on the host."""
    from flashinfer.fused_moe.batch_invariant import weight_layout

    swap = weight_layout.swap_fc1_halves

    def swap_one(rows):
        assert rows.shape[0] == 1
        return swap(rows)

    monkeypatch.setattr(weight_layout, "swap_fc1_halves", swap_one)
    prepare = BatchInvariantW4A16Config.prepare_weights
    g = torch.Generator().manual_seed(15)
    w1 = torch.randn(E, 256, 128, generator=g)
    w2 = torch.randn(E, 128, 128, generator=g)
    expected = prepare(w1, w2, activation=SITU_KIMI)
    actual = prepare(w1.roll(128, 1), w2, gate_first=True, activation=SITU_KIMI)
    for key in ("w1i", "s1t", "w2", "s2t"):
        assert torch.equal(actual[key], expected[key]), key
    for key in ("gated", "act", "params"):
        assert actual[key] == expected[key]


@pytest.mark.parametrize("e1,e2", [(0, 0), (1, 2), (2, 1), (1025, 1025)])
def test_gate_first_validates_expert_counts_before_slicing(e1, e2):
    with pytest.raises(ValueError, match="experts"):
        BatchInvariantW4A16Config.prepare_weights(
            torch.empty(1, 256, 128).expand(e1, -1, -1),
            torch.empty(1, 128, 128).expand(e2, -1, -1),
            gate_first=True,
        )


def test_gate_first_and_reusable_checkpoints_match_cudnn_packing():
    """FlashInfer's mutable weight views are directly consumable by cuDNN."""
    g = torch.Generator().manual_seed(47)
    config = BatchInvariantW4A16Config
    w1, s1 = _mx(2, 256, 128, g)
    w2, s2 = _mx(2, 128, 128, g)
    fc1, fc2 = decode_mxfp4(w1, s1), decode_mxfp4(w2, s2)
    canonical = config.prepare_weights(fc1, fc2)
    swapped = config.prepare_weights(fc1.roll(128, 1), fc2, gate_first=True)
    packed = config.prepare_quantized_weights(w1, s1, w2, s2)
    codes = w1.roll(128, 1)
    mutable = config.prepare_quantized_weights(
        codes, s1.roll(128, 1), w2, s2, gate_first=True, inplace=True
    )
    assert mutable["w1i"].data_ptr() == codes.data_ptr()
    restored = config.prepare_quantized_weights(
        codes, mutable["s1t"], w2, mutable["s2t"], prepared=True
    )
    for key in ("w1i", "s1t", "w2", "s2t"):
        assert torch.equal(canonical[key], swapped[key]), key
        assert torch.equal(packed[key], restored[key]), key
        assert mutable[key].data_ptr() == restored[key].data_ptr()
    layer = _layer(2, 1, 128, SwiGLU())
    x = torch.randn(5, 128, generator=g).to(torch.bfloat16).cuda()
    ap = _prerouted(x, *_routing(5, 1, 2, g))
    results = []
    for view in (packed, restored):
        weights = MoEWeightPack({})
        weights.prepare_for(config.BACKEND_KEY, view)
        results.append(bits(layer(ap, weights)))
    assert torch.equal(*results)

    # Refresh the scale buffers of a cuDNN-prepared view through FlashInfer's
    # lifecycle API. The next launch on the original pack must see the new bytes.
    weights = MoEWeightPack({})
    weights.prepare_for(config.BACKEND_KEY, packed)
    updated = config.prepare_quantized_weights(w1, s1 + 1, w2, s2 + 1, out=packed)
    for name in ("s1t", "s2t"):
        assert updated[name].data_ptr() == packed[name].data_ptr()
    fresh = _w4_pack(w1, s1 + 1, w2, s2 + 1, SwiGLU())
    got = bits(layer(ap, weights))
    assert torch.equal(got, bits(layer(ap, fresh)))
    assert not torch.equal(got, results[0])


@pytest.mark.parametrize(
    "mode,weight_dtype",
    [
        (RoutingInputMode.FromLogits, torch.float32),
        (RoutingInputMode.UnpackedPrecomputed, torch.float32),
        (RoutingInputMode.UnpackedPrecomputed, torch.bfloat16),
        (RoutingInputMode.PackedPrecomputed, torch.float32),
        (RoutingInputMode.PackedPrecomputed, torch.bfloat16),
    ],
)
def test_layer_routes_through_cudnn_and_matches_decoded_bf16(
    monkeypatch, mode, weight_dtype
):
    """Check every routing mode, dropped slots, packed rounding, and the unfinalized result."""
    from flashinfer.autotuner import autotune
    from flashinfer.fused_moe.batch_invariant.api import combine_unfinalized

    g = torch.Generator().manual_seed(9)
    H, I, k, E, T = 512, 384, 8, 32, 700
    act = SITU_KIMI
    weights = (*_mx(E, 2 * I, H, g), *_mx(E, H, I, g))
    pw = _w4_pack(*weights, act)
    pb = _bf16_pack(*weights, act)
    lw = _layer(E, k, I, act)
    lb = _layer(E, k, I, act, bf16=True)
    unfinalized = _layer(E, k, I, act, finalize=False)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    logits = torch.randn(T, E, generator=g).cuda()
    ids, sc = _routing(T, k, E, g)
    sc = sc.to(weight_dtype)
    ids[1, 0] = -1
    ids[2, 3] = E + 5

    def inputs(n):
        if mode is RoutingInputMode.FromLogits:
            return MoEActivationPack(
                x[:n], None, routing_input_mode=mode, routing_logits=logits[:n]
            )
        return _prerouted(x[:n], ids[:n], sc[:n], mode)

    ref = bits(lb(inputs(T), pb))
    calls = _spy_cudnn_op(monkeypatch, "moe_forward")
    packed = mode is RoutingInputMode.PackedPrecomputed
    for n in (0, 1, 5, 77, T):
        ap = inputs(n)
        out = lw(ap, pw)
        assert out.dtype == torch.bfloat16 and out.shape == (n, H)
        assert torch.equal(bits(out), ref[:n]), n
        if not n:
            continue
        call = calls[-1]
        assert call["batch_invariant"] is True
        if mode is RoutingInputMode.FromLogits:
            assert torch.equal(call["routing_logits"], ap.routing_logits)
            assert call["top_k"] == k
        else:
            assert torch.equal(call["topk_ids"], ap.topk_ids)
            assert torch.equal(call["topk_weights"], ap.topk_weights)
            assert call.get("packed", False) is packed
        triple = unfinalized(ap, pw)
        assert calls[-1]["finalize"] is False
        assert triple[1].dtype == (torch.bfloat16 if packed else weight_dtype)
        assert torch.equal(bits(combine_unfinalized(*triple)), bits(out)), n

    # The profiler can rebuild the tensor list without its Python attributes.
    runner = lw.runners[0]
    ap = inputs(5)
    tensors = runner.pack_inputs(ap, pw)
    replay = runner.forward(
        list(tensors), tactic=0, **runner.launch_kwargs_for(tensors)
    )
    assert torch.equal(bits(replay), ref[:5])
    lw.reset_winner()
    with autotune(True):
        assert torch.equal(bits(lw(ap, pw)), ref[:5])
    assert torch.equal(bits(lw(ap, pw)), ref[:5])


def test_deepseek_v3_grouped_routing_survives_plain_list_replay():
    """Grouped selection uses biased scores, then scales the unbiased normalized weights."""
    g = torch.Generator().manual_seed(71)
    H, I, k, E, T = 256, 128, 4, 32, 17
    act = SwiGLU()
    routing = RoutingConfig(
        num_experts=E,
        top_k=k,
        method=RoutingMethodType.DeepSeekV3,
        n_group=4,
        topk_group=1,
        routed_scaling_factor=1.75,
    )
    weights = (*_mx(E, 2 * I, H, g), *_mx(E, H, I, g))
    pw = _w4_pack(*weights, act)
    pb = _bf16_pack(*weights, act)
    lw = _layer(E, k, I, act, routing=routing)
    lb = _layer(E, k, I, act, routing=routing, bf16=True)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16).cuda()
    # Without grouping expert 0 wins. Without the bias, group 1 wins.
    # With both, group 2 wins and experts 16..19 have equal unbiased weights.
    logits = torch.full((T, E), -8.0, device="cuda")
    logits[:, 0] = 4.0
    logits[:, 8:12] = 1.25
    logits[:, 16:20] = 0.0
    bias = torch.zeros(E, device="cuda")
    bias[16:20] = torch.tensor([0.45, 0.40, 0.35, 0.30], device="cuda")
    ap = MoEActivationPack(
        x,
        None,
        routing_input_mode=RoutingInputMode.FromLogits,
        routing_logits=logits,
        routing_bias=bias,
    )
    ids = torch.arange(16, 20, dtype=torch.int32, device="cuda").repeat(T, 1)
    scores = torch.full((T, k), 1.75 / k, device="cuda")
    ref = bits(lb(_prerouted(x, ids, scores), pb))
    assert torch.equal(bits(lb(ap, pb)), ref)
    assert torch.equal(bits(lw(ap, pw)), ref)

    # Autotuning can rebuild the tensor list without its Python attributes.
    runner = lw.runners[0]
    packed = runner.pack_inputs(ap, pw)
    assert runner.get_valid_tactics(packed, profile=None) == [0]
    replay = runner.forward(list(packed), tactic=0, **runner.launch_kwargs_for(packed))
    assert torch.equal(bits(replay), ref)


@pytest.mark.parametrize(
    "act",
    [
        SwiGLU(),
        SwiGLU(alpha=1.702, beta=1.0, limit=7.0),
        SwiGLUStep(limit=7.0),
        GeGLU(),
        GeGLUTanh(),
        PowLU(m=2.5),
        ReLU2(),
        Identity(),
        ReLU(),
        SiLU(),
        GELU(),
    ],
)
def test_typed_activation_matches_decoded_bf16(act):
    """Cover gated and ungated FC1 with the same typed activation on both backends."""
    g = torch.Generator().manual_seed(31)
    H, I, k, E = 512, 384, 8, 32
    weights = (*_mx(E, 2 * I if act.is_gated else I, H, g), *_mx(E, H, I, g))
    pw = _w4_pack(*weights, act)
    pb = _bf16_pack(*weights, act)
    lw = _layer(E, k, I, act)
    lb = _layer(E, k, I, act, bf16=True)
    for T in (3, 300):
        x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
        ap = _prerouted(x, *_routing(T, k, E, g))
        assert torch.equal(bits(lw(ap, pw)), bits(lb(ap, pb))), T


@pytest.mark.parametrize("E", [112, 56], ids=["ep8", "ep16"])
def test_batch_permutation_and_subbatch_invariance_kimi_shape(E):
    """At the Kimi-K3 expert shape (H 3584, I 3072, top-16, SiTU 4 / 25; 112 local experts = EP8 of 896, 56 = EP16) a token's
    bits do not depend on the batch: prefixes of 1 .. 4096 tokens, a permutation, sub-batches, a token alone, and a probe
    token with 2048 others on its own experts (one hot group) or on unrelated experts; the batches span the dispatcher's
    token tiles 8 .. 128 (decode to prefill), the hot group (2049 rows) several 128-token tiles."""

    g = torch.Generator().manual_seed(6 + E)
    H, I, k = KIMI["H"], KIMI["I"], KIMI["k"]
    T = 4096
    w = _w4_pack(*_mx(E, 2 * I, H, g), *_mx(E, H, I, g), SITU_KIMI)
    layer = _layer(E, k, I, SITU_KIMI, tune_max=T)

    def forward(x, ids, weights):
        return layer(_prerouted(x, ids, weights), w)

    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    ids, sc = _routing(T, k, E, g)
    full = bits(forward(x, ids, sc))
    for n in (1, 2, 3, 7, 16, 33, 64, 128, 255, 512, 1000, 2048, 4095):
        assert torch.equal(bits(forward(x[:n], ids[:n], sc[:n])), full[:n]), n
    perm = torch.randperm(T, generator=torch.Generator().manual_seed(7)).cuda()
    assert torch.equal(bits(forward(x[perm], ids[perm], sc[perm])), full[perm])
    for n in (1, 5, 100, 777):
        idx = torch.randperm(T, generator=torch.Generator().manual_seed(n))[:n].cuda()
        assert torch.equal(bits(forward(x[idx], ids[idx], sc[idx])), full[idx]), n
    extra = 2048
    x_e = (torch.randn(extra, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    w_e = torch.rand(extra, k, generator=g).cuda()
    for t in (0, T // 2, T - 1):
        hot = ids[t : t + 1].expand(extra, k).contiguous()
        out = forward(
            torch.cat([x[t : t + 1], x_e]),
            torch.cat([ids[t : t + 1], hot]),
            torch.cat([sc[t : t + 1], w_e]),
        )
        assert torch.equal(bits(out)[:1], full[t : t + 1]), ("hot group", t)
        mine = set(ids[t].tolist())
        others = (
            torch.tensor(
                [e for e in range(E) if e not in mine][:k],
                dtype=torch.int32,
                device="cuda",
            )
            .view(1, k)
            .expand(extra, k)
            .contiguous()
        )
        out = forward(
            torch.cat([x[t : t + 1], x_e]),
            torch.cat([ids[t : t + 1], others]),
            torch.cat([sc[t : t + 1], w_e]),
        )
        assert torch.equal(bits(out)[:1], full[t : t + 1]), ("unrelated hot experts", t)


def test_accuracy_against_a_float32_reference_kimi_shape():
    """Compare with an independent PyTorch evaluation of SiTU on the decoded Kimi-K3 experts."""
    g = torch.Generator().manual_seed(8)
    H, I, k, E = KIMI["H"], KIMI["I"], KIMI["k"], KIMI["E"]
    codes1, s1 = _mx(E, 2 * I, H, g)
    codes2, s2 = _mx(E, H, I, g)
    weights = _w4_pack(codes1, s1, codes2, s2, SITU_KIMI)
    T = 64
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    ids, sc = _routing(T, k, E, g)
    got = _layer(E, k, I, SITU_KIMI)(_prerouted(x, ids, sc), weights).float()
    # Decode one expert at a time to bound peak memory.
    contributions = torch.zeros(T, k, H, device="cuda")
    for e in range(E):
        t, r = torch.where(ids == e)
        if not t.numel():
            continue
        w1 = decode_mxfp4(codes1[e : e + 1], s1[e : e + 1])[0].float()
        w2 = decode_mxfp4(codes2[e : e + 1], s2[e : e + 1])[0].float()
        up, gate = (x[t].float() @ w1.T).chunk(2, dim=1)
        act = (
            4.0
            * torch.tanh(gate / 4.0)
            * torch.sigmoid(gate)
            * (25.0 * torch.tanh(up / 25.0))
        )
        contributions[t, r] = sc[t, r, None] * (act @ w2.T)
    ref = contributions.sum(dim=1)
    rel = ((got - ref).norm() / ref.norm()).item()
    assert rel < 1e-2, rel


@pytest.mark.parametrize("T", [1, 77, 700, 1100])
def test_layer_forward_replays_in_a_cuda_graph(T):
    """The layer's forward (from logits: the routing, the plan, both W4A16 GEMMs at the token tile T picks, the combine)
    captured in a CUDA graph: a replay over new inputs written into the captured buffers gives the eager bits on those
    inputs, and two replays agree."""

    g = torch.Generator().manual_seed(23 + T)
    H, I, k, E = 512, 384, 8, 32
    act = SiTU(gate_scale=4.0, linear_scale=25.0)
    w1, s1 = _mx(E, 2 * I, H, g)
    w2, s2 = _mx(E, H, I, g)
    W = _w4_pack(w1, s1, w2, s2, act)
    layer = _layer(E, k, I, act, tune_max=max(T, 1024), hidden_size=H)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    logits = torch.randn(T, E, generator=g).cuda()
    output = torch.empty_like(x) if T == 77 else None
    pack = MoEActivationPack(
        x,
        None,
        routing_input_mode=RoutingInputMode.FromLogits,
        routing_logits=logits,
        output=output,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer(pack, W)  # the compile happens outside the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out_g = layer(pack, W)
    if output is not None:
        assert out_g is output
    torch.cuda.synchronize()
    for trial in range(2):
        x.copy_((torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16))
        logits.copy_(torch.randn(T, E, generator=g))
        ref = layer(
            MoEActivationPack(
                x.clone(),
                None,
                routing_input_mode=RoutingInputMode.FromLogits,
                routing_logits=logits.clone(),
            ),
            W,
        ).clone()
        for _ in range(2):
            out_g.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(bits(out_g), bits(ref)), (T, trial)


@pytest.mark.parametrize("T", [3, 300])
@pytest.mark.parametrize("from_logits", [False, True], ids=["prerouted", "logits"])
def test_expert_parallel_shard_is_the_bf16_shard_on_the_decoded_weights(T, from_logits):
    """An expert-parallel shard (``local_expert_offset`` / ``local_num_experts``, the shard's MXFP4 experts) gives the bits
    of the bf16 backend's shard on the decoded weights, finalized and unfinalized, and the shards' unfinalized rows folded
    in slot order are the full layer's output."""
    g = torch.Generator().manual_seed(41 + T)
    H, I, k, E, R = 512, 256, 6, 48, 4
    e_local = E // R
    act = SwiGLU()
    w1, s1 = _mx(E, 2 * I, H, g)
    w2, s2 = _mx(E, H, I, g)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    if from_logits:
        from flashinfer.fused_moe.batch_invariant.api import route

        logits = torch.randn(T, E, generator=g).cuda()
        ids, wts = route(logits, k)
        ap = MoEActivationPack(
            x,
            None,
            routing_input_mode=RoutingInputMode.FromLogits,
            routing_logits=logits,
        )
    else:
        ids, wts = _routing(T, k, E, g)
        ap = _prerouted(x, ids, wts)

    def bf16_layer(offset, finalize):
        return _layer(E, k, I, act, offset, e_local, finalize=finalize, bf16=True)

    full = _layer(E, k, I, act)(ap, _w4_pack(w1, s1, w2, s2, act))
    rows = torch.zeros(T * k, H, dtype=torch.bfloat16, device="cuda")
    for r in range(R):
        sl = slice(r * e_local, (r + 1) * e_local)
        parts = [t[sl].contiguous() for t in (w1, s1, w2, s2)]
        Wr = _w4_pack(*parts, act)
        Wb = _bf16_pack(*parts, act)
        off = r * e_local
        out_w = _layer(E, k, I, act, off, e_local)(ap, Wr)
        assert torch.equal(bits(out_w), bits(bf16_layer(off, True)(ap, Wb))), r
        y, w_r, dest = _layer(E, k, I, act, off, e_local, finalize=False)(ap, Wr)
        yb, wb, destb = bf16_layer(off, False)(ap, Wb)
        assert torch.equal(bits(w_r), bits(wb)), r
        live = ((ids >= off) & (ids < off + e_local)).reshape(-1)
        assert torch.equal(dest >= 0, live) and torch.equal(destb >= 0, live), r
        assert torch.equal(bits(y[dest[live].long()]), bits(yb[destb[live].long()])), r
        rows[live] = y[dest[live].long()]
    # the slot-order fold of the gathered rows (one dense map: slot i's row at position i) is the full layer's output
    from flashinfer.fused_moe.batch_invariant.api import combine_unfinalized

    ident = torch.arange(T * k, dtype=torch.int32, device="cuda")
    assert torch.equal(bits(combine_unfinalized(rows, wts, ident)), bits(full))


def test_unsupported_shapes_and_flags_are_refused():
    with pytest.raises(NoEligibleBackend, match="multiple of 128"):
        _layer(32, 8, 192, SwiGLU())
    with pytest.raises(NoEligibleBackend, match="hidden_size 320"):
        _layer(32, 8, 256, SwiGLU(), hidden_size=320)
    for flags in (dict(per_token_scale=True), dict(swizzled_scale_factors=True)):
        with pytest.raises(NoEligibleBackend, match=next(iter(flags))):
            _layer(
                32,
                8,
                256,
                SwiGLU(),
                quant=QuantConfig(weight=QuantFormat.MXFP4, **flags),
            )

    g = torch.Generator().manual_seed(2)
    w1, s1 = _mx(2, 256, 256, g)
    w2, s2 = _mx(2, 256, 128, g)
    prepare = BatchInvariantW4A16Config.prepare_quantized_weights
    with pytest.raises(ValueError, match="128"):
        prepare(w1[:, :, :96], s1[:, :, :6], w2, s2)
    with pytest.raises(ValueError, match="block_scales"):
        prepare(w1, s1[:, :, :-1], w2, s2)
    with pytest.raises(TypeError, match="uint8"):
        prepare(w1, s1, w2, s2.float())
    with pytest.raises(ValueError, match="16-byte"):
        prepare(w1, s1, _unaligned(w2), s2)
    # Interleaving FC1 and copying scales must work even for unaligned checkpoint views.
    copied = prepare(_unaligned(w1), _unaligned(s1), w2, _unaligned(s2))
    aligned = prepare(w1, s1, w2, s2)
    for key in ("w1i", "s1t", "w2", "s2t"):
        assert copied[key].data_ptr() % 16 == 0
        assert torch.equal(copied[key], aligned[key])

    layer, W, *_ = _w4_logits_case(1, 1, 256, 128, 2, seed=3)
    ids = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
    wts = torch.ones(1, 1, dtype=torch.float32, device="cuda")
    x_odd = torch.empty(257, dtype=torch.bfloat16, device="cuda")[1:].view(1, 256)
    with pytest.raises(BatchInvariantUnsupportedError, match="16 bytes"):
        layer(_prerouted(x_odd, ids, wts), W)


def _unaligned(t):
    storage = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
    return storage[1:].view(t.shape).copy_(t)


def _w4_logits_case(T, k, H, I, E, seed):
    g = torch.Generator().manual_seed(seed)
    w1, s1 = _mx(E, 2 * I, H, g)
    w2, s2 = _mx(E, H, I, g)
    act = SwiGLU()
    layer, W = _layer(E, k, I, act), _w4_pack(w1, s1, w2, s2, act)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    logits = torch.randn(T, E, generator=g).cuda()
    pack = MoEActivationPack(
        x, None, routing_input_mode=RoutingInputMode.FromLogits, routing_logits=logits
    )
    return layer, W, pack, lambda: _w4_pack(w1, s1, w2, s2, act)


def test_caller_output_buffer():
    layer, weights, pack, _ = _w4_logits_case(5, 2, 256, 128, 8, seed=79)
    ref = layer(pack, weights)
    pack.output = torch.empty_like(ref)
    assert layer(pack, weights) is pack.output
    assert torch.equal(bits(pack.output), bits(ref))
    runner = layer.runners[0]
    tensors = runner.pack_inputs(pack, weights)
    pack.output.zero_()
    out = runner.forward(list(tensors), **runner.launch_kwargs_for(tensors))
    assert out is pack.output and torch.equal(bits(out), bits(ref))
    pack.output.fill_(7)
    unfinalized = _layer(8, 2, 128, SwiGLU(), finalize=False)
    assert len(unfinalized(pack, weights)) == 3
    assert (pack.output == 7).all()
    pack.output = pack.hidden_states_q
    with pytest.raises(ValueError, match="must not overlap"):
        layer(pack, weights)
    pack.output = _unaligned(ref)
    with pytest.raises(ValueError, match="16-byte aligned"):
        layer(pack, weights)
    empty = MoEActivationPack(
        pack.hidden_states_q[:0],
        None,
        routing_input_mode=RoutingInputMode.FromLogits,
        routing_logits=pack.routing_logits[:0],
        output=ref[:0],
    )
    assert layer(empty, weights) is empty.output


def test_inference_output_and_integral_routing_config():
    layer, weights, pack, _ = _w4_logits_case(5, 2, 256, 128, 8, seed=113)
    ref = layer(pack, weights)
    routing = RoutingConfig(
        num_experts=np.int64(8), top_k=np.int64(2), method=RoutingMethodType.Renormalize
    )
    numeric = _layer(8, 2, 128, SwiGLU(), routing=routing)
    with torch.inference_mode():
        buffer = torch.empty_like(ref)
    for output in (buffer, torch.empty_like(ref, requires_grad=True)):
        pack.output = output
        got = numeric(pack, weights)
        assert got is pack.output
        assert torch.equal(bits(got), bits(ref))


def test_prepared_weight_cache_tracks_changes_and_releases_storage(monkeypatch):
    """An unchanged pack reuses its cuDNN weights. Both replacements and in-place mutations affect the next call."""
    T, k, H, I, E = 5, 4, 256, 128, 16
    layer, W, pack, fresh = _w4_logits_case(T, k, H, I, E, seed=83)
    runner = layer.runners[0]
    calls = _spy_cudnn_op(monkeypatch, "moe_forward")
    ref = bits(layer(pack, W))
    view = W.get_view(runner.backend_key)
    kept = calls[-1]["weights"]
    assert "_ops" not in vars(kept) and "_own" not in vars(kept)
    assert torch.equal(bits(layer(pack, W)), ref)
    assert calls[-1]["weights"] is kept
    # Checkpoints contain the view alone. Rebuilding it must reuse the loaded tensors.
    stream = io.BytesIO()
    torch.save(view, stream)
    stream.seek(0)
    loaded = torch.load(stream, weights_only=True)
    restored = MoEWeightPack({})
    restored.prepare_for(runner.backend_key, loaded)
    assert torch.equal(bits(layer(pack, restored)), ref)
    for name in ("w1i", "s1t", "w2", "s2t"):
        assert getattr(calls[-1]["weights"], name) is loaded[name]
    good = view["w2"]
    view["w2"] = good.view(torch.int8)
    with pytest.raises(TypeError, match="weight view|fc2"):
        layer(pack, W)
    view["w2"] = good
    assert torch.equal(bits(layer(pack, W)), ref)
    view["w2"].transpose_(1, 2)
    with pytest.raises(ValueError, match="weight view|fc2"):
        layer(pack, W)
    view["w2"].transpose_(1, 2)
    assert torch.equal(bits(layer(pack, W)), ref)
    # a well-formed weight and its scale words in their place, by replacement and by an in-place write: the launch reads
    # the view as it is now (the bits of a plain copy of it), nothing derived from what it held before
    names = ("w2", "s2t")
    good = {n: view[n] for n in names}
    other_view = _w4_logits_case(T, k, H, I, E, seed=89)[1].get_view(runner.backend_key)
    other = {n: other_view[n] for n in names}
    assert all(other[n].shape == good[n].shape for n in names)

    def as_a_copy():
        Wd = MoEWeightPack({})
        Wd.prepare_for(runner.backend_key, dict(view))
        return bits(layer(pack, Wd))

    for n in names:
        view[n] = other[n]
    replaced = bits(layer(pack, W))
    assert torch.equal(replaced, as_a_copy()) and not torch.equal(replaced, ref)
    for n in names:
        view[n] = good[n]
    assert torch.equal(bits(layer(pack, W)), ref)
    saved = {n: good[n].clone() for n in names}
    for n in names:
        good[n].copy_(other[n])
    assert torch.equal(bits(layer(pack, W)), replaced)
    for n in names:
        good[n].copy_(saved[n])
    assert torch.equal(bits(layer(pack, W)), ref)
    # a pack prepared and called under inference mode (its tensors track no version) is kept as well
    with torch.inference_mode():
        Wi = fresh()
        assert torch.equal(bits(layer(pack, Wi)), ref)
        kept = calls[-1]["weights"]
        assert torch.equal(bits(layer(pack, Wi)), ref)
        assert calls[-1]["weights"] is kept
    # the kept object lives in the view: a dropped pack is released
    W2 = fresh()
    assert torch.equal(bits(layer(pack, W2)), ref)
    alive = weakref.ref(W2.get_view(runner.backend_key)["w1i"])
    calls.clear()
    del W2
    gc.collect()
    assert alive() is None


def test_a_malformed_weight_view_is_refused_where_it_enters():
    """A hand-built mapping receives the same validation as a prepared view."""
    layer, W, pack, _ = _w4_logits_case(5, 4, 256, 128, 16, seed=79)
    key = layer.runners[0].backend_key
    ref = bits(layer(pack, W))
    view = W.get_view(key)
    for name, bad, err in (
        ("s1t", view["s1t"][:, :1].contiguous(), ValueError),
        ("w2", view["w2"].view(torch.int8), TypeError),
        ("w1i", _unaligned(view["w1i"]), ValueError),
        ("s2t", _unaligned(view["s2t"]), ValueError),
    ):
        malformed = dict(view)
        malformed[name] = bad
        Wb = MoEWeightPack({})
        Wb.prepare_for(key, malformed)
        with pytest.raises(err, match="weight view|fc[12]"):
            layer(pack, Wb)
    assert torch.equal(bits(layer(pack, W)), ref)
