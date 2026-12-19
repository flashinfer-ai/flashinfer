# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""BF16/FP16 Frost with grouped [up G | gate G] FC1 rows."""

import pytest
import torch

from flashinfer.fused_moe import (
    BackendOptions,
    ExecutionConfig,
    ExpertConfig,
    FrostLowLatencyConfig,
    MoEActivationPack,
    MoEConfig,
    MoELayer,
    MoEWeightPack,
    QuantConfig,
    QuantFormat,
    ReLU2,
    RoutingConfig,
    SwiGLU,
)
from flashinfer.fused_moe.backends.frost_low_latency.runner import FrostLowLatencyRunner
from tests.moe.test_frost_low_latency import _require_gpu

FMA_TACTICS = [("ffma", a, b) for a in (1, 2, 4, 8) for b in (1, 2, 4, 8)]


def _config(dtype, experts, topk, intermediate, tokens):
    fmt = QuantFormat.BF16 if dtype == torch.bfloat16 else QuantFormat.FP16
    return MoEConfig(
        RoutingConfig(experts, topk),
        QuantConfig(weight=fmt, activation=fmt, output=fmt),
        ExpertConfig(intermediate),
        activation=SwiGLU(),
        backend=BackendOptions((FrostLowLatencyConfig(max_num_tokens=8),)),
        execution=ExecutionConfig(tune_max_num_tokens=tokens),
    )


def _case(dtype, tokens, hidden, intermediate, experts=6, topk=3, seed=0):
    _require_gpu(allow_sm120=True, allow_sm90=True, allow_sm80=True)
    torch.manual_seed(7411 + seed)
    x = torch.randn(tokens, hidden, device="cuda").to(dtype)
    w1 = (torch.randn(experts, 2 * intermediate, hidden, device="cuda") * 0.08).to(
        dtype
    )
    w2 = (torch.randn(experts, hidden, intermediate, device="cuda") * 0.08).to(dtype)
    ids = torch.stack(
        [torch.randperm(experts, device="cuda")[:topk] for _ in range(tokens)]
    ).to(torch.int32)
    scores = torch.rand(tokens, topk, device="cuda").softmax(-1)
    return x, w1, w2, ids, scores


def _runner(cfg):
    runner = FrostLowLatencyRunner(cfg, torch.device("cuda"))
    runner.check_support()
    runner.build()
    return runner


def _pack(view):
    pack = MoEWeightPack()
    pack.prepare_for("frost_low_latency", view)
    return pack


def _prepare(dtype):
    return (
        FrostLowLatencyConfig.prepare_bf16_weights
        if dtype == torch.bfloat16
        else FrostLowLatencyConfig.prepare_fp16_weights
    )


@pytest.mark.parametrize(
    "dtype,tokens,intermediate,group",
    [
        (torch.bfloat16, 1, 256, 32),
        (torch.bfloat16, 3, 160, 8),
        (torch.bfloat16, 8, 256, 64),
        (torch.float16, 2, 384, 32),
    ],
)
def test_grouped_rows_match_canonical_bits_for_every_tactic(
    dtype, tokens, intermediate, group
):
    x, w1, w2, ids, scores = _case(dtype, tokens, 256, intermediate)
    canonical = _pack(_prepare(dtype)(w1, w2))
    grouped = _pack(_prepare(dtype)(w1, w2, gated_weight_group_size=group))
    runner = _runner(_config(dtype, 6, 3, intermediate, tokens))
    act = MoEActivationPack(x, None, ids, scores)
    a, b = runner.pack_inputs(act, canonical), runner.pack_inputs(act, grouped)
    assert (len(a), b[9]) == (9, group)
    assert runner.get_cache_key_extras(a) == runner._cache_key_extras()
    assert runner.get_cache_key_extras(b) != runner.get_cache_key_extras(a)
    assert runner.get_valid_tactics(b, None) == FMA_TACTICS
    for tactic in FMA_TACTICS:
        expected = runner.forward(a, tactic).clone()
        assert torch.equal(runner.forward(b, tactic), expected), tactic


def test_sm90_cute_dsl_weights_are_shared_without_copy():
    from flashinfer.fused_moe.cute_dsl.sm90_contiguous_gather_grouped_gemm_act_fusion import (
        interleave_up_gate_sm90,
    )

    dtype, tokens, intermediate = torch.bfloat16, 2, 256
    x, w1, w2, ids, scores = _case(dtype, tokens, 512, intermediate, experts=8)
    up, gate = w1.chunk(2, dim=1)
    shared = interleave_up_gate_sm90(torch.cat([gate, up], dim=1))
    view = {"w1_weight": shared, "w2_weight": w2, "gated_weight_group_size": 32}
    cfg = _config(dtype, 8, 3, intermediate, tokens)
    runner = _runner(cfg)
    inputs = runner.pack_inputs(MoEActivationPack(x, None, ids, scores), _pack(view))
    assert inputs[3].data_ptr() == shared.data_ptr()
    assert inputs[4].data_ptr() == w2.data_ptr()
    expected = MoELayer(cfg)(
        MoEActivationPack(x, None, ids, scores), _pack(_prepare(dtype)(w1, w2))
    )
    result = MoELayer(cfg)(MoEActivationPack(x, None, ids, scores), _pack(view))
    assert torch.equal(result, expected)


def test_grouped_rows_exclude_tensor_core_tactics():
    from flashinfer.fused_moe.backends.frost_low_latency import runtime

    dtype, tokens, intermediate = torch.bfloat16, 4, 512
    x, w1, w2, ids, scores = _case(dtype, tokens, 2048, intermediate, 10, 10)
    cfg = _config(dtype, 10, 10, intermediate, tokens)
    runner = _runner(cfg)
    act = MoEActivationPack(x, None, ids, scores)
    grouped = runner.pack_inputs(
        act, _pack(_prepare(dtype)(w1, w2, gated_weight_group_size=32))
    )
    assert runner.get_valid_tactics(grouped, None) == FMA_TACTICS
    with pytest.raises(ValueError, match="canonical"):
        runtime.execute(grouped, cfg, ("wgmma", 2, 4, 128))


def test_layer_does_not_reuse_canonical_winner_for_grouped_rows():
    dtype, tokens, intermediate = torch.bfloat16, 4, 512
    x, w1, w2, ids, scores = _case(dtype, tokens, 2048, intermediate, 10, 10)
    layer = MoELayer(_config(dtype, 10, 10, intermediate, tokens))
    act = MoEActivationPack(x, None, ids, scores)
    expected = layer(act, _pack(_prepare(dtype)(w1, w2))).clone()
    ((key, (runner, _)),) = layer._winners.items()
    layer._winners[key] = (runner, ("wgmma", 2, 4, 128))
    grouped = _pack(_prepare(dtype)(w1, w2, gated_weight_group_size=32))
    assert torch.equal(layer(act, grouped), expected)
    assert len(layer._winners) == 2


def test_grouped_view_validation():
    dtype, tokens, intermediate = torch.bfloat16, 1, 256
    x, w1, w2, ids, scores = _case(dtype, tokens, 256, intermediate)
    runner = _runner(_config(dtype, 6, 3, intermediate, tokens))
    act = MoEActivationPack(x, None, ids, scores)
    canonical = _prepare(dtype)(w1, w2)
    for group in (12, 48, 0, True, 32.0):
        with pytest.raises(ValueError, match="gated_weight_group_size"):
            runner.pack_inputs(
                act, _pack(dict(canonical, gated_weight_group_size=group))
            )
    with pytest.raises(ValueError, match="gated_weight_group_size"):
        _prepare(dtype)(w1, w2, gated_weight_group_size=48)
    with pytest.raises(ValueError, match="gated_weight_group_size"):
        _prepare(dtype)(
            w1[:, :intermediate], w2, activation=ReLU2(), gated_weight_group_size=32
        )
    whole = runner.pack_inputs(
        act, _pack(dict(canonical, gated_weight_group_size=intermediate))
    )
    assert len(whole) == 9


def test_grouped_rows_replay_in_cuda_graph():
    dtype, tokens, intermediate = torch.bfloat16, 2, 256
    x, w1, w2, ids, scores = _case(dtype, tokens, 256, intermediate)
    canonical = _pack(_prepare(dtype)(w1, w2))
    grouped = _pack(_prepare(dtype)(w1, w2, gated_weight_group_size=32))
    runner = _runner(_config(dtype, 6, 3, intermediate, tokens))
    act = MoEActivationPack(x, None, ids, scores)
    a, b = runner.pack_inputs(act, canonical), runner.pack_inputs(act, grouped)
    tactic = FMA_TACTICS[0]
    runner.forward(b, tactic)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = runner.forward(b, tactic)
    for step in range(3):
        x.copy_(torch.randn_like(x) * (1 + step))
        graph.replay()
        assert torch.equal(out, runner.forward(a, tactic))
