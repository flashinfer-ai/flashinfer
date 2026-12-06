# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the multi-head latent MoE reference and the weight layouts (no GPU, no kernel)."""

import pytest
import torch

from flashinfer.fused_moe.multi_head_latent_moe import _layout

from . import multi_head_latent_moe_reference as ref

SMALL = dict(heads=2, tokens=96, dim=64, inter=128, experts=8)
TOP_K = 2


def _problem(seed=0, bias_scale=0.01):
    return ref.make_problem(**SMALL, seed=seed, bias_scale=bias_scale)


def test_swiglu7_clamps_and_formula():
    gate = torch.tensor([-3.0, 0.5, 20.0], dtype=torch.float64)
    up = torch.tensor([-20.0, 0.5, 20.0], dtype=torch.float64)
    out = ref.swiglu7(gate, up)
    g = gate.clamp(max=7.0)
    u = up.clamp(-7.0, 7.0)
    expected = g * torch.sigmoid(1.702 * g) * (u + 1.0)
    torch.testing.assert_close(out, expected)
    assert out[2] == pytest.approx(
        7.0 * float(torch.sigmoid(torch.tensor(1.702 * 7.0, dtype=torch.float64))) * 8.0
    )


def test_route_weights_are_normalised_and_bias_only_selects():
    x, gate, bias, *_ = _problem(bias_scale=0.5)
    probs, idx = ref.route(x, gate, bias, TOP_K, route_scale=4.9)
    torch.testing.assert_close(probs.sum(-1), torch.full_like(probs.sum(-1), 4.9))
    assert idx.shape == (SMALL["heads"], SMALL["tokens"], TOP_K)
    assert (torch.sort(idx, dim=-1).values.diff(dim=-1) > 0).all()  # distinct experts
    zero_bias = ref.route(x, gate, torch.zeros_like(bias), TOP_K, route_scale=1.0)[0]
    # the returned probability is the raw sigmoid score of the chosen expert, never score + bias
    logits = torch.einsum("htd,hed->hte", x.transpose(0, 1).float(), gate)
    raw = torch.sigmoid(logits).gather(-1, idx)
    torch.testing.assert_close(probs / 4.9, raw / raw.sum(-1, keepdim=True))
    assert zero_bias.shape == probs.shape


def test_topk_tie_rule_prefers_lower_expert_index():
    x, gate, bias, *_ = _problem()
    _, idx = ref.route(
        x, torch.zeros_like(gate), torch.zeros_like(bias), TOP_K, route_scale=1.0
    )
    assert (idx == torch.arange(TOP_K)).all()


def test_stable_sort_route_matches_torch_topk_without_ties():
    x, gate, bias, *_ = _problem(seed=3)
    _, idx = ref.route(x, gate, bias, TOP_K, route_scale=1.0)
    logits = torch.einsum("htd,hed->hte", x.transpose(0, 1).float(), gate)
    selection = torch.sigmoid(logits) + bias[:, None, :]
    assert (
        ref.topk_set_agreement(idx, torch.topk(selection, TOP_K, dim=-1).indices) == 1.0
    )
    assert (idx == torch.topk(selection, TOP_K, dim=-1).indices).all()


def test_fp32_router_agrees_with_fp64():
    x, gate, bias, *_ = _problem(seed=5)
    _, idx32 = ref.route(x, gate, bias, TOP_K, 1.0, dtype=torch.float32)
    _, idx64 = ref.route(x, gate, bias, TOP_K, 1.0, dtype=torch.float64)
    assert ref.topk_set_agreement(idx32, idx64) >= 0.999


def test_accurate_is_closer_to_oracle_than_reference_and_deterministic():
    problem = _problem(seed=1)
    kwargs = dict(top_k=TOP_K, route_scale=4.9)
    oracle, idx_o, _ = ref.forward(*problem, numerics="oracle", **kwargs)
    accurate, idx_a, _ = ref.forward(*problem, numerics="accurate", **kwargs)
    reference, idx_r, _ = ref.forward(*problem, numerics="reference", **kwargs)
    assert (
        ref.topk_set_agreement(idx_a, idx_o) == 1.0
        and ref.topk_set_agreement(idx_r, idx_o) == 1.0
    )
    err_accurate = ref.rel_rms(accurate, oracle)
    err_reference = ref.rel_rms(reference, oracle)
    assert err_accurate < err_reference, (err_accurate, err_reference)
    again, _, _ = ref.forward(*problem, numerics="accurate", **kwargs)
    assert torch.equal(again, accurate)


@pytest.mark.parametrize("chunk", [8, 32, 64])
def test_chunk_layout_roundtrip_and_structure(chunk):
    _, _, _, w_gate, w_up, _ = _problem()
    w13 = _layout.chunk_gate_up(w_gate, w_up, chunk)
    assert w13.shape == (w_gate.shape[0], w_gate.shape[1], 2 * w_gate.shape[2])
    torch.testing.assert_close(w13[..., :chunk], w_gate[..., :chunk])
    torch.testing.assert_close(w13[..., chunk : 2 * chunk], w_up[..., :chunk])
    gate, up = _layout.unchunk_gate_up(w13, chunk)
    assert torch.equal(gate, w_gate) and torch.equal(up, w_up)


def test_interleaved_layout_roundtrip_and_structure():
    _, _, _, w_gate, w_up, _ = _problem()
    w13 = _layout.interleave_gate_up(w_gate, w_up)
    assert torch.equal(w13[..., 0::2], w_gate) and torch.equal(w13[..., 1::2], w_up)
    gate, up = _layout.deinterleave_gate_up(w13)
    assert torch.equal(gate, w_gate) and torch.equal(up, w_up)


def test_layout_rejects_bad_chunk():
    _, _, _, w_gate, w_up, _ = _problem()
    with pytest.raises(ValueError):
        _layout.chunk_gate_up(w_gate, w_up, 48)
