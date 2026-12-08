# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Multi-head latent MoE at long-video token counts: tensors with more than 2**31 elements.

MAGI-2 at 540p / 30 s / 25 fps sees ~0.68M tokens per forward; with head-expert parallelism every GPU routes all of them for
its H heads. At H=3 the bf16 slot rows y [m_max, 256] exceed 2**31 elements; at H=12 x and out [T, H, 256] do as well. These
tests run the router and the op at such shapes (small I and E keep the memory down: the overflow risk is in the x / slot /
out addressing, not in I) and check finiteness, bitwise determinism and sampled rows (the last rows of x most of all) against
the PyTorch reference. They need tens of GB of GPU memory and skip with a message when it is not free.
"""

import pytest
import torch

from flashinfer.fused_moe.multi_head_latent_moe import _plan_cute, _route_cute, api

from . import multi_head_latent_moe_reference as ref

SCALE = 4.9
DIM, INTER, EXPERTS, TOP_K = 256, 128, 16, 6


def _need_gpu(major_ok, why):
    if not torch.cuda.is_available() or not major_ok(
        torch.cuda.get_device_capability()[0]
    ):
        pytest.skip(why)


def _need_memory(nbytes):
    free = torch.cuda.mem_get_info()[0]
    if free < nbytes:
        pytest.skip(
            f"needs {nbytes / 2**30:.1f} GB of free GPU memory, {free / 2**30:.1f} GB free"
        )


def _sample(tokens, n=2048, seed=0):
    """Token indices to check: the first and the last ``n`` tokens (the rows past 2**31 elements) and ``n`` random ones."""
    g = torch.Generator().manual_seed(seed)
    rnd = torch.randint(0, tokens, (n,), generator=g)
    return torch.cat((torch.arange(n), rnd, torch.arange(tokens - n, tokens))).unique()


def _problem(heads, tokens, experts=EXPERTS, inter=INTER, seed=0):
    torch.cuda.empty_cache()
    return ref.make_problem_on("cuda", heads, tokens, DIM, inter, experts, seed=seed)


def _routing_agrees(x_s, gate, bias, idx_s, probs_s):
    """Top-k agreement with the fp64 router on the sampled tokens; weights of the agreeing rows match fp64."""
    probs_r, idx_r = ref.route(x_s, gate, bias, TOP_K, SCALE, dtype=torch.float64)
    idx_r, probs_r = idx_r.transpose(0, 1), probs_r.transpose(0, 1)  # [t, H, K]
    same = (idx_s.long() == idx_r.long()).all(-1)
    assert same.float().mean() >= 0.999
    assert torch.allclose(probs_s[same].double(), probs_r[same], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("heads,tokens", [(12, 700000)], ids=["H12T700000"])
def test_route_x_beyond_2g_elements(heads, tokens):
    """Router (portable kernel, any SM90+ GPU) on x with T * H * D > 2**31 elements."""
    _need_gpu(lambda m: m >= 9, "needs an SM90+ GPU")
    assert tokens * heads * DIM > 2**31
    _need_memory(tokens * heads * DIM * 6 + tokens * heads * TOP_K * 24 + (2 << 30))
    x, gate, bias, *_ = _problem(heads, tokens, experts=64, inter=16)
    r3 = _route_cute.split_router_weight(gate)
    idx, probs = _route_cute.route(x, r3, bias, TOP_K, SCALE)
    idx2, probs2 = _route_cute.route(x, r3, bias, TOP_K, SCALE)
    assert torch.equal(idx, idx2) and torch.equal(probs, probs2)
    s = _sample(tokens).cuda()
    _routing_agrees(
        x[s],
        gate,
        bias,
        idx.view(tokens, heads, TOP_K)[s],
        probs.view(tokens, heads, TOP_K)[s],
    )


@pytest.mark.parametrize(
    "heads,tokens",
    [
        (
            3,
            680000,
        ),  # 540p 30 s 25 fps, H=3: y = 12.2M slot rows x 256 > 2**31 elements
        (12, 700000),  # H=12: x and out [T, H, 256] > 2**31 elements as well
    ],
    ids=["H3T680000", "H12T700000"],
)
@pytest.mark.parametrize("fused", [True, False], ids=["fused", "two_gemm"])
def test_op_beyond_2g_elements(heads, tokens, fused, monkeypatch):
    """The op at long-video token counts: finite, bitwise deterministic, sampled rows match the reference with
    the op's own routing (error vs the fp64 oracle within 1.5x that of the ``accurate`` reference numerics) and the fp64
    router. ``fused`` picks the SM100 expert path (fused flash-MLP or up + down GEMMs)."""
    _need_gpu(
        lambda m: m in api._ARCH_BACKENDS, "needs an SM90, SM100 or SM120 / SM121 GPU"
    )
    backend = api._device_backend(torch.device("cuda"))
    if backend != "sm100" and not fused:
        pytest.skip("only the SM100 backend has a two-GEMM expert path")
    mod = api._load(backend)
    if backend == "sm100":
        monkeypatch.setattr(mod, "USE_FUSED", fused)
    rows, slots = tokens * heads, tokens * heads * TOP_K
    m_max = _plan_cute.max_sorted_rows(slots, heads * EXPERTS, mod.BLOCK_M)
    assert m_max * DIM > 2**31
    # x fp32 staging (make_problem_on), x + 2 outputs, y, the plan and routing buffers
    _need_memory(rows * DIM * 10 + m_max * DIM * 2 + slots * 24 + (2 << 30))
    problem = _problem(heads, tokens)
    x, gate, bias, w_gate, w_up, w_down = problem
    weights = api.prepare_weights(w_gate, w_up, w_down, gate)
    out, idx, probs = api.multi_head_latent_moe(
        x, weights, bias, top_k=TOP_K, route_scale=SCALE, return_routing=True
    )
    assert torch.isfinite(out).all()
    out2 = api.multi_head_latent_moe(x, weights, bias, top_k=TOP_K, route_scale=SCALE)
    assert torch.equal(out, out2)
    del out2
    s = _sample(tokens).cuda()
    x_s, idx_s, probs_s = x[s], idx[s], probs[s]
    _routing_agrees(x_s, gate, bias, idx_s, probs_s)
    # expert numerics with the op's own routing ([H, t, K] for the reference)
    idx_h, probs_h = idx_s.transpose(0, 1), probs_s.transpose(0, 1)
    oracle = ref.experts_forward(
        x_s, idx_h, probs_h, w_gate, w_up, w_down, "oracle"
    ).double()
    accurate = ref.experts_forward(
        x_s, idx_h, probs_h, w_gate, w_up, w_down, "accurate"
    )
    err = (out[s].double() - oracle).norm() / oracle.norm()
    err_acc = (accurate.double() - oracle).norm() / oracle.norm()
    assert err <= max(1.5 * err_acc, 1e-6), (err, err_acc)


def test_too_many_slots_raise():
    """T * H * top_k beyond the plan's int32 rows is refused with a clear ValueError before any launch."""
    with pytest.raises(ValueError, match="int32"):
        _plan_cute.max_sorted_rows(2**31 - 512, 768, 128)
    assert _plan_cute.max_sorted_rows(2**30, 768, 128) < 2**31
