# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the router (through the public op), the CuTe DSL plan, pair units and combine of the multi-head latent MoE
against plain-torch definitions, and the error raised on GPUs without a backend."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="needs an SM90+ GPU",
)

cute_plan = pytest.importorskip("flashinfer.fused_moe.multi_head_latent_moe._plan_cute")
cute_combine = pytest.importorskip(
    "flashinfer.fused_moe.multi_head_latent_moe._combine_cute"
)

from flashinfer.fused_moe.multi_head_latent_moe import api  # noqa: E402

from . import multi_head_latent_moe_reference as ref  # noqa: E402


def _sorted_plan(idx, heads, experts, bm):
    """Plain-torch plan with slot-order ranks (stable sort): (pos, blk_e, m_max, nvb, src), plus counts and ranks."""
    return ref.sorted_plan(idx, heads, experts, bm)


def _cases():
    torch.manual_seed(0)
    return [
        ("tiny", torch.randint(0, 8, (5, 2), dtype=torch.int32), 1, 8),
        ("one expert", torch.zeros(3000, 1, dtype=torch.int32), 3, 7),
        ("skewed", (torch.rand(20000, 4) ** 6 * 37).int(), 2, 37),
        (
            "preview",
            torch.stack([torch.randperm(256)[:6] for _ in range(6000)]).int(),
            3,
            256,
        ),
        (
            "groups > 1024 per thread",
            torch.randint(0, 10000, (50000, 2), dtype=torch.int32),
            4,
            10000,
        ),
        ("> 4096 blocks", torch.randint(0, 3, (300000, 2), dtype=torch.int32), 2, 3),
    ]


@pytest.mark.parametrize("bm", [64, 128])
@pytest.mark.parametrize("case", _cases(), ids=lambda c: c[0])
def test_plan_matches_sorted_definition(case, bm):
    _, idx, heads, experts = case
    idx = idx.cuda()
    want, counts, ranks = _sorted_plan(idx, heads, experts, bm)
    got = cute_plan.plan_finish(idx, counts, ranks, heads, experts, bm)
    assert got[2] == want[2]
    for name, a, b in zip(
        ("pos", "blk_e", "nvb", "src"),
        (got[0], got[1], got[3], got[4]),
        (want[0], want[1], want[3], want[4]),
        strict=True,
    ):
        assert torch.equal(a, b), name
    # atomic ranks: same blocks, and every slot lands in its group's rows exactly once
    fast = cute_plan.plan_fast(idx, heads, experts, bm)
    assert (
        fast[2] == want[2]
        and torch.equal(fast[1], want[1])
        and torch.equal(fast[3], want[3])
    )
    assert torch.equal(torch.sort(fast[0])[0], torch.sort(want[0])[0])
    assert torch.equal(
        fast[4][fast[0].long()],
        (torch.arange(idx.numel(), device="cuda") // idx.shape[1]).int(),
    )
    assert torch.equal(fast[4] < 0, want[4] < 0)


def _pair_units_definition(blk_e, nvb):
    e, units = blk_e[:nvb].tolist(), []
    run = 0
    for b in range(nvb):
        if b == 0 or e[b] != e[b - 1]:
            run = b
        if (b - run) % 2 == 0:
            units.append(b)
    return units


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c[0])
def test_pair_units_match_definition(case):
    """SM100 2-CTA work units: the first block of every pair of same-expert blocks, in block order."""
    _, idx, heads, experts = case
    plan, _, _ = _sorted_plan(idx.cuda(), heads, experts, 128)
    units, n_units = cute_plan.pair_units(plan[1], plan[3])
    expect = _pair_units_definition(plan[1].cpu(), int(plan[3].item()))
    assert int(n_units.item()) == len(expect)
    assert units[: len(expect)].tolist() == expect


def _fma_chain(y, pos, probs):
    """fp32 fma(probs_k, y_k, acc) for k = 0..K-1 from acc = 0, emulated in fp64 (products of fp32 values are exact in fp64)."""
    rows, top_k = probs.shape
    acc = torch.zeros(rows, y.shape[1], dtype=torch.float64, device=y.device)
    for k in range(top_k):
        acc = (
            (
                probs[:, k : k + 1].double()
                * y[pos.view(rows, top_k)[:, k].long()].double()
                + acc
            )
            .float()
            .double()
        )
    return acc.float().bfloat16()


@pytest.mark.parametrize("dim,top_k", [(64, 1), (256, 6), (512, 8)])
def test_combine_fixed_order_fma(dim, top_k):
    torch.manual_seed(1)
    rows = 3001
    m_max = rows * top_k + 517
    y = torch.randn(m_max, dim, device="cuda").bfloat16()
    y[::11] = 0.0
    pos = torch.randperm(m_max, device="cuda")[: rows * top_k].int()
    probs = torch.rand(rows, top_k, device="cuda")
    probs[::13, 0] = 0.0
    out = torch.full((rows, dim), 3.0, dtype=torch.bfloat16, device="cuda")
    cute_combine.combine(y, pos, probs, out)
    assert torch.equal(
        out.view(torch.int16), _fma_chain(y.float(), pos, probs).view(torch.int16)
    )
    with pytest.raises(ValueError, match="bf16"):
        cute_combine.combine(y.float(), pos, probs, out)  # slot rows are bf16 only


def _arch_backend():
    name = api._ARCH_BACKENDS.get(torch.cuda.get_device_capability()[0])
    try:
        api._load(name)
    except (ImportError, TypeError):
        return None
    return name


ROUTER_CASES = [  # (heads, tokens, D, E, K, bias_scale)
    (1, 1, 256, 8, 1, 0.01),
    (2, 77, 256, 64, 6, 0.01),
    (3, 1000, 256, 256, 6, 0.01),
    (2, 1000, 256, 256, 8, 1.0),  # skewed selection keys
    (2, 513, 256, 200, 6, 0.01),  # non power-of-two E
    (1, 300, 128, 8, 2, 0.01),
    (1, 300, 512, 128, 8, 0.01),
    (6, 129, 256, 32, 32, 0.01),  # K = 32: the router's largest top-k
    (2, 257, 256, 4, 4, 0.01),  # K = E
]


@pytest.mark.parametrize(
    "case", ROUTER_CASES, ids=lambda c: "H{}T{}D{}E{}K{}b{}".format(*c)
)
def test_router_matches_torch_fp32_router(case):
    """idx / probs from the op (return_routing) against a plain-torch fp32 router: identical top-k sets on every (head,
    token) that is not a near-tie of the fp64 selection keys (gap > 1e-5), ties to the lower index, and probs within fp32
    router accuracy on those rows."""
    heads, tokens, dim, experts, top_k, bias_scale = case
    arch = _arch_backend()
    inter = 128
    if arch is None or not api._supports(
        arch, dim, inter, experts, torch.device("cuda")
    ):
        pytest.skip(f"no CuTe DSL backend for D={dim} on this GPU")
    x, gate, bias, w_gate, w_up, w_down = ref.make_problem_on(
        "cuda", heads, tokens, dim, inter, experts, seed=21, bias_scale=bias_scale
    )
    weights = api.prepare_weights(w_gate, w_up, w_down, gate, backend=arch)
    try:
        _, idx, probs = api.multi_head_latent_moe(
            x, weights, bias, top_k=top_k, route_scale=4.9, return_routing=True
        )
    except ValueError as e:
        if "router" in str(e):
            pytest.skip(f"router limit, raised a clear error: {e}")
        raise
    idx_h, probs_h = idx.permute(1, 0, 2).long(), probs.permute(1, 0, 2)
    probs_r, idx_r = ref.route(x, gate, bias, top_k, 4.9, dtype=torch.float32)
    clear = ref.topk_margin(x, gate, bias, top_k) > 1e-5
    assert (idx_h[clear] == idx_r[clear]).all(), (
        "top-k (in selection order) differs on a row that is not a near-tie"
    )
    assert ref.topk_set_agreement(idx_h, idx_r) >= 0.999
    if not clear.any():
        return
    probs_o, idx_o = ref.route(x, gate, bias, top_k, 4.9, dtype=torch.float64)
    p_k = probs_h.gather(-1, torch.argsort(idx_h, -1))[clear].double()
    p_r = probs_r.gather(-1, torch.argsort(idx_r, -1))[clear].double()
    p_o = probs_o.gather(-1, torch.argsort(idx_o, -1))[clear]
    rel = lambda a, b: (a - b).abs() / b.abs()
    k32, k64, t64 = rel(p_k, p_r), rel(p_k, p_o), rel(p_r, p_o)
    # The router accumulates the 3-term bf16 split of the fp32 gate in fp32 (3x the terms of a plain fp32 dot product):
    # rms within 1e-6 of the fp32 router and the worst element within 1e-5 of both the fp32 router and fp64 (B200: worst
    # 7.6e-6 against fp64 where the torch fp32 router's worst is 1.8e-6).
    msg = (
        f"vs fp32: max {float(k32.max()):.2e} rms {float(k32.square().mean().sqrt()):.2e}; vs fp64: kernel max "
        f"{float(k64.max()):.2e}, torch fp32 max {float(t64.max()):.2e}"
    )
    assert float(k32.square().mean().sqrt()) <= 1e-6 and float(k32.max()) <= 1e-5, msg
    assert float(k64.max()) <= 1e-5, msg


def test_router_exact_ties_take_lower_index():
    """All scores equal (zero gate, zero bias): every row selects experts 0..K-1 with equal weights route_scale / K."""
    arch = _arch_backend()
    heads, tokens, dim, inter, experts, top_k = 2, 130, 256, 128, 64, 6
    if arch is None or not api._supports(
        arch, dim, inter, experts, torch.device("cuda")
    ):
        pytest.skip("no CuTe DSL backend on this GPU")
    x, gate, bias, w_gate, w_up, w_down = ref.make_problem_on(
        "cuda", heads, tokens, dim, inter, experts, seed=22
    )
    weights = api.prepare_weights(
        w_gate, w_up, w_down, torch.zeros_like(gate), backend=arch
    )
    _, idx, probs = api.multi_head_latent_moe(
        x,
        weights,
        torch.zeros_like(bias),
        top_k=top_k,
        route_scale=4.9,
        return_routing=True,
    )
    assert (idx.sort(-1).values == torch.arange(top_k, device="cuda")).all()
    torch.testing.assert_close(
        probs, torch.full_like(probs, 4.9 / top_k), rtol=1e-6, atol=0
    )


def test_unsupported_gpu_raises():
    """Without a backend for this GPU (SM90, SM100 and SM120 / SM121) prepare_weights raises NotImplementedError naming the
    supported architectures; it never falls back silently."""
    if torch.cuda.get_device_capability()[0] in api._ARCH_BACKENDS:
        pytest.skip("this GPU has a backend")
    _, gate, _, w_gate, w_up, w_down = ref.make_problem_on(
        "cuda", 1, 8, 256, 128, 8, seed=0
    )
    with pytest.raises(NotImplementedError, match="SM120"):
        api.prepare_weights(w_gate, w_up, w_down, gate)
