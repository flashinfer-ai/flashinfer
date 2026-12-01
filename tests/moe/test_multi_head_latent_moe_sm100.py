# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM100 (B200/B300) CuTe DSL expert kernels of the multi-head latent MoE.

Routing comes from the PyTorch reference router and the plan from the CuTe DSL ``plan_fast`` (the op's), so these tests depend
on no other backend. Checked: slot rows ``y`` against the reference ``accurate`` numerics, the op (fixed-order combine) against
the fp64 oracle, bitwise run-to-run, bitwise across paths (fused flash-MLP vs
up + down GEMMs, 2-CTA vs 1-CTA GEMMs) and grid sizes, and that every used row is written (NaN-filled buffers).
"""

import pytest
import torch

from flashinfer.fused_moe.multi_head_latent_moe import _combine_cute, _plan_cute, _sm100

from . import multi_head_latent_moe_reference as ref


def _is_sm100():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


pytestmark = pytest.mark.skipif(
    not _is_sm100(), reason="needs an SM100 (B200/B300) GPU"
)

ALPHA, LIMIT, SCALE = 1.702, 7.0, 4.9
SHAPES = [
    dict(
        heads=2, tokens=300, dim=256, inter=1280, experts=32, top_k=6
    ),  # preview dims (fused path)
    dict(
        heads=1, tokens=130, dim=128, inter=256, experts=200, top_k=8
    ),  # non power-of-two experts, mostly 1-row groups
    dict(
        heads=3, tokens=200, dim=512, inter=384, experts=24, top_k=4
    ),  # flagship-like D=512: 2 down N tiles, 3 up N tiles
    dict(
        heads=2, tokens=700, dim=256, inter=512, experts=16, top_k=2, bias_scale=2.0
    ),  # skewed load, empty experts
    dict(
        heads=2, tokens=257, dim=256, inter=128, experts=64, top_k=6
    ),  # narrow I (one fused chunk)
    dict(
        heads=1, tokens=129, dim=512, inter=3072, experts=8, top_k=8
    ),  # flagship candidate dims
]
SLOT = torch.bfloat16  # slot rows are bf16 (the op's only slot dtype)


def _ids(s):
    return (
        f"H{s['heads']}T{s['tokens']}D{s['dim']}I{s['inter']}E{s['experts']}K{s['top_k']}"
        + ("skew" if "bias_scale" in s else "")
    )


def _setup(shape, seed=0):
    """GPU problem, reference routing (token-major idx / probs), the CuTe plan, x rows and the SM100 weights."""
    heads, tokens, dim, inter, experts, top_k = (
        shape[k] for k in ("heads", "tokens", "dim", "inter", "experts", "top_k")
    )
    problem = ref.make_problem_on(
        "cuda",
        heads,
        tokens,
        dim,
        inter,
        experts,
        seed=seed,
        bias_scale=shape.get("bias_scale", 0.01),
    )
    x, gate, bias, w_gate, w_up, w_down = problem
    probs, idx = ref.route(x, gate, bias, top_k, SCALE)
    idx_r, probs_r = ref.token_major(idx, probs)
    plan = _plan_cute.plan_fast(idx_r, heads, experts, 128)
    x_rows = x.reshape(tokens * heads, dim).contiguous()
    return (
        problem,
        (idx_r, probs_r),
        plan,
        x_rows,
        _sm100.prepare_sm100_weights(w_gate, w_up, w_down),
    )


def _combine(y, pos, probs_r, tokens, heads, dim):
    out = torch.empty((tokens * heads, dim), dtype=torch.bfloat16, device="cuda")
    return _combine_cute.combine(y, pos, probs_r, out).view(tokens, heads, dim)


@pytest.mark.parametrize("shape", SHAPES, ids=_ids)
def test_supported(shape):
    assert _sm100.supports_sm100(shape["dim"], shape["inter"], shape["experts"], "cuda")


def test_sm100_prepared_w13_matches_owned_interleaved_bank():
    # External callers can pass their own contiguous [G, 2I, D] buffer directly to the op.
    gate = torch.randn(2, 128, 256, device="cuda", dtype=torch.bfloat16)
    up = torch.randn_like(gate)
    down = torch.randn_like(gate.transpose(1, 2))
    bank, _ = _sm100.prepare_sm100_weights(gate, up, down)
    assert bank.is_contiguous()
    assert torch.equal(bank[:, 0::2], gate.transpose(1, 2))
    assert torch.equal(bank[:, 1::2], up.transpose(1, 2))


def test_unsupported_shapes():
    assert not _sm100.supports_sm100(64, 128, 8, "cuda")  # D not a multiple of 128
    assert not _sm100.supports_sm100(128, 192, 8, "cuda")  # 2I not a multiple of 256
    assert not _sm100.supports_sm100(256, 1280, 0, "cuda")
    assert not _sm100.supports_sm100(256, 1280, 8, "cpu")


@pytest.mark.parametrize("shape", SHAPES, ids=_ids)
def test_slot_rows_match_reference(shape):
    """Every used slot row against the reference ``accurate`` MLP of its (expert, token): rel-L2 < 1e-3 (h can differ in the
    last bit where the accumulation order rounds differently)."""
    problem, _, (pos, blk_e, m_max, nvb, src), x_rows, wsm = _setup(shape)
    y = _sm100.run_experts_sm100(x_rows, src, blk_e, nvb, *wsm, m_max, ALPHA, LIMIT)
    assert y.shape == (m_max, shape["dim"]) and y.dtype == SLOT
    used = src >= 0
    assert int(used.sum()) == pos.numel()
    y_ref = ref.slot_rows_accurate(x_rows, src, blk_e, 128, *problem[3:], ALPHA, LIMIT)
    assert torch.isfinite(y[used].float()).all()
    y_ref = (
        y_ref.bfloat16().float()
    )  # the same single rounding of the fp32 accumulators
    err = ref.rel_rms(y[used].float(), y_ref[used])
    assert err < 1e-3, err


@pytest.mark.parametrize("shape", SHAPES, ids=_ids)
def test_full_op_matches_reference(shape):
    """Experts + fixed-order combine vs the fp64 oracle on the same routing: <= 1.5x the
    error of the reference ``accurate`` numerics."""
    heads, tokens, dim = shape["heads"], shape["tokens"], shape["dim"]
    problem, (idx_r, probs_r), (pos, blk_e, m_max, nvb, src), x_rows, wsm = _setup(
        shape
    )
    y = _sm100.run_experts_sm100(x_rows, src, blk_e, nvb, *wsm, m_max, ALPHA, LIMIT)
    out = _combine(y, pos, probs_r, tokens, heads, dim)
    x, _, _, w_gate, w_up, w_down = problem
    idx_h, probs_h = (
        ref.head_major(idx_r, tokens, heads),
        ref.head_major(probs_r, tokens, heads),
    )
    oracle = ref.experts_forward(
        x, idx_h, probs_h.double(), w_gate, w_up, w_down, "oracle"
    )
    accurate = ref.experts_forward(x, idx_h, probs_h, w_gate, w_up, w_down, "accurate")
    err_kernel, err_accurate = ref.rel_rms(out, oracle), ref.rel_rms(accurate, oracle)
    assert err_kernel <= 1.5 * err_accurate + 1e-6, (err_kernel, err_accurate)


@pytest.mark.parametrize("shape", [SHAPES[0], SHAPES[2], SHAPES[3]], ids=_ids)
def test_deterministic(shape):
    """y bitwise across runs on one plan; the op output bitwise across independent atomic plans and the sorted plan."""
    heads, tokens, dim, experts = (
        shape["heads"],
        shape["tokens"],
        shape["dim"],
        shape["experts"],
    )
    _, (idx_r, probs_r), (pos, blk_e, m_max, nvb, src), x_rows, wsm = _setup(
        shape, seed=1
    )
    used = src >= 0
    first = _sm100.run_experts_sm100(x_rows, src, blk_e, nvb, *wsm, m_max, ALPHA, LIMIT)
    for _ in range(2):
        again = _sm100.run_experts_sm100(
            x_rows, src, blk_e, nvb, *wsm, m_max, ALPHA, LIMIT
        )
        assert torch.equal(first[used], again[used])
    outs = []
    plans = [_plan_cute.plan_fast(idx_r, heads, experts, 128) for _ in range(2)]
    plans.append(ref.sorted_plan(idx_r, heads, experts, 128)[0])
    for p_pos, p_blk, p_m, p_nvb, p_src in plans:
        y = _sm100.run_experts_sm100(
            x_rows, p_src, p_blk, p_nvb, *wsm, p_m, ALPHA, LIMIT
        )
        outs.append(_combine(y, p_pos, probs_r, tokens, heads, dim))
    assert all(torch.equal(outs[0], o) for o in outs[1:])


@pytest.mark.parametrize(
    "shape",
    [s for s in SHAPES if _sm100.supports_fused_sm100(s["dim"], s["inter"])],
    ids=_ids,
)
def test_fused_bitwise_equals_two_gemm(shape):
    """The fused flash-MLP kernel (h on chip) gives the two-GEMM path's y bit for bit, for any grid."""
    _, _, (_, blk_e, m_max, nvb, src), x_rows, wsm = _setup(shape, seed=2)
    used = src >= 0
    two_gemm = _sm100.run_experts_sm100(
        x_rows, src, blk_e, nvb, *wsm, m_max, ALPHA, LIMIT, fused=False
    )
    for ctas in (None, 1, 2, 6, 34, 1000):
        y = torch.empty((m_max, shape["dim"]), dtype=SLOT, device="cuda")
        _sm100.fused_sm100(x_rows, src, *wsm, blk_e, nvb, y, ALPHA, LIMIT, ctas=ctas)
        assert torch.equal(y[used], two_gemm[used]), ctas


def _up_down(
    x_rows, src, blk_e, nvb, wsm, m_max, inter, dim, ctas=None, h=None, y=None
):
    w13t, w2t = wsm
    h = (
        torch.empty((m_max, inter), dtype=torch.bfloat16, device="cuda")
        if h is None
        else h
    )
    y = torch.empty((m_max, dim), dtype=SLOT, device="cuda") if y is None else y
    _sm100.up_sm100(x_rows, src, w13t, blk_e, nvb, h, ALPHA, LIMIT, ctas=ctas)
    _sm100.down_sm100(h, w2t, blk_e, nvb, src, y, ctas=ctas)
    return h, y


@pytest.mark.parametrize("shape", SHAPES, ids=_ids)
def test_two_gemm_grid_size_invariant(shape):
    """Every output tile comes from one CTA (pair) with a fixed K order: h and y do not depend on the persistent grid size."""
    dim, inter = shape["dim"], shape["inter"]
    _, _, (_, blk_e, m_max, nvb, src), x_rows, wsm = _setup(shape, seed=3)
    used = src >= 0
    h_ref, y_ref = _up_down(x_rows, src, blk_e, nvb, wsm, m_max, inter, dim)
    for ctas in (1, 2, 3, 6, 34, 1000):
        h, y = _up_down(x_rows, src, blk_e, nvb, wsm, m_max, inter, dim, ctas=ctas)
        assert torch.equal(h[used], h_ref[used]) and torch.equal(
            y[used], y_ref[used]
        ), ctas


@pytest.mark.parametrize("shape", [s for s in SHAPES if s["dim"] % 256 == 0], ids=_ids)
def test_two_cta_equals_one_cta(shape, monkeypatch):
    """The 2-CTA (weight-multicast) GEMMs and the 1-CTA GEMMs compute the same tiles in the same K order: identical h and y."""
    dim, inter = shape["dim"], shape["inter"]
    _, _, (_, blk_e, m_max, nvb, src), x_rows, wsm = _setup(shape, seed=4)
    used = src >= 0
    h2, y2 = _up_down(x_rows, src, blk_e, nvb, wsm, m_max, inter, dim)
    monkeypatch.setattr(_sm100, "USE_2CTA", False)
    h1, y1 = _up_down(x_rows, src, blk_e, nvb, wsm, m_max, inter, dim)
    assert torch.equal(h1[used], h2[used]) and torch.equal(y1[used], y2[used])


@pytest.mark.parametrize("shape", SHAPES, ids=_ids)
def test_nan_filled_buffers(shape):
    """With h and y pre-filled with NaN, every used row is written (finite) and equals the clean run; padding rows are not
    read by the combine."""
    dim, inter, heads, tokens = (
        shape["dim"],
        shape["inter"],
        shape["heads"],
        shape["tokens"],
    )
    _, (_, probs_r), (pos, blk_e, m_max, nvb, src), x_rows, wsm = _setup(shape, seed=5)
    used = src >= 0
    _, y_clean = _up_down(x_rows, src, blk_e, nvb, wsm, m_max, inter, dim)
    nan_h = torch.full(
        (m_max, inter), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    nan_y = torch.full((m_max, dim), float("nan"), dtype=SLOT, device="cuda")
    _, y = _up_down(x_rows, src, blk_e, nvb, wsm, m_max, inter, dim, h=nan_h, y=nan_y)
    assert torch.isfinite(y[used].float()).all() and torch.equal(y[used], y_clean[used])
    assert torch.isfinite(_combine(y, pos, probs_r, tokens, heads, dim)).all()
    if _sm100.supports_fused_sm100(dim, inter):
        y = torch.full((m_max, dim), float("nan"), dtype=SLOT, device="cuda")
        _sm100.fused_sm100(x_rows, src, *wsm, blk_e, nvb, y, ALPHA, LIMIT)
        assert torch.isfinite(y[used].float()).all() and torch.equal(
            y[used], y_clean[used]
        )


def test_pair_units_match_definition():
    """The 2-CTA work list: every used block of even rank within its expert, in block order."""
    g = torch.Generator(device="cuda").manual_seed(0)
    for heads, tokens, experts, top_k, skew in (
        (2, 3000, 32, 6, 0.0),
        (1, 5000, 8, 2, 3.0),
        (3, 900, 40, 4, 1.0),
    ):
        w = torch.rand(experts, device="cuda", generator=g) ** (1 + skew)
        idx = torch.multinomial(
            w.expand(tokens * heads, experts), top_k, generator=g
        ).int()
        _, blk_e, _, nvb, _ = _plan_cute.plan_fast(idx, heads, experts, 128)
        units, n = _sm100.pair_units(blk_e, nvb)
        nv = int(nvb.item())
        rank = torch.arange(nv, device="cuda") - torch.searchsorted(
            blk_e[:nv], blk_e[:nv]
        )
        expect = torch.nonzero(rank % 2 == 0).squeeze(1).int()
        assert int(n.item()) == expect.numel() and torch.equal(
            units[: expect.numel()], expect
        )


def test_empty_plan_and_padding_rows():
    """nvb = 0 runs no tile; a plan with one row per used expert (127 padding rows per block) is right on the used rows."""
    dim, inter, experts = 256, 256, 8
    _, _, _, w_gate, w_up, w_down = ref.make_problem_on(
        "cuda", 1, 1, dim, inter, experts, seed=3
    )
    wsm = _sm100.prepare_sm100_weights(w_gate, w_up, w_down)
    x_rows = torch.randn(
        5, dim, generator=torch.Generator("cuda").manual_seed(3), device="cuda"
    ).bfloat16()
    blk_e = torch.full((4,), experts, dtype=torch.int32, device="cuda")
    nvb = torch.zeros(1, dtype=torch.int32, device="cuda")
    src = torch.full((512,), -1, dtype=torch.int32, device="cuda")
    for fused in (False, True):
        y = _sm100.run_experts_sm100(
            x_rows,
            src,
            blk_e,
            nvb,
            *wsm,
            512,
            ALPHA,
            LIMIT,
            fused=fused,
        )
        assert y.shape == (512, dim)
    idx = torch.tensor([[1], [3], [6], [3], [1]], dtype=torch.int32, device="cuda")
    pos, blk_e, m_max, nvb, src = ref.sorted_plan(idx, 1, experts, 128)[0]
    used = src >= 0
    assert int(used.sum()) == 5
    y_ref = ref.slot_rows_accurate(x_rows, src, blk_e, 128, w_gate, w_up, w_down)
    for fused in (False, True):
        y = _sm100.run_experts_sm100(
            x_rows,
            src,
            blk_e,
            nvb,
            *wsm,
            m_max,
            ALPHA,
            LIMIT,
            fused=fused,
        )
        assert ref.rel_rms(y[used].float(), y_ref[used].bfloat16().float()) < 1e-3


@pytest.mark.parametrize("fused", [True, False], ids=["fused", "two_gemm"])
def test_rows_beyond_32bit_offsets(fused):
    """x, h and y element offsets above 2**31 (H=3 T=680000 has ~12.3M slot rows: y ~3.1e9 elements): the last blocks of a
    plan with m_max = 2**23 + 256 rows hold real rows, gathered from the tail of an x of 2**23 + 256 rows, and must equal
    the same rows computed by a small plan bitwise."""
    if torch.cuda.mem_get_info()[0] < (40 << 30):
        pytest.skip("needs 40 GB of free GPU memory")
    shape = SHAPES[0]
    dim = shape["dim"]
    _, _, (_, blk_e, m_max, nvb, src), x_rows, wsm = _setup(shape, seed=13)
    n2 = 2 * 128
    small = _sm100.run_experts_sm100(
        x_rows,
        src[:n2].contiguous(),
        blk_e[:2].contiguous(),
        torch.tensor([2], dtype=torch.int32, device="cuda"),
        *wsm,
        n2,
        ALPHA,
        LIMIT,
        fused=fused,
    )
    big_rows = (1 << 23) + n2  # (2**23 + 256) * 256 > 2**31 elements
    big_x = torch.zeros((big_rows, dim), dtype=torch.bfloat16, device="cuda")
    big_x[-x_rows.shape[0] :] = x_rows
    shift = big_rows - x_rows.shape[0]
    rows = src[:n2]
    nb = big_rows // 128
    big_src = torch.full((big_rows,), -1, dtype=torch.int32, device="cuda")
    big_src[-n2:] = torch.where(rows >= 0, rows + shift, rows)
    big_blk = torch.full((nb,), int(blk_e[0]), dtype=torch.int32, device="cuda")
    big_blk[-2:] = blk_e[:2]
    big = _sm100.run_experts_sm100(
        big_x,
        big_src,
        big_blk,
        torch.tensor([nb], dtype=torch.int32, device="cuda"),
        *wsm,
        big_rows,
        ALPHA,
        LIMIT,
        fused=fused,
    )
    valid = rows >= 0
    assert big.shape == (big_rows, dim)
    assert torch.equal(big[-n2:][valid], small[valid])
