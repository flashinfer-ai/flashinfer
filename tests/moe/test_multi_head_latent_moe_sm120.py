# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM120 fused expert MLP of the multi-head latent MoE (CuTe DSL; 128-row and 64-row kernels).

Routing comes from the PyTorch reference router and the plans from the plain-torch sorted plan and the CuTe DSL ``plan_fast``,
so these tests depend on no other backend. Checked: slot rows against the reference ``accurate`` numerics, the op (fixed-order
combine) against the fp64 oracle, bitwise run-to-run, across grid sizes, across the two
block sizes and across plans, and that every used row is written (poisoned allocator).
"""

import pytest
import torch

from flashinfer.fused_moe.multi_head_latent_moe import _combine_cute, _plan_cute, _sm120

from . import multi_head_latent_moe_reference as ref

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="needs an SM120 / SM121 GPU",
)

ALPHA, LIMIT, SCALE = 1.702, 7.0, 4.9
SHAPES = [
    dict(heads=2, tokens=300, inter=1280, experts=32, top_k=6, bias_scale=0.01),
    dict(
        heads=1, tokens=130, inter=192, experts=200, top_k=8, bias_scale=0.01
    ),  # non power-of-two experts, odd chunk count
    dict(
        heads=3, tokens=700, inter=1280, experts=24, top_k=6, bias_scale=1.0
    ),  # skewed routing: big, small and empty experts
    dict(
        heads=1, tokens=5, inter=256, experts=8, top_k=2, bias_scale=0.01
    ),  # mostly padding rows
    dict(
        heads=2, tokens=257, inter=128, experts=64, top_k=6, bias_scale=0.01
    ),  # narrow I
]
BMS = sorted(_sm120._KERNELS)  # 64 and 128-row kernels
SLOT = torch.bfloat16  # slot rows are bf16 (the op's only slot dtype)


def _ids(s):
    return f"H{s['heads']}T{s['tokens']}I{s['inter']}E{s['experts']}K{s['top_k']}b{s['bias_scale']}"


def _setup(shape, seed=0, bm=_sm120.BLOCK_M):
    """GPU problem, reference routing (token-major), the sorted plan for ``bm``, x rows and the SM120 weights."""
    heads, tokens, inter, experts, top_k = (
        shape[k] for k in ("heads", "tokens", "inter", "experts", "top_k")
    )
    problem = ref.make_problem_on(
        "cuda",
        heads,
        tokens,
        256,
        inter,
        experts,
        seed=seed,
        bias_scale=shape["bias_scale"],
    )
    x, gate, bias, w_gate, w_up, w_down = problem
    probs, idx = ref.route(x, gate, bias, top_k, SCALE)
    idx_r, probs_r = ref.token_major(idx, probs)
    plan = ref.sorted_plan(idx_r, heads, experts, bm)[0]
    x_rows = x.reshape(tokens * heads, 256).contiguous()
    return (
        problem,
        (idx_r, probs_r),
        plan,
        x_rows,
        _sm120.prepare_sm120_weights(w_gate, w_up, w_down),
    )


def _combine(y, pos, probs_r, tokens, heads):
    out = torch.empty((tokens * heads, 256), dtype=torch.bfloat16, device="cuda")
    return _combine_cute.combine(y, pos, probs_r, out).view(tokens, heads, 256)


@pytest.mark.parametrize("bm", BMS)
@pytest.mark.parametrize("shape", SHAPES, ids=_ids)
def test_matches_reference(shape, bm):
    heads, tokens = shape["heads"], shape["tokens"]
    problem, (idx_r, probs_r), (pos, blk_e, m_max, nvb, src), x_rows, w = _setup(
        shape, bm=bm
    )
    y = _sm120.run_experts_sm120(
        x_rows, src, blk_e, nvb, w, m_max, ALPHA, LIMIT, block_m=bm
    )
    assert y.shape == (m_max, 256) and y.dtype == SLOT
    valid = src >= 0
    assert torch.isfinite(y[valid].float()).all()
    # slot rows against the reference accurate MLP (bf16 h may round differently in the last bit)
    y_ref = ref.slot_rows_accurate(x_rows, src, blk_e, bm, *problem[3:], ALPHA, LIMIT)
    y_ref = (
        y_ref.bfloat16().float()
    )  # the same single rounding of the fp32 accumulators
    assert ref.rel_rms(y[valid].float(), y_ref[valid]) < 1e-3
    # full op (fixed-order combine) vs the fp64 oracle with the same routing, against the reference ``accurate`` numerics
    out = _combine(y, pos, probs_r, tokens, heads)
    x, _, _, w_gate, w_up, w_down = problem
    idx_h, probs_h = (
        ref.head_major(idx_r, tokens, heads),
        ref.head_major(probs_r, tokens, heads),
    )
    oracle = ref.experts_forward(
        x, idx_h, probs_h.double(), w_gate, w_up, w_down, numerics="oracle"
    )
    accurate = ref.experts_forward(
        x, idx_h, probs_h, w_gate, w_up, w_down, numerics="accurate"
    )
    err_kernel, err_accurate = ref.rel_rms(out, oracle), ref.rel_rms(accurate, oracle)
    assert err_kernel <= 1.5 * err_accurate + 1e-6, (err_kernel, err_accurate)


@pytest.mark.parametrize("bm", BMS)
def test_deterministic_and_schedule_independent(bm):
    """Bitwise identical across runs and across grid sizes (every block is computed by one CTA in a fixed order)."""
    _, _, (pos, blk_e, m_max, nvb, src), x_rows, w = _setup(SHAPES[2], seed=3, bm=bm)
    valid = src >= 0
    run = lambda n: _sm120.run_experts_sm120(
        x_rows,
        src,
        blk_e,
        nvb,
        w,
        m_max,
        ALPHA,
        LIMIT,
        num_ctas=n,
        block_m=bm,
    )[valid]
    first = run(None)
    for num_ctas in (None, 1, 7, 64, 1000):
        assert torch.equal(first, run(num_ctas)), num_ctas


@pytest.mark.parametrize("shape", SHAPES, ids=_ids)
def test_block_sizes_agree_bitwise(shape):
    """Both kernels compute every row with the same K order and chunk order, so the op output does not depend on BM."""
    heads, tokens, experts = shape["heads"], shape["tokens"], shape["experts"]
    _, (idx_r, probs_r), _, x_rows, w = _setup(shape, seed=11)
    outs = []
    for bm in BMS:
        pos, blk_e, m_max, nvb, src = ref.sorted_plan(idx_r, heads, experts, bm)[0]
        y = _sm120.run_experts_sm120(
            x_rows, src, blk_e, nvb, w, m_max, ALPHA, LIMIT, block_m=bm
        )
        outs.append(_combine(y, pos, probs_r, tokens, heads))
    assert torch.equal(outs[0], outs[1])


@pytest.mark.parametrize("bm", BMS)
def test_op_bitwise_equal_with_sort_free_plan(bm):
    """Every sorted row is computed on its own, so the op output does not depend on the row order inside an expert."""
    shape = SHAPES[2]
    heads, tokens, experts = shape["heads"], shape["tokens"], shape["experts"]
    _, (idx_r, probs_r), _, x_rows, w = _setup(shape, seed=5, bm=bm)
    outs = []
    for plan in (
        ref.sorted_plan(idx_r, heads, experts, bm)[0],
        _plan_cute.plan_fast(idx_r, heads, experts, bm),
    ):
        pos, blk_e, m_max, nvb, src = plan
        y = _sm120.run_experts_sm120(
            x_rows, src, blk_e, nvb, w, m_max, ALPHA, LIMIT, block_m=bm
        )
        outs.append(_combine(y, pos, probs_r, tokens, heads))
    assert torch.equal(outs[0], outs[1])


@pytest.mark.parametrize("bm", BMS)
def test_poisoned_slot_rows_written(bm):
    """run_experts_sm120 allocates y itself: poison the caching allocator (NaN bytes) and check every used row is finite and
    equal to the clean run."""
    _, _, (pos, blk_e, m_max, nvb, src), x_rows, w = _setup(SHAPES[2], seed=9, bm=bm)
    valid = src >= 0
    clean = _sm120.run_experts_sm120(
        x_rows, src, blk_e, nvb, w, m_max, ALPHA, LIMIT, block_m=bm
    )
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    poison = [
        torch.full((n,), 0xFF, dtype=torch.uint8, device="cuda")
        for n in [1 << 20] * 16 + [1 << 26] * 4
    ]
    del poison
    y = _sm120.run_experts_sm120(
        x_rows, src, blk_e, nvb, w, m_max, ALPHA, LIMIT, block_m=bm
    )
    assert torch.isfinite(y[valid].float()).all() and torch.equal(
        y[valid], clean[valid]
    )


def test_supports_and_layout():
    dev = torch.cuda.current_device()
    assert _sm120.supports_sm120(256, 1280, 256, dev)
    assert not _sm120.supports_sm120(128, 1280, 256, dev)
    assert not _sm120.supports_sm120(512, 3072, 128, dev)
    assert not _sm120.supports_sm120(256, 1288, 256, dev)
    # the K permutation is a bijection and the prepared layout is a pure permutation of the weights
    perm = _sm120._k_perm()
    assert sorted(perm) == list(range(256))
    g = torch.Generator().manual_seed(0)
    w_gate, w_up = (torch.randn(2, 256, 64, generator=g).bfloat16() for _ in range(2))
    w_down = torch.randn(2, 64, 256, generator=g).bfloat16()
    w = _sm120.prepare_sm120_weights(w_gate, w_up, w_down)
    assert w.shape == (2, 4, 12288)
    expect = (
        torch.cat((w_gate.flatten(), w_up.flatten(), w_down.flatten()))
        .float()
        .sort()
        .values
    )
    assert torch.equal(w.flatten().float().sort().values, expect)


def test_rejects_bad_arguments():
    _, _, (pos, blk_e, m_max, nvb, src), x_rows, w = _setup(SHAPES[3])
    with pytest.raises(ValueError):
        _sm120.run_experts_sm120(
            x_rows, src, blk_e, nvb, w, m_max, ALPHA, LIMIT, block_m=32
        )
    with pytest.raises(ValueError):
        _sm120.run_experts_sm120(
            x_rows, src, blk_e, nvb, w, m_max + 64, ALPHA, LIMIT, block_m=128
        )
    with pytest.raises(ValueError):
        _sm120.run_experts_sm120(
            x_rows.float(), src, blk_e, nvb, w, m_max, ALPHA, LIMIT
        )


@pytest.mark.parametrize("bm", BMS)
def test_slot_rows_beyond_32bit_offsets(bm):
    """y element offsets above 2**31 (m_max * 256 > 2**31, e.g. H=3 T=462400): the last blocks of a plan with
    m_max = 2**23 + 2 * bm rows hold real rows and must equal the same rows computed at the start of a small plan."""
    if torch.cuda.mem_get_info()[0] < 8 << 30:
        pytest.skip("needs 8 GB of free GPU memory")
    _, _, (pos, blk_e, m_max, nvb, src), x_rows, w = _setup(SHAPES[0], seed=13, bm=bm)
    rows = src[
        : 2 * bm
    ].clone()  # first two blocks of the small plan (expert blk_e[0], blk_e[1])
    small = _sm120.run_experts_sm120(
        x_rows,
        src[: 2 * bm].contiguous(),
        blk_e[:2].contiguous(),
        torch.tensor([2], dtype=torch.int32, device="cuda"),
        w,
        2 * bm,
        ALPHA,
        LIMIT,
        block_m=bm,
    )
    big_m = (1 << 23) + 2 * bm  # (2**23 + 2 bm) * 256 > 2**31 elements
    nb = big_m // bm
    big_src = torch.full((big_m,), -1, dtype=torch.int32, device="cuda")
    big_src[-2 * bm :] = rows
    big_blk = torch.full((nb,), int(blk_e[0]), dtype=torch.int32, device="cuda")
    big_blk[-2:] = blk_e[:2]
    big = _sm120.run_experts_sm120(
        x_rows,
        big_src,
        big_blk,
        torch.tensor([nb], dtype=torch.int32, device="cuda"),
        w,
        big_m,
        ALPHA,
        LIMIT,
        block_m=bm,
    )
    valid = rows >= 0
    assert big.shape == (big_m, 256) and torch.equal(
        big[-2 * bm :][valid], small[valid]
    )
