# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the SM90 (Hopper) CuTe DSL expert kernels of the multi-head latent MoE.

Routing comes from the PyTorch reference router and the plan from the CuTe DSL ``plan_fast`` (the op's), so these tests depend
on no other backend. Checked: slot rows ``y`` against the reference ``accurate`` numerics (bf16 slots), K2 against a
torch fp32 down projection of the same h, the op (fixed-order combine) against the fp64 oracle, bitwise between the fused
kernel and the two-kernel path, bitwise run-to-run and across grid sizes, and that every used row is written (NaN-filled
output buffers). Expert paths: ``fused`` (h on chip), ``k1k2`` (h through HBM) and ``k1k2_c2`` (with 2-CTA weight multicast).
"""

import pytest
import torch

from flashinfer.fused_moe.multi_head_latent_moe import _combine_cute, _plan_cute, _sm90

from . import multi_head_latent_moe_reference as ref

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="needs an SM90 (Hopper) GPU",
)

SCALE = 4.9
SHAPES = [
    dict(
        heads=2, tokens=300, dim=256, inter=1280, experts=32, top_k=6, bias_scale=0.01
    ),  # preview expert dims
    dict(
        heads=1, tokens=130, dim=128, inter=256, experts=200, top_k=8, bias_scale=0.01
    ),  # non power-of-two experts
    dict(heads=2, tokens=96, dim=64, inter=128, experts=8, top_k=2, bias_scale=0.01),
    dict(
        heads=3, tokens=512, dim=256, inter=512, experts=16, top_k=4, bias_scale=3.0
    ),  # skewed routing
    dict(
        heads=1, tokens=64, dim=512, inter=256, experts=4, top_k=2, bias_scale=0.01
    ),  # flagship-like head dim
    dict(
        heads=1, tokens=20, dim=64, inter=128, experts=3, top_k=2, bias_scale=0.01
    ),  # odd block count (idle cluster CTA)
    dict(
        heads=1, tokens=129, dim=512, inter=3072, experts=8, top_k=8, bias_scale=0.01
    ),  # flagship candidate dims
    dict(
        heads=2, tokens=257, dim=256, inter=128, experts=64, top_k=6, bias_scale=0.01
    ),  # narrow I
]
PATHS = {
    "fused": dict(fused=True, h_vec=2),
    "k1k2": dict(fused=False, h_vec=4),
    "k1k2_c2": dict(fused=False, h_vec=4, cluster_up=2, cluster_down=2),
}
SLOT = torch.bfloat16  # slot rows are bf16 (the op's only slot dtype)


def _ids(s):
    return f"H{s['heads']}T{s['tokens']}D{s['dim']}I{s['inter']}E{s['experts']}K{s['top_k']}b{s['bias_scale']}"


def _problem(shape, seed=0):
    heads, tokens, dim, inter, experts = (
        shape[k] for k in ("heads", "tokens", "dim", "inter", "experts")
    )
    return ref.make_problem_on(
        "cuda",
        heads,
        tokens,
        dim,
        inter,
        experts,
        seed=seed,
        bias_scale=shape["bias_scale"],
    )


def _skip_unsupported(shape, path):
    if not _sm90.supports_sm90(
        shape["dim"], shape["inter"], shape["experts"], torch.device("cuda")
    ):
        pytest.skip("shape not supported by the SM90 kernels")
    if path == "fused" and not _sm90.supports_fused(shape["dim"], shape["inter"]):
        pytest.skip("shape not supported by the fused kernel")


def _routing(x, gate, bias, top_k):
    """Reference fp32 router + the op's CuTe plan_fast. plan_fast orders rows inside an expert segment by atomics: compare y
    only between runs on the same plan (the op output does not depend on that order)."""
    probs, idx = ref.route(x, gate, bias, top_k, SCALE)
    idx_r, probs_r = ref.token_major(idx, probs)
    return (
        idx_r,
        probs_r,
        _plan_cute.plan_fast(idx_r, x.shape[1], gate.shape[1], _sm90.SM90_BLOCK_M),
    )


def _run_sm90(x, w_gate, w_up, w_down, routing, path):
    """SM90 expert kernels + the CuTe combine on a given routing; returns (out [T, H, D], y)."""
    tokens, heads, dim = x.shape
    opts = PATHS[path]
    _, probs, (pos, blk_e, m_max, nvb, src) = routing
    w13, w2 = _sm90.prepare_sm90_weights(w_gate, w_up, w_down, h_vec=opts["h_vec"])
    x_rows = x.reshape(tokens * heads, dim).contiguous()
    y = _sm90.run_experts_sm90(x_rows, src, blk_e, nvb, w13, w2, m_max, **opts)
    out = torch.empty((tokens * heads, dim), dtype=torch.bfloat16, device=x.device)
    _combine_cute.combine(y, pos, probs, out)
    return out.view(tokens, heads, dim), y


@pytest.mark.parametrize("path", list(PATHS))
@pytest.mark.parametrize("shape", SHAPES, ids=_ids)
def test_slot_rows_match_reference(shape, path):
    """Same plan: SM90 y vs the reference ``accurate`` MLP of every used row, rel-L2 < 1e-3 (h can differ in the last bit
    where the accumulation order rounds differently)."""
    _skip_unsupported(shape, path)
    x, gate, bias, w_gate, w_up, w_down = _problem(shape)
    routing = _routing(x, gate, bias, shape["top_k"])
    pos, blk_e, m_max, nvb, src = routing[2]
    _, y = _run_sm90(x, w_gate, w_up, w_down, routing, path)
    used = src >= 0
    assert y.dtype == SLOT
    assert int(used.sum()) == pos.numel() and int(nvb.item()) * 128 <= m_max
    assert torch.equal(
        src[pos.long()].long(),
        torch.arange(pos.numel(), device="cuda") // shape["top_k"],
    )
    x_rows = x.reshape(-1, x.shape[-1]).contiguous()
    y_ref = ref.slot_rows_accurate(x_rows, src, blk_e, 128, w_gate, w_up, w_down)
    assert torch.isfinite(y[used].float()).all()
    y_ref = (
        y_ref.bfloat16().float()
    )  # the same single rounding of the fp32 accumulators
    err = ref.rel_rms(y[used].float(), y_ref[used])
    assert err < 1e-3, err


@pytest.mark.parametrize("shape", SHAPES, ids=_ids)
def test_down_matches_torch(shape):
    """K2 on K1's h == a torch fp32 down projection of the same h, both rounded once to bf16 (rel-L2 < 1e-3): checks the
    W_down row order and the 16-byte epilogue."""
    _skip_unsupported(shape, "k1k2")
    x, gate, bias, w_gate, w_up, w_down = _problem(shape)
    _, blk_e, m_max, nvb, src = _routing(x, gate, bias, shape["top_k"])[2]
    w13, w2 = _sm90.prepare_sm90_weights(w_gate, w_up, w_down, h_vec=4)
    h = _sm90.run_up_sm90(
        x.reshape(-1, x.shape[-1]).contiguous(), src, blk_e, nvb, w13, m_max, h_vec=4
    )
    used = (src >= 0).nonzero().squeeze(1)
    grp = blk_e.long()[used // 128]
    y_ref = torch.empty(used.numel(), shape["dim"], device="cuda")
    with ref.full_fp32_matmul():
        for g in grp.unique().tolist():
            sel = grp == g
            y_ref[sel] = h[used[sel]].float() @ w_down[g].float()
    y = _sm90.run_down_sm90(h, blk_e, nvb, w2, m_max)
    assert ref.rel_rms(y[used].float(), y_ref.bfloat16().float()) < 1e-3


@pytest.mark.parametrize("shape", SHAPES, ids=_ids)
def test_fused_matches_two_kernel_path_bitwise(shape):
    """The fused kernel keeps h on chip with the same bf16 rounding and k16 order as K1 + K2: identical y (also with 2-CTA
    multicast K1 / K2)."""
    _skip_unsupported(shape, "fused")
    x, gate, bias, w_gate, w_up, w_down = _problem(shape)
    routing = _routing(x, gate, bias, shape["top_k"])
    out_f, y_f = _run_sm90(x, w_gate, w_up, w_down, routing, "fused")
    used = routing[2][4] >= 0
    for path in ("k1k2", "k1k2_c2"):
        out_k, y_k = _run_sm90(x, w_gate, w_up, w_down, routing, path)
        assert torch.equal(y_f[used], y_k[used]), path
        assert torch.equal(out_f, out_k), path


@pytest.mark.parametrize("path", list(PATHS))
@pytest.mark.parametrize("shape", SHAPES, ids=_ids)
def test_matches_reference(shape, path):
    """Full op vs the fp64 oracle on the same routing: within 1.5x of the reference
    ``accurate`` numerics."""
    _skip_unsupported(shape, path)
    x, gate, bias, w_gate, w_up, w_down = _problem(shape)
    tokens, heads = x.shape[:2]
    routing = _routing(x, gate, bias, shape["top_k"])
    idx_h, probs_h = (
        ref.head_major(routing[0], tokens, heads),
        ref.head_major(routing[1], tokens, heads),
    )
    out, _ = _run_sm90(x, w_gate, w_up, w_down, routing, path)
    oracle = ref.experts_forward(
        x, idx_h, probs_h.double(), w_gate, w_up, w_down, "oracle"
    )
    accurate = ref.experts_forward(x, idx_h, probs_h, w_gate, w_up, w_down, "accurate")
    err_kernel, err_accurate = ref.rel_rms(out, oracle), ref.rel_rms(accurate, oracle)
    assert err_kernel <= 1.5 * err_accurate + 1e-6, (err_kernel, err_accurate)


@pytest.mark.parametrize("path", list(PATHS))
def test_deterministic(path):
    """Same plan: y bitwise across runs. Independent plans (plan_fast's row order inside a segment may differ) and the sorted
    plan: out bitwise."""
    shape = SHAPES[3]
    x, gate, bias, w_gate, w_up, w_down = _problem(shape)
    routing = _routing(x, gate, bias, shape["top_k"])
    out1, y1 = _run_sm90(x, w_gate, w_up, w_down, routing, path)
    out2, y2 = _run_sm90(x, w_gate, w_up, w_down, routing, path)
    used = routing[2][4] >= 0
    assert torch.equal(y1[used], y2[used])
    assert torch.equal(out1, out2)
    out3, _ = _run_sm90(
        x, w_gate, w_up, w_down, _routing(x, gate, bias, shape["top_k"]), path
    )
    assert torch.equal(out1, out3)
    idx_r, probs_r = routing[:2]
    sorted_plan = ref.sorted_plan(idx_r, x.shape[1], gate.shape[1], 128)[0]
    out4, _ = _run_sm90(x, w_gate, w_up, w_down, (idx_r, probs_r, sorted_plan), path)
    assert torch.equal(out1, out4)


@pytest.mark.parametrize("num_ctas", [1, 7, 33, 300])
@pytest.mark.parametrize("shape", [SHAPES[0], SHAPES[4]], ids=_ids)
def test_grid_size_invariant(shape, num_ctas):
    """Every output element comes from one CTA with a fixed K order: y does not depend on the persistent grid size."""
    x, gate, bias, w_gate, w_up, w_down = _problem(shape)
    routing = _routing(x, gate, bias, shape["top_k"])
    pos, blk_e, m_max, nvb, src = routing[2]
    _, y_ref = _run_sm90(x, w_gate, w_up, w_down, routing, "k1k2")
    w13_2, w2 = _sm90.prepare_sm90_weights(w_gate, w_up, w_down, h_vec=2)
    w13_4, _ = _sm90.prepare_sm90_weights(w_gate, w_up, w_down, h_vec=4)
    x_rows = x.reshape(-1, x.shape[-1]).contiguous()
    used = src >= 0
    if _sm90.supports_fused(shape["dim"], shape["inter"]):
        y = _sm90.run_fused_sm90(
            x_rows,
            src,
            blk_e,
            nvb,
            w13_2,
            w2,
            m_max,
            num_ctas=num_ctas,
        )
        assert torch.equal(y[used], y_ref[used])
    h = _sm90.run_up_sm90(
        x_rows, src, blk_e, nvb, w13_4, m_max, h_vec=4, num_ctas=num_ctas
    )
    y2 = _sm90.run_down_sm90(h, blk_e, nvb, w2, m_max, num_ctas=num_ctas)
    assert torch.equal(y2[used], y_ref[used])


@pytest.mark.parametrize(
    "shape", [SHAPES[0], SHAPES[1], SHAPES[4], SHAPES[5]], ids=_ids
)
def test_nan_filled_buffers(shape):
    """With h and y pre-filled with NaN (``out=``), every used row is written (finite) and equals the clean run."""
    _skip_unsupported(shape, "k1k2")
    x, gate, bias, w_gate, w_up, w_down = _problem(shape, seed=5)
    routing = _routing(x, gate, bias, shape["top_k"])
    pos, blk_e, m_max, nvb, src = routing[2]
    _, y_clean = _run_sm90(x, w_gate, w_up, w_down, routing, "k1k2")
    used = src >= 0
    x_rows = x.reshape(-1, x.shape[-1]).contiguous()
    dim, inter = shape["dim"], shape["inter"]
    w13_4, w2 = _sm90.prepare_sm90_weights(w_gate, w_up, w_down, h_vec=4)
    h = torch.full((m_max, inter), float("nan"), dtype=torch.bfloat16, device="cuda")
    y = torch.full((m_max, dim), float("nan"), dtype=SLOT, device="cuda")
    _sm90.run_up_sm90(x_rows, src, blk_e, nvb, w13_4, m_max, h_vec=4, out=h)
    _sm90.run_down_sm90(h, blk_e, nvb, w2, m_max, out=y)
    assert torch.isfinite(y[used].float()).all() and torch.equal(y[used], y_clean[used])
    if _sm90.supports_fused(dim, inter):
        w13_2, _ = _sm90.prepare_sm90_weights(w_gate, w_up, w_down, h_vec=2)
        y = torch.full((m_max, dim), float("nan"), dtype=SLOT, device="cuda")
        _sm90.run_fused_sm90(x_rows, src, blk_e, nvb, w13_2, w2, m_max, out=y)
        assert torch.isfinite(y[used].float()).all() and torch.equal(
            y[used], y_clean[used]
        )


def test_gather_matches_permuted_tma_path():
    """K1 with the in-kernel src gather == K1 on a torch-permuted A buffer loaded by TMA (bitwise), for both h orders."""
    shape = SHAPES[0]
    x, gate, bias, w_gate, w_up, w_down = _problem(shape)
    _, blk_e, m_max, nvb, src = _routing(x, gate, bias, shape["top_k"])[2]
    x_rows = x.reshape(-1, x.shape[-1]).contiguous()
    used = src >= 0
    hs = []
    for h_vec in (2, 4):
        w13, _ = _sm90.prepare_sm90_weights(w_gate, w_up, w_down, h_vec=h_vec)
        h_gather = _sm90.run_up_sm90(
            x_rows, src, blk_e, nvb, w13, m_max, h_vec=h_vec, gather_a=True
        )
        h_tma = _sm90.run_up_sm90(
            _sm90.gather_rows(x_rows, src),
            src,
            blk_e,
            nvb,
            w13,
            m_max,
            h_vec=h_vec,
            gather_a=False,
        )
        assert torch.equal(h_gather[used], h_tma[used])
        hs.append(h_gather[used])
    assert torch.equal(
        hs[0], hs[1]
    )  # the W13 column order changes only how h leaves the registers


def test_weight_orders_are_permutations():
    for inter in (128, 1280, 3072):
        for h_vec in (2, 4):
            unit, is_up = _sm90.sm90_w13_column_order(inter, h_vec)
            key = unit * 2 + is_up
            assert torch.equal(torch.sort(key).values, torch.arange(2 * inter))
    for dim in (64, 128, 256, 512):
        assert torch.equal(
            torch.sort(_sm90.sm90_w2_row_order(dim)).values, torch.arange(dim)
        )


@pytest.mark.parametrize("shape", SHAPES, ids=_ids)
def test_default_weight_order_and_path(shape):
    """prepare_sm90_weights / run_experts_sm90 defaults agree (default_h_vec): the fused kernel where it applies, else
    K1 + K2 with 8-byte h stores; y equals the explicit path's bit for bit."""
    _skip_unsupported(shape, "k1k2")
    x, gate, bias, w_gate, w_up, w_down = _problem(shape)
    routing = _routing(x, gate, bias, shape["top_k"])
    pos, blk_e, m_max, nvb, src = routing[2]
    w13, w2 = _sm90.prepare_sm90_weights(w_gate, w_up, w_down)
    y = _sm90.run_experts_sm90(
        x.reshape(-1, x.shape[-1]).contiguous(),
        src,
        blk_e,
        nvb,
        w13,
        w2,
        m_max,
    )
    path = "fused" if _sm90.supports_fused(shape["dim"], shape["inter"]) else "k1k2"
    assert _sm90.default_h_vec(shape["dim"], shape["inter"]) == PATHS[path]["h_vec"]
    _, y_ref = _run_sm90(x, w_gate, w_up, w_down, routing, path)
    used = src >= 0
    assert torch.equal(y[used], y_ref[used])


@pytest.mark.parametrize("path", list(PATHS))
def test_offsets_beyond_32bit(path):
    """Element offsets above 2**31 in x (row gather), h (K1 / K2) and y, as at flagship scale (H=3 T=680000: 12.2M slot
    rows, y 3.1e9 elements): the last two blocks of a (2**23 + 256)-row plan gather rows past element 2**31 of a large x and
    must equal the same rows computed by a two-block plan on a small x."""
    need = (12 if path == "fused" else 36) << 30  # x 4.3 GB, y 4.3 GB (+ h 21.5 GB)
    if torch.cuda.mem_get_info()[0] < need:
        pytest.skip(f"needs {need >> 30} GB of free GPU memory")
    shape = SHAPES[0]
    bm = _sm90.SM90_BLOCK_M
    x, gate, bias, w_gate, w_up, w_down = _problem(shape, seed=13)
    blk_e, src = _routing(x, gate, bias, shape["top_k"])[2][1::3]
    opts = PATHS[path]
    w13, w2 = _sm90.prepare_sm90_weights(w_gate, w_up, w_down, h_vec=opts["h_vec"])
    x_rows = x.reshape(-1, x.shape[-1]).contiguous()
    rows = src[: 2 * bm].clone()  # first two blocks of the small plan
    small = _sm90.run_experts_sm90(
        x_rows,
        rows,
        blk_e[:2].contiguous(),
        torch.tensor([2], dtype=torch.int32, device="cuda"),
        w13,
        w2,
        2 * bm,
        **opts,
    )
    shift = 1 << 23  # x rows past 2**31 / 256 elements
    x_big = torch.zeros(
        (shift + x_rows.shape[0], x_rows.shape[1]), dtype=x.dtype, device="cuda"
    )
    x_big[shift:] = x_rows
    big_m = shift + 2 * bm  # y: (2**23 + 256) * 256 > 2**31 elements; h: * 1280
    nb = big_m // bm
    big_src = torch.full((big_m,), -1, dtype=torch.int32, device="cuda")
    big_src[-2 * bm :] = torch.where(rows >= 0, rows + shift, rows)
    big_blk = torch.full((nb,), int(blk_e[0]), dtype=torch.int32, device="cuda")
    big_blk[-2:] = blk_e[:2]
    big = _sm90.run_experts_sm90(
        x_big,
        big_src,
        big_blk,
        torch.tensor([nb], dtype=torch.int32, device="cuda"),
        w13,
        w2,
        big_m,
        **opts,
    )
    valid = rows >= 0
    assert big.shape == (big_m, shape["dim"])
    assert torch.equal(big[-2 * bm :][valid], small[valid])
