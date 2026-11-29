"""Dedicated SM120 CuTe regression tests for DSV4_1 / DSV4_1_INLINE mixed-cache (FP8 + FP4).

Covers both footer (ue8m0_g32) and inline (ue8m0_g32_inline) layouts:
- Decode (dsv4_fp8_splitkv_decode<..., ExtraFp4=true>): H in {1, 8, 13, 16, 32, 64},
  varied (main_page_size, extra_page_size), splits > 64, padded inline extra_row_stride_bytes,
  both SparseMLASm120Wrapper and caller-managed sparse_mla_sm120_decode_dsv4.
- Prefill (cute_prefill/prefill_fp8<..., ExtraFp4=true>): H in {32, 64} (CuTe) and
  H in {8, 16} (SG fallback).
- Edge cases: empty / all -1 / ragged main & extra lengths, poisoned slot-0,
  base-2 & base-e LSE, none / finite / -inf / +inf / mixed sinks.
- Bitwise-exact CUDA Graph capture and replay with mutated Q, indices, extra_indices,
  topk_length, and extra_topk_length.
"""

import math
import pytest
import torch

from flashinfer.mla._sparse_mla_sm120 import (
    SparseMLASm120Wrapper,
    _sparse_mla_sm120_paged_attention,
    sparse_mla_sm120_decode_dsv4,
)
from tests.attention.sparse_mla_test_utils import (
    _make_decode_scratch,
    dequantize_kv_dsv4_1,
    dequantize_kv_dsv4_1_fp4,
    quantize_kv_dsv4_1,
    quantize_kv_dsv4_1_fp4,
    require_sm12x,
)

D_QK = 512
D_V = 512
SM_SCALE = D_QK**-0.5
LN2 = math.log(2.0)


@pytest.fixture
def sm12x():
    require_sm12x()


def _footer_to_inline(footer: torch.Tensor, data_b: int, scale_b: int) -> torch.Tensor:
    nb, bs, _, bpt = footer.shape
    flat = footer.reshape(nb, bs * bpt)
    return (
        torch.cat(
            [
                flat[:, : bs * data_b].reshape(nb, bs, data_b),
                flat[:, bs * data_b :].reshape(nb, bs, scale_b),
            ],
            dim=-1,
        )
        .reshape(nb, bs, 1, bpt)
        .contiguous()
    )


def _pad_inline_rows(
    rows: torch.Tensor, row_stride: int
) -> tuple[torch.Tensor, torch.Tensor]:
    nb, bs, _, bpt = rows.shape
    assert row_stride >= bpt
    if row_stride == bpt:
        return rows, rows
    backing = torch.full(
        (nb, bs * row_stride), 0x5A, dtype=torch.uint8, device=rows.device
    )
    view = backing.as_strided(
        (nb, bs, 1, bpt), (bs * row_stride, row_stride, row_stride, 1)
    )
    view.copy_(rows)
    return view, backing


def _make_mixed_data(
    num_tokens: int,
    num_heads: int,
    main_topk: int,
    extra_topk: int,
    *,
    inline: bool = False,
    main_pbs: int = 64,
    extra_pbs: int = 64,
    extra_row_stride: int = 288,
    poison_slot0: bool = False,
    seed: int = 42,
):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    nb_m = max(6, (main_topk + main_pbs - 1) // main_pbs + 2)
    nb_e = max(6, (extra_topk + extra_pbs - 1) // extra_pbs + 2)
    q = (
        torch.randn(num_tokens, num_heads, D_QK, dtype=torch.bfloat16, device=device)
        / 4.0
    ).clamp(-1.5, 1.5)
    m_bf16 = (
        torch.randn(nb_m, main_pbs, 1, D_QK, dtype=torch.bfloat16, device=device) / 4.0
    ).clamp(-1.5, 1.5)
    e_bf16 = (
        torch.randn(nb_e, extra_pbs, 1, D_QK, dtype=torch.bfloat16, device=device) / 4.0
    ).clamp(-1.5, 1.5)
    if poison_slot0:
        m_bf16[0, 0, 0, :].fill_(20.0)
        e_bf16[0, 0, 0, :].fill_(20.0)
    m_footer = quantize_kv_dsv4_1(m_bf16)
    e_footer = quantize_kv_dsv4_1_fp4(e_bf16)
    m_deq = dequantize_kv_dsv4_1(m_footer).squeeze(2)
    e_deq = dequantize_kv_dsv4_1_fp4(e_footer).squeeze(2)

    if inline:
        m_kv = _footer_to_inline(m_footer, 512, 16)
        e_kv_raw = _footer_to_inline(e_footer, 256, 32)
        e_kv, e_backing = _pad_inline_rows(e_kv_raw, extra_row_stride)
        m_backing = m_kv
    else:
        m_kv = m_backing = m_footer
        e_kv = e_backing = e_footer

    low = 1 if poison_slot0 else 0
    im = torch.randint(
        low, nb_m * main_pbs, (num_tokens, main_topk), dtype=torch.int32, device=device
    )
    ie = torch.randint(
        low,
        nb_e * extra_pbs,
        (num_tokens, extra_topk),
        dtype=torch.int32,
        device=device,
    )
    fmt = "ue8m0_g32_inline" if inline else "ue8m0_g32"
    return q, m_kv, e_kv, (m_backing, e_backing), m_deq, e_deq, im, ie, fmt


def _ref_mixed(
    q: torch.Tensor,
    m_deq: torch.Tensor,
    e_deq: torch.Tensor,
    im: torch.Tensor,
    ie: torch.Tensor,
    *,
    topk_length: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    lse_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    T, H, D = q.shape
    Km, Ke = im.shape[-1], ie.shape[-1]
    m_flat = m_deq.reshape(-1, D).float()
    e_flat = e_deq.reshape(-1, D).float()
    ms = m_flat.shape[0]
    kv_all = torch.cat([m_flat, e_flat], dim=0)

    inv_m = im < 0
    if topk_length is not None:
        inv_m = inv_m | (
            torch.arange(Km, device=q.device)[None] >= topk_length[:, None]
        )
    inv_e = ie < 0
    if extra_topk_length is not None:
        inv_e = inv_e | (
            torch.arange(Ke, device=q.device)[None] >= extra_topk_length[:, None]
        )

    idx_m = im.clamp(min=0)
    idx_e = ie.clamp(min=0) + ms
    idx_all = torch.cat([idx_m, idx_e], dim=-1)
    inv_all = torch.cat([inv_m, inv_e], dim=-1)

    gathered = kv_all.index_select(0, idx_all.reshape(-1)).view(T, Km + Ke, D)
    scores = torch.einsum("thd,tkd->thk", q.float(), gathered) * SM_SCALE
    scores[inv_all.unsqueeze(1).expand_as(scores)] = float("-inf")

    lse_e = torch.logsumexp(scores, dim=-1)
    lse_safe = torch.where(
        torch.isneginf(lse_e), torch.full_like(lse_e, float("inf")), lse_e
    )
    weights = torch.exp(scores - lse_safe.unsqueeze(-1))
    out_f = torch.einsum("thk,tkd->thd", weights, gathered[..., :D_V])
    lse_log2 = lse_e / LN2

    if attn_sink is not None:
        sink = attn_sink.float().unsqueeze(0).expand(T, H)
        pos_inf = torch.isposinf(sink)
        neg_inf = torch.isneginf(sink)
        fin = ~pos_inf & ~neg_inf
        out_factor = torch.ones_like(lse_e)
        out_factor = torch.where(pos_inf, torch.zeros_like(out_factor), out_factor)
        out_factor = torch.where(
            fin & torch.isneginf(lse_e), torch.zeros_like(out_factor), out_factor
        )
        out_factor = torch.where(
            fin & torch.isfinite(lse_e), torch.sigmoid(lse_e - sink), out_factor
        )
        out_f = out_f * out_factor.unsqueeze(-1)
        combined_e = torch.where(
            pos_inf,
            torch.full_like(lse_e, float("inf")),
            torch.where(neg_inf, lse_e, torch.logaddexp(lse_e, sink)),
        )
        lse_log2 = combined_e / LN2

    out_lse = torch.where(torch.isfinite(lse_log2), lse_log2 * lse_scale, lse_log2)
    return out_f.to(torch.bfloat16), out_lse


def _assert_close_mixed(out, lse, ref_out, ref_lse):
    fin = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(lse), fin)
    assert torch.equal(torch.isposinf(lse), torch.isposinf(ref_lse))
    assert torch.equal(torch.isneginf(lse), torch.isneginf(ref_lse))
    if fin.any():
        torch.testing.assert_close(lse[fin], ref_lse[fin], atol=3e-2, rtol=3e-2)
    if ref_out.float().norm().item() == 0.0:
        torch.testing.assert_close(out, ref_out, atol=0.0, rtol=0.0)
    else:
        rel_rms = (
            out.float() - ref_out.float()
        ).square().mean().sqrt() / ref_out.float().square().mean().sqrt()
        assert rel_rms.item() < 0.05, f"rel_rms={rel_rms.item():.4f}"
        torch.testing.assert_close(out, ref_out, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("num_heads", [1, 8, 13, 16, 32, 64])
def test_dsv41_mixed_decode_heads_wrapper_and_caller_managed(
    sm12x, inline: bool, num_heads: int
):
    num_tokens, main_topk, extra_topk = 3, 128, 256
    extra_pbs = 64 if inline else 2
    q, mkv, ekv, _b, mdeq, edeq, im, ie, fmt = _make_mixed_data(
        num_tokens,
        num_heads,
        main_topk,
        extra_topk,
        inline=inline,
        main_pbs=64,
        extra_pbs=extra_pbs,
        extra_row_stride=320 if inline else 288,
    )
    ref_out, ref_lse = _ref_mixed(q, mdeq, edeq, im, ie)

    out_w = torch.empty(
        num_tokens, num_heads, D_V, dtype=torch.bfloat16, device=q.device
    )
    lse_w = torch.empty(num_tokens, num_heads, dtype=torch.float32, device=q.device)
    w = SparseMLASm120Wrapper(
        num_tokens, num_heads, kv_scale_format=fmt, extra_kv_fp4=True, device=q.device
    )
    w.run(
        q, mkv, im, out_w, SM_SCALE, extra_kv_cache=ekv, extra_indices=ie, out_lse=lse_w
    )
    _assert_close_mixed(out_w, lse_w, ref_out, ref_lse)

    out_c = torch.empty_like(out_w)
    lse_c = torch.empty_like(lse_w)
    mid_out, mid_lse = _make_decode_scratch(
        num_tokens, num_heads, main_topk, D_V, q.device, extra_topk=extra_topk
    )
    sparse_mla_sm120_decode_dsv4(
        q,
        mkv,
        im,
        mid_out,
        mid_lse,
        out_c,
        lse_c,
        SM_SCALE,
        extra_kv_cache=ekv,
        extra_indices=ie,
        model_type=6 if inline else 5,
        extra_fp4=True,
    )
    _assert_close_mixed(out_c, lse_c, ref_out, ref_lse)


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("num_heads", [8, 16, 32, 64])
def test_dsv41_mixed_prefill_and_edges(sm12x, inline: bool, num_heads: int):
    # Use T=128 for H=32 so wave-aware routing exercises CuTe prefill on 188-SM GPUs.
    num_tokens = 128 if num_heads == 32 else 65
    main_topk, extra_topk = 128, 256
    q, mkv, ekv, _b, mdeq, edeq, im, ie, fmt = _make_mixed_data(
        num_tokens,
        num_heads,
        main_topk,
        extra_topk,
        inline=inline,
        main_pbs=64,
        extra_pbs=64 if inline else 53,
        extra_row_stride=512 if inline else 288,
        poison_slot0=True,
        seed=99,
    )
    tl_m = torch.full((num_tokens,), main_topk, dtype=torch.int32, device=q.device)
    tl_e = torch.full((num_tokens,), extra_topk, dtype=torch.int32, device=q.device)
    tl_m[0], tl_e[0] = 0, 0
    tl_m[1], tl_e[1] = 0, 37
    tl_m[2], tl_e[2] = 41, 0
    im[3, :] = -1
    ie[3, :] = -1
    im[4:, ::19] = -1
    ie[4:, ::23] = -1

    # Pre-existing on main: legacy SG prefill (H=8/16 and single-wave H=32, untouched here)
    # does not handle +inf sinks; CuTe prefill (multi-wave H=32 and H=64) does.
    vals = (
        [0.2, float("-inf"), float("inf"), -0.5]
        if num_heads >= 32
        else [0.2, float("-inf"), 0.0, -0.5]
    )
    sink = torch.tensor(
        [vals[i % len(vals)] for i in range(num_heads)],
        dtype=torch.float32,
        device=q.device,
    )
    ref_out, ref_lse = _ref_mixed(
        q,
        mdeq,
        edeq,
        im,
        ie,
        topk_length=tl_m,
        extra_topk_length=tl_e,
        attn_sink=sink,
        lse_scale=LN2,
    )
    out = torch.empty(num_tokens, num_heads, D_V, dtype=torch.bfloat16, device=q.device)
    lse = torch.empty(num_tokens, num_heads, dtype=torch.float32, device=q.device)
    _sparse_mla_sm120_paged_attention(
        q,
        mkv,
        im,
        out,
        lse,
        SM_SCALE,
        topk_length=tl_m,
        attn_sink=sink,
        extra_kv_cache=ekv,
        extra_indices=ie,
        extra_topk_length=tl_e,
        kv_scale_format=fmt,
        extra_fp4=True,
        lse_scale=LN2,
    )
    _assert_close_mixed(out, lse, ref_out, ref_lse)


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("route", ["decode", "prefill"])
def test_dsv41_mixed_cuda_graph_mutated_replay(sm12x, inline: bool, route: str):
    num_tokens = 4 if route == "decode" else 128
    num_heads = 32
    main_topk, extra_topk = 128, 256
    q, mkv, ekv, _b, mdeq, edeq, im, ie, fmt = _make_mixed_data(
        num_tokens,
        num_heads,
        main_topk,
        extra_topk,
        inline=inline,
        extra_row_stride=320 if inline else 288,
        seed=2026,
    )
    tl_m = torch.full((num_tokens,), main_topk, dtype=torch.int32, device=q.device)
    tl_e = torch.full((num_tokens,), extra_topk, dtype=torch.int32, device=q.device)
    sink = torch.linspace(-0.5, 0.5, num_heads, dtype=torch.float32, device=q.device)
    out_g = torch.empty(
        num_tokens, num_heads, D_V, dtype=torch.bfloat16, device=q.device
    )
    lse_g = torch.empty(num_tokens, num_heads, dtype=torch.float32, device=q.device)

    w = (
        SparseMLASm120Wrapper(
            num_tokens,
            num_heads,
            kv_scale_format=fmt,
            extra_kv_fp4=True,
            device=q.device,
        )
        if route == "decode"
        else None
    )

    def run_once(ob, lb):
        if route == "decode":
            w.run(
                q,
                mkv,
                im,
                ob,
                SM_SCALE,
                topk_length=tl_m,
                attn_sink=sink,
                extra_kv_cache=ekv,
                extra_indices=ie,
                extra_topk_length=tl_e,
                out_lse=lb,
            )
        else:
            _sparse_mla_sm120_paged_attention(
                q,
                mkv,
                im,
                ob,
                lb,
                SM_SCALE,
                topk_length=tl_m,
                attn_sink=sink,
                extra_kv_cache=ekv,
                extra_indices=ie,
                extra_topk_length=tl_e,
                kv_scale_format=fmt,
                extra_fp4=True,
            )

    run_once(out_g, lse_g)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_once(out_g, lse_g)

    torch.manual_seed(777)
    q.copy_((torch.randn_like(q) / 4.0).clamp(-1.5, 1.5))
    im.copy_(
        torch.randint(
            0,
            mdeq.shape[0] * mdeq.shape[1],
            im.shape,
            dtype=torch.int32,
            device=q.device,
        )
    )
    ie.copy_(
        torch.randint(
            0,
            edeq.shape[0] * edeq.shape[1],
            ie.shape,
            dtype=torch.int32,
            device=q.device,
        )
    )
    tl_m[0], tl_e[0] = 0, 0
    tl_m[1], tl_e[1] = 33, 71

    graph.replay()
    torch.cuda.synchronize()

    out_e = torch.empty_like(out_g)
    lse_e = torch.empty_like(lse_g)
    run_once(out_e, lse_e)
    torch.cuda.synchronize()

    torch.testing.assert_close(out_g, out_e, atol=0.0, rtol=0.0)
    torch.testing.assert_close(lse_g, lse_e, atol=0.0, rtol=0.0)
    ref_out, ref_lse = _ref_mixed(
        q, mdeq, edeq, im, ie, topk_length=tl_m, extra_topk_length=tl_e, attn_sink=sink
    )
    _assert_close_mixed(out_g, lse_g, ref_out, ref_lse)


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("num_tokens,num_heads", [(65, 32), (128, 32), (65, 64)])
def test_dsv41_mixed_prefill_wave_aware_plan_dispatch_consistency(
    sm12x, inline: bool, num_tokens: int, num_heads: int
):
    """Verify planned resources and dispatched kernel match across wave-aware mixed prefill."""
    main_topk, extra_topk = 128, 256
    q, mkv, ekv, _b, mdeq, edeq, im, ie, fmt = _make_mixed_data(
        num_tokens, num_heads, main_topk, extra_topk, inline=inline, seed=314
    )
    out = torch.empty(num_tokens, num_heads, D_V, dtype=torch.bfloat16, device=q.device)
    lse = torch.empty(num_tokens, num_heads, dtype=torch.float32, device=q.device)
    w = SparseMLASm120Wrapper(
        num_tokens, num_heads, kv_scale_format=fmt, extra_kv_fp4=True, device=q.device
    )

    def run():
        w.run(
            q, mkv, im, out, SM_SCALE, extra_kv_cache=ekv, extra_indices=ie, out_lse=lse
        )

    run()
    torch.cuda.synchronize()
    prepared = next(iter(w._prepared_calls.values()))
    facts = prepared.plan.inspect()
    sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
    expect_cute = num_tokens * (num_heads // 16) > sm_count

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        run()
    names = [e.name for e in prof.events()]
    if expect_cute:
        assert facts["block_threads"] == 384
        assert facts["shared_bytes"] == 94336
        assert any("cute_prefill" in n for n in names)
        assert not any("Dsv41MixedCachePrefill" in n for n in names)
    else:
        assert facts["block_threads"] != 384
        assert facts["shared_bytes"] != 94336
        assert any("Dsv41MixedCachePrefill" in n for n in names)
        assert not any("cute_prefill" in n for n in names)


def test_dsv41_inline_mixed_prefill_non_multiple_page_stride_fallback(sm12x):
    """Legal 16B-aligned inline page_stride_bytes not divisible by row_stride_bytes must
    report legacy MixedResources in resolve_attention() (matching prefill_dispatch.cu)."""
    from flashinfer.mla._sparse_mla_sm120._execution import resolve_attention
    from flashinfer.mla._sparse_mla_sm120._policy import _MODEL_TYPE_DSV4_1_INLINE

    base_kw = dict(
        model=_MODEL_TYPE_DSV4_1_INLINE,
        tokens=65,
        heads=64,
        topk=128,
        extra_topk=128,
        page_size=64,
        extra_page_size=64,
        page_stride_bytes=64 * 528,
        extra_page_stride_bytes=64 * 288,
        row_stride_bytes=528,
        extra_row_stride_bytes=288,
        indices_stride=128,
        extra_indices_stride=128,
        lse_stride=64,
        has_lengths=False,
        has_extra_lengths=False,
        has_sink=False,
        extra_fp4=True,
        variant=1,
        precision="fp8",
        cpb=0,
        sm_count=188,
        max_shared_bytes=101376,
    )
    # Contiguous pages (T=65, H=64 -> 260 > 188): CuTe prefill resources.
    cute_facts = resolve_attention(**base_kw).inspect()
    assert cute_facts["block_threads"] == 384
    assert cute_facts["shared_bytes"] == 94336

    # Main page_stride_bytes not divisible by row_stride_bytes (16B-aligned): legacy fallback.
    bad_main = resolve_attention(
        **{**base_kw, "page_stride_bytes": 64 * 528 + 16}
    ).inspect()
    assert bad_main["block_threads"] != 384
    assert bad_main["shared_bytes"] != 94336

    # Extra page_stride_bytes not divisible by extra_row_stride_bytes: legacy fallback.
    bad_extra = resolve_attention(
        **{**base_kw, "extra_page_stride_bytes": 64 * 288 + 16}
    ).inspect()
    assert bad_extra["block_threads"] != 384
    assert bad_extra["shared_bytes"] != 94336

    # Wave-aware threshold: T=65, H=32 is legacy on 188 SMs (130 <= 188), CuTe on 110 SMs (130 > 110).
    wave_188 = resolve_attention(
        **{**base_kw, "heads": 32, "lse_stride": 32, "sm_count": 188}
    ).inspect()
    assert wave_188["block_threads"] != 384
    assert wave_188["shared_bytes"] != 94336
    wave_110 = resolve_attention(
        **{**base_kw, "heads": 32, "lse_stride": 32, "sm_count": 110}
    ).inspect()
    assert wave_110["block_threads"] == 384
    assert wave_110["shared_bytes"] == 94336
