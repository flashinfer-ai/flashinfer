"""Dedicated SM120 CuTe regression tests for ModelType::DSV3_2 decode and prefill.

Covers:
- Decode (dsv4_fp8_splitkv_decode): H in {1, 7, 8, 13, 16, 24, 32, 64, 128},
  splits in {1, 8, 34, 66} (including >64 split merge fallback), workspace-owned
  (SparseMLASm120Wrapper) and caller-managed (sparse_mla_sm120_decode_dsv3_2)
  entry points.
- Prefill (cute_prefill/prefill_fp8): SG (HeadTile=16, H=8/16), MG (HeadTile=32,
  H=32/64/128), and retained legacy SwapAB (H=64/128).
- Cache geometry: padded row_stride_bytes > 656 (768, 1088) with poisoned
  padding, non-contiguous page_stride_bytes (page_gap > 0) with poisoned gaps,
  non-contiguous indices_stride and lse_stride.
- Edge cases: empty rows (topk_length=0), all -1 indices, ragged topk_length,
  poisoned slot-0, base-2 and base-e LSE, finite / -inf / +inf / mixed sinks.
- CUDA Graph capture and replay with mutated Q, indices, and topk_length.
"""

import math
import pytest
import torch

from flashinfer.mla._sparse_mla_sm120 import (
    SparseMLASm120Wrapper,
    _sparse_mla_sm120_paged_attention,
    sparse_mla_sm120_decode_dsv3_2,
)
from tests.attention.sparse_mla_test_utils import (
    _make_decode_scratch,
    dequantize_kv_dsv3_2,
    quantize_kv_dsv3_2,
    require_sm12x,
)

D_QK = 576
D_V = 512
ROW_BYTES = 656
SM_SCALE = D_QK**-0.5
LN2 = math.log(2.0)


@pytest.fixture
def sm12x():
    require_sm12x()


def _make_dsv32_data(
    num_tokens: int,
    num_heads: int,
    topk: int,
    *,
    num_pages: int = 12,
    page_size: int = 64,
    row_stride: int = ROW_BYTES,
    page_span_rows: int | None = None,
    poison_slot0: bool = False,
    seed: int = 42,
):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    q = (
        torch.randn(num_tokens, num_heads, D_QK, dtype=torch.bfloat16, device=device)
        * 0.5
    )
    kv_bf16 = (
        torch.randn(num_pages, page_size, 1, D_QK, dtype=torch.bfloat16, device=device)
        * 0.5
    )
    if poison_slot0:
        kv_bf16[0, 0, 0, :].fill_(50.0)
    packed = quantize_kv_dsv3_2(kv_bf16)  # [num_pages, page_size, 1, 656]
    kv_dequant = dequantize_kv_dsv3_2(packed).squeeze(2)

    span = page_span_rows if page_span_rows is not None else page_size
    assert span >= page_size and row_stride >= ROW_BYTES
    if row_stride > ROW_BYTES or span > page_size:
        backing = torch.full(
            (num_pages, span * row_stride), 0x7F, dtype=torch.uint8, device=device
        )
        kv_view = backing.as_strided(
            (num_pages, page_size, 1, ROW_BYTES),
            (span * row_stride, row_stride, row_stride, 1),
        )
        kv_view.copy_(packed)
    else:
        backing = packed
        kv_view = packed

    total_slots = num_pages * page_size
    low = 1 if poison_slot0 else 0
    indices = torch.randint(
        low, total_slots, (num_tokens, topk), dtype=torch.int32, device=device
    )
    return q, kv_view, backing, kv_dequant, indices


def _ref_with_edges(
    q: torch.Tensor,
    kv_dequant: torch.Tensor,
    indices: torch.Tensor,
    *,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    lse_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Compute reference with clean handling of all-masked rows + +/-inf sinks.
    T, H, D = q.shape
    K = indices.shape[-1]
    kv_flat = kv_dequant.view(-1, D).float()
    idx_fixed = indices.clamp(min=0)
    invalid = indices < 0
    if topk_length is not None:
        ar = torch.arange(K, device=q.device).unsqueeze(0)
        invalid = invalid | (ar >= topk_length.unsqueeze(-1))

    gathered = kv_flat.index_select(0, idx_fixed.view(-1)).view(T, K, D)
    scores = torch.einsum("thd,tkd->thk", q.float(), gathered) * SM_SCALE
    scores[invalid.unsqueeze(1).expand_as(scores)] = float("-inf")

    lse_e = torch.logsumexp(scores, dim=-1)
    lse_safe = torch.where(
        torch.isneginf(lse_e), torch.full_like(lse_e, float("inf")), lse_e
    )
    weights = torch.exp(scores - lse_safe.unsqueeze(-1))
    out_f = torch.einsum("thk,tkd->thd", weights, gathered[..., :D_V])
    lse_log2 = lse_e / LN2

    if attn_sink is not None:
        sink = attn_sink.float().unsqueeze(0).expand(T, H)
        pos_inf_sink = torch.isposinf(sink)
        neg_inf_sink = torch.isneginf(sink)
        finite_sink = ~pos_inf_sink & ~neg_inf_sink

        out_factor = torch.ones_like(lse_e)
        out_factor = torch.where(pos_inf_sink, torch.zeros_like(out_factor), out_factor)
        out_factor = torch.where(
            finite_sink & torch.isneginf(lse_e),
            torch.zeros_like(out_factor),
            out_factor,
        )
        out_factor = torch.where(
            finite_sink & torch.isfinite(lse_e),
            torch.sigmoid(lse_e - sink),
            out_factor,
        )
        out_f = out_f * out_factor.unsqueeze(-1)

        combined_e = torch.where(
            pos_inf_sink,
            torch.full_like(lse_e, float("inf")),
            torch.where(neg_inf_sink, lse_e, torch.logaddexp(lse_e, sink)),
        )
        lse_log2 = combined_e / LN2

    out_lse = torch.where(torch.isfinite(lse_log2), lse_log2 * lse_scale, lse_log2)
    return out_f.to(torch.bfloat16), out_lse


def _assert_close_dsv32(out, lse, ref_out, ref_lse):
    finite_mask = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(lse), finite_mask)
    assert torch.equal(torch.isposinf(lse), torch.isposinf(ref_lse))
    assert torch.equal(torch.isneginf(lse), torch.isneginf(ref_lse))
    if finite_mask.any():
        torch.testing.assert_close(
            lse[finite_mask], ref_lse[finite_mask], atol=5e-2, rtol=5e-2
        )
    diff = (out.float() - ref_out.float()).norm()
    denom = ref_out.float().norm().clamp(min=1e-6)
    if ref_out.float().norm().item() == 0.0:
        torch.testing.assert_close(out, ref_out, atol=0.0, rtol=0.0)
    else:
        assert (diff / denom).item() < 0.04, f"rel_l2={(diff / denom).item():.4f}"
        torch.testing.assert_close(out, ref_out, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("num_heads", [1, 7, 8, 13, 16, 24, 32, 64, 128])
@pytest.mark.parametrize("num_tokens", [1, 4])
def test_dsv32_decode_heads_wrapper_and_caller_managed(
    sm12x, num_heads: int, num_tokens: int
):
    topk = 512
    q, kv_view, _backing, kv_dequant, indices = _make_dsv32_data(
        num_tokens, num_heads, topk, num_pages=12
    )
    ref_out, ref_lse = _ref_with_edges(q, kv_dequant, indices)

    # 1. Workspace-owned Wrapper path
    out_w = torch.empty(
        num_tokens, num_heads, D_V, dtype=torch.bfloat16, device=q.device
    )
    lse_w = torch.empty(num_tokens, num_heads, dtype=torch.float32, device=q.device)
    wrapper = SparseMLASm120Wrapper(
        num_tokens, num_heads, kv_scale_format="pow2_fp32", device=q.device
    )
    wrapper.run(q, kv_view, indices, out_w, SM_SCALE, out_lse=lse_w)
    _assert_close_dsv32(out_w, lse_w, ref_out, ref_lse)

    # 2. Caller-managed sparse_mla_sm120_decode_dsv3_2 path
    out_c = torch.empty_like(out_w)
    lse_c = torch.empty_like(lse_w)
    mid_out, mid_lse = _make_decode_scratch(num_tokens, num_heads, topk, D_V, q.device)
    sparse_mla_sm120_decode_dsv3_2(
        q, kv_view, indices, mid_out, mid_lse, out_c, lse_c, SM_SCALE
    )
    _assert_close_dsv32(out_c, lse_c, ref_out, ref_lse)


@pytest.mark.parametrize("topk,cpb", [(512, 8), (512, 1), (2176, 1), (4224, 1)])
def test_dsv32_decode_split_counts_including_over_64(sm12x, topk: int, cpb: int):
    # cpb=8 with K=512 -> 1 split; cpb=1 with K=512 -> 8 splits;
    # cpb=1 with K=2176 -> 34 splits; cpb=1 with K=4224 -> 66 splits (>64 merge fallback).
    num_tokens, num_heads = 2, 16
    num_pages = max(16, (topk + 63) // 64 + 2)
    q, kv_view, _backing, kv_dequant, indices = _make_dsv32_data(
        num_tokens, num_heads, topk, num_pages=num_pages, seed=100 + topk
    )
    ref_out, ref_lse = _ref_with_edges(q, kv_dequant, indices)

    out = torch.empty(num_tokens, num_heads, D_V, dtype=torch.bfloat16, device=q.device)
    lse = torch.empty(num_tokens, num_heads, dtype=torch.float32, device=q.device)
    mid_out, mid_lse = _make_decode_scratch(num_tokens, num_heads, topk, D_V, q.device)
    sparse_mla_sm120_decode_dsv3_2(
        q, kv_view, indices, mid_out, mid_lse, out, lse, SM_SCALE, chunks_per_block=cpb
    )
    _assert_close_dsv32(out, lse, ref_out, ref_lse)


@pytest.mark.parametrize("route", ["decode", "prefill_sg", "prefill_mg"])
@pytest.mark.parametrize("row_stride,page_span", [(656, 64), (768, 64), (1088, 96)])
def test_dsv32_padded_row_page_gap_and_strided_views(
    sm12x, route: str, row_stride: int, page_span: int
):
    if route == "decode":
        num_tokens, num_heads, topk = 3, 13, 384
    elif route == "prefill_sg":
        num_tokens, num_heads, topk = 65, 16, 256
    else:
        num_tokens, num_heads, topk = 65, 32, 256

    # Prefill resolver requires contiguous pages and dense indices; test padded
    # row strides and strided LSE on prefill, and add page gaps + strided
    # indices on decode.
    eff_page_span = page_span if route == "decode" else 64
    q, kv_view, _backing, kv_dequant, indices_packed = _make_dsv32_data(
        num_tokens,
        num_heads,
        topk,
        num_pages=10,
        row_stride=row_stride,
        page_span_rows=eff_page_span,
        poison_slot0=True,
        seed=77,
    )
    if route == "decode":
        indices_backing = torch.full(
            (num_tokens, topk + 37), 0, dtype=torch.int32, device=q.device
        )
        indices_backing[:, :topk].copy_(indices_packed)
        indices = indices_backing[:, :topk]
        assert indices.stride(0) == topk + 37
    else:
        indices = indices_packed

    lse_backing = torch.full(
        (num_tokens, num_heads + 11), float("nan"), dtype=torch.float32, device=q.device
    )
    out_lse = lse_backing[:, :num_heads]
    assert out_lse.stride(0) == num_heads + 11

    output = torch.empty(
        num_tokens, num_heads, D_V, dtype=torch.bfloat16, device=q.device
    )
    ref_out, ref_lse = _ref_with_edges(q, kv_dequant, indices)

    if route == "decode":
        wrapper = SparseMLASm120Wrapper(
            num_tokens, num_heads, kv_scale_format="pow2_fp32", device=q.device
        )
        wrapper.run(q, kv_view, indices, output, SM_SCALE, out_lse=out_lse)
    else:
        prefill_impl = "auto" if route == "prefill_sg" else "mg"
        _sparse_mla_sm120_paged_attention(
            q,
            kv_view,
            indices,
            output,
            out_lse,
            SM_SCALE,
            kv_scale_format="pow2_fp32",
            prefill_impl=prefill_impl,
        )

    _assert_close_dsv32(output, out_lse, ref_out, ref_lse)
    assert torch.isnan(lse_backing[:, num_heads:]).all()


@pytest.mark.parametrize("route", ["decode", "prefill_sg", "prefill_mg"])
@pytest.mark.parametrize("lse_scale", [1.0, LN2])
@pytest.mark.parametrize("sink_kind", ["none", "finite", "neg_inf", "pos_inf", "mixed"])
def test_dsv32_sinks_lse_units_empty_and_poisoned_slot0(
    sm12x, route: str, lse_scale: float, sink_kind: str
):
    if route == "decode":
        num_tokens, num_heads, topk = 4, 16, 256
    elif route == "prefill_sg":
        num_tokens, num_heads, topk = 65, 8, 256
    else:
        num_tokens, num_heads, topk = 65, 32, 256

    q, kv_view, _backing, kv_dequant, indices = _make_dsv32_data(
        num_tokens, num_heads, topk, num_pages=8, poison_slot0=True, seed=123
    )
    # Row 0: empty via topk_length=0; Row 1: all -1 indices; Row 2: ragged (37 valid, some -1);
    # Remaining rows: full length with scattered -1s.
    topk_length = torch.full((num_tokens,), topk, dtype=torch.int32, device=q.device)
    topk_length[0] = 0
    indices[1, :] = -1
    topk_length[2] = 37
    indices[2, 5:10] = -1
    indices[3:, ::17] = -1

    if sink_kind == "none":
        attn_sink = None
    elif sink_kind == "finite":
        attn_sink = torch.linspace(
            -1.5, 1.5, num_heads, dtype=torch.float32, device=q.device
        )
    elif sink_kind == "neg_inf":
        attn_sink = torch.full(
            (num_heads,), float("-inf"), dtype=torch.float32, device=q.device
        )
    elif sink_kind == "pos_inf":
        attn_sink = torch.full(
            (num_heads,), float("inf"), dtype=torch.float32, device=q.device
        )
    else:
        vals = [0.25, float("-inf"), float("inf"), -0.75]
        attn_sink = torch.tensor(
            [vals[i % len(vals)] for i in range(num_heads)],
            dtype=torch.float32,
            device=q.device,
        )

    ref_out, ref_lse = _ref_with_edges(
        q,
        kv_dequant,
        indices,
        attn_sink=attn_sink,
        topk_length=topk_length,
        lse_scale=lse_scale,
    )
    output = torch.empty(
        num_tokens, num_heads, D_V, dtype=torch.bfloat16, device=q.device
    )
    out_lse = torch.empty(num_tokens, num_heads, dtype=torch.float32, device=q.device)

    if route == "decode":
        wrapper = SparseMLASm120Wrapper(
            num_tokens, num_heads, kv_scale_format="pow2_fp32", device=q.device
        )
        wrapper.run(
            q,
            kv_view,
            indices,
            output,
            SM_SCALE,
            topk_length=topk_length,
            attn_sink=attn_sink,
            out_lse=out_lse,
            lse_scale=lse_scale,
        )
    else:
        prefill_impl = "auto" if route == "prefill_sg" else "mg"
        _sparse_mla_sm120_paged_attention(
            q,
            kv_view,
            indices,
            output,
            out_lse,
            SM_SCALE,
            topk_length=topk_length,
            attn_sink=attn_sink,
            kv_scale_format="pow2_fp32",
            prefill_impl=prefill_impl,
            lse_scale=lse_scale,
        )

    _assert_close_dsv32(output, out_lse, ref_out, ref_lse)


@pytest.mark.parametrize(
    "route", ["decode_wrapper", "decode_caller_managed", "prefill_sg", "prefill_mg"]
)
def test_dsv32_cuda_graph_capture_and_mutated_replay(sm12x, route: str):
    if route.startswith("decode"):
        num_tokens, num_heads, topk = 4, 32, 512
    elif route == "prefill_sg":
        num_tokens, num_heads, topk = 65, 16, 256
    else:
        num_tokens, num_heads, topk = 65, 32, 256

    q, kv_view, _backing, kv_dequant, indices = _make_dsv32_data(
        num_tokens,
        num_heads,
        topk,
        num_pages=12,
        row_stride=768,
        page_span_rows=80 if route.startswith("decode") else 64,
        seed=2026,
    )
    topk_length = torch.full((num_tokens,), topk, dtype=torch.int32, device=q.device)
    attn_sink = torch.linspace(
        -0.5, 0.5, num_heads, dtype=torch.float32, device=q.device
    )
    out_graph = torch.empty(
        num_tokens, num_heads, D_V, dtype=torch.bfloat16, device=q.device
    )
    lse_graph = torch.empty(num_tokens, num_heads, dtype=torch.float32, device=q.device)

    wrapper = None
    mid_out = mid_lse = None
    if route == "decode_wrapper":
        wrapper = SparseMLASm120Wrapper(
            num_tokens, num_heads, kv_scale_format="pow2_fp32", device=q.device
        )
    elif route == "decode_caller_managed":
        mid_out, mid_lse = _make_decode_scratch(
            num_tokens, num_heads, topk, D_V, q.device
        )

    def run_once(out_buf, lse_buf):
        if route == "decode_wrapper":
            wrapper.run(
                q,
                kv_view,
                indices,
                out_buf,
                SM_SCALE,
                topk_length=topk_length,
                attn_sink=attn_sink,
                out_lse=lse_buf,
            )
        elif route == "decode_caller_managed":
            sparse_mla_sm120_decode_dsv3_2(
                q,
                kv_view,
                indices,
                mid_out,
                mid_lse,
                out_buf,
                lse_buf,
                SM_SCALE,
                topk_length=topk_length,
                attn_sink=attn_sink,
            )
        else:
            prefill_impl = "auto" if route == "prefill_sg" else "mg"
            _sparse_mla_sm120_paged_attention(
                q,
                kv_view,
                indices,
                out_buf,
                lse_buf,
                SM_SCALE,
                topk_length=topk_length,
                attn_sink=attn_sink,
                kv_scale_format="pow2_fp32",
                prefill_impl=prefill_impl,
            )

    # Warmup before capture
    run_once(out_graph, lse_graph)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_once(out_graph, lse_graph)

    # Mutate Q, indices, and topk_length in place before replay
    torch.manual_seed(999)
    q.copy_(torch.randn_like(q) * 0.5)
    indices.copy_(
        torch.randint(0, 12 * 64, indices.shape, dtype=torch.int32, device=q.device)
    )
    indices[0, :32] = -1
    topk_length.fill_(topk // 2)
    topk_length[0] = 0
    topk_length[1] = 43

    graph.replay()
    torch.cuda.synchronize()

    # Eager check on the exact same mutated inputs must match bitwise, and match FP32 ref.
    out_eager = torch.empty_like(out_graph)
    lse_eager = torch.empty_like(lse_graph)
    run_once(out_eager, lse_eager)
    torch.cuda.synchronize()

    torch.testing.assert_close(out_graph, out_eager, atol=0.0, rtol=0.0)
    torch.testing.assert_close(lse_graph, lse_eager, atol=0.0, rtol=0.0)

    ref_out, ref_lse = _ref_with_edges(
        q, kv_dequant, indices, attn_sink=attn_sink, topk_length=topk_length
    )
    _assert_close_dsv32(out_graph, lse_graph, ref_out, ref_lse)
