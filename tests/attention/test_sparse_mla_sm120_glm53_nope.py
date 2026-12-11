# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Comprehensive tests for the CuTe C++ SM120 GLM53_NOPE decode and prefill routes.

Covers the #9599 per-route acceptance criteria for ModelType::GLM53_NOPE
(d_qk = d_v = 512, d_rope = 0, kv_scale_format="arbitrary_fp32"):
- Numerics across runtime and dedicated head counts (H=1..128), arbitrary
  non-power-of-two FP32 inline scales, LSE units (base-2 / base-e), attention
  sinks (finite, -inf, +inf), empty/all-masked rows, ragged lengths, poisoned
  slot-0 / 656B padding bytes, and non-contiguous row/page/indices/LSE strides.
- Execution: workspace-owned (Wrapper), caller-managed (mid_out/mid_lse and
  sparse_mla_sm120_decode_dsv3_2), splits > 32 and splits > 64 merge paths, and
  CUDA Graph capture/replay with mutated Q, indices, and ragged lengths.
- Resource/plan contracts confirming CuTe C++ decode and SG/MG prefill dispatch
  while preserving swapAB (H=64/128) variant compatibility.
"""

from __future__ import annotations

import math

import pytest
import torch

from flashinfer.mla import SparseMLASm120Wrapper
from flashinfer.mla._sparse_mla_sm120._execution import get_sparse_mla_sm120_module
from flashinfer.utils import is_sm12x_supported
from tests.attention.sparse_mla_test_utils import (
    _assert_has_non_pow2_inline_scales,
    _ref_sparse_attn,
    dequantize_kv_dsv3_2,
    quantize_kv_glm53_nope,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm12x_supported(torch.device("cuda")),
    reason="Sparse-MLA SM120 requires an SM12x GPU.",
)


def _make_glm53_cache(
    num_blocks: int,
    page_size: int,
    device: torch.device,
    *,
    compact: bool = True,
    scale_jitter: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    kv_bf16 = (
        torch.randn(num_blocks, page_size, 1, 512, device=device, dtype=torch.bfloat16)
        / 10.0
    ).clamp(-1, 1)
    if scale_jitter:
        # Spread per-token and per-group magnitudes across two orders of magnitude
        # to stress arbitrary non-power-of-two FP32 scales.
        factors = torch.exp(
            torch.empty(num_blocks, page_size, 1, 4, device=device).uniform_(-2.3, 2.3)
        ).repeat_interleave(128, dim=-1)
        kv_bf16 = (kv_bf16.float() * factors).to(torch.bfloat16)
    packed_656 = quantize_kv_glm53_nope(kv_bf16)
    _assert_has_non_pow2_inline_scales(packed_656)
    kv_dequant = dequantize_kv_dsv3_2(packed_656)[..., :512]
    if compact:
        return packed_656[..., :528].contiguous(), kv_dequant
    packed_656[..., 528:].fill_(0xFF)
    return packed_656, kv_dequant


@pytest.mark.parametrize(
    "num_tokens,num_heads,topk",
    [
        (1, 1, 64),
        (2, 5, 128),
        (1, 8, 512),
        (4, 13, 300),
        (2, 16, 512),
        (4, 24, 2176),
        (4, 32, 2176),
        (8, 64, 2176),
        (2, 96, 512),
        (1, 128, 512),
        (1, 16, 4224),  # 66 splits (> 64) exercises merge_vector >64-split tail
    ],
)
@pytest.mark.parametrize("compact", [True, False])
def test_glm53_nope_cute_decode_numerics_and_splits(
    num_tokens: int, num_heads: int, topk: int, compact: bool
) -> None:
    torch.manual_seed(101 + num_heads + topk)
    device = torch.device("cuda")
    page_size, num_blocks = 64, 96
    s_kv = num_blocks * page_size
    kv_cache, kv_dequant = _make_glm53_cache(
        num_blocks, page_size, device, compact=compact, scale_jitter=True
    )
    q = (
        torch.randn(num_tokens, num_heads, 512, device=device, dtype=torch.bfloat16)
        / 10.0
    ).clamp(-1, 1)
    indices = torch.randint(
        0, s_kv, (num_tokens, topk), device=device, dtype=torch.int32
    )
    indices[:, ::17] = -1
    if num_tokens > 1:
        lengths = torch.linspace(0, topk, num_tokens, device=device).to(torch.int32)
        lengths[-1] = topk
    else:
        lengths = torch.tensor([max(1, topk - 19)], device=device, dtype=torch.int32)
    sink = torch.randn(num_heads, device=device, dtype=torch.float32) * 0.5
    sm_scale = 512**-0.5

    ref_idx = indices.masked_fill(
        torch.arange(topk, device=device)[None, :] >= lengths[:, None], -1
    )
    ref_out, ref_lse = _ref_sparse_attn(
        q, kv_dequant, ref_idx, sm_scale, 512, attn_sink=sink
    )

    wrapper = SparseMLASm120Wrapper(d_v=512, kv_scale_format="arbitrary_fp32")
    out = torch.empty_like(q)
    lse = wrapper.run(
        q,
        kv_cache,
        indices,
        out,
        sm_scale,
        topk_length=lengths,
        attn_sink=sink,
        return_lse=True,
    )
    facts = next(iter(wrapper._prepared_calls.values())).plan.inspect()
    expected_threads = (1 * 4 + 1) * 32 if num_heads <= 8 else (2 * 4 + 1) * 32
    assert facts["variant"] == 0
    assert facts["block_threads"] == expected_threads

    torch.testing.assert_close(out, ref_out, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(lse, ref_lse, atol=5e-2, rtol=5e-2)
    rel_l2 = (
        (out.float() - ref_out.float()).square().mean()
        / ref_out.float().square().mean().clamp_min(1e-12)
    ).sqrt()
    assert rel_l2 < 0.05, f"rel_l2={rel_l2:.4f}"


@pytest.mark.parametrize(
    "num_heads,prefill_impl,expected_variant",
    [
        (8, None, 1),
        (16, None, 1),
        (32, None, 2),
        (64, "mg", 2),
        (128, "mg", 2),
        (64, "swapab", 4),
        (128, "swapab", 4),
    ],
)
@pytest.mark.parametrize("compact", [True, False])
def test_glm53_nope_cute_prefill_variants_and_numerics(
    num_heads: int, prefill_impl: str | None, expected_variant: int, compact: bool
) -> None:
    torch.manual_seed(202 + num_heads + expected_variant)
    device = torch.device("cuda")
    num_tokens, topk = 65, 512
    page_size, num_blocks = 64, 64
    s_kv = num_blocks * page_size
    kv_cache, kv_dequant = _make_glm53_cache(
        num_blocks, page_size, device, compact=compact, scale_jitter=True
    )
    q = (
        torch.randn(num_tokens, num_heads, 512, device=device, dtype=torch.bfloat16)
        / 10.0
    ).clamp(-1, 1)
    indices = torch.randint(
        0, s_kv, (num_tokens, topk), device=device, dtype=torch.int32
    )
    indices[:, ::19] = -1
    lengths = torch.full((num_tokens,), topk - 17, device=device, dtype=torch.int32)
    lengths[0] = 0
    lengths[1] = 1
    lengths[2] = 63
    lengths[3] = 64
    lengths[4] = 65
    sink = torch.randn(num_heads, device=device, dtype=torch.float32) * 0.5
    sm_scale = 512**-0.5

    ref_idx = indices.masked_fill(
        torch.arange(topk, device=device)[None, :] >= lengths[:, None], -1
    )
    ref_out, ref_lse = _ref_sparse_attn(
        q, kv_dequant, ref_idx, sm_scale, 512, attn_sink=sink
    )

    wrapper = SparseMLASm120Wrapper(d_v=512, kv_scale_format="arbitrary_fp32")
    out = torch.empty_like(q)
    lse = wrapper.run(
        q,
        kv_cache,
        indices,
        out,
        sm_scale,
        topk_length=lengths,
        attn_sink=sink,
        prefill_impl=prefill_impl,
        return_lse=True,
    )
    facts = next(iter(wrapper._prepared_calls.values())).plan.inspect()
    assert facts["variant"] == expected_variant
    if expected_variant in (1, 2):
        assert facts["block_threads"] == 384
        assert facts["shared_bytes"] == 94336

    torch.testing.assert_close(out, ref_out, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(lse, ref_lse, atol=5e-2, rtol=5e-2)
    rel_l2 = (
        (out.float() - ref_out.float()).square().mean()
        / ref_out.float().square().mean().clamp_min(1e-12)
    ).sqrt()
    assert rel_l2 < 0.05, f"rel_l2={rel_l2:.4f}"


@pytest.mark.parametrize(
    "mode", ["decode_h8", "decode_h32", "prefill_sg", "prefill_mg"]
)
@pytest.mark.parametrize("lse_scale", [1.0, math.log(2.0)])
@pytest.mark.parametrize("sink_kind", ["none", "finite", "neginf", "posinf"])
def test_glm53_nope_empty_rows_lse_units_and_sinks(
    mode: str, lse_scale: float, sink_kind: str
) -> None:
    torch.manual_seed(303)
    device = torch.device("cuda")
    cfg = {
        "decode_h8": (4, 8, 256, None),
        "decode_h32": (4, 32, 256, None),
        "prefill_sg": (65, 16, 256, None),
        "prefill_mg": (65, 32, 256, None),
    }
    num_tokens, num_heads, topk, pimpl = cfg[mode]
    kv_cache, kv_dequant = _make_glm53_cache(16, 64, device, compact=True)
    q = (
        torch.randn(num_tokens, num_heads, 512, device=device, dtype=torch.bfloat16)
        / 10.0
    ).clamp(-1, 1)
    indices = torch.randint(
        0, 16 * 64, (num_tokens, topk), device=device, dtype=torch.int32
    )
    indices[0, :] = -1  # all-masked row via indices
    lengths = torch.full((num_tokens,), topk, device=device, dtype=torch.int32)
    lengths[1] = 0  # empty row via length

    if sink_kind == "none":
        sink = None
    elif sink_kind == "finite":
        sink = torch.linspace(-1.0, 1.5, num_heads, device=device, dtype=torch.float32)
    elif sink_kind == "neginf":
        sink = torch.full(
            (num_heads,), float("-inf"), device=device, dtype=torch.float32
        )
    else:
        sink = torch.full(
            (num_heads,), float("inf"), device=device, dtype=torch.float32
        )

    wrapper = SparseMLASm120Wrapper(d_v=512, kv_scale_format="arbitrary_fp32")
    out = torch.full_like(q, float("nan"))
    lse_backing = torch.full((num_tokens, num_heads + 8), 999.0, device=device)
    lse_view = lse_backing[:, :num_heads]

    wrapper.run(
        q,
        kv_cache,
        indices,
        out,
        512**-0.5,
        topk_length=lengths,
        attn_sink=sink,
        out_lse=lse_view,
        prefill_impl=pimpl,
        lse_scale=lse_scale,
    )
    torch.cuda.synchronize()

    # Guard columns past lse_stride must remain untouched.
    assert (lse_backing[:, num_heads:] == 999.0).all()

    if sink_kind == "posinf":
        assert (out == 0).all()
        assert torch.isposinf(lse_view).all()
        return

    # Empty rows (0 and 1): output must be zero.
    assert (out[:2] == 0).all()
    if sink_kind in ("none", "neginf"):
        assert torch.isneginf(lse_view[:2]).all()
    else:
        expected_empty_lse = (sink * (1.0 / math.log(2.0)) * lse_scale)[None, :].expand(
            2, -1
        )
        torch.testing.assert_close(
            lse_view[:2], expected_empty_lse, atol=1e-5, rtol=1e-5
        )

    # Non-empty rows match reference in the requested LSE unit.
    ref_out, ref_lse_base2 = _ref_sparse_attn(
        q[2:], kv_dequant, indices[2:], 512**-0.5, 512, attn_sink=sink
    )
    torch.testing.assert_close(out[2:], ref_out, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(
        lse_view[2:], ref_lse_base2 * lse_scale, atol=5e-2, rtol=5e-2
    )


@pytest.mark.parametrize(
    "mode",
    [
        "decode_wrapper",
        "decode_caller_scratch",
        "decode_standalone",
        "prefill_sg",
        "prefill_mg",
    ],
)
def test_glm53_nope_cuda_graph_mutated_inputs(mode: str) -> None:
    torch.manual_seed(404)
    device = torch.device("cuda")
    is_prefill = mode.startswith("prefill_")
    num_tokens = 65 if is_prefill else 4
    num_heads = 16 if mode == "prefill_sg" else 32
    topk = 512
    page_size, num_blocks = 32 if not is_prefill else 64, 48
    s_kv = num_blocks * page_size
    kv_cache, kv_dequant = _make_glm53_cache(
        num_blocks, page_size, device, compact=True, scale_jitter=True
    )

    # For decode modes, also exercise non-contiguous page gap + strided indices.
    if not is_prefill:
        flat = kv_cache.reshape(num_blocks, page_size * 528)
        padded_pages = torch.full(
            (num_blocks, page_size * 528 + 32), 0xFF, dtype=torch.uint8, device=device
        )
        padded_pages[:, : page_size * 528].copy_(flat)
        kv_cache = padded_pages[:, : page_size * 528].view(
            num_blocks, page_size, 1, 528
        )
        idx_backing = torch.full(
            (num_tokens, topk + 16), -1, device=device, dtype=torch.int32
        )
        indices = idx_backing[:, :topk]
        indices.random_(0, s_kv)
    else:
        indices = torch.randint(
            0, s_kv, (num_tokens, topk), device=device, dtype=torch.int32
        )

    q = (
        torch.randn(num_tokens, num_heads, 512, device=device, dtype=torch.bfloat16)
        / 10.0
    ).clamp(-1, 1)
    lengths = torch.full((num_tokens,), topk - 21, device=device, dtype=torch.int32)
    sink = torch.randn(num_heads, device=device, dtype=torch.float32) * 0.25
    sm_scale = 512**-0.5

    out = torch.empty_like(q)
    lse = torch.empty((num_tokens, num_heads), device=device, dtype=torch.float32)

    wrapper = SparseMLASm120Wrapper(d_v=512, kv_scale_format="arbitrary_fp32")
    splits = (topk + 63) // 64
    mid = torch.empty(
        (num_tokens, num_heads, splits, 512), device=device, dtype=torch.bfloat16
    )
    mlse = torch.empty(
        (num_tokens, num_heads, splits), device=device, dtype=torch.float32
    )
    mod = get_sparse_mla_sm120_module()

    def run_once() -> None:
        if mode == "decode_standalone":
            mod.sparse_mla_sm120_decode_dsv3_2(
                q,
                kv_cache,
                indices,
                mid,
                mlse,
                out,
                lse,
                splits,
                sm_scale,
                lengths,
                sink,
                3,
                1,
                math.log(2.0),
            )
        elif mode == "decode_caller_scratch":
            wrapper.run(
                q,
                kv_cache,
                indices,
                out,
                sm_scale,
                topk_length=lengths,
                attn_sink=sink,
                out_lse=lse,
                mid_out=mid,
                mid_lse=mlse,
                lse_scale=math.log(2.0),
            )
        else:
            wrapper.run(
                q,
                kv_cache,
                indices,
                out,
                sm_scale,
                topk_length=lengths,
                attn_sink=sink,
                out_lse=lse,
                lse_scale=math.log(2.0),
            )

    # Warm up before graph capture.
    run_once()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_once()

    # Mutate Q, indices, and ragged lengths across multiple replays including empty rows.
    for step, new_len in enumerate((0, 1, 63, 64, 65, topk)):
        q.mul_(0.85).add_(0.01 * (step + 1))
        indices.random_(0, s_kv)
        indices[:, ::13] = -1
        lengths.fill_(new_len)
        if num_tokens > 1:
            lengths[0] = 0
        out.fill_(float("nan"))
        lse.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        got_out, got_lse = out.clone(), lse.clone()

        # Bitwise equality with eager execution on the exact mutated inputs.
        out.fill_(float("nan"))
        lse.fill_(float("nan"))
        run_once()
        torch.cuda.synchronize()
        assert torch.equal(got_out, out)
        assert torch.equal(got_lse, lse)

        # Numerical accuracy vs PyTorch FP32 reference.
        ref_idx = indices.masked_fill(
            torch.arange(topk, device=device)[None, :] >= lengths[:, None], -1
        )
        ref_out, ref_lse_base2 = _ref_sparse_attn(
            q, kv_dequant, ref_idx, sm_scale, 512, attn_sink=sink
        )
        torch.testing.assert_close(got_out, ref_out, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(
            got_lse, ref_lse_base2 * math.log(2.0), atol=5e-2, rtol=5e-2
        )
