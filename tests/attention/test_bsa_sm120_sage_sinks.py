# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""Tests for fused learned attention sinks (and K-centering offset) in SM120 CuTe-DSL Sage BSA."""

import math
import pytest
import torch

from flashinfer.cute_dsl.sparse.bsa_attn_sm120 import bsa_attn_sm120_blk64_sage_fwd
from flashinfer.cute_dsl.sparse.bsa_utils.sage_quant_sm120 import (
    quantize_sage_kv_sm120,
    quantize_sage_q_sm120,
    quantize_sage_qkv_sm120,
)


def _is_sm120() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


@pytest.mark.skipif(not _is_sm120(), reason="Requires SM120 Blackwell GPU")
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("num_kv_heads", [1, 8])
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("k_mean_bias", [0.0, 2.5])
def test_bsa_sm120_sage_fused_sinks_parity(
    batch_size: int, num_kv_heads: int, return_lse: bool, k_mean_bias: float
):
    torch.manual_seed(0)
    device = torch.device("cuda")
    B, S, Hq, Hkv, D = batch_size, 1024, 8, num_kv_heads, 128
    q = torch.randn((B, S, Hq, D), dtype=torch.bfloat16, device=device) * 0.5 + 0.3
    k = (
        torch.randn((B, S, Hkv, D), dtype=torch.bfloat16, device=device) * 0.5
        + k_mean_bias
    )
    v = torch.randn((B, S, Hkv, D), dtype=torch.bfloat16, device=device) * 0.5
    sinks = torch.linspace(-2.5, 2.5, Hq, dtype=torch.float32, device=device)
    scale = 1.0 / math.sqrt(D)

    nb = S // 64
    topk = nb // 2
    idx = (
        torch.arange(topk, dtype=torch.int32, device=device)
        .view(1, 1, 1, topk)
        .expand(B, Hq, nb, topk)
        .contiguous()
    )

    q_hnd = q.transpose(1, 2).contiguous()
    k_hnd = k.transpose(1, 2).contiguous()
    v_hnd = v.transpose(1, 2).contiguous()
    if Hq == Hkv:
        q_i8, k_i8, v_f8, q_sc, k_sc, v_sc, k_mean = quantize_sage_qkv_sm120(
            q_hnd, k_hnd, v_hnd, return_k_mean=True
        )
    else:
        q_i8, q_sc = quantize_sage_q_sm120(q_hnd)
        k_i8, v_f8, k_sc, v_sc, k_mean = quantize_sage_kv_sm120(
            k_hnd, v_hnd, return_k_mean=True
        )
    # Per-query K-centering score offset: softmax_scale * (q @ k_mean)
    k_mean_q = k_mean.repeat_interleave(Hq // Hkv, dim=1) if Hq != Hkv else k_mean
    q_offset = (
        (q_hnd.float() * k_mean_q.float().unsqueeze(2)).sum(dim=-1) * scale
    ).contiguous()

    # Reference: no-sink Sage kernel + return_lse=True + exact external sink rescale
    out_nosink, lse_centered = bsa_attn_sm120_blk64_sage_fwd(
        q_i8,
        k_i8,
        v_f8,
        q_sc,
        k_sc,
        v_sc,
        idx,
        block_sparse_num=topk,
        softmax_scale=scale,
        backend="cute_dsl",
        return_lse=True,
    )
    lse_true = lse_centered + q_offset
    w_ref = torch.sigmoid(lse_true - sinks.view(1, Hq, 1)).unsqueeze(-1)
    out_ref = (out_nosink.float() * w_ref).to(torch.bfloat16).transpose(1, 2)
    lse_ref_centered = torch.logaddexp(lse_centered, sinks.view(1, Hq, 1) - q_offset)

    # Candidate: native fused sinks + sink_q_offset
    res = bsa_attn_sm120_blk64_sage_fwd(
        q_i8,
        k_i8,
        v_f8,
        q_sc,
        k_sc,
        v_sc,
        idx,
        block_sparse_num=topk,
        softmax_scale=scale,
        backend="cute_dsl",
        return_lse=return_lse,
        sinks=sinks,
        sink_q_offset=q_offset,
    )
    if return_lse:
        out_cand, lse_cand = res
        torch.testing.assert_close(lse_cand, lse_ref_centered, atol=3e-2, rtol=2e-2)
    else:
        out_cand = res
    out_cand_nhd = out_cand.transpose(1, 2)
    torch.testing.assert_close(
        out_cand_nhd.float(), out_ref.float(), atol=2e-2, rtol=2e-2
    )

    # Verify backend="cake" rejects sinks cleanly
    with pytest.raises(ValueError, match="cute_dsl"):
        bsa_attn_sm120_blk64_sage_fwd(
            q_i8,
            k_i8,
            v_f8,
            q_sc,
            k_sc,
            v_sc,
            idx,
            block_sparse_num=topk,
            softmax_scale=scale,
            backend="cake",
            sinks=sinks,
        )
