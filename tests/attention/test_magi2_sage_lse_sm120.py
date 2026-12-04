# SPDX-License-Identifier: Apache-2.0
import math
import pytest
import torch

from flashinfer.cute_dsl.sparse.bsa_attn_sm120 import bsa_attn_sm120_blk64_sage_fwd
from flashinfer.cute_dsl.sparse.bsa_utils.sage_quant_sm120 import (
    quantize_sage_qkv_sm120,
    quantize_sage_q_sm120,
    quantize_sage_kv_sm120,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)


@pytest.mark.parametrize("length,heads", [(127, 2), (209, 2), (383, 3)])
def test_sage_lse_matches_quantized_scores_with_ragged_sparse_rows(length, heads):
    torch.manual_seed(37)
    q, k, v = [
        torch.randn(1, heads, length, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    ]
    # Large K channel bias makes a missing centering correction conspicuous.
    k += torch.randn(1, heads, 1, 128, device="cuda", dtype=k.dtype) * 2
    blocks = math.ceil(length / 64)
    sizes = (
        length - torch.arange(blocks, device="cuda", dtype=torch.int32) * 64
    ).clamp(0, 64)
    if length == 209:
        sizes = torch.tensor([57, 64, 0, 17], device="cuda", dtype=torch.int32)
    q8, qs = quantize_sage_q_sm120(q)
    k8, v8, ks, vs, mean = quantize_sage_kv_sm120(
        k, v, block_sizes=sizes, return_k_mean=True
    )
    positions = torch.arange(length, device="cuda")
    valid_keys = positions % 64 < sizes[positions // 64]
    expected_mean = k[:, :, valid_keys].float().mean(2).to(torch.bfloat16)
    torch.testing.assert_close(mean, expected_mean, atol=0, rtol=0)
    indices = (
        torch.arange(blocks, device="cuda", dtype=torch.int32)[None, None, None]
        .expand(1, heads, blocks, -1)
        .contiguous()
    )
    counts = torch.full((1, heads, blocks), blocks, device="cuda", dtype=torch.int32)
    if blocks > 2:
        counts[:, :, 1] = 2
    # Also exercise the empty-row contract.
    counts[:, :, -1] = 0
    out, lse = bsa_attn_sm120_blk64_sage_fwd(
        q8,
        k8,
        v8,
        qs,
        ks,
        vs,
        indices,
        blocks,
        block_sizes=sizes,
        q2k_block_nums=counts,
        backend="cute_dsl",
        return_lse=True,
    )
    positions = torch.arange(length, device="cuda")
    qsi = (positions // 128) * 4 + (positions % 128) // 32
    dq = q8.float() * qs[:, :, qsi, None]
    dk = k8.float() * ks[:, :, positions // 64, None]
    logits = torch.einsum("bhsd,bhtd->bhst", dq, dk) * 128**-0.5
    keep = (
        positions[None, :] // 64 < counts[:, :, positions // 64, None]
    ) & valid_keys[None, :]
    logits.masked_fill_(~keep, -torch.inf)
    expected = logits.logsumexp(-1)
    finite = torch.isfinite(expected)
    err = (lse[finite] - expected[finite]).abs().max().item()
    print(f"Sage length={length} H={heads}: quantized-score LSE max_abs={err:.8f}")
    torch.testing.assert_close(lse, expected, atol=1e-4, rtol=0)
    assert torch.isfinite(out).all()
    assert not out[:, :, positions // 64 == blocks - 1].count_nonzero()
    # Reconstruct the original-key score offset using the same dequantized Q
    # as the kernel; K mean is the exact BF16 mean used by quantization.
    offset = (dq * mean.float()[:, :, None, :]).sum(-1) * 128**-0.5
    uncentered = (
        torch.einsum("bhsd,bhtd->bhst", dq, dk + mean.float()[:, :, None, :])
        * 128**-0.5
    )
    uncentered.masked_fill_(~keep, -torch.inf)
    torch.testing.assert_close(
        lse + offset, uncentered.logsumexp(-1), atol=1e-4, rtol=0
    )
    # Existing calls still return a tensor and can fill caller-owned LSE.
    owned = torch.empty_like(lse)
    same = bsa_attn_sm120_blk64_sage_fwd(
        q8,
        k8,
        v8,
        qs,
        ks,
        vs,
        indices,
        blocks,
        block_sizes=sizes,
        q2k_block_nums=counts,
        backend="cute_dsl",
        lse=owned,
    )
    assert isinstance(same, torch.Tensor)
    torch.testing.assert_close(owned, lse, atol=0, rtol=0)
    # No-LSE specialization remains callable and agrees with the extension.
    plain = bsa_attn_sm120_blk64_sage_fwd(
        q8,
        k8,
        v8,
        qs,
        ks,
        vs,
        indices,
        blocks,
        block_sizes=sizes,
        q2k_block_nums=counts,
        backend="cute_dsl",
    )
    torch.testing.assert_close(plain, out, atol=0, rtol=0)
    # Default API keeps six quantization results.
    assert len(quantize_sage_qkv_sm120(q, k, v)) == 6


def test_sage_lse_cuda_graph_replay_with_changed_inputs():
    torch.manual_seed(9)
    q, k, v = [
        torch.randn(1, 2, 127, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    ]
    q8, k8, v8, qs, ks, vs = quantize_sage_qkv_sm120(q, k, v)
    index = (
        torch.tensor([0, 1], device="cuda", dtype=torch.int32)[None, None, None]
        .expand(1, 2, 2, 2)
        .contiguous()
    )
    counts = torch.full((1, 2, 2), 2, device="cuda", dtype=torch.int32)
    sizes = torch.tensor([64, 63], device="cuda", dtype=torch.int32)
    owned_out = torch.empty_like(q)
    owned_lse = torch.empty((1, 2, 127), device="cuda", dtype=torch.float32)

    def call(out=owned_out, lse=owned_lse):
        return bsa_attn_sm120_blk64_sage_fwd(
            q8,
            k8,
            v8,
            qs,
            ks,
            vs,
            index,
            2,
            block_sizes=sizes,
            q2k_block_nums=counts,
            backend="cute_dsl",
            out=out,
            lse=lse,
            return_lse=True,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    q8.neg_()
    counts[:, :, 0] = 1
    graph.replay()
    got_o, got_l = owned_out.clone(), owned_lse.clone()
    want_o, want_l = call(torch.empty_like(q), torch.empty_like(owned_lse))
    torch.testing.assert_close(got_o, want_o, atol=0, rtol=0)
    torch.testing.assert_close(got_l, want_l, atol=0, rtol=0)
