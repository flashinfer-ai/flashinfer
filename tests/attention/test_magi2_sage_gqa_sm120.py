# SPDX-License-Identifier: Apache-2.0
import math
import pytest
import torch

from flashinfer.cute_dsl.sparse.bsa_attn_sm120 import (
    bsa_attn_sm120_blk64_sage_fwd as attend,
)
from flashinfer.cute_dsl.sparse.bsa_utils.sage_quant_sm120 import (
    quantize_sage_q_sm120,
    quantize_sage_kv_sm120,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)


def tensors(hq, hkv, sq=127, sk=209):
    torch.manual_seed(51)
    q = torch.randn(1, hq, sq, 128, device="cuda", dtype=torch.bfloat16)
    k, v = [
        torch.randn(1, hkv, sk, 128, device="cuda", dtype=q.dtype) for _ in range(2)
    ]
    sizes = (
        torch.tensor([57, 64, 0, 17], device="cuda", dtype=torch.int32)
        if sk == 209
        else (
            sk - torch.arange(math.ceil(sk / 64), device="cuda", dtype=torch.int32) * 64
        ).clamp(0, 64)
    )
    q8, qs = quantize_sage_q_sm120(q)
    k8, v8, ks, vs, mean = quantize_sage_kv_sm120(
        k, v, block_sizes=sizes, return_k_mean=True
    )
    gq, gk = math.ceil(sq / 64), math.ceil(sk / 64)
    idx = (
        torch.arange(gk, device="cuda", dtype=torch.int32)[None, None, None]
        .expand(1, hq, gq, -1)
        .contiguous()
    )
    cnt = torch.full((1, hq, gq), gk, device="cuda", dtype=torch.int32)
    cnt[:, :, 0] = 2
    return q8, k8, v8, qs, ks, vs, idx, cnt, sizes, mean


@pytest.mark.parametrize("hq,hkv", [(4, 1), (8, 2), (6, 3)])
@pytest.mark.parametrize("return_lse", [False, True])
def test_gqa_matches_expanded_quantized_reference(hq, hkv, return_lse):
    q8, k8, v8, qs, ks, vs, idx, cnt, sizes, _ = tensors(hq, hkv)
    kwargs = dict(
        q2k_block_nums=cnt, block_sizes=sizes, backend="cute_dsl", return_lse=return_lse
    )
    got = attend(q8, k8, v8, qs, ks, vs, idx, idx.shape[-1], **kwargs)
    ratio = hq // hkv
    expected = attend(
        q8,
        k8.repeat_interleave(ratio, 1),
        v8.repeat_interleave(ratio, 1),
        qs,
        ks.repeat_interleave(ratio, 1),
        vs.repeat_interleave(ratio, 1),
        idx,
        idx.shape[-1],
        **kwargs,
    )
    again = attend(q8, k8, v8, qs, ks, vs, idx, idx.shape[-1], **kwargs)
    for a, b, c in zip(
        got if return_lse else (got,),
        expected if return_lse else (expected,),
        again if return_lse else (again,),
        strict=True,
    ):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        torch.testing.assert_close(a, c, atol=0, rtol=0)
    out, lse = got if return_lse else (got, None)
    sq, sk = q8.shape[2], k8.shape[2]
    qi, ki = torch.arange(sq, device="cuda"), torch.arange(sk, device="cuda")
    dq = q8.float() * qs[:, :, qi // 32, None]
    dk = (k8.float() * ks[:, :, ki // 64, None]).repeat_interleave(ratio, 1)
    physical = (
        (ki // 16) * 16 + ((ki % 16) // 8) * 2 + (((ki % 16) // 2) % 4) * 4 + ki % 2
    )
    dv = (
        v8[:, :, :, physical].transpose(-1, -2).float() * vs[:, :, None, :]
    ).repeat_interleave(ratio, 1)
    logits = torch.einsum("bhsd,bhtd->bhst", dq, dk) * 128**-0.5
    keep = (ki[None, :] // 64 < cnt[:, :, qi // 64, None]) & (
        ki[None, :] % 64 < sizes[ki // 64]
    )
    logits.masked_fill_(~keep, -torch.inf)
    reference = torch.einsum("bhst,bhtd->bhsd", logits.softmax(-1), dv)
    rel = ((out.float() - reference).norm() / reference.norm()).item()
    print(f"Sage GQA {hq}/{hkv} LSE={return_lse} relative_l2_vs_dequant={rel:.8f}")
    assert rel < 0.06
    if return_lse:
        torch.testing.assert_close(lse, logits.logsumexp(-1), atol=5e-4, rtol=0)


def test_masked_quantization_ignores_internal_padding():
    torch.manual_seed(7)
    k, v = [
        torch.randn(1, 2, 209, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    ]
    k += 2
    sizes = torch.tensor([57, 64, 0, 17], device="cuda", dtype=torch.int32)
    rows = torch.arange(209, device="cuda")
    valid = rows % 64 < sizes[rows // 64]
    first = quantize_sage_kv_sm120(k, v, block_sizes=sizes, return_k_mean=True)
    expected = k[:, :, valid].float().mean(2).to(torch.bfloat16)
    torch.testing.assert_close(first[-1], expected, atol=0, rtol=0)
    k[:, :, ~valid] = 10000
    v[:, :, ~valid] = -10000
    second = quantize_sage_kv_sm120(k, v, block_sizes=sizes, return_k_mean=True)
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a.float(), b.float(), atol=0, rtol=0)


def test_gqa_graph_replay():
    q, k, v, qs, ks, vs, idx, cnt, sizes, _ = tensors(4, 1)
    out = torch.empty((1, 4, 127, 128), device="cuda", dtype=torch.bfloat16)
    lse = torch.empty((1, 4, 127), device="cuda")

    def call(o=out, l=lse):
        return attend(
            q,
            k,
            v,
            qs,
            ks,
            vs,
            idx,
            4,
            block_sizes=sizes,
            q2k_block_nums=cnt,
            backend="cute_dsl",
            return_lse=True,
            out=o,
            lse=l,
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
    q.neg_()
    qs.mul_(1.1)
    # Include block 3 (17 valid rows), so a stale count changes the result.
    cnt[:, :, 0] = 4
    graph.replay()
    got = out.clone(), lse.clone()
    want = call(torch.empty_like(out), torch.empty_like(lse))
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_invalid_head_ratio_is_rejected():
    q, k, v, qs, ks, vs, idx, cnt, sizes, _ = tensors(3, 2)
    with pytest.raises(ValueError, match="positive multiple"):
        attend(
            q,
            k,
            v,
            qs,
            ks,
            vs,
            idx,
            4,
            block_sizes=sizes,
            q2k_block_nums=cnt,
            backend="cute_dsl",
        )
