# SPDX-License-Identifier: Apache-2.0
import warnings

import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DeCo Q64 requires SM120",
)
def test_deco_blk64_selected_values_and_graph():
    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import bsa_attn_sm120_blk64_deco_fwd

    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=device).manual_seed(42)
    q = torch.randn((1, 128, 1, 128), device=device, dtype=torch.bfloat16, generator=rng)
    k = torch.randn(q.shape, device=device, dtype=q.dtype, generator=rng)
    v = torch.empty_like(q)
    v[:, :64].fill_(0.5)
    v[:, 64:].fill_(-1.0)
    indices = torch.tensor([[[[0], [1]]]], device=device, dtype=torch.int32)
    counts = torch.ones((1, 1, 2), device=device, dtype=torch.int32)
    sinks = torch.full((1,), -100, device=device, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    opts = dict(out=out, valid_tokens=127, sinks=sinks, sorted_unique=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bsa_attn_sm120_blk64_deco_fwd(q, k, v, indices, counts, **opts)
    torch.cuda.synchronize(device)
    eager = out.clone()
    expected = v.clone()
    expected[:, 127:].zero_()
    torch.testing.assert_close(eager, expected, atol=2e-2, rtol=0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bsa_attn_sm120_blk64_deco_fwd(q, k, v, indices, counts, **opts)
    graph.replay()
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(out.view(torch.uint8), eager.view(torch.uint8))



@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DeCo Q64 requires SM120",
)
@pytest.mark.parametrize(("hq", "hkv"), [(4, 1), (64, 8)])
def test_deco_blk64_gqa_grouped_heads_and_padding(hq, hkv):
    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import bsa_attn_sm120_blk64_deco_fwd

    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=device).manual_seed(42)
    q = torch.randn((1, 67, hq, 128), device=device, dtype=torch.bfloat16, generator=rng)
    k = torch.randn((1, 133, hkv, 128), device=device, dtype=q.dtype, generator=rng)
    head_values = torch.arange(1, hkv + 1, device=device, dtype=q.dtype) / 8
    v = torch.empty_like(k)
    v[:, :64] = head_values[None, None, :, None]
    v[:, 64:] = -head_values[None, None, :, None]
    indices = torch.tensor([0, 2], device=device, dtype=torch.int32).view(1, 1, 2, 1)
    indices = indices.expand(1, hq, 2, 1).contiguous()
    counts = torch.ones((1, hq, 2), device=device, dtype=torch.int32)
    kv_sizes = torch.tensor([48, 64, 5], device=device, dtype=torch.int32)
    expected = head_values.repeat_interleave(hq // hkv).view(1, 1, hq, 1)
    expected = expected.expand_as(q).clone()
    expected[:, 64:].neg_()
    out = torch.empty_like(q)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = bsa_attn_sm120_blk64_deco_fwd(
            q, k, v, indices, counts, kv_block_sizes=kv_sizes, out=out,
        )
    assert result is out
    # FP8 E4M3 can round the head-specific constant V values.
    torch.testing.assert_close(out, expected, atol=1e-3, rtol=0.0625)
