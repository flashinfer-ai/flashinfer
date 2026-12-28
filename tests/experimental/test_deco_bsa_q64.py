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
    q = torch.randn(
        (1, 128, 1, 128), device=device, dtype=torch.bfloat16, generator=rng
    )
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
    q = torch.randn(
        (1, 67, hq, 128), device=device, dtype=torch.bfloat16, generator=rng
    )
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
            q,
            k,
            v,
            indices,
            counts,
            kv_block_sizes=kv_sizes,
            out=out,
        )
    assert result is out
    # FP8 E4M3 can round the head-specific constant V values.
    torch.testing.assert_close(out, expected, atol=1e-3, rtol=0.0625)


def test_deco_blk64_rejects_invalid_scale():
    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import bsa_attn_sm120_blk64_deco_fwd

    q = torch.empty((1, 64, 4, 128), dtype=torch.bfloat16)
    kv = torch.empty((1, 64, 1, 128), dtype=q.dtype)
    ids = torch.zeros((1, 4, 1, 1), dtype=torch.int32)
    counts = torch.ones((1, 4, 1), dtype=torch.int32)
    for scale in (0.0, -0.5, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite positive"):
            bsa_attn_sm120_blk64_deco_fwd(q, kv, kv, ids, counts, softmax_scale=scale)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DeCo Q64 requires SM120",
)
@pytest.mark.parametrize(
    ("side", "invalid"),
    [("q", [-1, 5]), ("q", [64, 6]), ("kv", [65, 5]), ("kv", [64, 6])],
)
def test_deco_blk64_gqa_rejects_invalid_block_sizes(side, invalid):
    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import bsa_attn_sm120_blk64_deco_fwd

    q = torch.zeros((1, 69, 4, 128), device="cuda", dtype=torch.bfloat16)
    kv = torch.zeros((1, 69, 1, 128), device="cuda", dtype=q.dtype)
    ids = torch.zeros((1, 4, 2, 1), device="cuda", dtype=torch.int32)
    counts = torch.ones((1, 4, 2), device="cuda", dtype=torch.int32)
    sizes = torch.tensor(invalid, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="physical block length"):
        bsa_attn_sm120_blk64_deco_fwd(
            q, kv, kv, ids, counts, **{f"{side}_block_sizes": sizes}
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DeCo Q64 requires SM120",
)
def test_deco_blk64_gqa_batched_multiblock_reference():
    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import bsa_attn_sm120_blk64_deco_fwd

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(55)
    q = (
        torch.randn(
            (2, 133, 8, 128), device=device, dtype=torch.bfloat16, generator=generator
        )
        * 0.5
    )
    k = (
        torch.randn((2, 199, 2, 128), device=device, dtype=q.dtype, generator=generator)
        * 0.5
    )
    v = torch.randn(k.shape, device=device, dtype=q.dtype, generator=generator)
    q_lengths = ((64, 51, 5), (48, 64, 3))
    kv_lengths = ((64, 48, 60, 7), (56, 63, 64, 3))
    routes = (((0, 2, 3), (3, 1), (2,)), ((1, 2, 3), (), (1, 3)))

    def sizes(rows):
        return torch.tensor(rows, dtype=torch.int32, device=device)

    padded_routes = [
        [list(row) + [0] * (3 - len(row)) for row in batch] for batch in routes
    ]
    indices = sizes(padded_routes).unsqueeze(1).expand(-1, 8, -1, -1).contiguous()
    counts = (
        sizes([[len(row) for row in batch] for batch in routes])
        .unsqueeze(1)
        .expand(-1, 8, -1)
        .contiguous()
    )
    scale = 0.0625
    out = bsa_attn_sm120_blk64_deco_fwd(
        q,
        k,
        v,
        indices,
        counts,
        q_block_sizes=sizes(q_lengths),
        kv_block_sizes=sizes(kv_lengths),
        softmax_scale=scale,
    )
    actual, reference = [], []
    for batch, batch_routes in enumerate(routes):
        for tile, route in enumerate(batch_routes):
            start = 64 * tile
            end = start + q_lengths[batch][tile]
            block = out[batch, start:end]
            if not route:
                assert torch.count_nonzero(block) == 0
                continue
            rows = [slice(64 * j, 64 * j + kv_lengths[batch][j]) for j in route]
            keys = (
                torch.cat([k[batch, sl] for sl in rows])
                .float()
                .transpose(0, 1)
                .repeat_interleave(4, dim=0)
            )
            values = (
                torch.cat([v[batch, sl] for sl in rows])
                .float()
                .transpose(0, 1)
                .repeat_interleave(4, dim=0)
            )
            query = q[batch, start:end].float().transpose(0, 1)
            expected = (
                torch.softmax((query @ keys.transpose(-2, -1)) * scale, dim=-1) @ values
            )
            reference.append(expected.transpose(0, 1).reshape(-1))
            actual.append(block.float().reshape(-1))

    expected = torch.cat(reference)
    observed = torch.cat(actual)
    assert torch.isfinite(observed).all()
    assert (
        torch.linalg.vector_norm(observed - expected)
        / torch.linalg.vector_norm(expected)
        < 0.10
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DeCo Q64 requires SM120",
)
def test_deco_blk64_gqa_cached_direct_parity():
    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import bsa_attn_sm120_blk64_deco_fwd

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(57)
    q = torch.randn(
        (1, 64, 4, 128), device=device, dtype=torch.bfloat16, generator=generator
    )
    k = torch.randn(
        (1, 401 * 64, 1, 128), device=device, dtype=q.dtype, generator=generator
    )
    v = torch.randn(k.shape, device=device, dtype=q.dtype, generator=generator)
    indices = (
        torch.arange(401, dtype=torch.int32, device=device)
        .view(1, 1, 1, 401)
        .expand(1, 4, 1, 401)
    )
    counts = torch.full((1, 4, 1), 400, device=device, dtype=torch.int32)
    cached = bsa_attn_sm120_blk64_deco_fwd(
        q, k, v, indices[..., :400].contiguous(), counts
    )
    direct = bsa_attn_sm120_blk64_deco_fwd(q, k, v, indices.contiguous(), counts)
    assert torch.isfinite(cached).all()
    assert torch.equal(cached.view(torch.uint8), direct.view(torch.uint8))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DeCo Q64 requires SM120",
)
@pytest.mark.parametrize(
    ("pv_mass_skip", "skip_v_mean"), [(True, False), (False, True), (True, True)]
)
def test_deco_blk64_mha_flags(pv_mass_skip, skip_v_mean):
    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import bsa_attn_sm120_blk64_deco_fwd

    q = torch.zeros((1, 128, 1, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    v = torch.empty_like(q)
    v[:, :64] = 0.5
    v[:, 64:] = -0.25
    indices = torch.tensor([[[[0, 1], [1, 0]]]], device=q.device, dtype=torch.int32)
    counts = torch.full((1, 1, 2), 2, device=q.device, dtype=torch.int32)
    o = bsa_attn_sm120_blk64_deco_fwd(
        q,
        k,
        v,
        indices,
        counts,
        pv_mass_skip=pv_mass_skip,
        skip_v_mean_compensation=skip_v_mean,
    )
    torch.testing.assert_close(o, torch.full_like(o, 0.125), atol=0.012, rtol=0)
