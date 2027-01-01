# SPDX-License-Identifier: Apache-2.0
import math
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

    default_scale = 1 / math.sqrt(q.shape[-1])
    bsa_attn_sm120_blk64_deco_fwd(
        q, k, v, indices, counts, softmax_scale=default_scale, **opts
    )
    assert torch.equal(out.view(torch.uint8), eager.view(torch.uint8))
    with pytest.raises(ValueError, match="MHA requires the default scale"):
        bsa_attn_sm120_blk64_deco_fwd(
            q, k, v, indices, counts, softmax_scale=default_scale * 1.01, **opts
        )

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
@pytest.mark.parametrize(
    ("pv_mass_skip", "skip_v_mean_compensation"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_deco_blk64_gqa_batched_multiblock_reference(
    pv_mass_skip, skip_v_mean_compensation
):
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
        pv_mass_skip=pv_mass_skip,
        skip_v_mean_compensation=skip_v_mean_compensation,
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
@pytest.mark.parametrize(
    ("pv_mass_skip", "skip_v_mean_compensation"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_deco_blk64_gqa_cached_direct_parity(pv_mass_skip, skip_v_mean_compensation):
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
    options = dict(
        pv_mass_skip=pv_mass_skip,
        skip_v_mean_compensation=skip_v_mean_compensation,
    )
    cached = bsa_attn_sm120_blk64_deco_fwd(
        q, k, v, indices[..., :400].contiguous(), counts, **options
    )
    direct = bsa_attn_sm120_blk64_deco_fwd(
        q, k, v, indices.contiguous(), counts, **options
    )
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


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DeCo Q64 requires SM120",
)
@pytest.mark.parametrize(
    ("pv_mass_skip", "skip_v_mean", "nonfused"),
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (False, False, True),
    ],
)
def test_deco_blk64_mha_multiblock_reference(
    pv_mass_skip, skip_v_mean, nonfused, monkeypatch
):
    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import bsa_attn_sm120_blk64_deco_fwd
    from flashinfer.experimental.deco_bsa_q64.prep import chain

    if nonfused:
        # At B=H=1 the minimum 16 spare CTAs exceed this budget.
        monkeypatch.setattr(chain, "num_sms", lambda device: 16)

    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(61)
    shape = (1, 256, 1, 128)
    q = torch.randn(shape, device=device, dtype=torch.bfloat16, generator=rng) * 0.125
    k = torch.randn(shape, device=device, dtype=q.dtype, generator=rng) * 0.125
    v = torch.randn(shape, device=device, dtype=q.dtype, generator=rng) * 0.125
    q[0, :, 0, 0] = torch.linspace(-3, 3, 64, device=device).repeat(4)
    key_signals = torch.tensor([-4.0, -3.0, 4.0, 3.0], device=device, dtype=q.dtype)
    k[0, :, 0, 0] = key_signals.repeat_interleave(64)
    value_offsets = torch.tensor([0.8, 0.5, -0.6, -0.3], device=device, dtype=q.dtype)
    v += value_offsets.repeat_interleave(64).view(1, -1, 1, 1)

    routes = torch.tensor([[0, 2], [1, 3], [2, 0], [3, 1]], device=device)
    indices = routes.to(torch.int32).view(1, 1, 4, 2)
    counts = torch.full((1, 1, 4), 2, device=device, dtype=torch.int32)
    sinks = torch.tensor([2.0], device=device)
    out = bsa_attn_sm120_blk64_deco_fwd(
        q,
        k,
        v,
        indices,
        counts,
        sinks=sinks,
        pv_mass_skip=pv_mass_skip,
        skip_v_mean_compensation=skip_v_mean,
    )

    key_rows = (routes[..., None] * 64 + torch.arange(64, device=device)).flatten(1)
    query = q[0, :, 0].float().view(4, 64, 128)
    keys = k[0, key_rows, 0].float()
    values = v[0, key_rows, 0].float()
    logits = (query @ keys.transpose(-2, -1)) * (128**-0.5)
    logits = torch.cat((logits, sinks.expand(4, 64, 1)), dim=-1)
    expected = torch.softmax(logits, dim=-1)[..., :-1] @ values
    actual = out[0, :, 0].float().view_as(expected)
    assert torch.isfinite(actual).all()
    relative_l2 = torch.linalg.vector_norm(
        actual - expected
    ) / torch.linalg.vector_norm(expected)
    assert relative_l2 < 0.16


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DeCo Q64 requires SM120",
)
@pytest.mark.parametrize("sink", [88.0, 102.0])
def test_deco_blk64_mha_large_sink(sink):
    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import bsa_attn_sm120_blk64_deco_fwd

    q = torch.zeros((1, 128, 1, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.full_like(q, 4096)
    indices = torch.tensor([0, 1], device=q.device, dtype=torch.int32).expand(
        1, 1, 2, 2
    )
    counts = torch.full((1, 1, 2), 2, device=q.device, dtype=torch.int32)
    sinks = torch.tensor([sink], device=q.device)
    out = bsa_attn_sm120_blk64_deco_fwd(
        q, q, v, indices.contiguous(), counts, sinks=sinks
    )
    logits = torch.cat((torch.zeros(128, device=q.device), sinks))
    expected = (torch.softmax(logits.double(), dim=-1)[:-1].sum() * 4096).float()
    torch.testing.assert_close(out.float(), expected.expand_as(out), rtol=0.08, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DeCo Q64 requires SM120",
)
def test_deco_blk64_mha_rejects_index_cache_beyond_device_limit(monkeypatch):
    from types import SimpleNamespace

    from flashinfer.experimental.deco_bsa_q64.cutedsl.launch import run
    from flashinfer.experimental.deco_bsa_q64.cutedsl.layout import (
        INDEX_BYTES,
        SMEM_BYTES,
    )

    q4 = torch.empty((1, 128, 1, 128), device="cuda", dtype=torch.uint8)
    indices = torch.zeros((1, 1, 2, 1), device=q4.device, dtype=torch.int32)
    counts = torch.ones((1, 1, 2), device=q4.device, dtype=torch.int32)
    properties = SimpleNamespace(
        shared_memory_per_block_optin=SMEM_BYTES + INDEX_BYTES - 1
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)
    with pytest.raises(ValueError, match="per-block shared memory"):
        run({"q4": q4}, None, indices, counts)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DeCo Q64 requires SM120",
)
def test_deco_blk64_gqa_contiguous_qk_with_unaligned_storage_offset():
    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import bsa_attn_sm120_blk64_deco_fwd

    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(63)

    def input_view(heads):
        storage = torch.randn(
            1 + 128 * heads * 128, device=device, dtype=torch.bfloat16, generator=rng
        )
        view = storage[1:].view(1, 128, heads, 128)
        assert view.is_contiguous() and view.data_ptr() % 16 == 2
        return view

    q, k = input_view(4), input_view(1)
    v = torch.randn(k.shape, device=device, dtype=k.dtype, generator=rng)
    indices = torch.tensor([0, 1], device=device, dtype=torch.int32)
    indices = indices.expand(1, 4, 2, 2).contiguous()
    counts = torch.full((1, 4, 2), 2, device=device, dtype=torch.int32)
    expected = bsa_attn_sm120_blk64_deco_fwd(q.clone(), k.clone(), v, indices, counts)
    out = bsa_attn_sm120_blk64_deco_fwd(q, k, v, indices, counts)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DeCo Q64 requires SM120",
)
def test_deco_blk64_gqa_t800_drops_nonzero_pv():
    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import bsa_attn_sm120_blk64_deco_fwd

    device = torch.device("cuda")
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(513)
    q = (
        torch.randn((1, 64, 4, 128), generator=generator, device=device, dtype=dtype)
        * 0.05
    )
    k = (
        torch.randn((1, 128, 1, 128), generator=generator, device=device, dtype=dtype)
        * 0.05
    )
    q[..., :8] += 2.0
    k[:, :64, :, :8] += 2.5
    k[:, 64:, :, :8] -= 2.5
    # A nonzero V storage offset also exercises the vector-load alignment
    # requirement on the raw and centered encoding paths.
    v = torch.empty(128 * 128 + 1, device=device, dtype=dtype)[1:].view(1, 128, 1, 128)
    v[:, :64].fill_(0.25)
    v[:, 64:].fill_(4.0)
    ids = torch.tensor([0, 1], dtype=torch.int32, device=device)
    ids = ids.view(1, 1, 1, 2).expand(1, 4, 1, 2).contiguous()
    counts = torch.full(ids.shape[:-1], 2, dtype=torch.int32, device=device)

    for skip_mean in (False, True):
        outputs = [
            bsa_attn_sm120_blk64_deco_fwd(
                q,
                k,
                v,
                ids,
                counts,
                pv_mass_skip=skip_pv,
                skip_v_mean_compensation=skip_mean,
            )
            for skip_pv in (False, True)
        ]
        assert all(torch.isfinite(x).all() for x in outputs)
        assert not torch.equal(*outputs)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="DeCo Q64 requires SM120",
)
@pytest.mark.parametrize(
    ("length_mode", "pv_mass_skip", "skip_v_mean_compensation"),
    [
        ("full", False, False),
        ("prefix", False, True),
        ("blocked", True, False),
        ("blocked", True, True),
        ("full", True, True),
    ],
)
def test_deco_blk64_gqa_graph_replays_with_new_qkv(
    length_mode, pv_mass_skip, skip_v_mean_compensation
):
    from flashinfer.cute_dsl.sparse.bsa_deco_sm120 import (
        bsa_attn_sm120_blk64_deco_fwd,
        prepare_deco_gqa_block_plan,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=device).manual_seed(192)
    batch, sq, sk, hq, hkv = 1, 133, 221, 4, 1

    def make_qkv():
        return tuple(
            torch.randn(shape, device=device, dtype=torch.bfloat16, generator=rng)
            for shape in (
                (batch, sq, hq, 128),
                (batch, sk, hkv, 128),
                (batch, sk, hkv, 128),
            )
        )

    q, k, v = make_qkv()
    next_qkv = make_qkv()
    indices = torch.tensor(
        [[[[0, 1, 2], [1, 0, 2], [2, 0, 1]]]], device=device, dtype=torch.int32
    )
    indices = indices.expand(batch, hq, 3, 3).contiguous()
    counts = torch.tensor([3, 2, 3], device=device, dtype=torch.int32)
    counts = counts.view(1, 1, 3).expand(batch, hq, 3).contiguous()
    tokens = torch.arange(sq, device=device)
    options = dict(
        pv_mass_skip=pv_mass_skip,
        skip_v_mean_compensation=skip_v_mean_compensation,
        softmax_scale=0.11,
    )
    eager_options = options.copy()
    if length_mode == "prefix":
        options["valid_tokens"] = eager_options["valid_tokens"] = 130
        valid = tokens < 130
    elif length_mode == "blocked":
        qs = torch.tensor([64, 51, 3], device=device, dtype=torch.int32)
        ks = torch.tensor([60, 64, 57, 12], device=device, dtype=torch.int32)
        options["gqa_block_plan"] = prepare_deco_gqa_block_plan(
            q, k, q_block_sizes=qs, kv_block_sizes=ks
        )
        eager_options.update(q_block_sizes=qs, kv_block_sizes=ks)
        valid = tokens % 64 < qs[tokens // 64]
    else:
        valid = tokens < sq

    out = torch.empty_like(q)
    bsa_attn_sm120_blk64_deco_fwd(q, k, v, indices, counts, out=out, **options)
    eager_first = out[:, valid].clone()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bsa_attn_sm120_blk64_deco_fwd(q, k, v, indices, counts, out=out, **options)
    graph.replay()
    assert torch.equal(out[:, valid], eager_first)

    for captured, new in zip((q, k, v), next_qkv, strict=True):
        captured.copy_(new)
    graph.replay()
    result = out[:, valid].clone()
    eager_next = bsa_attn_sm120_blk64_deco_fwd(
        *next_qkv, indices, counts, **eager_options
    )[:, valid]
    assert not torch.equal(result, eager_first)
    assert torch.equal(result, eager_next)
