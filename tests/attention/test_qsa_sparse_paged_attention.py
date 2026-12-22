"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import math

import pytest
import torch

import flashinfer
from flashinfer.sparse import (
    _QSA_FORMATS,
    _qsa_num_splits,
    _qsa_resident_ctas,
    qsa_sparse_paged_attention,
)
from flashinfer.utils import get_compute_capability

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda"))[0] not in (8, 9, 12),
    reason="QSA attention runs on SM80 through SM90 and SM12x",
)
FORMATS = (torch.uint8, torch.float8_e4m3fn, torch.bfloat16)  # NVFP4, FP8, BF16

HEAD_DIM = 256
PAGE_SIZE = 16
WIDTH = 2051  # Qwen QSA selection width: budget 2048 + compress ratio 4 - 1
NUM_REQUESTS, TABLE_WIDTH = 3, 160
NUM_BLOCKS = NUM_REQUESTS * TABLE_WIDTH + 20
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _dequant(data, sf, scale):
    lut = torch.tensor(_E2M1 + [-x for x in _E2M1], device=data.device)
    values = torch.stack((lut[(data & 15).long()], lut[(data >> 4).long()]), -1)
    return values.flatten(-2) * sf.float().repeat_interleave(16, -1) * scale


def _make_cache(num_kv_heads, layout, seed, kv_dtype):
    """Quantize random K/V into every slot (NVFP4 with its writer, using one buffer of
    [data | scales] rows per side like a packed vLLM page). Returns the kernel's
    [blocks, tokens, heads, *] views, the block scales (None unless NVFP4), the global
    scales and the dequantized cache."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    slots = NUM_BLOCKS * PAGE_SIZE
    k, v = (
        scale * torch.randn(slots, num_kv_heads, HEAD_DIM, device="cuda", generator=gen)
        for scale in (1.0, 3.0)
    )
    k, v = k.bfloat16(), v.bfloat16()
    dims = (num_kv_heads, PAGE_SIZE) if layout == "HND" else (PAGE_SIZE, num_kv_heads)
    if kv_dtype != torch.uint8:
        scales = (1.0, 1.0)
        if kv_dtype == torch.float8_e4m3fn:
            scales = tuple(x.abs().max().item() / 448 for x in (k, v))
        kv = torch.empty(NUM_BLOCKS, 2, *dims, HEAD_DIM, dtype=kv_dtype, device="cuda")
        for i, (x, scale) in enumerate(zip((k, v), scales, strict=True)):
            x = (
                (x.float() / scale)
                .to(kv_dtype)
                .view(NUM_BLOCKS, PAGE_SIZE, -1, HEAD_DIM)
            )
            kv[:, i].copy_(x.transpose(1, 2) if layout == "HND" else x)
        data = tuple(kv[:, i] for i in range(2))
        if layout == "HND":
            data = tuple(x.transpose(1, 2) for x in data)
        deq = tuple(x.float() * scale for x, scale in zip(data, scales, strict=True))
        return data, (None, None), scales, deq
    row_bytes = HEAD_DIM // 2 + HEAD_DIM // 16
    kv = torch.empty(NUM_BLOCKS, 2, *dims, row_bytes, dtype=torch.uint8, device="cuda")
    data = tuple(kv[:, i, ..., : HEAD_DIM // 2] for i in range(2))
    sf = tuple(
        kv[:, i, ..., HEAD_DIM // 2 :].view(torch.float8_e4m3fn) for i in range(2)
    )
    scales = tuple(x.abs().max().item() / (6 * 448) for x in (k, v))
    flashinfer.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
        k, v, torch.arange(slots, device="cuda"), data, sf, *scales, kv_layout=layout
    )
    if layout == "HND":
        data, sf = (tuple(x.transpose(1, 2) for x in pair) for pair in (data, sf))
    deq = tuple(_dequant(*args) for args in zip(data, sf, scales, strict=True))
    return data, sf, scales, deq


def _make_selection(rows, seed):
    gen = torch.Generator().manual_seed(seed)
    table = torch.randperm(NUM_BLOCKS, generator=gen)[: NUM_REQUESTS * TABLE_WIDTH]
    table = table.view(NUM_REQUESTS, TABLE_WIDTH).int()
    table[0, 1::5] = -1  # unmapped pages
    table[1, 2] = NUM_BLOCKS + 5  # a block past the cache
    token_to_req = torch.randint(NUM_REQUESTS, (rows,), generator=gen).int()
    if rows > 3:
        token_to_req[3] = -1  # a row without a request
    # Tokens a little past the table, -1 entries, and counts full, 0, 1, then random.
    # Like vLLM's expand, every entry past a row's count is -1.
    indices = torch.randint(
        TABLE_WIDTH * PAGE_SIZE + 64, (rows, WIDTH + 1), generator=gen
    )
    indices[:, ::7] = -1
    if rows > 2:
        indices[2, 0] = 5  # the count-1 row selects one real token (page 0 is mapped)
    counts = torch.randint(WIDTH + 1, (rows,), generator=gen)
    counts[:3] = torch.tensor([WIDTH, 0, 1])[:rows]
    indices[:, :WIDTH][torch.arange(WIDTH) >= counts[:, None]] = -1
    indices[:, -1] = counts
    return table.cuda(), token_to_req.cuda(), indices.int().cuda()


def _ulp(x, dtype=torch.bfloat16):
    """BF16 or FP16 spacing at |x|, and 0 at 0."""
    bits = 8 if dtype == torch.bfloat16 else 11
    ulp = torch.ldexp(torch.ones_like(x), torch.frexp(x)[1] - bits)
    return (ulp if dtype == torch.bfloat16 else ulp.clamp(min=2**-24)) * (x != 0)


def _reference(q, cache, selection, gate, num_splits, kv_dtype, chunk=64):
    """Float64 references, row chunk by row chunk.

    contract: the kernel's arithmetic -- tiles walked per split with an online softmax, P
    rounded to the PV operand type (FP16 for FP8, BF16 otherwise), LSE merge, BF16 rounding,
    FP32 gate, BF16 output -- and a worst-case bound on how far one-ulp P rounding, FP32
    scores (with exp2.approx), FP32 accumulation and the two output roundings can move the
    kernel from it.
    exact: softmax attention times the gate, unrounded, and sum_n p_n |v_n| times the gate.
    """
    k_deq, v_deq = cache[3]
    table, token_to_req, indices = selection
    num_kv_heads = k_deq.shape[2]
    log2_scale = math.log2(math.e) / math.sqrt(HEAD_DIM)
    tile_tokens = _QSA_FORMATS[kv_dtype][1]
    p_dtype = torch.float16 if kv_dtype == torch.float8_e4m3fn else torch.bfloat16
    num_tiles = math.ceil(WIDTH / tile_tokens)
    parts = []
    for r0 in range(0, q.shape[0], chunk):
        token = indices[r0 : r0 + chunk, :WIDTH].long()
        req = token_to_req[r0 : r0 + chunk].long()
        page = token.clamp(min=0) // PAGE_SIZE
        block = table[
            req.clamp(0, NUM_REQUESTS - 1)[:, None], page.clamp(max=TABLE_WIDTH - 1)
        ]
        valid = ((req >= 0) & (req < NUM_REQUESTS))[:, None] & (token >= 0)
        valid &= (page < TABLE_WIDTH) & (block >= 0) & (block < NUM_BLOCKS)
        slot = (block.long().clamp(0, NUM_BLOCKS - 1), token.clamp(min=0) % PAGE_SIZE)
        k, v = (
            x[slot].double() for x in (k_deq, v_deq)
        )  # [rows, width, kv_heads, dim]
        qd = q[r0 : r0 + chunk].double().unflatten(1, (num_kv_heads, -1))
        mask = valid[:, None, None]
        s = torch.einsum("rhgd,rwhd->rhgw", qd, k) * log2_scale
        s_abs = (torch.einsum("rhgd,rwhd->rhgw", qd.abs(), k.abs()) * mask).amax(-1)
        s = s.masked_fill(~mask, -1e20)
        e = torch.exp2(s - s.amax(-1, keepdim=True)) * mask
        p = e / e.sum(-1, keepdim=True).clamp(min=1e-300)
        exact = torch.einsum("rhgw,rwhd->rhgd", p, v)
        bound = torch.einsum("rhgw,rwhd->rhgd", p, v.abs())
        splits = []
        for split in range(num_splits):
            m = torch.full(s.shape[:-1], -1e20, dtype=s.dtype, device=s.device)
            l, acc, flip = torch.zeros_like(m), 0.0, 0.0
            for tile in range(split, num_tiles, num_splits):
                cols = slice(tile_tokens * tile, tile_tokens * (tile + 1))
                m_new = torch.maximum(m, s[..., cols].amax(-1))
                pt = torch.exp2(s[..., cols] - m_new[..., None]) * mask[..., cols]
                pb = pt.to(p_dtype).double()
                alpha = torch.exp2(m - m_new)[..., None]
                acc = acc * alpha + torch.einsum("rhgw,rwhd->rhgd", pb, v[:, cols])
                flip = flip * alpha + torch.einsum(
                    "rhgw,rwhd->rhgd", _ulp(pb, p_dtype), v[:, cols].abs()
                )
                l, m = l * alpha[..., 0] + pt.sum(-1), m_new
            lse = torch.where(l > 0, m + torch.log2(l), -math.inf)[..., None]
            splits.append((acc / l[..., None], flip / l[..., None], lse))
        out, flip, lse = (
            torch.stack(x).nan_to_num(0) for x in zip(*splits, strict=True)
        )
        weight = torch.where(lse > -math.inf, torch.exp2(lse - lse.amax(0)), 0.0)
        weight = (weight / weight.sum(0).clamp(min=1e-300)).nan_to_num(0)
        # Relative error of each P: twice the FP32 score error bound, plus exp2.approx.
        eps_p = 2 * HEAD_DIM * 2**-23 * math.log(2) * s_abs * log2_scale + 2**-21
        parts.append(
            (
                (weight * out).sum(0),
                (weight * flip).sum(0),
                eps_p[..., None],
                exact,
                bound,
            )
        )
    pre, flip, eps_p, exact, bound = (
        torch.cat(x).flatten(1, 2) for x in zip(*parts, strict=True)
    )
    sigma = torch.sigmoid(gate.float())
    rounded = pre.float().bfloat16()
    contract = (rounded.float() * sigma).bfloat16().double()
    sigma = sigma.double()
    tolerance = (
        sigma * (2 * _ulp(rounded.double()) + flip)
        + sigma * (2 * eps_p + 2 * WIDTH * 2**-23) * bound
        + _ulp(contract)
    )
    return contract, tolerance, exact * sigma, bound * sigma


def _run(q, cache, selection, gate, out=None):
    data, sf, (k_scale, v_scale), _ = cache
    table, token_to_req, indices = selection
    return qsa_sparse_paged_attention(
        q,
        data[0],
        data[1],
        indices,
        table,
        token_to_req,
        False,
        out,
        k_scale,
        v_scale,
        output_gate=gate,
        k_sf=sf[0],
        v_sf=sf[1],
        backend="default",
    )


def _inputs(rows, num_qo_heads, num_kv_heads, layout, seed, kv_dtype=torch.uint8):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q, gate = (
        torch.randn(
            rows, num_qo_heads, HEAD_DIM, device="cuda", generator=gen
        ).bfloat16()
        for _ in range(2)
    )
    # q and the cache draw from the same seed on purpose: some q rows then equal a cached
    # K and their attention collapses onto that token, which stresses small probabilities.
    cache = _make_cache(num_kv_heads, layout, seed, kv_dtype)
    return q, cache, _make_selection(rows, seed), gate


# rows x kv_heads of 2 to 4096 cover many to one splits; groups 12, 16, 1.
@pytest.mark.parametrize("kv_dtype", FORMATS)
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize(
    "rows,num_qo_heads,num_kv_heads",
    [
        (1, 24, 2),
        (8, 24, 2),
        (16, 24, 2),
        (64, 24, 2),
        (2048, 24, 2),
        (4, 16, 1),
        (4, 2, 2),
    ],
)
def test_matches_reference(kv_dtype, layout, rows, num_qo_heads, num_kv_heads):
    q, cache, selection, gate = _inputs(
        rows, num_qo_heads, num_kv_heads, layout, rows, kv_dtype
    )
    out = _run(q, cache, selection, gate).double()
    kv_format, tile_tokens = _QSA_FORMATS[kv_dtype]
    num_splits = _qsa_num_splits(
        rows,
        num_kv_heads,
        math.ceil(WIDTH / tile_tokens),
        kv_format,
        _qsa_resident_ctas(q.device.index, kv_format),
    )
    contract, tolerance, exact, bound = _reference(
        q, cache, selection, gate, num_splits, kv_dtype
    )
    assert ((out - contract).abs() <= tolerance).all()
    # Accuracy limit against exact attention; validated empirically, not a proven bound.
    assert ((out - exact).abs() / bound.clamp(min=1e-12)).max().item() <= 2**-6
    if rows > 2:
        assert not out[1].any() and out[2].any()  # count 0; count 1 with a real token


@pytest.mark.parametrize("kv_dtype", FORMATS)
def test_cuda_graph_replay(kv_dtype):
    q, cache, selection, gate = _inputs(8, 24, 2, "HND", 7, kv_dtype)
    out = torch.empty_like(q)
    _run(q, cache, selection, gate, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(q, cache, selection, gate, out)
    for dst, src in zip(selection, _make_selection(8, 8), strict=True):
        dst.copy_(src)
    q.copy_(torch.randn_like(q))
    graph.replay()
    torch.testing.assert_close(out, _run(q, cache, selection, gate), rtol=0, atol=0)


def test_rejects_invalid_inputs():
    q, cache, selection, gate = _inputs(4, 24, 2, "NHD", 0)
    (k_data, v_data), (k_sf, v_sf), (k_scale, v_scale), _ = cache
    table, token_to_req, indices = selection
    args = dict(
        q=q,
        k_cache=k_data,
        v_cache=v_data,
        logical_indices=indices,
        block_table=table,
        token_to_req=token_to_req,
        use_prefill_config=False,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=gate,
        k_sf=k_sf,
        v_sf=v_sf,
    )
    misaligned = torch.empty(q.numel() + 1, dtype=q.dtype, device="cuda")[1:].view(
        q.shape
    )
    wide_group = torch.zeros(4, 48, HEAD_DIM, dtype=q.dtype, device="cuda")
    fp8 = torch.zeros(*k_data.shape[:3], HEAD_DIM, device="cuda").to(
        torch.float8_e4m3fn
    )
    for change in (
        {"q": q.half()},
        {"q": q[..., :128]},
        {"q": misaligned},
        {"q": wide_group, "output_gate": torch.zeros_like(wide_group)},
        {"k_cache": k_data.view(torch.int8)},
        {"v_sf": v_sf[..., :8]},
        {"logical_indices": indices[:, :1]},
        {"logical_indices": indices.long()},
        {"token_to_req": token_to_req[:-1]},
        {"k_scale": None},
        {"output_gate": gate.half()},
        {"k_sf": None},
        {"k_cache": k_data.view(fp8.dtype), "v_cache": v_data.view(fp8.dtype)},
        {"k_cache": fp8, "v_cache": fp8},
        {"k_cache": fp8, "v_cache": fp8, "k_sf": None, "v_sf": None, "k_scale": None},
    ):
        with pytest.raises(ValueError):
            qsa_sparse_paged_attention(**{**args, **change}, backend="default")


@pytest.mark.parametrize("kv_dtype", FORMATS)
@pytest.mark.parametrize("rows", [1, 512])
def test_ungated_paged_attention(rows, kv_dtype):
    # Identity sigmoid tests both the split merge and the direct store against
    # the gated implementation, which is independently checked in FP64 above.
    q, cache, selection, gate = _inputs(rows, 24, 2, "NHD", 42, kv_dtype)
    expected = _run(q, cache, selection, gate.fill_(float("inf")))
    actual = _run(q, cache, selection, None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("kv_dtype", FORMATS)
def test_direct_slot_table_with_logical_lengths(kv_dtype):
    q, cache, selection, gate = _inputs(8, 24, 2, "NHD", 3, kv_dtype)
    data, sf, scales, _ = cache
    table, req, counted = selection
    offsets = torch.arange(PAGE_SIZE, dtype=torch.int32, device=q.device)
    slots = (table.unsqueeze(-1) * PAGE_SIZE + offsets).flatten(1)
    lengths = torch.tensor(
        [1000, 0, 6, 30, 10, 4096, 1, 237], dtype=torch.int32, device=q.device
    )
    positions = counted[:, :-1]
    masked = counted.clone()
    masked[:, :-1].masked_fill_(positions >= lengths[:, None], -1)
    expected = _run(q, cache, (table, req, masked), gate.fill_(float("inf")))

    def pages(t):
        return t.flatten(0, 1).unsqueeze(1) if t is not None else None

    actual = qsa_sparse_paged_attention(
        q,
        pages(data[0]),
        pages(data[1]),
        positions,
        slots,
        req,
        False,
        k_scale=scales[0],
        v_scale=scales[1],
        k_sf=pages(sf[0]),
        v_sf=pages(sf[1]),
        seq_lens=lengths,
        output_gate=None,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows,kv_heads",
    [
        (1, 1),
        (8, 1),
        (128, 1),
        (256, 1),
        (1, 2),
        (2, 2),
        (3, 2),
        (4, 2),
        (8, 2),
        (128, 2),
        (320, 1),
        (512, 2),
        (1024, 1),
        (1024, 2),
    ],
)
def test_slot_table_nvfp4_graph_replay(rows, kv_heads):
    q, cache, selection, _ = _inputs(rows, 12 * kv_heads, kv_heads, "NHD", 9)
    data, sf, scales, _ = cache
    table, req, counted = selection
    offsets = torch.arange(PAGE_SIZE, dtype=torch.int32, device=q.device)
    slots = (table.unsqueeze(-1) * PAGE_SIZE + offsets).flatten(1)
    positions = counted[:, :-1]
    lengths = torch.full_like(req, 129)
    k, v, ks, vs = (t.flatten(0, 1).unsqueeze(1) for t in (*data, *sf))

    def run():
        return qsa_sparse_paged_attention(
            q,
            k,
            v,
            positions,
            slots,
            req,
            False,
            k_scale=scales[0],
            v_scale=scales[1],
            k_sf=ks,
            v_sf=vs,
            seq_lens=lengths,
            output_gate=None,
        )

    before = run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    lengths.zero_()
    graph.replay()
    assert not actual.count_nonzero().item()
    lengths.fill_(129)
    graph.replay()
    torch.testing.assert_close(actual, before, rtol=0, atol=0)
    # Reuse the captured tensors with new selection holes and a partial final tile.
    positions.fill_(-1)
    positions[:, -3:] = 0
    req.zero_()
    slots[:, 0] = 0
    expected = run()
    graph.replay()
    assert expected.count_nonzero().item()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="seq_lens"):
        qsa_sparse_paged_attention(
            q,
            k,
            v,
            positions,
            slots,
            req,
            False,
            k_scale=scales[0],
            v_scale=scales[1],
            k_sf=ks,
            v_sf=vs,
            seq_lens=lengths[:-1],
            output_gate=None,
        )


@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize("rows", [8, 319, 320, 512, 1023, 1024, 1025, 2049])
def test_slot_table_nvfp4_sm120_query_alignment(kv_heads, rows):
    """Check vector-load eligibility, trailing holes and the last 3 columns."""
    q, cache, selection, _ = _inputs(rows, 12 * kv_heads, kv_heads, "NHD", 724)
    data, sf, scales, _ = cache
    table, req, counted = selection
    offsets = torch.arange(PAGE_SIZE, dtype=torch.int32, device=q.device)
    slots = (table.unsqueeze(-1) * PAGE_SIZE + offsets).flatten(1)
    positions = counted[:, :-1].contiguous()
    positions[::5] = -1
    positions[1::5, 2048:] = 0
    positions[2::5, 1:] = -1
    lengths = torch.full_like(req, TABLE_WIDTH * PAGE_SIZE)
    lengths[::7] = 0
    k, v, ks, vs = (t.flatten(0, 1).unsqueeze(1) for t in (*data, *sf))

    def run(query):
        return qsa_sparse_paged_attention(
            query,
            k,
            v,
            positions,
            slots,
            req,
            False,
            k_scale=scales[0],
            v_scale=scales[1],
            k_sf=ks,
            v_sf=vs,
            seq_lens=lengths,
            output_gate=None,
            backend="default",
        )

    # A four-element BF16 offset is legal for the default 8-byte loads.
    # It must never dispatch a vectorized 16-byte query load.
    n = q.numel()
    storage = q.new_empty(n + 4)
    unaligned = storage[4:].view_as(q).copy_(q)
    padded = q.new_empty(rows, q.stride(0) + 4)[:, :-4].view_as(q).copy_(q)
    assert unaligned.data_ptr() % 16 == 8 and padded.stride(0) % 8 == 4
    expected = run(unaligned)
    assert torch.isfinite(expected).all()
    assert not expected[::5].count_nonzero()
    assert not expected[::7].count_nonzero()
    for query in (q, padded):
        torch.testing.assert_close(run(query), expected, atol=0, rtol=0)


@pytest.mark.parametrize("kv_heads", [1, 2])
def test_slot_table_nvfp4_sm120_ballot_masks(kv_heads):
    """Compare all 16-bit gather masks to the generic NVFP4 path."""
    rows = 1024
    q, cache, _, _ = _inputs(rows, 12 * kv_heads, kv_heads, "NHD", 763)
    data, sf, scales, _ = cache
    k, v, ks, vs = (t.flatten(0, 1).unsqueeze(1).contiguous() for t in (*data, *sf))
    assert q.data_ptr() % 16 == 0 and q.stride(0) % 8 == 0

    def ids(n):
        return torch.arange(n, device=q.device, dtype=torch.int32)

    # Each warp owns 16 keys. Exercise all 65536 masks twice, once via
    # selection holes and once via invalid slot IDs, in opposite order.
    masks = ids(1 << 16).view(rows, 64, 1)
    live = ((masks >> ids(16)) & 1).bool().view(rows, 1024)
    positions = ids(WIDTH).repeat(rows, 1)
    positions[:, :1024].masked_fill_(~live, -1)
    positions[:, 1024:2048].masked_fill_(~live.flip(0), WIDTH)
    slots = ids(WIDTH + 1).repeat(2, 1)
    slots[0, -1], slots[1, -1] = -1, k.size(0)
    # Include all eight possible tails in the last, partial tile.
    tail = ((ids(rows)[:, None] >> ids(3)) & 1).bool()
    positions[:, 2048:].masked_fill_(~tail, -1)
    req = ids(rows) % 2
    lengths = torch.full_like(req, slots.size(1))

    def run(query):
        return qsa_sparse_paged_attention(
            query,
            k,
            v,
            positions,
            slots,
            req,
            False,
            k_scale=scales[0],
            v_scale=scales[1],
            k_sf=ks,
            v_sf=vs,
            seq_lens=lengths,
            output_gate=None,
            backend="default",
        )

    # Force the same logical tensor down the generic (8-byte aligned) path.
    ref = q.new_empty(q.numel() + 4)[4:].view_as(q).copy_(q)
    assert ref.data_ptr() % 16 == 8
    expected = run(ref)
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(run(q), expected, atol=0, rtol=0)


@pytest.mark.parametrize("rows,width", [(8, 2054), (24, 2051), (8, 2053), (8, 2055)])
def test_nvfp4_speculative_slot_table(rows, width):
    """Exercise the full draft tail and four-split verification through graph replay."""
    q, cache, selection, _ = _inputs(rows, 24, 2, "NHD", 724)
    data, sf, scales, _ = cache
    table, req, _ = selection
    offsets = torch.arange(PAGE_SIZE, dtype=torch.int32, device=q.device)
    slots = (table.unsqueeze(-1) * PAGE_SIZE + offsets).flatten(1)
    slots[:, :6] = offsets[:6]
    slots[:, 6] = -1
    positions = torch.full((rows, width), -1, dtype=torch.int32, device=q.device)
    lengths = torch.full_like(req, 7)
    req.zero_()
    k, v, ks, vs = (x.flatten(0, 1).unsqueeze(1) for x in (*data, *sf))

    def run(query, indices):
        return qsa_sparse_paged_attention(
            query,
            k,
            v,
            indices,
            slots,
            req,
            False,
            k_scale=scales[0],
            v_scale=scales[1],
            k_sf=ks,
            v_sf=vs,
            seq_lens=lengths,
            output_gate=None,
            backend="default",
        )

    # Padding with holes keeps the split count and tile order, and forces the general path.
    reference = torch.full((rows, 2060), -1, dtype=torch.int32, device=q.device)
    storage = q.new_empty(q.numel() + 4)
    shifted = storage[4:].view_as(q).copy_(q)
    run(q, positions)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(q, positions)
    graph.replay()
    assert not actual.count_nonzero().item()

    for tail in range(1, width - 2048 + 1):
        positions.fill_(-1)
        positions[:, -tail] = tail % 6
        positions[1::3, 63] = 6
        positions[2::3, 64] = 7
        reference[:, :width].copy_(positions)
        expected = run(q, reference)
        graph.replay()
        assert expected.count_nonzero().item()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(run(shifted, positions), expected, atol=0, rtol=0)
    lengths.zero_()
    graph.replay()
    assert not actual.count_nonzero().item()


@pytest.mark.parametrize(
    "rows,offset", [(1024, 0), (1024, 1024), (1664, 1664), (2049, 0)]
)
def test_slot_table_nvfp4_sm120_causal_groups(rows, offset):
    """Replay dense groups, mixed requests and hidden non-finite scale bytes."""
    if get_compute_capability(torch.device("cuda")) != (12, 0):
        pytest.skip("Packed prefill requires SM120")
    q, cache, selection, _ = _inputs(rows, 24, 2, "NHD", 725)
    data, sf, scales, _ = cache
    table, req, _ = selection
    k, v, ks, vs = (t.flatten(0, 1).unsqueeze(1) for t in (*data, *sf))
    slots = (
        table.unsqueeze(-1) * PAGE_SIZE
        + torch.arange(PAGE_SIZE, device=q.device, dtype=torch.int32)
    ).flatten(1)
    req.zero_()
    columns = torch.arange(WIDTH, dtype=torch.int32, device=q.device)
    lengths = (
        offset + 1 + torch.arange(rows, device=q.device, dtype=torch.int32)
    ).clamp_max(2048)
    positions = torch.where(columns < lengths[:, None], columns, -1)
    ref = q.new_empty(q.numel() + 4)[4:].view_as(q).copy_(q)
    assert ref.data_ptr() % 16 == 8

    def run(query):
        return qsa_sparse_paged_attention(
            query,
            k,
            v,
            positions,
            slots,
            req,
            True,
            k_scale=scales[0],
            v_scale=scales[1],
            k_sf=ks,
            v_sf=vs,
            seq_lens=lengths,
            output_gate=None,
            backend="default",
        )

    run(q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(q)

    def compare():
        graph.replay()
        expected = run(ref)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    compare()
    # Mutate one member per group. Only groups still passing every check can share K/V.
    positions[1, -1] = 0
    lengths[6] = 1
    req[11] = 1
    positions[12, 2] = -1
    positions[16, 0] = 1
    positions[20, 8:10] = positions[20, 8:10].flip(0)
    req[25] = -1
    slots[0, offset + 30] = -1
    slots[0, offset + 31] = k.size(0)
    compare()
    # A later row can contain a V scale NaN that the first row must never read.
    slots[0, :offset] = 4 + torch.arange(offset, dtype=torch.int32, device=q.device)
    slots[0, offset : offset + 4] = torch.arange(4, dtype=torch.int32, device=q.device)
    positions[1, -1] = -1
    vs.view(torch.uint8)[1, 0, 0, 0] = 0x7F
    vs.view(torch.uint8)[2, 0, 1, 15] = 0xFF
    compare()
    assert torch.isfinite(actual[0]).all()
