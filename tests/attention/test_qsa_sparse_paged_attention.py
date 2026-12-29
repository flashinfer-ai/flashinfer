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

import functools
import hashlib
import math
from pathlib import Path

import pytest
import torch

import flashinfer
from flashinfer.jit import env as jit_env
from flashinfer.jit.core import current_compilation_context, gen_jit_spec
from flashinfer.sparse import (
    _QSA_FORMATS,
    _qsa_num_splits,
    _qsa_resident_ctas,
    _qsa_specialized_unservable_reason,
    qsa_sparse_paged_attention,
)
from flashinfer.utils import get_compute_capability

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda"))[0] not in (8, 9, 12),
    reason="QSA attention runs on SM80 through SM90 and SM12x",
)
# kv_row_scales (the fp8_ds_mla row) is served on compute capability 8.x.
requires_sm8x = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda"))[0] != 8,
    reason="kv_row_scales runs on SM80 through SM89",
)
FORMATS = (torch.uint8, torch.float8_e4m3fn, torch.bfloat16)  # NVFP4, FP8, BF16

HEAD_DIM = 256
PAGE_SIZE = 16
WIDTH = 2051  # Qwen QSA selection width: budget 2048 + compress ratio 4 - 1
NUM_REQUESTS, TABLE_WIDTH = 3, 160
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _geometry(page_size):
    """Block table width and block count: 2560 tokens per request at every page size."""
    table_width = TABLE_WIDTH * PAGE_SIZE // page_size
    return table_width, NUM_REQUESTS * table_width + 20


def _dequant(data, sf, scale):
    lut = torch.tensor(_E2M1 + [-x for x in _E2M1], device=data.device)
    values = torch.stack((lut[(data & 15).long()], lut[(data >> 4).long()]), -1)
    return values.flatten(-2) * sf.float().repeat_interleave(16, -1) * scale


def _make_cache(
    num_kv_heads, layout, seed, kv_dtype, page_size=PAGE_SIZE, row_tail=None
):
    """Quantize random K/V into every slot (NVFP4 with its writer, using one buffer of
    [data | scales] rows per side like a packed vLLM page; a BF16 or FP8 cache with K and V
    side by side in one row when row_tail is not None, followed by row_tail elements holding
    the largest finite value of the cache dtype: a result that used them would differ. 16 bytes make the 528 byte
    row of an FP8 MLA page. Returns the kernel's [blocks, tokens, heads, *]
    views, the block scales (None unless NVFP4), the global scales and the dequantized cache."""
    num_blocks = _geometry(page_size)[1]
    gen = torch.Generator(device="cuda").manual_seed(seed)
    slots = num_blocks * page_size
    k, v = (
        scale * torch.randn(slots, num_kv_heads, HEAD_DIM, device="cuda", generator=gen)
        for scale in (1.0, 3.0)
    )
    k, v = k.bfloat16(), v.bfloat16()
    dims = (num_kv_heads, page_size) if layout == "HND" else (page_size, num_kv_heads)
    if kv_dtype != torch.uint8:
        scales = (1.0, 1.0)
        if kv_dtype == torch.float8_e4m3fn:
            scales = tuple(x.abs().max().item() / 448 for x in (k, v))
        if row_tail is not None:
            kv = torch.empty(
                num_blocks,
                *dims,
                2 * HEAD_DIM + row_tail,
                dtype=kv_dtype,
                device="cuda",
            )
            kv[..., 2 * HEAD_DIM :] = torch.finfo(
                kv_dtype
            ).max  # a value the output would show
            side = lambda i: kv[..., i * HEAD_DIM : (i + 1) * HEAD_DIM]  # noqa: E731
        else:
            kv = torch.empty(
                num_blocks, 2, *dims, HEAD_DIM, dtype=kv_dtype, device="cuda"
            )
            side = lambda i: kv[:, i]  # noqa: E731
        for i, (x, scale) in enumerate(zip((k, v), scales, strict=True)):
            x = (
                (x.float() / scale)
                .to(kv_dtype)
                .view(num_blocks, page_size, -1, HEAD_DIM)
            )
            side(i).copy_(x.transpose(1, 2) if layout == "HND" else x)
        data = tuple(side(i) for i in range(2))
        if layout == "HND":
            data = tuple(x.transpose(1, 2) for x in data)
        deq = tuple(x.float() * scale for x, scale in zip(data, scales, strict=True))
        return data, (None, None), scales, deq
    assert row_tail is None, "NVFP4 keeps data and scales in separate planes"
    row_bytes = HEAD_DIM // 2 + HEAD_DIM // 16
    kv = torch.empty(num_blocks, 2, *dims, row_bytes, dtype=torch.uint8, device="cuda")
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


def _make_selection(rows, seed, page_size=PAGE_SIZE):
    table_width, num_blocks = _geometry(page_size)
    gen = torch.Generator().manual_seed(seed)
    table = torch.randperm(num_blocks, generator=gen)[: NUM_REQUESTS * table_width]
    table = table.view(NUM_REQUESTS, table_width).int()
    table[0, 1::5] = -1  # unmapped pages
    table[1, 2] = num_blocks + 5  # a block past the cache
    token_to_req = torch.randint(NUM_REQUESTS, (rows,), generator=gen).int()
    if rows > 3:
        token_to_req[3] = -1  # a row without a request
    # Tokens a little past the table, -1 entries, and counts full, 0, 1, then random.
    # Like vLLM's expand, every entry past a row's count is -1.
    indices = torch.randint(
        table_width * page_size + 64, (rows, WIDTH + 1), generator=gen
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


def _reference(
    q,
    cache,
    selection,
    gate,
    num_splits,
    kv_dtype,
    chunk=64,
    sm_scale=None,
    row_scaled=False,
):
    """Float64 references, row chunk by row chunk.

    contract: the kernel's arithmetic -- tiles walked per split with an online softmax, P
    rounded to the PV operand type (FP16 for FP8, BF16 otherwise and for a row-scaled FP8 cache,
    whose scaled V can leave the FP16 range), LSE merge, BF16 rounding,
    FP32 gate, BF16 output -- and a worst-case bound on how far one-ulp P rounding, FP32
    scores (with exp2.approx), FP32 accumulation and the two output roundings can move the
    kernel from it.
    exact: softmax attention times the gate, unrounded, and sum_n p_n |v_n| times the gate.
    Without a gate (gate=None) the output is the BF16 rounding of the attention itself: the
    gate factor is 1 and the second rounding is gone. sm_scale None is 1 / sqrt(HEAD_DIM).
    """
    k_deq, v_deq = cache[3]
    table, token_to_req, indices = selection
    num_blocks, page_size, num_kv_heads = k_deq.shape[:3]
    table_width = table.shape[1]
    log2_scale = math.log2(math.e) * (
        1 / math.sqrt(HEAD_DIM) if sm_scale is None else sm_scale
    )
    tile_tokens = _QSA_FORMATS[kv_dtype][1]
    p_dtype = torch.float16 if kv_dtype == torch.float8_e4m3fn else torch.bfloat16
    if row_scaled:
        p_dtype = torch.bfloat16
    num_tiles = math.ceil(WIDTH / tile_tokens)
    parts = []
    for r0 in range(0, q.shape[0], chunk):
        token = indices[r0 : r0 + chunk, :WIDTH].long()
        req = token_to_req[r0 : r0 + chunk].long()
        page = token.clamp(min=0) // page_size
        block = table[
            req.clamp(0, NUM_REQUESTS - 1)[:, None], page.clamp(max=table_width - 1)
        ]
        valid = ((req >= 0) & (req < NUM_REQUESTS))[:, None] & (token >= 0)
        valid &= (page < table_width) & (block >= 0) & (block < num_blocks)
        slot = (block.long().clamp(0, num_blocks - 1), token.clamp(min=0) % page_size)
        k, v = (
            x[slot].double() for x in (k_deq, v_deq)
        )  # [rows, width, kv_heads, dim]
        qd = q[r0 : r0 + chunk].double().unflatten(1, (num_kv_heads, -1))
        mask = valid[:, None, None]
        s = torch.einsum("rhgd,rwhd->rhgw", qd, k) * log2_scale
        s_abs = (torch.einsum("rhgd,rwhd->rhgw", qd.abs(), k.abs()) * mask).amax(-1)
        s = s.masked_fill(~mask, -math.inf)
        s_max = s.amax(-1, keepdim=True)
        e = torch.where(mask & (s_max > -math.inf), torch.exp2(s - s_max), 0.0)
        p = e / e.sum(-1, keepdim=True).clamp(min=1e-300)
        exact = torch.einsum("rhgw,rwhd->rhgd", p, v)
        bound = torch.einsum("rhgw,rwhd->rhgd", p, v.abs())
        splits = []
        for split in range(num_splits):
            m = torch.full(s.shape[:-1], -math.inf, dtype=s.dtype, device=s.device)
            l, acc, flip = torch.zeros_like(m), 0.0, 0.0
            for tile in range(split, num_tiles, num_splits):
                cols = slice(tile_tokens * tile, tile_tokens * (tile + 1))
                m_new = torch.maximum(m, s[..., cols].amax(-1))
                pt = torch.where(
                    mask[..., cols] & (m_new[..., None] > -math.inf),
                    torch.exp2(s[..., cols] - m_new[..., None]),
                    0.0,
                )
                pb = pt.to(p_dtype).double()
                alpha = torch.where(m > -math.inf, torch.exp2(m - m_new), 0.0)[
                    ..., None
                ]
                acc = acc * alpha + torch.einsum("rhgw,rwhd->rhgd", pb, v[:, cols])
                flip = flip * alpha + torch.einsum(
                    "rhgw,rwhd->rhgd", _ulp(pb, p_dtype), v[:, cols].abs()
                )
                l, m = l * alpha[..., 0] + pt.sum(-1), m_new
            splits.append(
                (acc / l[..., None], flip / l[..., None], m[..., None], l[..., None])
            )
        out, flip, ms, ls = (
            torch.stack(x).nan_to_num(0) for x in zip(*splits, strict=True)
        )
        ms = torch.where(ls > 0, ms, -math.inf)
        max_m = ms.amax(0)
        weight = torch.where(ls > 0, torch.exp2(ms - max_m) * ls, 0.0)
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
    rounded = pre.float().bfloat16()
    if gate is None:
        sigma = torch.ones_like(pre)
        contract = rounded.double()
        last_rounding = 0.0
    else:
        sigma = torch.sigmoid(gate.float())
        contract = (rounded.float() * sigma).bfloat16().double()
        sigma = sigma.double()
        last_rounding = _ulp(contract)
    tolerance = (
        sigma * (2 * _ulp(rounded.double()) + flip)
        + sigma * (2 * eps_p + 2 * WIDTH * 2**-23) * bound
        + last_rounding
    )
    return contract, tolerance, exact * sigma, bound * sigma


def _run(q, cache, selection, gate, out=None, backend="default", **kwargs):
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
        backend=backend,
        **kwargs,
    )


def _inputs(
    rows,
    num_qo_heads,
    num_kv_heads,
    layout,
    seed,
    kv_dtype=torch.uint8,
    page_size=PAGE_SIZE,
    row_tail=None,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q, gate = (
        torch.randn(
            rows, num_qo_heads, HEAD_DIM, device="cuda", generator=gen
        ).bfloat16()
        for _ in range(2)
    )
    # q and the cache draw from the same seed on purpose: some q rows then equal a cached
    # K and their attention collapses onto that token, which stresses small probabilities.
    cache = _make_cache(num_kv_heads, layout, seed, kv_dtype, page_size, row_tail)
    return q, cache, _make_selection(rows, seed, page_size), gate


def _check_against_reference(
    rows,
    num_qo_heads,
    num_kv_heads,
    layout,
    kv_dtype,
    with_gate=True,
    page_size=PAGE_SIZE,
    sm_scale=None,
    row_tail=None,
):
    q, cache, selection, gate = _inputs(
        rows, num_qo_heads, num_kv_heads, layout, rows, kv_dtype, page_size, row_tail
    )
    gate = gate if with_gate else None
    kwargs = {} if sm_scale is None else {"sm_scale": sm_scale}
    out = _run(q, cache, selection, gate, **kwargs).double()
    kv_format, tile_tokens = _QSA_FORMATS[kv_dtype]
    num_splits = _qsa_num_splits(
        rows,
        num_kv_heads,
        math.ceil(WIDTH / tile_tokens),
        kv_format,
        _qsa_resident_ctas(q.device.index, kv_format, with_gate),
    )
    contract, tolerance, exact, bound = _reference(
        q, cache, selection, gate, num_splits, kv_dtype, sm_scale=sm_scale
    )
    assert ((out - contract).abs() <= tolerance).all()
    # Accuracy limit against exact attention; validated empirically, not a proven bound.
    assert ((out - exact).abs() / bound.clamp(min=1e-12)).max().item() <= 2**-6
    if rows > 2:
        assert not out[1].any() and out[2].any()  # count 0; count 1 with a real token


# rows x kv_heads of 2 to 4096 cover many to one splits; groups 12, 16, 1.
SHAPES = [
    (1, 24, 2),
    (8, 24, 2),
    (16, 24, 2),
    (64, 24, 2),
    (2048, 24, 2),
    (4, 16, 1),
    (4, 2, 2),
]


@pytest.mark.parametrize("kv_dtype", FORMATS)
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("rows,num_qo_heads,num_kv_heads", SHAPES)
def test_matches_reference(kv_dtype, layout, rows, num_qo_heads, num_kv_heads):
    _check_against_reference(rows, num_qo_heads, num_kv_heads, layout, kv_dtype)


# Page sizes beyond 16 (a 64 or 128 token page), every format, with the gate.
@pytest.mark.parametrize("kv_dtype", FORMATS)
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("page_size", [64, 128])
def test_matches_reference_page_sizes(kv_dtype, layout, page_size):
    _check_against_reference(16, 24, 2, layout, kv_dtype, page_size=page_size)


# A BF16 cache without an output gate: the attention rounded once to BF16.
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("page_size", [16, 64, 128])
@pytest.mark.parametrize(
    "rows,num_qo_heads,num_kv_heads",
    [(1, 24, 2), (16, 24, 2), (2048, 24, 2), (4, 16, 1)],
)
def test_bf16_without_gate_matches_reference(
    layout, page_size, rows, num_qo_heads, num_kv_heads
):
    _check_against_reference(
        rows,
        num_qo_heads,
        num_kv_heads,
        layout,
        torch.bfloat16,
        with_gate=False,
        page_size=page_size,
    )


# A softmax scale other than 1 / sqrt(head_dim), above and below it.
@pytest.mark.parametrize("sm_scale", [0.03, 0.1])
@pytest.mark.parametrize(
    "kv_dtype,with_gate",
    [
        (torch.uint8, True),
        (torch.float8_e4m3fn, True),
        (torch.bfloat16, True),
        (torch.bfloat16, False),
    ],
)
def test_sm_scale_matches_reference(kv_dtype, with_gate, sm_scale):
    _check_against_reference(
        16, 24, 2, "NHD", kv_dtype, with_gate=with_gate, sm_scale=sm_scale
    )


# sm_scale = 1 / sqrt(head_dim) is the default scale, to the bit.
@pytest.mark.parametrize(
    "kv_dtype,with_gate",
    [
        (torch.uint8, True),
        (torch.float8_e4m3fn, True),
        (torch.bfloat16, True),
        (torch.bfloat16, False),
    ],
)
def test_default_sm_scale_is_bitwise(kv_dtype, with_gate):
    q, cache, selection, gate = _inputs(16, 24, 2, "HND", 5, kv_dtype)
    gate = gate if with_gate else None
    explicit = _run(q, cache, selection, gate, sm_scale=1 / math.sqrt(HEAD_DIM))
    assert torch.equal(
        explicit.view(torch.int16), _run(q, cache, selection, gate).view(torch.int16)
    )


# K and V as the two halves of one row ([K | V], as in an MLA page, with or without a tail after
# V such as the 16 bytes of block scales of a 528 byte FP8 row), against separate planes.
@pytest.mark.parametrize(
    "kv_dtype,with_gate",
    [
        (torch.float8_e4m3fn, True),
        (torch.bfloat16, True),
        (torch.bfloat16, False),
    ],
)
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("tail_bytes", [0, 16])
@pytest.mark.parametrize("rows,num_qo_heads,num_kv_heads", [(16, 24, 2), (4, 16, 1)])
def test_k_v_in_one_row_matches_separate_planes(
    kv_dtype, with_gate, layout, page_size, tail_bytes, rows, num_qo_heads, num_kv_heads
):
    outs = []
    for row_tail in (
        None,
        tail_bytes // torch.empty((), dtype=kv_dtype).element_size(),
    ):
        q, cache, selection, gate = _inputs(
            rows, num_qo_heads, num_kv_heads, layout, 3, kv_dtype, page_size, row_tail
        )
        if row_tail is not None:
            k, v = cache[0]
            assert k.untyped_storage().data_ptr() == v.untyped_storage().data_ptr()
            assert v.data_ptr() - k.data_ptr() == HEAD_DIM * k.element_size()
            # The padded row pitch, in elements, is a stride of the view.
            pitch = 2 * HEAD_DIM + row_tail
            assert pitch in k.stride(), (pitch, k.stride())
        outs.append(_run(q, cache, selection, gate if with_gate else None))
    assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16))


@pytest.mark.parametrize(
    "kv_dtype,with_gate",
    [
        (torch.bfloat16, True),
        (torch.bfloat16, False),
        (torch.float8_e4m3fn, True),
        pytest.param(torch.float8_e4m3fn, False, marks=requires_sm8x, id="fp8_row"),
        (torch.uint8, True),
    ],
)
@pytest.mark.parametrize("num_splits", [1, 2])
def test_valid_count_masks_stale_indices(kv_dtype, with_gate, num_splits, monkeypatch):
    monkeypatch.setattr(flashinfer.sparse, "_qsa_num_splits", lambda *args: num_splits)
    tile = _QSA_FORMATS[kv_dtype][1]
    topk = 10 * tile - 2
    # With two splits, tile 1 is preloaded and tile 9 is fetched by split 1's lookahead.
    partial = 35 if kv_dtype == torch.bfloat16 else 70
    counts = torch.tensor(
        [-1, 0, 1, partial, 9 * tile + 1, topk + 1], device="cuda", dtype=torch.int32
    )
    rows = counts.numel()
    indices = torch.arange(topk + 1, device="cuda", dtype=torch.int32).repeat(rows, 1)
    indices[:, -1] = counts
    table = torch.arange(10, device="cuda", dtype=torch.int32)[None, :]
    token_to_req = torch.zeros(rows, device="cuda", dtype=torch.int32)

    # Uniform attention. Only token 0 contributes, unless the count itself is read as
    # a token ID: topk + 1 points to the last token, also set to 1.
    q = torch.zeros(rows, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    gate = torch.full_like(q, 100.0) if with_gate else None
    shape = (10, tile, 1)
    packed = kv_dtype == torch.uint8
    dim = HEAD_DIM // 2 if packed else HEAD_DIM
    k = torch.zeros(*shape, dim, device="cuda", dtype=kv_dtype)
    v = torch.zeros_like(k)
    v[0, 0] = v[-1, -1] = 0x22 if packed else 1.0  # E2M1 pair of ones
    sf = (
        torch.ones(*shape, HEAD_DIM // 16, device="cuda").to(torch.float8_e4m3fn)
        if packed
        else None
    )
    row_scales = None
    if kv_dtype == torch.float8_e4m3fn and not with_gate:
        row_scales = torch.ones(*shape, 4, device="cuda")
    cache = ((k, v), (sf, sf), (1.0, 1.0), None)
    selection = (table, token_to_req, indices)
    out = _run(q, cache, selection, gate, kv_row_scales=row_scales)
    expected = torch.where(counts > 0, 1.0 / counts.clamp(1, topk), 0.0).bfloat16()
    torch.testing.assert_close(
        out, expected[:, None, None].expand_as(q), rtol=0, atol=0
    )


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


@pytest.mark.parametrize(
    "splits", [1, 4]
)  # the main kernel writes out / the Merge kernel
def test_cuda_graph_replay_without_gate(splits, monkeypatch):
    # The split count is forced, not left to the heuristic, so each path is the one launched.
    forced = []

    def force_splits(*args):
        forced.append(splits)
        return splits

    monkeypatch.setattr(flashinfer.sparse, "_qsa_num_splits", force_splits)
    q, cache, selection, _ = _inputs(16, 24, 2, "HND", 7, torch.bfloat16)
    out = torch.empty_like(q)
    _run(q, cache, selection, None, out, sm_scale=0.1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(q, cache, selection, None, out, sm_scale=0.1)
    for dst, src in zip(selection, _make_selection(16, 8), strict=True):
        dst.copy_(src)
    q.copy_(torch.randn_like(q))
    graph.replay()
    expected = _run(q, cache, selection, None, sm_scale=0.1)
    assert forced == [splits] * 3
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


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
        {"output_gate": None},  # only a BF16 cache may omit the gate
        {"sm_scale": 0.0},
        {"sm_scale": -0.125},
        {"sm_scale": float("nan")},
        {"sm_scale": float("inf")},
    ):
        with pytest.raises(ValueError):
            qsa_sparse_paged_attention(**{**args, **change}, backend="default")


def test_rejects_missing_gate_and_bad_sm_scale():
    q, cache, selection, gate = _inputs(4, 24, 2, "NHD", 0, torch.bfloat16)
    table, token_to_req, indices = selection
    kwargs = dict(
        q=q,
        k_cache=cache[0][0],
        v_cache=cache[0][1],
        logical_indices=indices,
        block_table=table,
        token_to_req=token_to_req,
        use_prefill_config=False,
        k_scale=1.0,
        v_scale=1.0,
        backend="default",
    )
    qsa_sparse_paged_attention(**kwargs)  # a BF16 cache without a gate is served
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(
            ValueError, match="sm_scale must be a positive finite float"
        ):
            qsa_sparse_paged_attention(**kwargs, sm_scale=bad)
    # Positive and finite, but k_scale * log2(e) * sm_scale is outside [2**-126, 2**16]:
    # 1e38 makes q @ k = 4 an Inf logit (Inf - Inf = NaN in the softmax), 1e-50 is subnormal.
    for bad in (1e39, 1e38, 2.0**16, 1e-50):
        with pytest.raises(ValueError, match=r"must be in \[.*, 65536\]"):
            qsa_sparse_paged_attention(**kwargs, sm_scale=bad)
    # The gate is required for FP8 (and NVFP4, covered above).
    fp8 = _make_cache(2, "NHD", 0, torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="output_gate may be omitted only"):
        qsa_sparse_paged_attention(
            **{
                **kwargs,
                "k_cache": fp8[0][0],
                "v_cache": fp8[0][1],
                "k_scale": fp8[2][0],
                "v_scale": fp8[2][1],
            }
        )
    # The other backends take neither a missing gate nor sm_scale; none silently swaps.
    fp8_kwargs = {
        **kwargs,
        "k_cache": fp8[0][0],
        "v_cache": fp8[0][1],
        "k_scale": fp8[2][0],
        "v_scale": fp8[2][1],
        "backend": "specialized",
    }
    with pytest.raises(NotImplementedError, match="output_gate and no sm_scale"):
        qsa_sparse_paged_attention(**fp8_kwargs)
    with pytest.raises(NotImplementedError, match="output_gate and no sm_scale"):
        qsa_sparse_paged_attention(**fp8_kwargs, output_gate=gate, sm_scale=0.1)
    with pytest.raises(ValueError, match="cake backend needs output_gate"):
        qsa_sparse_paged_attention(**{**kwargs, "backend": "cake"})
    with pytest.raises(ValueError, match="cake backend needs output_gate"):
        qsa_sparse_paged_attention(
            **{**kwargs, "backend": "cake"}, output_gate=gate, sm_scale=0.1
        )


def test_specialized_reason_names_gate_and_sm_scale():
    # GPU-free guards: both calls reach the gate / sm_scale guard (FP8 caches) before the device.
    q = torch.zeros(2, 64, HEAD_DIM, dtype=torch.bfloat16)
    k = torch.zeros(4, 64, 1, HEAD_DIM, dtype=torch.float8_e4m3fn)
    indices = torch.zeros(2, 2052, dtype=torch.int32)

    def reason(**kwargs):
        return _qsa_specialized_unservable_reason(
            q, k, k, indices, 1.0, 1.0, None, None, **kwargs
        )

    assert "output_gate and no sm_scale" in reason(has_gate=False)
    assert "output_gate and no sm_scale" in reason(sm_scale=0.1)
    assert "output_gate and no sm_scale" not in (reason() or "")


def test_auto_serves_sm_scale_with_default_even_if_cake_is_the_auto_pick(monkeypatch):
    # Cake takes no sm_scale: auto must not route such a call there. Force the auto pick to cake.
    monkeypatch.setattr(flashinfer.sparse, "_qsa_auto_backend", lambda device: "cake")
    q, cache, selection, gate = _inputs(8, 24, 2, "NHD", 1)
    out = _run(q, cache, selection, gate, sm_scale=0.1, backend="auto")
    expected = _run(q, cache, selection, gate, sm_scale=0.1, backend="default")
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


# ---------------------------------------------------------------------------------------------
# FP8 cache with FP32 scales per 128 values in the row (kv_row_scales): the fp8_ds_mla row,
# [K e4m3 256 | V e4m3 256 | sk0 sk1 sv0 sv1 fp32] = 528 bytes.
# ---------------------------------------------------------------------------------------------
ROW_BYTES = 2 * HEAD_DIM + 16
ROW_SCALE_FORMAT = 3
FP8_MAX = 448.0


def _assemble_row_cache(k_bytes, v_bytes, scales, layout, page_size):
    """528 byte rows from [slots, heads, 256] K and V e4m3 bytes and [slots, heads, 4] FP32
    scales. Returns the kernel's [blocks, tokens, heads, *] views of K, V and the scales
    (strided views of one buffer, transposed back for HND)."""
    slots, num_kv_heads = k_bytes.shape[:2]
    num_blocks = slots // page_size
    dims = (num_kv_heads, page_size) if layout == "HND" else (page_size, num_kv_heads)
    rows = torch.empty(num_blocks, *dims, ROW_BYTES, dtype=torch.uint8, device="cuda")
    parts = (k_bytes, v_bytes, scales.contiguous().view(torch.uint8))
    for lo, hi, x in zip((0, 256, 512), (256, 512, 528), parts, strict=True):
        x = x.view(num_blocks, page_size, num_kv_heads, hi - lo)
        rows[..., lo:hi].copy_(x.transpose(1, 2) if layout == "HND" else x)

    def view(lo, hi, dtype):
        x = rows[..., lo:hi].view(dtype)
        return x.transpose(1, 2) if layout == "HND" else x

    k, v = (view(lo, lo + HEAD_DIM, torch.float8_e4m3fn) for lo in (0, HEAD_DIM))
    return k, v, view(2 * HEAD_DIM, ROW_BYTES, torch.float32)


def _row_deq(code_bytes, scales, num_blocks, page_size):
    """The dequantized values, [blocks, tokens, heads, 256] FP32, of [slots, heads, 256] e4m3
    bytes and their [slots, heads, 2] scales (the scale of each 128 values)."""
    x = code_bytes.view(torch.float8_e4m3fn).float().unflatten(-1, (2, 128))
    x = (x * scales[..., None]).flatten(-2)
    return x.view(num_blocks, page_size, *x.shape[1:])


def _make_row_cache(num_kv_heads, layout, seed, page_size=PAGE_SIZE):
    """Random K and V quantized like the fp8_ds_mla writer: per 128 values the power of two
    at or above amax / 448 (0 for an all-zero group, whose codes are 0). Groups differ by
    powers of two in both K and V, so a scale read from the wrong group, token or part moves
    the result. Returns the cache like _make_cache (scales None, 1.0; dequantized FP32) and
    the [blocks, tokens, heads, 4] scale view."""
    num_blocks = _geometry(page_size)[1]
    slots = num_blocks * page_size
    gen = torch.Generator(device="cuda").manual_seed(seed)
    shape = (slots, num_kv_heads, 2, 1)
    x = torch.randn(2, slots, num_kv_heads, 2, 128, device="cuda", generator=gen)
    k_gain = torch.exp2(
        torch.randint(-4, 4, shape, device="cuda", generator=gen).float()
    )
    v_gain = 3 * torch.exp2(
        torch.randint(-6, 7, shape, device="cuda", generator=gen).float()
    )
    keep = (
        torch.rand(2, *shape, device="cuda", generator=gen) >= 0.02
    )  # all-zero groups
    x = torch.stack((x[0] * k_gain, x[1] * v_gain)) * keep
    scale = x.abs().amax(-1, keepdim=True) / FP8_MAX
    scale = ((scale.view(torch.int32) + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    code = torch.where(scale > 0, x / scale, 0.0).to(torch.float8_e4m3fn)
    code_bytes = code.view(torch.uint8).flatten(-2)  # [2, slots, heads, 256]
    scales = scale[..., 0]  # [2, slots, heads, 2]
    k, v, row_scales = _assemble_row_cache(
        code_bytes[0],
        code_bytes[1],
        torch.cat((scales[0], scales[1]), -1),
        layout,
        page_size,
    )
    deq = tuple(
        _row_deq(code_bytes[i], scales[i], num_blocks, page_size) for i in range(2)
    )
    return ((k, v), (None, None), (1.0, 1.0), deq), row_scales


def _run_row_scaled(
    q, cache, row_scales, selection, out=None, backend="default", **kwargs
):
    (k, v), _, _, _ = cache
    table, token_to_req, indices = selection
    return qsa_sparse_paged_attention(
        q,
        k,
        v,
        indices,
        table,
        token_to_req,
        False,
        out,
        kv_row_scales=row_scales,
        backend=backend,
        **kwargs,
    )


def _row_inputs(rows, num_qo_heads, num_kv_heads, layout, seed, page_size=PAGE_SIZE):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(
        rows, num_qo_heads, HEAD_DIM, device="cuda", generator=gen
    ).bfloat16()
    cache, row_scales = _make_row_cache(num_kv_heads, layout, seed, page_size)
    return q, cache, row_scales, _make_selection(rows, seed, page_size)


def _check_row_scaled(
    rows, num_qo_heads, num_kv_heads, layout, page_size=PAGE_SIZE, num_splits=None
):
    """Kernel against the same two references as _check_against_reference, without a gate."""
    q, cache, row_scales, selection = _row_inputs(
        rows, num_qo_heads, num_kv_heads, layout, rows, page_size
    )
    out = _run_row_scaled(q, cache, row_scales, selection).double()
    if num_splits is None:
        num_splits = _qsa_num_splits(
            rows,
            num_kv_heads,
            math.ceil(WIDTH / 64),
            ROW_SCALE_FORMAT,
            _qsa_resident_ctas(q.device.index, ROW_SCALE_FORMAT, False),
        )
    contract, tolerance, exact, bound = _reference(
        q,
        cache,
        selection,
        None,
        num_splits,
        torch.float8_e4m3fn,
        row_scaled=True,
    )
    assert ((out - contract).abs() <= tolerance).all()
    assert ((out - exact).abs() / bound.clamp(min=1e-12)).max().item() <= 2**-6
    if rows > 2:
        assert not out[1].any() and out[2].any()  # count 0; count 1 with a real token
    return out, (contract, tolerance)


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("rows,num_qo_heads,num_kv_heads", SHAPES)
@requires_sm8x
def test_row_scaled_matches_reference(layout, rows, num_qo_heads, num_kv_heads):
    _check_row_scaled(rows, num_qo_heads, num_kv_heads, layout)


# Page sizes of 64 and 128, and 48 (not a power of two: 160 * 16 // 48 = 53 table pages).
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("page_size", [64, 128, 48])
@requires_sm8x
def test_row_scaled_page_sizes(layout, page_size):
    _check_row_scaled(16, 24, 2, layout, page_size=page_size)


# Every split count against its own contract: 1 writes the output from the main kernel, the
# others merge; 32 of the 33 tiles gives split 0 two tiles and every other split one.
@pytest.mark.parametrize("num_splits", [1, 2, 8, 32])
@pytest.mark.parametrize("rows,num_qo_heads,num_kv_heads", [(16, 24, 2), (4, 16, 1)])
@requires_sm8x
def test_row_scaled_split_counts(
    num_splits, rows, num_qo_heads, num_kv_heads, monkeypatch
):
    forced = []

    def force_splits(*args):
        forced.append(num_splits)
        return num_splits

    monkeypatch.setattr(flashinfer.sparse, "_qsa_num_splits", force_splits)
    _check_row_scaled(rows, num_qo_heads, num_kv_heads, "HND", num_splits=num_splits)
    assert forced == [num_splits]


# The scales as a plane of their own and K, V as planes of their own, against the 528 byte
# row: the kernel reads each at its own strides, so the bits match.
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("separate", ["scales", "k_v", "all"])
@requires_sm8x
def test_row_scaled_separate_planes_match_the_row(layout, separate):
    q, cache, row_scales, selection = _row_inputs(16, 24, 2, layout, 3)
    expected = _run_row_scaled(q, cache, row_scales, selection)
    (k, v), sf, scale, deq = cache
    if separate in ("k_v", "all"):
        k, v = k.contiguous(), v.contiguous()
    if separate in ("scales", "all"):
        row_scales = row_scales.contiguous()
    out = _run_row_scaled(q, ((k, v), sf, scale, deq), row_scales, selection)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


# k_scale = v_scale = 1.0 is the default.
@requires_sm8x
def test_row_scaled_unit_scales_are_the_default():
    q, cache, row_scales, selection = _row_inputs(16, 24, 2, "NHD", 5)
    out = _run_row_scaled(q, cache, row_scales, selection)
    unit = _run_row_scaled(q, cache, row_scales, selection, k_scale=1.0, v_scale=1.0)
    assert torch.equal(out.view(torch.int16), unit.view(torch.int16))


# The comparison above is not vacuous: row scales of the wrong part or group move the output
# out of the tolerance (K0 <-> K1, V0 <-> V1, K <-> V).
@pytest.mark.parametrize("order", [[1, 0, 2, 3], [0, 1, 3, 2], [2, 3, 0, 1]])
@requires_sm8x
def test_row_scaled_tolerance_rejects_permuted_scales(order):
    q, cache, row_scales, selection = _row_inputs(16, 24, 2, "NHD", 16)
    out = _run_row_scaled(q, cache, row_scales[..., order], selection).double()
    num_splits = _qsa_num_splits(
        16,
        2,
        math.ceil(WIDTH / 64),
        ROW_SCALE_FORMAT,
        _qsa_resident_ctas(q.device.index, ROW_SCALE_FORMAT, False),
    )
    contract, tolerance, _, _ = _reference(
        q, cache, selection, None, num_splits, torch.float8_e4m3fn, row_scaled=True
    )
    assert not ((out - contract).abs() <= tolerance).all()


# One K group at an extreme scale (zero, an FP32 subnormal, 2**-126, 2**-60) while the other
# keeps its writer scale: the group scales are read from their own slots and applied to their
# own 128 values, so the output follows the dequantized K of both groups. This pins slot
# addressing and group isolation end to end; the bits of the extreme scales are pinned by the
# test_row_scale_decode_* tests (an extreme group adds nothing to a score, so a decode that
# turned all four into zero would pass here).
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("group", [0, 1])
@requires_sm8x
def test_row_scaled_k_groups_decode_independently(layout, group):
    q, cache, row_scales, selection = _row_inputs(16, 24, 2, layout, 21)
    unmodified = _run_row_scaled(q, cache, row_scales, selection).double()
    (k, v), sf, scale, (_, v_deq) = cache
    extreme = torch.tensor([0.0, 2.0**-149, 2.0**-126, 2.0**-60], device="cuda")
    slot = torch.arange(row_scales[..., 0].numel(), device="cuda")
    row_scales[..., group] = extreme[slot % 4].view(row_scales[..., 0].shape)
    k_deq = (k.float().unflatten(-1, (2, 128)) * row_scales[..., :2, None]).flatten(-2)
    cache = ((k, v), sf, scale, (k_deq, v_deq))
    out = _run_row_scaled(q, cache, row_scales, selection).double()
    num_splits = _qsa_num_splits(
        16,
        2,
        math.ceil(WIDTH / 64),
        ROW_SCALE_FORMAT,
        _qsa_resident_ctas(q.device.index, ROW_SCALE_FORMAT, False),
    )
    contract, tolerance, _, _ = _reference(
        q, cache, selection, None, num_splits, torch.float8_e4m3fn, row_scaled=True
    )
    assert ((out - contract).abs() <= tolerance).all()
    assert not torch.equal(out, unmodified)


@requires_sm8x
def test_row_scaled_cuda_graph_replay():
    q, cache, row_scales, selection = _row_inputs(8, 24, 2, "HND", 7)
    out = torch.empty_like(q)
    _run_row_scaled(q, cache, row_scales, selection, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_row_scaled(q, cache, row_scales, selection, out)
    for dst, src in zip(selection, _make_selection(8, 8), strict=True):
        dst.copy_(src)
    q.copy_(torch.randn_like(q))
    graph.replay()
    expected = _run_row_scaled(q, cache, row_scales, selection)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


# V decode through the whole kernel. Each row selects one token, so P = 1 and the output is
# that token's V as the kernel decodes it: code * scale rounded once to BF16. K is zero with
# scale 1 (every score 0). The grid puts every finite e4m3 code (254 of them, +0 and -0
# included) next to every scale in {0} + {2**e, e = -126..127} somewhere across the tokens,
# heads and the two V scale slots together (a slot alone meets only part of the pairs; the
# assert below counts them). Compared to bf16(code * scale): bit for bit, except
#   - zeros compare by value (an FP32 sum of -0 and +0 is +0),
#   - a product below 2**-126 compares within 2**-126: how the tensor core and the FP32
#     epilogue treat subnormals is hardware defined (the decode itself, FP32-subnormal scales
#     included, is compared bit for bit by the test_row_scale_decode_* tests),
#   - a product past the BF16 range is not compared (the expected value is Inf).
@requires_sm8x
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
@pytest.mark.parametrize(
    "num_splits", [1, 4]
)  # the main kernel writes out / the Merge kernel
def test_row_scaled_v_decode_is_bit_exact(
    layout, page_size, num_kv_heads, num_splits, monkeypatch
):
    monkeypatch.setattr(flashinfer.sparse, "_qsa_num_splits", lambda *args: num_splits)
    num_tokens = 255
    num_blocks = _geometry(page_size)[1]
    slots = num_blocks * page_size
    t = torch.arange(num_tokens, device="cuda")
    h = torch.arange(num_kv_heads, device="cuda")
    d = torch.arange(HEAD_DIM, device="cuda")
    # 254 distinct finite codes: skip the NaN codes 0x7F and 0xFF.
    i = (d[None, None] + 2 * t[:, None, None] + 7 * h[None, :, None]) % 254
    v_code = (i + (i >= 127)).to(torch.uint8)  # [tokens, heads, 256]
    table_scales = torch.cat(
        (torch.zeros(1), torch.exp2(torch.arange(-126.0, 128.0)))
    ).cuda()  # 255 values
    assert ((table_scales.view(torch.int32) & 0x7FFFFF) == 0).all()  # powers of two
    scale_index = torch.stack(
        ((t[:, None] + 31 * h) % 255, (t[:, None] + 128 + 31 * h) % 255), -1
    )  # [tokens, heads, 2]: the scale of dims [0, 128) and [128, 256)
    sv0, sv1 = table_scales[scale_index[..., 0]], table_scales[scale_index[..., 1]]
    pair = i * 255 + scale_index.repeat_interleave(128, -1)  # [tokens, heads, 256]
    assert pair.unique().numel() == 254 * 255  # every (code, scale) pair is in the grid
    scales = torch.ones(slots, num_kv_heads, 4, device="cuda")
    scales[:num_tokens, :, 2], scales[:num_tokens, :, 3] = sv0, sv1
    v_bytes = torch.zeros(
        slots, num_kv_heads, HEAD_DIM, dtype=torch.uint8, device="cuda"
    )
    v_bytes[:num_tokens] = v_code
    k_bytes = torch.zeros_like(v_bytes)  # code 0
    k, v, row_scales = _assemble_row_cache(k_bytes, v_bytes, scales, layout, page_size)

    # One request mapping page p to block p; row r selects token r.
    table_width = _geometry(page_size)[0]
    table = torch.arange(table_width, dtype=torch.int32, device="cuda")[None]
    token_to_req = torch.zeros(num_tokens, dtype=torch.int32, device="cuda")
    indices = torch.full((num_tokens, WIDTH + 1), -1, dtype=torch.int32, device="cuda")
    indices[:, 0] = t
    indices[:, -1] = 1
    gen = torch.Generator(device="cuda").manual_seed(11)
    q = torch.randn(
        num_tokens, 12 * num_kv_heads, HEAD_DIM, device="cuda", generator=gen
    ).bfloat16()
    out = qsa_sparse_paged_attention(
        q,
        k,
        v,
        indices,
        table,
        token_to_req,
        False,
        kv_row_scales=row_scales,
        backend="default",
    )

    code_value = v_bytes[:num_tokens].view(torch.float8_e4m3fn).double()
    scale = torch.stack((sv0, sv1), -1).double()  # [tokens, heads, 2]
    true = code_value * scale.repeat_interleave(128, -1)  # [tokens, heads, 256]
    expected = true.float().bfloat16().float()
    got = out.float().unflatten(1, (num_kv_heads, 12))  # [tokens, heads, 12, 256]
    got = got.permute(0, 2, 1, 3)  # every head of a group shares the kv head's V
    true, expected = (x[:, None].expand_as(got) for x in (true, expected))
    compared = torch.isfinite(
        expected
    )  # Inf only where the product leaves the BF16 range
    tiny = (true != 0) & (true.abs() < 2.0**-126)
    zero_free = lambda x: torch.where(x == 0, torch.zeros_like(x), x)  # noqa: E731
    assert (zero_free(got) == zero_free(expected))[compared & ~tiny].all()
    assert ((got - expected).abs() <= 2.0**-126)[compared & tiny].all()
    # The grid reached every case named above.
    assert (compared & ~tiny & (true != 0)).any() and (compared & tiny).any()
    assert (~compared).any() and (true == 0).any()
    assert (compared & (true.abs() > 2.0**100)).any()


# ---------------------------------------------------------------------------------------------
# The decode of a kFP8Row operand against every code and every scale a writer can emit. The
# fixture runs the kernel's own device functions (make_row_scale, dequant_e4m3x4_row_scaled), so
# a decode that loses a scale bit fails here and not only in a tolerance.
# ---------------------------------------------------------------------------------------------
@functools.cache
def _decode_module():
    fixture = Path(__file__).parents[1] / "cuda/qsa_row_scale_decode.cu"
    header = (
        jit_env.FLASHINFER_INCLUDE_DIR / "flashinfer/attention/qsa_sparse_paged.cuh"
    )
    digest = hashlib.sha256(fixture.read_bytes() + header.read_bytes()).hexdigest()[:16]
    spec = gen_jit_spec(
        f"test_qsa_row_scale_decode_{digest}",
        [fixture],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(
            supported_major_versions=[8]
        ),
    )
    return spec.build_and_load()


def _decode_cases():
    """Every finite e4m3 code (254, +0 and -0 included) against every scale: zero, the FP32
    subnormal powers of two 2**-149..2**-127 and the normal ones 2**-126..2**127 (278 in all).
    Each case is a word of four codes and one scale; the codes of a word are four different
    ones, so every position meets every code with every scale. Returns the codes [cases, 4]
    as uint8 and the scale bit patterns [cases] as int32."""
    codes = torch.tensor([c for c in range(256) if c & 0x7F != 0x7F], dtype=torch.uint8)
    scale_bits = torch.tensor(
        [0]
        + [1 << (e + 149) for e in range(-149, -126)]
        + [(e + 127) << 23 for e in range(-126, 128)],
        dtype=torch.int32,
    )
    assert len(codes) == 254 and len(scale_bits) == 278
    code_index = torch.arange(254)[:, None].expand(254, 278).reshape(-1)
    scale_index = torch.arange(278)[None, :].expand(254, 278).reshape(-1)
    shifts = torch.tensor([0, 37, 91, 143])
    return codes[(code_index[:, None] + shifts) % 254], scale_bits[scale_index]


def _decode_reference(codes, scale_bits):
    """float32(code) * scale, IEEE round to nearest even with subnormals kept (torch on the CPU
    does not flush them): the frozen BIT-04 reference, [cases, 4] FP32."""
    value = codes.view(torch.float8_e4m3fn).float()
    return value * scale_bits.view(torch.float32)[:, None]


def _decode_expected(codes, scale_bits):
    """bf16(code * scale), the exact product rounded once to BF16 (nearest even), as int16 bits
    [cases, 4]. The product of a four-bit code and a power of two is exact in FP64, and its
    rounding through FP32 loses nothing a BF16 rounding keeps."""
    value = codes.view(torch.float8_e4m3fn).double()
    scale = scale_bits.view(torch.float32).double()
    return (value * scale[:, None]).float().bfloat16().view(torch.int16)


def _bf16_holds(reference):
    """Where BF16 can represent the FP32 reference exactly: the cases whose operand can equal
    the reference bit for bit. [cases, 4] bool."""
    return reference.bfloat16().float().view(torch.int32) == reference.view(torch.int32)


@functools.cache
def _decode_on_device():
    """The fixture's operands for every case of _decode_cases: int16 bits [cases, 4]."""
    codes, scale_bits = _decode_cases()
    words = codes.contiguous().view(torch.int32)[:, 0]
    out = torch.empty(len(scale_bits), 2, dtype=torch.int32, device="cuda")
    _decode_module().decode(words.cuda(), scale_bits.cuda(), out)
    return out.cpu().view(torch.int16)


# BIT-04 against its float32 reference, bit for bit, on every case BF16 can represent: that is
# every product at or above 2**-126 (a code has four significant bits, so the BF16 mantissa holds
# it), the multiples of 2**-133 below, the zeros with their signs, and the overflow to Inf (the
# FP32 product overflows exactly where the BF16 one does). The cases it leaves out are
# test_row_scale_decode_rounds_once_where_bf16_cannot_hold_the_product.
@requires_sm8x
def test_row_scale_decode_is_the_float32_product_where_bf16_holds_it():
    codes, scale_bits = _decode_cases()
    reference = _decode_reference(codes, scale_bits)
    holds = _bf16_holds(reference)
    got = _decode_on_device().view(torch.bfloat16).float()
    bad = ((got.view(torch.int32) != reference.view(torch.int32)) & holds).nonzero()
    assert bad.numel() == 0, (
        f"{len(bad)} of {holds.sum().item()} operands differ from float32(code * scale), "
        f"first: code {codes[tuple(bad[0])].item():#04x} scale bits "
        f"{scale_bits[bad[0, 0]].item():#010x} got {got[tuple(bad[0])].item().hex()} "
        f"expected {reference[tuple(bad[0])].item().hex()}"
    )
    # The cases reach what the decode must get right.
    magnitude = reference.abs()
    assert (magnitude == torch.inf)[holds].any()  # overflow, the same Inf
    assert ((magnitude > 0) & (magnitude < 2.0**-126))[holds].any()  # BF16 subnormals
    assert ((magnitude == 0) & (scale_bits[:, None] != 0))[holds].any()  # a zero code
    assert (reference.view(torch.int32) == -(2**31))[holds].any()  # -0
    for scale in (0.0, 2.0**7, 2.0**8, 2.0**-126, 2.0**127, 2.0**-149):
        assert torch.tensor(scale).view(torch.int32) in scale_bits
    # Every case with a product of at least 2**-126 is among them: BF16 holds all of those.
    assert holds[magnitude >= 2.0**-126].all()  # Inf counts as at or above


# What BF16 cannot hold: a product below 2**-126 with a bit below 2**-133, where no BF16 operand
# equals the float32 reference. The operand is that reference rounded once to BF16, and no case
# outside this set may be rounded (the set is the tiny-scale corner, at most 2**-125 times a
# code, far below any attention weight a real cache holds).
@requires_sm8x
def test_row_scale_decode_rounds_once_where_bf16_cannot_hold_the_product():
    codes, scale_bits = _decode_cases()
    reference = _decode_reference(codes, scale_bits)
    rounded = ~_bf16_holds(reference)
    assert rounded.any()
    assert (reference.abs() < 2.0**-126)[rounded].all()
    expected = _decode_expected(codes, scale_bits)
    got = _decode_on_device()
    bad = ((got != expected) & rounded).nonzero()
    assert bad.numel() == 0, (
        f"{len(bad)} of {rounded.sum().item()} rounded operands differ, first: code "
        f"{codes[tuple(bad[0])].item():#04x} scale bits {scale_bits[bad[0, 0]].item():#010x} "
        f"got {got[tuple(bad[0])].item() & 0xFFFF:#06x} "
        f"expected {expected[tuple(bad[0])].item() & 0xFFFF:#06x}"
    )
    # Both roundings are reached: to a BF16 subnormal and to zero.
    value = expected.view(torch.bfloat16).float()[rounded]
    assert (value != 0).any() and (value == 0).any()


# The supported domain: a scale up to 2**119 decodes every code to a finite operand (448 * 2**119
# is below the BF16 maximum), so a writer that clamps a group's absolute maximum to 448 * 2**119
# never gives the kernel an Inf. The fp8_ds_mla writer's overflow, a group above 248 * 2**120,
# stores code 256 at scale 2**120: 2**128, which is Inf.
@requires_sm8x
def test_row_scale_decode_is_finite_up_to_scale_2_119_and_inf_at_the_writer_overflow():
    codes, scale_bits = _decode_cases()
    got = _decode_on_device().view(torch.bfloat16).float()
    scale = scale_bits.view(torch.float32)
    within = (scale <= 2.0**119)[:, None].expand_as(got)
    assert torch.isfinite(got)[within].all()
    at_2_120 = (scale == 2.0**120)[:, None].expand_as(got)
    value = codes.view(torch.float8_e4m3fn).float()
    overflow = at_2_120 & (value.abs() >= 256)
    assert overflow.any() and torch.isinf(got)[overflow].all()
    assert torch.isfinite(got)[at_2_120 & (value.abs() <= 240)].all()


# The grid above is not vacuous: a decode that takes the scale from the upper 16 bits of its
# FP32 pattern (exact for 0 and the normal powers of two) differs where the scale is an FP32
# subnormal at or below 2**-134, which those bits drop.
def test_row_scale_decode_grid_detects_a_scale_truncated_to_bf16():
    codes, scale_bits = _decode_cases()
    truncated = (scale_bits >> 16).to(torch.int16).view(torch.bfloat16).double()
    value = codes.view(torch.float8_e4m3fn).double()
    wrong = (value * truncated[:, None]).float().bfloat16().view(torch.int16)
    differs = (wrong != _decode_expected(codes, scale_bits)).any(-1)
    assert differs.any()
    assert scale_bits[differs].max().item() <= 0x8000  # 2**-134


@requires_sm8x
def test_row_scaled_rejects_invalid_inputs():
    q, cache, row_scales, selection = _row_inputs(4, 24, 2, "NHD", 0)
    (k, v), _, _, _ = cache
    table, token_to_req, indices = selection
    args = dict(
        q=q,
        k_cache=k,
        v_cache=v,
        logical_indices=indices,
        block_table=table,
        token_to_req=token_to_req,
        use_prefill_config=False,
        kv_row_scales=row_scales,
    )
    qsa_sparse_paged_attention(**args, backend="default")  # the valid call
    misaligned = torch.empty(row_scales.numel() + 1, device="cuda")[1:].view(
        row_scales.shape
    )
    strided = torch.empty(*row_scales.shape[:-1], 8, device="cuda")[
        ..., ::2
    ]  # last stride 2
    assert strided.shape == row_scales.shape
    bf16 = torch.zeros(k.shape, dtype=torch.bfloat16, device="cuda")
    fp8_plane = torch.zeros_like(k)
    for change, message in (
        ({"output_gate": torch.zeros_like(q)}, "kv_row_scales takes no output_gate"),
        ({"k_scale": 2.0}, "k_scale and v_scale must be 1.0"),
        ({"v_scale": 0.5}, "k_scale and v_scale must be 1.0"),
        ({"kv_row_scales": row_scales.double()}, "float32 view of shape"),
        ({"kv_row_scales": row_scales.half()}, "float32 view of shape"),
        ({"kv_row_scales": row_scales[..., :3]}, "float32 view of shape"),
        ({"kv_row_scales": row_scales[:-1]}, "float32 view of shape"),
        ({"kv_row_scales": row_scales[:, :-1]}, "float32 view of shape"),
        ({"kv_row_scales": misaligned}, "16-byte aligned"),
        ({"kv_row_scales": strided}, "contiguous last dim"),
        ({"k_sf": fp8_plane, "v_sf": fp8_plane}, "only taken with NVFP4"),
        ({"k_cache": bf16, "v_cache": bf16}, "needs a float8_e4m3fn cache"),
        ({"k_cache": k.view(torch.uint8), "v_cache": v.view(torch.uint8)}, "needs a"),
        ({"v_cache": fp8_plane}, "same dtype, shape and strides"),
        ({"sm_scale": 0.0}, "sm_scale must be a positive finite float"),
    ):
        with pytest.raises(ValueError, match=message):
            qsa_sparse_paged_attention(**{**args, **change}, backend="default")


@requires_sm8x
def test_row_scaled_backends():
    q, cache, row_scales, selection = _row_inputs(8, 24, 2, "NHD", 1)
    out = _run_row_scaled(q, cache, row_scales, selection)
    with pytest.raises(NotImplementedError, match="specialized takes no kv_row_scales"):
        _run_row_scaled(q, cache, row_scales, selection, backend="specialized")
    with pytest.raises(ValueError, match="cake backend needs output_gate"):
        _run_row_scaled(q, cache, row_scales, selection, backend="cake")
    # auto serves it with the default backend, even if cake were the auto pick.
    auto = _run_row_scaled(q, cache, row_scales, selection, backend="auto")
    assert torch.equal(auto.view(torch.int16), out.view(torch.int16))


# Only compute capability 8.x is checked, so the other capabilities refuse the row scales.
@pytest.mark.parametrize("capability", [(9, 0), (12, 0)])
def test_row_scaled_is_sm8x_only(capability, monkeypatch):
    q, cache, row_scales, selection = _row_inputs(4, 24, 2, "NHD", 0)
    monkeypatch.setattr(
        flashinfer.sparse, "get_compute_capability", lambda device: capability
    )
    with pytest.raises(
        ValueError, match="kv_row_scales is served on SM80 through SM89"
    ):
        _run_row_scaled(q, cache, row_scales, selection)


# "auto" resolves an FP8 cache to the default backend without asking for the NVFP4-only Cake
# pick, so a pick that would be cake must never be consulted.
@requires_sm8x
def test_row_scaled_auto_never_consults_the_cake_pick(monkeypatch):
    def cake_pick(device):
        raise AssertionError("an FP8 cache must not reach the NVFP4-only auto pick")

    monkeypatch.setattr(flashinfer.sparse, "_qsa_auto_backend", cake_pick)
    q, cache, row_scales, selection = _row_inputs(8, 24, 2, "NHD", 1)
    out = _run_row_scaled(q, cache, row_scales, selection, backend="auto")
    expected = _run_row_scaled(q, cache, row_scales, selection)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


def test_specialized_reason_names_kv_row_scales():
    # GPU-free guard: the reason is the row scales whether or not a gate comes with them.
    q = torch.zeros(2, 64, HEAD_DIM, dtype=torch.bfloat16)
    k = torch.zeros(4, 64, 1, HEAD_DIM, dtype=torch.float8_e4m3fn)
    indices = torch.zeros(2, 2052, dtype=torch.int32)
    scales = torch.zeros(4, 64, 1, 4)
    for has_gate in (True, False):
        reason = _qsa_specialized_unservable_reason(
            q, k, k, indices, 1.0, 1.0, None, None, has_gate, None, scales
        )
        assert reason == "specialized takes no kv_row_scales"


@requires_sm8x
@pytest.mark.parametrize("forced_splits", [2, 33])
def test_row_scaled_split_merge_preserves_unequal_mass_at_large_logits(
    monkeypatch, forced_splits
):
    """Splits with different token counts (64 vs 32) at scaled log2 logits ~ 2**36 must merge
    with weights 2/3 and 1/3 rather than collapsing m + log2(l) into m and returning 1/2."""
    page_size = 64
    num_blocks = 2
    slots = num_blocks * page_size
    q = torch.full((1, 16, HEAD_DIM), 1.0, dtype=torch.bfloat16, device="cuda")
    k_code = torch.tensor(1.0, dtype=torch.float8_e4m3fn).view(torch.uint8).item()
    v0_code = torch.tensor(0.0, dtype=torch.float8_e4m3fn).view(torch.uint8).item()
    v1_code = torch.tensor(1.0, dtype=torch.float8_e4m3fn).view(torch.uint8).item()
    k_bytes = torch.full((slots, 1, HEAD_DIM), k_code, dtype=torch.uint8, device="cuda")
    v_bytes = torch.full(
        (slots, 1, HEAD_DIM), v0_code, dtype=torch.uint8, device="cuda"
    )
    v_bytes[64:96] = v1_code
    scales = torch.full((slots, 1, 4), 1.0, dtype=torch.float32, device="cuda")
    scales[:, :, :2] = 2.0**20  # q @ k = 256 * 2**20 = 2**28
    k, v, row_scales = _assemble_row_cache(k_bytes, v_bytes, scales, "NHD", page_size)
    cache = ((k, v), (None, None), (1.0, 1.0), None)
    table = torch.arange(num_blocks, dtype=torch.int32, device="cuda").unsqueeze(0)
    token_to_req = torch.zeros(1, dtype=torch.int32, device="cuda")
    indices = torch.full((1, WIDTH + 1), -1, dtype=torch.int32, device="cuda")
    indices[0, :64] = torch.arange(64, dtype=torch.int32, device="cuda")
    indices[0, 64:96] = torch.arange(64, 96, dtype=torch.int32, device="cuda")
    indices[0, -1] = 96
    seen = []
    monkeypatch.setattr(
        flashinfer.sparse,
        "_qsa_num_splits",
        lambda *args: (seen.append(forced_splits), forced_splits)[1],
    )
    # Force split-K across the two 64-token tiles: tile 0 has 64 valid (V=0), tile 1 has 32 valid (V=1).
    # With sm_scale = 2**8 / log2(e), scaled log2 logit = 2**36.
    sm_scale = (2.0**8) / math.log2(math.e)
    out = _run_row_scaled(
        q, cache, row_scales, (table, token_to_req, indices), sm_scale=sm_scale
    )
    assert seen == [forced_splits] and forced_splits > 1
    torch.testing.assert_close(
        out, torch.full_like(out, 1.0 / 3.0), rtol=1e-2, atol=1e-2
    )


@requires_sm8x
def test_row_scaled_all_valid_logits_below_old_sentinel():
    """When every valid scaled logit is below -1e20, softmax must still normalize to the
    exact weighted V average instead of flushing the row to zero."""
    page_size = 64
    q = torch.full((1, 16, HEAD_DIM), -1.0, dtype=torch.bfloat16, device="cuda")
    k_code = torch.tensor(1.0, dtype=torch.float8_e4m3fn).view(torch.uint8).item()
    v_code = torch.tensor(2.0, dtype=torch.float8_e4m3fn).view(torch.uint8).item()
    k_bytes = torch.full(
        (page_size, 1, HEAD_DIM), k_code, dtype=torch.uint8, device="cuda"
    )
    v_bytes = torch.full(
        (page_size, 1, HEAD_DIM), v_code, dtype=torch.uint8, device="cuda"
    )
    scales = torch.full((page_size, 1, 4), 1.0, dtype=torch.float32, device="cuda")
    scales[:, :, :2] = 2.0**60  # q @ k = -256 * 2**60 = -2**68
    k, v, row_scales = _assemble_row_cache(k_bytes, v_bytes, scales, "NHD", page_size)
    cache = ((k, v), (None, None), (1.0, 1.0), None)
    table = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
    token_to_req = torch.zeros(1, dtype=torch.int32, device="cuda")
    indices = torch.full((1, WIDTH + 1), -1, dtype=torch.int32, device="cuda")
    indices[0, :16] = torch.arange(16, dtype=torch.int32, device="cuda")
    indices[0, -1] = 16
    # sm_scale = 2**4 -> scaled log2 logit ~ -2**72 << -1e20.
    out = _run_row_scaled(
        q, cache, row_scales, (table, token_to_req, indices), sm_scale=2.0**4
    )
    torch.testing.assert_close(out, torch.full_like(out, 2.0), rtol=1e-2, atol=1e-2)


@requires_sm8x
def test_row_scale_decode_propagates_nan():
    """A NaN row scale must propagate NaN through make_row_scale rather than clamping to 128.0."""
    mod = _decode_module()
    codes = torch.tensor(
        [0x38383838], dtype=torch.int32, device="cuda"
    )  # four 1.0 codes
    scales = torch.tensor([0x7FC00000], dtype=torch.int32, device="cuda")  # qNaN
    out = torch.empty((1, 2), dtype=torch.int32, device="cuda")
    mod.decode(codes, scales, out)
    got = out.view(torch.bfloat16)
    assert torch.isnan(got).all(), f"expected NaN, got {got}"
    # Empty launch (n == 0) must be a clean no-op.
    mod.decode(codes[:0], scales[:0], out[:0])


@pytest.mark.parametrize("kv_dtype", [torch.uint8, torch.bfloat16])
def test_split_merge_nvfp4_and_bf16_large_and_low_logits(monkeypatch, kv_dtype):
    """Unequal-mass split merge at scaled log2 logit ~ 2**36 (including NVFP4 kOneWarp=true at
    num_splits=2) and all-valid logits below -1e20 must match exact values."""
    page_size = 64
    num_blocks = 2
    if kv_dtype == torch.uint8:
        k_data = torch.full(
            (num_blocks, page_size, 1, HEAD_DIM // 2),
            0x22,
            dtype=torch.uint8,
            device="cuda",
        )  # E2M1 1.0
        v_data = torch.zeros_like(k_data)
        v_data[1, :32] = 0x22  # V = 1.0 on split 1's 32 valid tokens
        k_sf = torch.full(
            (num_blocks, page_size, 1, HEAD_DIM // 16), 256.0, device="cuda"
        ).to(torch.float8_e4m3fn)
        v_sf = torch.full(
            (num_blocks, page_size, 1, HEAD_DIM // 16), 1.0, device="cuda"
        ).to(torch.float8_e4m3fn)
        k_scale = 2.0**8
        gate = torch.zeros((1, 16, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
        gate_scale = 0.5  # sigmoid(0) = 0.5
        cache = ((k_data, v_data), (k_sf, v_sf), (k_scale, 1.0), None)
        q_val = 2.0**4  # q @ k = 256 * 16 * 256 = 2**20; * 2**8 * 2**8 = 2**36
    else:
        k_data = torch.full(
            (num_blocks, page_size, 1, HEAD_DIM),
            2.0**20,
            dtype=torch.bfloat16,
            device="cuda",
        )
        v_data = torch.zeros_like(k_data)
        v_data[1, :32] = 1.0
        k_scale = 1.0
        gate = None
        gate_scale = 1.0
        cache = ((k_data, v_data), (None, None), (1.0, 1.0), None)
        q_val = 1.0
    table = torch.arange(num_blocks, dtype=torch.int32, device="cuda").unsqueeze(0)
    token_to_req = torch.zeros(1, dtype=torch.int32, device="cuda")
    indices = torch.full((1, WIDTH + 1), -1, dtype=torch.int32, device="cuda")
    indices[0, :64] = torch.arange(64, dtype=torch.int32, device="cuda")
    indices[0, 64:96] = torch.arange(64, 96, dtype=torch.int32, device="cuda")
    indices[0, -1] = 96
    q = torch.full((1, 16, HEAD_DIM), q_val, dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(flashinfer.sparse, "_qsa_num_splits", lambda *args: 2)
    sm_scale = (2.0**8) / math.log2(math.e)
    out = _run(q, cache, (table, token_to_req, indices), gate, sm_scale=sm_scale)
    expected = (1.0 / 3.0) * gate_scale
    torch.testing.assert_close(
        out, torch.full_like(out, expected), rtol=2e-2, atol=2e-2
    )
    # Low-logit case: all valid scaled logits << -1e20.
    if kv_dtype == torch.uint8:
        q_neg = torch.full(
            (1, 16, HEAD_DIM), -(2.0**60), dtype=torch.bfloat16, device="cuda"
        )
        cache_low = ((k_data, v_data), (k_sf, v_sf), (2.0**8, 1.0), None)
        sm_low = 2.0**4
    else:
        q_neg = torch.full((1, 16, HEAD_DIM), -1.0, dtype=torch.bfloat16, device="cuda")
        k_data_low = torch.full(
            (num_blocks, page_size, 1, HEAD_DIM),
            2.0**60,
            dtype=torch.bfloat16,
            device="cuda",
        )
        cache_low = ((k_data_low, v_data), (None, None), (1.0, 1.0), None)
        sm_low = 2.0**4
    out_low = _run(
        q_neg, cache_low, (table, token_to_req, indices), gate, sm_scale=sm_low
    )
    torch.testing.assert_close(
        out_low, torch.full_like(out_low, expected), rtol=2e-2, atol=2e-2
    )


@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.uint8])
def test_split_merge_large_v_scale_no_overflow(monkeypatch, kv_dtype):
    """With large v_scale (2**118) and num_splits > 1, output_scale must be applied once after
    split normalization so split-K does not overflow to +Inf."""
    page_size = 64
    num_blocks = 4
    v_scale = 2.0**118
    if kv_dtype == torch.float8_e4m3fn:
        k_data = torch.full(
            (num_blocks, page_size, 1, HEAD_DIM), 1.0, device="cuda"
        ).to(torch.float8_e4m3fn)
        v_data = k_data.clone()
        cache = ((k_data, v_data), (None, None), (1.0, v_scale), None)
    else:
        k_data = torch.full(
            (num_blocks, page_size, 1, HEAD_DIM // 2),
            0x22,
            dtype=torch.uint8,
            device="cuda",
        )
        v_data = k_data.clone()
        sf = torch.full(
            (num_blocks, page_size, 1, HEAD_DIM // 16), 1.0, device="cuda"
        ).to(torch.float8_e4m3fn)
        cache = ((k_data, v_data), (sf, sf), (1.0, v_scale), None)
    table = torch.arange(num_blocks, dtype=torch.int32, device="cuda").unsqueeze(0)
    token_to_req = torch.zeros(1, dtype=torch.int32, device="cuda")
    indices = torch.full((1, WIDTH + 1), -1, dtype=torch.int32, device="cuda")
    n_valid = num_blocks * page_size
    indices[0, :n_valid] = torch.arange(n_valid, dtype=torch.int32, device="cuda")
    indices[0, -1] = n_valid
    q = torch.full((1, 16, HEAD_DIM), 1.0, dtype=torch.bfloat16, device="cuda")
    gate = torch.zeros((1, 16, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    monkeypatch.setattr(flashinfer.sparse, "_qsa_num_splits", lambda *args: 1)
    out1 = _run(q, cache, (table, token_to_req, indices), gate)
    monkeypatch.setattr(flashinfer.sparse, "_qsa_num_splits", lambda *args: 4)
    out4 = _run(q, cache, (table, token_to_req, indices), gate)
    assert torch.isfinite(out1).all() and torch.isfinite(out4).all()
    assert torch.equal(out4.view(torch.int16), out1.view(torch.int16))


@requires_sm8x
def test_row_scaled_non_pow2_masked_split0_and_sm_scale(monkeypatch):
    """Non-power-of-two row scales truncate to BF16 precision, an all-masked split 0 merges
    cleanly with a valid split 1, and random logits with non-default sm_scale match ref."""
    # Non-power-of-two scale truncation check in decode fixture.
    mod = _decode_module()
    codes = torch.tensor([0x38383838], dtype=torch.int32, device="cuda")
    s_val = torch.tensor([1.0 + 2.0**-7 + 2.0**-8], dtype=torch.float32, device="cuda")
    out = torch.empty((1, 2), dtype=torch.int32, device="cuda")
    mod.decode(codes, s_val.view(torch.int32), out)
    # splat_bf16 truncates the lower 16 mantissa bits of the FP32 scale.
    expected_bf16_bits = (s_val.view(torch.int32) >> 16).to(torch.int16).item()
    assert torch.equal(
        out.view(torch.int16),
        torch.full((1, 4), expected_bf16_bits, dtype=torch.int16, device="cuda"),
    )
    # All-masked split 0, valid split 1.
    q, cache, row_scales, selection = _row_inputs(1, 24, 2, "NHD", 7)
    table, token_to_req, indices = selection
    masked_idx = torch.full_like(indices, -1)
    masked_idx[0, 64:80] = torch.arange(64, 80, dtype=torch.int32, device="cuda")
    masked_idx[0, -1] = 80
    monkeypatch.setattr(flashinfer.sparse, "_qsa_num_splits", lambda *args: 2)
    out_m = _run_row_scaled(
        q, cache, row_scales, (table, token_to_req, masked_idx), sm_scale=0.1
    )
    monkeypatch.setattr(flashinfer.sparse, "_qsa_num_splits", lambda *args: 1)
    ref_m = _run_row_scaled(
        q, cache, row_scales, (table, token_to_req, masked_idx), sm_scale=0.1
    )
    assert out_m.isfinite().all()
    torch.testing.assert_close(out_m, ref_m, rtol=1e-2, atol=1e-2)
    # Non-default sm_scale with random logits matches reference.
    out_s = _run_row_scaled(q, cache, row_scales, selection, sm_scale=0.125)
    ref_s = _reference(
        q, cache, selection, None, 1, torch.float8_e4m3fn, sm_scale=0.125
    )[0]
    torch.testing.assert_close(out_s.float(), ref_s.float(), rtol=2e-2, atol=2e-2)


def test_k_scale_consistency_and_fi_trace_schemas():
    """sm_scale=None and explicit 1/sqrt(256) enforce identical k_scale bounds, bool is rejected,
    and plain FP8 vs row-scaled FP8 expose distinct, self-consistent fi_trace schemas."""
    q, cache, row_scales, selection = _row_inputs(4, 24, 2, "NHD", 0)
    (k, v), _, _, _ = cache
    table, token_to_req, indices = selection
    gate = torch.zeros_like(q)
    base = dict(
        q=q,
        k_cache=k,
        v_cache=v,
        logical_indices=indices,
        block_table=table,
        token_to_req=token_to_req,
        use_prefill_config=False,
        v_scale=1.0,
        output_gate=gate,
        backend="default",
    )
    for bad_k in (float("nan"), float("inf"), 1e38, 1e-50, True):
        for sm in (None, 1.0 / math.sqrt(HEAD_DIM)):
            with pytest.raises(ValueError):
                qsa_sparse_paged_attention(**base, k_scale=bad_k, sm_scale=sm)
    # k_scale == 0.0 is consistent between sm_scale=None and explicit 1/sqrt(256).
    out_none = qsa_sparse_paged_attention(**base, k_scale=0.0, sm_scale=None)
    out_exp = qsa_sparse_paged_attention(
        **base, k_scale=0.0, sm_scale=1.0 / math.sqrt(HEAD_DIM)
    )
    assert torch.equal(out_none.view(torch.int16), out_exp.view(torch.int16))
    # fi_trace schemas for plain FP8 and row-scaled FP8 are distinct and valid.
    plain_schema = qsa_sparse_paged_attention.fi_trace(**base, k_scale=1.0)
    row_schema = qsa_sparse_paged_attention.fi_trace(
        **{**base, "output_gate": None, "kv_row_scales": row_scales}, k_scale=1.0
    )
    assert plain_schema["name"] != row_schema["name"]
    for schema in (plain_schema, row_schema):
        axes = set(schema["axes"].keys())
        for spec in (*schema["inputs"].values(), *schema["outputs"].values()):
            assert spec["dtype"] != "unknown"
            if spec["shape"] is not None:
                for dim in spec["shape"]:
                    assert dim in axes, f"undeclared axis {dim} in {schema['name']}"
