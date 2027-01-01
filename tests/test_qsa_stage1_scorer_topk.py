# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Paged QSA token selection, packed bitmaps and Stage-2 handoff."""

import pytest
import torch

import flashinfer
from flashinfer.utils import get_compute_capability
from tests.attention.test_qsa import _allowed, _check_forward, _inputs


@pytest.fixture(autouse=True)
def _require_sm80():
    if (
        not torch.cuda.is_available()
        or get_compute_capability(torch.device("cuda"))[0] < 8
    ):
        pytest.skip("QSA scorer requires SM80+")


def _i32(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def _reference(q, cache, pages, ptr, lengths, top_k, requests, reduction, bases, width):
    rows, heads, dim = q.shape
    kv_heads = cache.shape[2]
    selected = torch.full((rows, top_k), -1, dtype=torch.int32, device=q.device)
    bitmap = torch.zeros((rows, width), dtype=torch.uint8, device=q.device)
    for row, (req, length, base) in enumerate(
        zip(requests, lengths, bases, strict=True)
    ):
        if not length:
            continue
        keys = cache[pages[ptr[req] : ptr[req + 1]].long()].reshape(-1, kv_heads, dim)
        queries = q[row].reshape(kv_heads, heads // kv_heads, dim)
        dots = torch.einsum("hgd,nhd->nhg", queries.float(), keys[:length].float())
        if reduction == "max":
            scores = dots.amax(-1).sum(-1)
        elif reduction == "mean":
            scores = dots.mean(-1).sum(-1)
        else:
            scores = dots.relu().sum((-1, -2))
        order = scores.argsort(descending=True, stable=True)[:top_k]
        selected[row, : order.numel()] = order.int()
        bitmap[row, base + (order // 4).unique()] = 1
    return selected, bitmap


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group", [1, 4, 8])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("reduction", ["max", "mean", "sum_relu"])
def test_paged_ragged(dtype, group, dim, page_size, reduction):
    torch.manual_seed(8086)
    # Multiple causal prefixes share pages. Neither the requests nor the physical
    # pages are sorted. Dyadic inputs make even the close ties exact in FP32.
    lengths = [0, 3, 17, 18, 65, 1061, 2157, 16]
    requests = [0, 1, 2, 3, 3, 3, 4, 1]
    ptr = [0]
    starts = [0]
    for length in [0, 16, 17, 1061, 2157]:
        ptr.append(ptr[-1] + (length + page_size - 1) // page_size)
        starts.append(starts[-1] + (length + 3) // 4)
    bases = [starts[r] for r in requests]
    pages = torch.randperm(ptr[-1], dtype=torch.int32, device="cuda")
    q = (
        torch.randint(-16, 17, (len(lengths), 2 * group, dim), device="cuda").to(dtype)
        / 16
    )
    # Padded, HND-backed keys exposed as NHD views.
    cache = torch.randint(-16, 17, (ptr[-1], 2, page_size, dim + 8), device="cuda").to(
        dtype
    )
    cache = (cache / 16).transpose(1, 2)[..., :dim]
    expected = _reference(
        q, cache, pages, ptr, lengths, 17, requests, reduction, bases, starts[-1]
    )
    actual = flashinfer.qsa_fused_scorer_topk(
        q,
        cache,
        pages,
        _i32(ptr),
        _i32(lengths),
        17,
        token_to_req=_i32(requests),
        reduction=reduction,
        return_bitmap=True,
        blk_base=_i32(bases),
        num_blocks=starts[-1],
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("top_k", [1, 31, 512, 513, 2051, 3072, 3073, 5000, 5400])
def test_stable_merge_and_padding(top_k):
    q = torch.ones(3, 4, 128, device="cuda", dtype=torch.bfloat16)
    cache = torch.zeros(84, 64, 1, 128, device="cuda", dtype=q.dtype)
    cache[..., 0] = (torch.arange(84 * 64, device="cuda").view(84, 64, 1) % 7) - 9
    # The first two requests alias physical pages in the long request.
    pages = _i32([2, 3, *reversed(range(84))])
    ptr, lengths = [0, 1, 2, 86], [0, 2, 5319]
    expected = _reference(
        q, cache, pages, ptr, lengths, top_k, range(3), "max", [0] * 3, 1330
    )
    got = flashinfer.qsa_fused_scorer_topk(
        q,
        cache,
        pages,
        _i32(ptr),
        _i32(lengths),
        top_k,
        return_bitmap=True,
        num_blocks=1330,
    )
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_indices_only_and_unchecked_bounds():
    q = torch.ones(2, 1, 64, dtype=torch.bfloat16, device="cuda")
    cache = torch.zeros(1, 16, 1, 64, dtype=q.dtype, device=q.device)
    cache[0, :, 0, 0] = torch.arange(16, device=q.device)
    lengths = _i32([3, 5])
    pages = _i32([0, 0])
    ptr = _i32([0, 1, 2])
    actual = flashinfer.qsa_fused_scorer_topk(q, cache, pages, ptr, lengths, 4)
    torch.testing.assert_close(actual, _i32([[2, 1, 0, -1], [4, 3, 2, 1]]))
    # The no-readback path must guard a bad page and an out-of-range end pointer.
    pages[0] = -1
    ptr[-1] = 3
    actual = flashinfer.qsa_fused_scorer_topk(
        q, cache, pages, ptr, lengths, 4, validate_metadata=False
    )
    assert (actual == -1).all()


def test_empty_and_wide_bitmap():
    q = torch.ones(2, 1, 64, dtype=torch.float16, device="cuda")
    cache = torch.zeros(1, 16, 1, 64, dtype=q.dtype, device=q.device)
    # A four-token block on each side of the shared bitset's 32768-column boundary.
    ids, bits = flashinfer.qsa_fused_scorer_topk(
        q,
        cache,
        _i32([0]),
        _i32([0, 0, 1]),
        _i32([0, 8]),
        8,
        return_bitmap=True,
        blk_base=_i32([0, 32767]),
        num_blocks=32769,
    )
    assert ids.tolist() == [[-1] * 8, list(range(8))]
    assert bits.nonzero().tolist() == [[1, 32767], [1, 32768]]
    ids, bits = flashinfer.qsa_fused_scorer_topk(
        q[:0],
        cache[:0],
        _i32([]),
        _i32([0]),
        _i32([]),
        8,
        return_bitmap=True,
    )
    assert ids.shape == (0, 8) and bits.shape == (0, 0)


def test_empty_page_table_bitmap_bounds():
    q = torch.ones(1, 1, 64, dtype=torch.float16, device="cuda")
    cache = torch.empty(0, 16, 1, 64, dtype=q.dtype, device=q.device)

    def run(base):
        return flashinfer.qsa_fused_scorer_topk(
            q,
            cache,
            _i32([]),
            _i32([0, 0]),
            _i32([0]),
            1,
            return_bitmap=True,
            blk_base=_i32([base]),
        )

    ids, bits = run(0)
    assert ids.item() == -1 and bits.shape == (1, 0)
    for base in (-1, 1):
        with pytest.raises(ValueError, match="bounds"):
            run(base)


def test_graph_replay():
    q = torch.ones(2, 1, 64, device="cuda", dtype=torch.float16)
    cache = torch.zeros(3, 16, 1, 64, device="cuda", dtype=q.dtype)
    cache[..., 0] = torch.arange(48, device="cuda").reshape(3, 16, 1)
    pages, ptr, lengths = _i32([0, 1, 2]), _i32([0, 2, 3]), _i32([31, 16])

    def run():
        return flashinfer.qsa_fused_scorer_topk(
            q, cache, pages, ptr, lengths, 5, return_bitmap=True
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        initial = run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    graph.replay()
    torch.testing.assert_close(captured, initial)
    for new_ptr, new_lengths in [([0, 1, 3], [2, 29]), ([0, 0, 3], [0, 0])]:
        q.neg_()
        cache[2].neg_()
        pages.copy_(_i32([1, 2, 0]))
        ptr.copy_(_i32(new_ptr))
        lengths.copy_(_i32(new_lengths))
        graph.replay()
        expected = _reference(
            q, cache, pages, new_ptr, new_lengths, 5, [0, 1], "max", [0, 0], 12
        )
        torch.testing.assert_close(captured, expected)


def _packed_selection():
    lengths = (3, 17, 37)
    data = _inputs(lengths=lengths)
    pages, ptr, requests = [], [0], []
    for req, keys in enumerate(data["k"].split(lengths)):
        requests.extend([req] * len(keys))
        pages.extend(
            torch.nn.functional.pad(keys, (0, 0, 0, 0, 0, (-len(keys)) % 16)).split(16)
        )
        ptr.append(len(pages))
    cache = torch.stack(pages)
    visible = data["hi"] - data["tok_base"] + 1
    indices, bitmap = flashinfer.qsa_fused_scorer_topk(
        data["q"],
        cache,
        _i32(range(len(pages))),
        _i32(ptr),
        visible,
        3,
        token_to_req=_i32(requests),
        return_bitmap=True,
        blk_base=data["blk_base"],
        num_blocks=data["block_first"].numel(),
    )
    data["sel_blocks"] = bitmap
    # Check the block expansion independently of the Stage-2 bitmap consumer.
    rel = data["hi"][None, :] - data["tok_base"][:, None]
    allowed = (
        (rel >= 0)
        & (rel < visible[:, None])
        & (
            (
                (rel[:, :, None] // 4 == indices[:, None, :] // 4)
                & (indices[:, None, :] >= 0)
            ).any(-1)
        )
    )
    torch.testing.assert_close(_allowed(data), allowed)
    return data, indices, allowed


def test_qsa_forward_bitmap():
    if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("cuDNN qsa_forward requires SM100, SM103 or SM107")
    data, _, _ = _packed_selection()
    _check_forward(flashinfer.qsa_forward(**data), data, 1 / 16)


@pytest.mark.parametrize("expand_blocks", [False, True])
def test_qsa_sparse_paged_handoff(expand_blocks):
    if get_compute_capability(torch.device("cuda"))[0] not in (8, 9, 12):
        pytest.skip("Default BF16 paged QSA requires SM8x, SM9x or SM12x")
    data, indices, allowed = _packed_selection()
    q, k, v = (data[name] for name in ("q", "k", "v"))
    tokens = data["hi"]
    # Here Stage 2 packs the three requests into one physical page. Translate
    # local IDs to that page and append the valid count expected by the API.
    if expand_blocks:
        positions = torch.where(_allowed(data), tokens[None, :], -1)
    else:
        positions = torch.where(indices >= 0, indices + data["tok_base"][:, None], -1)
        allowed = (positions[:, :, None] == tokens[None, None, :]).any(1)
    count = (positions >= 0).sum(1, keepdim=True, dtype=torch.int32)
    positions = positions.sort(descending=True).values
    packed = torch.cat((positions, count), dim=1)

    def page(x):
        return torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 64 - len(x))).unsqueeze(0)

    actual = flashinfer.qsa_sparse_paged_attention(
        q,
        page(k),
        page(v),
        packed,
        _i32([[0]]),
        torch.zeros_like(tokens),
        use_prefill_config=True,
        backend="default",
    )
    scores = torch.einsum("thd,sd->hts", q.float(), k[:, 0].float()) / 16
    probs = scores.masked_fill(~allowed[None], -torch.inf).softmax(-1)
    expected = torch.einsum("hts,sd->thd", probs, v[:, 0].float())
    torch.testing.assert_close(actual.float(), expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("top_k", 0, "top_k"),
        ("top_k", True, "top_k"),
        ("top_k", 2**31, "top_k"),
        ("reduction", "sum", "reduction"),
        ("num_blocks", 1, "bounds"),
        ("kv_indptr", [0, 2, 1, 3], "nondecreasing"),
        ("kv_indptr", [1, 1, 2, 3], "zero"),
        ("kv_indptr", [0, 1, 2, 2], "span"),
        ("kv_page_indices", [0, -1, 1], "physical"),
        ("kv_page_indices", [0, 1, 3], "physical"),
        ("seq_lens", [-1, 2, 3], "bounds"),
        ("seq_lens", [17, 2, 3], "bounds"),
        ("token_to_req", [0, 1, 3], "bounds"),
        ("blk_base", [0, -1, 0], "bounds"),
    ],
)
def test_invalid_metadata(field, value, match):
    args = dict(
        q=torch.zeros(3, 4, 64, device="cuda", dtype=torch.float16),
        k_cache=torch.zeros(3, 16, 1, 64, device="cuda", dtype=torch.float16),
        kv_page_indices=_i32([0, 1, 2]),
        kv_indptr=_i32([0, 1, 2, 3]),
        seq_lens=_i32([8, 2, 3]),
        top_k=5,
        return_bitmap=True,
    )
    args[field] = _i32(value) if isinstance(value, list) else value
    with pytest.raises(ValueError, match=match):
        flashinfer.qsa_fused_scorer_topk(**args)


def test_invalid_layouts():
    q = torch.zeros(1, 4, 64, dtype=torch.float16, device="cuda")
    k = torch.zeros(1, 16, 1, 64, dtype=q.dtype, device=q.device)

    def run(q, k, pages):
        return flashinfer.qsa_fused_scorer_topk(q, k, pages, _i32([0, 1]), _i32([1]), 1)

    for query, keys, pages, match in (
        (q, k.bfloat16(), _i32([0]), "dtype"),
        (q.float(), k.float(), _i32([0]), "dtype"),
        (q[..., :48], k[..., :48], _i32([0]), "head_dim"),
        (q, k[:, :15], _i32([0]), "page_size"),
        (q, k.expand(-1, -1, 3, -1), _i32([0]), "Hq"),
        (q, k, _i32([0]).long(), "int32"),
        (q, k.cpu(), _i32([0]), "CUDA"),
        (q, k, _i32([0]).cpu(), "int32"),
        (
            q,
            torch.zeros(1025, device=q.device, dtype=q.dtype)[1:].view_as(k),
            _i32([0]),
            "aligned",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            run(query, keys, pages)
