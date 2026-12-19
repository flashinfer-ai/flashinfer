"""Exercise append grids across narrow, wide and empty ragged batches."""

import pytest
import torch

import flashinfer


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize(
    "heads,dim",
    [
        (1, 64),
        (3, 64),
        (1, 128),
        (7, 128),
        (8, 128),
        (9, 128),
        (33, 256),
        (80, 128),
        (35, 512),
    ],
)
@pytest.mark.parametrize("page", [1, 7, 16])
def test_append_tiles(dtype, layout, heads, dim, page):
    # Three requests, including an idle middle sequence. Write selected
    # positions out of order, preserving the rest of each physical page.
    ids = torch.tensor([2, 0, 2, 0, 0], device="cuda", dtype=torch.int32)
    pos = ids.new_tensor([page, 0, page - 1, page + 1, page])
    ptr = ids.new_tensor([0, 3, 4, 6])
    pages = ids.new_tensor([5, 0, 4, 3, 2, 1])
    last = ids.new_tensor([1, 1, 1])
    if page > 1:
        ptr = ids.new_tensor([0, 2, 3, 5])
        last = ids.new_tensor([2, 1, 1])
    k = torch.randn(5, heads + 1, dim, dtype=dtype, device="cuda")[:, :heads]
    v = torch.randn(5, heads * 2, dim, dtype=dtype, device="cuda")[:, ::2]
    shape = (page, heads) if layout == "NHD" else (heads, page)
    cache = k.new_full((6, 2, *shape, dim), -1)

    def append():
        flashinfer.append_paged_kv_cache(
            k, v, ids, pos, cache, pages, ptr, last, layout
        )

    append()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        append()
    for _ in range(2):
        cache.fill_(-1)
        pages.copy_(pages.roll(1))
        k.neg_()
        graph.replay()
        expected = torch.full_like(cache, -1)
        target = expected if layout == "NHD" else expected.transpose(2, 3)
        physical = pages[ptr[ids.long()] + pos // page]
        target[physical, 0, pos % page] = k
        target[physical, 1, pos % page] = v
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [0, 1, 17, 257, 1024, 1025, 8192])
@pytest.mark.parametrize("mla", [False, True])
def test_append_partial_and_empty(tokens, mla):
    pos = torch.arange(tokens, device="cuda", dtype=torch.int32)
    ids = torch.zeros_like(pos)
    count = max(1, (tokens + 15) // 16)
    pages = torch.arange(count, device="cuda", dtype=torch.int32).flip(0)
    meta = (
        pages,
        pos.new_tensor([0, count]),
        pos.new_tensor([(max(tokens, 1) - 1) % 16 + 1]),
    )

    def make(width):
        return torch.randn(tokens, width, dtype=torch.float16, device="cuda")

    if mla:
        k, v = make(512), make(64)
        a, b = [k.new_zeros(count, 16, d) for d in (512, 64)]
        flashinfer.append_paged_mla_kv_cache(k, v, ids, pos, a, b, *meta)
    else:
        k, v = make(64).unsqueeze(1), make(64).unsqueeze(1)
        a, b = [k.new_zeros(count, 16, 1, 64) for _ in range(2)]
        flashinfer.append_paged_kv_cache(k, v, ids, pos, (a, b), *meta)
    for src, dst in ((k, a), (v, b)):
        expected = torch.zeros_like(dst)
        expected[pages[pos // 16], pos % 16] = src
        torch.testing.assert_close(dst, expected, atol=0, rtol=0)


@pytest.mark.parametrize("heads", [64, 65])
def test_large_append_head_limit(heads):
    # One more head exceeds 1024 threads if all heads share one CTA.
    n = 1025
    x = torch.randn(2, n, heads, 128, dtype=torch.float16, device="cuda")
    pages = torch.arange(n, device="cuda", dtype=torch.int32)
    cache = x.new_zeros(n, 2, 1, heads, 128)
    flashinfer.append_paged_kv_cache(
        x[0],
        x[1],
        pages * 0,
        pages,
        cache,
        pages,
        pages.new_tensor([0, n]),
        pages.new_tensor([1]),
    )
    torch.testing.assert_close(cache[:, :, 0], x.transpose(0, 1), atol=0, rtol=0)
