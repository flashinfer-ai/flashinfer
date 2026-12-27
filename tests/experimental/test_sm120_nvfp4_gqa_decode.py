# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Tests of ``trtllm_batch_decode_with_kv_cache(..., backend="sm120_cute")``.

The reference decodes the NVFP4 pages in PyTorch and computes the attention in FP32. The kernel
tests skip without an SM120 GPU. The tests of the page layout, the routing and the rejected
arguments run on CPU.
"""

import math
import random

import pytest
import torch

import flashinfer.api_logging as api_logging
import flashinfer.decode as decode
from flashinfer.api_logging import ExperimentalWarning
from flashinfer.experimental.sm120_nvfp4_gqa_decode import (
    PAGE_BYTES,
    page_pool_views,
    workspace_size,
)
from flashinfer.utils import is_sm120a_supported

HEADS, KV_HEADS, DIM, PAGE = 32, 2, 128, 64
GROUP = HEADS // KV_HEADS
# Largest relative L2 error of the output of one request: up to 0.0009 was measured where a few keys
# hold the weight, and up to 0.0025 (XQA: 0.0043) where many share it and their values average out.
MAX_REL_L2, MAX_REL_L2_FLAT = 0.002, 0.004
# The same for one row (one query token and head): up to 0.0040 was measured.
MAX_ROW_L2 = 0.005


def is_sm120() -> bool:
    return torch.cuda.is_available() and is_sm120a_supported(torch.device("cuda"))


sm120_only = pytest.mark.skipif(not is_sm120(), reason="needs an SM120 GPU")


def fp4_values(device):
    code = torch.arange(16, device=device)
    exponent, mantissa = (code >> 1) & 3, (code & 1).float()
    magnitude = torch.where(
        exponent == 0, 0.5 * mantissa, (1 + 0.5 * mantissa) * 2.0 ** (exponent - 1)
    )
    return torch.where(code >= 8, -magnitude, magnitude)


def dequantize(data, scale):
    """uint8 ``[..., 64]`` (low nibble first) and E4M3 ``[..., 8]`` to FP32 ``[..., 128]``."""
    table = fp4_values(data.device)
    values = torch.stack((table[(data & 15).long()], table[(data >> 4).long()]), -1)
    return values.flatten(-2) * scale.float().repeat_interleave(16, -1)


def reference(query, pool, block_tables, seq_lens):
    (k, v), (ks, vs) = page_pool_views(pool)
    batch = block_tables.shape[0]
    t = query.shape[0] // batch
    out = torch.empty(query.shape, dtype=torch.float32, device=query.device)
    step = torch.arange(t, device=query.device)
    for b, n in enumerate(seq_lens.tolist()):
        pages = block_tables[b, : (n + PAGE - 1) // PAGE].long()
        keys = dequantize(k[pages], ks[pages]).flatten(0, 1)[:n]
        values = dequantize(v[pages], vs[pages]).flatten(0, 1)[:n]
        # Token j of the block is token n - t + j of the request and sees itself and all before.
        hidden = torch.arange(n, device=query.device)[None] > (n - t + step)[:, None]
        q = query[b * t : (b + 1) * t].float().view(t, KV_HEADS, GROUP, DIM)
        for g in range(KV_HEADS):
            score = q[:, g] @ keys[:, g].T * DIM**-0.5
            p = score.masked_fill(hidden[:, None], -math.inf).softmax(-1)
            out[b * t : (b + 1) * t, g * GROUP : (g + 1) * GROUP] = p @ values[:, g]
    return out


def make_case(
    t, lengths, seed=0, spare_pages=0, stale=0x7E, sharpness=1.0, device="cuda"
):
    """A page pool in random physical order, and queries that attend to a few tokens each.

    A quarter of the heads point at the last token their row may see, a quarter at the next one,
    which is hidden, and one head at token 0, so an error of one token in either end shows. These
    tokens get nearly all the weight. A ``sharpness`` below 1 spreads it over many keys.
    The unused end of each last page has the scale byte ``stale``: 0x7E is the largest finite E4M3
    value and 0x7F is NaN. Unused block-table entries point at a page full of them.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    batch = len(lengths)
    counts = [(n + PAGE - 1) // PAGE for n in lengths]
    total = sum(counts) + 1 + spare_pages
    pool = torch.randint(0, 256, (total, PAGE_BYTES), dtype=torch.uint8, device=device)
    pool.random_(0, 256, generator=gen)
    (k, v), (ks, vs) = page_pool_views(pool)
    for scale in (ks, vs):
        # Scales between 2**-4 and 1.875 * 2**-1.
        raw = scale.view(torch.uint8)
        raw.random_(0x18, 0x38, generator=gen)
    order = torch.randperm(total, generator=gen, device=device)
    trap, order = int(order[0]), order[1:]
    max_pages = max(counts) + 1
    tables = torch.full((batch, max_pages), trap, dtype=torch.int32, device=device)

    def poison(page, start, scale_byte=0x7E):
        for data, scale in ((k, ks), (v, vs)):
            data[page, start:] = 0x77
            scale.view(torch.uint8)[page, start:] = scale_byte

    poison(trap, 0)
    query = torch.empty(batch * t, HEADS, DIM, device=device)
    first = 0
    for b, (n, count) in enumerate(zip(lengths, counts, strict=True)):
        pages = order[first : first + count]
        first += count
        tables[b, :count] = pages.int()
        if n % PAGE:
            poison(int(pages[-1]), n % PAGE)
        # Each row points along the key of one token.
        last = n - t + torch.arange(t, device=device)[:, None]
        pick = torch.rand(t, HEADS, generator=gen, device=device) * (last + 1)
        pick = pick.long().minimum(last)
        pick[:, 0::4] = last
        pick[:, 1::4] = (last + 1).clamp(max=count * PAGE - 1)
        pick[:, 2] = 0
        keys = dequantize(k[pages], ks[pages]).flatten(0, 1)
        head = torch.arange(HEADS, device=device) // GROUP
        target = keys[pick, head.expand(t, -1)]
        noise = torch.randn(target.shape, generator=gen, device=device)
        scaled = target / target.norm(dim=-1, keepdim=True) * 60 + noise
        query[b * t : (b + 1) * t] = scaled * sharpness
        if n % PAGE:
            poison(int(pages[-1]), n % PAGE, stale)
    poison(trap, 0, stale)
    return dict(
        query=query.to(torch.bfloat16),
        pool=pool,
        block_tables=tables,
        seq_lens=torch.tensor(lengths, dtype=torch.uint32, device=device),
    )


def call(case, t, workspace=None, **overrides):
    kv_cache, kv_cache_sf = page_pool_views(case["pool"])
    if workspace is None:
        size = workspace_size(t, case["query"].device)
        workspace = torch.empty(size, dtype=torch.uint8, device=case["query"].device)
    kwargs = dict(
        query=case["query"],
        kv_cache=kv_cache,
        workspace_buffer=workspace,
        block_tables=case["block_tables"],
        seq_lens=case["seq_lens"],
        max_seq_len=case["block_tables"].shape[1] * PAGE,
        bmm1_scale=DIM**-0.5,
        bmm2_scale=1.0,
        kv_layout="NHD",
        backend="sm120_cute",
        q_len_per_req=t,
        kv_cache_sf=kv_cache_sf,
    )
    kwargs.update(overrides)
    return decode.trtllm_batch_decode_with_kv_cache(**kwargs)


def errors(out, case, rows=False):
    """Relative L2 error of each request's output, or of each row."""
    ref = reference(case["query"], case["pool"], case["block_tables"], case["seq_lens"])
    assert out.dtype == torch.bfloat16 and out.shape == ref.shape
    assert torch.isfinite(out).all()
    shape = (-1, DIM) if rows else (case["block_tables"].shape[0], -1)
    difference = (out.float() - ref).view(shape).norm(dim=1)
    return difference / ref.view(shape).norm(dim=1)


def check(out, case, limit=MAX_REL_L2):
    assert errors(out, case).max() <= limit
    assert errors(out, case, rows=True).max() <= MAX_ROW_L2


@sm120_only
@pytest.mark.parametrize("stale", [0x7E, 0x7F], ids=["stale_max", "stale_nan"])
@pytest.mark.parametrize("t", range(1, 17))
def test_matches_reference(t, stale):
    lengths = [t, t + 1, 63 + t, 64 + t, 65 + t, 4097, 640, 20000, 7001]
    case = make_case(t, lengths, seed=t, stale=stale)
    check(call(case, t), case)


@sm120_only
@pytest.mark.parametrize("sharpness", [1.0, 0.03])
@pytest.mark.parametrize("t", [1, 6, 16])
def test_no_less_accurate_than_xqa(t, sharpness, record_property):
    lengths = [t, t + 1, 63 + t, 64 + t, 65 + t, 4097, 640, 20000, 7001]
    case = make_case(t, lengths, seed=t, sharpness=sharpness)
    words = [(2 << j) - 1 for j in range(t)]  # row j sees block tokens 0 to j
    mask = torch.tensor(words, dtype=torch.uint32).view(1, t, 1).view(torch.uint16)
    mask = mask.expand(len(lengths), -1, -1).contiguous().cuda() if t > 1 else None
    workspace = torch.zeros(256 << 20, dtype=torch.uint8, device="cuda")
    xqa = call(case, t, workspace=workspace, backend="xqa", mask=mask)
    worst, worst_xqa = errors(call(case, t), case).max(), errors(xqa, case).max()
    record_property("rel_l2", worst.item())
    record_property("rel_l2_xqa", worst_xqa.item())
    # The first limit shows that XQA and the reference read the same cache format.
    assert worst_xqa <= 0.005
    assert worst <= worst_xqa


@sm120_only
@pytest.mark.parametrize("sharpness", [0.1, 0.03, 0.0])
@pytest.mark.parametrize("t", [1, 4, 6, 13, 16])
def test_every_key_counts(t, sharpness):
    """The weight is spread over many keys, so a dropped page or a wrong small weight shows."""
    lengths = [t, 65 + t, 640, 4097, 20000, 7001]
    for seed, lengths in ((31, lengths), (32, [150_001])):
        case = make_case(t, lengths, seed=seed, sharpness=sharpness)
        check(call(case, t), case, MAX_REL_L2_FLAT)


@sm120_only
def test_pool_above_4_gib():
    """Pages at any distance are reached: byte offsets do not fit in 32 bits."""
    pages = 240_000
    if torch.cuda.mem_get_info()[0] < 2 * pages * PAGE_BYTES:
        pytest.skip("needs 9 GB of free GPU memory")
    t = 6
    case = make_case(t, [30_000, 500, 90_001], seed=11, spare_pages=pages)
    assert int(case["block_tables"].max()) * PAGE_BYTES > 2**32
    check(call(case, t), case)


@sm120_only
@pytest.mark.parametrize("t", [1, 6, 16])
@pytest.mark.parametrize("shift", [-1, 1])
def test_reference_check_sees_one_token(t, shift):
    """The check above fails for a kernel that sees one key too few or too many."""
    lengths = [t + 1, 63 + t, 65 + t, 4097, 20001]
    case = make_case(t, lengths, seed=20 + t)
    wrong = dict(case, seq_lens=(case["seq_lens"].int() + shift).to(torch.uint32))
    assert errors(call(wrong, t), case).min() > 5 * MAX_REL_L2


@sm120_only
@pytest.mark.parametrize("t", [1, 4, 6, 13, 16])
@pytest.mark.parametrize("batch", [1, 2, 6, 51, 256])
def test_batch_sizes(batch, t):
    rng = random.Random(batch * 100 + t)
    case = make_case(t, [rng.randint(t, 3000) for _ in range(batch)], seed=batch)
    check(call(case, t), case)


@sm120_only
@pytest.mark.parametrize("t", [1, 6, 16])
def test_one_long_request(t):
    """One request is shared by every SM. The merge reads its parts once at 1 and 6, twice at 16."""
    case = make_case(t, [150_001], seed=3)
    check(call(case, t), case)


@sm120_only
@pytest.mark.parametrize("t", [1, 6])
def test_longest_request(t):
    """The widest table the backend takes: one request of 2**31 - 64 tokens over two pages."""
    pages = 2**25 - 1
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 2**30:
        pytest.skip("needs 1 GB of free GPU memory")
    pool = torch.zeros(2, PAGE_BYTES, dtype=torch.uint8, device="cuda")
    (_, v), scales = page_pool_views(pool)
    for scale in scales:
        scale.fill_(1.0)
    v[0] = 0x22  # 1.0 in both nibbles; the values of page 1 stay 0
    tables = torch.ones(1, pages, dtype=torch.int32, device="cuda")
    tables[:, : pages // 4] = 0
    case = dict(
        query=torch.zeros(t, HEADS, DIM, dtype=torch.bfloat16, device="cuda"),
        pool=pool,
        block_tables=tables,
        seq_lens=torch.tensor([pages * PAGE], dtype=torch.uint32, device="cuda"),
    )
    # All scores are equal, so the output is the share of tokens in page 0.
    assert (call(case, t) == 0.25).all()


@sm120_only
@pytest.mark.parametrize("t", [1, 6, 16])
def test_merge_waits_for_the_split_kernel(t):
    """The merge kernel launches early. It must not read partial states before they are written."""
    case = make_case(t, [150_001], seed=12)
    expected = call(case, t)
    check(expected, case)
    size = workspace_size(t, torch.device("cuda"))
    workspace = torch.empty(size, dtype=torch.uint8, device="cuda")
    for _ in range(20):
        # Every state is NaN until the split kernel writes it, which it does at its very end.
        workspace.fill_(0xFF)
        assert torch.equal(call(case, t, workspace=workspace), expected)


@sm120_only
def test_unpacking_is_exact_for_every_scale():
    """With one visible key and a zero query, the output is that key's value, bit for bit."""
    scales = torch.arange(256, dtype=torch.uint8, device="cuda").view(16, 2, 8)
    codes = torch.arange(16, dtype=torch.uint8, device="cuda")
    pool = torch.zeros(16, PAGE_BYTES, dtype=torch.uint8, device="cuda")
    (_, v), (_, vs) = page_pool_views(pool)
    v[:, 0] = (codes[0::2] | codes[1::2] << 4).repeat(8)
    vs[:, 0] = scales.view(torch.float8_e4m3fn)
    case = dict(
        query=torch.zeros(16, HEADS, DIM, dtype=torch.bfloat16, device="cuda"),
        pool=pool,
        block_tables=torch.arange(16, dtype=torch.int32, device="cuda").view(16, 1),
        seq_lens=torch.ones(16, dtype=torch.uint32, device="cuda"),
    )
    expected = dequantize(v[:, 0], vs[:, 0]).repeat_interleave(GROUP, dim=1)
    assert expected.isnan().sum() == 2 * 16 * GROUP  # the scale bytes 0x7F and 0xFF
    out = call(case, 1).float()
    assert torch.equal(out.isnan(), expected.isnan())
    assert torch.equal(out.nan_to_num(0), expected.nan_to_num(0))


@sm120_only
@pytest.mark.parametrize("part", ["K", "V"])
@pytest.mark.parametrize("t", [1, 6, 16])
def test_nan_scale_reaches_the_rows_of_its_request(t, part):
    """NaN in the cache is not hidden, and it stays in its request and KV head."""
    lengths = [3000, 20000, 700]
    case = make_case(t, lengths, seed=13)
    expected = call(case, t).view(3, t, KV_HEADS, GROUP, DIM)
    page = int(case["block_tables"][1, 5])
    _, scales = page_pool_views(case["pool"])
    scales["KV".index(part)].view(torch.uint8)[page, 9, 1, 2] = 0x7F
    out = call(case, t).view(expected.shape)
    ref = reference(case["query"], case["pool"], case["block_tables"], case["seq_lens"])
    assert torch.equal(out.isnan(), ref.view(out.shape).isnan())
    assert out[1, :, 1].isnan().any()
    clean = ~out.isnan()
    assert torch.equal(out[clean], expected[clean])


@sm120_only
def test_page_of_overflowing_scores_weighs_nothing():
    """All scores of page 0 are -inf in FP32, those of page 1 are 0."""
    case = make_case(1, [128], seed=14)
    pages = case["block_tables"][0, :2].long()
    (k, _), (ks, _) = page_pool_views(case["pool"])
    k[pages[0]], k[pages[1]] = 0x77, 0
    ks.view(torch.uint8)[pages] = 0x38  # 1.0
    case["query"].fill_(-3e38)
    check(call(case, 1), case)


@sm120_only
@pytest.mark.parametrize("t", [1, 6, 16])
def test_requests_of_length_zero_are_skipped(t):
    """An idle slot of a fixed batch does not disturb the others, and its output is not written."""
    lengths = [64 if b % 8 else 5000 for b in range(200)]
    case = make_case(t, lengths, seed=15)
    idle = torch.arange(200, device="cuda") % 8 == 3
    case["seq_lens"].view(torch.int32)[idle] = 0
    case["block_tables"][idle] = -1  # never read
    out = torch.full_like(case["query"], 7.0)
    call(case, t, out=out)
    out = out.view(200, t, HEADS, DIM)
    assert (out[idle] == 7.0).all()
    kept = [n for b, n in enumerate(lengths) if b % 8 != 3]
    busy = dict(
        query=case["query"].view(out.shape)[~idle].flatten(0, 1),
        pool=case["pool"],
        block_tables=case["block_tables"][~idle],
        seq_lens=torch.tensor(kept, dtype=torch.uint32, device="cuda"),
    )
    check(out[~idle].flatten(0, 1), busy)


@sm120_only
@pytest.mark.parametrize("t", [1, 6])
def test_batch_of_only_length_zero_requests(t):
    case = make_case(t, [64, 5000], seed=15)
    case["seq_lens"].zero_()
    case["block_tables"].fill_(-1)  # never read
    out = torch.full_like(case["query"], 7.0)
    call(case, t, out=out)
    assert (out == 7.0).all()


@sm120_only
@pytest.mark.parametrize("t", [1, 6])
def test_out_may_be_the_query_but_not_overlap_it(t):
    case = make_case(t, [64, 5000, 900, 20000] * 16, seed=16)
    expected = call(case, t)
    query = case["query"].clone()
    assert torch.equal(call(case, t, query=query, out=query), expected)
    n = query.shape[0]
    both = torch.zeros(n + 1, HEADS, DIM, dtype=query.dtype, device="cuda")
    size = workspace_size(t, query.device) + query.nbytes
    buffer = torch.zeros(size, dtype=torch.uint8, device="cuda")
    out = buffer[: query.nbytes].view(query.dtype).view(query.shape)
    lengths = buffer[:256].view(torch.uint32)[:64]
    tables = buffer[: case["block_tables"].nbytes].view(torch.int32)
    tables = tables.view(case["block_tables"].shape)
    in_pool = case["pool"].flatten()[: query.nbytes].view(query.dtype).view(query.shape)
    for match, overrides in (
        ("out.*query", dict(query=both[:n], out=both[1:])),
        ("out.*query", dict(query=both[1:], out=both[:n])),
        ("workspace_buffer.*out", dict(workspace=buffer, out=out)),
        ("workspace_buffer.*query", dict(workspace=buffer, query=out)),
        ("workspace_buffer.*seq_lens", dict(workspace=buffer, seq_lens=lengths)),
        ("out.*seq_lens", dict(out=out, seq_lens=lengths)),
        ("workspace_buffer.*kv_cache", dict(workspace=case["pool"].flatten())),
        ("workspace_buffer.*block_tables", dict(workspace=buffer, block_tables=tables)),
        ("out.*block_tables", dict(out=out, block_tables=tables)),
        ("out.*kv_cache", dict(out=in_pool)),
    ):
        with pytest.raises(ValueError, match=match):
            call(case, t, **overrides)


@sm120_only
def test_one_page_pool():
    t = 6
    case = make_case(t, [64], seed=4)
    page = int(case["block_tables"][0, 0])
    case["pool"] = case["pool"][page : page + 1].clone()
    case["block_tables"] = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
    check(call(case, t), case)


@sm120_only
@pytest.mark.parametrize("t", [4, 6, 12])
def test_repeats_are_bitwise_equal(t):
    case = make_case(t, [9000, 300, 70, 5000], seed=5, spare_pages=9)
    size = workspace_size(t, torch.device("cuda"))
    # A dirty, misaligned and larger workspace, and a caller-provided output.
    dirty = torch.randint(0, 256, (size + 99,), dtype=torch.uint8, device="cuda")
    first = call(case, t)
    out = torch.full_like(case["query"], math.nan)
    result = call(case, t, workspace=dirty[3:], out=out)
    assert result is out
    assert torch.equal(first, out)
    check(out, case)


@sm120_only
def test_int32_and_strided_or_misaligned_inputs():
    t = 6
    case = make_case(t, [900, 77], seed=6)
    expected = call(case, t)
    wide = torch.zeros(2 * t, HEADS, 2 * DIM, dtype=torch.bfloat16, device="cuda")
    wide[..., ::2] = case["query"]
    signed = case["seq_lens"].view(torch.int32)
    flat = torch.cat((case["query"].new_zeros(1), case["query"].flatten()))
    shifted = flat[1:].view(case["query"].shape)
    assert torch.equal(call(case, t, query=shifted), expected)
    assert torch.equal(call(case, t, query=wide[..., ::2], seq_lens=signed), expected)
    tables = case["block_tables"].view(torch.uint32)
    unused = dict(max_seq_len=1 << 20, enable_pdl=False)
    assert torch.equal(call(case, t, block_tables=tables, **unused), expected)
    tables = torch.stack((case["block_tables"],) * 2, -1)
    tables[..., 1] = -1
    lengths = torch.stack((signed, -signed), -1)
    strided = dict(block_tables=tables[..., 0], seq_lens=lengths[:, 0])
    assert torch.equal(call(case, t, **strided), expected)


@sm120_only
def test_cuda_graph_replay_reads_new_inputs():
    """Lengths, block tables and queries are data: a captured graph follows them."""
    t = 6
    a = make_case(t, [5000, 64, 1300], seed=7)
    b = make_case(t, [70, 6300, 7], seed=8)
    pages = max(a["pool"].shape[0], b["pool"].shape[0])
    width = max(a["block_tables"].shape[1], b["block_tables"].shape[1])
    live = dict(
        query=a["query"].clone(),
        pool=torch.zeros(pages, PAGE_BYTES, dtype=torch.uint8, device="cuda"),
        block_tables=torch.zeros(3, width, dtype=torch.int32, device="cuda"),
        seq_lens=a["seq_lens"].clone(),
    )

    def load(case):
        live["query"].copy_(case["query"])
        live["seq_lens"].copy_(case["seq_lens"])
        live["pool"][: case["pool"].shape[0]] = case["pool"]
        tables = case["block_tables"]
        live["block_tables"][:, : tables.shape[1]] = tables

    size = workspace_size(t, torch.device("cuda"))
    workspace = torch.empty(size, dtype=torch.uint8, device="cuda")
    out = torch.empty_like(live["query"])
    load(a)
    call(live, t, workspace=workspace, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call(live, t, workspace=workspace, out=out)
    for case in (b, a):
        load(case)
        out.fill_(math.nan)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, call(case, t))
        check(out, case)


@sm120_only
def test_calls_outside_the_contract_raise():
    t = 6
    case = make_case(t, [200, 100], seed=9)
    query, (kv, sf) = case["query"], page_pool_views(case["pool"])
    dense = tuple(x.clone() for x in kv)
    shifted = torch.zeros(query.numel() + 1, dtype=query.dtype, device="cuda")[1:]
    odd_pool = torch.zeros(case["pool"].numel() + 4, dtype=torch.uint8, device="cuda")
    odd_kv, odd_sf = page_pool_views(odd_pool[4:].view(-1, PAGE_BYTES))
    many = dict(
        query=query[:1].repeat(257, 1, 1),
        q_len_per_req=1,
        block_tables=case["block_tables"][:1].repeat(257, 1),
        seq_lens=case["seq_lens"][:1].repeat(257),
    )
    # Tables of one repeated entry, too wide for one request and too large in total.
    entry = case["block_tables"][:1, :1]
    large = dict(
        query=query[:1].repeat(64, 1, 1),
        q_len_per_req=1,
        block_tables=entry.expand(64, 2**23),
        seq_lens=case["seq_lens"][:1].repeat(64),
    )
    small = torch.empty(64, dtype=torch.uint8, device="cuda")
    size = workspace_size(t, "cuda")
    gaps = torch.empty(size, 2, dtype=torch.uint8, device="cuda")[:, 0]
    scales = sf[0].clone().transpose(1, 2).contiguous().transpose(1, 2)
    # Tensors over the same memory whose storage ends with their own last byte.
    alone = tuple(torch.from_dlpack(x) for x in kv)
    for match, overrides in (
        ("kv_layout", dict(kv_layout="HND")),
        ("bmm1_scale", dict(bmm1_scale=1.0)),
        ("bmm2_scale", dict(bmm2_scale=0.5)),
        ("BF16 query", dict(query=query.half())),
        ("BF16 query", dict(query=query[:, :16])),
        ("q_len_per_req", dict(query=query[:2].repeat(17, 1, 1), q_len_per_req=17)),
        ("strides", dict(kv_cache=dense)),
        ("byte offsets", dict(kv_cache=(kv[1], kv[0]))),
        ("byte offsets", dict(kv_cache_sf=(sf[1], sf[0]))),
        ("workspace_buffer", dict(workspace_buffer=small)),
        ("workspace_buffer", dict(workspace_buffer=None)),
        ("contiguous workspace_buffer", dict(workspace_buffer=gaps)),
        ("one device", dict(seq_lens=case["seq_lens"].cpu())),
        ("one device", dict(workspace_buffer=gaps.cpu().contiguous())),
        ("K scales with strides", dict(kv_cache_sf=(scales, sf[1]))),
        ("views of one page pool", dict(kv_cache=alone)),
        ("block_tables", dict(block_tables=case["block_tables"][:, :0])),
        ("block_tables", dict(block_tables=case["block_tables"][:1])),
        ("block_tables", dict(block_tables=case["block_tables"].tolist())),
        ("seq_lens", dict(seq_lens=[200, 100])),
        ("32-bit integer", dict(block_tables=case["block_tables"].long())),
        ("q_len_per_req", dict(q_len_per_req=6.0)),
        ("q_len_per_req", dict(q_len_per_req=torch.tensor(6))),
        ("BF16 out", dict(out=torch.empty_like(query).float())),
        ("BF16 out", dict(out=shifted.view(query.shape))),
        ("out_dtype", dict(out_dtype=torch.float16)),
        ("aligned page pool", dict(kv_cache=odd_kv, kv_cache_sf=odd_sf)),
        ("requests", many),
        ("pages per request", dict(block_tables=entry.expand(2, 2**25))),
        ("entries in total", large),
        ("32-bit integer", dict(seq_lens=case["seq_lens"].long())),
    ):
        with pytest.raises(ValueError, match="sm120_cute.*" + match):
            call(case, t, **overrides)
    with pytest.raises(ValueError, match="q_len_per_req"):
        workspace_size(17, "cuda")
    # Shared validation rejects this one before the backend is chosen.
    with pytest.raises(ValueError, match="kv_cache_sf must be provided"):
        call(case, t, kv_cache_sf=None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (12, 1)])
def test_other_architectures_raise(monkeypatch, capability):
    name = "flashinfer.experimental.sm120_nvfp4_gqa_decode.backend"
    monkeypatch.setattr(f"{name}.get_compute_capability", lambda _: capability)
    case = make_case(1, [64])
    workspace = torch.empty(1 << 24, dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="SM120"):
        call(case, 1, workspace=workspace)


def test_page_layout():
    """K data, K scales, V data and V scales sit back to back in each 18,432-byte page."""
    pool = torch.arange(3 * PAGE_BYTES).remainder(251).to(torch.uint8)
    pool = pool.view(3, PAGE_BYTES)
    (k, v), (ks, vs) = page_pool_views(pool)
    parts = [x[2].reshape(-1).view(torch.uint8) for x in (k, ks, v, vs)]
    assert torch.equal(torch.cat(parts), pool[2])
    with pytest.raises(ValueError, match="page pool"):
        page_pool_views(pool[:, :-1])


def test_workspace_size_follows_the_current_device(monkeypatch):
    utils = pytest.importorskip("flashinfer.cute_dsl.utils")
    monkeypatch.setattr(utils, "get_num_sm", lambda d: {0: 170, 1: 188}[d.index])
    for index in (0, 1):
        monkeypatch.setattr(torch.cuda, "current_device", lambda i=index: i)
        assert workspace_size(6, "cuda") == workspace_size(6, f"cuda:{index}")


def cpu_call(monkeypatch, **overrides):
    """The public call with CPU tensors; the checks before the kernel see an SM120 GPU."""
    monkeypatch.setattr(decode, "get_compute_capability", lambda _: (12, 0))
    pool = torch.zeros(2, PAGE_BYTES, dtype=torch.uint8)
    case = dict(
        query=torch.zeros(6, HEADS, DIM, dtype=torch.bfloat16),
        pool=pool,
        block_tables=torch.tensor([[0, 1]], dtype=torch.int32),
        seq_lens=torch.tensor([100], dtype=torch.uint32),
    )
    return call(case, 6, workspace=torch.zeros(16, dtype=torch.uint8), **overrides)


@pytest.mark.parametrize(
    "name, value",
    [
        ("window_left", 128),
        ("sinks", [torch.zeros(1)]),
        ("mask", torch.ones(1, 6, 2, dtype=torch.uint16)),
        ("max_q_len", 6),
        ("cum_seq_lens_q", torch.tensor([0, 6], dtype=torch.int32)),
        ("skip_softmax_threshold_scale_factor", 0.5),
        ("uses_shared_paged_kv_idx", False),
        ("lse", torch.zeros(6, HEADS)),
        ("return_lse", True),
        ("o_scale", 2.0),
        ("o_sf_scale", 1.0),
        ("o_sf_vec_size", 16),
    ],
)
def test_unsupported_arguments_raise(monkeypatch, name, value):
    with pytest.raises(ValueError, match=f"sm120_cute.* does not support {name}"):
        cpu_call(monkeypatch, **{name: value})


def test_cpu_tensors_raise(monkeypatch):
    with pytest.raises(ValueError, match="sm120_cute.*CUDA tensors"):
        cpu_call(monkeypatch)


def test_explicit_selection_warns_and_auto_never_selects(monkeypatch):
    import flashinfer.experimental.sm120_nvfp4_gqa_decode as package

    monkeypatch.setattr(decode, "xqa_batch_decode_with_kv_cache", lambda **_: "xqa")
    monkeypatch.setattr(package, "run", lambda *_, **__: "experimental")
    monkeypatch.setenv("FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS", "1")
    assert cpu_call(monkeypatch, backend="auto") == "xqa"
    monkeypatch.setattr(api_logging, "_WARNED_EXPERIMENTAL_BACKENDS", set())
    with pytest.warns(ExperimentalWarning, match="sm120_cute"):
        assert cpu_call(monkeypatch) == "experimental"
