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

"""The experimental SM120 BF16 prefill QSA backend against exact attention in float64."""

import math
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from flashinfer.sparse import qsa_sparse_paged_attention
from flashinfer.utils import get_compute_capability

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or get_compute_capability(torch.device("cuda")) != (12, 0),
        reason="needs an SM120 GPU",
    ),
    pytest.mark.filterwarnings("ignore::flashinfer.api_logging.ExperimentalWarning"),
]

HEADS, KV_HEADS, DIM, PAGE, WIDTH = 16, 2, 256, 1088, 2051
REQUESTS, PAGES = 3, 6
NUM_BLOCKS = REQUESTS * PAGES + 2


def _run(inputs, out=None, backend="sm120_bf16_prefill"):
    q, kv, selection, table, requests, gate = inputs
    return qsa_sparse_paged_attention(
        q,
        kv[:, :, :, 0],
        kv[:, :, :, 1],
        selection,
        table,
        requests,
        True,
        out,
        output_gate=gate,
        backend=backend,
    )


def _select(rows, kind, gen, context=PAGES * PAGE):
    """[rows, WIDTH + 1] token positions. No row selects a token twice."""
    selection = torch.full((rows, WIDTH + 1), -1)
    shared = torch.randperm(context // 4, generator=gen)
    for r in range(rows):
        if kind == "blocks":  # what QSA selects: 512 blocks of 4 and a partial block
            pool = torch.cat(
                (shared[:400], torch.randperm(context // 4, generator=gen))
            )
            blocks = list(dict.fromkeys(pool.tolist()))[:513]
            tokens = (torch.tensor(blocks)[:, None] * 4 + torch.arange(4)).flatten()
            count = 2048 + r % 4
        elif kind == "short":  # the start of a prompt: every token up to the row's own
            tokens = torch.arange(context)
            count = min(r + 1, WIDTH)
        else:  # any tokens in any order, with gaps, and any count
            # Past the table's end too: such tokens are skipped.
            tokens = torch.randperm(context + 64, generator=gen)[: WIDTH + 1]
            tokens[::7] = -1
            count = (
                [WIDTH, 0, 1][r]
                if r < 3
                else int(torch.randint(WIDTH, (1,), generator=gen))
            )
        selection[r, :count] = tokens[:count]
        selection[r, WIDTH] = count
    if kind == "scattered" and rows > 2:
        selection[2, 0] = 5
    return selection.int().cuda()


def _inputs(rows, kind, seed=0, pages=PAGES):
    gen = torch.Generator().manual_seed(seed)
    cuda_gen = torch.Generator("cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(shape, device="cuda", generator=cuda_gen).bfloat16()

    if pages == PAGES:
        table = torch.randperm(NUM_BLOCKS, generator=gen)[: REQUESTS * PAGES]
    else:  # a long context, whose pages share the blocks of the small cache
        table = torch.randint(NUM_BLOCKS, (REQUESTS * pages,), generator=gen)
    table = table.view(REQUESTS, pages).int()
    requests = (torch.arange(rows) * REQUESTS // rows).int()
    if kind == "scattered":
        table[0, 1] = -1  # an unmapped page
        table[1, 2] = NUM_BLOCKS + 5  # a block past the cache
        requests = torch.randint(REQUESTS, (rows,), generator=gen).int()
        if rows > 5:
            requests[3], requests[5] = -1, REQUESTS  # rows without a request
    return (
        randn(rows, HEADS, DIM),
        randn(NUM_BLOCKS, PAGE, KV_HEADS, 2, DIM),
        _select(rows, kind, gen, pages * PAGE),
        table.cuda(),
        requests.cuda(),
        randn(rows, HEADS, DIM),
    )


def _exact(inputs, chunk=32):
    """The unrounded result, and sum(p * |v|) * gate, which scales the error limit."""
    q, kv, selection, table, requests, gate = inputs
    pages = table.shape[1]
    results = []
    for first in range(0, len(q), chunk):
        part = slice(first, first + chunk)
        token, request = selection[part, :WIDTH].long(), requests[part].long()
        page = token.clamp(min=0) // PAGE
        block = table[
            request.clamp(0, REQUESTS - 1)[:, None], page.clamp(max=pages - 1)
        ].long()
        valid = ((request >= 0) & (request < REQUESTS))[:, None] & (token >= 0)
        valid &= (page < pages) & (block >= 0) & (block < NUM_BLOCKS)
        rows = kv[block.clamp(0, NUM_BLOCKS - 1), token.clamp(min=0) % PAGE].double()
        k, v = rows.unbind(3)
        qd = q[part].double().unflatten(1, (KV_HEADS, -1))
        scores = torch.einsum("rhgd,rwhd->rhgw", qd, k) / math.sqrt(DIM)
        scores = scores.masked_fill(~valid[:, None, None], -math.inf)
        p = torch.softmax(scores, dim=-1).nan_to_num(0)  # no valid token: zeros
        sigma = torch.sigmoid(gate[part].double())
        results.append(
            [
                torch.einsum("rhgw,rwhd->rhgd", p, x).flatten(1, 2) * sigma
                for x in (v, v.abs())
            ]
        )
    return [torch.cat(x) for x in zip(*results, strict=True)]


def _assert_accurate(out, inputs):
    exact, bound = _exact(inputs)
    assert torch.isfinite(out).all()
    error = (out.double() - exact).abs()
    # 2**-6 is the limit of the default backend's test.
    assert (error <= bound * 2**-6).all(), (error / bound.clamp(min=1e-30)).max()


@pytest.mark.parametrize(
    "rows,kind",
    [
        (1, "blocks"),
        (16, "scattered"),
        (100, "scattered"),
        (100, "short"),
        (1023, "blocks"),
        (1600, "scattered"),  # more work items than SMs, so blocks take several
    ],
)
def test_matches_exact_attention(rows, kind):
    inputs = _inputs(rows, kind, seed=rows)
    out = _run(inputs)
    _assert_accurate(out, inputs)
    # A group's items can run on any SM in any order. The result must not change.
    assert torch.equal(_run(inputs), out)


def test_largest_batch():
    inputs = _inputs(8192, "blocks")
    _assert_accurate(_run(inputs), inputs)


def test_long_context():
    # 217,600 tokens per request: UnionPrep needs several passes over the selection.
    inputs = _inputs(64, "blocks", pages=200)
    _assert_accurate(_run(inputs), inputs)


def test_most_blocks_in_a_group():
    inputs = _inputs(16, "blocks", pages=31)
    selection, requests = inputs[2], inputs[4]
    blocks = torch.randperm(31 * PAGE // 4, device="cuda")[: 16 * 513].view(16, 513)
    tokens = blocks[:, :, None] * 4 + torch.arange(4, device="cuda")
    selection[:, :WIDTH] = tokens.flatten(1)[:, :WIDTH]
    selection[:, WIDTH] = WIDTH
    requests.zero_()
    _assert_accurate(_run(inputs), inputs)


@pytest.mark.parametrize("scale", [1e8, 1e12, 1e30])
def test_large_scores_stay_finite(scale):
    inputs = _inputs(32, "blocks")
    inputs[1][:, :, :, 0, 0] *= scale  # one dimension of every key
    out = _run(inputs)
    assert torch.isfinite(out).all()
    if scale > 1e8:  # one token per row outweighs the rest; at 1e8 FP32 cannot tell
        _assert_accurate(out, inputs)


def _cache_rows(inputs):
    """The cache row of every selected token, -1 where there is none."""
    _, _, selection, table, requests, _ = inputs
    token, request = selection[:, :WIDTH].long(), requests.long()
    page = token.clamp(min=0) // PAGE
    block = table[
        request.clamp(0, REQUESTS - 1)[:, None], page.clamp(max=table.shape[1] - 1)
    ].long()
    column = torch.arange(WIDTH, device="cuda")
    valid = ((request >= 0) & (request < REQUESTS))[:, None] & (token >= 0)
    valid &= (page < table.shape[1]) & (block >= 0) & (block < NUM_BLOCKS)
    valid &= column < selection[:, WIDTH:]
    return torch.where(valid, block * PAGE + token.clamp(min=0) % PAGE, -1)


@pytest.mark.parametrize("value", [math.nan, math.inf])
@pytest.mark.parametrize("kind", ["blocks", "scattered"])
def test_nonfinite_values_reach_only_rows_that_select_them(kind, value):
    # 100 rows and 3 requests: groups of 16 rows hold rows of more than one request.
    inputs = _inputs(100, kind, seed=3)
    q, kv, selection, table, requests, gate = inputs
    cache_rows = _cache_rows(inputs)
    users = torch.bincount(cache_rows[cache_rows >= 0])
    expected = torch.zeros(100, dtype=torch.bool, device="cuda")
    poisoned = kv.clone()
    for row in (17, 40, 41, 99):
        chosen = cache_rows[row][cache_rows[row] >= 0]
        cache_row = chosen[users[chosen].argmin()]  # few other rows select it
        poisoned.view(-1, KV_HEADS, 2, DIM)[cache_row, :, 1] = value
        expected |= (cache_rows == cache_row).any(1)
    assert 4 <= expected.sum() < 50
    poisoned_inputs = (q, poisoned, selection, table, requests, gate)
    out = _run(poisoned_inputs)
    assert torch.equal(~torch.isfinite(out).flatten(1).all(1), expected)
    default = _run(poisoned_inputs, backend="default")
    assert torch.equal(~torch.isfinite(default).flatten(1).all(1), expected)
    # The other rows are as accurate as without the bad values.
    exact, bound = _exact(inputs)
    error = (out.double() - exact).abs()[~expected]
    assert (error <= bound[~expected] * 2**-6).all()


def test_nonfinite_values_of_one_kv_head_and_column():
    inputs = _inputs(16, "blocks", seed=5)
    clean = _run(inputs)
    cache_rows = _cache_rows(inputs)
    users = torch.bincount(cache_rows[cache_rows >= 0])
    chosen = cache_rows[7][cache_rows[7] >= 0]
    cache_row = chosen[users[chosen].argmin()]
    inputs[1].view(-1, KV_HEADS, 2, DIM)[cache_row, 1, 1, 77] = math.nan
    bad = ~torch.isfinite(_run(inputs))
    expected = torch.zeros_like(bad)
    expected[(cache_rows == cache_row).any(1), HEADS // 2 :, 77] = True
    assert torch.equal(bad, expected)
    # The call leaves nothing behind for the next one.
    inputs[1].view(-1, KV_HEADS, 2, DIM)[cache_row, 1, 1, 77] = 0
    assert torch.isfinite(_run(inputs)).all() and torch.isfinite(clean).all()


def test_nonfinite_query_or_gate_stays_in_its_row():
    for which in (0, 5):
        inputs = _inputs(32, "blocks", seed=6)
        clean = _run(inputs)
        inputs[which][20, 3, 9] = math.nan
        out = _run(inputs)
        bad = (~torch.isfinite(out)).flatten(1).any(1)
        assert bad.nonzero().flatten().tolist() == [20]
        assert torch.equal(out[~bad], clean[~bad])


def test_agrees_with_default_backend():
    inputs = _inputs(256, "blocks")
    out, default = _run(inputs).float(), _run(inputs, backend="default").float()
    assert (out - default).norm() <= 0.01 * default.norm()


def test_rows_without_tokens_are_zero():
    inputs = _inputs(40, "blocks")
    selection = inputs[2]
    selection[:20] = -1
    selection[:20, WIDTH] = 0
    out = _run(inputs)
    assert (out[:20] == 0).all()
    _assert_accurate(out, inputs)


def test_writes_only_out():
    inputs = _inputs(33, "blocks")
    copies = [t.clone() for t in inputs]
    guard = torch.full((35, HEADS, DIM), 7.0, dtype=torch.bfloat16, device="cuda")
    out = guard[1:34]
    assert _run(inputs, out) is out
    assert (guard[0] == 7).all() and (guard[34] == 7).all()
    assert torch.equal(out, _run(inputs))
    for t, copy in zip(inputs, copies, strict=True):
        assert torch.equal(t, copy)


def test_empty_batch():
    inputs = _inputs(1, "blocks")
    q, kv, selection, table, requests, gate = inputs
    out = _run((q[:0], kv, selection[:0], table, requests[:0], gate[:0]))
    assert out.shape == (0, HEADS, DIM)


def test_cuda_graph_replay():
    first, second = _inputs(100, "blocks", seed=1), _inputs(100, "scattered", seed=2)
    expected = _run(second)
    inputs = tuple(t.clone() for t in first)
    out = torch.empty_like(first[0])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(inputs, out)
    # A later, larger call uses the same scratch buffers as the graph.
    _run(_inputs(1100, "short"))
    for target, source in zip(inputs, second, strict=True):
        target.copy_(source)
    graph.replay()
    assert torch.equal(out, expected)


def test_larger_batches_allocate_nothing():
    batches = [_inputs(rows, "short") for rows in (1, 2, 40, 300)]
    outs = [torch.empty_like(b[0]) for b in batches]
    _run(batches[0], outs[0])
    before = torch.cuda.memory_allocated()
    for batch, out in zip(batches[1:], outs[1:], strict=True):
        _run(batch, out)
    assert torch.cuda.memory_allocated() == before


def _count_wrong(inputs, expected, calls, wrong):
    """Adds to ``wrong``, on the device, the number of calls with another result."""
    for _ in range(calls):
        out = torch.full_like(expected, 7.0)
        _run(inputs, out)
        wrong += (out != expected).any()


def test_calls_from_two_threads():
    batches = [_inputs(700, "blocks", seed=1), _inputs(300, "blocks", seed=2)]
    expected = [_run(b) for b in batches]
    wrong = [torch.zeros((), dtype=torch.int64, device="cuda") for _ in batches]
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)  # switch threads often
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [
                pool.submit(_count_wrong, b, e, 400, w)
                for b, e, w in zip(batches, expected, wrong, strict=True)
            ]
        for call in calls:
            call.result()  # raises what the thread raised
    finally:
        sys.setswitchinterval(interval)
    assert [int(w) for w in wrong] == [0, 0]


def test_calls_on_two_streams():
    batches = [_inputs(700, "blocks", seed=1), _inputs(300, "blocks", seed=2)]
    expected = [_run(b) for b in batches]
    wrong = [torch.zeros((), dtype=torch.int64, device="cuda") for _ in batches]
    streams = [torch.cuda.Stream() for _ in batches]
    torch.cuda.synchronize()
    for _ in range(50):
        for b, e, w, stream in zip(batches, expected, wrong, streams, strict=True):
            with torch.cuda.stream(stream):
                _count_wrong(b, e, 1, w)
    torch.cuda.synchronize()
    assert [int(w) for w in wrong] == [0, 0]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_second_device():
    if get_compute_capability(torch.device("cuda:1")) != (12, 0):
        pytest.skip("needs two SM120 GPUs")
    inputs = _inputs(100, "blocks")
    expected = _run(inputs)
    out = _run(tuple(t.to("cuda:1") for t in inputs))
    assert torch.equal(out.cpu(), expected.cpu())


@pytest.mark.parametrize(
    "option,message",
    [
        ({"sm_scale": 0.1}, "sm_scale is not supported"),
        ({"k_sf": torch.zeros(1)}, "k_sf and v_sf are not supported"),
        ({"v_sf": torch.zeros(1)}, "k_sf and v_sf are not supported"),
    ],
)
def test_public_call_rejects_unsupported_options(option, message):
    q, kv, selection, table, requests, gate = _inputs(16, "blocks")
    with pytest.raises(ValueError, match=message):
        qsa_sparse_paged_attention(
            q,
            kv[:, :, :, 0],
            kv[:, :, :, 1],
            selection,
            table,
            requests,
            True,
            output_gate=gate,
            backend="sm120_bf16_prefill",
            **option,
        )
