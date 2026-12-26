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


def _inputs(rows, kind, seed=0):
    gen = torch.Generator().manual_seed(seed)
    cuda_gen = torch.Generator("cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(shape, device="cuda", generator=cuda_gen).bfloat16()

    table = torch.randperm(NUM_BLOCKS, generator=gen)[: REQUESTS * PAGES]
    table = table.view(REQUESTS, PAGES).int()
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
        _select(rows, kind, gen),
        table.cuda(),
        requests.cuda(),
        randn(rows, HEADS, DIM),
    )


def _exact(inputs, chunk=32):
    """The unrounded result, and sum(p * |v|) * gate, which scales the error limit."""
    q, kv, selection, table, requests, gate = inputs
    results = []
    for first in range(0, len(q), chunk):
        part = slice(first, first + chunk)
        token, request = selection[part, :WIDTH].long(), requests[part].long()
        page = token.clamp(min=0) // PAGE
        block = table[
            request.clamp(0, REQUESTS - 1)[:, None], page.clamp(max=PAGES - 1)
        ].long()
        valid = ((request >= 0) & (request < REQUESTS))[:, None] & (token >= 0)
        valid &= (page < PAGES) & (block >= 0) & (block < NUM_BLOCKS)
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
    ],
)
def test_matches_exact_attention(rows, kind):
    inputs = _inputs(rows, kind, seed=rows)
    out = _run(inputs)
    _assert_accurate(out, inputs)
    # A group's items can run on any SM in any order. The result must not change.
    assert torch.equal(_run(inputs), out)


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
    # A later, larger call replaces the scratch buffers. The graph keeps its own.
    _run(_inputs(1100, "short"))
    for target, source in zip(inputs, second, strict=True):
        target.copy_(source)
    graph.replay()
    assert torch.equal(out, expected)


def test_public_call_rejects_sm_scale():
    q, kv, selection, table, requests, gate = _inputs(16, "blocks")
    with pytest.raises(ValueError, match="sm_scale is not supported"):
        qsa_sparse_paged_attention(
            q,
            kv[:, :, :, 0],
            kv[:, :, :, 1],
            selection,
            table,
            requests,
            True,
            output_gate=gate,
            sm_scale=0.1,
            backend="sm120_bf16_prefill",
        )
