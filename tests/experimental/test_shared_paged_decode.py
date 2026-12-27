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
import random
import sys
from collections import Counter, defaultdict
from types import SimpleNamespace

import pytest
import torch

from flashinfer.cascade import prepare_shared_paged_decode
from flashinfer.experimental.shared_kv_decode.backend import _pages_per_split
from flashinfer.utils import get_compute_capability


@pytest.mark.parametrize("detected_at_import", [True, False])
def test_jit_filters_pre_sm80_targets(monkeypatch, detected_at_import):
    from flashinfer.experimental.shared_kv_decode.jit import get_shared_kv_decode_module
    from flashinfer.jit import core

    monkeypatch.setenv("FLASHINFER_CUDA_ARCH_LIST", "7.5 8.0 8.6 9.0")
    targets = (
        core.CompilationContext().TARGET_CUDA_ARCHS if detected_at_import else set()
    )
    monkeypatch.setattr(core.current_compilation_context, "TARGET_CUDA_ARCHS", targets)
    # Inspect the spec without compiling or populating the module cache.
    monkeypatch.setattr(core, "jit_spec_registry", core.JitSpecRegistry())
    monkeypatch.setattr(core.JitSpecNvcc, "build_and_load", lambda spec: spec)
    spec = get_shared_kv_decode_module.__wrapped__()
    assert {f for f in spec.extra_cuda_cflags if f.startswith("-gencode=")} == {
        "-gencode=arch=compute_80,code=sm_80",
        "-gencode=arch=compute_86,code=sm_86",
        "-gencode=arch=compute_90a,code=sm_90a",
    }


def test_split_budget():
    # Include one-key pages and capacities which do not divide a split.
    rng = random.Random(19)
    for _ in range(500):
        page = 1 << rng.randrange(8)
        width = rng.randint(1, 131073)
        budget = rng.randint(1, 1024)
        pages = _pages_per_split(
            rng.randint(1, 257),
            width,
            page,
            rng.randint(1, 16),
            rng.choice([64, 128]),
            rng.choice([36, 80, 132]),
            budget,
        )
        assert (width + pages - 1) // pages <= budget
        assert pages >= 4 and pages * page >= 64


@pytest.mark.parametrize(
    "cold,cupti_version,accepted",
    [
        (True, None, False),
        (True, "12.9", False),
        (True, "13.0", True),
        (False, None, True),
    ],
)
def test_benchmark_cold_cache(monkeypatch, cold, cupti_version, accepted):
    from benchmarks.experimental import bench_shared_paged_decode as bench

    # Stop at input allocation, so this check never needs CUDA or CUPTI.
    class InputsRequested(Exception):
        pass

    def stop(args):
        raise InputsRequested

    cupti = SimpleNamespace(cupti=object()) if cupti_version else None
    monkeypatch.setitem(sys.modules, "cupti", cupti)
    monkeypatch.setattr(bench, "_inputs", stop)
    monkeypatch.setattr("importlib.metadata.version", lambda name: cupti_version)
    args = SimpleNamespace(cold=cold, seed=42)
    if accepted:
        with pytest.raises(InputsRequested):
            bench.benchmark(args)
    else:
        with pytest.raises(RuntimeError, match="--cold requires"):
            bench.benchmark(args)


def test_explicit_api():
    assert prepare_shared_paged_decode.is_experimental
    with pytest.raises(ValueError, match="CUDA"):
        prepare_shared_paged_decode(torch.empty(1, 1, 64), None, None, None)


@pytest.fixture
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    if get_compute_capability(device)[0] < 8:
        pytest.skip("requires SM80 or newer")
    return device


def _reference(q, kv, table, lengths, q_len=1, scale=None):
    # No tiling or sharing in the reference. Gather the logical sequence
    # independently for each row, preserving duplicate page references.
    q, kv, table, lengths = (x.cpu() for x in (q, kv, table, lengths))
    _, heads, dim = q.shape
    page, kv_heads = kv.shape[2:4]
    out = torch.zeros_like(q, dtype=torch.float32)
    lse = torch.full(q.shape[:2], -torch.inf)
    for b, n in enumerate(lengths.tolist()):
        ids = table[b, : (max(n, 0) + page - 1) // page].long()
        sl = slice(b * q_len, (b + 1) * q_len)
        if (
            n < 0
            or n > table.size(1) * page
            or (ids < 0).any()
            or (ids >= len(kv)).any()
        ):
            out[sl] = lse[sl] = torch.nan
            continue
        if n == 0:
            continue
        k, v = (
            kv[ids]
            .transpose(0, 1)
            .reshape(2, -1, kv_heads, dim)[:, :n]
            .float()
            .repeat_interleave(heads // kv_heads, 2)
        )
        scores = torch.einsum("qhd,thd->qht", q[sl].float(), k) * (
            scale if scale is not None else dim**-0.5
        )
        stop = n - q_len + torch.arange(1, q_len + 1)
        scores.masked_fill_(
            torch.arange(n)[None, None, :] >= stop[:, None, None], -torch.inf
        )
        out[sl] = torch.einsum("qht,thd->qhd", scores.softmax(-1).nan_to_num(), v)
        lse[sl] = torch.logsumexp(scores, -1) * math.log2(math.e)
    return out, lse


def _check(actual, ref):
    out, lse = actual
    tol = 8e-3 if out.dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(
        out.cpu().float(), ref[0], atol=tol, rtol=tol, equal_nan=True
    )
    torch.testing.assert_close(lse.cpu(), ref[1], atol=5e-5, rtol=2e-5, equal_nan=True)


def _check_partition(runner, table, lengths, page):
    # Queue order may vary. Every valid occurrence must be covered exactly
    # once, using the minimum number of fixed-height tiles per equivalence class.
    count, headers, rows, snapshot, spans = runner._metadata
    height = rows.size(1)
    index = torch.arange(len(table), dtype=torch.int32).expand(spans.size(1), -1)
    if runner._order is not None:
        ordered = runner._order.cpu()
        assert torch.equal(ordered.sort(dim=1).values, index)
        index = ordered.argsort(dim=1)
    rank = index.tolist()
    expected = defaultdict(list)
    for i, (n, sizes) in enumerate(zip(lengths.tolist(), spans.tolist(), strict=True)):
        assert sum(sizes) == n
        cursor = 0
        for s, size in enumerate(sizes):
            assert size >= 0 and (size > 0 or cursor == n)
            if size > 0:
                assert cursor % page == 0
                end = cursor + size
                ids = tuple(
                    table[i, cursor // page : (end + page - 1) // page].tolist()
                )
                expected[(rank[s][i] // 32, s, cursor // page, size, ids)].append(i)
                cursor = end
    tiles = []
    for (_, s, base, n, ids), batch in expected.items():
        batch.sort(key=lambda i: rank[s][i])
        for first in range(0, len(batch), height):
            tiles.append((s, base, n, ids, tuple(batch[first : first + height])))
    found = []
    # Padding in both buffers is scratch. Only copy the live ranges.
    snap = snapshot.flatten()
    for task, (start, nrows, n, s) in enumerate(headers[: count.item()].tolist()):
        ids = tuple(snap[start : start + (n + page - 1) // page].tolist())
        members = tuple(rows[task, :nrows].tolist())
        base = start % (spans.size(1) * snapshot.size(1))
        found.append((s, base, n, ids, members))
    assert sorted(tiles) == sorted(found)


@pytest.mark.parametrize(
    "batch,group,dim,page,q_len,layout,dtype",
    [
        (1, 1, 64, 1, 1, "NHD", torch.float16),
        (9, 3, 64, 2, 3, "HND", torch.bfloat16),
        (17, 2, 128, 4, 4, "NHD", torch.float16),
        (31, 4, 128, 8, 1, "HND", torch.bfloat16),
        (33, 2, 128, 16, 1, "NHD", torch.bfloat16),
        (7, 8, 64, 32, 8, "HND", torch.float16),
        (35, 1, 64, 64, 7, "NHD", torch.bfloat16),
        (4, 4, 128, 128, 2, "HND", torch.float16),
    ],
)
def test_reference(gpu, batch, group, dim, page, q_len, layout, dtype):
    gen = torch.Generator().manual_seed(146)
    h = 2 * group
    w = 1024 // page + 1
    table = torch.randint(0, 2 * w, (batch, w + 5), dtype=torch.int32, generator=gen)[
        :, :w
    ]
    table[:, : w // 2] = table[:1, : w // 2].clone()
    lengths = torch.tensor(
        ([513, 512, 511, 0, 1, 1024, 1025, 17] * batch)[:batch], dtype=torch.int32
    )
    table[torch.arange(w)[None, :] * page >= lengths[:, None]] = -91
    q = torch.randn(batch * q_len, h + 1, dim, dtype=dtype, generator=gen).to(gpu)[
        :, :h
    ]
    kv = torch.randn(2 * w, 2, page, 2, dim, dtype=dtype, generator=gen).to(gpu)
    cache = (
        kv
        if layout == "NHD"
        else tuple(t.transpose(1, 2).contiguous() for t in kv.unbind(1))
    )
    padded = torch.full((batch, w + 7), -33, dtype=torch.int32, device=gpu)
    table_gpu = padded[:, :w].copy_(table)
    runner = prepare_shared_paged_decode(
        q,
        cache,
        table_gpu,
        lengths.to(gpu),
        kv_layout=layout,
        sm_scale=0.12,
        q_len_per_req=q_len,
    )
    _check_partition(runner, table, lengths, page)
    _check(
        runner.run(q, cache, return_lse=True),
        _reference(q, kv, table, lengths, q_len, 0.12),
    )


def test_crossing_groups_and_duplicate_pages(gpu):
    # AB/CD, AC/BD and AD/BC cannot all be made contiguous by one permutation.
    # Use two copies of one physical page within each interval as well.
    page = 16
    n = 512 // page
    patterns = torch.tensor(
        [[0, 2, 4], [0, 3, 5], [1, 2, 5], [1, 3, 4]], dtype=torch.int32, device=gpu
    )
    table = patterns.repeat_interleave(n, dim=1)
    lens = torch.full((4,), n * 3 * page, dtype=torch.int32, device=gpu)
    q = torch.randn(4, 4, 64, dtype=torch.float16, device=gpu)
    kv = torch.randn(6, 2, page, 2, 64, dtype=q.dtype, device=gpu)
    r = prepare_shared_paged_decode(q, kv, table, lens)
    _check_partition(r, table.cpu(), lens.cpu(), page)
    assert r._metadata[0].item() == r._metadata[4].size(1) * 2
    got = r.run(q, kv, return_lse=True)
    _check(got, _reference(q, kv, table, lens))
    # Same values, all distinct physical IDs. Regrouping cannot change the
    # per-query order of arithmetic or the logical order of the split merge.
    copied = kv[table.flatten().long()].contiguous()
    distinct = torch.arange(table.numel(), device=gpu, dtype=torch.int32).view_as(table)
    ctrl = prepare_shared_paged_decode(q, copied, distinct, lens)
    for x, y in zip(got, ctrl.run(q, copied, return_lse=True), strict=True):
        assert torch.equal(x, y)


def _best_cut(table, lengths, page, height):
    # Exhaustive independent oracle using Python tuples of live page IDs.
    def score(cut):
        cost = 0
        for start, end in [(0, cut), (cut, table.size(1))]:
            counts = Counter()
            for ids, n in zip(table.tolist(), lengths.tolist(), strict=True):
                live = min(n, end * page) - start * page
                if live > 0:
                    count = (live + page - 1) // page
                    counts[(live, tuple(ids[start : start + count]))] += 1
            for (live, _), members in counts.items():
                cost += ((members + height - 1) // height) * ((live + 31) // 32)
        return cost, abs(cut - table.size(1) // 2), cut

    unit = max(1, table.size(1) // 64)
    return min(range(unit, table.size(1), unit), key=score)


@pytest.mark.parametrize(
    "page,pages",
    [(1, 512), (2, 128), (4, 64), (8, 64), (8, 32), (16, 32), (32, 8), (128, 4)],
)
def test_adaptive_cut(gpu, monkeypatch, page, pages):
    # Pin the panel width so the same shapes exercise this path on all SM counts.
    from flashinfer.experimental.shared_kv_decode import backend

    monkeypatch.setattr(backend, "_pages_per_split", lambda *args: pages)
    batch, q_len = 11, 8
    width = pages * 2
    lengths = torch.full((batch,), width * page, dtype=torch.int32)
    candidates = [1, pages - 1, pages + 1, width - 1]
    q = torch.randn(batch * q_len, 2, 64, dtype=torch.bfloat16, device=gpu)
    kv = torch.randn(batch + 1, 2, page, 1, 64, dtype=q.dtype, device=gpu)
    table = torch.empty((batch, width), dtype=torch.int32)
    t, l = torch.zeros_like(table, device=gpu), lengths.to(gpu)
    runner = prepare_shared_paged_decode(q, kv, t, l, q_len_per_req=q_len)
    height = runner._metadata[2].size(1)
    assert runner._adaptive
    for boundary in candidates:
        table[:, :boundary] = 0
        table[:, boundary:] = torch.arange(1, batch + 1)[:, None]
        # A single interior ID differs. Checking only the first ID of
        # a column, or assuming physical contiguity, would alias this row.
        if pages > 32:
            table[2, pages // 2 + 1] = batch
        lengths[-4:] = torch.tensor([boundary * page + 1, 0, 5, width * page - 1])
        runner.plan(t.copy_(table), l.copy_(lengths))
        split = _best_cut(table, lengths, page, height)
        assert runner._metadata[-1][0, 0].item() == split * page
        _check_partition(runner, table, lengths, page)
        _check(
            runner.run(q, kv, return_lse=True),
            _reference(q, kv, table, lengths, q_len),
        )


@pytest.mark.parametrize("page,pages", [(1, 512), (16, 32)])
def test_independent_and_connected_cuts(gpu, monkeypatch, page, pages):
    from flashinfer.experimental.shared_kv_decode import backend

    monkeypatch.setattr(backend, "_pages_per_split", lambda *args: pages)
    b, width, q_len = 32, 2 * pages, 3
    lane = torch.arange(b, dtype=torch.int32)
    cuts = torch.tensor([128, 384, 640, 896], dtype=torch.int32)[lane % 4]
    lengths = cuts + 32
    pos = torch.arange(width) * page
    # Four interleaved groups. The private tails deliberately use the same
    # IDs at *different* positions in four requests of different lengths.
    table = torch.where(
        pos[None, :] < cuts[:, None], (lane % 4)[:, None], (4 + lane // 4)[:, None]
    )
    table[pos[None, :] >= lengths[:, None]] = -1
    q = torch.randn(b * q_len, 2, 64, device=gpu, dtype=torch.bfloat16)
    kv = torch.randn(80, 2, page, 1, 64, device=gpu, dtype=q.dtype)
    t, l = table.to(gpu), lengths.to(gpu)
    r = prepare_shared_paged_decode(q, kv, t, l, q_len_per_req=q_len)
    assert r._metadata[-1][:, 0].tolist() == cuts.tolist()
    _check_partition(r, table, lengths, page)
    _check(r.run(q, kv, return_lse=True), _reference(q, kv, table, lengths, q_len))

    # Alternating pairs (0,1), (2,3), ... on the left and (1,2),
    # (3,4), ... on the right connect all 32 rows transitively. Compare
    # the chosen common boundary with an exhaustive CPU search.
    lengths.fill_(width * page)
    end = torch.tensor([128, 384, 640, 896])[lane // 2 % 4]
    table = torch.where(
        pos[None, :] < end[:, None], (lane // 2)[:, None], (16 + lane)[:, None]
    )
    table[:, -64 // page :] = (48 + (lane + 1) // 2)[:, None]
    r.plan(t.copy_(table), l.copy_(lengths))
    cut = _best_cut(table, lengths, page, r._metadata[2].size(1))
    assert r._metadata[-1][:, 0].tolist() == [cut * page] * b
    _check_partition(r, table, lengths, page)
    _check(r.run(q, kv, return_lse=True), _reference(q, kv, table, lengths, q_len))


def test_captured_replan_and_retained_run(gpu):
    stream = torch.cuda.Stream(device=gpu)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        b, w, p = 6, 83, 16
        table = torch.zeros((b, w), device=gpu, dtype=torch.int32)
        lengths = torch.full((b,), p * w, device=gpu, dtype=torch.int32)
        q = torch.randn(b * 4, 4, 64, dtype=torch.bfloat16, device=gpu)
        kv = torch.randn(97, 2, p, 2, 64, dtype=q.dtype, device=gpu)
        out = torch.empty_like(q)
        lse = torch.empty(q.shape[:2], device=gpu)
        runner = prepare_shared_paged_decode(q, kv, table, lengths, q_len_per_req=4)

        def run():
            runner.run(q, kv, out=out, lse=lse)

        run()
        both = torch.cuda.CUDAGraph()
        with torch.cuda.graph(both, stream=stream):
            runner.plan(table, lengths)
            run()
        only_run = torch.cuda.CUDAGraph()
        with torch.cuda.graph(only_run, stream=stream):
            run()
        storage = [t.data_ptr() for t in runner._metadata]
        for i in range(5):
            q.normal_()
            kv.normal_()
            table.random_(0, len(kv))
            lengths.copy_(
                torch.tensor(
                    [p * w - 1, 513, 512, 2, 1, 0], device=gpu, dtype=torch.int32
                )
            )
            if i % 2:
                table[:, :32] = table[:1, :32].clone()
            if i == 2:
                lengths.zero_()
            if i == 3:
                table[1, 2] = len(kv)
                table[0, 0] = -1
                lengths[2] = -1
                lengths[3] = w * p + 1
            both.replay()
            _check((out, lse), _reference(q, kv, table, lengths, 4))
            # Replan outside capture with a narrower, different table and
            # release the input. A stale page pointer must not survive.
            replacement = table[:, : i + 1].clone().abs_().remainder_(len(kv))
            shorter = lengths.clamp(0, (i + 1) * p)
            expected = _reference(q, kv, replacement, shorter, 4)
            runner.plan(replacement, shorter)
            replacement.fill_(-1)
            shorter.zero_()
            only_run.replay()
            _check((out, lse), expected)
            assert storage == [t.data_ptr() for t in runner._metadata]
            with pytest.raises(ValueError, match="block_tables"):
                runner.plan(
                    torch.zeros(b, w + 1, dtype=torch.int32, device=gpu), lengths
                )
            only_run.replay()
            _check((out, lse), expected)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("budget", [1, 3, None])
def test_long_ragged_budget_and_poisoned_padding(gpu, budget):
    # A fully shared first page, two independent sequences with different
    # numbers of reductions and a last page whose padding must not feed PV.
    b, h, d, w, p = 3, 2, 64, 1347, 16
    q = torch.randn(b, h, d, device=gpu, dtype=torch.float16)
    kv = torch.randn(w + 1, 2, p, 1, d, device=gpu, dtype=q.dtype)
    table = torch.arange(w, dtype=torch.int32, device=gpu).repeat(b, 1)
    lengths = torch.tensor([w * p - 1, 33, 0], device=gpu, dtype=torch.int32)
    table[1, 2] = w
    kv[w, :, 1:] = torch.nan
    kv[w - 1, :, -1] = torch.nan
    size = b * h * (d + 2) * 4
    guard = None
    buf = None
    if budget is not None:
        guard = torch.full((size * budget + 32,), 231, dtype=torch.uint8, device=gpu)
        buf = guard[16:-16]
    runner = prepare_shared_paged_decode(q, kv, table, lengths, workspace_buffer=buf)
    if budget is not None:
        assert runner._partial.size(1) <= budget
        assert runner._partial.data_ptr() == buf.data_ptr()
    else:
        assert runner._partial.size(1) > 32
    _check(runner.run(q, kv, return_lse=True), _reference(q, kv, table, lengths))
    if guard is not None:
        assert (guard[:16] == 231).all() and (guard[-16:] == 231).all()


def test_adaptive_tail_under_graph_replay(gpu, monkeypatch):
    from flashinfer.experimental.shared_kv_decode import backend

    # The ninth 512-token interval can contain both branch and private pages.
    # A constrained workspace has no spare slot to split this final interval.
    monkeypatch.setattr(backend, "_pages_per_split", lambda *args: 32)
    b, p, w, d = 10, 16, 285, 64
    stream = torch.cuda.Stream(device=gpu)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        q = torch.randn(b, 2, d, device=gpu, dtype=torch.float16)
        kv = torch.randn(b + 1, 2, p, 1, d, device=gpu, dtype=q.dtype)
        table = torch.zeros((b, w), device=gpu, dtype=torch.int32)
        lens = torch.full((b,), p * w, device=gpu, dtype=torch.int32)
        r = prepare_shared_paged_decode(q, kv, table, lens)
        buf = torch.empty(b * 2 * (d + 2) * 4 * 9, device=gpu, dtype=torch.uint8)
        capped = prepare_shared_paged_decode(q, kv, table, lens, workspace_buffer=buf)
        assert r._metadata[-1].size(1) == 10
        assert capped._metadata[-1].size(1) == 9
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            r.plan(table, lens)
            out = r.run(q, kv, return_lse=True)
        for pos in [282, 264, 256, 281]:
            table.zero_()
            table[:, pos:] = torch.arange(1, b + 1, device=gpu)[:, None]
            if pos == 281:
                table[-1, 277] = len(kv)
            graph.replay()
            if pos == 282:
                assert r._metadata[-1][0, -2:].tolist() == [416, 48]
            ref = _reference(q, kv, table, lens)
            _check(out, ref)
            capped.plan(table, lens)
            _check(capped.run(q, kv, return_lse=True), ref)
    torch.cuda.current_stream().wait_stream(stream)


def test_user_workspace_aliasing(gpu):
    arena = torch.empty(65536, dtype=torch.uint8, device=gpu)
    buf = arena[:8192]
    q = arena[8192:10240].view(torch.bfloat16).view(4, 4, 64).zero_()
    kv = torch.randn(3, 2, 16, 2, 64, dtype=q.dtype, device=gpu)
    table = torch.zeros(4, 1, dtype=torch.int32, device=gpu)
    lens = torch.full((4,), 16, dtype=torch.int32, device=gpu)
    bad = buf[:2048].view(q.dtype).view_as(q)
    with pytest.raises(ValueError, match="disjoint"):
        prepare_shared_paged_decode(bad, kv, table, lens, workspace_buffer=buf)
    r = prepare_shared_paged_decode(q, kv, table, lens, workspace_buffer=buf)
    out = torch.empty_like(q)
    r.run(q, kv, out=out)
    with pytest.raises(ValueError, match="disjoint"):
        r.plan(buf[:16].view(torch.int32).view(4, 1), lens)
    with pytest.raises(ValueError, match="disjoint"):
        r.run(q, kv, out=bad)
    with pytest.raises(ValueError, match="disjoint"):
        r.run(q, kv, out=out, lse=out.view(torch.float32).flatten()[:16].view(4, 4))


def test_validation(gpu):
    q = torch.randn(4, 4, 64, dtype=torch.float16, device=gpu)
    kv = torch.randn(5, 2, 16, 2, 64, dtype=q.dtype, device=gpu)
    table = torch.zeros(4, 2, dtype=torch.int32, device=gpu)
    lens = torch.full((4,), 16, dtype=torch.int32, device=gpu)
    for options in [
        {"kv_layout": "BAD"},
        {"q_len_per_req": 0},
        {"q_len_per_req": False},
        {"sm_scale": float("nan")},
        {"sm_scale": 0.0},
        {"sm_scale": 1e-60},
        {"sm_scale": 1e60},
        {"workspace_buffer": torch.empty(1, dtype=torch.uint8, device=gpu)},
        {"workspace_buffer": torch.empty(8193, dtype=torch.uint8, device=gpu)[1:]},
    ]:
        with pytest.raises(ValueError):
            prepare_shared_paged_decode(q, kv, table, lens, **options)
    r = prepare_shared_paged_decode(q, kv, table, lens)
    with pytest.raises(ValueError, match="dtype"):
        r.plan(table.long(), lens)
    with pytest.raises(ValueError, match="device"):
        r.plan(table, lens.cpu())
    with pytest.raises(ValueError, match="shape"):
        r.run(q, kv[:1])
    with pytest.raises(ValueError, match="dtype"):
        r.run(q, kv, out=torch.empty_like(q, dtype=torch.float32))
    with pytest.raises(ValueError, match="shape"):
        r.run(q, kv, lse=torch.empty(4, 5, device=gpu))
    with pytest.raises(ValueError, match="aligned"):
        r.run(q, torch.empty(kv.numel() + 1, device=gpu, dtype=q.dtype)[1:].view_as(kv))
    with pytest.raises(ValueError):
        prepare_shared_paged_decode(q[:, :3], kv, table, lens)


@pytest.mark.parametrize("page", [1, 2, 4, 8, 16])
def test_csr_replay_and_layout_switch(gpu, page, monkeypatch):
    from flashinfer.experimental.shared_kv_decode import backend

    # Force the five vectorized planner variants independently of SM count.
    monkeypatch.setattr(backend, "_pages_per_split", lambda *args: 512 // page)
    # Exercise an offset into a larger stream, a duplicate page and rows
    # that grow, shrink and become empty without recapturing.
    b, width = 6, 1025 // page + 1
    stream = torch.cuda.Stream(device=gpu)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        gen = torch.Generator().manual_seed(347)
        q = torch.randn(b, 4, 128, device=gpu, dtype=torch.bfloat16)
        kv = torch.randn(73, 2, page, 2, 128, device=gpu, dtype=q.dtype)
        cache = kv.squeeze(2) if page == 1 else kv
        ptr = torch.zeros(b + 1, device=gpu, dtype=torch.int32)
        idx = torch.full((b * width + 3,), -1, device=gpu, dtype=torch.int32)
        last = torch.zeros(b, device=gpu, dtype=torch.int32)
        csr = (ptr, idx, last)
        r = prepare_shared_paged_decode(q, cache, csr, max_pages_per_seq=width)
        assert r._adaptive
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            r.plan(csr)
            got = r.run(q, cache, return_lse=True)
        for lens in [[1025, 0, 1, 512, 510, 1023], [0] * b, [37, 516, 511, 8, 19, 0]]:
            lengths = torch.tensor(lens, dtype=torch.int32)
            table = torch.randint(
                0, len(kv), (b, width), generator=gen, dtype=torch.int32
            )
            table[:, : width // 2] = table[0, : width // 2].clone()
            sizes = (lengths + page - 1) // page
            ptr[0] = 3
            ptr[1:].copy_(sizes.cumsum(0) + 3)
            last.copy_((lengths - 1) % page + 1)
            flat = table[torch.arange(width)[None, :] < sizes[:, None]]
            idx.fill_(-1)
            idx[3 : 3 + len(flat)].copy_(flat)
            graph.replay()
            _check(got, _reference(q, kv, table, lengths))
            r.plan(table.to(gpu), lengths.to(gpu))
            for a, other in zip(got, r.run(q, cache, return_lse=True), strict=True):
                assert torch.equal(a, other)
            if lens[0] > 512:
                # Corrupt a single live ID handled by a different warp
                # from the first. Suppress both halves of that row.
                bad = 512 // page + 1
                table[0, bad] = idx[3 + bad] = len(kv)
                graph.replay()
                _check(got, _reference(q, kv, table, lengths))
        r.plan((ptr.zero_(), idx[:0], last))
        assert r.run(q, cache).count_nonzero() == 0
    torch.cuda.current_stream().wait_stream(stream)


def test_malformed_csr_isolated(gpu):
    q = torch.ones(6, 2, 64, dtype=torch.float16, device=gpu)
    kv = torch.ones(3, 2, 16, 2, 64, dtype=q.dtype, device=gpu)

    def ints(data):
        return torch.tensor(data, dtype=torch.int32, device=gpu)

    # Valid, bad last length, decreasing, negative, too many pages,
    # and beyond the supplied index stream. Validate before dereferencing.
    ptr = ints([0, 1, 2, -1, 0, 3, 5])
    idx = ints([0, 1, 2, 0])
    last = ints([3, 17, 1, 1, 1, 1])
    csr = (ptr, idx, last)
    r = prepare_shared_paged_decode(q, kv, csr, max_pages_per_seq=2)
    out, lse = r.run(q, kv, return_lse=True)
    assert torch.equal(out[0], q[0]) and lse[0].isfinite().all()
    assert out[1:].isnan().all() and lse[1:].isnan().all()
    with pytest.raises(ValueError, match="max_pages_per_seq"):
        prepare_shared_paged_decode(q, kv, csr)
    with pytest.raises(ValueError, match="CSR"):
        r.plan(csr, last)
    with pytest.raises(ValueError, match="indptr"):
        r.plan((ptr[:-1], idx, last))
    with pytest.raises(ValueError, match="vector"):
        r.plan((ptr, idx[::2], last))


@pytest.mark.parametrize("page", [16, 64])
def test_cross_cohort_replay(gpu, monkeypatch, page):
    from flashinfer.experimental.shared_kv_decode import backend

    # Sixteen interleaved families recur across four warps. The families
    # change between the first and second interval pairs. Include a final
    # partial pool and exercise both the fixed and paired plans.
    monkeypatch.setattr(backend, "_pages_per_split", lambda *args: 4)
    b, w = 129, 16
    rows = torch.arange(b, dtype=torch.int32)
    table = torch.stack([rows % 16, 16 + (rows // 4) % 16], 1).repeat_interleave(8, 1)
    lengths = torch.full((b,), w * page, dtype=torch.int32)
    gen = torch.Generator().manual_seed(139)
    q = torch.randn(b, 2, 64, dtype=torch.float16, generator=gen).to(gpu)
    kv = torch.randn(64, 2, page, 1, 64, dtype=q.dtype, generator=gen).to(gpu)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        idx = table.flatten().to(gpu)
        csr = (
            torch.arange(b + 1, dtype=torch.int32, device=gpu) * w,
            idx,
            torch.full((b,), page, dtype=torch.int32, device=gpu),
        )
        r = prepare_shared_paged_decode(q, kv, csr, max_pages_per_seq=w)
        assert r._adaptive == (page == 64)
        assert r._order is not None
        assert r.workspace_bytes == sum(
            t.nbytes for t in (*r._metadata, r._order, r._partial, r._stats)
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            r.plan(csr)
            got = r.run(q, kv, return_lse=True)
        graph.replay()
        _check(got, _reference(q, kv, table, lengths))
        _check_partition(r, table, lengths, page)
        assert r._metadata[0].item() == 4 * 17
        assert not torch.equal(r._order[0], r._order[2])

        # Equal probe pages with differing interiors cannot authorize reuse.
        table[:, ::2] = 0
        table[:, 1::2] = (rows[:, None] * 7 + 9) % 64
        idx.copy_(table.flatten())
        graph.replay()
        _check_partition(r, table, lengths, page)
        _check(got, _reference(q, kv, table, lengths))
        # Corrupt a probe, then a CSR offset. Only affected rows are invalid.
        idx[64 * w] = table[64, 0] = -1
        csr[0][35] = -1
        lengths[34:36] = -1
        graph.replay()
        _check(got, _reference(q, kv, table, lengths))
    torch.cuda.current_stream().wait_stream(stream)


def test_per_pool_choice(gpu, monkeypatch):
    from flashinfer.experimental.shared_kv_decode import backend

    # In the first pair, four 24+8 groups are already warp-aligned.
    # Sorting solely by physical page ID would split large groups across
    # warp boundaries. In the second pair the rows are badly interleaved.
    monkeypatch.setattr(backend, "_pages_per_split", lambda *args: 4)
    b, page = 128, 64
    ids = torch.arange(b, dtype=torch.int32)
    first = ids // 32 + 4 * (ids % 32 >= 24).int()
    second = 8 + ids % 16
    t = torch.stack((first, second), dim=1).repeat_interleave(8, 1)
    lens = torch.full((b,), 16 * page, dtype=torch.int32)
    gen = torch.Generator().manual_seed(197)
    q = torch.randn(b, 2, 64, dtype=torch.float16, generator=gen).to(gpu)
    kv = torch.randn(24, 2, page, 1, 64, dtype=q.dtype, generator=gen).to(gpu)
    raw = torch.full((b * 2 * 66 * 4 * 4 + 32,), 17, dtype=torch.uint8, device=gpu)
    r = prepare_shared_paged_decode(
        q, kv, t.to(gpu), lens.to(gpu), workspace_buffer=raw[16:-16]
    )
    assert r._adaptive
    assert torch.equal(r._order[0].cpu(), ids)
    assert torch.equal(r._order[2].cpu(), second.argsort(stable=True).int())
    assert r._metadata[0].item() == 2 * (8 + 16)
    _check_partition(r, t, lens, page)
    _check(r.run(q, kv, return_lse=True), _reference(q, kv, t, lens))
    assert (raw[:16] == 17).all() and (raw[-16:] == 17).all()


def test_parent_vs_children(gpu, monkeypatch):
    from flashinfer.experimental.shared_kv_decode import backend

    # Within each half the first pair can pack (24, 8) together.
    # Sorting across halves would produce (24, 24, 8, 8) and break up
    # four groups. The second pair benefits from crossing halves.
    monkeypatch.setattr(backend, "_pages_per_split", lambda *args: 4)
    b, page = 256, 64
    gen = torch.Generator().manual_seed(389)
    base = torch.arange(8).repeat_interleave(torch.tensor([24, 8] * 4))
    first = torch.stack(
        [2 * base[torch.randperm(128, generator=gen)] + i for i in range(2)]
    )
    second = 16 + torch.arange(b) % 16
    table = torch.stack((first.flatten(), second), 1).int().repeat_interleave(8, 1)
    lengths = torch.full((b,), 16 * page, dtype=torch.int32)
    q = torch.randn(b, 2, 64, dtype=torch.float16, generator=gen).to(gpu)
    kv = torch.randn(32, 2, page, 1, 64, dtype=q.dtype, generator=gen).to(gpu)
    r = prepare_shared_paged_decode(q, kv, table.to(gpu), lengths.to(gpu))
    child = first.argsort(dim=1, stable=True) + torch.tensor([[0], [128]])
    assert torch.equal(r._order[0].cpu(), child.flatten().int())
    assert torch.equal(r._order[2].cpu(), second.argsort(stable=True).int())
    assert r._metadata[0].item() == 2 * (16 + 16)
    _check_partition(r, table, lengths, page)
    _check(r.run(q, kv, return_lse=True), _reference(q, kv, table, lengths))


@pytest.mark.parametrize("q_len,split", [(1, 1), (4, 4)])
def test_fixed_split_regrouping(gpu, q_len, split):
    # Pin 16- or 64-token splits. The batch straddles a warp boundary.
    # Test the 32-state merge boundary and a partial causal tail.
    b, p, w = 41, 16, 32 * split + 1
    gen = torch.Generator().manual_seed(903)
    ids = torch.arange(b, dtype=torch.int32)
    table = (
        torch.arange(w, dtype=torch.int32)[None, :] + (ids % 3)[:, None]
    ).remainder(47)
    table[:, -1] = ids
    lengths = torch.full((b,), (w - 1) * p + 1, dtype=torch.int32)
    lengths[::7] = 31
    lengths[1::11] = q_len
    q = torch.randn(b * q_len, 2, 64, dtype=torch.bfloat16, generator=gen).to(gpu)
    kv = torch.randn(47, 2, p, 1, 64, dtype=q.dtype, generator=gen).to(gpu)
    opts = dict(q_len_per_req=q_len, fixed_split_size=split)
    r = prepare_shared_paged_decode(q, kv, table.to(gpu), lengths.to(gpu), **opts)
    assert not r._adaptive and r._metadata[-1].size(1) == 33
    full = r.run(q, kv, return_lse=True)
    _check(full, _reference(q, kv, table, lengths, q_len))
    take = torch.tensor([40, 1, 8, 31, 35, 6, 3, 12, 30, 0])
    subset = q.view(b, q_len, 2, 64)[take].flatten(0, 1)
    r = prepare_shared_paged_decode(
        subset,
        kv,
        table[take].to(gpu),
        lengths[take].to(gpu),
        max_pages_per_seq=w + 9,
        **opts,
    )
    for actual, ref in zip(r.run(subset, kv, return_lse=True), full, strict=True):
        target = ref.view(b, q_len, *ref.shape[1:])[take].flatten(0, 1)
        assert torch.equal(actual.view(torch.uint8), target.view(torch.uint8))

    tiny = torch.empty(q.size(0) * 2 * 66 * 4, device=gpu, dtype=torch.uint8)
    with pytest.raises(ValueError, match="scratch"):
        prepare_shared_paged_decode(
            q, kv, table.to(gpu), lengths.to(gpu), workspace_buffer=tiny, **opts
        )
    for size in (0, -1, 4.5, True):
        with pytest.raises(ValueError, match="fixed_split_size"):
            prepare_shared_paged_decode(
                q,
                kv,
                table.to(gpu),
                lengths.to(gpu),
                q_len_per_req=q_len,
                fixed_split_size=size,
            )

    if q_len > 1:
        with pytest.raises(ValueError, match="fixed_split_size"):
            prepare_shared_paged_decode(
                q,
                kv[:, :, :1],
                table.to(gpu),
                lengths.to(gpu),
                q_len_per_req=q_len,
                fixed_split_size=1,
            )
