# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""H100 / H200 paged auto must preserve native schedules and retained cuDNN graphs."""

from itertools import accumulate

import pytest
import torch

import flashinfer
import flashinfer.prefill as fp


@pytest.fixture(
    params=[
        (layout, page, True) for layout in ("HND", "NHD") for page in (16, 32, 64, 128)
    ]
    + [("HND", 16, False)]
)
def storage_mask(request):
    # Extra layouts/pages remain causal; noncausal keeps its qualified storage.
    return request.param


def cache_layout(kv, layout):
    return kv if layout == "HND" else kv.transpose(2, 3).contiguous()


def require_h100():
    if not torch.cuda.is_available():
        pytest.skip("requires H100")
    p = torch.cuda.get_device_properties(0)
    if p.name != "NVIDIA H100 80GB HBM3" or p.multi_processor_count != 132:
        pytest.skip("requires the qualified H100 80GB HBM3 target")
    if not (
        fp._cudnn_supports_paged_auto() and fp._cudnn_has_hopper_d256_prefill_engine()
    ):
        pytest.skip("requires the qualified cuDNN paged runtime and its D256 engine")


def require_long_key_target():
    if not torch.cuda.is_available():
        pytest.skip("requires H100 or H200")
    p = torch.cuda.get_device_properties(0)
    if (
        p.name not in ("NVIDIA H100 80GB HBM3", "NVIDIA H200")
        or p.multi_processor_count != 132
    ):
        pytest.skip("requires the qualified H100 80GB HBM3 or H200 target")
    if not (
        fp._cudnn_supports_paged_auto() and fp._cudnn_has_hopper_d256_prefill_engine()
    ):
        pytest.skip("requires the qualified cuDNN paged runtime and its D256 engine")


@pytest.mark.parametrize("first", ["fa2", "fa3", "cudnn"])
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("caller_table", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hopper_paged_auto_retained_capture(
    storage_mask, dtype, first, return_lse, caller_table
):
    require_h100()
    layout, page, causal = storage_mask
    shapes = [[64, 64, 64, 64], [65, 63, 64, 64]]
    start = 0 if first == "fa2" else 1
    # Group 2 excludes short-query cuDNN. Keep the Q64 partition below
    # the 64-tile FA3 threshold (even with CTA_Q=64 wave splitting) so
    # fa2-first and cudnn-fallback still exercise the FA2 route.
    b, d, nk = 4, 256, 4096
    hq, hk = (8, 4) if first in ("fa2", "cudnn") else (32, 16)
    pageptr = torch.arange(b + 1, dtype=torch.int32) * (nk // page)
    indices = torch.arange(b * nk // page, dtype=torch.int32, device="cuda")
    table = indices.reshape(b, nk // page).clone()
    last = torch.full((b,), page, dtype=torch.int32)
    lengths = torch.full((b,), nk, dtype=torch.int32)
    qptr = torch.tensor([0, *accumulate(shapes[start])], dtype=torch.int32)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        torch.empty(256 << 20, device="cuda", dtype=torch.uint8),
        layout,
        backend="auto",
        use_cuda_graph=True,
        qo_indptr_buf=qptr.cuda(),
        paged_kv_indptr_buf=pageptr.cuda(),
        paged_kv_indices_buf=indices.clone(),
        paged_kv_last_page_len_buf=last.cuda(),
    )
    q = torch.zeros(256, hq, d, dtype=dtype, device="cuda")
    kv = torch.zeros(b * nk // page, 2, hk, page, d, dtype=q.dtype, device=q.device)
    kv = cache_layout(kv, layout)
    k, v = kv[:, 0], kv[:, 1]
    v_hnd = v if layout == "HND" else v.transpose(1, 2)
    positions = torch.arange(nk, device=q.device).repeat(b).reshape(-1, page)
    source_weights = torch.arange(1, b + 1, device=q.device).repeat_interleave(
        nk // page
    )
    v_hnd.copy_(
        (positions >= nk - 64)[:, None, :, None]
        * (128 * source_weights[:, None, None, None])
    )
    out = torch.empty_like(q)
    lse = torch.empty(256, hq, dtype=torch.float32, device=q.device)

    def plan(qs, initial=False):
        qptr.copy_(torch.tensor([0, *accumulate(qs)], dtype=torch.int32))
        # An overdeclared first plan keeps FA3. A later tighter declaration
        # must not abandon the native schedule retained by its capture.
        maximum = 128 if initial and first == "fa3" else max(qs)
        w.plan(
            qptr,
            pageptr,
            indices,
            last,
            hq,
            hk,
            d,
            page,
            causal=causal,
            q_data_type=q.dtype,
            seq_lens=lengths,
            block_tables=table if caller_table else None,
            max_token_per_sequence=maximum,
            max_sequence_kv=nk,
        )

    def run():
        return w.run(
            q,
            (k, v),
            out=out,
            lse=lse if return_lse else None,
            return_lse=return_lse,
            lse_base="ln",
        )

    def check(qs, multiplier, rowmap):
        counts = torch.cat(
            [
                torch.arange(nk - nq + 1, nk + 1, device=q.device, dtype=torch.float64)
                if causal
                else torch.full((nq,), nk, device=q.device, dtype=torch.float64)
                for nq in qs
            ]
        )
        weights = torch.cat(
            [
                torch.full((nq,), rowmap[i] + 1, device=q.device, dtype=torch.float64)
                for i, nq in enumerate(qs)
            ]
        )
        expected = (
            128 * multiplier * weights * (counts - (nk - 64)).clamp_min(0) / counts
        ).float()
        torch.testing.assert_close(
            out.float(),
            expected[:, None, None].expand_as(out),
            atol=0.002 if dtype == torch.float16 else 0.02,
            rtol=0.002 if dtype == torch.float16 else 0.02,
        )
        if return_lse:
            torch.testing.assert_close(
                lse,
                counts.log().float()[:, None].expand_as(lse),
                atol=0.002,
                rtol=0.002,
            )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        plan(shapes[start], initial=True)
        assert w._backend == first
        if first == "cudnn":
            assert w._cudnn_paged_bounds is None
        for _ in range(5):
            run()
        check(shapes[start], 1, list(range(b)))
        with torch.cuda.graph(graph, stream=stream):
            run()
        # Both directions preserve total Q but move the causal boundary.
        for phase, index in enumerate([1 - start, start]):
            multiplier = phase + 2
            v_hnd.copy_(
                (positions >= nk - 64)[:, None, :, None]
                * (128 * multiplier * source_weights[:, None, None, None])
            )
            # Distinct source-row values make a stale page table observable.
            rowmap = torch.arange(b).roll(phase + 1).tolist()
            indices.copy_(
                torch.arange(b * nk // page, device=q.device, dtype=torch.int32)
                .reshape(b, -1)
                .roll(phase + 1, 0)
                .flatten()
            )
            table.copy_(indices.reshape_as(table))
            plan(shapes[index])
            expected = "fa2" if first in ("fa2", "cudnn") else "fa3"
            assert w._backend == expected
            out.fill_(float("nan"))
            lse.fill_(float("nan"))
            run()
            check(shapes[index], multiplier, rowmap)
            out.fill_(float("nan"))
            lse.fill_(float("nan"))
            graph.replay()
            check(shapes[index], multiplier, rowmap)
        stream.synchronize()
    graph.reset()


@pytest.mark.parametrize("first", ["fa3", "cudnn"])
@pytest.mark.parametrize("initial_causal", [True, False])
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hopper_mask_replan_preserves_each_captured_mask(
    dtype, first, initial_causal, return_lse
):
    require_h100()
    batch, nq, nk, hq, hk, d, page = 2, 256, 8192, 32, 4, 256, 16
    qptr = torch.arange(batch + 1, dtype=torch.int32) * nq
    pageptr = torch.arange(batch + 1, dtype=torch.int32) * (nk // page)
    indices = torch.arange(batch * nk // page, device="cuda", dtype=torch.int32)
    last = torch.full((batch,), page, dtype=torch.int32)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        torch.empty(256 << 20, device="cuda", dtype=torch.uint8),
        "HND",
        backend="auto",
        use_cuda_graph=True,
        qo_indptr_buf=qptr.cuda(),
        paged_kv_indptr_buf=pageptr.cuda(),
        paged_kv_indices_buf=indices.clone(),
        paged_kv_last_page_len_buf=last.cuda(),
    )
    q = torch.zeros(batch * nq, hq, d, dtype=dtype, device="cuda")
    kv = torch.zeros(batch * nk // page, 2, hk, page, d, dtype=dtype, device=q.device)
    k, v = kv[:, 0], kv[:, 1]
    out = torch.empty_like(q)
    lse = torch.empty(batch * nq, hq, device=q.device, dtype=torch.float32)
    positions = torch.arange(nk, device=q.device).repeat(batch).reshape(-1, page)
    weights = torch.arange(1, batch + 1, device=q.device).repeat_interleave(nk // page)
    lengths = torch.full((batch,), nk, dtype=torch.int32)

    def run():
        return w.run(
            q,
            (k, v),
            out=out,
            lse=lse if return_lse else None,
            return_lse=return_lse,
            lse_base="ln",
        )

    def reference(causal, scale, rowmap):
        count = (
            torch.arange(nk - nq + 1, nk + 1, device=q.device, dtype=torch.float64)
            if causal
            else torch.full((nq,), nk, device=q.device, dtype=torch.float64)
        ).repeat(batch)
        row_weights = torch.repeat_interleave(
            torch.tensor(rowmap, device=q.device, dtype=torch.float64) + 1, nq
        )
        expected = scale * row_weights * (count - (nk - 128)).clamp_min(0) / count
        return expected.float(), count.log().float()

    def check(causal, scale, rowmap):
        expected, stats = reference(causal, scale, rowmap)
        torch.testing.assert_close(
            out.float(),
            expected[:, None, None].expand_as(out),
            atol=0.002,
            rtol=0.002 if dtype == torch.float16 else 0.02,
        )
        if return_lse:
            torch.testing.assert_close(
                lse, stats[:, None].expand_as(lse), atol=0.002, rtol=0.002
            )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    captures = []
    with torch.cuda.stream(stream):
        for phase, causal in enumerate(
            (initial_causal, not initial_causal, initial_causal)
        ):
            scale = 128 * (phase + 1)
            rowmap = torch.arange(batch).roll(phase + 1).tolist()
            v.copy_(
                (positions >= nk - 128)[:, None, :, None]
                * scale
                * weights[:, None, None, None]
            )
            indices.copy_(
                torch.arange(batch * nk // page, device=q.device, dtype=torch.int32)
                .reshape(batch, -1)
                .roll(phase + 1, 0)
                .flatten()
            )
            w.plan(
                qptr,
                pageptr,
                indices,
                last,
                hq,
                hk,
                d,
                page,
                causal=causal,
                q_data_type=dtype,
                seq_lens=lengths,
                max_token_per_sequence=2 * nq if phase == 0 and first == "fa3" else nq,
                max_sequence_kv=nk,
            )
            assert w._backend == first
            for _ in range(3):
                run()
            check(causal, scale, rowmap)
            expected, _ = reference(causal, scale, rowmap)
            other_mask, _ = reference(not causal, scale, rowmap)
            stale_map, _ = reference(causal, scale, list(reversed(rowmap)))
            assert bool(((expected - other_mask).abs() > 0.1).any())
            assert bool(((expected - stale_map).abs() > 0.1).any())
            if phase < 2:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    run()
                captures.append((causal, graph))
            for captured_mask, graph in captures:
                out.fill_(float("nan"))
                lse.fill_(float("nan"))
                graph.replay()
                check(captured_mask, scale, rowmap)
        stream.synchronize()
    for _, graph in captures:
        graph.reset()


# Native half-precision paged kernels accept a host float sm_scale. Exercise
# device-resident Q/K scale replay on the admitted cuDNN routes; retain Python
# scale checks across native and cuDNN routes.
@pytest.mark.parametrize(
    "nq,nk,tensor_scales",
    [(nq, nk, False) for nq in (64, 65, 129) for nk in (512, 16384)]
    + [(nq, 16384, True) for nq in (65, 129)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hopper_paged_auto_runtime_scales(storage_mask, dtype, nq, nk, tensor_scales):
    require_h100()
    layout, page, causal = storage_mask
    torch.manual_seed(83)
    hq, hk, d = 16, 4, 256
    q = torch.randn(nq, hq, d, device="cuda", dtype=dtype)
    kv = torch.randn(nk // page, 2, hk, page, d, device=q.device, dtype=q.dtype)
    kv = cache_layout(kv, layout)
    k, v = kv[:, 0], kv[:, 1]
    k_hnd = k if layout == "HND" else k.transpose(1, 2)
    v_hnd = v if layout == "HND" else v.transpose(1, 2)
    ix = torch.randperm(nk // page, device=q.device, dtype=torch.int32)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        torch.empty(128 << 20, device=q.device, dtype=torch.uint8),
        layout,
        backend="auto",
    )
    w.plan(
        torch.tensor([0, nq], dtype=torch.int32),
        torch.tensor([0, nk // page], dtype=torch.int32),
        ix,
        torch.tensor([page], dtype=torch.int32),
        hq,
        hk,
        d,
        page,
        causal=causal,
        q_data_type=q.dtype,
    )
    if nq <= 64:
        assert w._backend == ("cudnn" if causal and nk == 16384 else "fa2")
    else:
        assert w._backend == ("cudnn" if nk == 16384 else "fa3")
    keys = (
        k_hnd[ix.long()]
        .permute(0, 2, 1, 3)
        .reshape(nk, hk, d)
        .double()
        .repeat_interleave(hq // hk, 1)
    )
    values = (
        v_hnd[ix.long()]
        .permute(0, 2, 1, 3)
        .reshape(nk, hk, d)
        .double()
        .repeat_interleave(hq // hk, 1)
    )
    allowed = (
        torch.arange(nk, device=q.device)[None, :]
        <= (nk - nq + torch.arange(nq, device=q.device))[:, None]
    )
    graph = None
    if tensor_scales:
        scale_buffers = [torch.tensor(1.0, device=q.device) for _ in range(3)]

        def run_scaled():
            return w.run(
                q,
                (k, v),
                return_lse=True,
                lse_base="ln",
                q_scale=scale_buffers[0],
                k_scale=scale_buffers[1],
                v_scale=scale_buffers[2],
            )

        for _ in range(3):
            run_scaled()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, lse = run_scaled()
    for qs, ks, vs in [(0.5, 1.0, 1.0), (1.0, 0.25, 1.0), (1.0, 1.0, 0.75)]:
        scores = torch.einsum("qhd,khd->hqk", q.double(), keys) * (d**-0.5 * qs * ks)
        if causal:
            scores.masked_fill_(~allowed[None], float("-inf"))
        ref = torch.einsum("hqk,khd->qhd", scores.softmax(-1), values) * vs
        stats = scores.logsumexp(-1).transpose(0, 1)
        if tensor_scales:
            for buffer, value in zip(scale_buffers, (qs, ks, vs), strict=True):
                buffer.fill_(value)
            out.fill_(float("nan"))
            lse.fill_(float("nan"))
            graph.replay()
        else:
            out, lse = w.run(
                q,
                (k, v),
                return_lse=True,
                lse_base="ln",
                q_scale=qs,
                k_scale=ks,
                v_scale=vs,
            )
        torch.testing.assert_close(
            out.float(),
            ref.float(),
            atol=0.002 if dtype == torch.float16 else 0.015,
            rtol=0.002 if dtype == torch.float16 else 0.015,
        )
        torch.testing.assert_close(lse, stats.float(), atol=0.003, rtol=0.003)
    if graph is not None:
        graph.reset()


@pytest.mark.parametrize("first", ["fa3", "cudnn", "cudnn_grow"])
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hopper_work_boundary_preserves_captures(
    storage_mask, dtype, first, return_lse
):
    require_h100()
    layout, page, causal = storage_mask
    nq, hq, hk, d, capacity = 65, 32, 8, 256, 2176
    lengths = [2016, 2176]
    start = int(first != "fa3")
    qptr = torch.tensor([0, nq], dtype=torch.int32)
    indices = torch.arange(capacity // page, dtype=torch.int32, device="cuda")
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        torch.empty(128 << 20, dtype=torch.uint8, device="cuda"),
        layout,
        backend="auto",
        use_cuda_graph=True,
        qo_indptr_buf=qptr.cuda(),
        paged_kv_indptr_buf=torch.tensor(
            [0, capacity // page], dtype=torch.int32, device="cuda"
        ),
        paged_kv_indices_buf=indices.clone(),
        paged_kv_last_page_len_buf=torch.tensor(
            [page], dtype=torch.int32, device="cuda"
        ),
    )
    q = torch.zeros(nq, hq, d, dtype=dtype, device="cuda")
    kv = torch.zeros(capacity // page, 2, hk, page, d, dtype=q.dtype, device=q.device)
    kv = cache_layout(kv, layout)
    k, v = kv[:, 0], kv[:, 1]
    v_hnd = v if layout == "HND" else v.transpose(1, 2)
    positions = torch.arange(capacity, device=q.device).reshape(-1, page)
    out = torch.empty_like(q)
    lse = torch.empty(nq, hq, dtype=torch.float32, device=q.device)

    def plan(nk):
        num_pages = (nk + page - 1) // page
        w.plan(
            qptr,
            torch.tensor([0, num_pages], dtype=torch.int32),
            indices[:num_pages],
            torch.tensor([(nk - 1) % page + 1], dtype=torch.int32),
            hq,
            hk,
            d,
            page,
            causal=causal,
            q_data_type=q.dtype,
            seq_lens=torch.tensor([nk], dtype=torch.int32),
            max_token_per_sequence=nq,
            max_sequence_kv=nk,
        )

    def run():
        return w.run(
            q,
            (k, v),
            out=out,
            lse=lse if return_lse else None,
            return_lse=return_lse,
            lse_base="ln",
        )

    def check(nk, scale):
        count = (
            torch.arange(nk - nq + 1, nk + 1, dtype=torch.float64, device=q.device)
            if causal
            else torch.full((nq,), nk, dtype=torch.float64, device=q.device)
        )
        expected = (scale * (count - 1900).clamp_min(0) / count).float()
        torch.testing.assert_close(
            out.float(),
            expected[:, None, None].expand_as(out),
            atol=0.002,
            rtol=0.002 if dtype == torch.float16 else 0.02,
        )
        if return_lse:
            torch.testing.assert_close(
                lse, count.log().float()[:, None].expand_as(lse), atol=0.002, rtol=0.002
            )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        v_hnd.copy_((positions >= 1900)[:, None, :, None] * 8)
        if first == "cudnn_grow":
            # Both plans select cuDNN. A partial last page must not prevent
            # the later plan from using every reserved page and token.
            plan(2112)
            assert w._backend == "cudnn" and w._cudnn_paged_bounds is None
            table_ptr = w._cudnn_block_tables.data_ptr()
        plan(lengths[start])
        assert w._backend == ("cudnn" if first == "cudnn_grow" else first)
        if first == "cudnn_grow":
            assert w._cudnn_block_tables.data_ptr() == table_ptr
            assert w._cudnn_block_tables.shape == (1, capacity // page)
        for _ in range(5):
            run()
        check(lengths[start], 8)
        # Capture at the larger exact bound: retained replay is valid only
        # within its declaration, even when the table reserves more storage.
        with torch.cuda.graph(graph, stream=stream):
            run()
        for phase, nk in enumerate([lengths[1 - start], lengths[start]]):
            scale = 16 * (phase + 1)
            v_hnd.copy_((positions >= 1900)[:, None, :, None] * scale)
            plan(nk)
            assert w._backend == "fa3"
            out.fill_(float("nan"))
            lse.fill_(float("nan"))
            run()
            check(nk, scale)
            out.fill_(float("nan"))
            lse.fill_(float("nan"))
            graph.replay()
            check(nk, scale)
        stream.synchronize()
    graph.reset()


@pytest.mark.parametrize("nk", [32769, 131072])
@pytest.mark.parametrize("layout,page", [("HND", 16), ("NHD", 64)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hopper_long_keys_route_to_cudnn_and_match_fa3(dtype, layout, page, nk):
    require_long_key_target()
    torch.manual_seed(0)
    qs, ks, hq, hk, d = [1024, 129], [nk, 4096], 16, 4, 256
    pages = [(n + page - 1) // page for n in ks]
    pageptr = torch.tensor([0, *accumulate(pages)], dtype=torch.int32)
    indices = torch.randperm(sum(pages), dtype=torch.int32).cuda()
    last = torch.tensor(
        [n - (m - 1) * page for n, m in zip(ks, pages, strict=True)], dtype=torch.int32
    )
    qptr = torch.tensor([0, *accumulate(qs)], dtype=torch.int32)
    q = torch.randn(sum(qs), hq, d, dtype=dtype, device="cuda")
    kv = cache_layout(
        torch.randn(sum(pages), 2, hk, page, d, dtype=dtype, device="cuda"), layout
    )
    outs = {}
    for backend in ("auto", "fa3"):
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            torch.empty(256 << 20, dtype=torch.uint8, device="cuda"),
            layout,
            backend=backend,
        )
        w.plan(
            qptr,
            pageptr,
            indices,
            last,
            hq,
            hk,
            d,
            page,
            causal=True,
            q_data_type=dtype,
            seq_lens=torch.tensor(ks, dtype=torch.int32),
            max_token_per_sequence=max(qs),
            max_sequence_kv=nk,
        )
        assert w._backend == ("cudnn" if backend == "auto" else "fa3")
        outs[backend] = w.run(q, (kv[:, 0], kv[:, 1]))
    tol = 0.002 if dtype == torch.float16 else 0.01
    torch.testing.assert_close(outs["auto"], outs["fa3"], atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hopper_long_key_capture_survives_replan_across_32k(dtype):
    require_long_key_target()
    torch.manual_seed(0)
    layout, page, hq, hk, d = "NHD", 64, 16, 4, 256
    qs, top = [1024, 129], 65536
    capacity = (top + 4096) // page
    qptr = torch.tensor([0, *accumulate(qs)], dtype=torch.int32)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        torch.empty(256 << 20, dtype=torch.uint8, device="cuda"),
        layout,
        backend="auto",
        use_cuda_graph=True,
        qo_indptr_buf=qptr.cuda(),
        paged_kv_indptr_buf=torch.zeros(3, dtype=torch.int32, device="cuda"),
        paged_kv_indices_buf=torch.zeros(capacity, dtype=torch.int32, device="cuda"),
        paged_kv_last_page_len_buf=torch.zeros(2, dtype=torch.int32, device="cuda"),
    )
    reference = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        torch.empty(256 << 20, dtype=torch.uint8, device="cuda"), layout, backend="fa3"
    )
    q = torch.randn(sum(qs), hq, d, dtype=dtype, device="cuda")
    # Twice the reserved pages, so each replan can address a different subset.
    kv = cache_layout(
        torch.randn(2 * capacity, 2, hk, page, d, dtype=dtype, device="cuda"), layout
    )
    out = torch.empty_like(q)
    lse = torch.empty(sum(qs), hq, dtype=torch.float32, device="cuda")

    def plan(wrapper, ks, indices):
        pages = [(n + page - 1) // page for n in ks]
        wrapper.plan(
            qptr,
            torch.tensor([0, *accumulate(pages)], dtype=torch.int32),
            indices[: sum(pages)],
            torch.tensor(
                [n - (m - 1) * page for n, m in zip(ks, pages, strict=True)],
                dtype=torch.int32,
            ),
            hq,
            hk,
            d,
            page,
            causal=True,
            q_data_type=dtype,
            seq_lens=torch.tensor(ks, dtype=torch.int32),
            max_token_per_sequence=max(qs),
            max_sequence_kv=max(ks),
        )

    def run():
        return w.run(
            q, (kv[:, 0], kv[:, 1]), out=out, lse=lse, return_lse=True, lse_base="ln"
        )

    def check(ks, indices):
        plan(reference, ks, indices)
        expected, expected_lse = reference.run(
            q, (kv[:, 0], kv[:, 1]), return_lse=True, lse_base="ln"
        )
        tol = 0.002 if dtype == torch.float16 else 0.01
        torch.testing.assert_close(out, expected, atol=tol, rtol=tol)
        torch.testing.assert_close(lse, expected_lse, atol=0.002, rtol=0.002)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        indices = torch.randperm(2 * capacity, dtype=torch.int32, device="cuda")
        plan(w, [top, 4096], indices)
        assert w._backend == "cudnn"
        for _ in range(3):
            run()
        check([top, 4096], indices)
        # Hopper captures the exact declared bound; later plans stay within it.
        with torch.cuda.graph(graph, stream=stream):
            run()
        for ks in ([20000, 4096], [top, 4096]):
            indices = torch.randperm(2 * capacity, dtype=torch.int32, device="cuda")
            plan(w, ks, indices)
            assert w._backend == "cudnn"
            out.fill_(float("nan"))
            lse.fill_(float("nan"))
            graph.replay()
            check(ks, indices)
        stream.synchronize()
    graph.reset()
