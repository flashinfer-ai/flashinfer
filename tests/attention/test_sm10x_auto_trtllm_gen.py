# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""backend="auto" on SM100 / SM103: trtllm-gen behind the paged decode and prefill wrappers.

Where trtllm-gen serves a plan, auto runs it (decode), or runs cuDNN only where cuDNN beats it and
trtllm-gen otherwise (prefill). The route must produce the explicit trtllm-gen backend's bits.
"""

import math

import pytest
import torch

import flashinfer
from flashinfer.utils import get_compute_capability

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)),
    reason="the trtllm-gen auto route is SM100 / SM103 only",
)

PAGE = 64


def _pool(kv_lens, hk, d, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages = [(k + PAGE - 1) // PAGE for k in kv_lens]
    total = sum(pages)
    perm = torch.randperm(total, generator=torch.Generator().manual_seed(seed))
    indptr = torch.tensor(
        [0, *torch.tensor(pages).cumsum(0).tolist()], dtype=torch.int32
    )
    last = torch.tensor(
        [k - (p - 1) * PAGE for k, p in zip(kv_lens, pages, strict=True)],
        dtype=torch.int32,
    )
    table = torch.zeros(len(kv_lens), max(pages), dtype=torch.int32)
    for i, (s, n) in enumerate(zip(indptr[:-1].tolist(), pages, strict=True)):
        table[i, :n] = perm[s : s + n]
    kv = (torch.randn(total, 2, hk, PAGE, d, device="cuda", generator=g) * 0.5).to(
        dtype
    )
    return kv, indptr, perm.to(torch.int32).cuda(), last, table.cuda()


def _ws():
    return torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")


def _decode(
    backend,
    q,
    kv,
    indptr,
    indices,
    last,
    hq,
    hk,
    d,
    *,
    q_len=1,
    sinks=None,
    window_left=-1,
    kv_layout="HND",
    **plan_kw,
):
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), kv_layout, use_tensor_cores=True, backend=backend
    )
    w.plan(
        indptr,
        indices,
        last,
        hq,
        hk,
        d,
        PAGE,
        q_data_type=q.dtype,
        kv_data_type=kv.dtype,
        o_data_type=torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype,
        q_len_per_req=q_len,
        window_left=window_left,
        sm_scale=1 / math.sqrt(d),
        **plan_kw,
    )
    out = w.run(q, (kv[:, 0], kv[:, 1]), sinks=sinks)
    return w, out


@pytest.mark.parametrize(
    "hq,hk,d,q_len,dtype,window,sink",
    [
        (32, 8, 128, 1, torch.bfloat16, -1, False),
        (32, 8, 128, 4, torch.bfloat16, -1, False),
        (16, 2, 256, 1, torch.float16, -1, False),
        (32, 8, 128, 1, torch.float8_e4m3fn, -1, False),
        (64, 8, 64, 1, torch.bfloat16, 127, True),
        (64, 8, 64, 1, torch.float8_e4m3fn, -1, True),
    ],
)
def test_decode_auto_runs_trtllm_gen(hq, hk, d, q_len, dtype, window, sink):
    kv_lens = [3000, 70, 9000]
    kv, indptr, indices, last, _ = _pool(kv_lens, hk, d, dtype)
    q = (torch.randn(len(kv_lens) * q_len, hq, d, device="cuda") * 0.5).to(dtype)
    sinks = torch.randn(hq, device="cuda") if sink else None
    auto, out = _decode(
        "auto",
        q,
        kv,
        indptr,
        indices,
        last,
        hq,
        hk,
        d,
        q_len=q_len,
        sinks=sinks,
        window_left=window,
    )
    assert auto.resolved_backend == "trtllm-gen"
    _, ref = _decode(
        "trtllm-gen",
        q,
        kv,
        indptr,
        indices,
        last,
        hq,
        hk,
        d,
        q_len=q_len,
        sinks=sinks,
        window_left=window,
    )
    assert torch.equal(out, ref)


@pytest.mark.parametrize(
    "change",
    [
        dict(kv_layout="NHD"),
        dict(logits_soft_cap=30.0),
        dict(fixed_split_size=64),
        dict(disable_split_kv=True),
    ],
    ids=["nhd", "soft_cap", "fixed_split", "no_split"],
)
def test_decode_auto_keeps_its_route_outside_trtllm_gen(change):
    kv, indptr, indices, last, _ = _pool([4096] * 4, 8, 128, torch.bfloat16)
    change = dict(change)
    layout = change.pop("kv_layout", "HND")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), layout, use_tensor_cores=True, backend="auto"
    )
    w.plan(
        indptr, indices, last, 32, 8, 128, PAGE, q_data_type=torch.bfloat16, **change
    )
    assert w.resolved_backend != "trtllm-gen"


def test_decode_auto_under_cuda_graphs_needs_the_caller_table():
    hq, hk, d, b = 32, 8, 128, 4
    kv, indptr, indices, last, table = _pool(
        [1000, 2000, 3000, 4000], hk, d, torch.bfloat16
    )
    q = torch.randn(b, hq, d, device="cuda", dtype=torch.bfloat16)

    def graph_wrapper():
        return flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _ws(),
            "HND",
            use_cuda_graph=True,
            use_tensor_cores=True,
            backend="auto",
            paged_kv_indptr_buffer=indptr.cuda().clone(),
            paged_kv_indices_buffer=torch.empty(
                int(indptr[-1]), dtype=torch.int32, device="cuda"
            ),
            paged_kv_last_page_len_buffer=last.cuda().clone(),
        )

    w = graph_wrapper()
    w.plan(indptr, indices, last, hq, hk, d, PAGE, q_data_type=torch.bfloat16)
    assert w.resolved_backend != "trtllm-gen"

    # Captured once, then replanned with longer caches inside the same table.
    w = graph_wrapper()
    short = torch.tensor([1, 1, 1, 1], dtype=torch.int32)
    kw = dict(q_data_type=torch.bfloat16, block_tables=table)
    w.plan(
        indptr,
        indices,
        short,
        hq,
        hk,
        d,
        PAGE,
        seq_lens=torch.tensor([1, 65, 129, 193], dtype=torch.int32),
        **kw,
    )
    assert w.resolved_backend == "trtllm-gen"
    out = torch.empty_like(q)
    w.run(q, (kv[:, 0], kv[:, 1]), out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        w.run(q, (kv[:, 0], kv[:, 1]), out=out)
    w.plan(indptr, indices, last, hq, hk, d, PAGE, **kw)
    graph.replay()
    _, ref = _decode("trtllm-gen", q, kv, indptr, indices, last, hq, hk, d)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


def _prefill(
    backend,
    q,
    kv,
    qo_indptr,
    indptr,
    indices,
    last,
    table,
    kv_lens,
    hq,
    hk,
    d,
    *,
    sinks=None,
    window_left=-1,
):
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(_ws(), "HND", backend=backend)
    w.plan(
        qo_indptr,
        indptr,
        indices,
        last,
        hq,
        hk,
        d,
        PAGE,
        causal=True,
        window_left=window_left,
        sm_scale=1 / math.sqrt(d),
        q_data_type=q.dtype,
        kv_data_type=kv.dtype,
        o_data_type=torch.bfloat16,
        seq_lens=torch.tensor(kv_lens, dtype=torch.int32),
        block_tables=table,
    )
    out = torch.empty(q.shape, dtype=torch.bfloat16, device="cuda")
    w.run(q, (kv[:, 0], kv[:, 1]), out=out, sinks=sinks)
    return w, out


@pytest.mark.parametrize(
    "q_lens,kv_lens,hq,hk,d,dtype,route",
    [
        (
            [512],
            [512],
            32,
            8,
            128,
            torch.bfloat16,
            "trtllm-gen",
        ),  # a fresh short prompt
        ([2048], [2048], 16, 2, 256, torch.bfloat16, "trtllm-gen"),  # fresh D256
        ([1024, 300], [9000, 4000], 32, 8, 128, torch.float8_e4m3fn, "trtllm-gen"),
        (
            [64] * 4,
            [16384] * 4,
            32,
            8,
            128,
            torch.bfloat16,
            "cudnn",
        ),  # short chunks over a long cache
        (
            [2048] * 4,
            [2048] * 4,
            32,
            8,
            128,
            torch.bfloat16,
            "cudnn",
        ),  # a large fresh D128 prefill
    ],
)
def test_prefill_auto_routes_against_trtllm_gen(
    q_lens, kv_lens, hq, hk, d, dtype, route
):
    kv, indptr, indices, last, table = _pool(kv_lens, hk, d, dtype)
    q = (torch.randn(sum(q_lens), hq, d, device="cuda") * 0.5).to(dtype)
    qo = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    w, out = _prefill(
        "auto", q, kv, qo, indptr, indices, last, table, kv_lens, hq, hk, d
    )
    if route == "cudnn" and w._backend != "cudnn":
        pytest.skip("this cuDNN install does not serve the paged auto rule")
    assert w._backend == route
    _, ref = _prefill(
        "trtllm-gen", q, kv, qo, indptr, indices, last, table, kv_lens, hq, hk, d
    )
    if route == "trtllm-gen":
        assert torch.equal(out, ref)
    else:
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


def test_prefill_sinks_on_cudnn_and_on_an_auto_cudnn_plan():
    """Explicit cuDNN takes sinks; an auto plan that picked cuDNN where trtllm-gen also
    serves runs its sink calls on trtllm-gen, bit for bit."""
    hq, hk, d = 64, 8, 64
    q_lens, kv_lens = [128] * 2, [16384] * 2
    kv, indptr, indices, last, table = _pool(kv_lens, hk, d, torch.bfloat16)
    q = torch.randn(sum(q_lens), hq, d, device="cuda", dtype=torch.bfloat16) * 0.5
    qo = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    sinks = torch.randn(hq, device="cuda")
    args = (q, kv, qo, indptr, indices, last, table, kv_lens, hq, hk, d)
    _, ref = _prefill("trtllm-gen", *args, sinks=sinks)
    _, cudnn_out = _prefill("cudnn", *args, sinks=sinks)
    torch.testing.assert_close(cudnn_out, ref, rtol=2e-2, atol=2e-2)
    w, out = _prefill("auto", *args, sinks=sinks)
    if w._backend != "cudnn":
        pytest.skip("this cuDNN install does not serve the paged auto rule")
    assert torch.equal(out, ref)
