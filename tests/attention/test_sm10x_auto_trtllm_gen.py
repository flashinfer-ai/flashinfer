# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""backend="auto" on SM100 / SM103: trtllm-gen behind the paged decode and prefill wrappers.

Where trtllm-gen serves a plan, auto runs it (decode), or runs cuDNN only where cuDNN beats it and
trtllm-gen otherwise (prefill). The route must produce the explicit trtllm-gen backend's bits.
"""

import math
import threading

import pytest
import torch

import flashinfer
from flashinfer.cudnn import prefill as cudnn_prefill
from flashinfer.utils import get_compute_capability

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)),
    reason="the trtllm-gen auto route is SM100 / SM103 only",
)

PAGE = 64


def _skip_without_cudnn_frontend():
    try:
        import cudnn  # noqa: F401
    except ImportError:
        pytest.skip("cuDNN sinks need cudnn-frontend")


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
    _skip_without_cudnn_frontend()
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


def _short_chunks(hq):
    """A cuDNN-routed auto plan; each test passes its own hq (a group size cuDNN admits) so its graph is new."""
    hk, d, q_lens, kv_lens = 8, 128, [64] * 4, [16384] * 4
    kv, indptr, indices, last, table = _pool(kv_lens, hk, d, torch.bfloat16, seed=hq)
    q = (torch.randn(sum(q_lens), hq, d, device="cuda") * 0.5).to(torch.bfloat16)
    qo = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    return q, kv, qo, indptr, indices, last, table, kv_lens, hq, hk, d


def _gate_builds(monkeypatch, fail=False):
    gate = threading.Event()
    prepare = cudnn_prefill.prepare_cudnn_batch_prefill

    def gated(*args, **kwargs):
        gate.wait(120)
        if fail:
            raise RuntimeError("injected cuDNN build failure")
        return prepare(*args, **kwargs)

    monkeypatch.setattr(cudnn_prefill, "prepare_cudnn_batch_prefill", gated)
    return gate


def _rerun(w, q, kv):
    out = torch.empty(q.shape, dtype=torch.bfloat16, device="cuda")
    w.run(q, (kv[:, 0], kv[:, 1]), out=out)
    return out


def test_auto_cudnn_plan_runs_trtllm_gen_while_its_graph_builds(monkeypatch):
    args = _short_chunks(16)
    gate = _gate_builds(monkeypatch)
    _, ref = _prefill("trtllm-gen", *args)
    w, out = _prefill("auto", *args)
    if w._backend != "cudnn":
        gate.set()
        pytest.skip("this cuDNN install does not serve the paged auto rule")
    assert torch.equal(out, ref)
    assert w._cudnn_prepared is None
    gate.set()
    # The build runs on a fresh worker thread (no CUDA context bound before).
    assert cudnn_prefill.wait_for_cudnn_prefill_builds(timeout=300)
    out = _rerun(w, args[0], args[1])
    assert w._cudnn_prepared is not None
    _, cudnn_out = _prefill("cudnn", *args)
    assert torch.equal(out, cudnn_out)


def test_a_failed_background_build_leaves_auto_on_trtllm_gen(monkeypatch):
    args = _short_chunks(64)
    _gate_builds(monkeypatch, fail=True).set()
    _, ref = _prefill("trtllm-gen", *args)
    w, out = _prefill("auto", *args)
    if w._backend != "cudnn":
        pytest.skip("this cuDNN install does not serve the paged auto rule")
    assert cudnn_prefill.wait_for_cudnn_prefill_builds(timeout=300)
    assert torch.equal(out, ref)
    assert torch.equal(_rerun(w, args[0], args[1]), ref)
    assert w._cudnn_prepared is None


def test_auto_builds_on_the_first_run_with_background_builds_off(monkeypatch):
    monkeypatch.setenv("FLASHINFER_CUDNN_BACKGROUND_BUILD", "0")
    w, _ = _prefill("auto", *_short_chunks(8))
    if w._backend != "cudnn":
        pytest.skip("this cuDNN install does not serve the paged auto rule")
    assert w._cudnn_prepared is not None


def test_prefill_auto_with_independent_query_lengths_keeps_cudnn():
    """trtllm-gen reads query lengths from qo_indptr; seq_lens_q shorter than the
    physical rows must not narrow auto onto it."""
    hq, hk, d, kv_lens = 32, 8, 128, [4096, 4096]
    kv, indptr, indices, last, table = _pool(kv_lens, hk, d, torch.bfloat16)
    q = torch.randn(128, hq, d, device="cuda", dtype=torch.bfloat16) * 0.5
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(_ws(), "HND", backend="auto")
    w.plan(
        torch.tensor([0, 64, 128], dtype=torch.int32),
        indptr,
        indices,
        last,
        hq,
        hk,
        d,
        PAGE,
        causal=True,
        q_data_type=torch.bfloat16,
        seq_lens=torch.tensor(kv_lens, dtype=torch.int32),
        seq_lens_q=torch.tensor([32, 16], dtype=torch.int32),
        block_tables=table,
    )
    assert w._backend != "trtllm-gen"
    w.run(q, (kv[:, 0], kv[:, 1]))


def test_ragged_mla_auto_with_logical_kv_lengths_skips_trtllm_gen():
    """Logical KV lengths shorter than the physical offsets stay off trtllm-gen, which
    would attend over the padding."""
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(_ws(), "NHD", backend="auto")
    w.plan(
        torch.tensor([0, 32], dtype=torch.int32),
        torch.tensor([0, 64], dtype=torch.int32),
        16,
        16,
        192,
        head_dim_vo=128,
        causal=False,
        q_data_type=torch.bfloat16,
        seq_lens=torch.tensor([32], dtype=torch.int32, device="cuda"),
    )
    assert w._backend != "trtllm-gen"


@pytest.mark.parametrize("causal", [True, False])
def test_ragged_mla_prefill_auto_runs_trtllm_gen(causal):
    """DeepSeek MLA prefill (192 / 128): auto equals the direct trtllm-gen call, O and
    LSE (base 2, like every wrapper backend)."""
    hq, q_lens, kv_lens = 16, [700, 1300], [700, 2600] if causal else [900, 2600]
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(
        sum(q_lens), hq, 192, device="cuda", generator=g, dtype=torch.bfloat16
    )
    k = torch.randn(
        sum(kv_lens), hq, 192, device="cuda", generator=g, dtype=torch.bfloat16
    )
    v = torch.randn(
        sum(kv_lens), hq, 128, device="cuda", generator=g, dtype=torch.bfloat16
    )
    qo = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    kvo = torch.tensor(
        [0, *torch.tensor(kv_lens).cumsum(0).tolist()], dtype=torch.int32
    )
    scale = 192**-0.5
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(_ws(), "NHD", backend="auto")
    w.plan(
        qo,
        kvo,
        hq,
        hq,
        192,
        head_dim_vo=128,
        causal=causal,
        sm_scale=scale,
        q_data_type=torch.bfloat16,
    )
    assert w._backend == "trtllm-gen"
    out, lse = w.run(q, k, v, return_lse=True)
    ref, ref_lse = flashinfer.prefill.trtllm_ragged_attention_deepseek(
        query=q,
        key=k,
        value=v,
        workspace_buffer=_ws(),
        seq_lens=torch.tensor(kv_lens, dtype=torch.int32, device="cuda"),
        max_q_len=max(q_lens),
        max_kv_len=max(kv_lens),
        bmm1_scale=scale,
        bmm2_scale=1.0,
        o_sf_scale=1.0,
        batch_size=len(q_lens),
        window_left=-1,
        cum_seq_lens_q=qo.cuda(),
        cum_seq_lens_kv=kvo.cuda(),
        enable_pdl=False,
        is_causal=causal,
        return_lse=True,
    )
    assert torch.equal(out, ref)
    assert torch.equal(lse, ref_lse)
    fa2 = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(_ws(), "NHD", backend="fa2")
    fa2.plan(
        qo,
        kvo,
        hq,
        hq,
        192,
        head_dim_vo=128,
        causal=causal,
        sm_scale=scale,
        q_data_type=torch.bfloat16,
    )
    out2, lse2 = fa2.run(q, k, v, return_lse=True)
    torch.testing.assert_close(out, out2, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(lse, lse2, rtol=1e-3, atol=1e-2)


def test_decode_fast_plan_refreshes_the_trtllm_gen_lengths():
    hq, hk, d = 32, 8, 128
    kv, indptr, indices, last, _ = _pool([128], hk, d, torch.bfloat16)
    q = torch.randn(1, hq, d, device="cuda", dtype=torch.bfloat16)
    w, _ = _decode(
        "auto", q, kv, indptr, indices, torch.tensor([1], dtype=torch.int32), hq, hk, d
    )
    assert w.resolved_backend == "trtllm-gen"
    flashinfer.decode.fast_decode_plan(
        w,
        indptr,
        indices,
        last,
        hq,
        hk,
        d,
        PAGE,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        sm_scale=1 / math.sqrt(d),
    )
    out = w.run(q, (kv[:, 0], kv[:, 1]))
    _, ref = _decode("trtllm-gen", q, kv, indptr, indices, last, hq, hk, d)
    assert torch.equal(out, ref)


def test_prefill_cudnn_sinks_with_head_major_lse():
    _skip_without_cudnn_frontend()
    hq, hk, d = 64, 8, 64
    q_lens, kv_lens = [128] * 2, [4096] * 2
    kv, indptr, indices, last, table = _pool(kv_lens, hk, d, torch.bfloat16)
    q = torch.randn(sum(q_lens), hq, d, device="cuda", dtype=torch.bfloat16) * 0.5
    qo = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    sinks = torch.randn(hq, device="cuda")
    w, _ = _prefill(
        "cudnn", q, kv, qo, indptr, indices, last, table, kv_lens, hq, hk, d
    )
    out_nh, lse_nh = w.run(q, (kv[:, 0], kv[:, 1]), sinks=sinks, return_lse=True)
    out_hn, lse_hn = w.run(
        q, (kv[:, 0], kv[:, 1]), sinks=sinks, return_lse=True, lse_layout="HN"
    )
    assert torch.equal(out_hn, out_nh)
    assert lse_hn.shape == (hq, sum(q_lens))
    torch.testing.assert_close(lse_hn, lse_nh.transpose(0, 1))


def _mla_ragged(causal, hq=16, q_lens=(700, 1300), kv_lens=(700, 2600)):
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(
        sum(q_lens), hq, 192, device="cuda", generator=g, dtype=torch.bfloat16
    )
    k = torch.randn(
        sum(kv_lens), hq, 192, device="cuda", generator=g, dtype=torch.bfloat16
    )
    v = torch.randn(
        sum(kv_lens), hq, 128, device="cuda", generator=g, dtype=torch.bfloat16
    )
    qo = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    kvo = torch.tensor(
        [0, *torch.tensor(kv_lens).cumsum(0).tolist()], dtype=torch.int32
    )

    def wrapper(backend):
        w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            _ws(), "NHD", backend=backend
        )
        w.plan(
            qo,
            kvo,
            hq,
            hq,
            192,
            head_dim_vo=128,
            causal=causal,
            sm_scale=192**-0.5,
            q_data_type=torch.bfloat16,
        )
        return w

    return q, k, v, wrapper


def test_ragged_mla_auto_takes_strided_queries_and_outputs():
    q, k, v, wrapper = _mla_ragged(True)
    w = wrapper("auto")
    assert w._backend == "trtllm-gen"
    ref = w.run(q, k, v)
    backing = torch.zeros(q.shape[0], 2, *q.shape[1:], device="cuda", dtype=q.dtype)
    backing[:, 0] = q
    out_backing = torch.zeros(
        ref.shape[0], 2, *ref.shape[1:], device="cuda", dtype=ref.dtype
    )
    w.run(backing[:, 0], k, v, out=out_backing[:, 0])
    assert torch.equal(out_backing[:, 0], ref)
    assert not out_backing[:, 1].any()


def test_ragged_mla_auto_forward_honors_the_mask_override():
    q, k, v, wrapper = _mla_ragged(True, kv_lens=(900, 2600))
    w = wrapper("auto")
    assert w._backend == "trtllm-gen"
    out = w.forward(q, k, v, causal=False)
    ref = wrapper("fa2").forward(q, k, v, causal=False)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    with pytest.raises(ValueError, match="sliding window"):
        w.forward(q, k, v, causal=True, window_left=128)


def _strided_v(kv):
    """K contiguous, V a view whose token stride is twice K's."""
    k = kv[:, 0].contiguous()
    backing = torch.zeros(
        *kv.shape[:1],
        kv.shape[2],
        2 * PAGE,
        kv.shape[-1],
        device="cuda",
        dtype=kv.dtype,
    )
    backing[:, :, ::2] = kv[:, 1]
    return k, backing[:, :, ::2]


def test_decode_auto_trtllm_gen_reads_v_with_its_own_strides():
    hq, hk, d = 32, 8, 128
    kv, indptr, indices, last, _ = _pool([700, 3000], hk, d, torch.bfloat16)
    q = torch.randn(2, hq, d, device="cuda", dtype=torch.bfloat16)
    k, v = _strided_v(kv)
    w, _ = _decode("auto", q, kv, indptr, indices, last, hq, hk, d)
    assert w.resolved_backend == "trtllm-gen"
    out = w.run(q, (k, v))
    ref = w.run(q, (kv[:, 0], kv[:, 1]))
    assert torch.equal(out, ref)


def test_prefill_auto_trtllm_gen_reads_v_with_its_own_strides():
    hq, hk, d, q_lens, kv_lens = 32, 8, 128, [512], [512]
    kv, indptr, indices, last, table = _pool(kv_lens, hk, d, torch.bfloat16)
    q = torch.randn(sum(q_lens), hq, d, device="cuda", dtype=torch.bfloat16) * 0.5
    qo = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    w, ref = _prefill(
        "auto", q, kv, qo, indptr, indices, last, table, kv_lens, hq, hk, d
    )
    assert w._backend == "trtllm-gen"
    k, v = _strided_v(kv)
    out = torch.empty_like(ref)
    w.run(q, (k, v), out=out)
    assert torch.equal(out, ref)


def test_prefill_trtllm_gen_lse_uses_the_float_workspace():
    """The LSE staging lands in the float workspace that workspace_size describes."""
    hq, hk, d = 64, 8, 64
    q_lens, kv_lens = [1024] * 32, [2048] * 32
    kv, indptr, indices, last, table = _pool(kv_lens, hk, d, torch.bfloat16)
    q = torch.randn(sum(q_lens), hq, d, device="cuda", dtype=torch.bfloat16) * 0.5
    qo = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    w, out = _prefill(
        "trtllm-gen", q, kv, qo, indptr, indices, last, table, kv_lens, hq, hk, d
    )
    out2, lse = w.run(q, (kv[:, 0], kv[:, 1]), return_lse=True)
    torch.cuda.synchronize()
    assert torch.equal(out2, out)
    assert torch.isfinite(lse).all()


def _strided_table(table):
    wide = torch.zeros(
        table.shape[0], 2 * table.shape[1], dtype=table.dtype, device="cuda"
    )
    wide[:, ::2] = table
    wide[:, 1::2] = 0
    return wide[:, ::2]


def test_decode_auto_trtllm_gen_with_a_strided_block_table():
    hq, hk, d = 32, 8, 128
    kv, indptr, indices, last, table = _pool([64, 64], hk, d, torch.bfloat16)
    q = torch.randn(2, hq, d, device="cuda", dtype=torch.bfloat16)
    _, ref = _decode(
        "auto", q, kv, indptr, indices, last, hq, hk, d, block_tables=table
    )
    strided = torch.stack([table[:, 0], torch.zeros_like(table[:, 0])], 1)[:, :1]
    assert not strided.is_contiguous()
    w, out = _decode(
        "auto", q, kv, indptr, indices, last, hq, hk, d, block_tables=strided
    )
    assert w.resolved_backend == "trtllm-gen"
    assert torch.equal(out, ref)


def test_decode_auto_graph_declines_trtllm_gen_for_a_strided_table():
    hq, hk, d = 32, 8, 128
    kv, indptr, indices, last, table = _pool([1000, 2000], hk, d, torch.bfloat16)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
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
    w.plan(
        indptr,
        indices,
        last,
        hq,
        hk,
        d,
        PAGE,
        q_data_type=torch.bfloat16,
        block_tables=_strided_table(table),
    )
    assert w.resolved_backend != "trtllm-gen"


def test_prefill_auto_trtllm_gen_with_a_strided_block_table():
    hq, hk, d, q_lens, kv_lens = 32, 8, 128, [512, 300], [512, 300]
    kv, indptr, indices, last, table = _pool(kv_lens, hk, d, torch.bfloat16)
    q = torch.randn(sum(q_lens), hq, d, device="cuda", dtype=torch.bfloat16) * 0.5
    qo = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    args = (q, kv, qo, indptr, indices, last)
    _, ref = _prefill("auto", *args, table, kv_lens, hq, hk, d)
    w, out = _prefill("auto", *args, _strided_table(table), kv_lens, hq, hk, d)
    assert w._backend == "trtllm-gen"
    assert torch.equal(out, ref)


def test_decode_auto_graph_replan_keeps_the_captured_counter():
    hq, hk, d = 32, 8, 128
    kv, indptr, indices, last, table = _pool([1000, 2000], hk, d, torch.bfloat16)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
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
    kw = dict(q_data_type=torch.bfloat16, block_tables=table)
    w.plan(indptr, indices, last, hq, hk, d, PAGE, **kw)
    assert w.resolved_backend == "trtllm-gen"
    counter = w._trtllm_gen_multi_ctas_kv_counter_buffer.data_ptr()
    w.plan(
        indptr, indices, torch.tensor([1, 1], dtype=torch.int32), hq, hk, d, PAGE, **kw
    )
    assert w._trtllm_gen_multi_ctas_kv_counter_buffer.data_ptr() == counter


def test_ragged_mla_auto_with_an_empty_row_skips_trtllm_gen():
    q, k, v, _ = _mla_ragged(True)
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(_ws(), "NHD", backend="auto")
    w.plan(
        torch.tensor([0, 0, 64], dtype=torch.int32),
        torch.tensor([0, 0, 64], dtype=torch.int32),
        16,
        16,
        192,
        head_dim_vo=128,
        causal=True,
        q_data_type=torch.bfloat16,
    )
    assert w._backend != "trtllm-gen"


def test_ragged_mla_auto_rejects_sinks_set_after_plan():
    q, k, v, wrapper = _mla_ragged(True)
    w = wrapper("auto")
    assert w._backend == "trtllm-gen"
    w._sinks = torch.zeros(16, dtype=torch.float32, device="cuda")
    with pytest.raises(NotImplementedError, match="sinks"):
        w.run(q, k, v)


def test_paged_auto_workspace_size_does_not_size_fa2_for_trtllm_gen():
    hq, hk, d = 32, 8, 128
    kv, indptr, indices, last, table = _pool([512], hk, d, torch.bfloat16)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(_ws(), "HND", backend="auto")
    args = (
        torch.tensor([0, 512], dtype=torch.int32),
        indptr,
        indices,
        last,
        hq,
        hk,
        d,
        PAGE,
    )
    with pytest.raises(NotImplementedError, match="workspace_size"):
        w.workspace_size(*args, causal=True, q_data_type=torch.bfloat16)
    w.plan(*args, causal=True, q_data_type=torch.bfloat16)
    assert w._backend == "trtllm-gen"


def test_decode_fast_replan_restages_a_strided_block_table():
    hq, hk, d = 32, 8, 128
    kv, indptr, indices, last, table = _pool([64, 64], hk, d, torch.bfloat16)
    q = torch.randn(2, hq, d, device="cuda", dtype=torch.bfloat16)
    wide = torch.zeros(2, 2, dtype=torch.int32, device="cuda")
    wide[:, 0] = table[:, 0]
    strided = wide[:, :1]
    w, _ = _decode(
        "auto", q, kv, indptr, indices, last, hq, hk, d, block_tables=strided
    )
    assert w.resolved_backend == "trtllm-gen"
    wide[:, 0] = table[:, 0].flip(0)
    swapped = indices.flip(0).contiguous()
    flashinfer.decode.fast_decode_plan(
        w,
        indptr,
        swapped,
        last,
        hq,
        hk,
        d,
        PAGE,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        sm_scale=1 / math.sqrt(d),
    )
    out = w.run(q, (kv[:, 0], kv[:, 1]))
    _, ref = _decode(
        "trtllm-gen",
        q,
        kv,
        indptr,
        swapped,
        last,
        hq,
        hk,
        d,
        block_tables=table.flip(0).contiguous(),
    )
    assert torch.equal(out, ref)


@pytest.mark.parametrize("change", ["q_bounds", "kv_lens"])
def test_prefill_graph_replan_refusal_leaves_the_captured_plan(change):
    hq, hk, d, q_lens, kv_lens = 32, 8, 128, [64, 64], [1024, 1024]
    kv, indptr, indices, last, table = _pool(kv_lens, hk, d, torch.bfloat16)
    q = torch.randn(sum(q_lens), hq, d, device="cuda", dtype=torch.bfloat16) * 0.5
    qo = torch.tensor([0, 64, 128], dtype=torch.int32)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(),
        "HND",
        use_cuda_graph=True,
        qo_indptr_buf=torch.empty(3, dtype=torch.int32, device="cuda"),
        paged_kv_indptr_buf=torch.empty(3, dtype=torch.int32, device="cuda"),
        paged_kv_indices_buf=torch.empty(
            int(indptr[-1]), dtype=torch.int32, device="cuda"
        ),
        paged_kv_last_page_len_buf=torch.empty(2, dtype=torch.int32, device="cuda"),
        backend="trtllm-gen",
    )
    kw = dict(
        causal=True,
        q_data_type=torch.bfloat16,
        seq_lens=torch.tensor(kv_lens, dtype=torch.int32),
    )
    w.plan(qo, indptr, indices, last, hq, hk, d, PAGE, block_tables=table, **kw)
    out = torch.empty_like(q)
    w.run(q, (kv[:, 0], kv[:, 1]), out=out)
    ref = out.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        w.run(q, (kv[:, 0], kv[:, 1]), out=out)
    new_kw = dict(kw)
    new_qo = qo
    if change == "q_bounds":
        new_qo = torch.tensor([0, 32, 128], dtype=torch.int32)
    else:
        new_kw["seq_lens"] = torch.tensor([512, 1024], dtype=torch.int32)
    with pytest.raises(ValueError, match="contiguous"):
        w.plan(
            new_qo,
            indptr,
            indices,
            last,
            hq,
            hk,
            d,
            PAGE,
            block_tables=_strided_table(table),
            **new_kw,
        )
    out.zero_()
    graph.replay()
    assert torch.equal(out, ref)


def test_decode_auto_trtllm_gen_writes_a_strided_out_and_reads_expanded_sinks():
    hq, hk, d = 64, 8, 64
    kv, indptr, indices, last, _ = _pool([700, 3000], hk, d, torch.bfloat16)
    q = torch.randn(2, hq, d, device="cuda", dtype=torch.bfloat16)
    sinks = torch.full((hq,), 0.5, device="cuda")
    w, ref = _decode("auto", q, kv, indptr, indices, last, hq, hk, d, sinks=sinks)
    assert w.resolved_backend == "trtllm-gen"
    backing = torch.zeros(2, 2, hq, d, device="cuda", dtype=torch.bfloat16)
    w.run(
        q,
        (kv[:, 0], kv[:, 1]),
        out=backing[:, 0],
        sinks=torch.tensor([0.5], device="cuda").expand(hq),
    )
    assert torch.equal(backing[:, 0], ref)
    assert not backing[:, 1].any()


def test_prefill_auto_trtllm_gen_writes_a_strided_out():
    hq, hk, d, q_lens, kv_lens = 32, 8, 128, [512, 300], [512, 300]
    kv, indptr, indices, last, table = _pool(kv_lens, hk, d, torch.bfloat16)
    q = torch.randn(sum(q_lens), hq, d, device="cuda", dtype=torch.bfloat16) * 0.5
    qo = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    w, ref = _prefill(
        "auto", q, kv, qo, indptr, indices, last, table, kv_lens, hq, hk, d
    )
    assert w._backend == "trtllm-gen"
    backing = torch.zeros(q.shape[0], 2, hq, d, device="cuda", dtype=torch.bfloat16)
    w.run(q, (kv[:, 0], kv[:, 1]), out=backing[:, 0])
    assert torch.equal(backing[:, 0], ref)
    assert not backing[:, 1].any()


def test_prefill_auto_cudnn_sink_fallback_reads_v_with_its_own_strides():
    hq, hk, d = 64, 8, 64
    q_lens, kv_lens = [128], [16384]
    kv, indptr, indices, last, table = _pool(kv_lens, hk, d, torch.bfloat16)
    q = torch.randn(sum(q_lens), hq, d, device="cuda", dtype=torch.bfloat16) * 0.5
    qo = torch.tensor([0, 128], dtype=torch.int32)
    sinks = torch.randn(hq, device="cuda")
    w, ref = _prefill(
        "auto",
        q,
        kv,
        qo,
        indptr,
        indices,
        last,
        table,
        kv_lens,
        hq,
        hk,
        d,
        sinks=sinks,
    )
    if w._backend != "cudnn":
        pytest.skip("this cuDNN install does not serve the paged auto rule")
    k, v = _strided_v(kv)
    out = torch.empty_like(ref)
    w.run(q, (k, v), out=out, sinks=sinks)
    assert torch.equal(out, ref)


@pytest.mark.parametrize("strided_out", [False, True])
def test_prefill_auto_cudnn_plan_on_trtllm_gen_without_sinks(strided_out):
    """The trtllm-gen launch of an auto cuDNN plan also runs sink-less calls."""
    hq, hk, d = 64, 8, 64
    q_lens, kv_lens = [128] * 2, [16384] * 2
    kv, indptr, indices, last, table = _pool(kv_lens, hk, d, torch.bfloat16)
    q = torch.randn(sum(q_lens), hq, d, device="cuda", dtype=torch.bfloat16) * 0.5
    qo = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32)
    args = (q, kv, qo, indptr, indices, last, table, kv_lens, hq, hk, d)
    _, ref = _prefill("trtllm-gen", *args)
    w, _ = _prefill("auto", *args)
    if w._backend != "cudnn":
        pytest.skip("this cuDNN install does not serve the paged auto rule")
    out = None
    if strided_out:
        out = torch.zeros(ref.shape[0], hq, 2 * d, device="cuda", dtype=ref.dtype)[
            ..., :d
        ]
    got = w._run_cudnn_plan_on_trtllm_gen(
        q, kv[:, 0], kv[:, 1], out, None, 1.0 / math.sqrt(d), -1, False
    )
    assert torch.equal(got, ref)
    if strided_out:
        assert got is out


def test_decode_workspace_size_resolves_this_request_after_a_trtllm_gen_plan():
    hq, hk, d = 32, 8, 128
    kv, indptr, indices, last, _ = _pool([700, 3000], hk, d, torch.bfloat16)
    q = torch.randn(2, hq, d, device="cuda", dtype=torch.bfloat16)
    w, _ = _decode("auto", q, kv, indptr, indices, last, hq, hk, d)
    assert w.resolved_backend == "trtllm-gen"
    sizes = w.workspace_size(
        indptr,
        indices,
        last,
        hq,
        hk,
        d,
        PAGE,
        q_data_type=torch.bfloat16,
        fixed_split_size=64,
    )
    assert all(n >= 0 for n in sizes)


def test_decode_workspace_size_matches_plan_for_a_sliced_block_table():
    hq, hk, d = 32, 8, 256
    kv_lens = [1024] * 8
    kv, indptr, indices, last, table = _pool(kv_lens, hk, d, torch.bfloat16)
    wide = torch.zeros(8, 32, dtype=torch.int32, device="cuda")
    wide[:, : table.shape[1]] = table
    sliced = wide[:, :16]
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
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
    args = (indptr, indices, last, hq, hk, d, PAGE)
    kw = dict(q_data_type=torch.bfloat16, block_tables=sliced)
    w.plan(*args, **kw)
    if w.resolved_backend in ("fa2", "fa3"):
        assert all(n >= 0 for n in w.workspace_size(*args, **kw))
    else:
        with pytest.raises(NotImplementedError):
            w.workspace_size(*args, **kw)


def test_prefill_auto_window_replan_after_a_trtllm_gen_plan():
    hq, hk, d, kv_lens = 32, 8, 128, [1024]
    kv, indptr, indices, last, table = _pool(kv_lens, hk, d, torch.bfloat16)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(_ws(), "HND", backend="auto")
    qo = torch.tensor([0, 64], dtype=torch.int32)
    args = (qo, indptr, indices, last, hq, hk, d, PAGE)
    w.plan(*args, causal=True, q_data_type=torch.bfloat16)
    assert w._backend == "trtllm-gen"
    w.plan(*args, causal=False, window_left=127, q_data_type=torch.bfloat16)
    assert w._backend != "trtllm-gen"


def test_decode_auto_negative_soft_cap_keeps_its_route():
    hq, hk, d = 32, 8, 128
    kv, indptr, indices, last, _ = _pool([700, 3000], hk, d, torch.bfloat16)
    q = torch.randn(2, hq, d, device="cuda", dtype=torch.bfloat16)
    w, out = _decode(
        "auto", q, kv, indptr, indices, last, hq, hk, d, logits_soft_cap=-1.0
    )
    assert w.resolved_backend != "trtllm-gen"
    assert torch.isfinite(out).all()
