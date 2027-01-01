# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Public D64/D128/D256 paged-auto admission and captured execution on B200 / B300 / Rubin."""

import pytest
import torch
from flashinfer.cudnn import prefill as cudnn_prefill
import flashinfer


@pytest.fixture(autouse=True)
def _without_the_trtllm_gen_auto_route(monkeypatch):
    """These tests pin auto's cuDNN-versus-fa2 paged-prefill rule. On SM100 /
    SM103, auto runs trtllm-gen where it serves the plan and cuDNN does not beat
    it; that route is covered in test_sm10x_auto_trtllm_gen.py."""
    monkeypatch.setattr(
        flashinfer.prefill, "_blackwell_paged_auto_trtllm_gen", lambda *a, **kw: False
    )


# name, dim, paired Q/KV lengths, Hq/Hkv, layout, page, metadata location, causal admission.
# Both sides of each guard of the Blackwell paged-auto rule: the 2 Mi causal-work
# floor; short-query batches (every request <= 128 tokens) with a group that is
# not a power of two, with more than 64 requests, below 16 tokens (D256: 32; D128
# past 16 requests: more than 64), over caches shorter than 4K
# (2K at a group of 8 and D >= 128), or on NHD over caches longer than 32K; and
# device-only lengths (declared bound).
_CASES = [
    ("d128_short_batch64", 128, [128] * 64, [4224] * 64, 32, 8, "HND", 16, "cpu", True),
    (
        "d128_short_batch65",
        128,
        [128] * 65,
        [4224] * 65,
        32,
        8,
        "HND",
        16,
        "cpu",
        False,
    ),
    ("d128_short_fresh", 128, [128] * 32, [128] * 32, 32, 8, "HND", 16, "cpu", False),
    ("d128_g8_short_cache", 128, [32] * 16, [2080] * 16, 32, 4, "HND", 16, "cpu", True),
    (
        "d128_g4_short_cache",
        128,
        [32] * 16,
        [2080] * 16,
        32,
        8,
        "HND",
        16,
        "cpu",
        False,
    ),
    ("d128_work_floor", 128, [256], [1152], 8, 1, "HND", 16, "cpu", True),
    ("d128_work_below", 128, [256], [1151], 8, 1, "HND", 16, "cpu", False),
    ("d128_short_hnd", 128, [64] * 4, [8192] * 4, 32, 8, "HND", 16, "cpu", True),
    ("d128_short_nhd", 128, [64] * 4, [8192] * 4, 32, 8, "NHD", 16, "cpu", True),
    (
        "d128_short_nhd_long_cache",
        128,
        [64] * 4,
        [32769] * 4,
        32,
        8,
        "NHD",
        16,
        "cpu",
        False,
    ),
    ("d128_long_nhd", 128, [256] * 2, [8192] * 2, 32, 8, "NHD", 64, "cpu", True),
    ("d128_short_group5", 128, [64] * 4, [8192] * 4, 40, 8, "HND", 16, "cpu", False),
    ("d128_short_decode", 128, [8] * 4, [8192] * 4, 32, 8, "HND", 16, "cpu", False),
    (
        "d128_short_wide_batch",
        128,
        [64] * 32,
        [8192] * 32,
        32,
        8,
        "HND",
        16,
        "cpu",
        False,
    ),
    ("d256_short_q16", 256, [16] * 4, [8192] * 4, 32, 8, "HND", 16, "cpu", False),
    ("d128_long_group5", 128, [512], [8192], 40, 8, "HND", 32, "cpu", True),
    (
        "d128_mixed",
        128,
        [16, 700, 48],
        [9016, 30700, 2048],
        32,
        8,
        "HND",
        16,
        "cpu",
        True,
    ),
    ("d128_square", 128, [1024] * 2, [1024] * 2, 8, 1, "HND", 16, "cpu", True),
    ("d128_device_lengths", 128, [128], [131072], 8, 1, "HND", 16, "cuda", True),
    ("d64_short", 64, [128] * 2, [32768] * 2, 32, 8, "HND", 16, "cpu", True),
    (
        "d64_short_nhd_long_cache",
        64,
        [128] * 2,
        [32769] * 2,
        32,
        8,
        "NHD",
        16,
        "cpu",
        False,
    ),
    ("d256_short_long_cache", 256, [64], [65536], 32, 2, "HND", 16, "cpu", True),
    ("d64_long_nhd", 64, [1024], [9216], 32, 8, "NHD", 16, "cpu", True),
    ("d256_long", 256, [512], [8704], 16, 8, "HND", 64, "cpu", True),
    ("d256_long_nhd", 256, [256] * 2, [16384] * 2, 32, 2, "NHD", 16, "cpu", True),
    ("d256_mha", 256, [512], [8192], 8, 8, "HND", 16, "cpu", True),
]


@pytest.mark.parametrize("case", _CASES, ids=[case[0] for case in _CASES])
@pytest.mark.parametrize("causal", [True, False])
def test_paged_auto_boundary_replay(case, causal):
    """Exercise both sides of real admission rules, then replay changed Q/K/V."""
    from flashinfer.prefill import _cudnn_supports_paged_auto_head_dim

    name, dim, qs, ks, hq, hk, layout, page, metadata_device, admitted = case
    if (
        not cudnn_prefill.CUDNN_AVAILABLE
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
        or not _cudnn_supports_paged_auto_head_dim(dim)
    ):
        pytest.skip("requires SM100/SM103/SM107 and the cuDNN paged-auto runtime")
    # Rubin keeps short-query batches (every request <= 128 tokens) on FA2.
    if torch.cuda.get_device_capability() == (10, 7) and max(qs) <= 128:
        admitted = False
    torch.manual_seed(1781)
    dtype = torch.bfloat16
    qptr = torch.tensor(
        [0] + list(torch.tensor(qs).cumsum(0).tolist()), dtype=torch.int32
    )
    pages = [(n + page - 1) // page for n in ks]
    pptr = torch.tensor(
        [0] + list(torch.tensor(pages).cumsum(0).tolist()), dtype=torch.int32
    )
    indices = torch.randperm(sum(pages), device="cuda", dtype=torch.int32)
    last = torch.tensor([(n - 1) % page + 1 for n in ks], dtype=torch.int32)
    lengths = torch.tensor(ks, dtype=torch.int32, device=metadata_device)
    packed = torch.randn(sum(qs), 3, hq, dim, device="cuda", dtype=dtype)
    q = packed[:, 0]
    shape = (hk, page) if layout == "HND" else (page, hk)
    kv = torch.randn(sum(pages), 2, *shape, dim, device="cuda", dtype=dtype)
    ws = torch.empty(128 << 20, dtype=torch.uint8, device="cuda")
    auto = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, layout, backend="auto")
    kwargs = dict(
        causal=causal,
        q_data_type=dtype,
        kv_data_type=dtype,
        seq_lens=lengths,
        max_token_per_sequence=max(qs),
        max_sequence_kv=max(ks),
    )
    args = (qptr, pptr, indices, last, hq, hk, dim, page)
    auto.plan(*args, **kwargs)
    assert auto._backend == ("cudnn" if admitted and causal else "fa2"), (
        name,
        auto._backend,
    )
    ws_ref = torch.empty_like(ws)
    native = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws_ref, layout, backend="fa2"
    )
    native.plan(*args, **kwargs)
    out = torch.empty_like(q)
    lse = torch.empty(sum(qs), hq, device="cuda", dtype=torch.float32)

    def run():
        return auto.run(q, kv, out=out, lse=lse, return_lse=True, lse_base="ln")

    def check():
        ref, stats = native.run(q, kv, return_lse=True, lse_base="ln")
        torch.testing.assert_close(out, ref, atol=0.02, rtol=0.02)
        torch.testing.assert_close(lse, stats, atol=0.002, rtol=0.002)
        # A separate FP64 oracle checks tile boundaries and both ends of every
        # request, without materializing a quadratic matrix at 16K square.
        for b, (nq, nk) in enumerate(zip(qs, ks, strict=True)):
            chosen = sorted(
                {
                    0,
                    nq - 1,
                    nq // 2,
                    min(63, nq - 1),
                    min(127, nq - 1),
                    min(128, nq - 1),
                }
            )
            rows = torch.tensor(chosen, device="cuda")
            ids = indices[int(pptr[b]) : int(pptr[b + 1])].long()
            k, v = kv[ids, 0], kv[ids, 1]
            if layout == "HND":
                k, v = k.transpose(1, 2), v.transpose(1, 2)
            k = k.reshape(-1, hk, dim)[:nk].double()
            v = v.reshape(-1, hk, dim)[:nk].double()
            for h in range(hq):
                scores = (
                    q[int(qptr[b]) + rows, h].double()
                    @ k[:, h // (hq // hk)].T
                    * dim**-0.5
                )
                if causal:
                    scores.masked_fill_(
                        torch.arange(nk, device="cuda")[None, :]
                        > rows[:, None] + nk - nq,
                        -torch.inf,
                    )
                value = scores.softmax(-1) @ v[:, h // (hq // hk)]
                torch.testing.assert_close(
                    out[int(qptr[b]) + rows, h].float(),
                    value.float(),
                    atol=0.02,
                    rtol=0.02,
                )
                torch.testing.assert_close(
                    lse[int(qptr[b]) + rows, h],
                    scores.logsumexp(-1).float(),
                    atol=0.002,
                    rtol=0.002,
                )

    run()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    q.mul_(0.75)
    kv.mul_(0.5)
    out.fill_(torch.nan)
    lse.fill_(torch.nan)
    graph.replay()
    check()


def _graph_wrapper(batch, index_capacity, page=16, **kwargs):
    ws = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws,
        "HND",
        backend="auto",
        use_cuda_graph=True,
        **kwargs,
        qo_indptr_buf=torch.zeros(batch + 1, dtype=torch.int32, device="cuda"),
        paged_kv_indptr_buf=torch.zeros(batch + 1, dtype=torch.int32, device="cuda"),
        paged_kv_indices_buf=torch.zeros(
            index_capacity, dtype=torch.int32, device="cuda"
        ),
        paged_kv_last_page_len_buf=torch.zeros(batch, dtype=torch.int32, device="cuda"),
    )


def _skip_unless_blackwell_runtime():
    from flashinfer.prefill import _cudnn_supports_paged_auto_head_dim

    if (
        not cudnn_prefill.CUDNN_AVAILABLE
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3))
        or not _cudnn_supports_paged_auto_head_dim(128)
    ):
        pytest.skip("requires SM100/SM103 and the cuDNN paged-auto runtime")


def test_captured_replan_across_kv_bucket():
    """A captured cuDNN plan replans to FA2 and past a power-of-two KV bucket within its reserved pages."""
    _skip_unless_blackwell_runtime()
    torch.manual_seed(1787)
    dtype, page, hq, hk, dim, nq = torch.bfloat16, 16, 32, 8, 128, 256
    capacity = 32784 // page
    kv = torch.randn(capacity, 2, hk, page, dim, device="cuda", dtype=dtype)
    q = torch.randn(nq, hq, dim, device="cuda", dtype=dtype)
    indices = torch.randperm(capacity, device="cuda", dtype=torch.int32)
    wrapper = _graph_wrapper(1, capacity)
    out = torch.empty_like(q)

    def plan(nk, backend="cudnn"):
        pages = (nk + page - 1) // page
        args = (
            torch.tensor([0, nq], dtype=torch.int32),
            torch.tensor([0, pages], dtype=torch.int32),
            indices[:pages],
            torch.tensor([(nk - 1) % page + 1], dtype=torch.int32),
            hq,
            hk,
            dim,
            page,
        )
        kwargs = dict(
            causal=True,
            q_data_type=dtype,
            seq_lens=torch.tensor([nk], dtype=torch.int32),
        )
        wrapper.plan(*args, **kwargs)
        assert wrapper._backend == backend
        ref = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            torch.empty(512 << 20, dtype=torch.uint8, device="cuda"),
            "HND",
            backend="fa2",
        )
        ref.plan(*args, **kwargs)
        return ref.run(q, kv)

    expected = plan(32768)
    wrapper.run(q, kv, out=out)
    torch.testing.assert_close(out, expected, atol=0.02, rtol=0.02)
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        wrapper.run(q, kv, out=out)
    # The owned table already covers the next bucket, so this replan does not
    # raise. A capture is valid only within its own declaration: check eagerly,
    # then capture again.
    expected = plan(32784)
    out.fill_(torch.nan)
    wrapper.run(q, kv, out=out)
    torch.testing.assert_close(out, expected, atol=0.02, rtol=0.02)
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        wrapper.run(q, kv, out=out)
    out.fill_(torch.nan)
    capture.replay()
    torch.testing.assert_close(out, expected, atol=0.02, rtol=0.02)
    # Below the work floor FA2 runs; the retained cuDNN capture must still see the
    # updated lengths and mappings.
    expected = plan(256, backend="fa2")
    wrapper.run(q, kv, out=out)
    torch.testing.assert_close(out, expected, atol=0.02, rtol=0.02)
    out.fill_(torch.nan)
    capture.replay()
    torch.testing.assert_close(out, expected, atol=0.02, rtol=0.02)


def test_owned_block_table_budget():
    """Graph-mode auto keeps FA2 when its owned block table would be large."""
    _skip_unless_blackwell_runtime()
    from flashinfer.prefill import _CUDNN_OWNED_BLOCK_TABLE_BYTES

    batch, page, nq, nk, hq, hk, dim = 64, 16, 256, 2048, 32, 8, 128
    pages = nk // page
    capacity = 2 * _CUDNN_OWNED_BLOCK_TABLE_BYTES // (4 * batch)
    args = (
        torch.arange(batch + 1, dtype=torch.int32) * nq,
        torch.arange(batch + 1, dtype=torch.int32) * pages,
        torch.arange(batch * pages, device="cuda", dtype=torch.int32),
        torch.full((batch,), page, dtype=torch.int32),
        hq,
        hk,
        dim,
        page,
    )
    kwargs = dict(
        causal=True,
        q_data_type=torch.bfloat16,
        seq_lens=torch.full((batch,), nk, dtype=torch.int32),
    )
    wrapper = _graph_wrapper(batch, capacity)
    wrapper.plan(*args, **kwargs)
    assert wrapper._backend == "fa2"
    # A small reservation with a large declared KV bucket is charged the bucket.
    wrapper = _graph_wrapper(batch, batch * pages)
    wrapper.plan(*args, **kwargs, max_sequence_kv=nk)
    assert wrapper._backend == "cudnn"
    wrapper = _graph_wrapper(batch, batch * pages)
    wrapper.plan(*args, **kwargs, max_sequence_kv=1 << 25)
    assert wrapper._backend == "fa2"
    table = torch.arange(batch * pages, device="cuda", dtype=torch.int32).view(
        batch, pages
    )
    wrapper = _graph_wrapper(batch, capacity)
    wrapper.plan(*args, **kwargs, block_tables=table)
    assert wrapper._backend == "cudnn"
    # Dropping the caller table selects FA2, which must not create the owned
    # table the budget refused.
    wrapper.plan(*args, **kwargs)
    assert wrapper._backend == "fa2"
    assert wrapper._cudnn_block_tables is None
    # A short-chunk class reserves every class row; admission charges them all.
    if not cudnn_prefill._cudnn_supports_device_split_count():
        return
    batch, nq, nk = 2, 64, 8192
    pages = nk // page
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows = max(
        cudnn_prefill.cudnn_class_batch(batch, q, hq, hk, sms) for q in (64, 128)
    )
    assert rows > 4
    width = 2 * _CUDNN_OWNED_BLOCK_TABLE_BYTES // (4 * rows)
    args = (
        torch.arange(batch + 1, dtype=torch.int32) * nq,
        torch.arange(batch + 1, dtype=torch.int32) * pages,
        torch.arange(batch * pages, device="cuda", dtype=torch.int32),
        torch.full((batch,), page, dtype=torch.int32),
        hq,
        hk,
        dim,
        page,
    )
    kwargs["seq_lens"] = torch.full((batch,), nk, dtype=torch.int32)
    wrapper = _graph_wrapper(batch, width)
    wrapper.plan(*args, **kwargs)
    assert wrapper._backend == "fa2"
    wrapper = _graph_wrapper(batch, width // 4)
    wrapper.plan(*args, **kwargs)
    assert wrapper._backend == "cudnn"
    assert wrapper._cudnn_block_tables.shape[0] == rows


@pytest.mark.parametrize(
    "batch,q_bound,hq,hk,sms,declared",
    [
        (1, 64, 32, 8, 148, 1),  # batch one keeps its own graph
        (3, 64, 32, 8, 148, 16),  # packed short chunk
        (16, 64, 32, 8, 148, 16),
        (17, 64, 32, 8, 148, 17),  # past the class
        (3, 128, 32, 8, 148, 4),  # unpacked: one wave of units
        (5, 128, 32, 8, 148, 5),
        (3, 64, 8, 8, 148, 18),  # MHA never packs
        (2, 256, 32, 8, 148, 2),  # longer chunks stay exact
    ],
)
def test_cudnn_class_batch(batch, q_bound, hq, hk, sms, declared):
    assert cudnn_prefill.cudnn_class_batch(batch, q_bound, hq, hk, sms) == declared


def test_short_chunk_class_shares_one_graph():
    """Batches of one short-chunk class plan one cuDNN graph at the class batch."""
    if (
        not cudnn_prefill.CUDNN_AVAILABLE
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3))
        or not cudnn_prefill._cudnn_supports_device_split_count()
    ):
        pytest.skip("requires SM100/SM103 and cuDNN-FE with SPLIT_KV_RUNTIME")
    torch.manual_seed(1783)
    dtype, hq, hk, dim, page = torch.bfloat16, 32, 8, 128, 16
    ws = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    auto = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "HND", backend="auto")
    native = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        torch.empty_like(ws), "HND", backend="fa2"
    )
    keys = []
    for qs, ks in (
        ([48, 17, 64], [9000, 12000, 8200]),
        ([64] * 7, [8192 + 97 * i for i in range(7)]),
    ):
        qptr = torch.tensor(
            [0] + torch.tensor(qs).cumsum(0).tolist(), dtype=torch.int32
        )
        pages = [(n + page - 1) // page for n in ks]
        pptr = torch.tensor(
            [0] + torch.tensor(pages).cumsum(0).tolist(), dtype=torch.int32
        )
        indices = torch.randperm(sum(pages), device="cuda", dtype=torch.int32)
        last = torch.tensor([(n - 1) % page + 1 for n in ks], dtype=torch.int32)
        q = torch.randn(sum(qs), hq, dim, device="cuda", dtype=dtype)
        kv = torch.randn(sum(pages), 2, hk, page, dim, device="cuda", dtype=dtype)
        args = (qptr, pptr, indices, last, hq, hk, dim, page)
        kwargs = dict(causal=True, q_data_type=dtype, kv_data_type=dtype)
        auto.plan(*args, **kwargs)
        native.plan(*args, **kwargs)
        assert auto._backend == "cudnn"
        assert auto._cudnn_plan.metadata.actual_seq_lens_q.shape[0] == 16
        keys.append(auto._cudnn_plan.exact_keys[True])
        torch.testing.assert_close(
            auto.run(q, kv), native.run(q, kv), atol=0.02, rtol=0.02
        )
    assert keys[0] == keys[1]


def test_captured_class_graph_replans_within_retained_buffers():
    """CUDA-graph wrappers of different fixed batches share a class graph; replans keep captured pointers."""
    _skip_unless_blackwell_runtime()
    if not cudnn_prefill._cudnn_supports_device_split_count():
        pytest.skip("requires cuDNN-FE with SPLIT_KV_RUNTIME")
    torch.manual_seed(1789)
    dtype, page, hq, hk, dim = torch.bfloat16, 16, 32, 8, 128
    capacity = 16384 // page * 5
    kv = torch.randn(capacity, 2, hk, page, dim, device="cuda", dtype=dtype)
    indices = torch.randperm(capacity, device="cuda", dtype=torch.int32)

    def plan(wrapper, qs, ks):
        pages = [(n + page - 1) // page for n in ks]
        args = (
            torch.tensor([0] + torch.tensor(qs).cumsum(0).tolist(), dtype=torch.int32),
            torch.tensor(
                [0] + torch.tensor(pages).cumsum(0).tolist(), dtype=torch.int32
            ),
            indices[: sum(pages)],
            torch.tensor([(n - 1) % page + 1 for n in ks], dtype=torch.int32),
            hq,
            hk,
            dim,
            page,
        )
        kwargs = dict(
            causal=True, q_data_type=dtype, seq_lens=torch.tensor(ks, dtype=torch.int32)
        )
        wrapper.plan(*args, **kwargs)
        assert wrapper._backend == "cudnn"
        ref = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            torch.empty(512 << 20, dtype=torch.uint8, device="cuda"),
            "HND",
            backend="fa2",
        )
        ref.plan(*args, **kwargs)
        q = torch.randn(sum(qs), hq, dim, device="cuda", dtype=dtype)
        return q, ref.run(q, kv)

    wrapper = _graph_wrapper(3, capacity, max_total_num_rows=3 * 128)
    q, expected = plan(wrapper, [48, 64, 17], [9000, 16000, 8200])
    assert wrapper._cudnn_plan.metadata.actual_seq_lens_q.shape[0] == 16
    key = wrapper._cudnn_plan.exact_keys[True]
    pointers = (
        wrapper._cudnn_block_tables.data_ptr(),
        wrapper._cudnn_q_lens_buffer.data_ptr(),
        wrapper._cudnn_class_qo_indptr.data_ptr(),
    )
    out = torch.empty_like(q)
    static_q = q.clone()
    # Warm eagerly before capture (handles and plans are created outside the capture).
    wrapper.run(static_q, kv, out=out)
    torch.testing.assert_close(out, expected, atol=0.02, rtol=0.02)
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        wrapper.run(static_q, kv, out=out)
    out.fill_(torch.nan)
    capture.replay()
    torch.testing.assert_close(out, expected, atol=0.02, rtol=0.02)
    # Same class, new lengths: the capture replays the updated metadata.
    q2, expected = plan(wrapper, [64, 3, 40], [12000, 15000, 9100])
    static_q[: q2.shape[0]].copy_(q2)
    out.fill_(torch.nan)
    capture.replay()
    torch.testing.assert_close(out[: q2.shape[0]], expected, atol=0.02, rtol=0.02)
    # Another class (unpacked Q128: one wave of units, 4 on 148 SMs): a new declaration, same owned pointers.
    q3, expected = plan(wrapper, [100, 128, 65], [9000, 16000, 8200])
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows = cudnn_prefill.cudnn_class_batch(3, 128, hq, hk, sms)
    assert wrapper._cudnn_plan.metadata.actual_seq_lens_q.shape[0] == rows
    assert pointers == (
        wrapper._cudnn_block_tables.data_ptr(),
        wrapper._cudnn_q_lens_buffer.data_ptr(),
        wrapper._cudnn_class_qo_indptr.data_ptr(),
    )
    out3 = torch.empty_like(q3)
    wrapper.run(q3, kv, out=out3)
    torch.testing.assert_close(out3, expected, atol=0.02, rtol=0.02)
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        wrapper.run(q3, kv, out=out3)
    out3.fill_(torch.nan)
    capture.replay()
    torch.testing.assert_close(out3, expected, atol=0.02, rtol=0.02)
    # A wrapper of another fixed batch in the first class shares its graph key.
    other = _graph_wrapper(5, capacity, max_total_num_rows=3 * 128)
    plan(other, [48, 64, 17, 33, 64], [9000, 16000, 8200, 4100, 12000])
    assert other._cudnn_plan.exact_keys[True] == key


def _short_chunk_step(qs, ks, page, hq, hk, dim, dtype, indices):
    pages = [(n + page - 1) // page for n in ks]
    pptr = [0] + torch.tensor(pages).cumsum(0).tolist()
    args = (
        torch.tensor([0] + torch.tensor(qs).cumsum(0).tolist(), dtype=torch.int32),
        torch.tensor(pptr, dtype=torch.int32),
        indices[: pptr[-1]],
        torch.tensor([(n - 1) % page + 1 for n in ks], dtype=torch.int32),
        hq,
        hk,
        dim,
        page,
    )
    kwargs = dict(
        causal=True, q_data_type=dtype, seq_lens=torch.tensor(ks, dtype=torch.int32)
    )
    q = torch.randn(sum(qs), hq, dim, device="cuda", dtype=dtype)
    return args, kwargs, q, pptr


def _fa2_reference(args, kwargs, q, kv, **run_kwargs):
    ref = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        torch.empty(512 << 20, dtype=torch.uint8, device="cuda"), "HND", backend="fa2"
    )
    ref.plan(*args, **kwargs)
    return ref.run(q, kv, **run_kwargs)


def test_caller_owned_capture_survives_class_replan():
    """A capture planned on caller-owned tables replays the lengths of a later class-padded owned plan."""
    _skip_unless_blackwell_runtime()
    if not cudnn_prefill._cudnn_supports_device_split_count():
        pytest.skip("requires cuDNN-FE with SPLIT_KV_RUNTIME")
    torch.manual_seed(1801)
    dtype, page, hq, hk, dim = torch.bfloat16, 16, 32, 8, 128
    ks = [9000, 16000, 8200]
    capacity = sum((n + page - 1) // page for n in ks)
    kv = torch.randn(capacity, 2, hk, page, dim, device="cuda", dtype=dtype)
    indices = torch.randperm(capacity, device="cuda", dtype=torch.int32)
    args, kwargs, q, pptr = _short_chunk_step(
        [48, 64, 17], ks, page, hq, hk, dim, dtype, indices
    )
    table = torch.zeros(3, 16384 // page, dtype=torch.int32, device="cuda")
    for i in range(3):
        table[i, : pptr[i + 1] - pptr[i]] = indices[pptr[i] : pptr[i + 1]]
    wrapper = _graph_wrapper(3, capacity, max_total_num_rows=3 * 128)
    wrapper.plan(*args, **kwargs, block_tables=table)
    assert wrapper._backend == "cudnn"
    q_lens = wrapper._cudnn_q_lens_buffer.data_ptr()
    static_q = torch.zeros(3 * 64, hq, dim, device="cuda", dtype=dtype)
    static_q[: q.shape[0]].copy_(q)
    out = torch.empty_like(static_q)
    wrapper.run(static_q[: q.shape[0]], kv, out=out[: q.shape[0]])
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        wrapper.run(static_q[: q.shape[0]], kv, out=out[: q.shape[0]])
    # Same pages, new query lengths, wrapper-owned tables: a padded class plan.
    args, kwargs, q2, _ = _short_chunk_step(
        [64, 3, 40], ks, page, hq, hk, dim, dtype, indices
    )
    wrapper.plan(*args, **kwargs)
    assert wrapper._cudnn_plan.metadata.actual_seq_lens_q.shape[0] > 3
    assert wrapper._cudnn_q_lens_buffer.data_ptr() == q_lens
    static_q[: q2.shape[0]].copy_(q2)
    out.fill_(torch.nan)
    capture.replay()
    torch.testing.assert_close(
        out[: q2.shape[0]],
        _fa2_reference(args, kwargs, q2, kv),
        atol=0.02,
        rtol=0.02,
    )


def test_eager_batch_grows_past_its_class():
    """An eager wrapper plans a class-padded batch, then an exact batch larger than that class."""
    _skip_unless_blackwell_runtime()
    if not cudnn_prefill._cudnn_supports_device_split_count():
        pytest.skip("requires cuDNN-FE with SPLIT_KV_RUNTIME")
    torch.manual_seed(1811)
    dtype, page, hq, hk, dim = torch.bfloat16, 16, 32, 8, 128
    capacity = 17 * (8704 // page)
    kv = torch.randn(capacity, 2, hk, page, dim, device="cuda", dtype=dtype)
    indices = torch.randperm(capacity, device="cuda", dtype=torch.int32)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        torch.empty(512 << 20, dtype=torch.uint8, device="cuda"), "HND", backend="auto"
    )
    for qs, ks in (
        ([48, 64, 17], [9000, 8600, 8200]),
        # Past 16 requests, D128 auto needs a query longer than 64 to stay on cuDNN.
        ([64] * 16 + [80], [8192 + 29 * i for i in range(17)]),
    ):
        args, kwargs, q, _ = _short_chunk_step(
            qs, ks, page, hq, hk, dim, dtype, indices
        )
        wrapper.plan(*args, **kwargs)
        assert wrapper._backend == "cudnn"
        torch.testing.assert_close(
            wrapper.run(q, kv),
            _fa2_reference(args, kwargs, q, kv),
            atol=0.02,
            rtol=0.02,
        )


def test_scaled_run_on_a_class_padded_plan():
    """A non-identity scale takes the direct cuDNN call; it must use the class offsets of a padded plan."""
    _skip_unless_blackwell_runtime()
    if not cudnn_prefill._cudnn_supports_device_split_count():
        pytest.skip("requires cuDNN-FE with SPLIT_KV_RUNTIME")
    torch.manual_seed(1823)
    dtype, page, hq, hk, dim = torch.bfloat16, 16, 32, 8, 128
    ks = [9000, 12000, 8200]
    capacity = sum((n + page - 1) // page for n in ks)
    kv = torch.randn(capacity, 2, hk, page, dim, device="cuda", dtype=dtype)
    indices = torch.randperm(capacity, device="cuda", dtype=torch.int32)
    args, kwargs, q, _ = _short_chunk_step(
        [48, 17, 64], ks, page, hq, hk, dim, dtype, indices
    )
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        torch.empty(512 << 20, dtype=torch.uint8, device="cuda"), "HND", backend="auto"
    )
    wrapper.plan(*args, **kwargs)
    assert wrapper._backend == "cudnn"
    assert wrapper._cudnn_plan.metadata.actual_seq_lens_q.shape[0] > 3
    out, lse = wrapper.run(q, kv, q_scale=0.5, return_lse=True)
    ref, ref_lse = _fa2_reference(args, kwargs, q, kv, q_scale=0.5, return_lse=True)
    torch.testing.assert_close(out, ref, atol=0.02, rtol=0.02)
    torch.testing.assert_close(lse, ref_lse, atol=0.02, rtol=0.02)


def test_precompile_covers_later_requests():
    """After warmup, requests of other lengths, batches and KV extents compile no cuDNN-FE kernel."""
    _skip_unless_blackwell_runtime()
    if not cudnn_prefill._cudnn_supports_device_split_count():
        pytest.skip("requires cuDNN-FE with SPLIT_KV_RUNTIME")
    from cudnn.frost import compiled_cache

    from flashinfer.cudnn import precompile_cudnn_paged_prefill

    dtype, page, hq, hk, dim = torch.bfloat16, 16, 32, 8, 128
    used = precompile_cudnn_paged_prefill(hq, hk, dim, page, dtype=dtype)
    assert set(used.values()) == {"cudnn"}
    misses = compiled_cache.stats()["misses"]
    kv = torch.randn(4096, 2, hk, page, dim, device="cuda", dtype=dtype)
    ws = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    for qs, ks in (
        ([37], [12000]),
        ([64, 9, 50], [9000, 30000, 4100]),
        ([100, 120], [20000, 9000]),
        ([700], [700]),
        ([64, 64], [4096, 8192]),
        ([512, 128, 32], [512, 4096, 16384]),
        ([1024] * 4, [1024] * 4),
        ([1, 1, 1, 128], [2048, 2048, 2048, 128]),
    ):
        pages = [(n + page - 1) // page for n in ks]
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "HND", backend="auto")
        w.plan(
            torch.tensor([0] + torch.tensor(qs).cumsum(0).tolist(), dtype=torch.int32),
            torch.tensor(
                [0] + torch.tensor(pages).cumsum(0).tolist(), dtype=torch.int32
            ),
            torch.arange(sum(pages), device="cuda", dtype=torch.int32),
            torch.tensor([(n - 1) % page + 1 for n in ks], dtype=torch.int32),
            hq,
            hk,
            dim,
            page,
            causal=True,
            q_data_type=dtype,
        )
        w.run(torch.randn(sum(qs), hq, dim, device="cuda", dtype=dtype), kv)
    assert compiled_cache.stats()["misses"] == misses


def test_ragged_precompile_covers_later_requests():
    """After ragged warmup, ragged requests of other lengths and batches compile no cuDNN-FE kernel."""
    _skip_unless_blackwell_runtime()
    from cudnn.frost import compiled_cache

    from flashinfer.cudnn import precompile_cudnn_ragged_prefill

    dtype, hq, hk, dim = torch.bfloat16, 32, 8, 128
    used = precompile_cudnn_ragged_prefill(hq, hk, dim, dtype=dtype)
    if "cudnn" not in used.values():
        pytest.skip("auto routes ragged prefill away from cuDNN here")
    misses = compiled_cache.stats()["misses"]
    ws = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    for lengths in ([100, 300], [37], [1500, 900, 64]):
        indptr = torch.tensor(
            [0] + torch.tensor(lengths).cumsum(0).tolist(),
            dtype=torch.int32,
            device="cuda",
        )
        w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD", backend="auto")
        w.plan(indptr, indptr, hq, hk, dim, causal=True, q_data_type=dtype)
        n = sum(lengths)
        q = torch.randn(n, hq, dim, device="cuda", dtype=dtype)
        k = torch.randn(n, hk, dim, device="cuda", dtype=dtype)
        w.run(q, k, torch.randn_like(k))
    assert compiled_cache.stats()["misses"] == misses


def test_batch_invariant_precompile_covers_later_requests():
    """After the batch-invariant warmup, batch_invariant=True decode and prefill requests inside its bounds, dense and
    mixed-length, compile no cuDNN-FE kernel."""
    _skip_unless_blackwell_runtime()
    from cudnn.frost import compiled_cache

    from flashinfer.attention.batch_invariant import cudnn as bi_cudnn
    from flashinfer.cudnn import precompile_cudnn_batch_invariant

    if not bi_cudnn.available(torch.device("cuda")):
        pytest.skip("cuDNN's batch-invariant class is not available here")
    dtype, hq, hk, dim, page = torch.bfloat16, 32, 8, 128, 16
    bounds = dict(
        max_batch=8, max_kv_len=4096, max_prefill_len=512, max_prefill_tokens=2048
    )
    precompile_cudnn_batch_invariant(hq, hk, dim, page, dtype=dtype, **bounds)
    misses = compiled_cache.stats()["misses"]
    ws = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    kv = torch.randn(256, 2, page, hk, dim, device="cuda", dtype=dtype)
    for batch, ctx in ((3, 3000), (8, 100), (1, 4096)):
        n = -(-ctx // page)
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            ws, "NHD", batch_invariant=True
        )
        w.plan(
            torch.arange(batch + 1, dtype=torch.int32) * n,
            torch.arange(n, dtype=torch.int32, device="cuda").repeat(batch),
            torch.full((batch,), ctx - (n - 1) * page, dtype=torch.int32),
            hq,
            hk,
            dim,
            page,
            q_data_type=dtype,
            kv_data_type=dtype,
        )
        w.run(torch.randn(batch, hq, dim, device="cuda", dtype=dtype), kv)
    for lengths in ([100, 300], [37], [500, 9, 64], [200, 200]):
        indptr = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        tokens = int(indptr[-1])
        w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            ws, "NHD", batch_invariant=True
        )
        w.plan(
            indptr.cuda(), indptr.cuda(), hq, hk, dim, causal=True, q_data_type=dtype
        )
        k = torch.randn(tokens, hk, dim, device="cuda", dtype=dtype)
        w.run(torch.randn(tokens, hq, dim, device="cuda", dtype=dtype), k, k)
        n = -(-2000 // page)
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            ws, "NHD", batch_invariant=True
        )
        w.plan(
            indptr,
            torch.arange(len(lengths) + 1, dtype=torch.int32) * n,
            torch.arange(n, dtype=torch.int32, device="cuda").repeat(len(lengths)),
            torch.full((len(lengths),), 2000 - (n - 1) * page, dtype=torch.int32),
            hq,
            hk,
            dim,
            page,
            causal=True,
            q_data_type=dtype,
            kv_data_type=dtype,
        )
        w.run(torch.randn(tokens, hq, dim, device="cuda", dtype=dtype), kv)
    assert compiled_cache.stats()["misses"] == misses


def test_every_cudnn_handle_seeds_the_shipped_bundle(monkeypatch):
    """Decode and linear attention reach cuDNN-FE's compiled cache too, so their handles seed it like prefill's."""
    _skip_unless_blackwell_runtime()
    import threading

    from flashinfer.cudnn import decode as cudnn_decode
    from flashinfer.cudnn import linear_attention as cudnn_la
    from flashinfer.cudnn import utils as cudnn_utils

    seeded = []
    monkeypatch.setattr(cudnn_utils, "seed_cudnn_frontend_bundles", seeded.append)
    monkeypatch.setattr(cudnn_la, "seed_cudnn_frontend_bundles", seeded.append)
    monkeypatch.setattr(cudnn_la, "_cudnn_handles", {})
    stream = torch.cuda.current_stream()

    # Attention handles are per thread: a new thread creates (and seeds) its own.
    worker = threading.Thread(target=lambda: cudnn_decode._create_cudnn_handle(stream))
    worker.start()
    worker.join()
    cudnn_la._create_cudnn_handle(stream)
    assert seeded == [stream.device_index] * 2


def test_shipped_bundle_seeds_an_empty_compiled_cache(tmp_path):
    """A cuDNN-FE bundle in a jit-cache directory serves a fresh compiled cache: the first request compiles nothing."""
    _skip_unless_blackwell_runtime()
    if not cudnn_prefill._cudnn_supports_device_split_count():
        pytest.skip("requires cuDNN-FE with SPLIT_KV_RUNTIME")
    import json
    import os
    import subprocess
    import sys

    from flashinfer.cudnn import aot_bundle

    config = (32, 8, 128, 16)
    assert (
        aot_bundle.build_cudnn_frontend_bundle(
            tmp_path / "aot",
            configs=(config,),
            dtypes=(torch.bfloat16,),
            ragged_configs=(),
        )
        > 0
    )
    # A fresh process: a graph this process already built would be served from
    # its in-process caches without reaching the compiled cache.
    code = """
import json, pathlib, sys, torch
import flashinfer
from cudnn.frost import compiled_cache
from flashinfer.cudnn import aot_bundle
from flashinfer.jit import env as jit_env

jit_env.FLASHINFER_AOT_DIRS = (pathlib.Path(sys.argv[1]),)
hq, hk, dim, page = json.loads(sys.argv[2])
seeded = aot_bundle.seed_cudnn_frontend_bundles(torch.cuda.current_device())
before = compiled_cache.stats()
dtype = torch.bfloat16
kv = torch.randn(1024, 2, hk, page, dim, device="cuda", dtype=dtype)
w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
    torch.empty(256 << 20, dtype=torch.uint8, device="cuda"), "HND", backend="auto"
)
w.plan(
    torch.tensor([0, 40, 104], dtype=torch.int32),
    torch.tensor([0, 600, 1000], dtype=torch.int32),
    torch.arange(1000, device="cuda", dtype=torch.int32),
    torch.tensor([7, 16], dtype=torch.int32),
    hq, hk, dim, page, causal=True, q_data_type=dtype,
)
w.run(torch.randn(104, hq, dim, device="cuda", dtype=dtype), kv)
torch.cuda.synchronize()
after = compiled_cache.stats()
print(json.dumps(dict(
    backend=w._backend,
    seeded=seeded,
    hits=sum(after.get(k, 0) - before.get(k, 0) for k in ("hits", "lookup_hits")),
    misses=after["misses"] - before["misses"],
)))
"""
    env = dict(os.environ, CUDNN_FRONTEND_COMPILED_CACHE=str(tmp_path / "fresh"))
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "aot"), json.dumps(config)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    counts = json.loads(result.stdout.strip().splitlines()[-1])
    assert counts["backend"] == "cudnn"
    assert counts["seeded"] > 0
    assert counts["hits"] > 0
    assert counts["misses"] == 0
