# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Public D64/D128/D256 paged-auto admission and captured execution on B200 / B300 / Rubin."""

import pytest
import torch
from flashinfer.cudnn import prefill as cudnn_prefill
import flashinfer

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


def _graph_wrapper(batch, index_capacity, page=16):
    ws = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws,
        "HND",
        backend="auto",
        use_cuda_graph=True,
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
