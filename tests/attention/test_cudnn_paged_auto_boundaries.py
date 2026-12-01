# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Public D128/D256 paged-auto admission and captured execution on Blackwell."""

import pytest
import torch
from flashinfer.cudnn import prefill as cudnn_prefill
import flashinfer

# name, dim, paired Q/KV lengths, Hq/Hkv, layout, page, metadata location, causal admission.
# Both sides of each guard of the Blackwell paged-auto rule: the 4 Mi causal-work
# floor; short-query batches (every request <= 128 tokens) on NHD, with a group
# that is not a power of two, with more than 64 requests, over caches shorter
# than 2K, or at D64 / D256 over caches longer than 32K; and device-only lengths
# (declared bound).
_CASES = [
    ("d128_short_batch64", 128, [32] * 64, [4128] * 64, 32, 8, "HND", 16, "cpu", True),
    ("d128_short_batch65", 128, [32] * 65, [4128] * 65, 32, 8, "HND", 16, "cpu", False),
    ("d128_short_fresh", 128, [128] * 32, [128] * 32, 32, 8, "HND", 16, "cpu", False),
    ("d128_work_floor", 128, [256], [2176], 8, 1, "HND", 16, "cpu", True),
    ("d128_work_below", 128, [256], [2172], 8, 1, "HND", 16, "cpu", False),
    ("d128_short_hnd", 128, [64] * 4, [8192] * 4, 32, 8, "HND", 16, "cpu", True),
    ("d128_short_nhd", 128, [64] * 4, [8192] * 4, 32, 8, "NHD", 16, "cpu", False),
    ("d128_long_nhd", 128, [256] * 2, [8192] * 2, 32, 8, "NHD", 64, "cpu", True),
    ("d128_short_group5", 128, [64] * 4, [8192] * 4, 40, 8, "HND", 16, "cpu", False),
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
        "d64_short_long_cache",
        64,
        [128] * 2,
        [32769] * 2,
        32,
        8,
        "HND",
        16,
        "cpu",
        False,
    ),
    ("d256_short_long_cache", 256, [64], [65536], 32, 2, "HND", 16, "cpu", False),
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
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3))
        or not _cudnn_supports_paged_auto_head_dim(dim)
    ):
        pytest.skip("requires SM100/SM103 and the cuDNN paged-auto runtime")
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
