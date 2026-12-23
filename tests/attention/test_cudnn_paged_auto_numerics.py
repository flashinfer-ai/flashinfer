# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Numerical qualification of the paged-auto routes: run() output and base-2 LSE against an FP64 oracle."""

import math

import pytest
import torch

import flashinfer
import flashinfer.prefill as fp

# name, dim, Q lengths, KV lengths, Hq/Hkv, layout, page.
_BLACKWELL = [
    ("d128_short_g8", 128, [32] * 8, [2080] * 8, 32, 4, "HND", 16),
    ("d128_short_q17", 128, [17] * 8, [4096] * 8, 32, 8, "HND", 16),
    ("d128_short_nhd", 128, [64] * 4, [8192] * 4, 32, 8, "NHD", 16),
    ("d64_short_page64", 64, [128] * 2, [32768] * 2, 32, 8, "HND", 64),
    ("d256_short_long_cache", 256, [64], [65536], 32, 2, "HND", 16),
    ("d128_long_nhd_page64", 128, [256] * 2, [8192] * 2, 32, 8, "NHD", 64),
    ("d64_long_nhd", 64, [1024], [9216], 32, 8, "NHD", 16),
    ("d256_long", 256, [512], [8704], 16, 8, "HND", 64),
    ("d128_mixed", 128, [16, 700, 48], [9016, 30700, 2048], 32, 8, "HND", 16),
]

# B200 and B300 select TRT-LLM Gen for these HND cases ahead of cuDNN.
_SM10X_TRTLLM_GEN_CASES = {"d128_short_g8", "d128_short_q17", "d256_long", "d128_mixed"}

# name, Q lengths, KV lengths, Hq/Hkv, layout, page, causal (D256 only).
_HOPPER = [
    ("short_g4", [64] * 8, [4096] * 8, 32, 8, "HND", 16, True),
    ("hq48_nhd_page64", [512] * 2, [8192] * 2, 48, 6, "NHD", 64, True),
    ("long_cache", [256], [65536], 16, 2, "HND", 16, True),
    ("noncausal", [512] * 2, [8192] * 2, 16, 4, "HND", 16, False),
]


def _run_and_check(dim, qs, ks, hq, hk, layout, page, causal, dtype, expected):
    torch.manual_seed(1781)
    qptr = torch.tensor([0] + torch.tensor(qs).cumsum(0).tolist(), dtype=torch.int32)
    pages = [(n + page - 1) // page for n in ks]
    pptr = torch.tensor([0] + torch.tensor(pages).cumsum(0).tolist(), dtype=torch.int32)
    indices = torch.randperm(sum(pages), device="cuda", dtype=torch.int32)
    last = torch.tensor([(n - 1) % page + 1 for n in ks], dtype=torch.int32)
    q = torch.randn(sum(qs), hq, dim, device="cuda", dtype=dtype)
    shape = (hk, page) if layout == "HND" else (page, hk)
    kv = torch.randn(sum(pages), 2, *shape, dim, device="cuda", dtype=dtype)
    ws = torch.empty(128 << 20, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, layout, backend="auto")
    wrapper.plan(
        qptr,
        pptr,
        indices,
        last,
        hq,
        hk,
        dim,
        page,
        causal=causal,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    assert wrapper._backend == expected, wrapper._backend
    out, lse = wrapper.run(q, kv, return_lse=True)
    for b, (nq, nk) in enumerate(zip(qs, ks, strict=True)):
        rows = torch.arange(nq, device="cuda")
        ids = indices[int(pptr[b]) : int(pptr[b + 1])].long()
        k, v = kv[ids, 0], kv[ids, 1]
        if layout == "HND":
            k, v = k.transpose(1, 2), v.transpose(1, 2)
        k = k.reshape(-1, hk, dim)[:nk].double()
        v = v.reshape(-1, hk, dim)[:nk].double()
        for h in range(hq):
            scores = (
                q[int(qptr[b]) + rows, h].double() @ k[:, h // (hq // hk)].T * dim**-0.5
            )
            if causal:
                scores.masked_fill_(
                    torch.arange(nk, device="cuda")[None, :] > rows[:, None] + nk - nq,
                    -torch.inf,
                )
            value = scores.softmax(-1) @ v[:, h // (hq // hk)]
            torch.testing.assert_close(
                out[int(qptr[b]) + rows, h].float(), value.float(), atol=0.02, rtol=0.02
            )
            torch.testing.assert_close(
                lse[int(qptr[b]) + rows, h],
                (scores.logsumexp(-1) / math.log(2)).float(),
                atol=0.003,
                rtol=0.003,
            )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("case", _BLACKWELL, ids=[c[0] for c in _BLACKWELL])
def test_blackwell_paged_auto_numerics(case, dtype):
    name, dim, qs, ks, hq, hk, layout, page = case
    cc = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
    if cc not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("requires B200 / B300 / Rubin")
    expected = "cudnn"
    if cc == (10, 7) and max(qs) <= 128:
        expected = "fa2"
    elif cc in ((10, 0), (10, 3)) and name in _SM10X_TRTLLM_GEN_CASES:
        expected = "trtllm-gen"
    if expected == "cudnn" and not fp._cudnn_supports_paged_auto_head_dim(dim):
        pytest.skip("requires the cuDNN paged-auto runtime")
    _run_and_check(dim, qs, ks, hq, hk, layout, page, True, dtype, expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("case", _HOPPER, ids=[c[0] for c in _HOPPER])
def test_hopper_paged_auto_numerics(case, dtype):
    name, qs, ks, hq, hk, layout, page, causal = case
    if not torch.cuda.is_available():
        pytest.skip("requires H100 or H200")
    p = torch.cuda.get_device_properties(0)
    if (
        p.name not in ("NVIDIA H100 80GB HBM3", "NVIDIA H200")
        or p.multi_processor_count != 132
        or not fp._cudnn_supports_paged_auto()
        or not fp._cudnn_has_hopper_d256_prefill_engine()
    ):
        pytest.skip("requires the qualified H100 / H200 target and cuDNN paged runtime")
    if not causal and p.name == "NVIDIA H200":
        pytest.skip("H200 is qualified for causal attention only")
    _run_and_check(256, qs, ks, hq, hk, layout, page, causal, dtype, "cudnn")
