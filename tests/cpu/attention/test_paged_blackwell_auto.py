# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Contract of the B200 / B300 / Rubin paged-prefill auto rule (host metadata only)."""

from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch

import flashinfer.prefill as prefill

pytestmark = pytest.mark.cpu_only

FLOOR = 2 * 1024 * 1024
SMALL_PAGE_FLOOR = 4 * 1024 * 1024


def route(monkeypatch, qs, ks, *, cc=(10, 0), available=True, **changes):
    monkeypatch.setattr(prefill, "get_compute_capability", lambda device: cc)
    monkeypatch.setattr(
        prefill, "_cudnn_supports_paged_auto_head_dim", lambda dim: available
    )
    kwargs = dict(
        device=torch.device("cuda"),
        layout="HND",
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        o_dtype=torch.bfloat16,
        head_dim_qk=128,
        head_dim_vo=128,
        batch=len(qs),
        hq=32,
        hk=8,
        max_q=max(qs),
        max_kv=max(ks),
        page_size=16,
        total_q=sum(qs),
        qo_indptr_host=torch.tensor([0, *accumulate(qs)], dtype=torch.int32),
        kv_lens=torch.tensor(ks, dtype=torch.int32),
        seq_lens_q=None,
    )
    kwargs.update(changes)
    return prefill._blackwell_paged_auto_cudnn(**kwargs)


def causal_work(hq, qs, ks):
    return hq * sum(q * k - q * (q - 1) // 2 for q, k in zip(qs, ks, strict=True))


@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("page", [16, 32, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_long_chunks_are_admitted(monkeypatch, cc, dim, layout, page, dtype):
    assert route(
        monkeypatch,
        [2048, 512],
        [34816, 8704],
        cc=cc,
        head_dim_qk=dim,
        head_dim_vo=dim,
        layout=layout,
        page_size=page,
        q_dtype=dtype,
        kv_dtype=dtype,
        o_dtype=dtype,
    )


@pytest.mark.parametrize("q", [16, 129, 1024])
@pytest.mark.parametrize("hq", [8, 32])
def test_work_floor_is_monotone_in_cache_length(monkeypatch, q, hq):
    hk = hq // 4
    verdicts = [
        route(monkeypatch, [q], [kv], hq=hq, hk=hk)
        for kv in range(q, 1 << 20, 4096 + q)
    ]
    assert verdicts == sorted(verdicts)  # False ... False True ... True
    for kv in (q, 2 * q, 8192, 65536):
        assert route(monkeypatch, [q], [kv], hq=hq, hk=hk) is (
            causal_work(hq, [q], [kv]) >= FLOOR
        )


@pytest.mark.parametrize(
    "change",
    [dict(hq=40, hk=8), dict(hq=24, hk=8), dict(cc=(10, 7))],
)
def test_short_queries_need_power_of_two_groups_off_rubin(monkeypatch, change):
    assert route(monkeypatch, [64] * 4, [32768] * 4)
    assert not route(monkeypatch, [64] * 4, [32768] * 4, **change)
    # One longer request in the batch lifts the short-query guard.
    assert route(monkeypatch, [64, 64, 129], [32768] * 3, **change)


def test_short_queries_need_a_cache_and_a_bounded_batch(monkeypatch):
    assert route(monkeypatch, [128] * 64, [4224] * 64)
    assert not route(monkeypatch, [128] * 65, [4224] * 65)
    assert not route(monkeypatch, [128] * 32, [4095] * 32)
    assert route(monkeypatch, [128] * 32, [4096] * 32)
    # Caches from 2K need a group of 8 and D >= 128.
    g8 = dict(hq=32, hk=4)
    assert route(monkeypatch, [32] * 16, [2048] * 16, **g8)
    assert not route(monkeypatch, [32] * 16, [2047] * 16, **g8)
    assert not route(
        monkeypatch, [32] * 16, [2048] * 16, head_dim_qk=64, head_dim_vo=64, **g8
    )
    # Longer requests are not bounded by either.
    assert route(monkeypatch, [129] * 128, [129] * 128)


@pytest.mark.parametrize("dim", [64, 128, 256])
def test_short_queries_need_sixteen_tokens(monkeypatch, dim):
    dims = dict(head_dim_qk=dim, head_dim_vo=dim)
    assert not route(monkeypatch, [15] * 4, [8192] * 4, **dims)
    assert route(monkeypatch, [32] * 4, [8192] * 4, **dims)
    # A single longer request lifts it.
    assert route(monkeypatch, [1, 1, 129], [8192] * 3, **dims)


def test_wide_short_batches_need_longer_queries(monkeypatch):
    d64 = dict(head_dim_qk=64, head_dim_vo=64)
    d256 = dict(head_dim_qk=256, head_dim_vo=256)
    assert not route(monkeypatch, [16] * 4, [8192] * 4, **d256)
    assert route(monkeypatch, [16] * 16, [8192] * 16, **d64)
    assert not route(monkeypatch, [16] * 17, [8192] * 17, **d64)
    assert route(monkeypatch, [64] * 16, [8192] * 16)
    assert not route(monkeypatch, [64] * 17, [8192] * 17)
    assert route(monkeypatch, [65] * 17, [8192] * 17)


@pytest.mark.parametrize("dim", [64, 128, 256])
def test_short_queries_over_long_caches_need_hnd(monkeypatch, dim):
    dims = dict(head_dim_qk=dim, head_dim_vo=dim)
    assert route(monkeypatch, [64] * 4, [65536] * 4, **dims)
    assert route(monkeypatch, [64] * 4, [32768] * 4, layout="NHD", **dims)
    assert not route(monkeypatch, [64] * 4, [32769] * 4, layout="NHD", **dims)
    assert route(monkeypatch, [129] * 4, [131072] * 4, layout="NHD", **dims)


@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("page", [1, 2, 4, 8])
def test_small_pages_admit_long_d128_chunks(monkeypatch, cc, layout, page):
    assert route(
        monkeypatch, [2048, 512], [34816, 8704], cc=cc, layout=layout, page_size=page
    )


@pytest.mark.parametrize("page", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "qs, ks, dim",
    [([128, 64], [8192, 8192], 128), ([2048], [34816], 64), ([2048], [34816], 256)],
)
def test_small_pages_keep_short_chunks_and_other_dims_on_fa2(
    monkeypatch, page, qs, ks, dim
):
    assert not route(
        monkeypatch, qs, ks, page_size=page, head_dim_qk=dim, head_dim_vo=dim
    )


@pytest.mark.parametrize("page", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "change",
    [
        dict(cc=(10, 7)),
        dict(cc=(12, 0)),
        dict(q_dtype=torch.float16, kv_dtype=torch.float16, o_dtype=torch.float16),
    ],
)
def test_small_pages_keep_unmeasured_arches_and_dtypes_on_fa2(
    monkeypatch, page, change
):
    assert not route(monkeypatch, [2048, 512], [34816, 8704], page_size=page, **change)


@pytest.mark.parametrize("page", [1, 2, 4, 8])
@pytest.mark.parametrize("q", [129, 512])
def test_small_pages_keep_their_own_work_floor(monkeypatch, page, q):
    for kv in range(q, 1 << 16, 1024 + q):
        assert route(monkeypatch, [q], [kv], page_size=page) is (
            causal_work(32, [q], [kv]) >= SMALL_PAGE_FLOOR
        )


@pytest.mark.parametrize(
    "change",
    [
        dict(q_dtype=torch.float16),
        dict(q_dtype=torch.float8_e4m3fn, kv_dtype=torch.float8_e4m3fn),
        dict(head_dim_vo=64),
        dict(head_dim_qk=96, head_dim_vo=96),
        dict(head_dim_qk=512, head_dim_vo=512),
        dict(page_size=128),
        dict(page_size=3),
        dict(page_size=12),
        dict(hq=4, hk=1),
        dict(hq=128, hk=8),
        dict(hk=3),
        dict(cc=(9, 0)),
        dict(cc=(11, 0)),
        dict(cc=(12, 0)),
        dict(available=False),
    ],
)
def test_contract_rejections(monkeypatch, change):
    assert not route(monkeypatch, [2048], [34816], **change)


def test_lengths_are_paired_and_validated(monkeypatch):
    # A request longer than its cache is not a causal prefix.
    assert not route(monkeypatch, [2048, 512], [34816, 256])
    # A zero-length request is left to FA2.
    assert not route(monkeypatch, [2048, 0], [34816, 8192])
    # A long declaration does not hide the actual paired work.
    assert not route(monkeypatch, [129, 129], [129, 129], max_kv=131072)


def test_explicit_query_lengths_use_actual_work(monkeypatch):
    qs, ks = [256, 256], [8192, 8192]
    assert route(monkeypatch, qs, ks, seq_lens_q=torch.tensor([200, 256]))
    assert not route(monkeypatch, qs, ks, seq_lens_q=torch.tensor([1, 1]))
    assert not route(monkeypatch, qs, ks, seq_lens_q=torch.tensor([257, 256]))


class DeviceOnly:
    device = SimpleNamespace(type="cuda")

    def flatten(self):
        raise AssertionError("dispatch must not inspect device metadata")

    def tolist(self):
        raise AssertionError("dispatch must not copy device metadata to the host")


def test_device_lengths_use_the_declared_bound(monkeypatch):
    assert route(monkeypatch, [256], [32768], kv_lens=DeviceOnly())
    assert route(monkeypatch, [256], [32768], kv_lens=None)
    assert not route(monkeypatch, [16], [8192], hq=8, hk=1, kv_lens=DeviceOnly())
    # Device query lengths are bounded by the host capacities.
    assert route(monkeypatch, [256], [32768], seq_lens_q=DeviceOnly())
    assert not route(
        monkeypatch, [64] * 4, [65536] * 4, seq_lens_q=DeviceOnly(), layout="NHD"
    )
    # Short queries are classified from the host offsets, not the declaration.
    short = dict(layout="NHD", max_q=256, max_kv=65536, kv_lens=DeviceOnly())
    assert not route(monkeypatch, [64] * 4, [32768] * 4, **short)
    assert route(monkeypatch, [64, 64, 64, 256], [32768] * 4, **short)


def versus_trtllm_gen(monkeypatch, qs, ks, **changes):
    return route(monkeypatch, qs, ks, versus_trtllm_gen=True, **changes)


@pytest.mark.parametrize("dim", [64, 128])
def test_against_trtllm_gen_short_chunks_need_a_cache_over_8k(monkeypatch, dim):
    # D256 short chunks over caches above 32K are outside the base rule.
    kw = dict(head_dim_qk=dim, head_dim_vo=dim)
    assert route(monkeypatch, [64] * 4, [8192] * 4, **kw)
    assert not versus_trtllm_gen(monkeypatch, [64] * 4, [8192] * 4, **kw)
    assert versus_trtllm_gen(monkeypatch, [64] * 4, [8193] * 4, **kw)
    assert versus_trtllm_gen(monkeypatch, [128, 16], [32768, 2048], **kw)


def test_against_trtllm_gen_long_queries_need_a_large_fresh_d128_prompt(monkeypatch):
    floor = 128 * 1024 * 1024
    # 32 heads over a fresh 2048-token prompt sit just above the floor at 64 heads,
    # below it at 32.
    assert causal_work(64, [2048], [2048]) >= floor > causal_work(32, [2048], [2048])
    assert versus_trtllm_gen(monkeypatch, [2048], [2048], hq=64, hk=8)
    assert not versus_trtllm_gen(monkeypatch, [2048], [2048], hq=32, hk=8)
    assert versus_trtllm_gen(monkeypatch, [2048] * 4, [2048] * 4, hq=32, hk=8)
    # Fewer than 32 heads, a cached prefix, or another head dim: trtllm-gen.
    assert not versus_trtllm_gen(monkeypatch, [8192], [8192], hq=16, hk=2)
    assert not versus_trtllm_gen(monkeypatch, [2048] * 4, [8192] * 4, hq=64, hk=8)
    for dim in (64, 256):
        assert route(monkeypatch, [8192], [8192], head_dim_qk=dim, head_dim_vo=dim)
        assert not versus_trtllm_gen(
            monkeypatch, [8192], [8192], head_dim_qk=dim, head_dim_vo=dim
        )


def test_against_trtllm_gen_narrows_the_base_rule(monkeypatch):
    for qs, ks in (
        ([64] * 4, [16384] * 4),
        ([2048] * 4, [2048] * 4),
        ([512], [512]),
        ([1024] * 2, [33792] * 2),
    ):
        if versus_trtllm_gen(monkeypatch, qs, ks):
            assert route(monkeypatch, qs, ks)
