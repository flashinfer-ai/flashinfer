# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Tests for fused SM8x FP8/MXFP8 routing and row-grouping CUDA kernels."""

import pytest
import torch

from flashinfer.gemm import fp8_gemm_sm8x
from flashinfer.utils import get_compute_capability


def _skip_unless_sm8x():
    major, _ = get_compute_capability(torch.device("cuda"))
    if major != 8:
        pytest.skip(f"SM{major}x only (got SM{major}x)")


def _ref_group_rows(starts, ends, rows, r, max_blocks, perm=None):
    groups = int(starts.shape[0])
    s = starts.clamp(0, rows)
    sizes = (ends.clamp(0, rows) - s).clamp_(min=0)
    nbg = (sizes + r - 1) // r
    end = nbg.cumsum(0)
    blk = torch.arange(max_blocks, device=s.device)
    e = torch.searchsorted(end, blk, right=True).clamp_(max=groups - 1)
    local = blk - end[e] + nbg[e]
    cnt = (sizes[e] - local * r).clamp_(0, r)
    j = torch.arange(r, device=s.device)
    meta = torch.empty(1 + 2 * max_blocks, dtype=torch.int32, device=s.device)
    meta[:1].copy_(end[-1:])
    meta[1 : 1 + max_blocks].copy_(e)
    meta[1 + max_blocks :].copy_(cnt)
    row = s[e, None] + local[:, None] * r + j
    if perm is not None:
        row = perm[row.clamp_(max=rows - 1)]
    rowmap = torch.where(j < cnt[:, None], row, -1).reshape(-1).to(torch.int32)
    return meta, rowmap


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("r", [8, 16, 32, 64, 96])
@pytest.mark.parametrize("use_perm", [None, torch.int32, torch.int64])
def test_group_rows_matches_reference(idx_dtype, r, use_perm):
    _skip_unless_sm8x()
    torch.manual_seed(42)
    device = torch.device("cuda")
    # Mix normal groups, empty groups, out-of-range negative/overflow spans, and partial tails.
    spans = [
        (0, 17),
        (17, 17),
        (25, 20),
        (-5, 81),
        (81, 130),
        (130, 5000),
        (5000, 6000),
        (130, 331),
    ]
    starts = torch.tensor([a for a, _ in spans], dtype=idx_dtype, device=device)
    ends = torch.tensor([b for _, b in spans], dtype=idx_dtype, device=device)
    rows = 331
    max_blocks = rows // r + len(spans) + 3
    perm = (
        None
        if use_perm is None
        else torch.randperm(rows, dtype=use_perm, device=device)
    )

    meta = torch.full((1 + 2 * max_blocks,), -99, dtype=torch.int32, device=device)
    rowmap = torch.full((max_blocks * r,), -99, dtype=torch.int32, device=device)
    fp8_gemm_sm8x._group_rows(starts, ends, rows, r, max_blocks, meta, rowmap, perm)

    ref_meta, ref_rowmap = _ref_group_rows(starts, ends, rows, r, max_blocks, perm)
    assert torch.equal(meta, ref_meta)
    assert torch.equal(rowmap, ref_rowmap)


@pytest.mark.parametrize("groups", [1, 257, 2049, 4096])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_group_rows_large_groups_and_strided_inputs(groups, idx_dtype):
    _skip_unless_sm8x()
    torch.manual_seed(7)
    device = torch.device("cuda")
    rows = 8192
    r = 64
    # Include groups beyond 256 and 2048 so multi-tile smem scan & opt-in smem are exercised.
    sizes = torch.zeros(groups, dtype=idx_dtype, device=device)
    sizes[0] = 100
    sizes[groups // 2] = 513
    sizes[-1] = 77
    ends = sizes.cumsum(0).to(idx_dtype)
    starts = ends - sizes
    # Strided 1D view exercises contiguous handling.
    starts_strided = torch.stack([starts, starts], dim=1)[:, 0]
    ends_strided = torch.stack([ends, ends], dim=1)[:, 0]
    max_blocks = rows // r + groups

    meta = torch.empty(1 + 2 * max_blocks, dtype=torch.int32, device=device)
    rowmap = torch.empty(max_blocks * r, dtype=torch.int32, device=device)
    fp8_gemm_sm8x._group_rows(
        starts_strided, ends_strided, rows, r, max_blocks, meta, rowmap
    )

    ref_meta, ref_rowmap = _ref_group_rows(starts, ends, rows, r, max_blocks)
    assert torch.equal(meta, ref_meta)
    assert torch.equal(rowmap, ref_rowmap)


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_m_indptr_ids_matches_reference(idx_dtype):
    _skip_unless_sm8x()
    device = torch.device("cuda")
    for raw in [
        [0, 0, 5, 2, 10, 100],
        [3, 1, 7, 7, 2, 50],
        [-4, -1, 0, 4],
        [0],
    ]:
        ip = torch.tensor(raw, dtype=idx_dtype, device=device)
        rows = 32
        got = fp8_gemm_sm8x._m_indptr_ids(ip, rows)
        mono = torch.cummax(ip.clamp(0, rows), 0).values
        t = torch.arange(rows, dtype=idx_dtype, device=device)
        ref = torch.searchsorted(mono, t, right=True, out_int32=True).sub_(1)
        assert got.dtype == torch.int32
        assert torch.equal(got, ref)


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_masked_ids_and_clamp_m_keys_match_reference(idx_dtype):
    _skip_unless_sm8x()
    torch.manual_seed(11)
    device = torch.device("cuda")
    batches, m = 13, 37
    masked_m = torch.tensor(
        [0, 1, m, m - 1, -2, 5, 100, 17, 0, 36, 2, 19, m + 3],
        dtype=idx_dtype,
        device=device,
    )
    got = fp8_gemm_sm8x._masked_ids(masked_m, batches, m)
    t = torch.arange(m, dtype=torch.int32, device=device)
    i = torch.arange(batches, dtype=torch.int32, device=device)
    ref = torch.where(t < masked_m[:, None], i[:, None], -1).view(-1)
    assert torch.equal(got, ref)

    m_keys = torch.randint(-5, 25, (batches, m), dtype=idx_dtype, device=device)
    if idx_dtype == torch.int64:
        # Include values outside int32 range to catch pre-clamp narrowing regressions.
        m_keys[0, 0] = 2**32
        m_keys[0, 1] = -(2**32)
        m_keys[0, 2] = 2**40
        m_keys[0, 3] = -(2**40)
    got_clamp = fp8_gemm_sm8x._clamp_m_keys_ids(m_keys, 8)
    ref_clamp = m_keys.clamp(-1, 8).int().reshape(-1)
    assert torch.equal(got_clamp, ref_clamp)
    if idx_dtype == torch.int64:
        assert got_clamp[:4].tolist() == [8, -1, 8, -1]


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_span_ids_matches_reference(idx_dtype):
    _skip_unless_sm8x()
    device = torch.device("cuda")
    for starts_l, ends_l in [
        ([0, 5, 5, 12], [5, 5, 12, 20]),
        ([2, 4, 9], [4, 4, 15]),
        ([0, 100], [3, 200]),
    ]:
        starts = torch.tensor(starts_l, dtype=idx_dtype, device=device)
        ends = torch.tensor(ends_l, dtype=idx_dtype, device=device)
        rows = 24
        got = fp8_gemm_sm8x._span_ids(starts, ends, rows)
        t = torch.arange(rows, dtype=idx_dtype, device=device)
        g = torch.searchsorted(starts, t, right=True).sub_(1)
        ref = torch.where(t < ends[g], g, -1).int()
        assert torch.equal(got, ref)


def test_fused_routing_cuda_graph_safe():
    _skip_unless_sm8x()
    device = torch.device("cuda")
    groups, rows, r = 64, 512, 64
    max_blocks = rows // r + groups
    starts = torch.linspace(0, rows, groups + 1, dtype=torch.int32, device=device)[:-1]
    ends = torch.linspace(0, rows, groups + 1, dtype=torch.int32, device=device)[1:]
    meta = torch.empty(1 + 2 * max_blocks, dtype=torch.int32, device=device)
    rowmap = torch.empty(max_blocks * r, dtype=torch.int32, device=device)
    # Warmup before capture
    fp8_gemm_sm8x._group_rows(starts, ends, rows, r, max_blocks, meta, rowmap)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fp8_gemm_sm8x._group_rows(starts, ends, rows, r, max_blocks, meta, rowmap)
    meta.zero_()
    rowmap.zero_()
    g.replay()
    torch.cuda.synchronize()
    ref_meta, ref_rowmap = _ref_group_rows(starts, ends, rows, r, max_blocks)
    assert torch.equal(meta, ref_meta)
    assert torch.equal(rowmap, ref_rowmap)


def test_fused_routing_empty_and_fallback():
    _skip_unless_sm8x()
    device = torch.device("cuda")
    # rows == 0 / m == 0 must not launch invalid grids and must match PyTorch reference.
    starts = torch.tensor([0, 0, 0], dtype=torch.int32, device=device)
    ends = torch.tensor([0, 0, 0], dtype=torch.int32, device=device)
    meta = torch.empty(1, dtype=torch.int32, device=device)
    rowmap = torch.empty(0, dtype=torch.int32, device=device)
    fp8_gemm_sm8x._group_rows(starts, ends, 0, 64, 0, meta, rowmap)
    assert meta.item() == 0
    assert fp8_gemm_sm8x._m_indptr_ids(starts, 0).numel() == 0
    assert fp8_gemm_sm8x._indptr_ids(starts, 0).numel() == 0
    assert (
        fp8_gemm_sm8x._masked_ids(
            torch.zeros(4, dtype=torch.int32, device=device), 4, 0
        ).numel()
        == 0
    )
    assert fp8_gemm_sm8x._span_ids(starts, ends, 0).numel() == 0
    assert (
        fp8_gemm_sm8x._clamp_m_keys_ids(
            torch.empty(0, dtype=torch.int32, device=device), 4
        ).numel()
        == 0
    )

    # groups == _FUSED_ROUTING_MAX_GROUPS (4096) exercises the max opt-in smem boundary.
    for groups in (4096, 4097):
        s = torch.zeros(groups, dtype=torch.int32, device=device)
        e = torch.zeros(groups, dtype=torch.int32, device=device)
        s[0], e[0] = 0, 70
        s[-1], e[-1] = 70, 140
        r = 64
        max_blocks = 140 // r + 8
        meta2 = torch.empty(1 + 2 * max_blocks, dtype=torch.int32, device=device)
        rowmap2 = torch.empty(max_blocks * r, dtype=torch.int32, device=device)
        fp8_gemm_sm8x._group_rows(s, e, 140, r, max_blocks, meta2, rowmap2)
        ref_meta, ref_rowmap = _ref_group_rows(s, e, 140, r, max_blocks)
        assert torch.equal(meta2, ref_meta)
        assert torch.equal(rowmap2, ref_rowmap)

        got_span = fp8_gemm_sm8x._span_ids(s, e, 140)
        t = torch.arange(140, dtype=torch.int32, device=device)
        g = torch.searchsorted(s, t, right=True).sub_(1)
        ref_span = torch.where(t < e[g], g, -1).int()
        assert torch.equal(got_span, ref_span)

        got_ip = fp8_gemm_sm8x._m_indptr_ids(e, 140)
        mono = torch.cummax(e.clamp(0, 140), 0).values
        ref_ip = torch.searchsorted(mono, t, right=True, out_int32=True).sub_(1)
        assert torch.equal(got_ip, ref_ip)


@pytest.mark.parametrize("mode", ["groupwise_m_indptr", "masked_m", "groupwise_m_keys"])
def test_run_fp8_routed_end_to_end(mode):
    _skip_unless_sm8x()
    torch.manual_seed(0)
    device = torch.device("cuda")
    batches, m, n, k = 8, 96, 128, 256
    a = (
        torch.randn((1 if mode != "masked_m" else batches, m, k), device=device) * 0.5
    ).to(torch.float8_e4m3fn)
    b = (torch.randn((batches, k, n), device=device) * 0.5).to(torch.float8_e4m3fn)
    scale_a = torch.tensor([0.75], dtype=torch.float32, device=device)
    scale_b = torch.ones((batches, 1, 1), dtype=torch.float32, device=device) * 0.5
    out = torch.full(
        (1 if mode != "masked_m" else batches, m, n),
        -123.0,
        dtype=torch.bfloat16,
        device=device,
    )

    if mode == "groupwise_m_indptr":
        m_indptr = torch.tensor(
            [0, 17, 17, 45, 45, 80, 96], dtype=torch.int32, device=device
        )
        fp8_gemm_sm8x._run_fp8(
            a, b[:6], scale_a, scale_b[:6], out, 64, False, m_indptr=m_indptr
        )
        for g in range(6):
            lo, hi = int(m_indptr[g]), int(m_indptr[g + 1])
            if hi > lo:
                ref = (a[0, lo:hi].float() @ b[g].float()) * (0.75 * 0.5)
                torch.testing.assert_close(
                    out[0, lo:hi].float(), ref, atol=2e-1, rtol=2e-2
                )
    elif mode == "masked_m":
        masked_m = torch.tensor(
            [0, 13, 64, 65, 96, 5, 37, 90], dtype=torch.int32, device=device
        )
        fp8_gemm_sm8x._run_fp8(
            a, b, scale_a, scale_b, out, 64, False, masked_m=masked_m
        )
        for i in range(batches):
            cnt = int(masked_m[i])
            if cnt > 0:
                ref = (a[i, :cnt].float() @ b[i].float()) * (0.75 * 0.5)
                torch.testing.assert_close(
                    out[i, :cnt].float(), ref, atol=2e-1, rtol=2e-2
                )
            if cnt < m:
                assert torch.all(out[i, cnt:] == -123.0)
    else:
        m_keys = torch.tensor(
            [-1, 0, 1, 8, 2] * 19 + [0], dtype=torch.int32, device=device
        )
        fp8_gemm_sm8x._run_fp8(
            a, b[:4], scale_a, scale_b[:4], out, 64, False, m_keys=m_keys
        )
        for row_idx, key in enumerate(m_keys.tolist()):
            if 0 <= key < 4:
                ref = (a[0, row_idx].float() @ b[key].float()) * (0.75 * 0.5)
                torch.testing.assert_close(
                    out[0, row_idx].float(), ref, atol=2e-1, rtol=2e-2
                )
            else:
                assert torch.all(out[0, row_idx] == -123.0)
