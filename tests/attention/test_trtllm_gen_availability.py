# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for flashinfer.is_trtllm_fmha_supported against live trtllm-gen metadata."""

import pytest
import torch

import flashinfer
from flashinfer.utils import get_compute_capability

_IS_SM10X = torch.cuda.is_available() and get_compute_capability(
    torch.device("cuda")
) in ((10, 0), (10, 3), (10, 7))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_non_sm10x_gpu_reports_unsupported():
    if _IS_SM10X:
        pytest.skip("SM100/SM103/SM107 device supports trtllm-gen FMHA")
    ok, info = flashinfer.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        head_dim_qk=128,
        page_size=16,
        return_info=True,
    )
    assert ok is False
    assert "SM100, SM103, or SM107" in info


@pytest.mark.skipif(not _IS_SM10X, reason="trtllm-gen FMHA requires SM100/SM103/SM107")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
@pytest.mark.parametrize("page_size", [16, 32, 64])
def test_shipped_paged_decode_and_context_head_dims(dtype, head_dim, page_size):
    assert flashinfer.is_trtllm_fmha_supported(
        "decode", dtype, dtype, head_dim_qk=head_dim, page_size=page_size
    )
    assert flashinfer.is_trtllm_fmha_supported(
        "context", dtype, dtype, head_dim_qk=head_dim, page_size=page_size
    )


@pytest.mark.skipif(not _IS_SM10X, reason="trtllm-gen FMHA requires SM100/SM103/SM107")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("page_size", [16, 32, 64])
def test_unshipped_head_dims_issue_9900(dtype, page_size):
    # head_dim=80 ships paged context kernels, but no paged decode kernels.
    ok_dec_80, info_dec_80 = flashinfer.is_trtllm_fmha_supported(
        "decode",
        dtype,
        dtype,
        head_dim_qk=80,
        page_size=page_size,
        return_info=True,
    )
    assert ok_dec_80 is False
    assert "headDimQk=80" in info_dec_80

    # head_dim=80 ships paged context kernels on SM100/SM103 (SM107 context
    # requires oversized SMEM enabled on CUDA >= 13.4), and no paged decode
    # kernels on any SM10x arch.
    if get_compute_capability(torch.device("cuda")) in ((10, 0), (10, 3)):
        assert flashinfer.is_trtllm_fmha_supported(
            "context", dtype, dtype, head_dim_qk=80, page_size=page_size
        )

    # head_dim=96 and head_dim=32 have neither paged decode nor paged context cubins.
    for head_dim in (32, 96):
        for phase in ("decode", "context"):
            ok, info = flashinfer.is_trtllm_fmha_supported(
                phase,
                dtype,
                dtype,
                head_dim_qk=head_dim,
                page_size=page_size,
                return_info=True,
            )
            assert ok is False
            assert f"headDimQk={head_dim}" in info


@pytest.mark.skipif(not _IS_SM10X, reason="trtllm-gen FMHA requires SM100/SM103/SM107")
def test_edge_cases_do_not_throw_or_alias():
    # Non-multiple-of-8 head dim must not alias via (headDim >> 3).
    assert not flashinfer.is_trtllm_fmha_supported(
        "decode", torch.bfloat16, torch.bfloat16, head_dim_qk=68, page_size=16
    )
    # Non-power-of-2 page size must return False cleanly.
    assert not flashinfer.is_trtllm_fmha_supported(
        "decode", torch.bfloat16, torch.bfloat16, head_dim_qk=128, page_size=24
    )
    # Speculative decode (q_len_per_req > 1) on an unshipped head_dim must return
    # False cleanly without throwing in tile-size cost modeling.
    assert not flashinfer.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        head_dim_qk=96,
        page_size=16,
        q_len_per_req=4,
    )
    assert flashinfer.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        head_dim_qk=128,
        page_size=16,
        q_len_per_req=4,
    )
    # MLA decode (576/512) availability and head divisibility check.
    assert flashinfer.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        head_dim_qk=576,
        head_dim_v=512,
        page_size=64,
        num_qo_heads=128,
        num_kv_heads=1,
    )
    assert not flashinfer.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        head_dim_qk=576,
        head_dim_v=512,
        page_size=64,
        num_qo_heads=96,
        num_kv_heads=1,
    )
    # Oversized aggregate dimensions (batch_size * q_len_per_req * ceil(hq/16) > INT_MAX)
    # must not overflow selection arithmetic or divide by zero.
    assert flashinfer.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        head_dim_qk=576,
        head_dim_v=512,
        page_size=64,
        num_qo_heads=128,
        num_kv_heads=1,
        batch_size=65536,
        q_len_per_req=8192,
        max_kv_len=1024,
    )


@pytest.mark.skipif(not _IS_SM10X, reason="trtllm-gen FMHA requires SM100/SM103/SM107")
def test_availability_matches_paged_decode_launcher():
    device = torch.device("cuda")
    page_size = 16
    batch_size = 2
    num_qo_heads = 16
    num_kv_heads = 4
    seq_len = 32
    num_pages = batch_size * (seq_len // page_size)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    block_tables = torch.arange(num_pages, dtype=torch.int32, device=device).view(
        batch_size, -1
    )
    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)

    for head_dim in (128, 96):
        supported = flashinfer.is_trtllm_fmha_supported(
            "decode",
            torch.bfloat16,
            torch.bfloat16,
            head_dim_qk=head_dim,
            page_size=page_size,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
        )
        q = torch.randn(
            batch_size, num_qo_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        kv = torch.randn(
            num_pages,
            2,
            num_kv_heads,
            page_size,
            head_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        if supported:
            out = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                q,
                kv,
                workspace,
                block_tables,
                seq_lens,
                seq_len,
                backend="trtllm-gen",
            )
            assert out.shape == q.shape
        else:
            with pytest.raises(RuntimeError, match="Missing TRTLLM-GEN kernel"):
                flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                    q,
                    kv,
                    workspace,
                    block_tables,
                    seq_lens,
                    seq_len,
                    backend="trtllm-gen",
                )
