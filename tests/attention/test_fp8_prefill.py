"""
Copyright (c) 2024 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import pytest
import torch

import flashinfer
from flashinfer.utils import (
    get_compute_capability,
    get_shared_bytes_per_block_optin,
    log2e,
)


def head_dim_512_supported() -> bool:
    # FP8 FA2 head_dim > 256 uses the Ampere+ large-head path.
    return get_compute_capability(torch.device("cuda:0"))[0] >= 8


def skip_if_head_dim_unsupported(head_dim: int):
    if head_dim > 256 and not head_dim_512_supported():
        pytest.skip("FP8 FA2 head_dim > 256 is only supported on SM80 or newer")


@pytest.mark.parametrize("batch_size", [12, 17])
@pytest.mark.parametrize("qo_len", [1, 7, 53])
@pytest.mark.parametrize("kv_len", [54, 97])
@pytest.mark.parametrize("page_size", [1, 8, 16])
@pytest.mark.parametrize("num_kv_heads", [4])
@pytest.mark.parametrize("num_qo_heads", [4, 32])
@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
@pytest.mark.parametrize("kv_layout", ["HND", "NHD"])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_batch_prefill_with_paged_kv_cache_fp8_calibration_scale(
    batch_size,
    qo_len,
    kv_len,
    page_size,
    num_kv_heads,
    num_qo_heads,
    head_dim,
    kv_layout,
    dtype,
):
    skip_if_head_dim_unsupported(head_dim)
    torch.manual_seed(42)
    q = torch.randn(
        batch_size * qo_len, num_qo_heads, head_dim, dtype=torch.float16
    ).to(0)
    num_pages_per_seq = (kv_len + page_size - 1) // page_size
    total_num_pages = num_pages_per_seq * batch_size
    kv_data = (
        0.05
        * torch.randn(
            total_num_pages, 2, num_kv_heads, page_size, head_dim, dtype=torch.float16
        ).to(0)
        if kv_layout == "HND"
        else 0.05
        * torch.randn(
            total_num_pages, 2, page_size, num_kv_heads, head_dim, dtype=torch.float16
        ).to(0)
    )
    qo_indptr = torch.arange(0, batch_size + 1).to(0).int() * qo_len
    kv_indptr = torch.arange(0, batch_size + 1).to(0).int() * num_pages_per_seq
    kv_indices = torch.arange(0, total_num_pages).to(0).int()
    kv_last_page_len = torch.full(
        (batch_size,), (kv_len - 1) % page_size + 1, dtype=torch.int32
    ).to(0)

    workspace_buffer = torch.empty(32 * 1024 * 1024, dtype=torch.int8).to(0)
    wrapper_f16 = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace_buffer, kv_layout, backend="fa2"
    )
    wrapper_f16.plan(
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=torch.float16,
        kv_data_type=torch.float16,
    )
    o_fp16 = wrapper_f16.run(q, kv_data)
    k_data, v_data = torch.chunk(kv_data, 2, dim=1)
    k_scale = k_data.amax().item() / 256
    v_scale = v_data.amax().item() / 256

    k_fp8 = (k_data / k_scale).to(dtype)
    v_fp8 = (v_data / v_scale).to(dtype)
    kv_data_fp8 = torch.cat([k_fp8, v_fp8], dim=1)

    wrapper_f8 = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace_buffer, kv_layout, backend="fa2"
    )
    wrapper_f8.plan(
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=torch.float16,
        kv_data_type=dtype,
    )
    o_fp8 = wrapper_f8.run(
        q,
        kv_data_fp8.to(dtype),
        k_scale=k_scale,
        v_scale=v_scale,
    )

    torch.testing.assert_close(o_fp16, o_fp8, atol=1e-2, rtol=2e-1)


@pytest.mark.parametrize("batch_size", [12, 17])
@pytest.mark.parametrize("qo_len", [7, 53])
@pytest.mark.parametrize("kv_len", [54, 97])
@pytest.mark.parametrize("num_kv_heads", [4])
@pytest.mark.parametrize("num_qo_heads", [4, 32])
@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_batch_prefill_with_ragged_kv_cache_fp8(
    batch_size,
    qo_len,
    kv_len,
    num_kv_heads,
    num_qo_heads,
    head_dim,
    causal,
    dtype,
):
    skip_if_head_dim_unsupported(head_dim)
    # Validates the ragged FP8 KV dequant kernel path (BF16 repack for hd128/256,
    # in-loop dequant for the k64B hd64 case) against the equivalent 16-bit kernel
    # run on the *same* dequantized values -- so no dependence on k/v scale
    # plumbing (calibration scales are tested separately below).
    if qo_len > kv_len and causal:
        pytest.skip("qo_len > kv_len and causal is not supported")
    torch.manual_seed(42)
    q = torch.randn(
        batch_size * qo_len, num_qo_heads, head_dim, dtype=torch.float16
    ).to(0)
    k = torch.randn(
        batch_size * kv_len, num_kv_heads, head_dim, dtype=torch.float16
    ).to(0)
    v = torch.randn(
        batch_size * kv_len, num_kv_heads, head_dim, dtype=torch.float16
    ).to(0)
    qo_indptr = torch.arange(0, batch_size + 1).to(0).int() * qo_len
    kv_indptr = torch.arange(0, batch_size + 1).to(0).int() * kv_len

    # Quantize K/V to FP8 (values already fit the FP8 range; no scaling needed).
    k_fp8 = k.to(dtype)
    v_fp8 = v.to(dtype)

    workspace_buffer = torch.empty(32 * 1024 * 1024, dtype=torch.int8).to(0)
    # 16-bit reference on the dequantized FP8 values (same data, native path).
    wrapper_ref = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace_buffer, "NHD", backend="fa2"
    )
    wrapper_ref.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        causal=causal,
        q_data_type=torch.float16,
        kv_data_type=torch.float16,
    )
    o_ref = wrapper_ref.run(q, k_fp8.to(torch.float16), v_fp8.to(torch.float16))

    # FP8 KV path.
    wrapper_f8 = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace_buffer, "NHD", backend="fa2"
    )
    wrapper_f8.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        causal=causal,
        q_data_type=torch.float16,
        kv_data_type=dtype,
    )
    o_fp8 = wrapper_f8.run(q, k_fp8, v_fp8)

    torch.testing.assert_close(o_fp8.to(torch.float16), o_ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("batch_size", [12, 17])
@pytest.mark.parametrize("kv_len", [54, 97])
@pytest.mark.parametrize("page_size", [1, 8, 16])
@pytest.mark.parametrize("num_kv_heads", [4])
@pytest.mark.parametrize("num_qo_heads", [4, 32])
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("kv_layout", ["HND", "NHD"])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_batch_decode_with_prefill_with_paged_kv_cache(
    batch_size,
    kv_len,
    page_size,
    num_kv_heads,
    num_qo_heads,
    head_dim,
    kv_layout,
    dtype,
):
    torch.manual_seed(42)
    q = torch.randn(batch_size, num_qo_heads, head_dim, dtype=torch.float16).to(0)
    num_pages_per_seq = (kv_len + page_size - 1) // page_size
    total_num_pages = num_pages_per_seq * batch_size
    kv_data = (
        0.1
        * torch.randn(
            total_num_pages, 2, num_kv_heads, page_size, head_dim, dtype=torch.float16
        ).to(0)
        if kv_layout == "HND"
        else 0.1
        * torch.randn(
            total_num_pages, 2, page_size, num_kv_heads, head_dim, dtype=torch.float16
        ).to(0)
    ).to(dtype)
    qo_indptr = torch.arange(0, batch_size + 1).to(0).int()
    kv_indptr = torch.arange(0, batch_size + 1).to(0).int() * num_pages_per_seq
    kv_indices = torch.arange(0, total_num_pages).to(0).int()
    kv_last_page_len = torch.full(
        (batch_size,), (kv_len - 1) % page_size + 1, dtype=torch.int32
    ).to(0)

    workspace_buffer = torch.empty(32 * 1024 * 1024, dtype=torch.int8).to(0)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace_buffer, kv_layout, backend="fa2"
    )
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=torch.float16,
        kv_data_type=dtype,
    )
    o_fp8 = wrapper.run(q, kv_data)

    decode_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace_buffer, kv_layout, backend="fa2"
    )
    decode_wrapper.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=torch.float16,
        kv_data_type=dtype,
    )
    o_decode_fp8 = decode_wrapper.run(q, kv_data)

    torch.testing.assert_close(o_decode_fp8, o_fp8, atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# CTA_TILE_Q selection for FP8-KV head_dim=512 (gh #3843)
#
# FP8 h512 ragged/single prefill run on the non-VO-split SharedStorage; only
# the 2-Q x 2-KV-warp layout keeps its cross-warp merge buffer within the
# 101376B per-block limit of SM120/121-class GPUs at CTA_TILE_Q=32 (the 1x4
# layout needs 132176B and cannot launch there, and clamping to CTA_TILE_Q=16
# doubles the KV traversal).
# ---------------------------------------------------------------------------

_PLAN_INFO_CTA_TILE_Q_IDX = 3  # PrefillPlanInfo::ToVector layout (scheduler.cuh)


# 128: full Q tiles; 53: partial tail tile of 21 rows (the second Q-warp of
# the 2x2 layout gets a partial slice -- the failure mode of the old generic
# 2x2 layout removed in gh #523); 40: partial tail tile of 8 rows (the second
# Q-warp gets no rows).
@pytest.mark.parametrize("qo_len", [128, 53, 40])
def test_ragged_fp8_h512_long_q_keeps_cta32(qo_len):
    head_dim = 512
    skip_if_head_dim_unsupported(head_dim)
    torch.manual_seed(42)
    batch_size = 2
    kv_len = 128
    num_qo_heads = num_kv_heads = 4
    q = torch.randn(
        batch_size * qo_len, num_qo_heads, head_dim, dtype=torch.float16
    ).to(0)
    k = torch.randn(
        batch_size * kv_len, num_kv_heads, head_dim, dtype=torch.float16
    ).to(0)
    v = torch.randn(
        batch_size * kv_len, num_kv_heads, head_dim, dtype=torch.float16
    ).to(0)
    k_fp8 = k.to(torch.float8_e4m3fn)
    v_fp8 = v.to(torch.float8_e4m3fn)
    qo_indptr = torch.arange(0, batch_size + 1).to(0).int() * qo_len
    kv_indptr = torch.arange(0, batch_size + 1).to(0).int() * kv_len

    workspace_buffer = torch.empty(32 * 1024 * 1024, dtype=torch.int8).to(0)
    wrapper_ref = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace_buffer, "NHD", backend="fa2"
    )
    wrapper_ref.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        q_data_type=torch.float16,
        kv_data_type=torch.float16,
    )
    o_ref = wrapper_ref.run(q, k_fp8.to(torch.float16), v_fp8.to(torch.float16))

    wrapper_f8 = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace_buffer, "NHD", backend="fa2"
    )
    wrapper_f8.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        q_data_type=torch.float16,
        kv_data_type=torch.float8_e4m3fn,
    )
    # Long q must keep CTA_TILE_Q=32: 16 would double the KV traversal, and a
    # regression to the 1x4 layout at 32 fails to launch on 99KB-smem GPUs
    # ("Required shared memory (132176 bytes) exceeds ...").
    assert wrapper_f8._plan_info[_PLAN_INFO_CTA_TILE_Q_IDX] == 32
    o_fp8 = wrapper_f8.run(q, k_fp8, v_fp8)
    torch.testing.assert_close(o_fp8.to(torch.float16), o_ref, atol=1e-2, rtol=1e-2)


def test_paged_fp8_h512_long_q_keeps_cta32():
    head_dim = 512
    skip_if_head_dim_unsupported(head_dim)
    torch.manual_seed(42)
    batch_size = 2
    qo_len = kv_len = 128
    page_size = 16
    num_qo_heads = num_kv_heads = 4
    q = torch.randn(
        batch_size * qo_len, num_qo_heads, head_dim, dtype=torch.float16
    ).to(0)
    num_pages_per_seq = (kv_len + page_size - 1) // page_size
    total_num_pages = num_pages_per_seq * batch_size
    kv_data_fp8 = (
        torch.randn(
            total_num_pages, 2, page_size, num_kv_heads, head_dim, dtype=torch.float16
        )
        .to(0)
        .to(torch.float8_e4m3fn)
    )
    qo_indptr = torch.arange(0, batch_size + 1).to(0).int() * qo_len
    kv_indptr = torch.arange(0, batch_size + 1).to(0).int() * num_pages_per_seq
    kv_indices = torch.arange(0, total_num_pages).to(0).int()
    kv_last_page_len = torch.full(
        (batch_size,), (kv_len - 1) % page_size + 1, dtype=torch.int32
    ).to(0)

    workspace_buffer = torch.empty(32 * 1024 * 1024, dtype=torch.int8).to(0)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace_buffer, "NHD", backend="fa2"
    )
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=torch.float16,
        kv_data_type=torch.float8_e4m3fn,
    )
    assert wrapper._plan_info[_PLAN_INFO_CTA_TILE_Q_IDX] == 32
    o = wrapper.run(q, kv_data_fp8)
    assert torch.isfinite(o).all()


def test_single_prefill_fp8_h512_long_q():
    head_dim = 512
    skip_if_head_dim_unsupported(head_dim)
    torch.manual_seed(42)
    qo_len = 100  # 3 full CTA_TILE_Q=32 tiles plus a 4-row partial tile
    kv_len = 128
    num_qo_heads = num_kv_heads = 4
    q = torch.randn(qo_len, num_qo_heads, head_dim, dtype=torch.float16).to(0)
    k_fp8 = (
        torch.randn(kv_len, num_kv_heads, head_dim, dtype=torch.float16)
        .to(0)
        .to(torch.float8_e4m3fn)
    )
    v_fp8 = (
        torch.randn(kv_len, num_kv_heads, head_dim, dtype=torch.float16)
        .to(0)
        .to(torch.float8_e4m3fn)
    )
    o_ref = flashinfer.single_prefill_with_kv_cache(
        q, k_fp8.to(torch.float16), v_fp8.to(torch.float16)
    )
    o_fp8 = flashinfer.single_prefill_with_kv_cache(q, k_fp8, v_fp8)
    torch.testing.assert_close(o_fp8.to(torch.float16), o_ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("q_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "k_scale,v_scale",
    [(None, None), (1.0, 1.0), (0.25, None), (None, 0.5), (0.25, 0.5)],
)
def test_ragged_fp8_calibration_scales(q_dtype, kv_dtype, causal, k_scale, v_scale):
    # Regression for #4979: compare against the actual quantized values, so
    # quantization error cannot hide missing K/V calibration.
    torch.manual_seed(0)
    batch, qo_len, kv_len, heads, kv_heads, dim = 2, 53, 97, 8, 2, 128
    q = torch.randn(batch * qo_len, heads, dim, dtype=q_dtype, device="cuda")
    k = torch.randn(batch * kv_len, kv_heads, dim, device="cuda").to(kv_dtype)
    v = torch.randn(batch * kv_len, kv_heads, dim, device="cuda").to(kv_dtype)
    qo_indptr = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * qo_len
    kv_indptr = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * kv_len
    workspace = torch.empty(32 << 20, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace, "NHD", backend="fa2"
    )
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        heads,
        kv_heads,
        dim,
        causal=causal,
        q_data_type=q_dtype,
        kv_data_type=kv_dtype,
        logits_soft_cap=3.0,
    )
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:2], dtype=torch.float32, device="cuda")
    actual, actual_lse = wrapper.run(
        q, k, v, k_scale=k_scale, v_scale=v_scale, out=out, lse=lse, return_lse=True
    )
    assert actual.data_ptr() == out.data_ptr()
    assert actual_lse.data_ptr() == lse.data_ptr()

    q_ref = q.float().reshape(batch, qo_len, heads, dim).transpose(1, 2)
    k_ref = k.float().reshape(batch, kv_len, kv_heads, dim).transpose(1, 2)
    v_ref = v.float().reshape(batch, kv_len, kv_heads, dim).transpose(1, 2)
    k_ref = k_ref.repeat_interleave(heads // kv_heads, dim=1)
    v_ref = v_ref.repeat_interleave(heads // kv_heads, dim=1)
    logits = (q_ref @ k_ref.transpose(-1, -2)) * (
        (1.0 if k_scale is None else k_scale) / dim**0.5
    )
    logits = 3.0 * torch.tanh(logits / 3.0)
    if causal:
        mask = torch.arange(kv_len, device="cuda")[None, :] > (
            torch.arange(qo_len, device="cuda")[:, None] + kv_len - qo_len
        )
        logits.masked_fill_(mask, float("-inf"))
    expected = (logits.softmax(-1) @ v_ref) * (1.0 if v_scale is None else v_scale)
    expected = expected.transpose(1, 2).reshape_as(actual)
    # FlashInfer returns base-2 LSE; torch.logsumexp uses natural logarithms.
    expected_lse = logits.logsumexp(-1).transpose(1, 2).reshape_as(actual_lse) * log2e
    assert torch.isfinite(actual).all()
    assert torch.isfinite(actual_lse).all()
    torch.testing.assert_close(actual.float(), expected, atol=3e-3, rtol=1e-2)
    torch.testing.assert_close(actual_lse, expected_lse, atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------
# Long paged FP8-KV prefill vs. the same KV values stored as 16-bit
#
# Converting FP8 to bf16/fp16 is exact, so the FP8-KV kernel must produce the
# same output as the 16-bit-KV kernel fed with the dequantized cache. Long
# queries select CTA_TILE_Q=64 for head_dim 256 and 128 for head_dim 128. The
# launcher picks the kernel from shared-memory capacity: on ~100 KB-per-SM GPUs
# (SM120/121, SM86/89) head_dim 256 takes the dequantize-on-load path, while
# head_dim 128 and GPUs with more shared memory keep the repack path, so this
# test only covers the new path on those small-smem GPUs. There the new path
# runs the 16-bit-KV kernel's tiles, so the outputs must match bit for bit.
# Lengths and page sizes are chosen so that tiles end mid-page and mid-tile.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "qo_lens,kv_lens,page_size",
    [
        ([777], [777], 1),
        ([1333, 517], [3001, 1333], 16),
        ([2000], [2000], 7),
    ],
)
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.float16])
def test_long_paged_prefill_fp8_kv_matches_16bit_kv(
    qo_lens, kv_lens, page_size, head_dim, kv_dtype, q_dtype
):
    if (
        q_dtype == torch.bfloat16
        and get_compute_capability(torch.device("cuda:0"))[0] < 8
    ):
        pytest.skip("FA2 prefill with bf16 Q requires SM80 or newer")
    torch.manual_seed(0)
    num_qo_heads, num_kv_heads = 24, 4
    device = torch.device("cuda:0")
    num_pages = [(kv_len + page_size - 1) // page_size for kv_len in kv_lens]
    total_pages = sum(num_pages)

    q = torch.randn(sum(qo_lens), num_qo_heads, head_dim, dtype=q_dtype, device=device)
    kv_fp8 = torch.randn(
        total_pages,
        2,
        page_size,
        num_kv_heads,
        head_dim,
        dtype=torch.float16,
        device=device,
    ).to(kv_dtype)
    qo_indptr = torch.tensor([0, *qo_lens], device=device).cumsum(0).int()
    kv_indptr = torch.tensor([0, *num_pages], device=device).cumsum(0).int()
    kv_indices = torch.arange(total_pages, device=device, dtype=torch.int32)
    kv_last_page_len = torch.tensor(
        [(kv_len - 1) % page_size + 1 for kv_len in kv_lens],
        device=device,
        dtype=torch.int32,
    )

    def run(kv_cache: torch.Tensor) -> torch.Tensor:
        workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace, "NHD", backend="fa2"
        )
        wrapper.plan(
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            causal=True,
            q_data_type=q_dtype,
            kv_data_type=kv_cache.dtype,
        )
        return wrapper.run(q, kv_cache)

    o_fp8 = run(kv_fp8)
    o_16bit = run(kv_fp8.to(q_dtype))
    smem = get_shared_bytes_per_block_optin(device)
    dequant_on_load = head_dim == 256 and 96 * 1024 <= smem < 128 * 1024
    tol = 0 if dequant_on_load else 2e-3
    torch.testing.assert_close(o_fp8, o_16bit, atol=tol, rtol=tol)


if __name__ == "__main__":
    test_batch_prefill_with_paged_kv_cache_fp8_calibration_scale(
        12, 7, 54, 1, 4, 4, 128, "NHD", torch.float8_e5m2
    )
    test_batch_decode_with_prefill_with_paged_kv_cache(
        12, 54, 1, 4, 4, 128, "NHD", torch.float8_e5m2
    )
