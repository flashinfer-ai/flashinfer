"""
Copyright (c) 2026 by FlashInfer team.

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

import gc

import pytest
import torch

import flashinfer
import flashinfer.attention._core as attention_core
import flashinfer.mla._batch_mla._backends._fa_common as mla_fa_common
import flashinfer.pod as pod_mod
from flashinfer.attention import BatchAttention
from flashinfer.mla import BatchMLAPagedAttentionWrapper
from flashinfer.mla._batch_mla._backends._fa_common import (
    _BatchMLAGeneratedFaMechanics,
)
from flashinfer.pod import BatchPODWithPagedKVCacheWrapper, PODWithPagedKVCacheWrapper
from flashinfer.sparse import (
    BlockSparseAttentionWrapper,
    VariableBlockSparseAttentionWrapper,
)


def _make_paged_decode_meta(
    batch: int,
    kv_len: int,
    page_size: int,
    num_pages: int,
    dev: torch.device,
    page_offset: int = 0,
):
    pages_per_req = (kv_len + page_size - 1) // page_size
    last_page = kv_len - (pages_per_req - 1) * page_size
    indptr = torch.arange(
        0, (batch + 1) * pages_per_req, pages_per_req, dtype=torch.int32, device=dev
    )
    indices = (
        torch.arange(batch * pages_per_req, dtype=torch.int32, device=dev) + page_offset
    ) % num_pages
    last_page_len = torch.full((batch,), last_page, dtype=torch.int32, device=dev)
    return indptr, indices, last_page_len


def _make_bsr_meta(
    num_qo_blocks: int,
    num_kv_blocks: int,
    stride: int,
    offset: int,
    dev: torch.device,
):
    indptr_list = [0]
    indices_list = []
    for row in range(num_qo_blocks):
        cols = [c for c in range(num_kv_blocks) if (c + offset) % stride == 0]
        if not cols:
            cols = [row % num_kv_blocks]
        indices_list.extend(cols)
        indptr_list.append(len(indices_list))
    return (
        torch.tensor(indptr_list, dtype=torch.int32, device=dev),
        torch.tensor(indices_list, dtype=torch.int32, device=dev),
    )


def test_double_buffer_allocation_across_planners():
    dev = torch.device("cuda:0")
    ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)

    # 1. PODWithPagedKVCacheWrapper
    pod = PODWithPagedKVCacheWrapper(ws, "NHD")
    assert len(pod._pin_memory_int_workspace_buffers) == 2
    assert len(pod._pin_memory_copy_events) == 2
    for buf in pod._pin_memory_int_workspace_buffers:
        assert buf.device.type == "cpu" and buf.is_pinned()
    assert (
        pod._pin_memory_int_workspace_buffer is pod._pin_memory_int_workspace_buffers[0]
    )

    new_int_ws = torch.empty(4 * 1024 * 1024, dtype=torch.uint8, device=dev)
    pod.reset_workspace_buffer(ws, new_int_ws)
    assert len(pod._pin_memory_int_workspace_buffers) == 2
    assert pod._pin_memory_int_workspace_buffers[0].shape == new_int_ws.shape

    # 2. BatchPODWithPagedKVCacheWrapper
    bpod = BatchPODWithPagedKVCacheWrapper(ws, "NHD")
    assert len(bpod._pin_memory_int_workspace_buffers_p) == 2
    assert len(bpod._pin_memory_int_workspace_buffers_d) == 2
    assert len(bpod._pin_memory_copy_events_p) == 2
    assert len(bpod._pin_memory_copy_events_d) == 2
    for buf in (
        bpod._pin_memory_int_workspace_buffers_p
        + bpod._pin_memory_int_workspace_buffers_d
    ):
        assert buf.device.type == "cpu" and buf.is_pinned()

    # 3. BlockSparseAttentionWrapper (default & cake)
    bs = BlockSparseAttentionWrapper(ws, backend="fa2")
    assert len(bs._pin_memory_int_workspace_buffers) == 2
    assert len(bs._pin_memory_copy_events) == 2
    for buf in bs._pin_memory_int_workspace_buffers:
        assert buf.device.type == "cpu" and buf.is_pinned()
    bs.reset_workspace_buffer(ws, new_int_ws)
    assert len(bs._pin_memory_int_workspace_buffers) == 2
    assert bs._pin_memory_int_workspace_buffers[0].shape == new_int_ws.shape

    bs_cake = BlockSparseAttentionWrapper(ws, backend="cake")
    assert len(bs_cake._pin_memory_int_workspace_buffers) == 1
    assert bs_cake._pin_memory_int_workspace_buffers[0].numel() == 0
    assert bs_cake._pin_memory_copy_events == []
    bs_cake.reset_workspace_buffer(ws, new_int_ws)
    assert len(bs_cake._pin_memory_int_workspace_buffers) == 1
    assert bs_cake._pin_memory_int_workspace_buffers[0].numel() == 0
    assert bs_cake._pin_memory_copy_events == []

    # 4. VariableBlockSparseAttentionWrapper
    vbs = VariableBlockSparseAttentionWrapper(ws, backend="fa2")
    assert len(vbs._pin_memory_int_workspace_buffers) == 2
    assert len(vbs._pin_memory_copy_events) == 2
    for buf in vbs._pin_memory_int_workspace_buffers:
        assert buf.device.type == "cpu" and buf.is_pinned()
    vbs.reset_workspace_buffer(ws, new_int_ws)
    assert len(vbs._pin_memory_int_workspace_buffers) == 2
    assert vbs._pin_memory_int_workspace_buffers[0].shape == new_int_ws.shape

    # 5. BatchAttention
    ba = BatchAttention(kv_layout="NHD", device="cuda:0")
    assert len(ba._page_locked_int_workspace_buffers) == 2
    assert len(ba._page_locked_copy_events) == 2
    for buf in ba._page_locked_int_workspace_buffers:
        assert buf.device.type == "cpu" and buf.is_pinned()
    assert (
        ba.page_locked_int_workspace_buffer is ba._page_locked_int_workspace_buffers[0]
    )

    # 6. BatchMLAPagedAttentionWrapper FA2/FA3 shared mechanics (lazy slot 1)
    mla_backend = _BatchMLAGeneratedFaMechanics(
        float_workspace_buffer=ws,
        use_cuda_graph=False,
        qo_indptr_buf=None,
        kv_indptr_buf=None,
        kv_indices_buf=None,
        kv_len_arr_buf=None,
    )
    assert len(mla_backend._pin_memory_int_workspace_buffers) == 2
    assert mla_backend._pin_memory_int_workspace_buffers[0] is not None
    assert mla_backend._pin_memory_int_workspace_buffers[0].is_pinned()
    assert mla_backend._pin_memory_int_workspace_buffers[1] is None
    assert len(mla_backend._pin_memory_copy_events) == 2
    assert (
        mla_backend._pin_memory_int_workspace_buffer
        is mla_backend._pin_memory_int_workspace_buffers[0]
    )


def test_pod_plan_async_double_buffer_overlap():
    dev = torch.device("cuda:0")
    num_qo_heads, num_kv_heads, head_dim, page_size = 16, 8, 128, 16
    num_pages = 512
    kv_cache = torch.randn(
        num_pages, 2, page_size, num_kv_heads, head_dim, dtype=torch.float16, device=dev
    )
    q_p = torch.randn(64, num_qo_heads, head_dim, dtype=torch.float16, device=dev)
    k_p = torch.randn(64, num_kv_heads, head_dim, dtype=torch.float16, device=dev)
    v_p = torch.randn(64, num_kv_heads, head_dim, dtype=torch.float16, device=dev)

    meta_a = _make_paged_decode_meta(8, 256, page_size, num_pages, dev, page_offset=0)
    meta_b = _make_paged_decode_meta(2, 32, page_size, num_pages, dev, page_offset=17)
    q_d_a = torch.randn(8, num_qo_heads, head_dim, dtype=torch.float16, device=dev)

    ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper = PODWithPagedKVCacheWrapper(ws, "NHD")

    wrapper.plan(
        *meta_a,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=torch.float16,
    )
    ref_p, ref_d = wrapper.run(q_p, k_p, v_p, q_d_a, kv_cache, causal_p=True)
    torch.cuda.synchronize()

    for _ in range(3):
        torch.cuda._sleep(200_000_000)
        wrapper.plan(
            *meta_a,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            q_data_type=torch.float16,
        )
        buf_a = wrapper._pin_memory_int_workspace_buffer
        out_p, out_d = wrapper.run(q_p, k_p, v_p, q_d_a, kv_cache, causal_p=True)
        wrapper.plan(
            *meta_b,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            q_data_type=torch.float16,
        )
        assert wrapper._pin_memory_int_workspace_buffer is not buf_a
        torch.cuda.synchronize()
        assert torch.allclose(out_p, ref_p, atol=1e-3, rtol=1e-3)
        assert torch.allclose(out_d, ref_d, atol=1e-3, rtol=1e-3)


def test_batch_pod_plan_async_double_buffer_overlap():
    dev = torch.device("cuda:0")
    num_qo_heads, num_kv_heads, head_dim, page_size = 16, 8, 128, 16
    num_pages = 512
    kv_cache_p = torch.randn(
        num_pages, 2, page_size, num_kv_heads, head_dim, dtype=torch.float16, device=dev
    )
    kv_cache_d = torch.randn(
        num_pages, 2, page_size, num_kv_heads, head_dim, dtype=torch.float16, device=dev
    )

    qo_indptr_p_a = torch.tensor([0, 32, 64], dtype=torch.int32, device=dev)
    kv_indptr_p_a, kv_indices_p_a, last_p_a = _make_paged_decode_meta(
        2, 128, page_size, num_pages, dev, page_offset=0
    )
    qo_indptr_d_a = torch.arange(0, 9, dtype=torch.int32, device=dev)
    kv_indptr_d_a, kv_indices_d_a, last_d_a = _make_paged_decode_meta(
        8, 128, page_size, num_pages, dev, page_offset=32
    )

    qo_indptr_p_b = torch.tensor([0, 16], dtype=torch.int32, device=dev)
    kv_indptr_p_b, kv_indices_p_b, last_p_b = _make_paged_decode_meta(
        1, 32, page_size, num_pages, dev, page_offset=9
    )
    qo_indptr_d_b = torch.arange(0, 3, dtype=torch.int32, device=dev)
    kv_indptr_d_b, kv_indices_d_b, last_d_b = _make_paged_decode_meta(
        2, 32, page_size, num_pages, dev, page_offset=19
    )

    q_p_a = torch.randn(64, num_qo_heads, head_dim, dtype=torch.float16, device=dev)
    q_d_a = torch.randn(8, num_qo_heads, head_dim, dtype=torch.float16, device=dev)

    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper = BatchPODWithPagedKVCacheWrapper(ws, "NHD")

    wrapper.plan(
        qo_indptr_p_a,
        kv_indptr_p_a,
        kv_indices_p_a,
        last_p_a,
        qo_indptr_d_a,
        kv_indptr_d_a,
        kv_indices_d_a,
        last_d_a,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=torch.float16,
    )
    ref_p, ref_d = wrapper.run(q_p_a, kv_cache_p, q_d_a, kv_cache_d, causal_p=True)
    torch.cuda.synchronize()

    for _ in range(3):
        torch.cuda._sleep(200_000_000)
        wrapper.plan(
            qo_indptr_p_a,
            kv_indptr_p_a,
            kv_indices_p_a,
            last_p_a,
            qo_indptr_d_a,
            kv_indptr_d_a,
            kv_indices_d_a,
            last_d_a,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            q_data_type=torch.float16,
        )
        buf_p_a = wrapper._pin_memory_int_workspace_buffer_p
        buf_d_a = wrapper._pin_memory_int_workspace_buffer_d
        out_p, out_d = wrapper.run(q_p_a, kv_cache_p, q_d_a, kv_cache_d, causal_p=True)
        wrapper.plan(
            qo_indptr_p_b,
            kv_indptr_p_b,
            kv_indices_p_b,
            last_p_b,
            qo_indptr_d_b,
            kv_indptr_d_b,
            kv_indices_d_b,
            last_d_b,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            q_data_type=torch.float16,
        )
        assert wrapper._pin_memory_int_workspace_buffer_p is not buf_p_a
        assert wrapper._pin_memory_int_workspace_buffer_d is not buf_d_a
        torch.cuda.synchronize()
        assert torch.allclose(out_p, ref_p, atol=1e-3, rtol=1e-3)
        assert torch.allclose(out_d, ref_d, atol=1e-3, rtol=1e-3)


def test_block_sparse_plan_async_double_buffer_overlap():
    dev = torch.device("cuda:0")
    num_qo_heads, num_kv_heads, head_dim = 16, 4, 128
    M, N, R, C = 128, 256, 16, 16
    num_qo_blocks, num_kv_blocks = M // R, N // C

    q = torch.randn(M, num_qo_heads, head_dim, dtype=torch.float16, device=dev)
    k = torch.randn(N, num_kv_heads, head_dim, dtype=torch.float16, device=dev)
    v = torch.randn(N, num_kv_heads, head_dim, dtype=torch.float16, device=dev)

    indptr_a, indices_a = _make_bsr_meta(num_qo_blocks, num_kv_blocks, 2, 0, dev)
    indptr_b, indices_b = _make_bsr_meta(num_qo_blocks, num_kv_blocks, 3, 1, dev)

    ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper = BlockSparseAttentionWrapper(ws, backend="fa2")

    wrapper.plan(
        indptr_a,
        indices_a,
        M,
        N,
        R,
        C,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        q_data_type=torch.float16,
    )
    assert wrapper._use_tensor_cores is True
    ref = wrapper.run(q, k, v)
    torch.cuda.synchronize()

    for _ in range(3):
        torch.cuda._sleep(200_000_000)
        wrapper.plan(
            indptr_a,
            indices_a,
            M,
            N,
            R,
            C,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            q_data_type=torch.float16,
        )
        buf_a = wrapper._pin_memory_int_workspace_buffer
        out = wrapper.run(q, k, v)
        wrapper.plan(
            indptr_b,
            indices_b,
            M,
            N,
            R,
            C,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            q_data_type=torch.float16,
        )
        assert wrapper._pin_memory_int_workspace_buffer is not buf_a
        torch.cuda.synchronize()
        assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def test_block_sparse_cuda_core_plan_async_double_buffer_overlap():
    """Exercise the non-compute-bound (CUDA-core decode) branch of BlockSparseAttentionWrapper."""
    dev = torch.device("cuda:0")
    num_qo_heads, num_kv_heads, head_dim = 4, 4, 128
    M, N, R, C = 16, 128, 1, 16
    num_qo_blocks, num_kv_blocks = M // R, N // C

    q = torch.randn(M, num_qo_heads, head_dim, dtype=torch.float16, device=dev)
    k = torch.randn(N, num_kv_heads, head_dim, dtype=torch.float16, device=dev)
    v = torch.randn(N, num_kv_heads, head_dim, dtype=torch.float16, device=dev)

    indptr_a, indices_a = _make_bsr_meta(num_qo_blocks, num_kv_blocks, 2, 0, dev)
    indptr_b, indices_b = _make_bsr_meta(num_qo_blocks, num_kv_blocks, 3, 1, dev)

    ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper = BlockSparseAttentionWrapper(ws, backend="fa2")

    wrapper.plan(
        indptr_a,
        indices_a,
        M,
        N,
        R,
        C,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        q_data_type=torch.float16,
    )
    assert wrapper._use_tensor_cores is False
    ref = wrapper.run(q, k, v)
    torch.cuda.synchronize()

    for _ in range(3):
        torch.cuda._sleep(200_000_000)
        wrapper.plan(
            indptr_a,
            indices_a,
            M,
            N,
            R,
            C,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            q_data_type=torch.float16,
        )
        buf_a = wrapper._pin_memory_int_workspace_buffer
        out = wrapper.run(q, k, v)
        wrapper.plan(
            indptr_b,
            indices_b,
            M,
            N,
            R,
            C,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            q_data_type=torch.float16,
        )
        assert wrapper._pin_memory_int_workspace_buffer is not buf_a
        torch.cuda.synchronize()
        assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def test_variable_block_sparse_plan_async_double_buffer_overlap():
    dev = torch.device("cuda:0")
    num_qo_heads, num_kv_heads, head_dim = 8, 2, 128
    block_row_sz = torch.tensor(
        [[16, 16, 16, 16], [16, 16, 16, 16]], dtype=torch.int32, device=dev
    )
    block_col_sz = torch.tensor(
        [[16, 16, 16, 16], [16, 16, 16, 16]], dtype=torch.int32, device=dev
    )
    M = int(block_row_sz[0].sum().item())
    N = int(block_col_sz[0].sum().item())

    q = torch.randn(num_qo_heads, M, head_dim, dtype=torch.float16, device=dev)
    k = torch.randn(num_kv_heads, N, head_dim, dtype=torch.float16, device=dev)
    v = torch.randn(num_kv_heads, N, head_dim, dtype=torch.float16, device=dev)

    mask_a = torch.tensor(
        [
            [[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]],
            [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1]],
        ],
        dtype=torch.bool,
        device=dev,
    )
    mask_b = torch.tensor(
        [
            [[0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 1], [1, 1, 0, 0]],
            [[0, 0, 1, 1], [1, 0, 0, 1], [1, 1, 0, 0], [0, 1, 1, 0]],
        ],
        dtype=torch.bool,
        device=dev,
    )

    ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper = VariableBlockSparseAttentionWrapper(ws, backend="fa2")

    wrapper.plan(
        mask_a,
        block_row_sz,
        block_col_sz,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        q_data_type=torch.float16,
    )
    ref = wrapper.run(q, k, v)
    torch.cuda.synchronize()

    for _ in range(3):
        torch.cuda._sleep(200_000_000)
        wrapper.plan(
            mask_a,
            block_row_sz,
            block_col_sz,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            q_data_type=torch.float16,
        )
        buf_a = wrapper._pin_memory_int_workspace_buffer
        out = wrapper.run(q, k, v)
        wrapper.plan(
            mask_b,
            block_row_sz,
            block_col_sz,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            q_data_type=torch.float16,
        )
        assert wrapper._pin_memory_int_workspace_buffer is not buf_a
        torch.cuda.synchronize()
        assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def test_batch_attention_plan_async_overlap_and_dealloc():
    dev = torch.device("cuda:0")
    num_qo_heads, num_kv_heads, head_dim, page_size = 16, 4, 64, 16
    num_pages = 512
    kv_cache = torch.randn(
        num_pages,
        2,
        page_size,
        num_kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=dev,
    )

    def _make_ba_meta(batch: int, q_len: int, kv_len: int, page_offset: int):
        pages_per_req = (kv_len + page_size - 1) // page_size
        qo_indptr = torch.arange(
            0, (batch + 1) * q_len, q_len, dtype=torch.int32, device=dev
        )
        kv_indptr = torch.arange(
            0, (batch + 1) * pages_per_req, pages_per_req, dtype=torch.int32, device=dev
        )
        kv_indices = (
            torch.arange(batch * pages_per_req, dtype=torch.int32, device=dev)
            + page_offset
        ) % num_pages
        kv_len_arr = torch.full((batch,), kv_len, dtype=torch.int32, device=dev)
        q = torch.randn(
            batch * q_len, num_qo_heads, head_dim, dtype=torch.bfloat16, device=dev
        )
        return q, (qo_indptr, kv_indptr, kv_indices, kv_len_arr)

    q_a, meta_a = _make_ba_meta(4, 16, 128, 0)
    _, meta_b = _make_ba_meta(2, 4, 32, 13)

    ba = BatchAttention(kv_layout="NHD", device="cuda:0")
    ba.plan(
        *meta_a,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        head_dim,
        page_size,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    ref, _ = ba.run(q_a, kv_cache)
    torch.cuda.synchronize()

    for _ in range(3):
        torch.cuda._sleep(100_000_000)
        ba.plan(
            *meta_a,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            head_dim,
            page_size,
            causal=True,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )
        buf_a = ba.page_locked_int_workspace_buffer
        out, _ = ba.run(q_a, kv_cache)
        ba.plan(
            *meta_b,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            head_dim,
            page_size,
            causal=True,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )
        assert ba.page_locked_int_workspace_buffer is not buf_a
        torch.cuda.synchronize()
        assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2)

    del ba
    gc.collect()


def test_mla_plan_async_double_buffer_overlap_and_dealloc():
    dev = torch.device("cuda:0")
    num_heads = 128
    head_dim_ckv, head_dim_kpe = 512, 64
    page_size = 1
    num_pages = 1024

    ckv = torch.randn(
        num_pages, page_size, head_dim_ckv, dtype=torch.float16, device=dev
    )
    kpe = torch.randn(
        num_pages, page_size, head_dim_kpe, dtype=torch.float16, device=dev
    )

    def _make_mla_batch(batch: int, q_len: int, kv_len: int, page_offset: int):
        qo_indptr = torch.arange(
            0, (batch + 1) * q_len, q_len, dtype=torch.int32, device=dev
        )
        kv_indptr = torch.arange(
            0, (batch + 1) * kv_len, kv_len, dtype=torch.int32, device=dev
        )
        kv_indices = (
            torch.arange(batch * kv_len, dtype=torch.int32, device=dev) + page_offset
        ) % num_pages
        kv_len_arr = torch.full((batch,), kv_len, dtype=torch.int32, device=dev)
        q_nope = torch.randn(
            batch * q_len, num_heads, head_dim_ckv, dtype=torch.float16, device=dev
        )
        q_pe = torch.randn(
            batch * q_len, num_heads, head_dim_kpe, dtype=torch.float16, device=dev
        )
        meta = flashinfer.mla.MLAPlanMetadata.csr(
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            kv_len_arr=kv_len_arr,
        )
        return q_nope, q_pe, meta

    q_nope_a, q_pe_a, meta_a = _make_mla_batch(4, 2, 128, 0)
    _, _, meta_b = _make_mla_batch(1, 1, 16, 23)

    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    wrapper = BatchMLAPagedAttentionWrapper(ws, backend="fa2")
    wrapper.plan(
        metadata=meta_a,
        num_heads=num_heads,
        head_dim_ckv=head_dim_ckv,
        head_dim_kpe=head_dim_kpe,
        page_size=page_size,
        causal=True,
        sm_scale=1.0 / ((head_dim_ckv + head_dim_kpe) ** 0.5),
        q_data_type=torch.float16,
        kv_data_type=torch.float16,
        query_layout="split",
        kv_cache_layout="split",
    )
    # Modern adapted modules copy via plan_with_staged_workspace_bytes; slot 1 stays lazy.
    assert wrapper._planned_backend._pin_memory_int_workspace_buffers[1] is None
    ref = wrapper.run(query=(q_nope_a, q_pe_a), kv_cache=(ckv, kpe))
    torch.cuda.synchronize()

    for _ in range(3):
        torch.cuda._sleep(200_000_000)
        wrapper.plan(
            metadata=meta_a,
            num_heads=num_heads,
            head_dim_ckv=head_dim_ckv,
            head_dim_kpe=head_dim_kpe,
            page_size=page_size,
            causal=True,
            sm_scale=1.0 / ((head_dim_ckv + head_dim_kpe) ** 0.5),
            q_data_type=torch.float16,
            kv_data_type=torch.float16,
            query_layout="split",
            kv_cache_layout="split",
        )
        out = wrapper.run(query=(q_nope_a, q_pe_a), kv_cache=(ckv, kpe))
        wrapper.plan(
            metadata=meta_b,
            num_heads=num_heads,
            head_dim_ckv=head_dim_ckv,
            head_dim_kpe=head_dim_kpe,
            page_size=page_size,
            causal=True,
            sm_scale=1.0 / ((head_dim_ckv + head_dim_kpe) ** 0.5),
            q_data_type=torch.float16,
            kv_data_type=torch.float16,
            query_layout="split",
            kv_cache_layout="split",
        )
        torch.cuda.synchronize()
        assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)

    # Deallocation while copy is in flight
    w = BatchMLAPagedAttentionWrapper(ws, backend="fa2")
    torch.cuda._sleep(200_000_000)
    w.plan(
        metadata=meta_a,
        num_heads=num_heads,
        head_dim_ckv=head_dim_ckv,
        head_dim_kpe=head_dim_kpe,
        page_size=page_size,
        causal=True,
        sm_scale=1.0 / ((head_dim_ckv + head_dim_kpe) ** 0.5),
        q_data_type=torch.float16,
        kv_data_type=torch.float16,
        query_layout="split",
        kv_cache_layout="split",
    )
    out = w.run(query=(q_nope_a, q_pe_a), kv_cache=(ckv, kpe))
    del w
    gc.collect()
    torch.cuda.synchronize()
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_mla_legacy_plan_double_buffer_rotation(monkeypatch, device):
    """Only legacy CUDA plans need to rotate the host workspace."""
    dev = torch.device(device)
    if dev.type == "cpu":
        # Model one two-SM cluster for the 128-head workload.
        monkeypatch.setattr(mla_fa_common, "get_device_sm_count", lambda device: 2)
    ws = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device=dev)
    mech = _BatchMLAGeneratedFaMechanics(
        backend="fa2",
        float_workspace_buffer=ws,
        use_cuda_graph=False,
        qo_indptr_buf=None,
        kv_indptr_buf=None,
        kv_indices_buf=None,
        kv_len_arr_buf=None,
    )
    seen_pin_bufs = []

    class _LegacyModule:
        def plan(self, float_ws, int_ws, pin_buf, *args):
            seen_pin_bufs.append(pin_buf)
            return torch.zeros(4, dtype=torch.int64)

    qo_indptr = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    kv_indptr = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    kv_indices = torch.tensor([0], dtype=torch.int32, device=dev)
    kv_len_arr = torch.tensor([1], dtype=torch.int32, device=dev)

    legacy_mod = _LegacyModule()
    for _ in range(3):
        mech._plan_generated_fa(
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            kv_len_arr=kv_len_arr,
            num_heads=128,
            head_dim_ckv=512,
            page_size=1,
            causal=True,
            sm_scale=0.1,
            q_data_type=torch.float16,
            kv_data_type=torch.float16,
            use_profiler=False,
            module_loader=lambda: legacy_mod,
        )

    assert len(seen_pin_bufs) == 3
    assert seen_pin_bufs[0] is mech._pin_memory_int_workspace_buffers[0]
    if dev.type == "cpu":
        assert not seen_pin_bufs[0].is_pinned()
        assert all(buf is seen_pin_bufs[0] for buf in seen_pin_bufs)
        assert mech._pin_memory_int_workspace_buffers[1] is None
        assert not mech._pin_memory_copy_events
        return
    assert seen_pin_bufs[1] is mech._pin_memory_int_workspace_buffers[1]
    assert seen_pin_bufs[1] is not seen_pin_bufs[0]
    assert seen_pin_bufs[1].is_pinned()
    assert seen_pin_bufs[2] is seen_pin_bufs[0]
    torch.cuda.synchronize()


class _SpyEvent:
    """Deterministic CUDA event double that stays pending until synchronized."""

    def __init__(self, log: list[tuple[str, int]], slot: int) -> None:
        self._log = log
        self._slot = slot
        self.pending = False
        self.record_count = 0
        self.sync_count = 0

    def query(self) -> bool:
        return not self.pending

    def record(self, stream=None) -> None:
        self.pending = True
        self.record_count += 1
        self._log.append(("record", self._slot))

    def synchronize(self) -> None:
        self.pending = False
        self.sync_count += 1
        self._log.append(("sync", self._slot))


def test_batch_attention_pending_event_sync_and_exception_cleanup(monkeypatch):
    """Deterministic CPU event-spy test for BatchAttention reuse, exception, and __del__."""
    log: list[tuple[str, int]] = []
    ev0, ev1 = _SpyEvent(log, 0), _SpyEvent(log, 1)
    buf0 = torch.empty((16,), dtype=torch.uint8)
    buf1 = torch.empty((16,), dtype=torch.uint8)
    should_fail = {"flag": False}

    class _FakeModule:
        def plan(self, float_ws, int_ws, pin_buf, *args):
            slot = 0 if pin_buf is buf0 else 1
            log.append(("plan", slot))
            if should_fail["flag"]:
                raise RuntimeError("simulated overflow after async H2D copy")
            return torch.zeros(4, dtype=torch.int64)

    fake_mod = _FakeModule()
    monkeypatch.setattr(
        attention_core, "get_holistic_attention_module", lambda *args: fake_mod
    )
    monkeypatch.setattr(
        attention_core,
        "get_holistic_attention_independent_module",
        lambda *args: fake_mod,
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: object())
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)

    ba = object.__new__(BatchAttention)
    ba._kv_layout = "NHD"
    ba._device = torch.device("cpu")
    ba.float_workspace_buffer = torch.empty((16,), dtype=torch.uint8)
    ba.int_workspace_buffer = torch.empty((16,), dtype=torch.uint8)
    ba._page_locked_int_workspace_buffers = [buf0, buf1]
    ba._page_locked_copy_events = [ev0, ev1]
    ba._page_locked_buffer_idx = 0
    ba.page_locked_int_workspace_buffer = buf0

    qo_indptr = torch.tensor([0, 1], dtype=torch.int32)
    kv_indptr = torch.tensor([0, 1], dtype=torch.int32)
    kv_indices = torch.tensor([0], dtype=torch.int32)
    kv_len_arr = torch.tensor([1], dtype=torch.int32)

    def _call_plan():
        ba.plan(
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_len_arr,
            num_qo_heads=4,
            num_kv_heads=4,
            head_dim_qk=64,
            head_dim_vo=64,
            page_size=16,
            causal=True,
        )

    # Call 1 (slot 0) and Call 2 (slot 1): rotate without syncing pending copies
    _call_plan()
    _call_plan()
    assert ev0.record_count == 1 and ev0.sync_count == 0
    assert ev1.record_count == 1 and ev1.sync_count == 0

    # Call 3 (slot 0): must synchronize pending ev0 before invoking native plan
    _call_plan()
    assert ev0.sync_count == 1
    assert log == [
        ("plan", 0),
        ("record", 0),
        ("plan", 1),
        ("record", 1),
        ("sync", 0),
        ("plan", 0),
        ("record", 0),
    ]

    # Call 4 (slot 1) raises after H2D copy: ev1 must still be recorded in finally
    should_fail["flag"] = True
    with pytest.raises(RuntimeError, match="simulated overflow"):
        _call_plan()
    assert ev1.sync_count == 1
    assert ev1.record_count == 2
    assert ev1.pending is True
    assert ba._page_locked_buffer_idx == 4

    # Subsequent reuse of slot 0 waits on pending ev0; __del__ waits on all pending events
    should_fail["flag"] = False
    _call_plan()
    assert ev0.sync_count == 2
    assert ev0.pending is True
    assert ev1.pending is True

    ba.__del__()
    assert ev0.pending is False and ev0.sync_count == 3
    assert ev1.pending is False and ev1.sync_count == 2


def test_pod_sparse_mla_pending_event_sync_reset_and_exception(monkeypatch):
    """Deterministic CPU event-spy test for POD, BlockSparse, VariableBlockSparse, MLA."""
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: object())
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)

    class _DummyCtx:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(torch.cuda, "device", lambda dev: _DummyCtx())

    # 1. PODWithPagedKVCacheWrapper: reuse wait, exception finally, reset_workspace_buffer
    pod_log: list[tuple[str, int]] = []
    p_ev0, p_ev1 = _SpyEvent(pod_log, 0), _SpyEvent(pod_log, 1)
    p_buf0 = torch.empty((16,), dtype=torch.uint8)
    p_buf1 = torch.empty((16,), dtype=torch.uint8)
    pod_fail = {"flag": False}

    class _FakePodMod:
        def plan(self, float_ws, int_ws, pin_buf, *args):
            pod_log.append(("plan", 0 if pin_buf is p_buf0 else 1))
            if pod_fail["flag"]:
                raise RuntimeError("pod plan failure")
            return torch.zeros(4, dtype=torch.int64)

    pod = object.__new__(PODWithPagedKVCacheWrapper)
    pod._kv_layout = "NHD"
    pod.device = torch.device("cpu")
    pod._float_workspace_buffer = torch.empty((16,), dtype=torch.uint8)
    pod._int_workspace_buffer = torch.empty((16,), dtype=torch.uint8)
    pod._pin_memory_int_workspace_buffers = [p_buf0, p_buf1]
    pod._pin_memory_copy_events = [p_ev0, p_ev1]
    pod._pin_buffer_idx = 0
    pod._pin_memory_int_workspace_buffer = p_buf0
    pod._use_cuda_graph = False
    pod._fixed_batch_size = 0
    pod._jit_module = _FakePodMod()

    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.tensor([0], dtype=torch.int32)
    last_page = torch.tensor([1], dtype=torch.int32)
    pod.plan(indptr, indices, last_page, 4, 4, 64, 16)
    pod.plan(indptr, indices, last_page, 4, 4, 64, 16)
    pod_fail["flag"] = True
    with pytest.raises(RuntimeError, match="pod plan failure"):
        pod.plan(indptr, indices, last_page, 4, 4, 64, 16)
    assert p_ev0.sync_count == 1 and p_ev0.record_count == 2 and p_ev0.pending is True
    assert p_ev1.pending is True

    # reset_workspace_buffer must synchronize both pending events before reallocating
    monkeypatch.setattr(
        pod_mod.torch,
        "empty",
        lambda shape, dtype=None, device=None, pin_memory=False: torch.zeros(
            shape, dtype=dtype
        ),
    )
    monkeypatch.setattr(
        torch.cuda, "Event", lambda enable_timing=False: _SpyEvent(pod_log, 99)
    )
    pod.reset_workspace_buffer(
        torch.zeros((16,), dtype=torch.uint8), torch.zeros((16,), dtype=torch.uint8)
    )
    assert p_ev0.pending is False and p_ev0.sync_count == 2
    assert p_ev1.pending is False and p_ev1.sync_count == 1
    monkeypatch.undo()

    # Re-apply lightweight CUDA mocks for MLA legacy exception + __del__ spy test
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: object())
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: _DummyCtx())
    monkeypatch.setattr(
        mla_fa_common, "_validate_fa_plan_workload", lambda *args, **kwargs: None
    )

    mla_log: list[tuple[str, int]] = []
    m_ev0, m_ev1 = _SpyEvent(mla_log, 0), _SpyEvent(mla_log, 1)
    m_buf0 = torch.empty((16,), dtype=torch.uint8)
    m_buf1 = torch.empty((16,), dtype=torch.uint8)
    mla_fail = {"flag": False}

    class _FakeLegacyMlaMod:
        def plan(self, float_ws, int_ws, pin_buf, *args):
            mla_log.append(("plan", 0 if pin_buf is m_buf0 else 1))
            if mla_fail["flag"]:
                raise RuntimeError("mla legacy plan failure")
            return torch.zeros(4, dtype=torch.int64)

    mech = object.__new__(_BatchMLAGeneratedFaMechanics)
    mech._backend = "fa2"
    mech.device = torch.device("cpu")
    mech._float_workspace_buffer = torch.empty((16,), dtype=torch.uint8)
    mech._int_workspace_buffer = torch.empty((16,), dtype=torch.uint8)
    mech._pin_memory_int_workspace_buffers = [m_buf0, m_buf1]
    mech._pin_memory_copy_events = [m_ev0, m_ev1]
    mech._pin_buffer_idx = 0
    mech._pin_memory_int_workspace_buffer = m_buf0
    mech._use_cuda_graph = False
    mech._qo_indptr_buf = None
    mech._kv_indptr_buf = None
    mech._kv_indices_buf = None
    mech._kv_len_arr_buf = None

    qo = torch.tensor([0, 1], dtype=torch.int32)
    kv_ind = torch.tensor([0, 1], dtype=torch.int32)
    kv_idx = torch.tensor([0], dtype=torch.int32)
    kv_len = torch.tensor([1], dtype=torch.int32)
    fake_mla = _FakeLegacyMlaMod()

    def _call_mla():
        mech._plan_generated_fa(
            qo_indptr=qo,
            kv_indptr=kv_ind,
            kv_indices=kv_idx,
            kv_len_arr=kv_len,
            num_heads=128,
            head_dim_ckv=512,
            page_size=1,
            causal=True,
            sm_scale=0.1,
            q_data_type=torch.float16,
            kv_data_type=torch.float16,
            use_profiler=False,
            module_loader=lambda: fake_mla,
        )

    _call_mla()
    mla_fail["flag"] = True
    with pytest.raises(RuntimeError, match="mla legacy plan failure"):
        _call_mla()
    assert m_ev0.pending is True and m_ev1.pending is True
    assert m_ev1.record_count == 1
    mech.__del__()
    assert m_ev0.pending is False and m_ev0.sync_count == 1
    assert m_ev1.pending is False and m_ev1.sync_count == 1

    # 3. BlockSparseAttentionWrapper & VariableBlockSparseAttentionWrapper:
    #    verify reset_workspace_buffer and __del__ wait on pending events
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, dtype=None, device=None, pin_memory=False: torch.zeros(
            shape, dtype=dtype
        ),
    )
    for cls in (BlockSparseAttentionWrapper, VariableBlockSparseAttentionWrapper):
        s_log: list[tuple[str, int]] = []
        s_ev0, s_ev1 = _SpyEvent(s_log, 0), _SpyEvent(s_log, 1)
        s_ev0.record()
        s_ev1.record()
        w = object.__new__(cls)
        w.device = torch.device("cpu")
        w._backend = "fa2"
        w._pin_memory_copy_events = [s_ev0, s_ev1]
        monkeypatch.setattr(
            torch.cuda, "Event", lambda enable_timing=False: _SpyEvent(s_log, 99)
        )
        w.reset_workspace_buffer(
            torch.zeros((16,), dtype=torch.uint8),
            torch.zeros((16,), dtype=torch.uint8),
        )
        assert s_ev0.pending is False and s_ev0.sync_count == 1
        assert s_ev1.pending is False and s_ev1.sync_count == 1

        for ev in w._pin_memory_copy_events:
            ev.record()
        w.__del__()
        assert all(
            not ev.pending and ev.sync_count == 1 for ev in w._pin_memory_copy_events
        )
