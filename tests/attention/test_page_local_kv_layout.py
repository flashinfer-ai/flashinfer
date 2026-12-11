"""Correctness and CUDA-graph tests for page-local ``[page][type][token]`` KV views.

Verifies FlashInfer's paged KV kernels when K/V (and MLA ckv/kpe) tensors are
non-contiguous strided views into a single page-local allocation whose page
stride exceeds ``page_size * token_stride`` and whose active page offsets exceed
4 GiB (``> 2^31`` BF16 elements), requiring 64-bit page-offset arithmetic.
"""

import math
from typing import Tuple

import pytest
import torch

import flashinfer
from flashinfer.utils import get_compute_capability, is_sm90a_supported

PAGE_BYTES = 2 * 1024 * 1024  # 2 MiB per page
NUM_PAGES = 2100  # 2100 * 2 MiB = 4.10 GiB (> 2^31 BF16 elements)
ACTIVE_PAGES = [2060, 2075, 2090, 2098]


@pytest.fixture(scope="module")
def page_local_pool():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    free_bytes, _ = torch.cuda.mem_get_info()
    needed_bytes = NUM_PAGES * PAGE_BYTES + 1024 * 1024 * 1024
    if free_bytes < needed_bytes:
        pytest.skip(
            f"Need >= {needed_bytes / (1024**3):.1f} GiB free VRAM for >4 GiB "
            f"page-local pool; only {free_bytes / (1024**3):.1f} GiB free"
        )
    pool = torch.zeros((NUM_PAGES, PAGE_BYTES), dtype=torch.uint8, device="cuda")
    yield pool
    del pool
    torch.cuda.empty_cache()


def _make_strided_view(
    pool: torch.Tensor,
    offset_bytes: int,
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    page_bytes: int = PAGE_BYTES,
) -> torch.Tensor:
    elem_bytes = dtype.itemsize
    assert offset_bytes % elem_bytes == 0
    assert page_bytes % elem_bytes == 0
    inner_strides = []
    acc = 1
    for dim in reversed(shape[1:]):
        inner_strides.append(acc)
        acc *= dim
    strides = (page_bytes // elem_bytes, *reversed(inner_strides))
    flat = pool.view(dtype).view(-1)
    return torch.as_strided(
        flat, shape, strides, storage_offset=offset_bytes // elem_bytes
    )


def _make_combined_5d_view(
    pool: torch.Tensor,
    k_offset_bytes: int,
    v_offset_bytes: int,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    kv_layout: str,
) -> torch.Tensor:
    elem_bytes = dtype.itemsize
    inner_shape = (
        (page_size, num_kv_heads, head_dim)
        if kv_layout == "NHD"
        else (num_kv_heads, page_size, head_dim)
    )
    kv_region_bytes = page_size * num_kv_heads * head_dim * elem_bytes
    assert v_offset_bytes - k_offset_bytes == kv_region_bytes
    inner_strides = []
    acc = 1
    for dim in reversed(inner_shape):
        inner_strides.append(acc)
        acc *= dim
    strides = (
        PAGE_BYTES // elem_bytes,
        kv_region_bytes // elem_bytes,
        *reversed(inner_strides),
    )
    shape = (NUM_PAGES, 2, *inner_shape)
    flat = pool.view(dtype).view(-1)
    return torch.as_strided(
        flat, shape, strides, storage_offset=k_offset_bytes // elem_bytes
    )


def _require_sm90():
    device = torch.device("cuda")
    if not is_sm90a_supported(device):
        cc = get_compute_capability(device)
        pytest.skip(f"FA3 requires SM90a support, got SM{cc[0]}{cc[1]}")


def _require_exact_sm90():
    cc = get_compute_capability(torch.device("cuda"))
    if cc != (9, 0):
        pytest.skip(f"Specialized SM90 kernel requires SM90, got SM{cc[0]}{cc[1]}")


def _populate_kv_views(
    k_view: torch.Tensor,
    v_view: torch.Tensor,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    k_shape = k_view.shape[1:]
    v_shape = v_view.shape[1:]
    k_ref = torch.empty((len(ACTIVE_PAGES), *k_shape), dtype=dtype, device="cuda")
    v_ref = torch.empty((len(ACTIVE_PAGES), *v_shape), dtype=dtype, device="cuda")
    for idx, pid in enumerate(ACTIVE_PAGES):
        if dtype == torch.float8_e4m3fn:
            kd = (torch.randn(k_shape, device="cuda") * 0.5).to(dtype)
            vd = (torch.randn(v_shape, device="cuda") * 0.5).to(dtype)
        else:
            kd = torch.randn(k_shape, dtype=dtype, device="cuda")
            vd = torch.randn(v_shape, dtype=dtype, device="cuda")
        k_view[pid].copy_(kd)
        v_view[pid].copy_(vd)
        k_ref[idx].copy_(kd)
        v_ref[idx].copy_(vd)
    return k_ref, v_ref


@pytest.mark.parametrize(
    "backend,use_tensor_cores",
    [("fa2", False), ("fa2", True), ("fa3", True)],
)
@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("combined_5d", [False, True])
def test_batch_decode_page_local(
    page_local_pool, backend, use_tensor_cores, kv_layout, combined_5d
):
    if backend == "fa3":
        _require_sm90()
    torch.manual_seed(42)
    batch_size, num_qo_heads, num_kv_heads, head_dim, page_size = 2, 8, 2, 128, 16
    shape = (
        (NUM_PAGES, page_size, num_kv_heads, head_dim)
        if kv_layout == "NHD"
        else (NUM_PAGES, num_kv_heads, page_size, head_dim)
    )
    region_bytes = page_size * num_kv_heads * head_dim * 2
    k_view = _make_strided_view(page_local_pool, 0, shape, torch.bfloat16)
    v_view = _make_strided_view(page_local_pool, region_bytes, shape, torch.bfloat16)
    k_ref, v_ref = _populate_kv_views(k_view, v_view, torch.bfloat16)

    q = torch.randn(
        batch_size, num_qo_heads, head_dim, dtype=torch.bfloat16, device="cuda"
    )
    kv_indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
    kv_indices = torch.tensor(ACTIVE_PAGES, dtype=torch.int32, device="cuda")
    kv_indices_ref = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
    kv_last_page_len = torch.tensor([16, 12], dtype=torch.int32, device="cuda")

    ws_strided = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_strided = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws_strided, kv_layout, use_tensor_cores=use_tensor_cores, backend=backend
    )
    w_strided.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    if combined_5d:
        kv_arg = _make_combined_5d_view(
            page_local_pool,
            0,
            region_bytes,
            page_size,
            num_kv_heads,
            head_dim,
            torch.bfloat16,
            kv_layout,
        )
    else:
        kv_arg = (k_view, v_view)
    out = w_strided.run(q, kv_arg)

    ws_ref = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_ref = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws_ref, kv_layout, use_tensor_cores=use_tensor_cores, backend=backend
    )
    w_ref.plan(
        kv_indptr,
        kv_indices_ref,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    ref = w_ref.run(q, (k_ref, v_ref))
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("backend", ["fa2", "fa3"])
@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
def test_batch_prefill_page_local(page_local_pool, backend, kv_layout):
    if backend == "fa3":
        _require_sm90()
    torch.manual_seed(42)
    num_qo_heads, num_kv_heads, head_dim, page_size = 8, 2, 128, 16
    shape = (
        (NUM_PAGES, page_size, num_kv_heads, head_dim)
        if kv_layout == "NHD"
        else (NUM_PAGES, num_kv_heads, page_size, head_dim)
    )
    region_bytes = page_size * num_kv_heads * head_dim * 2
    k_view = _make_strided_view(page_local_pool, 0, shape, torch.bfloat16)
    v_view = _make_strided_view(page_local_pool, region_bytes, shape, torch.bfloat16)
    k_ref, v_ref = _populate_kv_views(k_view, v_view, torch.bfloat16)

    q_indptr = torch.tensor([0, 3, 7], dtype=torch.int32, device="cuda")
    q = torch.randn(7, num_qo_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    kv_indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
    kv_indices = torch.tensor(ACTIVE_PAGES, dtype=torch.int32, device="cuda")
    kv_indices_ref = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
    kv_last_page_len = torch.tensor([16, 12], dtype=torch.int32, device="cuda")

    ws_strided = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_strided = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws_strided, kv_layout, backend=backend
    )
    w_strided.plan(
        q_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    out = w_strided.run(q, (k_view, v_view))

    ws_ref = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_ref = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws_ref, kv_layout, backend=backend
    )
    w_ref.plan(
        q_indptr,
        kv_indptr,
        kv_indices_ref,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    ref = w_ref.run(q, (k_ref, v_ref))
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("backend", ["fa2", "fa3"])
def test_batch_mla_page_local(page_local_pool, backend):
    if backend == "fa3":
        _require_sm90()
    torch.manual_seed(42)
    batch_size, num_heads, d_ckv, d_kpe, page_size = 2, 16, 512, 64, 16
    ckv_region_bytes = page_size * d_ckv * 2
    ckv_view = _make_strided_view(
        page_local_pool, 0, (NUM_PAGES, page_size, d_ckv), torch.bfloat16
    )
    kpe_view = _make_strided_view(
        page_local_pool, ckv_region_bytes, (NUM_PAGES, page_size, d_kpe), torch.bfloat16
    )
    ckv_ref, kpe_ref = _populate_kv_views(ckv_view, kpe_view, torch.bfloat16)

    q_nope = torch.randn(
        batch_size, num_heads, d_ckv, dtype=torch.bfloat16, device="cuda"
    )
    q_pe = torch.randn(
        batch_size, num_heads, d_kpe, dtype=torch.bfloat16, device="cuda"
    )
    q_indptr = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    kv_indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
    kv_indices = torch.tensor(ACTIVE_PAGES, dtype=torch.int32, device="cuda")
    kv_indices_ref = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
    kv_len_arr = torch.tensor([32, 28], dtype=torch.int32, device="cuda")
    sm_scale = 1.0 / math.sqrt(128 + d_kpe)

    ws_strided = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_strided = flashinfer.BatchMLAPagedAttentionWrapper(ws_strided, backend=backend)
    w_strided.plan(
        metadata=flashinfer.mla.MLAPlanMetadata.csr(
            qo_indptr=q_indptr,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            kv_len_arr=kv_len_arr,
        ),
        num_heads=num_heads,
        head_dim_ckv=d_ckv,
        head_dim_kpe=d_kpe,
        page_size=page_size,
        causal=True,
        sm_scale=sm_scale,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        query_layout="split",
        kv_cache_layout="split",
    )
    out = w_strided.run(query=(q_nope, q_pe), kv_cache=(ckv_view, kpe_view))

    ws_ref = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_ref = flashinfer.BatchMLAPagedAttentionWrapper(ws_ref, backend=backend)
    w_ref.plan(
        metadata=flashinfer.mla.MLAPlanMetadata.csr(
            qo_indptr=q_indptr,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices_ref,
            kv_len_arr=kv_len_arr,
        ),
        num_heads=num_heads,
        head_dim_ckv=d_ckv,
        head_dim_kpe=d_kpe,
        page_size=page_size,
        causal=True,
        sm_scale=sm_scale,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        query_layout="split",
        kv_cache_layout="split",
    )
    ref = w_ref.run(query=(q_nope, q_pe), kv_cache=(ckv_ref, kpe_ref))
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
def test_append_paged_kv_cache_page_local(page_local_pool, kv_layout):
    torch.manual_seed(42)
    num_kv_heads, head_dim, page_size = 2, 128, 16
    shape = (
        (NUM_PAGES, page_size, num_kv_heads, head_dim)
        if kv_layout == "NHD"
        else (NUM_PAGES, num_kv_heads, page_size, head_dim)
    )
    region_bytes = page_size * num_kv_heads * head_dim * 2
    k_view = _make_strided_view(page_local_pool, 0, shape, torch.bfloat16)
    v_view = _make_strided_view(page_local_pool, region_bytes, shape, torch.bfloat16)
    for pid in ACTIVE_PAGES:
        k_view[pid].zero_()
        v_view[pid].zero_()

    k_in = torch.randn(4, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    v_in = torch.randn(4, num_kv_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    batch_indices = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device="cuda")
    positions = torch.tensor([16, 17, 16, 17], dtype=torch.int32, device="cuda")
    kv_indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
    kv_indices = torch.tensor(ACTIVE_PAGES, dtype=torch.int32, device="cuda")
    kv_last_page_len = torch.tensor([2, 2], dtype=torch.int32, device="cuda")

    flashinfer.append_paged_kv_cache(
        k_in,
        v_in,
        batch_indices,
        positions,
        (k_view, v_view),
        kv_indices,
        kv_indptr,
        kv_last_page_len,
        kv_layout=kv_layout,
    )
    if kv_layout == "NHD":
        torch.testing.assert_close(
            k_view[ACTIVE_PAGES[1], 0:2], k_in[0:2], rtol=0, atol=0
        )
        torch.testing.assert_close(
            v_view[ACTIVE_PAGES[3], 0:2], v_in[2:4], rtol=0, atol=0
        )
    else:
        torch.testing.assert_close(
            k_view[ACTIVE_PAGES[1], :, 0:2].transpose(0, 1), k_in[0:2], rtol=0, atol=0
        )
        torch.testing.assert_close(
            v_view[ACTIVE_PAGES[3], :, 0:2].transpose(0, 1), v_in[2:4], rtol=0, atol=0
        )


def test_append_paged_mla_kv_cache_page_local(page_local_pool):
    torch.manual_seed(42)
    d_ckv, d_kpe, page_size = 512, 64, 16
    ckv_view = _make_strided_view(
        page_local_pool, 0, (NUM_PAGES, page_size, d_ckv), torch.bfloat16
    )
    kpe_view = _make_strided_view(
        page_local_pool,
        page_size * d_ckv * 2,
        (NUM_PAGES, page_size, d_kpe),
        torch.bfloat16,
    )
    for pid in ACTIVE_PAGES:
        ckv_view[pid].zero_()
        kpe_view[pid].zero_()

    c_in = torch.randn(4, d_ckv, dtype=torch.bfloat16, device="cuda")
    k_in = torch.randn(4, d_kpe, dtype=torch.bfloat16, device="cuda")
    batch_indices = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device="cuda")
    positions = torch.tensor([16, 17, 16, 17], dtype=torch.int32, device="cuda")
    kv_indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
    kv_indices = torch.tensor(ACTIVE_PAGES, dtype=torch.int32, device="cuda")
    kv_last_page_len = torch.tensor([2, 2], dtype=torch.int32, device="cuda")

    flashinfer.append_paged_mla_kv_cache(
        c_in,
        k_in,
        batch_indices,
        positions,
        ckv_view,
        kpe_view,
        kv_indices,
        kv_indptr,
        kv_last_page_len,
    )
    torch.testing.assert_close(
        ckv_view[ACTIVE_PAGES[1], 0:2], c_in[0:2], rtol=0, atol=0
    )
    torch.testing.assert_close(
        kpe_view[ACTIVE_PAGES[3], 0:2], k_in[2:4], rtol=0, atol=0
    )


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("different_kv_page_strides", [False, True])
def test_gqa_decode_fp8_sm90_page_local(
    page_local_pool, batch_size, different_kv_page_strides
):
    _require_exact_sm90()
    torch.manual_seed(42)
    q_len, num_qo_heads, num_kv_heads, head_dim, page_size = 6, 8, 1, 128, 16
    shape = (NUM_PAGES, page_size, num_kv_heads, head_dim)
    region_bytes = page_size * num_kv_heads * head_dim

    k_view = _make_strided_view(page_local_pool, 0, shape, torch.float8_e4m3fn)
    if different_kv_page_strides:
        # Place V in a second strided view with a different page stride (still 16B-aligned).
        v_stride_bytes = PAGE_BYTES - 1024
        v_view = _make_strided_view(
            page_local_pool,
            region_bytes,
            shape,
            torch.float8_e4m3fn,
            page_bytes=v_stride_bytes,
        )
    else:
        v_view = _make_strided_view(
            page_local_pool, region_bytes, shape, torch.float8_e4m3fn
        )

    k_ref, v_ref = _populate_kv_views(k_view, v_view, torch.float8_e4m3fn)

    q = (
        torch.randn(batch_size * q_len, num_qo_heads, head_dim, device="cuda") * 0.5
    ).to(torch.float8_e4m3fn)
    if batch_size == 1:
        q_indptr = torch.tensor([0, q_len], dtype=torch.int32, device="cuda")
        kv_indptr = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
        kv_indices = torch.tensor(ACTIVE_PAGES[:2], dtype=torch.int32, device="cuda")
        kv_indices_ref = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        kv_last_page_len = torch.tensor([12], dtype=torch.int32, device="cuda")
    else:
        q_indptr = torch.tensor([0, q_len, 2 * q_len], dtype=torch.int32, device="cuda")
        kv_indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
        kv_indices = torch.tensor(ACTIVE_PAGES, dtype=torch.int32, device="cuda")
        kv_indices_ref = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
        kv_last_page_len = torch.tensor([16, 12], dtype=torch.int32, device="cuda")

    ws_strided = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_strided = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws_strided, "NHD", backend="specialized"
    )
    w_strided.plan(
        q_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        causal=True,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=torch.bfloat16,
    )
    out = w_strided.run(q, (k_view, v_view))

    ws_ref = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_ref = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws_ref, "NHD", backend="specialized"
    )
    w_ref.plan(
        q_indptr,
        kv_indptr,
        kv_indices_ref,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        causal=True,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=torch.bfloat16,
    )
    ref = w_ref.run(q, (k_ref, v_ref))
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    "backend,use_tensor_cores",
    [("fa2", False), ("fa2", True), ("fa3", True)],
)
def test_batch_decode_page_local_cuda_graph(page_local_pool, backend, use_tensor_cores):
    if backend == "fa3":
        _require_sm90()
    torch.manual_seed(42)
    batch_size, num_qo_heads, num_kv_heads, head_dim, page_size = 2, 8, 2, 128, 16
    shape = (NUM_PAGES, page_size, num_kv_heads, head_dim)
    region_bytes = page_size * num_kv_heads * head_dim * 2
    k_view = _make_strided_view(page_local_pool, 0, shape, torch.bfloat16)
    v_view = _make_strided_view(page_local_pool, region_bytes, shape, torch.bfloat16)
    k_ref, v_ref = _populate_kv_views(k_view, v_view, torch.bfloat16)

    q = torch.randn(
        batch_size, num_qo_heads, head_dim, dtype=torch.bfloat16, device="cuda"
    )
    out = torch.empty_like(q)
    kv_indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
    kv_indices = torch.tensor(ACTIVE_PAGES, dtype=torch.int32, device="cuda")
    kv_indices_ref = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
    kv_last_page_len = torch.tensor([16, 12], dtype=torch.int32, device="cuda")

    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_graph = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws,
        "NHD",
        use_cuda_graph=True,
        paged_kv_indptr_buffer=kv_indptr,
        paged_kv_indices_buffer=kv_indices,
        paged_kv_last_page_len_buffer=kv_last_page_len,
        use_tensor_cores=use_tensor_cores,
        backend=backend,
    )
    w_graph.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )

    ws_ref = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_ref = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws_ref, "NHD", use_tensor_cores=use_tensor_cores, backend=backend
    )
    w_ref.plan(
        kv_indptr,
        kv_indices_ref,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        w_graph.run(q, (k_view, v_view), out=out)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        w_graph.run(q, (k_view, v_view), out=out)

    out.fill_(float("nan"))
    graph.replay()
    ref1 = w_ref.run(q, (k_ref, v_ref))
    torch.testing.assert_close(out, ref1, rtol=1e-2, atol=1e-2)

    # Update both query and page-local KV contents at stable addresses and replay.
    q.mul_(0.5)
    k_ref, v_ref = _populate_kv_views(k_view, v_view, torch.bfloat16)
    out.fill_(float("nan"))
    graph.replay()
    ref2 = w_ref.run(q, (k_ref, v_ref))
    torch.testing.assert_close(out, ref2, rtol=1e-2, atol=1e-2)


def test_batch_attention_page_local(page_local_pool):
    torch.manual_seed(42)
    batch_size, num_qo_heads, num_kv_heads, head_dim, page_size = 2, 8, 2, 128, 16
    shape = (NUM_PAGES, page_size, num_kv_heads, head_dim)
    region_bytes = page_size * num_kv_heads * head_dim * 2
    k_view = _make_strided_view(page_local_pool, 0, shape, torch.bfloat16)
    v_view = _make_strided_view(page_local_pool, region_bytes, shape, torch.bfloat16)
    k_ref, v_ref = _populate_kv_views(k_view, v_view, torch.bfloat16)

    q_indptr = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    q = torch.randn(
        batch_size, num_qo_heads, head_dim, dtype=torch.bfloat16, device="cuda"
    )
    kv_indptr = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
    kv_indices = torch.tensor(ACTIVE_PAGES, dtype=torch.int32, device="cuda")
    kv_indices_ref = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="cuda")
    kv_lens = torch.tensor([32, 28], dtype=torch.int32, device="cuda")

    w_strided = flashinfer.BatchAttention(kv_layout="NHD")
    w_strided.plan(
        q_indptr,
        kv_indptr,
        kv_indices,
        kv_lens,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        head_dim,
        page_size,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    if get_compute_capability(q.device)[0] == 12:
        pytest.xfail("SM120/121 persistent BatchAttention resource limit")
    out, _ = w_strided.run(q, (k_view, v_view))

    w_ref = flashinfer.BatchAttention(kv_layout="NHD")
    w_ref.plan(
        q_indptr,
        kv_indptr,
        kv_indices_ref,
        kv_lens,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        head_dim,
        page_size,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    ref, _ = w_ref.run(q, (k_ref, v_ref))
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
