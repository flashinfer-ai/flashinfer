import math
from functools import partial
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import flashinfer
import flashinfer.cudnn.decode as cudnn_decode
from flashinfer.cudnn.utils import (
    cudnn_frontend_frost_runtime_available,
    cudnn_frontend_serves_frost_decode,
)
from flashinfer.decode import _DECODE_AUTO_CUDNN_ENV
from flashinfer.utils import get_compute_capability


@pytest.fixture(autouse=True)
def _without_the_trtllm_gen_auto_route(monkeypatch):
    """These tests pin auto's cuDNN-versus-fa2 decode rule. On SM100 / SM103,
    auto runs trtllm-gen ahead of both wherever it serves the plan; that route is
    covered in test_sm10x_auto_trtllm_gen.py."""
    monkeypatch.setattr(
        flashinfer.decode, "_auto_decode_prefers_trtllm_gen", lambda **kw: False
    )


# The fallback (cubin) decode path is bf16-only and has no lse output; tests
# exercising fp16 or return_lse need the cuDNN graph backend.
requires_cudnn_graph = pytest.mark.skipif(
    not cudnn_decode.CUDNN_AVAILABLE,
    reason="requires the cudnn-frontend python package (cuDNN graph backend)",
)


def _build_paged_kv(batch_size, s_kv, page_size, num_kv_heads, head_dim, dtype, device):
    """Interleaved HND paged KV cache plus strided K/V views and block tables.

    Mirrors the layout used by test_cudnn_decode: pages of sequence ``i`` are
    ``[i * num_pages_per_seq, (i + 1) * num_pages_per_seq)``.
    """
    num_pages_per_seq = (s_kv + page_size - 1) // page_size
    total_num_pages = num_pages_per_seq * batch_size

    kv_cache_shape = (total_num_pages, 2, num_kv_heads, page_size, head_dim)
    kv_cache = torch.randn(size=kv_cache_shape, dtype=dtype).to(device)
    kv_cache = kv_cache.as_strided(
        kv_cache.shape,
        (
            2 * page_size * num_kv_heads * head_dim,
            page_size * num_kv_heads * head_dim,
            head_dim,
            num_kv_heads * head_dim,
            1,
        ),
    )
    strides = (
        2 * page_size * num_kv_heads * head_dim,
        head_dim,
        num_kv_heads * head_dim,
        1,
    )
    k_cache = kv_cache[:, 0, :, :, :].as_strided(
        (total_num_pages, num_kv_heads, page_size, head_dim), strides
    )
    v_cache = kv_cache[:, 1, :, :, :].as_strided(
        (total_num_pages, num_kv_heads, page_size, head_dim), strides
    )

    block_tables = torch.tensor(
        [
            [k + i * num_pages_per_seq for k in range(num_pages_per_seq)]
            for i in range(batch_size)
        ],
        dtype=torch.int,
        device=device,
    )
    return k_cache, v_cache, block_tables


def _decode_ref(
    q,
    k_cache,
    v_cache,
    block_tables,
    actual_seq_lens_kv,
    scale,
    *,
    q_len_per_req=1,
    window_left=-1,
    sinks=None,
):
    """fp32 torch decode reference; returns ``(out, lse)``.

    ``q`` has ``batch_size * q_len_per_req`` rows (one request's rows are
    consecutive). Row ``i`` of a request with ``kv_len`` keys sees keys
    ``0 .. kv_len - q_len_per_req + i`` (bottom-right causal; every key for
    ``q_len_per_req == 1``); ``window_left >= 0`` keeps the ``window_left``
    keys before that position plus the position itself; ``sinks[h]`` joins
    the softmax as one extra logit with a zero value row. ``lse`` is the
    base-2 log-sum-exp of the scaled scores (sink included), shape
    ``(rows, num_heads_qo)`` -- FlashInfer's LSE contract.
    """
    rows, num_heads_qo, head_dim = q.shape
    batch_size = rows // q_len_per_req
    num_kv_heads = k_cache.shape[1]
    d_vo = v_cache.shape[3]
    gqa_ratio = num_heads_qo // num_kv_heads

    out = torch.empty(rows, num_heads_qo, d_vo, dtype=torch.float32, device=q.device)
    lse = torch.empty(rows, num_heads_qo, dtype=torch.float32, device=q.device)
    for b in range(batch_size):
        kv_len = int(actual_seq_lens_kv.flatten()[b].item())
        pages = block_tables[b].to(torch.long)
        k_b = (
            k_cache[pages]
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, head_dim)[:, :kv_len]
            .float()
            .repeat_interleave(gqa_ratio, dim=0)
        )
        v_b = (
            v_cache[pages]
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, d_vo)[:, :kv_len]
            .float()
            .repeat_interleave(gqa_ratio, dim=0)
        )
        for i in range(q_len_per_req):
            r = b * q_len_per_req + i
            hi = kv_len - q_len_per_req + i + 1  # keys 0 .. hi-1 are visible
            lo = max(0, hi - 1 - window_left) if window_left >= 0 else 0
            scores = torch.einsum("hd,hld->hl", q[r].float(), k_b[:, lo:hi]) * scale
            if sinks is not None:
                scores = torch.cat([scores, sinks.float().view(-1, 1)], dim=-1)
            lse[r] = torch.logsumexp(scores, dim=-1) * math.log2(math.e)
            attn = torch.softmax(scores, dim=-1)
            if sinks is not None:
                attn = attn[:, :-1]
            out[r] = torch.einsum("hl,hld->hd", attn, v_b[:, lo:hi])
    return out, lse


def _run_cudnn_decode(
    q, k_cache, v_cache, block_tables, actual_seq_lens_kv, scale, **kwargs
):
    device = q.device
    batch_size, num_qo_heads, head_dim = q.shape
    page_size = k_cache.shape[2]
    s_kv = block_tables.shape[1] * page_size
    ragged_q = torch.arange(0, batch_size + 1, device=device) * (
        num_qo_heads * head_dim
    )
    workspace_buffer = torch.empty(128 * 1024 * 1024, dtype=torch.int8, device=device)
    return flashinfer.decode.cudnn_batch_decode_with_kv_cache(
        q,
        k_cache,
        v_cache,
        scale,
        workspace_buffer,
        max_sequence_kv=s_kv,
        actual_seq_lens_kv=actual_seq_lens_kv,
        block_tables=block_tables,
        batch_offsets_q=ragged_q,
        batch_offsets_o=ragged_q,
        **kwargs,
    )


def _dense_offset_case(q_len_per_req=1, packed=False, with_end=True):
    torch.manual_seed(14)
    b, h, hk, d, sk = 2, 8, 2, 128, 32
    q = torch.randn(
        b * q_len_per_req, 2 if packed else 1, h, d, device="cuda", dtype=torch.bfloat16
    )[:, 0]
    k, v, tables = _build_paged_kv(b, sk, 16, hk, d, q.dtype, q.device)
    lengths = torch.full((b, 1, 1, 1), sk, device=q.device, dtype=torch.int32)
    workspace = torch.empty(128 << 20, device=q.device, dtype=torch.uint8)
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    lse = torch.empty(b * q_len_per_req, h, device=q.device)
    offsets = {
        "batch_offsets_q": torch.arange(
            b + with_end, device=q.device, dtype=torch.int64
        )
        * (q_len_per_req * q.stride(0)),
        "batch_offsets_o": torch.arange(
            b + with_end, device=q.device, dtype=torch.int32
        )
        * (q_len_per_req * out.stride(0)),
    }

    def run():
        return cudnn_decode.cudnn_batch_decode_with_kv_cache(
            q,
            k,
            v,
            d**-0.5,
            workspace,
            max_sequence_kv=sk,
            actual_seq_lens_kv=lengths,
            block_tables=tables,
            q_len_per_req=q_len_per_req,
            out=out,
            lse=lse,
            return_lse=True,
            **offsets,
        )

    reference = _decode_ref(
        q, k, v, tables, lengths, d**-0.5, q_len_per_req=q_len_per_req
    )
    return run, offsets, out, lse, reference


@requires_cudnn_graph
@pytest.mark.parametrize("q_len_per_req", [1, 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cudnn_decode_without_block_tables(q_len_per_req, dtype):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("cuDNN SDPA requires SM80 or later")
    torch.manual_seed(61)
    b, h, hk, d, sk = 2, 8, 2, 128, 32
    q = torch.randn(b * q_len_per_req, h, d, device="cuda", dtype=dtype)
    k = torch.randn(b, hk, sk, d, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    lengths = torch.tensor([23, sk], device="cuda", dtype=torch.int32).reshape(
        b, 1, 1, 1
    )
    workspace = torch.empty(128 << 20, device="cuda", dtype=torch.uint8)
    out = torch.empty_like(q)
    lse = torch.empty(b * q_len_per_req, h, device="cuda")

    def run():
        return cudnn_decode.cudnn_batch_decode_with_kv_cache(
            q,
            k,
            v,
            d**-0.5,
            workspace,
            max_sequence_kv=sk,
            actual_seq_lens_kv=lengths,
            q_len_per_req=q_len_per_req,
            out=out,
            lse=lse,
            return_lse=True,
        )

    # The same dense KV buffers are one page per request in the reference.
    tables = torch.arange(b, device="cuda", dtype=torch.int32).reshape(b, 1)
    ref, stats = _decode_ref(
        q, k, v, tables, lengths, d**-0.5, q_len_per_req=q_len_per_req
    )
    run()
    torch.testing.assert_close(out.float(), ref, atol=0.015, rtol=0.015)
    torch.testing.assert_close(lse, stats, atol=0.003, rtol=0.003)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.fill_(torch.nan)
    lse.fill_(torch.nan)
    graph.replay()
    torch.testing.assert_close(out.float(), ref, atol=0.015, rtol=0.015)
    torch.testing.assert_close(lse, stats, atol=0.003, rtol=0.003)


@requires_cudnn_graph
@pytest.mark.parametrize("q_len_per_req", [1, 3])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("with_end", [False, True])
def test_cudnn_decode_dense_offsets_capture(q_len_per_req, packed, with_end):
    run, _, out, lse, (ref, stats) = _dense_offset_case(q_len_per_req, packed, with_end)
    run()
    torch.testing.assert_close(out.float(), ref, atol=0.015, rtol=0.015)
    torch.testing.assert_close(lse, stats, atol=0.003, rtol=0.003)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.fill_(torch.nan)
    lse.fill_(torch.nan)
    graph.replay()
    torch.testing.assert_close(out.float(), ref, atol=0.015, rtol=0.015)
    torch.testing.assert_close(lse, stats, atol=0.003, rtol=0.003)


@requires_cudnn_graph
@pytest.mark.parametrize("name", ["batch_offsets_q", "batch_offsets_o"])
@pytest.mark.parametrize("capture", [False, True])
def test_cudnn_decode_invalid_offsets_fail_on_device(name, capture):
    # A device assertion invalidates its CUDA context: isolate negative cases.
    code = """
import runpy, sys, torch
run, offsets, *_ = runpy.run_path(sys.argv[1])["_dense_offset_case"]()
run()
torch.cuda.synchronize()
if sys.argv[3] == "True":
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    offsets[sys.argv[2]][0] = 1
    graph.replay()
else:
    offsets[sys.argv[2]][0] = 1
    run()
torch.cuda.synchronize()
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(Path(__file__).resolve()), name, str(capture)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    log = result.stdout + result.stderr
    assert result.returncode != 0, log
    assert f"{name}: the cuDNN decode path only supports dense offsets" in log, log


@pytest.mark.parametrize("batch_size", [8, 16, 32])
@pytest.mark.parametrize("s_kv", [512, 8192])
@pytest.mark.parametrize("page_size", [16])
@pytest.mark.parametrize("num_kv_heads", [8])
@pytest.mark.parametrize("num_qo_heads", [32])
@pytest.mark.parametrize("is_cuda_graph_compatible", [True, False])
def test_cudnn_decode(
    batch_size,
    s_kv,
    page_size,
    num_kv_heads,
    num_qo_heads,
    is_cuda_graph_compatible,
):
    # test set up basics
    seed = 0
    torch.manual_seed(seed)
    device = "cuda:0"

    s_qo = 1
    head_dim = 128

    # Initialize Q tensor
    # Since the number of tokens is 1, batch size is the token count
    q = torch.randn(
        batch_size, num_qo_heads, head_dim, device=device, dtype=torch.bfloat16
    )

    # Initialize KV Cache
    num_pages_per_seq = (s_kv + page_size - 1) // page_size
    total_num_pages = num_pages_per_seq * batch_size

    kv_cache_shape = (total_num_pages, 2, num_kv_heads, page_size, head_dim)
    kv_cache = torch.randn(size=kv_cache_shape, dtype=torch.bfloat16).to(device)
    kv_cache = kv_cache.as_strided(
        kv_cache.shape,
        (
            2 * page_size * num_kv_heads * head_dim,
            page_size * num_kv_heads * head_dim,
            head_dim,
            num_kv_heads * head_dim,
            1,
        ),
    )
    k_cache_view = kv_cache[:, 0, :, :, :]
    v_cache_view = kv_cache[:, 1, :, :, :]

    v_cache = v_cache_view.as_strided(
        v_cache_view.shape,
        (2 * page_size * num_kv_heads * head_dim, head_dim, num_kv_heads * head_dim, 1),
    )
    k_cache = k_cache_view.as_strided(
        k_cache_view.shape,
        (2 * page_size * num_kv_heads * head_dim, head_dim, num_kv_heads * head_dim, 1),
    )

    # Now initialize the page tables
    block_tables = torch.tensor(
        [
            [k + i * num_pages_per_seq for k in range(num_pages_per_seq)]
            for i in range(batch_size)
        ],
        dtype=torch.int,
        device=device,
    )

    # Initialize scale
    scale = float(1.0 / (head_dim**0.5))

    # Actual sequence lengths (should be randomized across batches. )
    actual_seq_lens_kv = torch.randint(
        0, s_kv + 1, (batch_size, 1, 1, 1), dtype=torch.int32, device=device
    )

    ragged_q = torch.arange(0, batch_size + 1, device=device) * (
        num_qo_heads * head_dim
    )

    workspace_buffer_size = math.ceil(
        (
            batch_size * s_qo * num_qo_heads * head_dim * 4
            + batch_size * s_qo * num_qo_heads * 4
        )
        / (1024 * 1024)
    ) * (1024 * 1024)

    workspace_buffer_size = max(workspace_buffer_size, 128 * 1024 * 1024)

    workspace_buffer = torch.empty(
        workspace_buffer_size, dtype=torch.int8, device=device
    )

    output = flashinfer.decode.cudnn_batch_decode_with_kv_cache(
        q,
        k_cache,
        v_cache,
        scale,
        workspace_buffer,
        max_sequence_kv=s_kv,
        actual_seq_lens_kv=actual_seq_lens_kv,
        block_tables=block_tables,
        is_cuda_graph_compatible=is_cuda_graph_compatible,
        batch_offsets_q=ragged_q,
        batch_offsets_o=ragged_q,
    )

    actual_seq_lens_kv_device = actual_seq_lens_kv.to(device)

    kv_indptr = (
        torch.cat(
            [
                torch.tensor([0], device=device),
                torch.cumsum(
                    (actual_seq_lens_kv_device.flatten() + page_size - 1) // page_size,
                    dim=0,
                ),
            ]
        )
        .int()
        .to(device)
    )

    # kv_indices
    kv_indices = torch.zeros(kv_indptr[-1], device=device, dtype=torch.int32)
    for i in range(len(kv_indptr) - 1):
        start_idx = kv_indptr[i]
        end_idx = kv_indptr[i + 1]
        kv_indices[start_idx:end_idx] = torch.arange(
            i * num_pages_per_seq,
            i * num_pages_per_seq + (end_idx - start_idx),
            device=device,
        )

    # kv_last_page_len
    kv_last_page_len = (
        torch.where(
            actual_seq_lens_kv_device.flatten() % page_size == 0,
            torch.full((batch_size,), page_size, device=device),
            actual_seq_lens_kv_device.flatten() % page_size,
        )
        .int()
        .to(device)
    )

    # Workspace buffer
    workspace_buffer_ref = torch.empty(
        128 * 1024 * 1024, dtype=torch.int8, device=device
    )

    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace_buffer_ref, "HND")
    wrapper.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=torch.bfloat16,
    )

    output_ref = wrapper.run(q, kv_cache)

    torch.testing.assert_close(output, output_ref, rtol=1e-2, atol=1e-2)


@requires_cudnn_graph
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cudnn_decode_dtypes(dtype):
    """q.dtype must be honored: fp16 inputs vs an fp32 reference built from the
    same fp16 inputs (fails if fp16 buffers are silently reinterpreted as bf16)."""
    torch.manual_seed(0)
    device = "cuda:0"
    batch_size, s_kv, page_size = 8, 512, 16
    num_kv_heads, num_qo_heads, head_dim = 8, 32, 128

    q = torch.randn(batch_size, num_qo_heads, head_dim, device=device, dtype=dtype)
    k_cache, v_cache, block_tables = _build_paged_kv(
        batch_size, s_kv, page_size, num_kv_heads, head_dim, dtype, device
    )
    scale = float(1.0 / (head_dim**0.5))
    actual_seq_lens_kv = torch.randint(
        1, s_kv + 1, (batch_size, 1, 1, 1), dtype=torch.int32, device=device
    )

    output = _run_cudnn_decode(
        q, k_cache, v_cache, block_tables, actual_seq_lens_kv, scale
    )
    assert output.dtype == dtype

    out_ref, _ = _decode_ref(
        q, k_cache, v_cache, block_tables, actual_seq_lens_kv, scale
    )
    torch.testing.assert_close(output, out_ref.to(dtype), rtol=1e-2, atol=1e-2)


@requires_cudnn_graph
def test_cudnn_decode_return_lse():
    """return_lse=True returns (out, lse); out matches the return_lse=False
    output, and lse matches the base-2 logsumexp of the scaled scores."""
    torch.manual_seed(1)
    device = "cuda:0"
    batch_size, s_kv, page_size = 8, 512, 16
    num_kv_heads, num_qo_heads, head_dim = 8, 32, 128
    dtype = torch.bfloat16

    q = torch.randn(batch_size, num_qo_heads, head_dim, device=device, dtype=dtype)
    k_cache, v_cache, block_tables = _build_paged_kv(
        batch_size, s_kv, page_size, num_kv_heads, head_dim, dtype, device
    )
    scale = float(1.0 / (head_dim**0.5))
    actual_seq_lens_kv = torch.randint(
        1, s_kv + 1, (batch_size, 1, 1, 1), dtype=torch.int32, device=device
    )

    out_no_lse = _run_cudnn_decode(
        q, k_cache, v_cache, block_tables, actual_seq_lens_kv, scale
    )

    # Pre-allocated lse buffer must be used as-is.
    lse_buf = torch.full(
        (batch_size, num_qo_heads), float("nan"), device=device, dtype=torch.float32
    )
    out, lse = _run_cudnn_decode(
        q,
        k_cache,
        v_cache,
        block_tables,
        actual_seq_lens_kv,
        scale,
        return_lse=True,
        lse=lse_buf,
    )
    assert lse is lse_buf

    torch.testing.assert_close(out, out_no_lse)

    out_ref, lse_ref = _decode_ref(
        q, k_cache, v_cache, block_tables, actual_seq_lens_kv, scale
    )
    torch.testing.assert_close(out, out_ref.to(dtype), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, lse_ref, rtol=2e-2, atol=2e-2)

    # Internally-allocated lse path.
    out2, lse2 = _run_cudnn_decode(
        q, k_cache, v_cache, block_tables, actual_seq_lens_kv, scale, return_lse=True
    )
    torch.testing.assert_close(lse2, lse_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out2, out_no_lse)


@requires_cudnn_graph
def test_cudnn_decode_dtype_cache_no_collision():
    """Same-shape bf16 then fp16 calls must not share a cached graph."""
    torch.manual_seed(2)
    device = "cuda:0"
    batch_size, s_kv, page_size = 4, 256, 16
    num_kv_heads, num_qo_heads, head_dim = 4, 16, 128
    scale = float(1.0 / (head_dim**0.5))

    for dtype in (torch.bfloat16, torch.float16):
        q = torch.randn(batch_size, num_qo_heads, head_dim, device=device, dtype=dtype)
        k_cache, v_cache, block_tables = _build_paged_kv(
            batch_size, s_kv, page_size, num_kv_heads, head_dim, dtype, device
        )
        actual_seq_lens_kv = torch.randint(
            1, s_kv + 1, (batch_size, 1, 1, 1), dtype=torch.int32, device=device
        )
        output = _run_cudnn_decode(
            q, k_cache, v_cache, block_tables, actual_seq_lens_kv, scale
        )
        out_ref, _ = _decode_ref(
            q, k_cache, v_cache, block_tables, actual_seq_lens_kv, scale
        )
        torch.testing.assert_close(output, out_ref.to(dtype), rtol=1e-2, atol=1e-2)


def test_cudnn_decode_unsupported_dtype_raises():
    torch.manual_seed(3)
    device = "cuda:0"
    batch_size, s_kv, page_size = 2, 64, 16
    num_kv_heads, num_qo_heads, head_dim = 2, 4, 128

    q = torch.randn(
        batch_size, num_qo_heads, head_dim, device=device, dtype=torch.float32
    )
    k_cache, v_cache, block_tables = _build_paged_kv(
        batch_size, s_kv, page_size, num_kv_heads, head_dim, torch.float32, device
    )
    actual_seq_lens_kv = torch.full(
        (batch_size, 1, 1, 1), s_kv, dtype=torch.int32, device=device
    )
    with pytest.raises(ValueError, match=r"only supports torch\.float16"):
        _run_cudnn_decode(
            q,
            k_cache,
            v_cache,
            block_tables,
            actual_seq_lens_kv,
            float(1.0 / (head_dim**0.5)),
        )


@pytest.mark.parametrize("graph_compatible", [False, True])
def test_cudnn_decode_cubin_independent_kv_strides(monkeypatch, graph_compatible):
    if get_compute_capability(torch.device("cuda:0")) != (10, 0):
        pytest.skip("the fallback BF16 decode cubin targets sm_100a")
    monkeypatch.setattr(cudnn_decode, "CUDNN_AVAILABLE", False)
    torch.manual_seed(0)
    q = torch.randn(2, 8, 128, device="cuda", dtype=torch.bfloat16)
    k, v, tables = _build_paged_kv(2, 64, 16, 8, 128, q.dtype, q.device)
    # Leave one cache interleaved and pack the other. The old device setup
    # shared V's strides, while the host setup shared K's.
    if graph_compatible:
        v = v.contiguous()
    else:
        k = k.contiguous()
    lengths = torch.full((2, 1, 1, 1), 64, dtype=torch.int32, device=q.device)
    args = (q, k, v, tables, lengths, 128**-0.5)
    ref, _ = _decode_ref(*args)
    out = _run_cudnn_decode(*args, is_cuda_graph_compatible=graph_compatible)
    torch.testing.assert_close(out.float(), ref, atol=0.01, rtol=0.01)


def test_cudnn_decode_return_lse_requires_cudnn(monkeypatch):
    """The non-cuDNN cubin fallback has no lse output: raise NotImplementedError."""
    torch.manual_seed(4)
    device = "cuda:0"
    batch_size, s_kv, page_size = 2, 64, 16
    num_kv_heads, num_qo_heads, head_dim = 2, 4, 128

    q = torch.randn(
        batch_size, num_qo_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    k_cache, v_cache, block_tables = _build_paged_kv(
        batch_size, s_kv, page_size, num_kv_heads, head_dim, torch.bfloat16, device
    )
    actual_seq_lens_kv = torch.full(
        (batch_size, 1, 1, 1), s_kv, dtype=torch.int32, device=device
    )
    monkeypatch.setattr(cudnn_decode, "CUDNN_AVAILABLE", False)
    with pytest.raises(NotImplementedError, match="return_lse"):
        _run_cudnn_decode(
            q,
            k_cache,
            v_cache,
            block_tables,
            actual_seq_lens_kv,
            float(1.0 / (head_dim**0.5)),
            return_lse=True,
        )


def test_sdpa_decode_key_fn_discriminates_baked_attributes():
    """Attributes _build_decode_graph bakes into a graph must key the cache.

    Uses meta tensors (the key fn is pure Python, no GPU): v_cache shape /
    strides, block table width and aux int dtypes are all baked via
    tensor_like, so same-shape calls differing only in them must not share a
    graph.
    """
    b, h, d = 4, 16, 128
    page_size = 16
    pages_per_seq = 4
    num_pages = b * pages_per_seq

    def meta(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, device="meta", dtype=dtype)

    def make_kwargs(**overrides):
        kwargs = dict(
            q=meta(b, h, d),
            k_cache=meta(num_pages, h, page_size, d),
            v_cache=meta(num_pages, h, page_size, d),
            scale=1.0 / (d**0.5),
            max_sequence_kv=page_size * pages_per_seq,
            actual_seq_lens_kv=meta(b, 1, 1, 1, dtype=torch.int32),
            block_tables=meta(b, pages_per_seq, dtype=torch.int32),
        )
        kwargs.update(overrides)
        return kwargs

    base = cudnn_decode._sdpa_decode_key_fn(**make_kwargs())
    assert base == cudnn_decode._sdpa_decode_key_fn(**make_kwargs())

    variants = {
        "v_cache d_vo": make_kwargs(v_cache=meta(num_pages, h, page_size, d // 2)),
        "block table width": make_kwargs(
            block_tables=meta(b, 2 * pages_per_seq, dtype=torch.int32)
        ),
        "seq-lens dtype": make_kwargs(
            actual_seq_lens_kv=meta(b, 1, 1, 1, dtype=torch.int64)
        ),
        "kv strides": make_kwargs(
            k_cache=meta(num_pages, page_size, h, d).permute(0, 2, 1, 3),
            v_cache=meta(num_pages, page_size, h, d).permute(0, 2, 1, 3),
        ),
        # The mask is baked into the graph: multi-token rows add the
        # bottom-right causal diagonal, the window its left bound; the sink
        # tensor is a graph input.
        "q_len_per_req": make_kwargs(
            q=meta(b, h, 2, d), q_len_per_req=2, actual_seq_lens_q=None
        ),
        "window_left": make_kwargs(window_left=128),
        "sinks": make_kwargs(sinks=meta(1, h, 1, 1, dtype=torch.float32)),
    }
    for name, kwargs in variants.items():
        assert cudnn_decode._sdpa_decode_key_fn(**kwargs) != base, (
            f"cache key must change when {name} changes"
        )


def test_cudnn_decode_fp16_requires_cudnn(monkeypatch):
    """The non-cuDNN cubin fallback is bf16-only: fp16 must raise instead of
    being silently reinterpreted as bf16."""
    torch.manual_seed(5)
    device = "cuda:0"
    batch_size, s_kv, page_size = 2, 64, 16
    num_kv_heads, num_qo_heads, head_dim = 2, 4, 128

    q = torch.randn(
        batch_size, num_qo_heads, head_dim, device=device, dtype=torch.float16
    )
    k_cache, v_cache, block_tables = _build_paged_kv(
        batch_size, s_kv, page_size, num_kv_heads, head_dim, torch.float16, device
    )
    actual_seq_lens_kv = torch.full(
        (batch_size, 1, 1, 1), s_kv, dtype=torch.int32, device=device
    )
    monkeypatch.setattr(cudnn_decode, "CUDNN_AVAILABLE", False)
    with pytest.raises(NotImplementedError, match="bfloat16"):
        _run_cudnn_decode(
            q,
            k_cache,
            v_cache,
            block_tables,
            actual_seq_lens_kv,
            float(1.0 / (head_dim**0.5)),
        )


# --- BatchDecodeWithPagedKVCacheWrapper(backend="cudnn") -----------------------


def _wrapper_inputs(
    batch_size,
    s_kv,
    page_size,
    num_kv_heads,
    num_qo_heads,
    head_dim,
    dtype,
    kv_layout,
    device,
    q_len_per_req=1,
):
    """CSR paged-KV plan inputs + a 5-D paged cache in ``kv_layout`` + query
    (``batch_size * q_len_per_req`` rows, one request's rows consecutive)."""
    num_pages_per_seq = (s_kv + page_size - 1) // page_size
    total_num_pages = batch_size * num_pages_per_seq
    kv_lens = torch.randint(
        max(1, s_kv // 2), s_kv + 1, (batch_size,), dtype=torch.int32
    )
    kv_lens[0] = s_kv
    pages_per_seq = (kv_lens + page_size - 1) // page_size
    indptr = torch.zeros(batch_size + 1, dtype=torch.int32)
    indptr[1:] = torch.cumsum(pages_per_seq, 0)
    indices = torch.randperm(total_num_pages, dtype=torch.int32)[: int(indptr[-1])]
    last_page_len = kv_lens - (pages_per_seq - 1) * page_size
    if kv_layout == "HND":
        shape = (total_num_pages, 2, num_kv_heads, page_size, head_dim)
    else:
        shape = (total_num_pages, 2, page_size, num_kv_heads, head_dim)
    kv_cache = torch.randn(shape, dtype=dtype, device=device)
    q = torch.randn(
        batch_size * q_len_per_req, num_qo_heads, head_dim, dtype=dtype, device=device
    )
    return q, kv_cache, indptr.to(device), indices.to(device), last_page_len.to(device)


def _run_wrapper(
    backend,
    q,
    kv_cache,
    indptr,
    indices,
    last_page_len,
    page_size,
    num_kv_heads,
    num_qo_heads,
    head_dim,
    dtype,
    kv_layout,
    run_kwargs=None,
    **plan_kwargs,
):
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=q.device)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout, use_tensor_cores=(backend != "cudnn"), backend=backend
    )
    wrapper.plan(
        indptr,
        indices,
        last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
        **plan_kwargs,
    )
    return wrapper.run(q, kv_cache, return_lse=True, **(run_kwargs or {}))


@requires_cudnn_graph
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kv_layout", ["HND", "NHD"])
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("num_qo_heads,num_kv_heads", [(32, 8), (64, 4)])
def test_cudnn_wrapper_matches_fa2(
    dtype, kv_layout, page_size, num_qo_heads, num_kv_heads
):
    """backend='cudnn' on the paged-decode wrapper matches the fa2 tensor-core
    backend (output and base-2 LSE) for the same CSR plan inputs."""
    torch.manual_seed(0)
    device = "cuda:0"
    batch_size, s_kv, head_dim = 8, 2048, 128
    q, kv_cache, indptr, indices, last_page_len = _wrapper_inputs(
        batch_size,
        s_kv,
        page_size,
        num_kv_heads,
        num_qo_heads,
        head_dim,
        dtype,
        kv_layout,
        device,
    )
    args = (
        q,
        kv_cache,
        indptr,
        indices,
        last_page_len,
        page_size,
        num_kv_heads,
        num_qo_heads,
        head_dim,
        dtype,
        kv_layout,
    )
    out_ref, lse_ref = _run_wrapper("fa2", *args)
    out, lse = _run_wrapper("cudnn", *args)
    assert out.dtype == dtype and out.shape == out_ref.shape
    torch.testing.assert_close(out, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-2)


@requires_cudnn_graph
def test_cudnn_wrapper_replan_reuses_block_table_and_bucketed_max():
    """Consecutive plans with growing KV lengths inside one 1024-token bucket
    keep the same block-table buffer (and thus the same built cuDNN graph)."""
    torch.manual_seed(0)
    device = "cuda:0"
    dtype, kv_layout, page_size = torch.bfloat16, "HND", 16
    num_kv_heads, num_qo_heads, head_dim = 4, 32, 128
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout, backend="cudnn"
    )
    tables = []
    for s_kv in (1500, 1600, 2048):
        q, kv_cache, indptr, indices, last_page_len = _wrapper_inputs(
            4,
            s_kv,
            page_size,
            num_kv_heads,
            num_qo_heads,
            head_dim,
            dtype,
            kv_layout,
            device,
        )
        wrapper.plan(
            indptr,
            indices,
            last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            q_data_type=dtype,
            kv_data_type=dtype,
        )
        assert wrapper._max_kv_len == 2048
        tables.append(wrapper._block_tables.data_ptr())
        out = wrapper.run(q, kv_cache)
        ref = _run_wrapper(
            "fa2",
            q,
            kv_cache,
            indptr,
            indices,
            last_page_len,
            page_size,
            num_kv_heads,
            num_qo_heads,
            head_dim,
            dtype,
            kv_layout,
        )[0]
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
    assert len(set(tables)) == 1


@requires_cudnn_graph
def test_cudnn_wrapper_cuda_graph_with_user_block_tables():
    """CUDA-graph mode: capture once with a caller-owned block table, re-plan
    with new page indices / lengths, replay, and match fa2."""
    torch.manual_seed(0)
    device = "cuda:0"
    dtype, kv_layout, page_size = torch.bfloat16, "HND", 16
    batch_size, s_kv = 4, 1024
    num_kv_heads, num_qo_heads, head_dim = 4, 32, 128
    max_pages = s_kv // page_size
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    indptr_buf = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    indices_buf = torch.zeros(batch_size * max_pages, dtype=torch.int32, device=device)
    last_buf = torch.zeros(batch_size, dtype=torch.int32, device=device)
    block_tables = torch.zeros(batch_size, max_pages, dtype=torch.int32, device=device)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace,
        kv_layout,
        use_cuda_graph=True,
        backend="cudnn",
        paged_kv_indptr_buffer=indptr_buf,
        paged_kv_indices_buffer=indices_buf,
        paged_kv_last_page_len_buffer=last_buf,
    )

    def fill_block_tables(indptr, indices):
        block_tables.zero_()
        for i in range(batch_size):
            b, e = int(indptr[i]), int(indptr[i + 1])
            block_tables[i, : e - b] = indices[b:e]

    q, kv_cache, indptr, indices, last_page_len = _wrapper_inputs(
        batch_size,
        s_kv,
        page_size,
        num_kv_heads,
        num_qo_heads,
        head_dim,
        dtype,
        kv_layout,
        device,
    )
    fill_block_tables(indptr, indices)
    wrapper.plan(
        indptr,
        indices,
        last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
        block_tables=block_tables,
    )
    out = torch.empty_like(q)
    wrapper.run(q, kv_cache, out=out)  # warm-up builds the cuDNN graph outside capture
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        wrapper.run(q, kv_cache, out=out)

    for _ in range(2):
        q2, kv2, indptr, indices, last_page_len = _wrapper_inputs(
            batch_size,
            s_kv,
            page_size,
            num_kv_heads,
            num_qo_heads,
            head_dim,
            dtype,
            kv_layout,
            device,
        )
        q.copy_(q2)
        kv_cache.copy_(kv2)
        fill_block_tables(indptr, indices)
        wrapper.plan(
            indptr,
            indices,
            last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            q_data_type=dtype,
            kv_data_type=dtype,
            block_tables=block_tables,
        )
        g.replay()
        torch.cuda.synchronize()
        ref = _run_wrapper(
            "fa2",
            q,
            kv_cache,
            indptr,
            indices,
            last_page_len,
            page_size,
            num_kv_heads,
            num_qo_heads,
            head_dim,
            dtype,
            kv_layout,
        )[0]
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@requires_cudnn_graph
@pytest.mark.parametrize(
    "plan_kwargs",
    [
        dict(logits_soft_cap=30.0),
        dict(pos_encoding_mode="ROPE_LLAMA"),
        dict(kv_data_type=torch.float8_e4m3fn),
    ],
)
def test_cudnn_wrapper_rejects_unsupported(plan_kwargs):
    device = "cuda:0"
    dtype, page_size = torch.bfloat16, 16
    q, kv_cache, indptr, indices, last_page_len = _wrapper_inputs(
        4, 512, page_size, 4, 32, 128, dtype, "HND", device
    )
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, "HND", backend="cudnn"
    )
    kwargs = dict(q_data_type=dtype, kv_data_type=dtype)
    kwargs.update(plan_kwargs)
    with pytest.raises((NotImplementedError, ValueError)):
        wrapper.plan(indptr, indices, last_page_len, 32, 4, 128, page_size, **kwargs)


@requires_cudnn_graph
def test_cudnn_wrapper_rejects_malformed_sinks():
    """sinks must be a float32 (num_qo_heads,) tensor on q's device: a wrong
    shape or dtype is a ValueError before any graph is built."""
    device = "cuda:0"
    dtype, page_size = torch.bfloat16, 16
    q, kv_cache, indptr, indices, last_page_len = _wrapper_inputs(
        4, 512, page_size, 4, 32, 128, dtype, "HND", device
    )
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, "HND", backend="cudnn"
    )
    wrapper.plan(
        indptr,
        indices,
        last_page_len,
        32,
        4,
        128,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    with pytest.raises(ValueError):
        wrapper.run(q, kv_cache, sinks=torch.zeros(32, 1, device=device))
    with pytest.raises(ValueError):
        wrapper.run(q, kv_cache, sinks=torch.zeros(32, device=device, dtype=dtype))


@requires_cudnn_graph
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kv_layout", ["HND", "NHD"])
@pytest.mark.parametrize("packed_first", [True, False])
def test_cudnn_wrapper_packed_q_strides(dtype, kv_layout, packed_first):
    """A query sliced out of a packed QKV projection (batch stride > h*d) must
    agree with the reference like its contiguous copy, in either graph-cache
    population order (packed-Q graph first, or contiguous-Q graph first)."""
    torch.manual_seed(0)
    device = "cuda:0"
    batch_size, s_kv, page_size = 4, 128, 16
    num_kv_heads, num_qo_heads, head_dim = 4, 32, 128
    _, kv_cache, indptr, indices, last_page_len = _wrapper_inputs(
        batch_size,
        s_kv,
        page_size,
        num_kv_heads,
        num_qo_heads,
        head_dim,
        dtype,
        kv_layout,
        device,
    )
    packed = torch.randn(
        batch_size,
        (num_qo_heads + 2 * num_kv_heads) * head_dim,
        device=device,
        dtype=dtype,
    )
    q_packed = packed[:, : num_qo_heads * head_dim].view(
        batch_size, num_qo_heads, head_dim
    )
    assert not q_packed.is_contiguous()
    q_contig = q_packed.contiguous()

    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout, backend="cudnn"
    )
    wrapper.plan(
        indptr,
        indices,
        last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    order = (q_packed, q_contig) if packed_first else (q_contig, q_packed)
    results = [wrapper.run(q, kv_cache, return_lse=True) for q in order]
    (out_a, lse_a), (out_b, lse_b) = results
    torch.testing.assert_close(lse_a, lse_b, rtol=1e-4, atol=1e-4)

    out_ref, lse_ref = _run_wrapper(
        "fa2",
        q_contig,
        kv_cache,
        indptr,
        indices,
        last_page_len,
        page_size,
        num_kv_heads,
        num_qo_heads,
        head_dim,
        dtype,
        kv_layout,
    )
    # Some older cuDNN plans vary by a BF16 rounding step even when rerunning
    # identical inputs and strides (cudnn-frontend#1412). Check each layout
    # against the reference instead of requiring tighter cross-run agreement.
    for out, lse in results:
        torch.testing.assert_close(out, out_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-2)


def _mtp_args(
    dtype, kv_layout, q_len_per_req, num_qo_heads=32, num_kv_heads=8, head_dim=128
):
    torch.manual_seed(0)
    device = "cuda:0"
    batch_size, s_kv, page_size = 8, 2048, 16
    q, kv_cache, indptr, indices, last_page_len = _wrapper_inputs(
        batch_size,
        s_kv,
        page_size,
        num_kv_heads,
        num_qo_heads,
        head_dim,
        dtype,
        kv_layout,
        device,
        q_len_per_req=q_len_per_req,
    )
    return (
        q,
        kv_cache,
        indptr,
        indices,
        last_page_len,
        page_size,
        num_kv_heads,
        num_qo_heads,
        head_dim,
        dtype,
        kv_layout,
    )


@requires_cudnn_graph
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kv_layout", ["HND", "NHD"])
@pytest.mark.parametrize("q_len_per_req", [2, 4])
def test_cudnn_wrapper_mtp_matches_fa2(dtype, kv_layout, q_len_per_req):
    """q_len_per_req > 1 (speculative / MTP verification rows): the cudnn
    backend applies the bottom-right causal diagonal per request and matches
    fa2's tensor-core decode on output and base-2 LSE, row for row."""
    args = _mtp_args(dtype, kv_layout, q_len_per_req)
    out_ref, lse_ref = _run_wrapper("fa2", *args, q_len_per_req=q_len_per_req)
    out, lse = _run_wrapper("cudnn", *args, q_len_per_req=q_len_per_req)
    assert out.shape == (8 * q_len_per_req, 32, 128) and lse.shape == (
        8 * q_len_per_req,
        32,
    )
    torch.testing.assert_close(out, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-2)


@requires_cudnn_graph
@pytest.mark.parametrize("window_left", [64, 128])
@pytest.mark.parametrize("q_len_per_req", [1, 2])
def test_cudnn_wrapper_sliding_window_matches_fa2(window_left, q_len_per_req):
    """FlashInfer's window_left counts the keys before a row's diagonal
    position (the position itself is always visible); cuDNN's band bound
    counts the diagonal too, so the wrapper passes window_left + 1. An
    off-by-one on either side shows up against fa2 at these small windows."""
    args = _mtp_args(torch.bfloat16, "HND", q_len_per_req)
    kw = dict(q_len_per_req=q_len_per_req, window_left=window_left)
    out_ref, lse_ref = _run_wrapper("fa2", *args, **kw)
    out, lse = _run_wrapper("cudnn", *args, **kw)
    torch.testing.assert_close(out, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-2)


def _run_cudnn_or_skip_when_declined(feature, fn):
    """The cuDNN stacks differ in what their SDPA engines serve: the backend
    engine rejects an attention sink at s_q == 1, the FROST engines
    (cudnn-frontend 1.30+, enabled) serve it. A decline that names the
    feature is a skip; anything else is a failure."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 -- the frontend's error types vary
        if feature in str(exc).lower():
            pytest.skip(
                f"this cuDNN stack declines {feature} for this decode graph: "
                f"{type(exc).__name__}: {str(exc)[:200]}"
            )
        raise


@requires_cudnn_graph
@pytest.mark.parametrize(
    "num_qo_heads,num_kv_heads,head_dim", [(32, 8, 128), (64, 8, 64)]
)
@pytest.mark.parametrize("window_left", [-1, 128])
@pytest.mark.parametrize("q_len_per_req", [1, 2])
def test_cudnn_wrapper_sinks_match_reference(
    num_qo_heads, num_kv_heads, head_dim, window_left, q_len_per_req
):
    """Attention sinks (gpt-oss / Streaming-LLM): sinks[h] joins each row's
    softmax denominator as one extra logit with a zero value row, unscaled --
    FlashInfer's contract. Checked against the fp32 torch reference (output
    and base-2 LSE, the LSE including the sink), alone and with the sliding
    window (the gpt-oss decode graph: 64/8 heads at d=64) and with multi-token
    rows. The plain fa2 tensor-core module is not a reference here: it applies
    sinks only when built with the AttentionSink JIT variant. Skips where the
    cuDNN stack declines a sink at s_q == 1 (the backend engine); FROST-served
    stacks (cudnn-frontend 1.30+, engines enabled) run every case."""
    args = _mtp_args(
        torch.bfloat16, "HND", q_len_per_req, num_qo_heads, num_kv_heads, head_dim
    )
    q, kv_cache, indptr, indices, last_page_len, page_size = args[:6]
    device = q.device
    # Logits 6..10: large enough that the sink holds a visible share of the
    # softmax mass against 1k..2k unit-variance key scores (the no-sink
    # cross-check below needs the difference to show).
    sinks = torch.rand(num_qo_heads, device=device, dtype=torch.float32) * 4 + 6
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, "HND", backend="cudnn"
    )
    wrapper.plan(
        indptr,
        indices,
        last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        q_len_per_req=q_len_per_req,
        window_left=window_left,
    )
    out, lse = _run_cudnn_or_skip_when_declined(
        "sink", lambda: wrapper.run(q, kv_cache, sinks=sinks, return_lse=True)
    )
    batch_size = indptr.numel() - 1
    out_ref, lse_ref = _decode_ref(
        q,
        kv_cache[:, 0],
        kv_cache[:, 1],
        wrapper._block_tables,
        wrapper._kv_lens_buffer[:batch_size],
        1.0 / math.sqrt(head_dim),
        q_len_per_req=q_len_per_req,
        window_left=window_left,
        sinks=sinks,
    )
    torch.testing.assert_close(out.float(), out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-2)
    # The sink must have taken part: without it the same graph gives a
    # different row wherever the sink logit competes with the keys.
    out_nosink, _ = _decode_ref(
        q,
        kv_cache[:, 0],
        kv_cache[:, 1],
        wrapper._block_tables,
        wrapper._kv_lens_buffer[:batch_size],
        1.0 / math.sqrt(head_dim),
        q_len_per_req=q_len_per_req,
        window_left=window_left,
    )
    assert (out_ref - out_nosink).abs().max().item() > 5e-2


@requires_cudnn_graph
def test_cudnn_decode_standalone_q_len_per_req_matches_wrapper():
    """cudnn_batch_decode_with_kv_cache(q_len_per_req=2) takes q as
    (batch * 2, H, D) consecutive rows, returns (batch * 2, H, D) and
    (batch * 2, H), and equals the wrapper's cudnn backend on the same plan
    (block table, KV lengths and declared maximum taken from the wrapper)."""
    dtype, kv_layout, q_len_per_req = torch.bfloat16, "HND", 2
    args = _mtp_args(dtype, kv_layout, q_len_per_req)
    q, kv_cache, indptr, indices, last_page_len, page_size = args[:6]
    num_kv_heads, num_qo_heads, head_dim = args[6:9]
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=q.device)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout, backend="cudnn"
    )
    wrapper.plan(
        indptr,
        indices,
        last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
        q_len_per_req=q_len_per_req,
    )
    out_w, lse_w = wrapper.run(q, kv_cache, return_lse=True)
    batch_size = indptr.numel() - 1
    k_cache, v_cache = kv_cache[:, 0], kv_cache[:, 1]
    out, lse = cudnn_decode.cudnn_batch_decode_with_kv_cache(
        q,
        k_cache,
        v_cache,
        1.0 / math.sqrt(head_dim),
        workspace,
        max_sequence_kv=wrapper._max_kv_len,
        actual_seq_lens_kv=wrapper._kv_lens_buffer[:batch_size].view(
            batch_size, 1, 1, 1
        ),
        block_tables=wrapper._block_tables,
        return_lse=True,
        q_len_per_req=q_len_per_req,
    )
    assert out.shape == (batch_size * q_len_per_req, num_qo_heads, head_dim)
    assert lse.shape == (batch_size * q_len_per_req, num_qo_heads)
    torch.testing.assert_close(out, out_w, rtol=0, atol=0)
    torch.testing.assert_close(lse, lse_w, rtol=0, atol=0)
    with pytest.raises(ValueError):
        cudnn_decode.cudnn_batch_decode_with_kv_cache(
            q[:-1],
            k_cache,
            v_cache,
            1.0 / math.sqrt(head_dim),
            workspace,
            max_sequence_kv=wrapper._max_kv_len,
            actual_seq_lens_kv=wrapper._kv_lens_buffer[:batch_size].view(
                batch_size, 1, 1, 1
            ),
            block_tables=wrapper._block_tables,
            q_len_per_req=q_len_per_req,
        )


# ------------------------------------------------------------- backend="auto" -> cudnn


def _sm100_class():
    return get_compute_capability(torch.device("cuda:0")) in ((10, 0), (10, 3))


def _plan_auto(
    dtype=torch.bfloat16,
    kv_layout="HND",
    num_qo_heads=64,
    num_kv_heads=8,
    head_dim=128,
    batch_size=8,
    page_size=16,
    q_len_per_req=4,
    use_tensor_cores=True,
    **plan_kwargs,
):
    """Plan a backend="auto" decode wrapper; the defaults (64/8 at b=8 with
    four query rows: 32 rows per CTA, 64 CTAs) sit inside the auto rule's
    cudnn envelope. Returns (wrapper, run args)."""
    torch.manual_seed(0)
    device = "cuda:0"
    q, kv_cache, indptr, indices, last_page_len = _wrapper_inputs(
        batch_size,
        2048,
        page_size,
        num_kv_heads,
        num_qo_heads,
        head_dim,
        dtype,
        kv_layout,
        device,
        q_len_per_req=q_len_per_req,
    )
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout, use_tensor_cores=use_tensor_cores, backend="auto"
    )
    assert wrapper.resolved_backend != "cudnn"
    wrapper.plan(
        indptr,
        indices,
        last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
        q_len_per_req=q_len_per_req,
        **plan_kwargs,
    )
    args = (
        q,
        kv_cache,
        indptr,
        indices,
        last_page_len,
        page_size,
        num_kv_heads,
        num_qo_heads,
        head_dim,
        dtype,
        kv_layout,
    )
    return wrapper, args


def _lead_plan_name(wrapper):
    """The cuDNN plan the prepared graph runs: a FROST engine's name starts with
    ``sdpa_fwd`` (``sdpa_fwd_prefill_sm100[...]``), a backend engine's with ``eng``."""
    graph = wrapper._cudnn_prepared.graph
    return graph.get_plan_name_at_index(getattr(graph, "_plan_index", 0))


def _auto_cudnn_available():
    """Whether the no-flag auto rule can resolve to cudnn here: an SM100 / SM103
    GPU, cudnn-frontend 1.30+, and a CuTe DSL its FROST engines accept."""
    cc = get_compute_capability(torch.device("cuda:0"))
    return (
        cudnn_frontend_serves_frost_decode(cc)
        and cudnn_frontend_frost_runtime_available()
    )


def _reference(args, q_len_per_req):
    return _run_wrapper("fa2", *args, q_len_per_req=q_len_per_req)


def test_auto_backend_keeps_fa2_on_an_older_frontend(monkeypatch):
    """auto routes to cudnn only when the installed cudnn-frontend's default
    SM100 engine serves paged decode (1.30+): an older frontend runs the
    backend engine, ~8x slower than fa2 on multi-token rows."""
    monkeypatch.delenv(_DECODE_AUTO_CUDNN_ENV, raising=False)
    monkeypatch.setattr(
        flashinfer.decode, "cudnn_frontend_serves_frost_decode", lambda cc: False
    )
    wrapper, _ = _plan_auto()
    assert wrapper.resolved_backend in ("fa2", "fa3")


def test_auto_backend_override_zero_keeps_fa2(monkeypatch):
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "0")
    wrapper, _ = _plan_auto()
    assert wrapper.resolved_backend in ("fa2", "fa3")


@requires_cudnn_graph
@pytest.mark.parametrize(
    "num_qo_heads,num_kv_heads,batch_size,q_len_per_req",
    [(64, 8, 8, 4), (64, 4, 16, 2)],
)
@pytest.mark.parametrize("kv_layout", ["HND", "NHD"])
def test_auto_backend_forced_cudnn_matches_fa2(
    monkeypatch, kv_layout, num_qo_heads, num_kv_heads, batch_size, q_len_per_req
):
    """FLASHINFER_DECODE_AUTO_CUDNN=1 applies the auto rule on any frontend: on
    SM100 the wrapper resolves to cudnn for multi-token rows, also without
    use_tensor_cores, and matches fa2."""
    if not _sm100_class():
        pytest.skip("auto -> cudnn is an SM100 / SM103 rule")
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    wrapper, args = _plan_auto(
        kv_layout=kv_layout,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        batch_size=batch_size,
        q_len_per_req=q_len_per_req,
        use_tensor_cores=False,
    )
    assert wrapper.resolved_backend == "cudnn"
    out, lse = wrapper.run(args[0], args[1], return_lse=True)
    out_ref, lse_ref = _reference(args, q_len_per_req)
    torch.testing.assert_close(out, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-2)


@requires_cudnn_graph
def test_auto_backend_replan_across_the_envelope_switches_backends(monkeypatch):
    """The choice is per plan(): one wrapper goes cudnn (four rows) -> fa2 (one
    row) -> cudnn as the planned q_len_per_req crosses the envelope, and the
    cudnn side rebinds its per-batch KV-length storage as the batch grows and
    shrinks."""
    if not _sm100_class():
        pytest.skip("auto -> cudnn is an SM100 / SM103 rule")
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    wrapper, args = _plan_auto()
    assert wrapper.resolved_backend == "cudnn"
    out_first = wrapper.run(args[0], args[1])
    q, kv_cache, indptr, indices, last_page_len = _wrapper_inputs(
        8, 2048, 16, 8, 64, 128, torch.bfloat16, "HND", "cuda:0"
    )
    wrapper.plan(
        indptr, indices, last_page_len, 64, 8, 128, 16, q_data_type=torch.bfloat16
    )
    assert wrapper.resolved_backend in ("fa2", "fa3")
    assert wrapper.run(q, kv_cache).shape == (8, 64, 128)
    indptr, indices, last_page_len = args[2:5]
    wrapper.plan(
        indptr,
        indices,
        last_page_len,
        64,
        8,
        128,
        16,
        q_data_type=torch.bfloat16,
        q_len_per_req=4,
    )
    assert wrapper.resolved_backend == "cudnn"
    torch.testing.assert_close(wrapper.run(args[0], args[1]), out_first)

    # Auto initially allocates only the first batch's KV-length storage.
    # Growing must rebind its view, and shrinking must trim the retained buffer.
    for batch_size in (16, 8):
        q, kv_cache, indptr, indices, last_page_len = _wrapper_inputs(
            batch_size, 2048, 16, 8, 64, 128, torch.bfloat16, "HND", "cuda:0", 4
        )
        wrapper.plan(
            indptr,
            indices,
            last_page_len,
            64,
            8,
            128,
            16,
            q_data_type=q.dtype,
            q_len_per_req=4,
        )
        assert wrapper.resolved_backend == "cudnn"
        actual, lse = wrapper.run(q, kv_cache, return_lse=True)
        ref, ref_lse = _run_wrapper(
            "fa2",
            q,
            kv_cache,
            indptr,
            indices,
            last_page_len,
            16,
            8,
            64,
            128,
            q.dtype,
            "HND",
            q_len_per_req=4,
        )
        torch.testing.assert_close(actual, ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(lse, ref_lse, rtol=1e-3, atol=1e-2)


@requires_cudnn_graph
@pytest.mark.parametrize(
    "changes",
    [
        dict(q_len_per_req=1),  # single-token decode: backend engine, mixed vs fa2
        dict(q_len_per_req=2),  # 16 rows per CTA: the tile loses to fa2
        dict(q_len_per_req=8),
        dict(batch_size=4),  # 32 CTAs
        dict(num_qo_heads=96, num_kv_heads=8),  # GLM-4.5 group 12
        dict(head_dim=64, num_qo_heads=32, num_kv_heads=8),
        dict(head_dim=256, num_qo_heads=32, num_kv_heads=2, batch_size=32),
        dict(page_size=24),
        dict(window_left=128),
        dict(
            num_qo_heads=128, num_kv_heads=1, batch_size=64, q_len_per_req=2
        ),  # 256 rows
    ],
)
def test_auto_backend_gate_keeps_fa2_outside_the_envelope(monkeypatch, changes):
    if not _sm100_class():
        pytest.skip("auto -> cudnn is an SM100 / SM103 rule")
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    wrapper, _ = _plan_auto(**changes)
    assert wrapper.resolved_backend in ("fa2", "fa3")


@requires_cudnn_graph
@pytest.mark.parametrize(
    "q_len_per_req,num_qo_heads,num_kv_heads,batch_size",
    [(4, 64, 8, 8), (4, 64, 4, 16), (2, 64, 4, 16), (3, 64, 4, 16)],
)
def test_auto_backend_resolves_cudnn_on_supported_frontend(
    q_len_per_req, num_qo_heads, num_kv_heads, batch_size
):
    """No switch, no flag: with a supported frontend installed, auto resolves to
    cudnn on SM100 for multi-token rows inside the envelope, the plan it runs is
    the frontend's FROST engine (not a backend plan), and it matches fa2 on
    output and LSE."""
    if not _auto_cudnn_available():
        pytest.skip("needs the FROST runtime and an SM100 / SM103 GPU")
    wrapper, args = _plan_auto(
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        batch_size=batch_size,
        q_len_per_req=q_len_per_req,
    )
    assert wrapper.resolved_backend == "cudnn"
    out, lse = wrapper.run(args[0], args[1], return_lse=True)
    out_ref, lse_ref = _reference(args, q_len_per_req)
    torch.testing.assert_close(out, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-2)
    # The performance case: the frontend served the graph with its FROST
    # engine, not with the backend's prefill-class plan.
    assert _lead_plan_name(wrapper).startswith("sdpa_fwd"), _lead_plan_name(wrapper)


@requires_cudnn_graph
@pytest.mark.parametrize("q_len_per_req", [1, 2, 4])
@pytest.mark.parametrize("use_tensor_cores", [False, True])
@pytest.mark.parametrize("caller_block_table", [False, True])
def test_auto_cudnn_fast_plan_capture_reuses_prepared(
    monkeypatch, q_len_per_req, use_tensor_cores, caller_block_table
):
    """Fast planning must refresh cuDNN metadata, including for captured MTP.

    Exercise the serving pattern that replaces the bound plan method, checks
    changed sequence lengths, and replays the original capture with poisoned O/LSE.
    """
    if not _sm100_class():
        pytest.skip("auto -> cudnn is an SM100 / SM103 rule")
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    torch.manual_seed(73)
    b, h, hk, d, page = 8, 64, 8, 128, 16
    q, cache, indptr, indices, last = _wrapper_inputs(
        b, 128, page, hk, h, d, torch.bfloat16, "HND", "cuda:0", q_len_per_req
    )
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=q.device)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws,
        "HND",
        backend="auto",
        use_tensor_cores=use_tensor_cores,
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.empty_like(indptr),
        paged_kv_indices_buffer=torch.empty_like(indices),
        paged_kv_last_page_len_buffer=torch.empty_like(last),
    )
    kwargs = dict(q_data_type=q.dtype, q_len_per_req=q_len_per_req)
    table = None
    if caller_block_table:
        # A caller-owned table declares the captured cache capacity.
        table = torch.zeros((b, 2048 // page), dtype=torch.int32, device=q.device)
        offsets = indptr.cpu().tolist()
        for i in range(b):
            table[i, : offsets[i + 1] - offsets[i]] = indices[
                offsets[i] : offsets[i + 1]
            ]
    wrapper.plan(indptr, indices, last, h, hk, d, page, block_tables=table, **kwargs)
    # Multi-token rows without tensor cores have no fa2 kernel: cudnn. With
    # tensor cores, one row and two rows at 64/8 (16 per CTA) stay on fa2, and
    # under CUDA graphs without a caller-owned table the auto-built one could
    # not grow past its captured width, so auto keeps fa2 there as well (see
    # test_auto_backend_cuda_graph_without_block_tables_keeps_fa2).
    expect_cudnn = (q_len_per_req > 1 and not use_tensor_cores) or (
        q_len_per_req == 4 and caller_block_table
    )
    if not expect_cudnn:
        assert wrapper.resolved_backend in ("fa2", "fa3")
        return
    assert wrapper.resolved_backend == "cudnn"
    out, lse = wrapper.run(q, cache, return_lse=True)
    prepared = wrapper._cudnn_prepared
    lengths_view = wrapper._cudnn_kv_lens_view
    assert prepared is not None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(q, cache, out=out, lse=lse, return_lse=True)

    # Change lengths without changing the page counts or captured geometry.
    new_last = torch.where(last == page, last - 1, last + 1)
    wrapper.plan = partial(flashinfer.fast_decode_plan, wrapper)
    wrapper.plan(
        indptr,
        indices,
        new_last,
        h,
        hk,
        d,
        page,
        global_override_indptr_cpu=indptr.cpu(),
        **kwargs,
    )
    assert wrapper.resolved_backend == "cudnn"
    assert wrapper._cudnn_kv_lens_view is lengths_view
    wrapper.run(q, cache, out=out, lse=lse, return_lse=True)
    assert wrapper._cudnn_prepared is prepared
    if caller_block_table:
        assert wrapper._block_tables is table
    ref, ref_lse = _run_wrapper(
        "fa2",
        q,
        cache,
        indptr,
        indices,
        new_last,
        page,
        hk,
        h,
        d,
        q.dtype,
        "HND",
        q_len_per_req=q_len_per_req,
    )
    out.fill_(float("nan"))
    lse.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, ref_lse, rtol=1e-3, atol=1e-2)


@requires_cudnn_graph
def test_auto_cudnn_workspace_query_agrees_with_plan(monkeypatch):
    if not _sm100_class():
        pytest.skip("auto -> cudnn is an SM100 / SM103 rule")
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    wrapper, args = _plan_auto()
    assert wrapper.resolved_backend == "cudnn"
    # A fresh query must not return an FA2 size for a cuDNN plan, either
    # before or after the first plan on the wrapper.
    fresh = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        wrapper._float_workspace_buffer, "HND", backend="auto", use_tensor_cores=True
    )
    _, _, indptr, indices, last, page, hk, h, d, dtype, _ = args
    for w in (fresh, wrapper):
        with pytest.raises(NotImplementedError, match="backend 'cudnn'"):
            w.workspace_size(
                indptr,
                indices,
                last,
                h,
                hk,
                d,
                page,
                q_data_type=dtype,
                q_len_per_req=4,
            )


@requires_cudnn_graph
def test_auto_backend_cuda_graph_without_block_tables_keeps_fa2(monkeypatch):
    """Under CUDA graphs the auto-built cuDNN block table is captured at its
    first width and cannot grow, while fa2 replans inside its preallocated
    buffers: without a caller-owned ``block_tables`` auto stays on fa2, so a
    KV range that crosses cuDNN's declared-length bucket after capture keeps
    working and the captured graph still replays correct results."""
    if not _sm100_class():
        pytest.skip("auto -> cudnn is an SM100 / SM103 rule")
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    torch.manual_seed(0)
    device = "cuda:0"
    b, h, hk, d, page, s_kv = 8, 64, 8, 128, 16, 8192
    q, cache, indptr, indices, last = _wrapper_inputs(
        b, s_kv, page, hk, h, d, torch.bfloat16, "HND", device, 4
    )
    # The same cache, planned first over the first 512 tokens of every request.
    small_pages = 512 // page
    offsets = indptr.tolist()
    indptr_small = torch.arange(b + 1, dtype=torch.int32, device=device) * small_pages
    indices_small = torch.cat(
        [indices[offsets[i] : offsets[i] + small_pages] for i in range(b)]
    )
    last_small = torch.full((b,), page, dtype=torch.int32, device=device)
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws,
        "HND",
        backend="auto",
        use_tensor_cores=True,
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.zeros_like(indptr),
        paged_kv_indices_buffer=torch.zeros_like(indices),
        paged_kv_last_page_len_buffer=torch.zeros_like(last),
    )
    wrapper.plan(
        indptr_small,
        indices_small,
        last_small,
        h,
        hk,
        d,
        page,
        q_data_type=q.dtype,
        q_len_per_req=4,
    )
    assert wrapper.resolved_backend in ("fa2", "fa3")
    out = wrapper.run(q, cache)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(q, cache, out=out)
    # Grow past the declared-length bucket: the cudnn path could not have, fa2 can.
    wrapper.plan(
        indptr, indices, last, h, hk, d, page, q_data_type=q.dtype, q_len_per_req=4
    )
    assert wrapper.resolved_backend in ("fa2", "fa3")
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    ref = _run_wrapper(
        "fa2",
        q,
        cache,
        indptr,
        indices,
        last,
        page,
        hk,
        h,
        d,
        q.dtype,
        "HND",
        q_len_per_req=4,
    )[0]
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@requires_cudnn_graph
def test_auto_backend_cuda_graph_resolution_is_frozen(monkeypatch):
    """Once a CUDA-graph auto wrapper resolved to cudnn (caller-owned table), a
    later plan that would resolve to fa2 (table dropped) raises instead of
    silently leaving the captured cudnn kernels on stale metadata."""
    if not _sm100_class():
        pytest.skip("auto -> cudnn is an SM100 / SM103 rule")
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    torch.manual_seed(0)
    device = "cuda:0"
    b, h, hk, d, page = 8, 64, 8, 128, 16
    q, cache, indptr, indices, last = _wrapper_inputs(
        b, 512, page, hk, h, d, torch.bfloat16, "HND", device, 4
    )
    offsets = indptr.tolist()
    table = torch.zeros((b, 2048 // page), dtype=torch.int32, device=device)
    for i in range(b):
        table[i, : offsets[i + 1] - offsets[i]] = indices[offsets[i] : offsets[i + 1]]
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws,
        "HND",
        backend="auto",
        use_tensor_cores=True,
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.zeros_like(indptr),
        paged_kv_indices_buffer=torch.zeros_like(indices),
        paged_kv_last_page_len_buffer=torch.zeros_like(last),
    )
    wrapper.plan(
        indptr,
        indices,
        last,
        h,
        hk,
        d,
        page,
        q_data_type=q.dtype,
        q_len_per_req=4,
        block_tables=table,
    )
    assert wrapper.resolved_backend == "cudnn"
    out_first = wrapper.run(q, cache).clone()
    with pytest.raises(ValueError, match="frozen cudagraph shape"):
        wrapper.plan(
            indptr, indices, last, h, hk, d, page, q_data_type=q.dtype, q_len_per_req=4
        )
    # The rejected plan leaves the live route and its plan in place; reruns
    # of a cuDNN decode plan are not guaranteed bitwise identical.
    assert wrapper.resolved_backend == "cudnn"
    torch.testing.assert_close(wrapper.run(q, cache), out_first)


@requires_cudnn_graph
def test_auto_backend_rejected_small_page_replan_keeps_the_route(monkeypatch):
    """A CUDA-graph auto wrapper planned on cudnn at page 2 (caller-owned
    table) rejects a page-1 replan, which resolves to fa2, and keeps serving
    the page-2 plan on cudnn."""
    if not _sm100_class():
        pytest.skip("auto -> cudnn is an SM100 / SM103 rule")
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    torch.manual_seed(0)
    device = "cuda:0"
    b, h, hk, d, kv = 8, 64, 8, 128, 512
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)

    def inputs(page):
        q, cache, indptr, indices, last = _wrapper_inputs(
            b, kv, page, hk, h, d, torch.bfloat16, "HND", device
        )
        offsets = indptr.tolist()
        table = torch.zeros((b, kv // page), dtype=torch.int32, device=device)
        for i in range(b):
            table[i, : offsets[i + 1] - offsets[i]] = indices[
                offsets[i] : offsets[i + 1]
            ]
        return q, cache, indptr, indices, last, table

    q, cache, indptr, indices, last, table = inputs(2)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws,
        "HND",
        backend="auto",
        use_tensor_cores=True,
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.zeros_like(indptr),
        paged_kv_indices_buffer=torch.zeros(b * kv, dtype=torch.int32, device=device),
        paged_kv_last_page_len_buffer=torch.zeros_like(last),
    )
    wrapper.plan(
        indptr, indices, last, h, hk, d, 2, q_data_type=q.dtype, block_tables=table
    )
    assert wrapper.resolved_backend == "cudnn"
    out_first = wrapper.run(q, cache).clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        wrapper.run(q, cache)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph = wrapper.run(q, cache)
    graph.replay()
    torch.testing.assert_close(out_graph, out_first)
    _, _, indptr1, indices1, last1, table1 = inputs(1)
    with pytest.raises(ValueError, match="frozen cudagraph shape"):
        wrapper.plan(
            indptr1,
            indices1,
            last1,
            h,
            hk,
            d,
            1,
            q_data_type=q.dtype,
            block_tables=table1,
        )
    # An fp8 KV cache with token-head scales resolves to fa2: rejected too,
    # and the rejection must not leave the token-head flag behind.
    with pytest.raises(ValueError, match="frozen cudagraph shape"):
        wrapper.plan(
            indptr,
            indices,
            last,
            h,
            hk,
            d,
            2,
            q_data_type=q.dtype,
            kv_data_type=torch.float8_e4m3fn,
            block_tables=table,
            use_token_head_sf=True,
        )
    assert wrapper.resolved_backend == "cudnn"
    torch.testing.assert_close(wrapper.run(q, cache), out_first)
    out_graph.fill_(torch.nan)
    graph.replay()
    torch.testing.assert_close(out_graph, out_first)


@requires_cudnn_graph
def test_auto_backend_failed_replan_keeps_the_previous_route(monkeypatch):
    """A replan that resolves to cudnn and then fails validation leaves the
    wrapper on its previous fa2 plan."""
    if not _sm100_class():
        pytest.skip("auto -> cudnn is an SM100 / SM103 rule")
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    torch.manual_seed(0)
    device = "cuda:0"
    b, h, hk, d, kv, page = 8, 64, 8, 128, 512, 2
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    q, cache, indptr, indices, last = _wrapper_inputs(
        b, kv, page, hk, h, d, torch.bfloat16, "HND", device
    )
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws, "HND", backend="auto", use_tensor_cores=True
    )
    args = (indptr, indices, last, h, hk, d, page)
    wrapper.plan(*args, q_data_type=q.dtype, fixed_split_size=1)
    assert wrapper.resolved_backend != "cudnn"
    out_first = wrapper.run(q, cache).clone()
    with pytest.raises(NotImplementedError, match="window_right"):
        wrapper.plan(*args, q_data_type=q.dtype, window_right=1)
    assert wrapper.resolved_backend != "cudnn"
    torch.testing.assert_close(wrapper.run(q, cache), out_first)


@requires_cudnn_graph
def test_auto_backend_rejected_same_route_replan_keeps_the_live_plan(monkeypatch):
    """A cudnn replan whose caller table is too narrow is rejected before it
    touches the live plan: the KV lengths and table a captured graph reads
    stay those of the previous plan."""
    if not _sm100_class():
        pytest.skip("auto -> cudnn is an SM100 / SM103 rule")
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    torch.manual_seed(0)
    device = "cuda:0"
    b, h, hk, d, page = 8, 64, 8, 128, 2
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)

    def inputs(kv):
        q, cache, indptr, indices, last = _wrapper_inputs(
            b, kv, page, hk, h, d, torch.bfloat16, "HND", device
        )
        offsets = indptr.tolist()
        # One column: enough for kv <= page, too narrow for longer caches.
        table = indices[offsets[:-1]].reshape(b, 1).clone()
        return q, cache, indptr, indices, last, table

    q, cache, indptr, indices, last, table = inputs(page)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws,
        "HND",
        backend="auto",
        use_tensor_cores=True,
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.zeros_like(indptr),
        paged_kv_indices_buffer=torch.zeros(b * 8, dtype=torch.int32, device=device),
        paged_kv_last_page_len_buffer=torch.zeros_like(last),
    )
    wrapper.plan(
        indptr, indices, last, h, hk, d, page, q_data_type=q.dtype, block_tables=table
    )
    assert wrapper.resolved_backend == "cudnn"
    out_first = wrapper.run(q, cache).clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        wrapper.run(q, cache)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph = wrapper.run(q, cache)

    _, _, indptr3, indices3, last3, table3 = inputs(3 * page)
    with pytest.raises(ValueError, match="block_tables"):
        wrapper.plan(
            indptr3,
            indices3,
            last3,
            h,
            hk,
            d,
            page,
            q_data_type=q.dtype,
            block_tables=table3,
        )
    assert wrapper.resolved_backend == "cudnn"
    assert wrapper._block_tables is table
    out_graph.fill_(torch.nan)
    graph.replay()
    torch.testing.assert_close(out_graph, out_first)
    torch.testing.assert_close(wrapper.run(q, cache), out_first)


@requires_cudnn_graph
def test_auto_backend_rejected_fast_plan_keeps_the_route(monkeypatch):
    """fast_decode_plan (the serving entry point) shares plan()'s recovery: a
    rejected call leaves the wrapper on its previous cudnn plan."""
    if not _sm100_class():
        pytest.skip("auto -> cudnn is an SM100 / SM103 rule")
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    torch.manual_seed(0)
    device = "cuda:0"
    b, h, hk, d, kv, page = 8, 64, 8, 128, 512, 2
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    q, cache, indptr, indices, last = _wrapper_inputs(
        b, kv, page, hk, h, d, torch.bfloat16, "HND", device
    )
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws, "HND", backend="auto", use_tensor_cores=True
    )
    args = (indptr, indices, last, h, hk, d, page)
    wrapper.plan(*args, q_data_type=q.dtype)
    assert wrapper.resolved_backend == "cudnn"
    out_first = wrapper.run(q, cache).clone()
    with pytest.raises(ValueError, match="q_len_per_req"):
        flashinfer.fast_decode_plan(
            wrapper, *args, q_data_type=q.dtype, q_len_per_req=0
        )
    assert wrapper.resolved_backend == "cudnn"
    torch.testing.assert_close(wrapper.run(q, cache), out_first)
    # indptr promises one more page than indices holds: the owned table fill
    # fails before the live table or KV lengths change.
    with pytest.raises(RuntimeError):
        wrapper.plan(indptr, indices[:-1], last, h, hk, d, page, q_data_type=q.dtype)
    assert wrapper.resolved_backend == "cudnn"
    torch.testing.assert_close(wrapper.run(q, cache), out_first)


@requires_cudnn_graph
def test_auto_backend_rejected_cudnn_candidate_keeps_the_fa2_plan(monkeypatch):
    """An eager fp16 fa2 plan survives a rejected bf16 cudnn candidate with
    other page IDs: the fa2 run keeps its pages and its dtype."""
    if not _sm100_class():
        pytest.skip("auto -> cudnn is an SM100 / SM103 rule")
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    torch.manual_seed(0)
    device = "cuda:0"
    b, h, hk, d, page = 8, 64, 8, 128, 2
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    q, cache, indptr, indices, last = _wrapper_inputs(
        b, page, page, hk, h, d, torch.float16, "HND", device
    )
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws, "HND", backend="auto", use_tensor_cores=True
    )
    wrapper.plan(indptr, indices, last, h, hk, d, page, q_data_type=q.dtype)
    assert wrapper.resolved_backend != "cudnn"
    out_first = wrapper.run(q, cache).clone()

    _, _, indptr3, indices3, last3 = _wrapper_inputs(
        b, 3 * page, page, hk, h, d, torch.bfloat16, "HND", device
    )
    narrow = indices3[indptr3[:-1]].reshape(b, 1).clone()
    with pytest.raises(ValueError, match="block_tables"):
        wrapper.plan(
            indptr3,
            indices3,
            last3,
            h,
            hk,
            d,
            page,
            q_data_type=torch.bfloat16,
            block_tables=narrow,
        )
    assert wrapper.resolved_backend != "cudnn"
    torch.testing.assert_close(wrapper.run(q, cache), out_first)


@requires_cudnn_graph
def test_auto_backend_failed_first_plan_does_not_freeze_the_route(monkeypatch):
    """A first CUDA-graph plan that resolves to cudnn and then fails
    validation must not freeze the route: a corrected fp16 plan, which
    resolves to fa2, succeeds on the same wrapper."""
    if not _sm100_class():
        pytest.skip("auto -> cudnn is an SM100 / SM103 rule")
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    torch.manual_seed(0)
    device = "cuda:0"
    b, h, hk, d, kv, page = 8, 64, 8, 128, 512, 2
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    q, cache, indptr, indices, last = _wrapper_inputs(
        b, kv, page, hk, h, d, torch.bfloat16, "HND", device
    )
    offsets = indptr.tolist()
    table = torch.zeros((b, kv // page), dtype=torch.int32, device=device)
    for i in range(b):
        table[i, : offsets[i + 1] - offsets[i]] = indices[offsets[i] : offsets[i + 1]]
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws,
        "HND",
        backend="auto",
        use_tensor_cores=True,
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.zeros_like(indptr),
        paged_kv_indices_buffer=torch.zeros(b * kv, dtype=torch.int32, device=device),
        paged_kv_last_page_len_buffer=torch.zeros_like(last),
    )
    with pytest.raises(NotImplementedError, match="window_right"):
        wrapper.plan(
            indptr,
            indices,
            last,
            h,
            hk,
            d,
            page,
            q_data_type=q.dtype,
            block_tables=table,
            window_right=1,
        )
    assert wrapper.resolved_backend == "auto"  # still unplanned

    q16, cache16 = q.half(), cache.half()
    wrapper.plan(
        indptr,
        indices,
        last,
        h,
        hk,
        d,
        page,
        q_data_type=torch.float16,
        kv_data_type=torch.float16,
        block_tables=table,
    )
    assert wrapper.resolved_backend != "cudnn"
    ref = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros_like(ws), "HND", backend="fa2", use_tensor_cores=True
    )
    ref.plan(
        indptr,
        indices,
        last,
        h,
        hk,
        d,
        page,
        q_data_type=torch.float16,
        kv_data_type=torch.float16,
    )
    torch.testing.assert_close(
        wrapper.run(q16, cache16), ref.run(q16, cache16), rtol=1e-2, atol=1e-2
    )


@requires_cudnn_graph
def test_auto_backend_fast_plan_reevaluates_per_plan(monkeypatch):
    """fast_decode_plan applies the per-plan auto rule too: an auto wrapper
    that first resolved to fa2 (one row) moves to cudnn when a later plan
    enters the envelope (four rows), leaves it again (two rows: 16 per CTA)
    and comes back, matching fa2 at every step."""
    if not _sm100_class():
        pytest.skip("auto -> cudnn is an SM100 / SM103 rule")
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    wrapper, args = _plan_auto(q_len_per_req=1)
    assert wrapper.resolved_backend in ("fa2", "fa3")
    wrapper.run(args[0], args[1])
    for q_len_per_req, expect_cudnn in ((4, True), (2, False), (4, True)):
        q, cache, indptr, indices, last = _wrapper_inputs(
            8, 2048, 16, 8, 64, 128, torch.bfloat16, "HND", "cuda:0", q_len_per_req
        )
        flashinfer.fast_decode_plan(
            wrapper,
            indptr,
            indices,
            last,
            64,
            8,
            128,
            16,
            q_data_type=q.dtype,
            q_len_per_req=q_len_per_req,
        )
        assert (wrapper.resolved_backend == "cudnn") is expect_cudnn
        out, lse = wrapper.run(q, cache, return_lse=True)
        ref, ref_lse = _run_wrapper(
            "fa2",
            q,
            cache,
            indptr,
            indices,
            last,
            16,
            8,
            64,
            128,
            q.dtype,
            "HND",
            q_len_per_req=q_len_per_req,
        )
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(lse, ref_lse, rtol=1e-3, atol=1e-2)


@requires_cudnn_graph
@pytest.mark.parametrize("table_tokens", [512, 2048])
def test_auto_backend_short_caller_table_uses_cudnn(table_tokens):
    """Supported FE releases rank the decode tile at both table widths."""
    if not _auto_cudnn_available():
        pytest.skip("needs the FROST runtime and an SM100 / SM103 GPU")
    torch.manual_seed(0)
    device = "cuda:0"
    b, h, hk, d, page = 8, 64, 8, 128, 16
    q, cache, indptr, indices, last = _wrapper_inputs(
        b, 512, page, hk, h, d, torch.bfloat16, "HND", device, 4
    )
    offsets = indptr.tolist()
    table = torch.zeros((b, table_tokens // page), dtype=torch.int32, device=device)
    for i in range(b):
        table[i, : offsets[i + 1] - offsets[i]] = indices[offsets[i] : offsets[i + 1]]
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws, "HND", backend="auto", use_tensor_cores=True
    )
    wrapper.plan(
        indptr,
        indices,
        last,
        h,
        hk,
        d,
        page,
        q_data_type=q.dtype,
        q_len_per_req=4,
        block_tables=table,
    )
    assert wrapper.resolved_backend == "cudnn"
    out, lse = wrapper.run(q, cache, return_lse=True)
    ref, ref_lse = _run_wrapper(
        "fa2",
        q,
        cache,
        indptr,
        indices,
        last,
        page,
        hk,
        h,
        d,
        q.dtype,
        "HND",
        q_len_per_req=4,
    )
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, ref_lse, rtol=1e-3, atol=1e-2)


def test_auto_backend_keeps_fa2_without_the_frost_runtime(monkeypatch):
    """A frontend new enough on paper whose FROST engines cannot run (CuTe DSL
    below its floor, as the packages' dependency metadata allow) would serve the
    graph with the backend engine: auto keeps fa2. The ``1`` override still
    applies the rule (benchmarking), and multi-token rows without tensor cores,
    which have no fa2 kernel, still go to cudnn."""
    if not _auto_cudnn_available():
        pytest.skip("needs the FROST runtime and an SM100 / SM103 GPU")
    monkeypatch.setattr(
        flashinfer.decode, "cudnn_frontend_frost_runtime_available", lambda: False
    )
    wrapper, args = _plan_auto()
    assert wrapper.resolved_backend in ("fa2", "fa3")
    out, lse = wrapper.run(args[0], args[1], return_lse=True)
    out_ref, lse_ref = _reference(args, 4)
    torch.testing.assert_close(out, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-2)
    wrapper, _ = _plan_auto(use_tensor_cores=False)
    assert wrapper.resolved_backend == "cudnn"
    monkeypatch.setenv(_DECODE_AUTO_CUDNN_ENV, "1")
    wrapper, _ = _plan_auto()
    assert wrapper.resolved_backend == "cudnn"


@requires_cudnn_graph
@pytest.mark.parametrize(
    "control",
    [{"fixed_split_size": 128}, {"disable_split_kv": True}],
    ids=["fixed", "nosplit"],
)
def test_auto_backend_split_controls_keep_fa2_batch_invariant(control):
    """fa2's explicit split controls are its batch-invariance contract: a request
    produces the same bits whatever else is in the batch. auto must not trade
    that for cuDNN: with either control the plan stays on fa2 (where the same
    shape without them resolves to cudnn), and the first four requests of a
    b=8 batch match the b=4 batch of those requests bitwise, on O and LSE."""
    if not _auto_cudnn_available():
        pytest.skip("needs the FROST runtime and an SM100 / SM103 GPU")
    torch.manual_seed(0)
    device = "cuda:0"
    h, hk, d, page, qlen = 64, 8, 128, 16, 4
    q8, cache, indptr8, indices8, last8 = _wrapper_inputs(
        8, 2048, page, hk, h, d, torch.bfloat16, "HND", device, qlen
    )
    n4 = int(indptr8[4])
    q4 = q8[: 4 * qlen]
    indptr4, indices4, last4 = (
        indptr8[:5].clone(),
        indices8[:n4].clone(),
        last8[:4].clone(),
    )

    def plan_auto(indptr, indices, last, **extra):
        ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            ws, "HND", backend="auto", use_tensor_cores=True
        )
        wrapper.plan(
            indptr,
            indices,
            last,
            h,
            hk,
            d,
            page,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            q_len_per_req=qlen,
            **extra,
        )
        return wrapper

    # The premise: without the control the b=8 plan is inside the cudnn envelope.
    assert plan_auto(indptr8, indices8, last8).resolved_backend == "cudnn"
    w8 = plan_auto(indptr8, indices8, last8, **control)
    w4 = plan_auto(indptr4, indices4, last4, **control)
    assert w8.resolved_backend in ("fa2", "fa3") and w4.resolved_backend in (
        "fa2",
        "fa3",
    )
    out8, lse8 = w8.run(q8, cache, return_lse=True)
    out4, lse4 = w4.run(q4, cache, return_lse=True)
    assert torch.equal(out8[: 4 * qlen], out4)
    assert torch.equal(lse8[: 4 * qlen], lse4)
    # workspace_size agrees with plan: fa2's sizes, not cudnn's refusal.
    sizes = w8.workspace_size(
        indptr8,
        indices8,
        last8,
        h,
        hk,
        d,
        page,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        q_len_per_req=qlen,
        **control,
    )
    assert isinstance(sizes, tuple) and len(sizes) == 2


def _caller_block_table(indptr, indices, page_size, min_tokens=2048):
    """A caller-owned block table, at least the wrapper's declared-cache bucket wide."""
    batch_size = indptr.numel() - 1
    pages = int((indptr[1:] - indptr[:-1]).max())
    table = torch.zeros(
        (batch_size, max(pages, min_tokens // page_size)),
        dtype=torch.int32,
        device=indices.device,
    )
    offsets = indptr.cpu().tolist()
    for i in range(batch_size):
        table[i, : offsets[i + 1] - offsets[i]] = indices[offsets[i] : offsets[i + 1]]
    return table


def test_cudnn_wrapper_cuda_graph_passes_the_replay_hint():
    """Eager and captured wrappers keep separate hinted plans and replay correctly."""
    if not _auto_cudnn_available():
        pytest.skip("needs the FROST runtime and an SM100 / SM103 GPU")
    torch.manual_seed(0)
    device = "cuda:0"
    b = 32
    h, hk, d, page, s_kv = 32, 2, 256, 16, 4096
    q, cache, indptr, indices, last = _wrapper_inputs(
        b, s_kv, page, hk, h, d, torch.bfloat16, "HND", device
    )
    plan_kwargs = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    eager = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device),
        "HND",
        backend="cudnn",
    )
    eager.plan(indptr, indices, last, h, hk, d, page, **plan_kwargs)
    out_eager = eager.run(q, cache)
    captured = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device),
        "HND",
        backend="cudnn",
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.empty_like(indptr),
        paged_kv_indices_buffer=torch.empty_like(indices),
        paged_kv_last_page_len_buffer=torch.empty_like(last),
    )
    captured.plan(
        indptr,
        indices,
        last,
        h,
        hk,
        d,
        page,
        block_tables=_caller_block_table(indptr, indices, page),
        **plan_kwargs,
    )
    out_captured = captured.run(q, cache)  # warm-up builds the graph outside capture
    g_eager = eager._cudnn_prepared.graph
    g_captured = captured._cudnn_prepared.graph
    assert getattr(g_eager, "is_cuda_graph_replay_expected", False) is False
    assert g_captured.is_cuda_graph_replay_expected is True
    assert eager._cudnn_prepared.key != captured._cudnn_prepared.key
    torch.testing.assert_close(out_captured, out_eager, rtol=1e-2, atol=1e-2)
    out = torch.empty_like(q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured.run(q, cache, out=out)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, out_eager, rtol=1e-2, atol=1e-2)
    if hasattr(g_captured, "plans") and hasattr(g_captured, "_plan_index"):
        # The hinted graph's leading plan is the GPU-time optimum: at 64 units
        # over 4096 keys the decode tile splits KV, which the eager-safe lead
        # does not (split 2 vs 1 on a 148-SM part; the model is SM-count aware).
        split = lambda g: g.plans[g._plan_index].knobs.split_kv  # noqa: E731
        assert split(g_captured) >= split(g_eager), (split(g_eager), split(g_captured))
        if torch.cuda.get_device_properties(0).multi_processor_count == 148:
            assert (split(g_eager), split(g_captured)) == (1, 2)


@pytest.mark.parametrize(
    "num_qo_heads,num_kv_heads,batch_size", [(32, 4, 32), (64, 8, 12), (16, 4, 64)]
)
def test_auto_backend_resolves_cudnn_for_single_token_d256(
    num_qo_heads, num_kv_heads, batch_size
):
    """Single-token head_dim-256 GQA decode inside the d256 band (128 / 96 / 256
    CTAs) resolves to cudnn on SM100 with a supported frontend and matches fa2
    on output and LSE."""
    if not _auto_cudnn_available():
        pytest.skip("needs the FROST runtime and an SM100 / SM103 GPU")
    wrapper, args = _plan_auto(
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=256,
        batch_size=batch_size,
        q_len_per_req=1,
    )
    assert wrapper.resolved_backend == "cudnn"
    out, lse = wrapper.run(args[0], args[1], return_lse=True)
    out_ref, lse_ref = _reference(args, 1)
    torch.testing.assert_close(out, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-2)


def test_auto_backend_d256_band_starts_lower_under_cuda_graph_replay():
    """64 CTAs of single-token d256 (32/4 at b=16) stay on fa2 for an eager
    wrapper (the unsplit decode tile loses at 4k) but go to cudnn under
    use_cuda_graph=True with a caller-owned block table on a frontend that takes
    the replay hint, which every supported frontend accepts."""
    if not _auto_cudnn_available():
        pytest.skip("needs the FROST runtime and an SM100 / SM103 GPU")
    torch.manual_seed(0)
    b, h, hk, d, page = 16, 32, 4, 256, 16
    q, cache, indptr, indices, last = _wrapper_inputs(
        b, 4096, page, hk, h, d, torch.bfloat16, "HND", "cuda:0"
    )
    plan_kwargs = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    eager = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=q.device),
        "HND",
        backend="auto",
    )
    eager.plan(indptr, indices, last, h, hk, d, page, **plan_kwargs)
    assert eager.resolved_backend in ("fa2", "fa3")
    captured = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=q.device),
        "HND",
        backend="auto",
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.empty_like(indptr),
        paged_kv_indices_buffer=torch.empty_like(indices),
        paged_kv_last_page_len_buffer=torch.empty_like(last),
    )
    captured.plan(
        indptr,
        indices,
        last,
        h,
        hk,
        d,
        page,
        block_tables=_caller_block_table(indptr, indices, page, min_tokens=4096),
        **plan_kwargs,
    )
    assert captured.resolved_backend == "cudnn"
    out_ref, lse_ref = _run_wrapper(
        "fa2", q, cache, indptr, indices, last, page, hk, h, d, torch.bfloat16, "HND"
    )
    out = torch.empty_like(q)
    lse = torch.empty(b, h, dtype=torch.float32, device=q.device)
    captured.run(q, cache, out=out, lse=lse, return_lse=True)  # builds the graph
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured.run(q, cache, out=out, lse=lse, return_lse=True)
    out.zero_()
    lse.zero_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-2)
    assert captured._cudnn_prepared.graph.is_cuda_graph_replay_expected is True
