# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Contract checks and launch of the experimental SM120 NVFP4 decode backend.

``run`` never falls back to another backend: it checks everything it can see on the host before it
launches a kernel. Importing this module does not load CuTe DSL.
"""

import math
import numbers
from typing import Optional

import torch

from flashinfer.utils import get_compute_capability

_BACKEND = "backend='sm120_cute'"
_NUM_HEADS, _NUM_KV_HEADS, _HEAD_DIM, _PAGE_SIZE = 32, 2, 128, 64
_MAX_Q_LEN, _MAX_BATCH = 16, 256
# The kernels use signed 32-bit integers for the tokens of a request and for the shares of a call, which
# reach at most four times its pages.
_MAX_PAGES, _MAX_ENTRIES = 2**25 - 1, 2**29 - 1
_GROUP = _NUM_HEADS // _NUM_KV_HEADS

PAGE_BYTES = 18432
# Byte offsets in a page of K data, K scales, V data, V scales, and the strides of their views.
_OFFSETS = (0, 8192, 9216, 17408)
_DATA_STRIDES = (PAGE_BYTES, 128, 64, 1)
_SCALE_STRIDES = (PAGE_BYTES, 16, 8, 1)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"{_BACKEND} {message}")


def page_pool_views(pool: torch.Tensor):
    """Views ``(k, v), (k_scales, v_scales)`` of a page pool, as the public API takes them.

    ``pool`` is a uint8 tensor ``[num_pages, 18432]``. The views are in NHD layout and share the
    pool's memory: data ``[num_pages, 64, 2, 64]`` uint8, scales ``[num_pages, 64, 2, 8]`` E4M3.
    """
    _require(
        pool.dtype == torch.uint8 and pool.dim() == 2 and pool.shape[1] == PAGE_BYTES,
        f"needs a uint8 page pool [num_pages, {PAGE_BYTES}], got {pool.dtype} {tuple(pool.shape)}",
    )
    n = pool.shape[0]

    def part(offset, width):
        flat = pool[:, offset : offset + _PAGE_SIZE * _NUM_KV_HEADS * width]
        return flat.view(n, _PAGE_SIZE, _NUM_KV_HEADS, width)

    k, ks, v, vs = (
        part(off, width) for off, width in zip(_OFFSETS, (64, 8, 64, 8), strict=True)
    )
    e4m3 = torch.float8_e4m3fn
    return (k, v), (ks.view(e4m3), vs.view(e4m3))


def workspace_size(q_len_per_req: int, device: torch.device) -> int:
    """Bytes of ``workspace_buffer`` a call needs: it depends on the SM count and the query length."""
    from flashinfer.cute_dsl.utils import get_num_sm

    q_len_per_req = _query_length(q_len_per_req)
    device = torch.device(device)
    if device.index is None:  # get_num_sm caches by device, and "cuda" can change
        device = torch.device("cuda", torch.cuda.current_device())
    return _workspace_size(q_len_per_req, get_num_sm(device))


def _query_length(t) -> int:
    _require(
        isinstance(t, numbers.Integral) and 1 <= int(t) <= _MAX_Q_LEN,
        f"supports q_len_per_req 1 to {_MAX_Q_LEN}, got {t!r}",
    )
    return int(t)


def _workspace_size(q_len: int, num_sms: int) -> int:
    # Two partial states per CTA and query token: 16 x 128 outputs, 16 row maxima, 16 row sums.
    # 16 spare bytes align the start.
    return num_sms * 2 * q_len * _GROUP * (_HEAD_DIM + 2) * 4 + 16


def _page_pool(k, v, scales) -> torch.Tensor:
    """The page pool behind the four views, without a copy."""
    ks, vs = scales
    n = k.shape[0]
    for name, x, dtype, width, strides in (
        ("K data", k, torch.uint8, 64, _DATA_STRIDES),
        ("V data", v, torch.uint8, 64, _DATA_STRIDES),
        ("K scales", ks, torch.float8_e4m3fn, 8, _SCALE_STRIDES),
        ("V scales", vs, torch.float8_e4m3fn, 8, _SCALE_STRIDES),
    ):
        shape = (n, _PAGE_SIZE, _NUM_KV_HEADS, width)
        _require(
            x.dtype == dtype and tuple(x.shape) == shape,
            f"needs {name} of shape {shape} and dtype {dtype}, got {tuple(x.shape)} {x.dtype}",
        )
        _require(
            x.stride()[1:] == strides[1:] and (n == 1 or x.stride(0) == strides[0]),
            f"needs {name} with strides {strides} (page-interleaved cache), got {tuple(x.stride())}",
        )
    base = k.data_ptr()
    offsets = tuple(x.data_ptr() - base for x in (k, ks, v, vs))
    _require(
        offsets == _OFFSETS,
        "needs K data, K scales, V data and V scales in one page at byte offsets "
        f"{_OFFSETS}, got {offsets}",
    )
    _require(base % 16 == 0, "needs a 16-byte aligned page pool")
    _require(n >= 1, "needs at least one page")
    _require(
        k.storage_offset() + n * PAGE_BYTES <= k.untyped_storage().nbytes(),
        "needs K and V as views of one page pool",
    )
    return k.as_strided((n, PAGE_BYTES), (PAGE_BYTES, 1), k.storage_offset())


def _dense(x: torch.Tensor, align: int = 4) -> torch.Tensor:
    """``x`` contiguous, with canonical strides and ``align``-byte aligned; a copy if needed."""
    x = x.contiguous()
    if x.data_ptr() % align:
        x = x.clone()
    return x.reshape(-1).view(x.shape)


def _overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two contiguous tensors share memory."""
    start_a, start_b = a.data_ptr(), b.data_ptr()
    return start_a < start_b + b.nbytes and start_b < start_a + a.nbytes


def _is_scalar(x, value: float) -> bool:
    return isinstance(x, (int, float)) and math.isclose(x, value, rel_tol=1e-6)


def run(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_cache_sf,
    workspace_buffer: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    q_len_per_req: Optional[int],
    bmm1_scale,
    bmm2_scale,
    kv_layout: str,
    out: Optional[torch.Tensor],
    out_dtype,
    window_left: int,
    sinks,
    mask: Optional[torch.Tensor],
    max_q_len: Optional[int],
    cum_seq_lens_q: Optional[torch.Tensor],
    skip_softmax_threshold_scale_factor: Optional[float],
    uses_shared_paged_kv_idx: bool,
    lse: Optional[torch.Tensor],
    return_lse: bool,
    o_scale: Optional[float],
    o_sf_scale: Optional[float],
    o_sf_vec_size: Optional[int],
) -> torch.Tensor:
    """Run the backend, or raise ``ValueError`` for an unsupported argument.

    The values of ``seq_lens`` and ``block_tables`` stay on the device and are not checked. Every
    length must satisfy ``q_len_per_req <= seq_lens[b] <= 64 * block_tables.shape[1]``, or be 0 to
    skip the request and leave its output unwritten. Every table entry that a length reaches must be
    a page of the pool.
    """
    for name, is_default in (
        ("window_left", window_left == -1),
        ("sinks", sinks is None),
        ("mask (the draft-block causal mask is built in)", mask is None),
        ("max_q_len", max_q_len is None),
        ("cum_seq_lens_q", cum_seq_lens_q is None),
        (
            "skip_softmax_threshold_scale_factor",
            skip_softmax_threshold_scale_factor is None,
        ),
        ("uses_shared_paged_kv_idx=False", uses_shared_paged_kv_idx),
        ("lse", lse is None),
        ("return_lse", not return_lse),
        ("o_scale", o_scale is None or o_scale == 1.0),
        ("o_sf_scale", o_sf_scale is None),
        ("o_sf_vec_size", o_sf_vec_size is None),
    ):
        _require(is_default, f"does not support {name}")
    _require(query.is_cuda, "needs CUDA tensors")
    capability = get_compute_capability(query.device)
    _require(
        capability == (12, 0),
        f"needs an SM120 GPU, got SM{capability[0]}{capability[1]}",
    )
    _require(kv_layout == "NHD", f"needs kv_layout='NHD', got {kv_layout!r}")
    _require(kv_cache_sf is not None, "needs an NVFP4 KV cache with kv_cache_sf")
    for name, x in (
        ("block_tables", block_tables),
        ("seq_lens", seq_lens),
        ("workspace_buffer", workspace_buffer),
    ):
        _require(isinstance(x, torch.Tensor), f"needs {name} as a tensor")
    _require(
        block_tables.dim() == 2 and seq_lens.shape == block_tables.shape[:1],
        "needs block_tables [batch_size, max_pages] and seq_lens [batch_size], got "
        f"{tuple(block_tables.shape)} and {tuple(seq_lens.shape)}",
    )
    batch, max_pages = block_tables.shape
    _require(max_pages >= 1, "needs block_tables with at least one page per request")
    _require(
        max_pages <= _MAX_PAGES and batch * max_pages <= _MAX_ENTRIES,
        f"supports block_tables of up to {_MAX_PAGES} pages per request and {_MAX_ENTRIES} "
        f"entries in total, got {tuple(block_tables.shape)}",
    )
    t = _query_length(1 if q_len_per_req is None else q_len_per_req)
    _require(
        1 <= batch <= _MAX_BATCH, f"supports 1 to {_MAX_BATCH} requests, got {batch}"
    )
    shape = (batch * t, _NUM_HEADS, _HEAD_DIM)
    _require(
        query.dtype == torch.bfloat16 and tuple(query.shape) == shape,
        f"needs a BF16 query of shape {shape}, got {query.dtype} {tuple(query.shape)}",
    )
    _require(
        _is_scalar(bmm1_scale, _HEAD_DIM**-0.5) and _is_scalar(bmm2_scale, 1.0),
        "needs bmm1_scale=128**-0.5 and bmm2_scale=1.0 as Python numbers, "
        f"got {bmm1_scale!r} and {bmm2_scale!r}",
    )
    _require(
        out_dtype in (None, torch.bfloat16), f"writes BF16, got out_dtype={out_dtype}"
    )
    _require(
        out is None
        or (
            isinstance(out, torch.Tensor)
            and out.dtype == torch.bfloat16
            and tuple(out.shape) == shape
            and out.is_contiguous()
            and out.data_ptr() % 16 == 0
        ),
        f"needs a contiguous, 16-byte aligned BF16 out of shape {shape}",
    )
    for name, x in (("block_tables", block_tables), ("seq_lens", seq_lens)):
        _require(
            x.dtype in (torch.int32, torch.uint32),
            f"needs 32-bit integer {name}, got {x.dtype}",
        )
    tensors = (k_cache, v_cache, *kv_cache_sf, block_tables, seq_lens, workspace_buffer)
    _require(
        all(x.device == query.device for x in tensors)
        and (out is None or out.device == query.device),
        "needs all tensors on one device",
    )
    pool = _page_pool(k_cache, v_cache, kv_cache_sf)

    from flashinfer.cute_dsl.utils import get_num_sm

    num_sms = get_num_sm(query.device)
    need = _workspace_size(t, num_sms)
    _require(
        workspace_buffer.is_contiguous() and workspace_buffer.nbytes >= need,
        f"needs a contiguous workspace_buffer of {need} bytes for q_len_per_req={t}, "
        f"got {workspace_buffer.nbytes}",
    )
    # Two partial states per CTA and query token; the kernels write them before they read them.
    _require(
        workspace_buffer.data_ptr() % 4
        == workspace_buffer.storage_offset() * workspace_buffer.element_size() % 4,
        "needs a workspace_buffer whose allocation is 4-byte aligned",
    )
    raw = workspace_buffer.reshape(-1).view(torch.uint8)[:need]
    rows = num_sms * 2 * t
    split = rows * _GROUP * _HEAD_DIM * 4
    raw = raw[-raw.data_ptr() % 16 :]
    ws_out = raw[:split].view(torch.float32).view(rows, _GROUP, _HEAD_DIM)
    ws_stats = raw[split : split + rows * _GROUP * 8].view(torch.float32)
    ws_stats = ws_stats.view(rows, _GROUP, 2)

    if out is None:
        out = torch.empty(shape, dtype=torch.bfloat16, device=query.device)
    query = _dense(query, 16)
    block_tables = _dense(block_tables).view(torch.int32)
    seq_lens = _dense(seq_lens).view(torch.int32)
    result = out.reshape(-1).view(shape)
    # The kernels read their inputs while they write. Only a result written exactly over the query is
    # safe: a CTA reads the query tokens of a pair before it writes the same rows.
    inputs = (
        ("kv_cache", pool),
        ("block_tables", block_tables),
        ("seq_lens", seq_lens),
    )
    for name, x in (*inputs, ("query", query)):
        _require(not _overlap(raw, x), f"needs a workspace_buffer apart from {name}")
    _require(not _overlap(raw, result), "needs a workspace_buffer apart from out")
    for name, x in inputs:
        _require(not _overlap(result, x), f"needs an out apart from {name}")
    _require(
        result.data_ptr() == query.data_ptr() or not _overlap(result, query),
        "needs an out that is apart from query, or exactly query",
    )

    from .kernel import get_kernels

    with torch.cuda.device(query.device):
        split_kernel, merge_kernel = get_kernels(t, query.device)
        split_kernel(
            query,
            pool,
            block_tables,
            seq_lens,
            result,
            ws_out,
            ws_stats,
            batch,
            t,
            num_sms,
        )
        # With few requests, spread the rows of each merge over CTAs that would otherwise be idle, which
        # also gives each row more threads.
        merge_split = 1
        while (
            merge_split < _GROUP
            and batch * t * _NUM_KV_HEADS * merge_split * 2 <= num_sms
        ):
            merge_split *= 2
        merge_kernel(ws_out, ws_stats, seq_lens, result, batch, t, num_sms, merge_split)
    return out
