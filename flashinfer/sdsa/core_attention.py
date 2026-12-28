# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.

"""SDSA core attention over an NVFP4 or FP8 KV cache: each query row attends to
its own Top-K keys, which an indexer selected (MQA, one KV head)."""

from __future__ import annotations

import collections
import functools

from typing import Optional

import torch

from .. import cake_sdsa_nvfp4 as _cake
from ..api_logging import flashinfer_api
from ..trace.templates.sdsa import core_attention_fp8_trace

HEAD_DIM = 256
PAGE_SIZE = 64
# Bytes per token of a page side: 128 B of E2M1 values and 16 E4M3 block scales.
PAGE_ROW_BYTES = 144
PAGE_BYTES = 2 * PAGE_SIZE * PAGE_ROW_BYTES  # [K data | K scales | V data | V scales]
# The calls the cake kernels take: 32 query heads, Top-K 2048.
_CAKE_HEADS = 32
_CAKE_TOP_K = 2048
# Targets whose Cake mtp0/prefill kernels write the LSE and read a shared block table.
_LSE_TARGETS = ("sm103", "sm107")

# The head of the workspace that must stay zero between calls: trtllm-gen's
# multi-CTA counters, then the key bitmap of compact_nvfp4_kv_cache. Both kernels
# leave them zero.
_COUNTER_BYTES = 4 << 20
_BITMAP_BYTES = 12 << 20
ZEROED_WORKSPACE_BYTES = _COUNTER_BYTES + _BITMAP_BYTES
# The most query rows one trtllm-gen sparse decode launch takes.
_TRTLLM_GEN_MAX_ROWS = 65535
# trtllm-gen's own workspace (split-KV partials), as FlashInfer recommends.
_TRTLLM_GEN_WORKSPACE_BYTES = 128 << 20
# Every byte of an FP8 row converted for trtllm-gen: K then V.
_FP8_ROW_BYTES = 2 * HEAD_DIM
_ALIGN = 256
# Alignment the kernels need of query, kv_cache, workspace_buffer and out.
_ALIGN_BYTES = 32

#: The smallest ``workspace_buffer`` that :func:`core_attention_nvfp4` takes.
MIN_WORKSPACE_BYTES = 192 << 20
#: A ``workspace_buffer`` size that runs nemotron-shortcut's serving calls in few
#: launches on either path.
DEFAULT_WORKSPACE_BYTES = 1 << 30


def _align(n: int) -> int:
    return -(-n // _ALIGN) * _ALIGN


@flashinfer_api
def core_attention_nvfp4(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    workspace_buffer: torch.Tensor,
    *,
    bmm1_scale: float,
    bmm2_scale: float = 1.0,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    lengths: Optional[torch.Tensor] = None,
    shared_block_table: bool = False,
) -> torch.Tensor:
    r"""SDSA core attention over an NVFP4 KV cache, computed in FP8.

    Query row ``i`` attends to the keys at ``positions[i]`` of its request:
    ``out[i, h] = softmax(bmm1_scale * q[i, h] K^T) V * bmm2_scale``, with the
    request's one K/V head, its NVFP4 values each times its E4M3 block scale.
    Every request has the same number of rows (``rows // batch_size``), rows
    of request ``b`` are contiguous, and request ``b`` reads its pages from
    ``block_table[b]``. Decode rows (1 + MTP drafts per request) and prefill
    chunks take the same call.

    Calls of 32 heads with ``top_k`` 2048 on compute capability 9.0, 10.0 or
    10.3, with the kernels built (CUDA 13.4 or newer on 10.x), run Cake kernels
    tuned for nemotron-shortcut (:mod:`flashinfer.cake_sdsa_nvfp4`), except
    prefill chunks on compute capability 10.0
    (:func:`flashinfer.cake_sdsa_nvfp4.select_kernel`). Every other call runs on
    trtllm-gen: the selected keys are converted to FP8 once per request
    (:func:`flashinfer.sdsa.token_sparse.compact_nvfp4_kv_cache`), then
    trtllm-gen token-sparse attention runs each row over its keys. Compute
    capability 9.0 has no trtllm-gen: its kernels take fewer heads as they
    are (prefill packs 2, 4 or 8 rows of 32, 16 or 8 heads in each 64-row
    MMA); calls of a smaller ``top_k`` run on its kernels padded to 32 heads
    and 2048 keys, and calls of more raise ``ValueError``.

    Parameters
    ----------
    query : torch.Tensor
        FP8 E4M3 ``[rows, num_heads, 256]``.
    kv_cache : torch.Tensor
        uint8 ``[pages, 2, 64, 144]``: per page, the K side then the V side; a
        side holds 64 tokens of 128 bytes of E2M1 values (two per byte, the even
        element in the low nibble), then their E4M3 block scales, 16 per token
        (one per 16 values). K scales are linear (token ``t``, block ``g`` at
        ``16 t + g``); V scales use TRT-LLM's four-token swizzle (at
        ``16 (4 (t // 4) + g // 4) + 4 (g % 4) + t % 4``).
    positions : torch.Tensor
        int32 ``[rows, top_k]``: each row's key positions within its request
        (0 is the request's first token), distinct, valid ones first, then -1.
        Rows with no valid key (padding) are allowed. Their output is
        unspecified unless ``lse`` is given.
    block_table : torch.Tensor
        int32 ``[batch_size, max_pages]``: each request's pages.
    workspace_buffer : torch.Tensor
        uint8, at least :data:`MIN_WORKSPACE_BYTES` (:data:`DEFAULT_WORKSPACE_BYTES`
        recommended), zero-filled before its first use and reserved for this
        function: its first :data:`ZEROED_WORKSPACE_BYTES` must stay zero, and
        every call leaves them zero. On compute capability 9.0 the prefill kernel
        needs ``max_pages * 32 KiB`` to convert one request's block-table row
        to FP8. It also needs scratch space for the key union, row masks, tile
        metadata, and alignment. Padded prefill (``top_k`` below 2048) needs
        all of that scratch space in addition to the zeroed prefix and the
        final 64 MiB padding buffer. If padding splits a request into several
        chunks, each native prefill call converts the request's block-table
        row again.
    bmm1_scale : float
        The score scale: softmax scale times the query, K and NVFP4 global
        scales; positive.
    bmm2_scale : float
        The output scale (the V global scale).
    out : Optional[torch.Tensor]
        BF16 ``[rows, num_heads, 256]``; allocated when ``None``.

    lse : Optional[torch.Tensor]
        float32 ``[rows, num_heads]``: when given, receives the base-2 log-sum-exp of each
        row's scaled scores (``-inf`` for a row without keys, whose output is zero), as
        decode context parallelism needs. On sm103 and sm107 Cake's ``mtp0`` kernel (decode rows)
        and ``prefill`` kernel (chunks) write it, and must get a contiguous float32 tensor
        on the query's device. Other supported calls use trtllm-gen. Hopper
        raises ``ValueError`` when ``lse`` is supplied.
    lengths : Optional[torch.Tensor]
        int32 ``[rows]``, with ``lse``: each row's count of valid keys (the first entries
        of ``positions``). On sm103 and sm107, Cake's ``mtp0`` divides the valid keys
        into splits of whole 128-key tiles and skips the remaining tiles.
        Changing split boundaries can change both the FP8 rounding of
        probabilities relative to each split's maximum and the BF16 rounding
        of partial outputs. Other routes ignore ``lengths``.

    shared_block_table : bool
        With a one-row ``block_table``: every row is its own request and all rows
        read pages through that one table (``positions`` are then positions in
        the table's page space, e.g. pool slots with an identity table). Decode
        kernel only (Cake ``mtp0`` on sm103 and sm107, needs ``lse``); any other target or call
        raises ``ValueError``.

    Returns
    -------
    torch.Tensor
        ``out``.

    Notes
    -----
    Both paths round K and V to E4M3 (each E2M1 value times its block scale,
    the same bytes), so outputs differ from an FP32 computation by FP8
    rounding, more so when attention is sharply peaked. With ``out`` given,
    a call on the Cake kernels allocates nothing unless Hopper needs to copy
    ``positions`` to a buffer aligned to 16 bytes. Run each shape once before
    capturing it in a CUDA graph to load (or build) its kernel module.
    """
    rows, num_heads = _check(
        query, kv_cache, positions, block_table, workspace_buffer, out
    )
    if not bmm1_scale > 0:
        raise ValueError(f"bmm1_scale must be positive, got {bmm1_scale}")
    if out is None:
        out = torch.empty(
            rows, num_heads, HEAD_DIM, dtype=torch.bfloat16, device=query.device
        )
    target = _cake.target_of(query.device)
    kernel = _route(
        target,
        num_heads,
        positions.shape[1],
        rows,
        block_table.shape[0],
        lse is not None,
        shared_block_table,
        pages=kv_cache.shape[0],
    )
    if rows == 0:
        return out
    # The kernels' module is loaded (built on first use) only for a call routed to one.
    if shared_block_table and (
        block_table.shape[0] != 1 or lse is None or _cake.module(target) is None
    ):
        raise ValueError(
            "shared_block_table needs a one-row block_table, lse, and the Cake mtp0 kernel (sm103 or sm107, 32 heads, top_k 2048)"
        )
    if (
        lse is not None
        and kernel == _cake.PREFILL
        and _cake.module(target) is not None
        and _cake.run_prefill_lse(
            target,
            query,
            kv_cache,
            positions,
            block_table,
            workspace_buffer[ZEROED_WORKSPACE_BYTES:],
            bmm1_scale,
            bmm2_scale,
            out,
            lse,
        )
    ):
        return out
    if lse is not None and kernel == _cake.PREFILL:
        kernel = _cake.TRTLLM_GEN  # block table wider than the prefill workspace
    if kernel != _cake.TRTLLM_GEN and _cake.module(target) is not None:
        if lse is not None:
            _cake.run_lse(
                target,
                query,
                kv_cache,
                positions,
                block_table,
                workspace_buffer[ZEROED_WORKSPACE_BYTES:],
                bmm1_scale,
                bmm2_scale,
                out,
                lse,
                lengths,
            )
            return out
        _run_cake(
            target,
            kernel,
            query,
            kv_cache,
            positions,
            block_table,
            workspace_buffer,
            bmm1_scale,
            bmm2_scale,
            out,
        )
        return out
    if target == "sm90":
        # No trtllm-gen on Hopper: fewer heads or keys run padded on the kernels.
        if kernel != _cake.TRTLLM_GEN or _cake.module(target) is None:
            raise ValueError(
                "core_attention_nvfp4 on compute capability 9.0 requires its kernels to build "
                "(see the error flashinfer.cake_sdsa_nvfp4 logged)"
            )
        _run_cake_padded(
            target,
            query,
            kv_cache,
            positions,
            block_table,
            workspace_buffer,
            bmm1_scale,
            bmm2_scale,
            out,
        )
        return out
    _run_trtllm_gen(
        query,
        kv_cache,
        positions,
        block_table,
        workspace_buffer,
        bmm1_scale,
        bmm2_scale,
        out,
        lse,
    )
    return out


def _route(
    target: Optional[str],
    num_heads: int,
    top_k: int,
    rows: int,
    batch: int,
    with_lse: bool,
    shared_block_table: bool,
    *,
    pages: int = 0,
) -> str:
    """The kernel a call runs on. Raises for a ``shared_block_table`` call that is not the
    sm103/sm107 Cake ``mtp0`` decode kernel (the one that reads the shared table)."""
    if target == "sm90":
        if with_lse:
            raise ValueError("core_attention_nvfp4 does not support lse on Hopper")
        if not 1 <= num_heads <= _CAKE_HEADS or top_k > _CAKE_TOP_K:
            raise ValueError(
                "core_attention_nvfp4 on compute capability 9.0 takes calls with "
                f"1 to {_CAKE_HEADS} heads and top_k at most {_CAKE_TOP_K}, got "
                f"{num_heads} heads and top_k {top_k}"
            )
    if rows == 0:
        return _cake.TRTLLM_GEN
    kernel = _cake.TRTLLM_GEN
    if (
        target is not None
        and top_k == _CAKE_TOP_K
        and (num_heads == _CAKE_HEADS or (target == "sm90" and num_heads < _CAKE_HEADS))
    ):
        if shared_block_table:
            kernel = _cake.select_kernel(target, 1, rows)
        else:
            kernel = _cake.select_kernel(target, rows // batch, batch, pages)
    if shared_block_table and (target not in _LSE_TARGETS or kernel != _cake.MTP0):
        raise ValueError(
            "shared_block_table needs a one-row block_table, lse, and the Cake mtp0 kernel (sm103 or sm107, 32 heads, top_k 2048)"
        )
    if with_lse and (
        target not in _LSE_TARGETS or kernel not in (_cake.MTP0, _cake.PREFILL)
    ):
        # only the sm103/sm107 mtp0 and prefill kernels write the LSE; trtllm-gen writes it elsewhere
        kernel = _cake.TRTLLM_GEN
    return kernel


@flashinfer_api(trace=core_attention_fp8_trace)
def core_attention_fp8(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    workspace_buffer: torch.Tensor,
    *,
    bmm1_scale: float,
    bmm2_scale: float = 1.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""SDSA core attention over an FP8 E4M3 KV cache, on compute capability 9.0.

    The same call as :func:`core_attention_nvfp4`, with the request's one K/V
    head in FP8 E4M3 (a per-tensor K and V scale folded into ``bmm1_scale``
    and ``bmm2_scale``): ``out[i, h] = softmax(bmm1_scale * q[i, h] K^T) V *
    bmm2_scale`` over the keys at ``positions[i]``. The Hopper kernels read
    the selected K/V rows as they are (no conversion): decode rows (up to 8
    per request) run on ``small_fp8``, prefill chunks on ``prefill_fp8``
    (:mod:`flashinfer.cake_sdsa_nvfp4`), with 1 to 32 query heads. P is
    rounded to E4M3 as ``RN(448 p)`` against the running max, with FP32
    accumulation. Other compute capabilities raise ``ValueError``.

    Parameters
    ----------
    query : torch.Tensor
        FP8 E4M3 ``[rows, num_heads, 256]``, ``num_heads`` 1 to 32.
    kv_cache : torch.Tensor
        FP8 E4M3 ``[pages, 64, 512]``: per page, 64 token rows of K (256
        values) then V (256 values), vLLM's FlashAttention layout of one KV
        head.
    positions : torch.Tensor
        int32 ``[rows, top_k]``, ``top_k`` a power of two of at most 2048:
        each row's key positions within its request, distinct, valid ones
        first, then -1.
    block_table : torch.Tensor
        int32 ``[batch_size, max_pages]``: each request's pages.
        For prefill, the first entry must name a valid page for each request
        with selected keys. The kernel uses that page to fill unused slots.
    workspace_buffer : torch.Tensor
        uint8, at least :data:`MIN_WORKSPACE_BYTES`, zero-filled before its
        first use. You can reuse the buffer of :func:`core_attention_nvfp4`.
        Its first :data:`ZEROED_WORKSPACE_BYTES` stay zero. Decode supports
        at most 2**22 cache pages. Large decode batches need extra workspace.
    bmm1_scale : float
        The score scale: softmax scale times the query and K scales; positive.
    bmm2_scale : float
        The output scale (the V scale).
    out : Optional[torch.Tensor]
        BF16 ``[rows, num_heads, 256]``; allocated when ``None``.

    Returns
    -------
    torch.Tensor
        ``out``. With ``out`` given and ``top_k`` 2048, a call allocates
        nothing unless it needs to copy ``positions`` to a buffer aligned to
        16 bytes. Run each shape once before capturing it in a CUDA graph.
    """
    rows, num_heads = _check(
        query, kv_cache, positions, block_table, workspace_buffer, out, fp8_kv=True
    )
    if not bmm1_scale > 0:
        raise ValueError(f"bmm1_scale must be positive, got {bmm1_scale}")
    top_k = positions.shape[1]
    target = _cake.target_of(query.device)
    if (
        target != "sm90"
        or not 1 <= num_heads <= _CAKE_HEADS
        or top_k > _CAKE_TOP_K
        or _cake.module(target) is None
    ):
        raise ValueError(
            "core_attention_fp8 runs on compute capability 9.0, with "
            f"1 to {_CAKE_HEADS} heads and top_k at most {_CAKE_TOP_K}, on kernels that must build "
            f"(see the error flashinfer.cake_sdsa_nvfp4 logged): got target {target}, "
            f"{num_heads} heads and top_k {top_k}"
        )
    if out is None:
        out = torch.empty(
            rows, num_heads, HEAD_DIM, dtype=torch.bfloat16, device=query.device
        )
    if rows == 0:
        return out
    batch = block_table.shape[0]
    per_request = rows // batch
    kernel = _cake.select_fp8_kernel(per_request)
    if top_k == _CAKE_TOP_K:
        _run_cake(
            target,
            kernel,
            query,
            kv_cache,
            positions,
            block_table,
            workspace_buffer,
            bmm1_scale,
            bmm2_scale,
            out,
        )
        return out
    # The kernels read 2048 positions per row: smaller top_k padded with -1 in
    # the end of the workspace, in pieces of whole requests or of one
    # request's rows.
    piece_rows = _PAD_BYTES // (_CAKE_TOP_K * 4)
    pad_start = (workspace_buffer.numel() - _PAD_BYTES) // _ALIGN * _ALIGN
    positions_pad = (
        workspace_buffer[pad_start : pad_start + _PAD_BYTES]
        .view(torch.int32)
        .view(piece_rows, _CAKE_TOP_K)
    )
    positions_pad[: min(rows, piece_rows)].fill_(-1)
    scratch = workspace_buffer[ZEROED_WORKSPACE_BYTES:pad_start]
    for first_request, requests, first_row, request_rows in _pieces(
        batch, per_request, piece_rows
    ):
        start = first_request * per_request + first_row
        n = requests * request_rows
        positions_pad[:n, :top_k].copy_(positions[start : start + n])
        _cake.run(
            target,
            kernel,
            query[start : start + n],
            kv_cache,
            positions_pad[:n],
            block_table[first_request : first_request + requests],
            scratch,
            bmm1_scale,
            bmm2_scale,
            out[start : start + n],
        )
    return out


def _pieces(batch: int, per_request: int, piece_rows: int):
    """(first request, requests, first row in the request, rows per request) of
    each piece of at most ``piece_rows`` rows: whole requests, or one request's
    rows."""
    if per_request <= piece_rows:
        step = piece_rows // per_request
        return [
            (b, min(step, batch - b), 0, per_request) for b in range(0, batch, step)
        ]
    return [
        (b, 1, r, min(piece_rows, per_request - r))
        for b in range(batch)
        for r in range(0, per_request, piece_rows)
    ]


def _check(
    query, kv_cache, positions, block_table, workspace, out, fp8_kv=False
) -> tuple[int, int]:
    if (
        query.dtype != torch.float8_e4m3fn
        or query.dim() != 3
        or query.shape[2] != HEAD_DIM
    ):
        raise ValueError(
            f"query must be float8_e4m3fn [rows, num_heads, {HEAD_DIM}], got "
            f"{query.dtype} {list(query.shape)}"
        )
    rows, num_heads = query.shape[0], query.shape[1]
    page_shape = (PAGE_SIZE, 2 * HEAD_DIM) if fp8_kv else (2, PAGE_SIZE, PAGE_ROW_BYTES)
    cache_dtype = torch.float8_e4m3fn if fp8_kv else torch.uint8
    if (
        kv_cache.dtype != cache_dtype
        or kv_cache.dim() != 1 + len(page_shape)
        or kv_cache.shape[0] == 0
        or tuple(kv_cache.shape[1:]) != page_shape
    ):
        raise ValueError(
            f"kv_cache must be {cache_dtype} [pages >= 1, {', '.join(map(str, page_shape))}], "
            f"got {kv_cache.dtype} {list(kv_cache.shape)}"
        )
    top_k = positions.shape[-1]
    if (
        positions.dtype != torch.int32
        or positions.dim() != 2
        or positions.shape[0] != rows
        or top_k < 4
        or top_k & (top_k - 1)
    ):
        raise ValueError(
            f"positions must be int32 [rows, top_k] with top_k a power of two, got "
            f"{positions.dtype} {list(positions.shape)} for {rows} rows"
        )
    if (
        block_table.dtype != torch.int32
        or block_table.dim() != 2
        or 0 in block_table.shape
    ):
        raise ValueError(
            f"block_table must be int32 [batch_size, max_pages], got "
            f"{block_table.dtype} {list(block_table.shape)}"
        )
    if rows % block_table.shape[0]:
        raise ValueError(
            f"every request needs the same rows: {rows} rows over "
            f"{block_table.shape[0]} requests"
        )
    if (
        workspace.dtype != torch.uint8
        or workspace.dim() != 1
        or workspace.numel() < MIN_WORKSPACE_BYTES
    ):
        raise ValueError(
            f"workspace_buffer must be uint8 of at least {MIN_WORKSPACE_BYTES} bytes, got "
            f"{workspace.dtype} {list(workspace.shape)}"
        )
    if out is not None and (
        out.dtype != torch.bfloat16 or tuple(out.shape) != (rows, num_heads, HEAD_DIM)
    ):
        raise ValueError(
            f"out must be bfloat16 {[rows, num_heads, HEAD_DIM]}, got {out.dtype} {list(out.shape)}"
        )
    tensors = (query, kv_cache, positions, block_table, workspace) + (
        () if out is None else (out,)
    )
    if any(t.device != query.device for t in tensors) or query.device.type != "cuda":
        raise ValueError("all tensors must be on the same CUDA device")
    if not all(t.is_contiguous() for t in tensors):
        raise ValueError("all tensors must be contiguous")
    # The kernels load and store them with vector accesses of up to 32 bytes.
    aligned = (query, kv_cache, workspace) + (() if out is None else (out,))
    if any(t.data_ptr() % _ALIGN_BYTES for t in aligned):
        raise ValueError(
            f"query, kv_cache, workspace_buffer and out must start at "
            f"{_ALIGN_BYTES}-byte aligned addresses"
        )
    return rows, num_heads


# ---------------------------------------------------------------------------
# Cake kernels
# ---------------------------------------------------------------------------


def _run_cake(
    target,
    kernel,
    query,
    kv_cache,
    positions,
    block_table,
    workspace,
    bmm1_scale,
    bmm2_scale,
    out,
):
    # All of the workspace after its zeroed head is the kernel's scratch (sm103
    # prefill converts more requests' keys per pass in more of it).
    _cake.run(
        target,
        kernel,
        query,
        kv_cache,
        positions,
        block_table,
        workspace[ZEROED_WORKSPACE_BYTES:],
        bmm1_scale,
        bmm2_scale,
        out,
    )


# The end of the workspace that holds the padded calls of _run_cake_padded.
_PAD_BYTES = 64 << 20
# Bytes per padded row: the FP8 query, the BF16 output and the positions.
_PAD_ROW_BYTES = _CAKE_HEADS * HEAD_DIM * 3 + _CAKE_TOP_K * 4


def _run_cake_padded(
    target,
    query,
    kv_cache,
    positions,
    block_table,
    workspace,
    bmm1_scale,
    bmm2_scale,
    out,
):
    """A call of fewer than 32 heads or top_k below 2048 on the kernels: query
    rows padded to 32 heads (the pad heads' output is dropped) and positions
    with -1, in the end of the workspace, in pieces of whole requests or of one
    request's rows."""
    rows, num_heads = query.shape[0], query.shape[1]
    top_k = positions.shape[1]
    batch = block_table.shape[0]
    per_request = rows // batch
    piece_rows = _PAD_BYTES // _PAD_ROW_BYTES
    # 256-byte aligned whatever the workspace's size (the kernels take aligned rows).
    pad_start = (workspace.numel() - _PAD_BYTES) // _ALIGN * _ALIGN
    pad = workspace[pad_start : pad_start + _PAD_BYTES]
    q_bytes = piece_rows * _CAKE_HEADS * HEAD_DIM
    q_pad = pad[:q_bytes].view(piece_rows, _CAKE_HEADS, HEAD_DIM)
    out_pad = (
        pad[q_bytes : 3 * q_bytes]
        .view(torch.bfloat16)
        .view(piece_rows, _CAKE_HEADS, HEAD_DIM)
    )
    positions_pad = (
        pad[3 * q_bytes : 3 * q_bytes + piece_rows * _CAKE_TOP_K * 4]
        .view(torch.int32)
        .view(piece_rows, _CAKE_TOP_K)
    )
    # Heads are independent, so whatever the pad heads hold only reaches their
    # dropped output. The pad keys must be -1.
    if top_k < _CAKE_TOP_K:
        positions_pad[: min(rows, piece_rows)].fill_(-1)
    scratch = workspace[ZEROED_WORKSPACE_BYTES:pad_start]
    for first_request, requests, first_row, request_rows in _pieces(
        batch, per_request, piece_rows
    ):
        start = first_request * per_request + first_row
        n = requests * request_rows
        q_pad[:n, :num_heads].copy_(query[start : start + n].view(torch.uint8))
        positions_pad[:n, :top_k].copy_(positions[start : start + n])
        kernel = _cake.select_kernel(target, request_rows, requests, kv_cache.shape[0])
        _cake.run(
            target,
            kernel,
            q_pad[:n].view(torch.float8_e4m3fn),
            kv_cache,
            positions_pad[:n],
            block_table[first_request : first_request + requests],
            scratch,
            bmm1_scale,
            bmm2_scale,
            out_pad[:n],
        )
        out[start : start + n].copy_(out_pad[:n, :num_heads])


# ---------------------------------------------------------------------------
# trtllm-gen
# ---------------------------------------------------------------------------


def _cache_views(kv_cache: torch.Tensor):
    """K/V E2M1 data and E4M3 scale views of the cache, ``[pages, 1, 64, width]``."""
    pages = kv_cache.shape[0]
    flat = kv_cache.view(-1)
    side = PAGE_SIZE * PAGE_ROW_BYTES
    data_bytes = PAGE_SIZE * HEAD_DIM // 2

    def view(offset, width, dtype):
        # as_strided takes an offset in the whole storage, so add the cache's own
        # (a layer's cache is often a view into a larger allocation).
        return flat.as_strided(
            (pages, 1, PAGE_SIZE, width),
            (PAGE_BYTES, PAGE_SIZE * width, width, 1),
            flat.storage_offset() + offset,
        ).view(dtype)

    k_data = view(0, HEAD_DIM // 2, torch.uint8)
    k_scales = view(data_bytes, HEAD_DIM // 16, torch.float8_e4m3fn)
    v_data = view(side, HEAD_DIM // 2, torch.uint8)
    v_scales = view(side + data_bytes, HEAD_DIM // 16, torch.float8_e4m3fn)
    return (k_data, v_data), (k_scales, v_scales)


def _launch_bytes(
    groups: int, group_rows: int, region: int, max_keys: int, top_k: int
) -> tuple[int, int]:
    """(Dynamic workspace bytes, bitmap bytes) of a launch of ``groups`` groups
    of ``group_rows`` rows, each converting at most ``region`` keys."""
    from .token_sparse import compact_nvfp4_bitmap_numel, compact_nvfp4_scratch_numel

    launch_rows = groups * group_rows
    fp8_rows = groups * region + 1
    dynamic = (
        _align(fp8_rows * _FP8_ROW_BYTES)
        + _align(launch_rows * 2 * top_k * 4)  # K/V index lists
        + _align(launch_rows * 4)  # counts
        + _align(4 * compact_nvfp4_scratch_numel(groups, max_keys, fp8_rows))
    )
    return dynamic, 4 * compact_nvfp4_bitmap_numel(groups, max_keys)


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


# _group_indices results by call key (shape and stream): recently used ones
# (eager calls), and those a CUDA graph captured, which must live as long as the
# graph. Captured entries are never evicted, since a graph may still read them;
# there is one per captured key, a few small int32 tensors each.
_RECENT_INDICES: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
_RECENT_INDICES_SIZE = 64
_CAPTURED_INDICES: dict = {}


def _cached_group_indices(key: tuple):
    """_group_indices for a key (a call shape, then the stream), built once per
    key. A call reuses only tensors built on its own stream, which stream order
    has finished writing; another stream may not have. A CUDA graph capture
    reuses an eager entry of its own key and keeps it for good (the graph reads
    it at every replay); with none, the capture builds its own, which the graph
    then rebuilds at every replay."""
    with torch.cuda.device(key[0]):
        capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        indices = _CAPTURED_INDICES.get(key)
        if indices is None:
            indices = _RECENT_INDICES.get(key)
            if indices is None:  # holds no values until replayed: not for eager calls
                return _group_indices(*key[:-1])
            _CAPTURED_INDICES[key] = indices
        return indices
    indices = _RECENT_INDICES.get(key)
    if indices is None:
        indices = _group_indices(*key[:-1])
        _RECENT_INDICES[key] = indices
        if len(_RECENT_INDICES) > _RECENT_INDICES_SIZE:
            _RECENT_INDICES.popitem(last=False)
    _RECENT_INDICES.move_to_end(key)
    return indices


def _group_indices(
    device_index: int,
    rows: int,
    per_request: int,
    group_rows: int,
    groups_per_launch: int,
    region: int,
    dense_rows: int,
):
    """compact_nvfp4_kv_cache's index tensors for a whole call, sliced per
    launch: each row's group, and per group its request, its region's offset in
    its launch and whether it is dense. Request q holds rows q * per_request
    on, in groups of group_rows (its last one shorter when they do not
    divide); launches take groups_per_launch groups each."""
    device = torch.device("cuda", device_index)
    per_request_groups = -(-per_request // group_rows)
    group = torch.arange(rows // per_request * per_request_groups, device=device)
    in_request = group % per_request_groups
    group_sizes = torch.clamp(per_request - in_request * group_rows, max=group_rows)
    row = torch.arange(rows, device=device)
    return (
        (
            (row // per_request) * per_request_groups + row % per_request // group_rows
        ).to(torch.int32),
        (group // per_request_groups).to(torch.int32),
        group % groups_per_launch * region,
        (group_sizes >= dense_rows).to(torch.int32),
    )


def _largest_fitting(limit: int, fits) -> int:
    """The largest n in [1, limit] with fits(n), for fits true up to some n
    and false above it; 0 if fits(1) is false."""
    low, high = 0, limit
    while low < high:
        mid = (low + high + 1) // 2
        if fits(mid):
            low = mid
        else:
            high = mid - 1
    return low


def _run_trtllm_gen(
    query,
    kv_cache,
    positions,
    block_table,
    workspace,
    bmm1_scale,
    bmm2_scale,
    out,
    lse=None,
):
    from ..decode import trtllm_batch_decode_with_kv_cache
    from ..utils import get_trtllm_gen_multi_ctas_kv_counter_bytes
    from .token_sparse import compact_nvfp4_kv_cache

    rows, num_heads = query.shape[0], query.shape[1]
    batch, width = block_table.shape
    top_k = positions.shape[1]
    per_request = rows // batch
    max_keys = width * PAGE_SIZE
    sms = _sm_count(query.device.index)
    counters = workspace[:_COUNTER_BYTES]
    bitmap = workspace[_COUNTER_BYTES:ZEROED_WORKSPACE_BYTES].view(torch.int32)
    available = workspace.numel() - ZEROED_WORKSPACE_BYTES

    def trtllm_bytes(n: int) -> int:
        # Sparse decode treats each row as a one-token request. With LSE the
        # launcher takes 256 float2 slots per head and request plus a 1 MiB
        # guard before it uses the remaining space for split-KV partials.
        stats = 0 if lse is None else n * num_heads * 256 * 8 + (1 << 20)
        return _TRTLLM_GEN_WORKSPACE_BYTES + stats

    def fits(groups: int, group_rows: int) -> bool:
        region = min(max_keys, group_rows * top_k)
        need, bitmap_need = _launch_bytes(groups, group_rows, region, max_keys, top_k)
        counter_need = get_trtllm_gen_multi_ctas_kv_counter_bytes(
            groups * group_rows, num_heads, sms
        )
        return (
            trtllm_bytes(groups * group_rows) + need <= available
            and bitmap_need <= _BITMAP_BYTES
            and counter_need <= _COUNTER_BYTES
            and groups * group_rows <= _TRTLLM_GEN_MAX_ROWS
        )

    # A group is a run of a request's rows whose keys are converted once: the
    # whole request if it fits a launch, else runs of the most rows that fit (a
    # request's last run shorter). Sizes grow with the rows, so a binary search
    # finds the most.
    group_rows = _largest_fitting(per_request, lambda n: fits(1, n))
    if group_rows == 0:
        raise ValueError(
            f"workspace_buffer of {workspace.numel()} bytes is too small for a call "
            f"with {max_keys} keys per request"
        )
    region = min(max_keys, group_rows * top_k)
    per_request_groups = -(-per_request // group_rows)
    total_groups = batch * per_request_groups
    groups_per_launch = _largest_fitting(total_groups, lambda n: fits(n, group_rows))
    dynamic_start = ZEROED_WORKSPACE_BYTES + trtllm_bytes(
        groups_per_launch * group_rows
    )
    trtllm_workspace = workspace[ZEROED_WORKSPACE_BYTES:dynamic_start]
    # A dense group converts every key below its last selected one, which beats a
    # union when its rows select more keys in all than the request holds.
    key = (
        query.device.index,
        rows,
        per_request,
        group_rows,
        groups_per_launch,
        region,
        -(-max_keys // top_k),
        # Per stream: a call on another stream must not read tensors this
        # stream has not finished writing.
        torch.cuda.current_stream(query.device).stream_id,
    )
    row_groups, group_requests, group_offsets, group_dense = _cached_group_indices(key)

    def first_row(group: int) -> int:
        return (group // per_request_groups) * per_request + (
            group % per_request_groups
        ) * group_rows

    data, scales = _cache_views(kv_cache)

    for g0 in range(0, total_groups, groups_per_launch):
        groups = min(groups_per_launch, total_groups - g0)
        first = first_row(g0)
        n = (first_row(g0 + groups) if g0 + groups < total_groups else rows) - first
        fp8_rows = groups * region + 1
        offset = dynamic_start
        views = []
        for numel in (
            fp8_rows * _FP8_ROW_BYTES,
            n * 2 * top_k * 4,
            n * 4,
            4 * _launch_scratch_numel(groups, max_keys, fp8_rows),
        ):
            views.append(workspace[offset : offset + numel])
            offset += _align(numel)
        fp8 = views[0].view(torch.float8_e4m3fn).view(fp8_rows, 1, 1, _FP8_ROW_BYTES)
        lists = views[1].view(torch.int32).view(n, 2, top_k)
        counts = views[2].view(torch.int32)
        scratch = views[3].view(torch.int32)
        compact_nvfp4_kv_cache(
            data,
            scales,
            positions[first : first + n],
            row_groups[first : first + n],
            group_requests[g0 : g0 + groups],
            block_table,
            group_offsets[g0 : g0 + groups],
            out=fp8,
            block_tables=lists,
            seq_lens=counts,
            scratch=scratch,
            bitmap=bitmap,
            max_keys=max_keys,
            max_capacity=region,
            zero_row=groups * region,
            group_base=g0,
            group_dense=group_dense[g0 : g0 + groups],
        )
        fp8_keys, fp8_values = fp8.chunk(2, dim=-1)
        if lse is not None:
            # Decode can skip zero-length rows, leaving stale output and
            # softmax stats. Their padded indices point at the zero K/V row.
            counts.clamp_min_(1)
        # compact_nvfp4_kv_cache stores the values divided by 6; the BMM scales
        # take the 6 back.
        # trtllm-gen picks its kernels by the current device's architecture.
        with torch.cuda.device(query.device):
            trtllm_batch_decode_with_kv_cache(
                query[first : first + n],
                (fp8_keys, fp8_values),
                trtllm_workspace,
                lists,
                counts,
                top_k,
                bmm1_scale=bmm1_scale * 6.0,
                bmm2_scale=bmm2_scale * 6.0,
                out=out[first : first + n],
                backend="trtllm-gen",
                uses_shared_paged_kv_idx=False,
                multi_ctas_kv_counter_buffer=counters,
                sparse_top_k=top_k,
                **(
                    {}
                    if lse is None
                    else dict(return_lse=True, lse=lse[first : first + n])
                ),
            )

    if lse is not None:
        # The dummy key produces zero output but must have zero mass in a
        # cross-rank merge. Valid positions always precede padding.
        lse.masked_fill_(positions[:, :1] < 0, float("-inf"))


def _launch_scratch_numel(groups: int, max_keys: int, fp8_rows: int) -> int:
    from .token_sparse import compact_nvfp4_scratch_numel

    return compact_nvfp4_scratch_numel(groups, max_keys, fp8_rows)
