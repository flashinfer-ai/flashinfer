# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Packed BF16 query sparse attention through cuDNN Frontend."""

import collections
import functools
import importlib
from typing import Optional

import torch

from .api_logging import flashinfer_api, flashinfer_experimental_api
from .trace.templates.qsa import qsa_forward_trace, qsa_indexed_forward_trace

__all__ = [
    "qsa_forward",
    "qsa_indexed_forward",
    "qsa_paged_decode",
    "qsa_topk_indexer",
    "qsa_prefill_topk_indexer",
]

# QSA stage-1 indexer contract constants (fixed by the kernel).
QSA_INDEXER_NUM_HEADS = 4  # index heads summed into the block score
QSA_INDEXER_HEAD_DIM = 128  # per-head indexer vector width
QSA_INDEXER_BLOCK_SIZE = 4  # tokens per compressed block (CR)
QSA_INDEXER_BLOCK_TOPK = 512  # blocks selected per query
QSA_INDEXER_PAGE_BLOCKS = 64  # compressed blocks per cache page
# CR * BLOCK_TOPK token slots + (CR - 1) causal-tail slots + 1 count column.
QSA_INDEXER_PACKED_WIDTH = 2052

# Backends accepted by qsa_topk_indexer. "specialized" is the only fused
# implementation of this op; "auto" routes to it whenever it can serve the
# call. There is no composable / reference backend in FlashInfer for this
# contract, so a call that "specialized" cannot serve raises
# NotImplementedError (with the reason recorded) instead of falling back.
QSA_TOPK_INDEXER_BACKENDS = ("auto", "specialized")

# The kill switch FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1 forces the
# non-fused path. For this op that path does not exist, so the call raises
# NotImplementedError; the switch still guarantees the specialized kernel is
# never dispatched. It is checked by the backend support check in
# flashinfer/experimental/qsa_topk_indexer/backend.py.

# Observability: per-backend dispatch counts and the reasons recorded each
# time "specialized" declined a call.
qsa_topk_indexer_dispatch_stats: dict = {"specialized": 0}
qsa_topk_indexer_fallback_reasons: list = []

# Flat-key prefill variant (qsa_prefill_topk_indexer): BF16 or FP8 (e4m3)
# queries and a flat key tensor of the same dtype with per-row key ranges. CR * BLOCK_TOPK token slots +
# (CR - 1) causal-tail slots, no count column.
QSA_PREFILL_INDEXER_WIDTH = 2051
QSA_PREFILL_INDEXER_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)

# Backends accepted by qsa_prefill_topk_indexer. Same pattern as
# qsa_topk_indexer above: "specialized" is the only implementation of this
# contract in FlashInfer, "auto" routes to it only inside its measured gate,
# and a call that is not served raises NotImplementedError with the reason
# recorded. FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1 guarantees the
# specialized kernel is never dispatched. A call outside the "auto" gate is an
# ordinary serving event, so only the most recent reasons are kept; every
# raised NotImplementedError still carries its own reason.
QSA_PREFILL_TOPK_INDEXER_BACKENDS = ("auto", "specialized")
QSA_PREFILL_TOPK_INDEXER_FALLBACK_HISTORY = 64
qsa_prefill_topk_indexer_dispatch_stats: dict = {"specialized": 0}
qsa_prefill_topk_indexer_fallback_reasons: collections.deque = collections.deque(
    maxlen=QSA_PREFILL_TOPK_INDEXER_FALLBACK_HISTORY
)


@functools.cache
def _cudnn_ops():
    return importlib.import_module("cudnn.ops")


@flashinfer_api(trace=qsa_forward_trace)
def qsa_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sel_blocks: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    blk_base: torch.Tensor,
    tok_base: torch.Tensor,
    block_first: torch.Tensor,
    block_last: torch.Tensor,
    scale: float = 1 / 16,
    block_size: int = 4,
    *,
    backend: str = "cudnn",
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Compute packed query sparse attention from a block-selection bitmap.

    Requires cuDNN Frontend 1.32+, BF16, head dimension 256, 12Q/1KV or
    24Q/2KV, and SM100, SM103 or SM107. cuDNN checks geometry, storage and
    compiler support. All tensors must be contiguous on one CUDA device.

    Parameters
    ----------
    q : torch.Tensor
        BF16 queries, shape ``[T, Hq, 256]``.
    k, v : torch.Tensor
        BF16 keys and values, shape ``[T, Hkv, 256]``.
    sel_blocks : torch.Tensor
        uint8 bitmap, shape ``[T, NB]``. Nonzero selects a global block.
    lo, hi : torch.Tensor
        int32 inclusive key-token bounds, each shape ``[T]``.
    blk_base, tok_base : torch.Tensor
        int32 first global block/token of each query's sequence, shape ``[T]``.
    block_first, block_last : torch.Tensor
        int32 inclusive global token span of each block, shape ``[NB]``.
    scale : float
        Finite attention score scale. Defaults to ``1 / sqrt(256)``.
    block_size : int
        Must be 4. Block numbering restarts at each packed sequence boundary.

    backend : str
        Backend to use: ``"cudnn"`` (default) or the explicitly selected
        experimental ``"qsa_cute"`` backend, qualified only on B300 SM103
        with 148 SMs. Other values raise ``ValueError``.

    Returns
    -------
    out : torch.Tensor
        BF16 attention output, shape ``[T, Hq, 256]``.
    out_fp32 : Optional[torch.Tensor]
        FP32 output before the BF16 cast, same shape as ``out``, or ``None``
        if cuDNN Frontend does not provide it.
    lse : torch.Tensor
        FP32 natural-log softmax normalizer, shape ``[Hq, T]``.

    Notes
    -----
    Metadata must describe one consistent packed partition. Values remain on
    device and are a caller contract. No causal tail is added implicitly.
    Empty rows return zero outputs and negative-infinity LSE.
    The explicit qsa_cute backend is experimental and qualified only on
    B300 SM103 with 148 SMs; its full contract is documented under
    flashinfer/experimental/qsa_cute/README.md.

    This explicit forward call does not register autograd. cuDNN allocates
    outputs and scratch on the input device and uses its current CUDA stream.
    Warm up before CUDA graph capture. Bitmap scratch includes int32
    ``[T, NB]`` indices; prefer :func:`qsa_indexed_forward` for long sequences
    when token indices are already available.
    """
    if backend == "qsa_cute":
        from .api_logging import warn_experimental_backend_once
        from .experimental.qsa_cute.sparse_backend import bitmap

        warn_experimental_backend_once("qsa_forward", "qsa_cute")
        return bitmap(
            q,
            k,
            v,
            sel_blocks,
            lo,
            hi,
            blk_base,
            tok_base,
            block_first,
            block_last,
            scale,
            block_size,
        )
    if backend != "cudnn":
        raise ValueError(f"Unsupported QSA backend: {backend!r}")
    result = _cudnn_ops().qsa_forward(
        q,
        k,
        v,
        sel_blocks,
        lo,
        hi,
        blk_base,
        tok_base,
        block_first,
        block_last,
        scale,
        block_size,
    )
    return result["out"], result.get("out_fp32"), result["lse"]


@flashinfer_api(trace=qsa_indexed_forward_trace)
def qsa_indexed_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    scale: float = 1 / 16,
    *,
    backend: str = "cudnn",
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Compute packed query sparse attention from selected token indices.

    Requires cuDNN Frontend 1.32+, SM100/SM103, BF16 12Q/1KV and dimension
    256. All tensors must be contiguous on one CUDA device.

    Parameters
    ----------
    q : torch.Tensor
        BF16 queries, shape ``[T, 12, 256]``.
    k, v : torch.Tensor
        BF16 keys and values, shape ``[T, 1, 256]``.
    indices : torch.Tensor
        int32 absolute packed token IDs, shape ``[T, W]``. ``W`` is a positive
        multiple of four, at most 2052. Each four-slot group is a distinct
        complete block, four ``-1`` padding slots, or a partial causal tail
        followed by ``-1``. Groups may appear in any order but must not overlap.
        Tokens must belong to the query's sequence and cannot exceed its token
        position. Block origins restart at each sequence boundary. These
        device-value rules are a caller contract, not host-side checks.
    scale : float
        Finite attention score scale, default ``1 / sqrt(256)``.

    backend : str
        Backend to use: ``"cudnn"`` (default) or the explicitly selected
        experimental ``"qsa_cute"`` backend, qualified only on B300 SM103
        with 148 SMs. Other values raise ``ValueError``.

    Returns
    -------
    out : torch.Tensor
        BF16 attention output, shape ``[T, 12, 256]``.
    out_fp32 : Optional[torch.Tensor]
        FP32 output before the BF16 cast, same shape as ``out``, or ``None``
        if cuDNN Frontend does not provide it.
    lse : torch.Tensor
        FP32 natural-log softmax normalizer, shape ``[12, T]``.

    Notes
    -----
    Empty rows produce zero outputs and negative-infinity LSE.
    Consumes existing indices; no scoring or top-k selection is performed.
    Outputs and scratch are allocated by cuDNN on the input device's current
    CUDA stream. Warm up before capture; replay rereads the indices.
    The explicit qsa_cute backend is experimental; see its package README
    for the B300-only qualification and numerical limits.
    This explicit forward call does not register autograd.

    Results are not bitwise repeatable. cuDNN's parallel index compaction can
    change the accumulation order, including BF16 output values. Sorting
    caller indices does not remove this internal ordering variation.
    """
    if backend == "qsa_cute":
        from .api_logging import warn_experimental_backend_once
        from .experimental.qsa_cute.sparse_backend import indexed

        warn_experimental_backend_once("qsa_indexed_forward", "qsa_cute")
        return indexed(q, k, v, indices, scale)
    if backend != "cudnn":
        raise ValueError(f"Unsupported QSA backend: {backend!r}")
    result = _cudnn_ops().qsa_indexed_forward(q, k, v, indices, scale)
    return result["out"], result.get("out_fp32"), result["lse"]


@flashinfer_experimental_api(feature="CuTe paged QSA decode on B300")
def qsa_paged_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    selected_positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attend to selected positions in a paged KV cache, one query per request.

    This forward-only CuTe operation targets B300 SM103 with 148 SMs. It uses
    a fixed score scale of 1/16. Supply the selected positions directly.
    Warm up each shape and layout before CUDA graph capture. All tensors must
    be 16-byte aligned on one CUDA device and contiguous except for the
    supported interleaved cache views.

    Parameters
    ----------
    q : torch.Tensor
        BF16 queries of shape ``[B, 12, 256]``, with 1 to 64 requests.
    k_cache, v_cache : torch.Tensor
        BF16 tensors of shape ``[pages, 16, 1, 256]``. Use separate contiguous
        caches or views from unbinding ``[pages, 2, 16, 1, 256]`` at axis 1.
    block_table : torch.Tensor
        Int32 physical page IDs of shape ``[B, P]``, with 1 to 16,384 pages
        per request (up to 262,144 tokens). Use -1 for unmapped pages.
    request_ids : torch.Tensor
        Int32 permutation of shape ``[B]`` mapping query rows to block-table rows.
    query_positions : torch.Tensor
        Int64 zero-based request-local positions of shape ``[B]``.
    selected_positions : torch.Tensor
        Int32 request-local token IDs of shape ``[B, 2051]`` with -1 padding
        and no count column. Supply unique IDs per row. Future positions
        and invalid page mappings are masked. The caller is responsible
        for uniqueness and request ordering.

    Returns
    -------
    out, lse : tuple[torch.Tensor, torch.Tensor]
        BF16 output ``[B, 12, 256]`` and FP32 natural-log LSE ``[12, B]``.
        Empty selections produce zero output and negative-infinity LSE.
    """
    from .experimental.qsa_cute.sparse_backend import paged_decode

    return paged_decode(
        q,
        k_cache,
        v_cache,
        block_table,
        request_ids,
        query_positions,
        selected_positions,
    )


def _check_qsa_topk_indexer_inputs(
    qi: torch.Tensor,
    ck_cache: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cpage_base: torch.Tensor,
    out: Optional[torch.Tensor],
) -> None:
    if not (
        qi.is_cuda and ck_cache.is_cuda and cu_seqlens.is_cuda and cpage_base.is_cuda
    ):
        raise ValueError("qsa_topk_indexer requires CUDA tensors.")
    device = qi.device
    for name, t in (
        ("ck_cache", ck_cache),
        ("cu_seqlens", cu_seqlens),
        ("cpage_base", cpage_base),
    ):
        if t.device != device:
            raise ValueError(f"{name} must be on {device}, got {t.device}.")
    if qi.dtype != torch.float8_e4m3fn or ck_cache.dtype != torch.float8_e4m3fn:
        raise ValueError("qi and ck_cache must be float8_e4m3fn.")
    if cu_seqlens.dtype != torch.int32 or cpage_base.dtype != torch.int32:
        raise ValueError("cu_seqlens and cpage_base must be int32.")
    if qi.ndim != 3 or qi.shape[1:] != (QSA_INDEXER_NUM_HEADS, QSA_INDEXER_HEAD_DIM):
        raise ValueError(
            f"qi must have shape [T, {QSA_INDEXER_NUM_HEADS}, "
            f"{QSA_INDEXER_HEAD_DIM}], got {tuple(qi.shape)}."
        )
    if ck_cache.ndim != 4 or ck_cache.shape[1:] != (
        QSA_INDEXER_PAGE_BLOCKS,
        1,
        QSA_INDEXER_HEAD_DIM,
    ):
        raise ValueError(
            f"ck_cache must have shape [num_pages, {QSA_INDEXER_PAGE_BLOCKS}, 1, "
            f"{QSA_INDEXER_HEAD_DIM}], got {tuple(ck_cache.shape)}."
        )
    if cu_seqlens.ndim != 1 or cpage_base.ndim != 1:
        raise ValueError("cu_seqlens and cpage_base must be 1-D.")
    if cu_seqlens.shape[0] != cpage_base.shape[0] + 1:
        raise ValueError(
            "cu_seqlens must have shape [batch + 1] matching cpage_base [batch]; got "
            f"{tuple(cu_seqlens.shape)} and {tuple(cpage_base.shape)}."
        )
    for name, t in (
        ("qi", qi),
        ("ck_cache", ck_cache),
        ("cu_seqlens", cu_seqlens),
        ("cpage_base", cpage_base),
    ):
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous.")
    # Contiguity does not establish pointer alignment: a contiguous view into
    # offset storage keeps the offset address, and the kernels use 8- and
    # 16-byte vector accesses on these buffers. Fresh torch allocations are
    # 256-byte aligned; only offset storage views can fail this.
    for name, t in (("qi", qi), ("ck_cache", ck_cache)):
        if t.data_ptr() % 16:
            raise ValueError(f"{name} must be 16-byte aligned (storage-offset view).")
    if out is not None:
        if out.device != device or out.dtype != torch.int32:
            raise ValueError("out must be an int32 tensor on the input device.")
        if (
            out.shape != (qi.shape[0], QSA_INDEXER_PACKED_WIDTH)
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"out must be contiguous with shape [T, {QSA_INDEXER_PACKED_WIDTH}], "
                f"got {tuple(out.shape)}."
            )
        if out.data_ptr() % 16:
            raise ValueError("out must be 16-byte aligned (storage-offset view).")
        # The kernel reads cu_seqlens/cpage_base boundaries per CTA while
        # other CTAs are already writing packed output rows, so an out
        # buffer aliasing any input can be corrupted mid-launch. All five
        # tensors are contiguous here, so the view's byte range is
        # [data_ptr, data_ptr + numel * element_size).
        out_lo = out.data_ptr()
        out_hi = out_lo + out.numel() * out.element_size()
        for name, t in (
            ("qi", qi),
            ("ck_cache", ck_cache),
            ("cu_seqlens", cu_seqlens),
            ("cpage_base", cpage_base),
        ):
            t_lo = t.data_ptr()
            t_hi = t_lo + t.numel() * t.element_size()
            if out_lo < t_hi and t_lo < out_hi:
                raise ValueError(f"out must not share storage with {name}.")


@flashinfer_experimental_api(
    feature="QSA stage-1 token top-k block indexer (FP8 paged compressed keys, SM107)"
)
def qsa_topk_indexer(
    qi: torch.Tensor,
    ck_cache: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cpage_base: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    r"""Select the top-scoring key blocks for each packed query token (QSA
    stage 1) and expand them to the packed request-local token indices the
    SM107 QSA stage-2 sparse-attention path consumes.

    For every query token, each visible compressed block is scored as
    ``sum_h relu(qi[t, h] . ck[block])`` over the ``4`` index heads, the top
    ``512`` blocks are selected with a **deterministic tie-break (the lower
    block index wins)**, selections are expanded to ``4`` token ids per block,
    the partial causal tail of up to ``3`` tokens is appended, and the result
    is written in ascending token-id order with ``-1`` padding and the valid
    count in the last column.

    A token at position ``pos`` within its request sees ``(pos + 1) // 4``
    complete compressed blocks (including its own); rows whose visible blocks
    all fit in the selection budget are emitted directly as the identity
    selection without touching ``qi`` or ``ck_cache``.

    The kernel is bitwise deterministic, allocation-free at run time and safe
    to capture in a CUDA graph (warm up once before capture to build the JIT
    module).

    Backend selection follows the specialized-kernel pattern:
    ``QSA_TOPK_INDEXER_BACKENDS = ("auto", "specialized")``. ``"specialized"``
    (this kernel) is the only fused implementation of the op, and FlashInfer
    has no composable / reference implementation of this contract, so when the
    specialized kernel cannot serve a call — the device is not SM107, or the
    kill switch ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` is set — both
    ``backend="auto"`` and ``backend="specialized"`` raise
    ``NotImplementedError`` naming the reason rather than silently running a
    different backend; the reason is also appended to
    ``flashinfer.qsa.qsa_topk_indexer_fallback_reasons``. Successful dispatches
    are counted in ``flashinfer.qsa.qsa_topk_indexer_dispatch_stats``. The kill
    switch guarantees the specialized kernel is never dispatched even on
    ``backend="auto"``.

    Parameters
    ----------
    qi : torch.Tensor
        FP8 (e4m3) indexer queries, shape ``[T, 4, 128]``; ``T`` is the packed
        token count over all requests.
    ck_cache : torch.Tensor
        FP8 (e4m3) paged compressed-key cache, shape
        ``[num_pages, 64, 1, 128]``: 64 compressed blocks (of 4 tokens each)
        per page.
    cu_seqlens : torch.Tensor
        int32 ``[batch + 1]`` request boundaries in the packed token dimension
        (``cu_seqlens[-1] == T``). Values are read on the device only.
    cpage_base : torch.Tensor
        int32 ``[batch]`` first page of each request's contiguous page range
        in ``ck_cache``. The range must hold every compressed block the
        request's tokens can see: with ``len_r = cu_seqlens[r + 1] -
        cu_seqlens[r]``, pages ``cpage_base[r]`` through ``cpage_base[r] +
        ceil(len_r / 256) - 1`` must exist in ``ck_cache``. Like the
        ``cu_seqlens`` values themselves (read on the device only), this is a
        device-value caller contract — the host cannot see the lengths to
        check it, and the kernels read keys without re-checking the cache
        extent, so a violating call reads out of bounds.
    out : Optional[torch.Tensor]
        Caller-owned int32 ``[T, 2052]`` output; allocated when omitted.
    backend : str
        ``"auto"`` (default) or ``"specialized"``. Both resolve to the
        specialized SM107 kernel when it can serve the call; see the backend
        selection notes above for the failure behavior.

    Returns
    -------
    packed : torch.Tensor
        int32 ``[T, 2052]``: the selected token ids of each row —
        **request-local** logical positions, ``0`` naming the row's request's
        first token — sorted ascending, then ``-1`` padding; the last column
        holds the row's valid count. This is the packed-selection layout the
        SM107 QSA stage-2 sparse-attention path consumes (and the layout
        vLLM's Qwen QSA serving path exchanges between the stages).
        :func:`qsa_indexed_forward` is NOT a direct consumer: it takes
        absolute packed token ids and no count column, so feeding it requires
        adding each row's request start (``cu_seqlens[req]``) to the valid
        ids and overwriting the final count column with ``-1`` — and it has
        its own support matrix (SM100/SM103 at the supported cuDNN Frontend),
        which does not include this kernel's SM107 target, so that pairing
        also requires moving the indices to a supported device.
    """
    if backend not in QSA_TOPK_INDEXER_BACKENDS:
        raise ValueError(
            f"backend must be one of {QSA_TOPK_INDEXER_BACKENDS}, got {backend!r}."
        )
    _check_qsa_topk_indexer_inputs(qi, ck_cache, cu_seqlens, cpage_base, out)
    # Deferred handoff: kernels, JIT spec, loader cache and the backend
    # support check live under flashinfer/experimental/qsa_topk_indexer/.
    from .experimental.qsa_topk_indexer.backend import run, unservable_reason

    reason = unservable_reason(qi)
    if reason is not None:
        qsa_topk_indexer_fallback_reasons.append(reason)
        raise NotImplementedError(
            f"qsa_topk_indexer cannot run the specialized kernel ({reason}), "
            "and FlashInfer has no composable fallback implementation of this "
            "contract; use the serving stack's generic indexer path instead."
        )
    if out is None:
        out = torch.empty(
            (qi.shape[0], QSA_INDEXER_PACKED_WIDTH),
            dtype=torch.int32,
            device=qi.device,
        )
    run(out, qi, ck_cache, cu_seqlens, cpage_base)
    qsa_topk_indexer_dispatch_stats["specialized"] += 1
    return out


def _check_qsa_prefill_topk_indexer_inputs(
    q: torch.Tensor,
    compressed_keys: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths_for_rows: torch.Tensor,
    max_row_keys: int,
    out: Optional[torch.Tensor],
) -> None:
    per_row = (
        ("row_starts", row_starts, torch.int32),
        ("row_ends", row_ends, torch.int32),
        ("query_positions", query_positions, torch.int64),
        ("sequence_lengths_for_rows", sequence_lengths_for_rows, torch.int32),
    )
    tensors = (("q", q), ("compressed_keys", compressed_keys)) + tuple(
        (name, t) for name, t, _ in per_row
    )
    if not all(t.is_cuda for _, t in tensors):
        raise ValueError("qsa_prefill_topk_indexer requires CUDA tensors.")
    device = q.device
    for name, t in tensors:
        if t.device != device:
            raise ValueError(f"{name} must be on {device}, got {t.device}.")
    if q.dtype not in QSA_PREFILL_INDEXER_DTYPES or compressed_keys.dtype != q.dtype:
        raise ValueError(
            "q and compressed_keys must both be bfloat16 or both be float8_e4m3fn."
        )
    if q.ndim != 3 or q.shape[1:] != (QSA_INDEXER_NUM_HEADS, QSA_INDEXER_HEAD_DIM):
        raise ValueError(
            f"q must have shape [rows, {QSA_INDEXER_NUM_HEADS}, "
            f"{QSA_INDEXER_HEAD_DIM}], got {tuple(q.shape)}."
        )
    if compressed_keys.ndim != 3 or compressed_keys.shape[1:] != (
        1,
        QSA_INDEXER_HEAD_DIM,
    ):
        raise ValueError(
            f"compressed_keys must have shape [num_keys, 1, {QSA_INDEXER_HEAD_DIM}], "
            f"got {tuple(compressed_keys.shape)}."
        )
    rows = q.shape[0]
    for name, t, dtype in per_row:
        if t.dtype != dtype:
            raise ValueError(f"{name} must be {dtype}, got {t.dtype}.")
        if t.shape != (rows,):
            raise ValueError(f"{name} must have shape [{rows}], got {tuple(t.shape)}.")
    for name, t in tensors:
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous.")
        # The kernel reads raw storage, which holds the opposite sign of a
        # lazy negative view (the dtypes above are real, so there is no
        # conjugate bit to check).
        if t.is_neg():
            raise ValueError(f"{name} must not be a lazy negative view.")
    # The kernel uses 16-byte vector loads on the BF16 buffers. Fresh torch
    # allocations are aligned; only storage-offset views can fail this. FP8
    # inputs are widened into fresh buffers first, so they need no alignment.
    for name, t in (("q", q), ("compressed_keys", compressed_keys)):
        if t.dtype == torch.bfloat16 and t.data_ptr() % 16:
            raise ValueError(f"{name} must be 16-byte aligned (storage-offset view).")
    if isinstance(max_row_keys, bool) or not isinstance(max_row_keys, int):
        raise ValueError("max_row_keys must be a Python int.")
    if not 0 <= max_row_keys <= compressed_keys.shape[0]:
        raise ValueError(
            "max_row_keys must be in [0, num_keys]; got "
            f"{max_row_keys} with num_keys={compressed_keys.shape[0]}."
        )
    if out is not None:
        if out.device != device or out.dtype != torch.int32:
            raise ValueError("out must be an int32 tensor on the input device.")
        if out.shape != (rows, QSA_PREFILL_INDEXER_WIDTH) or not out.is_contiguous():
            raise ValueError(
                f"out must be contiguous with shape [rows, {QSA_PREFILL_INDEXER_WIDTH}], "
                f"got {tuple(out.shape)}."
            )
        if out.data_ptr() % 16:
            raise ValueError("out must be 16-byte aligned (storage-offset view).")
        if out.is_neg():
            raise ValueError("out must not be a lazy negative view.")
        # Rows are written while other rows are still reading the inputs.
        out_lo = out.data_ptr()
        out_hi = out_lo + out.numel() * out.element_size()
        for name, t in tensors:
            t_lo = t.data_ptr()
            t_hi = t_lo + t.numel() * t.element_size()
            if out_lo < t_hi and t_lo < out_hi:
                raise ValueError(f"out must not share storage with {name}.")


@flashinfer_experimental_api(
    feature="QSA stage-1 prefill top-k block indexer (BF16 or FP8 flat compressed keys, SM107)"
)
def qsa_prefill_topk_indexer(
    q: torch.Tensor,
    compressed_keys: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths_for_rows: torch.Tensor,
    max_row_keys: int,
    out: Optional[torch.Tensor] = None,
    *,
    backend: str = "auto",
    longest_request_rows: Optional[int] = None,
) -> torch.Tensor:
    r"""Select the top-scoring compressed key blocks for every prefill query
    row (QSA stage 1) over a flat BF16 or FP8 (e4m3) key tensor with per-row
    key ranges, and expand them to token indices.

    This is the flat-key counterpart of :func:`qsa_topk_indexer`: one call
    covers all new tokens of a prefill batch, each request's compressed keys
    are one contiguous run of ``compressed_keys``, and a request with a cached
    prefix simply has rows whose key range already starts long.

    Row ``r`` scores key rows ``[row_starts[r], row_ends[r])`` (``n_r``
    blocks) as ``sum_h relu(q[r, h] . key)`` over the ``4`` index heads and
    keeps the ``min(n_r, 512)`` best. Each kept block ``b`` (relative to
    ``row_starts[r]``) is written as the ``4`` token ids ``4b .. 4b + 3``;
    the partial causal tail (the tokens from ``4 * ((pos + 1) // 4)`` through
    ``pos``, at most ``3``) follows the last block, then ``-1`` padding.

    FP8 (e4m3) queries and keys, the dtype of an FP8 indexer cache, are
    widened to BF16 inside the call. Every e4m3 value is a BF16 value, so the
    scores are those of the stored FP8 values and the selection rule below is
    unchanged.

    Selection rule. Scores are accumulated in float32 from exact BF16
    products. Every selected block's exact score is at least the exact
    512th-best score of the row minus a float32 rounding tolerance, selected
    blocks are distinct, and the output is bitwise repeatable: among blocks
    whose float32 scores are equal, the lower block index is kept. Blocks
    appear in no particular order within a row; consumers must not rely on
    one. Valid entries are always a contiguous prefix of the row.

    Parameters
    ----------
    q : torch.Tensor
        BF16 or FP8 (``torch.float8_e4m3fn``) indexer queries, shape
        ``[rows, 4, 128]``.
    compressed_keys : torch.Tensor
        Compressed keys of the same dtype as ``q``, shape
        ``[num_keys, 1, 128]``.
    row_starts, row_ends : torch.Tensor
        int32 ``[rows]`` half-open key range of each row. Must satisfy
        ``0 <= row_starts <= row_ends <= num_keys``; values are read on the
        device only and are a caller contract.
    query_positions : torch.Tensor
        int64 ``[rows]`` token position of each row within its sequence
        (prefix included).
    sequence_lengths_for_rows : torch.Tensor
        int32 ``[rows]`` length of each row's sequence. Part of the serving
        call signature; ``query_positions < sequence_lengths_for_rows`` is a
        caller contract and the kernel does not read this tensor.
    max_row_keys : int
        Host-side upper bound of ``row_ends - row_starts`` over all rows. It
        must really bound every row: the per-row ranges are not read back to
        the host, and a longer row is undefined behavior. The candidate
        workspace and the scoring pass are planned from this value, so a
        loose bound above 512 costs both even when no row has that many
        visible blocks; pass the tightest bound available.
    longest_request_rows : Optional[int]
        Host-side number of rows of the request with the greatest actual
        visible-block count, i.e. the largest ``row_ends - row_starts`` of
        any of its rows (the largest row count if several requests tie); for
        a single request it is ``rows``. It is defined by the requests, not
        by ``max_row_keys``, which may be a loose bound that no request
        reaches. Only read by the ``"auto"`` gate. The count cannot be
        derived from the other arguments, so when it is omitted ``"auto"``
        serves only calls with ``max_row_keys <= 512``.
    out : Optional[torch.Tensor]
        Caller-owned int32 ``[rows, 2051]`` output; allocated when omitted.
    backend : str
        ``"auto"`` (default) or ``"specialized"``. ``"auto"`` dispatches the
        specialized SM107 kernel only inside the gate where it was measured
        faster than the serving stack's own indexer (``max_row_keys <= 512``,
        or at least 512 rows in the request with the longest context:
        ``longest_request_rows >= 512``; FP8 inputs need 1024 instead of
        512); outside that gate, on
        other devices, or with ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1``
        the call raises ``NotImplementedError`` (FlashInfer has no other
        implementation of this contract) and the reason is appended to
        ``flashinfer.qsa.qsa_prefill_topk_indexer_fallback_reasons`` (a
        bounded history of the most recent 64 reasons).
        ``"specialized"`` runs the kernel for every call it can execute
        correctly, regardless of the performance gate, and is never replaced
        by another backend.

    Returns
    -------
    selected : torch.Tensor
        int32 ``[rows, 2051]`` token ids relative to the row's own sequence
        start, ``-1`` padded.

    Notes
    -----
    No input is modified. The kernel runs on the current CUDA stream and is
    safe to capture in a CUDA graph (warm up once before capture to build
    the JIT module).
    """
    if backend not in QSA_PREFILL_TOPK_INDEXER_BACKENDS:
        raise ValueError(
            f"backend must be one of {QSA_PREFILL_TOPK_INDEXER_BACKENDS}, got {backend!r}."
        )
    _check_qsa_prefill_topk_indexer_inputs(
        q,
        compressed_keys,
        row_starts,
        row_ends,
        query_positions,
        sequence_lengths_for_rows,
        max_row_keys,
        out,
    )
    from .experimental.qsa_prefill_topk_indexer.backend import run, unservable_reason

    if longest_request_rows is not None and (
        isinstance(longest_request_rows, bool)
        or not isinstance(longest_request_rows, int)
        or not 0 <= longest_request_rows <= q.shape[0]
    ):
        raise ValueError(
            "longest_request_rows must be an int in [0, rows], got "
            f"{longest_request_rows!r} with rows={q.shape[0]}."
        )
    reason = unservable_reason(
        q,
        compressed_keys,
        max_row_keys,
        explicit=(backend == "specialized"),
        longest_request_rows=longest_request_rows,
    )
    if reason is not None:
        qsa_prefill_topk_indexer_fallback_reasons.append(reason)
        raise NotImplementedError(
            f"qsa_prefill_topk_indexer does not run the specialized kernel ({reason}), "
            "and FlashInfer has no other implementation of this contract; use the "
            "serving stack's own indexer path instead."
        )
    if out is None:
        out = torch.empty(
            (q.shape[0], QSA_PREFILL_INDEXER_WIDTH), dtype=torch.int32, device=q.device
        )
    if q.shape[0] > 0:
        run(
            out,
            q,
            compressed_keys,
            row_starts,
            row_ends,
            query_positions,
            sequence_lengths_for_rows,
            max_row_keys,
        )
    qsa_prefill_topk_indexer_dispatch_stats["specialized"] += 1
    return out
