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

from typing import Optional, Tuple

import torch

from .api_logging import flashinfer_experimental_api

# Thin experimental entry points; validation of each backend's contract,
# launch binding and JIT registration live in
# flashinfer.experimental.sm120_dsa_indexer (backend="sm120"),
# flashinfer.experimental.dsa_indexer_sm120_cute (backend="sm120_cute") and
# flashinfer.experimental.sm90_dsa_indexer (backend="sm90").

_FEATURE = (
    "DSA indexer top-k selection (sm120: FP8 / MXFP4 32/64x128 on SM120; "
    "sm120_cute: FP8 4x128 on SM120; "
    "sm90: BF16 4x128 on SM90)"
)
_LOGITS_FEATURE = (
    "DSA indexer logits (sm90: BF16 4x128 on SM90; "
    "sm80: FP8 8x128 with head weights and key scales on SM8x)"
)

_CAKE_REMOVED = (
    "the Cake DSA indexer training form was removed from FlashInfer; "
    "flashinfer.dsa_indexer.dsa_indexer_det_topk takes backend='sm120' only"
)


@flashinfer_experimental_api(feature=_FEATURE)
def dsa_indexer_det_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    w: Optional[torch.Tensor],
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    *,
    top_k: int = 2048,
    softmax_scale: Optional[float] = None,
    q_causal_offsets: Optional[torch.Tensor] = None,
    ratio: int = 1,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    workspace_buffer: Optional[torch.Tensor] = None,
    indices: Optional[torch.Tensor] = None,
    scores: Optional[torch.Tensor] = None,
    return_scores: bool = True,
    backend: str,
    k_scale: Optional[torch.Tensor] = None,
    q_scale: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    context_lens: Optional[torch.Tensor] = None,
    enable_pdl: Optional[bool] = None,
    candidate_blocks: Optional[torch.Tensor] = None,
    candidate_block_size: int = 8,
    candidate_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    r"""Fused DSA indexer scoring and exact top-k selection (DeepSeek Sparse
    Attention indexer): the experimental FP8 / MXFP4 serving form on SM120
    (``backend="sm120"``), its FP8 four-head ragged form
    (``backend="sm120_cute"``) and the BF16 four-head form without head weights
    on SM90 (``backend="sm90"``, Qwen3.8's QSA indexer).

    The Cake training form was removed from FlashInfer;
    ``backend="cake"`` raises a ``ValueError``.

    Every row selects the exact global top ``min(top_k, visible)`` keys of its
    visible prefix, ranked by score descending then key id descending
    (``+0.0 == -0.0`` for ranking), and returns them in ascending id order with
    aligned scores (the paged form: below).

    Parameters
    ----------
    q : torch.Tensor
        FP8 (e4m3) ``[T, H, 128]`` indexer queries, ``H`` in {32, 64}; packed
        MXFP4 ``[T, H, 64]`` with ``q_scale`` (see ``backend``).
    k : torch.Tensor
        FP8 (e4m3) ``[Tkv, 128]`` packed indexer keys; packed MXFP4
        ``[Tkv, 64]`` with ``q_scale``; the paged form: the paged indexer cache
        (see ``block_table``).
    w : Optional[torch.Tensor]
        FP32 ``[T, H]`` head weights carrying the query scale and every
        softmax / head scale; ``None`` with ``backend="sm90"`` (no weights).
    cu_seqlens_q, cu_seqlens_k : torch.Tensor
        int32 ``[S + 1]`` independent query and key segment boundaries on the
        device (``cu_seqlens_q[-1] == T``, ``cu_seqlens_k[-1] == Tkv``).  They
        are not read on the host.
    top_k : int
        Output slots per query, ``1 <= top_k <= 4096`` (default 2048).
    softmax_scale : Optional[float]
        Must be ``None``: every scale is folded into ``w``.
    q_causal_offsets : Optional[torch.Tensor]
        int64 ``[S]`` per-segment query offsets on the device.  Key ``j`` is
        visible to the query at segment-local position ``u`` iff ``j < Lk`` and
        ``j < floor((offset + u + 1) / ratio)``; without offsets ``offset = Lk -
        Lq`` for ``ratio == 1`` (queries are the tail of their key prefix) and
        ``0`` for compressed keys.  Negative offsets, empty segments and rows
        without visible keys are defined (the row is all padding).
    ratio : int
        Key compression ratio, ``>= 1`` (normally 1).
    max_seqlen_q : Optional[int]
        Accepted for signature parity; not used.
    max_seqlen_k : Optional[int]
        The caller's bound on every key segment (``max(cu_seqlens_k[1:] -
        cu_seqlens_k[:-1])``); the results are bitwise identical with and
        without it.  It must bound every segment's keys, and lets a call of
        short segments skip the long-row launches.
    workspace_buffer : Optional[torch.Tensor]
        ``backend="sm90"``: the fp32 score workspace of the ragged form (any
        dtype, read as bytes; default: 512 MB allocated per call).  Rows are
        scored and selected in equal chunks of a multiple of 64 rows whose
        scores fit it.  ``"sm120"`` and ``"sm120_cute"``: accepted for signature
        parity; not used.
    indices, scores : Optional[torch.Tensor]
        Caller-owned ``[T, top_k]`` int32 / float32 outputs; allocated when
        omitted.
    return_scores : bool
        ``False``: indices only; ``scores`` must be omitted and ``None`` is
        returned in its place; the score writes are skipped.
    backend : str
        Required; ``"sm120"``: the serving form on SM120, with FP8 (e4m3) ``q [T, H, 128]`` and ``k [Tkv, 128]``,
        ``H`` in {32, 64}, a per-key FP32 ``k_scale``, and ``w`` carrying the
        query scale and every softmax / head scale (``softmax_scale`` must be
        ``None``); ``s[t, j] = k_scale[j] * sum_h w[t, h] * relu(q[t, h] .
        k[j])``, bit-identical to DeepGEMM's ``fp8_mqa_logits`` on SM120.
        With ``q_scale``, MXFP4 instead: packed e2m1 ``q [T, H, 64]`` and
        ``k [Tkv, 64]`` (uint8 / int8, element ``2i`` in the low nibble) with
        int32 ``q_scale [T, H]`` and ``k_scale [Tkv]`` (four ue8m0 bytes, byte
        ``j`` scaling elements ``[32j, 32j + 32)``), bit-identical to
        DeepGEMM's FP4 ``fp8_fp4_mqa_logits``.
        ``top_k <= 4096``; ``max_seqlen_q`` and ``workspace_buffer`` are not
        used.  A selected ``-0.0`` score is returned as ``+0.0``.  Only
        SM12x GPUs are supported.
        ``"sm90"``: BF16 ``q [T, 4, 128]`` and ``k [Tkv, 128]`` (or ``[Tkv, 1,
        128]``), ``w``, ``k_scale`` and ``q_scale`` ``None``;
        ``s[t, j] = sum_h relu(q[t, h] . k[j])`` in fp32, unscaled
        (bit-identical to SGLang's TileLang QSA scorers at unit scale);
        ``top_k == 512``.  The paged form takes ``q [B, next_n, 4, 128]``
        (a head slice of a wider tensor is read in place), ``next_n <= 4``, and
        a BF16 cache of 16-key pages ``k [pages, 16, 128]`` (or ``[pages, 16,
        1, 128]``), and returns its rows in ascending id order with aligned
        scores like the ragged form.  ``enable_pdl`` and the candidate
        arguments are not supported.  Only SM90 GPUs are supported.
        ``"sm120_cute"``: the ragged FP8 form of ``"sm120"`` with ``q [T, 4,
        128]``, ``top_k == 2048`` and ``return_scores=False``, written in CuTe
        DSL (needs ``nvidia-cutlass-dsl``).  For finite scores the ids equal
        those of ``"sm120"`` on ``q`` and ``w`` padded with zeros to 32 heads.
        The first call compiles the kernels, so make one before capturing a CUDA
        graph.  ``indices`` must not overlap an input.  A segment of
        ``cu_seqlens_k`` counts as its part inside the keys, and is empty if it
        ends before it starts.  ``enable_pdl`` and the candidate arguments are
        not supported.  Only SM12x GPUs are supported.
    k_scale : Optional[torch.Tensor]
        Per-key dequantization scale: FP32 ``[Tkv]`` for FP8 keys
        (contiguous), int32 ``[Tkv]`` block scales for MXFP4 keys.
    q_scale : Optional[torch.Tensor]
        int32 ``[T, H]`` MXFP4 block scales of ``q``; selects the MXFP4 form.
    block_table, context_lens : Optional[torch.Tensor]
        The paged (decode) form: ``q`` is
        ``[B, next_n, H, D]`` (``q_scale [B, next_n, H]`` for MXFP4), ``k`` the
        paged indexer cache whose page ``p`` starts at byte
        ``p * k.stride(0) * k.element_size()`` and holds ``k.shape[1]`` key rows
        (128 e4m3 / 64 packed MXFP4 bytes each) followed by their scales (FP32 /
        int32 ue8m0 x4), ``w [B * next_n, H]``, int32 ``block_table
        [B, max_blocks]`` and int32 ``context_lens [B, next_n]`` (row ``j`` of
        request ``b`` sees keys ``[0, context_lens[b, j])``; every length must lie in
        ``[0, block_table.shape[1] * k.shape[1]]``, which is not checked on the
        device).
        ``cu_seqlens_q``, ``cu_seqlens_k`` and ``k_scale`` are ``None``;
        ``next_n`` (speculative-decoding verify: drafts + 1) is 1 to 16.  The
        outputs are ``[B * next_n, top_k]``
        request-local key positions: each row's exact top ``min(top_k, len)``
        set (the ragged form's ranking) in no particular order, then ``-1``;
        the scores are bit-identical to DeepGEMM's
        ``fp8_fp4_paged_mqa_logits``.  The launches depend only on the batch
        shape and ``block_table.shape[1] * k.shape[1]`` (the longest possible
        row): a CUDA graph captured once replays for any ``context_lens``.  The
        logits go through a per-device ``[B * next_n, that length]`` fp32
        buffer, so calls on concurrent streams of a device must not overlap;
        run one call outside capture before capturing a graph.
        ``q_causal_offsets``, ``ratio``, ``max_seqlen_k`` and
        ``workspace_buffer`` do not apply.
    enable_pdl : Optional[bool]
        Programmatic dependent launch: each kernel's
        launch and setup overlap the previous kernel's end; ``None``: on where
        the device supports it.
    candidate_blocks : Optional[torch.Tensor]
        int32 ``[B * next_n, C]`` (paged) or ``[T, C]`` (ragged) block ids,
        local to the row's request, of ``candidate_block_size`` keys each; any
        order, with duplicates and ``-1`` padding allowed (DeepSeek-V4.1's
        consumer layers).  Paged: a row ranks only the visible keys of its
        listed blocks, with the plain form's ids and scores over them, and
        ``C * candidate_block_size <= 16384``.  Ragged: a row ranks all its
        visible keys with the unlisted ones at ``-inf``, so a row with fewer
        than ``top_k`` listed keys also returns unlisted keys (score
        ``-inf``, not padding).  The call's key bound (``max_seqlen_k``, else
        ``k.shape[0]``) is at most 393216 blocks: with a long concatenated
        ``k``, pass ``max_seqlen_k``.  ``C`` and the block size fix the
        launches, so a captured graph replays for any lists.
    candidate_block_size : int
        Keys a candidate block: a power of two from 8 to
        ``min(k.shape[1], 128)``; 8 or 16 with ``candidate_out``.
    candidate_out : Optional[torch.Tensor]
        Not with ``candidate_blocks``: int32 ``[B * next_n, C]`` (paged) or
        ``[T, C]`` (ragged), ``C <= 4096``, that also receives each row's top
        ``min(C, blocks)`` blocks of ``candidate_block_size`` request-local
        keys, in no particular order, then ``-1`` (DeepSeek-V4.1's candidate
        source layer).
        A block's score is the largest score of its visible keys; the row's
        newest block, and a block with a NaN score, rank first.  Ties go to the
        larger block id.  The row's own top-k is returned as without it.

    Returns
    -------
    indices : torch.Tensor
        int32 ``[T, top_k]`` segment-local key ids, ascending within the row
        (the paged form: request-local, in no particular order), unique;
        unused tail slots hold ``-1``.
    scores : Optional[torch.Tensor]
        ``None`` with ``return_scores=False``; else FP32 ``[T, top_k]`` scores
        aligned with ``indices`` (a selected ``-0.0`` is returned as ``+0.0``);
        tail slots hold ``-inf``.

    Identical inputs give identical ids and score bits; the result does not
    depend on the internal query / key partition or on the program the host
    dispatches for the geometry.  The ragged form never materializes a
    ``[T, Tkv]`` matrix, and no call synchronizes with the host, so calls can
    be captured into a CUDA graph.  Finite inputs are the normal domain: with NaN / inf /
    overflowing inputs the operator returns with the output structure intact
    and the kernels never hang.
    """
    if backend == "cake":
        raise ValueError(_CAKE_REMOVED)
    if backend not in ("sm120", "sm120_cute", "sm90"):
        raise ValueError(
            "DSA indexer top-k supports backend='sm120', 'sm120_cute' or 'sm90', "
            f"got {backend!r}"
        )
    paged = block_table is not None or context_lens is not None
    if softmax_scale is not None:
        raise ValueError(
            f"backend={backend!r} takes all scales folded into w; pass softmax_scale=None"
        )
    if backend == "sm90":
        _check_sm90_args(
            w, k_scale, q_scale, enable_pdl, candidate_blocks, candidate_out
        )
    elif w is None:
        raise ValueError(f"backend={backend!r} requires w")
    if backend == "sm120_cute":
        _check_sm120_cute_args(
            paged,
            cu_seqlens_q,
            cu_seqlens_k,
            k_scale,
            q_scale,
            scores,
            return_scores,
            enable_pdl,
            candidate_blocks,
            candidate_out,
        )
        from .experimental.dsa_indexer_sm120_cute import (
            dsa_indexer_det_topk as sm120_cute_topk,
        )

        return sm120_cute_topk(
            q,
            k,
            w,
            cu_seqlens_q,
            cu_seqlens_k,
            k_scale=k_scale,
            top_k=top_k,
            q_causal_offsets=q_causal_offsets,
            ratio=ratio,
            max_seqlen_k=max_seqlen_k,
            indices=indices,
        )
    if paged:
        if block_table is None or context_lens is None:
            raise ValueError("the paged form needs both block_table and context_lens")
        if cu_seqlens_q is not None or cu_seqlens_k is not None or k_scale is not None:
            raise ValueError(
                "the paged form takes cu_seqlens_q=None, cu_seqlens_k=None and k_scale=None"
                " (the scales live in the pages)"
            )
        if q_causal_offsets is not None or ratio != 1 or max_seqlen_k is not None:
            raise ValueError(
                "q_causal_offsets, ratio and max_seqlen_k apply to the ragged form only"
            )
        if backend == "sm90":
            from .experimental.sm90_dsa_indexer import (
                dsa_indexer_det_topk_paged as sm90_paged,
            )

            return sm90_paged(
                q,
                k,
                context_lens,
                block_table,
                top_k=top_k,
                indices=indices,
                scores=scores,
                return_scores=return_scores,
            )
        from .experimental.sm120_dsa_indexer import dsa_indexer_det_topk_paged

        return dsa_indexer_det_topk_paged(
            q,
            k,
            w,
            context_lens,
            block_table,
            top_k=top_k,
            max_context_len=block_table.shape[1] * k.shape[1],
            page_rows=k.shape[1],
            q_scale=q_scale,
            indices=indices,
            scores=scores,
            return_scores=return_scores,
            enable_pdl=enable_pdl,
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            candidate_out=candidate_out,
        )
    if cu_seqlens_q is None or cu_seqlens_k is None:
        raise ValueError("the ragged form needs cu_seqlens_q and cu_seqlens_k")
    if backend == "sm90":
        from .experimental.sm90_dsa_indexer import (
            dsa_indexer_det_topk as sm90_ragged,
        )

        return sm90_ragged(
            q,
            k,
            cu_seqlens_q,
            cu_seqlens_k,
            top_k=top_k,
            q_causal_offsets=q_causal_offsets,
            ratio=ratio,
            max_seqlen_k=max_seqlen_k,
            workspace_buffer=workspace_buffer,
            indices=indices,
            scores=scores,
            return_scores=return_scores,
        )
    if k_scale is None:
        raise ValueError("backend='sm120' requires k_scale")
    from .experimental.sm120_dsa_indexer import (
        dsa_indexer_det_topk as sm120_dsa_indexer_topk,
    )

    return sm120_dsa_indexer_topk(
        q,
        k,
        w,
        cu_seqlens_q,
        cu_seqlens_k,
        k_scale=k_scale,
        q_scale=q_scale,
        top_k=top_k,
        q_causal_offsets=q_causal_offsets,
        ratio=ratio,
        max_seqlen_k=max_seqlen_k,
        indices=indices,
        scores=scores,
        return_scores=return_scores,
        enable_pdl=enable_pdl,
        candidate_block_size=candidate_block_size,
        candidate_out=candidate_out,
        candidate_blocks=candidate_blocks,
    )


def _check_sm90_args(w, k_scale, q_scale, enable_pdl, candidate_blocks, candidate_out):
    if w is not None or k_scale is not None or q_scale is not None:
        raise ValueError(
            "backend='sm90' scores BF16 q and k without head weights or scales: "
            "pass w=None, k_scale=None and q_scale=None"
        )
    if enable_pdl or candidate_blocks is not None or candidate_out is not None:
        raise ValueError(
            "backend='sm90' does not support enable_pdl or candidate blocks"
        )


def _check_sm120_cute_args(
    paged,
    cu_seqlens_q,
    cu_seqlens_k,
    k_scale,
    q_scale,
    scores,
    return_scores,
    enable_pdl,
    candidate_blocks,
    candidate_out,
):
    if paged:
        raise ValueError("backend='sm120_cute' supports the ragged form only")
    if cu_seqlens_q is None or cu_seqlens_k is None:
        raise ValueError("the ragged form needs cu_seqlens_q and cu_seqlens_k")
    if k_scale is None or q_scale is not None:
        raise ValueError(
            "backend='sm120_cute' takes FP8 q and k: pass k_scale and q_scale=None"
        )
    if return_scores or scores is not None:
        raise ValueError(
            "backend='sm120_cute' returns indices only: pass return_scores=False"
        )
    if enable_pdl or candidate_blocks is not None or candidate_out is not None:
        raise ValueError(
            "backend='sm120_cute' does not support enable_pdl or candidate blocks"
        )


@flashinfer_experimental_api(feature=_LOGITS_FEATURE)
def dsa_indexer_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    w: Optional[torch.Tensor],
    row_starts: Optional[torch.Tensor],
    row_ends: Optional[torch.Tensor],
    *,
    max_row_keys: Optional[int] = None,
    min_scored_len: int = 0,
    out: Optional[torch.Tensor] = None,
    backend: str,
    block_table: Optional[torch.Tensor] = None,
    context_lens: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    r"""DSA indexer scores (logits) without the selection: the scoring half of
    :func:`dsa_indexer_det_topk`, for callers that select with
    :func:`flashinfer.top_k_ragged_transform` (non-deterministic, faster).

    Ragged form (prefill)::

        logits, col_starts = dsa_indexer_logits(
            q, k, None, row_starts, row_ends, max_row_keys=W, backend="sm90")
        lengths = row_ends - row_starts
        ids = top_k_ragged_transform(
            logits, offsets, lengths, 512, row_starts=col_starts)

    Paged form (decode)::

        logits, _ = dsa_indexer_logits(
            q, k_cache, None, None, None, block_table=bt, context_lens=lens,
            backend="sm90")
        ids = top_k_ragged_transform(logits, offsets, lens.flatten(), 512)

    Parameters
    ----------
    q : torch.Tensor
        ``backend="sm90"``: BF16 ``[T, 4, 128]`` (paged: ``[B, next_n, 4, 128]``,
        ``next_n <= 4``; a head slice of a wider tensor is read in place).
        ``backend="sm80"``: ``float8_e4m3fn [T, 8, 128]`` (paged: ``[B, next_n, 8, 128]``,
        ``next_n`` in ``{1, 2, 4}``).
    k : torch.Tensor
        ``backend="sm90"``: BF16 ``[Tkv, 128]`` (or ``[Tkv, 1, 128]``) packed keys;
        paged: a cache of 16-key pages ``[pages, 16, 128]`` (or ``[pages, 16, 1, 128]``).
        ``backend="sm80"``: ``float8_e4m3fn [Tkv, 128]`` (or ``[Tkv, 1, 128]``);
        paged: ``uint8 [pages, block_size, 1, 132]`` where ``block_size`` is a power of two >= 16.
    w : Optional[torch.Tensor]
        Head weights. ``backend="sm90"``: must be ``None`` (no head weights).
        ``backend="sm80"``: required float32 ``[T, 8]`` (ragged) or ``[B * next_n, 8]`` (paged).
    row_starts, row_ends : Optional[torch.Tensor]
        int32 ``[T]`` on the device: row ``r`` scores keys ``[row_starts[r],
        row_ends[r])`` of ``k`` (any windows, e.g. a request's causal prefix).
        ``None`` in the paged form.
    max_row_keys : Optional[int]
        Host bound on every ragged window's length; sizes the output (see
        :func:`flashinfer.experimental.sm90_dsa_indexer.logits_width`).
    min_scored_len : int
        Ragged rows with at most this many keys are not scored (their logits
        stay unwritten): pass the top-k's ``k`` when the top-k selects every
        key of such rows without reading them, as
        :func:`flashinfer.top_k_ragged_transform` does on SM90 for ``k == 512``.
        Must be ``0`` on ``backend="sm80"``.
    out : Optional[torch.Tensor]
        Caller-owned fp32 output; must not overlap any input storage on ``backend="sm80"``.
        Allocated when omitted.
        ``backend="sm90"``: ragged ``[T, >= logits_width(max_row_keys)]`` with a unit column
        stride, a row pitch that is a multiple of 4 and a 16-byte aligned base; paged
        ``[B * next_n, >= block_table.shape[1] * 16]`` with a unit column stride.
        ``backend="sm80"``: ragged ``[T, >= max_row_keys]`` with a unit column stride; paged
        ``[B * next_n, W]`` with a unit column stride (pass ``W >= min(block_table.shape[1] *
        block_size, max_context_len)`` to avoid truncating keys, or pass ``max_row_keys`` when
        ``out`` is omitted).
    backend : str
        Required; ``"sm90"``: ``s[t, j] = sum_h relu(q[t, h] . k[j])`` in fp32,
        unscaled, bit-identical to SGLang's TileLang QSA scorers at unit
        scale.  Only SM90 GPUs are supported.
        ``"sm80"``: ``s[t, j] = k_scale[j] * sum_h w[t, h] * relu(q[t, h] .
        k[j])`` in fp32 for float8_e4m3fn ``q [T, 8, 128]`` and ``k [Tkv, 128]``
        (paged: a ``uint8 [pages, block_size, 1, 132]`` cache whose pages hold
        the keys' values, then their fp32 scales), float32 ``w [T, 8]`` and
        ``k_scale [Tkv]`` (ragged only).  Ragged requires ``|w| <= FLT_MAX / 2**8``.
        Paged requires ``|w|`` and the cache's key scales ``<= FLT_MAX / 16``
        (compiled without FTZ; FP8 NaN bytes are preserved, finite subnormals map to normal FP16).
        Ragged columns start at 0 for every row (``col_starts`` is ``None``);
        paged columns are absolute positions.  The output width is the width
        of ``out``, or ``max_row_keys`` when ``out`` is omitted (the paged
        form needs one of them, and its ``block_table.shape[1] * 16`` bound
        above does not apply: a token's context may be as long as
        ``block_table.shape[1] * block_size``).  Keys at or beyond that width
        are not scored, so pass at least the longest window or context.
        SM8x GPUs only.
    k_scale : Optional[torch.Tensor]
        ``backend="sm80"`` ragged form: float32 ``[Tkv]`` key scales; ``None``
        with ``backend="sm90"``.
    block_table, context_lens : Optional[torch.Tensor]
        The paged form: int32 ``[B, max_blocks]`` and int32 ``[B, next_n]``;
        row ``j`` of request ``b`` scores keys ``[0, context_lens[b, j])``
        (``backend="sm90"``: length at most ``block_table.shape[1] * 16``;
        ``backend="sm80"``: clamped to ``min(block_table.shape[1] * block_size, out.shape[1])``,
        with out-of-range page IDs ``< 0`` or ``>= k.shape[0]`` guarded and writing ``0.0``).

    Returns
    -------
    logits : torch.Tensor
        fp32.  Ragged: ``[T, width]``, row ``r``'s score of key ``row_starts[r]
        + j`` at column ``col_starts[r] + j`` (``backend="sm80"``: column ``j``).
        Paged: ``[B * next_n, width]``, where ``width`` is ``block_table.shape[1] * 16``
        on ``backend="sm90"`` and ``out.shape[1]`` (or ``max_row_keys``) on ``backend="sm80"``;
        the score of key ``j`` is at column ``j``.
        Columns outside a row's keys are unspecified.
    col_starts : Optional[torch.Tensor]
        ``backend="sm90"`` ragged: int32 ``[T]``, each row's first column (``row_starts % 64``),
        the ``row_starts`` argument of :func:`flashinfer.top_k_ragged_transform`.
        ``backend="sm90"`` paged and all ``backend="sm80"`` forms: ``None`` (rows start at
        column 0).

    No call synchronizes with the host, so calls can be captured into a CUDA
    graph; the launches depend only on shapes and on ``max_row_keys`` /
    ``block_table.shape[1]``.
    """
    if backend == "sm80":
        return _dsa_indexer_logits_sm80(
            q,
            k,
            k_scale,
            w,
            row_starts,
            row_ends,
            max_row_keys=max_row_keys,
            min_scored_len=min_scored_len,
            out=out,
            block_table=block_table,
            context_lens=context_lens,
        )
    if backend != "sm90":
        raise ValueError(
            f"DSA indexer logits support backend='sm90' or 'sm80', got {backend!r}"
        )
    if k_scale is not None:
        raise ValueError("backend='sm90' has no key scales: pass k_scale=None")
    if w is not None:
        raise ValueError("backend='sm90' has no head weights: pass w=None")
    if block_table is not None or context_lens is not None:
        if block_table is None or context_lens is None:
            raise ValueError("the paged form needs both block_table and context_lens")
        if row_starts is not None or row_ends is not None or max_row_keys is not None:
            raise ValueError(
                "the paged form takes row_starts=None, row_ends=None and max_row_keys=None"
            )
        if min_scored_len:
            raise ValueError("min_scored_len applies to the ragged form only")
        from .experimental.sm90_dsa_indexer import dsa_indexer_logits_paged

        return dsa_indexer_logits_paged(q, k, context_lens, block_table, out=out), None
    if row_starts is None or row_ends is None or max_row_keys is None:
        raise ValueError("the ragged form needs row_starts, row_ends and max_row_keys")
    from .experimental.sm90_dsa_indexer import (
        dsa_indexer_logits as sm90_dsa_indexer_logits,
    )

    return sm90_dsa_indexer_logits(
        q,
        k,
        row_starts,
        row_ends,
        max_row_keys=max_row_keys,
        min_scored_len=min_scored_len,
        out=out,
    )


def _dsa_indexer_logits_sm80(
    q,
    k,
    k_scale,
    w,
    row_starts,
    row_ends,
    *,
    max_row_keys,
    min_scored_len,
    out,
    block_table,
    context_lens,
):
    if w is None:
        raise ValueError("backend='sm80' requires head weights w")
    if min_scored_len:
        raise ValueError("backend='sm80' scores every row: pass min_scored_len=0")
    if block_table is not None or context_lens is not None:
        if block_table is None or context_lens is None:
            raise ValueError("the paged form needs both block_table and context_lens")
        if row_starts is not None or row_ends is not None:
            raise ValueError("the paged form takes row_starts=None and row_ends=None")
        if k_scale is not None:
            raise ValueError(
                "the paged cache carries its key scales: pass k_scale=None"
            )
        from .experimental.sm80_dsa_indexer import dsa_indexer_logits_paged

        return (
            dsa_indexer_logits_paged(
                q, k, w, context_lens, block_table, max_row_keys=max_row_keys, out=out
            ),
            None,
        )
    if (
        k_scale is None
        or row_starts is None
        or row_ends is None
        or max_row_keys is None
    ):
        raise ValueError(
            "the ragged form needs k_scale, row_starts, row_ends and max_row_keys"
        )
    from .experimental.sm80_dsa_indexer import dsa_indexer_logits as sm80_logits

    return (
        sm80_logits(
            q, k, k_scale, w, row_starts, row_ends, max_row_keys=max_row_keys, out=out
        ),
        None,
    )
