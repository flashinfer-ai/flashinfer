"""QSA (Qwen Sparse Attention) indexer on SM90: block scoring and top-k selection.

The QSA indexer of Qwen3.8-Flash-Next picks, for every query token, the ``topk``
(512) compressed key blocks it attends to.  With ``q`` the 4-head index query
(``[rows, 4, 128]``) and ``k`` the compressed keys (one 128-d bf16 key per 4
tokens), the score of key ``j`` for row ``r`` is::

    score[r, j] = scale * sum_h relu(q[r, h, :] . k[j, :]),   scale = 1 / sqrt(128)

and a row may see the keys ``[row_starts[r], row_ends[r])`` (prefill) or the
first ``seq_len // 4`` keys of its sequence (decode / target verify).

Operators (all CUDA-graph capturable: no host synchronization; outputs can be
preallocated):

* :func:`qsa_indexer_score_prefill` -- WGMMA scorer over a packed key buffer.
* :func:`qsa_indexer_topk` -- exact top-512 per row over a score matrix.
* :func:`qsa_indexer_select_prefill` -- score + top-k for a prefill batch, with
  a bounded score workspace.
* :func:`qsa_indexer_score_decode` / :func:`qsa_indexer_select_decode` -- the
  decode / target-verify indexer over the paged compressed-key cache; the rows
  of one sequence share every key read.

Selected block ids are window-relative (``0 .. len-1``, i.e. request-relative
compressed block ids), in arbitrary order, padded with ``-1``; a row with at
most ``topk`` visible blocks selects all of them.  Exact ties at the cutoff are
broken arbitrarily.
"""

import functools
import math
from typing import Optional, Tuple

import torch

from ..api_logging import flashinfer_api

__all__ = [
    "qsa_indexer_score_prefill",
    "qsa_indexer_topk",
    "qsa_indexer_select_prefill",
    "qsa_indexer_score_decode",
    "qsa_indexer_select_decode",
    "prefill_scores_width",
]

TOPK = 512
HEADS = 4
HEAD_DIM = 128
COMPRESS_RATIO = 4
_ALIGN = 64  # column origin granularity of the aligned prefill score layout
# default score workspace of qsa_indexer_select_prefill (fp32)
_PREFILL_WORKSPACE_BYTES = 512 << 20


@functools.lru_cache(maxsize=None)
def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _check_sm90(t: torch.Tensor, name: str) -> None:
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    major, _ = torch.cuda.get_device_capability(t.device)
    if major != 9:
        raise NotImplementedError(
            f"flashinfer.qsa_ops indexer kernels target SM90 (Hopper); got compute capability {major}.x"
        )


def _i32(t: torch.Tensor) -> torch.Tensor:
    return (
        t
        if t.dtype == torch.int32 and t.is_contiguous()
        else t.to(torch.int32).contiguous()
    )


@functools.lru_cache(maxsize=4096)
def _key_splits(rows: int, width: int, sms: int) -> int:
    """Key-range splits per 64-row block.  The scorer runs one CTA per SM, so the
    cost of a split count ``s`` is (waves of the grid) x (64-key tiles per CTA,
    plus one tile of per-CTA setup); the cheapest count wins (ties: fewer splits)."""
    row_blocks = max(1, -(-rows // 64))
    tiles = max(1, -(-width // 64))
    best, best_cost = 1, None
    for s in range(1, min(64, tiles) + 1):
        cost = -(-(row_blocks * s) // sms) * (-(-tiles // s) + 1)
        if best_cost is None or cost < best_cost:
            best, best_cost = s, cost
    return best


def prefill_scores_width(max_row_len: int, aligned_columns: bool = True) -> int:
    """Score-matrix width :func:`qsa_indexer_score_prefill` needs for rows of at most
    ``max_row_len`` keys (a multiple of 4, so rows stay 16-byte aligned)."""
    w = int(max_row_len) + (_ALIGN if aligned_columns else 0)
    return max(4, -(-w // 4) * 4)


@flashinfer_api
def qsa_indexer_score_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    *,
    score_scale: Optional[float] = None,
    min_scored_len: int = 0,
    aligned_columns: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Score every query row against the keys of its window.

    Parameters
    ----------
    q : torch.Tensor
        ``[rows, 4, 128]`` bfloat16 index queries, contiguous.
    k : torch.Tensor
        ``[keys, 128]`` or ``[keys, 1, 128]`` bfloat16 packed compressed keys.
    row_starts, row_ends : torch.Tensor
        ``[rows]`` int32; row ``r`` sees keys ``[row_starts[r], row_ends[r])``.
    width : int
        Columns of the score matrix.  With ``aligned_columns=False`` it must cover
        the longest window; with ``aligned_columns=True`` it must cover
        ``row_starts % 64 + window length`` (see :func:`prefill_scores_width`).
    score_scale : float, optional
        Multiplier applied to the head sum; defaults to ``1 / sqrt(128)``.
    min_scored_len : int
        Rows whose window holds at most this many keys are not written (a top-k
        that selects all of them never reads their scores).
    aligned_columns : bool
        ``False``: SGLang's request-relative layout -- ``out[r, j]`` is the score
        of key ``row_starts[r] + j``.  ``True``: ``out[r, j]`` is the score of key
        ``(row_starts[r] // 64) * 64 + j``, so row ``r``'s window occupies columns
        ``[row_starts[r] % 64, row_starts[r] % 64 + len)``.  The aligned layout
        lets the kernel write whole tiles with TMA bulk stores (~10-20% faster);
        pass ``row_starts % 64`` as the top-k ``offsets``.
    out : torch.Tensor, optional
        ``[rows, >= width]`` float32 output (unit column stride; with aligned
        columns a 16-byte aligned base and a row pitch that is a multiple of 4).

    Returns
    -------
    torch.Tensor
        ``[rows, width]`` float32.  Only the window columns of each row are
        defined; everything else is unspecified.
    """
    _check_sm90(q, "q")
    if (
        q.dim() != 3
        or q.shape[1] != HEADS
        or q.shape[2] != HEAD_DIM
        or q.dtype != torch.bfloat16
    ):
        raise ValueError(
            f"q must be bfloat16 [rows, {HEADS}, {HEAD_DIM}], got {tuple(q.shape)} {q.dtype}"
        )
    if k.dim() == 3:
        if k.shape[1] != 1:
            raise ValueError(f"k must be [keys, 1, {HEAD_DIM}], got {tuple(k.shape)}")
        k = k[:, 0]
    if k.dim() != 2 or k.shape[1] != HEAD_DIM or k.dtype != torch.bfloat16:
        raise ValueError(
            f"k must be bfloat16 [keys, {HEAD_DIM}], got {tuple(k.shape)} {k.dtype}"
        )
    q = q.contiguous()
    k = k.contiguous()
    rows = q.shape[0]
    width = max(int(width), 1)
    if out is None:
        ld = -(-width // 4) * 4
        out = torch.empty((rows, ld), dtype=torch.float32, device=q.device)[:, :width]
    elif (
        out.shape[0] != rows
        or out.shape[1] < width
        or out.dtype != torch.float32
        or out.stride(1) != 1
    ):
        raise ValueError(
            f"out must be float32 [rows={rows}, >= {width}] with a unit column stride"
        )
    out = out[:, :width]
    if rows == 0 or k.shape[0] == 0:
        return out
    from .cute_dsl import indexer_score_prefill_sm90 as _sc

    _sc.run(
        q,
        k,
        _i32(row_starts),
        _i32(row_ends),
        out,
        _key_splits(rows, width, _num_sms(q.device.index or 0)),
        float(score_scale if score_scale is not None else 1.0 / math.sqrt(HEAD_DIM)),
        int(min_scored_len),
        aligned=aligned_columns,
    )
    return out


@flashinfer_api
def qsa_indexer_topk(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    *,
    offsets: Optional[torch.Tensor] = None,
    topk: int = TOPK,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Exact per-row top-``topk`` of non-negative QSA scores.

    Row ``r`` selects the ``topk`` largest of
    ``scores[r, offsets[r] : offsets[r] + lengths[r]]`` and returns their indices
    relative to ``offsets[r]`` in arbitrary order; a row with ``lengths[r] <=
    topk`` returns ``0 .. lengths[r]-1`` followed by ``-1`` without reading its
    scores.  Exact ties at the cutoff are broken arbitrarily.

    ``scores`` must be float32 with a unit column stride, a 16-byte aligned base
    and a row pitch that is a multiple of 4.  ``topk`` must be 512.
    """
    _check_sm90(scores, "scores")
    if topk != TOPK:
        raise NotImplementedError(f"qsa_indexer_topk supports topk={TOPK}, got {topk}")
    if scores.dim() != 2 or scores.dtype != torch.float32 or scores.stride(1) != 1:
        raise ValueError(
            "scores must be a float32 [rows, cols] tensor with a unit column stride"
        )
    rows = scores.shape[0]
    lengths = _i32(lengths)
    offsets = torch.zeros_like(lengths) if offsets is None else _i32(offsets)
    if out is None:
        out = torch.empty((rows, TOPK), dtype=torch.int32, device=scores.device)
    elif out.shape != (rows, TOPK) or out.dtype != torch.int32 or out.stride(1) != 1:
        raise ValueError(
            f"out must be int32 [{rows}, {TOPK}] with a unit column stride"
        )
    if rows == 0:
        return out
    from .cute_dsl import indexer_topk_sm90 as _tk

    _tk.run(scores, offsets, lengths, out)
    return out


@flashinfer_api
def qsa_indexer_select_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    max_row_len: int,
    *,
    score_scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Prefill indexer: top-512 blocks per row, request-relative ids.

    Scores rows in equal chunks whose fp32 score matrix fits ``workspace``
    (default: up to 512 MiB allocated here), each chunk followed by the top-k.

    Parameters
    ----------
    q, k, row_starts, row_ends
        As in :func:`qsa_indexer_score_prefill`.
    max_row_len : int
        Upper bound of ``row_ends - row_starts`` over all rows (a host value, so
        no device synchronization is needed to size the work).
    out : torch.Tensor, optional
        ``[rows, 512]`` int32.
    workspace : torch.Tensor, optional
        float32 or uint8 buffer for the scores of one row chunk.

    Returns
    -------
    torch.Tensor
        ``[rows, 512]`` int32 block ids relative to ``row_starts`` (``-1``
        padded, arbitrary order).
    """
    rows = q.shape[0]
    if out is None:
        out = torch.empty((rows, TOPK), dtype=torch.int32, device=q.device)
    if rows == 0:
        return out
    starts = _i32(row_starts)
    ends = _i32(row_ends)
    width = prefill_scores_width(max_row_len, aligned_columns=True)
    nfloat = (
        _PREFILL_WORKSPACE_BYTES // 4
        if workspace is None
        else workspace.numel() * workspace.element_size() // 4
    )
    cap_rows = rows if rows * width <= nfloat else (nfloat // width) // 64 * 64
    if cap_rows < 1:
        raise ValueError(
            f"workspace holds {nfloat} floats; one 64-row chunk needs {64 * width}"
        )
    # equal chunks (multiples of 64 rows) rather than full chunks plus a remainder
    nchunks = _cdiv(rows, cap_rows)
    chunk = rows if nchunks == 1 else _cdiv(_cdiv(rows, nchunks), 64) * 64
    if workspace is None:
        ws = torch.empty((chunk, width), dtype=torch.float32, device=q.device)
    else:
        ws = workspace.view(torch.float32)[: chunk * width].view(chunk, width)
    lengths = (ends - starts).clamp_(min=0)
    offsets = starts % _ALIGN
    for r0 in range(0, rows, chunk):
        r1 = min(rows, r0 + chunk)
        sc = qsa_indexer_score_prefill(
            q[r0:r1],
            k,
            starts[r0:r1],
            ends[r0:r1],
            width,
            score_scale=score_scale,
            min_scored_len=TOPK,
            aligned_columns=True,
            out=ws[: r1 - r0],
        )
        qsa_indexer_topk(sc, lengths[r0:r1], offsets=offsets[r0:r1], out=out[r0:r1])
    return out


def _paged_scorer(s_q: int, page_size: int):
    from ..experimental.qwen_3_5_block._cudnn_frost.gated_attention_block.kernels.qsa_score_paged import (
        compile_qsa_score_paged,
    )

    return compile_qsa_score_paged(
        h_i=HEADS, s_q=s_q, page_size=page_size, units_per_warp=1, has_block_lens=False
    )


@flashinfer_api
def qsa_indexer_score_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    rows_per_seq: int = 1,
    max_blocks: Optional[int] = None,
    score_scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    counts: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Decode / target-verify scoring over the paged compressed-key cache.

    Parameters
    ----------
    q : torch.Tensor
        ``[B * rows_per_seq, H, 128]`` bfloat16 with ``H >= 4``; only heads 0-3
        are read (SGLang zero-pads the index heads to 8).  Row ``b * rows_per_seq
        + s`` is token ``seq_lens[b] - rows_per_seq + s`` of sequence ``b``.
    k_cache : torch.Tensor
        ``[num_pages, page_size // 4, 1, 128]`` bfloat16 compressed-key cache.
    page_table : torch.Tensor
        ``[B, max_pages]`` int32 page ids of each sequence (unit column stride).  A
        per-row table whose rows of one sequence are identical may be passed as
        ``table[::rows_per_seq]``.
    seq_lens : torch.Tensor
        ``[B]`` int32 token length of each sequence, including this step's rows.
    rows_per_seq : int
        Query rows per sequence (1 for decode, the draft-token count for verify).
    max_blocks : int, optional
        Score columns, a multiple of 8; defaults to ``max_pages * page_size // 4``.

    Returns
    -------
    (scores, counts)
        ``scores [rows, max_blocks]`` float32 with columns ``[0, counts[r])``
        written, and ``counts [rows]`` int32 = ``(position + 1) // 4``.
    """
    _check_sm90(q, "q")
    if (
        q.dim() != 3
        or q.shape[1] < HEADS
        or q.shape[2] != HEAD_DIM
        or q.dtype != torch.bfloat16
    ):
        raise ValueError(
            f"q must be bfloat16 [rows, >= {HEADS}, {HEAD_DIM}], got {tuple(q.shape)} {q.dtype}"
        )
    if k_cache.dim() != 4 or k_cache.shape[2] != 1 or k_cache.shape[3] != HEAD_DIM:
        raise ValueError(
            f"k_cache must be [num_pages, page_size // 4, 1, {HEAD_DIM}], got {tuple(k_cache.shape)}"
        )
    page_size = int(k_cache.shape[1]) * COMPRESS_RATIO
    rows = q.shape[0]
    if max_blocks is None:
        max_blocks = int(page_table.shape[1]) * int(k_cache.shape[1])
    max_blocks = -(-int(max_blocks) // 8) * 8
    if out is None:
        out = torch.empty((rows, max_blocks), dtype=torch.float32, device=q.device)
    if counts is None:
        counts = torch.empty(rows, dtype=torch.int32, device=q.device)
    if rows == 0:
        return out, counts
    scale = float(score_scale if score_scale is not None else 1.0 / math.sqrt(HEAD_DIM))
    if (
        rows_per_seq <= 4
        and page_size == 64
        and q.stride(2) == 1
        and q.stride(1) == HEAD_DIM
        and q.stride(0) == q.shape[1] * HEAD_DIM
    ):
        # WGMMA scorer: the same instruction (and op order) as SGLang's TileLang
        # decode scorer, so the scores are bit-identical to it
        from .cute_dsl import indexer_score_decode_sm90 as _dc

        nseq = rows // rows_per_seq
        tiles = -(-max_blocks // 64)
        # ~4 CTAs per SM (3-stage ring: 52 KB of shared memory per CTA)
        splits = max(
            1, min(tiles, -(-4 * _num_sms(q.device.index or 0) // max(nseq, 1)))
        )
        _dc.run(
            q,
            k_cache,
            _i32(page_table),
            _i32(seq_lens),
            out,
            counts,
            int(rows_per_seq),
            splits,
            scale,
        )
        return out, counts
    from ..experimental.qwen_3_5_block._cudnn_frost.gated_attention_block.kernels.qsa_score_paged import (
        run_qsa_score_paged,
    )

    run_qsa_score_paged(
        _paged_scorer(int(rows_per_seq), page_size),
        q[:, :HEADS],
        k_cache,
        page_table,
        _i32(seq_lens),
        out,
        counts,
        None,
        top_k=TOPK,
        scale=scale,
        stream=torch.cuda.current_stream(q.device).cuda_stream,
    )
    return out, counts


@flashinfer_api
def qsa_indexer_select_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    rows_per_seq: int = 1,
    max_blocks: Optional[int] = None,
    score_scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    scores: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Decode / target-verify indexer: top-512 blocks per row.

    Arguments as in :func:`qsa_indexer_score_decode`; ``scores`` is an optional
    ``[rows, max_blocks]`` float32 workspace.  Returns ``[rows, 512]`` int32
    request-relative block ids (``-1`` padded, arbitrary order)."""
    sc, counts = qsa_indexer_score_decode(
        q,
        k_cache,
        page_table,
        seq_lens,
        rows_per_seq=rows_per_seq,
        max_blocks=max_blocks,
        score_scale=score_scale,
        out=scores,
    )
    return qsa_indexer_topk(sc, counts, out=out)
