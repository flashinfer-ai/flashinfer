# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Host side of the ``backend="sm90"`` forms of
:func:`flashinfer.dsa_indexer.dsa_indexer_det_topk` and
:func:`flashinfer.dsa_indexer.dsa_indexer_logits`.

The scorers are BF16 WGMMA kernels (4 heads of 128, no head weights:
``s[t, j] = sum_h relu(q[t, h] . k[j])``) writing fp32 scores.  The top-k forms
select with the deterministic mode of the SM90 sampled top-512 of
:mod:`flashinfer.topk_varlen.kernels.sampled_topk_sm90`; the logits forms return
the scores for :func:`flashinfer.top_k_ragged_transform`.  The ragged top-k
scores equal row chunks whose scores fit the workspace, each chunk followed by
its top-k.  No call synchronizes with the host.
"""

import functools
from typing import Optional, Tuple

import torch

HEADS = 4
HEAD_DIM = 128
TOP_K = 512
PAGE_ROWS = 16  # keys per page of the paged form
MAX_NEXT_N = 4
_ALIGN = 64  # column origin granularity of the ragged score layout
_WORKSPACE_BYTES = 512 << 20  # default ragged score workspace


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=4096)
def _key_splits(rows: int, width: int, sms: int) -> int:
    """Key-range splits per 64-row block of the ragged scorer.  It runs one CTA
    per SM, so the cost of a split count ``s`` is (waves of the grid) x (64-key
    tiles per CTA, plus one tile of per-CTA setup); the cheapest count wins
    (ties: fewer splits)."""
    row_blocks = max(1, _cdiv(rows, 64))
    tiles = max(1, _cdiv(width, 64))
    best, best_cost = 1, None
    for s in range(1, min(64, tiles) + 1):
        cost = _cdiv(row_blocks * s, sms) * (_cdiv(tiles, s) + 1)
        if best_cost is None or cost < best_cost:
            best, best_cost = s, cost
    return best


def _i32(t: torch.Tensor) -> torch.Tensor:
    return (
        t
        if t.dtype == torch.int32 and t.is_contiguous()
        else t.to(torch.int32).contiguous()
    )


def _check_device(t: torch.Tensor) -> None:
    if not t.is_cuda or torch.cuda.get_device_capability(t.device)[0] != 9:
        raise NotImplementedError(
            "backend='sm90' runs on SM90 (Hopper) GPUs only, got "
            + (
                "a CPU tensor"
                if not t.is_cuda
                else "compute capability %d.%d"
                % torch.cuda.get_device_capability(t.device)
            )
        )


def _outputs(rows, top_k, device, indices, scores, return_scores):
    if indices is None:
        indices = torch.empty((rows, top_k), dtype=torch.int32, device=device)
    elif indices.shape != (rows, top_k) or indices.dtype != torch.int32:
        raise ValueError(f"indices must be int32 [{rows}, {top_k}]")
    if not return_scores:
        if scores is not None:
            raise ValueError("return_scores=False takes scores=None")
    elif scores is None:
        scores = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    elif scores.shape != (rows, top_k) or scores.dtype != torch.float32:
        raise ValueError(f"scores must be float32 [{rows}, {top_k}]")
    return indices, scores


def _check_q(q: torch.Tensor) -> None:
    if q.dim() != 3 or q.shape[1:] != (HEADS, HEAD_DIM) or q.dtype != torch.bfloat16:
        raise ValueError(
            f"backend='sm90' takes bfloat16 q [T, {HEADS}, {HEAD_DIM}], "
            f"got {tuple(q.shape)} {q.dtype}"
        )


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """``t`` contiguous with a 16-byte aligned base (the scorers' TMA / vector
    loads); a misaligned view is copied."""
    t = t.contiguous()
    return t.clone() if t.data_ptr() % 16 else t


def _ragged_keys(k: torch.Tensor) -> torch.Tensor:
    if k.dim() == 3 and k.shape[1] == 1:
        k = k[:, 0]
    if k.dim() != 2 or k.shape[1] != HEAD_DIM or k.dtype != torch.bfloat16:
        raise ValueError(
            f"backend='sm90' takes bfloat16 k [Tkv, {HEAD_DIM}], got {tuple(k.shape)} {k.dtype}"
        )
    return _aligned(k)


def _paged_inputs(q, k, context_lens, block_table):
    """Validates the paged form; returns ``(q [B * next_n, 4, 128], k [pages, 16,
    128], int32 lens [B * next_n], int32 table)``.  A head slice of a wider ``q``
    is read in place."""
    if (
        q.dim() != 4
        or q.shape[2:] != (HEADS, HEAD_DIM)
        or q.dtype != torch.bfloat16
        or not 1 <= q.shape[1] <= MAX_NEXT_N
    ):
        raise ValueError(
            f"backend='sm90' paged form takes bfloat16 q [B, next_n <= {MAX_NEXT_N}, "
            f"{HEADS}, {HEAD_DIM}], got {tuple(q.shape)} {q.dtype}"
        )
    if k.dim() == 4 and k.shape[2] == 1:
        k = k[:, :, 0]
    if (
        k.dim() != 3
        or k.shape[1:] != (PAGE_ROWS, HEAD_DIM)
        or k.dtype != torch.bfloat16
        or k.stride(2) != 1
        or k.stride(1) != HEAD_DIM
        or k.stride(0) != PAGE_ROWS * HEAD_DIM
        or k.data_ptr() % 16
    ):
        raise ValueError(
            f"backend='sm90' paged form takes a contiguous, 16-byte aligned bfloat16 "
            f"cache [pages, {PAGE_ROWS}, {HEAD_DIM}], got {tuple(k.shape)} {k.dtype}"
        )
    b, next_n = q.shape[0], q.shape[1]
    if context_lens.shape != (b, next_n):
        raise ValueError(f"context_lens must be [{b}, {next_n}]")
    if block_table.dim() != 2 or block_table.shape[0] != b:
        raise ValueError(f"block_table must be [{b}, max_blocks]")
    q3 = q.reshape(b * next_n, HEADS, HEAD_DIM)
    if (
        q3.stride(2) != 1
        or q3.stride(1) != HEAD_DIM
        or q3.stride(0) % HEAD_DIM
        or q3.data_ptr() % 16
    ):
        q3 = _aligned(q3)
    return q3, k, _i32(context_lens.reshape(b * next_n)), _i32(block_table)


def _paged_splits(batch: int, width: int, device_index: int) -> int:
    # ~4 CTAs per SM (3-stage ring: 52 KB of shared memory per CTA)
    return max(
        1, min(_cdiv(width, 64), _cdiv(4 * _num_sms(device_index), max(batch, 1)))
    )


def logits_width(max_row_keys: int) -> int:
    """Columns of the ragged :func:`dsa_indexer_logits` output for rows of at most
    ``max_row_keys`` keys: a row's scores start at column ``row_starts % 64``,
    and the width is a multiple of 4 (rows stay 16-byte aligned)."""
    return max(4, _cdiv(int(max_row_keys) + _ALIGN, 4) * 4)


def _row_windows(cu_q, cu_k, rows, q_causal_offsets, ratio):
    """Per query row: the start of its key segment and its visible key count
    ``clamp(min(Lk, floor((offset + u + 1) / ratio)), 0)`` (int32, on device)."""
    t = torch.arange(rows, device=cu_q.device, dtype=torch.int64)
    cq = cu_q.to(torch.int64)
    ck = cu_k.to(torch.int64)
    seg = torch.searchsorted(cq[1:].contiguous(), t, right=True)
    u = t - cq[seg]
    lk = ck[seg + 1] - ck[seg]
    if q_causal_offsets is not None:
        # off + u + 1 must not overflow int64: offsets beyond +-2**62 give the
        # same clamped count (u < 2**31 keys and ratio <= 2**30)
        off = q_causal_offsets.to(torch.int64)[seg].clamp_(-(1 << 62), 1 << 62)
    elif ratio == 1:
        off = lk - (cq[seg + 1] - cq[seg])
    else:
        off = torch.zeros_like(u)
    vis = torch.div(off + u + 1, ratio, rounding_mode="floor")
    vis = torch.minimum(vis, lk).clamp_(min=0)
    return ck[seg].to(torch.int32), vis.to(torch.int32)


def dsa_indexer_det_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    top_k: int = TOP_K,
    q_causal_offsets: Optional[torch.Tensor] = None,
    ratio: int = 1,
    max_seqlen_k: Optional[int] = None,
    workspace_buffer: Optional[torch.Tensor] = None,
    indices: Optional[torch.Tensor] = None,
    scores: Optional[torch.Tensor] = None,
    return_scores: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Ragged form: ``q [T, 4, 128]`` and ``k [Tkv, 128]`` bf16; see
    :func:`flashinfer.dsa_indexer.dsa_indexer_det_topk`."""
    from . import score_ragged_sm90 as _score
    from ...topk_varlen.kernels import sampled_topk_sm90 as _topk

    _check_device(q)
    if top_k != TOP_K:
        raise NotImplementedError(f"backend='sm90' selects top_k={TOP_K}, got {top_k}")
    _check_q(q)
    k = _ragged_keys(k)
    if not 1 <= ratio <= 1 << 30:
        raise ValueError(f"ratio must be in [1, 2**30], got {ratio}")
    q = _aligned(q)
    rows = q.shape[0]
    indices, scores = _outputs(rows, top_k, q.device, indices, scores, return_scores)
    if rows == 0:
        return indices, scores
    starts, lens = _row_windows(
        cu_seqlens_q, cu_seqlens_k, rows, q_causal_offsets, int(ratio)
    )
    bound = int(max_seqlen_k) if max_seqlen_k is not None else int(k.shape[0])
    # rows start at any key; the scorer writes from the 64-aligned key below
    width = logits_width(bound)
    if workspace_buffer is not None and (
        not workspace_buffer.is_contiguous() or workspace_buffer.data_ptr() % 16
    ):
        raise ValueError(
            "workspace_buffer must be contiguous with a 16-byte aligned base"
        )
    nfloat = (
        _WORKSPACE_BYTES // 4
        if workspace_buffer is None
        else workspace_buffer.numel() * workspace_buffer.element_size() // 4
    )
    cap = rows if rows * width <= nfloat else (nfloat // width) // 64 * 64
    if cap < 1:
        raise ValueError(
            f"workspace_buffer holds {nfloat} floats; one 64-row chunk needs {64 * width}"
        )
    # equal chunks (multiples of 64 rows) rather than full chunks plus a remainder
    nchunks = _cdiv(rows, cap)
    chunk = rows if nchunks == 1 else _cdiv(_cdiv(rows, nchunks), 64) * 64
    if workspace_buffer is None:
        ws = torch.empty((chunk, width), dtype=torch.float32, device=q.device)
    else:
        # the first chunk * width floats, whatever the buffer's dtype and shape
        ws = (
            workspace_buffer.reshape(-1)
            .view(torch.uint8)[: chunk * width * 4]
            .view(torch.float32)
            .view(chunk, width)
        )
    col0 = starts % _ALIGN
    zeros = torch.zeros_like(lens)
    splits = _key_splits(min(chunk, rows), width, _num_sms(q.device.index or 0))
    for r0 in range(0, rows, chunk):
        r1 = min(rows, r0 + chunk)
        sc = ws[: r1 - r0]
        if k.shape[0] > 0:
            _score.run(
                q[r0:r1],
                k,
                starts[r0:r1],
                starts[r0:r1] + lens[r0:r1],
                sc,
                splits,
                1.0,
                # rows that select every key read their scores only for `scores`
                0 if return_scores else TOP_K,
                aligned=True,
            )
        _topk.run(
            sc,
            col0[r0:r1],
            lens[r0:r1],
            zeros[r0:r1],
            indices[r0:r1],
            deterministic=True,
            values=None if scores is None else scores[r0:r1],
        )
    return indices, scores


def dsa_indexer_det_topk_paged(
    q: torch.Tensor,
    k: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    top_k: int = TOP_K,
    indices: Optional[torch.Tensor] = None,
    scores: Optional[torch.Tensor] = None,
    return_scores: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Paged form: ``q [B, next_n, 4, 128]`` bf16, ``k [pages, 16, 128]`` bf16;
    see :func:`flashinfer.dsa_indexer.dsa_indexer_det_topk`."""
    from . import score_paged_sm90 as _score
    from ...topk_varlen.kernels import sampled_topk_sm90 as _topk

    _check_device(q)
    if top_k != TOP_K:
        raise NotImplementedError(f"backend='sm90' selects top_k={TOP_K}, got {top_k}")
    b, next_n = q.shape[0], q.shape[1]
    q3, k, lens, table = _paged_inputs(q, k, context_lens, block_table)
    rows = b * next_n
    indices, scores = _outputs(rows, top_k, q.device, indices, scores, return_scores)
    if rows == 0:
        return indices, scores
    width = max(8, table.shape[1] * PAGE_ROWS)
    sc = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    _score.run(
        q3,
        k,
        table,
        lens,
        sc,
        next_n,
        _paged_splits(b, width, q.device.index or 0),
        1.0,
    )
    zeros = torch.zeros_like(lens)
    _topk.run(sc, zeros, lens, zeros, indices, deterministic=True, values=scores)
    return indices, scores


def dsa_indexer_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    max_row_keys: int,
    min_scored_len: int = 0,
    out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Ragged logits: ``q [T, 4, 128]``, ``k [Tkv, 128]`` bf16, row ``r`` scores
    keys ``[row_starts[r], row_ends[r])``; see
    :func:`flashinfer.dsa_indexer.dsa_indexer_logits`."""
    from . import score_ragged_sm90 as _score

    _check_device(q)
    _check_q(q)
    k = _ragged_keys(k)
    q = _aligned(q)
    rows = q.shape[0]
    width = logits_width(max_row_keys)
    if out is None:
        out = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    elif (
        out.dim() != 2
        or out.shape[0] != rows
        or out.shape[1] < width
        or out.dtype != torch.float32
        or out.stride(1) != 1
        or (rows > 1 and out.stride(0) < out.shape[1])
        or out.stride(0) % 4
        or out.data_ptr() % 16
    ):
        raise ValueError(
            f"out must be float32 [{rows}, >= {width}], unit column stride, a row "
            "pitch that is a multiple of 4 and holds a row, and a 16-byte aligned base"
        )
    starts = _i32(row_starts)
    if rows and k.shape[0]:
        _score.run(
            q,
            k,
            starts,
            _i32(row_ends),
            out,
            _key_splits(rows, out.shape[1], _num_sms(q.device.index or 0)),
            1.0,
            int(min_scored_len),
            aligned=True,
        )
    return out, starts % _ALIGN


def dsa_indexer_logits_paged(
    q: torch.Tensor,
    k: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Paged logits: ``q [B, next_n, 4, 128]``, ``k [pages, 16, 128]`` bf16; see
    :func:`flashinfer.dsa_indexer.dsa_indexer_logits`."""
    from . import score_paged_sm90 as _score

    _check_device(q)
    b, next_n = q.shape[0], q.shape[1]
    q3, k, lens, table = _paged_inputs(q, k, context_lens, block_table)
    rows = b * next_n
    width = table.shape[1] * PAGE_ROWS
    if out is None:
        out = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    elif (
        out.dim() != 2
        or out.shape[0] != rows
        or out.shape[1] < width
        or out.dtype != torch.float32
        or out.stride(1) != 1
        or (rows > 1 and out.stride(0) < out.shape[1])
    ):
        raise ValueError(
            f"out must be float32 [{rows}, >= {width}] with a unit column stride "
            "and non-overlapping rows"
        )
    if rows and width:
        _score.run(
            q3,
            k,
            table,
            lens,
            out,
            next_n,
            _paged_splits(b, width, q.device.index or 0),
            1.0,
        )
    return out
