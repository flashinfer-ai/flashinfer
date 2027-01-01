# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Inputs and an FP32 reference for the public attention-score TopK wrappers.

Everything here follows the documented contracts of ``FP8MQATopKWrapper`` and
``FP8PagedMQATopKWrapper``: input layouts, visible-key rules, -1 padding and
unordered ties. Tests built on these helpers assert only what a caller can
observe: returned indices, error bits and the resolved backend.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from flashinfer.cute_dsl.availability import is_cute_dsl_available
from flashinfer.utils import is_sm100f_supported

HEAD_DIM = 128


requires_sm100f = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and is_sm100f_supported(torch.device("cuda"))
        and is_cute_dsl_available()
    ),
    reason="requires an SM100-family GPU and CuTe DSL",
)


_CAPABILITY = torch.cuda.get_device_capability() if torch.cuda.is_available() else None

requires_cutedsl_topk = pytest.mark.skipif(
    _CAPABILITY not in ((10, 0), (10, 3)),
    reason="CuTe DSL TopK requires SM100 or SM103",
)
requires_packaged_shortlist = pytest.mark.skipif(
    _CAPABILITY not in ((10, 0), (10, 3)),
    reason="requires a packaged attention score shortlist",
)


def fp8(shape, generator, device="cuda"):
    """Random E4M3FN values, generated on the CPU for reproducibility."""
    return torch.randn(shape, generator=generator).to(device).to(torch.float8_e4m3fn)


def reference_scores(q, weights, keys, key_scales):
    """FP32 head-weighted ReLU scores: [rows, heads, 128] x [keys, 128] -> [rows, keys].

    Computed on the CPU so CUDA TF32 settings cannot change the reference.
    """
    logits = torch.einsum("rhd,kd->rhk", q.cpu().float(), keys.cpu().float()).relu_()
    scores = logits.mul_(weights.cpu().float().unsqueeze(2)).sum(1)
    return scores.mul_(key_scales.cpu().float())


def assert_topk_rows(indices, scores, visible, top_k):
    """Check each row against the reference with tie-aware set semantics.

    ``indices``  [rows, top_k] int32 from the wrapper.
    ``scores``   [rows, >= max(visible)] FP32 reference scores, or None when
                 every visible key fits in the output.
    ``visible``  per-row number of keys the row may see.

    A row selects min(top_k, visible) distinct keys among its visible keys and
    pads the rest with -1. Any selected key must score at least the reference
    cutoff, and any unselected visible key at most the cutoff, both within a
    tolerance that absorbs FP32 accumulation order. Order and tie choice are free.
    """
    assert indices.shape == (len(visible), top_k)
    assert indices.dtype == torch.int32
    indices = indices.cpu()
    for row, seen in enumerate(int(v) for v in visible):
        chosen = indices[row]
        count = min(top_k, seen)
        assert torch.all(chosen[count:] == -1), f"row {row}: padding"
        picked = chosen[:count].long()
        assert torch.all((picked >= 0) & (picked < seen)), f"row {row}: range"
        assert picked.unique().numel() == count, f"row {row}: duplicates"
        if count == 0 or count == seen:
            continue
        row_scores = scores[row, :seen]
        cutoff = row_scores.topk(count).values[-1]
        tol = 1e-4 * row_scores.abs().max().clamp_min(1.0)
        mask = torch.zeros(seen, dtype=torch.bool)
        mask[picked] = True
        lowest_pick = row_scores[mask].min()
        highest_miss = row_scores[~mask].max()
        assert lowest_pick >= cutoff - tol, (
            f"row {row}: low pick {lowest_pick} vs cutoff {cutoff}"
        )
        assert highest_miss <= cutoff + tol, (
            f"row {row}: missed score {highest_miss} vs cutoff {cutoff}"
        )


@dataclass
class PrefillCase:
    """One request of causal prefill rows over contiguous FP8 keys."""

    q: torch.Tensor
    weights: torch.Tensor
    keys: torch.Tensor
    key_scales: torch.Tensor
    qo_indptr: torch.Tensor
    kv_indptr: torch.Tensor
    compression_ratio: int

    @property
    def rows(self):
        return self.q.shape[0]

    def visible(self, live_tokens):
        """Visible compressed keys per row for a live original-token length."""
        rows = torch.arange(1, self.rows + 1)
        return (live_tokens - self.rows + rows).clamp_min(0) // self.compression_ratio


def prefill_case(rows, tokens, heads, *, seed=0, compression_ratio=1, value_gen=None):
    generator = torch.Generator().manual_seed(seed)
    keys = tokens // compression_ratio
    case = PrefillCase(
        q=fp8((rows, heads, HEAD_DIM), generator),
        weights=torch.rand(rows, heads, generator=generator).cuda(),
        keys=fp8((keys, HEAD_DIM), generator),
        key_scales=(torch.rand(keys, generator=generator) + 0.5).cuda(),
        qo_indptr=torch.tensor([0, rows], dtype=torch.int32, device="cuda"),
        kv_indptr=torch.tensor([0, tokens], dtype=torch.int32, device="cuda"),
        compression_ratio=compression_ratio,
    )
    return case if value_gen is None else value_gen(case)


def check_prefill(indices, case, top_k, live_tokens=None):
    live_tokens = int(case.kv_indptr[-1]) if live_tokens is None else live_tokens
    visible = case.visible(live_tokens)
    last = int(visible[-1])
    scores = None
    if last > top_k:
        scores = reference_scores(
            case.q, case.weights, case.keys[:last], case.key_scales[:last]
        )
    assert_topk_rows(indices, scores, visible, top_k)


@dataclass
class DecodeCase:
    """Paged decode inputs in the documented fused pool layout."""

    q: torch.Tensor  # [B, next_n, H, 128] E4M3FN
    weights: torch.Tensor  # [B, next_n, H] FP32
    pool: torch.Tensor  # [pages, page_size, 1, 132] uint8
    seq_lens: torch.Tensor  # [B] int32
    block_table: torch.Tensor  # [B, P] int32
    page_size: int

    @property
    def next_n(self):
        return self.q.shape[1]

    def request_keys(self, request, length):
        """Logical keys and scales of one request, read back from the pool."""
        pages = self.block_table[
            request, : (length + self.page_size - 1) // self.page_size
        ]
        data = self.pool[pages.long()].cpu().reshape(-1, self.page_size * 132)
        split = self.page_size * HEAD_DIM
        keys = data[:, :split].reshape(-1, HEAD_DIM).view(torch.float8_e4m3fn)
        scales = data[:, split:].contiguous().view(torch.float32).reshape(-1)
        return keys[:length], scales[:length]


def decode_case(
    lengths,
    next_n,
    heads,
    *,
    page_size,
    max_keys,
    seed=0,
    spare_pages=3,
    value_gen=None,
):
    """Requests with the given compressed lengths and a shuffled page table."""
    generator = torch.Generator().manual_seed(seed)
    batch = len(lengths)
    pages_per_request = (max_keys + page_size - 1) // page_size
    num_pages = batch * pages_per_request + spare_pages
    keys = fp8((num_pages, page_size, HEAD_DIM), generator, device="cpu")
    scales = torch.rand(num_pages, page_size, generator=generator) + 0.5
    pool = torch.cat(
        [
            keys.view(torch.uint8).reshape(num_pages, -1),
            scales.view(torch.uint8).reshape(num_pages, -1),
        ],
        dim=1,
    ).reshape(num_pages, page_size, 1, 132)
    order = torch.randperm(num_pages, generator=generator)[: batch * pages_per_request]
    case = DecodeCase(
        q=fp8((batch, next_n, heads, HEAD_DIM), generator),
        weights=torch.rand(batch, next_n, heads, generator=generator).cuda(),
        pool=pool.cuda(),
        seq_lens=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        block_table=order.reshape(batch, pages_per_request).to(torch.int32).cuda(),
        page_size=page_size,
    )
    return case if value_gen is None else value_gen(case)


def head_split_decode_case(
    batch, next_n, heads, *, keys, page_size, top_k, bg=0.0, weights_dtype=torch.float16
):
    """Paged decode case where keys [top_k, 2*top_k) match head 0 and [2*top_k, 3*top_k) head 1."""
    pages_k = top_k // page_size
    table = torch.zeros((batch, keys // page_size), device="cuda", dtype=torch.int32)
    table[:, pages_k : 2 * pages_k] = 1
    table[:, 2 * pages_k : 3 * pages_k] = 2
    pool = torch.zeros((3, page_size, 1, 132), device="cuda", dtype=torch.uint8)
    pages = pool.view(3, -1)
    values = (
        pages[:, : page_size * HEAD_DIM]
        .view(torch.float8_e4m3fn)
        .view(3, page_size, HEAD_DIM)
    )
    if bg:
        values[0].fill_(bg)
    values[1, :, : HEAD_DIM // 2].fill_(2)
    values[2, :, HEAD_DIM // 2 :].fill_(2)
    pages[:, page_size * HEAD_DIM :].view(torch.float32).fill_(1)
    q = torch.zeros((batch, next_n, heads, HEAD_DIM), device="cuda")
    q[:, :, 0, : HEAD_DIM // 2] = 448
    q[:, :, 1, HEAD_DIM // 2 :] = 448
    weights = torch.zeros((batch, next_n, heads), device="cuda", dtype=weights_dtype)
    return DecodeCase(
        q=q.to(torch.float8_e4m3fn),
        weights=weights,
        pool=pool,
        seq_lens=torch.full((batch,), keys, device="cuda", dtype=torch.int32),
        block_table=table,
        page_size=page_size,
    )


def check_decode(indices, case, top_k):
    """Compare every query row of every request with the reference."""
    next_n = case.next_n
    assert indices.shape == (case.seq_lens.numel() * next_n, top_k)
    indices = indices.cpu()
    q, weights = case.q.cpu(), case.weights.cpu()
    for request, length in enumerate(case.seq_lens.tolist()):
        rows = slice(request * next_n, (request + 1) * next_n)
        scores = None
        if length > top_k:
            keys, scales = case.request_keys(request, length)
            scores = reference_scores(q[request], weights[request], keys, scales)
        visible = [max(0, length - next_n + t + 1) for t in range(next_n)]
        assert_topk_rows(indices[rows], scores, visible, top_k)
