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

Shape limits and argument checks of the experimental SM120 BF16 prefill QSA backend.
Imports neither CuTe DSL nor the kernels.
"""

from __future__ import annotations

import torch

# The one shape the kernels are written and tested for (Qwen4-35B-A3B).
NUM_QO_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 256
PAGE_SIZE = 1088
# The most selected tokens per row: 512 blocks of 4 tokens and a last block of up to 3.
MAX_SELECTION_WIDTH = 2051

# Neighbouring query rows computed together, and tokens per block of the union.
GROUP_ROWS = 16
BLOCK_TOKENS = 4
# The most blocks one group can read: what 16 rows select if they share nothing.
MAX_GROUP_BLOCKS = GROUP_ROWS * (MAX_SELECTION_WIDTH // BLOCK_TOKENS + 1)

# The largest batch the kernels were tested with.
MAX_ROWS = 8192
# Token positions that fit the kernels' 23-bit block numbers.
MAX_PAGES = (BLOCK_TOKENS << 23) // PAGE_SIZE
# Cache row numbers are 32-bit.
MAX_CACHE_BLOCKS = (2**31 - 1) // PAGE_SIZE

# Compute capabilities. SM121 is untested.
SUPPORTED_ARCHS = ((12, 0),)

# The kernels load 16 bytes at a time.
ALIGNMENT = 16

# Strides, in elements, of k_cache and v_cache: one row per token holds
# [K of head 0 | V of head 0 | K of head 1 | V of head 1].
CACHE_ROW = 2 * NUM_KV_HEADS * HEAD_DIM
CACHE_STRIDES = (PAGE_SIZE * CACHE_ROW, CACHE_ROW, 2 * HEAD_DIM, 1)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"sm120_bf16_prefill: {message}")


def _check_tensor(name, t, shape, dtype, device) -> None:
    _require(
        t.shape == shape and t.dtype == dtype,
        f"{name} must be {dtype} of shape {tuple(shape)}, got {t.dtype} of shape "
        f"{tuple(t.shape)}",
    )
    _require(t.device == device, f"{name} must be on {device}, got {t.device}")
    _require(t.is_contiguous(), f"{name} must be contiguous")


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """Whether two (address, bytes) ranges share a byte."""
    return a[1] > 0 and b[1] > 0 and a[0] < b[0] + b[1] and b[0] < a[0] + a[1]


def check_arguments(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    output_gate: torch.Tensor | None,
    *,
    k_sf: torch.Tensor | None = None,
    v_sf: torch.Tensor | None = None,
    sm_scale: float | None = None,
    kv_row_scales: torch.Tensor | None = None,
) -> None:
    """Raise ``ValueError`` for a call the kernels are not written for.

    Reads only tensor metadata, never tensor values, so it does not synchronize with
    the device. ``check_selection`` checks the values.
    """
    _require(output_gate is not None, "output_gate is required")
    assert output_gate is not None
    _require(k_sf is None and v_sf is None, "k_sf and v_sf are not supported")
    _require(sm_scale is None, "sm_scale is not supported")
    _require(kv_row_scales is None, "kv_row_scales is not supported")
    device = q.device
    _require(q.ndim == 3, "q must be [rows, 16, 256]")
    rows = q.shape[0]
    _require(rows <= MAX_ROWS, f"at most {MAX_ROWS} rows per call, got {rows}")
    q_shape = (rows, NUM_QO_HEADS, HEAD_DIM)
    for name, t in (("q", q), ("output_gate", output_gate), ("out", out)):
        _check_tensor(name, t, q_shape, torch.bfloat16, device)
        _require(t.data_ptr() % ALIGNMENT == 0, f"{name} must be 16-byte aligned")

    num_blocks = k_cache.shape[0] if k_cache.ndim == 4 else 0
    cache_shape = (num_blocks, PAGE_SIZE, NUM_KV_HEADS, HEAD_DIM)
    for name, t in (("k_cache", k_cache), ("v_cache", v_cache)):
        _require(
            t.shape == cache_shape and t.dtype == torch.bfloat16 and num_blocks > 0,
            f"{name} must be torch.bfloat16 [num_blocks, {PAGE_SIZE}, {NUM_KV_HEADS}, "
            f"{HEAD_DIM}], got {t.dtype} of shape {tuple(t.shape)}",
        )
        _require(t.device == device, f"{name} must be on {device}, got {t.device}")
    # A stride of a dimension of size 1 has no meaning.
    strides_ok = all(
        size == 1 or (k == expected and v == expected)
        for size, k, v, expected in zip(
            cache_shape, k_cache.stride(), v_cache.stride(), CACHE_STRIDES, strict=True
        )
    )
    _require(
        strides_ok
        and v_cache.data_ptr() == k_cache.data_ptr() + HEAD_DIM * k_cache.element_size()
        and k_cache.untyped_storage().data_ptr()
        == v_cache.untyped_storage().data_ptr(),
        "k_cache and v_cache must be the two halves of one interleaved buffer: "
        "kv[:, :, :, 0] and kv[:, :, :, 1] of a contiguous "
        f"[num_blocks, {PAGE_SIZE}, {NUM_KV_HEADS}, 2, {HEAD_DIM}] tensor",
    )
    _require(
        k_cache.data_ptr() % ALIGNMENT == 0, "the KV cache must be 16-byte aligned"
    )
    _require(num_blocks <= MAX_CACHE_BLOCKS, f"at most {MAX_CACHE_BLOCKS} cache blocks")

    width = logical_indices.shape[1] - 1 if logical_indices.ndim == 2 else 0
    _require(
        1 <= width <= MAX_SELECTION_WIDTH,
        "logical_indices must be [rows, selection_width + 1] with a selection width "
        f"of 1 to {MAX_SELECTION_WIDTH}, got shape {tuple(logical_indices.shape)}",
    )
    _check_tensor(
        "logical_indices", logical_indices, (rows, width + 1), torch.int32, device
    )
    _require(
        block_table.ndim == 2 and block_table.numel() > 0,
        "block_table must be a non-empty [num_requests, max_blocks] tensor",
    )
    _check_tensor("block_table", block_table, block_table.shape, torch.int32, device)
    _require(
        block_table.shape[1] <= MAX_PAGES,
        f"block_table must have at most {MAX_PAGES} columns",
    )
    _check_tensor("token_to_req", token_to_req, (rows,), torch.int32, device)

    # The kernels read the inputs again after they have written parts of the output.
    # Every tensor is contiguous here; k_cache starts the buffer that v_cache shares.
    out_range = (out.data_ptr(), out.nbytes)
    cache_range = (k_cache.data_ptr(), k_cache.nbytes + v_cache.nbytes)
    _require(
        not _overlap(out_range, cache_range),
        "out must not overlap k_cache or v_cache",
    )
    for name, t in (
        ("q", q),
        ("output_gate", output_gate),
        ("logical_indices", logical_indices),
        ("block_table", block_table),
        ("token_to_req", token_to_req),
    ):
        _require(
            not _overlap(out_range, (t.data_ptr(), t.nbytes)),
            f"out must not overlap {name}",
        )


def check_selection(
    logical_indices: torch.Tensor,
    token_to_req: torch.Tensor,
    block_table: torch.Tensor,
) -> None:
    """Raise ``ValueError`` if the selection breaks a rule the kernels do not check.

    A debugging aid. It copies the selection to the CPU, so it is slow, and the backend
    never calls it. Entries that the kernels skip are ignored: negative tokens, tokens past
    the end of the block table, and rows without a valid request. The rules:

    - A row selects no token twice. (The default backend would count it twice, this
      backend counts it once.)
    - The rows of a group (16 neighbouring rows) select tokens from at most
      ``MAX_GROUP_BLOCKS`` different blocks of 4. A selection of whole blocks plus one
      partial block per row, which is what QSA produces, always satisfies this.
    """
    indices, requests = logical_indices.cpu(), token_to_req.cpu()
    width = indices.shape[1] - 1
    num_requests, max_tokens = block_table.shape[0], block_table.shape[1] * PAGE_SIZE
    for first in range(0, len(indices), GROUP_ROWS):
        blocks = []
        for row in range(first, min(first + GROUP_ROWS, len(indices))):
            if not 0 <= requests[row] < num_requests:
                continue
            tokens = indices[row, : min(max(int(indices[row, width]), 0), width)]
            tokens = tokens[(tokens >= 0) & (tokens < max_tokens)].long()
            if len(tokens.unique()) != len(tokens):
                raise ValueError(f"sm120_bf16_prefill: row {row} repeats a token")
            blocks.append((requests[row].long() << 32) | (tokens // BLOCK_TOKENS))
        num_blocks = len(torch.cat(blocks).unique()) if blocks else 0
        if num_blocks > MAX_GROUP_BLOCKS:
            raise ValueError(
                f"sm120_bf16_prefill: rows {first} to {first + GROUP_ROWS - 1} select "
                f"from {num_blocks} blocks, at most {MAX_GROUP_BLOCKS} are supported"
            )
