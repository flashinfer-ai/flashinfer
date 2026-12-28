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

import torch
import triton
import triton.language as tl

BLOCK_C = 64
BLOCK_T = 256


@triton.jit
def _var_block_sparse_tile_lengths_kernel(
    mask_ptr, col_sz_ptr, tile_lengths_ptr, num_rows, num_cols, BLOCK_C: tl.constexpr
):
    row_id = tl.program_id(0)
    c_tile = tl.program_id(1)
    row_start = row_id.to(tl.int64) * num_cols
    head_start = (row_id // num_rows).to(tl.int64) * num_cols
    cols = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    valid = cols < num_cols
    m = tl.load(mask_ptr + row_start + cols, valid, other=0) != 0
    sz = tl.load(col_sz_ptr + head_start + cols, valid, other=0)
    length = tl.sum(tl.where(valid & m, sz, 0))
    tl.store(tile_lengths_ptr + row_id * tl.num_programs(1) + c_tile, length)


@triton.jit
def _var_block_sparse_expand_indices_kernel(
    mask_ptr,
    col_sz_ptr,
    col_base_ptr,
    tile_starts_ptr,
    kv_indices_ptr,
    num_rows,
    num_cols,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    row_id = tl.program_id(0)
    c_tile = tl.program_id(1)
    tile_id = row_id * tl.num_programs(1) + c_tile
    tile_start = tl.load(tile_starts_ptr + tile_id)
    tile_end = tl.load(tile_starts_ptr + tile_id + 1)
    if tile_start == tile_end:
        return

    out_pos = tile_start.to(tl.int64)
    row_start = row_id.to(tl.int64) * num_cols
    head_start = (row_id // num_rows).to(tl.int64) * num_cols
    first = c_tile * BLOCK_C
    for col in range(first, tl.minimum(first + BLOCK_C, num_cols)):
        if tl.load(mask_ptr + row_start + col) != 0:
            size = tl.load(col_sz_ptr + head_start + col)
            base = tl.load(col_base_ptr + head_start + col)
            for offset in range(0, size, BLOCK_T):
                t = offset + tl.arange(0, BLOCK_T)
                tl.store(kv_indices_ptr + out_pos + t, base + t, t < size)
            out_pos += size


def _var_block_sparse_tile_offsets(mask: torch.Tensor, col_sz: torch.Tensor):
    heads, rows, cols = mask.shape
    device = mask.device
    grid = (heads * rows, triton.cdiv(cols, BLOCK_C))
    lengths = torch.empty(grid, device=device, dtype=torch.int32)
    with torch.cuda.device(device):
        _var_block_sparse_tile_lengths_kernel[grid](
            mask, col_sz, lengths, rows, cols, BLOCK_C, num_warps=1
        )
    # One scan gives both tile offsets and CSR row boundaries.
    starts = torch.empty(lengths.numel() + 1, device=device, dtype=torch.int32)
    starts[0].zero_()
    torch.cumsum(lengths.view(-1), 0, dtype=torch.int32, out=starts[1:])
    indptr = starts[:: grid[1]].contiguous()
    return indptr, starts


def _var_block_sparse_expand_indices(
    mask: torch.Tensor,
    col_sz: torch.Tensor,
    col_base: torch.Tensor,
    starts: torch.Tensor,
    total_tokens: int,
) -> torch.Tensor:
    device = mask.device
    indices = torch.empty(total_tokens, device=device, dtype=torch.int32)
    if total_tokens:
        heads, rows, cols = mask.shape
        grid = (heads * rows, triton.cdiv(cols, BLOCK_C))
        with torch.cuda.device(device):
            _var_block_sparse_expand_indices_kernel[grid](
                mask,
                col_sz,
                col_base,
                starts,
                indices,
                rows,
                cols,
                BLOCK_C,
                BLOCK_T,
                num_warps=1,
            )
    return indices
