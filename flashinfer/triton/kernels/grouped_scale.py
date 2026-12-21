# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl


@triton.jit
def segment_scale_128x4_per_group_kernel(
    src_ptr,  # int32 words of the source F8_128x4 blob over all tokens
    dst_ptr,  # int32 words of the destination blob, groups padded to 128 rows
    indptr_ptr,  # int32 [num_groups + 1] row offsets of the groups in the source
    num_groups,
    src_rows,  # rows of the source blob (a multiple of 128)
    num_col_words: tl.constexpr,  # scale columns / 4
    BLOCK_G: tl.constexpr,  # power of two >= num_groups
    BLOCK_C: tl.constexpr,  # column words per program
):
    """One program writes one destination 128-row block for ``BLOCK_C`` column words.

    In the F8_128x4 layout the four scales of row ``r`` in column group ``c`` form one
    32-bit word. With ``num_col_words`` words per row, the word sits at
    ``((r // 128) * num_col_words + c) * 128 + (r % 32) * 4 + (r // 32) % 4``.
    The destination holds every group padded to whole 128-row blocks, groups in order.
    Rows past a group's end, and blocks past the last group, are zero.
    """
    dst_block = tl.program_id(0)
    col_tile = tl.program_id(1)

    g = tl.arange(0, BLOCK_G)
    g_mask = g < num_groups
    lo = tl.load(indptr_ptr + g, mask=g_mask, other=0)
    hi = tl.load(indptr_ptr + g + 1, mask=g_mask, other=0)
    blocks = (hi - lo + 127) // 128
    block_end = tl.cumsum(blocks, axis=0)
    # the group whose padded region holds this block (num_groups if past the last one)
    group = tl.sum((g_mask & (block_end <= dst_block)).to(tl.int32), axis=0)
    in_range = group < num_groups
    sel = g == group
    g_lo = tl.sum(tl.where(sel, lo, 0), axis=0)
    g_rows = tl.sum(tl.where(sel, hi - lo, 0), axis=0)
    g_block_start = tl.sum(tl.where(sel, block_end - blocks, 0), axis=0)

    # Walk the destination words of each column group in memory order: word w of
    # a 128-word group holds row r = (w % 4) * 32 + w // 4. Stores are then
    # contiguous, and so are the loads of a group that starts on a 128-row block.
    w = tl.arange(0, 128)
    r = (w % 4) * 32 + w // 4
    c = col_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    local = (dst_block - g_block_start) * 128 + r
    # local >= 0 and the clamp keep reads inside the source for a malformed m_indptr
    row_ok = in_range & (local >= 0) & (local < g_rows)
    s = tl.minimum(tl.maximum(g_lo + local, 0), src_rows - 1)
    # int64 block indices: a buffer can hold more than 2**31 words
    src_word = ((s // 128).to(tl.int64)[None, :] * num_col_words + c[:, None]) * 128 + (
        (s % 32) * 4 + (s // 32) % 4
    )[None, :]
    dst_word = (dst_block.to(tl.int64) * num_col_words + c[:, None]) * 128 + w[None, :]
    c_ok = c[:, None] < num_col_words
    words = tl.load(src_ptr + src_word, mask=row_ok[None, :] & c_ok, other=0)
    tl.store(dst_ptr + dst_word, words, mask=c_ok)
