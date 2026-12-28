# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.

"""The SDSA (Simplified DSA) indexer's Triton kernels off SM10x: the paged
scorer (BF16 keys on any GPU; FP8 and NVFP4 keys too on SM90), and on SM90 the
threshold select, its repair and the NVFP4 key and query write.

They keep the SM10x kernels' arithmetic. FP8 and NVFP4 values become FP16
exactly: an E2M1 value times its E4M3 scale has at most 6 significant bits. The
MMA then adds exact products in FP32, as the SM10x MMAs do."""

import triton  # type: ignore[import]
import triton.language as tl  # type: ignore[import]
from triton.language.extra.cuda import libdevice  # type: ignore[import]

# Keys per page, and values per key.
PAGE: tl.constexpr = tl.constexpr(64)
DIM: tl.constexpr = tl.constexpr(128)
# Keys the select scores per step: a row's selected keys of a step fit a 32-bit mask.
STEP: tl.constexpr = tl.constexpr(32)
# Four bytes of E2M1 pairs ($4) times their scales ($5, $6: FP16 pairs, a
# byte's two values share one) to FP16 pairs: the low nibbles' values ($0, $1)
# and the high nibbles' ($2, $3). An E2M1 code s e1 e0 m is the E4M3 code
# s 0 0 e1 e0 m 0 0 times 2**6 (also for the subnormal 0.5), so the FP8
# conversion decodes it, and the scales carry the 2**6.
NVFP4_TO_F16: tl.constexpr = tl.constexpr("""{
.reg .b32 low, high, sign;
.reg .b16 l0, l1, h0, h1;
and.b32 low, $4, 0x07070707;
shl.b32 low, low, 2;
and.b32 sign, $4, 0x08080808;
shl.b32 sign, sign, 4;
or.b32 low, low, sign;
and.b32 high, $4, 0x70707070;
shr.b32 high, high, 2;
and.b32 sign, $4, 0x80808080;
or.b32 high, high, sign;
mov.b32 {l0, l1}, low;
mov.b32 {h0, h1}, high;
cvt.rn.f16x2.e4m3x2 $0, l0;
cvt.rn.f16x2.e4m3x2 $1, l1;
cvt.rn.f16x2.e4m3x2 $2, h0;
cvt.rn.f16x2.e4m3x2 $3, h1;
mul.rn.f16x2 $0, $0, $5;
mul.rn.f16x2 $1, $1, $6;
mul.rn.f16x2 $2, $2, $5;
mul.rn.f16x2 $3, $3, $6;
}""")


@triton.jit
def _values(ptr, offsets, scale_ptr, scale_offsets, used, FMT: tl.constexpr):
    """Rows of 128 values for the MMA: row r's at ptr + offsets[r] (NVFP4: 64
    bytes, two E2M1 values each, low nibble first, and 8 E4M3 scale bytes at
    scale_ptr + scale_offsets[r]). Rows not `used` read 0. BF16 stays BF16; FP8
    and NVFP4 become FP16, exactly."""
    if FMT == "nvfp4":
        packed = tl.load(
            ptr + offsets[:, None] + tl.arange(0, DIM // 2)[None, :],
            mask=used[:, None],
            other=0,
        )
        scales = tl.load(
            scale_ptr + scale_offsets[:, None] + tl.arange(0, 8)[None, :],
            mask=used[:, None],
            other=0,
        )
        # A scale times 2**6 is at most 28672 and at least 2**-3 if not 0, and
        # times an E2M1 value at most 2688 and at least 2**-10: exact in FP16.
        scales = scales.to(tl.float8e4nv, bitcast=True).to(tl.float16) * 64.0
        scales = tl.broadcast_to(scales[:, :, None], (packed.shape[0], 8, 8))
        scales = scales.reshape(packed.shape[0], DIM // 2)
        low, high = tl.inline_asm_elementwise(
            NVFP4_TO_F16,
            "=r,=r,=r,=r,r,r,r",
            [packed, scales],
            dtype=(tl.float16, tl.float16),
            is_pure=True,
            pack=4,
        )
        return tl.join(low, high).reshape(packed.shape[0], DIM)
    else:
        values = tl.load(
            ptr + offsets[:, None] + tl.arange(0, DIM)[None, :],
            mask=used[:, None],
            other=0.0,
        )
        return values.to(tl.bfloat16 if FMT == "bf16" else tl.float16)


@triton.jit
def sdsa_scorer_kernel(
    query_ptr,
    query_stride,
    query_scale_ptr,
    key_ptr,
    key_page_stride,
    key_row_stride,
    key_scale_ptr,
    key_scale_page_stride,
    block_table_ptr,
    block_table_stride,
    context_lengths_ptr,
    requests_ptr,
    scores_ptr,
    scores_stride,
    max_context,
    ROWS: tl.constexpr,
    FMT: tl.constexpr,
    PAGES: tl.constexpr,
):
    """Score PAGES 64-key pages of a group's request against the group's ROWS
    query rows, padded to 16 rows for the MMA."""
    group, run = tl.program_id(0), tl.program_id(1)
    length = tl.minimum(tl.load(context_lengths_ptr + group), max_context)
    first = run * PAGES
    if first * PAGE >= length:
        return
    request = tl.load(requests_ptr + group).to(tl.int64)
    row, key = tl.arange(0, 16), tl.arange(0, PAGE)
    rows = group.to(tl.int64) * ROWS + row
    used = row < ROWS
    query = _values(
        query_ptr, rows * query_stride, query_scale_ptr, rows * 8, used, FMT
    )
    count = 1 if PAGES == 1 else tl.minimum(PAGES, tl.cdiv(length, PAGE) - first)
    for offset in range(count):
        page = first + offset
        block = tl.load(block_table_ptr + request * block_table_stride + page)
        block = block.to(tl.int64)
        keys = _values(
            key_ptr + block * key_page_stride,
            key * key_row_stride,
            key_scale_ptr + block * key_scale_page_stride,
            key * 8,
            key >= 0,
            FMT,
        )
        scores = tl.dot(query, tl.trans(keys))
        column = page * PAGE + key
        tl.store(
            scores_ptr + rows[:, None] * scores_stride + column[None, :],
            scores,
            mask=used[:, None] & (column[None, :] < length),
        )


@triton.jit
def _tile_scores(query, keys, pages_ptr, step, job_end, FMT: tl.constexpr):
    """A query tile's scores [128 rows, STEP keys] against keys STEP * step on
    of the request whose pages are at pages_ptr; at or past job_end they read
    page 0."""
    key_ptr, key_page_stride, key_row_stride, key_scale_ptr, key_scale_page_stride = (
        keys
    )
    first = step * STEP
    key = first % PAGE + tl.arange(0, STEP)
    block = tl.load(pages_ptr + first // PAGE, mask=first < job_end, other=0)
    block = block.to(tl.int64)
    values = _values(
        key_ptr + block * key_page_stride,
        key * key_row_stride,
        key_scale_ptr + block * key_scale_page_stride,
        key * 8,
        key >= 0,
        FMT,
    )
    return tl.dot(query, tl.trans(values))


@triton.jit
def _ordered(scores):
    """A score's 32 bits, flipped so that their unsigned order is float order."""
    bits = scores.to(tl.uint32, bitcast=True)
    return bits ^ (0x80000000 + (bits >> 31) * 0x7FFFFFFF)


@triton.jit
def _slots(selected, counter_ptrs):
    """Each selected key's slot in its row: one atomic add per row reserves the
    step's slots, and a key's place among them is the number of selected keys
    before it, counted in the row's 32-bit mask of the step."""
    bit = tl.full([STEP], 1, tl.int32) << tl.arange(0, STEP)
    bits = tl.sum(tl.where(selected, bit[None, :], 0), 1)  # distinct bits: an OR
    count = libdevice.popc(bits)
    base = tl.atomic_add(counter_ptrs, count, mask=count > 0, sem="relaxed")
    before = libdevice.popc(bits[:, None] & (bit[None, :] - 1))
    return base[:, None] + before, count


@triton.jit
def _select(scores, rows, key_base, ends, thresholds, counters_ptr, out):
    """Store a step's candidates (scores above the row's threshold) and ties
    (neither above nor below) as (key, score bits) pairs in the next slots of
    their row and class; past the row's slots they are only counted. Return
    the step's per-row candidate and tie counts."""
    pairs_ptr, slots_per_row, ties, capacity = out
    key = key_base + tl.arange(0, STEP)
    valid = key[None, :] < ends[:, None]
    threshold = thresholds[:, None]
    above = valid & (threshold < scores)
    tied = valid & ~(threshold < scores) & ~(scores < threshold)
    # The score's distance above the threshold where exact (Sterbenz), as SM10x.
    stored = tl.where(scores <= threshold + threshold, scores - threshold, scores)
    pair = stored.to(tl.uint32, bitcast=True).to(tl.int64) << 32 | key[None, :]
    row_pairs = pairs_ptr + rows[:, None] * slots_per_row
    slot, above_count = _slots(above, counters_ptr + rows * 2)
    tl.store(row_pairs + ties + slot, pair, mask=above & (slot < capacity))
    tied_count = tl.sum(tied.to(tl.int32), 1)
    if tl.max(tied_count) > 0:
        slot, tied_count = _slots(tied, counters_ptr + rows * 2 + 1)
        tl.store(row_pairs + ties - 1 - slot, pair, mask=tied & (slot < ties))
    return above_count, tied_count


@triton.jit
def sdsa_select_kernel(
    query_ptr,
    query_stride,
    query_scale_ptr,
    key_ptr,
    key_page_stride,
    key_row_stride,
    key_scale_ptr,
    key_scale_page_stride,
    row_ends_ptr,
    tile_requests_ptr,
    block_table_ptr,
    block_table_stride,
    thresholds_ptr,
    counters_ptr,
    pairs_ptr,
    slots_per_row,
    key_rows,
    workers,
    ties,
    dense,
    FMT: tl.constexpr,
):
    """Sweep 0 of indexer_threshold_select: CTA (job, worker) scores query tile
    `job` against its run of the tile's STEP-key steps, and selects against each
    row's threshold. Slots are reserved by one atomic add per row and class.
    Rows of at most `dense` keys are skipped: all their keys are their Top-K."""
    job, worker = tl.program_id(0), tl.program_id(1)
    rows = job.to(tl.int64) * 128 + tl.arange(0, 128)
    ends = tl.minimum(tl.load(row_ends_ptr + rows), key_rows)
    ends = tl.where(ends <= dense, 0, ends)
    job_steps = tl.cdiv(tl.max(ends), STEP)
    run = tl.cdiv(job_steps, workers)
    first = worker * run
    if first >= job_steps:
        return
    query = _values(
        query_ptr, rows * query_stride, query_scale_ptr, rows * 8, rows >= 0, FMT
    )
    thresholds = tl.load(thresholds_ptr + rows)
    request = tl.load(tile_requests_ptr + job).to(tl.int64)
    pages_ptr = block_table_ptr + request * block_table_stride
    keys = (
        key_ptr,
        key_page_stride,
        key_row_stride,
        key_scale_ptr,
        key_scale_page_stride,
    )
    out = (pairs_ptr, slots_per_row, ties, slots_per_row - ties)
    job_end = tl.max(ends)
    for step in range(first, tl.minimum(first + run, job_steps)):
        scores = _tile_scores(query, keys, pages_ptr, step, job_end, FMT)
        _select(scores, rows, step * STEP, ends, thresholds, counters_ptr, out)


@triton.jit
def sdsa_repair_kernel(
    query_ptr,
    query_stride,
    query_scale_ptr,
    key_ptr,
    key_page_stride,
    key_row_stride,
    key_scale_ptr,
    key_scale_page_stride,
    row_ends_ptr,
    tile_requests_ptr,
    block_table_ptr,
    block_table_stride,
    thresholds_ptr,
    counters_ptr,
    pairs_ptr,
    ranges_ptr,
    rows_total,
    slots_per_row,
    key_rows,
    ties,
    FMT: tl.constexpr,
):
    """After sweep 0, one CTA per query tile: a row misses if its threshold is
    NaN, its candidates overflow, or its slots fall short of min(end, ties). Its
    min(end, ties)-th largest score is radix-selected over all of its keys, 4
    bits per sweep, and the row is selected again at that cutoff. Then every
    row's range of written slots is stored: (-1, end) for a row of at most
    `ties` keys, which the sweep skips, since all its keys are its Top-K."""
    job = tl.program_id(0)
    rows = job.to(tl.int64) * 128 + tl.arange(0, 128)
    capacity = slots_per_row - ties
    ends = tl.minimum(tl.load(row_ends_ptr + rows), key_rows)
    row_ends, dense = ends, ends <= ties
    above = tl.load(counters_ptr + rows * 2)
    tied = tl.load(counters_ptr + rows * 2 + 1)
    thresholds = tl.load(thresholds_ptr + rows)
    rank = tl.minimum(ends, ties)
    missed = (above > capacity) | (above + tl.minimum(tied, ties) < rank)
    missed |= (ties > 0) & (thresholds != thresholds)
    missed &= ~dense
    if tl.max(missed.to(tl.int32)) > 0:
        ends = tl.where(missed, ends, 0)
        job_end = tl.max(ends)
        job_steps = tl.cdiv(job_end, STEP)
        query = _values(
            query_ptr, rows * query_stride, query_scale_ptr, rows * 8, rows >= 0, FMT
        )
        request = tl.load(tile_requests_ptr + job).to(tl.int64)
        pages_ptr = block_table_ptr + request * block_table_stride
        keys = (
            key_ptr,
            key_page_stride,
            key_row_stride,
            key_scale_ptr,
            key_scale_page_stride,
        )
        bins = tl.arange(0, 16)
        mask = tl.zeros([128], tl.uint32)
        value = tl.zeros([128], tl.uint32)
        for sweep in range(8):
            shift = 28 - 4 * sweep
            counts = tl.zeros([128, 16], tl.int32)
            for step in range(job_steps):
                bits = _ordered(
                    _tile_scores(query, keys, pages_ptr, step, job_end, FMT)
                )
                key = step * STEP + tl.arange(0, STEP)
                live = (key[None, :] < ends[:, None]) & (
                    bits & mask[:, None] == value[:, None]
                )
                digit = (bits >> shift) & 15
                for b in tl.static_range(16):
                    count = tl.sum((live & (digit == b)).to(tl.int32), 1)
                    counts += tl.where(bins[None, :] == b, count[:, None], 0)
            # The digit of the rank-th largest: the highest bin at or above
            # which `rank` keys remain.
            at_or_above = tl.sum(counts, 1)[:, None] - tl.cumsum(counts, 1) + counts
            chosen = tl.sum((at_or_above >= rank[:, None]).to(tl.int32), 1) - 1
            rank -= tl.sum(tl.where(bins[None, :] > chosen[:, None], counts, 0), 1)
            value |= chosen.to(tl.uint32) << shift
            mask |= tl.full([128], 15, tl.uint32) << shift
        cutoff = (value ^ (0xFFFFFFFF - (value >> 31) * 0x7FFFFFFF)).to(
            tl.float32, bitcast=True
        )
        thresholds = tl.where(missed, cutoff, thresholds)
        tl.store(thresholds_ptr + rows, cutoff, mask=missed)
        out = (pairs_ptr, slots_per_row, ties, capacity)
        tl.store(counters_ptr + rows * 2, 0, mask=missed)
        tl.store(counters_ptr + rows * 2 + 1, 0, mask=missed)
        tl.debug_barrier()  # the zeros before the CTA's atomic adds on them
        new_above = tl.zeros([128], tl.int32)
        new_tied = tl.zeros([128], tl.int32)
        for step in range(job_steps):
            scores = _tile_scores(query, keys, pages_ptr, step, job_end, FMT)
            counts = _select(
                scores, rows, step * STEP, ends, thresholds, counters_ptr, out
            )
            new_above += counts[0]
            new_tied += counts[1]
        above = tl.where(missed, new_above, above)
        tied = tl.where(missed, new_tied, tied)
    first = tl.where(dense, -1, ties - tl.minimum(tied, ties))
    last = tl.where(dense, row_ends, ties + tl.minimum(above, capacity))
    tl.store(ranges_ptr + rows, first)
    tl.store(ranges_ptr + rows_total + rows, last)


@triton.jit
def sdsa_quantize_kernel(
    key_ptr,
    key_stride,
    slots_ptr,
    num_keys,
    query_ptr,
    query_stride,
    query_rows_ptr,
    num_queries,
    key_cache_ptr,
    key_cache_page_stride,
    key_scales_ptr,
    key_scales_page_stride,
    packed_query_ptr,
    query_scales_ptr,
    BLOCK: tl.constexpr,
):
    """Quantize BLOCK rows to NVFP4, as SM10x's index_qk_write_kernel: an E4M3
    scale per 16 values (their amax over 6, rounded to nearest), and the values
    times the scale's inverse rounded to E2M1 (to nearest, ties to even,
    saturating). Rows below num_keys are keys, written at their slot; the next
    num_queries rows are queries, written at their row. Negative ones are skipped."""
    item = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    is_key = item < num_keys
    query = item - num_keys
    is_query = ~is_key & (query < num_queries)
    slot = tl.where(
        is_key,
        tl.load(slots_ptr + item, mask=is_key, other=-1),
        tl.load(query_rows_ptr + query, mask=is_query, other=-1),
    ).to(tl.int64)
    dim = tl.arange(0, DIM)[None, :]
    values = tl.where(
        is_key[:, None],
        tl.load(
            key_ptr + item[:, None] * key_stride + dim, mask=is_key[:, None], other=0.0
        ),
        tl.load(
            query_ptr + query[:, None] * query_stride + dim,
            mask=is_query[:, None],
            other=0.0,
        ),
    ).to(tl.float32)
    blocks = values.reshape(BLOCK, 8, 16)
    scale = tl.math.div_rn(tl.max(tl.abs(blocks), 2), 6.0).to(tl.float8e4nv)
    decoded = scale.to(tl.float32)
    inverse = tl.where(
        decoded > 0,
        tl.math.div_rn(tl.full(decoded.shape, 1.0, tl.float32), decoded),
        0.0,
    )
    scaled = (blocks * inverse[:, :, None]).reshape(BLOCK, DIM)
    size = tl.abs(scaled)
    # For |x| >= 1, keep one mantissa bit, round away the lower 22 bits
    # (a halfway case rounds up only for an odd retained bit), then rebias
    # the exponent from 127 to 1. Saturate at the largest E2M1 code.
    bits = size.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x1FFFFF + ((bits >> 22) & 1)) >> 22
    normal = tl.minimum(rounded.to(tl.int32) - 2 * (127 - 1), 7)
    # Below 1 the grid spacing is 0.5, the FP32 ulp at 2**22. The addition
    # rounds to this grid, including the carry to 1. Keep NaN magnitude zero.
    half_steps = (size + 4194304.0).to(tl.int32, bitcast=True) - 0x4A800000
    code = tl.where(size >= 1.0, normal, tl.where(size < 1.0, half_steps, 0))
    code |= ((scaled.to(tl.uint32, bitcast=True) >> 31) << 3).to(tl.int32)
    low, high = code.reshape(BLOCK, DIM // 2, 2).split()
    packed = (low | high << 4).to(tl.uint8)
    scale = scale.to(tl.uint8, bitcast=True)
    byte = tl.arange(0, DIM // 2)[None, :]
    eight = tl.arange(0, 8)[None, :]
    write = slot >= 0
    key_write = (is_key & write)[:, None]
    page, row = slot // PAGE, slot % PAGE
    tl.store(
        key_cache_ptr
        + (page * key_cache_page_stride + row * (DIM // 2))[:, None]
        + byte,
        packed,
        mask=key_write,
    )
    tl.store(
        key_scales_ptr + (page * key_scales_page_stride + row * 8)[:, None] + eight,
        scale,
        mask=key_write,
    )
    query_write = (is_query & write)[:, None]
    tl.store(
        packed_query_ptr + slot[:, None] * (DIM // 2) + byte, packed, mask=query_write
    )
    tl.store(query_scales_ptr + slot[:, None] * 8 + eight, scale, mask=query_write)
