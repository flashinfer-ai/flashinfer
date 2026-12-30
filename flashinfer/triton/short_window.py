# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Parallelize short bidirectional FP8 queries over a paged NVFP4 window."""

import torch
import triton
import triton.language as tl


@triton.jit
def _unpack(packed, scales, VALUE: tl.constexpr):
    # A 64-token HND tile holds 128 bytes and 16 E4M3 scales per token.
    pairs = tl.inline_asm_elementwise(
        "{ .reg .b8 a,b,c,d; mov.b32 {a,b,c,d}, $1; cvt.rn.f16x2.e2m1x2 $0, a; }",
        constraints="=r,r",
        args=[packed.to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    lo = pairs.to(tl.uint16).to(tl.float16, bitcast=True)
    hi = (pairs >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    if VALUE:
        # Value scales interleave four adjacent tokens at each scale index.
        scales = tl.permute(tl.reshape(scales, (16, 16, 4)), (0, 2, 1))
    block = tl.reshape(tl.join(lo, hi), (64, 16, 16))
    scale = tl.reshape(scales, (64, 16, 1)).to(tl.float16)
    return tl.reshape(block * scale, (64, 256))


@triton.jit
def _window_partials(
    Q,
    K,
    V,
    KS,
    VS,
    Tables,
    Lengths,
    Starts,
    Partial,
    Peak,
    Norm,
    scale,
    page_stride,
    head_stride,
    sf_page_stride,
    sf_head_stride,
    table_stride,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
    LEFT: tl.constexpr,
    TILES: tl.constexpr,
    TILES_PER_PAGE: tl.constexpr,
):
    split = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    end = tl.load(Lengths + batch)
    base = tl.load(Starts + batch)
    count = tl.load(Starts + batch + 1) - base
    # The leftmost query starts the union of visible tiles. The right
    # window covers the whole short query block, even for its first row.
    first = tl.maximum(0, end - count - LEFT)
    start = first // 64 + split * TILES
    stop = (end + 63) // 64
    row = tl.arange(0, ROWS)
    idx = (base + row // 4) * 8 + head * 4 + row % 4
    live = row // 4 < count
    offset = idx * SPLITS + split
    if (count == 0) | (start >= stop):
        tl.store(Peak + offset, -float("inf"), mask=live)
        tl.store(Norm + offset, 0.0, mask=live)
        return

    d = tl.arange(0, 256)
    q = tl.load(Q + idx[:, None] * 256 + d[None, :], mask=live[:, None], other=0.0)
    q = q.to(tl.float16)
    peak = tl.full((ROWS,), -float("inf"), tl.float32)
    acc = tl.full((ROWS, 256), 0.0, tl.float32)
    norm = tl.full((ROWS,), 0.0, tl.float32)
    t = tl.arange(0, 64)
    data = t[:, None] * 128 + tl.arange(0, 128)[None, :]
    sf = t[:, None] * 16 + tl.arange(0, 16)[None, :]
    for tile in range(start, tl.minimum(start + TILES, stop)):
        # Each tile starts on a four-token V-scale swizzle boundary.
        logical = tile // TILES_PER_PAGE
        token = (tile % TILES_PER_PAGE) * 64
        page = tl.load(Tables + batch * table_stride + logical).to(tl.int64)
        block = page * page_stride + head * head_stride + token * 128
        scales = page * sf_page_stride + head * sf_head_stride + token * 16
        kb = tl.load(K + block + data)
        ks = tl.load(KS + scales + sf)
        vb = tl.load(V + block + data)
        vs = tl.load(VS + scales + sf)
        k = _unpack(kb, ks, False)
        score = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
        pos = tile * 64 + t
        lower = end - count - LEFT + row // 4
        visible = (pos[None, :] >= lower[:, None]) & (pos[None, :] < end)
        score = tl.where(visible, score, -float("inf"))
        top = tl.maximum(peak, tl.max(score, 1))
        # A boundary tile can be entirely masked for later queries.
        safe = tl.where(top == -float("inf"), 0.0, top)
        prob = tl.exp2(score - safe[:, None])
        adjust = tl.exp2(peak - safe)
        v = _unpack(vb, vs, True)
        # Unwritten slots can contain NaNs even on a resident page.
        v = tl.where(((pos >= first) & (pos < end))[:, None], v, 0.0)
        acc = tl.dot(prob.to(tl.float16), v.to(tl.float16), acc * adjust[:, None])
        norm = norm * adjust + tl.sum(prob, 1)
        peak = top

    denom = tl.where(norm == 0.0, 1.0, norm)
    # Keep the peak and the normalizer apart: with a large qk scale, the
    # peak would absorb log2(norm) in FP32.
    tl.store(Peak + offset, peak, mask=live)
    tl.store(Norm + offset, norm, mask=live)
    dst = Partial + offset[:, None] * 256 + d[None, :]
    tl.store(dst, acc / denom[:, None], mask=live[:, None])


@triton.jit
def _merge_window(
    Peak,
    Norm,
    Partial,
    Out,
    Starts,
    scale,
    BATCH: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= tl.load(Starts + BATCH) * 8:
        return
    j = tl.arange(0, BLOCK)
    d = tl.program_id(1) * 64 + tl.arange(0, 64)
    offset = row * SPLITS + j
    peaks = tl.load(Peak + offset, mask=j < SPLITS, other=-float("inf"))
    norms = tl.load(Norm + offset, mask=j < SPLITS, other=0.0)
    peak = tl.max(peaks, 0)
    if peak == -float("inf"):
        return
    weight = tl.where(norms > 0.0, tl.exp2(peaks - peak) * norms, 0.0)
    src = Partial + offset[:, None] * 256 + d[None, :]
    value = tl.load(src, mask=(weight > 0.0)[:, None], other=0.0)
    total = tl.sum(value * weight[:, None], 0)
    tl.store(Out + row * 256 + d, total * (scale / tl.sum(weight, 0)))


def short_window(
    query, out, kv, scales, tables, lengths, starts, max_q_len, left, qk_scale, v_scale
):
    batch = lengths.size(0)
    # Increase work per CTA as more requests can run in parallel. The
    # union can start at the last token of an unaligned tile.
    tiles = 1 if batch == 1 else 2 if batch == 2 else 4
    splits = triton.cdiv(triton.cdiv(left + max_q_len + 63, 64), tiles)
    shape = (query.size(0) * 8, splits)
    partial = torch.empty((*shape, 256), device=query.device, dtype=torch.float32)
    peak = torch.empty(shape, device=query.device, dtype=torch.float32)
    norm = torch.empty_like(peak)
    _window_partials[(splits, 2, batch)](
        query,
        *kv,
        *(s.view(torch.float8_e4m3fn) for s in scales),
        tables,
        lengths,
        starts,
        partial,
        peak,
        norm,
        qk_scale,
        *kv[0].stride()[:2],
        *scales[0].stride()[:2],
        tables.stride(0),
        max(16, triton.next_power_of_2(max_q_len * 4)),
        splits,
        left,
        tiles,
        kv[0].size(2) // 64,
        num_stages=1,
    )
    _merge_window[(shape[0], 4)](
        peak,
        norm,
        partial,
        out,
        starts,
        v_scale,
        batch,
        splits,
        triton.next_power_of_2(splits),
    )
    return out
