# Copyright (c) 2026 by FlashInfer team. Licensed under Apache-2.0.
"""Paged FP8 MMA decode with compressed V bulk-copied into CTA shared memory."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather(
    Q,
    PTR,
    LENS,
    Q4,
    L4,
    OFF,
    M,
    ts,
    qs0,
    qs1,
    H: tl.constexpr,
    D: tl.constexpr,
    RESET_M: tl.constexpr,
):
    r, h = tl.program_id(0), tl.program_id(1)
    t = tl.load(PTR + r)
    use = t < tl.load(PTR + r + 1)
    x = tl.arange(0, D)
    val = tl.load(Q + t.to(tl.int64) * qs0 + h * qs1 + x, use, other=0)
    tl.store(Q4 + (r * H + h) * D + x, val)
    if h == 0:
        tl.store(L4 + r, tl.where(use, tl.load(LENS + r), 0))
        tl.store(OFF + r, r * ts)
    if RESET_M:
        tl.store(M + r * H + h, -float("inf"))


@triton.jit
def _scatter(O4, PTR, LENS, OUT, os0, os1, H: tl.constexpr, D: tl.constexpr):
    r, h = tl.program_id(0), tl.program_id(1)
    t = tl.load(PTR + r)
    if t < tl.load(PTR + r + 1):
        x = tl.arange(0, D)
        y = tl.load(O4 + (r * H + h) * D + x, tl.load(LENS + r) > 0, other=0.0)
        tl.store(OUT + t.to(tl.int64) * os0 + h * os1 + x, y)


@triton.jit
def _finish_ragged(
    O,
    L,
    M,
    PTR,
    LENS,
    OUT,
    scale,
    os0,
    os1,
    H: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
):
    r, h = tl.program_id(0), tl.program_id(1)
    t = tl.load(PTR + r)
    if t == tl.load(PTR + r + 1):
        return
    # The launch has one row per request. Reading its size on device avoids
    # recompiling the reduction for every batch size seen by the scheduler.
    split = tl.arange(0, triton.next_power_of_2(S))
    i = (split * tl.num_programs(0) + r) * H + h
    x = tl.arange(0, D)
    m = tl.load(M + i, (split < S) & (tl.load(LENS + r) > 0), other=-float("inf"))
    hi = tl.max(m, 0)
    valid = m != -float("inf")
    w = tl.exp2(m - tl.where(hi == -float("inf"), 0.0, hi))
    z = tl.sum(w * tl.load(L + i, valid, other=0.0), 0)
    partial = tl.load(O + i[:, None] * D + x[None, :], valid[:, None], other=0.0)
    acc = tl.sum(w[:, None] * partial, 0)
    tl.store(
        OUT + t.to(tl.int64) * os0 + h * os1 + x,
        acc * (scale / tl.where(z > 0, z, 1.0)),
    )


def supported(q, k, v, sf, table):
    b, width = table.shape
    hq, d = q.shape[1:]
    hk = k.shape[1]
    h128 = d == 128 and (
        (8 <= b <= 64 and width <= 1024 and hk in (2, 8) and hq == 4 * hk)
        or (hk == 1 and hq == 8 and (width <= 168 or (b <= 32 and width <= 4200)))
        or (
            hk in (1, 2, 4, 8)
            and hq == 8 * hk
            and ((b <= 64 and 160 <= width <= 256) or (b <= 512 and width == 256))
        )
    )
    h256 = (
        d == 256
        and b <= 32
        and q.shape[0] <= b
        and width <= 4096
        and (
            ((hq, hk) in ((4, 1), (8, 1), (16, 2)) and (b >= 8 or width > 512))
            # Narrow sharded GQA underfills a serial KV scan even at batch one.
            or ((hq, hk) in ((3, 1), (6, 1), (12, 2), (24, 4)) and width >= 160)
        )
    )
    return (
        (h128 or h256)
        and torch.cuda.get_device_capability(q.device) == (10, 3)
        and 1 <= b <= 1024
        and width > 32
        and k.shape[2:] == (64, d)
        and table.stride(1) == 1
        and width <= table.stride(0) <= (2**31 - 1) // b
        and table.storage_offset() % 4 == 0
        and k.stride(2) == d
        and v.stride(2) == d // 2
        and sf.stride(2) == d // 16
        and all(
            t.stride(-1) == 1
            and t.storage_offset() * t.element_size() % 16 == 0
            and (t.stride(0) * t.element_size()) % 16 == 0
            # A singleton KV head never contributes an address offset.
            and (k.shape[1] == 1 or (t.stride(1) * t.element_size()) % 16 == 0)
            for t in (k, v, sf)
        )
    )


def _kv_splits(batch, kv_heads, table_width):
    streams = batch * kv_heads
    if kv_heads == 1:
        if batch > 64:
            # Short lists already expose parallelism across requests. At high
            # batch, a single partition avoids the split workspace and reduction.
            return 1 if batch >= 768 else 2
        if table_width > 256:
            # Long P64 lists: distribute one request across more CTAs, without
            # paying for a larger reduction once the batch fills the grid.
            return max(2, 128 // triton.next_power_of_2(batch))
        if batch < 8:
            return 32 if batch == 1 else 16
        # Give the single-head grid enough independent KV partitions to fill an SM103.
        return max(2, 128 // triton.next_power_of_2(batch))
    if table_width > 256:
        # A small grid needs additional partitions to traverse long page lists.
        return 8 if streams <= 16 else 4 if streams <= 32 else 2
    return min(4, max(1, 144 // streams))


def run(q, k, v, sf, table, lens, ptr, out, scale, vscale):
    from cutlass.cute.typing import Float32
    from flashinfer.cute_dsl.attention.wrappers.batch_decode import (
        _get_compiled_paged_decode_kernel,
        _get_mask_config,
        _slice_workspace,
        _torch_to_cutlass,
    )

    b, w = table.shape
    h, d = q.shape[1:]
    hk = k.shape[1]
    s = _kv_splits(b, hk, w)
    if d == 256 and w > 512:
        # Bound the scan per CTA on deep lists without reading device lengths.
        # The ordinary grid-size floor still fills the GPU for small batches.
        s = max(s, min(32, triton.next_power_of_2(w) // (128 // hk)))
        if hk == 2:
            # Two head streams share each request. Fill the GPU at B1 and
            # amortize the reduction over longer KV lists at larger batches.
            s = max(s, 64 // triton.next_power_of_2(b))
    mode = "none" if s == 1 else "kernel"
    ragged = (
        ((hk == 1 and h == 8) or (d == 256 and (h, hk) in ((4, 1), (16, 2))))
        and s > 1
        and q.is_contiguous()
        and out.is_contiguous()
        and all(
            t.storage_offset() * t.element_size() % 16 == 0 for t in (q, out, lens, ptr)
        )
    )
    kernel = _get_compiled_paged_decode_kernel(
        _torch_to_cutlass(q.dtype),
        _torch_to_cutlass(out.dtype),
        64,
        h,
        hk,
        d,
        1,
        mode,
        None,
        None,
        False,
        False,
        False,
        True,
        table.stride(0) if ragged else None,
    )
    if s > 1:
        ws = torch.empty(
            b * h * (s * (d + 2) + 1), device=q.device, dtype=torch.float32
        )
        parts = _slice_workspace(ws, s, b, 1, h, d)
    else:
        parts = (None,) * 4
    # A captured graph may have empty requests anywhere, not just at the end.
    if ragged:
        q4, o4, l4, off = q.unsqueeze(1), out.unsqueeze(1), lens, ptr
    else:
        q4 = torch.empty((b, 1, h, d), device=q.device, dtype=q.dtype)
        o4 = torch.empty_like(q4, dtype=out.dtype)
        l4, off = torch.empty_like(lens), torch.empty_like(lens)
        _gather[(b, h)](
            q.view(torch.uint8),
            ptr,
            lens,
            q4.view(torch.uint8),
            l4,
            off,
            parts[0] if s > 1 else off,
            table.stride(0),
            *q.stride()[:2],
            h,
            d,
            s > 1,
        )
    flat = table.as_strided(((b - 1) * table.stride(0) + w,), (1,))
    kb = k.transpose(1, 2)
    # The homogeneous ABI has a V descriptor. It is unused on this schedule;
    # the two final operands describe the actual packed V and its scales.
    kernel(
        s,
        l4,
        off,
        flat,
        kb,
        kb,
        q4,
        o4,
        None,
        *parts,
        None,
        _get_mask_config(None, None),
        Float32(scale),
        Float32(vscale),
        None,
        True,
        v.view(torch.uint16),
        sf.view(torch.uint8),
    )
    if ragged:
        _finish_ragged[(b, h)](
            *parts[1:],
            ptr,
            lens,
            out,
            vscale,
            *out.stride()[:2],
            h,
            d,
            s,
            num_warps=4,
        )
    else:
        _scatter[(b, h)](o4, ptr, lens, out, *out.stride()[:2], h, d)
    return out
