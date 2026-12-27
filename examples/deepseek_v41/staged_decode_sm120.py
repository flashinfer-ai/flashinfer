# Licensed under the Apache License, Version 2.0.
"""Fixed-budget sparse MLA on SM120, with a shared V4.1 compressed cache.

Run this example on a single GPU. Four query tokens select up to 512 FP4
records each. Keep the FP8 window, optional hot FP4 rows and just 512 staging
slots on the GPU. The full device copy below is only the test oracle.
Use inline scales so that one 288-byte copy moves a complete FP4 record.
Placement is fixed here. The serving framework owns any change of residency.
"""

import torch
import triton
import triton.language as tl

from flashinfer import merge_state
from flashinfer.mla import (
    SparseMLASm120Wrapper,
    dsv41_fp4_quantize_pack_sparse_mla_cache,
    dsv41_fp8_quantize_pack_sparse_mla_cache,
)

T, H, K, WINDOW = 4, 64, 512, 128
HOT, HOST, SLOTS, PAGE = 512, 8192, 512, 64
PASSES = triton.cdiv(T * K, SLOTS)


@triton.jit
def _rank_misses(
    ids, ranks, order, count, HOT: tl.constexpr, HOST: tl.constexpr, N: tl.constexpr
):
    # N is a power of two here. Keep the position so duplicates remain distinct
    # attention entries even though they share a single host read.
    pos = tl.arange(0, N)
    row = tl.load(ids + pos) - HOT
    key = tl.sort(tl.where((row >= 0) & (row < HOST), row, HOST) * N + pos)
    row = key // N
    previous = tl.gather(row, tl.maximum(pos - 1, 0), axis=0)
    first = (row < HOST) & ((pos == 0) | (row != previous))
    rank = tl.cumsum(first.to(tl.int32), axis=0) - 1
    tl.store(order + rank, row, mask=first)
    tl.store(ranks + key % N, tl.where(row < HOST, rank, -1))
    tl.store(count, tl.sum(first.to(tl.int32), axis=0))


@triton.jit
def _remap(
    ids, ranks, mapped, lengths, K: tl.constexpr, HOT: tl.constexpr, S: tl.constexpr
):
    # One program per (pass, token). Hot rows belong only to pass zero.
    p, t = tl.program_id(0), tl.program_id(1)
    cols = tl.arange(0, K)
    row = tl.load(ids + t * K + cols)
    rank = tl.load(ranks + t * K + cols)
    hot = (row >= 0) & (row < HOT) & (p == 0)
    keep = hot | ((rank >= p * S) & (rank < (p + 1) * S))
    dest = tl.cumsum(keep.to(tl.int32), axis=0) - 1
    i = p * tl.num_programs(1) + t
    tl.store(mapped + i * K + dest, tl.where(hot, row, HOT + rank - p * S), mask=keep)
    tl.store(lengths + i, tl.sum(keep.to(tl.int32), axis=0))


@triton.jit
def _gather(host, staging, order, count, start):
    # Pinned memory stays mapped and alive through the last replay.
    slot = tl.program_id(0)
    if start + slot < tl.load(count):
        row = tl.load(order + start + slot)
        col = tl.arange(0, 128)
        words = tl.load(host + row * 72 + col, mask=col < 72, other=0)
        tl.store(staging + slot * 72 + col, words, mask=col < 72)


def attention(
    runner, q, window, indices, window_lengths, sink, compressed, selected, lengths
):
    out = torch.empty_like(q)
    lse = torch.empty((T, H), device=q.device, dtype=torch.float32)
    runner.run(
        q,
        window,
        indices,
        out,
        512**-0.5,
        topk_length=window_lengths,
        attn_sink=sink,
        extra_kv_cache=compressed,
        extra_indices=selected,
        extra_topk_length=lengths,
        out_lse=lse,
    )
    return out, lse


def prepare(pool, host, ids):
    """Capture once per shared KV pool and selection, before the first layer.

    The pool ends with SLOTS scratch rows. Any preceding rows are hot.
    Keep the pinned host storage alive and run the whole group on one stream.
    The inputs can change between replays, including the number of misses.
    """
    hot = pool.size(0) * PAGE - SLOTS
    host_rows = host.size(0) * PAGE
    # _rank_misses packs the sentinel row and its position into an int32.
    if (host_rows + 1) * (T * K) > 2**31:
        raise ValueError("Too many host rows for the int32 sort key")
    ranks = torch.empty_like(ids)
    order = torch.empty_like(ids)
    count = ids.new_empty(())
    mapped = ids.new_empty((PASSES, T, K))
    lengths = ids.new_empty((PASSES, T))
    empty = ids.new_zeros((T,))
    _rank_misses[(1,)](ids, ranks, order, count, hot, host_rows, T * K)
    _remap[(PASSES, T)](ids, ranks, mapped, lengths, K, hot, SLOTS)
    staging = pool[hot // PAGE :].view(torch.int32)

    # This Python value only determines launch order at capture. The first
    # layer always reloads the scratch area, even on a repeated graph replay.
    resident = None

    def run_layer(runner, q, window, indices, window_lengths, sink):
        nonlocal resident
        # Visit the previous layer's last pass first, so the next query can
        # use its rows without a second host read. The other layers can
        # compute their own queries between calls.
        passes = range(PASSES)
        masked_sink = torch.full_like(sink, -torch.inf) if sink is not None else None
        total = None
        for p in passes if resident == 0 else reversed(passes):
            if p != resident:
                _gather[(SLOTS,)](host, staging, order, count, p * SLOTS)
            resident = p
            v, lse = attention(
                runner,
                q,
                window,
                indices,
                window_lengths if p == 0 else empty,
                sink if p == 0 else masked_sink,
                pool,
                mapped[p],
                lengths[p],
            )
            # Merge one (token, head) per block without stacking all passes.
            part = v.view(-1, 1, 512), lse.view(-1, 1)
            total = part if total is None else merge_state(*total, *part)
        return total[0].view_as(q), total[1].view(T, H)

    return run_layer, count


def pair(runner, layers, indices, window_lengths, pool, host, ids):
    run_layer, count = prepare(pool, host, ids)
    outputs = []
    for q, window, sink in layers:
        outputs.append(run_layer(runner, q, window, indices, window_lengths, sink))
    return outputs, count


def cache(pack, rows):
    latent = torch.randn(rows // PAGE, PAGE, 512, device="cuda", dtype=torch.bfloat16)
    return pack(latent, kv_layout="NHD", inline_scale=True)


def main():
    torch.manual_seed(20261227)
    runner = SparseMLASm120Wrapper(
        kv_scale_format="ue8m0_g32_inline",
        extra_kv_fp4=True,
        compute_precision="bf16",
        backend="sparse",
        device=torch.device("cuda"),
    )
    windows = [
        cache(dsv41_fp8_quantize_pack_sparse_mla_cache, WINDOW + PAGE) for _ in range(2)
    ]
    full = cache(dsv41_fp4_quantize_pack_sparse_mla_cache, HOT + HOST)
    pool = torch.empty_like(full[: (HOT + SLOTS) // PAGE])
    pool[: HOT // PAGE].copy_(full[: HOT // PAGE])
    host = full[HOT // PAGE :].cpu().pin_memory().view(torch.int32)
    queries = torch.randn(2, T, H, 512, device="cuda", dtype=torch.bfloat16)
    indices = torch.arange(WINDOW, device="cuda", dtype=torch.int32)
    indices = indices + torch.arange(T, device="cuda", dtype=torch.int32)[:, None]
    window_lengths = indices.new_full((T,), WINDOW)
    sinks = torch.linspace(3, 8, 2 * H, device="cuda").view(2, H)
    layers = list(zip(queries, windows, sinks, strict=True))
    ids = indices.new_zeros((T, K))
    args = (runner, layers, indices, window_lengths, pool, host, ids)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            pair(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs, count = pair(*args)

    # Synchronization below is confined to validation after each replay.
    for misses in (0, SLOTS, SLOTS + 1, 1828, T * K, 0):
        if not misses and not HOT:
            continue  # No hot rows to select for the zero-miss case.
        if misses:
            cold = torch.randperm(HOST, device="cuda", dtype=torch.int32)[:misses]
            positions = torch.arange(T * K, device="cuda")
            selected = HOT + cold[positions % misses]
            if HOT and misses == SLOTS + 1:
                # Mix hot and cold rows in each request.
                selected[misses:] = (positions[misses:] % HOT).int()
                selected = selected[torch.randperm(T * K, device="cuda")]
            ids.copy_(selected.view(T, K))
        else:
            ids.copy_(torch.randint(HOT, (T, K), device="cuda", dtype=torch.int32))
        queries.normal_()
        graph.replay()
        assert count.item() == misses
        for (q, window, sink), (out, lse) in zip(layers, outputs, strict=True):
            expected, scores = attention(
                runner, q, window, indices, window_lengths, sink, full, ids, None
            )
            torch.testing.assert_close(lse, scores, rtol=0, atol=1e-4)
            torch.testing.assert_close(out, expected, rtol=0.02, atol=0.005)
        print(f"{misses} distinct misses, both calls match the device reference")


if __name__ == "__main__":
    main()
