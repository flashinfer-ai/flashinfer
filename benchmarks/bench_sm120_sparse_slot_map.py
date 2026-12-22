# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Compare direct slot-map QSA with preparing the counted, gated inputs.

Run on SM120 with python benchmarks/bench_sm120_sparse_slot_map.py.
The V4.1 comparison holds the packed cache fixed and changes only split count.
Warm CUDA graph replay excludes compilation, input creation and cache writes.
"""

import statistics

import torch

from flashinfer.mla import (
    cake_sparse_mla_sm120_dsv41_mixed_decode,
    dsv41_fp4_quantize_pack_sparse_mla_cache,
    dsv41_fp8_quantize_pack_sparse_mla_cache,
)
from flashinfer.sparse import qsa_sparse_paged_attention
from flashinfer.testing import bench_gpu_time


def measure(fn):
    fn()
    return (
        statistics.median(
            bench_gpu_time(
                fn,
                enable_cupti=True,
                use_cuda_graph=True,
                cold_l2_cache=False,
                dry_run_iters=10,
                repeat_iters=100,
            )
        )
        * 1000
    )


def qsa(rows):
    q = torch.randn(rows, 12, 256, dtype=torch.bfloat16)
    k, v = (torch.randint(256, (8192, 1, 1, 128), dtype=torch.uint8) for _ in range(2))
    sf = torch.rand(8192, 1, 1, 16).to(torch.float8_e4m3fn)
    table = torch.randperm(8192, dtype=torch.int32)[None]
    req = torch.zeros(rows, dtype=torch.int32)
    positions = torch.randint(8192, (rows, 2051), dtype=torch.int32)
    lengths = torch.randint(4096, 8193, (rows,), dtype=torch.int32)
    # An identity gate preserves ungated attention with the counted interface.
    gate = torch.full_like(q, float("inf"))

    def run(direct):
        ids = positions
        if not direct:
            ids = torch.nn.functional.pad(
                positions.masked_fill(positions >= lengths[:, None], -1),
                (0, 1),
                value=positions.shape[1],
            )
        return qsa_sparse_paged_attention(
            q,
            k,
            v,
            ids,
            table,
            req,
            False,
            k_scale=1.0,
            v_scale=1.0,
            output_gate=None if direct else gate,
            k_sf=sf,
            v_sf=sf,
            backend="default",
            seq_lens=lengths if direct else None,
        )

    torch.testing.assert_close(run(False), run(True), atol=0.02, rtol=0.02)
    return measure(lambda: run(False)), measure(lambda: run(True))


def ordered_slots(rows, kv_heads):
    """Time only the direct path, including split reduction when needed."""
    torch.manual_seed(777)
    requests = 1 if rows == 8192 else rows
    slots = requests * 8192
    k, v = (
        torch.randint(256, (slots, 1, kv_heads, 128), dtype=torch.uint8)
        for _ in range(2)
    )
    ks, vs = (
        torch.randint(28, 60, (slots, 1, kv_heads, 16), dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        for _ in range(2)
    )
    q = torch.randn(rows, 12 * kv_heads, 256, dtype=torch.bfloat16)
    table = (
        torch.randperm(slots // 128, dtype=torch.int32)[:, None] * 128
        + torch.arange(128, dtype=torch.int32)
    ).view(requests, 8192)
    req = torch.arange(rows, dtype=torch.int32) % requests
    lengths = (
        torch.arange(1, rows + 1, dtype=torch.int32)
        if rows == 8192
        else torch.full((rows,), 8192, dtype=torch.int32)
    )

    # Sort up to 512 complete groups by position, then append the partial group.
    count = lengths[:, None] // 4
    scores = torch.rand(rows, 2048).masked_fill_(torch.arange(2048) >= count, -1.0)
    groups = scores.topk(512, dim=1).indices.sort(dim=1).values
    col = torch.arange(2051, dtype=torch.int32)
    body = groups[:, (col // 4).clamp_max(511)] * 4 + col % 4
    tail = col - count.clamp_max(512) * 4
    ids = torch.where(
        tail < 0, body, torch.where(tail < lengths[:, None] % 4, count * 4 + tail, -1)
    ).int()

    def run():
        return qsa_sparse_paged_attention(
            q,
            k,
            v,
            ids,
            table,
            req,
            False,
            k_scale=1.0,
            v_scale=1.0,
            k_sf=ks,
            v_sf=vs,
            output_gate=None,
            seq_lens=lengths,
            backend="default",
        )

    return measure(run)


def mla(heads):
    q = torch.randn(128, heads, 512, dtype=torch.bfloat16)
    main = dsv41_fp8_quantize_pack_sparse_mla_cache(
        torch.randn(16, 256, 1, 512, dtype=q.dtype), kv_layout="NHD"
    )
    extra = dsv41_fp4_quantize_pack_sparse_mla_cache(
        torch.randn(32, 128, 1, 512, dtype=q.dtype), kv_layout="NHD"
    )
    idx = torch.randint(4096, (128, 128), dtype=torch.int32)
    ids = torch.randint(4096, (128, 512), dtype=torch.int32)
    lengths = torch.full((128,), 512, dtype=torch.int32)
    out = torch.empty_like(q)
    lse = torch.empty(128, heads)
    mid = torch.empty(128, heads, 10, 512, dtype=q.dtype)
    mid_lse = torch.empty(128, heads, 10)

    def run(splits):
        cake_sparse_mla_sm120_dsv41_mixed_decode(
            q,
            main,
            idx,
            out,
            lse,
            512**-0.5,
            extra_kv_cache=extra,
            extra_indices=ids,
            extra_topk_length=lengths,
            mid_out=mid,
            mid_lse=mid_lse,
            num_splits=splits,
        )

    return measure(lambda: run(1)), measure(lambda: run(None))


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_default_device("cuda")
    with torch.cuda.stream(torch.cuda.Stream()):
        print("QSA rows, prepared-count path (us), direct slot map (us)")
        for rows in (1, 8, 32, 128, 256, 1024):
            print(rows, *qsa(rows))
        print("V4.1 heads, one split (us), planned (us)")
        for heads in (8, 16):
            print(heads, *mla(heads))
        print("QSA rows, KV heads, ordered slot map (us)")
        for rows in (1, 2, 3, 4, 8, 16, 8192):
            for kv_heads in (1, 2):
                print(rows, kv_heads, ordered_slots(rows, kv_heads))
