# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Single-node head expert-parallel MoE microbenchmark.

torchrun --standalone --nproc-per-node="$EP_SIZE" benchmarks/bench_multi_head_latent_moe_ep.py
By default each rank owns three expert heads and starts with 28,900, 85,000
or 170,000 local tokens. With four ranks this reproduces the MAGI-2 shapes.
To run the same workload on six GPUs, set EP_SIZE=6 and pass
--heads 12 --shapes 115600:1 340000:1 680000:4. Global tokens are split as
evenly as possible, with any remainder assigned to the first ranks. Time
includes dispatch, local MoE and the return of combined rows. The reference
uses NCCL all-to-all in both directions.
"""

import argparse
import json
import math
import os
import statistics
import time

import torch
import torch.distributed as dist
from flashinfer.fused_moe import (
    MultiHeadLatentMoEEP,
    multi_head_latent_moe,
    prepare_multi_head_latent_moe_weights,
)


def measure(call):
    # All ranks must execute each collective the same number of times.
    device = torch.device("cuda", torch.cuda.current_device())
    warming = torch.ones((), dtype=torch.int32, device=device)
    start = time.monotonic()
    while True:
        for _ in range(8):
            call()
            torch.cuda.synchronize()
        warming.fill_(int(time.monotonic() - start < 2))
        dist.all_reduce(warming, op=dist.ReduceOp.MAX)
        if not warming.item():
            break
    dist.barrier()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(4):
        call()
    end.record()
    end.synchronize()
    local_reps = max(3, math.ceil(100 / max(begin.elapsed_time(end) / 4, 0.001)))
    block_reps = torch.tensor(local_reps, dtype=torch.int64, device=device)
    dist.all_reduce(block_reps, op=dist.ReduceOp.MAX)
    reps = int(block_reps.item())
    events = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
    for event in events[:-1]:
        event.record()
        for _ in range(reps):
            call()
    events[-1].record()
    events[-1].synchronize()
    ms = statistics.median(
        a.elapsed_time(b) / reps for a, b in zip(events[:-1], events[1:], strict=True)
    )
    worst = torch.tensor(ms, dtype=torch.float64, device="cuda")
    dist.all_reduce(worst, op=dist.ReduceOp.MAX)
    return worst.item()


@torch.no_grad()
def bench(tokens, chunks, weights, bias):
    world = dist.get_world_size()
    rank = dist.get_rank()
    base, extra = divmod(tokens, world)
    counts = [base + (p < extra) for p in range(world)]
    local = counts[rank]
    # With equal shards, keep NCCL's equal-size all-to-all implementation.
    owner_splits = counts if extra else None
    head_splits = [local] * world if extra else None
    hl, dim = bias.shape[0], 256
    heads = world * hl
    gen = torch.Generator(device="cuda").manual_seed(1234 + rank)
    x = torch.randn(
        local, heads, dim, generator=gen, device="cuda", dtype=torch.bfloat16
    )

    def nccl():
        send = x.view(local, world, hl, dim).transpose(0, 1).contiguous()
        send = send.view(world * local, hl, dim)
        recv = x.new_empty((tokens, hl, dim))
        dist.all_to_all_single(recv, send, owner_splits, head_splits)
        y = multi_head_latent_moe(recv, weights, bias, top_k=6, route_scale=4.9)
        result = torch.empty_like(send)
        dist.all_to_all_single(result, y, head_splits, owner_splits)
        return result.view(world, local, hl, dim).transpose(0, 1).reshape_as(x)

    with MultiHeadLatentMoEEP(
        dist.group.WORLD,
        tokens_per_rank=local,
        heads=heads,
        head_dim=dim,
        chunks=chunks,
    ) as workspace:

        def peer():
            return workspace.run(x, weights, bias, top_k=6, route_scale=4.9)

        reference = nccl()
        ok = torch.tensor(int(torch.equal(reference, peer())), device=x.device)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        if not ok.item():
            raise AssertionError("peer output differs from NCCL")
        del reference
        times = {"nccl": [], "peer": []}
        for label in ("nccl", "peer", "peer", "nccl"):
            times[label].append(measure(nccl if label == "nccl" else peer))
        if rank == 0:
            print(
                "EP_PR "
                + json.dumps(
                    dict(
                        gpu=torch.cuda.get_device_name(),
                        ranks=world,
                        heads=heads,
                        T=tokens,
                        tokens_per_rank=counts,
                        chunks=chunks,
                        bitwise=True,
                        periods_ms=times,
                        nccl_ms=statistics.mean(times["nccl"]),
                        peer_ms=statistics.mean(times["peer"]),
                    )
                ),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--heads", type=int, help="Total heads (default: three per rank)"
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        help="Global tokens and chunks for each case",
        metavar="T:CHUNKS",
    )
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        world = dist.get_world_size()
        heads = 3 * world if args.heads is None else args.heads
        if heads <= 0 or heads % world:
            parser.error(
                "--heads must be positive and divisible by the process-group size"
            )
        local_heads = heads // world
        cases = [
            (local * world, chunks)
            for local, chunks in ((28900, 1), (85000, 1), (170000, 4))
        ]
        if args.shapes:
            try:
                cases = [tuple(map(int, item.split(":"))) for item in args.shapes]
                for tokens, chunks in cases:
                    if not 1 <= chunks <= (tokens + world - 1) // world:
                        raise ValueError
            except ValueError:
                parser.error("each T:CHUNKS needs 1 <= CHUNKS <= ceil(T/group_size)")
        gen = torch.Generator(device="cuda").manual_seed(7 + rank)

        def weight(shape, scale, dtype):
            return (torch.randn(shape, generator=gen, device="cuda") * scale).to(dtype)

        g = local_heads * 256
        weights = prepare_multi_head_latent_moe_weights(
            weight((g, 256, 1280), 256**-0.5, torch.bfloat16),
            weight((g, 256, 1280), 256**-0.5, torch.bfloat16),
            weight((g, 1280, 256), 1280**-0.5, torch.bfloat16),
            weight((local_heads, 256, 256), 256**-0.5, torch.float32),
        )
        bias = weight((local_heads, 256), 0.01, torch.float32)
        for tokens, chunks in cases:
            bench(tokens, chunks, weights, bias)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
