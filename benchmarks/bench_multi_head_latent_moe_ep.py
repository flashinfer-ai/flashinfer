# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Four-GPU MAGI-2 layer microbenchmark.

torchrun --standalone --nproc-per-node=4 benchmarks/bench_multi_head_latent_moe_ep.py
All ranks start with their local tokens and all 12 heads. Time includes input
dispatch, local MoE and the return of combined rows. The reference uses NCCL
all-to-all in both directions. T is the global token count.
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
    start = time.monotonic()
    while time.monotonic() - start < 2:
        call()
        torch.cuda.synchronize()
    dist.barrier()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(4):
        call()
    end.record()
    end.synchronize()
    reps = max(3, math.ceil(100 / max(begin.elapsed_time(end) / 4, 0.001)))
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
    local = tokens // world
    hl, dim = 12 // world, 256
    gen = torch.Generator(device="cuda").manual_seed(1234 + rank)
    x = torch.randn(local, 12, dim, generator=gen, device="cuda", dtype=torch.bfloat16)

    def nccl():
        send = x.view(local, world, hl, dim).transpose(0, 1).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        y = multi_head_latent_moe(
            recv.view(tokens, hl, dim), weights, bias, top_k=6, route_scale=4.9
        )
        result = torch.empty_like(send)
        dist.all_to_all_single(result, y.view_as(send))
        return result.transpose(0, 1).reshape_as(x)

    with MultiHeadLatentMoEEP(
        dist.group.WORLD, tokens_per_rank=local, heads=12, head_dim=dim, chunks=chunks
    ) as workspace:

        def peer():
            return workspace.run(x, weights, bias, top_k=6, route_scale=4.9)

        reference = nccl()
        ok = torch.tensor(int(torch.equal(reference, peer())), device=x.device)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        if not ok.item():
            raise AssertionError("four-rank peer output differs from NCCL")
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
                        T=tokens,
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
        "--shapes",
        nargs="+",
        default=["115600:1", "340000:1", "680000:4"],
        metavar="T:CHUNKS",
    )
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        if dist.get_world_size() != 4:
            raise ValueError("launch four ranks on one node")
        gen = torch.Generator(device="cuda").manual_seed(7 + rank)

        def weight(shape, scale, dtype):
            return (torch.randn(shape, generator=gen, device="cuda") * scale).to(dtype)

        g = 3 * 256
        weights = prepare_multi_head_latent_moe_weights(
            weight((g, 256, 1280), 256**-0.5, torch.bfloat16),
            weight((g, 256, 1280), 256**-0.5, torch.bfloat16),
            weight((g, 1280, 256), 1280**-0.5, torch.bfloat16),
            weight((3, 256, 256), 256**-0.5, torch.float32),
        )
        bias = weight((3, 256), 0.01, torch.float32)
        for case in args.shapes:
            t, c = map(int, case.split(":"))
            if t % 4:
                raise ValueError(
                    "global tokens must divide evenly across the four ranks"
                )
            bench(t, c, weights, bias)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
