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
uses NCCL all-to-all in both directions. Add --compare-overlap to time
chunked NCCL and copy-engine returns alongside serial NCCL and direct writes.
"""

import argparse
import json
import math
import os
import statistics
import time
from contextlib import ExitStack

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
def bench(tokens, chunks, weights, bias, compare_overlap):
    world = dist.get_world_size()
    rank = dist.get_rank()
    base, extra = divmod(tokens, world)
    counts = [base + (p < extra) for p in range(world)]
    local = counts[rank]
    hl, dim = bias.shape[0], 256
    heads = world * hl
    gen = torch.Generator(device="cuda").manual_seed(1234 + rank)
    x = torch.randn(
        local, heads, dim, generator=gen, device="cuda", dtype=torch.bfloat16
    )

    def dispatch(part, sizes):
        n = part.shape[0]
        send = part.view(n, world, hl, dim).transpose(0, 1).contiguous()
        recv = x.new_empty((sum(sizes), hl, dim))
        equal = min(sizes) == max(sizes)
        dist.all_to_all_single(
            recv,
            send.view(world * n, hl, dim),
            None if equal else sizes,
            None if equal else [n] * world,
        )
        return recv

    def combine(part):
        return multi_head_latent_moe(part, weights, bias, top_k=6, route_scale=4.9)

    def undispatch(values, sizes):
        n = sizes[rank]
        recv = x.new_empty((world * n, hl, dim))
        equal = min(sizes) == max(sizes)
        dist.all_to_all_single(
            recv,
            values,
            None if equal else [n] * world,
            None if equal else sizes,
        )
        return recv.view(world, n, hl, dim).transpose(0, 1).reshape(n, heads, dim)

    def nccl():
        return undispatch(combine(dispatch(x, counts)), counts)

    if compare_overlap and chunks > 1:
        comm = torch.cuda.Stream()
        available = [torch.cuda.Event() for _ in range(chunks)]
        computed = [torch.cuda.Event() for _ in range(chunks)]
        pieces = []
        offset = 0
        for i in range(chunks):
            size = max(counts) // chunks + (i < max(counts) % chunks)
            sizes = [max(0, min(size, n - offset)) for n in counts]
            pieces.append((x[offset : offset + size], sizes))
            offset += size

        def chunked_nccl():
            compute = torch.cuda.current_stream()
            comm.wait_stream(compute)
            incoming = []
            outgoing = []

            def issue_dispatch(i):
                part, sizes = pieces[i]
                with torch.cuda.stream(comm):
                    incoming.append(dispatch(part, sizes))
                    available[i].record(comm)

            issue_dispatch(0)
            for i, (_, sizes) in enumerate(pieces):
                if i + 1 < chunks:
                    issue_dispatch(i + 1)
                compute.wait_event(available[i])
                values = combine(incoming[i])
                incoming[i].record_stream(compute)
                computed[i].record(compute)
                with torch.cuda.stream(comm):
                    comm.wait_event(computed[i])
                    outgoing.append(undispatch(values, sizes))
                    values.record_stream(comm)
            compute.wait_stream(comm)
            for out in outgoing:
                out.record_stream(compute)
            return torch.cat(outgoing, dim=0)

    def make_peer(stack, mode):
        workspace = stack.enter_context(
            MultiHeadLatentMoEEP(
                dist.group.WORLD,
                tokens_per_rank=local,
                heads=heads,
                head_dim=dim,
                chunks=chunks,
                return_mode=mode,
            )
        )
        return lambda: workspace.run(x, weights, bias, top_k=6, route_scale=4.9)

    with ExitStack() as stack:
        calls = {"nccl": nccl, "peer": make_peer(stack, "direct")}
        if compare_overlap:
            calls["copy_engine"] = make_peer(stack, "copy_engine")
            if chunks > 1:
                calls["chunked_nccl"] = chunked_nccl
        reference = nccl()
        for label, call in list(calls.items())[1:]:
            ok = torch.tensor(int(torch.equal(reference, call())), device=x.device)
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            if not ok.item():
                raise AssertionError(f"{label} output differs from NCCL")
        del reference
        times = {label: [] for label in calls}
        for label in (*calls, *reversed(calls)):
            times[label].append(measure(calls[label]))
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
                        **{
                            f"{label}_ms": statistics.mean(ms)
                            for label, ms in times.items()
                        },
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
    parser.add_argument(
        "--compare-overlap",
        action="store_true",
        help="Also measure copy-engine returns and pipelined NCCL (serial NCCL for one chunk)",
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
            bench(tokens, chunks, weights, bias, args.compare_overlap)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
