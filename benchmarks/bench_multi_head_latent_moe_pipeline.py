# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun --standalone --nproc-per-node=8 benchmarks/bench_multi_head_latent_moe_pipeline.py."""

import argparse
import os
import statistics

import torch
import torch.distributed as dist

from bench_multi_head_latent_moe import make_inputs
from flashinfer.fused_moe import multi_head_latent_moe
from flashinfer.fused_moe.multi_head_latent_moe._pipeline import (
    check_pipeline,
    run_pipeline,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", type=int, default=3164, help="Equal local sequence length"
    )
    parser.add_argument("--chunk-rows", type=int, default=1024)
    parser.add_argument(
        "--quantization", choices=("bf16", "fp8", "mxfp8", "nvfp4"), default="bf16"
    )
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()
    if min(args.rows, args.chunk_rows, args.repeat) < 1:
        parser.error("positive counts required")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        group = dist.group.WORLD
        rank = dist.get_rank()
        world = dist.get_world_size()
        x, weights, bias = make_inputs(
            world * args.rows,
            2,
            512,
            2048,
            256,
            seed=442 + rank,
            quantization=args.quantization,
            paired=args.paired,
        )
        x = x.view(args.rows, 2 * world, 512)

        def run(chunk, overlap):
            return run_pipeline(
                x,
                weights,
                bias,
                group,
                chunk_rows=chunk,
                top_k=8,
                route_scale=5.16,
                overlap=overlap,
            )

        if world > 1:
            invalid = [
                (x.cpu() if rank == 0 else x, bias, args.chunk_rows, 8, 5.16),
                (x, bias.bfloat16() if rank == 0 else bias, args.chunk_rows, 8, 5.16),
                (x, bias, None if rank == 0 else args.chunk_rows, 8, 5.16),
                (x, bias, args.chunk_rows, 8, float("inf") if rank == 0 else 5.16),
            ]
            if args.quantization != "bf16":
                invalid.extend(
                    [
                        (x, bias, args.chunk_rows, 4, 5.16),
                        (x, bias, args.chunk_rows, 8, 0.0),
                    ]
                )
            for activation, offset, chunk, k, scale in invalid:
                try:
                    check_pipeline(
                        activation,
                        weights,
                        offset,
                        group,
                        chunk_rows=chunk,
                        top_k=k,
                        route_scale=scale,
                        overlap=True,
                    )
                except ValueError as exc:
                    if "invalid or inconsistent" not in str(exc):
                        raise
                else:
                    raise AssertionError("an invalid rank passed collective validation")

        modes = [(args.rows, False), (args.chunk_rows, False), (args.chunk_rows, True)]
        for chunk, overlap in modes:
            check_pipeline(
                x,
                weights,
                bias,
                group,
                chunk_rows=chunk,
                top_k=8,
                route_scale=5.16,
                overlap=overlap,
            )

        # Use all-gather as an independent reference for head and rank order.
        all_rows = x.new_empty((world * len(x), *x.shape[1:]))
        dist.all_gather_into_tensor(all_rows, x, group=group)
        local = multi_head_latent_moe(
            all_rows.chunk(world, dim=1)[rank], weights, bias, top_k=8, route_scale=5.16
        )
        parts = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(parts, local, group=group)
        reference = torch.cat([part.chunk(world)[rank] for part in parts], dim=1)
        del parts, all_rows, local
        whole, serial, pipelined = [run(*m) for m in modes]
        mismatch = torch.tensor(
            [
                not torch.equal(serial, pipelined),
                not torch.equal(whole, serial),
                not torch.equal(whole, reference),
            ],
            device=x.device,
            dtype=torch.int32,
        )
        dist.all_reduce(mismatch, op=dist.ReduceOp.MAX)
        if mismatch[0] or mismatch[2] or (args.quantization != "nvfp4" and mismatch[1]):
            raise RuntimeError(f"distributed output mismatch {mismatch.tolist()}")
        timings = []
        for step in range(args.repeat):
            values = [0.0] * 3
            for j in range(3) if step % 2 == 0 else reversed(range(3)):
                dist.barrier()
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                run(*modes[j])
                end.record()
                end.synchronize()
                values[j] = start.elapsed_time(end)
            timings.append(values)
        times = torch.tensor(timings, device=x.device)
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(
                "max-rank median ms (whole, serial chunks, pipeline)",
                [statistics.median(row) for row in times.T.tolist()],
                "whole differs",
                bool(mismatch[1]),
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
