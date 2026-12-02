# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fixed N2R2 sources NVFP4 GIN timing, with explicit public/native boundaries.

Launch through torchrun with two nodes and two workers per node. --output-dir
must be shared by all ranks. Initialization, compilation and weight/input
preparation are excluded. Cache is warm unless --cold-l2 is set. CUDA event windows include
launch gaps; completed wall latency is reported separately. This is not a
comparison against a donor implementation.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import warnings
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from flashinfer.moe_ep import (
    BootstrapConfig,
    FleetParams,
    MegaConfig,
    MoEEpLayer,
    MoEEpTensors,
    MoEWeightPack,
    Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument(
        "--cold-l2",
        action="store_true",
        help="Flush 512 MiB outside each sample window.",
    )
    parser.add_argument(
        "--export-fixtures",
        action="store_true",
        help="Save staged inputs and weights for reproducible donor comparisons.",
    )
    parser.add_argument(
        "--cupti",
        action="store_true",
        help="Also measure the prepared pipeline with FlashInfer's CUPTI helper.",
    )
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    if (
        int(os.environ.get("WORLD_SIZE", 1)),
        int(os.environ.get("LOCAL_WORLD_SIZE", 1)),
    ) != (4, 2):
        raise ValueError("This benchmark requires N2R2.")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="cpu:gloo,cuda:nccl", timeout=timedelta(seconds=90))
    rank = dist.get_rank()
    generator = torch.Generator(device="cuda").manual_seed(101 + rank)
    layer = MoEEpLayer(
        bootstrap=BootstrapConfig(
            world_size=4,
            rank=rank,
            auto_bootstrap=False,
            device=torch.cuda.current_device(),
        ),
        fleet_params=FleetParams(
            num_experts=48, max_tokens_per_rank=32, token_hidden_size=7168
        ),
        weights=MoEWeightPack(
            w13=torch.randn(
                (12, 3072, 7168),
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            )
            * 0.01,
            w2=torch.randn(
                (12, 7168, 1536),
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            )
            * 0.01,
        ),
        backend=MegaConfig(
            megakernel=Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
                intermediate_size=1536, top_k=4, internode=True, ranks_per_node=2
            ),
            quantize_input=True,
            preprocess_weights=True,
        ),
    )
    evict = (
        torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        if args.cold_l2
        else None
    )
    records = []
    for case in ("balanced", "remote"):
        x = torch.randn(
            (32, 7168), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        scores = torch.rand((32, 48), device="cuda", generator=generator)
        weights, ids = scores.topk(4, dim=-1)
        if case == "remote":
            start = (1 - rank // 2) * 24
            ids.copy_(torch.arange(start, start + 4, device="cuda").repeat(32, 1))
        inputs = MoEEpTensors(hidden_states=x, topk_ids=ids, topk_weights=weights)
        layer.warmup(inputs)
        workspace = layer._workspace
        if not workspace._nccl_device_bitcode_inlined:
            raise RuntimeError(
                "Performance qualification requires inline NCCL bitcode."
            )
        expected = layer.forward(inputs).clone()

        if args.export_fixtures:

            def record(tensor):
                transpose = tensor.ndim == 3 and tensor.stride(-1) != 1
                physical = tensor.transpose(-1, -2) if transpose else tensor
                return dict(
                    data=physical.view(torch.uint8).contiguous().cpu(),
                    dtype=str(tensor.dtype).removeprefix("torch."),
                    transpose=transpose,
                )

            l1, l2 = layer.get_transformed_weights()
            fixture = {
                name: record(value)
                for name, value in dict(
                    x=workspace.x,
                    sf=workspace.x_sf,
                    ids=workspace.topk_idx,
                    scores=workspace.topk_weights,
                    w1=l1[0],
                    s1=l1[1],
                    w2=l2[0],
                    s2=l2[1],
                ).items()
            }
            fixture["expected"] = expected.cpu()
            folder = args.output_dir / case / "fixtures"
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(fixture, folder / f"on-rank-{rank}.pt")

        # This boundary deliberately excludes FI admission/staging and prepare.
        # The workspace retains the warmed pointer bindings and owning tensors.
        def native():
            workspace._compiled(**workspace._launch_kwargs)

        def public():
            return layer.forward(inputs)

        functions = {"public_eager": public, "prepared_eager": native}
        graphs = []
        for name, fn in (("public_graph", public), ("prepared_graph", native)):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            # Prepare native bindings on this stream outside capture.
            with torch.cuda.stream(stream):
                workspace.prepare(*layer.get_transformed_weights())
            with torch.cuda.graph(graph, stream=stream):
                fn()
            graphs.append(graph)
            functions[name] = graph.replay
        # The native eager boundary uses this thread's current stream again.
        workspace.prepare(*layer.get_transformed_weights())
        for name, fn in functions.items():
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            torch.testing.assert_close(
                workspace.output_activation[:32], expected, rtol=0, atol=0
            )
            samples = []
            for iteration in range(args.samples):
                if evict is not None:
                    evict.fill_((iteration + 1) % 255)
                    torch.cuda.synchronize()
                dist.barrier()
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                before = time.perf_counter()
                start.record()
                fn()
                end.record()
                end.synchronize()
                wall_ms = (time.perf_counter() - before) * 1000
                samples.append(
                    {
                        "iteration": iteration,
                        "stream_window_ms": start.elapsed_time(end),
                        "completed_wall_ms": wall_ms,
                    }
                )
            record = {"case": case, "execution": name, "samples": samples}
            if args.cupti and name.startswith("prepared_"):
                from flashinfer.testing import bench_gpu_time

                with warnings.catch_warnings(record=True) as notes:
                    spans = bench_gpu_time(
                        fn,
                        enable_cupti=True,
                        dry_run_iters=5,
                        repeat_iters=args.samples,
                        cold_l2_cache=args.cold_l2,
                        aggregate_op=lambda values: values[rank],
                    )
                record["helper_gpu_span_ms"] = [float(value) for value in spans]
                record["helper_backend"] = (
                    "cuda_events_fallback"
                    if any("Falling back" in str(note.message) for note in notes)
                    else "cupti"
                )
                record["helper_cache"] = (
                    "automatic 2x-L2 flush" if args.cold_l2 else "warm"
                )
            records.append(record)
        graphs.clear()
    payload = {
        "rank": rank,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "shape": {
            "tokens": 32,
            "hidden": 7168,
            "intermediate": 1536,
            "experts": 48,
            "topk": 4,
        },
        "cache": "512 MiB L2 eviction before each sample"
        if args.cold_l2
        else "warm; no flush",
        "records": records,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"rank-{rank}.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    peers = [None] * 4
    dist.all_gather_object(peers, payload)
    if rank == 0:
        summary = []
        for index, record in enumerate(records):
            row = {
                "case": record["case"],
                "execution": record["execution"],
                "samples": args.samples,
                "aggregation": "max rank per iteration",
            }
            for metric in ("stream_window_ms", "completed_wall_ms"):
                values = [
                    max(peer["records"][index]["samples"][i][metric] for peer in peers)
                    for i in range(args.samples)
                ]
                row[metric] = {
                    "median": statistics.median(values),
                    "mean": statistics.mean(values),
                    "stdev": statistics.stdev(values),
                }
            summary.append(row)
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(json.dumps(summary, indent=2), flush=True)
    layer.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
