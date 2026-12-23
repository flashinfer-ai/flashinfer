# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reproducible cold-L2 CUDA-Graph microbenchmark for SM120 Fused-EP and Fused-TP MoE.

Matches ``benchmarks/bench_megamoe_mxfp4_sm120.py`` methodology:
  - Deterministic non-duplicate top-k balanced or Zipf-skewed routing
  - Optional 512 MiB L2 flush before every timed round (``--cold-l2``)
  - CUDA Graph capture with an unmeasured NCCL all-reduce gate before timing events
  - Reports cross-rank maximum latency per round, median over ``--rounds`` in µs

Example:
    torchrun --standalone --nproc_per_node=8 benchmarks/bench_sm120_fused_moe.py \\
        --arm fused_ep --act-dtype mxfp8 --routing balanced --cold-l2 \\
        --batches 1,4,8,16,32,64,128,224,256,512,1024
"""

from __future__ import annotations

import argparse
import datetime
import os
import statistics
from typing import Callable

import torch
import torch.distributed as dist

from flashinfer.megamoe.sm120_fused_tp import (
    ReturnCodec,
    Sm120FusedTpMoELayer,
    reslice_ep_to_tp,
)
from flashinfer.moe_ep import (
    BootstrapConfig,
    FleetParams,
    MegaConfig,
    MoEEpLayer,
    MoEEpTensors,
    PrequantizedMoEWeights,
    Sm120_Mxfp4_FusedEp_MegaMoeConfig,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark SM120 Fused-EP / Fused-TP MoE")
    p.add_argument("--arm", choices=("fused_ep", "fused_tp"), default="fused_ep")
    p.add_argument("--num-experts", type=int, default=384)
    p.add_argument("--hidden", type=int, default=5120)
    p.add_argument("--intermediate", type=int, default=2304)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--batches", type=str, default="1,4,8,16,32,64,128,224,256,512,1024")
    p.add_argument("--act-dtype", choices=("mxfp4", "mxfp8"), default="mxfp8")
    p.add_argument("--transport", default="auto")
    p.add_argument("--routing", choices=("balanced", "skewed"), default="balanced")
    p.add_argument("--zipf-alpha", type=float, default=0.85)
    p.add_argument("--cold-l2", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--include-quant", action=argparse.BooleanOptionalAction, default=False
    )
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--rounds", type=int, default=15)
    return p.parse_args()


def make_routes(
    routing: str,
    rank: int,
    world: int,
    m: int,
    experts: int,
    topk: int,
    zipf_alpha: float,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    if routing == "balanced":
        epr = experts // world
        g = torch.arange(m * world, device="cuda")[:, None]
        s = torch.arange(topk, device="cuda")[None, :]
        if world % topk == 0:
            stride = world // topk
            dest = s * stride + g % stride
        else:
            dest = (g * topk + s) % world
        flat = dest.reshape(-1)
        seen = torch.nn.functional.one_hot(flat, world).cumsum(0)
        turn = seen.gather(1, flat[:, None]).reshape(dest.shape) - 1
        idx = (dest * epr + turn % epr)[rank * m : (rank + 1) * m].contiguous()
    else:
        probs = torch.arange(1, experts + 1, device="cuda", dtype=torch.float32).pow(
            -zipf_alpha
        )
        probs = probs / probs.sum()
        idx = (
            torch.multinomial(
                probs.expand(m, -1), topk, replacement=False, generator=gen
            )
            .to(torch.int64)
            .contiguous()
        )
    w = torch.softmax(
        torch.randn(m, topk, device="cuda", generator=gen), -1
    ).contiguous()
    return idx, w


def _prequantize_bf16(
    x: torch.Tensor, act_dtype: str
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, hidden = x.shape
    xb = x.float().reshape(rows, hidden // 32, 32)
    amax = xb.abs().amax(dim=-1).clamp_min(1e-12)
    if act_dtype == "mxfp8":
        exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127.0, 127.0)
        x_sf = (exp.to(torch.int32) + 127).to(torch.uint8).contiguous()
        x_act = (
            (xb / torch.exp2(exp).unsqueeze(-1))
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .reshape(rows, hidden)
            .contiguous()
        )
        return x_act, x_sf
    exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-127.0, 127.0)
    x_sf = (exp.to(torch.int32) + 127).to(torch.uint8).contiguous()
    scaled = xb / torch.exp2(exp).unsqueeze(-1)
    mag_levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=x.device,
        dtype=torch.float32,
    )
    sign = (scaled < 0).to(torch.uint8) << 3
    mag_idx = (
        (scaled.abs().unsqueeze(-1) - mag_levels).abs().argmin(dim=-1).to(torch.uint8)
    )
    nibbles = (sign | mag_idx).reshape(rows, hidden // 2, 2)
    x_act = (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous()
    return x_act, x_sf


def time_cudagraph(
    run_fn, flush: torch.Tensor | None, warmup: int, rounds: int
) -> float:
    for _ in range(3):
        run_fn()
    torch.cuda.synchronize()
    gate = torch.zeros(1, dtype=torch.int32, device="cuda")
    s_ev = torch.cuda.Event(enable_timing=True, external=True)
    e_ev = torch.cuda.Event(enable_timing=True, external=True)
    graph = torch.cuda.CUDAGraph()
    dist.barrier()
    with torch.cuda.graph(graph):
        dist.all_reduce(gate)
        s_ev.record()
        run_fn()
        e_ev.record()
    for _ in range(warmup):
        if flush is not None:
            flush.zero_()
        graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    times_us = []
    for _ in range(rounds):
        if flush is not None:
            flush.zero_()
        graph.replay()
        e_ev.synchronize()
        ms = torch.tensor([s_ev.elapsed_time(e_ev)], device="cuda", dtype=torch.float32)
        dist.all_reduce(ms, op=dist.ReduceOp.MAX)
        times_us.append(float(ms.item()) * 1000.0)
    del graph, s_ev, e_ev
    torch.cuda.synchronize()
    return float(statistics.median(times_us))


def main() -> None:
    args = parse_args()
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dist.init_process_group(
        backend="nccl",
        device_id=torch.device("cuda", local),
        timeout=datetime.timedelta(minutes=15),
    )
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = torch.device("cuda", local)
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    cap = max(batches)
    flush = (
        torch.empty(512 << 20, dtype=torch.uint8, device=device)
        if args.cold_l2
        else None
    )
    gen = torch.Generator(device=device).manual_seed(7919 + rank)

    if rank == 0:
        print(
            f"SM120 {args.arm} Benchmark (world={world}, E={args.num_experts}, H={args.hidden}, "
            f"I={args.intermediate}, K={args.top_k}, act={args.act_dtype}, routing={args.routing}, "
            f"cold_l2={args.cold_l2}, include_quant={args.include_quant})"
        )
        print(f"{'B/rank':>8} | {'max_rank_median_us':>18}")
        print("-" * 30)

    if args.arm == "fused_ep":
        gen_w = torch.Generator(device=device).manual_seed(42 + rank)
        el = args.num_experts // world
        w13 = torch.randint(
            0,
            256,
            (el, 2 * args.intermediate, args.hidden // 2),
            dtype=torch.uint8,
            device=device,
            generator=gen_w,
        )
        w2 = torch.randint(
            0,
            256,
            (el, args.hidden, args.intermediate // 2),
            dtype=torch.uint8,
            device=device,
            generator=gen_w,
        )
        s13 = torch.randint(
            122,
            125,
            (el, 2 * args.intermediate, args.hidden // 32),
            dtype=torch.uint8,
            device=device,
            generator=gen_w,
        )
        s2 = torch.randint(
            122,
            125,
            (el, args.hidden, args.intermediate // 32),
            dtype=torch.uint8,
            device=device,
            generator=gen_w,
        )
        layer = MoEEpLayer(
            BootstrapConfig(
                rank=rank,
                world_size=world,
                device=local,
                process_group=dist.group.WORLD,
            ),
            FleetParams(
                num_experts=args.num_experts,
                token_hidden_size=args.hidden,
                max_tokens_per_rank=cap,
            ),
            PrequantizedMoEWeights(
                w13=w13.view(torch.float4_e2m1fn_x2),
                w2=w2.view(torch.float4_e2m1fn_x2),
                w13_scale=s13.view(torch.float8_e8m0fnu),
                w2_scale=s2.view(torch.float8_e8m0fnu),
            ),
            backend=MegaConfig(
                megakernel=Sm120_Mxfp4_FusedEp_MegaMoeConfig(
                    intermediate_size=args.intermediate,
                    top_k=args.top_k,
                    activation=args.act_dtype,
                    transport=args.transport,
                    swiglu_limit=10.0,
                )
            ),
        )
        try:
            for b in batches:
                x = (
                    torch.randn(
                        (b, args.hidden),
                        dtype=torch.bfloat16,
                        device=device,
                        generator=gen,
                    )
                    * 0.25
                )
                ids, w = make_routes(
                    args.routing,
                    rank,
                    world,
                    b,
                    args.num_experts,
                    args.top_k,
                    args.zipf_alpha,
                    gen,
                )
                tensors = MoEEpTensors(hidden_states=x, topk_ids=ids, topk_weights=w)
                out_buf = torch.empty(
                    (b, args.hidden), dtype=torch.bfloat16, device=device
                )
                if args.include_quant:

                    def _run_ep(
                        tensors_in: MoEEpTensors = tensors,
                        batch_val: int = b,
                        output_buf: torch.Tensor = out_buf,
                    ) -> None:
                        layer.stage_inputs(
                            tensors_in, compile_tokens_per_rank=batch_val
                        )
                        layer.compute_staged(output=output_buf)

                    run_ep: Callable[[], None] = _run_ep
                else:
                    layer.stage_inputs(tensors, compile_tokens_per_rank=b)

                    def _run_ep_staged(output_buf: torch.Tensor = out_buf) -> None:
                        layer.compute_staged(output=output_buf)

                    run_ep = _run_ep_staged
                med = time_cudagraph(
                    run_ep,
                    flush,
                    args.warmup,
                    args.rounds,
                )
                if rank == 0:
                    print(f"{b:8d} | {med:18.1f}", flush=True)
        finally:
            layer.destroy()
    else:
        gen_w = torch.Generator(device=device).manual_seed(42)
        w1f = torch.randint(
            0,
            256,
            (args.num_experts, 2 * args.intermediate, args.hidden // 2),
            dtype=torch.uint8,
            device=device,
            generator=gen_w,
        )
        w2f = torch.randint(
            0,
            256,
            (args.num_experts, args.hidden, args.intermediate // 2),
            dtype=torch.uint8,
            device=device,
            generator=gen_w,
        )
        s1f = torch.randint(
            122,
            125,
            (args.num_experts, 2 * args.intermediate, args.hidden // 32),
            dtype=torch.uint8,
            device=device,
            generator=gen_w,
        )
        s2f = torch.randint(
            122,
            125,
            (args.num_experts, args.hidden, args.intermediate // 32),
            dtype=torch.uint8,
            device=device,
            generator=gen_w,
        )
        tp_w = reslice_ep_to_tp(
            [(w1f, s1f, w2f, s2f)],
            rank=rank,
            world=world,
            intermediate=args.intermediate,
        )
        del w1f, w2f, s1f, s2f
        torch.cuda.empty_cache()
        tp_layer = Sm120FusedTpMoELayer(
            dist.group.WORLD,
            num_experts=args.num_experts,
            top_k=args.top_k,
            hidden=args.hidden,
            intermediate=args.intermediate,
            capacity=cap,
            weights=tp_w,
            device=device,
            return_codec=ReturnCodec.kLosslessBf16,
            swiglu_limit=10.0,
        )
        try:
            for b in batches:
                x = (
                    torch.randn(
                        (b, args.hidden),
                        dtype=torch.bfloat16,
                        device=device,
                        generator=gen,
                    )
                    * 0.25
                )
                ids, w = make_routes(
                    args.routing,
                    rank,
                    world,
                    b,
                    args.num_experts,
                    args.top_k,
                    args.zipf_alpha,
                    gen,
                )
                out_buf = torch.empty(
                    (b, args.hidden), dtype=torch.bfloat16, device=device
                )
                if args.include_quant:

                    def _run_tp_bf16(
                        x_in: torch.Tensor = x,
                        ids_in: torch.Tensor = ids,
                        w_in: torch.Tensor = w,
                        output_buf: torch.Tensor = out_buf,
                        batch_val: int = b,
                    ) -> None:
                        tp_layer.forward_bf16(
                            x_in,
                            ids_in,
                            w_in,
                            out=output_buf,
                            act_dtype=args.act_dtype,
                            tokens_bound=batch_val,
                        )

                    run_tp: Callable[[], None] = _run_tp_bf16
                else:
                    x_act, x_sf = _prequantize_bf16(x, args.act_dtype)

                    def _run_tp_prequant(
                        x_act_in: torch.Tensor = x_act,
                        x_sf_in: torch.Tensor = x_sf,
                        ids_in: torch.Tensor = ids,
                        w_in: torch.Tensor = w,
                        output_buf: torch.Tensor = out_buf,
                        batch_val: int = b,
                    ) -> None:
                        tp_layer.forward(
                            x_act_in,
                            x_sf_in,
                            ids_in,
                            w_in,
                            out=output_buf,
                            act_dtype=args.act_dtype,
                            tokens_bound=batch_val,
                        )

                    run_tp = _run_tp_prequant
                med = time_cudagraph(
                    run_tp,
                    flush,
                    args.warmup,
                    args.rounds,
                )
                if rank == 0:
                    print(f"{b:8d} | {med:18.1f}", flush=True)
        finally:
            tp_layer.destroy()

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
