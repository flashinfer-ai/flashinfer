"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Cold-L2 graph replay of pre-routed SM90 block-FP8 MoE, including both
projections and the weighted reduction. The default mode also runs on
checkouts where a small-T kernel is unavailable for the requested shape.

python benchmarks/bench_moe_fp8_grouped_smallt_sm90.py --backends default cutlass smallt
python benchmarks/bench_moe_fp8_grouped_smallt_sm90.py --routes uniform zipf shared --rounds 3
"""

import argparse
import statistics
from itertools import product

import torch

from flashinfer import autotune
from flashinfer.fused_moe import (
    BackendOptions,
    CutlassFp8BlockConfig,
    ExecutionConfig,
    ExpertConfig,
    MoEActivationPack,
    MoEConfig,
    MoELayer,
    MoEWeightPack,
    QuantConfig,
    QuantFormat,
    RoutingConfig,
    SpecializedFp8BlockSmallTConfig,
    SwiGLU,
)
from flashinfer.testing import bench_gpu_time


def _weights(experts, h, i):
    def matrix(rows, cols):
        raw = torch.randn(experts, rows, cols, device="cuda")
        weight = raw.mul_(76).clamp_(-448, 448).to(torch.float8_e4m3fn)
        scales = torch.empty(experts, rows // 128, cols // 128, device="cuda")
        scales.uniform_(0.55, 1.45).div_(76 * cols**0.5)
        return weight, scales

    w1, s1 = matrix(2 * i, h)
    w2, s2 = matrix(h, i)
    pack = MoEWeightPack()
    pack.prepare_for(
        "cutlass_fp8_block",
        {
            "fc1_expert_weights": w1,
            "fc2_expert_weights": w2,
            "fc1_block_scale": s1,
            "fc2_block_scale": s2,
        },
    )
    return pack


def _layer(args, backend):
    candidates = {
        "smallt": SpecializedFp8BlockSmallTConfig,
        "cutlass": CutlassFp8BlockConfig,
    }
    options = {}
    if backend != "default":
        options["backend"] = BackendOptions(candidates=(candidates[backend](),))
    return MoELayer(
        MoEConfig(
            routing=RoutingConfig(num_experts=args.experts, top_k=args.top_k),
            quant=QuantConfig(
                weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
            ),
            experts=ExpertConfig(intermediate_size=args.intermediate),
            activation=SwiGLU(),
            execution=ExecutionConfig(enable_pdl=args.pdl, tune_max_num_tokens=16),
            **options,
        )
    )


def _activation(args, t, route, seed):
    torch.manual_seed(seed)
    x = torch.randn(t, args.hidden, device="cuda").bfloat16()
    logits = torch.randn(t, args.experts, device="cuda")
    if route == "zipf":
        # Sample without replacement and randomize which experts are hot.
        popularity = (
            torch.arange(1, args.experts + 1, device="cuda").float().reciprocal_()
        )
        ranks = torch.multinomial(popularity.expand(t, -1), args.top_k)
        ids = torch.randperm(args.experts, device="cuda")[ranks]
    else:
        ids = logits.topk(args.top_k).indices
        if route == "shared":
            ids = ids[:1].expand(t, -1).contiguous()
    probs = torch.rand(t, args.top_k, device="cuda")
    probs /= probs.sum(-1, keepdim=True)
    return MoEActivationPack(x, None, ids.int(), probs), ids.unique().numel()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--intermediate", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument(
        "--routes",
        nargs="+",
        choices=["uniform", "zipf", "shared"],
        default=["uniform"],
    )
    parser.add_argument(
        "--rounds", type=int, default=1, help="Independent routing samples"
    )
    parser.add_argument("--autotune", action="store_true", help="Tune before timing")
    parser.add_argument(
        "--pdl",
        action=argparse.BooleanOptionalAction,
        help="Enable or disable programmatic dependent launch (default: device auto)",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["default", "cutlass", "smallt"],
        default=["default"],
    )
    parser.add_argument("--seed", type=int, default=430)
    args = parser.parse_args()
    if torch.cuda.get_device_capability() != (9, 0):
        parser.error("This benchmark requires SM90")
    if not 1 <= args.top_k <= args.experts or not all(
        1 <= t <= 16 for t in args.tokens
    ):
        parser.error("Expected 1 <= top-k <= experts and 1 to 16 tokens")
    if any(x <= 0 or x % 128 for x in (args.hidden, args.intermediate)):
        parser.error("Hidden and intermediate sizes must be positive multiples of 128")

    if args.rounds < 1:
        parser.error("Expected at least one round")

    print(torch.cuda.get_device_name(), args)
    torch.manual_seed(args.seed)
    weights = _weights(args.experts, args.hidden, args.intermediate)
    print("tokens,routes,seed,unique_experts,requested,selected,median_us")
    for t, route, r in product(args.tokens, args.routes, range(args.rounds)):
        seed = args.seed + 1 + t + 13 * r
        act, unique = _activation(args, t, route, seed)
        for backend in args.backends:
            layer = _layer(args, backend)
            # Complete backend selection and JIT before graph capture.
            with autotune(args.autotune):
                out = layer(act, weights)
            if not torch.isfinite(out).all():
                raise RuntimeError(f"Non-finite {backend} output")
            # Capture explicitly so the CUDA event fallback also flushes L2
            # between replays when CUPTI is unavailable.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                layer(act, weights)
            ms = bench_gpu_time(
                graph.replay,
                enable_cupti=True,
                cold_l2_cache=True,
                dry_run_iters=15,
                repeat_iters=101,
            )
            us = statistics.median(ms) * 1000
            print(
                f"{t},{route},{seed},{unique},{backend},{layer.winner_backend},{us:.3f}"
            )


if __name__ == "__main__":
    main()
