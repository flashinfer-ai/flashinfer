"""Fused W4A16 MoE time for an intermediate size that is 32 mod 64: unpadded vs padded.

NVFP4 MoE checkpoints whose per-rank intermediate size is 32 mod 64 (for example
moe_intermediate_size 640 at TP4 = 160) are zero-padded by integrations to the next
multiple of 64, because the generic W4A16 tiles need FC2's K to be a multiple of 64.
This script times one fused MoE call per token count for the unpadded size and for
the padded size (``--padded``, default: next multiple of 64), with random NVFP4
weights of the same expert count and hidden size. Weight values do not change the
work, so the padded run stands in for a zero-padded checkpoint.

Timing is CUPTI GPU time per call (``bench_gpu_time``), median in microseconds, with
cold L2. The call is captured in a CUDA graph, as serving engines do, so the time is
the GPU span of its kernels without host launch gaps between them.

Example (Qwen3.8-Flash-Next NVFP4 shapes at TP4):

    python benchmarks/experimental/b12x/benchmark_w4a16_moe_intermediate_32_mod_64.py \\
        --experts 512 --topk 10 --hidden 2560 --intermediate 160 \\
        --tokens 5 40 512 2048
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch

from b12x._lib.intrinsics import swizzle_block_scale
from b12x.moe._shared.kernels.w4a16.kernel import run_w4a16_moe
from b12x.moe._shared.kernels.w4a16.prepare import (
    make_w4a16_packed_buffers,
    prepare_w4a16_modelopt_nvfp4_weights,
)
from flashinfer.testing import bench_gpu_time


def _prepared_weights(
    experts: int,
    hidden: int,
    intermediate: int,
    device: torch.device,
    generator: torch.Generator,
):
    rows = 2 * intermediate  # gated (silu): w1 and w3

    def fp4(shape):
        return torch.randint(
            0, 256, shape, dtype=torch.uint8, device=device, generator=generator
        )

    def block_scales(shape):
        values = 0.5 + 1.5 * torch.rand(shape, device=device, generator=generator)
        return swizzle_block_scale(values.to(torch.float8_e4m3fn))

    global_scale = torch.full((experts,), 0.01, dtype=torch.float32, device=device)
    return prepare_w4a16_modelopt_nvfp4_weights(
        fp4((experts, rows, hidden // 2)),
        block_scales((experts, rows, hidden // 16)),
        global_scale,
        fp4((experts, hidden, intermediate // 2)),
        block_scales((experts, hidden, intermediate // 16)),
        global_scale.clone(),
        activation="silu",
        params_dtype=torch.bfloat16,
    )


def _time_call_us(prepared, args, tokens: int) -> float:
    device = torch.device("cuda")
    # Seed by token count so both intermediate sizes receive identical routes.
    generator = torch.Generator(device="cuda").manual_seed(20261129 + tokens)
    x = (
        torch.randn(tokens, args.hidden, device=device, generator=generator) * 0.125
    ).to(torch.bfloat16)
    # Distinct experts per token, as a router's top-k would give.
    ids = (
        torch.rand(tokens, args.experts, device=device, generator=generator)
        .topk(args.topk, dim=1)
        .indices.to(torch.int32)
        .contiguous()
    )
    weights = torch.softmax(
        torch.randn(tokens, args.topk, device=device, generator=generator), dim=-1
    )
    buffers = make_w4a16_packed_buffers(
        prepared, m=tokens, topk=args.topk, dtype=x.dtype, device=device
    )

    def run():
        run_w4a16_moe(
            x,
            prepared,
            weights,
            ids,
            activation="silu",
            fast_math=True,
            intermediate_cache13=buffers.intermediate_cache13,
            intermediate_cache2=buffers.intermediate_cache2,
            output=buffers.output,
            fc1_c_tmp=buffers.fc1_c_tmp,
            fc2_c_tmp=buffers.fc2_c_tmp,
            packed_route_indices=buffers.packed_route_indices,
            block_expert_ids=buffers.block_expert_ids,
            packed_route_count=buffers.packed_route_count,
            expert_offsets=buffers.expert_offsets,
            expert_counts=buffers.expert_counts,
        )

    run()  # compile outside the timed region
    torch.cuda.synchronize()
    times_ms = bench_gpu_time(
        run,
        enable_cupti=True,
        use_cuda_graph=True,
        cold_l2_cache=True,
        dry_run_time_ms=args.warmup_ms,
        repeat_time_ms=args.repeat_ms,
    )
    return statistics.median(times_ms) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experts", type=int, default=512)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--hidden", type=int, default=2560)
    parser.add_argument("--intermediate", type=int, default=160)
    parser.add_argument(
        "--padded",
        type=int,
        default=None,
        help="padded intermediate size (default: next multiple of 64)",
    )
    parser.add_argument("--tokens", type=int, nargs="+", default=[5, 40, 512, 2048])
    parser.add_argument("--warmup-ms", type=int, default=50)
    parser.add_argument("--repeat-ms", type=int, default=300)
    parser.add_argument(
        "--json", action="store_true", help="print one JSON line per row"
    )
    args = parser.parse_args()
    if args.intermediate % 64 != 32:
        raise SystemExit("--intermediate must be 32 mod 64")
    padded = (
        args.padded
        if args.padded is not None
        else ((args.intermediate + 63) // 64) * 64
    )
    if padded <= args.intermediate or padded % 64 != 0:
        raise SystemExit("--padded must be a multiple of 64 above --intermediate")

    generator = torch.Generator(device="cuda").manual_seed(20261129)
    results = {}
    for size in (padded, args.intermediate):
        prepared = _prepared_weights(
            args.experts, args.hidden, size, torch.device("cuda"), generator
        )
        results[size] = {
            tokens: _time_call_us(prepared, args, tokens) for tokens in args.tokens
        }
        del prepared
        torch.cuda.empty_cache()

    if not args.json:
        print(
            f"{torch.cuda.get_device_name()}  experts={args.experts} "
            f"top_k={args.topk} hidden={args.hidden}  "
            f"intermediate {args.intermediate} vs padded {padded}"
        )
        print(f"{'tokens':>8} {'padded us':>11} {'unpadded us':>12} {'change':>8}")
    for tokens in args.tokens:
        base, new = results[padded][tokens], results[args.intermediate][tokens]
        change = 100.0 * (new / base - 1.0)
        if args.json:
            print(
                json.dumps(
                    {
                        "tokens": tokens,
                        "padded_us": round(base, 1),
                        "unpadded_us": round(new, 1),
                        "change_pct": round(change, 1),
                    }
                )
            )
        else:
            print(f"{tokens:>8} {base:>11.1f} {new:>12.1f} {change:>+7.1f}%")


if __name__ == "__main__":
    main()
