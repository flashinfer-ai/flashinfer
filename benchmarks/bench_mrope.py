# SPDX-License-Identifier: Apache-2.0
"""GPU-only cached MRoPE timing; warm buffers, no packing, startup excluded."""

import argparse
import statistics
import torch
from flashinfer import apply_mrope_with_cos_sin_cache_inplace as mrope
from flashinfer.testing import bench_gpu_time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[1, 64, 117, 213, 512, 2048]
    )
    parser.add_argument("--q-heads", type=int, default=None)
    parser.add_argument("--kv-heads", type=int, default=None)
    parser.add_argument("--rotary-dim", type=int, choices=[64, 128], default=128)
    parser.add_argument("--fp32-cache", action="store_true")
    args = parser.parse_args()
    head_configs = (
        [(8, 4), (28, 4), (32, 8)]
        if args.q_heads is None and args.kv_heads is None
        else [
            (
                8 if args.q_heads is None else args.q_heads,
                4 if args.kv_heads is None else args.kv_heads,
            )
        ]
    )
    print(torch.cuda.get_device_name())
    for q_heads, kv_heads in head_configs:
        for n in args.tokens:
            qkv = torch.zeros(
                n,
                (q_heads + 2 * kv_heads) * 128,
                dtype=torch.bfloat16,
                device="cuda",
            )
            q = qkv[:, : q_heads * 128]
            k = qkv[:, q_heads * 128 : (q_heads + kv_heads) * 128]
            p = torch.randint(2048, (3, n), dtype=torch.int64, device="cuda")
            c = (
                torch.rand(
                    2048,
                    args.rotary_dim,
                    device="cuda",
                    dtype=torch.float32 if args.fp32_cache else q.dtype,
                )
                * 2
                - 1
            )
            half = args.rotary_dim // 2
            sections = (half - 2 * (half // 3), half // 3, half // 3)

            def run():
                mrope(p, q, k, 128, c, sections, mrope_interleaved=True)

            run()
            preferred = bench_gpu_time(run, enable_cupti=True, cold_l2_cache=False)
            # Explicit event crosscheck: CUPTI's fallback may use a shorter graph.
            events = bench_gpu_time(
                run,
                enable_cupti=False,
                use_cuda_graph=True,
                num_iters_within_graph=128,
                cold_l2_cache=False,
            )
            print(
                f"T={n} Hq={q_heads} Hk={kv_heads} R={args.rotary_dim} "
                f"preferred_us={statistics.median(preferred) * 1000:.3f} "
                f"event128_us={statistics.median(events) * 1000:.3f}"
            )


if __name__ == "__main__":
    main()
