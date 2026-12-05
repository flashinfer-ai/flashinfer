"""Benchmark BF16 norm/RoPE/KV append on packed QKV.

Run: python -m benchmarks.bench_qk_norm_rope_append --tokens 1 8 32
GPU time only; compilation, allocation and metadata construction are untimed.
Paired samples alternate execution order; JSON includes raw times in microseconds.
"""

import argparse
import json
import statistics

import torch
import flashinfer
from flashinfer.testing import bench_gpu_time
from flashinfer.trace.templates.rope import _qk_rmsnorm_rope_append_init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 8, 32, 128])
    parser.add_argument("--q-heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    args = parser.parse_args()
    for n in args.tokens:
        inputs = _qk_rmsnorm_rope_append_init(
            nnz=n,
            num_q_heads=args.q_heads,
            num_kv_heads=args.kv_heads,
            num_pages=max(8, n),
            page_size=16,
        )
        hq, hk = args.q_heads, args.kv_heads
        packed = inputs["qkv"].view(n, hq + 2 * hk, 128)
        q, k, v = packed[:, :hq], packed[:, hq : hq + hk], packed[:, hq + hk :]
        qn = torch.empty_like(q, memory_format=torch.contiguous_format)
        kn = torch.empty_like(k, memory_format=torch.contiguous_format)
        out = torch.empty_like(qn)
        # Treat each appended token as its own one-page request. The existing
        # append API and the new physical-slot API then write identical slots.
        slots = inputs["slot_mapping"]
        batch_indices = torch.arange(n, device="cuda", dtype=torch.int32)
        page_indices = (slots // 16).int()
        page_offsets = (slots % 16).int()
        indptr = torch.arange(n + 1, device="cuda", dtype=torch.int32)
        last_page_len = page_offsets + 1

        def composed():
            flashinfer.rmsnorm(q, inputs["q_weight"], inputs["eps"], out=qn)
            flashinfer.rmsnorm(k, inputs["k_weight"], inputs["eps"], out=kn)
            flashinfer.apply_rope_with_cos_sin_cache_inplace(
                inputs["positions"],
                qn.view(n, -1),
                kn.view(n, -1),
                128,
                inputs["cos_sin_cache"],
            )
            flashinfer.append_paged_kv_cache(
                kn,
                v,
                batch_indices,
                page_offsets,
                (inputs["key_cache"], inputs["value_cache"]),
                page_indices,
                indptr,
                last_page_len,
            )

        def fused():
            flashinfer.qk_rmsnorm_rope_append_paged_kv_cache(**inputs, out_q=out)

        initial_k = inputs["key_cache"].clone()
        initial_v = inputs["value_cache"].clone()
        composed()
        expected_q = qn.clone()
        expected_k = inputs["key_cache"].clone()
        expected_v = inputs["value_cache"].clone()
        inputs["key_cache"].copy_(initial_k)
        inputs["value_cache"].copy_(initial_v)
        fused()
        torch.testing.assert_close(out, expected_q, rtol=0.008, atol=0.03125)
        torch.testing.assert_close(
            inputs["key_cache"], expected_k, rtol=0.008, atol=0.03125
        )
        torch.testing.assert_close(inputs["value_cache"], expected_v, rtol=0, atol=0)
        row = {
            "tokens": n,
            "q_heads": hq,
            "kv_heads": hk,
            "gpu": torch.cuda.get_device_name(),
            "cold_l2": False,
            "timing": "bench_gpu_time CUPTI preferred; CUDA graph fallback",
            "us": {},
        }
        functions = {"composed": composed, "fused": fused}
        raw_us = {"composed": [], "fused": []}
        samples = []
        # Counterbalance measurement position within each workload, retaining
        # every raw timing and the actual order for downstream analysis.
        for sample_idx in range(100):
            order = ["composed", "fused"]
            if sample_idx % 2:
                order.reverse()
            sample_us = {}
            for name in order:
                times = bench_gpu_time(
                    functions[name],
                    enable_cupti=True,
                    use_cuda_graph=True,
                    cold_l2_cache=False,
                    dry_run_iters=20,
                    repeat_iters=1,
                    num_iters_within_graph=50,
                )
                sample_us[name] = [t * 1000 for t in times]
                raw_us[name].extend(sample_us[name])
            samples.append({"order": order, "us": sample_us})
        row["samples"] = samples
        row["us"] = {name: statistics.median(times) for name, times in raw_us.items()}
        row["speedup"] = row["us"]["composed"] / row["us"]["fused"]
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
