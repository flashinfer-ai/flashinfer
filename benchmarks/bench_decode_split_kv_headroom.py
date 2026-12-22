"""
Tensor-core (fa2) batch decode with and without ``split_kv_headroom``.

Past the default split budget (2 CTAs per SM per KV head) the planner cuts no request, so a long request decoded with
many short ones is read by one CTA per head and sets the duration of the call. This script times ``run()`` for batches
of N short requests, with and without one long request, at ``split_kv_headroom`` 0 and S, under the CUDA-graph planner
(the grid of a graph of N rows, as a serving engine replays it) and without it.

Times are medians of ``bench_gpu_time(..., enable_cupti=True)``: the GPU time of one ``run()`` from the start of its
first kernel to the end of its last (the attention kernel and, for a split plan, the merge kernel), with the L2 cache
flushed before each run; ``plan()`` and JIT compilation are not timed. Under the CUDA-graph planner each timed run
replays a CUDA graph of one ``run()``, as a serving engine does, so no host launch time falls between its kernels;
without it ``run()`` is launched eagerly and the span also covers any launch gap between them. CUPTI timing needs
``pip install -U cupti-python`` on CUDA 13+; without it ``bench_gpu_time`` falls back to CUDA events, which also
time launch gaps, and under the CUDA-graph planner keeps the L2 cold by rotating copies of ``q`` and the KV cache
instead of flushing it, which is less exact; report the CUPTI timings.

usage: python benchmarks/bench_decode_split_kv_headroom.py [--headroom 8] [--cuda-graph-planner 1]
"""

import argparse

import numpy as np
import torch

import flashinfer
from flashinfer.testing.utils import bench_gpu_time

PAGE_SIZE = 16
HEAD_DIM = 128
DTYPE = torch.bfloat16


def make_batch(kv_lens, num_kv_heads, num_qo_heads, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    pages = [(n + PAGE_SIZE - 1) // PAGE_SIZE for n in kv_lens]
    indptr = torch.tensor([0] + pages).cumsum(0).int()
    indices = torch.randperm(int(indptr[-1]), generator=g).int()
    last_page_len = torch.tensor(
        [(n - 1) % PAGE_SIZE + 1 for n in kv_lens], dtype=torch.int32
    )
    q = torch.randn(len(kv_lens), num_qo_heads, HEAD_DIM, generator=g).to(0, DTYPE)
    kv_data = torch.randn(
        int(indptr[-1]), 2, PAGE_SIZE, num_kv_heads, HEAD_DIM, generator=g
    ).to(0, DTYPE)
    return indptr.to(0), indices.to(0), last_page_len.to(0), q, kv_data


def time_run(kv_lens, num_kv_heads, num_qo_heads, headroom, cuda_graph_planner):
    indptr, indices, last_page_len, q, kv_data = make_batch(
        kv_lens, num_kv_heads, num_qo_heads
    )
    batch_size = len(kv_lens)
    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")
    kwargs = {}
    if cuda_graph_planner:
        kwargs = dict(
            use_cuda_graph=True,
            paged_kv_indptr_buffer=torch.empty(
                batch_size + 1, dtype=torch.int32, device="cuda:0"
            ),
            paged_kv_indices_buffer=torch.empty(
                indices.numel(), dtype=torch.int32, device="cuda:0"
            ),
            paged_kv_last_page_len_buffer=torch.empty(
                batch_size, dtype=torch.int32, device="cuda:0"
            ),
        )
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, "NHD", use_tensor_cores=True, **kwargs
    )
    wrapper.plan(
        indptr,
        indices,
        last_page_len,
        num_qo_heads,
        num_kv_heads,
        HEAD_DIM,
        PAGE_SIZE,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
        split_kv_headroom=headroom,
    )
    info = wrapper._plan_info
    ms = np.median(
        bench_gpu_time(
            wrapper.run,
            input_args=(q, kv_data),
            enable_cupti=True,
            use_cuda_graph=bool(cuda_graph_planner),
        )
    )
    return ms * 1e3, int(info[0]), bool(info[14])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headroom", type=int, default=8)
    ap.add_argument("--cuda-graph-planner", type=int, default=1)
    args = ap.parse_args()
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    print(
        f"# {torch.cuda.get_device_name(0)}, {sms} SMs, bf16, page_size {PAGE_SIZE}, head_dim {HEAD_DIM}, "
        f"cuda-graph planner {bool(args.cuda_graph_planner)}; times are medians of bench_gpu_time(enable_cupti=True, use_cuda_graph={bool(args.cuda_graph_planner)}) with a cold L2, us"
    )
    print(
        "| heads (qo/kv) | rows | batch | headroom 0: us (grid, split) | headroom %d: us (grid, split) | change |"
        % args.headroom
    )
    print("|---|---|---|---|---|---|")
    for num_qo_heads, num_kv_heads in ((32, 8), (16, 16)):
        budget = 2 * sms // num_kv_heads
        for rows in (budget + 4, 2 * budget):
            for name, lens in (
                (f"{rows} x 512", [512] * rows),
                (f"{rows - 1} x 512 + 4096", [512] * (rows - 1) + [4096]),
                (f"{rows - 1} x 512 + 16384", [512] * (rows - 1) + [16384]),
                (f"{rows - 1} x 512 + 32768", [512] * (rows - 1) + [32768]),
                (f"{rows} x 4096", [4096] * rows),
            ):
                base = time_run(
                    lens, num_kv_heads, num_qo_heads, 0, args.cuda_graph_planner
                )
                new = time_run(
                    lens,
                    num_kv_heads,
                    num_qo_heads,
                    args.headroom,
                    args.cuda_graph_planner,
                )
                print(
                    f"| {num_qo_heads}/{num_kv_heads} | {rows} | {name} | {base[0]:.1f} ({base[1]}, {int(base[2])}) | "
                    f"{new[0]:.1f} ({new[1]}, {int(new[2])}) | {100 * (new[0] / base[0] - 1):+.1f}% |"
                )


if __name__ == "__main__":
    main()
