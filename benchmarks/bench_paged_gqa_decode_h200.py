# SPDX-License-Identifier: Apache-2.0
"""Compare page-one BF16 GQA on H200 with the default and fixed-split FA2 plans."""

from statistics import median

import torch

import flashinfer
from flashinfer.testing import bench_gpu_time


def main():
    torch.manual_seed(123)
    lengths = [511, 512, 513, 514, 515, 516, 517, 3105] * 8
    ptr = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    pages = torch.randperm(sum(lengths), device="cuda", dtype=torch.int32)
    q = torch.randn(64, 32, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(sum(lengths), 1, 8, 128, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
    workspace = torch.empty(128 << 20, device=q.device, dtype=torch.uint8)
    for backend, split in (("fa2", None), ("fa2", 896), ("auto", None)):
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace, use_tensor_cores=True, backend=backend
        )
        wrapper.plan(
            ptr,
            pages,
            torch.ones_like(ptr[1:]),
            32,
            8,
            128,
            1,
            q_data_type=q.dtype,
            fixed_split_size=split,
        )

        def run():
            return wrapper.run(q, (k, v), out=out, lse=lse, return_lse=True)

        run()
        times = bench_gpu_time(
            run,
            enable_cupti=True,
            use_cuda_graph=True,
            cold_l2_cache=False,
            dry_run_iters=10,
            repeat_iters=50,
        )
        print(f"{backend=} {split=} median {median(times) * 1000:.2f} us")


if __name__ == "__main__":
    main()
