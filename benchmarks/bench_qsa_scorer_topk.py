# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Compare fused QSA selection with FP32 PyTorch paged scoring and torch.topk."""

from statistics import median

import torch

from flashinfer import qsa_fused_scorer_topk
from flashinfer.testing import bench_gpu_time


def bench(rows, length, group, dim, page_size, top_k, dtype):
    device = "cuda"
    n_pages = length // page_size
    q = torch.randn(rows, group, dim, device=device, dtype=dtype)
    k = torch.randn(rows * n_pages, page_size, 1, dim, device=device, dtype=dtype)
    pages = torch.randperm(len(k), device=device, dtype=torch.int32)
    ptr = torch.arange(rows + 1, device=device, dtype=torch.int32) * n_pages
    lengths = torch.full((rows,), length, device=device, dtype=torch.int32)

    def fused():
        return qsa_fused_scorer_topk(
            q, k, pages, ptr, lengths, top_k, validate_metadata=False
        )

    def scores():
        keys = k.index_select(0, pages).view(rows, length, dim)
        return torch.bmm(q.float(), keys.float().transpose(1, 2)).amax(1)

    def unfused():
        return scores().topk(top_k, dim=1).indices.int()

    # torch.topk need not choose the lower token ID on ties. Compare the
    # selected scores before timing and check exact identities in unit tests.
    reference = scores()
    torch.testing.assert_close(
        reference.gather(1, fused().long()),
        reference.gather(1, unfused().long()),
        atol=5e-5,
        rtol=1e-5,
    )

    def time_us(fn):
        times = bench_gpu_time(
            fn,
            enable_cupti=True,
            use_cuda_graph=True,
            cold_l2_cache=True,
            dry_run_iters=10,
            repeat_iters=50,
        )
        return median(times) * 1000

    baseline, actual = time_us(unfused), time_us(fused)
    print(
        f"{dtype} {rows=} {length=} {group=} {dim=} {page_size=} {top_k=} "
        f"torch={baseline:.2f}us fused={actual:.2f}us speedup={baseline / actual:.2f}x",
        flush=True,
    )


if __name__ == "__main__":
    torch.manual_seed(8086)
    torch.set_float32_matmul_precision("highest")
    print(
        torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, flush=True
    )
    for dtype in (torch.float16, torch.bfloat16):
        for config in (
            (16, 512, 1, 64, 16, 16),
            (128, 2048, 4, 128, 64, 64),
            (128, 8192, 8, 128, 64, 512),
        ):
            bench(*config, dtype)
