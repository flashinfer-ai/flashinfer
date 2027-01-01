"""
Copyright (c) 2023 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import statistics

import torch

import flashinfer
from flashinfer.testing import bench_gpu_time


def time_us(fn):
    fn()  # Exclude JIT compilation from the timed region.
    times = bench_gpu_time(
        fn, dry_run_iters=10, repeat_iters=50, enable_cupti=True, cold_l2_cache=True
    )
    return 1000 * statistics.median(times)


def bench_decode(workspace, batch, splits, dtype):
    heads, kv_heads, dim, page_size = 32, 8, 128, 16
    split_pages = 8
    pages = splits * split_pages
    indptr = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * pages
    indices = torch.arange(batch * pages, device="cuda", dtype=torch.int32)
    last = torch.full((batch,), page_size, device="cuda", dtype=torch.int32)
    q = torch.randn(batch, heads, dim, dtype=dtype, device="cuda")
    kv = torch.randn(
        batch * pages, 2, page_size, kv_heads, dim, dtype=dtype, device="cuda"
    )
    out = torch.empty_like(q)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, "NHD", use_tensor_cores=True, backend="fa2"
    )
    wrapper.plan(
        indptr,
        indices,
        last,
        heads,
        kv_heads,
        dim,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
        fixed_split_size=split_pages,
    )
    return time_us(lambda: wrapper.run(q, kv, out=out))


if __name__ == "__main__":
    torch.manual_seed(71)
    print(torch.cuda.get_device_name(), torch.__version__)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    print("dtype batch splits decode_us")
    for dtype in (torch.float16, torch.bfloat16):
        for batch in (8, 32, 64):
            for splits in (2, 3, 4, 5):
                us = bench_decode(workspace, batch, splits, dtype)
                print(dtype, batch, splits, f"{us:.3f}")
