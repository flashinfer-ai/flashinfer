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
"""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

import flashinfer.utils as flashinfer_utils
from flashinfer.utils import (
    _get_stream_cache_buf,
    _supports_private_mem_pool,
    get_compute_capability,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_with_cuda_malloc_async(code: str) -> None:
    env = os.environ.copy()
    env.pop("PYTORCH_ALLOC_CONF", None)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"subprocess failed with exit code {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_stream_cache_buf_native_uses_private_mem_pool():
    if not _supports_private_mem_pool():
        pytest.skip("requires native CUDA allocator with MemPool support")

    device = torch.device("cuda", torch.cuda.current_device())
    name = "_test_stream_cache_buf_native_pool"
    stream_a = torch.cuda.Stream(device=device)
    stream_b = torch.cuda.Stream(device=device)
    keys = []
    try:
        with torch.cuda.stream(stream_a):
            buf_a = _get_stream_cache_buf(name, 4096, device)
            keys.append((name, device, stream_a.cuda_stream))
        with torch.cuda.stream(stream_b):
            buf_b = _get_stream_cache_buf(name, 4096, device, zero_init=True)
            keys.append((name, device, stream_b.cuda_stream))
        torch.cuda.synchronize(device)
        assert buf_a is not buf_b
        assert buf_a.device == device
        assert buf_b.device == device
        assert torch.all(buf_b == 0)
        assert device.index in flashinfer_utils._stream_cache_mem_pools
        assert isinstance(
            flashinfer_utils._stream_cache_mem_pools[device.index], torch.cuda.MemPool
        )
    finally:
        for key in keys:
            flashinfer_utils._stream_cache_buf.pop(key, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_stream_cache_buf_cuda_malloc_async_subprocess():
    code = """
import torch
import flashinfer.utils as fi_utils

assert torch.cuda.is_available()
assert fi_utils._get_cuda_allocator_backend() == "cudaMallocAsync"
assert fi_utils._supports_private_mem_pool() is False

device = torch.device("cuda", torch.cuda.current_device())
stream_a = torch.cuda.Stream(device=device)
stream_b = torch.cuda.Stream(device=device)

with torch.cuda.stream(stream_a):
    buf_a = fi_utils._get_stream_cache_buf("async_ws", 4096, device)
    assert fi_utils._get_stream_cache_buf("async_ws", 2048, device) is buf_a
    buf_a_grown = fi_utils._get_stream_cache_buf("async_ws", 8192, device)
    assert buf_a_grown.size(0) == 8192

with torch.cuda.stream(stream_b):
    buf_b = fi_utils._get_stream_cache_buf("async_ws", 4096, device, zero_init=True)
    assert buf_b is not buf_a_grown
    assert torch.all(buf_b == 0)

torch.cuda.synchronize(device)
assert fi_utils._stream_cache_mem_pools == {}
"""
    _run_with_cuda_malloc_async(code)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_stream_cache_buf_cuda_malloc_async_graph_capture_subprocess():
    code = """
import torch
import flashinfer.utils as fi_utils

assert torch.cuda.is_available()
assert fi_utils._get_cuda_allocator_backend() == "cudaMallocAsync"
assert fi_utils._supports_private_mem_pool() is False

device = torch.device("cuda", torch.cuda.current_device())
stream = torch.cuda.Stream(device=device)
out_cold = torch.empty(16, dtype=torch.uint8, device=device)

# Warm up elementwise kernels on the capture stream before graph capture.
with torch.cuda.stream(stream):
    warm = torch.zeros(16, dtype=torch.uint8, device=device)
    warm.fill_(1)
    out_cold.copy_(warm)
del warm
torch.cuda.synchronize(device)


def _run_cold():
    buf = fi_utils._get_stream_cache_buf("async_cap_cold", 4096, device, zero_init=True)
    buf.fill_(7)
    out_cold.copy_(buf[:16])


# Cold miss during CUDA graph capture must not cache a graph-owned allocation.
graph_cold = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph_cold, stream=stream):
    _run_cold()

assert ("async_cap_cold", device, stream.cuda_stream) not in fi_utils._stream_cache_buf
graph_cold.replay()
torch.cuda.synchronize(device)
assert torch.all(out_cold == 7)
graph_cold.reset()
torch.cuda.synchronize(device)

# Eager reuse on the same stream after graph.reset() must get a live eager buffer.
with torch.cuda.stream(stream):
    eager_buf = fi_utils._get_stream_cache_buf("async_cap_cold", 4096, device)
    eager_buf.fill_(3)
    assert fi_utils._get_stream_cache_buf("async_cap_cold", 2048, device) is eager_buf
torch.cuda.synchronize(device)
assert torch.all(eager_buf == 3)

# Growth miss during capture must preserve the pre-capture eager buffer unretired.
with torch.cuda.stream(stream):
    small = fi_utils._get_stream_cache_buf("async_cap_grow", 1024, device)
    small.fill_(1)
torch.cuda.synchronize(device)

out_grow = torch.empty(16, dtype=torch.uint8, device=device)


def _run_grow():
    big = fi_utils._get_stream_cache_buf("async_cap_grow", 8192, device)
    big.fill_(9)
    out_grow.copy_(big[:16])


graph_grow = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph_grow, stream=stream):
    _run_grow()

assert fi_utils._stream_cache_buf[("async_cap_grow", device, stream.cuda_stream)] is small
assert small not in fi_utils._cache_buf_retired
graph_grow.replay()
torch.cuda.synchronize(device)
assert torch.all(out_grow == 9)
graph_grow.reset()
torch.cuda.synchronize(device)

with torch.cuda.stream(stream):
    assert fi_utils._get_stream_cache_buf("async_cap_grow", 1024, device) is small
assert torch.all(small == 1)
assert fi_utils._stream_cache_mem_pools == {}
"""
    _run_with_cuda_malloc_async(code)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mm_bf16_cuda_malloc_async_subprocess():
    from flashinfer import mm_bf16

    major, minor = get_compute_capability(torch.device("cuda"))
    cc_num = major * 10 + minor
    if not mm_bf16.is_backend_supported("cublaslt", cc_num):
        pytest.skip(f"mm_bf16 cublaslt backend not supported on sm{cc_num}")

    code = """
import torch
import torch.nn.functional as F
from flashinfer import mm_bf16
import flashinfer.utils as fi_utils

assert fi_utils._get_cuda_allocator_backend() == "cudaMallocAsync"
assert fi_utils._supports_private_mem_pool() is False

torch.manual_seed(0)
a = torch.randn((16, 64), device="cuda", dtype=torch.bfloat16)
w = torch.randn((64, 64), device="cuda", dtype=torch.bfloat16)
out = mm_bf16(a, w.T, backend="cublaslt")
ref = torch.mm(a, w.T)
torch.cuda.synchronize()
assert F.cosine_similarity(ref.reshape(-1).float(), out.reshape(-1).float(), dim=0) > 0.99
assert fi_utils._stream_cache_mem_pools == {}
"""
    _run_with_cuda_malloc_async(code)
