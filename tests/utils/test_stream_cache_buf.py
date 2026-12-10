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
import subprocess
import sys
from pathlib import Path

import pytest
import torch

# The allocator backend is fixed at CUDA init, so the check runs in a child
# process that starts with backend:cudaMallocAsync.
_CUDA_MALLOC_ASYNC_CHILD = r"""
import gc

import torch
from flashinfer.utils import _get_stream_cache_buf, _stream_cache_mem_pools

assert torch.cuda.memory.get_allocator_backend() == "cudaMallocAsync"
device = torch.device("cuda", torch.cuda.current_device())

# Eager: the first call used to raise from torch.cuda.MemPool().
buf = _get_stream_cache_buf("eager_ws", 1 << 20, device, zero_init=True)
assert buf.numel() == 1 << 20 and not buf.any().item()
assert _get_stream_cache_buf("eager_ws", 1 << 10, device) is buf
grown = _get_stream_cache_buf("eager_ws", 1 << 21, device)
assert grown.numel() == 1 << 21

# First allocation of a key inside CUDA graph capture, as on a capture stream.
x = torch.arange(1 << 16, device=device, dtype=torch.float32)
out = torch.empty_like(x)
graph = torch.cuda.CUDAGraph()
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    with torch.cuda.graph(graph, stream=stream):
        ws = _get_stream_cache_buf("graph_ws", x.numel() * 4, device)
        scratch = ws.view(torch.float32)[: x.numel()]
        torch.mul(x, 2, out=scratch)
        torch.add(scratch, 1, out=out)
torch.cuda.current_stream().wait_stream(stream)
for value in (1.0, 3.0):
    x.fill_(value)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.all(out == 2 * value + 1).item(), out
# The cached buffer stays usable eagerly after replay.
with torch.cuda.stream(stream):
    again = _get_stream_cache_buf("graph_ws", x.numel() * 4, device)
    assert again is ws
    again.zero_()
torch.cuda.synchronize()
assert not again.any().item()

# The buffer outlives the graph that first allocated it.
del graph, scratch
gc.collect()
torch.cuda.synchronize()
torch.cuda.empty_cache()
sentinels = [torch.full((1 << 20,), 7, device=device, dtype=torch.int32) for _ in range(8)]
with torch.cuda.stream(stream):
    after = _get_stream_cache_buf("graph_ws", x.numel() * 4, device)
    assert after is ws
    after.fill_(0xAB)
torch.cuda.synchronize()
assert all(bool((s == 7).all()) for s in sentinels)
assert bool((after == 0xAB).all())
assert _stream_cache_mem_pools == {}
print("ok")
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_stream_cache_buf_under_cuda_malloc_async():
    """``_get_stream_cache_buf`` works on the cudaMallocAsync allocator (#10623)."""
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    # Overwrite rather than append: other allocator options may not combine
    # with this backend.
    env["PYTORCH_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"
    result = subprocess.run(
        [sys.executable, "-c", _CUDA_MALLOC_ASYNC_CHILD],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().endswith("ok")
