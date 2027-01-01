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

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import torch

import flashinfer.utils as flashinfer_utils
from flashinfer.utils import (
    _get_cuda_allocator_backend,
    _get_stream_cache_buf,
    _supports_private_mem_pool,
)


def test_get_cuda_allocator_backend_prefers_top_level_then_memory(monkeypatch):
    monkeypatch.setattr(
        torch.cuda, "get_allocator_backend", lambda: "native", raising=False
    )
    monkeypatch.setattr(
        torch.cuda.memory,
        "get_allocator_backend",
        lambda: "cudaMallocAsync",
        raising=False,
    )
    assert _get_cuda_allocator_backend() == "native"

    monkeypatch.setattr(torch.cuda, "get_allocator_backend", None, raising=False)
    assert _get_cuda_allocator_backend() == "cudaMallocAsync"

    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", None, raising=False)
    assert _get_cuda_allocator_backend() is None


def test_supports_private_mem_pool_rules(monkeypatch):
    monkeypatch.setattr(torch.cuda, "MemPool", object, raising=False)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", object, raising=False)

    monkeypatch.setattr(
        torch.cuda, "get_allocator_backend", lambda: "native", raising=False
    )
    assert _supports_private_mem_pool() is True

    for backend in ("cudaMallocAsync", "pluggable", ""):
        monkeypatch.setattr(
            torch.cuda, "get_allocator_backend", lambda b=backend: b, raising=False
        )
        assert _supports_private_mem_pool() is False

    for exc_cls in (AttributeError, RuntimeError):

        def _raise(cls=exc_cls):
            raise cls("allocator query failed")

        monkeypatch.setattr(torch.cuda, "get_allocator_backend", _raise, raising=False)
        assert _supports_private_mem_pool() is False

    monkeypatch.setattr(
        torch.cuda, "get_allocator_backend", lambda: "native", raising=False
    )
    monkeypatch.setattr(torch.cuda, "MemPool", None, raising=False)
    assert _supports_private_mem_pool() is False

    monkeypatch.setattr(torch.cuda, "MemPool", object, raising=False)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", None, raising=False)
    assert _supports_private_mem_pool() is False


def _setup_stream_cache_mocks(monkeypatch, backend: str):
    """Patch stream-cache state and CUDA hooks for CPU-only testing."""
    cache_buf: dict[tuple[str, torch.device, int], torch.Tensor] = {}
    mem_pools: dict[int, Any] = {}
    retired: list[torch.Tensor] = []
    monkeypatch.setattr(flashinfer_utils, "_stream_cache_buf", cache_buf)
    monkeypatch.setattr(flashinfer_utils, "_stream_cache_mem_pools", mem_pools)
    monkeypatch.setattr(flashinfer_utils, "_cache_buf_retired", retired)

    state = SimpleNamespace(
        current_device=0,
        stream_by_device={0: 101, 1: 201},
        capturing_by_device={0: False, 1: False},
        active_device_ctx=None,
        active_pool_ctx=None,
        created_pools=[],
        used_pools=[],
        allocations=[],
    )

    @contextmanager
    def fake_device(idx):
        prev = state.active_device_ctx
        state.active_device_ctx = idx
        try:
            yield
        finally:
            state.active_device_ctx = prev

    class FakeMemPool:
        def __init__(self):
            if backend != "native":
                raise RuntimeError(f"{backend} does not yet support createOrIncrefPool")
            self.created_on = state.active_device_ctx
            state.created_pools.append(self)

    @contextmanager
    def fake_use_mem_pool(pool, device=None):
        if backend != "native":
            raise RuntimeError(f"{backend} does not support use_mem_pool")
        state.used_pools.append((pool, device))
        prev = state.active_pool_ctx
        state.active_pool_ctx = (pool, device)
        try:
            yield
        finally:
            state.active_pool_ctx = prev

    def fake_is_capturing() -> bool:
        dev = (
            state.active_device_ctx
            if state.active_device_ctx is not None
            else state.current_device
        )
        return state.capturing_by_device[dev]

    real_empty, real_zeros = torch.empty, torch.zeros

    def fake_alloc(kind, real_fn):
        def _alloc(num_bytes, *, dtype=torch.uint8, device=None):
            state.allocations.append(
                (kind, num_bytes, dtype, device, state.active_pool_ctx)
            )
            return real_fn(num_bytes, dtype=dtype, device="cpu")

        return _alloc

    monkeypatch.setattr(
        torch.cuda, "get_allocator_backend", lambda: backend, raising=False
    )
    monkeypatch.setattr(
        torch.cuda, "current_device", lambda: state.current_device, raising=False
    )
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", fake_is_capturing, raising=False
    )
    monkeypatch.setattr(
        torch._C,
        "_cuda_getCurrentRawStream",
        lambda idx: state.stream_by_device[idx],
        raising=False,
    )
    monkeypatch.setattr(torch.cuda, "device", fake_device, raising=False)
    monkeypatch.setattr(torch.cuda, "MemPool", FakeMemPool, raising=False)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", fake_use_mem_pool, raising=False)
    monkeypatch.setattr(torch, "empty", fake_alloc("empty", real_empty))
    monkeypatch.setattr(torch, "zeros", fake_alloc("zeros", real_zeros))

    return state, cache_buf, mem_pools, retired


def test_stream_cache_buf_native_uses_per_device_private_mem_pool(monkeypatch):
    state, _, mem_pools, retired = _setup_stream_cache_mocks(monkeypatch, "native")
    dev0, dev1 = torch.device("cuda", 0), torch.device("cuda", 1)

    buf_a = _get_stream_cache_buf("ws", 1024, dev0)
    assert buf_a.size(0) == 1024
    pool0 = mem_pools[0]
    assert pool0.created_on == 0
    assert state.allocations[-1] == ("empty", 1024, torch.uint8, dev0, (pool0, 0))

    # Cache hit does not allocate or create another pool.
    assert _get_stream_cache_buf("ws", 512, dev0) is buf_a
    assert len(state.allocations) == 1
    assert len(state.created_pools) == 1

    # Different stream gets its own buffer from the same per-device pool.
    state.stream_by_device[0] = 102
    buf_b = _get_stream_cache_buf("ws", 1024, dev0, zero_init=True)
    assert buf_b is not buf_a
    assert torch.all(buf_b == 0)
    assert len(state.created_pools) == 1
    assert state.allocations[-1] == ("zeros", 1024, torch.uint8, dev0, (pool0, 0))

    # Growth retires the old buffer and stays in the same pool.
    buf_b_grown = _get_stream_cache_buf("ws", 2048, dev0)
    assert buf_b_grown.size(0) == 2048
    assert retired == [buf_b]
    assert state.allocations[-1] == ("empty", 2048, torch.uint8, dev0, (pool0, 0))

    # Second device gets its own MemPool created under cuda.device(1).
    buf_dev1 = _get_stream_cache_buf("ws", 512, dev1)
    assert buf_dev1.size(0) == 512
    pool1 = mem_pools[1]
    assert pool1 is not pool0 and pool1.created_on == 1
    assert state.allocations[-1] == ("empty", 512, torch.uint8, dev1, (pool1, 1))


def test_stream_cache_buf_cuda_malloc_async_skips_mem_pool(monkeypatch):
    state, _, mem_pools, retired = _setup_stream_cache_mocks(
        monkeypatch, "cudaMallocAsync"
    )
    dev0 = torch.device("cuda", 0)

    buf_a = _get_stream_cache_buf("mm_bf16_workspace", 1024, dev0)
    assert buf_a.size(0) == 1024
    assert mem_pools == {}
    assert state.created_pools == [] and state.used_pools == []
    assert state.allocations[-1] == ("empty", 1024, torch.uint8, dev0, None)

    assert _get_stream_cache_buf("mm_bf16_workspace", 1024, dev0) is buf_a
    assert len(state.allocations) == 1

    state.stream_by_device[0] = 102
    buf_b = _get_stream_cache_buf("mm_bf16_workspace", 256, dev0, zero_init=True)
    assert buf_b is not buf_a and buf_b.size(0) == 256 and torch.all(buf_b == 0)
    assert state.allocations[-1] == ("zeros", 256, torch.uint8, dev0, None)

    buf_b_grown = _get_stream_cache_buf("mm_bf16_workspace", 4096, dev0)
    assert buf_b_grown.size(0) == 4096
    assert retired == [buf_b]
    assert mem_pools == {} and state.created_pools == [] and state.used_pools == []


def test_stream_cache_buf_cuda_malloc_async_capture_not_cached(monkeypatch):
    state, cache_buf, mem_pools, retired = _setup_stream_cache_mocks(
        monkeypatch, "cudaMallocAsync"
    )
    dev0, dev1 = torch.device("cuda", 0), torch.device("cuda", 1)

    # Cold miss during capture returns a graph-local buffer without caching it.
    state.capturing_by_device[0] = True
    cap_buf = _get_stream_cache_buf("cold_ws", 1024, dev0, zero_init=True)
    assert cap_buf.size(0) == 1024 and torch.all(cap_buf == 0)
    assert cache_buf == {}
    assert retired == []
    assert mem_pools == {}

    # Eager call on the same stream after capture allocates and caches normally.
    state.capturing_by_device[0] = False
    eager_buf = _get_stream_cache_buf("cold_ws", 1024, dev0)
    assert eager_buf is not cap_buf
    assert cache_buf[("cold_ws", dev0, 101)] is eager_buf
    assert _get_stream_cache_buf("cold_ws", 512, dev0) is eager_buf

    # Growth during capture does not retire or overwrite the pre-capture buffer.
    state.capturing_by_device[0] = True
    cap_grown = _get_stream_cache_buf("cold_ws", 4096, dev0)
    assert cap_grown.size(0) == 4096 and cap_grown is not eager_buf
    assert cache_buf[("cold_ws", dev0, 101)] is eager_buf
    assert retired == []

    # Cross-device capture check probes target device (cuda:1), not ambient cuda:0.
    state.capturing_by_device[0] = False
    state.capturing_by_device[1] = True
    cap_dev1 = _get_stream_cache_buf("cold_ws", 512, dev1)
    assert cap_dev1.size(0) == 512
    assert ("cold_ws", dev1, 201) not in cache_buf
    assert mem_pools == {}
