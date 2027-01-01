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

import contextlib

import pytest
import torch

import flashinfer.utils as flashinfer_utils

pytestmark = pytest.mark.cpu_only

# A CPU device with an explicit index, so the helper never asks CUDA for one.
_DEVICE = torch.device("cpu", 0)


@pytest.fixture
def stream_cache(monkeypatch):
    """Fresh caches and a fake raw stream; records pool use without touching CUDA."""
    monkeypatch.setattr(flashinfer_utils, "_stream_cache_buf", {})
    monkeypatch.setattr(flashinfer_utils, "_stream_cache_mem_pools", {})
    monkeypatch.setattr(
        torch._C, "_cuda_getCurrentRawStream", lambda index: 7, raising=False
    )
    events = []

    class FakeMemPool:
        def __init__(self):
            events.append("MemPool")

    @contextlib.contextmanager
    def fake_use_mem_pool(pool, device=None):
        events.append(("use_mem_pool", device))
        yield

    monkeypatch.setattr(torch.cuda, "MemPool", FakeMemPool)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", fake_use_mem_pool)
    monkeypatch.setattr(torch.cuda, "device", lambda index: contextlib.nullcontext())
    return events


def _set_backend(monkeypatch, backend):
    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: backend)


@pytest.mark.parametrize(
    ("backend", "supported"), [("native", True), ("cudaMallocAsync", False)]
)
def test_supports_private_mem_pool(monkeypatch, backend, supported):
    _set_backend(monkeypatch, backend)
    assert flashinfer_utils._supports_private_mem_pool() is supported


def test_stream_cache_buf_uses_private_pool_on_native(monkeypatch, stream_cache):
    _set_backend(monkeypatch, "native")
    buf = flashinfer_utils._get_stream_cache_buf("ws", 64, _DEVICE)
    assert buf.numel() == 64
    assert stream_cache == ["MemPool", ("use_mem_pool", 0)]
    assert list(flashinfer_utils._stream_cache_mem_pools) == [0]
    # Growing the buffer reuses the device's pool.
    flashinfer_utils._get_stream_cache_buf("ws", 128, _DEVICE)
    assert stream_cache.count("MemPool") == 1


def test_stream_cache_buf_skips_pool_on_cuda_malloc_async(monkeypatch, stream_cache):
    """cudaMallocAsync's MemPool() raises, so the buffer is allocated directly."""
    _set_backend(monkeypatch, "cudaMallocAsync")

    def no_pool(*args, **kwargs):
        raise AssertionError("MemPool must not be used under cudaMallocAsync")

    monkeypatch.setattr(torch.cuda, "MemPool", no_pool)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", no_pool)
    buf = flashinfer_utils._get_stream_cache_buf("ws", 64, _DEVICE, zero_init=True)
    assert buf.numel() == 64 and not buf.any()
    assert flashinfer_utils._stream_cache_mem_pools == {}
    # The buffer is cached per stream and grows like on the native backend.
    assert flashinfer_utils._get_stream_cache_buf("ws", 32, _DEVICE) is buf
    assert flashinfer_utils._get_stream_cache_buf("ws", 128, _DEVICE).numel() == 128
