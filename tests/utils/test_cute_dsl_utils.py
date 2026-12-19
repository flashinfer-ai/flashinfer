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

import pytest
import torch

from flashinfer.cute_dsl.availability import is_cute_dsl_available

if not torch.cuda.is_available():
    pytest.skip("requires CUDA", allow_module_level=True)
if not is_cute_dsl_available():
    pytest.skip("requires CuTe DSL", allow_module_level=True)

import cuda.bindings.driver as cuda

from flashinfer.cute_dsl import utils as cute_dsl_utils
from flashinfer.cute_dsl.utils import current_cuda_stream


def test_current_cuda_stream_does_not_redecorate(monkeypatch):
    """Imported current_cuda_stream references must hit the cached wrapper."""
    orig_disable = torch._dynamo.disable
    calls = 0

    def spy_disable(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_disable(*args, **kwargs)

    monkeypatch.setattr(torch._dynamo, "disable", spy_disable)
    monkeypatch.setattr(cute_dsl_utils, "_current_cuda_stream_disabled", None)

    for _ in range(10):
        stream = current_cuda_stream()
        assert int(stream) == torch.cuda.current_stream().cuda_stream
    assert calls == 1


def test_current_cuda_stream_matches_torch_stream():
    """current_cuda_stream tracks default and scoped torch.cuda.Stream contexts."""
    default_stream = current_cuda_stream()
    assert isinstance(default_stream, cuda.CUstream)
    assert int(default_stream) == torch.cuda.current_stream().cuda_stream

    custom_stream = torch.cuda.Stream()
    with torch.cuda.stream(custom_stream):
        active_stream = current_cuda_stream()
        assert isinstance(active_stream, cuda.CUstream)
        assert int(active_stream) == custom_stream.cuda_stream

    assert int(current_cuda_stream()) == torch.cuda.current_stream().cuda_stream


@pytest.mark.parametrize("preinitialized", [False, True])
def test_current_cuda_stream_under_torch_compile(monkeypatch, preinitialized):
    """current_cuda_stream works inside @torch.compile without Dynamo errors."""
    monkeypatch.setattr(cute_dsl_utils, "_current_cuda_stream_disabled", None)
    if preinitialized:
        current_cuda_stream()

    @torch.compile
    def fn(x):
        stream_ptr = int(current_cuda_stream())
        return x + 1, stream_ptr

    custom_stream = torch.cuda.Stream()
    with torch.cuda.stream(custom_stream):
        x = torch.ones(4, device="cuda")
        y, stream_ptr = fn(x)
        assert stream_ptr == custom_stream.cuda_stream
        torch.testing.assert_close(y, x + 1)
