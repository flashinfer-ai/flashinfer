"""
Copyright (c) 2024 by FlashInfer team.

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
from torch._subclasses.fake_tensor import FakeTensorMode

import flashinfer


@pytest.mark.parametrize("shape", [(0, 6144), (2, 0), (2, 3, 256), (14,)])
def test_situ_and_mul_offset_views(shape):
    size = torch.Size(shape).numel()
    x = torch.randn(size + 1, device="cuda", dtype=torch.float16)[1:].view(shape)
    storage = torch.full((size // 2 + 2,), 42, device=x.device, dtype=x.dtype)
    out = storage[1:-1].view(*shape[:-1], shape[-1] // 2)
    result = flashinfer.situ_and_mul(x, out, False)
    gate, up = x.float().chunk(2, -1)
    assert result is out
    torch.testing.assert_close(out, (gate.tanh() * gate.sigmoid() * up).half())
    assert storage[0] == storage[-1] == 42


def test_situ_and_mul_replay():
    x = torch.randn(32, 6144, device="cuda", dtype=torch.bfloat16)
    out = flashinfer.situ_and_mul(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashinfer.situ_and_mul(x, out=out)
    x.normal_()
    graph.replay()
    gate, up = x.float().chunk(2, -1)
    torch.testing.assert_close(out, (gate.tanh() * gate.sigmoid() * up).bfloat16())


def test_situ_and_mul_invalid():
    x = torch.randn(4, 16, device="cuda", dtype=torch.float16)
    for invalid in (x[:, ::2], x.float(), x[:1, :-1], x.cpu()):
        with pytest.raises(ValueError):
            flashinfer.situ_and_mul(invalid)
    for kwargs in (
        dict(beta=0),
        dict(linear_beta=-1),
        dict(out=x),
        dict(out=x[:, ::2]),
    ):
        with pytest.raises(ValueError):
            flashinfer.situ_and_mul(x, **kwargs)
    with pytest.raises(RuntimeError, match="must not overlap"):
        flashinfer.situ_and_mul(x, out=x.view(-1)[:32].view(4, 8))


@pytest.mark.parametrize("key", ["beta", "linear_beta"])
@pytest.mark.parametrize("scale", [2.0**-127, 2.0**127, float("inf"), float("nan")])
def test_situ_invalid_scales(key, scale):
    x = torch.randn(1, 16, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="scales"):
        flashinfer.situ_and_mul(x, **{key: scale})


def test_situ_keyword_only_scales():
    x = torch.randn(1, 16, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(TypeError):
        flashinfer.situ_and_mul(x, None, False, 4.0, 25.0)


@pytest.mark.parametrize(
    "shape,limit",
    [
        ((1, 2**32), "half-width"),
        ((2**31, 2), "row count"),
        ((2**32 + 1, 2), "row count"),
        ((2**16, 2**15, 2), "row count"),
    ],
)
def test_situ_launch_limits(shape, limit):
    # Exercise the public API without allocating the oversized inputs on the GPU.
    with FakeTensorMode():
        x = torch.empty(shape, dtype=torch.float16, device="cuda")
        with pytest.raises(ValueError, match=limit):
            flashinfer.situ_and_mul(x)
