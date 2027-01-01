# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Calls of the fused RMSNorm + FP4 quantization APIs (``rmsnorm_fp4quant`` and
``add_rmsnorm_fp4quant``) without ``global_scale``: they reuse one cached 1.0
tensor per device instead of creating one, so they launch no fill kernel ahead
of the PDL kernel. A graph captured after a warmup reads the cached tensor. A
tensor first created during CUDA graph capture is only initialized on replay,
so it is not cached.
"""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from flashinfer.cute_dsl.availability import (
    is_cute_dsl_arch_supported,
    is_cute_dsl_available,
)


def _fp4_norms_supported():
    if not torch.cuda.is_available() or not is_cute_dsl_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major >= 10 and is_cute_dsl_arch_supported(major, minor)


pytestmark = pytest.mark.skipif(
    not _fp4_norms_supported(),
    reason="FP4 norms need SM100+ and a CuTe DSL that targets this GPU",
)

# fmt -> block_size
_FORMATS = {"nvfp4": 16, "mxfp4": 32}


class _AtenOps(TorchDispatchMode):
    """Records the ATen ops that run while it is active."""

    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(str(func))
        return func(*args, **(kwargs or {}))


def _ops_of(fn):
    ops = _AtenOps()
    with ops:
        out = fn()
    torch.cuda.synchronize()
    return ops.names, out


def _inputs(m=16, h=1024, dtype=torch.bfloat16):
    gen = torch.Generator(device="cuda").manual_seed(4321 + 7 * m + h)
    x = torch.randn(m, h, generator=gen, device="cuda").to(dtype)
    r = torch.randn(m, h, generator=gen, device="cuda").to(dtype)
    w = (torch.rand(h, generator=gen, device="cuda") + 0.5).to(dtype)
    return x, r, w


def _call(api, fmt, x, r, w, **kwargs):
    """``add_rmsnorm_fp4quant`` updates ``r`` in place: pass a fresh copy."""
    from flashinfer.cute_dsl import add_rmsnorm_fp4quant, rmsnorm_fp4quant

    if api == "rms":
        return rmsnorm_fp4quant(x, w, block_size=_FORMATS[fmt], **kwargs)
    return add_rmsnorm_fp4quant(x, r, w, block_size=_FORMATS[fmt], **kwargs)


def _bits(t):
    return t.contiguous().view(torch.uint8)


@pytest.mark.parametrize("fmt", list(_FORMATS))
@pytest.mark.parametrize("api", ["rms", "add"])
def test_default_global_scale_launches_no_fill(api, fmt):
    """After the first call, a call without global_scale runs the same ATen ops
    as a call with an explicit 1.0 tensor (so it fills no new scale) and gives
    the same result."""
    x, r, w = _inputs()
    one = torch.ones(1, dtype=torch.float32, device="cuda")
    _call(api, fmt, x, r.clone(), w)  # compiles; caches the default scale
    r_explicit, r_default = r.clone(), r.clone()
    explicit_ops, (y_ref, s_ref) = _ops_of(
        lambda: _call(api, fmt, x, r_explicit, w, global_scale=one)
    )
    default_ops, (y, s) = _ops_of(lambda: _call(api, fmt, x, r_default, w))
    assert explicit_ops, "no ATen ops were recorded"
    assert default_ops == explicit_ops, (
        f"without global_scale: {default_ops}; with it: {explicit_ops}"
    )
    assert torch.equal(_bits(y), _bits(y_ref))
    assert torch.equal(_bits(s), _bits(s_ref))


@pytest.mark.parametrize("fmt", list(_FORMATS))
@pytest.mark.parametrize("api", ["rms", "add"])
def test_default_global_scale_in_graph_after_warmup(api, fmt):
    """After an eager warmup, a graph captured without global_scale reads the
    cached scale, and its replay gives the explicit-scale outputs. For NVFP4,
    a replay after the cached tensor is set to 2.0 gives the outputs of an
    explicit 2.0, so the graph reads that tensor, not one made during capture.
    The MXFP4 outputs do not depend on the global scale."""
    from flashinfer.cute_dsl import fp4_common

    m, h = 16, 1024
    x, r, w = _inputs(m, h)
    block = _FORMATS[fmt]
    scale_dtype = torch.float8_e4m3fn if fmt == "nvfp4" else torch.uint8
    one = torch.ones(1, dtype=torch.float32, device="cuda")
    two = torch.full((1,), 2.0, dtype=torch.float32, device="cuda")
    y_ref, s_ref = _call(api, fmt, x, r.clone(), w, global_scale=one)
    y_two, s_two = _call(api, fmt, x, r.clone(), w, global_scale=two)
    _call(api, fmt, x, r.clone(), w)  # caches the default scale
    cached = fp4_common._unit_global_scales[x.device]

    y = torch.empty((m, h // 2), dtype=torch.uint8, device="cuda")
    s = torch.empty((m, h // block), dtype=torch.uint8, device="cuda")
    outputs = {
        "y_fp4": y.view(torch.float4_e2m1fn_x2),
        "block_scale": s.view(scale_dtype),
    }
    r_graph = r.clone()
    graph = torch.cuda.CUDAGraph()

    def replay():
        # add_rmsnorm_fp4quant updates the residual in place.
        r_graph.copy_(r)
        # Caller buffers filled with 0xFF, so a replay that writes nothing fails.
        y.fill_(0xFF)
        s.fill_(0xFF)
        graph.replay()
        torch.cuda.synchronize()

    try:
        with torch.cuda.graph(graph):
            _call(api, fmt, x, r_graph, w, **outputs)
        assert fp4_common._unit_global_scales[x.device] is cached
        replay()
        assert torch.equal(y, _bits(y_ref))
        assert torch.equal(s, _bits(s_ref))
        if fmt == "nvfp4":
            # The check below means something only if 2.0 changes the outputs.
            assert not (
                torch.equal(_bits(y_two), _bits(y_ref))
                and torch.equal(_bits(s_two), _bits(s_ref))
            )
            cached.fill_(2.0)
            replay()
            assert torch.equal(y, _bits(y_two))
            assert torch.equal(s, _bits(s_two))
    finally:
        cached.fill_(1.0)
        # Destroy the graph here, not inside a later capture.
        graph.reset()


@pytest.mark.parametrize("fmt", list(_FORMATS))
@pytest.mark.parametrize("api", ["rms", "add"])
def test_default_global_scale_first_used_in_graph_capture(api, fmt, monkeypatch):
    """A first call during capture gets a tensor that is only set to 1.0 on
    replay: it must not be cached for eager calls or other graphs."""
    from flashinfer.cute_dsl import fp4_common

    x, r, w = _inputs()
    one = torch.ones(1, dtype=torch.float32, device="cuda")
    # Also compiles the kernel outside the capture.
    y_ref, s_ref = _call(api, fmt, x, r.clone(), w, global_scale=one)
    torch.cuda.synchronize()
    monkeypatch.setattr(fp4_common, "_unit_global_scales", {})

    r_graph = r.clone()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            y_graph, s_graph = _call(api, fmt, x, r_graph, w)
        assert fp4_common._unit_global_scales == {}

        # Before the first replay, the captured scale is not yet 1.0. An eager
        # call must get its own initialized scale, and cache that one.
        y, s = _call(api, fmt, x, r.clone(), w)
        torch.cuda.synchronize()
        assert torch.equal(_bits(y), _bits(y_ref))
        assert torch.equal(_bits(s), _bits(s_ref))
        assert list(fp4_common._unit_global_scales) == [x.device]

        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(y_graph), _bits(y_ref))
        assert torch.equal(_bits(s_graph), _bits(s_ref))
    finally:
        # Destroy the graph here, not inside a later capture.
        graph.reset()
