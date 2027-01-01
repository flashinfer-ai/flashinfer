# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import runpy
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


@pytest.fixture(scope="module")
def cpu():
    # Execute the kernel functions with Torch primitives, even on hosts without Triton.
    tl = SimpleNamespace(
        constexpr=int,
        arange=torch.arange,
        static_range=range,
        where=torch.where,
        float32=torch.float32,
        gather=lambda x, i, axis: x.gather(axis, i),
    )
    triton = SimpleNamespace(jit=lambda f: f, language=tl)
    path = (
        Path(__file__).parents[2]
        / "flashinfer/experimental/gdn_dyadic_triton/kernel.py"
    )
    with patch.dict(sys.modules, {"triton": triton, "triton.language": tl}):
        return SimpleNamespace(**runpy.run_path(str(path)))


@pytest.mark.parametrize("factor", [1.0, 1e-9, 1e-12, 0.0])
def test_tree(cpu, factor):
    g = torch.rand(32, generator=torch.Generator().manual_seed(71))
    if factor:
        g *= factor
    else:
        g[[0, 9, 31]] = 0
    expected = torch.eye(32, dtype=torch.double)
    for j in range(32):
        expected[j + 1 :, j] = g[j + 1 :].double().cumprod(0)
    prefix = g.double().cumprod(0)
    decay, prod = cpu._tree(g)
    for actual, ref in ((decay, expected), (prod, prefix)):
        torch.testing.assert_close(actual.double(), ref, rtol=2e-6, atol=1e-44)
        assert not actual[ref == 0].count_nonzero()


def _inputs(n=79):
    torch.manual_seed(71)
    q, k = torch.randn(2, n, 1, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(n, 2, 128, device="cuda", dtype=q.dtype)
    g, b = torch.rand(2, n, 2, device="cuda")
    g = 0.95 + g * 0.05
    g[9, 0] = 0
    g[32:64, 1] = 1e-12
    return q, k, v, g, b


@cuda
@pytest.mark.parametrize("log", [False, True])
def test_prefill(log):
    from flashinfer.gdn_prefill import chunk_gated_delta_rule
    from tests.gdn.reference_delta_rule import delta_rule

    q, k, v, g, b = _inputs()

    def norm(x):
        y = x.float()
        return (
            (y * torch.rsqrt((y * y).sum(-1, keepdim=True) + 1e-6)).bfloat16().float()
        )

    ref, state = delta_rule(
        norm(q).repeat_interleave(2, 1),
        norm(k).repeat_interleave(2, 1),
        v.float(),
        [len(q)],
        alpha=g,
        beta=b,
        scale_factor=128**-0.5,
    )
    out, final = chunk_gated_delta_rule(
        q,
        k,
        v,
        g.log() if log else g,
        b,
        gate_domain="log" if log else "linear",
        cu_seqlens=torch.tensor([0, len(q)], device="cuda"),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        backend="triton_dyadic",
    )
    for x, y in ((out, ref), (final, state.transpose(-1, -2))):
        assert (x.float() - y).norm() < 0.02 * y.norm()


@pytest.fixture
def run():
    from flashinfer.experimental.gdn_dyadic_triton import try_prefill

    return try_prefill


@cuda
@pytest.mark.parametrize("src,dst", [(-1, 1), (2, -1), (2, 1)])
def test_paged_state(run, src, dst):
    args = _inputs()
    pool = torch.randn(6, 2, 128, 128, device="cuda")[::2]
    expected = pool.clone()
    opts = dict(use_qk_l2norm_in_kernel=True)
    ref, state = run(
        *args, initial_state=pool[src : src + 1] if src >= 0 else None, **opts
    )
    if dst >= 0:
        expected[dst].copy_(state[0])
    out, final = run(
        *args,
        initial_state=pool,
        output_state=pool,
        state_indices=torch.tensor([src], device="cuda"),
        output_state_indices=torch.tensor([dst], device="cuda"),
        **opts,
    )
    assert final is pool and torch.equal(out, ref) and torch.equal(pool, expected)


@cuda
def test_ptx(run, monkeypatch):
    from flashinfer.experimental.gdn_dyadic_triton import kernel as kernels

    binaries = []

    def inspect(launch, *args, **kwargs):
        binary = launch(*args, **kwargs)
        binaries.append(binary.asm["ptx"])
        return binary

    for kernel in (kernels._produce, kernels._consume):
        monkeypatch.setattr(kernel, "run", partial(inspect, kernel.run))
    run(*_inputs(), use_qk_l2norm_in_kernel=True)
    assert len(binaries) == 2
    assert all(".f64" not in asm for asm in binaries)
