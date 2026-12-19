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

import flashinfer
from flashinfer.utils import get_compute_capability, has_flashinfer_jit_cache
from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)


@pytest.fixture(
    autouse=not has_flashinfer_jit_cache(),
    scope="module",
)
def warmup_jit():
    flashinfer.jit.build_jit_specs(
        [
            flashinfer.activation.gen_act_and_mul_module("silu"),
            flashinfer.activation.gen_act_and_mul_module("gelu"),
            flashinfer.activation.gen_act_and_mul_module("gelu_tanh"),
        ],
        verbose=False,
    )
    yield


# Only batch_size * seq_len reaches the kernel; against 2 * num_sms rows it picks
# the split or the one-block-per-row launch. dim picks the vector width (8, 4, 2,
# 1 for 855) and the block size.
_ACT_AND_MUL_GRID = {
    "dim": [128, 256, 512, 855, 1710, 2048, 3420, 4096, 11008, 16384],
    "batch_size": [1, 2, 4, 8, 16],
    "seq_len": [1, 2, 4, 8, 16, 32, 64, 128, 512],
    "enable_pdl": [True, False],
}


def _act_and_mul_regular(axes):
    # 128 rows at dim 1710 / 3420 take the unrolled split kernel at vector width
    # 2 / 4; pairwise misses those with PDL off.
    cases = list(pairwise_product_cases(axes))
    for case in ((1710, 1, 128, False), (3420, 1, 128, False)):
        if case not in cases:
            cases.append(case)
    return cases


@parametrize_product(_ACT_AND_MUL_GRID, regular=_act_and_mul_regular)
def test_fused_silu_mul(dim, batch_size, seq_len, enable_pdl):
    x = torch.randn(batch_size, seq_len, 2 * dim).to(0).to(torch.float16)
    major, _ = get_compute_capability(x.device)
    if major < 9 and enable_pdl:
        pytest.skip("PDL is only available for Hopper and later GPUs")
    y_ref = x[..., dim:] * torch.nn.functional.silu(x[..., :dim])
    y = flashinfer.activation.silu_and_mul(x, enable_pdl=enable_pdl)
    torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


@parametrize_product(_ACT_AND_MUL_GRID, regular=_act_and_mul_regular)
def test_fused_gelu_tanh_mul(dim, batch_size, seq_len, enable_pdl):
    x = torch.randn(batch_size, seq_len, 2 * dim).to(0).to(torch.float16)
    major, _ = get_compute_capability(x.device)
    if major < 9 and enable_pdl:
        pytest.skip("PDL is only available for Hopper and later GPUs")
    y_ref = x[..., dim:] * torch.nn.functional.gelu(x[..., :dim], approximate="tanh")
    y = flashinfer.activation.gelu_tanh_and_mul(x, enable_pdl=enable_pdl)
    torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


@parametrize_product(_ACT_AND_MUL_GRID, regular=_act_and_mul_regular)
def test_fused_gelu_mul(dim, batch_size, seq_len, enable_pdl):
    x = torch.randn(batch_size, seq_len, 2 * dim).to(0).to(torch.float16)
    major, _ = get_compute_capability(x.device)
    if major < 9 and enable_pdl:
        pytest.skip("PDL is only available for Hopper and later GPUs")
    y_ref = x[..., dim:] * torch.nn.functional.gelu(x[..., :dim], approximate="none")
    y = flashinfer.activation.gelu_and_mul(x, enable_pdl=enable_pdl)
    torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


_ACT_REFS = {
    "silu": torch.nn.functional.silu,
    "gelu": lambda x: torch.nn.functional.gelu(x, approximate="none"),
    "gelu_tanh": lambda x: torch.nn.functional.gelu(x, approximate="tanh"),
}


@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [855, 1710, 3420, 4096, 14336, 28672])
def test_act_and_mul_small_batch_split(act, dtype, dim):
    # Small batches split each row across several CTAs; a row's output must not
    # depend on how many rows are launched together. Large batches use one CTA per row.
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    x = torch.randn(8 * num_sms, 2 * dim, device="cuda", dtype=dtype)
    fn = getattr(flashinfer.activation, f"{act}_and_mul")
    y = fn(x)
    y_ref = (_ACT_REFS[act](x[:, :dim].float()) * x[:, dim:].float()).to(dtype)
    tol = 1e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(y, y_ref, rtol=tol, atol=tol)
    sizes = [1, 3, num_sms - 1, num_sms, num_sms + 1, 2 * num_sms - 1, 2 * num_sms]
    for num_tokens in sizes:
        torch.testing.assert_close(fn(x[:num_tokens]), y[:num_tokens], rtol=0, atol=0)


def test_act_and_mul_cuda_graph():
    # Two split launches back to back inside a graph, the second reading the first
    # one's output. On sm90+, where enable_pdl defaults to True, a multi-CTA-per-row
    # kernel then waits on another one through PDL.
    x = torch.randn(4, 2 * 14336, device="cuda", dtype=torch.bfloat16)
    y1 = torch.full((4, 14336), float("nan"), device="cuda", dtype=torch.bfloat16)
    y2 = torch.full((4, 7168), float("nan"), device="cuda", dtype=torch.bfloat16)
    y1_ref = flashinfer.activation.silu_and_mul(x)
    y2_ref = flashinfer.activation.gelu_and_mul(y1_ref)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashinfer.activation.silu_and_mul(x, out=y1)
        flashinfer.activation.gelu_and_mul(y1, out=y2)
    graph.replay()
    torch.testing.assert_close(y1, y1_ref, rtol=0, atol=0)
    torch.testing.assert_close(y2, y2_ref, rtol=0, atol=0)


@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh"])
def test_act_and_mul_non_contiguous_rejected(act):
    fn = getattr(flashinfer.activation, f"{act}_and_mul")
    buf = torch.full((4, 544), float("nan"), device="cuda", dtype=torch.float16)
    buf[:, :512] = torch.randn((4, 512), device="cuda", dtype=torch.float16)
    x_nc = buf[:, :512]
    assert not x_nc.is_contiguous()

    with pytest.raises(ValueError, match="contiguous"):
        fn(x_nc)

    x_c = torch.randn((4, 512), device="cuda", dtype=torch.float16)
    out_buf = torch.zeros((4, 288), device="cuda", dtype=torch.float16)
    out_nc = out_buf[:, :256]
    assert not out_nc.is_contiguous()

    with pytest.raises(ValueError, match="contiguous"):
        fn(x_c, out=out_nc)

    # Also verify the underlying C++ kernel wrapper rejects non-contiguous tensors directly.
    op = getattr(flashinfer.activation.get_act_and_mul_module(act), f"{act}_and_mul")
    out_c = torch.empty((4, 256), device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError, match="contiguous"):
        op(out_c, x_nc, False)
    with pytest.raises(RuntimeError, match="contiguous"):
        op(out_nc, x_c, False)


@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("shape", [(0, 512), (2, 0, 512), (4, 0)])
def test_act_and_mul_empty(act, shape):
    fn = getattr(flashinfer.activation, f"{act}_and_mul")
    x = torch.empty(shape, device="cuda", dtype=torch.float16)
    y = fn(x)
    assert y.shape == shape[:-1] + (shape[-1] // 2,)
    assert y.device == x.device
    assert y.dtype == x.dtype


if __name__ == "__main__":
    test_fused_silu_mul(128, 1, 1, True)
