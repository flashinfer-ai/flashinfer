"""
Copyright (c) 2025 by FlashInfer team.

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

import math

import pytest
import torch
from einops import einsum

from flashinfer.gemm import (
    batch_deepgemm_fp8_nt_groupwise,
    gemm_fp8_nt_blockscaled,
    gemm_fp8_nt_groupwise,
    group_deepgemm_fp8_nt_groupwise,
    group_gemm_fp8_nt_groupwise,
    group_gemm_fp8_nt_groupwise_contiguous,
)
from flashinfer.gemm import is_cuda_tile_available
from flashinfer.cute_dsl import is_cute_dsl_available, is_rubin_cute_dsl_available
from flashinfer.testing.utils import dequantize_fp8, quantize_fp8
from flashinfer.utils import (
    BackendSupportedError,
    get_compute_capability,
    is_sm12x_supported,
)
from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)

# Peak host RSS 124-200 GiB in 9 of 35 flashinfer-ci nightly runs (2026-10),
# from JIT-building the blockscale GEMM module when no earlier file in the job
# built it; 2-4 GiB otherwise. The host-heavy slot keeps that compile away from
# other host-heavy files without idling the other GPUs; peak GPU memory is
# about 145 GiB, so the file also keeps its GPU to itself.
pytestmark = [pytest.mark.host_memory_heavy, pytest.mark.gpu_exclusive]

# Representative cuTile subset: every shape is a fresh tileiras JIT.
_CUTILE_GEMM_SHAPES = {
    (m, n, k) for m in (128, 512, 8192) for n in (256, 4096) for k in (128, 8192)
}
_CUTILE_GROUP_GEMM_SHAPES = {
    (m, n, k, g)
    for m in (4, 128, 512, 4096)
    for (n, k) in ((128, 128), (4096, 8192))
    for g in (1, 8)
}

_GEMM_SIZES = (128, 256, 512, 4096, 8192)


def _groupwise_gemm_regular(axes):
    # Shapes are runtime arguments of one kernel per (backend, scale_major_mode);
    # pair the shapes per backend instead of crossing them with every backend.
    m_axis, n_axis, k_axis, _, backend_axis = axes
    cases = []
    for backend in backend_axis:
        if backend == "cutile":
            sub = pairwise_product_cases(
                [
                    sorted({s[0] for s in _CUTILE_GEMM_SHAPES}),
                    sorted({s[1] for s in _CUTILE_GEMM_SHAPES}),
                    sorted({s[2] for s in _CUTILE_GEMM_SHAPES}),
                    ["K"],
                ]
            )
        else:
            k_valid = [k for k in k_axis if backend != "trtllm" or k % 256 == 0]
            modes = ["MN", "K"] if backend in ("cutlass", "deepgemm") else ["MN"]
            # Scale layout changes scale indexing: cover shape pairs per mode.
            sub = [
                case
                for mode in modes
                for case in pairwise_product_cases([m_axis, n_axis, k_valid, [mode]])
            ]
        cases += [(*case, backend) for case in sub]
    return cases


@parametrize_product(
    {
        "m": _GEMM_SIZES,
        "n": _GEMM_SIZES,
        "k": _GEMM_SIZES,
        "scale_major_mode": ["MN", "K"],
        "out_dtype": [torch.bfloat16],
    },
    regular=pairwise_product_cases,
)
def test_fp8_blockscale_gemm(
    m,
    n,
    k,
    scale_major_mode,
    out_dtype,
):
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [8, 9, 10, 11, 12]:
        pytest.skip(
            "gemm_fp8_nt_blockscaled is only supported on SM8x, SM90, SM100/103/107, SM110, and SM120/121 GPUs."
        )
    torch.random.manual_seed(0)
    tile_size = 128

    a_val = torch.randn((m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn((n, k), dtype=torch.float, device="cuda") / math.sqrt(k)

    if scale_major_mode == "K":
        a_scale_shape = (m // tile_size, k // tile_size)
        b_scale_shape = (n // tile_size, k // tile_size)
    else:
        a_scale_shape = (k // tile_size, m // tile_size)
        b_scale_shape = (k // tile_size, n // tile_size)
    a_tile_shape = (tile_size, tile_size)
    b_tile_shape = (tile_size, tile_size)

    a_fp8, a_scale = quantize_fp8(a_val, a_scale_shape, a_tile_shape, scale_major_mode)
    b_fp8, b_scale = quantize_fp8(b_val, b_scale_shape, b_tile_shape, scale_major_mode)

    a_dequant = dequantize_fp8(a_fp8, a_scale, scale_major_mode)
    b_dequant = dequantize_fp8(b_fp8, b_scale, scale_major_mode)
    ref_c = einsum(a_dequant, b_dequant, "m k, n k -> m n").to(out_dtype)

    c = gemm_fp8_nt_blockscaled(
        a_fp8, b_fp8, a_scale, b_scale, scale_major_mode, out_dtype=out_dtype
    )
    torch.testing.assert_close(c, ref_c, atol=1e-2, rtol=1e-2)


@parametrize_product(
    {
        "m": _GEMM_SIZES,
        "n": _GEMM_SIZES,
        "k": _GEMM_SIZES,
        "scale_major_mode": ["MN", "K"],
        "backend": ["cutlass", "trtllm", "cutile", "cute-dsl", "deepgemm"],
    },
    regular=_groupwise_gemm_regular,
)
def test_fp8_groupwise_gemm(
    m,
    n,
    k,
    scale_major_mode,
    backend,
):
    if not torch.cuda.is_available():
        pytest.skip("gemm_fp8_nt_groupwise requires CUDA")
    major, minor = get_compute_capability(torch.device("cuda"))
    cc = major * 10 + minor
    if not gemm_fp8_nt_groupwise.is_backend_supported(backend, cc):
        pytest.skip(f"gemm_fp8_nt_groupwise backend {backend} does not support SM{cc}")
    if backend == "trtllm":
        if scale_major_mode != "MN":
            pytest.skip("trtllm only supports MN scale_major_mode")
        if k % 256 != 0:
            pytest.skip("trtllm requires k % 256 == 0")
    if backend == "cute-dsl":
        if not is_rubin_cute_dsl_available():
            pytest.skip("cute-dsl (SM107) requires CuTe DSL >= 4.8")
        if scale_major_mode != "MN":
            pytest.skip("cute-dsl (SM107) only supports MN scale_major_mode")
    if backend == "cutile":
        if scale_major_mode != "K":
            pytest.skip(
                "gemm_fp8_nt_groupwise with cuTile backend currently supports scale_major_mode='K' only."
            )
        if not is_cuda_tile_available():
            pytest.skip(
                "cuda-tile / tileiras compiler not available in this environment."
            )
        if (m, n, k) not in _CUTILE_GEMM_SHAPES:
            pytest.skip("cuTile: reduced shape grid (one tileiras JIT per shape)")
    torch.random.manual_seed(0)
    tile_size = 128
    out_dtype = torch.bfloat16

    a_val = torch.randn((m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn((n, k), dtype=torch.float, device="cuda") / math.sqrt(k)

    if scale_major_mode == "K":
        a_scale_shape = (m, k // tile_size)
        b_scale_shape = (n // tile_size, k // tile_size)
    else:
        a_scale_shape = (k // tile_size, m)
        b_scale_shape = (k // tile_size, n // tile_size)
    a_tile_shape = (1, tile_size)
    b_tile_shape = (tile_size, tile_size)

    a_fp8, a_scale = quantize_fp8(a_val, a_scale_shape, a_tile_shape, scale_major_mode)
    b_fp8, b_scale = quantize_fp8(b_val, b_scale_shape, b_tile_shape, scale_major_mode)

    a_dequant = dequantize_fp8(a_fp8, a_scale, scale_major_mode)
    b_dequant = dequantize_fp8(b_fp8, b_scale, scale_major_mode)
    ref_c = einsum(a_dequant, b_dequant, "m k, n k -> m n").to(out_dtype)

    if backend == "trtllm":
        b_scale = b_scale.t().contiguous()

    c = gemm_fp8_nt_groupwise(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        scale_major_mode,
        out_dtype=out_dtype,
        backend=backend,
    )
    torch.testing.assert_close(c, ref_c, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("sa_exp,sb_exp", [(125, -142), (120, 0)])
def test_fp8_groupwise_gemm_sm8x_e4m3_scale_range(sa_exp, sb_exp):
    # E4M3 products carry 2^-8 on SM8x: no scale may be rescaled on its own, or
    # 2^-142 underflows and 2^120 overflows where sa * sb stays finite.
    if get_compute_capability(torch.device("cuda"))[0] != 8:
        pytest.skip("SM8x groupwise FP8 GEMM")
    torch.random.manual_seed(0)
    m, n, k = 4, 128, 128
    a = torch.randn((m, k), device="cuda").to(torch.float8_e4m3fn)
    b = (torch.randn((n, k), device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn)
    a_scale = torch.full((m, 1), 2.0**sa_exp, device="cuda")
    b_scale = torch.full((1, 1), 2.0**sb_exp, device="cuda")
    c = gemm_fp8_nt_groupwise(
        a, b, a_scale, b_scale, "K", out_dtype=torch.bfloat16, backend="cutlass"
    )
    dot = a.float() @ b.float().T
    scale = 2.0 ** (sa_exp + sb_exp)
    torch.testing.assert_close((c.double() / scale).float(), dot, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("m", [0, 1, 3, 5, 17, 31, 32, 33, 129])
@pytest.mark.parametrize("n", [64, 192, 256])
@pytest.mark.parametrize("scale_major_mode", ["MN", "K"])
@pytest.mark.parametrize("backend", ["deepgemm", "auto"])
def test_fp8_groupwise_gemm_sm90_unaligned_m_and_out_buffer(
    m, n, scale_major_mode, backend
):
    """SM90 DeepGEMM handles arbitrary M (including M=0 and M%4!=0), N%64==0,
    both scale layouts, and preallocated output buffers."""
    if not torch.cuda.is_available():
        pytest.skip("gemm_fp8_nt_groupwise requires CUDA")
    if get_compute_capability(torch.device("cuda"))[0] != 9:
        pytest.skip("SM90 only")

    torch.random.manual_seed(0)
    k = 256
    tile_size = 128
    out_dtype = torch.bfloat16
    k_scales = k // tile_size
    n_scales = math.ceil(n / tile_size)

    if m == 0:
        a_fp8 = torch.empty((0, k), dtype=torch.float8_e4m3fn, device="cuda")
        b_fp8 = torch.empty((n, k), dtype=torch.float8_e4m3fn, device="cuda")
        a_scale = torch.empty(
            (0, k_scales) if scale_major_mode == "K" else (k_scales, 0),
            dtype=torch.float32,
            device="cuda",
        )
        b_scale = torch.ones(
            (n_scales, k_scales) if scale_major_mode == "K" else (k_scales, n_scales),
            dtype=torch.float32,
            device="cuda",
        )
        out = torch.empty((0, n), dtype=out_dtype, device="cuda")
        c = gemm_fp8_nt_groupwise(
            a_fp8,
            b_fp8,
            a_scale,
            b_scale,
            scale_major_mode,
            out=out,
            backend=backend,
        )
        assert c is out
        assert c.shape == (0, n) and c.dtype == out_dtype
        return

    a_val = torch.randn((m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn((n, k), dtype=torch.float, device="cuda") / math.sqrt(k)
    if scale_major_mode == "K":
        a_scale_shape = (m, k_scales)
        b_scale_shape = (n_scales, k_scales)
    else:
        a_scale_shape = (k_scales, m)
        b_scale_shape = (k_scales, n_scales)
    a_fp8, a_scale = quantize_fp8(
        a_val, a_scale_shape, (1, tile_size), scale_major_mode
    )
    b_fp8, b_scale = quantize_fp8(
        b_val, b_scale_shape, (tile_size, tile_size), scale_major_mode
    )

    a_dequant = dequantize_fp8(
        a_fp8, a_scale, scale_major_mode, tile_shape=(1, tile_size)
    )
    b_dequant = dequantize_fp8(
        b_fp8, b_scale, scale_major_mode, tile_shape=(tile_size, tile_size)
    )
    ref_c = einsum(a_dequant, b_dequant, "m k, n k -> m n").to(out_dtype)

    out = torch.full((m, n), float("nan"), dtype=out_dtype, device="cuda")
    c = gemm_fp8_nt_groupwise(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        scale_major_mode,
        out=out,
        backend=backend,
    )
    assert c is out
    torch.testing.assert_close(c, ref_c, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("m", [0, 1, 3, 5, 17, 33, 129, 257])
@pytest.mark.parametrize("n", [64, 192, 256])
@pytest.mark.parametrize("scale_major_mode", ["MN", "K"])
def test_fp8_blockscale_gemm_sm90_unaligned_m_and_out_buffer(m, n, scale_major_mode):
    """SM90 gemm_fp8_nt_blockscaled handles arbitrary M (including non-4 and non-128
    multiples and M=0), N%64==0, both scale modes, and preallocated out buffers."""
    if not torch.cuda.is_available():
        pytest.skip("gemm_fp8_nt_blockscaled requires CUDA")
    if get_compute_capability(torch.device("cuda"))[0] != 9:
        pytest.skip("SM90 only")

    torch.random.manual_seed(0)
    k = 256
    tile_size = 128
    out_dtype = torch.bfloat16
    k_scales = k // tile_size
    m_scales = math.ceil(m / tile_size)
    n_scales = math.ceil(n / tile_size)

    if m == 0:
        a_fp8 = torch.empty((0, k), dtype=torch.float8_e4m3fn, device="cuda")
        b_fp8 = torch.empty((n, k), dtype=torch.float8_e4m3fn, device="cuda")
        a_scale = torch.empty(
            (0, k_scales) if scale_major_mode == "K" else (k_scales, 0),
            dtype=torch.float32,
            device="cuda",
        )
        b_scale = torch.ones(
            (n_scales, k_scales) if scale_major_mode == "K" else (k_scales, n_scales),
            dtype=torch.float32,
            device="cuda",
        )
        out = torch.empty((0, n), dtype=out_dtype, device="cuda")
        c = gemm_fp8_nt_blockscaled(
            a_fp8, b_fp8, a_scale, b_scale, scale_major_mode, out=out
        )
        assert c is out
        assert c.shape == (0, n) and c.dtype == out_dtype
        return

    a_val = torch.randn((m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn((n, k), dtype=torch.float, device="cuda") / math.sqrt(k)
    if scale_major_mode == "K":
        a_scale_shape = (m_scales, k_scales)
        b_scale_shape = (n_scales, k_scales)
    else:
        a_scale_shape = (k_scales, m_scales)
        b_scale_shape = (k_scales, n_scales)
    a_fp8, a_scale = quantize_fp8(
        a_val, a_scale_shape, (tile_size, tile_size), scale_major_mode
    )
    b_fp8, b_scale = quantize_fp8(
        b_val, b_scale_shape, (tile_size, tile_size), scale_major_mode
    )

    a_dequant = dequantize_fp8(
        a_fp8, a_scale, scale_major_mode, tile_shape=(tile_size, tile_size)
    )
    b_dequant = dequantize_fp8(
        b_fp8, b_scale, scale_major_mode, tile_shape=(tile_size, tile_size)
    )
    ref_c = einsum(a_dequant, b_dequant, "m k, n k -> m n").to(out_dtype)

    out = torch.full((m, n), float("nan"), dtype=out_dtype, device="cuda")
    c = gemm_fp8_nt_blockscaled(
        a_fp8, b_fp8, a_scale, b_scale, scale_major_mode, out=out
    )
    assert c is out
    torch.testing.assert_close(c, ref_c, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "api_kind", ["groupwise_auto", "groupwise_deepgemm", "blockscaled"]
)
@pytest.mark.parametrize("m", [17, 65, 129])
@pytest.mark.parametrize("scale_major_mode", ["MN", "K"])
def test_fp8_groupwise_gemm_sm90_cuda_graph(api_kind, m, scale_major_mode):
    """SM90 DeepGEMM dispatch and scale adaptation are CUDA-graph-safe across both
    SwapAB (M < 32) and Normal (M >= 32) routes with M % 4 != 0."""
    if not torch.cuda.is_available():
        pytest.skip("gemm_fp8_nt_groupwise requires CUDA")
    if get_compute_capability(torch.device("cuda"))[0] != 9:
        pytest.skip("SM90 only")

    torch.random.manual_seed(0)
    n, k = 256, 256
    tile_size = 128
    out_dtype = torch.bfloat16
    is_blockscaled = api_kind == "blockscaled"
    a_tile_m = tile_size if is_blockscaled else 1
    k_scales = k // tile_size
    m_scales = math.ceil(m / a_tile_m)
    n_scales = math.ceil(n / tile_size)

    def make_inputs(seed):
        torch.random.manual_seed(seed)
        a_val = torch.randn((m, k), dtype=torch.float, device="cuda")
        b_val = torch.randn((n, k), dtype=torch.float, device="cuda") / math.sqrt(k)
        if scale_major_mode == "K":
            a_scale_shape = (m_scales, k_scales)
            b_scale_shape = (n_scales, k_scales)
        else:
            a_scale_shape = (k_scales, m_scales)
            b_scale_shape = (k_scales, n_scales)
        a_q, a_s = quantize_fp8(
            a_val, a_scale_shape, (a_tile_m, tile_size), scale_major_mode
        )
        b_q, b_s = quantize_fp8(
            b_val, b_scale_shape, (tile_size, tile_size), scale_major_mode
        )
        a_dq = dequantize_fp8(
            a_q, a_s, scale_major_mode, tile_shape=(a_tile_m, tile_size)
        )
        b_dq = dequantize_fp8(
            b_q, b_s, scale_major_mode, tile_shape=(tile_size, tile_size)
        )
        ref = einsum(a_dq, b_dq, "m k, n k -> m n").to(out_dtype)
        return a_q, b_q, a_s, b_s, ref

    a_fp8, b_fp8, a_scale, b_scale, ref_0 = make_inputs(10)
    out = torch.empty((m, n), dtype=out_dtype, device="cuda")

    def launch():
        if is_blockscaled:
            gemm_fp8_nt_blockscaled(
                a_fp8, b_fp8, a_scale, b_scale, scale_major_mode, out=out
            )
        else:
            backend = "auto" if api_kind == "groupwise_auto" else "deepgemm"
            gemm_fp8_nt_groupwise(
                a_fp8,
                b_fp8,
                a_scale,
                b_scale,
                scale_major_mode,
                out=out,
                backend=backend,
            )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Eager warm-up compiles DeepGEMM cubin before graph capture.
        launch()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref_0, atol=1e-2, rtol=1e-2)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
    torch.cuda.current_stream().wait_stream(stream)

    for seed in (11, 12):
        a_new, b_new, as_new, bs_new, ref = make_inputs(seed)
        a_fp8.copy_(a_new)
        b_fp8.copy_(b_new)
        a_scale.copy_(as_new)
        b_scale.copy_(bs_new)
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


def test_fp8_groupwise_gemm_sm90_unsupported_inputs_raise():
    """SM90 rejects float16 output, e5m2 inputs, unaligned N/K, missing scale_major_mode,
    and CUTLASS backend loudly instead of corrupting output."""
    if not torch.cuda.is_available():
        pytest.skip("gemm_fp8_nt_groupwise requires CUDA")
    if get_compute_capability(torch.device("cuda"))[0] != 9:
        pytest.skip("SM90 only")

    m, n, k = 16, 128, 256
    a = torch.zeros((m, k), dtype=torch.float8_e4m3fn, device="cuda")
    b = torch.zeros((n, k), dtype=torch.float8_e4m3fn, device="cuda")
    a_scale = torch.ones((k // 128, m), dtype=torch.float32, device="cuda")
    b_scale = torch.ones((k // 128, n // 128), dtype=torch.float32, device="cuda")
    a_scale_bs = torch.ones((k // 128, 1), dtype=torch.float32, device="cuda")

    # float16 out_dtype
    with pytest.raises(ValueError, match="bfloat16"):
        gemm_fp8_nt_groupwise(
            a, b, a_scale, b_scale, "MN", out_dtype=torch.float16, backend="deepgemm"
        )
    with pytest.raises(BackendSupportedError):
        gemm_fp8_nt_groupwise(
            a, b, a_scale, b_scale, "MN", out_dtype=torch.float16, backend="auto"
        )
    with pytest.raises(ValueError, match="bfloat16"):
        gemm_fp8_nt_blockscaled(
            a, b, a_scale_bs, b_scale, "MN", out_dtype=torch.float16
        )

    # float16 preallocated out buffer
    out_fp16 = torch.empty((m, n), dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError, match="bfloat16"):
        gemm_fp8_nt_groupwise(
            a, b, a_scale, b_scale, "MN", out=out_fp16, backend="deepgemm"
        )
    with pytest.raises(BackendSupportedError):
        gemm_fp8_nt_groupwise(
            a, b, a_scale, b_scale, "MN", out=out_fp16, backend="auto"
        )
    with pytest.raises(ValueError, match="bfloat16"):
        gemm_fp8_nt_blockscaled(a, b, a_scale_bs, b_scale, "MN", out=out_fp16)

    # float8_e5m2 input
    a_e5m2 = torch.zeros((m, k), dtype=torch.float8_e5m2, device="cuda")
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        gemm_fp8_nt_groupwise(
            a_e5m2,
            b,
            a_scale,
            b_scale,
            "MN",
            out_dtype=torch.bfloat16,
            backend="deepgemm",
        )
    with pytest.raises(BackendSupportedError):
        gemm_fp8_nt_groupwise(
            a_e5m2, b, a_scale, b_scale, "MN", out_dtype=torch.bfloat16, backend="auto"
        )
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        gemm_fp8_nt_blockscaled(a_e5m2, b, a_scale_bs, b_scale, "MN")

    # N not multiple of 64
    b_bad_n = torch.zeros((80, k), dtype=torch.float8_e4m3fn, device="cuda")
    with pytest.raises(ValueError, match="multiple of 64"):
        gemm_fp8_nt_groupwise(a, b_bad_n, a_scale, b_scale, "MN", backend="deepgemm")
    with pytest.raises(BackendSupportedError):
        gemm_fp8_nt_groupwise(a, b_bad_n, a_scale, b_scale, "MN", backend="auto")

    # K not multiple of 128
    a_bad_k = torch.zeros((m, 192), dtype=torch.float8_e4m3fn, device="cuda")
    b_bad_k = torch.zeros((n, 192), dtype=torch.float8_e4m3fn, device="cuda")
    with pytest.raises(ValueError, match="multiple of 128"):
        gemm_fp8_nt_groupwise(
            a_bad_k, b_bad_k, a_scale, b_scale, "MN", backend="deepgemm"
        )

    # Missing scale_major_mode
    with pytest.raises(ValueError, match="scale_major_mode"):
        gemm_fp8_nt_groupwise(a, b, a_scale, b_scale, None, backend="deepgemm")

    # CUTLASS backend unsupported on SM90
    with pytest.raises(BackendSupportedError):
        gemm_fp8_nt_groupwise(a, b, a_scale, b_scale, "MN", backend="cutlass")


@pytest.mark.parametrize("n", [192, 200])
def test_fp8_groupwise_gemm_sm12x_unsupported_shape_raises(n):
    # The SM12x CUTLASS requirement rejects unaligned N before launch;
    # skip_check=True reaches the kernel wrapper, which must propagate its error.
    if not torch.cuda.is_available():
        pytest.skip("gemm_fp8_nt_groupwise requires CUDA")
    if not is_sm12x_supported(torch.device("cuda")):
        pytest.skip("SM12x only")
    m, k = 128, 256
    a = torch.randn((m, k), device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn((n, k), device="cuda").to(torch.float8_e4m3fn)
    a_scale = torch.ones((k // 128, m), device="cuda")
    b_scale = torch.ones((k // 128, math.ceil(n / 128)), device="cuda")
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="N must be a multiple of 128"):
        gemm_fp8_nt_groupwise(
            a,
            b,
            a_scale,
            b_scale,
            "MN",
            out=out,
            out_dtype=torch.bfloat16,
            backend="cutlass",
        )
    with pytest.raises(RuntimeError, match="sm120"):
        gemm_fp8_nt_groupwise(
            a,
            b,
            a_scale,
            b_scale,
            "MN",
            out=out,
            out_dtype=torch.bfloat16,
            backend="cutlass",
            skip_check=True,
        )
        torch.cuda.synchronize()


@pytest.mark.parametrize(
    "m,n,match",
    [
        (32, 128, "M must be a multiple of 128"),
        (160, 128, "M must be a multiple of 128"),
        (128, 64, "N must be a multiple of 128"),
        (128, 192, "N must be a multiple of 128"),
    ],
)
def test_fp8_blockscale_gemm_sm12x_unsupported_shape_raises(m, n, match):
    if not torch.cuda.is_available():
        pytest.skip("gemm_fp8_nt_blockscaled requires CUDA")
    device = torch.device("cuda")
    if not is_sm12x_supported(device):
        pytest.skip("SM12x only")

    a = torch.empty((m, 256), dtype=torch.float8_e4m3fn, device=device)
    b = torch.empty((n, 256), dtype=torch.float8_e4m3fn, device=device)
    a_scale = torch.ones((math.ceil(m / 128), 2), device=device)
    b_scale = torch.ones((math.ceil(n / 128), 2), device=device)
    with pytest.raises(ValueError, match=match):
        gemm_fp8_nt_blockscaled(a, b, a_scale, b_scale, scale_major_mode="K")


@pytest.mark.parametrize(
    "sm12x,m,n,granularity,error",
    [
        (True, 32, 128, (1, 128, 128), None),
        (True, 128, 128, (128, 128, 128), None),
        (True, 32, 128, (128, 128, 128), "M must be a multiple of 128"),
        (True, 128, 192, (1, 128, 128), "N must be a multiple of 128"),
        (True, 128, 192, (128, 128, 128), "N must be a multiple of 128"),
        (True, 128, 128, (64, 128, 128), "SM12x CUTLASS requires scale_granularity"),
        (True, 128, 128, (1, 64, 128), "SM12x CUTLASS requires scale_granularity"),
        (False, 32, 192, (128, 128, 128), None),
    ],
)
def test_fp8_sm12x_cutlass_alignment_requirement(
    monkeypatch, sm12x, m, n, granularity, error
):
    from flashinfer.gemm import gemm_base

    monkeypatch.setattr(gemm_base, "is_sm12x_supported", lambda device: sm12x)
    m_g, n_g, k_g = granularity
    a = torch.empty((m, 256), dtype=torch.float8_e4m3fn)
    b = torch.empty((n, 256), dtype=torch.float8_e4m3fn)
    a_scale = torch.empty((math.ceil(m / m_g), 256 // k_g), dtype=torch.float32)
    b_scale = torch.empty((math.ceil(n / n_g), 256 // k_g), dtype=torch.float32)
    args = (a, b, a_scale, b_scale, "K")
    kwargs = {"scale_granularity_mnk": granularity}
    if error is None:
        assert gemm_base._cutlass_gemm_fp8_nt_groupwise_requirement(*args, **kwargs)
    else:
        with pytest.raises(ValueError, match=error):
            gemm_base._cutlass_gemm_fp8_nt_groupwise_requirement(*args, **kwargs)


def test_fp8_sm12x_cutile_allows_unaligned_n():
    """SM12x CUTLASS alignment rules do not block cuTile partial-N execution."""
    from flashinfer.gemm import gemm_base

    a = torch.empty((32, 256), dtype=torch.float8_e4m3fn)
    b = torch.empty((64, 256), dtype=torch.float8_e4m3fn)
    a_scale = torch.empty((32, 2), dtype=torch.float32)
    b_scale = torch.empty((1, 2), dtype=torch.float32)
    assert gemm_base._cutile_gemm_fp8_nt_groupwise_requirement(
        a, b, a_scale, b_scale, "K", scale_granularity_mnk=(1, 128, 128)
    )


@pytest.mark.parametrize(
    "k,supported", [(256, True), (384, False), (512, True), (640, False)]
)
def test_fp8_groupwise_gemm_trtllm_k_requirement(k, supported):
    """The trtllm requirement accepts K % 256 == 0 and rejects other K; runs on CPU."""
    from flashinfer.gemm.gemm_base import _trtllm_gemm_fp8_nt_groupwise_requirement

    m, n = 64, 7168
    a = torch.empty((m, k), dtype=torch.float8_e4m3fn)
    b = torch.empty((n, k), dtype=torch.float8_e4m3fn)
    a_scale = torch.empty((k // 128, m), dtype=torch.float32)
    b_scale = torch.empty((n // 128, k // 128), dtype=torch.float32)
    if supported:
        assert _trtllm_gemm_fp8_nt_groupwise_requirement(a, b, a_scale, b_scale, "MN")
    else:
        with pytest.raises(ValueError, match="multiple of 256"):
            _trtllm_gemm_fp8_nt_groupwise_requirement(a, b, a_scale, b_scale, "MN")


@pytest.mark.parametrize("m,n,k", [(64, 7168, 384)])
def test_fp8_groupwise_gemm_trtllm_rejects_k_not_multiple_of_256(m, n, k):
    """backend="trtllm" rejects K % 256 != 0 before reaching the kernel."""
    if not torch.cuda.is_available():
        pytest.skip("gemm_fp8_nt_groupwise requires CUDA")
    major, minor = get_compute_capability(torch.device("cuda"))
    cc = major * 10 + minor
    if not gemm_fp8_nt_groupwise.is_backend_supported("trtllm", cc):
        pytest.skip(f"gemm_fp8_nt_groupwise backend trtllm does not support SM{cc}")

    a = torch.empty((m, k), dtype=torch.float8_e4m3fn, device="cuda")
    b = torch.empty((n, k), dtype=torch.float8_e4m3fn, device="cuda")
    a_scale = torch.empty((k // 128, m), dtype=torch.float32, device="cuda")
    b_scale = torch.empty((n // 128, k // 128), dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="multiple of 256"):
        gemm_fp8_nt_groupwise(
            a, b, a_scale, b_scale, "MN", out_dtype=torch.bfloat16, backend="trtllm"
        )


@pytest.mark.parametrize(
    "m,n,k", [(4, 896, 5120), (32, 8192, 28672), (512, 8192, 28672), (300, 1280, 8192)]
)
def test_fp8_groupwise_gemm_cute_dsl_sm107_tactics(m, n, k):
    """Every SM107 cute-dsl tactic (1/2-CTA x split-K over the batch mode) on large-K shapes."""
    if not torch.cuda.is_available():
        pytest.skip("gemm_fp8_nt_groupwise requires CUDA")
    major, minor = get_compute_capability(torch.device("cuda"))
    if not gemm_fp8_nt_groupwise.is_backend_supported("cute-dsl", major * 10 + minor):
        pytest.skip("cute-dsl gemm_fp8_nt_groupwise is SM107-only")
    if not is_rubin_cute_dsl_available():
        pytest.skip("cute-dsl (SM107) requires CuTe DSL >= 4.8")
    from flashinfer.gemm.kernels.gemm_fp8_groupwise_sm107 import (
        gemm_fp8_nt_groupwise_sm107,
        valid_tactics,
    )

    torch.random.manual_seed(0)
    a_val = torch.randn((m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn((n, k), dtype=torch.float, device="cuda") / math.sqrt(k)
    a_fp8, a_scale = quantize_fp8(a_val, (k // 128, m), (1, 128), "MN")
    b_fp8, b_scale = quantize_fp8(b_val, (k // 128, n // 128), (128, 128), "MN")
    ref_c = einsum(
        dequantize_fp8(a_fp8, a_scale, "MN"),
        dequantize_fp8(b_fp8, b_scale, "MN"),
        "m k, n k -> m n",
    ).to(torch.bfloat16)
    tactics = valid_tactics(m, n, k)
    assert any(t.split_k > 1 for t in tactics)
    for tactic in tactics:
        c = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        gemm_fp8_nt_groupwise_sm107(a_fp8, b_fp8, a_scale, b_scale, c, tactic)
        torch.testing.assert_close(c, ref_c, atol=1e-2, rtol=1e-2, msg=str(tactic))


@pytest.mark.parametrize(
    "m,n,k",
    [
        (16, 7168, 4608),  # M <= 32, split-K < 4: cutlass on SM107
        (16, 1024, 7168),  # M <= 32, split-K 8: cute-dsl on SM107
        (16, 2560, 16384),  # M <= 32, long K: cute-dsl on SM107
        (16, 7168, 512),  # M <= 32, short K: cute-dsl on SM107
        (48, 7168, 2304),  # M > 32: cute-dsl on SM107
        (128, 256, 256),  # small problem, M > 32: cute-dsl on SM107
    ],
)
@pytest.mark.parametrize("scale_major_mode", ["MN", "K"])
def test_fp8_groupwise_gemm_auto(m, n, k, scale_major_mode):
    """backend="auto" is correct and picks cute-dsl only where the SM107 rule says."""
    if not torch.cuda.is_available():
        pytest.skip("gemm_fp8_nt_groupwise requires CUDA")
    major, minor = get_compute_capability(torch.device("cuda"))
    cc = major * 10 + minor
    if not (
        gemm_fp8_nt_groupwise.is_backend_supported("cutlass", cc)
        or gemm_fp8_nt_groupwise.is_backend_supported("deepgemm", cc)
    ):
        pytest.skip(f"gemm_fp8_nt_groupwise has no auto backend on SM{cc}")
    from flashinfer.gemm.gemm_base import _sm107_groupwise_prefers_cute_dsl

    torch.random.manual_seed(0)
    a_val = torch.randn((m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn((n, k), dtype=torch.float, device="cuda") / math.sqrt(k)
    if scale_major_mode == "K":
        a_scale_shape, b_scale_shape = (m, k // 128), (n // 128, k // 128)
    else:
        a_scale_shape, b_scale_shape = (k // 128, m), (k // 128, n // 128)
    a_fp8, a_scale = quantize_fp8(a_val, a_scale_shape, (1, 128), scale_major_mode)
    b_fp8, b_scale = quantize_fp8(b_val, b_scale_shape, (128, 128), scale_major_mode)
    ref_c = einsum(
        dequantize_fp8(a_fp8, a_scale, scale_major_mode),
        dequantize_fp8(b_fp8, b_scale, scale_major_mode),
        "m k, n k -> m n",
    ).to(torch.bfloat16)

    c = gemm_fp8_nt_groupwise(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        scale_major_mode,
        out_dtype=torch.bfloat16,
        backend="auto",
    )
    torch.testing.assert_close(c, ref_c, atol=1e-2, rtol=1e-2)

    expect_cute_dsl = (
        cc == 107
        and is_rubin_cute_dsl_available()
        and scale_major_mode == "MN"
        and _sm107_groupwise_prefers_cute_dsl(m, n, k, torch.device("cuda"))
    )
    picked = gemm_fp8_nt_groupwise.suitable_auto_backends[0]
    if cc == 90:
        assert picked == "deepgemm"
    else:
        assert picked == ("cute-dsl" if expect_cute_dsl else "cutlass")


@pytest.mark.parametrize("m", [1, 4, 16, 32])
@pytest.mark.parametrize("n", [128, 256])
@pytest.mark.parametrize("k", [256])
@pytest.mark.parametrize("scale_major_mode", ["MN", "K"])
@pytest.mark.parametrize("backend", ["cutlass", "cutile", "deepgemm"])
def test_fp8_groupwise_gemm_small_batch_size(m, n, k, scale_major_mode, backend):
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [9, 10, 12]:
        pytest.skip(
            "Small-batch gemm_fp8_nt_groupwise dispatch is only relevant on SM90, SM100/103, and SM120/121."
        )
    cc = compute_capability[0] * 10 + compute_capability[1]
    if not gemm_fp8_nt_groupwise.is_backend_supported(backend, cc):
        pytest.skip(f"gemm_fp8_nt_groupwise backend {backend} does not support SM{cc}")
    if backend == "cutile":
        # M below BLOCK_M: partial M tile and the BLOCK_M <= M config prune.
        if scale_major_mode != "K":
            pytest.skip("cuTile supports scale_major_mode='K' only.")
        if not is_cuda_tile_available():
            pytest.skip(
                "cuda-tile / tileiras compiler not available in this environment."
            )
    torch.random.manual_seed(0)
    tile_size = 128
    out_dtype = torch.bfloat16

    a_val = torch.randn((m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn((n, k), dtype=torch.float, device="cuda") / math.sqrt(k)

    if scale_major_mode == "K":
        a_scale_shape = (m, k // tile_size)
        b_scale_shape = (n // tile_size, k // tile_size)
    else:
        a_scale_shape = (k // tile_size, m)
        b_scale_shape = (k // tile_size, n // tile_size)
    a_tile_shape = (1, tile_size)
    b_tile_shape = (tile_size, tile_size)

    a_fp8, a_scale = quantize_fp8(a_val, a_scale_shape, a_tile_shape, scale_major_mode)
    b_fp8, b_scale = quantize_fp8(b_val, b_scale_shape, b_tile_shape, scale_major_mode)

    a_dequant = dequantize_fp8(a_fp8, a_scale, scale_major_mode)
    b_dequant = dequantize_fp8(b_fp8, b_scale, scale_major_mode)
    ref_c = einsum(a_dequant, b_dequant, "m k, n k -> m n").to(out_dtype)

    c = gemm_fp8_nt_groupwise(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        scale_major_mode,
        out_dtype=out_dtype,
        backend=backend,
    )
    torch.testing.assert_close(c, ref_c, atol=1e-2, rtol=1e-2)


# The tile choice depends on (m, n) through the wave count; pairwise keeps every
# (m, n) pair and alternates the scale layout.
@parametrize_product(
    {
        "m": [1, 4, 17, 31, 32, 33, 64, 65, 128, 129, 192, 193, 256],
        "n": [256, 4096, 16384],
        "scale_major_mode": ["MN", "K"],
    },
    regular=pairwise_product_cases,
)
def test_fp8_groupwise_gemm_sm120_tile_selection(m, n, scale_major_mode):
    """Each SM120 tile (swap-AB 128x32, swap-AB 128x64, 128x128) matches the
    reference and repeats bit for bit: the SM100 swap-AB path raced in its scale
    loads in under 1% of calls (#4409)."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] != 12:
        pytest.skip("The swap-AB tile selection is SM120/121 only.")
    torch.random.manual_seed(0)
    k = 1024
    num_repeats = 1000
    tile_size = 128
    out_dtype = torch.bfloat16

    a_val = torch.randn((m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn((n, k), dtype=torch.float, device="cuda") / math.sqrt(k)

    if scale_major_mode == "K":
        a_scale_shape = (m, k // tile_size)
        b_scale_shape = (n // tile_size, k // tile_size)
    else:
        a_scale_shape = (k // tile_size, m)
        b_scale_shape = (k // tile_size, n // tile_size)
    a_tile_shape = (1, tile_size)
    b_tile_shape = (tile_size, tile_size)

    a_fp8, a_scale = quantize_fp8(a_val, a_scale_shape, a_tile_shape, scale_major_mode)
    b_fp8, b_scale = quantize_fp8(b_val, b_scale_shape, b_tile_shape, scale_major_mode)

    a_dequant = dequantize_fp8(a_fp8, a_scale, scale_major_mode)
    b_dequant = dequantize_fp8(b_fp8, b_scale, scale_major_mode)
    ref_c = einsum(a_dequant, b_dequant, "m k, n k -> m n").to(out_dtype)

    c = gemm_fp8_nt_groupwise(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        scale_major_mode,
        out_dtype=out_dtype,
        backend="cutlass",
    )
    torch.testing.assert_close(c, ref_c, atol=1e-2, rtol=1e-2)

    num_mismatched_repeats = torch.zeros((), dtype=torch.int64, device="cuda")
    for _ in range(num_repeats):
        c_repeat = gemm_fp8_nt_groupwise(
            a_fp8,
            b_fp8,
            a_scale,
            b_scale,
            scale_major_mode,
            out_dtype=out_dtype,
            backend="cutlass",
        )
        num_mismatched_repeats += (c_repeat != c).any()
    assert num_mismatched_repeats.item() == 0


def _sm120_tile_grid(m, n, tile_n, num_sms):
    """The CTA grid and wave count of an m x n GEMM on a tile_n-wide token tile, as the
    dispatcher in csrc/gemm_groupwise_sm120.cu counts them."""
    tiles = -(-n // 128) * -(-m // tile_n)
    return tiles, -(-tiles // num_sms)


# Rows are (m, n, k, token tile, waves): the tile the dispatcher picks and the wave count that
# selects it. A two-wave 64-wide row splits K only while a tile has more than 8 K-iterations
# (k > 1024); below that CUTLASS runs it data-parallel and the repeats never reach the partial-sum
# reduction. No grid is two waves on both a 36-SM part and a 170-188 SM one, so the rule gets a row
# per part and each skips on the other's card. The last two rows are above the widest swap-AB
# tile, at a long and a short k.
_SM120_SWAP_AB_ROWS = [
    (64, 28672, 2048, 64, 2),
    (64, 6144, 5120, 64, 2),
    (512, 6656, 19968, 128, 2),
    (1056, 8192, 256, 128, 4),
]


@pytest.mark.parametrize("m,n,k,tile_n,waves", _SM120_SWAP_AB_ROWS)
@pytest.mark.parametrize("scale_major_mode", ["MN", "K"])
def test_fp8_groupwise_gemm_sm120_swap_ab_two_wave(
    m, n, k, tile_n, waves, scale_major_mode
):
    """A two-wave grid of the 64-wide tile through the Stream-K scheduler whole, at a k that
    leaves it a split to make, and the 128x128 tile above the widest cutoff: every row matches
    the dequantized reference and repeats bit for bit."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] != 12:
        pytest.skip("The swap-AB tiles and their Stream-K schedule are SM120/121 only.")
    num_sms = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    _, tile_waves = _sm120_tile_grid(m, n, tile_n, num_sms)
    _, baseline_waves = _sm120_tile_grid(m, n, 128, num_sms)
    if tile_waves != waves or tile_waves > baseline_waves:
        pytest.skip(
            f"The {tile_n}-wide tile runs in {tile_waves} waves on {num_sms} SMs,"
            f" not {waves} within the 128x128 tile's {baseline_waves}."
        )
    torch.random.manual_seed(0)
    num_repeats = 1000
    tile_size = 128
    out_dtype = torch.bfloat16

    a_val = torch.randn((m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn((n, k), dtype=torch.float, device="cuda") / math.sqrt(k)

    if scale_major_mode == "K":
        a_scale_shape = (m, k // tile_size)
        b_scale_shape = (n // tile_size, k // tile_size)
    else:
        a_scale_shape = (k // tile_size, m)
        b_scale_shape = (k // tile_size, n // tile_size)
    a_tile_shape = (1, tile_size)
    b_tile_shape = (tile_size, tile_size)

    a_fp8, a_scale = quantize_fp8(a_val, a_scale_shape, a_tile_shape, scale_major_mode)
    b_fp8, b_scale = quantize_fp8(b_val, b_scale_shape, b_tile_shape, scale_major_mode)

    a_dequant = dequantize_fp8(a_fp8, a_scale, scale_major_mode)
    b_dequant = dequantize_fp8(b_fp8, b_scale, scale_major_mode)
    ref_c = einsum(a_dequant, b_dequant, "m k, n k -> m n").to(out_dtype)

    c = gemm_fp8_nt_groupwise(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        scale_major_mode,
        out_dtype=out_dtype,
        backend="cutlass",
    )
    torch.testing.assert_close(c, ref_c, atol=1e-2, rtol=1e-2)

    num_mismatched_repeats = torch.zeros((), dtype=torch.int64, device="cuda")
    for _ in range(num_repeats):
        c_repeat = gemm_fp8_nt_groupwise(
            a_fp8,
            b_fp8,
            a_scale,
            b_scale,
            scale_major_mode,
            out_dtype=out_dtype,
            backend="cutlass",
        )
        num_mismatched_repeats += (c_repeat != c).any()
    assert num_mismatched_repeats.item() == 0


@pytest.mark.parametrize("scale_major_mode", ["MN", "K"])
def test_fp8_groupwise_gemm_sm120_tile_selection_cuda_graph(scale_major_mode):
    """m = 96 queries the device's SM count on every launch, so that query has to be legal inside
    CUDA graph capture: a decode graph is how an inference engine reaches this kernel."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] != 12:
        pytest.skip("The swap-AB tile selection is SM120/121 only.")
    torch.random.manual_seed(0)
    m, n, k = 96, 4096, 1024
    tile_size = 128
    out_dtype = torch.bfloat16

    a_val = torch.randn((m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn((n, k), dtype=torch.float, device="cuda") / math.sqrt(k)

    if scale_major_mode == "K":
        a_scale_shape = (m, k // tile_size)
        b_scale_shape = (n // tile_size, k // tile_size)
    else:
        a_scale_shape = (k // tile_size, m)
        b_scale_shape = (k // tile_size, n // tile_size)
    a_tile_shape = (1, tile_size)
    b_tile_shape = (tile_size, tile_size)

    a_fp8, a_scale = quantize_fp8(a_val, a_scale_shape, a_tile_shape, scale_major_mode)
    b_fp8, b_scale = quantize_fp8(b_val, b_scale_shape, b_tile_shape, scale_major_mode)

    a_dequant = dequantize_fp8(a_fp8, a_scale, scale_major_mode)
    b_dequant = dequantize_fp8(b_fp8, b_scale, scale_major_mode)
    ref_c = einsum(a_dequant, b_dequant, "m k, n k -> m n").to(out_dtype)

    c = gemm_fp8_nt_groupwise(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        scale_major_mode,
        out_dtype=out_dtype,
        backend="cutlass",
    )
    torch.testing.assert_close(c, ref_c, atol=1e-2, rtol=1e-2)

    c_graph = torch.empty((m, n), dtype=out_dtype, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # The warm-up keeps the module build and the workspace allocation off the capture.
        gemm_fp8_nt_groupwise(
            a_fp8,
            b_fp8,
            a_scale,
            b_scale,
            scale_major_mode,
            out=c_graph,
            backend="cutlass",
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gemm_fp8_nt_groupwise(
                a_fp8,
                b_fp8,
                a_scale,
                b_scale,
                scale_major_mode,
                out=c_graph,
                backend="cutlass",
            )
    torch.cuda.current_stream().wait_stream(stream)

    for _ in range(2):
        c_graph.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(c_graph, ref_c, atol=1e-2, rtol=1e-2)


def _groupwise_group_gemm_regular(axes):
    backend_axis, m_axis, n_axis, k_axis, group_axis, mode_axis, dtype_axis = axes
    cases = []
    for backend in backend_axis:
        if backend == "cutile":
            # (n, k) stay coupled as in _CUTILE_GROUP_GEMM_SHAPES.
            nk_axis = sorted({(s[1], s[2]) for s in _CUTILE_GROUP_GEMM_SHAPES})
            sub = [
                (m, nk[0], nk[1], g, "K", dtype)
                for m, nk, g, dtype in pairwise_product_cases(
                    [
                        sorted({s[0] for s in _CUTILE_GROUP_GEMM_SHAPES}),
                        nk_axis,
                        sorted({s[3] for s in _CUTILE_GROUP_GEMM_SHAPES}),
                        dtype_axis,
                    ]
                )
            ]
        else:
            sub = pairwise_product_cases(
                [m_axis, n_axis, k_axis, group_axis, mode_axis, dtype_axis]
            )
        cases += [(backend, *case) for case in sub]
    return cases


@parametrize_product(
    {
        "backend": ["trtllm", "cutile"],
        "m": [4, 128, 256, 512, 4096, 8192],
        "n": [128, 256, 512, 4096, 8192],
        "k": [128, 256, 512, 4096, 8192],
        "group_size": [1, 2, 4, 8],
        "scale_major_mode": ["MN", "K"],
        "out_dtype": [torch.bfloat16],
    },
    regular=_groupwise_group_gemm_regular,
)
def test_fp8_groupwise_group_gemm(
    m,
    n,
    k,
    group_size,
    scale_major_mode,
    out_dtype,
    backend,
):
    """Grouped FP8 groupwise GEMM must match the reference across group sizes and scale modes."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if group_size > 1 and compute_capability[0] in [
        12,
    ]:
        pytest.skip(
            "group_gemm_fp8_nt_groupwise has correctness issues for num_groups > 1 on SM120/121"
        )
    if compute_capability[0] not in [8, 10, 12]:
        pytest.skip(
            "group_gemm_fp8_nt_groupwise is only supported on SM100/103/107, and SM120/121 GPUs."
        )
    if backend == "cutile":
        # cuTile group GEMM backend (added in #3426); mirror the capability
        # guards used by test_fp8_groupwise_gemm's cuTile branch.
        if compute_capability[0] not in [8, 10, 11, 12]:
            pytest.skip(
                "group_gemm_fp8_nt_groupwise cuTile backend requires SM100+ GPUs."
            )
        if scale_major_mode != "K":
            pytest.skip(
                "group_gemm_fp8_nt_groupwise cuTile backend supports scale_major_mode='K' only."
            )
        if not is_cuda_tile_available():
            pytest.skip(
                "cuda-tile / tileiras compiler not available in this environment."
            )
        if (m, n, k, group_size) not in _CUTILE_GROUP_GEMM_SHAPES:
            pytest.skip("cuTile: reduced shape grid (one tileiras JIT per shape)")
    torch.random.manual_seed(0)
    tile_size = 128

    a_val = torch.randn((group_size * m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn(
        (group_size, n, k), dtype=torch.float, device="cuda"
    ) / math.sqrt(k)

    if scale_major_mode == "K":
        a_scale_shape = (group_size * m, k // tile_size)
        b_scale_shape = (group_size, n // tile_size, k // tile_size)
    else:
        a_scale_shape = (k // tile_size, m * group_size)
        b_scale_shape = (group_size, k // tile_size, n // tile_size)
    a_tile_shape = (1, tile_size)
    b_tile_shape = (1, tile_size, tile_size)

    a_fp8, a_scale = quantize_fp8(a_val, a_scale_shape, a_tile_shape, scale_major_mode)
    b_fp8, b_scale = quantize_fp8(b_val, b_scale_shape, b_tile_shape, scale_major_mode)

    a_dequant = dequantize_fp8(a_fp8, a_scale, scale_major_mode)
    b_dequant = dequantize_fp8(b_fp8, b_scale, scale_major_mode)

    m_indptr = torch.arange(0, group_size + 1, dtype=torch.int32, device="cuda") * m

    out = group_gemm_fp8_nt_groupwise(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        m_indptr,
        scale_major_mode=scale_major_mode,
        out_dtype=out_dtype,
        backend=backend,
    )
    ref_c = (
        einsum(
            a_dequant.view((group_size, m, k)),
            b_dequant,
            "b m k, b n k -> b m n",
        )
        .view((group_size * m, n))
        .to(out_dtype)
    )
    torch.testing.assert_close(out, ref_c, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "m,n,k,group_size",
    [
        (128, 192, 384, 2),
        (128, 384, 192, 2),
        (128, 192, 192, 4),
        (4, 64, 256, 2),
    ],
)
@pytest.mark.parametrize("scale_major_mode", ["MN", "K"])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16])
def test_fp8_groupwise_group_gemm_partial_tiles(
    m,
    n,
    k,
    group_size,
    scale_major_mode,
    out_dtype,
):
    """Grouped FP8 groupwise GEMM with partial N/K tiles across multiple groups (SM100)."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] != 10:
        pytest.skip(
            "Multi-group partial-tile group_gemm_fp8_nt_groupwise test targets SM100 GPUs."
        )
    torch.random.manual_seed(0)
    tile_size = 128

    a_val = torch.randn((group_size * m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn(
        (group_size, n, k), dtype=torch.float, device="cuda"
    ) / math.sqrt(k)

    n_scales = (n + tile_size - 1) // tile_size
    k_scales = (k + tile_size - 1) // tile_size
    if scale_major_mode == "K":
        a_scale_shape = (group_size * m, k_scales)
        b_scale_shape = (group_size, n_scales, k_scales)
    else:
        a_scale_shape = (k_scales, m * group_size)
        b_scale_shape = (group_size, k_scales, n_scales)
    a_tile_shape = (1, tile_size)
    b_tile_shape = (1, tile_size, tile_size)

    a_fp8, a_scale = quantize_fp8(a_val, a_scale_shape, a_tile_shape, scale_major_mode)
    b_fp8, b_scale = quantize_fp8(b_val, b_scale_shape, b_tile_shape, scale_major_mode)

    a_dequant = dequantize_fp8(a_fp8, a_scale, scale_major_mode, a_tile_shape)
    b_dequant = dequantize_fp8(b_fp8, b_scale, scale_major_mode, b_tile_shape)

    m_indptr = torch.arange(0, group_size + 1, dtype=torch.int32, device="cuda") * m

    out = group_gemm_fp8_nt_groupwise(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        m_indptr,
        scale_major_mode=scale_major_mode,
        out_dtype=out_dtype,
        backend="trtllm",
    )
    ref_c = (
        einsum(
            a_dequant.view((group_size, m, k)),
            b_dequant,
            "b m k, b n k -> b m n",
        )
        .view((group_size * m, n))
        .to(out_dtype)
    )
    torch.testing.assert_close(out, ref_c, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("out_dtype", [torch.bfloat16])
def test_fp8_groupwise_group_gemm_mn_major_m128_granularity(out_dtype):
    """Regression test for MN-major M=128 scale granularity extent in group GEMM (SM100/SM120)."""
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [10, 12]:
        pytest.skip(
            "group_gemm_fp8_nt_groupwise with scale_granularity_mnk=(128, 128, 128) "
            "targets SM100/SM120 GPUs."
        )
    torch.random.manual_seed(0)
    group_size, m, n, k = 1, 256, 128, 256
    tile_size = 128
    scale_major_mode = "MN"
    scale_granularity_mnk = (tile_size, tile_size, tile_size)

    a_val = torch.randn((group_size * m, k), dtype=torch.float, device="cuda")
    # Use distinct magnitudes across K and M tiles so K-tile scale indexing and
    # SFA.size(1) * scale_granularity_m bounds are both exercised.
    a_val[:, :tile_size] *= 0.5
    a_val[:, tile_size:] *= 4.0
    a_val[:tile_size, :] *= 1.0
    a_val[tile_size:, :] *= 2.0

    b_val = torch.randn(
        (group_size, n, k), dtype=torch.float, device="cuda"
    ) / math.sqrt(k)
    b_val[:, :, tile_size:] *= 2.0

    m_scales = (m * group_size + tile_size - 1) // tile_size
    n_scales = (n + tile_size - 1) // tile_size
    k_scales = (k + tile_size - 1) // tile_size
    a_scale_shape = (k_scales, m_scales)
    b_scale_shape = (group_size, k_scales, n_scales)
    a_tile_shape = (tile_size, tile_size)
    b_tile_shape = (1, tile_size, tile_size)

    a_fp8, a_scale = quantize_fp8(a_val, a_scale_shape, a_tile_shape, scale_major_mode)
    b_fp8, b_scale = quantize_fp8(b_val, b_scale_shape, b_tile_shape, scale_major_mode)
    assert not torch.allclose(a_scale[0], a_scale[1])

    a_dequant = dequantize_fp8(a_fp8, a_scale, scale_major_mode, a_tile_shape)
    b_dequant = dequantize_fp8(b_fp8, b_scale, scale_major_mode, b_tile_shape)

    m_indptr = torch.arange(0, group_size + 1, dtype=torch.int32, device="cuda") * m

    out = group_gemm_fp8_nt_groupwise(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        m_indptr,
        scale_granularity_mnk=scale_granularity_mnk,
        scale_major_mode=scale_major_mode,
        out_dtype=out_dtype,
        backend="trtllm",
    )
    ref_c = (
        einsum(
            a_dequant.view((group_size, m, k)),
            b_dequant,
            "b m k, b n k -> b m n",
        )
        .view((group_size * m, n))
        .to(out_dtype)
    )
    torch.testing.assert_close(out, ref_c, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("segment_alignment", [128, 256])
@pytest.mark.parametrize("m", [256, 512])
@pytest.mark.parametrize("n", [256])
@pytest.mark.parametrize("k", [256])
@pytest.mark.parametrize("group_size", [4])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16])
def test_fp8_groupwise_group_gemm_cutile_tma_fast_path(
    m,
    n,
    k,
    group_size,
    segment_alignment,
    out_dtype,
):
    """cuTile group GEMM: exercise the ``segment_alignment>=128`` aligned-segment TMA path.

    ``group_gemm_fp8_nt_groupwise(backend="cutile")`` uses the gather kernel for the
    default ``segment_alignment=1`` and only takes the faster aligned-segment TMA
    path (which dispatches into ``ragged_block_scaled_bmm``) when the caller
    guarantees ``segment_alignment`` is a multiple of 128 AND ``block_n == block_k``
    AND ``K % block_k == 0`` (see ``gemm_fp8_nt_groupwise_cutile.py``). Every other
    group-GEMM test leaves ``segment_alignment`` at its default, so that branch had
    no coverage. Equal groups of ``m`` rows (``m`` a multiple of
    ``segment_alignment``) make every ``m_indptr`` offset ``segment_alignment``-
    aligned, satisfying the fast path's caller contract.
    """
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [8, 10, 11, 12]:
        pytest.skip("group_gemm_fp8_nt_groupwise cuTile backend requires SM100+ GPUs.")
    if group_size > 1 and compute_capability[0] == 12:
        # Public-op validator raises for num_groups > 1 on SM120/121; mirror the
        # skip in test_fp8_groupwise_group_gemm so this errors nowhere.
        pytest.skip(
            "group_gemm_fp8_nt_groupwise has correctness issues for num_groups > 1 on SM120/121"
        )
    if not is_cuda_tile_available():
        pytest.skip("cuda-tile / tileiras compiler not available in this environment.")
    # Offsets are i*m; they are segment_alignment-aligned iff m is. Guard the
    # contract so a mismatched parametrization can never silently miscompile.
    assert m % segment_alignment == 0

    torch.random.manual_seed(0)
    tile_size = 128
    scale_major_mode = "K"  # cuTile group GEMM supports K-major scales only.

    a_val = torch.randn((group_size * m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn(
        (group_size, n, k), dtype=torch.float, device="cuda"
    ) / math.sqrt(k)

    a_scale_shape = (group_size * m, k // tile_size)
    b_scale_shape = (group_size, n // tile_size, k // tile_size)
    a_tile_shape = (1, tile_size)
    b_tile_shape = (1, tile_size, tile_size)

    a_fp8, a_scale = quantize_fp8(a_val, a_scale_shape, a_tile_shape, scale_major_mode)
    b_fp8, b_scale = quantize_fp8(b_val, b_scale_shape, b_tile_shape, scale_major_mode)

    a_dequant = dequantize_fp8(a_fp8, a_scale, scale_major_mode)
    b_dequant = dequantize_fp8(b_fp8, b_scale, scale_major_mode)

    m_indptr = torch.arange(0, group_size + 1, dtype=torch.int32, device="cuda") * m

    out = group_gemm_fp8_nt_groupwise(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        m_indptr,
        scale_major_mode=scale_major_mode,
        out_dtype=out_dtype,
        backend="cutile",
        segment_alignment=segment_alignment,
    )
    ref_c = (
        einsum(
            a_dequant.view((group_size, m, k)),
            b_dequant,
            "b m k, b n k -> b m n",
        )
        .view((group_size * m, n))
        .to(out_dtype)
    )
    torch.testing.assert_close(out, ref_c, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("backend", ["trtllm", "cutile"])
@pytest.mark.parametrize(
    "seg_sizes",
    [
        (128, 0, 4, 256),  # zero-length group in the middle
        (0, 256, 128, 4),  # zero-length leading group
        (4, 128, 256, 0),  # zero-length trailing group
        (300, 0, 260, 500),  # avg >= 256: cuTile BLOCK_M=128 partial tiles spill
    ],
)
@pytest.mark.parametrize("n", [256])
@pytest.mark.parametrize("k", [256])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16])
def test_fp8_groupwise_group_gemm_uneven_segments(
    seg_sizes,
    n,
    k,
    out_dtype,
    backend,
):
    """Grouped FP8 GEMM with non-uniform + zero-length groups.

    Every other group-GEMM test builds equal-size groups via
    ``m_indptr = arange(0, group_size+1) * m``, so the persistent-kernel
    rewrite's uneven / zero-length segment handling is untested. Here the group
    sizes differ and one group is empty (at the front, middle, and back across
    parametrizations). The reference is a per-group loop because rows can no
    longer be reshaped to ``(group_size, m, k)``; the empty group contributes no
    output rows.
    """
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    group_size = len(seg_sizes)
    if group_size > 1 and compute_capability[0] == 12:
        pytest.skip(
            "group_gemm_fp8_nt_groupwise has correctness issues for num_groups > 1 on SM120/121"
        )
    if compute_capability[0] not in [8, 10, 12]:
        pytest.skip(
            "group_gemm_fp8_nt_groupwise is only supported on SM100/103/107, and SM120/121 GPUs."
        )
    if backend == "cutile":
        if compute_capability[0] not in [8, 10, 11, 12]:
            pytest.skip(
                "group_gemm_fp8_nt_groupwise cuTile backend requires SM100+ GPUs."
            )
        if not is_cuda_tile_available():
            pytest.skip(
                "cuda-tile / tileiras compiler not available in this environment."
            )

    torch.random.manual_seed(0)
    tile_size = 128
    # cuTile group GEMM supports K-major scales only; use K for both backends so
    # the two paths are compared on identical inputs.
    scale_major_mode = "K"
    total_m = sum(seg_sizes)

    a_val = torch.randn((total_m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn(
        (group_size, n, k), dtype=torch.float, device="cuda"
    ) / math.sqrt(k)

    a_scale_shape = (total_m, k // tile_size)
    b_scale_shape = (group_size, n // tile_size, k // tile_size)
    a_tile_shape = (1, tile_size)
    b_tile_shape = (1, tile_size, tile_size)

    a_fp8, a_scale = quantize_fp8(a_val, a_scale_shape, a_tile_shape, scale_major_mode)
    b_fp8, b_scale = quantize_fp8(b_val, b_scale_shape, b_tile_shape, scale_major_mode)

    a_dequant = dequantize_fp8(a_fp8, a_scale, scale_major_mode)
    b_dequant = dequantize_fp8(b_fp8, b_scale, scale_major_mode)

    # Prefix-sum the (non-uniform) segment sizes into the m_indptr the op expects.
    offs = [0]
    for s in seg_sizes:
        offs.append(offs[-1] + s)
    m_indptr = torch.tensor(offs, dtype=torch.int32, device="cuda")

    out = group_gemm_fp8_nt_groupwise(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        m_indptr,
        scale_major_mode=scale_major_mode,
        out_dtype=out_dtype,
        backend=backend,
    )

    ref_c = torch.empty((total_m, n), dtype=out_dtype, device="cuda")
    for g in range(group_size):
        start, end = offs[g], offs[g + 1]
        if end == start:
            continue  # empty group -> no rows to fill
        ref_c[start:end] = einsum(
            a_dequant[start:end], b_dequant[g], "m k, n k -> m n"
        ).to(out_dtype)
    torch.testing.assert_close(out, ref_c, atol=1e-2, rtol=1e-2)


@parametrize_product(
    {
        "m": [128, 256, 512, 1024],
        "nk": [(128, 512), (512, 128), (4096, 7168), (7168, 2048)],
        "group_size": [1, 4, 8, 64, 128, 256],
        "out_dtype": [torch.bfloat16],
    },
    # Only m // group_size >= 128 does any work; the regular lane keeps every
    # such (m, group_size) pair and every (n, k).
    regular=[
        (128, (128, 512), 1, torch.bfloat16),
        (256, (512, 128), 1, torch.bfloat16),
        (512, (4096, 7168), 1, torch.bfloat16),
        (512, (7168, 2048), 4, torch.bfloat16),
        (1024, (7168, 2048), 1, torch.bfloat16),
        (1024, (128, 512), 4, torch.bfloat16),
        (1024, (4096, 7168), 8, torch.bfloat16),
        (1024, (512, 128), 8, torch.bfloat16),
    ],
)
def test_fp8_groupwise_group_deepgemm(
    m,
    nk,
    group_size,
    out_dtype,
):
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [8, 10]:
        pytest.skip(
            "group_deepgemm_fp8_nt_groupwise is only supported on SM100, SM103, SM107 in trtllm backend."
        )
    torch.random.manual_seed(0)
    m_per_group = m // group_size
    if m_per_group < 128:
        return
    n, k = nk
    a = torch.randn((m, k), device="cuda", dtype=torch.float32)
    b = torch.randn((group_size, n, k), device="cuda", dtype=torch.float32)
    m_indptr = torch.empty((m,), device="cuda", dtype=torch.int32)
    a_fp8, a_scale = quantize_fp8(a, (m, k // 128), (1, 128), "K")
    b_fp8, b_scale = quantize_fp8(
        b, (group_size, n // 128, k // 128), (1, 128, 128), "K"
    )
    a_dequant = dequantize_fp8(a_fp8, a_scale, "K")
    b_dequant = dequantize_fp8(b_fp8, b_scale, "K")

    ref = torch.empty((m, n), device="cuda", dtype=out_dtype)

    for i in range(group_size):
        r = slice(i * m_per_group, (i + 1) * m_per_group)
        m_indptr[r] = i
        ref[r] = a_dequant[r] @ b_dequant[i].t()

    out = group_deepgemm_fp8_nt_groupwise(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        m_indptr,
        out_dtype=out_dtype,
    )
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


_SM100_CUTE = [(10, 0), (10, 3), (10, 7)]  # SM8x runs its own kernel instead


def _assert_fp8_groupwise_group_cute_dsl(
    group_counts, n, k, use_non_default_stream=False, use_out=False
):
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] != 8 and compute_capability not in _SM100_CUTE:
        pytest.skip(
            "The contiguous grouped CuTe-DSL kernel requires SM100, SM103 or SM107"
        )
    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available")

    torch.random.manual_seed(0)
    group_counts = torch.tensor(group_counts, device="cuda")
    group_size = group_counts.numel()
    m = int(group_counts.sum())

    a = torch.randn((m, k), device="cuda", dtype=torch.float32)
    b = torch.randn((group_size, n, k), device="cuda", dtype=torch.float32)
    m_indices = torch.repeat_interleave(
        torch.arange(group_size, device="cuda", dtype=torch.int32), group_counts
    )
    a_fp8, a_scale = quantize_fp8(a, (m, k // 128), (1, 128), "K")
    b_fp8, b_scale = quantize_fp8(
        b, (group_size, n // 128, k // 128), (1, 128, 128), "K"
    )

    a_dequant = dequantize_fp8(a_fp8, a_scale, "K")
    b_dequant = dequantize_fp8(b_fp8, b_scale, "K")
    ref = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    row_start = 0
    for group, group_count in enumerate(group_counts.tolist()):
        row_end = row_start + group_count
        ref[row_start:row_end] = (
            a_dequant[row_start:row_end] @ b_dequant[group].t()
        ).to(torch.bfloat16)
        row_start = row_end

    output = torch.empty_like(ref) if use_out else None
    if use_non_default_stream:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        stream_context = torch.cuda.stream(stream)
    else:
        stream = torch.cuda.current_stream()
        stream_context = torch.cuda.stream(stream)
    with stream_context:
        out = group_gemm_fp8_nt_groupwise_contiguous(
            a_fp8,
            b_fp8,
            a_scale,
            b_scale,
            m_indices,
            out=output,
            validate_indices=True,
        )
        if use_out:
            assert out is output
    stream.synchronize()

    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("n,k", [(256, 128), (256, 4096)])
@pytest.mark.parametrize("use_out", [False, True])
def test_fp8_groupwise_group_cute_dsl_current_stream(n, k, use_out):
    _assert_fp8_groupwise_group_cute_dsl(
        [128, 256, 128, 256], n, k, use_non_default_stream=True, use_out=use_out
    )


@pytest.mark.parametrize(
    "group_counts,n,k",
    [
        ([1], 128, 128),
        ([64], 256, 384),
        ([128, 1], 384, 1024),
        ([128, 64], 128, 128),
        ([0, 128, 1], 256, 384),
        ([128, 128, 1, 0], 256, 1024),
    ],
)
@pytest.mark.parametrize("use_out", [False, True])
def test_fp8_groupwise_group_cute_dsl_partial_final_m(group_counts, n, k, use_out):
    _assert_fp8_groupwise_group_cute_dsl(group_counts, n, k, use_out=use_out)


def _require_grouped_cute_dsl(device="cuda", sm100_only=False):
    """Skip unsupported environments before importing the optional kernel."""
    cc = get_compute_capability(torch.device(device))
    if cc not in _SM100_CUTE and (sm100_only or cc[0] != 8):
        pytest.skip("Requires SM100, SM103 or SM107")
    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available")


def _grouped_cute_dsl_inputs(m=256, n=128, k=128, device="cuda"):
    """Small inputs with two experts and unit scales for integration tests."""
    _require_grouped_cute_dsl(device)
    a = torch.randn(m, k, device=device).to(torch.float8_e4m3fn)
    b = torch.randn(2, n, k, device=device).to(torch.float8_e4m3fn)
    a_scale = torch.ones(m, k // 128, device=device)
    b_scale = torch.ones(2, n // 128, k // 128, device=device)
    indices = (torch.arange(m, device=device) >= 128).to(torch.int32)
    return a, b, a_scale, b_scale, indices


@pytest.mark.parametrize("backend", ["deepgemm", "cute_dsl"])
@pytest.mark.parametrize("use_out", [False, True])
def test_grouped_cute_dsl_empty(backend, use_out):
    inputs = _grouped_cute_dsl_inputs(m=0)
    supplied = torch.empty(0, 128, dtype=torch.bfloat16, device="cuda")
    api = (
        group_deepgemm_fp8_nt_groupwise
        if backend == "deepgemm"
        else group_gemm_fp8_nt_groupwise_contiguous
    )
    kwargs = {} if backend == "deepgemm" else {"validate_indices": True}
    out = api(
        *inputs,
        out=supplied if use_out else None,
        **kwargs,
    )
    assert out.shape == (0, 128)
    if use_out:
        assert out is supplied


@pytest.mark.parametrize(
    "case,match",
    [
        ("negative", "0 <= index"),
        ("too_large", "0 <= index"),
        ("unsorted", "sorted"),
        ("mid_tile", "aligned to 128"),
    ],
)
def test_grouped_cute_dsl_rejects_indices(case, match):
    inputs = _grouped_cute_dsl_inputs()
    indices = inputs[-1]
    if case == "negative":
        indices[0] = -1
    elif case == "too_large":
        indices[-1] = 2
    elif case == "unsorted":
        indices[:128], indices[128:] = 1, 0
    else:
        indices[64:] = 1
    with pytest.raises(ValueError, match=match):
        group_gemm_fp8_nt_groupwise_contiguous(*inputs, validate_indices=True)


@pytest.mark.parametrize(
    "case,match",
    [
        ("n", "multiple of 128"),
        ("k", "multiple of 128"),
        ("scale_shape", "a_scale.shape"),
        ("scale_dtype", "torch.float32"),
        ("noncontiguous", "contiguous"),
        ("alignment", "16-byte aligned"),
        ("index_shape", "one-dimensional"),
        ("device", "same CUDA device"),
        ("output_dtype", "bfloat16"),
        ("granularity", "scale_granularity_mnk"),
        ("a_rank", "shape"),
        ("b_rank", "shape"),
        ("a_dtype", "float8_e4m3fn"),
        ("b_dtype", "float8_e4m3fn"),
        ("k_mismatch", "same K"),
        ("index_dtype", "int32"),
        ("index_count", "one expert index per row"),
        ("output_shape", "out.shape"),
    ],
)
def test_grouped_cute_dsl_rejects_metadata(case, match):
    inputs = list(
        _grouped_cute_dsl_inputs(
            n=192 if case == "n" else 128, k=192 if case == "k" else 128
        )
    )
    kwargs = {}
    if case == "scale_shape":
        inputs[2] = torch.ones(256, 2, device="cuda")
    elif case == "scale_dtype":
        inputs[2] = inputs[2].half()
    elif case == "noncontiguous":
        inputs[2] = torch.ones(256, 2, device="cuda")[:, :1]
    elif case == "alignment":
        inputs[2] = torch.ones(257, device="cuda")[1:].view(256, 1)
    elif case == "index_shape":
        inputs[4] = inputs[4].view(256, 1)
    elif case == "device":
        inputs[2] = inputs[2].cpu()
    elif case == "output_dtype":
        kwargs["out_dtype"] = torch.float16
    elif case == "granularity":
        kwargs["scale_granularity_mnk"] = (1, 64, 128)
    elif case == "a_rank":
        inputs[0] = inputs[0].unsqueeze(0)
    elif case == "b_rank":
        inputs[1] = inputs[1][0]
    elif case == "a_dtype":
        inputs[0] = inputs[0].half()
    elif case == "b_dtype":
        inputs[1] = inputs[1].half()
    elif case == "k_mismatch":
        inputs[1] = inputs[1][..., :64].contiguous()
    elif case == "index_dtype":
        inputs[4] = inputs[4].long()
    elif case == "index_count":
        inputs[4] = inputs[4][:-1]
    elif case == "output_shape":
        kwargs["out"] = torch.empty(256, 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=match):
        group_gemm_fp8_nt_groupwise_contiguous(*inputs, **kwargs)


@pytest.mark.parametrize(
    "api",
    [
        group_deepgemm_fp8_nt_groupwise,
        group_gemm_fp8_nt_groupwise_contiguous,
    ],
)
@pytest.mark.parametrize("skip_check", [False, True])
def test_grouped_cute_dsl_has_no_backend_selector(api, skip_check):
    inputs = _grouped_cute_dsl_inputs()
    with pytest.raises(TypeError, match="unexpected keyword argument 'backend'"):
        api(*inputs, backend="auto", skip_check=skip_check)


def test_grouped_cute_dsl_requires_package(monkeypatch):
    import flashinfer.gemm.gemm_base as gb

    inputs = _grouped_cute_dsl_inputs()
    monkeypatch.setattr(gb, "CUTE_DSL_AVAILABLE", False)
    with pytest.raises(ValueError, match="requires nvidia-cutlass-dsl"):
        group_gemm_fp8_nt_groupwise_contiguous(*inputs)


def test_grouped_cute_dsl_requires_arch(monkeypatch):
    import flashinfer.gemm.gemm_base as gb

    _require_grouped_cute_dsl(sm100_only=True)
    inputs = _grouped_cute_dsl_inputs()
    checked = []

    def reject(device):
        checked.append(device)
        raise ValueError("installed DSL cannot compile this architecture")

    monkeypatch.setattr(gb, "_check_cute_dsl_arch", reject)
    with pytest.raises(ValueError, match="cannot compile this architecture"):
        group_gemm_fp8_nt_groupwise_contiguous(*inputs)
    assert checked == [inputs[0].device]


def test_grouped_cute_dsl_graph():
    """Opt-in value checks run before capture; normal execution can be replayed."""
    inputs = _grouped_cute_dsl_inputs()
    out = torch.empty(256, 128, dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        group_gemm_fp8_nt_groupwise_contiguous(*inputs, out=out, validate_indices=True)
    stream.synchronize()
    expected = out.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        with pytest.raises(
            ValueError, match="validate routing before CUDA graph capture"
        ):
            group_gemm_fp8_nt_groupwise_contiguous(
                *inputs, out=out, validate_indices=True
            )
        group_gemm_fp8_nt_groupwise_contiguous(*inputs, out=out)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("k", [128, 4096])
def test_grouped_cute_dsl_launch_stream(monkeypatch, k):
    """Observe the actual DSL launch stream after warming compilation."""
    _require_grouped_cute_dsl(sm100_only=True)
    inputs = _grouped_cute_dsl_inputs(k=k)
    import flashinfer.gemm.kernels.grouped_gemm_contiguous_blackwell as mod

    group_gemm_fp8_nt_groupwise_contiguous(*inputs)
    torch.cuda.synchronize()
    key = (inputs[0].device.index, True, 128, k, 2)
    compiled = mod._COMPILED[key]
    launched = []

    def record_launch(*args):
        launched.append(int(args[-1]))
        return compiled(*args)

    monkeypatch.setitem(mod._COMPILED, key, record_launch)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out = group_gemm_fp8_nt_groupwise_contiguous(*inputs)
    stream.synchronize()
    assert launched == [stream.cuda_stream]
    ref = torch.cat(
        [
            inputs[0][:128].float() @ inputs[1][0].float().T,
            inputs[0][128:].float() @ inputs[1][1].float().T,
        ]
    ).bfloat16()
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


@pytest.mark.gpu_resources(count=2)
def test_grouped_cute_dsl_noncurrent_device(monkeypatch):
    """Compile and launch on the input device, preserving the caller's context."""
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires two CUDA devices")
    initial = torch.cuda.current_device()
    target = (initial + 1) % torch.cuda.device_count()
    _require_grouped_cute_dsl(device=f"cuda:{target}", sm100_only=True)
    inputs = _grouped_cute_dsl_inputs(m=257, device=f"cuda:{target}")
    import flashinfer.gemm.kernels.grouped_gemm_contiguous_blackwell as mod

    key = (target, False, 128, 128, 2)
    monkeypatch.delitem(mod._COMPILED, key, raising=False)
    compiled_on = []
    compile_fn = mod.cute.compile

    def record_compile(*args, **kwargs):
        compiled_on.append(torch.cuda.current_device())
        return compile_fn(*args, **kwargs)

    monkeypatch.setattr(mod.cute, "compile", record_compile)
    out = group_gemm_fp8_nt_groupwise_contiguous(*inputs)
    torch.cuda.synchronize(target)
    # HardwareInfo may compile an occupancy probe in addition to the GEMM.
    assert compiled_on and set(compiled_on) == {target}
    assert torch.cuda.current_device() == initial
    ref = torch.cat(
        [
            inputs[0][:128].float() @ inputs[1][0].float().T,
            inputs[0][128:].float() @ inputs[1][1].float().T,
        ]
    ).bfloat16()
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("n,k", [(128, 128), (256, 128), (128, 384), (256, 4096)])
@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_grouped_cute_dsl_reuses_m_specializations(monkeypatch, n, k, groups, reverse):
    """Reuse aligned/tail artifacts across growth, shrinkage and singleton M."""
    _require_grouped_cute_dsl(sm100_only=True)
    import flashinfer.gemm.kernels.grouped_gemm_contiguous_blackwell as mod

    monkeypatch.setattr(mod, "_COMPILED", {})
    compile_fn = mod.cute.compile
    builds = []

    def record_compile(kernel, *args, **kwargs):
        if isinstance(kernel, mod.BlockwiseContiguousGroupedGemmKernel):
            builds.append(kernel)
        return compile_fn(kernel, *args, **kwargs)

    monkeypatch.setattr(mod.cute, "compile", record_compile)
    sizes = [1, 65, 129, 257, 513, 128, 256, 384, 512, 127, 1, 256]
    if reverse:
        sizes.reverse()
    for m in sizes:
        inputs = list(_grouped_cute_dsl_inputs(m=m, n=n, k=k))
        if groups == 1:
            inputs[1] = inputs[1][:1]
            inputs[3] = inputs[3][:1]
            inputs[4].zero_()
        out = group_gemm_fp8_nt_groupwise_contiguous(*inputs, validate_indices=True)
        if groups == 1:
            ref = (inputs[0].float() @ inputs[1][0].float().T).bfloat16()
        else:
            ref = torch.cat(
                [
                    inputs[0][:128].float() @ inputs[1][0].float().T,
                    inputs[0][128:].float() @ inputs[1][1].float().T,
                ]
            ).bfloat16()
        torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)
    assert len(builds) == 2
    assert len(mod._COMPILED) == 2


@pytest.mark.parametrize("k", [128, 4096])
def test_grouped_cute_dsl_concurrent_cache_miss(monkeypatch, k):
    """Two callers observing the same cold key compile once and both run correctly."""
    from concurrent.futures import ThreadPoolExecutor
    import threading

    _require_grouped_cute_dsl(sm100_only=True)
    inputs = _grouped_cute_dsl_inputs(k=k)
    import flashinfer.gemm.kernels.grouped_gemm_contiguous_blackwell as mod

    producer = torch.cuda.current_stream()
    initial_lookups = threading.Barrier(2, timeout=60)
    local = threading.local()

    class ConcurrentMissCache(dict):
        def get(self, key, default=None):
            value = super().get(key, default)
            if not getattr(local, "looked_up", False):
                local.looked_up = True
                # Both callers see the missing entry before either can compile.
                initial_lookups.wait()
            return value

    monkeypatch.setattr(mod, "_COMPILED", ConcurrentMissCache())
    compile_fn = mod.cute.compile
    builds = []

    def record_compile(kernel, *args, **kwargs):
        if isinstance(kernel, mod.BlockwiseContiguousGroupedGemmKernel):
            builds.append(kernel)
        return compile_fn(kernel, *args, **kwargs)

    monkeypatch.setattr(mod.cute, "compile", record_compile)

    def call():
        with torch.cuda.device(inputs[0].device):
            stream = torch.cuda.Stream()
            stream.wait_stream(producer)
            with torch.cuda.stream(stream):
                out = group_gemm_fp8_nt_groupwise_contiguous(*inputs)
            stream.synchronize()
            return out

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(call) for _ in range(2)]
        outputs = [future.result(timeout=120) for future in futures]
    ref = torch.cat(
        [
            inputs[0][:128].float() @ inputs[1][0].float().T,
            inputs[0][128:].float() @ inputs[1][1].float().T,
        ]
    ).bfloat16()
    for out in outputs:
        torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)
    assert len(builds) == 1
    assert len(mod._COMPILED) == 1


def _batch_deepgemm_masked_regular(axes):
    m_axis, nk_axis, group_axis, dtype_axis, backend_axis = axes
    small_groups = [g for g in group_axis if g <= 8]
    cases = list(
        pairwise_product_cases(
            [m_axis, nk_axis, small_groups, dtype_axis, backend_axis]
        )
    )
    # The fp32 reference for many groups at a large (n, k) needs tens of GB;
    # the regular lane covers the large group counts at small (n, k) only.
    small_nk = [nk for nk in nk_axis if max(nk) <= 512]
    for i, g in enumerate(g for g in group_axis if g > 8):
        for j, backend in enumerate(backend_axis):
            cases.append(
                (
                    m_axis[(i + j) % len(m_axis)],
                    small_nk[(i + j) % len(small_nk)],
                    g,
                    dtype_axis[0],
                    backend,
                )
            )
    return cases


@parametrize_product(
    {
        "m": [128, 256, 512, 1024],
        "nk": [(128, 512), (512, 128), (4096, 7168), (7168, 2048)],
        "group_size": [1, 4, 8, 64, 128, 256],
        "out_dtype": [torch.bfloat16],
        "backend": ["deepgemm", "cake"],
    },
    regular=_batch_deepgemm_masked_regular,
)
def test_fp8_groupwise_batch_deepgemm_masked(
    m,
    nk,
    group_size,
    out_dtype,
    backend,
):
    compute_capability = get_compute_capability(torch.device(device="cuda"))
    if compute_capability[0] not in [8, 10]:
        pytest.skip(
            "batch_deepgemm_fp8_nt_groupwise is only supported on SM100, SM103, SM107."
        )
    cc = compute_capability[0] * 10 + compute_capability[1]
    if not batch_deepgemm_fp8_nt_groupwise.is_backend_supported(backend, cc):
        pytest.skip(
            f"batch_deepgemm_fp8_nt_groupwise backend {backend} does not support SM{cc}"
        )
    if backend == "cake":
        from flashinfer.gemm.cake_batch_deepgemm_fp8 import (
            is_batch_deepgemm_fp8_nt_groupwise_cake_available,
        )

        if not is_batch_deepgemm_fp8_nt_groupwise_cake_available(torch.device("cuda")):
            pytest.skip("no generated Cake batch DeepGEMM program for this device")
    torch.random.manual_seed(0)
    n, k = nk
    a = torch.randn((group_size, m, k), device="cuda", dtype=torch.float32)
    b = torch.randn((group_size, n, k), device="cuda", dtype=torch.float32)
    masked_m = torch.randint(0, m, (group_size,), device="cuda", dtype=torch.int32)

    a_fp8, a_scale = quantize_fp8(a, (group_size, m, k // 128), (1, 1, 128), "K")
    b_fp8, b_scale = quantize_fp8(
        b, (group_size, n // 128, k // 128), (1, 128, 128), "K"
    )

    a_dequant = dequantize_fp8(a_fp8, a_scale, "K")
    b_dequant = dequantize_fp8(b_fp8, b_scale, "K")
    ref = torch.einsum("bmk,bnk->bmn", a_dequant, b_dequant).to(out_dtype)

    expected_m = min(int(masked_m.float().mean()) + 1, m)

    out = batch_deepgemm_fp8_nt_groupwise(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        masked_m,
        expected_m,
        out_dtype=out_dtype,
        backend=backend,
    )
    for i in range(group_size):
        torch.testing.assert_close(
            out[i][: masked_m[i]], ref[i][: masked_m[i]], atol=3e-2, rtol=3e-2
        )


@pytest.mark.parametrize("m", [128, 512])
@pytest.mark.parametrize("n", [256, 4096])
@pytest.mark.parametrize("k", [256, 2048])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
def test_gemm_fp8_nt_groupwise_cutile_out_dtypes(m, n, k, out_dtype):
    """cuTile FP8 groupwise GEMM correctness across supported output dtypes.

    ``gemm_fp8_nt_groupwise`` (all backends) is contract-restricted to bf16 /
    fp16 output by ``_validate_fp8_output_dtype`` in ``gemm_base.py``, so we
    do not parametrize over fp32 here. The cuTile kernel itself supports
    fp32 store, but matching the function-level contract avoids divergence
    from the other backends.
    """
    if not torch.cuda.is_available():
        pytest.skip("gemm_fp8_nt_groupwise requires CUDA")
    major, minor = get_compute_capability(torch.device("cuda"))
    cc = major * 10 + minor
    if not gemm_fp8_nt_groupwise.is_backend_supported("cutile", cc):
        pytest.skip(f"gemm_fp8_nt_groupwise backend cutile does not support SM{cc}")
    if not is_cuda_tile_available():
        pytest.skip("cuda-tile / tileiras compiler not available in this environment.")

    torch.random.manual_seed(0)
    tile_size = 128
    scale_major_mode = "K"

    a_val = torch.randn((m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn((n, k), dtype=torch.float, device="cuda") / math.sqrt(k)

    a_scale_shape = (m, k // tile_size)
    b_scale_shape = (n // tile_size, k // tile_size)
    a_tile_shape = (1, tile_size)
    b_tile_shape = (tile_size, tile_size)

    a_fp8, a_scale = quantize_fp8(a_val, a_scale_shape, a_tile_shape, scale_major_mode)
    b_fp8, b_scale = quantize_fp8(b_val, b_scale_shape, b_tile_shape, scale_major_mode)

    a_dequant = dequantize_fp8(a_fp8, a_scale, scale_major_mode)
    b_dequant = dequantize_fp8(b_fp8, b_scale, scale_major_mode)
    ref_c = einsum(a_dequant, b_dequant, "m k, n k -> m n").to(out_dtype)

    c = gemm_fp8_nt_groupwise(
        a=a_fp8,
        b=b_fp8,
        a_scale=a_scale,
        b_scale=b_scale,
        scale_major_mode=scale_major_mode,
        mma_sm=1,
        out_dtype=out_dtype,
        backend="cutile",
    )
    torch.testing.assert_close(c, ref_c, atol=1e-2, rtol=1e-2)


def test_gemm_fp8_nt_groupwise_cutile_rejects_mn_scale_major():
    """The v1 cuTile fp8 path only supports K-major scales; MN-major must raise."""
    if not torch.cuda.is_available():
        pytest.skip("gemm_fp8_nt_groupwise requires CUDA")
    major, minor = get_compute_capability(torch.device("cuda"))
    cc = major * 10 + minor
    if not gemm_fp8_nt_groupwise.is_backend_supported("cutile", cc):
        pytest.skip(f"gemm_fp8_nt_groupwise backend cutile does not support SM{cc}")
    if not is_cuda_tile_available():
        pytest.skip("cuda-tile / tileiras compiler not available in this environment.")

    torch.random.manual_seed(0)
    m, n, k = 128, 1024, 2048
    tile_size = 128

    a_val = torch.randn((m, k), dtype=torch.float, device="cuda")
    b_val = torch.randn((n, k), dtype=torch.float, device="cuda")

    a_scale_shape = (k // tile_size, m)
    b_scale_shape = (k // tile_size, n // tile_size)
    a_tile_shape = (1, tile_size)
    b_tile_shape = (tile_size, tile_size)

    a_fp8, a_scale = quantize_fp8(a_val, a_scale_shape, a_tile_shape, "MN")
    b_fp8, b_scale = quantize_fp8(b_val, b_scale_shape, b_tile_shape, "MN")

    # The @backend_requirement decorator raises ValueError before reaching the
    # cuTile module's own NotImplementedError.
    with pytest.raises(ValueError, match="scale_major_mode='K' only"):
        gemm_fp8_nt_groupwise(
            a=a_fp8,
            b=b_fp8,
            a_scale=a_scale,
            b_scale=b_scale,
            scale_major_mode="MN",
            mma_sm=1,
            out_dtype=torch.bfloat16,
            backend="cutile",
        )


def test_deepgemm_runtime_cache_hit(monkeypatch, tmp_path):
    # load_all() and load() must share RUNTIME_CACHE keys, so the cubin is
    # fetched and its runtime built once. Fake cubin; no GPU needed.
    import flashinfer.deep_gemm as dg

    name, code = "fake_gemm", "// code"
    cubin_name = f"kernel.{name}.{dg.hash_to_hex(f'{name}$${code}')}"
    (tmp_path / "deepgemm").mkdir()
    (tmp_path / "deepgemm" / f"{cubin_name}.cubin").write_bytes(b"")
    fetches = []
    monkeypatch.setattr(dg, "KERNEL_MAP", {cubin_name: ("fake_symbol", "0" * 64)})
    monkeypatch.setattr(dg, "RUNTIME_CACHE", {})
    monkeypatch.setattr(dg, "FLASHINFER_CUBIN_DIR", tmp_path)
    monkeypatch.setattr(dg, "get_deepgemm_artifact_path", lambda: "deepgemm")
    monkeypatch.setattr(dg, "get_artifact", lambda path, sha: fetches.append(path))

    dg.load_all()
    first = dg.load(name, code)
    second = dg.load(name, code)

    assert first is second is dg.RUNTIME_CACHE[cubin_name]
    assert len(fetches) == 1


if __name__ == "__main__":
    test_fp8_blockscale_gemm(8192, 8192, 8192, "MN", torch.bfloat16)
    test_fp8_groupwise_gemm(8192, 8192, 8192, "K", backend="cutlass")
    test_fp8_groupwise_group_gemm(4, 128, 256, 2, "MN", torch.bfloat16)
    test_fp8_groupwise_group_deepgemm(256, (128, 512), 4, torch.bfloat16)
    test_fp8_groupwise_batch_deepgemm_masked(
        256, (128, 512), 8, torch.bfloat16, "deepgemm"
    )
