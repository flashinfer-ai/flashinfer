# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the FlashInfer project

"""CPU tests for FP8 groupwise/blockwise scale sizing and partial-tile
quantization/dequantization in ``flashinfer.testing.utils`` and
``benchmarks/routines/gemm.py`` (issue #10625).
"""

import importlib
from pathlib import Path

import pytest
import torch

import flashinfer
from flashinfer.gemm.specialized_fp8_blockwise_sm120 import run_composable_fallback
from flashinfer.testing.utils import dequantize_fp8, quantize_fp8

pytestmark = pytest.mark.cpu_only

_BENCHMARKS = Path(__file__).resolve().parents[3] / "benchmarks"


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _load_benchmarks(monkeypatch):
    monkeypatch.syspath_prepend(str(_BENCHMARKS))
    entry = importlib.import_module("flashinfer_benchmark")
    gemm = importlib.import_module("routines.gemm")
    return entry, gemm


def _reference_quantize_dequantize_2d(x, tile_shape, scale_major_mode):
    d0, d1 = x.shape
    t0, t1 = tile_shape
    s0, s1 = _cdiv(d0, t0), _cdiv(d1, t1)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    scales_k = torch.empty((s0, s1), dtype=torch.float32, device=x.device)
    x_fp8 = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    x_dequant = torch.empty_like(x, dtype=torch.float32)

    for i in range(s0):
        r0, r1 = i * t0, min((i + 1) * t0, d0)
        for j in range(s1):
            c0, c1 = j * t1, min((j + 1) * t1, d1)
            tile = x[r0:r1, c0:c1]
            abs_max = tile.abs().max().clamp(min=1e-4)
            scale = torch.pow(2.0, torch.ceil(torch.log2((abs_max / fp8_max).abs())))
            scales_k[i, j] = scale
            q_tile = (tile / (scale + 1e-8)).to(torch.float8_e4m3fn)
            x_fp8[r0:r1, c0:c1] = q_tile
            x_dequant[r0:r1, c0:c1] = q_tile.to(torch.float32) * scale

    scale_out = scales_k if scale_major_mode == "K" else scales_k.t().contiguous()
    return x_fp8, scale_out, x_dequant


def _reference_quantize_dequantize_3d(x, tile_shape, scale_major_mode):
    g, d1, d2 = x.shape
    t0, t1, t2 = tile_shape
    assert t0 == 1
    fp8_list, scale_list, dequant_list = [], [], []
    for gi in range(g):
        q, s, dq = _reference_quantize_dequantize_2d(x[gi], (t1, t2), scale_major_mode)
        fp8_list.append(q)
        scale_list.append(s)
        dequant_list.append(dq)
    return (
        torch.stack(fp8_list, dim=0),
        torch.stack(scale_list, dim=0),
        torch.stack(dequant_list, dim=0),
    )


@pytest.mark.parametrize("scale_major_mode", ["K", "MN"])
@pytest.mark.parametrize(
    "shape,tile_shape",
    [
        ((64, 256), (128, 128)),  # N < 128
        ((192, 256), (128, 128)),  # N % 128 != 0 (divisible by ceil(N/128)=2)
        ((320, 256), (128, 128)),  # N % 128 != 0 (not divisible by ceil(N/128)=3)
        ((128, 192), (128, 128)),  # K % 128 != 0
        ((64, 64), (128, 128)),  # N < 128 and K < 128
        ((4, 192), (1, 128)),  # per-token A with partial K tile
        ((256, 256), (128, 128)),  # aligned control
    ],
)
def test_quantize_dequantize_fp8_2d_partial_tiles(shape, tile_shape, scale_major_mode):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32)
    s0, s1 = _cdiv(shape[0], tile_shape[0]), _cdiv(shape[1], tile_shape[1])
    scale_shape = (s0, s1) if scale_major_mode == "K" else (s1, s0)

    x_fp8, x_scale = quantize_fp8(x, scale_shape, tile_shape, scale_major_mode)
    x_dequant = dequantize_fp8(x_fp8, x_scale, scale_major_mode, tile_shape)
    ref_fp8, ref_scale, ref_dequant = _reference_quantize_dequantize_2d(
        x, tile_shape, scale_major_mode
    )

    assert x_fp8.shape == shape
    assert x_scale.shape == scale_shape
    assert torch.equal(x_fp8, ref_fp8)
    assert torch.equal(x_scale, ref_scale)
    assert torch.equal(x_dequant, ref_dequant)

    # 3-argument dequantize_fp8 remains bit-identical for tile-aligned shapes.
    if shape[0] % tile_shape[0] == 0 and shape[1] % tile_shape[1] == 0:
        assert torch.equal(dequantize_fp8(x_fp8, x_scale, scale_major_mode), x_dequant)


@pytest.mark.parametrize("scale_major_mode", ["K", "MN"])
@pytest.mark.parametrize(
    "shape,tile_shape",
    [
        ((2, 64, 256), (1, 128, 128)),
        ((2, 192, 256), (1, 128, 128)),
        ((3, 320, 192), (1, 128, 128)),
        ((2, 64, 64), (1, 128, 128)),
        ((2, 4, 192), (1, 1, 128)),
    ],
)
def test_quantize_dequantize_fp8_3d_partial_tiles(shape, tile_shape, scale_major_mode):
    torch.manual_seed(1)
    x = torch.randn(shape, dtype=torch.float32)
    g = shape[0]
    s1, s2 = _cdiv(shape[1], tile_shape[1]), _cdiv(shape[2], tile_shape[2])
    scale_shape = (g, s1, s2) if scale_major_mode == "K" else (g, s2, s1)

    x_fp8, x_scale = quantize_fp8(x, scale_shape, tile_shape, scale_major_mode)
    x_dequant = dequantize_fp8(x_fp8, x_scale, scale_major_mode, tile_shape)
    ref_fp8, ref_scale, ref_dequant = _reference_quantize_dequantize_3d(
        x, tile_shape, scale_major_mode
    )

    assert x_fp8.shape == shape
    assert x_scale.shape == scale_shape
    assert torch.equal(x_fp8, ref_fp8)
    assert torch.equal(x_scale, ref_scale)
    assert torch.equal(x_dequant, ref_dequant)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_major_mode", ["K", "MN"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_quantize_fp8_low_precision_input(dtype, scale_major_mode, ndim):
    # The first two maxima round down to the wrong scale in BF16 and FP16,
    # respectively. The last is exactly on a power-of-two scale boundary.
    x = torch.tensor([[466 * 2**-17, 0.00012, -3.5]], dtype=dtype)
    if ndim == 3:
        x = x.unsqueeze(0)
    scale_shape = x.shape if scale_major_mode == "K" else x.transpose(-1, -2).shape
    tile_shape = (1,) * ndim

    q, scale = quantize_fp8(x, scale_shape, tile_shape, scale_major_mode)
    ref_q, ref_scale = quantize_fp8(
        x.float(), scale_shape, tile_shape, scale_major_mode
    )

    assert scale.dtype == torch.float32
    assert torch.equal(scale, ref_scale)
    assert torch.equal(q, ref_q)


@pytest.mark.parametrize("scale_major_mode", ["K", "MN"])
def test_dequantize_fp8_partial_last_tile_boundary(scale_major_mode):
    """For N=192 with tile_size=128, rows 0..127 must use tile 0 and rows
    128..191 must use tile 1 (not an even 96/96 split)."""
    b_fp8 = torch.ones((192, 128), dtype=torch.float8_e4m3fn)
    b_scale = (
        torch.tensor([[1.0], [2.0]], dtype=torch.float32)
        if scale_major_mode == "K"
        else torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    )
    dq = dequantize_fp8(b_fp8, b_scale, scale_major_mode, tile_shape=(128, 128))
    assert torch.equal(dq[:128], torch.full((128, 128), 1.0))
    assert torch.equal(dq[128:], torch.full((64, 128), 2.0))


def test_quantize_and_dequantize_reject_undersized_scales():
    x = torch.randn((64, 256), dtype=torch.float32)
    with pytest.raises(ValueError, match="too small"):
        quantize_fp8(x, (0, 2), (128, 128), "K")
    with pytest.raises(ValueError, match="too small"):
        quantize_fp8(torch.randn((192, 256)), (1, 2), (128, 128), "K")
    with pytest.raises(ValueError, match="cannot cover"):
        dequantize_fp8(
            torch.ones((192, 256), dtype=torch.float8_e4m3fn),
            torch.ones((1, 2), dtype=torch.float32),
            "K",
            tile_shape=(128, 128),
        )


@pytest.mark.parametrize("scale_major_mode", ["K", "MN"])
@pytest.mark.parametrize(
    "m,n,k,input_dtype,scale_granularity_m,backend",
    [
        (4, 64, 2048, "fp8_e4m3", 1, "auto"),  # SM120 allowlist N=64 class
        (4, 192, 2048, "fp8_e4m3", 1, "auto"),  # partial N > 128
        (4, 320, 2048, "fp8_e4m3", 1, "auto"),  # N not divisible by ceil(N/128)
        (4, 128, 192, "fp8_e4m3", 1, "auto"),  # partial K
        (4, 64, 64, "fp8_e4m3", 1, "auto"),  # N < 128 and K < 128
        (4, 64, 2048, "fp8_e5m2", 1, "cutlass"),  # e5m2 re-encode path
        (128, 64, 2048, "fp8_e4m3", 128, "cutlass"),  # blockscaled path
        (128, 192, 2048, "fp8_e4m3", 128, "cutlass"),  # blockscaled partial N
    ],
)
def test_benchmark_gemm_fp8_nt_groupwise_partial_tiles(
    monkeypatch, m, n, k, input_dtype, scale_granularity_m, backend, scale_major_mode
):
    entry, gemm_mod = _load_benchmarks(monkeypatch)
    seen_shapes = []

    def _stub_gemm(
        a,
        b,
        a_scale,
        b_scale,
        scale_major_mode="MN",
        out_dtype=torch.bfloat16,
        mma_sm=1,
        backend="auto",
        **kwargs,
    ):
        seen_shapes.append((tuple(a_scale.shape), tuple(b_scale.shape)))
        out = torch.empty((a.shape[0], b.shape[0]), dtype=out_dtype, device=a.device)
        return run_composable_fallback(
            a,
            b,
            a_scale,
            b_scale,
            out,
            scale_major_mode=scale_major_mode,
            scale_granularity_mnk=(scale_granularity_m, 128, 128),
        )

    monkeypatch.setattr(gemm_mod, "get_device", lambda _args: torch.device("cpu"))
    monkeypatch.setattr(
        gemm_mod,
        "filter_backends_by_compute_capability",
        lambda backends, _routine, _device: list(backends),
    )
    monkeypatch.setattr(
        gemm_mod, "bench_gpu_time", lambda fn, input_args=(), **kw: [0.1]
    )
    monkeypatch.setattr(flashinfer.gemm, "gemm_fp8_nt_groupwise", _stub_gemm)
    monkeypatch.setattr(flashinfer.gemm, "gemm_fp8_nt_blockscaled", _stub_gemm)

    args = entry.parse_args(
        [
            "--routine",
            "gemm_fp8_nt_groupwise",
            "--backends",
            backend,
            "--m",
            str(m),
            "--n",
            str(n),
            "--k",
            str(k),
            "--scale_major_mode",
            scale_major_mode,
            "--input_dtype",
            input_dtype,
            "--mat2_dtype",
            input_dtype,
            "--scale_granularity_m",
            str(scale_granularity_m),
            "--out_dtype",
            "bfloat16",
            "--refcheck",
            "--no_cuda_graph",
        ]
    )
    gemm_mod.testGemmFp8NtGroupwise(args)

    ms = _cdiv(m, scale_granularity_m)
    ns = _cdiv(n, 128)
    ks = _cdiv(k, 128)
    expected = ((ms, ks), (ns, ks)) if scale_major_mode == "K" else ((ks, ms), (ks, ns))
    assert seen_shapes
    assert all(s == expected for s in seen_shapes)


@pytest.mark.parametrize("scale_major_mode", ["K", "MN"])
@pytest.mark.parametrize(
    "m,n,k,group_size",
    [
        (4, 64, 2048, 2),
        (4, 192, 2048, 2),
        (4, 320, 192, 3),
        (4, 64, 64, 2),
    ],
)
def test_benchmark_group_gemm_fp8_nt_groupwise_partial_tiles(
    monkeypatch, m, n, k, group_size, scale_major_mode
):
    entry, gemm_mod = _load_benchmarks(monkeypatch)
    seen_shapes = []

    def _stub_group_gemm(
        a,
        b,
        a_scale,
        b_scale,
        m_indptr,
        scale_major_mode="MN",
        out_dtype=torch.bfloat16,
        mma_sm=1,
        backend="trtllm",
        **kwargs,
    ):
        seen_shapes.append((tuple(a_scale.shape), tuple(b_scale.shape)))
        g, n_dim, _ = b.shape
        out = torch.empty((a.shape[0], n_dim), dtype=out_dtype, device=a.device)
        indptr = m_indptr.tolist()
        for gi in range(g):
            r0, r1 = indptr[gi], indptr[gi + 1]
            a_s_g = a_scale[r0:r1] if scale_major_mode == "K" else a_scale[:, r0:r1]
            run_composable_fallback(
                a[r0:r1],
                b[gi],
                a_s_g,
                b_scale[gi],
                out[r0:r1],
                scale_major_mode=scale_major_mode,
                scale_granularity_mnk=(1, 128, 128),
            )
        return out

    monkeypatch.setattr(gemm_mod, "get_device", lambda _args: torch.device("cpu"))
    monkeypatch.setattr(
        gemm_mod,
        "filter_backends_by_compute_capability",
        lambda backends, _routine, _device: list(backends),
    )
    monkeypatch.setattr(
        gemm_mod, "bench_gpu_time", lambda fn, input_args=(), **kw: [0.1]
    )
    monkeypatch.setattr(
        flashinfer.gemm, "group_gemm_fp8_nt_groupwise", _stub_group_gemm
    )

    args = entry.parse_args(
        [
            "--routine",
            "group_gemm_fp8_nt_groupwise",
            "--backends",
            "cutlass",
            "--m",
            str(m),
            "--n",
            str(n),
            "--k",
            str(k),
            "--group_size",
            str(group_size),
            "--scale_major_mode",
            scale_major_mode,
            "--out_dtype",
            "bfloat16",
            "--refcheck",
            "--no_cuda_graph",
        ]
    )
    gemm_mod.testGroupGemmFp8NtGroupwise(args)

    ns = _cdiv(n, 128)
    ks = _cdiv(k, 128)
    expected = (
        ((group_size * m, ks), (group_size, ns, ks))
        if scale_major_mode == "K"
        else ((ks, group_size * m), (group_size, ks, ns))
    )
    assert seen_shapes
    assert all(s == expected for s in seen_shapes)


@pytest.mark.parametrize(
    "group_size,max_m,n,k",
    [
        (2, 128, 64, 256),
        (2, 128, 192, 192),
    ],
)
def test_benchmark_masked_grouped_gemm_deepgemm_partial_tiles(
    monkeypatch, group_size, max_m, n, k
):
    entry, gemm_mod = _load_benchmarks(monkeypatch)
    seen_scale_shapes = []

    def _stub_pack(a_scale, b_scale, mn_a, n_dim, k_dim, num_groups, sfa_groups=None):
        seen_scale_shapes.append((tuple(a_scale.shape), tuple(b_scale.shape)))
        return a_scale, b_scale

    def _stub_batch_deepgemm(
        a_q, b_q, a_s, b_s, masked_m, expected_m, out_dtype=torch.bfloat16, **kwargs
    ):
        g, m_dim, _ = a_q.shape
        n_dim = b_q.shape[1]
        out = torch.empty((g, m_dim, n_dim), dtype=out_dtype, device=a_q.device)
        for gi in range(g):
            run_composable_fallback(
                a_q[gi],
                b_q[gi],
                a_s[gi],
                b_s[gi],
                out[gi],
                scale_major_mode="K",
                scale_granularity_mnk=(1, 128, 128),
            )
        return out

    monkeypatch.setattr(gemm_mod, "get_device", lambda _args: torch.device("cpu"))
    monkeypatch.setattr(
        gemm_mod,
        "filter_backends_by_compute_capability",
        lambda backends, _routine, _device: list(backends),
    )
    monkeypatch.setattr(gemm_mod, "_deepgemm_packed_scales", _stub_pack)
    monkeypatch.setattr(
        gemm_mod, "bench_gpu_time", lambda fn, input_args=(), **kw: [0.1]
    )
    monkeypatch.setattr(
        flashinfer.gemm, "batch_deepgemm_fp8_nt_groupwise", _stub_batch_deepgemm
    )

    args = entry.parse_args(
        [
            "--routine",
            "masked_grouped_gemm",
            "--backends",
            "deepgemm",
            "--group_size",
            str(group_size),
            "--m",
            str(max_m),
            "--n",
            str(n),
            "--k",
            str(k),
            "--input_dtype",
            "fp8_e4m3",
            "--out_dtype",
            "bfloat16",
            "--refcheck",
            "--no_cuda_graph",
        ]
    )
    gemm_mod.testMaskedGroupedGemm(args)

    assert seen_scale_shapes == [
        ((group_size, max_m, _cdiv(k, 128)), (group_size, _cdiv(n, 128), _cdiv(k, 128)))
    ]


@pytest.mark.parametrize("scale_major_mode", ["MN", "K"])
def test_group_gemm_fp8_nt_groupwise_validates_ceil_scale_shapes(
    monkeypatch, scale_major_mode
):
    import inspect

    from flashinfer.gemm import gemm_base

    fn = inspect.unwrap(gemm_base.group_gemm_fp8_nt_groupwise)
    called = []

    class _DummyMod:
        def group_gemm_fp8_nt_groupwise(self, *args):
            called.append(args)

    monkeypatch.setattr(
        gemm_base, "_get_stream_cache_buf", lambda name, size, dev: torch.empty(0)
    )
    monkeypatch.setattr(gemm_base, "is_sm12x_supported", lambda _dev: False)
    monkeypatch.setattr(gemm_base, "is_sm100a_supported", lambda _dev: True)
    monkeypatch.setattr(gemm_base, "get_gemm_sm100_module", lambda: _DummyMod())

    group_size, cum_m, n, k = 2, 128, 192, 128
    a = torch.zeros((cum_m, k), dtype=torch.float8_e4m3fn)
    b = torch.zeros((group_size, n, k), dtype=torch.float8_e4m3fn)
    m_indptr = torch.tensor([0, 64, 128], dtype=torch.int32)
    a_scale = (
        torch.ones((1, cum_m), dtype=torch.float32)
        if scale_major_mode == "MN"
        else torch.ones((cum_m, 1), dtype=torch.float32)
    )
    # Floor-divided (2, 1, 1) must be rejected before launch
    bad_b_scale = torch.ones((group_size, 1, 1), dtype=torch.float32)
    with pytest.raises(ValueError, match="b_scale shape mismatch"):
        fn(a, b, a_scale, bad_b_scale, m_indptr, scale_major_mode=scale_major_mode)
    assert not called

    # Ceil-divided shape passes validation and dispatches
    good_b_scale = (
        torch.ones((group_size, 1, 2), dtype=torch.float32)
        if scale_major_mode == "MN"
        else torch.ones((group_size, 2, 1), dtype=torch.float32)
    )
    fn(a, b, a_scale, good_b_scale, m_indptr, scale_major_mode=scale_major_mode)
    assert len(called) == 1


def test_group_gemm_fp8_nt_groupwise_mn_major_m128_granularity_cpu(monkeypatch):
    """Validate M=256, N=128, K=256 MN-major (128, 128, 128) quantization and dispatch."""
    import inspect

    from flashinfer.gemm import gemm_base

    torch.manual_seed(0)
    m, n, k, group_size = 256, 128, 256, 1
    tile = 128
    a_val = torch.randn((m, k), dtype=torch.float32)
    a_val[:, :tile] *= 0.5
    a_val[:, tile:] *= 4.0
    a_fp8, a_scale = quantize_fp8(a_val, (k // tile, m // tile), (tile, tile), "MN")
    assert a_scale.shape == (2, 2)
    assert not torch.allclose(a_scale[0], a_scale[1])
    dq = dequantize_fp8(a_fp8, a_scale, "MN", (tile, tile))
    assert dq.shape == (m, k)

    fn = inspect.unwrap(gemm_base.group_gemm_fp8_nt_groupwise)
    called = []

    class _DummyMod:
        def group_gemm_fp8_nt_groupwise(self, *args):
            called.append(args)

    monkeypatch.setattr(
        gemm_base, "_get_stream_cache_buf", lambda name, size, dev: torch.empty(0)
    )
    monkeypatch.setattr(gemm_base, "is_sm12x_supported", lambda _dev: False)
    monkeypatch.setattr(gemm_base, "is_sm100a_supported", lambda _dev: True)
    monkeypatch.setattr(gemm_base, "get_gemm_sm100_module", lambda: _DummyMod())

    b_fp8 = torch.zeros((group_size, n, k), dtype=torch.float8_e4m3fn)
    b_scale = torch.ones((group_size, k // tile, n // tile), dtype=torch.float32)
    m_indptr = torch.tensor([0, m], dtype=torch.int32)
    fn(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        m_indptr,
        scale_granularity_mnk=(tile, tile, tile),
        scale_major_mode="MN",
        backend="trtllm",
    )
    assert len(called) == 1
    assert tuple(called[0][4].shape) == (2, 2)
