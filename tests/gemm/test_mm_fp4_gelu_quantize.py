"""Tests for the SM12x dense NVFP4 GELU epilogue."""

import pytest
import torch
import torch.nn.functional as F

import flashinfer
from flashinfer.quantization.fp4_quantization import (
    _e2m1_and_ufp8sf_scale_to_float_cpu,
)
from flashinfer.trace.templates.gemm import _unswizzle_sf_128x4
from flashinfer.trace_apply.setup import _declared_metadata, _resolve_axes
from flashinfer.utils import is_sm12x_supported


def test_mm_fp4_gelu_quantize_requires_cuda():
    packed = torch.empty((128, 64), dtype=torch.uint8)
    scales = torch.empty((128, 8), dtype=torch.uint8)
    scalar = torch.ones(1)
    bias = torch.zeros(128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        flashinfer.mm_fp4_gelu_quantize(
            packed, packed.T, scales, scales.T, scalar, bias, scalar
        )


def test_nvfp4_gelu_trace_uses_captured_shape():
    op = flashinfer.mm_fp4_gelu_quantize
    inputs = op.fi_init(M=3, N=192, K_packed=64, device="cpu")
    definition = op.fi_trace(**inputs)
    axes = _resolve_axes(definition, inputs)
    assert _declared_metadata(definition["outputs"]["quantized"], axes)["shape"] == [
        3,
        96,
    ]
    assert _declared_metadata(definition["outputs"]["scales"], axes)["shape"] == [
        128,
        12,
    ]

    scope = {}
    exec(compile(definition["init"], "<nvfp4 gelu trace init>", "exec"), scope)
    rebuilt = scope[op.fi_init.__name__](M=3, device="cpu")
    assert rebuilt["a"].shape == (3, 64)
    assert rebuilt["b"].shape == (64, 192)


@pytest.fixture
def sm12x():
    if not torch.cuda.is_available() or not is_sm12x_supported(torch.device("cuda")):
        pytest.skip("Requires an SM120 or SM121 GPU")


@pytest.mark.parametrize(
    "n,a_scale_rows,bias_dtype,a_byte_offset,error",
    [
        pytest.param(
            65, 128, torch.bfloat16, 0, "N and K must be multiples of 64", id="n"
        ),
        pytest.param(
            128, 127, torch.bfloat16, 0, "padded 128x4 storage shapes", id="scale-shape"
        ),
        pytest.param(
            128, 128, torch.float16, 0, "bias must be a bfloat16", id="bias-dtype"
        ),
        pytest.param(128, 128, torch.bfloat16, 1, "16-byte aligned", id="alignment"),
    ],
)
def test_mm_fp4_gelu_quantize_rejects_invalid_inputs(
    sm12x, n, a_scale_rows, bias_dtype, a_byte_offset, error
):
    a_storage = torch.empty(64 + a_byte_offset, dtype=torch.uint8, device="cuda")
    a = a_storage[a_byte_offset:].view(1, 64)
    b = torch.empty((n, 64), dtype=torch.uint8, device="cuda").T
    sa = torch.empty((a_scale_rows, 8), dtype=torch.uint8, device="cuda")
    sb = torch.empty((128, 8), dtype=torch.uint8, device="cuda").T
    bias = torch.empty(n, dtype=bias_dtype, device="cuda")
    scalar = torch.ones(1, dtype=torch.float32, device="cuda")

    with pytest.raises(ValueError, match=error):
        flashinfer.mm_fp4_gelu_quantize(a, b, sa, sb, scalar, bias, scalar)


def _quantize(x):
    scale = (2688.0 / x.float().abs().amax()).reshape(1)
    codes, scales = flashinfer.nvfp4_quantize(x, scale, nvfp4_4over6=None)
    return codes, scales, scale


def _dequantize(codes, scales, global_scale):
    m, packed_k = codes.shape
    return _e2m1_and_ufp8sf_scale_to_float_cpu(
        codes.cpu(),
        _unswizzle_sf_128x4(scales.cpu(), m, packed_k // 8).contiguous(),
        global_scale.cpu().reciprocal(),
        16,
        1,
        False,
    )


def _operands(m, n, k):
    gen = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", generator=gen)
    w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda", generator=gen) * (
        k**-0.5
    )
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.125
    a, sa, ga = _quantize(x)
    b, sb, gb = _quantize(w)
    alpha = (ga * gb).reciprocal()
    output_scale = torch.full((1,), 512.0, device="cuda")
    return a, b.T, sa, sb.T, alpha, bias, output_scale, ga, gb


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 128, 128),
        (127, 192, 128),
        (128, 128, 128),
        (129, 192, 192),
        (1984, 4352, 1152),
    ],
)
def test_nvfp4_gelu_epilogue_feeds_mm_fp4(sm12x, m, n, k):
    a, b, sa, sb, alpha, bias, output_scale, ga, gb = _operands(m, n, k)
    q, sf = flashinfer.mm_fp4_gelu_quantize(a, b, sa, sb, alpha, bias, output_scale)
    assert q.shape == (m, n // 2)
    padded_m = (m + 127) // 128 * 128
    assert sf.shape == (padded_m, n // 16)
    assert q.dtype == sf.dtype == torch.uint8

    padded_sf = _unswizzle_sf_128x4(sf, padded_m, n // 16)
    assert torch.count_nonzero(padded_sf[m:]) == 0

    # Compare quantization error to the FP32 GELU of exactly the same packed GEMM.
    reference = F.gelu(
        _dequantize(a, sa, ga) @ _dequantize(b.T, sb.T, gb).T + bias.cpu().float(),
        approximate="tanh",
    )
    bf16 = flashinfer.mm_fp4(a, b, sa, sb, alpha, backend="cutlass")
    intermediate = F.gelu(bf16.float() + bias.float(), approximate="tanh").bfloat16()
    q_ref, sf_ref = flashinfer.nvfp4_quantize(
        intermediate, output_scale, nvfp4_4over6=None
    )
    actual_error = torch.linalg.vector_norm(
        _dequantize(q, sf, output_scale) - reference
    )
    split_error = torch.linalg.vector_norm(
        _dequantize(q_ref, sf_ref, output_scale) - reference
    )
    assert actual_error <= 1.03 * split_error

    w2, sw2, gw2 = _quantize(
        torch.randn(
            (128, n),
            dtype=torch.bfloat16,
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(123),
        )
        * n**-0.5
    )
    alpha2 = (output_scale * gw2).reciprocal()
    out = flashinfer.mm_fp4(q, w2.T, sf, sw2.T, alpha2, backend="cutlass")
    ref = (reference @ _dequantize(w2, sw2, gw2).T).bfloat16()
    split = flashinfer.mm_fp4(q_ref, w2.T, sf_ref, sw2.T, alpha2, backend="cutlass")
    # The real FC2 must interpret the layout correctly, including the M/N tails.
    split_error = torch.linalg.vector_norm(split.cpu().float() - ref.float())
    assert (
        torch.linalg.vector_norm(out.cpu().float() - ref.float()) <= 1.1 * split_error
    )


def test_nvfp4_gelu_epilogue_zero_underflow_and_saturation(sm12x):
    a = torch.zeros((1, 64), dtype=torch.uint8, device="cuda")
    b = a.expand(128, -1).contiguous()
    scales = torch.full((128, 8), 0x38, dtype=torch.uint8, device="cuda")
    alpha = torch.ones(1, device="cuda")
    global_scale = torch.full((1,), 512.0, device="cuda")
    bias = torch.zeros(128, dtype=torch.bfloat16, device="cuda")
    bias[16:32] = 2.0**-20
    bias[32:48] = 32
    codes, out_scale = flashinfer.mm_fp4_gelu_quantize(
        a, b.T, scales, scales.T, alpha, bias, global_scale
    )
    linear_scale = _unswizzle_sf_128x4(out_scale, 1, 8)
    assert linear_scale[0, :3].tolist() == [0, 0, 0x7E]
    actual = _dequantize(codes, out_scale, global_scale)
    assert torch.count_nonzero(actual[:, :32]) == 0
    assert torch.all(actual[:, 32:48] == 6 * 448 / 512)


def test_nvfp4_gelu_epilogue_graph_reads_live_operands_and_scale(sm12x):
    *args, _, _ = _operands(129, 192, 128)
    expected = flashinfer.mm_fp4_gelu_quantize(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = flashinfer.mm_fp4_gelu_quantize(*args)

    graph.replay()
    for got, want in zip(captured, expected, strict=True):
        assert torch.equal(got, want)

    mutations = (
        lambda: args[4].mul_(2),
        lambda: args[6].mul_(0.5),
        lambda: args[0].zero_(),
        lambda: args[5].add_(1),
    )
    for update in mutations:
        update()
        actual = flashinfer.mm_fp4_gelu_quantize(*args)
        assert any(
            not torch.equal(new, old) for new, old in zip(actual, expected, strict=True)
        )
        graph.replay()
        for got, want in zip(captured, actual, strict=True):
            assert torch.equal(got, want)
        expected = actual
