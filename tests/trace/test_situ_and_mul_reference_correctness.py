"""Check both soft-clipping scales against the trace reference."""

import pytest
import torch

import flashinfer
from flashinfer.trace.templates.activation import situ_and_mul_trace


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("beta,linear_beta", [(1.0, None), (2.0, 0.75), (4.0, 25.0)])
@pytest.mark.parametrize(
    "tokens,width",
    [(1, 3072), (137, 3072), (17, 127), (3, 8), (512, 3076), (1, 3074), (1, 28672)],
)
def test_situ_and_mul_reference_correctness(dtype, beta, linear_beta, tokens, width):
    inputs = situ_and_mul_trace.init(num_tokens=tokens, hidden_size=2 * width)
    x = inputs["input"].to(dtype) * 5
    expected = situ_and_mul_trace.reference(x, beta, linear_beta)
    actual = flashinfer.situ_and_mul(x, beta=beta, linear_beta=linear_beta)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "shape,rows", [((14,), 1), ((17, 254), 17), ((2, 3, 256), 6), ((2, 0), 2)]
)
def test_situ_trace_replay(shape, rows):
    x = torch.empty(shape, dtype=torch.bfloat16)
    trace = flashinfer.situ_and_mul.fi_trace(input=x)
    assert trace["name"] == f"situ_and_mul_h{shape[-1]}"
    extract = situ_and_mul_trace._build_axis_extractors()
    assert extract["num_tokens"]({"input": x}) == rows
    namespace = {}
    exec(trace["init"], namespace)
    replay = namespace["_situ_init"](num_tokens=rows, device="cpu")
    assert replay["input"].shape == (rows, shape[-1])


@pytest.mark.parametrize(
    "beta,linear_beta", [(2.0**126, None), (1.0, 2.0**126), (2.0**126, 2.0**126)]
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_situ_large_scales(beta, linear_beta, dtype):
    # Magnitudes >= 1 keep x / 2**126 normal in FP32 so fast math does not flush.
    x = torch.tensor([[1.0, -1.0, 2.0, -4.0]], device="cuda", dtype=dtype)
    expected = situ_and_mul_trace.reference(x, beta, linear_beta)
    actual = flashinfer.situ_and_mul(x, beta=beta, linear_beta=linear_beta)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "gate,up,beta,linear_beta",
    [
        (1e38, 1.0, 2.0**126, 2.0**126),
        (1.0, 1e38, 2.0**126, 2.0**126),
        (1.0, 2.0**126, 2.0**-126, None),
        (1.0, 1e38, 2.0**-126, None),
        (-72.0, 1e38, 2.0**-126, None),
    ],
)
@pytest.mark.parametrize("width", [1, 8])
def test_situ_extreme_products(gate, up, beta, linear_beta, width):
    x = torch.tensor(
        [[gate] * width + [up] * width], dtype=torch.bfloat16, device="cuda"
    )
    expected = situ_and_mul_trace.reference(x, beta, linear_beta)
    assert torch.all(expected.abs() >= torch.finfo(torch.bfloat16).tiny)
    actual = flashinfer.situ_and_mul(x, beta=beta, linear_beta=linear_beta)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0.01)


@pytest.mark.parametrize(
    "gate,up,beta,linear_beta",
    [
        (1e-8, 1e38, 2.0**126, None),
        (0.5, 1.0, 2.0**126, None),
        (1e38, 1e-8, 2.0**126, 2.0**126),
        (-100.0, 1e38, 1.0, None),
        (-100.0, 1e38, 1e-20, None),
        (-100.0, -1e38, 2.0, 2.0**126),
        (-176.0, 1e38, 2.0**126, None),
        (-88.0, 1.0, 1.0, None),
    ],
)
@pytest.mark.parametrize("width", [1, 8])
def test_situ_fast_math_flush_contract(gate, up, beta, linear_beta, width):
    x = torch.tensor(
        [[gate] * width + [up] * width], dtype=torch.bfloat16, device="cuda"
    )
    expected = situ_and_mul_trace.reference(x, beta, linear_beta)
    # CUDA fast math may flush subnormal intermediates or results to zero.
    actual = flashinfer.situ_and_mul(x, beta=beta, linear_beta=linear_beta)
    assert torch.all(torch.isfinite(actual))
    if not torch.equal(actual, torch.zeros_like(actual)):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0.01)
