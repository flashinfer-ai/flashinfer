"""Check both soft-clipping scales against the trace reference."""

import pytest
import torch

import flashinfer
from flashinfer.trace.templates.activation import situ_and_mul_trace


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("beta,linear_beta", [(1.0, -1.0), (2.0, 0.75)])
@pytest.mark.parametrize("tokens,width", [(1, 3072), (137, 3072), (17, 127), (3, 8)])
def test_situ_and_mul_reference_correctness(dtype, beta, linear_beta, tokens, width):
    inputs = situ_and_mul_trace.init(num_tokens=tokens, hidden_size=2 * width)
    x = inputs["input"].to(dtype) * 5
    expected = situ_and_mul_trace.reference(x, beta, linear_beta)
    actual = flashinfer.situ_and_mul(x, beta, linear_beta)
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


@pytest.mark.parametrize("beta,linear_beta", [(1e38, -1.0), (1.0, 1e38), (1e38, 1e38)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_situ_large_scales(beta, linear_beta, dtype):
    x = torch.tensor([[1.0, -1.0, 1.0, -1.0]], device="cuda", dtype=dtype)
    gate, up = x.double().chunk(2, dim=-1)
    if linear_beta > 0:
        up = linear_beta * (up / linear_beta).tanh()
    expected = beta * (gate / beta).tanh() * gate.sigmoid() * up
    for fn in (flashinfer.situ_and_mul, situ_and_mul_trace.reference):
        torch.testing.assert_close(fn(x, beta, linear_beta), expected.to(dtype))


def test_situ_large_bfloat16_inputs():
    x = torch.tensor([[1e38, 1.0, 1.0, 1e38]], dtype=torch.bfloat16, device="cuda")
    gate, up = x.double().chunk(2, dim=-1)
    expected = (
        1e38 * (gate / 1e38).tanh() * gate.sigmoid() * (1e38 * (up / 1e38).tanh())
    )
    actual = flashinfer.situ_and_mul(x, 1e38, 1e38)
    torch.testing.assert_close(actual, expected.bfloat16())


@pytest.mark.parametrize(
    "gate,up,beta,linear_beta",
    [
        (1e-8, 1e38, 1e38, -1.0),
        (0.5, 1.0, 2.0**126, -1.0),
        (1e38, 1e-8, 1e38, 1e38),
        (-100.0, 1e38, 1.0, -1.0),
        (-88.0, 1.0, 1.0, -1.0),
        (1.0, 2.0**126, 2.0**-126, -1.0),
        (1.0, 1e38, 2.0**-126, -1.0),
        (-72.0, 1e38, 2.0**-126, -1.0),
        (-100.0, 1e38, 1e-20, -1.0),
        (-100.0, -1e38, 2.0, 1e38),
        (-176.0, 1e38, 1e38, -1.0),
    ],
)
@pytest.mark.parametrize("width", [1, 8])
def test_situ_extreme_products(gate, up, beta, linear_beta, width):
    x = torch.tensor(
        [[gate] * width + [up] * width], dtype=torch.bfloat16, device="cuda"
    )
    g, u = x.double().chunk(2, dim=-1)
    if linear_beta > 0:
        u = linear_beta * (u / linear_beta).tanh()
    expected = (beta * (g / beta).tanh() * g.sigmoid() * u).bfloat16()
    assert torch.all(expected != 0)
    for fn in (flashinfer.situ_and_mul, situ_and_mul_trace.reference):
        torch.testing.assert_close(
            fn(x, beta, linear_beta), expected, atol=0, rtol=0.01
        )
