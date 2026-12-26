"""Check both soft-clipping scales against the FP32 trace reference."""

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
