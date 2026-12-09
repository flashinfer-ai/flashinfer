import pytest
import torch

from tests.comm.test_helpers.fp8 import assert_fp8_dequant_close


@pytest.mark.parametrize("scale", [2.0**-9 / 448, 0.02, 1.0, 16.0])
@pytest.mark.parametrize("sign", [-1, 1])
def test_fp8_midpoint_rounding(scale, sign):
    # Opposite sides of a midpoint can round to adjacent codes after one FP32 ULP.
    lower = torch.tensor([0.0, 2.0**-9, 0.013671875, 1.875, 144.0, 416.0])
    upper = torch.tensor([2.0**-9, 2.0**-8, 0.015625, 2.0, 160.0, 448.0])
    midpoint = (lower + upper) * (sign * 0.5)
    reference = torch.nextafter(midpoint, torch.zeros_like(midpoint)) * scale
    quant_out = (upper * sign).to(torch.float8_e4m3fn)
    scales = torch.tensor(scale)
    assert_fp8_dequant_close(quant_out, scales, reference, scales)


@pytest.mark.parametrize(
    "observed,reference,scale",
    [
        (160.0, 144.0, 1.0),  # A full step away from a representable value.
        (176.0, 152.0, 1.0),  # Beyond either neighbor of the midpoint.
        (-144.0, 144.0, 1.0),
        (144.0, 144.0, 2.0),  # Incorrect dequantization scale.
        (float("nan"), 144.0, 1.0),
    ],
)
def test_fp8_comparison_rejects_incorrect_outputs(observed, reference, scale):
    with pytest.raises(AssertionError):
        assert_fp8_dequant_close(
            torch.tensor([observed]).to(torch.float8_e4m3fn),
            torch.tensor(scale),
            torch.tensor([reference]),
            torch.tensor(1.0),
        )
