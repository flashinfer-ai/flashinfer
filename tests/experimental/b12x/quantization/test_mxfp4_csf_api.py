"""The experimental FlashInfer entry point returns b12x-compatible CPU planes."""

import pytest
import torch

from flashinfer.quantization import encode_mxfp4_csf_scales


@pytest.mark.cpu_only
def test_encode_mxfp4_csf_scales():
    from b12x.moe.fused_moe.weights import CsfScalePlanes

    scales = torch.tensor([120, 121, 127], dtype=torch.uint8).expand(2, 16, 3)
    assert encode_mxfp4_csf_scales.is_experimental
    planes = encode_mxfp4_csf_scales(scales)

    assert isinstance(planes, CsfScalePlanes)
    assert len(planes.fixed) == len(planes.exceptions) == 2
    for fixed, exceptions in zip(planes.fixed, planes.exceptions, strict=True):
        # Each row has base 120, selector bit 1 set, and an exception in column 2.
        assert fixed.tolist() == [[120] * 16 + [0b010] * 16]
        assert exceptions.tolist() == [(127 << 24) | (3 * r + 2) for r in range(16)]
