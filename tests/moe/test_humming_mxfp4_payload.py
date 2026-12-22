import pytest
import torch

from flashinfer.fused_moe.prepare import (
    _humming_mxfp4_byte_lut,
    _humming_mxfp4_w4a8_rewrite_lut_cpu,
    _process_humming_mxfp4_w4a8_payload,
    _rewrite_humming_mxfp4_bytes,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_humming_byte_rewrite(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    # Rotate the deltas across groups so every byte sees all 256 offsets.
    weight = torch.arange(256, dtype=torch.uint8).repeat(256, 1)
    delta = (torch.arange(256)[:, None] + torch.arange(16)).byte()
    table = _humming_mxfp4_w4a8_rewrite_lut_cpu()
    offset = delta.long().repeat_interleave(16, dim=-1)
    low = table[offset, (weight & 15).long()]
    high = table[offset, (weight >> 4).long()]
    expected = (low | (high << 4)).view(4, 64, 256)

    weight = weight.view_as(expected).to(device)
    delta = delta.view(4, 64, 16).to(device)
    rewrite = (
        _process_humming_mxfp4_w4a8_payload
        if device == "cuda"
        else _rewrite_humming_mxfp4_bytes
    )
    actual = rewrite(weight, delta)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
    lut = _humming_mxfp4_byte_lut(weight.device)
    assert lut.device == weight.device and lut.numel() == 65536
    smaller = rewrite(weight[::2, :, :16], delta[::2, :, :1])
    assert _humming_mxfp4_byte_lut(weight.device) is lut
    assert torch.equal(smaller.cpu(), expected[::2, :, :16])
