"""Compare native block-FP8 pack and refit records to the tensor reference."""

import pytest
import torch


@pytest.mark.parametrize(
    "hidden,physical,intermediate", [(1024, 1536, 768), (1536, 3072, 1536)]
)
@pytest.mark.parametrize("compact", [False, True])
def test_native_block_fp8_pack_and_refit(hidden, physical, intermediate, compact):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires an SM90 GPU")
    from flashinfer.megamoe import (
        transform_fp8_block_weights_for_mega_moe,
        transform_fp8_block_weights_for_mega_moe_native,
    )

    from torch.nn.functional import pad

    generator = torch.Generator(device="cuda").manual_seed(2171)
    fp8 = torch.float8_e4m3fn
    w1 = torch.rand(
        (2, 2 * intermediate, hidden), generator=generator, device="cuda"
    ).to(fp8)
    w2 = torch.rand((2, hidden, intermediate), generator=generator, device="cuda").to(
        fp8
    )
    s1 = (
        torch.rand(
            (2, 2 * intermediate // 128, hidden // 128),
            generator=generator,
            device="cuda",
        )
        + 0.25
    )
    s2 = (
        torch.rand(
            (2, hidden // 128, intermediate // 128), generator=generator, device="cuda"
        )
        + 0.25
    )
    s2_padded = pad(s2, (0, (-s2.shape[-1]) % 4))
    packed_hidden = hidden if compact else physical
    extra = packed_hidden - hidden

    def reference(first, second):
        return transform_fp8_block_weights_for_mega_moe(
            (
                pad(first.view(torch.uint8), (0, extra)).view(fp8),
                pad(s1, (0, extra // 128), value=1),
            ),
            (
                pad(second.view(torch.uint8), (0, 0, 0, extra)).view(fp8),
                pad(s2, (0, 0, 0, extra // 128), value=1),
            ),
        )

    packed = transform_fp8_block_weights_for_mega_moe_native(
        (w1, s1),
        (w2, s2_padded),
        padded_hidden=packed_hidden,
    )
    assert all(
        torch.equal(a, b) for a, b in zip(packed, reference(w1, w2), strict=True)
    )
    new_w1, new_w2 = (
        w1.view(torch.uint8).flip((0,)).view(fp8),
        w2.view(torch.uint8).flip((0,)).view(fp8),
    )
    # A contiguous slice can be misaligned. Reject it before overwriting L1.
    original_l1 = packed[0].clone()
    misaligned_l2 = packed[1].new_empty((packed[1].numel() + 1,))[1:].view_as(packed[1])
    with pytest.raises(ValueError, match="16-byte aligned"):
        transform_fp8_block_weights_for_mega_moe_native(
            (new_w1, s1),
            (new_w2, s2_padded),
            padded_hidden=packed_hidden,
            out=(packed[0], misaligned_l2),
        )
    assert torch.equal(packed[0], original_l1)

    updated = transform_fp8_block_weights_for_mega_moe_native(
        (new_w1, s1),
        (new_w2, s2_padded),
        padded_hidden=packed_hidden,
        out=packed,
    )
    assert all(
        a.data_ptr() == b.data_ptr() for a, b in zip(updated, packed, strict=True)
    )
    assert all(
        torch.equal(a, b)
        for a, b in zip(updated, reference(new_w1, new_w2), strict=True)
    )
