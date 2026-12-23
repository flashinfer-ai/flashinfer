import pytest
import torch

from flashinfer.triton.kernels.sm_constraint_gemm import _needs_wide_b_offsets
from flashinfer.triton.sm_constraint_gemm import gemm, gemm_persistent
from flashinfer.utils import get_compute_capability


@pytest.mark.parametrize("delta", [-1, 0])
def test_b_offset_width(delta):
    # Neither stride product overflows by itself, but the sum can.
    stride_bk = 1 << 23
    stride_bn = 2**31 - 127 * stride_bk + delta
    assert _needs_wide_b_offsets(128, 2, stride_bk, stride_bn) == (delta == 0)


def test_b_offset_width_includes_masked_lanes_and_tile_step():
    assert _needs_wide_b_offsets(65, 1, 3 << 23, 1)
    assert _needs_wide_b_offsets(64, 1, 1 << 25, 1)
    assert not _needs_wide_b_offsets(65, 128, 0, 1)


@pytest.mark.parametrize("op", [gemm, gemm_persistent])
@pytest.mark.parametrize("stride", [256, 1 << 24])
def test_gemm_strided_b(op, stride):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if get_compute_capability(torch.device("cuda")) < (8, 0):
        pytest.skip("Requires SM80 or newer")
    if stride == 1 << 24 and torch.cuda.mem_get_info()[0] < 6 * 1024**3:
        pytest.skip("Need space for a 4 GiB strided allocation")

    # In the large case the last row starts at element 2**31.
    storage = torch.empty_strided(
        (129, 129), (stride, 1), dtype=torch.float16, device="cuda"
    )
    storage.fill_(1)
    storage[-1].fill_(5)

    # Taking every other row makes one 64-row K step reach 2**31.
    # Transposing the original storage exercises the N offset instead.
    for b in (storage[::2], storage.T):
        a = b.new_ones((129, b.shape[0]))
        a[-1].fill_(2)
        c = b.new_full((129, 129), 2)
        expected = torch.addmm(c.float(), a.float(), b.float())
        op(a, b, c=c, beta=1.0)
        torch.testing.assert_close(c.float(), expected, atol=0, rtol=0)
