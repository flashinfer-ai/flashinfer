"""``trtllm::reswizzle_sf`` fake output size (#10907).

The fake implementation sized its output with ``round_up(cols, 4)`` instead
of ``round_up(sf_cols, 4)``, making the fake tensor 16x (NVFP4) / 32x
(MXFP8) too large and breaking ``FakeTensorMode`` shape inference.  The
concrete op returns ``round_up(total_rows, 128) * round_up(sf_cols, 4)``
elements; these CPU tests pin the fake to the same size.
"""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import flashinfer.fused_moe.utils  # noqa: F401  (registers the custom op)
from flashinfer.fused_moe.utils import compute_swizzled_sf_shape
from flashinfer.utils import ceil_div, round_up


@pytest.mark.parametrize(
    "rows,cols,scaling_vector_size",
    [(64, 1024, 16), (256, 2048, 16), (128, 1024, 32)],
)
def test_reswizzle_sf_fake_size(rows, cols, scaling_vector_size):
    sf_cols = ceil_div(cols, scaling_vector_size)
    padded_rows, padded_sf_cols = compute_swizzled_sf_shape(rows, sf_cols)
    sf = torch.empty(2 * padded_rows * padded_sf_cols, dtype=torch.uint8)

    with FakeTensorMode() as mode:
        fake_out = torch.ops.trtllm.reswizzle_sf(
            mode.from_tensor(sf), rows, cols, scaling_vector_size
        )

    expected = round_up(2 * rows, 128) * round_up(sf_cols, 4)
    assert fake_out.shape == (expected,)
