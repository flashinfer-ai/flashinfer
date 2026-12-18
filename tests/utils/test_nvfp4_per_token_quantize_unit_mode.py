"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

The unit-mode per-token NVFP4 quantizer (``sf_unit=2``, used for the routed
MoE mid activation) must give the same bytes as the default kernel: packed FP4
data of live rows, the whole scale-factor tensor (padding rows are zero) and the
per-token scales of live rows.
"""

import pytest
import torch

from flashinfer.cute_dsl import is_cute_dsl_available
from flashinfer.quantization.kernels.nvfp4_quantize import (
    SF_LAYOUT_128x4,
    _nvfp4_quantize_per_token_cute_dsl,
)

TILE = 128
K = 1792  # a routed-MoE intermediate size (112 scale blocks per row)

pytestmark = [
    pytest.mark.skipif(not is_cute_dsl_available(), reason="CuteDSL not available"),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
        reason="per-token NVFP4 unit mode needs Blackwell or Rubin (SM100 family)",
    ),
]


def _routed_activation(num_tokens, seed, num_experts=64, top_k=4, k=K):
    """A grouped, tile-padded activation like the one between the two MoE GEMMs."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    probs = torch.softmax(torch.randn(num_experts, device="cuda", generator=g), 0)
    counts = torch.multinomial(
        probs, num_tokens * top_k, replacement=True, generator=g
    ).bincount(minlength=num_experts)
    padded = (counts + TILE - 1) // TILE * TILE
    start = torch.cumsum(padded, 0) - padded
    limits = torch.repeat_interleave((start + counts).to(torch.int32), padded // TILE)
    total = int(padded.sum())
    x = (torch.randn(total, k, device="cuda", generator=g) * 3).to(torch.bfloat16)
    x[::17, 5::11] = 0  # zero blocks
    x[3::29] = 0  # all-zero rows
    x[7::31] *= 1e-6  # tiny rows
    x[11::37] *= 1e4  # large rows
    valid = torch.tensor([total], dtype=torch.int32, device="cuda")
    return x, limits, valid


def _quantize(x, limits, valid, sf_unit):
    scale = torch.tensor(1.0 / (448 * 6.0), dtype=torch.float32, device="cuda")
    return _nvfp4_quantize_per_token_cute_dsl(
        x,
        scale,
        sf_layout=SF_LAYOUT_128x4,
        enable_pdl=False,
        nvfp4_4over6=None,
        valid_rows=valid,
        row_limits=limits,
        rows_per_group=TILE,
        sf_rows_per_group=TILE,
        sf_unit=sf_unit,
    )


@pytest.mark.parametrize("num_tokens,seed", [(1, 0), (300, 1), (1224, 2), (4096, 3)])
def test_unit_mode_matches_default(num_tokens, seed):
    x, limits, valid = _routed_activation(num_tokens, seed)
    fp4_ref, sf_ref, pts_ref = _quantize(x, limits, valid, sf_unit=0)
    fp4, sf, pts = _quantize(x, limits, valid, sf_unit=2)
    rows = torch.arange(x.shape[0], device="cuda")
    live = rows < limits[rows // TILE]
    assert live.any()
    torch.testing.assert_close(fp4[live], fp4_ref[live], rtol=0, atol=0)
    torch.testing.assert_close(sf, sf_ref, rtol=0, atol=0)
    torch.testing.assert_close(pts[live], pts_ref[live], rtol=0, atol=0)


def test_unit_mode_ignored_when_not_eligible():
    """fp16 input is outside unit mode: the request must still give the default result."""
    x, limits, valid = _routed_activation(300, 4)
    x = x.to(torch.float16)
    ref = _quantize(x, limits, valid, sf_unit=0)
    out = _quantize(x, limits, valid, sf_unit=2)
    rows = torch.arange(x.shape[0], device="cuda")
    live = rows < limits[rows // TILE]
    torch.testing.assert_close(out[0][live], ref[0][live], rtol=0, atol=0)
    torch.testing.assert_close(out[1], ref[1], rtol=0, atol=0)
    torch.testing.assert_close(out[2][live], ref[2][live], rtol=0, atol=0)
