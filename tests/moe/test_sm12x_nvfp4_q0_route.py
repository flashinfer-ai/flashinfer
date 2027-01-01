# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM12x NVFP4 Q0 route workspace bounds and zeroing regressions."""

import pytest
import torch

from flashinfer.cute_dsl import is_cute_dsl_available
from flashinfer.utils import is_sm12x_supported

pytestmark = pytest.mark.skipif(
    not is_cute_dsl_available(), reason="cute_dsl not available"
)


def _skip_if_not_sm12x():
    if not (torch.cuda.is_available() and is_sm12x_supported(torch.device("cuda"))):
        pytest.skip("requires an SM12x device")


@pytest.mark.parametrize(
    "num_tokens,hidden_size,top_k,num_experts",
    [
        # Wide scale_out: padded_rows=256 < padded_cols=448 (decode, total_pairs=8).
        (4, 7168, 2, 2),
        # Square decode branch: padded_rows=256 == padded_cols=256.
        (4, 4096, 2, 2),
        # Tall scale_out: padded_rows=512 > padded_cols=32 (decode).
        (4, 512, 2, 4),
        # Exact DECODE_BLOCK_N boundary: total_pairs=256 <= 256.
        (128, 512, 2, 2),
        # Prefill branch: total_pairs=260 > 256.
        (130, 512, 2, 4),
    ],
)
def test_nvfp4_q0_route_workspace_bounds_and_zeroing(
    num_tokens, hidden_size, top_k, num_experts
):
    _skip_if_not_sm12x()
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_q0_route_triton import (
        _route_meta,
        make_nvfp4_q0_route_workspace,
        nvfp4_q0_route_triton,
        nvfp4_q0_route_workspace_shapes,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(
        (num_tokens, hidden_size), generator=gen, device=device, dtype=torch.bfloat16
    )
    topk_ids = (
        torch.arange(num_tokens * top_k, device=device, dtype=torch.int32) % num_experts
    ).reshape(num_tokens, top_k)
    topk_weights = torch.full(
        (num_tokens, top_k), 1.0 / top_k, device=device, dtype=torch.float32
    )
    global_scale = torch.tensor([1.0], device=device, dtype=torch.float32)

    (ws13_n,), (ws2_n,) = nvfp4_q0_route_workspace_shapes(
        num_tokens, hidden_size, top_k, num_experts
    )
    ws13 = torch.empty((ws13_n,), device=device, dtype=torch.bfloat16)

    guard_bf16 = 131072  # 256 KiB sentinel guard immediately after workspace2
    backing_u8 = torch.full(
        ((ws2_n + guard_bf16) * 2,), 0xA5, device=device, dtype=torch.uint8
    )
    ws2 = backing_u8.view(torch.bfloat16)[:ws2_n]
    guard_u8 = backing_u8[ws2_n * 2 :]

    workspace = make_nvfp4_q0_route_workspace(
        x, topk_ids, num_experts, workspace13=ws13, workspace2=ws2
    )
    workspace.scale_out.fill_(0xFF)

    offsets, _, _, _, _ = nvfp4_q0_route_triton(
        x, topk_ids, topk_weights, num_experts, global_scale, workspace=workspace
    )
    torch.cuda.synchronize()

    corrupted = int((guard_u8 != 0xA5).sum().item())
    assert corrupted == 0, f"Out-of-bounds write past workspace2: {corrupted} bytes"

    expected_counts = torch.bincount(
        topk_ids.reshape(-1).long(), minlength=num_experts
    ).to(torch.int32)
    expected_offsets = torch.cat(
        (expected_counts.new_zeros(1), expected_counts.cumsum(0, dtype=torch.int32))
    )
    assert torch.equal(offsets, expected_offsets)

    # All-unrouted tokens exercise nvfp4_q0_route_triton end-to-end zeroing on
    # both decode and prefill paths without the quant kernel overwriting scale_out.
    unrouted_ids = torch.full_like(topk_ids, -1)
    workspace.scale_out.fill_(0xFF)
    unrouted_offsets, _, _, _, scale_out = nvfp4_q0_route_triton(
        x, unrouted_ids, topk_weights, num_experts, global_scale, workspace=workspace
    )
    torch.cuda.synchronize()
    assert torch.all(unrouted_offsets == 0)
    unzeroed = int((scale_out != 0).sum().item())
    assert unzeroed == 0, f"Unzeroed bytes in nvfp4_q0_route_triton: {unzeroed}"
    assert torch.all(guard_u8 == 0xA5)

    # Direct _route_meta check verifies both decode and prefill zero scale_out.
    workspace.scale_out.fill_(0xFF)
    _route_meta(topk_ids, topk_weights, num_experts, workspace, workspace.scale_out)
    torch.cuda.synchronize()
    unzeroed_meta = int((workspace.scale_out != 0).sum().item())
    assert unzeroed_meta == 0, f"Unzeroed bytes in _route_meta: {unzeroed_meta}"
    assert torch.all(guard_u8 == 0xA5)
