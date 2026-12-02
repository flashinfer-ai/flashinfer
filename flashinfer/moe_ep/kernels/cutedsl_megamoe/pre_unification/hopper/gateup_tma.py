# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Device/descriptor views for canonical Hopper gate/up weights."""
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync


@cute.jit
def canonical_weight_k_view(weight: cute.Tensor, group: cutlass.Constexpr):
    """(N, K=gateup, E): load canonical K rows in grouped gate/up order."""
    n, k, experts = weight.shape
    return cute.make_tensor(
        weight.iterator,
        cute.make_layout(
            (n, (group, 2, k // (2 * group)), experts),
            stride=(
                weight.stride[0],
                (weight.stride[1], (k // 2) * weight.stride[1], group * weight.stride[1]),
                weight.stride[2],
            ),
        ),
    )


@cute.jit
def make_canonical_gateup64_tail_tma(op: cutlass.Constexpr, weight: cute.Tensor,
                                    smem_layout, tile_n: cutlass.Constexpr,
                                    tile_k: cutlass.Constexpr, num_multicast: cutlass.Constexpr = 1):
    """Keep I and G/U as distinct TMA bounds, so tail reads are zero-filled.

    The returned coordinate view has padded G64/U64 K order. The descriptor
    retains the original canonical W1 pointer, strides and real channel bound.
    """
    n, gateup, experts = weight.shape
    intermediate = gateup // 2
    split = cute.make_tensor(weight.iterator, cute.make_layout(
        (n, (intermediate, 2), experts),
        stride=(weight.stride[0], (weight.stride[1], intermediate * weight.stride[1]), weight.stride[2]),
    ))
    assert tile_k <= 64 or tile_k % 128 == 0
    copy_layout = smem_layout
    copy_tiler = (tile_n, (min(64, tile_k), max(1, tile_k // 64)))
    if cutlass.const_expr(tile_k > 128):
        pairs = tile_k // 128
        copy_layout = cute.composition(smem_layout, cute.make_layout(
            (tile_n, ((64, pairs), 2)),
            stride=(1, ((tile_n, tile_n * 128), tile_n * 64)),
        ))
        copy_tiler = (tile_n, (cute.make_layout((64, pairs), stride=(1, 64)), 2))
    atom, mapped = cpasync.make_tiled_tma_atom(
        op, split, copy_layout, copy_tiler,
        num_multicast=num_multicast,
    )
    padded = cute.make_tensor(mapped.iterator, cute.make_layout(
        (n, (64, 2, (intermediate + 63) // 64), experts),
        stride=(mapped.stride[0], (mapped.stride[1][0], mapped.stride[1][1], 64 * mapped.stride[1][0]), mapped.stride[2]),
    ))
    return atom, padded


@cute.jit
def canonical_gateup_output_view(output: cute.Tensor, group: cutlass.Constexpr = 8):
    """Virtual grouped gate/up rows, physically canonical dW1; no extra kernel."""
    experts, rows, cols = output.shape
    return cute.make_tensor(
        output.iterator,
        cute.make_layout(
            (experts, (group, 2, (rows + 2 * group - 1) // (2 * group)), cols),
            stride=(output.stride[0],
                    (output.stride[1], (rows // 2) * output.stride[1], group * output.stride[1]),
                    output.stride[2]),
        ),
    )
