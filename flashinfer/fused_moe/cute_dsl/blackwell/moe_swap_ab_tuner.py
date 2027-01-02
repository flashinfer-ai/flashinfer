"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""Tactics for Blackwell MoE with weights on A and routed activations on B."""

import itertools
from typing import Any, List, Tuple

import torch


SWAP_AB_ROUTE_TILES = (16, 32, 64, 128, 256)


def get_swap_ab_gemm_valid_tactics(tile_size: int) -> List[Tuple]:
    if tile_size not in SWAP_AB_ROUTE_TILES:
        raise ValueError(f"Unsupported swap-AB routing tile: {tile_size}")
    return [
        (
            (128 * cta_group_size * channel_tiles, tile_size),
            (cta_group_size, 1),
            False,
        )
        for cta_group_size, channel_tiles in ((1, 1), (2, 1), (2, 2))
    ]


ALL_SWAP_AB_MOE_TACTICS = [
    (route_tile, gemm1, gemm2, k_steps)
    for route_tile in SWAP_AB_ROUTE_TILES
    for gemm1 in get_swap_ab_gemm_valid_tactics(route_tile)
    for gemm2 in get_swap_ab_gemm_valid_tactics(route_tile)
    for k_steps in itertools.product((4, 8), repeat=2)
]

DEFAULT_SWAP_AB_MOE_TACTIC = (
    128,
    ((128, 128), (1, 1), False),
    ((128, 128), (1, 1), False),
    (None, None),
)


def _is_canonical_swap_ab_gemm(gemm: Any) -> bool:
    if type(gemm) is not tuple or len(gemm) != 3:
        return False
    tiler, cluster, raster = gemm
    return (
        type(tiler) is tuple
        and len(tiler) == 2
        and type(tiler[0]) is int
        and type(tiler[1]) is int
        and type(cluster) is tuple
        and len(cluster) == 2
        and type(cluster[0]) is int
        and type(cluster[1]) is int
        and type(raster) is bool
    )


def canonicalize_swap_ab_tactic(tactic: Any) -> Tuple:
    """Canonicalize the swap-AB tactic from Python or JSON.

    Accepts the 4-field ``(tile_size, gemm1, gemm2, k_steps_pair)`` tuple and
    also tolerates legacy 5-field tuples carrying a trailing scheduler boolean.
    Always returns the 5-tuple ``(tile_size, gemm1, gemm2, k_steps_pair,
    use_dynamic)``.
    """
    # Fast path for already-canonical tuple tactics (avoids recursive as_tuple
    # rebuild while preserving exact bool/int type checks and nested-list support).
    if type(tactic) is tuple:
        n = len(tactic)
        if n == 5:
            tile_size, gemm1, gemm2, k_steps, use_dynamic = tactic
        elif n == 4:
            tile_size, gemm1, gemm2, k_steps = tactic
            use_dynamic = True
        else:
            tile_size = None
            gemm1 = gemm2 = k_steps = use_dynamic = None
        if (
            type(tile_size) is int
            and type(use_dynamic) is bool
            and type(k_steps) is tuple
            and len(k_steps) == 2
            and (
                k_steps[0] is None or (type(k_steps[0]) is int and k_steps[0] in (4, 8))
            )
            and (
                k_steps[1] is None or (type(k_steps[1]) is int and k_steps[1] in (4, 8))
            )
            and _is_canonical_swap_ab_gemm(gemm1)
            and _is_canonical_swap_ab_gemm(gemm2)
        ):
            return tactic if n == 5 else (tile_size, gemm1, gemm2, k_steps, True)
    if not isinstance(tactic, (tuple, list)) or len(tactic) not in (4, 5):
        raise ValueError(
            "swap-AB tactic must be (tile_size, gemm1, gemm2, k_steps_pair)"
        )

    def as_tuple(value):
        if isinstance(value, (tuple, list)):
            return tuple(as_tuple(item) for item in value)
        return value

    result = as_tuple(tactic)
    if len(result) == 5:
        tile_size, gemm1, gemm2, k_steps, use_dynamic = result
        if type(use_dynamic) is not bool:
            raise ValueError("Dynamic scheduling choice must be a boolean")
    else:
        tile_size, gemm1, gemm2, k_steps = result
        use_dynamic = True
    if not isinstance(gemm1, tuple) or not isinstance(gemm2, tuple):
        raise ValueError("GEMM sub-tactics must be tuples or lists")
    if len(gemm1) != 3 or len(gemm2) != 3:
        raise ValueError("swap-AB GEMM sub-tactics must use the Blackwell format")
    if not isinstance(k_steps, tuple) or len(k_steps) != 2:
        raise ValueError("k_steps_pair must contain FC1 and FC2 depths")
    if any(
        depth is not None and (type(depth) is not int or depth not in (4, 8))
        for depth in k_steps
    ):
        raise ValueError("Blackwell K-step depths must be None (automatic), 4, or 8")
    return (tile_size, gemm1, gemm2, k_steps, use_dynamic)


def get_valid_swap_ab_tactics(runner, inputs: List[torch.Tensor]) -> List[Tuple]:
    import cutlass

    from ....cute_dsl.utils import torch_to_cutlass_dtype
    from ..moe_utils import get_max_num_permuted_tokens
    from .moe_swap_ab_kernel import Sm100BlockScaledGroupedGemmKernel

    x = inputs[0]
    w1_weight, w2_weight = runner._weights_for_tuning(inputs)
    is_mxfp8 = runner.quant_mode in ("w4a8", "mxfp8")
    weight_packing = 1 if runner.quant_mode == "mxfp8" else 2
    activation_dtype = cutlass.Float8E4M3FN if is_mxfp8 else cutlass.Float4E2M1FN
    weight_dtype = (
        cutlass.Float8E4M3FN if runner.quant_mode == "mxfp8" else cutlass.Float4E2M1FN
    )
    sf_dtype = cutlass.Float8E8M0FNU if is_mxfp8 else cutlass.Float8E4M3FN
    sf_vec_size = 32 if is_mxfp8 else 16
    if runner.use_per_token_activation:
        if runner.output_dtype not in (torch.float16, torch.bfloat16):
            return []
        gemm1_c_dtype = torch_to_cutlass_dtype(runner.output_dtype)
    else:
        gemm1_c_dtype = activation_dtype
    gemm2_c_dtype = torch_to_cutlass_dtype(runner.output_dtype)

    # Heuristic: standard top-k routing assigns distinct experts per token (at
    # most num_tokens rows per expert); duplicate expert IDs are still valid at
    # runtime, so this cap only prunes oversized routing tiles.
    num_tokens = x.shape[0]
    max_route_tile = (
        max(16, 1 << (num_tokens - 1).bit_length()) if num_tokens > 0 else 16
    )

    def tactic_ok(tactic):
        tile_size, gemm1, gemm2, k_steps = tactic
        if tile_size > max_route_tile:
            return False
        route_slots = get_max_num_permuted_tokens(
            x.shape[0], runner.top_k, runner.num_local_experts, tile_size
        )
        for weight, gemm, output_dtype, depth in (
            (w1_weight, gemm1, gemm1_c_dtype, k_steps[0]),
            (w2_weight, gemm2, gemm2_c_dtype, k_steps[1]),
        ):
            mma_tiler_mn, cluster_shape_mn, _ = gemm
            if not Sm100BlockScaledGroupedGemmKernel.can_implement(
                m=weight.shape[1],
                n=route_slots,
                k=weight.shape[2] * weight_packing,
                output_dtype=output_dtype,
                activation_dtype=activation_dtype,
                weight_dtype=weight_dtype,
                sf_dtype=sf_dtype,
                sf_vec_size=sf_vec_size,
                mma_tiler_mn=mma_tiler_mn,
                cluster_shape_mn=cluster_shape_mn,
                k_steps=depth,
            ):
                return False
        return True

    return [tactic for tactic in ALL_SWAP_AB_MOE_TACTICS if tactic_ok(tactic)]
