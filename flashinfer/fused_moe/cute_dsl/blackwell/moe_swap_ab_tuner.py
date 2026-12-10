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
    (route_tile, gemm1, gemm2, k_steps, use_clc)
    for route_tile in SWAP_AB_ROUTE_TILES
    for gemm1 in get_swap_ab_gemm_valid_tactics(route_tile)
    for gemm2 in get_swap_ab_gemm_valid_tactics(route_tile)
    for k_steps in itertools.product((4, 8), repeat=2)
    for use_clc in (False, True)
]

DEFAULT_SWAP_AB_MOE_TACTIC = (
    128,
    ((128, 128), (1, 1), False),
    ((128, 128), (1, 1), False),
    (None, None),
    True,
)


PRQ2_OPERAND_A_CHOICES = ("tmem", "shared", "slab", "tsfa")


def canonicalize_swap_ab_tactic(tactic: Any) -> Tuple:
    """Canonicalize the swap-AB tactic from Python or JSON.

    Five fields: (tile_size, gemm1, gemm2, k_steps_pair, use_clc). PRQ2 tactics
    add a sixth field, the operand-A placement of FC1 and FC2: "tmem" where
    eligible, "shared", or "slab" (TMEM stages reused across one expert's route
    tiles). One string applies to both GEMMs; a five-field tactic means "tmem".
    The canonical form is a (gemm1, gemm2) pair. An optional seventh field is
    the FC1 epilogue warp count, 4 (default) or 8 (two epilogue warpgroups).
    """
    if not isinstance(tactic, (tuple, list)) or len(tactic) not in (5, 6, 7):
        raise ValueError(
            "swap-AB tactic must be (tile_size, gemm1, gemm2, k_steps_pair, use_clc"
            "[, prq2_operand_a[, fc1_epilogue_warps]])"
        )

    def as_tuple(value):
        if isinstance(value, (tuple, list)):
            return tuple(as_tuple(item) for item in value)
        return value

    result = as_tuple(tactic)
    if len(result) == 5:
        result = result + ("tmem",)
    if len(result) == 6:
        result = result + (4,)
    _, gemm1, gemm2, k_steps, use_clc, operand_a, epilogue_warps = result
    if isinstance(operand_a, str):
        operand_a = (operand_a, operand_a)
        result = result[:5] + (operand_a, epilogue_warps)
    if type(epilogue_warps) is not int or epilogue_warps not in (4, 8):
        raise ValueError("FC1 epilogue warps must be 4 or 8")
    if len(operand_a) != 2 or any(a not in PRQ2_OPERAND_A_CHOICES for a in operand_a):
        raise ValueError(
            f"PRQ2 operand-A placement must be one of {PRQ2_OPERAND_A_CHOICES}, "
            "or a (gemm1, gemm2) pair of them"
        )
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
    if type(use_clc) is not bool:
        raise ValueError("CLC scheduling choice must be a boolean")
    return result


def get_valid_swap_ab_tactics(runner, inputs: List[torch.Tensor]) -> List[Tuple]:
    import cutlass

    from ....cute_dsl.utils import torch_to_cutlass_dtype
    from ..moe_utils import (
        PRQ_A4_MODES,
        PRQ_SEED_FORMATS,
        get_max_num_permuted_tokens,
        prq_reduction_size,
    )
    from .moe_swap_ab_kernel import Sm100BlockScaledGroupedGemmKernel

    x = inputs[0]
    w1_weight, w2_weight = runner._weights_for_tuning(inputs)
    is_mxfp8 = runner.quant_mode in ("w4a8", "mxfp8")
    prq2 = runner.quant_mode in PRQ_A4_MODES
    # Elements per stored weight byte: FP8 1, packed FP4 2; PRQ uint8 seed bytes
    # through prq_reduction_size.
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

    def tactic_ok(tactic):
        tile_size, gemm1, gemm2, k_steps, _ = tactic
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
                k=(
                    prq_reduction_size(runner.quant_mode[:4], weight.shape[2])
                    if prq2
                    else weight.shape[2] * weight_packing
                ),
                output_dtype=output_dtype,
                activation_dtype=activation_dtype,
                weight_dtype=weight_dtype,
                sf_dtype=sf_dtype,
                sf_vec_size=sf_vec_size,
                mma_tiler_mn=mma_tiler_mn,
                cluster_shape_mn=cluster_shape_mn,
                k_steps=depth,
                prq2_weights=prq2,
                # Seed bytes per 32 weights = int32 words per 128 weights.
                seed_unit_words=PRQ_SEED_FORMATS[runner.quant_mode[:4]][0]
                if prq2
                else 8,
            ):
                return False
        return True

    valid = [tactic for tactic in ALL_SWAP_AB_MOE_TACTICS if tactic_ok(tactic)]
    if not prq2:
        return valid + _with_eight_epilogue_warps(runner, valid, "tmem", x.device)
    # PRQ2: each GEMM decodes operand A into TMEM where it fits, into a reused
    # TMEM slab (M128/M256 at K512, static schedule only), or into shared
    # memory. Per GEMM: tmem or slab; plus shared for both. Ineligible GEMMs
    # keep "tmem", which the launcher maps to shared operand A.
    result = []
    for tactic in valid:
        options = [
            ("tmem", "slab")
            if gemm[0][0] <= 256 and depth in (None, 8) and not tactic[4]
            else ("tmem",)
            for gemm, depth in zip((tactic[1], tactic[2]), tactic[3], strict=True)
        ]
        result += [tactic + ((a1, a2),) for a1 in options[0] for a2 in options[1]]
        # "tsfa": TMEM SFA with the shared scale block where it costs an A stage
        # (e.g. M512 at K256, route 128 at K512); one extra variant per tactic.
        tsfa = [
            Sm100BlockScaledGroupedGemmKernel.prq2_tsfa_differs(
                gemm[0][0], gemm[0][1], depth
            )
            for gemm, depth in zip((tactic[1], tactic[2]), tactic[3], strict=True)
        ]
        if any(tsfa):
            placement = ("tsfa" if tsfa[0] else "tmem", "tsfa" if tsfa[1] else "tmem")
            result.append(tactic + (placement,))
        if any(
            Sm100BlockScaledGroupedGemmKernel.prq2_tmem_a_fits(
                gemm[0][0], gemm[0][1], depth
            )
            for gemm, depth in zip((tactic[1], tactic[2]), tactic[3], strict=True)
        ):
            result.append(tactic + (("shared", "shared"),))
    return result + _with_eight_epilogue_warps(runner, result, None, x.device)


# Route tiles at which 8 FC1 epilogue warps are offered: the epilogue of a wide
# accumulator is long enough to matter against the main loop (large prefill).
EIGHT_EPILOGUE_WARP_ROUTE_TILES = (128, 256)


def _with_eight_epilogue_warps(runner, tactics, operand_a, device):
    """FC1 variants with two epilogue warpgroups, large route tiles.

    Only the gathered FC1 with an activation and FP4 or 16-bit output supports
    them; SF32 gated outputs (MXFP8) keep 4 warps. Offered on SM100/SM103,
    where they are tested.
    """
    from ....tllm_enums import ActivationType
    from ....utils import get_compute_capability

    if get_compute_capability(device) not in ((10, 0), (10, 3)):
        return []
    if runner.quant_mode in ("w4a8", "mxfp8") or ActivationType(
        runner.activation_type
    ) not in (
        ActivationType.Swiglu,
        ActivationType.GegluTanh,
        ActivationType.Relu2,
        ActivationType.ClampedRelu2,
    ):
        return []
    extra = []
    for tactic in tactics:
        if tactic[0] not in EIGHT_EPILOGUE_WARP_ROUTE_TILES:
            continue
        fields = tactic if operand_a is None else tactic + (operand_a,)
        extra.append(fields + (8,))
    return extra
