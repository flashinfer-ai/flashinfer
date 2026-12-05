# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Mixed MX operand plans for the grouped and swapped MoE kernels."""

from __future__ import annotations

import cutlass

from ..spec import SF_VEC
from .blockscaled import E8M0_DTYPE, BlockScaledPlan, BlockScaledPlanSM107

E4M3 = cutlass.Float8E4M3FN
E2M1 = cutlass.Float4E2M1FN
#: The sm_100 instruction's 8-bit smem container of a sub-byte operand (``kind::mxf8f6f4``).
CONTAINER = cutlass.Int8


class BlockScaledPlanMXW48(BlockScaledPlan):
    """e4m3 activations x e2m1 weights, UE8M0 scales per 32 on both: the sm_100 / sm_103 ``kind::mxf8f6f4`` instruction at
    32 elements per step; the e2m1 weight unpacked by the TMA into the 8-bit container the instruction reads (one element
    per byte: the instruction's sub-byte operand format, :data:`CONTAINER`)."""

    IN_FMT = "mxfp4w8a"
    A_DT = E4M3
    B_DT = E2M1
    SF_DT = E8M0_DTYPE
    SF_VEC = SF_VEC["mxfp4w8a"]
    B_SMEM_DT = CONTAINER
    B_TMA_INTERNAL = CONTAINER


class BlockScaledPlanMXW48Swapped(BlockScaledPlanMXW48):
    """The swapped decode records' plan: the e2m1 weight is the kernel's A (unpacked), the e4m3 token tile its B."""

    A_DT = E2M1
    B_DT = E4M3
    A_SMEM_DT = CONTAINER
    A_TMA_INTERNAL = CONTAINER
    B_SMEM_DT = None
    B_TMA_INTERNAL = None


class BlockScaledPlanMXW48K64(BlockScaledPlanSM107):
    """e4m3 activations x e2m1 weights, UE8M0 scales per 32: the sm_107 ``kind::mxf8f6f4`` instruction at 64 elements per step
    (two scales per row and step); the packed e2m1 operand read directly (the sm_107 plan's TMA box and smem layout at
    4 bits per element)."""

    IN_FMT = "mxfp4w8a_k64"
    INST_K = 64
    A_DT = E4M3
    B_DT = E2M1
    SF_DT = E8M0_DTYPE
    SF_VEC = SF_VEC["mxfp4w8a_k64"]


class BlockScaledPlanMXW48K64Swapped(BlockScaledPlanMXW48K64):
    """The sm_107 class's swapped decode records: the e2m1 weight as A, the e4m3 tokens as B."""

    A_DT = E2M1
    B_DT = E4M3


PLANS = {"mxfp4w8a": BlockScaledPlanMXW48, "mxfp4w8a_k64": BlockScaledPlanMXW48K64}
SWAPPED_PLANS = {
    "mxfp4w8a": BlockScaledPlanMXW48Swapped,
    "mxfp4w8a_k64": BlockScaledPlanMXW48K64Swapped,
}
