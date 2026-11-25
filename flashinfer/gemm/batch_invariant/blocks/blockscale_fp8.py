# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Scale promotion parameters and tensor views shared by the block-scale FP8 MoE kernels."""

from __future__ import annotations

import cutlass.cute as cute

from ..generator import Knobs

TMEM_COLS = 512  # the accumulator ring's budget: the dense body's 512 TMEM columns
MAX_ACC_STAGES = 8  # the ring's depth is capped: beyond it the hand-off barriers cost more than the latency they hide (empirical)
NUM_PROMO_GROUPS = 2  # the promotion warps: two warpgroups, each owning every other epilogue subtile (a column half) of the tile
NUM_PROMO_WARPS = 4 * NUM_PROMO_GROUPS
# register budgets per thread (setmaxnreg): the promotion warps hold the running sum and two blocks' partials, the rest little;
# the sum over the warps stays within the register file
PROMO_REGS = 224
UNIFORM_REGS = 56
PROMO_BATCH = 2  # subtiles of a group's half loaded from TMEM before their fmas: the register budget's bound at the 256-wide tile
NUM_SCALE_STAGES = 16  # the scale ring's depth in blocks: blocks whose scales wait in smem ahead of the promotion; deeper than the operand
# ring plus the accumulator ring, so the operand stage is always the producer's binding wait (empirical)


def acc_stages_for(knobs: Knobs) -> int:
    """The accumulator ring's depth for the record: one stage per K block in flight between the MMA warp and the promotion, as many
    as the TMEM holds for the tile (`TMEM_COLS // tile_n`, at most `MAX_ACC_STAGES`): 4 at tile N 128, 8 below. A placement: the
    stage a block lands in never enters the fold (Lean `promoteLoop`: the stage index is erased)."""
    return max(2, min(MAX_ACC_STAGES, TMEM_COLS // knobs.tile_n))


def _vec4(t: cute.Tensor, coord):
    """A 4-element view of ``t`` from ``coord`` along its contiguous mode (the 16-byte copy or read of four consecutive block scales);
    the callers take this path only where the address is 16-byte aligned, which the pointer then asserts."""
    return cute.make_tensor(
        (t.iterator + cute.crd2idx(coord, t.layout)).align(16), cute.make_layout((4,))
    )


def _elem(t: cute.Tensor, coord):
    """A one-element view of ``t`` at ``coord`` (the copy atoms move tensors)."""
    return cute.make_tensor(
        t.iterator + cute.crd2idx(coord, t.layout), cute.make_layout((1,))
    )
