# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# O is the output accumulator and l the row sum of P.
# ruff: noqa: E741
"""Online softmax of the sm_120 FP8-PV attention kernel, in log2 units, one 128-key tile at a time.

From the raw scores of the tile of a warp to the E4M3 P of the PV MMA, its row sums and its 16-key block sums:
P = E4M3(2^(c s - a + T)), with c the score scale (the multiplier of the raw scores in log2 units), a the anchor of a
row (the running maximum of c s) and T = RESCALE_THRESHOLD.
    * Landing (I-ExpCast, land_pack): one FMA per score pair puts t = c s - a + T on the f32 subnormal grid as
      K0 + (c s - a) 2^10 ulps, K0 the f16 bit pattern of 2^T, so the low 16 bits are the f16 pattern of a
      piecewise-linear 2^t; a saturating pack flushes everything below the grid (and -inf) to +0.
    * Landing paths, behind a warp-uniform index (expcast_guard): one FMA per pair with the subnormal multiplier
      c 2^-139, which needs it exact on the grid (c a multiple of 2^-10: the power-of-two scales of the preparation
      from 2^MIN_SCORE_LOG2 up) and finite anchors; otherwise c s - a in the normal domain, then a second FMA.
    * Lazy rescale (softmax_tile): a tile is landed with the current anchors first; a max tree over the landed
      patterns tells whether some score exceeds an anchor by more than T or is not finite (landed_flags).
    * Only then does the warp take the exact tile max, move the anchors, rescale O, the row sums and the pending block
      sums by 2^(old - new), and land the tile again.
    * P and sums (land_finish): cvt.rn.satfinite.e4m3x2.f16x2 codes P. The row sum is that of the quantized P, the P
      the PV multiplies: the E4M3 pairs go back to f16x2 (exact) into f16x2 trees per row, grouped by 16-key block.
    * Block sums and mask (land_finish): a quad reduce-scatter of the per-block nodes gives every lane the sums of
      two blocks as a BF16 pair, the B fragment of the means MMA; a 4-bit warp-uniform mask of the 32-key quarters
      with a nonzero P byte lets the PV skip the others.
P words of a thread:
    P[4 i + e]    the packed E4M3 word of quarter i at element e
    P[16..17]     the block sums of the step for its rows g and g + 8
    P[18..19]     those of the step before (the first of a pair)
    P[20]         the quarter mask
The PTX blocks (expcast_guard, land_pack, landed_flags, land_finish) are in ../ptx/fp8pv.py; this module holds the
flow of a tile around them.
"""

import math

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import Float32, Int32

from flashinfer.experimental.deco_bsa_q64.gqa_kernel._shared.common.expmath import (
    RN,
    scale_bf16x2,
)
from flashinfer.experimental.deco_bsa_q64.gqa_kernel._shared.constants import (
    RESCALE_THRESHOLD,
)
from flashinfer.experimental.deco_bsa_q64.gqa_kernel._shared.sm120.ptx.fp8pv import (
    _block_sums_ptx_gather,
    compare,
    expcast_guard,
)
from ..cutedsl.narrow_ptx import finish64 as finish64_with_pv_options
from .layout import KT, key_grp, key_rot
from .narrow_ptx import pack64, flags64, finish64

# The score-scale floor of this kernel: the preparation raises the score scale to a power of two of at least
# 2^MIN_SCORE_LOG2, from which the one-FMA landing's multiplier is exact on the subnormal grid
MIN_SCORE_LOG2 = -10


# ------------------------------------------------------------------------------------------------ softmax of one tile
def mask_tile(acc, q, lim, half):
    for nt in range(8):
        group = nt % 4
        quarter = nt // 4
        for e in range(2):
            key = (
                half * 64
                + 32 * quarter
                + 8 * key_grp(group)
                + ((2 * q + e) ^ key_rot(group))
            )
            ok = compare(key, Int32(lim), "lt", Int32)
            acc[nt][e] = Float32(
                cutlass.select_(ok != 0, acc[nt][e], Float32(-math.inf))
            )
            acc[nt][e + 2] = Float32(
                cutlass.select_(ok != 0, acc[nt][e + 2], Float32(-math.inf))
            )


def tile_max(acc, sc):
    """Return the exact max of the warp's S tile per row (g, g + 8; over its n-tiles and the quad), in log2 units."""
    m0 = acc[0][0]
    m1 = acc[0][2]
    for nt in range(8):
        for e in range(2):
            if nt > 0 or e > 0:
                m0 = cute.arch.fmax(m0, acc[nt][e])
                m1 = cute.arch.fmax(m1, acc[nt][2 + e])
    m0 = cute.arch.fmax(m0, cute.arch.shuffle_sync_bfly(m0, offset=1))
    m1 = cute.arch.fmax(m1, cute.arch.shuffle_sync_bfly(m1, offset=1))
    m0 = cute.arch.fmax(m0, cute.arch.shuffle_sync_bfly(m0, offset=2))
    m1 = cute.arch.fmax(m1, cute.arch.shuffle_sync_bfly(m1, offset=2))
    # The maxima are multiplied by sc, so the anchors are in log2 units for every positive scale.
    return cute.math.mul(m0, sc, rounding=RN), cute.math.mul(m1, sc, rounding=RN)


def rescale_o(O, al0, al1, q):
    """Multiply O by the factors al0, al1 of rows g, g + 8, fetched for the queries of its O^T columns (epilogue.py)."""
    fa = cute.arch.shuffle_sync(al0, 8 * q)
    fb = cute.arch.shuffle_sync(al0, 8 * q + 4)
    fc = cute.arch.shuffle_sync(al1, 8 * q)
    fd = cute.arch.shuffle_sync(al1, 8 * q + 4)
    for ct in range(8):
        O[8 * ct] = O[8 * ct] * fa
        O[8 * ct + 1] = O[8 * ct + 1] * fb
        O[8 * ct + 2] = O[8 * ct + 2] * fa
        O[8 * ct + 3] = O[8 * ct + 3] * fb
        O[8 * ct + 4] = O[8 * ct + 4] * fc
        O[8 * ct + 5] = O[8 * ct + 5] * fd
        O[8 * ct + 6] = O[8 * ct + 6] * fc
        O[8 * ct + 7] = O[8 * ct + 7] * fd


@cute.jit
def softmax_tile(
    acc,
    O,
    P,
    anc0,
    anc1,
    l0,
    l1,
    exp_path,
    sc,
    q,
    lim,
    release,
    refill,
    allowed,
    mask_if=None,
    after_release=None,
    pv_mass_skip: cutlass.Constexpr = False,
    keep_mean: cutlass.Constexpr = True,
):
    """Run the online softmax of one S tile (rows g and g + 8 of the warp); return the anchors, row sums and path.

    * P[4 i + e]: the PV fragments, P = E4M3(2^(s - anchor + T)); P[16], P[17]: the 16-key block sums of the quantized
      P, the means-MMA B fragments. The lazy rescale is that of the module docstring.
    * Keys at or past lim (the valid keys of the tile, a run-time count, or KT at trace time) are masked when mask_if is None or true.
    * release() counts the release of its stage by the warp and refill(count) refills the stage when the count says
      so (the stage ring of kernel.py); None: the phase releases nothing.
    * after_release(): a load the loop issues right behind the release and refill (its value, returned behind the
      softmax state, is used only after the softmax).
    """
    extra = Int32(0)
    na0 = anc0
    na1 = anc1
    half = Int32(allowed == 2)
    acc64 = [list(row) for row in acc]
    if cutlass.const_expr(mask_if is not None):
        scores = cute.make_rmem_tensor(cute.make_layout(32), Float32)
        for nt in cutlass.range_constexpr(8):
            for e in cutlass.range_constexpr(4):
                scores[4 * nt + e] = acc64[nt][e]
        if mask_if:
            masked = [list(row) for row in acc]
            mask_tile(masked, q, lim, half)
            for nt in cutlass.range_constexpr(8):
                for e in cutlass.range_constexpr(4):
                    scores[4 * nt + e] = masked[nt][e]
        acc64 = [[scores[4 * nt + e] for e in range(4)] for nt in range(8)]
    elif cutlass.const_expr(not isinstance(lim, int) or lim < KT):
        mask_tile(acc64, q, lim, half)
    na0 = anc0
    na1 = anc1
    # the scores stay in registers until the overflow decision, so the warp's reads of the stage ended with its MMA
    # phase; the landing and its overflow vote go first (they wait only for the QK accumulators), then the warp
    # counts the release and the warp that counts last refills the stage
    xs = pack64(acc64, sc, anc0, anc1, exp_path)
    fl = flags64(xs)
    old = Int32(0)
    if cutlass.const_expr(release is not None):
        old = release()
    if cutlass.const_expr(refill is not None):
        refill(old)
    if cutlass.const_expr(after_release is not None):
        extra = after_release()
    if (fl & 1) != 0:
        m0, m1 = tile_max(acc64, sc)
        # skip correction: the anchor moves only when the tile max exceeds it by more than T
        mv0 = compare(m0, anc0 + RESCALE_THRESHOLD, "gt", Float32)
        mv1 = compare(m1, anc1 + RESCALE_THRESHOLD, "gt", Float32)
        na0 = Float32(cutlass.select_(mv0 != 0, m0, anc0))
        na1 = Float32(cutlass.select_(mv1 != 0, m1, anc1))
        exp_path = expcast_guard(sc, na0, na1)
        al0 = Float32(
            cutlass.select_(mv0 != 0, cute.arch.exp2(anc0 - na0), Float32(1.0))
        )
        al1 = Float32(
            cutlass.select_(mv1 != 0, cute.arch.exp2(anc1 - na1), Float32(1.0))
        )
        l0 = l0 * al0
        l1 = l1 * al1
        rescale_o(O, al0, al1, q)
        # block sums still waiting for their means MMA (the first step of a pair) are not in O yet: same rescale
        if cutlass.const_expr(keep_mean):
            P[16] = scale_bf16x2(P[16], al0)
            P[17] = scale_bf16x2(P[17], al1)
        xs = pack64(acc64, sc, na0, na1, exp_path)
    # the block sums of the last two steps: P[18..19] (k - 1, the first of a pair), P[16..17] (this step)
    if cutlass.const_expr(keep_mean):
        P[18] = P[16]
        P[19] = P[17]
    if cutlass.const_expr(pv_mass_skip or not keep_mean):
        packed, l0, l1, sb, pmask = finish64_with_pv_options(
            xs,
            l0,
            l1,
            q,
            half,
            pv_mass_skip,
            keep_mean,
            block_sums=_block_sums_ptx_gather,
        )
    else:
        packed, l0, l1, sb, pmask = finish64(xs, l0, l1, q, half)
    for e in cutlass.range_constexpr(8):
        P[e] = packed[e]
    if cutlass.const_expr(keep_mean):
        P[16] = sb[0]
        P[17] = sb[1]
    P[20] = pmask
    if cutlass.const_expr(after_release is not None):
        return (na0, na1, l0, l1, exp_path), extra
    return na0, na1, l0, l1, exp_path
