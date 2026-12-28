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
"""Shared-memory layout of the sm_120 FP8-PV attention kernel: ring stages, key order, per-lane B-fragment addresses.

Stage, what one MMA phase reads; the swizzles keep every ldmatrix and scale-word read free of bank conflicts:
    * K' of a key tile as three 32-byte atom columns (64 channels each, the three k-steps of the QK MMA over the 192
      channels of Q' and K'; 32-byte TMA swizzle), with its three scale atoms.
    * V of the tile before it: 128 keys x 128 bytes, 128-byte swizzle.
After the stages:
    * Two buffers of v_mean rows, one per pair of steps: two tiles of 8 rows x 256 bytes, 128-byte swizzle within
      each 1 KB half. The rows of an unpaired last step go to the K' region of its stage, which that phase leaves
      unread.
Key order:
    * The MMAs take the 128 keys of a tile as four quarters of 32 keys; n-tile s of a quarter covers the keys
      8 key_grp(s) + (column ^ key_rot(s)).
    * n-tiles 0 and 2 hold the first 16-key block of the quarter, 1 and 3 its second: every f16x2 pair of P that the
      softmax packs (n-tiles 2j, 2j + 1) holds one key of either block, and the block sums of the means MMA fall out
      of the row-sum tree.
    * The same permutation addresses the K' rows and scale words of the QK and the V rows of the PV, so the S
      fragments become PV fragments without shuffles.
"""

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync

from flashinfer.experimental.deco_bsa_q64.gqa_kernel._shared.constants import HEAD_DIM, QK_CHANNELS

KT = 128  # keys per tile
QT = 64  # query rows per CTA
NTHR = 128  # four warps
STAGES = 2
# k-steps of the QK MMA: one 32-byte column of K' and one scale atom per 64 channels
K_STEPS = QK_CHANNELS // 64
V_BYTES = (KT // 2) * HEAD_DIM
SF_BYTES = K_STEPS * 512
EP = 272  # epilogue row pitch (bf16 rows of 128 channels + 16 bytes)

KA_BYTES = (KT // 2) * 32  # one 32-byte K' atom column (64 channels) of a tile, 32-byte swizzle
K_CODE_BYTES = K_STEPS * KA_BYTES
K_SCALE_BYTES = K_STEPS * 32 * 8
K_BYTES = K_CODE_BYTES + K_SCALE_BYTES
V_OFF = K_BYTES  # V right behind K' (6912 = 54 x 128: the 128-byte alignment its swizzle needs)
SF_OFF = K_CODE_BYTES  # the extra K column stores the scale
VM_BYTES = 4 * 256  # each K64 selects four 16-key block means
V_PAYLOAD_BYTES = V_BYTES + VM_BYTES
# A stage holds K', V and a slot of v_mean rows. Stage 0 (the even phases) takes V with its v_mean rows; stage 1 (the odd
# phases) takes V alone, and its slot the v_mean rows of the step before the even phase that follows (the first step
# of the pair whose means that phase adds), copied by the refill of stage 0 once the even phase before it has read the
# slot. For the last phase, which reads no K', the v_mean rows of an unpaired last step go to the K' region of stage 1.
VM_OFF = V_OFF + V_BYTES  # the v_mean slot of a stage
STAGE_BYTES = V_OFF + V_PAYLOAD_BYTES
VM_PREV_OFF = STAGE_BYTES + VM_OFF  # from the shared-memory base: stage 1's slot, the first step of the pair
BAR_OFF = 2 * STAGE_BYTES  # the stages' full mbarriers, behind the stages
# per-stage release counters: one increment per warp and use of the stage
CNT_OFF = BAR_OFF + 8 * STAGES
SMEM_BYTES = BAR_OFF + 32  # the stages, their barriers and release counters: three CTAs fit an SM
# with lengths, behind them: the valid tokens of the unit's batch element (one word), which the threads read there
IDX_LIMIT = 256
INDEX_BYTES = IDX_LIMIT * 4
LEN_OFF = SMEM_BYTES + INDEX_BYTES
LEN_BYTES = 16


def key_rot(s):
    """Return the key rotation of n-tile s of a 32-key quarter: 0, 3, 4, 7 (Key order of the module docstring)."""
    return (s & 1) * 3 + (s >> 1) * 4


def key_grp(s):
    """Return the 8-key group of n-tile s within its 32-key quarter: 0, 2, 1, 3 (Key order of the module docstring)."""
    return (s & 1) * 2 + (s >> 1)


def lane_offsets(lane):
    """Return the per-lane offsets of the B-fragment loads in a stage: K' rows, K' scale words, V row, v_mean rows."""
    q = lane & 3
    g = lane >> 2
    # K' ldmatrix.x4 of n-tile pair p: matrix m = lane / 8 is n-tile 2p + m / 2, k-chunk m % 2; row = lane % 8; each
    # 32-byte atom column at a 32-byte pitch with the 32-byte swizzle (chunk ^= row bit 2)
    m = lane >> 3
    gg = lane & 7
    s0 = m >> 1
    s1 = s0 + 2
    rl_e = gg ^ key_rot(s0)
    rl_o = gg ^ key_rot(s1)
    koff_e = (16 * s0 + rl_e) * 32 + ((m & 1) ^ ((rl_e >> 2) & 1)) * 16
    koff_o = (16 * s0 + 8 + rl_o) * 32 + ((m & 1) ^ ((rl_o >> 2) & 1)) * 16
    # K' scale words: lane 4g + s reads the 16-byte chunk of the key of column g of n-tile s (word i: key + 32 i)
    sfoff = (8 * key_grp(q) + (g ^ key_rot(q))) * 16
    # V ldmatrix.trans: lane T holds the address of the key of logical k = T of the 32-key step (n-tile T % 4, column
    # 2 ((T % 16) / 4) + T / 16)
    ts = lane & 3
    vrow = 8 * key_grp(ts) + ((2 * ((lane & 15) >> 2) + (lane >> 4)) ^ key_rot(ts))
    # the offset of channel group 0 (row and swizzle chunk); group cg is at (stage base + voff) ^ (16 cg)
    voff = vrow * 128 + (vrow & 7) * 16
    # v_mean ldmatrix.x4.trans: matrix m = lane / 8 is channels 32 cp + 8 m .. + 7 of block row lane % 8 (128-byte
    # swizzle within each 1 KB half: chunk ^= row)
    row = lane & 3
    vm0 = row * 128 + ((m ^ row) * 16)
    vmoff = (vm0, vm0 ^ 64, (lane & 2) != 0)
    # the paired means MMA: block rows 0-3 (lanes with bit 2 clear) from the v_mean rows of the first step of the pair,
    # rows 4-7 from those of the second, so that one ldmatrix.trans gives every lane the rows of its blocks
    vm_pair = VM_OFF + (VM_PREV_OFF - VM_OFF) * (((lane >> 2) & 1) ^ 1)  # from stage 0's base, the shared-memory base
    return koff_e, koff_o, sfoff, voff, vmoff, vm_pair
