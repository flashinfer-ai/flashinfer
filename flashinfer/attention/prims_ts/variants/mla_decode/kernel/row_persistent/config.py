# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Static configuration of the row-persistent sparse MLA kernel (``kernel.py``)."""

from itertools import accumulate

HEADS = 96
D_QK = 576
D_V = 512
D_ROPE = D_QK - D_V
KT = 64  # selected keys per tile
KB = 64  # MMA K per instruction
KV_STAGES = 4
P_STAGES = 3
THREADS = 512
O_COL0 = 0  # O^T block b at b * HEADS
Q_COL0 = 4 * HEADS  # 384
S_COL0 = Q_COL0 + D_V // 4  # 512
TMEM_COLS = S_COL0 + KT  # 576
# scaled_pv: UE8M0 scale columns in the TMEM that Q k-block 7 frees when it lives in SMEM.
SFA_COL = Q_COL0 + (D_V - KB) // 4  # 496
SFB_COL = SFA_COL + 4  # + 4 * P stage
# scaled_pv: largest anchor - reference before O^T is rescaled. The running sum is relative
# to the reference, so it can reach 2**REF_MOVE_BINADES times the row's exact-max sum.
REF_MOVE_BINADES = 32
MMA_WARP = 12
QLOAD_WARP = 13
GATHER_WARPS = (3, 7, 14, 15)
ROWS_PER_GATHER = KT // len(GATHER_WARPS)  # 16

# Row-id ring between the scheduler (gather warp 3) and every role. It has no empty barrier:
# entry e is rewritten for row e + 8, and the gather warp cannot get that far ahead of the
# slowest reader (the epilogue, at most about two rows behind) because its stages are freed
# only by PV, which waits for the epilogue's o_free of the previous row.
TOK_RING = 8
EPI_TILE = (128, 96)  # one O^T d-block: (d, head) = (MMA M, MMA N); output is M-major
EPI_STAGES = 2  # 2 x 24 KB: the Q staging buffer

# mbarriers: (name, stages, arrivals per phase, producer -> consumers).
BARRIERS = (
    (
        "kv_ready",
        KV_STAGES,
        len(GATHER_WARPS),
        "gathers (TMA tx) -> MMA, softmax masks",
    ),
    ("kv_free", KV_STAGES, 1, "PV commit -> gathers"),
    ("s_ready", 1, 1, "QK commit -> softmax"),
    ("s_free", 1, 6, "softmax warps -> MMA (next QK)"),
    ("p_ready", P_STAGES, 6, "softmax warps (P^T, alpha) -> MMA"),
    ("p_free", P_STAGES, 1, "PV commit -> softmax"),
    ("corr_req", 1, 1, "MMA -> correction warps (O^T rescale)"),
    ("corr_done", 1, 4, "correction warps -> MMA"),
    ("o_ready", 1, 1, "last PV commit of a row -> epilogue"),
    ("o_free", 1, 4, "epilogue O^T loads -> MMA (next row's PV)"),
    ("q_stage_ready", 1, 1, "Q latent TMA (tx) -> Q-to-TMEM copy"),
    ("q_stage_free", 1, 4, "copy and epilogue staging -> Q TMA warp"),
    ("q_tmem_ready", 1, 4, "Q-to-TMEM copy -> MMA"),
    ("q_tmem_free", 1, 1, "a row's last QK commit -> Q-to-TMEM copy"),
    ("qr_ready", 2, 1, "RoPE-Q TMA (tx) -> MMA"),
    ("qr_free", 2, 1, "a row's last QK commit -> Q TMA warp"),
    ("norm_ready", 2, 6, "softmax 1/sum, by row parity -> epilogue"),
    ("tok_full", TOK_RING, 1, "scheduler -> every role (row-id ring)"),
    ("clc", 1, 1, "CLC response (tx) -> scheduler"),
)
# accumulate(initial=0) yields one more value (the total) than there are barriers.
BARRIER_OFFSET = dict(
    zip(
        (name for name, *_ in BARRIERS),
        accumulate((stages for _, stages, *_ in BARRIERS), initial=0),
        strict=False,
    )
)
BARRIER_SLOTS = sum(stages for _, stages, *_ in BARRIERS)
