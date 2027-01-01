# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDP item stages shared by the replay GDP (gdp.py) and the fused conv + GDP kernel (fused.py).

`GdpStages` is a mixin: the kernel class supplies the item loop (`kernel`), and these methods supply the three role
bodies (`_w0_item`, `_w1_item`, `_math_item`) and the stages they call: the checkpoint-state TMA atoms, TMEM drains,
the old-K / old-U staging, the history Gram result, D, the inverse, the solve and output epilogue, the checkpoint fold
and store, the item header and the per-item retire.

Roles: W0 = warp 0 (loads, coefficient panel, inverse, g-ring append, checkpoint store), W1 = warp 1 (tcgen05 issue,
old-U / V staging), math = warps 2..5. Per item, the scalars hist_len (P) and valid_len are request r's entries of the
[B] tensors of the same names, and base is the item's window base (canonical: ring_start mod R; banked: the history
origin), with the batch_idx / head_idx of the (request, head) item.

SMEM buffers: SS = sState (the checkpoint, or its FP16 operand copy), SX = sX (the X panel: K / Q rows), SC =
sHistGram (the history Gram), SKT = sKt (staged old K; also the V home), UW = sUW / sOldU (staged old U; epilogue
scratch). sPanel holds the coefficient panel.

Attributes the kernel class sets (compile-time):
  small_batch          one item per CTA (grid == items); every signal is an mbarrier. Off the small-batch path the
                       thread-produced signals are named barriers (NBAR_* below).
  tokens               T, the draft tokens per request and step (1..8).
  compact_panel        the X panel holds K rows 0..3T-1 and Q rows from query_row = max(3T, 8) instead of 24 K rows + 8
                       Q rows, so R / H and the solve cover 16 targets instead of 32. Used at T <= 4. At T1 / T2 K
                       rows 3T..7 are padding (zeroed once per CTA with the other dead rows), so the U targets and the
                       queries sit in separate 8-target tiles, as at T3 / T4.
  narrow_panel         (separate float8_e4m3fn GDP at gdp.NARROW_PANEL_T) the wide panel's forms (source
                       blocks, U quantizer, row-pair stores) with query_row = 16 (T5) / 18 (T6) and 24 targets: R / H and
                       the solve cover 24 targets instead of 32; T6's tile 2 holds U rows 16, 17 and the queries.
  unified_staging      one old-K / old-U staging body for the flush and non-flush paths, the flush tail in a loop with
                       an opaque trip count (smaller code; compiled only when CTAs share an SM).
  column_inverse       W0 inverts the 8x8 diagonal blocks by columns (`_inverse_cols`) and loads its gate-table words
                       before the gram_done wait.
  inverse_packed_f32x2 with column_inverse: `_inverse_cols` pairs adjacent independent FP32 products and FMAs in
                       packed f32x2 operations. Same operands, order and RN rounding, so the values are byte-identical;
                       W0 runs fewer instructions.
  inverse_branchless_select
                       with column_inverse: every W0 lane selects its diagonal-block input column from the coefficient
                       rows without the lane < 24 branch. Lanes 24..31 invert their own copy of block 2 and store
                       nothing, and segment shuffles stay within 8 lanes. Byte-identical values, fewer W0 instructions.
  zero_inactive_out    store +0 into the output rows of tokens >= valid_len and of padding items (always on in the
                       replay GDP; a compile-time option of the fused kernel, off by default).
  mailbox_words        metadata words per mailbox buffer past the common ones (slot, P, base, valid_len, opaque zero,
                       next item); the fused kernel adds the conv-state line and the conv position.
  raw_gates            beta and log_alpha are computed from the in_proj logits (the fused kernel).
  smem_conv            the fused kernel (fused.py): the conv runs on SMEM-staged raw inputs, K / Q on the math warps
                       (in place in SX, `_conv_kq`), V on W1 (in the V home, `_conv_v`, after W1's old-U staging). W0
                       issues the new Gram once SX holds the conv's K / Q (`_w0_issue_gram`) and, on flush, the first
                       fold half (`_w0_issue_fold0`); W1 waits gram_done instead of issuing it. sPanel and SC first
                       hold the item's V / K-Q conv weights. u_retired orders W1's V-weight reads before W0's panel
                       writes. inverse_ready is an mbarrier (32 W0 arrivals), not named barrier 4. Between the solve
                       and the next item's writers the per-item retire is the only sync.
  w0_builds_gate_tables  smem_conv: True has W0 build the gate tables (`_w0_tables`). False has math warp 2 build them,
                       as on the other paths: it loads the gates before the K / Q conv and builds the tables after the
                       conv's publish, and gate_tables_ready is an mbarrier of its 32 arrivals that W0 also waits.
                       fused.py sets it to `not fused_gate_tables_on_math_warp`.
  w0_pdl_wait          W0 also executes griddepcontrol.wait in every `_w0_item` (the fused kernel with pdl). The fused
                       kernel's W0 prologue already waits before the item loop, so this wait returns at once. The
                       replay GDP places its waits in its kernel body.
  state_dtype          the checkpoint's storage dtype: "float16" (SS is the stored checkpoint: TMA load, fold drain in
                       place, TMA store), "bfloat16" or "float32" (SS holds R's FP16 operand copy; the math warps
                       convert it and store the checkpoint). STATE_DTYPES.
  heads, ring_slots, stochastic_rounding, resident_slots.
  write_diagnostic_fp32_u  also store a diagnostic FP32 copy of this step's U rows to diagnostic_u (the ring's U rows
                       are always written).
A smem_conv kernel also supplies `_conv_kq`, `_conv_v`, `_k_published` and `_store_new_k`.
The kernel's context dict may carry `evict_first` (EVICT_FIRST on the X-window and checkpoint TMAs) and carries
`num_items` (the run-time item count B H). The B-derived build choices are the kernel's batch_plan.
"""
from __future__ import annotations

import struct

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Boolean, Float16, Float32, Int32, Int64, Uint32, Uint64
from cutlass.cute.nvgpu import LoadCacheMode, OperandMajorMode, cpasync, tcgen05, warp as warp_ops

from ._umma import U

from ._ptx import prefetch_l2
from ._ptx import l2_demote
from ._ptx import warp_max_nonneg  # fp8_u_item_scale
from ._ptx import prefetch_line_l2  # norm_z_l2
from ._ptx import (bf16x2_hi_f32, bf16x2_lo_f32, div_full, div_rn, rcp_approx, sqrt_approx, ex2_approx, f8_idesc, l2_discard,
                   log_alpha_of, log1p_of, max_abs3, mul_f16x2, mul_f16x2_vv,
                   named_barrier_arrive, named_barrier_sync, opaque, pack_bf16x2, pack_bf16x2_rs, pack_e4m3x2_rn,
                   pack_e4m3_rowpair_rn, pack_e4m3x4_rs, pack_f16x2_rs, prmt, sq_acc_f16, sqrt_rn, stmatrix_x4_trans,
                   tid_x_opaque, umma_ss_f8, unpack_e4m3x2_f16x2)
from ._ptx import f16x2_half_f32
from ._ptx import lds_volatile, mbar_wait_bit  # fp8_phase_remat
from . import gated_norm
from .conv_math import LOG2E
from .host import compiling_for_sm103
from .ops import gload as _gload
from . import work_table as _wt
from .ops import assumed16, gmem_scalar, gstore, pool_get, pool_set, sel, sload, sstore, tma_copy, wide_index

# float8_e4m3fn CLC launches: the conv stores Q / V (workspace) and the K ring with an L2 evict_last policy
# (l2_store_hints) so they survive until the GDP reads them; no read demotes such a line, so without a demotion they stay
# protected after the op and hold L2 against the kernels after it. Once an item's Q / V reads have landed (x_full and
# the V cp.async wait), W1 applies FP8_L2_QV to their lines: "discard" (discard.global.L2: dead workspace, dropped
# without write-back; the workspace holds no valid Q / V after the op) or "demote" (applypriority L2::evict_normal).
# The K-ring rows stay protected (demoting them measured slower: their write-back then lands on the next kernels).
FP8_L2_QV = "discard"
# The one switch for the single-rounding D: True builds every FP8 path with the single-rounding D (flush fold D = fl16(fl32(c) code), one FP16
# rounding; only the non-flush D takes the HMUL2 form), i.e. GdpStages.FP8_D_HMUL2 True -> "nonflush" everywhere.
# False (default) = the two-rounding D: D = fl16(fl16(c) code) on every item where FP8_D_HMUL2 is True (the flush D is rounded twice;
# judged by the FP8 standard + the two-rounding D gates, fp8_reference/standard.py FoldArith.c16). 16-bit / FP32 builds never read
# it.
FP8_D_SINGLE_ROUNDING = False
RING_LAYOUTS = ("canonical", "banked")
def min_ring_slots(tokens, ring_layout="canonical"):
    """The smallest K / U / g ring R (physical slots per (pool slot, head)) a T-token step needs. A step reads P
    history entries and appends n <= T tokens; it flushes iff P >= flush_min (<= 9), so P <= 8 + T at step start.

    - canonical: the P history slots and the T appended ones are distinct, so R >= 8 + 2T.
    - banked: a bank holds P <= 8 + T entries (a non-flush step appends after P <= 8), so two banks of >= 8 + T slots.

    A larger allocation works (the op accepts up to min_ring_slots(8)): the kernels take R (and the bank size R / 2)
    from the ring's shape at compile time, and the layout does not depend on T, so rings sized for the largest T in use
    serve every smaller T."""
    return 2 * (8 + tokens) if ring_layout == "banked" else 8 + 2 * tokens

# Checkpoint storage dtypes (compile-time `state_dtype`). R = S [K; Q]^T is an FP16 x FP16 tcgen05 MMA (K / Q are
# FP16; a kind::f16 MMA with a BF16 A and an FP16 B is an illegal instruction on sm_100a although the descriptor has
# separate A / B format fields). SS (64 x 128, 16 KB) therefore always holds an FP16 operand:
#   float16   SS is the checkpoint: W0's TMA load, the fold drain in place (FP32 fold from the FP16 values, RN or SR to
#             FP16), W0's TMA store.
#   bfloat16  W0's TMA loads the BF16 checkpoint into SS (same bytes). Non-flush: the math warps convert SS to FP16 in
#             place (exact for 2^-14 <= |s| < 65504, the FP16 state's own range) and arrive on state_ready, which R
#             waits instead of state_full. Flush: the fold takes the history products as one FP16 operand (as
#             float16; no hi / lo split: BF16's storage rounding swamps it), the drain adds decay x the BF16 values in
#             FP32, rounds to BF16 (RN, or SR with all 32 seed bits: cvt.rs.bf16x2), stores that to global from
#             registers (no TMA store) and writes its exact FP16 conversion into SS for R.
#   float32   no TMA (the FP32 checkpoint is 32 KB). Non-flush: the math warps write it RN-narrowed to FP16 into SS
#             (state_ready). Flush: the fold MMA takes the history products (weight x U, FP32) as an FP16 hi / lo pair
#             (_build_d split: D_hi at TMEM cols 32.., D_lo at cols 0..; _issue_fold_half_lo), the drain reads the old
#             FP32 values from global and adds decay x old in FP32, stores FP32 to global (never rounded) and writes
#             the RN-narrowed FP16 into SS for R.
#   float8_e4m3fn  (the FP8 path) E4M3 codes [pool, H, 64, 128] (the kernel sees them as uint8) + one FP32
#             scale per dv row (`state_scale` [pool, H, 64]); value = scale x code. K and Q are E4M3 too, on one fixed
#             grid: code = RNE_e4m3(448 x the L2-normalized row), row scale 1/448, so no K / Q row scale is written or
#             read (conv.KQ_FIXED_SCALE). The conv writes the K-ring codes; Q is quantized for its matmuls only (the
#             separate pair's GDP reads the codes from the workspace, the fused kernel from SX8) and never stored. The
#             U ring is E4M3 too (codes + u_scale [pool, H, R, 3], one FP32 scale per 64-value row): the epilogue quantizes each
#             solved U row (RNE; T >= 5: _fp8_u_quant_xpose, T <= 4: _fp8_u_tail_dv with
#             the scaling and stores after the item's retire), W1 stages the old-U code rows (_stage_old_u_fp8), _build_d reads them by ldmatrix .b8
#             (_ldsm_old_u_codes) and the U-row scale rides on the history weight (_gate_tables). W0's TMA loads the 8
#             KB code tile into SS bytes 0..8191 (one 64 x 128 B SW128 box) and the 256-B scale row into sStateScale,
#             both on state_full[0] (state_full[1] is never armed); the X TMA loads the 128-B K / Q code rows into SX8
#             (SX bytes 0..4095). Matmuls on the codes, kind::f8f6f4: S2T of SX8 into TMEM A (cols 0..31), the new Gram,
#             the history Gram (B = W0's staged old-K code rows in SKT8) and R = S [K; Q]^T straight from SS and SX8 (R
#             waits state_full[0] on non-flush items: no operand copy, no state_ready). The scales are applied after the
#             MMAs: the gate tables put s_x (each SX row's scale) into sTargetGate and sXScale, W0's panel scales the
#             new Gram by s_i s_t, the R drain by the dv row's s. History K-row scales s_k ride on D with a power of two
#             (the range of D): non-flush, D = FP16(fl(w fl(s_k 2^9)) u) and SC holds RN16(G_code
#             2^-9) (|G_code| <= 448^2 x 128, so |SC| <= 50176: never overflows; |D| <= 1.143 amax_k |w u|: D overflows
#             only where |w u| > 57316 / amax_k, vs the FP16 kernel's 65504); flush, the fold stays FP16 in standard
#             the FP8 standard's declared form: the math warps expand the staged old-K codes in place to Kt = code
# (exact, p2;
#             _expand_old_k_fp8) and D = FP16(fl(w fl(s_k 2^8)) u) (|D| <= 0.57 amax_k |w u|: inside the FP16 kernel's
#             range); the drain (_fold_requant_fp8) forms new = fma(decay, scale x code, F) in FP32, parks half 0 in
#             TMEM cols 0..31 while it drains half 1, takes the dv row's amax over both halves (one shuffle with the
#             row's partner lane), quantizes r = 448 / max(amax, 448 2^-117), y = new r, code = SR (cvt.rs.e4m3x4, the
#             full 32-bit seed word) or RN, writes the codes into SS's code tile for R (store_ready[0] / [1]), then the
#             row-L2 corrected scale s = (1/r) sqrt(sum y^2 / sum q^2) (1/r if every code is 0; fp8_norm_correction
#             False: 1/r; fp8_scale_fit "lsq": s = (1/r) sum y q / sum q^2) and stores the scale to global from
#             registers; R's drain uses s. W0 stores the code tile by
#             TMA from SS after store_ready[0] (_store_state, as the FP16 path; math-warp STGs of the
#             codes measured 1.6-1.7 us slower at B64).
# Either way R reads the stored checkpoint (FP32: narrowed RN). FP16 builds compile none of this.
STATE_DTYPES = ("float16", "bfloat16", "float32", "float8_e4m3fn")
# The default flush_min: the largest the rings allow (host.check_gdp_tensors), so the fewest flushes.
DEFAULT_FLUSH_MIN = 9

# Mailbox rows (sMailbox[row, buffer], two buffers): the next item's metadata, written one item ahead by W0.
MB_SLOT = 0          # state slot (state_indices)
MB_HIST_LEN = 1      # P
MB_BASE = 2          # the window base (banked: the history origin)
MB_VALID_LEN = 3     # valid_len
MB_OPAQUE_ZERO = 4   # always 0 (_item_header: loop-variant descriptor bases)
MB_NEXT_ITEM = 5     # CLC: the claimed next item
# The CLC item loops' exit sentinel: no next item (a failed claim). A build-time constant above every item index
# (launches have fewer items: gdp_batch_plan / fused_batch_plan), so a CLC loop's bound ITEM_END * 8 (the cursor:
# item << 3 | phase bits) is not the run-time item count (one-wave loops keep the run-time bound: GdpStages._loop_end).
ITEM_END = 1 << 27
MB_EXTRA = 6         # mailbox_words extra rows from here (fused: MB_CONV_LINE, MB_REPLAY_POS)
MB_CONV_LINE = 6     # fused: the conv-state line
MB_REPLAY_POS = 7    # fused: ring_start + hist_len (the conv position before CONV_POS_OFFSET)
E4M3_MAX = 448.0
# The quantizer's amax floor 448 x 2^-117 (= 1.75 x 2^-109, an FP32 normal): an all-zero row gets scale 2^-117.
E4M3_AMAX_FLOOR = 448.0 * 2.0 ** -117
# The largest finite FP32 (flush range guard).
FLT32_MAX = struct.unpack("f", struct.pack("I", 0x7F7FFFFF))[0]
# fixed K / Q grid (the fused kernel's fp8_kq_fixed_scale and the separate conv's conv.KQ_FIXED_SCALE): every E4M3 K / Q row
# either conv writes is on the constant grid fl32(1/448) (L2-normalized rows, |scale| <= 1), so the GDP stages take that
# constant instead of per-row scales (GdpStages.fp8_kq_free_*). ONE K-ring contract for both
# paths (every K-ring row on that grid, k_scale / q_scale neither read nor written), so fused and separate launches can
# share one state pool.
KQ_GRID_SCALE = 1.0 / E4M3_MAX
# float8_e4m3fn builds take B at run time (the grid, its item count, the path order's request count) but trace the
# [B, ...] / [B*T, ...] tensors with this static dim-0 extent (GdpStages._fp8_static_extent): indexing uses only the
# static strides, so the extent is an upper bound and not a value, and the kernels keep the register allocation of a
# static-extent build (a run-time extent there costs registers, and spills in the fused T4 B256 / B512 builds). The host
# rejects a larger B (prepare_fused, gdp.check_fp8_kq).
FP8_STATIC_BATCH = 1 << 20
# fl32(fl32(1/448)^2): the new Gram's source x target scale product on the fixed K / Q grid (fp8_kq_free_pair).
KQ_GRID_SCALE_SQ = struct.unpack("f", struct.pack("f", struct.unpack("f", struct.pack("f", KQ_GRID_SCALE))[0] ** 2))[0]

# Dynamic SMEM per CTA at 4 CTA/SM: 233,472 B per SM / 4 - 1,024 B driver reserve per CTA (static 0). Measured
# (main tree r2_t0_measure M0.6): 57,344 B still runs 4 CTA/SM, 57,360 B drops to 3 (+9..12 % item time). See
# GdpStages._smem_plan's FREE SMEM note and (free space map).
SMEM_CTA4_CEILING = 57344

# Named barriers for the per-item signals whose producers are threads (id 0 is the prologue's bar.sync), used off the
# small-batch path only. A warp blocked in barrier.cta.sync issues nothing; an mbarrier try_wait re-polls on every
# barrier-unit wake-up.
#
# RACECHECK NOTE. compute-sanitizer racecheck (observed with compute-sanitizer 2025.3, `--tool racecheck
# --racecheck-report all`) reports shared-memory hazards on multi-item CLC launches whose two accesses are ordered by
# one of these named-barrier edges. The small-batch path compiles no named barrier and is clean; memcheck and
# synccheck are clean on every launch shape. The reports are tool false positives. Only these edges are flagged; every
# other named-barrier edge is clean:
#   - the per-item retire, NBAR_RETIRE (write-after-read / read-after-write; see _retire_item);
#   - mailbox words 6 / 7 (the next item's conv-state line and conv position, stored in _claim_next_item) against the
#     header reads, ordered by the retire (read-after-write / write-after-read);
#   - gate_tables_ready toward W0, NBAR_TABLES_TO_W0 (read-after-write: math warp 2's gate-table stores -> W0's
#     reads after the sync; at both its arrive and its sync).
# Why they are false positives: PTX barrier{.cta}.arrive / .sync guarantee that when the barrier completes, the prior
# memory accesses of each participating thread are performed relative to all participants, and an arrive
# synchronizes-with the sync of the same generation. A producer's reads and writes before its arrive therefore
# happen-before the consumer's accesses after its sync. Thread counts and ids are fixed, and each barrier completes one
# generation per item (producers of item i + 1 arrive only after the 192-thread retire of item i). racecheck models
# write -> arrive -> sync -> read but not read -> arrive -> sync -> write (write-after-read). Once a CTA mixes
# producer-side arrive with unaligned sync, it also flags pairs that a full-CTA named sync orders. Outputs are
# byte-identical to the all-mbarrier form of this kernel, including under racecheck.
# Control experiment: a minimal kernel with the same named-barrier arrive / sync pattern plus an unaligned retire
# reproduces the write-after-read class, while its all-mbarrier twin is clean. Re-check when the tool, the driver or
# this barrier set changes.
NBAR_SX_READY = 1              # smem_conv: the conv's K / Q in SX (math arrives, W0 syncs; 160)
# (Id 1 in the separate GDP: gdp.NBAR_PATH_ORDER, the parallel path-order build before the prologue barrier; 192.)
NBAR_RETIRE = 2                # per-item retire (all roles sync; 192 threads)
NBAR_INVERSE_READY = 4         # inverse_ready (W0 arrives, math syncs; 160)
NBAR_D_READY = 5               # d_ready (math arrives; W1 syncs, or W0 on smem_conv flush items; 160)
NBAR_TABLES_TO_MATH = 6        # gate_tables_ready among the math warps (128)
NBAR_STORE_READY_W0 = 7        # flush store_ready[half] toward W0: 7 + half (math arrives, W0 syncs; 160)
NBAR_STAGING_DONE = 9          # staging_done (W0 and W1 arrive, math syncs; 192)
NBAR_TABLES_TO_W0 = 11         # gate_tables_ready toward W0 (math arrives, W0 syncs; 160)
NBAR_GRAM_C_FREE = 12          # gram_c_free (W0 arrives, W1 syncs; 64)
NBAR_FOLD0_FREE = 13           # flush fold_free[0] (math arrives, W1 syncs; 160)
NBAR_STORE_READY_W1 = 14       # flush store_ready[half] toward W1: 14 + half (math arrives, W1 syncs; 160)
NBAR_U_AMAX = 10               # float8_e4m3fn U ring, wide panel: the U rows' amax partials (math syncs; 128)
# float8_e4m3fn U ring, compact panel: the math warp (warp_idx % 4) that quantizes and stores math warp 2's dv slice of
# the U rows after the retire (_fp8_u_tail, _fp8_u_tail_dv), so that warp 2 starts the next item's gate tables at once.
# (the separate GDP's compact panel takes its park / helper warps from GdpStages.SEP_CP_TABLE_PARK instead:
# warp 3 parks and builds the tables, warp 2 helps. "Warp 2" / "W2_HELPER" in the tails' docstrings below mean the park
# warp / the helper, _park_w() / _helper_w().)
W2_HELPER = 3
# shfl.sync.idx c operand (segment mask 3 << 8 | clamp 31) of the U quantizers' rate fetch: source lane
# (lane & 3) | (b & ~3), so lane (g, q) reads lane 4 i + q from the constant b = 4 i (no per-lane index arithmetic).
U_RATE_SHFL_C = (3 << 8) | 31
# gated_norm.NBAR_NORM = 3: the gated norm's exchange (epilogue scratch, or SC for epilogue_smem_rows; math syncs; 128),
# compiled only with gated_norm_eps set, on every path including small_batch (the RACECHECK NOTE's "small-batch path
# compiles no named barrier" holds only without it).
assert gated_norm.NBAR_NORM not in (NBAR_SX_READY, NBAR_RETIRE, NBAR_INVERSE_READY, NBAR_D_READY, NBAR_TABLES_TO_MATH,
                                    NBAR_STORE_READY_W0, NBAR_STORE_READY_W0 + 1, NBAR_STAGING_DONE, NBAR_TABLES_TO_W0,
                                    NBAR_GRAM_C_FREE, NBAR_FOLD0_FREE, NBAR_STORE_READY_W1, NBAR_STORE_READY_W1 + 1)


# Gate math with fixed roundings (_ptx.py "gate math"): bit-identical to the conv's log_alpha_of / sigmoid_of for every
# BF16 logit, so the fused kernel and the separate conv produce the same gates.
@cute.jit
def gate_log_alpha(a_raw, a_log, dt_bias, clamp: cutlass.Constexpr = None, log1p: cutlass.Constexpr = False,
                   log1p_dsl: cutlass.Constexpr = False):
    """log_alpha = -exp(A_log) * softplus(a + dt_bias), softplus threshold 20 (a: the BF16 in_proj logit); clamp
    (compile-time float c > 0, or None): then max(log_alpha, -c) in FP32 (gdp_conv_replay's g_clamp). softplus =
    log1p(e) with the rounding residual of s = 1 + e folded into the log (_ptx.log1p_of): the conv's
    _ptx.log_alpha_of sequence (bit-identical), with the steps around the log as DSL ops so the compiler schedules
    them with the fused kernel's code around it. log1p and not log1p_dsl (compile-time; FP8 fused builds outside
    GdpStages.FP8_GATE_LOG1P_DSL_FUSED_T): the conv's opaque inline-PTX block instead (_ptx.log_alpha_of, clamp
    included)."""
    if cutlass.const_expr(log1p and not log1p_dsl):
        # FP8 fused builds outside FP8_GATE_LOG1P_DSL_FUSED_T: the conv's own inline-PTX sequence,
        # so the fused and separate FP8 gates are the same instructions for every logit.
        log_alpha = log_alpha_of(Float32(a_raw), Float32(dt_bias), Float32(a_log), clamp)
    else:
        x = Float32(a_raw) + dt_bias
        e = ex2_approx(cute.arch.fmin(x, Float32(20.0)) * Float32(LOG2E))
        softplus = cutlass.select_(x > Float32(20.0), x, log1p_of(e))
        log_alpha = (Float32(0.0) - ex2_approx(a_log * Float32(LOG2E))) * softplus
        if cutlass.const_expr(clamp is not None):
            log_alpha = cute.arch.fmax(log_alpha, Float32(-clamp))
    return log_alpha


@cute.jit
def gate_beta(b_raw):
    """beta = sigmoid(b) = 1 / (1 + exp(-b)) (b: the BF16 in_proj logit)."""
    return div_full(Float32(1.0), ex2_approx((Float32(0.0) - Float32(b_raw)) * Float32(LOG2E)) + Float32(1.0))


def _gload_f32(address, n):
    """n FP32 values at a 16-B aligned global address (n / 4 128-bit global loads); returns a list."""
    regs = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    cute.autovec_copy(cute.make_tensor(cute.make_ptr(Float32, address, cute.AddressSpace.gmem, assumed_align=16),
                                       cute.make_layout(n)), regs)
    return [regs[i] for i in range(n)]


def _gstore_f32(address, values):
    """Store FP32 values to a 16-B aligned global address (128-bit global stores)."""
    n = len(values)
    regs = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    for i in range(n):
        regs[i] = values[i]
    cute.autovec_copy(regs, cute.make_tensor(cute.make_ptr(Float32, address, cute.AddressSpace.gmem, assumed_align=16),
                                             cute.make_layout(n)))


def _private_copy(tiled_mma):
    """A private copy of a shared TiledMma whose ACCUMULATE field a body sets: Atom.set mutates the trait in place, and
    the shared object is traced once per body, so an in-place update would leak an SSA value across regions."""
    return tiled_mma.__new_from_mlir_values__(tiled_mma.__extract_mlir_values__())


class GdpStages:
    """Mixin of the per-item GDP stages; see the module docstring."""

    g_clamp = None      # compile-time max(log_alpha, -g_clamp) of in-kernel gates (FusedConvGdpKernel), or None
    tokens = 8
    compact_panel = False
    # the narrow wide panel (separate float8_e4m3fn GDP, T in gdp.NARROW_PANEL_T): the wide panel's
    # solve / U quantizer forms with query_row = 3T rounded up to a tile when the queries still fit (T5: 16), else 3T
    # (T6: 18, tile 2 holds U rows 16, 17 and the queries), so R / H and the solve cover 24 targets instead of 32.
    narrow_panel = False
    unified_staging = False
    column_inverse = False
    inverse_packed_f32x2 = False
    inverse_branchless_select = False
    smem_conv = False
    w0_builds_gate_tables = True
    # (fused only; FusedConvGdpKernel.fused_fp8_gate_in_ahead) the table warp reads W0's staged gate inputs.
    gate_in_ahead = False
    # The warp that builds the gate tables when W0 does not (smem_conv without w0_tables, or the replay GDP): math warp
    # 2; the fused float8_e4m3fn kernel sets math warp 5 at T1 (C1: idle while warps 2 / 3 run the T1 K / Q
    # conv) and W1 at T2 (C7: `_w1_item`, before its V conv).
    table_warp = 2
    # (float8_e4m3fn with the fixed K / Q grid, `_kq_fixed_grid`: every K / Q row scale is fl32(1/448), KQ_GRID_SCALE).
    # fp8_kq_free_x: the gate tables take the window K rows' and the queries' scale as that constant (masked to the live
    # rows). Separate GDP (s1): no k_scale loads at the append slots and no q_scale loads (bit-identical: this launch's
    # conv wrote exactly that value). Fused kernel (f1): the constant goes straight into sTargetGate, so the conv warps'
    # `_fp8_scale_target_gates` pass (sync_warp, LDS sXScale, FMUL, STS after gate_tables_ready) is not needed:
    # fl(gate x c) = fl(fl(gate x 1) x s_x) bit for bit.
    fp8_kq_free_x = True
    # fp8_kq_free_hist: the history K rows' scales too (the 48 history weights c = fl(fl(w fl(s_k 2^p)) s_u) with s_k
    # the constant: no k_scale loads at all; s2 / fused f3). RING CONTRACT: every K-ring row is on the fixed K / Q grid
    # (code = RN(k 448), scale fl32(1/448)); both fixed K / Q grid convs write nothing else, and an external K ring must be quantized
    # with host.quantize_k_rows_kqfix (not quantize_rows_e4m3's per-row amax grid). k_scale is then never read (and
    # with conv.KQ_FIXED_SCALE_STORE False / fp8_kq_free_store never written either:).
    fp8_kq_free_hist = True
    # fp8_kq_free_pair (needs fp8_kq_free_x): the new Gram's per-pair scale s_i s_t (W0's sXScale reads + FMUL2s after
    # the drain) is the constant fl32(1/448)^2, folded into the decay table instead: sDecay = +-fl(exp(.) x fl32(c^2))
    # (causally masked), coef = RN(fl(decay c^2) x G_code) instead of RN(decay x fl(G_code x c^2)) (one
    # rounding moved; not bit-identical). sXScale is then neither written nor read (not allocated). Dead / padding
    # sources keep +0 coefficients toward live targets through the causal mask (their token is > every live target's;
    # the fused kernel's dead source rows are zero codes, _zero_dead_x_rows); dead-token targets (never stored, never
    # sources of a live target) may carry nonzero finite coefficients.
    fp8_kq_free_pair = True
    # (conv.KQ_Q_FULL_RANGE): the attention scale as a COMPILE-TIME per-layer constant (FP32 value; in the
    # compile keys of the separate GDP and the fused kernel). The gate tables multiply the Q rows by
    # fl32(scale x fl32(1/448)) and the new Gram's query pairs by fl32(fl32(1/448)^2 x scale), both FP32 immediates.
    # A run-time Float32 form cost +0.6 % post at fused T4 B512 (the table builder is W0 in the fused
    # kernel; the extra live register / instructions there); the compile-time form +0.1 %.
    q_attn_scale = None
    # fp8_kq_free_store (needs fp8_kq_free_hist and the shared fixed K / Q grid ring contract): the fused
    # kernel's W0 stores no K-ring row scales (`_store_new_k_scales` off), as the separate conv
    # (conv.KQ_FIXED_SCALE_STORE False): k_scale is neither read nor written by any FP8 kernel.
    fp8_kq_free_store = True
    # fp8_smem_layout (float8_e4m3fn builds only): where the SMEM that FP8 frees in SS / SX goes.
    # "inplace" (default): SS and SX are allocated at their FP8 sizes and the freed bytes are two named free regions
    # right behind them (fp8_free_ss = SS bytes 8192..16383, fp8_free_sx = SX bytes 4096..8191; separate kernel), so
    # every buffer keeps its base offset (FP8 SASS byte-identical to the uncompacted plan). "compact": no regions;
    # every later buffer moves down 12,288 B and the plan ends at 42,240 B, leaving one contiguous 15,104-B tail
    # (measured: ties at T1..T8 B64..B512 except the GDP kernel +0.06 % at T8 B512; see _smem_plan). The fused kernel
    # (smem_conv) is always "compact" (_fp8_layout): it needs the bytes gone, not named (58,368 B = 3 CTA/SM otherwise).
    # (The separate GDP's path-order table, gdp.py, lives in fp8_free_ss: it needs "inplace".)
    fp8_smem_layout = "inplace"
    # short_one_copy (the separate GDP on launches of more than 2 waves; set by GdpReplayKernel): every window takes the
    # same X TMA boxes, W1 zeroes the X rows of a short window's tokens >= valid_len, _stage_v zero-fills their V rows,
    # and one unmasked solve / epilogue with valid_len-masked stores serves every item (_solve_output masked_stores).
    # Otherwise short windows take per-token X boxes and the masked solve / epilogue copy. At 1-2 waves that form is
    # faster than the one-copy form on full windows.
    short_one_copy = False
    # The launch's batch plan (compile-time, set by the kernel class from its batch_plan argument): the build choices
    # that depend on the item count B H, made on the host from it (fused.fused_batch_plan, gdp.gdp_batch_plan), so the
    # compiled code takes B as a run-time value and one build serves every B with the same choices. The shared ones:
    #   clc              CLC claims (items > resident slots); else one item per CTA
    #   unified_staging  the unified staging bodies are compiled (unified_staging and items > SMs: CTAs share an SM)
    #   wide_rows        the batch tensors (by name: out, diagnostic_u, z, gate_logits, q, v) spanning >= 2^31
    #                    elements, whose row offsets are 64-bit (ops.wide_index)
    batch_plan = {"clc": True, "unified_staging": False, "wide_rows": ()}
    # fp8_solve_one_copy (float8_e4m3fn fused kernel only, set by FusedConvGdpKernel; candidate
    # 3): one solve / epilogue copy with valid_len-masked stores for every item (short_one_copy's solve form) instead of
    # the full-window copy plus the cold masked copy. The fused conv already leaves the SX K / Q codes and the V rows of
    # tokens in [valid_len, T) at +0 (`_kq_codes_fp8`, `_conv_v6_loop` masks) and W0's beta / log_alpha of such tokens
    # at 0, which is short_one_copy's precondition (_solve_output docstring).
    fp8_solve_one_copy = False
    # fp8_w2_self_tail (compact-panel FP8 U tail; set by the fused kernel when W0 builds the gate tables):
    # see _fp8_u_tail.
    fp8_w2_self_tail = False
    # gated_norm_eps (compile-time; the op's `gated_norm`): None = off (the kernels as without the feature). A float:
    # the epilogue stores the gated RMSNorm of gated_norm.py of each query row instead of the row, with this eps
    # compiled in; the kernel then takes the gate view and the weight (ctx norm_z / norm_w).
    gated_norm_eps = None
    # The epilogue implementation with gated_norm_eps (gated_norm.EPILOGUE_IMPLS; "epilogue_lanes" = _norm_query_rows).
    gated_norm_impl = "epilogue_lanes"
    # epilogue_lanes in its spread form (16 lanes per token, gated_norm.normalize4; same bytes) at these T. The separate
    # GDP takes it at T5-T8, where the 8-lane form normalizes on math warps 0-1 only. The fused kernel keeps the 8-lane
    # form (FUSED_NORM_SPREAD_T empty): at its 80-register cap the spread prefetch spills with some knob sets, up to
    # 4.6 % slower (B200 T6 B64 H20).
    NORM_SPREAD_T = (5, 6, 7, 8)
    FUSED_NORM_SPREAD_T = ()

    @property
    def norm_spread(self):
        """The spread epilogue_lanes norm (NORM_SPREAD_T; the fused kernel FUSED_NORM_SPREAD_T). float8_e4m3fn
        builds: FP8_NORM_SPREAD_T (the fused kernel at FP8_FUSED_NORM_SPREAD_T), or per the fused_fp8_norm_spread /
        fp8_norm_spread knob at any T."""
        if self.state_fp8:
            # An explicit knob (fused: fused_fp8_norm_spread; separate: fp8_norm_spread) True / False takes the spread
            # / 8-lane form at any T (at T1..T4: ceil(T / 2) warps of 2 tokens instead of warp 0 with all T tokens;
            # same bytes). None: the fused kernel at FP8_FUSED_NORM_SPREAD_T, the separate GDP at FP8_NORM_SPREAD_T.
            if self.smem_conv:
                spread = getattr(self, "fused_fp8_norm_spread", None)
                default = self.tokens in self.FP8_FUSED_NORM_SPREAD_T and self.tokens in self.FP8_NORM_SPREAD_T
            else:
                spread = getattr(self, "fp8_norm_spread", None)
                default = self.tokens in self.FP8_NORM_SPREAD_T
            if spread is None:
                spread = default
            return bool(spread and self.gated_norm_impl == "epilogue_lanes")
        return bool(self.gated_norm_eps is not None and self.gated_norm_impl == "epilogue_lanes"
                    and self.tokens in (self.FUSED_NORM_SPREAD_T if self.smem_conv else self.NORM_SPREAD_T))
    # launch_dependents (compile-time; the op's launch_dependents): W0 executes griddepcontrol.launch_dependents at the
    # start of each item in the launch's last wave (item + resident CTA slots >= items), so a PDL dependent (the
    # standalone gated norm, or the caller's next kernel) launches, and runs its pre-wait prologue, while the last wave
    # computes. Its griddepcontrol.wait still waits for this whole grid's completion and memory flush.
    launch_dependents = False
    # pdl_trigger (compile-time, with launch_dependents; PDL_TRIGGERS): where W0 executes the trigger.
    #   "wave"        at the start of each item in the launch's last wave (above; _maybe_launch_dependents);
    #   "last_store"  once, after W0's role loop: after the CTA's last item's W0 work (its checkpoint TMA store issue on a
    #                 flush item), before the final retire barrier;
    #   "last_end"    once, after the CTA's final retire barrier (every role has finished its last item), before the
    #                 final bulk-store wait and exit.
    # "none" is no trigger at all (launch_dependents False: dependents launch when every CTA has exited); the hosts
    # (gdp.prepare_gdp / fused.prepare_fused) build it as launch_dependents off.
    pdl_trigger = "wave"
    # norm_z_l2 (compile-time, float8_e4m3fn separate GDP with the epilogue norm): W0 L2-prefetches the item's
    # z rows (prefetch.global.L2, one 128-B line per token, lanes t < T) at the item top, right after its X issue (W0 is
    # past its PDL wait: z is an in_proj output), so the epilogue's gate loads hit L2 (_norm_z_l2_lines). The bulk form
    # (cp.async.bulk.prefetch.L2, 128 B) measured the same at T8 B64 / B128 and 0.1-0.2 % slower at B256 / B512.
    norm_z_l2 = False
    # Ring layout (compile-time; the op's `ring_layout`): "canonical" = one R-slot ring per (slot, head), history at
    # slots (ring_start + t) mod R, appends at (ring_start + P + t) mod R; "banked" = two S-slot banks per (slot, head)
    # (S = R / 2 physical slots each), history at S bank + t (t < P <= S, never wraps), non-flush appends at
    # S bank + P + t, flush appends at S (bank ^ 1) + t. In banked the per-item `base` word the stages receive is the
    # history origin S bank (`_ring_origin`), never the caller's ring_start (which then only positions the conv state).
    ring_layout = "canonical"
    # Canonical: the modulus M the caller wraps `ring_start` at (op: lcm(R, R_c)). M == R (or None): ring_start < R,
    # used as the ring slot directly; else the kernels reduce ring_start mod R once per item (`_ring_cursor`, a
    # constant-divisor modulo) and the conv keeps ring_start + P for its own ring (mod R_c).
    ring_start_modulus = None
    # The checkpoint's storage dtype (STATE_DTYPES); not float16: SS holds an FP16 operand copy.
    state_dtype = "float16"
    # Padding rows (the op's null_block_id, compile-time): state_indices <= null_block_id. The item code keeps the
    # loaded value as the slot and tests slot >= live_min = null_block_id + 1, so every null_block_id compiles the
    # same instructions as the default (only the constant differs); the no-item sentinel -1 is never live.
    null_block_id = -1
    # z_l2_prefetch (the fused kernel's compile-time rule, FusedConvGdpKernel): W1 L2-prefetches the item's gated-norm z
    # rows after its old-U staging (_z_l2_prefetch).
    z_l2_prefetch = False
    # (float8_e4m3fn only) at these T _z_l2_prefetch issues the T row prefetches from every lane with warp-uniform
    # addresses (row batch T + t, t a trace-time constant) instead of one per lane t < T (per-lane addresses: ptxas
    # serializes the bulk prefetch over the active lanes). The same rows. Empty = off.
    Z_L2_UNIFORM_T = (8,)
    # release_qv (compile-time; the op's separate path on CLC launches): once an item's Q (x_full) and V (W1's cp.async
    # wait) reads have landed, W1 releases their L2 lines (_release_qv). The conv stores Q / V with an L2 evict_last
    # policy (l2_store_hints) so they survive until the GDP reads them; no read demotes such a line, so without the
    # release they stay protected after the op and hold L2 against the kernels after it. The lines are dropped without
    # write-back (discard.global.L2): the op's workspace holds no valid Q / V after the call, which its contract allows
    # (scratch). The K-ring rows keep their priority (they are the next steps' history).
    release_qv = False
    # Options of the fused kernel (compile-time, default off; fused.py sets them from its fused_* knobs,
    # FusedConvGdpKernel.KNOBS):
    #   k_after_inverse     smem_conv: W0 issues a full window's K-ring TMA store after inverse_ready, not before the
    #                       new Gram.
    #   u_pad_literal       T8 non-flush old-U staging: rows 24..31 are the zero-fill padding (P <= 8), so their copies
    #                       take a constant-false predicate and an invariant source (knob fused_u_pad_constant_copy).
    k_after_inverse = False
    u_pad_literal = False
    # Live-range forms of _math_item (fused knob fused_v_addr; the fused kernel always sets flush_parity_at_wait;
    # same values). At the fused kernel's 80-register cap the DSL 4.8 compiler (NVVM 13.4) keeps values live that the
    # 4.6 one recomputed late, and ptxas spills; which form spills least depends on the knob set, so dispatch picks:
    #   v_addr_form             where the solve's V views (sV / sV_hi) take their SMEM address: "item_start" (a select
    #                           on flush at the item start, the base form; NVVM 13.4 may sink it to the solve, and ptxas
    #                           then keeps the item loops' cursor in vector instead of uniform registers),
    #                           "warp_uniform" (that select marked warp-uniform: it stays at the item start and the
    #                           loops keep the uniform datapath, at the cost of one more live register) or "solve"
    #                           (the selects made at the solve from an opaque re-test of flush: nothing live across the
    #                           item, no uniform cursor).
    #   flush_parity_at_wait    the flush-count parity (cursor >> 1) & 1 re-derived from an opaque cursor at each of its
    #                           two waits instead of being passed in (computed at the item start and kept live).
    v_addr_form = "item_start"
    flush_parity_at_wait = False
    # fp8_phase_remat (float8_e4m3fn separate GDP option; None = off, the 16-bit and default FP8 code): the math item's
    # mbarrier parities (phase = cursor bit 0, flush_phase = bit 1) re-derived from the item cursor at each wait
    # instead of computed at the item start and kept live across the item (at the 80-register cap ptxas spills the
    # shifted phase word there: separate B8 / B9 at T2 / T5 / T7 / T8, 4.9 T5 / T8 HAFW bands). Same values.
    #   "opq"   (opaque(cursor) >> bit) & 1 at each use (LLVM-opaque; ptxas may still share it);
    #   "lds"   (cursor ^ an ld.volatile.shared of mailbox word 4, always 0) >> bit & 1 (opaque to ptxas too);
    #   "asm"   the waits as one inline-PTX block each (_ptx.mbar_wait_bit: bit extract + try_wait.parity loop);
    #           parities passed into sub-stages take the "opq" form;
    #   "asmz"  "asm" with the zero word's ld.volatile inside the block; passed parities take the "lds" form.
    #   suffix "b" (e.g. "asmb"): also the item's batch / head index re-derived from the cursor (same form) for the
    #           item's late uses (the norm prefetch, the output / diagnostic rows), not kept live from the header.
    fp8_phase_remat = None
    FP8_PHASE_REMATS = (None, "opq", "lds", "asm", "asmz", "opqb", "ldsb", "asmb", "asmzb")

    def _remat_form(self):
        """Trace time: fp8_phase_remat without the batch suffix."""
        f = self.fp8_phase_remat
        return f[:-1] if f is not None and f.endswith("b") else f
    # hist_gram_warp: the math warp (2..4) that stores the non-flush history Gram into SC and fences it toward H before
    # d_ready. The kernel class sets it (fused 2, separate GDP 3) to keep the store off warp 4, which shares SMSP 0 with
    # W0 and is most often the last math warp at d_ready.
    # TMEM invariant: TMEM A holds SX's 32 rows once per 32-lane subpartition (_issue_new_gram's S2T repeat), so every
    # subpartition of the M128 history Gram holds the same 32 x N rows and the warp reads its own lanes 32 (w % 4) + i
    # (tcgen05.ld lane restriction). Keep the repeated S2T and no TMEM write to cols 96.. between the history Gram and
    # this read.
    hist_gram_warp: int
    # claim_split (set by the fused kernel): W0 reads the CLC response and issues the next item's metadata loads
    # (_claim_issue) before its new-Gram issue, and consumes them (_claim_finish) after the inverse_ready arrive. W0 is
    # the fused Gram issuer, so this keeps the response latency and its dependent loads off W0's Gram-issue chain.
    # Same values. The separate GDP uses the whole _claim_next_item: W1 issues its Gram, so W0's claim is off the
    # chain.
    claim_split = False
    # cursor word (_cursor_word): FP8 CLC loops keep the whole next cursor in mailbox word 5.
    fp8_cursor_word = True
    # (knobs fused_cursor_word / prepare_gdp cursor_word; CLC loops, any state dtype) None = the dtype's default
    # (float8_e4m3fn: the kernel's per-T rule, fused FP8_CURSOR_WORD_T, separate FP8_CURSOR_WORD_OFF_T; 16-bit: off);
    # True / False: cursor word on / off at this launch.
    cursor_word_knob = None
    # (rec work table, claim_split): _claim_issue_wt only issues the record loads; the item (word 0) and
    # mailbox word 5 are formed in _claim_finish_wt with words 6 / 7, so no record round trip sits between W0's
    # CLC-response wait and its Gram issue. Same values; word 5 is read after the retire, as words 6 / 7.
    wt_claim_defer = False

    @property
    def live_min(self):
        """The smallest live slot, null_block_id + 1 (a compile-time int)."""
        return self.null_block_id + 1

    @property
    def state_narrowed(self):
        """bfloat16 / float32: SS holds R's FP16 operand copy of the stored checkpoint (STATE_DTYPES)."""
        return self.state_dtype != "float16"

    # The FP8 fused kernel's test-only Q dump into diagnostic_u (FusedConvGdpKernel.fp8_q_dump); never set here.
    fp8_q_dump = False
    # float8_e4m3fn, (the fused kernel sets it; byte identity with the separate GDP is not required there):
    # the U quantizer's rate 448 / den and scale den / 448, and the flush requant's r, 1 / r and the norm correction
    # sqrt(sum y^2 / sum q^2), by rcp.approx / one FMUL by fl(1 / 448) / sqrt.approx instead of the correctly rounded
    # div.rn / sqrt.rn sequences (1-2 ulp FP32; the E4M3 codes' half-ulp is 2^-4).
    fp8_relaxed_scalars = False
    # float8_e4m3fn VARIANT (per-item U scale, NOT the contract: the FP8 standard's U gate fails it, 1.11..1.17 vs 0.78,
    # by the row grid's half-ulp allowance): ONE U scale per (item, head), den = max over every live U value of the
    # item (one redux per warp, no reduce-scatter, no per-column rate shuffles); u_scale still holds den / 448 per
    # live row, so every consumer is unchanged. Off by default; the fused kernel's knob fp8_u_item_scale sets it.
    fp8_u_item_scale = False
    # (FP8 state only): the history weights c = fl(fl(w fl(s_k 2^p)) s_u) are stored as FP16 and D = fl16(c16
    # code) is one HMUL2 per code pair (instead of widen + FMUL2 + F2FP). Not bit-identical (c and the product are
    # rounded separately; c below 2^-14 loses relative precision as an FP16 subnormal). Range (op.py): c16 = inf
    # once c >= 65520 (a zero code then gives NaN, not 0), inside the regime where 448 c already overflowed FP16.
    # "nonflush": only the non-flush D (H's operand, num_entries 32) takes the HMUL2 form; the flush fold's
    # D stays FP16(fl32(c) u) exactly (the FP8 standard's declared fold; the all-items form fails its rigorous S4a gate
    # by the double rounding). The gate tables keep FP32 c; the non-flush _build_d packs it to FP16 (2 F2FP per block).
    # True (within the FP8 standard's gates, the two-rounding D gates): the two-rounding D, the HMUL2 form on EVERY item incl. flush.
    # The single-rounding D (flush D = fl16(fl32(c) code), one FP16 rounding) is "nonflush": module
    # FP8_D_SINGLE_ROUNDING = True (all paths), or "nonflush" here, or a kernel's FP8_D_SINGLE_T row.
    # Read it through _fp8_d_form(), never directly.
    FP8_D_HMUL2 = True
    # T at which this kernel class keeps the single-rounding D ("nonflush") because the two-rounding D measured no gain
    # there (see FP8_D_SINGLE_ROUNDING).
    FP8_D_SINGLE_T = ()
    # (see FP8_D_SINGLE_ROUNDING): T at which the two-rounding D takes the "all_pack"
    # form: the two-rounding D numerics (D = fl16(fl16(c) code) on every item, the same bytes as form True), but the gate tables
    # keep FP32 c (the single-rounding table store, no FP16 c16 store on the table warp) and _build_d packs c16 from the FP32 quad on
    # every item (2 F2FP per block). Used where the table warp's c16 store is what made the two-rounding D lose (fused T6: W0 builds
    # the tables; see FusedConvGdpKernel.FP8_D_ALL_PACK_T). FP8_D_SINGLE_ROUNDING = True overrides it.
    FP8_D_ALL_PACK_T = ()

    def _fp8_d_form(self):
        """the effective FP8_D_HMUL2 form. FP8_D_SINGLE_ROUNDING
        or an FP8_D_SINGLE_T row turns the two-rounding D (True) back into the single-rounding "nonflush" D; False stays False.
        "all_pack" (FP8_D_ALL_PACK_T) is the two-rounding D with the FP32 gate table; the fused knob fused_fp8_fad (FP8
        table rows) turns the two-rounding D on at an FP8_D_SINGLE_T launch."""
        if self.FP8_D_HMUL2 is True and (FP8_D_SINGLE_ROUNDING or (self.tokens in self.FP8_D_SINGLE_T
                                                                   and not getattr(self, "fused_fp8_fad", None))):
            return "nonflush"
        if self.FP8_D_HMUL2 is True and self.tokens in self.FP8_D_ALL_PACK_T:
            return "all_pack"
        return self.FP8_D_HMUL2

    def _fp8_d_c16(self):
        """Whether this FP8 kernel builds the two-rounding D fold D = fl16(fl16(c) code) (forms True / "all_pack"; see
        FP8_D_SINGLE_ROUNDING): the launch records it (LAST_LAUNCH "fp8_d_c16") so the tests' FP8 standard judges it
        with the two-rounding D gates."""
        return bool(self.state_fp8 and self._fp8_d_form() in (True, "all_pack"))
    # (FP8 state, wide panel T >= 5): the U quantizer transpose-first (_fp8_u_quant_xpose): the FP32 solved U
    # values go through a per-warp SMEM transpose (row stride 80 B, 3T rows) so that lane L owns U row L's 16 dv values
    # of the warp: a per-lane amax (no reduce-scatter), its own rate (no rate shuffles), FMUL2 / F2FP in dv order (no
    # stmatrix / PRMT) and one STG.128. Bit-identical. Needs 4 x 1,920 B of free SMEM: the "inplace" layout's
    # fp8_free_sx (warps 0, 1) and fp8_free_ss bytes 4096.. (warps 2, 3; the separate GDP's path-order table uses at
    # most bytes 0..4095 of it). Other layouts keep _fp8_u_quant + _fp8_u_store_rowpair.
    FP8_U_TRANSPOSE = True
    # (FP8 state): the flush requant writes the new row scales into their own 256-B SMEM row
    # (sStateScaleNew; generic proxy only) instead of over sStateScale (the scale TMA's destination), and R's drain on
    # flush items reads that row. This drops the requant's trailing fence.proxy.async (a MEMBAR.ALL.CTA right behind the
    # scale's global store) and the partner-lane sync before the overwrite. Both partner lanes (key_start 0 / 32) hold
    # the same scale (symmetric shuffles), so both write it. Bit-identical.
    FP8_SCALE_NEW_ROW = True
    # (FP8 state): the flush requant's SS code-tile addresses as base | (v ^ k) (_ss_code_addr). Same bytes.
    FP8_SS_ADDR_LOP3 = True
    # (FP8 flush, 128-thread old-K expansion): the read / write addresses from math_tidx by shifts and masks
    # (_expand_old_k_fp8). Same bytes.
    FP8_KEXP_ADDR = True
    FP8_U_XPOSE_ROW = 80
    # (FP8 state, compact panel T <= 4): the transpose-first U quantizer on the compact
    # panel too, in the dv-order form _fp8_u_tail_dv (instead of _fp8_u_tail's reduce-scatter, rate shuffles and row-pair
    # stmatrix transpose). Each warp writes its FP32 U values into 64-B target rows (dv pair (g, g + 8) per 8-B slot; physical
    # row r ^ ((r >> 1) & 1), so each STS.64 hits all 32 banks twice), P lanes own one U row (P = _fp8_u_xpose_lanes:
    # 2 at T3 / T4, 4 at T1 / T2, so 24 lanes work instead of 3T <= 12), a per-lane FMNMX3 tree plus log2 P butterfly
    # SHFLs give the warp's row partial, and after the retire each lane scales its 16 / P values (FMUL2) and stores
    # their codes (STG.32 / STG.no PRMT). Rows: UW bytes 768 w (warps 0, 1, 3; dead between _build_d and the
    # retire) and warp 2's park (UW bytes 3328..4095, read after the retire by W2_HELPER). Bit-identical.
    FP8_U_XPOSE_COMPACT = True
    # the most lanes per U row in the transpose-first quantizers (compact panel, and the wide panel at T5:
    # 15 rows x 2 lanes). 1 = one lane per row.
    FP8_U_XPOSE_LANES_MAX = 4
    # P > 1 on the WIDE panel (T5: 2 lanes per U row in _fp8_u_quant_xpose) in the separate GDP too. Off:
    # measured +0.41 % post (+0.68 % GDP kernel) at separate T5 B128 despite -40 instructions per item, while the fused
    # kernel's T5 gains -1.34 % post (-109 per item), so the wide panel splits rows only in the fused kernel.
    # profile: the half-row LDS.128 at the 80-B stride were 2-way bank conflicts (lanes 2r, 2r + 1 in one
    # quarter-warp: +4 wavefronts per warp-item) and the two STG.32 per lane doubled the U ring's L2 store sectors
    # (+60 per item). With FP8_U_DV_ROWS both are gone (row = lane % 16, one STG.64), but separate T5 B128 still
    # measured P = 2 at -0.31 % vs against -0.38 % for P = 1, so the separate GDP stays at P = 1.
    FP8_U_XPOSE_WIDE_SEP = False
    # (FP8 state, transpose-first U quantizers): the transposed U rows hold their 16 values in dv order
    # (word d = dv d of the warp's slice), written by one STS.32 per value. The C fragment's (dv g, g + 8) pair is
    # not in adjacent registers, so the STS.64 pairs needed register moves (~2 per store); in dv order a lane's
    # 16 / P values are consecutive dv and their codes leave as one STG.128 / STG.64 / STG.32 (P = 1 / 2 / 4).
    # Compact panel (_fp8_u_tail_dv): 64-B rows; target 8 t + 2 q + j at physical row 8 t + 2 q + (j ^ (q >> 1)),
    # dv d at word d ^ 8 (q & 1) ^ 4 x (x = q & 1 at P = 2, else 0): every STS.32 hits 32 distinct banks, and the
    # writer's four addresses per tile are one lane constant XOR 0 / 32 / 64 / 96. P = 4 (T1 / T2): lane L reads
    # physical 16-B chunk L (one contiguous 512-B LDS.128); P = 2 (T3 / T4): lane L reads the 32-B pair min(L, 23),
    # its two chunks in the order x, x ^ 1 (conflict-free quarter-warps). Wide panel (_fp8_u_quant_xpose): 80-B
    # rows, dv order; with P = 2 (T5) row = lane % 16 and half = lane // 16 (8 consecutive rows per quarter-warp:
    # conflict-free 16-B reads) and one STG.64 per lane. Bit-identical.
    FP8_U_DV_ROWS = True
    # at P = 4 (T1 / T2: 8 rows) the compact rows take the wide panel's 80-B stride instead (640 B fit the
    # warp's 768): the writer's four addresses are one lane constant + immediates (no XOR), and lane L reads dv block
    # L >> 3 of target L & 7 (no row / block swizzle to undo). Bit-identical.
    FP8_U_DV_ROWS80 = True
    # separate float8_e4m3fn builds with the spread epilogue norm (norm_spread with the norm on)
    # at these T keep the wide transpose-first tail _fp8_u_quant_xpose instead of the dv-order _fp8_u_quant_dv. Same
    # bytes. In combination with norm_spread the dv tail measured slower at T7 / T8 (vs this rule, B200 H80 post,
    # placed: separate T8 B64 / B128 -0.16 / -0.21 %, separate + rec -0.23 / -0.19 %, T7 B64 / B128 -0.13 /
    # -0.13 %) but faster at T6 (B64 +0.21 %, + rec +0.13 % with the xpose tail). Without norm_spread (standalone
    # norm, norm off) the dv tail stays.
    # empty (every T takes the dv tail). With the ring-derived scale address (FP8_U_SCALE_FROM_RING) the
    # dv tail is faster next to the spread norm: separate T8 B128 -0.37 %, T7 B128 -0.90 % post vs the xpose tail with
    # the same scale store (B200, placed); the xpose tail with that store measured +0.44 % at T7 B128. The dv tail
    # has 34..39 fewer warp instructions per item (ncu, H80 B128); the xpose tail's loss tracks code placement, not work.
    FP8_U_XPOSE_NORM_SPREAD_T = ()
    # the U-row scale store's address from the storing lane's U-ring address. u_scale [pool, H, R, 3]
    # (FP32) and the U ring [pool, H, R, 3, 64] (E4M3) have proportional strides (1 : 16 in bytes, checked at trace
    # time: _fp8_u_scale_delta), so &u_scale[slot, h, e, u] = (&u_ring[slot, h, e, u, d] >> 4) - w + delta for any
    # byte d of warp w's 16-B slice (16 w <= d < 16 w + 16), delta = &u_scale[0] - (&u_ring[0] >> 4) (both bases
    # 16-B aligned). delta is computed once per CTA (ctx["u_scale_delta"], warp-uniform halves: ptxas keeps it in
    # uniform registers across the item loop), so the store costs SHF.R.S64 + IADD3 + LEA.HI.X + STG instead of
    # LDC + 5..6 integer ops (both predicated, issued by every warp). Same bytes. Not in the fused compact panel
    # (T1..T4): there the per-CTA delta reshuffled the conv code (fused T4 +100 warp instructions per item, post
    # +1.0 %; fused T1 +0.23 %); not in the separate compact panel at P = 2 except at FP8_U_SCALE_FROM_RING_SEP_P2_T
    # (T3 B128 +0.26 %, T4 ties alone; T4 with FP8_U_DV_ROW_EARLY_T wins).
    # Measured (B200, placed, post vs): separate T1 / T2 -0.25..-0.48 % (with (1b)), T5 / T6 B128 -0.30 /
    # -0.32 %, fused T8 + rec B64 / B128 -0.33 / -0.31 %; fused T5 -0.08..-0.11 %, fused T6 B128 and T8 B512: ties.
    FP8_U_SCALE_FROM_RING = True
    FP8_U_SCALE_DELTA_UNIFORM = True
    # The fused kernel's T with (1). Not T7: the fused T7 B128 norm build spilled (STACK 40, 28 LDL / 5 STL; 0).
    # re-check on (placed post): fused T7 with (1) builds spill-free at B128 / B512 (B64 1 word) but
    # measures +0.84 / +0.49 / +0.28 % (B128 / B64 / B512); fused T6 with (1) on the spill-free T6 conv
    # (fused.FP8_KQ_COLD_RELOAD_T) +0.39 / +0.48 / +0.41 % (B128 / B64 / B512) vs the same conv without (1).
    # Not T6 / T8 (with placed post): fused T6 builds spill 1-2 words with (1)
    # (T6 B64 / B128 +0.93 / +0.53 % vs without); fused T8 without (1) ties or wins (T8 + rec B64 -0.22 % better /
    # -0.12 % tie on two GPUs, B128 -0.12 %, T8 B64 -0.15 %, B512 +0.02 %).
    FP8_U_SCALE_FROM_RING_FUSED_T = (5,)
    # the separate compact panel at P = 2 takes (1) at these T (with FP8_U_DV_ROW_EARLY_T). Alone it
    # ties at separate T4 (B64 +0.06 %, B128 -0.01 %) and loses at T3 (B64 +0.21 %). T3 too, on top of
    # FP8_U_QUERY_DIRECT (with FP8_U_DV_ROW_EARLY_T at T3): R T3 B64 / B128 / B512 -0.66 / -0.75 / -0.74 % vs the
    # direct store alone (screen, B200); the loss was measured with the epilogue slab.
    FP8_U_SCALE_FROM_RING_SEP_P2_T = (3, 4)
    # OFF: the wide panels' amax partial of U row L from warp w in word w ^ (L >> 3) of row L's 16-B
    # sUAmax entry instead of word w. It removes the 3-way (T6..T8) / 2-way (T5) bank conflict of the partial STS
    # (rows L, L + 8, L + 16 on one bank at the 16-B stride; the reader's max over the 4 words is order-free: same
    # bytes) for +2..3 address instructions per warp-item. Measured a tie everywhere (vs off: separate T8 / T7 B128
    # +0.05 / -0.08 %, fused T8 + rec B64 / B128 -0.01 / -0.04 %, fused T5 B128 +0.04 %), so it is not taken.
    FP8_U_AMAX_SLOT_XOR = False
    # separate GDP compact panel (T1 / T2, warp 2 parked; with (1)): warp W2_HELPER stores the U-row
    # scales inside its warp-uniform W2_HELPER block (BRA.U) instead of warp 0 predicated, so warps 0 and 1 issue no
    # scale-store code.
    FP8_U_SCALE_HELPER = True

    def _fp8_u_scale_delta(self, ctx):
        """&u_scale[0] - (&u_ring[0] >> 4) (Int64) when the two pools' strides are static and
        proportional 1 : 16 in bytes (u_scale [pool, H, R, 3] FP32: element strides x 64 = u_ring [pool, H, R, 3, 64]
        E4M3 element strides), else None (the scale view's own address math)."""
        if not self.FP8_U_SCALE_FROM_RING or (self.compact_panel and (
                self.smem_conv or (self._fp8_u_xpose_lanes() == 2
                                   and self.tokens not in self.FP8_U_SCALE_FROM_RING_SEP_P2_T))) \
                or (self.smem_conv and self.tokens not in self.FP8_U_SCALE_FROM_RING_FUSED_T):
            # Fused compact panel (T1..T4): not taken. The per-CTA delta (live in uniform registers through the whole
            # kernel) reshuffled the fused T4 conv code (+100 warp instructions per item, ncu H80 B128; post +1.0 %)
            # and fused T1 measured +0.23 % post. Separate compact panel at P = 2: only at
            # FP8_U_SCALE_FROM_RING_SEP_P2_T (T4, T3 B128 +0.26 % post, B64 +0.21 %). Fused wide panel:
            # FP8_U_SCALE_FROM_RING_FUSED_T.
            return None
        ring, scale = ctx["u_ring"], ctx["u_scale"]
        try:
            rs = [int(x) for x in ring.layout.stride]
            ss = [int(x) for x in scale.layout.stride]
        except (TypeError, ValueError):
            return None
        if len(rs) != 5 or len(ss) != 4 or rs[4] != 1 or any(rs[i] != 64 * ss[i] for i in range(4)):
            return None
        delta = Int64(scale.iterator.toint()) - (Int64(ring.iterator.toint()) >> 4)
        if cutlass.const_expr(self.FP8_U_SCALE_DELTA_UNIFORM):
            # Warp-uniform halves (a per-launch constant): lets ptxas keep it in uniform registers.
            lo = cute.arch.make_warp_uniform(Int32(delta))
            hi = cute.arch.make_warp_uniform(Int32(delta >> 32))
            delta = (Int64(hi) << 32) | (Int64(lo) & Int64(0xFFFFFFFF))
        return delta

    @cute.jit
    def _fp8_u_scale_put(self, u_scale_rows, u_scale_delta, u_row, ring, w, value):
        """Store U row scale `value` (row byte offset u_row in the item's ring view): through the scale view, or
        (u_scale_delta given) at (ring >> 4) - w + delta, ring = this lane's U-ring byte address inside
        warp w's 16-B slice of the row."""
        if cutlass.const_expr(u_scale_delta is None):
            u_scale_rows[u_row >> 6] = value
        else:
            address = (Int64(ring) >> 4) + (u_scale_delta - Int64(w))
            cute.make_tensor(cute.make_ptr(Float32, address, cute.AddressSpace.gmem, assumed_align=4),
                             cute.make_layout(1))[0] = value

    def _u_amax_word(self, row, w):
        """Word index of warp w's amax partial of U row `row` (< 32: a lane-derived row of the wide panels) in sUAmax
        (FP8_U_AMAX_SLOT_XOR: slot w ^ (row >> 3), written as one 3-input XOR: row * 4 has zero low bits and
        w ^ (row >> 3) < 4)."""
        if self.FP8_U_AMAX_SLOT_XOR:
            return (row * 4) ^ (w ^ (row >> 3))
        return row * 4 + w

    # timing (B200, placed): the compact dv-order tail is faster in the fused kernel at P = 4 (T1 / T2,
    # 80-B rows: -0.4..-1.2 % post) and in the separate GDP at P = 2 (T3 / T4: -0.7..-0.95 %), but slower in the
    # separate GDP at P = 4 (T1 / T2: +0.1..+0.4 % with fewer instructions) and in the fused kernel at P = 2 (T4 B128 /
    # B512 +0.25 / +0.47 %, B64 -0.36 %). FP8_U_DV_SEP_LANES4_T / FP8_U_DV_FUSED_P2_T below move those two to the dv
    # tail too. re-test on separate T1 / T2 with the dv tail still trail the xpose tail (both with the helper
    # scale store, (1b); difference of the two effects vs): T1 B64 / B128 +0.45 / +0.38 %, T2 B64 / B128
    # +0.06 / +0.01 % (ties), although the dv tail has 27 fewer warp instructions per item (pre-retire -13, post
    # -14), 94 % fewer excess shared wavefronts and 41 % fewer L2 store sectors in the tail (ncu, separate T1 H80
    # B128): the loss is not an instruction or memory
    # count. Fused T4 dv tail: B128 +0.34 % (gated).
    # separate compact panel at P = 2, these T: read the U row's ring offset (sOutRowOffset) right
    # after the transposed LDS.128 pair instead of after the amax partial's STS. Same bytes. With
    # FP8_U_SCALE_FROM_RING_SEP_P2_T (B200, placed, post vs): separate T4 B64 / B128 -0.12 / -0.18 %
    # (faster on post and layer); at T3 the pair measured +0.23 % (B64) and + rec +0.14 % (B128), worse. T3 too
    # (see FP8_U_SCALE_FROM_RING_SEP_P2_T).
    FP8_U_DV_ROW_EARLY_T = (3, 4)

    # the fused compact panel at P = 2 takes the dv tail at these T when the build's epilogue carries
    # the epilogue_smem_rows gated norm, with the query epilogue (and the norm) between the transposed LDS and the amax tree
    # (_fp8_u_tail_dv's epi "read" form). Same bytes. Measured (B200, placed, post vs): fused T4 B64
    # (epilogue_smem_rows) -0.74 / -0.72 % (two GPUs, faster on post and layer). With the standalone norm (fused T4 B128 / B512) the dv
    # tail stays slower in every placement tried (epilogue at the end / after the writes / after the read: B128
    # +0.31..+0.52 %, B512 +0.07..+0.40 %); FP8_U_DV_FUSED_P2_T supersedes this with the direct query store.
    FP8_U_DV_SHARED_ROW_FUSED_T = (4,)

    # with FP8_U_QUERY_DIRECT the two pairings that would otherwise use the xpose
    # tail time better on the dv tail. Same bytes. Separate GDP at P = 4 (T1 / T2): R T1 B64 / B128 / B512
    # -0.49 / -0.49 / -0.51 %, T2 -0.36 / -0.33 / -0.34 % vs the direct store on the xpose tail (screen, B200).
    FP8_U_DV_SEP_LANES4_T = (1, 2)
    # Fused kernel at P = 2 (T3 / T4) at every norm placement (subsumes FP8_U_DV_SHARED_ROW_FUSED_T): G T3 B64 / B128
    # / B512 -0.65 / -0.56 / -0.48 %, T4 B128 / B512 -1.54 / -1.14 % vs the direct store on the xpose tail.
    FP8_U_DV_FUSED_P2_T = (3, 4)

    def _fp8_u_dv_shared_row_fused(self):
        """FP8_U_DV_SHARED_ROW_FUSED_T applies to this build."""
        return (bool(self.smem_conv) and self._fp8_u_xpose_lanes() == 2 and self.tokens in self.FP8_U_DV_SHARED_ROW_FUSED_T
                and self.gated_norm_eps is not None and self.gated_norm_impl == "epilogue_smem_rows")

    def _fp8_u_dv_compact(self):
        """the compact panel takes _fp8_u_tail_dv in this build (fused: P = 4; separate: P = 2;
        fused P = 2 with the epilogue_smem_rows norm at FP8_U_DV_SHARED_ROW_FUSED_T)."""
        return self.FP8_U_DV_ROWS and ((self._fp8_u_xpose_lanes() == 4) == bool(self.smem_conv)
                                       or self._fp8_u_dv_shared_row_fused()
                                       or (not self.smem_conv and self.tokens in self.FP8_U_DV_SEP_LANES4_T)
                                       or (bool(self.smem_conv) and self.tokens in self.FP8_U_DV_FUSED_P2_T))

    # the compact-panel U tails (_fp8_u_tail_dv) store the query rows themselves
    # instead of the epilogue slab (_fp8_epilogue_slabs: BF16 pack of the C fragment, stmatrix into the epilogue
    # scratch, sync, LDS.128, then the out store). The query rows' FP32 values sit in the transposed U rows next to the
    # U rows (T3: targets 9..11 are rows 9..11 already; T1 / T2: the q = 0 lanes also write tile 1's query targets
    # into rows 3T.. (the padding targets 3T..7, which this form does not write)), so the reader lanes of those rows hold
    # the query values in dv order: they pack them to BF16 and store them to out (or to the epilogue_smem_rows norm's SC row).
    # Same bytes (out = RN_bf16(solved), the same zero_inactive_out / valid_len rules). Not with the "epilogue" norm
    # (_norm_query_rows reads the slab's scratch) and not at T4 (its queries, targets 12..15, are not transposed).
    FP8_U_QUERY_DIRECT = True
    # T4 too. Its query targets 12..15 (tile 1, lanes q = 2, 3) go to rows 12..15 of the same layout,
    # placed in the warp's own 512-B epilogue scratch slice (UW bytes 4096 + 512 w; the slab's stmatrix target, free in
    # the same window) at byte (row offset - 768): the P = 2 reader's lanes 24..31 (which duplicated lane 23 before)
    # read them.
    FP8_U_QUERY_DIRECT_TMAX = 4

    def _fp8_query_direct(self, norm):
        """the compact U tail stores the query rows itself (FP8_U_QUERY_DIRECT) in this build."""
        lanes = self._fp8_u_xpose_lanes()
        return (self.FP8_U_QUERY_DIRECT and self.tokens <= self.FP8_U_QUERY_DIRECT_TMAX
                and (norm is None or self.gated_norm_impl == "epilogue_smem_rows")
                and not (self.fp8_u_transpose_compact and self._fp8_u_dv_compact() and lanes == 4
                         and not self.FP8_U_DV_ROWS80))

    @cute.jit
    def _fp8_query_put(self, words, is_q, token, out_off, col, output_rows, valid_len, live_limit, all_tokens_live,
                       masked_stores: cutlass.Constexpr, norm):
        """store this lane's BF16 words (dv columns col.. of query token `token`, out row offset out_off in
        elements) as _fp8_epilogue_slabs would: epilogue_smem_rows norm: into the SC row (every query token < T); else to out
        for live tokens (valid_len on the masked path, else the live limit), +0 for the others with
        zero_inactive_out. is_q: this lane holds a query row (token < T)."""
        if cutlass.const_expr(norm is not None):
            if is_q:
                sstore(norm[1] + token * 128 + col * 2, words)
        else:
            address = (output_rows.iterator + out_off + col).toint()
            if cutlass.const_expr((not masked_stores) and all_tokens_live):
                if is_q:
                    gstore(address, words)
            else:
                live = token < (valid_len if masked_stores else live_limit)
                if cutlass.const_expr(self.zero_inactive_out):
                    if is_q:
                        gstore(address, [sel(live, x, Uint32(0), Uint32) for x in words])
                else:
                    if is_q & live:
                        gstore(address, words)

    def _fp8_u_xpose_lanes(self):
        """lanes per U row, the largest power of two P <= FP8_U_XPOSE_LANES_MAX with 3T P <= 32."""
        p = 1
        while 2 * p * 3 * self.tokens <= 32 and 2 * p <= self.FP8_U_XPOSE_LANES_MAX:
            p *= 2
        return p

    @property
    def fp8_u_transpose_compact(self):
        """the compact-panel transpose-first U quantizer (_fp8_u_tail_dv) in this build."""
        return (self.state_fp8 and self.FP8_U_XPOSE_COMPACT and self.compact_panel and not self.fp8_u_item_scale
                and self.fp8_sep_forms)

    @property
    def fp8_u_transpose(self):
        """the wide-panel transpose-first U quantizer in this build."""
        return (self.state_fp8 and self.FP8_U_TRANSPOSE and not self.compact_panel and not self.fp8_u_item_scale
                and self.fp8_sep_forms and (self._fp8_layout() == "inplace" or self._fused_u_xpose))

    # fused kernel (set at trace time by FusedConvGdpKernel.kernel when its SMEM tail has room): warps 0..2
    # transpose in UW bytes 1920 w .. (UW is dead between _build_d and the item's retire on the wide panel: W1 restages
    # it only after the retire), warp 3 and the amax table (sUAmax moves off UW bytes 3072..) in a 2,432-B tail buffer.
    _fused_u_xpose = False

    def _fp8_rate(self, den):
        """448 / den: correctly rounded (as (448 / 4) / (den / 4)), or rcp.approx(fl(den fl(1 / 448))) (fp8_relaxed_scalars,
        the same product as _fp8_inv_rate's scale; den / 448 >= 2^-117 and <= FLT_MAX / 448 keeps the
        reciprocal normal for every finite den >= 448 2^-117)."""
        if cutlass.const_expr(self.fp8_relaxed_scalars):
            return rcp_approx(den * Float32(1.0 / E4M3_MAX))
        return div_rn(Float32(E4M3_MAX * 0.25), den * Float32(0.25))

    def _fp8_inv_rate(self, den):
        """den / 448: correctly rounded, or fl(den fl(1 / 448)) (fp8_relaxed_scalars)."""
        if cutlass.const_expr(self.fp8_relaxed_scalars):
            return den * Float32(1.0 / E4M3_MAX)
        return div_rn(den, Float32(E4M3_MAX))

    @property
    def state_fp8(self):
        """float8_e4m3fn: E4M3 codes + one FP32 scale per dv row (STATE_DTYPES)."""
        return self.state_dtype == "float8_e4m3fn"

    # float8_e4m3fn test option (compile-time): False stores the flush scale 1/r without the row-L2 correction.
    fp8_norm_correction = True
    # float8_e4m3fn flush scale fit (compile-time, with fp8_norm_correction): "norm" s = (1/r) sqrt(sum y^2 / sum q^2)
    # (||s q|| = ||x||), "lsq" s = (1/r) sum y q / sum q^2 (argmin_s ||x - s q||). 1/r when every code is 0 either
    # way (lsq: y q >= 0 elementwise, so sum y q > 0 whenever sum q^2 > 0). The same codes either way. lsq forms
    # sum y q by FFMA2 on the codes widened exactly to FP32 and sum q^2 in the same pass (_fp8_quant_half_lsq).
    FP8_SCALE_FITS = ("norm", "lsq")
    fp8_scale_fit = "norm"
    # fp8_phase (float8_e4m3fn only; None = off, the run-time path flag everywhere):
    #   "flush" / "nf": every item's path is a trace-time constant (flush / non-flush): the class probe builds of
    #       the phase split, correct only on launches whose items all take that path (all-flush / no-flush traffic).
    #   "switch": the phase-switch loops (_phase_paths: each role runs a flush-specialized item loop while its items
    #       flush, then a non-flush-specialized loop; claims are flush-first, so a CTA switches at most once).
    #   "split": one item loop, each role's item body called once per path inside a per-item run-time branch
    #       (_*_item_split): the same specialized bodies, but both inside one loop (hoisted invariants of both live
    #       across the loop: spills at some cells, none at others).
    FP8_PHASES = (None, "flush", "nf", "switch", "split")
    fp8_phase = None
    # fp8_phase_roles (float8_e4m3fn; with fp8_phase "switch" / "split"): None = every role's item loop takes the form;
    # a tuple of "w0" / "w1" / "math" = only those roles' loops (the others run the one loop with the run-time path
    # flag). W0's and W1's flush / non-flush bodies differ by a few instructions but each copy is a full body (i-cache).
    FP8_PHASE_ROLES = ("w0", "w1", "math")
    fp8_phase_roles = None

    def _phase_role(self, role):
        """fp8_phase applies to `role`'s item loop (role None: the separate GDP's callers, every role)."""
        return role is None or self.fp8_phase_roles is None or role in self.fp8_phase_roles

    # The item bodies: with fp8_phase "split" every role calls its item body once per path inside one run-time
    # branch on the item's path (_*_item_split), so `flush` is a trace-time constant in each copy. Other builds call
    # the body directly (same trace).
    def _w0_item(self, ctx, flush, *args, **kw):
        if self.fp8_phase == "split" and self.state_fp8 and self._phase_role("w0"):
            return self._w0_item_split(ctx, flush, *args, **kw)
        return self._w0_item_body(ctx, flush, *args, **kw)

    def _w1_item(self, ctx, flush, *args, **kw):
        if self.fp8_phase == "split" and self.state_fp8 and self._phase_role("w1"):
            return self._w1_item_split(ctx, flush, *args, **kw)
        return self._w1_item_body(ctx, flush, *args, **kw)

    def _math_item(self, ctx, flush, *args, **kw):
        if self.fp8_phase == "split" and self.state_fp8 and self._phase_role("math"):
            return self._math_item_split(ctx, flush, *args, **kw)
        return self._math_item_body(ctx, flush, *args, **kw)

    @cute.jit
    def _w0_item_split(self, ctx, flush, batch_idx, head_idx, slot, base, hist_len, valid_len, lane, phase,
                       flush_phase, claim_next: cutlass.Constexpr = False, clc_phase=None, mailbox_buf=None,
                       defer_store_wait: cutlass.Constexpr = False, state_preissued: cutlass.Constexpr = False,
                       history_preissued: cutlass.Constexpr = False, history_issued=None, state_issued=None,
                       opaque_zero=None, gate_inputs=None, late_claim: cutlass.Constexpr = False):
        """_w0_item, one copy per path (fp8_phase "split"). Returns the body's next_meta (claim_next) or None."""
        args = (batch_idx, head_idx, slot, base, hist_len, valid_len, lane, phase, flush_phase, claim_next, clc_phase,
                mailbox_buf, defer_store_wait, state_preissued, history_preissued, history_issued, state_issued,
                opaque_zero, gate_inputs, late_claim)
        res = None
        if cutlass.const_expr(claim_next):
            next_slot, next_hist_len, next_base, next_valid_len = Int32(-1), Int32(0), Int32(0), Int32(0)
            if flush:
                next_slot, next_hist_len, next_base, next_valid_len = self._w0_item_body(ctx, Boolean(True), *args)
            else:
                next_slot, next_hist_len, next_base, next_valid_len = self._w0_item_body(ctx, Boolean(False), *args)
            res = (next_slot, next_hist_len, next_base, next_valid_len)
        else:
            if flush:
                self._w0_item_body(ctx, Boolean(True), *args)
            else:
                self._w0_item_body(ctx, Boolean(False), *args)
        return res

    @cute.jit
    def _w1_item_split(self, ctx, flush, batch_idx, head_idx, slot, valid_len, lane, opaque_zero, base, hist_len,
                       phase, flush_phase, gram_c_free_phase, conv_args=None):
        """_w1_item, one copy per path (fp8_phase "split")."""
        if flush:
            self._w1_item_body(ctx, Boolean(True), batch_idx, head_idx, slot, valid_len, lane, opaque_zero, base,
                               hist_len, phase, flush_phase, gram_c_free_phase, conv_args)
        else:
            self._w1_item_body(ctx, Boolean(False), batch_idx, head_idx, slot, valid_len, lane, opaque_zero, base,
                               hist_len, phase, flush_phase, gram_c_free_phase, conv_args)

    @cute.jit
    def _math_item_split(self, ctx, flush, batch_idx, head_idx, slot, base, hist_len, valid_len, tid, phase,
                         flush_phase, conv_args=None, retire=None, tmem_base_pre=None, seed_word=None, cursor=None):
        """_math_item, one copy per path (fp8_phase "split")."""
        if flush:
            self._math_item_body(ctx, Boolean(True), batch_idx, head_idx, slot, base, hist_len, valid_len, tid, phase,
                                 flush_phase, conv_args, retire, tmem_base_pre, seed_word, cursor)
        else:
            self._math_item_body(ctx, Boolean(False), batch_idx, head_idx, slot, base, hist_len, valid_len, tid,
                                 phase, flush_phase, conv_args, retire, tmem_base_pre, seed_word, cursor)

    def _phase_paths(self, role=None):
        """The item loops' paths, in order (trace time): (None,) = one loop with the run-time path flag; fp8_phase
        "switch": (True, False, None) = a flush-specialized loop while the items flush, then a non-flush-specialized
        loop while they do not, then the run-time loop for any rest (reached only if a flush item follows a non-flush
        one, i.e. without the flush-first order: never with the path order's ranks and CLC's increasing claims). Three
        sequential loops, not one loop with a per-item branch: each loop's hoisted invariants then live only in that
        loop (the branch form spilled 23 / 14 at fused T4 B512)."""
        if self.fp8_phase == "switch" and self.state_fp8 and self._phase_role(role):
            return (True, False, None)
        return (None,)

    def _phase_loop_cond(self, sMailbox, cursor, loop_end, flush_min, path):
        """An item loop's condition: cursor < loop_end, and for a specialized loop (path True / False) the current item
        (mailbox buffer bit 2 of the cursor, published before this point as for _item_header) takes that path."""
        if path is None:
            return cursor < loop_end
        is_flush = sMailbox[MB_HIST_LEN, (cursor >> 2) & 1] >= flush_min
        return (cursor < loop_end) & (is_flush if path else is_flush == Boolean(False))

    def _phase_flag(self, hist_len, flush_min, path=None):
        """An item's path (hist_len >= flush_min), or the trace-time constant of a class / phase body: `path` (the
        phase-switch loop's body) or fp8_phase "flush" / "nf"."""
        if path is not None:
            return Boolean(bool(path))
        if self.fp8_phase in ("flush", "nf"):
            return Boolean(self.fp8_phase == "flush")
        return hist_len >= flush_min
    # float8_e4m3fn flush: the requant's two quantize + publish passes as one rolled loop
    # (`_fp8_requant_halves_rolled`, same operations; the fused kernel sets it: smaller code). False: unrolled.
    fp8_requant_rolled = False
    # (float8_e4m3fn, fp8_requant_rolled only; candidate 4): the norm correction's sum q^2 of
    # BOTH halves inside the rolled quantize / publish loop body (one code copy instead of the loop's half-1 copy plus
    # a second copy after the store_ready arrive). Same accumulators and order (half 1, then half 0): same values. Half
    # 0's sum q^2 then runs before the store_ready arrive instead of after it.
    # timing (B200, placed): fused T8 B64 / B128 -0.46 / -0.49 % post (B512 +0.11 %); T6 B128 +0.19 % and
    # T4 B64 / B128 / B512 +0.70 / +0.62 / +0.89 % WORSE (R waits for the extra half): on only at T >= MIN_T (T8).
    FP8_SUMQ2_IN_LOOP = True
    FP8_SUMQ2_IN_LOOP_MIN_T = 8
    # (knob fused_fp8_sumq2_in_loop; float8_e4m3fn fused only) None = the rule above (FP8_SUMQ2_IN_LOOP, T >= MIN_T);
    # True / False: in the loop body / not at this launch (same values either way).
    fp8_sumq2_in_loop_knob = None
    # the separate GDP's s8 forms in shared GdpStages code (plain-code Kt and the 2^8-scaled
    # flush drain; the FFMA2 fold, the FMUL2 U-rate products, the FMUL2 / FFMA2 projection, the U-store
    # predicate lane < 3 x limit). FP8_FUSED_SEP_FORMS = True: the fused kernel takes them too (post
    # -0.2..-1.8 % vs the fused-only forms at the timed cells, README); False gives the fused-only forms (fp8_sep_forms
    # False there: the code x 2^-8 Kt, the unscaled drain with FMUL2 + FFMA2 per pair, per-column U rates).
    FP8_FUSED_SEP_FORMS = True
    # range guard (OFF): with fp8_sep_forms the flush requant would clamp den' to FLT_MAX and keep 1 / r for
    # rows with an infinite y (_fold_requant_fp8), so checkpoint rows with a folded value |x| >= 2^120 - 2^95 saturate (codes
    # +-448, scale ~2^119) instead of turning non-finite. Timed: tie at 12 of 13 cells but fused
    # H80 T4 B512 +0.45 us (+0.13 %), so it is not free: off, and the limit is documented (op.py). True builds it.
    FP8_FLUSH_RANGE_GUARD = False
    # separate GDP, FP8_D_HMUL2 "nonflush": the gate tables also store c16 = RN16(c) (sHistWeight bytes
    # 192..287) and the non-flush _build_d loads it (one LDS.64) instead of packing the FP32 quad (2 F2FP per block per
    # thread). Same bytes.
    FP8_D16_TABLE = True

    def _fp8_d16_table(self):
        return (self.state_fp8 and self._fp8_d_form() == "nonflush" and self.FP8_D16_TABLE and not self.smem_conv
                and self.tokens not in self.FP8_D16_TABLE_OFF_T)

    # (B200, placed, post vs separate + rec B128): T4 -0.28 %, T5 -0.26 %, T6 -0.11 % (better); T7
    # +0.11 % (worse); T8 +0.27 % in a screen (4 spill instructions at the 80-register wall). Off at T7 / T8.
    FP8_D16_TABLE_OFF_T = (7, 8)

    @property
    def fp8_sep_forms(self):
        """float8_e4m3fn: the s8 shared-code forms (FP8_FUSED_SEP_FORMS above) in this kernel."""
        return self.state_fp8 and (not self.smem_conv or self.FP8_FUSED_SEP_FORMS)

    def _fp8_flush_inv_r(self, den):
        """The flush requant's 1/r = den / 448 (the row scale before the norm correction); x 2^-8 with fp8_sep_forms
        (p2: den is 2^8-scaled)."""
        if cutlass.const_expr(self.fp8_sep_forms):
            return self._fp8_inv_rate(den) * Float32(2.0 ** -8)
        return self._fp8_inv_rate(den)

    @property
    def fp8_kexp_skip_w2(self):
        """float8_e4m3fn flush: the old-K expansion (_expand_old_k_fp8) runs on math warps 3..5 only, not on
        warp 2 (the gate-table builder), at T 1..4: about -0.35..-0.45 us post at T4 B64 / B128, -0.25 at T3, ~0 at T2
        (this step alone, on top of W1's dropped old_k_ready wait / fence); T1 -0.18 / -0.29 us at B64 / B128 on r4
       . T >= 5 (T6 -0.1, T8 0 / +0.15) keeps all four math warps (T >= 6: after gram_done / the
        tables barrier). The same Kt bytes either way.
        Not when W0 builds the gate tables (the fused kernel's w0_tables): warp 2 then builds nothing and
        only waited at the tables barrier for warps 3..5's expansion (about 1,300 cycles per flush item at T4 B128 in
        a timer trace), so all four math warps expand."""
        return 1 <= self.tokens <= 4 and not self.w0_tables and self.table_warp >= 2

    # (the fused kernel sets it; float8_e4m3fn with the rolled requant only): on flush items a math warp
    # (warp 2) issues the second fold half F1 and R itself (and commits fold_done[1], r_done[1], h_done) once the math
    # warps' fold_free[0] / store_ready[0] mbarriers complete, instead of handing both to W1 through named barriers 13 /
    # 14 / 15 (two W1 wake-ups on the flush chain).
    FP8_MATH_FLUSH_ISSUE = False
    # (with math_flush_issue): math warp 2 also issues F0 on flush items, after the math warps' d_ready mbarrier (128
    # arrivals) and W0's gram_c_free mbarrier (32 arrivals after its Gram-C drain, flush items only); W0 then neither
    # syncs d_ready nor issues F0, so its flush inverse is not held behind the math warps' D.
    FP8_MATH_FLUSH_F0 = False
    # (fused float8_e4m3fn, with math_flush_f0): math warp 2 issues the S2T copy and the new
    # Gram right after the conv (all math warps arrive the fused kernel's sx_ready mbarrier, 128) and commits gram_done;
    # W0 still syncs named barrier 1 for its K-ring TMA store and the K-row scales, but issues no MMA there.
    FP8_MATH_GRAM = False
    # math_gram vs math_flush_f0 alone: T4 B64 / B128 -0.4 / -0.5 %, T1 B128 +0.76 % and T2 B128 +0.5 % WORSE;
    # math_gram on top of the other math-warp forms: T4 B64 / B128 -0.13 / -0.45 %, T8 B64 tie, T8 B128 -1.2 %.
    # T >= 4 only.
    MATH_GRAM_MIN_T = 4
    # math_flush_issue / math_flush_f0 (and so math_gram) only up to T7. On top of the other fused cuts the math-warp
    # flush issue lost at T8 H80 (B64 +1.27 %, B512 +0.65 %, B128 tie vs off at T8); off at T8 it ties the stack without it.
    MATH_FLUSH_MAX_T = 7
    # and not at T5 (math_flush_issue / math_flush_f0 / math_gram all off at T5 vs on: H80 B64 -0.70 %, B128 -0.99 %).
    # T6 is mixed (off: B64 -0.32 %, B128 -0.62 %, B512 +0.18 %) and T7 favours on (off: B64 +0.91 %, B128 +0.65 %): unchanged here.
    # (B200 post, norm on, fused T6 dispatch rows: standalone norm): off at T6 too. H80 B128 -0.14 %
    # (placed, better), B64 / B512 -0.20 / -0.34 %, H20 B512 -0.13 %, H8 B1280 -0.54 % (screens); -64 static
    # instructions, no spill. (T7 off: +0.81 % WORSE at B128, so T7 keeps it.)
    MATH_FLUSH_OFF_T = frozenset({5, 6})

    @property
    def math_gram(self):
        """math warp 2 issues the S2T copy and the new Gram (FP8_MATH_GRAM, with math_flush_f0, T >= 4)."""
        return self.FP8_MATH_GRAM and self.math_flush_f0 and self.tokens >= self.MATH_GRAM_MIN_T

    @property
    def math_flush_f0(self):
        """math warp 2 issues F0 too (FP8_MATH_FLUSH_F0, with math_flush_issue)."""
        return self.FP8_MATH_FLUSH_F0 and self.math_flush_issue

    @cute.jit
    def _math_issue_fold0(self, ctx, tmem_base, phase, flush_phase):
        """math warp 2 on flush items: wait d_ready (every math thread's D in TMEM and Kt in SKT, fenced) and
        gram_c_free (W0's Gram-C drain of TMEM cols 64..95; both mbarriers complete on flush items only), then
        F0 = D x Kt half 0 into TMEM cols 64..127 and fold_done[0] (W0's `_w0_issue_fold0`)."""
        cute.arch.mbarrier_wait(ctx["d_ready"], flush_phase)
        cute.arch.mbarrier_wait(ctx["gram_c_free"], flush_phase)
        U.fence_after_sync()
        skt_base = ctx["sKt"].iterator.toint()
        kt_desc = U.sdesc_mn_sw128(8192, 1024) | Uint64(skt_base >> 4)
        self._issue_fold_half(tmem_base, kt_desc, U.f16_idesc(64, 64, b_mn_major=True), 0)
        with cute.arch.elect_one():
            tcgen05.commit(ctx["fold_done"][0])

    @property
    def math_flush_issue(self):
        """math warp 2 issues F1 and R on flush items (FP8_MATH_FLUSH_ISSUE; fused float8_e4m3fn, rolled
        requant)."""
        return self.FP8_MATH_FLUSH_ISSUE and self.state_fp8 and self.smem_conv and self.fp8_requant_rolled \
            and not self.small_batch and self.tokens <= self.MATH_FLUSH_MAX_T \
            and self.tokens not in self.MATH_FLUSH_OFF_T

    @cute.jit
    def _math_issue_fold1(self, ctx, tmem_base):
        """math warp 2 (all lanes; the MMAs are warp-uniform): F1 = D x Kt half 1 into TMEM cols 64..127, then
        fold_done[1] (W1's flush F1 in `_w1_item`)."""
        skt_base = ctx["sKt"].iterator.toint()
        kt_desc = U.sdesc_mn_sw128(8192, 1024) | Uint64(skt_base >> 4)
        self._issue_fold_half(tmem_base, kt_desc, U.f16_idesc(64, 64, b_mn_major=True), 1)
        with cute.arch.elect_one():
            tcgen05.commit(ctx["fold_done"][1])

    @cute.jit
    def _math_issue_r(self, ctx, tmem_base):
        """math warp 2: R = S [K; Q]^T (kind::f8f6f4 on the new SS code tile and SX8, keys 0..127) into TMEM cols
        0.., then r_done[1] and h_done (W1's flush R in `_w1_item`; no H on flush)."""
        state_desc0 = U.sdesc_sw128(16384) | Uint64(ctx["sState"].iterator.toint() >> 4)
        x_desc = U.sdesc_sw128(16384) | Uint64(ctx["sX"].iterator.toint() >> 4)
        for k_block in cutlass.range_constexpr(4):
            umma_ss_f8(tmem_base, state_desc0 | Uint64(k_block * 2), x_desc | Uint64(k_block * 2),
                       f8_idesc(64, self.panel_targets), k_block > 0)
        with cute.arch.elect_one():
            tcgen05.commit(ctx["r_done"][1])
        with cute.arch.elect_one():
            tcgen05.commit(ctx["h_done"])

    @cute.jit
    def _w1_rh_mfi(self, ctx, flush, tmem_base, ss_base, sx_base, sc_base, phase, gram_c_free_phase):
        """math_flush_issue, W1 after its Grams: flush items only sync gram_c_free (W0's arrive; math warp 2 issues
        F1, R and the commits); non-flush items run `_w1_item`'s float8_e4m3fn non-flush R / H sequence unchanged."""
        if flush:
            # gram_c_free: named barrier 12 (W1 syncs, 64 threads; W0 arrives every item).
            named_barrier_sync(NBAR_GRAM_C_FREE, 64)
        else:
            state_full = ctx["state_full"]
            hist_gram_desc = U.sdesc_sw128(16384) | Uint64(sc_base >> 4)
            x_desc = U.sdesc_sw128(16384) | Uint64(sx_base >> 4)
            rh_idesc = U.f16_idesc(64, self.panel_targets)
            state_desc0 = U.sdesc_sw128(16384) | Uint64(ss_base >> 4)
            cute.arch.mbarrier_wait(state_full[0], phase)
            U.fence_after_sync()
            for k_block in cutlass.range_constexpr(2):
                umma_ss_f8(tmem_base, state_desc0 | Uint64(k_block * 2), x_desc | Uint64(k_block * 2),
                           f8_idesc(64, self.panel_targets), k_block > 0)
            U.fence_after_sync()
            for k_block in cutlass.range_constexpr(2, 4):
                umma_ss_f8(tmem_base, state_desc0 | Uint64(k_block * 2), x_desc | Uint64(k_block * 2),
                           f8_idesc(64, self.panel_targets), True)
            with cute.arch.elect_one():
                tcgen05.commit(ctx["r_done"][1])
            named_barrier_sync(NBAR_D_READY, 160)
            named_barrier_sync(NBAR_GRAM_C_FREE, 64)
            U.fence_after_sync()
            for k_block in cutlass.range_constexpr(2):
                U.umma_ts(tmem_base + 64, tmem_base + 32 + k_block * 8,
                          hist_gram_desc | Uint64(k_block * 2), rh_idesc, k_block > 0)
            with cute.arch.elect_one():
                tcgen05.commit(ctx["h_done"])

    # (fused float8_e4m3fn, epilogue_smem_rows norm): the norm's gate factors are formed at their use
    # (gated_norm.load_row_gates(defer=True)), not right behind their z loads at the item's start, where the load wait
    # held the math warps of tokens 4 g + warp % 4 before their conv (every math warp at T4, warps 4 / 5 at T2). Not
    # at T1: token 0's warp (4) has no conv there, so the early factors cost nothing and the deferred ones lengthen the
    # item's tail (T1 B128 +0.25 %, B64 tie).
    SHARED_ROW_DEFER = False
    # SHARED_ROW_DEFER in the separate float8_e4m3fn GDP too (its epilogue_smem_rows placements: T2 / T3 small batch).
    SEP_SHARED_ROW_DEFER = True
    # the separate float8_e4m3fn GDP's gate tables take the fused kernel's owned-prefix sums (
    # S1: one ISETP + FADD per token instead of ISETP + FADD + ISETP + FSEL; the same prefix values).
    SEP_OWNED_PREFIX = True

    # the "epilogue" gated norm with 16 lanes per token (gated_norm.normalize4; every math warp at T8) in the
    # separate float8_e4m3fn GDP at these T. Same bits as the 8-lane form. Separate T8 post -0.4..-0.5 % (B64 / B128,
    # with and without the record table); NOT the fused kernel: fused T8 B128 +0.4 %, B512 +2.9 % (its idle norm warps
    # start the next item's conv; ns1). (on the fused kernel at T5 / T6, below, and at T8 by the
    # fused_fp8_norm_spread knob on the rows up to 8960 items.)
    FP8_NORM_SPREAD_T = (5, 6, 7, 8)
    # the FUSED kernel's in-kernel "epilogue" norm takes the same spread form at these T (math warps 0..2 at
    # T5 / T6; the 8-lane form runs 2 warps x 4 token slots, 2 or 3 of them dead). Same bytes. B200 post H80, norm on,
    # vs the standalone norm of the rows (screens): fused T6 B32 (epilogue row) -2.2 %, B64 / B128 / B256 /
    # B384 -1.34 / -1.23 / -0.73 / -0.21 %, B512 tie, H20 B512 -0.97 %, H8 B1280 -0.72 %; T5 B128 / B256 / B512
    # -1.04 / -1.41 / -0.84 %. The 8-lane epilogue at T6 B128: +0.12 % vs standalone (the 6 tokens on 2 warps x 4
    # slots: the norm tail's latency, not its instruction count (-47 per item for spread), decides). Other maps at T6
    # B128, vs spread: warp m = 0 or 1 idle instead of 2 +0.41 / +0.50 %, 8-lane + 16-lane on two warps +1.8 %, one
    # warp in two passes +6.8 %. Not T7 (B128 +1.0 %). T8: the fused knob fused_fp8_norm_spread (small-B rows).
    FP8_FUSED_NORM_SPREAD_T = (5, 6)
    # _norm_query_rows_spread reads its scratch words by unsigned address math at these T (same bytes; the
    # DSL's signed column form costs 4..8 more instructions per warp). Post B128 H80 (screens, vs):
    # separate T7 + rec -0.27..-0.33 us, T6 (with the narrow panel) part of its gain; T8 +0.15..+0.21 us WORSE
    # (register-allocation knock-on: +49 instructions per item), so not at T8.
    NORM_SPREAD_UADDR_T = (5, 6, 7)
    # the fused kernel's 8-lane _norm_query_rows reads its scratch words by the same unsigned address math at
    # these T (in practice T7 / T8, the fused rows with the in-kernel epilogue norm; unlike the separate spread form it
    # pays at T8). Post H80 (placed, vs): fused T8 B128 -0.10 %, + rec -0.13 %, T7 B128 -0.10 % (better).
    NORM_UADDR_FUSED_T = (5, 6, 7, 8)
    # (knobs fused_fp8_norm_uaddr / prepare_gdp fp8_norm_uaddr; float8_e4m3fn only) None = NORM_UADDR_FUSED_T (8-lane
    # form, fused) / NORM_SPREAD_UADDR_T (spread form) decide; True / False: the unsigned-address scratch read in
    # whichever epilogue norm form this launch runs, or not (same bytes either way).
    fp8_norm_uaddr_knob = None
    # the separate float8_e4m3fn GDP's gate-table warp at these T is math warp 3 (warp_idx 3), not 2. SMSP
    # balance: a CTA's warps w occupy SM warp slots 6 k + w, so warps 0 (W0), 4 and the other CTA's warp 2 share an
    # SMSP pair, and W0 issues ~170 more instructions per item than W1. Moving the ~90-instruction table build off
    # warp 2 cuts the busiest SMSP's share (ncu smsp__inst_executed max / avg 1.114 -> 1.032 at T8 B128 H80).
    # Post (sep / sep + rec, B128 H80): T6 / T8 -0.5..-0.6 %. Warp 5 (same SMSP pair as warp 3) measured neutral.
    SEP_TABLE_WARP3_T = (5, 6, 7, 8)
    # unsigned warp remainders in the separate GDP's U / epilogue / norm address math at these T. T8 joined
    # in on the signed forms were hoisted out of the item loop there (unsigned measured +44 instr /
    # item), but after (BAL_SCALE_IN_GRAMA at T8, REG 80) ptxas re-materializes them per item (u_xpose
    # address, prefetch4 token); unsigned at T8: math -46 instr / item, REG 80, no spills; post R/tbl H80 (placed)
    # B128 -0.26 %, B512 -0.22 % (faster on post and layer).
    UNSIGNED_WARP_T = (5, 6, 7, 8)
    # (float8_e4m3fn only) the solve's V-tile ldmatrix.x2.trans addresses from one per-lane swizzled offset: every V
    # block base is 1024-B aligned and the tiles are 1024 B apart, so swz(base + off + 1024 tile) = base + 1024 tile +
    # swz(off) with off = 128 (lane & 7) + 16 ((lane >> 3) & 1) + 32 (warp % 4) (the copy's own lane address); one
    # offset per item instead of CuTe's partition + swizzle per tile. Same loads. Per path (separate GDP: _SEP_T,
    # fused: _FUSED_T); empty = off.
    SOLVE_V_LANE_SEP_T = (2, 6, 8)
    SOLVE_V_LANE_FUSED_T = (8,)
    # (knobs fused_solve_v_lane / prepare_gdp solve_v_lane; any state dtype) None = the T sets above (float8_e4m3fn;
    # 16-bit: off); True / False: the per-lane V-tile offset form at this launch or not (same loads).
    solve_v_lane_knob = None
    # (float8_e4m3fn only) the old-K (W0) / old-U (W1) code staging's per-chunk zero-fill predicate as one per-lane row
    # limit, lim = 3 P - lane_row once per item and `lim > rows per pass x p` (a compare with an immediate) per chunk,
    # instead of `rows per pass x p + lane_row < 3 P` (an add and a compare) per chunk. Same predicates. Empty = off.
    STAGE_ROW_LIMIT_T = (1, 2, 3, 4, 5, 6, 7, 8)
    # (knobs fused_stage_row_limit / prepare_gdp stage_row_limit; any state dtype) None = STAGE_ROW_LIMIT_T
    # (float8_e4m3fn; 16-bit: off); True / False: the row-limit form at this launch or not (same predicates).
    stage_row_limit_knob = None
    # (knobs fused_gwait_literal / prepare_gdp gwait_literal; 16-bit new Gram, _issue_new_gram) None / False: one S2T
    # copy, the gram_a_ready commit, the wait. True: the spec-literal order (FP16_ADOPTION 13 / 19, as FP8's
    # _issue_new_gram_fp8): the chunk-1 copies (+4 columns of each K16 slice, no MMA A start address) first, the
    # commit, then the chunk-0 copies (each at its MMA's TMEM A address: PTX tcgen05.cp -> tcgen05.mma, same thread and
    # address, pipelined), then the wait covers chunk 1. Same values. No effect on float8_e4m3fn builds.
    gwait_literal_knob = None
    # the math warps read the TMEM base (tmem_holding_buf, written once by W1's alloc before the CTA
    # barrier) once per CTA before the item loop instead of once per item (an LDS + R2UR per warp per item), at these T
    # (separate GDP: GLUE_TMEM_HOIST_SEP_T; fused: GLUE_TMEM_HOIST_FUSED_T). FP8 only. Empty = off.
    # Grid (H80, B64 / B128 / B512, B200): separate R/tbl better or tie at every T. Fused G/tbl excludes T8 and T1
    # (B512 worse, +0.07 / +0.12 %) and T4 (B64 epilogue_smem_rows norm build spills 30 LDL / STL, +11.5 %). drops
    # fused T2: with the two-rounding D on at fused T2 the hoist places worse there (T2 B128 G -0.18 % without it, faster on post and layer;
    # B64 / B512 tie; placed, B200 H80).
    GLUE_TMEM_HOIST_SEP_T = (1, 2, 3, 4, 5, 6, 7, 8)
    GLUE_TMEM_HOIST_FUSED_T = (3, 4, 5, 6, 7)
    # at these fused T the hoist also needs the fused knob fused_fp8_tmem_hoist (set by FP8 table rows: fused T4 from
    # 8961 items, the standalone-norm / norm-off builds of the prefix-prefetch knob set). Below that
    # the T4 knob set spills with the hoist: epilogue_smem_rows norm B64 H80 30 LDL / STL, and also the norm-off builds
    # (B64 H80 23 LDL + 8 STL, H20 B32 7 + 7; sass/).
    GLUE_TMEM_HOIST_FUSED_KNOB_T = (4,)
    # Per-item header forms, float8_e4m3fn only (16-bit SASS unchanged), per path and T; empty = off.
    # GLUE_HDR_VEC_*_T: the mailbox words by two 16-B vector LDS (words 0..3, 4..7 of the item's buffer) instead of one
    # LDS per word. GLUE_TID_PLAIN_*_T: the item header's thread index is a plain %tid.x (loop-invariant: LLVM may keep
    # it and the lane / warp math live across items) instead of tid_x_opaque per item.
    # B200 H80 norm on, fused no-table, post (placed, write flush): TID_PLAIN T2 B8 / B64 / B512
    # -2.32 / -0.74 / -1.39 %, T1 B64 -1.23 % (B8 tie, A/A noise 2 %); (separate GDP: spills at every T; fused T4 /
    # T7 spill, T6 / T8 more instructions). HDR_VEC T8 B512 -0.14 %, B64 tie; T6 B512 +0.25 % (worse); T3 / T4 /
    # T5 more instructions; separate GDP SASS unchanged.
    GLUE_HDR_VEC_SEP_T = ()
    GLUE_HDR_VEC_FUSED_T = (8,)
    GLUE_TID_PLAIN_SEP_T = ()
    # (fused T2 up to 80 items, norm on: the opaque form by the launch knob fused_fp8_glue_tid_plain in the FP8 table
    # rows; -1.2..-1.7 % there.)
    GLUE_TID_PLAIN_FUSED_T = (1, 2)
    # the fused float8_e4m3fn kernel's in-kernel gate (gate_log_alpha, log1p softplus) as DSL ops
    # instead of the conv's inline-PTX block _ptx.log_alpha_of at these T (same gate bits; the scheduler can
    # interleave the sequence with the surrounding code). Not in the tuple: the PTX form (the conv's instructions).
    # B200 H80, forced fused, placed, 2 processes, post: norm off T4 B512 / B1024 -0.57 / -0.49 %, T5 B128 /
    # B512 / B1024 -0.40 / -0.48 / -0.40 %, T6 / T7 / T8 B512 -0.13 / -0.17 / -0.18 %; norm on T5 B128 / B1024
    # -0.18 / -0.21 %, T6 / T7 / T8 B512 -0.17 / -0.27 / -0.24 %; ties: norm on T4 B512 / B1024, T5 B512, T6 B64,
    # norm off T6 B64 / B128, and (unplaced) T4 / T8 B4, T6 B2. 4-layer loop, layer: norm off T4 B512 -0.13 %,
    # T6 B512 -0.06 %, norm on T5 B1024 -0.07 %, the rest ties. T1-T3 (with the log1p folded into the log, the log1p
    # itself _ptx.log1p_of): B200 norm on, placed, 2 processes, post vs the PTX form: T2 B8 H6 -1.7 %, B8 H20 -1.9 %,
    # B8 H80 -1.0 %, B512 H80 -0.3 % (4-layer loop post -0.2 %, layer -0.1 %); T1 B512 H80 -0.4 %; T1 B8 H6, T3 B8 H6
    # and T3 B512 H80 tie.
    FP8_GATE_LOG1P_DSL_FUSED_T = (1, 2, 3, 4, 5, 6, 7, 8)
    # (a V-address delta form added 4 instructions per item and is not provided.)
    # one math-warp wait per item before D in the separate FP8 GDP (CLC launches, not small_batch) at
    # these T. gram_a_ready completes once per item and carries three producers: W1's tcgen05.commit after the item's
    # last Gram (the history Gram, or on flush items the new Gram), W1's 32 old-U cp.async noinc arrivals (was u_full)
    # and the table warp's 32 arrivals after its gate-table STS (was named barriers 6 / 11 toward the math warps).
    # The math warps then wait gram_a_ready alone (no gram_done, gate-table barrier or u_full wait: the commit after
    # the last Gram implies the new Gram's completion); W0 still syncs named barrier 11 with the table warp only (64).
    # every BAL_* set includes the compact panel (T1..T4) too. Its racecheck classes (sPanel W0
    # panel STS -> solve ldmatrix across barrier 9, W0's post-inverse arrive; sCumLogGate / sLastHistGate table
    # warp -> W1's g-ring reads across the retire; the documented barrier-11 class) are false positives: the twin
    # set mr + mt + m9 (retire, tables -> W0 and barrier 9 as mbarriers; patches) gives 0 errors in
    # total at separate T1 / T2 / T3 / T4 B100..B160 H16 (no table, rec, padding). Outputs byte-identical.
    BAL_WAIT_MERGE_T = (1, 2, 3, 4, 5, 6, 7, 8)
    # W0 arrives named barrier 9 (staging_done) after its inverse instead of before its panel, and the
    # math warps' inverse_ready sync (named barrier 4) goes: barrier 9 then publishes the panel too.
    BAL_STAGING_INV_T = (1, 2, 3, 4, 5, 6, 7, 8)
    # the g-ring append on W1 (the light SMSP pair; off W0, whose Gram C drain gates W1's H / F0) at
    # these T.
    BAL_GRING_W1_T = (1, 2, 3, 4, 5, 6, 7, 8)
    # W0 drains Gram C and releases it to W1 (gram_c_free) before it syncs the gate tables (named barrier 11),
    # so the table build does not gate W1's H / F0 issue (column_inverse builds; gram_done is the new Gram alone).
    BAL_DRAIN_FIRST_T = (1, 2, 3, 4, 5, 6, 7, 8)
    # the checkpoint's 256-B scale row TMA completes on gram_a_ready (W0's arrive + 256 tx bytes; needs
    # BAL_WAIT_MERGE_T) instead of state_full[0], so the math warps' non-flush state_full[0] wait goes (they read only the
    # scales; W1's R and the flush requant still wait state_full[0] for the code tile).
    BAL_SCALE_IN_GRAMA_T = (1, 2, 3, 4, 5, 6, 7, 8)
    # fused ports (state_fp8 fused kernel, not small_batch) at these T:
    # FUSED_BAL_U_T: the old-U noinc arrivals on gram_a_ready, which then completes once per item (non-flush: the
    #   history Gram's commit; flush: W1's arrive after its gram_done wait), so the math warps' u_full wait goes.
    # FUSED_BAL_STAGING_INV_T: W0 arrives named barrier 9 (staging_done) after its inverse instead of the
    #   inverse_ready mbarrier, and the math warps' inverse_ready wait goes.
    FUSED_BAL_U_T = (1, 2, 3, 4, 5, 6, 7, 8)
    FUSED_BAL_STAGING_INV_T = (1, 2, 3, 4, 5, 6, 7, 8)
    # FUSED_BAL_SCALE_T (needs FUSED_BAL_U_T): the checkpoint's scale row TMA on gram_a_ready (W0's arrive + 256 tx), so
    #   the math warps' non-flush state_full[0] wait goes (as BAL_SCALE_IN_GRAMA_T).
    FUSED_BAL_SCALE_T = (1, 2, 3, 4, 5, 6, 7, 8)

    # Early D: the fused float8_e4m3fn math warps build D before the Gram waits at these T (FusedConvGdpKernel sets
    # it; the separate GDP keeps its merged gram_a_ready wait). FP8_D_EARLY_FLUSH_T: the flush D (64 entries) too.
    FP8_D_EARLY_T = ()
    FP8_D_EARLY_FLUSH_T = ()

    def _d_early_flush(self):
        """with _d_early, the flush D early too (FP8_D_EARLY_FLUSH_T, or the fused knob
        fused_fp8_d_early_flush)."""
        return bool(getattr(self, "fused_fp8_d_early_flush", False)) or self.tokens in self.FP8_D_EARLY_FLUSH_T

    def _d_early(self):
        """Early D: D (and the old-U wait) before the new / history Gram waits (fused float8_e4m3fn CLC path at
        FP8_D_EARLY_T; the separate GDP keeps its order: its early-D form measured worse at T5 / T4 / T2)."""
        return bool(self.smem_conv and self.state_fp8 and not self.small_batch and self.tokens in self.FP8_D_EARLY_T)

    def _bal_scale(self):
        """the checkpoint's scale row completes on gram_a_ready in this build."""
        return (self._bal(self.BAL_SCALE_IN_GRAMA_T) and self._bal(self.BAL_WAIT_MERGE_T)) or (
            self._bal_f("SCALE") and self._bal_f("U"))

    # the fused ports named here stay off at these T when W1 builds the gate tables (table_warp 1: T2's
    # FP8_W1_TABLES_T and T4's FP8_W1_TABLES_UNROLLED_V_T; T4's rolled-V rows keep W0's tables and every port).
    # Likely cause: with W1 busy on the tables, old U / the scale row on gram_a_ready put W1's later arrival in front of
    # the math warps' D.
    # Placed (B200, post, U + SCALE off vs on): fused T4 B128 / B256 / B512 / H20 B512 -0.32 / -0.71 / -0.40 / -0.17 %,
    # T2 B128 -0.49 %; ties T2 B64 (F, G) and B128 G. STAGING_INV stays on (all three off: ties at T4 B128 / B512).
    # Ports are passed by name: FUSED_BAL_U_T / _STAGING_INV_T / _SCALE_T are equal tuple constants, which CPython
    # folds into ONE object, so an identity test cannot tell them apart.
    FUSED_BAL_W1_TABLES_OFF_T = (2, 4)
    FUSED_BAL_W1_TABLES_OFF = ('U', 'SCALE')

    # the fused knob fused_fp8_w1_ports_balance_off (FP8 table rows) overrides the two
    # constants above when set: a tuple of port names that stay off whenever W1 builds the gate tables (table_warp 1),
    # at any T. None (the default) = the constants.
    fused_fp8_w1_ports_balance_off = None

    def _bal_f(self, port):
        """the fused FP8 kernel's CLC path (smem_conv, not small_batch) at a T in FUSED_BAL_<port>_T
        (port: 'U', 'STAGING_INV' or 'SCALE'; not a FUSED_BAL_W1_TABLES_OFF port when W1 builds the gate
        tables at FUSED_BAL_W1_TABLES_OFF_T; not a fused_fp8_w1_ports_balance_off port with W1 tables when that is set)."""
        if self.fused_fp8_w1_ports_balance_off is not None:
            if self.table_warp == 1 and port in tuple(self.fused_fp8_w1_ports_balance_off):
                return False
        elif (self.table_warp == 1 and self.tokens in self.FUSED_BAL_W1_TABLES_OFF_T
                and port in self.FUSED_BAL_W1_TABLES_OFF):
            return False
        return bool(self.state_fp8 and self.smem_conv and not self.small_batch
                    and self.tokens in getattr(self, "FUSED_BAL_" + port + "_T"))

    def _glue_tmem_hoist(self):
        """the math warps' loop-invariant TMEM base read (GLUE_TMEM_HOIST_*_T)."""
        tset = self.GLUE_TMEM_HOIST_FUSED_T if self.smem_conv else self.GLUE_TMEM_HOIST_SEP_T
        if self.smem_conv and self.tokens in self.GLUE_TMEM_HOIST_FUSED_KNOB_T and not getattr(self, "fused_fp8_tmem_hoist", None):
            return False
        return bool(self.state_fp8 and not self.small_batch and self.tokens in tset)

    def _fp8_gate_log1p_dsl(self):
        """the fused FP8 gate's log1p softplus as DSL ops (FP8_GATE_LOG1P_DSL_FUSED_T)."""
        return bool(self.state_fp8 and self.smem_conv and self.tokens in self.FP8_GATE_LOG1P_DSL_FUSED_T)

    def _glue_form(self, name):
        """Whether the float8_e4m3fn header form `name` (HDR_VEC / TID_PLAIN) is on for this build."""
        tset = getattr(self, "GLUE_" + name + ("_FUSED_T" if self.smem_conv else "_SEP_T"))
        knob = getattr(self, "fused_fp8_glue_tid_plain", None) if name == "TID_PLAIN" and self.smem_conv else None
        return bool(self.state_fp8 and (self.tokens in tset if knob is None else knob))

    def _bal(self, tset):
        """the separate FP8 GDP's CLC path (not smem_conv, not small_batch) at a T in tset."""
        return bool(self.state_fp8 and not self.smem_conv and not self.small_batch and self.tokens in tset)

    @property
    def sep_table_warp(self):
        """The separate GDP's gate-table warp (2; 3 for float8_e4m3fn at SEP_TABLE_WARP3_T)."""
        if self._sep_cp_roles() is not None:
            return self._sep_cp_roles()[0]
        return 3 if self.state_fp8 and self.tokens in self.SEP_TABLE_WARP3_T else 2

    # the separate float8_e4m3fn GDP's compact panel (T1..T4): T -> (gate-table warp_idx, helper
    # warp_idx % 4). The table warp also parks its FP32 U slice before the retire (_fp8_u_tail*: UW bytes 3328..4095)
    # and the helper quantizes / stores that slice (dv 16 park_w ..) after it. Not listed: (2, W2_HELPER). SMSP pairs
    # (in the slot model where warps 0, 2, 4 share one pair, 1, 3, 5 the other): with warp 2 building the tables next to
    # W0's ~170-instruction surplus, ncu smsp__inst_executed max / avg was 1.10..1.11 (intra-SM ~1.075) at separate
    # T1..T4 B128 H80 + rec; the table warp on warp 3 (W1's pair) with warp 2 as helper: 1.05 (intra-SM 1.03..1.04).
    # Post (B200, placed, 22 cells T1..T4 incl. H8 / H20, sep and sep + rec): -0.31..-0.79 %, better
    # in every cell. Helper on warp 4 (3, 0) and helper on warp 5 (3, 1) tie / trail (3, 2); table warp 5 (5, 3) +0.2 %.
    # The documented barrier-11 racecheck class moves with the table writer (math warp 1 = warp 3, as at T5..T8).
    SEP_CP_TABLE_PARK = {1: (3, 2), 2: (3, 2), 3: (3, 2), 4: (3, 2)}

    def _sep_cp_roles(self):
        """(table / park warp_idx, helper warp_idx % 4) of this build's separate compact panel, or None."""
        if self.smem_conv or not self.state_fp8 or not self.compact_panel:
            return None
        return self.SEP_CP_TABLE_PARK.get(self.tokens)

    def _park_w(self):
        """warp_idx % 4 of the compact-panel U park warp (2 unless SEP_CP_TABLE_PARK)."""
        roles = self._sep_cp_roles()
        w = 2 if roles is None else roles[0] % 4
        assert w != 0
        return w

    def _helper_w(self):
        """warp_idx % 4 of the compact-panel park helper (W2_HELPER unless SEP_CP_TABLE_PARK)."""
        roles = self._sep_cp_roles()
        w = W2_HELPER if roles is None else roles[1]
        assert w != self._park_w()
        return w

    @property
    def shared_row_defer(self):
        """the deferred epilogue_smem_rows gate factors (SHARED_ROW_DEFER; fused float8_e4m3fn)."""
        return bool((self.SHARED_ROW_DEFER and self.smem_conv or self.SEP_SHARED_ROW_DEFER and not self.smem_conv)
                    and self.state_fp8 and self.tokens >= 2)

    @property
    def fold_split(self):
        """float32: the fold's A operand (the history products) is an FP16 hi / lo pair (_build_d split,
        _issue_fold_half_lo). bfloat16 folds a single FP16 operand, as float16: its 8-bit storage rounding swamps the
        lo term."""
        return self.state_dtype == "float32"

    @property
    def banked(self):
        return self.ring_layout == "banked"

    def sr_seed_preload(self):
        """stochastic_rounding, CLC loops: the math warps load the seed word once per CTA (_math_item's seed_word)
        instead of per flush item. Trace time, sm_100a (B200) only: on sm_103a (B300) the preload measured slower at
        every tested separate and fused cell, so those builds keep the per-item load."""
        return self.stochastic_rounding and not compiling_for_sm103()

    @property
    def bank_slots(self):
        """banked: slots per bank, S = R / 2 (compile-time, from the ring's shape)."""
        return self.ring_slots // 2

    def _ring_origin(self, bank):
        """banked: the history origin (physical slot of history entry 0) of a request's bank word."""
        return Int32(self.bank_slots) * bank

    def _bank_flip(self, origin):
        """banked: the other bank's origin, S - origin for origin in {0, S} (an XOR with S when S is a power of
        2)."""
        if cutlass.const_expr((self.bank_slots & (self.bank_slots - 1)) == 0):
            return origin ^ Int32(self.bank_slots)
        return Int32(self.bank_slots) - origin

    def _ring_cursor(self, ring_start):
        """Canonical: the caller's cursor (0 <= ring_start < ring_start_modulus) -> the ring slot of history entry 0,
        ring_start mod R (the identity when ring_start_modulus == R). banked: unused (the identity)."""
        if cutlass.const_expr(self.banked or self.ring_start_modulus is None
                              or self.ring_start_modulus == self.ring_slots):
            return ring_start
        return Int32(Uint32(ring_start) % Uint32(self.ring_slots))

    def _ring_wrap(self, slot):
        """Ring slot s in [0, 2R) -> s mod R (canonical: one conditional subtract); banked: s (a bank never
        wraps)."""
        if cutlass.const_expr(self.banked):
            return slot
        return sel(slot >= self.ring_slots, slot - self.ring_slots, slot, Int32)

    def _append_slot0(self, origin, hist_len, flush_min):
        """The physical slot of the step's first appended token: canonical (base + P) mod R (base < R,
        P <= 8 + T < R: one conditional subtract); banked S (bank ^ flush) + (flush ? 0 : P), origin = S bank."""
        if cutlass.const_expr(self.banked):
            if cutlass.const_expr(self.fp8_phase in ("flush", "nf")):
                return self._bank_flip(origin) if self.fp8_phase == "flush" else origin + hist_len
            return sel(hist_len >= flush_min, self._bank_flip(origin), origin + hist_len, Int32)
        return self._ring_wrap(origin + hist_len)

    def _history_source(self, first, limit, unwrapped, wrapped):
        """History staging source base: canonical selects the wrapped base past the ring's end (first >= limit);
        banked history never wraps."""
        if cutlass.const_expr(self.banked):
            return unwrapped
        return sel(first < limit, unwrapped, wrapped, Int64)

    @property
    def w0_tables(self):
        """W0 builds the gate tables (smem_conv with w0_builds_gate_tables)."""
        return self.smem_conv and self.w0_builds_gate_tables

    @property
    def query_row(self):
        """The first Q row of the X panel (and of the solve's targets): 3T (compact panel, T3 / T4), 8 (compact panel,
        T1 / T2: the K rows 3T..7 are padding, so U targets and queries keep separate 8-target tiles as at T3) or 24."""
        if self.compact_panel:
            return max(3 * self.tokens, 8)
        if self.narrow_panel:
            rounded = (3 * self.tokens + 7) // 8 * 8
            return rounded if rounded + self.tokens <= 24 else 3 * self.tokens
        return 24

    @property
    def gram_sources(self):
        """N of the new Gram: the K sources that exist, 16 when 3T <= 16, else 24."""
        return 16 if 3 * self.tokens <= 16 else 24

    @property
    def panel_targets(self):
        """Targets (U rows + queries) R, H and the solve cover: 16 on the compact panel (T <= 4, so query_row + T <=
        16), 24 on the float8_e4m3fn narrow panel, else 32."""
        if self.compact_panel:
            return 16
        if self.narrow_panel:
            return 24
        return 32

    def _slab_queries_within_t(self):
        """Trace time: every query target of the epilogue's 16-target slabs is a token < T (the slabs end at
        16 ceil(panel_targets / 16); the narrow panel's last slab runs past its 24 targets). Equals
        panel_targets <= 4T on the wide and compact panels."""
        return 16 * ((self.panel_targets + 15) // 16) - self.query_row <= self.tokens

    @property
    def drain_cols(self):
        """N of R and H, and the width of their TMEM drains: 16 or 32."""
        return 16 if self.panel_targets == 16 else 32

    def _publish_next(self, sMailbox, buf, slot, hist_len, base, valid_len):
        """Mailbox buffer `buf` <- the next item's slot, hist_len, window base and valid_len (words 0..3)."""
        sMailbox[MB_SLOT, buf] = slot
        sMailbox[MB_HIST_LEN, buf] = hist_len
        sMailbox[MB_BASE, buf] = base
        sMailbox[MB_VALID_LEN, buf] = valid_len

    def _next_cursor(self, sMailbox, cursor, mailbox_buf, slot, flush, use_clc):
        """The next loop cursor: the claimed item (mailbox word 5; CLC; ITEM_END when none) or item + resident slots
        (one item per CTA: past _loop_end), with the phase bits toggled (the bit layout of the item loops' cursor:
        GdpReplayKernel.kernel). cursor word (_cursor_word): mailbox word 5 already holds the whole next cursor
        (W0 lane 0, _publish_cursor)."""
        if cutlass.const_expr(use_clc and self._cursor_word(use_clc)):
            return sMailbox[MB_NEXT_ITEM, 1 - mailbox_buf]
        return self._next_cursor_bits(sMailbox, cursor, mailbox_buf, slot, flush, use_clc)

    def _next_cursor_bits(self, sMailbox, cursor, mailbox_buf, slot, flush, use_clc):
        """_next_cursor's arithmetic form: the claimed item from word 5 shifted in, the phase bits toggled."""
        bits = Int32(4) | sel(slot >= self.live_min, sel(flush, 3, 1, Int32), 0, Int32)
        if use_clc:
            return ((sMailbox[MB_NEXT_ITEM, 1 - mailbox_buf] << 3) | (cursor & 7)) ^ bits
        return (cursor + self.resident_slots * 8) ^ bits

    def _cursor_word(self, use_clc):
        """Trace time: cursor word (CLC loops only; the cursor_word_knob, else float8_e4m3fn's fp8_cursor_word with the
        kernel's per-T default, 16-bit off). W0 lane 0 replaces the claimed item in mailbox word 5 by the whole next
        cursor (item << 3 | phase bits) right after its claim / publish (_publish_cursor), so the other roles' next
        cursor is one LDS after the per-item retire (the full-CTA sync orders W0's store before their read)."""
        if self.cursor_word_knob is not None:
            return bool(self.cursor_word_knob and use_clc)
        return bool(self.state_fp8 and self.fp8_cursor_word and use_clc and self._fp8_cursor_word_default())

    def _fp8_cursor_word_default(self):
        """Trace time: the float8_e4m3fn per-T cursor-word rule (the kernels override it)."""
        return True

    def _publish_cursor(self, sMailbox, cursor, mailbox_buf, slot, flush, use_clc):
        """W0 lane 0 (cursor word): word 5 of the next buffer <- the whole next cursor (its own earlier word-5 store,
        the claimed item, read back by the same thread)."""
        if cutlass.const_expr(self._cursor_word(use_clc)):
            sMailbox[MB_NEXT_ITEM, 1 - mailbox_buf] = self._next_cursor_bits(sMailbox, cursor, mailbox_buf, slot, flush,
                                                                             use_clc)

    def _loop_end(self, use_clc):
        """Trace time: the item loops' cursor bound, a constant, not the run-time item count. CLC: ITEM_END * 8 (a
        failed claim's sentinel). One item per CTA: resident slots * 8 (the plan's clc is off only when items <= resident
        slots; the next cursor, item + resident slots, is past it: the form of the per-B builds' item + items, which
        keeps the loop; a bound the compiler sees the loop exit at drops the loop and the T8 schedule spills)."""
        return ITEM_END * 8 if use_clc else self.resident_slots * 8

    def _clc_enabled(self):
        """Trace time: CLC claiming is compiled in unless every item has its own resident CTA slot (the batch plan's
        clc: items <= resident slots means nothing is ever pending, so every claim would fail; the cutoff assumes the
        launch has every SM to itself)."""
        return bool(self.batch_plan["clc"])

    def _row(self, name, tensor, index):
        """ops.wide_index of batch tensor `name` (the batch plan's wide_rows)."""
        return wide_index(tensor, index, name in self.batch_plan["wide_rows"])

    @cute.jit
    def _state_tma(self, state, operation):
        """The checkpoint TMA atom (load or store, by `operation`): one 64 x 64 box per key half between the
        checkpoint and SS."""
        layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
            cute.make_layout((1, 1, 64, (64, 1), 1),
                             stride=(0, 0, 64, (1, 4096), 4096)))
        return cpasync.make_tiled_tma_atom(operation,
            cute.logical_divide(state, (None, None, None, 64)), layout,
            cta_tiler=(1, 1, 64, 64))

    @cute.jit
    def _state_tma_fp8(self, state):
        """float8_e4m3fn: the checkpoint code TMA load atom (state: the uint8 view [pool, H, 64, 128]): one 64-row x
        128-B box, SW128, into SS bytes 0..8191 (row r at 128 r, 16-B chunk c at c ^ (r % 8): SS's byte swizzle)."""
        layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
            cute.make_layout((1, 1, 64, 128), stride=(0, 0, 128, 1)))
        return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), state, layout, cta_tiler=(1, 1, 64, 128))

    @cute.jit
    def _state_scale_tma(self, state_scale):
        """float8_e4m3fn: the scale-row TMA load atom (state_scale FP32 [pool, H, 64]): one 256-B row into
        sStateScale."""
        return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), state_scale,
                                           cute.make_layout((1, 1, 64), stride=(0, 0, 1)), cta_tiler=(1, 1, 64))

    @cute.jit
    def _drain_rows(self, tiled_mma, tmem_base, tmem_col, math_tidx, n: cutlass.Constexpr):
        """_drain, also returning the values' (row, col) coordinates (float8_e4m3fn: the R drain's row scales)."""
        tCtAcc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((64, n)))
        pointer = cute.make_ptr(Float32, tmem_base + tmem_col, cute.AddressSpace.tmem,
                                assumed_align=16)
        tCtAcc = cute.make_tensor(pointer, tCtAcc_fake.layout)
        tCtAcc_epi = cute.zipped_divide(tCtAcc, ((64, n),))
        t2r_atom = cute.make_copy_atom(tcgen05.Ld16x256bOp(
            tcgen05.Repetition.x4 if n == 32 else tcgen05.Repetition.x2), Float32)
        tiled_copy_t2r = tcgen05.make_tmem_copy(t2r_atom, tCtAcc_epi[None, 0])
        tTR_tAcc = tiled_copy_t2r.get_slice(math_tidx).partition_S(tCtAcc_epi)
        tCcAcc = tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((64, n)))
        tTR_cAcc = tiled_copy_t2r.get_slice(math_tidx).partition_D(
            cute.zipped_divide(tCcAcc, ((64, n),)))[None, None, 0]
        tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, Float32)
        cute.copy(tiled_copy_t2r, tTR_tAcc[None, None, 0], tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        return tTR_rAcc, tTR_cAcc

    def _fp8_stash_copy(self, tiled_mma, tmem_base, math_tidx, op):
        """float8_e4m3fn flush: the TMEM side and copy of a tcgen05 32x32b access (op: St32x32bOp / Ld32x32bOp; two
        .x16 ops per 32 values: smaller register blocks than one .x32, which fragmented the register file into spills)
        to this math thread's own lane, cols 0..31: math thread t = TMEM lane t (warp w accesses lanes 32 (w % 4) ..,
        and t // 32 = w % 4; the same lane-offset form as _store_history_gram). tiled_mma: an M128 N32 accumulator
        layout (tiled_mma_hist_gram). Cols 0..31 are free on flush items between gram_done (TMEM A's last reader) and
        R, which writes them only after store_ready[0]."""
        fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((128, 32)))
        warp_lanes = (math_tidx // 32) * 32
        tmem = cute.make_tensor(cute.make_ptr(Float32, tmem_base + (warp_lanes << 16), cute.AddressSpace.tmem,
                                              assumed_align=16), fake.layout)
        tmem_epi = cute.zipped_divide(tmem, ((128, 32),))
        copy = tcgen05.make_tmem_copy(cute.make_copy_atom(op(tcgen05.Repetition.x16), Float32), tmem_epi[None, 0])
        # The register side's shape comes from the identity tensor's partition (a register tensor shaped like the
        # TMEM partition crashes the DSL compiler).
        coords = cute.zipped_divide(tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((128, 32))),
                                    ((128, 32),))
        return copy, copy.get_slice(math_tidx % 32), tmem_epi, coords

    @cute.jit
    def _fp8_stash_store(self, tiled_mma, tmem_base, math_tidx, values):
        """tcgen05.st 32x32b of 32 FP32 values to this thread's TMEM lane, cols 0..31 (_fp8_stash_copy)."""
        copy, thr, tmem_epi, coords = self._fp8_stash_copy(tiled_mma, tmem_base, math_tidx, tcgen05.St32x32bOp)
        part = thr.partition_D(tmem_epi)[None, None, 0]
        regs = cute.make_rmem_tensor(thr.partition_S(coords)[None, None, 0].shape, Float32)
        for i in cutlass.range_constexpr(32):
            regs[i] = values[i]
        cute.copy(copy, regs, part)

    @cute.jit
    def _fp8_stash_load(self, tiled_mma, tmem_base, math_tidx):
        """tcgen05.ld 32x32b of the 32 FP32 values _fp8_stash_store wrote (then wait::ld); returns the register
        tensor."""
        copy, thr, tmem_epi, coords = self._fp8_stash_copy(tiled_mma, tmem_base, math_tidx, tcgen05.Ld32x32bOp)
        part = thr.partition_S(tmem_epi)[None, None, 0]
        regs = cute.make_rmem_tensor(thr.partition_D(coords)[None, None, 0].shape, Float32)
        cute.copy(copy, part, regs)
        cute.arch.fence_view_async_tmem_load()
        return regs

    @cute.jit
    def _drain(self, tiled_mma, tmem_base, tmem_col, math_tidx, n: cutlass.Constexpr):
        """tcgen05.ld of a 64 x n FP32 accumulator at TMEM col tmem_col into this math thread's registers."""
        tTR_rAcc, _ = self._drain_rows(tiled_mma, tmem_base, tmem_col, math_tidx, n)
        return tTR_rAcc

    @cute.jit
    def _drain_fold_contig(self, tiled_mma, tmem_base, math_tidx):
        """tcgen05.ld of the 64 x 64 fold result (TMEM cols 64..127): one row and 32 adjacent keys per math thread.
        Returns the values and their (row, key) coordinates."""
        tCtAcc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((64, 64)))
        tCtAcc = cute.make_tensor(cute.make_ptr(Float32, tmem_base + 64,
            cute.AddressSpace.tmem, assumed_align=16), tCtAcc_fake.layout)
        tCtAcc_epi = cute.zipped_divide(tCtAcc, ((64, 64),))
        t2r_atom = cute.make_copy_atom(tcgen05.Ld16x32bx2Op(
            tcgen05.Repetition.x32), Float32)
        tiled_copy_t2r = tcgen05.make_tmem_copy(t2r_atom, tCtAcc_epi[None, 0])
        thr_copy_t2r = tiled_copy_t2r.get_slice(math_tidx)
        tTR_tAcc = thr_copy_t2r.partition_S(tCtAcc_epi)[None, None, 0]
        tCcAcc = tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((64, 64)))
        tTR_cAcc = thr_copy_t2r.partition_D(cute.zipped_divide(tCcAcc, ((64, 64),)))[None, None, 0]
        tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, Float32)
        cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        return tTR_rAcc, tTR_cAcc

    @cute.jit
    def _write_fold_contig(self, folded, tTR_cAcc, sState_words, half, decay, noise):
        # Each thread owns one row and 32 adjacent keys (k0 + 0..31, k0 % 32 == 0); every 8-value segment is one aligned
        # 16-B SMEM transaction. Value: fma(decay, old, folded) as one packed FP32 FMA per word. Addresses: the thread's
        # four 16-B segments differ only in byte-address bits 4..5, which SS's byte swizzle Sw<3,4,3> (source bits 7..9)
        # leaves unchanged, so swz(a + 16 s) == swz(a) ^ 16 s; half 1 is +0x2000 (bit 13, also unswizzled), an address
        # immediate. segment0 is the swizzled address of segment 0 (toint() of a swizzled pointer is pre-swizzle, so the
        # swizzle is applied explicitly). The packed words overwrite the loaded quad, so the 128-bit shared store stores
        # the 128-bit shared load's registers.
        row, key_start = tTR_cAcc[0]
        tile0 = cute.local_tile(sState_words[row, (None, 0)], (4,), (key_start // 8,))
        byte_swizzle = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(1 << 18))
        segment0 = Int32(byte_swizzle(tile0.iterator.toint()))
        wide = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(),
                                  Uint32, num_bits_per_copy=128)
        for segment in cutlass.range_constexpr(4):
            tile = cute.make_tensor(cute.make_ptr(Uint32,
                (segment0 ^ Int32(16 * segment)) + Int32(0x2000 * half),
                cute.AddressSpace.smem, assumed_align=16), cute.make_layout(4))
            old_words = cute.make_rmem_tensor((4,), Uint32)
            cute.copy(wide, tile, old_words)
            old = cute.recast_tensor(old_words, Float16)
            for word in cutlass.range_constexpr(4):
                lo, hi = cute.arch.fma_packed_f32x2((decay, decay),
                    (Float32(old[2 * word]), Float32(old[2 * word + 1])),
                    (folded[8 * segment + 2 * word], folded[8 * segment + 2 * word + 1]))
                if cutlass.const_expr(self.stochastic_rounding):
                    old_words[word] = pack_f16x2_rs(lo, hi, noise)
                else:
                    old_words[word] = U.pack_f16x2(lo, hi)
            cute.copy(wide, old_words, tile)

    @cute.jit
    def _state_segment0(self, sState_words, row, key_start):
        """Swizzled SMEM byte address of SS row `row`, keys key_start .. + 7 of half 0 (key_start % 32 == 0); the
        segments of keys + 8 s are this ^ 16 s, half 1 is + 0x2000 (as in _write_fold_contig)."""
        tile0 = cute.local_tile(sState_words[row, (None, 0)], (4,), (key_start // 8,))
        byte_swizzle = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(1 << 18))
        return Int32(byte_swizzle(tile0.iterator.toint()))

    @cute.jit
    def _state_address(self, ctx, slot, head_idx, row, key):
        """state_narrowed: global byte address of checkpoint element [slot, head, row, key] (64-bit). The slot stride is
        the state view's (static layout: any 16-B multiple, host.is_slot_dense); a dense state keeps the dense index
        math."""
        state = ctx["state"]
        stride0, (_, heads, rows, keys) = state.layout.stride[0], state.layout.shape
        if cutlass.const_expr(isinstance(stride0, int) and stride0 == heads * rows * keys):
            index = ((Int64(slot) * Int64(ctx["num_heads"]) + Int64(head_idx)) * Int64(64) + Int64(row)) \
                * Int64(128) + Int64(key)
        else:
            index = Int64(slot) * Int64(stride0) + ((Int64(head_idx) * Int64(64) + Int64(row)) * Int64(128)
                                                    + Int64(key))
        return state.iterator.toint() + index * Int64(4 if self.state_dtype == "float32" else 1 if self.state_fp8 else 2)

    @cute.jit
    def _state_scale_address(self, ctx, slot, head_idx, row):
        """float8_e4m3fn: global byte address of state_scale[slot, head, row] (FP32; slot stride as _state_address)."""
        scale = ctx["state_scale"]
        stride0, (_, heads, rows) = scale.layout.stride[0], scale.layout.shape
        if cutlass.const_expr(isinstance(stride0, int) and stride0 == heads * rows):
            index = (Int64(slot) * Int64(ctx["num_heads"]) + Int64(head_idx)) * Int64(64) + Int64(row)
        else:
            index = Int64(slot) * Int64(stride0) + (Int64(head_idx) * Int64(64) + Int64(row))
        return scale.iterator.toint() + index * Int64(4)

    @cute.jit
    def _stage_state_operand(self, ctx, flush, slot, head_idx, math_tidx, phase):
        """state_narrowed, math warps, every item: on a non-flush item SS <- R's FP16 operand copy of the stored
        checkpoint (bfloat16: in place from W0's TMA, exact; float32: from global by 128-bit global loads, RN), thread
        t owning row t / 2, keys 32 (t % 2) .. + 31 of each half; then state_ready (every item, so its phase is the
        item parity; W1 waits every phase). SS's previous reader (R) completed before the previous item's h_done; W0's
        next TMA into SS follows this item's retire (and the writers' fence.proxy.async). (float8_e4m3fn compiles none
        of this: R reads the code tile itself.)"""
        if not flush:
            row = math_tidx // 2
            key_start = (math_tidx % 2) * 32
            segment0 = self._state_segment0(ctx["sState_words"], row, key_start)
            for half in cutlass.range_constexpr(2):
                # The half's 32 values first (one memory latency), then the four 16-B SS segments.
                if cutlass.const_expr(self.state_dtype == "bfloat16"):
                    cute.arch.mbarrier_wait(ctx["state_full"][half], phase)
                    stored = [w for segment in range(4)
                              for w in sload((segment0 ^ Int32(16 * segment)) + Int32(0x2000 * half), 4)]
                    words = [U.pack_f16x2(bf16x2_lo_f32(w), bf16x2_hi_f32(w)) for w in stored]
                else:
                    stored = _gload_f32(self._state_address(ctx, slot, head_idx, row, half * 64 + key_start), 32)
                    words = [U.pack_f16x2(stored[2 * w], stored[2 * w + 1]) for w in range(16)]
                for segment in cutlass.range_constexpr(4):
                    sstore((segment0 ^ Int32(16 * segment)) + Int32(0x2000 * half), words[4 * segment:4 * segment + 4])
            cute.arch.fence_view_async_shared()
        cute.arch.mbarrier_arrive(ctx["state_ready"])

    def _ss_code_addr(self, ctx, row, key_start):
        """(base, v) such that SS code-tile byte (row, 64 half + key_start + 16 chunk) under Sw<3,4,3> is
        base | (v ^ (64 half + 16 chunk)): base = sState + 128 row (128-aligned: sState is 1024-aligned), v = key_start
        ^ 16 (row % 8) (key_start in {0, 32}: its bit 5 never overlaps 64 half + 16 chunk). One LOP3 per address
        instead of the generic swizzle's shift / mask / xor / add."""
        base = Int32(ctx["sState"].iterator.toint()) + row * 128
        v = Int32(key_start) ^ ((row << 4) & Int32(0x70))
        return base, v

    @cute.jit
    def _fp8_codes(self, ctx, row, key_start, halves=(0, 1)):
        """float8_e4m3fn: the 16 code words of SS's code tile (bytes 0..8191: row r at 128 r, 16-key chunk c at
        16 (c ^ r % 8)) for row `row`, keys key_start .. + 31 of half 0 (words 0..7) and of half 1 (words 8..15)
        (key_start % 32 == 0): four LDS.128. Word w of a half holds keys key_start + 4 (w % 8) .. + 3, byte j = key
        + j. halves: the halves to load (their words in this order)."""
        words = []
        if cutlass.const_expr(self.FP8_SS_ADDR_LOP3):
            base, v = self._ss_code_addr(ctx, row, key_start)
            for half in halves:
                for chunk in cutlass.range_constexpr(2):
                    words += sload(base | (v ^ Int32(64 * half + 16 * chunk)), 4)
            return words
        byte_swizzle = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(1 << 18))
        base = Int32(ctx["sState"].iterator.toint()) + row * 128
        for half in halves:
            for chunk in cutlass.range_constexpr(2):
                raw = base + (64 * half + key_start + 16 * chunk)
                words += sload(Int32(byte_swizzle(raw)), 4)
        return words

    @cute.jit
    def _write_fold_narrowed(self, ctx, folded, tTR_cAcc, half, decay, noise, slot, head_idx):
        """state_narrowed fold drain (the thread's row and 32 keys of `half`, as _write_fold_contig): new = fma(decay,
        old, folded) in FP32 from the stored old values (bfloat16: SS, W0's TMA; float32: global), stored to global in
        the state's dtype (bfloat16: RN, or SR with `noise`; float32: as is; returned as (address, values) for
        _store_fold_narrowed) and R's FP16 operand into SS (bfloat16: the stored value, exact; float32: RN)."""
        row, key_start = tTR_cAcc[0]
        segment0 = self._state_segment0(ctx["sState_words"], row, key_start)
        address = self._state_address(ctx, slot, head_idx, row, half * 64 + key_start)
        smem = [(segment0 ^ Int32(16 * segment)) + Int32(0x2000 * half) for segment in range(4)]
        # The 32 old values first (one memory latency), then the FMAs and the stores.
        if cutlass.const_expr(self.state_dtype == "bfloat16"):
            old = [f(w) for segment in range(4) for w in sload(smem[segment], 4)
                   for f in (bf16x2_lo_f32, bf16x2_hi_f32)]
        else:
            old = _gload_f32(address, 32)
        new = [Float32(0.0)] * 32
        for pair in cutlass.range_constexpr(16):
            new[2 * pair], new[2 * pair + 1] = cute.arch.fma_packed_f32x2((decay, decay),
                (old[2 * pair], old[2 * pair + 1]), (folded[2 * pair], folded[2 * pair + 1]))
        if cutlass.const_expr(self.state_dtype == "bfloat16"):
            if cutlass.const_expr(self.stochastic_rounding):
                stored = [pack_bf16x2_rs(new[2 * w], new[2 * w + 1], noise) for w in range(16)]
            else:
                stored = [pack_bf16x2(new[2 * w], new[2 * w + 1]) for w in range(16)]
            operand = [U.pack_f16x2(bf16x2_lo_f32(w), bf16x2_hi_f32(w)) for w in stored]
        else:
            operand = [U.pack_f16x2(new[2 * w], new[2 * w + 1]) for w in range(16)]
        for segment in cutlass.range_constexpr(4):
            sstore(smem[segment], operand[4 * segment:4 * segment + 4])
        return address, (stored if self.state_dtype == "bfloat16" else new)

    @cute.jit
    def _store_fold_narrowed(self, address, values):
        """The stored checkpoint values of _write_fold_narrowed to global, issued after the half's SS publish (its
        fence.proxy.async is a CTA-scope memory barrier that would otherwise wait for these stores)."""
        if cutlass.const_expr(self.state_dtype == "bfloat16"):
            for segment in cutlass.range_constexpr(4):
                gstore(address + Int64(16 * segment), values[4 * segment:4 * segment + 4])
        else:
            for segment in cutlass.range_constexpr(8):
                _gstore_f32(address + Int64(16 * segment), values[4 * segment:4 * segment + 4])

    @staticmethod
    def _max_abs_tree(values):
        """max |v| over `values` as a tree of three-input max.abs (FMNMX3; depth log3 n instead of a serial chain).
        max is exact and order-free: the same value as any serial order (max_num NaN handling). Result >= 0.
        A level-0 singleton (n % 3 == 1, or n == 1) takes max.abs too; later singletons are already >= 0 (n =
        32 has none)."""
        values = list(values)
        assert values, "_max_abs_tree: no values"
        level0 = True
        while level0 or len(values) > 1:
            groups = [values[i:i + 3] for i in range(0, len(values), 3)]
            values = [max_abs3(g[0], g[0], g[0]) if len(g) == 1 and level0 else g[0] if len(g) == 1
                      else max_abs3(g[0], g[1], g[-1]) for g in groups]
            level0 = False
        return values[0]

    @cute.jit
    def _fp8_fold_half(self, folded, codes, decay_scale):
        """float8_e4m3fn flush, one key half of the thread's row: new = fma(decay_scale, code, F) in FP32 (one FFMA2
        per code pair) with decay_scale = fl32(decay x s_old) formed once per row (no fl32(code x s_old) FMUL2 per
        pair; the product decay x s_old x code is rounded once before the add rather than as
        decay x fl32(code x s_old): the same error class, the FP8 standard's fold). Per code word (4 keys), so few
        values
        are live at once. Returns (new, max |new| over the half (>= 0; an FMNMX3 tree))."""
        new = [Float32(0.0)] * 32
        for word in cutlass.range_constexpr(8):
            for pair in cutlass.range_constexpr(2):
                k = 4 * word + 2 * pair
                operand = unpack_e4m3x2_f16x2(codes[word], pair)
                new[k], new[k + 1] = cute.arch.fma_packed_f32x2(
                    (decay_scale, decay_scale), (U.f16x2_lo_f32(operand), U.f16x2_hi_f32(operand)),
                    (folded[k], folded[k + 1]))
        return new, self._max_abs_tree(new)

    @cute.jit
    def _fp8_fold_half_mul(self, folded, codes, s_old, decay):
        """float8_e4m3fn flush (without fp8_sep_forms: the fused kernel's f7 form), one key half of the thread's row:
        new = fma(decay, old, F) in FP32 (FFMA2) with old = fl32(code x s_old) (FMUL2): the narrowed states' fold
        formula on the stored values. Per code word (4 keys), so few values are live at once. Returns (new, max |new|
        over the half (>= 0; an FMNMX3 tree))."""
        new = [Float32(0.0)] * 32
        for word in cutlass.range_constexpr(8):
            for pair in cutlass.range_constexpr(2):
                k = 4 * word + 2 * pair
                operand = unpack_e4m3x2_f16x2(codes[word], pair)
                o0, o1 = cute.arch.mul_packed_f32x2((U.f16x2_lo_f32(operand), U.f16x2_hi_f32(operand)), (s_old, s_old))
                new[k], new[k + 1] = cute.arch.fma_packed_f32x2((decay, decay), (o0, o1), (folded[k], folded[k + 1]))
        return new, self._max_abs_tree(new)

    def _fp8_code_word(self, y0, y1, y2, y3, noise):
        """One E4M3 code word of four scaled values: SR (cvt.rs.e4m3x4 with the shared word `noise`) with
        stochastic_rounding, else RN (two cvt.rn.e4m3x2)."""
        if self.stochastic_rounding:
            return pack_e4m3x4_rs(y0, y1, y2, y3, noise)
        return pack_e4m3x2_rn(y0, y1) | (pack_e4m3x2_rn(y2, y3) << Uint32(16))

    @cute.jit
    def _fp8_quant_half(self, values, r, noise, sum_y2):
        """float8_e4m3fn flush: y = values x r (FMUL2), the 8 code words of these 32 keys (SR: cvt.rs.e4m3x4 with the
        shared word `noise`; else RN), and sum_y2 (two FP32 lanes: even / odd keys) += y^2 (FFMA2), per code word."""
        words = []
        for word in cutlass.range_constexpr(8):
            k = 4 * word
            y0, y1 = cute.arch.mul_packed_f32x2((values[k], values[k + 1]), (r, r))
            y2, y3 = cute.arch.mul_packed_f32x2((values[k + 2], values[k + 3]), (r, r))
            sum_y2 = cute.arch.fma_packed_f32x2((y0, y1), (y0, y1), sum_y2)
            sum_y2 = cute.arch.fma_packed_f32x2((y2, y3), (y2, y3), sum_y2)
            words.append(self._fp8_code_word(y0, y1, y2, y3, noise))
        return words, sum_y2

    def _fp8_lsq(self):
        """The least-squares flush scale (fp8_scale_fit "lsq", with fp8_norm_correction)."""
        return self.fp8_norm_correction and self.fp8_scale_fit == "lsq"

    @cute.jit
    def _fp8_quant_half_lsq(self, values, r, noise, sum_yq, sum_q2):
        """`_fp8_quant_half` for fp8_scale_fit "lsq": the same y and code words, sum_yq (even / odd keys) += y q, and
        sum_q2 (word % 2, lo / hi: `_fp8_sum_q2`'s accumulators, values and order) += q^2, both by FFMA2 on the codes
        widened exactly to FP32 (cvt.f16x2.e4m3x2, cvt.f32.f16). Returns (words, sum_yq, sum_q2)."""
        words = []
        acc = list(sum_q2)
        for word in cutlass.range_constexpr(8):
            k = 4 * word
            y0, y1 = cute.arch.mul_packed_f32x2((values[k], values[k + 1]), (r, r))
            y2, y3 = cute.arch.mul_packed_f32x2((values[k + 2], values[k + 3]), (r, r))
            w = self._fp8_code_word(y0, y1, y2, y3, noise)
            words.append(w)
            for pair in cutlass.range_constexpr(2):
                h = unpack_e4m3x2_f16x2(w, pair)
                ya, yb = (y0, y1) if pair == 0 else (y2, y3)
                q0, q1 = f16x2_half_f32(h, 0), f16x2_half_f32(h, 1)
                sum_yq = cute.arch.fma_packed_f32x2((ya, yb), (q0, q1), sum_yq)
                acc[word % 2] = cute.arch.fma_packed_f32x2((q0, q1), (q0, q1), acc[word % 2])
        return words, sum_yq, acc

    @cute.jit
    def _fp8_sum_q2(self, words, sum_q2):
        """float8_e4m3fn flush, norm correction: sum_q2 (two FP32x2 accumulators: word % 2) += q^2 over the 32 codes of
        the 8 code words still in registers (exact cvt.f16x2.e4m3x2 expansion; no SS read-back)."""
        acc = list(sum_q2)
        for w in cutlass.range_constexpr(8):
            for pair in cutlass.range_constexpr(2):
                operand = unpack_e4m3x2_f16x2(words[w], pair)
                # fma.rn.f32.f16 on the FP16 halves (no f16 -> f32 widening); the same lanes and order
                # as the FFMA2 form (lo -> acc[w % 2][0], hi -> acc[w % 2][1]), so the same values.
                acc[w % 2] = (sq_acc_f16(operand, 0, acc[w % 2][0]), sq_acc_f16(operand, 1, acc[w % 2][1]))
        return acc

    @cute.jit
    def _fp8_publish_codes(self, ctx, row, key_start, codes, half: cutlass.Constexpr):
        """float8_e4m3fn flush: the thread's 8 new code words of `half` into SS's code tile (R's A operand), at the
        bytes _fp8_codes read them from: two STS.128. Each thread writes only the bytes it read itself."""
        if cutlass.const_expr(self.FP8_SS_ADDR_LOP3):
            base, v = self._ss_code_addr(ctx, row, key_start)
            for chunk in cutlass.range_constexpr(2):
                sstore(base | (v ^ Int32(64 * half + 16 * chunk)), codes[4 * chunk:4 * chunk + 4])
        else:
            byte_swizzle = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(1 << 18))
            base = Int32(ctx["sState"].iterator.toint()) + row * 128
            for chunk in cutlass.range_constexpr(2):
                sstore(Int32(byte_swizzle(base + (64 * half + key_start + 16 * chunk))), codes[4 * chunk:4 * chunk + 4])

    @cute.jit
    def _fold_contig_coords(self, tiled_mma, math_tidx):
        """`_drain_fold_contig`'s (row, key_start) of this math thread, without the TMEM load."""
        tCtAcc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((64, 64)))
        tCtAcc = cute.make_tensor(cute.make_ptr(Float32, 0, cute.AddressSpace.tmem, assumed_align=16),
                                  tCtAcc_fake.layout)
        tCtAcc_epi = cute.zipped_divide(tCtAcc, ((64, 64),))
        t2r_atom = cute.make_copy_atom(tcgen05.Ld16x32bx2Op(tcgen05.Repetition.x32), Float32)
        tiled_copy_t2r = tcgen05.make_tmem_copy(t2r_atom, tCtAcc_epi[None, 0])
        thr_copy_t2r = tiled_copy_t2r.get_slice(math_tidx)
        tCcAcc = tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((64, 64)))
        tTR_cAcc = thr_copy_t2r.partition_D(cute.zipped_divide(tCcAcc, ((64, 64),)))[None, None, 0]
        return tTR_cAcc[0]

    @cute.jit
    def _fp8_codes_dyn(self, ctx, row, key_start, half):
        """`_fp8_codes` of one key half given at run time (words 0..7 of that half)."""
        words = []
        if cutlass.const_expr(self.FP8_SS_ADDR_LOP3):
            base, v = self._ss_code_addr(ctx, row, key_start)
            v = v ^ (Int32(half) << 6)
            for chunk in cutlass.range_constexpr(2):
                words += sload(base | (v ^ Int32(16 * chunk)), 4)
            return words
        byte_swizzle = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(1 << 18))
        base = Int32(ctx["sState"].iterator.toint()) + row * 128 + 64 * half + key_start
        for chunk in cutlass.range_constexpr(2):
            words += sload(Int32(byte_swizzle(base + 16 * chunk)), 4)
        return words

    def _fp8_sumq2_in_loop(self):
        """both halves' sum q^2 inside the rolled requant loop body (FP8_SUMQ2_IN_LOOP, T >= MIN_T)."""
        if self.fp8_sumq2_in_loop_knob is not None:
            return bool(self.fp8_sumq2_in_loop_knob)
        return self.FP8_SUMQ2_IN_LOOP and self.tokens >= self.FP8_SUMQ2_IN_LOOP_MIN_T

    @cute.jit
    def _fp8_requant_halves_rolled(self, ctx, tiled_mma_stash, tmem_base, math_tidx, row, key_start, new1, r, noise):
        """float8_e4m3fn flush, fp8_requant_rolled (the fused kernel): `_fold_requant_fp8`'s two
        quantize + publish passes (half 1 from registers, then half 0 from the TMEM stash) as ONE rolled loop body
        (half the code: the fused kernel is instruction-fetch bound), the same operations in the same order: sum y^2
        over half 1 then half 0, half 1's sum q^2 before the store_ready arrives and half 0's after (returned codes).
        Returns (half 0's code words, sum_y2, sum_q2)."""
        values = [new1[i] for i in range(32)]
        words = [Uint32(0)] * 8
        y0, y1 = Float32(0.0), Float32(0.0)
        q00, q01, q10, q11 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        byte_swizzle = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(1 << 18))
        for it in cutlass.range(2, unroll=1):
            if cutlass.const_expr(self._fp8_lsq()):
                # lsq: (y0, y1) accumulate sum y q; both halves' sum q^2 here (no _fp8_sum_q2).
                quant = self._fp8_quant_half_lsq(values, r, noise, (y0, y1), [(q00, q01), (q10, q11)])
                q00, q01 = quant[2][0]
                q10, q11 = quant[2][1]
            else:
                quant = self._fp8_quant_half(values, r, noise, (y0, y1))
            y0, y1 = quant[1]
            words = [quant[0][w] for w in range(8)]
            # The half's codes into SS's code tile (_fp8_publish_codes with half = 1 - it).
            if cutlass.const_expr(self.FP8_SS_ADDR_LOP3):
                base, v = self._ss_code_addr(ctx, opaque(row), key_start)
                v = v ^ (Int32(1 - it) << 6)
                for chunk in cutlass.range_constexpr(2):
                    sstore(base | (v ^ Int32(16 * chunk)), words[4 * chunk:4 * chunk + 4])
            else:
                base = Int32(ctx["sState"].iterator.toint()) + opaque(row) * 128 + 64 * (1 - it) + key_start
                for chunk in cutlass.range_constexpr(2):
                    sstore(Int32(byte_swizzle(base + 16 * chunk)), words[4 * chunk:4 * chunk + 4])
            if cutlass.const_expr(self._fp8_lsq()):
                pass
            elif cutlass.const_expr(self.fp8_norm_correction and self._fp8_sumq2_in_loop()):
                q2 = self._fp8_sum_q2(words, [(q00, q01), (q10, q11)])
                q00, q01 = q2[0]
                q10, q11 = q2[1]
            elif cutlass.const_expr(self.fp8_norm_correction):
                if it == 0:
                    q2 = self._fp8_sum_q2(words, [(q00, q01), (q10, q11)])
                    q00, q01 = q2[0]
                    q10, q11 = q2[1]
            # Half 0 from the stash for the next pass (R writes the stash columns only after store_ready, after this
            # loop). Only after the first pass (the second pass's reload, tcgen05.ld + wait::ld right
            # before the store_ready arrive, would be dead).
            if it == 0:
                cute.arch.fence_view_async_tmem_store()
                stash = self._fp8_stash_load(tiled_mma_stash, tmem_base, math_tidx)
                values = [stash[i] for i in range(32)]
        return words, (y0, y1), [(q00, q01), (q10, q11)]

    @cute.jit
    def _fold_requant_fp8(self, ctx, tiled_mma_fold, tmem_base, math_tidx, slot, head_idx, decay, phase,
                          flush_phase):
        """float8_e4m3fn flush: the fold drain, the row-amax E4M3 requantization and the checkpoint scale (module
        docstring at STATE_DTYPES). Thread t owns row 16 (t // 32) + t % 16 and keys 32 ((t % 32) // 16) .. + 31 of
        each half (Ld16x32bx2; the row's partner is lane ^ 16). Half 0's values wait in TMEM cols 0..31 (this thread's
        lane) while half 1 drains; both halves' new codes go into SS's code tile (each thread's own bytes) and are
        published to R (store_ready[0], [1]) and to W0's checkpoint TMA store (store_ready[0] toward W0) after the
        row amax; the scale's norm correction and its global store follow the publish, off R's path."""
        sStateScale = ctx["sStateScale"]
        tiled_mma_stash = ctx["tiled_mma_hist_gram"]
        noise = Uint32(0)
        if cutlass.const_expr(self.stochastic_rounding):
            # All 32 seed bits (cvt.rs.e4m3x4 uses 16 per value).
            noise = Uint32(ctx["seed"][0])
        if cutlass.const_expr(self.fp8_requant_rolled):
            # the two key halves' wait / drain / fold as one rolled loop body (the same operations in the
            # same order per half; state_full is waited first, before half 0's fold_done: both precede the drain).
            cute.arch.mbarrier_wait(ctx["state_full"][0], phase)
            row, key_start = self._fold_contig_coords(tiled_mma_fold, math_tidx)
            row = opaque(Int32(row))
            s_old = sStateScale[row]
            decay_scale = Float32(0.0)
            if cutlass.const_expr(self.fp8_sep_forms):
                # FP8_FUSED_SEP_FORMS (probe): p2's 2^8-scaled drain and the FFMA2 fold (as the unrolled form below).
                decay_scale = (decay * s_old) * Float32(2.0 ** 8)
            fold_done0 = ctx["fold_done"][0].toint()
            fold_done1 = ctx["fold_done"][1].toint()
            new1 = [Float32(0.0)] * 32
            amax = Float32(0.0)
            for h in cutlass.range(2, unroll=1):
                fold_done = cute.make_ptr(Int64, sel(h == 0, fold_done0, fold_done1, Int32), cute.AddressSpace.smem)
                cute.arch.mbarrier_wait(fold_done, flush_phase)
                U.fence_after_sync()
                folded, _ = self._drain_fold_contig(tiled_mma_fold, tmem_base, math_tidx)
                if h == 0:
                    U.fence_before_sync()
                    if cutlass.const_expr(self.math_flush_issue):
                        # math_flush_issue: every math thread's F0 drain is done (wait::ld + fence above): warp 2 issues F1 itself.
                        cute.arch.mbarrier_arrive(ctx["fold_free"][0])
                        if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == 2:
                            cute.arch.mbarrier_wait(ctx["fold_free"][0], flush_phase)
                            U.fence_after_sync()
                            self._math_issue_fold1(ctx, tmem_base)
                    elif cutlass.const_expr(self.small_batch):
                        cute.arch.mbarrier_arrive(ctx["fold_free"][0])
                    else:
                        named_barrier_arrive(NBAR_FOLD0_FREE, 160)
                codes = self._fp8_codes_dyn(ctx, row, key_start, h)
                if cutlass.const_expr(self.fp8_sep_forms):
                    new_h, amax_h = self._fp8_fold_half(folded, codes, decay_scale)
                else:
                    new_h, amax_h = self._fp8_fold_half_mul(folded, codes, s_old, decay)
                amax = sel(h == 0, amax_h, cute.arch.fmax(amax, amax_h), Float32)
                if h == 0:
                    # Half 0 waits in TMEM (cols 0..31, this lane) while half 1 drains.
                    self._fp8_stash_store(tiled_mma_stash, tmem_base, math_tidx, new_h)
                new1 = [new_h[i] for i in range(32)]
        else:
            assert self.fp8_sep_forms, "the unrolled flush requant is the separate GDP's (s8 forms)"
            cute.arch.mbarrier_wait(ctx["fold_done"][0], flush_phase)
            cute.arch.mbarrier_wait(ctx["state_full"][0], phase)
            U.fence_after_sync()
            folded, tTR_cAcc = self._drain_fold_contig(tiled_mma_fold, tmem_base, math_tidx)
            U.fence_before_sync()
            # Only F1 waits for the F0 drain (fold_free[0]).
            if cutlass.const_expr(self.small_batch):
                cute.arch.mbarrier_arrive(ctx["fold_free"][0])
            else:
                # fold_free[0]: named barrier 13 (math arrives, 160 threads). racecheck: no hazard on this edge (RACECHECK
                # NOTE above NBAR_RETIRE).
                named_barrier_arrive(NBAR_FOLD0_FREE, 160)
            row, key_start = tTR_cAcc[0]
            # Opaque: LLVM would otherwise share row-derived address math with the epilogue and keep it live (a spill).
            row = opaque(Int32(row))
            # The old scale and half 0's old codes (half 1's after F1's drain, fewer live registers); every SS write
            # follows both.
            codes = self._fp8_codes(ctx, row, key_start, (0,))
            # the fold's Kt is the plain code (no x 2^-8, _expand_old_k_fp8), so the fold result is 2^8 F
            # and the drain works in 2^8-scaled coordinates: x' = fma(fl(decay s_old) 2^8, code, 2^8 F) = 2^8 x exactly,
            # the amax floor x 2^8, rate(den') = rate(den) 2^-8 and 1 / r = (den' / 448) 2^-8 (power-of-two scalings:
            # every rounding commutes, so y = x' rate(den') = x r and the codes and the scale are those of the unscaled
            # form). Finite only while every folded value of the row has |x| < 2^120 - 2^95 (per element: 2^8 x rounds
            # below FLT_MAX; not a row norm) and fl32(decay s_old) < 2^120 (op.py documents it).
            decay_scale = (decay * sStateScale[row]) * Float32(2.0 ** 8)
            new0, amax0 = self._fp8_fold_half(folded, codes, decay_scale)
            # Half 0 waits in TMEM (cols 0..31, this lane) while half 1 drains.
            self._fp8_stash_store(tiled_mma_stash, tmem_base, math_tidx, new0)
            cute.arch.mbarrier_wait(ctx["fold_done"][1], flush_phase)
            U.fence_after_sync()
            folded1, _ = self._drain_fold_contig(tiled_mma_fold, tmem_base, math_tidx)
            codes = self._fp8_codes(ctx, row, key_start, (1,))
            new1, amax1 = self._fp8_fold_half(folded1, codes, decay_scale)
            # The dv row's amax over both halves (partner lane ^ 16 holds the row's other 32 keys of each half).
            amax = cute.arch.fmax(amax0, amax1)
        amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, 16))
        den = cute.arch.fmax(amax, Float32(E4M3_AMAX_FLOOR * (2.0 ** 8 if self.fp8_sep_forms else 1.0)))
        if cutlass.const_expr(self.fp8_sep_forms and self.FP8_FLUSH_RANGE_GUARD):
            # range guard (FP8_FLUSH_RANGE_GUARD): the 2^8-scaled drain's x' = 2^8 x (one element) overflows
            # to +-inf once |x| >= 2^120 - 2^95. den' <= FLT_MAX keeps r = 448 / den' a normal and 1 / r finite, so such a
            # row's codes saturate (satfinite: +-inf -> +-448) instead of turning NaN; the scale below drops the norm
            # correction there. Finite rows: den' is unchanged (bit-identical).
            den = cute.arch.fmin(den, Float32(FLT32_MAX))
        # r = 448 / den as (448 / 4) / (den / 4): the same correctly rounded quotient (den / 4 >= 1.75 x 2^-111 is an
        # exact normal), but div_rn's operand stays below 2^126 for every finite den (448 / den directly flushes 1/den
        # to 0 for den >= 2^126 and zeroes the row).
        if cutlass.const_expr(self.smem_conv):
            r = self._fp8_rate(den)
        else:
            # the separate GDP keeps r the correctly rounded quotient even with fp8_relaxed_scalars (the
            # rcp.approx form here spills 19 LDL / 5 STL at T8 and 4 / 4 at T1..T5; 1 / r and the norm correction take
            # the relaxed forms).
            r = div_rn(Float32(E4M3_MAX * 0.25), den * Float32(0.25))
        # 1/r = den / 448 (the row scale without the norm correction; x 2^-8 with fp8_sep_forms: den is 2^8-scaled,
        # p2). The rolled (fused) form takes it after the store_ready arrives, off R's path.
        inv_r = Float32(0.0)
        if cutlass.const_expr(not self.fp8_requant_rolled):
            inv_r = self._fp8_flush_inv_r(den)
        sum_y2 = (Float32(0.0), Float32(0.0))
        sum_q2 = [(Float32(0.0), Float32(0.0))] * 2
        if cutlass.const_expr(self.fp8_requant_rolled):
            words0, sum_y2, sum_q2 = self._fp8_requant_halves_rolled(ctx, tiled_mma_stash, tmem_base, math_tidx, row,
                                                                     key_start, new1, r, noise)
            codes = (words0, sum_y2)
        else:
            # Addresses are rebuilt at each use from a fresh opaque row (no long-lived 64-bit address registers).
            if cutlass.const_expr(self._fp8_lsq()):
                # lsq: sum_y2 holds sum y q; sum q^2 accumulates in the quantize pass (no _fp8_sum_q2).
                codes = self._fp8_quant_half_lsq(new1, r, noise, sum_y2, sum_q2)
                sum_q2 = codes[2]
            else:
                codes = self._fp8_quant_half(new1, r, noise, sum_y2)
            sum_y2 = codes[1]
            # Half 1 at once: its codes into SS's code tile (R and W0's checkpoint TMA store read them only after
            # store_ready), so its code words are dead before half 0 reloads. The norm correction's sum q^2 from the
            # code words in registers.
            self._fp8_publish_codes(ctx, opaque(row), key_start, codes[0], 1)
            if cutlass.const_expr(self.fp8_norm_correction and not self._fp8_lsq()):
                sum_q2 = self._fp8_sum_q2(codes[0], sum_q2)
            cute.arch.fence_view_async_tmem_store()
            new0 = self._fp8_stash_load(tiled_mma_stash, tmem_base, math_tidx)
            if cutlass.const_expr(self._fp8_lsq()):
                codes = self._fp8_quant_half_lsq(new0, r, noise, sum_y2, sum_q2)
                sum_q2 = codes[2]
            else:
                codes = self._fp8_quant_half(new0, r, noise, sum_y2)
            sum_y2 = codes[1]
            # Half 0's codes over the old ones (this thread's own bytes: read above, no other reader or writer).
            self._fp8_publish_codes(ctx, opaque(row), key_start, codes[0], 0)
        cute.arch.fence_view_async_shared()
        # The stash reload (TMEM cols 0..31) before R's writes there.
        U.fence_before_sync()
        if cutlass.const_expr(self.math_flush_issue):
            # math_flush_issue: both halves' codes are in SS (fenced above): warp 2 issues R once every math thread arrived.
            cute.arch.mbarrier_arrive(ctx["store_ready"][0])
        else:
            for half in cutlass.range_constexpr(2):
                if cutlass.const_expr(self.small_batch):
                    cute.arch.mbarrier_arrive(ctx["store_ready"][half])
                else:
                    # store_ready[half] toward W1: named barrier 14 + half (math arrives, 160 threads). racecheck: no
                    # hazard on this edge (RACECHECK NOTE above NBAR_RETIRE).
                    named_barrier_arrive(NBAR_STORE_READY_W1 + half, 160)
        if cutlass.const_expr(not self.small_batch):
            # store_ready[0] toward W0 (named barrier 7, math arrives, W0 syncs; 160 threads): W0's
            # checkpoint TMA store of the code tile (_store_state), as the FP16 path; no code STG here.
            named_barrier_arrive(NBAR_STORE_READY_W0, 160)
        if cutlass.const_expr(self.math_flush_issue):
            if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == 2:
                cute.arch.mbarrier_wait(ctx["store_ready"][0], flush_phase)
                U.fence_after_sync()
                self._math_issue_r(ctx, tmem_base)
        if cutlass.const_expr(self.fp8_requant_rolled):
            inv_r = self._fp8_flush_inv_r(den)
        # The row scale: 1/r times the row-L2 correction sqrt(sum y^2 / sum q^2) (normalized coordinates; 1/r when
        # every code of the row is 0). The q values are the thread's own code words, expanded exactly
        # (cvt.f16x2.e4m3x2) while still in registers.
        scale = inv_r
        if cutlass.const_expr(self.fp8_norm_correction):
            if cutlass.const_expr(not (self.fp8_requant_rolled and self._fp8_sumq2_in_loop())
                                  and not self._fp8_lsq()):
                sum_q2 = self._fp8_sum_q2(codes[0], sum_q2)
            # (lsq: y2 is sum y q.)
            y2 = sum_y2[0] + sum_y2[1]
            q2 = (sum_q2[0][0] + sum_q2[0][1]) + (sum_q2[1][0] + sum_q2[1][1])
            y2 = y2 + cute.arch.shuffle_sync_bfly(y2, 16)
            q2 = q2 + cute.arch.shuffle_sync_bfly(q2, 16)
            if cutlass.const_expr(self._fp8_lsq() and self.fp8_relaxed_scalars):
                corrected = inv_r * (y2 * rcp_approx(q2))
            elif cutlass.const_expr(self._fp8_lsq()):
                corrected = inv_r * div_rn(y2, q2)
            elif cutlass.const_expr(self.fp8_relaxed_scalars):
                corrected = inv_r * sqrt_approx(y2 * rcp_approx(q2))
            else:
                corrected = inv_r * sqrt_rn(div_rn(y2, q2))
            if cutlass.const_expr(self.fp8_sep_forms and self.FP8_FLUSH_RANGE_GUARD):
                # (range guard: a row with an infinite y has sum y^2 = inf: keep 1 / r, ~2^119 for den' = FLT_MAX)
                scale = sel((q2 > Float32(0.0)) & (y2 <= Float32(FLT32_MAX)), corrected, inv_r, Float32)
            else:
                scale = sel(q2 > Float32(0.0), corrected, inv_r, Float32)
        scale_out = gmem_scalar(Float32, self._state_scale_address(ctx, slot, head_idx, row), 4)
        if cutlass.const_expr(self.FP8_SCALE_NEW_ROW):
            # the new scale into sStateScaleNew (generic only: no proxy fence; sStateScale keeps the old
            # scales, so no partner-lane ordering either). Both partner lanes write the same value.
            ctx["sStateScaleNew"][row] = scale
            if key_start == 0:
                scale_out[0] = scale
        else:
            # The row's partner lane (key_start 32) read the old sStateScale[row] above: order that read before this
            # overwrite explicitly (the shuffles already do in practice; racecheck's warp-level check wants the sync).
            cute.arch.sync_warp()
            if key_start == 0:
                scale_out[0] = scale
                sStateScale[row] = scale
                # The next item's scale TMA (async proxy) overwrites sStateScale after the retire.
                cute.arch.fence_view_async_shared()
        # Orders the scale's STS before the R drain's reads (the warp's own rows, by the drains' layouts).
        cute.arch.sync_warp()

    @cute.jit
    def _store_history_gram(self, tiled_mma, tmem_base, lane, sHistGram, factor=None):
        """The non-flush history Gram (TMEM cols 96..) of this warp's 32 targets to SC as FP16 (H's B operand).
        factor (float8_e4m3fn: 2^-9): SC holds RN(G_code x factor), the E4M3 codes' Gram (|G_code| <= 448^2 x 128, so
        |SC| <= 50176); the K row scales ride on D (x 2^9, _gate_tables) and the target row scales on sTargetGate."""
        tCtAcc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((128, 32)))
        tmem_acc = tmem_base + 96
        if cutlass.const_expr(self.hist_gram_warp % 4 != 0):
            # This warp's TMEM subpartition (lane field = address bits 16..31).
            tmem_acc = tmem_acc + ((32 * (self.hist_gram_warp % 4)) << 16)
        tCtAcc = cute.make_tensor(cute.make_ptr(Float32, tmem_acc,
            cute.AddressSpace.tmem, assumed_align=16), tCtAcc_fake.layout)
        tCtAcc_epi = cute.zipped_divide(tCtAcc, ((128, 32),))
        t2r_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), Float32)
        tiled_copy_t2r = tcgen05.make_tmem_copy(t2r_atom, tCtAcc_epi[None, 0])
        thr_copy_t2r = tiled_copy_t2r.get_slice(lane)
        tTR_tAcc = thr_copy_t2r.partition_S(tCtAcc_epi)[None, None, 0]
        tCcAcc = tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((128, 32)))
        tCcAcc_epi = cute.zipped_divide(tCcAcc, ((128, 32),))
        tTR_cAcc = thr_copy_t2r.partition_D(tCcAcc_epi)[None, None, 0]
        tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, Float32)
        cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        target = tTR_cAcc[0][0]
        copy_f16x8 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float16,
                                   num_bits_per_copy=128)
        for group in cutlass.range_constexpr(4):
            words = cute.make_rmem_tensor((8,), Float16)
            # SX and the ring rows are normalized FP16, so the history Gram is stored as RN(G) with no norm scale.
            for pair in cutlass.range_constexpr(4):
                # The N24 history Gram's columns 24..31 (TMEM cols 120..127, never written) are stored as +0.
                if cutlass.const_expr(group < 3 and factor is not None):
                    lo, hi = cute.arch.mul_packed_f32x2(
                        (tTR_rAcc[8 * group + 2 * pair], tTR_rAcc[8 * group + 2 * pair + 1]),
                        (Float32(factor), Float32(factor)))
                    words[2 * pair] = Float16(lo)
                    words[2 * pair + 1] = Float16(hi)
                elif cutlass.const_expr(group < 3):
                    words[2 * pair] = Float16(tTR_rAcc[8 * group + 2 * pair])
                    words[2 * pair + 1] = Float16(tTR_rAcc[8 * group + 2 * pair + 1])
                else:
                    words[2 * pair] = Float16(0.0)
                    words[2 * pair + 1] = Float16(0.0)
            destination = cute.local_tile(sHistGram[target, None], (8,), (group,))
            destination = cute.make_tensor(destination.iterator.align(16), destination.layout)
            cute.copy(copy_f16x8, words, destination)

    @cute.jit
    def _cp_async16_zfill_ptr(self, destination_tensor, source_pointer, source_bytes):
        # A zero-filling 16-B cp.async (source_bytes 16 or 0) from a gmem pointer, so constant row offsets fold into
        # the async global-to-shared copy's address. Used for old K, and for V in _stage_v.
        source_tensor = cute.make_tensor(source_pointer, cute.make_layout(8))
        predicate = cute.make_rmem_tensor((8,), cutlass.Boolean)
        predicate.fill(source_bytes == 16)
        cute.copy(cute.make_copy_atom(cpasync.CopyG2SOp(
            cache_mode=LoadCacheMode.GLOBAL), Float16,
            num_bits_per_copy=128), source_tensor, destination_tensor,
            pred=predicate)

    @cute.jit
    def _cp_async16_ptr(self, destination, source):
        # 16-B cp.async from pointers, so block-constant offsets fold into the addresses.
        cute.copy(cute.make_copy_atom(cpasync.CopyG2SOp(
            cache_mode=LoadCacheMode.GLOBAL), Float16,
            num_bits_per_copy=128), cute.make_tensor(source, cute.make_layout(8)),
            cute.make_tensor(destination, cute.make_layout(8)))

    def _old_k_lanes(self, k_ring, sKt_rows, slot, head_idx, base, lane, rows):
        """This lane's old-K staging addresses: the (row, key) coordinates of its 16-B segments, its first ring row and
        two 64-bit source bases (unwrapped / wrapped once), and its four swizzled SKT destination bases."""
        producer = cute.make_tiled_copy_tv(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float16,
                                num_bits_per_copy=128),
            cute.make_layout((2, 16), stride=(16, 1)),
            cute.make_layout((1, 8), stride=(8, 1)))
        coordinates = producer.get_slice(lane).partition_S(
            cute.make_identity_tensor((rows, 128)))
        # The staged rows are FP16 K-ring rows (the history Gram's B and the fold's Kt). The byte swizzle rides on the
        # pointer; the tensor is partitioned once and each constexpr row pair selects its 16-B fragment.
        smem_rows = cute.make_tensor(cute.recast_ptr(sKt_rows.iterator,
            swizzle_=cute.make_swizzle(3, 4, 3)),
            cute.composition(sKt_rows.layout.outer,
                cute.make_layout((rows, 128), stride=(1, 64))))
        destinations = producer.get_slice(lane).partition_D(smem_rows)
        # The (slot, head) ring as flat rows (3 R, 128); history row r of token r // 3 lives at flat row 3 * base + r,
        # wrapped once (0 <= base < R, rows < 3R). Two per-lane 64-bit bases (unwrapped / wrapped), then a per-pair
        # select and a constant +512 B per row pair (an address immediate).
        ring_rows_k = cute.make_tensor(pool_get(k_ring, slot, head_idx, None, None, None).iterator,
            cute.make_layout((3 * self.ring_slots, 128), stride=(128, 1)))
        lane_row0, lane_key = coordinates[0, 0, 0]
        first_flat = 3 * base + lane_row0
        src_unwrapped = ring_rows_k.iterator.toint() + Int64(cute.crd2idx((first_flat, lane_key),
                                                                         ring_rows_k.layout)) * 2
        src_wrapped = src_unwrapped - Int64(3 * self.ring_slots * 128 * 2)
        # Row pair k's destination is off0 + 0x100 k (pre-swizzle bytes) with off0's bits 8..9 clear, so under SKT's
        # byte swizzle Sw<3,4,3> (source bits 7..9) it is swz(off0 + 0x100 (k % 4)) + 0x400 (k // 4): four swizzled
        # bases plus address immediates. dest0_raw is the pre-swizzle address (toint() of a swizzled pointer is
        # pre-swizzle).
        dest0 = destinations[None, 0, 0]
        dest0_raw = dest0.iterator.toint()
        swizzle = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(1 << 18))
        dest_bases = [Int32(swizzle(dest0_raw + Int32(0x100 * j))) for j in range(4)]
        return coordinates, lane_row0, first_flat, src_unwrapped, src_wrapped, dest0, dest_bases

    @cute.jit
    def _stage_old_k(self, k_ring, sKt_rows, slot, head_idx, base, hist_len, lane,
                     old_k_ready, rows: cutlass.Constexpr):
        """Stage the item's old K rows from the K ring into SKT by cp.async (zero-filled past 3 P rows), then arrive
        on old_k_ready. rows = 32 (non-flush): rows 0..23, the N24 history Gram's operand. rows = 64 (flush): rows
        0..47, the K = 48 fold's operand, leaving rows 48..63 for the flush V."""
        coordinates, lane_row0, first_flat, src_unwrapped, src_wrapped, dest0, dest_bases = self._old_k_lanes(
            k_ring, sKt_rows, slot, head_idx, base, lane, rows)
        # stage row limit (_stage_row_limit; CUTS_1228 A3): row = lane_row0 + 2 pair < 3 P as row_limit > 2 pair.
        row_limit = 3 * hist_len - lane_row0 if self._stage_row_limit_16() else None
        for chunk in cutlass.range_constexpr(rows // 32):
            # Non-flush stages 24 rows (pairs 0..11; the N24 history Gram never reads rows 24..31). Flush stages 16
            # pairs per chunk.
            for row_pair in cutlass.range_constexpr(12 if rows == 32 else 16):
                row, _ = coordinates[0, chunk * 16 + row_pair, 0]
                pair = chunk * 16 + row_pair
                copy_bytes = Int32(0)
                # Both rows of a constexpr pair share this zero-padding bound.
                if cutlass.const_expr(pair < (12 if rows == 32 else 24)):
                    if cutlass.const_expr(row_limit is not None):
                        copy_bytes = sel(row_limit > 2 * pair, 16, 0, Int32)
                    else:
                        copy_bytes = sel(row < 3 * hist_len, 16, 0, Int32)
                    # pointer-domain constant offset (+512 B per row pair) so it can fold into the async
                    # global-to-shared copy's address
                    source_ptr = cute.make_ptr(Float16,
                        self._history_source(first_flat, 3 * self.ring_slots - 2 * pair, src_unwrapped, src_wrapped),
                        cute.AddressSpace.gmem, assumed_align=16) + 2 * pair * 128
                    self._cp_async16_zfill_ptr(cute.make_tensor(cute.make_ptr(Float16,
                        dest_bases[pair % 4] + Int32(0x400 * (pair // 4)), cute.AddressSpace.smem, assumed_align=16),
                        dest0.layout), source_ptr, copy_bytes)
                # Flush pairs 24..31 (SKT rows 48..63 of both halves) are not staged: the K = 48 fold never reads
                # them, and flush V lands there.
            cute.arch.cp_async_commit_group()
        cute.arch.cp_async_mbarrier_arrive_noinc(old_k_ready)

    @cute.jit
    def _stage_old_k_fp8(self, ctx, slot, head_idx, base, hist_len, lane, flush):
        """float8_e4m3fn, W0: the item's old K as E4M3 code rows into SKT8 (row r at 128 r, 16-B chunk c at c ^ r % 8:
        K-major SW128, the history Gram's B), rows 0..23 (non-flush) or 0..47 (flush), by zero-filling 16-B cp.async
        (rows >= 3P are +0: zero codes, so zero Gram columns and Kt rows); old_k_ready takes the 32 lanes' noinc
        arrivals. Lane l copies chunk l % 8 of rows 4 p + l // 8. History row r of token r // 3 is flat ring row
        3 base + r (canonical: wrapped once past 3R)."""
        chunk = lane % 8
        lane_row = lane // 8
        first_flat, src_unwrapped, src_wrapped = self._code_ring_sources(ctx["k_ring"], slot, head_idx, base,
                                                                         lane_row, chunk, 128)
        skt = ctx["sKt"].iterator.toint()
        # Row 4 p + lane_row has swizzle phase (4 (p % 2) + lane_row): two per-lane destinations + 512 B per pass.
        dst = [skt + lane_row * 128 + 16 * (chunk ^ (lane_row + 4 * j)) for j in range(2)]
        row_limit = self._code_row_limit(hist_len, lane_row)
        for p in cutlass.range_constexpr(6):
            self._old_code_copy(dst[p % 2] + 512 * p, src_unwrapped, src_wrapped, first_flat, lane_row, p, 4,
                                hist_len, row_limit)
        if flush:
            for p in cutlass.range_constexpr(6, 12):
                self._old_code_copy(dst[p % 2] + 512 * p, src_unwrapped, src_wrapped, first_flat, lane_row, p, 4,
                                    hist_len, row_limit)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_mbarrier_arrive_noinc(ctx["old_k_ready"])

    def _code_ring_sources(self, ring, slot, head_idx, base, lane_row, chunk, row_bytes: int):
        """float8_e4m3fn old-K / old-U code staging (_stage_old_k_fp8 / _stage_old_u_fp8): the lane's first flat ring
        row 3 base + lane_row and its two 64-bit source bases of 16-B chunk `chunk` (unwrapped / wrapped once past 3R)
        in the (slot, head) ring of `row_bytes`-B code rows."""
        ring_rows = pool_get(ring, slot, head_idx, None, None, None)
        first_flat = 3 * base + lane_row
        src_unwrapped = ring_rows.iterator.toint() + Int64(first_flat) * row_bytes + Int64(16 * chunk)
        src_wrapped = src_unwrapped - Int64(3 * self.ring_slots * row_bytes)
        return first_flat, src_unwrapped, src_wrapped

    def _code_row_limit(self, hist_len, lane_row):
        """The FP8 code staging's per-lane row limit 3 P - lane_row (_stage_row_limit), or None."""
        row_limit = None
        if self._stage_row_limit():
            row_limit = 3 * hist_len - lane_row
        return row_limit

    @cute.jit
    def _old_code_copy(self, dst, src_unwrapped, src_wrapped, first_flat, lane_row, p: cutlass.Constexpr,
                       rows_per_pass: cutlass.Constexpr, hist_len, row_limit=None):
        """One 16-B zero-filling cp.async of _stage_old_k_fp8 (rows_per_pass 4) / _stage_old_u_fp8 (8): pass p, row
        rows_per_pass p + lane_row, +512 B of codes per pass. row_limit: 3 P - lane_row (STAGE_ROW_LIMIT_T), or
        None."""
        source = cute.make_ptr(Float16, self._history_source(first_flat, 3 * self.ring_slots - rows_per_pass * p,
                                                              src_unwrapped, src_wrapped) + Int64(512 * p),
                               cute.AddressSpace.gmem, assumed_align=16)
        if cutlass.const_expr(row_limit is not None):
            live = row_limit > rows_per_pass * p
        else:
            live = rows_per_pass * p + lane_row < 3 * hist_len
        self._cp_async16_zfill_ptr(cute.make_tensor(cute.make_ptr(Float16, dst, cute.AddressSpace.smem,
                                                                  assumed_align=16), cute.make_layout(8)),
                                   source, sel(live, 16, 0, Int32))

    def _gwait_literal(self):
        """Trace time: the 16-bit new Gram's spec-literal S2T / commit order (gwait_literal_knob; default off)."""
        return bool(self.gwait_literal_knob) and not self.state_fp8

    def _stage_row_limit_16(self):
        """Trace time: the row-limit form in the 16-bit staging (_stage_old_k(_unified) / _stage_old_u(_unified)): the
        stage_row_limit_knob only (None: off, at every state dtype; FP8 default builds unchanged)."""
        return bool(self.stage_row_limit_knob)

    def _stage_row_limit(self):
        """Trace time: the staging copies' per-lane row limit (stage_row_limit_knob; None: float8_e4m3fn at
        STAGE_ROW_LIMIT_T, 16-bit off), in the FP8 code staging (_stage_row_limit_16: the 16-bit staging)."""
        if self.stage_row_limit_knob is not None:
            return bool(self.stage_row_limit_knob)
        return self.state_fp8 and self.tokens in self.STAGE_ROW_LIMIT_T

    @cute.jit
    def _expand_old_k_fp8(self, ctx, math_tidx, phase, hist_len, threads: cutlass.Constexpr = 128):
        """float8_e4m3fn flush, math warps: the staged old-K code rows 0..47 (SKT8) expanded in place to the fold's FP16
        Kt (SKT's two 64-key halves, as the FP16 path stages them): Kt = code, exact in FP16 (no
        x 2^-8 HMUL2; the FP8 standard's declared K operand is code x 2^-8, so the fold result is 2^8 F and
        _fold_requant_fp8 works in 2^8-scaled coordinates); the flush history weights carry k_scale x 2^8
        (_gate_tables). threads = 128 (all math warps, math_tidx 0..127) or 96 (T 1..4: warps 3..5
        only, math_tidx 0..95; fp8_kexp_skip_w2). Thread t expands 16-B chunk c = t % 8 of rows
        threads / 8 x p + t // 8 (p < 48 / (threads / 8)): all 8 chunks of a row sit in one warp, and each row's half-0
        Kt overwrites only that row's own code bytes (half 1 is at +8192), so a warp reads a row's chunks before its
        sync_warp and writes after it. Short history: rows 32..47 hold only zero-filled codes when 3P <= 32
        (P <= 10); their Kt is +0, which key half 0 already is in place (a zero code byte pair is FP16 +0), so only key
        half 1 is written, with +0 (no load, unpack or scale): the same Kt bytes as the expansion. Then
        fence.proxy.async (the fold MMA reads SKT through the async proxy after d_ready)."""
        cute.arch.mbarrier_wait(ctx["old_k_ready"], phase)
        skt = Int32(ctx["sKt"].iterator.toint())
        chunk = math_tidx % 8
        row0 = math_tidx // 8
        if cutlass.const_expr(threads == 128 and self.FP8_KEXP_ADDR):
            # the same addresses from t = math_tidx by shifts / masks: row0 = t >> 3, chunk = t & 7,
            # phase8 = row0 & 7; 16 (chunk ^ phase8) = ((t << 4) ^ (t << 1)) & 0x70 (read), 16 (pair ^ phase8) =
            # ((t << 5) & 0x60) ^ ((t << 1) & 0x70) (write; pair = 2 (chunk % 4)), +16 for pair + 1 is ^ 16 (pair even),
            # 8192 half = (t << 11) & 0x2000; rows 16 p + row0 share phase8 (+2048 p immediates).
            t = Int32(math_tidx)
            ph16 = (t << 1) & Int32(0x70)
            row_base = skt + ((t << 4) & Int32(0x780))
            read0 = row_base + (((t << 4) & Int32(0x70)) ^ ph16)
            write0 = row_base + (((t << 11) & Int32(0x2000)) | (((t << 5) & Int32(0x60)) ^ ph16))
            write1 = write0 ^ Int32(16)
            codes = [sload(read0 + 2048 * p, 4) for p in range(2)]
            cute.arch.sync_warp()
            for p in cutlass.range_constexpr(2):
                words = [self._kt_word(codes[p][w // 2], w % 2) for w in range(8)]
                sstore(write0 + 2048 * p, words[0:4])
                sstore(write1 + 2048 * p, words[4:8])
            # Rows 32..47 (pass 2: rows 32 + row0, the same phase8, +4096): as _expand_kt_rows / _zero_kt_rows.
            if 3 * hist_len > 32:
                self._expand_kt_at(read0 + 4096, write0 + 4096, write1 + 4096)
            elif (t & Int32(4)) != Int32(0):
                self._zero_kt_at(write0 + 4096, write1 + 4096)
        elif cutlass.const_expr(threads == 128):
            phase8 = row0 % 8                    # the swizzle phase of rows 16 p + row0
            half = chunk // 4
            pair = 2 * (chunk % 4)
            codes = [sload(skt + (16 * p + row0) * 128 + 16 * (chunk ^ phase8), 4) for p in range(2)]
            cute.arch.sync_warp()
            for p in cutlass.range_constexpr(2):
                words = [self._kt_word(codes[p][w // 2], w % 2) for w in range(8)]
                row_base = skt + 8192 * half + (16 * p + row0) * 128
                sstore(row_base + 16 * (pair ^ phase8), words[0:4])
                sstore(row_base + 16 * ((pair + 1) ^ phase8), words[4:8])
            # Rows 32..47 (pass 2).
            if 3 * hist_len > 32:
                self._expand_kt_rows(skt, 32 + row0, chunk, phase8, half, pair)
            elif half == 1:
                self._zero_kt_rows(skt, 32 + row0, phase8, pair)
        else:
            # 96 threads: rows 12 p + row0, p < 4; pass 2 (rows 24..35) is live in warps 3 / 4 (row0 < 8) and short in
            # warp 5 (rows 32..35); pass 3 (rows 36..47) is short.
            phases = [(12 * p + row0) % 8 for p in range(4)]
            half = chunk // 4
            pair = 2 * (chunk % 4)
            # Sequential form (s2a): passes 0 / 1 together, then pass 2 and 3 each behind their own sync_warp.
            codes = [sload(skt + (12 * p + row0) * 128 + 16 * (chunk ^ phases[p]), 4) for p in range(2)]
            cute.arch.sync_warp()
            for p in cutlass.range_constexpr(2):
                self._store_kt_row(skt, 12 * p + row0, codes[p], phases[p], half, pair)
            if (row0 < 8) | (3 * hist_len > 32):
                self._expand_kt_rows(skt, 24 + row0, chunk, phases[2], half, pair)
            elif half == 1:
                self._zero_kt_rows(skt, 24 + row0, phases[2], pair)
            if 3 * hist_len > 32:
                self._expand_kt_rows(skt, 36 + row0, chunk, phases[3], half, pair)
            elif half == 1:
                self._zero_kt_rows(skt, 36 + row0, phases[3], pair)
        cute.arch.fence_view_async_shared()

    def _kt_word(self, code_word, pair):
        """One FP16x2 Kt word of the fold from an E4M3 code word: the plain code with fp8_sep_forms,
        else code x 2^-8 (exact; the FP8 standard's declared K operand; the fused kernel's f7 form)."""
        if cutlass.const_expr(self.fp8_sep_forms):
            return unpack_e4m3x2_f16x2(code_word, pair)
        return mul_f16x2(unpack_e4m3x2_f16x2(code_word, pair), 2.0 ** -8)

    def _store_kt_row(self, skt, row, codes, phase8, half, pair):
        """One row's 32 B of FP16 Kt = code (p2) from this thread's 16-B code chunk (codes, loaded before the warp's
        sync_warp)."""
        words = [self._kt_word(codes[w // 2], w % 2) for w in range(8)]
        row_base = skt + 8192 * half + row * 128
        sstore(row_base + 16 * (pair ^ phase8), words[0:4])
        sstore(row_base + 16 * ((pair + 1) ^ phase8), words[4:8])

    def _expand_kt_rows(self, skt, row, chunk, phase8, half, pair):
        """_expand_old_k_fp8's pass for one row (this thread's 16-B code chunk -> 32 B of FP16 Kt = code (p2); the warp
        holds all 8 chunks of the row and reads them before any write)."""
        codes = sload(skt + row * 128 + 16 * (chunk ^ phase8), 4)
        cute.arch.sync_warp()
        words = [self._kt_word(codes[w // 2], w % 2) for w in range(8)]
        row_base = skt + 8192 * half + row * 128
        sstore(row_base + 16 * (pair ^ phase8), words[0:4])
        sstore(row_base + 16 * ((pair + 1) ^ phase8), words[4:8])

    def _expand_kt_at(self, read, write0, write1):
        """_expand_kt_rows at precomputed addresses (this thread's code chunk at `read`, its two 16-B Kt
        words at write0 / write1)."""
        codes = sload(read, 4)
        cute.arch.sync_warp()
        words = [self._kt_word(codes[w // 2], w % 2) for w in range(8)]
        sstore(write0, words[0:4])
        sstore(write1, words[4:8])

    def _zero_kt_at(self, write0, write1):
        """_zero_kt_rows at precomputed addresses."""
        zero = [Uint32(0)] * 4
        sstore(write0, zero)
        sstore(write1, zero)

    def _zero_kt_rows(self, skt, row, phase8, pair):
        """+0 into this thread's 32 B of key half 1's Kt row (the expansion of a zero code row)."""
        row_base = skt + 8192 + row * 128
        zero = [Uint32(0)] * 4
        sstore(row_base + 16 * (pair ^ phase8), zero)
        sstore(row_base + 16 * ((pair + 1) ^ phase8), zero)

    @cute.jit
    def _stage_old_k_unified(self, k_ring, sKt_rows, slot, head_idx, base, hist_len, lane, old_k_ready, flush):
        """`_stage_old_k` for both paths in one body (unified_staging): row pairs 0..11 (rows 0..23) for both, pairs
        12..23 (flush rows 24..47) in a loop over three groups of four whose trip count (0 on non-flush items) is
        opaque to the compiler, so the loop stays rolled. One commit group."""
        coordinates, lane_row0, first_flat, src_unwrapped, src_wrapped, dest0, dest_bases = self._old_k_lanes(
            k_ring, sKt_rows, slot, head_idx, base, lane, 64)
        row_limit = 3 * hist_len - lane_row0 if self._stage_row_limit_16() else None
        for pair in cutlass.range_constexpr(12):
            row, _ = coordinates[0, pair, 0]
            if cutlass.const_expr(row_limit is not None):
                copy_bytes = sel(row_limit > 2 * pair, 16, 0, Int32)
            else:
                copy_bytes = sel(row < 3 * hist_len, 16, 0, Int32)
            # pointer-domain constant offset (+512 B per row pair) so it can fold into the async global-to-shared
            # copy's address
            source_ptr = cute.make_ptr(Float16,
                self._history_source(first_flat, 3 * self.ring_slots - 2 * pair, src_unwrapped, src_wrapped),
                cute.AddressSpace.gmem, assumed_align=16) + 2 * pair * 128
            self._cp_async16_zfill_ptr(cute.make_tensor(cute.make_ptr(Float16,
                dest_bases[pair % 4] + Int32(0x400 * (pair // 4)), cute.AddressSpace.smem, assumed_align=16),
                dest0.layout), source_ptr, copy_bytes)
        # opaque trip count, so LLVM keeps this short flush-only loop rolled (smaller code)
        for group in cutlass.range(3, opaque(sel(flush, 6, 3, Int32)), 1, unroll=1):
            for j in cutlass.range_constexpr(4):
                tail_pair = 4 * group + j
                tail_row = lane_row0 + 2 * tail_pair
                if cutlass.const_expr(row_limit is not None):
                    tail_bytes = sel(row_limit > 2 * tail_pair, 16, 0, Int32)
                else:
                    tail_bytes = sel(tail_row < 3 * hist_len, 16, 0, Int32)
                # +512 B per row pair, added in bytes so the pointer keeps its 16-B alignment
                tail_source = cute.make_ptr(Float16,
                    self._history_source(first_flat, 3 * self.ring_slots - 2 * tail_pair, src_unwrapped, src_wrapped)
                    + Int64(512) * Int64(tail_pair), cute.AddressSpace.gmem, assumed_align=16)
                self._cp_async16_zfill_ptr(cute.make_tensor(cute.make_ptr(Float16,
                    dest_bases[j] + Int32(0x400) * group, cute.AddressSpace.smem, assumed_align=16),
                    dest0.layout), tail_source, tail_bytes)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_mbarrier_arrive_noinc(old_k_ready)

    @cute.jit
    def _build_d(self, tiled_mma_h, tmem_base, math_tidx, sOldU, sHistWeight, num_entries: cutlass.Constexpr,
                 defer_wait: cutlass.Constexpr = False, split: cutlass.Constexpr = False):
        """D = weights x old U into TMEM (cols 32..): ldmatrix.trans of the staged old U, each entry scaled by its
        history weight, written with tcgen05.st. defer_wait: skip the tcgen05.wait::st (the caller waits later).
        split (float32 state, flush; fold_split): D is the FP16 rounding hi of the FP32 product p, and lo = FP16(p - hi)
        goes to TMEM cols 0.. (TMEM A, free after gram_done on flush items; R overwrites it only after both fold halves:
        it follows F1 in W1's tcgen05 order, and F1 follows F0's drain), so the fold D_hi Kt + D_lo Kt carries p to
        about 2^-22 relative (_issue_fold_half_lo)."""
        tCtD_fake = tiled_mma_h.make_fragment_A(tiled_mma_h.partition_shape_A((64, num_entries)))
        tCtD = cute.make_tensor(cute.make_ptr(Float16, tmem_base + 32,
            cute.AddressSpace.tmem, assumed_align=16), tCtD_fake.layout)
        if cutlass.const_expr(num_entries == 64):
            r2t_atom = cute.make_copy_atom(
                tcgen05.St16x256bOp(tcgen05.Repetition.x4), Float16)
        else:
            r2t_atom = cute.make_copy_atom(
                tcgen05.St16x256bOp(tcgen05.Repetition.x2), Float16)
        tiled_copy_r2t = tcgen05.make_tmem_copy(r2t_atom, tCtD)
        thr_copy_r2t = tiled_copy_r2t.get_slice(math_tidx)
        tRT_cD = thr_copy_r2t.partition_S(tiled_mma_h.get_slice(0).partition_A(
            cute.make_identity_tensor((64, num_entries))))
        tRT_tD = thr_copy_r2t.partition_D(tCtD)
        tRT_rD = cute.make_rmem_tensor(tRT_cD.shape, Float16)
        for index in cutlass.range_constexpr(cute.size(tRT_cD)):
            tRT_rD[index] = Float16(0.0)
        if cutlass.const_expr(self.state_fp8):
            # E4M3 U ring: the staged code rows (_stage_old_u_fp8: row e at UW byte 64 e, Sw<3,4,3>) by
            # ldmatrix.m16n16.trans.b8: matrix = 16 entries x the warp's 16 dv codes; thread (g, q) gets the codes of
            # entries 4q .. 4q + 3 at dv g (word 0) and dv g + 8 (word 1): the fragment's (row m0 + 8 r, entries 4q + j).
            code_words = self._ldsm_old_u_codes(sOldU, math_tidx, num_entries)
        else:
            s2r_atom = cute.make_copy_atom(
                warp_ops.LdMatrix8x8x16bOp(True, 4), Float16)
            s2r_tv_layout = cute.make_layout(((4, 8, 4), (2, 2, 2)),
                stride=((256, 1, 16), (64, 128, 8)))
            tiled_copy_s2r = cute.make_tiled_copy(s2r_atom, s2r_tv_layout, (64, 16))
            tSR_sOldU = tiled_copy_s2r.get_slice(math_tidx).partition_S(sOldU)
        # Per block: one 128-bit shared load (weight quad), then one packed FP32 multiply and one FP32-pair -> FP16x2
        # pack per fragment word, with no entry predicate. Fragment map (num_entries = 32 and 64): element
        # 8 block + 4 r + j holds (row m0 + 8 r, entry 4 (t % 4) + 16 block + j) for math thread t, so fragment word w
        # of a block takes weights (E, E + 1), E = 4 (t % 4) + 16 block + 2 (w % 2).
        # The unpredicated product relies on two invariants, each kept at its writer:
        #   [UW-ZERO] UW rows >= 3P are +0 every item (_stage_old_u's src-size zero-fill);
        #   [W48-WRITTEN] all 48 weights are written every item (entries >= 3P as +0.0: one weight per UW row, three
        #                 per history token), which also covers uninitialized SMEM.
        # Entries >= 3P then give +0.0 * +0.0 = +0. Any change to the old-U staging must keep both.
        frag_words = cute.recast_tensor(tRT_rD, Uint32)
        if cutlass.const_expr(split):
            tCtD_lo = cute.make_tensor(cute.make_ptr(Float16, tmem_base, cute.AddressSpace.tmem, assumed_align=16),
                                       tCtD_fake.layout)
            tRT_tD_lo = thr_copy_r2t.partition_D(tCtD_lo)
            tRT_rD_lo = cute.make_rmem_tensor(tRT_cD.shape, Float16)
            for index in cutlass.range_constexpr(cute.size(tRT_cD)):
                tRT_rD_lo[index] = Float16(0.0)
            frag_words_lo = cute.recast_tensor(tRT_rD_lo, Uint32)
        weight_quads = cute.make_tensor(cute.make_ptr(Float32, sHistWeight.iterator.toint(),
            cute.AddressSpace.smem, assumed_align=16), cute.make_layout((4, 12), stride=(1, 4)))
        quad_load = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
        lane_quad = math_tidx % 4
        # (see gdp_stages.FP8_D_SINGLE_ROUNDING): with the two-rounding D (form True) the flush D (num_entries 64) takes the HMUL2 form
        # too, D = fl16(fl16(c) code); the single-rounding flush D, fl16(fl32(c) code), is the FMUL2 + F2FP loop
        # below. Revert: gdp_stages.FP8_D_SINGLE_ROUNDING = True (or the kernel's FP8_D_SINGLE_T row).
        d_form = self._fp8_d_form()
        d_hmul2 = self.state_fp8 and (d_form in (True, "all_pack") or (d_form == "nonflush" and num_entries == 32))
        for block in cutlass.range_constexpr(2 if num_entries == 32 else 3):
            if cutlass.const_expr(d_hmul2):
                # the FP16 weights c16 (entries 4 q + 16 block .. + 3) as the two f16x2 words (E, E + 1),
                # E = 16 block + 4 q + 2 (w % 2); D word = HMUL2(c16 pair, exact FP16 codes). FP8_D_HMUL2 True: c16 is
                # stored by the gate tables (one 8-B load); "nonflush": the FP32 quad is loaded and packed here (two
                # F2FP per block; the gate tables keep FP32 c for the flush fold's exact D). "all_pack" (REMOVE
                # BEFORE EXTERNAL REVIEW): the same packing on flush items too (the two-rounding D numerics, FP32 table).
                if cutlass.const_expr(d_form is True):
                    w16 = sload(sHistWeight.iterator.toint() + 8 * (4 * block + lane_quad), 2)
                elif cutlass.const_expr(self._fp8_d16_table()):
                    w16 = sload(sHistWeight.iterator.toint() + 192 + 8 * (4 * block + lane_quad), 2)
                else:
                    quad = cute.make_rmem_tensor((4,), Float32)
                    cute.copy(quad_load, weight_quads[None, 4 * block + lane_quad], quad)
                    w16 = [U.pack_f16x2(quad[0], quad[1]), U.pack_f16x2(quad[2], quad[3])]
                for word in cutlass.range_constexpr(4):
                    frag_words[4 * block + word] = mul_f16x2_vv(
                        w16[word % 2], unpack_e4m3x2_f16x2(code_words[2 * block + word // 2], word % 2))
            elif cutlass.const_expr(self.state_fp8):
                quad = cute.make_rmem_tensor((4,), Float32)
                cute.copy(quad_load, weight_quads[None, 4 * block + lane_quad], quad)
                # word w: entries (E, E + 1) of row m0 + 8 (w // 2): the E4M3 code pair -> exact FP16 values.
                old_u_words = [unpack_e4m3x2_f16x2(code_words[2 * block + word // 2], word % 2) for word in range(4)]
            else:
                old_u_regs = cute.make_rmem_tensor(tSR_sOldU[None, 0, block].shape, Float16)
                cute.copy(tiled_copy_s2r, tSR_sOldU[None, 0, block], old_u_regs)
                quad = cute.make_rmem_tensor((4,), Float32)
                cute.copy(quad_load, weight_quads[None, 4 * block + lane_quad], quad)
                old_u_words = cute.recast_tensor(old_u_regs, Uint32)
            for word in cutlass.range_constexpr(0 if d_hmul2 else 4):
                product_lo, product_hi = cute.arch.mul_packed_f32x2(
                    (quad[2 * (word % 2)], quad[2 * (word % 2) + 1]),
                    (U.f16x2_lo_f32(old_u_words[word]), U.f16x2_hi_f32(old_u_words[word])))
                frag_words[4 * block + word] = U.pack_f16x2(product_lo, product_hi)
                if cutlass.const_expr(split):
                    hi_word = frag_words[4 * block + word]
                    frag_words_lo[4 * block + word] = U.pack_f16x2(product_lo - U.f16x2_lo_f32(hi_word),
                                                                   product_hi - U.f16x2_hi_f32(hi_word))
        # Every old-U SMEM read is done; the tcgen05.st below reads only registers.
        cute.copy(tiled_copy_r2t, tRT_rD, tRT_tD)
        if cutlass.const_expr(split):
            cute.copy(tiled_copy_r2t, tRT_rD_lo, tRT_tD_lo)
        if cutlass.const_expr(not defer_wait):
            cute.arch.fence_view_async_tmem_store()

    def _old_u_lanes(self, u_ring, sOldU, slot, head_idx, base, lane, rows):
        """This lane's old-U staging addresses: the copy atom, the (entry, value) ids of its 16-B segments, its first
        ring entry and two 64-bit source bases (unwrapped / wrapped once), and its four swizzled UW destination
        bases."""
        global_rows = cute.make_tensor(
            pool_get(u_ring, slot, head_idx, None, None, None).iterator,
            cute.make_layout((3 * self.ring_slots, 64), stride=(64, 1)))
        smem_rows = cute.make_tensor(sOldU.iterator,
            cute.composition(sOldU.layout,
                cute.make_layout((48, 64), stride=(64, 1))))
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=LoadCacheMode.GLOBAL), Float16,
            num_bits_per_copy=128)
        producer = cute.make_tiled_copy_tv(atom,
            cute.make_layout((4, 8), stride=(8, 1)),
            cute.make_layout((1, 8), stride=(8, 1)))
        ids = producer.get_slice(lane).partition_S(
            cute.make_identity_tensor((rows, 64)))
        # Two per-lane 64-bit row bases (flat row 3 * base + entry, unwrapped / wrapped once), a per-block select and
        # a constant +512 B per 4-row block.
        lane_entry0, lane_value = ids[0, 0, 0]
        first_entry = 3 * base + lane_entry0
        lane_global = cute.local_tile(global_rows, (1, 8), (first_entry, lane_value // 8))[0, None]
        src_unwrapped = lane_global.iterator.toint()
        src_wrapped = src_unwrapped - Int64(3 * self.ring_slots * 64 * 2)
        # 4-row block b's destination is off0 + 0x100 (b % 4) + 0x800 (b // 4) (pre-swizzle bytes) with off0's bits
        # 8..9 clear: four swizzled bases plus address immediates.
        dest0 = cute.local_tile(smem_rows, (1, 8), (lane_entry0, lane_value // 8))[0, None]
        dest0_raw = dest0.iterator.toint()
        swizzle = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(1 << 18))
        dest_bases = [Int32(swizzle(dest0_raw + Int32(0x100 * j))) for j in range(4)]
        return atom, ids, lane_entry0, first_entry, lane_global, src_unwrapped, src_wrapped, dest0, dest_bases

    @cute.jit
    def _stage_old_u(self, u_ring, sOldU, slot, head_idx, base, hist_len, lane,
                     u_full, rows: cutlass.Constexpr):
        """W1: the item's old U (the first `rows` UW rows: 32 non-flush, 48 flush) by zero-filling cp.async; u_full
        takes the 32 lanes' noinc arrivals."""
        atom, ids, lane_entry0, first_entry, lane_global, src_unwrapped, src_wrapped, dest0, dest_bases = \
            self._old_u_lanes(u_ring, sOldU, slot, head_idx, base, lane, rows)
        # stage row limit (_stage_row_limit; CUTS_1228 A3): entry = lane_entry0 + 4 block < 3 P as row_limit > 4 block.
        row_limit = 3 * hist_len - lane_entry0 if self._stage_row_limit_16() else None
        for block in cutlass.range_constexpr(rows // 4):
            entry, _ = ids[0, block, 0]
            # [UW-ZERO]: this predicated cp.async is the src-size zero-fill form (cp.async.cg ... 16, src_size), so
            # UW rows >= 3P are +0 every item over every row _build_d reads (32 non-flush, 48 flush). _build_d does
            # not predicate on entry < 3P; any other staging must zero these rows explicitly.
            predicate = cute.make_rmem_tensor((8,), cutlass.Boolean)
            if cutlass.const_expr(self.u_pad_literal and self.tokens == 8 and rows == 32 and block >= 6):
                # u_pad_literal: non-flush P <= 8, so rows 24..31 are always the zero-fill padding: the same copies
                # and destinations, a constant-false predicate and an invariant in-range source.
                predicate.fill(False)
                source = cute.make_tensor(lane_global.iterator, lane_global.layout)
            else:
                if cutlass.const_expr(row_limit is not None):
                    predicate.fill(row_limit > 4 * block)
                else:
                    predicate.fill(entry < 3 * hist_len)
                source = cute.make_tensor(cute.make_ptr(Float16,
                    self._history_source(first_entry, 3 * self.ring_slots - 4 * block, src_unwrapped, src_wrapped),
                    cute.AddressSpace.gmem, assumed_align=16) + 4 * block * 64, lane_global.layout)
            cute.copy(atom, source,
                cute.make_tensor(cute.make_ptr(Float16, dest_bases[block % 4] + Int32(0x800 * (block // 4)),
                    cute.AddressSpace.smem, assumed_align=16), dest0.layout), pred=predicate)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_mbarrier_arrive_noinc(u_full)

    @cute.jit
    def _stage_old_u_unified(self, u_ring, sOldU, slot, head_idx, base, hist_len, lane, u_full, flush):
        """`_stage_old_u` for both paths in one body (unified_staging): 4-row blocks 0..7 (rows 0..31) for both, blocks
        8..11 (flush rows 32..47) in a loop with an opaque trip count (0 on non-flush items). [UW-ZERO] holds as in
        `_stage_old_u`: every UW row _build_d reads is written by the zero-filling copy every item."""
        atom, ids, lane_entry0, first_entry, lane_global, src_unwrapped, src_wrapped, dest0, dest_bases = \
            self._old_u_lanes(u_ring, sOldU, slot, head_idx, base, lane, 48)
        row_limit = 3 * hist_len - lane_entry0 if self._stage_row_limit_16() else None
        for block in cutlass.range_constexpr(8):
            entry, _ = ids[0, block, 0]
            predicate = cute.make_rmem_tensor((8,), cutlass.Boolean)
            if cutlass.const_expr(row_limit is not None):
                predicate.fill(row_limit > 4 * block)
            else:
                predicate.fill(entry < 3 * hist_len)
            source = cute.make_tensor(cute.make_ptr(Float16,
                self._history_source(first_entry, 3 * self.ring_slots - 4 * block, src_unwrapped, src_wrapped),
                cute.AddressSpace.gmem, assumed_align=16) + 4 * block * 64, lane_global.layout)
            cute.copy(atom, source,
                cute.make_tensor(cute.make_ptr(Float16, dest_bases[block % 4] + Int32(0x800 * (block // 4)),
                    cute.AddressSpace.smem, assumed_align=16), dest0.layout), pred=predicate)
        # opaque trip count, so LLVM keeps this short flush-only loop rolled (smaller code)
        for group in cutlass.range(2, opaque(sel(flush, 3, 2, Int32)), 1, unroll=1):
            for j in cutlass.range_constexpr(4):
                tail_block = 4 * group + j
                tail_entry = lane_entry0 + 4 * tail_block
                tail_predicate = cute.make_rmem_tensor((8,), cutlass.Boolean)
                if cutlass.const_expr(row_limit is not None):
                    tail_predicate.fill(row_limit > 4 * tail_block)
                else:
                    tail_predicate.fill(tail_entry < 3 * hist_len)
                # +512 B per 4-row block, added in bytes so the pointer keeps its 16-B alignment
                tail_source = cute.make_tensor(cute.make_ptr(Float16,
                    self._history_source(first_entry, 3 * self.ring_slots - 4 * tail_block, src_unwrapped, src_wrapped)
                    + Int64(512) * Int64(tail_block), cute.AddressSpace.gmem, assumed_align=16), lane_global.layout)
                cute.copy(atom, tail_source,
                    cute.make_tensor(cute.make_ptr(Float16, dest_bases[j] + Int32(0x800) * group,
                        cute.AddressSpace.smem, assumed_align=16), dest0.layout), pred=tail_predicate)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_mbarrier_arrive_noinc(u_full)

    @staticmethod
    def _uw_code_offset(row, chunk):
        """float8_e4m3fn U ring: UW byte offset of 16-B code chunk `chunk` (dv 16 chunk ..) of old-U row `row`: dense
        64-B rows (row e at 64 e), Sw<3,4,3> on the byte offset (chunk' = (4 (e % 2) + chunk) ^ ((e // 2) % 8) in the
        128-B line e // 2; UW is 1024-B aligned), so every 8 rows of an ldmatrix phase cover all 32 banks once."""
        off = 64 * row + 16 * chunk
        return off ^ (((off >> 7) & 7) << 4)

    @cute.jit
    def _stage_old_u_fp8(self, ctx, slot, head_idx, base, hist_len, lane, flush):
        """float8_e4m3fn U ring, W1: the item's old U as E4M3 code rows (64 B each) into UW, rows 0..31 (non-flush) or
        0..47 (flush), at _uw_code_offset, by zero-filling 16-B cp.async (rows >= 3P are +0 codes: invariant UW0). Lane
        l copies chunk l % 4 of rows l // 4 + 8 p. History row r is flat ring row 3 base + r (canonical: wrapped once
        past 3R). u_full takes the 32 lanes' noinc arrivals (gram_a_ready at BAL_WAIT_MERGE_T and with the
        fused U port)."""
        chunk = lane % 4
        lane_row = lane // 4
        first_flat, src_unwrapped, src_wrapped = self._code_ring_sources(ctx["u_ring"], slot, head_idx, base,
                                                                         lane_row, chunk, 64)
        uw = ctx["sOldU"].iterator.toint()
        # Row lane_row + 8 p sits in 128-B line lane_row // 2 + 4 p: its swizzle phase is lane_row // 2 + 4 (p % 2).
        dst = [uw + self._uw_code_offset(lane_row + 8 * j, chunk) for j in range(2)]
        row_limit = self._code_row_limit(hist_len, lane_row)
        for p in cutlass.range_constexpr(4):
            self._old_code_copy(dst[p % 2] + 1024 * (p // 2), src_unwrapped, src_wrapped, first_flat, lane_row, p, 8,
                                hist_len, row_limit)
        if flush:
            for p in cutlass.range_constexpr(4, 6):
                self._old_code_copy(dst[p % 2] + 1024 * (p // 2), src_unwrapped, src_wrapped, first_flat, lane_row,
                                    p, 8, hist_len, row_limit)
        cute.arch.cp_async_commit_group()
        # BAL_WAIT_MERGE_T / fused U port (_bal_f("U")): onto gram_a_ready (the math warps' one wait before D).
        cute.arch.cp_async_mbarrier_arrive_noinc(
            ctx["gram_a_ready"] if (self._bal(self.BAL_WAIT_MERGE_T) or self._bal_f("U")) and not self._d_early()
            else ctx["u_full"])

    @cute.jit
    def _ldsm_old_u_codes(self, sOldU, math_tidx, num_entries: cutlass.Constexpr):
        """float8_e4m3fn U ring, _build_d: the warp's old-U code fragments, 2 words per 16-entry block (dv g / g + 8,
        entries 4q .. 4q + 3 of the block; g = lane // 4, q = lane % 4): ldmatrix.m16n16.x2.trans.b8 for blocks 0, 1
        (lane l addresses entry l's chunk) and .x1 for block 2 (flush). The chunk is the warp's dv slice
        (math_tidx // 32 = warp_idx % 4)."""
        uw = sOldU.iterator.toint()
        lane = math_tidx % 32
        chunk = math_tidx // 32
        words = []
        for pair in cutlass.range_constexpr(1 if num_entries == 32 else 2):
            n = 2 if pair == 0 else 1
            atom = cute.make_copy_atom(warp_ops.LdMatrix16x16x8bOp(True, n), cutlass.Uint8)
            row = 32 * pair + (lane if n == 2 else lane % 16)
            src = cute.make_tensor(cute.make_ptr(cutlass.Uint8, uw + self._uw_code_offset(row, chunk),
                                                 cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8 * n))
            regs = cute.make_rmem_tensor((8 * n,), cutlass.Uint8)
            cute.copy(atom, src, regs)
            w = cute.recast_tensor(regs, Uint32)
            words += [w[i] for i in range(2 * n)]
        return words

    def _evict_first(self, ctx):
        """Trace time: the launch's EVICT_FIRST choice (ctx['evict_first'], set by the kernel class; absent = off)."""
        return "evict_first" in ctx and ctx["evict_first"]

    def _use_unified_staging(self, ctx):
        """Trace time: compile the unified staging bodies (unified_staging) only when CTAs can share an SM, i.e. when
        the launch has more items than SMs (the batch plan's unified_staging)."""
        return bool(self.unified_staging and self.batch_plan["unified_staging"])

    @cute.jit
    def _store_state(self, sState, tma_state_store, slot, head_idx, store_ready, phase,
                     full_wait: cutlass.Constexpr = True, evict_first: cutlass.Constexpr = False):
        """W0, FP16 state: the checkpoint TMA store of SS, one key half after each store_ready (float8_e4m3fn: the
        code tile, SS bytes 0..8191, one box after store_ready[0]). full_wait: wait for the bulk stores to finish
        here."""
        for half in cutlass.range_constexpr(1 if self.state_fp8 else 2):
            if cutlass.const_expr(self.small_batch):
                cute.arch.mbarrier_wait(store_ready[half], phase)
            else:
                # store_ready[half] toward W0: named barrier 7 + half (W0 syncs, 160 threads).
                named_barrier_sync(NBAR_STORE_READY_W0 + half, 160)
            tma_copy(tma_state_store.atom, sState[None, (None, half)],
                tma_state_store.tma_tensor[slot, head_idx, None, (None, half)], evict_first=evict_first)
            cute.arch.cp_async_bulk_commit_group()
        if cutlass.const_expr(full_wait):
            cute.arch.cp_async_bulk_wait_group(0)

    @cute.jit
    def _solve_output(self, projection, sPanel, sV, sEpilogueScratch,
                      inverse_ready, inverse_phase, diagnostic_rows, ring_rows, output_rows,
                      valid_len, warp_idx, lane, is_full_window: cutlass.Constexpr, sTargetGate=None,
                      sOutRowOffset=None, sV_hi=None, masked_stores: cutlass.Constexpr = False, norm=None,
                      sUAmax=None, u_scale_rows=None, retire=None, u_xpose=None, u_scale_delta=None):
        """The solve and the output epilogue (math warps; warp_idx % 4 owns values 16 (warp_idx % 4) .. + 15).

        Targets are the solve's columns: U rows 0..3T-1 (token t, update u at 3t + u) and query rows from query_row
        (token t at query_row + t), panel_targets of them in m16n8 tiles. RHS = V - gate * projection on U targets,
        gate * projection on queries. U = RHS x the block-lower panel sPanel (W0's beta-scaled diagonal inverses, -coef
        below them on U targets, +coef on queries), one k8 source block at a time. The solved U rows go to the U ring
        (FP16), the queries to out (BF16; q_buf carries the scale). Tokens >= the live limit (T, or valid_len on the
        short-window path) store nothing, except +0 into their out rows (zero_inactive_out).

        masked_stores (short_one_copy: every item, is_full_window True): one code path for every valid_len. The SX rows
        (K, Q) and V rows of tokens in [valid_len, T) are +0 there (W1's _zero_short_x, _stage_v's zero-filling copies),
        so such a token's U right-hand side is V - gate * projection = +0 - (+-0) = +0 exactly (its projection rows are
        S x 0 and D x U with D's rows from zero Gram rows), as the masked form stores it, and every solved value
        matches the masked form. Its query right-hand sides may be -0 instead of +0, but dead queries are never stored
        nor sources (wide panel: tile 3 is no source block; compact panel: block 1's A operand zeroes the query
        columns). Only the stores (and write_diagnostic_fp32_u) see valid_len.

        Wide panel (24 + 8 rows): ceil(3T / 8) source blocks, each updating the target tiles after it (narrow panel,
        24 targets; at T6 the last block is mixed, solved as the compact panel's block 1). Compact panel
        (T <= 4; the code allows 3T <= 15): two source blocks; block 1's RHS is valid only on tile 1's U columns, so
        the query columns take U1 x coef(block 1) with the A operand's query / dead source columns zeroed. At T1 / T2
        (query_row 8) block 1 holds no U row and only block 0 runs.

        norm (gated_norm_eps set): the gate / weight words from gated_norm.prefetch (epilogue_smem_rows: (the
        item-start gate factors, SC's address); it publishes into SC here and normalizes after the solve,
        gated_norm.py). The last slab (every query
        target) then stores its U rows as usual and the query rows through _norm_query_rows.

        float8_e4m3fn (E4M3 U ring; sUAmax, u_scale_rows given): each U row (64 values over the 4 warps) is quantized
        from the FP32 solved values by the RN row quantizer (quant.quantize_rows mode "rn"; _fp8_u_quant: the row amax
        across the warps through sUAmax and NBAR_U_AMAX), r = 448 / den: y = fl(x r), code = cvt.rn.satfinite.e4m3x2.
        The codes ride the FP16 scratch path as 16-bit elements (one code in the low byte), so each storing lane packs
        its 8 codes into 8 B (two PRMT) for the U ring; warp 0 stores the row scales den / 448 to u_scale_rows
        (index = the row's ring element offset / 64). Wide panel: _fp8_u_quant, then _fp8_u_store_rowpair. Compact
        panel: _fp8_u_tail, which also runs the item's retire (`retire`)."""
        if cutlass.const_expr(self.state_fp8 and not self.smem_conv and self.tokens in self.UNSIGNED_WARP_T):
            # warp_idx's sign is hidden by make_warp_uniform; the mask makes every warp_idx % 4 here
            # unsigned (separate GDP only: the fused kernel measured +4..+8 instr / item at T6 / T7).
            warp_idx = Int32(Uint32(warp_idx) & Uint32(7))
        query_row = self.query_row
        target_tiles = self.panel_targets // 8
        num_u_targets = 3 * self.tokens
        live_limit = self.tokens if is_full_window else valid_len
        # At T8 with every token valid the token tests fold away.
        all_tokens_live = is_full_window and self.tokens == 8
        tiled_mma_solve = cute.make_tiled_mma(
            warp_ops.MmaF16BF16Op(Float16, Float32, (16, 8, 8)))
        thr_mma = tiled_mma_solve.get_slice(lane)
        tCcA = thr_mma.partition_A(cute.make_identity_tensor((16, 8)))
        tCcB = thr_mma.partition_B(cute.make_identity_tensor((8, 8)))
        tCcC = thr_mma.partition_C(cute.make_identity_tensor((16, 32)))
        tCrA = tiled_mma_solve.make_fragment_A(tCcA.shape)
        tCrB = tiled_mma_solve.make_fragment_B(tCcB.shape)
        solved = tiled_mma_solve.make_fragment_C(tCcC.shape)
        tile_coords = thr_mma.partition_C(cute.make_identity_tensor((16, 8)))
        tile_acc = tiled_mma_solve.make_fragment_C(tile_coords.shape)
        # V (FP16 v_buf) is loaded in the A-fragment layout, whose ownership matches solved's C fragment.
        tiled_copy_v = cute.make_tiled_copy_A(cute.make_copy_atom(
            warp_ops.LdMatrix8x8x16bOp(True, 2), Float16), tiled_mma_solve)
        thr_copy_v = tiled_copy_v.get_slice(lane)
        # The byte swizzle rides on the pointer, so local_tile keeps affine offsets.
        v_pointer = cute.recast_ptr(sV.iterator,
            swizzle_=cute.make_swizzle(3, 4, 3), dtype=Float16)
        v_transposed = cute.make_tensor(v_pointer,
            cute.make_layout((64, 24), stride=(1, 64)))
        v_transposed_hi = v_transposed
        if cutlass.const_expr(not self.compact_panel):
            # V rows 16..23 (target tile 2) through the block-2 view (same layout, base + 6144 B on flush).
            v_transposed_hi = cute.make_tensor(cute.recast_ptr(sV_hi.iterator,
                swizzle_=cute.make_swizzle(3, 4, 3), dtype=Float16),
                cute.make_layout((64, 24), stride=(1, 64)))
        raw_v = cute.make_rmem_tensor(tCcA.shape, Float16)
        v_lane_form = (self.state_fp8 and self.tokens in (self.SOLVE_V_LANE_FUSED_T if self.smem_conv
                                                          else self.SOLVE_V_LANE_SEP_T)
                       if self.solve_v_lane_knob is None else bool(self.solve_v_lane_knob))
        v_lane = None
        if cutlass.const_expr(v_lane_form):
            l7 = lane & 7
            v_lane = (l7 * 0x90) ^ (((lane & 8) << 1) | ((warp_idx % 4) << 5))
            ldsm_v = cute.make_copy_atom(warp_ops.LdMatrix8x8x16bOp(True, 2), Float16)
        if cutlass.const_expr(self.compact_panel or self.narrow_panel):
            for index in cutlass.range_constexpr(16):
                solved[index] = Float32(0.0)
        for rhs_tile in cutlass.range_constexpr(target_tiles):
            # Target tile rhs_tile holds U rows only while 8 * rhs_tile < 3T.
            is_u_tile = rhs_tile < 3 and 8 * rhs_tile < num_u_targets
            if cutlass.const_expr(is_u_tile and v_lane_form):
                v_base = (sV_hi if rhs_tile == 2 else sV).iterator.toint()
                v_src = cute.make_tensor(cute.make_ptr(Float16, Int32(v_base) + v_lane + 1024 * rhs_tile,
                                                       cute.AddressSpace.smem, assumed_align=16), cute.make_layout(4))
                v_regs = cute.make_rmem_tensor((4,), Float16)
                cute.copy(ldsm_v, v_src, v_regs)
                for index in cutlass.range_constexpr(4):
                    raw_v[index] = v_regs[index]
            elif cutlass.const_expr(is_u_tile):
                v_tile = cute.local_tile(v_transposed_hi if rhs_tile == 2 else v_transposed, (16, 8),
                    (warp_idx % 4, rhs_tile))
                cute.copy(tiled_copy_v, thr_copy_v.partition_S(v_tile),
                          thr_copy_v.retile(raw_v))
            # The four sTargetGate x projection products as two packed FP32 multiplies. They are rounded before the
            # FP32 subtraction below (not fused into an FMA).
            rhs_products = []
            for pair in cutlass.range_constexpr(2):
                first = 4 * rhs_tile + 2 * pair
                product_lo, product_hi = cute.arch.mul_packed_f32x2(
                    (sTargetGate[tCcC[first][1]], sTargetGate[tCcC[first + 1][1]]),
                    (projection[first], projection[first + 1]))
                rhs_products.append(product_lo)
                rhs_products.append(product_hi)
            for element in cutlass.range_constexpr(4):
                index = 4 * rhs_tile + element
                target = tCcC[index][1]
                rhs = Float32(0.0)
                if target < query_row:
                    if cutlass.const_expr(is_u_tile or self.tokens == 8):
                        if all_tokens_live or target // 3 < live_limit:
                            rhs = Float32(raw_v[element])
                            rhs -= rhs_products[element]
                else:
                    if all_tokens_live or target - query_row < live_limit:
                        rhs = rhs_products[element]
                solved[index] = rhs
        # smem_conv: an mbarrier (32 W0 arrivals, this item's phase) publishes the panel, as on the small-batch path.
        if cutlass.const_expr(self._bal_f("STAGING_INV")):
            pass        # fused: the math warps' staging_done sync (named barrier 9) published the panel.
        elif cutlass.const_expr(self.small_batch or self.smem_conv):
            cute.arch.mbarrier_wait(inverse_ready, inverse_phase)
        else:
            # inverse_ready: named barrier 4 (math syncs, 160 threads). (BAL_STAGING_INV_T: W0 arrives named
            # barrier 9 after its inverse, and the math warps synced it before this solve.)
            if cutlass.const_expr(not self._bal(self.BAL_STAGING_INV_T)):
                named_barrier_sync(NBAR_INVERSE_READY, 160)
        U.fence_after_sync()
        # Every B fragment comes from W0's FP16 panel sPanel[target, source]: -coef / masked +coef off the diagonal, the
        # beta-scaled inverse on it. One ldmatrix.x4 per source block loads the (32 targets x 8 sources) slab: with the
        # m16n8k8 MMA tiled over N = 32, fragment element 2 n + v is the atom's B value v of target tile n. Target
        # tiles < source_block (above the diagonal) are loaded and not used.
        tiled_mma_panel = cute.make_tiled_mma(warp_ops.MmaF16BF16Op(Float16, Float32, (16, 8, 8)),
            permutation_mnk=(16, 32, 8))
        tiled_copy_panel = cute.make_tiled_copy_B(cute.make_copy_atom(
            warp_ops.LdMatrix8x8x16bOp(False, 4), Float16), tiled_mma_panel)
        thr_copy_panel = tiled_copy_panel.get_slice(lane)
        tCrPanel = tiled_mma_panel.make_fragment_B(
            tiled_mma_panel.get_slice(lane).partition_B(cute.make_identity_tensor((32, 8))).shape)
        if cutlass.const_expr(self.compact_panel):
            self._solve_compact(tiled_mma_solve, tiled_mma_panel, tiled_copy_panel, thr_copy_panel, tCrPanel, sPanel,
                                tCrA, tCrB, solved, tile_acc, tCcC, lane, target_tiles)
        else:
            live_blocks = (num_u_targets + 7) // 8
            for source_block in cutlass.range_constexpr(live_blocks):
                # RHS and solved-U use identical local C-to-A ownership.
                for index in cutlass.range_constexpr(4):
                    tCrA[index] = Float16(solved[4 * source_block + index])
                    tile_acc[index] = Float32(0.0)
                slab = cute.local_tile(sPanel, (32, 8), (0, source_block))
                cute.copy(tiled_copy_panel, thr_copy_panel.partition_S(slab), thr_copy_panel.retile(tCrPanel))
                for index in cutlass.range_constexpr(2):
                    tCrB[index] = tCrPanel[2 * source_block + index]
                cute.gemm(tiled_mma_solve, tile_acc, tCrA, tCrB, tile_acc)
                if cutlass.const_expr(8 * source_block + 7 >= query_row):
                    # narrow panel T6 (query_row 18): block 2 holds U rows 16, 17 and the queries (as the compact
                    # panel's block 1): U2 = RHS2 x I2 is valid on its U columns only; the queries of tile 2 then add
                    # U2 x coef(block 2) with the A operand's query columns zeroed (their panel entries are exact
                    # zeros, but RHS2 there is not U).
                    u_mixed = cute.make_rmem_tensor((4,), Float32)
                    for index in cutlass.range_constexpr(4):
                        u_mixed[index] = tile_acc[index]
                        tCrA[index] = Float16(sel(tCcC[4 * source_block + index][1] < query_row, tile_acc[index],
                                                  Float32(0.0), Float32))
                    for target_tile in cutlass.range_constexpr(source_block, target_tiles):
                        for index in cutlass.range_constexpr(2):
                            tCrB[index] = tCrPanel[2 * target_tile + index]
                        for index in cutlass.range_constexpr(4):
                            tile_acc[index] = solved[4 * target_tile + index]
                        cute.gemm(tiled_mma_solve, tile_acc, tCrA, tCrB, tile_acc)
                        for index in cutlass.range_constexpr(4):
                            if cutlass.const_expr(target_tile == source_block):
                                solved[4 * target_tile + index] = sel(
                                    tCcC[4 * target_tile + index][1] < query_row, u_mixed[index], tile_acc[index],
                                    Float32)
                            else:
                                solved[4 * target_tile + index] = tile_acc[index]
                else:
                    for index in cutlass.range_constexpr(4):
                        solved[4 * source_block + index] = tile_acc[index]
                        tCrA[index] = Float16(tile_acc[index])
                    for target_tile in cutlass.range_constexpr(source_block + 1, target_tiles):
                        # The query tile(s) (wide: tile 3; narrow T5: tile 2) and the live U tiles after this block.
                        if cutlass.const_expr(8 * target_tile + 7 >= query_row or target_tile < live_blocks):
                            for index in cutlass.range_constexpr(2):
                                tCrB[index] = tCrPanel[2 * target_tile + index]
                            for index in cutlass.range_constexpr(4):
                                tile_acc[index] = solved[4 * target_tile + index]
                            cute.gemm(tiled_mma_solve, tile_acc, tCrA, tCrB, tile_acc)
                            for index in cutlass.range_constexpr(4):
                                solved[4 * target_tile + index] = tile_acc[index]
        # write_diagnostic_fp32_u: the diagnostic FP32 copy of this step's U rows, stored per element from the C
        # fragment (the ring's U rows are written either way).
        if cutlass.const_expr(self.write_diagnostic_fp32_u and not self.fp8_q_dump):
            for index in cutlass.range_constexpr(4 * target_tiles):
                coord = tCcC[index]
                value = (warp_idx % 4) * 16 + coord[0]
                target = coord[1]
                if target < query_row:
                    token, update = target // 3, target % 3
                    if cutlass.const_expr(masked_stores):
                        if token < valid_len:
                            diagnostic_rows[token, update, value] = solved[index]
                    elif all_tokens_live or token < live_limit:
                        diagnostic_rows[token, update, value] = solved[index]
        if cutlass.const_expr(self.fp8_u_transpose_compact):
            # The compact panel's transpose-first U tail in dv order (same bytes as _fp8_u_tail); every compact-panel
            # build takes the dv-order form (_fp8_u_dv_compact).
            assert self._fp8_u_dv_compact()
            self._fp8_u_tail_dv(solved, sEpilogueScratch, sOutRowOffset, ring_rows, output_rows, valid_len,
                                live_limit, all_tokens_live, warp_idx, lane, masked_stores, norm, sUAmax,
                                u_scale_rows, retire, u_scale_delta)
        elif cutlass.const_expr(self.state_fp8 and self.compact_panel):
            # Compact panel: the query rows (and the gated norm), the item's retire, then the U quantization and the
            # U-row stores (_fp8_u_tail); the slab loop below runs no slab.
            self._fp8_u_tail(solved, tCcC, sEpilogueScratch, sOutRowOffset, ring_rows, output_rows, valid_len,
                             live_limit, all_tokens_live, warp_idx, lane, masked_stores, norm, sUAmax, u_scale_rows,
                             retire)
        elif cutlass.const_expr(self.fp8_u_transpose and self.FP8_U_DV_ROWS
                                and not (self.norm_spread and self.gated_norm_eps is not None
                                         and self.tokens in self.FP8_U_XPOSE_NORM_SPREAD_T)):
            # the same with dv-order transpose rows.
            self._fp8_u_quant_dv(solved, sUAmax, u_xpose, warp_idx, lane, u_scale_rows, sOutRowOffset, ring_rows,
                                 valid_len if masked_stores else live_limit, (not masked_stores) and all_tokens_live,
                                 u_scale_delta)
        elif cutlass.const_expr(self.fp8_u_transpose):
            # transpose-first quantizer and the U-row stores in one pass (also the separate T7 / T8 builds
            # with norm_spread: FP8_U_XPOSE_NORM_SPREAD_T).
            self._fp8_u_quant_xpose(solved, sUAmax, u_xpose, warp_idx, lane, u_scale_rows, sOutRowOffset, ring_rows,
                                    valid_len if masked_stores else live_limit,
                                    (not masked_stores) and all_tokens_live, u_scale_delta)
        elif cutlass.const_expr(self.state_fp8):
            # The U rows' amax, rate (applied in place) and row scales (_fp8_u_quant).
            self._fp8_u_quant(solved, tCcC, sUAmax, warp_idx, lane, u_scale_rows, sOutRowOffset,
                              valid_len if masked_stores else live_limit, (not masked_stores) and all_tokens_live)
            # Wide panel: every U row through the row-pair path; the slabs below store only the query rows.
            self._fp8_u_store_rowpair(solved, ring_rows, sEpilogueScratch, sOutRowOffset, warp_idx, lane,
                                      valid_len if masked_stores else live_limit, (not masked_stores) and all_tokens_live)
        # Each warp owns 512 B of UW's epilogue scratch (bytes 4096..6143). Successive 16-target slabs reuse it after
        # the warp's previous reads (sync_warp).
        # (gated_norm: after the last slab the norm warps read every warp's slice, behind NBAR_NORM; the next writes
        # follow the item's retire.)
        epi = self._epilogue_scratch(sEpilogueScratch, warp_idx, lane)
        scratch, tiled_copy_r2s, thr_copy_r2s, tRS_sScratch, shape, copy128 = epi
        # Wide-panel FP8: the U rows are stored already (_fp8_u_store_rowpair), so only slabs with query targets run
        # and their U tiles are not converted or stored.
        u_rowpair = self.state_fp8 and not self.compact_panel
        for slab in self._epilogue_slab_ids(u_rowpair):
            packed = cute.make_rmem_tensor((4,), Uint32)
            for pair in cutlass.range_constexpr(4):
                tile = 2 * slab + pair // 2
                x0 = solved[8 * slab + 2 * pair]
                x1 = solved[8 * slab + 2 * pair + 1]
                if cutlass.const_expr(u_rowpair and 8 * tile + 7 < query_row):
                    packed[pair] = Uint32(0)                # U-only tile: stored by _fp8_u_store_rowpair
                elif cutlass.const_expr(u_rowpair and self.narrow_panel):
                    # the narrow panel's mixed tile (T6) and query tiles: only the query columns are stored
                    # (BF16); the U columns there were stored by the U quantizer.
                    packed[pair] = pack_bf16x2(x0, x1)
                elif cutlass.const_expr(self.state_fp8 and 8 * tile < num_u_targets):
                    # E4M3 U ring: solved holds y = fl(x r) on U tiles here (_fp8_u_quant). (Tiles past 3T and before
                    # query_row hold only dead padding targets: never stored.)
                    word_u = prmt(pack_e4m3x2_rn(x0, x1), Uint32(0), 0x4140)
                    if cutlass.const_expr(8 * tile + 7 < query_row):
                        packed[pair] = word_u
                    else:
                        word_b = pack_bf16x2(x0, x1)        # query columns: solved unscaled (rates of U columns only)
                        lo = sel(tCcC[8 * slab + 2 * pair][1] < query_row, word_u, word_b, Uint32) & Uint32(0xFFFF)
                        hi = sel(tCcC[8 * slab + 2 * pair + 1][1] < query_row, word_u, word_b, Uint32) \
                            & Uint32(0xFFFF0000)
                        packed[pair] = lo | hi
                elif cutlass.const_expr(8 * tile + 7 < query_row):
                    packed[pair] = U.pack_f16x2(x0, x1)
                elif cutlass.const_expr(8 * tile >= query_row):
                    # Q already carries the scale (q_buf = scale * q_hat), so out = RN_bf16(solved).
                    packed[pair] = pack_bf16x2(x0, x1)
                else:
                    # A tile with U rows and queries (compact panel): FP16 halves for U targets, BF16 for queries.
                    word_f = U.pack_f16x2(x0, x1)
                    word_b = pack_bf16x2(x0, x1)
                    lo = sel(tCcC[8 * slab + 2 * pair][1] < query_row, word_f, word_b, Uint32) & Uint32(0xFFFF)
                    hi = sel(tCcC[8 * slab + 2 * pair + 1][1] < query_row, word_f, word_b, Uint32) \
                        & Uint32(0xFFFF0000)
                    packed[pair] = lo | hi
            target, segment, token, words = self._epilogue_slab_words(epi, packed, slab, lane, query_row)
            if cutlass.const_expr(norm is not None and slab == (self.panel_targets + 15) // 16 - 1):
                # Gated RMSNorm (gated_norm.py): this slab holds every query target. Its U rows are stored here; the
                # query rows by the norm warps after every math warp's scratch is complete.
                if target < query_row:
                    if cutlass.const_expr(masked_stores):
                        u_live = token < valid_len
                    else:
                        u_live = all_tokens_live or token < live_limit
                    if u_live:
                        if cutlass.const_expr(self.state_fp8):
                            if cutlass.const_expr(not u_rowpair):
                                self._store_u_codes(ring_rows,
                                                    sOutRowOffset[target] + (2 * (warp_idx % 4) + segment) * 8, words)
                        else:
                            output = cute.make_tensor(assumed16(ring_rows.iterator + sOutRowOffset[target]
                                                                + (2 * (warp_idx % 4) + segment) * 8),
                                                      cute.make_layout(8))
                            cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                if cutlass.const_expr(self.gated_norm_impl == "epilogue_lanes"):
                    self._norm_query_rows(norm, sEpilogueScratch, sOutRowOffset, output_rows,
                                          valid_len if masked_stores else live_limit, warp_idx, lane, copy128)
                if cutlass.const_expr(self.gated_norm_impl == "epilogue_smem_rows"):
                    # epilogue_smem_rows: the query words into SC's BF16 [T, 64] rows (normalized after the solve,
                    # gated_norm.norm_smem_rows).
                    if target >= query_row and token < self.tokens:
                        sstore(norm[1] + token * 128 + (2 * (warp_idx % 4) + segment) * 16,
                               [words[w] for w in range(4)])
            else:
                if cutlass.const_expr(masked_stores):
                    # masked_stores: the solve ran unmasked; U rows of tokens >= valid_len are not stored, query rows of
                    # such tokens get +0 (zero_inactive_out) or nothing; query targets of tokens >= T have no row.
                    store_live = token < valid_len
                    row_offset = sOutRowOffset[target] + (2 * (warp_idx % 4) + segment) * 8
                    if target < query_row:
                        if store_live:
                            if cutlass.const_expr(self.state_fp8):
                                if cutlass.const_expr(not u_rowpair):
                                    self._store_u_codes(ring_rows, row_offset, words)
                            else:
                                output = cute.make_tensor(assumed16(ring_rows.iterator + row_offset),
                                                          cute.make_layout(8))
                                cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                    else:
                        if cutlass.const_expr(self.zero_inactive_out):
                            for w in cutlass.range_constexpr(4):
                                words[w] = sel(store_live, words[w], Uint32(0), Uint32)
                            if cutlass.const_expr(self._slab_queries_within_t()):
                                output = cute.make_tensor(assumed16(output_rows.iterator + row_offset),
                                                          cute.make_layout(8))
                                cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                            else:
                                if token < self.tokens:
                                    output = cute.make_tensor(assumed16(output_rows.iterator + row_offset),
                                                              cute.make_layout(8))
                                    cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                        else:
                            if store_live:
                                output = cute.make_tensor(assumed16(output_rows.iterator + row_offset),
                                                          cute.make_layout(8))
                                cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                elif all_tokens_live or token < live_limit:
                    # Destination row offset from the per-target table sOutRowOffset (_gate_tables; same row, same
                    # 16-B segment).
                    row_offset = sOutRowOffset[target] + (2 * (warp_idx % 4) + segment) * 8
                    if target < query_row:
                        if cutlass.const_expr(self.state_fp8):
                            if cutlass.const_expr(not u_rowpair):
                                self._store_u_codes(ring_rows, row_offset, words)
                        else:
                            output = cute.make_tensor(assumed16((ring_rows.iterator + row_offset)),
                                                      cute.make_layout(8))
                            cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                    else:
                        output = cute.make_tensor(assumed16((output_rows.iterator + row_offset)),
                                                  cute.make_layout(8))
                        cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                else:
                    if cutlass.const_expr(self.zero_inactive_out):
                        # The output row of a token in [valid_len, T) is +0, so callers need no zero fill. When the
                        # panel has more query targets than T (wide panel at T < 8, compact panel at T3), targets of
                        # tokens >= T have no row.
                        if cutlass.const_expr(self._slab_queries_within_t()):
                            if target >= query_row:
                                words.fill(0)
                                output = cute.make_tensor(assumed16((output_rows.iterator + sOutRowOffset[target]
                                                                      + (2 * (warp_idx % 4) + segment) * 8)),
                                                          cute.make_layout(8))
                                cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                        else:
                            if target >= query_row and token < self.tokens:
                                words.fill(0)
                                output = cute.make_tensor(assumed16((output_rows.iterator + sOutRowOffset[target]
                                                                      + (2 * (warp_idx % 4) + segment) * 8)),
                                                          cute.make_layout(8))
                                cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
            cute.arch.sync_warp()

    @cute.jit
    def _fp8_amax_tree(self, v, nv: cutlass.Constexpr):
        """max.abs of nv FP32 values (an FMNMX3 tree; the last triple repeats v[nv - 1])."""
        a = max_abs3(v[0], v[1], v[2])
        for k in cutlass.range_constexpr(3, nv - 1, 2):
            a = max_abs3(a, v[k], v[k + 1])
        a = max_abs3(a, v[nv - 1], v[nv - 1])
        return a

    @cute.jit
    def _fp8_u_row_rate(self, sUAmax, offset, floor3: cutlass.Constexpr = False):
        """A U row's 4 amax partials (one LDS.128 at sUAmax byte `offset`), den = max(amax, 448 2^-117) and the rate
        r = 448 / den (_fp8_rate). floor3: the floor inside the second FMNMX3 (max(|q0|, |q1|, |q2|, |q3|, floor) in
        two FMNMX3; the floor is positive: the same value as the fmax after). Returns (den, r)."""
        quad = cute.make_rmem_tensor((4,), Float32)
        cute.copy(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128),
                  cute.make_tensor(cute.make_ptr(Float32, sUAmax.iterator.toint() + offset,
                                                 cute.AddressSpace.smem, assumed_align=16), cute.make_layout(4)), quad)
        if cutlass.const_expr(floor3):
            den = max_abs3(max_abs3(quad[0], quad[1], quad[2]), quad[3], Float32(E4M3_AMAX_FLOOR))
        else:
            den = cute.arch.fmax(max_abs3(max_abs3(quad[0], quad[1], quad[2]), quad[3], quad[3]),
                                 Float32(E4M3_AMAX_FLOOR))
        return den, self._fp8_rate(den)

    @cute.jit
    def _fp8_u_item_amax(self, solved, tCcC, n: cutlass.Constexpr, all_live: cutlass.Constexpr, store_limit, sUAmax,
                         warp_idx, lane):
        """fp8_u_item_scale (per-item U scale): ONE den per (item, head): the max over every live U value of the item (U targets
        < 3T, token < store_limit); one redux per warp, the 4 warp maxima in sUAmax words 0..3."""
        item_a = Float32(0.0)
        for i in cutlass.range_constexpr(n):
            c = 4 * (i // 2) + i % 2
            col = tCcC[c][1]
            if cutlass.const_expr(all_live):
                live = col < 3 * self.tokens
            else:
                live = (col < 3 * self.tokens) & (col < 3 * store_limit)
            item_a = cute.arch.fmax(item_a, sel(live, max_abs3(solved[c], solved[c + 2], solved[c + 2]),
                                                Float32(0.0), Float32))
        item_a = warp_max_nonneg(item_a)
        if lane == 0:
            sUAmax[warp_idx % 4] = item_a

    @cute.jit
    def _fp8_u_amax_scatter(self, solved, n: cutlass.Constexpr, lane):
        """The U row amax partials: per thread max.abs over its two rows of each of its n U columns, then a
        reduce-scatter over lanes ^16 / ^8 / ^4 (8 slots, the unused ones +0; 7 SHFL). Returns lane (g, q)'s
        column i = g warp maximum."""
        slots = []
        for i in cutlass.range_constexpr(8):
            if cutlass.const_expr(i < n):
                c = 4 * (i // 2) + i % 2
                slots.append(max_abs3(solved[c], solved[c + 2], solved[c + 2]))
            else:
                slots.append(Float32(0.0))
        for level, offset, half in ((2, 16, 4), (1, 8, 2), (0, 4, 1)):
            upper = ((lane >> (level + 2)) & 1) == 1
            kept = []
            for k in cutlass.range_constexpr(half):
                send = sel(upper, slots[k], slots[k + half], Float32)
                keep = sel(upper, slots[k + half], slots[k], Float32)
                kept.append(cute.arch.fmax(keep, cute.arch.shuffle_sync_bfly(send, offset=offset)))
            slots = kept
        return slots[0]

    @cute.jit
    def _fp8_u_quant(self, solved, tCcC, sUAmax, warp_idx, lane, u_scale_rows, sOutRowOffset, store_limit,
                     all_live: cutlass.Constexpr):
        """float8_e4m3fn U ring, _solve_output: the RN row quantizer's den = max(amax, 448 2^-117) over each U row's 64
        values, r = 448 / den (correctly rounded, as the conv's quantizer: (448 / 4) / (den / 4)) applied in place
        (solved's U values become y = fl(x r)), and the row scale den / 448 (correctly rounded) stored to
        u_scale_rows for the live U rows (token < store_limit, or every row with all_live).
        The thread's U columns are i = 2 tile + j (column 8 tile + 2q + j, q = lane % 4; tiles 8 tile < 3T), rows g,
        g + 8 (g = lane // 4: elements j, j + 2 of the tile). Per thread max.abs over its two rows; a reduce-scatter
        over lanes ^16 / ^8 / ^4 (8 slots, the unused ones +0) leaves lane (g, q) with column i = g's warp maximum
        (7 SHFL); lanes g < 2 * tiles write it to sUAmax[target][warp]; NBAR_U_AMAX; each such lane reads its target's
        4 partials (one LDS.128) and forms den, r (and, warp 0, the scale store); each thread then fetches its columns'
        r from lane 4 i + q (SHFL). On the wide panel sUAmax spans UW bytes 3072..3583 (targets < 24; the compact
        panel uses only 3072..3327, see _fp8_u_tail), which W1's old-U staging never touches (it is free from
        staging_done to the item's retire either way). Wide panel only (T >= 5; _fp8_u_store_rowpair then
        stores the U codes); the compact panel (T <= 4) uses _fp8_u_tail."""
        u_tiles = (3 * self.tokens + 7) // 8
        n = 2 * u_tiles
        g = lane // 4
        q = lane % 4
        target = 8 * (g // 2) + 2 * q + g % 2          # column i = g (tCcC[4 (i // 2) + i % 2][1] of lane (g, q))
        if cutlass.const_expr(self.fp8_u_item_scale):
            # fp8_u_item_scale (per-item U scale): ONE den per (item, head): the max over every live U value of the item
            # (U targets < 3T, token < the store limit); one redux per warp, the 4 warp maxima in sUAmax words 0..3.
            self._fp8_u_item_amax(solved, tCcC, n, all_live, store_limit, sUAmax, warp_idx, lane)
        else:
            col_amax = self._fp8_u_amax_scatter(solved, n, lane)
            if g < n:
                sUAmax[target * 4 + warp_idx % 4] = col_amax
        named_barrier_sync(NBAR_U_AMAX, 128)
        den, rate = self._fp8_u_row_rate(sUAmax, self._u_amax_quad(target))
        if warp_idx % 4 == 0:
            if g < n and target < 3 * self.tokens:
                if all_live or (target < 3 * store_limit if self.fp8_sep_forms else target // 3 < store_limit):
                    u_scale_rows[sOutRowOffset[target] >> 6] = self._fp8_inv_rate(den)
        if cutlass.const_expr(self.fp8_sep_forms and not self.fp8_u_item_scale):
            # Tile k's columns i = 2k, 2k + 1 are fragment elements (4k, 4k + 1) (row g) and (4k + 2, 4k + 3) (row
            # g + 8): each adjacent pair times (r_2k, r_2k+1) as one FMUL2 (the pairs are adjacent registers,
            # so no moves). Wide panel: every U tile's columns are < 24 = query_row.
            for k in cutlass.range_constexpr(n // 2):
                r_even = cute.arch.shuffle_sync(rate, 8 * k, mask_and_clamp=U_RATE_SHFL_C)
                r_odd = cute.arch.shuffle_sync(rate, 8 * k + 4, mask_and_clamp=U_RATE_SHFL_C)
                for row in cutlass.range_constexpr(2):
                    c = 4 * k + 2 * row
                    if tCcC[c][1] < self.query_row:
                        solved[c], solved[c + 1] = cute.arch.mul_packed_f32x2((solved[c], solved[c + 1]),
                                                                              (r_even, r_odd))
        else:
            for i in cutlass.range_constexpr(n):
                r_i = rate if cutlass.const_expr(self.fp8_u_item_scale) else cute.arch.shuffle_sync(rate, 4 * i + q)
                c = 4 * (i // 2) + i % 2
                # A U column's mixed-tile partners (query columns of the compact panel) are other columns: untouched.
                if tCcC[c][1] < self.query_row:
                    solved[c] = solved[c] * r_i
                    solved[c + 2] = solved[c + 2] * r_i

    @cute.jit
    def _fp8_u_quant_dv(self, solved, sUAmax, xpose, warp_idx, lane, u_scale_rows, sOutRowOffset, ring_rows,
                        store_limit, all_live: cutlass.Constexpr, u_scale_delta=None):
        """float8_e4m3fn U ring, wide panel, transpose-first with dv-order rows (replaces
        _fp8_u_quant_xpose with the same values and bytes). Thread (g, q) writes each of its values (dv g + 8 c,
        target 8 t + 2 q + j = solved[4 t + j + 2 c]) by STS.32 to word g + 8 c of this warp's transpose row
        8 t + 2 q + j (stride FP8_U_XPOSE_ROW = 80 B): one lane address xpose + 160 q + 4 g plus immediates, and the
        32 lanes of each STS.32 hit 32 distinct banks (bank 8 q + g + const). After sync_warp, P lanes per U row
        (P = 1, or 2 at T5 in the fused kernel / with FP8_U_XPOSE_WIDE_SEP):
        - P = 1: lane L (< 8 tiles; others read the warp's last row, never stored) reads row L (4 LDS.128, dv 0..15
          in order);
        - P = 2: lane L reads half h = L // 16 (dv 8 h .. 8 h + 7) of row L % 16 (2 LDS.128; each quarter-warp reads 8
          consecutive rows: 8 distinct 16-B bank groups at the 80-B stride), and a butterfly SHFL (xor 16) joins the
          halves.
        The row max goes to sUAmax[row][warp] (first lane of the row); NBAR_U_AMAX; the 4 partials, den = max(amax,
        448 2^-117), r = 448 / den, warp 0 stores den / 448 (live rows); y = fl(x r) (FMUL2), RN codes in dv order and
        one STG.128 (P = 1) / STG.64 (P = 2) to the warp's 16-B slice of U row L (live rows only)."""
        u_tiles = (3 * self.tokens + 7) // 8
        stride = self.FP8_U_XPOSE_ROW
        g = lane // 4
        q = lane % 4
        write_base = xpose + q * (2 * stride) + 4 * g
        for t in cutlass.range_constexpr(u_tiles):
            for j in cutlass.range_constexpr(2):
                for c in cutlass.range_constexpr(2):
                    cute.make_tensor(cute.make_ptr(Float32, write_base + (8 * t + j) * stride + 32 * c,
                                                   cute.AddressSpace.smem, assumed_align=4),
                                     cute.make_layout(1))[0] = solved[4 * t + j + 2 * c]
        cute.arch.sync_warp()
        lanes = self._fp8_u_xpose_lanes() if (self.smem_conv or self.FP8_U_XPOSE_WIDE_SEP) else 1
        nv = 16 // lanes
        if cutlass.const_expr(lanes == 1):
            r = lane
            if cutlass.const_expr(8 * u_tiles < 32):
                r = sel(lane < 8 * u_tiles, lane, Int32(8 * u_tiles - 1), Int32)
            src = xpose + r * stride
            first = True
            dv_off = 0
        else:
            assert lanes == 2 and 8 * u_tiles == 16, "P = 2 needs 16 written rows (T5)"
            r = lane & 15
            src = xpose + r * stride + (lane >> 4) * 32
            first = lane < 16
            dv_off = (lane >> 4) * 8
        v = cute.make_rmem_tensor((nv,), Float32)
        cute.autovec_copy(cute.make_tensor(cute.make_ptr(Float32, src, cute.AddressSpace.smem, assumed_align=16),
                                           cute.make_layout(nv)), v)
        a = self._fp8_amax_tree(v, nv)
        if cutlass.const_expr(lanes == 2):
            a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=16))
        if cutlass.const_expr(lanes == 1):
            if lane < 8 * u_tiles:
                sUAmax[self._u_amax_word(lane, warp_idx % 4)] = a
        else:
            if first:
                sUAmax[self._u_amax_word(r, warp_idx % 4)] = a
        named_barrier_sync(NBAR_U_AMAX, 128)
        den, rate = self._fp8_u_row_rate(sUAmax, r * 16, True)
        row = lane if lanes == 1 else r
        if cutlass.const_expr(all_live):
            live = row < 3 * self.tokens
        else:
            live = (row < 3 * self.tokens) & (row < 3 * store_limit)
        u_row = sOutRowOffset[r]
        if cutlass.const_expr(u_scale_delta is None):
            if warp_idx % 4 == 0:
                if live & first:
                    u_scale_rows[u_row >> 6] = self._fp8_inv_rate(den)
            self._fp8_u_dv_store(v, rate, ring_rows.iterator.toint() + Int64(u_row + ((warp_idx % 4) * 16 + dv_off)),
                                 live, nv)
        else:
            ring = ring_rows.iterator.toint() + Int64(u_row + ((warp_idx % 4) * 16 + dv_off))
            if warp_idx % 4 == 0:
                if live & first:
                    self._fp8_u_scale_put(u_scale_rows, u_scale_delta, u_row, ring, 0, self._fp8_inv_rate(den))
            self._fp8_u_dv_store(v, rate, ring, live, nv)

    @cute.jit
    def _fp8_u_quant_xpose(self, solved, sUAmax, xpose, warp_idx, lane, u_scale_rows, sOutRowOffset, ring_rows,
                           store_limit, all_live: cutlass.Constexpr, u_scale_delta=None):
        """float8_e4m3fn U ring, wide panel, transpose-first (replaces _fp8_u_quant + _fp8_u_store_rowpair
        with the same values and bytes). Thread (g, q) holds, per U tile t, (dv g, dv g + 8) x (targets 8 t + 2 q + j,
        j = 0, 1) as solved[4 t + j], solved[4 t + 2 + j]; it writes each (dv g, dv g + 8) pair as one STS.64 into
        this warp's transpose rows (row = target, stride FP8_U_XPOSE_ROW = 80 B: conflict-free 8-B writes and 16-B
        reads; 8-B slot s of a row = dv s, s + 8). After sync_warp lane L (< 8 tiles) reads row L (4 LDS.128), takes
        the max.abs of its 16 values (the warp's partial of U row L) into sUAmax[L][warp]; NBAR_U_AMAX; reads the 4
        partials, den = max(amax, 448 2^-117), r = 448 / den (as _fp8_u_quant), warp 0 stores den / 448; y = fl(x r)
        (FMUL2), RN codes in dv order (F2FP MERGE_C) and one STG.128 to the warp's 16-B slice of U row L (live rows
        only, as _fp8_u_store_rowpair). The next item's writes of these rows follow its barriers (warp-private rows)."""
        u_tiles = (3 * self.tokens + 7) // 8
        stride = self.FP8_U_XPOSE_ROW
        g = lane // 4
        q = lane % 4
        write_base = xpose + q * (2 * stride) + 8 * g
        for t in cutlass.range_constexpr(u_tiles):
            for j in cutlass.range_constexpr(2):
                c = 4 * t + j
                pair = cute.make_rmem_tensor((2,), Float32)
                pair[0] = solved[c]
                pair[1] = solved[c + 2]
                cute.autovec_copy(pair, cute.make_tensor(cute.make_ptr(Float32, write_base + (8 * t + j) * stride,
                                                                       cute.AddressSpace.smem, assumed_align=8),
                                                         cute.make_layout(2)))
        cute.arch.sync_warp()
        lanes = self._fp8_u_xpose_lanes() if (self.smem_conv or self.FP8_U_XPOSE_WIDE_SEP) else 1
        if cutlass.const_expr(lanes > 1):
            # (T5: 15 rows x 2 lanes): lanes own U row lane // lanes, 16 / lanes values each
            # (_fp8_u_xpose_read / _fp8_u_xpose_store); a butterfly SHFL per level joins the row's lanes.
            r = lane // lanes
            sub = lane % lanes
            r_read = r
            if cutlass.const_expr(32 // lanes > 8 * u_tiles):
                r_read = sel(r < 8 * u_tiles, r, Int32(8 * u_tiles - 1), Int32)
            v, a = self._fp8_u_xpose_read(xpose + r_read * stride + sub * (64 // lanes), lanes)
            for level in cutlass.range_constexpr(5):
                if cutlass.const_expr((1 << level) < lanes):
                    a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=1 << level))
            if sub == 0 and r < 8 * u_tiles:
                sUAmax[self._u_amax_word(r, warp_idx % 4)] = a
            named_barrier_sync(NBAR_U_AMAX, 128)
            den_l, rate_l = self._fp8_u_row_rate(sUAmax, r_read * 16)
            if cutlass.const_expr(all_live):
                live_l = r < 3 * self.tokens
            else:
                live_l = (r < 3 * self.tokens) & (r < 3 * store_limit)
            u_row = sOutRowOffset[r_read]
            if cutlass.const_expr(u_scale_delta is None):
                if warp_idx % 4 == 0:
                    if live_l & (sub == 0):
                        u_scale_rows[u_row >> 6] = self._fp8_inv_rate(den_l)
                self._fp8_u_xpose_store(v, rate_l, (ring_rows.iterator + u_row + (warp_idx % 4) * 16).toint(), sub,
                                        live_l, lanes)
            else:
                ring_l = (ring_rows.iterator + u_row + (warp_idx % 4) * 16).toint()
                if warp_idx % 4 == 0:
                    if live_l & (sub == 0):
                        self._fp8_u_scale_put(u_scale_rows, u_scale_delta, u_row, ring_l, 0,
                                              self._fp8_inv_rate(den_l))
                self._fp8_u_xpose_store(v, rate_l, ring_l, sub, live_l, lanes)
        else:
            row = cute.make_rmem_tensor((16,), Float32)
            # Lanes >= 8 tiles read the warp's last row (never stored): no read past the warp's own rows.
            read_row = sel(lane < 8 * u_tiles, lane, Int32(8 * u_tiles - 1), Int32) if 8 * u_tiles < 32 else lane
            cute.autovec_copy(cute.make_tensor(cute.make_ptr(Float32, xpose + read_row * stride, cute.AddressSpace.smem,
                                                             assumed_align=16), cute.make_layout(16)), row)
            a = self._fp8_amax_tree(row, 16)
            if lane < 8 * u_tiles:
                sUAmax[self._u_amax_word(lane, warp_idx % 4)] = a
            named_barrier_sync(NBAR_U_AMAX, 128)
            den, rate = self._fp8_u_row_rate(sUAmax, lane * 16)
            if cutlass.const_expr(all_live):
                live = lane < 3 * self.tokens
            else:
                live = (lane < 3 * self.tokens) & (lane < 3 * store_limit)
            if cutlass.const_expr(u_scale_delta is None):
                if warp_idx % 4 == 0:
                    if live:
                        u_scale_rows[sOutRowOffset[lane] >> 6] = self._fp8_inv_rate(den)
            else:
                u_row = sOutRowOffset[lane]
                ring = (ring_rows.iterator + u_row + (warp_idx % 4) * 16).toint()
                if warp_idx % 4 == 0:
                    if live:
                        self._fp8_u_scale_put(u_scale_rows, u_scale_delta, u_row, ring, 0, self._fp8_inv_rate(den))
            for k in cutlass.range_constexpr(8):
                row[2 * k], row[2 * k + 1] = cute.arch.mul_packed_f32x2((row[2 * k], row[2 * k + 1]), (rate, rate))
            # dv d (< 8) is row[2 d], dv d + 8 is row[2 d + 1]; word w = codes of dv 4 w .. 4 w + 3.
            def dv(d):
                return row[2 * d] if d < 8 else row[2 * (d - 8) + 1]
            codes = [pack_e4m3_rowpair_rn(dv(4 * w), dv(4 * w + 1), dv(4 * w + 2), dv(4 * w + 3)) for w in range(4)]
            if live:
                if cutlass.const_expr(u_scale_delta is None):
                    gstore((ring_rows.iterator + sOutRowOffset[lane] + (warp_idx % 4) * 16).toint(), codes)
                else:
                    gstore(ring, codes)

    def _u_amax_quad(self, target):
        """sUAmax byte offset of the 4 partials a lane reads: its target's (row contract), or words 0..3
        (fp8_u_item_scale: one den per item)."""
        return 0 if self.fp8_u_item_scale else target * 16

    def _epilogue_slab_ids(self, query_slabs_only):
        """Trace time: the epilogue's 16-target slabs, all of them, or (query_slabs_only) those holding query
        targets; none for the FP8 compact panel (_fp8_u_tail runs its own epilogue)."""
        if self.state_fp8 and self.compact_panel:
            return ()
        slabs = range((self.panel_targets + 15) // 16)
        if query_slabs_only:
            return tuple(slab for slab in slabs if 16 * slab + 15 >= self.query_row)
        return tuple(slabs)

    @cute.jit
    def _fp8_u_store_rowpair(self, solved, ring_rows, sEpilogueScratch, sOutRowOffset, warp_idx, lane, store_limit,
                             all_live: cutlass.Constexpr, row_offset=None):
        """float8_e4m3fn U ring, wide panel (_solve_output, after _fp8_u_quant scaled the U values): the U rows' codes
        to the ring by a row-pair transpose. Tile t's C fragment holds (dv g, g + 8) x (targets 8 t + 2q, + 1)
        (g = lane // 4, q = lane % 4); the word (code(g, 2q), code(g + 8, 2q), code(g, 2q + 1), code(g + 8, 2q + 1))
        is thread (g, q)'s 8x8 b16 fragment (row g, columns 2q, 2q + 1) of a matrix whose row is the dv pair and
        whose column the target. One stmatrix.x4.trans (matrix t = tile t; the 4th, past 3T, is +0) writes
        target-major 16-B rows into the warp's 512-B scratch slice: row 8 t + i, element j = (dv j, dv j + 8).
        Lane L < 3T then reads row L (LDS.128), reorders it to dv 0..15 (4 PRMT) and stores the warp's 16-B slice
        (dv 16 warp ..) of U row L (STG.128) if the row is live (token L // 3 < store_limit, or all_live). The slice
        is rewritten by the query slab only after sync_warp.
        row_offset (compact panel, _fp8_u_tail after the retire): lane L's U row offset, read before the retire (warp
        2 rewrites sOutRowOffset at the next item's start); no trailing sync_warp (the slice is next written in the
        next item's query pass, behind its barriers). A mixed tile's query columns (compact panel, tile 1 at T3 / T4)
        give junk bytes in transposed rows >= 3T: never stored."""
        u_tiles = (3 * self.tokens + 7) // 8
        words = []
        for t in cutlass.range_constexpr(4):
            if cutlass.const_expr(t < u_tiles):
                words.append(pack_e4m3_rowpair_rn(solved[4 * t], solved[4 * t + 2], solved[4 * t + 1],
                                                  solved[4 * t + 3]))
            else:
                words.append(Uint32(0))
        slice_address = Int32(sEpilogueScratch.iterator.toint()) + (warp_idx % 4) * 512
        stmatrix_x4_trans(slice_address + lane * 16, words[0], words[1], words[2], words[3])
        cute.arch.sync_warp()
        if lane < 3 * self.tokens:
            row = sload(slice_address + lane * 16, 4)
            codes = [prmt(row[0], row[1], 0x6420), prmt(row[2], row[3], 0x6420),
                     prmt(row[0], row[1], 0x7531), prmt(row[2], row[3], 0x7531)]
            if all_live or (lane < 3 * store_limit if self.fp8_sep_forms else lane // 3 < store_limit):
                if cutlass.const_expr(row_offset is None):
                    gstore((ring_rows.iterator + sOutRowOffset[lane] + (warp_idx % 4) * 16).toint(), codes)
                else:
                    gstore((ring_rows.iterator + row_offset + (warp_idx % 4) * 16).toint(), codes)
        if cutlass.const_expr(row_offset is None):
            cute.arch.sync_warp()

    def _epilogue_scratch(self, sEpilogueScratch, warp_idx, lane):
        """The output epilogue's per-warp scratch (512 B of UW per warp, a 16 x 16 FP16 tile, Sw<1,3,3>) and its copies:
        (scratch, tiled_copy_r2s, thr_copy_r2s, the lane's stmatrix targets, the solve fragment shape, copy128).
        Shared by _solve_output's slab loop and the float8_e4m3fn compact query pass (_fp8_epilogue_slabs)."""
        scratch = cute.make_tensor(sEpilogueScratch.iterator + (warp_idx % 4) * 256,
            cute.make_composed_layout(cute.make_swizzle(1, 3, 3), 0,
                cute.make_layout((16, 16), stride=(1, 16))))
        tiled_mma_epilogue = cute.make_tiled_mma(
            warp_ops.MmaF16BF16Op(Float16, Float32, (16, 8, 16)),
            permutation_mnk=(16, 16, 16))
        tiled_copy_r2s = cute.make_tiled_copy_C(cute.make_copy_atom(
            warp_ops.StMatrix8x8x16bOp(True, 4), Float16), tiled_mma_epilogue)
        thr_copy_r2s = tiled_copy_r2s.get_slice(lane)
        tRS_sScratch = thr_copy_r2s.partition_D(scratch)
        tRS_sScratch = cute.make_tensor(assumed16(tRS_sScratch.iterator), tRS_sScratch.layout)
        shape = tiled_mma_epilogue.get_slice(lane).partition_C(
            cute.make_identity_tensor((16, 16))).shape
        copy128 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint32,
                                     num_bits_per_copy=128)
        return scratch, tiled_copy_r2s, thr_copy_r2s, tRS_sScratch, shape, copy128

    @cute.jit
    def _epilogue_slab_words(self, epi, packed, slab, lane, query_row):
        """One epilogue slab through the scratch (_epilogue_scratch): the warp's packed output words by stmatrix,
        sync_warp, then this lane's 16-B segment of target 16 slab + lane // 2 read back (one LDS.128). Returns
        (target, segment, token, words)."""
        scratch, tiled_copy_r2s, thr_copy_r2s, tRS_sScratch, shape, copy128 = epi
        halves = cute.recast_tensor(packed, Float16)
        fragment = cute.make_tensor(halves.iterator, cute.make_layout(shape))
        cute.copy(tiled_copy_r2s, thr_copy_r2s.retile(fragment), tRS_sScratch)
        cute.arch.sync_warp()
        target = 16 * slab + lane // 2
        segment = lane % 2
        token = sel(target < query_row, target // 3, target - query_row, Int32)
        words = cute.make_rmem_tensor((4,), Uint32)
        source = cute.local_tile(scratch[None, lane // 2], (8,), (segment,))
        source = cute.make_tensor(assumed16(source.iterator), source.layout)
        cute.copy(copy128, cute.recast_tensor(source, Uint32), words)
        return target, segment, token, words

    @cute.jit
    def _fp8_epilogue_slabs(self, solved, sEpilogueScratch, sOutRowOffset, output_rows, valid_len, live_limit, all_tokens_live, warp_idx, lane,
                            masked_stores: cutlass.Constexpr, norm):
        """float8_e4m3fn U ring, compact panel (_fp8_u_tail, before the item's retire): the query pass of
        _solve_output's epilogue, the 16-bit epilogue's slab loop restricted to the slabs holding query targets; the
        query rows go to out (BF16; tokens >= the live limit +0 with zero_inactive_out), or with the gated norm through
        its last-slab path (_norm_query_rows / SC). The U rows are stored after the retire by _fp8_u_tail's row-pair
        pass (_fp8_u_store_rowpair, and W2_HELPER for warp 2's slice). The pass writes the warp's own 512-B scratch
        slice; the norm's reads of other warps' slices precede the retire, which precedes every U-pass write."""
        query_row = self.query_row
        last_slab = (self.panel_targets + 15) // 16 - 1
        epi = self._epilogue_scratch(sEpilogueScratch, warp_idx, lane)
        scratch, tiled_copy_r2s, thr_copy_r2s, tRS_sScratch, shape, copy128 = epi
        for slab in cutlass.range_constexpr(last_slab + 1):
            if cutlass.const_expr(16 * slab + 15 >= query_row):
                packed = cute.make_rmem_tensor((4,), Uint32)
                for pair in cutlass.range_constexpr(4):
                    tile = 2 * slab + pair // 2
                    x0 = solved[8 * slab + 2 * pair]
                    x1 = solved[8 * slab + 2 * pair + 1]
                    if cutlass.const_expr(8 * tile + 7 < query_row):
                        packed[pair] = Uint32(0)            # a U-only tile: not stored by this pass
                    else:
                        # Q already carries the scale (q_buf = scale * q_hat), so out = RN_bf16(solved). (A mixed
                        # tile's U columns: not stored by this pass.)
                        packed[pair] = pack_bf16x2(x0, x1)
                target, segment, token, words = self._epilogue_slab_words(epi, packed, slab, lane, query_row)
                if cutlass.const_expr(norm is not None and slab == last_slab
                                        and self.gated_norm_impl in gated_norm.EPILOGUE_IMPLS):
                    # Gated RMSNorm (gated_norm.py): this slab holds every query target.
                    if cutlass.const_expr(self.gated_norm_impl == "epilogue_lanes"):
                        self._norm_query_rows(norm, sEpilogueScratch, sOutRowOffset, output_rows,
                                              valid_len if masked_stores else live_limit, warp_idx, lane, copy128)
                    if cutlass.const_expr(self.gated_norm_impl == "epilogue_smem_rows"):
                        if target >= query_row and token < self.tokens:
                            sstore(norm[1] + token * 128 + (2 * (warp_idx % 4) + segment) * 16,
                                   [words[w] for w in range(4)])
                elif cutlass.const_expr(masked_stores):
                    store_live = token < valid_len
                    if target >= query_row:
                        output = cute.make_tensor(assumed16(output_rows.iterator + sOutRowOffset[target]
                                                            + (2 * (warp_idx % 4) + segment) * 8),
                                                  cute.make_layout(8))
                        if cutlass.const_expr(self.zero_inactive_out):
                            for w in cutlass.range_constexpr(4):
                                words[w] = sel(store_live, words[w], Uint32(0), Uint32)
                            if cutlass.const_expr(self._slab_queries_within_t()):
                                cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                            else:
                                if token < self.tokens:
                                    cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                        else:
                            if store_live:
                                cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                else:
                    if target >= query_row:
                        output = cute.make_tensor(assumed16(output_rows.iterator + sOutRowOffset[target]
                                                            + (2 * (warp_idx % 4) + segment) * 8),
                                                  cute.make_layout(8))
                        if all_tokens_live or token < live_limit:
                            cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                        else:
                            # The output row of a token in [valid_len, T) is +0 (zero_inactive_out); query targets
                            # of tokens >= T have no row.
                            if cutlass.const_expr(self.zero_inactive_out):
                                if cutlass.const_expr(self._slab_queries_within_t()):
                                    words.fill(0)
                                    cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                                else:
                                    if token < self.tokens:
                                        words.fill(0)
                                        cute.copy(copy128, words, cute.recast_tensor(output, Uint32))
                cute.arch.sync_warp()

    @cute.jit
    def _fp8_u_tail(self, solved, tCcC, sEpilogueScratch, sOutRowOffset, ring_rows, output_rows, valid_len,
                    live_limit, all_tokens_live, warp_idx, lane, masked_stores: cutlass.Constexpr, norm, sUAmax,
                    u_scale_rows, retire):
        """float8_e4m3fn U ring, compact panel (T <= 4; the wide panel: _fp8_u_quant + _fp8_u_store_rowpair), the end
        of _solve_output: the RN row quantizer's den = max(amax, 448 2^-117) over each
        U row's 64 values, r = 448 / den (correctly rounded, as the conv's quantizer: (448 / 4) / (den / 4)) applied
        in place (solved's U values become y = fl(x r)), the row scale den / 448 (correctly rounded) stored to
        u_scale_rows for the live U rows (token < the store limit), and the codes stored to the U ring.
        (1) Per-warp amax partials: the thread's U columns are i = 2 tile + j (column 8 tile + 2q + j, q = lane % 4;
        tiles 8 tile < 3T), rows g, g + 8 (g = lane // 4: elements j, j + 2 of the tile); per thread max.abs over its
        two rows; a reduce-scatter over lanes ^16 / ^8 / ^4 (8 slots, the unused ones +0) leaves lane (g, q) with
        column i = g's warp maximum (7 SHFL); lanes g < 2 * tiles write it to sUAmax[target][warp].
        (2) Warp 2 (the next item's gate-table warp) parks its FP32 U values (dv 32..47 of every U row) in UW bytes
        3328..4095 (64 B per U target t < 3T at row slot t ^ (q & 1)); every lane reads its U row offset
        sOutRowOffset[lane] (and warp 0 its target's scale row).
        (3) The query rows / gated norm (_fp8_epilogue_slabs; epilogue_smem_rows: norm_smem_rows here).
        (4) The item's retire (retire = (item_retire, phase); the caller does not retire live FP8 items). It also
        publishes the partials and warp 2's parked rows: no barrier of its own.
        (5) After it, overlapping W0 / W1's next item, warps 0, 1 and 3 only (warp 2 goes straight on to the next
        item's gate tables): each lane (g < 2 * tiles) reads its target's 4 partials (one LDS.128) and forms den, r
        (and, warp 0, the scale store); each thread fetches its columns' r from lane 4 i + q (SHFL), scales its U values
        and stores its dv slice of the codes by the row-pair transpose (_fp8_u_store_rowpair: lane L < 3T, one STG.128
        to U row L). Warp W2_HELPER (3) then also quantizes warp 2's parked slice: lane L < 3T takes target L's rate
        (SHFL), reads the parked row (4 LDS.128), y = fl(x r), RN codes, one STG.128 at byte 32 of U row L.
        fp8_w2_self_tail (the fused kernel with W0's gate tables, T4 by default): warp 2 builds no table,
        so it skips the park in (2) and runs (5) for its own slice like warps 0, 1, 3 (no W2_HELPER pass); its row
        offsets are still read before the retire (sOutRowOffset is then rewritten by W0 at the next item's start).
        Lifetimes across the retire (compact panel): sUAmax is UW bytes 3072..3327 (targets < 12, 4 partials each),
        warp 2's park UW bytes 3328..4095, the epilogue scratch UW bytes 4096..6143. W1 restages only UW bytes 0..3071
        (the E4M3 old-U code rows) for the next item. Every later write of these bytes (sUAmax and the park: the next
        item's tail; the scratch: its query pass) comes after the next item's staging_done, which every math warp
        reaches only after its tail. Warp 2 rewrites sOutRowOffset at the next item's start, so the row offsets the
        tail needs are read before the retire. Any change that writes UW bytes 3072..4095 or the scratch earlier, or
        moves warp 2's park after the retire, is a race: re-run racecheck at T4 B100 CLC."""
        u_tiles = (3 * self.tokens + 7) // 8
        n = 2 * u_tiles
        store_limit = valid_len if masked_stores else live_limit
        all_live = (not masked_stores) and all_tokens_live
        # the lane's target column before the amax tree (f7's order: the fused kernel, per-item U scale) or after it
        # (s8's order: the separate GDP); the same values, each kernel SASS-identical to its parent.
        early_target = (not self.fp8_sep_forms) or self.fp8_u_item_scale
        if cutlass.const_expr(early_target):
            g = lane // 4
            q = lane % 4
            target = 8 * (g // 2) + 2 * q + g % 2          # column i = g (tCcC[4 (i // 2) + i % 2][1] of lane (g, q))
        if cutlass.const_expr(self.fp8_u_item_scale):
            # fp8_u_item_scale (per-item U scale): ONE den per (item, head): the max over every live U value of the item
            # (U targets < 3T, token < the store limit); one redux per warp, the 4 warp maxima in sUAmax words 0..3.
            self._fp8_u_item_amax(solved, tCcC, n, all_live, store_limit, sUAmax, warp_idx, lane)
        else:
            col_amax = self._fp8_u_amax_scatter(solved, n, lane)
            if cutlass.const_expr(not early_target):
                g = lane // 4
                q = lane % 4
                target = 8 * (g // 2) + 2 * q + g % 2      # column i = g (tCcC[4 (i // 2) + i % 2][1] of lane (g, q))
            if g < n:
                sUAmax[target * 4 + warp_idx % 4] = col_amax
        # Warp 2 (the next item's gate-table warp) does not run the post-retire half: it parks its FP32 U values in
        # UW bytes 3328..4095 (sW2: row slot(t) = t ^ (q & 1) of 64 B per U target t < 3T, dv 32 + d at 4 d; the slot
        # swizzle makes each STS hit 32 distinct banks) and warp W2_HELPER quantizes and stores its dv slice.
        w2_rows = Int32(sUAmax.iterator.toint()) + 256
        # fp8_w2_self_tail (the fused kernel with W0's gate tables): warp 2 builds no next-item table, so
        # it runs its own post-retire half like warps 0, 1, 3 (no park, no W2_HELPER pass): the same rates, products and
        # RN codes through the same row-pair store, so the same bytes; warp 3 quantizes one slice, not two.
        park = not self.fp8_w2_self_tail
        pw, hw = self._park_w(), self._helper_w()
        if park and warp_idx % 4 == pw:
            lane_row = w2_rows + q * 128 + g * 4
            q_odd = (q & 1) * 64
            for tile in cutlass.range_constexpr(u_tiles):
                for j in cutlass.range_constexpr(2):
                    row_address = lane_row + 512 * tile + (q_odd if j == 0 else 64 - q_odd)
                    for h in cutlass.range_constexpr(2):
                        if cutlass.const_expr(8 * tile + 7 < 3 * self.tokens or tile == 0):
                            cute.make_tensor(cute.make_ptr(Float32, row_address + 32 * h, cute.AddressSpace.smem,
                                                           assumed_align=4), cute.make_layout(1))[0] = \
                                solved[4 * tile + j + 2 * h]
                        else:
                            if 8 * tile + 2 * q + j < 3 * self.tokens:
                                cute.make_tensor(cute.make_ptr(Float32, row_address + 32 * h, cute.AddressSpace.smem,
                                                               assumed_align=4), cute.make_layout(1))[0] = \
                                    solved[4 * tile + j + 2 * h]
        # Row offsets for after the retire: lane L's U row L (the row-pair store), and (warp 0) the scale row of this
        # lane's target.
        u_row = sOutRowOffset[lane]
        scale_row = Int32(0)
        if warp_idx % 4 == 0:
            scale_row = sOutRowOffset[target] >> 6
        self._fp8_epilogue_slabs(solved, sEpilogueScratch, sOutRowOffset, output_rows, valid_len,
                                 live_limit, all_tokens_live, warp_idx, lane, masked_stores, norm)
        if cutlass.const_expr(self.gated_norm_eps is not None and self.gated_norm_impl == "epilogue_smem_rows"):
            # (16-bit rings: _math_item runs it after _solve_output.)
            gated_norm.norm_smem_rows(norm[0], norm[1], output_rows, valid_len, warp_idx, lane, self.tokens,
                                        self.gated_norm_eps, self.zero_inactive_out, self.shared_row_defer)
        self._retire_item(retire[0], retire[1], False)
        if (not park) or warp_idx % 4 != pw:
            den, rate = self._fp8_u_row_rate(sUAmax, self._u_amax_quad(target))
            if warp_idx % 4 == 0:
                if g < n and target < 3 * self.tokens:
                    if all_live or target // 3 < store_limit:
                        u_scale_rows[scale_row] = self._fp8_inv_rate(den)
            if cutlass.const_expr(self.fp8_sep_forms and not self.fp8_u_item_scale):
                # (as _fp8_u_quant): constant-index rate fetches and one FMUL2 per adjacent fragment pair
                # (4k, 4k + 1) / (4k + 2, 4k + 3) x (r_2k, r_2k+1). A pair's two columns 8k + 2q, + 1 sit on the same
                # side of an even query_row (T1 / T2 / T4: 8, 8, 12), so one predicate covers both; T3's query_row 9
                # splits the pair (8, 9): per-column multiplies there.
                for k in cutlass.range_constexpr(n // 2):
                    r_even = cute.arch.shuffle_sync(rate, 8 * k, mask_and_clamp=U_RATE_SHFL_C)
                    r_odd = cute.arch.shuffle_sync(rate, 8 * k + 4, mask_and_clamp=U_RATE_SHFL_C)
                    for row in cutlass.range_constexpr(2):
                        c = 4 * k + 2 * row
                        if cutlass.const_expr(self.query_row % 2 == 0):
                            if tCcC[c][1] < self.query_row:
                                solved[c], solved[c + 1] = cute.arch.mul_packed_f32x2((solved[c], solved[c + 1]),
                                                                                      (r_even, r_odd))
                        else:
                            if tCcC[c][1] < self.query_row:
                                solved[c] = solved[c] * r_even
                            if tCcC[c + 1][1] < self.query_row:
                                solved[c + 1] = solved[c + 1] * r_odd
            else:
                for i in cutlass.range_constexpr(n):
                    r_i = rate if cutlass.const_expr(self.fp8_u_item_scale) else cute.arch.shuffle_sync(rate, 4 * i + q)
                    c = 4 * (i // 2) + i % 2
                    # A U column's mixed-tile partners (query columns of the compact panel) are other columns: untouched.
                    if tCcC[c][1] < self.query_row:
                        solved[c] = solved[c] * r_i
                        solved[c + 2] = solved[c + 2] * r_i
            # The codes through the row-pair transpose (as the wide panel): lane L < 3T stores the warp's 16 B of row L.
            self._fp8_u_store_rowpair(solved, ring_rows, sEpilogueScratch, sOutRowOffset, warp_idx, lane, store_limit,
                                      all_live, row_offset=u_row)
            if park and warp_idx % 4 == hw:
                # Warp 2's dv slice (dv 32..47) of U row L = lane: the rate of target L (lane 4 g' + q' with
                # 8 (g' // 2) + 2 q' + g' % 2 = L), y = fl(x r), RN codes, one STG.128 at byte 32 of the row.
                if cutlass.const_expr(self.fp8_u_item_scale):
                    r_row = rate
                else:
                    r_row = cute.arch.shuffle_sync(rate, 4 * (2 * (lane // 8) + lane % 2) + (lane % 8) // 2)
                if lane < 3 * self.tokens:
                    if all_live or lane // 3 < store_limit:
                        x = cute.make_rmem_tensor((16,), Float32)
                        slot_address = w2_rows + (lane ^ ((lane >> 1) & 1)) * 64
                        f32x4 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
                        for k in cutlass.range_constexpr(4):
                            cute.copy(f32x4, cute.make_tensor(cute.make_ptr(Float32, slot_address + 16 * k,
                                                                            cute.AddressSpace.smem, assumed_align=16),
                                                              cute.make_layout(4)),
                                      cute.make_tensor(x.iterator + 4 * k, cute.make_layout(4)))
                        codes = [pack_e4m3_rowpair_rn(x[4 * w] * r_row, x[4 * w + 1] * r_row, x[4 * w + 2] * r_row,
                                                      x[4 * w + 3] * r_row) for w in range(4)]
                        gstore((ring_rows.iterator + u_row + 16 * pw).toint(), codes)

    @cute.jit
    def _fp8_u_xpose_read(self, address, lanes: cutlass.Constexpr):
        """this lane's 16 / lanes FP32 values of its transposed U row (one 128-bit LDS per 4 values) and
        their max.abs (FMNMX3 tree). Value 2 i is dv a + i, value 2 i + 1 is dv a + 8 + i (a = sub 8 / lanes: the
        row's 8-B slots hold the dv pairs (s, s + 8))."""
        nv = 16 // lanes
        v = cute.make_rmem_tensor((nv,), Float32)
        cute.autovec_copy(cute.make_tensor(cute.make_ptr(Float32, address, cute.AddressSpace.smem, assumed_align=16),
                                           cute.make_layout(nv)), v)
        a = self._fp8_amax_tree(v, nv)
        return v, a

    @cute.jit
    def _fp8_u_scaled(self, v, rate, nv: cutlass.Constexpr):
        """y = fl(x r) of nv FP32 values v, one FMUL2 per pair (the U quantizer's products)."""
        y = cute.make_rmem_tensor((nv,), Float32)
        for k in cutlass.range_constexpr(nv // 2):
            y[2 * k], y[2 * k + 1] = cute.arch.mul_packed_f32x2((v[2 * k], v[2 * k + 1]), (rate, rate))
        return y

    @cute.jit
    def _fp8_u_xpose_store(self, v, rate, address, sub, live, lanes: cutlass.Constexpr):
        """y = fl(x r) (FMUL2) of this lane's values (_fp8_u_xpose_read's order) and their RN codes to the
        U ring at byte `address` (the row's 16-B warp slice): lanes 1: one STG.128; 2 (dv a..a + 3 and a + 8..a + 11,
        a = 4 sub): two STG.32; 4 (dv a, a + 1 and a + 8, a + 9, a = 2 sub): two STG.. Only if `live`."""
        nv = 16 // lanes
        y = self._fp8_u_scaled(v, rate, nv)
        if cutlass.const_expr(lanes == 1):
            def dv(d):
                return y[2 * d] if d < 8 else y[2 * (d - 8) + 1]
            codes = [pack_e4m3_rowpair_rn(dv(4 * w), dv(4 * w + 1), dv(4 * w + 2), dv(4 * w + 3)) for w in range(4)]
            if live:
                gstore(address, codes)
        elif cutlass.const_expr(lanes == 2):
            lo = pack_e4m3_rowpair_rn(y[0], y[2], y[4], y[6])
            hi = pack_e4m3_rowpair_rn(y[1], y[3], y[5], y[7])
            if live:
                gstore(address + 4 * sub, [lo])
                gstore(address + 8 + 4 * sub, [hi])
        else:
            lo = pack_e4m3x2_rn(y[0], y[2])
            hi = pack_e4m3x2_rn(y[1], y[3])
            if live:
                cute.make_tensor(cute.make_ptr(cutlass.Uint16, address + 2 * sub, cute.AddressSpace.gmem,
                                               assumed_align=2), cute.make_layout(1))[0] = cutlass.Uint16(lo)
                cute.make_tensor(cute.make_ptr(cutlass.Uint16, address + 8 + 2 * sub, cute.AddressSpace.gmem,
                                               assumed_align=2), cute.make_layout(1))[0] = cutlass.Uint16(hi)

    @cute.jit
    def _fp8_u_dv_store(self, v, rate, address, live, nv: cutlass.Constexpr):
        """y = fl(x r) (FMUL2) of a lane's nv consecutive-dv values v and their RN codes (dv order) as one
        STG.32 / .64 / .128 (nv = 4 / 8 / 16) at byte `address`, only if `live`."""
        y = self._fp8_u_scaled(v, rate, nv)
        codes = [pack_e4m3_rowpair_rn(y[4 * k], y[4 * k + 1], y[4 * k + 2], y[4 * k + 3]) for k in range(nv // 4)]
        if live:
            gstore(address, codes)

    @cute.jit
    def _fp8_u_tail_dv(self, solved, sEpilogueScratch, sOutRowOffset, ring_rows, output_rows, valid_len,
                       live_limit, all_tokens_live, warp_idx, lane, masked_stores: cutlass.Constexpr, norm, sUAmax,
                       u_scale_rows, retire, u_scale_delta=None):
        """float8_e4m3fn U ring, compact panel (T <= 4), transpose-first with dv-order rows (the same values and bytes as
        the row-order transpose tail: den = max(amax, 448 2^-117) over each U row's 64 values,
        r = 448 / den, y = fl(x r), RN codes, scale den / 448 for live rows).
        (1) Before the retire: thread (g, q) holds, per U tile t, (dv g, g + 8) x (targets 8 t + 2 q + j) as
        solved[4 t + j], solved[4 t + 2 + j]. Each value goes by STS.32 to target 8 t + 2 q + j's 64-B physical row
        8 t + 2 q + (j ^ (q >> 1)), word (dv) ^ 8 (q & 1) ^ 4 x (x = q & 1 at P = 2, else 0): the byte address is
        512 t + (a0 ^ (64 j + 32 c)) for dv g + 8 c, a0 = rows + 160 q + 4 (g ^ 4 x) (rows is 128-B aligned), and
        the 32 lanes of each STS.32 hit 32 distinct banks. Rows < 12 only (tile 1 at T3 / T4: q < 2). Warps 0..3 use
        UW bytes 768 w (dead between _build_d and the retire: W1 restages UW bytes 0..3071 only after the retire);
        with a parked warp 2 (separate GDP) warp 2 uses its park, UW bytes 3328..4095, which survives the retire for
        W2_HELPER.
        sync_warp; P = _fp8_u_xpose_lanes lanes per U row:
        - P = 4 (T1 / T2, 8 rows), FP8_U_DV_ROWS80 (default): the rows are 80 B apart instead (target r at byte
          80 r, dv d at 4 d: 640 B of the warp's 768; the writer's addresses are a0 = rows + 160 q + 4 g plus
          immediates 80 j + 32 c, and each STS.32 still hits 32 distinct banks: 8 q + g + const); lane L reads dv block
          L >> 3 of target L & 7 (LDS.128 at rows + 80 (L & 7) + 16 (L >> 3): 8 consecutive rows per quarter-warp,
          conflict-free), butterfly xor 8, 16.
        - P = 4 without FP8_U_DV_ROWS80 (64-B rows): lane L reads physical chunk L (LDS.128 at rows + 16 L; the warp
          reads its 512 B contiguously): physical row L >> 2 = target r = (L >> 2) ^ ((L >> 4) & 1), logical dv block
          (L & 3) ^ ((L >> 2) & 2) (dv 4 b .. 4 b + 3, in order).
        - P = 2 (T3 / T4, 12 rows): lane L reads physical 32-B pair m = min(L, 23) (lanes 24..31 duplicate lane 23:
          same values to the same addresses, and m & 1 = 1 keeps them off sUAmax and the scale): its chunks
          x, x ^ 1 (x = (m >> 2) & 1) by two LDS.128 at rows + 32 m + 16 x and that ^ 16 (each quarter-warp reads
          8 distinct 16-B bank groups): target r = p ^ ((p >> 2) & 1) (p = m >> 1), logical half (m & 1) ^ x (dv
          8 h .. 8 h + 7, in order).
        FMNMX3 tree, log2 P butterfly SHFLs (the row's lanes are an aligned group), the group's first lane writes
        sUAmax[r][warp]; each lane reads its row's ring offset sOutRowOffset[r] (warp 2 / W0 rewrite it at the next
        item's start).
        (2) The query rows / gated norm (_fp8_epilogue_slabs; epilogue_smem_rows: norm_smem_rows), then the item's retire,
        which publishes the partials and warp 2's rows.
        (3) After it (warps 0, 1, 3; warp 2 too with fp8_w2_self_tail, else it goes on to the next item's gate
        tables): the row's 4 partials (one LDS.128), den, r, warp 0's scale store (group-first lanes), y = fl(x r) and
        the codes (dv order: one STG.32 / STG.64) into the warp's 16-B slice of U row r; W2_HELPER then re-reads warp
        2's values (same physical offsets in its park) and stores them at byte 32. Lifetimes across the retire as
        _fp8_u_tail (sUAmax UW 3072..3327, park UW 3328..4095; every later write follows the next item's
        staging_done)."""
        rows = 3 * self.tokens
        u_tiles = (rows + 7) // 8
        written = 8 if u_tiles == 1 else 12
        lanes = self._fp8_u_xpose_lanes()
        nv = 16 // lanes
        epi_read = self._fp8_u_dv_shared_row_fused()
        direct = self._fp8_query_direct(norm)
        q_remap = direct and self.query_row != 3 * self.tokens
        q_scratch = direct and 3 * self.tokens + self.tokens > (8 if (3 * self.tokens + 7) // 8 == 1 else 12)
        store_limit = valid_len if masked_stores else live_limit
        all_live = (not masked_stores) and all_tokens_live
        w = warp_idx % 4
        g = lane // 4
        q = lane % 4
        park = not self.fp8_w2_self_tail
        uw = Int32(sEpilogueScratch.iterator.toint()) - 4096
        w2_rows = uw + 3328
        pw, hw = self._park_w(), self._helper_w()
        if cutlass.const_expr(park):
            rows_base = sel(w == pw, w2_rows, uw + w * 768, Int32)
        else:
            rows_base = uw + w * 768
        if cutlass.const_expr(lanes == 2):
            a0 = rows_base + q * 160 + ((lane ^ (lane << 4)) & 0x1C)
        else:
            a0 = rows_base + q * 160 + (lane & 0x1C)
        if cutlass.const_expr(q_scratch):
            # (T4): rows 12..15 (byte offsets 768..1023 of the layout) in the warp's epilogue scratch.
            scratch_hi = uw + 4096 + 512 * w - 768
        for t in cutlass.range_constexpr(u_tiles):
            for j in cutlass.range_constexpr(2):
                for c in cutlass.range_constexpr(2):
                    if cutlass.const_expr(lanes == 4 and self.FP8_U_DV_ROWS80):
                        # 80-B rows (T1 / T2): target 2 q + j at byte 80 (2 q + j), dv d at 4 d: immediates only.
                        address = a0 + (80 * j + 32 * c)
                    else:
                        k = 64 * j + 32 * c
                        address = (a0 ^ k) if k else a0
                    dst = cute.make_tensor(cute.make_ptr(Float32, address + 512 * t, cute.AddressSpace.smem,
                                                         assumed_align=4), cute.make_layout(1))
                    if cutlass.const_expr(direct and lanes == 4):
                        # the padding targets 3T..7 are not written (their rows take the queries below).
                        if 2 * q + j < rows:
                            dst[0] = solved[4 * t + j + 2 * c]
                    elif cutlass.const_expr(q_scratch and t == 1):
                        # (T4): lanes q >= 2 hold the queries (targets 12..15): into the scratch rows.
                        cute.make_tensor(cute.make_ptr(Float32, address + sel(q < 2, Int32(512), scratch_hi - rows_base + 512,
                                                                              Int32),
                                                       cute.AddressSpace.smem, assumed_align=4),
                                         cute.make_layout(1))[0] = solved[4 * t + j + 2 * c]
                    elif cutlass.const_expr(8 * t + 7 < written):
                        dst[0] = solved[4 * t + j + 2 * c]
                    else:
                        if 2 * q < written - 8 * t:
                            dst[0] = solved[4 * t + j + 2 * c]
        if cutlass.const_expr(direct and lanes == 4):
            # (T1 / T2, 80-B rows): query token k (tile 1 target 8 + k: lanes q = 0, solved[4 + k + 2 c] =
            # dv g + 8 c) into row 3T + k, dv d at word d, like a U row.
            if q == 0:
                for qk in cutlass.range_constexpr(self.tokens):
                    for c in cutlass.range_constexpr(2):
                        cute.make_tensor(cute.make_ptr(Float32, a0 + (80 * (rows + qk) + 32 * c), cute.AddressSpace.smem,
                                                       assumed_align=4), cute.make_layout(1))[0] = solved[4 + qk + 2 * c]
        cute.arch.sync_warp()
        if cutlass.const_expr(lanes == 4 and self.FP8_U_DV_ROWS80):
            # 80-B rows: lane L reads dv block L >> 3 of target L & 7 (each quarter-warp reads 8 consecutive rows at
            # the 80-B stride: 8 distinct 16-B bank groups); the row's lanes are L & 7 + 8 k (butterfly xor 8, 16).
            r = lane & 7
            read0 = r * 80 + (lane >> 3) * 16
            first = lane < 8
            dv_off = (lane >> 3) * 4
        elif cutlass.const_expr(lanes == 4):
            read0 = lane * 16
            first = (lane & 3) == 0
            r = (lane >> 2) ^ ((lane >> 4) & 1)
            dv_off = ((lane & 3) ^ ((lane >> 2) & 2)) * 4
        else:
            if cutlass.const_expr(q_scratch):
                m = lane      # (T4): lanes 24..31 read the query rows 12..15
            else:
                m = sel(lane < 23, lane, Int32(23), Int32)
            read0 = m * 32 + ((m << 2) & 16)
            first = (m & 1) == 0
            p = m >> 1
            r = p ^ ((p >> 2) & 1)
            dv_off = ((m ^ (m >> 2)) & 1) * 8
        v = cute.make_rmem_tensor((nv,), Float32)
        if cutlass.const_expr(q_scratch):
            rd = read0 + sel(lane < 24, rows_base, scratch_hi, Int32)
        else:
            rd = rows_base + read0
        for i in cutlass.range_constexpr(nv // 4):
            src = (rd ^ 16) if i else rd
            cute.autovec_copy(cute.make_tensor(cute.make_ptr(Float32, src, cute.AddressSpace.smem, assumed_align=16),
                                               cute.make_layout(4)),
                              cute.make_tensor(v.iterator + 4 * i, cute.make_layout(4)))
        if cutlass.const_expr(epi_read):
            # the query epilogue + epilogue_smem_rows norm here, hiding the LDS latency; the amax tree, the
            # butterfly and the partial's STS follow just before the retire.
            if cutlass.const_expr(direct):
                # the query rows from their reader lanes (epilogue_smem_rows: into SC).
                self._fp8_query_put([pack_bf16x2(v[2 * i], v[2 * i + 1]) for i in range(nv // 2)], r >= rows,
                                    r - rows, Int32(0), w * 16 + dv_off, output_rows, valid_len, live_limit,
                                    all_tokens_live, masked_stores, norm)
            else:
                self._fp8_epilogue_slabs(solved, sEpilogueScratch, sOutRowOffset, output_rows, valid_len,
                                         live_limit, all_tokens_live, warp_idx, lane, masked_stores, norm)
            if cutlass.const_expr(self.gated_norm_eps is not None and self.gated_norm_impl == "epilogue_smem_rows"):
                gated_norm.norm_smem_rows(norm[0], norm[1], output_rows, valid_len, warp_idx, lane, self.tokens,
                                            self.gated_norm_eps, self.zero_inactive_out, self.shared_row_defer)
        row_early = self.tokens in self.FP8_U_DV_ROW_EARLY_T and lanes == 2 and not self.smem_conv
        if cutlass.const_expr(row_early):
            # the row's ring offset right after the transposed LDS (it fills their latency ahead of
            # the FMNMX3 tree instead of trailing the partial's STS).
            u_row = sOutRowOffset[r]
        a = self._fp8_amax_tree(v, nv)
        if cutlass.const_expr(lanes == 4 and self.FP8_U_DV_ROWS80):
            for level in cutlass.range_constexpr(3, 5):
                a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=1 << level))
        else:
            for level in cutlass.range_constexpr(5):
                if cutlass.const_expr((1 << level) < lanes):
                    a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=1 << level))
        if first & (r < rows):
            sUAmax[r * 4 + w] = a
        if cutlass.const_expr(not row_early):
            if cutlass.const_expr(q_remap):
                # (T1 / T2): rows 3T + k hold query targets query_row + k.
                u_row = sOutRowOffset[sel(r < rows, r, r + (self.query_row - rows), Int32)]
            else:
                u_row = sOutRowOffset[r]
        if cutlass.const_expr(direct and not epi_read):
            # the query rows (rows 3T .. 3T + T - 1) from their reader lanes: nv consecutive dv, BF16.
            token = r - rows
            self._fp8_query_put([pack_bf16x2(v[2 * i], v[2 * i + 1]) for i in range(nv // 2)],
                                (r >= rows) & (r < rows + self.tokens), token, u_row, w * 16 + dv_off, output_rows,
                                valid_len, live_limit, all_tokens_live, masked_stores, norm)
            if cutlass.const_expr(self.gated_norm_eps is not None and self.gated_norm_impl == "epilogue_smem_rows"):
                gated_norm.norm_smem_rows(norm[0], norm[1], output_rows, valid_len, warp_idx, lane, self.tokens,
                                            self.gated_norm_eps, self.zero_inactive_out, self.shared_row_defer)
        elif cutlass.const_expr(not epi_read and not direct):
            self._fp8_epilogue_slabs(solved, sEpilogueScratch, sOutRowOffset, output_rows, valid_len,
                                     live_limit, all_tokens_live, warp_idx, lane, masked_stores, norm)
            if cutlass.const_expr(self.gated_norm_eps is not None and self.gated_norm_impl == "epilogue_smem_rows"):
                gated_norm.norm_smem_rows(norm[0], norm[1], output_rows, valid_len, warp_idx, lane, self.tokens,
                                            self.gated_norm_eps, self.zero_inactive_out, self.shared_row_defer)
        self._retire_item(retire[0], retire[1], False)
        if (not park) or w != pw:
            den, rate = self._fp8_u_row_rate(sUAmax, r * 16, True)
            if cutlass.const_expr(all_live):
                live = r < rows
            else:
                live = (r < rows) & (r < 3 * store_limit)
            if cutlass.const_expr(u_scale_delta is None):
                if w == 0:
                    if live & first:
                        u_scale_rows[u_row >> 6] = self._fp8_inv_rate(den)
                ring = ring_rows.iterator.toint() + Int64(u_row + (w * 16 + dv_off))
            else:
                ring = ring_rows.iterator.toint() + Int64(u_row + (w * 16 + dv_off))
                if cutlass.const_expr(not (park and self.FP8_U_SCALE_HELPER)):
                    if w == 0:
                        if live & first:
                            self._fp8_u_scale_put(u_scale_rows, u_scale_delta, u_row, ring, 0, self._fp8_inv_rate(den))
            self._fp8_u_dv_store(v, rate, ring, live, nv)
            if park and w == hw:
                # Warp 2's dv slice (dv 32..47) of the same U row: its parked values (same physical offsets), the
                # same rate, byte 32 - 16 W2_HELPER further.
                v2 = cute.make_rmem_tensor((nv,), Float32)
                if cutlass.const_expr(q_scratch):
                    # lanes 24..31 (query rows, never live) re-read their own scratch, not past the park.
                    rd2 = sel(lane < 24, w2_rows + read0, rd, Int32)
                else:
                    rd2 = w2_rows + read0
                for i in cutlass.range_constexpr(nv // 4):
                    src = (rd2 ^ 16) if i else rd2
                    cute.autovec_copy(cute.make_tensor(cute.make_ptr(Float32, src, cute.AddressSpace.smem,
                                                                     assumed_align=16), cute.make_layout(4)),
                                      cute.make_tensor(v2.iterator + 4 * i, cute.make_layout(4)))
                self._fp8_u_dv_store(v2, rate, ring + (16 * pw - 16 * hw), live, nv)
                if cutlass.const_expr(u_scale_delta is not None and self.FP8_U_SCALE_HELPER):
                    if live & first:
                        self._fp8_u_scale_put(u_scale_rows, u_scale_delta, u_row, ring, hw,
                                              self._fp8_inv_rate(den))

    @cute.jit
    def _store_u_codes(self, ring_rows, row_offset, words):
        """float8_e4m3fn U ring: one storing lane's 8 codes (words: 4 scratch words, one code in each 16-bit half's low
        byte) as 8 B at byte offset row_offset of the U ring's (slot, head) view."""
        packed = [prmt(words[2 * k], words[2 * k + 1], 0x6420) for k in range(2)]
        gstore((ring_rows.iterator + row_offset).toint(), packed)

    @cute.jit
    def _norm_query_rows(self, norm, sEpilogueScratch, sOutRowOffset, output_rows, live_limit, warp_idx, lane,
                         copy128):
        """The gated RMSNorm's part of the last epilogue slab (gated_norm.py): after named barrier NBAR_NORM (all 128
        math threads; every math warp's scratch holds its 16 values of the slab's targets), math warp m = warp % 4 <
        ceil(T / 4) normalizes tokens 4 m .. 4 m + 3 (lane: token 4 m + lane // 8, values 8 j .. 8 j + 7, j = lane % 8,
        from warp j // 2's scratch, segment j % 2) and stores them to out; tokens in [live_limit, T) get +0
        (zero_inactive_out) or nothing. With norm_spread, _norm_query_rows_spread does this with 16 lanes per token.
        The scratch, and (fused: W0's _gate_tables) sOutRowOffset, are next written after the item's retire barrier
        (fused T >= 5 racecheck write-after-read on the query entries: a false positive, see _retire_item)."""
        named_barrier_sync(gated_norm.NBAR_NORM, 128)
        first_target = 16 * ((self.panel_targets + 15) // 16 - 1)
        if cutlass.const_expr(self.norm_spread):
            self._norm_query_rows_spread(norm, sEpilogueScratch, sOutRowOffset, output_rows, live_limit, warp_idx,
                                         lane, first_target)
        elif (warp_idx % 4) * 4 < self.tokens:
            token = (warp_idx % 4) * 4 + lane // 8
            j = lane % 8
            target = self.query_row + sel(token < self.tokens, token, self.tokens - 1, Int32)
            words = cute.make_rmem_tensor((4,), Uint32)
            if cutlass.const_expr(self.smem_conv and self.state_fp8 and self.tokens in self.NORM_UADDR_FUSED_T
                                  if self.fp8_norm_uaddr_knob is None else bool(self.fp8_norm_uaddr_knob)):
                # NORM_UADDR_FUSED_T: the 8-lane scratch read by unsigned address math (as the spread form).
                offset = Uint32(target - first_target) * Uint32(16) + Uint32(8 * (j % 2))
                offset = offset ^ ((offset >> Uint32(3)) & Uint32(8))
                src = cute.make_ptr(Uint32, Int32(sEpilogueScratch.iterator.toint()) + (j // 2) * 512
                                    + Int32(offset) * 2, cute.AddressSpace.smem, assumed_align=16)
                cute.copy(copy128, cute.make_tensor(src, cute.make_layout(4)), words)
            else:
                scratch = cute.make_tensor(sEpilogueScratch.iterator + (j // 2) * 256,
                    cute.make_composed_layout(cute.make_swizzle(1, 3, 3), 0,
                        cute.make_layout((16, 16), stride=(1, 16))))
                source = cute.local_tile(scratch[None, target - first_target], (8,), (j % 2,))
                source = cute.make_tensor(assumed16(source.iterator), source.layout)
                cute.copy(copy128, cute.recast_tensor(source, Uint32), words)
            normed = gated_norm.normalize(words, gated_norm.gate(norm), self.gated_norm_eps)
            if token < self.tokens:
                output = cute.make_tensor(assumed16(output_rows.iterator + sOutRowOffset[target] + j * 8),
                                          cute.make_layout(8))
                if token < live_limit:
                    cute.copy(copy128, normed, cute.recast_tensor(output, Uint32))
                else:
                    if cutlass.const_expr(self.zero_inactive_out):
                        normed.fill(0)
                        cute.copy(copy128, normed, cute.recast_tensor(output, Uint32))

    @cute.jit
    def _norm_spread_warp(self, warp_idx):
        """The spread norm's warp index (only warp_idx % 4 is used): warp_idx & 3 at UNSIGNED_WARP_T (an unsigned
        remainder) in the separate float8_e4m3fn GDP, else warp_idx. (not the fused kernel's spread norm
        (FP8_FUSED_NORM_SPREAD_T), which keeps the signed form it was measured with.)"""
        w = warp_idx
        if cutlass.const_expr(self.state_fp8 and not self.smem_conv and self.tokens in self.UNSIGNED_WARP_T):
            w = Int32(Uint32(w) & Uint32(3))
        return w

    @cute.jit
    def _norm_query_rows_spread(self, norm, sEpilogueScratch, sOutRowOffset, output_rows, live_limit, warp_idx, lane,
                                first_target):
        """norm_spread: _norm_query_rows with 16 lanes per token (gated_norm.normalize4): math warp m < ceil(T
        / 2) normalizes tokens 2 m, 2 m + 1; lane: token 2 m + lane // 16, values 4 j .. 4 j + 3, j = lane % 16, from
        warp j // 4's scratch (4-value segment j % 4)."""
        copy64 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=64)
        warp_idx = self._norm_spread_warp(warp_idx)
        if (warp_idx % 4) * 2 < self.tokens:
            token = (warp_idx % 4) * 2 + lane // 16
            j = lane % 16
            target = self.query_row + sel(token < self.tokens, token, self.tokens - 1, Int32)
            words = cute.make_rmem_tensor((2,), Uint32)
            if cutlass.const_expr(self.state_fp8 and (self.tokens in self.NORM_SPREAD_UADDR_T
                                                      if self.fp8_norm_uaddr_knob is None
                                                      else bool(self.fp8_norm_uaddr_knob))):
                # the same scratch element by unsigned address math (Swizzle<1, 3, 3> on the element offset
                # 16 column + 4 (j % 4)); the DSL's signed column form costs ~4..8 more instructions per warp.
                offset = Uint32(target - first_target) * Uint32(16) + Uint32(4 * (j % 4))
                offset = offset ^ ((offset >> Uint32(3)) & Uint32(8))
                src = cute.make_ptr(Uint32, Int32(sEpilogueScratch.iterator.toint()) + (j // 4) * 512
                                    + Int32(offset) * 2, cute.AddressSpace.smem, assumed_align=8)
                cute.copy(copy64, cute.make_tensor(src, cute.make_layout(2)), words)
            else:
                scratch = cute.make_tensor(sEpilogueScratch.iterator + (j // 4) * 256,
                    cute.make_composed_layout(cute.make_swizzle(1, 3, 3), 0,
                        cute.make_layout((16, 16), stride=(1, 16))))
                source = cute.local_tile(scratch[None, target - first_target], (4,), (j % 4,))
                source = cute.make_tensor(cute.make_ptr(source.iterator.dtype, source.iterator.toint(),
                                                        source.iterator.memspace, assumed_align=8), source.layout)
                cute.copy(copy64, cute.recast_tensor(source, Uint32), words)
            normed = gated_norm.normalize4(words, gated_norm.gate4(norm), self.gated_norm_eps)
            if token < self.tokens:
                address = (output_rows.iterator + sOutRowOffset[target] + j * 4).toint()
                output = cute.make_tensor(cute.make_ptr(Uint32, address, cute.AddressSpace.gmem, assumed_align=8),
                                          cute.make_layout(2))
                if token < live_limit:
                    cute.copy(copy64, normed, output)
                else:
                    if cutlass.const_expr(self.zero_inactive_out):
                        normed.fill(0)
                        cute.copy(copy64, normed, output)

    @cute.jit
    def _solve_compact(self, tiled_mma_solve, tiled_mma_panel, tiled_copy_panel, thr_copy_panel, tCrPanel, sPanel,
                       tCrA, tCrB, solved, tile_acc, tCcC, lane, target_tiles: cutlass.Constexpr):
        """The compact panel's solve (3T <= 15: two k8 source blocks). U0 = RHS0 x I0 on tile 0; tiles >= 1 += U0 x
        P(block 0) (U rows -coef, queries +coef); U1 = RHS1' x I1 on tile 1's U columns; the queries of tiles >= 1 +=
        U1 x coef(block 1), with the A operand's query / dead source columns zeroed (their panel entries are exact
        zeros, but RHS1' there is not U)."""
        query_row = self.query_row
        # T1 / T2 (query_row 8): source block 1 holds no U row (queries and padding only), so the queries take no U1
        # term and block 1 of the panel is not loaded.
        has_block1 = query_row > 8
        tCrPanel1 = tiled_mma_panel.make_fragment_B(
            tiled_mma_panel.get_slice(lane).partition_B(cute.make_identity_tensor((32, 8))).shape)
        cute.copy(tiled_copy_panel, thr_copy_panel.partition_S(cute.local_tile(sPanel, (32, 8), (0, 0))),
                  thr_copy_panel.retile(tCrPanel))
        if cutlass.const_expr(has_block1):
            cute.copy(tiled_copy_panel, thr_copy_panel.partition_S(cute.local_tile(sPanel, (32, 8), (0, 1))),
                      thr_copy_panel.retile(tCrPanel1))
        for index in cutlass.range_constexpr(4):
            tCrA[index] = Float16(solved[index])
            tile_acc[index] = Float32(0.0)
        for index in cutlass.range_constexpr(2):
            tCrB[index] = tCrPanel[index]
        cute.gemm(tiled_mma_solve, tile_acc, tCrA, tCrB, tile_acc)
        for index in cutlass.range_constexpr(4):
            solved[index] = tile_acc[index]
            tCrA[index] = Float16(tile_acc[index])
        for tile in cutlass.range_constexpr(1, target_tiles):
            for index in cutlass.range_constexpr(2):
                tCrB[index] = tCrPanel[2 * tile + index]
            for index in cutlass.range_constexpr(4):
                tile_acc[index] = solved[4 * tile + index]
            cute.gemm(tiled_mma_solve, tile_acc, tCrA, tCrB, tile_acc)
            for index in cutlass.range_constexpr(4):
                solved[4 * tile + index] = tile_acc[index]
        if cutlass.const_expr(has_block1):
            for index in cutlass.range_constexpr(4):
                tCrA[index] = Float16(solved[4 + index])
                tile_acc[index] = Float32(0.0)
            for index in cutlass.range_constexpr(2):
                tCrB[index] = tCrPanel1[2 + index]
            cute.gemm(tiled_mma_solve, tile_acc, tCrA, tCrB, tile_acc)
            u1 = cute.make_rmem_tensor((4,), Float32)
            for index in cutlass.range_constexpr(4):
                u1[index] = tile_acc[index]
                tCrA[index] = Float16(sel(tCcC[4 + index][1] < query_row, tile_acc[index], Float32(0.0), Float32))
            for tile in cutlass.range_constexpr(1, target_tiles):
                for index in cutlass.range_constexpr(2):
                    tCrB[index] = tCrPanel1[2 * tile + index]
                for index in cutlass.range_constexpr(4):
                    tile_acc[index] = solved[4 * tile + index]
                cute.gemm(tiled_mma_solve, tile_acc, tCrA, tCrB, tile_acc)
                for index in cutlass.range_constexpr(4):
                    if cutlass.const_expr(tile == 1):
                        solved[4 + index] = sel(tCcC[4 + index][1] < query_row, u1[index], tile_acc[index], Float32)
                    else:
                        solved[4 * tile + index] = tile_acc[index]

    @cute.jit
    def _item_header(self, sMailbox, cursor, num_heads: cutlass.Constexpr):
        """Per-item metadata from the shared mailbox (written one item ahead by warp 0).

        Anti-hoisting: the thread index is re-read inside the loop through a side-effecting %tid.x asm, and the
        returned opaque zero (mailbox word 4, always 0) makes the issuer's SMEM descriptor bases loop-variant, so
        ptxas keeps them out of uniform registers that would spill.
        """
        mailbox_buf = (cursor >> 2) & 1
        # Masks restore the non-negativity LLVM cannot infer, so divisions and remainders by the head count and other
        # constants stay unsigned shift / mul-hi forms.
        item = (cursor >> 3) & Int32(0x0FFFFFFF)
        if cutlass.const_expr(self._glue_form("HDR_VEC")):
            # (GLUE_HDR_VEC_*_T): words 0..3 and 4..7 of the buffer (16-B aligned rows of 8 words) by two vector LDS.
            row = Int32(sMailbox.iterator.toint()) + mailbox_buf * 32
            w03 = sload(row, 4)
            w47 = sload(row + 16, 4) if cutlass.const_expr(self.mailbox_words) else [sMailbox[MB_OPAQUE_ZERO, mailbox_buf]]
            # (make_warp_uniform: without it the words stay in vector registers and ptxas moves the item loops off the
            # uniform datapath: fused T8 BRA.U 26 -> 20, +0.13 % post at B512.)
            slot, hist_len, base, valid_len = (cute.arch.make_warp_uniform(Int32(w)) for w in w03)
            opaque_zero = Int32(w47[0])
            extra = [cute.arch.make_warp_uniform(Int32(w47[MB_EXTRA - 4 + i])) for i in range(self.mailbox_words)]
        else:
            slot = sMailbox[MB_SLOT, mailbox_buf]
            hist_len = sMailbox[MB_HIST_LEN, mailbox_buf]
            base = sMailbox[MB_BASE, mailbox_buf]
            valid_len = sMailbox[MB_VALID_LEN, mailbox_buf]
            opaque_zero = sMailbox[MB_OPAQUE_ZERO, mailbox_buf]
        if cutlass.const_expr(self._glue_form("TID_PLAIN")):
            # (GLUE_TID_PLAIN_*_T): a plain, loop-invariant %tid.x.
            tid = Int32(cute.arch.thread_idx()[0])
        else:
            # opaque, so LLVM does not hoist %tid.x out of the item loop
            tid = tid_x_opaque() & Int32(255)
        if cutlass.const_expr(not self._glue_form("HDR_VEC")):
            extra = [sMailbox[MB_EXTRA + i, mailbox_buf] for i in range(self.mailbox_words)]
        return (mailbox_buf, item, item % num_heads, item // num_heads, slot, hist_len, base, valid_len, tid,
                opaque_zero,
                *extra)

    @cute.jit
    def _gram_c_free_phase(self, cursor):
        """Parity of gram_c_free's completions before this item: it completes once per item (cursor bit 0)."""
        return cursor & 1

    def _claim_next_item(self, ctx, clc_phase, lane, mailbox_buf):
        """CLC: the next item of this CTA and its four mailbox words (_claim_next_item_gather; from the
        caller's work-table record, _claim_next_item_wt)."""
        if self.work_table in _wt.REC_FORMS:
            return self._claim_next_item_wt(ctx, clc_phase, lane, mailbox_buf)
        return self._claim_next_item_gather(ctx, clc_phase, lane, mailbox_buf)

    @cute.jit
    def _clc_claimed(self, ctx, clc_phase):
        """W0: wait for the try_cancel response (clc_mbar, parity clc_phase) and read it: a cancelled CTA's blockIdx.x
        is this CTA's next grid index; a failed cancel (nothing pending) gives the exit sentinel ITEM_END."""
        cute.arch.mbarrier_wait(ctx["clc_mbar"], clc_phase)
        claimed_item, _, _, is_claimed = cute.arch.clc_response(ctx["clc_resp"])
        next_item = sel(is_claimed != 0, claimed_item, ITEM_END, Int32)
        return next_item

    @cute.jit
    def _claim_next_item_wt(self, ctx, clc_phase, lane, mailbox_buf):
        """ rec form of _claim_next_item: the caller's work-table record of the claimed rank (one or two 16-B
        global loads) gives the item and every mailbox word, already in the kernel's form (no metadata gathers, no ring
        arithmetic). Same values."""
        num_items = ctx["num_items"]
        sMailbox = ctx["sMailbox"]
        next_item = self._clc_claimed(ctx, clc_phase)
        next_item, rec = self._wt_map(ctx, next_item)
        if lane == 0:
            sMailbox[5, 1 - mailbox_buf] = next_item
        live = next_item < num_items
        next_slot = sel(live, rec[1], Int32(-1), Int32)
        next_hist_len = sel(live, rec[2] & Int32(0xFFFF), Int32(0), Int32)
        next_base = sel(live, rec[3], Int32(0), Int32)
        next_valid_len = sel(live, rec[2] >> 16, Int32(0), Int32)
        if cutlass.const_expr(self.mailbox_words):
            next_conv_line = sel(live, rec[4], Int32(0), Int32)
            next_conv_pos = sel(live, self._wt_conv_word(rec[5]), Int32(0), Int32)
            if live:
                self._prefetch_next_conv_prefix(ctx, next_item, next_slot, next_conv_line, next_conv_pos, lane)
            if lane == 0:
                sMailbox[6, 1 - mailbox_buf] = next_conv_line
                sMailbox[7, 1 - mailbox_buf] = next_conv_pos
        return next_slot, next_hist_len, next_base, next_valid_len

    @cute.jit
    def _claim_next_item_gather(self, ctx, clc_phase, lane, mailbox_buf):
        """CLC: the next item of this CTA from the try_cancel response (issued at the top of this item; clc_phase =
        W0's clc_mbar parity), published in mailbox word 5 of the other buffer, plus its four metadata words (W0 writes
        them to the mailbox at the end of the item); with mailbox_words, also its conv-state line and conv position
        ring_start + P (words 6, 7, written here). ITEM_END is the exit sentinel."""
        num_heads = ctx["num_heads"]
        # A local alias: a subscript store through the ctx dict inside a dynamic `if` would make
        # the DSL yield (and rebind) every ctx entry out of that region.
        sMailbox = ctx["sMailbox"]
        # Every W0 lane waits for the response of the try_cancel that lane 0 issued at the top of this item and reads
        # it: a cancelled CTA's blockIdx.x is this CTA's next item; a failed cancel (nothing pending) gives the exit
        # sentinel.
        next_item = self._clc_claimed(ctx, clc_phase)
        next_item, mapped_batch = self._map_claimed_pair(ctx, next_item, lane)
        if lane == 0:
            sMailbox[MB_NEXT_ITEM, 1 - mailbox_buf] = next_item
        next_slot = Int32(-1)
        next_hist_len = Int32(0)
        next_base = Int32(0)
        next_valid_len = Int32(0)
        if cutlass.const_expr(self.mailbox_words):
            next_conv_line = Int32(0)
            next_replay_pos = Int32(0)
        if next_item < ITEM_END:
            if cutlass.const_expr(mapped_batch is None):
                # next_item >= 0 here; the mask (as in _item_header) lets LLVM divide unsigned (no sign fix-ups).
                next_batch = (next_item & Int32(0x0FFFFFFF)) // num_heads
            else:
                next_batch = mapped_batch
            next_slot = Int32(ctx["state_indices"][next_batch])
            next_hist_len = Int32(ctx["hist_len"][next_batch])
            next_base = Int32(ctx["ring_start"][next_batch])
            next_valid_len = Int32(ctx["valid_len"][next_batch])
            if cutlass.const_expr(self.mailbox_words):
                next_conv_line = Int32(ctx["conv_state_indices"][next_batch])
                next_replay_pos = self._conv_mailbox_word(next_base + next_hist_len)
                self._prefetch_next_conv_prefix(ctx, next_item, next_slot, next_conv_line, next_replay_pos, lane)
            next_base = self._ring_cursor(next_base)
            if cutlass.const_expr(self.banked):
                # banked: the mailbox's base word is the history origin S * ring_bank. The replay GDP receives the
                # bank word in its `ring_start` argument, the fused kernel in its `bank_words` context slot.
                bank_word = ctx["bank_words" if self.mailbox_words else "ring_start"][next_batch]
                next_base = self._ring_origin(Int32(bank_word))
        if cutlass.const_expr(self.mailbox_words):
            # Mailbox words 6, 7: the next item's conv-state line and conv position. racecheck flags read-after-write /
            # write-after-read on these stores against the other roles' header reads, ordered by the per-item retire;
            # false positive, see RACECHECK NOTE.
            if lane == 0:
                sMailbox[MB_CONV_LINE, 1 - mailbox_buf] = next_conv_line
                sMailbox[MB_REPLAY_POS, 1 - mailbox_buf] = next_replay_pos
        return next_slot, next_hist_len, next_base, next_valid_len

    # the caller-built work table (None: absent, the in-kernel order / metadata gathers; "perm": an int32 [B]
    # flush-first request permutation copied into the path-order table; "rec" / "rec_aos": int32 [8, B] / [B, 8] records
    # in claim (rank) order, work_table.WT_* words). Set by the kernels from the table's shape; float8_e4m3fn only.
    work_table = None

    def _wt_load(self, ctx, rank):
        """the record of `rank` as Int32 words 0..3 (with mailbox_words, 0..5): "rec" ([8, B]) one 4-B global load per
        word, "rec_aos" ([B, 8]) one / two 16-B global loads."""
        if self.work_table == "rec":
            table = ctx["work_table"]
            return tuple(Int32(table[w, rank]) for w in range(6 if self.mailbox_words else 4))
        address = ctx["work_table"].iterator.toint() + Int64(rank) * 32
        words = _gload(address, 4)
        if cutlass.const_expr(self.mailbox_words):
            words = words + _gload(address + 16, 4)
        return tuple(Int32(w) for w in words)

    @cute.jit
    def _wt_map(self, ctx, index):
        """ rec: (item, record) of grid index `index`: rank index // H (unsigned divide by the constant H), the
        record's request, head index % H. index >= items: (index, the record of rank 0) (the exit sentinel; the
        caller discards the words)."""
        H = ctx["num_heads"]
        live = index < ctx["num_items"]
        idx = sel(live, index, Int32(0), Int32)
        rank = Int32(Uint32(idx) // Uint32(H))
        rec = self._wt_load(ctx, rank)
        return sel(live, rec[0] * H + (idx - rank * H), index, Int32), rec

    def _map_claimed_pair(self, ctx, next_item, lane):
        """_claim_next_item / _claim_issue hook: (the item a claimed grid index stands for, its batch or None) (here
        (the index itself, None): the batch is item // H; the float8_e4m3fn path orders map the index: the fused
        kernel's gives the batch too, the separate GDP's (gdp.py) None). An item >= num_items stays the exit
        sentinel."""
        return next_item, None

    def _prefetch_next_conv_prefix(self, ctx, next_item, next_slot, conv_line, replay_pos, lane):
        """_claim_next_item hook (mailbox_words): the fused kernel's next-item conv-prefix L2 hint; nothing here."""
        return

    def _conv_mailbox_word(self, conv_pos):
        """_claim_next_item hook (mailbox_words): mailbox word 7 from conv_pos = base + hist_len (here conv_pos itself;
        the fused float8_e4m3fn kernel stores its x_0 conv-state row instead)."""
        return conv_pos

    def _wt_conv_word(self, row0):
        """rec claim hook (mailbox_words): mailbox word 7 from the record's WT_ROW0, the x_0 conv-state row
        ((base + hist_len) mod R_c + 3) mod R_c. Here the word itself; the fused kernel maps it to its own
        `_conv_mailbox_word` form (deferred wrapping keeps the row unwrapped)."""
        return row0

    def _fp8_scale_target_gates(self, ctx, tid):
        """smem_conv float8_e4m3fn hook (math warps): sTargetGate[row] x= sXScale[row] on the conv's rows; the fused
        kernel supplies it."""
        raise NotImplementedError

    def _store_new_k_scales(self, ctx, slot, head_idx, base, hist_len, valid_len):
        """smem_conv float8_e4m3fn hook (W0): the window's K-row scales to k_scale; the fused kernel supplies it."""
        raise NotImplementedError

    def _claim_issue(self, ctx, clc_phase, lane, mailbox_buf):
        """claim_split first half (_claim_issue_gather; rec: _claim_issue_wt)."""
        if self.work_table in _wt.REC_FORMS:
            return self._claim_issue_wt(ctx, clc_phase, lane, mailbox_buf)
        return self._claim_issue_gather(ctx, clc_phase, lane, mailbox_buf)

    @cute.jit
    def _claim_issue_wt(self, ctx, clc_phase, lane, mailbox_buf):
        """ rec form of _claim_issue: the claimed rank's work-table record (two 16-B global loads), consumed by
        _claim_finish_wt: (item, slot, hist_len | valid_len << 16, base word, conv line, conv word)."""
        sMailbox = ctx["sMailbox"]
        next_item = self._clc_claimed(ctx, clc_phase)
        if cutlass.const_expr(self.wt_claim_defer):
            # only the record loads here (rank = index // H of a live index, rank 0 otherwise); the item
            # and word 5 in _claim_finish_wt.
            H = ctx["num_heads"]
            idx = sel(next_item < ctx["num_items"], next_item, Int32(0), Int32)
            rank = Int32(Uint32(idx) // Uint32(H))
            rec = self._wt_load(ctx, rank)
            if cutlass.const_expr(self.mailbox_words):
                return next_item, idx - rank * H, rec[0], rec[1], rec[2], rec[3], rec[4], rec[5]
            return next_item, idx - rank * H, rec[0], rec[1], rec[2], rec[3], Int32(0), Int32(0)
        next_item, rec = self._wt_map(ctx, next_item)
        if lane == 0:
            sMailbox[5, 1 - mailbox_buf] = next_item
        if cutlass.const_expr(not self.mailbox_words):
            return next_item, rec[1], rec[2], rec[3], Int32(0), Int32(0)
        return next_item, rec[1], rec[2], rec[3], rec[4], rec[5]

    @cute.jit
    def _claim_finish_wt(self, ctx, pending, lane, mailbox_buf):
        """ rec form of _claim_finish (same values)."""
        sMailbox = ctx["sMailbox"]
        if cutlass.const_expr(self.wt_claim_defer):
            index, head, request, raw_slot, raw_hl_vl, raw_base, raw_line, raw_pos = pending
            # (No finish gate (mailbox word 4 added to the record's request word / live test): at T8 35840..40960
            # items with k_after_inverse off it timed a tie at all four of its cells.)
            live = index < ctx["num_items"]
            next_item = sel(live, request * ctx["num_heads"] + head, index, Int32)
            if lane == 0:
                sMailbox[5, 1 - mailbox_buf] = next_item
        else:
            next_item, raw_slot, raw_hl_vl, raw_base, raw_line, raw_pos = pending
            live = next_item < ctx["num_items"]
        next_slot = sel(live, raw_slot, Int32(-1), Int32)
        next_hist_len = sel(live, raw_hl_vl & Int32(0xFFFF), Int32(0), Int32)
        next_valid_len = sel(live, raw_hl_vl >> 16, Int32(0), Int32)
        next_base = sel(live, raw_base, Int32(0), Int32)
        if cutlass.const_expr(self.mailbox_words):
            next_conv_line = sel(live, raw_line, Int32(0), Int32)
            next_conv_pos = sel(live, self._wt_conv_word(raw_pos), Int32(0), Int32)
            if live:
                self._prefetch_next_conv_prefix(ctx, next_item, next_slot, next_conv_line, next_conv_pos, lane)
            if lane == 0:
                sMailbox[6, 1 - mailbox_buf] = next_conv_line
                sMailbox[7, 1 - mailbox_buf] = next_conv_pos
        return next_slot, next_hist_len, next_base, next_valid_len

    @cute.jit
    def _claim_issue_gather(self, ctx, clc_phase, lane, mailbox_buf):
        """claim_split, first half of _claim_next_item: wait for the response, publish mailbox word 5 and issue the
        next item's metadata loads (no item: batch 0's, discarded later). Fused only (claim_split implies the fused
        kernel's two extra mailbox words)."""
        num_heads = ctx["num_heads"]
        sMailbox = ctx["sMailbox"]
        next_item = self._clc_claimed(ctx, clc_phase)
        next_item, mapped_batch = self._map_claimed_pair(ctx, next_item, lane)
        if lane == 0:
            sMailbox[MB_NEXT_ITEM, 1 - mailbox_buf] = next_item
        if cutlass.const_expr(mapped_batch is None):
            # The item index is >= 0; masked as in _item_header so the divide is unsigned. No item (ITEM_END): batch 0,
            # a valid row whatever B (B is a run-time value; measured as fast as the last batch at T3).
            next_batch = (sel(next_item < ITEM_END, next_item, 0, Int32) & Int32(0x0FFFFFFF)) // num_heads
        else:
            # the path order's claim hook gives the request (no second divide by H); no item: batch 0.
            next_batch = sel(next_item < ITEM_END, mapped_batch, 0, Int32)
        raw_slot = Int32(ctx["state_indices"][next_batch])
        raw_hist_len = Int32(ctx["hist_len"][next_batch])
        raw_base = Int32(ctx["ring_start"][next_batch])
        raw_valid_len = Int32(ctx["valid_len"][next_batch])
        raw_line = Int32(ctx["conv_state_indices"][next_batch])
        raw_pos = Int32(ctx["bank_words"][next_batch])
        return next_item, next_batch, raw_slot, raw_hist_len, raw_base, raw_valid_len, raw_line, raw_pos

    def _claim_finish(self, ctx, pending, lane, mailbox_buf):
        """claim_split second half (_claim_finish_gather; rec: _claim_finish_wt)."""
        if self.work_table in _wt.REC_FORMS:
            return self._claim_finish_wt(ctx, pending, lane, mailbox_buf)
        return self._claim_finish_gather(ctx, pending, lane, mailbox_buf)

    @cute.jit
    def _claim_finish_gather(self, ctx, pending, lane, mailbox_buf):
        """claim_split, second half: _claim_next_item's results from _claim_issue's loads (same values)."""
        next_item, next_batch, raw_slot, raw_hist_len, raw_base, raw_valid_len, raw_line, raw_pos = pending
        sMailbox = ctx["sMailbox"]
        live = next_item < ITEM_END
        next_slot = sel(live, raw_slot, Int32(-1), Int32)
        next_hist_len = sel(live, raw_hist_len, Int32(0), Int32)
        next_valid_len = sel(live, raw_valid_len, Int32(0), Int32)
        next_base = Int32(0)
        next_conv_line = Int32(0)
        next_replay_pos = Int32(0)
        if live:
            next_conv_line = raw_line
            next_replay_pos = self._conv_mailbox_word(raw_base + raw_hist_len)
            self._prefetch_next_conv_prefix(ctx, next_item, next_slot, next_conv_line, next_replay_pos, lane)
            next_base = self._ring_cursor(raw_base)
            if cutlass.const_expr(self.banked):
                # banked: raw_pos is the bank word, as in _claim_next_item.
                next_base = self._ring_origin(raw_pos)
        if lane == 0:
            sMailbox[MB_CONV_LINE, 1 - mailbox_buf] = next_conv_line
            sMailbox[MB_REPLAY_POS, 1 - mailbox_buf] = next_replay_pos
        return next_slot, next_hist_len, next_base, next_valid_len

    @cute.jit
    def _zero_out_rows(self, out, batch_idx, head_idx, tid):
        """A padding item (state_indices <= null_block_id) computes nothing; its T output rows are stored as +0
        (BF16), so the caller needs no zero fill of out. Math thread tid < 8 T stores 16 B: row tid // 8, segment
        tid % 8."""
        rows = out[self._row("out", out, batch_idx), None, head_idx, None]
        if tid < cute.size(rows, mode=[0]) * 8:
            segment = cute.local_tile(rows[tid // 8, None], (8,), (tid % 8,))
            zeros = cute.make_rmem_tensor((4,), Uint32)
            zeros.fill(0)
            cute.copy(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=128), zeros,
                      cute.recast_tensor(cute.make_tensor(assumed16(segment.iterator), segment.layout), Uint32))

    @cute.jit
    def _maybe_launch_dependents(self, item, num_items):
        """W0 at an item's start: griddepcontrol.launch_dependents when launch_dependents and the item is in the last
        wave (every CTA's trigger, or exit, releases the dependents; repeats are harmless). `item` is the item the CTA
        runs: with the fused FP8 kernel's path order (fused_fp8_path_order) that is the MAPPED item, not the grid index, so
        CTAs release the dependents mid-grid rather than in the last wave of the grid order (REVIEW R9:
        measured favourable, -0.65..-1.04 % at T4 standalone-norm cells vs testing the grid index)."""
        if cutlass.const_expr(self.launch_dependents and self.pdl_trigger == "wave"):
            if item + self.resident_slots >= num_items:
                cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _norm_z_l2_lines(self, ctx, batch_idx, head_idx, lane, force: cutlass.Constexpr = False):
        """norm_z_l2, W0 after its PDL wait: the item's z rows (row batch T + t, head head_idx: 64 BF16 =
        128 B, 16-B aligned) into L2 by prefetch.global.L2 (one line each): lane l < 2 T takes row l // 2 at byte
        (l % 2) x 112, i.e. the lines of the row's first and last 16-B chunks (one line twice when the row is 128-B
        aligned; z rows need not be, e.g. an in_proj slice at H20). No data is consumed. force (the fused kernel's W1,
        fused_fp8_w1_z_l2): without norm_z_l2."""
        if cutlass.const_expr((self.norm_z_l2 or force) and self.gated_norm_eps is not None):
            if lane < 2 * self.tokens:
                z = ctx["norm_z"]
                row = batch_idx * self.tokens + (lane >> 1)
                address = (z.iterator + cute.crd2idx((self._row("z", z, row), head_idx * 64), z.layout)).toint()
                prefetch_line_l2(Int64(address) + Int64((lane & 1) * 112))

    @cute.jit
    def _launch_dependents_at(self, position: cutlass.Constexpr):
        """W0 once per CTA at `position` ("last_store" / "last_end", pdl_trigger): griddepcontrol.launch_dependents
        when launch_dependents and pdl_trigger == position."""
        if cutlass.const_expr(self.launch_dependents and self.pdl_trigger == position):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _retire_item(self, item_retire, phase, proxy_fence: cutlass.Constexpr = True):
        # Every role has passed all of this item's waits and observed all of its async completions (MMA commits, TMA
        # loads, bulk store, cp.async groups, W0's Gram-C tcgen05.ld) before arriving here; the CTA barrier retires
        # every SMEM / TMEM buffer and keeps all mbarriers within one phase of every waiter.
        U.fence_before_sync()
        # proxy_fence: W0's generic reads of clc_resp (_claim_next_item) before the next item's CLC query (async
        # write). W1 and the math warps pass False: each of their generic accesses that
        # an async-proxy op of the next item could touch is fenced at its own site (SX: _zero_short_x, the fused conv's
        # publish; SS: the fold drain / operand copy; SC: d_ready, and with epilogue_smem_rows the norm's own fence after
        # its SC reads (gated_norm.norm_smem_rows); the V home: W1's old_k_ready fence (FP16 / BF16 / FP32 and FP8
        # non-flush; FP8 flush V (SKT 6144..8191, 14336..15359) is never read by an async-proxy op)); every other
        # buffer they touch is generic-only. (fused sRawV: W1 only reads it, generic loads need no fence before the next
        # raw-V TMA; its order is the r_done[1] / FP8_V_FLUSH_ORDER chain, fused.py.)
        if cutlass.const_expr(proxy_fence):
            cute.arch.fence_view_async_shared()
        # All 192 threads arrive once, including padding items. Cursor bit 2 toggles on every iteration, independently
        # of the flush / activity phases.
        if cutlass.const_expr(self.small_batch):
            cute.arch.mbarrier_arrive(item_retire)
            cute.arch.mbarrier_wait(item_retire, phase)
        else:
            # Per-item retire: named barrier 2, one barrier.cta.sync generation per loop pass (every thread passes it
            # once per pass; the blocked warps issue nothing). On multi-item CTAs racecheck flags write-after-read /
            # read-after-write between one item's per-item SMEM accesses and the next item's writes to the same words,
            # all ordered by this full-CTA sync:
            #   - the mailbox: the header and loop-tail reads -> W0's mailbox stores; W0's words 5..7 stored in
            #     _claim_next_item or _claim_finish -> the math _item_header after this sync. _claim_finish runs after
            #     inverse_ready, so only this sync orders its stores.
            #   - the epilogue scratch, which shares the flush-only old-U rows 32..47 -> W1's _stage_old_u.
            #   - fused kernel: math warp 5's sOutRowOffset reads in _solve_output -> W0's next-item sOutRowOffset
            #     stores in _gate_tables. The read falls through to this sync, and W0's store follows its own retire.
            #     (at T5, 2 lanes per U row, math warp 4's too; 0 hazards with the `mr` twin.)
            #   - fused FP8 kernel, compact panel (T <= 4): the math warps' sPanel ldmatrix (_solve_compact) -> W1's
            #     next-item V-weight cp.async into sPanel (fused._stage_v_weights) (write-after-read), and W0's
            # panel-row STS ->
            #     that cp.async (WAW); the math warps' sTargetGate / sOutRowOffset reads (_solve_output,
            #     _fp8_epilogue_slabs, _fp8_u_tail) -> W0's next-item _gate_tables stores (write-after-read). every pair
            #     is split by one generation of this sync (SASS control flow); delay probes on either side changed no
            #     output byte; with this retire as the item_retire mbarrier (probe `mr`) racecheck reports 0 hazards of
            #     any class (6 / 6 runs) where this form reports them in 5 / 6.
            #   - fused FP8 kernel, wide panel (T >= 5): math warps 4 / 5's sOutRowOffset reads of the query entries
            #     24..31 in _norm_query_rows (the epilogue gated norm; lanes 8 j + 7 report) -> W0's next-item
            #     _gate_tables stores of the same entries (write-after-read; SMEM 0xb720..0xb73f at T8 B100 H8,
            # intermittent since
            #    ). the read reaches this sync by straight-line code and W0's store follows its own retire
            #     of the next pass (SASS control flow); 4 / 40 us delays before the read changed no output byte; a
            #     re-read 2 / 20 us after this sync sees W0's next-item sTargetGate and U-row offsets, never a changed
            #     query entry (query offsets are the same for every item); with this retire as the item_retire
            #     mbarrier (probe `mr`) racecheck reports 0 hazards (3 / 3 runs) where this form reports them in 4 / 4.
            #   - FP8 compact panel, transpose-first U tail (_fp8_u_tail_dv): the math warps' transpose
            #     rows in UW bytes 0..3071 (STS.64 / LDS.128 before this sync) -> W1's next-item old-U cp.async
            #     (_stage_old_u_fp8) (write-after-read / write-after-write; seen in the fused kernel at T4 flush share
            # 0.9 in 3 / 3 runs). With the
            #     `mr` twin: 0 hazards in 3 / 3 runs (san/).
            #   - separate FP8 narrow panel at T5 (query_row 16): math warps 2 / 3 and W1 reads -> W0's
            #     next-item stores (write-after-read; SMEM 0xd600..0xd637 at T5 B160 H16 with padding rows, beside
            # barrier 11's
            #     m0 -> W0 RAW classes; not seen with the 32-target panel at the same launch). The `mr` twin leaves only
            #     the barrier-11 RAW classes, `mr` + `mt` reports 0 hazards (san/, 1 / 1 run each).
            # False positive: see RACECHECK NOTE above NBAR_RETIRE.
            named_barrier_sync(NBAR_RETIRE, 192)
        U.fence_after_sync()

    @cute.jit
    def _coefficient_panel_row(self, tiled_mma, tmem_base, lane, sPanel, sDecay, gram_c_free, gate_tables_ready,
                               gram_done, phase, sXScale=None, flush=None):
        """W0 (TMEM lanes 0..31 = Gram rows 0..31) drains Gram C, releases TMEM cols 64..95 (gram_c_free), scales its
        lane's Gram column by the decay table sDecay (-coef on U rows, causally masked +coef on query rows), packs the
        row to FP16 (cvt.rn, the solve's narrowing) into sPanel[row, 0:24], and returns the FP32 values for the
        inverse. Without column_inverse the caller has waited gram_done. With it, this lane's sDecay column and
        gate_tables_ready are acquired first and gram_done is waited here, so their latency overlaps the wait.
        float8_e4m3fn (sXScale given): the Gram is of the E4M3 codes, so source i's value is scaled by its row's scale
        times this lane's target row scale (sXScale[i] x sXScale[row], one FMUL2 per pair after the drain) before the
        decay: coef = RN(decay x fl32(G_code x fl32(s_i s_row)))."""
        # Sources that exist: rows < 3T on the compact panel, the new Gram's N otherwise.
        source_rows = 3 * self.tokens if self.compact_panel else min(self.gram_sources, self.query_row)
        num_cols = 32 if self.gram_sources == 24 else 16
        tCtAcc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((128, num_cols)))
        tCtAcc = cute.make_tensor(cute.make_ptr(Float32, tmem_base + 64,
            cute.AddressSpace.tmem, assumed_align=16), tCtAcc_fake.layout)
        tCtAcc_epi = cute.zipped_divide(tCtAcc, ((128, num_cols),))
        t2r_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(
            tcgen05.Repetition.x32 if num_cols == 32 else tcgen05.Repetition.x16), Float32)
        tiled_copy_t2r = tcgen05.make_tmem_copy(t2r_atom, tCtAcc_epi[None, 0])
        thr_copy_t2r = tiled_copy_t2r.get_slice(lane)
        tTR_tAcc = thr_copy_t2r.partition_S(tCtAcc_epi)[None, None, 0]
        tCcAcc = tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((128, num_cols)))
        tCcAcc_epi = cute.zipped_divide(tCcAcc, ((128, num_cols),))
        tTR_cAcc = thr_copy_t2r.partition_D(tCcAcc_epi)[None, None, 0]
        tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, Float32)
        if cutlass.const_expr(not self.column_inverse):
            cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()
            self._gram_c_retired(gram_c_free, flush)
        row = tTR_cAcc[0][0]
        # This lane holds Gram column row (G[0..23, row] = k_s . x_row on the FP16 operands). coef = RN(sDecay[s_tok,
        # (t_tok, query)] * G); the operands are already normalized (Q also scaled), so no norm factor is applied.
        if cutlass.const_expr(not self.column_inverse):
            values = cute.make_rmem_tensor((24,), Float32)
        if cutlass.const_expr(self.query_row < 24):
            # Compact panel: U rows 0..3T-1, query rows 3T..4T-1 (dead rows >= 4T clamp to token 7: zero Gram rows).
            target = sel(row < self.query_row, row // 3,
                         sel(row - self.query_row < 8, row - self.query_row, 7, Int32), Int32)
        else:
            target = sel(row < 24, row // 3, row - 24, Int32)
        # This lane's table column: U rows read sDecay[:, (tok, 0)] (-gamma), query rows sDecay[:, (tok, 1)] (+gamma).
        query = sel(row < self.query_row, 0, 1, Int32)
        drain_first = self.column_inverse and self._bal(self.BAL_DRAIN_FIRST_T)
        if cutlass.const_expr(drain_first):
            # Gram C to registers and released (gram_c_free: W1's H / F0) before the gate-table sync below, so
            # the table build does not gate W1.
            cute.arch.mbarrier_wait(gram_done, phase)
            U.fence_after_sync()
            cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()
            self._gram_c_retired(gram_c_free, flush)
        # gate_tables_ready publishes warp 2's sDecay table (written before its arrive). With w0_tables W0 wrote the
        # table itself (_w0_tables, then sync_warp) and waits nothing here.
        if cutlass.const_expr(self.small_batch or (self.smem_conv and not self.w0_tables)):
            cute.arch.mbarrier_wait(gate_tables_ready, phase)
        elif cutlass.const_expr(not self.smem_conv):
            # gate_tables_ready toward W0: named barrier 11 (math arrives, W0 syncs; 160 threads). racecheck flags RAW
            # on every multi-item launch: math warp 2's STS of the sDecay / sCumLogGate / sLastHistGate tables -> W0's
            # reads of them after the sync (_coefficient_panel_row, the g-ring append in _w0_item). racecheck reports
            # no hazard for this write -> arrive -> sync -> read shape in isolation (owner probe `pcr`), and no probe
            # reproduces the class. float8_e4m3fn (every run, SMEM 0xd310..0xd52f = sDecay and
            # 0xd200..0xd21f = sCumLogGate at H8): the flagged STS are the last ones before warp 2's arrive
            # (straight-line code), W0's reads follow this sync in the same item, and warp 2's next-item stores
            # follow the retire; 4 / 40 us delays on the writer changed no output byte, while a W0 read placed before
            # this sync sees stale words (positive control); with this edge as the gate_tables_ready mbarrier (probe
            # `mt`) racecheck reports 0 hazards (7 / 7 runs; this form: 6 / 6 runs with the class). False positive: see
            # RACECHECK NOTE above NBAR_RETIRE. (the separate T7 B160 H16 report at 0xd310..0xd52f
            # with the path order on is this class, not the path-order table (SS + 8192 = 0x2400..): 544 B = sDecay's
            # cosize, writes at the sDecay STS right before BAR.ARV 0xb, reads right after BAR.SYNC 0xb; `mt` 0 hazards
            # at T5 / T6 / T7 / T8 B160 H16 and T8 B1152 H2.) (at float8_e4m3fn T5..T8 the writer is math
            # warp 3, sep_table_warp; same ranges, same class.)
            # (BAL_WAIT_MERGE_T: W0 and the table warp only, 64 threads; BAL_DRAIN_FIRST_T: after the drain.)
            named_barrier_sync(NBAR_TABLES_TO_W0, 64 if self._bal(self.BAL_WAIT_MERGE_T) else 160)
        scaled_cols = min(24, num_cols)
        if cutlass.const_expr(self.column_inverse):
            gd_column = cute.make_rmem_tensor(((source_rows + 2) // 3,), Float32)
            for token in cutlass.range_constexpr((source_rows + 2) // 3):
                gd_column[token] = sDecay[token, (target, query)]
            if cutlass.const_expr(sXScale is not None):
                pair_scales = self._fp8_pair_scales(sXScale, row, scaled_cols)
            if cutlass.const_expr(not drain_first):
                cute.arch.mbarrier_wait(gram_done, phase)
                U.fence_after_sync()
                cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
                cute.arch.fence_view_async_tmem_load()
                self._gram_c_retired(gram_c_free, flush)
            if cutlass.const_expr(sXScale is not None):
                for pair in cutlass.range_constexpr(scaled_cols // 2):
                    tTR_rAcc[2 * pair], tTR_rAcc[2 * pair + 1] = cute.arch.mul_packed_f32x2(
                        (tTR_rAcc[2 * pair], tTR_rAcc[2 * pair + 1]), (pair_scales[2 * pair], pair_scales[2 * pair + 1]))
            values = cute.make_rmem_tensor((24,), Float32)
            for group in cutlass.range_constexpr(6):
                for half in cutlass.range_constexpr(2):
                    i0 = 4 * group + 2 * half
                    i1 = i0 + 1
                    if cutlass.const_expr(i1 < source_rows):
                        prod0, prod1 = cute.arch.mul_packed_f32x2((gd_column[i0 // 3], gd_column[i1 // 3]),
                                                                  (tTR_rAcc[i0], tTR_rAcc[i1]))
                        values[i0] = prod0
                        values[i1] = prod1
                    elif cutlass.const_expr(i0 < source_rows):
                        # Source i1 = 3T is not a source (the compact panel's first query row or, at T1, a padding
                        # row).
                        values[i0] = gd_column[i0 // 3] * tTR_rAcc[i0]
                        values[i1] = Float32(0.0)
                    else:
                        # Sources past the last K row are exact +0.
                        values[i0] = Float32(0.0)
                        values[i1] = Float32(0.0)
        else:
            if cutlass.const_expr(sXScale is not None):
                # (after gate_tables_ready, which publishes sXScale)
                pair_scales = self._fp8_pair_scales(sXScale, row, scaled_cols)
                for pair in cutlass.range_constexpr(scaled_cols // 2):
                    tTR_rAcc[2 * pair], tTR_rAcc[2 * pair + 1] = cute.arch.mul_packed_f32x2(
                        (tTR_rAcc[2 * pair], tTR_rAcc[2 * pair + 1]), (pair_scales[2 * pair], pair_scales[2 * pair + 1]))
            for group in cutlass.range_constexpr(6):
                for half in cutlass.range_constexpr(2):
                    i0 = 4 * group + 2 * half
                    i1 = i0 + 1
                    prod0, prod1 = cute.arch.mul_packed_f32x2(
                        (sDecay[i0 // 3, (target, query)], sDecay[i1 // 3, (target, query)]),
                        (tTR_rAcc[i0], tTR_rAcc[i1]))
                    values[i0] = prod0
                    values[i1] = prod1
        # 12 cvt.rn.f16x2.f32 (element 2j in the low half) and 3 128-bit shared stores into sPanel[row, 0:24].
        packed = cute.make_rmem_tensor((12,), Uint32)
        for pair in cutlass.range_constexpr(12):
            packed[pair] = U.pack_f16x2(values[2 * pair], values[2 * pair + 1])
        wide = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=128)
        for block in cutlass.range_constexpr(3):
            chunk = cute.local_tile(sPanel[row, None], (8,), (block,))
            chunk = cute.make_tensor(assumed16(chunk.iterator), chunk.layout)
            cute.copy(wide, cute.local_tile(packed, (4,), (block,)), cute.recast_tensor(chunk, Uint32))
        return values

    @cute.jit
    def _fp8_pair_scales(self, sXScale, row, n: cutlass.Constexpr):
        """float8_e4m3fn, W0: sXScale[i] x sXScale[row] for sources i < n (the new Gram's source x target row scales;
        LDS.128 quads, FMUL2 pairs)."""
        sources = cute.make_rmem_tensor((n,), Float32)
        cute.autovec_copy(cute.make_tensor(sXScale.iterator, cute.make_layout(n)), sources)
        target = sXScale[row]
        for pair in cutlass.range_constexpr(n // 2):
            sources[2 * pair], sources[2 * pair + 1] = cute.arch.mul_packed_f32x2(
                (sources[2 * pair], sources[2 * pair + 1]), (target, target))
        return sources

    def _w0_gram_c_sync_flush(self):
        """W0 syncs gram_c_free (named barrier 12) on flush items instead of arriving (fused FP8 hook; False here)."""
        return False

    def _w1_v_flush_release(self, ctx, flush, lane):
        """W1 after its V conv (fused FP8 hook; nothing here)."""
        pass

    @cute.jit
    def _gram_c_retired(self, gram_c_free, flush=None):
        """Gram C (TMEM cols 64..95) is drained by this warp: order the loads before the arrive that lets the issuer
        overwrite cols 64..127 with H / F0."""
        U.fence_before_sync()
        if cutlass.const_expr(self.small_batch):
            cute.arch.mbarrier_arrive(gram_c_free)
        elif cutlass.const_expr(self._w0_gram_c_sync_flush() and flush is not None):
            # (fused FP8, FP8_V_FLUSH_ORDER "gram_c_sync"): on flush items W0 syncs named barrier 12, so it passes only
            # after W1 has finished its V conv (W1 syncs it in _w1_rh_mfi after the conv): W0's next raw-V TMA
            # (sRawV) then follows W1's sRawV reads. math_flush_f0's mbarrier arrive first (math warp 2's F0 does not wait W1).
            if flush:
                if cutlass.const_expr(self.math_flush_f0):
                    cute.arch.mbarrier_arrive(gram_c_free)
                named_barrier_sync(NBAR_GRAM_C_FREE, 64)
            else:
                named_barrier_arrive(NBAR_GRAM_C_FREE, 64)
        else:
            # gram_c_free: named barrier 12 (W0 arrives, W1 syncs; 64 threads).
            named_barrier_arrive(NBAR_GRAM_C_FREE, 64)
            if cutlass.const_expr(self.math_flush_f0 and flush is not None):
                # math_flush_f0: the same release toward math warp 2's flush F0 (mbarrier, 32 W0 arrivals, flush items only: a
                # phase nobody waits on is a synccheck "missing wait").
                if flush:
                    cute.arch.mbarrier_arrive(gram_c_free)

    @cute.jit
    def _inverse_regs(self, inputs, sPanel, beta_lane, lane):
        # Three independent unit-lower 8x8 diagonal-block inverses, one per 8-lane group. inputs holds this lane's 8
        # diagonal-block coefficients (coef[8 (lane // 8) + i, lane], zero for lane >= 24) from W0's own Gram-C drain.
        local_row = lane % 8
        group_base = (lane // 8) * 8
        row = cute.make_rmem_tensor((8,), Float32)
        # inputs are the panel's signed entries (-coef on U lanes): (-beta) * (-coef) == beta * coef exactly (RN and FTZ
        # are sign-symmetric), and the negation folds into the multiply.
        negative_beta = -beta_lane
        for source in cutlass.range_constexpr(8):
            value = sel(local_row > source, negative_beta * inputs[source],
                         Float32(0.0), Float32)
            row[source] = sel(local_row == source, Float32(1.0),
                               value, Float32)
        for pivot in cutlass.range_constexpr(7):
            factor = Float32(0.0) - row[pivot]
            for source in cutlass.range_constexpr(pivot):
                value = cute.arch.shuffle_sync(row[source], group_base + pivot)
                row[source] = sel(local_row > pivot,
                    row[source] + factor * value, row[source], Float32)
            row[pivot] = sel(local_row > pivot, factor, row[pivot], Float32)
        words = cute.make_rmem_tensor((8,), Float16)
        for source in cutlass.range_constexpr(8):
            beta_source = cute.arch.shuffle_sync(beta_lane, group_base + source)
            words[source] = Float16(row[source] * beta_source)
        cute.arch.sync_warp()
        store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float16,
                                    num_bits_per_copy=128)
        if lane < self.query_row:
            # The beta-scaled inverse row lands in the panel's diagonal block sPanel[lane, 8 (lane // 8) ...] (one
            # 128-bit shared store), after this lane's own three panel shared stores in _coefficient_panel_row
            # (program order).
            diagonal = cute.local_tile(sPanel[lane, None], (8,), (lane // 8,))
            cute.copy(store, words, cute.make_tensor(assumed16(diagonal.iterator), diagonal.layout))

    @cute.jit
    def _inverse_cols(self, inputs, sPanel, beta_lane, lane):
        """The three unit-lower 8x8 diagonal-block inverses X = M^-1 (M[r][p] = beta_r coef[p -> r], p < r) by
        columns: lane 8g + s owns column s of block g, X[s][s] = 1, and for p ascending X[r][s] = fma(-M[r][p],
        X[p][s], X[r][s]) for every r > p. That is the FMA sequence `_inverse_regs` applies to element (r, s), so the
        values are the same up to the sign of exact zeros; the 28 entries -M[r][p] are broadcast by independent segment
        shuffles and the FMA chain is 7 deep instead of 7 serial shuffle -> FMA -> select steps. Each lane scales its
        column by its own beta and stores its 8 FP16 words (16-bit shared stores) into the panel's diagonal block."""
        local = lane % 8
        # -M[r][p] of this lane's row r = local: beta_r * (panel entry -coef), the negation of _inverse_regs' product.
        negm = cute.make_rmem_tensor((7,), Float32)
        if cutlass.const_expr(self.inverse_packed_f32x2):
            for pair in cutlass.range_constexpr(3):
                negm[2 * pair], negm[2 * pair + 1] = cute.arch.mul_packed_f32x2(
                    (beta_lane, beta_lane), (inputs[2 * pair], inputs[2 * pair + 1]))
            negm[6] = beta_lane * inputs[6]
        else:
            for pivot in cutlass.range_constexpr(7):
                negm[pivot] = beta_lane * inputs[pivot]
        column = cute.make_rmem_tensor((8,), Float32)
        for row in cutlass.range_constexpr(8):
            column[row] = sel(local == row, Float32(1.0), Float32(0.0), Float32)
        for pivot in cutlass.range_constexpr(7):
            if cutlass.const_expr(self.inverse_packed_f32x2):
                # Rows pivot + 1 .. 7: an unpaired odd row first, then the fixed pairs (2j, 2j + 1); each row keeps its
                # ascending-pivot FMA sequence.
                if cutlass.const_expr(pivot % 2 == 0):
                    value = cute.arch.shuffle_sync(negm[pivot], pivot + 1, mask_and_clamp=0x181F)
                    column[pivot + 1] = column[pivot + 1] + value * column[pivot]
                for pair in cutlass.range_constexpr((pivot + 2) // 2, 4):
                    value0 = cute.arch.shuffle_sync(negm[pivot], 2 * pair, mask_and_clamp=0x181F)
                    value1 = cute.arch.shuffle_sync(negm[pivot], 2 * pair + 1, mask_and_clamp=0x181F)
                    column[2 * pair], column[2 * pair + 1] = cute.arch.fma_packed_f32x2(
                        (value0, value1), (column[pivot], column[pivot]), (column[2 * pair], column[2 * pair + 1]))
            else:
                for row in cutlass.range_constexpr(pivot + 1, 8):
                    # segment form of shfl.sync.idx (c = 0x181f): source lane (lane & 0x18) | r, i.e. row r of this
                    # block.
                    value = cute.arch.shuffle_sync(negm[pivot], row, mask_and_clamp=0x181F)
                    column[row] = column[row] + value * column[pivot]
        words = cute.make_rmem_tensor((8,), Float16)
        if cutlass.const_expr(self.inverse_packed_f32x2):
            for pair in cutlass.range_constexpr(4):
                product0, product1 = cute.arch.mul_packed_f32x2((column[2 * pair], column[2 * pair + 1]),
                                                                (beta_lane, beta_lane))
                words[2 * pair] = Float16(product0)
                words[2 * pair + 1] = Float16(product1)
        else:
            for row in cutlass.range_constexpr(8):
                words[row] = Float16(column[row] * beta_lane)
        # The panel rows' own diagonal-block 128-bit shared stores (_coefficient_panel_row, other lanes) precede
        # these overwrites.
        cute.arch.sync_warp()
        if lane < 24:
            for row in cutlass.range_constexpr(8):
                if cutlass.const_expr(self.narrow_panel):
                    # narrow panel: the same rows as the compact form below, as one compile-time lane bound per
                    # row (blocks g with 8 g + row < query_row: lanes < 8 (g_max + 1)).
                    lane_bound = min(24, 8 * ((self.query_row - 1 - row) // 8 + 1))
                    if cutlass.const_expr(lane_bound == 24):
                        sPanel[8 * (lane // 8) + row, lane] = words[row]
                    elif cutlass.const_expr(lane_bound > 0):
                        if lane < lane_bound:
                            sPanel[8 * (lane // 8) + row, lane] = words[row]
                elif cutlass.const_expr(self.query_row < 24):
                    # Compact panel: only the U rows (< 3T) of the diagonal blocks take inverse entries; the query
                    # rows keep their coefficients.
                    if 8 * (lane // 8) + row < self.query_row:
                        sPanel[8 * (lane // 8) + row, lane] = words[row]
                else:
                    sPanel[8 * (lane // 8) + row, lane] = words[row]

    @cute.jit
    def _zero_dead_x_rows(self, sX_rows, sX_rows_layout, math_tidx):
        """T < 8, once per CTA (math threads): zero the SX rows that neither the replay GDP's X copy nor the fused
        kernel's conv writes (wide panel: K rows 3T..23 and Q rows 24+T..31; compact panel: rows 4T..31 at T3 / T4,
        K rows 3T..7 and Q rows 8+T..31 at T1 / T2; both key halves). The Grams and R read the whole 32-row panel,
        and zero rows give exact-zero coefficients and projections. The X TMA boxes and the conv cover only the rows
        of tokens < T, so nothing rewrites these rows. One fence.proxy.async before the prologue barrier publishes the
        stores to the async-proxy S2T / UMMA readers. Disjoint from item 0's early X TMA."""
        # (float8_e4m3fn: SX8 rows of 128 B, 8 16-B segments per dead row at 128 row + 16 segment.)
        segments = 8 if self.state_fp8 else 16
        if cutlass.const_expr(self.compact_panel or self.narrow_panel):
            num_dead_k_rows = self.query_row - 3 * self.tokens
            num_dead_words = (num_dead_k_rows + 32 - self.query_row - self.tokens) * segments
        else:
            num_dead_k_rows = 24 - 3 * self.tokens
            num_dead_words = (num_dead_k_rows + 8 - self.tokens) * segments
        zero_words = cute.make_rmem_tensor((4,), Uint32)
        zero_words.fill(0)
        wide_zero = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=128)
        sx_bytes = sX_rows.iterator.toint()
        for chunk in cutlass.range_constexpr((num_dead_words + 127) // 128):
            index = math_tidx + 128 * chunk
            if index < num_dead_words:
                dead = index // segments
                segment = index % segments
                if cutlass.const_expr((self.compact_panel or self.narrow_panel) and num_dead_k_rows == 0):
                    dead_row = 4 * self.tokens + dead
                elif cutlass.const_expr(self.compact_panel or self.narrow_panel):
                    dead_row = sel(dead < num_dead_k_rows, 3 * self.tokens + dead,
                                   self.query_row + self.tokens + dead - num_dead_k_rows, Int32)
                else:
                    dead_row = sel(dead < num_dead_k_rows, 3 * self.tokens + dead,
                                   24 + self.tokens + dead - num_dead_k_rows, Int32)
                if cutlass.const_expr(self.state_fp8):
                    zero_at = sx_bytes + dead_row * 128 + segment * 16
                else:
                    zero_at = sx_bytes + Int32(sX_rows_layout((dead_row, segment * 8)) * 2)
                zero_dst = cute.make_tensor(cute.make_ptr(Uint32, zero_at,
                    cute.AddressSpace.smem, assumed_align=16), cute.make_layout(4))
                cute.copy(wide_zero, zero_words, zero_dst)
        cute.arch.fence_view_async_shared()

    @cute.jit
    def _release_line(self, address):
        """release_qv on the 128-B L2 line at `address`: discard.global.L2. The workspace is 128-B aligned (op's host
        check; its regions start at 256-B multiples), so every Q / V row covers whole lines of its own item."""
        l2_discard(address)

    @cute.jit
    def _release_qv(self, ctx, batch_idx, head_idx, lane):
        """release_qv: the item's V rows (v [B, T, H, 3, 64] FP16, 128 B each; lane l < 3T takes row (l // 3, l % 3))
        and Q rows (q [B, T, H, 128] FP16, 256 B = 2 lines; lane t < T takes token t)."""
        if lane < 3 * self.tokens:
            token = lane // 3
            v = ctx["v"]
            self._release_line(v.iterator.toint() + Int64(cute.crd2idx(
                (self._row("v", v, batch_idx), token, head_idx, lane - 3 * token, 0), v.layout)) * 2)
            if lane < self.tokens:
                q = ctx["q"]
                q_row = q.iterator.toint() + Int64(cute.crd2idx((self._row("q", q, batch_idx), lane, head_idx, 0),
                                                                 q.layout)) * 2
                self._release_line(q_row)
                self._release_line(q_row + Int64(128))

    @cute.jit
    def _z_l2_prefetch(self, ctx, batch_idx, head_idx, lane):
        """z_l2_prefetch: the item's z rows (row batch T + t, head head_idx: 64 BF16 = 128 B, 16-B aligned) into L2,
        lane t < T one bulk prefetch of its row (no data consumed)."""
        if cutlass.const_expr(self.state_fp8 and self.tokens in self.Z_L2_UNIFORM_T):
            for t in cutlass.range_constexpr(self.tokens):
                prefetch_l2(Int64((ctx["norm_z"].iterator + cute.crd2idx(
                    (self._row("z", ctx["norm_z"], batch_idx * self.tokens + t), head_idx * 64),
                    ctx["norm_z"].layout)).toint()), 128)
        else:
            if lane < self.tokens:
                z = ctx["norm_z"]
                prefetch_l2(Int64((z.iterator + cute.crd2idx((self._row("z", z, batch_idx * self.tokens + lane),
                                                              head_idx * 64), z.layout)).toint()), 128)

    @cute.jit
    def _qv_line(self, address, line_op: cutlass.Constexpr):
        """line_op on the 128-B line at `address`. l2_discard only on a 128-B aligned row (a caller workspace need only
        be 16-B aligned: a misaligned row shares its lines with neighbouring rows, which other items may not have read
        yet), else l2_demote (priority only, harmless on any line)."""
        if cutlass.const_expr(line_op is l2_discard):
            if (address & Int64(127)) == Int64(0):
                l2_discard(address)
            else:
                l2_demote(address)
        else:
            line_op(address)

    @cute.jit
    def _qv_lines(self, ctx, batch_idx, head_idx, lane, line_op: cutlass.Constexpr):
        """float8_e4m3fn: line_op (l2_demote / l2_discard) on the item's V rows (t, u) (v [B, T, H, 3, 64] FP16, 128 B
        each; lane l < 3T takes row l) and Q rows t (q [B, T, H, 128]; lane t < T)."""
        if lane < 3 * self.tokens:
            token = lane // 3
            v = ctx["v"]
            self._qv_line(v.iterator.toint() + Int64(cute.crd2idx(
                (self._row("v", v, batch_idx), token, head_idx, lane - 3 * token, 0), v.layout)) * 2, line_op)
            if lane < self.tokens:
                q = ctx["q"]
                self._qv_line(q.iterator.toint() + Int64(cute.crd2idx((self._row("q", q, batch_idx), lane, head_idx, 0),
                                                                      q.layout)), line_op)

    @cute.jit
    def _stage_v(self, ctx, sV, batch_idx, head_idx, valid_len, lane, v_hi):
        """The item's V rows (FP16 v_buf) into the V home by cp.async. V's 1 KB block 2 (rows 16..23, copy blocks 4, 5)
        lands v_hi bytes past its contiguous position (6144 on flush, 0 otherwise)."""
        v = ctx["v"]
        v_gmem_addr = v.iterator.toint()
        v_smem_addr = sV.iterator.toint()
        # Four V rows per warp use every lane; six issues cover all 24 rows.
        v_copy = cute.make_tiled_copy_tv(
            cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float16,
                                num_bits_per_copy=128),
            cute.make_layout((4, 8), stride=(8, 1)),
            cute.make_layout((1, 8), stride=(8, 1)))
        v_coords = v_copy.get_slice(lane).partition_S(
            cute.make_identity_tensor((24, 64)))
        # Row 4b + r (r = lane // 8) is (token, update) = (4b // 3 + c, 4b % 3 + r - 3c) with the lane carry
        # c = r >= 3 - b % 3. So the gmem source is one of 3 per-lane bases (carry pattern b % 3) + the block's
        # constant (4b // 3 tokens, 4b % 3 updates), and the smem row 4b + r has swizzle phase (b % 2): one of 2
        # per-lane bases + 8 * (b // 2) rows (above the Sw<3,3,3> bits).
        row_lane = lane // 8
        lane_row0, lane_column = v_coords[0, 0, 0]
        v_lane = v_gmem_addr + Int64(cute.crd2idx((self._row("v", v, batch_idx), 0, head_idx, row_lane, lane_column),
                                                  v.layout)) * 2
        v_carry = Int64(cute.crd2idx((0, 1, 0, 0, 0), v.layout) - cute.crd2idx((0, 0, 0, 3, 0), v.layout)) * 2
        v_bases = [sel(row_lane >= 3 - k, v_lane + v_carry, v_lane, Int64) for k in range(3)]
        v_tokens = [sel(row_lane >= 3 - k, Int32(1), Int32(0), Int32) for k in range(3)]
        v_dsts = [v_smem_addr + Int32(sV.layout((lane_row0 + 4 * k, lane_column)) * 2) for k in range(2)]
        v_dsts_hi = [v_dsts[k] + v_hi for k in range(2)]    # copy blocks 4, 5 = V 1 KB block 2
        # Copy blocks whose first token is >= T are dead (rows >= 3T).
        for block in cutlass.range_constexpr(6 if self.tokens == 8 else (3 * self.tokens + 3) // 4):
            block_token = Int32((4 * block) // 3) + v_tokens[block % 3]
            if cutlass.const_expr(self.short_one_copy):
                # One solve / epilogue copy (unmasked RHS): the rows of tokens in [valid_len, T) must be +0, so such a
                # row is a zero-filling cp.async (source size 0: no global read). Rows of tokens >= T (T < 8) are not
                # written.
                if cutlass.const_expr(self.tokens == 8) or block_token < self.tokens:
                    v_src = cute.make_ptr(Float16, v_bases[block % 3], cute.AddressSpace.gmem, assumed_align=16) \
                        + cute.crd2idx((0, (4 * block) // 3, 0, (4 * block) % 3, 0), v.layout)
                    v_dst = cute.make_ptr(Float16, (v_dsts_hi if block // 2 == 2 else v_dsts)[block % 2],
                        cute.AddressSpace.smem, assumed_align=16) + (block // 2) * 8 * 64
                    self._cp_async16_zfill_ptr(cute.make_tensor(v_dst, cute.make_layout(8)), v_src,
                                           sel(block_token < valid_len, Int32(16), Int32(0), Int32))
            elif block_token < valid_len:
                v_src = cute.make_ptr(Float16, v_bases[block % 3], cute.AddressSpace.gmem, assumed_align=16) \
                    + cute.crd2idx((0, (4 * block) // 3, 0, (4 * block) % 3, 0), v.layout)
                v_dst = cute.make_ptr(Float16, (v_dsts_hi if block // 2 == 2 else v_dsts)[block % 2],
                    cute.AddressSpace.smem, assumed_align=16) + (block // 2) * 8 * 64
                self._cp_async16_ptr(v_dst, v_src)
        cute.arch.cp_async_commit_group()
        if cutlass.const_expr(self.small_batch):
            cute.arch.cp_async_mbarrier_arrive_noinc(ctx["staging_done"])

    # ------------------------------------------------------------------------------------------------ role bodies
    @cute.jit
    def _w0_tables(self, ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, lane, gate_inputs, flush=None):
        """smem_conv, W0 at the top of its item: beta and the gate tables (`_gate_inputs` / `_gate_tables` on W0's
        lanes) from the gate inputs W0 loaded after the previous item's retire, gate_inputs = (the b logit (raw_gates)
        or beta of (token, update) (t, u) at lane 3t + u < 24, the a logit or log_alpha of token t at lane t < 8).
        Publishes the tables to the math warps (gate_tables_ready) and returns this lane's beta (lane 3t + u,
        t < valid_len; else 0)."""
        gate_a = gate_inputs[1]
        beta_lane = self._w0_beta(gate_inputs[0], valid_len, lane)
        log_alpha, history_value = self._gate_inputs(ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, lane,
                                                 gate_a, gate_inputs[2:] if len(gate_inputs) > 2 else None)
        self._gate_tables(ctx, log_alpha, history_value, batch_idx, head_idx, slot, base, hist_len, valid_len, lane,
                          flush, gate_inputs[5:8] if len(gate_inputs) > 5 else None)
        # W0's panel lanes read sDecay words other W0 lanes wrote.
        cute.arch.sync_warp()
        U.fence_before_sync()
        cute.arch.mbarrier_arrive(ctx["gate_tables_ready"])
        return beta_lane

    # the separate float8_e4m3fn GDP takes _lane_div3's (opaque(lane) x 11) >> 5 form too (T >= 2).
    SEP_LANE_DIV3 = True

    @cute.jit
    def _lane_div3(self, lane):
        """lane // 3 for a lane index 0..31. Fused float8_e4m3fn: (lane x 11) >> 5 (exact on 0..31; one
        IMAD + one shift instead of the narrowed mul-hi / sign-extension chain); otherwise lane // 3 as written."""
        if cutlass.const_expr(self.state_fp8 and (self.smem_conv or self.SEP_LANE_DIV3) and self.tokens > 1):
            # (retry with the anti-spill trio): the lane through opaque, so the quotient is formed at each
            # use instead of being hoisted and kept live across W0's item (the first form spilled at T8 B64).
            # not at T1 (on f5 + kq1: T1 B64 +0.46 % WORSE; T2 tie, T4 / T8 B128 -0.25..-0.36 %).
            return (opaque(lane) * 11) >> 5
        return lane // 3

    @cute.jit
    def _w0_beta(self, gate_b, valid_len, lane):
        """smem_conv: this W0 lane's beta (lane 3t + u, t < valid_len; else 0) from its loaded gate input (the b logit
        (raw_gates) or beta)."""
        beta_lane = Float32(0.0)
        if lane < self.query_row and self._lane_div3(lane) < valid_len:
            if cutlass.const_expr(self.raw_gates):
                beta_lane = gate_beta(gate_b)
            else:
                beta_lane = gate_b
        return beta_lane

    @cute.jit
    def _w0_issue_gram(self, ctx, tmem_base, valid_len, slot, head_idx, base, hist_len, flush_phase, opaque_zero,
                       phase=None):
        """smem_conv: W0 joins the conv on named barrier 1 (the math warps' K / Q in SX), publishes
        the K rows of a full, unwrapped window from SX to the K ring by TMA (`_k_published`, `_store_new_k`; the math
        warps store the others) and issues the S2T copy and the new Gram (`_issue_new_gram`)."""
        # Named barrier 1 (math arrives, W0 syncs; 160 threads). W1 is not on it: its V-weight reads from sPanel reach
        # W0 through u_retired (waited before the panel writes), and nothing W0 does here touches what W1 accessed in
        # this item. racecheck: no hazard on this edge (RACECHECK NOTE above NBAR_RETIRE), except at fused T2
        # (kq_taps_smem): a write-after-read from the math warps' sTaps reads of item n (_conv_kq,
        # before their barrier-1 arrive) to W0's cp.async of item n + 1's taps (_stage_kq_taps, from _claim_finish or
        # the late first claim: after this sync and the inverse). This edge orders them; false positive: the mbarrier
        # twin `ms` of this edge is clean.
        named_barrier_sync(NBAR_SX_READY, 160)
        U.fence_after_sync()
        # No proxy fence before the S2T / Gram: W0 makes no generic SX access, and the
        # math warps fence their SX writes before their barrier-1 arrive (writer fence -> barrier -> issuer).
        tiled_mma_new_gram = _private_copy(ctx["tiled_mma_new_gram"])
        if cutlass.const_expr(self.state_fp8 and not self.math_gram):
            # swk: the S2T chunk-1 copies + commit first; the new-K ring store overlaps the commit.
            self._s2t_fp8_chunk1(ctx, tiled_mma_new_gram, tmem_base, ctx["sX"].iterator.toint() + opaque_zero)
        if self._k_published(base, hist_len, valid_len):
            if cutlass.const_expr(not self.k_after_inverse):
                self._store_new_k(ctx, slot, head_idx, base, hist_len, opaque_zero)
        if cutlass.const_expr(self.state_fp8):
            # float8_e4m3fn: the conv wrote E4M3 codes into SX8 (SX bytes 0..4095) in place; kind::f8f6f4 new Gram.
            if cutlass.const_expr(not self.math_gram):
                self._issue_new_gram_fp8(ctx, tiled_mma_new_gram, tmem_base,
                                         ctx["sX"].iterator.toint() + opaque_zero, flush_phase, phase,
                                         2)
            if cutlass.const_expr(not self.k_after_inverse and not self._kq_store_free()):
                # The window's K-row scales (sXScale, the conv's; published by named barrier 1) to k_scale.
                self._store_new_k_scales(ctx, slot, head_idx, base, hist_len, valid_len)
        else:
            sx_item = cute.make_ptr(Float16, ctx["sX"].iterator.toint() + opaque_zero, cute.AddressSpace.smem,
                                    assumed_align=1024)
            self._issue_new_gram(ctx, tiled_mma_new_gram, tmem_base, sx_item, flush_phase)

    @cute.jit
    def _w0_issue_fold0(self, ctx, tmem_base, phase, opaque_zero):
        """smem_conv, flush: W0 issues the first fold half (F0) after its Gram-C drain, once D is in TMEM (d_ready) and
        old K is staged (old_k_ready); W1 issues the second."""
        # d_ready: named barrier 5 (W0 syncs on flush items, W1 on non-flush items; 160 threads).
        named_barrier_sync(NBAR_D_READY, 160)
        if cutlass.const_expr(self.state_fp8):
            # float8_e4m3fn (as W1): the fold reads the math warps' expanded Kt, which they
            # fenced (fence.proxy.async) before their d_ready arrive, after acquiring old_k_ready themselves; W0's own
            # old_k_ready wait and proxy fence were redundant on F0's path.
            # Not only math-written bytes with P <= 10 history tokens F0 (key half 0, K = 48) also
            # reads half-0 Kt rows 32..47 that no math warp writes (`_zero_kt_rows` writes key half 1 only); they hold
            # W0's own zero-fill cp.async bytes. Those are ordered before this MMA cumulatively: cp.async ->
            # cp.async.mbarrier.arrive.noinc(old_k_ready) -> a math thread's old_k_ready wait -> its fence.proxy.async
            # (end of `_expand_old_k_fp8`) -> its d_ready arrive -> this sync (PTX proxy-preserved base causality).
            # This needs at least one math warp to wait on old_k_ready and fence after it on every flush item (warps
            # 3..5 always do; warp 2 too unless fp8_kexp_skip_w2): keep that, or restore the wait + fence here.
            U.fence_after_sync()
        else:
            # Old K arrived by (generic-proxy) cp.async: order it before the async-proxy MMA reads.
            cute.arch.mbarrier_wait(ctx["old_k_ready"], phase)
            U.fence_after_sync()
            cute.arch.fence_view_async_shared()
        skt_base = ctx["sKt"].iterator.toint() + opaque_zero
        kt_desc = U.sdesc_mn_sw128(8192, 1024) | Uint64(skt_base >> 4)
        self._issue_fold_half(tmem_base, kt_desc, U.f16_idesc(64, 64, b_mn_major=True), 0)
        if cutlass.const_expr(self.fold_split):
            self._issue_fold_half_lo(tmem_base, kt_desc, U.f16_idesc(64, 64, b_mn_major=True), 0)
        with cute.arch.elect_one():
            tcgen05.commit(ctx["fold_done"][0])

    @cute.jit
    def _w0_loads(self, ctx, flush, head_idx, slot, base, hist_len, lane, state_preissued: cutlass.Constexpr = False,
                  state_only: cutlass.Constexpr = False, pf_part: cutlass.Constexpr = None):
        """W0's history loads: old-K staging, then the checkpoint TMA (old U is staged by W1).
        None of them reads a layer output, so they may precede the PDL wait. state_preissued: the checkpoint TMA was
        issued already; state_only: only the checkpoint TMA.
        pf_part (next-item prefetch, GdpReplayKernel.fp8_next_item_prefetch; float8_e4m3fn with _bal_scale only): "kcode" = old K
        + the 8 KB code tile (state_full[0]), "code" = the code tile only, "k" = old K only, "scale" = the 256-B scale
        row only (gram_a_ready)."""
        evict_first = self._evict_first(ctx)
        if cutlass.const_expr(pf_part is not None):
            assert self.state_fp8 and self._bal_scale()
            if cutlass.const_expr(pf_part in ("kcode", "k")):
                self._stage_old_k_fp8(ctx, slot, head_idx, base, hist_len, lane, flush)
            if cutlass.const_expr(pf_part in ("kcode", "code")):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(ctx["state_full"][0], 8192)
                tma_copy(ctx["tma_state_load"].atom, ctx["tma_state_load"].tma_tensor[slot, head_idx, None, None],
                         ctx["sState_codes"], ctx["state_full"][0], evict_first=evict_first)
            if cutlass.const_expr(pf_part == "scale"):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(ctx["gram_a_ready"], 256)
                tma_copy(ctx["tma_scale_load"].atom, ctx["tma_scale_load"].tma_tensor[slot, head_idx, None],
                         ctx["sStateScale"], ctx["gram_a_ready"], evict_first=evict_first)
            return
        if cutlass.const_expr(not state_only and self.state_fp8):
            self._stage_old_k_fp8(ctx, slot, head_idx, base, hist_len, lane, flush)
        elif cutlass.const_expr(not state_only):
            if cutlass.const_expr(self._use_unified_staging(ctx)):
                self._stage_old_k_unified(ctx["k_ring"], ctx["sKt_rows"], slot, head_idx, base, hist_len,
                    lane, ctx["old_k_ready"], flush)
            else:
                if flush:
                    self._stage_old_k(ctx["k_ring"], ctx["sKt_rows"], slot, head_idx, base, hist_len,
                        lane, ctx["old_k_ready"], 64)
                else:
                    self._stage_old_k(ctx["k_ring"], ctx["sKt_rows"], slot, head_idx, base, hist_len,
                        lane, ctx["old_k_ready"], 32)
            if cutlass.const_expr(self.small_batch and not self.state_narrowed):
                if flush:
                    cpasync.prefetch_descriptor(ctx["tma_state_store"].atom)
            # Old U is staged by W1.
        # SS holds only the checkpoint and was freed by the previous item's retire, so the TMA needs no wait; it goes
        # after old K, which is needed earlier.
        # (float32: no checkpoint TMA; the math warps read it from global.)
        if cutlass.const_expr(not state_preissued and self.state_fp8):
            # float8_e4m3fn: the 8 KB code tile into SS bytes 0..8191 and the 256-B scale row into sStateScale, both on
            # state_full[0] (state_full[1] is never armed).
            if cutlass.const_expr(self.small_batch):
                cpasync.prefetch_descriptor(ctx["tma_state_load"].atom)
                cpasync.prefetch_descriptor(ctx["tma_scale_load"].atom)
            if cutlass.const_expr(self._bal_scale()):
                # the scale row on gram_a_ready (the math warps' one wait before D).
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(ctx["state_full"][0], 8192)
                    cute.arch.mbarrier_arrive_and_expect_tx(ctx["gram_a_ready"], 256)
                tma_copy(ctx["tma_state_load"].atom, ctx["tma_state_load"].tma_tensor[slot, head_idx, None, None],
                         ctx["sState_codes"], ctx["state_full"][0], evict_first=evict_first)
                tma_copy(ctx["tma_scale_load"].atom, ctx["tma_scale_load"].tma_tensor[slot, head_idx, None],
                         ctx["sStateScale"], ctx["gram_a_ready"], evict_first=evict_first)
            else:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(ctx["state_full"][0], 8192 + 256)
                tma_copy(ctx["tma_state_load"].atom, ctx["tma_state_load"].tma_tensor[slot, head_idx, None, None],
                         ctx["sState_codes"], ctx["state_full"][0], evict_first=evict_first)
                tma_copy(ctx["tma_scale_load"].atom, ctx["tma_scale_load"].tma_tensor[slot, head_idx, None],
                         ctx["sStateScale"], ctx["state_full"][0], evict_first=evict_first)
        elif cutlass.const_expr(not state_preissued and self.state_dtype != "float32"):
            if cutlass.const_expr(self.small_batch):
                cpasync.prefetch_descriptor(ctx["tma_state_load"].atom)
            for half in cutlass.range_constexpr(2):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(ctx["state_full"][half], 8192)
                tma_copy(ctx["tma_state_load"].atom,
                    ctx["tma_state_load"].tma_tensor[slot, head_idx, None, (None, half)],
                    ctx["sState_tma"][None, (None, half)], ctx["state_full"][half], evict_first=evict_first)

    @cute.jit
    def _g_ring_append(self, ctx, flush, slot, head_idx, base, hist_len, valid_len, lane):
        """The item's g-ring append: lane t < valid_len stores the cumulative log gate of token t (+ the history's
        last gate on non-flush items with history) at ring slot (history origin + P + t). W0 (after its gate-table
        sync), or W1 at BAL_GRING_W1_T (after its d_ready sync, which the table warp arrives on after its
        table STS)."""
        g_ring = ctx["g_ring"]
        sCumLogGate = ctx["sCumLogGate"]
        sLastHistGate = ctx["sLastHistGate"]
        if lane < valid_len:
            if cutlass.const_expr(self.banked):
                ring_slot = self._append_slot0(base, hist_len, ctx["flush_min"]) + lane
            else:
                window_slot0 = (base + hist_len) % self.ring_slots
                ring_slot = sel(window_slot0 + lane < self.ring_slots,
                    window_slot0 + lane, window_slot0 + lane - self.ring_slots, Int32)
            g = sCumLogGate[lane]
            if not flush and hist_len > 0:
                g += sLastHistGate[1]
            pool_set(g_ring, slot, (head_idx, ring_slot), g)

    @cute.jit
    def _w0_item_body(self, ctx, flush, batch_idx, head_idx, slot, base, hist_len, valid_len,
                 lane, phase, flush_phase, claim_next: cutlass.Constexpr = False,
                 clc_phase=None, mailbox_buf=None, defer_store_wait: cutlass.Constexpr = False,
                 state_preissued: cutlass.Constexpr = False, history_preissued: cutlass.Constexpr = False,
                 history_issued=None, state_issued=None, opaque_zero=None, gate_inputs=None,
                 late_claim: cutlass.Constexpr = False, pf_early=None):
        # state_preissued / history_preissued (trace time, small-batch body): this item's checkpoint TMA / old-K staging
        # were issued in W0's prologue. history_issued (runtime, CLC loop up to 2 waves): both were
        # (first item). state_issued (runtime, CLC loop above 2 waves): only the checkpoint TMA was.
        # defer_store_wait (CLC loop): the checkpoint store is not waited here; the next item waits for it to finish
        # reading SS. smem_conv: opaque_zero is the item's opaque zero, gate_inputs the gate inputs _w0_tables takes.
        evict_first = self._evict_first(ctx)
        loads_first = bool(self.state_fp8 and self.w0_tables and getattr(self, "fused_fp8_w0_loads_first", False))
        if cutlass.const_expr(self.w0_tables and not loads_first):
            # The gate tables first: the math warps need them right after their conv.
            beta_lane = self._w0_tables(ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, lane, gate_inputs,
                                        flush if self.state_fp8 else None)
        elif cutlass.const_expr(self.smem_conv and not self.w0_tables):
            # Math warp 2 builds the tables (w0_builds_gate_tables False); W0 only forms beta.
            beta_lane = self._w0_beta(gate_inputs[0], valid_len, lane)
        # The item's X window is issued by the role-0 loop, not here.
        pf_first = True
        if cutlass.const_expr(pf_early is not None):
            # next-item prefetch: pf_early = (first, k_early). Non-first items: the code tile (and old K when k_early) were issued
            # at the loop top before the previous item's retire; the scale row (read by the previous item's R drain
            # until its retire) and any old K not issued early go here. The first item: the prologue's loads.
            pf_first, pf_k_early = pf_early
            if not pf_first:
                if not pf_k_early:
                    self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, pf_part="k")
                self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, pf_part="scale")
        if cutlass.const_expr(pf_early is not None):
            if pf_first:
                if cutlass.const_expr(history_issued is not None):
                    if not history_issued:
                        self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, True)
                else:
                    self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, True)
                if not state_issued:
                    self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, False, True)
        elif cutlass.const_expr(state_issued is not None):
            # The first item's checkpoint TMA was issued before W0's PDL wait, and, when history_issued, its old K
            # too.
            if cutlass.const_expr(history_issued is not None):
                if not history_issued:
                    self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, True)
            else:
                self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, True)
            if not state_issued:
                self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, False, True)
        elif cutlass.const_expr(history_issued is None):
            if cutlass.const_expr(not history_preissued):
                self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, state_preissued)
            elif cutlass.const_expr(not state_preissued):
                self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, False, True)
        else:
            # The CTA's first item's loads were issued before W0's griddepcontrol.wait.
            if not history_issued:
                self._w0_loads(ctx, flush, head_idx, slot, base, hist_len, lane, False)
        if cutlass.const_expr(loads_first):
            # fused_fp8_w0_loads_first: the gate tables after the history loads.
            beta_lane = self._w0_tables(ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, lane, gate_inputs,
                                        flush)
        if cutlass.const_expr(self.small_batch):
            cute.arch.mbarrier_arrive(ctx["staging_done"])
        else:
            # staging_done: named barrier 9 (W0 and W1 arrive, math syncs; 192 threads). racecheck: no hazard on this
            # edge (RACECHECK NOTE above NBAR_RETIRE). (BAL_STAGING_INV_T: W0 arrives after its inverse.)
            if cutlass.const_expr(not (self._bal(self.BAL_STAGING_INV_T)
                                       or self._bal_f("STAGING_INV"))):
                named_barrier_arrive(NBAR_STAGING_DONE, 192)
        next_meta = None
        claim_pending = None
        if cutlass.const_expr(claim_next and self.claim_split):
            # CLC, fused: W0 issues the Gram next, so only the response and the next item's metadata loads go here;
            # _claim_finish consumes them after inverse_ready.
            claim_pending = self._claim_issue(ctx, clc_phase, lane, mailbox_buf)
        elif cutlass.const_expr(claim_next and late_claim):
            # late_claim (the CLC loop's late_first_claim): an active first item (history_issued) issues and reads its
            # claim after the inverse, or does not claim if it is a flush item (below); later items read the claim
            # issued at their top here, as without it.
            late_slot, late_hist_len, late_base, late_valid_len = Int32(-1), Int32(0), Int32(0), Int32(0)
            if not history_issued:
                late_slot, late_hist_len, late_base, late_valid_len = self._claim_next_item(ctx, clc_phase, lane,
                                                                                            mailbox_buf)
        elif cutlass.const_expr(claim_next):
            # CLC: every load of this item is issued and W0 waits gram_done next, so the claim issued at the top of the
            # item is read here, off the critical path.
            next_meta = self._claim_next_item(ctx, clc_phase, lane, mailbox_buf)
        if cutlass.const_expr(self.w0_pdl_wait):
            # Already satisfied: the kernel's W0 prologue waited before the item loop and its gate-logit loads.
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(not self.smem_conv):
            beta_lane = Float32(0.0)
            if lane < self.query_row and lane // 3 < valid_len:
                if cutlass.const_expr(self.raw_gates):
                    # beta = sigmoid(b[row T batch + token, u H + head])
                    beta_lane = gate_beta(ctx["gate_logits"][
                        self._row("gate_logits", ctx["gate_logits"], batch_idx * self.tokens + lane // 3),
                        (lane % 3) * self.heads + head_idx])
                else:
                    beta_lane = ctx["beta"][batch_idx, lane // 3, head_idx, lane % 3]
        # W0 drains Gram C from its own TMEM subpartition, forms the panel (acquiring gate_tables_ready for warp 2's
        # sDecay table unless W0 built it) and runs the inverse from registers. tiled_mma_hist_gram (M128 N32) supplies
        # the accumulator layout of the drain.
        if cutlass.const_expr(self.smem_conv):
            tmem_base = ctx["tmem_holding_buf"][0]
            self._w0_issue_gram(ctx, tmem_base, valid_len, slot, head_idx, base, hist_len, flush_phase, opaque_zero,
                                phase)
            # W1 has read the V weights out of sPanel (u_retired) before the panel rows below overwrite them.
            cute.arch.mbarrier_wait(ctx["u_retired"], phase)
            U.fence_after_sync()
        else:
            if cutlass.const_expr(not self.column_inverse):
                cute.arch.mbarrier_wait(ctx["gram_done"], phase)
                U.fence_after_sync()
            tmem_base = ctx["tmem_holding_buf"][0]
        values = self._coefficient_panel_row(ctx["tiled_mma_hist_gram"], tmem_base, lane, ctx["sPanel"],
            ctx["sDecay"], ctx["gram_c_free"], ctx["gate_tables_ready"], ctx["gram_done"], phase,
            ctx["sXScale"] if self.state_fp8 and not self._kq_pair_folded() else None,
            flush if self.math_flush_f0 or self._w0_gram_c_sync_flush() else None)
        if cutlass.const_expr(self.smem_conv and not self.math_flush_f0):
            if flush:
                self._w0_issue_fold0(ctx, tmem_base, phase, opaque_zero)
        inputs = cute.make_rmem_tensor((8,), Float32)
        inputs.fill(0.0)
        if cutlass.const_expr(self.inverse_branchless_select and self.column_inverse):
            # inverse_branchless_select: no lane < 24 branch (lanes 24..31 take block 2's column; _inverse_cols stores
            # only from lanes < 24).
            group = lane // 8
            for element in cutlass.range_constexpr(8):
                inputs[element] = sel(group == 0, values[element],
                    sel(group == 1, values[8 + element], values[16 + element],
                         Float32), Float32)
        elif lane < 24:
            group = lane // 8
            for element in cutlass.range_constexpr(8):
                inputs[element] = sel(group == 0, values[element],
                    sel(group == 1, values[8 + element], values[16 + element],
                         Float32), Float32)
        if cutlass.const_expr(self.column_inverse):
            self._inverse_cols(inputs, ctx["sPanel"], beta_lane, lane)
        else:
            self._inverse_regs(inputs, ctx["sPanel"], beta_lane, lane)
        # inverse_ready also publishes the coefficient panel (shared stores above, released by every W0 lane's arrive);
        # the solve acquires it before its first panel read.
        U.fence_before_sync()
        if cutlass.const_expr(self._bal_f("STAGING_INV")):
            # fused: W0's staging_done arrival (named barrier 9) publishes the panel.
            named_barrier_arrive(NBAR_STAGING_DONE, 192)
        elif cutlass.const_expr(self.small_batch or self.smem_conv):
            cute.arch.mbarrier_arrive(ctx["inverse_ready"])
        else:
            # inverse_ready: named barrier 4 (W0 arrives, math syncs; 160 threads). racecheck: no hazard on this edge
            # (RACECHECK NOTE above NBAR_RETIRE). BAL_STAGING_INV_T: W0's staging_done arrival (named barrier
            # 9) instead; the math warps' staging_done sync then also publishes the panel.
            if cutlass.const_expr(self._bal(self.BAL_STAGING_INV_T)):
                named_barrier_arrive(NBAR_STAGING_DONE, 192)
            else:
                named_barrier_arrive(NBAR_INVERSE_READY, 160)
        if cutlass.const_expr(self.smem_conv and self.k_after_inverse):
            # k_after_inverse: the full window's K-ring TMA store (SX is unchanged until the next item's raw-X TMA,
            # which waits for this bulk group's reads) goes after the inverse is published, off its critical path.
            if self._k_published(base, hist_len, valid_len):
                self._store_new_k(ctx, slot, head_idx, base, hist_len, opaque_zero)
            if cutlass.const_expr(self.state_fp8 and not self._kq_store_free()):
                self._store_new_k_scales(ctx, slot, head_idx, base, hist_len, valid_len)
        if cutlass.const_expr(claim_next and self.claim_split):
            next_meta = self._claim_finish(ctx, claim_pending, lane, mailbox_buf)
        if cutlass.const_expr(claim_next and late_claim):
            # Local aliases: a subscript store through the ctx dict inside a dynamic `if` would make the DSL yield every
            # ctx entry out of that region (_claim_next_item).
            mailbox = ctx["sMailbox"]
            if history_issued:
                if flush:
                    # A flush first item does not claim: its CTA exits after it (mailbox word 5 = the exit sentinel),
                    # so the surplus items go to CTAs with a shorter first item or start in a fresh CTA (
                    # a claimed item after a flush item was the launch's critical path).
                    if lane == 0:
                        mailbox[5, 1 - mailbox_buf] = ITEM_END
                else:
                    if lane == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(ctx["clc_mbar"], 16)
                        cute.arch.issue_clc_query(ctx["clc_mbar"], ctx["clc_resp"], multicast=False)
                    late_slot, late_hist_len, late_base, late_valid_len = self._claim_next_item(ctx, clc_phase, lane,
                                                                                                mailbox_buf)
            next_meta = (late_slot, late_hist_len, late_base, late_valid_len)
        # g-ring append by W0 (idle here). sCumLogGate / sLastHistGate were written by W0 itself (w0_tables) or by
        # math warp 2 before its gate_tables_ready arrive, which W0 acquired above; they are rewritten only after the
        # per-item retire. Slots
        # (base + hist_len + t) mod R are disjoint from the history slots warp 2 read (hist_len + valid_len <= R).
        if cutlass.const_expr(not self._bal(self.BAL_GRING_W1_T)):
            self._g_ring_append(ctx, flush, slot, head_idx, base, hist_len, valid_len, lane)
        if flush and (self.state_fp8 or not self.state_narrowed):
            # Checkpoint store after W0's own work; each half waits its store_ready, so the store overlaps the math
            # epilogue. (state_narrowed: the math warps' fold drain stores the checkpoint. float8_e4m3fn: the code
            # tile (SS bytes 0..8191, the FP16 view's one 64 x 64 box) once, after store_ready[0].)
            self._store_state(ctx["sState_tma"], ctx["tma_state_store"], slot, head_idx, ctx["store_ready"],
                              flush_phase,
                              full_wait=not defer_store_wait, evict_first=evict_first)
        return next_meta

    def _gram_a(self, tiled_mma_new_gram, tmem_base):
        """TMEM A (cols 0.., the S2T copy of SX): the A operand of the new and the history Gram (float8_e4m3fn: E4M3,
        4 keys per column, cols 0..31)."""
        tCtA_fake = tiled_mma_new_gram.make_fragment_A(tiled_mma_new_gram.partition_shape_A((128, 128)))
        return cute.make_tensor(cute.make_ptr(cutlass.Float8E4M3FN if self.state_fp8 else Float16, tmem_base,
            cute.AddressSpace.tmem, assumed_align=16), tCtA_fake.layout)

    @cute.jit
    def _s2t_fp8_chunk1(self, ctx, tiled_mma_new_gram, tmem_base, sx_base):
        """ swk: the new Gram's S2T chunk-1 copies + their commit (s2t_done); _issue_new_gram_fp8(part=2) issues
        the chunk-0 copies, the wait and the MMAs."""
        tCtA = self._gram_a(tiled_mma_new_gram, tmem_base)
        s2t, s2t_d, s2t_t = self._new_gram_s2t(tiled_mma_new_gram, tCtA, self._fp8_gram_x(sx_base),
                                               cutlass.Float8E4M3FN)
        self._s2t_chunk1_commit(s2t, s2t_d, s2t_t, ctx["math_done"])

    def _fp8_gram_x(self, sx_base):
        """float8_e4m3fn: SX8 (the E4M3 codes at sx_base, SW128) as the new Gram's (32, 128) S2T source / B view."""
        return cute.make_tensor(cute.recast_ptr(cute.make_ptr(cutlass.Float8E4M3FN, sx_base, cute.AddressSpace.smem,
                                                              assumed_align=1024),
                                                swizzle_=cute.make_swizzle(3, 4, 3)),
                                cute.make_layout((32, 128), stride=(128, 1)))

    def _new_gram_s2t(self, tiled_mma_new_gram, tCtA, gram_x, dtype):
        """The new Gram's S2T copy of SX's 32 rows (gram_x) into TMEM A: Cp4x32x128b of `dtype` (Float16, or E4M3 in
        float8_e4m3fn), repeated per 32-lane subpartition. Returns (s2t, its SMEM descriptors, its TMEM targets)."""
        s2t = tcgen05.make_s2t_copy(cute.make_copy_atom(tcgen05.copy.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), dtype), tCtA)
        thr_copy_s2t = s2t.get_slice(0)
        gram_repeat = cute.make_tensor(gram_x.iterator, cute.composition(
            gram_x.layout, cute.make_layout(((32, 4), 128), stride=((1, 0), 32))))
        s2t_src = thr_copy_s2t.partition_S(tiled_mma_new_gram.get_slice(0).partition_A(gram_repeat))
        return s2t, tcgen05.get_s2t_smem_desc_tensor(s2t, s2t_src), thr_copy_s2t.partition_D(tCtA)

    @cute.jit
    def _s2t_chunk1_commit(self, s2t, s2t_desc, s2t_dst, barrier):
        """The spec-literal S2T order's first half: the chunk-1 copies (+4 columns of each K slice, not at an MMA A
        start address), committed to `barrier`. The caller issues the chunk-0 copies while that commit completes."""
        cute.copy(s2t, s2t_desc[None, 1, None, None], s2t_dst[None, 1, None, None])
        with cute.arch.elect_one():
            tcgen05.commit(barrier)

    @cute.jit
    def _new_gram_mma(self, ctx, tiled_mma_new_gram, tmem_base, tCtA, gram_x, k_blocks: cutlass.Constexpr):
        """The new Gram MMAs: TS M128, N = gram_sources, A = TMEM A (tCtA), B = gram_x's K rows, `k_blocks` K slices
        (8 x K16, or 4 x K32 in float8_e4m3fn) into TMEM cols 64.., committed to gram_done."""
        gram_k = cute.local_tile(gram_x, (self.gram_sources, 128), (0, 0))
        tCrB = tiled_mma_new_gram.make_fragment_B(tiled_mma_new_gram.get_slice(0).partition_B(gram_k))
        tCtGram_fake = tiled_mma_new_gram.make_fragment_C(
            tiled_mma_new_gram.partition_shape_C((128, self.gram_sources)))
        tCtGram = cute.make_tensor(cute.make_ptr(Float32, tmem_base + 64,
            cute.AddressSpace.tmem, assumed_align=16), tCtGram_fake.layout)
        for k_block in cutlass.range_constexpr(k_blocks):
            tiled_mma_new_gram.set(tcgen05.Field.ACCUMULATE, k_block > 0)
            cute.gemm(tiled_mma_new_gram, tCtGram, tCtA[None, None, k_block], tCrB[None, None, k_block], tCtGram)
        with cute.arch.elect_one():
            tcgen05.commit(ctx["gram_done"])

    @cute.jit
    def _issue_new_gram_fp8(self, ctx, tiled_mma_new_gram, tmem_base, sx_base, flush_phase, item_phase=None,
                            part: cutlass.Constexpr = 0):
        """float8_e4m3fn: _issue_new_gram on the E4M3 SX codes (SX8 at sx_base): S2T copy (Cp4x32x128b of the 32 rows,
        repeated per 32-lane subpartition) into TMEM A cols 0..31, then the new Gram as kind::f8f6f4 (TS M128, N =
        gram_sources, B = SX8's K rows, 4 K32 slices) into TMEM cols 64.. (gram_done). Returns TMEM A. Spec-literal copy
        -> MMA ordering: the issuing thread commits copies to s2t_done
        (the math_done slot) and waits it with item_phase before the MMAs. part (Constexpr): 0 = sw (chunk-1 copies,
        commit, chunk-0 copies, wait; separate W1), 2 = swk's second half (W0 already ran _s2t_fp8_chunk1), 1 = w7 (all
        copies, commit, wait; the fused math_gram issuer). Exactly one commit and one wait per item on every path, so
        the item parity is s2t_done's phase parity."""
        tCtA = self._gram_a(tiled_mma_new_gram, tmem_base)
        gram_x = self._fp8_gram_x(sx_base)
        s2t, s2t_d, s2t_t = self._new_gram_s2t(tiled_mma_new_gram, tCtA, gram_x, cutlass.Float8E4M3FN)
        # sw (spec-literal): chunk-1 copies (+4 columns of each K32 slice, not at an MMA A address) first
        # and committed (s2t_done = the math_done slot); the chunk-0 copies (each at its MMA's TMEM A address: PTX
        # 9.7.18.6.2 pair 7 verbatim) are issued while that commit completes; the wait covers the chunk-1 copies.
        if cutlass.const_expr(part == 1):
            # swm: the math_gram issuer (fused math warp 2) uses w7: every copy, then the commit.
            cute.copy(s2t, s2t_d, s2t_t)
            with cute.arch.elect_one():
                tcgen05.commit(ctx["math_done"])
        else:
            if cutlass.const_expr(part == 0):
                self._s2t_chunk1_commit(s2t, s2t_d, s2t_t, ctx["math_done"])
            cute.copy(s2t, s2t_d[None, 0, None, None], s2t_t[None, 0, None, None])
        cute.arch.mbarrier_wait(ctx["math_done"], item_phase)
        U.fence_after_sync()
        # (Without the wait above:) no commit / wait between the S2T copies and the
        # new-Gram MMAs would rely on the tensor pipe's tcgen05.cp -> tcgen05.mma ordering (PTX 9.7.18.6.2 pair 7;
        # README for the address condition). Still true in float8_e4m3fn: gram_a_ready
        # completes once per NON-flush item (the history Gram's commit, _w1_item) and its waiter uses the non-flush
        # parity (phase ^ flush_phase).
        self._new_gram_mma(ctx, tiled_mma_new_gram, tmem_base, tCtA, gram_x, 4)
        return tCtA

    @cute.jit
    def _issue_new_gram(self, ctx, tiled_mma_new_gram, tmem_base, sx_item, flush_phase):
        """The tcgen05 issuer's S2T copy of SX into TMEM A (gram_a_ready), then the new Gram (TS M128, N = gram_sources,
        B = SX's K rows) into TMEM cols 64.. (gram_done). Returns TMEM A."""
        tCtA = self._gram_a(tiled_mma_new_gram, tmem_base)
        # The S2T / Gram-B view of X addresses SX (32 rows per half, so the linear composition stride is (1, 32), not
        # SS's (1, 64)).
        gram_x = cute.make_tensor(cute.recast_ptr(sx_item,
            swizzle_=ctx["x_layout"].inner),
            cute.composition(ctx["sX"].layout,
                cute.make_layout((32, 128), stride=(1, 32))))
        s2t, s2t_desc, s2t_dst = self._new_gram_s2t(tiled_mma_new_gram, tCtA, gram_x, Float16)
        if cutlass.const_expr(self._gwait_literal()):
            # (gwait_literal; CUTS_1228 B2): chunk-1 copies (+4 columns of each K16 slice) first and committed; the chunk-0 copies (each
            # at its MMA's TMEM A start address) are issued while that commit completes; the wait covers chunk 1.
            self._s2t_chunk1_commit(s2t, s2t_desc, s2t_dst, ctx["gram_a_ready"])
            cute.copy(s2t, s2t_desc[None, 0, None, None], s2t_dst[None, 0, None, None])
        else:
            cute.copy(s2t, s2t_desc, s2t_dst)
            with cute.arch.elect_one():
                tcgen05.commit(ctx["gram_a_ready"])
        # gram_a_ready completion count has the flush-count parity.
        cute.arch.mbarrier_wait(ctx["gram_a_ready"], flush_phase)
        U.fence_after_sync()
        self._new_gram_mma(ctx, tiled_mma_new_gram, tmem_base, tCtA, gram_x, 8)
        return tCtA

    def _issue_fold_half(self, tmem_base, kt_desc, fold_idesc, half: int):
        """Fold half `half`: F = D (TMEM cols 32..) x Kt (the staged ring rows of key half `half`, three K16 slices)
        into TMEM cols 64..127."""
        for k_block in range(3):
            U.umma_ts(tmem_base + 64, tmem_base + 32 + k_block * 8,
                      kt_desc + Uint64((half * 8192 + k_block * 2048) >> 4), fold_idesc, k_block > 0)

    def _issue_fold_half_lo(self, tmem_base, kt_desc, fold_idesc, half: int):
        """float32 state (fold_split): fold half `half`'s second pass, F += D_lo (TMEM cols 0..) x Kt (_build_d
        split)."""
        for k_block in range(3):
            U.umma_ts(tmem_base + 64, tmem_base + k_block * 8,
                      kt_desc + Uint64((half * 8192 + k_block * 2048) >> 4), fold_idesc, True)

    @cute.jit
    def _zero_short_x(self, sx_base, valid_len, lane):
        """short_one_copy, W1 after x_full on a short window (valid_len < T): +0 into SX's rows of tokens t >= valid_len
        (K rows 3t + u, Q row query_row + t, both 64-key halves), which the X TMA loaded from stale ring slots / q_buf
        rows (the rows of tokens >= T keep _zero_dead_x_rows' zeros: no box covers them). Lane 8 g + c stores 16-B
        chunk c of the token's row g (g < 3: K row 3t + g; g = 3: the Q row); a whole 128-B row is zeroed, so SW128's
        in-row chunk permutation does not matter. x_full (TMA complete) precedes these generic writes; then
        fence.proxy.async (the S2T / MMAs read SX through the async proxy) and a warp sync before the elected issue.
        W1 is SX's only reader on this path."""
        group = lane // 8
        row_in_token = sel(group < 3, group, Int32(self.query_row), Int32)
        row_step = sel(group < 3, Int32(3), Int32(1), Int32)
        chunk_bytes = (lane % 8) * 16
        zero = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
        for token in cutlass.range_constexpr(self.tokens):
            if token >= valid_len:
                row = row_in_token + row_step * token
                if cutlass.const_expr(self.state_fp8):
                    # SX8: one 128-B row per K / Q row (all 128 keys)
                    sstore(sx_base + row * 128 + chunk_bytes, zero)
                else:
                    for half in cutlass.range_constexpr(2):
                        sstore(sx_base + half * 4096 + row * 128 + chunk_bytes, zero)
        cute.arch.fence_view_async_shared()
        cute.arch.sync_warp()

    @cute.jit
    def _w1_item_body(self, ctx, flush, batch_idx, head_idx, slot, valid_len, lane, opaque_zero, base, hist_len,
                 phase, flush_phase, gram_c_free_phase, conv_args=None):
        """W1 (the tcgen05 issuer). X is used as loaded (FP16 operands). One S2T copy of SX into TMEM A feeds the new
        Gram (TS M128, N = gram_sources) and, on non-flush items, the history Gram (TS M128, N24, B = the staged FP16
        ring rows in SKT); R follows in this thread's tcgen05 order. Flush: the fold reads the staged FP16 ring rows
        directly as Kt (old_k_ready + fence.proxy.async here); float8_e4m3fn: the math warps expand Kt in SKT
        (_expand_old_k_fp8) and publish it with d_ready, so W1 only syncs d_ready. smem_conv: W1 runs the V
        conv (conv_args: its extra arguments) after the old-U staging, then waits for W0's new Gram; W0 issues the
        first fold half."""
        # A private copy of the shared TiledMma (_private_copy). (The history Gram's N24 handle is made here.)
        tiled_mma_new_gram = _private_copy(ctx["tiled_mma_new_gram"])
        tmem_base = ctx["tmem_holding_buf"][0]
        sv_addr = sel(flush, ctx["v_addr_flush"], ctx["v_addr_nonflush"], Int32) + opaque_zero
        # On flush, V's 1 KB block 2 (rows 16..23) sits 6144 B past its contiguous position (SKT half 1).
        v_hi = sel(flush, 6144, 0, Int32)
        sV = cute.make_tensor(cute.make_ptr(Float16, sv_addr,
            cute.AddressSpace.smem, assumed_align=128), ctx["v_layout"])
        # Issuer descriptors are pure SMEM-address constants; they are rebuilt from per-item opaque bases so ptxas
        # cannot hoist ~14 64-bit descriptors out of the item loop (uniform-register spills).
        ss_base = ctx["sState"].iterator.toint() + opaque_zero
        skt_base = ctx["sKt"].iterator.toint() + opaque_zero
        sc_base = ctx["sHistGram"].iterator.toint() + opaque_zero
        sx_base = ctx["sX"].iterator.toint() + opaque_zero
        sx_item = cute.make_ptr(Float16, sx_base, cute.AddressSpace.smem,
                                assumed_align=1024)
        skt_item = cute.make_ptr(Float16, skt_base, cute.AddressSpace.smem,
                                 assumed_align=1024)
        # Old U first (UW is free after the previous item's retire barrier; u_full: 32 noinc arrivals), then V into
        # its SKT hole (disjoint from W0's old-K rows; SKT's previous readers retired at the barrier): v_buf's rows,
        # or (smem_conv) the V conv's.
        v_pre = None
        if cutlass.const_expr(self.smem_conv and getattr(self, "v6_weights_first", False)):
            # (fused.py `_conv_v6_pre`): the V conv's conv-state tap loads before the old U.
            v_pre = self._conv_v6_pre(ctx, head_idx, lane, conv_args)
        if cutlass.const_expr(self.state_fp8):
            # float8_e4m3fn: the E4M3 U ring's code rows (_build_d reads them by ldmatrix .b8, _ldsm_old_u_codes).
            self._stage_old_u_fp8(ctx, slot, head_idx, base, hist_len, lane, flush)
        elif cutlass.const_expr(self._use_unified_staging(ctx)):
            self._stage_old_u_unified(ctx["u_ring"], ctx["sOldU"], slot, head_idx, base, hist_len, lane,
                                      ctx["u_full"],
                                      flush)
        else:
            if flush:
                self._stage_old_u(ctx["u_ring"], ctx["sOldU"], slot, head_idx, base, hist_len, lane, ctx["u_full"],
                                  48)
            else:
                self._stage_old_u(ctx["u_ring"], ctx["sOldU"], slot, head_idx, base, hist_len, lane, ctx["u_full"],
                                  32)
        if cutlass.const_expr(self.z_l2_prefetch):
            self._z_l2_prefetch(ctx, batch_idx, head_idx, lane)
        if cutlass.const_expr(self.smem_conv and self.state_fp8 and getattr(self, "fused_fp8_w1_z_l2", False)):
            # fused_fp8_w1_z_l2 (fused T8 at large item counts): the item's z rows into L2 for the math warps' gate
            # loads. (At W1's item top it costs: W1's staging_done arrival gates the solve.)
            self._norm_z_l2_lines(ctx, batch_idx, head_idx, lane, True)
        if cutlass.const_expr(self.smem_conv and self.table_warp == 1):
            # W1 builds the gate tables (after its V taps and old-U staging are issued, before its V conv).
            log_alpha, history_value = self._gate_inputs(ctx, batch_idx, head_idx, slot, base, hist_len, valid_len,
                                                         lane)
            self._gate_tables(ctx, log_alpha, history_value, batch_idx, head_idx, slot, base, hist_len, valid_len,
                              lane, flush)
            cute.arch.sync_warp()
            U.fence_before_sync()
            cute.arch.mbarrier_arrive(ctx["gate_tables_ready"])
        if cutlass.const_expr(self.smem_conv):
            if cutlass.const_expr(v_pre is None):
                self._conv_v(ctx, sv_addr, head_idx, valid_len, lane, flush, conv_args)
            else:
                self._conv_v(ctx, sv_addr, head_idx, valid_len, lane, flush, conv_args, v_pre)
            self._w1_v_flush_release(ctx, flush, lane)
        else:
            self._stage_v(ctx, sV, batch_idx, head_idx, valid_len, lane, v_hi)
        if cutlass.const_expr(self.smem_conv):
            # W0 issued the S2T and the new Gram (_w0_issue_gram); gram_done orders them before this warp's tcgen05 ops.
            cute.arch.mbarrier_wait(ctx["gram_done"], phase)
            U.fence_after_sync()
            tCtA = self._gram_a(tiled_mma_new_gram, tmem_base)
        else:
            cute.arch.mbarrier_wait(ctx["x_full"], phase)
            U.fence_after_sync()
            if cutlass.const_expr(self.short_one_copy):
                # The X TMA loads every token's rows; a short window's tokens >= valid_len become +0 here.
                if valid_len < self.tokens:
                    self._zero_short_x(sx_base, valid_len, lane)
            if cutlass.const_expr(self.state_fp8):
                tCtA = self._issue_new_gram_fp8(ctx, tiled_mma_new_gram, tmem_base, sx_base, flush_phase, phase)
            else:
                tCtA = self._issue_new_gram(ctx, tiled_mma_new_gram, tmem_base, sx_item, flush_phase)
        # V lives in SKT on both paths (never in UW), so nothing waits for the old-U readers.
        if not flush:
            # The history Gram reuses the uploaded FP16 A (the SX copy) with B = the FP16 ring rows staged in SKT.
            cute.arch.mbarrier_wait(ctx["old_k_ready"], phase)
            U.fence_after_sync()
            # Old K arrived by (generic-proxy) cp.async: order it before the async-proxy MMA reads.
            cute.arch.fence_view_async_shared()
            if cutlass.const_expr(self.state_fp8):
                # float8_e4m3fn: kind::f8f6f4 M128 N24 on the staged E4M3 code rows (SKT8 rows 0..23, K-major SW128),
                # 4 K32 slices.
                tiled_mma_history = cute.make_tiled_mma(tcgen05.MmaF8F6F4Op(
                    cutlass.Float8E4M3FN, cutlass.Float8E4M3FN, Float32, (128, 24), tcgen05.CtaGroup.ONE,
                    tcgen05.OperandSource.TMEM, OperandMajorMode.K, OperandMajorMode.K))
                history_rows = cute.make_tensor(cute.recast_ptr(cute.make_ptr(cutlass.Float8E4M3FN, skt_base,
                                                                              cute.AddressSpace.smem,
                                                                              assumed_align=1024),
                                                                swizzle_=cute.make_swizzle(3, 4, 3)),
                                                cute.make_layout((24, 128), stride=(128, 1)))
                history_k_blocks = 4
            else:
                # The history Gram is M128 N24 (a private handle).
                tiled_mma_history = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
                    Float16, Float32, (128, 24), tcgen05.CtaGroup.ONE,
                    tcgen05.OperandSource.TMEM, OperandMajorMode.K, OperandMajorMode.K))
                history_rows = cute.make_tensor(cute.recast_ptr(skt_item,
                    swizzle_=cute.make_swizzle(3, 4, 3)),
                    cute.composition(ctx["sKt_rows"].layout.outer,
                        cute.make_layout((24, 128), stride=(1, 64))))
                history_k_blocks = 8
            history_b = tiled_mma_history.make_fragment_B(
                tiled_mma_history.get_slice(0).partition_B(history_rows))
            history_cfake = tiled_mma_history.make_fragment_C(
                tiled_mma_history.partition_shape_C((128, 24)))
            history_c = cute.make_tensor(cute.make_ptr(Float32, tmem_base + 96,
                cute.AddressSpace.tmem, assumed_align=16), history_cfake.layout)
            for k_block in cutlass.range_constexpr(history_k_blocks):
                tiled_mma_history.set(tcgen05.Field.ACCUMULATE, k_block > 0)
                cute.gemm(tiled_mma_history, history_c, tCtA[None, None, k_block],
                          history_b[None, None, k_block], history_c)
            # Second (float8_e4m3fn: only) gram_a_ready completion of this non-flush item = history Gram done (TMEM A
            # retired; math drains).
            with cute.arch.elect_one():
                tcgen05.commit(ctx["gram_a_ready"])
        if cutlass.const_expr(self._bal(self.BAL_WAIT_MERGE_T)):
            if flush:
                # gram_a_ready completes on flush items too: its commit after the new Gram (the item's last
                # Gram) tells the math warps that TMEM A is free and Gram C / the new Gram are done.
                with cute.arch.elect_one():
                    tcgen05.commit(ctx["gram_a_ready"])
        elif cutlass.const_expr(self._bal_f("U")):
            if flush:
                # fused: gram_a_ready completes on flush items too (W1 waited gram_done above; the math warps
                # still wait gram_done themselves).
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(ctx["gram_a_ready"])
        if cutlass.const_expr(self.math_flush_issue):
            # flush items' F1 / R / commits are math warp 2's.
            self._w1_rh_mfi(ctx, flush, tmem_base, ss_base, sx_base, sc_base, phase, gram_c_free_phase)
        else:
            state_full = ctx["state_full"]
            store_ready = ctx["store_ready"]
            r_done = ctx["r_done"]
            fold_done = ctx["fold_done"]
            fold_free = ctx["fold_free"]
            kt_desc = U.sdesc_mn_sw128(8192, 1024) | Uint64(skt_base >> 4)
            hist_gram_desc = U.sdesc_sw128(16384) | Uint64(sc_base >> 4)
            x_desc = U.sdesc_sw128(16384) | Uint64(sx_base >> 4)
            fold_idesc = U.f16_idesc(64, 64, b_mn_major=True)
            rh_idesc = U.f16_idesc(64, self.panel_targets)
            state_desc0 = U.sdesc_sw128(16384) | Uint64(ss_base >> 4)
            state_desc1 = U.sdesc_sw128(16384) | Uint64((ss_base + 8192) >> 4)
            if flush:
                # F may consume weighted TMEM D only after all uploads retire. smem_conv: W0 issues F0 and waits d_ready.
                if cutlass.const_expr(self.small_batch):
                    cute.arch.mbarrier_wait(ctx["d_ready"], phase)
                elif cutlass.const_expr(not self.smem_conv):
                    # d_ready: named barrier 5 (W1 syncs, 160 threads). racecheck: no hazard on this edge (RACECHECK
                    # NOTE above NBAR_RETIRE).
                    named_barrier_sync(NBAR_D_READY, 160)
                # F0 writes TMEM cols 64..127: W0's Gram-C drain (cols 64..95) must have retired (wait::ld +
                # fence::before_thread_sync + arrive on its side).
                if cutlass.const_expr(self.small_batch):
                    cute.arch.mbarrier_wait(ctx["gram_c_free"], gram_c_free_phase)
                else:
                    # gram_c_free: named barrier 12 (W1 syncs, 64 threads). racecheck: no hazard on this edge (RACECHECK
                    # NOTE above NBAR_RETIRE).
                    named_barrier_sync(NBAR_GRAM_C_FREE, 64)
                # Kt is the staged FP16 K-ring rows: the ring holds normalized FP16 K, so they are MMA operands as loaded
                # (no conversion pass). Acquire old K and order its cp.async (generic-proxy) writes before the fold's
                # async-proxy reads. (float8_e4m3fn: every Kt byte the fold reads (rows 0..47 of both halves) was written
                # by the math warps' expansion, which acquired old_k_ready itself and fenced its STS before d_ready, synced
                # above; W1 neither waits old_k_ready nor fences here.)
                if cutlass.const_expr(not self.state_fp8):
                    cute.arch.mbarrier_wait(ctx["old_k_ready"], phase)
                U.fence_after_sync()
                if cutlass.const_expr(not self.state_fp8):
                    cute.arch.fence_view_async_shared()
                # Fold F = D x Kt over K = 48 (three K16 slices; the history has at most 48 rows) for each checkpoint
                # half, before R projects the rounded new checkpoint.
                if cutlass.const_expr(not self.smem_conv):
                    self._issue_fold_half(tmem_base, kt_desc, fold_idesc, 0)
                    if cutlass.const_expr(self.fold_split):
                        self._issue_fold_half_lo(tmem_base, kt_desc, fold_idesc, 0)
                    with cute.arch.elect_one():
                        tcgen05.commit(fold_done[0])
                if cutlass.const_expr(self.small_batch):
                    cute.arch.mbarrier_wait(fold_free[0], flush_phase)
                else:
                    # fold_free[0]: named barrier 13 (W1 syncs, 160 threads). racecheck: no hazard on this edge
                    # (RACECHECK NOTE above NBAR_RETIRE).
                    named_barrier_sync(NBAR_FOLD0_FREE, 160)
                U.fence_after_sync()
                self._issue_fold_half(tmem_base, kt_desc, fold_idesc, 1)
                if cutlass.const_expr(self.fold_split):
                    self._issue_fold_half_lo(tmem_base, kt_desc, fold_idesc, 1)
                with cute.arch.elect_one():
                    tcgen05.commit(fold_done[1])
                if cutlass.const_expr(self.small_batch):
                    cute.arch.mbarrier_wait(store_ready[0], flush_phase)
                else:
                    # store_ready[0] toward W1: named barrier 14 (W1 syncs, 160 threads). racecheck: no hazard on this
                    # edge (RACECHECK NOTE above NBAR_RETIRE).
                    named_barrier_sync(NBAR_STORE_READY_W1 + 0, 160)
                if cutlass.const_expr(self.state_narrowed and not self.state_fp8):
                    # state_ready completes every item (the math warps arrive at once on flush items); waiting it here too
                    # observes every phase.
                    cute.arch.mbarrier_wait(ctx["state_ready"], phase)
            else:
                # R needs only SX and the checkpoint; it follows the Grams in this thread's tcgen05 order (mma -> mma from
                # one thread is an implicitly pipelined pair, so R's D writes, cols 0..31 inside TMEM A, follow the Grams'
                # A reads). d_ready gates H alone. (state_narrowed: the math warps' FP16 operand copy, state_ready;
                # float8_e4m3fn: R reads W0's code tile itself, state_full[0].)
                cute.arch.mbarrier_wait(ctx["state_ready"] if self.state_narrowed and not self.state_fp8
                                        else state_full[0], phase)
            U.fence_after_sync()
            if cutlass.const_expr(self.state_fp8):
                # float8_e4m3fn: R = S [K; Q]^T as kind::f8f6f4 straight from the E4M3 tiles (SS code tile, SX8), K32
                # slices; keys 0..63 (slices 0, 1) here, 64..127 after store_ready[1] on flush.
                for k_block in cutlass.range_constexpr(2):
                    umma_ss_f8(tmem_base, state_desc0 | Uint64(k_block * 2), x_desc | Uint64(k_block * 2),
                               f8_idesc(64, self.panel_targets), k_block > 0)
            else:
                for k_block in cutlass.range_constexpr(4):
                    U.umma_ss(tmem_base, state_desc0 | Uint64(k_block * 2), x_desc | Uint64(k_block * 2),
                              rh_idesc, k_block > 0)
            if flush:
                if cutlass.const_expr(self.small_batch):
                    cute.arch.mbarrier_wait(store_ready[1], flush_phase)
                else:
                    # store_ready[1] toward W1: named barrier 15 (W1 syncs, 160 threads). racecheck: no hazard on this
                    # edge (RACECHECK NOTE above NBAR_RETIRE).
                    named_barrier_sync(NBAR_STORE_READY_W1 + 1, 160)
            elif cutlass.const_expr(not self.state_fp8):
                cute.arch.mbarrier_wait(ctx["state_ready"] if self.state_narrowed else state_full[1], phase)
            U.fence_after_sync()
            if cutlass.const_expr(self.state_fp8):
                for k_block in cutlass.range_constexpr(2, 4):
                    umma_ss_f8(tmem_base, state_desc0 | Uint64(k_block * 2), x_desc | Uint64(k_block * 2),
                               f8_idesc(64, self.panel_targets), True)
            else:
                for k_block in cutlass.range_constexpr(4):
                    U.umma_ss(tmem_base, state_desc1 | Uint64(k_block * 2),
                              x_desc + Uint64((4096 + k_block * 32) >> 4), rh_idesc, True)
            with cute.arch.elect_one():
                tcgen05.commit(r_done[1])
            if not flush:
                if cutlass.const_expr(self.small_batch):
                    cute.arch.mbarrier_wait(ctx["d_ready"], phase)
                else:
                    # d_ready: named barrier 5 (W1 syncs, 160 threads). racecheck: no hazard on this edge (RACECHECK
                    # NOTE above NBAR_RETIRE).
                    named_barrier_sync(NBAR_D_READY, 160)
                # H writes TMEM cols 64..95, which W0 drained as Gram C.
                if cutlass.const_expr(self.small_batch):
                    cute.arch.mbarrier_wait(ctx["gram_c_free"], gram_c_free_phase)
                else:
                    # gram_c_free: named barrier 12 (W1 syncs, 64 threads). racecheck: no hazard on this edge (RACECHECK
                    # NOTE above NBAR_RETIRE).
                    named_barrier_sync(NBAR_GRAM_C_FREE, 64)
                U.fence_after_sync()
                for k_block in cutlass.range_constexpr(2):
                    U.umma_ts(tmem_base + 64, tmem_base + 32 + k_block * 8,
                              hist_gram_desc | Uint64(k_block * 2), rh_idesc, k_block > 0)
            with cute.arch.elect_one():
                tcgen05.commit(ctx["h_done"])
        if cutlass.const_expr(not self.small_batch):
            # W1's old-U and V cp.async groups have landed (long before the item end: u_full gates H); named barrier 9
            # (staging_done, 192 threads) then releases the solve, and the copies' SMEM writes are visible to the math
            # warps after their sync. racecheck: no hazard on this edge (RACECHECK NOTE above NBAR_RETIRE).
            cute.arch.cp_async_wait_group(0)
            named_barrier_arrive(NBAR_STAGING_DONE, 192)
            if cutlass.const_expr(self.release_qv and not self.smem_conv and not self.state_fp8):
                # This item's Q (x_full) and V (the cp.async wait above) reads have landed.
                self._release_qv(ctx, batch_idx, head_idx, lane)
            if cutlass.const_expr(self.state_fp8 and not self.smem_conv):
                self._qv_lines(ctx, batch_idx, head_idx, lane, l2_discard if FP8_L2_QV == "discard" else l2_demote)
            if cutlass.const_expr(self._bal(self.BAL_GRING_W1_T)):
                # the g-ring append on W1 (light SMSP pair). The gate tables reached W1 through its
                # d_ready sync (named barrier 5: the table warp arrives after its table STS); they are rewritten only
                # after the per-item retire, which W1 reaches after these reads.
                self._g_ring_append(ctx, flush, slot, head_idx, base, hist_len, valid_len, lane)
        # The solve's reads are ordered before the next item's writers by the per-item retire, which follows this body
        # in every role.

    def _flush_parity(self, flush_phase, cursor, ctx=None):
        """The math item's flush-count parity: flush_phase, or with flush_parity_at_wait (cursor >> 1) & 1 from an
        opaque cursor here (so it is not computed at the item start and kept live through the item), or with
        fp8_phase_remat (cursor passed) _item_bit's form of bit 1."""
        if cutlass.const_expr(self.flush_parity_at_wait):
            return (opaque(cursor) >> 1) & 1
        return self._item_bit(ctx, flush_phase, cursor, 1)

    def _remat_cursor(self, cursor):
        """Trace time: the cursor a math role passes to _math_item for fp8_phase_remat (None when off)."""
        return cursor if self.fp8_phase_remat is not None else None

    def _remat(self, cursor):
        """Trace time: fp8_phase_remat acts (an FP8 option, and the caller passed the item cursor)."""
        return self.fp8_phase_remat is not None and cursor is not None

    def _zero_word(self, ctx):
        """The 32-bit SMEM address of mailbox buffer 0's word 4 (MB_OPAQUE_ZERO, always 0)."""
        return Int32(ctx["sMailbox"].iterator.toint()) + 4 * MB_OPAQUE_ZERO

    def _item_bit(self, ctx, value, cursor, bit: int):
        """value (cursor bit `bit`, computed by the caller at the item start), or with fp8_phase_remat that bit
        re-derived from the cursor here ("lds" / "asmz", or no ctx: the zero-word form; else the opaque form)."""
        if cutlass.const_expr(not self._remat(cursor)):
            return value
        if cutlass.const_expr(self._remat_form() in ("lds", "asmz") and ctx is not None):
            return ((cursor ^ lds_volatile(self._zero_word(ctx))) >> bit) & 1
        return (opaque(cursor) >> bit) & 1

    def _item_phase(self, ctx, phase, cursor):
        """The math item's phase (cursor bit 0): _item_bit."""
        return self._item_bit(ctx, phase, cursor, 0)

    def _mwait(self, ctx, barrier, phase, cursor, bit: int = 0):
        """mbarrier_wait(barrier, phase) for a math-item parity (cursor bit `bit`); with fp8_phase_remat the parity is
        re-derived at this wait (_item_bit), or ("asm" / "asmz") the wait is _ptx.mbar_wait_bit on the cursor."""
        if cutlass.const_expr(self._remat(cursor) and self._remat_form() in ("asm", "asmz")
                              and not (bit == 1 and self.flush_parity_at_wait)):
            mbar_wait_bit(Int32(barrier.toint()), cursor, bit, 0,
                          self._zero_word(ctx) if cutlass.const_expr(self._remat_form() == "asmz") else None)
        elif cutlass.const_expr(bit == 1):
            cute.arch.mbarrier_wait(barrier, self._flush_parity(phase, cursor, ctx))
        else:
            cute.arch.mbarrier_wait(barrier, self._item_bit(ctx, phase, cursor, bit))

    def _late_item_index(self, ctx, batch_idx, head_idx, cursor):
        """(batch_idx, head_idx), or with fp8_phase_remat's "b" suffix both re-derived from the cursor here (its item
        field, from an opaque or zero-word-XORed copy as _item_bit), so neither is live from the item header."""
        if cutlass.const_expr(not (self._remat(cursor) and self.fp8_phase_remat.endswith("b"))):
            return batch_idx, head_idx
        if cutlass.const_expr(self._remat_form() in ("lds", "asmz")):
            c = cursor ^ lds_volatile(self._zero_word(ctx))
        else:
            c = opaque(cursor)
        item = (c >> 3) & Int32(0x0FFFFFFF)
        return item // ctx["num_heads"], item % ctx["num_heads"]

    @cute.jit
    def _math_item_body(self, ctx, flush, batch_idx, head_idx, slot, base, hist_len, valid_len, tid, phase, flush_phase,
                   conv_args=None, retire=None, tmem_base_pre=None, seed_word=None, cursor=None):
        """Math warps 2..5: warp 2's gate and decay tables, D, the fold drain on flush, the solve and the output
        epilogue. SX is not read here outside the smem_conv conv. smem_conv (the fused kernel): the K / Q conv
        (_conv_kq) runs first, in SX, and W0 (warp 2 when not w0_tables) writes the gate tables; conv_args are the
        conv's extra arguments. retire (float8_e4m3fn U ring, compact panel): (item_retire, the retire phase); the
        item's retire then runs inside _solve_output (_fp8_u_tail) and the caller does not retire the item. seed_word
        (sr_seed_preload, CLC loops): the seed's low word, loaded once per CTA by the caller; None: loaded here on flush
        items. cursor (flush_parity_at_wait, or fp8_phase_remat): the item cursor, from which the flush-count parity
        (and with fp8_phase_remat the item phase, and with its "b" forms the late batch / head index) is re-derived at
        its uses (flush_phase / phase are then unused there)."""
        warp_idx = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        norm_early = None
        if cutlass.const_expr(self.gated_norm_eps is not None and self.gated_norm_impl == "epilogue_smem_rows"):
            # epilogue_smem_rows (gated_norm.py): gate factors at the item's start, only for live rows; SC (the history Gram)
            # is the row exchange buffer.
            norm_early = gated_norm.load_row_gates(ctx["norm_z"], ctx["norm_w"], batch_idx, head_idx, warp_idx, lane,
                                                  self.tokens, valid_len, "z" in self.batch_plan["wide_rows"],
                                                  self.shared_row_defer)
        if cutlass.const_expr(tmem_base_pre is not None):
            # (GLUE_TMEM_HOIST_*_T): read once per CTA by the caller, before the item loop.
            tmem_base = tmem_base_pre
        else:
            tmem_base = ctx["tmem_holding_buf"][0]
        sV = sV_hi = None
        if cutlass.const_expr(self.v_addr_form != "solve"):
            sv_addr = sel(flush, ctx["v_addr_flush"], ctx["v_addr_nonflush"], Int32)
            if cutlass.const_expr(self.v_addr_form == "warp_uniform"):
                sv_addr = cute.arch.make_warp_uniform(sv_addr)
            sV = cute.make_tensor(cute.make_ptr(Float16, sv_addr,
                cute.AddressSpace.smem, assumed_align=128), ctx["v_layout"])
            # The view the solve uses for V's 1 KB block 2 (rows 16..23): 6144 B further on flush (a fresh 1024-B
            # aligned base, not a dynamic offset on a swizzled pointer).
            sV_hi = cute.make_tensor(cute.make_ptr(Float16, sv_addr + sel(flush, 6144, 0, Int32),
                cute.AddressSpace.smem, assumed_align=128), ctx["v_layout"])
        # Local names for every tensor this body stores through: a subscript store whose base is the context dict would
        # make the DSL yield (and rebind) the whole dict per region.
        sHistWeight = ctx["sHistWeight"]
        sLastHistGate = ctx["sLastHistGate"]
        sTargetGate = ctx["sTargetGate"]
        sOutRowOffset = ctx["sOutRowOffset"]
        tiled_mma_hist_gram = ctx["tiled_mma_hist_gram"]
        tiled_mma_h = ctx["tiled_mma_h"]
        tiled_mma_r = ctx["tiled_mma_r"]
        tiled_mma_fold = ctx["tiled_mma_fold"]
        if cutlass.const_expr(self.smem_conv):
            # The item's K / Q conv in place in SX (V runs on W1). SX is then read by the async proxy (W0's S2T, the
            # new Gram and the K-ring store): writer-side proxy fence, then named barrier 1 toward W0. W0 wrote the gate
            # tables (gate_tables_ready, 32 W0 arrivals), or (not w0_tables) warp 2 loads the gate inputs before the
            # conv and builds the tables after its publish (32 warp-2 arrivals).
            if cutlass.const_expr(not self.w0_tables):
                log_alpha = Float32(0.0)
                history_value = Float32(0.0)
                if cutlass.const_expr(self.gate_in_ahead):
                    gate_u0 = Float32(0.0)
                    gate_u1 = Float32(0.0)
                    gate_u2 = Float32(0.0)
                if warp_idx == self.table_warp:
                    if cutlass.const_expr(self.gate_in_ahead):
                        # (fused_fp8_gate_in_ahead): the inputs W0 staged into SMEM one item ahead.
                        log_alpha, history_value, (gate_u0, gate_u1, gate_u2) = self._gate_in_read(
                            ctx, batch_idx, head_idx, hist_len, valid_len, lane, phase)
                    else:
                        log_alpha, history_value = self._gate_inputs(ctx, batch_idx, head_idx, slot, base, hist_len,
                                                                     valid_len, lane)
            self._conv_kq(ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, tid, self._item_phase(ctx, phase, cursor), *conv_args)
            cute.arch.fence_view_async_shared()
            U.fence_before_sync()
            # Named barrier 1 (math arrives, 160 threads). It also releases sTaps (kq_taps_smem: _conv_kq's tap reads
            # come before it) to W0's next-item taps. racecheck: see _w0_issue_gram (fused T2 sTaps write-after-read,
            # false positive).
            named_barrier_arrive(NBAR_SX_READY, 160)
            if cutlass.const_expr(getattr(self, "fused_math_refresh_tid", False)):
                tid = tid_x_opaque() & Int32(255)
                lane = tid % 32
            if cutlass.const_expr(self.math_gram):
                # math_gram: every math warp's SX codes are written and fenced: warp 2 issues the S2T copy and the new Gram.
                cute.arch.mbarrier_arrive(ctx["sx_ready"])
                if warp_idx == 2:
                    self._mwait(ctx, ctx["sx_ready"], phase, cursor)
                    U.fence_after_sync()
                    self._issue_new_gram_fp8(ctx, _private_copy(ctx["tiled_mma_new_gram"]), tmem_base,
                                             ctx["sX"].iterator.toint(), self._flush_parity(flush_phase, cursor, ctx), self._item_phase(ctx, phase, cursor), 1)
            if cutlass.const_expr(not self.w0_tables):
                if warp_idx == self.table_warp:
                    self._gate_tables(ctx, log_alpha, history_value, batch_idx, head_idx, slot, base, hist_len,
                                      valid_len, lane, flush,
                                      history_u=(gate_u0, gate_u1, gate_u2) if self.gate_in_ahead else None)
                    cute.arch.mbarrier_arrive(ctx["gate_tables_ready"])
            self._mwait(ctx, ctx["gate_tables_ready"], phase, cursor)
            U.fence_after_sync()
            if cutlass.const_expr(self.state_fp8 and not (self.fp8_kq_free_x and self._kq_fixed_grid())):
                # float8_e4m3fn: each conv warp multiplies its window rows' scales (sXScale, its own conv's) into the
                # gate table's masked target gates. After gate_tables_ready (the table's writer), before barrier 6 below
                # (the solve's RHS reads sTargetGate before inverse_ready, so W0 cannot do it). (not with
                # fixed K / Q grid, where the gate table holds the constant scale already.)
                self._fp8_scale_target_gates(ctx, tid)
        else:
            if warp_idx == self.sep_table_warp:
                log_alpha, history_value = self._gate_inputs(ctx, batch_idx, head_idx, slot, base, hist_len, valid_len,
                                                         lane)
                self._gate_tables(ctx, log_alpha, history_value, batch_idx, head_idx, slot, base, hist_len, valid_len,
                                  lane, flush)
                if cutlass.const_expr(self._bal(self.BAL_WAIT_MERGE_T)):
                    # the tables toward W0 (named barrier 11, W0 + this warp: 64 threads) and toward the math
                    # warps (32 arrivals on gram_a_ready, their one wait before D).
                    named_barrier_arrive(NBAR_TABLES_TO_W0, 64)
                    cute.arch.mbarrier_arrive(ctx["gram_a_ready"])
        # gate_tables_ready: the table warp's (warp 2; sep_table_warp: 3 for float8_e4m3fn T5..T8) gate tables to W0's
        # panel and to every math warp's later reads; the other math warps arrive at once.
        if cutlass.const_expr(self.small_batch):
            cute.arch.mbarrier_arrive(ctx["gate_tables_ready"])
        elif cutlass.const_expr(not self.smem_conv):
            # gate_tables_ready toward W0: named barrier 11 (math arrives, W0 syncs; 160 threads); the math warps' own
            # acquire is barrier 6. racecheck flags RAW on every multi-item launch: math warp 2's STS of the sDecay /
            # sCumLogGate / sLastHistGate tables -> W0's reads of them after the sync (_coefficient_panel_row, the
            # g-ring append in _w0_item). racecheck reports no hazard for this write -> arrive -> sync -> read shape in
            # isolation (owner probe `pcr`), and no probe reproduces the class; classified the float8_e4m3fn
            # form (see W0's sync in _coefficient_panel_row). False positive: see RACECHECK NOTE above NBAR_RETIRE.
            # (float8_e4m3fn T5..T8, the writer is math warp 3 (sep_table_warp); same SMEM range 0xd310..0xd52f.)
            if cutlass.const_expr(not self._bal(self.BAL_WAIT_MERGE_T)):
                named_barrier_arrive(NBAR_TABLES_TO_W0, 160)
        if cutlass.const_expr(self.state_narrowed and not self.state_fp8):
            # SS's FP16 operand copy of the stored checkpoint for R (non-flush; on flush the fold drain writes it),
            # after the gate tables (and the fused conv), which measured faster than before them.
            self._stage_state_operand(ctx, flush, slot, head_idx, tid % 128, self._item_phase(ctx, phase, cursor))
        if cutlass.const_expr(self.state_fp8 and self.tokens < 6):
            # float8_e4m3fn flush, T <= 5: the fold's FP16 Kt from the staged old-K codes (in place in SKT), while the
            # new Gram runs; published to the fold by the fence here and d_ready. (T >= 6: after the tables barrier,
            # below.)
            if flush:
                if cutlass.const_expr(self.fp8_kexp_skip_w2):
                    # T 1..4: the three math warps other than the table warp (warp 2; warp 5 at T1).
                    # The table warp builds the gate tables first and is the last math warp at the tables barrier
                    # below; the others would otherwise wait there. Expansion thread index: the table warp's lanes map
                    # to 96..127 (unused), the others to 0..95.
                    kexp_tw = self.table_warp if self.smem_conv else self.sep_table_warp
                    if warp_idx != kexp_tw:
                        self._expand_old_k_fp8(ctx, (tid % 128 + (96 - 32 * kexp_tw) % 128) % 128,
                                              self._item_phase(ctx, phase, cursor), hist_len, 96)
                else:
                    self._expand_old_k_fp8(ctx, tid % 128, self._item_phase(ctx, phase, cursor), hist_len)
        d_early = self._d_early()
        if cutlass.const_expr(d_early):
            # Early D: the old U (u_full: W1's 32 noinc arrivals) and, on non-flush items (T in FP8_D_EARLY_FLUSH_T:
            # every item), D = weights x old U into TMEM cols 32.. here, before the Gram waits below: float8_e4m3fn's TMEM A
            # is cols 0..31, so D's columns are not read by the new / history Gram; the previous item's readers of D (H:
            # h_done; flush: the fold halves F0 / F1, fold_done, drained by these warps) completed before its retire.
            # The weights came with gate_tables_ready above.
            self._mwait(ctx, ctx["u_full"], phase, cursor)
            U.fence_after_sync()
            if cutlass.const_expr(self._d_early_flush()):
                if flush:
                    # (see gdp_stages.FP8_D_SINGLE_ROUNDING): early flush D, the two-rounding form fl16(fl16(c) code) where
                    # _fp8_d_form is True or "all_pack" (fused T6); old = single rounding fl16(fl32(c) code)
                    # (FP8_D_SINGLE_ROUNDING = True).
                    self._build_d(tiled_mma_h, tmem_base, tid % 128, ctx["sOldU"], sHistWeight, 64, False,
                                  self.fold_split)
                else:
                    self._build_d(tiled_mma_h, tmem_base, tid % 128, ctx["sOldU"], sHistWeight, 32, True)
            else:
                if not flush:
                    self._build_d(tiled_mma_h, tmem_base, tid % 128, ctx["sOldU"], sHistWeight, 32, True)
        # gram_done(j) is acquired before any TMEM-A write (16-bit: the D upload overlaps A's cols 32..63; float8_e4m3fn's
        # A is cols 0..31, which is why the fused FP8 early D upload above may precede this wait) and as the ABA guard
        # of the non-flush gram_a_ready wait below (16-bit: its second completion; gram_done(j) follows gram_a_ready's
        # first completion of item j in W1's order. float8_e4m3fn: its only completion). (
        # BAL_WAIT_MERGE_T: gram_a_ready completes once per item, after W1's commit that follows the item's last Gram, so
        # it implies gram_done(j) and needs no ABA guard; the math warps wait it alone.)
        wait_merge = self._bal(self.BAL_WAIT_MERGE_T)
        fused_u = self._bal_f("U")
        if cutlass.const_expr(wait_merge):
            # one wait (gram_a_ready: the item's last Gram, old U, the gate tables). T >= 6 flush items take it
            # here, before the old-K expansion (whose STS stay after the new Gram's SMEM reads, as below).
            if cutlass.const_expr(self.tokens >= 6):
                if flush:
                    self._mwait(ctx, ctx["gram_a_ready"], phase, cursor)
        else:
            self._mwait(ctx, ctx["gram_done"], phase, cursor)
            if cutlass.const_expr(self.small_batch):
                self._mwait(ctx, ctx["gate_tables_ready"], phase, cursor)
            else:
                # gate_tables_ready among the math warps: named barrier 6 (math syncs, 128 threads); warp 2's table
                # writes precede its arrive in program order. racecheck: no hazard on this edge (RACECHECK NOTE above
                # NBAR_RETIRE).
                named_barrier_sync(NBAR_TABLES_TO_MATH, 128)
        if cutlass.const_expr(self.state_fp8 and self.tokens >= 6):
            # float8_e4m3fn flush, T >= 6 (klate8): the old-K expansion after gram_done and the tables
            # barrier, so its 12 KB of Kt STS do not overlap the new Gram MMA's SMEM operand reads (the STS, not the
            # LDS / cvt / HMUL2, measured the largest expansion cost). Post about -0.25 / -0.4 us at T8 B64 / B128
            # (order-balanced), -0.1..-0.25 at T6, and no T6..T8 norm-off spill (2 LDL / 2 STL otherwise).
            # At T 2..4 the same move is +0.8..1.6 us (warps 3..5 lose their
            # idle window at the tables barrier) and at T5 it spills, so T <= 5 keep the placement above. Still
            # published to the fold by the expansion's own fence and d_ready.
            if flush:
                self._expand_old_k_fp8(ctx, tid % 128, self._item_phase(ctx, phase, cursor), hist_len)
        # gram_done: the new Gram is complete. On non-flush items the history Gram's completion (second gram_a_ready)
        # also frees TMEM A.
        if not flush:
            if cutlass.const_expr(wait_merge or fused_u):
                # once per item (this item's parity).
                self._mwait(ctx, ctx["gram_a_ready"], phase, cursor)
            elif cutlass.const_expr(self.state_fp8):
                # float8_e4m3fn: gram_a_ready completes once per non-flush item (the history Gram's commit);
                # phase ^ flush_phase = parity of the processed non-flush items. gram_done(j) above is the ABA guard.
                cute.arch.mbarrier_wait(ctx["gram_a_ready"], self._item_phase(ctx, phase, cursor) ^ self._flush_parity(flush_phase, cursor, ctx))
            else:
                # Second gram_a_ready completion of this non-flush item.
                cute.arch.mbarrier_wait(ctx["gram_a_ready"], self._flush_parity(flush_phase, cursor, ctx) ^ 1)
            U.fence_after_sync()
            if cutlass.const_expr(not (wait_merge or fused_u or d_early)):
                self._mwait(ctx, ctx["u_full"], phase, cursor)
                U.fence_after_sync()
            if cutlass.const_expr(not d_early):
                self._build_d(tiled_mma_h, tmem_base, tid % 128, ctx["sOldU"], sHistWeight, 32, True)
            if warp_idx == self.hist_gram_warp:
                self._store_history_gram(tiled_mma_hist_gram, tmem_base, lane, ctx["sHistGram"],
                                         2.0 ** -9 if self.state_fp8 else None)
        else:
            # Flush: the new Gram (gram_done above) is TMEM A's only reader. Kt is the staged FP16 ring rows, acquired
            # by W1 itself before the fold; math does not touch SKT (float8_e4m3fn: the math warps expanded Kt in SKT
            # above (_expand_old_k_fp8), published to W1's fold by its fence and d_ready).
            U.fence_after_sync()
            if cutlass.const_expr(wait_merge):
                if cutlass.const_expr(self.tokens < 6):
                    self._mwait(ctx, ctx["gram_a_ready"], phase, cursor)
            elif cutlass.const_expr(fused_u):
                self._mwait(ctx, ctx["gram_a_ready"], phase, cursor)
            elif cutlass.const_expr(not d_early):
                self._mwait(ctx, ctx["u_full"], phase, cursor)
            U.fence_after_sync()
            if cutlass.const_expr(not (d_early and self._d_early_flush())):
                # (see gdp_stages.FP8_D_SINGLE_ROUNDING): flush D, the two-rounding form fl16(fl16(c) code) where _fp8_d_form is
                # True or "all_pack"; otherwise the single rounding fl16(fl32(c) code) (gdp_stages.FP8_D_SINGLE_ROUNDING = True).
                self._build_d(tiled_mma_h, tmem_base, tid % 128, ctx["sOldU"], sHistWeight, 64, False,
                              self.fold_split)
        if not flush:
            # Wait for the deferred tcgen05.st of D before d_ready.
            cute.arch.fence_view_async_tmem_store()
        # Publishes the hist_gram_warp's SC (history Gram) STS to H's async-proxy reads: the only generic math-warp
        # writes before d_ready that an async-proxy op after it reads (the narrowed SS copy and the fused conv's SX
        # rows carry their own fences), so only that warp on non-flush items fences (the same
        # warp as the STS).
        if not flush:
            if warp_idx == self.hist_gram_warp:
                cute.arch.fence_view_async_shared()
        U.fence_before_sync()
        if cutlass.const_expr(self.small_batch):
            cute.arch.mbarrier_arrive(ctx["d_ready"])
        else:
            # d_ready: named barrier 5 (math arrives, W1 syncs; 160 threads). racecheck: no hazard on this edge
            # (RACECHECK NOTE above NBAR_RETIRE).
            if cutlass.const_expr(self.math_flush_f0):
                # math_flush_f0: flush items publish D / Kt to math warp 2's F0 (d_ready mbarrier); non-flush ones to W1's H.
                if flush:
                    cute.arch.mbarrier_arrive(ctx["d_ready"])
                    if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == 2:
                        self._math_issue_fold0(ctx, tmem_base, self._item_phase(ctx, phase, cursor), self._flush_parity(flush_phase, cursor, ctx))
                else:
                    named_barrier_arrive(NBAR_D_READY, 160)
            else:
                named_barrier_arrive(NBAR_D_READY, 160)
        if flush:
            if cutlass.const_expr(self.state_fp8):
                self._fold_requant_fp8(ctx, tiled_mma_fold, tmem_base, tid % 128, slot, head_idx, sLastHistGate[0],
                                       self._item_phase(ctx, phase, cursor), self._flush_parity(flush_phase, cursor, ctx))
            else:
                shared_sr_noise = Uint32(0)
                if cutlass.const_expr(self.stochastic_rounding):
                    seed = Uint32(ctx["seed"][0]) if seed_word is None else seed_word
                    if cutlass.const_expr(self.state_dtype == "bfloat16"):
                        # BF16 drops 16 mantissa bits per value: cvt.rs.bf16x2 takes rbits[15:0] / [31:16].
                        shared_sr_noise = seed
                    else:
                        # FP16 drops 13 mantissa bits per value: cvt.rs.f16x2 takes rbits[12:0] / [28:16].
                        shared_sr_noise = seed & Uint32(0x1FFF1FFF)
                for half in cutlass.range_constexpr(2):
                    self._mwait(ctx, ctx["fold_done"][half], flush_phase, cursor, 1)
                    if cutlass.const_expr(self.state_dtype != "float32"):
                        self._mwait(ctx, ctx["state_full"][half], phase, cursor)
                    U.fence_after_sync()
                    folded, tTR_cAcc = self._drain_fold_contig(tiled_mma_fold, tmem_base, tid % 128)
                    U.fence_before_sync()
                    if cutlass.const_expr(half == 0):
                        # Only F1 waits for the F0 drain (fold_free[0]).
                        if cutlass.const_expr(self.small_batch):
                            cute.arch.mbarrier_arrive(ctx["fold_free"][half])
                        else:
                            # fold_free[0]: named barrier 13 (math arrives, 160 threads). racecheck: no hazard on this
                            # edge (RACECHECK NOTE above NBAR_RETIRE).
                            named_barrier_arrive(NBAR_FOLD0_FREE, 160)
                    if cutlass.const_expr(self.state_narrowed):
                        fold_store = self._write_fold_narrowed(ctx, folded, tTR_cAcc, half, sLastHistGate[0],
                                                               shared_sr_noise, slot, head_idx)
                    else:
                        self._write_fold_contig(folded, tTR_cAcc, ctx["sState_words"], half,
                            sLastHistGate[0], shared_sr_noise)
                    cute.arch.fence_view_async_shared()
                    if cutlass.const_expr(self.small_batch):
                        cute.arch.mbarrier_arrive(ctx["store_ready"][half])
                    else:
                        # store_ready[half] toward W1: named barrier 14 + half (math arrives, 160 threads). racecheck: no
                        # hazard on this edge (RACECHECK NOTE above NBAR_RETIRE).
                        named_barrier_arrive(NBAR_STORE_READY_W1 + half, 160)
                        if cutlass.const_expr(not self.state_narrowed):
                            # store_ready[half] toward W0: named barrier 7 + half (math arrives, 160 threads). The
                            # store_ready mbarriers are used only on the small-batch path. racecheck: no hazard on this
                            # edge (RACECHECK NOTE above NBAR_RETIRE). (state_narrowed: W0 stores nothing.)
                            named_barrier_arrive(NBAR_STORE_READY_W0 + half, 160)
                    if cutlass.const_expr(self.state_narrowed):
                        self._store_fold_narrowed(*fold_store)
        batch_idx, head_idx = self._late_item_index(ctx, batch_idx, head_idx, cursor)
        norm = None
        if cutlass.const_expr(self.gated_norm_eps is not None):
            # The gated norm's gate / weight words (an in_proj output; the math warps are past their PDL wait), issued
            # here so that their latency hides under the R / H wait, the drains and the solve.
            if cutlass.const_expr(self.gated_norm_impl == "epilogue_smem_rows"):
                norm = (norm_early, Int32(ctx["sHistGram"].iterator.toint()))
            elif cutlass.const_expr(self.norm_spread):
                norm = gated_norm.prefetch4(ctx["norm_z"], ctx["norm_w"], batch_idx, head_idx,
                                            self._norm_spread_warp(warp_idx), lane,
                                            self.tokens, "z" in self.batch_plan["wide_rows"])
            else:
                norm = gated_norm.prefetch(ctx["norm_z"], ctx["norm_w"], batch_idx, head_idx, warp_idx, lane,
                                           self.tokens, "z" in self.batch_plan["wide_rows"])
        if cutlass.const_expr(self.small_batch):
            self._mwait(ctx, ctx["r_done"][1], phase, cursor)
        # Off the small-batch path the math warps wait h_done alone: W1 commits h_done after r_done[1] (tcgen05.commit
        # tracks every earlier tcgen05 op of the thread), so its completion implies R's; W0 still observes every
        # r_done[1] phase.
        self._mwait(ctx, ctx["h_done"], phase, cursor)
        U.fence_after_sync()
        if cutlass.const_expr(self.state_fp8):
            # float8_e4m3fn: R ran on the E4M3 codes; each value takes its dv row's scale (non-flush: the loaded one,
            # whose TMA completion state_full[0] this thread acquires here; flush: the new one, _fold_requant_fp8);
            # the target rows' scales are in sTargetGate (_gate_tables).
            initial, initial_coords = self._drain_rows(tiled_mma_r, tmem_base, 0, tid % 128, self.drain_cols)
            if cutlass.const_expr(not self._bal_scale()):
                # (BAL_SCALE_IN_GRAMA_T: the scale row came with gram_a_ready, waited before D.)
                if not flush:
                    self._mwait(ctx, ctx["state_full"][0], phase, cursor)
            sStateScale = ctx["sStateScale"]
            if cutlass.const_expr(self.FP8_SCALE_NEW_ROW):
                # flush items read the requant's new scales from sStateScaleNew.
                sStateScale = cute.make_tensor(cute.make_ptr(Float32, sel(
                    flush, Int32(ctx["sStateScaleNew"].iterator.toint()), Int32(sStateScale.iterator.toint()), Int32),
                    cute.AddressSpace.smem, assumed_align=128), cute.make_layout(64))
            row_scale = [sStateScale[initial_coords[i][0]] for i in range(self.drain_cols // 2)]
            if cutlass.const_expr(self.fp8_sep_forms):
                # value pairs as FMUL2 / FFMA2 (the same IEEE operations per lane, half the instructions).
                projection = [v for i in range(0, self.drain_cols // 2, 2) for v in cute.arch.mul_packed_f32x2(
                    (row_scale[i], row_scale[i + 1]), (initial[i], initial[i + 1]))]
                if not flush:
                    historical = self._drain(tiled_mma_h, tmem_base, 64, tid % 128, self.drain_cols)
                    gated_scale = [sLastHistGate[0] * row_scale[i] for i in range(self.drain_cols // 2)]
                    for i in cutlass.range_constexpr(0, self.drain_cols // 2, 2):
                        projection[i], projection[i + 1] = cute.arch.fma_packed_f32x2(
                            (gated_scale[i], gated_scale[i + 1]), (initial[i], initial[i + 1]),
                            (historical[i], historical[i + 1]))
            else:
                projection = [row_scale[i] * initial[i] for i in range(self.drain_cols // 2)]
                if not flush:
                    historical = self._drain(tiled_mma_h, tmem_base, 64, tid % 128, self.drain_cols)
                    for i in cutlass.range_constexpr(self.drain_cols // 2):
                        projection[i] = (sLastHistGate[0] * row_scale[i]) * initial[i] + historical[i]
        else:
            initial = self._drain(tiled_mma_r, tmem_base, 0, tid % 128, self.drain_cols)
            projection = [initial[i] for i in range(self.drain_cols // 2)]
            if not flush:
                historical = self._drain(tiled_mma_h, tmem_base, 64, tid % 128, self.drain_cols)
                for i in cutlass.range_constexpr(self.drain_cols // 2):
                    projection[i] = sLastHistGate[0] * initial[i] + historical[i]
        if cutlass.const_expr(self.small_batch):
            cute.arch.mbarrier_arrive(ctx["staging_done"])
            self._mwait(ctx, ctx["staging_done"], phase, cursor)
        else:
            # staging_done: named barrier 9 (math syncs, 192 threads). racecheck: no hazard on this edge (RACECHECK
            # NOTE above NBAR_RETIRE).
            named_barrier_sync(NBAR_STAGING_DONE, 192)
        # This item's rows; the views keep the tensors' strides.
        diagnostic_rows = ctx["diagnostic_u"][self._row("diagnostic_u", ctx["diagnostic_u"], batch_idx), None, head_idx,
                                              None, None]
        ring_rows = pool_get(ctx["u_ring"], slot, head_idx, None, None, None)
        output_rows = ctx["out"][self._row("out", ctx["out"], batch_idx), None, head_idx, None]
        if cutlass.const_expr(self.v_addr_form == "solve"):
            flush_late = self._phase_flag(opaque(hist_len), ctx["flush_min"], ctx.get("phase_path"))
            sV = cute.make_tensor(cute.make_ptr(Float16,
                sel(flush_late, ctx["v_addr_flush"], ctx["v_addr_nonflush"], Int32),
                cute.AddressSpace.smem, assumed_align=128), ctx["v_layout"])
            sV_hi = cute.make_tensor(cute.make_ptr(Float16,
                sel(flush_late, ctx["v_addr_flush"] + 6144, ctx["v_addr_nonflush"], Int32),
                cute.AddressSpace.smem, assumed_align=128), ctx["v_layout"])
        args = (projection, ctx["sPanel"], sV, ctx["sEpilogueScratch"], ctx["inverse_ready"], self._item_phase(ctx, phase, cursor), diagnostic_rows,
                ring_rows, output_rows, valid_len, warp_idx, lane)
        tables = {"sTargetGate": sTargetGate, "sOutRowOffset": sOutRowOffset, "sV_hi": sV_hi, "norm": norm}
        if cutlass.const_expr(self.state_fp8):
            # E4M3 U ring: the amax exchange table and this item's u_scale [R, 3] as a flat [3R] view (slot-dense).
            u_scale_slot = pool_get(ctx["u_scale"], slot, head_idx, None, None)
            tables["sUAmax"] = ctx["sUAmax"]
            tables["u_scale_rows"] = cute.make_tensor(u_scale_slot.iterator, cute.make_layout(3 * self.ring_slots))
            tables["u_scale_delta"] = ctx.get("u_scale_delta")
            # Compact panel: the item's retire runs inside _solve_output (_fp8_u_tail), before the U quantization.
            tables["retire"] = retire
            if cutlass.const_expr(self.fp8_u_transpose and self._fused_u_xpose):
                # (fused): warps 0..2 in UW (bytes 1920 w ..), warp 3 in the tail buffer, whose bytes
                # 1920..2431 hold the amax table.
                w = warp_idx % 4
                uw = Int32(ctx["sEpilogueScratch"].iterator.toint()) - 4096
                tail = Int32(ctx["u_xpose_tail"].toint())
                tables["u_xpose"] = sel(w == 3, tail, uw + w * (24 * self.FP8_U_XPOSE_ROW), Int32)
                tables["sUAmax"] = cute.make_tensor(cute.recast_ptr(ctx["u_xpose_tail"] + 24 * self.FP8_U_XPOSE_ROW,
                                                                    dtype=Float32), cute.make_layout(128))
            elif cutlass.const_expr(self.fp8_u_transpose):
                # this warp's 1,920-B transpose rows (warps 0, 1: fp8_free_sx; 2, 3: fp8_free_ss + 4096).
                # unsigned remainders (warp_idx's sign is hidden by make_warp_uniform).
                unsigned = not self.smem_conv and self.tokens in self.UNSIGNED_WARP_T
                w = warp_idx % 4
                if cutlass.const_expr(unsigned):
                    w = Int32(Uint32(warp_idx) & Uint32(3))
                tables["u_xpose"] = sel(w < 2, Int32(ctx["fp8_free_sx"].toint()),
                                        Int32(ctx["fp8_free_ss"].toint()) + 4096, Int32) \
                    + (w & Int32(1) if unsigned else w % 2) * (24 * self.FP8_U_XPOSE_ROW)
        if cutlass.const_expr(self.short_one_copy or (self.state_fp8 and self.smem_conv and self.fp8_solve_one_copy)):
            # One copy for every valid_len (the rows of tokens >= valid_len are +0 in SMEM; only the stores see it).
            self._solve_output(*args, True, masked_stores=True, **tables)
        else:
            # An unmasked copy for full windows, the masked one otherwise.
            if valid_len == self.tokens:
                self._solve_output(*args, True, **tables)
            else:
                self._solve_output(*args, False, **tables)
        if cutlass.const_expr(self.gated_norm_eps is not None and self.gated_norm_impl == "epilogue_smem_rows"
                              and not (self.state_fp8 and self.compact_panel)):
            # (FP8 compact panel: inside _fp8_u_tail, before the item's retire.)
            gated_norm.norm_smem_rows(norm[0], norm[1], output_rows, valid_len, warp_idx, lane, self.tokens,
                                        self.gated_norm_eps, self.zero_inactive_out, self.shared_row_defer)
        # The g-ring append is done by W0 (_w0_item).

    @cute.jit
    def _gate_inputs(self, ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, lane, gate_a=None,
                     prefetched=None):
        """Math warp 2 (W0 when w0_tables): lane t's log_alpha (t < valid_len) and history g value (t < P). gate_a: the
        lane's a logit (raw_gates) or log_alpha, already loaded. prefetched: (A_log, dt_bias, history g value), loaded
        by the caller with gate_a."""
        log_alpha = Float32(0.0)
        if lane < valid_len:
            if cutlass.const_expr(prefetched is not None and self.raw_gates):
                log_alpha = gate_log_alpha(gate_a, prefetched[0], prefetched[1], self.g_clamp, self.state_fp8,
                                           self._fp8_gate_log1p_dsl())
            elif cutlass.const_expr(gate_a is not None and self.raw_gates):
                log_alpha = gate_log_alpha(gate_a, ctx["gate_params"][0, head_idx], ctx["gate_params"][1, head_idx],
                                           self.g_clamp, self.state_fp8, self._fp8_gate_log1p_dsl())
            elif cutlass.const_expr(gate_a is not None):
                log_alpha = gate_a
            elif cutlass.const_expr(self.raw_gates):
                # log_alpha = -exp(A_log) softplus(a + dt_bias) from the in_proj logit
                log_alpha = gate_log_alpha(
                    ctx["gate_logits"][self._row("gate_logits", ctx["gate_logits"], batch_idx * self.tokens + lane),
                                       3 * self.heads + head_idx],
                    ctx["gate_params"][0, head_idx], ctx["gate_params"][1, head_idx], self.g_clamp,
                    self.state_fp8, self._fp8_gate_log1p_dsl())
            else:
                log_alpha = ctx["log_alpha"][batch_idx, lane, head_idx]
        if cutlass.const_expr(prefetched is not None):
            return log_alpha, prefetched[2]
        history_g = pool_get(ctx["g_ring"], slot, head_idx, None)
        history_value = Float32(0.0)
        if lane < hist_len:
            entry = base + lane
            if cutlass.const_expr(not self.banked):
                entry = sel(entry < self.ring_slots, entry, entry - self.ring_slots, Int32)
            history_value = history_g[entry]
        return log_alpha, history_value

    @cute.jit
    def _gate_tables(self, ctx, log_alpha, history_value, batch_idx, head_idx, slot, base, hist_len, valid_len, lane,
                     flush=None, history_u=None):
        """Math warp 2 (W0 when w0_tables): sLastHistGate ([exp(g_last), g_last]), the 48 history weights, the
        cumulative gates and their exps, the per-target gate (sTargetGate) and epilogue rows (sOutRowOffset), and the
        causal token-pair decay table sDecay. float8_e4m3fn (flush: the item's flush flag, required): also sXScale,
        and the history weights carry s_k x 2^8 (flush) / 2^9 (non-flush)."""
        sCumLogGate = ctx["sCumLogGate"]
        sGateExp = ctx["sGateExp"]
        sHistWeight = ctx["sHistWeight"]
        sLastHistGate = ctx["sLastHistGate"]
        sDecay = ctx["sDecay"]
        sTargetGate = ctx["sTargetGate"]
        sOutRowOffset = ctx["sOutRowOffset"]
        if cutlass.const_expr(self.state_fp8):
            # E4M3 K / Q: this lane's history K-row scales (entries 3 lane + u, lane < P) and its SX row's scale.
            assert flush is not None, "float8_e4m3fn gate tables need the item's flush flag"
            sXScale = ctx["sXScale"]
            history_k_scales, history_u_scales, x_scale = self._fp8_row_scales(ctx, batch_idx, head_idx, slot, base, hist_len, valid_len,
                                                             lane, history_u)
        final_lane = sel(hist_len > 0, hist_len - 1, 0, Int32)
        g_last = cute.arch.shuffle_sync(history_value, final_lane)
        if lane == 0:
            sLastHistGate[0] = cute.math.exp(g_last, fastmath=True)
            sLastHistGate[1] = g_last
        # Invariant W48: all 48 weights are written every item on both paths (lanes >= hist_len write +0.0). _build_d's
        # unpredicated D upload multiplies weights[entry >= 3P] by the zero-filled UW rows; a stale or uninitialized
        # weight there could be NaN / Inf. Do not narrow this.
        history_lanes = 16
        if lane < history_lanes:
            weight = Float32(0.0)
            if lane < hist_len:
                weight = cute.math.exp(g_last - history_value, fastmath=True)
            for update in cutlass.range_constexpr(3):
                if cutlass.const_expr(self.state_fp8):
                    # Flush: D = FP16(fl(w fl(s_k 2^8)) u) with Kt = code (p2: 2^8 F; _expand_old_k_fp8; the FP8
                    # standard's declared fold, |D| <= 0.57 amax_k |w u|). Non-flush: D = FP16(fl(w fl(s_k 2^9)) u) with
                    # SC = RN16(G_code 2^-9) (_store_history_gram; 2^9 is the one power of two for which SC cannot
                    # overflow and D overflows only above 57316 / amax_k). Lanes >= P: 0 x 0. (Branch-free: a lane < 8
                    # branch here measured +0.8 % post.) E4M3 U ring: the U-row scale too, c = fl(fl(w fl(s_k 2^p)) s_u)
                    # (FP8 standard section 1: c_e = RN(RN(w_e s_k,e 2^8) s_u,e)); D = FP16(fl(c code)) from the
                    # expanded codes (_build_d).
                    c_weight = (weight * (history_k_scales[update] * sel(
                        flush, Float32(2.0 ** 8), Float32(2.0 ** 9), Float32))) * history_u_scales[update]
                    if cutlass.const_expr(self._fp8_d_form() is True):
                        # c rounded once to FP16 here (entry e at byte 2 e), so _build_d's D = fl16(c16 u)
                        # is one HMUL2 per code pair (no widen / FMUL2 / pack); see
                        # gdp_stages.FP8_D_SINGLE_ROUNDING. This c16 also feeds the flush fold's D; the single-rounding flush D uses the
                        # FP32 c below (sHistWeight[e] = c) (gdp_stages.FP8_D_SINGLE_ROUNDING = True).
                        weights16 = cute.make_tensor(cute.make_ptr(Float16, sHistWeight.iterator.toint(),
                                                                   cute.AddressSpace.smem, assumed_align=16),
                                                      cute.make_layout(96))
                        weights16[3 * lane + update] = c_weight.to(Float16)
                    else:
                        sHistWeight[3 * lane + update] = c_weight
                        if cutlass.const_expr(self._fp8_d16_table()):
                            # also c16 = RN16(c) at byte 192 + 2 e (every item, branch-free), the value each
                            # math thread's non-flush _build_d packed from the FP32 quad.
                            weights16 = cute.make_tensor(cute.make_ptr(Float16, sHistWeight.iterator.toint() + 192,
                                                                       cute.AddressSpace.smem, assumed_align=16),
                                                          cute.make_layout(48))
                            weights16[3 * lane + update] = c_weight.to(Float16)
                else:
                    sHistWeight[3 * lane + update] = weight
        cumulative = Float32(0.0)
        owned_prefix = Float32(0.0)
        if cutlass.const_expr(self.state_fp8 and (self.smem_conv or self.SEP_OWNED_PREFIX)):
            # float8_e4m3fn, fused and separate: each lane sums only its own prefix (tokens <= lane, < valid_len),
            # in the same token order, so owned_prefix is the same value without the per-token lane select; lanes
            # >= T (T < 8) take every token, the final prefix, as below. One ISETP + FADD per token instead of
            # ISETP + FADD + ISETP + FSEL.
            limit = sel(valid_len < lane + 1, valid_len, lane + 1, Int32)
            for token in cutlass.range_constexpr(self.tokens):
                token_log_alpha = cute.arch.shuffle_sync(log_alpha, token)
                if token < limit:
                    owned_prefix += token_log_alpha
        else:
            for token in cutlass.range_constexpr(self.tokens):
                token_log_alpha = cute.arch.shuffle_sync(log_alpha, token)
                if token < valid_len:
                    cumulative += token_log_alpha
                owned_prefix = sel(lane == token, cumulative, owned_prefix, Float32)
        if cutlass.const_expr(self.tokens < 8 and not (self.state_fp8 and (self.smem_conv or self.SEP_OWNED_PREFIX))):
            # Lanes T..7 (tokens that do not exist) carry the final prefix, as an 8-token loop with log_alpha = 0 past
            # valid would leave them: every decay toward such a target is then exp(<= 0), finite, and its zero Gram rows
            # give exact-zero coefficients (exp(prefix_t - prefix_s) could otherwise overflow FP32).
            owned_prefix = sel(lane >= self.tokens, cumulative, owned_prefix, Float32)
        # One exp per lane; lanes < 8 are stored.
        gate_exp_lane = cute.math.exp(owned_prefix, fastmath=True)
        if lane < 8:
            sCumLogGate[lane] = owned_prefix
            sGateExp[lane] = gate_exp_lane
        # sTargetGate[c] = the gate exp of target c's token: c // 3 for U targets (c < query_row), c - query_row for
        # queries.
        query_row = self.query_row
        if cutlass.const_expr(query_row < 24):
            # Compact panel: query targets 3T.. (targets past 3T + 7 clamp to token 7).
            col_token = sel(lane < query_row, self._lane_div3(lane), sel(lane - query_row < 8, lane - query_row, 7, Int32),
                            Int32)
        else:
            col_token = sel(lane < 24, self._lane_div3(lane), lane - 24, Int32)
        if cutlass.const_expr(self.state_fp8 and self.smem_conv):
            # E4M3 K / Q, fused kernel: the window rows' scales come from the conv after this table (sXScale, written
            # by the conv lanes), so the table holds the gate masked to the live rows (x_scale = 1 or +0; exact) and
            # the conv's warps multiply each row's scale in (_fp8_scale_target_gates, after gate_tables_ready, before
            # barrier 6): fl(fl(gate x 1) x s_x) = fl(gate x s_x), the separate kernel's value bit for bit.
            sTargetGate[lane] = cute.arch.shuffle_sync(gate_exp_lane, col_token) * x_scale
        elif cutlass.const_expr(self.state_fp8):
            # E4M3 K / Q: R and H project the codes, so each target's gate carries its row's scale (RHS = V - gate s_x
            # x projection_code); sXScale feeds W0's panel.
            sTargetGate[lane] = cute.arch.shuffle_sync(gate_exp_lane, col_token) * x_scale
            if cutlass.const_expr(not self._kq_pair_folded()):
                sXScale[lane] = x_scale
        else:
            sTargetGate[lane] = cute.arch.shuffle_sync(gate_exp_lane, col_token)
        # Per-target destination row (elements) for the epilogue: the U-ring row for U targets, the out row for
        # queries.
        if cutlass.const_expr(not self.state_fp8):
            epi_token = col_token
        elif cutlass.const_expr(query_row < 24):
            epi_token = sel(lane < query_row, self._lane_div3(lane), sel(lane - query_row < 8, lane - query_row, 7, Int32),
                            Int32)
        else:
            epi_token = sel(lane < 24, self._lane_div3(lane), lane - 24, Int32)
        if cutlass.const_expr(self.banked):
            epi_slot = self._append_slot0(base, hist_len, ctx["flush_min"]) + epi_token
        else:
            epi_slot = (base + hist_len) % self.ring_slots + epi_token
            epi_slot = sel(epi_slot < self.ring_slots, epi_slot, epi_slot - self.ring_slots, Int32)
        epi_ring = pool_get(ctx["u_ring"], slot, head_idx, None, None, None)
        epi_out = ctx["out"][batch_idx, None, head_idx, None]
        sOutRowOffset[lane] = sel(lane < query_row,
            Int32(cute.crd2idx((epi_slot, lane - 3 * epi_token, 0), epi_ring.layout)),
            Int32(cute.crd2idx((epi_token, 0), epi_out.layout)), Int32)
        # Token-pair decays sDecay for W0's panel.
        pair_scale_q = None
        if cutlass.const_expr(self._kq_pair_folded() and self._q_full_range()):
            pair_scale_q = Float32(self._q_pair_scale())
        target_token = lane % 8
        target_prefix = cute.arch.shuffle_sync(owned_prefix,
            target_token)
        for pair_tile in cutlass.range_constexpr(2):
            source_token = lane // 8 + 4 * pair_tile
            source_prefix = cute.arch.shuffle_sync(owned_prefix,
                source_token)
            # decay = exp(prefix_t - prefix_s), stored negated (U targets) and plain (queries), each masked to the
            # causal entries s_tok <= t_tok with +0 (the solve's query mask; the U targets' unread upper blocks).
            decay = cute.math.exp(target_prefix - source_prefix, fastmath=True)
            decay_q = decay
            if cutlass.const_expr(self._kq_pair_folded()):
                # the new Gram's constant pair scale c^2 rides on the decay (W0 applies no sXScale).
                if cutlass.const_expr(self._q_full_range()):
                    # query targets' pair scale s_k s_q = fl32(fl32(c^2) x scale) (an immediate).
                    decay_q = decay * pair_scale_q
                decay = decay * Float32(KQ_GRID_SCALE_SQ)
                if cutlass.const_expr(not self._q_full_range()):
                    decay_q = decay
            causal = source_token <= target_token
            sDecay[source_token, (target_token, 0)] = sel(causal, -decay, Float32(0.0), Float32)
            sDecay[source_token, (target_token, 1)] = sel(causal, decay_q, Float32(0.0), Float32)

    def _kq_fixed_grid(self):
        """Trace time: float8_e4m3fn K / Q on the fixed K / Q grid fl32(1/448) in this kernel. The fused kernel: its conv's
        fp8_kq_fixed_scale. The separate GDP: its conv's (conv.KQ_FIXED_SCALE)."""
        if not self.state_fp8:
            return False
        if self.smem_conv:
            return bool(getattr(self, "fp8_kq_fixed_scale", False))
        from . import conv as _conv  # lazy: see _q_full_range

        return bool(getattr(_conv, "KQ_FIXED_SCALE", False))

    def _kq_store_free(self):
        """Trace time: the fused kernel stores no K-ring row scales (fp8_kq_free_store with fp8_kq_free_hist on the
        fixed K / Q grid)."""
        return self.smem_conv and self.fp8_kq_free_store and self.fp8_kq_free_hist and self._kq_fixed_grid()

    def _kq_pair_folded(self):
        """Trace time: the new Gram's pair scale rides on sDecay (fp8_kq_free_pair, with fp8_kq_free_x, on the fixed K / Q grid
        grid)."""
        return self.fp8_kq_free_pair and self.fp8_kq_free_x and self._kq_fixed_grid()

    @staticmethod
    def _fp8_static_extent(t, n):
        """float8_e4m3fn: `t` (a [B, ...] or [B*T, ...] tensor, or None) with the static dim-0 extent n (FP8_STATIC_BATCH
        or T of it; same iterator and strides)."""
        if t is None:
            return None
        return cute.make_tensor(t.iterator, cute.make_layout((n,) + tuple(t.shape[1:]), stride=t.stride))

    def _q_full_range(self):
        """Trace time: this kernel's Q codes are unit-q codes on the full E4M3 range
        (conv.KQ_Q_FULL_RANGE) and the attention scale is applied here as a per-layer constant (_q_grid_scale), in the
        gate tables (needs fp8_kq_free_x: the constant-grid table form), from the compile-time q_attn_scale."""
        from . import conv as _conv  # lazy: conv imports gdp_stages at module scope

        if not (self.state_fp8 and self._kq_fixed_grid() and _conv.kq_q_full_range()):
            return False
        assert self.fp8_kq_free_x, "KQ_Q_FULL_RANGE needs fp8_kq_free_x (the gate tables take Q's constant scale)"
        assert self.q_attn_scale is not None, "KQ_Q_FULL_RANGE: the FP8 kernel needs q_attn_scale (compile-time)"
        return True

    def _q_grid_scale(self, ctx):
        """the stored Q rows' FP32 scale fl32(fl32(scale) x fl32(1/448)) (conv.kq_q_grid_scale), a
        compile-time constant (q_attn_scale: the per-layer attention scale is in the compile key)."""
        from . import conv as _conv  # lazy: see above

        return Float32(_conv.kq_q_grid_scale(self.q_attn_scale))

    def _q_pair_scale(self):
        """the new Gram's query pair scale s_k s_q = fl32(fl32(1/448)^2 x fl32(scale)) (host, exact FP32)."""
        return float(struct.unpack("f", struct.pack("f", KQ_GRID_SCALE_SQ * float(struct.unpack("f", struct.pack(
            "f", self.q_attn_scale))[0])))[0])

    @cute.jit
    def _fp8_row_scales(self, ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, lane, history_u=None):
        """float8_e4m3fn, the gate-table warp: (this lane's 3 history K-row scales k_scale[slot, h, entry lane, u]
        (lane < P; else +0), its 3 history U-row scales u_scale[slot, h, entry lane, u] (same), the scale of SX row `lane`: a K window row 3 t + u (k_scale at the token's append slot) or
        a query row query_row + t (q_scale[b, t, h]) of a token t < valid_len; +0 for dead / padding rows and tokens
        >= valid_len). Every load is of an in-range entry (the index is clamped) and the value is then selected, so
        stale (possibly non-finite) ring / q_buf entries never reach a table."""
        k_scale = ctx["k_scale"]
        is_history = lane < hist_len
        entry = base + sel(is_history, lane, 0, Int32)
        if cutlass.const_expr(not self.banked):
            entry = sel(entry < self.ring_slots, entry, entry - self.ring_slots, Int32)
        if cutlass.const_expr(self.fp8_kq_free_hist and self._kq_fixed_grid()):
            # (separate) / f3 (fused): the fixed K / Q grid's constant (lanes >= P: their weight and
            # U scale are +0, so the history weight stays +0). Both kernels: no k_scale reads, so a ring row either
            # path appended is read alike (the shared K-ring contract).
            history = [Float32(KQ_GRID_SCALE)] * 3
        else:
            history = [sel(is_history, pool_get(k_scale, slot, head_idx, entry, update), Float32(0.0), Float32)
                       for update in range(3)]
        # E4M3 U ring: the same entries' U-row scales (u_scale [pool, H, R, 3], +0 for lanes >= P).
        if cutlass.const_expr(history_u is not None):
            # W0 loaded the same entries at its item top (_w0_gate_loads); only the selects here.
            history_u = [sel(is_history, value, Float32(0.0), Float32) for value in history_u]
        else:
            u_scale = ctx["u_scale"]
            history_u = [sel(is_history, pool_get(u_scale, slot, head_idx, entry, update), Float32(0.0), Float32)
                         for update in range(3)]
        k_token = sel(lane < 3 * self.tokens, self._lane_div3(lane), self.tokens - 1, Int32)
        is_k = (lane < 3 * self.tokens) & (k_token < valid_len)
        is_q = (lane >= self.query_row) & (lane < self.query_row + self.tokens) & (lane - self.query_row < valid_len)
        if cutlass.const_expr(self.fp8_kq_free_x and self._kq_fixed_grid()):
            # the window's K rows and the queries are on the fixed K / Q grid fl32(1/448) (this launch's
            # conv wrote exactly that): x_scale = the constant on live rows (+0 else); no k_scale / q_scale loads.
            if cutlass.const_expr(self._q_full_range()):
                # Q rows' codes are unit-q codes on the 1/448 grid; their row scale is the per-layer
                # constant fl32(scale x fl32(1/448)) (the attention scale moved out of the codes; an FP32 immediate,
                # q_attn_scale). Two FSEL instead of the LOP + FSEL of the K-or-Q select.
                x_scale = sel(is_k, Float32(KQ_GRID_SCALE), sel(is_q, self._q_grid_scale(ctx), Float32(0.0), Float32),
                              Float32)
            else:
                x_scale = sel(is_k | is_q, Float32(KQ_GRID_SCALE), Float32(0.0), Float32)
        elif cutlass.const_expr(self.smem_conv):
            # The fused kernel: the window's scales are the conv's (not yet written); x_scale is the row's liveness,
            # 1 or +0 (_gate_tables, _fp8_scale_target_gates).
            x_scale = sel(is_k | is_q, Float32(1.0), Float32(0.0), Float32)
        else:
            k_update = sel(lane < 3 * self.tokens, lane - 3 * k_token, 0, Int32)
            window_slot = self._ring_wrap(self._append_slot0(base, hist_len, ctx.get("flush_min")) + k_token)
            k_value = pool_get(k_scale, slot, head_idx, window_slot, k_update)
            q_token = sel(lane >= self.query_row, lane - self.query_row, 0, Int32)
            q_token = sel(q_token < self.tokens, q_token, self.tokens - 1, Int32)
            q_value = ctx["q_scale"][batch_idx, q_token, head_idx]
            x_scale = sel(is_k, k_value, sel(is_q, q_value, Float32(0.0), Float32), Float32)
        return history, history_u, x_scale

    # ------------------------------------------------------------------------------------------- prologue helpers
    def _make_tiled_mmas(self):
        """The five tcgen05 tiled MMAs (FP16 operands, FP32 accumulate): tiled_mma_r (R = S x X, A from SMEM) and
        tiled_mma_h (H, A from TMEM), both N = drain_cols; tiled_mma_fold (the checkpoint fold, B MN-major);
        tiled_mma_hist_gram (history Gram M128 N32); tiled_mma_new_gram (new Gram M128, N = gram_sources)."""
        tiled_mma_r = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
            Float16, Float32, (64, self.drain_cols), tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM, OperandMajorMode.K, OperandMajorMode.K))
        tiled_mma_h = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
            Float16, Float32, (64, self.drain_cols), tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.TMEM, OperandMajorMode.K, OperandMajorMode.K))
        tiled_mma_fold = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
            Float16, Float32, (64, 64), tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.TMEM, OperandMajorMode.K, OperandMajorMode.MN))
        # M128 N32: the accumulator layout for the Gram-C drain and _store_history_gram; the history Gram MMA itself
        # uses an N24 handle in _w1_item.
        tiled_mma_hist_gram = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
            Float16, Float32, (128, 32), tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.TMEM, OperandMajorMode.K, OperandMajorMode.K))
        if self.state_fp8:
            # float8_e4m3fn: the new Gram is kind::f8f6f4 on the E4M3 SX codes (TMEM A from SX8, B = SX8's K rows).
            tiled_mma_new_gram = cute.make_tiled_mma(tcgen05.MmaF8F6F4Op(
                cutlass.Float8E4M3FN, cutlass.Float8E4M3FN, Float32, (128, self.gram_sources), tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.TMEM, OperandMajorMode.K, OperandMajorMode.K))
        else:
            tiled_mma_new_gram = cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
                Float16, Float32, (128, self.gram_sources), tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.TMEM, OperandMajorMode.K, OperandMajorMode.K))
        return tiled_mma_r, tiled_mma_h, tiled_mma_fold, tiled_mma_hist_gram, tiled_mma_new_gram

    def _fp8_new_gram_mma(self):
        """float8_e4m3fn: the new-Gram TiledMma of _make_tiled_mmas, built where it is called (in the kernel: its
        runtime fields are then literals, not kernel parameters; knobs fused_fp8_gram_mma_local / fp8_gram_mma_local)."""
        return cute.make_tiled_mma(tcgen05.MmaF8F6F4Op(
            cutlass.Float8E4M3FN, cutlass.Float8E4M3FN, Float32, (128, self.gram_sources), tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.TMEM, OperandMajorMode.K, OperandMajorMode.K))

    # FP8 COMPACTION (see _smem_plan): allocated bytes of SS / SX in float8_e4m3fn builds, and the separate kernel's
    # plan size with the "compact" layout (the replay, scripts/smem_map.py; re-check it when the plan
    # changes).
    _FP8_SS_BYTES = 8192
    _FP8_SX_BYTES = 4096
    FP8_SMEM_PLAN_BYTES = 42240

    @staticmethod
    def _fp8_compact_view(smem, dtype, layout, nbytes):
        """Allocate nbytes (1024-aligned) and return a tensor with layout's FP16 shape and pointer swizzle on it, as
        allocate_tensor(dtype, layout.outer, 1024, layout.inner) would but without allocating the layout's whole
        cosize. The caller must address only the first nbytes."""
        ptr = smem.allocate(nbytes, byte_alignment=1024)
        return cute.make_tensor(cute.recast_ptr(ptr, layout.inner, dtype=dtype), layout.outer)

    def _fp8_layout(self):
        """The effective FP8 SMEM layout: fp8_smem_layout, except "compact" for the fused kernel (smem_conv)."""
        return "compact" if self.smem_conv else self.fp8_smem_layout

    def _fp8_launch_smem(self):
        """Launch kwargs. "compact" float8_e4m3fn builds launch with the whole 4-CTA budget, smem = SMEM_CTA4_CEILING
        (57,344 B), whatever the plan allocates: the DSL derives the SMEM carve-out from min_blocks x the launch's
        dynamic SMEM, the 42 KB compact plan alone gets 196 KiB per SM instead of the 228 KiB every 54-57 KB build
        gets, and the different carve-out cost the PDL overlap at the GDP's kernel boundaries (post
        +0.13..0.15 us at T8 / T4 B64 while the GDP kernel's own span fell 0.9 us at T4; preferred_smem_carveout=100
        was not applied on this build path). The full-budget launch restores 228 KiB and keeps the launch (and so the
        carve-out) the same however much of the budget above the plan's 42 KB is in use. "inplace" and other dtypes: no kwargs (launch unchanged). The FP8
        fused kernel (compact) must pass these kwargs at its launch too (fused.py passes smem=None today)."""
        return dict(smem=SMEM_CTA4_CEILING) if self.state_fp8 and self._fp8_layout() == "compact" else {}

    def _fp8_smem_free(self):
        """Python-only map of the FP8 plan's free SMEM before any buffer a kernel appends: a list of
        (name, plan key or None, first byte, bytes). "inplace": fp8_free_ss (8,192 B at 8192) and fp8_free_sx
        (4,096 B at 20480), plus the tail 54,528 .. SMEM_CTA4_CEILING (2,816 B; a claim there raises the launch's
        dynamic SMEM: check 4 CTA/SM). "compact": the tail only (42,240 .., or 46,336 .. with smem_conv, before the
        fused kernel's own appends)."""
        if self._fp8_layout() == "compact":
            # (the plan's last buffer, sXScale (128 B), is not allocated with the pair scale folded.)
            end = self.FP8_SMEM_PLAN_BYTES - (128 if self._kq_pair_folded() else 0) + (4096 if self.smem_conv else 0)
            return [("tail", None, end, SMEM_CTA4_CEILING - end)]
        return [("fp8_free_ss", "fp8_free_ss", 8192, 8192), ("fp8_free_sx", "fp8_free_sx", 20480, 4096),
                ("tail", None, 54528, SMEM_CTA4_CEILING - 54528)]

    def _smem_plan(self):
        """Allocate the CTA's shared memory (one item in flight; about 54,100 B, before the buffers the fused kernel
        appends, which bring it to about 56 KiB) and return every buffer, view and mbarrier by name. Returns the
        allocator too, so a kernel can append its own buffers after these.

        FP8 COMPACTION (float8_e4m3fn). SS and SX are allocated at their FP8 sizes: SS = the 8 KB E4M3 code
        tile (64 rows x 128 B), SX = 4 KB (32 code rows x 128 B; the fused kernel, smem_conv, keeps 8 KB: its conv lands
        the raw BF16 K / Q there). Every view keeps its FP16 layout (sState / sX / sState_words / sState_tma / sX_rows
        span 16 / 8 KB), but an FP8 build addresses only the allocated bytes (SS bytes < 8192: the state TMA, the
        requant, the code publish, R's desc0, the checkpoint store's one box; SX bytes < 4096: the X TMA, the dead-row
        and short-window zeroing, S2T, R's B). Never use a key-half-1 slice of these views in an FP8 build: it lands in
        a free region or the next buffer. FP16 / BF16 / FP32 builds do not take this layout (their SASS does not change).

        FREE SMEM (FP8; fp8_smem_layout, _fp8_smem_free):
        - "inplace" (default): the freed bytes are named regions, returned as raw byte pointers with their sizes:
          smem_plan["fp8_free_ss"] (SS bytes 8192..16383 = CTA bytes 8192..16383, 8 KB, 1024-aligned) and
          smem_plan["fp8_free_sx"] (CTA bytes 20480..24575, 4 KB, 1024-aligned); each with
          smem_plan["fp8_free_bytes"][name]. Claim by building views on them (cute.make_tensor(cute.recast_ptr(ptr,
          ..., dtype=...), layout)); no buffer moves. Plus 2,816 B after the plan (append; raises the dynamic SMEM).
        - "compact" (and always with smem_conv, _fp8_layout): no regions; every later buffer moves down 12,288 B (multiples of 1024: bank / swizzle phases
          unchanged, instructions identical) and the plan ends at FP8_SMEM_PLAN_BYTES = 42,240 B; bytes 42,240 ..
          SMEM_CTA4_CEILING (15,104 B) are free and already reserved by the launch (_fp8_launch_smem). Claim by
          appending with smem_plan["smem"].allocate_* after this call.
        Either way keep the CTA total <= SMEM_CTA4_CEILING (1024-aligned buffers cost their padding; the DSL prints an
        error at launch when the allocation exceeds the launch's smem) and check 4 CTA/SM. Update the free space map
        when claiming. Lifetime / per-path free space (SC idle on flush items, SKT 9 KB idle on non-flush items, ...)
        is listed in that map, not claimed here."""
        smem = utils.SmemAllocator()
        state_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
            cute.make_layout((64, (64, 2)), stride=(64, (1, 4096))))
        x_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
            cute.make_layout((32, (64, 2)), stride=(64, (1, 2048))))
        c_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
            cute.make_layout((32, 64), stride=(64, 1)))
        # SS: the FP16 checkpoint state [64 values, 128 keys] (two 64-key halves). float8_e4m3fn: only the 8 KB code
        # tile is allocated (FP8 COMPACTION above); the FP16-shaped view starts at it.
        fp8_free = {}
        if self.state_fp8:
            sState = self._fp8_compact_view(smem, Float16, state_layout, self._FP8_SS_BYTES)
            if self._fp8_layout() != "compact":
                fp8_free["fp8_free_ss"] = smem.allocate(16384 - self._FP8_SS_BYTES, byte_alignment=1024)
        else:
            sState = smem.allocate_tensor(Float16, state_layout.outer, byte_alignment=1024, swizzle=state_layout.inner)
        # Preserve the byte-unit pointer swizzle when viewing packed FP16 pairs.
        sState_words = cute.make_tensor(cute.recast_ptr(sState.iterator,
            dtype=Uint32, swizzle_=state_layout.inner),
            cute.recast_layout(32, 16, sState.layout))
        # SX: the item's FP16 operands, K window rows 3t + u and Q rows from query_row (24, or 3T on the compact
        # panel).
        # float8_e4m3fn: 4 KB (the 32 code rows), or 8 KB with smem_conv (raw BF16 K / Q).
        if self.state_fp8:
            sX = self._fp8_compact_view(smem, Float16, x_layout, 8192 if self.smem_conv else self._FP8_SX_BYTES)
            if self._fp8_layout() != "compact":
                fp8_free["fp8_free_sx"] = smem.allocate(8192 - self._FP8_SX_BYTES, byte_alignment=1024)
        else:
            sX = smem.allocate_tensor(Float16, x_layout.outer, byte_alignment=1024, swizzle=x_layout.inner)
        # SC: the FP16 history Gram (H's B operand).
        sHistGram = smem.allocate_tensor(Float16, c_layout.outer, byte_alignment=1024, swizzle=c_layout.inner)
        # SKT: the staged old-K ring rows (the history Gram's B and the fold's Kt), pointer-swizzled.
        kt_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
            cute.make_layout((64, (64, 2)), stride=(64, (1, 4096))))
        sKt = smem.allocate_tensor(cutlass.Uint16, kt_layout.outer,
            byte_alignment=1024, swizzle=kt_layout.inner)
        sKt_rows = cute.make_tensor(
            cute.recast_ptr(sKt.iterator, swizzle_=None, dtype=Float16),
            cute.make_composed_layout(
                cute.make_swizzle(kt_layout.inner.num_bits,
                                  kt_layout.inner.num_base - 1,
                                  kt_layout.inner.num_shift), 0, sKt.layout))
        # SX as (row, key) with SX's element swizzle: 32 rows per 64-key half (half stride 2048 elements), so the
        # linear composition uses stride (1, 32) over sX.layout.
        sX_elem_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 3, 3), 0, sX.layout)
        sX_rows_layout = cute.composition(sX_elem_layout,
            cute.make_layout((32, 128), stride=(1, 32)))
        sX_rows = cute.make_tensor(cute.recast_ptr(sX.iterator,
            swizzle_=None, dtype=Float16), sX_rows_layout)
        # UW: the staged old U rows (D's operand); bytes 4096.. double as the solve's epilogue scratch.
        sUW = smem.allocate_tensor(cutlass.Uint16, cute.make_layout(48 * 64), byte_alignment=1024)
        old_u_layout = cute.make_layout((64, ((2, 2, 4), 3)),
            stride=(1, ((64, 512, 128), 1024)))
        sOldU = cute.make_tensor(cute.recast_ptr(sUW.iterator, dtype=Float16,
            swizzle_=cute.make_swizzle(3, 4, 3)),
            cute.composition(old_u_layout,
                cute.make_layout((64, 48), stride=(1, 64))))
        # One FP16 coefficient / inverse panel in the solve's MMA B-operand layout. sPanel[t, s] (target t = 0..31 =
        # the MMA's N, source s = 0..23 = its K; 48 B rows, so the 8 row addresses of an ldmatrix phase and of a
        # quarter-warp STS.128 cover all 32 banks once). Row t: source blocks below t's block hold -coef (U targets t <
        # query_row); block t // 8 holds the beta-scaled diagonal inverse row (U targets); query rows (t >= query_row)
        # hold coef masked to s_tok <= q_tok in all three blocks. Blocks above t's block are written (masked +-0) and
        # never read.
        # Written by W0 (generic proxy) before inverse_ready, read by the math solve after it, rewritten only after
        # the per-item retire.
        sPanel = smem.allocate_tensor(Float16, cute.make_layout((32, 24), stride=(24, 1)), byte_alignment=128)
        v_layout = cute.make_composed_layout(cute.make_swizzle(3, 3, 3), 0,
            cute.make_layout((24, 64), stride=(64, 1)))
        # Non-flush V home: SKT from row 32 (non-flush old K uses rows 0..31), a disjoint 4 KB hole for the 3 KB of V.
        v_home_nonflush = cute.domain_offset((32, (0, 0)), sKt)
        v_addr_nonflush = cute.recast_ptr(v_home_nonflush.iterator, swizzle_=None).toint()
        # Flush V home: SKT rows 48..63, which the K = 48 fold never reads. V's 1 KB row blocks (8 rows each): block
        # 0 -> half 0 rows 48..55 (+6144 B), block 1 -> half 0 rows 56..63 (+7168 B), block 2 -> half 1 rows 48..55
        # (+14336 B = its contiguous position + 6144 B). Every block base is 1024-B aligned, so the Sw<3,3,3>
        # (element) / Sw<3,4,3> (byte) phase of each V row is the contiguous layout's.
        v_home_flush = cute.domain_offset((48, (0, 0)), sKt)
        v_addr_flush = cute.recast_ptr(v_home_flush.iterator, swizzle_=None).toint()
        sEpilogueScratch = cute.make_tensor(cute.recast_ptr(sUW.iterator + 2048,
            dtype=Float16), cute.make_layout(1024))
        sCumLogGate = smem.allocate_tensor(Float32, cute.make_layout(8))
        sGateExp = smem.allocate_tensor(Float32, cute.make_layout(8))
        # _build_d reads the history weights as 16-B quads (LDS.128).
        # (24 more words, the FP16 non-flush weights at bytes 192..287.)
        sHistWeight = smem.allocate_tensor(Float32, cute.make_layout(48) if not self._fp8_d16_table()
                                           else cute.make_layout(72), byte_alignment=16)
        # [exp(g_last), g_last]: the last history entry's cumulative log decay.
        sLastHistGate = smem.allocate_tensor(Float32, cute.make_layout(2))
        # The signed / causally masked token-pair decay tables, sDecay[s_tok, (t_tok, query)]:
        # query = 0: (s <= t) ? -gamma_st : +0 (U targets); query = 1: (s <= t) ? +gamma_st : +0 (query targets).
        # The query table starts 72 words in: the builder warp's per-table stores (4 rows x 8) and W0's per-lane loads
        # (8 U words + 8 query words of one row) are both bank-conflict-free. Same lifetime as sGateExp.
        sDecay = smem.allocate_tensor(Float32, cute.make_layout((8, (8, 2)), stride=(8, (1, 72))),
                                      byte_alignment=16)
        state_full = [smem.allocate_array(Int64, 1) for _ in range(2)]
        store_ready = [smem.allocate_array(Int64, 1) for _ in range(2)]
        r_done = [smem.allocate_array(Int64, 1) for _ in range(2)]
        fold_done = [smem.allocate_array(Int64, 1) for _ in range(2)]
        # Unused mbarriers: r_done[0] is allocated and never initialized or used; so is math_done in 16-bit builds
        # (float8_e4m3fn: s2t_done, _init_barriers / _issue_new_gram_fp8). fold_free[1] is
        # state_ready for BF16 / FP32 states and unused for FP16. u_retired is initialized on every path but used only
        # by the fused kernel. They stay allocated so the later buffers keep their SMEM offsets (removing them changes
        # the SASS).
        fold_free = [smem.allocate_array(Int64, 1) for _ in range(2)]
        u_full = smem.allocate_array(Int64, 1)
        x_full = smem.allocate_array(Int64, 1)
        old_k_ready = smem.allocate_array(Int64, 1)
        gram_done = smem.allocate_array(Int64, 1)
        gram_a_ready = smem.allocate_array(Int64, 1)
        staging_done = smem.allocate_array(Int64, 1)
        # gate_tables_ready: the gate tables -> W0 and the math warps. Built by math warp 2, or by W0 in the fused
        # kernel with w0_tables (its default). Completes once per item.
        gate_tables_ready = smem.allocate_array(Int64, 1)
        inverse_ready = smem.allocate_array(Int64, 1)
        d_ready = smem.allocate_array(Int64, 1)
        u_retired = smem.allocate_array(Int64, 1)
        h_done = smem.allocate_array(Int64, 1)
        math_done = smem.allocate_array(Int64, 1)
        item_retire = smem.allocate_array(Int64, 1)
        # W0 drained Gram C (TMEM cols 64..95 free for H / F0). Completes once per item.
        gram_c_free = smem.allocate_array(Int64, 1)
        tmem_holding_buf = smem.allocate(Int32, 4)
        # Item metadata mailbox, double buffered by item parity: words 0..4 = (slot, P, base, valid_len, opaque zero),
        # 5 = the CLC next item, 6.. = the kernel's mailbox_words.
        sMailbox = smem.allocate_tensor(Int32, cute.make_layout((8, 2), stride=(1, 8)), byte_alignment=16)
        # Per-target tables, written with the other gate tables (warp 2, or W0 with w0_tables). They live exactly as
        # long as sGateExp (written before the gate_tables_ready arrive, read after every math warp's wait, rewritten
        # only after the per-item retire).
        sTargetGate = smem.allocate_tensor(Float32, cute.make_layout(32), byte_alignment=16)
        sOutRowOffset = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
        # CLC: the 16 B try_cancel response and its mbarrier (W0 only). Allocated on every path.
        clc_resp = smem.allocate_array(Int32, 4, byte_alignment=16)
        clc_mbar = smem.allocate_array(Int64, 1)
        extra = {}
        if self.state_narrowed and not self.state_fp8:
            # state_ready: SS holds the FP16 operand copy (128 math arrivals per item); the otherwise unused
            # fold_free[1] mbarrier, so every buffer keeps its offset and size. (float8_e4m3fn: R reads the code tile
            # itself, no copy and no state_ready.)
            extra["state_ready"] = fold_free[1]
        # sState_tma: SS as the checkpoint TMAs' SMEM side (bfloat16: BF16 elements).
        extra["sState_tma"] = sState
        if self.state_dtype == "bfloat16":
            extra["sState_tma"] = cute.make_tensor(cute.recast_ptr(sState.iterator, dtype=cutlass.BFloat16),
                                                   sState.layout)
        if self.state_fp8:
            # float8_e4m3fn: the code tile's TMA destination, SS bytes 0..8191 as uint8 [64 rows, 128 keys] SW128
            # (row r at 128 r, chunk c at c ^ r % 8: SS's byte swizzle), and the dv-row scales (after every other
            # buffer, so no offset moves). (sState_tma stays the FP16 view: _w0_item's checkpoint TMA store of the code
            # tile uses it as one 64 x 64 FP16 box = SS bytes 0..8191.)
            extra["sState_codes"] = cute.make_tensor(
                cute.recast_ptr(sState.iterator, swizzle_=cute.make_swizzle(3, 4, 3), dtype=cutlass.Uint8),
                cute.make_layout((64, 128), stride=(128, 1)))
            extra["sStateScale"] = smem.allocate_tensor(Float32, cute.make_layout(64), byte_alignment=128)
            # E4M3 K / Q: SX8 = SX bytes 0..4095 as the [32 rows, 128 keys] code tile (row r at 128 r, 16-B chunk c at
            # c ^ r % 8: SW128, K-major); SKT8 = SKT as [64 rows, 128 keys] codes (the staged old-K code rows: the
            # history Gram's B, and on flush the rows the math warps expand in place to the fold's FP16 Kt);
            # sXScale[r] = SX row r's FP32 scale (K window rows, queries; +0 for dead / padding rows).
            byte_swizzle = cute.make_swizzle(3, 4, 3)
            extra["sX8"] = cute.make_tensor(cute.recast_ptr(sX.iterator, swizzle_=byte_swizzle,
                                                            dtype=cutlass.Float8E4M3FN),
                                            cute.make_layout((32, 128), stride=(128, 1)))
            extra["sKt8"] = cute.make_tensor(cute.recast_ptr(sKt.iterator, swizzle_=byte_swizzle,
                                                             dtype=cutlass.Float8E4M3FN),
                                             cute.make_layout((64, 128), stride=(128, 1)))
            if not self._kq_pair_folded():
                # (with the pair scale folded nothing reads or writes sXScale: not allocated.)
                extra["sXScale"] = smem.allocate_tensor(Float32, cute.make_layout(32), byte_alignment=128)
            else:
                extra["sXScale"] = None
            # E4M3 U ring: sUAmax[target * 4 + warp] = UW bytes 3072..3583 (wide panel, _fp8_u_quant; no new SMEM). The
            # compact panel (_fp8_u_tail) uses only 3072..3327 (targets < 12): UW bytes 3328..4095 are warp 2's parked
            # FP32 U rows there. The E4M3 old-U code rows use UW bytes 0..3071 and the epilogue scratch bytes
            # 4096..6143, so W1's next-item staging never touches these words (at UW bytes 0..511 they
            # would race with that staging).
            extra["sUAmax"] = cute.make_tensor(cute.recast_ptr(sUW.iterator + 1536, dtype=Float32),
                                               cute.make_layout(128))
        if self.state_fp8 and self.FP8_SCALE_NEW_ROW:
            # the flush requant's new row scales (256 B; generic proxy only). "inplace": the last 256 B of
            # fp8_free_sx (bytes 3840..4095; the transpose rows use 0..3839); "compact": appended here.
            if "fp8_free_sx" in fp8_free:
                extra["sStateScaleNew"] = cute.make_tensor(cute.recast_ptr(fp8_free["fp8_free_sx"] + 3840,
                                                                           dtype=Float32), cute.make_layout(64))
            else:
                extra["sStateScaleNew"] = smem.allocate_tensor(Float32, cute.make_layout(64), byte_alignment=128)
        if fp8_free:
            extra.update(fp8_free)
            extra["fp8_free_bytes"] = {name: nbytes for name, _, _, nbytes in self._fp8_smem_free() if name in fp8_free}
        return dict(extra, smem=smem, state_layout=state_layout, x_layout=x_layout,
                    sState=sState, sState_words=sState_words, sX=sX, sHistGram=sHistGram, sKt=sKt,
                    sKt_rows=sKt_rows, sX_rows=sX_rows, sX_rows_layout=sX_rows_layout,
                    sOldU=sOldU, sPanel=sPanel,
                    v_layout=v_layout, v_addr_nonflush=v_addr_nonflush, v_addr_flush=v_addr_flush,
                    sEpilogueScratch=sEpilogueScratch, sCumLogGate=sCumLogGate, sGateExp=sGateExp,
                    sHistWeight=sHistWeight, sLastHistGate=sLastHistGate, sDecay=sDecay,
                    state_full=state_full, store_ready=store_ready, r_done=r_done, fold_done=fold_done,
                    fold_free=fold_free, u_full=u_full, x_full=x_full, old_k_ready=old_k_ready,
                    gram_done=gram_done, gram_a_ready=gram_a_ready, staging_done=staging_done,
                    gate_tables_ready=gate_tables_ready, inverse_ready=inverse_ready,
                    d_ready=d_ready, u_retired=u_retired, h_done=h_done, math_done=math_done,
                    item_retire=item_retire,
                    gram_c_free=gram_c_free, tmem_holding_buf=tmem_holding_buf, sMailbox=sMailbox,
                    sTargetGate=sTargetGate, sOutRowOffset=sOutRowOffset, clc_resp=clc_resp, clc_mbar=clc_mbar)

    def _init_barriers(self, smem_plan, x_full_arrivals: int, use_clc: bool):
        """mbarrier_init of every item barrier in smem_plan (call inside elect_one; the caller adds its own and the
        fence). x_full_arrivals: x_full's arrivals per item (both kernels pass 32, the W0 lanes that issue the X
        loads). use_clc: the CLC response barrier is used."""
        cute.arch.mbarrier_init(smem_plan["state_full"][0], 1)
        cute.arch.mbarrier_init(smem_plan["state_full"][1], 1)
        cute.arch.mbarrier_init(smem_plan["r_done"][1], 1)
        cute.arch.mbarrier_init(smem_plan["fold_done"][0], 1)
        cute.arch.mbarrier_init(smem_plan["fold_done"][1], 1)
        cute.arch.mbarrier_init(smem_plan["u_full"], 32)
        cute.arch.mbarrier_init(smem_plan["x_full"], x_full_arrivals)
        cute.arch.mbarrier_init(smem_plan["old_k_ready"], 32)
        cute.arch.mbarrier_init(smem_plan["gram_done"], 1)
        # BAL_WAIT_MERGE_T (separate): W1's commit + its 32 old-U noinc arrivals + the table warp's 32 arrivals
        # (65), + W0's scale-row arrive_expect_tx with _bal_scale (66). Fused U port (_bal_f("U")): W1's commit
        # (non-flush) or arrive (flush) + its 32 old-U noinc arrivals (33), + W0's scale-row arrival with _bal_scale
        # (34). Else 1.
        cute.arch.mbarrier_init(smem_plan["gram_a_ready"],
                                (66 if self._bal_scale() else 65) if self._bal(self.BAL_WAIT_MERGE_T)
                                else (((2 if self._bal_scale() else 1) if self._d_early()
                                       else (34 if self._bal_scale() else 33)) if self._bal_f("U") else 1))
        cute.arch.mbarrier_init(smem_plan["staging_done"], 192)
        if cutlass.const_expr(self.state_fp8):
            # (spec-literal S2T -> new Gram): the otherwise unused math_done slot is FP8's s2t_done, the
            # new Gram's copy commit (1 arrival per item, waited by the issuing thread only).
            cute.arch.mbarrier_init(smem_plan["math_done"], 1)
        # gate_tables_ready: 128 math arrivals, or 32 with smem_conv (W0's lanes, or warp 2's when not w0_tables).
        cute.arch.mbarrier_init(smem_plan["gate_tables_ready"], 32 if self.smem_conv else 128)
        cute.arch.mbarrier_init(smem_plan["gram_c_free"], 32)
        cute.arch.mbarrier_init(smem_plan["inverse_ready"], 32)
        cute.arch.mbarrier_init(smem_plan["h_done"], 1)
        cute.arch.mbarrier_init(smem_plan["store_ready"][0], 128)
        cute.arch.mbarrier_init(smem_plan["store_ready"][1], 128)
        cute.arch.mbarrier_init(smem_plan["fold_free"][0], 128)
        cute.arch.mbarrier_init(smem_plan["d_ready"], 128)
        # u_retired (used only with smem_conv): W1's 32 lanes have read the V weights from sPanel.
        cute.arch.mbarrier_init(smem_plan["u_retired"], 32 if self.smem_conv else 128)
        cute.arch.mbarrier_init(smem_plan["item_retire"], 192)
        if self.state_narrowed and not self.state_fp8:
            cute.arch.mbarrier_init(smem_plan["state_ready"], 128)
        if use_clc:
            # one arrival (W0 lane 0's expect_tx) + 16 tx bytes per query
            cute.arch.mbarrier_init(smem_plan["clc_mbar"], 1)
