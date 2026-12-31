# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused conv + GDP: one kernel per step. The conv outputs never leave the chip except for the contract's own outputs
(the K ring window and the conv state), so there is no q_buf / v_buf (the separate pair's Q and V intermediates in its
workspace) and no conv kernel.

Overview. grid = items (one (request, head) pair each), 192 threads. Above one wave the running CTAs claim the others
by CLC (cluster launch control); within one wave the same loop runs one item per CTA without claims. B is a run-time
value (the grid, the loops' bound, the batch tensors' extents); the choices that depend on it (CLC, the pre-wait loads,
EVICT_FIRST, ...) are the host's batch plan (fused_batch_plan), compiled in like the knobs. The item loop is
the replay GDP's CLC loop (gdp.py: named barriers, mailbox, PDL placement) with an SMEM-staged conv
(gdp_stages.GdpStages.smem_conv). T (1..8, compile-time, from out.shape[1]) sets the conv's token loops and the GDP
stages' layouts as in the replay GDP at the same T (the compact panel at T <= 4); the SX rows of absent tokens are
zeroed once per CTA.

Warp roles, per item:
- W0 (warp 0) issues the raw K / Q rows into SX and the raw V rows and the K / Q conv weights into SMEM by TMA, builds
  the gate tables from the in_proj logits, stages old K and the checkpoint, and issues the new Gram once SX holds the
  conv's output. With a full window it also stores the window's K rows from SX to the K ring by TMA (the math warps
  store the others); on flush it issues the first fold half. It then forms the coefficient panel and the inverse and
  publishes them through an mbarrier.
- W1 (warp 1) stages old U and runs the V conv into the V home (weights staged in the coefficient panel's SMEM), then
  issues the history Gram, R, H and the second fold half.
- The math warps (2..5) run the K / Q conv in place in SX (old taps read from the conv state), then D, the solve and
  the fold drain.
The conv computes 8 channels per lane, the separate conv's 8-channels-per-thread arithmetic. With
fused_conv_engine="registers" the math warps run the conv from registers instead (`_conv_one_pass`: K / Q 4 channels per
lane, V 2). The SiLU is `silu` (compile-time, conv_math.silu_pair: "ex2rcp" the accurate form, "tanh" the
single-instruction form) in every conv engine (SMEM K / Q, W1 V (24 or 32 lanes), register). The per-channel arithmetic
is the separate conv's, so both paths' SiLU outputs are equal bit for bit under either form. silu is the caller's
numerics choice (gdp_conv_replay's argument), not a tuning knob.

Tensor contract:
  inputs   x            [B*T, >= 704H] BF16 view of the in_proj output at the V block (row stride = in_proj pitch;
                        channels in householder-major order V [3, H, 64] | K [3, H, 128] | Q [H, 128]
                        (conv_math.v_run / k_run / q_run); token (r, t) = row T r + t)
           conv_weight  [704H, 4] BF16
           conv_state   [lines, R_c, 704H] BF16 ring (R_c >= T + 2): the row of token position q is q mod R_c;
                        each line dense, any 16-B multiple line stride (compiled in)
           conv_state_indices  int32 [B]: the conv-state line of each request
           bank_words   int32 [B]: banked, the requests' bank words (ring_bank); canonical, ring_start (never read). The
                        position of x_0 is ring_start + hist_len + 3 (all-zero metadata reads its taps from rows 0..2)
           gate_logits  BF16 [B*T, 4H] view of the in_proj [b | a] logits; gate_params FP32 [2, H] = (A_log; dt_bias)
           the GDP state, rings and metadata as the replay GDP (gdp.py): FP16 or BF16 checkpoint, FP16 K / U rings,
           FP32 g ring; the pool tensors slot-dense with any 16-B multiple slot strides (host.is_slot_dense; the
           views' static layouts and the strides are in the compile key)
  outputs  out (BF16), the K ring window (ring_layout's append slots of tokens t < valid_len; FP16, normalized), the
           conv-state rows (ring_start + hist_len + 3 + t) mod R_c <- x_t (t < valid_len), the U ring and g ring
           appends, the checkpoint on flush. Output rows of padding requests and of tokens >= valid_len are left
           unwritten, or stored as +0 with zero_inactive_out=True (compile-time).

PDL (pdl=True), as the replay GDP's CLC path: up to fused_prewait_history_max_waves waves (default 2) W0 issues the
first item's old K and checkpoint before its wait, above only the checkpoint; W1 and the math warps wait at their role
entry. What W0 reads before its wait (metadata, the checkpoint, the K / U rings) is not produced in the layer. Knob
fused_prewait_history_on_math_warp (math warp 2 stages that old K after the prologue barrier, before its own wait)
moves those reads; the raw X and gate logits (in_proj outputs) stay after every role's wait. With launch_dependents (and
pdl), W0 triggers the dependents when it starts an item in the last wave (GdpStages._maybe_launch_dependents); otherwise
they start when the kernel finishes. float8_e4m3fn builds trigger at GdpStages.pdl_trigger ("wave" is the above).
"""
from __future__ import annotations

import math
import struct

PDL_TRIGGERS = ("none", "wave", "last_store", "last_end")     # GdpStages.pdl_trigger positions + none

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Boolean, Float16, Float32, Int16, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync

from ._umma import U

from ._ptx import max_abs3, opaque, pack_e4m3_rowpair_rn, rcp_approx
from ._ptx import layout_pad  # cp_layout_pad (bench only)
from ._ptx import ld_u32_if  # path-order builds
from ._ptx import bf16x2_lo_f32, cp_async4  # fused_fp8_gate_in_ahead
from .conv import E4M3_AMAX_FLOOR, E4M3_MAX, _opaque_f32, kq_q_full_range
from .ops import wide_index
from .conv_math import (C_HEAD, CONV_POS_OFFSET, DK, DV, NU, SILU_MODES, WIDTH, butterfly_sums, conv_taps, k_run,
                        q_run, v_run,
                        l2norm_scale, silu_inplace, sum_squares)
from .gated_norm import EPILOGUE_IMPLS, standalone_kernel
from .gdp import EVICT_FIRST_WAVES
from .gdp_stages import FP8_STATIC_BATCH
from .gdp_stages import (DEFAULT_FLUSH_MIN, MB_BASE, MB_CONV_LINE, MB_HIST_LEN, MB_NEXT_ITEM, MB_OPAQUE_ZERO,
                         MB_REPLAY_POS, MB_SLOT, MB_VALID_LEN, ITEM_END, KQ_GRID_SCALE, RING_LAYOUTS, SMEM_CTA4_CEILING, GdpStages,
                         gate_log_alpha, min_ring_slots)
from .host import (SLOTS_PER_SM, QCodeMulChecked, check_conv_inputs, check_gated_norm, check_gdp_tensors,
                   check_state_scale, compile_arch, compile_ffi, env_stream, layout_key, norm_call_args,
                   norm_tensors, one_slot_dense, resident_slots, run_time_views, slot_stride, wide_rows)
from .ops import gload, gstore, pool_get, pool_set, pool_slot, sel, sload, sstore, stage_g2s, tma_copy
from .work_table import REC_FORMS, work_table_form


# (fused-only K / Q quantizer, byte identity with the separate conv NOT required): the row's scale is
# s = fl(den x fl(1 / 448)) and the codes are cvt.rn.satfinite.e4m3x2(fl(y x f)) with ONE factor per row
# f = fl(inv_norm x fl(448 x rcp.approx(den))) (den = max(fl(amax x inv_norm), 448 2^-117) as in the separate conv), instead of the
# separate conv's correctly rounded r = 448 / den, div.rn(den, 448) and two products fl(fl(y inv_norm) r). Rate error
# <= 1.5 ulp (the FP8 standard's KQ bound allows 2^-22 = 2 ulp on top of the den term), scale error <= 1 ulp.
E4M3_INV_MAX = 1.0 / 448.0
# How the fused FP8 conv forms the full-range Q code factor 448 (KQ_Q_FULL_RANGE); every form gives 448 exactly.
# - FUSED_Q_FACTOR_RT1_T, fused_v_conv_unmasked_store builds: the exact SEL + FMUL, qk_scale = fl(sel(Q, s, 1) x 448),
#   on the kernel's run-time `scale` argument s, on this path q_code_mul = 1.0 (fused_q_code_mul; the attention scale
#   is compile-time, q_attn_scale, so the run-time argument is only the Q code factor's multiplier; prepare_fused's
#   function checks it on the host, host.QCodeMulChecked). (fused H80
#   post vs placed): with FP8_SUMQ2_IN_LOOP_MASKLESS False, T8 B512 -0.16 / -0.17 / -0.18 % (GPUs 6 / 0 / 4). At T6 / T7 (all maskless at H80) the same form timed T6 B512 -0.13 % (twice), T6 B64
#   +0.25 % WORSE, T7 B64 / B128, T6 B128, T7 B512 ties (-0.11..+0.09), +8..16 instructions: not taken.
# - FUSED_Q_FACTOR_U5I_T, other builds: fl(fl(opaque(s) x 0) + 448), an FFMA in the same register shape.
#   T8 B128 -0.38 % vs the immediate. (the r1 form on masked-V T8 builds, B <= 384 at H80, timed
#   B128 +0.12 %, B256 +0.06 % worse, B64 +0.14 % tie.)
# - otherwise the FMUL immediate 448 (T4 B512 -0.15 % vs the form; r1 at T5 ties, not taken).
FUSED_Q_FACTOR_RT1_T = (8,)
FUSED_Q_FACTOR_U5I_T = (8,)


def fused_q_code_mul(scale, fp8):
    """The fused kernel's run-time Float32 argument (after the tensors): the attention scale on the 16-bit path; on the
    FP8 q_full path (conv.KQ_Q_FULL_RANGE) the kernel compiles the attention scale in and the argument is q_code_mul,
    the Q code factor's multiplier, exactly 1.0 (FUSED_Q_FACTOR_RT1_T; the other forms ignore its finite
    value). prepare_fused's FP8 q_full function rejects any other value (host.QCodeMulChecked)."""
    return 1.0 if fp8 and kq_q_full_range() else float(scale)
FLT_MAX = float.fromhex("0x1.fffffep+127")    # largest finite FP32


# Minimum item count for the fused T8 epilogue norm's z L2 prefetch, shared by all H.
Z_L2_MIN_ITEMS = 2217

class FusedConvGdpKernel(GdpStages):
    small_batch = False
    smem_conv = True
    # float8_e4m3fn: the flush requant's quantize passes rolled (GdpStages.fp8_requant_rolled).
    fp8_requant_rolled = True
    # the qcut cuts (D non-flush HMUL2, B1, B2, C) at fused T4 too (measured faster at T4 as well).
    FP8_T4_QCUT_OFF = False
    # math warp 2 issues the flush F1 and R (GdpStages.math_flush_issue).
    FP8_MATH_FLUSH_ISSUE = True
    # math warp 2 issues the flush F0 as well (GdpStages.math_flush_f0).
    FP8_MATH_FLUSH_F0 = True
    # the epilogue_smem_rows norm's gate factors formed at their use (GdpStages.shared_row_defer).
    SHARED_ROW_DEFER = True
    # math warp 2 issues the S2T copy and the new Gram at T >= 4 (GdpStages.math_gram; sx_ready
    # below).
    FP8_MATH_GRAM = True
    # early D (GdpStages._d_early): D before the Gram waits at these T (float8_e4m3fn, CLC path).
    # Placed (B200 H80, post, vs): T2 B128 -1.08 %, T3 B128 -0.68, T4 B64 -0.64, T5 B64 -0.93, T6 B128 -0.17,
    # T7 B64 -0.32, T8 B128 / B512 -0.49 / -0.17. T1 out: plain-worse at B64 / B128 / B512 (+1.1..+1.7 %).
    FP8_D_EARLY_T = (2, 3, 4, 5, 6, 7, 8)
    # ... and the flush D too at these T (a subset of FP8_D_EARLY_T): faster than non-flush-only at T5 / T6 (plain,
    # every B), slower at T7 / T8, tie at T2 / T4.
    FP8_D_EARLY_FLUSH_T = (5, 6)
    # (see gdp_stages.FP8_D_SINGLE_ROUNDING): fused T at which the two-rounding D is OFF, i.e. the single-rounding D
    # (flush D = fl16(fl32(c) code); GdpStages._fp8_d_form "nonflush"). B200 H80 post, the two-rounding D vs this
    # (placed): T8 +0.63 / +0.32 / +0.62 % worse at B64 / B128 / B512; T6 +0.39 % worse at B64, tie at B128,
    # -0.17 % at B512 (mixed row: off); T5 screen +0.53..+0.72 % worse at every B. The two-rounding D stays on at T1..T4 and T7 (also T6, all_pack form, and T8 at
    # <= 2560 items, dispatch knob fused_fp8_fad).
    FP8_D_SINGLE_T = (5, 8)
    # (see gdp_stages.FP8_D_SINGLE_ROUNDING): fused T6 takes the two-rounding D in the "all_pack" form (GdpStages.FP8_D_ALL_PACK_T:
    # FP32 gate table on W0, c16 packed in _build_d). The table
    # warp's FP16 c16 store (the two-rounding D's form True) is what lost at fused T5 / T6 / T8 (the extra c16 store
    # alone, same bytes, +0.9..1.6 %); all_pack ties at T5 / T8 (T8 B512 +0.54 % worse), so they keep FP8_D_SINGLE_T.
    # T8 takes the two-rounding D (form True) by the knob fused_fp8_fad where the FP8 table rows set it.
    FP8_D_ALL_PACK_T = (6,)
    zero_inactive_out = False
    mailbox_words = 2            # mailbox words 6, 7: the conv-state line, the conv position
    # CLC claim split: W0 reads the claim response before its new-Gram issue and finishes the claim after
    # inverse_ready (GdpStages.claim_split).
    claim_split = True
    # with a record work table, the claimed record's item / mailbox word 5 at the claim finish
    # (GdpStages.wt_claim_defer). (B200, H80, post, norm on, fused + rec table, screens, defer at
    # every T vs): T3 B512 -0.24 %, T6 B64 / B512 -0.51 / -0.43 %, T7 B128 / B512 -0.16 / -0.31 % (better), T7 B64
    # -0.17 % (tie); T4 B128 / B512 +0.23 / +0.11 %, T5 B512 +0.37 %, T2 B512 +0.12 % (worse); T1 / T2 / T4 / T5 B64
    # ties. Without it, the claimed record's item store waits on the record's global load ahead of W0's next work (W0
    # trace, T7 B512: claim-issue segment +0.13 us per non-flush item).
    wt_claim_defer = True
    FP8_WT_CLAIM_DEFER_T = frozenset({3, 6, 7, 8})
    # cursor word (GdpStages._cursor_word) in the fused kernel only at these T (H80 post, placed): T1 B128
    # -0.41 %, T2 B128 -0.20 %, T8 B128 -0.26 % (better), T1 / T2 / T8 B64 ties (-0.03 / -0.04 / -0.21 %). Off: T3 B128
    # +1.45 %, T6 B128 +0.43 % (worse), T5 B128 tie (+0.12 %); at T4 / T7 it spilled (T4 B64 21 LDL / 7 STL, B128 2 / 2;
    # T7 B128 53 LDL / 9 STL); maskless T8 (B >= 512 at H80) +0.91 % (_cursor_word).
    FP8_CURSOR_WORD_T = frozenset({1, 2, 8})
    raw_gates = True             # the gate slots carry the in_proj [b | a] logits and (A_log; dt_bias)
    # The SiLU form (conv_math.SILU_MODES), set per build by the constructor's `silu` argument (not a knob: KNOBS).
    silu = "ex2rcp"
    # Tuning knobs (compile-time; KNOBS). The defaults give the base kernel; dispatch.FUSED_KNOBS_BY_ARCH / _BY_H set
    # them per (arch, T, items range), and a launch may set any of them (run_fused(knobs=...); dispatch.Plan.knobs).
    # The fused_ prefix keeps them apart from the GdpStages forms they set. Every knob is speed-only (same outputs)
    # except fused_conv_engine="registers", which may change K / Q by 1 ulp.
    #
    # K / Q conv (math warps):
    fused_kq_conv_unroll = False         # fully unroll the SMEM K / Q conv token loop
    # The K / Q conv token loop over step pairs with a rotating tap window (`_conv_kq_steps`): no window-shift MOVs, at
    # the cost of a larger loop body. None: on at KQ_PINGPONG_T (faster on B200 at T5-8, tied or slower below);
    # True / False: always on / off.
    fused_kq_conv_pingpong = None
    KQ_PINGPONG_T = frozenset({5, 6, 7, 8})
    # A full window (valid_len == T) runs the K / Q conv token loop without the valid_len masks (`_conv_kq_steps`).
    # None: on except at KQ_UNMASKED_FULL_WINDOW_OFF_T (slower at T3 on B200); True / False: always on / off.
    fused_kq_conv_unmasked_full_window = None
    KQ_UNMASKED_FULL_WINDOW_OFF_T = frozenset({3})
    # Where the K / Q / V conv runs: "smem_staged" (raw X / V by TMA, the K / Q conv in SX on the math warps, V on W1)
    # | "registers" (the one-pass register conv `_conv_one_pass` on the math warps from global loads: K / Q 4 channels
    # per lane, V 2). "registers" may change K / Q by 1 ulp.
    fused_conv_engine = "smem_staged"
    # SMEM conv weight shared loads (K / Q in SC, V in sPanel): one swizzled offset per lane, its four 16-B quads at
    # offset ^ 16 pair, instead of the swizzle per quad. Same four 128-bit shared loads and words.
    # (FP8, fused_kq_conv_unmasked_full_window builds): at these T the short-window (masked) token loop re-reads tap 2 (the old
    # conv-state row and token 0's raw row, through an opaque zero offset so LLVM cannot reuse the full-window
    # path's loads) instead of keeping the window's tap-2 words live across the valid_len == T branch. Those words
    # are the fused T6 spill without it (1 STL before the branch on every item, the LDL only on the masked path).
    # Same bytes. Measured (B200, placed, post vs): fused T6 B128 -0.31 % (faster on post and layer), B64 -0.11 %
    # (tie). Not T7: spill-free there already, and the same form measured +3.1 % (B128) / +0.6 % (B64) worse.
    # only in builds with the in-kernel norm (gated_norm_eps set; the builds measured). With a standalone norm (T6 from
    # 2561 items) the conv is spill-free without it and the reload measured slower (fused T6 B128 / B512 +0.18 / +0.16 %, plain 12 sets).
    FP8_KQ_COLD_RELOAD_T = frozenset({6})
    # cp_layout_pad (bench only): n no-ops at the kernel start (+16 n B code; _ptx.layout_pad); 0 = off.
    cp_layout_pad = 0
    # (float8_e4m3fn only; FP16 / BF16 trace unchanged): S1 fused_fp8_w0_gate_early, W0's gate-input loads at the top
    # of its item, ahead of the previous item's r_done[1] wait and the retire.
    fused_fp8_w0_gate_early = True
    # (float8_e4m3fn with fused_fp8_w0_gate_early and fused_gate_params_with_logits, fused + caller rec table only):
    # at the T in FP8_W0_USCALE_EARLY_T, W0's item-top gate loads also take the 3 history U-row scales
    # u_scale[slot, h, entry lane, u] that _fp8_row_scales loaded inside _gate_tables (ncu T7 B512: their first use
    # stalled W0 7.0 k long-scoreboard samples on the table path), the slot clamped to 0 for padding items so the loads
    # need no branch. Same values. (B200 H80 post, norm on, placed): T7 B512 table + early
    # loads vs the table row alone -0.24 %, vs the dispatched no-table path without the row -0.70 %, faster on post and layer;
    # T6 B512 -0.48 % (GPU 2, faster on post and layer), T6 B128 tie (-0.01 %); screens T6 B64 -0.22 % (tie),
    # T7 B128 -0.64 % (vs no table). Not T8 (B64 / B128 ties), T2 (B64 tie) or T1..T5 (not measured). The built /
    # no-table paths and every other T keep their code (SASS identical by construction and by check).
    # T7 takes the form by the knob fused_fp8_u_scale_early instead: W2 loses at T7 below 7011 items (B200 H80, -0.22 %
    # without it at B64) and helps at B512.
    FP8_W0_USCALE_EARLY_T = (6,)
    # S2 fused_fp8_v_tma_after_retire: the raw-V TMA after the retire (the raw K / Q TMA stays ahead of it). A knob (KNOBS;
    fused_fp8_v_tma_after_retire = True
    # fused_fp8_kq_tma_after_retire (float8_e4m3fn only; knob): the raw K / Q TMA after
    # the retire as well (False: ahead of it). Issue points only; the same TMAs, barriers and bytes.
    fused_fp8_kq_tma_after_retire = False
    # (_v_tma_flush_guard rows) how W1's flush V conv (sRawV reads) is ordered before the next item's raw-V TMA:
    #   "retire": after a live flush item the raw-V TMA goes after the retire;
    #   "gram_c_sync": W0 syncs gram_c_free (named barrier 12) on flush items instead of arriving on it; W1 syncs it
    #     after its V conv (_w1_rh_mfi), so every raw-V TMA stays ahead of the retire;
    #   "v_free": W1's 32 lanes arrive on the otherwise unused r_done[0] mbarrier after their flush V conv; W0 waits it
    #     before the early raw-V TMA that follows a live flush item.
    FP8_V_FLUSH_ORDER = "v_free"
    # FP8_V_FLUSH_ORDER_T: per-T overrides of FP8_V_FLUSH_ORDER. "v_free_kq": as "v_free", but W0 issues the early raw
    # K / Q TMA first and waits r_done[0] only before the raw-V TMA. vs "retire", post / 4-layer loop per layer: T2 H80
    # B512 -0.19 / -0.02 % (tie; "v_free" +0.21 / +0.09 %, worse), T2 H40 B1024 +0.02 / +0.04 % (ties; "v_free" +0.04 /
    # +0.06 %, worse). At T4 "v_free" is ahead of it (H80 B512 post -0.08 %, per layer -0.08 %; H40 B1024 -0.06 /
    # -0.03 %).
    FP8_V_FLUSH_ORDER_T = {2: "v_free_kq"}
    # FP8_V_FLUSH_FENCE ("gram_c_sync" / "v_free"): W1 fences (fence.proxy.async) between its flush V conv's generic
    # sRawV reads and the release toward W0's raw-V TMA (async-proxy write).
    FP8_V_FLUSH_FENCE = False
    fused_conv_weight_lane_offset = False
    #
    # V conv (W1):
    fused_v_conv_32_lanes = False        # W1's V conv on 32 lanes x 6 channels (update w: values 2 lane, 2 lane + 1;
    #                                      32-bit raw / V-home / conv-state accesses, 3 weight quads per lane) instead
    #                                      of 24 lanes x 8 channels
    fused_v_conv_unmasked_store = False  # the V conv stores its outputs of tokens >= valid_len to the V home unmasked
    #                                      (the solve's stores of those tokens are masked)
    # W1's V conv token loop (`_conv_v` / `_conv_v_32_lanes`) is rolled (unroll=1: a no-unroll hint) from
    # V_CONV_ROLLED_FROM_T[fused_v_conv_32_lanes] on. Without the hint ptxas keeps the loop rolled under
    # silu="ex2rcp" but fully unrolls the smaller "tanh" body (+6.5 KB at T8, slower), so the hint gives both SiLU forms
    # the same loop. Below that T both forms unroll fully.
    # fused_fp8_history_prewait (float8_e4m3fn, CLC launches above fused_prewait_history_max_waves waves): W0 also issues the
    # CTA's first item's old-K staging before its PDL wait (the K-ring history slots: not a layer output, disjoint
    # from this launch's window appends, as on the history_before_wait path), keeping the many-wave loop (the separate
    # GDP's history_prewait analogue; forcing the history_before_wait loop there spills). No effect on launches of at
    # most fused_prewait_history_max_waves waves (W0's old K precedes its PDL wait there anyway).
    fused_fp8_history_prewait = False
    # fused_fp8_w1_z_l2 (float8_e4m3fn with the in-kernel gated norm): W1 L2-prefetches the item's z rows after
    # its old-U staging (GdpStages._z_l2_prefetch), so the math warps' gate loads at the R / H wait hit L2.
    fused_fp8_w1_z_l2 = False
    V_CONV_ROLLED_FROM_T = {True: 6, False: 4}    # fused_v_conv_32_lanes -> the first T with the rolled loop
    #
    # W0 loads and launch shape:
    fused_first_item_early = False       # W0 issues the CTA's first item's raw-X TMA right after the prologue barrier /
    #                                      its PDL wait (outside the item loop) and its K / Q conv-weight TMA before
    #                                      the PDL wait
    fused_gate_params_with_logits = False  # W0 loads A_log / dt_bias and the history g value with the gate logits (one
    #                                        load round trip before its tables instead of two)
    fused_prewait_history_max_waves = 2  # W0 issues the first item's old K before its PDL wait on launches of up to
    #                                      this many waves (0 = never)
    # That pre-wait old-K staging runs on math warp 2 (idle until its PDL wait) right after the prologue barrier (the
    # same 32-lane staging and old_k_ready arrivals as W0's), while W0 issues only the checkpoint TMA before the barrier
    # and waits after it.
    fused_prewait_history_on_math_warp = False
    # None | "waves" (the replay GDP's rule: > 2 and <= EVICT_FIRST_WAVES waves) | "always": EVICT_FIRST on the
    # checkpoint load / store TMAs.
    fused_state_evict_first = None
    fused_next_item_tap_l2_prefetch = False  # CLC: once the next item is claimed, 14 W0 lanes L2-hint its three old
    #                                          conv-state tap rows (V / K / Q channels of its head: eleven 128-B chunk
    #                                          starts plus each region's last element)
    #
    # GDP stage forms (GdpStages):
    fused_gate_tables_on_math_warp = False  # math warp 2 builds the gate tables (loads before the K / Q conv, tables
    #                                         after its publish, as the replay GDP's math warps); W0 forms only beta
    #                                         (GdpStages.w0_builds_gate_tables = False)
    fused_unified_history_staging = None  # one old-K / old-U staging body for flush and non-flush
    #                                       (GdpStages.unified_staging); None = T < 8
    fused_inverse_branchless_select = False  # W0's diagonal-block inverse input select without the lane < 24 branch
    #                                          (GdpStages.inverse_branchless_select; lanes 24..31 invert a copy of
    #                                          block 2)
    fused_k_ring_store_after_inverse = False  # a full window's K-ring TMA store after inverse_ready
    #                                           (GdpStages.k_after_inverse)
    fused_u_pad_constant_copy = False    # T8 non-flush old-U padding rows 24..31 by a constant-false copy
    #                                      (GdpStages.u_pad_literal)
    #
    # Compile options:
    # ptxas -O2 instead of the default -O3 for the whole compile (the fused kernel and, at the standalone placement,
    # the norm kernel built with it; FusedConvGdpKernel.ptxas_options). Same outputs: ptxas only allocates registers
    # and schedules differently.
    # The B200 and B300 dispatch tables set it where it pays off (dispatch._PTXAS_O2; GATED_NORM_TABLE_SM100's
    # comment: where and why).
    fused_ptxas_o2 = False
    # Live-range forms for the DSL 4.8 compiler (NVVM 13.4). Same outputs. At the 80-register cap NVVM 13.4 keeps values live that the DSL 4.6
    # compiler recomputed late, and ptxas spills; which form spills least (and keeps ptxas's uniform datapath) depends
    # on the knob set, so the dispatch tables choose them per cell:
    fused_k_ring_addr_per_store = False  # the K / Q conv's K-ring store addresses formed at each store from opaque
    #                                      row / offset terms (`_k_ring_store_addr`) instead of one lane base
    fused_v_addr = "item_start"          # where the solve's V views take their SMEM address: "item_start" |
    #                                      "warp_uniform" | "solve" (GdpStages.v_addr_form)
    fused_kq_conv_tap_major = 1          # the K / Q conv's 8 per-channel FMA chains emitted tap-major in groups of this
    #                                      many channels (conv_math.conv_taps tap_major; 1 = channel-major; same FMAs
    #                                      and outputs): ptxas -O3 keeps channel-major chains one after another
    #                                      (4-cycle FHFMA stalls) where -O2 interleaves them
    fused_v_weights_wait_late = False    # W1's V conv waits for its weight cp.async group (and syncs the warp)
    #                                      after the v_full wait and the first raw-row load instead of before: NVVM 13.4
    #                                      code otherwise lets ptxas issue the conv-state tap loads after that wait, so
    #                                      their latency no longer overlaps it (T2 B1)
    # On a single wave the math warps retire exactly one item. A constant exit cursor lets the
    # compiler fold the math loop and its phase bits. The issuer warps keep their usual loops.
    fused_math_single_item = False
    # For power-of-two conv-state rings, wrap tap and output rows with the low bits.
    fused_conv_row_mask = False
    # Banked rings: the oldest tap row is replay_pos mod R_c itself and x_0's row (and the later tap / store rows) stay
    # unwrapped, each wrapped by one conditional subtract only where its address is formed. Same addresses and outputs.
    # Off where the row mask applies, on canonical rings, or R_c > 2^30.
    fused_conv_defer_wrap = False
    # With W0's pre-wait history (fused_prewait_history_max_waves): old K still issues before the initial CTA barrier,
    # the first checkpoint TMA after it, still before W0's PDL wait (the slot re-read from the mailbox). Same loads and
    # outputs (the T4 masked-ring CLC case below does this without the knob).
    fused_checkpoint_split = False
    # The K / Q conv's partial-window token loop (valid_len < T, with the unmasked full-window path) rolled (unroll=1)
    # next to the unrolled full-window loop. Same outputs.
    fused_kq_conv_rolled_partial = False
    # Multi-wave math warps re-read the thread index (opaque) after the SX-ready arrival, so tid / lane need not stay
    # live across the K / Q conv (gdp_stages). Same outputs.
    fused_math_refresh_tid = False
    KNOBS = frozenset({
        "fused_kq_conv_unroll", "fused_kq_conv_pingpong", "fused_kq_conv_unmasked_full_window", "fused_conv_engine",
        "fused_conv_weight_lane_offset", "fused_v_conv_32_lanes", "fused_v_conv_unmasked_store",
        "fused_first_item_early", "fused_gate_params_with_logits", "fused_prewait_history_max_waves",
        "fused_prewait_history_on_math_warp", "fused_state_evict_first", "fused_next_item_tap_l2_prefetch",
        "fused_gate_tables_on_math_warp", "fused_unified_history_staging", "fused_inverse_branchless_select",
        "fused_k_ring_store_after_inverse", "fused_u_pad_constant_copy", "fused_ptxas_o2",
        "fused_k_ring_addr_per_store", "fused_v_addr",
        "fused_v_weights_wait_late", "fused_kq_conv_tap_major", "fused_math_single_item",
        "fused_conv_row_mask", "fused_conv_defer_wrap",
        "fused_checkpoint_split", "fused_kq_conv_rolled_partial", "fused_math_refresh_tid",
        "fused_solve_v_lane", "fused_stage_row_limit", "fused_gwait_literal", "fused_cursor_word"})
    # Instruction-cut knobs for any state dtype (catalog FP8_CUTS_CATALOG_1228 A2 / A3 / B2 / B4; the 16-bit session's
    # FP16_MERGE_KNOBS_1229). None = the dtype's default: float8_e4m3fn the per-T class rules (GdpStages.
    # SOLVE_V_LANE_FUSED_T, STAGE_ROW_LIMIT_T, FP8_CURSOR_WORD_T + the maskless-T8 rule; FP8's new Gram is always the
    # spec-literal form), 16-bit off. True / False force the form at this launch. Same values either way.
    #   fused_solve_v_lane (A2): the solve's V-tile ldmatrix addresses from one per-lane swizzled offset per item.
    #   fused_stage_row_limit (A3): the old-K / old-U staging's zero-fill predicate as one per-lane row limit.
    #   fused_gwait_literal (B2, 16-bit new Gram only; FP8's _issue_new_gram_fp8 is literal already): the S2T chunk-1
    #       copies, the gram_a_ready commit, then the chunk-0 copies (each at its MMA's TMEM A address), then the wait.
    #   fused_cursor_word (B4, CLC loops): W0 lane 0 stores the whole next loop cursor in mailbox word 5; W1 / math load
    #       it instead of re-deriving it.
    fused_solve_v_lane = None
    fused_stage_row_limit = None
    fused_gwait_literal = None
    fused_cursor_word = None
    @property
    def ptxas_options(self):
        """The compile's extra ptxas options (host.compile_ffi): "-O2" with fused_ptxas_o2, else None (the DSL's
        default -O3)."""
        return "-O2" if self.fused_ptxas_o2 else None

    # (float8_e4m3fn, V_LANE_ADDRESSES, fused_v_conv_32_lanes, unrolled token loop): the V-home store address of row r
    # as (vbase ^ 16 (r & 7)) + 128 r with vbase = sv_addr + 4 lane once per item (sv_addr 1024-B aligned, 4 lane < 128:
    # the swizzle's XOR touches only the lane bits), r a trace-time constant (the loop unrolled in Python, as ptxas
    # unrolled it): one LOP3 per store instead of the add / shift / LOP3 of `_swizzle_row_address`.
    V6_STORE_XOR = True
    # S2 from T >= V6_STORE_XOR_MIN_T (H80 T1 B128 timed +0.15 us WORSE with S2 in the stack, T1 B64
    # tie; T2..T4 tie / BETTER).
    V6_STORE_XOR_MIN_T = 2
    # and only up to V6_STORE_XOR_MAX_T. T5 builds with fused_v_conv_32_lanes and the unrolled V loop compile S2 by
    # the rule above, never timed alone: S2 off at H80 T5 B128 / B512 timed -0.36 / -0.18 % (BETTER), while
    # at T4 S2 off is +0.38 / +0.47 % (B128 / B512, WORSE).
    V6_STORE_XOR_MAX_T = 4
    # (float8_e4m3fn, fused_v_conv_32_lanes): W1 issues its V conv's conv-state tap loads (global; `_conv_v6_pre`)
    # BEFORE its old-U staging; the V weights' cp.async staging, wait_group 0 and the rest stay where they were.
    # Measured (H80, in the stack, vs without v6_weights_first): T4 B128 -0.5 %, T4 B64 -0.3 %, T2 / T1 B64 tie. Up to
    # V6_WEIGHTS_FIRST_MAX_T (the first form, which also staged the weights early, was +0.3 % at T8 B128). Staging the
    # weights before the old U as well (with wait_group 1 or 0) timed the same or worse. (Racecheck reports
    # write-after-read / write-after-write classes on sPanel's V weight
    # rows (W1's cp.async vs the previous item's panel reads / W0's panel rows) with this form too, intermittently, from
    # u1 on: a false positive of the named-barrier retire (see _retire_item).)
    V6_WEIGHTS_FIRST = True
    V6_WEIGHTS_FIRST_MAX_T = 4
    # with the rolled V token loop (`_v_loop_unroll == 1`) S6t only up to V6_WEIGHTS_FIRST_ROLLED_MAX_T: on
    # H80 T4 B512 (fused_fp8_v_conv_rolled) timed +0.49 us (step) / +1.11 us (leave-one-out) WORSE with S6t, while the rolled
    # T3 rows (H80 B64 / B128) timed -0.45 / -0.70 % BETTER with it. Unrolled loops: up to V6_WEIGHTS_FIRST_MAX_T.
    V6_WEIGHTS_FIRST_ROLLED_MAX_T = 3
    # fused_fp8_v_conv_rolled (knob): None = V_CONV_ROLLED_FROM_T; True / False: the rolled hint at any T / no hint.
    fused_fp8_v_conv_rolled = None
    # (float8_e4m3fn only; FP16 / BF16 trace unchanged): W1's V conv runs a mask-free copy of its token
    # loop for full windows (`_conv_v_loop` / `_conv_v6_loop`) where the loop masks its outputs (not fused_v_conv_unmasked_store: the
    # maskless loop keeps only the conv-state store predicate, and the second copy measured +1.3 % at T4 B64).
    V_FULL_WINDOW_LOOP = True
    # (float8_e4m3fn only): one solve / epilogue copy with masked stores (GdpStages.fp8_solve_one_copy), on
    # builds whose V loop zeroes the rows of tokens >= valid_len (not fused_v_conv_unmasked_store: the maskless loop stores the conv
    # of stale raw rows there, which the masked solve never reads).
    FP8_SOLVE_ONE_COPY = True
    # n6 (float8_e4m3fn only): (GdpStages.FP8_SUMQ2_IN_LOOP, sum q^2 of both halves inside the rolled
    # requant loop) also on fused_v_conv_unmasked_store builds. False: s6 off there (the fused T8 B512+ rows; s6 measured +0.05..+0.11 %
    # at fused T8 B512). Same values either way (same accumulators and order). n6 alone
    # -0.04 / -0.05 % (ties); with the r1 code factor (FUSED_Q_FACTOR_RT1_T) -0.16..-0.18 % at fused T8 B512.
    FP8_SUMQ2_IN_LOOP_MASKLESS = False
    # (float8_e4m3fn only): the V loop's sRawV / V-home addresses as `_swizzle_row_address(base + lane
    # byte + 128 row)` (bases 1024-B aligned: sRawV, SKT rows 32 / 48; one shift + LOP3 per address).
    V_LANE_ADDRESSES = True
    # (float8_e4m3fn only): the raw-V TMA writes sRawV unswizzled (SWIZZLE_NONE, 128-B rows; only W1's
    # V conv reads it, and its LDS (v6: 32 lanes x 4 B of one row; vec 8: 8 lanes x 16 B per row and quarter-warp) are
    # conflict-free without the swizzle), so a raw row's lane address is base + 128 row + lane byte: no per-row swizzle.
    V_RAW_PLAIN = True
    # fused_fp8_v_raw_plain (knob, float8_e4m3fn only): None = V_RAW_PLAIN decides; True / False: the unswizzled raw
    # V rows at this launch or not (False also turns off the V6_STORE_XOR loop form, which needs them). Same values.
    fused_fp8_v_raw_plain = None
    # (float8_e4m3fn only) at these T the raw K / Q TMA writes SX's BF16 raw rows unswizzled (SWIZZLE_NONE, 128-B rows),
    # so the K / Q conv's raw-row loads are base + 128 row + lane byte (no per-row SHF + LOP3). Only the K / Q conv reads
    # the raw rows (the FP8 MMAs read the SX8 code rows, which stay SW128; dead / short rows are zeroed whole), and its
    # 16-B lane loads cover one 128-B row per quarter warp, conflict-free either way. Same values. Empty = off.
    X_RAW_PLAIN_T = (4, 7)
    # fused_fp8_x_raw_plain (knob, float8_e4m3fn only): None = X_RAW_PLAIN_T decides; True / False: the unswizzled raw
    # K / Q rows at this launch or not (set per FP8 table row).
    fused_fp8_x_raw_plain = None
    # fused_fp8_glue_tid_plain (knob, float8_e4m3fn only): None = GdpStages.GLUE_TID_PLAIN_FUSED_T decides; True / False:
    # the item header's plain %tid.x (A12) at this launch or not (set per FP8 table row).
    fused_fp8_glue_tid_plain = None
    # (float8_e4m3fn only): at T1 the K / Q conv runs on math warps 2 and 3 only, half-warp h of warp w
    # owning SX row vector 2 (w - 2) + h (16 lanes x 8 channels; token 0 only). The default lane map gives each warp one
    # vector and its parity-1 half a token T1 does not have (computed, not stored), so this halves the conv's warps and
    # per-warp setup; warps 4 / 5 skip the conv. Same per-row arithmetic (16-lane butterflies).
    KQ_T1_TWO_WARPS = True
    # the T1 gate-table math warp (4 or 5; 0 = W0's tables as the dispatch row says; __init__). Warp 5:
    # warp 4 also loads the epilogue_smem_rows norm's z rows at T1 (table warp 4 measured +6.9 % at H80 T1 B64).
    FP8_T1_TABLE_WARP = 5
    # with a table warp other than 2 (T1: 4 / 5, T2: W1), warp 2 runs its own post-retire U tail
    # (fp8_w2_self_tail: no park, no W2_HELPER pass; parking warp 2 anyway measured +1.5 / +2.2 % at T2 B128 / B64).
    FP8_T1_W2_SELF_TAIL = True
    # the T at which W1 builds the gate tables (no idle math warp there: the K / Q conv uses all four).
    FP8_W1_TABLES_T = frozenset({2})
    # and at these T when W1's V conv token loop is not rolled (`_v_loop_unroll`). SMSP pairs (in the slot
    # model where warps 0, 2, 4 share an SMSP pair): W0 issued ~380 more instructions per item than W1 at fused T4, ncu
    # smsp__inst_executed max / avg 1.14 (intra-SM ~1.10); W1's tables move ~125 of them to the other pair.
    # Post (B200, H80 + H20): T4 B128 -1.4 %, B192 -1.2 %, B512 -2.4 %, H20 B512 -2.7 %. With the rolled V loop (the
    # fused_fp8_v_conv_rolled rows: B <= 96 at H80, H8 B1024, H20 B256) W1's tables cost +10..12 % (H8 B1024: +11.0 %; flipping
    # fused_fp8_v_conv_rolled off there with W1's tables measured -0.6 % vs the dispatch row: a knob-stage candidate).
    FP8_W1_TABLES_UNROLLED_V_T = frozenset({4})
    # (float8_e4m3fn, SMEM conv, T in KQ_TAPS_SMEM_T): W0 stages the K / Q conv's three old conv-state tap
    # rows of an item (3 x 512 channels, BF16: 3 KB) into sTaps by 16-B cp.async as soon as it knows the item (its
    # claim, mid previous item; the CTA's first item after W0's PDL wait), completing taps_full (32 noinc arrivals);
    # the conv lanes wait taps_full and read their 3 x 16 B by LDS instead of 3 16-B global loads at the conv's start.
    # Same words. Only where sTaps fits the 4-CTA SMEM budget with the path-order table (`kq_taps_smem`).
    # Off at every T: the dispatched fused T2 range (up to 1600 items) runs one to three items
    # per CTA, so W0's staging of the first item's taps sits on the CTA's critical path (W0's prologue: PDL wait ->
    # raw X -> taps -> gate tables -> Gram) instead of overlapping a previous item, while the conv lanes' 3 16-B global
    # loads are issued right after their own PDL wait. Taps off (output bytes identical), B200 H80 post, 12 sets: T2
    # B1 / B2 / B4 / B8 / B14 norm on -2.1 / -2.1 / -2.9 / -2.6 / -2.1 %, B1 / B8 norm off -2.1 / -1.8 %.
    KQ_TAPS_SMEM_T = frozenset()
    KQ_TAPS_BYTES = 3 * 4 * 128 * 2
    # the FP8 fused CTA's SMEM end before its optional tail buffers (sTaps, the wide-panel U
    # transpose tail, the path-order table): compact plan + smem_conv appends + sRawV (1024-B aligned). The two fit
    # checks below use it; if the plan grows, update it (an over-budget build fails at launch: smem = SMEM_CTA4_CEILING).
    FP8_FUSED_PLAN_END = 50176
    # fused_fp8_norm_spread (knob, float8_e4m3fn with the in-kernel epilogue norm): None = at
    # GdpStages.FP8_FUSED_NORM_SPREAD_T; True / False: the spread (16-lane) / 8-lane norm form at any T (at T1..T4
    # too, ceil(T / 2) warps; same bytes).
    fused_fp8_norm_spread = None
    # (float8_e4m3fn, odd T, fused_kq_conv_unroll builds; `_kq_dummy8`): the unrolled K / Q pair loop in T8's shape. It
    # loads token T's raw rows as well (a dummy 8th token, computed and never stored), so the next-taps loads carry no
    # odd-T guard, and the math warps do not issue the flush MMAs (math_flush_issue off, as at T5 / T6 / T8). Measured
    # (B200, post, norm on, placed vs): H80 B128 (rolled -> unrolled dispatch row) -2.13 %, H80 B64 -2.43 %, H20
    # B512 -1.84 %, H8 B1280 -1.52 %; screens -1.5..-3.7 % from H80 B8 to H8 B2048 (H8 B4096 tie). Alone: the unrolled
    # loop +0.6 %, + the dummy loads +0.2 %, the math flush off on the rolled loop +1.8 % (+0.8 %), the dummy
    # loads on the rolled loop +1.2 % (so unrolled builds only). Fused T5 / T6 with dummy tokens up to 8: +3.4 / +3.9 %.
    KQ_DUMMY8_T = frozenset({7})
    # (float8_e4m3fn, SMEM conv, not the T1 two-warp map): the K / Q conv's lane-constant SX / SC
    # addresses (the token-0 / tap-3 raw-row loads, the next-taps loads of the T4 pair, the code-row stores and the
    # weight run) are formed once per CTA from %tid.x in the math warps' prologue (`_kq_lane_words`), packed two
    # 16-bit offsets per register (offsets from the 1024-B aligned SX / SC bases, swizzle applied), and only unpacked
    # per item (one LOP3 / shift each) instead of rebuilt from the opaque per-item tid (row x 128, lane chunk,
    # swizzle).
    # Measured (H80, vs the build without it): T4 B128 -1.5 %, T4 B512 -0.9 % (K / Q pair loop not unrolled: fused_kq_conv_unroll off); with
    # the unrolled loop (T4 B64 row) and at T2 it was a tie alone and cancelled S2's gain in combination (T4 B64 +0.3 %
    # vs S2's -0.6 %; T2 tie vs S2's -0.15 %): so T4 without fused_kq_conv_unroll only.
    KQ_LANE_HOIST_T = frozenset({4})
    # the U-ring quantizer's and the flush requant's scalars in their relaxed forms (GdpStages).
    fp8_relaxed_scalars = True
    # fp8_kq_fixed_scale (the fixed K / Q grid):
    # the fused K / Q rows on ONE constant grid instead of a per-row amax scale. L2-normalized rows satisfy |k| <= 1
    # and |q| <= the attention scale <= 1, so codes = cvt.rn.satfinite.e4m3x2(fl(y f)) with f = rsqrt(sum y^2 + EPS) x
    # fl(c x 448) (c = 1 for K, the attention scale for Q: `l2norm_scale` with qk_scale x 448) and every stored row
    # scale is fl32(1/448) (conv.KQ_Q_FULL_RANGE: c = 1 for Q too; the attention scale then is the GDP's
    # compile-time per-layer constant fl32(scale x fl32(1/448)), GdpStages.q_attn_scale / _q_grid_scale). No amax, no
    # max butterfly, no rate: replaces the earlier relaxed row quantizer (kept for fp8_kq_fixed_scale = False). The
    # grid saturates for |q| > 1 (REVIEW F1: 1.5 % of Q codes at scale 4), so
    # the op rejects |scale| > 1 on the FP8 path (ValueError, either path). The in-kernel alternative (Q grid
    # 448 / max(1, scale), row scale max(1, scale) / 448: two FMNMX per item) was measured +2.2 / +2.0 % post at T4
    # B128 / B192 against this form. the separate conv is on the same grid
    # (conv.KQ_FIXED_SCALE), and neither path reads or writes k_scale (GdpStages.fp8_kq_free_hist / _store), so
    # fused and separate launches share one pool.
    fp8_kq_fixed_scale = True
    # fp8_u_item_scale (knob; GdpStages): one U scale per item instead of per U row, off by default (not the contract).
    fp8_u_item_scale = False
    # float8_e4m3fn: the K / Q token loop by step pairs (`_conv_kq_pair_fp8`, which does not spill in the hot loop
    # with the fixed K / Q grid's code path): each pair's row sums of squares and amax by ONE transposed
    # butterfly (5 shuffles per quantity instead of 8) and one rsqrt / rate per lane for both steps; same bits. On at
    # these T when the pingpong loop is on, or when the whole loop is one pair (T4).
    fp8_kq_pair = True
    KQ_PAIR_T = frozenset({4, 5, 6, 7, 8})
    # fused_fp8_kq_conv_pair (knob, float8_e4m3fn only): None = KQ_PAIR_T; False: no pairing at any T; True: pairing at
    # any T where the loop allows it (the pingpong loop or a one-pair loop).
    fused_fp8_kq_conv_pair = None
    # The masked (valid_len < T) loop pairs only at these T (the review's "fv" gate): at T5..T8
    # the masked pair loop spilled a K-ring address (STL.64 / LDL.LU.64) and measured +0.7 / +1.4 % at T8 B64 / B128
    # with 35 % short drafts; there the masked loop stays `_conv_kq_step`'s (F2's) and only the full-window loop pairs.
    KQ_PAIR_MASKED_T = frozenset({4})
    # The non-flush history-Gram SC store runs on math warp 2 (GdpStages.hist_gram_warp; faster or tied at T4 and T8).
    hist_gram_warp = 2
    # (SMSP pairs, in the slot model where warp 2 shares W0's pair): the float8_e4m3fn fused kernel's history-Gram
    # SC store on this math warp at these T (warp 5, W1's pair; it reads its own TMEM lanes 32..63, which hold the same
    # rows). screens (B200, post, H80 B128): T1 -0.5, T2 -0.35, T3 -0.4, T4 -0.3, T5 -0.25, T6 -0.15 %; T7 / T8
    # ties (warp 3 instead: T4 -0.3 %, T1 +0.2 %).
    FP8_HIST_GRAM_WARP_T = {1: 5, 2: 5, 3: 5, 4: 5, 5: 5, 6: 5}
    # The GDP stage forms (GdpStages): the column inverse and the N24 non-flush history Gram, as in the replay GDP's
    # larger-batch form. The fused kernel supports no other form.
    column_inverse = True
    # fused_fp8_w2_self_tail: GdpStages.fp8_w2_self_tail (float8_e4m3fn with W0's gate tables; None = on at T4 only;
    # ).
    fused_fp8_w2_self_tail = None
    # fused_fp8_path_order (knob; float8_e4m3fn only): the CLC item order groups the items by path. Item i =
    # (request i // H, head i % H), and a request's H items share its hist_len, so the flush / non-flush paths of the
    # items running at once are as mixed as the requests: CTAs on different paths thrash the instruction cache (ncu:
    # no_instruction stalls 1.5x) and fall out of phase. Measured (T4, 20480 items, the H80 knob set): random request
    # order costs +6 % at H80 and +17 % at H8 over flush-first order, which is the whole "H dependence" at fixed
    # items. With the path order, grid index c maps to request rank c // H in a stable flush-first order of the
    # requests (head c % H): W0 builds a per-CTA int16 order table (before its PDL wait: hist_len is metadata) and maps
    # the CTA's first item and every claimed index (_map_claimed_pair: one LDS). Same items, same work,
    # only the order changes. None: on with CLC (more items than resident slots) for float8_e4m3fn up to
    # PATH_ORDER_MAX_BATCH requests (and the per-T / per-(T, H) caps below); True / False force it (True still needs
    # float8_e4m3fn; it also lifts the per-T / per-(T, H) caps: the SMEM table's capacity, packed up
    # to PATH_ORDER_PACKED_MAX, is the only limit; a per-row tuning knob, as the separate GDP's fp8_path_order).
    # the build runs before the CTA barrier, so its latency is the whole CTA's start-up (a 400-step
    # serial chain there costs ~3 us of post); the coalesced ballot build and the unsigned, divide-once claim mapping
    # cut the order's cost vs caller-pre-sorted requests from 0.9 / 2.2 / 5.1 us to 0.5 / 1.2 / ~4 us (T4 H80 B64 /
    # H80 B256 / H8 B2560). The table (2 B per request after sRawV, from 50,176 B) fits the 4-CTA SMEM budget up to
    # 3,584 requests.
    fused_fp8_path_order = None
    PATH_ORDER_MAX_BATCH = 3584
    # Per-T caps below PATH_ORDER_MAX_BATCH (bracket, T1 H8, order on vs the same build with it off, with
    # the build: B2048 -2.2 %, B3072 +0.38 %, B3584 +0.44 %; re-bracket: B2048 -1.2 %, B2560
    # -0.9 %, B3072 +0.7 %, B3584 +1.0 %; 2561..3071 unmeasured.)
    # (rolled build + packed table; H8, order on vs off): T1 B3072 -2.5 %, B3584 -1.3 %, B4096 -1.5 %, so no T1 cap;
    # at B4096 T2 -4.5 %, T4 -6.8 %, T8 -6.6 %.
    # (T1 H8, order on vs off): B1024 order on -4.7 % (off +4.88 %), B1536 / B2048 / B3072 / B4096 order
    # off -0.67 / -0.68 / -1.52 / -0.86 % (H20 B1024 tie): T1 cap at the midpoint 1254.
    PATH_ORDER_MAX_BATCH_T = {1: 1254}
    # Per-(T, H) caps that replace PATH_ORDER_MAX_BATCH_T at H >= h_min (rows (h_min, cap), first match;
    # B200, forced fused, post, order on (caps lifted) vs off, same build; with the order the T1 "split" phase form
    # stays on): T1 H80 B1024 / B1536 / B2048 / B3072 / B4096 -1.49 / -1.47 / -1.74 / -1.75 / -1.60 %, H40 -1.28 /
    # -1.36 / -1.03 / -1.29 / -0.85 % (placed placed: H40 B2048 / B4096 about -1.1 / -0.8 %); 4-layer loop
    # A_layer H80 B1536 / B2048 / B4096 (L=2) -0.85 / -0.95 / -0.94 %, H40 B4096 -0.61 % (A/A <= 0.01 %).
    # H20 B1536 / B2048 / B4096 -0.96 / -0.55 / +0.07 % (cap at the last timed win), H8 B2048 / B4096 -0.01 / +0.99 %
    # (the 1254 cap stands below H20).
    PATH_ORDER_MAX_BATCH_TH = {1: ((40, 4096), (20, 2048))}
    # Per-T request counts up to which W0 takes the lane-consecutive table build (`_path_order_build_lanes`)
    # instead of the coalesced ballot build (T8 H8, lane build vs ballot build: B640 -0.95 %,
    # B1280 tie, B3584 +0.50 %; the ballot build at T8 H8 B640 +0.56 %, at T8 H80 B64 / B128 the two tie).
    # (the rolled build above PATH_ORDER_ROLLED_FROM_T[8] = 1024 requests at T8: lane build at T8 H8 B640 / B896
    # 0.6 / 0.5 % faster, rolled at B1280 1.7 % faster, B3584 3.9 % faster than the ballot build.)
    PATH_ORDER_LANE_BUILD_MAX_BATCH_T = {8: 1280}
    # request counts above which W0 uses the one-pass two-ended rolled build (`_path_order_build_rolled`;
    # bounded code; flush requests ranks 0.., non-flush ones B - 1, B - 2, ..) instead of the lane / ballot builds, and the
    # packed table (1.5 B per request: low bytes + high nibbles; 12-bit request index) above PATH_ORDER_MAX_BATCH up to
    # PATH_ORDER_PACKED_MAX requests (4,096 x 1.5 B = 6,144 of the 7,168 free bytes).
    PATH_ORDER_ROLLED_FROM = 0
    # at T8 the rolled build only above 1280 requests (the lane build up to 1280): on the f7 stack the rolled
    # build lost at T8 H8 B1152 / B1280 (+1.4 / +0.7 % vs the lane build; order3 alone had measured 1024).
    PATH_ORDER_ROLLED_FROM_T = {8: 1280}
    PATH_ORDER_PACKED_MAX = 4096
    # float8_e4m3fn-only knobs (FusedConvGdpKernel(..., knobs) accepts them on FP8 builds only; KNOBS stays the
    # 16-bit set).
    FP8_KNOBS = frozenset({
        "fused_fp8_path_order", "fused_fp8_w2_self_tail", "fused_fp8_v_tma_after_retire", "fused_fp8_kq_tma_after_retire", "fused_fp8_v_conv_rolled", "fused_fp8_kq_conv_pair",
        "fp8_u_item_scale", "cp_layout_pad", "fused_fp8_history_prewait", "fused_fp8_w1_z_l2", "fused_fp8_norm_spread",
        "fused_fp8_w1_ports_balance_off", "fused_fp8_flush_min_ct", "fused_fp8_fad", "fused_fp8_tmem_hoist", "fused_fp8_u_scale_early", "fused_fp8_d_early_flush",
        "fused_fp8_gram_mma_local", "fused_fp8_phase", "fused_fp8_x_raw_plain", "fused_fp8_glue_tid_plain",
        "fused_fp8_v_raw_plain", "fused_fp8_u_scale_early_nt", "fused_fp8_w0_loads_first", "fused_fp8_phase_roles",
        "fused_fp8_sumq2_in_loop", "fused_fp8_norm_uaddr", "fused_fp8_gate_in_ahead"})
    # knobc (float8_e4m3fn only; None = the class constant decides, True / False force; all value-identical):
    # fused_fp8_sumq2_in_loop (GdpStages.FP8_SUMQ2_IN_LOOP_MIN_T and FP8_SUMQ2_IN_LOOP_MASKLESS), fused_fp8_norm_uaddr
    # (GdpStages.NORM_UADDR_FUSED_T / NORM_SPREAD_UADDR_T). (knobc's cursor word / solve V lane knobs are the any-dtype
    # fused_cursor_word / fused_solve_v_lane above.)
    fused_fp8_sumq2_in_loop = None
    fused_fp8_norm_uaddr = None
    # fused_fp8_gate_in_ahead (knob, float8_e4m3fn only): where a math warp builds the gate tables
    # (FP8_T1_TABLE_WARP at T1), W0 stages the next item's gate inputs (a logits, A_log, dt_bias, history g values,
    # history U-row scales) into sGateIn by 4-B cp.async right after it publishes that item's mailbox (the first
    # item's in its prologue), completing on gate_in_full (32 noinc arrivals per live item); the table warp waits
    # gate_in_full and reads them from SMEM instead of issuing dependent global loads at its item start. One buffer:
    # W0 issues item j + 1's copies only after its panel acquired item j's gate_tables_ready, so the table warp has
    # read item j's words. Same values (bit-identical outputs).
    fused_fp8_gate_in_ahead = False
    # fused_fp8_phase (knob, float8_e4m3fn only): GdpStages.fp8_phase at this launch (None = off).
    fused_fp8_phase = None
    # fused_fp8_phase_roles (knob, float8_e4m3fn only): GdpStages.fp8_phase_roles (None = every role).
    fused_fp8_phase_roles = None
    # fused_fp8_fad (knob, float8_e4m3fn only; FP8 table rows; TODO: goes with
    # gdp_stages.FP8_D_SINGLE_ROUNDING): False = FP8_D_SINGLE_T decides; True = the two-rounding D (D = fl16(fl16(c) code), judged by the
    # two-rounding D gates) at this launch even where FP8_D_SINGLE_T keeps the single-rounding D. FP8_D_SINGLE_ROUNDING = True overrides it.
    # True also replaces the "all_pack" form (FP8_D_ALL_PACK_T) by form True at this launch (the same
    # two-rounding D bytes; the table warp stores c16 instead of _build_d packing it).
    fused_fp8_fad = False
    # fused_fp8_u_scale_early (knob, float8_e4m3fn fused + caller rec table only; FP8 table rows): False = FP8_W0_USCALE_EARLY_T decides; True = W0's early U-row-scale loads at this launch at any T. Same
    # values either way.
    fused_fp8_u_scale_early = False
    # FP8 small-B knobs (float8_e4m3fn only; all off = unchanged):
    # fused_fp8_u_scale_early_nt: W0's item-top gate loads also take the 3 history U-row scales (_fp8_row_scales'
    # loads inside _gate_tables) without a caller table (the fused_fp8_u_scale_early form, any table). Same values.
    fused_fp8_u_scale_early_nt = False
    # fused_fp8_w0_loads_first: W0 (w0_tables) issues the item's history loads (old K, checkpoint TMA) before it builds
    # the gate tables, so the old-K expansion is not behind the table chain. Same values.
    fused_fp8_w0_loads_first = False
    # fused_fp8_d_early_flush (knob, float8_e4m3fn fused early D builds only; FP8 table rows):
    # False = FP8_D_EARLY_FLUSH_T decides; True = the flush D early (GdpStages._d_early_flush) at this launch at any T.
    # Same values either way.
    fused_fp8_d_early_flush = False
    # fused_fp8_tmem_hoist (knob, float8_e4m3fn only; FP8 table rows): the math warps'
    # TMEM-base hoist (GdpStages._glue_tmem_hoist) at the fused T in GLUE_TMEM_HOIST_FUSED_KNOB_T; False = off there.
    fused_fp8_tmem_hoist = False
    # fused_fp8_flush_min_ct (knob, float8_e4m3fn only; FP8 table rows): flush_min compiled
    # in (prepare_fused's value joins the compile key; the run-time Int32 argument is then unused and the host
    # checker requires it to equal the compiled value).
    fused_fp8_flush_min_ct = False
    # fused_fp8_gram_mma_local (knob, float8_e4m3fn only; dispatch.FP8_48_GRAM_MMA_LOCAL, CuTe DSL >= 4.8): the new-Gram
    # kind::f8f6f4 TiledMma is built in the kernel instead of being passed from the host. DSL 4.8 passes a host-built
    # TMEM-A f8f6f4 atom's runtime fields as kernel parameters: its disable-output-lane mask (4 x 32 bits, loaded at
    # entry) becomes a register operand of every new-Gram tcgen05.mma, live through the item loop (4.6.2: the literal
    # 0). Built in the kernel, the mask is the literal again. Same MMAs either way.
    fused_fp8_gram_mma_local = False

    def __init__(self, ring_slots: int, stochastic_rounding: bool, write_diagnostic_fp32_u: bool, *, batch_plan: tuple,
                 heads: int, x_pitch: int, conv_rows: int, pdl: bool, resident_slots: int, min_blocks: int = 4,
                 zero_inactive_out: bool = False, tokens: int = 8, knobs: tuple = (), ring_layout: str = "canonical",
                 ring_start_modulus: int | None = None, state_dtype: str = "float16", silu: str = "ex2rcp",
                 conv_line_stride: int | None = None, k_slot_stride: int | None = None, null_block_id: int = -1,
                 gated_norm_eps: float | None = None, gated_norm_impl: str = "epilogue_lanes",
                 launch_dependents: bool = False, g_clamp: float | None = None,
                 work_table: str | None = None, pdl_trigger: str = "wave",
                 q_attn_scale: float | None = None, flush_min_ct: int | None = None, fp8_scale_fit: str = "norm"):
        assert 1 <= tokens <= 8 and conv_rows >= tokens + WIDTH - 2
        # The FP8 flush scale's fit (GdpStages.fp8_scale_fit; an instance attribute only off the default).
        assert fp8_scale_fit in GdpStages.FP8_SCALE_FITS
        if fp8_scale_fit != "norm":
            self.fp8_scale_fit = fp8_scale_fit
        # (knob fused_fp8_flush_min_ct): the compiled flush_min, or None (run-time).
        self.flush_min_ct = None if flush_min_ct is None else int(flush_min_ct)
        # the attention scale as a compile-time constant (GdpStages.q_attn_scale; FP8 path).
        self.q_attn_scale = None if q_attn_scale is None else float(q_attn_scale)
        # the caller's work table form (GdpStages.work_table; float8_e4m3fn only).
        assert work_table in (None, "perm", "rec", "rec_aos") and (work_table is None or state_dtype == "float8_e4m3fn")
        self.work_table = work_table
        # the deferred record use only at FP8_WT_CLAIM_DEFER_T (measured at T1 / T2 / T4 / T8).
        self.wt_claim_defer = self.wt_claim_defer and tokens in self.FP8_WT_CLAIM_DEFER_T
        self.g_clamp = g_clamp      # in-kernel gates: log_alpha = max(log_alpha, -g_clamp) (compile-time), or None
        # PDL dependents released from the last wave (GdpStages.launch_dependents).
        self.launch_dependents = bool(launch_dependents)
        # Where (GdpStages.pdl_trigger): an instance attribute only off the default "wave".
        assert pdl_trigger in PDL_TRIGGERS and pdl_trigger != "none", pdl_trigger
        if pdl_trigger != "wave":
            self.pdl_trigger = pdl_trigger
        # The epilogue's gated RMSNorm (GdpStages.gated_norm_eps / gated_norm_impl; None = off).
        self.gated_norm_eps = None if gated_norm_eps is None else float(gated_norm_eps)
        # batch_plan: the launch's B-derived build choices (fused_batch_plan; GdpStages.batch_plan). B itself is a
        # run-time value (out.shape[0]): the grid, the item loops' bound and the metadata extents.
        self.batch_plan = dict(batch_plan)
        assert set(self.batch_plan) == set(BATCH_PLAN_FIELDS) | (
            set(FP8_BATCH_PLAN_FIELDS) if state_dtype == "float8_e4m3fn" else set()), batch_plan
        # T8 epilogue norm on launches of >= Z_L2_MIN_ITEMS items: W1's z L2 prefetch (GdpStages.z_l2_prefetch).
        self.z_l2_prefetch = bool(self.batch_plan["z_l2_prefetch"])
        assert not self.z_l2_prefetch or (tokens == 8 and self.gated_norm_eps is not None
                                          and gated_norm_impl == "epilogue_lanes")
        self.gated_norm_impl = gated_norm_impl
        # Padding rows: state_indices <= null_block_id (GdpStages.null_block_id).
        assert null_block_id >= -1
        self.null_block_id = null_block_id
        assert silu in SILU_MODES, silu
        self.silu = silu
        # The checkpoint dtype (GdpStages.state_dtype): float16, bfloat16 or float8_e4m3fn (the FP8 path: E4M3 state,
        # K / Q codes on the fixed 1/448 grid, U ring codes with FP32 row scales). float32 runs the separate pair only.
        assert state_dtype in ("float16", "bfloat16", "float8_e4m3fn")
        self.state_dtype = state_dtype
        # banked (GdpStages.ring_layout): R = 2 S (S >= 8 + T); the bank_words tensor carries the bank words (canonical:
        # ring_start, never read).
        assert ring_layout in RING_LAYOUTS and ring_slots >= min_ring_slots(tokens, ring_layout)
        assert ring_layout == "canonical" or ring_slots % 2 == 0
        # ring_start_modulus (canonical, GdpStages.ring_start_modulus): the caller's ring_start wraps at this multiple
        # of R.
        assert ring_start_modulus is None or (ring_layout == "canonical" and ring_start_modulus % ring_slots == 0)
        self.ring_layout = ring_layout
        self.ring_start_modulus = ring_start_modulus
        # knobs: ((name, value), ...) of the tuning attributes above, set for this launch.
        knobs = dict(knobs)
        assert set(knobs) <= (self.KNOBS | self.FP8_KNOBS if state_dtype == "float8_e4m3fn" else self.KNOBS), knobs
        for name, value in knobs.items():
            setattr(self, name, value)
        assert self.fused_fp8_phase in GdpStages.FP8_PHASES, knobs
        if self.fused_fp8_phase is not None:
            self.fp8_phase = self.fused_fp8_phase
        assert self.fused_fp8_phase_roles is None or set(self.fused_fp8_phase_roles) <= set(GdpStages.FP8_PHASE_ROLES), knobs
        if self.fused_fp8_phase_roles is not None:
            self.fp8_phase_roles = tuple(self.fused_fp8_phase_roles)
        assert isinstance(self.fused_first_item_early, bool), knobs
        assert self.fused_conv_engine in ("smem_staged", "registers"), knobs
        assert isinstance(self.fused_ptxas_o2, bool), knobs
        assert self.fused_v_addr in ("item_start", "warp_uniform", "solve"), knobs
        assert self.fused_kq_conv_tap_major in (1, 2, 4, 8), knobs
        assert type(self.cp_layout_pad) is int and 0 <= self.cp_layout_pad <= 64, knobs
        if self.state_fp8 and self.fused_conv_engine == "registers":
            # float8_e4m3fn: no register conv engine (its 4-channel lanes would need a vec-4 row quantizer); the SMEM
            # engine runs instead (dispatch rows that pick "registers" still launch).
            self.fused_conv_engine = "smem_staged"
        self.ring_slots, self.write_diagnostic_fp32_u = ring_slots, write_diagnostic_fp32_u
        # T: the GDP stages' layouts of the replay GDP at the same T (the compact panel at T <= 4).
        self.tokens = tokens
        self.compact_panel = tokens <= 4
        self.stochastic_rounding = bool(stochastic_rounding)
        # resident_slots: the device's resident CTA slots (the launch_dependents last-wave test; the batch plan's CLC and
        # PDL wave choices were made from it on the host).
        self.resident_slots = resident_slots
        # float8_e4m3fn: the path order's plan fields (FP8_BATCH_PLAN_FIELDS, fused_fp8_path_plan) are in the batch
        # plan; B stays a run-time value as on the 16-bit builds.
        self.path_order = self.path_packed = self.kq_taps_smem = False
        if state_dtype == "float8_e4m3fn":
            self._fp8_item_order(tokens)
            # The phase forms ("switch" / "split") need the flush-first item order. With no caller table and the
            # in-kernel path order off (above its request cap, e.g. PATH_ORDER_MAX_BATCH_T[1] = 1,254), the items
            # mix the flush and non-flush bodies and the form loses: T1 H80 B1280 / B1536 split +7.2 / +7.1 % post vs
            # the one item loop (B1024, order on: split -1.3 %). The form is then off.
            if self.fp8_phase in ("switch", "split") and not self.path_order and work_table is None:
                self.fp8_phase = None
        # The packed column inverse (GdpStages.inverse_packed_f32x2) at T8 only (faster on B200 at T8, slower at T4).
        # float8_e4m3fn: at every T, as the FP8 separate GDP (gdp.py): same values (FMUL2 / FFMA2 lanes round as the
        # scalar ops), 18 fewer W0 instructions per item on the inverse_ready chain at T4.
        self.inverse_packed_f32x2 = tokens == 8 or self.state_fp8
        self.inverse_branchless_select = self.fused_inverse_branchless_select and self.column_inverse
        # The replay GDP's unified old-K / U staging below T8 (gdp.py; compiled when CTAs share an SM).
        self.unified_staging = (tokens < 8 if self.fused_unified_history_staging is None
                                else self.fused_unified_history_staging)
        # (FP8_T1_TABLE_WARP): at T1 with the two-warp K / Q conv (KQ_T1_TWO_WARPS: warps 2 / 3) math warp
        # FP8_T1_TABLE_WARP (5), otherwise idle until gram_done, loads the gate inputs and builds the gate tables while
        # the conv runs (fused_gate_tables_on_math_warp' form on that warp); W0 forms only beta and goes straight to its history loads
        # and the Gram. The flush old-K expansion skips that warp (fp8_kexp_skip_w2's 96-thread form).
        if (self.state_fp8 and self.FP8_T1_TABLE_WARP and tokens == 1 and self.KQ_T1_TWO_WARPS
                and self.fused_conv_engine == "smem_staged"):
            self.fused_gate_tables_on_math_warp = True
            self.table_warp = self.FP8_T1_TABLE_WARP
        if self.state_fp8 and self.fused_conv_engine == "smem_staged" and (
                tokens in self.FP8_W1_TABLES_T
                or (tokens in self.FP8_W1_TABLES_UNROLLED_V_T and self._v_loop_unroll() != 1)):
            # W1 (the V conv / tcgen05 warp) loads the gate inputs and builds the gate tables at its item's
            # start, after issuing its V taps and old-U staging and before its V conv; W0 forms only beta.
            self.fused_gate_tables_on_math_warp = True
            self.table_warp = 1
        self.w0_builds_gate_tables = not self.fused_gate_tables_on_math_warp
        # fused_fp8_gate_in_ahead: only with the T1 math-warp table (FP8_T1_TABLE_WARP).
        self.gate_in_ahead = bool(self.state_fp8 and self.fused_fp8_gate_in_ahead and self.raw_gates
                                  and self.fused_gate_tables_on_math_warp and tokens == 1
                                  and self.table_warp == self.FP8_T1_TABLE_WARP)
        if self.state_fp8 and tokens in self.FP8_HIST_GRAM_WARP_T:
            self.hist_gram_warp = self.FP8_HIST_GRAM_WARP_T[tokens]
        # S4 default (None): T4 only (+1.3..1.5 % at T2 B192..384, -0.9 % at T4 B256; T3 untimed);
        # True / False force it on / off at any T (with W0's gate tables).
        if self.state_fp8 and tokens == 4 and self.FP8_T4_QCUT_OFF:
            # (Only with FP8_T4_QCUT_OFF = True; False keeps the cuts on at fused T4.)
            # the qcut cuts (D non-flush HMUL2, B1 scale row, B2 / C address forms; A does not apply on the
            # compact panel) stay off in the fused kernel at T4: post tie at B64 / B128 and +0.69 % at B512 with them
            # (probe 2: off == the T2 fused cells keep them, -0.87 % at B128). T3 untimed (cuts on).
            self.FP8_D_HMUL2 = False
            self.FP8_SCALE_NEW_ROW = False
            self.FP8_SS_ADDR_LOP3 = False
            self.FP8_KEXP_ADDR = False
        self.fp8_w2_self_tail = self.state_fp8 and self.w0_builds_gate_tables and (
            tokens == 4 if self.fused_fp8_w2_self_tail is None else bool(self.fused_fp8_w2_self_tail))
        if self.table_warp != 2 and self.FP8_T1_W2_SELF_TAIL:
            # warp 2 builds no table (the table warp is 4 / 5 at T1, W1 at T2), so it runs its own
            # post-retire U tail (no park, no W2_HELPER pass): the same bytes (GdpStages.fp8_w2_self_tail).
            self.fp8_w2_self_tail = self.state_fp8
        self.k_after_inverse = bool(self.fused_k_ring_store_after_inverse)
        self.v_full_window_loop = self.state_fp8 and self.V_FULL_WINDOW_LOOP and not self.fused_v_conv_unmasked_store
        self.fp8_solve_one_copy = self.state_fp8 and self.FP8_SOLVE_ONE_COPY and not self.fused_v_conv_unmasked_store
        if self.state_fp8 and self.fused_v_conv_unmasked_store and not self.FP8_SUMQ2_IN_LOOP_MASKLESS:
            self.FP8_SUMQ2_IN_LOOP = False      # n6 (instance value; GdpStages._fp8_sumq2_in_loop reads it)
        # Per-launch overrides of the class constants (GdpStages.*_knob; instance attributes only when set): knobc's
        # float8_e4m3fn-only ones, then the any-dtype instruction-cut knobs.
        for knob, attr, fp8_only in (("fused_fp8_sumq2_in_loop", "fp8_sumq2_in_loop_knob", True),
                                     ("fused_fp8_norm_uaddr", "fp8_norm_uaddr_knob", True),
                                     ("fused_solve_v_lane", "solve_v_lane_knob", False),
                                     ("fused_stage_row_limit", "stage_row_limit_knob", False),
                                     ("fused_gwait_literal", "gwait_literal_knob", False),
                                     ("fused_cursor_word", "cursor_word_knob", False)):
            value = getattr(self, knob)
            assert value is None or isinstance(value, bool), (knob, value)
            if value is not None and (self.state_fp8 or not fp8_only):
                setattr(self, attr, value)
        self.v_lane_addresses = self.state_fp8 and self.V_LANE_ADDRESSES
        self.v_raw_plain = self.state_fp8 and (self.V_RAW_PLAIN if self.fused_fp8_v_raw_plain is None
                                                else bool(self.fused_fp8_v_raw_plain))
        self.x_raw_plain = self.state_fp8 and (tokens in self.X_RAW_PLAIN_T if self.fused_fp8_x_raw_plain is None
                                                else bool(self.fused_fp8_x_raw_plain))
        self.kq_two_warps = self.state_fp8 and self.KQ_T1_TWO_WARPS and tokens == 1
        self.u_pad_literal = bool(self.fused_u_pad_constant_copy)
        # The live-range forms. The 16-bit math item's flush-count parity is always re-derived at its two waits
        # (GdpStages.flush_parity_at_wait; a tie or better nearly everywhere on B200 with DSL 4.8); float8_e4m3fn's
        # math items take flush_phase.
        self.k_ring_addr_per_store = bool(self.fused_k_ring_addr_per_store)
        self.flush_parity_at_wait = not self.state_fp8
        self.v_addr_form = self.fused_v_addr
        self.v_weights_wait_late = bool(self.fused_v_weights_wait_late)
        self.kq_conv_tap_major = int(self.fused_kq_conv_tap_major)
        self.math_single_item = bool(self.fused_math_single_item)
        self.mask_conv_rows = bool(self.fused_conv_row_mask) and (conv_rows & (conv_rows - 1)) == 0
        # base < R_c and hist_len <= 16: replay_pos fits Int32 and its unsigned reduction below is exact.
        self.defer_conv_wrap = (bool(self.fused_conv_defer_wrap) and not self.mask_conv_rows
                                and self.banked and conv_rows <= 1 << 30)
        self.heads, self.x_pitch, self.conv_rows = heads, x_pitch, conv_rows
        # Pool slot strides (elements; host.slot_stride, None = dense; compile-time): the conv-state line in bytes
        # (dense: R_c * 704 H * 2) and the K ring slot for the hand-written K-ring
        # addresses (the TMA / crd2idx accesses take the tensors' layouts).
        self.conv_line_bytes = 2 * (conv_rows * C_HEAD * heads if conv_line_stride is None else conv_line_stride)
        self.k_slot_stride = k_slot_stride
        self.pdl = pdl
        self.w0_pdl_wait = pdl
        self.min_blocks = min_blocks
        # zero_inactive_out: +0 into the out rows of tokens >= valid_len and of padding items (as the replay GDP).
        self.zero_inactive_out = bool(zero_inactive_out)

    def _fp8_item_order(self, tokens):
        """float8_e4m3fn (called from __init__): the CLC path order from the batch plan (fused_fp8_path_plan: on / off,
        the packed table, the table's request capacity and the build form) and the SMEM K / Q taps (kq_taps_smem)
        within the 4-CTA SMEM ceiling."""
        plan = self.batch_plan
        self.path_order = bool(plan["path_order"])
        self.path_packed = bool(plan["path_packed"])
        # the table's capacity in requests (a compile-time bound >= B; path_table_capacity) and the build form
        self.path_cap = int(plan["path_cap"])
        self.path_build = plan["path_build"]
        assert not self.path_order or (self.path_cap % 32 == 0 and self.path_build in PATH_BUILDS), plan
        order_bytes = 0
        if self.path_order:
            order_bytes = self._path_table_bytes()
        self.kq_taps_smem = bool(tokens in self.KQ_TAPS_SMEM_T and self.fused_conv_engine == "smem_staged"
                                 and self.FP8_FUSED_PLAN_END + 128 + self.KQ_TAPS_BYTES + order_bytes
                                 <= SMEM_CTA4_CEILING)

    def _path_table_bytes(self):
        """The path-order table's SMEM bytes at its capacity path_cap (16-B aligned parts: int16 entries, or the packed
        low bytes and high-nibble words)."""
        n = self.path_cap
        return (-(-n // 16) * 16 + -(-(4 * -(-n // 8)) // 16) * 16) if self.path_packed else -(-2 * n // 16) * 16

    @cute.jit
    def __call__(self, x, conv_weight, conv_state, conv_state_indices, bank_words, gate_logits, gate_params, state,
                 state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len, ring_start, valid_len, seed,
                 scale: Float32, flush_min: Int32, stream, norm_z=None, norm_w=None):

        self._launch(x, conv_weight, conv_state, conv_state_indices, bank_words, gate_logits, gate_params, state,
                     state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len, ring_start, valid_len, seed,
                     scale, flush_min, stream, norm_z, norm_w)

    @cute.jit
    def _launch(self, x, conv_weight, conv_state, conv_state_indices, bank_words, gate_logits, gate_params, state,
                state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len, ring_start, valid_len, seed,
                scale: Float32, flush_min: Int32, stream, norm_z=None, norm_w=None, state_scale=None, k_scale=None,
                u_scale=None, work_table=None):
        """__call__'s body. FP8 builds also take the row scales and the work table (their compiled entry point is
        Fp8FusedEntry, whose __call__ has those trailing parameters; the 16-bit entry point keeps __call__'s)."""
        # float8_e4m3fn (gdp.py's FP8 atoms): state / k_ring / u_ring are the codes' uint8 views; the code tile and its
        # scale row load by TMA, the code tile stores as one 64 x 64 FP16 box (SS bytes 0..8191).
        tma_scale_load = None
        if cutlass.const_expr(self.state_fp8):
            tma_state_load = self._state_tma_fp8(state)
            tma_state_store = self._state_tma(cute.recast_tensor(state, Float16), cpasync.CopyBulkTensorTileS2GOp())
            tma_scale_load = self._state_scale_tma(state_scale)
        else:
            tma_state_load = self._state_tma(state, cpasync.CopyBulkTensorTileG2SOp())
            tma_state_store = self._state_tma(state, cpasync.CopyBulkTensorTileS2GOp())
        tiled_mma_r, tiled_mma_h, tiled_mma_fold, tiled_mma_hist_gram, tiled_mma_new_gram = \
            self._make_tiled_mmas()
        tma_raw_k, tma_raw_q, tma_raw_v, tma_weights, tma_k_store = self._conv_tmas(x, conv_weight, k_ring)
        grid = out.shape[0] * self.heads
        if cutlass.const_expr(self.state_fp8):
            # B is the grid's (run-time); the batch tensors are traced with a static extent (FP8_STATIC_BATCH).
            (conv_state_indices, bank_words, state_indices, out, diagnostic_u, hist_len, ring_start,
             valid_len) = [self._fp8_static_extent(t, FP8_STATIC_BATCH) for t in (
                 conv_state_indices, bank_words, state_indices, out, diagnostic_u, hist_len, ring_start, valid_len)]
            gate_logits = self._fp8_static_extent(gate_logits, FP8_STATIC_BATCH * self.tokens)
            norm_z = self._fp8_static_extent(norm_z, FP8_STATIC_BATCH * self.tokens)
        self.kernel(x, conv_weight, conv_state, conv_state_indices, bank_words, gate_logits, gate_params,
                    state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len, ring_start,
                               valid_len, seed, scale, flush_min, tma_state_load, tma_state_store, tma_raw_k,
                               tma_raw_q, tma_raw_v, tma_weights, tma_k_store, tiled_mma_r, tiled_mma_h,
                    tiled_mma_fold, tiled_mma_hist_gram, tiled_mma_new_gram, norm_z, norm_w,
                    state_scale, tma_scale_load, k_scale, u_scale, work_table).launch(
            grid=(grid, 1, 1), block=(192, 1, 1), min_blocks_per_mp=self.min_blocks,
            stream=stream, use_pdl=self.pdl, **(self._fp8_launch_smem() if self.state_fp8 else dict(smem=None)))

    # ------------------------------------------------------------------------------------------------- conv ring rows
    @property
    def qk_bytes(self):
        """Bytes per stored K / Q element: 2 (FP16), 1 (float8_e4m3fn: E4M3 codes)."""
        return 1 if self.state_fp8 else 2

    def _k_ring_head_addr(self, ctx, slot, head_idx):
        """Byte address of K ring [slot, head_idx, 0, 0, 0] (Int64): dense (slot H + head) R 384 b, else slot * the slot
        stride b + head R 384 b (b = qk_bytes)."""
        R = self.ring_slots
        b = self.qk_bytes
        if self.k_slot_stride is None:
            return ctx["k_ring"].iterator.toint() + (Int64(slot) * self.heads + head_idx) * (R * 384 * b)
        return ctx["k_ring"].iterator.toint() + Int64(slot) * Int64(b * self.k_slot_stride) \
            + Int64(head_idx) * (R * 384 * b)

    def _k_ring_store_addr(self, k_ring_addr, ring_slot):
        """Byte address of this lane's 16 B in K ring [slot, head_idx, ring_slot]. k_ring_addr_per_store: formed here
        from opaque() row / offset terms, so NVVM 13.4 (DSL 4.8) can neither hoist one 64-bit address out of the
        unrolled token steps and keep it live through all of them, nor hoist its parts (base + lane offset, the
        widened head index)."""
        if cutlass.const_expr(self.k_ring_addr_per_store):
            R = self.ring_slots
            base, slot, head_idx, lane_offset = k_ring_addr
            row_bytes = 384 * self.qk_bytes
            if self.k_slot_stride is None:
                head_addr = base + Int64(opaque(slot) * self.heads + head_idx) * (R * row_bytes)
            else:
                head_addr = base + Int64(opaque(slot)) * Int64(self.qk_bytes * self.k_slot_stride) \
                    + Int64(head_idx) * (R * row_bytes)
            return head_addr + Int64(opaque(lane_offset + ring_slot * row_bytes))
        return k_ring_addr + Int64(ring_slot) * (384 * self.qk_bytes)

    # float8_e4m3fn: the conv ring row's wrap as one unsigned min, min_u32(row, row - R_c) (row - R_c
    # wraps to >= 2^32 - R_c below R_c), one VIADDMNMX.U32 instead of ISETP + IADD + SEL, at these T. Empty = off.
    # Same values. B200 H80 norm on, fused no-table, post (placed, write flush): T3 B64 -0.31 %
    # (B512 tie), T4 B512 -0.23 %, T5 B64 / B512 -0.41 / -0.62 %, T6 B64 / B512 -0.64 / -1.33 %, T7 B64 / B512
    # -0.63 / -0.39 %. Not T2 (B512 +0.20 % worse, B64 tie), T8 (B512 +0.08 % worse, B64 tie); T1 untimed.
    RING_ROW_UMIN_T = (3, 4, 5, 6, 7)

    def _conv_ring_row(self, row0, offset):
        """Row (row0 + offset) mod R_c for a sum in [0, 2 R_c)."""
        row = row0 + offset
        if self.mask_conv_rows:
            return row & (self.conv_rows - 1)
        if cutlass.const_expr(self.state_fp8 and self.tokens in self.RING_ROW_UMIN_T):
            return Int32(cutlass.min(Uint32(row), Uint32(row) - Uint32(self.conv_rows)))
        return sel(row >= self.conv_rows, row - self.conv_rows, row, Int32)

    def _conv_row0(self, replay_pos):
        """The x_0 origin from replay_pos = ring_start + hist_len (R_c is a compile-time constant). Deferred wrapping
        keeps replay_pos mod R_c + CONV_POS_OFFSET until address formation; other paths return it modulo R_c."""
        if self.mask_conv_rows:
            row = replay_pos & (self.conv_rows - 1)
            return (row + CONV_POS_OFFSET) & (self.conv_rows - 1)
        if self.defer_conv_wrap:
            # Unwrapped: the last row formed from it is <= R_c - 1 + 3 + T - 1 < 2 R_c since R_c >= T + 2.
            return Int32(Uint32(replay_pos) % Uint32(self.conv_rows)) + CONV_POS_OFFSET
        if cutlass.const_expr(self.state_fp8):
            # replay_pos = ring_start + P >= 0; the mask lets the remainder be the unsigned mul-hi form
            # (the signed one costs ~7 more W0 instructions per item; same value).
            replay_pos = replay_pos & Int32(0x7FFFFFFF)
        row = replay_pos - (replay_pos // self.conv_rows) * self.conv_rows
        if CONV_POS_OFFSET:
            row = row + CONV_POS_OFFSET
            row = sel(row >= self.conv_rows, row - self.conv_rows, row, Int32)
        return row

    def _conv_mailbox_word(self, conv_pos):
        """Mailbox word 7 (GdpStages._conv_mailbox_word): conv_pos = base + hist_len; float8_e4m3fn: the x_0 conv-state
        row `_conv_row0(conv_pos)`, formed once per item by W0 (its next-item claim) instead of by each conv warp
       . The conv readers (`_conv_row0_of`) take it as is."""
        return self._conv_row0(conv_pos) if self.state_fp8 else conv_pos

    def _wt_conv_word(self, row0):
        """Mailbox word 7 from a caller record's WT_ROW0 (GdpStages._wt_conv_word): the record holds the x_0 row
        wrapped into [0, R_c) (work_table.py; the separate conv's form); deferred wrapping (`_conv_row0`) keeps it in
        [CONV_POS_OFFSET, R_c + CONV_POS_OFFSET), so the readers form the tap rows as row0 - 3 + i without a wrap: a
        wrapped row < 3 moves up by R_c (taken as is, its tap rows would be -3..-1: the previous conv-state line).
        Other forms take the wrapped row as is."""
        if self.defer_conv_wrap:
            return sel(row0 < CONV_POS_OFFSET, row0 + self.conv_rows, row0, Int32)
        return row0

    def _conv_row0_of(self, word):
        """The x_0 conv-state row from mailbox word 7 (`_conv_mailbox_word`)."""
        return word if self.state_fp8 else self._conv_row0(word)

    def _conv_tap_rows(self, row0):
        """The three tap rows (row0 - 3 + i) mod R_c, i < 3, from row0 = the row of x_0 (`_conv_row0`)."""
        if self.defer_conv_wrap:
            first = row0 - CONV_POS_OFFSET
            return [first, self._conv_ring_row(first, 1), self._conv_ring_row(first, 2)]
        return [self._conv_ring_row(row0, self.conv_rows - (WIDTH - 1) + i) for i in range(WIDTH - 1)]

    # ------------------------------------------------------------------------------------------------- conv engines
    @cute.jit
    def _conv_loads(self, weights_base, x_item_addr, x_row_bytes, state_line_addr, state_row_bytes, tap_rows, channel,
                    words_per_lane: cutlass.Constexpr):
        """One channel group's conv inputs: 2 words_per_lane channels x 4 taps of weights (words_per_lane 128-bit
        global loads), the T x rows and the 3 conv-state tap rows (words_per_lane words each)."""
        weights = gload(weights_base + Int64(channel) * 8, 4)
        if cutlass.const_expr(words_per_lane == 2):
            weights = weights + gload(weights_base + Int64(channel) * 8 + 16, 4)
        xs = []
        for t in cutlass.range_constexpr(self.tokens):
            xs.append(gload(x_item_addr + t * x_row_bytes + Int64(channel) * 2, words_per_lane))
        taps = []
        for i in cutlass.range_constexpr(WIDTH - 1):
            taps.append(gload(state_line_addr + Int64(tap_rows[i]) * state_row_bytes + Int64(channel) * 2,
                              words_per_lane))
        return weights, xs, taps

    @cute.jit
    def _conv_state_store(self, state_line_addr, state_row_bytes, channel, xs, valid_len, pred, conv_row0):
        """Conv-state rows (conv_row0 + t) mod R_c <- x_t, t < valid_len (conv_row0 = the row of x_0, `_conv_row0`).
        The thread read its taps into registers before (read-before-write: at R_c = T + 2, x_(T-1)'s row is tap 0's)."""
        if (valid_len > 0) & pred:
            for t in cutlass.range_constexpr(self.tokens):
                if t < valid_len:
                    gstore(state_line_addr + Int64(self._conv_ring_row(conv_row0, t)) * state_row_bytes
                           + Int64(channel) * 2, xs[t])

    @cute.jit
    def _conv_one_pass(self, ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, conv_line, replay_pos, tid,
                       flush):
        """Math warps 2..5, fused_conv_engine="registers": the item's conv in one pass. Math warp w = warp_idx - 2 owns
        one 128-channel norm row (w 0 = Q, 1..3 = K u0..u2; lane l: channels 4l..4l+3) and 48 V channels (lanes 0..23:
        channels 48 w + 2l, +1; lanes 24..31 recompute lanes 0..7's, unstored). Writes the SX rows (K 3t + u, Q
        query_row + t; FP16; zero for t >= valid_len), the V home rows 3t + u (FP16; zero for t >= valid_len), the K
        ring (t < valid_len) and the conv state (only when valid_len > 0). The SX rows are published by
        `_math_item`'s fence.proxy.async right after; this function has no fence of its own."""
        H = self.heads
        channels = C_HEAD * H
        R = self.ring_slots
        math_tidx = tid - 64
        math_warp = math_tidx // 32
        lane = tid % 32
        is_q = math_warp == 0
        norm_channel = sel(is_q, q_run(head_idx, H) + 4 * lane, k_run(head_idx, math_warp - 1, H) + 4 * lane, Int32)
        v_lane = lane % 24
        v_channel_in_head = 48 * math_warp + 2 * v_lane
        v_channel = v_run(head_idx, v_channel_in_head // 64, H) + v_channel_in_head % 64
        # weights (L2-resident), x rows, conv-state taps
        weights_base = ctx["conv_weight"].iterator.toint()
        x_row_bytes = Int64(self.x_pitch * 2)
        x_item_addr = ctx["x"].iterator.toint() + Int64(batch_idx * self.tokens) * x_row_bytes
        state_row_bytes = Int64(channels * 2)
        state_line_addr = ctx["conv_state"].iterator.toint() + Int64(conv_line) * Int64(self.conv_line_bytes)
        v_store = lane < 24
        conv_row0 = self._conv_row0_of(replay_pos)
        tap_rows = self._conv_tap_rows(conv_row0)
        norm_weights, norm_x, norm_taps = self._conv_loads(weights_base, x_item_addr, x_row_bytes, state_line_addr,
                                                           state_row_bytes, tap_rows, norm_channel, 2)
        v_weights, v_x, v_taps = self._conv_loads(weights_base, x_item_addr, x_row_bytes, state_line_addr,
                                                  state_row_bytes, tap_rows, v_channel, 1)
        self._conv_state_store(state_line_addr, state_row_bytes, norm_channel, norm_x, valid_len, Boolean(True),
                               conv_row0)
        self._conv_state_store(state_line_addr, state_row_bytes, v_channel, v_x, valid_len, v_store, conv_row0)
        qk_scale = sel(is_q, ctx["scale"], Float32(1.0), Float32)
        if cutlass.const_expr(self.banked):
            window_slot0 = sel(flush, self._bank_flip(base), base + hist_len, Int32)
        else:
            window_slot0 = base + hist_len
            window_slot0 = sel(window_slot0 >= R, window_slot0 - R, window_slot0, Int32)
        sx_base = ctx["sX_rows"].iterator.toint()
        sx_layout = ctx["sX_rows_layout"]
        sv_addr = sel(flush, ctx["v_addr_flush"], ctx["v_addr_nonflush"], Int32)
        # On flush, V's 1 KB block 2 (rows 16..23) sits 6144 B past its contiguous position (SKT half 1), so V rows
        # >= 16 add v_hi below.
        v_hi = sel(flush, 6144, 0, Int32)
        v_layout = ctx["v_layout"]
        v_update = v_channel_in_head // 64
        v_dim = v_channel_in_head - 64 * v_update
        k_ring = ctx["k_ring"]
        zero_word = Uint32(0)
        norm_window = norm_taps + norm_x
        v_window = v_taps + v_x
        # Tokens in pairs (the last one alone at odd T).
        for t0 in cutlass.range_constexpr(0, self.tokens, 2):
            group = min(2, self.tokens - t0)
            ys = [silu_inplace(conv_taps(norm_weights, norm_window, t0 + tt, 4)
                               + conv_taps(v_weights, v_window, t0 + tt, 2), self.silu)
                  for tt in range(group)]
            sum_sq = butterfly_sums(sum_squares(ys, 4), (16, 8, 4, 2, 1))
            for tt in cutlass.range_constexpr(group):
                t = t0 + tt
                y = ys[tt]
                live = t < valid_len
                inv_norm = l2norm_scale(sum_sq[tt], qk_scale)
                o0, o1 = cute.arch.mul_packed_f32x2((y[0], y[1]), (inv_norm, inv_norm))
                o2, o3 = cute.arch.mul_packed_f32x2((y[2], y[3]), (inv_norm, inv_norm))
                w0 = sel(live, U.pack_f16x2(o0, o1), zero_word, Uint32)
                w1 = sel(live, U.pack_f16x2(o2, o3), zero_word, Uint32)
                # SX row: K u at 3t + u, Q at query_row + t; keys 4l..4l+3 (8 B inside one 16 B swizzle chunk).
                row = sel(is_q, self.query_row + t, 3 * t + math_warp - 1, Int32)
                sstore(sx_base + Int32(sx_layout((row, 4 * lane)) * 2), [w0, w1])
                if (math_warp > 0) & live:
                    ring_slot = window_slot0 + t
                    if cutlass.const_expr(not self.banked):
                        ring_slot = sel(ring_slot >= R, ring_slot - R, ring_slot, Int32)
                    k_slot = pool_slot(k_ring, slot)
                    gstore(k_slot.iterator.toint() + Int64(cute.crd2idx((head_idx, ring_slot, math_warp - 1, 4 * lane),
                                                                          k_slot.layout)) * 2, [w0, w1])
                if v_store:
                    vrow = 3 * t + v_update
                    v_word = sel(live, U.pack_f16x2(y[4], y[5]), zero_word, Uint32)
                    sstore(sv_addr + Int32(v_layout((vrow, v_dim)) * 2) + sel(vrow >= 16, v_hi, 0, Int32), [v_word])

    def _fp8_cursor_word_default(self):
        """GdpStages._cursor_word's float8_e4m3fn default (no fused_cursor_word knob): at FP8_CURSOR_WORD_T only, and
        not on fused_v_conv_unmasked_store T8 builds (fused T8 B >= 512 at H80: +0.91 % post)."""
        return bool(self.tokens in self.FP8_CURSOR_WORD_T and not (self.tokens == 8 and self.fused_v_conv_unmasked_store))

    # ------------------------------------------------------------------------------------------- SMEM-staged conv
    # Byte offsets in SX, SC, sPanel, the V home and sRawV carry the 128-B swizzle: 16-B chunk bits 4..6 ^= bits 7..9
    # (Sw<3,4,3> on bytes, the TMA's SWIZZLE_128B). SX, SC and sRawV are 1024-B aligned, so it is the address swizzle
    # the TMA writes; sPanel uses it on its own offsets (writer and reader alike).
    def _swizzle128(self, offset):
        return offset ^ (((offset >> 7) & 7) << 4)

    def _weight_lane_words(self, buf_addr, row_offset, lane_run):
        """One lane's 64-B conv-weight run, 16 words (4 128-bit shared loads), at byte row_offset + 64 lane_run of
        the Sw<3,4,3> buffer at buf_addr (row_offset a multiple of 128, so the run is half of one 128-B row). The
        swizzle permutes the run's four 16-B quads within it: quad pair sits at swizzle(row_offset + 64 lane_run) ^ 16
        pair."""
        words = []
        if self.fused_conv_weight_lane_offset:
            lane_offset = self._swizzle128(row_offset + 64 * lane_run)
            for pair in range(4):
                words += sload(buf_addr + (lane_offset ^ (16 * pair)), 4)
        else:
            for pair in range(4):
                words += sload(buf_addr + self._swizzle128(row_offset + 16 * (4 * lane_run + pair)), 4)
        return words

    def _kq_channel_base(self, head_idx, vector):
        """First conv channel of SX row vector `vector` (0 = Q, 1..3 = K update vector - 1) of head head_idx."""
        H = self.heads
        if isinstance(vector, int):
            return q_run(head_idx, H) if vector == 0 else k_run(head_idx, vector - 1, H)
        return sel(vector == 0, q_run(head_idx, H), k_run(head_idx, vector - 1, H), Int32)

    @cute.jit
    def _conv_tmas(self, x, conv_weight, k_ring):
        """TMA atoms: raw K (box T tokens x 3 updates x 64 keys) and raw Q (T x 64) of one item from x into
        SX (rows 3t + u, query_row + t; one box per key half), raw V (T tokens x 3 updates x 64 values) into sRawV, the
        K / Q conv weights of one SX row (128 channels x 4 taps) into SC, and the K-ring store of a full window (SX's K
        rows of one key half -> ring slots s .. s + T - 1)."""
        H, pitch, rows, T = self.heads, self.x_pitch, x.shape[0], self.tokens
        # raw K / V as (rows, u, h d): u's stride is H runs, so one (T, 3, 64) box still fetches a head's 3 update rows
        raw_k = cute.make_tensor(x.iterator + NU * DV * H, cute.make_layout((rows, NU, H * DK),
                                                                             stride=(pitch, H * DK, 1)))
        raw_q = cute.make_tensor(x.iterator + (NU * DV + NU * DK) * H, cute.make_layout((rows, DK * H),
                                                                                    stride=(pitch, 1)))
        sw128 = cute.make_swizzle(3, 4, 3)
        sw_x = self._raw_x_swizzle()
        tma_raw_k = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), raw_k,
            cute.make_composed_layout(sw_x, 0, cute.make_layout((T, NU, 64), stride=(NU * 64, 64, 1))),
            cta_tiler=(T, NU, 64))
        tma_raw_q = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), raw_q,
            cute.make_composed_layout(sw_x, 0, cute.make_layout((T, 64), stride=(64, 1))), cta_tiler=(T, 64))
        raw_v = cute.make_tensor(x.iterator, cute.make_layout((rows, NU, H * DV), stride=(pitch, H * DV, 1)))
        tma_raw_v = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), raw_v,
            cute.make_composed_layout(self._raw_v_swizzle(), 0, cute.make_layout((T, NU, DV), stride=(NU * DV, DV, 1))),
            cta_tiler=(T, NU, DV))
        # conv_weight [704 H, 4] as 64-element columns: one box = 8 columns = 128 channels x 4 taps.
        weights = cute.make_tensor(conv_weight.iterator, cute.make_layout((64, C_HEAD * H * WIDTH // 64),
                                                                          stride=(1, 64)))
        tma_weights = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), weights,
            cute.make_composed_layout(sw128, 0, cute.make_layout((64, 8), stride=(1, 64))), cta_tiler=(64, 8))
        if cutlass.const_expr(self.state_fp8):
            # float8_e4m3fn: the window's E4M3 code rows (SX8 rows 3t + u, 128 B each) -> the K ring, one box
            # (T, 3, 128 B) over k_ring's uint8 view (gdp.py _x_tma_fp8's k_window, as a store).
            tma_k_store = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), k_ring,
                cute.make_composed_layout(sw128, 0, cute.make_layout((1, 1, T, NU, 128),
                                                                     stride=(0, 0, NU * 128, 128, 1))),
                cta_tiler=(1, 1, T, NU, 128))
        else:
            tma_k_store = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(),
                cute.logical_divide(k_ring, (None, None, None, None, 64)),
                cute.make_composed_layout(sw128, 0, cute.make_layout((1, 1, T, NU, (64, 1)),
                                                                     stride=(0, 0, NU * 64, 64, (1, 1536)))),
                cta_tiler=(1, 1, T, NU, 64))
        return tma_raw_k, tma_raw_q, tma_raw_v, tma_weights, tma_k_store

    def _v_tma_flush_guard(self):
        """Trace time: the rows whose raw-V TMA after a live flush item needs an order of its own (float8_e4m3fn,
        smem_staged, math_flush_issue, raw-V TMA ahead of the retire). sRawV's last reader is W1's V conv
        (`_conv_v` / `_conv_v_32_lanes`), which W0's r_done[1] wait orders only where W1 issues R after it:
        non-flush items. On flush items math warp 2 issues R and commits r_done[1] (math_flush_issue), and W1's
        V conv can still be reading the last token's raw rows when the next item's raw-V TMA lands (the flush
        item's conv-state row of token T-1 and its U / out of token T-1 would be wrong, intermittently).
        FP8_V_FLUSH_ORDER / FP8_V_FLUSH_ORDER_T order it on these rows ("v_free" / "v_free_kq": W0 waits
        r_done[0], which W1 arrives on after that V conv). (fused_fp8_v_tma_after_retire: every raw-V TMA is
        after the retire already; nothing changes.)"""
        return bool(self.state_fp8 and self.fused_conv_engine == "smem_staged" and self.math_flush_issue
                    and not self.fused_fp8_v_tma_after_retire)

    def _v_flush_order(self):
        """Trace time: FP8_V_FLUSH_ORDER (FP8_V_FLUSH_ORDER_T at this T) on _v_tma_flush_guard rows, else None."""
        if not self._v_tma_flush_guard():
            return None
        return self.FP8_V_FLUSH_ORDER_T.get(self.tokens, self.FP8_V_FLUSH_ORDER)

    def _w0_gram_c_sync_flush(self):
        """GdpStages hook (_gram_c_retired): W0 syncs gram_c_free on flush items (FP8_V_FLUSH_ORDER "gram_c_sync")."""
        return self._v_flush_order() == "gram_c_sync"

    @cute.jit
    def _w1_v_flush_release(self, ctx, flush, lane):
        """GdpStages hook (W1, after its V conv): "v_free" / "v_free_kq": on flush items every lane arrives on r_done[0]
        (its sRawV reads done); "gram_c_sync" with FP8_V_FLUSH_FENCE: the proxy fence only (the release is W1's
        gram_c_free sync in _w1_rh_mfi)."""
        order = self._v_flush_order()
        if cutlass.const_expr(order in ("v_free", "v_free_kq", "gram_c_sync")):
            if flush:
                if cutlass.const_expr(self.FP8_V_FLUSH_FENCE):
                    cute.arch.fence_view_async_shared()
                if cutlass.const_expr(order in ("v_free", "v_free_kq")):
                    cute.arch.mbarrier_arrive(ctx["r_done"][0])

    @cute.jit
    def _issue_raw_x(self, ctx, batch_idx, head_idx, lane, part: cutlass.Constexpr = "all"):
        """W0: the item's raw BF16 K / Q rows into SX (x_full: lane 0's expect_tx 1024 T + 31 arrivals) and its raw V
        rows into sRawV (rows 3t + u, v_full: expect_tx 384 T + 31 arrivals) by TMA (fused_conv_engine "smem_staged"
        only). part: "all", "kq" (only the K / Q rows) or "v" (only the V rows; float8_e4m3fn fused_fp8_v_tma_after_retire /
        fused_fp8_kq_tma_after_retire)."""
        if cutlass.const_expr(self.fused_conv_engine != "smem_staged"):
            return
        if cutlass.const_expr(part in ("all", "kq")):
            self._issue_raw_kq(ctx, batch_idx, head_idx, lane)
        if cutlass.const_expr(part in ("all", "v")):
            self._issue_raw_v(ctx, batch_idx, head_idx, lane)

    @cute.jit
    def _issue_raw_kq(self, ctx, batch_idx, head_idx, lane):
        """_issue_raw_x's K / Q part."""
        T = self.tokens
        x_full = ctx["x_full"]
        if lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(x_full, 1024 * T)
        else:
            cute.arch.mbarrier_arrive(x_full)
        dst = cute.recast_ptr(ctx["sX"].iterator, dtype=BFloat16, swizzle_=self._raw_x_swizzle())
        tma_raw_k, tma_raw_q = ctx["tma_raw_k"], ctx["tma_raw_q"]
        for half in cutlass.range(2, unroll=1):
            k_box = cute.domain_offset((batch_idx * T, 0, head_idx * DK + half * 64), tma_raw_k.tma_tensor)
            q_box = cute.domain_offset((batch_idx * T, head_idx * DK + half * 64), tma_raw_q.tma_tensor)
            tma_copy(tma_raw_k.atom, cute.local_tile(k_box, (T, NU, 64), (0, 0, 0)),
                     cute.make_tensor(dst + half * 2048, tma_raw_k.smem_layout.outer), x_full)
            tma_copy(tma_raw_q.atom, cute.local_tile(q_box, (T, 64), (0, 0)),
                     cute.make_tensor(dst + half * 2048 + 64 * self.query_row, tma_raw_q.smem_layout.outer), x_full)

    @cute.jit
    def _issue_raw_v(self, ctx, batch_idx, head_idx, lane):
        """_issue_raw_x's V part."""
        T = self.tokens
        v_full = ctx["v_full"]
        if lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(v_full, NU * DV * T * 2)
        else:
            cute.arch.mbarrier_arrive(v_full)
        tma_raw_v = ctx["tma_raw_v"]
        v_box = cute.domain_offset((batch_idx * T, 0, head_idx * DV), tma_raw_v.tma_tensor)
        tma_copy(tma_raw_v.atom, cute.local_tile(v_box, (T, NU, DV), (0, 0, 0)),
                 cute.make_tensor(cute.recast_ptr(ctx["sRawV"].iterator, swizzle_=self._raw_v_swizzle()),
                                  tma_raw_v.smem_layout.outer), v_full)

    def _raw_x_swizzle(self):
        """SX's raw K / Q TMA swizzle: Sw<3,4,3> (SWIZZLE_128B), or the identity Sw<0,4,3> with x_raw_plain."""
        return cute.make_swizzle(0, 4, 3) if self.x_raw_plain else cute.make_swizzle(3, 4, 3)

    def _raw_x_row(self, lane_base, row, chunk):
        """SX byte address of raw row `row`'s 16-B chunk `chunk` (< 128) from a 1024-B aligned lane base (the key half's
        base): SW128 (`chunk ^ 16 (row & 7)`), or plain with x_raw_plain."""
        if self.x_raw_plain:
            return lane_base + row * 128 + chunk
        return lane_base + row * 128 + (chunk ^ ((row & 7) << 4))

    def _raw_v_swizzle(self):
        """sRawV's TMA swizzle: Sw<3,4,3> (SWIZZLE_128B), or the identity Sw<0,4,3> (SWIZZLE_NONE) with v_raw_plain."""
        return cute.make_swizzle(0, 4, 3) if self.v_raw_plain else cute.make_swizzle(3, 4, 3)

    def _raw_v_address(self, raw_addr, row, lane_byte):
        """Byte address of `lane_byte` (< 128) of sRawV row `row` (128-B rows; the TMA's swizzle, `_raw_v_swizzle`)."""
        if self.v_raw_plain:
            return raw_addr + row * 128 + lane_byte
        return raw_addr + row * 128 + (lane_byte ^ ((row & 7) << 4))

    @cute.jit
    def _w0_gate_loads(self, ctx, batch_idx, head_idx, slot, hist_len, base, lane, weights_after=None):
        """W0's gate-input loads for this item, returned as _w0_tables' gate_inputs: the gate inputs of (token, update)
        (t, u) at lane 3t + u < 24 (b logit, or beta) and of token t at lane t < 8 (a logit, or log_alpha).
        float8_e4m3fn fused_fp8_w0_gate_early: ahead of the retire (with the early U-row scales). weights_after =
        (cursor, first_item): the item loop's retire-ordered form, which also issues the item's conv weights
        (`_w0_issue_item`) after the logits."""
        gate_logits = ctx["gate_logits"]
        num_heads = ctx["num_heads"]
        gate_b = BFloat16(0.0)
        gate_a = BFloat16(0.0)
        if slot >= self.live_min:
            if lane < NU * self.tokens:
                if cutlass.const_expr(weights_after is None):
                    lane_token = self._lane_div3(lane)
                    gate_b = gate_logits[self._row("gate_logits", gate_logits, batch_idx * self.tokens + lane_token),
                                         (lane - 3 * lane_token) * num_heads + head_idx]
                else:
                    gate_b = gate_logits[self._row("gate_logits", gate_logits, batch_idx * self.tokens + lane // 3),
                                         (lane % 3) * num_heads + head_idx]
            if cutlass.const_expr(not self.fused_gate_tables_on_math_warp):
                if lane < self.tokens:
                    gate_a = gate_logits[self._row("gate_logits", gate_logits, batch_idx * self.tokens + lane),
                                         NU * num_heads + head_idx]
            if cutlass.const_expr(weights_after is not None):
                self._w0_issue_item(ctx, weights_after[0], weights_after[1], batch_idx, head_idx, lane, "weights")
        gate_inputs = (gate_b, gate_a)
        if cutlass.const_expr(self.fused_gate_params_with_logits and not self.fused_gate_tables_on_math_warp):
            a_log = Float32(0.0)
            dt_bias = Float32(0.0)
            history_value = Float32(0.0)
            if slot >= self.live_min:
                a_log = ctx["gate_params"][0, head_idx]
                dt_bias = ctx["gate_params"][1, head_idx]
                if lane < hist_len:
                    entry = base + lane
                    if cutlass.const_expr(not self.banked):
                        entry = sel(entry < self.ring_slots, entry, entry - self.ring_slots, Int32)
                    history_value = pool_get(ctx["g_ring"], slot, head_idx, entry)
            gate_inputs = (gate_b, gate_a, a_log, dt_bias, history_value)
            if cutlass.const_expr(weights_after is None
                                  and ((self._uscale_early() and self.work_table in REC_FORMS)
                                       or (self.state_fp8 and self.fused_fp8_u_scale_early_nt))):
                # _fp8_row_scales' U-row scale loads (same entries; the selects stay at the use).
                u_entry = base + sel(lane < hist_len, lane, 0, Int32)
                if cutlass.const_expr(not self.banked):
                    u_entry = sel(u_entry < self.ring_slots, u_entry, u_entry - self.ring_slots, Int32)
                u_slot = sel(slot >= self.live_min, slot, 0, Int32)
                gate_inputs = gate_inputs + tuple(pool_get(ctx["u_scale"], u_slot, head_idx, u_entry, update)
                                                  for update in range(3))
        return gate_inputs

    # fused_fp8_gate_in_ahead: sGateIn word offsets (history g at lane, U-row scales at 3 lane + u, the a-logit
    # word of token t (the aligned 4 B holding the BF16), A_log, dt_bias).
    GATE_IN_G = 0
    GATE_IN_U = 16
    GATE_IN_A = 64
    GATE_IN_PARAMS = 72
    GATE_IN_WORDS = 80

    @cute.jit
    def _gate_in_issue(self, ctx, item, slot, hist_len, base, lane):
        """fused_fp8_gate_in_ahead, W0 (32 lanes): the gate inputs of live item `item` (its mailbox words slot,
        hist_len, base) into sGateIn by 4-B cp.async, then every lane's cp.async noinc arrival on gate_in_full. The
        same entries _gate_inputs / _fp8_row_scales load (lanes < hist_len; the a logit of token lane < T as its
        aligned 4-B word)."""
        num_heads = ctx["num_heads"]
        item = item & Int32(0x0FFFFFFF)
        head_idx = item % num_heads
        batch_idx = item // num_heads
        dst = Int32(ctx["sGateIn"].iterator.toint())
        if lane < hist_len:
            entry = base + lane
            if cutlass.const_expr(not self.banked):
                entry = sel(entry < self.ring_slots, entry, entry - self.ring_slots, Int32)
            g_view = pool_slot(ctx["g_ring"], slot)
            cp_async4(dst + 4 * (self.GATE_IN_G + lane),
                      (g_view.iterator + cute.crd2idx((head_idx, entry), g_view.layout)).toint())
            u_view = pool_slot(ctx["u_scale"], slot)
            for update in cutlass.range_constexpr(3):
                cp_async4(dst + 4 * (self.GATE_IN_U + 3 * lane + update),
                          (u_view.iterator + cute.crd2idx((head_idx, entry, update), u_view.layout)).toint())
        if lane < self.tokens:
            gate_logits = ctx["gate_logits"]
            logit = gate_logits.iterator + cute.crd2idx(
                (self._row("gate_logits", gate_logits, batch_idx * self.tokens + lane), NU * num_heads + head_idx),
                gate_logits.layout)
            cp_async4(dst + 4 * (self.GATE_IN_A + lane), Int64(logit.toint()) & Int64(-4))
        if lane >= 30:
            params = ctx["gate_params"]
            cp_async4(dst + 4 * (self.GATE_IN_PARAMS + lane - 30),
                      (params.iterator + cute.crd2idx((lane - 30, head_idx), params.layout)).toint())
        cute.arch.cp_async_mbarrier_arrive_noinc(ctx["gate_in_full"])

    @cute.jit
    def _gate_in_read(self, ctx, batch_idx, head_idx, hist_len, valid_len, lane, phase):
        """fused_fp8_gate_in_ahead, the table warp: wait gate_in_full (this live item's phase) and read the gate
        inputs W0 staged: (log_alpha, history g value, the 3 history U-row scales), the values _gate_inputs /
        _fp8_row_scales would load (unselected U scales; _fp8_row_scales selects them)."""
        sGateIn = ctx["sGateIn"]
        gate_logits = ctx["gate_logits"]
        token = lane & Int32(7)
        logit = gate_logits.iterator + cute.crd2idx(
            (self._row("gate_logits", gate_logits, batch_idx * self.tokens + sel(lane < self.tokens, lane, 0, Int32)),
             NU * ctx["num_heads"] + head_idx), gate_logits.layout)
        shift = (Int32(logit.toint()) & Int32(2)) * 8
        cute.arch.mbarrier_wait(ctx["gate_in_full"], phase)
        entry_lane = lane & Int32(15)
        history_value = sel(lane < hist_len, sGateIn[self.GATE_IN_G + entry_lane], Float32(0.0), Float32)
        history_u = [sGateIn[self.GATE_IN_U + 3 * entry_lane + update] for update in range(3)]
        a_log = sGateIn[self.GATE_IN_PARAMS]
        dt_bias = sGateIn[self.GATE_IN_PARAMS + 1]
        words = cute.make_tensor(cute.recast_ptr(sGateIn.iterator, dtype=Uint32), cute.make_layout(self.GATE_IN_WORDS))
        gate_a = bf16x2_lo_f32(Uint32(words[self.GATE_IN_A + token]) >> Uint32(shift))
        log_alpha = Float32(0.0)
        if lane < valid_len:
            log_alpha = gate_log_alpha(gate_a, a_log, dt_bias, self.g_clamp, self.state_fp8,
                                       self._fp8_gate_log1p_dsl())
        return log_alpha, history_value, history_u

    @cute.jit
    def _w0_issue_item(self, ctx, cursor, first_item, batch_idx, head_idx, lane, part: cutlass.Constexpr):
        """W0's per-item TMA issue in its item loop: part "all" / "kq" / "v" (`_issue_raw_x`) or "weights"
        (`_issue_conv_weights`). With fused_first_item_early the CTA's first item's were issued in the prologue
        (cursor == first_item << 3: skipped)."""
        if cutlass.const_expr(self.fused_first_item_early):
            if cursor != first_item << 3:
                self._w0_issue_part(ctx, batch_idx, head_idx, lane, part)
        else:
            self._w0_issue_part(ctx, batch_idx, head_idx, lane, part)

    def _w0_issue_part(self, ctx, batch_idx, head_idx, lane, part):
        """`_w0_issue_item`'s issue."""
        if cutlass.const_expr(part == "weights"):
            self._issue_conv_weights(ctx, head_idx)
        else:
            self._issue_raw_x(ctx, batch_idx, head_idx, lane, part)

    def _uscale_early(self):
        """W0's early U-row-scale loads (FP8_W0_USCALE_EARLY_T, or the knob fused_fp8_u_scale_early)."""
        return bool(self.fused_fp8_u_scale_early) or self.tokens in self.FP8_W0_USCALE_EARLY_T

    @cute.jit
    def _issue_conv_weights(self, ctx, head_idx):
        """W0: the item's K / Q conv weights into SC by TMA, SX row vector v (0 = Q, 1..3 = K) at bytes 1024 v
        (weights_full: expect_tx 4096). SC is free until the history Gram's shared stores, which follow the conv.
        fused_conv_engine "smem_staged" only."""
        if cutlass.const_expr(self.fused_conv_engine != "smem_staged"):
            return
        weights_full = ctx["weights_full"]
        tma_weights = ctx["tma_weights"]
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(weights_full, 4096)
        dst = cute.recast_ptr(ctx["sHistGram"].iterator, dtype=BFloat16)
        for vector in cutlass.range_constexpr(4):
            window = cute.domain_offset((0, self._kq_channel_base(head_idx, vector) // 16), tma_weights.tma_tensor)
            tma_copy(tma_weights.atom, cute.local_tile(window, (64, 8), (0, 0)),
                     cute.make_tensor(dst + vector * 512, tma_weights.smem_layout.outer), weights_full)

    def _k_published(self, base, hist_len, valid_len):
        """Whether W0 publishes this window's K rows by TMA (`_store_new_k`): a full window under the SMEM conv. The
        math warps store every K row of a short window (t < valid_len) from registers, and, canonical only, the rows of
        a full window whose slot wraps past R - 1. A banked window never wraps."""
        if cutlass.const_expr(self.fused_conv_engine != "smem_staged"):
            return Boolean(False)
        return valid_len == self.tokens

    @cute.jit
    def _store_new_k(self, ctx, slot, head_idx, base, hist_len, opaque_zero):
        """W0 (GdpStages._w0_issue_gram), `_k_published` windows: the window's normalized K rows from SX to the K ring
        slots s + t, s = (base + P) mod R, by TMA, one store per key half in one bulk group (W0 waits its SX reads
        before the next raw-X TMA). Canonical only: the rows of slots s + t >= R are outside the tensor and not
        written; the math warps store them at s + t - R. A banked window (the bank's append slots) never wraps."""
        tma_k_store = ctx["tma_k_store"]
        # SX base rebuilt from the per-item opaque zero: the TMA sources are SMEM constants that ptxas would otherwise
        # hoist out of the item loop (uniform-register spills).
        if cutlass.const_expr(self.state_fp8):
            # float8_e4m3fn: one box of the window's code rows (SX8 bytes 0 .. 384 T - 1).
            x_base = cute.recast_ptr(cute.make_ptr(cutlass.Uint8, ctx["sX"].iterator.toint() + opaque_zero,
                                                   cute.AddressSpace.smem, assumed_align=1024),
                                     swizzle_=cute.make_swizzle(3, 4, 3))
            window = cute.domain_offset((0, 0, self._append_slot0(base, hist_len, ctx["flush_min"]), 0, 0),
                                        tma_k_store.tma_tensor)
            tma_copy(tma_k_store.atom, cute.make_tensor(x_base, tma_k_store.smem_layout.outer),
                     cute.local_tile(window[slot, head_idx, None, None, None], (self.tokens, NU, 128), (0, 0, 0)))
        else:
            x_base = cute.recast_ptr(cute.make_ptr(Float16, ctx["sX"].iterator.toint() + opaque_zero,
                                                   cute.AddressSpace.smem, assumed_align=1024),
                                     swizzle_=cute.make_swizzle(3, 4, 3))
            window = cute.domain_offset((0, 0, self._append_slot0(base, hist_len, ctx["flush_min"]), 0, (0, 0)),
                                        tma_k_store.tma_tensor)
            for half in cutlass.range_constexpr(2):
                tma_copy(tma_k_store.atom, cute.make_tensor(x_base + half * 2048, tma_k_store.smem_layout.outer),
                         cute.local_tile(window[slot, head_idx, None, None, (None, half)], (self.tokens, NU, 64),
                                         (0, 0, 0)))
        cute.arch.cp_async_bulk_commit_group()

    @cute.jit
    def _store_new_k_scales(self, ctx, slot, head_idx, base, hist_len, valid_len):
        """float8_e4m3fn, W0 after named barrier 1 (GdpStages._w0_issue_gram; with k_after_inverse after the inverse):
        the window's K-row scales, sXScale[3t + u] (the conv's; +0 is never stored: tokens t < valid_len only) ->
        k_scale[slot, h, (append slot + t) mod R, u], lane 3t + u (one STG per lane). Every valid token, whether its
        codes went by W0's TMA or the math warps' stores. W0 rather than the conv lane that has the scale: math-warp
        STGs in the item chain measured 2-3 % (r1)."""
        lane = cute.arch.lane_idx()
        token = self._lane_div3(lane)
        sXScale = ctx["sXScale"]
        k_scale = ctx["k_scale"]
        if (lane < NU * self.tokens) & (token < valid_len):
            ring_slot = self._ring_wrap(self._append_slot0(base, hist_len, ctx["flush_min"]) + token)
            if cutlass.const_expr(self._kq_pair_folded()):
                # the fixed K / Q grid row scale (the value the conv put in sXScale for every valid row; same bits).
                pool_set(k_scale, slot, (head_idx, ring_slot, lane - NU * token), Float32(KQ_GRID_SCALE))
            else:
                pool_set(k_scale, slot, (head_idx, ring_slot, lane - NU * token), sXScale[lane])

    @cute.jit
    def _fp8_scale_target_gates(self, ctx, tid):
        """float8_e4m3fn, math warps (GdpStages._math_item, after gate_tables_ready, before barrier 6): lane t < T of
        math warp w multiplies its conv row's scale (SX row vector w, token t; sXScale, written by this warp's segment-0
        lanes) into the gate table's live-masked target gate: sTargetGate[row] = fl(gate x s_x), the separate kernel's
        product (_gate_tables). Rows of tokens >= valid_len hold +0 x +0; dead rows (tokens >= T) are not touched."""
        vector = tid // 32 - 2      # (tid is 0..255: one shift)
        lane = tid % 32
        sXScale = ctx["sXScale"]
        sTargetGate = ctx["sTargetGate"]
        if cutlass.const_expr(self.kq_two_warps):
            # KQ_T1_TWO_WARPS: lanes 0 / 16 of warps 2 / 3 (vector 2 (w - 2) + lane // 16, token 0; their own sXScale
            # stores).
            vector = 2 * vector + lane // 16
            row = sel(vector == 0, self.query_row, vector - 1, Int32)
            if (tid < 128) & (lane % 16 == 0):
                sTargetGate[row] = sTargetGate[row] * sXScale[row]
        else:
            first_row = sel(vector == 0, self.query_row, vector - 1, Int32)
            row_step = sel(vector == 0, 1, NU, Int32)
            # The segment-0 lanes' sXScale STS (the conv's step stores) before the other lanes read them.
            cute.arch.sync_warp()
            if lane < self.tokens:
                row = first_row + row_step * lane
                sTargetGate[row] = sTargetGate[row] * sXScale[row]

    @cute.jit
    def _conv_kq(self, ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, tid, phase, conv_line, replay_pos,
                 lane_words=None):
        """Math warps: the K / Q conv in SX ("smem_staged"; W1 runs the V conv), or the whole K / Q / V conv in one
        register pass ("registers"; W1 runs no V conv). fused_conv_engine picks the engine. lane_words: FP8
        `_kq_lane_words` (KQ_LANE_HOIST_T) or None."""
        if cutlass.const_expr(self.fused_conv_engine == "registers"):
            self._conv_one_pass(ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, conv_line, replay_pos, tid,
                                hist_len >= ctx["flush_min"])
        else:
            self._conv_kq_smem(ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, tid, phase, conv_line,
                               replay_pos, lane_words)

    @cute.jit
    def _conv_kq_smem(self, ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, tid, phase, conv_line,
                      replay_pos, lane_words=None):
        """Math warps (GdpStages._math_item): the K / Q conv in place in SX. Math warp w = warp_idx - 2
        owns SX row vector w (0 = Q rows query_row + t, 1..3 = K rows 3t + w - 1); lane l: channels 8 (l % 16) .. + 7
        of that row vector, tokens t = 2 i + l // 16, i < ceil(T / 2) (odd T: t = T is computed, not stored). The old
        taps are read from the conv state; the raw rows (W0's TMA, x_full) are overwritten in place by the FP16 outputs
        (+0 for t >= valid_len). Writes the conv-state rows of its channels (t < valid_len) and the K ring slots
        (base + P + t) mod R, t < valid_len, that W0 does not publish (`_k_published`). With
        fused_kq_conv_unmasked_full_window, a full window (valid_len == T) runs the token loop without the valid_len
        masks."""
        if cutlass.const_expr(self.kq_two_warps):
            # KQ_T1_TWO_WARPS: warps 2 / 3 only (warp-uniform), vector 2 (w - 2) + lane // 16, token 0.
            if tid < 128:
                self._conv_kq_smem_body(ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, tid, phase,
                                        conv_line, replay_pos)
        else:
            self._conv_kq_smem_body(ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, tid, phase, conv_line,
                                    replay_pos, lane_words)

    def _kq_lane_hoist(self):
        """the K / Q conv takes its lane-constant addresses from `_kq_lane_words` (KQ_LANE_HOIST_T)."""
        return (self.state_fp8 and self.fused_conv_engine == "smem_staged" and not self.kq_two_warps
                and self.tokens in self.KQ_LANE_HOIST_T and not self.fused_kq_conv_unroll)

    @cute.jit
    def _kq_lane_words(self, ctx, tid):
        """math warps' prologue (once per CTA): this lane's K / Q conv SMEM offsets, two 16-bit offsets
        per Int32 (low | high << 16; every offset < 8192, so no sign bit). SX offsets (from SX's 1024-B aligned base,
        the 128-B swizzle applied: `_swizzle_row_address` of the offset is the swizzle of base + offset): word 0 = tap
        3's raw row (token = parity) | token 0's raw row; word 1 = the code row of token parity | the weight run's
        swizzled offset in SC (`_weight_lane_words`' lane_offset: SC is 1024-B aligned too); T4 (the step pair): word 2
        = the next taps' raw rows (tokens parity + 1, parity + 2) and word 3 = the code row of token parity + 2. The
        same addresses `_conv_kq_smem_body` and the token loop form per item from the opaque tid."""
        vector = tid // 32 - 2
        lane = tid % 32
        segment = lane % 16
        parity = lane // 16
        first_row = sel(vector == 0, self.query_row, vector - 1, Int32)
        row_step = sel(vector == 0, 1, NU, Int32)
        load_off = (segment // 8) * 4096 + 16 * (segment % 8)
        code_off = 8 * segment

        def raw_row(token):
            if cutlass.const_expr(self.x_raw_plain):
                return load_off + (first_row + row_step * token) * 128
            return self._swizzle_row_address(load_off + (first_row + row_step * token) * 128)

        def code_row(token):
            return self._swizzle_row_address(code_off + (first_row + row_step * token) * 128)

        weight_off = self._swizzle128(1024 * vector + 64 * segment)
        words = [raw_row(parity) | (raw_row(Int32(0)) << 16), code_row(parity) | (weight_off << 16)]
        if cutlass.const_expr(self.tokens == 4):
            words += [raw_row(parity + 1) | (raw_row(parity + 2) << 16), code_row(parity + 2)]
        return words

    def _kq_lane_unpack(self, ctx, lane_words):
        """`_kq_lane_words` as absolute SMEM addresses (dict: tap3, tok0, code_a, weight_off (offset
        in SC); T4: next0, next1, code_b)."""
        sx = Int32(ctx["sX"].iterator.toint())
        addr = dict(tap3=sx + (lane_words[0] & 0xFFFF), tok0=sx + (lane_words[0] >> 16),
                    code_a=sx + (lane_words[1] & 0xFFFF), weight_off=lane_words[1] >> 16)
        if cutlass.const_expr(self.tokens == 4):
            addr.update(next0=sx + (lane_words[2] & 0xFFFF), next1=sx + (lane_words[2] >> 16),
                        code_b=sx + lane_words[3])
        return addr

    @cute.jit
    def _conv_kq_smem_body(self, ctx, batch_idx, head_idx, slot, base, hist_len, valid_len, tid, phase, conv_line,
                           replay_pos, lane_words=None):
        """`_conv_kq_smem`'s work on one math warp. lane_words: `_kq_lane_words`, or None."""
        lane_addr = None
        if cutlass.const_expr(lane_words is not None):
            lane_addr = self._kq_lane_unpack(ctx, lane_words)
        H, R = self.heads, self.ring_slots
        if cutlass.const_expr(self.kq_two_warps):
            vector = 2 * (tid // 32 - 2) + (tid % 32) // 16
        elif cutlass.const_expr(self.state_fp8):
            # tid is 0..255 (_item_header's mask), so tid // 32 is one shift ((tid - 64) // 32 is a signed
            # floor division).
            vector = tid // 32 - 2
        else:
            vector = (tid - 64) // 32
        lane = tid % 32
        segment = lane % 16
        parity = lane // 16
        if cutlass.const_expr(self.kq_two_warps):
            parity = Int32(0)
        channel = self._kq_channel_base(head_idx, vector) + 8 * segment
        state_row_bytes = C_HEAD * H * 2
        state_addr = ctx["conv_state"].iterator.toint() + Int64(conv_line) * self.conv_line_bytes \
            + Int64(channel * 2)
        conv_row0 = self._conv_row0_of(replay_pos)
        tap_rows = self._conv_tap_rows(conv_row0)
        # SX byte address of (row, this lane's 16 B): key half segment // 8 at 4096 B, 128 B rows.
        sx_lane = Int32(ctx["sX"].iterator.toint()) + (segment // 8) * 4096
        chunk = 16 * (segment % 8)
        first_row = sel(vector == 0, self.query_row, vector - 1, Int32)
        row_step = sel(vector == 0, 1, NU, Int32)
        # The register window: rows 0..3 = this lane's first token's taps (positions t - 3 .. t, t = parity). The old
        # taps come straight from the conv state (before the x_full wait: they are not W0's).
        window = cute.make_rmem_tensor((4, 4), Uint32)
        old_rows = [sel(parity == 0, tap_rows[0], tap_rows[1], Int32),
                    sel(parity == 0, tap_rows[1], tap_rows[2], Int32), tap_rows[2]]
        if cutlass.const_expr(self.kq_taps_smem):
            # C4: W0 staged them (taps_full); tap i of parity p is sTaps row i + p (rows 0..2 = tap rows 0..2).
            cute.arch.mbarrier_wait(ctx["taps_full"], phase)
            taps_lane = Int32(ctx["sTaps"].iterator.toint()) + 256 * vector + 16 * segment
            old = [sload(taps_lane + 1024 * sel(parity == 0, 0, 1, Int32), 4),
                   sload(taps_lane + 1024 * sel(parity == 0, 1, 2, Int32), 4), sload(taps_lane + 2048, 4)]
        else:
            old = [gload(state_addr + Int64(row) * state_row_bytes, 4) for row in old_rows]
        for tap in cutlass.range_constexpr(2):
            for word in cutlass.range_constexpr(4):
                window[tap, word] = old[tap][word]
        cute.arch.mbarrier_wait(ctx["x_full"], phase)
        U.fence_after_sync()
        # Tap 2: position t - 1 (the conv state's last row for t = 0, token 0's raw row for t = 1).
        if cutlass.const_expr(lane_addr is not None):
            token0 = sload(lane_addr["tok0"], 4)
        else:
            token0 = sload(self._raw_x_row(sx_lane, first_row, chunk), 4)
        for word in cutlass.range_constexpr(4):
            window[2, word] = sel(parity == 0, old[2][word], token0[word], Uint32)
        if cutlass.const_expr(lane_addr is not None):
            words = sload(lane_addr["tap3"], 4)
        else:
            row = first_row + row_step * parity
            words = sload(self._raw_x_row(sx_lane, row, chunk), 4)
        for word in cutlass.range_constexpr(4):
            window[3, word] = words[word]
        cute.arch.mbarrier_wait(ctx["weights_full"], phase)
        U.fence_after_sync()
        sc_addr = Int32(ctx["sHistGram"].iterator.toint())
        if cutlass.const_expr(lane_addr is not None):
            # (the lane-tile form: the run's quads at lane_offset ^ 16 pair; the same addresses as either form)
            weights = [w for pair in range(4) for w in sload(sc_addr + (lane_addr["weight_off"] ^ (16 * pair)), 4)]
        else:
            weights = self._weight_lane_words(sc_addr, 1024 * vector, segment)
        qk_scale = sel(vector == 0, ctx["scale"], Float32(1.0), Float32)
        kq_row_scale = None
        if cutlass.const_expr(self.state_fp8 and self.fp8_kq_fixed_scale):
            # fp8_kq_fixed_scale: qk_scale becomes the code factor's scale fl(c x 448) and the row scale the constant
            # fl32(1/448) (scale <= 1: the op's host rule).
            kq_row_scale = Float32(E4M3_INV_MAX)
            if cutlass.const_expr(kq_q_full_range()):
                # Q codes on the full range as K (code factor 448); the attention scale is the GDP's
                # per-layer constant (GdpStages._q_grid_scale in the gate tables). The Q dump's row scale stays the
                # code grid fl32(1/448) (unit-q codes; the effective scale is conv.kq_q_grid_scale(scale)).
                if cutlass.const_expr(self.tokens in FUSED_Q_FACTOR_RT1_T and self.fused_v_conv_unmasked_store):
                    # (FUSED_Q_FACTOR_RT1_T, fused_v_conv_unmasked_store builds): the SEL + FMUL, fl(sel(Q, s, 1) x 448)
                    # = 448: the run-time `scale` argument s is q_code_mul = 1.0 on this path (fused_q_code_mul).
                    qk_scale = qk_scale * Float32(E4M3_MAX)
                elif cutlass.const_expr(self.tokens in FUSED_Q_FACTOR_U5I_T):
                    # (FUSED_Q_FACTOR_U5I_T, masked-V builds: fused T8 B <= 384 at H80): 448 through an FFMA
                    # on the run-time scale, fl(fl(opaque(s) x 0) + 448) = 448 for any finite s.
                    qk_scale = sel(vector == 0, _opaque_f32(ctx["scale"]) * Float32(0.0) + Float32(E4M3_MAX),
                                   Float32(E4M3_MAX), Float32)
                else:
                    qk_scale = Float32(E4M3_MAX)
            else:
                qk_scale = qk_scale * Float32(E4M3_MAX)
        window_slot0 = self._append_slot0(base, hist_len, ctx["flush_min"])
        published = self._k_published(base, hist_len, valid_len)
        # This lane's K-ring store base (its byte offset in a 768-B row added): the Int64 address of K ring
        # [slot, head_idx, 0] + offset, or with k_ring_addr_per_store the terms `_k_ring_store_addr` forms each store's
        # address from.
        if cutlass.const_expr(self.k_ring_addr_per_store):
            k_ring_addr = (ctx["k_ring"].iterator.toint(), slot, head_idx,
                           (vector - 1) * (128 * self.qk_bytes) + (8 * self.qk_bytes) * segment)
        else:
            k_ring_addr = self._k_ring_head_addr(ctx, slot, head_idx) + Int64(
                (vector - 1) * (128 * self.qk_bytes) + (8 * self.qk_bytes) * segment)
        if cutlass.const_expr(self.conv_rows < self.tokens + WIDTH - 1):
            # x_{T-1}'s conv-state row is tap 0's (R_c = T + 2): every lane's tap loads precede the stores below.
            cute.arch.sync_warp()
        steps = (window, weights, qk_scale, valid_len, state_addr, state_row_bytes, conv_row0, window_slot0, published,
                 vector, k_ring_addr, sx_lane, chunk, first_row, row_step, parity)
        if cutlass.const_expr(self.state_fp8):
            # float8_e4m3fn: the codes land in SX8 (SX bytes 0..4095, row r at 128 r, SW128): this lane's 8 B at byte
            # 8 segment of the row; the row's scale (segment 0 lanes) in sXScale.
            steps = steps + (Int32(ctx["sX"].iterator.toint()), 8 * segment, segment, ctx["sXScale"], kq_row_scale)
            if cutlass.const_expr(self.fp8_q_dump):
                q_rows = ctx["diagnostic_u"][wide_index(ctx["diagnostic_u"], batch_idx), None, head_idx, None, None]
                steps = steps + (q_rows, Int64(q_rows.iterator.toint()) + Int64(8 * segment))
            if cutlass.const_expr(lane_addr is not None):
                # the hoisted addresses, last.
                steps = steps + (lane_addr,)
        if cutlass.const_expr(self.tokens not in self.KQ_UNMASKED_FULL_WINDOW_OFF_T
                              if self.fused_kq_conv_unmasked_full_window is None
                              else self.fused_kq_conv_unmasked_full_window):
            # A full window (valid_len == T, warp-uniform) runs the token loop without the valid_len masks.
            if valid_len == self.tokens:
                self._conv_kq_steps(steps, True)
            elif cutlass.const_expr(self.fused_kq_conv_rolled_partial):
                for step in cutlass.range((self.tokens + 1) // 2, unroll=1):
                    self._conv_kq_step(steps, False, step, None)
            else:
                if cutlass.const_expr(self.state_fp8 and self.tokens in self.FP8_KQ_COLD_RELOAD_T
                                      and self.gated_norm_eps is not None):
                    # The masked path's own tap-2 words (same addresses, before this warp's first store; the sync
                    # keeps every lane's re-read ahead of the steps' conv-state / SX stores).
                    zero = opaque(Int32(0))
                    if cutlass.const_expr(self.kq_taps_smem):
                        old2 = sload(taps_lane + 2048 + zero, 4)
                    else:
                        old2 = gload(state_addr + Int64(old_rows[2] + zero) * state_row_bytes, 4)
                    if cutlass.const_expr(lane_addr is not None):
                        tok0 = sload(lane_addr["tok0"] + zero, 4)
                    else:
                        tok0 = sload(self._raw_x_row(sx_lane, first_row, chunk) + zero, 4)
                    for word in cutlass.range_constexpr(4):
                        window[2, word] = sel(parity == 0, old2[word], tok0[word], Uint32)
                    cute.arch.sync_warp()
                self._conv_kq_steps(steps, False)
        else:
            self._conv_kq_steps(steps, False)

    @cute.jit
    def _conv_kq_steps(self, steps, full_valid: cutlass.Constexpr):
        """`_conv_kq_smem`'s token loop. full_valid: the window is full (valid_len == T): no output zeroing, the
        conv-state rows stored unconditionally (odd T: not token T), and only the K rows W0 does not publish
        (canonical: slots past R - 1) stored from registers."""
        (window, weights, qk_scale, valid_len, state_addr, state_row_bytes, conv_row0, window_slot0, published,
         vector, k_ring_addr, sx_lane, chunk, first_row, row_step, parity) = steps[:16]
        if cutlass.const_expr(self._kq_pair_fp8(full_valid)):
            # float8_e4m3fn step pairs: the pingpong loop's window rotation (step 2 i: rot 0, step 2 i + 1: rot 1).
            nsteps = (self.tokens + 1) // 2
            for pair in cutlass.range(nsteps // 2, unroll_full=self.fused_kq_conv_unroll):
                self._conv_kq_pair_fp8(steps, full_valid, 2 * pair)
            if cutlass.const_expr(nsteps % 2):
                self._conv_kq_step(steps, full_valid, nsteps - 1, 0)
        elif cutlass.const_expr(self._kq_pingpong()):
            nsteps = (self.tokens + 1) // 2
            for pair in cutlass.range(nsteps // 2, unroll_full=self.fused_kq_conv_unroll):
                for rot in cutlass.range_constexpr(2):
                    self._conv_kq_step(steps, full_valid, 2 * pair + rot, rot)
            if cutlass.const_expr(nsteps % 2):
                self._conv_kq_step(steps, full_valid, nsteps - 1, 0)
        else:
            for step in cutlass.range((self.tokens + 1) // 2, unroll_full=self.fused_kq_conv_unroll):
                self._conv_kq_step(steps, full_valid, step, None)

    def _kq_dummy8(self):
        """ KQ_DUMMY8_T (float8_e4m3fn, SMEM conv, odd T, fused_kq_conv_unroll): the K / Q token loop also loads token
        T's raw rows, SX rows 3T..3T + 2 (K) and query_row + T (Q) of the wide panel. They are dead padding rows: zero
        in key half 0 (`_zero_dead_x_rows`), never written by the raw X TMA (boxes of T tokens) or the conv in key half
        1, and no other buffer lives there. So the next-taps loads carry no odd-T guard. Token T is computed from them
        and never stored: its conv-state, K-ring and code-row stores keep their token < T guards, and its row
        reductions stay in its own half-warp (the pair butterfly never mixes the two steps' partials). With it the math
        warps leave the flush MMAs to W0 / W1 (`math_flush_issue`)."""
        return (self.state_fp8 and self.fused_conv_engine == "smem_staged" and not self.kq_two_warps
                and self.tokens % 2 == 1
                and self.tokens in self.KQ_DUMMY8_T and bool(self.fused_kq_conv_unroll))

    @property
    def math_flush_issue(self):
        """GdpStages.math_flush_issue (math_flush_f0 / math_gram follow it), off on `_kq_dummy8` builds."""
        return super().math_flush_issue and not self._kq_dummy8()

    def _kq_pingpong(self):
        """The K / Q token loop runs over step pairs with a rotating tap window (fused_kq_conv_pingpong)."""
        return self.tokens in self.KQ_PINGPONG_T if self.fused_kq_conv_pingpong is None else self.fused_kq_conv_pingpong

    def _kq_pair_fp8(self, full_valid):
        """float8_e4m3fn: the token loop runs `_conv_kq_pair_fp8` (KQ_PAIR_T, with the pingpong loop or a one-pair
        loop; the masked loop (not full_valid) only at KQ_PAIR_MASKED_T)."""
        pair_t = self.tokens in self.KQ_PAIR_T if self.fused_fp8_kq_conv_pair is None else bool(self.fused_fp8_kq_conv_pair)
        return (self.state_fp8 and self.fp8_kq_pair and pair_t
                and (self._kq_pingpong() or (self.tokens + 1) // 2 == 2)
                and (full_valid or self.tokens in self.KQ_PAIR_MASKED_T))

    @cute.jit
    def _kq_token_stores(self, steps, full_valid: cutlass.Constexpr, token, raw=None, packed=None):
        """The K / Q token loop's global stores of `token`: its conv-state row (raw = its raw input row, tap 3) and its
        K-ring row (packed = its FP16 words / E4M3 codes; only the rows W0 does not publish, `_k_published`). Either may
        be None (the pair loop stores them at different points). full_valid: unmasked (odd T: not token T); else
        t < valid_len only. (banked: W0's TMA publishes every K row of a full window; nothing wraps.)"""
        (window, weights, qk_scale, valid_len, state_addr, state_row_bytes, conv_row0, window_slot0, published,
         vector, k_ring_addr, sx_lane, chunk, first_row, row_step, parity) = steps[:16]
        R = self.ring_slots
        if cutlass.const_expr(full_valid):
            if cutlass.const_expr(self.tokens % 2):
                # Odd T: the last step's t = T is computed, not stored.
                if token < self.tokens:
                    if cutlass.const_expr(raw is not None):
                        gstore(state_addr + Int64(self._conv_ring_row(conv_row0, token)) * state_row_bytes, raw)
                    if cutlass.const_expr(packed is not None and not self.banked):
                        if (vector > 0) & (window_slot0 + token >= R):
                            gstore(self._k_ring_store_addr(k_ring_addr, window_slot0 + token - R), packed)
            else:
                if cutlass.const_expr(raw is not None):
                    gstore(state_addr + Int64(self._conv_ring_row(conv_row0, token)) * state_row_bytes, raw)
                if cutlass.const_expr(packed is not None and not self.banked):
                    if (vector > 0) & (window_slot0 + token >= R):
                        gstore(self._k_ring_store_addr(k_ring_addr, window_slot0 + token - R), packed)
        else:
            if token < valid_len:
                if cutlass.const_expr(raw is not None):
                    gstore(state_addr + Int64(self._conv_ring_row(conv_row0, token)) * state_row_bytes, raw)
                if cutlass.const_expr(packed is not None):
                    ring_slot = window_slot0 + token
                    if cutlass.const_expr(self.banked):
                        if (vector > 0) & sel(published, Boolean(False), Boolean(True), Boolean):
                            gstore(self._k_ring_store_addr(k_ring_addr, ring_slot), packed)
                    else:
                        if (vector > 0) & sel(published, ring_slot >= R, True, Boolean):
                            ring_slot = sel(ring_slot >= R, ring_slot - R, ring_slot, Int32)
                            gstore(self._k_ring_store_addr(k_ring_addr, ring_slot), packed)

    @cute.jit
    def _kq_row_store(self, steps, row, packed, row_scale):
        """The K / Q token loop's SX store of row `row` (this lane's FP16 words at chunk of SX, or its E4M3 codes at
        code_byte of SX8 over the raw row's half-0 bytes), and on float8_e4m3fn its row scale (sXScale) from the row's
        first lane (segment 0)."""
        if cutlass.const_expr(self.state_fp8):
            sx8, code_byte, segment = steps[16:19]
            sstore(sx8 + row * 128 + (code_byte ^ ((row & 7) << 4)), packed)
            self._kq_scale_store(steps, row, row_scale, segment == 0)
        else:
            sx_lane, chunk = steps[11], steps[12]
            sstore(sx_lane + row * 128 + (chunk ^ ((row & 7) << 4)), packed)

    @cute.jit
    def _kq_scale_store(self, steps, row, row_scale, lane_ok):
        """float8_e4m3fn: sXScale[row] = row_scale on lanes `lane_ok` (none with the pair scale folded: sXScale is
        dead)."""
        if cutlass.const_expr(not self._kq_pair_folded()):
            if lane_ok:
                steps[19][row] = row_scale

    def _swizzle_row_address(self, address):
        """The 128-B swizzle (`_swizzle128`) of an SX / SX8 byte address whose base is 1024-B aligned: bits 7..9 of the
        address are the row's (row & 7), so address ^ ((address >> 3) & 0x70) is base + row 128 + (byte ^ ((row & 7) <<
        4)) for any in-row byte < 128 (one shift and one LOP3 per address)."""
        return address ^ ((address >> 3) & 0x70)

    def _raw_x_lane_row(self, load_lane, row):
        """SX address of raw row `row` from the unswizzled lane address load_lane (1024-B aligned base + lane chunk):
        `_swizzle_row_address`, or plain with x_raw_plain."""
        if self.x_raw_plain:
            return load_lane + row * 128
        return self._swizzle_row_address(load_lane + row * 128)

    @cute.jit
    def _kq_window_rows(self, steps, step, dst: cutlass.Constexpr, load_lane):
        """The K / Q token loop's next-taps load: raw rows token + 1, token + 2 (token = 2 step + parity) into window
        rows dst, dst + 1, for step < nsteps - 1, at `_raw_x_lane_row(load_lane, row)` (the float8_e4m3fn pair loop,
        load_lane = sx_lane + chunk) or, load_lane None, `_raw_x_row(sx_lane, row, chunk)` (`_conv_kq_step`). Odd T:
        token T has no rows, no second load at token + 2 = T (at T3 its K rows are the Q rows the Q warp writes);
        `_kq_dummy8`: its dead padding rows, loaded for the dummy token."""
        window = steps[0]
        sx_lane, chunk, first_row, row_step, parity = steps[11:16]
        token = 2 * step + parity
        for tap in cutlass.range_constexpr(2):
            row = first_row + row_step * (token + 1 + tap)
            if cutlass.const_expr(self.tokens % 2 and tap == 1 and not self._kq_dummy8()):
                if token + 2 < self.tokens:
                    if cutlass.const_expr(load_lane is None):
                        words = sload(self._raw_x_row(sx_lane, row, chunk), 4)
                    else:
                        words = sload(self._raw_x_lane_row(load_lane, row), 4)
                    for word in cutlass.range_constexpr(4):
                        window[dst + tap, word] = words[word]
            else:
                if cutlass.const_expr(load_lane is None):
                    words = sload(self._raw_x_row(sx_lane, row, chunk), 4)
                else:
                    words = sload(self._raw_x_lane_row(load_lane, row), 4)
                for word in cutlass.range_constexpr(4):
                    window[dst + tap, word] = words[word]

    @cute.jit
    def _kq_codes_fp8(self, steps, full_valid: cutlass.Constexpr, token, y, f):
        """The FP8 row quantizer's codes of one lane's 8 outputs: cvt.rn.satfinite.e4m3x2(fl(y f)) with
        the row factor f = fl(inv_norm x rate) (`_kq_row_quant`), two words (+0 for token >= valid_len unless
        full_valid)."""
        valid_len = steps[3]
        packed = []
        for k in cutlass.range_constexpr(2):
            q0, q1 = cute.arch.mul_packed_f32x2((y[4 * k], y[4 * k + 1]), (f, f))
            q2, q3 = cute.arch.mul_packed_f32x2((y[4 * k + 2], y[4 * k + 3]), (f, f))
            code_word = pack_e4m3_rowpair_rn(q0, q1, q2, q3)
            if cutlass.const_expr(full_valid):
                packed.append(code_word)
            else:
                packed.append(sel(token < valid_len, code_word, Uint32(0), Uint32))
        return packed

    def _kq_row_quant(self, amax_y, inv_norm):
        """(row scale s, code factor f) of a K / Q row from its max |y| and inv_norm: den = max(fl(amax
        x inv_norm), 448 2^-117), s = fl(den x fl(1 / 448)), f = fl(inv_norm x rcp.approx(s)) (P3)."""
        den = max_abs3(amax_y * inv_norm, Float32(E4M3_AMAX_FLOOR), Float32(E4M3_AMAX_FLOOR))
        # f = fl(inv_norm x rcp.approx(s)) (= inv_norm 448 / den; no separate x 448).
        scale = den * Float32(E4M3_INV_MAX)
        # f = min(fl(inv_norm x rcp(s)), FLT_MAX). An all-zero row has s = 2^-117 and
        # inv_norm = qk_scale x rsqrt(EPS), so the product overflows to +inf once qk_scale > ~2.05 and 0 x inf = NaN
        # codes; clamped, the zero codes stay zero (the separate pair multiplies by inv_norm first and never overflows).
        return scale, cute.arch.fmin(inv_norm * rcp_approx(scale), Float32(FLT_MAX))

    @property
    def fp8_q_dump(self):
        """Test-only diagnostic (never in production: the op always compiles write_diagnostic_fp32_u=False): an FP8 fused build
        with write_diagnostic_fp32_u stores its window Q into diagnostic_u instead of the FP32 U rows: request b, head h, token t:
        codes (128 B) at diagnostic_u[b, t, h, 0, 0..31] (as raw words), scale at diagnostic_u[b, t, h, 0, 32] (tokens <
        valid_len). The fused kernel's Q is never stored otherwise; the FP8 standard's KQ gate needs it."""
        return self.state_fp8 and self.write_diagnostic_fp32_u

    @cute.jit
    def _kq_q_dump(self, steps, token, packed, scale, scale_lane):
        """`fp8_q_dump`: the Q warp's codes of `token` (this lane's 8 B) and, on `scale_lane`, the row scale."""
        vector, valid_len = steps[9], steps[3]
        q_rows, q_lane = steps[21], steps[22]
        if (vector == 0) & (token < valid_len):
            gstore(q_lane + Int64(token) * (self.heads * NU * DV * 4), packed)
            if scale_lane:
                q_rows[token, 0, 32] = scale

    @cute.jit
    def _conv_kq_pair_fp8(self, steps, full_valid: cutlass.Constexpr, step_a):
        """float8_e4m3fn (`_kq_pair_fp8`): steps step_a (rot 0) and step_a + 1 (rot 1) of `_conv_kq_steps`
        with their row reductions done once for both. Both steps' SiLU(conv) first (each step's conv-state store and
        next-taps load right after its conv, as `_conv_kq_step` orders them before its sync_warp); then the row's sum
        of squares and amax over the 16 lanes by a TRANSPOSED butterfly: at offset 8 a lane keeps step a's partial
        (lane bit 3 clear) or step b's (set) and sends the other, then offsets 4, 2, 1 reduce the kept one. Each sum /
        max pairs exactly the operands of `_conv_kq_step`'s butterfly (+ and max are commutative), so the totals are
        the same bits. Each lane then forms its kept step's inv_norm, den and rate r (one rsqrt, one rcp per lane for
        both steps) and gets the other step's inv_norm and r from its offset-8 partner. Codes, K-ring stores, the
        sync_warp and the SX8 stores as `_conv_kq_step`. The kept step's row scale (s = fl(den x
        fl(1/448)), +0 for token >= valid_len) from the segment 0 / 8 lanes, and its code factor f (`_kq_row_quant`):
        one rcp per lane for both steps; the other step's f from the offset-8 partner (one shuffle)."""
        (window, weights, qk_scale, valid_len, state_addr, state_row_bytes, conv_row0, window_slot0, published,
         vector, k_ring_addr, sx_lane, chunk, first_row, row_step, parity) = steps[:16]
        sx8, code_byte, segment, sXScale, kq_row_scale = steps[16:21]
        nsteps = (self.tokens + 1) // 2
        step_b = step_a + 1
        token_a = 2 * step_a + parity
        token_b = 2 * step_b + parity
        # SX addresses: row r(t) = first_row + row_step t; a row's unswizzled lane address sx_lane + chunk +
        # 128 r (loads) or sx8 + code_byte + 128 r (code stores), swizzled by `_swizzle_row_address`.
        load_lane = sx_lane + chunk
        # Step a (rot 0: taps rows 0..3; next raw rows into rows 0, 1).
        taps_a = [[window[tap, word] for word in range(4)] for tap in range(WIDTH)]
        y_a = silu_inplace(conv_taps(weights, taps_a, 0, 8), self.silu)
        self._kq_token_stores(steps, full_valid, token_a, raw=taps_a[3])
        if cutlass.const_expr(self._kq_lane_hoist()):
            # (T4: step_a = 0, its next taps are raw rows parity + 1, parity + 2).
            lane_addr = steps[-1]
            for tap in cutlass.range_constexpr(2):
                words = sload(lane_addr["next0" if tap == 0 else "next1"], 4)
                for word in cutlass.range_constexpr(4):
                    window[tap, word] = words[word]
        else:
            self._kq_window_rows(steps, step_a, 0, load_lane)
        # Step b (rot 1: taps rows 2, 3, 0, 1; next raw rows into rows 2, 3).
        taps_b = [[window[(2 + tap) % 4, word] for word in range(4)] for tap in range(WIDTH)]
        y_b = silu_inplace(conv_taps(weights, taps_b, 0, 8), self.silu)
        self._kq_token_stores(steps, full_valid, token_b, raw=taps_b[3])
        if step_b < nsteps - 1:
            self._kq_window_rows(steps, step_b, 2, load_lane)
        # Lane-local partials (sum_squares' order; the max tree of `_conv_kq_step`).
        ss = sum_squares([y_a, y_b], 8)
        hi = segment >= 8
        ss_send = sel(hi, ss[0], ss[1], Float32)
        ss_keep = sel(hi, ss[1], ss[0], Float32)
        ss_k = ss_keep + cute.arch.shuffle_sync_bfly(ss_send, 8)
        if cutlass.const_expr(self.fp8_kq_fixed_scale):
            # fp8_kq_fixed_scale: no amax; f = l2norm_scale with the code scale (qk_scale = fl(c 448)), the row scale
            # the constant fl32(1/448).
            for offset in cutlass.range_constexpr(3):
                ss_k = ss_k + cute.arch.shuffle_sync_bfly(ss_k, 4 >> offset)
            f_k = l2norm_scale(ss_k, qk_scale)
            scale_k = kq_row_scale
        else:
            m = []
            for y in (y_a, y_b):
                amax_lane = max_abs3(y[0], y[1], y[2])
                for c in cutlass.range_constexpr(3, 8, 2):
                    amax_lane = max_abs3(amax_lane, y[c], y[min(c + 1, 7)])
                m.append(amax_lane)
            m_send = sel(hi, m[0], m[1], Float32)
            m_keep = sel(hi, m[1], m[0], Float32)
            m_k = cute.arch.fmax(m_keep, cute.arch.shuffle_sync_bfly(m_send, 8))
            for offset in cutlass.range_constexpr(3):
                ss_k = ss_k + cute.arch.shuffle_sync_bfly(ss_k, 4 >> offset)
                m_k = cute.arch.fmax(m_k, cute.arch.shuffle_sync_bfly(m_k, 4 >> offset))
            inv_k = l2norm_scale(ss_k, qk_scale)
            # one row factor per kept step (scale + factor, `_kq_row_quant`); one shuffle for the other.
            scale_k, f_k = self._kq_row_quant(m_k, inv_k)
        f_o = cute.arch.shuffle_sync_bfly(f_k, 8)
        f_a = sel(hi, f_o, f_k, Float32)
        f_b = sel(hi, f_k, f_o, Float32)
        packed_a = self._kq_codes_fp8(steps, full_valid, token_a, y_a, f_a)
        packed_b = self._kq_codes_fp8(steps, full_valid, token_b, y_b, f_b)
        self._kq_token_stores(steps, full_valid, token_a, packed=packed_a)
        self._kq_token_stores(steps, full_valid, token_b, packed=packed_b)
        token_k = sel(hi, token_b, token_a, Int32)
        if cutlass.const_expr(not full_valid):
            scale_k = sel(token_k < valid_len, scale_k, Float32(0.0), Float32)
        if cutlass.const_expr(self.fp8_q_dump):
            self._kq_q_dump(steps, token_a, packed_a, scale_k, (segment == 0) & (token_a < self.tokens))
            self._kq_q_dump(steps, token_b, packed_b, scale_k, (segment == 8) & (token_b < self.tokens))
        cute.arch.sync_warp()
        row_a = first_row + row_step * token_a
        row_b = first_row + row_step * token_b
        row_k = sel(hi, row_b, row_a, Int32)
        code_lane = sx8 + code_byte
        if cutlass.const_expr(self._kq_lane_hoist()):
            # (T4, even: both rows exist).
            sstore(steps[-1]["code_a"], packed_a)
            sstore(steps[-1]["code_b"], packed_b)
        else:
            sstore(self._swizzle_row_address(code_lane + row_a * 128), packed_a)
        if cutlass.const_expr(self._kq_lane_hoist()):
            self._kq_scale_store(steps, row_k, scale_k, segment % 8 == 0)
        elif cutlass.const_expr(self.tokens % 2):
            # Odd T: token T (the last step b's parity-1 token) has no rows.
            if token_b < self.tokens:
                sstore(self._swizzle_row_address(code_lane + row_b * 128), packed_b)
            self._kq_scale_store(steps, row_k, scale_k, (segment % 8 == 0) & (token_k < self.tokens))
        else:
            sstore(self._swizzle_row_address(code_lane + row_b * 128), packed_b)
            self._kq_scale_store(steps, row_k, scale_k, segment % 8 == 0)

    @cute.jit
    def _conv_kq_step(self, steps, full_valid: cutlass.Constexpr, step, rot: cutlass.Constexpr):
        """One step of `_conv_kq_steps` (token 2 step + parity; rot: the window rows' roles, see below)."""
        window, weights, qk_scale, valid_len = steps[:4]
        first_row, row_step, parity = steps[13:16]
        token = 2 * step + parity
        # rot None: window rows 0..3 are taps 0..3, the shift moves rows 2, 3 to 0, 1 and the next raw rows load into
        # 2, 3; rot 0 / 1 (fused_kq_conv_pingpong): taps are rows 2 rot + 0..3 (mod 4), the next raw rows load into rows
        # 2 rot, 2 rot + 1 (taps 0, 1 of this step, consumed).
        tap0 = 0 if cutlass.const_expr(rot is None) else 2 * rot
        dst = 2 if cutlass.const_expr(rot is None) else 2 * rot
        taps = [[window[(tap0 + tap) % 4, word] for word in range(4)] for tap in range(WIDTH)]
        y = silu_inplace(conv_taps(weights, taps, 0, 8, self.kq_conv_tap_major), self.silu)
        inv_norm = l2norm_scale(butterfly_sums(sum_squares([y], 8), (8, 4, 2, 1))[0], qk_scale)
        packed = []
        row_scale = None
        if cutlass.const_expr(self.state_fp8 and self.fp8_kq_fixed_scale):
            # fp8_kq_fixed_scale: inv_norm already carries fl(c 448) (qk_scale): it is the code factor; the row scale
            # is the constant fl32(1/448) (+0 for tokens >= valid_len).
            row_scale = steps[20]
            if cutlass.const_expr(not full_valid):
                row_scale = sel(token < valid_len, row_scale, Float32(0.0), Float32)
            packed = self._kq_codes_fp8(steps, full_valid, token, y, inv_norm)
        elif cutlass.const_expr(self.state_fp8):
            # float8_e4m3fn: the FP8 contract's K / Q row quantizer in the relaxed form: amax = fl(max |y| x
            # inv_norm) (max over the row's 16 lanes by a shuffle butterfly; exact), den = max(amax, 448 2^-117), scale
            # s = fl(den x fl(1/448)), codes = cvt.rn.satfinite.e4m3x2(fl(y f)) with f = fl(inv_norm x rcp.approx(s))
            # (`_kq_row_quant`, `_kq_codes_fp8`). No SR, no norm correction. Codes / scale +0 for tokens >= valid_len
            # (the separate GDP's dead-key boxes / is_k). Not byte-identical to the separate conv (last-ulp scales).
            amax_lane = max_abs3(y[0], y[1], y[2])
            for c in cutlass.range_constexpr(3, 8, 2):
                amax_lane = max_abs3(amax_lane, y[c], y[min(c + 1, 7)])
            # The row's max over its 16 lanes by a shuffle-xor butterfly (exact: max is order-independent; the same
            # value as the separate conv's redux.sync (conv.row_max_redux) for finite rows, and the same den for
            # non-finite ones, which max_abs3 below drops). redux.sync (CREDUX into a uniform register, twice per step
            # for the two half-warp rows) cost about 11 us of post at T8 B64 in this loop (bfly).
            amax_y = amax_lane
            for offset in cutlass.range_constexpr(4):
                amax_y = cute.arch.fmax(amax_y, cute.arch.shuffle_sync_bfly(amax_y, 8 >> offset))
            # the relaxed row quantizer (`_kq_row_quant`, `_kq_codes_fp8`).
            row_scale, f = self._kq_row_quant(amax_y, inv_norm)
            if cutlass.const_expr(not full_valid):
                row_scale = sel(token < valid_len, row_scale, Float32(0.0), Float32)
            packed = self._kq_codes_fp8(steps, full_valid, token, y, f)
        else:
            for k in cutlass.range_constexpr(4):
                o0, o1 = cute.arch.mul_packed_f32x2((y[2 * k], y[2 * k + 1]), (inv_norm, inv_norm))
                if cutlass.const_expr(full_valid):
                    packed.append(U.pack_f16x2(o0, o1))
                else:
                    packed.append(sel(token < valid_len, U.pack_f16x2(o0, o1), Uint32(0), Uint32))
        self._kq_token_stores(steps, full_valid, token, raw=taps[3], packed=packed)
        # The next token's taps: the window moves 2 tokens (raw rows t + 1, t + 2, read before any half-warp
        # overwrites its row below).
        if step < (self.tokens + 1) // 2 - 1:
            if cutlass.const_expr(rot is None):
                for tap in cutlass.range_constexpr(2):
                    for word in cutlass.range_constexpr(4):
                        window[tap, word] = window[tap + 2, word]
            self._kq_window_rows(steps, step, dst, None)
        cute.arch.sync_warp()
        row = first_row + row_step * token
        # The row's FP16 words, or (float8_e4m3fn) its code bytes in place over raw row `row`'s half-0 bytes (this
        # warp's own row; every read of it precedes the sync_warp above) and its scale from the row's first lane. Odd
        # T: the last step's t = T has no rows (at T3 its K rows are the Q rows): no store runs for it.
        if cutlass.const_expr(self.fp8_q_dump):
            self._kq_q_dump(steps, token, packed, row_scale, (steps[18] == 0) & (token < self.tokens))
        if cutlass.const_expr(self.tokens % 2):
            if token < self.tokens:
                self._kq_row_store(steps, row, packed, row_scale)
        elif cutlass.const_expr(self.state_fp8 and self._kq_lane_hoist() and self.tokens == 2):
            # (T2: the one step, token = parity).
            sstore(steps[-1]["code_a"], packed)
            self._kq_scale_store(steps, row, row_scale, steps[18] == 0)
        else:
            self._kq_row_store(steps, row, packed, row_scale)

    @property
    def v6_weights_first(self):
        """`_conv_v6_pre` (the V conv's tap loads) runs before W1's old-U staging (V6_WEIGHTS_FIRST,
        float8_e4m3fn, fused_v_conv_32_lanes, T <= V6_WEIGHTS_FIRST_MAX_T)."""
        return (self.V6_WEIGHTS_FIRST and self.state_fp8 and self.fused_v_conv_32_lanes
                and self.fused_conv_engine == "smem_staged"
                and self.tokens <= self.V6_WEIGHTS_FIRST_MAX_T
                and (self._v_loop_unroll() == -1 or self.tokens <= self.V6_WEIGHTS_FIRST_ROLLED_MAX_T))

    @cute.jit
    def _conv_v6_pre(self, ctx, head_idx, lane, conv_args):
        """`v6_weights_first`, W1 before its old-U staging: `_conv_v_32_lanes`'s conv-state tap loads (and the item's
        state / panel addresses). Returns them for `_conv_v_32_lanes`."""
        conv_line, replay_pos, phase = conv_args
        H = self.heads
        state_row_bytes = C_HEAD * H * 2
        word_bytes = H * DV * 2
        state_addr = ctx["conv_state"].iterator.toint() + Int64(conv_line) * self.conv_line_bytes \
            + Int64((v_run(head_idx, 0, H) + 2 * lane) * 2)
        conv_row0 = self._conv_row0_of(replay_pos)
        tap_rows = self._conv_tap_rows(conv_row0)
        window = cute.make_rmem_tensor((4, 3), Uint32)
        for tap in cutlass.range_constexpr(WIDTH - 1):
            for word in cutlass.range_constexpr(3):
                window[tap, word] = gload(state_addr + Int64(tap_rows[tap]) * state_row_bytes
                                          + Int64(word_bytes * word), 1)[0]
        panel_addr = Int32(ctx["sPanel"].iterator.toint())
        return window, state_addr, conv_row0, panel_addr

    @cute.jit
    def _conv_v(self, ctx, sv_addr, head_idx, valid_len, lane, flush, conv_args, pre=None):
        """W1 (GdpStages._w1_item, after its old-U staging): the V conv into the V home, and the conv-state rows of
        the V channels (t < valid_len).

        Lane map: lanes 0..23 own 8 V channels each (update l // 8, values 8 (l % 8) .. + 7). The raw BF16 rows
        3t + l // 8 come from sRawV (W0's TMA, v_full); the FP16 outputs go to the same V home rows (+0 for
        t >= valid_len). The conv weights land in sPanel (12 x 64 BF16, all 32 lanes).

        Sync: the weights are read into registers before W1 arrives on the u_retired mbarrier, which lets W0 write
        the panel. An mbarrier, because named barrier 1 belongs to the math warps and W0 only."""
        if cutlass.const_expr(self.fused_conv_engine != "smem_staged"):
            # The V conv runs on the math warps (the register conv, `_conv_one_pass`): W1 only releases sPanel
            # (u_retired).
            cute.arch.sync_warp()
            U.fence_before_sync()
            cute.arch.mbarrier_arrive(ctx["u_retired"])
            return
        if cutlass.const_expr(self.fused_v_conv_32_lanes):
            self._conv_v_32_lanes(ctx, sv_addr, head_idx, valid_len, lane, flush, conv_args, pre)
            return
        conv_line, replay_pos, phase = conv_args
        H = self.heads
        active = lane < 24
        channel = v_run(head_idx, lane // 8, H) + 8 * (lane % 8)
        state_row_bytes = C_HEAD * H * 2
        state_addr = ctx["conv_state"].iterator.toint() + Int64(conv_line) * self.conv_line_bytes \
            + Int64(channel * 2)
        conv_row0 = self._conv_row0_of(replay_pos)
        tap_rows = self._conv_tap_rows(conv_row0)
        raw_addr = Int32(ctx["sRawV"].iterator.toint())
        v_hi = sel(flush, 6144, 0, Int32)
        chunk = 16 * (lane % 8)
        window = cute.make_rmem_tensor((4, 4), Uint32)
        if active:
            for tap in cutlass.range_constexpr(WIDTH - 1):
                words = gload(state_addr + Int64(tap_rows[tap]) * state_row_bytes, 4)
                for word in cutlass.range_constexpr(4):
                    window[tap, word] = words[word]
        panel_addr = Int32(ctx["sPanel"].iterator.toint())
        self._stage_v_weights(ctx, head_idx, lane, panel_addr)
        cute.arch.cp_async_commit_group()
        if cutlass.const_expr(not self.v_weights_wait_late):
            cute.arch.cp_async_wait_group(0)
            # Every lane staged weight quads other lanes read.
            cute.arch.sync_warp()
        row0 = lane // 8
        cute.arch.mbarrier_wait(ctx["v_full"], phase)
        U.fence_after_sync()
        if active:
            words = sload(self._raw_v_address(raw_addr, row0, chunk), 4)
            for word in cutlass.range_constexpr(4):
                window[3, word] = words[word]
        if cutlass.const_expr(self.v_weights_wait_late):
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_warp()
        weights = cute.make_rmem_tensor((16,), Uint32)
        weights.fill(0)
        if active:
            words = self._weight_lane_words(panel_addr, 0, lane)
            for i in cutlass.range_constexpr(16):
                weights[i] = words[i]
        # The V weights are in registers: u_retired (all 32 lanes, after sync_warp) releases sPanel to W0's panel rows.
        cute.arch.sync_warp()
        U.fence_before_sync()
        cute.arch.mbarrier_arrive(ctx["u_retired"])
        loop = (window, weights, active, raw_addr, row0, chunk, sv_addr, v_hi, valid_len, state_addr, conv_row0,
                state_row_bytes)
        if cutlass.const_expr(self.v_full_window_loop):
            # a full window (valid_len == T, warp-uniform) runs the token loop without the valid_len
            # masks; same values.
            if valid_len == self.tokens:
                self._conv_v_loop(loop, True)
            else:
                self._conv_v_loop(loop, False)
        else:
            self._conv_v_loop(loop, False)

    @cute.jit
    def _conv_v_loop(self, loop, full: cutlass.Constexpr):
        """`_conv_v`'s token loop; full: valid_len == T (no masks)."""
        (window, weights, active, raw_addr, row0, chunk, sv_addr, v_hi, valid_len, state_addr, conv_row0,
         state_row_bytes) = loop
        for token in cutlass.range(self.tokens, unroll=self._v_loop_unroll()):
            next_raw = cute.make_rmem_tensor((4,), Uint32)
            if active and token < self.tokens - 1:
                row = 3 * (token + 1) + row0
                if cutlass.const_expr(self.v_raw_plain):
                    words = sload(self._raw_v_address(raw_addr, row, chunk), 4)
                elif cutlass.const_expr(self.v_lane_addresses):
                    words = sload(self._swizzle_row_address(raw_addr + chunk + row * 128), 4)
                else:
                    words = sload(raw_addr + row * 128 + (chunk ^ ((row & 7) << 4)), 4)
                for word in cutlass.range_constexpr(4):
                    next_raw[word] = words[word]
            if active:
                taps = [[window[tap, word] for word in range(4)] for tap in range(WIDTH)]
                y = silu_inplace(conv_taps(weights, taps, 0, 8), self.silu)
                packed = [self._v_pack(y, k, token, valid_len, full) for k in range(4)]
                row = 3 * token + row0
                if cutlass.const_expr(self.v_lane_addresses):
                    sstore(self._swizzle_row_address(sv_addr + chunk + row * 128) + sel(row >= 16, v_hi, 0, Int32),
                           packed)
                else:
                    sstore(sv_addr + row * 128 + (chunk ^ ((row & 7) << 4)) + sel(row >= 16, v_hi, 0, Int32), packed)
                self._v_state_store(full, token, valid_len, state_addr, conv_row0, state_row_bytes, taps[3])
            if token < self.tokens - 1:
                self._v_window_shift(window, next_raw, 4)

    def _v_pack(self, y, k, token, valid_len, full):
        """The V conv's FP16 word k of one token (channels 2 k, 2 k + 1 of y): +0 for token >= valid_len unless the
        loop is unmasked (full window, or fused_v_conv_unmasked_store)."""
        if cutlass.const_expr(self.fused_v_conv_unmasked_store or full):
            return U.pack_f16x2(y[2 * k], y[2 * k + 1])
        return sel(token < valid_len, U.pack_f16x2(y[2 * k], y[2 * k + 1]), Uint32(0), Uint32)

    @cute.jit
    def _v_state_store(self, full: cutlass.Constexpr, token, valid_len, state_addr, conv_row0, state_row_bytes, raw,
                       word_bytes=None):
        """The V conv's conv-state row of `token` <- its raw row `raw` (tap 3; full: unmasked, else t < valid_len):
        one store (`_conv_v`: 4 words of 8 channels), or word_bytes: one 32-bit store per word w at + w word_bytes
        (`_conv_v_32_lanes`: 3 updates' channel pairs)."""
        if cutlass.const_expr(full):
            self._v_state_row(token, state_addr, conv_row0, state_row_bytes, raw, word_bytes)
        else:
            if token < valid_len:
                self._v_state_row(token, state_addr, conv_row0, state_row_bytes, raw, word_bytes)

    def _v_state_row(self, token, state_addr, conv_row0, state_row_bytes, raw, word_bytes):
        """`_v_state_store`'s stores."""
        if cutlass.const_expr(word_bytes is None):
            gstore(state_addr + Int64(self._conv_ring_row(conv_row0, token)) * state_row_bytes, raw)
        else:
            state_row = Int64(self._conv_ring_row(conv_row0, token)) * state_row_bytes
            for word in range(3):
                gstore(state_addr + state_row + Int64(word_bytes * word), [raw[word]])

    def _v_window_shift(self, window, next_raw, words):
        """The V conv's tap window moves one token: rows 1..3 to 0..2, the next raw row into row 3."""
        for tap in range(WIDTH - 1):
            for word in range(words):
                window[tap, word] = window[tap + 1, word]
        for word in range(words):
            window[3, word] = next_raw[word]

    @cute.jit
    def _stage_v_weights(self, ctx, head_idx, lane, panel_addr):
        """W1: the head's V conv weights (3 updates x 64 channels x 4 taps = 96 16-B quads; quad 32 u + l = update u's
        channels 2 l, 2 l + 1) into sPanel by cp.async (not committed): one 512-B run per update (conv_math.v_run)."""
        for group in cutlass.range_constexpr(3):
            quad = lane + 32 * group
            run = ctx["conv_weight"].iterator.toint() + Int64(v_run(head_idx, group, self.heads) * WIDTH * 2)
            stage_g2s(run + Int64(16 * lane), panel_addr + self._swizzle128(16 * quad), 4)

    def _v_loop_unroll(self):
        """The V conv token loop's unroll hint (V_CONV_ROLLED_FROM_T): 1 (rolled) or -1 (no hint: ptxas decides)."""
        if self.fused_fp8_v_conv_rolled is not None:
            return 1 if self.fused_fp8_v_conv_rolled else -1
        return 1 if self.tokens >= self.V_CONV_ROLLED_FROM_T[bool(self.fused_v_conv_32_lanes)] else -1

    @cute.jit
    def _conv_v_32_lanes(self, ctx, sv_addr, head_idx, valid_len, lane, flush, conv_args, pre=None):
        """fused_v_conv_32_lanes (alternative to `_conv_v`): all 32 lanes, lane l owning values 2 l, 2 l + 1 of every
        update w (channel 64 w + 2 l + h of the head; word w of each row): three 32-bit raw-V / V-home / conv-state
        accesses per token, the weights of its 3 channel pairs (3 128-bit shared loads from sPanel). Same per-channel
        arithmetic as `_conv_v` (conv_taps / silu_inplace over 6 channels)."""
        conv_line, replay_pos, phase = conv_args
        H = self.heads
        state_row_bytes = C_HEAD * H * 2
        # Word w of this lane's state row is at + w H 128 bytes (update w's 64-channel run of the head, H runs apart).
        word_bytes = H * DV * 2
        # `v6_weights_first`: the taps were loaded and the item's addresses formed before the old-U staging.
        s6 = pre is not None
        if cutlass.const_expr(not s6):
            pre = self._conv_v6_pre(ctx, head_idx, lane, conv_args)
        window, state_addr, conv_row0, panel_addr = pre
        raw_addr = Int32(ctx["sRawV"].iterator.toint())
        v_hi = sel(flush, 6144, 0, Int32)
        # Byte (within a 128-B row) of this lane's word: 16-B chunk lane // 4 (swizzled by the row), word lane % 4.
        chunk = 16 * (lane // 4)
        in_chunk = 4 * (lane % 4)
        # The weights are staged after the old U (with v6_weights_first too: only the taps went before it; it waits here always).
        self._stage_v_weights(ctx, head_idx, lane, panel_addr)
        cute.arch.cp_async_commit_group()
        if cutlass.const_expr(s6 or not self.v_weights_wait_late):
            cute.arch.cp_async_wait_group(0)
            # Every lane staged weight quads other lanes read.
            cute.arch.sync_warp()
        cute.arch.mbarrier_wait(ctx["v_full"], phase)
        U.fence_after_sync()
        for word in cutlass.range_constexpr(3):
            if cutlass.const_expr(self.v_raw_plain):
                window[3, word] = sload(self._raw_v_address(raw_addr, word, chunk + in_chunk), 1)[0]
            else:
                window[3, word] = sload(raw_addr + word * 128 + (chunk ^ ((word & 7) << 4)) + in_chunk, 1)[0]
        if cutlass.const_expr(self.v_weights_wait_late):
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_warp()
        # Channel 2 w + h: quad 32 w + lane, words 2 h, 2 h + 1 (taps 0 / 1, 2 / 3).
        weights = []
        for word in cutlass.range_constexpr(3):
            weights += sload(panel_addr + self._swizzle128(16 * (32 * word + lane)), 4)
        # The V weights are in registers: u_retired (all 32 lanes, after sync_warp) releases sPanel to W0's panel rows.
        cute.arch.sync_warp()
        U.fence_before_sync()
        cute.arch.mbarrier_arrive(ctx["u_retired"])
        loop = (window, weights, raw_addr, chunk, in_chunk, sv_addr, v_hi, valid_len, state_addr, conv_row0,
                state_row_bytes, word_bytes)
        if cutlass.const_expr(self.v_full_window_loop):
            # a full window (valid_len == T, warp-uniform) runs the token loop without the valid_len
            # masks (output zeroing, conv-state store predicate); same values.
            if valid_len == self.tokens:
                self._conv_v6_loop(loop, True)
            else:
                self._conv_v6_loop(loop, False)
        else:
            self._conv_v6_loop(loop, False)

    @cute.jit
    def _conv_v6_loop(self, loop, full: cutlass.Constexpr):
        """`_conv_v_32_lanes`'s token loop; full: valid_len == T (no masks)."""
        (window, weights, raw_addr, chunk, in_chunk, sv_addr, v_hi, valid_len, state_addr, conv_row0, state_row_bytes,
         word_bytes) = loop
        if cutlass.const_expr(self._v6_store_xor()):
            self._conv_v6_loop_xor(loop, full)
            return
        for token in cutlass.range(self.tokens, unroll=self._v_loop_unroll()):
            next_raw = cute.make_rmem_tensor((3,), Uint32)
            if token < self.tokens - 1:
                for word in cutlass.range_constexpr(3):
                    row = 3 * (token + 1) + word
                    if cutlass.const_expr(self.v_raw_plain):
                        next_raw[word] = sload(self._raw_v_address(raw_addr, row, chunk + in_chunk), 1)[0]
                    elif cutlass.const_expr(self.v_lane_addresses):
                        next_raw[word] = sload(self._swizzle_row_address(raw_addr + chunk + in_chunk + row * 128), 1)[0]
                    else:
                        next_raw[word] = sload(raw_addr + row * 128 + (chunk ^ ((row & 7) << 4)) + in_chunk, 1)[0]
            taps = [[window[tap, word] for word in range(3)] for tap in range(WIDTH)]
            y = silu_inplace(conv_taps(weights, taps, 0, 6), self.silu)
            for word in cutlass.range_constexpr(3):
                packed = self._v_pack(y, word, token, valid_len, full)
                row = 3 * token + word
                if cutlass.const_expr(self.v_lane_addresses):
                    sstore(self._swizzle_row_address(sv_addr + chunk + in_chunk + row * 128)
                           + sel(row >= 16, v_hi, 0, Int32), [packed])
                else:
                    sstore(sv_addr + row * 128 + (chunk ^ ((row & 7) << 4)) + in_chunk
                           + sel(row >= 16, v_hi, 0, Int32), [packed])
            self._v_state_store(full, token, valid_len, state_addr, conv_row0, state_row_bytes, taps[3], word_bytes)
            if token < self.tokens - 1:
                self._v_window_shift(window, next_raw, 3)

    def _v6_store_xor(self):
        """`_conv_v6_loop_xor` (V6_STORE_XOR, float8_e4m3fn lane addresses, unrolled loop)."""
        return (self.V6_STORE_XOR and self.fused_v_conv_32_lanes and self.v_lane_addresses and self.v_raw_plain
                and self._v_loop_unroll() == -1
                and self.V6_STORE_XOR_MIN_T <= self.tokens <= self.V6_STORE_XOR_MAX_T)

    @cute.jit
    def _conv_v6_loop_xor(self, loop, full: cutlass.Constexpr):
        """`_conv_v6_loop` with the token loop unrolled at trace time (`_v6_store_xor`): the same loads, arithmetic and
        stores; the V-home row addresses as (vbase ^ 16 (row & 7)) + 128 row (+ v_hi for rows >= 16)."""
        (window, weights, raw_addr, chunk, in_chunk, sv_addr, v_hi, valid_len, state_addr, conv_row0, state_row_bytes,
         word_bytes) = loop
        # chunk + in_chunk = 4 lane (< 128); sv_addr is 1024-B aligned (SKT rows 32 / 48).
        vbase = sv_addr + chunk + in_chunk
        for token in cutlass.range_constexpr(self.tokens):
            next_raw = cute.make_rmem_tensor((3,), Uint32)
            if cutlass.const_expr(token < self.tokens - 1):
                for word in cutlass.range_constexpr(3):
                    row = 3 * (token + 1) + word
                    next_raw[word] = sload(self._raw_v_address(raw_addr, row, chunk + in_chunk), 1)[0]
            taps = [[window[tap, word] for word in range(3)] for tap in range(WIDTH)]
            y = silu_inplace(conv_taps(weights, taps, 0, 6), self.silu)
            for word in cutlass.range_constexpr(3):
                packed = self._v_pack(y, word, token, valid_len, full)
                row = 3 * token + word
                address = (vbase ^ (16 * (row & 7))) + 128 * row
                if cutlass.const_expr(row >= 16):
                    address = address + v_hi
                sstore(address, [packed])
            self._v_state_store(full, token, valid_len, state_addr, conv_row0, state_row_bytes, taps[3], word_bytes)
            if cutlass.const_expr(token < self.tokens - 1):
                self._v_window_shift(window, next_raw, 3)

    def _map_claimed_pair(self, ctx, next_item, lane):
        """GdpStages claim hook: fused_fp8_path_order maps the claimed grid index to its item (the sentinel stays) and gives
        its request, the claim chain's batch (no second divide by H)."""
        if cutlass.const_expr(self.path_order):
            return self._path_order_item(ctx, next_item, lane)
        return next_item, None

    @cute.jit
    def _path_order_build_lanes(self, ctx, flush_min, lane):
        """(form "lanes", up to PATH_ORDER_LANE_BUILD_MAX_BATCH_T) W0 (32 lanes), once per CTA: sPathOrder[rank] =
        request, the stable flush-first order of the requests (hist_len >= flush_min first, then the others, each in
        request order). Lane l owns K = ceil(B / 32) consecutive requests (B run-time; the unrolled loop covers the
        capacity's path_cap / 32, its steps past K masked): all hist_len loads in flight at once (one latency), its
        flags as bits, a warp scan of the flush counts, then each request's rank (flush: flushes before it; else F +
        non-flush before it)."""
        B = ctx["path_batch"]
        KC = self.path_cap // 32
        K = (B + 31) >> 5
        hist_len, sOrder = ctx["hist_len"], ctx["sPathOrder"]
        first = lane * K
        words = [Uint32(0) for _ in range(-(-KC // 32))]
        lane_base = hist_len.iterator.toint() + Int64(first) * 4
        for i in cutlass.range_constexpr(KC):
            request = first + i
            mine = (i < K) & (request < B)
            hl = ld_u32_if(lane_base, 4 * i, sel(mine, 1, 0, Int32))
            words[i // 32] = words[i // 32] | sel(mine & (hl >= flush_min), Uint32(1 << (i % 32)), Uint32(0), Uint32)
        count = Int32(0)
        for word in words:
            count = count + Int32(cute.arch.popc(word))
        inclusive = count
        for d in (1, 2, 4, 8, 16):
            up = cute.arch.shuffle_sync(inclusive, sel(lane >= d, lane - d, lane, Int32))
            inclusive = inclusive + sel(lane >= d, up, Int32(0), Int32)
        flushes = cute.arch.shuffle_sync(inclusive, 31)
        f_rank = inclusive - count
        n_rank = flushes + sel(first < B, first, B, Int32) - f_rank
        for i in cutlass.range_constexpr(KC):
            request = first + i
            is_flush = ((words[i // 32] >> Uint32(i % 32)) & Uint32(1)) != Uint32(0)
            if (i < K) & (request < B):
                sOrder[sel(is_flush, f_rank, n_rank, Int32)] = Int16(request)
            f_rank = f_rank + sel(is_flush, 1, 0, Int32)
            n_rank = n_rank + sel(is_flush, 0, 1, Int32)
        cute.arch.sync_warp()

    @cute.jit
    def _path_order_build(self, ctx, flush_min, lane):
        """(form "ballot") W0 (32 lanes), once per CTA: sPathOrder[rank] = request, the stable flush-first order of the
        requests (hist_len >= flush_min first, then the others, each in request order). Lane l reads requests 32 i + l
        (coalesced: one 128-B line per warp load; all loads in flight, issued in groups of 32 per lane; the unrolled
        chunks cover the capacity path_cap, those past B masked) and keeps its flags as bits; the flush total is a warp
        sum. Request 32 i + l's flush rank = the flushes of chunks < i (the chunk ballots' popcounts, warp-uniform) +
        the flush lanes below l in chunk i; a non-flush request's rank = flushes + (its index - its flush rank). (the
        lane-consecutive form, _path_order_build_lanes: uncoalesced loads and a per-lane serial rank chain, 1.4..3x
        the start-up cost.)"""
        B = ctx["path_batch"]
        NK = self.path_cap // 32
        hist_len, sOrder = ctx["hist_len"], ctx["sPathOrder"]
        words = [Uint32(0) for _ in range(-(-NK // 32))]
        lane_base = hist_len.iterator.toint() + Int64(lane) * 4
        for c0 in cutlass.range_constexpr(0, NK, 32):
            values = []
            for i in cutlass.range_constexpr(c0, min(NK, c0 + 32)):
                request = i * 32 + lane
                values.append(ld_u32_if(lane_base, 128 * i, sel(request < B, 1, 0, Int32)))
            for j, hl in enumerate(values):
                i = c0 + j
                request = i * 32 + lane
                words[i // 32] = words[i // 32] | sel((request < B) & (hl >= flush_min), Uint32(1 << (i % 32)),
                                                      Uint32(0), Uint32)
        flushes = Int32(0)
        for word in words:
            flushes = flushes + Int32(cute.arch.popc(word))
        for d in (16, 8, 4, 2, 1):
            flushes = flushes + cute.arch.shuffle_sync_bfly(flushes, d)
        below = cute.arch.lanemask_lt()
        before = Int32(0)
        for i in cutlass.range_constexpr(NK):
            request = i * 32 + lane
            is_flush = ((words[i // 32] >> Uint32(i % 32)) & Uint32(1)) != Uint32(0)
            ballot = Uint32(cute.arch.vote_ballot_sync(is_flush))
            f_rank = before + Int32(cute.arch.popc(ballot & below))
            if request < B:
                sOrder[sel(is_flush, f_rank, flushes + request - f_rank, Int32)] = Int16(request)
            before = before + Int32(cute.arch.popc(ballot))
        cute.arch.sync_warp()

    def _path_groups(self, batch):
        """(G, NG) of the rolled build and the copy: G = min(32, path_cap / 32) chunks of 32 requests per pass (the
        pass's loads in flight; compile-time) and NG = ceil(ceil(B / 32) / G) passes (run-time B), or the
        compile-time 1 when the capacity is one pass (path_cap <= 1024)."""
        G = min(32, self.path_cap // 32)
        if self.path_cap // 32 <= G:
            return G, 1
        return G, (((batch + 31) >> 5) + (G - 1)) // G

    @cute.jit
    def _path_order_build_rolled(self, ctx, flush_min, lane):
        """(form "rolled") W0 (32 lanes), once per CTA: sPathOrder[rank] = request in a two-ended flush-first
        order: flush requests take ranks 0, 1, .., non-flush ones B - 1, B - 2, .. (each in request order; any
        bijection writes the same bytes, only the paths' grouping matters), so one pass needs no flush total. Lane l
        reads request 32 i + l (coalesced); a rolled loop over groups of G chunks (_path_groups; the group's loads in
        flight); per chunk one ballot, two popcounts and one store: bounded code and registers at any B. Packed table
        (path_packed): the low byte, and the high nibble OR-ed into sPathHi[rank >> 3] at bit 4 (rank & 7) by a
        CTA-scope shared atomic after a zero pass."""
        B = ctx["path_batch"]
        G, NG = self._path_groups(B)
        hist_len, sOrder = ctx["hist_len"], ctx["sPathOrder"]
        if cutlass.const_expr(self.path_packed):
            sHi = ctx["sPathHi"]
            NW = (B + 7) >> 3
            for w in cutlass.range_constexpr(0, self.path_cap // 8, 32):
                if w + lane < NW:
                    sHi[w + lane] = Uint32(0)
            cute.arch.sync_warp()
        below = cute.arch.lanemask_lt()
        f_before = Int32(0)
        n_before = Int32(0)
        for g in cutlass.range(NG, unroll=1):
            values = []
            group_base = hist_len.iterator.toint() + Int64(g * G * 32 + lane) * 4
            for j in cutlass.range_constexpr(G):
                request = (g * G + j) * 32 + lane
                values.append(ld_u32_if(group_base, 128 * j, sel(request < B, 1, 0, Int32)))
            for j in cutlass.range_constexpr(G):
                request = (g * G + j) * 32 + lane
                is_flush = (request < B) & (values[j] >= flush_min)
                ballot = Uint32(cute.arch.vote_ballot_sync(is_flush))
                mine = Int32(cute.arch.popc(ballot & below))
                rank = sel(is_flush, f_before + mine, B - 1 - n_before - (lane - mine), Int32)
                if request < B:
                    if cutlass.const_expr(self.path_packed):
                        sOrder[rank] = cutlass.Uint8(request & 255)
                        cute.arch.atomic_or(sHi.iterator + (rank >> 3),
                                            Uint32(request >> 8) << Uint32((rank & 7) * 4), scope="cta")
                    else:
                        sOrder[rank] = Int16(request)
                here = Int32(cute.arch.popc(ballot))
                f_before = f_before + here
                n_before = n_before + (32 - here)
        cute.arch.sync_warp()

    @cute.jit
    def _path_order_copy(self, ctx, lane):
        """ perm: W0 (32 lanes), once per CTA: the path-order table from the caller's work_table (int32 [B]
        flush-first permutation), coalesced, in rolled groups of G chunks (_path_groups). Packed table (above
        PATH_ORDER_MAX_BATCH): low bytes, and each 8-rank high-nibble word OR-reduced over its 8 lanes (shuffles; one
        STS by the group's first lane), no atomics."""
        B = ctx["path_batch"]
        G, NG = self._path_groups(B)
        table, sOrder = ctx["work_table"], ctx["sPathOrder"]
        sHi = ctx["sPathHi"] if self.path_packed else None
        for g in cutlass.range(NG, unroll=1):
            values = []
            for j in cutlass.range_constexpr(G):
                rank = (g * G + j) * 32 + lane
                value = Int32(0)
                if rank < B:
                    value = Int32(table[rank])
                values.append(value)
            for j in cutlass.range_constexpr(G):
                rank = (g * G + j) * 32 + lane
                if cutlass.const_expr(self.path_packed):
                    if rank < B:
                        sOrder[rank] = cutlass.Uint8(values[j] & Int32(255))
                    hi = sel(rank < B, ((values[j] >> 8) & Int32(15)) << ((rank & 7) * 4), Int32(0), Int32)
                    for d in (1, 2, 4):
                        hi = hi | cute.arch.shuffle_sync_bfly(hi, d)
                    if ((lane & 7) == 0) & (rank < B):
                        sHi[rank >> 3] = Uint32(hi)
                else:
                    if rank < B:
                        sOrder[rank] = Int16(values[j])
        cute.arch.sync_warp()

    def _path_order_item(self, ctx, index, lane):
        """(item, request) of grid index `index` in the flush-first request order: request sPathOrder[index // H] (one
        LDS; an unsigned divide by the constant H), head index % H. The exit sentinel ITEM_END (a failed CLC
        claim): (index, request of rank 0) (the claim reads no metadata for it). Every other index is the CTA's own or a
        CLC-claimed one, both < B H (the grid), so the live test compares with the constant ITEM_END, not the run-time
        item count."""
        H = self.heads
        live = index < ITEM_END
        idx = sel(live, index, Int32(0), Int32)
        rank = Int32(Uint32(idx) // Uint32(H))
        if cutlass.const_expr(self.path_packed):
            # packed table: low byte | high nibble << 8 (two LDS).
            request = Int32(ctx["sPathOrder"][rank]) | (
                ((Int32(ctx["sPathHi"][rank >> 3]) >> ((rank & 7) * 4)) & 15) << 8)
        else:
            request = Int32(ctx["sPathOrder"][rank])
        return sel(live, request * H + (idx - rank * H), index, Int32), request

    @cute.jit
    def _stage_kq_taps(self, ctx, head_idx, conv_line, conv_pos, lane):
        """C4, W0: the item's K / Q old tap rows into sTaps by 16-B cp.async (192 chunks, 6 per lane: chunk c = lane +
        32 k: tap r = c // 64, vector v = (c // 16) % 4, segment c % 16), then this lane's noinc arrival on
        taps_full. sTaps is single-buffered: a claimed item's taps are staged from _claim_finish or the late first
        claim, after W0's named barrier 1 sync of the current item, so they follow every math warp's tap reads of the
        current item (which precede its barrier-1 arrive). racecheck reports this write-after-read at fused T2;
        false positive, see _w0_issue_gram."""
        state_row_bytes = C_HEAD * self.heads * 2
        line_addr = ctx["conv_state"].iterator.toint() + Int64(conv_line) * self.conv_line_bytes
        tap_rows = self._conv_tap_rows(self._conv_row0_of(conv_pos))
        taps_base = ctx["sTaps"].iterator.toint()
        segment = lane % 16
        for k in cutlass.range_constexpr(6):
            r = k // 2
            vector = 2 * (k % 2) + lane // 16
            channel = self._kq_channel_base(head_idx, vector) + 8 * segment
            source = cute.make_ptr(Float16, line_addr + Int64(tap_rows[r]) * state_row_bytes + Int64(channel * 2),
                                   cute.AddressSpace.gmem, assumed_align=16)
            destination = cute.make_ptr(Float16, taps_base + 1024 * r + 256 * vector + 16 * segment,
                                        cute.AddressSpace.smem, assumed_align=16)
            self._cp_async16_ptr(destination, source)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_mbarrier_arrive_noinc(ctx["taps_full"])

    @cute.jit
    def _prefetch_next_conv_prefix(self, ctx, next_item, next_slot, conv_line, replay_pos, lane):
        """GdpStages._claim_next_item hook, fused_next_item_tap_l2_prefetch: W0 lanes 0..13 hint the claimed item's
        three old conv-state rows (its tap rows (row0 - 3 + i) mod R_c, row0 = `_conv_row0(replay_pos)`) into L2: lanes
        0..2 the 128-B V runs of updates 0..2, lanes 3..8 the two 128-B halves of K updates 0..2, lanes 9..10 Q's
        halves, lanes 11..13 the last channel of the last V / K run and of Q. With dense conv-state lines every run
        starts 128-B aligned, so each row's runs are covered; a line stride that is not a multiple of 128 B leaves the
        tail line of the first two V / K runs unhinted. No data, no completion: values never depend on it.
        (float8_e4m3fn kq_taps_smem): W0 stages the claimed live item's K / Q taps here (_stage_kq_taps)."""
        if cutlass.const_expr(self.kq_taps_smem):
            if next_slot >= self.live_min:
                self._stage_kq_taps(ctx, (next_item & Int32(0x0FFFFFFF)) % ctx["num_heads"], conv_line, replay_pos,
                                    lane)
        if cutlass.const_expr(self.fused_next_item_tap_l2_prefetch):
            if (next_slot >= self.live_min) & (lane < 14):
                H = self.heads
                if cutlass.const_expr(self.state_fp8):
                    # next_item >= 0 (masked as in _item_header): the unsigned remainder.
                    head_idx = (next_item & Int32(0x0FFFFFFF)) % ctx["num_heads"]
                else:
                    head_idx = next_item % ctx["num_heads"]
                q0 = q_run(head_idx, H)
                k_lane = lane - 3
                channel = sel(lane < 3, v_run(head_idx, lane, H),
                          sel(lane < 9, k_run(head_idx, k_lane >> 1, H) + (k_lane & 1) * 64,
                          sel(lane < 11, q0 + (lane - 9) * 64,
                          sel(lane == 11, v_run(head_idx, NU - 1, H) + DV - 1,
                          sel(lane == 12, k_run(head_idx, NU - 1, H) + DK - 1, q0 + DK - 1, Int32), Int32), Int32),
                              Int32), Int32)
                state_row_bytes = C_HEAD * H * 2
                line_addr = ctx["conv_state"].iterator.toint() + Int64(conv_line) * self.conv_line_bytes \
                    + Int64(channel * 2)
                for row in self._conv_tap_rows(self._conv_row0_of(replay_pos)):
                    address = line_addr + Int64(row) * state_row_bytes
                    cute.arch.prefetch(cute.make_ptr(BFloat16, address, cute.AddressSpace.gmem).llvm_ptr,
                                       cache_level="L2")

    # ------------------------------------------------------------------------------------------------------ kernel
    @cute.kernel
    def kernel(self, x: cute.Tensor, conv_weight: cute.Tensor, conv_state: cute.Tensor,
               conv_state_indices: cute.Tensor, bank_words: cute.Tensor, gate_logits: cute.Tensor,
               gate_params: cute.Tensor, state: cute.Tensor, state_indices: cute.Tensor, out: cute.Tensor,
               diagnostic_u: cute.Tensor, k_ring: cute.Tensor, u_ring: cute.Tensor, g_ring: cute.Tensor,
               hist_len: cute.Tensor, ring_start: cute.Tensor, valid_len: cute.Tensor, seed: cute.Tensor,
               scale: Float32, flush_min: Int32, tma_state_load: cpasync.TmaInfo, tma_state_store: cpasync.TmaInfo,
               tma_raw_k: cpasync.TmaInfo, tma_raw_q: cpasync.TmaInfo, tma_raw_v: cpasync.TmaInfo,
               tma_weights: cpasync.TmaInfo, tma_k_store: cpasync.TmaInfo, tiled_mma_r: cute.TiledMma,
               tiled_mma_h: cute.TiledMma, tiled_mma_fold: cute.TiledMma, tiled_mma_hist_gram: cute.TiledMma,
               tiled_mma_new_gram: cute.TiledMma, norm_z, norm_w, state_scale, tma_scale_load, k_scale,
               u_scale, work_table):
        """grid = items, CLC claims (module docstring): the item loop of gdp.py's CLC path with the conv in front
        (GdpStages.smem_conv). float8_e4m3fn: state_scale / k_scale / u_scale the row-scale pool tensors and
        tma_scale_load the scale row's TMA atom (None otherwise)."""
        if cutlass.const_expr(self.flush_min_ct is not None):
            flush_min = Int32(self.flush_min_ct)       # compile-time flush_min (knob fused_fp8_flush_min_ct)
        if cutlass.const_expr(self.cp_layout_pad):
            layout_pad(self.cp_layout_pad)        # bench-only code-placement knob; 0 = nothing
        tidx, _, _ = cute.arch.thread_idx()
        first_item, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(tidx // 32)
        num_heads = out.shape[2]
        # The item count B H: a run-time value (the grid; the last-wave test; the item loops' bounds are constants:
        # _loop_end). The choices that depend on it are the batch plan's (fused_batch_plan), made on the host.
        num_items = out.shape[0] * num_heads
        if cutlass.const_expr(self.state_fp8):
            num_items = Int32(cute.arch.grid_dim()[0])     # (out's extent is the static FP8_STATIC_BATCH)
        # CLC claims unless every item has its own resident CTA (one wave: the same loop, one item per CTA, no claim).
        use_clc = self._clc_enabled()
        loop_end = self._loop_end(use_clc)
        # Up to fused_prewait_history_max_waves waves (default 2) W0 issues the first item's history loads (old K,
        # checkpoint) before its PDL wait; above, only its checkpoint TMA (as gdp.py).
        history_before_wait = bool(self.batch_plan["history_before_wait"])
        # fused_prewait_history_on_math_warp (prewait_form): the first item's pre-wait old K is staged by math warp 2;
        # W0 issues the checkpoint TMA before its wait.
        prewait_form = self.fused_prewait_history_on_math_warp
        if cutlass.const_expr(prewait_form and not history_before_wait):
            prewait_form = False
        # T4 with masked-ring CLC stages old K before the CTA barrier and the checkpoint after it.
        # Reloading the slot shortens its live range. Both loads still precede W0's PDL wait.
        # fused_checkpoint_split: the same split wherever W0 has pre-wait history.
        split_checkpoint = ((bool(self.fused_checkpoint_split)
                             or (self.tokens == 4 and self.mask_conv_rows and use_clc))
                            and history_before_wait and not prewait_form)
        # fused_state_evict_first: EVICT_FIRST on the checkpoint TMAs ("waves": the replay GDP's rule, more than 2 and
        # at most EVICT_FIRST_WAVES waves).
        evict_first = bool(self.batch_plan["evict_first"])
        smem_plan = self._smem_plan()
        smem, sMailbox, item_retire, tmem_holding_buf = (smem_plan[n] for n in ("smem", "sMailbox", "item_retire",
                                                                                 "tmem_holding_buf"))
        r_done, clc_resp, clc_mbar = (smem_plan[n] for n in ("r_done", "clc_resp", "clc_mbar"))
        # v_full: the raw-V TMA (32 W0 lanes per active item, one with expect_tx).
        v_full = smem.allocate_array(Int64, 1)
        # weights_full: the K / Q conv weights' TMA into SC (one arrival + 4096 tx bytes per active item).
        weights_full = smem.allocate_array(Int64, 1)
        sx_ready = None
        if cutlass.const_expr(self.math_gram):
            # math_gram: sx_ready, the math warps' SX codes for math warp 2's S2T / new Gram (128 arrivals per
            # item).
            sx_ready = smem.allocate_array(Int64, 1)
        # sRawV: the item's raw V rows 3t + u (BF16, 24 x 64; W0's TMA, SWIZZLE_128B, so 1024-B aligned; last, so
        # its alignment pad is all that is added: the CTA stays at 56 KB, 4 per SM).
        sRawV = smem.allocate_tensor(BFloat16, cute.make_layout((NU * 8, DV), stride=(DV, 1)), byte_alignment=1024)
        taps_full = None
        sTaps = None
        if cutlass.const_expr(self.kq_taps_smem):
            # C4: the item's K / Q old tap rows (row r at 1024 r, SX row vector v at 256 v, 16 B per 8 channels) and
            # their cp.async completion (32 W0 noinc arrivals per live item).
            taps_full = smem.allocate_array(Int64, 1)
            sTaps = smem.allocate_tensor(Uint32, cute.make_layout(self.KQ_TAPS_BYTES // 4), byte_alignment=128)
        # (8-token size at every T: rows 3t + u of tokens t < T are written.)
        if cutlass.const_expr(self.path_order):
            # fused_fp8_path_order: the flush-first request order (int16 per request), last so no other buffer moves;
            # sized at the plan's capacity path_cap (>= B; PATH_ORDER_MAX_BATCH = 3,584 keeps the CTA within
            # SMEM_CTA4_CEILING, 4 per SM).
            if cutlass.const_expr(self.path_packed):
                # packed table: low bytes, then the high nibbles (8 per word).
                sPathOrder = smem.allocate_tensor(cutlass.Uint8, cute.make_layout(self.path_cap), byte_alignment=16)
                sPathHi = smem.allocate_tensor(Uint32, cute.make_layout(-(-self.path_cap // 8)), byte_alignment=16)
            else:
                sPathOrder = smem.allocate_tensor(Int16, cute.make_layout(self.path_cap), byte_alignment=16)
        u_xpose_tail = None
        if cutlass.const_expr(self.state_fp8 and not self.compact_panel and self.FP8_U_TRANSPOSE
                              and self.fp8_sep_forms and not self.fp8_u_item_scale):
            # (fused): the transpose-first U quantizer needs a 2,432-B tail buffer (warp 3's rows + the amax
            # table; warps 0..2 use UW). Plan + appends end at 50,176 B before the path table (sRawV's 1024-B
            # alignment); taken only while the table leaves room under SMEM_CTA4_CEILING.
            table_bytes = 0
            if cutlass.const_expr(self.path_order):
                table_bytes = self._path_table_bytes()
            if cutlass.const_expr(self.FP8_FUSED_PLAN_END + table_bytes + 128 + 2432 <= SMEM_CTA4_CEILING):
                u_xpose_tail = smem.allocate(2432, byte_alignment=128)
                self._fused_u_xpose = True
        sGateIn = None
        gate_in_full = None
        if cutlass.const_expr(self.gate_in_ahead):
            # fused_fp8_gate_in_ahead: the next item's gate inputs (GATE_IN_* word offsets) and their cp.async
            # completion barrier, appended last (no other buffer moves).
            sGateIn = smem.allocate_tensor(Float32, cute.make_layout(self.GATE_IN_WORDS), byte_alignment=16)
            gate_in_full = smem.allocate_array(Int64, 1)
        if cutlass.const_expr(self.state_fp8 and self.fused_fp8_gram_mma_local):
            tiled_mma_new_gram = self._fp8_new_gram_mma()      # (knob fused_fp8_gram_mma_local)
        ctx = dict(smem_plan, x=x, conv_weight=conv_weight, conv_state=conv_state, scale=scale,
                   gate_logits=gate_logits, gate_params=gate_params, out=out, diagnostic_u=diagnostic_u, k_ring=k_ring,
                   u_ring=u_ring, g_ring=g_ring, seed=seed, tma_state_load=tma_state_load,
                   tma_state_store=tma_state_store, tma_raw_k=tma_raw_k, tma_raw_q=tma_raw_q, tma_raw_v=tma_raw_v,
                   tma_weights=tma_weights, tma_k_store=tma_k_store, tiled_mma_r=tiled_mma_r, tiled_mma_h=tiled_mma_h,
                   tiled_mma_fold=tiled_mma_fold, tiled_mma_hist_gram=tiled_mma_hist_gram,
                   tiled_mma_new_gram=tiled_mma_new_gram, state_indices=state_indices, hist_len=hist_len,
                   ring_start=ring_start, valid_len=valid_len, conv_state_indices=conv_state_indices,
                   bank_words=bank_words, num_items=num_items, num_heads=num_heads, sRawV=sRawV, v_full=v_full,
                   weights_full=weights_full, flush_min=flush_min, sx_ready=sx_ready)
        if cutlass.const_expr(u_xpose_tail is not None):
            ctx["u_xpose_tail"] = u_xpose_tail
        if cutlass.const_expr(self.gate_in_ahead):
            ctx["sGateIn"] = sGateIn
            ctx["gate_in_full"] = gate_in_full
        if cutlass.const_expr(self.kq_taps_smem):
            ctx["taps_full"] = taps_full
            ctx["sTaps"] = sTaps
        if cutlass.const_expr(self.path_order):
            # the request count B (run-time) and its table
            ctx["path_batch"] = Int32(Uint32(num_items) // Uint32(self.heads))
            ctx["sPathOrder"] = sPathOrder
            if cutlass.const_expr(self.path_packed):
                ctx["sPathHi"] = sPathHi
        if cutlass.const_expr(self.work_table is not None):
            ctx["work_table"] = work_table
        # the item a CTA starts with is mapped (path order or work-table record), mailbox word 5 of buffer 0.
        first_mapped = self.path_order or self.work_table in REC_FORMS
        if cutlass.const_expr(self.state_narrowed):
            ctx["state"] = state
        if cutlass.const_expr(self.state_fp8):
            ctx["state_scale"], ctx["tma_scale_load"] = state_scale, tma_scale_load
            ctx["k_scale"], ctx["u_scale"] = k_scale, u_scale
            # the U-scale address delta, once per CTA (FP8_U_SCALE_FROM_RING).
            ctx["u_scale_delta"] = self._fp8_u_scale_delta(ctx)
        if cutlass.const_expr(self.gated_norm_eps is not None):
            ctx["norm_z"], ctx["norm_w"] = norm_z, norm_w
        if cutlass.const_expr(evict_first):
            ctx["evict_first"] = True
        if warp_idx == 1:
            cute.arch.alloc_tmem(128, tmem_holding_buf)
            cute.arch.relinquish_tmem_alloc_permit()
        if warp_idx == 0:
            if cutlass.const_expr(self.path_order and self.work_table == "perm"):
                # perm: the caller's order copied into the table (int16, or packed above 3584 requests).
                self._path_order_copy(ctx, tidx % 32)
                first_item, _ = self._path_order_item(ctx, first_item, tidx % 32)
                if tidx == 0:
                    sMailbox[5, 0] = first_item
            elif cutlass.const_expr(self.path_order):
                # The flush-first request order (metadata only, before the PDL wait), then this CTA's first item.
                # (the plan's build form: fused_fp8_path_plan)
                if cutlass.const_expr(self.path_build == "rolled"):
                    self._path_order_build_rolled(ctx, flush_min, tidx % 32)
                elif cutlass.const_expr(self.path_build == "lanes"):
                    self._path_order_build_lanes(ctx, flush_min, tidx % 32)
                else:
                    self._path_order_build(ctx, flush_min, tidx % 32)
                first_item, _ = self._path_order_item(ctx, first_item, tidx % 32)
                if tidx == 0:
                    sMailbox[5, 0] = first_item
            if cutlass.const_expr(self.work_table in REC_FORMS):
                # rec: the first item and its mailbox words from the caller's record of rank blockIdx // H.
                first_item, first_rec = self._wt_map(ctx, first_item)
                if tidx == 0:
                    sMailbox[5, 0] = first_item
                first_slot = first_rec[1]
                first_hist_len = first_rec[2] & Int32(0xFFFF)
                first_base = first_rec[3]
                first_valid_len = first_rec[2] >> 16
                first_conv_line = first_rec[4]
                first_pos = self._wt_conv_word(first_rec[5])
            else:
                first_batch = first_item // num_heads
                first_slot = Int32(state_indices[first_batch])
                first_hist_len = Int32(hist_len[first_batch])
                first_base = Int32(ring_start[first_batch])
                first_valid_len = Int32(valid_len[first_batch])
                first_conv_line = Int32(conv_state_indices[first_batch])
                first_pos = self._conv_mailbox_word(first_base + first_hist_len)
                if cutlass.const_expr(self.banked):
                    # banked: the bank_words slot carries the bank words; the stages take the history origin.
                    first_base = self._ring_origin(Int32(bank_words[first_batch]))
                else:
                    first_base = self._ring_cursor(first_base)
            # Every TMA descriptor W0 uses, prefetched once per CTA (prefetch.tensormap: kernel parameters, no data).
            for tma in (tma_state_load, tma_state_store, tma_raw_k, tma_raw_q, tma_raw_v, tma_weights, tma_k_store):
                cpasync.prefetch_descriptor(tma.atom)
            if cutlass.const_expr(self.state_fp8):
                cpasync.prefetch_descriptor(tma_scale_load.atom)
            with cute.arch.elect_one():
                # x_full: the raw-X TMA (32 W0 lanes per item, one with expect_tx).
                self._init_barriers(smem_plan, 32, use_clc)
                cute.arch.mbarrier_init(weights_full, 1)
                cute.arch.mbarrier_init(v_full, 32)
                if cutlass.const_expr(self.gate_in_ahead):
                    # gate_in_full: W0's 32 cp.async noinc arrivals per live item (_gate_in_issue).
                    cute.arch.mbarrier_init(gate_in_full, 32)
                if cutlass.const_expr(self.kq_taps_smem):
                    cute.arch.mbarrier_init(taps_full, 32)
                if cutlass.const_expr(self.math_gram):
                    cute.arch.mbarrier_init(sx_ready, 128)
                if cutlass.const_expr(self._v_flush_order() in ("v_free", "v_free_kq")):
                    # "v_free" / "v_free_kq": r_done[0] (otherwise never initialized), W1's 32 lanes per live flush
                    # item.
                    cute.arch.mbarrier_init(r_done[0], 32)
                cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(self.fused_first_item_early):
                # The first item's conv weights (not a layer output) before the PDL wait.
                cute.arch.sync_warp()
                if first_slot >= self.live_min:
                    self._issue_conv_weights(ctx, first_item % num_heads)
            if cutlass.const_expr(prewait_form):
                cute.arch.sync_warp()
                # Only the checkpoint TMA here; math warp 2 stages old K after the barrier, W0 waits after it.
                if first_slot >= self.live_min:
                    self._w0_loads(ctx, False, first_item % num_heads, first_slot, Int32(0), Int32(0), tidx % 32,
                                   False, True)
            elif cutlass.const_expr(history_before_wait):
                # The first item's old K and checkpoint before W0's griddepcontrol.wait (neither is a layer output).
                cute.arch.sync_warp()
                if first_slot >= self.live_min:
                    self._w0_loads(ctx, self._phase_flag(first_hist_len, flush_min), first_item % num_heads, first_slot, first_base,
                                   first_hist_len, tidx % 32, split_checkpoint)
                if cutlass.const_expr(self.pdl and not split_checkpoint):
                    cute.arch.griddepcontrol_wait()
            if tidx == 0:
                sMailbox[MB_SLOT, 0] = first_slot
                sMailbox[MB_HIST_LEN, 0] = first_hist_len
                sMailbox[MB_BASE, 0] = first_base
                sMailbox[MB_VALID_LEN, 0] = first_valid_len
                sMailbox[MB_OPAQUE_ZERO, 0] = Int32(0)
                sMailbox[MB_OPAQUE_ZERO, 1] = Int32(0)
                sMailbox[MB_CONV_LINE, 0] = first_conv_line
                sMailbox[MB_REPLAY_POS, 0] = first_pos
        if cutlass.const_expr(self.tokens < 8):
            if warp_idx >= 2:
                self._zero_dead_x_rows(smem_plan["sX_rows"], smem_plan["sX_rows_layout"], tidx - 64)
                if cutlass.const_expr(self.state_fp8 and not self._kq_pair_folded()):
                    # float8_e4m3fn: the dead rows' scales stay +0 (the conv writes only rows of tokens < T); W0's panel
                    # reads every source row's scale. (not with the pair scale folded: sXScale is dead.)
                    if tidx - 64 < 32:
                        sXScale0 = smem_plan["sXScale"]
                        sXScale0[tidx - 64] = Float32(0.0)
        cute.arch.barrier()
        if cutlass.const_expr(first_mapped):
            # Every role's first item: W0's mapped one (mailbox word 5 of buffer 0, read before any claim rewrites it:
            # the first claim writes buffer 1, the second one only after the first item's retire).
            first_item = sMailbox[MB_NEXT_ITEM, 0]
        # Loop cursor = item << 3 | phase bits, as gdp.py (bit0: active items, bit1: flush items, bit2: mailbox buffer).
        if warp_idx == 0:
            if cutlass.const_expr(prewait_form):
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(not history_before_wait or split_checkpoint):
                # Only the first checkpoint remains to issue before W0's PDL wait. Its _w0_item skips it.
                first_state_slot = sMailbox[MB_SLOT, 0]
                if first_state_slot >= self.live_min:
                    if cutlass.const_expr(self.fused_fp8_history_prewait and self.state_fp8 and use_clc
                                          and not history_before_wait):
                        # fused_fp8_history_prewait: old K too; mailbox words 1 / 2 = item 0's P and history origin.
                        # Only above fused_prewait_history_max_waves waves: on the split-checkpoint path
                        # (history_before_wait) W0 staged old K before the barrier already, and a second staging
                        # would arrive twice on old_k_ready (two phases: W1's first wait then never completes).
                        self._w0_loads(ctx, self._phase_flag(sMailbox[MB_HIST_LEN, 0], flush_min), first_item % num_heads,
                                       first_state_slot, sMailbox[MB_BASE, 0], sMailbox[MB_HIST_LEN, 0], tidx % 32)
                    else:
                        self._w0_loads(ctx, False, first_item % num_heads, first_state_slot, Int32(0), Int32(0),
                                       tidx % 32, False, True)
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.fused_first_item_early):
                if sMailbox[MB_SLOT, 0] >= self.live_min:
                    self._issue_raw_x(ctx, first_item // num_heads, first_item % num_heads, tidx % 32)
            if cutlass.const_expr(self.kq_taps_smem):
                # C4: the first item's taps (later items' at their claim, _prefetch_next_conv_prefix).
                cute.arch.sync_warp()
                if sMailbox[MB_SLOT, 0] >= self.live_min:
                    self._stage_kq_taps(ctx, first_item % num_heads, sMailbox[MB_CONV_LINE, 0],
                                        sMailbox[MB_REPLAY_POS, 0], tidx % 32)
            cursor = first_item << 3
            if cutlass.const_expr(self.gate_in_ahead):
                # fused_fp8_gate_in_ahead: the first item's gate inputs (after W0's PDL wait above).
                if sMailbox[MB_SLOT, 0] >= self.live_min:
                    self._gate_in_issue(ctx, first_item, sMailbox[MB_SLOT, 0], sMailbox[MB_HIST_LEN, 0],
                                        sMailbox[MB_BASE, 0], tidx % 32)
            previous_active = Boolean(False)
            # (_v_tma_flush_guard): the previous item was a live flush item (its V conv, W1, may still read sRawV).
            previous_flush = Boolean(False)
            clc_phase = Int32(0)
            for phase_path in self._phase_paths("w0"):
                while self._phase_loop_cond(sMailbox, cursor, loop_end, flush_min, phase_path):
                    (mailbox_buf, item, head_idx, batch_idx, slot, item_hist_len, item_base, item_valid_len, tid,
                     opaque_zero, conv_line, pos) = self._item_header(sMailbox, cursor, num_heads)
                    self._maybe_launch_dependents(item, num_items)
                    lane = tid % 32
                    flush = self._phase_flag(item_hist_len, flush_min, phase_path)
                    # float8_e4m3fn (fused_fp8_w0_gate_early): the item's gate-input loads (registers only: the b / a
                    # logits, A_log / dt_bias and the history g value) issue here, ahead of the previous item's r_done[1]
                    # wait and the retire, so their latency overlaps those waits. They read only kernel inputs (after
                    # W0's PDL wait) and touch no SMEM; the uses below are unchanged.
                    # Not with fused_gate_tables_on_math_warp (W0 then loads only the b logits; measured +0.34 % at T4 B512).
                    pf_gate = self.state_fp8 and self.fused_fp8_w0_gate_early and not self.fused_gate_tables_on_math_warp
                    if cutlass.const_expr(pf_gate):
                        gate_inputs = self._w0_gate_loads(ctx, batch_idx, head_idx, slot, item_hist_len, item_base, lane)
                    if cursor != first_item << 3:
                        if previous_active:
                            # SX's last reader of the previous item is R (r_done[1]; the math warps' conv fences its SX
                            # code writes before its named-barrier-1 arrive, and R follows the new Gram's completion on
                            # every path). sRawV's reader (W1's V conv) precedes r_done[1] only where W1 issues R: not on
                            # math_flush_issue flush items, where math warp 2 commits it (_v_tma_flush_guard / FP8_V_FLUSH_ORDER order
                            # those). No proxy fence here: the early TMAs overwrite bytes that
                            # were only read by generic loads, which need no fence before an async-proxy write; a generic
                            # SX / sRawV write by W0 would need one.
                            cute.arch.mbarrier_wait(r_done[1], (cursor & 1) ^ 1)
                            U.fence_after_sync()
                    # The previous item's checkpoint store and K-ring TMA store have read SS / SX.
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                    # float8_e4m3fn (fused_fp8_v_tma_after_retire): the raw-V TMA goes after the retire (W0 reaches the
                    # retire sooner; measured -0.33 / -0.24 % at T8 B64 / B512, tie at T4); the K / Q rows stay ahead.
                    v_late = self.state_fp8 and self.fused_fp8_v_tma_after_retire
                    # fused_fp8_kq_tma_after_retire (knob): the raw K / Q TMA after the retire too.
                    kq_late = self.state_fp8 and self.fused_fp8_kq_tma_after_retire
                    early_part = ("all", "kq", "v", None)[int(v_late) + 2 * int(kq_late)]
                    late_part = (None, "v", "kq", "all")[int(v_late) + 2 * int(kq_late)]
                    # (_v_tma_flush_guard): an early raw-V TMA only after a non-flush (or padding) item; after a live
                    # flush item it goes after the retire (v_after_flush).
                    v_guard = self._v_flush_order() == "retire"
                    v_after_flush = False
                    if cutlass.const_expr(v_guard):
                        early_part = {"all": "kq", "v": None}[early_part]
                        v_after_flush = True
                    # "v_free_kq": the early K / Q TMA first; the V TMA below, after the r_done[0] wait.
                    v_free_kq = self._v_flush_order() == "v_free_kq" and early_part == "all"
                    if cutlass.const_expr(v_free_kq):
                        early_part = "kq"
                    if cutlass.const_expr(self._v_flush_order() == "v_free"):
                        # "v_free": after a live flush item, W1's V conv of it (r_done[0], one completion per live
                        # flush item: parity = that item's flush parity, cursor bit 1 before its toggle).
                        if previous_flush:
                            cute.arch.mbarrier_wait(r_done[0], ((cursor >> 1) & 1) ^ 1)
                    if cutlass.const_expr(early_part is not None):
                        if slot >= self.live_min:
                            self._w0_issue_item(ctx, cursor, first_item, batch_idx, head_idx, lane, early_part)
                    if cutlass.const_expr(v_free_kq):
                        # "v_free_kq": after a live flush item, W1's V conv of it (r_done[0], parity as "v_free").
                        if previous_flush:
                            cute.arch.mbarrier_wait(r_done[0], ((cursor >> 1) & 1) ^ 1)
                        if slot >= self.live_min:
                            self._w0_issue_item(ctx, cursor, first_item, batch_idx, head_idx, lane, "v")
                    if cutlass.const_expr(v_after_flush):
                        if (slot >= self.live_min) & (previous_flush == Boolean(False)):
                            self._w0_issue_item(ctx, cursor, first_item, batch_idx, head_idx, lane, "v")
                    if cursor != first_item << 3:
                        # The retire: the previous solve has read the W0-written tables, SC and the panel, which this item
                        # rewrites; only the raw-X / raw-V TMAs above go ahead of it.
                        self._retire_item(item_retire, ((cursor >> 2) & 1) ^ 1)
                    if cutlass.const_expr(v_after_flush):
                        # After a live flush item: W1 reads sRawV in its V conv until the end of that item, unordered with
                        # r_done[1] (math warp 2 issues the flush R, math_flush_issue); the retire orders it. (The first
                        # item has no previous item: previous_flush is False.)
                        if (slot >= self.live_min) & previous_flush:
                            self._issue_raw_x(ctx, batch_idx, head_idx, lane, "v")
                    if cutlass.const_expr(late_part is not None):
                        if slot >= self.live_min:
                            self._w0_issue_item(ctx, cursor, first_item, batch_idx, head_idx, lane, late_part)
                    if cutlass.const_expr(pf_gate):
                        if slot >= self.live_min:
                            self._w0_issue_item(ctx, cursor, first_item, batch_idx, head_idx, lane, "weights")
                    else:
                        # The gate inputs, read once the item is retired (and the item's conv weights).
                        gate_inputs = self._w0_gate_loads(ctx, batch_idx, head_idx, slot, item_hist_len, item_base,
                                                          lane, (cursor, first_item))
                    # Lane 0 asks the scheduler to cancel one not-yet-launched CTA (its blockIdx becomes this CTA's next
                    # item); _claim_next_item reads the response mid-item.
                    if cutlass.const_expr(use_clc):
                        if lane == 0:
                            cute.arch.mbarrier_arrive_and_expect_tx(clc_mbar, 16)
                            cute.arch.issue_clc_query(clc_mbar, clc_resp, multicast=False)
                    next_slot = Int32(-1)
                    next_hist_len = Int32(0)
                    next_base = Int32(0)
                    next_valid_len = Int32(0)
                    if slot >= self.live_min:
                        phase = cursor & 1
                        flush_phase = (cursor >> 1) & 1
                        if cutlass.const_expr(prewait_form):
                            # The first item's checkpoint TMA (W0) and old K (math warp 2) went before the wait.
                            is_first = cursor == first_item << 3
                            if cutlass.const_expr(use_clc):
                                next_slot, next_hist_len, next_base, next_valid_len = self._w0_item(
                                    ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len, item_valid_len, lane,
                                    phase, flush_phase, True, clc_phase, mailbox_buf, defer_store_wait=True,
                                    history_issued=is_first, state_issued=is_first, opaque_zero=opaque_zero,
                                    gate_inputs=gate_inputs)
                            else:
                                self._w0_item(ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len,
                                              item_valid_len, lane, phase, flush_phase, defer_store_wait=True,
                                              history_issued=is_first, state_issued=is_first,
                                              opaque_zero=opaque_zero, gate_inputs=gate_inputs)
                        elif cutlass.const_expr(not use_clc and history_before_wait):
                            # One item per CTA: nothing follows (the next item, item + grid, does not exist).
                            self._w0_item(ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len, item_valid_len,
                                          lane, phase, flush_phase, defer_store_wait=True,
                                          history_issued=cursor == first_item << 3, opaque_zero=opaque_zero,
                                          gate_inputs=gate_inputs)
                        elif cutlass.const_expr(not use_clc):
                            # fused_prewait_history_max_waves = 0 at one wave: only the checkpoint TMA went before the wait.
                            self._w0_item(ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len, item_valid_len,
                                          lane, phase, flush_phase, defer_store_wait=True,
                                          state_issued=cursor == first_item << 3, opaque_zero=opaque_zero,
                                          gate_inputs=gate_inputs)
                        elif cutlass.const_expr(history_before_wait):
                            next_slot, next_hist_len, next_base, next_valid_len = self._w0_item(
                                ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len, item_valid_len, lane,
                                phase, flush_phase, True, clc_phase, mailbox_buf, defer_store_wait=True,
                                history_issued=cursor == first_item << 3, opaque_zero=opaque_zero,
                                gate_inputs=gate_inputs)
                        else:
                            # (fused_fp8_history_prewait: the first item's old K went before the wait too.)
                            next_slot, next_hist_len, next_base, next_valid_len = self._w0_item(
                                ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len, item_valid_len, lane,
                                phase, flush_phase, True, clc_phase, mailbox_buf, defer_store_wait=True,
                                state_issued=cursor == first_item << 3, opaque_zero=opaque_zero,
                                gate_inputs=gate_inputs,
                                history_issued=(cursor == first_item << 3)
                                if self.fused_fp8_history_prewait and self.state_fp8 else None)
                    else:
                        if cutlass.const_expr(use_clc):
                            next_slot, next_hist_len, next_base, next_valid_len = self._claim_next_item(ctx, clc_phase,
                                                                                                        lane, mailbox_buf)
                    if lane == 0:
                        self._publish_next(sMailbox, 1 - mailbox_buf, next_slot, next_hist_len, next_base, next_valid_len)
                        self._publish_cursor(sMailbox, cursor, mailbox_buf, slot, flush, use_clc)
                    # Orders lane 0's mailbox stores before the other W0 lanes read them.
                    cute.arch.sync_warp()
                    previous_active = slot >= self.live_min
                    if cutlass.const_expr(self._v_flush_order() in ("retire", "v_free", "v_free_kq")):
                        previous_flush = flush & (slot >= self.live_min)
                    cursor = self._next_cursor(sMailbox, cursor, mailbox_buf, slot, flush, use_clc)
                    if cutlass.const_expr(self.gate_in_ahead):
                        # fused_fp8_gate_in_ahead: the claimed item's gate inputs (live items only: gate_in_full
                        # completes once per live item, the math warps' phase). This item's panel acquired its
                        # gate_tables_ready, so the table warp has read sGateIn (write-after-read).
                        if next_slot >= self.live_min:
                            self._gate_in_issue(ctx, cursor >> 3, next_slot, next_hist_len, next_base, lane)
                    clc_phase = clc_phase ^ Int32(1)
            self._launch_dependents_at("last_store")
            self._retire_item(item_retire, ((cursor >> 2) & 1) ^ 1)
            self._launch_dependents_at("last_end")
            # The last checkpoint / K-ring stores' global writes complete, once per CTA.
            cute.arch.cp_async_bulk_wait_group(0)
        elif warp_idx == 1:
            # W1 reads layer outputs (x, into the V home) only after its PDL wait.
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            cursor = first_item << 3
            for phase_path in self._phase_paths("w1"):
                while self._phase_loop_cond(sMailbox, cursor, loop_end, flush_min, phase_path):
                    (mailbox_buf, item, head_idx, batch_idx, slot, item_hist_len, item_base, item_valid_len, tid,
                     opaque_zero, conv_line, pos) = self._item_header(sMailbox, cursor, num_heads)
                    flush = self._phase_flag(item_hist_len, flush_min, phase_path)
                    if slot >= self.live_min:
                        phase = cursor & 1
                        flush_phase = (cursor >> 1) & 1
                        self._w1_item(ctx, flush, batch_idx, head_idx, slot, item_valid_len, tid % 32, opaque_zero,
                                      item_base, item_hist_len, phase, flush_phase, self._gram_c_free_phase(cursor),
                                      (conv_line, pos, phase))
                    self._retire_item(item_retire, (cursor >> 2) & 1, False)
                    cursor = self._next_cursor(sMailbox, cursor, mailbox_buf, slot, flush, use_clc)
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_holding_buf), 128)
        else:
            if cutlass.const_expr(prewait_form):
                # fused_prewait_history_on_math_warp: math warp 2 stages the first item's old K (not a layer output)
                # before its PDL wait, as W0 would (32 lanes, cp.async, old_k_ready's 32 noinc arrivals; W1 / W0 acquire
                # it with old_k_ready + fence.proxy.async as for W0's staging). SKT is untouched before the first item.
                if warp_idx == 2:
                    staged_slot = sMailbox[MB_SLOT, 0]
                    if staged_slot >= self.live_min:
                        self._w0_loads(ctx, self._phase_flag(sMailbox[MB_HIST_LEN, 0], flush_min), first_item % num_heads, staged_slot,
                                       sMailbox[MB_BASE, 0], sMailbox[MB_HIST_LEN, 0], tidx % 32, True)
            # The math warps read layer outputs (x, through SX) only after their PDL wait.
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            # the K / Q conv's lane-constant addresses, once per CTA (a plain %tid.x read:
            # loop-invariant).
            conv_extra = ()
            if cutlass.const_expr(self._kq_lane_hoist()):
                conv_extra = (self._kq_lane_words(ctx, tidx),)
            tmem_base_pre = None
            if cutlass.const_expr(self._glue_tmem_hoist()):
                # the TMEM base once per CTA (W1's alloc wrote it before the CTA barrier).
                tmem_base_pre = tmem_holding_buf[0]
            cursor = first_item << 3
            # CLC launches (sm_100a builds): the SR seed word once per CTA (after the PDL wait above), not per flush
            # item. One-wave launches keep the per-item load (measured slower with the preload).
            seed_word = Uint32(seed[0]) if cutlass.const_expr(self.sr_seed_preload() and use_clc) else None
            for phase_path in self._phase_paths("math"):
                while self._phase_loop_cond(sMailbox, cursor, loop_end, flush_min, phase_path):
                    (mailbox_buf, item, head_idx, batch_idx, slot, item_hist_len, item_base, item_valid_len, tid,
                     opaque_zero, conv_line, pos) = self._item_header(sMailbox, cursor, num_heads)
                    flush = self._phase_flag(item_hist_len, flush_min, phase_path)
                    # float8_e4m3fn U ring, compact panel (gdp.py's loop): a live item retires inside _math_item
                    # (_fp8_u_tail), before its U quantization; the loop retires only padding items.
                    retire_inside = self.state_fp8 and self.compact_panel
                    if slot >= self.live_min:
                        phase = cursor & 1
                        if cutlass.const_expr(retire_inside):
                            self._math_item(ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len,
                                            item_valid_len, tid, phase, (cursor >> 1) & 1, (conv_line, pos) + conv_extra,
                                            retire=(item_retire, (cursor >> 2) & 1), tmem_base_pre=tmem_base_pre)
                        elif cutlass.const_expr(self.state_fp8):
                            self._math_item(ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len,
                                            item_valid_len, tid, phase, (cursor >> 1) & 1, (conv_line, pos),
                                            tmem_base_pre=tmem_base_pre)
                        else:
                            # flush_parity_at_wait (always on here): the flush-count parity comes from the cursor at its
                            # waits.
                            self._math_item(ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len,
                                            item_valid_len, tid, phase, None, (conv_line, pos), seed_word=seed_word,
                                            cursor=cursor)
                    else:
                        if cutlass.const_expr(self.zero_inactive_out):
                            # A padding item's output rows are stored as +0.
                            self._zero_out_rows(out, batch_idx, head_idx, tid % 128)
                        if cutlass.const_expr(retire_inside):
                            self._retire_item(item_retire, (cursor >> 2) & 1, False)
                    if cutlass.const_expr(not retire_inside):
                        self._retire_item(item_retire, (cursor >> 2) & 1, False)
                    if cutlass.const_expr(not use_clc and self.math_single_item):
                        cursor = Int32(loop_end + 4)
                    else:
                        cursor = self._next_cursor(sMailbox, cursor, mailbox_buf, slot, flush, use_clc)


class FusedThenNorm:
    """The fused kernel, then the standalone gated norm (gated_norm.GatedNormKernel, the "standalone" placement) on its
    out rows, from one host function (the norm always launched as the fused kernel's PDL dependent)."""

    def __init__(self, fused_kernel, norm_kernel):
        self.fused_kernel, self.norm_kernel = fused_kernel, norm_kernel
        self.ptxas_options = fused_kernel.ptxas_options     # one compile: the fused kernel's options apply to both

    @cute.jit
    def __call__(self, x, conv_weight, conv_state, conv_state_indices, bank_words, gate_logits, gate_params, state,
                 state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len, ring_start, valid_len, seed,
                 scale: Float32, flush_min: Int32, stream, norm_z, norm_w):
        self._launch(x, conv_weight, conv_state, conv_state_indices, bank_words, gate_logits, gate_params, state,
                     state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len, ring_start, valid_len, seed,
                     scale, flush_min, stream, norm_z, norm_w)

    @cute.jit
    def _launch(self, x, conv_weight, conv_state, conv_state_indices, bank_words, gate_logits, gate_params, state,
                state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len, ring_start, valid_len, seed,
                scale: Float32, flush_min: Int32, stream, norm_z, norm_w, state_scale=None, k_scale=None, u_scale=None,
                work_table=None):
        """__call__'s body; FP8 builds (Fp8FusedEntry) also pass the row scales and the work table."""
        if cutlass.const_expr(state_scale is not None):
            self.fused_kernel._launch(x, conv_weight, conv_state, conv_state_indices, bank_words, gate_logits,
                                      gate_params, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring,
                                      hist_len, ring_start, valid_len, seed, scale, flush_min, stream, None, None,
                                      state_scale, k_scale, u_scale, work_table)
        else:
            self.fused_kernel(x, conv_weight, conv_state, conv_state_indices, bank_words, gate_logits, gate_params,
                              state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len, ring_start,
                              valid_len, seed, scale, flush_min, stream)
        self.norm_kernel(out, norm_z, norm_w, valid_len, state_indices, stream)


# The fused kernel's batch plan (GdpStages.batch_plan): every build choice that depends on the item count B H.
BATCH_PLAN_FIELDS = ("clc", "evict_first", "history_before_wait", "unified_staging", "wide_rows", "z_l2_prefetch")


def fused_batch_plan(items, slots, tokens, knobs=(), norm_impl=None, wide=(), fp8=None):
    """The fused kernel's B-derived build choices for a launch of `items` = B H items on a device with `slots` resident
    CTA slots (host.resident_slots), as ((name, value), ...) sorted (BATCH_PLAN_FIELDS): a compile-key part like the
    knobs, so the compiled code takes B as a run-time value and launches whose plans (and everything else) agree share
    one build. knobs: the launch's tuning knobs ((name, value), ...); norm_impl: the epilogue norm's implementation,
    or None (no epilogue norm); wide: host.wide_rows of out, diagnostic_u, z and gate_logits (the in_proj row pitch
    makes the gate-logit view span >= 2^31 elements at large B; its row offsets then take 64 bits).
      clc                  items > slots: CLC claims (else one item per CTA)
      history_before_wait  items <= fused_prewait_history_max_waves x slots: W0's pre-wait old K (module docstring, PDL)
      evict_first          fused_state_evict_first "always", or "waves" and 2 x slots < items <= EVICT_FIRST_WAVES x slots
      z_l2_prefetch        T8, epilogue_lanes norm, items >= Z_L2_MIN_ITEMS
      unified_staging      the unified history staging (GdpStages.unified_staging) and items > SMs
      wide_rows            the batch tensors spanning >= 2^31 elements (ops.wide_index)
    fp8: None (16-bit state), or dict(heads=H, work_table=the caller's table form or None) for a float8_e4m3fn state,
    whose plan adds the path order's fields (FP8_BATCH_PLAN_FIELDS, fused_fp8_path_plan)."""
    assert 0 < items < ITEM_END, "item count out of the item loops' range (gdp_stages.ITEM_END)"
    k = dict(knobs)

    def knob(name):
        return k.get(name, getattr(FusedConvGdpKernel, name))

    unified = tokens < 8 if knob("fused_unified_history_staging") is None else bool(knob("fused_unified_history_staging"))
    evict = knob("fused_state_evict_first")
    plan = dict(clc=items > slots,
                history_before_wait=items <= knob("fused_prewait_history_max_waves") * slots,
                evict_first=evict == "always" or (evict == "waves" and 2 * slots < items <= EVICT_FIRST_WAVES * slots),
                z_l2_prefetch=tokens == 8 and norm_impl == "epilogue_lanes" and items >= Z_L2_MIN_ITEMS,
                unified_staging=unified and items > slots // SLOTS_PER_SM,
                wide_rows=tuple(sorted(wide)))
    if fp8 is not None:
        plan.update(fused_fp8_path_plan(items, slots, tokens, knob("fused_fp8_path_order"), **fp8))
    return tuple(sorted(plan.items()))


# float8_e4m3fn: the path order's batch-plan fields (fused_fp8_path_plan).
FP8_BATCH_PLAN_FIELDS = ("path_build", "path_cap", "path_order", "path_packed")
# The path-order table's capacities in requests (path_table_capacity): a build serves every B up to its capacity
# (B run-time, the build loops masked past B). Powers of two up to 1,024 (one rolled pass of up to 32 chunks; the
# lane build's K <= 32 per lane), then the request counts where a form or the SMEM budget changes: 1,280 (T8's lane
# build cap, PATH_ORDER_LANE_BUILD_MAX_BATCH_T), 2,304 (the largest int16 table that leaves the wide-panel U
# transpose tail its 2,432 B under SMEM_CTA4_CEILING), PATH_ORDER_MAX_BATCH (int16) and PATH_ORDER_PACKED_MAX
# (packed).
PATH_TABLE_CAPS = (32, 64, 128, 256, 512, 1024, 1280, 2048, 2304, 3072)
# The path-order build forms (FusedConvGdpKernel._path_order_build_*).
PATH_BUILDS = ("lanes", "ballot", "rolled")


def path_table_capacity(batch, packed):
    """The path-order table's request capacity for B = `batch` requests: the first of PATH_TABLE_CAPS (then
    PATH_ORDER_MAX_BATCH) >= B, PATH_ORDER_PACKED_MAX for the packed table."""
    k = FusedConvGdpKernel
    if packed:
        return k.PATH_ORDER_PACKED_MAX
    return next(c for c in PATH_TABLE_CAPS + (k.PATH_ORDER_MAX_BATCH,) if c >= batch)


def fused_fp8_path_plan(items, slots, tokens, path_order_knob, heads, work_table=None):
    """The float8_e4m3fn fused kernel's path-order plan fields (FP8_BATCH_PLAN_FIELDS) for B = items / H requests:
      path_order   the CLC flush-first item order is on (CLC launches up to the per-T / per-(T, H) request caps, the
                   knob fused_fp8_path_order forcing it; not with a record work table)
      path_packed  the packed table (above PATH_ORDER_MAX_BATCH up to PATH_ORDER_PACKED_MAX requests)
      path_cap     the table's request capacity (path_table_capacity), the build loops' compile-time bound
      path_build   "rolled" (packed, or B above PATH_ORDER_ROLLED_FROM_T), "lanes" (B up to
                   PATH_ORDER_LANE_BUILD_MAX_BATCH_T) or "ballot"; the caller's "perm" table is copied instead
    (all off / 0 / None without the order)."""
    k = FusedConvGdpKernel
    batch = items // heads if heads else 0
    cap = k.PATH_ORDER_MAX_BATCH_T.get(tokens, max(k.PATH_ORDER_MAX_BATCH, k.PATH_ORDER_PACKED_MAX))
    cap = next((c for h_min, c in k.PATH_ORDER_MAX_BATCH_TH.get(tokens, ()) if heads >= h_min), cap)
    packed = bool(k.PATH_ORDER_MAX_BATCH < batch <= min(cap, k.PATH_ORDER_PACKED_MAX))
    cap = min(cap, k.PATH_ORDER_PACKED_MAX if packed else k.PATH_ORDER_MAX_BATCH)
    if work_table == "perm" or path_order_knob is True:
        # perm: the caller's order costs no build, so no per-T cap (the SMEM tables' 4096 only); the knob True: the
        # per-T / per-(T, H) caps lifted as well.
        cap = k.PATH_ORDER_MAX_BATCH
        packed = bool(k.PATH_ORDER_MAX_BATCH < batch <= k.PATH_ORDER_PACKED_MAX)
        if packed:
            cap = k.PATH_ORDER_PACKED_MAX
    on = bool(batch * heads == items and 0 < batch <= cap
              and (items > slots if path_order_knob is None else path_order_knob)
              and work_table not in REC_FORMS)
    if not on:
        return dict(path_order=False, path_packed=False, path_cap=0, path_build=None)
    if packed or batch > k.PATH_ORDER_ROLLED_FROM_T.get(tokens, k.PATH_ORDER_ROLLED_FROM):
        build = "rolled"
    elif batch <= k.PATH_ORDER_LANE_BUILD_MAX_BATCH_T.get(tokens, 0):
        build = "lanes"
    else:
        build = "ballot"
    capacity = path_table_capacity(batch, packed)
    if build == "lanes":
        # the lane build's unrolled per-lane loop: no capacity past its own cap (T8: 1,280 requests, 40 per lane)
        capacity = min(capacity, -(-k.PATH_ORDER_LANE_BUILD_MAX_BATCH_T[tokens] // 32) * 32)
    return dict(path_order=True, path_packed=packed, path_cap=capacity, path_build=build)


class Fp8FusedEntry:
    """The compiled entry point of an FP8 (float8_e4m3fn state) fused build (FusedConvGdpKernel or FusedThenNorm):
    __call__ is the kernel's, plus the trailing row-scale tensors and the work table (prepare_fused passes them after
    the gated norm's (z, weight), (None, None) when off; fused_tail). A class of its own (as gdp.Fp8GdpEntry), so the
    16-bit builds' entry point (the one a FlashInfer disk-cache entry records) keeps its parameters."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.ptxas_options = kernel.ptxas_options

    @cute.jit
    def __call__(self, x, conv_weight, conv_state, conv_state_indices, bank_words, gate_logits, gate_params, state,
                 state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len, ring_start, valid_len, seed,
                 scale: Float32, flush_min: Int32, stream, norm_z=None, norm_w=None, state_scale=None, k_scale=None,
                 u_scale=None, work_table=None):
        self.kernel._launch(x, conv_weight, conv_state, conv_state_indices, bank_words, gate_logits, gate_params,
                            state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len, ring_start,
                            valid_len, seed, scale, flush_min, stream, norm_z, norm_w, state_scale, k_scale, u_scale,
                            work_table)


_COMPILED = {}
LAST_LAUNCH = {}    # the last prepare_fused call's launch shape and options (introspection for tests; not thread-safe)
# (which fold the tests' gates assume; see gdp_stages.FP8_D_SINGLE_ROUNDING): compile key ->
# whether that FP8 kernel builds the two-rounding D fold D = fl16(fl16(c) code) (LAST_LAUNCH "fp8_d_c16"; the tests' FP8 standard
# judge declares the two-rounding D gates only for such launches).
_FP8_D_C16 = {}
# compile key -> that FP8 kernel's phase form in effect (LAST_LAUNCH "fp8_phase"; the knob can be dropped, see __init__).
_FP8_PHASE = {}
# compile key -> that FP8 kernel's raw-V TMA issue after a flush item (LAST_LAUNCH "fp8_v_after_flush":
# FusedConvGdpKernel._v_tma_flush_guard).
_FP8_V_AFTER_FLUSH = {}
FUSED_POOL_ARGS = (2, 7, 11, 12, 13)     # conv_state, state, k_ring, u_ring, g_ring in prepare_fused's tensors
FUSED_BATCH_ARGS = (3, 4, 8, 9, 10, 14, 15, 16)     # the [B, ...] tensors (conv_state_indices .. valid_len)
FUSED_ROW_ARGS = (0, 5)     # the [B*T, ...] tensors: x, gate_logits (and the norm's z)


def fused_view_dims(norm_count):
    """host.run_time_views dims of prepare_fused's tensors plus the norm's (z, weight) when norm_count is 2: the pool
    slot counts, B and B*T run-time."""
    dims = [None] * (18 + norm_count)
    for i in FUSED_POOL_ARGS:
        dims[i] = "pool"
    for i in FUSED_BATCH_ARGS:
        dims[i] = "B"
    for i in FUSED_ROW_ARGS + ((18,) if norm_count else ()):
        dims[i] = "rows"
    return dims


def fused_tail(gated_norm, state_scale=None, k_scale=None, u_scale=None, work_table=None):
    """The compiled fused kernel's arguments after flush_min: host.norm_call_args(gated_norm) ((None, None) when off)
    and, on the FP8 path, then state_scale, k_scale and u_scale (gdp.fp8_tail's form without q_scale), then
    the work table (None when off: every launch passes every parameter, as norm_call_args)."""
    norm = norm_call_args(gated_norm)
    if state_scale is None:
        return norm
    return norm + (state_scale, k_scale, u_scale, work_table)


def run_fused(x, conv_weight, conv_state, conv_state_indices, state, state_indices, out, diagnostic_u, k_ring, u_ring,
              g_ring, hist_len, ring_start, valid_len, seed, *, scale, gates, flush_min=DEFAULT_FLUSH_MIN,
              state_scale=None, k_scale=None, u_scale=None, **options):
    """Fused conv + GDP (module docstring), at any B: prepare_fused, then the launch. Returns (out, diagnostic_u)."""
    fn, tensors = prepare_fused(x, conv_weight, conv_state, conv_state_indices, state, state_indices, out, diagnostic_u,
                                k_ring, u_ring, g_ring, hist_len, ring_start, valid_len, seed, gates=gates,
                                flush_min=flush_min, **options,
                                **(dict(state_scale=state_scale, k_scale=k_scale, u_scale=u_scale, scale=scale)
                                   if state_scale is not None else {}))
    fn(*tensors, fused_q_code_mul(scale, state_scale is not None), int(flush_min),
       *fused_tail(options.get("gated_norm"), state_scale, k_scale, u_scale, options.get("work_table")))
    return out, diagnostic_u


def prepare_fused(x, conv_weight, conv_state, conv_state_indices, state, state_indices, out, diagnostic_u, k_ring,
                  u_ring, g_ring, hist_len, ring_start, valid_len, seed, *, gates, flush_min=DEFAULT_FLUSH_MIN,
                  stochastic_rounding=False, write_diagnostic_fp32_u=False, pdl=False, zero_inactive_out=False,
                  knobs=None, ring_layout="canonical", ring_bank=None, ring_start_modulus=None, silu="ex2rcp",
                  null_block_id=-1, gated_norm=None, gated_norm_impl="epilogue_lanes", gated_norm_placement="epilogue",
                  launch_dependents=False, g_clamp=None,
                  state_scale=None, k_scale=None, u_scale=None, work_table=None, pdl_trigger="wave",
                  scale=None, norm_grid=None, fp8_scale_fit="norm"):
    """The checks and the compiled kernel of one fused launch (compiled on first use): returns (fn, tensors), and
    fn(*tensors, float(scale), int(flush_min), *norm_call_args(gated_norm)) launches it on the current torch
    stream of the tensors' device. fn is a TVM-FFI function (host.compile_ffi): it checks each call's tensors against
    the compiled layouts itself, so a caller may reuse it for later calls with other tensors of the same layouts and
    the same batch plan. B is a run-time extent the compiled checks do not bound: fn is built for this call's
    fused_batch_plan (CLC or one item per CTA, the 64-bit rows, ...), so a call whose B gives another plan must come
    back through prepare_fused (as run_fused and the op do: the op's cached launches are keyed on B); fn does not
    check it. T = out.shape[1] (1..8) at compile time; shorter windows via valid_len.
    float8_e4m3fn: the Float32 argument after the tensors is fused_q_code_mul(scale, True) = 1.0 (the attention
    scale is compiled in; fn is then a host.QCodeMulChecked that rejects any other value, fn.fn the unchecked
    function); fn is an Fp8FusedEntry build, whose batch plan also holds the path order's fields
    (fused_fp8_path_plan).

    x            [B*T, >= 704H] BF16 view at the in_proj V block (row stride = in_proj pitch)
    conv_state   ring [lines, R_c >= T + 2, 704H] BF16 (row of token position q at q mod R_c; x_0 at
                 ring_start + hist_len + 3, reduced mod R_c in the kernel); conv_state_indices int32 [B]
    gates        (gate_logits, gate_params): the in_proj [b | a] logit view BF16 [B*T, 4H] (b in (u, h) order, then
                 a; unit column stride, 16-B aligned rows) and FP32 [2, H] = (A_log; dt_bias)
    g_clamp      None, or c > 0 (compile-time): log_alpha = max(log_alpha, -c) in FP32 right after the gate math
    scale        the attention scale applied to the normalized Q rows
    flush_min    the history length at which a step flushes (1..9)
    stochastic_rounding  the checkpoint fold rounds with the shared seed (else round to nearest)
    write_diagnostic_fp32_u  write a diagnostic FP32 copy of this step's U rows to diagnostic_u (default False:
                 diagnostic_u is never written; the ring's U rows are always written)
    pdl          launch the fused kernel with programmatic dependent launch (module docstring, "PDL"); the
                 standalone norm, when present, is its PDL dependent either way
                 float8_e4m3fn: a TEST-ONLY dump of the window's Q codes + row scales into diagnostic_u instead
                 (`fp8_q_dump`); the op always passes False
    zero_inactive_out  store +0 into the out rows of tokens >= valid_len and of padding requests (else unwritten)
    silu         "ex2rcp" | "tanh" (conv_math.silu_pair). "ex2rcp" is the accurate form (ex2.approx + rcp.approx,
                 ~2 ulp FP32 for z >~ -87; below that the ftz reciprocal flushes to -0, far below FP16 / BF16 range).
                 This low-level entry defaults to "ex2rcp"; gdp_conv_replay defaults to "tanh" and always passes it
    knobs        {name: value} of FusedConvGdpKernel's tuning attributes (KNOBS) for this launch (the dispatch's
                 dispatch.Plan.knobs); None = the defaults
    ring_start_modulus canonical: the multiple of R the caller wraps ring_start at (the op: lcm(R, R_c)); None or R:
                 ring_start < R (GdpStages.ring_start_modulus)
    ring_layout  "canonical" | "banked" (GdpStages.ring_layout; banked: R = 2 S, S >= 8 + T); ring_bank: the
                 requests' bank words, int32 [B] in {0, 1} (banked)
    null_block_id  rows with state_indices <= null_block_id are padding (int >= -1, compile-time;
                 GdpStages.null_block_id)
    gated_norm   None, or (z, weight, eps): out rows are the gated RMSNorm of the GDP output, in the epilogue
                 (gated_norm.py, host.check_gated_norm); fn then takes norm_call_args(gated_norm) = (z, weight) after
                 flush_min ((None, None) without the norm). gated_norm_impl: the epilogue implementation
                 (gated_norm.EPILOGUE_IMPLS); gated_norm_placement "standalone": no epilogue norm,
                 gated_norm.GatedNormKernel after the kernel (FusedThenNorm) instead
    launch_dependents  with pdl: the last kernel (the fused one, or the standalone norm) releases PDL dependents early
                 (GdpStages.launch_dependents, GatedNormKernel); with the standalone norm the fused kernel always
                 releases it (its PDL dependent)
    pdl_trigger  where the fused kernel triggers (GdpStages.pdl_trigger): "wave" (default), "last_store", "last_end", or
                 "none" (no trigger: the standalone norm / the caller's kernel launches when the fused kernel exits)
    The replay state, rings and metadata are as the replay GDP's (gdp.py).
    float8_e4m3fn state (the FP8 path): state, k_ring and u_ring are E4M3 codes (float8_e4m3fn) with the
    FP32 row-scale pool tensors state_scale [pool, H, 64] and u_scale [pool, H, R, 3] (slot-dense; k_scale: unread,
    None = u_scale's tensor); fn then takes fused_tail(gated_norm, state_scale, k_scale, u_scale) after flush_min. FP16 V; the
    outputs are those of the separate FP8 pair (conv vec 8) bit for bit. A "registers" fused_conv_engine knob runs the SMEM
    engine."""
    batch_size, tokens, heads, _ = out.shape
    stochastic_rounding = bool(stochastic_rounding)
    conv_state, state, k_ring, u_ring, g_ring = (one_slot_dense(t) for t in (conv_state, state, k_ring, u_ring, g_ring))
    fp8 = state.dtype == torch.float8_e4m3fn
    if fp8:
        from .op import check_k_hist_dtype, check_u_scale
        if batch_size > FP8_STATIC_BATCH:
            raise ValueError(f"a float8_e4m3fn state takes B <= {FP8_STATIC_BATCH}, got {batch_size}")
        check_state_scale(state_scale, state)
        check_k_hist_dtype(k_ring, state)
        check_u_scale(u_scale, u_ring, state)
        # k_scale is never read or written (fixed K grid; op.py's note at _FP8_PRIVATE): any FP32 pool tensor fills
        # the kernel argument, u_scale's by default.
        k_scale = u_scale if k_scale is None else k_scale
        state_scale, k_scale, u_scale = (one_slot_dense(t) for t in (state_scale, k_scale, u_scale))
    elif state_scale is not None or k_scale is not None or u_scale is not None:
        raise ValueError("state_scale / k_scale / u_scale are for a float8_e4m3fn state only")
    if silu not in SILU_MODES:
        raise ValueError(f"silu: one of {SILU_MODES}")
    null_block_id = int(null_block_id)
    if null_block_id < -1:
        raise ValueError("null_block_id: an int >= -1")
    capability = check_gdp_tensors(batch_size, heads, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring,
                                   hist_len, ring_start, valid_len, seed, flush_min=flush_min, tokens=tokens,
                                   write_diagnostic_fp32_u=bool(write_diagnostic_fp32_u),
                                   state_dtypes=("float16", "bfloat16", "float8_e4m3fn"),
                                   k_dtype=k_ring.dtype if fp8 else torch.float16,
                                   u_dtype=u_ring.dtype if fp8 else torch.float16)
    state_dtype = str(state.dtype).removeprefix("torch.")
    check_conv_inputs(x, conv_weight, conv_state, tokens, heads)
    if x.shape[0] != batch_size * tokens:
        raise ValueError("x must have B*T rows")
    # The conv position ring_start + P + 3 is reduced mod R_c in the kernel, the ring slot mod R (ring_start_modulus):
    # R_c need not divide R. The bank_words tensor slot carries the bank words (banked) or ring_start (canonical; never
    # read).
    bank_words = ring_start
    if ring_start_modulus is not None and (ring_layout != "canonical" or int(ring_start_modulus) % k_ring.shape[2]):
        raise ValueError("ring_start_modulus: canonical, a multiple of R")
    if ring_layout != "canonical":
        if ring_layout not in RING_LAYOUTS or ring_bank is None \
                or k_ring.shape[2] % 2 or k_ring.shape[2] < min_ring_slots(tokens, ring_layout):
            raise ValueError("ring_layout='banked': ring_bank and R = 2 S, S >= 8 + T")
        bank_words = ring_bank
    # ring_start (the canonical bank_words) is checked by check_gdp_tensors.
    checked = {"conv_state_indices": conv_state_indices}
    if ring_layout != "canonical":
        checked["ring_bank"] = ring_bank
    for name, m in checked.items():
        if m.dtype != torch.int32 or m.shape != (batch_size,) or not m.is_contiguous():
            raise ValueError(f"{name} must be contiguous int32 [B]")
    gate_logits, gate_params = gates
    if gate_logits.dim() != 2 or tuple(gate_logits.shape) != (batch_size * tokens, 4 * heads) \
            or gate_logits.dtype != torch.bfloat16 or gate_logits.stride(1) != 1 \
            or (gate_logits.stride(0) * 2) % 16 or gate_logits.data_ptr() % 16:
        raise ValueError("gates[0] must be the in_proj [b | a] logit view, BF16 [B*T, 4H], unit column stride, "
                         "16-B aligned rows")
    if tuple(gate_params.shape) != (2, heads) or gate_params.dtype != torch.float32 \
            or not gate_params.is_contiguous():
        raise ValueError("gates[1] must be contiguous FP32 [2, H] = (A_log; dt_bias)")
    if fp8:
        # The kernel reads the E4M3 codes as bytes (uint8 TMA / stores): checkpoint, K ring, U ring.
        state, k_ring, u_ring = state.view(torch.uint8), k_ring.view(torch.uint8), u_ring.view(torch.uint8)
    tensors = (x, conv_weight, conv_state, conv_state_indices, bank_words, gate_logits, gate_params, state,
               state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len, ring_start, valid_len, seed)
    assert all(tensors[i] is t for i, t in zip(FUSED_POOL_ARGS, (conv_state, state, k_ring, u_ring, g_ring)))
    if any(t.device != out.device for t in tensors):
        raise ValueError("all tensors must share a CUDA device")
    items = batch_size * heads
    slots = resident_slots(out.device)
    norm = norm_tensors(gated_norm)
    eps = epilogue_eps = norm_key = None
    if norm:
        _, eps = check_gated_norm(gated_norm, batch_size * tokens, heads, out.device)
        if gated_norm_impl not in EPILOGUE_IMPLS or gated_norm_placement not in ("epilogue", "standalone"):
            raise ValueError(f"gated_norm_impl: one of {EPILOGUE_IMPLS}; gated_norm_placement: epilogue | standalone")
        if gated_norm_placement == "standalone":
            # The norm is always the fused kernel's PDL dependent (waits before reading out), whatever `pdl` is.
            norm_key, norm_kernel = standalone_kernel(tokens, heads, eps, null_block_id, True,
                                                      launch_dependents and pdl, batch_size * tokens * heads,
                                                      wide_rows(out=out, z=norm[0]),
                                                      **(dict(norm_grid=norm_grid or "flat") if fp8 else {}))
        else:
            epilogue_eps = eps
    wt_form = work_table_form(work_table, batch_size, out.device, fp8)
    knobs = dict(knobs or {})
    if fp8 and knobs.get("fused_conv_engine") == "registers":
        # float8_e4m3fn has no register conv engine: the SMEM engine (FusedConvGdpKernel.__init__ does the same), one
        # compile key for both spellings.
        knobs["fused_conv_engine"] = "smem_staged"
    knobs = tuple(sorted(knobs.items()))
    known = FusedConvGdpKernel.KNOBS | (FusedConvGdpKernel.FP8_KNOBS if fp8 else frozenset())
    if not set(dict(knobs)) <= known:
        raise ValueError(f"unknown fused-kernel knobs {sorted(set(dict(knobs)) - known)}")
    # Every tensor's strides are in the key: the views' static layouts (TMA descriptors, crd2idx) and the pool slot
    # strides (conv_state, state, k_ring, u_ring, g_ring) are compiled in. Every shape is, except the pool tensors'
    # slot count and B (dim 0 of the [B, ...] and [B*T, ...] tensors): run-time extents (host.run_time_views). The
    # choices B makes are the batch plan's (fused_batch_plan), in the key in its place.
    # The fused kernel releases its dependents early when it is the last kernel and asked to (with pdl), or when the
    # standalone norm is its dependent (always).
    if pdl_trigger not in PDL_TRIGGERS:
        raise ValueError(f"pdl_trigger: one of {PDL_TRIGGERS}")
    trigger = (bool(pdl) and bool(launch_dependents)) or norm_key is not None
    if fp8 and pdl_trigger == "none":
        trigger = False     # float8_e4m3fn pdl_trigger "none": no trigger (dependents start at the kernel's exit)
    # The non-default options.
    options = {}
    if ring_layout != "canonical":
        options["ring_layout"] = ring_layout
    if ring_start_modulus is not None and int(ring_start_modulus) != k_ring.shape[2]:
        options["ring_start_modulus"] = int(ring_start_modulus)
    if state_dtype != "float16":
        options["state_dtype"] = state_dtype
    if silu != "ex2rcp":
        options["silu"] = silu
    if null_block_id != -1:
        options["null_block_id"] = null_block_id
    if norm:
        options["gated_norm"] = (epilogue_eps, gated_norm_impl, norm_key)     # (z / weight layouts: below)
    if trigger:
        options["launch_dependents"] = True
    if g_clamp is not None:
        options["g_clamp"] = float(g_clamp)
    fp8_options = {}
    q_attn_scale = flush_min_ct = None
    if fp8:
        if trigger and pdl_trigger != "wave":
            options["pdl_trigger"] = pdl_trigger
        if wt_form:
            options["work_table"] = wt_form
        if kq_q_full_range():
            # the attention scale compiled in (GdpStages.q_attn_scale; FP32 value). The launch's run-time
            # Float32 argument is then q_code_mul = 1.0 (fused_q_code_mul): op and run_fused pass it,
            # and the returned function checks it (host.QCodeMulChecked).
            if scale is None or not math.isfinite(float(scale)):
                raise ValueError("the FP8 fused kernel (conv.KQ_Q_FULL_RANGE) needs the attention scale: "
                                 "prepare_fused(..., scale=)")
            q_attn_scale = struct.unpack("f", struct.pack("f", float(scale)))[0]
            options["q_attn_scale"] = q_attn_scale
        # the knob fused_fp8_flush_min_ct compiles this flush_min in (FP8 only).
        if dict(knobs).get("fused_fp8_flush_min_ct"):
            flush_min_ct = int(flush_min)
            options["flush_min_ct"] = flush_min_ct
        # The flush scale's fit (GdpStages.fp8_scale_fit; in the key only off the default "norm").
        if fp8_scale_fit not in GdpStages.FP8_SCALE_FITS:
            raise ValueError(f"fp8_scale_fit: one of {GdpStages.FP8_SCALE_FITS}")
        if fp8_scale_fit != "norm":
            options["fp8_scale_fit"] = fp8_scale_fit
        fp8_options = dict(work_table=wt_form, pdl_trigger=pdl_trigger if trigger else "wave",
                           q_attn_scale=q_attn_scale, flush_min_ct=flush_min_ct,
                           **({"fp8_scale_fit": fp8_scale_fit} if fp8_scale_fit != "norm" else {}))
    plan = fused_batch_plan(items, slots, tokens, knobs, gated_norm_impl if epilogue_eps is not None else None,
                            wide_rows(out=out, diagnostic_u=diagnostic_u, z=norm[0] if norm else None,
                                      gate_logits=gate_logits),
                            fp8=dict(heads=heads, work_table=wt_form) if fp8 else None)
    dims = fused_view_dims(len(norm))
    key = (capability, stochastic_rounding, bool(write_diagnostic_fp32_u), plan, bool(pdl),
           tuple(layout_key(t, dims[i] is not None) for i, t in enumerate(tensors + norm)), bool(zero_inactive_out),
           slots, knobs, tuple(sorted(options.items())))
    if fp8:
        key = key + (("fp8_scales", layout_key(state_scale, True), layout_key(k_scale, True),
                      layout_key(u_scale, True)),)
    if key not in _COMPILED:
        kernel = FusedConvGdpKernel(k_ring.shape[2], stochastic_rounding, bool(write_diagnostic_fp32_u),
                                    batch_plan=plan, heads=heads, x_pitch=x.stride(0), conv_rows=conv_state.shape[1],
                                    pdl=bool(pdl), zero_inactive_out=bool(zero_inactive_out), resident_slots=slots,
                                    tokens=tokens, knobs=knobs, ring_layout=ring_layout, state_dtype=state_dtype,
                                    silu=silu, ring_start_modulus=None if ring_start_modulus is None
                                    or int(ring_start_modulus) == k_ring.shape[2] else int(ring_start_modulus),
                                    conv_line_stride=slot_stride(conv_state), k_slot_stride=slot_stride(k_ring),
                                    null_block_id=null_block_id, gated_norm_eps=epilogue_eps,
                                    gated_norm_impl=gated_norm_impl, launch_dependents=trigger,
                                    g_clamp=None if g_clamp is None else float(g_clamp),
                                    **fp8_options)
        if fp8:
            _FP8_D_C16[key] = kernel._fp8_d_c16()
            _FP8_PHASE[key] = kernel.fp8_phase
            _FP8_V_AFTER_FLUSH[key] = kernel._v_flush_order() or False
        if norm_key is not None:
            kernel = FusedThenNorm(kernel, norm_kernel)
        views = run_time_views(tensors + norm, dims)
        if fp8:
            # FP8: Fp8FusedEntry (the trailing scale / work-table parameters; fused_tail passes them all).
            fp8_views = run_time_views((state_scale, k_scale, u_scale) + ((work_table,) if wt_form else ()),
                                       ("pool", "pool", "pool") + ((None,) if wt_form else ()))
            _COMPILED[key] = compile_ffi(Fp8FusedEntry(kernel), compile_arch(capability), *views[:len(tensors)],
                                         Float32(0.0), Int32(flush_min), env_stream(),
                                         *(views[len(tensors):] or (None, None)), *fp8_views,
                                         ptxas_options=kernel.ptxas_options, cache_key=("fused", key))
        else:
            _COMPILED[key] = compile_ffi(kernel, compile_arch(capability), *views[:len(tensors)], Float32(0.0),
                                         Int32(flush_min), env_stream(), *views[len(tensors):],
                                         ptxas_options=kernel.ptxas_options, cache_key=("fused", key))
    LAST_LAUNCH.update(tokens=tokens, items=items, batch_plan=dict(plan), pdl=bool(pdl),
                       zero_inactive_out=bool(zero_inactive_out),
                       knobs=dict(knobs), silu=silu, gated_norm=None if not norm else (
                           "standalone" if norm_key is not None else gated_norm_impl),
                       **(dict(work_table=wt_form, fp8_d_c16=_FP8_D_C16.get(key, False), fp8_phase=_FP8_PHASE.get(key),
                                 fp8_v_after_flush=_FP8_V_AFTER_FLUSH.get(key, False))
                          if fp8 else {}),
                       **({"ring_layout": ring_layout} if ring_layout != "canonical" else {}))
    if q_attn_scale is not None:
        # the run-time q_code_mul (after the tensors) must be exactly 1.0 here.
        return QCodeMulChecked(_COMPILED[key], len(tensors), flush_min_ct), tensors
    return _COMPILED[key], tensors
