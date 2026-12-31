# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay GDP: the kernel behind the separate conv (conv.py), for T = 1..8.

  inputs   q      [B, T, H, 128]     FP16, normalized and scaled by the conv (the GDP applies no q scale)
           v      [B, T, H, 3, 64]   FP16
           k_ring [pool, H, R, 3, 128] FP16 normalized K ring; the conv has written this step's window tokens at slots
                                     (ring_start + P + t) mod R, t < valid_len (the GDP reads them, never writes K)
           log_alpha [B, T, H] / beta [B, T, H, 3] FP32; state [pool, H, 64, 128] FP16 / BF16 / FP32 checkpoint
           (compile-time state_dtype, gdp_stages.STATE_DTYPES; float8_e4m3fn: the FP8 path, where q and k_ring are
           E4M3 codes with FP32 row scales q_scale / k_scale and the Grams and R run as kind::f8f6f4, and u_ring is
           E4M3 codes with FP32 row scales u_scale [pool, H, R, 3]); u_ring FP16 otherwise,
           g_ring FP32; state_indices / hist_len (P) / ring_start / valid_len int32 [B]; seed int64 [1] (stochastic
           rounding)
  outputs  out [B, T, H, 64] BF16 (+0 in the rows of tokens >= valid_len and of padding requests), U-ring append
           (FP16, or E4M3 codes + u_scale on the FP8 path; valid tokens), g-ring append, checkpoint on flush
           (P >= flush_min).

One CTA of 192 threads per (request, head) item. W0 loads Q and the new K window into X with TMA, stages old K and
the state, and forms the coefficient panel and the inverse. A K window that wraps the ring is loaded one token at a
time; on launches of 1-2 waves, an item with valid_len < T also loads K and Q one token at a time (see below). W1
stages old U and V and issues the tcgen05 Grams (new: TS M128 N16/N24; non-flush history: N24 on the FP16 ring rows),
R, H and the fold. Math warps 2..5 run the gates, D, the fold drain, the solve and the epilogue.

T (compile-time, from q.shape[1]) sets the TMA boxes and the panel: T <= 4 uses the compact 16-target panel (K rows
0..3T-1, Q rows from max(3T, 8): at T1 / T2 the K rows 3T..7 are padding), T >= 5 the 24 + 8-row panel (float8_e4m3fn
T5 / T6: the narrow 24-target form, NARROW_PANEL_T); the rows of
absent tokens are zeroed once per CTA and never rewritten (gdp_stages.GdpStages documents the attributes). Buffers,
rings and metadata stay at the native T.
Rows with valid_len < T also load X by TMA. On launches of more than 2 waves they take the same boxes as full rows,
W1 zeroes the SX rows of their tokens >= valid_len after the load, V's rows of those tokens arrive as zero-filled
copies, and one solve / epilogue serves every row (only the stores see valid_len; GdpStages.short_one_copy). On 1-2
wave launches their K window and Q rows come token by token (the boxes of tokens >= valid_len are out of bounds, so
TMA writes zeros), and a masked copy of the solve and epilogue runs them.

Launch shapes (compile-time choices from B * H and the resident slots, made on the host: gdp_batch_plan; B itself is a
run-time value):
  B * H <= resident slots: one item per CTA. W0 issues the history loads (old K, checkpoint) before its PDL wait and
    item 0's X right after it.
  Larger: CLC (cluster launch control) claims items. Up to 2 waves, W0 issues the first item's history loads before
    its wait; above 2 waves, only the first item's checkpoint TMA.
  Off the one-item-per-CTA path the thread-produced per-item signals are named barriers (gdp_stages.py NBAR_*).
Options (compile-time): see prepare_gdp (an FP8 state also gets EVICT_FIRST on every launch above EVICT_FIRST_WAVES
waves, whatever state_evict_first says). W0's CLC loop top has no proxy fence, and banked rings compile no
K-window wrap test.
PDL: every role executes its own griddepcontrol.wait before its first read of a conv output. With launch_dependents
(and pdl), W0 triggers the dependents when it starts an item in the launch's last wave (FP8: at GdpStages.pdl_trigger,
"wave" / "last_store" / "last_end"); otherwise they start when the kernel finishes.
FP8 builds (float8_e4m3fn state) take B at run time as the 16-bit builds do: their B-derived choices (the path order,
its builds' request capacity, the late first claim, the FP8 EVICT_FIRST rule) are batch-plan fields
(FP8_BATCH_PLAN_FIELDS).
"""
from __future__ import annotations

import math
import struct

PDL_TRIGGERS = ("none", "wave", "last_store", "last_end")     # GdpStages.pdl_trigger positions + none

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Boolean, Float16, Float32, Int16, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync

from . import conv as _conv
from ._umma import U
from ._ptx import layout_pad  # layout_pad (bench only)
from ._ptx import ld_u32_if, named_barrier_sync  # path-order builds
from .gated_norm import EPILOGUE_IMPLS
from .gdp_stages import FP8_STATIC_BATCH
from .gdp_stages import (DEFAULT_FLUSH_MIN, MB_BASE, MB_HIST_LEN, MB_NEXT_ITEM, MB_OPAQUE_ZERO, MB_SLOT, MB_VALID_LEN,
                         ITEM_END, RING_LAYOUTS, STATE_DTYPES, GdpStages, min_ring_slots)
from .host import (SLOTS_PER_SM, check_gated_norm, check_gdp_tensors, check_state_scale, compile_arch, compile_ffi,
                   env_stream, is_aligned_strided, layout_key, norm_call_args, norm_tensors, one_slot_dense,
                   resident_slots, run_time_views, wide_rows)
from .ops import sel, tma_copy
from .work_table import REC_FORMS, work_table_form


# EVICT_FIRST applies on launches of more than 2 and at most this many waves of resident CTA slots: it is faster up to
# about 17 waves and slower at 69 (B200, T8).
EVICT_FIRST_WAVES = 18
# The replay GDP's batch plan (GdpStages.batch_plan): every build choice that depends on the item count B H.
BATCH_PLAN_FIELDS = ("clc", "evict_first", "history_before_wait", "short_one_copy", "unified_staging", "wide_rows")
# Path order (float8_e4m3fn CLC launches; port of the fused): items are (request i // H,
# head i % H) and a request's H items share its hist_len, hence its path (flush or not), so the flush / non-flush
# paths of co-running CTAs are as mixed as the requests (i-cache and barrier stalls). With the order, grid index c
# stands for request rank c // H of a stable flush-first order of the requests (head c % H): W0 builds a per-CTA int16
# order table in SS's dead FP8 bytes 8192.. (before its PDL wait; hist_len is metadata), maps its first item and every
# claimed index (one LDS). Same items, same work; only the order changes. On for launches of at most
# PATH_ORDER_MAX_BATCH requests (the table: 2 B per request; the SS hole holds 4096, 2048 at T >= 5:
# PATH_ORDER_INT16_WIDE). Measured (post, vs the same build with the order off): T2 / T4 / T8 gain 0.3..3 % up to
# B640 at H8 and B512 at H80,
# but the one-pass build (K = B / 32 unrolled loads per lane) costs more as B grows: T4 B1024 +2.4 %, B1536 +2.6 %,
# B2048 +0.7..0.8 % at T2..T8, B3072 +1.1..6.8 % (spills); T2 / T8 B1024 still -0.3..-0.5 %. Hence 640. T1
# (PATH_ORDER_MAX_BATCH_T1 = 0, off): ties at H80 B64 / B128 (the mixing cost there is only ~0.4 % even with a
# caller pre-sort).
PATH_ORDER_MAX_BATCH = 640
PATH_ORDER_MAX_BATCH_T1 = 0
# (beyond the caps): the build is a one-pass two-ended rolled loop (bounded code at any B), and the caps
# are per T (PATH_ORDER_MAX_BATCH_T; T absent: the two constants above). Measured at H8 (post, order on vs off): T4
# B1024 -1.7 %, B1536 +0.9 %; T2 B1024 -0.5 %; T8 B1024 -1.2 %, B2048 -0.3 %, B4096 +0.4 %; T1 loses at B1024 / B2048.
# (T1, order on vs off): H80 B64 / B128 / B192 / B256 / B384 -1.34..-2.08 / -0.93..-1.03 / -0.62 /
# -0.19 / -0.18 %, H20 B256 -1.99 %, H8 B320 / B640 -3.98 / -3.05 %; H80 B512 +0.10..+0.14 %: T1 cap 448 (H8 B1024
# -0.78 %, B2048 +0.64 %: H-dependent above).
# (post, no table): at T8 the build's rolled loop (above 1024 requests: 32 chunks' loads in flight per
# pass) spills (8..10 LDL from B1280), and the order costs: order off vs on at H8 B1152 / B1280 / B1536 / B2048 -3.8 /
# -3.4 / -3.3 / -3.6 %, H20 B1280 -3.4 % (spill-free builds with 16 or 8 chunks in flight recover most but stay +0.2..
# +1.4 % behind order off); T6 (no spill) H8 B1280 / B1536 -0.4 / -0.7 %, H20 B1280 -0.36 % (placement). Hence T8 and
# T6 cap at 1024 (order on at T8 H8 B1024 -1.5 %, H20 B1024 -0.5 %, H80 B512 -0.5 %; T6 H8 B1024 -1.4 %; T7 B2048
# -0.3 %: T7 keeps 2048).
# (post, no table): with balanced build groups (_path_order_build: NG = ceil(NK / 32) passes of
# G = ceil(NK / NG) chunks; ran 32 + a partial group) the two-pass build pays at T8 / T6 again. Order on vs off:
# T8 H8 B1152 -1.26 % (12 sets), B1536 -0.24 % and H20 B1536 -0.13 % (placed); T6 H20 B1280 -0.47 % (placed),
# H8 B1280 -0.63 % (screen), H8 B1536 -0.04 % (placed, tie). Beyond: T8 B1792 / B2048 spill (G 28 / 32: 15 / 10
# LDL; +3.5 % at B1792); T6 B1792 / B2048 lose (+0.47 / +0.18 %, no spill); three passes (G <= 24) lose (T8 B2048
# +1.15 %, T7 B2047 +0.25 %); an anti-spill form (opaque trip count + tid_x_opaque lane: no spill at T8 B1792..2048) is
# +0.4..+0.9 % slower than the plain balanced loop (both rolled; cause not identified). Hence T8 1536, T6 1280 (T7:
# balanced, cap 2048: H8 B1152 / B1536 -1.3 / -0.8 %).
# (placed; the parallel build below): T8 order on vs off at H8 B1664 / B1792 -0.46 / -0.13 %
# (faster on post and layer), H20 B1792 -0.04 % (faster on post, tie on layer); B2048 H8 / H20 -0.09 / -0.08 % (tie on post and layer, GDP kernel -0.2 %):
# T8 1792.
# (the parallel build at T6 from 33 chunks; post, no table, order on (cap 2048) vs off, screens):
# T6 H8 B1408 / B1536 -0.27 / -0.23 %, H20 B1536 -0.45 % (better); H8 B1792 +0.34 % (worse), B2048 +0.05 % (tie): T6
# 1536 (placed: H8 B1408 / B1536 -0.12 / -0.14 % (faster on post, tie on layer, faster on post and layer), H20 B1536
# -0.56 %). T8 B1920 order on vs off: placed H8 / H20 -0.28 / -0.17 % (faster on post and layer; screens -0.14 /
# -0.13 %, ties): T8 1920 (B2048 ties). The T8 parallel threshold (48 chunks) holds: the register loop at
# B1568 / B1600 / B1632 / B1664 +0.70 / +0.19 / +0.45 / -0.01 % vs the parallel build (screens).
# (B200, DSL 4.8, write L2 flush, H40 / H80, post, order on (caps lifted) vs off, 6 sets): T2 H80 B1024 / B2048 +0.6 /
# +0.8 %, H40 B2048 +0.2..0.3 %; T3 B2048 H80 / H40 +0.8 / +0.5 %; T4 B2048 H80 +0.8 %; T8 B2048 H80 +0.6 % (order
# better; 4-layer loop T2 B2048 H80 A_layer -0.32 %): T2 / T3 / T4 / T8 2048 (T5..T7 not re-timed).
PATH_ORDER_MAX_BATCH_T = {1: 320, 2: 2048, 3: 2048, 4: 2048, 5: 1024, 6: 1536, 7: 2048, 8: 2048}
# Most chunks of 32 requests one build pass loads.
PATH_ORDER_BUILD_GROUP = 32
# builds of more than PATH_ORDER_PARALLEL_FROM_CHUNKS_T[T] chunks of 32 requests (default
# PATH_ORDER_BUILD_GROUP, i.e. every two-pass build) run on W0 and the four math warps in parallel
# (_path_order_build_part: contiguous chunk ranges, hist_len staged in SKT by 4-B cp.async, flush counts exchanged through
# SKT under named barrier 1, all 192 threads) instead of W0's two-pass register loop. The loop held G loads per lane in
# flight; at G >= 28 (T8 B1792..2048) that perturbed the math warps' register allocation (10..15 LDL / STL in the U-amax /
# quantizer code), and its two serial passes cost ~1 us of every CTA's start-up (`bld` probe: built-but-unused
# table +0.9..1.0 us GDP at T8 B1152, +1.5 us at B1792). The parallel form is spill-free at every T8 B1056..2048, same
# bytes, and (placed) T7 H8 B1536 / B2047 -0.18 / -0.41 %, T6 H8 B1280 -0.18 % (faster on post and layer);
# at T8 B1152 / B1536 the register loop stays (parallel +0.08 % worse / tie, +0.02 % tie), hence T8 from 49 chunks.
# One-pass builds keep the register loop (parallel from 9 chunks: T2 H8 B1024 +1.0 %, T8 H8 B1024 +0.25 %, T4 H80 B512
# +0.1 %, worse). (also tried, on W0 alone: the SKT-staged loop with one LDS per ballot, +0.8 % at T8 B1152 (each
# ballot waited for its LDS); LDS in batches of 8, tie at B1152 / B1536 and +0.35 % at B1792 vs order off; 16: spills.)
PATH_ORDER_PARALLEL = True
PATH_ORDER_PARALLEL_FROM_CHUNKS_T = {8: 48}
PATH_ORDER_PARALLEL_WARPS = 5
# the parallel build stages hist_len in SKT words 0..B-1 and the parts' flush counts in words 3072..3076: B <= 3072
# (B4096 with the order on gave an illegal address).
PATH_ORDER_PARALLEL_MAX = 3072
NBAR_PATH_ORDER = 1             # separate GDP only (smem_conv's NBAR_SX_READY id): all 192 threads (W1 syncs only)
# per-(T, H) caps: PATH_ORDER_MAX_BATCH_TH[T] = ((heads_below, cap), ...), the first row with
# H < heads_below gives the cap (none: PATH_ORDER_MAX_BATCH_T). T1, post, no table, order on (cap 1024) vs off
# (cap 448), 6-set screen: H8 B640 / B1024 -2.5 / -0.8 %, H16 B768 / B1024 -0.6 / -0.2 %, H20 B640 / B768 -0.6 / -0.3 %,
# H30 B512 / B640 -0.3 / -0.1 %, H40 B512 / B640 ties (H40 B448: order off +0.25 %, keep 448); these rows vs 12
# sets: H8 B640 / B1024 -3.1 / -1.0 %, H20 B640 -0.8 %; placement: H16 B768 -0.49 %, H30 B512 -0.33 %, H20 B768 tie.
# T2 (cap 2048 vs 1024): H8 B1280 / B1536 +1.8 / +1.8 %, H20 B1280 +1.4 % WORSE; order off at H80 B512 / B1024 +0.2 /
# +0.3 % WORSE: T2 keeps 1024 at every H.
# (placed): T1 order off at H80 B352 / B384 / B416 / B448 -0.11 / -0.16 / -0.24 / -0.24 %
# (better), B320 +0.06 % / B256 -0.01 % (ties); H80 B480 order on +-0 (tie); H56 B448 off -0.08 % (tie), H40 B448 off
# +0.18 % (sets tie, h1 worse): 448 below 64 heads, 320 from 64 (the per-T cap).
# (B200, DSL 4.8, write L2 flush: T1 order on vs off: H20 B1024 +0.30 % / B2048 -0.70 %; H40 B512 +0.39 % / B768
# -0.17 % / B1024 -0.15 %; H80 B256 +0.58 / B384 +0.11 / B512 +0.07 (tie) / B1024 -0.06 %: about 20480 items, at most
# 1024 requests)
# (head-count coverage; B200, DSL 4.8, write L2 flush, post, order on (caps lifted) vs off, screens): T2
# H20 B1280 / B2048 off -0.34 / -0.49 %, H10 B1536 / B1792 / B2048 -0.50 / -0.74 / -0.68 %, H8 B1792 / B2048 -0.56 /
# -0.83 % (H8 B1280 on -0.51 %, H8 B1536 / H10 B1280 ties, H20 B1024 on -0.21 %; H40 order on at B1280 / B2048); T3
# H10 B1792 / B2048 off -0.19 / -0.53 %, H8 B1792 / B2048 -0.39 / -0.57 % (H8 B1280 on -0.52 %, B1536 ties; H20 mixed
# within 0.25 %: keeps 2048); T4 H20 B1280 / B1536 off -0.22 / -0.38 %, H10 B1536 / B2048 -0.24 / -0.56 % (H10 / H8
# B1280 on -0.23 / -1.06 %; H8 B1536..B2048 ties): T2 / T4 1280 below 21 heads, T3 1536 below 11.
# T1 holds at H40 / H20 / H10 / H8 (order off +0.6..+1.1 % at the caps' lower side, ties above); T5..T8 hold. These rows
# vs the 2048 caps, placed, post / layer: T2 H20 B1536 -0.43 / -0.25, H8 B2048 -0.90 / -0.48, T3 H10
# B2048 -0.58 / -0.27, T4 H20 B1536 -0.37 / -0.18, H10 B2048 -0.52 / -0.23 % (better); 4-layer loop ties (A_layer
# -0.04 / -0.08 / -0.02 % at T2 H20 B1536 / T3 H10 B2048 / T4 H10 B2048; the kernel result decides).
PATH_ORDER_MAX_BATCH_TH = {1: ((21, 1024), (32, 768), (48, 512), (64, 448)), 2: ((21, 1280),), 3: ((11, 1536),),
                           4: ((21, 1280),)}
# the int16 table's capacity in SS's free bytes. The compact panel (T <= 4) has all of
# fp8_free_ss (8,192 B = 4096 requests); the wide panel (T >= 5) gives fp8_free_ss bytes 4096..7935 to the U
# transpose rows (warps 2, 3), so the table holds 2048 requests there. Every order (the in-kernel build and a caller
# 'perm' table) is capped at the capacity; above it the kernel runs without an order (the caller's perm table is then
# not read). (..u9: a perm table above 2048 requests at T5..T8 overran the transpose rows: illegal address;
# rejected it on the host.) A packed table (1.5 B per request, the fused kernel's form; low bytes in the hole,
# high nibbles appended: 4 CTA/SM) ran correctly up to 4096 requests but was SLOWER than no order (H8, post, 6 sets: T8
# B2112 / B2560 / B3072 / B4096 +5.8 / +1.7 / +1.5 / +1.7 %, T7 B2560 +2.2 %, T6 / T5 B3072 +0.8 / +0.8 %, H20 T8 B2560
# +1.0 %): the copy of B table entries per CTA outweighs the grouping there.
PATH_ORDER_INT16_WIDE = 2048
PATH_ORDER_INT16_COMPACT = 4096
# float8_e4m3fn T with the narrow wide panel (GdpStages.narrow_panel: 24 targets, query_row 16 at
# T5, 18 at T6, instead of 32 targets with query_row 24).
NARROW_PANEL_T = (5, 6)


def path_order_cap_heads(tokens, heads, cap):
    """The path-order cap at (T, H): the first PATH_ORDER_MAX_BATCH_TH[T] row with heads < heads_below, else `cap`
    (heads not a Python int: `cap`). Host-side Python (the kernel's trace-time rule)."""
    if isinstance(heads, int):
        for heads_below, row_cap in PATH_ORDER_MAX_BATCH_TH.get(tokens, ()):
            if heads < heads_below:
                return row_cap
    return cap


def gdp_batch_plan(items, slots, tokens=8, state_evict_first=False, wide=(), fp8=None):
    """The replay GDP's B-derived build choices for a launch of `items` = B H items on a device with `slots` resident
    CTA slots, as ((name, value), ...) sorted (BATCH_PLAN_FIELDS; a compile-key part, so B is a run-time value):
      clc                  items > slots: CLC claims; else the small-batch path (one item per CTA)
      history_before_wait  items <= 2 x slots: W0's history loads before its PDL wait (else only the checkpoint TMA)
      evict_first          state_evict_first and 2 x slots < items <= EVICT_FIRST_WAVES x slots
      short_one_copy       items > 2 x slots (GdpStages.short_one_copy)
      unified_staging      T < 8 (GdpReplayKernel.unified_staging) and items > SMs
      wide_rows            the batch tensors spanning >= 2^31 elements (ops.wide_index)
    fp8: None (16-bit state), or dict(heads=H, path_order=the fp8_path_order option, work_table=the caller's table
    form or None) for a float8_e4m3fn state, whose plan adds FP8_BATCH_PLAN_FIELDS:
      late_claim_waves     items <= 1.25 x slots (the late first claim's launches; kernel())
      evict_all            items > EVICT_FIRST_WAVES x slots (EVICT_FIRST on every such launch; kernel())
      one_request          B = 1: the Q TMA descriptors are built over q with a static B extent of 1, one tensor rank
                           fewer (_launch)
      path_order, path_cap, path_parallel   the in-kernel path order (gdp_fp8_path_plan)"""
    assert 0 < items < ITEM_END, "item count out of the item loops' range (gdp_stages.ITEM_END)"
    plan = dict(clc=items > slots, history_before_wait=items <= 2 * slots,
                evict_first=bool(state_evict_first) and 2 * slots < items <= EVICT_FIRST_WAVES * slots,
                short_one_copy=items > 2 * slots, unified_staging=tokens < 8 and items > slots // SLOTS_PER_SM,
                wide_rows=tuple(sorted(wide)))
    if fp8 is not None:
        plan.update(late_claim_waves=4 * items <= 5 * slots, evict_all=items > EVICT_FIRST_WAVES * slots,
                    one_request=items == fp8["heads"], **gdp_fp8_path_plan(items, slots, tokens, **fp8))
    return tuple(sorted(plan.items()))


# float8_e4m3fn: the batch plan's extra fields (gdp_batch_plan).
FP8_BATCH_PLAN_FIELDS = ("evict_all", "late_claim_waves", "one_request", "path_cap", "path_order", "path_parallel")


def path_capacity(batch):
    """The path-order builds' request capacity for B = `batch` requests (their compile-time loop bound; B is run-time,
    the chunks past B masked): ceil(B / 32) chunks of 32 requests rounded up to a power of two up to 8 chunks, a
    multiple of 4 up to 32 chunks (one pass), a multiple of 8 above, so a build serves a range of B with at most a few
    masked chunks."""
    chunks = -(-batch // 32)
    if chunks <= 8:
        chunks = 1 << (chunks - 1).bit_length()
    elif chunks <= 32:
        chunks = -(-chunks // 4) * 4
    else:
        chunks = -(-chunks // 8) * 8
    return 32 * chunks


def gdp_fp8_path_plan(items, slots, tokens, heads, path_order=None, work_table=None):
    """The float8_e4m3fn separate GDP's path-order plan fields for B = items / H requests (CLC launches):
      path_order     the in-kernel flush-first order (PATH_ORDER_MAX_BATCH_T / _TH caps, the int16 table's capacity,
                     PATH_ORDER_PARALLEL_MAX; path_order = the fp8_path_order option: None the caps, False off, True
                     the caps lifted; a caller's "perm" table is copied, a record table takes none)
      path_cap       the builds' request capacity (path_capacity; the perm copy's too)
      path_parallel  the build runs on W0 and the math warps (_path_order_build_part: more than
                     PATH_ORDER_PARALLEL_FROM_CHUNKS_T[T] chunks)
    (off / 0 / False without the order)."""
    batch = items // heads if heads else 0
    cap = PATH_ORDER_MAX_BATCH_T.get(tokens, PATH_ORDER_MAX_BATCH_T1 if tokens == 1 else PATH_ORDER_MAX_BATCH)
    cap = path_order_cap_heads(tokens, heads, cap)
    # the int16 table's capacity (the wide panel's U transpose rows take fp8_free_ss bytes 4096..).
    int16_cap = PATH_ORDER_INT16_COMPACT if tokens <= 4 else PATH_ORDER_INT16_WIDE
    if work_table == "perm" or path_order is True:
        cap = int16_cap
    on = bool(items > slots and path_order is not False and batch * heads == items
              and 0 < batch <= min(cap, int16_cap)
              and (work_table == "perm" or batch <= PATH_ORDER_PARALLEL_MAX)
              and work_table not in REC_FORMS)
    if not on:
        return dict(path_order=False, path_cap=0, path_parallel=False)
    capacity = path_capacity(batch)
    parallel = bool(PATH_ORDER_PARALLEL and work_table != "perm" and -(-batch // 32)
                    > PATH_ORDER_PARALLEL_FROM_CHUNKS_T.get(tokens, PATH_ORDER_BUILD_GROUP))
    return dict(path_order=True, path_cap=capacity, path_parallel=parallel)
class GdpReplayKernel(GdpStages):
    # Output rows the kernel does not compute (padding requests, tokens >= valid_len) are stored as +0.
    zero_inactive_out = True
    history_prewait = False         # (__init__)
    fp8_gram_mma_local = False      # (__init__)
    mailbox_words = 0
    raw_gates = False
    # The non-flush history-Gram SC store runs on math warp 3 (GdpStages.hist_gram_warp), since warp 2 builds the
    # gate tables in this kernel.
    hist_gram_warp = 3
    w0_pdl_wait = False
    # path_order (PATH_ORDER_MAX_BATCH above): the batch plan's (gdp_fp8_path_plan; __init__).
    path_order = False
    # fp8_path_order (float8_e4m3fn only; __init__; an instance attribute only when set): the in-kernel
    # order per plan. None = the caps above (PATH_ORDER_MAX_BATCH_T / _TH: measured rules); False = no order; True = the
    # order wherever the build fits (CLC launches up to the int16 table's capacity and PATH_ORDER_PARALLEL_MAX
    # requests), i.e. the per-T / per-(T, H) caps lifted. A per-row tuning field (dispatch: the separate gdp option).
    fp8_path_order = None
    # float8_e4m3fn: the relaxed quantizer scalars (GdpStages.fp8_relaxed_scalars) in the
    # separate GDP's U quantizers and flush requant, as in the fused kernel.
    fp8_relaxed_scalars = True
    # cursor word (GdpStages._cursor_word): off at these T. (with H80 post,
    # placed): T7 B128 off -0.19 % / + rec -0.30 % (better), T7 B64 -0.11 % (tie); T8 B64 / B128 on -0.34..-0.36 %
    # (better, S and + rec).
    FP8_CURSOR_WORD_OFF_T = (7,)
    # fp8_next_item_prefetch (__init__; float8_e4m3fn launches that take the
    # many-wave prologue (state_before_wait), general item loop): W0 issues an item's 8 KB checkpoint code tile and its
    # old-K staging at the loop top, after the previous item's r_done[1] and the checkpoint store's SS read, BEFORE the
    # previous item's retire (they overlap its epilogue). Every reader of SS / SKT rows 0..31 of the previous item and
    # every waiter of its state_full[0] / old_k_ready phase come before its R (W1's in-order commit chain -> r_done[1]).
    # Old K rows 32..47 of a flush item overlap the previous non-flush item's V home (SKT rows 32..55): a flush item
    # after a non-flush item stages its old K after the retire. The scale row stays after the retire: the previous
    # item's R drain reads sStateScale, and its arrival on the merged gram_a_ready would need W0 to wait the previous
    # item's phase first (r_done[1] does not imply it); that form measured slower.
    fp8_next_item_prefetch = False

    def _fp8_cursor_word_default(self):
        """GdpStages._cursor_word's float8_e4m3fn default (no cursor_word option): off at FP8_CURSOR_WORD_OFF_T."""
        return self.tokens not in self.FP8_CURSOR_WORD_OFF_T

    def __init__(self, ring_slots: int, stochastic_rounding: bool, write_diagnostic_fp32_u: bool = False, *,
                 tokens: int = 8, batch_plan: tuple, resident_slots: int, column_inverse: bool = False,
                 inverse_packed_f32x2: bool = False, state_evict_first: bool = False, min_blocks: int = 4,
                 pdl: bool = False, ring_layout: str = "canonical", ring_start_modulus: int | None = None,
                 inverse_branchless_select: bool = False, state_dtype: str = "float16", null_block_id: int = -1,
                 gated_norm_eps: float | None = None, gated_norm_impl: str = "epilogue_lanes",
                 launch_dependents: bool = False, release_qv: bool = False,
                 fp8_norm_correction: bool = True, work_table: str | None = None, layout_pad: int = 0,
                 pdl_trigger: str = "wave", q_attn_scale: float | None = None, history_prewait: bool = False,
                 norm_z_l2: bool = False, fp8_scale_fit: str = "norm", fp8_gram_mma_local: bool = False,
                 fp8_phase: str | None = None, fp8_history_after_wait: bool = False,
                 fp8_norm_spread: bool | None = None, fp8_next_item_prefetch: bool = False,
                 fp8_norm_uaddr: bool | None = None, fp8_phase_remat: str | None = None,
                 cursor_word: bool | None = None, solve_v_lane: bool | None = None,
                 stage_row_limit: bool | None = None, gwait_literal: bool | None = None,
                 fp8_path_order: bool | None = None):
        if not 1 <= tokens <= 8:
            raise ValueError("tokens: 1 <= T <= 8")
        if ring_layout not in RING_LAYOUTS or ring_slots < min_ring_slots(tokens, ring_layout) \
                or (ring_layout == "banked" and ring_slots % 2):
            raise ValueError("ring_layout: canonical with R >= 8 + 2T, or banked with R = 2 S, S >= 8 + T")
        if ring_start_modulus is not None and (ring_layout != "canonical" or ring_start_modulus % ring_slots):
            raise ValueError("ring_start_modulus: canonical only, a multiple of R")
        if state_dtype not in STATE_DTYPES:
            raise ValueError(f"state_dtype: one of {STATE_DTYPES}")
        if null_block_id < -1:
            raise ValueError("null_block_id: >= -1")
        self.null_block_id = null_block_id
        # batch_plan: the launch's B-derived build choices (gdp_batch_plan; GdpStages.batch_plan). B itself is a
        # run-time value (q.shape[0]): the grid, the item loops' bound and the batch tensors' extents.
        self.batch_plan = dict(batch_plan)
        assert set(self.batch_plan) == set(BATCH_PLAN_FIELDS) | (
            set(FP8_BATCH_PLAN_FIELDS) if state_dtype == "float8_e4m3fn" else set()), batch_plan
        # small_batch: one item per resident CTA (no CLC).
        small_batch = not self.batch_plan["clc"]
        # the attention scale as a compile-time constant (GdpStages.q_attn_scale; FP8 path).
        self.q_attn_scale = None if q_attn_scale is None else float(q_attn_scale)
        if type(layout_pad) is not int or not 0 <= layout_pad <= 64:
            raise ValueError("layout_pad: an int in 0..64")
        # layout_pad (bench only): n no-ops at the kernel start (_ptx.layout_pad); 0 = off.
        self.layout_pad = layout_pad
        # The epilogue's gated RMSNorm (GdpStages.gated_norm_eps / gated_norm_impl; None = off).
        self.gated_norm_eps = None if gated_norm_eps is None else float(gated_norm_eps)
        self.gated_norm_impl = gated_norm_impl
        self.launch_dependents = bool(launch_dependents)
        # GdpStages.release_qv: CLC launches only (a small-batch launch's lines are left as they are).
        self.release_qv = bool(release_qv) and not small_batch
        if pdl_trigger not in PDL_TRIGGERS or pdl_trigger == "none":
            raise ValueError(f"pdl_trigger: one of {PDL_TRIGGERS[1:]} (none = launch_dependents off)")
        if pdl_trigger != "wave":
            self.pdl_trigger = pdl_trigger      # (an instance attribute only off the default)
        self.ring_layout = ring_layout
        self.ring_start_modulus = ring_start_modulus
        self.state_dtype = state_dtype
        if not fp8_norm_correction:
            # float8_e4m3fn test option (GdpStages.fp8_norm_correction); an instance attribute only when off.
            self.fp8_norm_correction = False
        if fp8_scale_fit not in GdpStages.FP8_SCALE_FITS:
            raise ValueError(f"fp8_scale_fit: one of {GdpStages.FP8_SCALE_FITS}")
        if fp8_scale_fit != "norm":
            self.fp8_scale_fit = fp8_scale_fit      # (an instance attribute only off the default)
        if fp8_phase not in GdpStages.FP8_PHASES or (fp8_phase is not None and state_dtype != "float8_e4m3fn"):
            raise ValueError(f"fp8_phase: one of {GdpStages.FP8_PHASES} (float8_e4m3fn only)")
        if fp8_phase is not None:
            self.fp8_phase = fp8_phase              # (GdpStages.fp8_phase; an instance attribute only when set)
        self.ring_slots, self.write_diagnostic_fp32_u = ring_slots, write_diagnostic_fp32_u
        self.stochastic_rounding = bool(stochastic_rounding)
        self.tokens = tokens
        # Layouts set by T: the compact panel at T <= 4, the unified old-K / old-U staging at T < 8 (the forms
        # tuned at T3-7; T1 / T2 compile the T3 / T4 forms).
        self.compact_panel = tokens <= 4
        if state_dtype == "float8_e4m3fn" and tokens in NARROW_PANEL_T:
            self.narrow_panel = True        # (an instance attribute only when on)
        self.unified_staging = tokens < 8
        self.column_inverse = column_inverse
        self.inverse_packed_f32x2 = inverse_packed_f32x2 and column_inverse
        self.inverse_branchless_select = inverse_branchless_select and column_inverse
        # state_evict_first takes effect on > 2- and <= EVICT_FIRST_WAVES-wave launches only (FP8 state: launches above
        # EVICT_FIRST_WAVES waves take EVICT_FIRST whatever this option says, see kernel).
        self.state_evict_first = state_evict_first
        self.resident_slots, self.small_batch = resident_slots, small_batch
        # float8_e4m3fn: the path order (gdp_fp8_path_plan: on / off, the builds' request capacity, the parallel
        # build) from the batch plan; B stays a run-time value as on the 16-bit builds.
        if state_dtype == "float8_e4m3fn":
            self.path_order = bool(self.batch_plan["path_order"])
            self.path_cap = int(self.batch_plan["path_cap"])
            self.path_parallel = bool(self.batch_plan["path_parallel"])
            self.one_request = bool(self.batch_plan["one_request"])
        # Short windows on launches of more than 2 waves: one solve / epilogue copy (GdpStages.short_one_copy).
        self.short_one_copy = bool(self.batch_plan["short_one_copy"])
        self.min_blocks = min_blocks
        self.pdl = pdl
        # the caller's work table form (GdpStages.work_table; float8_e4m3fn only).
        assert work_table in (None, "perm", "rec", "rec_aos") and (work_table is None or state_dtype == "float8_e4m3fn")
        self.work_table = work_table
        # (float8_e4m3fn only; instance attributes only when on): history_prewait = the first item's old-K
        # staging before W0's PDL wait on launches of more than 2 waves too (kernel(): many_wave_history); norm_z_l2 =
        # GdpStages.norm_z_l2.
        assert not (history_prewait or norm_z_l2) or state_dtype == "float8_e4m3fn"
        if history_prewait:
            self.history_prewait = True
        if norm_z_l2:
            self.norm_z_l2 = True
        # (float8_e4m3fn only; dispatch.FP8_48_GRAM_MMA_LOCAL, CuTe DSL >= 4.8): fp8_gram_mma_local = the new-Gram
        # TiledMma built in the kernel (GdpStages._fp8_new_gram_mma; see fused.FusedConvGdpKernel.fused_fp8_gram_mma_local).
        assert not fp8_gram_mma_local or state_dtype == "float8_e4m3fn"
        if fp8_gram_mma_local:
            self.fp8_gram_mma_local = True
        # (float8_e4m3fn only; an instance attribute only when on): fp8_next_item_prefetch = next-item prefetch (the class attribute).
        assert not fp8_next_item_prefetch or state_dtype == "float8_e4m3fn"
        if fp8_next_item_prefetch:
            self.fp8_next_item_prefetch = True
        # (float8_e4m3fn only; an instance attribute only when on): fp8_history_after_wait = CLC launches of at most 2
        # waves take the many-wave prologue (state_before_wait; with history_prewait, many_wave_history) instead of
        # history_before_wait (kernel()); no late_first_claim then (prepare_gdp sets it on launches of more than 1.25
        # waves only, where late_first_claim is off anyway). DSL 4.8, B200 H80 B10..B14: the history_before_wait
        # builds spill there (1..11 LDL / 1..4 STL in the math warps' item loop) and this one does not.
        assert not fp8_history_after_wait or state_dtype == "float8_e4m3fn"
        if fp8_history_after_wait:
            self.fp8_history_after_wait = True     # (prepare_gdp passes it on the launches where it acts)
        # (float8_e4m3fn with the "epilogue_lanes" norm only; an instance attribute only when set): fp8_norm_spread =
        # the spread / 8-lane epilogue norm form at any T (GdpStages.norm_spread; None: FP8_NORM_SPREAD_T).
        assert fp8_norm_spread is None or state_dtype == "float8_e4m3fn"
        if fp8_norm_spread is not None:
            self.fp8_norm_spread = bool(fp8_norm_spread)
        # knobc (float8_e4m3fn only; None = the class constant decides; an instance attribute only when set):
        # fp8_norm_uaddr (GdpStages.NORM_SPREAD_UADDR_T / the 8-lane form's unsigned read). Same values either way.
        assert fp8_norm_uaddr is None or (isinstance(fp8_norm_uaddr, bool) and state_dtype == "float8_e4m3fn")
        if fp8_norm_uaddr is not None:
            self.fp8_norm_uaddr_knob = fp8_norm_uaddr
        # instruction-cut options for any state dtype (None = the dtype's default: float8_e4m3fn the class rules,
        # 16-bit off; instance attributes only when set; same values either way): cursor_word (GdpStages._cursor_word;
        # FP8 default off at FP8_CURSOR_WORD_OFF_T), solve_v_lane (SOLVE_V_LANE_SEP_T), stage_row_limit
        # (STAGE_ROW_LIMIT_T; GdpStages._stage_row_limit / _stage_row_limit_16), gwait_literal (16-bit new Gram;
        # GdpStages.gwait_literal_knob).
        for value, attr in ((cursor_word, "cursor_word_knob"), (solve_v_lane, "solve_v_lane_knob"),
                            (stage_row_limit, "stage_row_limit_knob"), (gwait_literal, "gwait_literal_knob")):
            assert value is None or isinstance(value, bool), (attr, value)
            if value is not None:
                setattr(self, attr, value)
        # (float8_e4m3fn only; an instance attribute only when set): GdpStages.fp8_phase_remat, the math item's
        # mbarrier parities re-derived from the cursor at each wait (the math role passes its cursor to _math_item).
        if fp8_phase_remat not in GdpStages.FP8_PHASE_REMATS or (fp8_phase_remat and state_dtype != "float8_e4m3fn"):
            raise ValueError(f"fp8_phase_remat: one of {GdpStages.FP8_PHASE_REMATS} (float8_e4m3fn only)")
        if fp8_phase_remat is not None:
            self.fp8_phase_remat = fp8_phase_remat
        # (float8_e4m3fn only; an instance attribute only when set): fp8_path_order (the class attribute).
        assert fp8_path_order is None or (isinstance(fp8_path_order, bool) and state_dtype == "float8_e4m3fn")
        if fp8_path_order is not None:
            self.fp8_path_order = fp8_path_order

    @cute.jit
    def __call__(self, q, v, log_alpha, beta, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len,
                 ring_start, valid_len, seed, flush_min: Int32, stream, norm_z=None, norm_w=None):
        self._launch(q, v, log_alpha, beta, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len,
                     ring_start, valid_len, seed, flush_min, stream, norm_z, norm_w)

    @cute.jit
    def _launch(self, q, v, log_alpha, beta, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len,
                ring_start, valid_len, seed, flush_min: Int32, stream, norm_z=None, norm_w=None, state_scale=None,
                k_scale=None, q_scale=None, u_scale=None, work_table=None):
        """__call__'s body. FP8 builds also take the row scales and the work table (their compiled entry point is
        Fp8GdpEntry, whose __call__ has those trailing parameters; the 16-bit entry point keeps __call__'s)."""
        # (float32 state: no checkpoint TMA, the math warps read and write it; the atoms are built on the state's bytes
        # viewed as FP16 only to fill the kernel's parameter list and are never used.)
        # float8_e4m3fn: state is the codes' uint8 view and state_scale the FP32 [pool, H, 64] row scales; the code tile
        # and the scale row load by TMA. The code tile stores by TMA too (W0, after store_ready[0]):
        # the store atom on the codes viewed as FP16 is one 64 x 64 FP16 box = SS bytes 0..8191, the code tile's
        # layout (row r at 128 r, SW128); the scale row stores from the math warps.
        tma_scale_load = None
        if cutlass.const_expr(self.state_fp8):
            tma_state_load = self._state_tma_fp8(state)
            tma_state_store = self._state_tma(cute.recast_tensor(state, Float16), cpasync.CopyBulkTensorTileS2GOp())
            tma_scale_load = self._state_scale_tma(state_scale)
        else:
            state_view = state if self.state_dtype != "float32" else cute.recast_tensor(state, Float16)
            tma_state_load = self._state_tma(state_view, cpasync.CopyBulkTensorTileG2SOp())
            tma_state_store = self._state_tma(state_view, cpasync.CopyBulkTensorTileS2GOp())
        # The K window is read straight from the FP16 K ring. k_window: box (1, 1, T, 3, 64) = T ring slots x 3
        # updates x one 64-key half over the ring's (slot, head, ring slot, update, key) modes; k_token: box
        # (1, 1, 1, 3, 64) = one token, for windows that wrap the ring. SMEM rows are 3t + u, 64 FP16 keys = 128 B per
        # row, SW128 (SX's pattern).
        # float8_e4m3fn (E4M3 K / Q codes, uint8 views): one 128-key = 128-B box row per K / Q row (no key halves),
        # the same boxes otherwise (_issue_x_fp8); k_scale / q_scale are the row scales the gate tables read.
        T = self.tokens
        if cutlass.const_expr(self.state_fp8):
            # B = 1 (the batch plan's one_request): q's B mode a static 1, so the Q descriptors drop that rank.
            tma_k_window, tma_k_token, tma_q, tma_q_token = self._x_tma_fp8(
                k_ring, self._fp8_static_extent(q, 1) if cutlass.const_expr(self.one_request) else q)
        else:
            k_window_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
                cute.make_layout((1, 1, T, 3, (64, 1)),
                    stride=(0, 0, 192, 64, (1, 1536))))
            k_token_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
                cute.make_layout((1, 1, 1, 3, (64, 1)),
                    stride=(0, 0, 192, 64, (1, 1536))))
            q_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
                cute.make_layout((1, T, 1, (64, 1)),
                    stride=(0, 64, 0, (1, 512))))
            k_ring_halves = cute.logical_divide(k_ring, (None, None, None, None, 64))
            tma_k_window = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(),
                k_ring_halves, k_window_layout, cta_tiler=(1, 1, T, 3, 64))
            tma_k_token = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(),
                k_ring_halves, k_token_layout, cta_tiler=(1, 1, 1, 3, 64))
            tma_q = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(),
                cute.logical_divide(q, (None, None, None, 64)), q_layout,
                cta_tiler=(1, T, 1, 64))
            # q_token: box (1, 1, 1, 64) = one query row's key half, for windows with valid_len < T.
            q_token_layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0,
                cute.make_layout((1, 1, 1, (64, 1)),
                    stride=(0, 64, 0, (1, 512))))
            tma_q_token = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(),
                cute.logical_divide(q, (None, None, None, 64)), q_token_layout,
                cta_tiler=(1, 1, 1, 64))
        tiled_mma_r, tiled_mma_h, tiled_mma_fold, tiled_mma_hist_gram, tiled_mma_new_gram = \
            self._make_tiled_mmas()
        grid = q.shape[0] * q.shape[2]
        if cutlass.const_expr(self.state_fp8):
            # B is the grid's (run-time); the batch tensors are traced with a static extent (FP8_STATIC_BATCH).
            (q, v, log_alpha, beta, state_indices, out, diagnostic_u, hist_len, ring_start, valid_len,
             q_scale) = [self._fp8_static_extent(t, FP8_STATIC_BATCH) for t in (
                 q, v, log_alpha, beta, state_indices, out, diagnostic_u, hist_len, ring_start, valid_len, q_scale)]
            norm_z = self._fp8_static_extent(norm_z, FP8_STATIC_BATCH * self.tokens)
        self.kernel(q, v, log_alpha, beta, state, state_indices, out, diagnostic_u,
                    k_ring, u_ring, g_ring, hist_len, ring_start, valid_len, seed,
            flush_min, tma_state_load, tma_state_store, tma_k_window, tma_k_token, tma_q, tma_q_token,
            tiled_mma_r, tiled_mma_h, tiled_mma_fold, tiled_mma_hist_gram, tiled_mma_new_gram, norm_z, norm_w,
            state_scale, tma_scale_load, k_scale, q_scale, u_scale, work_table).launch(
                grid=(grid, 1, 1), block=(192, 1, 1),
                min_blocks_per_mp=self.min_blocks, stream=stream, use_pdl=self.pdl,
                **self._fp8_launch_smem())

    @cute.jit
    def _x_tma_fp8(self, k_ring, q):
        """float8_e4m3fn: the X TMA atoms on the E4M3 codes (uint8 views): k_window box (1, 1, T, 3, 128) and k_token
        (1, 1, 1, 3, 128) over k_ring [pool, H, R, 3, 128], q (1, T, 1, 128) and q_token (1, 1, 1, 128) over q [B, T, H,
        128]; SMEM rows of 128 B (one per K / Q row), SW128 (SX8's byte pattern)."""
        T = self.tokens
        swizzle = cute.make_swizzle(3, 4, 3)
        k_window_layout = cute.make_composed_layout(swizzle, 0,
            cute.make_layout((1, 1, T, 3, 128), stride=(0, 0, 384, 128, 1)))
        k_token_layout = cute.make_composed_layout(swizzle, 0,
            cute.make_layout((1, 1, 1, 3, 128), stride=(0, 0, 384, 128, 1)))
        q_layout = cute.make_composed_layout(swizzle, 0, cute.make_layout((1, T, 1, 128), stride=(0, 128, 0, 1)))
        q_token_layout = cute.make_composed_layout(swizzle, 0,
            cute.make_layout((1, 1, 1, 128), stride=(0, 128, 0, 1)))
        load = cpasync.CopyBulkTensorTileG2SOp()
        return (cpasync.make_tiled_tma_atom(load, k_ring, k_window_layout, cta_tiler=(1, 1, T, 3, 128)),
                cpasync.make_tiled_tma_atom(load, k_ring, k_token_layout, cta_tiler=(1, 1, 1, 3, 128)),
                cpasync.make_tiled_tma_atom(load, q, q_layout, cta_tiler=(1, T, 1, 128)),
                cpasync.make_tiled_tma_atom(load, q, q_token_layout, cta_tiler=(1, 1, 1, 128)))

    @cute.jit
    def _issue_x_start(self, sX, dtype, bytes_per_token, tma_k_window, tma_q, tma_q_token, x_full, base, hist_len, lane,
                       opaque_zero, flush_min):
        """_issue_x / _issue_x_fp8's start: the SX base as `dtype` (rebuilt from the per-item opaque zero, as W1's
        descriptor bases: the box destinations are SMEM constants that ptxas would otherwise hoist out of the item loop
        (uniform-register spills)), the small-batch descriptor prefetches (off that path the K-window and Q
        descriptors are prefetched once per CTA, in W0's prologue), the x_full arrivals (lane 0 with expect_tx
        bytes_per_token T), and the window: (x_base, window_slot0, window_fits). Window start slot: canonical (base + P)
        mod R, banked the append slot of the bank. Banked: window_slot0 <= S + 8 and S >= 8 + T, so the window always
        fits (no wrap test is compiled); canonical: the window wraps when window_slot0 + T > R."""
        x_base = cute.recast_ptr(cute.make_ptr(dtype, sX.iterator.toint() + opaque_zero, cute.AddressSpace.smem,
                                               assumed_align=1024), swizzle_=cute.make_swizzle(3, 4, 3))
        if cutlass.const_expr(self.small_batch):
            cpasync.prefetch_descriptor(tma_k_window.atom)
            cpasync.prefetch_descriptor(tma_q.atom)
            cpasync.prefetch_descriptor(tma_q_token.atom)
        if lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(x_full, bytes_per_token * self.tokens)
        else:
            cute.arch.mbarrier_arrive(x_full)
        window_slot0 = self._append_slot0(base, hist_len, flush_min)
        window_fits = True
        if cutlass.const_expr(not self.banked):
            window_fits = window_slot0 + self.tokens <= self.ring_slots
        return x_base, window_slot0, window_fits

    @cute.jit
    def _issue_x_fp8(self, sX, tma_k_window, tma_k_token, tma_q, tma_q_token, x_full, batch_idx, head_idx, slot,
                     base, hist_len, valid_len, lane, opaque_zero, evict_first: cutlass.Constexpr = False,
                     flush_min=None):
        """float8_e4m3fn: _issue_x on the E4M3 codes. SX8 = SX bytes 0..4095, row r (K rows 3t + u, Q rows from
        query_row) at 128 r, 16-B chunk c at c ^ r % 8 (SW128). One box per K window / Q block (no key halves):
        expect_tx 512 T. Dead tokens' boxes start at key 128 (out of bounds: zero-filled), as _issue_x's key 64."""
        x_base, window_slot0, window_fits = self._issue_x_start(
            sX, cutlass.Uint8, 512, tma_k_window, tma_q, tma_q_token, x_full, base, hist_len, lane, opaque_zero,
            flush_min)
        if window_fits and (self.short_one_copy or valid_len == self.tokens):
            window = cute.domain_offset((0, 0, window_slot0, 0, 0), tma_k_window.tma_tensor)
            tma_copy(tma_k_window.atom,
                cute.local_tile(window[slot, head_idx, None, None, None], (self.tokens, 3, 128), (0, 0, 0)),
                cute.make_tensor(x_base, tma_k_window.smem_layout.outer), x_full, evict_first=evict_first)
        else:
            if cutlass.const_expr(self.small_batch):
                cpasync.prefetch_descriptor(tma_k_token.atom)
            for token in cutlass.range(self.tokens, unroll=1):
                ring_slot = self._ring_wrap(window_slot0 + token)
                dead_key = sel(token < valid_len, 0, 128, Int32)
                if cutlass.const_expr(self.short_one_copy):
                    dead_key = Int32(0)
                window = cute.domain_offset((0, 0, ring_slot, 0, dead_key), tma_k_token.tma_tensor)
                tma_copy(tma_k_token.atom,
                    cute.local_tile(window[slot, head_idx, None, None, None], (1, 3, 128), (0, 0, 0)),
                    cute.make_tensor(x_base + token * 384, tma_k_token.smem_layout.outer), x_full,
                    evict_first=evict_first)
        if self.short_one_copy or valid_len == self.tokens:
            tma_copy(tma_q.atom, tma_q.tma_tensor[batch_idx, None, head_idx, None],
                cute.make_tensor(x_base + 128 * self.query_row, tma_q.smem_layout.outer), x_full,
                evict_first=evict_first)
        else:
            for token in cutlass.range(self.tokens, unroll=1):
                dead_key = sel(token < valid_len, 0, 128, Int32)
                q_rows = cute.domain_offset((0, token, 0, dead_key), tma_q_token.tma_tensor)
                tma_copy(tma_q_token.atom,
                    cute.local_tile(q_rows[batch_idx, None, head_idx, None], (1, 128), (0, 0)),
                    cute.make_tensor(x_base + (128 * self.query_row + 128 * token), tma_q_token.smem_layout.outer),
                    x_full, evict_first=evict_first)

    @cute.jit
    def _issue_x(self, sX, tma_k_window, tma_k_token, tma_q, tma_q_token, x_full, batch_idx, head_idx, slot, base,
                 hist_len, valid_len, lane, opaque_zero, evict_first: cutlass.Constexpr = False, flush_min=None):
        """The item's X tile into SX by TMA: K rows 3t + u from the K-ring window (slots (base + hist_len + t) mod R,
        the conv's normalized FP16 K), Q rows from query_row (q_buf, normalized and scaled FP16), for every valid_len.

        The K and Q rows of a token t >= valid_len must be +0: the ring and q_buf hold stale (possibly non-finite)
        data there, and exact-zero panel entries multiply them in the solve's k8 blocks (dead K sources everywhere;
        the compact panel's query rows are sources of block 1), so a NaN would reach live targets. short_one_copy's
        unmasked solve also needs them +0. On launches of more
        than 2 waves (short_one_copy) the boxes do not depend on valid_len (T-slot K boxes unless the window wraps, the
        T-row Q box) and W1 zeroes the dead rows after x_full (GdpStages._zero_short_x). Otherwise a window with
        valid_len < T is issued token by token, K and Q, and a dead token's boxes start at key 64 of their 64-key half:
        the innermost tensor-map dimension (extent 64, never merged or dropped, unlike a size-1 batch or pool mode), so
        the whole box is out of bounds and TMA fills it with zeros (the full box still counts toward the transaction
        bytes). x_full counts 32 arrivals per item: lane 0 with expect_tx 1024 T bytes, 31 plain arrivals.
        """
        x_base, window_slot0, window_fits = self._issue_x_start(
            sX, Float16, 1024, tma_k_window, tma_q, tma_q_token, x_full, base, hist_len, lane, opaque_zero, flush_min)
        # K rows 3t + u of key half h land at SX + 2048 h + 192 t (elements); Q rows at 64 * query_row. Every box
        # destination is 128-B aligned and the SW128 swizzle is address-based, so the per-token boxes write the same
        # bytes as one T-slot box.
        # short_one_copy: every unwrapped window takes the T-slot boxes and every window the T-row Q box, whatever
        # valid_len; W1 zeroes the rows of tokens >= valid_len after x_full (GdpStages._zero_short_x). A wrapped window
        # still goes token by token, with every token's keys.
        if window_fits and (self.short_one_copy or valid_len == self.tokens):
            window = cute.domain_offset((0, 0, window_slot0, 0, (0, 0)), tma_k_window.tma_tensor)
            for half in cutlass.range_constexpr(2):
                tma_copy(tma_k_window.atom,
                    cute.local_tile(window[slot, head_idx, None, None, (None, half)], (self.tokens, 3, 64), (0, 0, 0)),
                    cute.make_tensor(x_base + half * 2048, tma_k_window.smem_layout.outer), x_full,
                    evict_first=evict_first)
        else:
            # Wrapped or short window: token by token (2T boxes of 3 x 64 FP16), a rolled loop (T iterations x 2
            # halves). A token >= valid_len reads keys 64..127 of its half: out of bounds, zero-filled.
            if cutlass.const_expr(self.small_batch):
                cpasync.prefetch_descriptor(tma_k_token.atom)
            for token in cutlass.range(self.tokens, unroll=1):
                ring_slot = self._ring_wrap(window_slot0 + token)
                dead_key = sel(token < valid_len, 0, 64, Int32)
                if cutlass.const_expr(self.short_one_copy):
                    dead_key = Int32(0)
                window = cute.domain_offset((0, 0, ring_slot, 0, (dead_key, 0)), tma_k_token.tma_tensor)
                for half in cutlass.range_constexpr(2):
                    tma_copy(tma_k_token.atom,
                        cute.local_tile(window[slot, head_idx, None, None, (None, half)], (1, 3, 64), (0, 0, 0)),
                        cute.make_tensor(x_base + (half * 2048 + token * 192), tma_k_token.smem_layout.outer),
                        x_full, evict_first=evict_first)
        if self.short_one_copy or valid_len == self.tokens:
            for half in cutlass.range_constexpr(2):
                tma_copy(tma_q.atom,
                    tma_q.tma_tensor[batch_idx, None, head_idx, (None, half)],
                    cute.make_tensor(x_base + half * 2048 + 64 * self.query_row, tma_q.smem_layout.outer), x_full,
                    evict_first=evict_first)
        else:
            # Short window: query rows token by token; a token >= valid_len reads keys 64..127 of its half (out of
            # bounds, zero-filled).
            for token in cutlass.range(self.tokens, unroll=1):
                dead_key = sel(token < valid_len, 0, 64, Int32)
                q_rows = cute.domain_offset((0, token, 0, (dead_key, 0)), tma_q_token.tma_tensor)
                for half in cutlass.range_constexpr(2):
                    tma_copy(tma_q_token.atom,
                        cute.local_tile(q_rows[batch_idx, None, head_idx, (None, half)], (1, 64), (0, 0)),
                        cute.make_tensor(x_base + (half * 2048 + 64 * self.query_row + 64 * token),
                                         tma_q_token.smem_layout.outer),
                        x_full, evict_first=evict_first)

    @cute.jit
    def _map_claimed_pair(self, ctx, next_item, lane):
        """GdpStages claim hook: the path order maps the claimed grid index to its item (the sentinel stays); the batch
        is left to the caller (None: item // H, as without the order)."""
        if cutlass.const_expr(self.path_order):
            return self._path_order_item(ctx, next_item), None
        return next_item, None

    @cute.jit
    def _path_order_build(self, ctx, flush_min, lane):
        """W0 (32 lanes), once per CTA: sPathOrder[rank] = request in a two-ended flush-first order: flush requests
        (hist_len >= flush_min) take ranks 0, 1, .., the others ranks B - 1, B - 2, .. (each in request order; any
        bijection writes the same bytes, only the paths' grouping matters), so one pass needs no flush total. Lane l
        reads request 32 i + l (coalesced); a rolled loop over groups of 32 chunks (the group's loads in flight); per
        chunk one ballot, two popcounts and one STS: bounded code and registers at any B (s7's lane build
        unrolled B / 32 loads per lane with a serial rank chain). Groups are balanced."""
        B = ctx["path_batch"]
        # balanced groups (as _path_order_copy): NG passes of G = ceil(NK / NG) <= PATH_ORDER_BUILD_GROUP
        # chunks (32 + a partial group, i.e. up to 31 clamped dead chunks per launch). One pass (NK <= 32)
        # unchanged. (An anti-spill form, opaque trip count + tid_x_opaque lane, is spill-free at T8 B1792..2048 but
        # +0.4..+0.9 % slower than this loop at T6 / T7 / T8: SASS, T8 B1152, the opaque trip count hides g's
        # range, so LLVM cannot drop the per-chunk request < B checks: +134 instructions (clamp SEL, 4 ISETP
        # forms, 150 vs 28 predicated instructions), all in this pre-barrier build that every CTA runs serially before
        # its start; the rest of the kernel is +2. Two-pass builds run as _path_order_build_part instead, except
        # at T8 up to 48 chunks.)
        # (G from the capacity's NK = path_cap / 32 chunks, compile-time; NG passes of G for the run-time B,
        # _path_groups.)
        G, NG = self._path_groups(B)
        hist_len, sOrder = ctx["hist_len"], ctx["sPathOrder"]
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
                if request < B:
                    sOrder[sel(is_flush, f_before + mine, B - 1 - n_before - (lane - mine), Int32)] = \
                        Int16(request)
                here = Int32(cute.arch.popc(ballot))
                f_before = f_before + here
                n_before = n_before + (32 - here)
        cute.arch.sync_warp()

    def _path_groups(self, batch):
        """(G, NG) of the W0 build and the copy: the capacity's NK = path_cap / 32 chunks in balanced passes, G =
        ceil(NK / ceil(NK / PATH_ORDER_BUILD_GROUP)) chunks per pass (compile-time: the pass's loads in flight), and
        NG = ceil(ceil(B / 32) / G) passes for the run-time B (the compile-time 1 when the capacity is one pass)."""
        NK = self.path_cap // 32
        G = -(-NK // -(-NK // PATH_ORDER_BUILD_GROUP))
        if NK <= G:
            return G, 1
        return G, (((batch + 31) >> 5) + (G - 1)) // G

    def _path_order_parallel(self, ctx):
        """the in-kernel build runs as _path_order_build_part on W0 + the 4 math warps (the batch plan's
        path_parallel: more than PATH_ORDER_PARALLEL_FROM_CHUNKS_T[T] chunks, default PATH_ORDER_BUILD_GROUP).
        Trace-time."""
        return self.path_parallel

    @cute.jit
    def _path_order_build_part(self, ctx, flush_min, lane, part):
        """part `part` (0 = W0, 1..4 = math warps 2..5) of the two-ended flush-first order build,
        chunks [part C, part C + C) (C = ceil(NK / 5), NK = ceil(B / 32); run-time B, the unrolled chunks cover the
        capacity's ceil(path_cap / 160) and those past C or B are masked: no copy, no flag, no store). Each part stages its requests' hist_len in SKT (4-B cp.async,
        no register per load in flight), counts its flush requests (ballot + popc per chunk, independent), publishes
        the count in SKT word 3072 + part, syncs named barrier 1, takes its prefix (flush ranks before it, non-flush
        ranks after it), writes its ranks as _path_order_build does, and syncs barrier 1 again (the table is then
        complete for W0's first-item map). Barrier 1 has 192 threads: W1 joins both syncs (with only W0 + the math warps,
        160 threads, racecheck flagged W0's mailbox stores -> W1's reads across the prologue barrier). Same bytes as
        _path_order_build (the same bijection). SKT has no other user before the prologue barrier; W0's first SKT
        staging follows this in its program order."""
        B = ctx["path_batch"]
        P = PATH_ORDER_PARALLEL_WARPS
        CC = -(-(self.path_cap // 32) // P)
        C = Int32(Uint32(((B + 31) >> 5) + (P - 1)) // Uint32(P))
        hist_len, sOrder = ctx["hist_len"], ctx["sPathOrder"]
        stage = cute.make_tensor(cute.recast_ptr(ctx["sKt"].iterator, swizzle_=None, dtype=Int32),
                                 cute.make_layout(4096))
        below = cute.arch.lanemask_lt()
        part = Int32(part)
        first = part * C
        for j in cutlass.range_constexpr(CC):
            request = (first + j) * 32 + lane
            if (C > j) & (request < B):
                source = cute.make_tensor(hist_len.iterator + cute.crd2idx(request, hist_len.layout),
                                          cute.make_layout(1))
                cute.copy(cute.make_copy_atom(cpasync.CopyG2SOp(), Int32, num_bits_per_copy=32), source,
                          cute.make_tensor(stage.iterator + request, cute.make_layout(1)))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        flags = []
        for j in cutlass.range_constexpr(CC):
            request = (first + j) * 32 + lane
            mine = (C > j) & (request < B)
            flags.append(mine & (stage[sel(mine, request, Int32(0), Int32)] >= flush_min))
        count = Int32(0)
        for j in cutlass.range_constexpr(CC):
            count = count + Int32(cute.arch.popc(Uint32(cute.arch.vote_ballot_sync(flags[j]))))
        if lane == 0:
            stage[3072 + part] = count
        named_barrier_sync(NBAR_PATH_ORDER, 192)
        f_before = Int32(0)
        for q in cutlass.range_constexpr(P - 1):
            f_before = f_before + sel(q < part, stage[3072 + q], Int32(0), Int32)
        # Live requests before this part, minus its flush ones.
        n_before = sel(first * 32 < B, first * 32, B, Int32) - f_before
        for j in cutlass.range_constexpr(CC):
            request = (first + j) * 32 + lane
            mine_j = (C > j) & (request < B)
            is_flush = mine_j & (stage[sel(mine_j, request, Int32(0), Int32)] >= flush_min)
            ballot = Uint32(cute.arch.vote_ballot_sync(is_flush))
            mine = Int32(cute.arch.popc(ballot & below))
            if mine_j:
                sOrder[sel(is_flush, f_before + mine, B - 1 - n_before - (lane - mine), Int32)] = \
                    Int16(request)
            here = Int32(cute.arch.popc(ballot))
            f_before = f_before + here
            n_before = n_before + (32 - here)
        named_barrier_sync(NBAR_PATH_ORDER, 192)

    @cute.jit
    def _path_order_copy(self, ctx, lane):
        """ perm: W0 (32 lanes), once per CTA: sPathOrder[rank] = the caller's work_table[rank] (int32 [B]
        flush-first permutation), coalesced, in balanced groups of at most 32 chunks (loads in flight), rolled: bounded
        code."""
        B = ctx["path_batch"]
        # balanced groups (NG passes of G <= 32 chunks, _path_groups): with 32 + a partial group the copy spilled at
        # T8 (B1152: 8 LDL) and cost +2.3 % post vs no order (H8); balanced: spill-free, -1.4 % (B1152) .. -0.4 %
        # (H20 B1536) vs no order.
        G, NG = self._path_groups(B)
        table, sOrder = ctx["work_table"], ctx["sPathOrder"]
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
                if rank < B:
                    sOrder[rank] = Int16(values[j])
        cute.arch.sync_warp()

    def _path_order_item(self, ctx, index):
        """The item of grid index `index` in the flush-first request order: request sPathOrder[index // H], head
        index % H (one LDS; an unsigned divide by the constant H). The exit sentinel ITEM_END (a failed CLC claim):
        unchanged. Every other index is the CTA's own or a CLC-claimed one, both < B H (the grid), so the live test
        compares with the constant ITEM_END, not the run-time item count."""
        H = ctx["num_heads"]
        live = index < ITEM_END
        idx = sel(live, index, Int32(0), Int32)
        rank = Int32(Uint32(idx) // Uint32(H))
        request = Int32(ctx["sPathOrder"][rank])
        return sel(live, request * H + (idx - rank * H), index, Int32)

    @cute.kernel
    def kernel(self, q: cute.Tensor, v: cute.Tensor, log_alpha: cute.Tensor, beta: cute.Tensor, state: cute.Tensor,
               state_indices: cute.Tensor, out: cute.Tensor, diagnostic_u: cute.Tensor, k_ring: cute.Tensor,
               u_ring: cute.Tensor, g_ring: cute.Tensor, hist_len: cute.Tensor, ring_start: cute.Tensor,
               valid_len: cute.Tensor, seed: cute.Tensor, flush_min: Int32, tma_state_load: cpasync.TmaInfo,
               tma_state_store: cpasync.TmaInfo, tma_k_window: cpasync.TmaInfo, tma_k_token: cpasync.TmaInfo,
               tma_q: cpasync.TmaInfo, tma_q_token: cpasync.TmaInfo, tiled_mma_r: cute.TiledMma,
               tiled_mma_h: cute.TiledMma, tiled_mma_fold: cute.TiledMma, tiled_mma_hist_gram: cute.TiledMma,
               tiled_mma_new_gram: cute.TiledMma, norm_z, norm_w,
               state_scale, tma_scale_load, k_scale, q_scale, u_scale, work_table):
        if cutlass.const_expr(self.layout_pad):
            layout_pad(self.layout_pad)        # bench-only code-placement knob; 0 = nothing
        tidx, _, _ = cute.arch.thread_idx()
        first_item, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(tidx // 32)
        # Linear item = batch * heads + head (a request's heads are adjacent items).
        num_heads = q.shape[2]
        # The item count B H: a run-time value (the grid; the last-wave test; the CLC loops end at ITEM_END). The
        # choices that depend on it are the batch plan's (gdp_batch_plan), made on the host.
        num_items = q.shape[0] * num_heads
        if cutlass.const_expr(self.state_fp8):
            num_items = Int32(cute.arch.grid_dim()[0])     # (q's extent is the static FP8_STATIC_BATCH)
        # One item per CTA on the small-batch path: the next item, item + grid, does not exist.
        item_stride = num_items
        use_clc = self._clc_enabled()
        loop_end = self._loop_end(use_clc)
        assert self.small_batch or use_clc, "a launch is one item per CTA or claims items by CLC"
        # history_before_wait (launches of at most 2 waves): W0 issues the first item's metadata, old-K and checkpoint
        # loads before its PDL wait; W1 and the math warps wait at their role entry.
        history_before_wait = (not use_clc) or (bool(self.batch_plan["history_before_wait"])
                                                and not getattr(self, "fp8_history_after_wait", False))
        # state_before_wait (more than 2 waves): every role waits after the prologue barrier, and W0 issues only the
        # first item's checkpoint TMA before its wait.
        state_before_wait = not history_before_wait
        # many_wave_history (history_prewait): on those launches W0 also issues the first item's old-K
        # staging before its wait, keeping the many-wave structure (the CLC loop's state_issued path; the
        # history_before_wait loop above 2 waves spills: 6 LDL / 3 STL at T8 B128, +3.2 % post).
        many_wave_history = state_before_wait and self.history_prewait
        # late_first_claim (float8_e4m3fn, CLC launches of at most 1.25 waves): a CTA's first active item issues its
        # CLC query after its inverse instead of at the item's top. At the PDL release many CTAs of such a launch are
        # not resident yet (their SMs are still draining the conv); a query issued at once cancels them, so ~150 of the
        # 640 items at B8 H80 ran as second items while ~100 slots stayed idle. Issued later, the queries
        # claim only the true surplus. A flush first item does not claim at all (_w0_item), so no surplus item queues
        # behind the launch's longest items. Above ~1.25 waves most CTAs run a second item and the late claim delays
        # it (B12 / B14 slower), so those launches keep the early query.
        late_first_claim = self.state_fp8 and use_clc and history_before_wait \
            and bool(self.batch_plan["late_claim_waves"])
        # EVICT_FIRST on the X-window and checkpoint TMAs of > 2-wave launches of at most EVICT_FIRST_WAVES waves
        # (state_evict_first), and for an FP8 state on every launch above EVICT_FIRST_WAVES waves (below).
        evict_first = self.state_evict_first and state_before_wait and bool(self.batch_plan["evict_first"])
        if cutlass.const_expr(self.state_fp8 and self.batch_plan["evict_all"]):
            # FP8 state: no upper wave bound. B512 H80 (R / tbl) T1..T6 0.15-0.24 % post faster
            # , T7 / T8 tie; launches of <= EVICT_FIRST_WAVES waves are unchanged.
            evict_first = state_before_wait
        # The X issue: the E4M3 codes' boxes (float8_e4m3fn) or the FP16 halves' (trace-time choice).
        issue_x = self._issue_x_fp8 if self.state_fp8 else self._issue_x
        smem_plan = self._smem_plan()
        smem, sState, sX, sMailbox, item_retire, tmem_holding_buf = (
            smem_plan[n] for n in ("smem", "sState", "sX", "sMailbox", "item_retire", "tmem_holding_buf"))
        sX_rows, sX_rows_layout, x_full, state_full, r_done = (
            smem_plan[n] for n in ("sX_rows", "sX_rows_layout", "x_full", "state_full", "r_done"))
        clc_resp, clc_mbar = smem_plan["clc_resp"], smem_plan["clc_mbar"]
        # early_x_full (no CLC, i.e. one item per CTA): completion of item 0's early X TMA, issued in W0's prologue
        # after the PDL wait (the window slot needs item 0's ring_start and P) when item 0 is active.
        # Count 32: lane 0's expect_tx (1024 T bytes) + 31 arrivals, as on x_full's TMA path. W1 waits it (parity 0)
        # once per CTA and then completes x_full phase 0 on W0's behalf.
        early_x_full = None
        if cutlass.const_expr(not use_clc):
            early_x_full = smem.allocate_array(Int64, 1)
        if cutlass.const_expr(self.state_fp8 and self.fp8_gram_mma_local):
            tiled_mma_new_gram = self._fp8_new_gram_mma()      # (option fp8_gram_mma_local)
        ctx = dict(smem_plan, q=q, v=v, log_alpha=log_alpha, beta=beta, out=out, diagnostic_u=diagnostic_u,
                   k_ring=k_ring, u_ring=u_ring, g_ring=g_ring, seed=seed,
                   tma_state_load=tma_state_load, tma_state_store=tma_state_store, tma_k_window=tma_k_window,
                   tma_k_token=tma_k_token, tma_q=tma_q, tma_q_token=tma_q_token, tiled_mma_r=tiled_mma_r,
                   tiled_mma_h=tiled_mma_h, tiled_mma_fold=tiled_mma_fold, tiled_mma_hist_gram=tiled_mma_hist_gram,
                   tiled_mma_new_gram=tiled_mma_new_gram,
                   state_indices=state_indices, hist_len=hist_len, ring_start=ring_start, valid_len=valid_len,
                   num_items=num_items, num_heads=num_heads, evict_first=evict_first)
        if cutlass.const_expr(self.banked):
            ctx["flush_min"] = flush_min
        if cutlass.const_expr(self.state_narrowed):
            ctx["state"] = state
        if cutlass.const_expr(self.state_fp8):
            ctx["state_scale"], ctx["tma_scale_load"] = state_scale, tma_scale_load
            ctx["k_scale"], ctx["q_scale"], ctx["u_scale"] = k_scale, q_scale, u_scale
            # the U-scale address delta, once per CTA (FP8_U_SCALE_FROM_RING).
            ctx["u_scale_delta"] = self._fp8_u_scale_delta(ctx)
        if cutlass.const_expr(self.gated_norm_eps is not None):
            ctx["norm_z"], ctx["norm_w"] = norm_z, norm_w
        # path order (PATH_ORDER_MAX_BATCH): float8_e4m3fn CLC launches of at most the cap's requests (the batch
        # plan's path_order, gdp_fp8_path_plan). The table is SS bytes 8192 .. 8192 + 2 B (FP8 SS uses bytes 0..8191
        # only: the code tile; map).
        assert not self.path_order or use_clc
        # the item a CTA starts with is mapped (path order or work-table record) and published in mailbox
        # word 5 of buffer 0.
        first_mapped = self.path_order or self.work_table in REC_FORMS
        if cutlass.const_expr(self.work_table is not None):
            ctx["work_table"] = work_table
        if cutlass.const_expr(self.path_order):
            # (SS bytes 8192.. are GdpStages' fp8_free_ss region with the "inplace" FP8 layout, the separate
            # GDP's default; the "compact" layout would put another buffer there.)
            assert self._fp8_layout() == "inplace", "the separate GDP's path order needs fp8_smem_layout 'inplace'"
            # the request count B (run-time) and the table, at the builds' capacity path_cap (>= B)
            ctx["path_batch"] = Int32(Uint32(num_items) // Uint32(num_heads))
            ctx["sPathOrder"] = cute.make_tensor(
                cute.recast_ptr(sState.iterator, swizzle_=None, dtype=Int16) + 4096, cute.make_layout(self.path_cap))
        if cutlass.const_expr(self.small_batch):
            # The small-batch path runs exactly one item per CTA (grid == items, no CLC).
            assert not use_clc
        if warp_idx == 1:
            cute.arch.alloc_tmem(128, tmem_holding_buf)
            cute.arch.relinquish_tmem_alloc_permit()
        if warp_idx == 0:
            if cutlass.const_expr(self.path_order):
                # The flush-first request order (metadata only, before the PDL wait), then this CTA's first item,
                # published in mailbox word 5 of buffer 0 (first rewritten by the CTA's second claim, after item 0's
                # retire). perm: copied from the caller's table instead of built.
                if cutlass.const_expr(self.work_table == "perm"):
                    self._path_order_copy(ctx, tidx % 32)
                elif cutlass.const_expr(self._path_order_parallel(ctx)):
                    self._path_order_build_part(ctx, flush_min, tidx % 32, 0)
                else:
                    self._path_order_build(ctx, flush_min, tidx % 32)
                first_item = self._path_order_item(ctx, first_item)
                if tidx == 0:
                    sMailbox[5, 0] = first_item
            if cutlass.const_expr(self.work_table in REC_FORMS):
                # rec: the first item and its words from the caller's record of rank blockIdx // H.
                first_item, first_rec = self._wt_map(ctx, first_item)
                if tidx == 0:
                    sMailbox[5, 0] = first_item
                first_batch = first_rec[0]
                first_slot = first_rec[1]
                first_hist_len = first_rec[2] & Int32(0xFFFF)
                first_base = first_rec[3]
                first_valid_len = first_rec[2] >> 16
            else:
                if cutlass.const_expr(self.state_fp8):
                    first_batch = (first_item & Int32(0x0FFFFFFF)) // num_heads      # (unsigned divide)
                else:
                    first_batch = first_item // num_heads
                first_slot = Int32(state_indices[first_batch])
                first_hist_len = Int32(hist_len[first_batch])
                first_base = Int32(ring_start[first_batch])
                if cutlass.const_expr(self.banked):
                    # banked: the ring_start argument carries the request's bank word; the stages take the history
                    # origin.
                    first_base = self._ring_origin(first_base)
                else:
                    first_base = self._ring_cursor(first_base)
                first_valid_len = Int32(valid_len[first_batch])
            # The checkpoint load / store TMA descriptors are prefetched here (prefetch.tensormap only: no data, no
            # ordering), so item 0's checkpoint TMA does not start with a cold descriptor fetch. On the small-batch
            # path the K-window / Q descriptors are prefetched by the X issue (_issue_x). bfloat16: loaded by TMA,
            # stored by the fold drain (no store TMA); float32: no checkpoint TMA.
            if cutlass.const_expr(not self.state_narrowed):
                cpasync.prefetch_descriptor(tma_state_load.atom)
                cpasync.prefetch_descriptor(tma_state_store.atom)
            elif cutlass.const_expr(self.state_dtype == "bfloat16"):
                cpasync.prefetch_descriptor(tma_state_load.atom)
            elif cutlass.const_expr(self.state_fp8):
                cpasync.prefetch_descriptor(tma_state_load.atom)
                cpasync.prefetch_descriptor(tma_scale_load.atom)
            if cutlass.const_expr(not self.small_batch):
                # Off the small-batch path every TMA descriptor W0 uses is prefetched once per CTA, here. The window
                # descriptors are kernel parameters (no layer data), so they are prefetched before the PDL wait.
                cpasync.prefetch_descriptor(tma_k_window.atom)
                cpasync.prefetch_descriptor(tma_k_token.atom)
                cpasync.prefetch_descriptor(tma_q.atom)
                cpasync.prefetch_descriptor(tma_q_token.atom)
            with cute.arch.elect_one():
                # x_full: 32 W0 lanes per item (the X TMA's expect_tx lane + 31 arrivals).
                self._init_barriers(smem_plan, 32, use_clc)
                if cutlass.const_expr(not use_clc):
                    cute.arch.mbarrier_init(early_x_full, 32)
                cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(history_before_wait):
                # Item 0's history loads (old K, checkpoint) before W0's griddepcontrol.wait. The conv writes only
                # q_buf, v_buf and the K-ring window slots (base + P + t) mod R, which are disjoint from the history
                # slots base .. base + P - 1 since P + T <= R. Item 0's body skips these loads (history_preissued /
                # state_preissued on the small-batch path, history_issued in the loop).
                cute.arch.sync_warp()
                if first_slot >= self.live_min:
                    self._w0_loads(ctx, self._phase_flag(first_hist_len, flush_min), first_item % num_heads, first_slot, first_base,
                                   first_hist_len, tidx % 32)
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(not use_clc):
                # Item 0's X window, right after the PDL wait (the window slot needs base and P), for an active item
                # 0. SX has no other writer before item 0's X issue (which skips this case) and no reader before
                # x_full(0), which W1 completes after early_x_full(0).
                cute.arch.sync_warp()
                if first_slot >= self.live_min:
                    issue_x(sX, tma_k_window, tma_k_token, tma_q, tma_q_token, early_x_full, first_batch,
                                  first_item % num_heads, first_slot, first_base, first_hist_len, first_valid_len,
                                  tidx % 32, Int32(0), flush_min=flush_min)
            if tidx == 0:
                sMailbox[MB_SLOT, 0] = first_slot
                sMailbox[MB_HIST_LEN, 0] = first_hist_len
                sMailbox[MB_BASE, 0] = first_base
                sMailbox[MB_VALID_LEN, 0] = first_valid_len
                sMailbox[MB_OPAQUE_ZERO, 0] = Int32(0)
                sMailbox[MB_OPAQUE_ZERO, 1] = Int32(0)
        if cutlass.const_expr(self.path_order and self.work_table != "perm" and self._path_order_parallel(ctx)):
            # the math warps' parts of the order build (W0 runs part 0 above).
            if warp_idx >= 2:
                self._path_order_build_part(ctx, flush_min, tidx % 32, warp_idx - 1)
            elif warp_idx == 1:
                named_barrier_sync(NBAR_PATH_ORDER, 192)
                named_barrier_sync(NBAR_PATH_ORDER, 192)
        if cutlass.const_expr(self.tokens < 8):
            if warp_idx >= 2:
                self._zero_dead_x_rows(sX_rows, sX_rows_layout, tidx - 64)
        cute.arch.barrier()
        if cutlass.const_expr(first_mapped):
            # Every role's first item: W0's mapped one (mailbox word 5, buffer 0).
            first_item = sMailbox[5, 0]
        # Loop cursor = item << 3 | phase bits, identical in every role (all per-item decisions are uniform). Phase
        # bits:
        #   bit0: parity of processed items -> every once-per-item barrier
        #   bit1: parity of processed flush items -> fold_done / fold_free / store_ready, and gram_a_ready (16-bit
        #         states: it completes once per flush item and twice per non-flush item; float8_e4m3fn: once per
        #         non-flush item only, waited with bit0 ^ bit1 = the non-flush parity)
        #   bit2: mailbox buffer of the current item
        if warp_idx == 0:
            if cutlass.const_expr(state_before_wait):
                # The first item's checkpoint TMA before W0's PDL wait (the checkpoint is not a layer output). SS has
                # no writer or reader before item 0 in a fresh CTA; a padding item 0 (slot < live_min) issues nothing.
                # Item 0's _w0_item skips it (state_issued).
                first_state_slot = sMailbox[MB_SLOT, 0]
                if first_state_slot >= self.live_min:
                    first_head = first_item % num_heads
                    if cutlass.const_expr(many_wave_history):
                        # old K too (ring history slots, disjoint from the conv's window slots, as on the
                        # history_before_wait path); mailbox words 1 / 2 = item 0's P and history origin.
                        self._w0_loads(ctx, self._phase_flag(sMailbox[1, 0], flush_min), first_head, first_state_slot,
                                       sMailbox[2, 0], sMailbox[1, 0], tidx % 32)
                    else:
                        self._w0_loads(ctx, False, first_head, first_state_slot, Int32(0), Int32(0), tidx % 32,
                                       False, True)
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.small_batch):
                cursor = first_item << 3
                # One item per CTA (grid == items): W0's item body once, without the item loop.
                (mailbox_buf, item, head_idx, batch_idx, slot, item_hist_len, item_base, item_valid_len, tid,
                 opaque_zero) = self._item_header(sMailbox, cursor, num_heads)
                self._maybe_launch_dependents(item, num_items)
                lane = tid % 32
                flush = self._phase_flag(item_hist_len, flush_min)
                # The item's X is already in flight (early_x_full): W1 completes x_full.
                next_item = item + item_stride
                next_slot = Int32(-1)
                next_hist_len = Int32(0)
                next_base = Int32(0)
                next_valid_len = Int32(0)
                if next_item < num_items:
                    if cutlass.const_expr(self.state_fp8):
                        next_batch = (next_item & Int32(0x0FFFFFFF)) // num_heads
                    else:
                        next_batch = next_item // num_heads
                    next_slot = Int32(state_indices[next_batch])
                    next_hist_len = Int32(hist_len[next_batch])
                    next_base = Int32(ring_start[next_batch])
                    if cutlass.const_expr(self.banked):
                        next_base = self._ring_origin(next_base)
                    else:
                        next_base = self._ring_cursor(next_base)
                    next_valid_len = Int32(valid_len[next_batch])
                if slot >= self.live_min:
                    phase = cursor & 1
                    flush_phase = (cursor >> 1) & 1
                    # Item 0's checkpoint TMA and old-K staging were issued in W0's prologue.
                    self._w0_item(ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len, item_valid_len,
                                  lane, phase, flush_phase,
                                  state_preissued=True, history_preissued=True)
                if lane == 0:
                    self._publish_next(sMailbox, 1 - mailbox_buf, next_slot, next_hist_len, next_base, next_valid_len)
                # Orders lane 0's mailbox stores before the other W0 lanes read them.
                cute.arch.sync_warp()
                cursor = (cursor + item_stride * 8) ^ (
                    Int32(4) | sel(slot >= self.live_min, sel(flush, 3, 1, Int32), 0, Int32))
            else:
                cursor = first_item << 3
                previous_active = Boolean(False)
                clc_phase = Int32(0)
                pf_on = bool(self.state_fp8 and state_before_wait and self.fp8_next_item_prefetch
                             and self.fp8_phase is None and self._bal_scale())
                previous_flush = Boolean(False)
                for phase_path in self._phase_paths():
                    while self._phase_loop_cond(sMailbox, cursor, loop_end, flush_min, phase_path):
                        (mailbox_buf, item, head_idx, batch_idx, slot, item_hist_len, item_base, item_valid_len, tid,
                         opaque_zero) = self._item_header(sMailbox, cursor, num_heads)
                        self._maybe_launch_dependents(item, num_items)
                        lane = tid % 32
                        flush = self._phase_flag(item_hist_len, flush_min, phase_path)
                        if cursor != first_item << 3:
                            if previous_active:
                                cute.arch.mbarrier_wait(r_done[1], (cursor & 1) ^ 1)
                                U.fence_after_sync()
                                # No fence.proxy.async here: W0 makes no generic SX access. SX's async-proxy readers
                                # (W1's S2T copy, new Gram, R) reach W0 through tcgen05.commit -> r_done[1], and W1 fences
                                # its own generic SX writes (_zero_short_x) before those readers. A generic SX access by
                                # W0, or an SX reader after r_done[1], would need a fence here.
                        # X first (it needs only the mailbox words), before the next item's metadata loads. SX's last
                        # reader of the previous item is R, waited through r_done[1] above.
                        if slot >= self.live_min:
                            issue_x(sX, tma_k_window, tma_k_token, tma_q, tma_q_token, x_full, batch_idx, head_idx,
                                          slot, item_base, item_hist_len, item_valid_len, lane,
                                          opaque_zero, evict_first, flush_min=flush_min)
                            self._norm_z_l2_lines(ctx, batch_idx, head_idx, lane)     # (norm_z_l2 only)
                        # The previous flush item's checkpoint TMA store has finished reading SS (returns at once after a
                        # non-flush item). Placed after this item's X issue, so X never waits on the store, and before any
                        # SS writer.
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                        pf_k_early = Boolean(False)
                        if cutlass.const_expr(pf_on):
                            # next-item prefetch: this item's code tile (+ old K unless a flush item follows a non-flush item) ahead
                            # of the previous item's retire (fp8_next_item_prefetch).
                            if (cursor != first_item << 3) & (slot >= self.live_min):
                                pf_k_early = (item_hist_len < flush_min) | previous_flush
                                if pf_k_early:
                                    self._w0_loads(ctx, flush, head_idx, slot, item_base, item_hist_len, lane,
                                                   pf_part="kcode")
                                else:
                                    self._w0_loads(ctx, flush, head_idx, slot, item_base, item_hist_len, lane,
                                                   pf_part="code")
                        if cursor != first_item << 3:
                            self._retire_item(item_retire, ((cursor >> 2) & 1) ^ 1)
                        # Lane 0 asks the hardware scheduler to cancel one not-yet-launched CTA of this grid (its blockIdx
                        # becomes this CTA's next item). W0 reads the response in the middle of this item
                        # (_claim_next_item), off the critical path. The previous response was read before the last retire
                        # barrier, whose fence.proxy.async orders that read before this async-proxy write.
                        if cutlass.const_expr(late_first_claim):
                            # late_first_claim: an active first item issues its query after its inverse, or none if it
                            # is a flush item (_w0_item).
                            if (lane == 0) & ((cursor != first_item << 3) | (slot < self.live_min)):
                                cute.arch.mbarrier_arrive_and_expect_tx(clc_mbar, 16)
                                cute.arch.issue_clc_query(clc_mbar, clc_resp, multicast=False)
                        elif lane == 0:
                            cute.arch.mbarrier_arrive_and_expect_tx(clc_mbar, 16)
                            cute.arch.issue_clc_query(clc_mbar, clc_resp, multicast=False)
                        next_slot = Int32(-1)
                        next_hist_len = Int32(0)
                        next_base = Int32(0)
                        next_valid_len = Int32(0)
                        if slot >= self.live_min:
                            phase = cursor & 1
                            flush_phase = (cursor >> 1) & 1
                            if cutlass.const_expr(history_before_wait):
                                next_slot, next_hist_len, next_base, next_valid_len = self._w0_item(
                                    ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len, item_valid_len, lane,
                                    phase, flush_phase, True,
                                    clc_phase, mailbox_buf, defer_store_wait=True, history_issued=cursor == first_item << 3,
                                    late_claim=late_first_claim)
                            elif cutlass.const_expr(pf_on):
                                next_slot, next_hist_len, next_base, next_valid_len = self._w0_item(
                                    ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len, item_valid_len, lane,
                                    phase, flush_phase, True,
                                    clc_phase, mailbox_buf, defer_store_wait=True, state_issued=cursor == first_item << 3,
                                    history_issued=(cursor == first_item << 3) if many_wave_history else None,
                                    pf_early=(cursor == first_item << 3, pf_k_early))
                            else:
                                next_slot, next_hist_len, next_base, next_valid_len = self._w0_item(
                                    ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len, item_valid_len, lane,
                                    phase, flush_phase, True,
                                    clc_phase, mailbox_buf, defer_store_wait=True, state_issued=cursor == first_item << 3,
                                    history_issued=(cursor == first_item << 3) if many_wave_history else None)
                        else:
                            next_slot, next_hist_len, next_base, next_valid_len = self._claim_next_item(ctx, clc_phase,
                                                                                                        lane,
                                                                                               mailbox_buf)
                        if lane == 0:
                            self._publish_next(sMailbox, 1 - mailbox_buf, next_slot, next_hist_len, next_base,
                                               next_valid_len)
                            self._publish_cursor(sMailbox, cursor, mailbox_buf, slot, flush, use_clc)
                        # Orders lane 0's mailbox stores (word 5 from _claim_next_item included) before the other W0
                        # lanes read them.
                        cute.arch.sync_warp()
                        previous_active = slot >= self.live_min
                        if cutlass.const_expr(pf_on):
                            previous_flush = flush
                        if cutlass.const_expr(self._cursor_word(use_clc)):
                            cursor = self._next_cursor(sMailbox, cursor, mailbox_buf, slot, flush, use_clc)
                        else:
                            cursor = ((sMailbox[MB_NEXT_ITEM, 1 - mailbox_buf] << 3) | (cursor & 7)) ^ (
                                Int32(4) | sel(slot >= self.live_min, sel(flush, 3, 1, Int32), 0, Int32))
                        clc_phase = clc_phase ^ Int32(1)
            self._launch_dependents_at("last_store")
            self._retire_item(item_retire, ((cursor >> 2) & 1) ^ 1)
            self._launch_dependents_at("last_end")
            if cutlass.const_expr(not self.small_batch):
                # The last checkpoint store's global writes complete, once per CTA.
                cute.arch.cp_async_bulk_wait_group(0)
        elif warp_idx == 1:
            # W1 reads v_buf and, through x_full, the K window: wait for the conv first.
            cute.arch.griddepcontrol_wait()
            # No CLC: if item 0 is active (mailbox buffer 0, written before the prologue barrier), its X is the
            # early TMA. W1 waits early_x_full phase 0 and completes x_full phase 0 with its 32
            # arrivals (count 32, no tx) in place of W0's; every consumer, W1 included, then waits x_full(0) as usual.
            if cutlass.const_expr(not use_clc):
                if sMailbox[MB_SLOT, 0] >= self.live_min:
                    cute.arch.mbarrier_wait(early_x_full, 0)
                    cute.arch.mbarrier_arrive(x_full)
            cursor = first_item << 3
            if cutlass.const_expr(self.small_batch):
                # One item per CTA (grid == items): this role's item body once, without the loop.
                (mailbox_buf, item, head_idx, batch_idx, slot, item_hist_len, item_base, item_valid_len, tid,
                 opaque_zero) = self._item_header(sMailbox, cursor, num_heads)
                lane = tid % 32
                flush = self._phase_flag(item_hist_len, flush_min)
                if slot >= self.live_min:
                    phase = cursor & 1
                    flush_phase = (cursor >> 1) & 1
                    gram_c_free_phase = self._gram_c_free_phase(cursor)
                    # One W1 body per path, so flush is a trace-time constant inside each.
                    if flush:
                        self._w1_item(ctx, Boolean(True), batch_idx, head_idx, slot, item_valid_len, lane, opaque_zero,
                                      item_base, item_hist_len, phase, flush_phase, gram_c_free_phase)
                    else:
                        self._w1_item(ctx, Boolean(False), batch_idx, head_idx, slot, item_valid_len, lane,
                                      opaque_zero, item_base, item_hist_len, phase, flush_phase, gram_c_free_phase)
                self._retire_item(item_retire, (cursor >> 2) & 1, False)
            else:
                for phase_path in self._phase_paths():
                    while self._phase_loop_cond(sMailbox, cursor, loop_end, flush_min, phase_path):
                        (mailbox_buf, item, head_idx, batch_idx, slot, item_hist_len, item_base, item_valid_len, tid,
                         opaque_zero) = self._item_header(sMailbox, cursor, num_heads)
                        lane = tid % 32
                        flush = self._phase_flag(item_hist_len, flush_min, phase_path)
                        if slot >= self.live_min:
                            phase = cursor & 1
                            flush_phase = (cursor >> 1) & 1
                            gram_c_free_phase = self._gram_c_free_phase(cursor)
                            self._w1_item(ctx, flush, batch_idx, head_idx, slot, item_valid_len, lane, opaque_zero,
                                          item_base, item_hist_len,
                                          phase, flush_phase, gram_c_free_phase)
                        self._retire_item(item_retire, (cursor >> 2) & 1, False)
                        if cutlass.const_expr(self._cursor_word(use_clc)):
                            cursor = self._next_cursor(sMailbox, cursor, mailbox_buf, slot, flush, use_clc)
                        else:
                            cursor = ((sMailbox[MB_NEXT_ITEM, 1 - mailbox_buf] << 3) | (cursor & 7)) ^ (
                                Int32(4) | sel(slot >= self.live_min, sel(flush, 3, 1, Int32), 0, Int32))
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_holding_buf), 128)
        else:
            # The math warps read log_alpha / beta (conv outputs) and, through W0 / W1, the conv's V and K window: wait
            # for the conv first.
            cute.arch.griddepcontrol_wait()
            cursor = first_item << 3
            tmem_base_pre = None
            if cutlass.const_expr(self._glue_tmem_hoist()):
                # the TMEM base once per CTA (W1's alloc wrote it before the CTA barrier above).
                tmem_base_pre = tmem_holding_buf[0]
            if cutlass.const_expr(self.small_batch):
                # One item per CTA (grid == items): this role's item body once, without the loop.
                (mailbox_buf, item, head_idx, batch_idx, slot, item_hist_len, item_base, item_valid_len, tid,
                 opaque_zero) = self._item_header(sMailbox, cursor, num_heads)
                flush = self._phase_flag(item_hist_len, flush_min)
                if cutlass.const_expr(self.state_fp8 and self.compact_panel):
                    # float8_e4m3fn U ring, compact panel: a live item retires inside _math_item (_fp8_u_tail), before its U
                    # quantization.
                    if slot >= self.live_min:
                        phase = cursor & 1
                        flush_phase = (cursor >> 1) & 1
                        self._math_item(ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len, item_valid_len,
                                        tid, phase, flush_phase, retire=(item_retire, (cursor >> 2) & 1),
                                        tmem_base_pre=tmem_base_pre, cursor=self._remat_cursor(cursor))
                    else:
                        # A padding item's output rows are stored as +0.
                        self._zero_out_rows(out, batch_idx, head_idx, tid % 128)
                        self._retire_item(item_retire, (cursor >> 2) & 1, False)
                else:
                    if slot >= self.live_min:
                        phase = cursor & 1
                        flush_phase = (cursor >> 1) & 1
                        self._math_item(ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len, item_valid_len,
                                        tid, phase, flush_phase, tmem_base_pre=tmem_base_pre,
                                        cursor=self._remat_cursor(cursor))
                    else:
                        # A padding item's output rows are stored as +0.
                        self._zero_out_rows(out, batch_idx, head_idx, tid % 128)
                    self._retire_item(item_retire, (cursor >> 2) & 1, False)
            else:
                # The SR seed word once per CTA (after the PDL wait above), not per flush item (sm_100a builds).
                seed_word = Uint32(seed[0]) if cutlass.const_expr(self.sr_seed_preload()) else None
                for phase_path in self._phase_paths():
                    while self._phase_loop_cond(sMailbox, cursor, loop_end, flush_min, phase_path):
                        (mailbox_buf, item, head_idx, batch_idx, slot, item_hist_len, item_base, item_valid_len, tid,
                         opaque_zero) = self._item_header(sMailbox, cursor, num_heads)
                        flush = self._phase_flag(item_hist_len, flush_min, phase_path)
                        if cutlass.const_expr(self.state_fp8 and self.compact_panel):
                            # float8_e4m3fn U ring, compact panel: a live item retires inside _math_item (_fp8_u_tail),
                            # before its U quantization.
                            if slot >= self.live_min:
                                phase = cursor & 1
                                flush_phase = (cursor >> 1) & 1
                                self._math_item(ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len,
                                                item_valid_len, tid, phase, flush_phase,
                                                retire=(item_retire, (cursor >> 2) & 1), tmem_base_pre=tmem_base_pre,
                                                seed_word=seed_word, cursor=self._remat_cursor(cursor))
                            else:
                                # A padding item's output rows are stored as +0.
                                self._zero_out_rows(out, batch_idx, head_idx, tid % 128)
                                self._retire_item(item_retire, (cursor >> 2) & 1, False)
                        else:
                            if slot >= self.live_min:
                                phase = cursor & 1
                                flush_phase = (cursor >> 1) & 1
                                self._math_item(ctx, flush, batch_idx, head_idx, slot, item_base, item_hist_len,
                                                item_valid_len, tid, phase, flush_phase, tmem_base_pre=tmem_base_pre,
                                                seed_word=seed_word, cursor=self._remat_cursor(cursor))
                            else:
                                # A padding item's output rows are stored as +0.
                                self._zero_out_rows(out, batch_idx, head_idx, tid % 128)
                            self._retire_item(item_retire, (cursor >> 2) & 1, False)
                        if cutlass.const_expr(self._cursor_word(use_clc)):
                            cursor = self._next_cursor(sMailbox, cursor, mailbox_buf, slot, flush, use_clc)
                        else:
                            cursor = ((sMailbox[MB_NEXT_ITEM, 1 - mailbox_buf] << 3) | (cursor & 7)) ^ (
                                Int32(4) | sel(slot >= self.live_min, sel(flush, 3, 1, Int32), 0, Int32))


class Fp8GdpEntry:
    """The compiled entry point of an FP8 (float8_e4m3fn state) GdpReplayKernel: __call__ is the kernel's, plus the
    trailing row-scale tensors and the work table (prepare_gdp passes them after the gated norm's (z, weight), (None,
    None) when off). A class of its own, so GdpReplayKernel.__call__ (the 16-bit builds' entry point, also the one a
    FlashInfer disk-cache entry records) keeps its parameters."""

    def __init__(self, kernel):
        self.kernel = kernel

    @cute.jit
    def __call__(self, q, v, log_alpha, beta, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len,
                 ring_start, valid_len, seed, flush_min: Int32, stream, norm_z=None, norm_w=None, state_scale=None,
                 k_scale=None, q_scale=None, u_scale=None, work_table=None):
        self.kernel._launch(q, v, log_alpha, beta, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring,
                            hist_len, ring_start, valid_len, seed, flush_min, stream, norm_z, norm_w, state_scale,
                            k_scale, q_scale, u_scale, work_table)


_COMPILED = {}
_KERNELS = {}       # compile key -> GdpReplayKernel (also built into pair.SeparatePair)
GDP_POOL_ARGS = (4, 8, 9, 10)      # state, k_ring, u_ring, g_ring in prepare_gdp's tensors
GDP_BATCH_ARGS = (0, 1, 2, 3, 5, 6, 7, 11, 12, 13)     # the [B, ...] tensors (q .. valid_len; not seed)


def gdp_view_dims(norm_count):
    """host.run_time_views dims of prepare_gdp's tensors plus the norm's (z, weight) when norm_count is 2: the pool
    slot counts, B and the norm's B*T rows run-time."""
    dims = [None] * (15 + norm_count)
    for i in GDP_POOL_ARGS:
        dims[i] = "pool"
    for i in GDP_BATCH_ARGS:
        dims[i] = "B"
    if norm_count:
        dims[15] = "rows"
    return dims
LAST_LAUNCH = {}    # the last prepare_gdp call's launch shape and options (introspection for tests; not thread-safe)


def _fp32(x):
    """x rounded to FP32 (RN), as a Python float."""
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def fp8_tail(gated_norm, state_scale, k_scale=None, q_scale=None, u_scale=None):
    """The compiled GDP's arguments after flush_min: the gated norm's (z, weight) (None, None when off) and, on the FP8
    path, state_scale, k_scale, q_scale and u_scale last; () / the norm tensors otherwise (the 16-bit forms are
    unchanged)."""
    norm = norm_tensors(gated_norm)
    if state_scale is None:
        return norm
    return (norm or (None, None)) + (state_scale, k_scale, q_scale, u_scale)


def run_gdp(q, v, log_alpha, beta, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len,
            ring_start, valid_len, seed, *, flush_min=DEFAULT_FLUSH_MIN, state_scale=None, k_scale=None, q_scale=None,
            u_scale=None, **options):
    """Replay GDP (module docstring): prepare_gdp, then the launch. Returns (out, diagnostic_u). The FP8 path with
    conv.KQ_Q_FULL_RANGE takes the attention scale as `scale=` (compile-time, prepare_gdp)."""
    fn, tensors = prepare_gdp(q, v, log_alpha, beta, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring,
                              hist_len, ring_start, valid_len, seed, flush_min=flush_min, state_scale=state_scale,
                              k_scale=k_scale, q_scale=q_scale, u_scale=u_scale, **options)
    if state_scale is None:
        fn(*tensors, int(flush_min), *norm_call_args(options.get("gated_norm")))
    else:
        fn(*tensors, int(flush_min), *fp8_tail(options.get("gated_norm"), state_scale, k_scale, q_scale, u_scale),
           options.get("work_table"))
    return out, diagnostic_u


def check_fp8_u(u_ring, u_scale, state):
    """The FP8 path's U ring (state float8_e4m3fn): u_ring [pool, H, R, 3, 64] E4M3 codes (float8_e4m3fn or their uint8
    view) and u_scale a 16-B aligned slot-dense FP32 [pool, H, R, 3] pool tensor (one scale per 64-value U row) on the
    state's device. A 16-bit state rejects u_scale. Raises ValueError."""
    from .host import is_slot_dense
    if state.dtype not in (torch.float8_e4m3fn, torch.uint8):
        if u_scale is not None:
            raise ValueError("u_scale is for the FP8 path (float8_e4m3fn state) only")
        return
    if u_ring.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError(f"the FP8 path takes an E4M3 u_ring (float8_e4m3fn codes + u_scale), got {u_ring.dtype}")
    shape = tuple(u_ring.shape[:4])
    if not isinstance(u_scale, torch.Tensor) or u_scale.dtype != torch.float32 or tuple(u_scale.shape) != shape \
            or not is_slot_dense(u_scale) or u_scale.device != state.device or u_scale.data_ptr() % 16:
        raise ValueError(f"the FP8 path needs u_scale: a 16-B aligned slot-dense FP32 {shape} tensor on the state's "
                         "device")


def check_fp8_kq(q, k_ring, k_scale, q_scale, state):
    """The FP8 path's Q / K inputs (state float8_e4m3fn): q [B, T, H, 128] and k_ring [pool, H, R, 3, 128] E4M3 codes
    (float8_e4m3fn or their uint8 view; q may be the conv buffer's strided view), k_scale a slot-dense FP32 [pool, H,
    R, 3] pool tensor (one scale per K-ring row), q_scale FP32 [B, T, H] (any strides; the conv's [B, H, T] buffer
    seen as [B, T, H]), all on the state's device. A 16-bit state rejects k_scale / q_scale. Raises ValueError."""
    from .host import is_slot_dense
    fp8 = state.dtype in (torch.float8_e4m3fn, torch.uint8)
    if not fp8:
        if k_scale is not None or q_scale is not None:
            raise ValueError("k_scale / q_scale are for the FP8 path (float8_e4m3fn state) only")
        return
    if q.shape[0] > FP8_STATIC_BATCH:
        raise ValueError(f"a float8_e4m3fn state takes B <= {FP8_STATIC_BATCH}, got {q.shape[0]}")
    codes = (torch.float8_e4m3fn, torch.uint8)
    if q.dtype not in codes or k_ring.dtype not in codes:
        raise ValueError(f"the FP8 path takes E4M3 q and k_ring codes (float8_e4m3fn), got {q.dtype} / {k_ring.dtype}")
    for name, t, shape, pooled in (("k_scale", k_scale, tuple(k_ring.shape[:4]), True),
                                   ("q_scale", q_scale, tuple(q.shape[:3]), False)):
        if not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or tuple(t.shape) != shape \
                or (pooled and not is_slot_dense(t)) or t.device != state.device or t.data_ptr() % 16:
            raise ValueError(f"the FP8 path needs {name}: a 16-B aligned{' slot-dense' if pooled else ''} FP32 "
                             f"{shape} tensor on the state's device")


def prepare_gdp(q, v, log_alpha, beta, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len,
                ring_start, valid_len, seed, *, flush_min=DEFAULT_FLUSH_MIN, stochastic_rounding=False,
                write_diagnostic_fp32_u=False, pdl=False, column_inverse=False, inverse_packed_f32x2=False,
                state_evict_first=False, ring_layout="canonical", ring_start_modulus=None,
                inverse_branchless_select=False, null_block_id=-1, gated_norm=None, gated_norm_impl="epilogue_lanes",
                launch_dependents=False, release_qv=False, kernel_only=False, state_scale=None,
                fp8_norm_correction=True, k_scale=None, q_scale=None, u_scale=None, work_table=None, layout_pad=0,
                pdl_trigger="wave", scale=None, history_prewait=False, norm_z_l2=False, fp8_scale_fit="norm",
                fp8_gram_mma_local=False, fp8_phase=None, fp8_history_after_wait=False, fp8_norm_spread=None,
                fp8_next_item_prefetch=False, fp8_norm_uaddr=None, fp8_phase_remat=None, cursor_word=None,
                solve_v_lane=None, stage_row_limit=None, gwait_literal=None, fp8_path_order=None):
    """The checks and the compiled kernel of one replay GDP launch (compiled on first use): returns (fn, tensors), and
    fn(*tensors, int(flush_min), *norm_call_args(gated_norm)) launches it on the current torch stream of the tensors'
    device (norm_call_args gives (z, weight), or (None, None) without the gated norm). fn is a TVM-FFI
    function (host.compile_ffi) that checks each call's tensors against the compiled layouts itself; it is built for
    this call's batch plan (gdp_batch_plan of B H: CLC, the 64-bit rows), which those checks do not cover, so a call
    with another B must come back through prepare_gdp (as run_gdp and the op do). kernel_only:
    return (compile key, GdpReplayKernel, tensors) instead, without compiling (pair.SeparatePair builds it).
    T = q.shape[1] (1..8) at compile time; shorter windows use valid_len.

    q / v may be strided views (last stride 1, every other stride and the base 16-B aligned); log_alpha / beta need a
    unit last stride and a 16-B aligned base. Every stride is part of the compile key. Strided views spanning about
    2^31 elements are outside this entry's contract: log_alpha / beta are indexed with 32-bit batch offsets, and V's
    staging forms one lane base an update row past the view before carrying it back (64-bit only when v spans
    >= 2^31 elements). The op passes its own workspace regions, contiguous and bounded by x's size (log_alpha /
    beta stay far below 2^31 elements; v's lane bases stay below 2^31 elements whenever its span does).
    Options (compile-time): column_inverse, inverse_packed_f32x2 (with column_inverse: packed f32x2 inverse
    preparation, same values),
    state_evict_first (on launches of more than 2 and at most EVICT_FIRST_WAVES waves; an FP8 state takes EVICT_FIRST
    above EVICT_FIRST_WAVES waves regardless), inverse_branchless_select (with column_inverse:
    GdpStages.inverse_branchless_select, same values);
    stochastic_rounding: the checkpoint fold rounds with the shared seed (else round to nearest; FP32 state: never
    rounded). The state's dtype (float16 / bfloat16 / float32) is compiled in (GdpStages.state_dtype).
    ring_layout: "canonical" or "banked" (GdpStages.ring_layout; R = 2 S, S >= 8 + T, and the `ring_start` argument
    carries the requests' bank words, int32 [B] in {0, 1}: the GDP needs no other cursor).
    ring_start_modulus (canonical): the modulus the caller wraps ring_start at, a multiple of R (the op passes lcm(R,
    R_c)); None or R: 0 <= ring_start < R. Larger: 0 <= ring_start < ring_start_modulus, reduced mod R in the kernel
    (compile-time constant).
    null_block_id (int >= -1, compile-time): rows with state_indices <= null_block_id are padding
    (GdpStages.null_block_id).
    gated_norm: None, or (z, weight, eps): out rows are the gated RMSNorm of the GDP output, in the epilogue
    (gated_norm.py; host.check_gated_norm; eps compiled in); fn then takes norm_call_args(gated_norm) = (z, weight)
    after flush_min ((None, None) without the norm). gated_norm_impl: the epilogue implementation
    (gated_norm.EPILOGUE_IMPLS).
    launch_dependents (with pdl): trigger PDL dependents early (GdpStages.launch_dependents): from the last wave;
    FP8 path: at pdl_trigger, "wave" (default: each last-wave item start), "last_store" / "last_end" (once per CTA,
    GdpStages.pdl_trigger) or "none" (no trigger, as launch_dependents=False).
    release_qv: on CLC launches, drop q / v's L2 lines after their reads (GdpStages.release_qv; q / v hold no valid data
    after the launch). The op's separate path sets it (its workspace is scratch); the default leaves q / v intact.
    float8_e4m3fn state (torch.float8_e4m3fn [pool, H, 64, 128] codes): state_scale, the FP32 [pool, H, 64] dv-row
    scales (slot-dense, host.check_state_scale), is required (and otherwise rejected); the kernel takes the codes as
    their uint8 view and the scale after the gated norm's tensors (fp8_tail). stochastic_rounding: cvt.rs.e4m3x4 with
    all 32 seed bits. fp8_norm_correction=False (a test option): the flush scale without the row-L2 correction.
    fp8_scale_fit (FP8 only, compile-time): the flush scale's fit, "norm" (default, s = (1/r) sqrt(sum y^2 / sum q^2):
    ||s q|| = ||x||) or "lsq" (s = (1/r) sum y q / sum q^2: least squares, argmin_s ||x - s q||).
    The FP8 path also takes E4M3 Q / K (check_fp8_kq): q and k_ring as codes, k_scale [pool, H, R, 3] and q_scale
    [B, T, H] their FP32 row scales (after state_scale, fp8_tail), and an E4M3 U ring (check_fp8_u): u_ring as codes,
    u_scale [pool, H, R, 3] its FP32 row scales, then the work table (None without one; every launch passes it).
    scale (FP8 path with conv.KQ_Q_FULL_RANGE; required there): the attention scale. Q's codes are unit-q
    codes; the kernel multiplies them by fl32(scale x fl32(1/448)), a compile-time constant (in the compile key).
    history_prewait / norm_z_l2 (FP8 path only; set by the FP8 table rows): history_prewait = the first item's old-K staging also before W0's PDL wait on
    CLC launches of more than 2 waves (with pdl; dropped from the compile key elsewhere); norm_z_l2 = W0 L2-prefetches
    each item's z rows for the epilogue gated norm (GdpStages.norm_z_l2; dropped without an epilogue norm).
    fp8_gram_mma_local (FP8 path only; dispatch.fp8_gram_mma_local): the new-Gram TiledMma built in the kernel
    (GdpReplayKernel.fp8_gram_mma_local).
    fp8_norm_spread (FP8 path with the "epilogue_lanes" norm only; tuning knob): None = the spread (16-lane) epilogue
    norm at GdpStages.FP8_NORM_SPREAD_T, True / False = the spread / 8-lane form at any T (same bytes).
    fp8_next_item_prefetch (FP8 path only; tuning option; default off): W0 issues each non-first
    item's checkpoint code tile and old K before the previous item's retire (GdpReplayKernel.fp8_next_item_prefetch),
    on launches that take the many-wave prologue (CLC, more than 2 waves, or with fp8_history_after_wait; dropped
    from the compile key elsewhere).
    fp8_norm_uaddr (FP8 path only; None = the per-T class constant NORM_SPREAD_UADDR_T decides; bool = forced at this
    launch; in the key only when set; same values either way): a tuning knob (GdpReplayKernel.__init__).
    fp8_path_order (FP8 path only; None = the PATH_ORDER_MAX_BATCH_T / _TH caps decide; False = no in-kernel order;
    True = the order wherever the build fits, caps lifted; in the key only on CLC launches; same values either way): a
    per-row tuning knob (GdpReplayKernel.fp8_path_order).
    cursor_word / solve_v_lane / stage_row_limit / gwait_literal (any state dtype; None = the dtype's default: FP8 the
    per-T class rules FP8_CURSOR_WORD_OFF_T / SOLVE_V_LANE_SEP_T / STAGE_ROW_LIMIT_T, 16-bit off; gwait_literal acts on
    the 16-bit new Gram only; bool = forced at this launch; in the key only when set; same values either way): tuning
    knobs (GdpReplayKernel.__init__; catalog A2 / A3 / B2 / B4).
    FP8 builds take B at run time as the 16-bit ones (the function is an Fp8GdpEntry build; its batch plan also holds
    the FP8 fields, FP8_BATCH_PLAN_FIELDS)."""
    batch_size, tokens, heads, dk = q.shape
    if not 1 <= tokens <= 8 or dk != 128:
        raise ValueError("requires 1 <= T <= 8, DK128")
    state, k_ring, u_ring, g_ring = (one_slot_dense(t) for t in (state, k_ring, u_ring, g_ring))
    state_dtype = str(state.dtype).removeprefix("torch.")
    check_state_scale(state_scale, state)
    check_fp8_kq(q, k_ring, k_scale, q_scale, state)
    check_fp8_u(u_ring, u_scale, state)
    if state_scale is not None:
        state_scale, k_scale, u_scale = one_slot_dense(state_scale), one_slot_dense(k_scale), one_slot_dense(u_scale)
    # float32: never rounded (stochastic_rounding does not apply).
    stochastic_rounding = bool(stochastic_rounding) and state_dtype != "float32"
    capability = check_gdp_tensors(batch_size, heads, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring,
                                   hist_len, ring_start, valid_len, seed, flush_min=flush_min, tokens=tokens,
                                   write_diagnostic_fp32_u=bool(write_diagnostic_fp32_u), state_dtypes=STATE_DTYPES,
                                   k_dtype=k_ring.dtype if state_scale is not None else torch.float16,
                                   u_dtype=u_ring.dtype if state_scale is not None else torch.float16)
    for tensor, dtype, shape in ((q, q.dtype if state_scale is not None else torch.float16,
                                  (batch_size, tokens, heads, 128)),
                                 (v, torch.float16, (batch_size, tokens, heads, 3, 64)),
                                 (log_alpha, torch.float32, (batch_size, tokens, heads)),
                                 (beta, torch.float32, (batch_size, tokens, heads, 3))):
        if tensor is q or tensor is v:
            ok_layout = tensor.is_contiguous() or is_aligned_strided(tensor)
        else:
            ok_layout = tensor.stride(-1) == 1 and tensor.data_ptr() % 16 == 0
        if tensor.dtype != dtype or tuple(tensor.shape) != shape or tensor.device != out.device or not ok_layout:
            raise ValueError(f"expected CUDA {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)} "
                             f"stride {tensor.stride()}")
    if state_scale is not None:
        # The kernel reads the E4M3 codes as bytes (uint8 TMA / stores): checkpoint, K ring and Q.
        state, k_ring, q = state.view(torch.uint8), k_ring.view(torch.uint8), q.view(torch.uint8)
        u_ring = u_ring.view(torch.uint8)
    tensors = (q, v, log_alpha, beta, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len,
               ring_start, valid_len, seed)
    # grid = items, one CTA per item. On CLC launches (more items than resident slots) running CTAs claim the CTAs that
    # have not launched yet.
    grid_ctas = batch_size * heads
    slots = resident_slots(q.device)
    small_batch = grid_ctas <= slots      # one item per resident CTA: CLC compiled out
    # column_inverse / state_evict_first are always in the key; the other options only when set away from their
    # defaults.
    options = dict(column_inverse=bool(column_inverse), state_evict_first=bool(state_evict_first))
    if inverse_packed_f32x2 and column_inverse:
        options["inverse_packed_f32x2"] = True
    if inverse_branchless_select and column_inverse:
        options["inverse_branchless_select"] = True
    if ring_layout != "canonical":
        options["ring_layout"] = ring_layout
    if ring_start_modulus is not None and int(ring_start_modulus) != k_ring.shape[2]:
        options["ring_start_modulus"] = int(ring_start_modulus)   # absent when it is R (0 <= ring_start < R)
    if state_dtype != "float16":
        options["state_dtype"] = state_dtype
    if state_scale is not None and not fp8_norm_correction:
        options["fp8_norm_correction"] = False
    if fp8_scale_fit not in GdpStages.FP8_SCALE_FITS:
        raise ValueError(f"fp8_scale_fit: one of {GdpStages.FP8_SCALE_FITS}")
    if state_scale is not None and fp8_scale_fit != "norm":
        options["fp8_scale_fit"] = fp8_scale_fit    # (in the key only off the default)
    if fp8_phase is not None:
        if state_scale is None or fp8_phase not in GdpStages.FP8_PHASES:
            raise ValueError(f"fp8_phase: one of {GdpStages.FP8_PHASES}, FP8 path only")
        options["fp8_phase"] = fp8_phase            # (GdpStages.fp8_phase; in the key only when set)
    if int(null_block_id) < -1:
        raise ValueError("null_block_id: an int >= -1")
    if int(null_block_id) != -1:
        options["null_block_id"] = int(null_block_id)
    if int(layout_pad):
        options["layout_pad"] = int(layout_pad)     # bench only
    if state_scale is not None and _conv.kq_q_full_range():
        # the attention scale, compiled in (GdpStages.q_attn_scale), as its FP32 value.
        if scale is None or not math.isfinite(float(scale)):
            raise ValueError("the FP8 path (conv.KQ_Q_FULL_RANGE) needs the attention scale: prepare_gdp(..., scale=)")
        options["q_attn_scale"] = _fp32(scale)
    norm = norm_tensors(gated_norm)
    if norm:
        _, eps = check_gated_norm(gated_norm, batch_size * tokens, heads, out.device)
        if gated_norm_impl not in EPILOGUE_IMPLS:
            raise ValueError(f"gated_norm_impl: one of {EPILOGUE_IMPLS}")
        options.update(gated_norm_eps=eps, gated_norm_impl=gated_norm_impl)
    if pdl_trigger not in PDL_TRIGGERS:
        raise ValueError(f"pdl_trigger: one of {PDL_TRIGGERS}")
    if launch_dependents and pdl and pdl_trigger != "none":
        options["launch_dependents"] = True
        if pdl_trigger != "wave":
            options["pdl_trigger"] = pdl_trigger        # (in the key only off the default)
    if release_qv and not small_batch:
        options["release_qv"] = True
    # (float8_e4m3fn only; in the key only where they act): history_prewait on CLC launches of more than 2
    # waves (and with PDL), norm_z_l2 with the epilogue norm.
    # (acts on CLC launches of more than 1.25 and at most 2 waves: below, the late first claim of the
    # history_before_wait prologue wins; above, every launch takes the many-wave prologue anyway)
    hafw = state_scale is not None and fp8_history_after_wait and 4 * grid_ctas > 5 * slots and grid_ctas <= 2 * slots
    if hafw:
        options["fp8_history_after_wait"] = True    # (in the key only where it acts)
    if state_scale is not None and history_prewait and pdl and not small_batch and (grid_ctas > 2 * slots or hafw):
        options["history_prewait"] = True
    if state_scale is not None and norm_z_l2 and norm:
        options["norm_z_l2"] = True
    if state_scale is not None and fp8_gram_mma_local:
        options["fp8_gram_mma_local"] = True
    if state_scale is not None and fp8_norm_spread is not None and norm and gated_norm_impl == "epilogue_lanes":
        options["fp8_norm_spread"] = bool(fp8_norm_spread)     # (in the key only where it acts)
    if state_scale is not None and fp8_next_item_prefetch and not small_batch and (grid_ctas > 2 * slots or hafw):
        options["fp8_next_item_prefetch"] = True    # (in the key only where it acts)
    if fp8_norm_uaddr is not None:
        if state_scale is None:
            raise ValueError("fp8_norm_uaddr: FP8 path only")
        options["fp8_norm_uaddr"] = bool(fp8_norm_uaddr)    # (knobc; in the key only when set)
    for name, value in (("cursor_word", cursor_word), ("solve_v_lane", solve_v_lane),
                        ("stage_row_limit", stage_row_limit), ("gwait_literal", gwait_literal)):
        if value is not None:
            options[name] = bool(value)     # (any dtype; in the key only when set)
    if fp8_path_order is not None:
        if state_scale is None or not isinstance(fp8_path_order, bool):
            raise ValueError("fp8_path_order: None / True / False, FP8 path only")
        if grid_ctas > slots:
            options["fp8_path_order"] = fp8_path_order      # (GdpReplayKernel.fp8_path_order; in the key only where
            #                                                  it can act: CLC launches)
    if fp8_phase_remat is not None:
        if state_scale is None or fp8_phase_remat not in GdpStages.FP8_PHASE_REMATS:
            raise ValueError(f"fp8_phase_remat: one of {GdpStages.FP8_PHASE_REMATS}, FP8 path only")
        options["fp8_phase_remat"] = fp8_phase_remat    # (GdpStages.fp8_phase_remat; in the key only when set)
    # the caller's work table (work_table.py), after u_scale.
    wt_form = work_table_form(work_table, batch_size, out.device, state_scale is not None)
    if wt_form:
        options["work_table"] = wt_form
    # Every tensor's shape and strides are in the key except the pool tensors' slot count and B (dim 0 of the [B, ...]
    # tensors and the norm's [B*T, ...] z): run-time extents (host.run_time_views). The choices B makes are the batch
    # plan's (gdp_batch_plan), in the key in its place.
    plan = gdp_batch_plan(grid_ctas, slots, tokens, state_evict_first, wide_rows(
        q=q, v=v, out=out, diagnostic_u=diagnostic_u, z=norm[0] if norm else None),
        fp8=None if state_scale is None else dict(heads=heads, path_order=fp8_path_order, work_table=wt_form))
    dims = gdp_view_dims(len(norm))
    key = (capability, stochastic_rounding, bool(write_diagnostic_fp32_u), plan,
           tuple(layout_key(x, dims[i] is not None) for i, x in enumerate(tensors + norm)), slots, bool(pdl),
           tuple(sorted(options.items()))) \
        + (() if state_scale is None else (layout_key(state_scale, True), layout_key(k_scale, True),
                                           layout_key(q_scale, True), layout_key(u_scale, True)))
    if key not in _KERNELS:
        _KERNELS[key] = GdpReplayKernel(k_ring.shape[2], stochastic_rounding, bool(write_diagnostic_fp32_u),
                                        tokens=tokens, batch_plan=plan, resident_slots=slots,
                                        pdl=bool(pdl), **options)
    # (see gdp_stages.FP8_D_SINGLE_ROUNDING): fp8_d_c16 = this kernel builds the
    # the two-rounding D fold D (the tests' FP8 standard judge declares the two-rounding D gates only then).
    LAST_LAUNCH.update(grid_ctas=grid_ctas, resident_slots=slots, batch_plan=dict(plan),
                       small_batch=small_batch, pdl=bool(pdl), tokens=tokens, **options,
                       fp8_d_c16=_KERNELS[key]._fp8_d_c16())
    if kernel_only:
        return key, _KERNELS[key], tensors
    if key not in _COMPILED:
        if state_scale is None:
            views = run_time_views(tensors + norm, dims)
            _COMPILED[key] = compile_ffi(_KERNELS[key], compile_arch(capability), *views[:len(tensors)],
                                         Int32(flush_min), env_stream(), *views[len(tensors):], cache_key=("gdp", key))
        else:
            # FP8: Fp8GdpEntry (the trailing scale / work-table parameters; every launch passes them all, the work
            # table None when off, as a disk-cache-loaded function takes every parameter). q_scale's dim 0 is B, the
            # same run-time extent as the batch tensors'.
            fp8_tensors = (state_scale, k_scale, q_scale, u_scale) + ((work_table,) if wt_form else ())
            views = run_time_views(tensors + norm + fp8_tensors,
                                   dims + ["pool", "pool", "B", "pool"] + ([None] if wt_form else []))
            fp8_views = views[len(tensors) + len(norm):]
            _COMPILED[key] = compile_ffi(Fp8GdpEntry(_KERNELS[key]), compile_arch(capability), *views[:len(tensors)],
                                         Int32(flush_min), env_stream(),
                                         *(views[len(tensors):len(tensors) + len(norm)] or (None, None)),
                                         *fp8_views, cache_key=("gdp", key))
    return _COMPILED[key], tensors
