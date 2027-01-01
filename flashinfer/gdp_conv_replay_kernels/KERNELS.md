<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# gdp_conv_replay kernels

This page describes the kernels `flashinfer.gdp_conv_replay_decode.gdp_conv_replay` (op.py) launches: what each one
does, in which order, on which warps, and through which buffers and barriers. The numbers come from the source; each
paragraph names the identifier that defines them. tests/gdp/conv_replay/test_kernel_overview.py pins the facts that
Python can check without compiling.

CUDA terms used below:

- CTA: cooperative thread array (thread block).
- TMA: tensor memory accelerator, the bulk global <-> shared memory copy engine (`cp.async.bulk.tensor`).
- TMEM: tensor memory, the per-SM accumulator memory of Blackwell tensor cores (128 lanes x 512 columns of 32 bits).
- UMMA / tcgen05: the Blackwell tensor-core MMA instructions; operands in shared memory or TMEM, accumulator in TMEM.
  S2T is the tcgen05 copy from shared memory into TMEM.
- mbarrier: a shared-memory barrier object with an arrival count and optional transaction bytes.
- Named barrier: one of the 16 hardware CTA barriers (`bar.arrive` / `bar.sync` with an id and a thread count).
- CLC: cluster launch control. A running CTA asks the scheduler to cancel a not-yet-launched CTA of its grid and takes
  over its blockIdx (`try_cancel`).
- PDL: programmatic dependent launch. A kernel launched with it may start before its predecessor ends;
  `griddepcontrol.wait` blocks until the predecessor's memory is visible, `griddepcontrol.launch_dependents` lets the
  successor start early.

Package terms: an item is one (request, head) pair; a pool slot is a request's row of the state and history pools
(`state_indices[r]`); the resident slots are the CTAs that fit on the GPU at once (`host.resident_slots`), and a wave is
that many items. P = hist_len[r], n = valid_len[r], b = ring_start[r]; R is the kernels' K / U / g history size (slots;
banked R = 2 S), R_c the conv-state ring rows, S the banked bank size, M the modulus the caller wraps b at. NU = 3
Householder updates per token; K / Q are 128 wide, V 64. W0 and W1 are warps 0 and 1, the math warps are warps 2..5. A
flush step folds the history into the checkpoint.

## 1. What runs

`gdp_conv_replay` reads T from the shapes and asks `dispatch.select_kernels(T, B, H, device, hist_layout=...)` for a
`Plan`. The plan is either:

| Plan | Kernels | Launch |
|---|---|---|
| `fused=True` | `FusedConvGdpKernel` (fused.py) | one kernel, grid = B * H, 192 threads |
| `fused=False` | `RingConvKernel` (conv.py), then `GdpReplayKernel` (gdp.py) | conv grid = B * H + gate-prep CTAs, 96 or 192 threads; GDP grid = B * H, 192 threads |

`FUSED_ITEMS_BY_ARCH` lists the B * H ranges per T and architecture that run fused, shared by every H;
`FUSED_ITEMS_BY_H` holds the tuned H's own decisions (H 10 / 20 / 40 / 80). The norm-off head buckets 3, 5, 6, 12 and 24
have complete plans of their own (`NORM_OFF_TABLE`); a call uses the nearest bucket on a log scale. Norm-on calls read
only `GATED_NORM_TABLE` (complete plans per head bucket). A canonical-layout process uses `FUSED_ITEMS_LAYOUT` instead
where it has an entry (B200 T8), and its norm-on calls read the family / knob tables of `GATED_NORM_LAYOUT` there.
Every canonical fused plan runs with `fused_k_ring_addr_per_store` off (`LAYOUT_FUSED_KNOBS`). An FP32 checkpoint
always runs the separate pair. The choice is speed only: plans compute the same values where both convs use the same
channels per thread; otherwise K / Q differ by at most 1 ulp.

The separate pair passes four per-call buffers between its kernels: `q_buf` FP16 [B, H, T, 128], `v_buf` FP16
[B, H, T, 192], `log_alpha` FP32 [B, T, H] and `beta` FP32 [B, T, H, 3]. They are regions at 256-B aligned offsets
of one uint8 workspace (`pair.workspace_layout`): the caller's `workspace=` (at least `workspace_bytes(T, B, H)`
bytes), else one allocated per call. One compiled TVM-FFI host function (`pair.SeparatePair`) checks every tensor,
derives these views and launches both kernels. The fused kernel keeps these values on chip.

## 2. Global buffers

All are caller-owned except the per-call buffers above. "Pool" tensors are indexed by a slot (or line) and may have
any 16-B multiple slot stride (`host.is_slot_dense`); the stride is compiled in.

| Buffer | Shape, dtype | Size rule | Written by | Read by |
|---|---|---|---|---|
| x | BF16 [B*T, >= 704 H] view of in_proj | channels V [3,H,64] \| K [3,H,128] \| Q [H,128] (`conv_math.v_run` / `k_run` / `q_run`) | in_proj | conv / fused |
| ab | BF16 [B*T, 4 H], same rows as x | b [3, H] then a [H] | in_proj | conv gate prep / fused W0 |
| conv_weight | BF16 [704 H, 4] | column 0 = oldest tap | caller | conv / fused |
| conv_state | BF16 [lines, R_c, 704 H] | T + 2 <= R_c <= 12; tuned `dispatch.CONV_STATE_ROWS` | conv / fused (rows of the n new tokens) | conv / fused (3 tap rows) |
| state (checkpoint) | FP16 / BF16 / FP32 [pool, H, 64, 128] | V x K | GDP / fused, flush only | GDP / fused, every item |
| k_hist | FP16 [pool, H, R, 3, 128] (banked: the op's [pool, H, 2, S, 3, 128], R = 2 S) | R (canonical) or S (banked) >= `op.hist_slots(T, layout)` | conv / fused (append slots) | GDP / fused (history) |
| u_hist | FP16 [pool, H, R, 3, 64] (banked: [pool, H, 2, S, 3, 64]) | same R | GDP / fused math warps (solve) | GDP / fused W1 (old U) |
| g_hist | FP32 [pool, H, R] (banked: [pool, H, 2, S]) | same R | GDP / fused W0 | GDP / fused gate tables |
| out | BF16 [B, T, H, 64] | | GDP / fused math warps | caller |

History sizes (`gdp_stages.min_ring_slots`; `op.hist_slots` gives R canonical, S banked). A step flushes iff
P >= flush_min (<= 9), so P <= 8 + T at step start. The op takes banked buffers with an explicit bank dimension,
[pool, H, 2, S, ...], and passes the kernels the [pool, H, 2 S, ...] view of the same memory (`host.merge_banks`; the
banks must be adjacent, bank stride = S x the slot stride), so the kernels see one R-slot buffer in both layouts.

| Layout | History entry t < P | Append slot of token t < n | Minimum R | T1 / T4 / T8 | ring_start wraps at M (`op.ring_start_modulus`) |
|---|---|---|---|---|---|
| banked (default) | S k + t | S (1 - k) + t on flush, else S k + P + t | S = 8 + T per bank, R = 2 S | S 9 / 12 / 16 | R_c |
| canonical | (b + t) mod R | (b + P + t) mod R | 8 + 2T | 10 / 16 / 24 | lcm(R, R_c) |

k = hist_bank[r]. In banked mode the bank word reaches the kernels through a metadata pointer: the separate conv's and
the fused kernel's `bank_words` argument, the separate GDP's `ring_start` argument. The GDP stages then use the history
origin S k (`GdpStages._ring_origin`) where canonical uses b. Banked history never wraps, so no wrap test is
compiled (`GdpStages._ring_wrap`, `_history_source`).

Conv-state ring. Row of token position q is q mod R_c. Token t of the step is position b + P + 3 + t
(`conv_math.CONV_POS_OFFSET` = 3); its taps are positions b + P + i, i = 0..2. All-zero metadata therefore reads taps
from rows 0..2 ("fresh after prefill"). The kernels compute (b + P) mod R_c with a constant divisor and add 3 by one
conditional subtract (`RingConvKernel._cursor_row`, `FusedConvGdpKernel._conv_row0`). With R_c = T + 2 the last new
token's row is tap 0's row, so every thread reads its taps before it stores (`_conv_state_store`).

The kernels never update ring_start, hist_len or hist_bank. The caller advances them after the step (op.py, step 6).

## 3. Separate conv: `RingConvKernel` (conv.py)

One CTA per item (grid index `item < items`), plus `gate_prep_ctas` extra CTAs that compute the gates. No item loop,
no shared state between CTAs.

Thread map (`RingConvKernel.__init__`, `threads_for`). `channels_per_thread` (vec) channels per thread, two BF16 per
32-bit word:

| vec | threads | norm threads (Q, K u0, K u1, K u2 rows) | lanes per 128-channel row | V threads | spare lanes |
|---|---|---|---|---|---|
| 8 | 96 | 64 | 16 | 24 | 8 |
| 4 | 192 | 128 | 32 | 48 | 16 |

A row's lanes are warp-aligned, so its sum of squares is a butterfly of log2(lanes per row) shuffles. Spare lanes
issue the L2 prefetch. `conv.resolve_config` picks the defaults: vec 4 at B * H <= `SMALL_ITEMS` (640), else vec 8;
the L2 prefetch distance `l2_prefetch_ahead` is 0 up to `PREFETCH_MIN_ITEMS` (4096) items, else `LOOKAHEAD_PER_SM` (2)
x the SM count. Tokens are computed in groups of `token_chain_group` (default 2) independent chains. A dispatch row may
override `channels_per_thread`, `token_chain_group` and `l2_prefetch_ahead` (`dispatch._CONV_*`).

Order inside a conv CTA:

1. `griddepcontrol.launch_dependents` first (`trigger="entry"`; the op always passes it), so the GDP can start its
   pre-wait work.
2. Spare lanes (when l2_prefetch_ahead > 0): wait on PDL, then `prefetch.L2` the x rows and tap rows of item +
   l2_prefetch_ahead.
3. Metadata (`state_indices`, `valid_len`, `conv_state_indices`, `ring_start`, `hist_len`) and the weights of the
   thread's channels. With `taps_before_pdl_wait`, also the three tap rows: none of these is a predecessor's output.
4. `griddepcontrol.wait` (`pdl_wait`), then the T x rows. Taps load here unless `taps_before_pdl_wait`.
5. Per token: 4-tap FMA conv in FP32 (`fma.rn.f32.bf16`), SiLU (`silu`: "tanh" or "ex2rcp", `conv_math.silu_pair`),
   then the K / Q L2 norm (`rsqrt(sum + 1e-6)`); Q also times `scale`. V is not normalized.
6. Stores, tokens t < n only: Q -> `q_buf`, K -> the K history buffer's append slots, V -> `v_buf` (FP16, RN), and x_t
   -> conv-state row (b + P + 3 + t) mod R_c (raw BF16 bits). Padding rows (slot < 0) and n == 0 rows store nothing.

`input_staging` selects where x and the taps live: "regs" (registers) or "smem": `sRows`, (3 + T) rows x 704 BF16
channels = (3 + T) x 1408 B (15,488 B at T8, `RingConvKernel.smem_bytes`), filled by cp.async and read back per token
group. `codegen_options` (`conv.CODEGEN_OPTIONS`: hoisted_path, incremental_row_addr, unsigned_ring_mod,
state_rows_from_window) compiles a code-size-reduced conv-state / history path with the same values. `l2_store_hints`,
`conv_state_store_hint`, `taps_evict_first` set L2 cache hints; `static_shape` compiles H and the x row pitch in.
dispatch.py names the flag sets its rows use (`_CONV_EARLY_TAPS`, `_CONV_NOHINT_EARLY_TAPS`, `_CONV_SMEM_STATIC`, ...).

Gate prep (`gate_prep`, always on in `gdp_conv_replay`). CTAs `[items, items + gate_prep_ctas)` compute only gates: one
thread per (token row, chunk of PH heads), log_alpha = -exp(A_log) softplus(a + dt_bias) (with the op's optional decay
bound `lower_bound` = -c, None by default: log_alpha = max(log_alpha, -c) in FP32; the kernels' compile-time `g_clamp` =
c) and beta = sigmoid(b) with the fixed roundings of _ptx.py "gate math" (the softplus's log as a compensated log1p).
`gate_prep_ctas` = ceil(B T ceil(H / PH) / threads). The vector path (PH = `GATE_PREP_HEADS` = 2: 4-B logit loads, 8-B
A_log / dt_bias loads and stores) runs when H and the logit offset are even and A_log / dt_bias are 8-B aligned, else a
load-first scalar path (also PH 2: all loads, then the math, then the predicated stores, so no load waits on an earlier
store). Both forms compute the same values. Gate-prep CTAs wait on PDL before their logit loads.

## 4. GDP stages shared by the separate GDP and the fused kernel (`GdpStages`, gdp_stages.py)

Both GDP kernels are 192-thread CTAs with three roles:

| Warps | Threads | Role |
|---|---|---|
| 0 (W0) | 0..31 | loads and issue: X (separate) or raw inputs (fused) by TMA, old-K staging, checkpoint TMA load / store, Gram-C drain, coefficient panel, inverse, g-history append, CLC claims, mailbox |
| 1 (W1) | 32..63 | TMEM allocation, old-U staging, V staging (separate) or V conv (fused), tcgen05 issue: new Gram (separate), history Gram, R, H, fold |
| 2..5 (math) | 64..191 | gate tables (warp 2), D, fold drain, solve, output epilogue; fused: the K / Q conv |

Per item, the math is: X = the step's FP16 K rows (3t + u) and Q rows (from `query_row`). New Gram = X K^T among the
step's tokens. Non-flush: R = S X^T from the checkpoint S, D = history weights x old U, history Gram = X K_old^T, H =
D x history Gram; projection = exp(g_last) R + H. Flush: fold F = D x K_old, S' = exp(g_last) S + F (rounded to the
state dtype, stored), then R = S' X^T is the projection. The coefficient panel and the three 8x8 diagonal-block
inverses turn the projection and V into the new U rows (solve); the query rows give `out`.

### 4.1 Shared memory (`GdpStages._smem_plan`)

One item is in flight per CTA; every buffer is single-buffered except the mailbox. Sizes follow from the layouts in
`_smem_plan`; the swizzled buffers are 1024-B aligned.

| Buffer | Layout | Bytes | Contents and reuse |
|---|---|---|---|
| `sState` (SS) | FP16 [64, 128], two 64-key halves, Sw<3,4,3> | 16,384 | checkpoint (TMA load, `state_full[half]`); flush: fold drain writes S' in place, W0's TMA store reads it. BF16 / FP32 state: R's FP16 operand copy |
| `sX` (SX) | FP16 [32 rows, 128 keys] | 8,192 | K rows 3t + u (0..23), Q rows from `query_row`; R's and the new Gram's operand |
| `sHistGram` (SC) | FP16 [32, 64] | 4,096 | history Gram (H's B operand), stored by `hist_gram_warp`. Fused: first holds the K / Q conv weights |
| `sKt` (SKT) | FP16 [64 rows, 128 keys] | 16,384 | old K: rows 0..23 non-flush, 0..47 flush. V home: rows 32.. non-flush, rows 48..63 flush |
| `sUW` | FP16 48 x 64 | 6,144 | old U rows (32 non-flush, 48 flush); bytes 4096.. double as `sEpilogueScratch` |
| `sPanel` (CPAN) | FP16 [32 targets, 24 sources] | 1,536 | coefficient panel + diagonal inverses. Fused: first holds the V conv weights |
| `sCumLogGate`, `sGateExp` | FP32 [8] each | 32 + 32 | cumulative log gates of the step's tokens and their exps |
| `sHistWeight` | FP32 [48] | 192 | history weights (16 history lanes x 3 updates) |
| `sLastHistGate` | FP32 [2] | 8 | [exp(g_last), g_last] |
| `sDecay` | FP32 (8, (8, 2)), stride (8, (1, 72)) | 544 | signed causal token-pair decay tables (U targets, query targets) |
| `sTargetGate`, `sOutRowOffset` | FP32 [32], int32 [32] | 128 + 128 | per-target gate and output row offsets |
| `sMailbox` | int32 [8, 2] | 64 | item metadata, double-buffered by item parity (4.4) |
| `tmem_holding_buf` | int32 [4] | 16 | TMEM base address from `tcgen05.alloc` |
| `clc_resp` | int32 [4] | 16 | CLC `try_cancel` response |
| mbarriers | 24 x int64 + `clc_mbar` | 200 | 4.3 |

Summed in allocation order with these alignments, the plan ends at about 54,100 B. The fused kernel appends `v_full`,
`weights_full` and `sRawV` (BF16 [24, 64], 3,072 B, 1024-B aligned), which brings it to 56 KB per CTA (fused.py,
the `sRawV` comment). Four CTAs fit per SM (`host.SLOTS_PER_SM` = 4; both kernels launch with `min_blocks_per_mp` = 4).
The exact allocation is only known after compiling.

The V home is 24 rows x 64 FP16 (3 KB) inside SKT, at a different place per path: non-flush rows 32.. (old K uses
rows 0..23), flush rows 48..63 of half 0 and half 1, which the K = 48 fold never reads. On flush, V's block 2 sits
6,144 B past its contiguous position (`v_hi` in `_w1_item`).

### 4.2 Tensor memory

W1 allocates 128 TMEM columns per CTA (`cute.arch.alloc_tmem(128, tmem_holding_buf)`) and frees them after its item
loop. Four resident CTAs use all 512 columns. Column use (`_issue_new_gram`, `_build_d`, `_issue_fold_half`,
`_store_history_gram`, `_drain`):

| Columns | Holds | Writer -> reader |
|---|---|---|
| 0.. | TMEM A: the S2T copy of SX (FP16, repeated over the four 32-lane subpartitions) | S2T -> new Gram, history Gram |
| 0..31 | R accumulator (`drain_cols` = 16 or 32 wide) | R MMA -> math drain |
| 32.. | D (FP16), history weights x old U | math `tcgen05.st` -> H, fold |
| 0.. (FP32 state, flush) | D_lo, the FP16 low part of D | math -> second fold pass |
| 64..95 | new Gram (Gram C), then H | new Gram -> W0 drain (`gram_c_free`), then H -> math drain |
| 96..119 | history Gram (M128 N24, non-flush) | history Gram -> `hist_gram_warp` -> SC |
| 64..127 | fold accumulator F (flush), one 64-key half at a time | F0 / F1 -> math fold drain |

`_make_tiled_mmas` builds five tcgen05 MMAs, all FP16 x FP16 with FP32 accumulation: R (M64, N = `drain_cols`, A
from SMEM), H (M64, N = `drain_cols`, A from TMEM), fold (M64 N64, B MN-major), history Gram (M128 N32; issued as N24)
and new Gram (M128, N = `gram_sources`: 16 when 3T <= 16, else 24).

Panel shape by T (`query_row`, `gram_sources`, `panel_targets`, `drain_cols`; `compact_panel` = T <= 4):

| T | query_row | gram_sources | panel_targets | drain_cols |
|---|---|---|---|---|
| 1, 2 | 8 | 16 | 16 | 16 |
| 3 | 9 | 16 | 16 | 16 |
| 4 | 12 | 16 | 16 | 16 |
| 5 | 24 | 16 | 32 | 32 |
| 6, 7, 8 | 24 | 24 | 32 | 32 |

At T < 8 the math warps zero the SX rows that no copy or conv writes, once per CTA before the prologue barrier
(`_zero_dead_x_rows`).

### 4.3 Barriers

Signals produced by the tensor core or TMA are always mbarriers. Signals produced by threads are mbarriers on the
separate GDP's small-batch path (`small_batch`, one item per CTA) and named barriers elsewhere: on the separate GDP's
CLC path and in the fused kernel at every batch (`small_batch` is False there). The fused kernel keeps three
thread-produced signals as mbarriers: `inverse_ready`, `gate_tables_ready` and `u_retired` (all 32 arrivals).

mbarriers (`_init_barriers`; count = arrivals per phase):

| mbarrier | Count | Producer | Consumers |
|---|---|---|---|
| `state_full[h]`, h = 0, 1 | 1 + 8,192 tx | W0's checkpoint TMA, one per 64-key half | W1 (R, non-flush), math (fold drain, BF16 operand copy) |
| `x_full` | 32 (+ 1024 T tx) | W0: separate X TMA (K window + Q) / fused raw K + Q TMA | W1 (separate), math K / Q conv (fused) |
| `v_full` (fused) | 32 (+ 384 T tx) | W0's raw-V TMA into `sRawV` | W1 V conv |
| `weights_full` (fused) | 1 + 4,096 tx | W0's K / Q conv-weight TMA into SC | math K / Q conv |
| `old_k_ready` | 32 | old-K cp.async (`cp.async.mbarrier.arrive.noinc`) | W1 history Gram and fold (FP8 flush: the math warps' Kt expansion; W1 only syncs `d_ready`); fused W0 fold half F0 |
| `u_full` | 32 | W1's old-U cp.async (fused float8_e4m3fn: also under the fused U port at `FP8_D_EARLY_T`, early D) | math (D) |
| `gram_a_ready` | 1 (float8_e4m3fn, separate T1..T8 (T1..T4) 65, 66 with the scale-row port; fused U port 33 / 34; fused at `FP8_D_EARLY_T` (early D) 1 / 2) | tcgen05.commit after the S2T copy; non-flush: again after the history Gram (float8_e4m3fn: only the history Gram's commit; the issuer issues the new Gram after its S2T copies and its own `s2t_done` commit / wait (was tensor-pipe ordered)); adds W1's 32 old-U noinc arrivals, the table warp's 32 arrivals (separate) and W0's scale-row arrival | the Gram issuer (16-bit); math waits the second (FP8: the only) completion |
| `gram_done` | 1 | tcgen05.commit after the new Gram | W0 (Gram-C drain), W1 (fused), math |
| `r_done[1]` | 1 | tcgen05.commit after R | W0 before the next item's X TMA; math (small batch) |
| `h_done` | 1 | tcgen05.commit after H (after R on flush) | math (projection drain) |
| `fold_done[h]` | 1 | tcgen05.commit after fold half F_h | math fold drain |
| `state_ready` (BF16 / FP32 state) | 128 | math, FP16 operand copy in SS | W1 (R) |
| `clc_mbar` | 1 + 16 tx | W0 lane 0's `issue_clc_query` | W0 claim |
| `early_x_full` (separate GDP, one item per CTA) | 32 | W0's prologue X TMA | W1, which then completes `x_full` |
| small-batch only: `staging_done` 192, `item_retire` 192, `d_ready` 128, `fold_free[0]` 128, `store_ready[h]` 128, `gram_c_free` 32, `inverse_ready` 32, `gate_tables_ready` 128 (fused 32), `u_retired` 128 (fused 32) | | | |

`r_done[0]` is allocated but never initialized or used. `math_done` is the same in 16-bit builds; in float8_e4m3fn
builds it is `s2t_done`: 1 arrival, the new Gram issuer's `tcgen05.commit` after its S2T copies
(spec-literal copy -> MMA ordering), waited with the item phase by that thread only. `fold_free[1]` is used only as
`state_ready`. They stay allocated to keep the later SMEM offsets fixed (`_smem_plan` comment).

Named barriers (`NBAR_*` in gdp_stages.py; id 0 is the prologue `bar.sync` of all 192 threads; id 10 is FP8-only (below); id
3 is `gated_norm.NBAR_NORM`, compiled only with the op's `gated_norm` option, on every path including small batch:
all 128 math threads sync before the norm warps read the other warps' epilogue scratch (`epilogue_smem_rows`: SC rows),
gated_norm.py):

| Id | Name | Arrive | Sync | Threads |
|---|---|---|---|---|
| 1 | `NBAR_SX_READY` (fused) | math, after the K / Q conv | W0, before the new Gram | 160 |
| 2 | `NBAR_RETIRE` | all roles | all roles | 192 |
| 4 | `NBAR_INVERSE_READY` (separate) | W0, panel and inverse written | math, before the solve | 160 |
| 5 | `NBAR_D_READY` | math, D in TMEM (and SC on non-flush) | W1 (separate; fused non-flush) or W0 (fused flush, before F0) | 160 |
| 6 | `NBAR_TABLES_TO_MATH` | math | math | 128 |
| 7, 8 | `NBAR_STORE_READY_W0` + h | math, S' half h in SS (FP16 state; float8_e4m3fn: id 7 only, the code tile SS bytes 0..8191) | W0, checkpoint store of half h (float8_e4m3fn: one TMA box of the code tile) | 160 |
| 9 | `NBAR_STAGING_DONE` | W0 (loads issued), W1 (cp.async groups landed) | math, before the solve | 192 |
| 10 | `NBAR_U_AMAX` (float8_e4m3fn, wide panel T >= 5 only) | math, U rows' per-warp amax partials in UW bytes 3072..3583 | math, before the U quantizer's rates | 128 |
| 11 | `NBAR_TABLES_TO_W0` (separate) | math (warp 2's tables) | W0, panel | 160 (float8_e4m3fn separate T1..T8 (T1..T4), `BAL_WAIT_MERGE_T`: 64, W0 + the table warp; the math warps take the tables on `gram_a_ready`) |
| 12 | `NBAR_GRAM_C_FREE` | W0, Gram C drained | W1, before H or F0 overwrite cols 64.. | 64 |
| 13 | `NBAR_FOLD0_FREE` | math, F0 drained | W1, before F1 | 160 |
| 14, 15 | `NBAR_STORE_READY_W1` + h | math, S' half h in SS | W1, before R's half h | 160 |

compute-sanitizer racecheck reports hazards on some named-barrier edges of multi-item launches. The comment above
`NBAR_RETIRE` explains why they are false positives and how to re-check them.

### 4.4 Item loop, mailbox and CLC claiming

Every role runs the same loop over a cursor `item << 3 | bits`: bit 0 = item parity (the phase of once-per-item
barriers), bit 1 = flush-item parity (fold and store barriers, `gram_a_ready`; FP8 waits it with bit 0 ^ bit 1),
bit 2 = mailbox buffer. The header (`_item_header`) reads the item's metadata from `sMailbox[:, buf]`:

| Word | 0 | 1 | 2 | 3 | 4 | 5 | 6 (fused) | 7 (fused) |
|---|---|---|---|---|---|---|---|---|
| Value | slot | P | base (canonical: b mod R; banked: origin S k) | valid_len | opaque zero | next item | conv-state line | conv position b + P |

`mailbox_words` is 0 in the separate GDP and 2 in the fused kernel. W0 writes the next item's words into the other
buffer at the end of its item (`_publish_next`); the other roles read them after the retire barrier. The opaque zero
(always 0) is added to SMEM descriptor bases so the compiler cannot hoist them out of the loop.

CLC (`_clc_enabled`, the batch plan's `clc`): compiled in when the launch has more items than resident slots
(`host.resident_slots` = 4 x SM count). Grid = items (run-time); each CTA starts at its blockIdx. At the top of an item W0 lane 0 arms `clc_mbar` and issues
`try_cancel`. W0 reads the response in the middle of the item: the separate GDP after its loads
(`_claim_next_item`); the fused kernel in two halves, before its new-Gram issue (`_claim_issue`) and after
`inverse_ready` (`_claim_finish`; `claim_split`). A cancelled CTA's blockIdx is the next item; a failed cancel gives
`num_items`, the exit sentinel. Without CLC each CTA runs one item (cursor + grid x 8 ends the loop).
Exception (float8_e4m3fn, `late_first_claim`: CLC launches of at most 1.25 waves): a CTA's first active item arms
and issues its query after its inverse and reads it right there (`_w0_item`), and a flush first item issues none (its
CTA exits after it: mailbox word 5 = `num_items`); later items and padding first items keep the top-of-item query.
At the PDL release many CTAs are not resident yet (their SMs still drain the conv); an immediate query cancels them,
so their items ran as second items while their slots idled (~150 of 640 items at B8 H80), and a surplus
item claimed behind a flush item set the launch's critical path.

**Batch plan.** B is a run-time value in every build, 16-bit and float8_e4m3fn: the grid (B H items), the one-wave item loop's bound and the
last-wave PDL trigger test (`num_items`; a CLC loop ends at the claim sentinel `ITEM_END`, a constant), the dim-0
extents of the [B, ...] and [B*T, ...] tensors (`host.run_time_views`: one shared symbol per extent, which the
compiled TVM-FFI wrapper checks across the tensors) and, in `pair.SeparatePair`, the workspace regions' offsets. Every
build choice that depends on B is made on the host from B H and the resident slots and passed in as a compile-time
plan (`GdpStages.batch_plan`; `fused.fused_batch_plan`, `gdp.gdp_batch_plan`), which is in the compile key in place of
B, like a tuning knob. A compile happens per distinct (dispatch row, plan), not per B:

| Choice | Fused (`fused_batch_plan`) | Separate GDP (`gdp_batch_plan`) |
|---|---|---|
| `clc` | items > slots | items > slots (else the small-batch path) |
| `history_before_wait` | items <= `fused_prewait_history_max_waves` x slots | items <= 2 x slots |
| `evict_first` | `fused_state_evict_first` "always", or "waves" and 2 x slots < items <= 18 x slots | `state_evict_first` and 2 x slots < items <= 18 x slots |
| `short_one_copy` | - | items > 2 x slots |
| `z_l2_prefetch` | T8, `epilogue_lanes` norm, items >= `Z_L2_MIN_ITEMS` | - |
| `unified_staging` | the unified staging and items > SMs | T < 8 and items > SMs |
| `wide_rows` | out / diagnostic_u / z spanning >= 2^31 elements (64-bit row offsets, `ops.wide_index`) | q / v / out / diagnostic_u / z likewise |

The separate conv takes B H as a run-time argument already; its B-derived configuration (`conv.resolve_config`) is in
its key. The standalone gated norm's B-derived choices are its lanes per row (`lanes_for_rows`) and `wide_rows`.
Materialize and `gdp_gated_rmsnorm` have no B-derived choice.

FP8 builds (float8_e4m3fn state) add the choices of their own to the same plan (`fused.FP8_BATCH_PLAN_FIELDS`,
`gdp.FP8_BATCH_PLAN_FIELDS`); their q_scale area takes B at run time like the other [B, ...] tensors:

| FP8 choice | Fused (`fused_fp8_path_plan`) | Separate GDP (`gdp_fp8_path_plan`) |
|---|---|---|
| `path_order` | the flush-first item order: CLC, B within the per-T / per-(T, H) caps, `fused_fp8_path_order` | CLC, B within the per-T / per-(T, H) caps and the int16 table's capacity (`fp8_path_order`) |
| `path_cap` | the order table's request capacity: the first of 32, 64, ..., 1024, 1280, 2048, 2304, 3072, 3584 >= B (4096 packed) | 32 x the first chunk count >= ceil(B / 32) of 1, 2, 4, 8, then multiples of 4 to 32, then of 8 |
| `path_packed` / `path_parallel` | the packed table (B > 3584) | the five-warp table build (B above the per-T chunk threshold) |
| `path_build` | `lanes` (T8 up to 1280 requests), else `rolled` (`ballot` when `PATH_ORDER_ROLLED_FROM_T` allows it) | - |
| `late_claim_waves` / `evict_all` | - | items <= 1.25 x slots / items > 18 x slots (the late first claim, the EVICT_FIRST state rule) |
| `one_request` | - | B = 1: the Q TMA descriptors over q with a static B extent of 1 (one rank fewer) |

The capacity is the compile-time bound of the table build's loops and the table's SMEM size; the run-time B masks the
requests past it. A plan is therefore shared by every B in a capacity bucket (and the dispatch row's item range), and
one FP8 build serves them all like a 16-bit build. The FP8 kernels read B from the grid (`%nctaid.x` / H) and trace the
[B, ...] / [B*T, ...] tensors with the static dim-0 extent `FP8_STATIC_BATCH` = 2^20 (indexing uses only their static
strides), so their register allocation is that of a static-B build; the host rejects B > 2^20.

The retire (`_retire_item`) ends every item in every role, padding items included: all prior waits and async
completions observed, then named barrier 2 (or the `item_retire` mbarrier on the small-batch path). After it every
per-item buffer may be rewritten. W0 passes it after issuing the next item's X (or raw-input) TMAs, so that load
overlaps the previous item's tail. Exception (float8_e4m3fn, compact panel T <= 4): the math warps retire inside
`_solve_output` before the U rows' quantization and stores (`_fp8_u_tail`), which then overlap W0 / W1's next item.
Math warp 2 (the next item's gate-table warp) skips that tail: before the retire it parks its FP32 U slice in UW bytes
3328..4095, and warp 3 (`W2_HELPER`) quantizes and stores it after the retire. The tail uses only registers, `sUAmax`
(UW bytes 3072..3327 on the compact panel), warp 2's park (UW bytes 3328..4095) and the epilogue scratch slices (UW
bytes 4096..6143), which no role rewrites before the math warps reach the next item's barriers. Any change that lets
another role write UW bytes 3072.. or the epilogue scratch earlier (e.g. an in-flight prefetch), or that moves warp
2's park after the retire, breaks this; re-run racecheck (T4 B100 CLC) after such a change: equality tests do not see
this window (racecheck does see a misplaced park).

## 5. Separate GDP: `GdpReplayKernel` (gdp.py)

Inputs from the conv: `q_buf` (normalized, scaled Q), `v_buf`, `log_alpha`, `beta`, and the K window in the K history
buffer.
Grid = B * H, 192 threads, `hist_gram_warp` = 3. Launch forms (`GdpReplayKernel.kernel`, `run_gdp`):

| Items | Form | Before W0's PDL wait | After |
|---|---|---|---|
| <= resident slots | `small_batch`: one item per CTA, no loop, mbarriers only | first item's old K + checkpoint TMA | item 0's X TMA (`early_x_full`) |
| <= 2 x resident slots | CLC loop | first item's old K + checkpoint TMA | |
| > 2 x resident slots | CLC loop, `short_one_copy`; EVICT_FIRST on X and checkpoint TMAs up to `EVICT_FIRST_WAVES` (18) waves when `evict_first` (FP8 state: also above 18 waves, always) | first item's checkpoint TMA only | |

W1 and the math warps execute `griddepcontrol.wait` at role entry. The GDP never triggers its dependents early.

Per item (CLC loop):

- W0: wait `r_done[1]` of the previous item (R was SX's last reader); X TMA into SX (`_issue_x`: K window from the K
  history buffer, one T-slot box per key half, token by token if the canonical window wraps or a short window runs on
  1-2 waves; Q rows from `q_buf`); wait for the previous checkpoint store to finish reading SS; retire; CLC query.
  `_w0_item`: old-K cp.async into SKT (`old_k_ready`), checkpoint TMA into SS (`state_full`); arrive barrier 9; claim;
  Gram-C drain from TMEM cols 64.. into `sPanel` (arrive barrier 12), the coefficient panel (after barrier 11, warp
  2's tables), the inverse (`_inverse_cols` with `column_inverse`, else `_inverse_regs`); arrive barrier 4; g-history
  append (`sCumLogGate`, plus g_last on non-flush); flush: checkpoint TMA store per half after barrier 7 + h
  (float8_e4m3fn: the code tile once, after barrier 7).
- W1: old-U cp.async into `sUW` (`u_full`), V rows from `v_buf` into the V home by cp.async (`_stage_v`); wait
  `x_full`; with `short_one_copy`, zero the dead tokens' SX rows (`_zero_short_x`); S2T + new Gram
  (`gram_a_ready` 16-bit only, `gram_done`); non-flush: history Gram (M128 N24) after `old_k_ready`; R, H or the
  fold (section 7); `h_done`; `cp.async.wait_group 0`, arrive barrier 9.
- Math: warp 2 loads log_alpha, the history g values and builds the tables (`_gate_inputs`, `_gate_tables`), arrive
  barrier 11; wait `gram_done`, sync barrier 6; D (`_build_d`) after `u_full` (fused float8_e4m3fn at
  `FusedConvGdpKernel.FP8_D_EARLY_T` = T2..T8, early D: the non-flush D, and at `FP8_D_EARLY_FLUSH_T` = T5 / T6 (and
  where an FP8 table row sets the knob `fused_fp8_d_early_flush`)
  the flush D too, is built right after `gate_tables_ready` and `u_full`, BEFORE the Gram waits: FP8's TMEM A is cols
  0..31, so D's cols 32.. are not read by the new / history Gram; it fills the math warps' wait behind the
  spec-literal `s2t_done`); non-flush: warp 3 stores the history Gram to SC; arrive barrier 5; flush: fold drain
  (section 7); wait `h_done`, drain R (and H); sync barrier 9; solve and epilogue (`_solve_output`, waits barrier 4):
  U rows -> U history buffer append slots (FP16), queries -> `out` (BF16), +0 into dead rows. A padding item
  (slot < 0) stores +0 into its output rows (`_zero_out_rows`). With the op's `gated_norm` (compile-time
  `gated_norm_eps`): the gate / weight words are loaded before the R / H wait, and the last epilogue slab's query rows
  are stored as their gated RMSNorm by `_norm_query_rows` (named barrier 3, then ceil(T / 4) math warps, 8 lanes per
  (token, head); gated_norm.py). The separate GDP uses a spread form at T5-T8 (`GdpStages.norm_spread`: ceil(T / 2)
  math warps, 16 lanes per (token, head), `gated_norm.normalize4`; same bytes); the fused kernel keeps 8 lanes, since
  the spread form spills at its register cap. Implementation `epilogue_smem_rows` (`gated_norm_impl`): the gate
  factors are computed at the item's start, the query rows are published into SC as [T, 64] BF16 rows, and after
  barrier 3 one full math warp normalizes each row (byte-identical).

Short windows (n < T): above 2 waves every item takes full boxes and one solve copy with masked stores
(`short_one_copy`); at 1-2 waves dead tokens' boxes read out of bounds (TMA zero-fills them) and a masked solve copy
runs.

## 6. Fused conv + GDP: `FusedConvGdpKernel` (fused.py)

One kernel per step. The conv outputs stay on chip except the contract's own (the K history buffer window and the conv
state): there is no `q_buf`, `v_buf`, `log_alpha` or `beta`. Grid = B * H, 192 threads, the GDP stages of section 4
with `smem_conv` = True, `claim_split` = True, `column_inverse` = True, `hist_gram_warp` = 2, `mailbox_words` = 2.
`inverse_packed_f32x2` is on at T8; `unified_staging` defaults to T < 8 (`fused_unified_history_staging`). The gates
come from the raw in_proj logits (`raw_gates`), computed with the separate conv's gate arithmetic (`gate_log_alpha`,
`gate_beta`).

Extra SMEM roles:

| Buffer | Fused use | Producer -> consumer | Freed by |
|---|---|---|---|
| SX | raw BF16 K / Q rows by TMA, overwritten in place by the FP16 conv outputs | W0 TMA (`x_full`) -> math conv -> barrier 1 -> W0 (K-history store, S2T, new Gram) | `r_done[1]` (R) |
| `sRawV` | raw BF16 V rows 3t + u (24 x 64, 8-token size at every T) | W0 TMA (`v_full`) -> W1 V conv | `r_done[1]` |
| SC | K / Q conv weights, 4 x 1,024 B (Q, K u0..u2) | W0 TMA (`weights_full`) -> math conv | then the history Gram (non-flush) |
| `sPanel` | V conv weights, 3 x 64 channels x 4 taps (1,536 B) | W1 cp.async -> W1 registers -> `u_retired` | then W0's panel rows |
| V home (SKT) | V conv outputs (FP16) | W1 -> solve | retire |

Prologue (W0 unless noted): W1 allocates TMEM. W0 reads the first item's metadata, prefetches every TMA descriptor,
initializes the barriers, and fills mailbox buffer 0. With `fused_first_item_early` = 2 it issues the first item's K / Q
conv-weight TMA before its PDL wait. Up to `fused_prewait_history_max_waves` x resident slots items (default 2 waves) it
issues the first item's old K and checkpoint TMA and executes its PDL wait before the CTA barrier; above, it issues only
the checkpoint TMA, after the CTA barrier, and then waits (the FP8 fused kernel's `fused_fp8_history_prewait`: the old K too,
still after the barrier). `fused_prewait_history_on_math_warp` moves the old-K part to math warp 2.
At T < 8 the math warps zero the dead SX rows. Then the CTA barrier (id 0). W1 and the math warps execute
`griddepcontrol.wait` at role entry; the raw X and the gate logits are read only after every role's wait.

Per item, W0:

1. Wait `r_done[1]` of the previous item, then wait for the previous K-history and checkpoint bulk stores to finish
   reading SX / SS.
2. Raw-X TMAs (`_issue_raw_x`): K / Q into SX (one box per key half, `x_full`) and V into `sRawV` (`v_full`).
3. Retire the previous item (barrier 2).
4. Load the gate inputs: b logit on lanes 3t + u < 3T, a logit on lanes t < T (and A_log, dt_bias, the history g
   value with `fused_gate_params_with_logits`). Issue the K / Q conv-weight TMA into SC (`_issue_conv_weights`).
5. Arm the CLC query.
6. `_w0_item`: gate tables (`_w0_tables`, `gate_tables_ready`; with `fused_gate_tables_on_math_warp` math warp 2 builds
   them and W0 forms only beta); old-K staging and checkpoint TMA unless issued in the prologue; arrive barrier 9;
   `_claim_issue`.
7. `_w0_issue_gram`: sync barrier 1 (the math warps' K / Q in SX); for a full window (n == T), the K-history TMA store
   of SX's K rows (`_store_new_k`; after the inverse with `fused_k_ring_store_after_inverse`); S2T + new Gram.
8. Wait `u_retired`, drain Gram C into the panel (arrive barrier 12); flush: issue fold half F0 after barrier 5 and
   `old_k_ready` (`_w0_issue_fold0`).
9. Inverse, arrive `inverse_ready`; `_claim_finish` (mailbox words 5..7, `fused_next_item_tap_l2_prefetch` L2 hints for
   the claimed item's tap rows); g-history append; flush (FP16 state): checkpoint TMA store.
10. Publish the next item's mailbox words.

W1, per item: old-U cp.async (`u_full`); the V conv (`_conv_v`, 24 lanes x 8 channels; `_conv_v_32_lanes` with
`fused_v_conv_32_lanes`: 32 lanes x 6 channels): stage the V weights into `sPanel` by cp.async, wait `v_full`, read the
weights into registers, arrive `u_retired`, then conv + SiLU from `sRawV` and the conv-state taps, FP16 outputs into the
V home, conv-state rows of the V channels (t < n). Then wait `gram_done`; non-flush: history Gram; flush: F1 after
barriers 12 and 13; R, H, `h_done`, barrier 9 (section 7).

Math warps, per item: the K / Q conv in place in SX (`_conv_kq_smem`). Warp w = 2..5 owns SX row vector w - 2 (Q, K
u0, K u1, K u2); lane l covers 8 channels (l % 16) and every other token (parity l / 16). Old taps come from the conv
state before the `x_full` wait; the weights from SC after `weights_full`. Each lane writes its FP16 outputs into SX
(+0 for t >= n), its conv-state rows (t < n), and the K-history rows W0 does not publish (short windows, and canonical
slots past R - 1). Then `fence.proxy.async`, arrive barrier 1, wait `gate_tables_ready`, and continue as the
separate GDP's math warps (D, fold drain, projection, solve, epilogue) with `hist_gram_warp` = 2.
`fused_conv_engine` = "registers" replaces the SMEM conv with `_conv_one_pass` on the math warps (global loads; K / Q 4
channels per lane, V 2), which also writes the V home; W1 then only arrives `u_retired`.

Knobs. `FusedConvGdpKernel.KNOBS` (19 names) are compile-time attributes that change code shape. Every value computes
the same outputs except `fused_conv_engine="registers"` (K / Q within 1 ulp: 4 channels per lane sum the norms in
another order). The dispatch picks a knob set per (arch, T, H, B * H range) from `FUSED_KNOBS_BY_H`, then
`FUSED_KNOBS_BY_ARCH` (which covers every item count). Defaults: `fused_prewait_history_max_waves` 2,
`fused_first_item_early` False, `fused_conv_engine` "smem_staged", `fused_state_evict_first` None,
`fused_kq_conv_pingpong` None (on at T5-8, `KQ_PINGPONG_T`), `fused_kq_conv_unmasked_full_window` None (on except T3,
`KQ_UNMASKED_FULL_WINDOW_OFF_T`), `fused_unified_history_staging` None (T < 8), every other knob False.
The float8_e4m3fn fused kernel adds `FusedConvGdpKernel.FP8_KNOBS` (all `fused_fp8_*` plus `fp8_u_item_scale` and the
bench-only `cp_layout_pad`); a 16-bit build rejects them. Section 10 lists the FP8 compile paths.

## 7. Flush and non-flush items

A step flushes when P >= flush_min (default 9; P <= 8 on non-flush items, P <= 8 + T <= 16 on flush items).

| | Non-flush (P < flush_min) | Flush (P >= flush_min) |
|---|---|---|
| Old K staged | 3P <= 24 rows, SKT rows 0..23 | 3P <= 48 rows, SKT rows 0..47 |
| Old U staged | 32 rows of `sUW` (rows >= 3P zero-filled) | 48 rows |
| V home | SKT rows 32.. | SKT rows 48..63 (block 2 at +6,144 B) |
| History term | history Gram (W1, TMEM cols 96..), stored to SC as FP16; H = D x SC into cols 64.. | fold F = D x K_old over K = 48, two 64-key halves into cols 64..127 |
| Checkpoint | read only (TMA into SS, `state_full`) | S' = exp(g_last) S + F written into SS by the math drain, rounded RN or SR (`stochastic_rounding="shared_value"`, `rand_seed`); stored per half |
| Checkpoint store | none | FP16: W0 TMA store per half (barrier 7 + h); float8_e4m3fn: W0 TMA store of the code tile after barrier 7, the row scales from the math warps' registers; BF16 / FP32: math warps from registers |
| R | S X^T after `state_full[h]` | S' X^T after `store_ready` half h (barrier 14 + h) |
| Projection | exp(g_last) R + H | R |
| g-history append | g_last + cumulative g of the step | cumulative g of the step |
| Append slots (banked) | S k + P + t | S (1 - k) + t |

Fold order (separate GDP): W1 waits barrier 5 (D ready) and barrier 12 (Gram C drained), issues F0, waits barrier 13
(the math warps drained F0), issues F1; the math warps drain each half after `fold_done[h]` and `state_full[h]`,
write S' to SS, arrive barriers 14 + h and 7 + h. In the fused kernel W0 issues F0 (after barrier 5) and W1 issues F1.
With an FP32 state the fold adds a second pass with D's low FP16 part (`fold_split`, `_issue_fold_half_lo`).

## 8. PDL points

| Kernel | Before `griddepcontrol.wait` | Trigger |
|---|---|---|
| separate conv | metadata, weights; taps with `taps_before_pdl_wait` | `launch_dependents` at entry (`trigger="entry"`) |
| separate GDP W0 | first item's old K + checkpoint (<= 2 waves) or checkpoint only (> 2 waves) | none (implicit at kernel end) |
| separate GDP W1, math | nothing | |
| fused W0 | first item's checkpoint; old K up to `fused_prewait_history_max_waves` waves (above: with FP8 `fused_fp8_history_prewait`); conv weights with `fused_first_item_early` = 2 | none |
| fused W1, math | nothing (math warp 2: the first item's old K with `fused_prewait_history_on_math_warp`) | |
| standalone gated norm (`gated_norm.GatedNormKernel`) | z and the norm weight | with `launch_dependents`: after its loads |

With the op's `launch_dependents` (compile-time `GdpStages.launch_dependents`), W0 of the GDP / fused kernel executes
`griddepcontrol.launch_dependents` at the start of each item in the launch's last wave (item + resident CTA slots >=
items); the GDP / fused kernel also does so whenever the standalone gated norm is its dependent. Without it (default)
the trigger is implicit at kernel end, as in the table.

The op's `enable_pdl` (default False, opt-in; the kernels' `pdl`) decides only how its first kernel (the separate conv
or the fused kernel) launches: with `enable_pdl=True` as a PDL dependent of the caller's kernel, waiting as in the
table; with `enable_pdl=False` without PDL and without its waits (`pdl_wait=False`), so it starts after its predecessor
completes. The chaining between the op's own kernels does not depend on it: the separate conv always triggers at entry,
and the separate GDP and the standalone gated norm are always launched as PDL dependents of the previous op kernel, with
the waits in the table. The caller-facing `launch_dependents` trigger applies with `enable_pdl=True` only.

Everything read before a wait is not written by the predecessor kernels of the layer: metadata, weights, the checkpoint,
the history slots of the history buffers and the conv-state tap rows. The standalone norm's z is the in_proj output,
complete before the GDP / fused kernel it depends on passed its own wait and triggered it. The conv writes only the
append slots, which are disjoint from the history slots (P + T <= R).

## 8a. Standalone gated norm: `GatedNormKernel` (gated_norm.py)

The op's gated RMSNorm where `dispatch.GATED_NORM_TABLE` places it standalone, in the op's host function after the GDP /
fused kernel (`fused.FusedThenNorm`, `pair.SeparatePair`). In place on out: 128 threads per CTA, 8 lanes per (token,
head) row, or 4 lanes from `FOUR_LANES_FROM_ROWS` (98,304) rows; issue-bound (16-B loads of out and z, the weight
from L2), so 4 lanes per row cut the per-row instructions at large row counts. With PDL it loads z and the weight
before its `griddepcontrol.wait`, then out after it. It runs the epilogue's `gate` /
normalize code and summation tree (same bytes); rows of dead tokens and padding requests are not written.

`gdp_gated_rmsnorm` (op.py) runs the same arithmetic and lane layout as `GatedRmsNormKernel` over generic rows: x, z and
out `[rows, 64 H]` views, every row normalized (no replay metadata), out of place or in place. On the op's un-normed
output it writes the standalone placement's bytes.

## 9. Facts only a compile shows

These are not tested on CPU: the exact SMEM total per CTA (section 4.1 gives the sum of the allocations), register
counts and the resulting occupancy beyond the 4-CTA `min_blocks_per_mp` hint, SASS identity of knob defaults, and the
TMA box shapes (built in `GdpReplayKernel.__call__`, `FusedConvGdpKernel._conv_tmas`). The GPU tests cover
them.

## 10. FP8 state (float8_e4m3fn)

The FP8 path is a set of `cutlass.const_expr` branches on `state_fp8` inside the same kernel classes (`RingConvKernel`,
`GdpStages`, `GdpReplayKernel`, `FusedConvGdpKernel`); the 16-bit traces do not change. The differences:

- **Conv.** K and Q rows are E4M3 codes on the fixed grid 1/448 (code = RNE(448 x the L2-normalized row)): no K / Q
  row scale is stored or loaded (`conv.KQ_FIXED_SCALE`, `GdpStages.fp8_kq_free_*`). K codes go to the K ring; Q codes
  feed the Q matmuls only (no Q ring; the separate pair passes them through its workspace). The attention scale is
  applied by the GDP as a compile-time constant.
- **Checkpoint.** W0 loads the E4M3 code tile by TMA and the 64 FP32 row scales. The Grams and R run on the codes
  (tcgen05 kind::f8f6f4) and the scales are applied after the MMAs (gate tables, W0's panel, the R drain). On flush
  the fold is quantized per dv row: r = 448 / max(amax, 448 x 2^-117), RN or stochastic codes (`cvt.rs`), and the row
  scale by the least-squares fit (the op's default, `fp8_scale_fit="lsq"`) or the norm fit (`fp8_scale_fit="norm"`,
  the kernel classes' default; `GdpStages.FP8_SCALE_FITS`). W0 stores the code tile after barrier 7.
- **History.** K history rows are E4M3 codes on the same 1/448 grid; U rows are E4M3 codes with one FP32 scale per
  64-value row (`u_scale`), quantized in the solve epilogue (`_fp8_u_tail_dv` on the compact panel T <= 4,
  `_fp8_u_quant_xpose` on the wide panel). `_build_d` reads the old U codes by ldmatrix .b8 and the U scale rides on
  the history weights (`_gate_tables`). The flush D is built in the two-rounding form fl16(fl16(c) x code)
  (`GdpStages.FP8_D_SINGLE_ROUNDING` = False; True builds the single-rounding D everywhere).
- **Compiles.** `Fp8GdpEntry`, `Fp8ConvEntry`, `Fp8PairEntry` and `Fp8FusedEntry` take B at run time as the 16-bit
  entries do; their B-derived choices are in the batch plan ("Batch plan" above). The attention scale is compiled in
  (`q_attn_scale`), so each distinct `scale` compiles its own FP8 kernels.
- **Dispatch.** `dispatch._select(..., fp8=True)` (`_select_fp8`). Norm on: the complete plans of
  `FP8_GATED_NORM_TABLE_SM100` / `_SM103` (the form and head buckets of `GATED_NORM_TABLE_SM100` / `_SM103`: family,
  fused knob set, separate options per T, bucket and item range), with `FP8_GATED_NORM_LAYOUT` for the canonical
  history layout. Norm off: the norm-on plan of the same call without the norm (no placement; the norm-only knobs and
  options of `FP8_NORM_ONLY_OPTIONS` dropped; no PDL trigger or grid for a standalone norm). On sm_103, a head bucket
  outside `FP8_GATED_NORM_OWN_HEADS` takes the sm_100 plan where that plan is fused, norm on and off. Every FP8
  plan adds the plan fields `FP8_PDL_TRIGGER`, `FP8_FUSED_WORK_TABLE` and `FP8_NORM_GRID` (a table row's
  `FP8_TABLE_PLAN_KEYS` replace them; norm off: trigger "none", grid None) and, on DSL >= 4.8, the in-kernel new-Gram
  MMA (`FP8_48_GRAM_MMA_LOCAL`). A caller-built work table (`work_table.py`) is a private benchmarking path
  (`op._fp8_private_options`), not part of the API.
- **Materialize** (`MaterializeKernel._item_fp8`, materialize.py). Per (request, layer, head) item: the checkpoint's
  codes and `state_scale`, K codes as FP16 (exact) for the B operand, A = fl16(fl16(c) x code_u) with
  c = fl32(fl32(w x fl32(2^8 / 448)) x u_scale) and w = exp(g_last - g_s) (ex2.approx; the separate pair's two-rounding flush
  operand), M64 N128 K16 MMAs into TMEM, then the drain adds fl32(decay x state_scale) x 2^8 x code (decay = exp(g_last)) and quantizes each
  dv row with the flush's r, conversion (`cvt.rs` with the request's noise, or `cvt.rn`) and compiled-in
  `fp8_scale_fit`; the row amax pairs lanes l and l ^ 16. The scale tables
  (`gdp_conv_replay_materialize_scale_tables`) are four extra kernel arguments; the 16-bit kernel ignores them.

## Appendix: terms

Kernel-internal terms; each entry names the identifier that defines it. The caller-facing terms (requests, items,
pool slots, waves, symbols, history layouts) are in README.md.

### Launch shape and item loop

- **small batch** (`GdpStages.small_batch`): the separate GDP with items <= resident slots; one item per CTA, every
  signal an mbarrier, no item loop. Off it, thread-produced signals are named barriers (`NBAR_*`).
- **fused launch**: the fused kernel's only form (`kernel`): grid = items, CLC (cluster launch control) claiming
  when items exceed resident slots, at every batch.
- **claim / CLC claiming**: a running CTA asks the hardware scheduler (CLC `try_cancel`) to cancel a not-yet-launched
  CTA of the same grid and takes its blockIdx as its next item (`GdpStages._claim_next_item`). A failed claim yields
  the exit sentinel `num_items`.
- **claim split** (`GdpStages.claim_split`, fused only): W0 reads the claim response before its new-Gram issue
  (`_claim_issue`) and finishes it after `inverse_ready` (`_claim_finish`).
- **mailbox** (`sMailbox`): an 8 x 2 int32 SMEM array, double-buffered by item parity; W0 writes the next item's
  metadata words (slot, P, base, valid_len, opaque zero, next item; fused also conv line and conv position).
- **cursor**: the per-role loop variable `item << 3 | phase bits` (bit 0 item parity, bit 1 flush parity, bit 2
  mailbox buffer).
- **retire** (`GdpStages._retire_item`): the per-item 192-thread barrier after which every per-item SMEM / TMEM
  buffer may be rewritten.

### History buffers and flush (kernel side)

- **bank word**: the banked bank k reaches the kernels through the bank_words (fused, separate conv) or ring_start
  (separate GDP) pointer.
- **history origin** (`GdpStages._ring_origin`): banked, S k, the slot of history entry 0; the mailbox base word in
  banked mode.
- **fold**: the flush's checkpoint update S' = exp(g_last) S + D x Kt (`_issue_fold_half`, `_write_fold_contig`), run
  as two 64-key halves (F0, F1), rounded to the state dtype (RN or stochastic).
- **non-flush**: P < flush_min. The checkpoint is read, not written; the history enters through the history Gram and
  H.

### Roles and GDP stages

- **W0**: warp 0 of the GDP / fused CTA: X / raw-input TMAs, old-K staging, checkpoint TMA load / store, Gram-C
  drain, coefficient panel, inverse, g-history append, CLC claims, mailbox. Fused: also gate tables (by default), the
  new-Gram issue, the K-history TMA store and fold half F0.
- **W1**: warp 1: TMEM allocation, old-U staging, V staging (separate) or V conv (fused), the tcgen05 (UMMA,
  the Blackwell tensor-core MMA) issues: new Gram (separate), history Gram, R, H, fold halves.
- **math warps**: warps 2..5 (128 threads): gate tables (warp 2, separate GDP or `fused_gate_tables_on_math_warp`), D,
  fold drain, solve, output epilogue; fused: the K / Q conv in SX.
- **new Gram**: K_window x [K_window; Q] (M128, N = `gram_sources`), the coefficients among the step's tokens.
- **history Gram**: X x old K (M128 N24, non-flush only), stored to SC as FP16.
- **R**: S x X, the checkpoint's projection onto the step's K / Q rows. (Also the history size; context decides.)
- **D**: history weights x old U, the history's contribution as an MMA operand in TMEM.
- **H**: D x history Gram (non-flush).
- **coefficient panel** (`sPanel`): the FP16 block-lower matrix the solve multiplies by (diagonal-block inverses,
  -coef below them, causally masked +coef on query rows).
- **inverse**: the three 8x8 unit-lower diagonal-block inverses W0 computes (`_inverse_regs` / `_inverse_cols`).
- **solve**: the math warps' blocked triangular solve producing U rows and query outputs (`_solve_output`).
- **compact panel** (`compact_panel`, T <= 4): 16 targets (K rows 0..3T-1, Q rows from max(3T, 8)) instead of 32.
- **targets / sources**: solve columns (U rows + query rows) / K rows that feed them.
- **query_row**: first Q row of SX / the panel: 24, or max(3T, 8) on the compact panel.
- **V home**: the SKT region holding the item's V rows (rows 32.. non-flush, rows 48..63 flush).
- **unified staging** (`unified_staging`): one old-K / old-U staging body for flush and non-flush (T < 8, compiled
  only when CTAs share an SM).
- **short window / short row**: an item with valid_len < T. **short_one_copy**: the separate GDP's > 2-wave form
  that loads full boxes and zeroes dead rows, with one solve copy.
- **column inverse** (`column_inverse`): the column form of the inverse; **inverse_packed_f32x2**: its packed f32x2
  form (T8).

### Separate-GDP option sets (`dispatch._GDP_*`)

- **`_GDP_COL_INV`**: `column_inverse` + `inverse_packed_f32x2` (the GDP builds `inverse_packed_f32x2` only with
  `column_inverse`).
- **`_GDP_COL_INV_EF`**: + `state_evict_first` (acts at > 2 and <= 18 waves).
- **`_GDP_COL_INV_BRANCHLESS`**, **`_GDP_COL_INV_EF_BRANCHLESS`**: + `inverse_branchless_select`: W0 selects its
  diagonal-block input column without the lane < 24 branch; byte-identical values. In the fused
  kernel it is the knob `fused_inverse_branchless_select`.
- **`_GDP_ROW_INVERSE`**: column inverse off.

### Fused knob sets (`dispatch._FUSED_*`, short names)

- **D**: the defaults (no knob set).
- **G** (`_FUSED_EARLY`): `fused_gate_params_with_logits` + `fused_first_item_early=True`.
- **N** (`_FUSED_EARLY_NOHIST`): G + `fused_prewait_history_max_waves=0` (no first-item history load before the PDL
  wait).
- **NM** (`_FUSED_EARLY_NOHIST_MATHTAB`): N + `fused_gate_tables_on_math_warp` (gate tables on math warp 2).
- **GK1** (`_FUSED_EARLY_HISTMATH`): G + `fused_prewait_history_on_math_warp` (math warp 2 stages the first item's
  pre-wait old K).
- **suffix s** (`_FUSED_BRANCHLESS_INV`): + `fused_inverse_branchless_select`.
- **suffix c** (`_FUSED_LATENCY_STACK`, the latency stack): + `fused_next_item_tap_l2_prefetch`,
  `fused_k_ring_store_after_inverse`, `fused_v_conv_unmasked_store`, `fused_u_pad_constant_copy`,
  `fused_v_conv_32_lanes`, `fused_conv_weight_lane_offset`.
- **Nsc / Nc**: N + s + c / N + c (`dispatch._FUSED_NOHIST_BRANCHLESS_LATENCY`, `_FUSED_NOHIST_LATENCY`).
- **`_KQ_UNROLL` / `_KQ_PINGPONG_OFF`**: single-knob modifiers `fused_kq_conv_unroll=True` /
  `fused_kq_conv_pingpong=False`.
- **"+knob=v" modifiers**: short names append overrides, e.g. `Nsc+kq_conv_unroll=T+kq_conv_pingpong=F`; knob means
  `fused_<knob>`; v is T / F / N (None), an integer or a string.

### Fused knobs (`FusedConvGdpKernel.KNOBS`)

- **`fused_` prefix**: a fused-kernel tuning knob, compile-time. Every value computes the same outputs except
  `fused_conv_engine="registers"` (K / Q within 1 ulp).
- `fused_kq_conv_unroll`: fully unroll the K / Q conv token loop.
- `fused_kq_conv_pingpong` (None = on at T5-8, `KQ_PINGPONG_T`): the K / Q conv token loop over step pairs with a
  rotating tap window.
- `fused_kq_conv_unmasked_full_window` (None = on except T3, `KQ_UNMASKED_FULL_WINDOW_OFF_T`): a full window runs the
  K / Q conv loop without valid_len masks.
- `fused_state_evict_first`: None / "waves" / "always": EVICT_FIRST on the checkpoint TMAs.
- `fused_prewait_history_max_waves` (2): W0 issues the first item's old K before its PDL wait up to this many waves.
- `fused_prewait_history_on_math_warp`: math warp 2 stages that pre-wait old K instead of W0.
- `fused_first_item_early` (False / True): the first item's raw-X TMA right after the prologue / PDL wait and its
  conv-weight TMA before the PDL wait.
- `fused_gate_params_with_logits`: A_log / dt_bias and the history g value load with the gate logits.
- `fused_gate_tables_on_math_warp`: math warp 2 builds the gate tables instead of W0.
- `fused_conv_engine`: "smem_staged" (raw inputs by TMA, conv in SMEM) or "registers" (`_conv_one_pass`, register
  conv).
- `fused_unified_history_staging` (None = T < 8): the unified old-K / old-U staging.
- `fused_conv_weight_lane_offset`: one swizzled weight shared-load offset per lane.
- `fused_inverse_branchless_select`: the branchless W0 inverse select in the fused kernel.
- `fused_next_item_tap_l2_prefetch`: W0 lanes 0..13 L2-hint the claimed next item's three conv-state tap rows.
- `fused_k_ring_store_after_inverse`: the full window's K-history TMA store after `inverse_ready`.
- `fused_v_conv_unmasked_store`: the V conv stores dead tokens' outputs unmasked into the V home.
- `fused_u_pad_constant_copy`: T8 non-flush old-U pad rows 24..31 by a constant-false copy.
- `fused_v_conv_32_lanes`: W1's V conv on 32 lanes x 6 channels instead of 24 lanes x 8.
- `fused_ptxas_o2`: ptxas -O2 instead of -O3 for the fused compile (`FusedConvGdpKernel.ptxas_options`). The B200 and
  B300 tables set it in norm-off knob sets (`dispatch._PTXAS_O2`) and in norm-on knob sets of
  `dispatch.GATED_NORM_TABLE_SM100` / `_SM103`, where a DSL 4.8 spill makes -O3 >= 1 % slower than -O2; the comment
  there says where and why. Where an -O3 build with the forms below (`dispatch._FORM_*`) is at most 1 % slower at every
  timed cell, the row uses it instead. Rows that run -O2 (per head bucket, reached at H 1-128 and any B): B200 13
  norm-off and 16 norm-on, B300 29 norm-off and 14 norm-on.
- Live-range forms. DSL 4.8's NVVM keeps some values live from where they are computed to
  where they are used, which can spill at the fused kernel's 80-register cap; these forms compute them later:
  - `fused_k_ring_addr_per_store`: W0's K-ring stores form each store's 64-bit address at the store from 32-bit parts,
    instead of one 64-bit head address kept across the token loop.
  - Always on (no knob): the math warps derive the flush barrier parity from the item cursor at each wait, instead
    of once at the item start (`GdpStages.flush_parity_at_wait`).
  - `fused_v_addr`: where the math warps select the item's V home (flush or non-flush buffer): `item_start` (default),
    `warp_uniform` (at the item start, marked warp-uniform so ptxas keeps it in a uniform register) or `solve` (at the
    solve, from the history length).
  - `fused_v_weights_wait_late`: W1's V conv waits for its weight copy after the V-full barrier and its first state-row
    load, so the conv-state tap loads issue before that wait.
  - `fused_kq_conv_tap_major` (1, 2, 4 or 8; default 1): the K / Q conv's eight per-channel 4-tap FMA chains are
    emitted tap-major in groups of this many channels (`conv_math.conv_taps`), with the same FMAs and outputs. ptxas
    -O3 keeps channel-major chains one after another, so every FHFMA waits on the one before it; -O2 interleaves
    them. 1 is the channel-major kernel unchanged.
  - `fused_math_single_item`: on a non-CLC grid of one item per CTA, the math warps exit after their item with a
    constant cursor instead of reading the next one. ptxas -O3 then folds the math loop and keeps the global-memory
    descriptor in a uniform register (otherwise it can sit in R, with an R2UR before each global access).
  - `fused_conv_row_mask`: for a power-of-two conv-state ring (R_c), the tap and output rows wrap with `& (R_c - 1)`
    instead of a conditional subtract.
  - `fused_conv_defer_wrap` (banked rings, R_c not a power of two or the row mask off): the oldest tap row is
    `replay_pos mod R_c` (unsigned) and x_0's row stays unwrapped (up to R_c + 2); each later tap / store row is wrapped
    by one conditional subtract where its address is formed. Same addresses and outputs.
  - `fused_checkpoint_split`: with W0 pre-wait history, W0 issues the first item's old K before the initial CTA
    barrier and its checkpoint TMA after it (still before the PDL wait). Same loads and outputs.
  - `fused_kq_conv_rolled_partial`: the K / Q conv's partial-window token loop (valid_len < T, next to the unmasked
    full-window loop) is rolled. Same outputs.
  - `fused_math_refresh_tid`: the math warps re-read the thread index after the SX-ready arrival instead of keeping
    tid / lane live across the K / Q conv. Same outputs.
  - No knob: at T4 with the row mask on a CLC grid with W0 pre-wait history, W0 issues the first item's old K before the
    initial CTA barrier and its checkpoint TMA after it (still before the PDL wait), which keeps the global descriptor
    uniform under ptxas -O3.
- Instruction-cut knobs for both state dtypes (`None` = the dtype's default: FP8 the per-T class rules, 16-bit off;
  True / False force the form; same values either way). The separate GDP takes the same four as `run_gdp` options
  without the `fused_` prefix (`cursor_word`, `solve_v_lane`, `stage_row_limit`, `gwait_literal`).
  - `fused_solve_v_lane`: the solve's V-tile ldmatrix addresses from one per-lane swizzled offset per item instead of
    CuTe's partition per tile (FP8 default `GdpStages.SOLVE_V_LANE_FUSED_T` / `_SEP_T`).
  - `fused_stage_row_limit`: the old-K / old-U staging's zero-fill predicate as one per-lane row limit per item (FP8
    default `STAGE_ROW_LIMIT_T`, every T).
  - `fused_gwait_literal`: the 16-bit new Gram's S2T copy split as chunk 1, the `gram_a_ready` commit, then chunk 0
    (each copy at its MMA's TMEM A address), then the wait (the FP8 new Gram always takes this order).
  - `fused_cursor_word` (CLC loops): W0 lane 0 stores the whole next loop cursor in mailbox word 5, and W1 and the math
    warps load it instead of re-deriving it (FP8 default: fused `FP8_CURSOR_WORD_T`, separate all T but
    `FP8_CURSOR_WORD_OFF_T`).

### Separate conv flags (`conv.run_conv` keywords, `dispatch._CONV_*`)

- **codegen_options**: code-size options of the conv-state / history path (`conv.CODEGEN_OPTIONS`): `hoisted_path` (role
  branch outside the token loop), `incremental_row_addr` (row addresses as base / wrapped base + t * stride),
  `unsigned_ring_mod` (unsigned modulo of the slot / row positions), `state_rows_from_window` (smem staging: conv-state
  rows written from the window registers). Same values.
- **static_shape**: H and the x row pitch compiled in (`RingConvKernel.shape`).
- **l2_prefetch_ahead**: L2 prefetch of the inputs of item `item + l2_prefetch_ahead` by the spare lanes (0 = off).
- **input_staging**: "regs" (x rows and taps in registers) or "smem" (cp.async into SMEM, read back per token group).
- **conv_state_store_hint**: "evict_first" (conv-state stores evict_first with l2_store_hints) or "none" (no hint).
- **l2_store_hints**: L2 store policy: outputs evict_last, conv-state stores per conv_state_store_hint.
- **taps_before_pdl_wait**: conv-state tap loads before the PDL wait.
- **taps_evict_first**: plain register-staging path, tap loads with an L2 evict_first policy.
- **channels_per_thread**: 4 (192 threads) or 8 (96 threads); default by `conv.resolve_config`.
- **token_chain_group**: tokens per independent compute chain (default 2).
- **gate prep**: the conv's extra CTAs that compute log_alpha / beta from the in_proj logits (`gate_prep`).

### Conv row sets in dispatch.py (short names in brackets)

- **`_CONV_EARLY_TAPS`** [SMALL]: taps_before_pdl_wait + static_shape + every codegen option + l2_store_hints.
  **`_CONV_EARLY_TAPS_VEC4`** [SMALL_V4]: that at 4 channels per thread. **`_CONV_EARLY_TAPS_PREFETCH`** [SMALL_LA]:
  that + l2_prefetch_ahead 296.
- **`_CONV_NOHINT_EARLY_TAPS`** [NT]: conv_state_store_hint "none" + taps_before_pdl_wait. **`_CONV_STATIC_CODEGEN`**
  [SD]: static_shape + every codegen option. **`_CONV_NOHINT_EARLY_TAPS_STATIC`** [NTSD]: both.
- **`_CONV_SMEM_STATIC`** [MID]: smem staging, conv_state_store_hint "none", static_shape, l2_prefetch_ahead 0, every
  codegen option, l2_store_hints. **`_CONV_SMEM_STATIC_EARLY_TAPS`** [MIDT]: that + taps_before_pdl_wait.
- **`_CONV_SMEM_NOHINT`** [SN]: smem staging + conv_state_store_hint "none" + l2_store_hints.
  **`_CONV_TAPS_EVICT_FIRST`** [TEF]: static_shape + l2_store_hints + taps_evict_first.

### Other terms

- **SX / SS / SC / SKT / UW / CPAN**: SMEM buffers `sX` (X panel), `sState` (checkpoint), `sHistGram`, `sKt`
  (staged old K), `sUW` (staged old U), `sPanel`.
- **opaque zero**: mailbox word 4 (always 0) added to SMEM descriptor bases so the compiler cannot hoist them.
- **dead rows**: SX rows of tokens >= T, zeroed once per CTA (`_zero_dead_x_rows`).
- **x channel order (householder-major)**: V [3, H, 64] | K [3, H, 128] | Q [H, 128] (`conv_math.v_run` / `k_run` /
  `q_run`).
- **ab**: the in_proj gate logits, b [3, H] then a [H], BF16.
- **gate_params**: FP32 [2, H] = (A_log; dt_bias).
- **silu**: "tanh" (op default, one special-function tanh) or "ex2rcp" (ex2.approx + rcp.approx); a numerics choice, never a
  tuning knob.
- **zero_inactive_out**: store +0 into out rows of dead tokens and padding requests.
