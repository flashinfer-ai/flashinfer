# SM90 pull-style FP8 MegaMoE tuning + performance notes

This document collects the performance work on the `sm90_fp8_fp8_bf16_pull_cutedsl` mega
backend: the measured microbenchmark results, the benchmark methodology
behind those numbers, the knob surface as it exists today, and the open
perf levers.  Refresh instructions are in [SKILL.md](../../../kernels/cutedsl_megamoe/SKILL.md).  The BF16 twin
(`sm90_bf16_bf16_bf16_pull_cutedsl`) has its own section at the end.

Unless noted otherwise, every measurement comes from a single 4x NVIDIA
H200 141GB node (EP=4) taken in one session: the two microbenchmark tables
below and the companion `benchmarks/pull_and_push_comparison.md` are one
2026-09-19 session (current table: group_hint 264 on every bucket up to
8192, tail-split pair tasks, FC2 16-byte stores, fused swap-AB generate_c
store, compact pull buffer, swap-AB N=8 rows; sweep and pull/push
comparison back to back on one 4x H200 node with the SM clock locked at
1830 MHz, like the 2026-09-12 table), while the same-node before/after
paragraphs are the 2026-09-19 (small-bucket group_hint) and 2026-09-18
(tail-split port) sessions — both on a node running its 1980 MHz boost
clock unlocked, which costs the long blockwise 8192 / 32768 points 3-5%
through power-cap dips but leaves the interleaved A/B ratios valid — and
the 2026-09-12 (compact pull buffer) and 2026-09-03 (fold layout)
sessions, each on its own node (never compare
numbers across sessions; node-to-node offsets of ~2% are documented in
"Next levers") — at the
reference geometry: **384 experts, top-6, hidden 7168, intermediate 3072
(post-SwiGLU; gate+up 6144), gate_up_clamp 10.0**, tokens-per-rank swept
8..32768 in powers of two (13 points) — the same geometry and knobs as the
kernel team's `moe_hopper_fp8/run_token_sweep_benchmark.py`.  The launch
config per point is the drop's token-bucket heuristic table
(`moe_hopper_fp8/heuristic_config.py`, geometry derived from the kernel
team's 2026-08-19 four-rank H200 sweep at the same vendored kernel
sources, plus the locally added per-bucket `token_back_mode` column from
the 2026-08-23 epi-vs-reuse sweep, the kernel team's 2026-09-18/19
tail-split / group_hint / token-back retunes, and the 2026-09-22 per_tensor
2048-32768 switch back to reuse_dispatch_warps — see the knob list below).
Raw rows: `benchmark_data/20260919/20260919_064746_mega_sm90_heuristic_both.csv`
(local archive, not committed).

## Microbenchmark results (2026-09-19, heuristic launch configs, max-rank µs)

Two timed series per point — the difference is WHAT each call includes:

- **`compute` — the pure compute path.**  Inputs are staged ONCE, then
  `MegaKernelBackend.compute(output=None)` is timed repeatedly: **fused
  mega kernel (dispatch + FC1 + SwiGLU + FC2 + combine) + standalone
  top-k reduce, zero-copy output** (the result stays in the workspace; no
  staging, no output copy).  This is the number to quote for kernel work
  and to compare against the drop's `mega_us + topk_us`.
- **`e2e` — the full production path.**  `MoEEpLayer.forward` is timed:
  **input validation + bf16→fp8 staging quantization + everything in
  `compute` + output copy** into the caller's tensor.  This is the
  serving-relevant number; it has no drop counterpart.

`e2e` time is therefore always ≥ `compute` time (so
`critical_tflops_e2e` ≤ `critical_tflops_compute`); the gap is the
staging + copy overhead quantified in "e2e overhead" below.  TFLOPS use
the drop's per-rank formula (`routed = tok/rank × topk`,
`flops = 2·routed·hidden·(gateup + downproj)`) over the max-rank
(critical-path) time.

The `token back` / `group hint` / `tail split` columns are the per-bucket
`token_back_mode` / `group_hint` / `tail_split_pairs` the heuristic table
now selects (`epi` = `epi_warps`, `reuse` = `reuse_dispatch_warps`; blank
group hint = one wave of clusters).  All other knobs are at their config
defaults — notably `active_dispatch_warps=1` (see "The knob surface").

**per_tensor** — peak 1084 TFLOPS/rank:

| tok/rank | heuristic config                   | token back | group hint | tail split | compute µs | TFLOPS | e2e µs   | e2e TFLOPS |
|---------:|------------------------------------|:----------:|-----------:|:----------:|-----------:|-------:|---------:|-----------:|
|        8 | swap-AB M256N16 CGA2x1             |    epi     |        264 |            |      759.5 |    8.3 |    874.5 |        7.2 |
|       16 | swap-AB ping-pong M128N16 CGA1x2   |    epi     |        264 |            |     1079.3 |   11.8 |   1226.3 |       10.3 |
|       32 | swap-AB M256N8 CGA2x1              |    epi     |        264 |            |     1356.3 |   18.7 |   1480.7 |       17.1 |
|       64 | swap-AB M128N8 CGA1x2              |    epi     |        264 |            |     1494.9 |   33.9 |   1617.6 |       31.4 |
|      128 | swap-AB ping-pong M128N8 CGA1x2    |    epi     |        264 |            |     1531.0 |   66.3 |   1653.9 |       61.4 |
|      256 | swap-AB M256N32 CGA2x1             |    epi     |        264 |            |     1653.5 |  122.7 |   1754.0 |      115.7 |
|      512 | swap-AB M256N64 CGA1x1             |    epi     |        264 |            |     1685.6 |  240.8 |   1815.0 |      223.6 |
|     1024 | swap-AB ping-pong M128N64 CGA1x2   |    epi     |        264 |    yes     |     1744.2 |  465.4 |   1845.4 |      439.9 |
|     2048 | swap-AB ping-pong M128N128 CGA1x2  |   reuse    |        264 |    yes     |     2114.5 |  764.7 |   2235.1 |      725.5 |
|     4096 | swap-AB ping-pong M128N128 CGA1x2  |   reuse    |        264 |    yes     |     3379.6 |  953.2 |   3586.0 |      903.9 |
|     8192 | swap-AB ping-pong M128N128 CGA1x2  |   reuse    |        264 |    yes     |     6167.0 | 1024.8 |   6770.9 |      974.4 |
|    16384 | swap-AB ping-pong M128N128 CGA1x2  |   reuse    |            |    yes     |    12282.5 | 1073.0 |  12726.1 |     1025.9 |
|    32768 | swap-AB ping-pong M128N128 CGA1x2  |   reuse    |            |    yes     |    23980.6 | 1084.4 |  25147.2 |     1033.7 |

per_tensor 2048-32768 rows: token-back switched to `reuse_dispatch_warps`
and re-measured 2026-09-22 on a 1830 MHz locked 4x H200 node (heuristic
mode, `benchmark_data/20260922/20260922_032656_mega_sm90_heuristic_per_tensor.csv`,
local archive); the rest of the table is the 2026-09-19 session, so those
five rows are cross-session.  The same-node two-round interleaved A/B
(2026-09-22, no other GPU tenants) gave reuse_dispatch_warps over the
previous epi_warps rows +4.5 / +4.1 / +3.9 / +5.0 / +5.1% e2e and
+4.6 / +7.1 / +6.4 / +4.4 / +5.5% compute (2048 / 4096 / 8192 / 16384 /
32768), both rounds agreeing; the 2026-09-19 session had scored the two
placements a tie there.  These reuse rows apply to the tuned shape (384
experts, top-6) only (`TUNED_SHAPE_OVERRIDES`): Qwen3.8 Flash Next (2560
hidden, 512 experts, top-10) ran 30-50% slower with them at 2048 / 8192 on
four and eight H100s (2026-11-28), so other shapes keep `epi_warps`.

**blockwise** — peak 852 TFLOPS/rank:

| tok/rank | heuristic config                   | token back | group hint | tail split | compute µs | TFLOPS | e2e µs   | e2e TFLOPS |
|---------:|------------------------------------|:----------:|-----------:|:----------:|-----------:|-------:|---------:|-----------:|
|        8 | swap-AB M256N16 CGA2x1             |    epi     |        264 |            |      782.9 |    8.1 |    963.7 |        6.6 |
|       16 | swap-AB M256N16 CGA1x1             |    epi     |        264 |            |     1121.5 |   11.3 |   1323.0 |        9.6 |
|       32 | swap-AB ping-pong M128N16 CGA1x2   |    epi     |        264 |    yes     |     1359.2 |   18.7 |   1569.4 |       16.2 |
|       64 | swap-AB M256N32 CGA2x1             |    epi     |        264 |            |     1561.2 |   32.5 |   1769.5 |       28.7 |
|      128 | swap-AB M256N16 CGA2x1             |    epi     |        264 |            |     1575.0 |   64.4 |   1781.3 |       57.0 |
|      256 | swap-AB ping-pong M128N32 CGA1x2   |    epi     |        264 |            |     1694.1 |  119.8 |   1893.6 |      107.2 |
|      512 | non-swap M64N256 CGA1x1            |    epi     |        264 |            |     1729.2 |  234.7 |   1939.2 |      209.3 |
|     1024 | non-swap M64N256 CGA2x2            |    epi     |        264 |            |     2015.6 |  402.7 |   2226.2 |      364.6 |
|     2048 | non-swap M64N256 CGA2x2            |    epi     |        264 |            |     2763.9 |  587.4 |   3008.6 |      539.6 |
|     4096 | non-swap M64N256 CGA1x1            |    epi     |            |            |     5421.1 |  599.0 |   5784.5 |      561.3 |
|     8192 | non-swap M64N256 CGA2x1            |    epi     |        264 |    yes     |     8191.9 |  792.7 |   8839.1 |      734.7 |
|    16384 | non-swap M64N256 CGA1x2            |   reuse    |            |            |    17097.8 |  759.6 |  18637.3 |      696.9 |
|    32768 | non-swap M64N256 CGA2x1            |   reuse    |            |            |    30479.6 |  852.2 |  33407.6 |      777.5 |

The blockwise table predates the 2026-10-27 kernel-repo sync, which moved
the FC2-activation scales to 1x128 and the 32 / 256 / 4096 rows to swap-AB
M256N8 CGA1x1 / swap-AB M256N32 CGA2x1 / non-swap M64N256 CGA2x1 with tail
split (group hint 264 each); the next paragraph has the same-node deltas.

**Before/after on one node (2026-10-27 session, unlocked 1980 MHz node)** —
the kernel repo `main` sync (1x128 blockwise FC2-activation scales, so FC2
promotes once per K tile; the three blockwise rows above) versus the
pre-sync tree, with a merge-only tree (flashinfer `main` merged, no sync)
as a third arm, ABC-CBA interleaved, 2 rounds, the pre-sync benchmark
script for all three, mean of the max-rank time: blockwise geomean
compute **+4.6%**, e2e **+4.4%** (merge-only -> sync: +4.4% / +4.3%);
per_tensor +0.2% / +0.1%, every bucket within ±2.1% (pt32768 +2.1%
compute, noisy; the pt16384 −1.1% compute is already there between the
pre-sync and merge-only trees).
Per bucket (compute / e2e): bw4096 **+27.7% / +26.9%**, all of it from the
new row: in a 2x2 on the same node the old row (cooperative CGA1x1, one-wave
group) runs 1.5% slower on the synced kernel than on the pre-sync one, and
the new row 28.5% faster than the old one on the synced kernel; bw8192 **+8.4% / +6.9%**,
bw256 **+6.8% / +6.2%** (new row replacing ping-pong M128N32), bw2048
+3.9% / +5.2%, bw1024 +3.3% / +3.2%, bw16384 +2.6% / +1.3%, bw32768
+11.3% / +8.7% with ±5% round to round (one GPU of this node idles at
62 °C against ~30 °C and the long points drift), bw32 −0.5% / −0.5% (the
ping-pong M128N16 row is illegal at 1x128; cooperative M256N8 ties it),
the other blockwise buckets within ±0.5% compute.  All 26 points
reference-checked `pass` in all three trees and both rounds.  This node
is much slower than the table's on the long points (bw32768 39-44 ms
against 30.5 ms), so the table stays until a re-sweep on a clock-locked
node.  Raw rows:
`benchmark_data/20261027/P1_*.csv` (local archive, not committed).

**Before/after on one node (2026-09-19 session, unlocked 1980 MHz node)** —
`group_hint` 264 on the 8-256 buckets (kernel team's retune; every bucket
up to 8192 now carries it) versus the 2026-09-18 table, same node, 2
interleaved rounds, e2e median: geomean **+3.70%** (per_tensor +3.89%,
blockwise +3.50%); compute series +3.99%.  Per bucket (e2e): pt16
**+12.9%**, pt64 **+10.4%**, pt128 **+14.1%**, pt256 +4.6%, pt8 +3.6%,
pt32 +3.2%; bw32 **+18.3%**, bw256 **+19.2%**, bw64 +3.7%, bw8 +3.1%,
bw128 +3.0%, bw16 +1.7%; 512 and up unchanged (within ±1.5%, their rows
did not move).  At these token counts each expert has only a few rows,
so a launch is one pass over the active experts' weights: with the
one-wave default group the FC2 tiles of an expert are handed out right
behind its 48 FC1 tiles and the activation TMA producer spends ~25% of
its time in the fc2 fc1_done spin (kernel team's 4-rank IKET trace);
six experts per group removes the spin.  All 26 points reference-checked
`pass` in both trees and both rounds.

**Before/after on one node (2026-09-18 session, unlocked 1980 MHz node)** —
the kernel team's tail-split port (tail-split pair tasks, per-bucket
`group_hint`, FC2 epilogue 16-byte stores, retuned heuristic table) versus
the pre-port tree (main `01045366`, 2026-09-12 table), same node, 2
interleaved rounds, e2e median: geomean **+5.98%** (per_tensor **+8.34%**,
blockwise **+3.68%**); compute series geomean +6.44% (per_tensor +8.92%,
blockwise +4.02%).  Per bucket (e2e): pt1024 **+20.7%**, pt2048 **+28.8%**,
pt4096 **+27.3%**, pt8192 **+18.5%**, pt16384 +6.0%, pt32768 +11.0%, pt512
+3.3%; bw1024 **+20.1%**, bw2048 **+17.5%**, bw8192 +6.9%, bw512 +3.0%,
bw4096 +2.2%, bw32 +1.7%; every other bucket within ±1% (the port is
neutral where the table row did not change).  The per_tensor 1024-32768
gains are the swap-AB ping-pong M128N128 cga(1,2,1) + tail-split rows
replacing the non-swap M64N128 / M64N256 rows; the blockwise 1024 / 2048
gains are `group_hint` 264 with the write-back moved from
reuse_dispatch_warps to epi_warps.  The FlashInfer numbers reproduce the
kernel team's drop-harness A/B within a few points per bucket.  Sweep
pass/fail: all 26 points reference-checked `pass` in both trees and both
rounds; the new rows are additionally pinned bit-exact by the multirank
`tail_split_pairs` cases.

**Before/after on one node (2026-09-12 session, this table's node)** —
`compact_pull_buffer` (default True) versus the 4-slot pull buffer, same
tree, generate_c off, 2 interleaved rounds, e2e median: per_tensor
geomean **+1.35%** (pt16384 +5.4, pt4096 +3.4, pt512 +2.4, pt2048 +2.3;
the N256 cooperative and N128 ping-pong configs gain one AB stage),
blockwise **−0.25%** (no bucket beyond −1.2%; the blockwise N256 config
keeps 4 stages — see the knob entry); geomean e2e +0.55%, compute +0.79%.
The 16-byte generate_c stores do not touch the generate_c=off path
(off-vs-off within noise, −0.2%).  Against the 2026-09-10 table (a
different node) the peaks moved 903 → 971 (per_tensor) and 828 → 848
(blockwise) TFLOPS/rank; per the rule below, only the same-node
before/after numbers are attributable to the code.

**Swap-AB N=8 rows (2026-09-10 session, the node of the previous table)**: old table vs
new table, interleaved 2 rounds, e2e median — pt64 **+14.1%**, pt128
+4.7%; pt32 moved from non-swap M64N256 to cooperative swap M256N8 CGA2x1:
+5.7% / +6.4% e2e (compute +7.4% / +7.1%) against the non-swap row, the
ping-pong swap M128N8 twin only ties it.  pt16 (+1.8%) and bw64 (+1.7..
+2.9%) also measured positive at N=8 but were judged too small to move
the table; every other bucket within ±1%.  Details and the rejected
buckets in "Next levers" item 4.

**Before/after on one node (2026-09-03 session, table without the N=8
rows)** — the fold default: `fold_producer_warps` + the re-calibrated
table — blockwise non-swap 512-32768 cooperative M64N256, per_tensor 8
cooperative, per_tensor 64 basic; versus the pre-fold default — producer
warpgroup + FC1 store offload + the 2026-08-19 table — re-run on the same
node the same hour, compute TFLOPS: per_tensor geomean **+0.76%** (pt8
+5.4, pt64 +2.7, pt512 +2.7; worst pt16384 −1.5), blockwise geomean
**+12.20%** (bw512 +12.7, bw1024 +13.2, bw2048 +22.3, bw4096 +16.7,
bw8192 +29.8, bw16384 +27.4, bw32768 +44.5; the swap buckets 8-256 are
within ±3%).

Do not compare these absolute numbers with earlier revisions of this table:
nodes with identical clocks and software differ by ~2% for identical
configs.  Concretely, the previous revision (2026-08-30, a different node)
listed per_tensor peak 936 / blockwise 594; re-running that exact pre-fold
config on this node gives geomean −2.04% (per_tensor) / −1.95% (blockwise)
purely from the node, on top of which the new default adds +0.76% /
+12.20%.  The apparent per_tensor decline between revisions is therefore
the node, not the code.  Every decision in this document was made on
interleaved same-node A/Bs, never on cross-session sweeps.

### e2e overhead (the production path)

`e2e` minus `compute` is ~120 µs (per_tensor) / ~210 µs (blockwise, whose
staging quant also emits the per-128 activation scales) at small token
counts, growing to ~2.9 ms at 32768 — dominated by the torch-composed staging quant plus
the output copy.  The SM100 tree eliminated the analogous cost with a
fused single-launch quant+repack kernel (`FLASHINFER_MEGA_FUSED_STAGE`);
the SM90 tree has no counterpart yet — this is the top e2e lever (see
"Next levers").

## The knob surface

Geometry and behavior knobs are explicit
`Sm90_Fp8_Fp8_Bf16_PullCutedsl_MegaMoeConfig` fields, resolved once per
session at workspace allocation.  On top of the explicit fields the tree
now carries the SM100-style tuning stack (`flashinfer/moe_ep/shims/sm90/cutedsl_megamoe/tuner.py`,
`flashinfer/moe_ep/shims/sm90/cutedsl_megamoe/autotune.py`, `flashinfer/moe_ep/shims/sm90/cutedsl_megamoe/knob_cache.py`): the config's `knobs=` field
accepts a knob dict, `"auto"` (collective online autotune on first
compute, winner persisted to the knob cache), or `None` (cache lookup,
then the heuristic table; a cached entry the current kernel rejects —
e.g. a blockwise M128 / ping-pong winner recorded before the 1x128
FC2-activation scales — is skipped with a warning).  The autotune candidate set is the heuristic
winner plus every geometry that wins some bucket of the table (19 today
— tile / cluster / ping-pong together with the row's `group_hint` and
`tail_split_pairs`, derived programmatically) crossed with both validated
token-back modes — 38 candidates per_tensor (blockwise: only the N256 / M256
non-ping-pong geometries are legal with 1x128 h scales, see below).  From 1024 tokens per rank (one active
dispatch warp, no `dedup_dispatch`), every `epi_warps` candidate also gets
three dispatch-pull variants (rotation alone; three rows in flight in the
4-slot buffer, without and with rotation; see `dispatch_pull_batch` below),
ping-pong candidates the rotation only (batching never measured faster on
them).  Blockwise also gets the swap-AB M256 N72/N80 cga(1,1,1)
`epi_warps` tiles.

Online autotuning controls `compact_pull_buffer` through each tactic instead
of preserving the caller's bool. Applying any knob dict, including `{}`,
resets omitted pull fields to the compact, serial, unrotated defaults;
`apply_knobs(None)` leaves the current config unchanged. Explicit pull
overrides are described in the field entries below.

- `fp8_scale_mode` — `"per_tensor"` (per-expert weight scalar + static
  activation calibration scalars, identical on all EP ranks by contract) or
  `"blockwise"` (DeepGEMM-style 128-block fp32 scales; requires
  hidden/intermediate %128).  Blockwise quantizes the FC1 output (FC2's A
  operand) with one fp32 scale per token row and 128 channels
  (`Fp8Fc2ActivationScaleK`, 64 before the 2026-10-26 sync), so FC2
  promotes once per K tile like FC1 instead of twice.  The FC1 epilogue
  forms that block from the channels of one task tile (the two epilogue
  warpgroups exchange their per-row amax through SMEM and named barrier
  4), hence blockwise needs N=256 non-swap / M=256 swap-AB tiles and has
  no ping-pong geometry; the config, `tuner.is_valid` and the kernels
  reject the rest.  The Hopper MXFP4 / NVFP4 x FP8 backends
  (`mxfp4_hybrid`) and the INT4 x FP8 backend share these code paths.
  Their `fc2_act_scale_k` (unset) defaults per shape: 128 (the 1x128 block,
  same tile rules) for 384 experts / top-6, 64 otherwise; the 1x64 block
  also admits M=128 and ping-pong tactics (see "1x128 hybrid h scales" in
  the Humming MXFP4 section).
- `swap_ab` + `pingpong` + `mma_tiler_mnk` + `cluster_shape_mnk` — layout,
  scheduling, tile, and CGA shape.  Leave ALL four `None` to use the drop's
  token-bucket heuristic table (`moe_hopper_fp8/heuristic_config.py`, keyed
  on `fp8_scale_mode` and max tokens/rank, derived from the 2026-08-19
  four-rank H200 DSV4 sweep; re-calibrated on 2026-09-02 under the folded
  warp layout: blockwise non-swap 512-32768 -> cooperative M64N256,
  per_tensor 8 -> cooperative swap M256N16, per_tensor 64 -> basic swap
  M128N64, see `fold_producer_warps` below; 2026-09-10: swap-AB N=8 for
  per_tensor 32/64/128, see "Next levers" item 4; 2026-09-18: per_tensor
  1024-32768 -> swap-AB ping-pong M128N128 cga(1,2,1) with tail-split
  pair tasks, see `tail_split_pairs` / `group_hint` below);
  setting any one switches to
  manual mode with
  drop-driver defaults for the rest (non-swap (64, 128, 128) — (64, 256,
  128) under blockwise — swap-AB (256, 32, 128), (128, 32, 128) with
  ping-pong; cluster (1, 1, 1)).
  Kernel-legal geometry: non-swap M∈{64}, N∈{128,256}; swap-AB M∈{128,256},
  N∈{8,16,32,64,128}, blockwise also N∈{72,80} with M=256 (see below)
  (N=8 = wgmma m64n8k32, admitted 2026-09-10 and used by
  the per_tensor 32/64/128 rows; bit-exact for per_tensor
  ping-pong / cooperative and blockwise cooperative
  since 2026-09-10 — the blockwise token-scale box (n×4 fp32 = n·16 B) used
  to ride B's cluster-M multicast, whose per-CTA sub-box is n/cluster_m·16 B
  = 64 B at n=8, below TMA's 128 B smem-destination alignment; the kernel now
  loads that box non-multicast whenever the sub-box is not a 128 B multiple,
  n≥16 configs are untouched); K=128; CGA (m,n)∈{(1,1),(2,1),(1,2),(2,2)},
  k=1.  For reference, DeepGEMM's SM100 mega kernel cannot go below a
  16-token block at all: it always swaps A/B onto a 2-CTA UMMA_M=256, whose
  N must be a multiple of 16 (`BLOCK_M % 16 == 0` static_assert); its
  `kMinCandidateBlockM = 8` only sizes pool padding.
  Ping-pong needs one physical warpgroup per task tile: N=128 non-swap,
  M=128 swap-AB (per_tensor only, see `fp8_scale_mode`).
- `load_balance_mode` — `"static"` (default; also the benchmarks' and the
  kernel repo runner's default) or `"atomic_counter"`.  The two modes can
  rank tile geometries differently, so tune in `static`.
- `token_back_mode` — `epi_warps`, `reuse_dispatch_warps`, or
  `standalone_warps` (four dedicated token-back warps).  Left unset it
  follows the per-token-bucket heuristic table (2026-08-23 four-rank H200
  sweep: epi_warps small/mid buckets, reuse_dispatch_warps at the
  GEMM-bound tail; the 2026-09-18 retune moved every per_tensor bucket
  and blockwise 1024-8192 back to epi_warps — with `group_hint` 264 the
  epilogue-warp write-back wins or ties there — leaving reuse_dispatch_warps
  only on blockwise >= 16384; the 2026-09-22 two-round A/B on a 1830 MHz
  locked node then put per_tensor 2048-32768 back on reuse_dispatch_warps,
  +4-5% e2e over epi_warps on those five rows) and is a tuner candidate axis.  All six token_back x reduce combinations are
  kernel-supported; `epi_warps` / `reuse_dispatch_warps` /
  `standalone_warps` are all bit-validated by the `mega_sm90` multirank
  oracles.  `token_back_by_dispatch` remains as a legacy bool alias
  (True -> `reuse_dispatch_warps`).
- `in_kernel_fc2_reduce` — REDG atomic-add combine (bf16 unordered sum,
  nondeterministic; validated in `mega_sm90` with the roundoff-envelope
  band, not measured in the sweep above).
- `active_dispatch_warps` — how many of the 4 dispatch warps do token-comm
  work AT ALL (prep + barrier + pull + reuse token-back; 1/2/4, default 1).
  The physical layout stays at 4 (setmaxnreg is warpgroup-granular); warps
  beyond the count skip the whole dispatch body and only rejoin at
  kernel_tail.  With the default count of 1 those three idle slots host
  the TMA-A / TMA-B / scheduler roles (`fold_producer_warps`, below).
- `generate_c` (default False; training forward) — the FC1 epilogue also
  writes the raw pre-SwiGLU gate+up accumulator (pre-clamp, pre-routing-
  weight, dequantized) as BF16 to an expert-major pool tensor
  `fc1_c[pool_row, 2·intermediate]` in the kernel's gate/up-interleaved
  column order, each local expert's segment padded to 128 rows (pad rows
  stay zero; row order inside a segment is the dispatch arrival order) —
  the same contract as the Blackwell MXFP8 kernel's `generate_c`.  Read it
  back from `symm_buffer.fc1_c` after the launch; segment offsets are
  `sum(round_up(count[i], 128), i < e)` over the per-expert routed-token
  counts. Blockwise swap-AB N72/N80 requires `generate_c=False`; config
  validation rejects the combination because its 128-row expert padding
  does not align the activation-SF TMA bases to N72/N80.
  Store path (both layouts): the values go straight from the
  wgmma fragments to GMEM as 16-byte stores after a lane transpose —
  non-swap: a quad holds 64 consecutive raw columns of one row for each
  pair of gate/up groups, two `shfl.bfly` levels across `lane_mod` give
  every lane one 16-byte chunk (one `st.global.v4` per (row, pair), a quad
  writes a 64-byte-aligned 64-byte run); swap-AB: the eight lane groups
  hold one 16-byte chunk per (token, m_sub, gate/up), two 32-bit butterfly
  levels on lane-group bits 2/1 plus a `prmt` half-word exchange on bit 0
  leave each lane group one chunk (1 STG.128 per token group instead of 8
  STG.16).  On swap-AB the store is fused into the SwiGLU pass (one token
  group at a time, packing the already scaled gate/up registers with
  `cvt.rn.bf16x2` before the lane transpose): a separate raw-C pass kept
  all 128 accumulator registers live and made the M128N128 ping-pong
  kernel spill 868 B, which turned a 3 µs pass into a 25 µs SwiGLU
  epilogue (17-22% generate_c overhead at 2048-32768 tokens in the drop
  harness); fused, spills are zero and the drop's overhead is 0.7-2.4%, with
  the generate_c=off kernels PTX-identical.  The GMEM pointer carries an explicit 16-byte alignment
  assumption (`make_ptr(..., assumed_align=16)`): a plain `autovec_copy`
  into the BF16 view has no alignment fact and degrades to 16-bit stores
  — the first version's "bf16x2" pair stores compiled to `STG.E.U16`,
  which was the whole generate_c overhead.  The row/column predicate is
  exact (`intermediate_gateup % 64 == 0`).  No SMEM staging: a TMA-staged
  variant (two (64x64) BF16 stages per epilogue warpgroup) was measured
  and rejected — the 16 KB per warpgroup comes out of the AB pipeline
  budget and drops the N256 configs from 4 to 3 stages (−10..−38% on
  those buckets) while gaining only +2..+3% where it fits.
  Cost when on (FlashInfer bench, 4x H200, 2 interleaved generate_c rounds
  against one generate_c=off run, e2e median, 2026-09-18 node at 1980 MHz):
  geomean +1.1% (per_tensor) / +0.5% (blockwise); the swap-AB M128N128
  tail-split rows pay pt2048 +2.5, pt4096 +2.8, pt8192 +1.0, pt16384 +3.1,
  pt32768 +2.4% — before the fused store they paid +14.9 / +14.5 / +16.3 /
  +5.9 / +14.2% on the same node (per_tensor geomean +5.1%), and with the
  16-bit stores the non-swap rows of the older table paid −8..−16%.  Off
  costs nothing: the store path is compiled out (same-node off-vs-off
  between the fused and the separate-pass build within ±1.6% per bucket,
  one round).  Test
  `test_..._generate_c` (both layouts x both scale modes vs the multi-rank
  torch reference's `return_fc1_gateup`).
- `deterministic` (default False) — launch-order-independent dispatch
  slots: a route's pool slot is the rank of its `(token, topk)` among this
  rank's routes to the expert (per-warp SMEM histograms ranked with
  `match.any` + `popc`, cross-CTA bases from a per-CTA routing histogram
  `cta_expert_hist` scanned between two software grid syncs) instead of
  arrival-order atomics, so the expert-major pool row order — and
  `fc1_c` under `generate_c` — is identical on every launch.  The output
  is reproducible without it (each pool row's GEMMs do not depend on its
  position) as long as the separate TopkReduce sums topk in fixed order;
  `in_kernel_fc2_reduce` adds in arrival order and is rejected, and so are
  the internode GIN path (its dispatch reserves slots per rail source) and
  `dedup_dispatch` / `grouped_token_back` (their slots come from the
  atomic path).
  Test `test_..._multirank_deterministic` (relaunches compared bit for bit,
  both layouts and scale modes); bench `--deterministic`.
- `compact_pull_buffer` (default True) — size the dispatch pull buffer by
  the *active* dispatch warps (`active_dispatch_warps` x
  `max(hidden_bytes, tb_chunk_bytes)` = 7 KiB at hidden=7168) instead of
  one `hidden_bytes` slot per physical dispatch warp (28 KiB): the idle
  warps never enter the dispatch body and the reuse token-back walkers
  are exactly the active warps, so the three idle slots were dead SMEM.
  Token-comm misc SMEM 31264 -> 9760 B per CTA and the difference goes to
  AB pipeline stages: per_tensor N256 coop 4 -> 5, N128 ping-pong 7 -> 8,
  swap-AB tiles +1; blockwise N256 coop stays at 4 (its 1 KiB/stage of
  block scales plus the 16 KiB output ring leave it ~3.6 KiB short of a
  fifth stage — shaving that, e.g. one fewer fc2 store slot, is the
  follow-up).  Measured (same bench, generate_c off, 2 interleaved
  rounds): per_tensor e2e +1.35% (pt16384 +5.4, pt4096 +3.4, pt512 +2.4,
  pt2048 +2.3), blockwise −0.25% (no bucket beyond −1.2%); geomean e2e
  +0.55%, compute +0.79%.  Output-invariant; `False` restores the 4-slot
  buffer for A/B (`--no-compact-pull-buffer` on the bench).
- `dispatch_pull_batch` (default 1) / `dispatch_pull_rotate` (default
  False) — rows in flight per active dispatch warp, and the per-pass
  rotation of the warp -> row assignment (pass k takes row
  `k*G + (g + k) % G` of the G global dispatch warps).  Output-invariant
  tactic fields, shared with packed FP4 (see SKILL.md).  A batch above 1
  keeps its rows in the idle slots of the 4-slot buffer, so it needs
  `compact_pull_buffer=False`, `epi_warps` token-back, no `dedup_dispatch`
  or `grouped_token_back`, and batch x `active_dispatch_warps` <= 4;
  rotation needs `epi_warps` token-back.  Left unset they follow the tactic
  (the heuristic table keeps the serial, unrotated pull); an explicit value
  wins with `knobs=None` or a knob dict, and an explicit batch above 1 takes
  the 4-slot buffer. Explicit pull values and tactic overrides are validated
  together using the final `active_dispatch_warps`. The backend rejects
  explicit pull values with `knobs="auto"`, including batch 1 and rotation
  False. Measured
  on H200 (1830 MHz, in-process A/B against the serial compact pull,
  2026-11): H2560/I640/E512/top-10/EP2 per_tensor M64N256 cga(1,1,1) —
  batch 3 + rotation 0.914 / 0.867 / 0.842 / 0.830 at 2048 / 4096 / 8192 /
  16384 tokens per rank (0.964 at 1024), rotation alone 0.92-0.97;
  blockwise M64N256 cga(2,2,1) — batch 3 without rotation 0.877 / 0.858 /
  0.822 / 0.808 (1.003 at 1024); swap-AB ping-pong M128N128 — within
  +-2% up to 8192, 0.95 at 16384.  On H7168/I3072/E384/top-6/EP4 the
  4-slot buffer costs 21 KiB of AB-stage SMEM and the GEMM dominates:
  rotation 0.99-1.01, batches 0.5-6.6% slower.  Hence autotune
  candidates, not defaults.
- Blockwise swap-AB N72/N80 (M=256, 2026-11) — one task holds an expert's
  65-80 rows, where N64 needs a second, nearly empty tile and blockwise N128
  spills (728-byte stack; N72 has none, N80 24 bytes, N64 about 100
  bytes).  The shim pads the activation-SF pool to a multiple of N (the SF
  TMA addresses a tile as `(expert SF base + tile * N) // N`; every
  power-of-two tile keeps 128). These tiles require `generate_c=False`;
  config validation rejects `generate_c=True` before kernel construction.
  Outputs are byte-identical to N64.
  Measured on H200 (H2560/I640/E512/top-10/EP2, blockwise, batch 3, against
  the best non-swap M64N256 with the same pull): N72 0.978 / 0.910 at 1664 /
  1792 tokens per rank (65 / 70 rows per expert), N80 + rotation 0.970 at
  2048 (80 rows); outside 65-80 rows, and on H7168/E384/EP4, the non-swap
  tiles stay ahead or tie.  Autotune candidates only.
- `fold_producer_warps` (default True; requires `active_dispatch_warps == 1`)
  — folds the TMA-A / TMA-B / scheduler warps into the three idle
  dispatch-warpgroup slots and drops the separate producer warpgroup
  (including the epi_aux store-server warp): `[epi][disp0 tma_a tma_b
  sched][tb?]`, 128 fewer threads per CTA and the 2-WG (N256 / swap M256)
  register budget falls from the 65536 cap to 60160.  `dispatch_warp_id`
  stays a 4-tuple with the repurposed warps idling through the dispatch
  hook, so every TokenComm count (num_dispatch_warps, the 128-thread
  nvlink barrier, the kernel-tail range) is unchanged; only the register
  budget and `num_other_warps` shrink.  No epi_aux warp means no FC1 store
  server, so `fc1_early_done_publish` is forced on (swap-AB early-pub,
  once actually active, matches the offload's swap gain).  The freed
  budget is fed back to the epilogue by `fit_epi_registers()` (216→232
  on 2-WG kernels; N128 is already at the 256 ceiling) — measured neutral
  by itself (±0.7%), so registers are NOT the lever; the layout is.
  Measured 4x H200 1830 MHz, interleaved 2x2: vs the old layout with
  early-pub geomean +2.05% (bw1024/2048 +7.3%, nothing negative); vs the
  previous default (old layout + store offload) geomean +1.13% (swap
  non-pp pt512 +3.0, bw1024/2048 +3.4..+4.0; only the GEMM-bound tail
  pt16384 −1.3 / bw4096 −0.8).
  The big consequence is scheduling.  Terminology: **basic** = one
  epilogue WG owns a task tile (non-swap N128 / swap M128, no ping-pong);
  **ping-pong** = two WGs alternate basic-size tiles; **cooperative** = two
  WGs split one doubled tile (N256 / M256).  A bucket's ping-pong twin is
  therefore the HALVED tile + pingpong, and its cooperative twin the
  DOUBLED tile − pingpong; every bucket was re-measured against both twins
  with its own cluster shape / accum / token-back preserved (2x2,
  interleaved, per-run outliers inspected; every bucket has all three
  modes measured).  per_tensor: cooperative buckets hold against both
  twins (basic −3..−14, ping-pong −2..−16) and ping-pong buckets hold
  against their cooperative twin (−4..−16) and, with two exceptions,
  their basic twin — pt8 → cooperative swap M256N16 (+3.9%) and pt64 →
  basic swap M128N64 (+3.9%) won consistently across three interleaved
  runs on two nodes and moved.  blockwise swap buckets likewise hold (coop
  8/16/64/128 vs basic −4..−7 / vs pp −8..−19; pp 32/256 vs basic −1..−3 /
  vs coop −6..−7).
  blockwise non-swap 512-32768 flip: cooperative M64N256 beats the basic
  M64N128 (and its ping-pong twin, which gains only bw2048+ +4..+10 and
  loses at 512) by bw512 +11.7, bw1024 +8.7, bw2048 +14.4, bw4096 +13.1,
  bw8192 +17.9, bw16384 +16.2, bw32768 +29.4 (geomean +15.8%), bit-exact
  (`test_..._blockwise_coop_n256`, cga 1x1 and 2x2) — the table now
  selects it; directly re-measured twins on a third node: cooperative
  ahead of basic by 8..30% and of ping-pong by 9..23% at every one of
  those buckets.  Attribution: the epilogue register refit is not the lever
  (coop at 232 vs 216 regs: −0.4%); the layout is — under the old
  producer-warpgroup layout the same cooperative tile runs 13.6% BEHIND
  basic and the same ping-pong 24% behind, and the fold makes both 2-WG
  modes ~43% faster on blockwise non-swap.  Why the old layout penalises
  2-WG blockwise so heavily is an open question (see Next levers).
  Standalone token-back was re-measured under the fold too and loses on
  every bucket (pt −1..−7%, bw −2..−9%).  Validated bit-exact by
  `test_..._fold_producer_warps` (1-WG / 2-WG / swap) plus the full
  multirank suite under the new default.
- `fc1_store_offload` (default True, but inactive under the default folded
  layout — it needs the epi_aux warp, i.e. `fold_producer_warps=False` or
  `active_dispatch_warps != 1`) — the empty warp runs an FC1 store
  server: the epilogue only R2S-stages FC1 output and hands
  (slot, dest, done-flag) over a per-WG smem mailbox FIFO; the server
  issues the TMA store, waits full completion, and release-publishes
  fc1_done immediately — hoisting the publication ahead of the epilogue's
  consume_next stall and boundary barrier (that hoist, not the store work
  itself, is the win: at small tiles the sched-descriptor wait otherwise
  defers every fc1_done by ~a tile).  Self-gating to non-ping-pong
  kernels (ping-pong's retire section already publishes before
  consume_next, and coop+offload measured 8-30% behind ping-pong);
  covers BOTH non-swap and swap-AB non-pp.  For swap-AB the offload is
  strictly better than in-epilogue early publication because it keeps the
  baseline's store/consume_next overlap (the server drains while the
  epilogue sits in consume) AND hoists the publish — early publication has
  to move the drain before consume and loses that overlap, netting ~0.
  A dynamic register fit sizes the store server to the CTA's remaining
  64K budget (reclaims the 2-WG epilogue's 216→200 headroom; 224 regs at
  1 WG, 152 at 2 WG) and falls back to `fc1_early_done_publish` when even
  a lean 88-reg server does not fit.  The 2-WG (N256 / swap M256) path
  runs a dual-FIFO server (one slot per epilogue WG) with the fc2 spin
  threshold scaled x2 (each WG-half publishes +1).  Measured (4x H200,
  1830 MHz, per-bucket vs no-offload): non-swap bw512 +21~23%,
  bw1024-4096 +6~8%; swap-AB pt256 +15%, pt512 +13%, bw128 +10% (the
  heuristic's swap non-pp buckets).  Correctness: multirank swap_ab and
  torch-oracle tests pass bit-exact with the offload active.
- `fc1_early_done_publish` (default False) — lighter variant: the epilogue
  itself publishes fc1_done right after its store drains, before
  consume_next.  Implemented for every layout (non-swap 1/2-WG, non-swap
  pp, swap-AB non-pp with a pre-consume drain; the fc2 spin threshold
  scales x2 for 2-WG non-pp tasks).  Recovers most of the offload's
  mid-token win on N128 (bw512 +21%) but measured net-neutral-to-negative
  everywhere else: big tiles pay the fence+red on the epi stream
  (bw8192-16384 −1~2%), swap-AB non-pp loses the store/consume_next
  overlap its baseline drain placement had, and non-swap pp's retire
  section already publishes early.  Superseded by the offload wherever
  that is active and auto-enabled as its register-fit fallback; kept as a
  tuner axis.
  Output-invariant: sustained pull bandwidth ~= warps x SMs x hidden_bytes
  / read-RTT, and on H200 two warps per SM is ~2x the bandwidth-delay
  product — enough headroom while keeping the NVLink read queue shallow
  (a 2026-08-29 clock-locked sweep measured 1/2 warps ahead of 4 by 1-3%
  in the dispatch-sensitive 256..8192 buckets, flat elsewhere).
- `group_hint` (default None = one wave of clusters, `max_active_clusters`
  from the DSL's occupancy query) — scheduler group size in FC1 cluster
  tiles.  Several experts per group keep the FC2 tiles of one expert from
  spinning on `fc1_done` right behind that expert's own FC1 tiles, which
  only matters while experts are small (few tiles each).  Left unset it
  follows the heuristic table's per-bucket value (264 on every bucket up
  to 8192 except blockwise 4096: 2026-09-18 for 512-8192, where the kernel
  team's same-node 4x H200 A/B measured −3..−16% and it lets epi_warps
  overtake reuse_dispatch_warps at blockwise 1024 / 2048; 2026-09-19 for
  8-256, where the one-wave group made the activation TMA producer spend
  ~25% of its time in the fc2 fc1_done spin — FlashInfer same-node A/B
  pt16/64/128 +10..+14%, bw32/256 +18..+19%, the rest +2..+5%).  An explicit value wins over
  the table; a knob-cache / `knobs=` entry that moves the geometry drops
  the table's value (it was tuned with that geometry).  Output-invariant
  tuner axis.
- `tail_split_pairs` (default None = the heuristic table's per-bucket
  value; legal only with a 2-CTA token cluster and a 1-CTA weight cluster,
  i.e. swap-AB cga (1, 2, 1) or non-swap cga (2, 1, 1)) — an expert whose
  token count is an odd number of CTA tiles ends in a cluster block whose
  second CTA has no tokens.  The scheduler turns that tail block into
  *pair tasks*: both CTAs compute the single valid token tile against
  adjacent weight tiles, so the expert contributes `ceil(W/2)` tail tasks
  instead of `W` and neither CTA idles; the weight operand of a pair task
  is loaded through a second, non-multicast TMA atom picked per work tile
  by the weight producer warp (blockwise weight scales already follow the
  CTA's decoded weight tile).  The dispatch-driven token-back walkers
  expect `token_cluster * ceil(W/2)` fc2_done publishes for a split tail
  (`fc2_publishes_per_split_tail_tile`; the CTA tile size detects the odd
  count).  The 2026-09-18 retune made this the default for per_tensor
  1024-32768 (swap-AB ping-pong M128N128 cga(1,2,1) replaces the non-swap
  M64N128 / M64N256 rows: the kernel team's same-node A/B measured −25 /
  −24 / −19 / −9 / −13% at 2048 / 4096 / 8192 / 16384 / 32768, −15% at 1024
  with group_hint) and for blockwise 32 (−3%) / 8192 (−8%).  `FP8_TAIL_SPLIT=1`
  turns it on for every selected config whose geometry qualifies (drop
  harness and shim alike, through `heuristic_config`).  Bit-exact with the
  plain schedule (`test_..._tail_split_pairs`: both layouts x both
  token-back placements at an odd CTA-tile count, plus the drop's
  `test_tail_split_sched.py` scheduler contract).  generate_c runs the same
  rows: the swap-AB raw fc1_c store is fused into the SwiGLU pass (per
  token group, from the already scaled gate/up registers), so the M128N128
  ping-pong kernel no longer spills with it on — the drop's 4-rank
  generate_c overhead fell from 17-22% to 0.7-2.4% at 2048-32768 and the
  earlier per_tensor 16384 training override was dropped again.
- `dedup_dispatch`, `grouped_token_back`, `combine_format` — top-k dedup
  on dispatch / combine and the quantized combine wire; see
  `dedup_topk_design.md`.
- `fp8_accum_mode`, `kind` (e4m3/e5m2), clamps.

## Sweep methodology + environment (reproduce recipe)

**Hardware / software.**  One H200 node, 4x NVIDIA H200 141GB (sm_90,
cc 9.0) over NVLink, SM clock locked at 1830 MHz on all four GPUs
(`nvidia-smi --query-gpu=clocks.sm,clocks.max.sm` reports 1830 / 1980 MHz;
every sweep script records it to `clocks.txt` before timing, and no
row in this document was taken unlocked).  Python 3.12, torch `2.12.0+cu130`,
`nvshmem4py-cu13`, **`nvidia-cutlass-dsl 4.6.0`** — the measurement
environment, pinned separately from the repository's supported range
(`requirements.txt` >= 4.6.2a0, `pyproject.toml` cu13 extra >= 4.7.0a0);
the drop pins `4.5.0dev0`, and 4.6.0 compiles and runs this SM90 tree.  Whether the SM100
tree's ">=4.6.1 perf floor" finding applies to the SM90 kernels is
UNTESTED — worth one A/B run.

**Harness.**  `benchmarks/moe_ep/backends/mega/kernel/sm90/bench_moe_ep_sm90_mega.py`, one torchrun process
per GPU:

```bash
torchrun --nproc_per_node=4 benchmarks/moe_ep/backends/mega/kernel/sm90/bench_moe_ep_sm90_mega.py
```

Defaults: heuristic launch configs, tokens 8..32768 (13 points) ×
{per_tensor, blockwise} = 26 rows, drop-recipe fp8 payloads, 5s cooldown
before each timed series, results archived to
`benchmark_data/<date>/<date>_<time>_mega_sm90_<order>_<scale>.csv`
(directories auto-created; the CSV carries the resolved heuristic config
columns).  Axes: `--tokens`, `--scale-mode`,
`--swap-ab`/`--no-swap-ab`/`--both-orders` (fixed layouts instead of the
heuristic), `--mma-tiler M,N`, `--kind`, `--token-back`,
`--load-balance-mode`, `--no-sparse-data`, `--cooldown-s`, `--output-csv`.

**Problem.**  The drop's block-permutation balanced routing over all 384
experts; fp8 payloads per the drop perf recipe (`--no-sparse-data`
switches to dense quantized-randn model data).
per_tensor activation scales are static config scalars identical on every
rank.  Env parity with the drop harness: `NCCL_NVLS_ENABLE=0`,
`NVSHMEM_DISABLE_NVLS=1`.

**Timed regions** (both barrier+sync-fenced per iteration, per-rank CUDA
events, warmup 3 + 20 timed iters, matching the drop's counts):

- `compute` — pre-staged inputs, repeated `compute(output=None)`
  (zero-copy view).  Closest to the drop's `mega_us + topk_us`.
- `e2e` — full `layer.forward` (validation + staging quant + kernel +
  output copy).  The serving-relevant number; no drop counterpart.

Reported per point: min/max/mean/median across ranks of the per-rank
means; `critical_tflops_*` uses the max-rank time.

**Comparison rule** (inherited from the SM100 lessons): match the problem
shape, the data recipe, the routing, AND the timed region before comparing
— note in particular that FI `compute` includes the standalone TopkReduce
tail and the host-launch gap inside its CUDA-event window, while the
drop's `*_mega_us` columns are profiler-extracted kernel time only.

## Internode NCCL GIN, two nodes x eight H100 (EP16, 2026-10-29)

Two DGX H100 nodes (NDR 400 Gb/s, one rail NIC per GPU; driver 535
with the CUDA 13.4 forward-compat user-mode driver), EP=16 with eight
ranks per node, the P03 geometry above, FP8 blockwise,
`benchmarks/bench_moe_ep_sm90_mega_internode.py`, max-rank median µs of
20 timed iterations, one allocation.  Baselines are DeepEP V2 / NCCL-EP LL
/ NCCL-EP HT dispatch and combine around an FP8-input grouped GEMM — the
TRT-LLM block-scale runner (`cutlass`) or this tree's standalone FC12
kernels (`fc12`, same heuristic table, re-measured with the EP16 rows at
256-4096) — with their handoff stage included.

| tokens/rank | mega before | mega now | DeepEP cutlass / fc12 | LL cutlass / fc12 | HT cutlass / fc12 | now / best |
|---|---|---|---|---|---|---|
| 8    | 698  | 664  | 830 / 834   | 777 / 793   | 942 / 1049  | 0.85 |
| 64   | 776  | 741  | 993 / 884   | 878 / 829   | 1135 / 1147 | 0.89 |
| 256  | 1623 | 845  | 1164 / 1079 | 1094 / 1083 | 1264 / 1285 | 0.78 |
| 1024 | 2116 | 1903 | 2273 / 2138 | 2735 / 2605 | 2602 / 2458 | 0.89 |
| 4096 | 5925 | 5518 | 7229 / 6814 | 9667 / 9299 | 7932 / 7505 | 0.81 |

(mega before / now: two interleaved rounds each; the 8 / 64 fc12 baselines
use rows the EP16 change does not touch.)

* **EP16 rows** (`heuristic_config.EP16_OVERRIDES`).  Sixteen ranks ran on
  the four-rank table, but an expert sees four times the rows of the same
  four-rank bucket.  At 256 tokens (64 rows per expert) the swap-AB M256N32
  row splits every expert into two to three token tiles and reads its
  weights once per tile: GEMM phase ~1350 µs against 614 µs of CUTLASS
  compute.  Two interleaved sweeps per bucket: bw256 non-swap M64N256
  CGA2x2 859 µs (the four-rank 1024 row, which holds the same 64 rows per
  expert), CGA2x1 871-891 (tail split 866, one-wave group 885), CGA1x1
  1113, against the swap row's 1569-1605; bw128 the same M64N256 CGA2x2
  782 / 791 against swap M256N16 1487 / 1513 (M256N32 994-997); bw512 /
  1024 / 2048 / 4096 the EP8 row (CGA2x1 + tail split + one-wave group)
  1166-1188 / 1909 / 3178-3189 / 5543-5680 against the four-rank rows'
  1655-1664 (CGA1x1) / 2028-2125 (CGA2x2) / 3425-3440 (CGA2x2) /
  5800-5864 (group_hint 264), i.e. -29 / -6 / -7 / -3..-4%.  bw8 (M256N8
  680-690 vs N16 684-697) and bw64 (non-swap 762 vs swap 744) stay on the
  four-rank rows.
* **Node reduce in the epilogue branch.**  The rail-peer node reduce ran in
  `kernel_tail`, which every warp executes after the role branches merge,
  so ptxas compiled it under the folded dispatch group's 48-register
  budget and the four-column unroll (24 16-byte loads per lane) spilled:
  ~50 µs per token row, 55 / 107 / 229 µs at 256 / 1024 / 4096 tokens with
  at most four rows per warp.  The epilogue warps now run their share of
  the tail (the same kernel-tail barrier arrivals plus the reduce) at the
  end of their own branch (`token_comm_hook_epilogue_tail` ->
  `TokenInPullTokenBackPush.kernel_tail_reduce_warps`) and `kernel_tail`
  skips them: reduce 17 / 27 / 91 µs; e2e with the old rows (two
  interleaved rounds) 8 -6.3%, 64 -7.3%, 256 -2.4%, 1024 -3.5%,
  4096 -2.4%.
* **Tried and dropped: chunked return.**  Reduce warps counting finished
  token chunks and CTA 0 posting one return put per chunk as soon as the
  grid had reduced it (adaptive, >= 256 rows per chunk), to overlap the
  reduce with the return RDMA.  A GIN put costs ~10 µs to post from one
  thread, so 4 / 8 fixed chunks lost 31 / 78 µs at 8 tokens; the
  counter-gated single put (no grid sync before the put) gained 1.4-2.1%
  at 8 / 64 and the chunks ~1% at 1024 / 4096 — under the bar for the
  extra synchronisation.

Where the time goes now (`--stamps`, slowest rank, µs): kernel 873 / 1875 /
5395 at 256 / 1024 / 4096 tokens = node barrier before the GEMM 90 / 67 /
85, GEMM done 746 / 1505 / 4045 (fastest rank 687 / 1312 / 3896), node
reduce 17 / 27 / 91, return put 96 / 329 / 1231 (line rate, ~45 GB/s).

### Early return (2026-11-02, 2 x 8 H100)

The proxied origins' FC2 was the last segment of the schedule, so the
return put was a pure tail (17% of the kernel at 1024 tokens, 23% at 4096).
From 1024 tokens per rank the non-swap epi_warps layout now returns the
node partials while the GEMM still runs:

* the segment-major schedule defers the node-local blocks' FC2 to a third
  segment (`defer_local_fc2`: local FC1, remote FC1 + FC2, local FC2);
  those tiles carry signal level 1 (work-tile bits 18-19,
  `custom_ext.py` `segment_level`);
* every epilogue warp counts itself in `gin_seg1_done` (after a
  system-scope fence) before its first deferred tile; CTA 0's dispatch warp
  waits for the whole rank and bumps every node rank's monotonic
  `gin_seg1_flag`; at `ranks_per_node * (epoch + 1)` every landing row of
  this rank is final;
* the dispatch warps of CTAs 1.. reduce the proxied tokens chunk by chunk
  (one hit-mask read per token, 512-byte row segments through a 4-stage
  bulk-copy ring in SMEM, the same FP32 sums as before) and count each
  chunk; CTA 0 posts one return put per chunk (8 chunks of >= 128 rows,
  the last put carrying the remaining RET increments);
* `kernel_tail` keeps B1 / B2 and only waits for the RET signal.

NEW vs the previous commit on the same nodes (two interleaved rounds,
max-rank median µs): 1024 1992 -> 1879 (-5.7%), 2048 3349 -> 3095 (-7.6%),
4096 5832 -> 5236 (-10.2%); 8-512 tokens unchanged (+-1%, early return
off).  Below 1024 the return is too short to pay for the deferred FC2's
lost L2 reuse of the FC1 output (it measured +1.6 / +3.2 / +2.5% at 128 /
256 / 512).  At 4096 (IKET + stamps) the node's remote-origin FC2 ends at
~3.5 ms, bounded by the pull (one dispatch warp per CTA, ~115 GB/s, done at
~1.6 ms) that seg 1 waits for; the reduce of 8 chunks takes ~600 µs (the
first version, one topk-index load per 512-byte unit, took ~950 µs), but
the put now overlaps the GEMM and runs at ~36 GB/s instead of the ~47 GB/s
it reaches alone, so the kernel still ends ~1.6 ms after seg 1.

### Two return phases (2026-11-03, 2 x 8 H100)

From 2048 tokens per rank the early return runs in two phases
(`ret_phases`): every remote origin's even tokens are computed, reduced and
returned while its odd tokens are still computed.

* proxy prep: odd tokens reserve in their own `expert_send_count` set and
  fill each (expert, source) slot list from its end, so the even tokens
  stay a dense prefix; the published count is `total | even << 32`;
* the pull runs three passes (node-local rows, remote rows up to the first
  cluster block past the even rows, the rest); the scheduler splits the
  remote blocks at the same boundary (`_segment_blocks`): segment 1 holds
  the even rows (and the straddling block), segment 2 the rest, and the
  deferred local segment becomes segment 3 (signal levels 0 / 1 / 2);
* `gin_seg1_done` keeps one 16-bit count per phase (a warp that skips a
  level counts in every phase it passed; a single counter let phase 0 fire
  while slower warps still stored phase-0 rows); per phase CTA 0 bumps the
  flag to `ranks_per_node * (2 * epoch + p + 1)`, CTAs 1.. reduce the
  phase's tokens and CTA 0 posts its 4 chunks;
* return rows are phase-major (token t in row `(t % 2) * ceil(T / 2) +
  t // 2`), which `InternodeTopkReduce` reads back;
* only the first two thirds of the experts run their local FC1 ahead of the
  remote blocks (`seg0_fc1_experts`; enough to cover the remote rows'
  arrival); the rest joins the deferred segment, so both returns start
  earlier.

Two interleaved rounds on the same two nodes (max-rank median µs; the
rounds agree within 0.3%):

| config                     | 1024         | 2048         | 4096         |
|----------------------------|--------------|--------------|--------------|
| one phase (previous)       | 1880         | 3077         | 5185         |
| two phases                 | 1930 (+2.7%) | 3011 (-2.2%) | 4987 (-3.8%) |
| local FC1 split 2/3        | 1891 (+0.6%) | 3027 (-1.6%) | 5095 (-1.7%) |
| two phases + split 2/3     | 1956 (+4.0%) | 2930 (-4.8%) | 4828 (-6.9%) |
| two phases + split 1/2     | 1949 (+3.6%) | 2963 (-3.7%) | 4960 (-4.3%) |

Adopted: two phases + the 2/3 split from 2048 tokens; 1024 keeps one phase
(an expert's ~128 remote rows fill about one 128-row cluster block there,
so segment 2 is nearly empty and the split only adds cost).  IKET at 4096
(rank 0, one phase -> two phases): the wait after the GEMM drops from
~1050 µs to ~430 µs, but each expert's remote blocks are now split over two
segments and its weights are read twice: FC1 tasks +7%, FC2 tasks +17%
(16.6 -> 19.4 µs), FC2's `fc1_done` spin x2.3, and the GEMM ends ~415 µs
later (4054 -> 4469 µs).  From the first return put (~2.9 ms) the NIC is
busy to the end at ~30 GB/s, so more phases would buy little: the tail is
bound by the return put's throughput under GEMM load.

Final, NEW vs the previous commit on the same nodes (two interleaved rounds,
max-rank median µs): 8-512 tokens within +-1% (8 689/688, 64 760/762, 128
801/803, 256 881/873, 512 1204/1203), 1024 1872/1889 (-0.9%, one phase),
2048 2930/3093 (-5.3%), 4096 4820/5210 (-7.5%).  `--stamps` at 4096 (rank
0, µs): even phase final 2621, odd 3688, GEMM done 4520, RET landed 4717,
tail done 4723 -- ~200 µs after the GEMM instead of ~1 ms.

Against the split baselines on the same nodes (DeepEP / NCCL-EP LL / HT
dispatch + combine around the fc12 or cutlass grouped GEMM, all FP8 input,
`--check` passing), best baseline / mega: 8 LL+cutlass 745 / 689 (1.08x),
64 LL+cutlass 889 / 760 (1.17x), 256 DeepEP+cutlass 1103 / 881 (1.25x),
512 DeepEP+fc12 1459 / 1204 (1.21x), 1024 DeepEP+fc12 2155 / 1872 (1.15x),
2048 DeepEP+fc12 3816 / 2930 (1.30x), 4096 DeepEP+fc12 7009 / 4820 (1.45x).

### 8-32768 sweep and the single-node check (2026-11-03, 2 x 8 H100)

Every power of two from 8 to 32768 tokens per rank, internode EP16 against
the six split baselines, and one node of eight H100 (no GIN) before
(a192faac9, the parent of the first GIN commit) and after the GIN work,
with the same bench and nodes.  CSVs and an HTML report:
`benchmark_data/20261103_ep16_internode_vs_baselines/` (local).

* Single node: per_tensor is faster or equal in every bucket (-0.4% to
  -33%).  Blockwise lost only 256: +39%, from the 1x128-scale kernel sync
  (1d22e7465), which made the M128N32 ping-pong row illegal and moved 256 to
  the swap-AB M256N32 row; 128 / 512 were slow on their rows as well.  The
  EP8 1024 row (non-swap M64N256, cga 2x1, tail split) wins all three (two
  rounds on each of two nodes): 128 -23%, 256 -31%, 512 -28%, so
  `EP8_OVERRIDES` takes it there.  With it blockwise is faster or equal
  everywhere (-1% to -30%; 16384 +0.4%, within the runs' spread).
* Blockwise 16384 on one node of eight ran 21.4-21.5 ms on the four-rank
  row (cga 1x2, reuse_dispatch_warps), between 8.4 ms at 8192 and 32.7 ms
  at 32768.  Two rounds on each of two nodes: the EP8 row (cga 2x1, tail
  split, epi_warps) 16.2-16.4 ms (-24%), cga 2x1 with reuse 16.6-16.7, with
  reuse and tail split 16.4-16.5, the four-rank 8192 row (plus group_hint
  264) 16.1-16.3; `EP8_OVERRIDES` takes the EP8 row.  32768 keeps its row
  (tail split / epi_warps within 1%).  Four ranks on H100 show the same gap
  (22.0 -> 16.2-16.3 ms with the EP8 row, -26%), but the four-rank table
  was tuned on H200; re-measure there before moving it.
* EP16 rows: 32 takes the 16-token row (swap-AB M256N16 cga 1x1; the M256N8
  row ran 910 us between 715 and 761 at 16 / 64): -19.5%; 8192 / 16384 take
  the 512-4096 row: -4.2% / -39.8% (16384's row returned tokens with
  reuse_dispatch_warps, so the early return was off and the whole return
  stayed in the tail).
* 32768 tokens per rank does not fit an 80 GB H100 at sixteen ranks: the
  mega kernel sizes its receive pool for the worst case (every token of the
  world on one rank, 73.7 GiB), and the baselines run out too (NCCL-EP HT +
  CUTLASS already at 16384).

Final internode EP16 (max-rank median µs, mega mean of two runs; best
baseline / mega): 8 688 (1.08x LL+cutlass), 16 714 (1.14x), 32 740 (1.23x
DeepEP+cutlass), 64 767 (1.17x), 128 799 (1.20x), 256 872 (1.21x), 512 1214
(1.19x DeepEP+fc12), 1024 1875 (1.16x), 2048 2934 (1.30x), 4096 4812
(1.46x), 8192 8488 (1.61x), 16384 16498 (1.78x DeepEP+cutlass).

Internode levers left:

1. **Return put under GEMM load** — the put overlaps the GEMM but runs at
   ~22-30 GB/s there (one phase: ~13 MB of 58 MB leave before the GEMM
   ends at 4096 tokens; the NIC's reads of GPU memory compete with the
   GEMM's HBM traffic, which re-reads each expert's weights per token
   block); alone it reaches ~47 GB/s.
2. **Weight reuse across the remote segments** — two return phases read
   each expert's remote-block weights twice (see above); an order that
   keeps the weights of the experts at the segment boundary in L2, or a
   token-fast order inside the remote segments, would recover part of it.
3. **Rank skew before B1** — the slowest local rank finishes the GEMM
   150-190 µs after the fastest at 1024 / 4096: with 24 experts of 256 ± 16
   rows (1024 tokens) the per-rank 64-row tile count already spreads ~7%
   max/mean, before any clock difference between GPUs.
4. **Pull bandwidth** — one active dispatch warp per CTA pulls ~100-115
   GB/s.  At 1024 tokens IKET shows the TMA-A warps waiting ~100 µs per CTA
   for node-local rows in the first ~200 µs, and with the early return the
   pull end bounds how early the remote-origin FC2 can finish.
5. **group_hint at 1024 / 4096** — re-swept on 2 x 8 H100 (None = one wave,
   132, 198, 264, two rounds): the one-wave group of the EP8 row stays best
   (1985-1991 / 5830-5836 µs against 1996-2121 / 5868-6170).

### Cross-node token dedup (2026-11-13, 2 x 8 H100)

`gin_node_dedup` / `FLASHINFER_MOE_EP_GIN_NODE_DEDUP` (`off` / `on` /
`auto`).  Before, an origin put its whole token prefix (META, weights, SF,
rows) to every remote node's rail peer, zero-copy from the input buffers,
and the combine returned all of those rows.  With dedup the origin sends a
remote node only the tokens that route there:

* before D2, warp 0 of every CTA counts per remote slot the tokens of its
  block that hit the slot's node (`gin_dd_count[slot, cta]`);
* after D2 every CTA prefix-sums the counts, decides per slot (`on`: always;
  `auto`: when `hits * 8 <= valid * 7`), writes topk / weights / SF of its
  hitting tokens to per-slot send planes at the compacted index (token
  order), records the index in `gin_dd_row[slot, t]` and pads the META rows
  past the hit count with -1; CTA 0 stores `gin_dd_mode[slot]` (hit count,
  or -1 for the full prefix);
* the D3 puts read the send planes for compacted slots; the rows are bulk
  copied through the pull buffer after D4 and their put is posted after a
  grid sync at the end of dispatch;
* the rail peer is unchanged: it treats the compacted index as the token,
  so proxy prep, the pull, FC2 rows, the node reduce and the return all
  shrink to the hitting tokens; `InternodeTopkReduce` maps a token to its
  return row through `gin_dd_row` when `gin_dd_mode >= 0`.

EP16 FP8 blockwise, two interleaved rounds, max-rank median µs, change
against `off` (node-limited = `--route-nodes 1`, each token's top-6 on one
node; uniform routing hits the other node with ~98% of the tokens):

| tokens | uniform auto | uniform on | node-lim. auto (no gate) | node-lim. on |
|--------|--------------|------------|--------------------------|--------------|
| 8-64   | +0..+2%      | +2.4..+4%  | +0.6..+3.0%              | +2.2..+2.8%  |
| 128    | +0.2%        | +2.4%      | 0.0%                     | -0.3%        |
| 256    | -0.1%        | +1.9%      | -2.5%                    | -3.4%        |
| 512    | +1.3%        | +1.9%      | -5.4%                    | -5.3%        |
| 1024   | +0.1%        | +1.1%      | -9.4%                    | -9.1%        |
| 2048   | +0.4%        | +0.1%      | -4.7%                    | -4.8%        |
| 4096   | +0.1%        | +1.6%      | -2.0%                    | -2.0%        |
| 8192   | +0.2%        | 0.0%       | -0.9%                    | -2.5%        |
| 16384  | +0.4%        | +0.4%      | -1.3%                    | -1.2%        |

Below 256 tokens the launch is latency bound: the count pass, the extra
grid sync and the per-row copies cost more than the saved bytes, so `auto`
is built in only from 256 tokens per rank (`off` below; default `auto`).
Final build, auto / off: uniform within run-to-run noise (-1.5..+1.4%);
node-limited 256 855 / 879 (-2.8%), 512 1140 / 1212 (-5.9%), 1024 1709 /
1877 (-8.9%), 2048 2791 / 2929 (-4.7%), 4096 4688 / 4775 (-1.8%), 8192 /
16384 -0.8 / -0.7%.  The split baselines re-run with the same routing gain
too (DeepEP and NCCL-EP HT send each token once per node): best baseline /
mega auto 1.14x (8) .. 1.26x (256), 1.19x (1024), 1.35x (4096), 1.55x
(16384).  Tests: the 8 `node_dedup` cases (forced compaction under uniform
and node-limited routing, early return with one and two phases, `auto`,
`off`) match the I11 sum tree bitwise; data in
`benchmark_data/20261103_ep16_internode_vs_baselines/node_dedup_ab.csv`
(local).

### Top-k dedup at large tokens (2026-11-03, one node of H100)

`dedup_dispatch` and `grouped_token_back` came back with the kernel-repo sync
(1d22e7465); the internode (GIN) path rejects both.  Drop-parity bench
(`benchmarks/moe_ep/backends/mega/kernel/sm90/bench_moe_ep_sm90_mega.py`,
block-permutation routing, heuristic rows), 2048 / 4096 / 8192 / 16384 /
32768 tokens per rank, compute (kernel + TopkReduce) max-rank median against
the same round's heuristic run:

* `dedup_dispatch` (two rounds, the second reversed): blockwise EP4 +1.2 /
  -1.9 / -3.0 / +0.7 / +0.2%, EP8 -1.8 / -1.2 / -1.1 / -0.3 / +0.1%;
  per_tensor EP4 +0.4 / -0.2 / -0.2 / +1.3 / +2.0%, EP8 -0.7 / +1.0 / +0.6 /
  +1.5 / +1.8%.  It drops 45% / 26% of the remote rows at EP4 / EP8 (13.8%
  at EP16), but the pull overlaps the GEMM.
* `grouped_token_back` (one round): blockwise +17 to +27%, per_tensor +33 to
  +55% (with `dedup_dispatch` the same plus ~1%).  It needs
  reuse_dispatch_warps (+5 to +8% alone at blockwise 2048-8192), and under
  the fold layout a single dispatch warp per CTA runs every group's FP32
  pre-reduce.  With four active dispatch warps (fold off) it is within
  +-1% of that layout up to 16384 and -3 / -5% at 32768 (EP4 / EP8), but the
  no-fold layout itself costs +43 to +58% blockwise and 15-19x per_tensor
  (swap-AB ping-pong; see the 2-WG pathology below).
* EP16: the rail-proxy design already crosses RDMA once per token and
  remote node (PAY) and returns one node partial per token (RET).  Rank
  dedup would only shrink the NVLink pull, which ends at ~1.65 ms of the
  4.72 ms kernel at 4096 tokens; not pursued.

### Kernel-repo Hopper forward port (2026-11-29, H100 + H200, one node)

Forward-only port of the kernel repo's Hopper changes (workload launch
policy, rank dedup, canonical FC1 weight layout, dispatch pull pipeline,
whole-warpgroup register policy).  Shapes: DeepSeek-V4 Pro (H7168 / I3072,
384 experts, top-6) and Qwen3.8 Flash Next (H2560 / I640, 512 experts,
top-10), EP4 / EP8, 64 / 512 / 2048 / 8192 tokens per rank; flashinfer
drop-parity bench (compute max-rank µs) plus the kernel repo's
`mega_runner.py`.

* **Launch policy.**  With full shape / EP context FP8 and BF16 now select
  through `hopper/workload.py` (rows per expert mu, hidden, intermediate,
  experts per rank, EP); the token tables stay for internode, 1x64 FC2
  activation scales and partial context.  Four inference rules added on top
  (both repos): per_tensor h >= 2048, mu >= 128 -> swap M128N128 ping-pong
  tail-split cga 1x2 (reuse_dispatch_warps at h >= 4096): dsv4 -15..-19%,
  flash -7%; per_tensor h >= 4096, mu <= 8 -> swap M128N8 cga 1x2 (1-5%);
  per_tensor h < 4096, 32 <= mu < 128 -> swap M256N64 (2-5%); blockwise
  h < 4096, 32 <= mu < 128 -> native M64N256 without cluster (3-14%).
  BF16 uses the kernel repo's workload policy unchanged (dsv4 EP8 64 / 512
  -24%, flash EP8 64 / 512 -6..-11%).  Two EP4 512-token exceptions (one
  swap M128N64 FC1 group for flash and dsv4) were dropped: they only won
  under the benches' former `load_balance_mode=atomic_counter` default.
  With the provider's `static` mode (H200, compute max-rank µs) the policy
  launch is faster: flash native M64N256 group 264 438-442 vs 474-481, dsv4
  group 264 3207-3209 vs 3356-3361; the kernel repo's runner agrees
  (387 vs 423, 3150 vs 3303).  The SM90 benches now default to `static`.
* **One dispatch dedup.**  The carrier-table `dedup_dispatch` is removed;
  `dedup_dispatch=True` is now an alias of the provider's
  `rank_dedup="dispatch"` for FP8, MXFP4 and NVFP4 (which therefore need
  E4M3, a BF16 combine, no grouped token-back and the separate top-k
  reduce).  Before the switch (H100, table geometry, ratio to off): the
  carrier table stayed within +-3%; `rank_dedup="dispatch"` +1..+17% at
  <= 512 tokens, flash 8192 -13..-17% (EP4); `rank_dedup="both"` up to +34%
  at <= 512, flash EP4 blockwise 8192 -21%, dsv4 slower everywhere.  FP4
  (H200): the default rows that enabled the carrier table (DeepSeek-V4 Pro
  EP4 64, EP8 512) run as fast or 1.6% faster with dedup off, and provider
  dedup on every row costs up to +17% at small flash token counts, so the
  FP4 defaults now leave dedup off.  `grouped_token_back` stays: it also
  hosts the quantized (fp8 e8m0) combine encoder.
* **Unfolded register placement.**  The whole-warpgroup policy raised the
  epilogue budget from a block shared by every role; ptxas sizes the code
  after that merge for the smallest setmaxnreg (48), so the epilogue body
  spilled (287 STL/LDL, MXFP4 / NVFP4 flash 4-7x slower).  The epilogue
  raise now sits inside the epilogue branch (as on the fold path).  With
  the old non-uniform immediates ptxas had dropped every setmaxnreg (all
  warps at the launch 128), which is why pre-port FP4 did not spill; the
  "old-layout 2-WG pathology" below is likely the same mechanism and is
  worth re-measuring.  Kernel repo, `--no_fold_producer_warps`: flash
  per_tensor 64 810 -> 212 µs, dsv4 blockwise 512 2123 -> 1683 µs.
* **Lean store server.**  A swap-AB token tile N <= 64 keeps the FC1 store
  offload with the whole producer group at 104 registers and 176 for math
  (no spills); FP4 on H200 0.5-2% faster than inline stores and within
  +-1% of the pre-port kernel.

### EP8 & internode EP16 FP8 blockwise heuristic alignment (2026-12-01)

Same-node 2-round reversed A/B on 2 x 8 H100 80GB HBM3 (1980 MHz, 400G NDR IB,
`bench_moe_ep_sm90_mega_internode.py --scale-mode blockwise`, warmup=3, iters=20,
4 EP8 runs and 2 EP16 runs per arm, max-rank median µs):

* **Wide EP8 blockwise (`h >= 4096, mu >= 32` in `workload.py`).**  Native
  `M64N256` with `cga=(2,1,1)`, `tail_split_pairs=True`, and `group_hint=None`
  (one-wave grouping): DeepSeek-V4 Pro EP8 T256 `1800.0 -> 1256.8 µs` (-30.2%,
  eliminating swap-AB weight re-reads), T512 `1359.8 -> 1318.4` (-3.0%),
  T1024 `1922.1 -> 1756.6` (-8.6%), T2048 `2974.2 -> 2471.4` (-16.9%),
  T4096 `4786.9 -> 4429.6` (-7.5%), T8192 `8485.7 -> 8157.8` (-3.9%);
  T8-128 and T16384-32768 unchanged (within ±0.9%).
* **Narrow EP8 blockwise (`h < 4096, mu >= 128` in `workload.py`).**  Native
  `M64N256` with `cga=(1,1,1)` and `group_hint=None`: Qwen3.8 Flash Next EP8
  T1024 `501.3 -> 455.5 µs` (-9.1%), T2048 `870.0 -> 803.7` (-7.6%),
  T4096 `1713.1 -> 1509.0` (-11.9%), T8192 `3303.3 -> 3015.3` (-8.7%),
  T16384 `5934.7 -> 5855.2` (-1.3%), T32768 `12914.2 -> 12494.8` (-3.2%).
* **Internode non-DSV4 blockwise (`select_heuristic_config` in `heuristic_config.py`).**
  Previously fell back to the 4-rank DSV4 table (small swap-AB tiles at
  T32/128/256 and `reuse_dispatch_warps` at T16384/32768 disabling GIN early
  return). Now scales by `mu` on `epi_warps`: `mu >= 32` uses `_EP16_BW_LARGE`,
  `12 < mu < 32` uses swap `256x32 cga=(2,1,1)`, `4 < mu <= 12` uses swap
  `256x16 cga=(1,1,1)` (matching DSV4 EP16 T16/32 and avoiding a +3.4% T16
  cluster overhead), `mu <= 4` uses swap `256x16 cga=(2,1,1)`.  Qwen3.8 Flash
  Next EP16: T32 `223.4 -> 213.0 µs` (-4.6%), T128 `307.6 -> 262.8` (-14.6%),
  T256 `349.4 -> 305.5` (-12.6%), T512 `432.4 -> 421.8` (-2.4%),
  T1024 `828.3 -> 757.6` (-8.5%), T2048 `1307.8 -> 1235.8` (-5.5%),
  T4096 `2217.8 -> 2156.4` (-2.8%), T8192 `4115.1 -> 3977.1` (-3.4%),
  T16384 `10462.9 -> 7704.4` (-26.4%), T32768 `21109.2 -> 14867.7` (-29.6%).
  DeepSeek-V4 Pro EP16 is untouched (no-op gate across T8-16384 within ±0.8%).
* **8 x H200 EP8 cross-check (2-round reversed same-node A/B, no thermal
  throttling).**  DeepSeek-V4 Pro EP8: T256 `1249.8 -> 935.1 µs` (-25.2%),
  T2048 `2292.0 -> 2208.8` (-3.6%), T512/4096/8192/16384 within -0.9%..+0.5%,
  T1024 `1390.4 -> 1426.0` (+2.6%).  Qwen3.8 Flash Next EP8: T1024
  `546.0 -> 496.0 µs` (-9.2%), T2048 `913.6 -> 842.3` (-7.8%), T4096
  `1745.1 -> 1538.7` (-11.8%), T8192 `3362.0 -> 3015.2` (-10.3%), T16384
  `5915.7 -> 5808.7` (-1.8%), T32768 `12742.9 -> 12247.4` (-3.9%).
* **Internode `dispatch_pull_gin` pass-direct indexing, per-pass release flush,
  and 4-deep pipelined ring pull (2026-12-02, 2 x 8 H100 NDR IB).**
  Pass-direct indexing eliminates 3x wasted `Pull.ChooseToken` scans across
  the 3 pull passes and per-pass `flag_tracker.fire()` flushes pass0/pass1
  tail tiles immediately; for narrow rows (`hidden_bytes <= 4096` from
  `T >= 512`), a 4-deep TMA token+SF pull ring with lane-queued weight LDGs
  shares SMEM with `ret_buffer` (zero SMEM increase).  Validated with 21/21
  internode bitwise+oracle tests passing.  Qwen3.8 Flash Next EP16 vs the
  post-heuristic baseline: T128 `268.5 -> 253.9 µs` (-5.5%, d1), T256
  `317.2 -> 304.0` (-4.2%, d1), T512 `430.7 -> 408.5` (-5.2%, d4), T1024
  `776.9 -> 723.6` (-6.9%), T2048 `1253.5 -> 1142.8` (-8.8%), T4096
  `2174.7 -> 1974.2` (-9.2%), T8192 `4009.6 -> 3637.5` (-9.3%), T16384
  `7694.9 -> 6990.0` (-9.2%), T32768 `14889.3 -> 13637.2` (-8.4%, now +9.1%
  over EP8).
* **Payload-gated early return, shape-aware return phases / `seg0` prefix, and
  parallel-prefetch `InternodeTopkReduce` (2026-12-02, 2 x 8 H100 NDR IB,
  2-round reversed same-node A/B, 27/27 internode bitwise+oracle tests).**
  Gate `early_return` on >= 8 MiB of BF16 return payload (disabling it at
  narrow H=2560 T=1024 where the 5.2 MiB return is faster in tail), use
  1-phase early return with `seg0 = E/2` for wide H>4096 at T=2048..4096 and
  `seg0 = 0` for narrow H<=4096 at T>=2048, and issue all hitting local +
  remote 16-byte loads upfront in parallel (`ldg_b128_pred`) inside
  `InternodeTopkReduce` while preserving bit-exact I11 accumulation order.
  Qwen3.8 Flash Next EP16 vs `6d1a255d0`: T1024 `702.0 -> 626.1 µs` (-10.8%),
  T2048 `1114.2 -> 1076.6` (-3.4%), T4096 `1938.4 -> 1856.7` (-4.2%), T8192
  `3596.0 -> 3435.2` (-4.5%), T16384 `6929.5 -> 6587.2` (-4.9%), T32768
  `13580.4 -> 12988.3` (-4.4%, now **+4.7%** over EP8; **-38.5%** cumulative
  vs `38ef288ec`).  DeepSeek-V4 Pro EP16: T2048 `2874.9 -> 2814.5 µs` (-2.1%),
  T4096 `4682.8 -> 4659.0` (-0.5%), T8192 `8549.8 -> 8525.3` (-0.3%), all
  other buckets within ±0.4%.

## Next levers

1. **Fused staging kernel** — port the SM100 tree's single-launch
   quant+repack (`flashinfer/moe_ep/shims/sm100/cutedsl_megamoe/pre_unification/quant_stage.py` / `FLASHINFER_MEGA_FUSED_STAGE`)
   to the SM90 fp8 staging path; it is the bulk of the e2e overhead.
2. **Heuristic re-calibration** — the token-bucket table was derived with
   a mega-only, no-post-warmup-alignment metric; under a metric that
   includes the top-k reduce and aligns ranks after warmup, the per-bucket
   winners may shift (especially the small-token CGA choices).  Blockwise
   non-swap 512-32768 already moved to cooperative M64N256 on 2026-09-02
   (fold layout); re-derive the rest when the kernel team's next sweep
   lands.
3. **Old-layout 2-WG pathology (blockwise non-swap)** — with the producer
   warpgroup present, both 2-WG modes are crippled at 512-32768: ping-pong
   runs 24% behind basic and cooperative 13.6% behind basic, while under
   the fold the SAME configs (identical registers, identical publication
   path) are ~43% faster and win.  128 idle threads cannot explain that;
   something in the old 16-warp layout (a barrier the extra warps
   participate in, or SM scheduler / register-file pressure) hurts the
   2-WG epilogue specifically.  Worth a PIC/IKET trace before anyone
   re-enables the old layout.
4. **Swap-AB N=8** — DONE for the rows where it pays (2026-09-10).  The tile
   is legal and bit-exact in all four modes (blockwise cooperative M256N8
   fixed 2026-09-10: the token-scale TMA box is loaded non-multicast when the
   multicast sub-box would be < 128 B; `compute-sanitizer` with
   `CUTE_DSL_LINEINFO=1` pinned the fault to the sf `cute.copy`, 0 errors
   after the fix).  Same-node interleaved A/B on 4x H200 at 1830 MHz
   (`--swap-token-tile 8` vs the table, 2 rounds, e2e median) over every
   swap bucket ≤ 256: pt64 basic M128N8 **+13.5%** (16 tokens/expert fill
   two N=8 tiles instead of one N=64 tile that is 3/4 padding) and pt128
   ping-pong M128N8 +4.6% → switched; pt16 ping-pong M128N8 +1.8% and bw64
   cooperative M256N8 +1.7% (+2.9% in the table-vs-table confirmation)
   measured positive but were judged too small to change (kept at N=16 /
   N=32); pt8 / bw8 / bw16 / bw32 are within the ±1% run noise
   (+0.2..+1.2%, left at N=16) and bw128 / bw256 / pt256 lose 15-42%
   (every N≥16 tile is already full there, so N=8 only doubles the tile
   count).  Old-table vs new-table confirmation on the same node (2
   rounds): pt64 +14.1%, pt128 +4.7% e2e; all unchanged buckets within
   ±1%.  pt32 was the one
   non-swap small bucket (`--swap-token-tile` does not touch it); tested
   separately in manual mode (`--swap-ab --mma-tiler 256,8 --cga 2,1`,
   2 rounds): cooperative swap M256N8 CGA2x1 beats non-swap M64N256 by
   +5.7% / +6.4% e2e, the ping-pong swap M128N8 CGA1x2 twin ties it → pt32
   switched to the cooperative swap row.  Remaining idea: an intermediate N
   (e.g. N=16 for pt128 instead of N=32/N=8) was not swept.
   Sanitizer caveat (not N=8 specific, reproduced at N=16):
   with `load_balance_mode=atomic_counter` and a 1x1 cluster the scheduler's
   DSMEM fan-out (`store_i32_to_peer_cluster_smem_async`, lane 0 writing its
   own CTA through `st.async.shared::cluster`) is flagged by compute-sanitizer
   as "Invalid __shared__ write / Cluster needs to have at least 2 blocks"
   (528 reports per bench run) even though the run is bit-exact; sanitize
   with `--load-balance-mode static` or a cluster of >= 2 CTAs.
5. **Old-layout + store-offload intermittent hang** — `--no-fold-producer-warps`
   (offload active) hung once at blockwise 4096 (reuse token-back) after a
   clean pass of the identical config minutes earlier (2026-09-02 07:04).
   The path is off by default now but still reachable with
   `active_dispatch_warps=2/4`; needs a deadlock probe before that knob is
   recommended.
6. **DSL runtime A/B** — rerun one column on `nvidia-cutlass-dsl>=4.6.1`
   to check whether the SM100 perf-floor finding transfers to SM90.
7. **CUDA-graph capture** — the SM100 mega layer's warmup+capture path is
   kernel-agnostic; validate it on sm90_fp8_fp8_bf16_pull_cutedsl (`test_mega_cuda_graph`
   analog) for decode serving.

## SM90 pull-style BF16 (`sm90_bf16_bf16_bf16_pull_cutedsl`)

The native BF16 twin of the FP8 backend, vendored from the kernel repo's
`moe_hopper_bf16/` (see `SKILL.md` for provenance).  Same tree, shim
layering, NVSHMEM symmetric-heap model and runtime requirements
(`sm90_pull_bf16_runtime_requirements` delegates to the FP8 one); config
class `Sm90_Bf16_Bf16_Bf16_PullCutedsl_MegaMoeConfig`, weights via
`preprocess_sm90_pull_bf16_mega_weights` (gate/up 8-row interleave + K-major
relayout only; one bf16 tensor per weight leg).

What differs from FP8:

- **No quantization anywhere.**  bf16 dispatch payload (twice the FP8
  dispatch bytes), BF16 WGMMA FC1/FC2 with fp32 accumulation, bf16 FC1-output
  staging, bf16 combine wire.  Input staging is a plain copy, so the e2e
  overhead is validation + copy only.  Shape contract: hidden % 256 == 0,
  intermediate % 64 == 0.
- **Tile K = 64** (FP8: 128).  From the drop table's comment: with 2-byte
  operands a K=128 stage holds two 128 B swizzle atoms and the AB ring gets
  only half the FP8-era stage count (M64N128: 3 vs 7 stages).  K=64 halves
  the bytes per stage and doubles the stages, so per-stage WGMMA count,
  bytes and MMA time match FP8 at K=128, and the N=256 / swap M128N128
  shapes that only got 2 stages become viable.  The kernel team measured
  K=64 ahead at 16 / 512 / 1024 tokens and within noise on the
  padding-bound buckets, and kept the table uniform at K=64.
- **Heuristic table keyed on tokens only** (`moe_hopper_bf16/heuristic_config.py`,
  `select_heuristic_config(tokens)`; no scale mode): swap-AB on every
  bucket, `epi_warps` token-back everywhere, `group_hint` 264 or
  `ALL_EXPERTS_GROUP` (one scheduler group for all experts) up to 8192, and
  tail-split pair tasks from 1024 up.  The drop's `BF16_TAIL_SPLIT=1` env
  turns tail split on for every 2-CTA-token-cluster row.
- **Knob surface** is the FP8 one minus the FP8-only axes: no `kind`,
  `fp8_scale_mode`, `fp8_accum_mode`, dequant scales, `dedup_dispatch`,
  `grouped_token_back` or `combine_format`; `compact_pull_buffer` is not a
  knob (the BF16 kernel always compacts).  Geometry, `token_back_mode`,
  `load_balance_mode`, `active_dispatch_warps`, `fc1_store_offload`,
  `fc1_early_done_publish`, `fold_producer_warps`, `generate_c`,
  `tail_split_pairs` and the `knobs=` field (dict / `"auto"` / `None`)
  behave as on FP8 (`flashinfer/moe_ep/shims/sm90/cutedsl_megamoe/tuner_bf16.py`, `flashinfer/moe_ep/shims/sm90/cutedsl_megamoe/autotune_bf16.py`).
- **Knob cache** is the FP8 tree's `flashinfer/moe_ep/shims/sm90/cutedsl_megamoe/knob_cache.py`; BF16 entries are
  keyed with `dtype="bf16"` and `fp8_scale_mode="none"`, so they never
  collide with FP8 or SM100 entries.
- **Host-side launch contracts** (review fixes, 2026-10-09): an empty rank
  (0 local tokens) still launches the collective kernel with every
  `topk_idx == -1` — it serves its experts to the peers' pulls and must
  reach every cross-rank barrier (the former `num_tokens == 0` early
  returns in `hopper_bf16_mega_moe` and in the frontend's `run` /
  `warmup` / `make_launch_thunk` hung the non-empty ranks).  The frontend
  owns that pad mask: for `num_tokens == 0` it launches the full buffer and
  fills the routing plane with -1 before every launch, so stale rows a
  caller left behind are never routed.  With
  `generate_c` the shim zeroes `fc1_c` before every launch (`run` and the
  launch thunk), since the kernel writes only live rows and an expert whose
  count shrinks between launches would otherwise leave stale activations in
  its pad rows.  The backend checks the two shape bounds separately
  (hidden % 256, intermediate % 64); intermediate = 64 / 128 / 192 are
  valid and covered by the single-GPU oracle.

Bench (BF16 twin of the FP8 harness; heuristic launch configs, tokens
8..32768, drop perf data recipe `--perf-data uniform` = dense positive
uniform [0, 0.25) bf16, 5 s cooldown; archived to
`benchmark_data/<date>/<date>_<time>_mega_sm90_bf16_<order>.csv`):

```bash
torchrun --nproc_per_node=4 benchmarks/moe_ep/backends/mega/kernel/sm90/bench_moe_ep_sm90_bf16_pull_mega.py
```

Offline tune (writes the shared knob cache):

```bash
torchrun --nproc_per_node=4 -m flashinfer.moe_ep.tune --dtype sm90_bf16 \
    --hidden 7168 --intermediate 3072 --num-experts 384 --topk 6 \
    --max-tokens 8 512 2048
```

### Microbenchmark results (2026-10-08, heuristic launch configs, max-rank µs)

One 4x NVIDIA H200 141GB node (SM clock locked at 1830 MHz, no other
tenants), EP=4, DSV4-Pro P03 geometry (384 experts, top-6, hidden
7168, intermediate 3072, gate_up_clamp 10), `load_balance_mode=atomic_counter`,
warmup 3 / 20 timed iterations, 5 s cooldown before each series, default
`--perf-data uniform`.  `compute` is the bare `MegaKernelBackend.compute(output=None)`
launch (fused kernel + standalone TopkReduce), `e2e` the full `MoEEpLayer.forward`
(validation + bf16 copy staging + kernel + output copy); both are the slowest
rank's per-iteration mean.  TFLOPS = FC1+FC2 FLOPs over the slowest rank's
compute time.  The heuristic config column is the drop table's row
(`pp` = ping-pong, `tail` = tail-split pair tasks, `grp` = `group_hint`,
`all` = `ALL_EXPERTS_GROUP`); every row uses swap-AB, K=64 and `epi_warps`.
The last column is the kernel team's own number for the same row from the
comments in `moe_hopper_bf16/heuristic_config.py` (their 4x H200 sessions,
2026-09-09..19, clocks not stated) — a sanity anchor, not a same-session A/B.
Raw rows: `benchmark_data/20261008/20261008_mega_sm90_bf16_heuristic.csv`
(local archive, not committed).

| tokens/rank | compute max-rank µs | e2e max-rank µs | TFLOPS (compute) | heuristic config | drop table µs |
|------------:|--------------------:|----------------:|-----------------:|------------------|--------------:|
| 8     |  1386.8 |  1441.6 |   4.6 | M128N16 CGA2x1, grp 264 | 1492 |
| 16    |  2197.8 |  2129.8 |   5.8 | M128N16 CGA1x2, grp 264 | 2173 |
| 32    |  2613.9 |  2642.4 |   9.7 | M128N8 CGA1x1, grp all | 2859 |
| 64    |  2932.8 |  2989.2 |  17.3 | M128N8 CGA1x1, grp all | 3300 |
| 128   |  2964.6 |  3018.6 |  34.2 | M128N8 CGA1x2, grp 264 | 3520 |
| 256   |  3030.2 |  3089.5 |  67.0 | M128N32 CGA2x1, grp 264 | 3408 |
| 512   |  3167.8 |  3224.4 | 128.1 | M128N64 CGA1x1, grp all | 3937 |
| 1024  |  3283.4 |  3343.9 | 247.2 | pp M128N64 CGA1x2, grp 264, tail | 3800 |
| 2048  |  4082.3 |  4199.1 | 397.7 | pp M128N128 CGA1x2, grp 264, tail | 3983 |
| 4096  |  6788.8 |  6805.1 | 478.3 | pp M128N128 CGA1x2, grp 264, tail | 6592 |
| 8192  | 12159.5 | 12256.6 | 534.1 | pp M128N128 CGA1x2, grp 264, tail | 11843 |
| 16384 | 23476.2 | 23666.5 | 553.2 | pp M128N128 CGA1x2, tail | 22843 |
| 32768 | 49139.9 | 49379.5 | 528.6 | pp M128N128 CGA1x2, tail | 45576 |

Reading the table: the "drop table µs" column is NOT a same-session
comparison (different nodes, mostly unlocked 1980 MHz boost clocks, and the
drop's `mega_us` is the torch-profiler GPU time of the mega kernel alone --
no TopkReduce, no per-iteration barrier/sync, back-to-back launches -- while
FI `compute` is a CUDA-event window around `compute()` including the
standalone TopkReduce and the cute launch path, barrier-aligned per
iteration).  Re-running the drop's own harness
(`moe_hopper_bf16/run_token_sweep_benchmark.py`, heuristic mode) on the SAME
node and clock right after the FI sweep closes the gap:

| tokens/rank | drop `max_mega_us` | drop `topk_us` | drop mega+topk | FI compute max-rank | FI vs drop |
|------------:|-------------------:|---------------:|---------------:|--------------------:|-----------:|
| 512   |  3122.6 |  12.8 |  3135.4 |  3167.8 | +1.0% |
| 2048  |  4092.0 |  48.0 |  4140.0 |  4082.3 | -1.4% |
| 8192  | 11955.2 | 190.0 | 12145.2 | 12159.5 | +0.1% |
| 32768 | 47370.3 | 769.2 | 48139.5 | 49139.9 (median 45353.7) | +2.1% |

So the vendored kernel runs at the drop's speed through the FI layer; the
2-8% deficits against the table comments on 2048+ are the other sessions'
boost clocks (the drop's own 32768 point measures 47370 µs today versus the
45576 µs quoted from its 2026-09-17 node).  The 32768 FI mean is lifted by
a few slow iterations on every rank (median 45354 µs); the e2e minus
compute gap is 16-240 µs (and within noise at 16 tokens, where e2e came out
68 µs below compute) — the bf16 staging is a plain copy (the FP8 backend's
torch-composed quantization staging costs 394 µs at 8192 and 1757 µs at
32768 tokens), so the staging-kernel lever of the FP8 "Next levers" does not
apply here.  Against the FP8 per_tensor table above (a different session
and node, so a ballpark only), BF16 compute is 1.75-2.0x the FP8 time on
every bucket: twice the operand bytes and half the WGMMA rate on the
GEMM-bound tail, twice the dispatch bytes on the latency-bound head.

**2026-10-27 kernel-repo sync (same node as the FP8 2026-10-27 paragraph)** —
the BF16 table rows did not change; the sync adds the deterministic option
(off) and the training hooks, including the kernel-tail
`expert_token_sizes_snapshot` copy that every launch runs (one CTA-wide
barrier plus CTA 0 copying the per-expert counts).  Merge-only tree versus
the synced tree, AB-BA, 2 rounds, 8-1024: geomean compute −0.1%, e2e −0.2%,
every bucket within ±0.5%.  A first session read −0.3% compute / −1% e2e
there but did not reproduce, and a tree without the snapshot copy measures
the same as the synced one (−0.2%), so the hooks cost nothing measurable.
2048-16384 within ±1.2%; 32768 unusable on that node (compute 90-98 ms with
14% spread).  Raw rows: `benchmark_data/20261027/{B1,B2,A2}_*.csv` (local
archive, not committed).

## Humming MXFP4 development and tuning

The `sm90_fp8_mxfp4_bf16_pull_cutedsl` backend combines FP8 E4M3
activations, packed MXFP4 weights and BF16 output in fused MegaMoE. Humming
preprocessing runs once for the weights; the compute path retains the packed
representation and its auxiliary data. For `E_local` experts, hidden width
`H` and post-SwiGLU width `I`, the raw `PrequantizedMoEWeights` payloads are
`w13[E_local,2I,H/2]` and `w2[E_local,H,I/2]`, with K32 E8M0 scales shaped
`[E_local,2I,H/32]` and `[E_local,H,I/32]`. H and I must be multiples of 128.
Activations carry one FP32 scale per routed row, replicated in the four-column
communication layout.

Packed weights reduce storage, but the kernel still performs weight decoding,
auxiliary-data loads, cross-rank activation/output transfers and FC1-to-FC2
completion tracking. The work below targets those costs and partially filled
expert tiles. Each experiment names its own source and configuration; the
historical A/B measurements and the later integrated measurements are separate
sessions. Archive names refer to retained local benchmark records, not files
vendored into the kernel tree.

### Combined implementation experiments (2026-09-14)

An early comparison replayed the original scalar-store implementation against
the best-known implementation and tactic frozen before that experiment. Two
points with distinct source snapshots were:

| Tokens/rank | Original MXFP4 compute (µs) | Selected MXFP4 compute (µs) | Latency change | Faster pairs |
|---:|---:|---:|---:|---:|
| 512 | 1329.576 | 1298.968 | -2.302% | 6/6 |
| 2048 | 3149.096 | 2980.008 | -5.369% | 6/6 |

Four H200 GPUs on one node, EP4, H7168/I3072/E384, top-k 6, clamp 10,
dense inputs and block-permutation routing; direct CUDA events, 10 warmups,
50 iterations, 5-second cooldown and six alternating AB/BA rounds. Compute
includes MegaMoE and TopkReduce. Each round takes the maximum of the four
rank medians, then the table takes the median of six rounds. The requested
SM clock/power settings were 1980 MHz/700 W; actual telemetry was retained.
Both points used swap-AB M256/N64/K256, CGA2x1x1, group 512, one scheduler
stage and non-pingpong execution; the implementation strategies varied by
source snapshot.

The selected implementations differ by workload. These are combined
implementation/configuration gains, with no isolated attribution to an
individual flag.

### Paired output stores and zero-count updates (2026-09-18)

Paired BF16 output stores reuse row-address calculations and write adjacent
values together. The MXFP4 path requires M256 with N64, N72 or N80 and K128
or K256 (K128 joined in October 2026), complete channel clusters (`H % (256 * cluster_m) == 0`), epilogue token-back, BF16 combine,
and neither dispatch deduplication nor in-kernel top-k reduction. Other
layouts use scalar stores. Zero-count elision skips zero local count updates
when dispatch deduplication is disabled; grid rendezvous, empty-expert/rank
completion publication, system fences and reset remain in place.

The `candidate-v2` diagnostic experiment used the same source with both
changes disabled, each enabled separately, and both enabled. The fixed
geometry was swap-AB M256/N64/K256, CGA2x1x1, non-pingpong and epilogue
token-back. I3072/E384/EP4/top-k 6 and clamp 10 were held constant. Each row
below is its own same-node four-H200 comparison using the six-round direct
event protocol above and requested 1980 MHz/700 W settings.
T2048 used group 512, atomic scheduling, folded producer warps and one active
dispatch warp; T32 used group 132, static scheduling, unfolded producer warps
and four active dispatch warps. Both used one scheduler stage, N8 tails off
and whole-tile readiness. Within each row, all four arms held the complete
tactic fixed. Compute latency in microseconds:

| H | Tokens/rank | Both off (µs) | Paired stores only (µs) | Zero-count elision only (µs) | Both on (µs) |
|---:|---:|---:|---:|---:|---:|
| 7168 | 2048 | 3113.824 | 3051.360 | 3125.480 | 3063.496 |
| 2048 | 32 | 1058.136 | 1069.680 | 1057.144 | 1066.584 |

Paired stores lowered compute latency by 2.006% at H7168/T2048, winning all
six pairs, but increased it by 1.091% at H2048/T32, losing all six pairs.
Zero-count elision alone changed latency by +0.374% and -0.094%, respectively.
The results do not support a uniform benefit or adding the individual
percentages together. MXFP4 retains the layout-based policy; it does not add
a token threshold from these two points. FP8's production defaults for these
two shared helpers remain disabled.

Here "both off" means two
diagnostic controls disabled on that source, not an unmodified main baseline.

### Auxiliary-data movement and completion

The K256 path copies contiguous Humming auxiliary offsets in 512-byte pieces
per M64 block, or 2048 bytes per M256 tile, instead of issuing the original
fine-grained copies. This is specific to the MXFP4 data layout. The bulk path
retains transaction-byte tracking and uses ordinary producer barrier arrivals;
the non-bulk `cp.async` path retains its own completion tracking. The current
policy enables bulk copies for non-pingpong K256. The historical combined
results above do not isolate the contribution of this change.

The completion-protocol version participates in compilation and tuning-cache
identity, so a winner from an earlier protocol cannot silently replay. The
MXFP4 input and post-SwiGLU quantizers also retain a finite FP32 multiplier
for tiny nonzero values and round the inverse scale separately. Numerical
tests use the effective Humming weights and cover normal-value equality,
tiny values, repeated workspaces, empty routing and ordinary CUDA Graph replay.

### Tail work and FC1-to-FC2 readiness

Three optional strategies address different parts of the schedule:

- **FC2 N8 tails** (`fc2_tail_n8=True`) use N8 math when an FC2 task has at
  most eight valid tokens, keeping physical N64 staging and output layout.
  Eligibility remains H7168, M256/N64/K256, non-pingpong, epilogue token-back,
  no dispatch deduplication and no in-kernel top-k reduction.
- **Segmented readiness** (`fc1_ready_mode="k256"`) lets FC2 wait for the
  four K64 completion bits needed by each K256 segment. FC1 publishes those
  bits after both data and scales are stored. Its domain remains
  H7168/I3072/E384/EP4, CGA2x1x1 and the N8-compatible layout, with effective
  early FC1 publication and no store offload. The 48-bit completion bitmap,
  counter storage and workspace reset form one protocol.
- **Tail-pair scheduling** (`tail_split_pairs=True`) reuses the scheduler's
  pair tasks with CGA1x2x1 and whole-tile FC1 readiness. Packed weights and
  auxiliary offsets follow that task mapping. It is considered through the
  normal bounded candidate list, with per-candidate geometry/protocol checks
  and no exact-model whitelist. N8 and segmented-readiness guards are separate.

Segmented readiness did not improve every tested case. A 2026-09-16
same-source A/B at T2048 used M256/N64/K256, CGA2x1x1, group 512, one scheduler
stage, N8 tails enabled, early publication and no store offload. The only
MXFP4 difference was `fc1_ready_mode`:

| FC1 readiness | Compute (µs) | Change from whole-tile | Faster pairs |
|:---|---:|---:|---:|
| `tile` | 2986.760 | — | — |
| `k256` | 3004.456 | +0.592% | 1/6 |

The comparison ran on four H200 GPUs with H7168/I3072/E384/EP4, top-k 6 and clamp 10. Dense inputs,
block-permutation routing, direct events, 10 warmups, 50 iterations and six
rounds matched the historical protocol; requested clocks/power were
1980 MHz/700 W.

Readiness therefore remains a choice to measure. In the later bounded-list
comparison below, `k256` was selected at T512 and T1024, while tail pairs
with whole-tile readiness were selected at T2048 through T32768. Selection
of a complete tactic does not isolate the speedup of any one field.

### Bounded candidates and cache replay

The normal MXFP4 list starts from 22 deduplicated base tactics drawn from the
block-permutation and published-exact manifests, two H20-derived anchors,
and five K128 candidates for intermediate widths such as 640. The folded
M256/N64/K128 CGA1x1x1 group-330 candidate was measured on H100 and H200.
An H200 sweep at H2560/I640/E512/EP2 adds an unfolded M256/N16/K128
CGA1x1x1 group-330 candidate with two dispatch warps and FC1 store offload,
folded N64 CGA1x1x1 candidates with groups 264 and 132, and a folded N64
CGA1x2x1 group-132 tail-pair candidate. All five use one scheduler stage;
the folded candidates use one dispatch warp, early FC1 publication and
direct FC1 stores. For this shape, the complete eligible union grew from
three to eight candidates; since October 2026 the shape also has its own
per-bucket default table, whose entries and N72/N80 tilings join the union
(see below).
For H7168/I3072/E384/EP4, optional N8/readiness choices expand these to 28;
three large-token configurations and 12 distinct tail-pair neighbors bring
the total to 43. Every model considers the same bounded extension catalog,
then filters candidates through tile alignment and strategy eligibility.
Other shapes can therefore have fewer than 43 candidates. Tuning skips the
candidates with dispatch-side token-back (`reuse_dispatch_warps`, two of the
43): that path can give intermittent run-to-run output differences whose
cause is open. An explicit `token_back_mode` still selects it, and the untuned
defaults of the published-exact routing profile still use it above 512
tokens per rank. Token capacity
changes the ordering of this union; the per-bucket defaults and their N72/N80
tilings described below then add table- and capacity-dependent members.

The pull-buffer fields are tactic fields. `compact_pull_buffer` sizes the
pull buffer for the active dispatch warps. `dispatch_pull_batch` keeps 1-4
rows in flight per active dispatch warp in the idle slots of the full buffer
(`dispatch_pull_batch * active_dispatch_warps <= 4`, `epi_warps` token-back,
neither dedup nor grouped token-back); with a batch above 1, `flag_batch` has
no effect. `dispatch_pull_rotate` rotates the rows a warp takes on each pass
and is not combined with dispatch-side token-back. Explicit values override a
cached or default tactic: an explicit compact buffer or dispatch-side
`token_back_mode` drops the tactic's batch to 1 (a dispatch-side mode also its
rotation), and an explicit batch above 1 drops the tactic's compact buffer.

`fc2_row_store` is a tactic field as well, on when omitted;
`fc2_row_store: false` keeps the per-token-group stores. It returns the FC2
output as 128-byte chunks of one combine row, staged through the math
warpgroup's FC1 store buffer, and writes the same bytes as the per-token-group
stores. The kernel builds it only on the layouts `fc2_row_store_blocker`
admits (epilogue token-back, BF16 combine, no in-kernel top-k reduction,
complete channel clusters as for the paired stores above), with the option
values it was verified with:

- M256 N64 K128 tile with the FC1 store offload: one CTA per cluster, 2
  dispatch warps without `dedup_dispatch` or 4 dispatch warps with it;
- M256 N32 K128 tile with the FC1 store offload: one CTA per cluster, 2 or 4
  dispatch warps, no `dedup_dispatch`;
- M256 N32 K256 tile with the FC1 store offload: one CTA per cluster, 1 or 2
  dispatch warps, no `dedup_dispatch`;
- M256 N80 K256 tile: two CTAs per cluster, folded producer warps (one
  dispatch warp, no FC1 store offload), no `dedup_dispatch`.

NVFP4 builds it on the K256 tiles only with `nvfp4_fc1_k256_overlap` off and
without the scale ring.

On any other layout or option value the kernel is unchanged. The effective
tactic reports the field as requested, not whether the kernel built the row
store: its normalized form carries `fc2_row_store: false` only after an
explicit opt-out, so applying or caching an effective tactic never changes the
request. The two EP4 defaults on the M256 N32 K256 tile (129..256 tokens, MXFP4
and NVFP4) carry `fc2_row_store: false`, so admitting that tile does not change
their kernels; the other October per-bucket defaults below were also measured
with the per-token-group stores.

The decode-form fields are optional like the pull fields above (omitted at
their default) and leave every output byte unchanged. A kernel layout that
cannot take a field is built without it; the effective tactic reports these
fields as requested.

| field | default | effect |
|---|---|---|
| `solo_dispatch_preamble` | `false` | CTA 0 alone prepares the dispatch, pushes the counts and passes the first NVLink barrier; the other CTAs wait at a one-sided gate, so the launch does not need every SM at its start. Workspaces up to 64 tokens and at most 13 preparation passes, `ceil(capacity / ((32 // top_k) * active_dispatch_warps))` (top-10 with one dispatch warp: up to 39 tokens); not with `warpgroup_reg_budget`. |
| `early_cta_exit` | `false` | Every CTA but CTA 0 returns after its roles; CTA 0 runs the cross-rank tail. Workspaces up to 128 tokens. |
| `warpgroup_reg_budget` | `null` | `[math, producers, dispatch]` registers per thread of the unfolded layout (e.g. `[184, 96, 48]`; multiples of 8, math 128..256, the others 24..128, `8 * math + 4 * producers + 4 * dispatch <= 2048`) in place of the fitted warpgroup plan, with the FC1 store offload as requested; `null` keeps the fitted plan. |
| `k128_mainloop_prefetch` | `true` | Load the next K128 stage while the current WGMMAs run (N64 / N72 / N80 tiles); off in the Qwen3.8 8192-token entry, as measured. With `warpgroup_reg_budget` it is built up to 1024 tokens per rank only. |
| `skip_empty_epilogue` | `false` | Skip FC1 store chunks of a task without a valid token (MXFP4, K128 tiles). |
| `dispatch_choose_unroll` | `-1` | `0`: the row choose of the serial pull is one run-time loop. |
| `dispatch_count_loop` | `false` | The count push of CTA 0 is one run-time loop. Built only on the non-zero count push (not with `dedup_dispatch`) and when that push takes 2 to 31 passes, `ceil(experts / (32 * active_dispatch_warps))` over the experts of all ranks. |
| `tail_width_select` | `false` | A task whose valid tokens fit 8 or 16 runs FC1 and FC2 with that WGMMA token width (MXFP4, M256 N32 K128 tile). |
| `dispatch_count_exchange` | `false` | The send-count atomics of the dispatch preparation are issued back to back instead of one per store. Workspaces up to 64 tokens, N8 / N16 / N32 tiles, not with the solo preamble. |

The solo preamble, the early exit and the count exchange need more than one
rank on one node, the unfolded layout with the FC1 store offload, one
scheduler stage, the serial dispatch pull on the full pull buffer, epilogue
token-back without `dedup_dispatch`, grouped token-back or tail pairs, and
static load balance with a 2x1 cluster or `atomic_counter` with a 1x1 cluster.

The MXFP4 / NVFP4 kernels use, wherever the layout takes each part: one
NVLink barrier in the kernel tail (more than one rank on one node; CTA 0
clears the shared count prefix before it signals), lane-parallel reads of the
expert counts by the scheduler and, up to 64 experts per rank with pull batch
1, by the dispatch pull, and a count push that writes only non-zero counts (not
with `dedup_dispatch`). Every MXFP4 / NVFP4 kernel therefore differs from the
previous version (`MXFP4_OPTIMIZATION_VERSION` v5: both tuning caches
re-tune); all ranks of a fleet run the same FlashInfer build, as before. FP8
kernels are unchanged.

Untuned launches use per-bucket defaults measured on H200 with
block-permutation routing in October 2026
(`flashinfer/moe_ep/shims/sm90/cutedsl_megamoe/mxfp4_optimization.py::_FUSED_DEFAULTS`). They cover the FP8
heuristic's 13 buckets (8 to 32768 tokens per rank) and store complete
tactics, including the strategy and pull-buffer fields. Each table serves
only the shape it was measured on: the K256 table H7168/I3072/E384/top-6/EP4
and the K128 table H2560/I640/E512/top-10/EP2. Other shapes and the
published-exact profile keep the legacy 8-bucket heuristic. A folded M256 N64
default then takes the token-tile width of 64, 72 or 80 that needs the
fewest tiles for the balanced rows per expert,
`max_tokens * top_k * EP / experts`; ties keep N64. One N72 or N80 task holds
an expert's 65-72 or 65-80 rows where N64 needs a second, nearly empty tile.
On H200, H2560/I640/E512/top-10/EP2 at 2048 tokens (80 rows per expert) runs
N80 at 0.85x the N64 time and at 1792 tokens N72 at 0.79x. Fewer tiles do not
always win: at 8192 tokens (320 rows per expert) N80 measured 1.006x. Equal
tile counts measured 3-15% slower.
Routing that spreads rows across a tile boundary can favor N72 even at equal
balanced tile counts (H7168/I3072/E384/top-6/EP4 at 1024 and 2048 tokens:
0.88x and 0.93x), so the N72 and N80 tilings of the capacity's bucket default
join the candidates together with the selected table's tactics; tuning
therefore always measures the default. NV candidates and NV cache provenance
exclude these MXFP4 defaults. NV instead adds the N72/N80 tilings of its
reference default for the capacity bucket (NV tuning version v3) when that
default is a folded N64 tile; other shapes keep them only where they are
legal. A scale-ring default is tiled on its lockstep (sf0) core: the
two-slot ring needs four AB stages, which N72/N80 tiles do not fit, so
H7168/I3072/E384/EP4 NV tuning gains these tilings above 256 tokens. There
the sf0 N72 tiling measured 0.89x the scale-ring default
at 1024 tokens and 0.92x the NV default at 2048 tokens. The NV reference
defaults without the scale ring (every bucket but 512 and 1024 tokens) take
the same row rule as MXFP4. Against their N64 tiles that measured 0.61x at
1152 tokens (N72), 0.87x at 1280 (N80), 0.75x at 2304 (N72), 0.94x at 2560
(N80), 0.87x at 4608 (N72), 0.95x at 5120 (N80), and 0.98x, 0.94x and 0.94x
at 8192, 16384 and 32768 tokens (N80); capacities with equal tile counts,
such as 2048 and 4096 tokens, keep N64. The tail-pair candidates are still
derived from the legacy table.

`_FUSED_DEFAULTS` has three more tables, selected in November 2026 in 8 x H200
serving runs (they are registered under the block-permutation profile), for
Qwen3.8 (2560 / 640 / 512 experts / top-10), DeepSeek-V4-Pro (7168 / 3072 /
384 / top-6) and DeepSeek-V4-Flash (4096 / 2048 / 256 / top-6) at 8 ranks.
They yield to the shared FP4 defaults: a workspace in a bucket those serve
(DeepSeek-V4-Pro at 8 ranks: 65..128 tokens) takes the shared entry, for MXFP4
and NVFP4.
Their keys are the workspace capacities they ran at, not the token buckets: a
workspace takes the entry of the smallest key at or above its capacity, and
`MoEEpMegaLayer.default_workspace_capacities` returns the keys. A capacity
above the largest key (512 for DeepSeek-V4-Pro, 8192 for the other two) takes
that key's entry; the entries were tuned at the keys, not above them. NVFP4
takes the same entries with lockstep scales (`NVFP4_EP8_OVERRIDES` lists the
differences) at `nvfp4_kperm=64`, its default; with another K order it does
not take them and `default_workspace_capacities` returns `None`. NV autotuning
does not measure them, so a winner it caches replaces them.
The DeepSeek-V4-Pro 512 entry sets `compact_pull_buffer`, and NVFP4 sets
`nvfp4_lut_replicas` to 1 in the three DeepSeek-V4-Pro entries (H200 kernel
timing in December 2026, same output bytes).

NVFP4 uses one LUT replica at capacities 32, 48, 160, and 8192 for Qwen3.8
and at capacities 8, 32, 48, and 128 for DeepSeek-V4-Flash. Both models use
two replicas at capacity 1024. At capacity 8192, DeepSeek-V4-Flash uses
the compact pull buffer and four LUT replicas.

With `dedup_dispatch` (the Qwen3.8 8192 entry, and any tactic that names it)
the MXFP4 / NVFP4 kernels interleave an expert's pool rows across the source
ranks (stripe width 1), build the route table on all dispatch warps and store
the scale words lane-parallel (same output bytes); the INT4 kernels keep the
serial form.

Online `knobs="auto"` and offline `flashinfer.moe_ep.tune` use the same
`hopper_mxfp4_candidates` list. The default public scorer takes
three warmups and ten synchronized `perf_counter` samples, scores each rank
by its median and takes the maximum across ranks. `knobs=None` consults the
cache, then the routing/token-bucket heuristic, without timing. An explicit
complete tactic bypasses both.

The winner is cached for the candidates measured, including a supplied subset
or a reordered list. For smoke tests, set `FLASHINFER_MOE_EP_KNOB_CACHE=off`
or use a separate cache file to preserve existing results. MXFP4 cache matching binds
device/architecture/SM count, precision, EP size, shape, top-k, clamp, routing
profile, format/protocol version, executable candidates and a stable cache
namespace. Historical measurement reports are not loaded at runtime. Token
capacity uses an exact bucket when available, otherwise the smallest larger
bucket, otherwise the largest smaller bucket. The per-candidate eligibility
policy is part of provenance, so widening candidate eligibility causes old
entries to miss and the next explicit tune to consider the expanded list.

### Three-precision measurements (2026-09-21)

These measurements used reviewed source tree
`5f216e4aff2beb1b679178706e574d068ae81de8`, based on main
`6870e3fff46b1e768ad423ea48d286e6f3e250fe`. The integration at commit
`5a22cbfe40eee83aeff6c64bc65873e4eaf39201`, based on main
`621fd46e1497a609693d6532ed56325a4d2ce8b2`, retained byte-identical SM90 kernel
implementation files under `src/` and the same 39 ordered candidate lists for
this workload (13 token counts times three precisions). Subsequent review fixes
consolidate the LDSM/conversion helpers, keep MXFP4 FC1 chunking independent
of the FP8 environment override, and fence converted A registers before WGMMA.
The fence fix advances the implementation version so earlier tuning records
miss the cache. The full 13-point performance campaign was not repeated after
these changes; this table retains the original measured source above.

**Workload and selection.** Four H200 GPUs, EP4, H7168/I3072/E384, top-k 6,
clamp 10, dense BF16 inputs, block-permutation routing and the benchmark's
deterministic seeds. At each token count, each precision was selected from
its existing 38-entry normal list by maximum-rank median compute time among
candidates passing output checks. The full requested/effective winning
tactic was then replayed in six fresh processes. Search samples do not enter
the results. This is a bounded-list comparison, not an exhaustive sweep of
all legal tactics or an isolated optimization A/B.

**Timing.** Direct CUDA events, 10 warmups, 50 iterations, 5-second cooldown,
32 assigned CPUs and OMP=4. All three precisions for a token count used the
same physical node, with order reversed between rounds. Requested clock/power
settings were 1830 MHz/700 W; actual clocks sometimes dipped and telemetry
was retained. Token points were distributed across nodes with driver versions
595.58.03 and 615.71.09. Comparisons between precisions are within a token
point; the table does not assume identical sustained clocks across nodes.

Compute times native `backend.compute` on prestaged inputs, including
TopkReduce. Its statistic is the median of six rounds of the maximum of four
rank medians. E2E times native `layer.forward` and follows the benchmark CSV's
mean-of-rank-medians convention, then takes the median of six rounds. Weight
preprocessing is outside both timed regions. These aggregation rules differ;
an E2E row is not a maximum-rank statistic.

**Compute latency (µs).**

| Tokens/rank | FP8 blockwise | FP8 per-tensor | MXFP4 |
|---:|---:|---:|---:|
| 8 | 736.808 | 729.936 | 480.776 |
| 16 | 1078.328 | 1068.216 | 671.664 |
| 32 | 1344.160 | 1334.128 | 835.704 |
| 64 | 1480.016 | 1470.448 | 921.112 |
| 128 | 1541.272 | 1523.408 | 949.424 |
| 256 | 1582.560 | 1555.040 | 1047.360 |
| 512 | 1689.112 | 1625.584 | 1275.464 |
| 1024 | 1778.672 | 1729.112 | 1714.552 |
| 2048 | 2618.920 | 2237.216 | 2940.992 |
| 4096 | 4552.544 | 3662.144 | 5241.432 |
| 8192 | 8377.560 | 6688.640 | 9909.984 |
| 16384 | 16015.416 | 12622.952 | 19241.640 |
| 32768 | 31320.056 | 24693.808 | 38676.664 |

**End-to-end latency (µs).**

| Tokens/rank | FP8 blockwise | FP8 per-tensor | MXFP4 |
|---:|---:|---:|---:|
| 8 | 922.662 | 834.536 | 630.274 |
| 16 | 1264.956 | 1170.370 | 816.756 |
| 32 | 1529.176 | 1438.892 | 983.286 |
| 64 | 1675.062 | 1576.062 | 1081.408 |
| 128 | 1730.764 | 1631.078 | 1103.444 |
| 256 | 1758.928 | 1667.904 | 1201.290 |
| 512 | 1879.246 | 1730.584 | 1423.088 |
| 1024 | 1979.900 | 1837.530 | 1859.116 |
| 2048 | 2825.442 | 2331.908 | 3063.600 |
| 4096 | 4860.190 | 3817.610 | 5530.876 |
| 8192 | 9012.780 | 6992.558 | 10450.548 |
| 16384 | 17391.874 | 13377.760 | 20432.704 |
| 32768 | 34411.570 | 26254.312 | 40590.652 |

MXFP4 has lower compute and E2E latency at T8 through T512 in this workload.
At T1024, compute is close to FP8 per-tensor while MXFP4 E2E is higher than
per-tensor. At T2048 through T32768, both FP8 modes are faster. These are
precision/backend comparisons; they do not measure a same-precision
before/after gain.

**Selected MXFP4 tactics.** The table highlights the schedule fields; exact
replay also requires the communication and publication controls in the
complete requested tactic.

| Tokens/rank | MMA M,N,K | Cluster M,N,K | Group | Stages | Tail pairs | N8 tail | FC1 ready |
|---:|:---|:---|---:|---:|:---:|:---:|:---|
| 8 | 256,16,256 | 2,1,1 | 132 | 1 | False | False | tile |
| 16 | 256,16,256 | 2,1,1 | 512 | 1 | False | False | tile |
| 32 | 256,16,256 | 2,1,1 | 512 | 2 | False | False | tile |
| 64 | 256,16,256 | 2,1,1 | 132 | 1 | False | False | tile |
| 128 | 256,16,256 | 2,1,1 | 132 | 1 | False | False | tile |
| 256 | 256,32,128 | 1,1,1 | 330 | 1 | False | False | tile |
| 512 | 256,64,256 | 2,1,1 | 512 | 1 | False | True | k256 |
| 1024 | 256,64,256 | 2,1,1 | 512 | 1 | False | True | k256 |
| 2048 | 256,64,256 | 1,2,1 | 512 | 1 | True | True | tile |
| 4096 | 256,64,256 | 1,2,1 | 512 | 1 | True | True | tile |
| 8192 | 256,64,256 | 1,2,1 | 528 | 1 | True | True | tile |
| 16384 | 256,64,256 | 1,2,1 | 528 | 1 | True | True | tile |
| 32768 | 256,64,256 | 1,2,1 | 512 | 1 | True | False | tile |

### 1x128 hybrid h scales (`fc2_act_scale_k=128`, 2026-10-27)

The MXFP4 / NVFP4 x FP8 path quantizes the FC1 output (h, FC2's A operand)
with one FP32 scale per routed row and block of channels. With
`fc2_act_scale_k` unset, the backend and shim configs pick it per shape
(`default_fp4_fc2_act_scale_k`): 128, one scale per 128 channels as FP8
blockwise does, for 384 experts / top-6 (tuned there, 2026-11-28), and the
original 64-channel block elsewhere (Qwen3.8 Flash Next measured 1-4% slower
with 128). INT4 follows the same rule since 2026-12-01. With 128, the two FC1
epilogue warpgroups fold each other's amax, and FC2 sums both K64 halves of
each K128 in one WGMMA accumulator and promotes once instead of twice. Where
registers allow (folded producer warps, or N16 tiles), the second half's FP4
conversion overlaps the first half's WGMMA; the unfolded layout runs at 128
registers, where that overlap spilled from N32 up (ptxas `-v`: 28 B at K128,
52 B at K256), so it waits for the first half instead. A block is
the output of one M=256 task tile, so it needs swap-AB M=256 without
ping-pong; every current MXFP4 and NVFP4 default tactic qualifies. Autotune
(`knobs="auto"`) and the heuristic fallback consider only those tactics, and
1x128 winners are cached under their own tuning identity (1x64 entries keep
theirs). Manual geometry without a tile defaults to M=256 for 1x128.

The block size changes numerics. On synthetic data (the
benchmark's BF16 randn/sqrt(K) weights quantized to MXFP4, per-token FP8
input, clamp 10, H2048/I1024, 512 tokens) the FC2 output error against an
unquantized h grows from 2.09% to 2.26% relative L2 (+8%); with 1% of the h
channels scaled 20x, from 1.09% to 1.26% (+15%). At the A/B shape below, the
128 and 64 outputs differ by 2.11-2.14% relative L2 for every bucket, rank
and format. Model-level accuracy has not been measured.

Same-node A/B on four H200 GPUs at 1980 MHz, EP4, H7168/I3072/E384, top-k 6,
clamp 10, block-permutation routing and dense inputs. Both arms use the
bucket's default tactic and differ only in `fc2_act_scale_k`; the benchmark
checked the compiled kernel's h block for each arm. Compute is MegaMoE plus
top-k reduction: 10 warmups, 50 iterations, 5-second cooldown, maximum of
the four rank medians, four rounds in alternating order. Latency is the
median over rounds; the change is the median of the per-round 128/64 ratios,
with their range:

| Tokens/rank | MX tile M,N,K | MXFP4 64 (µs) | MXFP4 128 (µs) | Change [range] | NVFP4 64 (µs) | NVFP4 128 (µs) | Change [range] |
|---:|:---|---:|---:|:---|---:|---:|:---|
| 32 | 256,16,256 | 795.1 | 789.7 | -0.7% [-0.8, -0.5] | 825.3 | 822.8 | -0.3% [-0.4, -0.0] |
| 256 | 256,32,128 | 1002.1 | 995.8 | -0.6% [-0.9, -0.5] | 1029.5 | 1023.1 | -0.6% [-0.7, -0.5] |
| 512 | 256,64,256 | 1271.6 | 1207.3 | -5.2% [-6.7, -3.7] | 1281.2 | 1240.3 | -3.8% [-8.0, -1.3] |
| 1024 | 256,64,256 | 1686.1 | 1597.4 | -5.1% [-6.1, -4.3] | 1625.2 | 1571.8 | -3.2% [-3.4, -2.5] |
| 2048 | 256,64,256 | 2948.8 | 2863.1 | -3.0% [-4.6, -1.0] | 2832.4 | 2705.6 | -4.4% [-5.0, -3.6] |
| 4096 | 256,64,256 | 5419.1 | 5188.2 | -4.3% [-4.4, -2.7] | 5145.6 | 4989.9 | -3.1% [-3.3, -2.4] |
| 8192 | 256,64,256 | 10155.2 | 9705.2 | -4.4% [-5.0, -3.4] | 9778.8 | 9381.3 | -4.1% [-4.1, -3.4] |

NVFP4 uses the same tiles except 256,32,256 at T256. With N64 FC2 tiles
(T512 and above) every round favored 128, by 1-8%, consistent with FC2
draining the WGMMA pipeline once per K128 instead of twice. At N16 and N32
(T32, T256) the gain is under 1%. Before the unfolded layout stopped
overlapping, T256 was 1.1% (MXFP4) and 0.8% (NVFP4) slower with 128 in every
round. The T32 / T2048 / T8192 rows, the T512 / T1024 / T4096 rows and the
T256 row come from three sessions on the same node.

### Folded producer warps and token tile N at small capacities (2026-10-28)

The defaults below T512 use the unfolded layout (one to four dispatch warps,
128 registers per thread because setmaxnreg is not applied there) with N16
or N32 tiles; T512 and above fold the producer warps (168 entry registers,
setmaxnreg effective) with N64. A sweep checked whether folding, and the
larger N its register budget allows, helps the small capacities. Each arm
kept the bucket's default tactic, then set one dispatch warp, folded producer
warps (with early FC1 publication and no store offload) and N16, N32 or N64;
N8 tails and K256 readiness were turned off where N is not 64. Four H200
GPUs at 1980 MHz, EP4, H7168/I3072/E384, top-k 6, block-permutation routing,
`fc2_act_scale_k=128`, four alternating rounds; the change is the median of
the per-round ratios against the default tactic (every arm's output matched
the default bitwise; the N64 arm at T512 and above is the default tactic, an
A/A control within 0.4%):

| Tokens/rank | Default | MX fold N16 | MX fold N32 | MX fold N64 | NV fold N16 | NV fold N32 | NV fold N64 |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 32 | N16, unfolded | +1.5% | +8.4% | +30.4% | +1.7% | +6.6% | +25.2% |
| 128 | N16, unfolded | +1.2% | +5.8% | +28.5% | +1.4% | +5.7% | +24.2% |
| 256 | N32, unfolded | +34.5% | -2.3% | +19.6% | +30.4% | +0.8% | +17.1% |
| 512 | N64, folded | +53.8% | +8.8% | -0.1% | +50.1% | +11.1% | +0.4% |
| 1024 | N64, folded | +102.4% | +35.0% | -0.1% | +101.9% | +41.6% | +0.3% |
| 2048 | N64, folded | +117.4% | +37.8% | -0.1% | +115.3% | +33.4% | +0.0% |

The best N follows the routed tokens per expert (about 2 at T32, 8 at T128,
16 at T256): a larger N only adds padded MMA work, so the folded register
budget does not pay below T512, and folding at the default N costs 1-2% at
T32 and T128. The one gain, MXFP4 T256 folded N32 (-2.3%, K128), comes from
the 1x128 FC2 conversion overlap that only the folded layout keeps; the
heuristic table is unchanged.

### Shared FP4 / INT4 defaults for two more shapes (2026-12-01)

Shapes without a measured MXFP4 table (and outside the NVFP4 reference
profile) fall back to the legacy 8-bucket heuristic, whose tile for an
H2560 or H7168 EP8 shape was never measured there. A sweep of the
h-block-legal base union at those shapes, followed by paired replication,
found three bucket overrides that win on all three formats. They live in
`mxfp4_optimization._SHARED_FP4_DEFAULTS` and are consulted after the
format's own measured default (MXFP4 table, NVFP4 profile) and before the
legacy heuristic (INT4: before the first search candidate). Each tactic is
already in every format's candidate domain, so tuning-cache identities are
unchanged and a cached winner still takes precedence.

H200 GPUs (EP8 on one 8-GPU node, EP4 on four GPUs of another),
block-permutation routing, clamp 10, top-k reduction included; 10 warmups,
50 iterations, maximum of the rank medians, three rounds in alternating
order. Latency is the median over rounds; the change is the median of the
per-round new/legacy ratios (all rounds within 2.5% of it). EP8 used the
shape's default `fc2_act_scale_k=128`, EP4 64. Legacy tactics:
EP8 T128 256,16,256 / cluster 2x1x1 / static; EP4 256,32,128 unfolded, two
dispatch warps.

| Shape | Tokens/rank | New tactic | NVFP4 (µs) | MXFP4 (µs) | INT4 (µs) |
|:---|---:|:---|:---|:---|:---|
| H7168/I3072/E384/top-6 EP8 | 32 | 256,32,128 (not used) | 518.9 → 538.7 (+3.8%) | 486.8 → 517.9 (+6.3%) | 522.0 → 568.3 (+8.9%) |
| | 64 | 256,32,128 (not used) | 525.9 → 545.5 (+3.7%) | 500.8 → 527.8 (+5.4%) | 534.1 → 574.6 (+7.5%) |
| | **128** | **256,32,128** | 684.5 → 556.2 (-18.7%) | 640.9 → 535.6 (-16.7%) | 709.8 → 584.9 (-17.6%) |
| | 256 | 256,32,128 (= legacy) | 795.0 → 795.6 (+0.1%) | 774.3 → 772.6 (-0.2%) | 867.9 → 867.5 (-0.1%) |
| H2560/I640/E512/top-10 EP4 | **8** | **256,16,128** | 109.6 → 105.7 (-3.5%) | 107.2 → 104.4 (-3.4%) | 110.7 → 106.9 (-3.5%) |
| | **16** | **256,16,128** | 142.1 → 134.8 (-5.1%) | 137.6 → 129.2 (-6.5%) | 146.9 → 139.5 (-5.1%) |
| | **32** | **256,16,128** | 155.5 → 148.4 (-4.5%) | 154.2 → 144.8 (-6.1%) | 161.8 → 151.9 (-6.0%) |
| | **64** | **256,16,128** | 165.7 → 158.1 (-4.7%) | 160.7 → 153.3 (-4.6%) | 171.0 → 164.3 (-4.0%) |
| | **128** | **256,16,128** | 171.4 → 164.6 (-4.0%) | 165.3 → 155.8 (-5.6%) | 175.7 → 167.9 (-4.5%) |
| | 256 | 256,16,128 (not used) | 177.4 → 245.2 (+38.2%) | 176.2 → 240.6 (+36.2%) | 184.2 → 263.8 (+43.2%) |
| | 256 | folded 256,64,128 (not used) | 180.7 → 228.8 (+26.7%) | 174.9 → 214.6 (+22.7%) | 185.2 → 226.2 (+22.1%) |
| | **512** | **folded 256,64,128** | 287.0 → 261.3 (-9.0%) | 280.4 → 252.1 (-10.1%) | 298.2 → 258.0 (-13.4%) |
| | 1024 | folded 256,64,128 (not used) | 418.4 → 425.0 (+1.8%) | 407.6 → 418.6 (+2.7%) | 438.3 → 425.4 (-3.0%) |

Bold rows are the overrides. The unfolded tactics use cluster 1x1x1, group
hint 330, one scheduler stage, two dispatch warps, FC1 store offload and
atomic-counter load balance; the folded one is the K128 folded N64 tactic of
the H2560 EP2 table at group hint 264. At EP8 T128 the legacy K256 N16 tile
with a 2x1x1 cluster is the outlier: its neighbours T32/T64 keep it and are
faster with it. At EP4 the N16 tile pays while routed rows per expert stay
below the N32 tile (about 10 at T128); at T256 it doubles the tile count.
The h block was A/B'd at these shapes with identical tactics. For
H7168/E384/top-6, 1x128 was neutral (within 1.2%) up to T128 and 0.3-4.2%
faster from T512 up at both EP4 and EP8 on all three formats, so INT4 now
takes the same E384/top-6 default of 128 as NVFP4 and MXFP4 (its K128
reference reproduces the kernel bitwise on M256 tiles). For
H2560/E512/top-10, 128 was 0.6-3.6% slower at EP8 T2048/T8192 and within 2%
either way at EP4, so 64 stays. No h128-legal tile beat these defaults.

### Reproducing tuning and direct benchmark runs

From an installed checkout, select a fresh cache path and populate it with
the supported public MXFP4 tuner:

```bash
export FLASHINFER_MOE_EP_KNOB_CACHE=/tmp/mxfp4-tuning-cache.json
torchrun --standalone --nproc_per_node=4 -m flashinfer.moe_ep.tune \
  --dtype sm90_mxfp4 --routing-profile block_permutation_v1 \
  --hidden 7168 --intermediate 3072 --num-experts 384 --topk 6 \
  --max-tokens 8 16 32 64 128 256 512 1024 2048 4096 8192 16384 32768 \
  --gate-up-clamp 10 --warmup-iters 3 --timed-iters 10 --seed 0
```

Use a new filename if that path already contains results. Omit `--live-tokens`
so each capacity is measured at its full token count; the persistent cache
has no independent live-token axis. Retain the same cache environment variable
for the benchmark:

```bash
OMP_NUM_THREADS=4 torchrun --standalone --nproc_per_node=4 \
  benchmarks/moe_ep/backends/mega/kernel/sm90/bench_moe_ep_sm90_mega.py \
  --backend sm90_fp8_mxfp4_bf16_pull_cutedsl --scale-mode mxfp4_hybrid \
  --mxfp4-tactic-source cache_or_heuristic \
  --hidden 7168 --intermediate 3072 --num-experts 384 --top-k 6 \
  --tokens 8,16,32,64,128,256,512,1024,2048,4096,8192,16384,32768 \
  --gate-up-clamp 10 --routing-mode block_permutation --no-sparse-data \
  --warmup 10 --iters 50 --cooldown-s 5 --output-csv mxfp4-benchmark.csv
```

Check the `runtime_tactic` JSON column: it contains the effective configuration;
a cache miss uses the heuristic. For example, extract the T2048 configuration
and replay it with the same workload and timing flags:

```bash
mxfp4_tactic=$(python - <<'PYCODE'
import csv
with open("mxfp4-benchmark.csv", newline="") as stream:
    row = next(row for row in csv.DictReader(stream)
               if row["tokens_per_rank"] == "2048" and row["status"] == "pass")
print(row["runtime_tactic"])
PYCODE
)
OMP_NUM_THREADS=4 torchrun --standalone --nproc_per_node=4 \
  benchmarks/moe_ep/backends/mega/kernel/sm90/bench_moe_ep_sm90_mega.py \
  --backend sm90_fp8_mxfp4_bf16_pull_cutedsl --scale-mode mxfp4_hybrid \
  --mxfp4-knobs-json "$mxfp4_tactic" \
  --hidden 7168 --intermediate 3072 --num-experts 384 --top-k 6 --tokens 2048 \
  --gate-up-clamp 10 --routing-mode block_permutation --no-sparse-data \
  --warmup 10 --iters 50 --cooldown-s 5 --output-csv mxfp4-replay.csv
```

FP8 uses `--fp8-knobs-json` with its own complete `runtime_tactic` object.
Manual tactic flags cannot be combined with JSON replay. Use a CSV reader
when extracting records: the JSON field contains quoted commas.

The benchmark preserves the original FP8 CSV prefix and its statistics.
`compute_max_rank_median_us` reports the maximum rank median separately;
`routing_mode`, `routing_profile`, `routing_seed` and `compute_launch_mode`
identify the workload. Configuration is recorded once in `runtime_tactic`.
Compilation is absorbed by warmup; no separate cold-call timing is collected.
The public tuner's synchronized host-clock score is different from the
event-based selection used for the table. These commands reproduce public
tuning and direct benchmark runs; reproducing the table's selection and
six-process aggregation requires the archived campaign driver and its complete
tactics. Do not treat one cache-or-heuristic run as that full campaign.

For controlled comparisons, hold shape, routing, data, timed regions and
complete tactics fixed, then run the six formal processes independently of
selection. Record source identity and actual clocks with the samples.


## NVFP4

The K16/E4M3 NVFP4 specialization lives under `flashinfer/moe_ep/shims/sm90/cutedsl_megamoe/`, with a
separate backend and compilation identity. Its implementation, numerical
contract and validation commands are documented in
[moe_ep_sm90_nvfp4.md](../../../../../docs/design_docs/moe_ep_sm90_nvfp4.md).
Current MXFP4 measurements in this document are not NVFP4 measurements.
