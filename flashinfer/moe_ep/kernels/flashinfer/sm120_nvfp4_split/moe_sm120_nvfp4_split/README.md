# SM120 NVFP4 x NVFP4 Split MegaMoE

This package implements the SM120 split MegaMoE path with packed E2M1
NVFP4 weights and activations, per-16 E4M3 scale factors, FP32 accumulation,
and BF16 output.

The execution pipeline has three phases:

1. `kernel_dispatch_fc1.py` dispatches routed NVFP4 activation rows, executes
   FC1, applies `fc1_alpha`, SwiGLU and the selected top-k weight, then
   requantizes the result to block-16 NVFP4.
2. `kernel_fc2_combine.py` consumes FC1 ready bundles, executes FC2, applies
   `fc2_alpha`, converts to BF16, and writes each routed partial output back to
   its source rank.
3. `kernel_combine_reduce.py` reduces the top-k BF16 partial outputs.

K1 and K2 execute concurrently in disjoint Green Contexts. K1 publishes FC1
output ready state bundle-by-bundle, so K2 can start before K1 finishes the
whole expert pool. Same-NUMA EP uses direct P2P activation pull and direct
peer-store combine. Cross-NUMA EP keeps local peers on P2P and sends only
cross-NUMA dispatch and return traffic through NCCL GIN. P2P allocations and peer mappings use NCCL LSA; no NVSHMEM initialization, allocator, host library or device bitcode is required.

## Data contract

- Activation and FC1/FC2 weights: packed `torch.float4_e2m1fn_x2` (two logical
  E2M1 elements per byte).
- Activation and weight scales: one `torch.float8_e4m3fn` value per 16 K
  elements.
- FC1 handoff: packed E2M1 data plus per-16 E4M3 scales.
- Accumulator: FP32; final partial and reduced output: BF16.
- `hidden` must be divisible by 32 and `intermediate` by 64.

The numerical order is:

```text
K1: FP32 accumulator -> fc1_alpha -> SwiGLU -> top-k weight
    -> per-16 E4M3 scale + packed E2M1
K2: FP32 accumulator -> fc2_alpha -> BF16 -> source-rank output
K3: BF16 top-k reduction
```

`fc1_alpha`, `fc2_alpha`, and `fc1_norm_const` are explicit per-expert inputs.
They are part of the NVFP4 numerical contract and must not be folded into a
different stage without updating the reference implementation.

## Runtime environment

- Python 3.12, `nvidia-cutlass-dsl==4.6.0`, SM120 GPUs.
- NCCL `nvidia-nccl-cu13==2.32.3`; the packaged device and host bridge
  artifacts are version/hash checked and fail closed on mismatch.
- CUDA toolkit 13.x for the bridge, a compatible driver and an RDMA/GDR stack
  for cross-NUMA GIN. Same-NUMA traffic uses NCCL LSA peer mappings.
- The dependency-removal qualification uses official `torch==2.8.0+cu128`
  and its CUDA 12.8 dependencies. The local low-precision DLPack adapter
  preserves packed FP4/FP8 storage without requiring a newer Torch export.
  Some newer vendor Torch builds themselves link NVSHMEM; using such a
  build does not make the process NVSHMEM-free even though MegaMoE does not
  call it. Use the qualified isolated environment for a dependency-free process.

For every supported positive token count, network dispatch and return use
GIN. There is no exact-token whitelist and no runtime NVSHMEM fallback.
Same-NUMA EP4 uses P2P and does not need network transfers. Inputs outside
measured ranges still require memory-capacity and correctness qualification;
policy coverage does not imply exhaustive GPU testing. T=0 is rejected.

The P2P arena is sized from the input shape. Additional GIN workspaces are
registered separately. `MEGAMOE_SYMMETRIC_BYTES` may enlarge the P2P arena,
but a value below the calculated requirement is rejected.

## Run

From the repository root, run the validated DSV4-flash EP4 correctness case:
DSV4-flash requires `--gate_up_clamp 10.0`; omitting it disables the clamp.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export MEGA_STRICT_TORCH_REF=1

torchrun --standalone --nproc_per_node=4 \
  -m moe_sm120_nvfp4_split.mega_runner \
  --num_tokens_per_rank 2048 \
  --num_topk 6 \
  --num_total_experts 256 \
  --hidden 4096 \
  --intermediate 4096 \
  --gate_up_clamp 10.0 \
  --data_parallel_size 1 \
  --tensor_parallel_size 1 \
  --route_distribution balanced \
  --enable_static_expert_shape \
  --comm_backend p2p_direct \
  --split_launch green_graph
```

Run the same specialization as a CUDA-event benchmark:

```bash
torchrun --standalone --nproc_per_node=4 \
  -m moe_sm120_nvfp4_split.mega_runner \
  --num_tokens_per_rank 2048 \
  --num_topk 6 \
  --num_total_experts 256 \
  --hidden 4096 \
  --intermediate 4096 \
  --gate_up_clamp 10.0 \
  --data_parallel_size 1 \
  --tensor_parallel_size 1 \
  --route_distribution balanced \
  --enable_static_expert_shape \
  --comm_backend p2p_direct \
  --split_launch green_graph \
  --perf_run --skip_ref_check --use_cuda_events \
  --perf_warmup 50 --perf_iters 200
```

`run_mega_tests.sh` covers EP4 P2P reference cases. `run_hybrid_tests.sh`
covers EP8 route distributions plus dynamic/static 100-replay transport
checks.

## Decode transport options

Resolved after every other selection layer by
`heuristic.select_transport_overlay` (API and runner; explicit value > tuned
table knob > default rule) and part of the kernel config / cache key:

- `push_dispatch` (default: one host, EP <= 8, up to 64 tokens per rank;
  `--push_dispatch on|off`, `MEGA_SPLIT_PUSH_DISPATCH=0|1`, table knob).
  PCIe peer reads are slow, so right after the reset barrier (at K1 entry
  where it is elided, see below) every source K1 writes the activation, scale
  and top-k weight rows of each token routed to a same-NUMA peer into that peer's local shadow of the source's inputs
  (posted 8-byte peer stores) and the owner's token-strided pull reads its
  shadows. The reset barrier (where elided: the K2 finalizer barrier that
  ended the previous call) orders a source's writes after the owner's pull
  of the previous call, the dispatch barrier orders them before this call's
  pull. Callers allocate the shadows: `world * stride` symmetric bytes placed
  directly after the input span (activation, scales, top-k ids, top-k
  weights), where `stride` is the page-aligned span size, so source `s`'s
  shadow starts at `activation + (s + 1) * stride`; then set
  `k1.token_comm.push = token_comm.PushDispatchConfig(stride, peers, peer_mask)`
  before compiling K1 (`peers`: the same-NUMA ranks of the dispatch barrier).
  `gin_bridge.p2p_capacity(..., push_shadow=True)` sizes the arena for it.
- `k1_t0_prefetch` (K tiles; default: the whole tile wherever push dispatch
  is on; `--k1_t0_prefetch N`, `MEGA_SPLIT_K1_T0_PREFETCH`, table knob): the
  dispatch publishes each (expert, token tile) block at its static
  expert-major position of the K1 ready queue, so the position a K1 scheduler
  warp claims at kernel entry names the weight tile it most likely runs
  first; the warp prefetches that tile and its scale atoms into L2 while the
  reset barrier, push and dispatch barrier run. Without push dispatch the
  static order makes K1 wait on slow pulls, so it follows push.
- `xnuma_pack` (p2p_split; default EP16 from 64 tokens per rank;
  `--xnuma_pack on|off`, `MEGAMOE_XNUMA_PACK=0|1`, table knob): each sender
  CTA stages only the rows routed to its cross-NUMA owner (ballot scan in
  token order) and puts those plus a `map[token] -> packed row | weights |
  scales` block instead of the whole input span; the owner's pull reads the
  map for cross sources.
- `xnuma_chunks` (p2p_split chunked dispatch, "scheme A"; default
  `heuristic.select_xnuma_chunks`: gated anchors per EP and model signature
  on the 110-SM device, a call taking its nearest measured anchor's decision,
  bounded above by `XNUMA_CHUNKS_MAX_TOKENS` (EP8: 384 tokens per rank);
  `--xnuma_chunks G` with 0 = off, `MEGAMOE_XNUMA_CHUNKS=G`, table knob;
  replaces `xnuma_pack`): the sender
  runs one record CTA and G chunk CTAs per cross owner. The record CTA puts
  the record, `map[token] -> packed row | chunk << 24`, the rows per chunk
  and one aux row (scales | top-k weights) per routed row with its own commit
  (`dsig`), so K1 CTA 0 waits only for the records before the dispatch
  barrier. Chunk CTA c stages the rows whose smallest owner-local expert lies
  in expert range c (chunk(e) = e * G / E) and puts them with a commit per
  chunk (`csig`); `MEGAMOE_XNUMA_RECORD_FIRST_US=N` (W4A8 default 30, NVFP4
  default 0) makes chunk CTAs wait up to N us for their owner's record put,
  which in NVFP4 only delays K1's launch (K1 follows the whole sender kernel
  in stream order). The expert-major pull reads
  the map from the inbox and waits once per warp and (source, chunk) for a
  cross row's chunk, so same-NUMA rows and early chunks are pulled while
  later chunks are in flight. Phase stamps `sender_rec_out` and
  `k1_xchunk_last`; `MEGAMOE_XNUMA_CHUNK_WAIT_ALL=1` (diagnostic) restores the
  CTA-0 wait for every chunk. The per-chunk commit words sit 64 B apart: the
  GIN runtime keys its signal shadow table (linear probing) by the commit
  word address, and 32 consecutive words formed a probe cluster that
  slowed the forwarder's later commits by up to ~25 us. In NVFP4 decode the
  cross dispatch is rarely the head (half the row bytes; K1 also waits for
  the whole sender kernel), so the gate keeps it off at EP8 T16-T128 and
  turns it on where the routed rows dominate (DSv4.1 EP8 T512: -2.2 %).
  Above 384 tokens per rank at EP8 the span dispatch is kept: the chunked
  sender puts each cross owner only its routed rows, so skewed routes
  (power-law hot experts, owners without routes) offer the hot owners' NICs
  more than a line rate, while the span dispatch puts the same span to every
  cross owner. On the RoCE fabric the switch then ECN-marks and DCQCN cuts the
  senders' QP rates, which recover slowly: with chunks, single EP8 calls
  stalled for 10-110 ms (DSv4.1 power-law T512 10.6 ms, GLM-5.3 power-law
  T1024 and T4096, DSv4.1 T4096) against no such stall at T256 / T384, where
  the chunks still gain 0.4-1.8 % on DSv4.1 (W4A8 has the same bound at 256:
  its rows are twice the bytes). Phase stamps `sender_rec_built` /
  `sender_rec_put` / `sender_chunk_put` mark the sender steps and
  `k1_xwait_in` / `x_arrive_first` / `x_arrive_last` when K1 CTA 0 starts
  waiting and sees the first / last cross record; `MEGAMOE_XNUMA_DIAG_ARRIVAL=1`
  (diagnostic) makes each record CTA also wait for its peer's record.
- Flagged records (`XnumaLayout.rflags`, p2p_split chunked or span dispatch,
  not pack; `MEGAMOE_XNUMA_RECORD_FLAGS=0|1`, default
  `heuristic.select_xnuma_record_flags`: EP8 128..256 tokens per rank, plus
  GLM-5.3 T64): the record goes as a plain put without the strong commit
  signal (an RDMA atomic executed after the write). Every 8-byte word is
  `epoch_lo32 << 32 | payload` (the NIC places an aligned 8-byte word
  atomically, the words of one put land in any order). Chunked: `offs[E + 1]
  | lists[R] (entry | expert << 24) | map[T] | rows per chunk | aux rows
  (NVFP4 scales | weights)`; K1 CTA 0 polls offs and lists, installs them and
  writes the plain counts + lists into the inbox for the forwarder, the pull
  polls the map and aux words it reads. Span: only `offs | lists`, the span
  put carries the dispatch commit, which K1 CTA 0 waits for next to the
  record words. Every 2^31 calls the sender rewrites its whole flagged region,
  so the 32-bit tag cannot alias. EP8 vs 7ec2bbfa: DSv4.1 T128 -1.3 % (span),
  T256 -1.7 % (chunks), GLM-5.3 T64 / T128 / T256 -1.0 / -0.6 / -1.2 % (span);
  T16 and DSv4.1 T64 within 0.4 % (off).

Default-on front path (`=0` restores the old form): `MEGA_SPLIT_FUSED_RESET`
issues the graph-owned replay reset as one fill kernel instead of a chain of
fill nodes; `MEGA_SPLIT_FENCED_PUBLISH` publishes a K1 ready tile with the one
GPU fence that precedes it and relaxed stores / counter adds. Opt-in:
`MEGA_SPLIT_LATE_FORWARDER_JOIN=1` joins the p2p_split forwarder after the K2
finalizer (measured neutral).

p2p_split prefill: with K2 tail reclaim, an N128 tile and at least 512 tokens
per rank the cross-NUMA forwarder is forked at graph start on K2's Green
Context (`heuristic.select_xnuma_early_forwarder`; `MEGAMOE_XNUMA_FWD_CTX=
k2|after_k1` overrides), so the returns overlap K1 instead of following it;
from 512 tokens per rank the forwarder and scatter copies keep four rows in
flight per CTA (`MEGAMOE_XNUMA_COPY_ROWS` overrides). The 110-SM EP8
p2p_split prefill anchors run K2 tail reclaim (and 64/46 from T2048) for
this. Diagnostics: `MEGA_SPLIT_DIAG_JITTER_US=N`
injects per-call 0..N us delays in K1 before the reset barrier and before the
pull; `MEGA_SPLIT_K1_STATIC_ORDER=1` gives the static queue order without the
prefetch; `MEGA_SPLIT_PHASE_STAMPS=1` records per-call `%globaltimer` stamps
(K1 entry, after the reset barrier, push, dispatch_prep, the p2p_split
cross-NUMA dispatch wait, dispatch barrier, pull, first/last K1 and K2 tile,
K1/K2 exit, p2p_split sender, forwarder puts and scatter, K2 finalizer
barriers) and prints per-rank medians in `--pr_timing` runs.

Rank-local combine (RLC) needs `numerical_contract="owner_bf16"` and works
with K2 tail reclaim (the drain shares the K2 queue and the device-scope
rank-local tile counters; the one-CTA finalizer replaces K2's own tail); only
the 12-warp K2 excludes it. Table anchors may carry `owner_bf16` knobs that
replace the anchor's knobs for owner_bf16 callers only (knob
`rank_local_combine` among them); `ordinary_topk` selections never change
through them (`tuned_table.for_contract`). The 110-SM DSv4.1 EP4 anchors
T2048/T4096/T8192 use RLC with a 64/46 K1/K2 split there (K2 is the long pole
on NVFP4: FP4 x FP4 K1 tiles are fast), and 5 K1 stages; the ordinary T2048 anchor uses 64/46 with 3 K2 stages.

Owner partials live in `combine_output[token, s]`, `s` = the token's first
top-k slot routed to that owner (owners have disjoint slot sets), so RLC fits
any EP size; K3 still sums owner partials in ascending owner order in FP32
with one BF16 cast (same bits as the former `[token, owner]` layout). Above
top-k EP ranks RLC is legal but never selected by default. p2p_split carries
RLC across NUMA nodes: sources skip cross-NUMA destinations when publishing
contributor counts / plans / epochs, and the owner's K1 CTA 0 derives them
from the xnuma record (slot bits ORed per (source, token), then popcount and
plan) before the dispatch barrier; the K2 contributor completing a cross-
source partial queues it for the xnuma forwarder (`--rank_local_combine on`,
opt-in). Forwarder-side owner combine (`--xnuma_owner_combine on|off`,
`MEGAMOE_XNUMA_OWNER_COMBINE`, default `heuristic.select_xnuma_owner_combine`
on gated 110-SM anchors, owner_bf16 contract only, K2 unchanged): the xnuma
forwarder sums each cross-NUMA source token's route rows in ascending slot
order in FP32 and returns one BF16 partial per (token, owner) instead of one
row per route; K3 (vectorized for p2p_split) forms the same-NUMA owners'
partials from their route rows with the same rounding, so the output equals
the RLC contract bit for bit.

Reset-barrier elision (`MEGA_SPLIT_ELIDE_RESET_BARRIER=1|0`, default on;
`=0` keeps the barrier): K1's replay-entry peer barrier orders a source's peer
writes of call n+1 (push shadows, route-list entries, dispatch counts) after
every owner's reads of call n and after the owner's graph-owned replay reset.
Where a K2
finalizer is built (K2 tail reclaim or dual N16 K2, i.e. the EP4 decode
presets) the finalizer already provides both: its first barrier is reached
only after K1 and K2 of the call drained on every rank, it clears the shared
dispatch counts itself before its second barrier, and the replay reset then
clears only rank-local regions. The barrier is therefore elided for
`p2p_direct` without rank-local combine, xnuma or gin and with a barrier mask
covering the whole world (`token_comm.reset_barrier_elided`); everything else
keeps it. `[reset barrier] elided=...` is printed at setup. Measured on EP4
DSv4.1/GLM5.3 T16-T128 (balanced and power-law, cold L2): -0.74 % geomean
p50, -0.2 to -1.8 % per route except GLM T16 balanced (+0.19 %); the barrier
itself mostly waited behind the t=0 weight prefetch's DRAM traffic.

Backend default for cross-NUMA worlds without `--comm_backend`: the 110-SM
table anchor's backend, else `p2p_split` up to 8192 tokens per rank and
`gin_hybrid` above (any device; EP16 always `p2p_split`). `gin_hybrid` needs
the CUDA 13.1 structured SM split (`runtime/driver_caps.py`,
`MEGAMOE_HYBRID_SM_SPLIT=0|1` forces the answer); without it table anchors
fall back to `p2p_split` and an explicit `--comm_backend gin_hybrid` fails.
Untabulated EP8 `p2p_split` decode shapes (<= 128 tokens per rank) get the
generic decode preset (`heuristic.generic_decode_knobs`;
`--generic_decode_preset off` / `MEGAMOE_GENERIC_DECODE_PRESET=0` disables
it).

`heuristic.check_launch_safety` (run by the overlay) rejects
`k2_launch_factor=2` with K2 tail reclaim off on an 8-warp K2 N16 tile, which
never finishes its first launch.

## Main-loop options (prefill N128, decode grouped publish)

`Sm120JitConfig.mainloop_opt` (benchmark env `MEGA_SPLIT_MAINLOOP_OPT`) is a
bitmask for the N128 (prefill) K1/K2 main loops; it is part of the compile
spec and cache key. `None` (default) lets `heuristic.select_mainloop_opt`
choose; an explicit value always wins and does not change the selected
kernel configuration. Decode tiles (N16/N32/N64) never read the bits.

- Bit 1: partial N128 token tiles skip their empty 32-token chunks (the
  compact N32/N64 main-loop variants). With bits 4/8, a token half without
  valid rows only waits on and releases the stages.
- Bit 4 / bit 8: K1 / K2 dual-N64 compute groups. Eight compute warps (two per
  SMSP) split the N128 token tile and share its A/B stages (packed SFB words
  per half). K1 runs 16 warps (compute 184 registers, other warpgroups 72),
  K2 12 warps (216 / 72).
- Bit 16: the K1 weight (A + SFA) pipeline gets the SMEM left after the
  selected token (B + SFB) depth (at most 5 stages).
- Bit 32: K2 stages its M64 x N128 BF16 output tile in SMEM (144-byte rows)
  and stores whole 128-byte token rows with 16-byte stores to the same
  destination rows (not with the GIN direct-staging path).
- Bit 64 (any K1 tile with the ready queue, the only bit decode kernels
  read): expert-grouped K1 publish. An expert with several token tiles has
  them published in aligned groups of 4 (trailing partial group merged, sizes
  4..7) once the group's last token tile is complete, M-tile major /
  token-tile minor, so the CTAs claiming consecutive queue positions read each
  FC1 weight tile together instead of re-streaming it once per token tile. A
  group counter per task tile is appended to `l1_arrival_count` (same replay
  reset). Experts with one token tile keep the per-tile publish. Under the t=0
  prefetch's static queue order a group takes its token tiles' static
  positions. With `weight_eviction_policy=evict_first`, the weight tiles of
  multi-tile experts (`moe_utils.hot_weight_tile`) load with the normal L2
  policy in K1 FC1 and both K2 kernels (`MEGA_SPLIT_HOT_WEIGHT_NORMAL=0`
  disables; no EP4 decode default runs evict_first today).
  Diagnostics (not in the cache key): `MEGA_SPLIT_K1_EXPERT_GROUP=<G>`,
  `MEGA_SPLIT_K1_EXPERT_NMAJOR=1` (token-tile-major order inside a group).

Default: 33 (1|32) whenever the K1 or K2 token tile is N128 on a p2p_direct
world of at most four EP ranks (`heuristic.PREFILL_MAINLOOP_OPT`); 64
(`heuristic.DECODE_MAINLOOP_OPT`) for decode with a K1 N16 tile at 65..128
tokens per rank on a single-NUMA p2p_direct world of at most four ranks (EP4:
DSv4.1 T128; power_law -2.5 / -1.4 %, balanced neutral; GLM5.3 runs K1 N32
there and lost up to 2 % with the bit, DSv4.1 T16/T64 neutral); 0
elsewhere. Gate on a 110-SM RTX Pro 5000 EP4 (new / incumbent / default,
balanced + power_law, seeds 9341 + 6197): DSv4.1 T1024/2048/4096 -8.1 %
geomean (-1.2 .. -14.3 %), GLM5.3 -2.3 % (power_law -1.5 .. -9.9 %,
balanced +0.0 .. +0.3 %). The dual-N64 groups (4/8) add < 1 % once K2's
stores are staged (K2 then waits on FC2 weights) and cost 3 % at DSv4.1
T1024; bit 16 is slower at the selected AB3 depth (its extra weight stream
competes with K2). Both stay opt-in.

## Production API and cache

Framework integrations should import `api.py`, not `mega_runner.py`:

1. Construct `MegaMoEProblemSpec`.
2. Call `select_compile_spec(...)` with topology and SM properties.
3. Cache by `MegaMoECompileSpec.cache_key`.
4. Build with `build_split_kernels(spec)` and allocate the returned local and
   symmetric workspace sizes.

The cache ABI includes the NVFP4 dtype/layout specialization. Do not reuse a
W4A8 or W8A8 compiled-kernel cache entry.

When `rank_local_combine` is enabled, supported layouts use source-predecoded
contributor slots, 128-bit contiguous-lane I/O, and a two-fragment register
pipeline in the existing compute warps. This is an implementation detail, not
an additional option. The original top-k accumulation order and completion
protocol are unchanged. The packed plan supports top-k up to eight; hidden
widths divisible by 2048 guarantee complete 512-channel reduction steps for
every publication group. Other layouts automatically retain the original
reducer without allocating a plan. Cache ABI 21 includes this workspace change.

`green_graph` is the default production launch mode. `sequential` remains only
for bring-up and debugging.

Green Graph binds K1/K2 through retained `CUkernel` handles with `func=NULL`
and an explicit Green Context. A non-null `CUfunction` would make CUDA ignore
the supplied context. The compiled libraries and launch attributes are retained
for the graph lifetime. K3 executes unchanged after the K1/K2 graph on its root
stream; the completion event includes K3 before the caller can reset the next
epoch. Physical probes verify disjoint SM ownership, not isolation of shared
L2, DRAM or PCIe bandwidth.

The current selector screens a frozen candidate catalog, evaluates fitted
costs, then applies qualified robustness gates. See `SELECTOR.md` for the
calibration domain and compatibility fallback. Queue bundle selection is part
of the complete configuration; explicit overrides still win. It is distinct
from FC1 descriptor readiness and token-back combine groups. The old ABI23
shape-specific Q8 rule is historical, not the current selection algorithm.
The current cache ABI is defined in `api.py`; it includes compiler-semantic
changes as well as device layout changes.
