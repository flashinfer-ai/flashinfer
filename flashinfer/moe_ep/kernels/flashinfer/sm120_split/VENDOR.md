# SM120 W4A8 Split Kernel Drop

This directory contains the SM120 MXFP4/MXFP8 split implementation at commit
`3aba43e7` (on top of `f6d20ba9` and previous drop `51c5e066` + `7ecf9b9f` + `e300da3d`).

The raw package is named `moe_sm120_mxfp4mxfp8_split`; its weight/activation
contract is MXFP4 E2M1 x MXFP8 E4M3 with E8M0 K32 scales.
The FI adapter is `flashinfer/moe_ep/shims/sm120/split_cutedsl/`.
Backends use its package exports rather than raw modules.

## 2026-12-29 Sync — Generic Prefill Defaults & Shared Tuning Space (`abc9b3fd` W4A8 / `cfc6d86b` W8A8)

- Synced `heuristic.py` and `tuning_space.py` for W4A8 (`hanyueh/sm120-mxfp4mxfp8-split`
  `abc9b3fd`) and W8A8 (`hanyueh/sm120-mxfp8-split` `cfc6d86b`):
  - **Generic untabulated prefill default (`heuristic.py`)**: selects `M=128` tiles with
    `rank_local_combine=True` (when `owner_bf16` permits) and topology-aware dispatch/chunk
    defaults for unseen prefill shapes.
  - **Expanded shared `tuning_space.py`**: adds `M=128`, `rank_local_combine`, `fused_tile_n`,
    `xnuma_chunks`, and `dispatch_warps` candidates to `flashinfer_candidates`.
  - **W4A8 `p2p_split` RLC parity (`shims/sm120/split_cutedsl/runtime.py`)**: ported W8A8's
    8-warp non-fused `p2p_split + rank_local_combine=True` wiring (`_split_compatible`,
    `any_rlc` on `_xnuma_region`, `kernel.xnuma_rlc`, `transport.set_rlc_counts`, and fused
    scatter+K3 with RLC).

## 2026-12-26 Sync — EP16 Decode/Prefill & General xnuma Optimizations (`b86c34de` W4A8)

- Synced standalone `hanyueh/sm120-mxfp4mxfp8-split` through `b86c34de` (`b1465f69` + `b86c34de`,
  `ABI 61`) while preserving all FlashInfer multi-bucket / multi-layer adaptations:
  - **B3 `fused_tile_n=32` & sender->B3 PDL (`megamoe_kernel.py`, `api.py`, `heuristic.py`,
    `runtime/green_context.py`, `transport/xnuma.py`)**: allows `fused_tile_n=32` (`fused_stages=3`)
    for small-T cross-domain decode, lifts `sender` into `NativeGreenContextGraph` with PDL
    `sender->k1` / `sender->fwd` edges, and emits early `griddepcontrol_launch_dependents()`.
  - **128-bit K1 landed-chunk mask & topology-driven `xnuma` heuristics (`token_comm.py`,
    `transport/xnuma_layout.py`, `heuristic.py`, `tuned_table.py`, `tuned_table.json`)**: doubles
    K1 chunk tracking capacity from 64 to 128 (`n_cross * chunks <= 128`), keys chunk/record-flag/
    fsplit/overlap-sender policies on `n_cross`, and adds multi-node EP16 decode/prefill tuned
    table entries.
  - **Coalesced K2 progress fence (`kernel_fc2_combine.py`, `kernel_fc2_combine_n16_dual.py`,
    `transport/xnuma.py`)**: eliminates per-row `fence.acq_rel.sys` on the K2/forwarder hot path
    in favor of coalesced release signaling.
  - **General streaming return (`STREAM_RET`, `transport/xnuma.py`, `transport/nccl/device.py`)**:
    adds `read_signal64` and persistent arrival-ordered `scatter_k3_stream_kernel` (guarded on
    dedicated single-bucket `region is layout` so shared multi-bucket FlashInfer workspaces keep
    uniform `done[j]` epoch semantics).
  - Updated `flashinfer/moe_ep/shims/sm120/split_cutedsl/runtime.py` (`n_cross`-aware
    `select_xnuma_record_flags`, `fsplit`, `pack_fwd_sm` SM budget, `overlap_sender`, and
    `xnuma_progress_addr` guard).

## 2026-12-24 Sync — Cleanup & Weight-Scale Eviction (`9b7a58b7` W4A8 / `088ebc02` W8A8)

- Synced standalone `hanyueh/sm120-mxfp4mxfp8-split` through `9b7a58b7` (`ABI 60`) and
  `hanyueh/sm120-mxfp8-split` through `088ebc02`:
  - W4A8 `fd2aa596` (`ABI 60`): apply `weight_cache_policy` to weight-scale TMA loads on decode shapes.
  - Retired dead inline-FC12 / NVSHMEM / unused persistent & gated `topk_reduce` kernels
    (`kernel_fc12.py`, `kernel_combine_reduce.py`, W8A8 unreachable `forwarder_rlc_packed_kernel`
    in `transport/xnuma.py`).
  - Hardened proven SM120 runtime defaults across `token_comm.py`, `jit_config.py`,
    `kernel_k2_finalizer.py`, `runtime/fused_fill.py`, `runtime/green_context.py`,
    `transport/xnuma.py`, `transport/xnuma_bridge.py`, and `tuned_table.py`.
  - Preserved all FlashInfer-specific adaptations (shared `XnumaTransport` region/epoch,
    multi-bucket `XnumaBridgeTransport`, child-node CUDA Graph capture in `green_context.py`,
    and custom NCCL discovery).

## 2026-12-18 Sync — Single-Session Auto Bridge P2P (`383068fc` W4A8 / `83926b71` W8A8)

- Synced `transport/xnuma_bridge.py`, `transport/nccl/session.py`, `kernel_fc2_combine.py`,
  `runtime/parallelism.py`, `runtime/green_context.py`, and `transport/xnuma.py` from standalone
  `hanyueh/sm120-mxfp4mxfp8-split` (`383068fc`) and `hanyueh/sm120-mxfp8-split` (`83926b71`).
- Wired single-session automatic Bridge P2P (`MEGAMOE_XNUMA_BRIDGE_P2P=auto` default, `=1` pure-LSA
  no-NIC mode, `=0` pure GIN) in `flashinfer/moe_ep/shims/sm120/split_cutedsl/` and
  `split_mxfp8_cutedsl/`: on single-node symmetric 2-NUMA `p2p_split` hosts, buckets with
  `T <= MEGAMOE_XNUMA_BRIDGE_MAX_TOKENS` (default 4) use 1-to-1 cross-NUMA PCIe P2P bridge
  dispatch + FP32_RX fused K3 combine from disjoint reserved slices, while `T >= 8` buckets use
  GIN within the exact same `NcclSession`.
- Adapted `XnumaBridgeTransport` for FlashInfer multi-bucket / multi-layer execution: exact
  per-tensor input slice push (`input_regions`), disjoint `reserved_base_offset` per bridge
  bucket, and runtime `fused_k3_out_addr` in `before_k3()`.

## Changes since `f6d20ba9` (`3aba43e7`)

`KERNEL_CACHE_ABI=54` (per-tile `xnuma` streaming return in K2 + zero-copy
`scatter_index` + pure-CuTeDSL `scatter_k3` combine). Both optimizations were
dual-route (`balanced` + `power_law`) x dual-seed ABBA-gated on 110-SM
RTX PRO 5000 (`ep8_2numa`) with bit-exact 8-rank verification.

- **Per-tile `xnuma` streaming return (`Opt 2b`, `XnumaK2TileFwdConfig`,
  `MEGAMOE_XNUMA_TILE_FWD`)**:
  Default ON for non-RLC, non-owner-combine buckets with `T >= 64`. K2 tracks
  per-N-tile completion via a single warp-0 `atomic_add` on self-zeroing
  `tile_done_cnt` and pushes each completed N-tile's cross-NUMA routes into
  epoch-tagged `tile_retq[src_rank]`. `forwarder_tile_kernel` drains
  `tile_retq` in batches (`<= 32` rows, fused final-batch commit), eliminating
  whole-expert waits and hot-expert end-of-K2 NIC bursts.
- **Zero-copy `scatter_index` + pure-CuTeDSL `scatter_k3` (`Opt 2c`,
  `MEGAMOE_XNUMA_FUSE_SCATTER_K3`)**:
  Default ON for non-RLC, non-owner-combine buckets with `T >= 128`. Replaces
  the `ret -> combine_output` BF16 scatter copy and separate K3 launch with an
  `N`-CTA GIN-linked `scatter_index_kernel` (building `ret_ptrs`) followed by a
  pure-CuTeDSL `scatter_k3_kernel` (no `libnccl_device.a` linkage, handles
  negative/padded `topk_ids`, and fuses `k2cnt`/`tile_retq_cnt` reset + epoch
  bump). In FlashInfer, `NativeGreenContextGraph` passes the per-graph
  `output_bucket` pointer (`xnuma_fused_k3_out_addr`) to `before_k3()`, keeping
  shared `XnumaTransport` instances immutable across layers and output buffers.

## Previous drop (`f6d20ba9`, since `51c5e066`)

`KERNEL_CACHE_ABI=53` (51: flagged dispatch records, 52: decode K2 staged
stores, 53: fixed-overhead dispatch/combine optimizations). All decode
heuristic/table changes were dual-route (`balanced` + `power_law`) ABBA-gated
on 110-SM RTX PRO 5000 (`ep8_2numa`).

- **Flagged dispatch records (`XnumaLayout.rflags`, `select_xnuma_record_flags`)**:
  Epoch-tagged 8-byte record words eliminate the dispatch-record commit
  round-trip for EP8 `T in [128, 192]` (chunked) and EP16 `T in [64, 128]`.
- **Decode `p2p_split` mainloop_opt (`DECODE_MAINLOOP_OPT=64`, `DECODE_MAINLOOP_OPT_STAGED=96`)**:
  Enables grouped K1 publish (bit 64) for `p2p_split` EP8 decode `T in [64, 128)`
  and adds SMEM-staged K2 output stores (bit 32 -> 96) for `T in [128, 256]`.
- **Adaptive `t=0` FC1 weight L2 prefetch (`xnuma_t0_pf`)**:
  Co-schedules `prefetch.global.L2` of local FC1 weights with the non-chunked
  decode `xnuma` sender (`4 <= T <= 64`, 48 MB default, 96 MB when `T >= 64`
  with `evict_first`; off for `T <= 2`). Wired per-layer via
  `NativeGreenContextGraph.capture(..., xnuma_t0_pf=...)`.
- **P0+P1 fixed-overhead elimination (`f6d20ba9`)**:
  - Fused `bump` into `scatter` epilogue (`MEGAMOE_XNUMA_FUSE_BUMP=1`; shared
    workspace `_xnuma_epoch` starts at `1`).
  - Warp-specialized `sender_kernel` (warp 0 posts input regions via
    `gin.put_nbi_thread0` concurrently with warps 1..3 building the SMEM record).
  - Decoupled same-NUMA and cross-NUMA K1 dispatch barriers (`same_numa_gsync`,
    `xwait_done`) and CTA0-only K1/K2-finalizer cross-NUMA checks.
  - Fused forwarder final-batch commit (`FWD_FUSED_COMMIT`), empty-expert
    pre-masking (`FWD_SKIP_EMPTY`), and tiny-decode early forwarder (`T <= 4`
    and `T >= 32` with `k2_sms >= 46`).
- **Dual-route ABBA tuned DSv4.1-Flash EP8 decode anchors (`tuned_table.json`)**:
  - `T=1`: `40/70` SMs; `T=4`: `64/46` SMs; `T=32`: `56/54` SMs;
    `T=64`: `fc1_utility_postprocess=on` + `evict_first`;
    `T=128`: `k2_ready_queue_bundle=2` + `evict_first`.
- **FlashInfer shim updates (`split_cutedsl/runtime.py`)**:
  - Wires `select_xnuma_early_forwarder(..., tokens_per_rank=bucket)`,
    `select_xnuma_record_flags`, uniform workspace `fsplit` (`1` when
    `max(buckets) <= 4`, else `2`), `xnuma_t0_pf` per-layer prefetch, and
    initial `_xnuma_epoch = 1` when `MEGAMOE_XNUMA_FUSE_BUMP != "0"`.

## Previous drop (`51c5e066`)

`KERNEL_CACHE_ABI=50` (46: K2 proxy fence, 48: grouped K1 publish and reset
barrier elision, 49: chunked cross-NUMA dispatch, 50: rank-local combine at
EP > top-k and the `p2p_split` owner combine). Standalone measurements below
are p50 us, cold L2, whole graph, 110-SM RTX Pro 5000.

Decode:

- K2 fences its stage reads before the A/B stage release
  (`fence_view_async_shared`; port of the NVFP4 fix: a prefetched TMA refill
  could overwrite rows a warp had not read yet).
- K3 takes `topk_idx` (`compile_combine_reduce(..., topk_idx=)`, plan element
  6 / runtime keyword `topk_idx_cute`; also the gated and persistent
  streaming K3) and skips negative (unrouted) slots instead of summing stale
  combine rows. The persistent streaming K3 reduces each token once (per-CTA
  done mask; it could retire before late tokens and leave rows zero).
- `mainloop_opt` bit 64 (grouped K1 publish: an expert's token tiles are
  published together, M-tile major) for any K1 ready-queue tile, default 64
  for `p2p_direct` EP <= 4 decode up to 128 tokens per rank without an N128
  tile; weight tiles of multi-tile experts keep the normal L2 policy under
  evict-first. EP4 GLM-5.3 T128 power-law 1257 -> 1158.
- K1 reset-barrier elision: with a K2 finalizer, `p2p_direct`, no xnuma /
  rank-local combine, a whole-world barrier mask and <= 128 resident K1 CTAs,
  K1 skips its replay-entry peer barrier (`token_comm.reset_barrier_elided`,
  `MEGA_SPLIT_ELIDE_RESET_BARRIER=0` keeps it). `api.build_split_kernels` sets
  `token_comm.call_end_barrier`.
- Rank-local combine at EP > top-k: owner r stores token t's partial at
  `combine_output[t, s]`, s = the first top-k slot of t routed to r (same
  contract and bits as before at EP4); the EP <= top-k guard is gone, and it
  is compatible with K2 tail reclaim (only the 12-warp K2 stays excluded).
- Tables: dual-route (balanced + power-law) retunes of the DSv4.1 / GLM-5.3
  EP8 (`ep8_2numa`) and EP16 decode anchors (new EP8 T32/T256 anchors; e.g.
  DSv4.1 EP8 T128 power-law 1530.5 -> 1432.1, GLM-5.3 EP8 T256 power-law
  2275.5 -> 1804.5); gated against the shipped table selection.

Prefill:

- `Sm120JitConfig.mainloop_opt` (bitmask, None = heuristic): 1 skips the
  empty 32-token chunks of partial N128 tiles, 2 drops K1 `setmaxnreg`, 4/8
  K1/K2 dual-N64 compute groups (8 compute warps), 16 a deeper K1 weight
  pipeline, 32 an SMEM-staged K2 output tile stored as whole token rows.
  `heuristic.select_mainloop_opt` defaults to 61 (1|4|8|16|32) whenever the
  K1 or K2 tile is N128 with one K1 CTA per SM on `p2p_direct` EP <= 4 and on
  `p2p_split` EP <= 8; `api.select_compile_spec` resolves it (the shim passes
  no JIT config, so it follows automatically; `MEGA_SPLIT_MAINLOOP_OPT`
  overrides). DSv4.1 EP4 T2048/T4096 -11 / -9 % (bit 32 alone), EP8
  `p2p_split` T512/T1024/T2048 -12.1/-8.8/-4.9 %.
- EP4 prefill anchors: DSv4.1 T2048/T4096/T8192 owner-rank combine + FC1
  utility (64/46, 72/38), T628..1024 tail reclaim + utility, T1025..2896 the
  T2048 knobs; re-gated with the opt-61 default. Table knob `dispatch_warps`
  (DSv4.1 EP4 T4096: one K1 dispatch warp at 64/46, -6.0 %); it enters the
  JIT config like `MEGA_DISPATCH_WARPS`, which still wins.
- A table anchor's owner-rank combine survives a caller-forced K2 tail
  reclaim; only the 12-warp K2, the debug rank cache and non-epi token-back
  drop it.

Transport (`p2p_split`):

- Forwarder and scatter keep four rows in flight from 512 tokens per rank
  (`MEGAMOE_XNUMA_COPY_ROWS` diagnostic).
- Early forwarder (`heuristic.select_xnuma_early_forwarder`: K2 tail reclaim
  and an N128 tile): forked at graph start and bound to K2's Green Context
  (`NativeGreenContextGraph.capture(early_forwarder=True)`, forwarder listed
  with the K2 role), so the cross-NUMA returns overlap K1. DSv4.1 EP8
  T512/T1024/T2048 -14.3/-11.5/-14.2 % (the T2048 anchor becomes tail
  reclaim + 64/46).
- Chunked cross-NUMA dispatch (`XnumaLayout.chunks`,
  `heuristic.select_xnuma_chunks`: EP8 from 128 tokens per rank with 8
  chunks, EP16 from 16 with 4, replacing `pack`): the record (+ token -> row
  map, scales and weights) is put first with its own commit, so K1's dispatch
  barrier no longer waits for activation rows; those follow in
  expert-ordered chunks with one commit each, which the token-strided K1 pull
  waits for per (source, chunk). EP8 DSv4.1 T256/T512/T2048 -6..-7 %, GLM-5.3
  T128 -3.6 / -1.3 % (balanced / power-law). FlashInfer keeps the span
  dispatch above 256 tokens per rank at EP8 (see FlashInfer adaptations).
- Forwarder-side owner combine (`XnumaLayout.ocomb`,
  `heuristic.select_xnuma_owner_combine`: only at the gated 110-SM decode
  anchors, EP8 DSv4.1 T32..90 and GLM-5.3 T91..128): the forwarder sums a
  token's route rows of one cross-NUMA owner into one BF16 partial and returns
  that instead of one row per route; K3 is the rank-local kernel without
  ready flags (`compile_rank_local_combine(..., scattered_owner_mask=,
  local_partial_owner_mask=)`), so the output follows the owner-grouped BF16
  contract of `rank_local_combine`. EP8 GLM-5.3 T128 -4.8 %, DSv4.1 T64
  -1.3 %.
- K2-side rank-local combine over `p2p_split` (`XnumaLayout.rlc`, K2
  `xnuma_rlc` return queue, `XnumaTransport.set_rlc_counts`; opt-in in the
  standalone runner, no table anchor selects it).
- New xnuma regions are appended after the existing ones (chunk regions,
  then `rlcq`/`rlcn`/`rscr`/`oslot`/`ostate`); the inbox / txrec stride is
  `XnumaLayout.record_stride`.

Tooling: standalone `tools/sm120_w4a8_tuning` (dual-route `tune_table.py`,
`gate_abba.py`, `merge_table.py`, `MEGAMOE_TUNED_TABLE=0`) is not vendored
(FlashInfer has no copy of `tools/`); `MEGAMOE_TUNED_TABLE=0` itself is part
of `tuned_table.py`.

### Shim (`flashinfer/moe_ep/shims/sm120/split_cutedsl/runtime.py`)

- K3 passes `topk_idx` (padded rows carry -1 ids and now reduce to zero).
- `select_xnuma_options` resolves each compile bucket's `(chunks,
  owner_combine)` at workspace allocation (vendored defaults,
  `MEGAMOE_XNUMA_CHUNKS` / `MEGAMOE_XNUMA_OWNER_COMBINE=0|1` overrides; the
  chunked dispatch needs the token-strided pull and `hidden % 1024 == 0`,
  the owner combine TP1 and `hidden % 512 == 0`). The shared control region
  carries the chunk regions (one chunk count for every chunked bucket) and
  the owner-combine regions if any bucket uses them.
- With the owner combine, K3 is `compile_rank_local_combine` with the
  cross-NUMA owners as scattered owners and the same-NUMA owners formed
  locally.
- `select_xnuma_early_forwarder` (vendored rule,
  `MEGAMOE_XNUMA_FWD_CTX=k2|after_k1` override) lists the bucket's compiled
  forwarder with the K2 role of the Green graph.
- `mainloop_opt`, `dispatch_warps` and the reset-barrier elision need no shim
  change; `FLASHINFER_MEGAMOE_LOG_COMPILE_SPEC=1` prints them with the xnuma
  options.

### Not ported

- K2-side rank-local combine over `p2p_split` (`XnumaLayout.rlc`): the shim
  keeps forcing `rank_local_combine=False` on `p2p_split` (no `ep8_2numa`
  anchor selects it; its region is exclusive with the owner combine's). The
  vendored `xnuma.py` keeps the code path (region checks included) but the
  shim never sets `rlc`, `set_rlc_counts` or `xnuma_rlc`.
- The packed EP16 dispatch (`XnumaLayout.pack`) stays off (see FlashInfer
  adaptations); FlashInfer does not run EP16.

## Changes in the `3b377cd` drop

- Generic decode preset (`heuristic.generic_decode_knobs`): a shape without
  a tuned table for its (signature, topology, device) and outside the
  calibrated EP4 policy gets, on EP4 in one NUMA node and on EP8
  `p2p_split`, up to 128 tokens per rank and 32 expected rows per expert,
  `k1_stages=3`, K2 tail reclaim, the FC1 utility postprocess, evict-first
  weights and a 80/30 K1/K2 split scaled to the device. It is applied like a
  table entry, so the shim's knobs (and its `p2p_split` K2/`rank_local_combine`
  constraints) still win; the override field `generic_decode_preset=False`
  turns it off. Standalone GLM-5.3 treated as untabulated (110 SMs, ABBA p50
  us): EP4 T16/32/64/128 836.6/932.9/957.4/1131.6 -> 801.8/899.7/920.6/984.9,
  EP8 p2p_split 658.4/688.1/754.7/934.7 -> 534.5/544.3/626.7/745.2 (within
  +-1 % of the tuned tables at 6 of 8 points). Tabulated shapes resolve
  exactly as before.
- Standalone cross-NUMA backend rule (`tuned_table.rule_backend`): untabulated
  unfolded cross-NUMA worlds use `p2p_split` up to 16384 tokens per rank and
  the GIN-ring hybrid above when the driver offers the CUDA 13.1 structured
  SM split (`runtime/driver_caps.py`, new; `MEGAMOE_HYBRID_SM_SPLIT=0|1`
  forces it). FlashInfer has no hybrid transport: the shim keeps selecting
  `p2p_split` for every cross-NUMA world (`select_comm_backend`), so only
  the vendored helpers change. `runtime/green_context.py`
  (`NativeGreenContextResources.create`, hybrid only) now fails with a clear
  message on drivers without the split.

## Changes in the `5f76519` drop

- RTX 6000D (156 SMs, Green Context 8/8): the K1/K2 ready-queue DONE
  sentinel count is `megamoe_kernel.ready_queue_done_sentinels(total_sms)`
  (256 up to 128 SMs, unchanged kernels; 320 on 156 SMs, where the default
  EP4 T16 grid has 312 K2 consumer CTAs). `api` passes it to every kernel.
- Tuned tables are keyed by device (`device=[num_sms, min_partition,
  alignment]`, absent = the original 110/8/8 tables); new 156-SM dsv41
  `ep4_1numa` / `ep8_2numa` tables. New topologies `ep8_1domain` /
  `ep16_2x1domain`; `select_compile_spec(..., ep_split_domain_size=)` carries
  the real P2P-domain size of a folded p2p_split world (the shim passes it).
- `MEGAMOE_P2P_DOMAIN=host` (opt-in, every rank): one P2P domain per host;
  the session then sets `NCCL_P2P_LEVEL=SYS` and `NCCL_NET_DISABLE_INTRA=1`
  so NCCL maps every local pair; the shim then selects `p2p_direct`.
  Not a default: on the RTX 6000D host measured, concurrent cross-switch
  P2P stores collapse and EP8 p2p_direct over both sockets is 1.2-4.6x
  slower than `p2p_split`.
- Cross-NUMA default is `p2p_split` at every token count on any device;
  no rule selects the GIN ring any more (`select_legacy_config` rejects
  unfolded cross-NUMA peers without an explicit backend).
- Tuned-table anchors pin `k2_natural_regs` (new override) so an automatic
  decode K2 N16 tile keeps its natural registers.

## Changes in the `500b249` drop

- t=0 FC1 weight prefetch (`MegaMoEKernelConfig.k1_t0_prefetch`, K tiles;
  heuristic default: the whole tile where push dispatch is the default, i.e.
  up to 64 tokens per rank, on EP <= 8; table knob `k1_t0_prefetch`): the
  dispatch publishes each (expert, token tile) block at its static
  expert-major K1 ready-queue position, and each K1 scheduler warp prefetches
  the weight tile (and scale atoms) of its first claimed position into L2
  while the reset barrier, push and dispatch barrier run. `api` sets
  `k1.k1_t0_prefetch` and `k1.token_comm.k1_static_order`, so the shim needs
  no change. `KERNEL_CACHE_ABI=45`.
- `MEGA_SPLIT_FUSED_RESET` and `MEGA_SPLIT_FENCED_PUBLISH` now default on
  (`=0` restores the fill-node chain / a release per store); the shim's
  fused graph reset follows `fused_fill.enabled()` as before.
- Standalone measurements (host .16, DSv4.1-Flash, p50 us, 1864b29 ->
  500b249): EP4 T16/32/64/128 1175.8/1402.3/1639.4/1666.2 ->
  1167.4/1394.9/1623.7/1660.4; EP8 836.6/923.6/956.4/1077.5 ->
  823.8/911.4/943.1/1076.0.

## Changes in the previous drop (23df102)

- `heuristic.check_launch_safety` (end of `select_config_and_dispatch`, so it
  covers heuristic defaults, tuned-table entries and caller overrides) rejects
  `k2_launch_factor=2` with `k2_tail_reclaim` off for every `p2p_split`
  configuration and, on any transport, with a K2 N16 tile: that combination
  hangs at the first launch (standalone, DSv4.1-Flash T16: EP8 `p2p_split` and
  EP4 `p2p_direct` with an 8-warp K2 N16 tile; the K2 N32 variant ran). No
  shipped table entry or default is affected.

## Changes in the previous drop (1864b29)

- Packed `p2p_split` dispatch for EP16 (`XnumaLayout.pack`,
  `heuristic.select_xnuma_pack`: EP16 from 32 tokens per rank; EP8 and
  smaller worlds keep the span put): the standalone sender puts each cross
  owner only the rows routed to it plus a token -> row map, and the K1
  token-strided pull reads the map for cross sources. FlashInfer does not run
  EP16, so the shim never sets `pack` (the K1 hook reads it with `getattr`,
  and the non-pack paths compile unchanged); the sender part lives only in the
  standalone `transport/xnuma.py` (see FlashInfer adaptations).
- `transport/xnuma_layout.py` accepts forwarder splits 1, 2 or 4 and the
  forwarder handles any split (default 2, unchanged).
- Standalone EP16 measurements (two hosts, p50 us, 29e39e9 -> 7211ca9):
  DSv4.1-Flash T32/64/128/256 640.0/744.4/959.7/1475.6 ->
  621.6/684.0/850.4/1253.4; GLM5.3-Flash 441.3/544.8/696.3/1151.5 ->
  427.0/501.2/624.6/1004.5; T16 unchanged.
- `tuned_table.json` (1864b29): EP16 anchors retuned on the packed dispatch
  (DSv4.1-Flash T128/T256, GLM5.3-Flash T64/T128). FlashInfer does not run
  EP16, so the `ep16_2x2numa` entries are inert here; EP4/EP8 entries are
  unchanged.

## Changes in the previous drop (29e39e9)

- Push dispatch (`MegaMoEKernelConfig.push_dispatch`, heuristic default on
  for `p2p_direct` worlds up to 64 tokens per rank, knob `push_dispatch`):
  right after the reset barrier each source K1 writes the rows routed to a
  same-NUMA peer into that peer's local shadow of its inputs, and the owner
  pulls locally instead of with PCIe peer reads. The shim allocates the
  shadows (`world * stride` bytes directly after the staged input span) and
  sets `token_comm.push` per bucket.
- `p2p_split`: the cross-NUMA forwarder joins the compute graph after the K2
  finalizer (`MEGA_SPLIT_LATE_FORWARDER_JOIN=0` restores the old order).
- Opt-in `MEGA_SPLIT_FUSED_RESET=1` (graph-owned reset as one fill kernel,
  `runtime/fused_fill.py`; the shim honours it) and
  `MEGA_SPLIT_FENCED_PUBLISH=1`; diagnostics `MEGA_SPLIT_PHASE_STAMPS=1`
  (`phase_stamps.py`; the slots are filled but only the standalone runner
  prints them) and `MEGA_SPLIT_DIAG_JITTER_US`. `KERNEL_CACHE_ABI=44`.
- Standalone measurements (host .16, DSv4.1-Flash, p50 us, 8f3d199 ->
  29e39e9): EP4 T16/32/64/128 1187.8/1450.7/1652.8/1666.2 ->
  1176.0/1402.7/1638.9/1665.2; EP8 862.7/935.4/987.9/1083.1 ->
  833.5/923.6/956.4/1079.3.

## Changes in the previous drop (8f3d199)

- NVSHMEM is removed. P2P buffers live in NCCL symmetric windows created
  through the NCCL 2.30.7 device API (`transport/nccl/`): a small host bridge
  (`megamoe_nccl_host.cc`, built once with `g++` against the selected NCCL
  headers and cached) and prebuilt device bitcode
  (`transport/nccl/prebuilt/megamoe_nccl_device_23007.bc`) for the network
  transport kernels.
- New `p2p_split` transport for EP worlds spanning two NUMA nodes (EP8 on
  2 x 4 GPUs): same-NUMA peers keep direct P2P, and every cross-NUMA peer is
  represented by a local shadow segment (`transport/nccl/shadow.py`) that
  the cross-NUMA transport (`transport/xnuma.py`, `transport/xnuma_layout.py`)
  keeps in sync over NCCL GIN. It requires the 8-warp K2, the non-streaming
  K3, at most 64 experts per rank, and Green Context graph launch.
- Measured anchor table (`tuned_table.py`/`.json`) for DSv4.1-Flash and
  GLM5.3-Flash on `ep4_1numa`, `ep8_2numa` and `ep16_2x2numa`, plus the
  calibrated decode policy (`model_policy.py`/`.json`).
- 8f3d199 (on top of 89552a6; only `tuned_table.json` differs) retunes the
  DSv4.1-Flash EP8 decode anchors: a new T64 anchor and a retuned T128 anchor,
  both with dual K1 residency (EP8 T64 -16 %, T128 -15 % on host .16).
- Residency knobs (`k1_ctas_per_sm`, `k2_launch_factor`, `k1_stages`),
  optional weight L2 prefetch, the scalar-scale SM120 MMA emitted as direct
  PTX, the word-wide FP4 fragment shift, heuristic fixes and cheaper
  cross-NUMA sender network calls (`KERNEL_CACHE_ABI=43`).
- `src/` and `common/` now match the standalone tree, including the
  non-finite-aware host comparison and the 16-byte quantized-row check.

The standalone's two-host EP16 support is present in the topology and tuned
table code but is not exposed or tested through FlashInfer.

Not vendored: the standalone benchmark runners, the whole-invocation graph
helper used only by them, the ring/owner-plan GIN transports and the epoch
helper they use. FlashInfer runs `p2p_direct` and `p2p_split` only.

## FlashInfer adaptations

These are preserved when applying upstream kernel changes:

- `sm120_mma.py`: both the scalar-scale and the packed-scale MMA issue paths
  mark the warp-collective `mma.sync` as side-effecting (#9651), so every
  lane issues it even when only some lanes consume the accumulator.
- `kernel_fc2_combine.py` (8-warp K2): the FC1 ready-block counter slot of a
  K2 token tile is `cumulative_token_block_count + tile_n_idx * N_k2 //
  fc1_ready_tile_tokens` (multiply first, as in the base K2 path of
  `kernel_fc12.py` and in the N16 dual-group K2). Upstream scales
  `tile_n_idx` by the constant `N_k2 // fc1_ready_tile_tokens`, which is 0
  for a K2 token tile narrower than the K1 ready tile (the DSv4.1 EP4
  T320..512 selection: K1 N64, K2 N32), so every K2 tile of an expert waited
  on the FC2-K bundle counters of the expert's first ready block. K1 queues a
  ready block's K2 tiles when its last bundle completes, so a tile of a later
  block could TMA-load FC1 output bundles K1 had not written yet: whole
  32/64-row groups of hot (multi-block) experts were wrong in some calls
  (power-law routing; EP4 T384/T512). Unchanged when the K2 tile is at least
  the ready tile.
- `heuristic.py`: `XNUMA_CHUNKS_MAX_TOKENS = {8: 256}` bounds the default
  chunked `p2p_split` dispatch (`select_xnuma_chunks`) to 128..256 tokens per
  rank at EP8; larger buckets keep the span dispatch (EP16 unchanged). The
  chunked dispatch puts each cross-NUMA owner only its routed rows, so a
  source splits its NIC rate over the owners it routes to, while the span
  dispatch puts the same span to every cross owner and never offers a
  receiving NIC more than one line rate. With skewed routes the hot owners'
  NICs are oversubscribed (DSv4.1 top-6 at EP8 with the benchmark's balanced
  routes: owners 6/7 get no routes, so ranks 0-3 offer 2 x a line rate to
  ranks 4/5); on the RoCE fabric of the 2 x 4 RTX Pro 5000 host the switch
  ECN-marked ~3M packets per run (span: 10^4..10^5) and the DCQCN rate cuts
  (min rate 1 Mb/s, slow additive recovery) stalled K1's cross-NUMA chunk /
  record waits for 10-100 ms in single calls. FlashInfer EP8, 20 rounds,
  cold L2, median (max) us, chunked -> span: DSv4.1 balanced T1024 4863
  (74174) -> 3839 (3888), T4096 30146 (108197) -> 17329 (17391); GLM-5.3
  power-law T2048 27374 (98057) -> 10829 (10884), T4096 26470 (104854) ->
  21357 (21409); random routes pay +1.5..4 % from 512 tokens per rank
  (DSv4.1 T4096 13260 -> 13814). The standalone runner reproduces it at
  7ecf9b9f with these routes (DSv4.1 EP8 100 iterations: T512 max 31 ms at
  a 2.0 ms p50, T4096 p90 32 ms / max 99 ms at a 19.6 ms p50; span T512 max
  within 3 % of the p50). Up to 384 tokens per rank no chunked call
  stalled (40 rounds, balanced and power-law, both models); 384 gains
  nothing from chunks (-1..+4 %), 128/256 keep their -2..-6 %.
- Vendored import paths (`src/token_comm.py` imports
  `moe_sm120_mxfp4mxfp8_split.moe_utils`) and release-prepared comments.
- `runtime/green_context.py` injects the native Green Context graph as a
  child node when an outer CUDA stream capture is active. CUDA does not
  permit a plain `cuGraphLaunch` during capture; child-node injection keeps
  vLLM/FlashInfer CUDA Graph capture compatible while preserving the K1/K2 SM
  partitions. Under capture the `p2p_split` epoch bump and sender precede the
  child node, and the cross-NUMA scatter and K3 follow it on the caller
  stream.
- `api.select_compile_spec(..., ep_numa_split=...)` forwards the `p2p_split`
  view to the heuristic so that the `ep8_2numa` anchor entries apply.
- `transport/xnuma.py` accepts a shared control-region layout, a shared
  device epoch and per-input put regions, so one workspace serves every
  compile bucket from one reserved region: offsets, the inbox / txrec stride
  (`region.record_stride`), the return-slot stride and the per-source chunk
  signal rows come from the region, record contents from the call layout,
  and the region must carry the call's chunk / owner-combine / RLC regions.
  The span dispatch puts each input region separately; the chunked dispatch
  puts its rows at the activation offset of the owner's shadow-of-me
  segment (table field 1 is the segment base). The standalone packed EP16
  dispatch (`XnumaLayout.pack`) is not ported: the transport rejects it and
  `XnumaK1Config` has no `pack` field (the K1 hook treats it as off).
  `transport/nccl/device.bind` accepts the owning session instead of the
  process-global session.
- `transport/nccl/runtime.py` tries roots registered in `PREFERRED_ROOTS`
  first (the adapter registers FlashInfer's NCCL discovery: `NCCL_HOME`, then
  the `nvidia-nccl-cu13` wheel), then `MEGAMOE_NCCL_ROOT`, then the NCCL
  wheels; it accepts `lib64/`, and `DEFAULT_CACHE_ROOT` (FlashInfer's
  workspace) places the host bridge unless `MEGAMOE_NCCL_CACHE` is set.
  The device bitcode sources are unchanged, so its digest stamp still holds.

## Runtime requirements

Green Context execution requires CUDA toolkit 13+ and compatible
`cuda-bindings` exposing `CUdevSmResource.minSmPartitionSize` and
`smCoscheduledAlignment`. The W4A8 GPU integration tests skip unsupported
toolkit/bindings combinations, including CUDA 12.9; host-only tests remain
enabled. This test gate does not add CUDA 12.9 runtime support.

Multi-rank execution requires NCCL 2.30.7 (headers with `nccl_device.h` and
`libnccl.so.2`) and `g++`. The transport loads this NCCL privately, so it can
coexist with the NCCL that PyTorch loaded. NVSHMEM is not required.
`p2p_split` additionally requires a GIN-capable NIC per GPU (GDAKI by
default; `MEGAMOE_GIN_ALLOW_PROXY=1` accepts proxy GIN) and optionally
`MEGAMOE_GIN_HCA_MAP` to pin each CUDA device to its NIC. Single-rank
workspaces (or `MEGA_NO_DIST=1`) do not use NCCL.

## Workspace memory

Every multi-rank workspace owns one NCCL session and one symmetric arena.
NCCL windows cannot grow after peers are mapped, so allocation plans every
compile bucket up to `max_tokens_per_rank` and suballocates all of them in
one collective order. With `p2p_split` the arena additionally holds one
shadow segment per cross-NUMA peer (4 for EP8) and a control region whose
return rows take `2 * n_cross * 2 * T * topk * (16 + 2 * hidden)` bytes for
`T = max_tokens_per_rank` (DSv4.1-Flash: about 1 MB per token). If any
bucket uses the chunked dispatch the region adds `n_cross * T * hidden` bytes
of staged rows and grows the inbox / txrec records by `T * (4 + scale row +
4 * topk)` bytes each; the owner combine adds `n_cross * T * (topk + 1) * 4`
bytes.

Layers with identical geometry share activation, routing, K1/K2 scratch, and
combine buffers through FlashInfer's process-level workspace pool. Each layer
keeps a separate native Green Context graph because the graph captures that
layer's weight pointers. Layer execution is sequential, so the graphs safely
reuse the same physical buffers. The backend must be warmed up collectively
before an outer CUDA Graph capture begins.

The local frontend adds 384/512/1024/2048/4096 row buckets between the
existing decode buckets and caller-provided workspace capacity. Buckets
remain part of the kernel and frontend graph cache keys; they are not
additional workspace capacities.

The same-NUMA drop includes the production dispatch rank cache and owner-local
combine policies. Their caller-stream reset, graph launch events, and finalizer
form one replay ownership protocol and must be updated together with the raw
kernel source.

### 2026-12-08 Sync (ABI 56)
- Pure-ratio L2 weight prefetch in `transport/xnuma.py` (scales with `L2_cache_size`, removes 48/96 MB hard caps).
- Clean B3 (`fused_single_kernel`) integrated into `api.py`, `heuristic.py`, `tuned_table.py`, and `shims/sm120/split_cutedsl/runtime.py` (`p2p_split` auto-enables `fused` for `T <= 16` and `split` for `T >= 32` or `p2p_direct`; supports table + `MEGAMOE_FUSED_SINGLE_KERNEL` override).
- Merged 156-SM (RTX PRO 6000D EP4/EP8/EP16 DSv4.1 + GLM-5.3) and 110-SM (RTX PRO 5000 EP8 GLM-5.3) tuned tables.

### 2026-12-08 Sync (ABI 57)
- Enable CUDA Programmatic Dependent Launch (PDL) on three verified SM120 graph boundaries:
  1. `K1 -> K2_drain` inside `NativeGreenContextGraph` (default ON when `k2_tail_reclaim=True` and non-fused K1/K2; `MEGAMOE_PDL_K1_DRAIN=auto|0|1`).
  2. `K1 -> forwarder` inside `NativeGreenContextGraph` (default ON when `k2_tail_reclaim=True`, `!early_forwarder`, `T >= 128`; `MEGAMOE_PDL_K1_FWD=auto|0|1`).
  3. `scatter_index -> scatter_k3` during outer CUDA Graph capture via O(1) `cuStreamUpdateCaptureDependencies` in `XnumaTransport.before_k3` (default ON when `fused_k3_enabled`; `MEGAMOE_PDL_SCATTER_K3=auto|0|1`).

### 2026-12-09 Sync (`971d60b0`, ABI 59)
- Synced standalone `194099d0..971d60b0`:
  - `b2536ac1` / `a8a446b6` / `80b9a932`: EP8 & EP4 large-T prefill optimizations (`T=512..8192`), `CHUNK_PACE` / `SMEM_CHUNK_REC` / `COALESCED_AUX` / `compact_rec`, `overlap_sender`, K2 M128 tiler support, `fsplit=1` for `T>=512`, and updated `tuned_table.json`.
  - `971d60b0`: VRAM reduction — P0 `-DNDEBUG` device bitcode + stack-limit fix (`src/ptx_helpers.py` + rebuilt `prebuilt/megamoe_nccl_device_23203.{bc,json}`), P1 `ret` & `stage` compaction (`XnumaLayout.ret_cta_slots` / `ret_stride` with `tile_fwd`), and opt-in P1-b direct RDMA return (`MEGAMOE_XNUMA_DIRECT_RET=1`).
- Wired `tile_fwd`, `direct_ret`, `compact_rec`, and prefill `fsplit=1` into `shims/sm120/split_cutedsl/runtime.py`; ordered `tile_fwd` before `ocomb`/`rlc` in `XnumaLayout.ret_cta_slots` for mixed-bucket shared regions.

### 2026-12-09 SM120 W8A8 (`moe_sm120_mxfp8_split`, ABI 59)
- Vendored the split SM120 W8A8 (MXFP8 x MXFP8, `Float8E4M3FN` weights and activations) kernel tree into `moe_sm120_mxfp8_split/`, sharing `common/` and `src/` with W4A8 (`moe_sm120_mxfp4mxfp8_split`).
- Replaces the legacy swap-AB NVSHMEM W8A8 backend (`sm120_mxfp8_mxfp8_bf16_cutedsl`) with the NCCL 2.30.7 symmetric-memory split backend (`shims/sm120/split_mxfp8_cutedsl`):
  - Full `p2p_direct` (same-NUMA) + `p2p_split` (cross-NUMA GIN) transport parity, Green Context K1/K2 SM partitioning, B3 `fused_single_kernel` decode, PDL, M=128 prefill tiles, `p2p_split` `rank_local_combine` (`xnuma_rlc`), and `H % 128 == 0` chunked dispatch tail copy (including `H=2944`).
  - Wires `gate_up_clamp` / `activation_clamp` and supports both BF16 `MoEWeightPack` (quantized on the fly) and pre-quantized MXFP8 `PrequantizedMoEWeights`.
- Added offline tuning & persistent knob cache (`python -m flashinfer.moe_ep.tune --dtype sm120_mxfp8_mxfp8_cutedsl`, `knob_cache.py`, `tuner.py`, `tuning_space.py`) mirroring W4A8 (`sm120_mxfp4_mxfp8_cutedsl`).

### 2026-12-09 EP8 Large-T Prefill Sync (W4A8 `c5d3d5f9`, W8A8 `f15d6d68`)
- Synced EP8 large-T prefill optimizations (`T >= 512`) for both W4A8 (`moe_sm120_mxfp4mxfp8_split`, standalone `c5d3d5f9`) and W8A8 (`moe_sm120_mxfp8_split`, standalone `f15d6d68`):
  - `select_p2p_domain`: route EP8 `T >= 512` prefill to `"self"` (keeps decode `T <= 256` on `"numa"`).
  - `select_xnuma_compact_rec`: lower EP8 compact dispatch record threshold from `8192` to `4096`.
  - `select_xnuma_early_forwarder`: unlock `n_cross <= 7` for M=128/N=128 prefill tiles (keeps decode `<= 4` and EP16+ off).
  - `runtime/green_context.py` + shims (`shims/sm120/split_cutedsl/runtime.py`, `shims/sm120/split_mxfp8_cutedsl/runtime.py`): unlock `pack_fwd_sm` for `n_cross <= 7` with SM120-accurate forwarder SM reserve `ceil(n_cross * fsplit / 3)` (EP4=1, EP8=2..3 SMs) and forward `n_cross` into `select_xnuma_early_forwarder`.
  - Updated `tuned_table.json` (`dsv41` EP8 `T=512..8192` for W4A8; `m2944` EP8 `T=512..4096` + `generic_prefill_knobs` RLC@`T>=512` / 72-38 SM split@`T>=2048` for W8A8).

### 2026-12-10 EP8 T=512..32768 Prefill Sync (W4A8 `9d6d044a`, W8A8 `adfa3e1f`)
- Synced standalone W4A8 (`9d6d044a`) and W8A8 (`adfa3e1f`) xnuma prefill optimizations:
  - `select_xnuma_compact_rec`: lower EP8 threshold from `4096` to `512` (both W4A8 & W8A8).
  - `SPLIT_SENDER_PACE` with aux-first staging (`transport/xnuma.py`, `runtime/green_context.py`, both SM120 shims): split paced chunked sender into `sender_stage_kernel` (Pass 1 writes all chunk AUX metadata + `adp` bump before Pass 2 copies hidden rows with `H8_REM` tail support) + 1-CTA `sender_pace_kernel` on `forward_stream` ahead of `forwarder`, firing `sender_rec_put` ~40 us earlier and launching K2 without waiting for NIC pacing.
  - `PACKED_FWD` (`forwarder_rlc_packed_kernel`, 4 CTAs / 2 reserved SMs -> K2 +1 SM): enabled by default on W4A8 for `T <= 2048` (`N in 5..8`); kept behind `MEGAMOE_XNUMA_PACKED_FWD=1` on W8A8 where FP8 FC1 is K1/network-bound.
  - `tuned_table.json` (W4A8): replaced stale `dsv41 ep8_2numa` `T=24576` `hybrid` anchor with `p2p_split 128x128x128 s2` (`72/38` SMs, RLC, tail reclaim) fixing 2.0-2.4x regression at `T=16384..32768`.

### 2026-12-27 Sync (W4A8 `ac1f11e4` & W8A8 `29f530f3`, ABI 62)
- Synced standalone W4A8 (`b86c34de` -> `ac1f11e4`) and W8A8 (`088ebc02` -> `29f530f3`) into `moe_sm120_mxfp4mxfp8_split/` and `moe_sm120_mxfp8_split/`:
  - **Both W4A8 & W8A8 (ABI 62)**: backported 2D `(source_j, local_expert)` warp-striped parallel cross-NUMA record unpack in `token_comm.py` (both `_use_dedicated_xwait` and `xnuma_wait_unpack`), eliminating serial per-source unpack bottlenecks across high expert/peer counts.
  - **W8A8 (`cab6f2ce`)**: synced `STREAM_RET` arrival-ordered `scatter_k3_stream_kernel` (guarded on `region is layout` for shared multi-bucket FlashInfer workspaces), 128-bit K1 landed-chunk mask (`n_cross * chunks <= 128`), `sender->B3` PDL (`fused_tile_n=32`), coalesced K2 progress fence, topology-driven `n_cross`-aware xnuma heuristics, and EP16 tuned table entries (`tuned_table.json`).
  - **W8A8 shim (`shims/sm120/split_mxfp8_cutedsl/runtime.py`)**: mirrored `split_cutedsl` `n_cross`-aware `select_xnuma_record_flags`, `fsplit`, `pack_fwd_sm` SM budget, `overlap_sender`, and `xnuma_progress_addr` `layout.rlc` guard.

### 2026-12-31 Sync (W4A8 `963daa8e` & W8A8 `1c313ed1`)
- Synced standalone W4A8 (`abc9b3fd` -> `963daa8e`: `62da3280`, `44f1bc75`, `e7d5dfba`, `963daa8e`) and W8A8 (`cfc6d86b` -> `1c313ed1`: `1eba5e08`, `893e807c`, `1c313ed1`):
  - **EP8 DSv4.1-Flash tuned policies (`heuristic.py`, `tuned_table.json`)**:
    - W4A8: B3 `fused_tile_n=32` for decode `T=16..64`, `M=128 N=64 s=3 RLC=on 80/30` for `T=256`, and `MEGAMOE_FUSED_TILE_N` diagnostic override.
    - W8A8: EP8 DSv4.1-Flash tuned table (B3 `fused_tile_n=32` decode `T=16..64`, `M=128 N=64 s=3 RLC=on 72/38` for `T=256`, K1+K2 `M=128 N=128 dual-N64 s=2 RLC=on 72/38` for prefill `T=512..8192`).
  - **Opt-in FP8 cross-NUMA RLC combine (`MEGAMOE_XNUMA_FP8_COMBINE=1`, default off)**:
    - `transport/xnuma_layout.py` & `transport/xnuma.py`: E4M3 + FP32 block-32 scale cross-NUMA RLC combine (`5,760 B` vs `10,240 B` BF16, `-43.7%` wire bytes & ret/stage VRAM), MLP-hoisted RB_COPY batch quantization + hardware `rcp.approx`, fused dequant in `scatter_k3` / `scatter_k3_stream`.
    - Wired into `shims/sm120/split_cutedsl/runtime.py` and `shims/sm120/split_mxfp8_cutedsl/runtime.py` (`XnumaLayout(..., fp8_combine=...)` on per-bucket layouts and all-RLC shared regions).
  - **Vectorized `scatter_k3_stream_kernel` + EP16 `FWD_WAIT_DISP_QUIET` fix (`transport/xnuma.py`)**:
    - `K3S_VEC=16` (`H_BLOCKS=1` for `H=5120`) + 128-bit FP8 `_load128_cg`, `K3_WORKERS=2*(sm_count-N)`, warp-0 parallel metadata & `WORLD`-way `RET_PTRS`/`rlc_ready` polling + ballot compaction, hardware `_f32x2_to_bf16x2` + `_store128_cs`, gpu-scope `READY_TOKS` + warp-aggregated `READY_TAIL` + `_load_i64_cg`.
    - Fixed inverted EP16 `FWD_WAIT_DISP_QUIET` auto guard (`not (N >= 8 and T != 1024)`).
