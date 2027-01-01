# SM120 NVFP4 Split Kernel Drop

## Source

`moe_sm120_nvfp4_split/` comes from `bangyus/cutedsl_megamoe`, branch
`hanyueh/sm120-nvfp4-split`, commit `8b38335e`. The FlashInfer delivery uses
kernel cache ABI `2814542181120` (standalone `281454218`). It is not a
byte-identical drop: the FlashInfer deviations are listed below, and the
standalone `tools/sm120_nvfp4_tuning` scripts are not vendored.

The package contract is packed E2M1 NVFP4 x NVFP4 with one E4M3 scale per 16 K
elements, FP32 accumulation and BF16 output. FlashInfer imports it only through
the `flashinfer.moe_ep.shims.sm120.nvfp4_split_cutedsl` adapter; backend code
does not import benchmark runners. See [DECODE_DEFAULTS.md](DECODE_DEFAULTS.md)
for activation ranges and validation limits, and `moe_sm120_nvfp4_split/README.md`,
`SELECTOR.md` and `TUNING.md` for the standalone selector and anchor table.

## Numerical contract

The default `numerical_contract="owner_bf16"` (the standalone default since
`0c9a51de`) lets the selector use owner partials: rank-local combine and the
p2p_split forwarder-side owner combine round each owner's partial sum to BF16
before the final FP32 accumulation over owners. This is deterministic but not
bit-identical to the ordinary top-k reduction. `numerical_contract="ordinary_topk"`
keeps the per-slot reduction and forbids owner partials; an explicit
`knobs={"rank_local_combine": True}` requires `owner_bf16`, and
`knobs={"rank_local_combine": False}` disables rank-local combine under either
contract. The contract is part of the workspace pool key.

## Transports

- One NUMA node: `p2p_direct` (LSA peer pointers). On one host up to EP8 the
  decode buckets push routed rows into the owners' local shadows (push
  dispatch) and prefetch the first FC1 weight tile at t=0.
- EP spanning NUMA nodes or hosts: per compile bucket either `gin` (local P2P,
  remote peers over NCCL GIN; FlashInfer `gin` is the native `gin_hybrid`) or
  `p2p_split` (`transport/xnuma.py`: same-domain peers use P2P, every other peer
  is served through a local shadow segment that GIN keeps in sync). Without a
  `comm_backend` knob a bucket follows the anchor table or its rule;
  `knobs={"comm_backend": "p2p_split" | "gin"}` forces it. Only buckets up to
  `FLASHINFER_MEGAMOE_P2P_SPLIT_MAX_TOKENS` (default 384, the largest decode
  bucket) qualify, because the xnuma return buffers grow with tokens x top-k x
  hidden x remote peers. p2p_split also needs at most 64 local experts and the
  8-warp K2, and does not run K2-side rank-local combine.
- Tuned tables are keyed by the real EP layout (`ep<EP>_<H>h_d<D>`: H hosts, D
  GPUs per P2P domain; `ep4_1numa`, `ep8_2numa`, `ep16_2x2numa` are the
  historical names) and the device. The frontend passes the unfolded layout to
  `select_compile_spec` and the p2p_split bucket plan. `MEGAMOE_TUNED_TABLE=0`
  ignores the table.

Multi-rank execution requires the pinned NCCL 2.32.3 runtime
(`MEGAMOE_NCCL_ROOT` or `nvidia-nccl-cu13==2.32.3`) with `NCCL_CUMEM_ENABLE=1`
set before the communicator is created (frameworks such as SGLang may set it
to zero). The backend requests only Torch distributed bootstrap and allocates
one NCCL-registered arena per workspace; it does not initialize NVSHMEM. By
default the runtime rejects processes that load NVSHMEM;
`MEGAMOE_ALLOW_TORCH_NVSHMEM_LOAD=1` permits only the two Torch-linked library
paths (with a warning). Single-rank execution can set `MEGA_NO_DIST=1`.

## FlashInfer integration

- Workspace: arena capacity is planned collectively for the prefill bucket and
  every reachable decode bucket; every peer-visible tensor is a slice of that
  arena, so the kernels' single peer-offset table stays valid. Layers of equal
  geometry share activation, routing, scratch and combine buffers through the
  workspace pool; each layer keeps its own native graph (it captures the
  layer's weight pointers). Independent workspace handles own independent
  communicators and arenas. First allocation of a bucket's execution storage
  drains in-flight work and is forbidden during outer graph capture.
- Graphs: `runtime/green_context.py` is the graph-capture-aware adapter (from
  the SM120 W4A8 integration): the K1/K2 Green Context graph is inserted as a
  child node of an outer CUDA graph. Kernel-node rebinding resolves `CUkernel`
  from the retained compiled libraries and leaves `CUfunction` unset (a
  non-null `CUfunction` makes CUDA ignore the requested context); K1/K2 are
  identified by library function identity and the retained context is
  verified before instantiation. The workspace-owned Green Context pair is
  shared by graphs with the same SM partition and closes after the last one.
  The K2 finalizer and K3 run on the caller stream after the child graph
  (embedding the finalizer stalled the first N16 / dual-N8 decode launch).
  K1/K2 and the optional drain / finalizer share compiled code per bucket.
- Replay state: the frontend's replay reset is one fused fill kernel
  (`MEGA_SPLIT_FUSED_RESET=0` restores per-region fills) on the caller stream
  before the graph's launch-ready event. Owner-ready flags and their epoch are
  shared per execution bucket and the epoch advances with a device operation,
  so outer graph replays advance it too. Peer-written dispatch counts are
  cleared by the K2 finalizer, not by the frontend.
- Inputs: the SM120 fused input stager uses the CUDA FP4 fast-math encode-scale
  order (`rcp(sf * rcp(norm))`) to match the CUDA-prequantized path at E2M1
  rounding boundaries; a nonzero block whose E4M3 scale rounds to zero gets a
  zero encoding scale; offset or misaligned widths use the CUDA quantizer.
  Padding IDs stay -1 (reset when bucket views shrink or grow).
- Outputs: a fresh output address inside an outer capture reuses the warmed
  graph and copies the live rows; prepared fixed outputs keep direct bindings.
- Push dispatch: the frontend allocates the push shadows (world x the
  page-rounded input span) right after the input span and installs
  `token_comm.push` on each push bucket's K1.
- p2p_split: the shadows cover only the arena prefix holding the inputs, the
  output and the p2p_split buckets' combine / shared buffers (allocated first).
  All p2p_split buckets and layers of a workspace share one device epoch and
  one control region (GIN commits are cumulative signal-adds keyed by address,
  so every commit word keeps a fixed address). The region is laid out for the
  largest bucket and every mode its buckets use (pack, chunks, owner combine);
  packed and chunked buckets cannot share it and chunked buckets must agree on
  the chunk count, otherwise the chunked dispatch is dropped. All buckets use
  one `xnuma_fsplit` (the most common selection; `MEGAMOE_XNUMA_FSPLIT`
  overrides). The frontend selects the owner combine per bucket as the
  standalone runner does (`heuristic.select_xnuma_owner_combine`: owner_bf16,
  TP1, no rank-local combine) and compiles the owner-mask K3 for those
  buckets. Under an outer graph the epoch bump and sender are captured before
  the child graph and the return scatter after the finalizer, before K3.
  `MEGAMOE_XNUMA_PACK`, `MEGAMOE_XNUMA_CHUNKS` and
  `MEGAMOE_XNUMA_OWNER_COMBINE` override the per-bucket modes (diagnostics).
  FlashInfer's p2p_split buckets end below the early-forwarder threshold
  (512 tokens per rank), so the forwarder always uses the late fork; the
  opt-in late forwarder join (`MEGA_SPLIT_LATE_FORWARDER_JOIN`) is ignored
  because FlashInfer runs the K2 finalizer after the Green Context graph.

## Deviations from the standalone source

- Imports: the standalone top-level `common` / `src` packages live under the
  private `support/common/` and `support/src/` (so no generic `common` / `src`
  package can shadow another backend); kernel modules import them by package
  path. `support/src/inputs_process.py` carries the CUDA-compatible
  encode-scale option; support helpers resolve from this package, never from
  an SM100 drop.
- `api.py`: FlashInfer cache ABI.
- `runtime/green_context.py` and `test_green_context.py`: the graph-aware
  adapter described above.
- `runtime/driver_caps.py`: the GIN-ring hybrid is reported available on CUDA
  13.0 drivers, where `NativeGreenContextResources` builds the four partitions
  from equal SM units (`cuDevSmResourceSplitByCount`);
  `MEGAMOE_HYBRID_SM_SPLIT=0|1` still forces the answer.
- `mega_runner.py`, `transport/network_runtime.py`: FlashInfer's network
  runtime (fused replay reset, serving-graph integration).
- `transport/gin_gpu_comm.py`, `gin_gpu_ring.py`, `gpu_runtime_route.py`: an
  optional device epoch pointer, so serving graph replays advance the epoch on
  the GPU. `transport/gin_runtime.py` and `gin_runtime/` (host bridge and its
  pinned build manifest): the Torch NVSHMEM-load allowance above.
- `transport/xnuma.py`: the shared control region and epoch, inputs sent as one
  put per input tensor sized to the bucket (span dispatch), and a sender table
  holding the owner's shadow-segment base (packed and chunked puts add the
  input-span offset). Slot strides and peer-visible addresses come from the
  shared region; record contents and local scratch from the call layout.
- Tests: `test_compact_tokens.py` checks the FlashInfer ABI;
  `test_tuned_table_layout.py` skips the tuner / merge tests (tools not
  vendored); `test_utility_policy.py` drops the EP8 `gin_hybrid` profile
  check. `test_nccl_only.py` fails here by design: the FlashInfer bootstrap
  support module imports NVSHMEM bindings.

## History

`aa968e6` anchor table and residency knobs; `b2fd4ca` EP16 across two hosts,
K1/K2 weight L2 prefetch, forwarder split; `29f8a02` K2 stage-release fence
(first found and fixed in FlashInfer, ABI `2814542011117`); `7ce815e` push
dispatch, t=0 FC1 prefetch, packed EP16 dispatch, device-independent backend
rule; `db07ca3` and `9ea1198` power-law-gated anchors, layout- and
device-keyed tables, 8-warp K2 tail reclaim; `9ff486ec` K1 reset-barrier
elision, hot-expert grouped K1 publish, RLC at EP > top-k, chunked p2p_split
dispatch, owner combine, owner_bf16 default.

### 2026-12-08 Sync (ABI 2814542101120)
- Synced merged 156-SM (RTX PRO 6000D EP4/EP8 DSv4.1 + GLM-5.3) and 110-SM (RTX PRO 5000 EP8 GLM-5.3 + DSv4.1) tuned tables (`tuned_table.json`).
- Wired per-entry `eviction_for` weight/activation eviction policies in `tuned_table.py` and `api.py`.
- Added `XNUMA_CHUNKS_MAX_TOKENS = {8: 384}` DCQCN stall guard and `K1_T0_PREFETCH_MAX_EP = 16` in `heuristic.py`.

### 2026-12-08 Sync — Standalone `9ff486ec..8b38335e` (ABI 2814542181120)
- Synced standalone `hanyueh/sm120-nvfp4-split` through commit `8b38335e` (B3 fused single-kernel decode for `p2p_split` `T <= 16` with `s=8, c=1` and 10-stage SMEM cap lift; PDL graph edge upgrades `K1 -> K2_drain` and `K1 -> fwd`; per-tile streaming return `tile_fwd` enabled at `T >= 32` and fused `T <= 16`; `t=0` FC1 weight L2 prefetch in xnuma sender; flagged records `rflags` support; warp-specialized sender).
- Updated `runtime.py` shim and `runtime/green_context.py` for fused single-kernel `p2p_split` execution (`skip_green_binding`, `early_forwarder`, `xnuma_t0_pf`, `tile_fwd` wiring) while preserving FlashInfer outer CUDA-graph child-node capture and shared-region `xnuma` deviations.

### 2026-12-09 Sync — Standalone `8b38335e..5d1bfdb0` (ABI 2814542191120)
- P0 VRAM fix: replaced `shared::cluster` with `shared::cta` in `support/src/ptx_helpers.py` and shipped `-DNDEBUG` `gin_device.bc` (`build_manifest.json`), eliminating `__cuda_syscall_cp_async_bulk_unicast` / `__assertfail` stack bloat.
- P1 VRAM fix: compacted `XnumaLayout.ret_cta_slots` / `ret_stride` for `tile_fwd`, `ocomb`, and `rlc`, and 4 KiB page-aligned `gin_bridge.py` `SEGMENT0`.
- Opt-in low-VRAM `MEGAMOE_XNUMA_DIRECT_RET=1` (`put_fused_thread0` / `quiet_thread0`, `ret_stride == 0` when all workspace buckets use `tile_fwd` without `ocomb`/`pack`).
- Vendored shared pure-Python `tuning_space.py` for offline tuning parity with standalone `tune_table.py`.

### 2026-12-18 Sync — Standalone `ba6ad1a2` (Single-Session Auto Bridge P2P)
- Synced `transport/xnuma_bridge.py` (dense `counts[E] + lists[E][T]` record layout, adapted for FlashInfer exact `input_regions` slice copy, disjoint per-bucket `reserved_base_offset`, and runtime `fused_k3_out_addr`), `transport/gin_bridge.py`, `kernel_fc2_combine.py`, `runtime/parallelism.py`, `runtime/whole_graph.py`, `runtime/green_context.py`, and `transport/xnuma.py`.
- Wired single-session automatic Bridge P2P (`MEGAMOE_XNUMA_BRIDGE_P2P=auto|1|0`, `MEGAMOE_XNUMA_BRIDGE_MAX_TOKENS=4`) into `flashinfer/moe_ep/shims/sm120/nvfp4_split_cutedsl/{comm.py, runtime.py}` so `T <= 4` buckets use Bridge P2P and `T >= 8` buckets use GIN within the same `PeerMemorySession`.

### 2026-12-24 Sync — Standalone `0f3c8a1b` (Weight-Scale Eviction & Cleanup, ABI `2814542201120`)
- Synced standalone `hanyueh/sm120-nvfp4-split` through `0f3c8a1b` (`25ecc5dc` + `02051a45` + `0f3c8a1b`):
  - `25ecc5dc` (ABI `2814542201120`): apply `cache_policy=weight_cache_policy` to decode weight-scale TMA loads (`max_tokens_per_rank <= 64`) across `kernel_fc12.py`, `kernel_fc2_combine.py`, and `kernel_fc2_combine_n16_dual.py`, and update `ep8_2numa` DSv4.1-Flash `T=16/32/64` `tuned_table.json` entries to `weight_eviction_policy=evict_first`.
  - `02051a45`: deduplicate 3x `compact_token_rows` copies in `kernel_fc12.py` and `kernel_fc2_combine.py`, clean dead `use_2cta_instrs`/`use_tma_store` branches, and harden proven SM120 runtime defaults across `token_comm.py`, `kernel_k2_finalizer.py`, `runtime/fused_fill.py`, `runtime/green_context.py`, `runtime/whole_graph.py`, and `transport/xnuma.py`.
  - `0f3c8a1b`: harden the 9 remaining ablation env vars in `transport/xnuma_bridge.py` (`9 -> 0`).
- Preserved all FlashInfer NVFP4 adaptations, including `comm_backend="gin"` (`gin_hybrid` / `ibgda_k2_direct_staging` / `network_runtime.py` / `gin_gpu_ring.py`), shared-region `XnumaTransport`, multi-bucket `XnumaBridgeTransport`, and child-node CUDA Graph capture.

### 2026-12-27 Sync — Standalone `0f3c8a1b..e2dcff2a` (ABI `2814542291120`)
- Synced standalone SM120 NVFP4 (`0f3c8a1b` -> `e2dcff2a`, 4 commits: `5e49228e`, `8c279204`, `3a60a828`, `e2dcff2a`) while preserving all FlashInfer multi-bucket, `gin_hybrid` (`comm_backend="gin"`), shared-region `XnumaTransport`, and serving `gin_runtime` adaptations:
  - **Decode & transport (`5e49228e`, `8c279204`)**: `STREAM_RET` arrival-ordered `scatter_k3_stream_kernel` (guarded on `region is layout`), 128-bit K1 landed-chunk mask (`n_cross * chunks <= 128`), `sender->B3` PDL + B3 `fused_tile_n=32`, coalesced K2 progress fence, 2D `(source_j, local_expert)` warp-striped parallel cross-NUMA record unpack, `compact_rec`, and split prefill K2 staged store.
  - **Prefill (`3a60a828`, `e2dcff2a`)**: ported `CHUNK_PACE`, `BALANCED_CHUNKS`, `SPLIT_SENDER_PACE`, `pack_fwd_sm`, and heterogeneous M=128 12-warp K2 (`k1_tile=(128, 128, 128)`, `k2_tile=(128, 64, 128)`, `k2_warps=12`) for EP8 T=512..1024 prefill (`tuned_table.json`).
  - **Shim (`shims/sm120/nvfp4_split_cutedsl/runtime.py`)**: wired `select_xnuma_compact_rec` on per-bucket `XnumaLayout` and `overlap_sender` + `compiled_sender` / `compiled_sender_stage` / `compiled_sender_pace` into `NativeGreenContextGraph.capture`.
  - **FlashInfer multi-bucket & non-RLC fixes**: updated `token_comm.py` dedicated xwait CTA (`_use_dedicated_xwait`, active when `rank_local_combine=False`) to decode `compact_rec` prefix-offset layout; added `+ Int64(SPAN_SEG_OFF)` to chunked `tbl(j, 1)` puts in `transport/xnuma.py` and replaced cumulative `G * epoch` waits with per-chunk monotonic `epoch` stores at `cscr[b] + 32`.

### Standalone sync `e2dcff2a` -> `8b158f8b` (`KERNEL_CACHE_ABI = 2814542311120`)

- Synced standalone `4bb83b10`, `0a934973`, `53a59e4e`, `8b158f8b` onto the FlashInfer
  multi-bucket + single-session auto Bridge P2P integration (`76346c39e`):
  - `kernel_fc12.py`, `api.py`, `tuned_table.py`: enable M=128 K1 tiles
    (`128x64`, `128x128`) alongside M=128 K2 (`epi_reg_cnt=184`, `task_reg_cnt=72`).
  - `rank_local_reduce.py`, `kernel_fc2_combine.py`: whole-warp 128-bit coalesced BF16
    rank-local reducer (`reduce_whole_warp`) for `chunk_hidden % 256 == 0`.
  - `transport/xnuma.py`: lift `CHUNK_PACE` / `BALANCED_CHUNKS` / `SPLIT_SENDER_PACE`
    default to `T >= 512` and dynamic `FWD_WAIT_DISP_QUIET` for EP16 (`N >= 8`, `T == 1024`)
    while preserving FlashInfer multi-bucket `SPAN_SEG_OFF`, `cscr[b] + 32` monotonic
    epoch stores, and `region is layout` `STREAM_RET` guard.
  - `heuristic.py`, `tuned_table.json`, `tuning_space.py`: EP8 `T=512..24576` & EP16
    `T=128..8192` M=128 K1+K2 / RLC / decode retunes, generalized untabulated defaults
    (decode `T <= 256` & prefill `T >= 512`), and aligned `tuning_space.py`.
  - `shims/sm120/nvfp4_split_cutedsl/runtime.py`: enable `p2p_split` + `rank_local_combine=True`
    (with shadowed `rank_combine_ready` buffer and `XnumaLayout(..., rlc=...)`) alongside
    single-session auto Bridge P2P, VRAM P0 (`support/src/ptx_helpers.py` `shared::cta`),
    and the shared `sm120_nvfp4_nvfp4_cutedsl` knob cache & offline tuner.

### Standalone sync `8b158f8b` -> `37eea512` (2026-12-31)
- Synced standalone SM120 NVFP4 (`ef95ad92`, `37eea512`):
  - **Opt-in FP8 cross-NUMA RLC combine (`MEGAMOE_XNUMA_FP8_COMBINE=1`, default off)**:
    - `transport/xnuma_layout.py` & `transport/xnuma.py`: E4M3 + FP32 block-32 scale cross-NUMA RLC combine (`5,760 B` vs `10,240 B` BF16, `-43.7%` wire bytes & ret/stage VRAM), MLP-hoisted RB_COPY batch quantization + hardware `rcp.approx`, fused dequant in `scatter_k3` / `scatter_k3_stream`.
    - Wired into `shims/sm120/nvfp4_split_cutedsl/runtime.py` (`XnumaLayout(..., fp8_combine=...)` on per-bucket layouts and all-RLC shared regions) and fixed `XnumaTransport.__init__` shared-region `rlc` guard (`layout.rlc and not region.rlc`).
  - **Vectorized `scatter_k3_stream_kernel` (`transport/xnuma.py`)**:
    - `K3S_VEC=16` (`H_BLOCKS=1` for `H=5120`) + 128-bit FP8 `_load128_cg`, `K3_WORKERS=2*(sm_count-N)`, warp-0 parallel metadata & `WORLD`-way `RET_PTRS`/`rlc_ready` polling + ballot compaction, hardware `_f32x2_to_bf16x2` + `_store128_cs`, gpu-scope `READY_TOKS` + warp-aggregated `READY_TAIL` + `_load_i64_cg`.
