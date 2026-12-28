# SM120 NVFP4 Split Kernel Drop

## Source

`moe_sm120_nvfp4_split/` comes from `bangyus/cutedsl_megamoe`, branch
`hanyueh/sm120-nvfp4-split`, commit `8b158f8b` (updated from `9ff486ec`). The
FlashInfer delivery uses kernel cache ABI `2814542311119` (standalone
`281454231`). It is not a
byte-identical drop: the FlashInfer deviations are listed below, and the
standalone `tools/sm120_nvfp4_tuning` scripts are not vendored.

The package contract is packed E2M1 NVFP4 x NVFP4 with one E4M3 scale per 16 K
elements, FP32 accumulation and BF16 output. FlashInfer imports it only through
the `flashinfer.moe_ep.shims.sm120.nvfp4_split_cutedsl` adapter; backend code
does not import benchmark runners. See [DECODE_DEFAULTS.md](DECODE_DEFAULTS.md)
for activation ranges and validation limits, and `moe_sm120_nvfp4_split/README.md`,
`SELECTOR.md` and `TUNING.md` for the standalone selector and anchor table.

## 2026-12-29 Sync — Full NVFP4 Drop (`9ff486ec` -> `8b158f8b`) + Tuner / Knob Cache

- Synced standalone `hanyueh/sm120-nvfp4-split` through `8b158f8b` (`ABI 2814542311119`)
  while preserving all FlashInfer multi-bucket, multi-layer, outer-graph-capture, and GIN
  fallback adaptations:
  - **M=128 prefill tiles, B3 fused single-kernel decode, K2 head prefetch, & 12-warp K2 /
    RLC on `p2p_split`** (`kernel_fc12.py`, `kernel_fc2_combine.py`,
    `kernel_fc2_combine_n16_dual.py`, `megamoe_kernel.py`, `k2_head_prefetch.py`, `api.py`,
    `heuristic.py`, `tuned_table.py`, `tuned_table.json`).
  - **128-bit landed-chunk mask, `xnuma` streaming return (`STREAM_RET`), Bridge P2P,
    chunk pacing, compact records, tile forward, direct return, & fused scatter+K3**
    (`token_comm.py`, `transport/xnuma_layout.py`, `transport/xnuma.py`,
    `transport/xnuma_bridge.py`, `transport/gin_bridge.py`, `transport/gin_runtime/gin_device.bc`,
    `runtime/green_context.py`).
  - **Generic untabulated prefill default & shared `tuning_space.py`**: added
    `backends/mega/kernel/sm120/nvfp4_nvfp4_bf16_cutedsl/{knob_cache.py,tuner.py}`, registered
    `sm120_nvfp4_nvfp4_cutedsl` in `flashinfer/moe_ep/tune.py`, and upgraded
    `shims/sm120/nvfp4_split_cutedsl/runtime.py` (`_cached_knobs` precedence, B3 fused
    single-kernel graph capture, `p2p_split` RLC/12-warp K2, `xnuma_fused_k3_out_addr`,
    `xnuma_t0_pf`, and `early_forwarder`/`overlap_sender`/`pack_fwd_sm`).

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
