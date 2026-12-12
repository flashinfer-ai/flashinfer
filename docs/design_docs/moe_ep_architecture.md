# moe_ep Design

`flashinfer.moe_ep` implements expert-parallel MoE layers, communication
backends, and fused kernels.

> For build/test/how-to-extend instructions, see the
> [moe_ep runbook](./moe_ep_runbook.md).
> For the CuTeDSL mega backends' tuning surface, measured performance, and
> benchmark methodology, see
> [shims/sm100/cutedsl_megamoe/TUNING.md](../../flashinfer/moe_ep/shims/sm100/cutedsl_megamoe/TUNING.md)
> (SM100) and
> [shims/sm107/cutedsl_megamoe/TUNING.md](../../flashinfer/moe_ep/shims/sm107/cutedsl_megamoe/TUNING.md)
> (SM107).

Expert-Parallel MoE with two execution modes:

| Mode | Flow | When to use |
|------|------|-------------|
| **Split** | dispatch → inner kernel → combine | Pluggable comm + compute; NVLink one-/two-sided, NCCL-EP, NIXL-EP |
| **Mega** | fused comm + MoE kernel | Single symmetric-memory kernel; no separate Fleet/Handle |

Entry point: `MoEEpLayer(bootstrap, fleet_params, weights, fleet_knobs=(), backend=...)` → `MoEEpSplitLayer`, `MoEEpMegaLayer`, or `MoEEpAutoLayer`.

## Available backends

Backends resolve by name from the config object's `kernel_name` /
`backend_name` field (four registries: mega kernels, split kernels,
`MoEEpCommunication` backends, and Fleet transports; deprecated aliases still
resolve but warn).

### Mega (fused comm + MoE kernel)

Selected via `MegaConfig(megakernel=<config>)`. One symmetric-memory kernel
owns dispatch, expert compute, and combine; output is always BF16
`[num_tokens, hidden]`.

| Backend | Activation | Weight | Output | Arch | Tuning |
|---|---|---|---|---|---|
| `sm100_bf16_nvfp4_bf16_cutedsl` | BF16 | NVFP4 (block-16) | BF16 | SM100/SM103 | same `knobs` surface as the NVFP4 backend |
| `sm100_nvfp4_nvfp4_bf16_cutedsl` | NVFP4 (block-16) | NVFP4 (block-16) | BF16 | SM100 family | `sources/` standard or GenPhase; `knobs=None` uses the default, a dictionary pins controls, and `knobs="auto"` tunes inside `autotune_v2()` before capture |
| `sm100_nvfp4_nvfp4_bf16_cutedsl_legacy` | NVFP4 (block-16) | NVFP4 (block-16) | BF16 | SM100 family | retained implementation; token-count heuristic, pinned knobs or collective tuning under `autotune_v2()`; managed results and MegaMoE file compatibility |
| `sm100_mxfp8_mxfp8_bf16_cutedsl` | MXFP8 (block-32 UE8M0) | MXFP8 (block-32 UE8M0) | BF16 | SM100 family | same `knobs` surface as the NVFP4 backend |
| `sm103_mxfp8_mxfp4_bf16_nvlink_one_sided` | MXFP8 (E4M3, block-32 UE8M0) | MXFP4 (E2M1, block-32 UE8M0, block-major) | BF16 | SM100/SM103 | — (engine geometry from a step's largest token count over the EP ranks, the EP size, routing shape and `sync_protocol`; `knobs=dict` overrides geometry and schedule). CuTe DSL GenPhase kernel over torch symmetric memory on the EP group; `sync_protocol` picks the protocols, with the NVLink one-sided all-to-all's names: `sentinel` (Sentinel, data-as-flag, dispatch and combine), `fence` (the pull dispatch with the Fence combine) or `auto` (default: `sentinel` while a rank's routed rows, tokens per rank x top-k rows of `hidden + hidden // 32` bytes (E4M3 data plus UE8M0 scales), take at most 12 MiB, else `fence`), chosen per step from `MoEEpTensors.runtime_max_tokens_per_rank` (`max_tokens_per_rank` when it is `None`; the same on every rank), among engines compiled per power of two below the capacity, at the capacity and, under `auto`, at the largest count the 12 MiB bound admits, on one workspace that `max_tokens_per_rank` sizes, with one region per protocol; routed activation SwiGLU (optional clamp) or SiTU (`activation="situ"` with `situ_beta` and `situ_linear_beta`; no clamp); optional fused MXFP8 shared expert (`shared_expert="fp8_in_kernel"`, SwiGLU only) |
| `sm107_mxfp8_mxfp4_bf16_nvlink_one_sided` | MXFP8 (E4M3, block-32 UE8M0) | MXFP4 (E2M1, block-32 UE8M0, block-major) | BF16 | SM107 | — (the SM103 backend on Rubin: the same engine geometry, `sync_protocol`, `knobs`, protocols, activations (SwiGLU or SiTU) and optional fused MXFP8 shared expert (`shared_expert="fp8_in_kernel"`, SwiGLU only), with K64 block-scaled MMAs on packed E2M1 routed weights) |
| `sm100_fp8_fp4_bf16_deepgemm` (`deep_gemm_mega`) | FP8 (E4M3, block-32 UE8M0) | FP4 (int8-packed, block-32) | BF16 | SM100 family | — (DeepGEMM selects its own JIT configs internally) |
| `sm90_fp8_fp8_bf16_pull_cutedsl` (`sm90_pull_fp8`) | FP8 (E4M3/E5M2; per-tensor or DeepGEMM-style blockwise scales) | FP8 (same `fp8_scale_mode`) | BF16 | SM90 exactly | same `knobs` surface as the SM100 backends (heuristic table / knob cache / `knobs="auto"`) |
| `sm90_bf16_bf16_bf16_pull_cutedsl` | BF16 | BF16 | BF16 | SM90 exactly | same `knobs` surface as the FP8 pull backend, shared knob cache |
| `sm90_fp8_fp8_bf16_push_cuda` (`sm90_push_fp8`) | FP8 (E4M3) | FP8 (E4M3) | BF16 | SM90 | — (static dimensions/protocol choices only) |
| `sm90_bf16_bf16_bf16_push_cake` | BF16 | BF16 | BF16 | SM90 | — (`capacity_factor`, `dedup_dispatch`, optional `clamp_limit`, `combine_wire` = `prereduced` (default: one pre-reduced bf16 row per (token, source rank), deterministic rank-ordered fp32 sum) or `per_route`; native BF16 end to end: bf16 dispatch payload, Cake-generated WGMMA FC1/FC2 with fp32 accumulation, bf16 combine wire) |
| `sm120_mxfp4_mxfp8_bf16_cake` | MXFP8 (E4M3, block-32 UE8M0) | MXFP4 (E2M1, block-32 UE8M0); optional FP8 E4M3 shared expert | BF16 | SM120 | `transport_table` per EP-rank pair (`all_gin` default; `lsa_where_reachable` / `all_lsa` / explicit tuple: LSA copier CTAs over NVLink / PCIe P2P); `"tuned"` → offline winner from `torchrun --nproc_per_node=<EP> -m flashinfer.moe_ep.tune --dtype sm120_mxfp4_mxfp8` in `FLASHINFER_MOE_EP_KNOB_CACHE`; `"auto"` → setup probe. Compile-time `swiglu_limit`, `codec_overflow_blocks`; one Cake-generated parametric persistent kernel (dispatch, FC1 + SwiGLU, FP8 requant, FC2, return, weighted combine) JIT-compiled per (EP, E, H, I, top-k, capacity), DeepSeek-V4-Flash EP4/EP8 instances in AOT; graph token buckets via `stage_inputs(compile_tokens_per_rank=...)` |
| `sm120_mxfp4_mxfp8_bf16_nosync` | MXFP8 (E4M3, block-32 UE8M0); `activation="mxfp4"`: MXFP4; `"nvfp4"`: NVFP4 (E2M1, block-16 UE4M3 + per-tensor scale) | MXFP4 (E2M1, block-32 UE8M0); NVFP4 (`Nvfp4MoEWeights`) with `activation="nvfp4"` | BF16 | SM120 (12.0) | small-batch option of the configured backend for MXFP8 / MXFP4 activations (`MoEEpLayer(..., backend=<unchanged>, nosync=NosyncOptions())`, with `activation="mxfp8"` or `"mxfp4"`): builds the configured layer as without the option and runs calls whose rank-uniform token bound (`compile_tokens_per_rank`, the captured count under CUDA graph capture, else the all-reduced largest token count) is at most `NosyncOptions.max_tokens_per_rank` (≤ 224) and averages at most `max_tokens_per_expert` on this kernel; needs pre-quantized MXFP4 weights (`PrequantizedMoEWeights`), sharing packed E2M1 weights with cake / cutedsl; off (with a warning) where it cannot run (not CC 12.0, non-MXFP4 weights, cake with its in-kernel shared expert, `quantize_input=False` with `activation="mxfp4"`, unsupported geometry). For NVFP4, configure standalone via `MegaConfig(megakernel=Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig(activation="nvfp4", ...))` with `Nvfp4MoEWeights` (the small-batch `NosyncOptions` switch does not accept `"nvfp4"`). Kernel: one persistent cooperative nvcc kernel per layer (route exchange, dispatch, FC1 + SwiGLU, FC2, push-back, combine; `mma.sync` `kind::mxf8f6f4` / `kind::mxf4` / `kind::mxf4nvf4` swap-AB) with no cross-rank barrier (epoch-tagged release/acquire flags, GIN signal counts); `transport` = `None` (`NosyncOptions` default: the configured cake backend's resolved per-pair table, read at `warmup()` or the first call, else `p2p`) / `p2p` / `auto` (NCCL window: P2P where NCCL maps the pair, NCCL GIN for the rest) / `nic` / a per-pair table; `tokens_per_item` = 8 / 16 / 24 / 32 / 64 (`None` selects 16 or 32 by routed rows per local expert, with a higher crossover beyond 8 ranks when `hidden < 5120`); ≤ 32 ranks, `hidden` ≤ 7936; see the [design notes](moe_ep_sm120_nosync.md) |

The `sm100_bf16_nvfp4_bf16_cutedsl` backend is the W4A16 variant: expert
weights remain packed NVFP4 and expert activations remain BF16, including
the FC1-to-FC2 handoff. For more on this backend's design and performance, see
[Faster-than-light NVFP4 decode—with precision](https://humansand.ai/blog/faster-than-light-nvfp4-decode)
by Ziang Li at humans& ai.

The exported SM90 and SM100 implementations use package-qualified imports
and can coexist in one process. Weight inputs are canonical BF16 `MoEWeightPack`
by default (the FP8 backend quantizes at `preprocess_weights`, the BF16 twin
only re-lays them out); kernel-ready pre-quantized (FP8) or pre-laid-out
(BF16) weights can be supplied instead.

### Split (dispatch → inner kernel → combine)

Composed via `SplitConfig(comm=..., kernel=...)`; any comm backend pairs with
any kernel backend. The comm layer moves tokens (BF16 unless the kernel
backend packs them); the kernel backend computes on this rank's expert shard.

#### Comm backends (dispatch/combine transports)

Comm backends come in two peer kinds, and `MoEEpSplitLayer` accepts either
through `SplitConfig(comm=...)`. They differ in object model, not in role.
Inside the split layer each kind runs on its own path (the Fleet/Handle path
and the MoEEpCommunication path); a backend must be registered as exactly one
kind, and both paths hand the inner kernel the same `SplitKernelContext`:

- **`MoEEpCommunication`** (`core/comm/communication.py`) is a self-contained
  dispatch/combine object: long-lived instances of one EP group (e.g. one per
  MoE layer) share a workspace per layout, and per-step routing state lives in
  that workspace, so rounds on it must not interleave. The NVLink
  backends implement it, with the workspace in
  [symmetric memory](./symmetric_memory.md). `dispatch(hidden_states, topk_ids,
  topk_weights, ...)` returns `ep_size * tokens_per_rank` receive rows with
  their GLOBAL top-k routing (rows without a token carry
  `MoEEpCommParams.invalid_expert_id`); the expert computation weights and
  reduces over its local experts; `combine` sums each token's per-rank results
  on its source rank. Create one with `create_communication(bootstrap,
  MoEEpCommParams(...), backend=<config>)`, or let `MoEEpSplitLayer` create it
  (requires `FleetParams(algorithm=LOW_LATENCY, layout=RANK_MAJOR)`).
  `MoEEpCommParams.dispatch_format` names the `QuantFormat` the activations
  are dispatched in (unquantized `dtype` rows when unset); backends that
  reserve buffers per dispatched byte, such as `nvlink_one_sided`, size them
  from it.
- **`Fleet` / `Handle`** (`core/comm/fleet.py`, `handle.py`) is the native API
  of the NCCL-EP and NIXL-EP backends. It mirrors those libraries' group /
  per-step-handle model and exposes their full surface (EXPERT_MAJOR and HT
  layouts, split send/receive staging, persistent handles for CUDA graphs,
  fault-tolerance masks). `MoEEpSplitLayer` drives `nccl_ep` / `nixl_ep`
  through it, and engines integrate them through it directly.

| Backend | Config | Interface | Transport |
|---|---|---|---|
| `nvlink_one_sided` | `NVLinkOneSidedConfig` | `MoEEpCommunication` | MNNVL symmetric memory; dispatch puts tokens into peers' receive buffers, combine gets results back; up to 256 ranks. `sync_protocol` picks how receivers learn of arrivals: `fence` (completion flags behind a system-scope fence), `sentinel` (they poll a sentinel word that every pushed vector replaces; SM100 / SM103 / SM107, up to 64 ranks; `include/flashinfer/comm/moe_alltoall_sentinel.cuh`) or `auto` (default: `sentinel` for steps of at most 256 tokens per rank that it can carry, else `fence`). Every rank passes the same `sync_protocol`; if any rank cannot run `sentinel`, all of them use `fence`. Kernels follow TensorRT-LLM's (`kernels/moe/communication/`) |
| `cake` | `CakeAlltoAllConfig` | `MoEEpCommunication` | One-sided put/get like `nvlink_one_sided`, running generated Cake kernels (`cake/kernels.py`, `csrc/cake_moe_alltoall*`); SM100/SM103 only |
| `nvlink_two_sided` | `NVLinkTwoSidedConfig` | `MoEEpCommunication` | MNNVL FIFO channels, all-to-all-v (`nvlink_two_sided/kernels.py`, `csrc/nvlink_two_sided_*`); `num_experts % 4 == 0` |
| `nccl_ep` | `NcclEpConfig` | Fleet/Handle | see below |
| `nixl_ep` | `NvepConfig` | Fleet/Handle | see below |

Fleet transports:

| Backend | Config | Transport | Modes | Constraints |
|---|---|---|---|---|
| `nccl_ep` | `NcclEpConfig` | NCCL (nccl-extensions wheel) | LL `EXPERT_MAJOR` / `RANK_MAJOR`, HT `FLAT` | Versioned LL hidden-size admission; see the [NCCL EP 0.3 guide](moe_ep_nccl_ep_03.md) |
| `nixl_ep` | `NvepConfig` | NIXL over UCX device API (GPU-initiated RDMA) | LL `EXPERT_MAJOR` only | needs `BUILD_NIXL_EP=1` (UCX v1.21+ device headers) and `BootstrapConfig.tcp_store`; `max_tokens_per_rank ≤ 1024`; hidden ∈ {2048, 2560, 3072, 4096, 5120, 6144, 7168, 8192}; handles top-k > 8 |

#### Kernel backends (post-dispatch inner compute)

| Backend | Activation | Weight | Output | Arch | Tuning |
|---|---|---|---|---|---|
| `identity` (`IdentityConfig`) | passthrough | none | dispatch tensor unchanged | any | — |
| `fused_moe` (`FusedMoeKernelConfig`) with `TrtllmBf16Config` | BF16 | BF16 | BF16 | SM100 family | inner `MoELayer` AutoTuner: per-runner tactic search + cross-backend winner per token bucket, up to `ExecutionConfig.tune_max_num_tokens` |
| `fused_moe` with `TrtllmFp4Config` | NVFP4 (block-16) or MXFP8 (block-32), quantized post-dispatch in the bridge | NVFP4 or MXFP4, respectively | BF16 | SM100/SM103/SM107 | same `MoELayer` AutoTuner |
| `fused_moe` with `CuteDslConfig` | NVFP4 (W4A4), MXFP8 (W4A8), or BF16 (W4A16); W4A8 may use pre-dispatch packed payloads with `mxfp8_dispatch=True` | NVFP4/MXFP4 | BF16 | SM100/SM103 (W4A4/W4A16 also SM107) | same `MoELayer` AutoTuner |

`fused_moe` prepares weight views for each configured compute backend. For
NVFP4×NVFP4 or MXFP4×MXFP8, `BackendOptions(candidates=(CuteDslConfig(), TrtllmFp4Config()))`
lets `MoELayer` compare eligible compute backends and cache its winner per
token-count bucket. A singleton retains explicit backend selection. This
comparison times local compute, not EP dispatch/combine; warm up each input
shape before graph capture. The W4A8 split kernel requires
hidden and intermediate sizes to be multiples of 128.

## How tuning works

Two independent tuning systems, matching the two execution modes:

- **Split** kernels tune through the generic FlashInfer `AutoTuner`: each
  `fused_moe` runner enumerates kernel *tactics*, the tuner times them per
  token bucket (up to `ExecutionConfig.tune_max_num_tokens`), and `MoELayer`
  additionally picks a cross-backend winner per bucket. Nothing moe_ep-specific
  — see the fused_moe docs.
- **Mega** CuTeDSL kernels tune through the moe_ep-owned **knob** system
  described below. The knob space is larger than a tactic id (tile, cluster,
  warp-role, and scheduling choices that must be fixed at `cute.compile` time)
  and every measurement is a **collective** — the fused kernel spans all EP
  ranks, so candidates must compile and launch in lockstep on every rank.

### Retained NVFP4 knob resolution

This section describes `sm100_nvfp4_nvfp4_bf16_cutedsl_legacy`. Retained BF16,
BF16/MXFP8 and BF16/NVFP4 use the same v2 controls with their own native grids
and measurement. For sources-backed standard and GenPhase, see
[their tuning notes](../../flashinfer/moe_ep/shims/sm100/cutedsl_megamoe/TUNING.md)
and [the managed tuner](autotuner_v2.md).

The retained implementation's `knobs` accepts four values; resolution happens
when the symmetric-memory session is created. Automatic selection runs during
warmup or a Python forward under the active v2 context:

```mermaid
flowchart TD
    A["MegaConfig(megakernel=cfg)"] --> B{"cfg.knobs?"}
    B -- "dict" --> C["validate via tuner.is_valid<br/>→ pin exactly these knobs"]
    B -- "None (default)" --> N["use built-in defaults<br/>without cache lookup"]
    B -- "cache" --> D{"knob cache hit?<br/>FLASHINFER_MOE_EP_KNOB_CACHE<br/>key: device, dtype, world_size,<br/>geometry, combine_dtype + max_tokens bucket"}
    D -- "hit" --> E["use recorded winner<br/>(pure dict lookup — no compiles,<br/>no collectives)"]
    D -- "miss" --> F["tuner.default_knobs(max_tokens)<br/>measured token-count profiles<br/>(NVFP4: 4 profiles, MXFP8: 2)"]
    B -- "auto" --> G["collectively check compatible v2/file records"]
    G -- "hit" --> K
    G -- "miss, tuning enabled" --> H["COLLECTIVE candidate sweep<br/>(shim/autotune.py)"]
    G -- "miss, replay" --> N
    H --> I["per candidate, on every rank in lockstep:<br/>cute.compile → barrier →<br/>timed launches → barrier"]
    I --> J["all-reduce per-candidate time with MAX<br/>(slowest rank = real collective latency)<br/>→ argmin winner identical on all ranks"]
    J --> K["apply winner to the session"]
    K --> L["publish selected record through v2<br/>and export the MegaMoE compatibility file"]
    C --> M["cute.compile session<br/>(memoized per knobs+geometry)"]
    E --> M
    F --> M
    N --> M
```

The knobs split into two classes (`shims/sm100/cutedsl_megamoe/pre_unification/tuner.py`):

- **correctness knobs** change a code path or the output and must be kept at
the validated value: `mma_tiler_mnk`, `cluster_shape_mnk`,
`token_back_mode`, `load_balance_mode`, `non_ubulk_fc2_store`, and
`in_kernel_fc2_reduce` (ikr — makes the accumulation order
nondeterministic); the knobs may select it, but only when the config sets
`enable_in_kernel_fc2_reduce=True`, so leaving `enable_in_kernel_fc2_reduce`
at `False` keeps the session bit-reproducible.
- **perf knobs** are output-neutral and free to sweep: `group_hint`,
  `flag_batch`, `epi_flag_batch`.

A validity predicate (`tuner.is_valid`) mirrors the kernel team's
`inference_solver.filter_invalid` rules, so sweeps only enumerate
compilable combinations.

### Detailed example: `sm100_nvfp4_nvfp4_bf16_cutedsl_legacy`

**1. Default (**`knobs=None`**).** Use built-in defaults without reading tuning
caches or running a search.

**2. Cached (**`knobs="cache"`**).** The session resolves the knob cache first;
on a miss it falls back to four measured token-count profiles keyed on the
compile-time buffer capacity (`max_tokens_per_rank * world`):

| bucket | profile |
|---|---|
| < 512 | small-batch latency: 128-wide N tile, `token_back_mode="epi_warps"` |
| 512–1023 | mid: `reuse_dispatch_warps` |
| 1024–2047 | mid-large: 256-wide N tile, `standalone_warps` |
| ≥ 2048 | large throughput: `flag_batch=8`, `reuse_dispatch_warps` |

`in_kernel_fc2_reduce` defaults to the value of `enable_in_kernel_fc2_reduce`

**3. Pinned (**`knobs=dict`**).** E.g. a winner from the kernel team's tester
sweep:

```python
Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
    intermediate_size=2048, top_k=8,
    kernel_name="sm100_nvfp4_nvfp4_bf16_cutedsl_legacy",
    knobs={"mma_tiler_mnk": (256, 128, 256), "cluster_shape_mnk": (2, 1, 1),
           "token_back_mode": "reuse_dispatch_warps", "flag_batch": 8,
           "group_hint": 512, "epi_flag_batch": (2, 4),
           "load_balance_mode": "atomic_counter",
           "in_kernel_fc2_reduce": False},
)
```

**4. Automatic (`knobs="auto"`).** Warm up on every EP rank inside
`autotune_v2()` to search. The retained NVFP4 grid has 12 deterministic choices,
or 24 when in-kernel reduction is permitted. Compatible cached winners avoid a
search. Replay misses use the existing capacity heuristic. Enabled tuning
requires a matching capacity and live-token workload; replay retains compatible
bucket fallback.

Default timing is unchanged: retained NVFP4, BF16 and BF16/MXFP8 use three
warmups and ten synchronized host-time samples; BF16/NVFP4 uses its existing
private CUDA-graph event sampler. Each score is the maximum of rank-local
medians. Explicit v2 measurement policies select the requested eager or graph
timing instead. `graph_timing` overrides and v2 input bucketing are rejected.

Selection belongs to the workspace. Later tuning replaces a captured default
workspace while retaining its old storage for existing graphs. Explicit handles
keep their storage; create another handle before changing a captured one.
Steady prepared forwards do not repeat cache lookup or selector collectives.

**5. Offline CLI (the intended production flow).** Run the same sweep outside
the engine, with the production EP world size, GPU model, and geometry:

```shell
torchrun --nproc_per_node=4 -m flashinfer.moe_ep.tune \
    --dtype nvfp4 --implementation legacy --kernel-variant inference \
    --hidden 7168 --intermediate 2048 \
    --num-experts 256 --topk 8 --max-tokens 8 512 2048
```

Winners land in the JSON knob cache (default
`~/.cache/flashinfer/moe_ep_knob_cache.json`; override or disable with
`FLASHINFER_MOE_EP_KNOB_CACHE`), keyed by (device, dtype, world_size, hidden,
intermediate, num_experts, topk, combine_dtype) plus a `max_tokens` bucket
(exact bucket when present, else the smallest recorded bucket ≥ the request,
else the largest below). The engine then constructs the layer with the
explicit `knobs="cache"` and gets the tuned winner as a pure lookup — no
compiles, no collectives, no timing on the hot path. Nondeterministic ikr
candidates are excluded from the CLI sweep unless
`--allow-nondeterministic` is passed.

Measured results, methodology, and the full knob reference live in
[shims/sm100/cutedsl_megamoe/TUNING.md](../../flashinfer/moe_ep/shims/sm100/cutedsl_megamoe/TUNING.md).

## Layout

```text
moe_ep/
  config.py, tensors.py, weights.py, layer.py, algo_knobs.py, errors.py
  core/{comm,kernel,runtime,validation}/
  modes/{split_layer,mega_layer,config}.py
  backends/split/{comm,kernel}/
  backends/mega/kernel/<sm>/<dtype_backend>/
  shims/<sm>/<implementation>/
  kernels/{cutedsl_megamoe,kimi_k3,cake,flashinfer}/
  batch_invariant/
```

Backends retain SM and datatype dispatch. Shims own provider adaptation,
workspace preparation, compilation and tuning. Kernels are grouped by their
source/update owner. The CuTe DSL provider export mirrors `sources/` and
`pre_unification/`, with one copy of their shared dependencies. Its combined
vendoring record and manifest distinguish component pins from shared runtime
provenance. Independently maintained SM120 drops keep their own records.

See [the source layout](../../flashinfer/moe_ep/kernels/README.md) for the
provider and native implementation directories.

### Import path changes

The old `kernel_src/` and `cute_dsl/megamoe/` packages have been removed.
Update direct imports and `python -m` commands using the following mapping.
Paths are relative to `flashinfer/moe_ep/`; each former provider package and
its `shim/` subpackage map to the same adapter package.

| Old package | New package |
|---|---|
| `kernel_src/sm100/cutedsl_megamoe/` | `shims/sm100/cutedsl_megamoe/pre_unification/` |
| `kernel_src/sm100/next_cutedsl_megamoe/` | `shims/sm100/cutedsl_megamoe/sources/` |
| `kernel_src/sm107/next_cutedsl_megamoe/` | `shims/sm107/cutedsl_megamoe/` |
| `kernel_src/sm90/pull_style_cutedsl_megakernel/` | `shims/sm90/cutedsl_megamoe/` |
| `kernel_src/sm120/split_cutedsl_megakernel/` | `shims/sm120/split_cutedsl/` |
| `kernel_src/sm120/nvfp4_split_cutedsl_megakernel/` | `shims/sm120/nvfp4_split_cutedsl/` |
| `kernel_src/sm120/swapab_cutedsl_megakernel/` | `shims/sm120/swapab_cutedsl/` |
| `kernel_src/sm100/kimi-k3-megamoe/` | `shims/sm100/kimi_k3/` |
| `kernel_src/sm100/_kimi_k3_megamoe.py` | `shims/sm100/kimi_k3/` |
| `kernel_src/sm90/cake_bf16_megamoe/` | `shims/sm90/cake_bf16/` |
| `kernel_src/sm120/cake_mxfp4_megamoe/` | `shims/sm120/cake_mxfp4/` |
| `kernel_src/sm90/push_style_megamoe/` | `shims/sm90/push_style_megamoe/` |
| `kernel_src/blackwell_bf16_rank_major/` | `kernels/flashinfer/bf16_rank_major/` |
| `cute_dsl/megamoe/bf16_nvfp4/` | `kernels/flashinfer/bf16_nvfp4/` |

For example, `kernel_src.sm100.cutedsl_megamoe.shim.nvfp4` becomes
`shims.sm100.cutedsl_megamoe.pre_unification.nvfp4`, with the common
`flashinfer.moe_ep.` prefix. Raw source imports use the corresponding
`kernels/` tree.

Public `flashinfer.moe_ep` imports remain available. Unsuffixed SM100 NVFP4
and MXFP8 selectors now select `sources/`; retained NVFP4 has the `_legacy`
suffix. The `_next` selectors and deprecated `nvfp4_cutedsl` / `mxfp8_cutedsl`
aliases are removed. Former `_next` tuning records retain their compatible
identities through the rename. Records for the removed legacy MXFP8
implementation do not apply to its replacement. Layout changes alone do
not invalidate the unchanged implementations' tuning records.

Kernels register via `@register_split_kernel` / `@register_mega_kernel` when `backends` is imported; communication backends and comm fleets register when their `communication.py` / `fleet.py` is imported from `__init__.py`.

## Core types

| Type | Role |
|------|------|
| `BootstrapConfig` | `world_size`, `rank`, `stream`, `nccl_comm`, `tcp_store`, optional `process_group` (EP comm; defaults to WORLD), `auto_bootstrap=True` |
| `FleetParams` | EP sizing only (no weights); split transport fields (`algorithm`, `layout`, `dtype_bytes`) default and are ignored by mega |
| `MoEEpTensors` | `hidden_states`, `topk_ids`, `topk_weights`; optional `scales`, `fc1_alpha`, `fc2_alpha`, `fc1_norm_const`, `fc1_activation_per_token_scale`, `recv_count`, `num_tokens_per_expert` |
| `MoEWeightPack` | Canonical `w13` / `w2` (+ optional `w13_scale` / `w2_scale`); required `weights` arg at layer construction; `dummy_moe_weights()` for comm-only split |
| `MoEEpMegaWorkspace` | Public, layer-bound capacity-profile handle returned by `MoEEpMegaLayer.create_workspace()`; do not construct directly |
| `SplitConfig` | `comm` + `kernel` slots (default `NcclEpConfig` + `IdentityConfig`) |
| `MegaConfig` | `megakernel`, `quantize_input`, `preprocess_weights`, optional `transformed_weights` |
| `AutoConfig` | Explicit Mega/split candidates, with an optional candidate index to force one |
| `MoEEpAutoWorkspace` | A prepared input profile, selected complete EP plan, and storage retained for its captures |
| `FleetAlgoKnobFaultTolerance` | Opt-in rank masking (`enabled`, `timeout_ms`, reconcile budgets) — see **Fault tolerance** |

**Split:** pass `SplitConfig(comm=..., kernel=...)` or a comm string/config (kernel defaults to `IdentityConfig`). `fleet_knobs` tune Fleet transports. The Fleet (or `MoEEpCommunication`) is lazy-created on first `forward()`; Fleet transports get a new Handle per forward. CUDA-graph capture goes through `create_graph_state()` for both kinds of comm backend; a `MoEEpCommunication` is already long-lived, so its graph state only pins the bound buffers, and `create_graph_state()` rejects backends with `supports_cuda_graph=False`. `MoEEpSplitLayer.enable_timing` optionally records per-stage GPU ms (`MoEEpSplitLayer.STAGES`: quantize, dispatch, compute, combine) in `last_timings_ms`; `stage_hook` brackets the same stages without synchronizing, for timing under CUDA graph capture.

**Split compute:** the `fused_moe` kernel bridges the 3D EP dispatch buffer to `flashinfer.fused_moe` (a token-major `MoEActivationPack`) via `backends/split/kernel/fused_moe/bridge.py`:

- LL **EXPERT_MAJOR** — `[num_local_experts, cap, hidden]` (`cap = max_tokens_per_rank * world`), each row pre-assigned to one expert; the bridge synthesizes `top_k=1` / `final_scales=1` and **combine owns the real top-k reweight**.
- LL **RANK_MAJOR** / **HT FLAT** — `[world, max_tokens_per_rank, hidden]` carrying received `topk_idx` / `topk_weights`; the runner uses the real `top_k` with non-local picks masked to weight 0, and combine just sums across ranks.

BF16, W4A4, W4A8, and W4A16 are supported through the unified compute path (`MoEConfig.quant` weight/activation `QuantFormat` pair); quantized activations are prepared in the bridge, and W4A8 optionally packs its MXFP8 payload before dispatch (see **Available backends**).

### Batch-invariant BF16 MegaMoE

Batch-invariant execution supports the SM100/SM103/SM107 BF16 CuTeDSL
MegaMoE backend, selected explicitly through `MegaConfig`. SM107 requires native
`sm_107a` compilation and a CUDA/CuTe launcher with oversized shared-memory
support; multi-GPU NVLink execution also needs a Rubin-aware NCCL.

```python
from flashinfer.moe_ep import (
    MegaConfig,
    Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig,
)

backend = MegaConfig(
    megakernel=Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=intermediate_size,
        top_k=top_k,
        batch_invariant=True,
        apply_routing_weights_before_fc2=True,
    ),
)
```

For fixed weights, per-token input values and precomputed routing IDs and
weights, this mode preserves finalized output bits when the surrounding batch
changes. The guarantee applies within the same GPU architecture, software and
compiler versions, and EP topology and expert placement. Router computation is
outside this API's guarantee. It does not promise bitwise agreement with regular
MoE kernels, another backend, or another precision.
Live routing IDs must name existing global experts or use `-1` for dropped
slots. Dropped slots contribute zero, including when their unused routing
weight is NaN; they do not read a prior invocation's combine cells.

Batch-invariant mode disables in-kernel FC2 atomic reduction and uses an ordered
finalizer. `FinalizeMode.NONE` selects a separate deferred-output numerical class;
its buffer and routing-weight contract is described below.
Permitted tile geometries preserve the same ordered K16 accumulation,
activation and routing-weight placement. In particular,
`apply_routing_weights_before_fc2` selects a numerical calculation: keep its
value fixed when comparing batches. Create a new layer to change numerical
settings after construction; mutating a configuration does not update an
existing layer's compiled plans or captured graphs. Autotune, cached knobs and
heuristic fallbacks must all satisfy the batch-invariant configuration restrictions.
Changing communication scheduling alone may remain eligible where it preserves
that calculation.

The tile family admits M128/M256, N128/N256 and K64/K128/K256. M128 uses one CTA
with `cluster_shape_mnk=(1, 1, 1)`; M256 uses paired CTAs with
`cluster_shape_mnk=(2, 1, 1)`. Tile K must divide both hidden and intermediate
sizes after rounding each up to 64, preserving the original padded K16 trace.
Every selected plan must fit at least one A/B pipeline stage in shared memory:
232448 bytes per CTA on SM100/SM103 or 334848 bytes in SM107 oversized mode.
`flag_batch=1`, `epi_flag_batch=(1, 1)` and `group_hint=None` remain fixed.
Static and atomic-counter task assignment and the three token-back carriers
remain eligible, giving up to 72 plans before shape and resource filtering.
Integer task counters do not accumulate output values. An unrecognized knob or
numerical implementation is rejected rather than silently admitted.

An `AutoConfig` containing a batch-invariant candidate rejects ordinary or
unsupported candidates and candidates with different numerical recipes, expert
geometry or routing-weight placement, even with a pinned candidate index.
Candidate selection cannot silently fall back to an ordinary calculation.
A backend must also implement the complete-EP selection contract before it can
participate in that outer selection.

#### Arithmetic fingerprint and Lean model

The arithmetic receipt is available as `layer.batch_invariant_fingerprint`
(`None` in ordinary mode) and without constructing a layer:

```python
from flashinfer.batch_invariant import fingerprint

receipt = fingerprint(
    "megamoe_bf16",
    hidden=hidden_size,
    intermediate=intermediate_size,
    top_k=top_k,
    num_experts=num_experts,
    apply_routing_weights_before_fc2=True,
    gate_up_clamp=None,
    arch="sm_100",  # sm_103 / sm_107 also supported; defaults to the active device
)
```

`moe_ep/batch_invariant/spec.py` builds ordered terms for the actual computation:
K64 stages containing four BF16 K16 MMA steps (including padded steps and a
distinct first-step initializer), the FP32 activation and its NaN-propagating
clamps, the BF16 handoff and FC2 wire, and the fixed slot-order FP32 sum or FMA.
The BI activation runs this same chain through a device backend with pinned
`ex2.approx.ftz.f32`, `rcp.approx.ftz.f32` and RN/no-FTZ ALU operations.
As in ordinary MegaMoE, the effective clamp is `abs(gate_up_clamp)`, so opposite
signs of the same clamp magnitude share a receipt. FP32 constants are identified
by bits, including the negative-zero lower bound of a zero clamp.
Early and late routing-weight placement have different fingerprints. All
admitted tile/schedule/carrier plans of one calculation share one fingerprint. Batch,
capacity, packing order and pointers are absent from the receipt; input and
weight values and ordered routing slots remain runtime inputs.

The digest binds component terms and their composition rather than expanding a
full dense FFN expression. It is a specification identifier, not a source hash or
a proof certificate. Admission-policy version 3 caches also match this arithmetic
digest; older-policy entries and entries with a missing or mismatched digest
are not reused. The arithmetic specification remains version 1.

`batch_invariant/lean/BIKernels/MegaMoE.lean` proves the K64-to-K16 lowering,
configuration agreement, token permutation/sub-batch invariance and logical
placement preservation under an inverse address map, unique logical cells and
correct publication of their values. Generated
cases couple the Python and Lean S-expressions; the project axiom checker rejects
`sorry` and any new axiom outside the existing policy. The model does not verify
the internals of MMA or approximate instructions, compiler lowering, CUDA memory
ordering, barriers or remote communication. Those remain hardware assumptions
checked by independent device conformance and the cross-plan/batch GPU suite.
NaN payloads are not interpreted by the exact CPU arithmetic model; device
scalar/packed agreement checks their observed representations separately.

From the repository root, regenerate and check the formal cases with:

```bash
python -m flashinfer.moe_ep.batch_invariant.lean_cases
pytest tests/batch_invariant/test_megamoe_lean.py
pytest tests/moe_ep/test_bf16_megamoe_spec.py
pytest tests/moe_ep/test_bf16_megamoe_batch_invariant.py --full
```

The Lean build, conformance executable and axiom-policy checks run when the
pinned Lean toolchain is installed; without it, the generated-file consistency
test still runs. Keep a fingerprint with its FlashInfer/compiler versions,
architecture, EP topology and expert placement when recording an output receipt.

### Batch-invariant NVFP4 MegaMoE

Set `batch_invariant=True` on
`Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig` or
`Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig`. The mode reuses the existing
legacy, standard and GenPhase kernels with explicit arithmetic branches.
SM100/SM103 and SM107 have separate receipts; cross-architecture output
equality is outside the guarantee. The numerical implementation is also part
of the receipt, so legacy, standard and GenPhase candidates are not mixed.

The geometry allowlist is explicit; the alternative K stages below apply only
to standard inference and compatible shapes:

| Architecture | Implementation | Tile M/N/K | Cluster M/N | Instruction K |
| --- | --- | --- | --- | --- |
| SM100/SM103 | legacy | 256/128/256 | 2/1 | 64 |
| SM100/SM103 | standard | 256/128/128 or 256/128/256 | 2/1 | 64 |
| SM100/SM103 | GenPhase | 256/128/256 | 4/1 | 64 |
| SM107 | standard | 256/128/256 or 256/128/512 | 2/1 | 128 |
| SM107 | GenPhase | 256/128/256 | 4/1 | 128 |

BI pins the MMA N descriptor and matching peer-CTA input mapping instead of
changing instruction shape with the number of live tokens. Each accumulator
uses one initialization instruction followed by ordered native K steps,
including the selected stage's zero padding. Standard SwiGLU, the FP32 global
scale multiplications, the per-16 E4M3 scale and E2M1 conversion, and the BF16
FC2 wire follow the shared ordered specification. Separate finalization starts
at +0 and visits every original route slot, using add for early routing weights
or FMA for late weights. Invalid slots replace both operands with zero before
the operation, without reading stale payloads.

The core computation takes packed NVFP4 values and their block scales as inputs.
The specification also describes the optional BF16 input staging to that
boundary. BI staging always uses the fixed fused offline recipe; it does not
fall back to a different Torch quantizer. It requires aligned contiguous CUDA
BF16 activations and routing tensors. Prequantized callers provide the packed
inputs and scales directly. Weight preprocessing stays outside the batch-varying
execution; weights, scales, routing and global scale tensor values must remain
the same when comparing batches.

Both routing-weight placements and `gate_up_clamp` are supported as separate
numerical classes. The three per-expert FP32 scale tensors remain runtime
inputs; omitted public values become tensors of ones. The calibrated
`input_norm_const` is part of the receipt. Custom SwiGLU and SiTU are distinct
classes. Blackwell legacy and standard additionally admit per-token FC1 scales.
Legacy and standard admit quantized combine wires; deferred output and CAKE have
the narrower ABI restrictions in the numerical-variant table below. In-kernel
atomic FC2 reduction remains rejected. Default and persistent ordered
finalization are supported where the backend exposes them; GenPhase retains
default finalization and its epilogue carrier. Integer task assignment and
admitted carriers may vary without changing the receipt; flag batching remains
fixed. Additional K stages must preserve both original padded extents.
Autotune candidates, cached winners and pooled
workspaces are checked against this same policy and arithmetic fingerprint.

`layer.batch_invariant_fingerprint` returns the actual receipt. A device-free
query supplies the architecture and implementation explicitly:

```python
from flashinfer.batch_invariant import fingerprint

receipt = fingerprint(
    "megamoe_nvfp4", hidden=384, intermediate=192, top_k=3, num_experts=4,
    arch="sm_100", implementation="legacy", input_norm_const=1.7,
    apply_routing_weights_before_fc2=True, gate_up_clamp=2.5,
)
```

`moe_ep/batch_invariant/nvfp4_spec.py` and the independent Lean model describe
the compositional trace. Generated cases compare their ordered terms, including
input/FC1 quantization, native K steps and masked finalization. As with BF16,
opaque MMA and approximate-instruction semantics, generated CUDA and distributed
publication require device validation. Tests compare output representations
across batches, plans and graph replays within each class; numerical oracles
check accuracy separately. Keep software/compiler versions and the fixed EP
topology/expert placement with every receipt.

### Batch-invariant MXFP4 MegaMoE

Set `batch_invariant=True` on the existing MXFP4-weight configs. Blackwell
SM100/SM103 supports MXFP8 E4M3 activations with MXFP4 weights
(`quant_kind="mxfp4_mxfp8"`); Rubin SM107 additionally supports MXFP4 activations
(`quant_kind="mxfp4"`). Both standard and GenPhase reuse their existing kernel
folders. Blackwell mixed GenPhase uses
`Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(kind="mxfp4_mxfp8", kernel_variant="genphase", batch_invariant=True)`;
the dedicated `Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig` selects standard.
Rubin uses `Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig` or
`Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig`. Rubin GenPhase retains its
explicit cluster `(4, 1)` and bulk FC2 requirements.

The allowlist fixes M256/N128, one paired-CTA instruction group, and
hidden/post-activation intermediate widths divisible by 128:

| Architecture | Quantization kind | Instruction K | Stage K | Standard / GenPhase cluster |
| --- | --- | --- | --- | --- |
| SM100/SM103 | MXFP4 weights / MXFP8 E4M3 activations | 32 | 128 or 256 | `(2, 1)` / `(4, 1)` |
| SM107 | MXFP4 weights / MXFP8 E4M3 activations | 64 | 128 or 256 | `(2, 1)` / `(4, 1)` |
| SM107 | MXFP4 weights / MXFP4 activations | 128 | 256 or 512 | `(2, 1)` / `(4, 1)` |

Each native MMA fold keeps its initialization instruction, K order and full
stage padding. FC1 quantization uses UE8M0 scales per 32 values, with a fixed
logical low-half/high-half amax order, explicit round-up scale conversion,
BF16 scale round-trip, approximate reciprocal and soft mask. BF16 input
staging has its own specified normal-scale floor and omits that soft mask.
BI always uses the pinned fused stager for aligned contiguous inputs; a
prequantized caller supplies the packed data and scales directly. Hardware
E2M1 conversion preserves negative zero, including when a negative value rounds
to zero; a Torch numerical quantizer may encode that zero with the other sign.

Standard/custom SwiGLU, SiTU, optional SwiGLU clamp and early/late routing
weights are separate numerical classes. MX classes do not accept NVFP4's
global normalization or per-expert alpha/norm tensors. Standard inference admits
quantized combine; Blackwell standard additionally admits BF16 deferred output.
IKR, CAKE, N64/N256, mixed-CGA launches and non-default flag batching remain
rejected. Integer task assignment and admitted carriers may change. The second
K value in the table is a standard-only alternative with equal-padding and
output-mode guards; GenPhase keeps its first K. Blackwell standard also admits
its existing persistent live-count finalizer; Rubin retains its existing
finalization interface.

`layer.batch_invariant_fingerprint` returns the actual receipt. The public
query uses `fingerprint("megamoe_mxfp4", hidden=, intermediate=, top_k=,
num_experts=, arch=, quant_kind=, implementation=,
apply_routing_weights_before_fc2=, gate_up_clamp=)`. Quantization kind,
architecture, implementation and routing-weight placement define distinct
classes. Batch size, capacity and eligible scheduling choices are excluded.
Autotune, native/managed caches and pooled workspaces keep this numerical
identity; existing NVFP4/BF16 receipts remain unchanged.

`moe_ep/batch_invariant/mxfp4_spec.py` and its independent Lean model describe
15 ordered components. Their equality does not prove generated CUDA or remote
publication. Device tests separately check component semantics, bitwise batch/
plan/graph consistency and whole-operator numerical accuracy. As for NVFP4,
keep weights, scales, routing, compiler/software versions, EP topology and
expert placement fixed when comparing the same token across batches.

### Batch-invariant MXFP8 MegaMoE

W8A8 supports both `kind="mxfp8_e4m3"` and `kind="mxfp8_e5m2"`, with
block-32 UE8M0 scales and BF16 output. Set `batch_invariant=True` on
`Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig` or
`Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig`. Blackwell's unsuffixed selector
uses standard inference; set `kernel_variant="genphase"` for GenPhase.
The older MXFP8 implementation is no longer included. Rubin uses inference
or GenPhase, with the existing explicit `(4, 1)` cluster and bulk FC2 settings
for GenPhase.

The allowlist requires hidden and post-activation intermediate widths
divisible by 128 and top-k in `[1, 32]`. Standard/custom SwiGLU and SiTU have
separate receipts. It pins the following MMA geometry:

| Architecture / provider | M / N / stage K | Native instruction K | Cluster |
| --- | --- | --- | --- |
| SM100/SM103 standard / GenPhase | 256 / 128 / 128 (standard also 256) | 32 | `(2, 1)` / `(4, 1)` |
| SM107 standard / GenPhase | 256 / 128 / 128 (standard also 256) | 64 | `(2, 1)` / `(4, 1)` |

Standard and GenPhase admit early and late routing. Their paired-half recipe
differs from the retired MXFP8 implementation, so its receipts cannot be reused.
Each receipt fixes MMA initialization, K order,
full stage padding, activation/scale conversion and ascending top-k reduction.
BF16 input staging always uses the specified fused normal-scale-floor recipe,
including on Blackwell where ordinary W8A8 can use the full UE8M0 range.
Prequantized inputs bypass this stager and retain the supplied bytes/scales.

Standard admits grouped grid-stride, grouped atomic and
phase-interleaved atomic assignment with three carriers. GenPhase keeps its
existing admitted scheduling interface. None of these changes the receipt.
Standard inference additionally admits an equal-padding K256 stage and
quantized combine, using a BF16-first encoder. BF16 deferred output is available
on Blackwell standard. Other tile changes, mixed clusters, IKR, CAKE, global normalization/
alpha tensors and non-default flag batching remain rejected. Blackwell
standard retains its persistent live-count finalizer. Autotune, cache
hits and heuristic fallbacks pass the same admission checks.

Query `fingerprint("megamoe_mxfp8", hidden=, intermediate=, top_k=,
num_experts=, arch=, quant_kind=, implementation=,
apply_routing_weights_before_fc2=, gate_up_clamp=)` or read
`layer.batch_invariant_fingerprint`. E4M3/E5M2, architecture, provider and
routing placement define distinct numerical classes. Existing BF16, NVFP4 and
MXFP4 receipts do not change.

`mxfp8_spec.py` and its independent Lean model define ordered arithmetic
components; their equality does not prove generated CUDA or communication.
Native device tests separately check those components, whole-operator accuracy
and bitwise batch/plan/graph consistency. Comparisons require fixed input,
weights/scales, routing, software/compiler, EP topology and expert placement.

### Numerical variants and output contracts

The default SwiGLU/BF16-wire/finalized recipes retain their existing arithmetic
fingerprints. The following options select additional ordered recipes:

| Option | BI support | Numerical identity |
| --- | --- | --- |
| Custom SwiGLU | BF16, NVFP4, MXFP4, MXFP8 and A16 providers | Both `swiglu_alpha` and `swiglu_beta`; MiniMax uses 1.702 and 1.0 |
| SiTU | The same families, with required `situ_beta` and optional `situ_linear_beta` | Bounded and unbounded up branches are distinct |
| Per-token FC1 scale | NVFP4 Blackwell legacy/standard | Presence is static; FP32 values are runtime per-token inputs |
| `combine_dtype="nvfp4"` or `"mxfp8"` | Standard block-scaled inference; Blackwell legacy NVFP4 | Each wire has its own encoder, scale, decode and slot-fold terms |
| `FinalizeMode.NONE` | BF16, A16 and Blackwell legacy/standard block-scaled BF16 combine | Deferred numerical class; quantized-wire deferred output is rejected |
| `FinalizeMode.CAKE` | Blackwell standard NVFP4, early routing, BF16 combine, H4096/top-k6, capacity 256/4096 | Same finalized arithmetic receipt as DEFAULT |

Admission is provider-specific: GenPhase keeps BF16 combine and default
finalization; Rubin block-scaled providers do not expose the Blackwell deferred
ABI. In-kernel floating-point atomic reduction remains disabled in every BI
class. New modes do not relax the existing dtype, geometry or transport ABI.

A receipt records the FP32 coefficient bits actually emitted, including
host-folded coefficients. The specification preserves separate rounding and
operand association, so explicitly setting SwiGLU `(alpha=1, beta=0)` does not
collapse into the default recipe. SiTU retains its expanded exp2/reciprocal
chain. Per-token NVFP4 scaling first computes the RN product of token scale and
expert alpha, then applies the specified FC1 activation chain. Keep numerical
settings fixed for a layer; the tuner only varies admitted physical plans.

Quantized return wires are distinct from the FC1 activation quantizer. NVFP4
uses per-16 scale/data and MXFP8 return uses E4M3 data with per-32 UE8M0 scale,
even when the input/weight format is E5M2. Native producers canonicalize logical
hidden order before amax. Finalization seeds +0 and visits every original slot;
it masks payload, scale and score before loading invalid cells. Provider-specific
FP32-versus-BF16 producer boundaries remain explicit in the receipt.

Deferred output returns per-route numerical partials and their routing weights.
BI wrappers clear the physical BF16 partial buffer before every launch and
return +0 weights for invalid routes, including masked NaN scores. Their row-map
indices describe physical placement, so compare numerical partials at the same
logical token/slot after applying that map. An external reducer is outside the
deferred class's guarantee. Use DEFAULT/PERSISTENT or the admitted BI CAKE
specialization for a complete finalized-output guarantee. CAKE's BI specialization
uses the same +0 seed, ascending slot additions and lazy route mask as the
specified early-routing finalizer; ordinary CAKE keeps its existing path.

For an alternative standard K stage, both
`ceil(hidden / newK) * newK == ceil(hidden / canonicalK) * canonicalK` and the
same equality for post-activation intermediate size must hold. Native K,
initialization, M256/N128 and paired-CTA ownership remain fixed; no zero MMA is
removed as an assumed identity. This first extended K set requires BF16 combine
without per-token FC1 scaling. New K stages do not expand the GenPhase or legacy
geometry set. Policy/cache version changes permit a fresh candidate search while
leaving existing default arithmetic receipts unchanged.

### Batch-invariant W4A16 and W8A16 MegaMoE

Set `batch_invariant=True` on
`Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig` (W4A16), or
`Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig` with
`kind="bf16_mxfp8_e4m3"` / `"bf16_mxfp8_e5m2"` (W8A16). These entrypoints
compile natively on SM100, SM103 and SM107. Weights are decoded and multiplied
by their block scale in BF16 before dense K16 MMA, rather than using native
block-scaled MMA. These are three additional numerical families.

| Family | Fixed tile M/N/K | Weight data / block scale | FC1 routing weights |
| --- | --- | --- | --- |
| W4A16 | 256/128/256 | E2M1 / per-16 E4M3 | Early or late |
| W8A16 E4M3/E5M2 | 256/128/128 | E4M3 or E5M2 / per-32 UE8M0 | Early only |

The actual instruction N and paired TMA split stay fixed at 128, including
small batches. W4A16 BI requires the CUDA 13.2+ native BF16 decoder; older
FP16-intermediate decoder implementations remain outside this class. W4A16
always applies its expert FP32 FC1/FC2 alphas after each MMA and before the
specified output conversion. Optional `fc1_norm_const` multiplies the completed
activation after early routing weights and before the BF16 FC1 handoff, without
implicitly compensating FC2 alpha. Normalization presence must be selected when
constructing the BI layer; values remain runtime inputs.

Both families admit custom SwiGLU/SiTU and BF16 deferred output. A16 schedules
may use static or integer atomic-counter task assignment and `epi_warps` or
`reuse_dispatch_warps` return. Their tile, cluster `(2,1,1)`, flag batching,
group hint and pipeline setup remain pinned; overlapping accumulators, standalone
return warps and floating-point atomic reduction are rejected.
Shared W8A16 also supports `FinalizeMode.PERSISTENT` with a borrowed device
live-count tensor on SM100, SM103 and SM107, using the same finalized arithmetic
receipt as DEFAULT.

Read `layer.batch_invariant_fingerprint`, or query
`fingerprint("megamoe_w4a16", ...)`, `fingerprint("megamoe_w8a16_e4m3", ...)`
or `fingerprint("megamoe_w8a16_e5m2", ...)`. Supply the geometry, expert count,
architecture, numerical activation parameters and `output_mode`; W4A16 also
has the static `handoff_norm` flag. A16 receipts, architectures and early/late
classes are distinct from the existing BF16 and W4A4/W8A8 receipts.

`a16_spec.py` and the independent A16 Lean model fix decoded-weight MMA operand
roles (A=weight, B=activation), padded K16 initialization/accumulation, expert
scales, activation, BF16 handoff and finalization. `NumericalVariants`,
`CombineWire` and `QuantizedStagePartition` add coefficient-bit, return-wire and
K-regrouping proofs. Generated pins and executable conformance compare the full
ordered terms; opaque hardware operations and distributed publication still
require native GPU and physical EP conformance.

### Strict batch-invariant qualification

The focused entrypoint combines Lean conformance and the axiom-policy check,
public outer-selection contracts and a two-rank preparation-failure regression
with native whole-operator accuracy, batch/plan/graph invariance, representative
numerical variants, K stages and physical EP tests:

```bash
python tests/moe_ep/qualify_batch_invariant.py \
    --suite all --arch sm_100 --world-size 4 \
    --output-dir ../tmp/megamoe-bi-qualification
```

Use `sm_103` or `sm_107` for those native targets. `--suite host` runs without
visible GPUs but requires the pinned Lean toolchain. It does not repeat the
individual helper and arithmetic-component unit suites. `--suite single` requires
one native GPU; `--suite multi` launches two, four or eight physical peer-access
GPUs through `torchrun`. The runner records per-rank results and rejects skips,
missing dependencies, empty runs and selected source files with no passing
cases. Unsupported architecture/provider combinations are explicitly deselected
before execution. A source-tree `.lake` directory is not needed: the host stage
copies Lean sources into the chosen output directory before building.
The normal e2e matrix uses representative numerical combinations; direct pytest
invocations with `--full` can additionally expand scheduling and capacity checks.

### Complete EP selection

`AutoConfig` compares explicitly configured Mega and split candidates during an
`autotune_v2()` warmup. Candidates must implement the same quantization,
activation and expert geometry, using canonical BF16 weights and contiguous
BF16 inputs with finalized BF16 output. Routing tensors are contiguous, with
int32/int64 expert IDs and float32 weights. FC1 rows use the unified MoE API's
`[up, gate]` order.
Routing-weight placement, the NVFP4 activation recipe and the combine format
must also agree. In particular, mixing a split candidate with Rubin Mega
requires `apply_routing_weights_before_fc2=False` and `combine_dtype="bf16"`.
Ordinary outer selection requires the default SwiGLU constants, matching the
split-candidate contract. Direct Mega execution retains its custom constants;
BI outer selection admits explicit activation recipes through their fingerprint.
Candidate preparation converts native weight layouts before tuning. Mega
candidates use the shared BF16/W4A16/W8A16 adapters and Blackwell/Rubin
block-scaled adapters, including next standard/GenPhase quantized providers.
Split candidates use `FusedMoeKernelConfig` and its existing prepared
weight views. The layer prepares and retains each candidate's weights once;
workspaces share those views. Each split configuration pins its communication
backend, including its default; the selector does not enumerate other transports.
Raw allocator callbacks and CUDA stream handles carry process-local addresses
and are not supported in automatic-selection cache contracts. The built-in
`FleetAlgoKnobAllocator(torch_caching=True)` remains serializable.

BI outer selection admits only BI candidates with the same arithmetic
fingerprint. Canonical BF16 input/weight sources and finalized BF16 output are
required. Candidates also share the same rank-local transformed-weight and
configuration-tensor sources, including expert alpha/norm tensors; equal-valued
clones are different sources. Scalar settings preserve their FP32 bit identity,
including signed zero. Runtime tensor values are not included in the arithmetic
fingerprint. Complete-forward timing records are isolated from kernel-only
records, including native cache entries. Standard and GenPhase recipes have
different fingerprints, so BI `kernel_variant="auto"` remains rejected; use
explicit variants and numerically compatible candidates.

```python
from flashinfer import autotune_v2
from flashinfer.moe_ep import AutoConfig, MegaConfig, MoEEpLayer, SplitConfig

layer = MoEEpLayer(
    bootstrap, fleet_params, weights,
    backend=AutoConfig(candidates=(
        MegaConfig(megakernel=mega_config),
        SplitConfig(comm=comm_config, kernel=split_kernel_config),
    )),
)
with autotune_v2():
    workspace = layer.create_workspace(tensors)
    layer.warmup(tensors, workspace=workspace)
output = layer.forward(tensors, workspace=workspace)
selected = layer.get_selected_plan(workspace=workspace)
```

Set `knobs="auto"` and `kernel_variant="auto"` on a supported Blackwell or Rubin
config to search its eligible variants and knobs. Explicit Mega variants or knob dictionaries retain their
meaning. For each split configuration, the selector enumerates eligible
compute backends and tactics without using MoELayer's compute-only winner.
Every tactic is measured through input preparation, dispatch, compute, combine
and output handling. The best backend/tactic competes with the Mega winner over
that same boundary. Compilation, weight transformation and workspace allocation
happen before measurement. All EP ranks use the median of the per-iteration
maximum rank latency.

The managed v2 store holds split backend winners and the overall plan in
separate namespaces. Blackwell and Rubin keep their provider-specific variant
and knob records. Outer
records match the configured candidates, capacity, rank-local input shapes,
numerical settings, environment and measurement policy. A replay context loads
one complete plan without measuring; a miss prepares the first eligible
candidate's fallback and leaves tuning pending. `candidate=i` in `AutoConfig`
forces that candidate while allowing its inner tuning. `get_selected_plan()`
returns its index and either a Mega variant/knob dictionary or a split backend
position and tactic. The backend position indexes the configured `BackendOptions`.

Prepare workspaces collectively with an agreed `runtime_max_tokens_per_rank`,
or omit it to use the workspace capacity as the row bound. Live row counts may
vary independently on each rank within that bound. NCCL-EP and NIXL-EP use
fixed-row handles, so partial batches stage into bound-sized buffers with
masked routing tails. A full-bound batch executes directly; NVLink one-sided
keeps its variable-row path. Dtypes, strides, top-k, output layout and the
runtime hint stay fixed. Prepare another workspace collectively to change them.

Eager calls may use new input buffers with the same layout. Ordinary serving
reuses the prepared plan without selector collectives; changed routing values
do not trigger selection. An enabled tuning context selects for the actual
rank-local live row counts, which remain distinct in the tuning cache even
when workloads share a workspace bound. Warm up that workload before capture.
The workspace owns the returned output and may overwrite it on its next call; pass
`MoEEpTensors.output` to supply an output buffer. Output must not alias an input.
Prepared fixed-row transports keep their eager stream binding; run eager
forwards on the stream used to prepare the plan. Capture uses its capture stream.

Prepared Mega plans own their symmetric scratch instead of using the process
workspace pool. Scratch usage grows with the number of live layer/profile
workspaces; transformed weights are shared. Independent storage prevents plans
and older graph captures from overwriting one another.

Warm up each profile before capture. Selection cannot run inside capture. Later
warmup can replace a selected plan using fresh execution storage while retaining
storage used by older graphs. Transformed weights remain shared. Retire all
graphs using a handle before calling its collective `destroy()`. Separate handles
let the engine release old profiles independently; layer destruction releases
all remaining handles.

**Mega:** pass `MegaConfig(megakernel=...)`. Weights required as the layer's `weights` argument. Workspace allocated on first forward. Output is bf16 `[num_tokens, token_hidden_size]` where `num_tokens = MoEEpTensors.num_tokens` (may be `< max_tokens_per_rank`). `fleet_knobs` are ignored. NIXL-EP split layers require `BootstrapConfig.tcp_store` at init.

After an automatic warmup, `layer.get_tuned_knobs()` returns a copy of the
selected knob dictionary. Pass it as `knobs` when constructing a fixed layer
with the same kernel configuration and capacity. The getter performs no tuning
or file access and raises before a successful automatic search or after layer
destruction. `warmup()` continues to return `None`.

On supported Blackwell and Rubin configs, `kernel_variant="auto"` and
`knobs="auto"` select between inference and GenPhase. The default variant is
`"inference"` on both architectures. An enabled `autotune_v2()` warmup selects
knobs for each eligible variant, then compares the winners. Both searches
measure staging, compute and output handling. GenPhase participates when it
supports the requested workload and numerical settings.
Explicit inference or GenPhase with `knobs="auto"` uses the same complete-forward
boundary for finalized output, restricted to that variant. The native offline
CLI also measures staging, compute and writing an owned output, matching the
default layer forward with BF16 inputs. Pass `--kernel-variant auto` to search
both eligible variants and save their knobs and the overall selection. An
explicit variant restricts the search. Offline searches measure fresh timings
and leave installation to the caller. Schedule-only sweeps can use cached knobs
to pin the geometry before measuring the requested schedules.
Output copies are measured when the selected path requires them. Input generation, weight preparation, compilation and correctness
checks are outside measurement. Match the deployment's input and output layouts
when reusing automatic results; kernel-only records do not satisfy this objective.

Each variant's winning knobs are stored in its fixed-variant managed-cache
records and the MegaMoE compatibility file when persistence is enabled. The
overall selection has a separate managed entry containing the variant and knobs,
matched to the workspace capacity, per-rank live-token counts, eligible variants
and execution contract. Enabled tuning reuses fixed-variant records only
when their capacity, EP-wide live-token count, and permission to search
in-kernel reduction match. At the same capacity, fixed-variant replay on
Blackwell and Rubin prefers an exact live count, then the smallest compatible
upper count, then the largest lower count. Without a usable record at that
capacity, replay can use a full-capacity record from the smallest compatible
upper capacity or the largest lower capacity. Knobs must remain valid for the
requested workspace; reused records retain their original workload. On an overall miss, cached winners are checked
and timed before comparing variants. A rejected cached choice triggers a
fresh search within that variant. Reused records retain their search score.
Managed variant replay can restore the winner's missing compatibility file
entry from its measured knob record.
Older Rubin overall selections from the fallback-only search are invalidated.
Blackwell fixed-variant replay can use a compatible kernel-only record if it
matches a higher-priority live bucket. It prefers complete-forward records at the same
live count. Kernel-only records are never used to time comparisons between
variants.
An explicit fresh search bypasses both levels. A candidate rejected by CUDA
graph capture is dropped from the search. Skipping fixed-variant tuning
compares heuristic knobs without publishing fixed-variant managed records. A variant-selection replay
miss uses the inference heuristic and leaves selection pending. Low-level tuning
of already-staged workspaces remains available for kernel measurements.

Use `layer.get_tuned_config()` to reconstruct a fixed layer after variant
selection. It returns the concrete kernel config with the selected variant and
knobs. The knobs-only getter retains its meaning; those knobs alone do not
identify the variant. Both variants share weight preprocessing on each architecture.
Automatic workspace handles own separate selection state. Later selection can
replace a captured default workspace while its old storage remains available to
existing graphs; captured explicit handles require a new handle.

Automatic variant workspaces reuse their agreed configuration during ordinary
eager execution, without selection collectives or cache lookups on each forward.
Calling the layer inside an explicit tuning or replay context performs collective
checks; the first bare forward afterward reconciles the ambient cache and controls.
Unrelated contexts, including tuning on another thread, do not invalidate a
prepared workspace. Use `cache_scope="context"` for rank-local cache contexts.
Process-wide store changes and `autotune_v2_reload()` must be coordinated across
EP ranks before serving resumes. When changing the attached store, call the layer
in a replay or tuning context on every rank, including ranks already using that
store. After a coordinated reload, the next eager forward reconciles the reloaded
records. A rank-local `AutoTuner.clear_cache()` alone does not change a
prepared workspace during bare serving; call the layer in a replay or tuning
context on every rank to adopt the change. CUDA graph replay keeps its captured
configuration and storage.

For serving several token capacities with one layer and one transformed weight
set, allocate explicit profiles before capture:

```python
decode_workspace = layer.create_workspace(max_tokens_per_rank=256)
prefill_workspace = layer.create_workspace(max_tokens_per_rank=4096)

decode_out = layer.forward(decode_inputs, workspace=decode_workspace)
prefill_out = layer.forward(prefill_inputs, workspace=prefill_workspace)

# Explicit opt-in when a graph needs a stable borrowed output address.
decode_view = layer.forward(
    decode_inputs,
    workspace=decode_workspace,
    return_workspace_view=True,
)
```

Pass `knobs=selected_knobs` to `create_workspace()` to use a fixed dictionary
for that capacity while sharing the layer's transformed weights. The dictionary
is copied. Omitting `knobs` or passing `None` inherits the layer's configuration.
The layer must use fixed knobs. An override for the default capacity must be
supplied before that workspace is allocated.

Creation and destruction are collective across EP ranks and must occur in the
same order, with matching capacities and knobs. A handle belongs to the layer
that created it and accepts any live
token count up to its capacity. Only one live handle per `(capacity, live_tokens)`
is allowed on a layer. If an explicit handle is created for the
`FleetParams.max_tokens_per_rank` capacity, it becomes the same logical profile
selected by `workspace=None`; FlashInfer transfers/reuses the default allocation
when knobs are inherited, rather than acquiring an aliasing pool reference.
`workspace=` selects capacity and knobs
but preserves the existing owned-output default; request
`return_workspace_view=True` explicitly when a supported backend and CUDA Graph
need a stable borrowed output address.

Warm each handle with `layer.warmup(..., workspace=handle)` before capturing a
separate CUDA graph for it. Before `destroy()`, synchronize all uses and retire
graphs that reference the handle. Physical workspaces are process-pooled across
compatible layers, so handles are capacity profiles, not concurrency-isolation
lanes: pooled profiles must execute under stream ordering. Calls without an
explicit handle preserve the original lazy default-workspace behavior.
Do not rely on Python garbage collection for cleanup: call `layer.destroy()`
collectively and explicitly on every EP rank.

## Architecture

```mermaid
classDiagram
    direction TB

    MoEEpLayer --> MoEEpSplitLayer : SplitConfig
    MoEEpLayer --> MoEEpMegaLayer : MegaConfig

    MoEEpSplitLayer --> MoEEpCommunication : nvlink_* / cake
    MoEEpSplitLayer --> Fleet : nccl_ep / nixl_ep
    MoEEpSplitLayer --> SplitKernelBackend
    MoEEpSplitLayer --> Handle : per forward

    MoEEpCommunication <|-- NVLinkOneSidedAlltoAll
    MoEEpCommunication <|-- CakeAlltoAll
    MoEEpCommunication <|-- NVLinkTwoSidedAlltoAll

    MoEEpMegaLayer --> MegaKernelBackend

    Fleet <|-- NcclEpFleet
    Fleet <|-- NixlEpFleet
    Handle <|-- NcclEpHandle
    Handle <|-- NixlEpHandle

    SplitKernelBackend <|-- FusedMoeSplitKernelBackend
    SplitKernelBackend <|-- IdentitySplitKernelBackend
    MegaKernelBackend <|-- DeepGemmMegaKernelBackend
    MegaKernelBackend <|-- Nvfp4CutedslMegaKernelBackend
    MegaKernelBackend <|-- StandardMxfp8Backend
```

## Built-in plugins

| Kind | Name | Config |
|------|------|--------|
| Comm | `nvlink_one_sided` | `NVLinkOneSidedConfig` |
| Comm | `cake` | `CakeAlltoAllConfig` |
| Comm | `nvlink_two_sided` | `NVLinkTwoSidedConfig` |
| Comm | `nccl_ep` | `NcclEpConfig` (`NCCLEPConfig` alias) |
| Comm | `nixl_ep` | `NvepConfig` (needs `tcp_store`) |
| Split kernel | `identity` | `IdentityConfig` — comm-only; `dummy_moe_weights` OK |
| Split kernel | `fused_moe` | `FusedMoeKernelConfig(moe_config=...)` — bridges to `flashinfer.fused_moe`; BF16 + W4A4/W4A8/W4A16; LL EXPERT_MAJOR / RANK_MAJOR / HT FLAT |
| Mega kernel | `sm100_fp8_fp4_bf16_deepgemm` | `Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig` — FP8/FP4, sm_100+ |
| Mega kernel | `sm100_bf16_nvfp4_bf16_cutedsl` | `Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig` — BF16/NVFP4, SM100/SM103 |
| Mega kernel | `sm100_nvfp4_nvfp4_bf16_cutedsl` | `Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig` — NVFP4, sm_100+ |
| Mega kernel | `sm100_mxfp8_mxfp8_bf16_cutedsl` | `Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig` — MXFP8 (`kind` e4m3/e5m2), sm_100+ |
| Mega kernel | `sm103_mxfp8_mxfp4_bf16_nvlink_one_sided` | `Sm103_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig` — MXFP8 activations / MXFP4 weights, SM100/SM103 |
| Mega kernel | `sm107_mxfp8_mxfp4_bf16_nvlink_one_sided` | `Sm107_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig` — MXFP8 activations / MXFP4 weights, SM107 |

**Mega weights:** with `preprocess_weights=True` (default), canonical bf16 or pre-quantized `MoEWeightPack` is transformed at init. With `preprocess_weights=False`, supply `MegaConfig.transformed_weights` (from `preprocess_*_mega_weights`).

BF16×NVFP4 stages BF16 inputs and defaults to ordered FP32 combine inside MegaMoE.
Routing weights apply after FC2 by default;
`apply_routing_weights_before_fc2=True` applies them before the BF16 FC1
handoff, with a different rounding contract.

**Mega activations:** with `quantize_input=True` (default), bf16 `[T, hidden]` is quantized into symm workspace at forward. Non-bf16 with `quantize_input=True` raises `MoEEpConfigError`; use `quantize_input=False` and pre-quantized activations plus `MoEEpTensors.scales`.
BF16-activation backends ignore `quantize_input` and copy BF16 inputs.

## Runtime

Both paths call `ensure_moe_ep_cuda_device()` at init. With `auto_bootstrap=True` (default), layers acquire a ref-counted process runtime and release it in `destroy()`.

| Requirement | Used by |
|-------------|---------|
| `torch_dist` | split comm, all mega kernels |
| `nvshmem` | `sm100_nvfp4_nvfp4_bf16_cutedsl`, `sm100_mxfp8_mxfp8_bf16_cutedsl`, `sm100_bf16_nvfp4_bf16_cutedsl` (skip with `MEGA_NO_DIST=1`) |

**Host framework bootstrap (e.g. vLLM):** when the host already initialized `torch.distributed` and EP uses a subgroup, pass `BootstrapConfig(process_group=ep_group, world_size=ep_size, rank=ep_rank, auto_bootstrap=False)` and call `bootstrap_moe_ep_runtime(bootstrap, reqs)` once per worker after dist init. Mega kernels resolve comm via `bootstrap_comm_group` / `bootstrap_ep_rank_world` (`MegaKernelBackend.bind_ep_bootstrap`).

When `auto_bootstrap=False`: dist must be up at layer construction if `process_group` is set; rank/world cross-checks run at init or first `forward()`; call `bootstrap_moe_ep_runtime` yourself.

## Build / availability

Split comm backends ship native libs under `backends/split/comm/*/_libs/`. Probe with `have_nccl_ep()`, `have_nixl_ep()`, `available_backends()`. Missing libs raise `MoEEpNotBuiltError`.

The [NCCL EP 0.3 guide](moe_ep_nccl_ep_03.md) covers release-specific controls, capture limits and provider coverage.

**Recommended build:** `docker/install/build_flashinfer_ep_pytorch.sh` builds the full NCCL-EP + Mega environment inside the NVIDIA PyTorch base image (`nvcr.io/nvidia/pytorch`): it pins the NCCL-EP runtime wheels (`nvidia-nccl-cu13`, `nccl-extensions`, `nccl4py`, `cuda-core`, `cuda-bindings`), installs the mega deps (DeepGEMM, NVSHMEM, CUTLASS DSL), then runs `BUILD_NIXL_EP=0 pip install --no-build-isolation -e .`. The EP backends are ON by default: NCCL-EP needs no build step (`nccl-extensions>=0.2.0` is a base dependency; `nccl.ep` moved there out of `nccl4py` in nccl4py 0.4.1), and the NIXL-EP meson build runs best-effort unless opted out with `BUILD_NIXL_EP=0` (set `BUILD_NIXL_EP=1` to make missing build deps a hard error; `BUILD_NVEP=0` turns both backends off).

## Lifetimes

| Object | Created | Destroyed |
|--------|---------|-----------|
| Kernel backend | layer init | layer destroy |
| Process runtime | layer init (if `auto_bootstrap`) | layer destroy (ref-counted) |
| Fleet | first split forward | layer destroy |
| Handle | each split forward | end of forward |
| Default mega workspace | first mega forward | layer destroy |
| Explicit mega workspace | `create_workspace()` | handle or layer destroy |

## Usage

```python
from flashinfer.moe_ep import (
    MoEEpLayer, BootstrapConfig, FleetParams, MoEEpTensors,
    MoEWeightPack, SplitConfig, NcclEpConfig, FusedMoeKernelConfig,
    MegaConfig, Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig,
)

# Split: NCCL-EP + fused MoE
layer = MoEEpLayer(
    bootstrap=BootstrapConfig(world_size=4, rank=rank),
    fleet_params=FleetParams(num_experts=32, max_tokens_per_rank=256,
        token_hidden_size=2048),
    weights=MoEWeightPack(w13=..., w2=...),
    backend=SplitConfig(comm=NcclEpConfig(),
        kernel=FusedMoeKernelConfig(moe_config=moe_config)),
)
out = layer.forward(MoEEpTensors(hidden_states=..., topk_ids=..., topk_weights=...))

# Mega: wrap megakernel config in MegaConfig
layer = MoEEpLayer(..., backend=MegaConfig(
    megakernel=Sm100_Fp8_Fp4_Bf16_Deepgemm_MegaMoeConfig(intermediate_size=1024, top_k=4)))
out = layer.forward(MoEEpTensors(...))
layer.destroy()
```

Raw megakernel or split-kernel configs cannot be passed as `backend=`; wrap in `MegaConfig` / `SplitConfig`.

## Extending

See the [runbook's mega-kernel walkthrough](./moe_ep_runbook.md#adding-a-new-mega-kernel-backend) for a step-by-step example (frontend contract, config, registration).

1. **Split kernel** — `backends/split/kernel/<name>/`: subclass `SplitKernelBackend`, `@register_split_kernel`, import in `backends/split/kernel/__init__.py`.
2. **Mega kernel** — `backends/mega/kernel/sm<arch>/<act>_<weight>_<out>_<style>/`: subclass `MegaKernelBackend`, implement `compute` / `_allocate_workspace` / `stage_inputs`, override `runtime_requirements()` if needed, `@register_mega_kernel`, import in `backends/mega/kernel/__init__.py`.
3. **Comm backend** (split only) — `backends/split/comm/<name>/`, implementing one of the two peer interfaces: a self-contained dispatch/combine object subclasses `MoEEpCommunication` and registers with `@register_communication` (`config.py`, `communication.py`); a transport built on a group / per-step-handle library implements `Fleet` / `Handle` and registers with `@register_fleet` (`fleet.py`, `handle.py`). Import it from `moe_ep.__init__.py` and add the backend's runtime needs to `split_comm_runtime_requirements`.

## Tests

See the [runbook's build & test section](./moe_ep_runbook.md#build--test-environment) for the container setup and per-target requirements.

`tests/moe_ep/run_tests.sh [unit|oracle|oracle_sm90|oracle_sm107|qualify_sm107|multirank|sm90_push|sm90_bf16_push_cake|split_path_correctness_{bf16,nvfp4,ht}|mega|mega_sm90|mega_sm107|mega_sm120_cake|smoke|ft|all]`:

- **unit** — host-only pytest (mocks + single-GPU; no multirank)
- **oracle** — single-GPU torch-oracle correctness for every SM100 compute path (see **Torch oracles** below)
- **oracle_sm90** — single-GPU (Hopper) torch oracle for the sm90_fp8_fp8_bf16_pull_cutedsl (FP8) and sm90_bf16_bf16_bf16_pull_cutedsl (BF16) mega kernels
- **oracle_sm107** — single-GPU (Rubin) torch oracle and boundary tests for NVFP4, MXFP8 E4M3, and MXFP8 E5M2
- **qualify_sm107** — strict Rubin host, single-GPU, and multirank qualification, rejecting skipped/empty tests and OOMs; see the [qualification runbook](moe_ep_sm107_qualification.md)
- **multirank** — 4-GPU split path: `test_moe_ep_layer_multirank.py` + `test_split_kernels.py` over NCCL-EP (and NIXL-EP when built)
- **split_path_correctness_{bf16,nvfp4,ht}** — 4-GPU split-path numerics (LL EXPERT_MAJOR + RANK_MAJOR / NVFP4 / HT FLAT) vs a single-process `MoELayer` reference (Blackwell)
- **mega** — 4-GPU DeepGEMM + NVFP4 + MXFP8 mega parity **and multi-rank torch oracles**, plus single-rank preprocess/kernel-vs-reference checks (`MEGA_NO_DIST=1`) (Blackwell, sm_100+)
- **mega_sm90** — 4-GPU (Hopper) sm90_fp8_fp8_bf16_pull_cutedsl (FP8) + sm90_bf16_bf16_bf16_pull_cutedsl (BF16) mega parity + multi-rank torch oracles; own torchrun process for its distributed tests
- **mega_sm107** — Rubin MoEEpLayer vs multirank torch oracle for all three formats, with idle ranks and pooled-layer graph replay; `NPROC_MULTIRANK=2`, `4`, or `8` (default 4), own torchrun process
- **mega_sm120_cake** — 4-GPU (SM120) sm120_mxfp4_mxfp8_bf16_cake backend vs a multirank torch oracle (V4-Flash, DeepSeek-V3, Qwen3 geometries, unclamped SwiGLU, odd local expert counts), EPLB physical experts == logical (bitwise), transport-table bit-identity; `NPROC_CAKE_SM120=8` (one host) or a two-node torchrun for 16 ranks; own torchrun processes
- **sm90_push** — 2-GPU (Hopper) sm90_fp8_fp8_bf16_push_cuda kernel + backend; own torchrun process
- **sm90_bf16_push_cake** — 2-GPU (Hopper) sm90_bf16_bf16_bf16_push_cake backend vs an independent bf16 torch reference (single-process `-k ep1` cases, then torchrun EP≥2 routing patterns incl. the pre-reduce cases, uneven tokens, graph replay, combine-wire mismatch; every case under both combine wires); own torchrun process
- **smoke** — NCCL-EP smoke script (and NIXL-EP when built)
- **ft** — 4-GPU fault-tolerance (stalled-rank pytest half + dead-rank smoke half)

`all` runs the eight Blackwell-relevant sections (everything above except the Hopper-only targets — `oracle_sm90`, `mega_sm90`, `sm90_push`, `sm90_bf16_push_cake` — the Rubin-only `*_sm107` targets and the SM120-only `mega_sm120_cake`).

Multirank/smoke/correctness need the NCCL-EP build (see **Build / availability** — `docker/install/build_flashinfer_ep_pytorch.sh`); mega additionally needs Blackwell, deep_gemm, triton.

## Torch oracles

Every compute path is anchored to plain-torch ground truth, at two levels.

**Why they exist.** The other correctness tests are *parity* tests: layer path
vs direct-shim path, or EP vs non-EP. For the split paths that is a genuine
cross-check (dispatch/combine and the compute kernel are separate stages, and
the non-EP side exercises different communication code). For the **mega**
paths it is not: communication and compute are fused into one kernel, so both
sides of a parity test run the same CUDA kernel and a kernel that is *wrong
but self-consistent* passes silently. Worse, bit-exact layer-vs-shim tests
share the preprocessing on both sides, so wrong-preprocess bugs also pass
silently (this class produced three real bugs on the day the single-GPU
oracles landed: nvfp4 weight strides, nvfp4 norm_const, split-bf16 gated
reorder). The oracles close both gaps.

**What an oracle does.**

- *Single-GPU oracles* (`run_tests.sh oracle` / `oracle_sm90`): stage inputs
  exactly as the layer does, launch the kernel once on one rank, and recompute
  the output with plain torch — dequant → fp32 `@` GEMMs → SwiGLU
  (`torch.sigmoid`) → the path's exact fc1-out quant round-trip → fp32 fc2 →
  topk combine — asserting a tight band (typically `rel_l2 < 0.02`; residual
  is quant RTNE flips + accumulation-order noise, since both sides consume the
  same quantized operands).
- *Multi-rank oracles* (inside `mega` / `mega_sm90`, 4 GPUs, names
  `test_moe_ep_*_mega_multirank_torch_oracle`): each rank stages its own
  shard and launches the fused kernel with **real cross-rank NVSHMEM
  traffic**, then `all_gather`s the *actual* operands the kernel consumed —
  the plain (pre-swizzle) quantized weight legs of every rank, and for
  mxfp8/sm90 also the staged activation payloads + routing — and recomputes
  its own output slice with torch math over the **global** expert set
  (`y[t] = Σ_k w_k · expert_{id_k}(x_t)` is per-token math, so local tokens
  vs global weights is full ground truth). The all-gather is evidence
  collection, not part of the math: it removes any reliance on cross-rank RNG
  determinism. Token 0 is force-routed to one expert per rank so cross-rank
  traffic exists by construction. This is the only test where the multi-rank
  numerics (peer-pull addressing, expert→rank ownership, peer-token dequant,
  cross-rank combine) are judged by something other than the kernel itself.
- *Variant coverage*: the nvfp4 multirank oracle is parametrized over
  `in_kernel_fc2_reduce` and the quantized combine wires (`16e2m1xbf16`,
  `32e4m3xe8m0`; the reference models the wire exactly via
  `combine_roundtrip_to_fp32` per fc2 term); mxfp8 over
  `in_kernel_fc2_reduce`; sm90 over `per_tensor`/`blockwise` × `swap_ab`.
  ikr variants keep the explicit-reduce reference and widen the band by the
  bf16 K-term accumulation bound (`_assert_ikr_close`).

**Independence contract.** No oracle executes the kernel under test or any
reference *device* kernel — GEMMs are torch fp32, elementwise is torch/triton
host code. What is *deliberately shared* is the host-side quantization recipe
(`nvfp4_quantize_per_block_16`, `per_token_cast_to_fp8/fp4`,
`combine_roundtrip_to_fp32`), so the oracle consumes the kernel's exact
operands and the band stays tight; bugs inside those shared helpers are
covered separately by the preprocess-vs-plain-quant tests (two independent
quant implementations compared bit-exactly). Provenance caveat: the
nvfp4/deep_gemm references live in the test files; the mxfp8/sm90 references
(`compute_megamoe_reference_{mxfp8,fp8}`) ship with the kernel drop —
independent in execution, same-team in authorship.

**Last passed** (update when re-validated; single-GPU + multi-rank oracle
unless noted):

| Kernel path | Last passed | Where |
|---|---|---|
| split trtllm bf16 (LL + HT share the compute kernel) | 2026-07-31 | `run_tests.sh all`, 4x SM100 (oracle + EP-vs-non-EP) |
| split trtllm nvfp4 | 2026-07-31 | same run |
| mega deep_gemm (fp8_fp4) | 2026-07-31 | same run + variant job (multirank oracle) |
| mega sm100_nvfp4_nvfp4_bf16_cutedsl (default, ikr, nvfp4/mxfp8 combine wires) | 2026-07-31 | 4x SM100 variant job |
| mega sm100_mxfp8_mxfp8_bf16_cutedsl (default, ikr) | 2026-07-31 | 4x SM100 variant job |
| mega sm90_fp8_fp8_bf16_pull_cutedsl (per_tensor/blockwise × swap_ab) | 2026-07-30 | Hopper; not runnable on SM100 |
| mega sm90_bf16_bf16_bf16_pull_cutedsl | 2026-10-08 | 4x SM90, this branch |

## Forward flow

### Split

```mermaid
sequenceDiagram
    participant Caller
    participant Layer as MoEEpSplitLayer
    participant Kernel as SplitKernelBackend
    participant Runtime
    participant Fleet
    participant Handle

    Note over Caller,Handle: Init
    Caller->>Layer: __init__
    Layer->>Layer: validate bootstrap / fleet / arch
    Layer->>Kernel: create_split_kernel
    opt auto_bootstrap
        Layer->>Runtime: bootstrap (torch_dist)
    end
    Layer->>Kernel: validate_init
    opt requires weights
        Layer->>Kernel: preprocess_weights
    end

    Note over Caller,Handle: Forward
    Caller->>Layer: forward(tensors)
    Layer->>Layer: validate inputs
    opt first forward
        Layer->>Fleet: create_fleet
    end
    Layer->>Fleet: create_handle
    Handle->>Handle: dispatch
    Layer->>Kernel: inner_compute
    Handle->>Handle: combine, complete
    Handle->>Handle: destroy
    Layer-->>Caller: combine.x

    Note over Caller,Handle: Destroy
    Caller->>Layer: destroy()
    Layer->>Fleet: destroy
    opt auto_bootstrap
        Layer->>Runtime: finalize
    end
```

### Mega

```mermaid
sequenceDiagram
    participant Caller
    participant Layer as MoEEpMegaLayer
    participant Kernel as MegaKernelBackend
    participant Runtime

    Note over Caller,Runtime: Init
    Caller->>Layer: __init__
    Layer->>Layer: validate bootstrap / fleet / arch
    Layer->>Kernel: create_mega_kernel
    Layer->>Kernel: bind_ep_bootstrap
    opt auto_bootstrap
        Layer->>Runtime: bootstrap torch_dist + nvshmem
    end
    Layer->>Kernel: validate_init
    alt preprocess_weights
        Layer->>Kernel: preprocess_weights
    else transformed_weights at init
        Layer->>Kernel: validate_transformed_weights
    end

    Note over Caller,Runtime: Forward
    Caller->>Layer: forward(tensors)
    Layer->>Layer: validate inputs, quantize_input rules
    opt first forward
        Layer->>Kernel: prepare_workspace
    end
    Layer->>Kernel: stage_inputs
    Layer->>Kernel: compute, output y
    Layer-->>Caller: y

    Note over Caller,Runtime: Destroy
    Caller->>Layer: destroy()
    Layer->>Kernel: destroy(workspace)
    opt auto_bootstrap
        Layer->>Runtime: finalize
    end
```

## Fault tolerance

Opt-in per Fleet with `FleetAlgoKnobFaultTolerance()`. Without it, a peer that
stops responding during dispatch/combine trips a GPU `trap()` and takes the job
down; with it, both transports mask the offending rank, skip it, and let the
collective complete.

**LOW_LATENCY only, on both transports** — `nccl_ep` leaves its mask buffer
NULL under HIGH_THROUGHPUT (the mask APIs then abort the process) and `nixl_ep`
has no HT mask at all. `validate_fleet_params` rejects the combination.

### Mask convention

Canonical across the package: **`int32[world_size]`, `1 = active`, `0 = masked`**,
a CUDA tensor. This matches `ncclEpMaskQuery` and vLLM's `query_active_mask()`
naming, so `nccl_ep` is a pass-through.

`nixl_ep` differs on both axes and normalizes inside its own Fleet, so nothing
else in the tree ever sees its convention:

| | nccl_ep | nixl_ep |
|---|---|---|
| polarity | `1 = active` | **nonzero = masked** (buffer is `0xFF`-memset, so an untouched entry reads back as `-1`; kernels test `!= 0`) |
| length | `world_size` | topology **capacity** (`query_mask_buffer` asserts on it) |
| normalization | identity | `active = (raw[:world_size] == 0)` — **not** `1 - raw`, which yields `2` for never-connected tail ranks |

### Fleet API

| Method | Collective? | Blocks host? | Stream-ordered? |
|---|---|---|---|
| `supports_fault_tolerance` | — | no | no |
| `query_fault()` | local | nccl no / nixl yes (small D2H) | nccl no / nixl yes |
| `query_active_mask(out=None)` | local | no | **yes** |
| `set_active_mask(mask)` | local (but must be applied identically everywhere) | no | **yes** |
| `reconcile_active_mask()` | **store-collective**, tolerates dead ranks | yes (≤ timeout) | yes |
| `clear_faults(readmit=False)` | local | no | no |
| `clear_faults(readmit=True)` | **collective over survivors** | **yes** | yes |
| `active_mask_epoch` | — | no | no |

Reconciliation goes through the bootstrap rendezvous store
(`resolve_rendezvous_store(..., subsystem="ft")`), never a `torch.distributed`
allreduce: an allreduce over the EP group would hang on exactly the rank being
masked out. See `core/comm/fault_tolerance.py` and the runbook for the protocol
and the recovery state machine.

### Offline live-token tuning

Rubin inference searches all 32 default candidates unless capped. GenPhase uses
8 or 11, depending on the datatype. Both lists order choices for prefix-limited
searches. `--max-candidates N`
takes the first N unique choices from each eligible variant independently;
shorter lists are used in full. The low-level Python tuner also accepts an
ordered `candidates` list. Repeated choices are removed before measurement,
with JSON lists and Python tuples treated alike. Custom order is preserved.

CuTeDSL MegaMoE tuning records both workspace capacity (`max_tokens`) and
benchmark workload (`live_tokens`) in each JSON entry. Different workloads at
the same capacity coexist; retuning the same pair replaces its winner. No
profile tag is required. This applies to SM90, SM100, and SM107 tuners.

Lookup first filters records for compatibility with the current configuration.
At the requested capacity, it selects the smallest compatible live bucket at
least as large as the workload, or the largest bucket if none is large enough.
Legacy entries without `live_tokens` count as full-capacity buckets. With no
usable record at the requested capacity, lookup retains capacity-based fallback.
SM100 fixed-variant replay uses only compatible full-capacity records for this
fallback, preferring the smallest upper capacity, then the largest lower one.
Default callers without a live count select for full capacity.

Before CUDA graph capture, enumerate `layer.live_token_buckets(capacity)`, create
`layer.create_workspace(capacity, live_tokens=bucket)`, and warm each handle.
Use the same cache and allocation order on all EP ranks. Select the handle using
the EP-wide maximum padded token count; the handle retains its tactic and
addresses through capture and replay. Equal tactics at the same capacity share
buffers; distinct tactics require additional memory. Restart to reload tuning.
Explicit knob dictionaries override offline tuning. SM100 and SM107 CuTeDSL
configs require `knobs="cache"` for this file lookup; `None` uses built-in
defaults. Existing Blackwell callers that used `None` to load offline results
must switch to `"cache"`.

For decode capacity 512 and prefill capacity 16384, record workloads separately
under each capacity, for example `--max-tokens 512 --live-tokens 128` and
`--max-tokens 16384 --live-tokens 2048`. Graph replay performs no JSON lookup.
