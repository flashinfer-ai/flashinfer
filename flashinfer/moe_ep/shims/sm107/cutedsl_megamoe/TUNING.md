# SM107 MegaMoE tuning and measurement

The active kernels use the shared provider export; see
[VENDOR.md](../../../kernels/cutedsl_megamoe/VENDOR.md) for the full pin and [SKILL.md](../../../kernels/cutedsl_megamoe/SKILL.md) for refreshes.
Select GenPhase with `kernel_variant="genphase"` on a backend config or
`--kernel-variant genphase` in the offline tuner or benchmark. The standard kernel
also supports `combine_dtype="nvfp4"` and `combine_dtype="mxfp8"`.
Historical `92dd334` knob profiles are candidate settings for this newer
kernel, not new measurements; tuning caches from that drop are invalidated.

Backend configs accept `use_tanh_sigmoid=False` and `epilogue_warpgroups=1`.
Two epilogue warpgroups require standard inference with BF16 bulk combine and
`token_back_mode="epi_warps"`. Both options stay fixed during tuning and have
separate cache identities. To compare their combinations, tune a separate
configuration for each combination and retain its best valid tactic.

Shared-expert fusion is opt-in on standard and GenPhase. Set
`shared_expert=Sm107SharedExpertConfig(intermediate_size=..., kind="mxfp8_e4m3")`
on the backend config. Supply the routed pack as usual, with
`shared_expert=MoEWeightPack(shared_w13, shared_w2)` on that pack. The shared
weights have shapes `[1, 2 * shared_intermediate, hidden]` and
`[1, hidden, shared_intermediate]` on every rank. Canonical BF16 and
prequantized MXFP8 weights use the existing MXFP8 preparation. Prepared weights
use `Sm107SharedExpertWeights(routed, shared)` with two FC1/FC2 pairs.

The shared branch uses MXFP8 E4M3 or E5M2, the routed input/output hidden size,
and its own intermediate width. Its output is added in separate reduction.
BF16 inputs are staged for both branches. With prequantized routed inputs in
a different format, provide `MoEEpTensors.shared_hidden_states`; this accepts
BF16 or shared-format MXFP8 with row-major E8M0 `shared_scales`. Workspace-owned
shared inputs, scale padding and outputs remain valid across graph replay.
Shared fusion does not implement the batch-invariant contract.

Set `combine_dedup=True` for standard inference with early routing weights,
BF16 combine, `fc2_use_bulk=True`, separate reduction, one epilogue warpgroup,
and `token_back_mode="reuse_dispatch_warps"` or `"standalone_warps"`.
The native protocol admits at most 32 ranks. It reduces expert outputs on their
owner before returning a rank-major row; this differs from selecting routes
or reusing input activation rows. Shared fusion and dedup have separate
workspace and tuning identities. Neither is enabled by default.

Qualify correctness first using the [Rubin runbook](../../../../../docs/design_docs/moe_ep_sm107_qualification.md).
NVFP4, MXFP4, MXFP8 E4M3/E5M2, and MXFP4/MXFP8 require native SM107 and
a compatible CuTe DSL build. Export `CUTE_DSL_ARCH=sm_107a` before Python
starts. Record the compiler stack and absolute latency with each result.

Use `--dtype mxfp4_mxfp8 --arch sm107` for mixed-format offline tuning, or
`--quant-kind mxfp4_mxfp8` in the benchmark below. The mixed format shares
MXFP8 activation staging and uses packed E2M1 weights with block-32 E8M0
scales. Its tuning cache entries are separate from the MXFP8-weight entries.

Use `Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig` for MXFP4 weights and
activations (W4A4), or `--dtype mxfp4 --arch sm107` in the offline tuner.
Both operands use packed E2M1 with per-32 E8M0 scales. Weight preparation
is shared with MXFP4/MXFP8, including canonical prequantized weights without
requantization. Hidden and intermediate sizes must be multiples of 128.
BF16 inputs use fused quantization and route staging; `quantize_input=False`
accepts packed FP4 input and E8M0 scales in `MoEEpTensors.scales`.

W4A4 defaults to tile K256 with standard inference or GenPhase. W4A4 GenPhase
uses N128 or N256, BF16 combine, and a capacity of at most 1,024 tokens per
rank. Cluster options are listed under [Decode scheduling](#explicit-decode-scheduling).
Native tuning and caches distinguish W4A4 from NVFP4 and mixed MXFP4/MXFP8.
The benchmark accepts `--quant-kind mxfp4`.

Routing value checks are disabled by default. With
`FLASHINFER_SM107_MEGA_CHECK_ROUTES=1`, contiguous BF16 inputs and top-k up to 32
use NVFP4, MXFP4 or MXFP8 staging to check route bounds, duplicate experts and
finite unmasked scores in the quantization kernel. These checks remain active
during graph replay. Unsupported layouts and prequantized inputs use separate
routing validation. Set
`FLASHINFER_SM107_FUSED_ROUTE_CHECK=0` to use separate validation for diagnostics.

NVFP4, MXFP4 and MXFP8 staging also mask trailing routing rows in the quantization launch,
including when replaying graphs with different live row counts in a shared
workspace. Empty inputs and tails exceeding 16 routing elements per live CTA
thread retain a separate parallel fill. Set
`FLASHINFER_SM107_FUSED_TAIL_MASK=0` to use the separate tail clear for diagnostics.

NVFP4 backend defaults for `fc1_alpha`, `fc2_alpha`, and `fc1_norm_const`
bind a workspace-owned read-only ones tensor instead of filling three tensors
on every call. Explicit contiguous FP32 tensors are also bound directly; other
layouts retain the copy path. The default tensor is separate from mutable
workspace scalar storage so pooled layers and captured graphs cannot overwrite
each other's default values. Valid strided FP32 vectors are accepted on the
first invocation as well as after warmup; shape, device and positive-finite
value checks still apply.

## What the benchmark measures

`benchmarks/moe_ep/backends/mega/kernel/sm107/bench_moe_ep_sm107_block_scaled_mega.py` reports:

- `--mode kernel`: a launch over already staged inputs, including the
  required output/reset operations and dispatch, both GEMMs, and combine.
- `--mode compute`: inputs staged once, then backend `compute()` with a
  preallocated owned output reused across calls. Includes the backend wrapper,
  required resets/reduction and kernel, but no recurring input staging. Separate
  reduction writes aligned contiguous outputs directly; other layouts and
  in-kernel reduction use a workspace output followed by a copy.
- `--mode forward`: public `MoEEpLayer.forward()` with BF16 inputs, including
  validation, quantization/staging, owned output handling, and the kernel.
- `--execution eager|graph`: eager launches or replay of a warmed CUDA
  graph. These are separate series, not interchangeable measurements.

CUDA events measure the GPU stream interval. Eager intervals can include device
idle gaps while the host enqueues work. `--eager-completed-wall` instead measures
host dispatch through device completion for each eager call. `--prequantized`
prepares activation bytes before the forward span.
`compute` allocates its output once before warmup and graph capture. Eager
`forward` allocates on each call; graph `forward` performs Python validation
and output allocation during capture, outside replay timing. Graph capture
and initial replay warmup are outside timing.
The `timing_protocol` record states the input-staging boundary, output
ownership/allocation, GPU timing scope, and number of replay warmups.

Cache policy is independent of synchronization. The default L2-flushed series
allocates and fills a fresh 300 MiB FP32 buffer before each start event,
matching the historical Blackwell harness. The buffer stays alive through the
launch; allocation and random writes are outside the event window.
`--no-l2-flush` selects consecutive launches without those writes. Both series
use a barrier before the timed batch and no inter-iteration barriers. CUDA-event
timing has no per-call host synchronization; completed-wall timing synchronizes
after each call. A
barrier before every iteration would instead measure a different, from-idle
protocol. Match that policy as well as the cache policy on both sides of a
comparison. Flush memory is included in PyTorch allocator measurements.

The benchmark reports two latency statistics:

- `max_rank_p50_us`: maximum of each rank's median, matching the Blackwell
  autotuner's aggregation. This is the primary latency statistic and the
  denominator of `model_tflops_per_rank`.
- `p50_rank0_us`: rank-zero median, matching historical Blackwell benchmark tables.

Raw samples remain available for offline tail-latency and variability analysis.

These are durations from each rank's local CUDA events, not a synchronized
cross-device wall-clock timestamp. Schema-version-3 JSONL preserves
every rank's samples, full resolved
configuration, geometry, live/capacity counts, seed and repetition, software versions,
repository status, preprocessing time, PyTorch peak memory, and workspace
sizes. PyTorch allocator peaks do not account for all external NVSHMEM heap
allocations; inspect the workspace sizes and NVSHMEM heap configuration too.
Version 3 adds the maximum of per-rank medians and identifies the primary
statistic. Version 2 used `p50_max_rank_us` for model TFLOPS, allocated eager
compute output per call, and reused the flush buffer. Keep those protocols
separate when comparing old and new records.

Before accepting a result, the harness compares evenly spaced output rows,
including the first and last, to a collective Torch oracle using the actual
quantized bytes. It also checks the entire output for nonfinite values.
The 64-row sample is a benchmark guard, not a replacement for full small
problem correctness tests or sanitizer coverage.

The default geometry is H=7168, I=3072, E=384, top-k=6. Override it with
`--hidden`, `--intermediate`, `--num-experts`, and `--topk`. `--tokens`
controls live rows; `--capacity` fixes a larger workspace capacity.
`--seed` controls weight and routing generation. `--quant-kind all`
selects all five formats; `both` retains NVFP4 plus E4M3.

Defaults are 20 warmups and 50 timed iterations. Run three fresh processes
with the same seed, labeling them `--repetition 1`, `2`, and `3`, to check
repeatability. This flag labels a run; it does not launch repetitions. Change
seeds in a separate routing-variation experiment, and increase iterations or
repetitions if the variability does not resolve the claimed difference.

## Comparing source revisions

Report standard and GenPhase separately, keeping the workload, quantization,
routing-weight position, reduction, graph capacity and measurement boundary
matched. Use `--kernel-variant inference|genphase` to select the implementation.
For default standard comparisons, use `--knobs default` on both revisions.
GenPhase requires an admitted configuration: use `--knobs '{}'` for its native
defaults with bulk stores and a four-CTA cluster, or `--knobs heuristic` for the
decode heuristic. For tuned
comparisons, search each revision's supported settings and confirm each winner
in fresh processes. Record the search grid and winning settings; a result from
an explicit grid does not establish that automatic selection finds it.

The benchmark accepts `--activation situ --situ-beta 4 --situ-linear-beta 25`,
`--gate-up-clamp`, and `--routing-weight-position early|late`. Standard inference
also accepts `--use-tanh-sigmoid --epilogue-warpgroups 2` with a bulk-store
tactic. The resolved configuration records these options. Compare the new
options against the old revision's best supported configuration, and retain a
default comparison so that tuning does not hide a regression.

For example, this measures standard SiTU with default launch settings:

```bash
torchrun --standalone --nproc_per_node=4 \
  benchmarks/moe_ep/backends/mega/kernel/sm107/bench_moe_ep_sm107_block_scaled_mega.py \
  --kernel-variant inference --quant-kind nvfp4 \
  --hidden 3584 --intermediate 3072 --num-experts 896 --topk 16 \
  --tokens 128,2048,8192 --activation situ --situ-beta 4 --situ-linear-beta 25 \
  --routing balanced --routing-weight-position late --variant bf16 \
  --mode forward --execution graph --knobs default
```

## Knob policies

`--knobs default` uses the public backend defaults (also the benchmark
default). `heuristic` selects `default_knobs()`; `cache` resolves a
previously qualified local winner; a JSON object supplies explicit shim
knobs. `reported` replays the profile table carried by PR #4601, restricted
to its EP4/H7168/I3072/E384/K6 geometry and listed token counts. Those
profiles came from NVFP4; their MXFP8 adaptation is a candidate, not a
measured MXFP8 optimum.

Engine configuration has the same distinction: `knobs=None` preserves
explicit fields, `knobs="cache"` performs lookup with heuristic fallback,
and a dictionary overrides fields. `knobs="auto"` also permits collective
tuning during a FlashInfer `autotune_v2()` warmup. It uses the same candidates
and sampled numerical checks as the offline tuner.

Distributed NVFP4, MXFP8, MXFP4 and MXFP8 × MXFP4 SwiGLU inference uses the
cache-miss schedule when launch controls are omitted, with BF16, NVFP4 or
MXFP8 combine. It uses 4×1 preferred clusters with a 2×1 fallback and runs
without a cache lookup. With `in_kernel_fc2_reduce=True` it uses the same
schedule and keeps in-kernel reduction, which a cache miss under
`knobs="cache"` does not. An explicit schedule, work assignment, bulk FC2
setting, epilogue flags, or fixed knob dictionary keeps the manual defaults
for the remaining controls.

Automatic selection checks FlashInfer records first, then the MegaMoE cache
file, using the same capacity/live-token buckets and numerical compatibility
rules. Replay can import a compatible file record into memory. Tuning requires
matching measurement provenance; an older record without it triggers a search.
Every selected winner is also written to the configured MegaMoE file, including on a
FlashInfer cache hit. Disabling the MegaMoE file with
`FLASHINFER_MOE_EP_KNOB_CACHE=off` does not disable FlashInfer's cache.
The installed winner and its cache identity belong to the workspace. Returning
to an earlier store or policy reselects from that store if a different winner
has since been installed.

Compatibility uses the existing MegaMoE backend revision, standard FlashInfer
v2 environment metadata, and numerical, device and resource checks. Python
source files are not hashed for tuning compatibility. Update `BACKEND_REVISION`
in `flashinfer/moe_ep/shims/sm107/cutedsl_megamoe/knob_cache.py` when kernel or knob semantics invalidate previous results.

Without an enabled autotune context, an automatic layer can install a cached
winner; a miss uses its initial heuristic configuration and leaves tuning
pending. Initial allocation does not read either cache, so rank-local files
cannot change allocation before collective selection. All EP ranks must enter
matching contexts and forwards. Use `autotune_v2()` for automatic persistent
output. The protocol publishes on EP rank zero; every rank participates in
selection and execution:

```python
with autotune_v2():
    layer.warmup(tensors)  # Construct the layer with knobs="auto".
```

A later process can load the managed store with `autotune_v2(mode="replay")`.
No `cache=` filename is required. `persistent_cache=False` disables both managed
storage and the MegaMoE compatibility file for the context. Protocol records
are not read or written by the v1 JSON API.

`tuning_buckets` and `round_up=True` are not supported for automatic selection
and raise before cache lookup or tuning. Prepare workspaces with the desired
capacities instead; selection retains MegaMoE's capacity/live-token lookup.

The default measurement captures eight launches of the prepared candidate in
one CUDA graph and, after eight warm-up replays, times replays with CUDA events.
A sample then holds no Python launch code. Explicit
`MeasurementPolicy(execution_mode="eager")` times eager launches and includes
per-call host overhead; `execution_mode="cuda_graph"` replays one launch per
sample.
`cold_l2=True` flushes L2 before each measured invocation, outside its timed
interval. Every mode measures the kernel boundary without input staging and
takes the median of matched maximum-rank samples. Policies have separate cache
identities. Capture-unsupported candidates are skipped collectively; GPU launch
failures abort. The diagnostic CUPTI timer uses a collective CUDA-event fallback
if tracing is unavailable on any rank, as in the framework's ordinary profiler.

Tune before CUDA graph capture. Automatic workspaces are private to their
layer. Winner installation retains staged inputs and transformed weights and
can replace output buffers, kernel scratch and compiled state. Reacquire borrowed
output views after selection. Once captured, a workspace cannot
install another winner. A later Python forward that needs selection replaces
the default workspace before staging inputs and keeps the old storage alive
until layer destruction. Existing graphs continue to use their original
workspace. The replacement shares transformed weights and needs its own graph
capture. Tuning and graph replay must run sequentially.
Repeated capture and replacement can retain more than two workspaces. Use
explicit handles when old workspaces need to be released before layer destruction.
Each eager automatic forward coordinates selection across the EP group, even
when this rank needs no change. A peer may have invalidated its local cache.
Default workspaces also coordinate replacement before allocating storage.
CUDA graph replay does not run these host checks.

For explicit lifetime control, use `layer.create_workspace(capacity)` on an
automatic layer. Each handle has independent storage and selection state, even
at the same capacity. Pass it to `warmup(..., workspace=handle)` inside the v2
context, then capture `forward(..., workspace=handle)`. Handles keep stable
addresses after capture; later tuning requires another handle. Destroy a handle
collectively only after retiring its referencing graphs and synchronizing all
work that uses it. A store/policy switch or `autotune_v2_reload()` invalidates
the automatic selection's local identity.
Automatic handles accept the offline `live_tokens` profile hint but warn at
creation that it does not affect automatic selection. Their lookup uses the
actual warmup or forward batch, taking the maximum live count across EP ranks.
`layer.get_tuned_knobs(workspace=handle)` returns that handle's selected
configuration; omitting `workspace` returns the default workspace's result.
Neither getter allocates or performs selection.
Warm up again before capture after changing the cache or measurement policy.
If the new store has no compatible winner and tuning is disabled, an uncaptured
workspace returns to its initial configuration instead of keeping the old
store's winner. Captured explicit handles retain their prepared configuration.
Adding `moe_ep.sm107.cutedsl.native.v1` to `skip_ops` forces initial knobs without
cache lookup or search. Apply it before capture; a captured explicit handle
with a selected winner requires a new handle to prepare the fallback.

## Benchmark workloads

The primary historical Blackwell-table comparison uses EP4, NVFP4 activations
and weights with BF16 combine, and **both** geometries:

| Geometry | Hidden | Intermediate | Experts | Top-k |
| --- | ---: | ---: | ---: | ---: |
| Main Blackwell table | 7168 | 2048 | 256 | 8 |
| Original Rubin PR / Blackwell v4-pro table | 7168 | 3072 | 384 | 6 |

Use tokens/rank **8,64,512,1024,2048,4096,8192**, capacity
`max(64, next_power_of_two(tokens))`, and `--routing gaussian`. This routing
uses FP32 normal scores, unsorted top-k, and the selected score values as
weights (not softmax or independent random weights). `--seed 0` matches the
historical per-rank routing seeds `17 + rank`. `both` still selects the legacy
balanced and power-law generators for supplementary load-skew experiments.

Run **separate reduction** (`--variant bf16`) and **in-kernel atomic reduction**
(`--variant ikr`) as distinct variants. Both communicate BF16 partial results;
IKR is nondeterministic. The variant overrides the reduction setting in explicit
or heuristic knobs; a cached profile must resolve to the requested variant or
the benchmark fails. The resolved variant and combine dtype are recorded.
`--knobs heuristic` selects per-size profiles, matching the policy category of
the historical table; architecture-specific profiles need not have equal tiles.

`--input-profile blackwell --seed 0` also matches the pinned benchmark's BF16
normal activations (seed `7 + rank`, divided by 10) and weights (seed
`13 + rank`, divided by 15). It allocates the canonical weight bank before
chunked conversion to preserve the original RNG sequence. That bank and all
input generation/preprocessing are outside the timed span. Quantization remains
backend-specific; the historical and current software stacks must be reported.
This profile also selects the historical gate/up activation clamp of 10.0.
The default `rubin` input profile retains the original scaled random fixtures.

Use `compute` / eager with per-iteration L2 flushing, 20 warmups / 50 samples,
three independent process repetitions, and rank-zero median for the historical
comparison. Kernel/forward characterization uses eager/graph without flushing;
EP2/8 are scaling experiments, not matches to the historical EP4 table.
DeepGEMM is excluded from this campaign. The benchmark CLI exposes BF16 combine,
in-kernel reduction and either kernel variant. Select quantized combine through
the backend API or offline tuner.

Example primary-series invocation (repeat for each geometry, variant and token
count above, starting a fresh process for each point):

```bash
export CUTE_DSL_ARCH=sm_107a
: "${FI_RESULTS:?Set a fresh persistent results directory}"
mkdir -p "$FI_RESULTS"
for fi_variant in bf16 ikr; do
  for fi_repeat in 1 2 3; do
    torchrun --standalone --nproc_per_node=4 benchmarks/moe_ep/backends/mega/kernel/sm107/bench_moe_ep_sm107_block_scaled_mega.py \
      --hidden 7168 --intermediate 2048 --num-experts 256 --topk 8 \
      --quant-kind nvfp4 --routing gaussian --input-profile blackwell \
      --tokens 8 --capacity 64 --variant "$fi_variant" --knobs heuristic \
      --mode compute --execution eager --warmup 20 --iters 50 --seed 0 \
      --repetition "$fi_repeat" \
      --output "$FI_RESULTS/ep4-v3-$fi_variant-t8-repeat$fi_repeat.jsonl"
  done
done
```

The second geometry's historical table contains only 8/64/512/2048/8192 rows;
its 1024/4096 token-count cases have no counterpart in that table.
Separate supplementary runs can study tuned profiles, other formats,
fixed-large-capacity decode, balanced/power-law skew, and reported PR knobs.

These runs generate and transform weights before timing. The row-chunked
preprocessor bounds scratch memory, and expert concatenation preserves
K-major layout. Also measure a full canonical local weight bank when
evaluating model-load memory; chunked synthetic generation alone does not
represent retaining all canonical weights during conversion.

Compare changes by running the same harness, geometry, seed, topology,
clocks, software, warmup/sample counts, output semantics, synchronization,
cache policy, and measurement mode at both revisions. Same-Rubin performance improvements require a qualified baseline on the same
SM107 node. Historical cross-architecture comparisons do not isolate hardware
from software-stack differences. Historical
Blackwell microbenchmarks report rank-zero median and prestage inputs even in
their `e2e_pipelined` mode. The [linked harness](https://github.com/mhoqueanik/moe_ep_benchmark/blob/ba9f8acb70da21f01d47963ba1f6d365cbe8d139/bench_moe_ep_mega.py)
reuses its output and flushes L2 on every timed iteration. Match that protocol
with `--mode compute --execution eager --warmup 20 --iters 50`, leaving L2
flushing enabled, and compare `p50_rank0_us`. Match geometry, live/capacity
counts, routing, and input distributions as well.
Rubin's `max_rank_p50_us` now uses the same rank aggregation as the Blackwell
autotuner. The autotuner times synchronized host wall-clock calls; this
benchmark uses CUDA events, so matching aggregation alone does not make
their absolute latencies comparable.
Do not treat old Blackwell numbers as Rubin acceptance thresholds.
Report Torch staging cost separately when evaluating a fused staging implementation.

## Offline tuning

The regular inference grid has 32 structural candidates, or 64 when in-kernel
reduction is allowed. It includes N64 tiles at two K depths, N128/N256 tiles,
uniform and mixed clusters, and FC2 bulk stores on/off. Candidates are ordered
for prefix-limited searches and deduplicated before applying a limit. N64 bulk
stores use one TMA stage; wider-tile bulk candidates use two. GenPhase has its
own grid. Layer warmup and the offline CLI use the same candidate generator.

The CLI always searches afresh and leaves its input workspace unchanged. It
writes each winner to the managed FlashInfer v2 store and the MegaMoE file on
EP rank zero. The default store is `FLASHINFER_CACHE_DIR/autotune`;
`FLASHINFER_AUTOTUNE_CACHE_DIR` overrides its root directory. Applications use
`autotune_v2()` or `autotune_v2(mode="replay")` to reuse these results.
The managed record and MegaMoE file include implementation, dependency,
fixed-resource and measurement compatibility information.

Pass `--kernel-variant auto` to search inference and GenPhase in one run.
Both use the same generated inputs and complete-forward timing. Variants that
cannot support the capacity or numerical settings are excluded. The CLI writes
each variant's winner and the overall selection through the same v2 protocol
as layer warmup, bypassing cached winners at both levels. It does not install
or prepare the final winner after the search.

`--max-candidates` limits each variant's grid separately. `--sweep schedule`
resolves each variant's base on EP rank zero and shares the grid across ranks.
An explicit `--base-knobs` dictionary is applied to both variants. The sweep
fails before tuning if an eligible variant has no valid schedule candidates;
use a compatible base or select an explicit variant. Workload, warmup and
measurement options apply to both searches. The default remains
`--kernel-variant inference`.

Use a separate cache file for each qualification job to avoid concurrent
writers. Start with the regular candidate grid; use a schedule sweep with
production-like skew after correctness passes:

```bash
export CUTE_DSL_ARCH=sm_107a
export FLASHINFER_MOE_EP_KNOB_CACHE=/tmp/sm107-qualified-knobs.json
timeout --kill-after=15s 3600s torchrun --standalone --nproc_per_node=4 \
  -m flashinfer.moe_ep.tune --arch sm107 --dtype nvfp4 \
  --hidden 7168 --intermediate 3072 --num-experts 384 --topk 6 \
  --max-tokens 1024 4096 32768 --warmup-iters 5 --timed-iters 30
```

The tuner verifies collective candidate agreement, rejects invalid geometry
before symmetric allocation, prepares each candidate on every rank before
launching, checks sampled outputs against a Torch oracle, then times CUDA graph
replays of the candidate with CUDA events. Preparation failures are reported across the EP group. It reduces each iteration with
MAX across ranks before taking the median. Only a candidate passing the
numerical checks can enter the cache. Runtime failures stop the job;
relaunch in fresh workers instead of continuing on a failed CUDA context.

Select SiTU with `--activation situ --situ-beta <value>
--situ-linear-beta <value>`. Both beta parameters must be positive and finite;
SiTU cannot be combined with `--gate-up-clamp`.
For NVFP4, `--input-norm-const`, `--fc1-alpha`, `--fc2-alpha`, and
`--fc1-norm-const` set positive, finite scalars for the generated tuning inputs.
Each expert uses the same CLI value. These values are passed to the numerical
reference and every candidate. The layer API also accepts distinct values per
local expert; see the [normalization contract](../../../../../docs/design_docs/moe_ep_sm107_qualification.md#nvfp4-normalization).

The cache distinguishes the SM107 implementation revision, geometry,
quantization, kernel variant, combine format, activation and beta parameters,
gate/up clamp, early/late routing weights, and nondeterminism permission.
Legacy entries from the original PR are ignored. In-kernel reduction is
excluded by default; `--allow-nondeterministic` opts it into tuning.
Engine-side cache lookup requires `in_kernel_fc2_reduce=True` to permit
such an entry, and early routing weights are mandatory for that mode.
Record accuracy and replay variability for any selected nondeterministic
configuration. Retune after changing the kernel, compiler, device
partition, topology, or relevant runtime configuration.

## GenPhase selection

Set `kernel_variant="genphase"`, `cluster_shape_mn=(4, 1)`, and
`fc2_use_bulk=True` on a Rubin backend config. GenPhase accepts at most 1024
tokens per rank and uses BF16 combine. It supports separate reduction with
either routing-weight position; in-kernel reduction requires early weights.
Separate reduction uses the self-validating BF16 plane for top-k up to 31 and
the static reducer for larger top-k counts.
Mixed clusters and token-back tuning do not apply to this composition.
Tile K must be 256 for NVFP4 activations or 128 for MXFP8 activations so that
each gathered row occupies one 128-byte swizzle atom.

Use `--kernel-variant genphase` with the offline tuner. Its candidates and
cache entries are separate from the generic inference kernel. A cache miss
uses the fixed GenPhase cluster and bulk-store settings.
The automatic N128/N256 bulk candidates use two FC2 TMA stages. To test one
stage, supply `fc2_tma_stages=1` in explicit knobs, or use it in the base knobs
for an offline schedule sweep.

GenPhase also accepts `mma_tiler_mnk=(256, 64, 128)` for MXFP8 E4M3
activations and weights, or mixed MXFP4 weights with MXFP8 activations.
The default candidate menu includes this tile with cluster `(4, 1)` and
one FC2 TMA stage. MXFP8 E4M3 also admits an explicitly selected `(2, 1)`
cluster; mixed MXFP4/MXFP8 requires `(4, 1)`. NVFP4 accepts an explicitly
selected `(256, 64, 256)` tile with cluster `(4, 1)` and one FC2 TMA stage;
its default search menu retains N128/N256. N64 is a tile dimension, not
the number of live tokens.
Gather4 issuance follows the live rows in each tile, including partially
filled tiles, while retaining matching barrier transaction counts.

For N64 with `world_size > 1`, use grouped scheduling or routed Decode with a
uniform `(4, 1)` cluster. That Decode geometry also admits MXFP8 E5M2 and
MXFP4 activations with the tile K for their format. Multirank N64
phase-interleave is unsupported. The same restrictions apply to tuner
candidates. EP1 phase-interleave remains available.

Retune to compare the additional candidates for your workload. The default
kernel family remains `inference`; these candidates do not automatically
select GenPhase for existing callers.

Both families mask invalid route slots during separate BF16 top-k reduction,
so their production launch can omit clearing the combine payload first.
This internal optimization applies without a caller API change. Quantized
combine and in-kernel top-k reduction retain their existing clearing paths.

Standard inference owns a separate temporary buffer sized by the native
kernel. The adapter retains it across graph replay and replaces it when
rebuilding execution state. GenPhase keeps its existing workspace interface.

### Explicit decode scheduling

GenPhase Decode uses the atomic work allocator. It supports uniform `(4, 1)`
and `(2, 1)` clusters at N128 and N256. In `schedule_policy=("decode", lead)`,
set the FC1 lead to an integer from 0 to 65535 or use `None` to issue all
FC1 tiles in a stream before its FC2 tiles. Shared experts can use Decode
with separate BF16 reduction. Multirank Decode with shared experts requires
N128 or N256. Batch-invariant GenPhase uses grouped scheduling.

Select this schedule explicitly when comparing a provider integration that used
it. Match `epi_flag_batches` too: `(1, 4)` and the default `(4, 2)` have different
completion schedules. The automatic search tries `("decode", None)` on N128 and
N256 in addition to grouped and phase-interleave. Select N64 Decode explicitly.

Set `knobs={"genphase_pusher_ctas": (43, 24)}` to use 43 communication
pushers, including 24 for scales. Callers of
`get_symm_buffer_for_sm107_block_scaled_mega_moe` pass
`genphase_pusher_ctas=(43, 24)` directly. The default is 27 pushers,
including 8 for scales. The default search does not vary these counts.
An override must fit the entire communication grid on the device in one
resident wave, including one CTA per rank, the helper CTA, and cluster padding.

### Die-aware decode (`die_aware`)

A Rubin GPU has two dies (locality domains), each reading its own memory at
about twice the bandwidth of the other's; ordinary allocations interleave both.
The decode schedule has two die-aware forms, selected with `die_aware` on the
NVFP4 backend config:

- `"on"` halves every expert's weight rows between the dies' memory (die-major:
  entry `half * E + e` holds expert `e`'s half) and has each die's clusters claim
  their own half first; each half must be a whole number of 128-row scale blocks
  and of cluster tiles (512 rows at cluster `(4, 1)`, 256 at `(2, 1)`; tuning
  tries both clusters, `(4, 1)` first).
- `"expert_half"` homes the first and the second half of the local experts on
  one die each; it needs an even local expert count, and when few experts are
  routed the two dies get unequal work.

Pass standard-layout weights as usual: the backend copies them into the
placement when it prepares them. Weights it already placed for the mode, in the
mode's layout, such as another layer's `get_transformed_weights()`, are used as
they are (one copy shared by the layers). The ranks prepare their weights
together, as part of the layer's construction: if the validation of the weight
pack or of the config's NVFP4 scalars (`fc1_alpha`, `fc2_alpha`,
`fc1_norm_const`, tensors of each rank's experts), the preprocessing or the
placement fails on any rank (e.g. a pack with the wrong expert count, a weight
of the wrong shape, no locality-domain memory left), every rank raises. The
layer then runs GenPhase with `schedule_policy=('decode', lead)` (a cached or
explicit non-decode schedule is replaced by `('decode', None)`, and under `"on"`
a `(4, 1)` cluster whose tiles do not fit the dies' halves by `(2, 1)`), so
`kernel_variant="genphase"`, no shared expert and `batch_invariant=False` are
required, and automatic tuning searches the decode tiles (workspace tuning
searches GenPhase only, for `kernel_variant="auto"` too). Each CTA's die comes
from `cute.arch.locality_domain_id`; where the CuTe DSL lacks it, from `%smid`
and the SM-to-die table probed once per device. With separate top-k reduction
(the default), outputs are bit-identical to the die-blind decode schedule's; the
opt-in in-kernel reduction (`in_kernel_fc2_reduce=True`) accumulates in an order
that varies between runs, so its outputs are not.

Both forms launch more CTAs than the larger die has SMs, so an SM budget
(`max_sm_count`) must leave that many; the kernel refuses a smaller one. `"on"`
needs a resident cluster on each die, because a die never takes the other's FC1
work: it refuses a launching stream that cannot use every SM (a green context,
an MPS share) or whose SM count the driver cannot report; work running
concurrently on one die delays its launch until that work ends. The ranks agree
on each launching stream at their first eager launch on it, with that launch's
preparation (the workspace's compile, at its first launch): a collective step,
so they must take up their launch streams in the same order. A stream is told
by the driver's stream ID (`cuStreamGetId`), as a new stream can get a destroyed
one's handle. If any rank's stream falls short, its ID cannot be reported or its
preparation fails, every rank raises before any launches. A first launch under
CUDA graph capture checks the rank's own stream (nothing executes during
capture). `"expert_half"` has no such requirement.

The placed weights are driver memory (`flashinfer.locality_domain`), outside
PyTorch's allocator and its statistics. `MoEEpMegaLayer.destroy()` returns the
layer's own copy, after a device synchronize, so call it while no CUDA graph
capture is underway on the device on any stream; memory that other references
kept alive (aliases from `get_transformed_weights()`) returns at the next
placement on the device, or with
`flashinfer.locality_domain.release_deferred(device)` once those references are
gone and the CUDA graphs reading them have retired.

On DeepSeek-V3-sized experts at EP4, `"on"` ran 5-14% faster than the tuned
GenPhase configuration from 1 to 512 tokens per rank. Placed weights slow the
die-blind schedules by about 5% (each tile's weights then sit in one die's
memory), and the standard kernel does not read the die-major layout, so the
option suits layers that run GenPhase decode only, such as dedicated decode
instances.

## Quantized combine selection

Set `combine_dtype="nvfp4"` or `combine_dtype="mxfp8"` on a Rubin backend
config, or pass `--combine-dtype nvfp4` or `--combine-dtype mxfp8` to the SM107
offline tuner. This compresses each
expert's FC2 return payload before top-k reduction. It does not change weight
or activation precision, and the final output remains BF16.

NVFP4 combine uses packed E2M1 values with a BF16 amax per 16 elements.
MXFP8 combine uses E4M3 values with an E8M0 scale per 32 elements. Both
require `kernel_variant="inference"` and `in_kernel_fc2_reduce=False`. Each format has
separate workspace and tuning-cache entries. Numerical checks include the
return quantization before applying late routing weights and reducing experts.

The peer-facing bulk store does not support FP4 payloads. With
`token_back_mode="epi_warps"`, use `fc2_use_bulk=False`. Bulk stores are legal
when `standalone_warps` or `reuse_dispatch_warps` returns the data from a local
buffer. The NVFP4 combine cache fallback keeps epilogue warps and disables bulk
stores. MXFP8 combine supports the peer-facing bulk store.

With NVFP4 combine and a local bulk store, set `knobs={"fc2_scale_tma": True}`
to store the scales with TMA. It defaults to off.
