# Backend implementation notes

Read the relevant contract before changing dispatch, captured-buffer lifetimes,
or dtypes. General workflow rules are in [AGENTS.md](../../AGENTS.md).

- [cuDNN linear attention](#cudnn-linear-attention)
- [cuDNN query sparse attention](#cudnn-query-sparse-attention)
- [Autotuner cache changes](#autotuner-cache-changes)
- [Attention plans and CUDA graphs](#attention-plan-and-cuda-graph-lifetime)
- [SM100 blk64 Sage FP8 and KV tails](#sm100-blk64-sage-fp8-and-kv-tails)
- [Grouped FP8 GEMM](#grouped-fp8-gemm)
- [SM120 specialized SSD prefill](#sm120-specialized-ssd-prefill-precision-and-allocation)
- [SM90 FP4 MegaMoE](#sm90-fp4-megamoe)
- [SM120 MXFP4 x MXFP8 MegaMoE](#sm120-mxfp4-x-mxfp8-megamoe)
- [Prims-TS decode dtypes](#prims-ts-decode-dtypes)

## cuDNN linear attention

Use `nvidia-cudnn-frontend>=1.34.0`; automatic selection also requires CuTe DSL
4.7+. KDA/GDN normalization adds `1e-6`, without an epsilon argument. KDA's
SM100/SM103 policies live in `flashinfer/kda.py`; GDN's SM100 policy lives in
`flashinfer/gdn_prefill.py`. See [KDA shape regions](../api/kda.rst).

Auto-selected cuDNN ignores the native KDA workspace; native fallback uses it.
Explicit state-pool calls require unique, in-range slots, while automatic
selection keeps pools on their native route. Validate outputs and final states
when changing these policies.

Use `benchmarks/bench_cudnn_linear_attention.py` for public-call comparisons.
Its raw-gate GDN baseline includes Torch transforms, unlike a vLLM fused-producer
baseline. Report host CPU, completed wall, and reset-inclusive CUDA graph times
separately.

## cuDNN query sparse attention

Both APIs take BF16 Q/K/V. `flashinfer.qsa_forward` selects blocks with a packed
`uint8` QSA block bitmap; `flashinfer.qsa_indexed_forward` accepts existing
causal token IDs arranged in non-overlapping four-slot groups (a complete block,
four `-1` padding slots, or a partial causal tail followed by `-1`). These
device-value rules are a caller contract and are not checked on the host; see
the docstrings in `flashinfer/qsa.py`. Both call `cudnn.ops` and return
`(out, out_fp32, lse)`. Keep `out_fp32` as `None` when cuDNN omits it so the
FP32 natural-log LSE stays at index 2. Neither API registers autograd. Keep
imports lazy and preserve these input/output contracts.

Validate dispatch changes during CUDA graph replay. Indexed forward is not
bitwise repeatable because index compaction can change accumulation order.
On cuDNN Frontend 1.32, cover the bitmap boundary at 512/513 tokens.

## Autotuner cache changes

The v1 autotuner cache file (`load_configs` / `save_configs` /
`autotune(cache=...)`) is deprecated and single-writer. Support for concurrent
writers belongs in the managed `autotune_v2` store. Processes that save one
after another still share a v1 file: `save_configs` re-reads the file and
merges this process's entries over the on-disk ones instead of overwriting the
file. Any change that drops, invalidates, or rewrites cached entries must
respect that:

- Decide what to remove from disk at save time against the entry currently on
  disk, not from a load-time snapshot; another writer may have re-tuned the
  same key to a valid tactic since this process loaded the file.
- `AutoTuner._invalidated_file_keys` is reserved for superseded-runner
  invalidation and is removed from the file unconditionally. Do not reuse it
  for a new reason; keep separate state and re-check the on-disk value.
- Before touching shared `AutoTuner` state, read every consumer of the field
  and note what each one assumes.
- The tactics blocklist (`FLASHINFER_TACTICS_BLOCKLIST`, loaded once in
  `AutoTuner.__init__`) belongs to one process. It applies at every
  cached-winner source (memory, config file, managed cache, bundled config),
  where a listed entry is a miss. The managed store is shared, so retiring a
  key keeps a listed record, also when distributed tuning retires the key
  before profiling; a successful retune overwrites it through publish.
  `ManagedAutotuneCache.discard(keep=...)` decides on the record on disk, not
  on the lookup memos, since another process may have published after this
  one remembered a miss or a winner. The check and the removal hold the
  entry's writer lock, which publish also takes.
  See `TestBlocklistAllSources` in
  `tests/autotuner/test_tactics_blocklist.py` and
  `tests/cpu/autotuner/test_managed_store_multiwriter.py`.
- Add a two-writer regression in `tests/autotuner/` using two independent
  `AutoTuner` instances (reset `AutoTuner._instance` between them): writer A
  drops or invalidates a key, writer B re-tunes it to a permitted tactic and
  saves, writer A enters `autotune(False, cache=<another path>)` and then saves
  to the original path; writer B's entry must survive. See
  `TestBlocklistCacheFiles` in `tests/autotuner/test_tactics_blocklist.py`.
  These tests run on CPU with a stubbed `_profile_single_kernel`.
- That regression covers the v1 file between one process's load and its save.
  For an operation on the managed store, add it to a scenario in
  `tests/cpu/autotuner/test_managed_store_interleavings.py`. Each process is a
  thread with its own store. The test runs every order of the processes' steps
  on an entry file or its writer lock and checks that each order is
  linearizable.

## Attention plan and CUDA Graph lifetime

FlashInfer requires cuDNN Frontend >=1.34.0. Attention code can rely on its
cumulative-length graph arguments, shape-override constructor, short-cache
placement, and CUDA-graph replay hint. Do not retain compatibility branches for
older FE releases. Backend versions and native/runtime capabilities remain
separate: token offsets require backend 9.24 (mixed masks/FP8 require 9.25), and
the single-token GQA Stats bug is guarded until 9.27. Keep checks that ensure
both backend and FROST remain usable through the common graph contract.

### Hopper FA3 query-head packing

For equal head dimensions of 64, 128 or 256, FA3 can combine the query heads
of each KV head in one tile. Only standard and soft-capped attention opt in.
FP8, custom variants and schedules shared across heads keep the original
query-head mapping. Eager planning compares the tile counts summed over
requests. A packed tile has 64 rows when the longest packed query fits, or when
splitting from 128-row to 64-row tiles fits in the same number of SM waves
(`ceil_div(tiles_64, SM_count) <= ceil_div(tiles_128, SM_count)`) and fits the
persistent schedule; otherwise 128.
Packing must reduce the tile count and fit the persistent schedule in the
integer workspace with at most 4096 tiles per KV head. The 64-row packed
kernel uses a 3-stage KV pipeline (`CTA_KV = 64` for `HEAD_DIM_VO == 256`,
`128` otherwise) and keeps QK and PV overlapped in its single consumer
warpgroup; 16-bit non-multi-item-scoring paged kernels use `CTA_KV = 64` for
`HEAD_DIM_VO == 256` and `128` otherwise (3 stages for `HEAD_DIM_VO == 64` and
2 stages for `128`/`256`), while FP8 and multi-item-scoring unpacked paged
kernels keep `CTA_KV = 32` for `256` and `96` otherwise.

### Hopper FA3 Split-KV

When an eligible standard or soft-capped FA3 plan leaves SMs under-occupied or
imbalanced on long KV contexts (`effective_kv >= 1024`, unwindowed, non-FP8,
non-multi-item-scoring, and `disable_split_kv=False`), `PrefillSM90Plan`
partitions KV tiles across splits and launches `SplitKVCombineKernel` to merge
partial `(O, LSE)` outputs in `float32`. If the caller's float or int workspace
cannot fit the split schedule, the planner falls back cleanly to unsplit
execution without raising. Under CUDA graph capture, split-KV reserves fixed
workspace capacities and runs a persistent combine grid so `plan_info` stays
invariant across replays; `disable_split_kv` cannot change across replans of a
captured FA3 wrapper. FA3 Split-KV is deterministic for a fixed plan because
partials write to disjoint slots and `SplitKVCombineKernel` merges splits in a
fixed order, but split counts depend on whole-batch occupancy and makespan.
Passing `disable_split_kv=True` or a positive `fixed_split_size` disables FA3
splitting so outputs remain batch-size invariant.

CUDA graphs retain the kernel specialization and schedule pointers. Plan
using the fixed row capacity and batch size to estimate the query length
and wave counts, and reserve space for per-request rounding. Repartitioning
rows on replay may change the work lists while preserving all offsets.

For non-FP8 paged queries of at most 64 tokens, native auto routing keeps
FA3 when the packed query reaches 64 rows, tiles reach at least
`(SM_count * 3) // 4` for single-warpgroup `CTA_Q = 64` or `min(64, SM_count // 2)`
for 2-warpgroup `CTA_Q = 128` across KV heads (using the same wave-aware
64- vs 128-row tile selection as `PrefillSM90Plan`), and the tiles are at
least half full on average. The cuDNN admission checks below still apply.
Hopper FA3 paged kernels require equal K and V page and token strides
(`k_page_stride == v_page_stride` and `k_stride_n == v_stride_n`); because
`plan()` does not receive the K/V tensors, callers with unequal K/V cache
strides should pass `backend="fa2"` explicitly.

### Hopper ragged declaration cache

For unscaled, direct cumulative-length BF16/FP16 D256 ragged attention on Hopper,
cuDNN 9.24+ uses a power-of-two batch declaration bound instead of the general
4096-batch cache. Q/KV sequence cache classes remain unchanged. This reduces
work in the cuDNN SDPA kernel while retaining plan reuse within a batch bucket;
crossing that bound requires a different graph. The batch bound does not imply
a packed-Q capacity. Existing FROST packed-capacity declarations are unchanged.

This applies to unwindowed attention without sinks, explicit mask lengths or
single-token queries, for MHA/GQA ratios 1, 2, 4, 8 and 16. It does not change
ragged `auto` admission. Graph-mode wrappers already use explicit lengths and
exact declarations, so they keep that path. Validate batch-boundary replans and
retained captures in both modes with changed partitions, data, scales and
workspaces.

### Buffer ownership and graph bounds

Old captures can retain a previous provider's metadata pointers after `auto`
changes providers. Keep wrapper-owned tables and length buffers alive and
refresh them in `plan()`, even when the page table is caller-owned. `run()` must
not rebuild or repack metadata. Replay only with compatible buffers and lengths
within the capture's declared bounds.

A reserved table can exceed a capture's KV range. Declare only that range,
preserving its storage row stride and pointer. Intersect the explicit KV maximum
with caller-table capacity; use the same bound for the attention attribute and
table slice. Device lengths still mask live tokens without host readback.
Capacity must cover reserved indices and rounded graph bounds. Reserve the
owned table from graph-mode index capacity even when declarations are exact
(for example on Hopper). Test a small first cuDNN plan followed by a larger
page count within that reservation, then capture at the larger bound and
validate retained replay through shorter and longer replans. Reserved storage
does not extend the valid length range of an already captured graph.

Test changed page IDs and lengths, replacement by a caller table of another
width, and Q-partition changes after a caller-owned first plan. Shortening a KV
prefix alone can hide stale metadata. Include fallback beyond cuDNN admission
and a backend-only provider control: FROST can accept oversized descriptors the
backend rejects. Provider controls need an isolated real graph cache and a
selected-engine check. Keep lifetime/numerical tests independent of heuristic
winners and timing thresholds.

### Ragged lengths and masks

Explicit paged cuDNN plans pass `window_left` through the common graph contract.
The prepared and scaled execution paths use the same window. A value of `-1`
disables it. For a nonnegative W, let p = query_index + KV_length - Q_length
denote the bottom-right aligned query position. With `causal=True`, eligible keys
range from p-W through p. With `causal=False`, the window only excludes keys
below p-W; keys above p remain eligible up to the valid KV length. Both cases
also respect the valid sequence bounds. The low level converts W to cuDNN's W+1
inclusive left bound.
The window remains a plan-time attribute and cannot change in a retained capture.
Paged automatic admission still excludes windows pending separate qualification.

Valid attention lengths differ from physical ragged offsets: `seq_lens_q` can
be shorter than its slot. Infer lengths from adjacent offsets only when omitted.
Keep token-offset units consistent in graph descriptors and override shapes,
regardless of whether masks use lengths or cumulative lengths.

From the first graph-mode cuDNN plan, stage both mask lengths into owned
storage, even when inferred. Replan with fresh caller tensors, alternating
Q-only, KV-only, both, and omitted lengths. Replay the original capture against
a compacted reference; checking only the latest eager call misses stale
bindings and mask-representation transitions.

### FA2 scheduling and runtime scales

Standard FA2/FA3 paged adapters reject `sinks` instead of silently dropping the
tensor. This also applies to tensor-core decode when it uses the paged prefill
adapter, including a fallback from another provider. Custom sink JIT modules
retain their existing positional-argument interface; their generated kernel
must actually include the sink variant.

FA2 captures bind CPU-generated output/merge prefixes as well as indptr tensors.
Updating indptrs after switching to cuDNN leaves schedules stale when requests
exchange query rows. In graph mode, keep FA2 once planned; eager auto selection
can still change providers. Test FA2-first and cuDNN-first sequences with changed
Q partitions and page IDs.

Preserve runtime calibration scales for half-precision and FP8 inputs. Test
non-unit Q/K scales with nontrivial logits, V scaling of O with unchanged LSE,
and GPU scalar updates before replay. Plan-time predicates cannot exclude
arguments supplied only to `run()`.

### Admission without host readback

Declining cuDNN can make FA2 stage KV metadata back to the host. Use per-request
work for admission only when its lengths are already on CPU; otherwise retain
the bound-based policy. Check with a busy GPU stream and synchronization
debugging, as well as predicate-level tests.

Full-prefill admission requires each request's Q length to equal its KV length;
equal batch maxima do not prove this. Use existing CPU metadata to establish
that condition. Decline the extension if independent query-length overrides or
device-only KV lengths prevent proof. Preserve the existing prefix policy
without introducing a dispatch readback.

SM100 BF16 paged D128 auto retains its original bounded-prefix/full domains.
With existing CPU Q offsets and KV lengths, it additionally admits larger
batches and longer prefill at `num_qo_heads * sum(q_i * kv_i) >= 16 Mi`.
Full prefill requires every `q_i == kv_i`, with maximum Q in 1024–16384.
Other admitted prefixes require every Q length above 128, maximum Q at most
8192, and maximum KV in 2048–32768. HND/page16 and the existing head/dtype,
feature and runtime guards still apply. Short requests mixed with long ones
do not qualify for this extension merely because their declaration is large.
Independent Q overrides and device-only metadata keep the original policy.

### SM100/SM103 D256 paged GQA admission

The BF16 HND/page-16 prefix extension requires cuDNN 9.24+, FE 1.33+,
and native packed-split and physical-origin capability flags for the requested
width. It uses the same public cuDNN graph contract and never forces an engine.
D128 admission is independent of this extension; D64 remains on the native route.

Admission requires CPU query offsets and KV lengths, plus CPU query masks when
provided. Device-only metadata retains the native route without an admission
readback. Compute work from paired actual lengths, `Hq * sum(Qi * KVi)`;
physical slots and maximum lengths must not overestimate this work. The floor
is 16 Mi. The measured domain is batch 1–4,
Q 64–1024, KV 2048–32768, 8–64 query heads, and GQA groups 2/4/8/16, with each
KV length at least four times its query length. Every request must stay in the
same Q<=128 or Q>128 class as the declared maximum. Small-work and mixed-class
cases remain on the native route.

Test the automatic route with strided Q, independent actual query masks,
physical token origins, changed lengths/page tables and retained graph replay.
The version and native flags are necessary dependencies; benchmark evidence
from a development FE build does not establish released-wheel qualification.

### Additional Blackwell full-prefill admission

With stable FE 1.33+, the same public graph path admits BF16 HND full prefills
on SM100 and SM103 with page sizes 16 or 64. D256 MHA supports batch 1–8,
D256 GQA groups 2/4/8/16 support batch 1–16, and D128 GQA groups 4/8 support
batch 1–32. Query heads remain in 8–64.
Every actual Q length must equal its KV length, and the declared Q/KV maxima
must equal the actual maximum in 512–16384. The paired-work floor is 16 Mi.

This extension uses existing CPU offsets/lengths only. Independent Q masks,
device-only metadata, and larger declaration bounds do not extend admission.
The original routes remain available under their existing guards. D256 keeps
its matching native packed-split/physical-origin checks. FE's full-prefill
placement is a dependency; a source-build result is not released-wheel or
serving/TTFT qualification. Neither FI admission nor execution forces an engine.

### FP16 paged auto admission

With stable FE 1.33+, matching FP16 Q/KV/output uses the same paged admission
regions as BF16 described above. All architecture, layout, length, paired-work,
metadata and native width guards still apply. This dtype transfer depends on
FE's FP16 graph-declaration placement rules and uses the common backend/FROST
graph contract, without selecting a particular engine.

The transfer changes admission only. Existing shape-override eligibility is
unchanged. Test actual FP16 auto execution and retained captures; matching
predicate decisions alone does not establish runtime or performance parity.

### H100 / H200 D256 paged admission

The expanded NHD layout and page sizes 32/64/128 apply only to causal
attention. Noncausal admission retains HND with page size 16; combining these
two independently qualified extensions does not qualify their cross-product.

On H100 80GB HBM3 with 132 SMs, BF16 or FP16 D256 auto may select cuDNN
with HND or NHD KV storage and page sizes 16/32/64/128 when the native planner
selects FA2 or FA3. For maximum Q of 32–64, cuDNN also requires causal
attention and a GQA group of at least four. The domain covers batches 1–32,
query heads 8–48, GQA groups 1/2/4/8/16 and maximum Q 32–16384. Maximum KV is
131072 for causal attention and 32768 for noncausal attention. H200 (132 SMs)
shares the causal domain. Noncausal H200 attention and
other Hopper parts (H20, H100 PCIe, H200 NVL) are not qualified. Actual positive Q/KV lengths
must already be on CPU, satisfy Q≤KV per request, match the declared maxima,
and use physical query offsets as the valid query lengths. Independent masks
and device-only metadata do not extend admission. Admission also requires at
least `2**22` actual query-key pairs across query heads. For causal attention,
work is `Hq * sum(q_i * (2 * kv_i - q_i + 1) // 2)`; for noncausal attention,
work is `Hq * sum(q_i * kv_i)`. Small workloads retain their native FA2/FA3
provider. Both calculations use paired CPU lengths rather than declared maximum
lengths and add no device readback. Custom-mask, window, sinks, split-control
and runtime guards remain in force. This noncausal extension is H100-specific;
Blackwell auto admission keeps its causal guard. Q, K, V and output
must have the same BF16 or FP16 dtype; mixed precision is not admitted.

The cuDNN graph uses exact H100 declarations; Blackwell's cache buckets do not
apply. Backend and FROST remain peers behind the same public graph contract.
A graph-mode wrapper already planned for FA2 or FA3 keeps that native provider
and its schedule. A cuDNN-first wrapper may fall back while refreshing the
metadata retained by its old cuDNN captures. Validate both starting orders and
Q64/Q65 partition changes and transitions across the actual-work floor,
including numerical output and LSE after replay. Test physical NHD strides and
nonaligned KV lengths: page counts round up, and the final-page length must
reflect the remaining tokens when a captured plan grows within its reservation.

## SM100 blk64 Sage FP8 and KV tails

The CuTe blk64 kernel incorporates the Sage FP8 optimizations and prerequisite
native-tail/synchronization fixes from Block-Sparse-Attention commit `9698fce`
(upstream PR #9). Its existing MHA, head dimension 128, FP8 batch size 1 and
4/8-head admission remains in place. Cake remains the default eligible `auto`
backend; scheduler overrides and split-KV requests use CuTe as before.

Keep the real Q/K/V sequence extents in FP8 TMA descriptors. BF16 partial KV
blocks use the exact rank-5 descriptor, with Int32 or Int64 strides as required.
The softmax takes the minimum of a physical tail length and an explicit
`block_sizes` entry, even if the supplied entry is 64. It masks phantom sparse
slots independently of whether `block_sizes` is present. Valid sparse indices
and counts remain the caller's responsibility. Explicit block sizes accept
`[Nk]`, `[B,Nk]` and `[B,H,Nk]` layouts.

The direct CuTe API supports partial Q/KV tiles, variable counts, and empty rows
(zero output and negative-infinite LSE). The `BlockSparseAttentionWrapper`
accepts partial KV blocks for `vsa_sm100_blk64`, using ceiling division for the
block count; its Q-length alignment and rejection of empty sparse rows remain.
Other wrapper backends retain their existing alignment requirements.

Unsplit FP8 uses CLC by default on SM100/SM103 and a separate epilogue shared
allocation. Split-KV keeps the static default and aliases epilogue/KV storage,
with the load/epilogue pipeline protecting reuse. CLC roles must not meet on a
CTA-aligned barrier inside their independently progressing scheduler loops.
FP8 TMEM allocation and teardown still synchronize the entire CTA.

Automatic FP8 splitting uses the input device's SM count and Q-tile parallelism.
For underfilled GPUs with variable counts, eager execution reads the maximum
active count; capture/fake execution uses index capacity without host readback.
Consequently eager and captured executions can select different, valid split
counts. Warm the capture specialization before capture, or specify a split
count when the application needs a fixed workspace bound. Do not read back
metadata or change captured tensor storage during graph replay.

Check capture status on the input device, even when another device is current.
Scale conversion and compile keys use the same explicit unit-stride axis
(preferring the last axis); scales without a unit stride keep all strides
dynamic. This also accepts aliased scale views with multiple unit-stride axes
without making a contiguous copy.

Unsplit FP8 writes contiguous, aligned BSHD outputs directly. Other requested
output layouts use an aligned temporary and copy back. The split combine also
writes directly to aligned caller outputs. This reduces live
output memory without retaining a resource pool. The compile-key schema is
bumped for the changed layouts and masking behavior.

Use `benchmarks/bench_bsa_sage_fp8.py` for matching CuTe/Cake/auto measurements;
`--quantize` includes the existing fused quantizer and `--cold-l2` flushes L2
for the eager GPU measurement. Graph replay measurements always flush L2. Compilation
and warmup are excluded; warmed host enqueue and peak temporary allocation are
reported separately. CUPTI measures the span of the operation's kernels,
including gaps between multiple launches, rather than their summed durations.

## Grouped FP8 GEMM

`flashinfer.gemm.group_gemm_fp8_nt_groupwise_contiguous` is the standalone
CuTe-DSL API; `group_deepgemm_fp8_nt_groupwise` retains its DeepGEMM-only
signature. Both use per-row expert indices, unlike the indptr-based
`group_gemm_fp8_nt_groupwise` API.

Use `python benchmarks/bench_grouped_fp8.py --production-shapes` to compare
DeepGEMM/CuTe-DSL with preallocated outputs. `--cache-probe` separates first-call
and new-token-count compilation. CuTe-DSL reuses kernels across token counts
with the same 128-row alignment class, at most two variants per device/weight
shape. Concurrent misses share compilation; warm hits avoid the compile lock.

With `skip_check=False`, `validate_indices=True` checks routing values for
non-empty inputs and synchronizes with the CPU. Validate new routing data before
capture. The default checks metadata only; `skip_check=True` bypasses both
metadata and routing-value checks, even when `validate_indices=True`.

## SM120 specialized SSD prefill: precision and allocation

`SSDCombined(backend="specialized")` (and `backend="auto"` on SM120) serves
`chunk_size=128`, `headdim=64`, `dstate=128`, `ngroups=8`, 64 or 128 heads,
BF16 input and output, `dt_softplus=True`, no `z`, batch dimension 1. The
native module has two entries and neither takes a workspace: `run` (one
sequence, zero initial state, no final state, BF16 `dt_bias`, contiguous
operands) and `run_seq` (everything else below). The Python wrapper picks the
entry per call.

Served call forms:

- one sequence, or several packed sequences through `cu_seqlens` (int32
  offsets on the device, read at execution time, so a captured graph follows
  the offsets present at replay; an empty sequence keeps its state);
- dense per-sequence `initial_states` `[num_seqs, nheads, 64, 128]`
  (constructor `has_initial_states=True`) and `return_final_states=True`,
  which returns a new tensor of that shape; state dtype BF16 or FP32;
- BF16 or FP32 `dt_bias`;
- `x`, `dt`, `B`, `C` contiguous, or token-strided views whose trailing
  dimensions are contiguous (last-axis slices of one `[1, seqlen, width]`
  projection or activation). The kernel reads such views in place. For `x`,
  `B` and `C` the token stride and the first element must be 16-byte aligned.

Raising `NotImplementedError` with a reason: caller-owned `final_states`,
state slots and flags, `null_slot_id`, the `seq_idx` / `chunk_indices` /
`chunk_offsets` triple, `seq_chunk_cumsum`, checkpoints, batch > 1, FP16
state, `z`, `dt_softplus=False`, a non-default `dt_limit`.

Precision. The SSM state is accumulated in FP32 registers and the products
are BF16 `mma.sync` with FP32 accumulation, the precision class of the
reference chunk scan (`tests/mamba/triton_reference/ssd_combined.py`). There
is no certificate, no FP64 path and no repair pass. Three things go beyond
single BF16 operands: the state a later 64-row window reads is passed as two
BF16 planes (rounded value and rounding residual); the 128-head kernel also
carries its scores as two planes; and a head with a step above 4096 or a
chunk whose cumulative log-decay exceeds 65536 in magnitude (128 heads: also
a window whose score error bound is too large) is recomputed in FP32 inside
the same launch, in the block's shared memory. `dt = softplus(dt + dt_bias)`
is `log(exp(z) + 1)` in FP32 with `z` itself above 20, as in the reference,
in the 64-head kernel, and `log1p(exp(z))` in the 128-head kernel, whose
residual plane uses the low bits. The tests hold the backend to the
reference's error on every tested input class, not to FP64.

Allocation. A call is one kernel launch on the caller's current stream. The
kernel uses its own shared memory (about 99 KiB per block) and no device
allocation; the module keeps no pool and no per-call or per-graph state.
What a call allocates is the wrapper's, through the Torch allocator:

| Tensor | When | Bytes |
|---|---|---|
| output `[1, seqlen, nheads, 64]` BF16 | `out` not passed | `seqlen * nheads * 128` |
| final states `[num_seqs, nheads, 64, 128]` | `return_final_states=True` | `num_seqs * nheads * 16384` (BF16) or `* 32768` (FP32) |
| contiguous copy of `x`, `dt`, `B` or `C` | only for a view the kernel cannot read in place (a transposed layout, an element-strided last axis, an unaligned token stride) | the tensor's size; counted in `strided_input_copies` |

Under CUDA-graph capture these allocations happen once, at capture, and the
captured graph keeps them for its lifetime and rewrites them on every replay;
replays allocate nothing. A captured call that passes `out` and contiguous or
in-place views retains only its final-state tensor, if it asks for one. Size
a retained graph as the sum of the rows above over its captured calls.

First use. The module JIT-builds for `sm_120a` (CUDA 13.3 or newer toolkit)
and the first call of each native entry (plain, sequence/state, and
sequence/state with strided views) sets up its launch state, so that call
must not run under capture: an unwarmed entry is refused with
`capture_unwarmed`. `flashinfer.mamba.specialized_ssd_prefill_warmup(nheads,
device)` runs all three. The first successful submission binds the module to
its CUDA device; other devices are refused in that process. The 128-head
kernel is a cooperative launch of 136 blocks at one block per SM and needs
that many SMs.

## SM90 FP4 MegaMoE

For SM90 NVFP4 fused/split and MXFP4 fused MegaMoE, use
[bench_megamoe_fp4_sm90.py](../../benchmarks/bench_megamoe_fp4_sm90.py) for
timing and [test_megamoe_fp4_sm90.py](../../tests/moe/test_megamoe_fp4_sm90.py)
for correctness checks.

## SM120 MXFP4 x MXFP8 MegaMoE

For the `moe_ep` SM120 MXFP4 x MXFP8 MegaMoE backends (`--backend cutedsl` /
`cake`, or `nosync`: the `--fallback` backend with
`MoEEpLayer(..., nosync=NosyncOptions())`, on the same weights and routes), use
[bench_megamoe_mxfp4_sm120.py](../../benchmarks/bench_megamoe_mxfp4_sm120.py); the
nosync option's correctness checks are in
[test_moe_ep_sm120_w4a8_nosync_mega.py](../../tests/moe_ep/test_moe_ep_sm120_w4a8_nosync_mega.py). Its
design, transports and host-topology caveats are in
[moe_ep_sm120_nosync.md](../design_docs/moe_ep_sm120_nosync.md).

## Prims-TS decode dtypes

Keep storage (`q_dtype`, `k_dtype`, `v_dtype`) separate from MMA precision
(`qk_dtype`, `pv_dtype`). Transformed FP8/NVFP4 K/V uses Q's compute dtype;
BF16 Q/K with FP8 V uses FP8 PV without that transform. Kernel predicates,
P packing, and attention-sink scaling follow compute precision; TMA descriptors
and allocations follow storage precision.

`BatchDecodePagedTSWrapper.plan()` accepts `k_dtype`, `v_dtype`, and the common-KV
alias `kv_dtype`. `BlockSparseTSWrapper.plan()` instead accepts `k_data_type`,
`v_data_type`, and the common-KV alias `kv_data_type`. Use the names for the
specific wrapper.
