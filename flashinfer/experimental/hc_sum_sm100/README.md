# SM100/SM103 HC with carried square sums

Experimental, inference-only low-rank HyperConnection. The public opt-in is
`flashinfer.hyperconnection.prepare_hc_sum_weights` or
`bind_hc_sum_weights`. The separate `prepare_hc_sum_w8a16_weights` entry
provides the FP8 weight-only path described below. No SGLang installation or model
object is required.
This implementation does not change DeepSeek mHC or the SM12x backend.

Wheels built from this revision retain the HC CUDA JIT sources even with
`FLASHINFER_WHEEL_EXCLUDE_EXPERIMENTAL_SOURCES=1`. HC remains JIT-only and
requires CUDA build tools; a source checkout is also supported.
Requirements include PyTorch's CUDA
`bmm(out_dtype=torch.float32)` API (available in PyTorch 2.8), Triton with Gluon,
and CuTe-DSL >=4.8. The validated environment is PyTorch2.14.1, Triton3.8.0,
CuTe-DSL4.8.0 and CUDA13.3 on GB300. MIG/green-context partitions and SM100
hardware have not been validated; the BF16/FP16-weight small path needs non-portable16-CTA
cluster launch support.

## BF16/FP16 weight contract

- Four branches, CUDA BF16/FP16, SM100 or SM103.
- `H` is a positive multiple of 512, at most 16384. `L` is a positive multiple
  of 64 with `L + 4 <= round_up(L, 128)` (for example 64, 192, 320).
- Residual: contiguous `[T, 4*H]`; core input/output: `[T,H]`; final injection
  alpha and square sums: FP32 `[T,4]`.
- Value buffers and native weights have 32-byte-aligned base addresses. The
  small-T mix also needs 32-byte-aligned current sums; large-T mix accepts 16.
  The tensor-only `hc_apply_sum` accepts 16-byte-aligned alpha/sums for row
  partitions, and does not require retaining the whole mix workspace. An odd-row
  slice is not automatically a supported small-T mix input.
- Bootstrap sums observe stored residuals. Apply sums observe the FP32 update
  **before** the residual BF16/FP16 store. They are not the exact sum of squares
  of the stored residual. Consumers reconstruct inverse RMS using their epsilon.
- Alpha is already `2 * sigmoid(...)`. Apply must not sigmoid it again.
- Both paths share a single folded Down+Inject storage `[4,Npad,H]`, where
  `Npad=round_up(L+4,8)`. RMS weights are interleaved `[H,4]`. Up keeps its
  ordinary weight plus a derived interleaved/padded layout for the small path.
- This is a new state/numerical contract, not a drop-in replacement for an API
  returning a full normalized residual. Small/large GEMMs can differ in rounding.
  Folding RMS gamma into BF16/FP16 weights also changes rounding relative to
  the unfused checkpoint program. The staged reference models this explicitly;
  an arbitrary weight distribution has no universal unfused-reference tolerance.
  Model-level accuracy must be validated by the integrating framework.

## Use

```python
from flashinfer.hyperconnection import prepare_hc_sum_weights

# Checkpoint-layout weights; gamma = 1 + norm_weight.
plan = prepare_hc_sum_weights(
    down_cpu, up_cpu, inject_cpu, norm_cpu, rms_eps=1e-6, device=residual.device
)
workspace = plan.allocate_workspace(residual.shape[0], deterministic=False)
sums = plan.bootstrap(residual)
mixed, alpha = plan.mix(residual, sums, workspace)
block_output = core(mixed)  # attention, MLP, etc., owned by the caller
next_residual, next_sums = plan.apply(block_output, residual, workspace)
```

Use `bind_hc_sum_weights` after a native checkpoint load to avoid another fold
or another permanent Down+Inject copy. Its padding must already be zero; it
does not inspect tensor contents or synchronize the GPU to verify this.
Raw checkpoint Down/Inject/RMS tensors passed to preparation are not retained.
An Up tensor already on the target GPU shares storage with the caller and must
stay valid and unchanged while the plan is used; CPU Up is uploaded once.
The caller owns releasing obsolete raw
weights and its own checkpoint/parameter naming.
CPU preparation folds and packs before uploading, so it never creates raw
Down/Inject tensors on the GPU. It also accepts Up already on the target GPU.
For a streaming native loader, bind the final canonical storage. The CUDA-input
convenience route is for callers that already own those inputs; the single-storage
production path should use CPU preparation or native binding.

## Workspace and Graph lifetime

Prepare weights and allocate one workspace per live invocation outside capture.
Warm each shape/dtype/mode once before capturing. To capture bootstrap, pass a
preallocated `out_sum`. Mix and Apply use supplied storage without tensor
allocation. The small-path Down scratch padding is initialized once and retained.
In this FlashInfer revision, a source-built NVCC module checks freshness through
Ninja on its first load in a process. Setting `FLASHINFER_DISABLE_JIT=1` before
that load rejects it even if its artifact exists; prepare/warm before freezing
JIT. Full-graph `torch.compile` and autograd are not supported by this version;
the tested execution modes are eager and explicit CUDA Graph replay.

Mix consumes CURRENT sums and clears NEXT sums in its fused Up/Mix kernel.
Every atomic Apply needs its corresponding preceding Mix, including every
Graph replay. Never alias CURRENT with NEXT. Deterministic Apply overwrites ten
partials per branch and reduces them in a fixed order; its workspace is explicit.
Large-T deterministic Down uses a fixed-order BMM. The existing core batch-invariant
GEMM currently accepts 2-D BF16 operands and BF16 output; HC needs a strided
3-D BF16/FP16 BMM with FP32 output. The preserved local BMM supplies that
contract without extra input copies or changes to stable core APIs. The supported determinism
claim is repeatability at fixed T, not bitwise invariance across batch sizes.

Two concurrent calls need disjoint workspaces. Live output tensors cannot be
overwritten by another invocation. Alternate workspaces for a recurrent chain,
or copy the required state at a deliberate framework boundary. Device/dtype or
weight changes, including in-place content updates, require rebinding and graph
recapture before reusing the operator. The small-T Up layout is derived at
preparation; changing the original tensor does not refresh that layout. There is no hidden
global output-buffer cache or framework weight-update hook.

## Preserved execution policy

For `T <= 24`, Down+Inject uses cluster split-K16 and emits lowrank SiLU plus
final FP32 alpha. Up fuses gate, normalized residual Mix and next-sum reset.
For `T > 24`, a branch BMM produces FP32 partials without copying the residual,
then a Gluon kernel merges/normalizes them. Up uses ordinary GEMM, followed by
fused Mix/reset. Both use the same two-CTA-per-token/branch, 160-thread Apply.
Deterministic mode adds a fixed-order statistics reduction.

Correctness, Graph and matched NCU results must accompany any performance claim;
this description of retained optimizations is not a claim that all shapes are
faster. The standalone example is `examples/hc_sum_sm100.py`; tests are in
`tests/experimental/test_hc_sum_sm100.py`.

## FP8 weight-only path

`flashinfer.hyperconnection.prepare_hc_sum_w8a16_weights` is an explicit
experimental opt-in for FP8 E4M3FN weights and BF16 activations on SM100/SM103.
It returns the same plan operations and works with `HCSumRuntime`. Warm each
shape and execution mode eagerly before CUDA Graph capture, including large-T
shapes that select a new GEMM tile or Split-K tactic.

CPU preparation folds RMS gamma into BF16 Down/Inject, then quantizes each
branch/output channel with FP32 scale `amax(abs(weight))/448` and FP8
round-to-nearest-even. Zero channels use scale one. Up scales are per output
channel; RMS weights and activations remain BF16. GPU payloads use UINT8
storage containing native E4M3FN bits in natural order: `[4,Npad,H]` for
Down/Inject and `[4,H,L]` for Up. Padding is positive zero. Small and large
paths consume the same weights, without a small-token interleave or a full
BF16 projection copy.

For small T, native CUDA kernels feed BF16 `mma.sync` from registers, use
last-use weight loads, and accumulate in FP32. Down/Inject and Up/Mix/reset
remain fused. The small path covers T <= 24 and, when L is 64, 192, 320 or 448,
extends to a per-H cap: T <= 80 for H <= 2560, 64 for H <= 4096 and 48 for
H <= 6144 (`down_nt::small_rows_cap`, `HCSumW8A16Plan._small_rows`). The cap is
the Down kernel's budget: every token tile's accumulators sit next to the
lane's register copy of the weights. T above this cap, or above 24 when L is
outside {64, 192, 320, 448}, uses the large-T path. For H <= 11264, Down
(`csrc/weight_only_down_nt.cuh`) splits K
over non-portable 16-CTA clusters and reduces partial dots through DSMEM. It
keeps every token tile in one CTA, so the grid and the weight reads do not grow
with T. Each CTA stages its activation slice and current sums with one
L1-allocating `cp.async` group. The two K-half partials of a column group are
added in the CTA before sending. Each lane keeps the raw weights of its K range
(H / 64 registers) in registers; larger H would spill, so it, or a device that
cannot schedule such a cluster, uses the register-ring Down kernel; outputs
agree up to FP32 summation order. Up is a small-K GEMM whose activation tile every CTA reads, so for L <= 448
(`csrc/weight_only_up.cuh`) each CTA stages it once with L1-allocating
`cp.async` into bank-skewed shared rows. For T > 8 the residual rows and
current sums join the same copy group, so the post-wait path has one round
trip. Weights stay in registers, and RMS weights are not consumed before the
dependency wait. Its output is bit-identical to the register kernel, which
still serves larger L. Beyond the small-T cap, the large-T path reuses the existing CuTe mixed-input pipeline,
with FP8-to-BF16 conversion and per-output FP32 scaling. Weight-only GEMMs can
be slower than BF16 at larger token counts; this path is an explicit opt-in,
not a universal speedup. The small and large paths retain different rounding
boundaries, so crossing the cap does not promise bitwise continuity. The narrow Up route
for T <= 64 and L <= 512 consumes the identical FP8 bytes. Existing large-T
Post/Mix/Apply behavior and the dimension-based Split-K policy are retained.

Quantized arithmetic is checked
against the FP8 reference separately from quantization error against BF16.
Model quality still needs independent validation. No online weight updates,
serving-framework checkpoint integration, or automatic BF16 replacement is
provided. See `examples/hc_sum_w8a16.py` and
`tests/experimental/test_hc_sum_w8a16.py`.

Both small-token backends allow programmatic dependent launch. Immutable
weights may prefetch early; activation/statistic reads and all output writes
follow the dependency wait. The default FP8 Down uses non-portable 16-CTA
clusters when the device can schedule one (checked in the current context) and
otherwise falls back to register-ring launches of at most 24 rows each. The supported H/L geometry remains checked
during preparation.

The NCU harness reports pure-kernel durations, excluding initialization;
`bench_hc_sum_w8a16_rotation.py` uses 64 independent weight sets. Independent
Mix/Apply timings and storage compression do not establish end-to-end throughput.

## Scope and upstream admission

Owner, tracking issue and graduation target remain to be assigned.
Before graduation: intended-hardware correctness/Graph coverage, matched NCU
comparison, API/trace and packaging review, and a maintainer-approved stable
contract. Backend code is JIT-only and is not registered in AOT.
Source attributions and licenses are recorded in [SOURCES.md](SOURCES.md).

### Allocator-backed invocation runtime

`HCSumRuntime(plan, deterministic=False)` is an optional framework-neutral
execution adapter. Construct it before CUDA Graph capture. It retains only the
initialized small-T Down scratch; each `mix(residual, prepared=None)` allocates
invocation outputs from the current PyTorch allocator (including a graph memory
pool during capture) and returns `(mixed, context)`. Compute the core output,
then call `context.apply(core)` to obtain an `HCSumState(residual, sum_sq)`.
Keep the runtime and its bound weights alive as long as any captured graph
references them: graphs do not retain the runtime's preallocated scratch.
Pass that state to the next compatible runtime's `mix` to preserve the FP32
pre-storage-cast statistics. These calls use the same kernels and dispatch as
an explicitly allocated `HCSumPlan` workspace.
Missing or non-matching prepared state makes `mix` bootstrap from the stored
residual. This intentionally differs from Apply, which rejects a mismatched
residual after alpha has already been computed for particular rows.

A runtime is one ordered execution lane: do not use it concurrently on multiple
streams or overlapping graph replays. Independent lanes need separate runtimes
or explicit workspaces. Invocation outputs remain distinct even when multiple
outputs escape the layer stack; there is no per-token-count output cache.

`context.slice_rows(size, rank)` partitions all Apply inputs and destinations
with `torch.tensor_split` semantics (the first `T % size` ranks get one extra
row) and keeps their workspace alive. Independently partitioned core outputs
should pass the corresponding residual to `apply` for identity validation.
Odd-row partitions of sum tensors are realigned
only if the next small-T mix needs it. `with_residual` rejects a mismatched tensor.
Pointer/shape checks cannot detect in-place communication: the framework must
invalidate prepared state whenever communication, row reordering, or another
operation changes residual contents. This adapter deliberately makes no tensor
parallel, expert parallel, or model-specific communication decisions.

For native model parameters, `hc_sum_weight_shapes(H, L)` reports the storage
shapes and `pack_hc_sum_weights_into` folds CPU checkpoint weights directly into
caller-owned Down+Inject/Norm storage. There is no temporary native or raw GPU
Down/Inject allocation. Up retains its checkpoint layout. Bind only after all
weights have loaded; native checkpoint/IPC weights must not be folded again.
`hc_sum_support_reason` is an allocation-free construction-time eligibility
query. Unsupported devices/configurations can be dispatched by the caller before
creating native parameters; selected-runtime contract violations raise.
