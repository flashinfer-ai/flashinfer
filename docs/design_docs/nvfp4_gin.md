# NCCL GIN for standard Blackwell NVFP4 MegaMoE

## Purpose and interface

This integration connects FlashInfer's default, sources-backed SM100 NVFP4
MegaMoE backend to the provider's existing NCCL GIN transport. The caller keeps
using `MoEEpLayer`; no separate dispatch/combine API is required.

Two keyword-only fields are added to
`Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig`:

| Field | Default | Meaning |
| --- | --- | --- |
| `internode` | `False` | Opt into the NCCL GIN transport. |
| `ranks_per_node` | `None` | Number of ranks in each NVLink domain; set to `2` for the initial supported configuration. |

Use the default `kernel_name="sm100_nvfp4_nvfp4_bf16_cutedsl"` selector.
The retained `_legacy` selector does not accept GIN. With `internode=False`,
backend requirements, workspace allocation, tuning and launches follow the
existing FlashInfer path. The opt-in does not change other quantization kinds
or architectures.

```python
config = Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
    intermediate_size=1536,
    top_k=4,
    internode=True,
    ranks_per_node=2,
)
```

See `examples/nvfp4_gin.py` for layer construction and the two-node launcher.
Bind each process to its CUDA device and initialize the default process group
with `backend="cpu:gloo,cuda:nccl"` before constructing the layer. Select the
same backend and transport opt-in on every rank. The validation stack uses
CuTe DSL 4.8.0, nccl4py 0.6.0, NCCL 2.32.3 and llvmlite 0.46.0. All four
ranks must enter layer initialization, forward/staging and destruction in the
same order. GIN borrows this process group and owns a separate NCCL communicator.

## Initial coverage

The adapter deliberately admits one configuration before adding tuning or
broader model support:

| Property | Supported configuration |
| --- | --- |
| Architecture | SM100/SM103 admission; GB200 hardware qualification below. SM103 has not been hardware-qualified. |
| Topology | Two independent NVLink domains, two ranks per domain (N2R2). |
| Model | 48 global experts, hidden size 7168, intermediate size 1536, top-k 4. |
| Capacity | 32 live tokens per rank; each rank may independently use 0–32. |
| Input | BF16 with FI input quantization, or packed NVFP4 with FP8 block scales. |
| Weights | Existing standard-backend preprocessing and transformed-weight layout. |
| Math | Standard SwiGLU, routing weights applied before FC2, BF16 combine and output. |
| Execution | Eager; caller-owned CUDA Graph after collective warmup. |

The intermediate dimension is the post-activation FC2 input width. FC1 has
3072 output channels. Padding to the provider's token block is an internal
workspace detail and does not increase the public 32-token capacity.

The GIN path rejects GenPhase, tuning overrides, explicit compile token buckets,
EPLB routing, batch-invariant mode, per-token/per-expert scale overrides,
alternate activations and custom/persistent/in-kernel finalization. Masked
route IDs use `-1`. Route IDs must otherwise name a global expert. During
capture, callers remain responsible for valid device-side route values because
validation cannot read CUDA tensors back to the host.

## Resource and launch design

`Nvfp4GinBackendMixin` supplies the GIN-only framework contract and delegates
the disabled case to `StandardNvfp4Backend`'s existing implementation.
`Sm100Nvfp4GinWorkspace` derives its kernel descriptor, local workspace sizes
and staging formats from the standard sources adapter.

The fixed plan uses `token_back_mode="epi_warps"`: native relay rows are
scattered by the FC2 epilogue into the rail peer's landing buffer. Ordinary
return-warp plans do not populate that buffer. A GIN-only `GinTopkReduce`
adaptation skips `-1` routes before reading combine/landing memory or marking
a remote node as reduced. This prevents stale contributions after workspace
reuse and leaves the normal sources reducer unchanged.

The provider's shared workspace is placed at offset zero in one registered
CUDA allocation. Packed activations, activation scales and routing scores
follow at aligned offsets in that same allocation. NCCL LSA peer deltas then
map every peer-visible pointer consistently. The arena size and signal count
come from the native kernel and router; legacy transport offsets are not used.
Weights, local scratch, route indices, epilogue vectors and final outputs use
ordinary rank-local allocations.

The workspace owns the arena, communicator, registered window and device
communicator. It passes the provider's existing `gin_dev_comm`, `gin_window`
and zero shared-window offset arguments at launch. FI does not initialize an
NVSHMEM heap for this opt-in. Separate layers retain separate sessions and
cannot silently exchange live communication state. Workspaces are excluded
from the normal shared pool and live-token retuning.

Initialization follows collective boundaries: validate local metadata and
allocate local buffers; agree; create the communicator and registered arena;
agree on session construction; build arena views; agree again. While the CPU
control communicator remains functional, a local failure is reported on every
rank before peers advance to the next communication phase.
Draining CUDA work and releasing each resource are separate agreed phases.
A local failure stops every rank before the next destructor, including NCCL's
intra-node collective communicator destruction. Cleanup failures become fatal
on every rank, with remaining resources retained until process exit. Failed
communication/control collectives require terminating the distributed job;
Python exception recovery cannot repair a damaged communicator.

Before tracing, the opt-in reuses FI's existing `use_inline_nccl_device_bitcode()`
helper (currently under the SM90 shim). `gin_bitcode.py` adds the Blackwell
refinement: the shared rewrite turns indirect Coop calls into direct dispatch,
but their address comparisons can still keep device functions alive. The GIN
adapter replaces those identities with unique private data addresses on both
sides of each comparison, preserving direct call targets and the NCCL entry
ABI. This lets the linker discard the remaining address-taken functions.

The change applies to a cached copy and redirects nccl4py extern stubs in the
process; installed NCCL and provider files are unchanged. NCCL device assertions
trap without the original message, as in FI's shared helper. The existing
`FLASHINFER_MOE_EP_NCCL_INLINE_BITCODE=0` selects stock bitcode for diagnostics.
The opt-in does not import these helpers when disabled. Qualification checks
actual GIN cubin instructions: call-free PTX alone does not establish that
ptxas retained register repartition. The checked GIN cubins contain six
`USETMAXREG` instructions and no residual Coop device-function definitions.

Eager forward validates metadata collectively before staging. GPU route-value
checks run outside capture. A prepared launch retains its weight bindings and
compiled callable, and updates the stream argument for each invocation.
The GIN compute boundary also agrees on staged token count, destination metadata
and transformed-weight validity, including `compute_staged()` calls. Caller
output storage may exceed the live input or workspace capacity: only its live
rows are passed to the native wrapper, its tail is preserved, and the returned
tensor remains the caller's original output.

## CUDA Graph contract

CUDA Graph is owned by the application. Warm up the layer on all ranks outside
capture, then capture `forward()`, or `stage_inputs()` followed by
`compute_staged()`, together with any surrounding CUDA work. Initialization,
registration, compilation and destruction stay outside capture. The application
must keep the workspace and transformed-weight storage alive until all graph
replays complete; serialize graphs that share a workspace.

During capture, CPU/Gloo control checks coordinate capture state and metadata
errors without issuing control operations on the captured CUDA stream. All
ranks must agree on entering capture. Replaying the graph executes recorded
GPU work without re-entering Python checks. All ranks must replay graphs in
the same communication order. Update captured input buffers in place; replacing
Python tensors does not change graph bindings. Tensor extents remain fixed
within each graph; represent unused route slots with `-1`.

## Code map

| Area | Change |
| --- | --- |
| Public NVFP4 config | Add the transport opt-in and domain size. |
| `standard_cutedsl.py`, `nvfp4_gin.py` | Select GIN resources and collective validation for the default selector. |
| `sources/block_scaled.py` | Add GIN descriptor fields only when enabled. |
| `sources/gin.py` | Own registration/session lifetime and CPU control-plane agreement. |
| `sources/gin_bitcode.py` | Finish NCCL inlining for Blackwell register repartition, only under the GIN opt-in. |
| `sources/gin_workspace.py` | Bind the native arena, device communicator, compilation and graph-ready launches. |
| `sources/gin_reduce.py` | Preserve dropped-route semantics when reusing GIN combine buffers. |
| Core kernel/layer | Run opt-in collective admission before rank-local preparation checks. |
| Tests and example | Exercise the default selector through the public FI API. |

The generated provider snapshot and its export manifest are unchanged.

## Validation and performance

Thirty-seven CPU host-contract tests pass, including control-plane errors and
resource cleanup with fault injection. Cleanup tests model intra-node collective
communicator destruction and verify that earlier local failures stop all peers.
All 45 N2R2 GB200 GPU cases pass with
the final bitcode refinement: Torch numerical reference, remote routing,
changing inputs, partial/empty ranks, masked-route reuse, session isolation,
rank-local errors, staged-output error recovery, oversized-output tail preservation,
and CUDA Graph replay with poisoned buffers. The disabled
path passes eager/Graph execution and GIN import-isolation checks. Both saved
GIN cubins contain six `USETMAXREG` instructions and no Coop function definitions.
SM103 remains unmeasured.

The following measurements use two GB200 nodes, two ranks per node, the model
and capacity listed above, and identical packed input/weight fixtures. The
baseline is the original cutedsl-megamoe `pre_unification/moe_nvfp4_swapab`
implementation at `f863d754`, measured on the same nodes; it does not use the donor
repository's newer sources-based implementation. Both use the same NCCL bitcode refinement and pass comparison
against the saved numerical reference.

The primary comparison alternates the implementation order within each pair
(FI/donor, then donor/FI), with both independent sessions resident. Each cell
reports median / standard deviation in microseconds over 60 pairs, aggregating
the slowest rank within each sample. Two separate GB200 node pairs were tested.
A 512 MiB L2 eviction occurs before every individual measurement, outside the
timed region. Compilation, initialization, input preparation, staging and
control-plane checks are excluded. Both outputs are checked against the saved
reference after eager and graph execution.

CUDA events bracket the prepared launch or graph replay. Eager windows include
GPU idle time caused by host submission; these are not sums of kernel times.
Both eager callbacks use the normal CuTe compiled-call interface; neither
pre-packs C ABI arguments or substitutes graph replay for eager execution.

| Node pair | Routes | Execution | Legacy donor (µs) | Sources GIN (µs) |
| --- | --- | --- | ---: | ---: |
| A | Balanced | Prepared eager | 381.42 / 20.05 | 375.42 / 20.03 |
| A | Balanced | Prepared graph | 356.58 / 26.36 | 333.76 / 28.75 |
| A | Remote only | Prepared eager | 318.66 / 21.28 | 308.93 / 22.46 |
| A | Remote only | Prepared graph | 259.98 / 13.52 | 235.31 / 16.50 |
| B | Balanced | Prepared eager | 374.45 / 27.26 | 365.70 / 30.10 |
| B | Balanced | Prepared graph | 329.76 / 22.86 | 302.75 / 24.54 |
| B | Remote only | Prepared eager | 305.30 / 29.41 | 297.70 / 28.81 |
| B | Remote only | Prepared graph | 236.80 / 42.15 | 201.02 / 36.76 |

Balanced eager median per-pair FI/donor ratios are 1.002 and 0.975. Their
within-run bootstrap 95% intervals are [0.989, 1.026] and [0.944, 1.011]. The
measurements do not reproduce a stable eager regression in this tested matrix;
they do not establish parity for every model, route pattern or deployment.
Graph paired ratios range from 0.878 to 0.956 across the four comparisons.

An earlier sequential run measured balanced eager at 397.50 µs versus
352.88 µs (+12.6%); another sequential run reversed the ordering (321.49 versus
342.62 µs). Those observations motivated counterbalanced pairing. They are
retained in the investigation rather than treated as a fixed kernel penalty.
Simultaneously resident sessions are a condition of the paired experiment;
the measurements alone do not identify the cause of all sequential variation.
No tiling or router-packing change was selected from inconclusive screens.

The prepared comparisons above predate the compute-admission fix. The provider
kernels, fixed plan and benchmark's direct compiled-call boundary are unchanged;
they exclude that CPU agreement. Public forward includes validation, the added
compute agreement, quantization and staging. In the latest post-fix GB200 run,
its eager medians are 1913.18 µs (balanced) and 1906.45 µs (remote), and public
graph medians are 339.89 µs and 244.02 µs respectively. These use 30 samples
and the same eviction/rank aggregation protocol, on another node pair. They
are not paired comparisons to the donor and do not establish the size of the
host-check overhead relative to the earlier run. Graph replay does not execute
Python/control-plane agreement.

Use `benchmarks/moe_ep/bench_nvfp4_gin.py --help` for FI reproduction options.
It retains per-rank CUDA-event and completed-wall samples and supports fixture
export for donor comparisons. Legacy-port results and timings from incomplete
inlining candidates are excluded from the qualification above.
