# Colonels fused MoE

This backend contains fused MoE kernels for SM90 and SM103.
All kernel headers, launch templates, and configuration enumeration live in this
repository. Compilation uses FlashInfer's NVCC JIT/cache and AOT infrastructure.

| GPU | Weights × activations | Kernel families | Activations |
| --- | --- | --- | --- |
| SM90 | BF16 × BF16 | standard, persistent, GEMV | SwiGLU, ReLU2, ClampedReLU2 |
| SM90 | E4M3 × E4M3 | standard, persistent | SwiGLU |
| SM103 | BF16 × BF16 | persistent SMEM and GMEM, GEMV | SwiGLU, ReLU2, ClampedReLU2 |

`bf16_sm100*` tactic names retain the source kernel names; this contribution
advertises their tested target, SM103. FP8 uses K128 activation scales and
128×128 weight scales (`QuantFormat.DeepSeekFp8`). All kernels produce finalized
BF16 output. Their atomic accumulation permits small differences across runs.

## Unified API

```python
import torch
from flashinfer.autotuner import autotune
from flashinfer.fused_moe import (
    BackendOptions, ColonelsBf16Config, ExpertConfig, MoEActivationPack,
    MoEConfig, MoELayer, MoEWeightPack, QuantConfig, RoutingConfig, SwiGLU,
)

# x: BF16 [M, H]; ids: int32 [M, K]; scores: FP32 [M, K], all CUDA.
# Canonical w1: [E_local + S, 2*I, H], ordered [up, gate].
# Canonical w2: [E_local + S, H, I].
backend = ColonelsBf16Config()
activation = SwiGLU()
config = MoEConfig(
    routing=RoutingConfig(num_experts=E, top_k=K),
    quant=QuantConfig(),
    experts=ExpertConfig(intermediate_size=I, local_num_experts=E_local,
                         local_expert_offset=offset, num_fused_shared_experts=S),
    activation=activation,
    backend=BackendOptions(candidates=(backend,)),
)
weights = MoEWeightPack()
weights.prepare_for("colonels_bf16", backend.prepare_weights(
    w1, w2, num_local_experts=E_local + S, hidden_size=H,
    intermediate_size=I, activation=activation,
))
layer = MoELayer(config)
act = MoEActivationPack(x, None, ids, scores)
with autotune(True):
    output = layer(act, weights)
```

Preparation converts canonical `[up, gate]` weights into the kernels' interleaved
`[gate, up]` layout. Ungated activations use `w1: [E_local + S, I, H]`.

For FP8, use `ColonelsFp8BlockConfig`, the `colonels_fp8_block` weight-view key,
and `QuantConfig(QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8)`.
`prepare_weights` accepts BF16 sources or prequantized E4M3 weights with canonical
FP32 `w1_scale` and `w2_scale`. `prepare_activations(x)` returns an E4M3 payload
and canonical FP32 scales shaped `[H/128, M]`.

## Routing and expert parallelism

Both `PackedPrecomputed` and `UnpackedPrecomputed` packs supply logical int32
expert IDs and final weights (FP32, or BF16 for UnpackedPrecomputed).
FlashInfer's CUDA `moe_sort` groups and pads routes
by expert; GEMV consumes the IDs directly. IDs must be distinct within each
token's selected experts. Negative, out-of-range, and nonlocal IDs contribute
zero. The output is this rank's local contribution; communication is caller-owned.

For noncontiguous expert placement, pass an int32 `expert_map` to
`prepare_weights`: one entry per global routed expert, containing its local
weight row or `-1`. Set `local_expert_offset=0`. Preparation validates and retains
the map in the weight view; different packs can use different maps on one layer.

Shared experts occupy the last `S` weight rows. A pack may include the shared
slots (global IDs `E` through `E+S-1`), as in the existing precomputed API, or
supply just the routed slots; the latter appends unit-weight shared routes.
Precomputed weights are final, including any routed scaling; the runner consumes
them exactly as supplied. The direct launch API also exposes `scaling_factor`.
Use Colonels-only candidates for precomputed shared experts;
other backends retain their existing DeepSeekV3 shared-expert contract.
The sorter supports at most 32 combined routes per token and 2048 local plus
shared experts. Colonels always returns finalized output.

BF16 layers on SM90 and SM103 and block-scaled FP8 layers on SM90 accept
`FromLogits` when all experts are local. Supply contiguous BF16 or FP32
logits of shape `[tokens, num_experts]`.
`Renormalize` and `RenormalizeNaive` compute softmax over the selected experts.
`MiniMax2` and single-group `DeepSeekV3` require a contiguous BF16 or FP32
`routing_bias` vector of length `num_experts` and support up to 1,024 experts.
Omit both group counts or set both to one.
The router selects experts using `sigmoid(logits) + routing_bias`,
then normalizes the selected unbiased sigmoid scores and applies
`routed_scaling_factor`. Leave the factor at one when scaling the output.
TRT-LLM produces BF16 weights and the padded permutation together. GEMV
reads selected IDs directly. Use precomputed routes for multiple groups,
expert maps or fused shared experts.

By default, `FromLogits` uses programmatic dependent launch (PDL) for batches
of up to 256 tokens so routing can start while the gate projection finishes.
Set `ExecutionConfig.enable_pdl` to override this routing choice.
When the router signals early, the GEMV up projection can initialize its
barriers while routing runs. It waits for the selected IDs before signaling
the down projection, which prefetches weights while the up projection
computes activations.

For precomputed routes on Hopper and Blackwell, `ExecutionConfig.enable_pdl`
controls both sorting and the GEMM launch. It defaults to enabled.
During CUDA graph capture, Hopper GEMMs with PDL enabled and Blackwell
persistent GEMMs can schedule a memset on an auxiliary stream alongside routing.
Warmup prepares one stream and two events per host thread and device.
All layers and batch sizes on that thread and device reuse them.
The stream waits for prior users of the output, then rejoins the caller
before GEMM. Eager calls, direct launches, captures on a thread without
warmup, and cases where the output overlaps a routing input clear on
the caller's stream.
GEMV and GEMM kernels also signal that a following
PDL-aware kernel, such as a shared expert's first GEMM, can start its
prologue. The consumer still waits for the routed output before reading it.

## Tuning, graphs, and direct launches

`ColonelsBf16Config(tactics=...)` and `ColonelsFp8BlockConfig(tactics=...)` accept
immutable `ColonelsTactic` values. An empty tuple searches the complete catalogue.
`get_colonels_tactics(arch, fp8=False, activation=SwiGLU())` exposes the
catalogue for that activation, including tile sizes, stages, clusters, reduction
stores, preferred cluster fallback, weight eviction, and GMEM epilogue warps.
On SM103 the persistent SMEM and GMEM kernels support 8-token tiles and
select the producer warp count from the tile geometry.
Regenerate saved tactics after upgrading from the older catalogue.

On SM103 BF16, the autotuner considers two-CTA SMEM tactics (PAIR) at every
batch size for both logits and precomputed routes. They require a per-rank
intermediate size of at least 512 divisible by 128. The table lists pipeline
stages for each activation family. Non-gated BM128/BN256 exceeds shared memory.

| Block M | SwiGLU BN128 | SwiGLU BN256 | Non-gated BN128 | Non-gated BN256 | Output reduction |
| ---: | ---: | ---: | ---: | ---: | --- |
| 8 | 6 | 6 | 6 | 6 | Bulk |
| 64 | 4 | 4 | 4 | 2 | Direct |
| 128 | 3 | 2 | 2 | — | Direct |

On each launch or graph replay, PAIR reads the padded row count. If two
CTAs per tile fit in one wave, they split the first projection, exchange
the activated halves in cluster shared memory and compute alternating output
columns in groups of 256. Otherwise each CTA handles a full tile. Both paths
use a static grid and the same split-K count, with no extra global workspace.

GEMV uses separate up/activation and down/reduction kernels. Their weight tiles
are `[block_n, up_block_k]` and `[block_k, down_block_n]`. Each projection uses
four consumer warps and two pipeline stages. Tuning pairs the tiles at runtime
and tries both weight eviction policies. Geometry and resource checks filter
candidates before timing. Automatic tuning considers GEMV up to 16 tokens.
Explicit GEMV tactics support larger batches. Each pair of up and down launches
processes as many whole tokens as fit within the CUDA grid's 65,535-route limit.

Warm each token count and tactic before graph capture. The runner retains routing
buffers by token capacity and hidden size. GMEM and GEMV scratch lives for
one invocation, so PyTorch can reuse the storage across sequential
layers on a stream. During capture, the graph pool manages that storage. Order
calls and graph replays that share a layer across streams, or use separate layers
for concurrent execution. Keep the layer and its captured tensors alive through
replay. Activation and routing values can change between replays. Each unified-API
call clears the output because the kernels accumulate atomically.

For caller-controlled scheduling, import `Workspace` and `launch` from
`flashinfer.fused_moe.backends.colonels.runtime`. `Workspace.sort` returns the
aligned `(sorted_token_ids, expert_ids, padded_count)` consumed by `launch`.
All tile sizes share the same routing buffers. Finish consuming these views
before the next `sort` or `route` on the same workspace.
For GEMV the first entry is the original `[M, K]` IDs. The direct interface takes
prepared weights, optional FP8 scales (input scales here are `[M, H/128]`),
caller-owned output, scratch, and `experts_done`.
`zero_output=False` leaves initialization/accumulation to the caller. A false
return means the tactic cannot launch for that geometry or available resources.

GMEM scratch requires `num_sm_ids * min(block_m, 128) * I` BF16 elements, where
`num_sm_ids` covers the device's SM identifier range.
GEMV uses `M * K * I` BF16 elements for intermediate activations and allocates
them if the caller omits scratch. The up projection clears the output before
the down projection accumulates, including when all routes are invalid.
The direct launch skips clearing when `zero_output=False`.
Hopper persistent kernels support int32 completion storage of at least
`M*K*max(1, w1_rows/(block_n*warp_n)) + 1` elements. The caller initializes these
flags and coordinates the overlapping consumer. Other kernels reject them.

Run `pytest tests/moe/test_unified_moe_colonels.py` on SM90 and SM103. The suite
covers independent numerical references, activation/layout preparation, kernel
families and options, invalid/local/shared routes, graph replay, tuning, and
buffer contracts. Use `benchmarks/flashinfer_benchmark.py --routine unified_moe
--backends colonels cutlass cudnn --quant-variant bf16` to compare backends on
the same inputs; see `benchmarks/README.md` for a complete command. Colonels
also supports `--quant-variant deepseek_fp8` on SM90. The unified benchmark
times runner execution, including sorting and output initialization, after
`pack_inputs`. `benchmarks/bench_colonels_moe.py` measures the entire layer.
