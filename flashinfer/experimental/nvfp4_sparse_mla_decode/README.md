# NVFP4 sparse MLA decode (SM100/SM103, experimental)

Owner: @stu-cao · Tracking issue: [#5716](https://github.com/flashinfer-ai/flashinfer/issues/5716) · Status: experimental, JIT-only

Decode attention for DSA-style sparse MLA (DeepSeek-V3.2, GLM-5) over an NVFP4 KV cache, reading vLLM's
`nvfp4_ds_mla` rows as stored. Each query token attends to the rows its sparse indexer selected:

```
out[t, h] = bmm2_scale * sum_k softmax_k(bmm1_scale * query[t, h] . K[i_tk]) * V[i_tk]
```

`K` is a row's 576-dim latent (512 NoPE + 64 RoPE), dequantized exactly in shared memory, and `V` its first 512 dims.

## Why

FlashInfer has no SM100 sparse MLA decode that reads an NVFP4 cache. An engine that stores `nvfp4_ds_mla` rows
reaches sparse MLA on SM100 in one of two ways:

- FlashMLA's NVFP4 sparse decode, which pads the 16 heads per rank to 64.
- A gather that restages the selected rows as FP8 for TRTLLM-gen. On GB200 at 15 tokens per step the gather costs
  5.3 us per layer on top of TRTLLM-gen's 12.4 us, plus its traffic through global memory, and re-rounding every
  dequantized value to e4m3 costs 3.0-4.7 % relative error.

This kernel reads the 352-byte rows directly, 39 % fewer bytes per key than FP8's 576 (an NVFP4 cache holds 1.6x the
tokens), and stays within 0.3 % of an exact FP32 result. It is faster than FP8 TRTLLM-gen only in a band of batch sizes
(see Measurements): the reason to store NVFP4 is capacity, and this kernel keeps decode from paying for the staging
gather.

## Usage

Calling the API is the opt-in; it warns once with `ExperimentalWarning`.

```python
import math

import torch

import flashinfer

rows = 64 * 1024
kv_cache = torch.randint(0, 256, (rows, 352), dtype=torch.uint8, device="cuda")  # nvfp4_ds_mla rows, written by the engine
kv_cache[:, 256:] = torch.rand(rows, 96, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)  # RoPE values and scales
query = torch.randn(4, 16, 576, device="cuda").to(torch.float8_e4m3fn)
indices = torch.randint(0, rows, (4, 2048), dtype=torch.int32, device="cuda")
indices[:, 1500:] = -1  # empty slots
out = flashinfer.mla.nvfp4_sparse_mla_decode(query, kv_cache, indices, bmm1_scale=1 / math.sqrt(576))
print(out.shape, out.dtype)  # torch.Size([4, 16, 512]) torch.bfloat16
```

`bmm1_scale` is the softmax scale times the query's dequantization scale. `indices` holds flat row ids
(`block_id * block_size + offset`), so a `[num_blocks, block_size, 352]` cache can be passed as is.
`examples/experimental/nvfp4_sparse_mla_decode.py` runs the same call and checks the result against a PyTorch
reference.

## Cache row layout (`nvfp4_ds_mla`, 352 bytes per token)

| bytes | content |
|---|---|
| 0-255 | 512 NoPE values, e2m1, two per byte; element `2i` in the low nibble |
| 256-319 | 64 RoPE values, e4m3 |
| 320-351 | 32 e4m3 scales, one per 16 NoPE values; block `b`'s scale at byte `320 + 8 * (b % 4) + b // 4` |

A NoPE value is `e2m1 * scale`, with no per-tensor factor.

## K3.1 native NVFP4 QK and PV (experimental)

`flashinfer.mla.nvfp4_sparse_mla_decode_native_qk` is a separate opt-in JIT
entry point for **SM103 only**. Both this function and the prepared runner
require **CUDA Toolkit 13.1 or newer** to assemble the PTX ISA 9.1 instruction
`cvt.rn.satfinite.e2m1x2.f16x2`. They use the same 352-byte records as
Prims-TS `nvfp4.fp8rope`. Existing API defaults and automatic routing are
unchanged. The following example reuses the cache and indices from Usage.

```python
from flashinfer.mla import (
    nvfp4_sparse_mla_decode_native_qk,
    nvfp4_sparse_mla_native_qk_workspace_size,
)

T, H = indices.shape[0], 12
q = torch.randn(T, H, 576, device="cuda").to(torch.float8_e4m3fn)
lengths = torch.full((T,), 1500, device="cuda", dtype=torch.int32)
size = nvfp4_sparse_mla_native_qk_workspace_size(T, H)
workspace = torch.empty(size, device="cuda", dtype=torch.uint8) if size else None
out = torch.empty(T, H, 512, device="cuda", dtype=torch.bfloat16)
lse = torch.empty(T, H, device="cuda", dtype=torch.float32)
out, lse = nvfp4_sparse_mla_decode_native_qk(
    q, kv_cache, indices, lengths, pv_dtype="nvfp4",
    workspace=workspace, out=out, lse=lse, return_lse=True,
)
```

- Q is contiguous E4M3 or BF16 with shape `[T,H,576]` or `[T,1,H,576]`. Head counts are
  12, 16, 64, 96 and 128. Each row has its own int32 `[T,2048]` physical
  index list. Positions at or beyond the optional int32 `topk_length[t]`
  and out-of-range slots (including `-1`) are masked. A hole does not
  shift the end of the prefix. The default softmax scale is `1/sqrt(576)`.
  The scale must remain positive and finite after conversion to FP32
  and multiplication by FP32 `log2(e)`.
- Output is BF16 `[T,H,512]`. With `return_lse=True` the second result is
  FP32 natural-log LSE `[T,H]`. Empty rows produce zeros and negative infinity.
  Keep buffers on one CUDA device. Q, KV, output and workspace
  require 16-byte alignment. Use distinct storage for inputs, outputs and scratch.
- KV may be flat `[rows,352]`, paged `[pages,S,352]`, NHD `[pages,S,1,352]`
  or HND `[pages,1,S,352]`. Pack rows within a page. Page strides may
  include 16-byte-aligned padding. Physical slot IDs exclude this padding.
  Index rows are contiguous. For multiple rows, the leading stride must be
  at least 2048 elements. A single index row, flat KV row or KV page may
  have any outer stride.
- `num_splits=0` selects 16 splits for H12/H16 with T ≤ 9 or H96 with T ≤ 4.
  Otherwise it selects 8 splits for T ≤ 18, 6 for 19–24, 4 for 25–37,
  3 for 38–49 and 2 for 50–74. H12/H16/H96 use 3 splits at T = 75–98.
  At T > 148 for these head counts, let `R = T % 148`. If `1 <= R <= 74`,
  the first `T - R` rows run unsplit and the final R rows use the small-batch
  rule above. This targets one resident CTA per SM on a 148-SM SM103 GPU.
  With NVFP4 PV, H12 or H96, and 50–74 tail rows, a single decode grid
  schedules one CTA per direct row and two adjacent CTAs per tail row.
  A free SM can start a tail CTA while other SMs finish their direct rows.
  This uses the same tail-only workspace as separate decode launches.
  Other large batches run unsplit. Explicit split counts of 1, 2, 3, 4, 6, 8
  or 16 apply to all rows. Splits preserve whole 128-key blocks and their
  quantization groups. Only the split rows use the combine kernel.
  One split writes the final result directly. For split rows only, allocate
  a 1-D uint8 workspace of `split_rows * H * num_splits * (512 * 2 + 8)` bytes.
  Use the workspace helper for the actual shape before capture. For example,
  T = 192 and H = 12 schedule 148 direct rows and 44 rows with 3 splits.
  The benchmark reports 148 in `unsplit_prefix_tokens` and 3 in `num_splits`.
  Different split counts can change FP8 probability rounding and BF16
  rounding at partial output boundaries.
  For CUDA graphs, warm up before capture, preallocate the buffers as above,
  and keep their addresses and the split count fixed during replay.

### Prepared native-QK runner

Use one runner per concurrent stream. Preparation loads the JIT module and
allocates the bucket's scratch and reusable outputs on the selected device.

```python
from flashinfer.mla import prepare_nvfp4_sparse_mla_decode

runner = prepare_nvfp4_sparse_mla_decode(
    max_tokens=32, num_heads=12, device=q.device, num_splits=0, pv_dtype="fp8"
)
out = runner(q, kv_cache, indices, lengths)
out, lse = runner.run(q, kv_cache, indices, lengths, return_lse=True)
```

The runner accepts `0 <= T <= max_tokens` with the input layouts above.
Automatic planning picks one split count for the bucket at capacity.
All rows use `runner.plan.num_split`, including smaller calls and partial
waves. Pass that explicit count to the functional API for the same rounding.
Use separate buckets if the workload benefits from different split counts.

The runner retains `max_tokens * num_heads * 1028` bytes for BF16 output and
FP32 LSE, plus the uniform split workspace above when the split count exceeds
one. Default results alias that storage and the next call can overwrite them.
Pass `out=` and optionally `lse=` to keep caller-owned results. Use a host
float for `sm_scale`. Calls and CUDA graph replays allocate no CUDA buffers
and require no host-device synchronization. Warm up before capture. Keep the
runner, inputs and outputs alive at fixed addresses for each graph, update
input contents in place and capture a separate graph for each shape.

### Native-QK pipeline

Each CTA quantizes the query once. One SM issues eight K64 block-scaled
NVFP4 MMAs for NoPE and two K32 E4M3 MMAs for RoPE into the same FP32
logits, with keys on the M axis and heads on the N axis. The 64 tail
channels only participate in QK. Each split accumulates in FP32. Both PV paths store the
512 partial numerator values in BF16 and keep the maximum, unrounded
denominator and final split reduction in FP32.

For H12/H16 with up to eight splits, both PV paths use three 128-key slots.
In the 736-thread NVFP4 pipeline, four warps gather KV, four compute
probabilities, eight requantize V, and four accumulate the output.
Three more warps issue QK, V transposes and PV independently. The QK
and transpose issuers join the four loaders before using each slot.
The QK issuer copies all eight K scale blocks before the first MMA.
The PV issuer joins the four score warps, eight V warps and four output
warps before copying the V and P scales and issuing the four PV slices.
The transpose issuer alternates between two tensor-memory slots. During
initialization, the last eight warps each write complete vectors of the
identity operand. Once the value warps have read a slot, the issuer can
refill it for the next tile while they quantize the current one. Each value lane packs all 64 candidates of
the first channel slice into registers before waiting for the preceding PV
to finish reading the shared V buffer. A separate handoff protects the
per-tile rescaling factors until the output warps finish using them. With
12 heads, each output warp reads four heads from all four channel slices
together to reuse their rescaling factors. The FP4 ring uses a 64-byte L2
prefetch hint for both KV payloads and scales. Each lane still copies 16 bytes
and zero-fills invalid slots. The final PV completion orders the preceding
score and transpose reads. After the four output warps finish reading TMEM,
one of them releases it before storing the output. An empty split skips the
MMA loop and reaches the same release after the allocation barrier.

For FP8 PV with H12/H16 and up to eight splits, a CTA pipelines three
128-key blocks. Two warp groups reuse retired scale storage for logits.
The K loaders, score readers, V producers and output readers arrive at
separate counted barriers. Each 16 KiB V slice has its own ready event.
Its PV completion frees that slice for reuse independently of the other
three. Two output groups own alternating 128-channel slices. With one
or two splits the CTA uses 928 threads, including a dedicated QK issuer
and two V warps per slice. Shorter splits use 768 threads and one V warp
per slice. The 16-split path keeps its single-block kernel.
Unsplit H12 expands the first 32 keys of each V slice in registers
while the previous PV still uses the shared buffer.

For H96 a CTA processes 16, 32, 48 or 96 heads as the number of token
and split pairs grows. The multi-tile 96-head NVFP4 CTA computes QK with
the queries as the 128-row operand. It quantizes the 96 live rows, zero-fills
the remaining 32 and reuses the reciprocal table for E4M3 input.
Six warps read the scores directly from tensor memory, with one lane
per head in each 64-key half. The first pass finds block maxima. SM103
uses the signed reducing load on complete blocks with a nonnegative scale.
Masked blocks use an explicit maximum over valid scores.
A second pass produces packed probabilities and unrounded four-key sums
without retaining all 64 scores in registers. Warp 11 uses the published
maxima to compute online rescaling factors in parallel with this pass.

The first V transpose and QK share the same eight K scale blocks. The
first transpose loads two blocks and QK fills the remaining six for the
other three transposes. Eight V warps signal warp 15 after reading each
of the first three 128-by-128 tensor-memory slices. Warp 15 can then issue
the next transpose while the readers requantize the current slice.
The QK issuer stages K scales 4–7 four atoms ahead. During PV the
issuer stages V scales two atoms ahead, keeping both P scales resident.
Each thread parks 48 FP32 output accumulators
in tensor memory during QK. The V group prefetches the first 64 keys of
the next tile after the last transpose. During PV, six V warps merge the
denominator in the original FP32 addition order while the probability
warps fetch the remaining keys. The 352-byte row and split workspace are
unchanged.

The H12/H16 FP8 ring and the full-width, multi-block H96 FP8 kernel
keep the FP32 numerator in tensor memory across the split. Each head
tracks the maximum of all logits seen in the split. A tile rounds
`448 * exp(score - running_max)` to E4M3. If the maximum increases,
the kernel rescales prior contributions by `exp(old_max - running_max)`
before accumulating the new PV. Empty tiles add zero mass. H12/H16
skip TMEM loads and stores for unchanged groups of four heads. The four
H96 softmax groups each correct 24 heads in groups of eight. Three K slots
reuse retired inputs for scores. Eight V warps read packed K before releasing
each slot. Four logical V slices share two physical buffers, each protected
by its preceding PV completion. Every split combine uses programmatic
dependent launch and waits for the decode grid before reading partials.
The final store reads the accumulated numerator once. Other FP8 head
tiles retain per-tile probability rounding.

| `pv_dtype` | Probability operand | Value operand | PV instruction |
|---|---|---|---|
| `"nvfp4"` | E2M1, E4M3 scale per 16 candidates | E2M1, new E4M3 scale per channel and 16 gathered candidates | block-scaled NVFP4 K64 |
| `"fp8"` (default control) | E4M3 | E4M3 expanded from packed KV | FP8 K32 |

Both NVFP4 schedules transpose and re-quantize the gathered values on
chip. The narrow multi-tile ring and the full 96-head multi-tile kernel
use a pair of block-scaled identity MMAs per 128-channel slice. Each
pair selects two disjoint sets of 64 channels and produces exact FP32
values for finite E4M3 scales. SM103 reduces the absolute maximum of each
16-key block during the tensor-memory load. One of each four 16-key groups per lane
uses FP32 pairwise multiplication before E2M1 conversion. In the H12/H16
ring pipeline it is the second group of the first channel slice and the last
group of the other three slices. The H96 pipeline uses the first group.
Other groups use half2 multiplication. The ring has separate rounded
reciprocals for the two paths. The FP32 reciprocal is computed directly
to preserve E2M1 rounding at ties. Other shapes use a register transpose. The original K scales run along channels and
cannot be reused along the PV reduction axis. No second KV pool, persistent
V scales or global dequantization buffer is required. Invalid slots stay in
their original groups with zero value and probability. Each 128-key tile
scales its unnormalized weights by 1536 (6 × 256) for NVFP4 or 448 for
E4M3, and the final normalization removes this gain. With 16 splits and
H12/H16, T ≤ 2 divides V into four channel ranges and T = 3–4 into two.
These CTAs recompute QK but write disjoint numerator slices. Only the first
writes the shared maximum and mass. Selecting NVFP4 never falls back to FP8.

Numerical and performance results for the original CUDA backend elsewhere
in this document do not apply to this entry point. Check model quality and
benchmark the target shapes before enabling it. The tests include an
independent block-16 reference, empty ranks, strided pages, CUDA graph
replay and separate probability and value error measurements.

```sh
python examples/experimental/k31_nvfp4_sparse_mla.py
python -m pytest -qs tests/experimental/test_k31_nvfp4_sparse_mla_pv.py \
  tests/experimental/test_nvfp4_sparse_mla_sm103_native_qk_api.py \
  tests/experimental/test_nvfp4_sparse_mla_sm103_native_qk.py
python benchmarks/bench_k31_nvfp4_sparse_mla_352b.py --heads 12 96 \
  --splits 0 --trials 3 --cache warm cold --csv results.csv
```

The four paths use the same E4M3 queries and sparse rows. Both native
paths share one packed cache with the 352-byte Prims-TS baseline. The
576-byte FP8 baseline is derived from the same BF16 source. Use
`--include-q-cast` to charge Q conversion, `--native-bf16` to feed BF16
to native QK, or `--index-pattern overlap` to share 75% of candidates
within each group of four verification rows. Each row keeps its own list.

## Limits of the original CUDA backend

- Compute capability 10.0 (B200, GB200) or 10.3 (B300, GB300): the module is built for `sm_100a` or `sm_103a` to
  match the device.
- 16 query heads per rank, a 576-dim latent with 512-dim values, e4m3 queries, bf16 output. No LSE output, no attention
  sinks.
- `topk` is a multiple of 32 that gives each CTA of a cluster 3 to 32 stages of 32 keys. Tested widths: 512, 1024, 2048.
- `kv_cache` rows are contiguous; `indices` values are not range-checked (`-1` is the only special value).
- Tuned for up to 45-46 query tokens per launch, what one wave of 3-CTA clusters holds on B300 and GB200. Larger
  batches run in several waves. Against FP8 TRTLLM-gen the kernel is ahead only in a band of batch sizes (10 to 25
  tokens per launch on B300) and behind below and above it; see Measurements.

## Design

One thread-block cluster of C CTAs (3 to 8) serves one query token. CTA `r` walks its share of the token's key stages,
32 keys per stage, and 16 warps hold fixed roles:

| warps | role |
|---|---|
| 0-7 | fetch 4 rows each per stage with `cp.async` (a `-1` row is zero-filled without a global read) into a raw ring one slot deeper than the K ring, then expand e2m1 x e4m3 into an f16 K/V tile, which is exact in f16 |
| 8-11 | `S = Q K^T` on `mma.sync` m16n8k16, one k-quarter each with Q in registers, then the online softmax for 4 heads each |
| 12-15 | `O = alpha * O + P V`, 128 output dims each, V fragments through `ldmatrix.trans` |

The CTAs of a cluster then push f16 partial outputs and their (max, sum) over distributed shared memory to the CTA that
owns each 8-dim output block, and merge after one cluster barrier: no second kernel, no workspace. Each CTA uses
218,624 bytes of shared memory, so one CTA runs per SM.

The cluster size is chosen per launch: the largest of 8, 6, 5, 4 and 3 whose clusters for every query token fit on the
device at once, from `cudaOccupancyMaxActiveClusters`. On GB200 (152 SMs) that is 8 CTAs up to 15 tokens, 6 up to 23,
5 up to 28, 4 up to 36 and 3 up to 46; on B300 (148 SMs) 8 up to 15, 6 up to 22, 5 up to 26, 4 up to 33 and 3 up to 45.

Nsight Compute on a GB200 with 4-CTA clusters at 35 tokens: L1/shared 69 %, tensor pipe 24 %, DRAM 16 %. Shared-memory
traffic bounds the kernel, 63 % of its wavefronts the f16 key tile (written once, read by QK and by PV). The tcgen05
programs of `backend="cake"` (below) keep keys in tensor memory instead.

## Measurements

Microseconds per launch, top-k 2048, 16 heads, request-shaped indices, CUDA-graph replay.

B300 SXM6 (compute capability 10.3), CUDA 13.0, driver 580.173.02, torch 2.14.0+cu130, this module
(`python benchmarks/bench_nvfp4_sparse_mla_decode.py`, tokens per launch = 5 x requests):

| tokens per launch | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 |
|---|---|---|---|---|---|---|---|---|---|
| FP8 TRTLLM-gen sparse MLA | 11.0 | 12.4 | 12.8 | 16.5 | 19.0 | 16.7 | 19.2 | 19.8 | 22.3 |
| this kernel | 12.0 | 12.2 | 12.4 | 14.9 | 17.0 | 19.6 | 25.4 | 25.3 | 25.3 |

The kernel is ahead of FP8 TRTLLM-gen at 10 to 25 tokens per launch (by 2 to 10 %) and behind at 5 tokens and from 30
(by 9 % at 5, 14 to 33 % from 30). From 34 tokens B300 fits no more than 33 4-CTA clusters in a wave, so the plan drops
to 3-CTA clusters, where each CTA walks more key stages.

GB200, CUDA 13.0, the same kernel body built outside FlashInfer:

| tokens per launch | 15 | 20 | 25 | 35 |
|---|---|---|---|---|
| FP8 TRTLLM-gen sparse MLA | 13.7 | 18.0 | 18.4 | 20.3 |
| this kernel | 11.8-12.2 | 14.8 | 16.8 | 19.6 |

Inside vLLM decode steps (rank-0 traces at equal tokens per step, from a build that also compacted indices, 0.3-1.2 us
slower than this one): 15.6 against 17.0 us at 20 tokens, 17.8 against 17.3 at 25, 20.6 against 17.2 at 35.

`benchmarks/bench_nvfp4_sparse_mla_decode.py` reproduces the kernel comparison.

## Validation status

- B300 (SM103, CUDA 13.0, driver 580.173.02): on a fresh JIT build of this module on top of FlashInfer `main`
  (13122fcf), the tests in `tests/experimental/test_nvfp4_sparse_mla_decode.py` pass, including every cluster size,
  padded indices and CUDA-graph replay, and `examples/experimental/nvfp4_sparse_mla_decode.py` reports 0.25 %
  relative error. The largest relative error against the exact FP32 reference is 0.29 % over 5 to 64 tokens and three
  padding patterns.
- SM100: the kernel body is the one validated on GB200 inside vLLM, end to end, and in an exact-reference harness at
  0.26 % relative error, including padded indices. For `sm_100a` this module's kernel compiles to the same SASS as that
  build with its debug timestamps removed: 2,160 instructions with identical encodings, 128 registers, no spills. The
  packaged tests have not run on a compute capability 10.0 device yet.

## `backend="cake"` (generated tcgen05 programs, experimental)

`flashinfer.mla.nvfp4_sparse_mla_decode(..., backend="cake")` serves the same operator, tensor ABI and `-1` semantics
as `backend="cuda"`: e4m3 `[T, 16, 576]` queries, 352-byte `nvfp4_ds_mla` cache rows, int32 `[T, topk]` row ids with
`-1` an empty slot, and a bf16 `[T, 16, 512]` output. A token whose slots are all empty writes zeros.

The backend runs a family of generated kernels on the Blackwell tensor core (tcgen05) and its tensor memory (TMEM).
One thread-block cluster of `C` CTAs serves one query token: grid `(T, C, 1)`, cluster `(1, C, 1)`, 512 threads
(16 warps). CTA `c` owns keys `[c * keys_per_cta, (c + 1) * keys_per_cta)`, `keys_per_cta = ceil(topk / C)`, and
walks them in 128-key tiles. Keys and output dims, not the 16 heads, fill the MMA's M dimension, so no MMA row is
spent on padding: `S^T[key, head] = K . Q^T` (M = 128 keys, N = 16 heads) and `O^T[dim, head] += V^T . P^T`
(M = 128 dims per block, N = 16). The 16 warps hold fixed roles:

| count | role |
|---|---|
| 2 | issue TMA gather4 loads of the raw rows' e2m1 bytes into a 128-byte-swizzled ring (a `-1` row lands as zeros) |
| 4 | copy tile 0's raw rows with `cp.async` (a cold gather4 lands about a microsecond later) |
| 4 | layout, one thread per key: widen the e4m3 RoPE part to f16 in TMEM, lay out the block scale factors |
| 1 | issue the K dequant and the QK MMAs |
| 1 | issue the V dequant and the PV MMAs |
| 4 | softmax: read S^T from TMEM (lane = key), reduce head maxima, write P^T, rescale O^T in TMEM when one grows |

Both NoPE dequants run on the tensor core as block-scaled `kind::mxf4nvf4` products of the rows' raw e2m1 values
`K_raw` with an e2m1 identity matrix `I`, exact in the fp32 accumulator. `K = K_raw . I`, with the rows' e4m3 block
scales as scale_A, feeds a `kind::tf32` QK MMA with A = K in TMEM and B = Q^T; `V^T = I . K_raw^T` feeds the
`kind::tf32` PV MMA. The RoPE part uses a `kind::f16` MMA.

Every e2m1 x e4m3 product is exact in fp32 and the e4m3 query widens exactly. S and O accumulate in fp32 on the
tensor core, the softmax runs in fp32 (base 2), and P is rounded once to f16, then widened exactly to the tf32 operand.

With `C > 1`, every CTA pushes its fp32 O^T pieces and (m, l) through distributed shared memory (`st.async`) to the
rank that owns each 8-dim output group, which merges the ranks in rank order; `C = 1` writes the normalized output
directly. Either way the decode is one kernel with no workspace.

- Programs: one per cluster size (1, 2, 3, 4, 5, 6, 8) and split bound. A launch whose CTAs own at most 64, 128, 192
  or 256 keys runs the program built for that bound, and any larger split runs the general program: 7 x 5 = 35
  programs, each delivered for `sm_100a` and `sm_103a` (70 `build.json` entries). A bounded program has a constant
  tile count, so its loops unroll and no ring stage is reused, and its code, which every launch fetches cold, is a
  third to a half smaller than the general program's. A half tile skips the second 64-key half of V. Cluster size 7
  is not a variant: `num_ctas_per_token=7` is rejected with `ValueError`.
- Plan (`cake_backend.plan_ctas`): the candidates are the sizes among 8, 6, 5, 4, 3, 2 that give every CTA at least
  32 keys and leave no CTA without keys (`is_valid_split`) and whose `num_tokens` clusters are co-resident in one
  wave (`cudaOccupancyMaxActiveClusters` through each program's `max_active_clusters` occupancy entry, queried once
  per device). The plan takes the candidate with the least work per CTA (`split_cost`: 64-key halves of a 128-key
  tile up to 256 keys per CTA, whole tiles above), then the one with the fewest CTAs. Without a one-wave candidate
  it takes the smallest valid size in several waves, and 1 when no split qualifies. A forced split that leaves a CTA
  without keys is rejected.
- Dynamic shared memory per CTA: 218,880 bytes (`C = 1`) to 220,800 bytes (`C > 1`) for the general program and the
  192- and 256-key programs; 96,000 bytes (`C = 1`) or 129,152 to 130,688 bytes (`C > 1`) for the 64- and 128-key
  programs.
- `cake_backend.prepare_nvfp4_sparse_mla_decode(...)` returns a runner that launches without allocation (CUDA Graph
  safe); `cake_backend.generated_program_available(device)` reports whether the programs are delivered for the
  device; the tests and the benchmark skip the arm otherwise.

### Package layout

`cake_jit.py` is the registry: one `MODULES` record per program carrying the host plan (the architectures it is
delivered for, its source build keywords, its launch record, the argument plan of its `run` entry, the
kernel-parameter to logical-argument map, `cluster` and `max_keys`, the `tokens_by_cluster` grid rule, the name of
its occupancy entry and its workspace rule, `None`) and the loader glue (`program_max_keys`, `record_for`,
`select_module`, `launch_grid`, `launch_args`, `load`). The kernel reads raw rows through a TMA gather map that the
binding encodes from the `[rows, 352]` byte pool, passed as the logical argument `kv_rows` beside `kv` (the pool as
int32 words). `build.json` records per program the kernel, binding and occupancy-query units under
`csrc/cake_nvfp4_sparse_mla_decode/`, their digests and nvcc flags (`--use_fast_math` on every entry), one entry per
(program, architecture). `cake_build.py` loads a prebuilt library from `aot/` when a builder compiled one and
otherwise JIT-builds the manifest entry from the same sources and flags. `scripts/check_cake_build_manifests.py`
checks the manifest against the registry and the sources without importing the package. The hand-written
`backend="cuda"` sources stay at the root of `csrc/`, compiled by `jit.py`.

### Measured against `backend="cuda"`

Microseconds per launch, `backend="cuda"` against `backend="cake"` on the same inputs, 16 heads. P rows cover T from
5 to 45 at top-k 512, 1024 and 2048 without padding; W rows the wave-boundary token counts of each card's planner
table at top-k 2048; S rows suffix padding at top-k 2048 (short contexts, the tail of every third token empty).

Each launch is timed as its CUPTI kernel span, as in `flashinfer.testing.bench_gpu_time`, with a cold L2: the
persisting L2 is reset and a buffer of twice the L2 size is flushed before every launch. Each arm runs 20 warm-up
and 200 timed launches per group in 8 interleaved groups of alternating arm order; each value is the median over all
samples. B200 (148 SMs, `sm_100a`): driver 580.82.07; GB300 (152 SMs, `sm_103a`): driver 580.159.03; CUDA 13.4 and
torch 2.14.1+cu130 on both. Ratio = cake / cuda; `-` marks a wave-boundary row that exists only on the other card's
planner table. Relative error against the exact fp32 reference is 1.9e-3 to 3.5e-3 on every row for both
backends.

| row | T | topk | padding | B200 cuda us | B200 cake us | B200 ratio | GB300 cuda us | GB300 cake us | GB300 ratio |
|---|---|---|---|---|---|---|---|---|---|
| P | 5 | 2048 | none | 13.41 | 10.08 | 0.752 | 12.67 | 9.57 | 0.755 |
| P | 10 | 2048 | none | 13.79 | 10.43 | 0.756 | 12.93 | 9.86 | 0.762 |
| P | 15 | 2048 | none | 14.30 | 10.98 | 0.767 | 13.38 | 10.18 | 0.761 |
| P | 20 | 2048 | none | 17.25 | 13.98 | 0.811 | 16.10 | 12.99 | 0.807 |
| P | 25 | 2048 | none | 19.49 | 15.94 | 0.818 | 18.11 | 14.88 | 0.822 |
| P | 30 | 2048 | none | 22.27 | 16.32 | 0.733 | 20.71 | 15.10 | 0.729 |
| P | 35 | 2048 | none | 28.29 | 20.32 | 0.718 | 20.90 | 15.33 | 0.734 |
| P | 40 | 2048 | none | 28.61 | 20.64 | 0.721 | 26.50 | 18.88 | 0.713 |
| P | 45 | 2048 | none | 28.80 | 20.90 | 0.726 | 26.66 | 19.01 | 0.713 |
| P | 5 | 1024 | none | 9.70 | 7.68 | 0.792 | 9.22 | 7.36 | 0.799 |
| P | 10 | 1024 | none | 10.05 | 8.10 | 0.806 | 9.50 | 7.68 | 0.808 |
| P | 15 | 1024 | none | 10.43 | 8.51 | 0.816 | 9.82 | 8.00 | 0.814 |
| P | 20 | 1024 | none | 12.42 | 10.43 | 0.840 | 11.65 | 9.76 | 0.838 |
| P | 25 | 1024 | none | 13.57 | 11.33 | 0.835 | 12.77 | 10.72 | 0.840 |
| P | 30 | 1024 | none | 14.62 | 11.68 | 0.799 | 13.66 | 10.94 | 0.801 |
| P | 35 | 1024 | none | 17.57 | 14.50 | 0.825 | 13.92 | 11.20 | 0.805 |
| P | 40 | 1024 | none | 17.73 | 14.66 | 0.827 | 16.54 | 13.73 | 0.830 |
| P | 45 | 1024 | none | 17.95 | 14.91 | 0.831 | 16.70 | 13.86 | 0.830 |
| P | 5 | 512 | none | 9.60 | 6.85 | 0.713 | 9.18 | 6.53 | 0.711 |
| P | 10 | 512 | none | 9.89 | 7.20 | 0.728 | 9.41 | 6.78 | 0.721 |
| P | 15 | 512 | none | 10.08 | 7.52 | 0.746 | 9.54 | 7.10 | 0.745 |
| P | 20 | 512 | none | 10.40 | 8.38 | 0.806 | 9.86 | 7.97 | 0.808 |
| P | 25 | 512 | none | 10.62 | 8.54 | 0.804 | 10.05 | 8.13 | 0.809 |
| P | 30 | 512 | none | 10.78 | 8.90 | 0.825 | 10.18 | 8.45 | 0.830 |
| P | 35 | 512 | none | 12.77 | 10.59 | 0.829 | 10.30 | 8.45 | 0.820 |
| P | 40 | 512 | none | 12.86 | 10.88 | 0.846 | 12.10 | 10.08 | 0.833 |
| P | 45 | 512 | none | 13.09 | 11.04 | 0.844 | 12.32 | 10.34 | 0.839 |
| W | 16 | 2048 | none | 16.99 | 13.89 | 0.817 | 15.90 | 13.06 | 0.821 |
| W | 22 | 2048 | none | 17.44 | 14.40 | 0.826 | - | - | - |
| W | 23 | 2048 | none | 19.36 | 16.03 | 0.828 | 16.29 | 13.28 | 0.815 |
| W | 24 | 2048 | none | - | - | - | 18.08 | 14.94 | 0.827 |
| W | 26 | 2048 | none | 19.62 | 16.22 | 0.827 | - | - | - |
| W | 27 | 2048 | none | 22.14 | 16.32 | 0.737 | - | - | - |
| W | 28 | 2048 | none | - | - | - | 18.24 | 15.14 | 0.830 |
| W | 29 | 2048 | none | - | - | - | 20.67 | 15.14 | 0.732 |
| W | 33 | 2048 | none | 22.53 | 16.54 | 0.734 | - | - | - |
| W | 34 | 2048 | none | 28.22 | 20.26 | 0.718 | - | - | - |
| W | 36 | 2048 | none | - | - | - | 20.99 | 15.46 | 0.736 |
| W | 37 | 2048 | none | - | - | - | 26.40 | 18.78 | 0.711 |
| W | 46 | 2048 | none | 54.34 | 24.61 | 0.453 | 26.69 | 19.10 | 0.716 |
| W | 47 | 2048 | none | - | - | - | 50.43 | 22.85 | 0.453 |
| W | 64 | 2048 | none | 54.88 | 25.41 | 0.463 | 51.20 | 23.26 | 0.454 |
| W | 128 | 2048 | none | 82.50 | 48.80 | 0.592 | 76.61 | 44.77 | 0.584 |
| S | 20 | 2048 | suffix | 17.09 | 14.05 | 0.822 | 16.03 | 13.12 | 0.818 |
| S | 45 | 2048 | suffix | 28.77 | 20.74 | 0.721 | 26.82 | 18.94 | 0.706 |

Geomean ratio B200 0.759 (39 rows), GB300 0.756 (40 rows); largest ratio 0.846 (B200, the P row T = 40 topk = 512)
/ 0.840 (GB300, the P row T = 25 topk = 1024); `backend="cake"` is faster on every row of both cards: True.

Tracking: flashinfer-ai/flashinfer#5716 (DSA NVFP4 sparse MLA decode), tracker #4254.

## Graduation plan

1. Run the tests and the benchmark on B200/GB200 in CI.
2. vLLM: let the FlashInfer sparse-MLA backend accept `nvfp4_ds_mla` and call this API. The vLLM PR that does both is
   [vllm-project/vllm#59342](https://github.com/vllm-project/vllm/pull/59342).
3. The tcgen05 programs (`backend="cake"`) are faster than the `mma.sync` kernel at every measured shape on B200 and
   GB300; the next step is to make `backend="cake"` the default once CI runs it.
