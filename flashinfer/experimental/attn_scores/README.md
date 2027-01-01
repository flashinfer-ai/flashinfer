# Experimental MQA TopK

`FP8MQATopKWrapper` accepts contiguous K and scales for selective prefill.
It uses `backend="cutedsl"`, the only supported backend.

Selective prefill accepts
H4/H32/H64, D128, TopK 512/1024/2048/4096/8192/16384, compression ratio 1, 2
or 4, and FP8, MXFP8 or MXFP4 inputs. Full-domain prefill supports packed requests with up to
1,048,576 keys per request after pooling. Each request may contribute any number
of Q rows within its capacity, including zero or one. There is no dedicated
decode backend. Candidate consumption
allows 1,048,576 + max_chunk_size keys in the source pool. Q capacity must be a
multiple of 64, 8 or 4 for H4, H32 or H64 respectively. Output indices are
request-local and followed by -1 padding. Pack Q and KV by request and pass
original-token prefix arrays of length `B + 1`. Round down the physical KV
length separately for each request before concatenating the keys and scales. By default, both their order and
the choice among keys tied at the cutoff score are unspecified.

`deterministic=True` breaks cutoff ties toward smaller logical token
indices, so repeated runs return the same set. NaN scores rank with -inf.
`sort=True` returns each row's indices in ascending token order, followed by
the -1 padding. It sorts indices, not scores. Both flags are fixed at
construction and default to False. Without `deterministic`, `sort` adds a
final sort launch; with it, selection writes sorted rows directly.

Set `return_topk_scores=True` to get `indices, scores` from `run` or
`run_scaled`. Both tensors have shape `[Q, top_k]`. Each score follows its
index under sorting and has dtype `logits_dtype`. Padding and NaNs have
score negative infinity. To also get the count of valid indices in each row,
use `backend="cutedsl"` with both options enabled:

```python
import torch
from flashinfer import FP8MQATopKWrapper

def select(q, weights, k, qs, ks, mask):
    wrapper = FP8MQATopKWrapper(
        backend="cutedsl", device="cuda", max_batch_size=1,
        num_heads=64, head_dim=128, top_k=4096, qkv_dtype="mxfp8",
        max_context_length=k.shape[0], max_chunk_size=q.shape[0],
        weights_dtype=torch.bfloat16, logits_dtype=torch.float32,
        math_mode="relu_strict", paired_head_sum=True, sort=True,
        return_topk_scores=True, return_valid_lengths=True,
    )
    wrapper.plan_mask(mask)
    wrapper.prepare_pool(k, k_scale=ks)
    indices, scores, lengths = wrapper.run(q, weights, k, q_scale=qs, k_scale=ks)
    return indices, scores, lengths
```

`lengths` is int32 `[Q]`. Keep the returned views for each captured graph
and read them after replay. The wrapper reuses output storage on subsequent
calls. Clone outputs that must outlive the next layer.

For H64 MXFP8 without a DS-V4 policy or deterministic selection, the selector
and recovery kernels can emit the scores with the indices. Short rows with
at most `top_k` visible keys use recovery to compute those scores. Sorting
these paired outputs uses a bitmap supporting at most 524,288 stored keys.
Score output for large K, interval masks or paired reduction requires this
fused path. Other small-K causal configurations retain the existing score
path. Rows resolved from candidates reuse stored ranking scores. Some short
or recovered rows recompute selected logits with warp MMA. FP32 rounding can
differ slightly between the two paths. With `acc_dtype=torch.float16`, the
recomputation uses FP32 QK accumulation on unrescaled Q and can differ by
more than FP32 rounding.

`paired_head_sum=True` (CuTe DSL, H64 MXFP4/MXFP8, `relu_strict`) reduces
the four FP32 head chains as `(c0+c2)+(c1+c3)`, matching the reduction order
of cuDNN DSA's dense MXFP8 indexer. Tied scores may select different indices.

FP8 uses E4M3FN Q/K and FP32 per-key scales. MXFP8 uses E4M3FN Q/K and
UE8M0 scales per 32 elements. MXFP4 packs two values per byte and uses the
same scale granularity. For block-scaled input, pass Q scales as uint8[R,H,4]
or packed int32[R,H], and K scales as uint8[N,4]. Block-scaled K storage has
a multiple of 256 rows; the plan describes the live extent. FP16, BF16 and
FP32 logits storage and FP32 or BF16 weights are supported by selective.
`native_bf16` and `native_fp16` select native head accumulation independently
of FP32/FP16/BF16 logits storage. `relu_strict` uses FP32 head accumulation. The selective default is `relu_fast` for FP8 and
MXFP4, and `relu_strict` for MXFP8. Candidate publication and consumption
default to `relu_strict` and reject explicit `relu_fast`. MXFP8 also rejects
`relu_fast`.

TopK above 2048 has no named model policy. On the single-request H64 FP8
path it is routed by the physical key count N of the wrapper (`num_keys`):

- N <= 2 TopK + 4096 with FP32 logits and without `deterministic`: the
  filter stores dense FP32 scores and `top_k_varlen` selects exactly. With
  TopK a large fraction of the keys a sampled threshold prunes little, so
  this route skips sampling, candidate records and recovery, and holds one
  FP32 score per (query row, key) instead of the candidate arena.
- longer contexts, half-precision logits and packed plans: the sampled chain.
  Outside the native half-precision math modes, rows barely wider than TopK
  are selected in place instead of through recovery.

H4/H32 and block-scaled inputs run the generic sampled chain for these TopK
values. They are exact but not tuned. Measured on B200 with FP8 inputs and
TopK 8192, relative to `fp8_paged_mqa_logits` followed by `top_k_varlen`:
H32 is about 0.9x at N = 2 TopK and ahead from about 4 TopK keys; H4 stays
behind (0.5x at N = 2 TopK, 0.7x at N = 8 TopK), so prefer the full route for
H4 at these TopK values.

Fast mode requires finite weights, either zero or at least `2**-125` in
magnitude. MXFP4 scale bytes must be at most 159. The plan checks these
bounds on every replay.

Native modes accumulate QK in FP32, round the ReLU result and weights to
the native dtype, and combine four native FMA chains as `(c0+c2)+(c1+c3)`.
For FP8 inputs, `native_fp16` divides QK by 512 and multiplies weights by
512 to avoid overflowing FP16. FP8 applies the FP32 K scale after the head
sum. MXFP4 applies block scales inside the dot product.

`acc_dtype` is the type the filter accumulates the QK dots in, FP32 by
default. `acc_dtype=torch.float16` exists for `native_fp16` with FP8 inputs,
FP16 logits and H4 (`top_k=512`, 1024 or 2048), H32 (`top_k=2048` or 512) or
H64 (`top_k=2048`). For standard 448 / amax callers it accepts the full E4M3FN
range because the filter multiplies its Q tiles by `2**-9` before the tensor
cores read them. That step rounds Q elements below 8 in magnitude to integers,
so Q must fill the range as the 448 / amax quantization does; a much smaller
range loses recall silently. `model_config="Qwen3.8-Flash-Next"` uses unscaled
unit-scale FP8 inputs, skips the `2**-9` Q rescale, and requires raw `Q . K`
dot products and partial sums to remain within FP16 range (`<= 65504`). See
`FP8MQATopKWrapper`.

`model_config` may select a named model policy. Its shape must match the
wrapper configuration. Explicit `model_config="Qwen3.8-Flash-Next"` requires weights of
`1/sqrt(128)` rounded to the planned weight dtype and unit K scales for FP8.
Other inputs with the same shape retain the general numerical contract.

> [!NOTE]
> Kimi-K3.1-Pro and GLM-5.3 share H32/D128/K2048/ratio-1 and use one policy.
> Shape inference selects GLM-5.3. For token-scaled FP8 `relu_strict` with
> FP32 weights, both can use the interleaved FP32 epilogue. With BF16 weights,
> Q capacity ≥ 8192 and physical K capacity of 32768, the default selector
> handles FP16/BF16 logits using FP32 scores with at most `4 * top_k`
> candidate entries per row.

Construct the wrapper outside CUDA graph capture. For the planned interface,
plan each step and prepare every layer pool before capture. Calls sharing a wrapper must be serialized;
the caller owns its graphs and keeps their inputs alive. Selective trace export is unsupported.

The selective tests cover independent selection oracles, supported encodings,
padded capacity, planning, graph replay and lifetime behavior.

## Using DeepGEMM inputs

Pass the same Q, KV and weight tensors to `run_scaled` that you use for
continuous MQA scoring. For FP8, `q_input` is Q and `kv` is `(k, k_scale)`
with FP32 per-key scales. For MXFP8 and MXFP4, use `(q, q_scale)` and
`(k, k_scale)`. Both scales can store four UE8M0 bytes per int32. MXFP4
accepts signed or unsigned packed bytes. The wrapper interprets these layouts
through tensor views and retains the original K/scale binding.

```python
for kv in layer_kv_pools:
    wrapper.prepare_pool(kv)

# Once per step, using the original token lengths.
wrapper.plan(qo_indptr, kv_indptr, num_query_rows=num_q)
for q_input, kv, weights in layer_inputs:
    indices = wrapper.run_scaled(q_input, kv, weights)
    consume(indices)
```

Layers with the same configuration and request layout share one wrapper.
Consume the shared result before the next layer or provide a separate `out`.
When the framework already has per-row physical K bounds, use `plan_ranges`
once in place of `plan`.

`plan` takes KV prefixes in original tokens. `plan_ranges` takes contiguous
CUDA int32 intervals `[start, end)` in packed **physical K rows**. Each live
query starts at its request's first key and ends at the causal boundary.
A request starting at packed row 1000 returns index 20 for row 1020.
For a single unpadded request, omit both prefix arrays. Warm up
`plan_ranges` before capturing it. Keep the captured range and prefix tensors
alive and update their values in place. The two int32 row buffers hold
`8 * max_chunk_size` bytes in total. The first eager `plan_ranges` call allocates these buffers. After that call,
fetch `input_buffers()` again and write to `starts[:Q]` and `ends[:Q]`
to skip the two range copies on later steps.
For candidate consumers, also pass
`candidate_blocks` to `run_scaled`.

`plan_mask(mask)` plans a single request (`max_batch_size=1`,
`compression_ratio=1`) from a DiDA interval mask in cuDNN DSA's layout: CUDA
int32 `[1, F, Q]` with odd `F`, where query `q` sees physical keys
`[0, e0) U [e1, e2) U ... U [e_{F-2}, e_{F-1})` (key `k` is visible iff an
even number of endpoints are `<= k`). An eager call reads the mask once for
its interval structure: intervals empty for every query are dropped and
intervals whose gap is empty for every query are joined, so the usual
`(0, start, end, end, end)` encoding of one window costs one band. Each band
runs a selective engine with per-row bounds. The engines share scratch
storage and keep separate outputs. Multiple bands merge by score and require
non-deterministic H64 MXFP8. Endpoints must be nondecreasing per query,
and each band's end must be nondecreasing over the queries that see it.
Bands narrower than `top_k` select every key through recovery, which is
expensive for large K.

Only the last successfully staged interval structure is cached. Capturing
`plan_mask` with a different endpoint count `F` from the eager plan raises
`RuntimeError`. During replay, values that violate the captured structure
or bounds set error bit 8, empty all rows and publish `active_shape=[0, 0]`.
A valid mask publishes `[Q, 1]`. Capturing a mask plan or its layer pins
the structure to keep its device pointers valid. To switch structures,
discard the affected graphs, call `clear_pools()`, then plan the new mask
and prepare the pools again. Switching to causal `plan` or `plan_ranges`
does not invalidate captured mask graphs.

## DS-V4.1 candidate workflow

DS-V4.1 ordinary layers use H32, D128, TopK 512 and compression ratio 2.
Candidate publication and consumption use ratio 1 with
`model_config="DS-V4.1-Flash"` and `qkv_dtype="mxfp4"`. All three paths
support FP32/FP16/BF16 logits combined with FP32 (`relu_strict`),
native BF16 (`native_bf16`) or native FP16 (`native_fp16`) head reduction.
Kimi-K3.1-Pro full-domain indexing supports the same nine combinations.

> [!NOTE]
> `logits_dtype` defines score ordering, including conversion ties, but does
> not always select internal storage. The H32/K2048 FP8 strict policy above
> can use FP32. Full-domain DS-V4.1-Flash MXFP4 `native_bf16` uses BF16.
> With `deterministic=True`, H32/K2048 ranks in the requested dtype and
> DS-V4.1 keeps FP16 logits in FP16, so ties introduced by conversion are
> broken by index. Budget scratch using
> the effective dtype, exposed by the raw engine as `effective_logits_dtype`
> alongside `requested_logits_dtype`. An FP32 tensor uses twice the bytes of
> an equally sized FP16/BF16 tensor; total workspace need not double.
> These full-domain storage rules do not apply to candidate consumption.

- Set `publish_candidate_blocks=True` to produce token TopK and candidate
  blocks. After `plan`, pool preparation and `run`, read `candidate_blocks`
  and `candidate_valid_lens`. `run` still returns token indices.
- Set `candidate_capacity=2048` to consume blocks through
  `run(..., candidate_blocks=blocks)`. Publication and consumption cannot
  be enabled on the same wrapper.

Candidate blocks are contiguous CUDA int32 `[Q, 2048]`, with eight keys per
block. Each row's live prefix contains `min(ceil(visible_keys / 8), 2048)`
sorted, unique block IDs, including the latest visible block; the remaining
entries are INT32_MAX. IDs address the owning request’s physical K rows. Consumers require
these device-value conditions from the caller; publishers produce this format.
On every replay, the sparse K1 checks the block range, order, latest block
and padding before reading KV. The full-prefix path checks the table in its
bounds kernel before K1. Both report invalid rows with -1 output and set
`repair_error` bit `0x20` on the device.
`candidate_valid_lens` contains live **token counts**, not block counts.

Candidate contents and causal bounds may change between graph replays within
the prepared capacities. `input_buffers()["candidate_blocks"]` exposes stable
consumer storage. An aligned table of the prepared shape, dtype and device can
also be supplied to `run` during capture. Keep it alive for replay and use
storage separate from the consumer wrapper’s other buffers.
Published buffers are shared across calls; consume or copy them before the next
publisher call. Candidate selection returns request-local token indices, not
positions in the candidate table.

## User contract

Calling `FP8MQATopKWrapper` is explicit opt-in and emits `ExperimentalWarning`.
It is not chosen by automatic routing; this API accepts `backend="cutedsl"`,
not `backend="auto"`. It supports packed prefill on SM100/SM103, H4/H32/H64,
D128, TopK 512/1024/2048/4096/8192/16384, and compression ratios 1, 2 or 4. The full-domain
capacity limit is 1,048,576 keys per request after pooling; candidate consumption allows
an additional `max_chunk_size` keys in the source pool. A table produced by this
wrapper is limited to the publisher capacity. A consumer can also use an externally
supplied table over a larger source pool.

`next_n` optionally asserts an exact query-row count. `host_length_hints`
provides optional host upper bounds and failures set error bit 2. Read `error`
and `repair_error` outside capture; fast-mode or Qwen numerical violations
set bit 16 in `repair_error`. Retired modules drain at `plan`, `prepare_pool`
and `clear_pools`, except while the caller's stream is capturing. Do not call
these methods while any other thread is in global capture.

### Compiled modules

Sparse scoring shares up to 64 compiled modules across leading row counts
with the same device, column shapes, strides, dtypes and tuning parameters.
The packed native BF16 consumer also specializes on the query row count. Sparse selection and recovery share up to 128
entries keyed by device, configuration, dtypes and ranks. These caches hold
code. Layer tensors and scratch belong to the wrapper and its prepared pools.
Each sampler, filter, selector, output sort and recovery GEMM compile cache
retains at most 128 specializations. Prepared plans retain their own stages.

### Workspace and capture

Pools on the same wrapper share workspace. Serialize their calls. A captured
`run` binds the supplied Q extent: capture another graph for a different
`num_query_rows`. The live prefix can change within that extent. Keys tied at the
TopK boundary may yield different indices with the same selected score multiset.

Batched plans run K1–K4 on the caller's stream. CTAs take tiles from the
packed query grid. Each row has its own visible KV interval and candidate
storage. The public output uses request-local token indices. Candidate-block
publishers align each request's keys to eight rows. Consumers read the caller's
K pool directly when all request starts are eight-row aligned and stage an
aligned pool otherwise.
A packed publisher supports up to 65,528 query rows per request. Exceeding
this bound sets error bit 4.

### Packed prefill limits

- Each request owns a contiguous, non-overlapping segment of the K pool.
  Shared physical prefix pages must be packed into separate segments.
- Pass original-token KV prefixes. At ratio 4, requests of lengths 2387 and 67
  occupy 596 and 16 physical rows. Pack their keys and scales back to back
  with offsets `[0, 596, 612]`. For query `i` within a request, the dense MQA
  window starts at the request’s physical offset and ends at that offset plus
  `floor((KV - Q + i + 1) / ratio)`. Output indices are relative to the start.
- Performance measurements cover batch sizes through 16. Correctness tests
  also cover 17. Capacity, int32 prefixes and
  available device memory constrain larger batches. Empty requests are legal.
- A packed plan retains its batch addressing even with one active request.
  With 8192 query rows and a 64K KV context, a DS-V4.1-Flash publisher on
  B200 took about 2% longer than a single-request plan. For predominantly
  single-request steps, a separate BS=1 plan and graph avoid this overhead.
- Exhaustive selection uses physical pool capacity. A packed batch of short
  requests may therefore use threshold sampling for rows with more than K visible keys.
- The scoring workspace is sized for the plan's Q, KV and batch capacities.
  Candidate-block publishers store one block score per eight request-local
  keys. Candidate-block consumers gather from the published block list.
  Both reserve a shared alignment buffer on first pool preparation. Its size
  is 68 bytes times `num_keys + 7 * max_batch_size` rounded up to 256 rows
  before multiplying. Include it even when consumers read an aligned pool directly.
- To budget device memory, load the input pools first. On an otherwise idle
  device, record `torch.cuda.memory_allocated()` before constructing the wrapper
  and again after preparing its pools. The difference measures retained PyTorch
  allocations for that plan. Measure graph capture separately if serving uses
  graphs. Allocator reservation and peak usage are separate counters.
- Invalid prefixes or capacities (error bits 1, 2 or 4) invalidate the batch.
  A fast-mode or Qwen numerical violation (repair bit 16) invalidates the
  request. An invalid candidate list (repair bit 32) invalidates its query row.
  Invalid token outputs contain -1.

A candidate consumer reserves 8 KiB per query row for the stable int32
candidate table, including when a full aligned caller table is used directly.
Its two largest additional buffers are:

| Consumer path | Candidate storage per row | Recovery scores per row |
| --- | ---: | ---: |
| Packed native BF16 with BF16 weights | 8,224 × 4 bytes | 16,384 × 2 bytes |
| Typed | 4,096 × 8 bytes | 16,384 × sizeof(score dtype) |

At 32,768 rows these two buffers together occupy about 2 GiB in the packed
path and 3 GiB in the typed FP32 path. The staging table adds 256 MiB.
These figures exclude samples, outputs, other scratch and allocator overhead.

## Publication workspace and bounds

The raw publisher limits its output to 65,535 query rows. The wrapper additionally
requires an H32 query capacity divisible by eight, so the maximum aligned
request workspace holds 65,528 rows.
Live query counts may be smaller than that prepared capacity.
Block scores occupy `Q * ceil(N / 256) * 32 * sizeof(effective_logits_dtype)` bytes
(the key dimension is padded to 256)
in addition to the candidate/recovery arena and other metadata. For Q=8192
and N=1,048,576 this is 4 GiB with FP32 or 2 GiB with FP16/BF16. The engine's
`workspace` tensor alone is not a total-memory or peak-memory measurement.
The block scores remain live through K3 block selection and are allocated
separately from the token candidate arena.

Candidate validation status is sticky across layers in a step: `repair_error`
bit 0x20 is cleared by `plan()`, not by preparing another pool. Pool warmup
uses inactive candidate bounds and does not validate a stale candidate table.
Model tuning uses prepared capacity so launch templates remain fixed during
CUDA Graph replay; a short live step may therefore use a large-capacity template.

## Experimental low-level pooled selection and paged recovery

Separate from `FP8MQATopKWrapper` (which serves continuous K prefill only), two
internal experimental CuTe DSL entry points support pooled candidate arenas and
paged-KV decode recovery:

- `compile_pooled_selector` (`kernels/selective_topk/prefill/pooled_selection.py`):
  selects exact TopK from pooled 1/2/4/8-segment candidate arenas with
  multiple-of-4 `k`, `qblock in [1, 32]`, pooled token IDs `< 2**20`, and
  optional request-level recovery queueing (`request_recovery=True`, `qblock=1`).
- `FP8PrefillMQALogitsKernel.paged` (`kernels/selective_topk/prefill/fp8_queue_recovery.py`):
  direct FP8 recovery kernel (`mode="recover"`, `paged_kv=True`,
  `page_size in (32, 64, 128)`, `block_kv=128`, `next_n >= 1`)
  accepting a `(block_table, lengths, marks)` or chained 4-tuple
  `(block_table, lengths, marks, (row_queue, reset_counts))` metadata argument
  that retires queue headers, cleanup tickets, claim marks, and counts in-kernel
  across CUDA Graph replays.

See `tests/experimental/attn_scores/test_selective_selector_recovery.py` for
runnable examples of both paths.
