# Experimental MQA TopK

`FP8MQATopKWrapper` accepts contiguous K and scales for selective prefill.
It uses `backend="cutedsl"`, the only supported backend.

Selective prefill accepts
H4/H32/H64, D128, TopK 512/1024/2048/4096/8192/16384, compression ratio 1 or
4, and FP8,
MXFP8 or MXFP4 inputs. Selective prefill supports a single request and at most
1,048,576 keys after pooling; decode is unsupported. Q capacity must be a
multiple of 64, 8 or 4 for H4, H32 or H64 respectively. Output indices are
request-local and padded with -1; their order is unspecified.

FP8 uses E4M3FN Q/K and FP32 per-key scales. MXFP8 uses E4M3FN Q/K and
UE8M0 scales per 32 elements. MXFP4 packs two values per byte and uses the
same scale granularity. For block-scaled input, pass Q scales as uint8[R,H,4]
or packed int32[R,H], and K scales as uint8[N,4]. Block-scaled K storage has
a multiple of 256 rows; the plan describes the live extent. FP16, BF16 and
FP32 logits storage and FP32 or BF16 weights are supported by selective.
`native_bf16` and `native_fp16` select native head accumulation and require
matching logits storage. The selective default is `relu_fast` for FP8 and
MXFP4, and `relu_strict` for MXFP8. MXFP8 rejects `relu_fast`.

TopK above 2048 has no named model policy. On the H64 FP8 path it is routed by
the physical key count N of the wrapper (`num_keys`):

- N <= 2 TopK + 4096 with FP32 logits: the filter stores dense FP32 scores and
  `top_k_varlen` selects exactly. With TopK a large fraction of the keys a
  sampled threshold prunes little, so this route skips sampling, candidate
  records and recovery, and holds one FP32 score per (query row, key) instead
  of the candidate arena.
- longer contexts, and half-precision logits: the sampled chain. Outside the
  native half-precision math modes, rows barely wider than TopK are selected
  in place instead of through recovery.

H4/H32 and block-scaled inputs run the generic sampled chain for these TopK
values. They are exact but not tuned. Measured on B200 with FP8 inputs and
TopK 8192, relative to `fp8_paged_mqa_logits` followed by `top_k_varlen`:
H32 is about 0.9x at N = 2 TopK and ahead from about 4 TopK keys; H4 stays
behind (0.5x at N = 2 TopK, 0.7x at N = 8 TopK), so prefer the full route for
H4 at these TopK values.

`model_config` may select a named model policy. Its shape must match the
wrapper configuration. Qwen's fixed-weight and unit-scale numerical contract
applies only when `model_config="Qwen3.8-Flash-Next"` is explicitly supplied.
Other inputs with the same shape retain the general numerical contract.

Construct the wrapper outside CUDA graph capture, plan each step and prepare
every layer pool before capture. Calls sharing a wrapper must be serialized;
the caller owns its graphs and keeps their inputs alive. Selective trace export is unsupported.

`return_logits=True` (H64 MXFP8 without a DS-V4 policy) makes the engine also
publish, per run, the score of every returned index and each query's valid
length; read `logits` (`logits_dtype`, -inf padded, aligned with the indices)
and `valid_lengths` after `run`. The selector and the recovery stage store the
score next to each index they emit, so no key is scored twice. Queries that see
at most TopK keys are the exception: no stage scores their keys, so in this
mode the selector sends them through recovery, which emits them from its dense
scores. Measured on B200 with 1,024 queries and 38K-98K visible keys, the
option adds 0.00-0.02 ms to a 0.5-0.9 ms run.

`ordered=True` adds a stage that writes each query's indices in ascending order
(scores move with them, the -1 padding goes last) and publishes
`valid_lengths`. It ranks the selected indices with a bitmap over the keys, so
it works for every configuration with at most 524,288 stored keys and costs
about 0.03 ms at TopK 2048 and 0.11 ms at TopK 8192 for 1,024 queries.
`paired_head_sum=True` (H64 MXFP4/MXFP8, `relu_strict`) reduces the four FP32 head
chains as `(c0+c2)+(c1+c3)`, the order of cuDNN DSA's dense MXFP8 indexer
scores. With `return_logits`, `ordered` and `paired_head_sum` the output is the
(indices, lengths, logits) triple of that reference, up to which of several
keys tied at the cutoff score is kept.

The selective tests cover independent selection oracles, supported encodings,
padded capacity, planning, graph replay and lifetime behavior.

## User contract

Calling `FP8MQATopKWrapper` is explicit opt-in and emits `ExperimentalWarning`.
It is not chosen by automatic routing; this API accepts `backend="cutedsl"`,
not `backend="auto"`. It supports batch-1 prefill on SM100/SM103, H4/H32/H64,
D128, TopK 512/1024/2048/4096/8192/16384, and compression ratios 1 or 4. The
capacity limit
is 1,048,576 keys after pooling.

`next_n` optionally asserts an exact query-row count. `host_length_hints`
provides optional host upper bounds and failures set error bit 2. Read `error`
and `repair_error` outside capture; fast-mode or Qwen numerical violations
set bit 16 in `repair_error`. Retired modules drain at `plan`, `prepare_pool`
and `clear_pools`, except while the caller's stream is capturing. Do not call
these methods while any other thread is in global capture.
