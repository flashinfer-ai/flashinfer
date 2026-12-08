# Cake FP8 MLA paged decode on Rubin (SM107)

Experimental backend for absorbed multi-head latent attention decode over
an FP8 (E4M3) paged latent cache on R200 (compute capability 10.7): E4M3
query and cache, an FP16 softmax of FP32-centred scores, E4M3 or BF16
output and the base-2 log-sum-exp. It is the `backend="cake"` route of
`flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla` on SM107 for an E4M3
query and cache with `use_fp16_softmax=True`. The NVFP4 cache takes
`flashinfer.mla.cake_mla_nvfp4_paged_decode`, whose SM107 route is
`flashinfer.experimental.cake_rubin_mla_nvfp4_decode`.

Both the route and the backend are experimental: no compatibility
guarantee. The backend does not take part in automatic backend selection or
autotuning. FlashInfer's JIT builds each program on its first call.
**Toolkit requirement: CUDA 13.4 or newer** (the decode runs in the
oversized shared-memory mode).

## Use

```python
import math

import torch
import flashinfer

batch, q_len, heads, page, max_seq_len = 32, 2, 128, 64, 4096
pages_per_request = max_seq_len // page
num_pages = batch * pages_per_request
sm_scale = 1.0 / math.sqrt(128 + 64)  # qk_nope_head_dim + qk_rope_head_dim
query = torch.randn(batch, q_len, heads, 576, device="cuda").to(torch.float8_e4m3fn)
kv_cache = torch.randn(num_pages, page, 576, device="cuda").to(torch.float8_e4m3fn)
block_tables = (
    torch.randperm(num_pages, device="cuda", dtype=torch.int32)
    .view(batch, pages_per_request)
)
seq_lens = torch.randint(q_len, max_seq_len + 1, (batch,), device="cuda", dtype=torch.int32)
workspace = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")  # zero on first use
out = flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla(
    query, kv_cache, workspace,
    qk_nope_head_dim=128, kv_lora_rank=512, qk_rope_head_dim=64,
    block_tables=block_tables, seq_lens=seq_lens, max_seq_len=max_seq_len,
    bmm1_scale=sm_scale, bmm2_scale=1.0,
    backend="cake", use_fp16_softmax=True,
)
```

Pass an `out` of dtype `torch.float8_e4m3fn` for E4M3 output; the default
output is BF16.

## Contract

| Tensor | Shape | dtype |
| --- | --- | --- |
| `query` | `[batch, q_len, num_heads, kv_lora_rank + 64]` | float8_e4m3fn |
| `kv_cache` | `[num_pages, page_size, kv_lora_rank + 64]` or `[num_pages, 1, page_size, ...]` | float8_e4m3fn |
| `block_tables` | `[batch, max_pages_per_seq]`, contiguous, at least one column | int32 |
| `seq_lens` | `[batch]`, contiguous | int32 |
| `out` | `[batch, q_len, num_heads, kv_lora_rank]`, contiguous, 32-byte aligned, at most 2^31 bytes | bfloat16 or float8_e4m3fn |
| `lse` (optional) | `[batch, q_len, num_heads]`, contiguous | float32 |

| kv_lora_rank | page_size | num_heads | q_len | out |
| --- | --- | --- | --- | --- |
| 512 | 32, 64 | 1, 2, 4, ..., 128 | any | bfloat16, float8_e4m3fn |
| 256 | 64 | 1, 2, 4, ..., 128 | any | bfloat16 |
| 512 | 128 | 128 | 1 | float8_e4m3fn, through the prepared runner with `seq_lens_host` (below) |

* Token `s` of `q_len` sees the first `seq_len - (q_len - 1) + s` keys of
  its request (bottom-right causal). With `t = bmm1_scale * q . k`, the
  output is `softmax(t) @ V * bmm2_scale` with V the latent part of each key.
* Every tensor, the workspace included, is on the query's device. The
  query and cache rows are read in place: their last axis must be contiguous,
  their start and their row and page strides 16-byte aligned, and the
  query's batch, token and head axes must flatten to one row axis. Each
  check is made before the launch, so a refused call launches nothing.
* A request reads its first page even at length 0, so `block_tables` needs a
  column whenever the batch is not empty.
* `max_seq_len` must bound every `seq_lens` entry, and may be below `q_len`:
  the plan gives every request at least `max(max_seq_len, q_len)` keys, and
  the kernel stops each part of the plan at its request's last key, read
  from `seq_lens` on the device. A token that sees no key gets an output of
  0 and an LSE of -inf.
* `bmm1_scale` and `bmm2_scale` are host floats: `bmm1_scale * log2(e)` in
  [2^-14, 65504], `bmm2_scale` a finite FP32 number (at most
  3.4028234663852886e38 in magnitude). The route refuses sinks,
  skip-softmax, sparse top-k, packed variable-length queries
  (`cum_seq_lens_q`), decode context parallelism, separate K / V page
  tables, `enable_pdl=True` and a query, cache or `out` the table above
  does not list, naming the reason.
* `return_lse=True` returns the LSE in base 2, or in natural-log units with
  `return_lse_base="basee"`.

## FP16 softmax

The kernel multiplies each raw score `q . k` (of the E4M3 values) by
`bmm1_scale * log2(e)` and subtracts the scaled row maximum, in one FP32
FMA. Only then does it round to FP16 and exponentiate in FP16. Every
exponent is at most 0, so no score of E4M3 inputs overflows, however large.
`bmm1_scale * log2(e)` is refused outside the normal FP16 range, the range
the decode is tested over. Far below it, a masked key's weight would not
reach zero.

An item cut over several clusters stores each part's output, times
`bmm2_scale`, in FP16. A part's output is at most 2 * 448 in magnitude (P is
E4M3, the row sum adds its FP16 values), and parts of opposite signs can
overflow where their sum would not. So a call with `|bmm2_scale| > 64`, of
either output dtype, is planned with every item whole, and its output is the
one-part result.

## Plan, workspace and CUDA graphs

The decode runs persistent 2-CTA clusters, as many as the device holds at
once, over a host plan: each cluster takes runs of 128-key tiles of work
items, and a work item holds the heads of `128 / num_heads` consecutive
query tokens of one request. An item cut over several clusters is merged
inside the kernel, so the decode is one launch. The `backend="cake"` route
adds one elementwise kernel when `return_lse_base="basee"` asks for a
natural-log `lse`: the decode writes base 2, and the route converts it. The
plan depends only on host values (batch, `q_len`, heads, `kv_lora_rank`,
`max_seq_len` and the device), so a call reads no device value and
synchronizes nothing. The plan is made at a bound of `max_seq_len`: its
power of two for a large call (at least 12 work items per cluster, below),
else the coarsest bound found no slower than `max_seq_len` itself. Each plan
is uploaded once per process and kept, one per bound: a large call keeps one
per power of two, a smaller one a few hundred small plans at most. Capture a
graph only after one call of its bound has run. The route also keeps what its
checks and choices found for a call's tensor shapes, strides, dtypes, devices
and scales. A later call of them checks only its data pointers and
`max_seq_len`, and launches.

A large call (at least 12 work items per cluster) with bfloat16 output, a
32- or 64-key page and `kv_lora_rank` 512 runs a dealt program instead: every
item whole, and each cluster takes its next item from a ticket counter in
the workspace as it frees up, so the work balances on the device lengths.

The workspace's first bytes hold the merge flags of split items and the
dealt programs' ticket counter. The kernel leaves them zero, so allocate the
workspace zeroed, keep those bytes for this decode, and run one call at a
time per workspace.

`flashinfer.mla.prepare_cake_mla_fp8_paged_decode(...)`, an experimental
API, returns a launch-only runner for repeated calls with fixed bindings. It takes the
host copy of the lengths (`seq_lens_host`) to plan the actual lengths
instead of `max_seq_len`. The page-size-128 program needs it: it takes no
part of a plan that lies past a request's last key.

## Files

`cake_backend.py` is the host plan, the workspace carve, the program
choice, the route's call and the prepared runner. The programs are the
generated constants of `flashinfer/jit/cake_rubin_mla_fp8_decode.py`, whose
sources are under `csrc/cake_rubin_mla_fp8_decode/`: a device unit per
program, the device header the units share, and the bindings: one per page
size of the grouped decode, which each program selects by its compile
definitions, and the page-128 program's own. These are generated;
regenerate them rather than editing them by hand. Tests:
`tests/experimental/test_cake_rubin_mla_fp8_decode.py`.
