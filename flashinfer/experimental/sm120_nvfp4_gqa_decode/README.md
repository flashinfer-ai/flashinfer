# Experimental SM120 NVFP4 GQA decode

`trtllm_batch_decode_with_kv_cache(..., backend="sm120_cute")` runs decode attention with a BF16
query over a page-interleaved NVFP4 KV cache on SM120. It targets speculative decoding with long
contexts, where one step reads gigabytes of cache: every request brings a block of 1 to 16 query
tokens, and requests have different lengths.

**The backend is experimental; the API is stable.** Naming the backend is the opt-in and emits an
`ExperimentalWarning` once. There is no feature gate to set. `backend="auto"`, autotuning and
trace-apply never select it, also with `FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1`. It is
JIT-only and is not registered for AOT.

Owner: @emcthye. Tracking issue: #11413.

```python
from flashinfer.decode import trtllm_batch_decode_with_kv_cache
from flashinfer.experimental.sm120_nvfp4_gqa_decode import page_pool_views, workspace_size

kv_cache, kv_cache_sf = page_pool_views(pool)  # pool: uint8 [num_pages, 18432], no copy
workspace = torch.empty(workspace_size(q_len, "cuda"), dtype=torch.uint8, device="cuda")
out = trtllm_batch_decode_with_kv_cache(
    query, kv_cache, workspace, block_tables, seq_lens, max_seq_len,
    bmm1_scale=128**-0.5, bmm2_scale=1.0, kv_layout="NHD", q_len_per_req=q_len,
    kv_cache_sf=kv_cache_sf, backend="sm120_cute",
)
```

A runnable version is `examples/experimental/sm120_nvfp4_gqa_decode.py`. The backend needs
`nvidia-cutlass-dsl`, which `pip install flashinfer-python[cu13]` brings in.

## Contract

| Item | Supported |
| --- | --- |
| GPU | SM120, any SM count; validated on RTX PRO 6000 Blackwell Server Edition (188 SMs) |
| Heads | 32 query heads, 2 KV heads, head size 128 |
| Query | BF16 `[batch * q_len, 32, 128]`, `q_len` 1 to 16 (the same for every request), batch 1 to 256 |
| KV cache | NHD NVFP4 with E4M3 scales, pages of 64 tokens, in the layout below, 16-byte aligned |
| `block_tables` | 32-bit integers `[batch, max_pages]`, `max_pages` below 2^25 and fewer than 2^29 entries in total; entries past a request's last page are not used |
| `seq_lens` | 32-bit integers `[batch]`, counting the block's own `q_len` tokens; 0 skips the request |
| `max_seq_len`, `enable_pdl`, `length_aware_schedule`, `multi_ctas_kv_counter_buffer` | accepted and not used |
| Mask | causal inside the block, built in: query token `j` sees keys `0 .. seq_len - q_len + j`. Pass `mask=None` |
| Scales | `bmm1_scale=128**-0.5`, `bmm2_scale=1.0`, as Python numbers |
| Output | BF16, written to `out` if given (contiguous, 16-byte aligned) |

Each page is 18,432 bytes with four dense parts:

| Bytes | Part | Shape |
| --- | --- | --- |
| 0 to 8191 | K data | `[64 tokens, 2 KV heads, 64 bytes]`, low nibble first |
| 8192 to 9215 | K scales | `[64, 2, 8]` E4M3, one per 16 values |
| 9216 to 17407 | V data | as K data |
| 17408 to 18431 | V scales | as K scales |

The backend checks its arguments before it launches a kernel, raises an error for anything it does not
support, and never falls back to another backend. Not supported: sliding windows, attention sinks,
custom masks, skip-softmax, LSE output, varying query lengths, FP8 or BF16 caches, and separate K and V
buffers. The output is not differentiable: a query that requires a gradient is accepted without an
error, and no gradient flows back to it.

It cannot check these points, because the values are on the device or belong to other calls:

- **Lengths.** Every length must be 0 or satisfy `q_len <= seq_lens[b] <= 64 * max_pages`. A shorter
  one can give NaN. A longer one reads past the request's row of `block_tables`, which gives wrong
  results or a memory fault.
- **Page ids.** Every entry of `block_tables` that a length reaches must be a page of the pool.
- **Skipped requests.** The output of a request of length 0 is not written. Without `out`, those rows
  are uninitialized memory.
- **The workspace.** It holds partial results. Calls that may overlap need separate workspaces, also
  when two host threads use one stream.

Lengths, block tables and page contents are read on the device, so a captured CUDA graph follows new
values in the same buffers. The first call for a `q_len` compiles the kernels (a few seconds; cached
on disk), so make one call before capturing a graph. `out` may be `query` itself, but must not
overlap any other argument.

## How it works

1. The split kernel launches one CTA per SM. The pages of all (request, KV head) pairs form one
   line, and each CTA computes its equal share of it from `seq_lens`, so requests of unequal length
   keep all SMs busy.
2. In a CTA, TMA fetches the raw 4-bit pages two pages ahead. Warps with less to multiply unpack
   the values and their scales to BF16, which is exact, while the others compute scores and outputs
   with tensor-core BF16 multiplies and an online softmax.
3. A pair that lies in one share is written directly to `out`. For a pair cut across shares, each
   CTA writes a partial output with its row maxima and sums, and the merge kernel combines them.
   With few requests, the merge spreads each pair's 16 rows over up to 16 CTAs, and the threads this
   frees in a CTA share the parts of a row. Threads with up to 16 parts read each one once and keep
   it in registers. With more parts they read the row maxima first and everything in a second pass.
4. The merge kernel launches while the split kernel runs (programmatic dependent launch), and waits
   for its end before it reads any partial output.

Two backends in this repository use the same ideas on other GPUs. The `cake` kernels in
`csrc/cake_fmha_super_nvfp4` (`sm_100a`, FP8 query, NVFP4 cache in 128-token HND pages) read each page
once for a group of up to 8 query tokens, give every SM an equal range of pages, and combine cut requests
in a small second kernel. `balanced_gqa_decode` also balances the work on the device, in chunks that thread
blocks claim from a counter, and shares page reads for 3 to 8 query tokens, for a BF16 cache on SM100 and
SM103.

The unpack schedule depends on `q_len` (`SPLIT_CONFIGS` in `kernel.py`).

## Accuracy

The arithmetic is BF16 multiplies with FP32 accumulation, like the XQA backend. Results repeat bit
for bit. The tests compare with an FP32 reference in PyTorch, for every `q_len`, with unequal
lengths, shuffled pages and poisoned unused entries. The largest relative L2 error of one request's
output is 0.0009 where a few keys hold the weight and 0.0025 where many share it, against 0.0013 and
0.0043 for XQA on the same inputs.

- A NaN scale in the cache gives NaN in the output.
- Scores (query times key, before scaling) above about 10^5 lose accuracy, and above about 10^10 they
  can give NaN. XQA computes the softmax with the same formula and has such a limit too.

```bash
pytest -q tests/experimental/test_sm120_nvfp4_gqa_decode.py
```

## Performance

Median GPU time of one call in microseconds, from `benchmarks/bench_sm120_nvfp4_gqa_decode.py` on an
RTX PRO 6000 Blackwell Server Edition (driver 620.85.02, CUDA 13.2, `nvidia-cutlass-dsl` 4.8.0), SM
clock locked at 2,250 MHz (it read 2,212 to 2,242 MHz during the runs), 100 calls timed with CUPTI
(`cupti-python` 13.2.0). Each number is the mean of the medians of two runs, except for one request of
8,192 tokens, where it is the median of ten. "NHD" and "HND" are the cache layouts given to XQA; FA2
and `sm120_cute` read the NHD pages. The L2 cache is flushed before each call. All four apply the causal
mask inside the block of query tokens. FA2's planning on the host is not timed, which favors it. "Best
existing / this" above 1 means this backend is faster than the fastest of the other three.

51 requests of 190,000 tokens:

| Query tokens | XQA, NHD | XQA, HND | FA2 | `sm120_cute` | Best existing / this |
|---:|---:|---:|---:|---:|---:|
| 1 | 2,380.1 | 2,086.0 | 2,099.2 | 1,965.4 | 1.06× |
| 4 | 5,308.5 | 5,075.4 | 3,091.1 | 2,439.4 | 1.27× |
| 6 | 5,305.7 | 5,084.2 | 5,079.5 | 3,001.3 | 1.69× |
| 8 | 7,814.5 | 7,579.3 | 5,086.3 | 3,912.4 | 1.30× |
| 16 | 12,933.0 | 12,618.9 | 15,073.9 | 7,212.0 | 1.75× |

With lengths spread evenly from 47,500 to 190,000 tokens (`--spread 0.75`), 51 requests and 6 query
tokens take 1,903.9 µs, against 3,876.8 for XQA (NHD), 3,775.9 for XQA (HND) and 2,962.5 for FA2
(1.56× over the best). With 1 query token it is level with FA2: 1,233.6 against 1,244.4 µs. Without the
clock lock, the case with 6 query tokens above takes 2,945.6 µs, 1.60× over the best.

Use it for large caches with several query tokens. It is slower than the existing backends for small
caches. With 6 query tokens it is faster in six of the eight smaller cases below, 3% slower than FA2 for
4 requests of 8,192 tokens, and 17% slower for one request of 8,192. With 1 query token it is faster
with 51 requests and with one request of at least 32,000 tokens, and slower in the other five. Its time
for one request of 8,192 tokens and 1 query token is unsteady: 13.1 to 15.6 µs over the ten runs, against
11.4 to 11.5 for FA2.

| Requests × tokens each | Query tokens | XQA, NHD | XQA, HND | FA2 | `sm120_cute` | Best existing / this |
|---|---:|---:|---:|---:|---:|---:|
| 51 × 32,000 | 1 | 412.8 | 359.9 | 356.8 | 342.6 | 1.04× |
| 51 × 32,000 | 6 | 930.7 | 891.0 | 887.8 | 554.3 | 1.60× |
| 16 × 32,000 | 1 | 112.8 | 107.4 | 117.5 | 114.8 | 0.94× |
| 16 × 32,000 | 6 | 314.1 | 299.0 | 263.6 | 198.1 | 1.33× |
| 4 × 32,000 | 1 | 36.4 | 35.3 | 39.2 | 38.6 | 0.91× |
| 4 × 32,000 | 6 | 94.6 | 91.0 | 75.0 | 63.3 | 1.18× |
| 1 × 190,000 | 1 | 59.2 | 57.0 | 53.6 | 51.1 | 1.05× |
| 1 × 190,000 | 6 | 155.6 | 151.1 | 104.4 | 85.0 | 1.23× |
| 1 × 32,000 | 1 | 27.2 | 26.1 | 21.2 | 17.6 | 1.21× |
| 1 × 32,000 | 6 | 56.5 | 55.7 | 29.6 | 27.7 | 1.07× |
| 16 × 8,192 | 1 | 36.0 | 34.0 | 38.9 | 40.2 | 0.84× |
| 16 × 8,192 | 6 | 101.9 | 96.0 | 82.7 | 68.3 | 1.21× |
| 4 × 8,192 | 1 | 17.4 | 16.6 | 19.5 | 19.5 | 0.85× |
| 4 × 8,192 | 6 | 44.8 | 43.3 | 28.2 | 29.1 | 0.97× |
| 1 × 8,192 | 1 | 13.7 | 13.4 | 11.4 | 13.9 | 0.82× |
| 1 × 8,192 | 6 | 28.9 | 28.4 | 16.4 | 19.2 | 0.85× |

## Graduation

Target release: 0.8.0, with a first review four weeks after admission. Open before graduation:

- support `trtllm-gen`-style separate K and V buffers, or agree on the page-interleaved layout as a
  documented cache format;
- cover other head counts and head sizes;
- validate on another SM120 SKU;
- decide on routing by number of requests and cache size, since small caches are faster on the
  existing backends.
