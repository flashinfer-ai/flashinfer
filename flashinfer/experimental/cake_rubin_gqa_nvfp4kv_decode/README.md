# Cake NVFP4-KV paged GQA decode on Rubin (SM107)

Experimental backend for paged GQA decode of an FP8 (E4M3) query over an
NVFP4 K / V cache on R200 (compute capability 10.7): E2M1 codes with an E4M3
scale per 16 values, one query token per request, head dimension 128, E4M3
or BF16 output. It is the `backend="cake"` route of
`flashinfer.decode.trtllm_batch_decode_with_kv_cache` on SM107 for an E4M3
query and an NVFP4 cache (`kv_cache_sf`).

Both the route and the backend are experimental: no compatibility
guarantee. The backend does not take part in automatic backend selection or
autotuning. Its libraries are loaded prebuilt from `aot/` when the package
ships them and JIT-built by FlashInfer from `build.json` otherwise.

## Use

```python
import torch
import flashinfer

kv_cache, kv_cache_sf, k_scale, v_scale = flashinfer.nvfp4_quantize_paged_kv_cache(
    k_cache_bf16, v_cache_bf16, kv_layout="HND"
)
workspace = torch.empty(128 << 20, dtype=torch.uint8, device="cuda")
counters = torch.zeros(batch * num_kv_heads * 4, dtype=torch.uint8, device="cuda")
out = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
    query_fp8, kv_cache, workspace, block_tables, seq_lens, max_seq_len,
    bmm1_scale=q_scale * k_scale / 128**0.5, bmm2_scale=v_scale,
    kv_cache_sf=kv_cache_sf, out_dtype=torch.float8_e4m3fn,
    multi_ctas_kv_counter_buffer=counters, backend="cake",
)
```

Pass `out_dtype=torch.bfloat16` (or a BF16 `out`) for BF16 output.

## Contract

| Tensor | Shape | dtype |
| --- | --- | --- |
| `query` | `[batch, num_qo_heads, 128]`, rows of any stride | float8_e4m3fn |
| K / V codes | `[num_pages, num_kv_heads, page_size, 64]`, two tensors, dense | uint8 |
| K / V scales (`kv_cache_sf`) | `[num_pages, num_kv_heads, page_size, 8]`, dense; V's in the 4-token interleave | float8_e4m3fn |
| `block_tables` | `[batch, max_pages_per_seq]`, contiguous | int32 |
| `seq_lens` | `[batch]`, contiguous | int32 |
| `out` | `[batch, num_qo_heads, 128]`, contiguous | float8_e4m3fn or bfloat16 |

| page_size | query heads per KV head | q_len_per_req | out |
| --- | --- | --- | --- |
| 16, 32, 64 | 1 to 16 | 1 | float8_e4m3fn, bfloat16 |

* With `t = bmm1_scale * q . k` over the request's keys, the output is
  `softmax(t) @ V * bmm2_scale`. `bmm1_scale` holds the softmax scale and
  the query's and K's tensor scales; `bmm2_scale` V's over the output's.
* The cache is the `HND` layout and scale order of
  `flashinfer.nvfp4_quantize_paged_kv_cache`. An `NHD` cache is made `HND`
  by the public API before any backend.
* `bmm1_scale` and `bmm2_scale` are host floats. The route refuses device
  scale tensors, `bmm1_scale_log2`, sinks, a sliding window that binds below
  `max_seq_len`, a mask, skip-softmax, block sparsity, separate K / V page
  tables, more than one query token per request, NVFP4 output and LSE.
* `enable_pdl` is ignored: the decode launches without programmatic
  dependent launch.

## Work and buffers

A work item is one KV head of one request, or one split of its 128-key
blocks: when the batch leaves SMs idle, each request's blocks split over up
to one wave of the SMs (at least two blocks a split), and the last split to
finish merges the others. The plan reads host values only (the batch, the
heads, `max_seq_len`, the SM count), so a call reads no device value and
can be captured in a CUDA graph. The grid is `min(work items, SMs)`
persistent CTAs.

A split launch keeps the splits' partials in `workspace_buffer`
(`cake_backend.workspace_bytes`) and one int32 counter per (request, KV
head) in `multi_ctas_kv_counter_buffer` (`cake_backend.counter_bytes`),
which must be zero when allocated; the kernel leaves it zero. Without a
counter buffer, a split launch allocates a fresh zeroed one, as the
`trtllm-gen` backend does. Never run two calls concurrently on one
workspace or counter buffer.

## Backend API

`cake_backend.paged_decode(query, k_codes, v_codes, k_scales, v_scales,
block_tables, seq_lens, max_seq_len, *, bmm1_scale, bmm2_scale, out,
workspace, counters)` launches the decode on caller-owned tensors and
allocates nothing. `cake_backend.plan` returns the split plan of a launch.
