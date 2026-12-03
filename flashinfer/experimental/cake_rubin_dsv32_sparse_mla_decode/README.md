# Cake DeepSeek-V3.2 sparse MLA decode on Rubin (SM107)

Experimental backend for the DeepSeek-V3.2 static sparse MLA decode on R200
(compute capability 10.7): 128 query heads, an E4M3 or BF16 query and paged
latent cache, int32 top-k indices and BF16 output. It is the
`backend="cake"` route of
`flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla` on SM107 when
`sparse_mla_top_k > 0`.

Both the route and the backend are experimental: no compatibility
guarantee. The backend does not take part in automatic backend selection or
autotuning. Its libraries are loaded prebuilt from `aot/` when the package
ships them and JIT-built by FlashInfer from `build.json` otherwise.
**Toolkit requirement: CUDA 13.4 or newer** (the BF16 programs run in the
oversized shared-memory mode).

## Use

```python
import torch
import flashinfer

batch, q_len, top_k, page = 32, 2, 2048, 64
query = torch.randn(batch, q_len, 128, 576, device="cuda").to(torch.float8_e4m3fn)
kv_cache = torch.randn(num_pages, 1, page, 576, device="cuda").to(torch.float8_e4m3fn)
# indices[b, q, i]: a row of the flattened cache, page * page_size + offset
indices = ...  # int32 [batch, q_len, top_k]
workspace = torch.empty(128 << 20, dtype=torch.uint8, device="cuda")
out = flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla(
    query, kv_cache, workspace,
    qk_nope_head_dim=128, kv_lora_rank=512, qk_rope_head_dim=64,
    block_tables=indices, seq_lens=seq_lens, max_seq_len=max_seq_len,
    sparse_mla_top_k=top_k, bmm1_scale=sm_scale, bmm2_scale=1.0,
    backend="cake",
)
```

## Contract

| Tensor | Shape | dtype |
| --- | --- | --- |
| `query` | `[batch, q_len, 128, 576]`, contiguous | float8_e4m3fn or bfloat16 |
| `kv_cache` | `[num_pages, page_size, 576]` or `[num_pages, 1, page_size, 576]`, contiguous | the query's |
| `block_tables` | `[batch, q_len, sparse_mla_top_k]`, contiguous, 16-byte aligned | int32 |
| `seq_lens` | `[batch]`, contiguous | int32 |
| `out` | `[batch, q_len, 128, 512]`, contiguous, 32-byte aligned | bfloat16 |
| `workspace_buffer` | any size and shape, contiguous, 16-byte aligned | int8 or uint8 |

* Token `q` of request `b` attends the first
  `min(seq_lens[b] - (q_len - 1 - q), sparse_mla_top_k)` entries of its
  index list, as trtllm-gen's sparse MLA does. The entries after them are
  gathered with a zero weight. Each must be -1, an out-of-range row that
  reads as zeros, or name a row of finite values: a NaN or Inf there
  reaches the output. A token that attends no entry gets zeros, and a call
  with no token returns `out` untouched.
* With `t = bmm1_scale * q . k` over the 576 dims, the output is
  `softmax(t) @ V` with V the first 512 dims of each row. The softmax runs
  in FP32; each probability is rounded to the operand dtype (E4M3 or BF16)
  before the PV product, which accumulates in FP32.
* `sparse_mla_top_k` is a positive multiple of 4, and `max_seq_len` bounds
  every `seq_lens` entry.
* The page size is free: the indices address rows of the flattened cache.

The route refuses with a `ValueError` naming the reason: a head count other
than 128, `kv_lora_rank` / `qk_rope_head_dim` other than 512 / 64, other
dtypes, packed variable-length queries (`cum_seq_lens_q`), the LSE
(`return_lse`, `lse`), `sinks`, skip-softmax, `use_fp16_softmax=True`,
tensor scales, `bmm2_scale != 1`, `sparse_mla_top_k_lens`,
`uses_shared_paged_kv_idx=False` and decode context parallelism.

## Programs and plan

Each call runs one decode program and, after a plan that splits tokens over
clusters, the split merge. The plan reads host-known values only: the
dtype, `batch * q_len`, `ceil(min(sparse_mla_top_k, max_seq_len) / 128)`,
the SM count, the cluster capacity of the in-cluster merge programs and the
workspace size (`cake_backend.route`).

| Program | dtype | Taken when |
| --- | --- | --- |
| split, in-cluster merge of 8 or 2 splits | E4M3 (8, 2), BF16 (8) | every token splits into 8-9 (or 2-3) and the clusters fit one wave |
| split, whole or split tokens | E4M3 | tokens fit one wave of CTA pairs |
| persistent (cluster launch control) | E4M3, BF16 | otherwise |
| split merge | - | after a plan with split tokens |

The split partials live in `workspace_buffer` from its first 32-byte
boundary (`cake_backend.workspace_bytes` counts the padding); a split plan
that does not fit runs every token whole. A call allocates no device memory
and synchronizes nothing.
The tensor maps are encoded from the caller's tensors at each launch, so a
captured CUDA graph replays the addresses it captured. Run the first call
of each shape outside graph capture: it loads the programs and, where an
in-cluster merge may run, queries its occupancy.

`enable_pdl` (default: on where the device supports it) sets the decode's
programmatic-dependent launch; the merge always launches with it, and
every program waits for its predecessor before reading an input.

## Files

`cake_jit.py` is the registry (`MODULES`) and loader glue, `cake_backend.py`
the host plan and launch sequence, `build.json` and `cake_build.py` the build
manifest and its loader, `csrc/` the device, binding and occupancy units.
The device sources and bindings are generated; regenerate them rather than
editing them by hand.
