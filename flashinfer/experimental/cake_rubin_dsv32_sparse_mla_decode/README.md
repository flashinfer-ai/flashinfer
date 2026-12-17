# Cake DeepSeek-V3.2 sparse MLA decode on Rubin (SM107)

Experimental backend for the DeepSeek-V3.2 static sparse MLA decode on R200
(compute capability 10.7): 128 query heads, an E4M3 or BF16 query and paged
latent cache, int32 top-k indices and BF16 output. It is the
`backend="cake"` route of
`flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla` on SM107 when
`sparse_mla_top_k > 0`.

Both the route and the backend are experimental: no compatibility
guarantee. The backend does not take part in automatic backend selection or
autotuning. FlashInfer's JIT builds each program on its first call.
**Toolkit requirement: CUDA 13.4 or newer for BF16** (the BF16 programs run
in the oversized shared-memory mode). A BF16 call on an older toolkit raises
`ValueError`.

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
out = torch.empty(batch, q_len, 128, 512, dtype=torch.bfloat16, device="cuda")
flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla(
    query, kv_cache, workspace,
    qk_nope_head_dim=128, kv_lora_rank=512, qk_rope_head_dim=64,
    block_tables=indices, seq_lens=seq_lens, max_seq_len=max_seq_len,
    sparse_mla_top_k=top_k, bmm1_scale=sm_scale, bmm2_scale=1.0,
    out=out, backend="cake",
)
```

## Contract

| Tensor | Shape | dtype |
| --- | --- | --- |
| `query` | `[batch, q_len, 128, 576]`, contiguous, 16-byte aligned | float8_e4m3fn or bfloat16 |
| `kv_cache` | `[num_pages, page_size, 576]` or `[num_pages, 1, page_size, 576]`, contiguous, 16-byte aligned | the query's |
| `block_tables` | `[batch, q_len, sparse_mla_top_k]`, contiguous, 16-byte aligned | int32 |
| `seq_lens` | `[batch]`, contiguous | int32 |
| `out` | `[batch, q_len, 128, 512]`, contiguous, 32-byte aligned, not overlapping `workspace_buffer` | bfloat16 |
| `workspace_buffer` | any size and shape, contiguous, 16-byte aligned | int8 or uint8 |

* Token `q` of request `b` attends the first
  `min(seq_lens[b] - (q_len - 1 - q), sparse_mla_top_k)` entries of its
  index list, as trtllm-gen's sparse MLA does. The entries after them are
  not attended and may hold any value, -1 included: their scores are masked
  and their V rows read as zeros. A token that attends no entry gets zeros,
  a cache without rows or a `max_seq_len` of 0 gives zeros, and a call with
  no token returns `out` untouched.
* With `t = bmm1_scale * q . k` over the 576 dims and a positive
  `bmm1_scale` whose `bmm1_scale * log2(e)` lies in [2^-125, 2^125], the output is `softmax(t) @ V` with V the first 512 dims of
  each row. The softmax runs in FP32; each probability is rounded to the
  operand dtype (E4M3 or BF16) before the PV product, which accumulates in
  FP32.
* A plan that splits tokens carries each split's log-sum-exp in FP32 as an
  absolute value: its largest scaled logit plus the log of its sum. It needs
  every scaled base-2 logit `bmm1_scale * log2(e) * q . k` finite in FP32.
  Where the largest of them exceeds 2^20 in magnitude, splits whose largest
  logits tie within the FP32 spacing there lose part of their relative
  weight. A whole token has neither limit.
* `sparse_mla_top_k` is a positive multiple of 4 of at most 2^31 - 128, and
  `max_seq_len`, non-negative, bounds every `seq_lens` entry: the decode reads
  no entry past it.
* The page size is free, one included: the indices address rows of the
  flattened cache.

The route refuses with a `ValueError` naming the reason: a head count other
than 128, `kv_lora_rank` / `qk_rope_head_dim` other than 512 / 64, other
dtypes, packed variable-length queries (`cum_seq_lens_q`), the LSE
(`return_lse`, `lse`), `sinks`, skip-softmax, `use_fp16_softmax=True`,
tensor scales, `bmm2_scale != 1`, `sparse_mla_top_k_lens`,
`uses_shared_paged_kv_idx=False`, decode context parallelism,
`multi_ctas_kv_counter_buffer`, a `bmm1_scale` outside that range, a
`sparse_mla_top_k` outside that range, a negative `max_seq_len`, a tensor
that breaks the table above, an `out` that overlaps `workspace_buffer`, and
BF16 on a CUDA toolkit older than 13.4.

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
that does not fit runs every token whole. The backend allocates no device
memory and synchronizes nothing. The route allocates `out` when the caller
passes none: pass `out` for a call that allocates nothing.
The tensor maps are encoded from the caller's tensors at each launch, so a
captured CUDA graph replays the addresses it captured. Run the first call
of each shape outside graph capture: it loads the programs and, where an
in-cluster merge may run, queries its occupancy.

`enable_pdl` (default: on where the device supports it) sets the decode's
programmatic-dependent launch; the merge always launches with it, and
every program waits for its predecessor before reading an input.

## Files

`cake_backend.py` is the host plan and launch sequence. The programs are the
generated constants of `flashinfer/jit/cake_rubin_dsv32_sparse_mla_decode.py`,
whose sources are under `csrc/cake_rubin_dsv32_sparse_mla_decode/`: a device
unit and a binding per program, the device header the decode units share,
and the host fragments and occupancy queries their bindings share. These are
generated; regenerate them rather than editing them by hand.
