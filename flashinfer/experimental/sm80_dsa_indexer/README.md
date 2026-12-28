# SM80-89 DSA indexer logits

Experimental `backend="sm80"` of `flashinfer.dsa_indexer.dsa_indexer_logits`.
It computes the FP8 (`e4m3fn`) DeepSeek Sparse Attention indexer logits on SM8x GPUs
(compute capability 8.0 - 8.9) in two forms: ragged (prefill) and paged (decode).
Naming `backend="sm80"` is the opt-in; `backend="auto"` does not select it.
This backend is JIT-only (not registered in AOT builds) and its CUDA sources live under
`flashinfer/experimental/sm80_dsa_indexer/csrc/`.

## Contract

- **Score definition:** `s[t, j] = k_scale[j] * sum_h w[t, h] * relu(q[t, h] . k[j])` in FP32,
  for FP8 E4M3 `q` (`H = 8`, `D = 128`) and `k` (`D = 128`).
- **Numeric conversion and scaling bounds:** Compiled with `use_fast_math=False` (non-FTZ).
  E4M3 inputs convert to normal FP16 scaled by `2^-4` (finite subnormals preserved, `0x7f`/`0xff`
  mapped to FP16 NaN `0x7e00`).
  - Ragged restores the `2^8` factor via `w * 2^8` (`|w| <= FLT_MAX / 2^8`).
  - Paged restores it via `w * 2^4` and `k_scale * 2^4` (`|w|, |k_scale| <= FLT_MAX / 16`).
- **Ragged form:** `q [T, 8, 128]`, `k [Tkv, 128]`, `k_scale [Tkv]`, `w [T, 8]`,
  `row_starts [T]`, `row_ends [T]`. Window bounds clamp to `[0, Tkv]`. Output columns start at 0
  (`col_starts` is `None`).
- **Paged form:** `q [B, next_n, 8, 128]` (`next_n` in `{1, 2, 4}`),
  `cache uint8 [pages, block_size, 1, 132]` (`block_size` power of two `>= 16`),
  `w [B * next_n, 8]`, `context_lens [B, next_n]`, `block_table [B, max_blocks]`.
  `context_lens` clamps to `min(block_table.shape[1] * block_size, out.shape[1])`.
  Out-of-range page IDs (`page < 0` or `page >= pages`) do not read out of bounds and write `0.0`.
- **Determinism and aliasing:** Each output element is written by one thread in a fixed order,
  independent of `num_splits`. `out` must not overlap any input storage.
- **Graph capture:** No host synchronization occurs during launch, so calls can be captured into
  CUDA graphs.

## Limitations

- `min_scored_len` must be `0`.
- Experimental API/backend: no long-term compatibility guarantee; run tests explicitly via
  `pytest tests/experimental/attn_scores/test_dsa_indexer_sm80.py`.
