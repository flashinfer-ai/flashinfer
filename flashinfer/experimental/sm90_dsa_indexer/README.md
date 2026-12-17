# SM90 DSA indexer

Experimental `backend="sm90"` of `flashinfer.dsa_indexer.dsa_indexer_det_topk`
and `flashinfer.dsa_indexer.dsa_indexer_logits`. It serves the BF16 indexer of
Qwen3.8's QSA (4 query heads of 128, compressed keys, no head weights) on
Hopper. Naming the backend is the opt-in; `backend="auto"` never selects it.
The backend is JIT-only (CuTe DSL).

## Contract

- **Score definition:** `s[t, j] = sum_h relu(q[t, h] . k[j])`, accumulated in
  fp32 and unscaled (scaling does not change the selection). With `w=None`
  only: there are no head weights. The scores are bit-identical to SGLang's
  TileLang QSA scorers with unit score scale.
- **Supported shapes:** `q` with 4 heads of 128, BF16; keys `[Tkv, 128]`
  (ragged) or pages of 16 keys `[pages, 16, 128]` (paged, `next_n <= 4`);
  `top_k == 512`.
- **`dsa_indexer_det_topk`:** the DSA ranking (score descending, then the
  larger key id), ascending ids with aligned scores in both forms, `-1` /
  `-inf` tails. Bit-identical across runs, batch compositions and chunkings.
- **`dsa_indexer_logits`:** the scores only, for
  `flashinfer.top_k_ragged_transform` (whose SM90 path for `k == 512` is the
  non-deterministic mode of the same top-k kernel). The ragged form scores
  per-row key windows `[row_starts[r], row_ends[r])` and returns the logits
  with each row's column origin.
- **Graph capture:** no call synchronizes with the host; launches depend on
  shapes and on the host bounds (`max_seqlen_k`, `max_row_keys`,
  `block_table.shape[1]`).

## Design

- **Ragged scorer** (`score_ragged_sm90.py`): a warp-specialized WGMMA GEMM
  `S^T = K . Q^T` with the keys as M and the (row, head) pairs as N. A CTA owns
  64 query rows (two consumer warpgroups of 32 rows x 4 heads) and a range of
  64-key tiles, which one producer warp streams by TMA through a 6-stage ring.
  The relu and head sum happen in registers, and the tiles leave by TMA bulk
  stores into a layout whose row origin is the 64-aligned key below the row's
  first key. A warpgroup whose 32 rows do not all share one origin, or that
  holds rows skipped by `min_scored_len`, stores per element instead.
- **Paged scorer** (`score_paged_sm90.py`): a CTA streams a range of 64-key
  tiles of one request (four 16-key pages each) through a `cp.async` ring and
  scores all of the request's `next_n` rows with them, so each page is read
  once per request.
- **Top-k** (`flashinfer/topk_varlen/kernels/sampled_topk_sm90.py`), one CTA
  per row: 64 evenly spaced 32-element chunks of the row set a threshold for
  about `2 * 512` candidates, one pass collects the candidates in shared
  memory, and an 11 + 11 + 10 bit radix select on a signed key of the fp32
  bits finds the cut. Rows whose estimate misses fall back to a full-row
  histogram pass. The deterministic mode gives the cut's ties to the larger
  ids and sorts the selection.
