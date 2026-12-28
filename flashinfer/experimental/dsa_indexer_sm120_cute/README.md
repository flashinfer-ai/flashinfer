# SM120 CuTe DSL DSA indexer top-k for four heads

Owner: @emcthye. Tracking issue: flashinfer-ai/flashinfer#11450.

Experimental `backend="sm120_cute"` of `flashinfer.dsa_indexer.dsa_indexer_det_topk`.
It is the ragged (prefill) FP8 form of `backend="sm120"` for indexers with four
heads, such as NemoChonk-Nano-95B-A7B-Preview's. Naming the backend is the opt-in;
no `auto` route selects it. It is JIT-only and needs `nvidia-cutlass-dsl`.

```python
indices, _ = dsa_indexer_det_topk(
    q, k, w, cu_seqlens_q, cu_seqlens_k,  # q [T, 4, 128], k [Tkv, 128], both e4m3
    k_scale=k_scale, top_k=2048, return_scores=False, backend="sm120_cute",
)
```

## Contract

- **Score:** `s[t, j] = k_scale[j] * sum_h w[t, h] * relu(q[t, h] . k[j])`, rounded
  like `backend="sm120"` on `q` and `w` padded with zeros to 32 heads.
- **Selection:** each row gets its exact top `min(2048, visible)` keys in ascending
  id order, ties going to the larger key id. Unused slots hold `-1`. For finite
  scores the ids equal those of `backend="sm120"` on the padded inputs. A score that is
  NaN because of `w` or `k_scale` ranks above every number. A NaN in `q` or `k` counts
  as a dot product of zero, as in `backend="sm120"`.
- **Supported:** `q_causal_offsets`, `ratio` below 2^31, `max_seqlen_k` and
  caller-provided `indices`, which must not overlap an input.
- **Segment boundaries** are not checked. A `cu_seqlens_k` segment counts as its part
  inside the `Tkv` keys, one that ends before it starts is empty, and ids count from
  the start of that part. `backend="sm120"` does not do this, so the ids above are
  equal only for valid boundaries.
- **Not supported (raises `ValueError`):** other head counts or `top_k`, MXFP4, the
  paged form, returned scores, `enable_pdl`, candidate blocks, and lazy negative views
  such as `x.conj().imag` (call `.resolve_neg()` on them first).
- **Graph capture:** the launches depend on the shapes, `max_seqlen_k`, `ratio` and
  whether offsets are passed, so a CUDA graph replays for new contents and segment
  boundaries. The first call on a device that has rows and keys to score compiles the
  kernels; make one before capturing.

## Why a separate kernel

FlashInfer has two other routes that can serve four FP8 heads on SM120:

- `flashinfer.experimental.b12x` has a fused prefill indexer that takes four heads. It
  fills a 16-head tile, so it computes four times the dot products needed. It reads
  keys in pages with their scales, returns ids unordered and does not define which of
  several tied keys it keeps.
- `backend="sm120"` accepts 32 or 64 heads. It puts keys on the 16-wide side of
  the FP8 MMA and eight heads of one query on the 8-wide side. Padding four heads to 32
  computes eight times the dot products needed.

This kernel puts queries on the 16-wide side and keys on the other, one head per MMA, so
the work follows the head count.

## Design

Each block of rows takes these launches:
1. **Sample.** Score one key in 16, at hashed positions, and keep 16 bits per score.
   Skipped when a row can have at most 3,968 keys, which always fit its list.
2. **Select.** One CTA per row picks a threshold from the sample, aimed at a list a
   little longer than `top_k`. Relu makes many scores exactly zero, so a threshold of
   zero comes with a key position: among equal scores the larger id wins, and only the
   ties from that position on are listed.
3. **Scan.** Score every key and append those that pass the threshold to the row's
   list of up to 3,968 entries.
4. **Finish.** One CTA per row selects the exact top 2,048 of the list by radix
   selection and writes the ids in order through a bitmap.
5. **Retry.** A row whose list came out too short or too long goes through steps 1 to 4
   once more. The second sample uses other positions and keeps all 32 bits per score, so
   its threshold always comes with a key position and can split ties at any score except
   NaN.
   When no row needs it, the retry adds four launches that exit at once: 0.1% to 0.5%
   of the time of a call at 129,536 keys or more.
6. **Fallback.** A row that fails twice is selected exactly by scoring its keys again,
   once per 8-bit digit of the score and once to write.

The samples affect speed only: the list holds the first keys of the row's ranking, so
it contains the exact top 2,048 whenever it has at least that many entries. Scratch is
32 KB per row, in blocks of at most 128 MB.

## Performance

| Inputs | Keys | `sm120_cute` | `b12x` | `sm120`, padded to 32 heads | vs `b12x` | vs `sm120` |
|---|---|---|---|---|---|---|
| Recorded, layer 3 | 2,816 | **53.2** | 68.6 | 95.2 | 1.29× | 1.79× |
| Recorded, layer 22 | 2,816 | **55.3** | 70.7 | 119.8 | 1.28× | 2.17× |
| Recorded, layer 36 | 129,536 | **1,106.9** | 3,152.9 | 4,918.2 | 2.85× | 4.44× |
| Recorded, from a server run | 211,200 | **1,582.1** | 5,241.9 | 8,173.6 | 3.31× | 5.17× |
| Recorded, layer 3 | 250,624 | **1,823.7** | 6,242.8 | 8,905.2 | 3.42× | 4.88× |
| Recorded, layer 22 | 250,624 | **1,891.3** | 6,219.8 | 9,140.2 | 3.29× | 4.83× |
| Example recipe | 2,816 | **53.2** | 68.6 | 97.3 | 1.29× | 1.83× |
| Example recipe | 129,536 | **1,233.9** | 3,374.1 | 7,471.1 | 2.73× | 6.05× |
| Example recipe | 250,624 | **2,151.1** | 6,673.4 | 15,633.4 | 3.10× | 7.27× |
| Example recipe, weights made non-negative | 2,816 | **53.2** | 68.6 | 117.8 | 1.29× | 2.21× |
| Example recipe, weights made non-negative | 129,536 | **1,225.7** | 3,233.8 | 5,120.0 | 2.64× | 4.18× |
| Example recipe, weights made non-negative | 250,624 | **2,151.4** | 6,410.7 | 9,216.0 | 2.98× | 4.28× |

Times are for one call of 2,816 rows, in µs; lower is better. Each number is the mean of
two runs' medians from the benchmark below, with the SM clock locked at 2,250 MHz: 40
replays of a CUDA graph per run, the L2 cache flushed before each, the kernels taking
turns. The two runs agree within 0.2%. No output had a wrong row.

`b12x` is `flashinfer.experimental.b12x.attention.dsa_indexer` in prefill mode, on the
four heads as stored. Each cell is the faster of its default tile width and 131,072-key
tiles. Its output is unordered, and no sort is included in its time. The example recipe is
that of `examples/experimental/sm120_dsa_indexer.py` with four heads; 166 of its 2,816
rows have no positive head weight.

Measured with FlashInfer at `7a651a1fe` plus this backend, CUDA Toolkit 13.2, driver
620.85.02, PyTorch 2.14.0 and `nvidia-cutlass-dsl` 4.8.0, on one RTX PRO 6000 Blackwell
Server Edition (188 SMs, 600 W). The Toolkit only affects the C++ `sm120` column, because
CuTe DSL and Triton bring their own compilers. In single runs on the recorded inputs,
`sm120` took 2% to 4% longer with Toolkit 13.0 than with 13.2.

```bash
python benchmarks/bench_dsa_indexer_sm120_cute.py  # or --input for saved calls
```

It does not lock the GPU clock, and prints the clock it ran at.

## Limitations

- **Thousands of equal or nearly equal scores other than zero cost a retry.** Scores
  that share their leading 16 bits can overflow the first list, for example when many
  keys are copies of one key. With 166 such rows of 2,816, a call took 2.0 ms at 129,536
  keys and 3.6 ms at 250,624, against 3.4 and 6.7 ms for `b12x` and 9.4 and 17.8 ms for
  `backend="sm120"`.
- **Very long calls fail more often.** The samples get thinner as the total number of
  keys grows, however short each row's own range is: `max_seqlen_k` does not change that.
  On random inputs, 1 of 67,584 rows took the fallback at 129,536 to 520,000 keys, 0.5%
  at 1,000,000 and 5.6% at 2,000,000. One such row slows its whole call. Many short
  segments have the same effect: with 1,000 segments of 5,000 keys and one row each, 104
  rows took the fallback and the call took about 120 ms.
- Timed on one GPU model. The scan's tile split and the CTAs per SM are tuned on it.

## Tests

`tests/experimental/test_dsa_indexer_sm120_cute.py` checks ids against an exact FP64
reference, and against `backend="sm120"` on padded inputs, including inputs whose scores
nearly tie. It covers segments, offsets, ratios, zero ties without a retry, other ties
with one, boundaries past the keys, forced fallbacks, row blocks, CUDA graph replay with
new boundaries, non-finite scales, a first call from two threads, a second GPU, strided
and misaligned inputs, and validation. Example:
`examples/experimental/dsa_indexer_sm120_cute.py`.
