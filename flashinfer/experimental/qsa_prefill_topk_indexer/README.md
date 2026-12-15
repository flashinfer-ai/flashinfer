# Experimental QSA prefill top-k block indexer, flat BF16 or FP8 keys (SM107)

`flashinfer.qsa_prefill_topk_indexer` is the stage-1 indexer of QSA sparse
attention on the call contract a serving prefill path uses: one row per
prefill token, BF16 or FP8 (e4m3) queries `[rows, 4, 128]`, compressed keys of
the same dtype in one flat `[num_keys, 1, 128]` buffer, and a per-row key window
`[row_starts[r], row_ends[r])` into that buffer. For every row it scores the
visible blocks (`sum_h relu(q[r, h] . key)` over the 4 index heads), keeps the
top 512, and writes int32 `[rows, 2051]`:

- `kb = min(512, n_r)` selected blocks, each expanded to its 4 consecutive
  token ids (`4 * block + 0..3`, ids local to the row's request), where
  `n_r = row_ends[r] - row_starts[r]`;
- then the row's partial tail: the `(query_positions[r] + 1) % 4` tokens
  after the last complete block;
- then `-1` to the end of the row.

Valid entries are a contiguous prefix of the row. The order of the blocks
inside the prefix is unspecified (the consumer does not depend on it); it is
deterministic for given inputs.

FP8 queries and keys (an FP8 indexer cache) are widened to BF16 inside the
call. The widening is exact, so the scores are those of the stored FP8 values
and everything below applies unchanged.

It is a different contract from `flashinfer.qsa_topk_indexer` (FP8 paged keys,
`[T, 2052]` ascending ids plus a count column), which is unchanged.

## Selection and ties

Scores are accumulated in fp32 from BF16 products, so two implementations can
differ in the last bits of a score. The kernel returns an exact top-512 of its
own fp32 scores, ties broken towards the lower block index. Against a
reference that sums in a different order, a selected block can therefore differ
only where its score is within rounding distance of the 512th-largest score;
the tests accept exactly that and nothing more (every block clearly above the
cut must be selected, no duplicates, exact layout). Rows with at most 512
visible blocks have a unique answer and are compared exactly.

## Backend

The **API is experimental** (`@flashinfer_experimental_api`; calling it is the
opt-in and warns once) and the **backend is experimental**. This package holds
the kernels (`csrc/qsa_prefill_topk_indexer_kernels.cuh`, raw-pointer device
code), their TVM-FFI launcher (`csrc/qsa_prefill_topk_indexer.cu`), the JIT
spec (`jit.py`), the loader cache and custom-op registration (`backend.py`)
and the backend support check. The core entry
point in `flashinfer/qsa.py` keeps the public signature, shared validation and
backend selection.

- Supported device: SM107 only. `"specialized"` is the only implementation of
  this contract in FlashInfer. A call it does not serve raises
  `NotImplementedError`, with the reason recorded in
  `flashinfer.qsa.qsa_prefill_topk_indexer_fallback_reasons` (the most recent
  64 reasons are kept); the caller keeps its own implementation for those
  calls.
- `backend="auto"` dispatches the kernel only inside the gate where it was
  measured faster than the serving path's existing indexer, both eagerly and
  under CUDA-graph replay: `max_row_keys <= 512`, or at least 512 rows in the
  request with the longest context (`longest_request_rows >= 512`, the row
  count of the request with the most visible blocks, whatever bound is passed
  as `max_row_keys`; for a single request it is `rows`). FP8 inputs need 1024
  such rows instead of 512. That row count cannot be derived from the other
  arguments (a request shorter than one block has rows but no keys, and
  `max_row_keys` may be a loose bound), so a call that omits it is inside the
  gate only when `max_row_keys <= 512`. Calls with fewer rows over a longer
  context are outside the gate (under graph replay the existing indexer is
  faster or on par for part of that region) and raise `NotImplementedError`.
  `backend="specialized"` skips this performance gate and is never swapped for
  anything else.
- Kill switch: `FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1` guarantees the kernel
  is never dispatched (the call then raises).
- Deterministic (bitwise-repeatable output), inputs are not modified, and
  CUDA-graph safe: warm up once before capture so the JIT module is built.
- Memory: each call allocates a temporary candidate workspace through torch,
  about 32 KiB per (row, key-split) pair — roughly 0.5 GiB for a 16,384-row
  call — and frees it on return. The workspace is planned from the supplied
  `max_row_keys`, not from the per-row ranges on the device: a call with
  `max_row_keys <= 512` needs none, and a loose bound above 512 allocates the
  workspace (and runs the scoring pass) even when no row has that many visible
  blocks, so pass the tightest bound available.
- Caller contract (validated where it is cheap): `q`, `compressed_keys` and
  `out` contiguous, `out` and BF16 inputs 16-byte aligned; `row_starts`/`row_ends` int32,
  `query_positions` int64, `sequence_lengths_for_rows` int32 (accepted for
  the serving call signature, not read by the kernel);
  `0 <= row_starts[r] <= row_ends[r] <= num_keys` and
  `row_ends[r] - row_starts[r] <= max_row_keys` (the per-row values are not
  read back to the host; violating them is undefined). Non-finite scores are
  unspecified.
- JIT-only: no AOT registration or precompiled kernels. Release wheels built
  with `FLASHINFER_WHEEL_EXCLUDE_EXPERIMENTAL_SOURCES=1` omit these sources;
  use a source checkout or source-enabled wheel.
- Tests: `tests/experimental/test_qsa_prefill_topk_indexer.py` (PyTorch
  reference with the tie rule above, validated on SM107).

## Runnable example

```python
import torch
from flashinfer import qsa_prefill_topk_indexer

assert torch.cuda.get_device_capability() == (10, 7)
# One request: 8192 cached tokens, 4096 new prefill tokens -> 4096 rows.
prefix, extend = 8192, 4096
num_keys = (prefix + extend) // 4
q = torch.randn(extend, 4, 128, device="cuda", dtype=torch.bfloat16)
keys = torch.randn(num_keys, 1, 128, device="cuda", dtype=torch.bfloat16)
pos = torch.arange(prefix, prefix + extend, device="cuda")
row_starts = torch.zeros(extend, dtype=torch.int32, device="cuda")
row_ends = ((pos + 1) // 4).to(torch.int32)
seq = torch.full((extend,), prefix + extend, dtype=torch.int32, device="cuda")
# "auto" gates on the row count of the request with the longest context.
out = qsa_prefill_topk_indexer(
    q, keys, row_starts, row_ends, pos, seq, max_row_keys=num_keys,
    longest_request_rows=extend,
)
assert out.shape == (extend, 2051) and out.dtype == torch.int32
```
