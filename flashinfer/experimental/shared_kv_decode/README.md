# Shared paged KV decode

This experimental API may change or be removed without a deprecation period.
Call `flashinfer.cascade.prepare_shared_paged_decode` to opt in. It warns once
and never participates in automatic dispatch. Use a source install or a
nightly wheel that includes the experimental CUDA sources and a CUDA toolkit
for JIT compilation.

Use this path when many requests in a batch reference the **same physical
pages** in a large KV pool, for example when sampling multiple continuations
from cached prompts. The runner takes an ordinary page table. The caller can
keep its request order, including when different spans have incompatible
groupings. If the full tree and its request order are already known, compare
against `MultiLevelCascadeAttentionWrapper`. For little sharing or a small
working set, ordinary paged decode can be faster.

## Example

```python
import torch
from flashinfer.cascade import prepare_shared_paged_decode

# Eight requests share a prefix and have separate final pages.
b, page, h, kv_heads, d = 8, 16, 8, 2, 128
device = "cuda"
q = torch.randn(b, h, d, device=device, dtype=torch.bfloat16)
cache = torch.randn(256 + b, 2, page, kv_heads, d, device=device, dtype=q.dtype)
table = torch.arange(257, device=device, dtype=torch.int32).repeat(b, 1)
table[:, -1] += torch.arange(b, device=device, dtype=torch.int32)
lengths = torch.full((b,), 4097, device=device, dtype=torch.int32)
runner = prepare_shared_paged_decode(q, cache, table, lengths)
out = torch.empty_like(q)
lse = torch.empty(q.shape[:2], device=device, dtype=torch.float32)
runner.run(q, cache, out=out, lse=lse)

# A new step can replace page IDs or change the last-page lengths.
# Update the cache before attending. Only plan once across all layers
# which use this page numbering and these lengths.
lengths.add_(1)
runner.plan(table, lengths)
runner.run(q, cache, out=out, lse=lse)
print(out.shape, runner.workspace_bytes)
```

If the runtime already uses FlashInfer's compressed (CSR) paged metadata,
pass the three CUDA int32 vectors directly. This form reads offsets on the
GPU without first expanding them into a dense input. The example continues
from the tensors above.

```python
indptr = torch.arange(b + 1, device=device, dtype=torch.int32) * table.size(1)
indices = table.flatten()
last_page_len = (lengths - 1) % page + 1
csr = (indptr, indices, last_page_len)
other = prepare_shared_paged_decode(q, cache, csr, max_pages_per_seq=table.size(1))
torch.testing.assert_close(other.run(q, cache), out)
runner.plan(csr)  # Either input representation can update the same runner.
```

## How it works

1. When more than 32 requests could benefit from grouping, a GPU pass
   proposes a new ordering within each pool of up to 128 rows. For
   larger batches it also tries a parent pool spanning up to four such
   groups (512 rows). It sorts by the first and middle page ID of each
   interval or pair, ignoring IDs seen only once within the pool.
   These probes only suggest neighbors. Every order must pass the same
   exact page comparisons.

   A planner CTA then reads the page table for a cohort of up to 32
   neighboring rows. It snapshots live page IDs and intersects warp match
   masks for every ID and the live token count. A repeated page contributes
   at each logical occurrence. No hash, tree reconstruction, or comparison
   of K/V values is involved.
2. The planner can pair adjacent intervals. Up to 64 columns represent the
   pair. For small physical pages (even one-token pages), each column
   intersects matches across several IDs. Each warp reads vectors of
   adjacent IDs and transposes them locally. Misaligned offsets and live
   tails use guarded scalar loads. At each column boundary a
   parallel prefix and suffix scan gives the two sets of equivalence
   classes. The first column bounds all possible left matches. The last
   live column and the length bound all possible right matches. Requests
   connected by either relation choose a common cut. Independent groups
   can cut at different positions, even within one warp.

   For a class of `m` requests with `n` keys, the cost is
   `ceil(m / tile_height) * ceil(n / 32)` K/V stages per head. The planner
   minimizes the sum per connected component over the candidate boundaries.
   Since no sharing class spans two components, the total cannot exceed
   that of the best common cut for the same cohort. The midpoint wins ties.
   This models loads into shared memory. DRAM traffic and latency can differ. Pairing
   is limited to long splits with at most 512 pages per split and at least
   eight keys per column. Other cases use fixed cuts.
3. For each interval pair, first select the cheaper of the original
   and proposed orders in each 128-row pool. Keep the original on a tie.
   Replace those winners with the parent order only if it uses fewer
   stages than their sum. This lets small groups preserve locality in
   one part of a sequence and recover sharing across groups in another.
   Only the winning tasks are enqueued. Requests, cache values and results
   stay in caller order.

4. Each task packs up to 64 rows of requests, query positions and GQA heads
   that share the interval. A persistent tensor-core kernel stages K/V once
   per task and KV head. It writes FP32 unnormalized partial results into
   fixed logical slots. One warp per query head combines the live slots in
   split order, independently of the order in which tasks ran.

The two execution kernels do not depend on the number of distinct prefixes.
The schedule is built entirely on the current stream without a host read of
the page table, lengths, or task count. Speculative verification uses the
bottom-right causal mask across split boundaries.

## Contract and limits

- SM80 or newer, FP16 or BF16 Q/K/V of one dtype, head dimension 64 or
  128, power-of-two page sizes 1 through 128 and NHD or HND layout. Use
  pre-rotated queries and keys when applying RoPE. The operation implements
  full causal attention. It does not apply a sliding window, score cap,
  arbitrary mask or dropout.
- Flatten query tokens request first. Each request has the same number
  `q_len_per_req` of queries (1 through 8). The integer GQA ratio times this
  count must be at most 64. The sequence length includes these queries.
  A query with no visible keys returns zero and base-2 LSE of negative
  infinity. An invalid length or live page ID produces NaN for that request.
  IDs beyond the live lengths are ignored.
- Only equal physical page runs at the same logical positions within a
  cohort can share loads. Different batches, budgets or capacities can
  change split boundaries and rounding. To pin the boundaries, set
  `fixed_split_size` in pages, for example 32 for 512-token splits on
  16-token pages. This disables moving the cuts but keeps grouping and
  reuse. A fixed split requires enough scratch for the declared capacity.
  This API does not implement FlashInfer's batch-invariant class.
- The initial width or explicit `max_pages_per_seq` fixes capacity. A later
  `plan` may use a narrower table with the same number of rows. Snapshotting copies
  metadata only. Later writes to the source table do not alter a completed
  plan. Cache values and addresses can change between eager layer calls.
  Keep cache shape, dtype, layout and the mapping of logical to physical
  pages consistent with the plan.
- A CSR row owns `indices[indptr[i]:indptr[i+1]]`. Equal offsets mark an empty
  row and its last-page length is ignored. A live last-page length must be
  in `[1, page_size]`. Reversed or out-of-range offsets and rows exceeding
  capacity yield NaN for the affected requests.
- Prepare outside CUDA graph capture. Capture `plan` and `run` together for
  changing inputs at fixed addresses, or update the plan before replaying a
  run-only graph. Preserve the runner and captured storage through the final
  replay. Reuse a runner and its scratch on ordered streams only. Give
  concurrent runs independent storage.
- Partial states use `query.numel() / head_dim * (head_dim + 2) * 4` bytes
  per split, with a default budget of 128 MiB or one split if larger. A
  contiguous, 16-byte aligned CUDA uint8 `workspace_buffer` can set a
  different budget. Planning temporarily borrows eight words per request
  and split for two layouts, or 13 with the parent layout. Reserve it for
  the runner during planning and execution. The separately
  allocated schedule includes the page snapshot, spans, headers, scatter
  indices and, when clustering, one int32 per request per split for row
  order. `runner.workspace_bytes` counts both the schedule and used scratch,
  excluding unused caller capacity and output tensors.

## Reproduction

```sh
python -m pytest -q tests/experimental/test_shared_paged_decode.py
python benchmarks/experimental/bench_shared_paged_decode.py --workload tree
python benchmarks/experimental/bench_shared_paged_decode.py --workload unaligned --cold
python benchmarks/experimental/bench_shared_paged_decode.py --workload staggered
python benchmarks/experimental/bench_shared_paged_decode.py --workload interleaved --page-table csr --page-size 1
python benchmarks/experimental/bench_shared_paged_decode.py --workload tree --queries 4
python benchmarks/experimental/bench_shared_paged_decode.py --workload families --batch-size 128
python benchmarks/experimental/bench_shared_paged_decode.py --workload families --batch-size 256
python benchmarks/experimental/bench_shared_paged_decode.py --workload skewed --batch-size 128
python benchmarks/experimental/bench_shared_paged_decode.py --workload private
```

`--cold` requires `cupti-python >= 13` to flush L2 before each measurement.
Without it, omit `--cold` to use the default warm-cache benchmark.

The benchmark checks outputs, then reports GPU time for prepared attention,
planning alone and an update followed by one layer. The manual cascade
receives exact contiguous groups for free on the tree workloads. The
interleaved, families, crossing and skewed cases include device reordering for the
manually routed reference. The families case shuffles 16 cached prompts with
independent continuations. The crossing case changes the grouping between
intervals. The skewed case starts with warp-aligned groups of 24 and 8,
then switches to 16 interleaved families.
The staggered case has four different branch lengths in one batch.
Private rows serve as the no-sharing control. These measurements exclude
compilation, host planning, token generation and serving overhead.

After timing, the benchmark computes a lower bound on K/V stages per head.
At a given position each physical key used by m requests needs at least
ceil(m / tile_height) stages. One aligned 32-key stage cannot cover two
positions 32 keys apart. A dynamic program chooses a set of such separated
positions with maximum total demand. Matching this bound certifies the
minimum number of stages under this tile model, even with arbitrary
request groups and cuts. It makes no claim about minimum execution time.
