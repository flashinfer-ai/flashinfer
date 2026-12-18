# Selective refinement: vocabulary heads that return the top k (SM100, experimental)

Status: experimental API and experimental backend, JIT-only.

`flashinfer.gemm.selective_topk_head` prepares a vocabulary head that returns, for each row of a
BF16 hidden-state batch, the `k` largest entries of `hidden @ weight.T` with their token ids, in
order. It does not score every token in BF16. An INT8 copy of the output embedding gives an
interval around every score, and only the rows whose interval can reach the top `k` are scored
again in BF16.

`flashinfer.gemm.dense_topk_head` prepares a dense head with the same output: a full
BF16 projection followed by a grouped top-k. A caller reruns on it when the selective head sets
its fallback flag, and uses it alone for inputs on which the screen keeps most of the vocabulary.
It is described under [The dense head](#the-dense-head).

```
screen   = INT8 codes (per-row scale) x BF16 hidden       one GEMM over the whole vocabulary
interval = [lower, upper] around each BF16 score          from the screen and a per-row error bound
cutoff   = k-th largest proven score of each hidden row   from the lower limits
rows     = tokens with upper >= cutoff                    per group of 32 hidden rows
scores   = BF16 weight x BF16 hidden on those rows        64 tokens x 32 hidden rows per task
top k    = ordered by score, then by token id
```

## Why

Top-k sampling reads `k` scores per row, and the dense head computes all `V` of them. With a
vocabulary of about 250,000 tokens the head is one of the larger GEMMs of a decode step. The
screen reads one byte per weight instead of two, and the BF16 pass then touches only the rows that
can matter.

It is experimental because it is a new algorithm that supports few configurations (one GPU
architecture, one weight dtype, fixed `k` per head) and an API that returns a fallback flag the
caller has to act on.

## Usage

Calling the API is the opt-in: it warns once with `ExperimentalWarning` and needs no environment
variable. Triton and CuTe DSL (`nvidia-cutlass-dsl`) must be installed.

```python
import torch
from flashinfer.gemm import selective_topk_head, dense_topk_head

# weight: BF16 [V, D] output embedding on an SM100 GPU.
head = selective_topk_head(weight, k=20, max_batch_size=96)  # quantizes and compiles
dense = dense_topk_head(weight, k=20, max_batch_size=96)     # the head to rerun on

result = head.run(hidden, penalty)           # BF16 [96, D] hidden, optional penalty
if bool(result.fell_back):
    result = dense.run(hidden, penalty)      # full BF16 projection, then top-k
values, ids = result.values, result.ids      # FP32 [96, 20] descending, int64 [96, 20]
```

`head.run(hidden, penalty=None, *, live_rows=None)`:

- `penalty` is an FP32 `[max_batch_size, V]` tensor added to the scores before selection, for
  logit bias or banned tokens (`-inf`). No entry of a live row may be positive.
- `live_rows` is the number of leading rows that hold requests. The other rows are padding: their
  content is ignored and their outputs are not meaningful. An integer trims the returned views; a
  0-dim int32 CUDA tensor returns all rows and can change between replays of a CUDA graph.

The returned `values` and `ids` are views of buffers the head owns, overwritten by the next call.
A call allocates nothing after construction, so it can be captured in a CUDA graph; the fallback
flag is a GPU tensor produced inside the graph. `head.stats()` reports how many rows the last
call kept. `examples/experimental/selective_refinement.py` runs a call and samples from the
result.

## What "exact" covers

The selective head returns the score bits, token ids and order that its BF16 rescoring kernel
gives when it scores every vocabulary row. The intervals are built so
that a row outside them cannot be among the `k` best: the error bound covers the INT8
quantization residual, the FP32 accumulation of both GEMMs and the BF16 rounding of the screen
output, each rounded outward. Ties are ordered by ascending token id, including a tie at
position `k`. `tests/experimental/test_selective_refinement.py` checks the interval arithmetic on
the CPU and, on the GPU, compares the selective result with the same scoring kernel run over
every vocabulary row.

Equality with a dense BF16 projection is a measured property that the module does not
guarantee. A dense GEMM accumulates in a different order, so a score can differ by one BF16 step. On the test inputs the top-k scores and
ids were equal to BF16 `F.linear` followed by a stable sort; the tests assert agreement within
one BF16 step and print the number of differing entries.

## The fallback flag

`fell_back` is true when the selective result is not valid. There are four conditions:

1. A group of 32 hidden rows needs more than `max_candidates` vocabulary rows. This cannot
   happen with the default `max_candidates = V`.
2. `penalty` has a positive entry in a live row.
3. A `live_rows` tensor holds a count outside `[1, max_batch_size]`. An integer `live_rows`
   outside that range raises `ValueError`.
4. A live row has fewer than `k` scores other than `-inf` and NaN.

For conditions 1 and 2 the caller runs the dense head on the same `hidden` and `penalty`. The
dense head accepts a penalty of either sign. Its scores come from a dense GEMM and can differ
from the selective head's by one BF16 step (see [What "exact" covers](#what-exact-covers)).

Conditions 3 and 4 are input errors, and the dense head does not report them. It has no
`live_rows` argument and returns all `max_batch_size` rows, so for condition 3 the caller
corrects its count and reads the rows that hold requests. For condition 4 the dense head
returns `k` entries for the row without raising or setting a flag, and the entries after the
last finite score are `-inf`. Its scores must not be NaN.

## The dense head

```python
from flashinfer.gemm import dense_topk_head

head = dense_topk_head(weight, k=20, max_batch_size=96)  # projection="auto"
values, ids, _ = head.run(hidden)            # FP32 [96, 20] descending, int64 [96, 20]
print(head.projection)                       # "deep_gemm" or "torch"
```

The projection writes all `V` logits in BF16. `projection="deep_gemm"` calls DeepGEMM's
`bf16_gemm_nt` and needs the `deep_gemm` package; `projection="torch"` runs the cuBLAS GEMM of
`F.linear`; `"auto"` takes DeepGEMM when it is installed. `head.projection` names the one in use.

The top-k does not select over the whole vocabulary. One kernel takes the largest score of each
group of 16 consecutive tokens, `flashinfer.top_k` picks the best groups with ties going to the
smaller group index, and a second kernel sorts the tokens of the picked groups. As many groups
are picked as `k` rounded up to a power of two, so no top-k token can be in a group that was left
out.

`head.run(hidden, penalty=None)` takes a penalty of either sign and always processes
`max_batch_size` rows. Its result equals the plain path on the same logits (the projection, then
a stable sort) in scores, token ids and order, with ties by ascending token id; a score of `-0.0`
is returned as `0.0`. With `projection="torch"` the tests check this against `F.linear`. Scores
must not be NaN. `fell_back` is always false. The call can be captured in a CUDA graph;
`flashinfer.top_k` allocates its two small outputs per call.

## Memory

The head keeps the INT8 codes and two FP32 numbers per token next to the caller's BF16 weight:
`V * (D + 8)` bytes after padding `V` to a multiple of 128, which is 1.02 GB for
`V = 248,320`, `D = 4,096` (`head.memory_bytes`). The per-call buffers scale with the batch
width. The largest are an FP32 `[max_batch_size, V]` score buffer and the BF16 screen output with
the same dimensions (`head.workspace_bytes`, 197 MB at 96 rows for that vocabulary).

## Supported inputs and limits

- SM100 only (compute capability 10.0); construction raises elsewhere.
- `weight` is BF16, contiguous, `[V, D]` with `D` a multiple of 128 and `V >= 128 * k`. Its
  entries are finite and at most `127 * 2**13` in magnitude. The head keeps a reference to it, and
  changing it afterwards invalidates the codes.
- `1 <= k <= 64`, fixed per head. `1 <= max_batch_size <= 128`; a call always passes
  `max_batch_size` rows.
- One GPU. A head sharded over several GPUs is not covered.
- Construction quantizes the weight and compiles the kernels (tens of seconds on a cold cache),
  so it belongs to model load.
- How many rows the screen keeps depends on how peaked the scores are. When the scores are nearly
  flat, almost every vocabulary row passes the screen. The selective head then runs the screen and
  scores almost every row in BF16, which is more work than the dense head does. This case was not
  timed.

## Package layout

| File | Content |
| --- | --- |
| `api.py` | `SelectiveTopKHead`, the buffers and the launch order |
| `bank.py` | INT8 quantization, the per-row error bound, CPU references of the interval arithmetic |
| `kernels.py` | Triton kernels: hidden norms, intervals, cutoff, row lists, rescoring, top-k, and the two grouped top-k kernels |
| `dense.py` | `DenseTopKHead`: projection, grouped top-k |
| `screen.py` | compilation and launch of the INT8 x BF16 screen GEMM |
| `screen_sm100.py` | the CuTe DSL mixed-input GEMM kernel from the CUTLASS examples (BSD-3-Clause) |

The public functions are in `flashinfer/gemm/selective_refinement.py`. They validate their
arguments and import this package inside the function.

## Measurements

`benchmarks/experimental/bench_selective_refinement.py` times the heads in CUDA graphs, in rounds
that start from a different head each time. Its inputs are the output embedding and decode-step
hidden states of a Hugging Face checkpoint, a saved copy of them, or random tensors.

One B200, Qwen3.5-9B output embedding (`V = 248,320`, `D = 4,096`), 96 rows, `k = 20`, no
penalty. The hidden states are four decode steps of 96 requests that the benchmark generated
from the checkpoint. A sample is the GPU time of one call measured with CUPTI, from the start of
its first kernel to the end of its last, with the L2 cache flushed before the call. Each row
has 480 samples: 4 batches, 6 rounds, 20 samples.

| Head | Median (us) | Min (us) | Max (us) |
| --- | ---: | ---: | ---: |
| BF16 `F.linear`, then `flashinfer.top_k(sorted=True, deterministic=True)` | 448.0 | 441.6 | 455.4 |
| BF16 `F.linear`, then `flashinfer.top_k` with default arguments (unordered result) | 424.4 | 418.6 | 431.7 |
| Dense head, `projection="torch"` | 383.2 | 377.5 | 393.2 |
| Selective head | 315.5 | 311.1 | 320.2 |

The dense head with `projection="deep_gemm"` was not timed: DeepGEMM was not installed in the
environment of this run.

On these inputs the selective head rescored 5,016 to 8,390 (group, token) pairs per call out of
744,960 (3 groups of 32 rows, 248,320 tokens), in one round of rescoring programs, and never set
`fell_back`. All 7,680 scores and ids of the selective head and of the dense head were equal to
`F.linear` followed by a stable sort.

## Ownership and graduation

Owner: Anerudhan Gopal (GitHub `Anerudhan`). Graduation needs a settled definition of the fallback
flag, a decision on where the choice between the head and a dense head belongs, a trace template
and use in a serving engine. The module is removed if that use does not arrive or its tests break.
