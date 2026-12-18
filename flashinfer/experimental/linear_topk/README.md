# Linear top-k: a selective vocabulary head (SM100, experimental)

Status: experimental API and experimental backend, JIT-only. Not part of automatic routing.

`flashinfer.gemm.prepare_linear_topk` prepares a vocabulary head that returns, for each row of a
BF16 hidden-state batch, the `k` largest entries of `hidden @ weight.T` with their token ids, in
order. It does not score every token in BF16. An INT8 copy of the output embedding gives an
interval around every score, and only the rows whose interval can reach the top `k` are scored
again in BF16.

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

It is experimental because it is a new algorithm with a narrow supported surface (one GPU
architecture, one weight dtype, fixed `k` per plan) and an API that returns a fallback flag the
caller has to act on.

## Usage

Calling the API is the opt-in: it warns once with `ExperimentalWarning` and needs no environment
variable. Triton and CuTe DSL (`nvidia-cutlass-dsl`) must be installed.

```python
import torch
from flashinfer.gemm import prepare_linear_topk

# weight: BF16 [V, D] output embedding on an SM100 GPU.
plan = prepare_linear_topk(weight, k=20, max_batch_size=96)  # quantizes and compiles

result = plan.run(hidden)                    # hidden: BF16 [96, D]
if bool(result.fell_back):
    result = plan.run(hidden, route="full")  # same kernel over every vocabulary row
values, ids = result.values, result.ids      # FP32 [96, 20] descending, int64 [96, 20]
```

`plan.run(hidden, penalty=None, *, live_rows=None, route="selective")`:

- `penalty` is an FP32 `[max_batch_size, V]` tensor added to the scores before selection, for
  logit bias or banned tokens (`-inf`). On the selective route no entry may be positive.
- `live_rows` is the number of leading rows that hold requests. The other rows are padding: their
  content is ignored and their outputs are not meaningful. An integer trims the returned views; a
  0-dim int32 CUDA tensor keeps the full shape and can change between replays of a CUDA graph.
- `route="full"` scores every vocabulary row with the rescoring kernel.

The returned `values` and `ids` are views of buffers the plan owns, overwritten by the next call.
A call allocates nothing after construction, so it can be captured in a CUDA graph; the fallback
flag is a GPU tensor produced inside the graph. `plan.stats()` reports how many rows the last
call kept. `examples/experimental/linear_topk.py` runs a call and samples from the result.

## What "exact" covers

The selective route returns the same score bits, token ids and order as `route="full"` of the
same plan. Both routes score a token with the same kernel code, and the intervals are built so
that a row outside them cannot be among the `k` best: the error bound covers the INT8
quantization residual, the FP32 accumulation of both GEMMs and the BF16 rounding of the screen
output, each rounded outward. Ties are ordered by ascending token id, including a tie at
position `k`. `tests/experimental/test_linear_topk.py` checks the interval arithmetic on the CPU
and the equality of the two routes on the GPU.

Equality with a dense BF16 projection is a measured property that the module does not
guarantee. A dense GEMM accumulates in a different order, so a score can differ by one BF16 step. On the test inputs the top-k scores and
ids were equal to BF16 `F.linear` followed by a stable sort; the tests assert agreement within
one BF16 step and print the number of differing entries.

## The fallback flag

`fell_back` is true when the selective result is not valid:

- a group of 32 hidden rows needs more than `max_candidates` vocabulary rows (the default,
  `V`, never triggers this);
- `penalty` has a positive entry;
- `live_rows` is outside `[1, max_batch_size]`;
- a live row has fewer than `k` finite scores.

The caller then reruns with `route="full"`, which accepts positive penalties. The last two
conditions are input errors and set the flag on the full route too. Nothing switches routes
automatically.

## Memory

The plan keeps the INT8 codes and two FP32 numbers per token next to the caller's BF16 weight:
`V * (D + 8)` bytes after padding `V` to a multiple of 128, which is 1.02 GB for
`V = 248,320`, `D = 4,096` (`plan.memory_bytes`). The per-call buffers scale with the batch
width. The largest are an FP32 `[max_batch_size, V]` score buffer and the BF16 screen output with
the same dimensions (`plan.workspace_bytes`, 197 MB at 96 rows for that vocabulary).

## Supported inputs and limits

- SM100 only (compute capability 10.0); construction raises elsewhere.
- `weight` is BF16, contiguous, `[V, D]` with `D` a multiple of 128 and `V >= 128 * k`. Its
  entries are finite and at most `127 * 2**13` in magnitude. The plan keeps a reference to it, and
  changing it afterwards invalidates the codes.
- `1 <= k <= 64`, fixed per plan. `1 <= max_batch_size <= 128`; a call always passes
  `max_batch_size` rows.
- One GPU. A head sharded over several GPUs is not covered.
- Construction quantizes the weight and compiles the kernels (tens of seconds on a cold cache),
  so it belongs to model load.
- How many rows the screen keeps depends on how peaked the scores are. On flat scores it keeps
  most of the vocabulary and the selective route costs more than the full route.

## Package layout

| File | Content |
| --- | --- |
| `api.py` | `LinearTopKPlan`, the buffers and the launch order |
| `bank.py` | INT8 quantization, the per-row error bound, CPU references of the interval arithmetic |
| `kernels.py` | Triton kernels: hidden norms, intervals, cutoff, row lists, rescoring, top-k |
| `screen.py` | compilation and launch of the INT8 x BF16 screen GEMM |
| `screen_sm100.py` | the CuTe DSL mixed-input GEMM kernel from the CUTLASS examples (BSD-3-Clause) |

The public function is `flashinfer/gemm/linear_topk.py`. It validates its arguments and imports
this package inside the function.

## Benchmark

`benchmarks/experimental/bench_linear_topk.py` times the selective route, the full route and a
dense head (BF16 `F.linear` plus `flashinfer.top_k`) in CUDA graphs, in alternating order. Its
inputs are the output embedding and decode-step hidden states of a Hugging Face checkpoint, a
saved copy of them, or random tensors.

## Ownership and graduation

Owner: Anerudhan Gopal (GitHub `Anerudhan`). Graduation needs a settled definition of the fallback
flag, a decision on where the choice between the head and a dense head belongs, a trace template
and use in a serving engine. The module is removed if that use does not arrive or its tests break.
