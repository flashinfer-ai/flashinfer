# Softcap sampling with row statistics

The implementation of `flashinfer.sampling.softcap_sampling_from_logits`. It fuses the
post-`lm_head` tail of a diffusion LM decode step (DiffusionGemma) into one pass over the
logits. That step samples every canvas position of every request and feeds the probabilities into
a self-conditioning matmul:

| Output | Meaning (row `r`, `x = tanh(logits / c) * c` in FP32, `inv = 1 / max(t, 1e-10)`) |
|---|---|
| `argmax` int64 `[R]` | argmax of `x`, lowest index on ties |
| `sample` int64 `[R]` | Gumbel-max draw `argmax(x * inv + g)`; `argmax` when `t == 0` |
| `entropy` fp32 `[R]` | entropy (nats) of `softmax(x * inv)` |
| `probs` bf16 `[R, V]` | `softmax(x * inv)` rounded to BF16 once |

`inv` is `1 / t` for `t >= 1e-10`. Below that, including `t == 0` (greedy), every output uses
`t = 1e-10`: the limit distribution over the maxima of `x`.

## Contract

The API serves exactly what the kernels serve and raises on anything else; there is no
fallback, and no top-k / top-p filtering. Callers keep their own sampler for other cases.

- `logits` is BF16 `[R, 262144]`, contiguous and 16-byte aligned, on an SM90 / SM100 / SM103
  device (H100 / H200, B200, B300; tested on H200, B200 and B300), with `R <= 65535`.
- `temperature` is FP32 `[N]` with `N | R`. Rows `[i R/N, (i+1) R/N)` use `temperature[i]`.
- `softcap` is in `[2^-16, 64]`.
- `seed` is an `int` in `[0, 2^32)` or a contiguous 1-D int64 CUDA tensor; for a tensor,
  element 0's low 32 bits are read on the device.
- Preallocated outputs overlap neither each other nor the inputs.
- `nvidia-cutlass-dsl` is installed.

`checks.py` holds the argument checks run by the API's `@backend_requirement` common check
(which also gates the compute capability), `launch.py` compiles and launches the kernels of
`kernels.py`, and `constants.py` holds the constants they share.

### RNG stream

Philox4x32-10 with key `(seed, 0)`. Column `c` of row `r` takes word `(r V + c) & 3` of the
call at counter `((r V + c) >> 2, 0, 0, 0)`, so one call serves four columns. A word becomes a
uniform `u` as in `tl.uint_to_uniform_float`, and `g = -log(-log(max(u, 1e-20)))`.

`tl.philox(seed, (r * V + c) >> 2, 0, 0, 0)` reproduces the stream, so a Triton kernel draws
the same samples. The FP32 PyTorch reference of
`tests/utils/test_sampling_softcap.py` generates it with int64 tensor arithmetic.

## Numerics

The kernels use `tanh.approx`, `ex2.approx` and `lg2.approx`. Gumbel keys compare the ratio
`exp(y - ref) / -log2(u)` with the low 5 mantissa bits replaced by the column slot. Validated
bounds against a direct FP32 PyTorch evaluation (the unit test's reference):
- every probability within 2 BF16 ulps, with subnormal probabilities (below 2^-126) flushed
  to zero;
- every row's L1 distance at most 1e-2;
- mean row L1 at most 1e-4, and |mean row-sum bias| at most 5e-5;
- entropy within `5e-4 + 1e-4 |ref|`;
- `argmax` / `sample` differ only at FP32 near-ties.

A third kernel recomputes the entropy of the rows of requests with `t < 0.25` using the
`tanh(z) = 1 - 2 / (1 + e^(2z))` form of the softcap (`ex2` + `rcp`). There a direct-tanh ulp is
amplified by `1 / t`. This form's error is absolute, of order `softcap * 2^-23` at every
magnitude, so it does not separate logits closer than that (such as 0 and 2^-30). The resulting
error in the scaled logits, of order `softcap * 2^-23 / t`, stays below 1e-3 for `t >= 0.01` at
softcap 30.

Reductions have a fixed order, so results are bitwise reproducible for the same inputs, row
count and device. They are not batch invariant: whether a row is reduced by a cooperative row
group or by a helper CTA depends on `R` and the SM count, so the same row can round differently
in batches of different sizes.

## Launch structure

1. **Cooperative main kernel.** Groups of 8 CTAs (one 1024-thread CTA per SM, 224 KB of shared
   memory) each own one row at a time.
   - The `8 * floor(#SMs / 8)` CTAs are all co-resident.
   - Each CTA reads its eighth of the row once, using `cp.async`, and keeps the exps in shared
     memory.
   - The 8 CTAs of a group exchange per-row partials through tagged 64-bit records in a global
     workspace.
   - It then writes the BF16 probabilities once.
2. **Helper kernel** (PDL; only when at least 4 SMs are left over, e.g. H200's 132 or B200's 148). Four
   two-pass CTAs take a suffix of the rows on the idle SMs.
3. **Cold-entropy kernel** (PDL). One 1024-thread CTA per SM walks the rows (more CTAs when one
   would get more than 1024 rows). It first loads the temperatures of all its rows in parallel,
   so rows of requests with `t >= 0.25` cost nothing more. A colder row is one pass over its
   logits with an online (max, sum, weighted sum) per thread, and its entropy store waits for
   the main and helper kernels.

**Workspace protocol.** The record of row iteration `it` is tagged `it + 1`. The CTA that
finishes last does three things:
- detects that it is last with an `acq_rel` completion counter in the workspace;
- zeroes every record;
- resets the counter.

Every launch therefore leaves the workspace zeroed for the next one, with no host-side epoch.
Only launches that may overlap need separate workspaces:
- Eager launches on one stream are ordered and share that stream's workspace, zeroed when it
  is allocated (`flashinfer.utils._get_stream_cache_buf`).
- Under CUDA graph capture the replay stream and order are unknown, so each captured call gets
  its own workspace from the graph's memory pool, re-zeroed by a captured memset on every
  replay (the pattern of `flashinfer.topk._get_row_states_buffer`). Graphs captured on one
  stream may then replay in any order, or concurrently on different streams.

**CUDA graphs.** Everything runs on the current stream without host synchronization, and the
calls may be captured in a CUDA graph. With a tensor `seed`, updating the tensor in place gives
each replay fresh noise. The kernels compile on the first call per device and seed form (int or
tensor), which must not happen during a capture: warm up with an eager call of the seed form
the graph will use.

## Performance (H200)

Rows are requests x 256 canvas positions, `softcap = 30`, outputs preallocated (`out=`). Each
time is the median of three separate runs of `flashinfer.testing.bench_gpu_time` (CUDA 13.4,
PyTorch 2.15, nvidia-cutlass-dsl 4.9.0). The temperature is drawn per request from U(0.4, 0.8),
or is the same for every request (t = 0.1, and t = 0 for greedy decoding). Below 0.25 the
cold-entropy kernel makes one more pass over the logits. Effective bandwidth counts the BF16
logits read and the BF16 probabilities written, at t ~ U(0.4, 0.8).

| rows | time, t ~ U(0.4, 0.8) (ms) | effective bandwidth (GB/s) | time, t = 0.1 (ms) | time, t = 0 (ms) |
|---:|---:|---:|---:|---:|
| 256 | 0.122 | 2195 | 0.188 | 0.188 |
| 512 | 0.242 | 2221 | 0.361 | 0.361 |
| 1024 | 0.477 | 2249 | 0.710 | 0.705 |
| 1536 | 0.722 | 2232 | 1.074 | 1.046 |
| 4096 | 1.924 | 2233 | 2.844 | 2.792 |
