# SM120 BF16 prefill QSA (experimental)

Owner: @emcthye. Tracking issue: [#11322](https://github.com/flashinfer-ai/flashinfer/issues/11322).

This backend is experimental and may change or be removed without compatibility guarantees.
`qsa_sparse_paged_attention(..., backend="sm120_bf16_prefill")` is the explicit opt-in and
emits FlashInfer's experimental backend warning once. `"auto"` never selects it, with or
without `FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS`.

It serves the query-selected sparse attention (QSA) of one model shape, Qwen4-35B-A3B's, on
SM120 at prefill batch sizes. In QSA every query row attends to its own selection of about
2,000 tokens. Neighbouring rows of a prompt often select the same tokens. This backend
computes 16 neighbouring rows together and reads each token they select once.

**It is only faster when neighbouring rows share enough of their selection.** With little
sharing it is slower than the default backend; see [Benchmark](#benchmark).

## Contract

| | |
| --- | --- |
| Hardware | SM120. Tuned on one card, the RTX PRO 6000 Blackwell Server Edition; no other SM120 card has been timed. SM121 is untested and rejected |
| Shape | 16 query heads, 2 kv heads, head dim 256, page size 1088; nothing else |
| Data | BF16 `q`, cache, gate and output |
| Batch | up to 8192 rows per call. Meant for prefill batches of thousands of rows; smaller ones are correct but not tuned |
| Cache | `k_cache` and `v_cache` must be `kv[:, :, :, 0]` and `kv[:, :, :, 1]` of one contiguous `[num_blocks, 1088, 2, 2, 256]` buffer |
| Selection | at most 2051 tokens per row. Invalid entries are skipped as in the default backend, and a row without a valid entry gives zeros. Entries past a row's count are ignored; the default backend may still use some of them if they are valid positions |
| Repeated tokens | a token that a row selects twice counts once. The default backend counts it twice |
| Blocks per group | 16 neighbouring rows may select from at most 8208 different blocks of 4 tokens. QSA selections always satisfy this. Beyond it there is no out-of-bounds access, but the result is wrong |
| Values | a NaN or infinity only affects the rows that select it, as in the default backend, but such a call is slower (see [Values that are not finite](#values-that-are-not-finite)). A row whose scores are NaN or overflow FP32 gives NaN; the default backend can give zeros. Tokens that no row selects are never read, so their values do not matter |
| Options | `output_gate` is required; `k_sf`, `v_sf`, `sm_scale` and `kv_row_scales` are rejected |
| Inputs | contiguous, starting at a 16-byte aligned address |
| `out` | must not overlap any input, so `out=q` is rejected. The default backend does not check this |
| Output | the same call always gives the same bits. They differ from the default backend's, and a row's lowest bits can change with the other rows of the call, as in the default backend |

A call outside the contract raises `ValueError`. The rules about the values of the selection
are not checked, because that would take a device-to-host sync per call.
`support.check_selection` checks them for debugging.

## How it works

Four kernels run per call, one compiled launch sequence for every batch size:

1. `UnionPrep` lists, for each group of 16 rows, the 4-token blocks that any of the rows
   selects, with a 64-bit mask that says which row takes which token.
2. `OrderPerm` sorts the work of each KV head so that large items start first, and pairs up rows whose
   selections are alike.
3. `GroupedAttention` computes attention over each group's list. Tokens that a row did not
   select are masked. Where neither row of a pair needs a stretch of 16 tokens, the products
   are skipped.
4. `RecomputeRows` repairs rows that were spoiled by a NaN or infinity they did not select. It
   normally finds nothing to do.

## Values that are not finite

The 16 rows of a group share one copy of the values. A row gives the tokens it did not select
the weight 0, but `0 * NaN` is NaN, so one bad value would spoil other rows of the group, even
rows of another request. `GroupedAttention` therefore flags an item whose output is not finite,
and `RecomputeRows` computes the bad rows of flagged items again, one at a time and from their
own tokens only. A repaired row can differ in its lowest bits from the same row in a call
without the bad value.

Without such a value this adds 0.04% to the time of a call, and the output bits are the same as
without the repair. With one it is much slower: a call of 7,616 rows took 21 to 36 ms instead of
2.9 ms, even if only one row selected the bad value.

## Memory

- The first call on a device loads the kernels and allocates about 50 MB of scratch memory,
  enough for the largest batch. It is kept until the process ends, and later calls allocate no
  scratch memory. A call without `out` still allocates its output.
- The first call cannot be inside a CUDA graph capture, so make one call with at least one row
  before it; otherwise the capture raises `RuntimeError`.
- All calls on a device share the scratch memory, so they run one after another. Calls from
  one thread may use different streams: a call waits for the previous one. Two threads may
  call at the same time if they use the same stream.
- The caller has to keep two cases apart: threads that use different streams, and a captured
  graph that is replayed on one stream while a call or another graph runs on a different one.
  Overlapping there gives wrong results without an error.
- The compiled kernels are kept in FlashInfer's on-disk CuTe DSL cache, so only the first
  process on a machine compiles them (about 8 seconds).
- A captured graph can be replayed with new values in the same tensors.

## Files

- `support.py`: shape limits and argument checks; no kernel imports
- `prep.py`: `UnionPrep` and `OrderPerm`
- `attention.py`: `GroupedAttention`
- `recompute.py`: `RecomputeRows`
- `primitives.py`: small helpers
- `backend.py`: scratch memory, compilation and the call
- [HANDWRITTEN_PTX.md](./HANDWRITTEN_PTX.md): every use of inline PTX and why

Example: `examples/experimental/sm120_bf16_prefill_qsa.py`. Tests:
`tests/experimental/test_sm120_bf16_prefill_qsa.py` (needs an SM120 GPU) and
`tests/experimental/test_sm120_bf16_prefill_qsa_cpu.py`.

`compute-sanitizer` reports no errors with `memcheck`, `initcheck`, `synccheck` and `racecheck`
on a call of 7,616 rows. `racecheck` takes about 8 minutes if it only checks this backend's
kernels (`--kernel-name kernel_substring=cutlass_kernel`). A block is only certain
to take a second work item if a call has more items than the GPU has SMs, so a small `racecheck`
run should also limit the number of blocks. A 300-row call on 4 blocks is clean too,
and so are calls with NaN values.
The K/V copies are ordered before the loads that follow by `cp.async.mbarrier.arrive`. Two
points about `racecheck` and that signal:

- It reports false races if the barrier's address is compiled as a register plus an offset.
  `barrier_arrive_after_copies` broadcasts the address within the warp to avoid that form, as
  `sparse_mla_sm120/kernels/cute_prefill/prefill_fp8.cuh` does.
- It does follow the signal: if the threads arrive without waiting for their copies, it
  reports the race.

## Benchmark

`benchmarks/experimental/bench_sm120_bf16_prefill_qsa.py` times this backend next to the
default one on the same synthetic inputs: median time of a call, with the L2 cache flushed
before each call. `shared` is the part of a row's blocks that all rows have
in common.

| Rows | Shared | Default, µs | This backend, µs | Speed-up |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 0% | 2,044 | 2,891 | 0.71× |
| 2,048 | 25% | 2,045 | 2,342 | 0.87× |
| 2,048 | 50% | 2,048 | 1,738 | 1.18× |
| 2,048 | 75% | 2,056 | 1,078 | 1.91× |
| 2,048 | 90% | 2,038 | 659 | 3.09× |
| 7,616 | 0% | 7,560 | 8,547 | 0.88× |
| 7,616 | 25% | 7,563 | 6,891 | 1.10× |
| 7,616 | 50% | 7,567 | 5,073 | 1.49× |
| 7,616 | 75% | 7,574 | 3,107 | 2.44× |
| 7,616 | 90% | 7,571 | 1,848 | 4.10× |

RTX PRO 6000 Blackwell Server Edition, SM clock locked at 2250 MHz, 65,280 tokens of context.

## Graduation

The graduation plan is in the tracking issue. It covers a stable backend that is still chosen
by name. The kernels serve one model shape, so this backend is not a candidate for `"auto"`.
That would also need:

- a rule that tells from the call whether the rows share enough for it to be faster;
- results on a second SM120 card;
- other page sizes and head counts.
