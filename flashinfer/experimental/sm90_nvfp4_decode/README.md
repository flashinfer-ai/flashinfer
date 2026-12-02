# Experimental SM90 NVFP4 paged decode (permuted page layout)

Both the API and its backend are experimental and may change or disappear without
deprecation. Calling the entry point is the opt-in (one `ExperimentalWarning` per
process); there is no automatic backend selection, no autotuning and no trace-apply.
JIT-only (never registered in `flashinfer/aot.py`). Tracking issue: #10098.

The release wheel on PyPI is built with `FLASHINFER_WHEEL_EXCLUDE_EXPERIMENTAL_SOURCES=1`, which
omits this package's `csrc/` (see `flashinfer/experimental/README.md`), so with that wheel the call
raises when it first compiles the kernel. Use a nightly wheel from https://flashinfer.ai/whl or a
source install.

## What it is

Paged GQA decode over an NVFP4 KV cache on SM90 (validated on H200 SXM and H200 NVL; H100 not yet
tested):

- `flashinfer.decode.sm90_nvfp4_batch_decode_with_kv_cache(query, kv_cache, workspace_buffer, block_tables, seq_lens, k_scale, v_scale, *, sm_scale=None, num_splits=None, out=None, lse=None, return_lse=False)`

FlashInfer has no fast NVFP4-KV decode on SM90 today (NVFP4 KV runs on `fa2` there, slower
than FP8). This kernel streams 64-token pages with TMA, rebuilds FP16 K and V^T in registers
by bit placement (no lookup tables, no shuffles) and runs both products on `wgmma`.

**Numbers are standard NVFP4**: E2M1 codes, one E4M3 scale per 16 values, an fp32 global
decode scale per tensor (`k_scale`, `v_scale`), the numbers that
`nvfp4_quantize_append_paged_kv_cache_with_slot_mapping` writes; only the byte layout differs.
Caches are written here by the pure-torch reference packer of the layout (`layout.quantize` +
`layout.pack_pages`); a CUDA quantize-on-write append for this layout, bit-identical in codes and
scale bytes to the stable NVFP4 append, is a follow-up PR. Why a separate API and not a backend of
an existing one: the page layout is a different contract from the stable NVFP4 cache
(`paged_kv_cache` + `kv_cache_sf`), so the decode cannot read caches written by the stable append
and vice versa.

## Supported surface

| | |
|---|---|
| GPU | compute capability 9.0 (`sm_90a`), CUDA 12.8+ (FlashInfer's JIT passes `--compress-mode=size`, an nvcc 12.8 option); validated on H200 SXM and H200 NVL, H100 not yet tested |
| head dim | 128 |
| query heads per kv head | 4 or 8 |
| page size | 64 tokens |
| query / output | bfloat16 (query is rounded to float16 inside the kernel) |
| query tokens per request | 1 |
| LSE | optional output, base 2 (FlashInfer convention) |

Not supported: sliding window, logits soft-cap, attention sinks inside the kernel, speculative
decode (`q_len_per_req > 1`), other head dims or ratios. Attention-sink tokens kept outside the
cache can be merged by the caller through the returned LSE (e.g. `flashinfer.cascade.merge_state`).
Preconditions not checked on the device: `1 <= seq_lens[b] <= 64 * max_num_pages`, and every
`block_tables[b, j]` with `64 * j < seq_lens[b]` is a valid page id in `[0, num_pages)` (the kernel copies those
pages by TMA without a range check, as FlashInfer's other paged kernels do). Checked on the host: `kv_cache` and
`workspace_buffer` start at 16-byte-aligned addresses on the query's device; `batch_size <= 65535`.

## Page layout contract

`kv_cache` is `uint8 [num_pages, num_kv_heads, 9216]`. Slot `s` is token offset `s % 64` of page
`s // 64`. Each `(page, kv head)` block is

| bytes | content |
|---|---|
| 0 .. 4095 | K codes: 64 token rows of 16 32-bit words (128 E2M1 codes per row) |
| 4096 .. 4607 | K scales: 64 x 8 E4M3 bytes, permuted |
| 4608 .. 8703 | V codes: 1024 32-bit words, each holding 2 dims x 4 tokens |
| 8704 .. 9215 | V scales: 64 x 8 E4M3 bytes, permuted |

Inside a word, a code `(s e1 e0 m)` occupies the FP16 bit positions of one of four slots
(A: value bits 9-11, sign 15; B: 6-8, 12; C: 0-2, 13; D: 3-5, 14; low and high halves), so a
masked word is the FP16 value times 2^-14. The exact positions are defined by executable code in
`layout.py` (`_k_layout`, `_v_layout`, `_k_scale_perm`, `_v_scale_perm`); `layout.pack_pages` writes
pages from `(page, head, offset, dim)` codes and scale bytes, `layout.unpack_pages` inverts it, and
`layout.dequantize` turns codes into values. The 9216-byte footprint per 64 tokens equals the stable NVFP4 cache's
(64 code bytes + 8 scale bytes per token for each of K and V).

## Example

See `examples/sm90_nvfp4_decode.py`. Tests: `tests/experimental/test_sm90_nvfp4_decode.py`
(packer round trip; decode vs an FP32 reference with ragged lengths, shuffled pages and NaN-poisoned
tails; CUDA Graph replay; rejected inputs). Benchmark: `benchmarks/bench_sm90_nvfp4_decode.py` (vs XQA FP8,
fa2 FP8 and fa2 NVFP4 on the same GPU).

## Workspace and CUDA Graphs

`workspace_buffer` holds the per-split partials (unused with one split);
`backend.workspace_size(batch, num_kv_heads, group_size, num_splits)` gives its size. A call is one launch when
`num_splits == 1` (the decode CTA writes the output and LSE) and two otherwise (decode, then the split merge); the
query is read by the decode kernel itself. With a
caller-owned workspace, `out` and a fixed `num_splits`, a call can be captured in a CUDA Graph
and replayed with new `seq_lens` values.

## Origin

Ported from the author's kv4-hopper project (Apache-2.0, https://github.com/thomaszhang2661/kv4-hopper), paged NVFP4
path only. Design, instruction-count analysis and measurements: J. Zhang, "Fast 4-bit KV-Cache Decoding on Hopper
GPUs Without FP4 Hardware", https://arxiv.org/abs/2611.30027.
