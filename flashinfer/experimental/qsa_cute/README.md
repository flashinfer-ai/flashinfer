# Experimental qsa_cute backend

Select `backend="qsa_cute"` on the existing qsa_forward or qsa_indexed_forward API.
This is explicit opt-in, warns once, and is qualified only on B300 SM103 with
148 SMs. It is forward only and JIT only. Stable default dispatch is retained.

The bitmap and indexed APIs accept packed BF16 Q/K/V with head dimension 256. Selection uses a uint8 bitmap with int32 metadata or existing int32 indices. Both return `(out, out_fp32, lse)`. CuTe provides the BF16 output, its FP32 value before casting and FP32 natural-log LSE in `[Hq, T]` layout. The cuDNN backend may return `None` for `out_fp32`. Empty selections return zero output and negative-infinity LSE. The backend consumes the supplied selections.

## Numerical scope and limitations

The packed APIs support T=1..513 on B300, bitmap 12Q/1KV or 24Q/2KV, indexed 12Q/1KV, block size four. Metadata must describe a consistent packed partition. Indexed four-slot blocks must not overlap, may be reordered, and use -1 padding. These device-value rules remain the upstream caller contract. Softmax and accumulation use finite-precision Tensor Core operands and FP32 arithmetic. All three outputs meet the official atol=rtol=0.02 reference checks, including zero and negative scales. FP8, FP4, backward and other architectures are outside scope.

## Paged decode

Call the experimental `flashinfer.qsa.qsa_paged_decode` directly to run the
CuTe attention stage on B300. One BF16 query per request attends to selected
KV positions in a context of up to 262,144 tokens. The operation supports
1–64 requests, 12 query heads, one KV head, dimension 256, 16 tokens per
page and a fixed score scale of 1/16. It reads separate or interleaved K/V
pages and returns BF16 output and FP32 natural-log LSE.

The selection tensor contains 2,051 request-local token slots per row.
Provide unique IDs and pad with -1. Omit the count column. Each query
uses its request ID to look up a page-table row. The kernel masks future
tokens and missing pages. Empty rows yield zero output and negative-infinity LSE.

```python
import torch
from flashinfer.qsa import qsa_paged_decode

q = torch.randn(1, 12, 256, device="cuda", dtype=torch.bfloat16)
kv = torch.randn(512, 2, 16, 1, 256, device="cuda", dtype=q.dtype)
table = torch.arange(512, device="cuda", dtype=torch.int32).view(1, 512)
requests = torch.zeros(1, device="cuda", dtype=torch.int32)
positions = torch.tensor([8191], device="cuda", dtype=torch.int64)
selected = torch.full((1, 2051), -1, device="cuda", dtype=torch.int32)
selected[0, :2048] = torch.arange(0, 8192, 4, device="cuda", dtype=torch.int32)
out, lse = qsa_paged_decode(q, *kv.unbind(1), table, requests, positions, selected)
```

Warm up each shape and layout before graph capture. The compiled kernel cache
retains specializations for the process lifetime. Two launches compute and merge
FP32 partials. Their temporary storage is `B * splits * 12 * 257 * 4` bytes.
Replay reads the current page table, query positions and selected IDs.

Run `pytest -q tests/experimental/test_qsa_cute_decode.py` for the FP32
reference and graph checks. Run
`python benchmarks/bench_qsa_cute_decode.py --output decode.json` to compare
against the B12x sparse paged attention stage on the same B300. This uses
the B12x TP2 decode grid and its reference selector. Both sides start with
the same selected positions and include cache reads, attention, reduction
and LSE. The benchmark excludes compression, selection and host dispatch.
It measures seven alternating pairs of cold-L2 CUDA graph replays with CUPTI.

## Dependencies and loading

Public CuTe DSL 4.8.0 and public TVM-FFI 0.1.16 are used; the QSA native baseline additionally uses public cuDNN Frontend 1.33.0.
Compiled artifacts use FlashInfer's JIT cache directories; package sources may
be read-only. Compiled launchers are cached per process. This evaluation covers
single-stream inference and CUDA graph replay, not concurrent serving or model
startup/memory headroom.

## Compilation and CUDA graphs

Both `qsa_kernel.run` and `qsa_tc.run_tc` compile static specializations keyed by
complete tensor shapes, strides, dtypes, device and launch configuration. A new
T, bitmap width NB or indexed width W can trigger another compile that takes
seconds. Warm every exact geometry and selection format eagerly on the intended
device before CUDA graph capture; first-use compilation and per-device dummy
allocation are not supported inside capture. Each process retains its compiled
specializations and per-device dummy buffers for its lifetime, without eviction.
Applications must budget for the set of shapes they warm; these measurements do
not qualify unlimited-shape cache growth, first-use latency or model memory fit.

All selection and metadata tensor base addresses must be 16-byte aligned, just
like Q/K/V. Misaligned contiguous views are rejected before kernel loading.

## Validation and reproduction

```bash
python examples/qsa_cute.py
pytest -q tests/experimental/test_qsa_cute.py tests/experimental/test_qsa_cute_review.py
python benchmarks/bench_qsa_cute.py --output results.json
```

Five eager warmups precede three dry-run graph replays per sample. Seven paired sample rounds alternate baseline/candidate order within every case, and the executed order is saved with the raw timings. Both sides reuse the same fixed tensors under cold-L2 flushing.
Use public CUPTI Python >=13; CUDA-event fallback is not a qualified timing.
All conversion, selection and output/state work is inside the measured call.
Numerical references, inputs, compilation and startup are outside timing.

The prior three-output API measurement reached **3.654x geometric mean**
across all 26 official configurations and was faster in all 26.
See `benchmarks/results/qsa_cute.json` for raw samples and numerical errors and
`benchmarks/results/qsa_cute.md` for every absolute before/after latency.
