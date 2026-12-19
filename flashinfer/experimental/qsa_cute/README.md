# Experimental qsa_cute backend

Select `backend="qsa_cute"` on the existing qsa_forward or qsa_indexed_forward API.
This is explicit opt-in, warns once, and is qualified only on B300 SM103 with
148 SMs. It is forward only and JIT only. Stable default dispatch is retained.

Complete bitmap/indexed QSA interface: original packed BF16 Q/K/V, head dimension 256, bitmap uint8 plus int32 metadata or existing int32 indices. Outputs are BF16 O, FP32 O before casting, and natural-log FP32 LSE in [Hq,T] layout. Empty selections return zero O and negative-infinity LSE. Selection processing is included; generating indexer/Top-K selections is not part of either API.

## Numerical scope and limitations

Qualified scope: B300, T=1..513, bitmap 12Q/1KV or 24Q/2KV, indexed 12Q/1KV, block size four. Metadata must describe a consistent packed partition; indexed four-slot blocks must not overlap, may be reordered, and use -1 padding. These device-value rules remain the upstream caller contract. Softmax/accumulation uses finite-precision Tensor Core operands and FP32 arithmetic. All three outputs meet the official atol=rtol=0.02 reference checks, including zero and negative scales; this is not bitwise-exact attention. Paged, FP8, FP4, backward and other architectures are outside scope.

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

Integrated measurement: **3.654x geometric mean** across all 26
official configurations, 26 faster and 0 at parity or slower.
See `benchmarks/results/qsa_cute.json` for raw samples and numerical errors and
`benchmarks/results/qsa_cute.md` for every absolute before/after latency.
