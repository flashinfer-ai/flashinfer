# Experimental qsa_ptx backend

Select `backend="qsa_ptx"` on the existing qsa_forward or qsa_indexed_forward API.
This is explicit opt-in, warns once, and is qualified only on B300 SM103 with
148 SMs. It is forward only and JIT only. Stable default dispatch is retained.

Complete bitmap/indexed QSA interface: original packed BF16 Q/K/V, head dimension 256, bitmap uint8 plus int32 metadata or existing int32 indices. Outputs are BF16 O, FP32 O before casting, and natural-log FP32 LSE in [Hq,T] layout. Empty selections return zero O and negative-infinity LSE. Selection processing is included; generating indexer/Top-K selections is not part of either API.

## Numerical scope and limitations

Qualified scope: B300, T=1..513, bitmap 12Q/1KV or 24Q/2KV, indexed 12Q/1KV, block size four. Metadata must describe a consistent packed partition; indexed four-slot blocks must not overlap, may be reordered, and use -1 padding. These device-value rules remain the upstream caller contract. Softmax/accumulation uses finite-precision Tensor Core operands and FP32 arithmetic. All three outputs meet the official atol=rtol=0.02 reference checks, including zero and negative scales; this is not bitwise-exact attention. Paged, FP8, FP4, backward and other architectures are outside scope.

Indexed inputs with a non-16-byte-aligned base address are copied into aligned storage before launch; aligned inputs retain the direct path. The copy is part of the public API and its measured GPU work. All four exported schedules keep scaled logits and running maxima in natural-log units. Only centered score differences are converted to base 2 for exponentiation; LSE adds the natural-log maximum to the natural logarithm of the exponential sum. This avoids overflowing a finite scale during an early base conversion.

## Dependencies and loading

Ships 4 SHA-256-checked PTX/host-adapter pairs covering 4 launch bindings, loaded through upstream load_inline_with_cubin and public TVM-FFI 0.1.16. Generation-toolchain modules are not runtime dependencies. Only the exported specializations are supported; missing bindings are rejected. CUDA must support the exported sm_103a PTX.
Compiled artifacts use FlashInfer's JIT cache directories; package sources may
be read-only. Compiled launchers are cached per process. This evaluation covers
single-stream inference and CUDA graph replay, not concurrent serving or model
startup/memory headroom.

## Validation and reproduction

```bash
python examples/qsa_ptx.py
pytest -q tests/experimental/test_qsa_ptx.py tests/experimental/test_qsa_ptx_review.py
python benchmarks/bench_qsa_ptx.py --output results.json
```

Five eager warmups precede three dry-run graph replays per sample. Seven paired sample rounds alternate baseline/candidate order within every case, and the executed order is saved with the raw timings. Both sides reuse the same fixed tensors under cold-L2 flushing.
Use public CUPTI Python >=13; CUDA-event fallback is not a qualified timing.
All conversion, selection and output/state work is inside the measured call.
Numerical references, inputs, compilation and startup are outside timing.

Integrated measurement: **3.497x geometric mean** across all 26
official configurations, 26 faster and 0 at parity or slower.
See `benchmarks/results/qsa_ptx.json` for raw samples and numerical errors and
`benchmarks/results/qsa_ptx.md` for every absolute before/after latency.
