# Experimental qla_cute backend

Select `backend="qla_cute"` on the existing chunk_gated_delta_rule API.
This is explicit opt-in, warns once, and is qualified only on B300 SM103 with
148 SMs. It is forward only and JIT only. Stable default dispatch is retained.

Packed rank-three FP16/BF16 Q/K/V with head dimension 128 and Q/K sharing a shape; value heads are a multiple of query heads. Gates and beta are FP32, states are FP32 V-first, and offsets are int32/int64. Default scale and use_cp='auto' are the qualified path. The official matrix uses FP16, unnormalized Q, normalized K, linear gates and int64 offsets. The separate 171-case regression uses BF16 and log gates. The qualified bounds are T<=262144, Hq<=32, Hv<=64 and 1..32 sequences; storage must be 16-byte aligned and input/output buffers must be disjoint. All required representation conversions stay inside the call. States are read and written in the public V-first layout.

## Numerical scope and limitations

The numerical qualification assumes normalized K, activated beta in [0,1], and finite decay gates in (0,1] (or finite nonpositive log gates). Tensor Core operand staging, TF32-assisted inversion and input-dependent transition truncation are approximate. Output and final-state relative L2 error must each be <=0.005 against the independent FP32 reference on the recorded workloads; this is not an arbitrary-input or exact-arithmetic guarantee. In-kernel QK normalization, training, state pools, checkpoints, affine split and forced CP/non-CP modes are outside this contribution. This backend requires explicit g and beta tensors. Log2 gates are bounded below by -256 before the FP32 prefix scan; those individual decays already round to zero in FP32, while later local decay differences are retained. FP16 updates remain in physical state units to avoid inverse-decay amplification.

## Dependencies and loading

Public CuTe DSL 4.8.0 and public TVM-FFI 0.1.16 are used; the QSA native baseline additionally uses public cuDNN Frontend 1.33.0.
Compiled artifacts use FlashInfer's JIT cache directories; package sources may
be read-only. Compiled launchers are cached per process. This evaluation covers
single-stream inference and CUDA graph replay, not concurrent serving or model
startup/memory headroom.

## Validation and reproduction

```bash
python examples/qla_cute.py
pytest -q tests/experimental/test_qla_cute.py
python benchmarks/bench_qla_cute.py --output results.json
```

Rotating Q/K/V buffers follow the upstream get_num_rotating_buffers policy. Seven paired sample rounds alternate baseline/candidate order within each case, with three dry runs per sample; the executed order is saved alongside the raw timings. Qualification uses only candidate finite and relative-L2 results; native accuracy remains diagnostic.
Use public CUPTI Python >=13; CUDA-event fallback is not a qualified timing.
All conversion, selection and output/state work is inside the measured call.
Numerical references, inputs, compilation and startup are outside timing.

Integrated measurement: **1.236x geometric mean** across all 120
official configurations, 91 faster and 29 at parity or slower.
See `benchmarks/results/qla_cute.json` for raw samples and numerical errors and
`benchmarks/results/qla_cute.md` for every absolute before/after latency.
