# Experimental qla_cute backend

Select `backend="qla_cute"` on the existing chunk_gated_delta_rule API.
This is explicit opt-in, warns once, and is qualified only on B300 SM103 with
148 SMs. It is forward only and JIT only. Stable default dispatch is retained.


Packed rank-three FP16/BF16 Q/K/V with head dimension 128 and Q/K sharing a shape; value heads are a multiple of query heads. Gates and beta are FP32, states are FP32 V-first, and offsets are int32/int64. Default scale and use_cp='auto' are the qualified path. The official matrix uses FP16, unnormalized Q, normalized K, linear gates and int64 offsets. The separate 171-case regression uses BF16 and log gates. The qualified bounds are T<=262144, Hq<=32, Hv<=64 and 1..32 sequences; storage must be 16-byte aligned and input/output buffers must be disjoint. All required representation conversions stay inside the call. States are read and written in the public V-first layout.

## Numerical scope and limitations

The numerical qualification assumes normalized K, activated beta in [0,1], and finite decay gates in (0,1] (or finite nonpositive log gates). Tensor Core operand staging, TF32-assisted inversion and input-dependent transition truncation are approximate. Output and final-state relative L2 error must each be <=0.005 against the independent FP32 reference on the recorded workloads; this is not an arbitrary-input or exact-arithmetic guarantee. In-kernel QK normalization, training, state pools, checkpoints, affine split and forced CP/non-CP modes are outside this contribution. This backend requires explicit g and beta tensors. Log2 gates are bounded below by -256 before the FP32 prefix scan; those individual decays already round to zero in FP32, while later local decay differences are retained. The FP16 recurrence keeps its lazy state scale in [1, 2) to avoid amplifying the update before FP16 conversion. The first state MMA halves the accumulator when the next scale lies in [0.5, 1). For stronger decay that retains the previous state, the kernel folds the decay into the accumulator.

## Dependencies and loading

Public CuTe DSL 4.8.0 and public TVM-FFI 0.1.16 are used.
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

## Gate sensitivity and performance limits

Remeasured official FP16 matrix: **1.2356x geometric mean** over all 120 configurations with the original uniform gates. The same 120 shapes with synthetic near-one gates give **0.9970x**. Speedup is unmodified native FlashInfer GDN prefill latency divided by candidate latency; values below 1 mean the candidate is slower. Both sides explicitly select their backend and retain `use_cp="auto"`.

| Shapes | Cases | Uniform gates GM | Near-one gates GM |
|---|---:|---:|---:|
| All official shapes | 120 | 1.2356x | 0.9970x |
| 1 sequence | 48 | 1.4570x | 1.0654x |
| 2–8 shorter/mixed sequences | 48 | 1.2555x | 1.0319x |
| 8 x 8192 | 8 | 0.8957x | 0.8299x |
| 16 x 8192 | 8 | 0.8568x | 0.8213x |
| 32 x 8192 | 8 | 0.8308x | 0.7942x |

The synthetic near-one gates use `exp(-u / 1024)` with the original uniform gate draws. Both regimes use the same official shapes, other tensors, and seeds. Uniform gates permit more transition truncation. Native FlashInfer was faster on average for each group with eight or more sequences of 8192 tokens under both gate distributions. Use the per-case results to check the shapes and gate regime of your workload.

The full paired matrix includes absolute latencies, and the JSON reports retain all seven samples per side and the output and state errors. Every candidate case passed the 0.005 relative L2 limit. [Paired matrix](../../../benchmarks/results/qla_cute_gate_sensitivity.md) · [Official samples](../../../benchmarks/results/qla_cute.json) · [Near-one samples](../../../benchmarks/results/qla_cute_near_one.json)

The separate BF16 log-gate regression passed 171/171 cases with 1.3370x geometric mean speedup. [BF16 results](../../../benchmarks/results/qla_cute_regression.json)

```bash
python benchmarks/bench_qla_cute.py --output results/qla_cute.json
python benchmarks/bench_qla_cute.py --gate-regime near-one --output results/qla_cute_near_one.json
```
