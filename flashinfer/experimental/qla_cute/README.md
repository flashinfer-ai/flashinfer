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

The FP16 geometric-mean speedup over 120 official configurations is **1.2064x**. The same shapes with synthetic near-one gates reach **1.0372x**. Speedup divides unmodified native FlashInfer GDN prefill latency by candidate latency. Both backends use `use_cp="auto"`.

| Shapes | Cases | Uniform gates GM | Near-one gates GM |
|---|---:|---:|---:|
| All official shapes | 120 | 1.2064x | 1.0372x |
| 1 sequence | 48 | 1.4160x | 1.1132x |
| 2–8 shorter or mixed sequences | 48 | 1.2220x | 1.0702x |
| 8 × 8192 tokens | 8 | 0.8859x | 0.8608x |
| 16 × 8192 tokens | 8 | 0.8490x | 0.8490x |
| 32 × 8192 tokens | 8 | 0.8260x | 0.8273x |

Against the prior PR revision (`a6042450`) in a same-GPU retest, the new recurrence reached **1.0386x** with synthetic near-one gates and **0.9760x** with official uniform gates. These ratios divide the prior candidate latency by the new candidate latency.

The synthetic near-one gates use `exp(-u / 1024)` with the original uniform draws. Both regimes use the same official shapes, other tensors, and seeds. Native FlashInfer was faster on average for each 8192-token group with 8, 16, or 32 sequences under both gate distributions.

All 240 FP16 cases passed. The maximum candidate relative L2 error across the output and final state was 0.000581. The JSON reports retain all seven samples per side. [Paired matrix](../../../benchmarks/results/qla_cute_gate_sensitivity.md) · [Official samples](../../../benchmarks/results/qla_cute.json) · [Near-one samples](../../../benchmarks/results/qla_cute_near_one.json)

The prior BF16 log-gate measurement at `43b72765` passed **171/171** cases with **1.3370x** geometric-mean speedup against native FlashInfer. [BF16 results](../../../benchmarks/results/qla_cute_regression.json)

```bash
python benchmarks/bench_qla_cute.py --output results/qla_cute.json
python benchmarks/bench_qla_cute.py --gate-regime near-one --output results/qla_cute_near_one.json
```
