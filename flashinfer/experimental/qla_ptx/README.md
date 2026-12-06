# Experimental qla_ptx backend

Select `backend="qla_ptx"` on the existing chunk_gated_delta_rule API.
This is explicit opt-in, warns once, and is qualified only on B300 SM103 with
148 SMs. It is forward only and JIT only. Stable default dispatch is retained.
Selection is explicit only: FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1 does not make dispatch, autotuning or trace-apply select qla_ptx. Explicit backend="qla_ptx" requires no environment-variable gate.

Packed rank-three FP16/BF16 Q/K/V with head dimension 128 and Q/K sharing a shape; value heads are a multiple of query heads. Gates and beta are FP32, states are FP32 V-first, and offsets are int32/int64. Default scale and use_cp='auto' are the qualified path. The official matrix uses FP16, unnormalized Q, normalized K, linear gates and int64 offsets. The separate 171-case regression uses BF16 and log gates. The qualified bounds are T<=262144, Hq<=32, Hv<=64 and 1..32 sequences; storage must be 16-byte aligned and input/output buffers must be disjoint. All required representation conversions stay inside the call. States are read and written in the public V-first layout.

## Numerical scope and limitations

The numerical qualification assumes normalized K, activated beta in [0,1], and finite decay gates in (0,1] (or finite nonpositive log gates). Tensor Core operand staging, TF32-assisted inversion and input-dependent transition truncation are approximate. Output and final-state relative L2 error must each be <=0.005 against the independent FP32 reference on the recorded workloads; this is not an arbitrary-input or exact-arithmetic guarantee. In-kernel QK normalization, training, state pools, checkpoints, affine split and forced CP/non-CP modes are outside this contribution. FP16 gates are floored, after conversion to linear space, to the smallest positive normal FP32 value before the PTX logarithm; this is a numerical approximation that keeps subnormal inputs finite. Only shapes and launch variants exported for the selected module/dtype are supported. FP16 Hq=8/Hv=24 has no exported path and raises NotImplementedError; BF16 Hq=8/Hv=24 remains supported.

## Dependencies and loading

Ships one Deflate-compressed ZIP resource containing 188 unique SHA-256-checked PTX programs and one shared C++ launcher covering 238 launch bindings. Nine duplicate programs are shared by digest. Programs are read directly into memory from the archive; no extraction or writes to the package directory are required. Each program retains its original export digest. The launcher consolidates 197 former adapters into 30 ABI variants selected at compilation; common validation helpers are shared. PTX bytes, TMA encodings, argument order and PDL launch settings are preserved. The cache key includes the PTX digest, shared launcher digest and ABI variant. Loading uses upstream load_inline_with_cubin and public TVM-FFI 0.1.16. Generation-toolchain modules are not runtime dependencies. Only exported specializations are supported; missing bindings are rejected. CUDA must support sm_103a PTX. Install a CUDA toolkit providing headers; if automatic discovery fails, set CUDA_HOME before starting Python. Flag buffers grow geometrically. Retired buffers preserve captured graph addresses, and their combined capacity stays below the current buffer capacity per dtype/device pool.
Compiled artifacts use FlashInfer's JIT cache directories; package sources may
be read-only. Compiled launchers are cached per process. This evaluation covers
single-stream inference and CUDA graph replay, not concurrent serving or model
startup/memory headroom.

## Validation and reproduction

```bash
python examples/qla_ptx.py
pytest -q tests/experimental/test_qla_ptx.py
python benchmarks/bench_qla_ptx.py --output results.json
```

Rotating Q/K/V buffers follow the upstream get_num_rotating_buffers policy with seven measured replays on both sides. Timing order alternates per case.
Use public CUPTI Python >=13; CUDA-event fallback is not a qualified timing.
All conversion, selection and output/state work is inside the measured call.
Numerical references, inputs, compilation and startup are outside timing.

Integrated measurement: **1.211x geometric mean** across all 120
official configurations, 81 faster and 39 at parity or slower.
See `benchmarks/results/qla_ptx.json` for raw samples and numerical errors and
`benchmarks/results/qla_ptx.md` for every absolute before/after latency.
