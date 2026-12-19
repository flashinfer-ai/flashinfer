# Experimental factorized Triton GDN prefill

[Tracker #10981](https://github.com/flashinfer-ai/flashinfer/issues/10981) · Owner @yaoyi1222

Only the backend is experimental. It may change or be removed without notice.
Explicitly select `backend="factorized_triton"` on the existing
`flashinfer.chunk_gated_delta_rule` API. This warns once and needs no environment
variable. Automatic routing, autotuning and trace-apply do not select this
backend, even with experimental auto-selection enabled. JIT only.

## Example

Install FlashInfer from this checkout, Triton (development target 3.8.0), and
CUTLASS DSL (development target 4.8.0, required for the native reference path
in public GPU tests). Run on an RTX 4090 (SM89) or RTX 5090 (SM120) with a
supported CUDA stack, and verify the GPU test cases ran rather than skipped.

```python
import torch
import flashinfer

n, hk, hv = 4096, 16, 32
with torch.device("cuda"):
    q, k = [
        torch.nn.functional.normalize(torch.randn(n, hk, 128), dim=-1).bfloat16()
        for _ in range(2)
    ]
    v = torch.randn(n, hv, 128, dtype=torch.bfloat16)
    pool = torch.zeros(3, hv, 128, 128, dtype=torch.bfloat16)
    out, final = flashinfer.chunk_gated_delta_rule(
        q, k, v,
        g=torch.full((n, hv), 0.98, dtype=torch.float32),
        beta=torch.rand(n, hv, dtype=torch.float32),
        initial_state=pool, output_state=pool, output_final_state=True,
        cu_seqlens=torch.tensor([0, n], dtype=torch.int32),
        state_indices=torch.tensor([1], dtype=torch.int32),
        output_state_indices=torch.tensor([2], dtype=torch.int32),
        backend="factorized_triton", use_cp=False,
    )
    print(out.shape, final[2].norm().item())
```

## Eligibility and fallback

- Single sequence, 2,048 through 16,384 packed tokens, Dk = Dv = 128,
  (Hk, Hv) = (8, 16) or (16, 32), Hq = Hk. Use contiguous BF16 Q/K/V
  and output, normalized Q/K, default scale and non-CP mode.
- Provide finite FP32 linear decay gates in (0, 1] and FP32 beta in [0, 1].
  Gates below the smallest positive FP32 subnormal (`1.4e-45`) are floored for
  numerical stability. Normalization and value ranges are caller preconditions.
  Device values are not copied to the host for eligibility checks.
- Use the same BF16 pool for initial and final states with separate contiguous
  int32/int64 read and write indices. Rows are dense [Hv, V, K] with optional
  padding between rows. A read of -1 starts from zero and a write of -1
  leaves the pool unchanged. Follow the public API's slot bounds and aliasing rules.
- On SM120 only, sparse writes accept a BF16 checkpoint pool, contiguous
  checkpoint starts and destination indices (-1 skips a slot), with a positive
  interval divisible by 64. No prefix offsets. SM89 checkpoint calls use native.
- Unsupported configurations, missing Triton and CUDA graph capture take the
  regular FlashInfer path, including its input validation and limitations.
  Kernel compilation and launch errors propagate. No retry after writes.

The producer shares KKᵀ and QKᵀ across the two value heads per key head.
It stores per-head transforms transposed. Four consumers per head apply
T to the residual V − diag(p) K Sᵀ for 32 value rows each, where p contains
within-chunk prefix products and S is the incoming state. Intermediate
rounding differs from native. Each call allocates current-stream scratch
of 132 bytes per token (rounded up to 32) per value head, up to 66 MiB.
No workspace is retained by the backend.

## Reproduce

```sh
python -m pytest -q tests/experimental/gdn_factorized_triton/
python benchmarks/bench_gdn_factorized_triton.py --tokens 4096 --hk 16
# SM120 only
python benchmarks/bench_gdn_factorized_triton.py --tokens 4096 --hk 16 --sparse
```

The benchmark checks dispatch and parity before timing both public entry points
in forward and reverse order. It requests CUPTI kernel timing with CUDA-event
fallback, warm cache, no CUDA graphs, excluding first-use compilation.
It reports operator latency, not service throughput.
