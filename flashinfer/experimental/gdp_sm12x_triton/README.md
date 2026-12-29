# Experimental SM12x Triton GDP prefill

Owner: @YaoleWu. Tracking issue:
https://github.com/flashinfer-ai/flashinfer/issues/11027.

This JIT-only backend is an explicit opt-in of the existing public
`flashinfer.gdp_prefill.chunk_gated_delta_product` API; it never gets picked
by `backend="auto"`:

```python
import torch
from flashinfer.gdp_prefill import chunk_gated_delta_product

out = chunk_gated_delta_product(
    q, k, v, g=alpha, beta=beta,
    num_householder=3,
    cu_seqlens=cu_seqlens,
    use_qk_l2norm_in_kernel=True,
    backend="triton_sm12x",
)
```

The call emits the standard experimental warning once. The kernels are
self-contained Triton (no FLA import); the chunked formulation follows the
FLASH-Linear-Attention (MIT) gated delta product algorithm, 64-row chunks on
the expanded sub-token timeline.

## Qualified domain

- SM120 (validated on RTX PRO 5000 72GB, 110 SMs). SM121 (DGX Spark / GB10)
  passes the backend's capability check but is eligible only: it has not been
  validated against the reference tests yet.
- Packed THD input only: `q` `[T, H, K]`, `k`/`v` `[T * n, H, K/V]`,
  `g` `[T, H]` (linear-space `alpha` in `(0, 1]`, optional; non-positive
  values map to a finite zero-decay floor so they reset the state instead of
  producing NaN, and Triton's fp32 `exp2` flushes decay factors below the
  normal FP32 range to zero, so subnormal gates behave like zero decay),
  `beta` `[T * n, H]` (post-sigmoid, optional), `cu_seqlens`
  `[N + 1]` int32/int64 at real-token offsets. Strides are honored by copying
  to contiguous layout. When `cu_seqlens_cpu` is supplied, those host offsets
  define both the chunk tables and the device addressing used by the kernels
  (the device `cu_seqlens` is validated for device/rank/dtype/length, not
  compared value by value).
- `q` / `k` / `v` share one dtype (bfloat16 or float16); `num_householder`
  in 1..4; `K <= 128`; `V >= 16`. The Nemotron Shortcut shape
  (`n=3, K=128, V=64`) is the primary target.
- `use_qk_l2norm_in_kernel` (epsilon 1e-6), `initial_state` / `output_final_state`
  and `output` / `output_state` buffers.
- `initial_state` / `output_state` are FP32-or-16-bit state tensors:
  `[N, H, V, K]` dense, or `[P, H, V, K]` pools with `state_indices` read
  slots (slots outside the pool read as zero; the final state is written
  only to `state_indices` slots of `output_state`, and an explicit output pool
  is required with `output_final_state=True`). When returning both results,
  `output` and `output_state` must have disjoint byte spans, including any
  padding between rows or pool slots.
- Internally the state, the `h` chunk caches, the WY factors (`w`, `u`) and
  `v_new` are FP32; the FP32 dot products use Triton's `tf32x3` (3-pass TF32)
  precision. Only the BF16/FP16 inputs (`q`, `k`, `v`) and the `output` are
  16-bit, matching the reference algorithm's precision class.

## Not yet qualified

- No `backend="auto"` routing; callers opt in explicitly.
- CUDA Graph capture is rejected. The backend keeps one pinned CPU plan
  keyed by the actual sequence offsets and `num_householder`, so layers can
  share the same plan even when they receive separate offset tensors.
  Each eager call uploads a fresh device copy asynchronously. Omitting
  `cu_seqlens_cpu` still incurs a synchronous read of the device offsets.
  A later batch can evict the pinned source needed by a captured replay.
- `output_state_indices` and `rand_seed` (stochastic state rounding) remain
  cake-only and are rejected by the shared API validation.
- Performance is functional-first: not yet tuned for long sequences or
  multi-GPU serving; compare with the stable CAKE/GDN routes before using it
  in a serving path.

## Tests

```bash
pytest -q tests/experimental/test_gdp_sm12x_triton.py
```

The tests compare against an FP64 token-serial reference (output tolerance
1e-2/1e-2, final-state tolerance 5e-3/1e-3) over varlen packed inputs,
`n` in 1..4, `K` in {32, 64, 96, 128}, `V` in {32, 64, 128}, BF16/FP16,
unit gates, L2 normalization, in-place output/state buffers, BF16 state
pools and dense BF16-to-FP32 state conversion, `cu_seqlens_cpu`, and a state
pool with an invalid read slot.
