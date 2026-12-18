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
  `g` `[T, H]` (linear-space `alpha`, optional), `beta` `[T * n, H]`
  (post-sigmoid, optional), `cu_seqlens` `[N + 1]` int32/int64 at real-token
  offsets. Strides are honored by copying to contiguous layout.
- `q` / `k` / `v` share one dtype (bfloat16 or float16); `num_householder`
  in 1..4; `K <= 128`; `V >= 16`. The Nemotron Shortcut shape
  (`n=3, K=128, V=64`) is the primary target.
- `use_qk_l2norm_in_kernel` (epsilon 1e-6), `initial_state` / `output_final_state`
  and `output` / `output_state` buffers.
- `initial_state` / `output_state` are FP32-or-16-bit state tensors:
  `[N, H, V, K]` dense, or `[P, H, V, K]` pools with `state_indices` read
  slots (slots outside the pool read as zero; the final state is written
  only to `state_indices` slots of `output_state`, and an explicit output pool
  is required with `output_final_state=True`).
- Internally the state, the `h` chunk caches, the WY factors (`w`, `u`) and
  `v_new` are FP32; the FP32 dot products use Triton's `tf32x3` (3-pass TF32)
  precision. Only the BF16/FP16 inputs (`q`, `k`, `v`) and the `output` are
  16-bit, matching the reference algorithm's precision class.

## Not yet qualified

- No `backend="auto"` routing; callers opt in explicitly.
- CUDA graph capture: the host-side chunk table is derived from `cu_seqlens_cpu`
  when given, else from a device-to-host copy of `cu_seqlens`. Treat the route
  as eager-only until a graph-safe plan cache is added.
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
`n=1/3`, BF16/FP16, unit gates, L2 normalization, in-place output/state
buffers and a state pool with an invalid read slot.
