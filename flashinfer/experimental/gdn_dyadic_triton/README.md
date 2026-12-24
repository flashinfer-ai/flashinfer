# Experimental Dyadic-FP32 Triton GDN Prefill

Owner: @yaoyi1222. Tracking issue: https://github.com/flashinfer-ai/flashinfer/issues/11264.

Opt-in single-sequence BF16 GVA prefill backend (`backend="triton_dyadic"`) for
`chunk_gated_delta_rule`. Stable `backend="auto"` and `backend="flashinfer"`
never select this backend.

## Overview

- **Packed 32-token operators**: packs both the causal
  query-key operator and the transposed inverse triangular operator into a
  single 2,240 B/tile scratch buffer (1,056 BF16 + 32 FP32 prefix products),
  recomputing exclusive suffixes locally in `_consume`.
- **Underflow-safe dyadic FP32 decay (`dyadic_fp32`)**: forms all intra-chunk
  decay ratios via a 5-level binary product tree in FP32 with zero `.f64`
  instructions in generated PTX, handling exact zeros and subnormal gates
  (`g = 0`, `g = 1e-12`) without `log(0)` NaN/Inf.
- **Zero-copy paged state adapter**: supports separate `state_indices` and
  `output_state_indices` (`-1` reads zero or skips write) and CUDA graph
  capture.

## Supported Domain

- CUDA GPU (SM80+, verified on H200 SM90 and RTX 5090 SM120)
- Single sequence (`cu_seqlens` of shape `(2,)`), `D = 128`, 2:1 GVA
  (`Hv = 2 * Hk`), contiguous last dimension
- BF16 `q`, `k`, `v`; BF16 or FP32 `g`, `beta`, `initial_state`, `output_state`
- `gate_domain` in `{"linear", "log"}`, optional `use_qk_l2norm_in_kernel=True`
- `use_cp` not `True`, no state checkpoints, no fused raw-gate/logit inputs

## Example

```python
import torch
from flashinfer.gdn_prefill import chunk_gated_delta_rule

n, hk, hv, d = 4096, 16, 32, 128
q = torch.randn(n, hk, d, device="cuda", dtype=torch.bfloat16)
k = torch.randn(n, hk, d, device="cuda", dtype=torch.bfloat16)
v = torch.randn(n, hv, d, device="cuda", dtype=torch.bfloat16)
g = torch.full((n, hv), 0.995, device="cuda", dtype=torch.float32)
beta = torch.full((n, hv), 0.5, device="cuda", dtype=torch.float32)
cu_seqlens = torch.tensor([0, n], device="cuda", dtype=torch.int64)

out, final_state = chunk_gated_delta_rule(
    q,
    k,
    v,
    g=g,
    beta=beta,
    cu_seqlens=cu_seqlens,
    output_final_state=True,
    use_qk_l2norm_in_kernel=True,
    backend="triton_dyadic",
)
```
