# Experimental SM90 Mamba2 SSD Prefill Backend

**Status:** Experimental (JIT-only, not AOT-compiled).
**Tracking issue:** https://github.com/flashinfer-ai/flashinfer/issues/9563
**Graduation target:** Graduate into `flashinfer.mamba` after vLLM / SGLang Hopper serving validation and closure of deferred state-slot / checkpointing / strided-view items tracked in #9563.

This backend implements the Mamba2 Structured State-Space Duality (SSD) chunked prefill forward pass (`chunk_size = 128`) in native Hopper (SM90a) CUDA using TMA (`cp.async.bulk.tensor`), WGMMA (`wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16`), and split-BF16 FP32 accumulation.

## How to Opt In

Select the backend explicitly through the public `flashinfer.mamba.ssd_combined_fwd` API (no environment variable required; emits `ExperimentalWarning` once per process):

```python
import torch
from flashinfer.mamba import ssd_combined_fwd

B, T, H, G, D, N = 1, 5350, 32, 1, 64, 128
dev = torch.device("cuda")

x = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=dev)
dt = torch.randn(B, T, H, dtype=torch.float32, device=dev)
A = -torch.rand(H, dtype=torch.float32, device=dev) - 0.1
B_proj = torch.randn(B, T, G, N, dtype=torch.bfloat16, device=dev)
C_proj = torch.randn(B, T, G, N, dtype=torch.bfloat16, device=dev)
D_skip = torch.randn(H, dtype=torch.bfloat16, device=dev)
dt_bias = torch.randn(H, dtype=torch.float32, device=dev)

out, final_states = ssd_combined_fwd(
    x,
    dt,
    A,
    B_proj,
    C_proj,
    D=D_skip,
    dt_bias=dt_bias,
    dt_softplus=True,
    state_dtype=torch.float32,
    backend="sm90_cuda",
)
```

To allow `backend="auto"` on SM90a GPUs to select `"sm90_cuda"`, opt in via:

```bash
export FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1
```

Without that environment variable, `backend="auto"` never silently selects an experimental backend.

Direct package access is also available for unit testing and benchmarking:

```python
from flashinfer.experimental.sm90_ssd_combined import sm90_ssd_combined_fwd
```

## Qualified Contract & Limitations

### Supported
- **Architecture:** NVIDIA Hopper SM90a (`is_sm90a_supported`, CUDA >= 12.3).
- **Layout:** Contiguous tensors only.
  - `x`, `out`, `z`: `[batch, seq_len, nheads, headdim]` (`bfloat16`; `x` 16B aligned, `out`/`z` 4B aligned).
  - `B`, `C`: `[batch, seq_len, ngroups, dstate]` (`bfloat16`, 16B aligned).
  - `dt`: `[batch, seq_len, nheads]` (`float32` or `bfloat16`).
  - `dt_bias`: optional `[nheads]` (`float32` or `bfloat16`, independent of `dt`).
  - `A`: `[nheads]` (`float32`).
  - `dt_limit`: `(dt_min, dt_max)` with non-NaN bounds and `dt_min <= dt_max` (and `dt_max > 0` when `dt_softplus=True`).
  - `D`: optional `[nheads]` or `[nheads, headdim]` (`bfloat16`).
  - `initial_states`, `final_states`: optional `[batch, nheads, headdim, dstate]` (batched) or `[num_seqs, nheads, headdim, dstate]` (packed varlen), in `float32`, `bfloat16`, or `float16`.
- **Shapes:** Any positive `seq_len` (including partial trailing chunks and `seq_len < 128`), `headdim % 8 == 0`, `dstate % 8 == 0`, `nheads % ngroups == 0`.
- **Packed varlen (`batch == 1`):**
  - `cu_seqlens` (contiguous `int32` `[num_seqs + 1]`, non-decreasing from `0` to `seq_len`, including empty `0`-length sequences), or
  - `seq_idx` (contiguous `int32`/`int64` `[1, seq_len]`, non-decreasing sequence IDs in `[0, num_seqs)`). When `cu_seqlens` is omitted, the sequence count `num_seqs` must be provided via `num_seqs`, `initial_states.shape[0]`, or `final_states.shape[0]`.
  - Metadata is derived on-device with zero host sync (CUDA-Graph safe, including mutated `cu_seqlens` across graph replays). Because device-side metadata values are not synchronized to the host, malformed `cu_seqlens` or `seq_idx` values (negative, out-of-range, non-monotonic, `cu_seqlens[0] != 0`, or `cu_seqlens[-1] != seq_len`) are not rejected on the host: execution remains memory-safe, and the resulting outputs and final states are undefined.
- **Numerics & execution:** Compiled with `use_fast_math=False`; bitwise deterministic across runs; all scratch buffers are stream-owned per call (safe under concurrent CUDA streams and CUDA Graph capture/replay).

### Deferred / Unsupported (fail closed)
Calls using any of the following raise `ValueError` under `backend="sm90_cuda"` and return `False` from `support.sm90_ssd_combined_requirement(..., backend="auto")`:
- State checkpointing (`checkpoint_token_indices`, `checkpoint_state_slots`, `checkpoint_states`).
- Paged state-pool slot routing (`initial_state_slots`, `final_state_slots`, `initial_state_flags`, `null_slot_id != -1`).
- Precomputed Cake-specific varlen metadata (`chunk_indices`, `chunk_offsets`, `seq_chunk_cumsum`, `update_seq_chunk_cumsum=True`).
- Non-contiguous / outer-strided tensor views.

## Implementation Overview

The backend selects dynamically between two WGMMA/TMA pipelines based on intermediate state footprint and SM count:

1. **Super-chunk streaming path** (activated when `dstate <= 128`, 16B-aligned `out`/`z`, and chunk-state footprint `> 16 MiB`):
   `K1_sc` (fused cumsum + super-chunk state) → `K2_sc` (super-chunk state scan) → `K3a` (batched `C @ B^T`) → `K3b_sc` (fused super-chunk scan + skip + SiLU gate).
2. **4-kernel path** (small/short sequences or `dstate > 128`):
   `K1` (fused cumsum + chunk state) → `K2` (chunk state scan) → `K3a` (`C @ B^T`) → `K3b` (chunk scan + skip + SiLU gate).

Internal state accumulation, causal decay masking, and WGMMA split-BF16 decomposition stay in FP32; low-precision state dtypes (`bf16`/`fp16`) convert only at initial-state load and final-state store boundaries.

## Validation and Benchmarking

```bash
# Containment policy tests (CPU-only)
pytest tests/experimental/test_containment.py -q

# Full GPU correctness, stress, varlen, CUDA Graph, and dispatch tests (requires SM90a)
pytest tests/experimental/test_sm90_ssd_combined.py -q

# CPU-only lane (must pass with no GPU visible)
CUDA_VISIBLE_DEVICES="" pytest tests/experimental/test_sm90_ssd_combined.py -q

# Reproducible benchmark (SM90 CUDA vs Triton reference)
python benchmarks/bench_sm90_ssd_combined.py
```

## Graduation Checklist

Before graduating out of `flashinfer/experimental/`:
1. Complete vLLM / SGLang Hopper serving qualification (including outer-strided views, paged state slots, and checkpointing as needed).
2. Add AOT registration in `flashinfer/aot.py` and trace coverage if required.
3. Move tests from `tests/experimental/` to `tests/mamba/` and remove the `@experimental_backend` gate.
