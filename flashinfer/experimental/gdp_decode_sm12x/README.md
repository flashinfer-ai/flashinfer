# Gated DeltaProduct decode and verification on SM12x

Both `flashinfer.gdp_decode.triton_gated_delta_product_mtp` and its Triton
backend are experimental. Importing and calling the function opts in. It
requires no environment flag and never participates in automatic dispatch,
autotuning or trace-apply. It leaves the Cake entry point unchanged.
See [#11027](https://github.com/flashinfer-ai/flashinfer/issues/11027) for
the Nemotron Shortcut use case and graduation plan.

## Verify a draft and resume at an accepted prefix

This example uses one live sequence and one padding row. The two-token
verification writes separate snapshots. The next decode reads the first
snapshot and commits to the original slot, discarding the second proposal.

```python
import torch
from flashinfer.gdp_decode import triton_gated_delta_product_mtp as decode

torch.manual_seed(42)
B, H, n = 2, 12, 3
pool = torch.zeros(3, H, 64, 128, device="cuda")
a_log = torch.zeros(H, device="cuda")
bias = torch.zeros_like(a_log)


def inputs(t):
    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    return dict(
        q=rand(B, t, H, 128),
        k=rand(B, t, n, H, 128),
        v=rand(B, t, n, H, 64),
        initial_state=pool,
        A_log=a_log,
        a=rand(B, t, H),
        dt_bias=bias,
        b=rand(B, t, n, H),
    )


active = torch.tensor([0, -1], device="cuda")
snapshots = torch.tensor([[1, 2], [-1, -1]], dtype=torch.int32, device="cuda")
out, _ = decode(
    **inputs(2), initial_state_indices=active, ssm_state_indices=snapshots
)
assert out.shape == (2, 2, 12, 64) and out[1].count_nonzero() == 0
assert pool[0].count_nonzero() == 0

next_out, _ = decode(
    **inputs(1),
    initial_state_indices=snapshots[:, 0],
    output_state_indices=active,
)
assert next_out.shape == (2, 1, 12, 64) and pool[0].count_nonzero() > 0
```

## Contract and limits

- SM120 or SM121, with Triton JIT. The decode tests passed on an RTX PRO
  5000 (SM120) and [a GB10 (SM121)](https://github.com/flashinfer-ai/flashinfer/pull/11104#issuecomment-8114112871).
  Use 1–16 tokens, 1–4 Householder updates, equal Q/K/V head counts,
  K=128 and V=64. An empty batch or window is a no-op.
- Q/K/V and the raw gates `a` and `b` share a BF16 or FP16 dtype.
  `A_log` is FP32. `dt_bias` accepts FP32, BF16 or FP16. Decay applies
  once per token. The kernel takes the sigmoid of `b` at each update.
  It uses the input precision directly, including FP16.
- The K-last state pool follows the Cake layout and alignment rules. The
  live recurrence stays in FP32. An FP16 pool rounds each store to nearest
  even, or stochastically with a one-element CUDA int64 `rand_seed`.
  Update the seed on the device before replay to change the random draw.
- Use int32 or int64 read and final-write indices, and int32 snapshots.
  Negative reads leave the output row untouched (zero if allocated here).
  A negative destination skips just that store. Only use valid slots or
  negative sentinels. A slot written by one row must be exclusive to it.
  Snapshots replace the final write. To read without writing, omit
  snapshots and set `disable_state_update=True`.
- To verify without first copying the live state into scratch, pass
  `state_checkpoints=scratch.flatten(0, 1)` for a separate contiguous
  `[rows, capacity, H, 64, 128]` tensor with the pool dtype. Set
  `ssm_state_indices[b, t] = scratch_rows[b] * capacity + t` for active
  rows. Use the allocated capacity even when verifying fewer tokens.
  For example, construct the indices once with
  `torch.add(steps[None, :], scratch_rows[:, None], alpha=capacity)`
  where both inputs are CUDA int32 tensors and `steps` runs from 0 to T−1.
  Share this index tensor across layers with the same layout. Stochastic
  stores still use the read slot in the live pool to select their noise.
- Warm up the desired shapes before CUDA graph capture. Preallocate `output`
  to preserve skipped rows. Downstream callers must select this function
  explicitly and supply the post-convolution inputs.
