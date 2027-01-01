# Experimental block-sparse DeCo attention

Opt in by calling `flashinfer.sparse_deco.sparse_deco_attention`. This JIT-only
forward path targets SM100, SM103 and SM120. It requires CUDA, the FlashInfer JIT
toolchain and the CuTe DSL dependencies of [dense DeCo](../../cute_dsl/attention/deco_attention/README.md).
It does not change dense attention or automatic backend selection.

```python
import torch
from flashinfer.sparse_deco import sparse_deco_attention

q, k, v = torch.randn(3, 1, 512, 2, 128, device="cuda", dtype=torch.bfloat16)
# Four query blocks per head. Each attends to two complete KV blocks.
ids = torch.tensor([[0, 1], [1, 2], [0, 2], [1, 3]], device="cuda", dtype=torch.int32)
ids = ids.expand(1, 2, 4, 2).contiguous()
out, lse = sparse_deco_attention(q, k, v, ids)
assert out.shape == q.shape and lse.shape == (1, 2, 512)
```

Use contiguous, 256-byte aligned BF16 inputs of equal shape [B, S, H, 128].
Only noncausal MHA and complete 128-token blocks are supported. Either block
size set to 64 raises `ValueError`. The caller supplies contiguous int32
indices [B, H, S/128, keep] on the same device. Each row must contain between
one and S/128 distinct, increasing block IDs in [0, S/128). Invalid IDs,
duplicates and out-of-order entries produce NaN only in the affected rows.

The kernel reuses rank-32 DeCo preparation. NVFP4 QK includes 64 compensation
channels. Online softmax uses DeCo's I-ExpCast and lazy rescaling with four
binades of headroom. The normalizer, natural-log LSE and V mean correction
use the E4M3 probabilities of the FP8 PV product. SM100 and SM103 use
tcgen05. Two softmax warp groups process alternating tiles of each list.
They pass each row's anchor to the next tile and accumulate PV in list
order. SM100 with mass voting off transfers each FP32 anchor and the
step number together in one 64-bit shared memory word. SM103 uses that
handoff with both switches off for H=1 and either B=1 or B=8 with fewer
than 2,560 blocks per sequence. It reads the word before waiting for QK
and retries a stale read. Other SM103 layouts use per-warp barriers.
With mass voting on, both architectures use barriers to share the anchor
and the row sum.

Q and its scales stay in tensor memory for the entire list. The
issuer stages the next K scales before waiting for the score buffer.
SM100 issues three K=64 QK products and SM103 issues two K=96 products
per tile. By default separate warps load K and V. SM100 uses five K
stages and five V stages. SM103 uses four K stages and six V stages.
QK completion releases K while PV and mean correction still own V.
For long single-head inputs on SM100 (B >= 8, H = 1, S >= 393216)
with both switches off, one warp loads K and V together and releases
each pair after PV and any pending mean correction.

Each FP32 tile weight is decomposed into three BF16 components. SM100
batches 16 tiles and issues one K=16 matrix product per component.
SM103 batches eight tiles and packs the three components into two K=16
products. Both use the original BF16 means and accumulate in FP32.
For nonzero weights below 2^-103 after rescaling, the kernel applies
the entire weight using FP32 FMA. The denominator uses the unsplit
FP32 weight. Batching changes the order of accumulation.
For H=1 both architectures also split the V scan over more threads, preserving
the dense token reduction order, the BF16 mean and the global V scale.
For H=1 and 131072 <= B * S <= 2097152, centered V encoding runs on a
side stream concurrently with Q/K preparation. Each host thread reuses
one stream per device. It joins the caller stream before attention.
Use a separate workspace for each concurrent call. A caller-provided
workspace must be a contiguous, 256-byte aligned 1D uint8 tensor on the
input device, disjoint from Q, K, V and the KV list. Non-overlapping
slices of the same allocation are allowed.
SM120 gathers selected K, V, scale and mean tiles with TMA and
reuses dense DeCo's warp-level MMAs. The SM120 prologue and the optional
mass vote round the 16-key sums to BF16. Starting with the second tile,
the default path reuses the normalizer's FP16 partial sums for V mean
correction. It combines each lane's two partials in FP32 and rescales
pending weights in FP32 when a row maximum changes. It combines up to
eight means, sending the high and middle parts of each weight to the BF16 MMA and adding the remaining
residual with FP32 FMA. Very small weights take the FP32 path in full.
The optional PV mask uses the original two-tile correction. Expect
small numerical differences across backends and KV traversal orders.
The output is BF16. Warm up each shape and option combination before graph capture.

### Numerical contract

For each query, let `S` be its selected blocks and `p[j]` the rounded
DeCo weight of a selected key in the final row scale. With both switches
off the kernel evaluates the following expression, up to rounding.
`v8[j]` denotes a dequantized centered value and `mean[b]` its block mean.

```text
mass[b] = sum(p[j] for j in b)
out = sum(sum(p[j] * v8[j] for j in b) + mass[b] * mean[b] for b in S)
out /= sum(mass[b] for b in S)
```

Only selected keys enter the numerator, normalizer and LSE. Reordering
reductions, rescaling pending weights and changing intermediate rounding
can change the last bits of the output or LSE. Compare identical packed
operands and identical lists when checking two implementations.

Both switches default to false and can be combined. These are the only
opt-in approximations on top of the DeCo arithmetic described above.
Reordering floating-point operations can change rounding.

* `pv_mass_skip` skips a 32-key PV product when all queries sharing the MMA
  assign the fragment at most 0.0008 times their prior mass after rescaling.
  The vote covers 128 rows on SM100/103 and 16 rows on SM120.
  The first tile establishes the normalizer. All probabilities still contribute
  to the denominator and any mean correction. Savings depend on the input.
* `skip_v_mean_compensation` directly encodes uncentered V into FP8 with one
  power-of-two scale. It omits both the per-block mean calculation and the
  correction. This can reduce accuracy on channels with a large offset.

### Benchmark

Run `python benchmarks/experimental/bench_sparse_deco.py --flash --switches`
to time a 10-second video shape. Its 63 latent frames of 45 by 80 tokens
give 226,800 video tokens, of which 1,771 complete blocks (226,688 tokens)
enter this benchmark. The 112 remaining tokens and all non-video tokens
are outside its scope. The primary synthetic benchmark times a single
head with shape [1, 226688, 1, 128] in BSHD order. Use `--batch-size 8`
to measure eight independently masked heads batched into one call.

The benchmark uses precomputed nested random masks. Each query block gets
an independent list. It rounds the requested counts to the nearest block
and reports the actual sparsity. Use `--batch-size`, `--seq-len` (a positive
multiple of 128) and `--heads` to test other shapes. For example, these
commands cover the batched comparison, a shorter video, multiple heads and
exactly divisible counts.

```bash
python benchmarks/experimental/bench_sparse_deco.py --batch-size 8 --flash --switches
python benchmarks/experimental/bench_sparse_deco.py --seq-len 115200
python benchmarks/experimental/bench_sparse_deco.py --batch-size 1 --seq-len 57344 --heads 8
python benchmarks/experimental/bench_sparse_deco.py --batch-size 1 --seq-len 40960 --heads 4
```

The benchmark measures eager attention with CUDA events. Dense DeCo and
the default sparse path consume the same prepared Q, K and V tensors.
All DeCo cases reuse preallocated output buffers, including the sparse LSE.
The raw-V option uses a separately prepared V. Quantization, mask selection,
communication and CUDA graph replay are outside the timing region.
Run the graph tests separately to check capture and replay.

Install FlashAttention-4 for `--flash`. On SM90 that option runs only the
separate FA3 and FA4 comparison and requires an FA3-enabled `sgl_kernel`
installation.

Add `--check-linear` to check the ratio of dense NVFP4 DeCo attention time
to default sparse attention time on the same device. The target is 4× at
75%, 5× at 80%, 20/3× at 85% and 10× at 90%. The 95% measurement and
optional approximations never contribute to the exit status.
