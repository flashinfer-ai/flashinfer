# Nemotron MXFP8 local experts

Experimental GB300/SM103 operator for (hidden, intermediate) sizes (768, 4096)
and (1536, 7168),
16, 64 or 128 local experts, 512 global experts and top-k 10. Owner: helenn.
For Super with 16 local experts (EP32), input staging skips activation quantization
when all ten routes are padding or belong to other ranks.
It owns local kernels and workspace; the caller owns NVLS gather/reduce-scatter.
There is no distributed initialization, MCore dependency or automatic dispatch.

```python
from flashinfer.fused_moe.nemotron_mxfp8 import (
    pack_nemotron_mxfp8_weights,
    prepare_nemotron_mxfp8_local_experts,
    refit_nemotron_mxfp8_weights,
)

# Select the CUDA device first. Pack once per layer, before graph capture.
weights = pack_nemotron_mxfp8_weights(w1, s1, w2, s2)
plan = prepare_nemotron_mxfp8_local_experts(
    weights,
    max_tokens=ep_size * local_capacity,
    local_expert_offset=(512 // ep_size) * ep_rank,
)
plan.run(gathered_x, global_ids, probabilities, out=nvls_fp32_partial)

# After all readers finish, update once per layer on the current stream.
refit_nemotron_mxfp8_weights(weights, new_w1, new_s1, new_w2, new_s2)
```

## Contract

Canonical weights are contiguous E4M3 `[E,I,H]` / `[E,H,I]`.
Scales are unswizzled E8M0 bytes `[E,I,H/32]` / `[E,H,I/32]`.
Packing changes layout without requantization. Plans use exact gathered capacity
`T`, with BF16 input `[T,H]`, int64 global IDs `[T,10]`, FP32 probabilities
`[T,10]` and caller-provided FP32 output `[T,H]`. Tensors must be contiguous,
16-byte aligned, non-overlapping and on the selected CUDA device.

IDs must be -1 (padding) or in `[0,512)`. Routes outside the selected local
expert range contribute zero. Routing values are not scanned on the host.
Invalid contribution slots may contain stale data; assembly masks their loads.
`contribution_view()` borrows BF16 `[T,10,H]` storage for diagnostics.

The plan runs on the current stream. Warm before capture; keep plans, packed
weights and graph inputs/outputs alive until graphs are destroyed and queued
work completes. Separate buckets require separate plans. Packed weights may be
shared. Refit updates all plans sharing those weights and temporarily allocates
a replacement packed layer. Order every subsequent replay after the refit stream. Setup enqueues initialization and warmup on the
current stream. Before running or capturing on another stream, the caller must
order it after setup and any previous run, for example with
`execution_stream.wait_stream(setup_stream)`. A plan cannot run concurrently on
multiple streams. Separate plans on the same device must also execute serially:
the persistent grids use a device-wide software barrier requiring residency.
This restriction concerns concurrent expert plans, not independent mixer work.
`close()` releases storage without synchronizing.

## Computation

Fused input quantization/routing feeds fused FC1, hardware-tanh clamped squared
ReLU, MXFP8 activation quantization and FC2. The activation is
`(16 * tanh(max(z, 0) / 16))**2`. Detached cleanup resets workspace after compute;
FP32 assembly applies routing weights in slot order, with multiply/add separate.
No intermediate BF16 top-k reduction is performed.

Defaults preserve the research candidate: 152 workers, group hint 1024,
M128/N256/K128 tiles, one-CTA clusters, lookup scheduling, flag batch 1,
data padding 64 and scale padding 128. Pipeline stage calculation is unchanged.
`hardware_tanh=False` is a numerical attribution control.

Hardware tanh is the default within this explicitly selected experimental API;
it does not change activation defaults in other FlashInfer backends. To select
the software activation control, prepare a separate plan with
`hardware_tanh=False` before graph capture. The two plans compile separately.

## Hardware-tanh quality diagnostics

Paired full-model diagnostics compared software `libdevice.tanh` with
`tanh.approx.f32`, holding checkpoint weights and the surrounding activation
arithmetic fixed. These used a separate Triton activation implementation and
BF16 execution of dequantized checkpoint weights, rather than this CuTe MXFP8
operator. Both diagnostics used software / hardware / software passes; the
software repeats matched exactly in the recorded scores and predictions.

| Diagnostic | Software tanh | Hardware tanh |
| --- | --- | --- |
| PG-19 test perplexity, 131,072 scored tokens | 12.14870 | 12.15157 |
| MMLU 5-shot accuracy, 100 questions across 57 subjects | 80/100 | 81/100 |

The PG-19 sample used the first 64 books with at least 4,097 tokens in the
pinned `emozilla/pg19` test-file order. Each opening window scored 2,048 next
tokens after its context. The relative perplexity change was +0.0236%, with a
95% book-bootstrap interval of [-0.0409%, +0.0912%]. Next-token argmax changed
at 3.59% of scored positions; prediction changes are not an error rate.

The MMLU subset used five development examples from the same subject and
scored the A/B/C/D continuations without generating reasoning or using tools.
Two answers changed: one wrong-to-correct and one wrong-to-another-wrong.
There were no correct-to-wrong changes in this small sample.

These results found no statistically established aggregate perplexity
regression in the tested BF16 setting. They do not establish equivalence,
production MXFP8 quality, or downstream agent-task accuracy. Independent
full-checkpoint qualification of this operator remains outstanding; synthetic
kernel checks and own-eager/graph agreement cover different properties.

## Validation and provenance

Run `python tests/experimental/nemotron_mxfp8/test_plan_contract.py` for CPU contracts,
`python tests/experimental/nemotron_mxfp8/test_gpu.py` for SM103 reference/replay tests,
and `python examples/experimental/nemotron_local_experts.py` for a synthetic example.
The example is not a representative performance benchmark.

Adapted from research commit `52e7da3f4791f059b5840d4ec210c7556b70c421`, using
kernel-team snapshot `50d583aa0` and FlashInfer's existing shared primitives.
Unchanged MXFP8 kernel/epilogue methods and the FC2 destination descriptor are
reused directly; this package contains the Nemotron-specific overrides.
Shared MXFP8 staging hoists tail-branch temporaries for type-stable CuTe DSL
compilation. Research timing/debug paths are excluded. Private kernels target the
fixed local-expert configuration: no standalone FC1/FC2 diagnostics, alternate
geometry, quantized combine output or in-kernel top-k reduction. The fused
activation, lookup scheduler, pipeline sizing and detached cleanup are retained.

Nano and Super reference, poisoned-slot, changed-route and CUDA graph tests passed
on GB300 against this PR's SM100 vendor tree, including scales varying across
experts, rows and columns and the largest admitted group hint. These checks do
not establish independent full-checkpoint numerical qualification or downstream
task quality. Deployment performance is reported separately in the PR.

`run` accepts an optional `out`; omitting it allocates FP32 output. Pass the
NVLS output explicitly for allocation-free composition. `group_hint` must fit
a positive int32.
