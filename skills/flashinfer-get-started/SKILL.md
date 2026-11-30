---
name: flashinfer-get-started
description: "Use when choosing which FlashInfer API, wrapper or backend to call for a model and GPU: paged or ragged attention, MLA, fused MoE, or FP8/FP4 GEMM. Asks for model, GPU, precision and workload first."
license: Apache-2.0
metadata:
  author: "FlashInfer Team"
  tags:
    - flashinfer
    - getting-started
    - attention
    - mla
    - moe
    - fp8
    - fp4
    - gpu
---

# Getting Started with FlashInfer APIs

## Purpose

Point a FlashInfer user at the existing public API and documentation page that fits their
model and hardware, with a minimal call pattern they can adapt. FlashInfer exposes many
kernels and backends, and the right entry point depends on a few facts about the workload.
Collect those facts, route to one API family, and state only the constraints that the
installed release's documentation or source supports.

## Prerequisites

- No GPU, credentials or installed software are needed to give guidance.
- Constraint checks in Step 4 run on the user's machine with FlashInfer installed; print the
  commands for the user to run instead of running them, unless the user asks you to.

## Limitations

This skill covers choosing and calling an API. It does not cover:

- wiring FlashInfer into vLLM, SGLang, TensorRT-LLM or another serving framework;
- diagnosing build, JIT, import or kernel failures, or filing bug reports;
- writing, benchmarking or reviewing FlashInfer kernels (contributor work).

If the request is one of these, say it is outside this skill and answer from general
knowledge or the relevant project's documentation instead of forcing an API recommendation.

The API names, backend lists and architecture gates below were checked against FlashInfer
`main` in November 2026. FlashInfer changes quickly, so the installed release's docstrings
and predicates take precedence over this file.

## Inputs

Ask only for the facts that change the answer, in one message. Skip any the user already gave.

| Fact | Why it matters |
|------|----------------|
| Model or attention type (MHA, GQA/MQA, MLA; MoE or dense) | Selects the API family; MLA and MoE have their own APIs |
| GPU model or compute capability | Backends are gated by architecture (see "Check constraints") |
| Precision of activations, KV cache and weights (fp16, bf16, fp8, nvfp4, mxfp4/mxfp8) | Selects the GEMM/MoE function and KV-cache data type |
| Workload shape: prefill, decode or mixed; batch size; sequence lengths; paged KV cache or contiguous tensors; head counts and head dim; page size | Selects single vs batch, paged vs ragged, and plan parameters |
| FlashInfer version (`python -c "import flashinfer; print(flashinfer.__version__)"`) | APIs and backend support change between releases |

When the user gives enough to decide, answer directly instead of asking. When a missing fact
would change the recommendation, ask for it rather than guessing a backend or dtype.

## Instructions

### Step 1: Confirm installation basics

FlashInfer installs as `pip install flashinfer-python` (the package is not named
`flashinfer`). Per the installation docs (https://docs.flashinfer.ai/installation.html) it
is Linux only and built on PyTorch; check that page for the Python and CUDA versions of the
installed release. `flashinfer download-kernels` optionally installs pre-built kernels
matching the installed `flashinfer-python`; without them kernels are downloaded or
JIT-compiled on first use, so the first call can be slow. Mention this only if the user is
setting up a new environment or worried about first-call latency.

### Step 2: Route the use case to an API family

Pick one row. Each documentation page lists the full API and its constraints.

| Use case | Start with | Docs |
|----------|-----------|------|
| One request, decode against a contiguous KV cache | `flashinfer.single_decode_with_kv_cache` | https://docs.flashinfer.ai/api/attention.html |
| One request, prefill or append | `flashinfer.single_prefill_with_kv_cache` | same |
| Batched decode, paged KV cache | `flashinfer.BatchDecodeWithPagedKVCacheWrapper` | same |
| Batched prefill or append, paged KV cache | `flashinfer.BatchPrefillWithPagedKVCacheWrapper` | same |
| Batched prefill, contiguous (ragged) Q/K/V without a page table | `flashinfer.BatchPrefillWithRaggedKVCacheWrapper` | same |
| Mixed prefill and decode requests in one launch | `flashinfer.BatchAttention` | same |
| Writing new K/V into a paged cache | `flashinfer.append_paged_kv_cache` | https://docs.flashinfer.ai/api/page.html |
| MLA decode or incremental prefill (DeepSeek-style, absorbed projections) | `flashinfer.mla.BatchMLAPagedAttentionWrapper` | https://docs.flashinfer.ai/api/attention.html (flashinfer.mla) |
| MLA prefill without weight absorption | a prefill wrapper with separate `head_dim_qk` / `head_dim_vo` (for example `BatchPrefillWithRaggedKVCacheWrapper.plan`) | same |
| Fused MoE layer | `flashinfer.fused_moe.MoELayer` (unified API), or the per-backend functions such as `cutlass_fused_moe` and the `trtllm_*_moe` family | https://docs.flashinfer.ai/api/fused_moe.html |
| FP8 GEMM | `flashinfer.mm_fp8`, `flashinfer.bmm_fp8`; block/group-scaled variants in `flashinfer.gemm` (e.g. `gemm_fp8_nt_groupwise`) | https://docs.flashinfer.ai/api/gemm.html |
| FP4 / MXFP8 GEMM | `flashinfer.mm_fp4`, `flashinfer.mm_mxfp8` | same |
| Quantizing activations or weights to FP4/MXFP8 | `flashinfer.fp4_quantize`, `nvfp4_quantize`, `mxfp4_quantize`, `mxfp8_quantize` | https://docs.flashinfer.ai/api/fp4_quantization.html and https://docs.flashinfer.ai/api/quantization.html |

For paged and ragged layouts (NHD vs HND, `indptr` / `indices` / `last_page_len`, mask
layout), point to https://docs.flashinfer.ai/tutorials/kv_layout.html. Key points from that
page: `NHD` is the default layout; `indptr` arrays must be `int32` (`int64` can cause
indexing errors).

### Step 3: Explain the plan/run pattern for batch wrappers

Batch attention wrappers share one pattern: construct once, call `plan()` once per batch
with the sequence metadata, then call `run()` once per layer, reusing the plan across
layers. The decode, prefill and MLA wrappers take a caller-allocated workspace buffer;
`BatchAttention` takes only `kv_layout` and `device` and allocates its own workspaces.
Adapted from the `BatchDecodeWithPagedKVCacheWrapper` docstring:

```python
import torch
import flashinfer

workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD")

# kv_page_indptr: int32 [batch_size + 1]; kv_page_indices: int32 page ids;
# kv_last_page_len: int32 [batch_size], each in [1, page_size]
wrapper.plan(
    kv_page_indptr, kv_page_indices, kv_last_page_len,
    num_qo_heads, num_kv_heads, head_dim, page_size,
    pos_encoding_mode="NONE",
    q_data_type=torch.bfloat16,   # set both explicitly: q_data_type defaults to
    kv_data_type=torch.bfloat16,  # "float16", and the data_type alias does not override it
)
for layer in range(num_layers):
    # q_per_layer[layer]: [batch_size, num_qo_heads, head_dim]
    # kv_cache_per_layer[layer] (NHD): [max_num_pages, 2, page_size, num_kv_heads, head_dim]
    o = wrapper.run(q_per_layer[layer], kv_cache_per_layer[layer])
```

The prefill wrappers use the same pattern but different signatures, so read their
`plan()` docstrings rather than adapting the decode call:

- `BatchPrefillWithPagedKVCacheWrapper.plan` adds `qo_indptr`, names the page metadata
  `paged_kv_indptr` / `paged_kv_indices` / `paged_kv_last_page_len`, takes `head_dim_qk`
  (and optional `head_dim_vo`) instead of `head_dim`, and has no `data_type` alias.
- `BatchPrefillWithRaggedKVCacheWrapper.plan` takes `qo_indptr` and `kv_indptr` with no page
  table, and `run(q, k, v)` takes separate K and V tensors.
- Both default to `causal=False`. Pass `causal=True` for autoregressive LLM prefill.

For MLA, the current
`BatchMLAPagedAttentionWrapper` takes plan metadata built with
`flashinfer.mla.MLAPlanMetadata.csr(...)` or `.dense(...)` and keyword arguments; passing
flat metadata tensors or positional arguments emits a `DeprecationWarning`. Read the
wrapper's docstring in the installed release (`help(flashinfer.mla.BatchMLAPagedAttentionWrapper.plan)`)
before writing the call, because its arguments have changed between releases.

### Step 4: Check constraints against the installed release

Do not state hardware, dtype or backend limits from memory. Verify them:

- Most wrappers take `backend="auto"` (the default), which chooses a backend from the GPU and
  the planned problem. Recommend leaving it unless the user has a reason to pin one. The
  decode and prefill wrapper docstrings list their explicit backends (for example `fa2`,
  `fa3`, `cudnn`, `trtllm-gen`, `cute-dsl`).
- GEMM functions decorated with `@backend_requirement` expose predicates the user can run on
  their machine:

  ```python
  flashinfer.mm_fp4.is_compute_capability_supported(90)      # False on H100 in current source
  flashinfer.mm_fp8.is_backend_supported("cublas", 90)       # True
  ```

  As of the source this skill was written against, every `mm_fp4` backend requires an
  SM100-class or SM120-class GPU (compute capability 100, 103, 107, 110, 120 or 121), and
  `mm_fp8` / `bmm_fp8` have cuBLAS and cuDNN backends that also accept SM89 and SM90.
  Defaults matter here: `mm_fp8` defaults to `backend="trtllm_low_latency"`, which is
  SM100-class only, so on SM89/SM90 pass `backend="cublas"` or `backend="cudnn"`;
  `bmm_fp8` defaults to `backend="cublas"`. When a predicate and this paragraph disagree,
  trust the predicate.
- Architecture-specific APIs say so in their section title or docstring (for example
  "AlphaMoE ... (SM100/SM103)", "MonoMoE (Single-Kernel Block-FP8, SM90a)", "Sliding-window
  MLA (SM90)"). Quote that text instead of generalizing it.
- Experimental APIs and backends (under `flashinfer.experimental`, or documented as
  experimental) emit an `ExperimentalWarning` when used and carry no compatibility
  guarantee. `backend="auto"` skips experimental backends unless
  `FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1`. Prefer stable APIs for a first integration.
- `flashinfer show-config` prints the installed versions and configuration, which is useful
  when the user is unsure what they have.

FlashInfer supports SM75 (Turing) and later GPUs overall, but individual APIs and backends
cover narrower sets. Say which ones a recommendation depends on.

### Step 5: Hand off

Finish with: the chosen API, why it fits the stated facts, the docs link, a minimal call
pattern, and the one or two constraints the user must confirm on their machine. If the user
then hits an error, an integration question or a performance question, say that it is
outside this skill.

## Examples

**Enough facts given.** "Batched decode for Llama-3-8B (GQA, 32 query heads, 8 KV heads,
head dim 128) on H100, bf16, paged KV cache with page size 16." Recommend
`BatchDecodeWithPagedKVCacheWrapper` with `"NHD"` layout, plan once per step with
`num_qo_heads=32, num_kv_heads=8, head_dim=128, page_size=16` and
`q_data_type=kv_data_type=torch.bfloat16`, reuse the plan across all layers, keep
`backend="auto"`, and use `int32` index arrays.

**Facts missing.** "Which FlashInfer attention should I use?" Ask for the attention type,
GPU, precision, prefill/decode/mixed workload and whether the KV cache is paged before
recommending anything.

**Hardware mismatch.** "Use `mm_fp4` with NVFP4 weights on my H100." Explain that H100 is
SM90 and current `mm_fp4` backends require SM100-class or SM120-class GPUs, show the
`mm_fp4.is_compute_capability_supported(90)` check, and offer the FP8 path that supports
SM90: `mm_fp8(..., backend="cublas")` (its default backend is SM100-class only) or
`bmm_fp8`, which defaults to cuBLAS. Note that the FP8 functions accept only FP8 operands
with their scales, so the weights must be re-quantized to FP8 from the original
high-precision weights; the packed NVFP4 weights cannot be passed in.

**Out of scope.** "How do I make vLLM use FlashInfer?" Say this skill does not cover
serving-framework integration and refer to that framework's documentation.
