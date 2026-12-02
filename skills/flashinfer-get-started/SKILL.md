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

Point a FlashInfer user at the existing public API, and the tracked documentation for it,
that fits their model and hardware. FlashInfer has many kernels and backends, and the right
entry point depends on a few facts about the workload. Collect those facts, route to one API
family, and take every signature, default and hardware limit from FlashInfer's own
documentation and docstrings rather than from this file.

## Prerequisites

- No GPU, credentials or installed software are needed to give guidance.
- Read the documentation listed below from the FlashInfer repository (the files under
  `docs/`). Prefer the copy that matches the user's installed release: in a checkout of that
  release, or on GitHub at `https://github.com/flashinfer-ai/flashinfer/blob/v<version>/docs/...`.
  The same pages are rendered at https://docs.flashinfer.ai, where `docs/api/<name>.rst` is
  served as `/api/<name>.html` (latest release).
- Checks in Step 4 run on the user's machine with FlashInfer installed. Print the commands
  for the user to run instead of running them, unless the user asks you to.

## Limitations

This skill covers choosing and calling an API. It does not cover:

- wiring FlashInfer into vLLM, SGLang, TensorRT-LLM or another serving framework;
- diagnosing build, JIT, import or kernel failures, or filing bug reports;
- writing, benchmarking or reviewing FlashInfer kernels (contributor work).

If the request is one of these, say it is outside this skill and answer from general
knowledge or the relevant project's documentation instead of forcing an API recommendation.

FlashInfer changes quickly. Anything this file labels as an example (signatures, defaults,
architecture gates) was true when the skill was written in November 2026 and shows what to
look for. It is not a current fact: confirm it in the documentation or on the user's install
before stating it.

## Inputs

Ask only for the facts that change the answer, in one message. Skip any the user already gave.

| Fact | Why it matters |
|------|----------------|
| Model or attention type (MHA, GQA/MQA, MLA; MoE or dense) | Selects the API family; MLA and MoE have their own APIs |
| GPU model or compute capability | Backends are gated by architecture (see Step 4) |
| Precision of activations, KV cache and weights (for example fp16, bf16, fp8, nvfp4, mxfp4/mxfp8) | Selects the GEMM/MoE function and KV-cache data type |
| Workload shape: prefill, decode or mixed; batch size; sequence lengths; paged KV cache or contiguous tensors; head counts and head dim; page size | Selects single vs batch, paged vs ragged, and plan parameters |
| FlashInfer version (`python -c "import flashinfer; print(flashinfer.__version__)"`) | Picks which release's documentation to read |

When the user gives enough to decide, answer directly instead of asking. When a missing fact
would change the recommendation, ask for it rather than guessing a backend or dtype.

## Instructions

### Step 1: Confirm installation basics

Installation is documented in `docs/installation.rst`, and the `flashinfer` command-line
tool in `docs/cli.rst`. Read them for the supported OS, Python and CUDA versions of the
user's release. Two points from those pages are worth passing on when the user is setting
up a new environment: the pip package is `flashinfer-python`, not `flashinfer`; and without
the optional pre-built kernel packages, kernels are downloaded or JIT-compiled on first use,
so the first call can be slow.

### Step 2: Route the use case to an API family

Pick one row, then read the listed document for the full API, its parameters and its
constraints. The entry points are where to start, not a complete list.

| Use case | Start with | Tracked documentation |
|----------|-----------|-----------------------|
| One request, decode or prefill against contiguous tensors | `single_decode_with_kv_cache`, `single_prefill_with_kv_cache` | `docs/api/attention.rst` |
| Batched decode, paged KV cache | `BatchDecodeWithPagedKVCacheWrapper` | `docs/api/attention.rst` |
| Batched prefill or append, paged KV cache | `BatchPrefillWithPagedKVCacheWrapper` | `docs/api/attention.rst` |
| Batched prefill, ragged Q/K/V without a page table | `BatchPrefillWithRaggedKVCacheWrapper` | `docs/api/attention.rst` |
| Mixed prefill and decode requests in one launch | `BatchAttention` | `docs/api/attention.rst` |
| KV-cache layout, `indptr` / indices / mask formats | (concepts) | `docs/tutorials/kv_layout.rst` |
| Writing new K/V into a paged cache | `append_paged_kv_cache` | `docs/api/page.rst` |
| MLA (DeepSeek-style), absorbed projections, decode or incremental prefill | `flashinfer.mla.BatchMLAPagedAttentionWrapper` | `flashinfer.mla` section of `docs/api/attention.rst` |
| MLA prefill without weight absorption | a prefill wrapper with separate QK and VO head dims | `docs/api/attention.rst` |
| Fused MoE layer | `flashinfer.fused_moe.MoELayer`, or the per-backend functions on the same page | `docs/api/fused_moe.rst` |
| FP8, FP4 or MXFP8 GEMM | `mm_fp8`, `bmm_fp8`, `mm_fp4`, `mm_mxfp8` and the block/group-scaled variants | `docs/api/gemm.rst` |
| Quantizing activations, weights or KV cache to FP4/MXFP8 | the quantize functions on these pages | `docs/api/fp4_quantization.rst`, `docs/api/quantization.rst` |

When a page has several candidates (for example the per-backend MoE functions, or the
architecture-specific GEMMs), use the section titles and docstrings to narrow them with the
facts from the Inputs table, and tell the user which facts decided it.

### Step 3: Explain the plan/run pattern for batch wrappers

Batch attention wrappers share one pattern: construct once, call `plan()` once per batch
with the sequence metadata, then call `run()` once per layer, reusing the plan across
layers. Constructors, `plan()` arguments and defaults differ between wrappers, so take them
from the wrapper's docstring in the user's release (`help(flashinfer.<Wrapper>.plan)`) or
from `docs/api/attention.rst`, not from another wrapper.

Example, adapted from the `BatchDecodeWithPagedKVCacheWrapper` docstring at the time of
writing (bf16, GQA, NHD layout):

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
    q_data_type=torch.bfloat16,
    kv_data_type=torch.bfloat16,
)
for layer in range(num_layers):
    # q_per_layer[layer]: [batch_size, num_qo_heads, head_dim]
    # kv_cache_per_layer[layer] (NHD): [max_num_pages, 2, page_size, num_kv_heads, head_dim]
    o = wrapper.run(q_per_layer[layer], kv_cache_per_layer[layer])
```

Examples of differences that mattered at the time of writing, as things to check rather than
facts to repeat:

- The decode `plan()` defaulted `q_data_type` to `"float16"`, and its `data_type` alias did
  not override that, so bf16 needed explicit `q_data_type` / `kv_data_type`.
- The prefill wrappers defaulted to `causal=False`; autoregressive LLM prefill needs causal
  masking turned on. Their `plan()` took `qo_indptr` and `head_dim_qk` (with an optional
  `head_dim_vo`), and the ragged wrapper's `run()` took separate K and V tensors.
- `BatchAttention` allocated its own workspace, while the decode, prefill and MLA wrappers
  took a caller-allocated buffer.
- `BatchMLAPagedAttentionWrapper.plan` expected metadata built with
  `flashinfer.mla.MLAPlanMetadata` and keyword arguments; flat metadata tensors and
  positional arguments raised a `DeprecationWarning`.
- `docs/tutorials/kv_layout.rst` required `int32` index arrays and made `NHD` the default
  layout.

### Step 4: Check constraints against the user's release

Do not state hardware, dtype or backend limits from memory or from this file. Find them in
one of these places, and quote the source:

- **Documentation.** Architecture-specific APIs say so in their section titles or notes in
  the `docs/api/` pages, for example a section named for SM90 or SM100/SM103 in
  `docs/api/fused_moe.rst` or `docs/api/attention.rst`. Quote that text instead of
  generalizing it.
- **Docstrings.** Wrapper constructors document their `backend` choices; most default to
  `backend="auto"`, which picks a backend from the GPU and the planned problem. Recommend
  leaving `auto` unless the user has a reason to pin one, and check the default of any
  function that is not `auto`.
- **Runtime predicates.** Functions decorated with `@backend_requirement` (many GEMM
  functions, for example) expose checks the user can run on their own machine:

  ```python
  flashinfer.mm_fp4.is_compute_capability_supported(90)
  flashinfer.mm_fp8.is_backend_supported("cublas", 90)
  ```

- **Installed versions.** `flashinfer show-config` (see `docs/cli.rst`) prints the installed
  packages and configuration.
- **Experimental code.** `docs/experimental.rst` describes the opt-in rules for experimental
  APIs and backends. Prefer stable APIs for a first integration.

Examples of what these checks showed at the time of writing (illustrations of the kind of
mismatch to look for; re-check before quoting):

- Every `mm_fp4` backend was gated to SM100-class or SM120-class GPUs, so the first predicate
  above returned `False` for an H100.
- `mm_fp8` and `bmm_fp8` had cuBLAS and cuDNN backends that accepted SM89 and SM90, but
  `mm_fp8` defaulted to a backend that did not, so SM90 callers had to pass
  `backend="cublas"` or `backend="cudnn"`. `bmm_fp8` defaulted to cuBLAS.
- The FP8 GEMM functions accepted only FP8 operands with scale tensors, so moving from FP4
  to FP8 meant re-quantizing the weights rather than reusing packed FP4 weights.

### Step 5: Hand off

Finish with: the chosen API, why it fits the stated facts, the tracked documentation for it,
a minimal call pattern taken from that documentation, and the one or two constraints the
user must confirm on their machine. If the user then hits an error, an integration question
or a performance question, say that it is outside this skill.

## Examples

These show the expected shape of an answer. The API details in them are examples from the
time of writing; confirm them as in Step 4.

**Enough facts given.** "Batched decode for Llama-3-8B (GQA, 32 query heads, 8 KV heads,
head dim 128) on H100, bf16, paged KV cache with page size 16." Route to
`BatchDecodeWithPagedKVCacheWrapper` (`docs/api/attention.rst`). Plan once per step with the
stated head counts, head dim and page size and bf16 query and KV data types, reuse the plan
across layers, keep `backend="auto"`, and follow `docs/tutorials/kv_layout.rst` for the
index arrays.

**Facts missing.** "Which FlashInfer attention should I use?" Ask for the attention type,
GPU, precision, prefill/decode/mixed workload and whether the KV cache is paged before
recommending anything.

**Hardware mismatch.** "Use `mm_fp4` with NVFP4 weights on my H100." Have the user run
`mm_fp4.is_compute_capability_supported(90)`. If it returns `False`, as it did when this
skill was written, offer the FP8 GEMMs from `docs/api/gemm.rst` with a backend whose
predicate accepts SM90, and note that the weights must be re-quantized to FP8.

**Out of scope.** "How do I make vLLM use FlashInfer?" Say this skill does not cover
serving-framework integration and refer to that framework's documentation.
