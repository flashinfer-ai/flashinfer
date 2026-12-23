.. _apiattention:

FlashInfer Attention Kernels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~


Experimental Task-Scheduled Attention
=====================================

The experimental Blackwell task-scheduled FMHA context, FMHA decode,
block-sparse FMHA, and MLA decode APIs are imported from
``flashinfer.attention.prims_ts``. Scheduling, tile selection, and split-KV
reduction are automatic implementation details; there are no public tuning
knobs.

See the `PrimTS guide index <https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/attention/prims_ts/README.md>`_
for the public entry points, supported contracts, and examples. For the
remaining experimental PrimTS families, current accuracy and performance
signoff is on SM100a/B200; SM103a/B300 is architecture-gated but not yet
signoff-qualified.

Calling the remaining experimental PrimTS APIs is an explicit opt-in and emits
an ``ExperimentalWarning`` once per decorated function. They provide no API
compatibility guarantee; generated stable API reference entries are deferred
until graduation. Logging and existing ``fi_trace`` bindings remain available.

QToken-KvBlock-Sparse-Attention
===============================

QToken-KvBlock-Sparse-Attention (graduated from experimental PrimTS on SM100,
SM103, and SM107) consumes per-query ``indexer_block_ids[total_q, block_topk]``
and a dense physical ``block_table``. Packed prefill/decode uses
``[total_q, Hq, D]`` with ``qo_indptr``; fixed MTP decode uses
``[B, Nq, G, Hq, D]``. ``kv_block_size`` is the semantic sparse K/V atom
(4, 8, 16, 32, 64, or 128 tokens). The wrapper plans capacity outside CUDA
Graph capture, reuses one plan across layers with per-run K/V caches, and ships
its C++ metadata kernel precompiled in ``flashinfer-jit-cache``.

.. currentmodule:: flashinfer.attention.prims_ts

.. autoclass:: QTokenKvBlockSparsePagedTSWrapper
    :members:

    .. automethod:: __init__

.. autosummary::
    :toctree: ../generated

    q_token_kv_block_sparse_attention_with_paged_kv_cache
    get_q_token_kv_block_sparse_workspace_size
    get_q_token_kv_block_sparse_max_workspace_size
    suggest_q_token_kv_block_sparse_group_size
    validate_q_token_kv_block_sparse_group_size
    make_q_token_kv_block_sparse_qo_indptr


flashinfer.decode
=================

.. currentmodule:: flashinfer.decode

Single Request Decoding
-----------------------

.. autosummary::
    :toctree: ../generated

    single_decode_with_kv_cache
    single_decode_with_kv_cache_with_jit_module

Batch Decoding
--------------

.. autosummary::
    :toctree: ../generated

    cudnn_batch_decode_with_kv_cache
    trtllm_batch_decode_with_kv_cache
    xqa_batch_decode_with_kv_cache

DCP Speculative Decode Workspace
--------------------------------

The native Cake FMHA DCP speculative route of
:func:`flashinfer.decode.trtllm_batch_decode_with_kv_cache` uses caller-owned
scratch buffers so a prewarmed invocation can be captured in a CUDA Graph.
It is also reachable through
:func:`flashinfer.cake_fmha.cake_batch_decode_with_kv_cache`; the non-null
``causal_seqlens_kv_global`` argument is the explicit add-on selection key.
On SM103, the same Cake entrypoint accepts a device ``request_order`` tensor
for BF16-query, FP8-E4M3 paged decode with head dimension 256.  Precompute an
optional immutable length-aware schedule with
:func:`flashinfer.plan_cake_fmha_request_ordered_paged_decode` before graph
capture.  Page-table rows must be padded to
``4 * ceil(max_seq_len / 256)`` entries, and the exact tensor/workspace binding
must be invoked once eagerly to initialize its TMA descriptors before capture.
After that prewarm, changing only the order tensor contents does not require
recapture.

.. currentmodule:: flashinfer

.. autosummary::
    :toctree: ../generated

    get_dcp_spec_workspace_size_bytes
    get_dcp_spec_counter_bytes
    plan_cake_fmha_request_ordered_paged_decode
    CakeFmhaRequestOrderedDecodePlan

.. currentmodule:: flashinfer.decode

.. note::

   Compatibility: CUDA-core decode now raises ``ValueError`` for
   ``disable_split_kv=True`` in ``plan()``, ``fast_decode_plan()``, and
   ``workspace_size()``. Previously this flag was silently ignored on that
   path. To disable split-KV, select ``backend="fa2", use_tensor_cores=True``.
   Leave the flag at ``False`` to retain CUDA-core decode.

.. autoclass:: BatchDecodeWithPagedKVCacheWrapper
    :members:
    :exclude-members: begin_forward, forward, forward_return_lse

    .. automethod:: __init__

.. autoclass:: CUDAGraphBatchDecodeWithPagedKVCacheWrapper
    :members:

    .. automethod:: __init__


XQA
---

.. currentmodule:: flashinfer.xqa

.. autosummary::
    :toctree: ../generated

    xqa
    xqa_mla

flashinfer.prefill
==================

Attention kernels for prefill & append attention in both single request and batch serving setting.

.. currentmodule:: flashinfer.prefill

Single Request Prefill/Append Attention
---------------------------------------

.. autosummary::
    :toctree: ../generated

    single_prefill_with_kv_cache
    single_prefill_with_kv_cache_return_lse
    single_prefill_with_kv_cache_with_jit_module

Batch Prefill/Append Attention
------------------------------

.. autosummary::
    :toctree: ../generated

    cudnn_batch_prefill_with_kv_cache
    deco_fp8_attention
    trtllm_batch_context_with_kv_cache
    trtllm_ragged_attention_deepseek
    fmha_v2_prefill_deepseek
    trtllm_fmha_v2_prefill
    fmha_v2_prefill_sm120

.. autoclass:: BatchPrefillWithPagedKVCacheWrapper
    :members:
    :exclude-members: begin_forward, forward, forward_return_lse

    .. automethod:: __init__

.. autoclass:: BatchPrefillWithRaggedKVCacheWrapper
    :members:
    :exclude-members: begin_forward, forward, forward_return_lse

    .. automethod:: __init__


Causal + Bidirectional Ranges Prefill
-------------------------------------

.. currentmodule:: flashinfer.attention

A batch-prefill wrapper whose fa2 attention variant owns the whole mask:
causal, plus an inclusive per-query key span attended in both directions. The
spans are handed to :meth:`BatchPrefillWithCausalBidirectionalRangesWrapper.run`
as a compact ``int32 [total_q, 2]`` tensor and no mask is materialized, so
nothing scales with ``qo_len * kv_len``. The JIT module is specialized in the
constructor, and the inherited options the variant makes meaningless are
rejected rather than ignored.

.. autoclass:: BatchPrefillWithCausalBidirectionalRangesWrapper
    :members:

    .. automethod:: __init__


Unified BatchAttention
----------------------

.. currentmodule:: flashinfer.attention

The ``BatchAttention`` class provides a holistic attention wrapper that automatically dispatches
between paged-prefill and paged-decode based on per-request sequence lengths. It is the
recommended entry point for serving stacks that batch mixed prefill/decode requests in a
single kernel launch.

.. autoclass:: BatchAttention
    :members:

    .. automethod:: __init__

.. autoclass:: BatchAttentionWithAttentionSinkWrapper
    :members:

    .. automethod:: __init__

.. autoclass:: BatchDecodeWithAttentionSinkWrapper

    .. automethod:: __init__


FP8 Keys and NVFP4 Values
-------------------------

.. currentmodule:: flashinfer.attention.mixed_kv

.. autosummary::
    :toctree: ../generated

    paged_fp8_k_nvfp4_v_fmha

This explicitly selected operation supports causal prefill and decode on
SM100a and SM103a. It consumes rank-local cache views: sharded KV heads and
replicated KV heads use the same interface. The caller supplies the physical
page IDs and the four-token-interleaved NVFP4 V scales; a linear scale array
of the same shape is not interchangeable. FP8-only and NVFP4-only attention
continue to use their existing APIs.

The Triton kernels emit PTX 9.4. If Triton's bundled Blackwell assembler
rejects it, select CUDA 13.4 or newer before starting the Python process.
For example, to install only the assembler tooling in a separate directory
on Linux (use a wheel matching the host CPU architecture):

.. code-block:: bash

    python -m pip install --only-binary=:all: --no-deps --target ./cuda-tools nvidia-cuda-nvcc==13.4.92
    export TRITON_PTXAS_BLACKWELL_PATH="$(pwd)/cuda-tools/nvidia/cu13/bin/ptxas"
    "$TRITON_PTXAS_BLACKWELL_PATH" --version

An existing toolkit's absolute ``ptxas`` path works too. This setting selects
the Triton assembler; it does not replace the CUDA runtime or driver.


SM120 NVFP4 Attention
---------------------

.. currentmodule:: flashinfer.nvfp4_attention_sm120

.. autosummary::
    :toctree: ../generated

    nvfp4_attention_sm120_quantize_qkv
    nvfp4_attention_sm120_fwd


flashinfer.mla
==============

MLA (Multi-head Latent Attention) is an attention mechanism proposed in DeepSeek series of models (
`DeepSeek-V2 <https://arxiv.org/abs/2405.04434>`_, `DeepSeek-V3 <https://arxiv.org/abs/2412.19437>`_,
and `DeepSeek-R1 <https://arxiv.org/abs/2501.12948>`_).

.. currentmodule:: flashinfer.mla

Sliding-window MLA (SM90)
-------------------------

.. autofunction:: batch_decode_with_kv_cache_mla_swa
.. autofunction:: get_mla_swa_workspace_size_bytes

Sparse MLA decode with top-k indices (SM90)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Attends only the tokens named by a per-query top-k index list over an
``fp8_ds_mla`` paged KV cache, through the ``"specialized"`` backend
(``backend="auto"`` routes to it on its dispatch allowlist and to the
composable ``"reference"`` torch path everywhere else, including under
``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1``; explicit
``backend="specialized"`` that cannot serve a call raises — an explicitly
selected backend never falls back).

.. autofunction:: sparse_mla_decode_sm90
.. autofunction:: get_sparse_mla_sm90_workspace_size_bytes
.. autofunction:: is_sparse_mla_sm90_supported

Sparse MLA decode (generalized front)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

One routing surface over the same-op (selection-only) per-arch sparse-MLA
decode entries: ``backend="specialized"`` (:func:`sparse_mla_decode_sm90`,
SM90), ``backend="cuda"`` / ``backend="cake"`` (:class:`SparseMLASm120Wrapper`
as a single call, SM120/SM121, pinned to its hand-written CUDA kernels or
its Cake kernels respectively — backend names reflect the implementation's
nature, never the architecture), and ``backend="auto"`` routing by compute
capability.
The backends keep their own tensor formats and contracts; backend-specific
arguments pass through ``backend_args`` under the underlying entry's own
names. :func:`trtllm_batch_decode_sparse_mla_dsv4` is intentionally not a
backend: the DeepSeek-V4 contract derives a sliding-window validity mask
from ``seq_lens`` over a partitioned dual-pool index table — a different
op, reachable under its own entry.

.. autofunction:: sparse_mla_decode
.. autofunction:: is_sparse_mla_decode_supported

PageAttention for MLA
---------------------

.. autosummary::
    :toctree: ../generated

    trtllm_batch_decode_with_kv_cache_mla
    trtllm_prefill_with_kv_cache_mla
    trtllm_batch_decode_sparse_mla_dsv4
    nvfp4_quantize_pack_sparse_mla_cache
    nvfp4_quantize_append_sparse_mla_cache
    dsv41_fp4_quantize_pack_sparse_mla_cache
    dsv41_fp4_quantize_append_sparse_mla_cache
    dsv41_fp8_quantize_pack_sparse_mla_cache
    dsv41_fp8_quantize_append_sparse_mla_cache
    convert_compressed_page_aligned_sparse_indices_to_hca_metadata
    DSV4HCAMetadata
    xqa_batch_decode_with_kv_cache_mla
    supported_sparse_mla_sm120_configs
    SparseMLASm120DecodeConfig
    SparseMLASm120Wrapper
    cake_sparse_mla_sm120_dsv4_nvfp4_decode
    cake_sparse_mla_sm120_dsv4_nvfp4_prefill
    cake_sparse_mla_sm120_dsv4_nvfp4_select_kernel
    cake_sparse_mla_sm120_dsv4_nvfp4_plan_prefill
    cake_sparse_mla_sm120_dsv4_nvfp4_plan_head_tiles
    cake_sparse_mla_sm120_dsv4_nvfp4_plan_splits
    cake_sparse_mla_sm120_dsv4_nvfp4_scratch_bytes
    cake_dsv4_nvfp4_rope_quantize_insert
    cake_dsv4_nvfp4_kv_rope_quantize_insert

Batch-invariant mode: ``trtllm_batch_decode_with_kv_cache_mla(..., sparse_mla_top_k=K,
backend="auto", batch_invariant=True)`` and ``trtllm_prefill_with_kv_cache_mla`` with
the same flag run the batch-invariant classes ``mla.sparse.<dtype>.d<576|512>`` of
:mod:`flashinfer.batch_invariant` on SM100 / SM103 / SM107: every query token is one
row of one fixed schedule, so a token's output is bit for bit the same from a
prefill-sized call, a chunk, a decode step or a multi-token row, whatever the batch.
Inputs outside the classes raise ``BatchInvariantUnsupportedError``; nothing falls
back. ``flashinfer.batch_invariant.mla.plan(device, num_qo_heads, q_dtype=...,
qk_rope_head_dim=..., softmax_scale=...)`` returns the same class as a
``SparseMLAPlan`` for callers that plan once: ``plan.run(query, kv_cache, indices,
lengths)`` checks its arguments, ``plan.launch(...)`` does not, and
``flashinfer.batch_invariant.mla.clear_plans()`` forgets the cached plans (captured
graphs keep replaying). ``out`` and ``lse`` must not share memory with an input. The
contract (list layout, live counts, scales, CUDA graphs, refused arguments, and what a
row computes when an unvalidated list breaks it) is in
``flashinfer/batch_invariant/README.md``.

.. currentmodule:: flashinfer.batch_invariant.mla

.. autosummary::
    :toctree: ../generated

    plan
    SparseMLAPlan

.. currentmodule:: flashinfer.mla

.. note::

    Experimental ``SparseMLASm120Wrapper.run_mega`` with ``backend="sparse"``
    fuses query RoPE, sparse attention, inverse output RoPE, and per-32-value
    FP8 E4M3 output quantization. Inputs are BF16 ``q[T,H,512]``, int32
    ``positions[T]``, and FP32 ``cos_sin[num_positions,64]``. Output buffers
    are float8_e4m3fn ``output[T,H,512]`` and uint8 ``output_scales[T,H,16]``
    (UE8M0). Positions, the RoPE table, and output buffers must be contiguous.

    RoPE rotates adjacent pairs in the final 64 features. Each RoPE table
    row contains 32 cosines followed by 32 sines. Q uses forward rotation;
    output uses inverse rotation at the same query position. This follows
    FlashMLA's
    `RoPE parameters <https://github.com/deepseek-ai/FlashMLA/blob/395cb3afbb331fef7b1b21e9340861b9436b42d8/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.h#L27-L31>`_.
    Positions must be in bounds and input/output storage must not overlap.
    Q normalization and sparse-index construction are caller responsibilities.
    Cached keys must already have RoPE applied. Output uses ``[T,H,512]``.
    Warm up before CUDA graph capture. Other attention keywords follow
    ``run`` semantics, including sparse lengths, the second cache and LSE.

.. note::

    With ``backend="cake"`` on SM120/SM121 (``kv_cache_format="nvfp4"``), every
    call runs the Cake split decode kernel or the single-launch prefill kernel
    as chosen by ``cake_sparse_mla_sm120_dsv4_nvfp4_select_kernel`` from the
    token, head and candidate counts and the SM count (DeepSeek-V4 sparse MLA
    SM120 tracker: flashinfer#4254).

.. note::

    The NVFP4 cache that route reads is written per layer by the fused
    SM120/SM121 writers ``cake_dsv4_nvfp4_rope_quantize_insert`` (sliding-window
    pool: GPT-J RoPE of the query and latent KV, head-padded ``q_out`` or, with
    ``q_inplace=True`` and no head padding, the query rotated in place, NVFP4
    quantization and paged insert in one launch) and
    ``cake_dsv4_nvfp4_kv_rope_quantize_insert`` (compressed pool with
    ``compress_ratio`` 1 or 2, speculative context with ratio 1); both produce
    the bytes of ``nvfp4_quantize_append_sparse_mla_cache`` applied to the
    BF16-rounded roped rows.

cuDNN Token-Sparse MLA
----------------------

:func:`trtllm_prefill_with_kv_cache_mla` and
:func:`trtllm_batch_decode_with_kv_cache_mla` accept ``backend="cudnn"`` for
cuDNN Frontend's ``DSA.SparseAttentionForward``. Install
``nvidia-cudnn-frontend[cutedsl]>=1.32.0``. This backend supports SM100/SM103,
BF16 queries and KV, 64 local query heads, latent rank 512, and absorbed QK
dimension 576 (RoPE) or 512 (NoPE). Tensor-parallel shapes with fewer local
heads and FP8 calls retain the existing backend under ``backend="auto"``.

``backend="auto"`` prefers cuDNN when an eligible sparse call has at least
128 total query rows. Fixed queries count ``batch_size * q_len_per_request``;
compact queries count ``total_q``. This includes both large decode batches and
prefill chunks. Explicit ``backend="cudnn"`` also allows smaller calls.
Missing cuDNN support or incompatible features retain the existing auto path.
The 128-row policy is based on SM100 measurements; SM103 is supported by the
upstream kernel but has not been performance-qualified for this policy.

``block_tables`` contains physical token indices into the flattened packed KV
pool, with one selected list per query row. Invalid indices are masked. Duplicate
indices count as separate softmax slots. For QK576, when
``sparse_mla_top_k_lens`` is omitted and ``seq_lens`` is supplied, cuDNN uses
at most the first ``max(seq_lens[b] - q_len + t + 1, 0)`` slots of the list
for query position ``t`` (zero-based) in request ``b``. The request's query
length ``q_len`` is ``q_len_per_request`` for fixed queries and comes from
``cum_seq_lens_q`` for compact queries. This bound applies to slot positions
in the list. The caller must encode request boundaries and causality in the
listed physical token IDs.

An explicit ``sparse_mla_top_k_lens`` tensor supplies the active prefix
length for each query row and overrides the QK576 bound from ``seq_lens``.
QK512 uses all valid slots when explicit lengths are omitted. The backend
views contiguous Q/KV without gathering the cache and handles selected
widths not divisible by 64. Empty selections return zero output and
positive-infinity LSE.

Pass the model's attention scale as ``bmm1_scale`` (for example, ``1/16`` for
GLM-5.3). ``bmm2_scale`` must be 1. Sinks, DCP, explicit PDL, skip-softmax,
and TRTLLM counter buffers are unsupported. LSE defaults to base 2, matching
TRTLLM-GEN. Under ``auto``, compact queries preserve the previous natural-log
LSE default. Set ``return_lse_base="basee"`` or ``"base2"`` for explicit units.

Warm each shape configuration eagerly before CUDA Graph capture. The caller's
workspace supplies statistics scratch: ``total_q * 64 * 8`` bytes, or half
that when LSE storage is supplied/requested. Use independent workspaces for
overlapping executions. Benchmark this path with
``python benchmarks/bench_cudnn_sparse_mla.py``.

.. note::

    With ``backend="cute-dsl"``, pass ``hca_swa_indices`` as absolute rows into
    the flattened SWA cache and ``hca_compressed_block_tables`` as physical
    compressed-cache page IDs. The SWA table has shape ``[B * Q, 128]`` and may
    express ring rotation or wraparound. Combined tables whose compressed
    segment is a canonical page expansion can opt into compatibility conversion
    with ``hca_sparse_indices_format="compressed-page-aligned"``. SWA entries
    remain arbitrary absolute rows. Precompute that conversion before a CUDA
    Graph or a latency-sensitive loop.

.. note::

    ``kv_cache_format="nvfp4"`` (the 384-byte-per-token DeepSeek-V4 NVFP4 sparse
    cache: 448 NoPE values as E2M1 with one E4M3 scale per 16 values, 64 BF16
    RoPE values, ``page_size * 352`` data bytes followed by ``page_size * 32``
    scale bytes per page) is consumed by ``backend="sparse"`` on SM120 / SM121 and
    by ``backend="cake"`` on SM100 / SM103 (B200 / GB300). The CAKE route takes a
    BF16 query, two independent tables (``sparse_indices`` over ``swa_kv_cache``
    and ``extra_sparse_indices`` over ``compressed_kv_cache`` with their own
    ``*_topk_lens``; ``-1`` entries are masked), ``sinks``, a caller-owned
    ``workspace_buffer`` sized by
    :func:`flashinfer.mla.cake_dsv4.get_cake_dsv4_workspace_bytes` and is
    CUDA-Graph safe. Build the cache with
    :func:`nvfp4_quantize_pack_sparse_mla_cache` /
    :func:`nvfp4_quantize_append_sparse_mla_cache` (one implementation for all
    four architectures). ``backend="auto"`` keeps selecting TRTLLM-GEN on
    SM100 / SM103; pass ``backend="cake"`` explicitly.

.. autoclass:: BatchMLAPagedAttentionWrapper
    :members:

    .. automethod:: __init__
