.. _apisparse:

flashinfer.sparse
=================

Kernels for block sparse flashattention.

.. currentmodule:: flashinfer.sparse

.. autoclass:: BlockSparseAttentionWrapper
    :members:
    :exclude-members: begin_forward, forward, forward_return_lse

    .. automethod:: __init__


.. autoclass:: VariableBlockSparseAttentionWrapper
    :members:
    :exclude-members: begin_forward, forward, forward_return_lse

    .. image:: https://raw.githubusercontent.com/flashinfer-ai/web-data/main/examples/flashinfer-variable-block-sparse.png
        :width: 600
        :alt: variable block sparse attention plan function diagram
        :align: center

    .. automethod:: __init__


QSA Sparse Paged Attention
--------------------------

Gated sparse paged GQA attention of the Qwen QSA layer over an NVFP4, FP8 or
BF16 paged KV cache, with the argument order of vLLM's
``qsa_sparse_paged_attention``. The default implementation runs on SM80
through SM90 and SM12x. NVFP4 on compute capability 10.0, 10.3, 10.7 and 12.0 is
also served by the experimental Cake backend (``backend="cake"``).

.. autosummary::
    :toctree: ../generated

    qsa_sparse_paged_attention


Cake VSA
--------

.. currentmodule:: flashinfer.cake_vsa

.. autosummary::
    :toctree: ../generated

    plan_cake_vsa
    run_cake_vsa


Token-Sparse Attention Inputs
-----------------------------

Build cache-slot lists for token-sparse attention.
Build grouped key unions and masks for masked dense attention.
Convert selected NVFP4 KV-cache tokens into an FP8 attention workspace, per row
from key positions in one launch, or once per group of rows (deduplicated).

.. currentmodule:: flashinfer.sdsa.token_sparse

.. autosummary::
    :toctree: ../generated

    token_sparse_kv_indices
    group_union_masks
    union_key_limit
    gather_nvfp4_kv_cache_by_position
    compact_nvfp4_kv_cache
    compact_nvfp4_scratch_numel
    compact_nvfp4_bitmap_numel


SDSA Indexer
------------

Score, select and quantize the keys of the SDSA (Simplified DSA) indexer, which
has one query head and no head weights.

.. currentmodule:: flashinfer.sdsa

.. autosummary::
    :toctree: ../generated

    indexer_scores
    indexer_threshold_select
    top_k_from_candidates
    gather_key_sample
    thresholds_from_sample
    quantize_write_index_qk_nvfp4


SDSA Core Attention
-------------------

Attend each query row to its selected keys in an NVFP4 KV cache, computing in
FP8, on Cake kernels tuned for nemotron-shortcut on SM100 and SM103 (CUDA 13.4
or newer); other calls convert the selected keys to FP8 once per request, then
run trtllm-gen token-sparse attention.

.. currentmodule:: flashinfer.sdsa

.. autosummary::
    :toctree: ../generated

    core_attention_nvfp4


.. currentmodule:: flashinfer.sparse


flashinfer.msa_ops
==================

Minimax Sparse Attention (MSA) sparse prefill, sparse decode, and top-k
selection dispatch on SM100/SM103/SM107/SM120/SM121. ``msa_proxy_score`` also
supports SM90; only ``msa_proxy_score_fp4`` is SM120/SM121-only. On
SM100/SM103/SM107, packed NVFP4 K/V is served by dedicated
paged-KV prefill and decode routes that take the four regions of a packed
NVFP4 page -- K data, K scales, V data, V scales -- as strided views of one
allocation, for the MiniMax-M3 head geometry (head dimension 128, page size
128, and 64/4, 32/2 or 16/1 query/KV heads per tensor-parallel rank);
``msa_prefill_nvfp4_specialized_stats()`` and
``msa_decode_nvfp4_specialized_stats()`` report the exact accepted set. Other
NVFP4 forms -- flat or ragged K/V, or separately allocated scale tensors --
remain SM120/SM121-only, and outside those routes the 10.0/10.3/10.7 backend
requires separate contiguous K and V tensors and does not make implicit
copies. The decode ``out=`` parameter is implemented by that 10.0/10.3/10.7 route
alone; every other route raises ``NotImplementedError`` when it is passed.
The compute capability 10.0/10.3/10.7 backend uses TopK16 as its generic contract;
non-TopK16 shapes fail closed instead of entering a generic kernel. The decode
path uses direct persistent M16 ownership for both Q1 and multi-token decode;
it does not route BF16 decode through prefill or split-K. With
``force_fused=True``, two frozen BF16-query/FP8-KV single-query serving shapes
use transformed direct kernels, and paged uniform FP8 Q/K/V supports Q1
through Q32 and returns BF16 output. Long BF16 causal prefill uses a
selected-block reverse producer and deterministic reduction when every
request of the call has at least 8192 queries (and, on flat K/V, at least
8192 keys).
The NVFP4 paged-KV prefill route on compute capability 10.0/10.3/10.7 requires
CUDA 13.0 or newer; on an older toolkit it declines with the reason, which
``msa_prefill_nvfp4_specialized_stats()`` also reports as
``toolkit_decline_reason``. The decode route has no such floor. The generated
sm_107a decode programs of the ``cake`` backend additionally require an nvcc
that lists ``compute_107a``; on a toolkit without it the backend reports no
generated program for a 10.7 device and its JIT declines those programs with
the reason instead of failing inside the build. The prefill
route is bitwise
reproducible run to run up to a 16,384-token context, and is not guaranteed to
be above it. The per-tile block union is consumed in ascending hash-slot order;
at or below 128 blocks per request the slot is a permutation of the selected
set, so no two selected ids collide, the insert is a commutative ``atomicOr``
and repeated calls return identical bits. Above that width the insert falls
back to linear probing under ``atomicCAS``, colliding ids land in whatever
order the atomics resolve in, and the accumulation order -- and so the last
bits of the output -- may differ between runs. Every result is correct either
way. ``msa_prefill_nvfp4_specialized_stats()`` reports the bound as
``run_to_run_bitwise_reproducible_up_to_context``.
Call :func:`flashinfer.msa_ops.supports_packed_kv` with the active device when
integrating a cache manager across these architectures; the legacy aggregate
``SUPPORTS_PACKED_KV`` flag describes the SM120/SM121 backend.
Per-token tensor ``num_valid_pages`` for
:func:`flashinfer.msa_ops.msa_topk_select` is likewise SM120/SM121-only;
compute capability 10.0/10.3/10.7 requires a scalar value or ``None`` and rejects
the tensor form before backend dispatch.

CUDA graph capture of sparse prefill or decode on compute capability
10.0/10.3/10.7 requires a caller-owned
:class:`flashinfer.msa_ops.MSASparseAttentionWorkspace`. Warm the workspace
eagerly with the exact tensors, options, and capture stream before capture.
The two FP8-KV single-query decode specializations are eager-only; under
capture the same inputs take the generic decode route.

.. currentmodule:: flashinfer.msa_ops

.. autosummary::
    :toctree: ../generated

    msa_proxy_score
    msa_proxy_score_fp4
    MSASparseAttentionWorkspace
    supports_packed_kv
    msa_sparse_attention
    msa_sparse_decode_attention
    msa_topk_select
    prepare_msa_nvfp4_sparse_decode

MiniMax-M3 ICP indexer
----------------------

Experimental per-rank kernels of the MiniMax-M3 index-context-parallel (ICP)
indexer on compute capability 10.0, 10.3 and 10.7 (exact ``sm_100a``,
``sm_103a`` and ``sm_107a`` builds). The index keys are sharded by context across
a TP2 or TP4 group (P128 pages: rows interleaved across ranks; P256 pages:
contiguous 128-row halves for TP2, 64-row quarters for TP4), and every rank
holds the FP8 queries of all four index heads. Scores are raw FP32 ``q . k``
maxima per logical 128-token block (B128); selection ranks them descending,
puts the forced begin/end blocks first and breaks exact ties toward the lower
block id. The entry points follow the MSA sharded-indexer contract: a device
plan and a chunked prefill scorer, a prefill Top16 selector into carrier rows,
a decode scorer, a decode Top16 selector that publishes into the owner ranks'
receive rows, and the owner-side merge. The caller owns every buffer and the
collective steps (receive-storage rendezvous, the prefill all-to-all); the
kernels never allocate or synchronize with the host and are CUDA Graph safe.
The receive storage is laid out by ``msa_icp_comm_layout``; zero it and its
counters once and never reset them. Generation-tagged receive rows need at
least two sparse layers between uses of one slot set. Version 1 supports four
index heads.

The default decode chain is the score plane
(``msa_icp_decode_index_score_sharded``) followed by
``msa_icp_topk_select_publish``; ``msa_icp_decode_score_publish`` fuses the two
steps and is an option. The plan's ``decode`` runs the fused chain when given a
``pool``, and without one on compute capability 10.7 at P128 (TP2 and TP4) from 8 requests
on, in a pool the plan allocates once (``fused_decode_min_batch``). With
``enable_pdl`` on compute capability 10.0 and 10.3 at 64 or 128 local K rows per
page, the score plane, and on 10.7 at 32 or 64, both the score plane and the
fused chain's list scorer, read ``seq_lens`` and ``block_table`` and start
loading the history index-K pages before they wait on the preceding kernel;
that kernel must not write them and must be launched
without programmatic dependent launch or wait on its own predecessor before it
triggers (``enable_pdl=False`` removes this requirement). Call ``warmup()`` on
the plan returned by ``prepare_msa_icp_indexer`` on every rank before the first
exchange and before CUDA Graph capture: it loads every kernel into the device's
context, so that no first launch waits on module loading while a peer's merge
spins.

``msa_icp_prefill_score_select`` fuses the prefill score and local Top16 steps
of one query window: a list scorer keeps per-work-item Top16 lists in a
caller-owned uint8 ``pool`` (``msa_icp_prefill_pool_bytes``) and a list merger
writes the same carrier rows as ``msa_icp_index_score_sharded`` followed by
``msa_icp_topk_select_prefill``, without the score scratch. The plan's
``prefill_local`` runs it when given a ``pool``; ``prefill_pool_shape()`` and
``prefill_window_tokens()`` size the pool for windows of at most
``min(8192, max_num_batched_tokens)`` tokens. ``fused_prefill`` on the plan is
the serving default per layout (``cake_backend.FUSED_PREFILL``); it is ``False``
on every layout in this version, so the fused path runs only on request.

.. autosummary::
    :toctree: ../generated

    prepare_msa_icp_indexer
    msa_icp_index_score_sharded_plan
    msa_icp_index_score_sharded_plan_device
    msa_icp_index_score_sharded
    msa_icp_topk_select_prefill
    msa_icp_prefill_score_select
    msa_icp_decode_index_score_sharded
    msa_icp_topk_select_publish
    msa_icp_decode_score_publish
    msa_icp_merge_candidates
    msa_icp_index_score_plan_storage
    msa_icp_index_score_columns
    msa_icp_decode_score_columns
    msa_icp_decode_pool_bytes
    msa_icp_prefill_pool_bytes
    msa_icp_comm_layout


flashinfer.qsa_ops
==================

The QSA (Qwen Sparse Attention) **indexer** of Qwen3.8-Flash-Next on SM90
(Hopper): it selects, for every query token, the 512 compressed key blocks
(4 tokens each) that the sparse attention reads. With ``q`` the 4-head index
query and ``k`` one 128-d compressed key per 4 tokens::

    score[r, j] = (1 / sqrt(128)) * sum_h relu(q[r, h, :] . k[j, :])

and the selection is the top 512 scores of the blocks a row can see (every
block when it sees at most 512). These APIs complement :ref:`apiqsa`, which
runs attention over caller-selected blocks.

.. list-table::
   :header-rows: 1

   * - API
     - Purpose
     - Kernel
   * - ``qsa_indexer_score_prefill``
     - prefill block scores over packed keys
     - warp-specialized WGMMA (CuTe DSL), TMA loads and stores
   * - ``qsa_indexer_topk``
     - exact top-512 per row of a score matrix
     - CuTe DSL, sampled threshold + one-pass candidate collection
   * - ``qsa_indexer_select_prefill``
     - prefill scores + top-512 with a bounded workspace
     - the two above
   * - ``qsa_indexer_score_decode``
     - decode / target-verify scores over the paged compressed-key cache
     - paged WGMMA scorer (bit-identical to SGLang's TileLang scorer) for page size 64
       and at most 4 rows per sequence; other shapes use the paged scorer of
       ``flashinfer.experimental.qwen_3_5_block``
   * - ``qsa_indexer_select_decode``
     - decode / target-verify scores + top-512
     - the two above

Inputs are bfloat16; scores are float32. Selected block ids are relative to
each row's window (request-relative compressed block ids), in arbitrary order,
padded with ``-1``; exact ties at the cutoff are broken arbitrarily. Every
operator is CUDA-graph capturable (no host synchronization; outputs and
workspaces can be preallocated).

.. currentmodule:: flashinfer.qsa_ops

.. autosummary::
    :toctree: ../generated

    qsa_indexer_score_prefill
    qsa_indexer_topk
    qsa_indexer_select_prefill
    qsa_indexer_score_decode
    qsa_indexer_select_decode
    prefill_scores_width
