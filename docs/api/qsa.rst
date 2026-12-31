.. _apiqsa:

flashinfer.qsa
=============

Paged token selection
---------------------

On SM80 and newer GPUs, :func:`flashinfer.qsa.qsa_fused_scorer_topk` scores
FP16 or BF16 paged keys and selects tokens without materializing a score
matrix. Each query row sees a request-local prefix of length ``seq_lens[t]``.
The indexer heads and attention heads can have different dimensions.

For packed attention, pass the same ``blk_base`` as the forward call and
set ``num_blocks`` to the number of entries in ``block_first``. Each byte
selects an entire four-token block. The forward call clips that block to
the row's inclusive token bounds. To attend to exactly the selected tokens
instead, append the valid count to each row of request-local indices for
:func:`flashinfer.sparse.qsa_sparse_paged_attention`.

.. code-block:: python

   ids, sel_blocks = flashinfer.qsa_fused_scorer_topk(
       index_q, index_k_cache, kv_page_indices, kv_indptr, hi - tok_base + 1,
       top_k=64, token_to_req=token_to_req, return_bitmap=True,
       blk_base=blk_base, num_blocks=block_first.numel(),
   )
   out, out_fp32, lse = flashinfer.qsa_forward(
       q, k, v, sel_blocks, lo, hi, blk_base, tok_base, block_first, block_last,
   )

Packed BF16 attention
---------------------

These forward APIs use cuDNN Frontend 1.32 or newer and do not register
an autograd function.

.. list-table:: Supported forward configurations
   :header-rows: 1

   * - API
     - Selection
     - Query / KV heads
     - GPU
   * - ``qsa_forward``
     - uint8 block bitmap
     - 12 / 1 or 24 / 2
     - SM100, SM103, SM107
   * - ``qsa_indexed_forward``
     - int32 token indices
     - 12 / 1
     - SM100, SM103

Both require head dimension 256 and return ``(out, out_fp32, lse)``.
``out`` is BF16 ``[T, Hq, 256]`` and ``lse`` is FP32 **natural-log** LSE
``[Hq, T]``. ``out_fp32`` is the FP32 output before the BF16 cast, with the
same shape as ``out``. When cuDNN Frontend omits it, FlashInfer returns
``None`` in its place rather than casting ``out`` back to FP32.
Empty selections produce zero output and negative-infinity LSE.
All tensors must be contiguous on one CUDA device. cuDNN validates tensor
metadata and compiler support; packed sequence boundaries and selection values
are caller contracts and are not copied to the host for validation.

The indexed API consumes distinct four-token groups, with ``-1`` padding and
an optional partial causal tail. Indices are absolute packed token IDs from
the query's own sequence. Width must be divisible by four and at most 2052.
It avoids the bitmap API's int32 ``[T, NB]`` compact-index scratch, which alone
uses 16 GiB at 128K tokens and 32K blocks.

Indexed forward is not bitwise repeatable: cuDNN's parallel index compaction
can change the attention accumulation order, including BF16 output values.
Sorting caller indices does not remove this internal ordering variation.
This API has no deterministic mode; account for this in reproducibility-sensitive
workloads, including reinforcement learning.

cuDNN allocates outputs and scratch and uses the input device's current CUDA
stream. Warm up each required configuration before CUDA graph capture.
Replay reads current selection tensors; no implicit selection cache is kept.
The cuDNN package requires CuTe DSL 4.8+; SM107 also needs a compiler build
with Rubin support. These APIs are separate from the paged-cache
:func:`flashinfer.sparse.qsa_sparse_paged_attention` interface.

.. code-block:: python

   import torch
   import flashinfer

   q = torch.randn(8, 12, 256, device="cuda", dtype=torch.bfloat16)
   k = torch.randn(8, 1, 256, device="cuda", dtype=torch.bfloat16)
   v = torch.randn_like(k)
   token = torch.arange(8, device="cuda", dtype=torch.int32)
   indices = torch.where(token[None, :] <= token[:, None], token[None, :], -1)
   out, out_fp32, lse = flashinfer.qsa_indexed_forward(q, k, v, indices)

.. currentmodule:: flashinfer.qsa

.. autosummary::
   :toctree: ../generated

   qsa_fused_scorer_topk
   qsa_forward
   qsa_indexed_forward
