.. _apiqsaops:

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
     - paged ``mma.sync`` scorer; rows of a sequence share key reads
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
