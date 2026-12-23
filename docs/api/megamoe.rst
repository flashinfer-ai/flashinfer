.. _apimegamoe:

flashinfer.megamoe
==================

.. currentmodule:: flashinfer.megamoe

SM90 W4A8 expert-parallel MegaMoE with NVFP4 fused/split and MXFP4 fused kernels.
All paths use FP8 E4M3 activations and return BF16 outputs. Execution requires
NVLink-connected Hopper GPUs within each node and a symmetric buffer allocated
collectively before CUDA graph capture. NVFP4 supports four or eight ranks on
one node. MXFP4 supports power-of-two rank counts from one to 32, including
multiple nodes through :class:`MegaMoENcclTransport`. The inter-node path needs
NCCL device API headers and a GIN-capable NCCL installation; set ``NCCL_HOME``
when these are not provided by the ``nvidia-nccl`` wheel. Set ``NCCL_GIN_TYPE=2``
before initializing the process group to select the supported GIN proxy backend.

Buffer and execution
--------------------

.. autosummary::
    :toctree: ../generated

    MegaMoESymmBuffer
    MegaMoENcclTransport
    nvfp4_mega_moe
    mxfp4_mega_moe

Replica plan (MXFP4 / FP8 block-scale)
--------------------------------------

Redundant expert slots per rank, the plan tables that route each logical
expert's token blocks onto its copies, and the weight copy of the slots whose
expert changed, either as a separate kernel or overlapped inside the fused
kernel. Supports single-node NVLink and multi-node NCCL GIN with canonical
MXFP4 (``8704`` B) and native FP8 ``128x128`` block-scale (``16512`` B)
weights. External routing/placement engines can update slot assignments
directly on the GPU without host synchronization via
:meth:`MegaMoEExpertSlots.update_slot_placement`.

.. autosummary::
    :toctree: ../generated

    MegaMoEExpertSlots

Compact block-FP8 expert weights
--------------------------------

The explicit HPC blockwise path supports two-node EP16 with static expert
placement and a BM64 non-swap kernel. The normalized record uses 16,512
bytes per tile. The native packer takes canonical E4M3 expert weights and
FP32 128x128 block scales and can write to a caller-owned ``out=`` pair
outside capture. Complete all readers of a reused buffer before repacking.

Keep the physical hidden width in :class:`MegaMoESymmBuffer`. To store only
logical weights, set ``hpc_logical_hidden`` to the smaller, 256-aligned
hidden width and pass the same logical width as ``padded_hidden`` to the
native packer. Padded FC1 K tiles and FC2 N tiles share one zero record.
Activation staging and output still use the physical hidden width. Use
``hpc_blockwise=True`` and the corresponding SiTU settings at launch.

TP-column partials and canonical arithmetic
-------------------------------------------

For a node-major two-node EP16 group, construct :class:`MegaMoESymmBuffer`
with ``hpc_tp_partials=True`` to preserve the BF16 subtotal from each expert
rank. The kernel merges the two DP subtotals in each TP column. This mode
requires static placement and the HPC block-FP8 path. The caller passes a
contiguous BF16 output of shape ``[8, num_tokens, physical_hidden]`` to
:func:`mxfp4_mega_moe`. Index ``p`` on the first axis holds the merged DP
contribution of expert ranks ``p`` and ``p + 8`` for this source rank's rows.
Use those columns before the caller's TP reduction, preserving any
projection or shared-expert merge that precedes it.

Set ``hpc_canonical_arithmetic=True`` on the same buffer to select precise
division and square root and the canonical RMS reduction tree when RMS
clipping is enabled. The math policy selects a separate JIT specialization.
For positive ``hpc_rms_clip``, also allocate ``hpc_rms_clip_workspace=True``
and pass the same threshold to the prewarm and launch functions. TP
partials and canonical arithmetic can be combined with a compact logical
weight width. Both are explicit options. The application should verify
its provider and compare its own reference outputs.

Construct the buffer and prewarm collectively before capture. In this
example each participant supplies an activation tensor and the packed
records for its local experts.

.. code-block:: python

    from flashinfer.megamoe import MegaMoESymmBuffer, mxfp4_mega_moe, prewarm_fp8_hpc

    buffer = MegaMoESymmBuffer(
        ep_group, num_experts, capacity, topk, physical_hidden, intermediate,
        transport=transport, num_nodes=2, hpc_logical_hidden=logical_hidden,
        hpc_rms_clip_workspace=clip > 0,
        hpc_tp_partials=True, hpc_canonical_arithmetic=True,
    )
    settings = dict(situ_beta=gate_beta, situ_linear_beta=up_beta, hpc_rms_clip=clip)
    prewarm_fp8_hpc(buffer, **settings)
    buffer.stage(x_fp8, x_scales, topk_ids, topk_scores)
    output = torch.empty(
        (8, num_tokens, physical_hidden), dtype=torch.bfloat16, device=device
    )
    mxfp4_mega_moe(output, fc1_records, fc2_records, buffer, hpc_blockwise=True, **settings)

Weight preparation
------------------

.. autosummary::
    :toctree: ../generated

    transform_nvfp4_weights_for_mega_moe
    transform_mxfp4_weights_for_mega_moe
    transform_fp8_block_weights_for_mega_moe
    transform_fp8_block_weights_for_mega_moe_native
