.. _apimoe_ep_communication:

flashinfer.moe_ep: Expert-Parallel Communication
================================================

.. currentmodule:: flashinfer.moe_ep

Use :func:`create_communication` to run dispatch and combine around your own
expert kernel. The backends below communicate over NVLink.

1. :meth:`~MoEEpCommunication.dispatch` sends each token to the ranks that
   own its selected experts. A rank receives the token once, even if it
   owns several of those experts.
2. Your kernel applies the routing weights and sums the local expert
   outputs for each received token.
3. :meth:`~MoEEpCommunication.combine` sums the contributions from all
   ranks. Each source rank gets its results in the original token order.

.. _nvlink-one-sided-example:
.. _one-sided-dispatch-and-combine:

Dispatch and combine example
----------------------------

This example assumes each process has selected its GPU and joined a
``torch.distributed`` group called ``ep_group``. Each rank owns 16 experts.
Set ``max_tokens_per_rank=4096`` to reserve space for up to 4096 input
tokens per rank. For a step with at most 64 input tokens on any rank,
pass ``runtime_max_tokens_per_rank=64`` on every rank. Omitting it uses
the full capacity.

.. code-block:: python

    import torch
    import torch.distributed as dist
    from flashinfer.moe_ep import (
        BootstrapConfig,
        MoEEpCommParams,
        NVLinkOneSidedConfig,
        create_communication,
    )

    bootstrap = BootstrapConfig(
        world_size=dist.get_world_size(ep_group),
        rank=dist.get_rank(ep_group),
        process_group=ep_group,
    )
    params = MoEEpCommParams(
        num_experts=16 * bootstrap.world_size,
        top_k=8,
        hidden_size=7168,
        max_tokens_per_rank=4096,
    )
    comm = create_communication(bootstrap, params, backend=NVLinkOneSidedConfig())

    # For N local tokens, hidden_states is BF16 [N, 7168].
    # topk_ids (int32) and topk_weights (float32) each have shape [N, 8].
    recv = comm.dispatch(
        hidden_states, topk_ids, topk_weights, runtime_max_tokens_per_rank=64
    )
    expert_output = run_local_experts(recv)
    output = comm.combine(expert_output)

    # Run once on each rank after the last step.
    torch.cuda.synchronize()
    comm.destroy()

Replace ``run_local_experts`` with your expert kernel. Its input is a
:class:`MoEEpDispatchResult` with 64 slots per source rank. Ignore
unused slots and write each token's result to the corresponding slot
in a BF16 tensor of shape ``[bootstrap.world_size * 64, 7168]``.
The combined output has shape ``[N, 7168]``.

In a serving loop, reuse ``comm`` across steps. Call
:meth:`~MoEEpCommunication.destroy` on every rank before closing the
process group.

See :class:`NVLinkOneSidedConfig` for how the token limit affects protocol
selection and :class:`NVLinkOneSidedAlltoAll` for the per-call arguments.

Communication API
-----------------

.. autosummary::
    :toctree: ../generated
    :nosignatures:

    create_communication

.. autosummary::
    :toctree: ../generated
    :nosignatures:
    :template: autosummary/class_with_members.rst

    BootstrapConfig
    MoEEpCommParams
    MoEEpCommunication

.. _nvlink-backends:

Backends
--------

.. autosummary::
    :toctree: ../generated
    :nosignatures:
    :template: autosummary/class_with_members.rst

    NVLinkOneSidedConfig
    NVLinkOneSidedAlltoAll
    CakeAlltoAllConfig
    CakeAlltoAll
    NVLinkTwoSidedConfig
    NVLinkTwoSidedAlltoAll

.. _complete-ep-selection:

.. seealso::

    For complete MoE layers with expert computation, see :doc:`moe_ep`.
