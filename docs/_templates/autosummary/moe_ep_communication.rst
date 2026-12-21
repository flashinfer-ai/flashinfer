.. _apimoe_ep_communication:
.. _flashinfer-moe-ep-expert-parallel-communication:
.. _standalone-dispatch-and-combine:
.. _moeepcommunication:

{{ fullname | escape | underline }}

.. currentmodule:: {{ module }}

When running a custom expert kernel, call :meth:`~MoEEpCommunication.dispatch`
before the kernel and :meth:`~MoEEpCommunication.combine` afterwards.
For a layer that also runs the experts, see :func:`MoEEpLayer`.

Each rank receives a token only once, even if it owns several of the
selected experts. The kernel must apply the routing weights and sum
the contributions from those local experts into one output per token.

.. autosummary::
   :toctree: .
   :nosignatures:
   :template: autosummary/moe_ep.rst

   create_communication
   MoEEpCommParams

.. _nvlink-one-sided-example:
.. _one-sided-dispatch-and-combine:
.. _dispatch-and-combine-example:

Example
-------

This example assumes each rank owns 16 experts, has selected its GPU and
has joined a ``torch.distributed`` group called ``ep_group``. Pass the group to
:class:`BootstrapConfig` and set ``max_tokens_per_rank=4096`` in
:class:`MoEEpCommParams` to reserve space for up to 4096 input tokens per rank.

For a step with at most 64 input tokens on any rank, pass
``runtime_max_tokens_per_rank=64`` on every rank. Omitting it uses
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

.. _communication-api:

Methods
-------

.. autoclass:: MoEEpCommunication
   :members:
   :member-order: bysource

Dispatch result
---------------

.. autoclass:: MoEEpDispatchResult

.. _nvlink-backends:

Backends
--------

For direct calls to dispatch and combine, pass the backend configuration
to :func:`create_communication` as ``backend``. In a Split layer, use the same
configuration for ``comm`` in :class:`SplitConfig`.

.. autosummary::
   :toctree: .
   :nosignatures:
   :template: autosummary/class_with_members.rst

   NVLinkOneSidedAlltoAll
   NVLinkTwoSidedAlltoAll
   CakeAlltoAll

.. _complete-ep-selection:

.. seealso::

   To compare complete layer implementations, see
   :ref:`autotuning for MoE EP <moe-ep-autotuning>`.
