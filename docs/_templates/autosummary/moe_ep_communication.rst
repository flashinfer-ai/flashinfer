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

This example uses the default ``torch.distributed`` process group for EP.
Each rank owns 16 experts and has already selected its GPU and initialized
the group. Set ``max_tokens_per_rank=4096`` in :class:`MoEEpCommParams`
to reserve space for up to 4096 input tokens per rank.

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

    bootstrap = BootstrapConfig(world_size=dist.get_world_size(), rank=dist.get_rank())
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
    expert_output = comm.get_combine_input_buffer(torch.bfloat16)
    run_local_experts(recv, out=expert_output)
    output = comm.combine(expert_output)

    # Run once on each rank after the last step.
    torch.cuda.synchronize()
    comm.destroy()

Replace ``run_local_experts`` with a kernel that writes into ``out``.
Here ``recv.tokens_per_rank`` is 64, the limit passed to ``dispatch()``.
For each valid slot, write the weighted sum of local expert outputs to
the same slot in ``expert_output``. This BF16 tensor has shape
``[bootstrap.world_size * 64, 7168]``.
See :class:`MoEEpDispatchResult` for how to identify unused slots.
The combined output has shape ``[N, 7168]`` in the original token order.

Both protocols accept the buffer returned by
:meth:`~NVLinkOneSidedAlltoAll.get_combine_input_buffer`. With fence,
writing directly into this buffer avoids a copy. If your kernel allocates
its own output or another backend returns ``None`` for the buffer, pass
the kernel's output directly to ``comm.combine()``.

In a serving loop, reuse ``comm`` across steps. Call
:meth:`~MoEEpCommunication.destroy` on every rank before closing the
process group.

See :class:`NVLinkOneSidedConfig` for how the token limit affects protocol
selection and :class:`NVLinkOneSidedAlltoAll` for the per-call arguments
and CUDA Graph support.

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
   :template: autosummary/moe_ep_class.rst

   NVLinkOneSidedAlltoAll
   NVLinkTwoSidedAlltoAll
   CakeAlltoAll

.. _complete-ep-selection:

.. seealso::

   To compare complete layer implementations, see
   :ref:`autotuning for MoE EP <moe-ep-autotuning>`.
