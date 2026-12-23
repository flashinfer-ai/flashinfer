.. _apimoe_ep:
.. _moe-expert-parallelism:

flashinfer.moe_ep
=================

.. currentmodule:: flashinfer.moe_ep

Expert parallelism (EP) distributes the experts of a mixture-of-experts
(MoE) layer across GPUs. Each rank starts with its local tokens, the global IDs
of their top-k experts, and the routing weights. During a forward pass,
each token travels to the ranks that own its selected experts. The source
rank receives the weighted sum of their outputs in the original token order.

* **Complete layer.** Use :func:`MoEEpLayer` to create a layer that handles
  communication and expert computation. Call ``layer.forward(inputs)`` for
  each batch.
* **Communication only.** If your application runs the experts, use
  :func:`create_communication` to create a :class:`MoEEpCommunication`
  instance. Call :meth:`~MoEEpCommunication.dispatch` before your expert
  kernel and :meth:`~MoEEpCommunication.combine` afterwards. See the
  :ref:`communication example <nvlink-one-sided-example>`.

To select an execution mode, pass its configuration as ``backend`` to
:func:`MoEEpLayer`.

.. list-table::
   :header-rows: 1
   :widths: 15 55 30

   * - Mode
     - How it runs
     - Configuration
   * - :ref:`Split <split>`
     - Dispatch, expert computation, and combine run in sequence. Choose
       the communication backend and expert kernel independently.
     - :class:`SplitConfig`
   * - :ref:`Mega <mega>`
     - A single operator handles dispatch, expert computation, and combine.
     - :class:`MegaConfig`

Which mode is faster depends on the token count per rank, model dimensions,
and precision. Use :class:`AutoConfig` to compare compatible configurations
on your workload during :ref:`autotuning <moe-ep-autotuning>`.

GPU and interconnect requirements depend on the backend. For example,
Mega has kernels for both Hopper and Blackwell. A single NVLink domain
can span multiple hosts. For an EP group that spans NVLink domains,
Split can use NCCL-EP or NIXL-EP over RDMA with a compatible layout.
See the `backend support tables
<https://github.com/flashinfer-ai/flashinfer/blob/main/docs/design_docs/moe_ep_architecture.md#available-backends>`_
for supported combinations.

Set up the EP group
-------------------

This example runs a BF16 SwiGLU layer in both Split and Mega modes
using the same inputs and expert weights. The two kernels expect the gate
and up projections in different orders. See :class:`MoEWeightPack` for the
``w13`` layout each configuration requires.

**Example requirements.** The BF16 kernels below target Blackwell
(SM100 or SM103). Use two GPUs on one host in the same NVLink domain.
The Mega kernel also requires NVSHMEM with ``nvshmem4py`` and CuTe DSL.

Save the three Python blocks in order as ``ep.py``, then launch both ranks.

.. code-block:: bash

    torchrun --standalone --nproc-per-node=2 ep.py

Each rank owns four of the eight experts. Rank 0 holds experts 0 through 3
and rank 1 holds experts 4 through 7. The random tensors stand in for
local model weights, hidden states, and router scores.

.. code-block:: python

    import os

    import torch
    import torch.distributed as dist
    from flashinfer import fused_moe, moe_ep

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank, size = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42 + rank)

    experts, top_k, tokens = 8, 4, 64
    hidden, intermediate = 2048, 1024
    local = experts // size
    bootstrap = moe_ep.BootstrapConfig(world_size=size, rank=rank)
    fleet = moe_ep.FleetParams(
        num_experts=experts,
        max_tokens_per_rank=tokens,
        token_hidden_size=hidden,
        algorithm=moe_ep.EpAlgorithm.LOW_LATENCY,
        layout=moe_ep.EpLayout.RANK_MAJOR,
    )

    def weight(out_dim, in_dim):
        w = torch.randn(local, out_dim, in_dim, device="cuda")
        return (w / in_dim**0.5).bfloat16()

    up = weight(intermediate, hidden)
    gate = weight(intermediate, hidden)
    down = weight(hidden, intermediate)
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    scores = torch.randn(tokens, experts, device="cuda")
    logits, ids = scores.topk(top_k)
    inputs = moe_ep.MoEEpTensors(x, ids, logits.softmax(dim=-1))

.. _split:

Run the layer in Split mode
---------------------------

In Split mode, ``forward()`` runs dispatch, expert computation, and
combine in sequence. Set ``comm`` in :class:`SplitConfig` to handle dispatch
and combine, and ``kernel`` to run the local experts.

Here the NVLink one-sided backend requires the low-latency algorithm
and rank-major layout configured above. The TensorRT-LLM BF16 kernel
expects ``w13`` in ``[up, gate]`` order.

.. code-block:: python

    compute = fused_moe.MoEConfig(
        routing=fused_moe.RoutingConfig(num_experts=experts, top_k=top_k),
        quant=fused_moe.QuantConfig(),
        experts=fused_moe.ExpertConfig(
            intermediate_size=intermediate,
            local_expert_offset=rank * local,
            local_num_experts=local,
        ),
        backend=fused_moe.BackendOptions(
            candidates=(fused_moe.TrtllmBf16Config(),),
        ),
    )
    split = moe_ep.SplitConfig(
        comm=moe_ep.NVLinkOneSidedConfig(),
        kernel=moe_ep.FusedMoeKernelConfig(moe_config=compute),
    )
    split_weights = moe_ep.MoEWeightPack(torch.cat((up, gate), dim=1), down)
    layer = moe_ep.MoEEpLayer(bootstrap, fleet, split_weights, backend=split)
    split_output = layer.forward(inputs)
    torch.cuda.synchronize()
    layer.destroy()

.. _mega:

Run the layer in Mega mode
--------------------------

To run the same layer in Mega mode, pass the backend configuration as
``megakernel`` to :class:`MegaConfig`. The backend handles communication
internally.

.. note::

   Mega is an execution mode of :func:`MoEEpLayer`. It uses backends
   registered in ``flashinfer.moe_ep``. With the separate :doc:`megamoe`
   API, the user calls Hopper (SM90) W4A8 kernels directly and manages
   the symmetric buffer.

The SM100 BF16 CuTe DSL kernel below expects ``w13`` in ``[gate, up]`` order.
Setting ``apply_routing_weights_before_fc2=False`` applies the routing
weights after the down projection, as in the Split example.

.. code-block:: python

    mega = moe_ep.MegaConfig(
        megakernel=moe_ep.Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=intermediate,
            top_k=top_k,
            apply_routing_weights_before_fc2=False,
        ),
    )
    mega_weights = moe_ep.MoEWeightPack(torch.cat((gate, up), dim=1), down)
    layer = moe_ep.MoEEpLayer(bootstrap, fleet, mega_weights, backend=mega)
    mega_output = layer.forward(inputs)
    torch.cuda.synchronize()
    layer.destroy()
    dist.destroy_process_group()

Both outputs have shape ``[tokens, hidden]`` on each rank. In a serving
loop, reuse the layer across calls to ``forward()``. Call ``destroy()`` on
every rank after the final GPU work completes and before tearing down the
process group.

CUDA graphs
-----------

Warm up on all EP ranks before capturing ``forward()``. Capture a separate
graph for each token bucket, using the same input shapes as in warmup.
Update the input buffers in place before each replay.

* **Split.** Create ``state = layer.create_graph_state(inputs)`` outside
  capture. Run ``layer.forward(inputs, graph_state=state)`` once eagerly,
  then capture the same call. To keep graphs for multiple shapes alive,
  use a separate layer per shape. See :meth:`MoEEpSplitLayer.create_graph_state`.
* **Mega.** Call :meth:`MoEEpMegaLayer.warmup` with the inputs for each
  shape. For offline tuning profiles, :meth:`MoEEpMegaLayer.live_token_buckets`
  lists the available token buckets.
* **Automatic selection.** Call :meth:`MoEEpAutoLayer.warmup` during
  :ref:`autotuning <moe-ep-autotuning>`. For different values of
  ``runtime_max_tokens_per_rank``, create one workspace per limit with
  :meth:`MoEEpAutoLayer.create_workspace`. Pass the same ``workspace``
  to ``warmup()`` and the ``forward()`` call you capture.

.. _moe-ep-autotuning:

Autotuning
----------

To compare the two configurations, create one :func:`MoEEpLayer` with
``split_weights`` in ``[up, gate]`` order and
``backend=moe_ep.AutoConfig(candidates=(split, mega))``.
Keep the process group alive through tuning and inference. Before the first
``forward()``, call ``layer.warmup(inputs)`` in a ``flashinfer.autotune_v2()``
context on every rank. FlashInfer reuses a compatible plan or times each
complete forward pass. Each Split candidate keeps its communication backend.
See the `EP tuning guide
<https://github.com/flashinfer-ai/flashinfer/blob/main/docs/design_docs/moe_ep_architecture.md#complete-ep-selection>`_
for details.

API reference
-------------

.. autosummary::
   :toctree: ../generated
   :nosignatures:
   :template: autosummary/moe_ep.rst

   MoEEpLayer
   MoEEpCommunication
   BootstrapConfig
