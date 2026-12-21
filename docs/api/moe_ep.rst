.. _apimoe_ep:

MoE Expert Parallelism
======================

.. currentmodule:: flashinfer.moe_ep

Expert parallelism (EP) distributes the experts of a mixture-of-experts
layer across GPUs. Each rank supplies its local tokens, the global IDs of
their top-k experts, and the routing weights. :func:`MoEEpLayer` sends each
token to the ranks that own its experts and returns the weighted sum of
their outputs to the source rank, in the original token order.

.. list-table::
   :header-rows: 1
   :widths: 20 42 38

   * - Mode
     - Execution
     - When to use it
   * - :class:`SplitConfig`
     - Dispatch → expert computation → combine
     - You want to pair an expert kernel with a specific communication backend.
   * - :class:`MegaConfig`
     - One kernel fuses communication and expert computation.
     - A fused kernel supports your GPU, model dimensions, and precision.

Set up the EP group
-------------------

The examples below run the same BF16 SwiGLU layer on two NVLink-connected
Blackwell GPUs (SM100 or SM103). The Mega example also requires NVSHMEM
with ``nvshmem4py`` and CuTe DSL. Save the Python blocks in order as
``ep.py`` and run ``torchrun --standalone --nproc-per-node=2 ep.py``.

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

Split
-----

Set ``comm`` to the backend that exchanges tokens and ``kernel`` to the
computation each rank runs on the tokens it receives. Here
:class:`NVLinkOneSidedConfig` selects a backend that requires the
low-latency, rank-major layout configured above.
The TensorRT-LLM BF16 kernel takes the up projection followed by the gate
projection in the first weight tensor.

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

For a custom expert kernel, you can also call
:doc:`dispatch and combine directly <moe_ep_communication>`.

Mega
----

Choose a fused kernel with ``megakernel``. It handles communication internally.
This Blackwell BF16 kernel expects the gate projection first. Setting
``apply_routing_weights_before_fc2=False`` applies the routing weights
after the down projection, as in the Split example.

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
process group. For the separate SM90 kernel API, see :doc:`megamoe`.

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

    MoEEpLayer

.. autosummary::
    :toctree: ../generated
    :nosignatures:
    :template: autosummary/class_with_members.rst

    FleetParams
    MoEWeightPack
    MoEEpTensors
    SplitConfig
    MoEEpSplitLayer
    MegaConfig
    MoEEpMegaLayer
    AutoConfig
    MoEEpAutoLayer
    MoEEpAutoWorkspace
