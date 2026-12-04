.. _apifused_moe:

flashinfer.fused_moe
====================

.. currentmodule:: flashinfer.fused_moe

This module provides fused Mixture-of-Experts (MoE) operations optimized for different backends and data types.

Types and Enums
---------------

.. autosummary::
    :toctree: ../generated

    RoutingMethodType
    WeightLayout

Shared activation helpers live in :mod:`flashinfer.tllm_enums` and are used by
both the TRT-LLM and CuteDSL MoE paths.

.. currentmodule:: flashinfer.tllm_enums

.. autosummary::
    :toctree: ../generated

    is_gated_activation

.. currentmodule:: flashinfer.fused_moe

Unified MoE API
---------------

Backend-agnostic configuration and layer types. ``QuantConfig`` carries the MMA
weight / activation formats and the layer output format as ``QuantFormat`` axes,
plus the NVFP4 4over6 recipe (``nvfp4_4over6``); passing a recipe there is the
supported alternative to the process-wide ``FLASHINFER_NVFP4_4OVER6*``
environment variables, described under :ref:`apiquantization`.

.. autosummary::
    :toctree: ../generated

    MoEConfig
    RoutingConfig
    QuantConfig
    QuantFormat
    ExpertConfig
    ExecutionConfig
    MoEFinalizeConfig
    BackendOptions
    MoEActivationPack
    MoEWeightPack
    CudnnFrostBf16Config
    CudnnFrostMxfp8Config
    CudnnFrostNvfp4Config
    CudnnFrostMxfp8Mxfp4Config

``MoELayer`` is the official entry point of this API: both its constructor and
its call operator are decorated with ``@flashinfer_api``, so they participate in
``FLASHINFER_LOGLEVEL`` logging and ``FLASHINFER_DUMP_*`` capture. The lower-level
per-backend functions above remain official in their own right — the two layers
are designed to co-exist, and neither supersedes the other.

.. autoclass:: MoELayer
    :members:
    :show-inheritance:

    .. automethod:: __init__
    .. automethod:: __call__

Frost low-latency backend
~~~~~~~~~~~~~~~~~~~~~~~~~

``FrostLowLatencyConfig`` is an explicit candidate for SM100/SM103/SM107.
It admits at most two tokens by default; ``max_num_tokens`` may be raised to
8. Prepare another backend view to allow fallback beyond that ceiling.
Precomputed routing is required; routing from logits, shared experts and
expert-parallel communication are outside this backend.

Supported weight/input pairs are MXFP4/MXFP8, MXFP8/MXFP8, BF16/BF16 and
NVFP4/NVFP4. All four pairs accept SwiGLU, SwiGLUStep, SiTU, GeGLU,
GeGLUTanh, ReLU, ReLU2, SiLU, GELU and Identity. SwiGLU alpha/beta/limit
and SwiGLUStep limit are configurable; other activations require defaults.
Pass the same activation to weight preparation and ``MoEConfig``.

MX uses one prepared weight view for Tensor Core and FMA tactics, with
FP32 activation followed by MXFP8 requantization. BF16 and NVFP4 use FMA,
round the activation and expert results to BF16, and combine with ordered
separate FP32 multiplication and addition. FMA requires top-k at most 32.
NVFP4 additionally requires H divisible by 512 and I by 128 and does not
support the 4over6 recipe. Use ``prepare_nvfp4_weights`` with canonical BF16
source weights; input quantization is shared with
``TrtllmFp4Config.prepare_activations``.

These are multi-kernel pipelines. The MX Tensor Core path uses PDL between
its fused projection/activation/quantizer and down projection. Prepare and
warm up before CUDA Graph capture. CuTe DSL 4.8 or newer is required.

.. autosummary::
    :toctree: ../generated

    FrostLowLatencyConfig

cuDNN Frost backend
~~~~~~~~~~~~~~~~~~~

Frost is a stable ``MoELayer`` backend on SM107a and SM120a. Its four configs
are included in the default backend list and can
also be selected through ``BackendOptions``. Candidates with unavailable weight
views or unsupported input shapes are skipped. It does not require
``FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS``.

.. list-table:: Supported configurations
   :header-rows: 1

   * - Config
     - Activation / weight format
     - Native weight-view key
   * - ``CudnnFrostBf16Config``
     - BF16 / BF16
     - ``cudnn_frost_bf16``
   * - ``CudnnFrostMxfp8Config``
     - MXFP8 / MXFP8
     - ``cudnn_frost_mxfp8``
   * - ``CudnnFrostNvfp4Config``
     - NVFP4 / NVFP4
     - ``cudnn_frost_nvfp4``
   * - ``CudnnFrostMxfp8Mxfp4Config``
     - MXFP8 / MXFP4
     - ``cudnn_frost_mxfp8_mxfp4``

Each config exposes ``prepare_weights`` and ``prepare_activations``. Frost also
accepts the corresponding canonical ``cutlass_*`` weight view without conversion;
when both exist, the Frost-named view takes precedence. The public API is:

.. code-block:: python

    from flashinfer.fused_moe import (
        BackendOptions, CudnnFrostNvfp4Config, ExpertConfig, MoEActivationPack,
        MoEConfig, MoELayer, MoEWeightPack, QuantConfig, QuantFormat, RoutingConfig,
    )

    backend = CudnnFrostNvfp4Config
    config = MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        experts=ExpertConfig(intermediate_size=intermediate_size),
        quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        backend=BackendOptions((backend(),)),
    )
    view = backend.prepare_weights(
        w1_bf16, w2_bf16, num_local_experts=num_experts,
        hidden_size=hidden_size, intermediate_size=intermediate_size,
        activation=config.activation,
    )
    weights = MoEWeightPack({"cudnn_frost_nvfp4": view})
    xq, xsf = backend.prepare_activations(x_bf16, quant=config.quant)
    activations = MoEActivationPack(xq, xsf, topk_ids, topk_weights)
    layer = MoELayer(config)
    output = layer(activations, weights)

The backend requires precomputed routing with contiguous int32 expert IDs and
FP32 routing weights, and returns finalized BF16 output. It supports the default
activation contracts; bias, expert parallelism, shared experts, custom activation
parameters, and routing from logits are unsupported. Hidden/intermediate sizes
must be positive multiples of 128. All four dtypes use measured model shortlists
where available and a bounded, factorized tactic search for other supported
shapes. Local expert counts are limited to 1024 and token counts to the configured
tuning ceiling, at most 2**20. Kernel identities describe implementation content,
independently of model dimensions.

Quantized FC1 weight scales accept expert-major or branch-major storage and may
be updated in place. For CUDA Graph replay, keep tensor pointers, shapes and
layouts fixed and update tensors before replay on the same stream.

After changing compiler or artifact configuration, call
``layer.refresh_backends()`` outside CUDA Graph capture, or reconstruct the
layer.

The validated SM107 dependency baseline is PyTorch 2.14.1, CuTe DSL 4.8.0, TVM-FFI
0.1.14.post1, and external PTXAS 13.4.92. CUDA 13.5 PTXAS is also validated.
The SM120 kernels were validated with PyTorch 2.14.0, CuTe DSL 4.7.1, TVM-FFI
0.1.13.post3, and CUDA 13.4 with the bundled assembler.
Runtime checks additionally require the DSL
primitives and PyTorch CUDA Graph resource-retention APIs used by the backend.
Older dependencies remain usable by other FlashInfer backends; these requirements
do not raise FlashInfer's global dependency floor.
Native JIT compilation also needs a complete CUDA toolkit for the target GPU, including
cuBLAS headers used by the shared CUTLASS preparation helpers. A standalone
PTXAS executable only supplies the assembler for Frost's DSL kernels.

On SM107, set ``FLASHINFER_CUDNN_FROST_PTXAS=/path/to/ptxas`` when the DSL bundles an older
assembler. ``CUDA_HOME`` alone does not replace that assembler. Unqualified
assemblers are rejected when building or refreshing a runner. Automatic selection
skips unavailable Frost candidates; explicit selection reports the missing requirement.
Both external PTXAS and the bundled assembler must report CUDA 13.4 or newer.
There is no patch-level minimum.
Use the latest assembler patch release for SM107 tensor-map updates.
SM120 kernels do not update tensor maps and retain capability-based compiler
admission without this SM107-specific assembler minimum.

Prepare and optionally autotune before CUDA Graph capture. Frozen device sources
ship in the wheel and are compiled for the requested geometry into the writable
FlashInfer cache. The four fixed routing/finalize adapters are also registered
for SM107 and SM120 AOT builds.
Geometry-specialized DSL kernels retain source/JIT delivery.
No runtime cuDNN Frontend installation is required.

Artifact catalogs use schema v4. Each architecture shares tile definitions;
gated/non-gated activation groups and compatible store policies expand into
kernel descriptors during preparation. Sources share exact activation fragments.
Device occupancy, L2 budget, pipeline stages and workspace are derived once from
the preparation device. Kernels support symbolic problem sizes with explicit
alignment and bounds; measured shortlists accelerate selection for known shapes,
and bounded heuristics supply candidates for other shapes.

Kernel IDs identify logical configurations. Source and compiler fingerprints
qualify compiled kernels and persisted tuning choices. Artifact tooling should use
``cudnn_frost.manifest.read_manifest`` and ``write_manifest`` to read expanded
records and preserve existing dimension catalogs. The reader also accepts schema
v2/v3 exports; ``dimension_catalog.write_catalog`` factors complete exports into
the dimension format.

Finalized precomputed ``MoELayer`` calls support ``FLASHINFER_TRACE_DUMP=1`` and
``MoELayer.__call__.fi_trace(self=layer, act_pack=activations, weight_pack=weights)``.
Traces preserve packed tensor shapes, dtypes, native weight views, and the layer
configuration. ``FLASHINFER_LOGLEVEL`` continues to control API logging.

The old ``flashinfer.experimental.cudnn_frost_selected_kernels_moe_grouped_gemm``
imports are compatibility aliases for one release after graduation. The separate
``cudnn_frost_grouped_gemm1_swiglu`` API remains experimental.

Specialized backend
~~~~~~~~~~~~~~~~~~~

``SpecializedMoEConfig`` is the backend of MoE kernels generated for one served
configuration each: a model's expert geometry, routing, quantization and token
counts on one GPU architecture. Each kernel registers automatically as a
subpackage of ``flashinfer/fused_moe/backends/specialized/kernels/`` and reads
the weight view of the backend whose data path it computes, so the default
backend list includes it, first, at no preparation cost. ``MoELayer`` binds the
kernels that serve its configuration and runs every other call on its other
candidates. A kernel admits only the calls where it was measured faster than the
other backends, so outside :func:`flashinfer.autotune` ``MoELayer`` runs a call
a kernel admits on it without timing the other candidates; under
``autotune(True)`` it times the backend against them like any candidate. A
kernel is built for a device by the first eager call it admits. Under CUDA Graph
capture it runs a call only when the layer already selected it eagerly for that
token count; any other captured call, including the first call of a token count
under capture, is captured on another candidate, untimed. That fallback needs
another configured backend that accepts the call and whose weight view is
prepared (in the default list, the backend whose view the kernel reads); with
``SpecializedMoEConfig`` alone the call raises ``NotImplementedError``. Make an
eager call of every token count before capturing it.
``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` keeps every call on the other
candidates, including a selection stored before it was set.
``flashinfer.fused_moe.backends.specialized.registered_kernels()`` lists the
kernels and ``flashinfer.fused_moe.backends.specialized.stats()`` returns their
diagnostics.

A kernel may instead own its weight view, one layout for all of its token counts:
``SpecializedMoEConfig.prepare_weights`` builds it for a layer the kernel serves,
and the caller registers it with ``MoEWeightPack.prepare_for("specialized", view)``.
The choice is made once per layer, when the weights are prepared: for a layer no
such kernel serves, or while ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` is set,
``prepare_weights`` raises ``NotImplementedError`` and the caller prepares another
backend's view instead. A layer holding the view runs every call on the kernel
(it holds no other copy of its experts), also when the kill switch is set later
and under CUDA Graph capture: the capture rule above is for kernels that read
another backend's view, while a layer holding the kernel's own view has no other
candidate, so its captured calls run on the kernel. Its first eager call, or
``prepare_weights`` given the layer's ``MoEConfig``, builds every token count up
to ``tune_max_num_tokens``, so a capture never compiles; a call captured before
either raises. The kernel ``mxfp4_w4a4_sm100`` works
this way: MXFP4 x MXFP4 on SM100 and SM103 for top-k 8, 128 to 384 experts (all
local or an equal slice of at least 1/64 of them), hidden size 4096 to 7168 and
intermediate size 256 to 2048 in multiples of 256, with BF16 activations
(quantized in-kernel), pre-routed or with single-group DeepSeek-V3 routing from
router logits, and every token count up to the layer's ``tune_max_num_tokens``
(``MoELayer`` rejects a larger call, as for every backend). The pipelines are
built for at most 16384 tokens per launch, so with a ceiling above that a call of
more than 16384 tokens runs as full 16384-token slices followed by the remainder,
on the same workspaces. A MXFP4 x MXFP4 layer outside that envelope that
``BatchInvariantFp4Config`` serves (the full expert set with
``do_finalize=True``, which both backends require, and a routing bias with
DeepSeek-V3 routing from router logits), for example intermediate size 128,
top-k other than 8 or grouped DeepSeek-V3 routing, is prepared for it instead,
and one ``MoELayer`` built with
``BackendOptions((SpecializedMoEConfig(), BatchInvariantFp4Config()))`` serves
both kinds of layer, each holding one weight view. The batch-invariant backend
is the correctness and rollback path of the layers it serves, not an accelerated
one: those layers (GLM-5.3 at MoE TP16 among them) run correctly on it, and the
kill switch moves every layer whose weights are prepared while it is set onto
it, at about 1.1x to 2.2x the kernel's time per call. The switch is read when the
weights are prepared, so it does not move a layer that already holds the
kernel's view: to roll a loaded model back, set it, prepare the weights again,
rebuild the ``MoELayer`` and capture its CUDA Graphs again. Give it pre-routed
top-k ids where the caller has them (its router-logits path adds 7 to
23 us at one token). It serves no expert-parallel shard, so a shard the kernel
declines (outside its envelope, or any shard while the kill switch is set) has
no MXFP4 x MXFP4 backend: ``prepare_weights`` given the layer's ``MoEConfig``
raises ``NoEligibleBackend`` with the reason while the weights are loaded. That
is the fail-fast check: building the ``MoELayer`` raises it too only for a shard
outside the envelope, while under the kill switch (which construction does not
read) a shard inside the envelope builds its ``MoELayer`` and would fail only at
its first call. The kernel's
workspaces are shared by the layers of one geometry on a device (GLM-5.3 TP4:
about 2.9 GB up to 8192 tokens, 3.9 GB for a ceiling of 16384 tokens or more;
TP1 4.7 GB, EP8 2.4 GB), so run those layers in stream order on one stream, as a
model's layers run.

.. autosummary::
    :toctree: ../generated

    SpecializedMoEConfig

Utility Functions
-----------------

.. autosummary::
    :toctree: ../generated

    convert_to_block_layout
    reorder_rows_for_gated_act_gemm
    interleave_cute_dsl_moe_weights
    prims_ts_fp4_block_scale_moe_routing_tile_n
    interleave_moe_weights_for_sm90_mixed_gemm
    interleave_moe_scales_for_sm90_mixed_gemm
    preprocess_moe_weights_for_sm90_mixed_gemm_humming
    fused_topk_deepseek
    hash_topk

The E8M0 range-clamping, residual-scale factorization, and FP4 payload-rewrite
scheme used by ``preprocess_moe_weights_for_sm90_mixed_gemm_humming`` is adapted
from `Humming <https://github.com/inclusionAI/humming>`_.

AlphaMoE Router (SM100/SM103)
-----------------------------

The standalone AlphaMoE frontend converts FP32 logits into top-k weights and an
expert-grouped, block-aligned route plan. Selection and ordering among exactly
equal routed logits are unspecified. The resulting plan can feed either the
AlphaMoE W8A8 or NVFP4 compute path and can be reused across launches to avoid
steady-state allocation.

.. autosummary::
    :toctree: ../generated

    AlphaMoERoutePlan
    allocate_alphamoe_route_plan
    alphamoe_fused_router

Multi-LoRA MoE (BGMV)
---------------------

Batched Gather-Matrix-Vector kernels for serving multiple LoRA adapters on
top of a Mixture-of-Experts layer (shrink + expand).

:func:`prepare_bgmv_moe` returns a graph-replayable plan. On SM90, SM100, SM103
and SM107 devices the generated Cake programs serve one LoRA slice with rank 8,
16, 32 or 64 and any hidden size that is a positive multiple of 8 (hidden 2688
and 3072 at rank 32 use the specialized measured bodies at 32 to 1024 tokens on
SM100, SM103 and SM107, ``plan.variant == "specialized"``; everything else, SM90
included, the runtime-hidden generic bundles, ``plan.variant == "generic"``);
the output has one owner per token, so replays
are bitwise reproducible. Arbitrary pair order (for example expert-sorted
dispatch) is served through a token->pair route index that the shrink kernels
publish and the expand kernels read in O(1) per CTA; the generic shrink splits the hidden
dimension over extra CTAs at small pair counts and reduces the partials in a fixed order.
Other inputs fall back to the portable
``bgmv_moe_shrink`` / ``bgmv_moe_expand`` kernels (``plan.backend_used ==
"portable"``) unless ``fallback=False`` is passed. ``backend="blackwell"`` and
``BGMVMoEBlackwellPlan`` are deprecated aliases of ``backend="cake"`` and
:class:`BGMVMoECakePlan`; with ``backend="blackwell"`` unsupported inputs raise
``ValueError`` unless ``fallback=True`` is passed.

.. autosummary::
    :toctree: ../generated

    bgmv_moe
    prepare_bgmv_moe
    BGMVMoECakePlan
    BGMVMoEPortablePlan
    bgmv_moe_shrink
    bgmv_moe_expand
    bgmv_moe_gemm1_lora_delta
    bgmv_moe_gemm2_lora_delta

CUTLASS Fused MoE
-----------------

.. autosummary::
    :toctree: ../generated

    cutlass_fused_moe

cuTile Fused MoE
----------------

.. autosummary::
    :toctree: ../generated

    CuTileBf16Config
    CuTileBf16Runner
    CuTileFp8PerTensorBf16Config
    CuTileFp8PerTensorBf16Runner
    CuTileFp8PerTensorConfig
    CuTileFp8PerTensorRunner
    CuTileMxfp4Bf16Config
    CuTileMxfp4Bf16Runner
    CuTileMxfp4Config
    CuTileMxfp4Runner
    CuTileMxfp4Mxfp8Config
    CuTileMxfp4Mxfp8Runner
    CuTileMxfp8Bf16Config
    CuTileMxfp8Bf16Runner
    CuTileMxfp8Config
    CuTileMxfp8Runner
    CuTileNvfp4Bf16Config
    CuTileNvfp4Bf16Runner
    CuTileNvfp4Config
    CuTileNvfp4Runner

TensorRT-LLM Fused MoE
----------------------

.. autosummary::
    :toctree: ../generated

    trtllm_bf16_moe
    trtllm_bf16_routed_moe
    trtllm_fp4_block_scale_moe
    trtllm_fp4_block_scale_routed_moe
    split_fp4_moe_weights_by_locality_domain
    trtllm_fp8_block_scale_moe
    trtllm_fp8_block_scale_routed_moe
    trtllm_fp8_per_channel_scale_moe
    trtllm_fp8_per_channel_scale_routed_moe
    trtllm_fp8_per_tensor_scale_moe
    trtllm_fp8_per_tensor_scale_routed_moe
    trtllm_mxint4_block_scale_moe
    trtllm_mxint4_block_scale_routed_moe
    trtllm_fused_moe_workspace_size

AlphaMoE FP8 Block-Scaled MoE (SM100/SM103)
--------------------------------------------

.. autosummary::
    :toctree: ../generated

    alphamoe_interleave_gated_weights
    alphamoe_fp8_block_scale_aligned_moe

AlphaMoE NVFP4 (SM100/SM103)
-----------------------------

The AlphaMoE path consumes packed E2M1 activations and weights with linear
per-16 E4M3 scales. The aligned entry consumes an existing routing plan; the
routed entry aligns the supplied expert IDs before compute. Shape-selected
stages perform gate/up projection, SwiGLU, NVFP4 requantization and down
projection. The aligned path uses FP32 scratch; selected routed paths use
FP32 or BF16 route storage before finalizing into caller-owned BF16 output.
Neither entry resets the caller's initial output. Three contiguous FP32
``[E]`` tensors provide the per-expert static ModelOpt scales: the gate scale
is applied before SiLU, the up scale before SwiGLU multiplication, and the down
scale before route weighting.

.. autosummary::
    :toctree: ../generated

    alphamoe_nvfp4_aligned_moe
    alphamoe_nvfp4_routed_moe
    prepare_nvfp4_w1_data
    prepare_nvfp4_w1_gate_up_data
    prepare_nvfp4_w1_gate_up_scales
    prepare_nvfp4_w1_scales
    prepare_nvfp4_w2_data
    prepare_nvfp4_w2_data_k256
    prepare_nvfp4_w2_scales
    prepare_nvfp4_w2_scales_k256

AlphaMoE NVFP4 prepared weight scales
-----------------------------------

The aligned entry consumes an existing routing plan. The routed entry also
aligns raw expert IDs and initializes the accumulation buffer. Both preserve
caller-owned BF16 output and retain the raw E4M3 scale inputs. Shape-selected
compute stages perform gate/up projection, SwiGLU, NVFP4 requantization, down
projection and weighted accumulation.

``prepare_nvfp4_w1_scales`` and ``prepare_nvfp4_w2_scales`` permute existing
scale bytes into immutable uint8 tensor-map panels. They perform no scale
arithmetic or requantization. Call them after the final device-local weight
layout is established and before warmup or graph capture. Keep the raw scale
tensors and the resulting panels alive for the layer's current weight load.
A subsequent weight load must replace the panels; they are derived buffers and
need not be saved in the model checkpoint.

For raw gate/up scales ``[E,N,K/16]``, the prepared shape is
``[E*(N/128)*(K/256),16,128]``. For raw down scales
``[E,K,N/32]``, it is ``[E*(K/128)*(N/256),8,128]``. At local dimensions
``E=256, N=1024, K=6144`` these require an additional 96 MiB and 48 MiB,
respectively, per weight pair. Preparation and its memory cost are separate
from repeated-request kernel timing.

Supply the buffers through optional keywords on either entry::

    from flashinfer.fused_moe import (
        prepare_nvfp4_w1_scales,
        prepare_nvfp4_w2_scales,
    )

    # Once, after device-local weight loading:
    w1_scale_prepared = prepare_nvfp4_w1_scales(gemm1_weights_scale)
    w2_scale_prepared = prepare_nvfp4_w2_scales(gemm2_weights_scale)
    prepared_scales = {
        "w1_scale_prepared": w1_scale_prepared,
        "w2_scale_prepared": w2_scale_prepared,
    }

    # Existing aligned or routed call: retain every raw argument and append
    # **prepared_scales. Reuse these same tensors for subsequent requests.

Omitting optional prepared scale tensors retains the existing scale paths.
The routed prepared-data paths below use W1 scales; the adjacent gate/up path
has its own paired scale carrier. Supplied prepared tensors must satisfy the
API's dtype, device, shape and alignment checks. No weight preparation occurs
inside a routed request.

AlphaMoE NVFP4 prepared gate/up data
----------------------------------

``prepare_nvfp4_w1_data`` permutes contiguous uint8 packed W1 weights
``[E,N,K/2]`` into ``[E*(N/128)*(K/256),128,128]`` panels. It preserves every
packed byte without dequantization or requantization and requires
``N % 128 == 0`` and ``K % 256 == 0``. The buffer occupies the same number of
bytes as raw W1: an additional 768 MiB at ``E=256, N=1024, K=6144``.

With compatible ``w1_scale_prepared`` and ``w1_data_prepared``, the routed
entry selects prepared-data paths for ``M=8``, ``M=128`` and ``M=512`` at
exactly ``N=1024, K=6144, E=256, top_k=8, block_m=8``. Other dimensions retain
their existing selection. Omitting ``w1_data_prepared`` retains the scale-only
or raw path. These data keywords belong to the routed entry, not the aligned
entry. The paths preserve caller output and use BF16 expert-route storage.
The eight-token path also keeps a separate FP32 initial-output seed; the
128-token and 512-token prepared-data paths finalize directly into caller
output in route order.

Prepare and pass ordinary data panels to the routed entry::

    from flashinfer.fused_moe import prepare_nvfp4_w1_data

    # Once, after the final device-local weight load:
    w1_data_prepared = prepare_nvfp4_w1_data(gemm1_weights)
    prepared_routed = dict(
        prepared_scales, w1_data_prepared=w1_data_prepared
    )
    # Append **prepared_routed to the existing routed call, retaining raw inputs.

AlphaMoE NVFP4 adjacent gate/up panels
------------------------------------

For the exact 512-token shape above, the routed entry also accepts
``w1_gate_up_data_prepared`` and ``w1_gate_up_scale_prepared``. These two
carriers place each gate panel next to its matching up panel. Supply both or
neither: supplying only one raises ``ValueError``. Both must be contiguous
uint8 tensors on the raw W1 device, with 16-byte-aligned addresses and these
shapes, where ``R = E*(N/256)*(K/256)``:

* data: ``[R,256,128]`` from ``prepare_nvfp4_w1_gate_up_data(gemm1_weights)``;
* scales: ``[R,32,128]`` from ``prepare_nvfp4_w1_gate_up_scales(
  w1_scale_prepared, gemm1_weights.shape)``.

Here ``N`` counts the combined gate/up rows in raw W1 ``[E,N,K/2]``. The
preparation requires ``N % 256 == 0`` and ``K % 256 == 0``. The scale helper
consumes the output of ``prepare_nvfp4_w1_scales``, not raw E4M3 scales. Both
helpers only permute bytes. At the supported local dimensions, the adjacent
data and scale buffers add 768 MiB and 96 MiB, respectively. Retaining ordinary
prepared-data panels as well incurs their separate memory cost.

A valid adjacent pair takes precedence at exactly
``M=512, N=1024, K=6144, E=256, top_k=8, block_m=8`` with supported route
metadata and 4-byte-aligned activation, W1 and W2 scale addresses. It does not
require the separate
``w1_scale_prepared``, ``w1_data_prepared`` or ``w2_scale_prepared`` arguments
at call time. Raw weights and raw scales remain required arguments. For other
shapes the adjacent pair does not select this specialization. Omitting both
retains the existing prepared-data, scale-only or raw selection. Invalid
supplied carriers are rejected rather than silently replaced.

Prepare the pair once and reuse it across routed requests::

    from flashinfer.fused_moe import (
        prepare_nvfp4_w1_scales,
        prepare_nvfp4_w1_gate_up_data,
        prepare_nvfp4_w1_gate_up_scales,
    )

    w1_scales = prepare_nvfp4_w1_scales(gemm1_weights_scale)
    adjacent_routed = {
        "w1_gate_up_data_prepared": prepare_nvfp4_w1_gate_up_data(gemm1_weights),
        "w1_gate_up_scale_prepared": prepare_nvfp4_w1_gate_up_scales(
            w1_scales, gemm1_weights.shape
        ),
    }
    # Append **adjacent_routed to the existing routed call; retain all raw inputs.

Prepare after the final device-local load or shard layout is established and
before warmup or CUDA graph capture. Keep the raw tensors and selected panels
alive and immutable; rebuild the panels whenever those weights or scales are
replaced. Shape checks cannot establish that a panel belongs to the current
weight values. The helpers do not maintain an automatic cache or fetch model
files. Reuse existing read-only model files as loading inputs, and keep any
optional derived-panel cache separate from the original checkpoint. Reuse
layer-owned device panels across requests instead of rebuilding them per call.
Prepared panels are derived buffers and need not be saved in the model
checkpoint. Preparation time and memory remain outside routed kernel timing.

The aligned entry keeps its existing ``None`` return value. The routed entry
returns the caller's output tensor. Neither entry resets caller output; provide
a zeroed output when a fresh result is wanted. The chosen implementation may
use separate compute launches and scratch storage. It does not promise a
single-kernel or entirely on-chip intermediate implementation.

Cake NVFP4 Warp Decode (SM100/SM103)
------------------------------------

The Cake warp-decode runner is a unified-MoE backend for exact SM100 and
exact SM103. Select it explicitly with
``CakeWarpDecodeConfig(backend="cake")``. The default backend list also ends
with a Cake entry: a ``MoELayer`` built without ``backend=`` selects it only
for a weight pack with a ``"cake"`` view and only when it measures faster
than every earlier eligible backend;
``FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES=1`` removes it. Each device loads
only its exact generated target. The current generated
portfolio fails closed outside these contracts:

* ``(activation, hidden_size, intermediate_size, num_experts, top_k)`` is
  exactly ``(SwiGLU(), 2048, 512, 512, 10)``,
  ``(SwiGLU(), 2048, 1536, 60, 4)``,
  ``(SwiGLU(), 2560, 768, 384, 4)``,
  ``(SiLU(), 6144, 1536, 192, 4)``,
  ``(SwiGLU(), 2048, 768, 128, 8)``,
  ``(SwiGLU(), 4096, 1536, 128, 8)``,
  ``(SwiGLU(), 2048, 512, 256, 8)``,
  ``(SwiGLU(), 4096, 1024, 512, 10)``,
  ``(SwiGLU(), 3072, 1536, 256, 8)``,
  ``(SwiGLU(alpha=1.702, beta=1.0, limit=7.0), 6144, 3072, 128, 4)``,
  ``(SiTU(gate_scale=4.0, linear_scale=25.0), 3584, 3072, 896, 16)``, or one
  of the sharded per-partition slices ``(SwiGLU(), 4096, 512, 512, 10)``,
  ``(SwiGLU(), 4096, 256, 512, 10)``, ``(SwiGLU(), 3072, 768, 256, 8)``,
  and ``(SwiGLU(), 3072, 384, 256, 8)``;
* the token count is 1--32, routing is ``UnpackedPrecomputed`` with contiguous
  int32 expert IDs and BF16 routing weights; an ID outside
  ``[0, num_experts)`` drops its routing slot (see below);
* quantization is NVFP4, finalization and PDL are enabled, and expert
  parallelism, fused shared experts, bias, and LoRA are disabled.

The backend reuses the physical weight and activation layouts prepared by
``TrtllmFp4Config``. Logical GEMM1 weights have
``intermediate_size * (2 if activation.is_gated else 1)`` rows: SwiGLU and SiTU use
``2 * intermediate_size`` gate/up rows while standalone SiLU uses
``intermediate_size`` rows. The packed E2M1 weights use the production
``MajorK`` 32-row MMA shuffle: physical row ``p`` is restored at logical row
``(p & ~31) + ((p & 7) << 2) + ((p & 31) >> 3)``. Their E4M3 block scales use
the production ``R128c4`` layout. Default SwiGLU and SiTU weight dictionaries
can be registered for both backend keys without copying. Parameterized SwiGLU consumes
the prepared per-expert ``gemm1_alpha``, ``gemm1_beta``, and ``gemm1_clamp_limit``
FP32 tensors. SiTU consumes ``gemm1_alpha`` as its gate scale and ``gemm1_beta``
as its linear scale, and requires no clamp tensor. The prepared values default to
the configured activation; per-expert tensor changes are consumed on every launch
and CUDA Graph replay.

Parameterized SwiGLU uses different beta/clamp units in the two backends.
Cake consumes the logical parameters. The official TRT-LLM runner consumes
``beta / d`` and ``clamp_limit / d``, where
``d = view["output1_scale_gate_scalar"]``. For non-unit gate scales, prepare a
separate official dictionary before launching; alpha and the physical weight
and scale tensors remain shared::

    official_view = dict(view)
    d = view["output1_scale_gate_scalar"]
    official_view["gemm1_beta"] = (view["gemm1_beta"] / d).contiguous()
    official_view["gemm1_clamp_limit"] = (view["gemm1_clamp_limit"] / d).contiguous()

Keep the logical dictionary registered for ``"cake"`` and register
``official_view`` for ``"trtllm_fp4_routed"``. The derived buffers are FP32
per-expert tensors. After changing logical beta, clamp limit, or gate scale,
refresh their contents with ``copy_`` before the next official launch or replay.
Perform conversion outside timing and CUDA Graph capture, preserving buffer
addresses already used by a captured graph.

Standalone SiLU has no supported TRT-LLM routed-MoE peer and its dictionary
must be registered only for ``"cake"``. The default-SwiGLU example below shares
its dictionary directly::

    cake = CakeWarpDecodeConfig(backend="cake")
    activation = SwiGLU()  # Or SiLU() for H6144/I1536/E192/top-k 4.
    view = cake.prepare_weights(
        w1_bf16,
        w2_bf16,
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=activation,
    )

    weights = MoEWeightPack()
    weights.prepare_for("cake", view)
    if activation == SwiGLU():
        weights.prepare_for("trtllm_fp4_routed", view)

    x_q, x_scale = cake.prepare_activations(x_bf16)
    activations = MoEActivationPack(
        x_q,
        x_scale,
        topk_ids,
        topk_weights_bf16,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
    )
    config = MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        experts=ExpertConfig(intermediate_size=intermediate_size),
        activation=activation,
        backend=BackendOptions((cake,)),
        execution=ExecutionConfig(enable_pdl=True),
    )
    output = MoELayer(config)(activations, weights)

The kernels drop every routing slot whose expert ID lies outside
``[0, num_experts)``, for example a ``-1`` padding slot. A dropped slot adds
nothing to the output, and its routing weight is ignored even when it is NaN or
Inf. Any number of a token's slots may be dropped, and a token without a valid
slot outputs zeros. The check runs on the device in every launch and CUDA Graph replay; no
host code reads ``topk_ids``, so the routing tensor may change between calls
and replays without any revalidation.

The runner prepares its route-map workspace before a timed launch or CUDA
Graph capture and reuses it for the same token count and geometry. Warm up each
shape before capturing it; an unseen workspace shape during capture is
rejected instead of initializing implicitly.

The runner retains a bounded prepared-workspace cache keyed by execution stream
and geometry. Preparation issues a generation receipt, and the binding records
completion events so explicit re-preparation or release cannot overtake submitted
work. Completion-event handles are retained in a bounded process-lifetime pool
so a live CUDA graph cannot reference a destroyed handle; a generation whose
accepted work cannot be recorded is quarantined instead of being reused. A
recycled allocator address cannot inherit stale metadata. Ordinary
``MoELayer`` calls receive per-stream workspaces automatically. Keep the runner
and its workspaces alive for the lifetime of any captured graph, and do not
concurrently replay multiple low-level graph executables that share one receipt.
Workspace receipts are positive, generation-specific, and single-use; an
unknown, stale, or repeated release is rejected rather than treated as a
successful retirement.
The runner-owned receipt lease strongly retains a workspace until retirement;
if retirement cannot prove completion, the storage remains quarantined until
process exit rather than returning to PyTorch's allocator. The 4096-address
event pool is likewise process-lifetime and requires a process restart after
exhaustion.
The matching module is also registered in exact SM100 and SM103 AOT builds when
MoE kernels are enabled. SM100 does not load or fall back to the SM103 module,
and other compute capabilities are rejected.

.. autosummary::
    :toctree: ../generated

    CakeWarpDecodeConfig
    CakeWarpDecodeRunner

Prims-TS Unified MoE (SM100/SM103)
----------------------------------

The Prims-TS runner is an explicit unified-MoE backend for SM100 and SM103.
Select it with ``PrimsTsConfig()``; it is not in the default backend list.
Coverage is NVFP4×NVFP4, MXFP4×MXFP8, MXFP4×BF16, BF16×BF16,
FP8PerTensor×FP8PerTensor, DeepSeekFp8×DeepSeekFp8, and MXFP8×MXFP8.
Routing and finalize stay on the TRT-LLM Gen path; only the GEMM middle stage
uses Prims-TS. NVFP4 and MXFP4 reuse ``TrtllmFp4Config``, BF16 reuses
``TrtllmBf16Config``, MXFP8 reuses ``TrtllmFp8BlockConfig``, and per-tensor FP8
reuses ``TrtllmFp8PerTensorConfig``. DeepSeekFp8 activations and scales match
``TrtllmFp8BlockConfig``, but the weight payloads are shuffled with epilogue
tile 64 and must not be registered under ``trtllm_fp8_block``. Prims-TS also
accepts 32x32 DeepSeekFp8 scale blocks (``hidden_states_scale`` of shape
``[hidden_size / 32, num_tokens]`` with matching weight scales), which the
TRT-LLM Gen path does not. One shared view can be registered for both keys::

    backend = PrimsTsConfig()
    quant = QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4)
    view = backend.prepare_weights(
        w1_bf16,
        w2_bf16,
        quant=quant,
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=SwiGLU(),
    )

    weights = MoEWeightPack()
    weights.prepare_for("prims_ts", view)
    weights.prepare_for("trtllm_fp4_routed", view)

    x_q, x_scale = backend.prepare_activations(x_bf16, quant=quant)
    activations = MoEActivationPack(x_q, x_scale, topk_ids, topk_weights)
    config = MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=top_k),
        quant=quant,
        experts=ExpertConfig(intermediate_size=intermediate_size),
        backend=BackendOptions((backend,)),
    )
    output = MoELayer(config)(activations, weights)

``intermediate_size`` must be a multiple of 128, except for DeepSeekFp8 with
32x32 scale blocks and MajorK weights, where ``hidden_size`` and
``intermediate_size`` need only be multiples of 32 (BlockMajorK weights keep
the 128 requirement). Fused shared experts and LoRA stay out of scope.

.. autosummary::
    :toctree: ../generated

    PrimsTsConfig
    PrimsTsRunner

Prims-TS Fused MoE
------------------

Experimental SM100, SM103, and SM107 Prims-TS backends.  Public entry points
match the corresponding ``trtllm_*`` APIs.

.. autosummary::
    :toctree: ../generated

    prims_ts_bf16_moe
    prims_ts_bf16_routed_moe
    prims_ts_fp4_block_scale_moe
    prims_ts_fp4_block_scale_routed_moe
    prims_ts_fp8_block_scale_moe
    prims_ts_fp8_block_scale_routed_moe
    prims_ts_fp8_per_tensor_scale_moe

The ``*_partitioned`` variants split one MoE layer across two green-context
streams with caller-owned weight shards and are supported on SM107 (Rubin)
only (see
``flashinfer.prims_ts.moe.MoePartitionResources`` and
``flashinfer.prims_ts.moe.shard_prepared_moe_weights``):

.. autosummary::
    :toctree: ../generated

    prims_ts_bf16_moe_partitioned
    prims_ts_fp4_block_scale_moe_partitioned
    prims_ts_fp8_block_scale_moe_partitioned
    prims_ts_fp8_per_tensor_scale_moe_partitioned

These symbols are defined in the backend modules and re-exported from
:mod:`flashinfer.fused_moe`:

* :func:`flashinfer.fused_moe.backends.prims_ts.bf16_op.prims_ts_bf16_moe`
* :func:`flashinfer.fused_moe.backends.prims_ts.bf16_op.prims_ts_bf16_moe_partitioned`
* :func:`flashinfer.fused_moe.backends.prims_ts.bf16_op.prims_ts_bf16_routed_moe`
* :func:`flashinfer.fused_moe.backends.prims_ts.fp4_op.prims_ts_fp4_block_scale_moe`
* :func:`flashinfer.fused_moe.backends.prims_ts.fp4_op.prims_ts_fp4_block_scale_moe_partitioned`
* :func:`flashinfer.fused_moe.backends.prims_ts.fp4_op.prims_ts_fp4_block_scale_routed_moe`
* :func:`flashinfer.fused_moe.backends.prims_ts.fp8_op.prims_ts_fp8_block_scale_moe`
* :func:`flashinfer.fused_moe.backends.prims_ts.fp8_op.prims_ts_fp8_block_scale_moe_partitioned`
* :func:`flashinfer.fused_moe.backends.prims_ts.fp8_op.prims_ts_fp8_block_scale_routed_moe`
* :func:`flashinfer.fused_moe.backends.prims_ts.fp8_op.prims_ts_fp8_per_tensor_scale_moe`
* :func:`flashinfer.fused_moe.backends.prims_ts.fp8_op.prims_ts_fp8_per_tensor_scale_moe_partitioned`

Standalone TRT-LLM Gen Routing
------------------------------

The routing stage the TRT-LLM Gen fused MoE launchers run before their GEMMs is
exposed on its own so expert selection and the permutation/padding bookkeeping
can be used (and tested) independently of quantization and GEMM configuration.

.. autosummary::
    :toctree: ../generated

    trtllm_gen_routing
    TrtllmGenRoutingResult

CuteDSL Fused MoE
-----------------

The CuteDSL backends are conditionally available when the
``nvidia-cutlass-dsl`` package is installed.

With NVFP4 expert weights on Blackwell, :func:`cute_dsl_fused_moe` and
:class:`CuteDslMoEWrapper` support two activation-precision choices:

* ``quant_mode="w4a4"`` uses packed NVFP4 activations and FP4 MMA.
* ``quant_mode="w4a16"`` keeps activations in BF16 and dequantizes packed
  NVFP4 weights online for BF16 MMA. The FC1-to-FC2 activation handoff also
  remains BF16.

For more on the W4A16 design and performance, see
`Faster-than-light NVFP4 decode—with precision
<https://humansand.ai/blog/faster-than-light-nvfp4-decode>`_ by Ziang Li at humans& ai.

.. autosummary::
    :toctree: ../generated

    cute_dsl_fused_moe_bf16
    cute_dsl_fused_moe
    cute_dsl_fused_moe_nvfp4
    cute_dsl_fused_moe_mxfp8_mxfp4
    b12x_fused_moe

.. autoclass:: CuteDslMoEWrapper
    :members:
    :inherited-members:
    :show-inheritance:

    .. automethod:: __init__

.. autoclass:: CuteDslBf16MoEWrapper
    :members:
    :inherited-members:
    :show-inheritance:

    .. automethod:: __init__

.. autoclass:: CuteDslMxfp8Mxfp4MoEWrapper
    :members:
    :inherited-members:
    :show-inheritance:

    .. automethod:: __init__

.. autoclass:: B12xMoEWrapper
    :members:
    :inherited-members:
    :show-inheritance:

    .. automethod:: __init__

MonoMoE (Single-Kernel Block-FP8, SM90a)
-----------------------------------------

Single-kernel top-K Mixture-of-Experts implementation specialized for the
Qwen3.5-35B block-FP8 shape on Hopper (SM90a). The full pipeline — routing,
up-projection, SiLU, down-projection and reduction — runs inside one kernel
launch. Use :func:`has_monomoe` to check availability before calling.

.. autosummary::
    :toctree: ../generated

    has_monomoe
    get_scratchpad_size_bytes
    alloc_scratchpad
    interleave_for_tma_wgmma_up
    mono_moe

cuDNN Grouped-GEMM MoE
----------------------

.. autosummary::
    :toctree: ../generated

    CudnnGroupedGemmBf16Config
    CudnnGroupedGemmBf16Runner
    CudnnGroupedGemmFp8PerTensorConfig
    CudnnGroupedGemmFp8PerTensorRunner
    CudnnGroupedGemmMxfp8Config
    CudnnGroupedGemmMxfp8Runner
    CudnnGroupedGemmNvfp4Config
    CudnnGroupedGemmNvfp4Runner


SM90 W4A16 latent-MoE routed-expert block
-----------------------------------------

Served through the ``"specialized"`` backend (``backend="auto"`` routes to
it on its dispatch allowlist; the composable ``"reference"`` torch path
serves everything else, including under
``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1``).

.. autofunction:: w4a16_mxfp4_latent_routed_moe
