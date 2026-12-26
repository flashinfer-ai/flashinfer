# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EP2/EP4/EP8/EP16/EP32 SM107 MegaMoE: MoEEpLayer vs Torch oracle.

Runs ONLY under its own torchrun invocation (``run_tests.sh mega_sm107``)::

    torchrun --nproc_per_node=4 -m pytest \
        tests/moe_ep/test_moe_ep_sm107_block_scaled_mega_multirank.py -v \
        -m "gpu_resources and arch_rubin"

Every rank builds the SAME global expert bank (fixed seed), the layer routes
real cross-rank EP traffic over the NVLink symmetric heap, and each rank's
output is checked against the pure-torch oracle evaluated over the full bank
for that rank's tokens. References share quantization helpers with preprocessing;
activation evaluation, accumulation, and intermediate requantization can round
differently from the kernel. Output checks use relative L2 tolerances and cover
NVFP4, MXFP8 E4M3/E5M2, and MXFP4 weights with MXFP8 E4M3 activations.
"""

from __future__ import annotations

import os
from dataclasses import replace

import pytest

import torch


pytest.importorskip("flashinfer.moe_ep.shims.sm107.cutedsl_megamoe")

from flashinfer.moe_ep import (  # noqa: E402
    BootstrapConfig,
    FleetParams,
    MegaConfig,
    MoEEpLayer,
    MoEEpTensors,
    MoEWeightPack,
    Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
    Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
    Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
    bootstrap_moe_ep_runtime,
    ensure_moe_ep_cuda_device,
    finalize_moe_ep_runtime,
)
from flashinfer.moe_ep.core.kernel.registry import (  # noqa: E402
    _MEGA_KERNEL_REGISTRY,
    create_mega_kernel,
)
from flashinfer.moe_ep.modes.mega_layer import MoEEpMegaLayer  # noqa: E402

HIDDEN = 512
INTERMEDIATE = 256
NUM_EXPERTS = 8
TOP_K = 4
NUM_TOKENS = 96
MAX_TOKENS = 128

# Relative L2 limits for kernel vs Torch outputs, not per-element error bounds.
_REL_L2_BAND = {"mxfp8_e4m3": 0.02, "mxfp8_e5m2": 0.02, "nvfp4": 0.06, "mxfp4": 0.06}


@pytest.fixture(autouse=True)
def ep_geometry(monkeypatch):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > NUM_EXPERTS:
        monkeypatch.setitem(globals(), "NUM_EXPERTS", max(64, world))


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")


def _launcher_ranks() -> tuple[int, int]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    return rank, world


def _global_problem(world_size: int):
    """Identical on every rank (fixed seed): full expert bank + per-rank tokens."""
    gen = torch.Generator(device="cuda").manual_seed(20260811)
    w13 = (
        torch.randn(
            NUM_EXPERTS,
            2 * INTERMEDIATE,
            HIDDEN,
            device="cuda",
            dtype=torch.float32,
            generator=gen,
        )
        * HIDDEN**-0.5
    ).to(torch.bfloat16)
    w2 = (
        torch.randn(
            NUM_EXPERTS,
            HIDDEN,
            INTERMEDIATE,
            device="cuda",
            dtype=torch.float32,
            generator=gen,
        )
        * INTERMEDIATE**-0.5
    ).to(torch.bfloat16)
    x = torch.randn(
        world_size,
        NUM_TOKENS,
        HIDDEN,
        device="cuda",
        dtype=torch.float32,
        generator=gen,
    ).to(torch.bfloat16)
    # Pin enough tokens to cover every destination rank, including EP8.
    topk_ids = torch.stack(
        [
            torch.stack(
                [
                    torch.randperm(NUM_EXPERTS, device="cuda", generator=gen)[:TOP_K]
                    for _ in range(NUM_TOKENS)
                ]
            )
            for _ in range(world_size)
        ]
    ).to(torch.int32)
    experts_per_rank = NUM_EXPERTS // world_size
    pinned = list(range(0, NUM_EXPERTS, experts_per_rank))
    pinned.extend(e for e in range(NUM_EXPERTS) if e not in pinned)
    for begin in range(0, len(pinned), TOP_K):
        row = pinned[begin : begin + TOP_K]
        # a partial last row (an expert count not a multiple of TOP_K) is
        # completed with other experts, so that its routes stay distinct
        row += [e for e in pinned if e not in row][: TOP_K - len(row)]
        topk_ids[:, begin // TOP_K] = torch.tensor(
            row, device="cuda", dtype=torch.int32
        )
    topk_weights = torch.softmax(
        torch.randn(
            world_size,
            NUM_TOKENS,
            TOP_K,
            device="cuda",
            dtype=torch.float32,
            generator=gen,
        ),
        dim=-1,
    )
    return w13, w2, x, topk_ids, topk_weights


def _megakernel_config(quant_kind: str, **overrides):
    if quant_kind == "nvfp4":
        return Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=INTERMEDIATE, top_k=TOP_K, **overrides
        )
    if quant_kind == "mxfp4":
        return Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=INTERMEDIATE, top_k=TOP_K, **overrides
        )
    if quant_kind == "mxfp4_mxfp8":
        return Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=INTERMEDIATE, top_k=TOP_K, **overrides
        )
    return Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=INTERMEDIATE, top_k=TOP_K, kind=quant_kind, **overrides
    )


@pytest.mark.arch_rubin
@pytest.mark.parametrize("family", ["inference", "genphase"])
@pytest.mark.parametrize("ikr,early", [(False, True), (False, False), (True, True)])
@pytest.mark.parametrize(
    "kind,situ,scaled",
    [
        (kind, True, False)
        for kind in ("nvfp4", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4", "mxfp4_mxfp8")
    ]
    + [("nvfp4", situ, True) for situ in (False, True)],
)
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_prequantized_situ_and_scaling_multirank(
    family, kind, situ, scaled, ikr, early
):
    from flashinfer.moe_ep import PrequantizedMoEWeights
    from tests.moe_ep.sm107_test_utils import (
        assert_reference,
        canonical_reference,
        quantize,
        weight_pack,
    )

    rank, world = _launcher_ranks()
    if world < 2:
        pytest.skip("requires torchrun with >= 2 ranks")
    bootstrap = BootstrapConfig(rank=rank, world_size=world)
    ensure_moe_ep_cuda_device(bootstrap)
    w13, w2, x, ids, scores = _global_problem(world)
    pack, norm, scalars = weight_pack(w13, w2, kind, scaled=scaled)
    local_count = NUM_EXPERTS // world
    local = slice(rank * local_count, (rank + 1) * local_count)
    local_pack = PrequantizedMoEWeights(
        *(getattr(pack, name)[local] for name in ("w13", "w2", "w13_scale", "w2_scale"))
    )
    kwargs = dict(in_kernel_fc2_reduce=ikr, apply_routing_weights_before_fc2=early)
    if family == "genphase":
        # Exercise the multi-rank reset path with the standard N128 geometry,
        # all four formats, and both separate and in-kernel reduction.
        kwargs.update(
            kernel_variant="genphase",
            cluster_shape_mn=(4, 1),
            fc2_use_bulk=True,
        )
    if situ:
        kwargs.update(activation="situ", situ_beta=1.25, situ_linear_beta=0.75)
    if kind == "nvfp4":
        kwargs["input_norm_const"] = norm
    cfg = _megakernel_config(kind, **kwargs)
    runtime = bootstrap_moe_ep_runtime(
        bootstrap, create_mega_kernel(cfg).runtime_requirements(bootstrap)
    )
    layers = []
    try:
        for prequantized_input in (False, True):
            layer = MoEEpLayer(
                bootstrap=BootstrapConfig(
                    rank=rank, world_size=world, auto_bootstrap=False
                ),
                fleet_params=FleetParams(
                    num_experts=NUM_EXPERTS,
                    max_tokens_per_rank=MAX_TOKENS,
                    token_hidden_size=HIDDEN,
                ),
                weights=local_pack,
                backend=MegaConfig(
                    megakernel=cfg, quantize_input=not prequantized_input
                ),
            )
            layers.append(layer)
            live = 0 if prequantized_input and rank == 0 else NUM_TOKENS
            current_ids = ids[rank, :live].clone()
            current_ids[::3, 0] = -1
            current_ids[1::7] = -1
            current_scores = scores[rank, :live].clone()
            current_scores[::3, 0] = float("nan")
            current_scores[1::7] = float("inf")
            xq, xsf = quantize(x[rank, :live], kind, norm)
            t = MoEEpTensors(
                xq if prequantized_input else x[rank, :live],
                current_ids,
                current_scores,
                scales=xsf if prequantized_input else None,
                **{name: value[local] for name, value in scalars.items()},
            )
            reference = canonical_reference(
                xq,
                xsf,
                t.topk_ids,
                t.topk_weights,
                pack,
                kind,
                situ=situ,
                early=early,
                scalars=scalars,
            )
            # An odd repeat count exercises the GenPhase grid phase across
            # calls before the shared workspace changes input/routing state.
            for _ in range(3 if family == "genphase" else 1):
                assert_reference(layer.forward(t), reference, kind)
        assert layers[0]._workspace is layers[1]._workspace
    finally:
        for layer in layers:
            layer.destroy()
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.parametrize(
    "kind", ["nvfp4", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4", "mxfp4_mxfp8"]
)
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_prequantized_situ_pooled_graph_with_scaling(kind):
    import torch.distributed as dist
    from flashinfer.moe_ep import PrequantizedMoEWeights
    from tests.moe_ep.sm107_test_utils import (
        assert_reference,
        canonical_reference,
        quantize,
        weight_pack,
    )

    rank, world = _launcher_ranks()
    if world < 2:
        pytest.skip("requires torchrun with >= 2 ranks")
    bootstrap = BootstrapConfig(rank=rank, world_size=world)
    ensure_moe_ep_cuda_device(bootstrap)
    w13, w2, x, ids, scores = _global_problem(world)
    count = NUM_EXPERTS // world
    local = slice(rank * count, (rank + 1) * count)
    config = dict(activation="situ", situ_beta=1.25, situ_linear_beta=0.75)
    cfg = _megakernel_config(kind, **config)
    runtime = bootstrap_moe_ep_runtime(
        bootstrap, create_mega_kernel(cfg).runtime_requirements(bootstrap)
    )
    layers, inputs, banks = [], [], []
    try:
        for index, (a, b) in enumerate(((w13, w2), (-w13, w2 * 0.75))):
            pack, norm, scalars = weight_pack(
                a, b, kind, scaled=kind == "nvfp4" and index == 0
            )
            banks.append((pack, norm, scalars))
            extra = (
                dict(
                    input_norm_const=norm,
                    **{name: value[local] for name, value in scalars.items()},
                )
                if kind == "nvfp4"
                else {}
            )
            cfg = _megakernel_config(kind, **config, **extra)
            local_pack = PrequantizedMoEWeights(
                *(
                    getattr(pack, name)[local]
                    for name in ("w13", "w2", "w13_scale", "w2_scale")
                )
            )
            layer = MoEEpLayer(
                bootstrap=BootstrapConfig(
                    rank=rank, world_size=world, auto_bootstrap=False
                ),
                fleet_params=FleetParams(
                    num_experts=NUM_EXPERTS,
                    max_tokens_per_rank=MAX_TOKENS,
                    token_hidden_size=HIDDEN,
                ),
                weights=local_pack,
                backend=MegaConfig(megakernel=cfg),
            )
            layers.append(layer)
            t = MoEEpTensors(x[rank].clone(), ids[rank].clone(), scores[rank].clone())
            if scalars:
                t.fc2_alpha = scalars["fc2_alpha"][local].clone()
            inputs.append(t)
            layer.warmup(t)
        assert layers[0]._workspace is layers[1]._workspace
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
            outputs = [
                layer.forward(t) for layer, t in zip(layers, inputs, strict=True)
            ]
        for iteration in range(3):
            for t in inputs:
                t.hidden_states.copy_(x[rank] * (1 + 0.1 * iteration))
                t.topk_ids.copy_((ids[rank] + iteration) % NUM_EXPERTS)
                t.topk_ids[::3, 0] = -1
            override = {}
            if kind == "nvfp4":
                override = {
                    "fc2_alpha": banks[0][2]["fc2_alpha"] * (0.6 + 0.1 * iteration)
                }
                inputs[0].fc2_alpha.copy_(override["fc2_alpha"][local])
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            for index, (output, t, (pack, norm, scalars)) in enumerate(
                zip(outputs, inputs, banks, strict=True)
            ):
                xq, xsf = quantize(t.hidden_states, kind, norm)
                reference = canonical_reference(
                    xq,
                    xsf,
                    t.topk_ids,
                    t.topk_weights,
                    pack,
                    kind,
                    situ=True,
                    scalars=scalars | (override if index == 0 else {}),
                )
                assert_reference(output, reference, kind)
    finally:
        for layer in layers:
            layer.destroy()
        finalize_moe_ep_runtime(runtime)


def _torch_oracle(
    x_rank,
    topk_ids_rank,
    topk_weights_rank,
    w13,
    w2,
    quant_kind,
    apply_routing_weights_before_fc2,
):
    """Full-bank oracle for one rank's tokens over the layer's exact quant path."""
    if x_rank.shape[0] == 0:
        return torch.empty((0, HIDDEN), device=x_rank.device, dtype=torch.bfloat16)
    import flashinfer.moe_ep.shims.sm107.cutedsl_megamoe as pkg

    w13_interleaved = pkg.interleave_gate_up_16(
        w13.to(torch.float32), intermediate_size=INTERMEDIATE
    ).contiguous()
    w2_f32 = w2.to(torch.float32).contiguous()
    if quant_kind == "nvfp4":
        x_q, x_sf = pkg.quantize_nvfp4_block16(x_rank.to(torch.float32))
        w13_q, w13_sf = pkg.quantize_nvfp4_block16(w13_interleaved)
        w2_q, w2_sf = pkg.quantize_nvfp4_block16(w2_f32)
    elif quant_kind == "mxfp4":
        x_q, x_sf = pkg.quantize_mxfp4_block32(x_rank.float())
        w13_q, w13_sf = pkg.quantize_mxfp4_block32(w13_interleaved)
        w2_q, w2_sf = pkg.quantize_mxfp4_block32(w2_f32)
    else:
        x_q, x_sf = pkg.quantize_mxfp8_block32(
            x_rank.to(torch.float32),
            (torch.float8_e4m3fn if quant_kind == "mxfp8_e4m3" else torch.float8_e5m2),
        )
        w13_q, w13_sf = pkg.quantize_mxfp8_block32(
            w13_interleaved,
            (torch.float8_e4m3fn if quant_kind == "mxfp8_e4m3" else torch.float8_e5m2),
        )
        w2_q, w2_sf = pkg.quantize_mxfp8_block32(
            w2_f32,
            (torch.float8_e4m3fn if quant_kind == "mxfp8_e4m3" else torch.float8_e5m2),
        )
    return pkg.compute_megamoe_reference_sm107_block_scaled(
        x_q,
        x_sf,
        topk_ids_rank,
        topk_weights_rank,
        w13_q,
        w13_sf,
        w2_q,
        w2_sf,
        quant_kind=quant_kind,
        local_expert_offset=0,
        gate_up_clamp=None,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
    )


def test_sm107_mega_kernels_are_registered():
    assert "sm107_mxfp8_mxfp8_bf16_cutedsl" in _MEGA_KERNEL_REGISTRY
    assert "sm107_nvfp4_nvfp4_bf16_cutedsl" in _MEGA_KERNEL_REGISTRY
    for kind in ("mxfp8_e4m3", "mxfp8_e5m2", "nvfp4", "mxfp4"):
        backend = create_mega_kernel(_megakernel_config(kind))
        assert backend.kernel_name().startswith("sm107_")


@pytest.mark.arch_rubin
@pytest.mark.parametrize("quant_kind", ["mxfp8_e4m3", "mxfp8_e5m2", "nvfp4"])
@pytest.mark.gpu_resources(count=1, architecture=107)
def test_sm107_preprocess_mega_weights_from_bf16(quant_kind):
    _require_cuda()
    from flashinfer.moe_ep import (
        preprocess_sm107_mxfp8_mega_weights,
        preprocess_sm107_nvfp4_mega_weights,
    )

    w13 = torch.randn(2, 2 * INTERMEDIATE, HIDDEN, device="cuda", dtype=torch.bfloat16)
    w2 = torch.randn(2, HIDDEN, INTERMEDIATE, device="cuda", dtype=torch.bfloat16)
    pack = MoEWeightPack(w13=w13, w2=w2)
    if quant_kind == "nvfp4":
        (fc1_w, fc1_sf), (fc2_w, fc2_sf) = preprocess_sm107_nvfp4_mega_weights(
            pack, intermediate_size=INTERMEDIATE, hidden_size=HIDDEN
        )
        assert fc1_w.shape == (2, HIDDEN // 2, 2 * INTERMEDIATE)
        assert fc2_w.shape == (2, INTERMEDIATE // 2, HIDDEN)
        assert fc1_sf.dtype == torch.float8_e4m3fn
        assert fc2_sf.dtype == torch.float8_e4m3fn
    else:
        (fc1_w, fc1_sf), (fc2_w, fc2_sf) = preprocess_sm107_mxfp8_mega_weights(
            pack, intermediate_size=INTERMEDIATE, hidden_size=HIDDEN, kind=quant_kind
        )
        assert fc1_w.shape == (2, HIDDEN, 2 * INTERMEDIATE)
        assert fc2_w.shape == (2, INTERMEDIATE, HIDDEN)
        assert fc1_w.dtype == (
            torch.float8_e4m3fn if quant_kind == "mxfp8_e4m3" else torch.float8_e5m2
        )
        assert fc2_w.dtype == (
            torch.float8_e4m3fn if quant_kind == "mxfp8_e4m3" else torch.float8_e5m2
        )
        assert fc1_sf.dtype == torch.float8_e8m0fnu
        assert fc2_sf.dtype == torch.float8_e8m0fnu


@pytest.mark.arch_rubin
@pytest.mark.parametrize(
    "quant_kind, in_kernel_fc2_reduce, apply_routing_weights_before_fc2",
    [
        (kind, ikr, early)
        for kind in ("mxfp8_e4m3", "mxfp8_e5m2", "nvfp4", "mxfp4")
        for ikr, early in ((False, True), (False, False), (True, True))
    ],
)
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_moe_ep_sm107_block_scaled_mega_multirank_torch_oracle(
    quant_kind, in_kernel_fc2_reduce, apply_routing_weights_before_fc2
):
    _require_cuda()
    rank, world_size = _launcher_ranks()
    if world_size < 2:
        pytest.skip("requires torchrun with >= 2 ranks")

    bootstrap = BootstrapConfig(world_size=world_size, rank=rank)
    ensure_moe_ep_cuda_device(bootstrap)
    w13, w2, x, topk_ids, topk_weights = _global_problem(world_size)
    experts_per_rank = NUM_EXPERTS // world_size
    local = slice(rank * experts_per_rank, (rank + 1) * experts_per_rank)

    cfg = _megakernel_config(
        quant_kind,
        in_kernel_fc2_reduce=in_kernel_fc2_reduce,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
    )
    kernel = create_mega_kernel(cfg)
    runtime = bootstrap_moe_ep_runtime(
        bootstrap, kernel.runtime_requirements(bootstrap)
    )
    try:
        mega = MoEEpLayer(
            bootstrap=BootstrapConfig(
                world_size=world_size, rank=rank, auto_bootstrap=False
            ),
            fleet_params=FleetParams(
                num_experts=NUM_EXPERTS,
                max_tokens_per_rank=MAX_TOKENS,
                token_hidden_size=HIDDEN,
            ),
            weights=MoEWeightPack(w13=w13[local].clone(), w2=w2[local].clone()),
            backend=MegaConfig(megakernel=cfg),
        )
        assert isinstance(mega, MoEEpMegaLayer)

        band = _REL_L2_BAND[quant_kind]
        # Changing routes and live counts, one idle rank, all ranks idle, then
        # nonzero reuse. Every rank still launches at every collective step.
        for iteration, live in enumerate(
            (NUM_TOKENS, 0 if rank == 0 else NUM_TOKENS - 3, 0, 1, NUM_TOKENS)
        ):
            current_x = x[rank, :live] * (1 + 0.1 * iteration)
            current_ids = (topk_ids[rank, :live] + iteration) % NUM_EXPERTS
            current_ids[::3, 0] = -1
            current_weights = topk_weights[rank, :live] * (1 + 0.2 * iteration)
            y = mega.forward(
                MoEEpTensors(
                    hidden_states=current_x,
                    topk_ids=current_ids,
                    topk_weights=current_weights,
                )
            )
            y_ref = _torch_oracle(
                current_x,
                current_ids,
                current_weights,
                w13,
                w2,
                quant_kind,
                apply_routing_weights_before_fc2=(cfg.apply_routing_weights_before_fc2),
            )[:live]
            yk = y[:live].to(torch.float32)
            yr = y_ref.to(torch.float32)
            rel_l2 = (yk - yr).norm() / yr.norm().clamp_min(1e-6)
            print(
                f"[sm107 multirank] rank={rank} kind={quant_kind} "
                f"ikr={in_kernel_fc2_reduce} iter={iteration} "
                f"rel_l2={rel_l2.item():.5f} "
                f"max|d|={(yk - yr).abs().max().item() if live else 0:.5f}"
            )
            assert rel_l2.item() < band, (
                f"rank {rank} iter {iteration}: rel_l2 {rel_l2.item()} out of "
                f"band {band}"
            )
        mega.destroy()
    finally:
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.parametrize("kind", ["nvfp4", "mxfp4", "mxfp8_e4m3", "mxfp8_e5m2"])
@pytest.mark.parametrize("variant", ["standard", "genphase"])
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_sm107_pooled_layers_graph_rebinds_weights_and_stream(kind, variant):
    import torch.distributed as dist

    rank, world = _launcher_ranks()
    if world < 2:
        pytest.skip("requires torchrun with at least two ranks")
    bootstrap = BootstrapConfig(rank=rank, world_size=world)
    ensure_moe_ep_cuda_device(bootstrap)
    w13, w2, x, ids, scores = _global_problem(world)
    local_experts = NUM_EXPERTS // world
    local = slice(rank * local_experts, (rank + 1) * local_experts)
    cfg = _megakernel_config(
        kind,
        **(
            dict(kernel_variant="genphase", cluster_shape_mn=(4, 1), fc2_use_bulk=True)
            if variant == "genphase"
            else {}
        ),
    )
    kernel = create_mega_kernel(cfg)
    runtime = bootstrap_moe_ep_runtime(
        bootstrap, kernel.runtime_requirements(bootstrap)
    )
    layers = []
    try:
        banks = [(w13, w2), (-w13, w2 * 0.75)]
        tensors = MoEEpTensors(x[rank].clone(), ids[rank].clone(), scores[rank].clone())
        for a, b in banks:
            layer = MoEEpLayer(
                bootstrap=BootstrapConfig(
                    rank=rank, world_size=world, auto_bootstrap=False
                ),
                fleet_params=FleetParams(
                    num_experts=NUM_EXPERTS,
                    max_tokens_per_rank=MAX_TOKENS,
                    token_hidden_size=HIDDEN,
                ),
                weights=MoEWeightPack(w13=a[local].clone(), w2=b[local].clone()),
                backend=MegaConfig(megakernel=cfg),
            )
            layers.append(layer)
            layer.warmup(tensors)
        assert layers[0]._workspace is layers[1]._workspace
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        capture_stream = torch.cuda.Stream()
        with torch.cuda.graph(graph, stream=capture_stream):
            outputs = [layer.forward(tensors) for layer in layers]
        for iteration in range(3):
            tensors.hidden_states.copy_(x[rank] * (1 + iteration * 0.2))
            tensors.topk_ids.copy_((ids[rank] + iteration) % NUM_EXPERTS)
            tensors.topk_ids[::3, 0] = -1
            tensors.topk_weights.copy_(scores[rank] * (1 + iteration * 0.1))
            tensors.topk_ids[1::7] = -1
            tensors.topk_weights[::3, 0] = float("nan")
            tensors.topk_weights[1::7] = float("inf")
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            for output, (a, b) in zip(outputs, banks, strict=False):
                reference = _torch_oracle(
                    tensors.hidden_states,
                    tensors.topk_ids,
                    tensors.topk_weights,
                    a,
                    b,
                    kind,
                    True,
                )
                error = (
                    output.float() - reference.float()
                ).norm() / reference.float().norm().clamp_min(1e-6)
                assert (
                    torch.isfinite(output).all() and float(error) < _REL_L2_BAND[kind]
                )
        del graph, outputs
    finally:
        for layer in layers:
            layer.destroy()
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_mxfp4_k3_routed_expert_geometry_multirank():
    from tests.moe_ep.sm107_test_utils import run_mxfp4_k3_geometry

    rank, world = _launcher_ranks()
    if world < 2:
        pytest.skip("requires torchrun with >= 2 ranks")
    run_mxfp4_k3_geometry(rank, world)


@pytest.mark.arch_rubin
@pytest.mark.parametrize(
    "kind,variant,combine,early,ikr",
    [
        (kind, variant, "bf16", early, ikr)
        for kind in ("nvfp4", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4", "mxfp4_mxfp8")
        for variant in ("inference", "genphase")
        for early, ikr in ((False, False), (True, False), (True, True))
    ]
    + [
        (kind, "inference", combine, early, False)
        for kind in ("nvfp4", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4", "mxfp4_mxfp8")
        for combine in ("nvfp4", "mxfp8")
        for early in (False, True)
    ],
)
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_masked_nonfinite_scores_pooled_graph(kind, variant, combine, early, ikr):
    import torch.distributed as dist
    from tests.moe_ep.sm107_test_utils import quantize, weight_pack

    def check_output(output, reference):
        assert torch.isfinite(output).all()
        if ikr:
            # Atomic accumulation need not reproduce the same addition order.
            error = (output.float() - reference.float()).norm()
            assert float(error / reference.float().norm().clamp_min(1e-6)) < 0.02
        else:
            torch.testing.assert_close(output, reference, rtol=0, atol=0)

    rank, world = _launcher_ranks()
    if world < 2:
        pytest.skip("requires torchrun with at least two ranks")
    bootstrap = BootstrapConfig(rank=rank, world_size=world)
    ensure_moe_ep_cuda_device(bootstrap)
    w13, w2, x, ids, scores = _global_problem(world)
    cfg = _megakernel_config(
        kind,
        kernel_variant=variant,
        combine_dtype=combine,
        apply_routing_weights_before_fc2=early,
        in_kernel_fc2_reduce=ikr,
        **(
            dict(cluster_shape_mn=(4, 1), fc2_use_bulk=True)
            if variant == "genphase"
            else {}
        ),
    )
    runtime = bootstrap_moe_ep_runtime(
        bootstrap, create_mega_kernel(cfg).runtime_requirements(bootstrap)
    )
    count = NUM_EXPERTS // world
    local = slice(rank * count, (rank + 1) * count)
    layers, inputs = [], []
    graph = None
    try:
        pack, _, _ = weight_pack(w13, w2, kind)
        local_pack = type(pack)(
            *(
                getattr(pack, name)[local]
                for name in ("w13", "w2", "w13_scale", "w2_scale")
            )
        )
        for prequantized in (False, True):
            layer = MoEEpLayer(
                bootstrap=BootstrapConfig(
                    rank=rank, world_size=world, auto_bootstrap=False
                ),
                fleet_params=FleetParams(
                    num_experts=NUM_EXPERTS,
                    max_tokens_per_rank=MAX_TOKENS,
                    token_hidden_size=HIDDEN,
                ),
                weights=local_pack,
                backend=MegaConfig(megakernel=cfg, quantize_input=not prequantized),
            )
            layers.append(layer)
            xq, sf = quantize(x[rank], kind)
            t = MoEEpTensors(
                xq if prequantized else x[rank].clone(),
                ids[rank].clone(),
                scores[rank].clone(),
                scales=sf if prequantized else None,
            )
            inputs.append(t)
            layer.warmup(t)
        assert layers[0]._workspace is layers[1]._workspace
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = [
                layer.forward(t) for layer, t in zip(layers, inputs, strict=True)
            ]
        for iteration, value in enumerate((float("nan"), float("inf"), -float("inf"))):
            for t in inputs:
                t.topk_ids.copy_((ids[rank] + iteration) % NUM_EXPERTS)
                t.topk_ids[::3, 0] = -1
                t.topk_ids[1::7] = -1
                if iteration == 2 and rank == 0:
                    t.topk_ids.fill_(-1)
                t.topk_weights.copy_(scores[rank])
                t.topk_weights.masked_fill_(t.topk_ids == -1, 0)
            expected = [
                layer.forward(t).clone()
                for layer, t in zip(layers, inputs, strict=True)
            ]
            for t in inputs:
                t.topk_weights.masked_fill_(t.topk_ids == -1, value)
            if combine != "bf16":
                # Masked return slots are not written by FC2 or cleared by launch.
                ws = layers[0]._workspace
                assert ws.kernel.masks_invalid_combine_slots
                ws._pre_reduced_activation.view(torch.uint8).fill_(255)
                ws._pre_reduced_activation_sf.view(torch.uint8).fill_(255)
            for layer, t, reference in zip(layers, inputs, expected, strict=True):
                check_output(layer.forward(t), reference)
                torch.testing.assert_close(
                    layer._workspace.topk_weights[: t.topk_ids.shape[0]],
                    t.topk_weights.float(),
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )
            for _ in range(3):
                graph.replay()
                torch.cuda.synchronize()
                for output, reference in zip(outputs, expected, strict=True):
                    check_output(output, reference)
    finally:
        if graph is not None:
            graph.reset()
        for layer in layers:
            layer.destroy()
        finalize_moe_ep_runtime(runtime)


def _assert_collective_reference(actual, expected, kind):
    import torch.distributed as dist

    from tests.moe_ep.sm107_test_utils import assert_reference

    failure = None
    try:
        assert_reference(actual, expected, kind)
    except AssertionError as error:
        failure = str(error)
    failed = torch.tensor(int(failure is not None), device="cuda", dtype=torch.int32)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    assert not failed.item(), failure or "reference failed on another rank"


@pytest.mark.arch_rubin
@pytest.mark.parametrize("family", ["inference", "genphase"])
@pytest.mark.parametrize(
    "kind,quantize_input,eplb",
    [("mxfp4_mxfp8", True, False)]
    + [
        (kind, quantize_input, True)
        for kind in ("nvfp4", "mxfp4_mxfp8", "mxfp4", "mxfp8_e4m3", "mxfp8_e5m2")
        for quantize_input in (True, False)
    ],
)
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_transformed_expert_updates_in_captured_graph(
    kind, family, quantize_input, eplb, monkeypatch
):
    """Replicate experts into physical slots and update their captured weights."""
    import torch.distributed as dist

    from flashinfer.moe_ep import EplbRouting, PrequantizedMoEWeights
    from flashinfer.moe_ep.core.validation.common import MoEEpConfigError
    from tests.moe_ep.sm107_test_utils import canonical_reference, quantize, weight_pack

    rank, world = _launcher_ranks()
    if world < 2:
        pytest.skip("requires torchrun with at least two ranks")
    if eplb:
        monkeypatch.setenv("FLASHINFER_SM107_MEGA_CHECK_ROUTES", "0")
        monkeypatch.setenv("FLASHINFER_MEGA_FUSED_STAGE", "1")
    # Keep the same replicated expert bank at every EP width.
    for name, value in dict(
        HIDDEN=512,
        INTERMEDIATE=256,
        NUM_EXPERTS=64,
        TOP_K=4,
        NUM_TOKENS=16,
        MAX_TOKENS=32,
    ).items():
        monkeypatch.setitem(globals(), name, value)
    bootstrap = BootstrapConfig(rank=rank, world_size=world)
    ensure_moe_ep_cuda_device(bootstrap)
    cfg = _megakernel_config(
        kind,
        kernel_variant=family,
        apply_routing_weights_before_fc2=False,
        **(
            dict(cluster_shape_mn=(4, 1), fc2_use_bulk=True)
            if family == "genphase"
            else {}
        ),
    )
    kernel = create_mega_kernel(cfg)
    runtime = bootstrap_moe_ep_runtime(
        bootstrap, kernel.runtime_requirements(bootstrap)
    )
    layer = None
    graph = None
    try:
        w13, w2, x, _, scores = _global_problem(world)
        logical_experts = NUM_EXPERTS // 2
        ids = (
            torch.arange(world * NUM_TOKENS * TOP_K, device="cuda").reshape(
                world, NUM_TOKENS, TOP_K
            )
            % logical_experts
        )
        count = NUM_EXPERTS // world
        local = slice(rank * count, (rank + 1) * count)
        fleet = FleetParams(
            num_experts=NUM_EXPERTS,
            max_tokens_per_rank=MAX_TOKENS,
            token_hidden_size=HIDDEN,
        )

        def prepare(a, b):
            pack, _, _ = weight_pack(a, b, kind)
            local_pack = PrequantizedMoEWeights(
                *(
                    getattr(pack, name)[local]
                    for name in ("w13", "w2", "w13_scale", "w2_scale")
                )
            )
            return pack, kernel.preprocess_weights(local_pack, fleet)

        original_pack, transformed = prepare(w13, w2)
        replica_w13 = torch.cat((w13[:logical_experts], w13[:logical_experts]))
        replica_w2 = torch.cat((w2[:logical_experts], w2[:logical_experts]))
        replica_pack, replica_weights = prepare(replica_w13, replica_w2)
        changed_w2 = replica_w2.clone()
        changed_w2[logical_experts:] *= 0.5
        changed_pack, changed_weights = prepare(replica_w13, changed_w2)
        pointers = tuple(t.data_ptr() for pair in transformed for t in pair)
        layer = MoEEpLayer(
            bootstrap=BootstrapConfig(
                rank=rank, world_size=world, auto_bootstrap=False
            ),
            fleet_params=fleet,
            weights=None,
            backend=MegaConfig(
                megakernel=cfg,
                transformed_weights=transformed,
                quantize_input=quantize_input,
            ),
        )
        transformed = layer.get_transformed_weights()
        rows = 0 if eplb and family == "inference" and rank == 0 else NUM_TOKENS
        activations = x[rank, :rows].clone()
        xq, sf = quantize(activations, kind)
        t = MoEEpTensors(
            activations if quantize_input else xq,
            ids[rank, :rows].clone(),
            scores[rank, :rows].clone(),
            scales=None if quantize_input else sf,
        )
        physical_ids = t.topk_ids.clone() if eplb else t.topk_ids
        eplb_routing = None
        if eplb:
            physical = torch.arange(logical_experts, device="cuda", dtype=torch.int64)
            eplb_routing = EplbRouting(
                logical_to_physical_map=torch.stack((physical, physical), dim=1),
                logical_replica_count=torch.ones_like(physical),
                expert_load=torch.zeros(NUM_EXPERTS, dtype=torch.int32, device="cuda"),
                should_record=torch.tensor(False, device="cuda"),
                num_unpadded_tokens=torch.tensor(
                    rows, dtype=torch.int32, device="cuda"
                ),
            )
            for flag, value in (
                ("FLASHINFER_MEGA_FUSED_STAGE", "0"),
                ("FLASHINFER_SM107_MEGA_CHECK_ROUTES", "1"),
            ):
                with monkeypatch.context() as env:
                    env.setenv(flag, value)
                    with pytest.raises(
                        MoEEpConfigError, match="requires fixed SM107 fused"
                    ):
                        layer.forward(t, eplb_routing=eplb_routing)
        layer.warmup(t, eplb_routing=eplb_routing)
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
            output = layer.forward(t, eplb_routing=eplb_routing)

        def replay(pack):
            if eplb_routing is not None:
                eplb_routing.expert_load.zero_()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            reference = torch.empty_like(output)
            if rows:
                reference = canonical_reference(
                    xq, sf, physical_ids, t.topk_weights, pack, kind, early=False
                )
            _assert_collective_reference(output, reference, kind)
            if eplb_routing is not None:
                load = torch.zeros_like(eplb_routing.expert_load)
                if eplb_routing.should_record.item():
                    live = eplb_routing.num_unpadded_tokens.item()
                    load = torch.bincount(
                        physical_ids[:live].flatten(), minlength=NUM_EXPERTS
                    ).to(torch.int32)
                bad_load = (load != eplb_routing.expert_load).any().to(torch.int32)
                dist.all_reduce(bad_load, op=dist.ReduceOp.MAX)
                assert not bad_load.item()
                physical_output = layer.forward(replace(t, topk_ids=physical_ids))
                _assert_collective_reference(output, physical_output, kind)

        if eplb_routing is not None:
            eplb_routing.should_record.fill_(True)
        replay(original_pack)
        baseline = output.clone()
        physical_ids[::2].add_(logical_experts)
        for pack, replacement in (
            (replica_pack, replica_weights),
            (changed_pack, changed_weights),
        ):
            for dst_pair, src_pair in zip(transformed, replacement, strict=True):
                for dst, src in zip(dst_pair, src_pair, strict=True):
                    dst.view(torch.uint8).copy_(src.view(torch.uint8))
            assert tuple(v.data_ptr() for pair in transformed for v in pair) == pointers
            if eplb_routing is not None:
                # The multiplicative hash is odd, so even rows choose replica 0.
                eplb_routing.logical_to_physical_map[:, 0].copy_(
                    physical + logical_experts
                )
                eplb_routing.logical_replica_count.fill_(2)
                eplb_routing.num_unpadded_tokens.fill_(max(0, rows - 3))
                eplb_routing.should_record.fill_(pack is replica_pack)
            replay(pack)
            _assert_collective_reference(output[1::2], baseline[1::2], kind)
            if pack is replica_pack:
                _assert_collective_reference(output, baseline, kind)
    finally:
        if graph is not None:
            graph.reset()
        if layer is not None:
            layer.destroy()
        finalize_moe_ep_runtime(runtime)


_DIE_AWARE_KNOBS = {
    "mma_tiler_mnk": (256, 128, 256),
    "cluster_shape_mn": (4, 1),
    "fallback_cluster_shape_mn": None,
    "schedule_policy": ("decode", None),
    "work_id_mode": "atomic_counter",
    "fc2_use_bulk": True,
    "fc2_tma_stages": 2,
    "epi_flag_batches": (1, 4),
    "token_in_flag_batch": 1,
    "token_back_mode": "epi_warps",
    "reduce_topk_in_kernel": False,
}


def _die_aware_case(monkeypatch, experts_per_rank=2, hidden=1024):
    """A die-aware case: ``experts_per_rank`` local experts at any world size,
    and shapes whose die halves of the weight rows (2 * INTERMEDIATE / 2 and
    HIDDEN / 2) are whole cluster tiles: 512 rows at GenPhase's (4, 1) cluster,
    256 at (2, 1), which hidden 1536 needs. ``pack()`` gives the rank's
    weights, ``tensors()`` its inputs (both fresh copies)."""
    from types import SimpleNamespace

    _require_cuda()
    rank, world = _launcher_ranks()
    if world < 2:
        pytest.skip("requires torchrun with >= 2 ranks")
    bootstrap = BootstrapConfig(world_size=world, rank=rank)
    ensure_moe_ep_cuda_device(bootstrap)
    monkeypatch.setitem(globals(), "HIDDEN", hidden)
    monkeypatch.setitem(globals(), "INTERMEDIATE", 512)
    monkeypatch.setitem(globals(), "NUM_EXPERTS", experts_per_rank * world)
    w13, w2, x, topk_ids, topk_weights = _global_problem(world)
    local = slice(rank * experts_per_rank, (rank + 1) * experts_per_rank)
    x, topk_ids, topk_weights = x[rank], topk_ids[rank], topk_weights[rank]
    return SimpleNamespace(
        rank=rank,
        world=world,
        bootstrap=bootstrap,
        x=x,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        pack=lambda: MoEWeightPack(w13=w13[local].clone(), w2=w2[local].clone()),
        tensors=lambda: MoEEpTensors(
            hidden_states=x.clone(),
            topk_ids=topk_ids.clone(),
            topk_weights=topk_weights.clone(),
        ),
    )


def _die_aware_runtime(bootstrap, config):
    """The runtime, once every rank has an SM-to-die map: the ranks agree, so
    that they all run or all skip (a rank skipping alone would leave the others
    in the collective setup)."""
    import torch.distributed as dist

    from flashinfer.locality_domain import sm_die_map

    runtime = bootstrap_moe_ep_runtime(
        bootstrap, create_mega_kernel(config).runtime_requirements(bootstrap)
    )
    have = torch.tensor([int(sm_die_map() is not None)], device="cuda")
    dist.all_reduce(have, op=dist.ReduceOp.MIN)
    if not int(have.item()):
        finalize_moe_ep_runtime(runtime)
        pytest.skip("requires GPUs with two locality domains on every rank")
    return runtime


def _die_aware_config(mode, *, in_kernel_reduce=False, cluster=(4, 1)):
    return _megakernel_config(
        "nvfp4",
        kernel_variant="genphase",
        cluster_shape_mn=cluster,
        fc2_use_bulk=True,
        knobs=dict(
            _DIE_AWARE_KNOBS,
            cluster_shape_mn=cluster,
            reduce_topk_in_kernel=in_kernel_reduce,
        ),
        die_aware=mode,
        in_kernel_fc2_reduce=in_kernel_reduce,
    )


def _die_aware_layer(
    case, cfg, *, transformed=None, auto_bootstrap=False, preprocess=True
):
    """A layer of ``cfg`` with the case's weights (``preprocess_weights`` as
    given), or with ``transformed``."""
    return MoEEpLayer(
        bootstrap=BootstrapConfig(
            world_size=case.world, rank=case.rank, auto_bootstrap=auto_bootstrap
        ),
        fleet_params=FleetParams(
            num_experts=NUM_EXPERTS,
            max_tokens_per_rank=MAX_TOKENS,
            token_hidden_size=HIDDEN,
        ),
        weights=case.pack() if transformed is None else None,
        backend=MegaConfig(megakernel=cfg, preprocess_weights=preprocess)
        if transformed is None
        else MegaConfig(
            megakernel=cfg, preprocess_weights=False, transformed_weights=transformed
        ),
    )


def _assert_on_every_rank(ok, message) -> None:
    """``assert ok`` on all ranks together: a rank failing alone would leave
    the others waiting in its next collective step."""
    import torch.distributed as dist

    failed = torch.tensor([int(not ok)], device="cuda", dtype=torch.int32)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    assert ok, message
    assert not failed.item(), f"failed on another rank: {message}"


def _assert_raises_on_every_rank(exc_type, match, fn) -> None:
    """``pytest.raises(exc_type, match=match)`` around ``fn()`` on all ranks
    together: each rank records what ``fn`` raised (or that it returned), and
    the ranks agree on the result before any of them fails."""
    import re

    try:
        fn()
    except exc_type as exc:
        ok, message = re.search(match, str(exc)) is not None, f"raised {exc!r}"
    except Exception as exc:  # noqa: BLE001 - reported on every rank
        ok, message = False, f"raised {exc!r}, not {exc_type.__name__}"
    else:
        ok, message = False, "did not raise"
    _assert_on_every_rank(
        ok, f"expected {exc_type.__name__} matching {match!r}: {message}"
    )


def _ptrs(transformed) -> list:
    return [t.data_ptr() for pair in transformed for t in pair]


def _queued_mappings() -> list:
    from flashinfer import locality_domain

    return list(locality_domain._DEFERRED.get(torch.cuda.current_device(), ()))


@pytest.mark.arch_rubin
@pytest.mark.parametrize(
    "die_aware,experts_per_rank,hidden,cluster",
    [
        ("on", 2, 1024, (4, 1)),
        ("expert_half", 2, 1024, (4, 1)),
        ("on", 3, 1024, (4, 1)),
        ("on", 2, 1536, (2, 1)),
    ],
    ids=["on", "expert_half", "on-3-experts-per-rank", "on-cluster-2x1"],
)
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_sm107_nvfp4_genphase_die_aware_matches_die_blind(
    die_aware, experts_per_rank, hidden, cluster, monkeypatch
):
    """die_aware places the weights by die and splits GenPhase's decode work
    between the dies. It only reschedules: the outputs equal the die-blind
    decode schedule's bit for bit, eagerly over changing live counts and in
    CUDA graph replays of new inputs (each replay of either layer equals the
    die-blind layer's eager output for those inputs); "on" with an odd number
    of local experts too, and at cluster (2, 1) where the dies' halves of the hidden rows (768)
    are no whole number of (4, 1) cluster tiles. Destroying the layers returns
    the placed weights' memory."""
    import torch.distributed as dist

    case = _die_aware_case(monkeypatch, experts_per_rank, hidden)
    configs = [_die_aware_config(mode, cluster=cluster) for mode in ("off", die_aware)]
    runtime = _die_aware_runtime(case.bootstrap, configs[0])
    layers = []
    graph = None
    try:
        for cfg in configs:
            layers.append(_die_aware_layer(case, cfg))
        for iteration, live in enumerate(
            (NUM_TOKENS, 1, 0 if case.rank == 0 else NUM_TOKENS - 5)
        ):
            t = MoEEpTensors(
                hidden_states=case.x[:live] * (1 + 0.1 * iteration),
                topk_ids=(case.topk_ids[:live] + iteration) % NUM_EXPERTS,
                topk_weights=case.topk_weights[:live],
            )
            outs = [layer.forward(t)[:live].clone() for layer in layers]
            _assert_on_every_rank(torch.equal(outs[0], outs[1]), (die_aware, iteration))
        tensors = case.tensors()
        for layer in layers:
            layer.warmup(tensors)
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
            outputs = [layer.forward(tensors) for layer in layers]
        previous = layers[0].forward(tensors).clone()  # the capture's inputs
        for iteration in range(3):
            tensors.hidden_states.copy_(case.x * (1 + 0.2 * iteration))
            tensors.topk_ids.copy_((case.topk_ids + iteration) % NUM_EXPERTS)
            tensors.topk_ids[::3, 0] = -1
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            replayed = [out.clone() for out in outputs]
            # the die-blind layer eagerly, on the same inputs (masked routes
            # included); its output reuses the buffer its replay wrote
            eager = layers[0].forward(tensors).clone()
            _assert_on_every_rank(
                all(torch.equal(out, eager) for out in replayed)
                and not torch.equal(eager, previous),
                (die_aware, "graph", iteration),
            )
            previous = eager
        graph.reset()
        graph = None
        dist.barrier()
        for layer in layers:
            layer.destroy()
        # the layers held the only references to their placed weights
        _assert_on_every_rank(not _queued_mappings(), "placed memory left queued")
    finally:
        if graph is not None:
            graph.reset()
        for layer in layers:
            layer.destroy()
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.parametrize("die_aware", ["on", "expert_half"])
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_sm107_nvfp4_die_aware_reuses_placed_weights(die_aware, monkeypatch):
    """A layer given another die-aware layer's get_transformed_weights() (as an
    automatically selected execution plan is) uses those tensors as they are:
    the same addresses and outputs, and an in-place update reaches both. A
    layer that copied standard-layout weights into the placement does not keep
    the caller's tensors alive. An alias that outlives the layers keeps its
    memory until it is dropped and the release queue drained."""
    import gc
    import weakref

    import torch.distributed as dist

    from flashinfer.locality_domain import release_deferred

    case = _die_aware_case(monkeypatch)
    cfg = _die_aware_config(die_aware)
    runtime = _die_aware_runtime(case.bootstrap, cfg)
    layers = []
    try:
        layers.append(_die_aware_layer(case, cfg))
        shared = layers[0].get_transformed_weights()
        layers.append(_die_aware_layer(case, cfg, transformed=shared))
        _assert_on_every_rank(
            _ptrs(layers[1].get_transformed_weights()) == _ptrs(shared),
            "placed weights were copied",
        )
        t = case.tensors()
        before = [layer.forward(t).clone() for layer in layers]
        _assert_on_every_rank(
            torch.equal(before[0], before[1]) and bool(torch.count_nonzero(before[0])),
            "the layers sharing weights differ",
        )
        shared[0][1].view(torch.uint8).zero_()  # every FC1 block scale, in place
        after = [layer.forward(t).clone() for layer in layers]
        _assert_on_every_rank(
            torch.equal(after[0], after[1]) and not torch.equal(after[0], before[0]),
            "an in-place update did not reach both layers",
        )

        # standard-layout weights given to a die-aware layer are copied, and
        # the layer does not keep the caller's tensors
        blind = _die_aware_layer(case, _die_aware_config("off"))
        source = blind.get_transformed_weights()
        expected = blind.forward(t).clone()
        blind.destroy()
        del blind
        layers.append(_die_aware_layer(case, cfg, transformed=source))
        _assert_on_every_rank(
            not set(_ptrs(layers[2].get_transformed_weights())) & set(_ptrs(source)),
            "standard-layout weights were not copied",
        )
        refs = [weakref.ref(tensor) for pair in source for tensor in pair]
        del source
        gc.collect()
        _assert_on_every_rank(
            all(ref() is None for ref in refs), "the caller's tensors were kept"
        )
        _assert_on_every_rank(
            torch.equal(layers[2].forward(t), expected),
            "the copied weights compute another output",
        )

        dist.barrier()
        for layer in layers:
            layer.destroy()
        gc.collect()
        # `shared` still holds the first layer's placed weights: still mapped
        _assert_on_every_rank(not _queued_mappings(), "an alias's memory was queued")
        del shared
        gc.collect()
        _assert_on_every_rank(len(_queued_mappings()) == 4, "dropped alias not queued")
        release_deferred(torch.cuda.current_device())
        _assert_on_every_rank(not _queued_mappings(), "the queue was not drained")
    finally:
        for layer in layers:
            layer.destroy()
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_sm107_nvfp4_die_aware_mixed_weight_inputs(monkeypatch):
    """The ranks may give a die-aware layer different weight inputs (here rank
    0 another layer's get_transformed_weights(), the others their weight
    packs): the construction issues the same collective steps on either input,
    and the layer computes what the layer built from the packs alone does."""
    import gc

    import torch.distributed as dist

    from flashinfer.locality_domain import release_deferred

    case = _die_aware_case(monkeypatch)
    cfg = _die_aware_config("on")
    runtime = _die_aware_runtime(case.bootstrap, cfg)
    layers = []
    shared = None
    try:
        layers.append(_die_aware_layer(case, cfg))
        shared = layers[0].get_transformed_weights()
        layers.append(
            _die_aware_layer(case, cfg, transformed=shared if case.rank == 0 else None)
        )
        t = case.tensors()
        expected = layers[0].forward(t).clone()
        _assert_on_every_rank(
            torch.equal(layers[1].forward(t), expected),
            "the layer of mixed weight inputs computes another output",
        )
    finally:
        dist.barrier()
        for layer in layers:
            layer.destroy()
        shared = None
        gc.collect()
        release_deferred(torch.cuda.current_device())
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_sm107_nvfp4_die_aware_missing_weights_stop_every_rank(monkeypatch):
    """Rank 0 gives its weight pack with preprocess_weights=False and no
    kernel-ready weights, the others another layer's
    get_transformed_weights(): rank 0 has no weights it can use, which its
    first weight agreement reports, so every rank raises there rather than the
    others waiting for rank 0 in the preparation of their weights."""
    import gc

    import torch.distributed as dist

    from flashinfer.locality_domain import release_deferred

    case = _die_aware_case(monkeypatch)
    cfg = _die_aware_config("on")
    runtime = _die_aware_runtime(case.bootstrap, cfg)
    layers = []
    shared = None
    try:
        layers.append(_die_aware_layer(case, cfg))
        shared = layers[0].get_transformed_weights()
        _assert_raises_on_every_rank(
            RuntimeError,
            "die_aware weight preparation failed on EP ranks.*"
            "preprocess_weights=False requires MegaConfig.transformed_weights",
            lambda: _die_aware_layer(
                case,
                cfg,
                transformed=None if case.rank == 0 else shared,
                preprocess=False,
            ),
        )
    finally:
        dist.barrier()
        for layer in layers:
            layer.destroy()
        shared = None
        gc.collect()
        release_deferred(torch.cuda.current_device())
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_sm107_nvfp4_die_aware_pooled_workspace_releases_a_destroyed_layer(
    monkeypatch,
):
    """Layers of one configuration share a pooled workspace, whose launch
    bindings reference the last launch's weights. Destroying the layer that
    launched last, while another still uses the workspace, returns that
    layer's placed memory; the other layer then binds its own weights."""
    import gc
    import weakref

    import torch.distributed as dist

    case = _die_aware_case(monkeypatch)
    cfg = _die_aware_config("on")
    runtime = _die_aware_runtime(case.bootstrap, cfg)
    layers = []
    try:
        for _ in range(2):
            layers.append(_die_aware_layer(case, cfg))
        kept, retired = layers
        t = case.tensors()
        expected = kept.forward(t).clone()
        retired.forward(t)
        torch.cuda.synchronize()
        _assert_on_every_rank(
            kept._workspace is not None and kept._workspace is retired._workspace,
            "the layers do not share a workspace",
        )
        refs = [
            weakref.ref(tensor)
            for pair in retired.get_transformed_weights()
            for tensor in pair
        ]
        dist.barrier()
        retired.destroy()
        gc.collect()
        _assert_on_every_rank(
            all(ref() is None for ref in refs) and not _queued_mappings(),
            "the destroyed layer's placed memory is still held",
        )
        _assert_on_every_rank(
            torch.equal(kept.forward(t), expected), "the remaining layer changed"
        )
        # both layers hold equal weights: the bindings tell them apart
        _assert_on_every_rank(
            _ptrs(kept._workspace._launch_weights)
            == _ptrs(kept.get_transformed_weights()),
            "the workspace does not bind the remaining layer's weights",
        )
    finally:
        for layer in layers:
            layer.destroy()
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_sm107_nvfp4_die_aware_copies_the_other_forms_placement(monkeypatch):
    """Weights an "expert_half" layer placed keep the standard layout: an "on"
    layer given them copies them into its die-major placement (placed by die,
    but not in its layout), and the two layers' outputs are bit-identical."""
    case = _die_aware_case(monkeypatch)
    runtime = _die_aware_runtime(case.bootstrap, _die_aware_config("on"))
    layers = []
    try:
        layers.append(_die_aware_layer(case, _die_aware_config("expert_half")))
        source = layers[0].get_transformed_weights()
        layers.append(
            _die_aware_layer(case, _die_aware_config("on"), transformed=source)
        )
        _assert_on_every_rank(
            not set(_ptrs(layers[1].get_transformed_weights())) & set(_ptrs(source)),
            "the other form's placement was used as it is",
        )
        del source
        t = case.tensors()
        outs = [layer.forward(t).clone() for layer in layers]
        _assert_on_every_rank(torch.equal(outs[0], outs[1]), "the forms differ")
    finally:
        for layer in layers:
            layer.destroy()
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_sm107_nvfp4_die_aware_failed_construction_releases_its_resources(
    monkeypatch,
):
    """A die placement that fails on one rank only (rank 0 finds no
    locality-domain memory for its third tensor) fails the construction on
    every rank: the ranks agree on the preparation before any continues alone.
    Each rank returns its runtime reference, and the tensors placed (rank 0's
    first two, the other ranks' four) are released at once."""
    from flashinfer import locality_domain
    from flashinfer.moe_ep.core.runtime import bootstrap as runtime_state

    case = _die_aware_case(monkeypatch)
    cfg = _die_aware_config("on")
    runtime = _die_aware_runtime(case.bootstrap, cfg)
    split_empty, calls = locality_domain.split_empty, []

    def third_fails_on_rank_0(first, second, device=None):
        calls.append(device)
        if case.rank == 0 and len(calls) == 3:
            return None
        return split_empty(first, second, device)

    try:
        references = runtime_state._STATE.ref_count
        monkeypatch.setattr(locality_domain, "split_empty", third_fails_on_rank_0)
        _assert_raises_on_every_rank(
            RuntimeError,
            "die_aware weight preparation failed on EP ranks.*"
            "memory in two locality domains",
            lambda: _die_aware_layer(case, cfg, auto_bootstrap=True),
        )
        _assert_on_every_rank(
            len(calls) == (3 if case.rank == 0 else 4)
            and runtime_state._STATE.ref_count == references
            and not _queued_mappings(),
            (len(calls), runtime_state._STATE.ref_count, references),
        )
    finally:
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_sm107_nvfp4_die_aware_rejected_pack_stops_every_rank(monkeypatch):
    """A weight pack rejected on one rank only (rank 0's has an expert too few)
    fails the construction on every rank: the pack's validation joins the
    die-aware weight preparation's agreement, so the other ranks do not wait
    for rank 0 there. Nothing is placed, and each rank returns its runtime
    reference."""
    from flashinfer import locality_domain
    from flashinfer.moe_ep.core.runtime import bootstrap as runtime_state

    case = _die_aware_case(monkeypatch)
    cfg = _die_aware_config("on")
    runtime = _die_aware_runtime(case.bootstrap, cfg)
    if case.rank == 0:
        full = case.pack

        def short_pack():
            pack = full()
            return MoEWeightPack(w13=pack.w13[1:], w2=pack.w2[1:])

        case.pack = short_pack
    split_empty, placements = locality_domain.split_empty, []

    def counted(first, second, device=None):
        placements.append(device)
        return split_empty(first, second, device)

    try:
        references = runtime_state._STATE.ref_count
        monkeypatch.setattr(locality_domain, "split_empty", counted)
        _assert_raises_on_every_rank(
            RuntimeError,
            r"die_aware weight preparation failed on EP ranks.*w13\.shape\[0\] \(1\)",
            lambda: _die_aware_layer(case, cfg, auto_bootstrap=True),
        )
        _assert_on_every_rank(
            not placements
            and runtime_state._STATE.ref_count == references
            and not _queued_mappings(),
            (len(placements), runtime_state._STATE.ref_count, references),
        )
    finally:
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_sm107_nvfp4_die_aware_rejected_scalars_stop_every_rank(monkeypatch):
    """The config's NVFP4 scalars are tensors of each rank's experts, so they
    can be rejected on one rank only (rank 0's fc1_alpha has an expert too
    many): their validation joins the die-aware weight preparation's
    agreement, so the construction fails on every rank, and what the other
    ranks placed is released."""
    case = _die_aware_case(monkeypatch)
    experts = NUM_EXPERTS // case.world
    fc1_alpha = torch.ones(experts + (case.rank == 0), device="cuda")
    cfg = replace(_die_aware_config("on"), fc1_alpha=fc1_alpha)
    runtime = _die_aware_runtime(case.bootstrap, cfg)
    try:
        _assert_raises_on_every_rank(
            RuntimeError,
            "die_aware weight preparation failed on EP ranks.*fc1_alpha must be "
            f"a float32 vector of {experts} local experts",
            lambda: _die_aware_layer(case, cfg),
        )
        _assert_on_every_rank(not _queued_mappings(), "placed memory left queued")
    finally:
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
@pytest.mark.parametrize(
    "error,raised,match",
    [
        (ValueError, ValueError, "No eligible EP candidate"),
        (torch.OutOfMemoryError, RuntimeError, "EP candidate preparation failed"),
    ],
)
def test_sm107_nvfp4_die_aware_auto_layer_rank_local_failure(
    monkeypatch, error, raised, match
):
    """An automatic layer's die-aware Mega candidate whose weight conversion
    fails on rank 0 only: the ranks agree on that rank-local step before any of
    them enters the Mega layer's constructor, whose weight preparation is
    collective, so all of them raise together, rejecting the candidate where the
    failure is one a candidate is skipped for (a ValueError) and stopping the
    construction where it is not."""
    from flashinfer.moe_ep import AutoConfig
    from flashinfer.moe_ep.backends.mega.kernel.sm107.nvfp4_nvfp4_bf16_cutedsl import (
        backend,
    )

    case = _die_aware_case(monkeypatch)
    cfg = _die_aware_config("on")
    runtime = _die_aware_runtime(case.bootstrap, cfg)
    if case.rank == 0:

        def failing(self, weights):
            raise error("injected weight conversion failure")

        monkeypatch.setattr(
            backend.Sm107Nvfp4BlockScaledMegaKernelBackend, "ep_weight_pack", failing
        )
    try:
        _assert_raises_on_every_rank(
            raised,
            f"{match}.*injected weight conversion failure",
            lambda: MoEEpLayer(
                bootstrap=replace(case.bootstrap, auto_bootstrap=False),
                fleet_params=FleetParams(
                    num_experts=NUM_EXPERTS,
                    max_tokens_per_rank=MAX_TOKENS,
                    token_hidden_size=HIDDEN,
                ),
                weights=case.pack(),
                backend=AutoConfig((MegaConfig(megakernel=cfg),)),
            ),
        )
    finally:
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_sm107_nvfp4_die_aware_workspace_tuning(monkeypatch, tmp_path):
    """Workspace tuning of a die-aware layer searches GenPhase's die-aware
    knobs, for kernel_variant "auto" too (the layer runs GenPhase only), and
    the winner serves; "inference" finds no variant, on every rank. At hidden
    1536 the dies' halves of the hidden rows fit only cluster (2, 1)'s tiles:
    the layer's (4, 1) and the automatic knobs give way to it, and the
    candidates include it."""
    from flashinfer import autotune_v2
    from flashinfer.moe_ep.core.validation.common import MoEEpConfigError

    case = _die_aware_case(monkeypatch, hidden=1536)
    cfg = _die_aware_config("on")
    runtime = _die_aware_runtime(case.bootstrap, cfg)
    layer = None
    try:
        layer = _die_aware_layer(case, cfg)
        t = case.tensors()
        cache_root = str(tmp_path / "cache")
        with autotune_v2(mode="tune", cache_root=cache_root):
            winner = layer.tune_workspace(t, MAX_TOKENS, kernel_variant="genphase")
        _assert_on_every_rank(
            winner is not None
            and winner.kernel_variant == "genphase"
            and winner.die_aware == "on"
            and winner.knobs["schedule_policy"][0] == "decode"
            and tuple(winner.knobs["cluster_shape_mn"]) == (2, 1),
            winner,
        )
        with autotune_v2(mode="replay", cache_root=cache_root):
            auto = layer.tune_workspace(t, MAX_TOKENS)
            _assert_raises_on_every_rank(
                MoEEpConfigError,
                "no Rubin MegaMoE variant",
                lambda: layer.tune_workspace(t, MAX_TOKENS, kernel_variant="inference"),
            )
        _assert_on_every_rank(auto == winner, (auto, winner))
        workspace = layer.create_workspace(
            MAX_TOKENS, kernel_variant=winner.kernel_variant, knobs=winner.knobs
        )
        out = layer.forward(t, workspace=workspace)
        _assert_on_every_rank(
            bool(torch.isfinite(out).all()) and bool(torch.count_nonzero(out)),
            "the tuned workspace's output",
        )
    finally:
        if layer is not None:
            layer.destroy()
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_sm107_nvfp4_die_aware_rank_failure_stops_every_rank(monkeypatch):
    """A rank that cannot tell its SMs' dies fails the collective preparation
    on every rank, so that none of them launches the cross-rank kernel alone."""
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import die_id
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.block_scaled import (
        Sm107BlockScaledSymmBuffer,
    )

    case = _die_aware_case(monkeypatch)
    cfg = _die_aware_config("on")
    runtime = _die_aware_runtime(case.bootstrap, cfg)
    launches = []
    launch = Sm107BlockScaledSymmBuffer.launch

    def counted(self, *args, **kwargs):
        launches.append(1)
        return launch(self, *args, **kwargs)

    monkeypatch.setattr(Sm107BlockScaledSymmBuffer, "launch", counted)
    if case.rank == 0:
        monkeypatch.setattr(
            die_id, "ensure_locality_domain_id", lambda device=None: False
        )
    layer = None

    def build_and_run():
        nonlocal layer
        layer = _die_aware_layer(case, cfg)
        layer.forward(case.tensors())

    try:
        _assert_raises_on_every_rank(
            RuntimeError, "die_aware needs the die of each SM", build_and_run
        )
        _assert_on_every_rank(not launches, "a rank launched")
    finally:
        if layer is not None:
            layer.destroy()
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.parametrize("reported", [100, None], ids=["too-few-sms", "unknown"])
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_sm107_nvfp4_die_aware_launch_stream_check_is_collective(reported, monkeypatch):
    """With in-kernel top-k reduction every rank waits for its peers inside the
    kernel, so a launching stream that one rank must refuse (here rank 0's new
    stream reaches too few SMs, or its SM count cannot be reported) is refused
    by every rank, and none launches."""
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import die_id
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.block_scaled import (
        Sm107BlockScaledSymmBuffer,
    )

    case = _die_aware_case(monkeypatch)
    cfg = _die_aware_config("on", in_kernel_reduce=True)
    runtime = _die_aware_runtime(case.bootstrap, cfg)
    layer = None
    try:
        layer = _die_aware_layer(case, cfg)
        t = case.tensors()
        layer.forward(t)  # the current stream: agreed, launched
        torch.cuda.synchronize()
        launches = []
        launch = Sm107BlockScaledSymmBuffer.launch

        def counted(self, *args, **kwargs):
            launches.append(1)
            return launch(self, *args, **kwargs)

        monkeypatch.setattr(Sm107BlockScaledSymmBuffer, "launch", counted)
        workspace = layer._workspace
        compiled, kernel_calls = workspace._compiled, []

        def counted_kernel(**kwargs):
            kernel_calls.append(1)
            return compiled(**kwargs)

        workspace._compiled = counted_kernel
        if case.rank == 0:
            monkeypatch.setattr(die_id, "usable_sm_count", lambda stream: reported)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            _assert_raises_on_every_rank(
                RuntimeError,
                "die_aware launch preparation .* failed on EP ranks",
                lambda: layer.forward(t),
            )
        torch.cuda.synchronize()
        # launch() entered once on every rank and refused before the kernel; a
        # rank that had launched would have stalled in the cross-rank wait
        # instead of reaching this line
        _assert_on_every_rank(launches == [1], launches)
        _assert_on_every_rank(not kernel_calls, "a rank called the kernel")
    finally:
        if layer is not None:
            layer.destroy()
        finalize_moe_ep_runtime(runtime)


@pytest.mark.arch_rubin
@pytest.mark.gpu_resources(count=4, launcher="torchrun", ranks=4, architecture=107)
def test_sm107_nvfp4_die_aware_first_compile_failure_stops_every_rank(monkeypatch):
    """die_aware "on" agrees on a workspace's first launch, its compile
    included: a compile that fails on one rank fails every rank before any of
    them launches (the others would wait for it in the cross-rank kernel), and
    the next launch, once the compile succeeds, runs on every rank."""
    import cutlass.cute as cute

    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.block_scaled import (
        Sm107BlockScaledSymmBuffer,
    )

    case = _die_aware_case(monkeypatch)
    cfg = _die_aware_config("on")
    runtime = _die_aware_runtime(case.bootstrap, cfg)
    layer = None
    try:
        layer = _die_aware_layer(case, cfg)
        t = case.tensors()
        kernel_calls = []
        prepare = Sm107BlockScaledSymmBuffer.prepare

        def counted_prepare(self, *args, **kwargs):
            prepare(self, *args, **kwargs)
            compiled = self._compiled
            if compiled is not None and not hasattr(compiled, "counted"):

                def counted(**kw):
                    kernel_calls.append(1)
                    return compiled(**kw)

                counted.counted = True
                self._compiled = counted

        monkeypatch.setattr(Sm107BlockScaledSymmBuffer, "prepare", counted_prepare)
        with monkeypatch.context() as patch:
            if case.rank == 0:

                def failing(*args, **kwargs):
                    raise RuntimeError("compile failed on this rank")

                patch.setattr(cute, "compile", failing)
            _assert_raises_on_every_rank(
                RuntimeError,
                "die_aware launch preparation .* failed on EP ranks",
                lambda: layer.forward(t),
            )
        torch.cuda.synchronize()
        _assert_on_every_rank(not kernel_calls, "a rank called the kernel")
        out = layer.forward(t)
        torch.cuda.synchronize()
        _assert_on_every_rank(
            kernel_calls == [1] and bool(torch.count_nonzero(out)),
            "the retried launch did not run",
        )
    finally:
        if layer is not None:
            layer.destroy()
        finalize_moe_ep_runtime(runtime)
