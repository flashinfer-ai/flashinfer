# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Collective v2 selection and captured storage for retained Blackwell kernels."""

import dataclasses
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from flashinfer import autotune_v2, moe_ep
from flashinfer.autotune_cache import autotune_v2_reload
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
    autotune as native,
)
from tests.moe_ep.sm107_test_utils import (
    assert_prepared_eager_execution,
    canonical_reference,
    quantize,
    scale_to_f32,
    weight_pack,
)
from tests.moe_ep.test_sm100_auto_multirank import blackwell_bootstrap  # noqa: F401


def _problem(bootstrap, kind):
    hidden, intermediate, experts, tokens = 512, 256, 8, 128
    generator = torch.Generator(device="cuda").manual_seed(1729)
    w13 = (
        torch.randn(
            experts, 2 * intermediate, hidden, device="cuda", generator=generator
        )
        / hidden**0.5
    ).bfloat16()
    w2 = (
        torch.randn(experts, hidden, intermediate, device="cuda", generator=generator)
        / intermediate**0.5
    ).bfloat16()
    pack = None
    if kind != "bf16":
        pack, _, _ = weight_pack(
            w13,
            w2,
            "nvfp4" if kind in ("nvfp4", "bf16_nvfp4") else kind.removeprefix("bf16_"),
        )
    local = experts // bootstrap.world_size
    start, end = bootstrap.rank * local, (bootstrap.rank + 1) * local
    weights = (
        dataclasses.replace(
            pack,
            w13=pack.w13[start:end].clone(),
            w2=pack.w2[start:end].clone(),
            w13_scale=pack.w13_scale[start:end].clone(),
            w2_scale=pack.w2_scale[start:end].clone(),
        )
        if kind == "bf16_nvfp4"
        else moe_ep.MoEWeightPack(w13[start:end].clone(), w2[start:end].clone())
    )
    config_type = {
        "nvfp4": moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        "bf16": moe_ep.Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig,
        "bf16_mxfp8_e4m3": moe_ep.Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
        "bf16_mxfp8_e5m2": moe_ep.Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
        "bf16_nvfp4": moe_ep.Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
    }[kind]
    extra = {}
    if kind == "nvfp4":
        extra["kernel_name"] = "sm100_nvfp4_nvfp4_bf16_cutedsl_legacy"
    if kind.startswith("bf16_mxfp8"):
        extra["kind"] = kind
    if not kind.startswith("bf16_mxfp8"):
        extra["apply_routing_weights_before_fc2"] = True
    cfg = config_type(
        intermediate_size=intermediate,
        top_k=3,
        knobs="auto",
        finalize_mode=moe_ep.FinalizeMode.DEFAULT,
        **extra,
    )
    generator = torch.Generator(device="cuda").manual_seed(2718 + bootstrap.rank)
    tensors = moe_ep.MoEEpTensors(
        torch.randn(tokens, hidden, device="cuda", generator=generator).bfloat16(),
        torch.rand(tokens, experts, device="cuda", generator=generator)
        .topk(3, dim=-1)
        .indices.int(),
        torch.full((tokens, 3), 1 / 3, dtype=torch.float32, device="cuda"),
    )
    return (
        moe_ep.FleetParams(experts, tokens, hidden),
        weights,
        moe_ep.MegaConfig(cfg),
        tensors,
        (w13, w2, pack),
    )


def _reference(tensors, kind, weights):
    w13, w2, pack = weights
    if kind == "nvfp4":
        return canonical_reference(
            *quantize(tensors.hidden_states, "nvfp4"),
            tensors.topk_ids,
            tensors.topk_weights,
            pack,
            "nvfp4",
        )
    if kind.startswith("bf16_mxfp8"):
        w13 = (
            pack.w13.float()
            * scale_to_f32(pack.w13_scale).repeat_interleave(32, dim=-1)
        ).bfloat16()
        w2 = (
            pack.w2.float() * scale_to_f32(pack.w2_scale).repeat_interleave(32, dim=-1)
        ).bfloat16()
    if kind == "bf16_nvfp4":
        from tests.moe_ep.test_helpers.w4a16_reference import w4a16_reference

        local = pack.w13.shape[0] // dist.get_world_size()
        start, end = dist.get_rank() * local, (dist.get_rank() + 1) * local
        local_pack = dataclasses.replace(
            pack,
            w13=pack.w13[start:end],
            w2=pack.w2[start:end],
            w13_scale=pack.w13_scale[start:end],
            w2_scale=pack.w2_scale[start:end],
        )
        return w4a16_reference(
            dict(
                hidden_states=tensors.hidden_states,
                topk_ids=tensors.topk_ids,
                topk_weights=tensors.topk_weights,
                gate_up_clamp=None,
            ),
            local_pack,
            apply_routing_weights_before_fc2=True,
        )
    x = tensors.hidden_states.float()
    result = torch.zeros_like(x)
    for expert in range(w13.shape[0]):
        rows, slots = (tensors.topk_ids == expert).nonzero(as_tuple=True)
        gate, up = (x[rows] @ w13[expert].float().T).chunk(2, dim=-1)
        activation = (
            gate * torch.sigmoid(gate) * up * tensors.topk_weights[rows, slots, None]
        ).bfloat16()
        term = (activation.float() @ w2[expert].float().T).bfloat16().float()
        result.index_add_(0, rows, term)
    return result.bfloat16()


def _check(actual, expected, *, exact=False):
    error = float(
        (actual.float() - expected.float()).norm()
        / expected.float().norm().clamp_min(1e-6)
    )
    result = (bool(torch.isfinite(actual).all()), error)
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, result)
    assert all(finite and value < 0.03 for finite, value in reports), reports
    if exact:
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.arch_blackwell
@pytest.mark.gpu_2
@pytest.mark.parametrize(
    "kind", ["bf16_nvfp4", "nvfp4", "bf16", "bf16_mxfp8_e4m3", "bf16_mxfp8_e5m2"]
)
def test_retained_v2_and_captured_workspaces(
    blackwell_bootstrap,  # noqa: F811
    monkeypatch,
    tmp_path,
    kind,
):
    bootstrap = blackwell_bootstrap
    if bootstrap.world_size < 2:
        pytest.skip("requires torchrun with at least two ranks")
    fleet, weights, backend, tensors, reference_weights = _problem(bootstrap, kind)
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "knobs.json"))
    options = dict(cache_root=str(tmp_path / "managed"))
    sweep = Mock(wraps=native.autotune_knobs)
    monkeypatch.setattr(native, "autotune_knobs", sweep)
    layer = moe_ep.MoEEpLayer(bootstrap, fleet, weights, backend=backend)
    graphs, other_layers = [], []
    try:
        expected = _reference(tensors, kind, reference_weights)
        with autotune_v2(mode="replay", persistent_cache=False):
            layer.warmup(tensors)
            old_workspace = layer._workspace
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                before = layer(tensors)
            graphs.append(graph)
        sweep.assert_not_called()
        with autotune_v2(**options):
            layer.warmup(tensors)
            selected = layer.get_tuned_knobs()
            _check(layer(tensors), expected, exact=kind == "bf16_nvfp4")
        assert sweep.call_count == 1
        assert old_workspace in layer._retired_tuning_workspaces
        graph.replay()
        torch.cuda.synchronize()
        _check(before, expected, exact=kind == "bf16_nvfp4")
        # Bare serving takes the prepared path without selector collectives.
        assert_prepared_eager_execution(layer, tensors, "nvfp4", monkeypatch)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            after = layer(tensors)
        graphs.append(graph)
        tensors.hidden_states.mul_(0.75)
        tensors.topk_ids.copy_((tensors.topk_ids + 1) % fleet.num_experts)
        expected = _reference(tensors, kind, reference_weights)
        for graph in graphs:
            graph.replay()
        torch.cuda.synchronize()
        _check(before, expected, exact=kind == "bf16_nvfp4")
        _check(after, expected, exact=kind == "bf16_nvfp4")
        # Reload the managed record and install it into independent storage.
        with autotune_v2(mode="replay", **options):
            autotune_v2_reload()
            fixed_weights = dataclasses.replace(
                backend,
                preprocess_weights=False,
                transformed_weights=layer.get_transformed_weights(),
            )
            replay = moe_ep.MoEEpLayer(bootstrap, fleet, weights, backend=fixed_weights)
            other_layers.append(replay)
            replay.warmup(tensors)
            assert replay.get_tuned_knobs() == selected
            _check(replay(tensors), expected, exact=kind == "bf16_nvfp4")
            workspace = replay.create_workspace(2 * fleet.max_tokens_per_rank)
            _check(
                replay(tensors, workspace=workspace),
                expected,
                exact=kind == "bf16_nvfp4",
            )
            assert replay.get_tuned_knobs(workspace=workspace) == selected
        assert sweep.call_count == 1
    finally:
        for graph in graphs:
            graph.reset()
        torch.cuda.synchronize()
        for other in reversed(other_layers):
            other.destroy()
        layer.destroy()
