# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Collective v2 selection and captured storage for retained Blackwell kernels."""

import dataclasses
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from flashinfer import autotune_v2, moe_ep
from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2_reload
from flashinfer.moe_ep.core.validation.common import (
    is_bf16_mxfp8_cutedsl_supported,
)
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


def _problem(
    bootstrap,
    kind,
    *,
    hidden=512,
    tokens=128,
    topk=3,
    finalize_mode=moe_ep.FinalizeMode.DEFAULT,
):
    if kind.startswith("bf16_mxfp8") and not is_bf16_mxfp8_cutedsl_supported():
        pytest.skip("BF16/MXFP8 MegaMoE requires CUDA 13+")
    intermediate, experts = 256, 8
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
        top_k=topk,
        knobs="auto",
        finalize_mode=finalize_mode,
        **extra,
    )
    generator = torch.Generator(device="cuda").manual_seed(2718 + bootstrap.rank)
    tensors = moe_ep.MoEEpTensors(
        torch.randn(tokens, hidden, device="cuda", generator=generator).bfloat16(),
        torch.rand(tokens, experts, device="cuda", generator=generator)
        .topk(topk, dim=-1)
        .indices.int(),
        torch.full((tokens, topk), 1 / topk, dtype=torch.float32, device="cuda"),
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

        world = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        local = pack.w13.shape[0] // world
        start, end = rank * local, (rank + 1) * local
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
    reports = [result]
    if dist.is_initialized():
        reports = [None] * dist.get_world_size()
        dist.all_gather_object(reports, result)
    assert all(finite and value < 0.03 for finite, value in reports), reports
    if exact:
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.arch_blackwell
@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2)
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
        smaller = dataclasses.replace(
            tensors,
            hidden_states=tensors.hidden_states[:64],
            topk_ids=tensors.topk_ids[:64],
            topk_weights=tensors.topk_weights[:64],
        )
        with autotune_v2(**options):
            layer.warmup(smaller)
            assert sweep.call_count == 2
            _check(layer(smaller), expected[:64], exact=kind == "bf16_nvfp4")
            assert sweep.call_count == 2
            if kind != "bf16_nvfp4":
                _check(layer(smaller, return_workspace_view=True), expected[:64])
                assert sweep.call_count == 3
        for graph in graphs:
            graph.replay()
        torch.cuda.synchronize()
        _check(before, expected, exact=kind == "bf16_nvfp4")
        _check(after, expected, exact=kind == "bf16_nvfp4")
        searches = sweep.call_count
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
        assert sweep.call_count == searches
        if kind == "nvfp4":
            from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.autotune import (
                PreparationFailed,
            )

            stage = layer._kernel.stage_inputs

            def stage_or_fail(*args, **kwargs):
                if bootstrap.rank == 1:
                    raise ValueError("injected staging failure")
                return stage(*args, **kwargs)

            with monkeypatch.context() as patch:
                select = Mock()
                patch.setattr(layer._kernel, "stage_inputs", stage_or_fail)
                patch.setattr(layer._kernel, "_select_retained_knobs", select)
                with pytest.raises(PreparationFailed, match="injected staging failure"):
                    layer._kernel.ep_force_tune(
                        layer._workspace,
                        tensors,
                        layer.get_transformed_weights(),
                        torch.empty_like(expected),
                    )
                select.assert_not_called()
    finally:
        for graph in graphs:
            graph.reset()
        torch.cuda.synchronize()
        for other in reversed(other_layers):
            other.destroy()
        layer.destroy()


@pytest.mark.arch_blackwell
@pytest.mark.parametrize(
    "kind", ["bf16_nvfp4", "nvfp4", "bf16", "bf16_mxfp8_e4m3", "bf16_mxfp8_e5m2"]
)
def test_retained_ep1_without_a_process_group(
    blackwell_bootstrap,  # noqa: F811
    monkeypatch,
    kind,
):
    if blackwell_bootstrap.world_size != 1:
        pytest.skip("requires one process")
    assert not dist.is_initialized()
    fleet, weights, backend, tensors, reference_weights = _problem(
        blackwell_bootstrap, kind
    )
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    layer = moe_ep.MoEEpLayer(blackwell_bootstrap, fleet, weights, backend=backend)
    try:
        expected = _reference(tensors, kind, reference_weights)
        with autotune_v2(persistent_cache=False):
            layer.warmup(tensors)
            _check(layer(tensors), expected, exact=kind == "bf16_nvfp4")
        assert layer.get_tuned_knobs()
        assert not dist.is_initialized()
    finally:
        layer.destroy()


@pytest.mark.arch_blackwell
@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2)
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.filterwarnings("error:The CUDA Graph is empty:UserWarning")
def test_retained_nvfp4_cake_tuning_matches_both_output_modes(
    blackwell_bootstrap,  # noqa: F811
    monkeypatch,
    tmp_path,
    graph,
):
    if blackwell_bootstrap.world_size < 2:
        pytest.skip("requires at least two ranks")
    fleet, weights, backend, tensors, reference_weights = _problem(
        blackwell_bootstrap,
        "nvfp4",
        hidden=4096,
        tokens=256,
        topk=6,
        finalize_mode=moe_ep.FinalizeMode.CAKE,
    )
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "knobs.json"))
    sweep = Mock(wraps=native.autotune_knobs)
    monkeypatch.setattr(native, "autotune_knobs", sweep)
    layer = moe_ep.MoEEpLayer(blackwell_bootstrap, fleet, weights, backend=backend)
    try:
        expected = _reference(tensors, "nvfp4", reference_weights)
        prepare = Mock(wraps=layer._kernel._prepare_finalized_tuning_launch)
        monkeypatch.setattr(layer._kernel, "_prepare_finalized_tuning_launch", prepare)
        policy = MeasurementPolicy(execution_mode="cuda_graph") if graph else None
        with autotune_v2(
            cache_root=str(tmp_path / "managed"), measurement_policy=policy
        ):
            for view in (False, True, True):
                _check(layer(tensors, return_workspace_view=view), expected)
        assert sweep.call_count == 2
        assert prepare.call_count >= 2 * len(native.nvfp4_candidates())
        assert layer._workspace._frontend.config.use_custom_finalize
        if graph:
            with autotune_v2(persistent_cache=False, measurement_policy=policy):
                native.autotune_nvfp4_mega_moe(
                    None,
                    *layer.get_transformed_weights(),
                    layer._workspace,
                    num_tokens=tensors.num_tokens,
                    candidates=[layer.get_tuned_knobs()],
                )
            _check(layer(tensors, return_workspace_view=True), expected)
    finally:
        layer.destroy()
