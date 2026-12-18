"""Rubin host contracts and regressions; no Rubin kernel compilation."""

from __future__ import annotations

import dataclasses
import json
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from flashinfer.moe_ep import FleetParams, MoEEpTensors
from flashinfer.moe_ep.backends.mega.kernel.sm107.validation import (
    validate_forward_metadata,
    validate_routing_values,
    validate_unit_scalars,
    validate_weight_layout,
)
from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
    Sm107BlockScaledMoeConfig,
    Sm107BlockScaledSymmBuffer,
    lookup_knobs,
    record_knobs,
)
from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import block_scaled, comm
from tests.utils.test_helpers.locality import two_locality_domains


def _config(**kw):
    return Sm107BlockScaledMoeConfig(
        **(
            dict(
                num_total_experts=8,
                max_tokens_per_rank=3,
                num_topk=2,
                hidden=128,
                intermediate=64,
                rank=0,
                world_size=1,
            )
            | kw
        )
    )


@pytest.mark.parametrize(
    "kind", ("nvfp4", "mxfp4", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4_mxfp8")
)
def test_inference_grid_covers_uniform_phase_launches(kind):
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
        is_valid_sm107,
        sm107_candidates,
    )

    candidates = sm107_candidates(kind)
    assert (
        len(candidates)
        == len({json.dumps(c, sort_keys=True) for c in candidates})
        == 32
    )
    depth = 256 if kind in ("nvfp4", "mxfp4") else 128
    expected_legacy = [
        (tile, cluster, epi, bulk)
        for tile in ((256, 128, depth), (256, 256, depth))
        for cluster, epi in (
            ((2, 1), (1, 4)),
            ((2, 1), (2, 4)),
            ((4, 1), (1, 4)),
            ((4, 1), (2, 4)),
        )
        for bulk in (False, True)
    ]
    legacy = [
        c
        for c in candidates
        if c["schedule_policy"] == ("grouped", None)
        or c["fallback_cluster_shape_mn"] is not None
    ]
    assert {
        (
            c["mma_tiler_mnk"],
            c["cluster_shape_mn"],
            c["epi_flag_batches"],
            c["fc2_use_bulk"],
        )
        for c in legacy
    } == set(expected_legacy)
    assert [
        (
            c["mma_tiler_mnk"][1:],
            c["cluster_shape_mn"],
            c["fc2_use_bulk"],
        )
        for c in candidates[:8]
    ] == [
        ((256, depth), (2, 1), True),
        ((128, depth), (2, 1), True),
        ((64, depth), (4, 1), True),
        ((128, depth), (4, 1), True),
        ((256, depth), (4, 1), True),
        ((64, 2 * depth), (2, 1), True),
        ((64, 2 * depth), (4, 1), True),
        ((64, depth), (4, 1), False),
    ]
    added = [c for c in candidates if c not in legacy]
    assert {c["mma_tiler_mnk"] for c in added} == {
        (256, 64, depth),
        (256, 64, 2 * depth),
        (256, 128, depth),
        (256, 256, depth),
    }
    for c in added:
        assert c["fallback_cluster_shape_mn"] is None
        assert c["schedule_policy"] == ("phase_interleave", None)
        assert c["work_id_mode"] == "atomic_counter"
        assert c["epi_flag_batches"] == (2, 4)
        assert c["fc2_tma_stages"] == (
            (1 if c["mma_tiler_mnk"][1] == 64 else 2) if c["fc2_use_bulk"] else None
        )
    for tile in {c["mma_tiler_mnk"] for c in added}:
        assert {
            (c["cluster_shape_mn"], c["fc2_use_bulk"])
            for c in added
            if c["mma_tiler_mnk"] == tile
        } == {((2, 1), False), ((2, 1), True), ((4, 1), False), ((4, 1), True)}
    with_ikr = sm107_candidates(kind, allow_in_kernel_fc2_reduce=True)
    assert len(with_ikr) == 64
    assert [c for c in with_ikr if not c["reduce_topk_in_kernel"]] == candidates
    assert [
        dict(c, reduce_topk_in_kernel=False)
        for c in with_ikr
        if c["reduce_topk_in_kernel"]
    ] == candidates
    base = _config(quant_kind=kind, hidden=512, intermediate=256, world_size=4)
    assert all(is_valid_sm107(c, base) for c in with_ikr)


@pytest.mark.parametrize("rubin", [False, True])
def test_route_staging_fallback_preserves_architecture_score_policy(rubin):
    from flashinfer.moe_ep.backends.mega.kernel import routing_staging as shared
    from flashinfer.moe_ep.backends.mega.kernel.sm107 import routing_staging

    ids = torch.tensor([[0, -1, -1, -1]])
    scores = torch.tensor([[0.25, float("nan"), float("inf"), -float("inf")]])
    ids_out = torch.full((2, 4), -7, dtype=torch.int32)
    scores_out = torch.full((2, 4), 123.0)
    stage = routing_staging.stage_routes if rubin else shared.stage_routes
    stage(ids, scores, ids_out, scores_out, workspace=SimpleNamespace())
    expected = scores if rubin else scores.masked_fill(ids == -1, 0)
    torch.testing.assert_close(scores_out[:1], expected, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(ids_out[:1], ids.to(torch.int32))
    assert (ids_out[1:] == -7).all() and (scores_out[1:] == 123).all()
    assert torch.isnan(scores[:, 1]).all()
    assert torch.isposinf(scores[:, 2]).all() and torch.isneginf(scores[:, 3]).all()


def test_mxfp4_weights_have_independent_dtype_and_packing():
    cfg = _config(quant_kind="mxfp4_mxfp8", intermediate=128)
    assert cfg.torch_act_data_dtype == torch.float8_e4m3fn
    assert cfg.torch_weight_data_dtype == getattr(
        torch, "float4_e2m1fn_x2", torch.uint8
    )
    assert cfg.torch_act_sf_dtype == torch.float8_e8m0fnu
    assert cfg.sf_vec_size == 32
    assert cfg.instruction_k == 64
    shapes = block_scaled._expected_weight_shapes(cfg)
    assert shapes[:2] == ((8, 64, 256), (8, 64, 128))
    with pytest.raises(ValueError, match="multiple of 128"):
        _config(quant_kind="mxfp4_mxfp8", intermediate=192)


@pytest.mark.parametrize("variant", ["inference", "genphase"])
def test_mxfp4_w4a4_config_and_candidates(variant):
    from flashinfer.moe_ep import Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig
    from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import sm107_candidates
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.knob_cache import default_knobs

    public = Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig(128, 2)
    assert public.kind == "mxfp4"
    assert create_mega_kernel(public).kernel_name() == public.kernel_name
    knobs = default_knobs(3, quant_kind="mxfp4", kernel_variant=variant)
    cfg = _config(quant_kind="mxfp4", intermediate=128, kernel_variant=variant, **knobs)
    assert cfg.torch_act_data_dtype == getattr(torch, "float4_e2m1fn_x2", torch.uint8)
    assert cfg.torch_weight_data_dtype == cfg.torch_act_data_dtype
    assert cfg.torch_act_sf_dtype == torch.float8_e8m0fnu
    assert cfg.sf_vec_size == 32
    assert cfg.instruction_k == 128
    assert cfg.resolved_mma_tiler_mnk == (256, 128, 256)
    candidates = sm107_candidates(quant_kind="mxfp4", kernel_variant=variant)
    assert candidates
    assert all(c["mma_tiler_mnk"][2] in (256, 512) for c in candidates)


@pytest.mark.parametrize("variant", ["inference", "genphase"])
@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("finalize", [False, True])
def test_mxfp4_w4a4_cli_dispatch(monkeypatch, variant, early, finalize):
    from flashinfer.moe_ep import tune
    from flashinfer.moe_ep.backends.mega.kernel.sm107.mxfp4_mxfp4_bf16_cutedsl import (
        tuner,
    )

    calls = []

    def run(args, kind):
        calls.append((kind, args.kernel_variant, args.apply_routing_weights_before_fc2))
        return 0

    monkeypatch.setattr(tuner, "_run_tuning", run)
    argv = [
        "--dtype",
        "mxfp4",
        "--arch",
        "sm107",
        "--hidden",
        "512",
        "--intermediate",
        "256",
        "--num-experts",
        "8",
        "--topk",
        "4",
        "--max-tokens",
        "128",
        "--apply-routing-weights-before-fc2"
        if early
        else "--no-apply-routing-weights-before-fc2",
        "--do-finalize" if finalize else "--no-do-finalize",
    ]
    assert tune.main([*argv, "--kernel-variant", variant]) == (0 if finalize else 2)
    assert calls == ([("mxfp4", variant, early)] if finalize else [])


@pytest.mark.parametrize("variant", ["inference", "genphase"])
@pytest.mark.parametrize("early", [False, True])
def test_mxfp4_w4a4_cli_preserves_forward_contract(monkeypatch, variant, early):
    from flashinfer.moe_ep import tune, Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig
    from flashinfer.moe_ep.backends.mega.kernel.sm107 import forward_tuning, tuning
    from flashinfer.moe_ep.core.kernel import registry
    from flashinfer.moe_ep.shims.sm107 import cutedsl_megamoe as package

    def gather(results, value, **kwargs):
        results[:] = [value] * len(results)

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    args = tune._parse_args(
        [
            "--dtype",
            "mxfp4",
            "--arch",
            "sm107",
            "--hidden",
            "512",
            "--intermediate",
            "256",
            "--num-experts",
            "8",
            "--topk",
            "4",
            "--max-tokens",
            "128",
            "--kernel-variant",
            variant,
            "--sweep",
            "schedule",
            "--apply-routing-weights-before-fc2"
            if early
            else "--no-apply-routing-weights-before-fc2",
        ]
    )
    backend = mock.Mock()
    create = mock.Mock(return_value=backend)
    resolve = mock.Mock(return_value=({}, "default"))
    execution = mock.Mock()

    def gather(results, result, *, group):
        assert group is backend.ep_comm_group
        results[:] = [result] * len(results)

    exchange = mock.Mock(side_effect=gather)
    monkeypatch.setattr(torch.distributed, "all_gather_object", exchange)
    monkeypatch.setattr(registry, "create_mega_kernel", create)
    monkeypatch.setattr(tuning, "_dummy_transformed_weights", lambda *a: (None, None))
    monkeypatch.setattr(
        tuning, "_dummy_inputs", lambda *a: mock.Mock(spec=MoEEpTensors)
    )
    monkeypatch.setattr(torch, "empty", mock.Mock())
    monkeypatch.setattr(forward_tuning, "ForwardExecution", execution)
    monkeypatch.setattr(package, "resolve_knobs", resolve)
    monkeypatch.setattr(package, "sm107_schedule_candidates", lambda *a, **k: [{}])
    finish = mock.Mock(return_value={"fc2_use_bulk": True})
    monkeypatch.setattr(tuning, "finish_sweep", finish)

    assert tuning.tune_one(args, 0, 2, 128, "mxfp4") == {"fc2_use_bulk": True}
    exchange.assert_called_once()
    assert finish.call_args.args[8] == [{}]
    config = create.call_args.args[0]
    assert isinstance(config, Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig)
    assert config.kernel_variant == variant
    assert config.apply_routing_weights_before_fc2 is early
    assert resolve.call_args.kwargs["dtype"] == "mxfp4"
    assert resolve.call_args.kwargs["kernel_variant"] == variant
    assert resolve.call_args.kwargs["apply_routing_weights_before_fc2"] is early
    assert execution.call_args.kwargs["quantize_input"] is True
    backend.destroy.assert_called_once_with(backend._allocate_workspace.return_value)


def test_mxfp4_weight_ingestion_rejects_nvfp4_scales():
    from flashinfer.moe_ep import (
        PrequantizedMoEWeights,
        preprocess_sm107_mxfp4_mega_weights,
    )

    pack = PrequantizedMoEWeights(
        torch.zeros(1, 256, 64, dtype=torch.uint8),
        torch.zeros(1, 128, 64, dtype=torch.uint8),
        torch.zeros(1, 256, 4, dtype=torch.float8_e4m3fn),
        torch.zeros(1, 128, 4, dtype=torch.float8_e4m3fn),
    )
    with pytest.raises(ValueError, match="block scales"):
        preprocess_sm107_mxfp4_mega_weights(
            pack, intermediate_size=128, hidden_size=128
        )


@pytest.mark.parametrize("world", [-1, 0, 3, 5, 6])
def test_k3_geometry_rejects_invalid_world_before_device_setup(monkeypatch, world):
    from tests.moe_ep.sm107_test_utils import run_mxfp4_k3_geometry

    def unexpected_device_setup(*args, **kwargs):
        pytest.fail("Invalid K3 geometry reached device setup")

    monkeypatch.setattr(
        "flashinfer.moe_ep.ensure_moe_ep_cuda_device", unexpected_device_setup
    )
    with pytest.raises(ValueError, match="positive world size that divides 896"):
        run_mxfp4_k3_geometry(0, world)


@pytest.mark.parametrize(
    "overrides",
    [
        {"hidden": 192},
        {"hidden": 0},
        {"intermediate": -64},
        {"num_total_experts": 0},
        {"num_total_experts": 16385},
        {"num_topk": 0},
        {"num_topk": 9},
        {"world_size": 0},
        {"max_tokens_per_rank": 0},
        {"max_tokens_per_rank": 1048577},
        {"cluster_shape_mn": (2, 2)},
        {"cluster_shape_mn": (6, 1)},
        {"cluster_shape_mn": (0, 1)},
        {"cluster_shape_mn": (32, 1)},
        {"epi_flag_batches": (0, 2)},
        {"epi_flag_batches": (-1, 2)},
        {"token_in_flag_batch": 0},
        {"token_in_flag_batch": 33},
        {"token_padding_block": 0},
        {"sf_padding_block": 64},
        {"token_back_mode": "invalid"},
        {"work_id_mode": "invalid"},
        {"max_sm_count": 1},
        {"gate_up_clamp": float("nan")},
        {"schedule_policy": ("grouped", True)},
        {"mma_tiler_mnk": (128.0, 128, 128)},
        {"activation": "unknown"},
        {"activation": "situ"},
        {"activation": "situ", "situ_beta": 1.25},
        {"activation": "situ", "situ_linear_beta": 0.75},
        {"activation": "situ", "situ_beta": float("nan"), "situ_linear_beta": 0.75},
        {"activation": "situ", "situ_beta": 1.25, "situ_linear_beta": float("inf")},
        {"activation": "situ", "situ_beta": 0, "situ_linear_beta": 0.75},
        {"activation": "situ", "situ_beta": 1.25, "situ_linear_beta": -1},
        {
            "activation": "situ",
            "situ_beta": 1.25,
            "situ_linear_beta": 0.75,
            "gate_up_clamp": 1,
        },
        {"situ_beta": 1.25, "situ_linear_beta": 0.75},
    ],
)
def test_reject_unsafe_config_before_workspace_allocation(overrides):
    with pytest.raises((ValueError, TypeError)):
        _config(**overrides)


@pytest.mark.parametrize("capacity", [1, 2, 3, 5, 127, 128, 129])
@pytest.mark.parametrize("topk", [1, 2, 3, 4, 6, 8])
def test_router_vector_tail_has_allocated_storage(capacity, topk):
    cfg = _config(max_tokens_per_rank=capacity, num_topk=topk)
    count = cfg.padded_tokens_per_rank * topk
    last_load = ((count - 1) // 4) * 4
    assert last_load + 4 <= count
    assert cfg.max_tokens_per_rank == capacity
    assert capacity <= cfg.padded_tokens_per_rank <= capacity + 3


def _workspace():
    ws = object.__new__(Sm107BlockScaledSymmBuffer)
    ws.config = _config()
    ws.device = torch.device("cpu")
    ws._destroyed = False
    ws._tuning_state = block_scaled.AutoTuningState()
    ws._compiled = mock.Mock()
    # Model a kernel that requires launch-side clearing. Native masked BF16
    # reducers opt out via this capability; quantized combine still clears.
    ws.kernel = SimpleNamespace(masks_invalid_combine_slots=False)
    ws._launch_key = None
    ws._launch_kwargs = None
    ws._routing_checks = {}
    ws._runtime_kwargs = mock.Mock(side_effect=lambda a, b: {"weights": (a, b)})
    ws.topk_idx = torch.tensor([[0, 1], [2, -1], [-1, -1], [-1, -1]])
    ws._pre_reduced_activation = torch.full((4, 2, 128), 7.0)
    ws._pre_reduced_activation_sf = None  # BF16 combine has no scale factors
    ws.output_activation = torch.zeros(4, 128)
    return ws


def test_warmed_binding_switches_weights_and_stream_during_capture(monkeypatch):
    ws = _workspace()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    weights = [tuple(torch.empty(4) for _ in range(2)) for _ in range(4)]
    for stream, a, b in [(11, *weights[:2]), (22, *weights[:2]), (22, *weights[2:])]:
        monkeypatch.setattr(
            torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=stream)
        )
        ws.launch(a, b)
        assert ws._launch_weights == (a, b)
    assert ws._compiled.call_count == 3
    assert ws._runtime_kwargs.call_count == 3
    # Binding the same addresses and stream again reuses metadata.
    ws.launch(*weights[2:])
    assert ws._runtime_kwargs.call_count == 3


def test_first_compile_still_rejected_during_capture(monkeypatch):
    ws = _workspace()
    ws._compiled = None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=11)
    )
    weights = (torch.empty(4), torch.empty(4))
    with pytest.raises(RuntimeError, match="cannot run"):
        ws.launch(weights, weights)
    ws._runtime_kwargs.assert_not_called()


def test_masked_routes_clear_stale_combine_slots(monkeypatch):
    ws = _workspace()
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=11)
    )
    weights = (torch.empty(4), torch.empty(4))
    ws.launch(weights, weights)
    assert (ws._pre_reduced_activation[ws.topk_idx < 0] == 0).all()
    assert (ws._pre_reduced_activation[ws.topk_idx >= 0] == 7).all()
    ws.topk_idx[0, 0] = -1
    ws.launch(weights, weights)
    assert (ws._pre_reduced_activation[0, 0] == 0).all()


def test_rejected_capture_destroy_can_retry(monkeypatch):
    ws = _workspace()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="cannot run"):
        ws.destroy()
    assert not ws._destroyed
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with (
        mock.patch.object(torch.cuda, "synchronize"),
        mock.patch.object(comm, "free_sym_tensor") as free,
    ):
        ws.destroy()
        ws.destroy()
        assert free.call_count == 4
    assert ws._destroyed


def test_occupancy_cache_is_per_device(monkeypatch):
    import cutlass.utils

    monkeypatch.setattr(block_scaled, "_MAX_ACTIVE_CLUSTERS_CACHE", {})
    hardware = mock.Mock()
    hardware.get_max_active_clusters.side_effect = [40, 28]
    monkeypatch.setattr(cutlass.utils, "HardwareInfo", lambda: hardware)
    for device, expected in [(0, 40), (1, 28), (0, 40)]:
        monkeypatch.setattr(torch.cuda, "current_device", lambda: device)
        assert block_scaled._max_active_clusters(4) == expected
    assert hardware.get_max_active_clusters.call_count == 2


def test_cache_keeps_reduction_and_weighting_policy_separate(tmp_path, monkeypatch):
    path = tmp_path / "knobs.json"
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(path))
    key = dict(
        dtype="nvfp4",
        world_size=4,
        hidden=128,
        intermediate=64,
        num_experts=8,
        topk=2,
        max_tokens=3,
        device="rubin-test",
    )
    knobs = {"reduce_topk_in_kernel": True}
    with pytest.raises(ValueError, match="allow_nondeterministic"):
        record_knobs(knobs, **key)
    record_knobs(knobs, allow_nondeterministic=True, **key)
    assert lookup_knobs(**key) is None
    assert lookup_knobs(**key, allow_nondeterministic=True) == knobs
    assert (
        lookup_knobs(
            **key,
            allow_nondeterministic=True,
            apply_routing_weights_before_fc2=False,
        )
        is None
    )
    data = json.loads(path.read_text())
    # The new upstream drop must not reuse tuning results from the old kernel.
    data["entries"][0]["backend_revision"] = "sm107-block-scaled-v2"
    path.write_text(json.dumps(data))
    assert lookup_knobs(**key, allow_nondeterministic=True) is None
    del data["entries"][0]["backend_revision"]
    path.write_text(json.dumps(data))
    assert lookup_knobs(**key, allow_nondeterministic=True) is None


def test_sm100_and_sm107_cache_entries_cannot_collide(tmp_path, monkeypatch):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe import pre_unification as sm100

    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "shared.json"))
    key = dict(
        dtype="nvfp4",
        world_size=4,
        hidden=128,
        intermediate=64,
        num_experts=8,
        topk=2,
        max_tokens=128,
        device="NVIDIA Graphics Device",
    )
    old, new = {"flag_batch": 16}, {"reduce_topk_in_kernel": False}
    sm100.record_knobs(old, **key)
    record_knobs(new, **key)
    assert sm100.lookup_knobs(**key) == old
    assert lookup_knobs(**key) == new
    sm100.record_knobs({"flag_batch": 8}, **key)
    assert lookup_knobs(**key) == new


@pytest.mark.parametrize("ids", [[[0, 0]], [[-2, 0]], [[0, 8]], [[0, 2**32]]])
def test_invalid_routes_rejected_before_int32_conversion(ids, monkeypatch):
    monkeypatch.setenv("FLASHINFER_SM107_MEGA_CHECK_ROUTES", "1")
    with pytest.raises(RuntimeError, match="unique expert"):
        validate_routing_values(torch.tensor(ids), torch.ones(1, 2), 8)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf")])
def test_masked_routes_and_finite_score_contract(score, monkeypatch):
    monkeypatch.setenv("FLASHINFER_SM107_MEGA_CHECK_ROUTES", "1")
    validate_routing_values(torch.tensor([[-1, -1], [0, 7]]), torch.ones(2, 2), 8)
    validate_routing_values(
        torch.tensor([[-1, -1], [0, -1]]),
        torch.tensor([[score, score], [1.0, score]]),
        8,
    )
    with pytest.raises(RuntimeError, match="finite scores"):
        validate_routing_values(torch.tensor([[0, 1]]), torch.tensor([[1.0, score]]), 8)


@pytest.mark.parametrize("check_routes", [None, "1", "0"])
@pytest.mark.parametrize("fused", [False, True])
def test_routing_validation_opt_in(monkeypatch, check_routes, fused):
    if check_routes is None:
        monkeypatch.delenv("FLASHINFER_SM107_MEGA_CHECK_ROUTES", raising=False)
    else:
        monkeypatch.setenv("FLASHINFER_SM107_MEGA_CHECK_ROUTES", check_routes)
    monkeypatch.setenv("FLASHINFER_SM107_FUSED_ROUTE_CHECK", "1")
    ids = torch.tensor([[0, 0]])
    scores = torch.ones(1, 2)
    checker = mock.Mock(side_effect=RuntimeError("unique expert IDs"))
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.moe_ep.backends.mega.kernel.sm107.routing_validation",
        SimpleNamespace(check_routing=checker),
    )
    if fused:
        ids = mock.Mock(is_cuda=True, shape=(1, 2))
        ids.is_contiguous.return_value = True

    if check_routes in (None, "0"):
        validate_routing_values(ids, scores, 8)
        checker.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="unique expert"):
            validate_routing_values(ids, scores, 8)
        if fused:
            checker.assert_called_once_with(ids, scores, 8, None)


@pytest.mark.parametrize("name", ["fc1_alpha", "fc2_alpha", "fc1_norm_const"])
def test_unsupported_scalars_are_never_silently_ignored(name):
    t = MoEEpTensors(torch.empty(0), torch.empty(0), torch.empty(0))
    setattr(t, name, torch.ones(1))
    with pytest.raises(ValueError, match=name):
        validate_unit_scalars(t)


def test_activation_cache_entries_are_distinct(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "knobs.json"))
    key = dict(
        dtype="nvfp4",
        world_size=4,
        hidden=128,
        intermediate=64,
        num_experts=8,
        topk=2,
        max_tokens=128,
        device="test",
    )
    variants = [
        {},
        dict(gate_up_clamp=2.0),
        dict(activation="situ", situ_beta=1.25, situ_linear_beta=0.75),
        dict(activation="situ", situ_beta=2.0, situ_linear_beta=0.75),
    ]
    for i, variant in enumerate(variants):
        record_knobs({"token_in_flag_batch": i + 1}, **key, **variant)
    for i, variant in enumerate(variants):
        assert lookup_knobs(**key, **variant) == {"token_in_flag_batch": i + 1}


@pytest.mark.parametrize("kind", ["nvfp4", "mxfp8"])
def test_situ_workspace_configuration_and_pool_keys(kind, monkeypatch):
    from flashinfer.moe_ep import (
        BootstrapConfig,
        Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    )
    from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

    cls = (
        Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
        if kind == "nvfp4"
        else Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
    )
    fp = FleetParams(num_experts=8, max_tokens_per_rank=128, token_hidden_size=128)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    keys = []
    for beta in (None, 1.25, 2.0):
        cfg = cls(
            64,
            2,
            **(
                {}
                if beta is None
                else dict(activation="situ", situ_beta=beta, situ_linear_beta=0.75)
            ),
        )
        backend = create_mega_kernel(cfg)
        backend.bind_ep_bootstrap(
            BootstrapConfig(rank=0, world_size=1, auto_bootstrap=False)
        )
        resolved = backend._resolved_config(fp)
        assert resolved.activation == ("swiglu" if beta is None else "situ")
        assert resolved.situ_beta == beta
        keys.append(backend._workspace_pool_key(fp))
    assert len(set(keys)) == 3


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_input_normalization(value):
    from flashinfer.moe_ep.backends.mega.kernel.sm107.validation import (
        validate_input_norm_const,
    )

    with pytest.raises(ValueError, match="positive and finite"):
        validate_input_norm_const(value)


@pytest.mark.parametrize(
    "value",
    [
        torch.ones(3),
        torch.ones(2, 1),
        torch.ones(2, dtype=torch.bfloat16),
        torch.ones(4)[::2],
        torch.ones(2),
    ],
)
def test_invalid_nvfp4_scalar_metadata(value):
    from flashinfer.moe_ep.backends.mega.kernel.sm107.validation import (
        validate_nvfp4_scalars,
    )

    with pytest.raises(ValueError, match="fc1_alpha"):
        validate_nvfp4_scalars(
            {"fc1_alpha": value}, num_local_experts=2, device=torch.device("cuda", 0)
        )


def test_nvfp4_scalars_reset_between_pooled_layers(monkeypatch):
    from flashinfer.moe_ep import Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
    from flashinfer.moe_ep.backends.mega.kernel.sm107.nvfp4_nvfp4_bf16_cutedsl.backend import (
        Sm107Nvfp4BlockScaledMegaKernelBackend,
    )

    def backend(**kwargs):
        return Sm107Nvfp4BlockScaledMegaKernelBackend(
            Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(64, 2, **kwargs)
        )

    configured = backend(
        fc1_alpha=torch.tensor([0.5, 0.75]),
        fc2_alpha=torch.tensor([2.0, 3.0]),
        fc1_norm_const=torch.tensor([1.5, 2.5]),
    )
    plain = backend()
    ws = SimpleNamespace(
        config=_config(quant_kind="nvfp4", num_total_experts=2),
        x=torch.empty(1, 64, dtype=torch.uint8),
        x_sf=torch.empty(1, 8, dtype=torch.float8_e4m3fn),
        topk_idx=torch.empty(1, 2, dtype=torch.int32),
        topk_weights=torch.empty(1, 2),
        fc1_alpha=torch.ones(2),
        fc2_alpha=torch.ones(2),
        fc1_norm_const=torch.ones(2),
        note_staged_tokens=lambda count: None,
    )
    t = MoEEpTensors(
        torch.empty(0, 64, dtype=torch.uint8),
        torch.empty(0, 2, dtype=torch.int32),
        torch.empty(0, 2),
    )
    configured.stage_inputs(t, ws, quantize_input=False)
    torch.testing.assert_close(ws.fc1_alpha, torch.tensor([0.5, 0.75]))
    t.fc1_alpha = torch.tensor([0.2, 0.4])
    configured.stage_inputs(t, ws, quantize_input=False)
    torch.testing.assert_close(ws.fc1_alpha, t.fc1_alpha)
    t.fc1_alpha = None
    configured.stage_inputs(t, ws, quantize_input=False)
    torch.testing.assert_close(ws.fc1_alpha, torch.tensor([0.5, 0.75]))
    plain.stage_inputs(t, ws, quantize_input=False)
    for name in ("fc1_alpha", "fc2_alpha", "fc1_norm_const"):
        torch.testing.assert_close(getattr(ws, name), torch.ones(2))


def test_transformed_layout_and_scale_encoding_contract():
    w = torch.empty(2, 128, 128, dtype=torch.float8_e4m3fn)
    sf = torch.empty(2, 512, dtype=torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="K stride 1"):
        validate_weight_layout(w, sf, scale_dtype=sf.dtype)
    w = w.permute(0, 2, 1)
    validate_weight_layout(w, sf, scale_dtype=sf.dtype)
    with pytest.raises(ValueError, match="reinterpret raw bytes"):
        validate_weight_layout(w, sf.view(torch.uint8), scale_dtype=sf.dtype)


def test_scalar_input_shape_is_rejected_cleanly():
    with pytest.raises(ValueError, match="must be 2D"):
        validate_forward_metadata(
            torch.tensor(0),
            torch.empty(0),
            torch.empty(0),
            FleetParams(num_experts=8, max_tokens_per_rank=3, token_hidden_size=128),
            top_k=2,
            quantize_input=False,
            quant_kind="nvfp4",
        )


def test_no_dist_rejects_multirank(monkeypatch):
    from flashinfer.moe_ep import BootstrapConfig
    from flashinfer.moe_ep.core.runtime import sm107_block_scaled_runtime_requirements

    monkeypatch.setenv("MEGA_NO_DIST", "1")
    with pytest.raises(ValueError, match="world_size=1"):
        sm107_block_scaled_runtime_requirements(BootstrapConfig(rank=0, world_size=2))


def test_ikr_requires_early_weighting():
    with pytest.raises(ValueError, match="apply_routing_weights_before_fc2"):
        dataclasses.replace(
            _config(),
            reduce_topk_in_kernel=True,
            apply_routing_weights_before_fc2=False,
        )


@pytest.mark.parametrize("tanh_sigmoid,warpgroups", [(False, 1), (True, 1), (True, 2)])
def test_rubin_execution_options_reach_kernel(monkeypatch, tanh_sigmoid, warpgroups):
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import block_scaled

    monkeypatch.setattr(block_scaled, "_max_active_clusters", lambda size: 128 // size)
    cfg = block_scaled.Sm107BlockScaledMoeConfig(
        num_total_experts=8,
        max_tokens_per_rank=65,
        num_topk=3,
        hidden=512,
        intermediate=256,
        rank=0,
        world_size=1,
        fc2_use_bulk=True,
        activation="situ",
        situ_beta=4.0,
        situ_linear_beta=25.0,
        use_tanh_sigmoid=tanh_sigmoid,
        epilogue_warpgroups=warpgroups,
    )
    kernel = block_scaled.Sm107BlockScaledSymmBuffer._build_kernel(cfg)
    assert kernel.epilogue.use_tanh_sigmoid == tanh_sigmoid
    assert kernel.epilogue.epilogue_warpgroups == warpgroups


def test_execution_options_separate_cache_entries(tmp_path, monkeypatch):
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import knob_cache

    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "knobs.json"))
    common = dict(
        dtype="nvfp4",
        world_size=4,
        hidden=3584,
        intermediate=3072,
        num_experts=896,
        topk=16,
        max_tokens=64,
        device="test-device",
    )
    for index, (tanh_sigmoid, warpgroups) in enumerate(
        ((False, 1), (True, 1), (True, 2))
    ):
        entry = knob_cache.make_record(
            {"marker": index},
            **common,
            use_tanh_sigmoid=tanh_sigmoid,
            epilogue_warpgroups=warpgroups,
        )
        knob_cache.write_record(entry)
    for index, (tanh_sigmoid, warpgroups) in enumerate(
        ((False, 1), (True, 1), (True, 2))
    ):
        result = knob_cache.lookup_knobs(
            **common,
            use_tanh_sigmoid=tanh_sigmoid,
            epilogue_warpgroups=warpgroups,
        )
        assert result == {"marker": index}


def _native_inference_kernel(monkeypatch, **overrides):
    from flashinfer.moe_ep.kernels import cutedsl_megamoe as src
    from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.api import ImplDesc

    monkeypatch.setattr(block_scaled, "_max_active_clusters", lambda size: 128 // size)
    cls = src.RubinInferenceMegaMoE
    initialize = cls.__init__

    def build(instance, problem, implementation):
        initialize(instance, problem, ImplDesc(dict(implementation) | overrides))

    cfg = _config(
        hidden=384, intermediate=256, quant_kind="mxfp8_e4m3", fc2_use_bulk=True
    )
    with mock.patch.object(cls, "__init__", build):
        return block_scaled.Sm107BlockScaledSymmBuffer._build_kernel(cfg)


def test_native_communication_settings_have_distinct_compiled_names(monkeypatch):
    base = dict(
        comm_clusters=1,
        comm_warps=(4, 4),
        token_back_mode="standalone_warps",
        work_id_mode="atomic_counter",
    )
    kernel = _native_inference_kernel(monkeypatch, **base)
    changes = [
        {},
        dict(comm_clusters=2),
        dict(token_back_on_compute_ctas=True),
        dict(comm_warps=(5, 4)),
        dict(comm_stage_depths=(1, 2)),
        dict(token_back_chunk_bytes=kernel.token_back_chunk_bytes * 2),
        dict(dispatch_sf_group=4),
        dict(token_back_schedule_mode="atomic_counter"),
    ]
    kernels = [
        _native_inference_kernel(monkeypatch, **(base | change)) for change in changes
    ]
    assert len({kernel.name() for kernel in kernels}) == len(changes)
    assert len({kernel._aot_symbol_name() for kernel in kernels}) == len(changes)


def test_native_fused_token_back_schedule_has_distinct_compiled_name(monkeypatch):
    base = dict(work_id_mode="atomic_counter", token_back_mode="standalone_warps")
    default = _native_inference_kernel(monkeypatch, **base)
    static = _native_inference_kernel(
        monkeypatch, **base, token_back_schedule_mode="static"
    )
    assert default.name() != static.name()


def test_native_inference_rejects_clc_before_launch(monkeypatch):
    with pytest.raises(
        ValueError, match="inference requires grid_stride or atomic_counter"
    ):
        _native_inference_kernel(monkeypatch, work_id_mode="cluster_launch_control")


def test_native_dedup_build_has_its_own_compiled_identity(monkeypatch):
    ordinary = _native_inference_kernel(
        monkeypatch, token_back_mode="reuse_dispatch_warps"
    )
    dedup = _native_inference_kernel(
        monkeypatch, token_back_mode="reuse_dispatch_warps", combine_dedup=True
    )
    assert ordinary.name() != dedup.name()
    assert ordinary._aot_symbol_name() != dedup._aot_symbol_name()


@pytest.mark.parametrize("world", [1, 4, 16, 32, 64])
@pytest.mark.parametrize("early", [False, True])
def test_genphase_ll_halves_have_disjoint_storage(monkeypatch, world, early):
    monkeypatch.setattr(block_scaled, "_max_active_clusters", lambda size: 128 // size)
    cfg = _config(
        num_total_experts=world * 4,
        world_size=world,
        hidden=512,
        intermediate=256,
        max_tokens_per_rank=17,
        num_topk=3,
        quant_kind="mxfp8_e4m3",
        kernel_variant="genphase",
        cluster_shape_mn=(4, 1),
        fc2_use_bulk=True,
        apply_routing_weights_before_fc2=early,
    )
    kernel = Sm107BlockScaledSymmBuffer._build_kernel(cfg)
    workspace, communication = kernel._device_workspace, kernel.token_comm
    regions = [
        communication.topk_index_inbox_region,
        communication.count_ll_inbox_region,
        communication.plain_sf_ll_region,
        communication.refine_row_source_ll_region,
    ]
    if early:
        regions.append(communication.topk_score_inbox_region)
    for name in regions:
        region = workspace.region(name)
        assert region.shape[0] == 2
        assert region.reset == "zero_on_first_allocate"
        half_bytes = workspace.stride(name)[0] * 8
        assert workspace.nbytes(name) == 2 * half_bytes
        assert workspace.offset(name) >= workspace.tail_reset_bytes(region.buffer_space)
    assert workspace.region(communication.refine_work_counter_region).shape == (2,)
    ready = workspace.region(communication.ll_reset_ready_region)
    done = workspace.region(communication.ll_reset_done_region)
    assert ready.reset == "tail_reset"
    assert done.reset == "zero_on_first_allocate"
    assert workspace.offset(done.name) >= workspace.tail_reset_bytes("local")
    assert "_llparity" in kernel.name()


@pytest.mark.parametrize("die_aware", ["on", "expert_half"])
def test_die_aware_candidates_are_genphase_decode(die_aware):
    """Decode candidates the workspace accepts: cluster (4, 1) first, then
    (2, 1), whose cluster tiles fit dies' halves of 256-row multiples."""
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import sm107_candidates
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.autotune import (
        is_valid_sm107,
    )

    candidates = sm107_candidates(
        "nvfp4", kernel_variant="genphase", die_aware=die_aware
    )
    assert all(
        c["schedule_policy"] == ("decode", None)
        and c["work_id_mode"] == "atomic_counter"
        for c in candidates
    )
    assert [c["cluster_shape_mn"] for c in candidates] == [(4, 1)] * 4 + [(2, 1)] * 4
    workspace = _die_aware_workspace_config(die_aware)
    assert all(is_valid_sm107(c, workspace) for c in candidates)
    with pytest.raises(ValueError, match="die-aware candidates"):
        sm107_candidates("nvfp4", die_aware=die_aware)


def test_die_aware_workspace_runs_the_decode_schedule():
    from flashinfer.moe_ep import Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
    from flashinfer.moe_ep.backends.mega.kernel.sm107.validation import (
        make_workspace_config,
    )

    fleet = FleetParams(num_experts=8, max_tokens_per_rank=128, token_hidden_size=1024)
    for die_aware, schedule in (("off", "phase_interleave"), ("on", "decode")):
        k = Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
            intermediate_size=512,
            top_k=4,
            kernel_variant="genphase",
            cluster_shape_mn=(4, 1),
            fc2_use_bulk=True,
            die_aware=die_aware,
        )
        cfg = make_workspace_config(
            k,
            fleet,
            rank=0,
            world_size=1,
            quant_kind="nvfp4",
            gate_up_clamp=None,
            overrides={
                "schedule_policy": ("phase_interleave", None),
                "work_id_mode": "atomic_counter",
            },
        )
        assert cfg.schedule_policy[0] == schedule
        assert cfg.die_aware == die_aware
    with pytest.raises(ValueError, match="die_aware requires GenPhase"):
        dataclasses.replace(cfg, schedule_policy=("phase_interleave", None))


def _die_aware_backend_config(die_aware):
    from flashinfer.moe_ep import Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig

    return Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=512,
        top_k=4,
        kernel_variant="genphase",
        cluster_shape_mn=(4, 1),
        fc2_use_bulk=True,
        die_aware=die_aware,
    )


def _die_aware_workspace_config(die_aware, hidden=1024):
    from flashinfer.moe_ep.backends.mega.kernel.sm107.validation import (
        make_workspace_config,
    )

    fleet = FleetParams(
        num_experts=8, max_tokens_per_rank=128, token_hidden_size=hidden
    )
    return make_workspace_config(
        _die_aware_backend_config(die_aware),
        fleet,
        rank=0,
        world_size=1,
        quant_kind="nvfp4",
        gate_up_clamp=None,
        overrides={},
    )


def test_die_aware_on_fits_the_cluster_tiles_to_the_dies_halves():
    """ "on" halves every expert's rows: at hidden 1536 the dies' halves (768
    rows) are no whole number of (4, 1)'s 512-row cluster tiles, so the
    workspace takes (2, 1)'s 256-row tiles; where (4, 1) fits, and for
    "expert_half" (whole experts per die), the cluster stays."""
    for die_aware, hidden, cluster in (
        ("on", 1024, (4, 1)),
        ("on", 1536, (2, 1)),
        ("expert_half", 1536, (4, 1)),
    ):
        cfg = _die_aware_workspace_config(die_aware, hidden)
        assert cfg.cluster_shape_mn == cluster, (die_aware, hidden)


def test_die_aware_checks_the_schedule_tuple_first():
    """A malformed schedule_policy reports its shape, not an IndexError."""
    cfg = _die_aware_workspace_config("on")
    with pytest.raises(ValueError, match="schedule_policy requires"):
        dataclasses.replace(cfg, schedule_policy=())


@pytest.mark.parametrize("die_aware", ["on", "expert_half"])
def test_die_aware_needs_more_ctas_than_a_die_has_sms(monkeypatch, die_aware):
    """An SM budget that launches no more CTAs than the larger die has SMs could
    leave the other die without a cluster: the kernel refuses it (both forms);
    a larger budget, or none, builds."""
    monkeypatch.setattr(block_scaled, "_max_active_clusters", lambda size: 212 // size)
    cfg = _die_aware_workspace_config(die_aware)
    build = block_scaled.Sm107BlockScaledSymmBuffer._build_kernel
    with pytest.raises(ValueError, match="more than 112 resident CTAs"):
        build(dataclasses.replace(cfg, max_sm_count=112))
    for budget in (116, None):
        build(dataclasses.replace(cfg, max_sm_count=budget))


def test_die_aware_workspace_tuning_searches_genphase():
    """A die-aware layer's workspace tuning selects among GenPhase's knobs (its
    config admits no other variant), whatever variant the caller names; an
    off-mode layer keeps the selector over both variants."""
    from flashinfer.moe_ep.backends.mega.kernel.sm107.variant_selection import (
        RubinVariantBackend,
    )
    from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

    for mode, selected in (("on", "genphase"), ("off", "auto")):
        config = _die_aware_backend_config(mode)
        for requested in ("auto", "genphase"):
            selector = create_mega_kernel(config).workspace_tuning_backend(
                config, requested
            )
            assert isinstance(selector, RubinVariantBackend)
            assert selector._config.kernel_variant == selected
            assert selector._config.die_aware == mode
            assert selector._config.knobs == "auto"


def test_die_aware_candidates_check_the_mode_and_the_reduce_opt_in():
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import sm107_candidates

    with pytest.raises(ValueError, match="unknown die_aware"):
        sm107_candidates("nvfp4", kernel_variant="genphase", die_aware="expert-half")
    plain = sm107_candidates("nvfp4", kernel_variant="genphase", die_aware="on")
    both = sm107_candidates(
        "nvfp4",
        kernel_variant="genphase",
        die_aware="on",
        allow_in_kernel_fc2_reduce=True,
    )
    assert not any(c["reduce_topk_in_kernel"] for c in plain)
    assert len(both) == 2 * len(plain)
    assert {c["reduce_topk_in_kernel"] for c in both} == {False, True}


def test_die_aware_knob_cache_records_by_mode(tmp_path, monkeypatch):
    """Each die_aware mode has its own records of a bucket, and records made
    before the field existed still serve "off" (and only "off"). Code from
    before the field (which compares the backend revision but not die_aware)
    neither reads nor replaces a die-aware record."""
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import knob_cache

    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "knobs.json"))
    key = dict(
        dtype="nvfp4",
        world_size=4,
        hidden=1024,
        intermediate=512,
        num_experts=8,
        topk=4,
        max_tokens=128,
        kernel_variant="genphase",
        device="test-gpu",
    )
    old = knob_cache.make_record({"epi_flag_batches": (4, 2)}, **key)
    del old["die_aware"]
    path = knob_cache.write_record(old)
    modes = {"off": (1, 4), "on": (2, 4), "expert_half": (1, 2)}
    for mode in ("on", "expert_half"):
        knob_cache.write_record(
            knob_cache.make_record(
                {"epi_flag_batches": modes[mode]}, **key, die_aware=mode
            )
        )
    entries = json.loads((tmp_path / "knobs.json").read_text())["entries"]
    assert path and len(entries) == 3

    def epi(mode):
        record = knob_cache.lookup_record(**key, die_aware=mode)
        return None if record is None else tuple(record["knobs"]["epi_flag_batches"])

    assert epi("off") == (4, 2)  # the old record
    assert epi("on") == (2, 4) and epi("expert_half") == (1, 2)
    # a new "off" record replaces the old one, not the die-aware ones
    knob_cache.write_record(
        knob_cache.make_record({"epi_flag_batches": modes["off"]}, **key)
    )
    entries = json.loads((tmp_path / "knobs.json").read_text())["entries"]
    assert len(entries) == 3
    assert [epi(m) for m in modes] == list(modes.values())
    assert [e["backend_revision"] == knob_cache.BACKEND_REVISION for e in entries] == [
        False,
        False,
        True,
    ]

    # the code from before the field
    monkeypatch.setattr(
        knob_cache,
        "_KEY_FIELDS",
        tuple(f for f in knob_cache._KEY_FIELDS if f != "die_aware"),
    )
    monkeypatch.setattr(
        knob_cache, "_revision", lambda die_aware: knob_cache.BACKEND_REVISION
    )
    assert [epi(m) for m in modes] == [modes["off"]] * 3
    knob_cache.write_record(knob_cache.make_record({"epi_flag_batches": (2, 2)}, **key))
    entries = json.loads((tmp_path / "knobs.json").read_text())["entries"]
    assert sorted(tuple(e["knobs"]["epi_flag_batches"]) for e in entries) == sorted(
        [modes["on"], modes["expert_half"], (2, 2)]
    )


def test_die_aware_tuning_contract_omits_off():
    """Off-mode contracts stay those of records made before die_aware existed;
    the die-aware modes are distinct."""
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.tuning_protocol import (
        RubinTuningProtocol,
    )

    contracts = {}
    for mode in ("off", "on", "expert_half"):
        protocol = RubinTuningProtocol.__new__(RubinTuningProtocol)
        protocol.cfg = _die_aware_workspace_config(mode)
        protocol.make_trial = protocol.execution_contract = None
        contracts[mode] = protocol._contract()["config"]
    assert "die_aware" not in contracts["off"]
    assert contracts["on"]["die_aware"] == "on"
    assert contracts["expert_half"]["die_aware"] == "expert_half"


@pytest.mark.skipif(
    not two_locality_domains(), reason="needs a GPU with two locality domains"
)
def test_die_aware_placement_layouts():
    """ "on" places any expert count (each expert's rows halved; three here)
    whose rows are whole 128-row scale blocks per die, "expert_half" needs an
    even one; placed weights are recognized as placed for their own mode's
    layout only (ordinary ones not at all), and the reference reads die-major
    experts back in the standard layout one at a time."""
    from flashinfer.moe_ep.backends.mega.kernel.sm107.nvfp4_nvfp4_bf16_cutedsl.weights import (
        place_weights_by_die,
        placed_by_die,
    )
    from flashinfer.moe_ep.core.validation.common import MoEEpConfigError
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.correctness import (
        _DieMajorExperts,
    )

    e, k2, rows, sf = 3, 64, 1024, 4096
    gen = torch.Generator(device="cuda").manual_seed(0)

    def weight(r):  # (E, K/2, N), K-major
        return torch.randint(
            0, 256, (e, r, k2), dtype=torch.uint8, device="cuda", generator=gen
        ).permute(0, 2, 1)

    def scale():
        return torch.randint(
            0, 256, (e, sf), dtype=torch.uint8, device="cuda", generator=gen
        )

    standard = ((weight(rows), scale()), (weight(rows // 2), scale()))
    assert not placed_by_die(standard, "on", e)
    placed = place_weights_by_die(standard, "on")
    assert placed_by_die(placed, "on", e)
    assert not placed_by_die(placed, "expert_half", e)
    for (w, s), (pw, ps) in zip(standard, placed, strict=True):
        n = w.shape[2]
        assert pw.shape == (2 * e, k2, n // 2) and ps.shape == (2 * e, sf // 2)
        for i in range(e):
            for h in range(2):
                assert torch.equal(
                    pw[h * e + i], w[i][:, h * n // 2 : (h + 1) * n // 2]
                )
                assert torch.equal(ps[h * e + i], s[i][h * sf // 2 : (h + 1) * sf // 2])
            assert torch.equal(
                _DieMajorExperts(pw, weight=True)[i], w.permute(0, 2, 1)[i]
            )
            assert torch.equal(_DieMajorExperts(ps, weight=False)[i], s[i])
        assert _DieMajorExperts(pw, weight=True).shape == w.permute(0, 2, 1).shape
    with pytest.raises(MoEEpConfigError, match="even number of local experts"):
        place_weights_by_die(standard, "expert_half")
    # "expert_half" keeps the standard layout: placed, but not as "on" places
    two = tuple((w[:2], s[:2]) for w, s in standard)
    halves = place_weights_by_die(two, "expert_half")
    assert placed_by_die(halves, "expert_half", 2)
    assert not placed_by_die(halves, "on", 2)
    with pytest.raises(MoEEpConfigError, match="multiple of 256, got 640"):
        place_weights_by_die(((weight(640), scale()), standard[1]), "on")


@pytest.mark.parametrize(
    "mode,experts,refused",
    [("expert_half", 5, True), ("expert_half", 6, False), ("on", 5, False)],
)
def test_die_aware_expert_half_checks_the_expert_count_at_init(
    monkeypatch, mode, experts, refused
):
    """An odd local expert count is refused for "expert_half" when the layer is
    validated, before any weights are prepared: placed here or before (reused
    as they are), the weights then never reach a workspace that cannot run."""
    from flashinfer.moe_ep import BootstrapConfig
    from flashinfer.moe_ep.backends.mega.kernel.sm107.nvfp4_nvfp4_bf16_cutedsl import (
        backend as backend_module,
    )
    from flashinfer.moe_ep.core.validation.common import MoEEpConfigError

    monkeypatch.setattr(backend_module, "validate_mega_arch_sm107", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    backend = backend_module.Sm107Nvfp4BlockScaledMegaKernelBackend(
        _die_aware_backend_config(mode)
    )
    bootstrap = BootstrapConfig(rank=0, world_size=1, auto_bootstrap=False)
    fleet = FleetParams(
        num_experts=experts, max_tokens_per_rank=128, token_hidden_size=1024
    )
    if refused:
        with pytest.raises(MoEEpConfigError, match="even number of local experts"):
            backend.validate_init(bootstrap, fleet)
    else:
        backend.validate_init(bootstrap, fleet)


def test_die_aware_release_drains_the_placement_devices(monkeypatch):
    """destroy()'s release_weights() drains the queues of the devices the
    weights were placed on, whatever device is current."""
    from flashinfer import locality_domain
    from flashinfer.moe_ep.backends.mega.kernel.sm107.nvfp4_nvfp4_bf16_cutedsl.backend import (
        Sm107Nvfp4BlockScaledMegaKernelBackend,
    )

    drained = []
    monkeypatch.setattr(locality_domain, "release_deferred", drained.append)
    backend = Sm107Nvfp4BlockScaledMegaKernelBackend(_die_aware_backend_config("on"))
    backend.release_weights()  # nothing placed: nothing drained
    assert drained == []
    weights = tuple(
        (SimpleNamespace(is_cuda=True, device=torch.device("cuda", 3)),) * 2
        for _ in range(2)
    )
    backend._note_placed(weights)
    backend.release_weights()
    assert drained == [3]


def test_die_aware_weight_steps_are_agreed_across_ranks(monkeypatch):
    """agree_on_weights(), through which the layer also validates the weight
    pack, runs a step locally with die_aware off and through the ranks'
    agreement otherwise; the variant wrapper forwards it."""
    from flashinfer.moe_ep import BootstrapConfig
    from flashinfer.moe_ep.backends.mega.kernel.sm107.nvfp4_nvfp4_bf16_cutedsl.backend import (
        Sm107Nvfp4BlockScaledMegaKernelBackend,
    )
    from flashinfer.moe_ep.backends.mega.kernel.variant_selection import (
        VariantBackend,
    )

    agreed = []

    def prepare_local(step, world_size, group, *, phase):
        agreed.append(phase)
        return step()

    monkeypatch.setattr(comm, "prepare_local", prepare_local)
    for mode in ("off", "on", "expert_half"):
        backend = Sm107Nvfp4BlockScaledMegaKernelBackend(
            _die_aware_backend_config(mode)
        )
        backend.bind_ep_bootstrap(
            BootstrapConfig(rank=0, world_size=1, auto_bootstrap=False)
        )
        assert backend.agree_on_weights(lambda: mode) == mode
        wrapper = SimpleNamespace(_fallback=backend)
        assert VariantBackend.agree_on_weights(wrapper, lambda: mode) == mode
    assert agreed == ["die_aware weight preparation"] * 4


@pytest.mark.parametrize(
    "usable,refused",
    [(212, None), (106, "106 of 212"), (None, "cannot report")],
    ids=["whole-device", "green-context", "unknown"],
)
def test_die_aware_on_requires_a_stream_known_to_reach_every_sm(
    monkeypatch, usable, refused
):
    """die_aware "on" launches only from a stream known to reach every SM: a
    smaller SM count (green context, MPS share) and an SM count the driver
    cannot report are both refused."""
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import die_id

    monkeypatch.setattr(die_id, "usable_sm_count", lambda stream: usable)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=212),
    )
    stream = SimpleNamespace(device=torch.device("cuda", 0), cuda_stream=1)
    check = block_scaled.Sm107BlockScaledSymmBuffer._require_whole_device
    if refused is None:
        check(stream)
    else:
        with pytest.raises(RuntimeError, match=refused):
            check(stream)


def test_die_aware_capture_checks_record_no_agreement(monkeypatch):
    """Only an eager launch stream the ranks agreed on is remembered: a check
    under capture is the rank's own, so it is repeated at each capture, and the
    first eager launch on that stream still enters the collective step (on
    every rank, whichever streams each captured on). Every launch prepares
    first; an eager first launch on a stream prepares inside the agreement."""
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import die_id

    checked, agreed, prepared = [], [], []
    capturing = [True]
    ws = object.__new__(block_scaled.Sm107BlockScaledSymmBuffer)
    ws._agreed_streams = set()
    ws.config = SimpleNamespace(world_size=2)
    ws._process_group = None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    monkeypatch.setattr(
        block_scaled.Sm107BlockScaledSymmBuffer,
        "_require_whole_device",
        staticmethod(checked.append),
    )

    def prepare_local(fn, *args, **kwargs):
        agreed.append(len(prepared))
        fn()

    monkeypatch.setattr(comm, "prepare_local", prepare_local)
    monkeypatch.setattr(die_id, "stream_id", {7: 70}.get)
    stream = SimpleNamespace(cuda_stream=7)

    def prepare():
        prepared.append(stream.cuda_stream)

    ws._prepare_launch_stream(stream, prepare)
    ws._prepare_launch_stream(stream, prepare)
    assert checked == [stream, stream] and not agreed and len(prepared) == 2
    capturing[0] = False
    ws._prepare_launch_stream(stream, prepare)
    ws._prepare_launch_stream(stream, prepare)
    # the third launch prepared inside the agreement, the fourth outside it
    assert checked == [stream] * 3 and agreed == [2] and len(prepared) == 4


def test_die_aware_on_first_launch_agrees_on_its_compile(monkeypatch):
    """A die_aware "on" workspace's first eager launch compiles inside the
    collective step that checks its launch stream: a compile that fails on a
    rank fails every rank there, before the stream check and the kernel, and
    records no agreement, so every rank retries it at its next launch; later
    launches on the agreed stream take no collective step. A stream is told by
    the driver's stream ID, not its handle, which a new stream can get once the
    old one is destroyed; a stream whose ID the driver cannot report is refused
    in the collective step."""
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import die_id

    phases, checked, kernel = [], [], []
    fail = [True]
    ws = object.__new__(block_scaled.Sm107BlockScaledSymmBuffer)
    ws._agreed_streams = set()
    ws._process_group = None
    ws._tuning_state = SimpleNamespace(graph_captured=False)
    ws.config = SimpleNamespace(
        die_aware="on", world_size=2, reduce_topk_in_kernel=True
    )
    ws.output_activation = torch.zeros(1)
    ws._compiled = None

    def prepare(l1, l2, *, output=None):
        if ws._compiled is None:
            if fail[0]:
                raise RuntimeError("compile failed")
            ws._compiled = lambda **kwargs: kernel.append(kwargs)
        ws._launch_kwargs = {}

    def prepare_local(fn, world_size, group, *, phase):
        phases.append(phase)
        fn()

    stream = SimpleNamespace(cuda_stream=7)
    ids = {7: 70}
    monkeypatch.setattr(die_id, "stream_id", ids.get)
    ws.prepare = prepare
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(comm, "prepare_local", prepare_local)
    monkeypatch.setattr(
        block_scaled.Sm107BlockScaledSymmBuffer,
        "_require_whole_device",
        staticmethod(checked.append),
    )
    with pytest.raises(RuntimeError, match="compile failed"):
        ws.launch(None, None)
    assert len(phases) == 1 and "compile" in phases[0]
    assert not checked and not kernel and not ws._agreed_streams
    fail[0] = False
    ws.launch(None, None)
    assert len(phases) == 2 and checked == [stream] and len(kernel) == 1
    ws.launch(None, None)
    assert len(phases) == 2 and checked == [stream] and len(kernel) == 2
    # a new stream with the destroyed one's handle: agreed on again
    ids[7] = 71
    ws.launch(None, None)
    assert len(phases) == 3 and checked == [stream] * 2 and len(kernel) == 3
    ws.launch(None, None)
    assert len(phases) == 3 and len(kernel) == 4
    # no ID: refused in the collective step, before the kernel
    ids.clear()
    with pytest.raises(RuntimeError, match="cannot report"):
        ws.launch(None, None)
    assert len(phases) == 4 and len(kernel) == 4 and ws._agreed_streams == {70, 71}
