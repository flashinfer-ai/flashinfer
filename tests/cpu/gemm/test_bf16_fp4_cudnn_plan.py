# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for cuDNN BF16 x FP4 plan selection."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch


class _StubCudnnGraph:
    def __init__(self, plans):
        self._plans = plans
        self.calls = Mock()
        self.validate = self.calls.validate
        self.build_operation_graph = self.calls.build_operation_graph
        self.create_execution_plans = self.calls.create_execution_plans
        self.create_execution_plan = self.calls.create_execution_plan
        self.check_support = self.calls.check_support
        self.deselect_engines = self.calls.deselect_engines
        self.build_plans = self.calls.build_plans
        self.get_execution_plan_count = self.calls.get_execution_plan_count
        self.get_execution_plan_count.return_value = len(plans)

    def get_engine_and_knobs_at_index(self, index):
        engine_id, knobs, _ = self._plans[index]
        return engine_id, knobs

    def get_plan_name_at_index(self, index):
        return self._plans[index][2]


@pytest.mark.cpu_only
def test_cudnn_bf16_fp4_sm120_plan_preference_gate(monkeypatch):
    import flashinfer.gemm.gemm_bf16_fp4_cudnn as mod

    device = torch.device("cuda")
    backend_version = Mock()
    monkeypatch.setattr(
        mod, "cudnn", SimpleNamespace(backend_version=backend_version), raising=False
    )
    get_compute_capability = Mock(return_value=(12, 0))
    monkeypatch.setattr(mod, "get_compute_capability", get_compute_capability)
    prefer = mod._should_prefer_sm120_bf16_fp4_plan

    for version in (92400, 92700, 92800):
        backend_version.return_value = version
        for m, n in ((512, 4096), (256, 8192), (128, 14336), (128, 4096)):
            assert prefer(device, m, n), (version, m, n)

        for m, n in ((1, 4096), (16, 4096), (64, 8192)):
            assert not prefer(device, m, n), (version, m, n)
        for m, n in ((256, 1024), (512, 512), (128, 2048)):
            assert not prefer(device, m, n), (version, m, n)

    backend_version.return_value = 92301
    assert not prefer(device, 512, 4096)

    backend_version.return_value = 92800
    for capability in ((9, 0), (10, 0), (10, 3), (12, 1)):
        get_compute_capability.return_value = capability
        assert not prefer(device, 512, 4096), capability


@pytest.mark.cpu_only
def test_cudnn_bf16_fp4_sm120_plans_to_deselect():
    from flashinfer.gemm.gemm_bf16_fp4_cudnn import _sm120_plans_to_deselect

    sm80_tuned = (7, {24: 15}, "eng7_k24=15")
    sm80_tuned_alt = (7, {24: 2}, "eng7_k24=2")
    sm80_tuned_later = (7, {24: 22}, "eng7_k24=22")
    sm120_tuned = (10, {24: 11}, "eng10_k24=11")
    sm120_default = (10, {}, "eng10")
    sm80_default = (7, {}, "eng7")
    frost = (20400, None, "frost_gemm")
    colliding_name = (1, {24: 1}, "eng1")

    graph = _StubCudnnGraph(
        [
            sm80_tuned,
            sm80_tuned_alt,
            sm120_tuned,
            sm80_tuned_later,
            sm120_default,
            sm80_default,
        ]
    )
    assert _sm120_plans_to_deselect(graph) == ["eng7_k24=15", "eng7_k24=2"]

    for plans in (
        [sm120_tuned, sm80_tuned, sm120_default, sm80_default],
        [sm80_tuned, sm80_default],
        [frost, sm80_tuned, sm120_tuned, sm120_default],
        [sm80_tuned, frost, sm120_tuned, sm120_default],
        [colliding_name, sm120_tuned, sm120_default],
        [(7, {24: 1}, "eng7"), sm120_tuned, sm120_default, sm80_default],
    ):
        assert _sm120_plans_to_deselect(_StubCudnnGraph(plans)) == [], plans


@pytest.mark.cpu_only
def test_finalize_cudnn_graph_for_tactic_plans_to_deselect(monkeypatch):
    from flashinfer.gemm import gemm_base
    from flashinfer.gemm.gemm_bf16_fp4_cudnn import _sm120_plans_to_deselect

    policy = SimpleNamespace(HEURISTICS_CHOICE="HEURISTICS_CHOICE", ALL="ALL")
    monkeypatch.setattr(
        gemm_base,
        "cudnn",
        SimpleNamespace(build_plan_policy=policy, knob_type=int),
        raising=False,
    )
    check_capture = Mock()
    monkeypatch.setattr(
        gemm_base, "_check_cudnn_plan_build_not_capturing", check_capture
    )

    plans = [
        (7, {24: 3}, "eng7_k24=3"),
        (10, {24: 11}, "eng10_k24=11"),
        (10, {}, "eng10"),
    ]
    heur_modes = ["A", "FALLBACK"]
    create_plans = call.create_execution_plans(heur_modes)
    check_support = call.check_support()
    deselect_eng0_call = call.deselect_engines(["eng0"])
    inspect_and_deselect = [
        call.get_execution_plan_count(),
        call.deselect_engines(["eng7_k24=3"]),
    ]
    build_choice = call.build_plans(policy.HEURISTICS_CHOICE)
    for tactic, deselect_eng0, selector, expected_calls in (
        (
            -1,
            False,
            _sm120_plans_to_deselect,
            [create_plans, check_support, *inspect_and_deselect, build_choice],
        ),
        (
            0,
            False,
            _sm120_plans_to_deselect,
            [create_plans, check_support, call.build_plans(policy.ALL)],
        ),
        (
            (10, ((24, 11),)),
            False,
            _sm120_plans_to_deselect,
            [
                call.create_execution_plan(10, {24: 11}),
                check_support,
                call.build_plans(),
            ],
        ),
        (
            -1,
            True,
            _sm120_plans_to_deselect,
            [
                create_plans,
                deselect_eng0_call,
                check_support,
                *inspect_and_deselect,
                build_choice,
            ],
        ),
        (
            -1,
            True,
            None,
            [create_plans, deselect_eng0_call, check_support, build_choice],
        ),
        (-1, False, None, [create_plans, check_support, build_choice]),
    ):
        graph = _StubCudnnGraph(plans)
        check_capture.reset_mock()
        gemm_base._finalize_cudnn_graph_for_tactic(
            graph,
            tactic,
            heur_modes,
            deselect_eng0=deselect_eng0,
            plans_to_deselect=selector,
        )
        check_capture.assert_called_once_with("GEMM")
        assert graph.calls.mock_calls == [
            call.validate(),
            call.build_operation_graph(),
            *expected_calls,
        ], (tactic, deselect_eng0, selector)
