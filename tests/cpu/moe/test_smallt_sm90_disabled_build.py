"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""Availability of the specialized SM90 small-T dsfp8 MoE backend, CPU side.

The backend is unavailable without being broken in two cases: the kill
switch is set, or JIT compilation is disabled and the module is not in the
prebuilt cache. Both are reported by the runner's support check, where
nothing is compiled: ``MoELayer`` records the reason and selects among the
remaining candidates, and a layer that names only this backend raises. A
build that fails is different: it fails layer construction, for this backend
and for every other one, and every candidate in the cross-backend shootout
is timed under a CUDA graph.

The SM90 device probes, the compiler and the kernel launches are mocked, so
these tests run on any machine.
"""

from unittest.mock import Mock

import pytest
import torch

from flashinfer.fused_moe import SpecializedFp8BlockSmallTRunner

DISABLE_ENV = "FLASHINFER_SPECIALIZED_KERNEL_DISABLE"
DISABLE_ENV_LEGACY = "FLASHINFER_DISABLE_MOE_FP8_GROUPED_SMALLT_SM90"
E, K, H, I = 16, 9, 512, 256
DEFAULT_LIST = object()


def _inputs():
    return dict(
        input=torch.zeros((4, 128), dtype=torch.bfloat16),
        token_selected_experts=torch.zeros((4, 1), dtype=torch.int32),
        token_final_scales=torch.ones((4, 1)),
        fc1_expert_weights=torch.zeros((1, 256, 128), dtype=torch.float8_e4m3fn),
        fc2_expert_weights=torch.zeros((1, 128, 128), dtype=torch.float8_e4m3fn),
        output_dtype=torch.bfloat16,
        quant_scales=[torch.ones((1, 2, 1)), torch.ones((1, 1, 1))],
        output=None,
        flags={},
    )


@pytest.fixture
def sm90_env(monkeypatch):
    """Mock the SM90 device and toolkit probes, the stock CUTLASS module
    load and the specialized module's compiler. Returns the compiler mock
    (``generate``): ``generate.return_value.build_and_load`` is the build."""
    import flashinfer.fused_moe.smallt_sm90 as smallt
    import flashinfer.jit.moe_fp8_grouped_smallt_sm90 as recipe
    from flashinfer.fused_moe import CutlassFp8BlockRunner

    for env in (DISABLE_ENV, DISABLE_ENV_LEGACY, "FLASHINFER_DISABLE_JIT"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(
        "flashinfer.utils.get_compute_capability", lambda device: (9, 0)
    )
    monkeypatch.setattr(
        "flashinfer.fused_moe.layer.get_compute_capability", lambda device: (9, 0)
    )
    monkeypatch.setattr(
        "flashinfer.jit.cpp_ext.is_cuda_version_at_least", lambda version: True
    )

    def stock_build(self):
        self._inner = object()
        self._activation_params = {}

    monkeypatch.setattr(CutlassFp8BlockRunner, "_build", stock_build)
    # The specialized runner inherits from the stock one; its own _build is
    # the method under test and stays real.
    assert "_build" in vars(SpecializedFp8BlockSmallTRunner)
    generate = Mock()
    generate.return_value.build_and_load.return_value = Mock()
    monkeypatch.setattr(recipe, "gen_moe_fp8_grouped_smallt_sm90_module", generate)
    monkeypatch.setattr(smallt, "_module", None)
    monkeypatch.setattr(smallt, "_module_error", None)
    monkeypatch.setattr(smallt, "_counters", dict(smallt._counters))
    return generate


def _configs():
    from flashinfer.fused_moe import (
        CutlassFp8BlockConfig,
        SpecializedFp8BlockSmallTConfig,
    )

    return CutlassFp8BlockConfig, SpecializedFp8BlockSmallTConfig


def _layer(backends):
    """``backends=DEFAULT_LIST`` leaves ``MoEConfig.backend`` unset, so the
    layer uses the library's default candidate list."""
    from flashinfer.fused_moe import MoELayer
    from flashinfer.fused_moe.api import (
        BackendOptions,
        ExecutionConfig,
        ExpertConfig,
        MoEConfig,
        QuantConfig,
        QuantFormat,
        RoutingConfig,
        SwiGLU,
    )

    kwargs = {} if backends is DEFAULT_LIST else {"backend": BackendOptions(backends)}
    config = MoEConfig(
        routing=RoutingConfig(num_experts=E, top_k=K),
        quant=QuantConfig(
            weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8
        ),
        experts=ExpertConfig(intermediate_size=I),
        activation=SwiGLU(),
        execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=64),
        **kwargs,
    )
    return MoELayer(config, device=torch.device("cuda", 0))


def _keys(layer):
    return [r.backend_key for r in layer.runners]


# ---------------------------------------------------------------------------
# Unavailable, not broken: reported by the support check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("env", [DISABLE_ENV, DISABLE_ENV_LEGACY])
def test_kill_switch_rejects_candidate_with_reason(sm90_env, monkeypatch, env):
    from flashinfer.fused_moe.layer import NoEligibleBackend

    Stock, SmallT = _configs()
    monkeypatch.setenv(env, "1")
    # Declined with a reason; the stock backend serves, under an explicit
    # pair and under the default candidate list.
    assert _keys(_layer((SmallT(), Stock()))) == ["cutlass_fp8_block"]
    assert _keys(_layer(DEFAULT_LIST)) == ["cutlass_fp8_block"]
    # An explicit request for this backend alone raises, naming the switch.
    with pytest.raises(NoEligibleBackend, match=DISABLE_ENV):
        _layer((SmallT(),))
    # Nothing was compiled.
    sm90_env.assert_not_called()


def test_jit_disabled_without_prebuilt_module_is_a_rejection(sm90_env, monkeypatch):
    import flashinfer.fused_moe.smallt_sm90 as smallt
    from flashinfer.fused_moe.layer import NoEligibleBackend
    from flashinfer.jit.core import MissingJITCacheError

    Stock, SmallT = _configs()
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    sm90_env.return_value.build_and_load.side_effect = MissingJITCacheError(
        "module not in the JIT cache"
    )
    assert _keys(_layer((SmallT(), Stock()))) == ["cutlass_fp8_block"]
    assert _keys(_layer(DEFAULT_LIST)) == ["cutlass_fp8_block"]
    with pytest.raises(NoEligibleBackend, match="FLASHINFER_DISABLE_JIT"):
        _layer((SmallT(),))
    # The probe is not a build failure and is not remembered as one.
    assert smallt._module is None and smallt._module_error is None
    assert smallt._counters["build_failed"] == 0


def test_jit_disabled_with_prebuilt_module_is_available(sm90_env, monkeypatch):
    Stock, SmallT = _configs()
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    assert _keys(_layer((SmallT(), Stock()))) == [
        "specialized_fp8_block_smallt",
        "cutlass_fp8_block",
    ]
    sm90_env.return_value.build_and_load.assert_called_once_with()


def test_support_check_rejection_still_continues(sm90_env, monkeypatch):
    from flashinfer.fused_moe import CutlassFp8BlockRunner

    Stock, SmallT = _configs()
    stock_check = CutlassFp8BlockRunner._check_support

    def unsupported(self):
        if type(self) is CutlassFp8BlockRunner:
            raise NotImplementedError("not supported here")
        stock_check(self)

    monkeypatch.setattr(CutlassFp8BlockRunner, "_check_support", unsupported)
    assert _keys(_layer((Stock(), SmallT()))) == ["specialized_fp8_block_smallt"]


def test_kill_switch_after_construction_declines_each_call(sm90_env, monkeypatch):
    """The switch is also read per call: a runner built while it was clear
    declines while it is set, and the stock backend stays eligible."""
    from types import SimpleNamespace

    Stock, SmallT = _configs()
    layer = _layer((SmallT(), Stock()))
    smallt_runner, stock_runner = layer.runners
    monkeypatch.setattr(stock_runner, "accepts", lambda act, weights: True)
    hidden = torch.empty((4, H), dtype=torch.bfloat16)
    act = SimpleNamespace(
        num_tokens=4,
        routing_input_mode=smallt_runner.supported_routing_modes[0],
        hidden_states_q=hidden,
    )
    view = {
        "fc1_expert_weights": torch.empty(32, dtype=torch.float8_e4m3fn),
        "fc2_expert_weights": torch.empty(32, dtype=torch.float8_e4m3fn),
    }
    weights = SimpleNamespace(native_views={"cutlass_fp8_block": view})
    assert layer._eligible_runners(act, weights) == (0, 1)
    monkeypatch.setenv(DISABLE_ENV, "1")
    assert layer._eligible_runners(act, weights) == (1,)
    monkeypatch.delenv(DISABLE_ENV)
    assert layer._eligible_runners(act, weights) == (0, 1)
    sm90_env.return_value.build_and_load.assert_called_once_with()


# ---------------------------------------------------------------------------
# Broken: a failed build fails layer construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("error", [RuntimeError, ValueError, OSError])
@pytest.mark.parametrize("default_list", [False, True])
def test_specialized_build_failure_propagates(
    sm90_env, monkeypatch, error, default_list
):
    """The exception types that reject a candidate during the support check
    do not reject it when they come from the build, with the stock backend
    configured next to it or not."""
    import flashinfer.fused_moe.smallt_sm90 as smallt
    from flashinfer.fused_moe.layer import NoEligibleBackend

    Stock, SmallT = _configs()
    sm90_env.return_value.build_and_load.side_effect = error(
        "ninja exited with status 1"
    )
    backends = DEFAULT_LIST if default_list else (Stock(), SmallT())
    with pytest.raises(error, match="ninja exited with status 1") as excinfo:
        _layer(backends)
    assert not isinstance(excinfo.value, NoEligibleBackend)
    # Not cached as a decline: the next construction builds again.
    assert smallt._module is None and smallt._module_error is None
    sm90_env.return_value.build_and_load.side_effect = None
    assert "specialized_fp8_block_smallt" in _keys(_layer(backends))


@pytest.mark.parametrize("error", [RuntimeError, ValueError, OSError])
def test_any_backend_build_failure_propagates(sm90_env, monkeypatch, error):
    """Shared behavior, checked on the stock runner: this backend's presence
    in the candidate list does not turn another backend's failed build into
    a rejection."""
    from flashinfer.fused_moe import CutlassFp8BlockRunner
    from flashinfer.fused_moe.layer import NoEligibleBackend

    Stock, SmallT = _configs()

    def broken_build(self):
        raise error("compiler failed")

    monkeypatch.setattr(CutlassFp8BlockRunner, "_build", broken_build)
    for backends in ((SmallT(), Stock()), DEFAULT_LIST):
        with pytest.raises(error, match="compiler failed") as excinfo:
            _layer(backends)
        assert not isinstance(excinfo.value, NoEligibleBackend)


# ---------------------------------------------------------------------------
# Shootout timing
# ---------------------------------------------------------------------------


def test_every_candidate_is_timed_under_a_cuda_graph(sm90_env, monkeypatch):
    """No candidate changes how the others are measured: with the
    specialized runner in the shootout, every candidate is still timed
    under a CUDA graph, and the faster one wins."""
    from types import SimpleNamespace

    import flashinfer.testing.utils as testing_utils

    Stock, SmallT = _configs()
    layer = _layer((Stock(), SmallT()))
    ran = []
    out = torch.zeros((4, H), dtype=torch.bfloat16)
    for runner in layer.runners:
        monkeypatch.setattr(runner, "accepts", lambda act, weights: True)
        monkeypatch.setattr(runner, "pack_inputs", lambda act, weights: [out])
        monkeypatch.setattr(
            runner,
            "forward",
            lambda inputs, key=runner.backend_key, **kwargs: ran.append(key) or out,
        )
    monkeypatch.setattr(
        layer.tuner, "choose_one", lambda *, runners, **_: (runners[0], -1)
    )
    timed = []

    def fake_bench(fn, **kwargs):
        ran.clear()
        fn()
        timed.append((ran[-1], kwargs["use_cuda_graph"]))
        return [0.5 if ran[-1] == "specialized_fp8_block_smallt" else 1.0]

    monkeypatch.setattr(testing_utils, "bench_gpu_time", fake_bench)
    act = SimpleNamespace(
        num_tokens=4,
        hidden_states_q=torch.empty((4, H), dtype=torch.float8_e4m3fn),
        routing_input_mode=layer.runners[0].supported_routing_modes[0],
        zero_rows_without_local_expert=False,
    )
    layer(act, SimpleNamespace(native_views={}))
    assert timed == [
        ("cutlass_fp8_block", True),
        ("specialized_fp8_block_smallt", True),
    ]
    assert layer.winner_backend == "specialized_fp8_block_smallt"


def test_specialized_runner_has_no_timing_opt_out():
    assert not hasattr(SpecializedFp8BlockSmallTRunner, "supports_graph_capture_timing")


# ---------------------------------------------------------------------------
# Flat dispatch: kill switch, capture and alignment guards
# ---------------------------------------------------------------------------


def test_dispatch_kill_switch_and_cold_capture_do_not_compile(monkeypatch):
    # CPU unit boundary: the real dispatch and module cache, with device
    # eligibility and native code stubbed.
    from contextlib import nullcontext

    import flashinfer.fused_moe.smallt_sm90 as smallt
    import flashinfer.jit.moe_fp8_grouped_smallt_sm90 as recipe

    monkeypatch.delenv(DISABLE_ENV_LEGACY, raising=False)
    monkeypatch.setattr(smallt, "_announced", False)
    monkeypatch.setattr(smallt, "_counters", dict(smallt._counters))
    monkeypatch.setattr(smallt, "_fallback_reasons", {})
    monkeypatch.setattr(smallt, "_backend_dispatches", dict(smallt._backend_dispatches))
    native = Mock()
    native.plan_workspace_bytes.return_value = 64
    generate = Mock()
    generate.return_value.build_and_load.return_value = native
    monkeypatch.setattr(recipe, "gen_moe_fp8_grouped_smallt_sm90_module", generate)
    monkeypatch.setattr(smallt, "_module", None)
    monkeypatch.setattr(smallt, "_module_error", None)
    monkeypatch.setattr(smallt, "_eligibility", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    capturing = False
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)

    monkeypatch.setenv(DISABLE_ENV, "1")
    args = _inputs()
    assert smallt._moe_smallt_sm90_dispatch(**args) is None
    generate.assert_not_called()
    assert smallt._module is None

    monkeypatch.delenv(DISABLE_ENV)
    capturing = True
    assert smallt._moe_smallt_sm90_dispatch(**args) is None
    generate.assert_not_called()
    capturing = False
    assert smallt._moe_smallt_sm90_dispatch(**args) is not None
    monkeypatch.setenv(DISABLE_ENV, "1")
    assert smallt._moe_smallt_sm90_dispatch(**args) is None
    monkeypatch.delenv(DISABLE_ENV)
    assert smallt._moe_smallt_sm90_dispatch(**args) is not None
    generate.assert_called_once_with()
    generate.return_value.build_and_load.assert_called_once_with()
    assert native.run.call_count == 2


def test_cold_capture_query_uses_input_device(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    import flashinfer.fused_moe.smallt_sm90 as smallt

    monkeypatch.delenv(DISABLE_ENV, raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_MOE_FP8_GROUPED_SMALLT_SM90", raising=False)
    monkeypatch.setattr(smallt, "_module", None)
    monkeypatch.setattr(smallt, "_eligibility", lambda *args: None)
    monkeypatch.setattr(smallt, "_counters", dict(smallt._counters))
    monkeypatch.setattr(smallt, "_fallback_reasons", {})
    monkeypatch.setattr(smallt, "_backend_dispatches", dict(smallt._backend_dispatches))
    build = Mock(side_effect=AssertionError("must not compile during capture"))
    monkeypatch.setattr(smallt, "_get_module", build)
    current = [0]
    queried = []

    @contextmanager
    def device_guard(device):
        previous = current[0]
        current[0] = device.index
        try:
            yield
        finally:
            current[0] = previous

    def capturing():
        queried.append(current[0])
        return current[0] == 1

    monkeypatch.setattr(torch.cuda, "device", device_guard)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", capturing)
    args = _inputs()
    args["input"] = SimpleNamespace(device=torch.device("cuda:1"))
    assert smallt._moe_smallt_sm90_dispatch(**args) is None
    assert queried == [1] and current == [0]
    build.assert_not_called()


def test_alignment_excludes_misaligned_packs(monkeypatch):
    from types import SimpleNamespace

    from flashinfer.fused_moe import MoELayer
    import flashinfer.fused_moe.smallt_sm90 as smallt

    monkeypatch.delenv(DISABLE_ENV, raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_MOE_FP8_GROUPED_SMALLT_SM90", raising=False)
    monkeypatch.setattr(smallt, "_module", object())
    runner = object.__new__(SpecializedFp8BlockSmallTRunner)
    runner._band_geometry_ok = lambda t, h: True
    runner.pack_inputs = Mock(side_effect=AssertionError("eligibility must not repack"))
    hidden = torch.empty((4, 128), dtype=torch.bfloat16)
    offset = torch.empty(hidden.numel() + 1, dtype=hidden.dtype)[1:].view_as(hidden)
    assert hidden.data_ptr() % 16 == 0 and offset.data_ptr() % 16 == 2
    mode = runner.supported_routing_modes[0]
    act = SimpleNamespace(num_tokens=4, routing_input_mode=mode, hidden_states_q=hidden)
    bad = SimpleNamespace(num_tokens=4, routing_input_mode=mode, hidden_states_q=offset)
    view = {
        "fc1_expert_weights": torch.empty(32, dtype=torch.float8_e4m3fn),
        "fc2_expert_weights": torch.empty(32, dtype=torch.float8_e4m3fn),
    }
    weights = SimpleNamespace(native_views={"cutlass_fp8_block": view})
    stock = SimpleNamespace(
        backend_key="stock",
        supported_routing_modes=(mode,),
        accepts=lambda act, weights: True,
    )
    layer = object.__new__(MoELayer)
    layer.config = SimpleNamespace(execution=SimpleNamespace(tune_max_num_tokens=64))
    layer.runners = [runner, stock]
    assert layer._eligible_runners(bad, weights) == (1,)
    assert layer._eligible_runners(act, weights) == (0, 1)
    assert layer._eligible_runners(bad, weights) == (1,)
    for name in view:
        aligned = view[name]
        view[name] = torch.empty(33, dtype=aligned.dtype)[1:]
        assert layer._eligible_runners(act, weights) == (1,)
        view[name] = aligned
    assert layer._eligible_runners(act, weights) == (0, 1)
    aligned_offset = torch.empty(hidden.numel() + 8, dtype=hidden.dtype)[8:].view_as(
        hidden
    )
    assert aligned_offset.storage_offset() == 8 and aligned_offset.data_ptr() % 16 == 0
    act.hidden_states_q = aligned_offset
    assert layer._eligible_runners(act, weights) == (0, 1)
    runner.pack_inputs.assert_not_called()
