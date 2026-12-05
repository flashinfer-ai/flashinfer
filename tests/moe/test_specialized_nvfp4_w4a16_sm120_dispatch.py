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

"""Dispatch-logic tests for the specialized SM120 NVFP4-W4A16 MoE backend.

The kernels' sole public home is the unified MoE API: these tests exercise
the guard (:func:`specialized_support_reasons`), the unified
``SpecializedW4A16Runner`` (direct module dispatch, allowlist eligibility,
kill switch, capture guard, no-fallback honesty), default-list visibility,
and the NEGATIVE CONTROLS for the removed facade hook (``b12x_fused_moe`` /
``B12xMoEWrapper`` carry no ``backend`` kwarg and never reach the
specialized kernels).

The kernel launches and the stock SM12x machinery are monkeypatched, and the
SM120 device/toolkit probes are mocked, so everything here runs CPU-side on
any machine (no GPU, no CuTe DSL, no sm120 silicon). Numeric correctness and
real-silicon reachability live in ``test_specialized_nvfp4_w4a16_sm120.py``.
"""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from flashinfer.fused_moe import specialized_moe_nvfp4_w4a16_sm120 as spec

E, TOPK, H, I = 128, 6, 2688, 1856
DISPATCH_PKG = "flashinfer.fused_moe.cute_dsl.blackwell_sm12x"


# ---------------------------------------------------------------------------
# Environment mocks
# ---------------------------------------------------------------------------


@pytest.fixture
def record():
    return {"spec_calls": 0, "stock_calls": 0}


@pytest.fixture
def sm120_env(monkeypatch, record):
    """Mock the SM120 device/toolkit probes and the kernel launches.

    The specialized guard's own logic (allowlist, layout, kill switch,
    never-swap) stays real; only what needs silicon or the CuTe-DSL stack is
    replaced.
    """
    # --- SM120 device + CUDA >= 13.2 toolkit probes
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: (12, 0)
    )
    monkeypatch.setattr(
        "flashinfer.jit.cpp_ext.get_cuda_version",
        lambda: SimpleNamespace(major=13, minor=2),
    )
    # Unified-runner environment probes (resolved at call time).
    monkeypatch.setattr(
        "flashinfer.utils.get_compute_capability", lambda device: (12, 0)
    )
    monkeypatch.setattr(
        "flashinfer.fused_moe.layer.get_compute_capability", lambda device: (12, 0)
    )
    monkeypatch.setattr("flashinfer.cute_dsl.is_cute_dsl_available", lambda: True)
    # Without the CuTe-DSL package installed, fused_moe.cute_dsl's __init__
    # does not re-export B12xMoEWrapper (evaluated at package import); bind
    # it so B12xW4A16Runner._build's `from .cute_dsl import B12xMoEWrapper`
    # resolves. A no-op rebinding in a full environment.
    import flashinfer.fused_moe.cute_dsl as _fm_cute_dsl
    from flashinfer.fused_moe.cute_dsl.b12x_moe import B12xMoEWrapper

    monkeypatch.setattr(_fm_cute_dsl, "B12xMoEWrapper", B12xMoEWrapper, raising=False)

    # --- specialized backend: fake the JIT module and the kernel launch
    from functools import cache

    monkeypatch.setattr(spec, "_module", cache(lambda: object()))
    monkeypatch.setattr(spec, "_warmed", {})
    monkeypatch.setattr(spec, "_is_capturing", lambda device: False)

    def fake_specialized(x, w1, w1_sf, w1_alpha, w2, w2_sf, w2_alpha, ids, tw, output):
        record["spec_calls"] += 1
        output.fill_(7.0)
        return output

    monkeypatch.setattr(spec, "run_specialized_moe_nvfp4_w4a16", fake_specialized)

    # --- stock SM12x machinery: a stub module (the real one needs the CUDA
    # python bindings and CuTe DSL). All call sites import it lazily, so a
    # sys.modules override intercepts them.
    stub = types.ModuleType(f"{DISPATCH_PKG}.moe_dispatch")

    def _normalize_quant_mode(quant_mode, activation_precision):
        if quant_mode is not None:
            return "nvfp4" if quant_mode == "w4a4" else quant_mode
        return "nvfp4" if activation_precision == "fp4" else "w4a16"

    def launch_sm120_moe(**kwargs):
        record["stock_calls"] += 1
        return kwargs["scatter_output"]

    stub._normalize_quant_mode = _normalize_quant_mode
    stub._activation_precision_from_quant_mode = lambda quant_mode: (
        "bf16" if quant_mode == "w4a16" else "fp4"
    )
    stub._validate_w4a4_dimensions = lambda *args, **kwargs: None
    stub.launch_sm120_moe = launch_sm120_moe
    stub.allocate_sm120_moe_workspace = lambda **kwargs: object()
    stub.select_sm120_moe_backend = lambda **kwargs: "static"
    stub._prepare_weight_views = lambda **kwargs: None
    stub._get_static_compact_cutover_pairs = lambda **kwargs: 0
    pkg = types.ModuleType(DISPATCH_PKG)
    pkg.moe_dispatch = stub
    monkeypatch.setitem(sys.modules, DISPATCH_PKG, pkg)
    monkeypatch.setitem(sys.modules, f"{DISPATCH_PKG}.moe_dispatch", stub)
    return record


@pytest.fixture(scope="module")
def weights():
    """Contract-shaped CPU weight views (contents never read: launches are
    mocked, only the guard's shape/dtype/layout checks consume these)."""
    return {
        "w1_weight": torch.empty(E, I, H // 2, dtype=torch.uint8),
        "w1_weight_sf": torch.empty(E, I, H // 16, dtype=torch.float8_e4m3fn),
        "w1_alpha": torch.ones(E, dtype=torch.float32),
        "w2_weight": torch.empty(E, H, I // 2, dtype=torch.uint8),
        "w2_weight_sf": torch.empty(E, H, I // 16, dtype=torch.float8_e4m3fn),
        "w2_alpha": torch.ones(E, dtype=torch.float32),
    }


def _activations(t):
    x = torch.zeros(t, H, dtype=torch.bfloat16)
    ids = torch.zeros(t, TOPK, dtype=torch.int32)
    tw = torch.full((t, TOPK), 1.0 / TOPK, dtype=torch.float32)
    return x, ids, tw


# ---------------------------------------------------------------------------
# The guard (specialized_support_reasons)
# ---------------------------------------------------------------------------


class TestGuard:
    def _reasons(self, t, weights, **overrides):
        x, ids, tw = _activations(t)
        kwargs = dict(
            w1_alpha=weights["w1_alpha"],
            w2_alpha=weights["w2_alpha"],
            output=torch.empty(t, H, dtype=torch.bfloat16),
            activation="relu2",
            quant_mode="w4a16",
            source_format="modelopt",
        )
        kwargs.update(overrides)
        return spec.specialized_support_reasons(
            x,
            weights["w1_weight"],
            weights["w1_weight_sf"],
            weights["w2_weight"],
            weights["w2_weight_sf"],
            ids,
            tw,
            E,
            TOPK,
            **kwargs,
        )

    def test_on_allowlist_supported(self, sm120_env, weights):
        ok, reasons = self._reasons(16, weights)
        assert ok and not reasons

    @pytest.mark.parametrize("minor", [0, 1])
    def test_unsupported_toolkit_declines_before_build(
        self, sm120_env, weights, monkeypatch, minor
    ):
        monkeypatch.setattr(
            "flashinfer.jit.cpp_ext.get_cuda_version",
            lambda: SimpleNamespace(major=13, minor=minor),
        )
        ok, reasons = self._reasons(16, weights)
        assert not ok and f"cuda_version:13.{minor}" in reasons
        assert sm120_env["spec_calls"] == 0

    def test_off_allowlist_token_count(self, sm120_env, weights):
        ok, reasons = self._reasons(8, weights)
        assert not ok
        assert any(r.startswith("token_count") for r in reasons)

    def test_kill_switch(self, sm120_env, weights, monkeypatch):
        monkeypatch.setenv(spec.ENV_DISABLE, "1")
        ok, reasons = self._reasons(16, weights)
        assert not ok and "kill_switch" in reasons

    def test_missing_alpha(self, sm120_env, weights):
        ok, reasons = self._reasons(16, weights, w1_alpha=None)
        assert not ok and "w1_alpha_missing" in reasons

    def test_runs_under_autotune_tuning_mode(self, sm120_env, weights, monkeypatch):
        """The guard has no autotune bail: the unified runner is a
        first-class autotune candidate, so the specialized kernels are what
        the shootout times."""
        from flashinfer.autotuner import AutoTuner

        monkeypatch.setattr(AutoTuner.get(), "is_tuning_mode", True)
        ok, reasons = self._reasons(16, weights)
        assert ok and not reasons


# ---------------------------------------------------------------------------
# Facade negative controls: the kernels are NOT a b12x backend
# ---------------------------------------------------------------------------


def _make_wrapper(**overrides):
    from flashinfer.fused_moe.cute_dsl.b12x_moe import B12xMoEWrapper

    kwargs = dict(
        num_experts=E,
        top_k=TOPK,
        hidden_size=H,
        intermediate_size=I,
        device="cpu",
        activation="relu2",
        quant_mode="w4a16",
    )
    kwargs.update(overrides)
    return B12xMoEWrapper(**kwargs)


def _run_wrapper(wrapper, weights, t):
    x, ids, tw = _activations(t)
    return wrapper.run(
        x,
        weights["w1_weight"],
        weights["w1_weight_sf"],
        weights["w2_weight"],
        weights["w2_weight_sf"],
        ids,
        tw,
        w1_alpha=weights["w1_alpha"],
        w2_alpha=weights["w2_alpha"],
    )


class TestFacadeNegativeControls:
    def test_no_backend_kwarg_on_the_b12x_entry_points(self):
        """The specialized kernels are not b12x kernels, so the vendor entry
        points carry no backend kwarg and no re-exported BACKENDS tuple."""
        import inspect

        from flashinfer.fused_moe.cute_dsl import b12x_moe

        assert "backend" not in inspect.signature(b12x_moe.b12x_fused_moe).parameters
        assert (
            "backend"
            not in inspect.signature(b12x_moe.B12xMoEWrapper.__init__).parameters
        )
        assert not hasattr(b12x_moe, "BACKENDS")
        assert not hasattr(spec, "BACKENDS")
        assert not hasattr(spec, "maybe_run_specialized")

    def test_wrapper_never_reaches_the_specialized_kernels(self, sm120_env, weights):
        """Even on an allowlisted shape, the b12x wrapper is the stock
        path, period."""
        _run_wrapper(_make_wrapper(), weights, 16)
        assert sm120_env["spec_calls"] == 0
        assert sm120_env["stock_calls"] == 1


# ---------------------------------------------------------------------------
# Unified MoELayer surface: the kernels' public home
# ---------------------------------------------------------------------------


DEFAULT_LIST = "default"


def _moe_config(t, backends=None, top_k=TOPK):
    """``backends=DEFAULT_LIST`` leaves ``MoEConfig.backend`` unset, so the
    layer uses the library's default candidate list."""
    from flashinfer.fused_moe import B12xW4A16Config
    from flashinfer.fused_moe.api import (
        BackendOptions,
        ExecutionConfig,
        ExpertConfig,
        MoEConfig,
        QuantConfig,
        QuantFormat,
        ReLU2,
        RoutingConfig,
    )

    if backends is None:
        backends = (B12xW4A16Config(),)
    kwargs = {} if backends == DEFAULT_LIST else {"backend": BackendOptions(backends)}
    return MoEConfig(
        routing=RoutingConfig(num_experts=E, top_k=top_k),
        quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=I, local_num_experts=E),
        activation=ReLU2(),
        execution=ExecutionConfig(tune_max_num_tokens=t),
        **kwargs,
    )


def _make_layer_and_packs(weights, t, backends=None, winner_key=None):
    from flashinfer.fused_moe import (
        MoEActivationPack,
        MoELayer,
        MoEWeightPack,
    )

    layer = MoELayer(_moe_config(t, backends), device=torch.device("cpu"))
    if winner_key is None:
        # First eligible candidate, without the GPU timing shootout.
        layer._select_winner = lambda act, packs, runners: (runners[0], -1)
    else:
        winner = next(r for r in layer.runners if r.backend_key == winner_key)
        layer._select_winner = lambda *_, **__: (winner, -1)

    weight_pack = MoEWeightPack()
    # The two views carry DIFFERENT layouts (stock: swizzled 128-row-padded
    # scales; specialized: row-major unpadded) and neither aliases the
    # other, so each candidate gets its own registration. The mocked
    # contract-shaped tensors satisfy the specialized runner's metadata
    # check, which is all these CPU tests consume.
    weight_pack.prepare_for("b12x_w4a16", weights)
    weight_pack.prepare_for("specialized_w4a16", weights)
    x, ids, tw = _activations(t)
    act_pack = MoEActivationPack(
        hidden_states_q=x,
        hidden_states_scale=None,
        topk_ids=ids,
        topk_weights=tw,
    )
    return layer, act_pack, weight_pack


def _specialized_configs():
    from flashinfer.fused_moe import B12xW4A16Config, SpecializedW4A16Config

    return B12xW4A16Config, SpecializedW4A16Config


class TestUnifiedSurface:
    def test_default_visible(self):
        from flashinfer.fused_moe.api import _DEFAULT_BACKEND

        _, SpecializedW4A16Config = _specialized_configs()
        assert any(isinstance(c, SpecializedW4A16Config) for c in _DEFAULT_BACKEND)
        assert any(
            isinstance(c, SpecializedW4A16Config)
            for c in _DEFAULT_BACKEND.valid_for(120)
        )
        for arch in (90, 100, 103, 121):
            assert not any(
                isinstance(c, SpecializedW4A16Config)
                for c in _DEFAULT_BACKEND.valid_for(arch)
            )

    def test_default_list_carries_the_stock_candidate(self):
        """The stock candidate is what can serve token counts off the
        specialized allowlist, so it must be in the default list on SM120."""
        from flashinfer.fused_moe.api import _DEFAULT_BACKEND

        B12xW4A16Config, _ = _specialized_configs()
        for arch in (120, 121):
            assert any(
                isinstance(c, B12xW4A16Config) for c in _DEFAULT_BACKEND.valid_for(arch)
            )

    def test_default_list_layer_builds_both_candidates(self, sm120_env, weights):
        layer, _, _ = _make_layer_and_packs(weights, 16, backends=DEFAULT_LIST)
        keys = [r.backend_key for r in layer.runners]
        assert "specialized_w4a16" in keys and "b12x_w4a16" in keys

    @pytest.mark.parametrize("t", [8, 128, 512, 2048])
    def test_default_list_off_allowlist_served_by_stock_view(
        self, sm120_env, weights, t
    ):
        """Default list, pack carrying BOTH prepared views: an off-allowlist
        token count is served by the stock backend, never the specialized
        kernels."""
        layer, act_pack, weight_pack = _make_layer_and_packs(
            weights, t, backends=DEFAULT_LIST
        )
        eligible = layer._eligible_runners(act_pack, weight_pack)
        assert [layer.runners[i].backend_key for i in eligible] == ["b12x_w4a16"]
        layer(act_pack, weight_pack)
        assert layer.winner_backend == "b12x_w4a16"
        assert sm120_env["spec_calls"] == 0
        assert sm120_env["stock_calls"] == 1

    @pytest.mark.parametrize("t", [8, 128, 512, 2048])
    def test_default_list_off_allowlist_refuses_without_stock_view(
        self, sm120_env, weights, t
    ):
        """Default list, pack carrying ONLY the specialized view: adding the
        stock candidate to the list is not enough, its own view must be
        prepared too. The call raises; no kernel of any backend runs."""
        layer, act_pack, weight_pack = _make_layer_and_packs(
            weights, t, backends=DEFAULT_LIST
        )
        del weight_pack.native_views["b12x_w4a16"]
        with pytest.raises(NotImplementedError, match="routing_input_mode"):
            layer(act_pack, weight_pack)
        assert sm120_env["spec_calls"] == 0
        assert sm120_env["stock_calls"] == 0

    def test_default_list_on_allowlist_specialized_view_only(self, sm120_env, weights):
        layer, act_pack, weight_pack = _make_layer_and_packs(
            weights, 16, backends=DEFAULT_LIST
        )
        del weight_pack.native_views["b12x_w4a16"]
        layer(act_pack, weight_pack)
        assert layer.winner_backend == "specialized_w4a16"
        assert sm120_env["spec_calls"] == 1
        assert sm120_env["stock_calls"] == 0

    def test_both_candidates_constructed(self, sm120_env, weights):
        B12xW4A16Config, SpecializedW4A16Config = _specialized_configs()
        layer, _, _ = _make_layer_and_packs(
            weights, 16, backends=(B12xW4A16Config(), SpecializedW4A16Config())
        )
        assert [r.backend_key for r in layer.runners] == [
            "b12x_w4a16",
            "specialized_w4a16",
        ]

    @pytest.mark.parametrize("minor", [0, 1])
    def test_unsupported_toolkit_keeps_stock_candidate(
        self, sm120_env, weights, monkeypatch, minor
    ):
        monkeypatch.setattr(
            "flashinfer.jit.cpp_ext.get_cuda_version",
            lambda: SimpleNamespace(major=13, minor=minor),
        )
        B12xW4A16Config, SpecializedW4A16Config = _specialized_configs()
        layer, act_pack, weight_pack = _make_layer_and_packs(
            weights, 16, backends=(B12xW4A16Config(), SpecializedW4A16Config())
        )
        assert [r.backend_key for r in layer.runners] == ["b12x_w4a16"]
        layer(act_pack, weight_pack)
        assert sm120_env["spec_calls"] == 0
        assert sm120_env["stock_calls"] == 1

    def test_specialized_runner_dispatches_its_own_module(self, sm120_env, weights):
        """The runner calls the kernels' own module directly, served by its
        own ``specialized_w4a16`` weight view (the stock swizzled view is a
        different layout and is not an alias)."""
        B12xW4A16Config, SpecializedW4A16Config = _specialized_configs()
        layer, act_pack, weight_pack = _make_layer_and_packs(
            weights,
            16,
            backends=(B12xW4A16Config(), SpecializedW4A16Config()),
            winner_key="specialized_w4a16",
        )
        before = spec.dispatch_stats.get("specialized", 0)
        out = layer(act_pack, weight_pack)
        assert sm120_env["spec_calls"] == 1
        assert sm120_env["stock_calls"] == 0
        assert spec.dispatch_stats.get("specialized", 0) == before + 1
        assert bool((out == 7.0).all())
        assert layer.winner_backend == "specialized_w4a16"

    def test_runs_under_autotune_tuning_mode(self, sm120_env, weights, monkeypatch):
        """First-class candidacy: the specialized kernel is what runs while
        the autotuner times this runner (no bail, no tuner-state games)."""
        from flashinfer.autotuner import AutoTuner

        _, SpecializedW4A16Config = _specialized_configs()
        monkeypatch.setattr(AutoTuner.get(), "is_tuning_mode", True)
        layer, act_pack, weight_pack = _make_layer_and_packs(
            weights, 16, backends=(SpecializedW4A16Config(),)
        )
        runner = layer.runners[0]
        out = runner.forward(runner.pack_inputs(act_pack, weight_pack))
        assert sm120_env["spec_calls"] == 1
        assert bool((out == 7.0).all())

    def test_off_allowlist_declined_and_stock_serves(self, sm120_env, weights):
        """Out-of-allowlist token counts are declined at eligibility time:
        auto routes them to the stock b12x backend (negative control for
        the removed in-runner torch fallback — nothing serves through the
        specialized runner)."""
        B12xW4A16Config, SpecializedW4A16Config = _specialized_configs()
        layer, act_pack, weight_pack = _make_layer_and_packs(
            weights, 8, backends=(B12xW4A16Config(), SpecializedW4A16Config())
        )
        eligible = layer._eligible_runners(act_pack, weight_pack)
        assert [layer.runners[i].backend_key for i in eligible] == ["b12x_w4a16"]
        layer(act_pack, weight_pack)
        assert sm120_env["spec_calls"] == 0
        assert sm120_env["stock_calls"] == 1

    def test_off_allowlist_specialized_only_layer_refuses(self, sm120_env, weights):
        """A specialized-only layer refuses an out-of-allowlist call rather
        than serving it with a different kernel."""
        _, SpecializedW4A16Config = _specialized_configs()
        layer, act_pack, weight_pack = _make_layer_and_packs(
            weights, 8, backends=(SpecializedW4A16Config(),)
        )
        with pytest.raises(NotImplementedError, match="routing_input_mode"):
            layer(act_pack, weight_pack)
        assert sm120_env["spec_calls"] == 0

    def test_declined_accepted_call_raises_instead_of_fallback(
        self, sm120_env, weights, monkeypatch
    ):
        """A call-time guard refusal after acceptance raises: the runner
        never serves a call with another kernel (no torch fallback)."""
        _, SpecializedW4A16Config = _specialized_configs()
        layer, act_pack, weight_pack = _make_layer_and_packs(
            weights, 16, backends=(SpecializedW4A16Config(),)
        )
        runner = layer.runners[0]
        packed = runner.pack_inputs(act_pack, weight_pack)
        monkeypatch.setattr(
            spec,
            "specialized_support_reasons",
            lambda *a, **k: (False, ["token_count:16"]),
        )
        with pytest.raises(RuntimeError, match="declined an accepted call"):
            runner.forward(packed)
        assert sm120_env["spec_calls"] == 0

    def test_capture_guard_raises_instead_of_capturing_fallback(
        self, sm120_env, weights, monkeypatch
    ):
        _, SpecializedW4A16Config = _specialized_configs()
        layer, act_pack, weight_pack = _make_layer_and_packs(
            weights, 16, backends=(SpecializedW4A16Config(),)
        )
        runner = layer.runners[0]
        packed = runner.pack_inputs(act_pack, weight_pack)
        assert spec._module.cache_info().currsize == 1  # built, never launched
        monkeypatch.setattr(spec, "_is_capturing", lambda device: True)
        with pytest.raises(RuntimeError, match="CUDA-graph capture"):
            runner.forward(packed)
        assert sm120_env["spec_calls"] == 0

    def test_kill_switch_rejects_candidate_at_construction(
        self, sm120_env, weights, monkeypatch
    ):
        from flashinfer.fused_moe.layer import NoEligibleBackend

        _, SpecializedW4A16Config = _specialized_configs()
        monkeypatch.setenv(spec.ENV_DISABLE, "1")
        with pytest.raises(NoEligibleBackend, match="DISABLE"):
            _make_layer_and_packs(weights, 16, backends=(SpecializedW4A16Config(),))

    def test_off_contract_geometry_rejected_at_construction(self, sm120_env, weights):
        from flashinfer.fused_moe import MoELayer
        from flashinfer.fused_moe.layer import NoEligibleBackend

        _, SpecializedW4A16Config = _specialized_configs()
        with pytest.raises(NoEligibleBackend, match="top_k"):
            MoELayer(
                _moe_config(16, (SpecializedW4A16Config(),), top_k=4),
                device=torch.device("cpu"),
            )


class TestBuildFailureSurfaces:
    """A backend whose build fails must fail layer construction. Only a
    support-check rejection lets selection continue over the remaining
    candidates; a broken build is never turned into a quiet switch to a
    different backend."""

    def test_specialized_build_failure_propagates(
        self, sm120_env, weights, monkeypatch
    ):
        B12xW4A16Config, SpecializedW4A16Config = _specialized_configs()

        def broken_build():
            raise RuntimeError("ninja exited with status 1")

        monkeypatch.setattr(spec, "_module", broken_build)
        with pytest.raises(RuntimeError, match="ninja exited with status 1"):
            _make_layer_and_packs(
                weights, 16, backends=(B12xW4A16Config(), SpecializedW4A16Config())
            )

    @pytest.mark.parametrize("error", [RuntimeError, ValueError, OSError])
    def test_any_backend_build_failure_propagates(
        self, sm120_env, weights, monkeypatch, error
    ):
        """Shared behavior, checked on the stock runner: the exception types
        that reject a candidate during the support check do not reject it
        when they come from the build."""
        from flashinfer.fused_moe import B12xW4A16Runner
        from flashinfer.fused_moe.layer import NoEligibleBackend

        B12xW4A16Config, SpecializedW4A16Config = _specialized_configs()

        def broken_build(self):
            raise error("compiler failed")

        monkeypatch.setattr(B12xW4A16Runner, "_build", broken_build)
        with pytest.raises(error, match="compiler failed") as excinfo:
            _make_layer_and_packs(
                weights, 16, backends=(SpecializedW4A16Config(), B12xW4A16Config())
            )
        assert not isinstance(excinfo.value, NoEligibleBackend)

    def test_support_check_rejection_still_continues(
        self, sm120_env, weights, monkeypatch
    ):
        from flashinfer.fused_moe import B12xW4A16Runner

        B12xW4A16Config, SpecializedW4A16Config = _specialized_configs()

        def unsupported(self):
            raise NotImplementedError("not supported here")

        monkeypatch.setattr(B12xW4A16Runner, "_check_support", unsupported)
        layer, _, _ = _make_layer_and_packs(
            weights, 16, backends=(B12xW4A16Config(), SpecializedW4A16Config())
        )
        assert [r.backend_key for r in layer.runners] == ["specialized_w4a16"]

    def test_jit_disabled_without_prebuilt_module_is_a_rejection(
        self, sm120_env, weights, monkeypatch
    ):
        """With JIT compilation disabled and no prebuilt module, the backend
        cannot exist in the deployment: the support check says so, and the
        reason is reported. Nothing is compiled, so no build failure is
        being hidden."""
        from flashinfer.fused_moe.layer import NoEligibleBackend
        from flashinfer.jit.core import MissingJITCacheError

        B12xW4A16Config, SpecializedW4A16Config = _specialized_configs()

        def missing():
            raise MissingJITCacheError("module not in the JIT cache")

        monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
        monkeypatch.setattr(spec, "_module", missing)
        layer, _, _ = _make_layer_and_packs(
            weights, 16, backends=(B12xW4A16Config(), SpecializedW4A16Config())
        )
        assert [r.backend_key for r in layer.runners] == ["b12x_w4a16"]
        with pytest.raises(NoEligibleBackend, match="FLASHINFER_DISABLE_JIT"):
            _make_layer_and_packs(weights, 16, backends=(SpecializedW4A16Config(),))


class TestShootoutTiming:
    def test_every_candidate_is_timed_under_a_cuda_graph(
        self, sm120_env, weights, monkeypatch
    ):
        """No candidate changes how the others are measured: with the
        specialized runner in the shootout, every candidate is still timed
        under a CUDA graph, and the faster one wins."""
        import flashinfer.testing.utils as testing_utils

        B12xW4A16Config, SpecializedW4A16Config = _specialized_configs()
        layer, act_pack, weight_pack = _make_layer_and_packs(
            weights, 16, backends=(B12xW4A16Config(), SpecializedW4A16Config())
        )
        del layer._select_winner  # restore the real shootout
        monkeypatch.setattr(
            layer.tuner, "choose_one", lambda *, runners, **_: (runners[0], -1)
        )
        timed = []

        def fake_bench(fn, **kwargs):
            fn()
            ran = "specialized_w4a16" if sm120_env["spec_calls"] else "b12x_w4a16"
            sm120_env["spec_calls"] = sm120_env["stock_calls"] = 0
            timed.append((ran, kwargs["use_cuda_graph"]))
            return [0.5 if ran == "specialized_w4a16" else 1.0]

        monkeypatch.setattr(testing_utils, "bench_gpu_time", fake_bench)
        layer(act_pack, weight_pack)
        assert timed == [("b12x_w4a16", True), ("specialized_w4a16", True)]
        assert layer.winner_backend == "specialized_w4a16"

    def test_specialized_runner_has_no_timing_opt_out(self):
        from flashinfer.fused_moe import SpecializedW4A16Runner

        assert not hasattr(SpecializedW4A16Runner, "supports_graph_capture_timing")


class TestWeightViewEligibility:
    """The specialized candidate is eligible only with a registered,
    layout-compatible ``specialized_w4a16`` view (row-major unpadded
    group-16 scales): an absent view or the stock swizzled storage leaves
    it out of the shootout instead of raising while profiling."""

    def test_b12x_only_pack_leaves_specialized_ineligible(self, sm120_env, weights):
        B12xW4A16Config, SpecializedW4A16Config = _specialized_configs()
        layer, act_pack, weight_pack = _make_layer_and_packs(
            weights, 16, backends=(B12xW4A16Config(), SpecializedW4A16Config())
        )
        del weight_pack.native_views["specialized_w4a16"]
        eligible = layer._eligible_runners(act_pack, weight_pack)
        assert [layer.runners[i].backend_key for i in eligible] == ["b12x_w4a16"]

    def test_swizzled_scale_view_leaves_specialized_ineligible(
        self, sm120_env, weights
    ):
        B12xW4A16Config, SpecializedW4A16Config = _specialized_configs()
        layer, act_pack, weight_pack = _make_layer_and_packs(
            weights, 16, backends=(B12xW4A16Config(), SpecializedW4A16Config())
        )
        swizzled = dict(weights)
        swizzled["w1_weight_sf"] = torch.empty(
            E, 1920, 168, dtype=torch.float8_e4m3fn
        )  # 128-row-padded stock storage
        weight_pack.native_views["specialized_w4a16"] = swizzled
        eligible = layer._eligible_runners(act_pack, weight_pack)
        assert [layer.runners[i].backend_key for i in eligible] == ["b12x_w4a16"]

    def test_prepare_weights_no_longer_delegates_to_stock(self):
        from flashinfer.fused_moe import B12xW4A16Config, SpecializedW4A16Config

        assert (
            SpecializedW4A16Config.prepare_weights
            is not B12xW4A16Config.prepare_weights
        )


@pytest.mark.parametrize(
    "a,b,same",
    [
        (1, 4, False),
        (4, 16, False),
        (16, 64, False),
        (64, 1024, False),
        (1024, 2048, False),
        (2048, 8191, True),
        (8191, 8192, False),
        (8192, 16384, True),
    ],
)
def test_launch_receipt_domain(a, b, same):
    d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
    assert (spec._launch_key(d0, a) == spec._launch_key(d0, b)) is same
    assert spec._launch_key(d0, a) != spec._launch_key(d1, a)


def test_specialized_packs_are_call_local(sm120_env, weights, monkeypatch):
    _, cfg = _specialized_configs()
    layer, act, pack = _make_layer_and_packs(weights, 16, backends=(cfg(),))
    runner = layer.runners[0]
    first = runner.pack_inputs(act, pack)
    second_view = dict(weights, w1_alpha=weights["w1_alpha"].clone())
    pack.native_views[runner.backend_key] = second_view
    second = runner.pack_inputs(act, pack)
    assert len(first) == len(second) == 9
    assert all(
        t is weights[k]
        for t, k in zip(first[3:], runner.required_weight_keys, strict=True)
    )
    assert all(
        t is second_view[k]
        for t, k in zip(second[3:], runner.required_weight_keys, strict=True)
    )
    seen = []

    def launch(x, w1, sf1, alpha1, w2, sf2, alpha2, ids, tw, out):
        seen.append(alpha1)
        return out.fill_(len(seen))

    monkeypatch.setattr(spec, "run_specialized_moe_nvfp4_w4a16", launch)
    a = runner.forward(first)
    b = layer(act, pack)
    assert seen[0] is weights["w1_alpha"] and seen[1] is second_view["w1_alpha"]
    assert a.data_ptr() != b.data_ptr() and (a == 1).all() and (b == 2).all()
