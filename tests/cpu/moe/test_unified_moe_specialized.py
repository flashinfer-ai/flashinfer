"""CPU-only checks of the unified MoE API's ``specialized`` backend framework.

Kernel-independent: kernel discovery, every registered kernel's declarations, the
runner's declarations and kernel binding, the backend's registration, the runner's
kill switch, how ``MoELayer`` keeps the backend's capture-time admissions tied
to its cached winners, and how it selects without timing: a backend that prefers
itself outside autotune, any call inside a CUDA-graph capture. Every kernel's guards, numerics, kill switch, CUDA-graph
behavior and own checks are tested in ``tests/moe/test_unified_moe_specialized.py``
from its spec in ``tests/moe/specialized_kernels/``.
"""

from __future__ import annotations

import contextlib
import json
import pkgutil
import sys
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

import flashinfer.utils as fi_utils
from flashinfer.fused_moe import (
    BackendOptions,
    ExpertConfig,
    MoEConfig,
    MoELayer,
    QuantConfig,
    QuantFormat,
    RoutingConfig,
    RoutingInputMode,
    SpecializedMoEConfig,
    SwiGLU,
)
from flashinfer.autotuner import AutoTuner
from flashinfer.fused_moe import api as moe_api
from flashinfer.fused_moe import layer as layer_module
from flashinfer.fused_moe.backends import specialized
from flashinfer.fused_moe.backends.specialized import kernels as kernels_package
from flashinfer.fused_moe.backends.specialized import registry
from flashinfer.fused_moe.backends.specialized.kernel import (
    KILL_SWITCH_ENV,
    SpecializedMoEKernel,
    kill_switch_engaged,
)
from flashinfer.fused_moe.backends.specialized.runner import SpecializedMoERunner
from flashinfer.fused_moe.layer import _BACKEND_RUNNERS
from flashinfer.fused_moe.runners import MoERunner

_ARCHS = (75, 80, 89, 90, 100, 103, 107, 110, 120, 121)
# Every kernel's stats() reports at least these fields.
_STATS_KEYS = {
    "calls",
    "dispatch_count",
    "capture_dispatch_count",
    "dispatched_num_tokens",
    "rejects",
    "kernel_module_loaded",
    "compiled_variants",
    "precompiled",
    "failed_devices",
    "allowlist",
    "precompile_seconds",
    "precompile_errors",
    "run_errors",
}


def _kernel_subpackages():
    return sorted(
        info.name
        for info in pkgutil.iter_modules(kernels_package.__path__)
        if info.ispkg and not info.name.startswith("_")
    )


@pytest.mark.cpu_only
def test_every_kernel_subpackage_registers():
    names = _kernel_subpackages()
    assert names, "the specialized backend has no kernel subpackage"
    assert specialized.discovery_errors() == {}
    assert list(specialized.registered_kernels()) == names


@pytest.mark.cpu_only
@pytest.mark.parametrize("name", _kernel_subpackages())
def test_kernel_declarations(name):
    kernel = specialized.registered_kernels()[name]
    assert issubclass(kernel, SpecializedMoEKernel) and kernel.name == name
    assert kernel.quant_variants and kernel.routing_modes
    assert kernel.activation_classes and kernel.compute_capabilities
    assert kernel.output_formats
    if kernel.owns_weight_view:
        # A kernel that owns its view finds it under the backend's own key.
        assert kernel.weight_view == SpecializedMoERunner.backend_key
        return
    # The kernel reads the weight view of another registered backend that serves
    # its quantization pairs, so a default MoELayer needs no extra preparation.
    siblings = [
        runner
        for runner in _BACKEND_RUNNERS.values()
        if runner.backend_key == kernel.weight_view
        and runner is not SpecializedMoERunner
    ]
    assert siblings, f"{name} reads view {kernel.weight_view!r} of no backend"
    assert any(
        set(kernel.quant_variants) <= set(runner.supported_quant_variants)
        for runner in siblings
    )


@pytest.mark.cpu_only
def test_runner_declarations_are_the_union_of_the_kernels():
    kernels = list(specialized.registered_kernels().values())
    runner = SpecializedMoERunner
    assert runner.backend_key == "specialized"
    assert runner.capabilities_from_kernel_registry is True
    assert set(runner.supported_quant_variants) == {
        pair for kernel in kernels for pair in kernel.quant_variants
    }
    assert set(runner.supported_routing_modes) == {
        mode for kernel in kernels for mode in kernel.routing_modes
    }
    assert set(runner.weight_view_aliases) == {kernel.weight_view for kernel in kernels}
    for pair, activations in runner.supported_activation_classes_by_quant.items():
        assert set(activations) == {
            cls
            for kernel in kernels
            if pair in kernel.quant_variants
            for cls in kernel.activation_classes
        }
    for flag in (
        "supports_expert_parallelism",
        "supports_fused_shared_experts",
        "supports_per_token_scale",
    ):
        assert getattr(runner, flag) == any(getattr(k, flag) for k in kernels)


@pytest.mark.cpu_only
def test_backend_registration():
    config = SpecializedMoEConfig()
    assert SpecializedMoEConfig in moe_api.ALL_BACKEND_CONFIGS
    assert eval(repr(config), vars(moe_api)) == config
    assert _BACKEND_RUNNERS[SpecializedMoEConfig] is SpecializedMoERunner
    assert config in moe_api._DEFAULT_BACKEND.candidates
    kernels = specialized.registered_kernels().values()
    assert [a for a in _ARCHS if SpecializedMoEConfig.supported(a)] == [
        a for a in _ARCHS if any(a in k.compute_capabilities for k in kernels)
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted({103, 100, 90}))
def test_runner_rejects_a_configuration_no_kernel_serves(monkeypatch, arch):
    """check_support names every registered kernel's reason, so MoELayer skips
    the backend and reports why."""
    monkeypatch.setattr(
        fi_utils, "get_compute_capability", lambda device: divmod(arch, 10)
    )
    pair = SpecializedMoERunner.supported_quant_variants[0]
    activation = SpecializedMoERunner.supported_activation_classes_by_quant[pair][0]
    config = MoEConfig(
        routing=RoutingConfig(num_experts=24, top_k=3),
        quant=QuantConfig(weight=pair[0], activation=pair[1]),
        experts=ExpertConfig(intermediate_size=384),
        activation=activation(),
        backend=BackendOptions(candidates=(SpecializedMoEConfig(),)),
    )
    runner = SpecializedMoERunner(config, torch.device("cuda", 0))
    with pytest.raises(NotImplementedError, match="no specialized kernel serves") as e:
        runner.check_support()
    for name in specialized.registered_kernels():
        assert name in str(e.value)
    assert runner.kernels == []


@pytest.mark.cpu_only
def test_declared_rejection_reasons():
    kernel = next(iter(specialized.registered_kernels().values()))
    pair = kernel.quant_variants[0]

    def config(**kw):
        experts = dict(intermediate_size=384)
        experts.update(kw.pop("experts", {}))
        return MoEConfig(
            routing=RoutingConfig(num_experts=24, top_k=3),
            quant=kw.pop("quant", QuantConfig(weight=pair[0], activation=pair[1])),
            experts=ExpertConfig(**experts),
            activation=kernel.activation_classes[0](),
        )

    reject = SpecializedMoERunner._declared_rejection
    assert reject(kernel, config()) is None
    other = next(
        p
        for p in (
            (QuantFormat.BF16, QuantFormat.BF16),
            (QuantFormat.NVFP4, QuantFormat.NVFP4),
        )
        if p not in kernel.quant_variants
    )
    quant = QuantConfig(weight=other[0], activation=other[1])
    assert "does not serve" in reject(kernel, config(quant=quant))
    if not kernel.supports_expert_parallelism:
        assert "expert parallelism" in reject(
            kernel, config(experts={"local_num_experts": 12})
        )


@pytest.mark.cpu_only
def test_activation_matrix_leaves_the_specialized_backend_out():
    from scripts.generate_moe_activation_matrix import get_activation_matrix_rows

    assert "specialized" not in {row[0] for row in get_activation_matrix_rows()}


@pytest.mark.cpu_only
def test_kill_switch_is_read_at_call_time(monkeypatch):
    assert KILL_SWITCH_ENV == "FLASHINFER_SPECIALIZED_KERNEL_DISABLE"
    assert specialized.KILL_SWITCH_ENV == KILL_SWITCH_ENV
    monkeypatch.delenv(KILL_SWITCH_ENV, raising=False)
    assert not kill_switch_engaged()
    monkeypatch.setenv(KILL_SWITCH_ENV, "1")
    assert kill_switch_engaged()
    monkeypatch.setenv(KILL_SWITCH_ENV, "0")
    assert not kill_switch_engaged()


@pytest.mark.cpu_only
def test_stats_are_side_effect_free(monkeypatch):
    def no_cuda(*args, **kwargs):
        raise AssertionError("stats() touched CUDA")

    for name in ("get_device_capability", "current_device", "get_device_properties"):
        monkeypatch.setattr(torch.cuda, name, no_cuda)
    stats = specialized.stats()
    assert list(stats) == list(specialized.registered_kernels())
    for name, kernel_stats in stats.items():
        assert set(kernel_stats) >= _STATS_KEYS, name
    json.dumps(stats)


@pytest.mark.cpu_only
def test_aot_modules_follow_the_capabilities():
    assert registry.gen_specialized_moe_aot_modules({}) == []


@pytest.mark.cpu_only
def test_discovery_skips_and_records_broken_kernels(monkeypatch, tmp_path):
    """A subpackage that fails to import or to declare its kernel is skipped and
    recorded; the others still register, and private subpackages are ignored."""
    template = (
        "from flashinfer.fused_moe.api import QuantFormat, RoutingInputMode, SwiGLU\n"
        "from flashinfer.fused_moe.backends.specialized.kernel import (\n"
        "    SpecializedMoEKernel,\n"
        ")\n\n\n"
        "class Kernel(SpecializedMoEKernel):\n"
        "    name = {name!r}\n"
        "    weight_view = 'trtllm_bf16_routed'\n"
        "    quant_variants = ((QuantFormat.BF16, QuantFormat.BF16),)\n"
        "    routing_modes = (RoutingInputMode.FromLogits,)\n"
        "    activation_classes = (SwiGLU,)\n"
        "    compute_capabilities = (103,)\n\n"
        "    @classmethod\n"
        "    def config_rejection(cls, config, arch, device):\n"
        "        return 'test kernel'\n\n"
        "    def accepts(self, act, view):\n"
        "        return False\n\n"
        "    def pack_inputs(self, act, view):\n"
        "        raise NotImplementedError\n\n"
        "    def forward(self, inputs):\n"
        "        raise NotImplementedError\n\n"
        "    @classmethod\n"
        "    def stats(cls):\n"
        "        return {{}}\n\n\n"
        "KERNEL = Kernel\n"
    )
    packages = {
        "good_kernel": template.format(name="good_kernel"),
        "misnamed_kernel": template.format(name="another_name"),
        "broken_kernel": "raise ImportError('broken on purpose')\n",
        "no_kernel": "VALUE = 1\n",
        "_private": "raise AssertionError('private subpackages are not imported')\n",
    }
    for name, source in packages.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text(source)
    monkeypatch.setattr(kernels_package, "__path__", [str(tmp_path)])
    monkeypatch.setattr(registry, "_discovery_errors", {})
    for name in packages:
        monkeypatch.delitem(
            sys.modules, f"{kernels_package.__name__}.{name}", raising=False
        )
    try:
        found = registry.registered_kernels.__wrapped__()
        assert list(found) == ["good_kernel"]
        errors = registry._discovery_errors
        assert set(errors) == {"broken_kernel", "misnamed_kernel", "no_kernel"}
        assert "broken on purpose" in errors["broken_kernel"]
        assert "subpackage name" in errors["misnamed_kernel"]
    finally:
        for name in packages:
            sys.modules.pop(f"{kernels_package.__name__}.{name}", None)


class _StubKernel(SpecializedMoEKernel):
    """A kernel that admits every call (and records it like a real kernel's
    eager admission), so the runner's own checks are what is under test."""

    name = "stub_kernel"
    weight_view = "trtllm_bf16_routed"
    quant_variants = ((QuantFormat.BF16, QuantFormat.BF16),)
    routing_modes = (RoutingInputMode.FromLogits,)
    activation_classes = (SwiGLU,)
    compute_capabilities = (103,)

    def __init__(self, config, device):
        super().__init__(config, device)
        self.asked = 0

    @classmethod
    def config_rejection(cls, config, arch, device):
        return None

    def accepts(self, act, view):
        self.asked += 1
        self.eager_num_tokens.add(act.num_tokens)
        return True

    def pack_inputs(self, act, view):
        raise AssertionError("the stub kernel is never packed")

    def forward(self, inputs):
        raise AssertionError("the stub kernel never runs")

    @classmethod
    def stats(cls):
        return {}


def _stub_binding(monkeypatch):
    """A specialized runner bound to one stub kernel, and a call it admits (the
    kill switch cleared, whatever the caller's environment)."""
    monkeypatch.delenv(KILL_SWITCH_ENV, raising=False)
    monkeypatch.setattr(fi_utils, "get_compute_capability", lambda device: (10, 3))
    config = MoEConfig(
        routing=RoutingConfig(num_experts=24, top_k=3),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=384),
        backend=BackendOptions(candidates=(SpecializedMoEConfig(),)),
    )
    runner = SpecializedMoERunner(config, torch.device("cuda", 0))
    kernel = _StubKernel(config, runner.device)
    runner.kernels = [kernel]
    act = SimpleNamespace(routing_input_mode=RoutingInputMode.FromLogits, num_tokens=6)
    weights = SimpleNamespace(native_views={kernel.weight_view: {}})
    return runner, kernel, act, weights


@pytest.mark.cpu_only
def test_runner_kill_switch_rejects_before_any_kernel(monkeypatch):
    """The runner enforces the kill switch itself: a kernel that admits every
    call is not even asked while it is set."""
    runner, kernel, act, weights = _stub_binding(monkeypatch)
    monkeypatch.delenv(KILL_SWITCH_ENV, raising=False)
    assert runner.accepts(act, weights)
    assert kernel.asked == 1
    monkeypatch.setenv(KILL_SWITCH_ENV, "1")
    assert not runner.accepts(act, weights)
    assert kernel.asked == 1
    monkeypatch.setenv(KILL_SWITCH_ENV, "0")
    assert runner.accepts(act, weights)
    assert kernel.asked == 2


@pytest.mark.cpu_only
def test_reset_winner_forgets_eager_admissions(monkeypatch):
    """The eager admissions stand for the layer's cached winners, so
    ``MoELayer.reset_winner()`` clears them with the winners: a captured call
    then needs a new eager selection rather than missing the cache."""
    runner, kernel, act, weights = _stub_binding(monkeypatch)
    assert runner.accepts(act, weights)
    assert kernel.eager_num_tokens == {6} and runner._admitted_by == {6: kernel}
    layer = SimpleNamespace(
        runners=[runner],
        _winners=OrderedDict({(8, act.routing_input_mode, (0,)): (runner, -1)}),
        _last_winner_backend=runner.backend_key,
    )
    MoELayer.reset_winner(layer)
    assert not layer._winners and layer._last_winner_backend is None
    assert kernel.eager_num_tokens == set() and runner._admitted_by == {}


def _plain_runner(name):
    return SimpleNamespace(
        backend_key=name,
        pack_inputs=lambda act, weights: [name],
        launch_kwargs_for=lambda inputs: {},
        tuning_config_for=lambda inputs: None,
    )


def _bench_outside_capture(monkeypatch, capturing, cost=None):
    """Patch ``bench_gpu_time`` to record the timed backends; timing inside a
    CUDA-graph capture fails, as the real one does (it synchronizes)."""
    timed = []

    def bench(fn, **kwargs):
        assert not capturing[0], "a candidate was timed inside a CUDA-graph capture"
        runner = fn.__defaults__[0]
        timed.append(runner.backend_key)
        return [cost(runner) if cost else float(len(timed))]

    monkeypatch.setattr("flashinfer.testing.utils.bench_gpu_time", bench)
    monkeypatch.setattr(
        layer_module, "_stream_capturing", lambda device=None: capturing[0]
    )
    return timed


def _stub_tuner():
    """An ``AutoTuner`` (so ``MoELayer``'s capture-time lookup runs on the real
    override state) whose ``choose_one`` and ``search_cache`` are stubs.

    ``choose_one`` returns the fallback tactic and records, in ``tuned``, each
    runner it would profile under ``autotune(True)``; like the real one, it
    refuses to profile inside a CUDA-graph capture. ``search_cache`` records
    each lookup in ``looked_up`` and returns the tactic in ``cached`` (else the
    fallback)."""
    tuner = AutoTuner()
    tuner.tuned, tuner.looked_up, tuner.cached = [], [], {}

    def choose_one(custom_op, runners, tuning_config, inputs, **kwargs):
        if tuner.is_tuning_mode:
            assert not layer_module._stream_capturing(), (
                "a tactic was profiled inside a CUDA-graph capture"
            )
            tuner.tuned.append(runners[0].backend_key)
        return runners[0], -1

    def search_cache(custom_op, runners, input_shapes, tuning_config, inputs=None):
        tuner.looked_up.append(runners[0].backend_key)
        tactic = tuner.cached.get(runners[0].backend_key)
        return tactic is not None, 0, -1 if tactic is None else tactic, None

    tuner.choose_one = choose_one
    tuner.search_cache = search_cache
    return tuner


@pytest.mark.cpu_only
@pytest.mark.parametrize("others", [1, 2])
def test_capture_miss_leaves_the_specialized_backend_out(monkeypatch, others):
    """A winner-cache miss inside a CUDA-graph capture (e.g. an admission whose
    winner selection failed or was evicted) times and tunes nothing: the
    specialized backend steps aside and the first other candidate is taken
    untimed with its cached tactic, marked so that the next call outside a
    capture selects again, with one other candidate as with several."""
    runner, _, act, weights = _stub_binding(monkeypatch)
    plain = [_plain_runner(f"plain{i}") for i in range(others)]
    timed = _bench_outside_capture(monkeypatch, [True])
    layer = _cpu_layer(runner, *plain)
    layer.tuner.cached["plain0"] = 3
    candidates = [runner, *plain]

    winner = MoELayer._select_winner(layer, act, weights, candidates)
    assert winner == (plain[0], 3) and timed == []
    assert layer.tuner.looked_up == ["plain0"] and layer.tuner.tuned == []
    assert isinstance(winner, layer_module._CaptureWinner)
    assert SpecializedMoERunner.capture_requires_eager_selection is True


def _layer_runner(name, cost, *, eager_only=False):
    """A runner that ``MoELayer.__call__`` can select and run: it accepts every
    call, times as ``cost`` and returns its name."""
    runner = SimpleNamespace(
        backend_key=name,
        cost=cost,
        supported_routing_modes=(RoutingInputMode.FromLogits,),
        accepts=lambda act, weights: True,
        pack_inputs=lambda act, weights: [name],
        launch_kwargs_for=lambda inputs: {},
        tuning_config_for=lambda inputs: None,
        forward=lambda inputs, tactic=-1, **kwargs: name,
    )
    if eager_only:
        runner.capture_requires_eager_selection = True
    return runner


def _cpu_layer(*runners):
    """A ``MoELayer`` over stub runners (no device), outside autotune."""
    layer = MoELayer.__new__(MoELayer)
    layer.config = MoEConfig(
        routing=RoutingConfig(num_experts=24, top_k=3),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=384),
    )
    layer.runners = list(runners)
    layer._tuning_runner_ids = list(range(len(runners)))
    layer._winners = OrderedDict()
    layer._last_winner_backend = None
    layer.tuner = _stub_tuner()
    return layer


def _cost(runner):
    return runner.cost


@pytest.mark.cpu_only
def test_capture_selection_never_takes_the_full_pool_entry(monkeypatch):
    """A first call of a bucket inside a CUDA-graph capture selects without the
    specialized backend and caches that under its reduced pool's key, so a later
    eager call of the same bucket still selects among every eligible backend and
    can take the specialized one (which is faster here)."""
    plain = _layer_runner("plain", cost=2.0)
    special = _layer_runner("specialized", cost=1.0, eager_only=True)
    layer = _cpu_layer(plain, special)
    capturing = [True]
    timed = _bench_outside_capture(monkeypatch, capturing, _cost)
    act = SimpleNamespace(routing_input_mode=RoutingInputMode.FromLogits, num_tokens=6)

    assert layer(act, None) == "plain"
    assert timed == []  # one candidate left in capture: nothing is timed
    assert [key[2] for key in layer._winners] == [(0,)]

    capturing[0] = False
    assert layer(act, None) == "specialized"
    assert timed == ["plain", "specialized"]
    assert [key[2] for key in layer._winners] == [(0,), (0, 1)]

    # a later capture of the bucket replays the eager selection
    capturing[0] = True
    assert layer(act, None) == "specialized"
    assert layer.winner_backend == "specialized" and len(timed) == 2


@pytest.mark.cpu_only
def test_capture_pick_is_selected_again_outside_capture(monkeypatch):
    """A first call of a bucket inside a capture with several ordinary
    candidates times nothing: it takes the first in configured order. The next
    call outside a capture selects the bucket again, timing every candidate,
    and a later capture replays that selection."""
    slow = _layer_runner("slow", cost=2.0)
    fast = _layer_runner("fast", cost=1.0)
    layer = _cpu_layer(slow, fast)
    capturing = [True]
    timed = _bench_outside_capture(monkeypatch, capturing, _cost)
    act = SimpleNamespace(routing_input_mode=RoutingInputMode.FromLogits, num_tokens=6)

    assert layer(act, None) == "slow" and timed == []
    assert layer(act, None) == "slow" and timed == []  # cached for captures

    capturing[0] = False
    assert layer(act, None) == "fast"
    assert timed == ["slow", "fast"]
    assert [key[2] for key in layer._winners] == [(0, 1)]
    # (bucket, routing mode, eligible runners, Prims-TS modes: none here)
    assert type(layer._winners[(8, act.routing_input_mode, (0, 1), ())]) is tuple

    capturing[0] = True
    assert layer(act, None) == "fast" and len(timed) == 2


@pytest.mark.cpu_only
def test_capture_is_checked_on_the_layer_device(monkeypatch):
    """A capture on the layer's device is seen while another device is
    current: a winner-cache miss times nothing and caches a capture pick, and
    the next call outside the capture selects the bucket again."""
    real_stream_capturing = layer_module._stream_capturing
    timed = _bench_outside_capture(monkeypatch, [False], _cost)
    monkeypatch.setattr(layer_module, "_stream_capturing", real_stream_capturing)
    current = [0]  # device 0 is current; device 1 is capturing
    capturing_devices = {1}

    class _device:
        def __init__(self, index):
            self.index = index

        def __enter__(self):
            self.previous, current[0] = current[0], self.index

        def __exit__(self, *exc):
            current[0] = self.previous

    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(torch.cuda, "device", _device)
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: current[0] in capturing_devices,
    )
    assert real_stream_capturing(torch.device("cuda", 1))
    assert not real_stream_capturing(torch.device("cuda", 0))
    assert not real_stream_capturing() and current[0] == 0

    layer = _cpu_layer(_layer_runner("slow", cost=2.0), _layer_runner("fast", 1.0))
    layer.device = torch.device("cuda", 1)
    act = SimpleNamespace(routing_input_mode=RoutingInputMode.FromLogits, num_tokens=6)

    assert layer(act, None) == "slow" and timed == []
    assert [type(w) for w in layer._winners.values()] == [layer_module._CaptureWinner]

    capturing_devices.clear()
    assert layer(act, None) == "fast" and timed == ["slow", "fast"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("candidates", [1, 2])
def test_capture_miss_under_autotune_does_not_profile(monkeypatch, candidates):
    """Under ``autotune(True)`` a winner-cache miss inside a capture neither
    profiles a tactic (the autotuner refuses that during a capture) nor times a
    candidate, with one candidate as with several: it looks the tactic up. The
    next call outside the capture tunes the bucket and times its candidates."""
    runners = [_layer_runner("slow", cost=2.0), _layer_runner("fast", cost=1.0)]
    layer = _cpu_layer(*runners[:candidates])
    layer.tuner.is_tuning_mode = True  # flashinfer.autotune(True)
    capturing = [True]
    timed = _bench_outside_capture(monkeypatch, capturing, _cost)
    act = SimpleNamespace(routing_input_mode=RoutingInputMode.FromLogits, num_tokens=6)

    assert layer(act, None) == "slow"
    assert timed == [] and layer.tuner.tuned == []
    assert layer.tuner.looked_up == ["slow"]
    assert all(type(w) is layer_module._CaptureWinner for w in layer._winners.values())

    capturing[0] = False
    names = [r.backend_key for r in runners[:candidates]]
    assert layer(act, None) == names[-1]
    assert layer.tuner.tuned == names
    assert timed == (names if candidates > 1 else [])
    assert layer(act, None) == names[-1] and layer.tuner.tuned == names  # cached


@pytest.mark.cpu_only
@pytest.mark.parametrize("candidates", [1, 2])
def test_capture_miss_does_not_precompile(monkeypatch, candidates):
    """A runner's ``_precompile_bucket_variants`` (it synchronizes the device)
    is not called by a winner-cache miss inside a capture, with one candidate
    as with several. The next call outside the capture selects the bucket again
    and calls it once, and later calls (a capture included) reuse that."""
    capturing = [True]
    compiled = []

    def precompile(inputs, tactic):
        assert not capturing[0], "bucket variants precompiled inside a capture"
        compiled.append((inputs, tactic))

    runners = [_layer_runner("first", cost=1.0), _layer_runner("second", cost=2.0)]
    for runner in runners:
        runner._precompile_bucket_variants = precompile
    layer = _cpu_layer(*runners[:candidates])
    timed = _bench_outside_capture(monkeypatch, capturing, _cost)
    act = SimpleNamespace(routing_input_mode=RoutingInputMode.FromLogits, num_tokens=6)

    assert layer(act, None) == "first" and compiled == [] and timed == []
    capturing[0] = False
    assert layer(act, None) == "first" and compiled == [(["first"], -1)]
    assert layer(act, None) == "first" and len(compiled) == 1
    capturing[0] = True
    assert layer(act, None) == "first" and len(compiled) == 1


def _preferred_runner(name, cost):
    runner = _layer_runner(name, cost=cost, eager_only=True)
    runner.prefer_when_accepted = True
    return runner


@pytest.mark.cpu_only
def test_preferred_backend_wins_untimed_outside_autotune(monkeypatch):
    """A backend that prefers itself (``prefer_when_accepted``, as the
    specialized one does) wins every call it accepts without cross-backend
    timing, even where it would time slower. Under ``autotune(True)`` every
    eligible backend is timed, a bucket whose winner was taken untimed is
    selected again, and the measured winner stays afterwards."""
    assert SpecializedMoERunner.prefer_when_accepted is True
    assert MoERunner.prefer_when_accepted is False  # stock default
    plain = _layer_runner("plain", cost=1.0)
    special = _preferred_runner("specialized", cost=2.0)
    layer = _cpu_layer(special, plain)
    timed = _bench_outside_capture(monkeypatch, [False], _cost)
    act = SimpleNamespace(routing_input_mode=RoutingInputMode.FromLogits, num_tokens=6)

    assert layer(act, None) == "specialized" and timed == []
    assert layer(act, None) == "specialized" and timed == []

    layer.tuner.is_tuning_mode = True  # flashinfer.autotune(True)
    assert layer(act, None) == "plain"
    assert timed == ["specialized", "plain"]
    assert layer(act, None) == "plain" and len(timed) == 2  # measured: kept

    layer.tuner.is_tuning_mode = False
    assert layer(act, None) == "plain" and len(timed) == 2

    # a call the preferred backend does not accept selects as without it
    other = _cpu_layer(_preferred_runner("specialized", cost=2.0), plain)
    other.runners[0].accepts = lambda act, weights: False
    assert other(act, None) == "plain" and len(timed) == 2  # one candidate


@pytest.mark.cpu_only
def test_preferred_backend_is_not_taken_inside_a_capture(monkeypatch):
    """Inside a CUDA-graph capture the preference does not apply: a cached
    winner is replayed, and a first call of a bucket is selected untimed among
    the candidates that do not require an eager selection."""
    plain = _layer_runner("plain", cost=1.0)
    special = _preferred_runner("specialized", cost=2.0)
    layer = _cpu_layer(special, plain)
    capturing = [True]
    timed = _bench_outside_capture(monkeypatch, capturing, _cost)
    act = SimpleNamespace(routing_input_mode=RoutingInputMode.FromLogits, num_tokens=6)

    assert layer(act, None) == "plain" and timed == []
    capturing[0] = False
    assert layer(act, None) == "specialized" and timed == []
    capturing[0] = True
    assert layer(act, None) == "specialized" and timed == []


@pytest.mark.cpu_only
def test_stored_selection_respects_the_kill_switch(monkeypatch):
    """A selection stored outside ``__call__`` (``_prepare_tactic`` /
    ``_run_tactic``, e.g. a tuned expert-parallel tactic) that names the
    specialized backend runs only while the backend accepts the call: with
    ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` nothing is packed or run on it
    and the call is selected among the other backends, as ``__call__`` does."""
    runner, kernel, act, weights = _stub_binding(monkeypatch)
    plain = _layer_runner("plain", cost=1.0)
    forwarded = []
    runner.forward = lambda inputs, **kwargs: forwarded.append(inputs) or "specialized"
    runner.pack_inputs = lambda act, weights: ["packed"]
    layer = _cpu_layer(runner, plain)
    _bench_outside_capture(monkeypatch, [False], lambda r: 1.0)
    act.num_tokens = 6
    assert runner.stored_selection_requires_accepts is True

    assert layer._run_tactic(act, weights, (0, -1)) == "specialized"
    assert forwarded == [["packed"]] and kernel.asked == 1

    monkeypatch.setenv(KILL_SWITCH_ENV, "1")
    runner.pack_inputs = lambda act, weights: pytest.fail("packed while disabled")
    layer._prepare_tactic(act, weights, (0, -1))  # prepares nothing
    assert layer._run_tactic(act, weights, (0, -1)) == "plain"
    assert layer.winner_backend == "plain"
    assert len(forwarded) == 1 and kernel.asked == 1  # the kernel was not asked

    # other runners' stored selections are not re-checked
    plain.accepts = lambda act, weights: pytest.fail("a stock runner was asked")
    assert layer._run_tactic(act, weights, (1, -1)) == "plain"


# ---------------------------------------------------------------------------
# Kernels that own their weight view
# ---------------------------------------------------------------------------


class _OwnViewStub(SpecializedMoEKernel):
    """A kernel that owns its weight view: serves hidden sizes that are multiples
    of 256 and at most 64 experts, and records the views it prepares."""

    name = "own_view_stub"
    weight_view = "specialized"
    owns_weight_view = True
    quant_variants = ((QuantFormat.MXFP4, QuantFormat.MXFP4),)
    routing_modes = (RoutingInputMode.PackedPrecomputed,)
    activation_classes = (SwiGLU,)
    compute_capabilities = (103,)
    prepared: list = []

    def __init__(self, config, device):
        super().__init__(config, device)
        self.asked = 0

    @classmethod
    def config_rejection(cls, config, arch, device):
        if config.routing.num_experts > 64:
            return "serves at most 64 experts"
        return None

    @classmethod
    def view_rejection(cls, **kw):
        return None if kw["hidden_size"] % 256 == 0 else "hidden size"

    @classmethod
    def prepare_view(cls, w1_bf16, w2_bf16, **kw):
        cls.prepared.append(kw)
        return {"w1": w1_bf16, "w2": w2_bf16}

    def accepts(self, act, view):
        self.asked += 1
        return True

    def pack_inputs(self, act, view):
        raise AssertionError("the stub kernel is never packed")

    def forward(self, inputs):
        raise AssertionError("the stub kernel never runs")

    @classmethod
    def stats(cls):
        return {}


def _mxfp4_mxfp4():
    return QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4)


def _own_view_setup(monkeypatch, arch=(10, 3)):
    """``prepare_weights`` over the own-view stub alone, on a pinned device."""
    from flashinfer.fused_moe.backends.specialized import runner as runner_module

    monkeypatch.delenv(KILL_SWITCH_ENV, raising=False)
    monkeypatch.setattr(fi_utils, "get_compute_capability", lambda device: arch)
    monkeypatch.setattr(
        runner_module, "registered_kernels", lambda: {_OwnViewStub.name: _OwnViewStub}
    )
    monkeypatch.setattr(_OwnViewStub, "prepared", [])
    w1 = torch.zeros(4, 2 * 256, 512, dtype=torch.bfloat16)
    w2 = torch.zeros(4, 512, 256, dtype=torch.bfloat16)

    def prepare(hidden_size=512, **kw):
        args = dict(
            quant=_mxfp4_mxfp4(),
            num_local_experts=4,
            hidden_size=hidden_size,
            intermediate_size=256,
            device="cuda:0",
        )
        args.update(kw)
        return SpecializedMoEConfig.prepare_weights(w1, w2, **args)

    return prepare


@pytest.mark.cpu_only
def test_own_view_is_prepared_once_per_layer(monkeypatch):
    """``SpecializedMoEConfig.prepare_weights`` returns the view of the kernel that
    owns it, named after that kernel, and decides there whether it serves the
    layer: the kill switch, the kernel's view guard and, with the layer's
    MoEConfig, its configuration guard."""
    prepare = _own_view_setup(monkeypatch)
    view = prepare()
    assert view["kernel"] == _OwnViewStub.name and len(_OwnViewStub.prepared) == 1
    assert _OwnViewStub.prepared[0]["config"] is None

    with pytest.raises(NotImplementedError, match="own_view_stub hidden size"):
        prepare(hidden_size=384)
    with pytest.raises(NotImplementedError, match="does not serve weight=NVFP4"):
        prepare(
            quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4)
        )
    config = MoEConfig(
        routing=RoutingConfig(num_experts=128, top_k=8),
        quant=_mxfp4_mxfp4(),
        experts=ExpertConfig(intermediate_size=256),
    )
    with pytest.raises(NotImplementedError, match="serves at most 64 experts"):
        prepare(config=config)
    assert len(_OwnViewStub.prepared) == 1  # nothing prepared for a rejected layer

    monkeypatch.setenv(KILL_SWITCH_ENV, "1")
    with pytest.raises(NotImplementedError, match=KILL_SWITCH_ENV):
        prepare()
    assert len(_OwnViewStub.prepared) == 1


@pytest.mark.cpu_only
def test_own_view_needs_a_served_architecture(monkeypatch):
    prepare = _own_view_setup(monkeypatch, arch=(10, 0))
    with pytest.raises(NotImplementedError, match="does not run on SM100"):
        prepare()


def _shard_config(quant, num_experts=64, local=16, offset=16):
    return MoEConfig(
        routing=RoutingConfig(num_experts=num_experts, top_k=8),
        quant=quant,
        experts=ExpertConfig(
            intermediate_size=256, local_num_experts=local, local_expert_offset=offset
        ),
    )


@pytest.mark.cpu_only
def test_declined_expert_parallel_shard_without_another_backend_fails_at_load(
    monkeypatch,
):
    """A declined layer normally gets NotImplementedError (prepare another
    backend's view). An expert-parallel MXFP4 x MXFP4 shard has no other backend
    on SM100 / SM103 (the batch-invariant backend serves the full expert set
    only), so declining it raises NoEligibleBackend while the weights are
    prepared, with the reason, instead of failing at its first call: outside the
    kernel's envelope, and inside it while the kill switch is set."""
    prepare = _own_view_setup(monkeypatch)
    mx = _mxfp4_mxfp4()
    monkeypatch.setattr(_OwnViewStub, "supports_expert_parallelism", True)
    outside = _shard_config(mx, num_experts=128)  # the stub serves <= 64 experts
    with pytest.raises(layer_module.NoEligibleBackend) as error:
        prepare(config=outside)
    message = str(error.value)
    assert "expert-parallel shard (16 of 128 experts at offset 16)" in message
    assert "own_view_stub serves at most 64 experts" in message
    assert "BatchInvariantFp4Runner" in message and "full expert set" in message

    inside = _shard_config(mx)
    assert prepare(config=inside)["kernel"] == _OwnViewStub.name
    monkeypatch.setenv(KILL_SWITCH_ENV, "1")
    with pytest.raises(layer_module.NoEligibleBackend, match=KILL_SWITCH_ENV):
        prepare(config=inside)
    # the full expert set, or no MoEConfig: the caller prepares another view
    full = _shard_config(mx, local=None, offset=0)
    with pytest.raises(NotImplementedError, match=KILL_SWITCH_ENV) as error:
        prepare(config=full)
    assert not isinstance(error.value, layer_module.NoEligibleBackend)
    with pytest.raises(NotImplementedError, match=KILL_SWITCH_ENV):
        prepare()


@pytest.mark.cpu_only
def test_declined_shard_with_another_expert_parallel_backend_falls_back(monkeypatch):
    """When another backend serves expert-parallel shards of the quantization
    (NVFP4 x NVFP4: trtllm-gen), a declined shard keeps the ordinary
    NotImplementedError."""
    prepare = _own_view_setup(monkeypatch)
    nv = QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4)
    with pytest.raises(NotImplementedError, match="does not serve weight=NVFP4") as e:
        prepare(quant=nv, config=_shard_config(nv))
    assert not isinstance(e.value, layer_module.NoEligibleBackend)


@pytest.mark.cpu_only
def test_own_view_kernel_reads_only_its_own_view(monkeypatch):
    monkeypatch.setattr(fi_utils, "get_compute_capability", lambda device: (10, 3))
    config = MoEConfig(
        routing=RoutingConfig(num_experts=8, top_k=2),
        quant=_mxfp4_mxfp4(),
        experts=ExpertConfig(intermediate_size=256),
    )
    kernel = _OwnViewStub(config, torch.device("cuda", 0))
    views = {
        "specialized": {"kernel": _OwnViewStub.name},
        "batch_invariant_fp4": {"kernel": _OwnViewStub.name},
    }
    assert kernel.view_of(SimpleNamespace(native_views=views)) is views["specialized"]
    other = {"specialized": {"kernel": "another_kernel"}}
    assert kernel.view_of(SimpleNamespace(native_views=other)) is None
    assert kernel.view_of(SimpleNamespace(native_views={"specialized": {}})) is None
    assert kernel.view_of(SimpleNamespace(native_views={})) is None


@pytest.mark.cpu_only
def test_kill_switch_spares_a_kernel_that_owns_its_view(monkeypatch):
    """The switch is read per call only for kernels that borrow a view: a layer
    holding an own view keeps running on it (it holds no other weight copy)."""
    runner, borrowed, act, weights = _stub_binding(monkeypatch)
    act = SimpleNamespace(
        routing_input_mode=RoutingInputMode.PackedPrecomputed, num_tokens=6
    )
    own = _OwnViewStub(runner.config, runner.device)
    runner.kernels = [borrowed, own]
    borrowed.routing_modes = (RoutingInputMode.PackedPrecomputed,)
    weights = SimpleNamespace(
        native_views={
            borrowed.weight_view: {},
            "specialized": {"kernel": _OwnViewStub.name},
        }
    )
    assert runner.accepts(act, weights)
    assert (borrowed.asked, own.asked) == (1, 0)
    monkeypatch.setenv(KILL_SWITCH_ENV, "1")
    assert runner.accepts(act, weights)
    assert (borrowed.asked, own.asked) == (1, 1)
    assert runner._admitted_by[6] is own


@pytest.mark.cpu_only
def test_discovery_requires_the_backend_key_for_an_own_view(monkeypatch, tmp_path):
    template = (
        "from flashinfer.fused_moe.api import QuantFormat, RoutingInputMode, SwiGLU\n"
        "from flashinfer.fused_moe.backends.specialized.kernel import (\n"
        "    SpecializedMoEKernel,\n"
        ")\n\n\n"
        "class Kernel(SpecializedMoEKernel):\n"
        "    name = {name!r}\n"
        "    weight_view = {view!r}\n"
        "    owns_weight_view = {own!r}\n"
        "    quant_variants = ((QuantFormat.MXFP4, QuantFormat.MXFP4),)\n"
        "    routing_modes = (RoutingInputMode.PackedPrecomputed,)\n"
        "    activation_classes = (SwiGLU,)\n"
        "    compute_capabilities = (103,)\n\n"
        "    @classmethod\n"
        "    def config_rejection(cls, config, arch, device):\n"
        "        return 'test kernel'\n\n"
        "    def accepts(self, act, view):\n"
        "        return False\n\n"
        "    def pack_inputs(self, act, view):\n"
        "        raise NotImplementedError\n\n"
        "    def forward(self, inputs):\n"
        "        raise NotImplementedError\n\n"
        "    @classmethod\n"
        "    def stats(cls):\n"
        "        return {{}}\n\n\n"
        "KERNEL = Kernel\n"
    )
    packages = {
        "own_ok": dict(view="specialized", own=True),
        "own_wrong_key": dict(view="batch_invariant_fp4", own=True),
        "borrowed_own_key": dict(view="specialized", own=False),
    }
    for name, kw in packages.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text(template.format(name=name, **kw))
    monkeypatch.setattr(kernels_package, "__path__", [str(tmp_path)])
    monkeypatch.setattr(registry, "_discovery_errors", {})
    for name in packages:
        monkeypatch.delitem(
            sys.modules, f"{kernels_package.__name__}.{name}", raising=False
        )
    try:
        found = registry.registered_kernels.__wrapped__()
        assert list(found) == ["own_ok"]
        assert set(registry._discovery_errors) == {"own_wrong_key", "borrowed_own_key"}
    finally:
        for name in packages:
            sys.modules.pop(f"{kernels_package.__name__}.{name}", None)


# The MXFP4 x MXFP4 kernel that owns its view: envelope, path choice, weight layout.


def _mxfp4_kernel_modules():
    from flashinfer.fused_moe.backends.specialized.kernels.mxfp4_w4a4_sm100 import (
        dispatch,
        kernel,
    )

    return kernel, dispatch


def _glm_config(**kw):
    from flashinfer.fused_moe import ExecutionConfig
    from flashinfer.tllm_enums import RoutingMethodType

    routing = dict(num_experts=256, top_k=8)
    routing.update(kw.pop("routing", {}))
    if routing.get("method") == "dsv3":
        routing["method"] = RoutingMethodType.DeepSeekV3
    experts = dict(intermediate_size=512)
    experts.update(kw.pop("experts", {}))
    return MoEConfig(
        routing=RoutingConfig(**routing),
        quant=_mxfp4_mxfp4(),
        experts=ExpertConfig(**experts),
        activation=kw.pop("activation", SwiGLU()),
        execution=ExecutionConfig(tune_max_num_tokens=kw.pop("max_tokens", 8192)),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides,reason",
    [
        ({}, None),
        ({"experts": {"local_num_experts": 32, "local_expert_offset": 64}}, None),
        ({"routing": {"method": "dsv3", "n_group": 1, "topk_group": 1}}, None),
        ({"experts": {"intermediate_size": 2048}, "max_tokens": 16384}, None),
        (
            {"routing": {"num_experts": 384}, "experts": {"intermediate_size": 256}},
            None,
        ),
        ({"routing": {"top_k": 6}}, "top_k"),
        ({"routing": {"num_experts": 512}}, "experts"),
        ({"experts": {"intermediate_size": 384}}, "intermediate_size"),
        ({"experts": {"intermediate_size": 3072}}, "intermediate_size"),
        ({"experts": {"local_num_experts": 16, "local_expert_offset": 240}}, None),
        ({"experts": {"local_num_experts": 4, "local_expert_offset": 128}}, None),
        ({"experts": {"local_num_experts": 2}}, "slice"),
        ({"experts": {"local_num_experts": 24}}, "slice"),
        ({"experts": {"local_num_experts": 16, "local_expert_offset": 248}}, "slice"),
        ({"routing": {"method": "dsv3", "n_group": 8, "topk_group": 4}}, "grouped"),
        ({"max_tokens": 65536}, None),  # above 16384 tokens: run in slices
        ({"activation": SwiGLU(limit=7.0)}, "SwiGLU"),
    ],
)
def test_mxfp4_w4a4_envelope(monkeypatch, overrides, reason):
    kernel, _ = _mxfp4_kernel_modules()
    monkeypatch.setattr(kernel, "cute_dsl_available", lambda: True)
    got = kernel.config_rejection(_glm_config(**overrides), 103)
    if reason is None:
        assert got is None
        assert kernel.config_rejection(_glm_config(**overrides), 100) is None
    else:
        assert got is not None and reason in got
    assert "SM90" in kernel.config_rejection(_glm_config(), 90)


@pytest.mark.cpu_only
def test_mxfp4_w4a4_view_rejection(monkeypatch):
    kernel, _ = _mxfp4_kernel_modules()
    monkeypatch.setattr(kernel, "cute_dsl_available", lambda: True)

    def reject(**kw):
        args = dict(
            quant=_mxfp4_mxfp4(),
            activation=SwiGLU(),
            num_local_experts=256,
            hidden_size=6144,
            intermediate_size=512,
            arch=103,
            config=None,
        )
        args.update(kw)
        return kernel.view_rejection(**args)

    assert reject() is None
    assert reject(config=_glm_config()) is None
    assert "hidden_size" in reject(hidden_size=6000)
    assert "hidden_size" in reject(hidden_size=2048)
    assert "intermediate_size" in reject(intermediate_size=128)
    assert "MXFP4 x MXFP4" in reject(
        quant=QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8)
    )
    assert "SM120" in reject(arch=120)
    assert "do not match" in reject(
        config=_glm_config(experts={"local_num_experts": 32})
    )


@pytest.mark.cpu_only
def test_mxfp4_w4a4_every_token_count_has_a_pipeline():
    """Every token count up to the ceiling of every geometry in the envelope
    runs on a shipped pipeline."""
    _, dispatch = _mxfp4_kernel_modules()
    for num_experts in (128, 256, 384):
        for hidden in (4096, 7168):
            for inter in range(256, 2049, 256):
                for split in (1, 2, 8, 16, 64):
                    g = dispatch.Geometry(
                        num_experts, 8, hidden, inter, num_experts // split
                    )
                    assert dispatch.uncovered_token_count(g, 16384) is None, g


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "num_tokens,inter,local,pipeline",
    [
        (1, 512, 256, "compact_decode"),
        (16, 512, 256, "compact_decode"),
        (24, 512, 256, "decode_multibox"),
        (48, 512, 256, "decode_multibox"),
        (49, 512, 256, "prefill_blocked"),
        (2048, 512, 256, "prefill_nmajor_medium"),
        (8192, 512, 256, "prefill_blocked"),
        (16, 256, 256, "compact_decode"),
        (17, 256, 256, "prefill_blocked"),
        (64, 256, 256, "prefill_blocked"),
        (128, 256, 256, "prefill_blocked"),
        (24, 1024, 256, "decode_bulk_multibox"),
        (2048, 2048, 256, "prefill_nmajor_wide"),
        (8, 2048, 32, "compact_decode"),
        (256, 2048, 32, "prefill_blocked"),
        (4096, 2048, 32, "prefill_ep"),
        (64, 512, 32, "small_batch"),
        (8, 2048, 4, "compact_decode"),
        (512, 2048, 16, "prefill_blocked"),
        (513, 2048, 16, "prefill_ep"),
        (9, 2048, 16, "prefill_blocked"),
        (8, 256, 128, "compact_decode"),
        (24, 256, 128, "compact_decode"),
        (25, 256, 128, "prefill_blocked"),
        (512, 256, 32, "prefill_blocked"),
        (513, 256, 32, "prefill_ep"),
    ],
)
def test_mxfp4_w4a4_pipeline_choice(num_tokens, inter, local, pipeline):
    _, dispatch = _mxfp4_kernel_modules()
    g = dispatch.Geometry(256, 8, 6144, inter, local)
    assert dispatch.pipeline_for(num_tokens, g) == pipeline


def _small_batch_layout(w1, s1, w2, s2, inter, hidden):
    """W13 / W2 as the small-batch pipelines first lay them out (a [64 up | 64
    gate] row interleave, then N-tile-major boxes [E][N/128][K/256][128][128 B])
    converted to k-step-major boxes, and their scale-factor atoms."""
    num_experts = w1.shape[0]
    idx = torch.arange(2 * inter).view(2, inter // 64, 64).permute(1, 0, 2).reshape(-1)

    def k_step_major(w, n, k):
        n_tile_major = (
            w.reshape(num_experts, n // 128, 128, k // 256, 128)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )
        return (
            n_tile_major.permute(0, 2, 1, 3, 4)
            .contiguous()
            .view(num_experts, n, k // 2)
        )

    def sf_atoms(s):
        e, rows, kk = s.shape
        return (
            s.reshape(e, rows // 128, 4, 32, kk // 4, 4)
            .permute(0, 1, 4, 3, 2, 5)
            .contiguous()
            .reshape(e, rows, kk)
        )

    return (
        k_step_major(w1.index_select(1, idx), 2 * inter, hidden),
        sf_atoms(s1.index_select(1, idx)),
        k_step_major(w2, hidden, inter),
        sf_atoms(s2),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("hidden,inter", [(512, 256), (1024, 768)])
def test_mxfp4_w4a4_one_weight_layout(hidden, inter):
    """The prepared layout is the one every pipeline reads: the small-batch
    pipelines' layout converted to k-step-major boxes, which is also the blocked
    pipelines' (row interleave, k-step-major slabs, scale-factor atom order)."""
    _, dispatch = _mxfp4_kernel_modules()
    g = torch.Generator().manual_seed(0)
    num_experts = 3

    def rand(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)

    w1 = rand(num_experts, 2 * inter, hidden // 2)
    s1 = rand(num_experts, 2 * inter, hidden // 32)
    w2 = rand(num_experts, hidden, inter // 2)
    s2 = rand(num_experts, hidden, inter // 32)
    got = dispatch.prepare_weights(w1, s1, w2, s2, inter)
    want = _small_batch_layout(w1, s1, w2, s2, inter, hidden)
    for key, ref in zip(("w13", "w13_sf", "w2", "w2_sf"), want, strict=True):
        assert torch.equal(got[key], ref), key
    # One byte by hand: expert 1, gate row 70 sits in N tile 1 at row 64 + 6
    # (row 198), and byte 200 of the row is byte 72 of k-step 1.
    row = 128 * 1 + 64 + 6
    flat = got["w13"].view(num_experts, -1)[1]
    assert flat[1 * (2 * inter) * 128 + row * 128 + 72] == w1[1, inter + 70, 200]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "num_tokens,ceiling,sizes",
    [
        (1, 16384, [1]),
        (16384, 16384, [16384]),
        (16385, 16384, [16384, 1]),
        (32768, 16384, [16384, 16384]),
        (50000, 16384, [16384] * 3 + [848]),
        (65536, 16384, [16384] * 4),
        (9000, 4096, [4096, 4096, 808]),
    ],
)
def test_mxfp4_w4a4_token_slices(num_tokens, ceiling, sizes):
    """A call above the launch ceiling runs as full slices of the ceiling and
    the remainder, covering every row once, in order."""
    kernel, _ = _mxfp4_kernel_modules()
    slices = kernel.token_slices(num_tokens, ceiling)
    assert [end - start for start, end in slices] == sizes
    assert slices[0][0] == 0 and slices[-1][1] == num_tokens
    assert all(a[1] == b[0] for a, b in zip(slices, slices[1:], strict=False))
    assert max(sizes) <= ceiling


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "max_tokens,ceiling", [(1, 1), (8192, 8192), (16384, 16384), (65536, 16384)]
)
def test_mxfp4_w4a4_launch_ceiling(max_tokens, ceiling):
    """The pipelines (and workspaces) are built for the layer's token ceiling up
    to the envelope's ``max_tokens``; a larger ceiling adds no workspace."""
    kernel, _ = _mxfp4_kernel_modules()
    assert kernel.load_envelope()["max_tokens"] == 16384
    assert kernel.launch_ceiling(_glm_config(max_tokens=max_tokens)) == ceiling


@pytest.mark.cpu_only
def test_mxfp4_w4a4_shard_outside_the_envelope_is_named(monkeypatch):
    """An expert-parallel shard thinner than the envelope's slice is refused by
    the kernel's configuration guard with the served slice named (the layer has
    no other MXFP4 x MXFP4 backend for shards on SM100 / SM103)."""
    kernel, _ = _mxfp4_kernel_modules()
    monkeypatch.setattr(kernel, "cute_dsl_available", lambda: True)
    split = kernel.load_envelope()["expert_parallel_max_split"]
    local = 256 // (2 * split)
    got = kernel.config_rejection(
        _glm_config(experts={"local_num_experts": local, "local_expert_offset": local}),
        100,
    )
    assert (
        got is not None and f"1/{split}" in got and f"local_num_experts={local}" in got
    )


@pytest.mark.cpu_only
def test_mxfp4_w4a4_failed_build_releases_its_workspaces(monkeypatch):
    """A group whose preparation fails keeps its error but none of the
    workspaces allocated before the failure, and a later prepare raises that
    error without preparing again."""
    _, dispatch = _mxfp4_kernel_modules()
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    group = dispatch.Group(
        torch.device("cuda", 0), dispatch.Geometry(256, 8, 6144, 512, 256), 64, 148
    )
    attempts = []

    def fail_after_allocating(weights):
        attempts.append(weights)
        group.arenas["compact_decode"] = {"counts": torch.zeros(256, dtype=torch.int32)}
        group.derived["compact_decode"] = {"g_tmap": torch.zeros(16)}
        group.dummies = {"ids": torch.zeros(64, 8, dtype=torch.int32)}
        group._plans[1] = ("compact_decode",)
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(group, "_prepare", fail_after_allocating)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            group.prepare({})
        assert group.state == "failed" and "CUDA out of memory" in group.error
        assert group.arenas == {} and group.derived == {} and group.dummies == {}
        assert not group._plans and group.workspace_bytes() == 0
    assert len(attempts) == 1


@pytest.mark.cpu_only
def test_mxfp4_w4a4_failed_build_is_recorded_once(monkeypatch):
    """A build that fails is one entry of ``precompile_errors``: every later
    call of the layer re-raises the group's recorded error without a new
    entry."""
    kernel, dispatch = _mxfp4_kernel_modules()
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    group = dispatch.Group(
        torch.device("cuda", 0), dispatch.Geometry(256, 8, 6144, 512, 256), 64, 148
    )

    def fail(weights):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(group, "_prepare", fail)
    monkeypatch.setattr(kernel, "_group", lambda device, config, view: group)
    kernel._reset_for_tests()
    try:
        bound = kernel.Mxfp4W4a4Sm100Kernel(_glm_config(), torch.device("cuda", 0))
        w2 = torch.empty(256, 6144, 256, dtype=torch.uint8)
        for _ in range(3):
            with pytest.raises(RuntimeError, match="failed to build"):
                bound._build(None, None, w2, None)
        errors = kernel.stats()["precompile_errors"]
        assert len(errors) == 1 and "CUDA out of memory" in errors[0]["error"]
    finally:
        kernel._reset_for_tests()


@pytest.mark.cpu_only
def test_mxfp4_w4a4_capture_is_checked_on_the_layer_device(monkeypatch):
    """A capture on the layer's device is seen while another device is current:
    the kernel admits the call without building, and an unbuilt layer's call
    raises instead of building inside the capture."""
    kernel, _ = _mxfp4_kernel_modules()
    current = [0]  # device 0 is current; device 1 is capturing

    class _device:
        def __init__(self, index):
            self.index = index

        def __enter__(self):
            self.previous, current[0] = current[0], self.index

        def __exit__(self, *exc):
            current[0] = self.previous

    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(torch.cuda, "device", _device)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: current[0] == 1
    )
    assert specialized.kernel.is_capturing(torch.device("cuda", 1))
    assert not specialized.kernel.is_capturing(torch.device("cuda", 0))
    assert not specialized.kernel.is_capturing() and current[0] == 0

    monkeypatch.setattr(kernel, "_contract_rejection", lambda *args: None)
    bound = kernel.Mxfp4W4a4Sm100Kernel(_glm_config(), torch.device("cuda", 1))
    builds = []
    monkeypatch.setattr(bound, "_build", lambda *w: builds.append(w))
    view = {"hidden_size": 6144, "w1_weight": None, "w1_weight_sf": None}
    view.update(w2_weight=None, w2_weight_sf=None)
    kernel._reset_for_tests()
    try:
        assert bound.accepts(SimpleNamespace(), view) and builds == []
        hidden = torch.empty(4, 6144, dtype=torch.bfloat16)
        inputs = [hidden, None, None, None, None, None, None, None, None, hidden]
        with pytest.raises(RuntimeError, match="not built"):
            bound.forward(inputs)
        assert builds == []
    finally:
        kernel._reset_for_tests()


@pytest.mark.cpu_only
def test_mxfp4_w4a4_concurrent_builds_keep_their_quantise_switch(monkeypatch):
    """Builds of two prefill_nmajor_medium plans on two threads (groups of two
    geometries prepared concurrently) each trace with their own QS_PRE_WRITE:
    the second build cannot change the switch while the first is tracing."""
    import importlib
    import threading

    pytest.importorskip("cutlass")
    _, dispatch = _mxfp4_kernel_modules()
    module = importlib.import_module(
        f"{dispatch.__package__}.programs.prefill_nmajor_medium"
    )
    monkeypatch.setattr(module, "QS_PRE_WRITE", module.QS_PRE_WRITE)
    first_tracing, second_started = threading.Event(), threading.Event()
    seen = {}

    def trace(*args, tag, **options):
        if tag == "first":
            first_tracing.set()
            # without the lock the second build runs now and flips the switch
            second_started.wait(timeout=0.5)
        else:
            second_started.set()
        seen[tag] = module.QS_PRE_WRITE

    monkeypatch.setattr(module, "_compile", trace)
    first = threading.Thread(
        target=module._build, args=(True,), kwargs={"tag": "first"}
    )
    second = threading.Thread(
        target=module._build, args=(False,), kwargs={"tag": "second"}
    )
    first.start()
    assert first_tracing.wait(timeout=30)
    second.start()
    first.join(timeout=30)
    second.join(timeout=30)
    assert seen == {"first": True, "second": False}


def _launch_pdl_flags(source: str):
    """``{class name: use_pdl}`` of every ``.launch(...)`` call in a pipeline
    module's classes, with a module-level boolean constant resolved."""
    import ast

    tree = ast.parse(source)
    consts = {
        t.id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
        for t in node.targets
        if isinstance(t, ast.Name)
    }
    flags = {}
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        for call in ast.walk(cls):
            if not (
                isinstance(call, ast.Call)
                and getattr(call.func, "attr", None) == "launch"
            ):
                continue
            for kw in call.keywords:
                if kw.arg == "use_pdl":
                    v = kw.value
                    flags[cls.name] = (
                        v.value
                        if isinstance(v, ast.Constant)
                        else consts.get(getattr(v, "id", None), ast.unparse(v))
                    )
    return flags


@pytest.mark.cpu_only
def test_mxfp4_w4a4_decode_multibox_finalize_launches_without_programmatic_dependent_launch():
    """decode_multibox (the full-local pipeline of 17 to 48 tokens at TP4)
    launches its Finalize without programmatic dependent launch, and its routing,
    scatter and two grouped GEMMs with it: with every launch using it, MTP
    speculative decoding under vLLM (GLM-5.3-MXFP4, GB300, TP4) intermittently got
    corrupted MoE rows; with only Finalize launched without it, every run was
    clean, at the speed of the all-PDL pipeline. The corruption needed, together,
    a call of 33 to 48 tokens (several A boxes per expert tile), GEMM2's first-tile
    W2 / SFB loads issued before its dependency wait, and both GEMM2 and Finalize
    launched with it; GEMM1's and Scatter's launches did not matter. Each of the
    four launches is checked, so that a change to any of them is deliberate."""
    import os

    _, dispatch = _mxfp4_kernel_modules()
    path = os.path.join(
        os.path.dirname(dispatch.__file__), "programs", "decode_multibox.py"
    )
    with open(path) as f:
        flags = _launch_pdl_flags(f.read())
    assert flags == {
        "RouteQuant": True,
        "Scatter": True,
        "Finalize": False,
        "MoEGemm": True,
    }, flags


_PREFILL_PIPELINES = (
    "prefill_blocked",
    "prefill_ep",
    "prefill_nmajor_medium",
    "prefill_nmajor_wide",
)


def _grouped_gemm_kernel(name: str):
    """The AST of ``GroupedMxf4Gemm.kernel`` in pipeline module ``name`` and its
    attribute calls (``obj.attr(...)``)."""
    import ast
    import os

    _, dispatch = _mxfp4_kernel_modules()
    path = os.path.join(os.path.dirname(dispatch.__file__), "programs", f"{name}.py")
    with open(path) as f:
        tree = ast.parse(f.read())
    (gemm,) = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "GroupedMxf4Gemm"
    ]
    (kernel,) = [
        n for n in gemm.body if isinstance(n, ast.FunctionDef) and n.name == "kernel"
    ]
    calls = [
        c
        for c in ast.walk(kernel)
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
    ]
    return kernel, calls


@pytest.mark.cpu_only
@pytest.mark.parametrize("name", _PREFILL_PIPELINES)
def test_mxfp4_w4a4_prefill_gemms_load_no_stage_before_their_dependency_wait(name):
    """The grouped GEMMs of the prefill pipelines (launched with programmatic
    dependent launch) acquire and load their ring stages only after their
    grid-dependency wait, from the tile map as read after it: before the wait
    GEMM2 only prefetches its first tile's weight boxes into L2 (a hint, chosen
    from a pre-wait read of the map), so a tile count or expert id read before
    the wait cannot decide what a stage holds."""
    _, calls = _grouped_gemm_kernel(name)
    wait = min(c.lineno for c in calls if c.func.attr == "griddepcontrol_wait")
    early = {c.func.attr for c in calls if c.lineno < wait}
    assert not early & {"copy", "producer_acquire"}, (name, sorted(early))
    assert "prefetch" in early, name


@pytest.mark.cpu_only
@pytest.mark.parametrize("name", ("prefill_nmajor_medium", "prefill_nmajor_wide"))
def test_mxfp4_w4a4_nmajor_finalize_is_released_after_this_calls_flag(name):
    """In the N-major pipelines the finalize overlaps GEMM2 and polls GEMM2's
    started flag and column counters (dep[], reset by the call's scan). GEMM2
    releases the finalize (its dependent launch) only after its own
    grid-dependency wait and, in CTA 0, after publishing this call's flag (a
    release add, then a GPU-scope fence): the finalize cannot start while the
    flag and counters of the previous call are still set."""
    import ast

    kernel, calls = _grouped_gemm_kernel(name)
    wait = min(c.lineno for c in calls if c.func.attr == "griddepcontrol_wait")
    (nm_sig,) = [
        n
        for n in ast.walk(kernel)
        if isinstance(n, ast.If)
        and ast.unparse(n.test) == "cutlass.const_expr(self.nm_sig)"
        and n.lineno > wait
        and any(
            isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "atomic_add"
            for c in ast.walk(n)
        )
    ]
    order = [
        c.func.attr
        for c in sorted(
            (c for c in ast.walk(nm_sig) if isinstance(c, ast.Call)),
            key=lambda c: c.lineno,
        )
        if isinstance(c.func, ast.Attribute)
        and c.func.attr
        in ("atomic_add", "fence_acq_rel_gpu", "griddepcontrol_launch_dependents")
    ]
    assert order == [
        "atomic_add",
        "fence_acq_rel_gpu",
        "griddepcontrol_launch_dependents",
        "griddepcontrol_launch_dependents",
    ], (name, order)
    # the entry-time release (before the wait) excludes the N-major GEMM2
    for c in calls:
        if c.func.attr == "griddepcontrol_launch_dependents" and c.lineno < wait:
            guards = [
                ast.unparse(n.test)
                for n in ast.walk(kernel)
                if isinstance(n, ast.If)
                and n.lineno < c.lineno <= max(s.end_lineno for s in n.body)
            ]
            assert any("not self.nm_sig" in g for g in guards), (name, guards)
