"""Cold-L2 graph samples record which timer ranked them."""

from dataclasses import replace

import pytest

import flashinfer.autotuner.autotuner as autotuner_module
from flashinfer.autotuner import AutoTuner, TuningConfig

COLD_GRAPH = TuningConfig(use_cuda_graph=True, use_cold_l2_cache=True)


def _stamp(tensor):
    pass


def _timer(config):
    policy = AutoTuner._profiling_policy(config)
    fields = dict(zip(policy[::2], policy[1::2], strict=True))
    return fields.get("cold_l2_timer")


@pytest.fixture
def stamp_builds(monkeypatch):
    monkeypatch.setattr(autotuner_module, "get_globaltimer_kernel", lambda: _stamp)


@pytest.mark.parametrize(
    "env,timer",
    [
        (None, "globaltimer"),
        ("globaltimer", "globaltimer"),
        ("cuda_event", "cuda_event"),
    ],
)
def test_cold_graph_provenance_names_timer(monkeypatch, stamp_builds, env, timer):
    if env is None:
        monkeypatch.delenv("FLASHINFER_AUTOTUNE_TIMER", raising=False)
    else:
        monkeypatch.setenv("FLASHINFER_AUTOTUNE_TIMER", env)
    assert _timer(COLD_GRAPH) == timer


def test_failed_stamp_build_is_recorded_as_events(monkeypatch):
    monkeypatch.delenv("FLASHINFER_AUTOTUNE_TIMER", raising=False)
    monkeypatch.setattr(autotuner_module, "get_globaltimer_kernel", lambda: None)
    assert _timer(COLD_GRAPH) == "cuda_event"


@pytest.mark.parametrize(
    "config",
    [
        replace(COLD_GRAPH, use_cuda_graph=False),
        replace(COLD_GRAPH, use_cold_l2_cache=False),
    ],
)
def test_other_paths_keep_their_provenance(stamp_builds, config):
    assert _timer(config) is None


def test_timer_change_remeasures_cold_graph_winners(monkeypatch, stamp_builds):
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_TIMER", "cuda_event")
    events = AutoTuner._profiling_policy(COLD_GRAPH)
    monkeypatch.delenv("FLASHINFER_AUTOTUNE_TIMER")
    assert AutoTuner._profiling_policy(COLD_GRAPH) != events


def test_cuda_event_skips_stamp_kernel_build(monkeypatch):
    def fail_build():
        raise AssertionError("stamp kernel built although events were forced")

    monkeypatch.setenv("FLASHINFER_AUTOTUNE_TIMER", "cuda_event")
    monkeypatch.setattr(autotuner_module, "get_globaltimer_kernel", fail_build)
    assert autotuner_module._cold_l2_stamp() is None
