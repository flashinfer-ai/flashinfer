"""Adaptive eager stream delay: sized from host launch cost, full delay when starved."""

import time

import pytest
import torch

from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig
from flashinfer.autotuner import autotuner as autotuner_module


class AddRunner(TunableRunner):
    """Launches one small kernel; host-spins ``slow_us`` once past ``fast_calls``."""

    def __init__(self, fast_calls=None, slow_us=0.0):
        self.calls = 0
        self.fast_calls = fast_calls
        self.slow_us = slow_us

    def get_valid_tactics(self, inputs, profile):
        return [0]

    def forward(self, inputs, tactic=-1, **kwargs):
        self.calls += 1
        if self.fast_calls is not None and self.calls > self.fast_calls:
            end = time.perf_counter() + self.slow_us * 1e-6
            while time.perf_counter() < end:
                pass
        return inputs[0] + 1


@pytest.fixture
def delays(monkeypatch):
    seen = []
    real = autotuner_module.delay_kernel

    def record(us):
        seen.append(us)
        real(us)

    monkeypatch.setattr(autotuner_module, "delay_kernel", record)
    return seen


def _profile(tuner, runner):
    x = torch.zeros(256, device="cuda")
    return tuner._profile_single_kernel(runner, [x], 0, TuningConfig())


def test_adaptive_delay_is_short_for_cheap_launches(delays):
    tuner = AutoTuner(warmup=3, repeat=10)
    assert _profile(tuner, AddRunner()) < float("inf")
    assert tuner._MIN_ADAPTIVE_DELAY_MICRO_SECS <= delays[0] < 5000
    # A host stall on a loaded runner may starve the short window once; the
    # only allowed follow-up is the full-delay retry.
    assert delays[1:] in ([], [5000])
    assert tuner.stream_delay_retries == len(delays) - 1


def test_fixed_delay_when_adaptive_off(delays):
    tuner = AutoTuner(warmup=3, repeat=10, adaptive_stream_delay=False)
    _profile(tuner, AddRunner())
    assert delays == [5000]


def test_starved_measurement_is_repeated_with_full_delay(delays):
    # Warmup calls are cheap, timed calls cost 1 ms of host time each: the
    # short delay cannot cover the enqueue, so the window is re-measured.
    tuner = AutoTuner(warmup=3, repeat=10, stream_delay_micro_secs=50_000)
    _profile(tuner, AddRunner(fast_calls=3, slow_us=1000))
    assert tuner.stream_delay_retries == 1
    assert delays[0] < 5000 and delays[-1] == 50_000
