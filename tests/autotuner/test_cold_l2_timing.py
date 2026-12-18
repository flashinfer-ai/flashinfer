"""Cold-L2 graph samples are timed by %globaltimer stamps inside the graph."""

import math

import pytest
import torch

import flashinfer.autotuner.autotuner as autotuner_module
from flashinfer.autotuner import TuningConfig
from flashinfer.autotuner._graph_timing import EventSamples, StampSamples
from flashinfer.utils import get_globaltimer_kernel

from .utils import DummyRunner, reset_autotuner

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _stamp():
    stamp = get_globaltimer_kernel()
    if stamp is None:
        pytest.skip("could not JIT-build the %globaltimer stamp kernel")
    return stamp


def test_stamps_read_longer_work_as_longer():
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)

    def median_ms(matmuls):
        clock = StampSamples(8, _stamp(), a.device)
        torch.mm(a, a)  # cuBLAS must be initialized before capture.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            clock.capture(lambda: [torch.mm(a, a) for _ in range(matmuls)])
        graph.replay()
        for index in range(8):
            clock.launch(index, graph.replay)
        torch.cuda.synchronize()
        samples = clock.milliseconds(8)
        assert all(math.isfinite(s) and s > 0 for s in samples)
        return sorted(samples)[4]

    assert median_ms(20) > median_ms(2)


class _AddRunner(DummyRunner):
    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        torch.add(inputs[0], 1, out=inputs[1])
        return inputs[1]


@pytest.mark.parametrize(
    "env,clock", [(None, StampSamples), ("cuda_event", EventSamples)]
)
def test_cold_graph_profiling_uses_selected_clock(monkeypatch, env, clock):
    if env is None:
        _stamp()
        monkeypatch.delenv("FLASHINFER_AUTOTUNE_TIMER", raising=False)
    else:
        monkeypatch.setenv("FLASHINFER_AUTOTUNE_TIMER", env)
    used = []
    for cls in (EventSamples, StampSamples):

        def spy(*args, cls=cls, **kwargs):
            used.append(cls)
            return cls(*args, **kwargs)

        monkeypatch.setattr(autotuner_module, cls.__name__, spy)

    tuner = reset_autotuner()
    inputs = [torch.ones(1024, device="cuda"), torch.empty(1024, device="cuda")]
    config = TuningConfig(use_cuda_graph=True, use_cold_l2_cache=True)
    latency = tuner._profile_single_kernel(
        _AddRunner(valid_tactics=(0,)), inputs, 0, config
    )

    assert used == [clock]
    assert math.isfinite(latency) and latency > 0
    assert torch.equal(inputs[1], inputs[0] + 1)


def test_eager_cold_profiling_keeps_events(monkeypatch):
    monkeypatch.delenv("FLASHINFER_AUTOTUNE_TIMER", raising=False)
    used = []

    def spy(*args, **kwargs):
        used.append(EventSamples)
        return EventSamples(*args, **kwargs)

    monkeypatch.setattr(autotuner_module, "EventSamples", spy)
    tuner = reset_autotuner()
    inputs = [torch.ones(1024, device="cuda"), torch.empty(1024, device="cuda")]
    config = TuningConfig(use_cuda_graph=False, use_cold_l2_cache=True)
    latency = tuner._profile_single_kernel(
        _AddRunner(valid_tactics=(0,)), inputs, 0, config
    )

    assert used == [EventSamples]
    assert math.isfinite(latency) and latency > 0
