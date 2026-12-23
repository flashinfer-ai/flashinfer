"""CPU-only argument routing; the GPU timers themselves are call spies."""

import inspect
import sys
import warnings
from typing import Any

import pytest

from flashinfer.testing import utils


@pytest.mark.parametrize("count", [1, 8, 17])
def test_cupti_request_preserves_graph_iterations(monkeypatch, count):
    seen: dict[str, Any] = {}
    times = [0.125]

    def timer(**kwargs):
        seen.update(kwargs)
        return times

    monkeypatch.setattr(utils, "bench_gpu_time_with_cupti", timer)
    assert (
        utils.bench_gpu_time(
            lambda: None,
            enable_cupti=True,
            use_cuda_graph=True,
            num_iters_within_graph=count,
            cold_l2_cache=False,
        )
        is times
    )
    assert seen["num_iters_within_graph"] == count


@pytest.mark.parametrize("count", [1, 8, 17])
def test_direct_event_graph_preserves_iterations(monkeypatch, count):
    seen: dict[str, Any] = {}
    times = [0.125]

    def timer(**kwargs):
        seen.update(kwargs)
        return times

    monkeypatch.setattr(utils, "bench_gpu_time_with_cudagraph", timer)
    assert (
        utils.bench_gpu_time(
            lambda: None,
            enable_cupti=False,
            use_cuda_graph=True,
            num_iters_within_graph=count,
            cold_l2_cache=False,
        )
        is times
    )
    assert seen["num_iters_within_graph"] == count


@pytest.mark.parametrize("count", [1, 8, 17])
def test_missing_cupti_graph_fallback_preserves_iterations(monkeypatch, count):
    seen: dict[str, Any] = {}
    times = [0.125]
    original_cupti_timer = utils.bench_gpu_time_with_cupti
    graph_signature = inspect.signature(utils.bench_gpu_time_with_cudagraph)

    def timer(**kwargs):
        bound = graph_signature.bind_partial(**kwargs)
        bound.apply_defaults()
        seen.update(bound.arguments)
        return times

    def without_l2_probe(**kwargs):
        # These public options bypass the GPU-only L2 query before fallback.
        return original_cupti_timer(
            **kwargs, l2_flush=False, l2_flush_size_mb=1, l2_flush_device="cpu"
        )

    # Model only an unavailable optional dependency, not a GPU capability.
    monkeypatch.setitem(sys.modules, "cupti", None)
    monkeypatch.setattr(utils, "bench_gpu_time_with_cupti", without_l2_probe)
    monkeypatch.setattr(utils, "bench_gpu_time_with_cudagraph", timer)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore", DeprecationWarning)
        result = utils.bench_gpu_time(
            lambda: None,
            enable_cupti=True,
            use_cuda_graph=True,
            num_iters_within_graph=count,
            cold_l2_cache=False,
        )
    assert result is times
    assert seen["num_iters_within_graph"] == count
    assert any("Falling back to CUDA events" in str(w.message) for w in caught)
