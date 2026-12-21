# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""First-use timer setup must precede candidate warmup."""

import importlib
from types import SimpleNamespace

import pytest
import torch

from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2
from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig, autotune

_READY_DELAY_MODULE = SimpleNamespace(delay_kernel=lambda us: None)


@pytest.mark.parametrize(
    "graph,cold,individual,timer,delay,expected",
    [
        (False, False, False, "events", 100, True),
        (True, False, False, "events", 100, True),
        (False, True, False, "events", 100, True),
        (True, True, True, "events", 100, True),
        (False, False, True, "events", 100, True),
        (True, False, True, "events", 100, False),
        (False, False, False, "events_no_delay", 100, False),
        (False, True, False, "events_no_delay", 100, True),
        (True, False, False, "events", 0, False),
        (False, False, False, "events", 0, False),
    ],
)
def test_delay_helper_prepared_before_warmup(
    monkeypatch, graph, cold, individual, timer, delay, expected
):
    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, stream_delay_micro_secs=delay)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(tuner, "_CUDA_GRAPH_DELAY_MICRO_SECS", delay)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    prepared = []

    def prepare_delay_module():
        prepared.append(True)
        return _READY_DELAY_MODULE

    monkeypatch.setattr(implementation, "get_trtllm_utils_module", prepare_delay_module)

    class ReachedWarmup(Exception):
        pass

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0]

        def forward(self, inputs, tactic=-1, **kwargs):
            assert prepared == ([True] if expected else [])
            raise ReachedWarmup

    config = TuningConfig(
        use_cuda_graph=graph,
        use_cold_l2_cache=cold,
        use_cuda_graph_individual_timing=individual,
    )
    inputs = [torch.ones(1)]
    with (
        autotune_v2(
            persistent_cache=False, measurement_policy=MeasurementPolicy(_timer=timer)
        ),
        pytest.raises(ReachedWarmup),
    ):
        tuner._profile_single_kernel(
            Runner(), inputs, 0, config, input_tensor_batches=[inputs]
        )


def test_cupti_does_not_prepare_delay_helper(monkeypatch):
    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(implementation, "_load_cupti", lambda: object())
    monkeypatch.setattr(tuner, "_profile_single_kernel_cupti", lambda *a, **kw: 1.0)
    prepared = []

    def prepare_delay_module():
        prepared.append(True)
        return _READY_DELAY_MODULE

    monkeypatch.setattr(implementation, "get_trtllm_utils_module", prepare_delay_module)
    with autotune_v2(
        persistent_cache=False, measurement_policy=MeasurementPolicy(_timer="cupti")
    ):
        assert (
            tuner._profile_single_kernel(object(), [torch.ones(1)], 0, TuningConfig())
            == 1.0
        )
    assert not prepared


def test_delay_helper_failure_still_reaches_group_reduction(monkeypatch):
    import math
    import torch.distributed as dist
    import torch.distributed.distributed_c10d as c10d

    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(implementation, "_tune_process_group", object())
    # The reduction picks its tensor device from the group; the fake group here
    # is a plain object, so stub the lookup to the CPU device a gloo group uses.
    monkeypatch.setattr(c10d, "_get_object_coll_device", lambda group: "cpu")
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    reduced = []
    monkeypatch.setattr(
        dist, "all_reduce", lambda value, **kw: reduced.append(value.item())
    )

    def fail_setup():
        raise RuntimeError("timer module setup failed")

    monkeypatch.setattr(implementation, "get_trtllm_utils_module", fail_setup)
    inputs = [torch.ones(1)]
    with pytest.raises(RuntimeError, match="timer module setup failed"):
        tuner._profile_single_kernel(
            object(), inputs, 0, TuningConfig(), input_tensor_batches=[inputs]
        )
    assert len(reduced) == 1 and math.isinf(reduced[0])


def test_choose_one_propagates_delay_helper_failure_without_marking_tactics_failed(
    monkeypatch,
):
    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)

    calls = 0

    def fail_setup():
        nonlocal calls
        calls += 1
        raise RuntimeError("timer module setup failed")

    monkeypatch.setattr(implementation, "get_trtllm_utils_module", fail_setup)

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1, 2]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    inputs = [torch.ones(1)]
    with (
        autotune_v2(persistent_cache=False),
        pytest.raises(RuntimeError, match="timer module setup failed"),
    ):
        tuner.choose_one("delay_helper_test_op", [Runner()], TuningConfig(), inputs)

    assert calls == 1
    assert not tuner.stats.failed_tactics
    assert not tuner.stats.failed_profiling_count
    assert not tuner._sync_delay_helper_across_group


def test_choose_one_delay_helper_failure_synchronizes_tuning_group(monkeypatch):
    import math
    import torch.distributed as dist
    import torch.distributed.distributed_c10d as c10d

    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(implementation, "_tune_process_group", object())
    monkeypatch.setattr(c10d, "_get_object_coll_device", lambda group: "cpu")
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)

    tactic_reductions = []

    def fake_all_reduce(value, **kw):
        if value.dtype == torch.float64 and value.numel() == 1:
            tactic_reductions.append(value.item())

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    calls = 0

    def fail_setup():
        nonlocal calls
        calls += 1
        raise RuntimeError("timer module setup failed")

    monkeypatch.setattr(implementation, "get_trtllm_utils_module", fail_setup)

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1, 2]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    inputs = [torch.ones(1)]
    with (
        autotune_v2(persistent_cache=False),
        pytest.raises(
            implementation._TuningGroupError,
            match="delay_helper_setup.*timer module setup failed",
        ),
    ):
        tuner.choose_one("delay_helper_group_op", [Runner()], TuningConfig(), inputs)

    assert calls == 1
    # Delay-helper setup fails coherently across all ranks on the first tactic.
    assert len(tactic_reductions) == 1
    assert math.isinf(tactic_reductions[0])
    assert not tuner.stats.failed_tactics
    assert not tuner.stats.failed_profiling_count
    assert not tuner._sync_delay_helper_across_group


def test_rank_tactics_propagates_delay_helper_failure(monkeypatch):
    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)

    calls = 0

    def fail_setup():
        nonlocal calls
        calls += 1
        raise RuntimeError("timer module setup failed")

    monkeypatch.setattr(implementation, "get_trtllm_utils_module", fail_setup)

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1, 2]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    inputs = [torch.ones(1)]
    with (
        autotune_v2(persistent_cache=False),
        pytest.raises(RuntimeError, match="timer module setup failed"),
    ):
        tuner.rank_tactics(
            "delay_helper_rank_op", [Runner()], TuningConfig(), inputs, k=2
        )

    assert calls == 1
    assert not tuner._sync_delay_helper_across_group


def test_choose_one_preserves_oom_fallback_on_delay_helper_setup(monkeypatch):
    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def fail_oom():
        raise MemoryError("host OOM during delay helper build")

    monkeypatch.setattr(implementation, "get_trtllm_utils_module", fail_oom)

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    runner = Runner()
    with autotune_v2(persistent_cache=False):
        selected_runner, selected_tactic = tuner.choose_one(
            "delay_helper_oom_op", [runner], TuningConfig(), [torch.ones(1)]
        )

    assert selected_runner is runner
    assert selected_tactic == -1
    assert not tuner._sync_delay_helper_across_group


def test_choose_one_preserves_missing_jit_cache_error_on_delay_helper(monkeypatch):
    from flashinfer.jit.core import MissingJITCacheError

    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)

    sentinel_spec = object()
    calls = 0

    def fail_missing_cache():
        nonlocal calls
        calls += 1
        raise MissingJITCacheError("trtllm_utils missing", spec=sentinel_spec)

    monkeypatch.setattr(implementation, "get_trtllm_utils_module", fail_missing_cache)

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    with (
        autotune_v2(persistent_cache=False),
        pytest.raises(MissingJITCacheError, match="trtllm_utils missing") as exc_info,
    ):
        tuner.choose_one(
            "delay_helper_missing_jit_op", [Runner()], TuningConfig(), [torch.ones(1)]
        )

    assert exc_info.value.spec is sentinel_spec
    assert calls == 1
    assert not tuner.stats.failed_tactics
    assert not tuner._sync_delay_helper_across_group


def test_choose_one_distributed_retime_propagates_delay_helper_failure(monkeypatch):
    import math
    import torch.distributed as dist
    import torch.distributed.distributed_c10d as c10d

    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(implementation, "_tune_process_group", object())
    monkeypatch.setattr(c10d, "_get_object_coll_device", lambda group: "cpu")
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)

    retime_reductions = []

    def fake_all_reduce(value, **kw):
        if value.dtype == torch.float64 and value.numel() == 1:
            retime_reductions.append(value.item())

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    # Succeed via CUPTI on initial timing (tactic 0 = 1.05ms, tactic 1 = 1.00ms -> near tie),
    # then fail CUPTI during near-tie retiming so it falls back to CUDA events + delay helper.
    cupti_times = iter([2.0, 1.05, 1.0])

    def fake_cupti_profile(*args, **kwargs):
        try:
            return next(cupti_times)
        except StopIteration as exc:
            raise implementation._CuptiInfraError("cupti busy during retime") from exc

    monkeypatch.setattr(implementation, "_load_cupti", lambda: object())
    monkeypatch.setattr(tuner, "_profile_single_kernel_cupti", fake_cupti_profile)

    delay_calls = 0

    def fail_setup():
        nonlocal delay_calls
        delay_calls += 1
        raise RuntimeError("delay helper failed in retime")

    monkeypatch.setattr(implementation, "get_trtllm_utils_module", fail_setup)

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    with (
        autotune(tie_tolerance=0.1),
        autotune_v2(
            persistent_cache=False,
            measurement_policy=MeasurementPolicy(_timer="cupti"),
        ),
    ):
        with pytest.raises(
            implementation._TuningGroupError,
            match="delay_helper_setup.*delay helper failed in retime",
        ):
            tuner.choose_one(
                "delay_helper_retime_group_op",
                [Runner()],
                TuningConfig(),
                [torch.ones(1)],
            )
        assert not tuner._winner_cache()

    assert delay_calls == 1
    # 3 initial CUPTI tactics (-1, 0, 1) + 1 failed retime call before aborting.
    assert len(retime_reductions) == 4
    assert math.isinf(retime_reductions[-1])
    assert not tuner._sync_delay_helper_across_group


def test_choose_one_skips_tactic_specific_missing_jit_cache_error(monkeypatch):
    import contextlib
    from flashinfer.jit.core import MissingJITCacheError

    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    class _FakeStream:
        def synchronize(self):
            pass

    class _FakeEvent:
        def __init__(self, enable_timing=False):
            pass

        def record(self, stream=None):
            pass

        def elapsed_time(self, other):
            return 1.0

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: None)
    tuner._use_global_timer = False
    monkeypatch.setattr(
        implementation, "get_trtllm_utils_module", lambda: _READY_DELAY_MODULE
    )
    monkeypatch.setattr(implementation, "delay_kernel", lambda us: None)
    monkeypatch.setattr(implementation, "_sticky_cuda_error", lambda: None)

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            if tactic == 0:
                raise MissingJITCacheError("uncached tactic 0")
            return inputs[0]

    runner = Runner()
    with autotune(True):
        selected_runner, selected_tactic = tuner.choose_one(
            "tactic_missing_jit_op",
            [runner],
            TuningConfig(use_cuda_graph=False),
            [torch.ones(1)],
        )

    assert selected_runner is runner
    assert selected_tactic == 1
    assert tuner.stats.failed_tactics.get("tactic_missing_jit_op::Runner") == {0}


def test_choose_one_distributed_delay_helper_failure_precedes_next_runner_oom(
    monkeypatch,
):
    import torch.distributed as dist
    import torch.distributed.distributed_c10d as c10d

    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(implementation, "_tune_process_group", object())
    monkeypatch.setattr(c10d, "_get_object_coll_device", lambda group: "cpu")
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "all_reduce", lambda value, **kw: None)

    def fail_setup():
        raise RuntimeError("timer module setup failed on runner 0")

    monkeypatch.setattr(implementation, "get_trtllm_utils_module", fail_setup)

    second_runner_called = False

    class FirstRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    class OomRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            nonlocal second_runner_called
            second_runner_called = True
            raise MemoryError("oom on second runner")

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    with (
        autotune(True),
        pytest.raises(
            implementation._TuningGroupError,
            match="delay_helper_setup.*timer module setup failed on runner 0",
        ),
    ):
        tuner.choose_one(
            "delay_helper_two_runners_op",
            [FirstRunner(), OomRunner()],
            TuningConfig(),
            [torch.ones(1)],
        )

    assert not second_runner_called
    assert not tuner._sync_delay_helper_across_group


def test_delay_helper_resolves_heterogeneous_aot_inside_setup_boundary(monkeypatch):
    from flashinfer.jit.core import MissingJITCacheError, _HeterogeneousAOTModule

    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)

    sentinel_spec = object()
    forward_calls = 0

    def missing_fallback():
        raise MissingJITCacheError(
            "missing heterogeneous trtllm_utils fallback", spec=sentinel_spec
        )

    hetero_module = _HeterogeneousAOTModule(
        loaded_modules=(), fallback_loader=missing_fallback
    )

    monkeypatch.setattr(
        implementation, "get_trtllm_utils_module", lambda: hetero_module
    )

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            nonlocal forward_calls
            forward_calls += 1
            return inputs[0]

    with (
        autotune_v2(persistent_cache=False),
        pytest.raises(
            MissingJITCacheError, match="missing heterogeneous trtllm_utils fallback"
        ) as exc_info,
    ):
        tuner.choose_one(
            "heterogeneous_delay_helper_op", [Runner()], TuningConfig(), [torch.ones(1)]
        )

    assert exc_info.value.spec is sentinel_spec
    assert forward_calls == 0
    assert not tuner.stats.failed_tactics


def test_distributed_raced_default_delay_helper_failure_precedes_moe_space_oom(
    monkeypatch,
):
    import contextlib
    import torch.distributed as dist
    import torch.distributed.distributed_c10d as c10d

    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(implementation, "_tune_process_group", object())
    monkeypatch.setattr(c10d, "_get_object_coll_device", lambda group: "cpu")
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "all_reduce", lambda value, **kw: None)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, obj, **kw: out.__setitem__(slice(None), [obj] * len(out)),
    )

    def fail_setup():
        raise RuntimeError("delay helper failed on raced default")

    monkeypatch.setattr(implementation, "get_trtllm_utils_module", fail_setup)

    space_called = False

    class FactorizedRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [(128, 0), (128, 1)]

        def get_factorized_tactic_space(self, inputs):
            nonlocal space_called
            space_called = True
            raise MemoryError("oom building factorized space")

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    runner = FactorizedRunner()
    cfg = TuningConfig(use_cuda_graph=False, use_cold_l2_cache=False)
    with (
        autotune(True, moe_search_strategy="factorized"),
        autotune_v2(persistent_cache=False),
        pytest.raises(
            implementation._TuningGroupError,
            match="delay_helper_setup.*delay helper failed on raced default",
        ),
    ):
        tuner.choose_one(
            "delay_helper_factorized_op",
            [runner],
            cfg,
            [torch.ones(1)],
        )

    assert not space_called
    assert not tuner._sync_delay_helper_across_group

    # Positive reachability check: once delay-helper setup succeeds, the
    # factorized tactic-space builder is actually reached and its OOM falls back.
    class _FakeStream:
        def synchronize(self):
            pass

    class _FakeEvent:
        def __init__(self, enable_timing=False):
            pass

        def record(self, stream=None):
            pass

        def elapsed_time(self, other):
            return 1.0

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: None)
    tuner._use_global_timer = False
    monkeypatch.setattr(
        implementation, "get_trtllm_utils_module", lambda: _READY_DELAY_MODULE
    )
    monkeypatch.setattr(implementation, "delay_kernel", lambda us: None)
    monkeypatch.setattr(implementation, "_sticky_cuda_error", lambda: None)

    with (
        autotune(True, moe_search_strategy="factorized"),
        autotune_v2(persistent_cache=False),
    ):
        selected_runner, selected_tactic = tuner.choose_one(
            "delay_helper_factorized_reachable_op",
            [runner],
            cfg,
            [torch.ones(1)],
        )

    assert space_called
    assert selected_runner is runner
    assert selected_tactic == -1


def test_delay_helper_oom_releases_input_tensors_without_gc(monkeypatch):
    import gc
    import weakref

    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def fail_oom():
        raise MemoryError("simulated delay helper OOM")

    monkeypatch.setattr(implementation, "get_trtllm_utils_module", fail_oom)

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    runner = Runner()
    cfg = TuningConfig(use_cuda_graph=False, use_cold_l2_cache=False)

    def run_once():
        tensor = torch.ones(16)
        ref = weakref.ref(tensor)
        with autotune(True):
            selected = tuner.choose_one(
                "delay_helper_oom_no_cycle_op", [runner], cfg, [tensor]
            )
        del tensor
        return ref, selected

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        tensor_ref, (selected_runner, selected_tactic) = run_once()
        assert selected_runner is runner
        assert selected_tactic == -1
        assert tensor_ref() is None
    finally:
        if gc_was_enabled:
            gc.enable()


_DELAY_HELPER_PARTICIPATION_MISMATCH_WORKER_SRC = r"""
import datetime, importlib, os, sys
from types import SimpleNamespace
import torch
import torch.distributed as dist

from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2
from flashinfer.autotuner import (
    AutoTuner,
    TunableRunner,
    TuningConfig,
    autotune,
    set_autotune_process_group,
)

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
store_file = os.environ["GLOO_STORE_FILE"]

implementation = importlib.import_module("flashinfer.autotuner.autotuner")

dist.init_process_group(
    backend="gloo",
    init_method="file://" + store_file,
    rank=rank,
    world_size=world_size,
    timeout=datetime.timedelta(seconds=30),
)
try:
    torch.cuda.is_current_stream_capturing = lambda: False
    torch.cuda.current_stream = lambda: None
    helper_calls = 0
    forward_calls = 0

    def unexpected_delay_helper():
        global helper_calls
        helper_calls += 1
        return SimpleNamespace(delay_kernel=lambda us: None)

    implementation.get_trtllm_utils_module = unexpected_delay_helper

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            global forward_calls
            forward_calls += 1
            return inputs[0]

    set_autotune_process_group(dist.group.WORLD)
    cfg = TuningConfig(use_cuda_graph=False, use_cold_l2_cache=False)

    cases = [
        ("policy_choose_one", "choose_one", "policy"),
        ("policy_rank_tactics", "rank_tactics", "policy"),
        ("delay_choose_one", "choose_one", "delay"),
        ("delay_rank_tactics", "rank_tactics", "delay"),
        ("tie_tolerance_choose_one", "choose_one", "tie_tolerance"),
    ]
    for case_name, method, mismatch in cases:
        delay_us = 100 if (mismatch != "delay" or rank == 0) else 0
        tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=delay_us)
        AutoTuner._instance = tuner
        policy = (
            MeasurementPolicy(execution_mode="auto" if rank == 0 else "eager")
            if mismatch == "policy"
            else None
        )
        tol = (0.2 if rank == 0 else 0.05) if mismatch == "tie_tolerance" else 0.0
        expected_phase = "profiles" if method == "choose_one" else "ranking_profile"
        try:
            if policy is not None:
                with autotune_v2(persistent_cache=False, measurement_policy=policy):
                    if method == "choose_one":
                        tuner.choose_one(case_name, [Runner()], cfg, [torch.ones(1)])
                    else:
                        tuner.rank_tactics(
                            case_name, [Runner()], cfg, [torch.ones(1)], k=2
                        )
            else:
                with autotune(True, tie_tolerance=tol):
                    if method == "choose_one":
                        tuner.choose_one(case_name, [Runner()], cfg, [torch.ones(1)])
                    else:
                        tuner.rank_tactics(
                            case_name, [Runner()], cfg, [torch.ones(1)], k=2
                        )
        except implementation._TuningGroupError as exc:
            assert expected_phase in str(exc), (case_name, str(exc))
            assert "mismatch" in str(exc), (case_name, str(exc))
            assert not tuner._winner_cache(), (case_name, tuner._winner_cache())
        else:
            sys.exit(f"rank {rank} {case_name}: expected _TuningGroupError")
        dist.barrier()

    assert helper_calls == 0, f"rank {rank}: delay helper called {helper_calls} times"
    assert forward_calls == 0, f"rank {rank}: forward called {forward_calls} times"
    print(f"rank {rank}: OK startup rejected all mismatches", flush=True)
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


def test_distributed_delay_helper_participation_mismatch_rejected_at_startup(tmp_path):
    import sys
    from tests.autotuner.distributed_utils import run_rank_workers

    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _DELAY_HELPER_PARTICIPATION_MISMATCH_WORKER_SRC]] * 2,
        timeout=60,
        GLOO_STORE_FILE=str(tmp_path / "gloo_rendezvous"),
    )
    assert all("OK startup rejected all mismatches" in out for out in outputs), (
        diagnostic
    )


_ASYMMETRIC_DELAY_HELPER_WORKER_SRC = r"""
import datetime, importlib, os, sys
from types import SimpleNamespace
import torch
import torch.distributed as dist

from flashinfer.autotuner import (
    AutoTuner,
    TunableRunner,
    TuningConfig,
    autotune,
    set_autotune_process_group,
)

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
store_file = os.environ["GLOO_STORE_FILE"]

implementation = importlib.import_module("flashinfer.autotuner.autotuner")

dist.init_process_group(
    backend="gloo",
    init_method="file://" + store_file,
    rank=rank,
    world_size=world_size,
    timeout=datetime.timedelta(seconds=30),
)
try:
    torch.cuda.is_current_stream_capturing = lambda: False
    torch.cuda.current_stream = lambda: None
    if rank == 0:
        def fail_setup():
            raise RuntimeError("rank 0 delay helper build failed")
        implementation.get_trtllm_utils_module = fail_setup
    else:
        implementation.get_trtllm_utils_module = lambda: SimpleNamespace(
            delay_kernel=lambda us: None
        )

    warmup_entered = False

    class CollectiveRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            global warmup_entered
            warmup_entered = True
            # Would hang forever if healthy rank 1 entered warmup after rank 0 failed setup.
            dist.barrier()
            return inputs[0]

    set_autotune_process_group(dist.group.WORLD)
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    AutoTuner._instance = tuner
    try:
        with autotune(True):
            tuner.choose_one(
                "asymmetric_delay_helper_op",
                [CollectiveRunner()],
                TuningConfig(),
                [torch.ones(1)],
            )
    except implementation._TuningGroupError as exc:
        assert "delay_helper_setup" in str(exc), str(exc)
        if rank == 0:
            assert "rank 0 delay helper build failed" in str(exc), str(exc)
        assert not warmup_entered, f"rank {rank} entered collective warmup"
        print(f"rank {rank}: OK aborted before warmup", flush=True)
    else:
        sys.exit(f"rank {rank}: expected _TuningGroupError")
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


def test_asymmetric_delay_helper_failure_aborts_before_collective_warmup(tmp_path):
    import sys
    from tests.autotuner.distributed_utils import run_rank_workers

    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _ASYMMETRIC_DELAY_HELPER_WORKER_SRC]] * 2,
        timeout=60,
        GLOO_STORE_FILE=str(tmp_path / "gloo_rendezvous"),
    )
    assert all("OK aborted before warmup" in out for out in outputs), diagnostic


_ASYMMETRIC_DELAY_HELPER_INTERRUPT_WORKER_SRC = r"""
import datetime, importlib, os, sys
from types import SimpleNamespace
import torch
import torch.distributed as dist

from flashinfer.autotuner import (
    AutoTuner,
    TunableRunner,
    TuningConfig,
    autotune,
    set_autotune_process_group,
)

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
store_file = os.environ["GLOO_STORE_FILE"]

implementation = importlib.import_module("flashinfer.autotuner.autotuner")

dist.init_process_group(
    backend="gloo",
    init_method="file://" + store_file,
    rank=rank,
    world_size=world_size,
    timeout=datetime.timedelta(seconds=30),
)
try:
    torch.cuda.is_current_stream_capturing = lambda: False
    torch.cuda.current_stream = lambda: None
    if rank == 0:
        def interrupt_setup():
            raise KeyboardInterrupt("interrupted setup")
        implementation.get_trtllm_utils_module = interrupt_setup
    else:
        implementation.get_trtllm_utils_module = lambda: SimpleNamespace(
            delay_kernel=lambda us: None
        )

    warmup_entered = False

    class CollectiveRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            global warmup_entered
            warmup_entered = True
            dist.barrier()
            return inputs[0]

    set_autotune_process_group(dist.group.WORLD)
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    AutoTuner._instance = tuner
    try:
        with autotune(True):
            tuner.choose_one(
                "asymmetric_delay_helper_interrupt_op",
                [CollectiveRunner()],
                TuningConfig(),
                [torch.ones(1)],
            )
    except KeyboardInterrupt as exc:
        if rank != 0:
            sys.exit(f"rank {rank}: unexpected KeyboardInterrupt: {exc}")
        assert "interrupted setup" in str(exc), str(exc)
        assert not warmup_entered, "rank 0 entered collective warmup"
        print("rank 0: OK interrupted cleanly", flush=True)
    except implementation._TuningGroupError as exc:
        if rank != 1:
            sys.exit(f"rank {rank}: expected KeyboardInterrupt, got {exc}")
        assert "delay_helper_setup" in str(exc), str(exc)
        assert not warmup_entered, "rank 1 entered collective warmup"
        print("rank 1: OK peer aborted before warmup", flush=True)
    else:
        sys.exit(f"rank {rank}: expected abort")
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


def test_asymmetric_delay_helper_keyboard_interrupt_aborts_peers_and_reraises(tmp_path):
    import sys
    from tests.autotuner.distributed_utils import run_rank_workers

    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _ASYMMETRIC_DELAY_HELPER_INTERRUPT_WORKER_SRC]] * 2,
        timeout=60,
        GLOO_STORE_FILE=str(tmp_path / "gloo_rendezvous"),
    )
    assert any("rank 0: OK interrupted cleanly" in out for out in outputs), diagnostic
    assert any("rank 1: OK peer aborted before warmup" in out for out in outputs), (
        diagnostic
    )


def test_choose_one_distributed_preserves_missing_jit_cache_error(monkeypatch):
    import torch.distributed as dist
    import torch.distributed.distributed_c10d as c10d
    from flashinfer.jit.core import MissingJITCacheError

    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(implementation, "_tune_process_group", object())
    monkeypatch.setattr(c10d, "_get_object_coll_device", lambda group: "cpu")
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "all_reduce", lambda value, **kw: None)

    sentinel_spec = object()

    def fail_missing_cache():
        raise MissingJITCacheError(
            "trtllm_utils missing under DISABLE_JIT", spec=sentinel_spec
        )

    monkeypatch.setattr(implementation, "get_trtllm_utils_module", fail_missing_cache)

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    with (
        autotune(True),
        pytest.raises(
            MissingJITCacheError, match="trtllm_utils missing under DISABLE_JIT"
        ) as exc_info,
    ):
        tuner.choose_one(
            "distributed_delay_helper_missing_jit_op",
            [Runner()],
            TuningConfig(),
            [torch.ones(1)],
        )

    assert exc_info.value.spec is sentinel_spec
    assert isinstance(exc_info.value.__cause__, MissingJITCacheError)
    assert not tuner.stats.failed_tactics
    assert not tuner._sync_delay_helper_across_group


_LATE_TACTIC_DELAY_HELPER_FAILURE_WORKER_SRC = r"""
import contextlib, datetime, importlib, os, sys
import torch
import torch.distributed as dist

from flashinfer.autotuner import (
    AutoTuner,
    TunableRunner,
    TuningConfig,
    autotune,
    set_autotune_process_group,
)
from flashinfer.jit.core import MissingJITCacheError

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
store_file = os.environ["GLOO_STORE_FILE"]

implementation = importlib.import_module("flashinfer.autotuner.autotuner")

dist.init_process_group(
    backend="gloo",
    init_method="file://" + store_file,
    rank=rank,
    world_size=world_size,
    timeout=datetime.timedelta(seconds=30),
)
try:
    class _FakeStream:
        def synchronize(self):
            pass

    class _FakeEvent:
        def __init__(self, enable_timing=False):
            pass

        def record(self, stream=None):
            pass

        def elapsed_time(self, other):
            return 1.0

    torch.cuda.is_current_stream_capturing = lambda: False
    torch.cuda.current_stream = lambda: _FakeStream()
    torch.cuda.stream = lambda s: contextlib.nullcontext()
    torch.cuda.Event = _FakeEvent
    torch.cuda.CUDAGraph = lambda: None
    implementation.delay_kernel = lambda us: None
    implementation._sticky_cuda_error = lambda: None

    sentinel_spec = object()
    resolve_calls = 0

    class _DynamicDelayModule:
        @property
        def delay_kernel(self):
            global resolve_calls
            resolve_calls += 1
            if rank == 0 and resolve_calls == 2:
                raise MissingJITCacheError(
                    "missing fallback after device switch", spec=sentinel_spec
                )
            return lambda us: None

    implementation.get_trtllm_utils_module = lambda: _DynamicDelayModule()

    tactics_entered = []

    class CollectiveRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            tactics_entered.append(tactic)
            # Would hang if rank 1 entered tactic 1 warmup after rank 0 failed setup.
            dist.barrier()
            return inputs[0]

    set_autotune_process_group(dist.group.WORLD)
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    tuner._use_global_timer = False
    AutoTuner._instance = tuner
    try:
        with autotune(True):
            tuner.choose_one(
                "late_tactic_delay_helper_failure_op",
                [CollectiveRunner()],
                TuningConfig(use_cuda_graph=False, use_cold_l2_cache=False),
                [torch.ones(1)],
            )
    except MissingJITCacheError as exc:
        if rank != 0:
            sys.exit(f"rank {rank}: unexpected MissingJITCacheError: {exc}")
        assert "missing fallback after device switch" in str(exc), str(exc)
        assert exc.spec is sentinel_spec
        assert isinstance(exc.__cause__, MissingJITCacheError)
        assert 0 in tactics_entered and 1 not in tactics_entered, tactics_entered
        print("rank 0: OK preserved MissingJITCacheError on tactic 1", flush=True)
    except implementation._TuningGroupError as exc:
        if rank != 1:
            sys.exit(f"rank {rank}: expected MissingJITCacheError, got {exc}")
        assert "delay_helper_setup" in str(exc), str(exc)
        assert 0 in tactics_entered and 1 not in tactics_entered, tactics_entered
        print("rank 1: OK peer aborted before tactic 1 warmup", flush=True)
    else:
        sys.exit(f"rank {rank}: expected abort on tactic 1")
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


def test_distributed_late_tactic_delay_helper_failure_coordinates_group(tmp_path):
    import sys
    from tests.autotuner.distributed_utils import run_rank_workers

    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _LATE_TACTIC_DELAY_HELPER_FAILURE_WORKER_SRC]] * 2,
        timeout=60,
        GLOO_STORE_FILE=str(tmp_path / "gloo_rendezvous"),
    )
    assert any(
        "rank 0: OK preserved MissingJITCacheError on tactic 1" in out
        for out in outputs
    ), diagnostic
    assert any(
        "rank 1: OK peer aborted before tactic 1 warmup" in out for out in outputs
    ), diagnostic


_NESTED_RANK_TACTICS_MISSING_JIT_WORKER_SRC = r"""
import datetime, importlib, os, sys
from types import SimpleNamespace
import torch
import torch.distributed as dist

from flashinfer.autotuner import (
    AutoTuner,
    TunableRunner,
    TuningConfig,
    autotune,
    set_autotune_process_group,
)
from flashinfer.jit.core import MissingJITCacheError

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
store_file = os.environ["GLOO_STORE_FILE"]

implementation = importlib.import_module("flashinfer.autotuner.autotuner")

dist.init_process_group(
    backend="gloo",
    init_method="file://" + store_file,
    rank=rank,
    world_size=world_size,
    timeout=datetime.timedelta(seconds=30),
)
try:
    torch.cuda.is_current_stream_capturing = lambda: False
    torch.cuda.current_stream = lambda: None
    sentinel_spec = object()
    if rank == 0:
        def fail_missing_cache():
            raise MissingJITCacheError(
                "missing trtllm_utils in nested rank_tactics", spec=sentinel_spec
            )

        implementation.get_trtllm_utils_module = fail_missing_cache
    else:
        implementation.get_trtllm_utils_module = lambda: SimpleNamespace(
            delay_kernel=lambda us: None
        )

    forward_calls = []
    stage_cfg = TuningConfig(use_cuda_graph=False, use_cold_l2_cache=False)

    class InnerRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            forward_calls.append(("inner", tactic))
            dist.barrier()
            return inputs[0]

    class OuterRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            ranked = AutoTuner.get().rank_tactics(
                "inner_stage_op", [InnerRunner()], stage_cfg, inputs, k=2
            )
            return list(ranked)

        def forward(self, inputs, tactic=-1, **kwargs):
            forward_calls.append(("outer", tactic))
            dist.barrier()
            return inputs[0]

    set_autotune_process_group(dist.group.WORLD)
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    AutoTuner._instance = tuner
    try:
        with autotune(True):
            tuner.choose_one(
                "outer_nested_rank_tactics_op",
                [OuterRunner()],
                stage_cfg,
                [torch.ones(1)],
            )
    except MissingJITCacheError as exc:
        if rank != 0:
            sys.exit(f"rank {rank}: unexpected MissingJITCacheError: {exc}")
        assert isinstance(exc, implementation._TuningGroupError), type(exc)
        assert "missing trtllm_utils in nested rank_tactics" in str(exc), str(exc)
        assert exc.spec is sentinel_spec
        assert isinstance(exc.__cause__, MissingJITCacheError)
        assert not forward_calls, forward_calls
        print("rank 0: OK nested MissingJITCacheError propagated", flush=True)
    except implementation._TuningGroupError as exc:
        if rank != 1:
            sys.exit(f"rank {rank}: expected MissingJITCacheError, got {exc}")
        assert "delay_helper_setup" in str(exc), str(exc)
        assert not forward_calls, forward_calls
        print("rank 1: OK peer aborted nested ranking cleanly", flush=True)
    else:
        sys.exit(f"rank {rank}: expected nested abort")
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


def test_asymmetric_nested_rank_tactics_missing_jit_cache_aborts_without_deadlock(
    tmp_path,
):
    import sys
    from tests.autotuner.distributed_utils import run_rank_workers

    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _NESTED_RANK_TACTICS_MISSING_JIT_WORKER_SRC]] * 2,
        timeout=60,
        GLOO_STORE_FILE=str(tmp_path / "gloo_rendezvous"),
    )
    assert any(
        "rank 0: OK nested MissingJITCacheError propagated" in out for out in outputs
    ), diagnostic
    assert any(
        "rank 1: OK peer aborted nested ranking cleanly" in out for out in outputs
    ), diagnostic


def test_readiness_collective_failure_raises_tuning_group_error(monkeypatch):
    import hashlib
    import torch.distributed as dist
    import torch.distributed.distributed_c10d as c10d

    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(implementation, "_tune_process_group", object())
    monkeypatch.setattr(c10d, "_get_object_coll_device", lambda group: "cpu")
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(
        implementation, "get_trtllm_utils_module", lambda: _READY_DELAY_MODULE
    )

    readiness_digest = list(hashlib.sha256(b'["delay_helper_setup"]').digest())
    timing_reductions = []

    def fake_all_reduce(value, **kw):
        if value.dtype == torch.float64 and value.numel() == 1:
            timing_reductions.append(value.item())
            return
        if (
            value.dtype == torch.int32
            and value.numel() == 129
            and value[1:33].tolist() == readiness_digest
        ):
            raise RuntimeError("gloo readiness timeout")

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    cfg = TuningConfig(use_cuda_graph=False, use_cold_l2_cache=False)

    with (
        autotune(True),
        pytest.raises(
            implementation._TuningGroupError,
            match="delay_helper_setup.*gloo readiness timeout",
        ),
    ):
        tuner.rank_tactics(
            "readiness_timeout_rank_op", [Runner()], cfg, [torch.ones(1)], k=2
        )

    assert not timing_reductions
    assert not tuner.stats.failed_tactics

    with (
        autotune(True),
        pytest.raises(
            implementation._TuningGroupError,
            match="delay_helper_setup.*gloo readiness timeout",
        ),
    ):
        tuner.choose_one(
            "readiness_timeout_choose_op", [Runner()], cfg, [torch.ones(1)]
        )

    assert not timing_reductions
    assert not tuner.stats.failed_tactics


_PROFILE_TACTIC_COORDINATION_WORKER_SRC = r"""
import datetime, importlib, os, sys
from types import SimpleNamespace
import torch
import torch.distributed as dist

from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2
from flashinfer.autotuner import (
    AutoTuner,
    TunableRunner,
    TuningConfig,
    set_autotune_process_group,
)
from flashinfer.jit.core import MissingJITCacheError

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
store_file = os.environ["GLOO_STORE_FILE"]

implementation = importlib.import_module("flashinfer.autotuner.autotuner")

dist.init_process_group(
    backend="gloo",
    init_method="file://" + store_file,
    rank=rank,
    world_size=world_size,
    timeout=datetime.timedelta(seconds=30),
)
try:
    torch.cuda.is_current_stream_capturing = lambda: False
    torch.cuda.current_stream = lambda: None
    helper_calls = 0
    forward_calls = 0

    class CollectiveRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0]

        def forward(self, inputs, tactic=-1, **kwargs):
            global forward_calls
            forward_calls += 1
            dist.barrier()
            return inputs[0]

    set_autotune_process_group(dist.group.WORLD)
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    AutoTuner._instance = tuner
    cfg = TuningConfig(use_cuda_graph=False, use_cold_l2_cache=False)
    inputs = [torch.ones(1)]

    # Case 1: policy mismatch rejected at ("profile_tactic",) before helper or warmup.
    def unexpected_helper():
        global helper_calls
        helper_calls += 1
        return SimpleNamespace(delay_kernel=lambda us: None)

    implementation.get_trtllm_utils_module = unexpected_helper
    policy = MeasurementPolicy(execution_mode="auto" if rank == 0 else "eager")
    try:
        with autotune_v2(persistent_cache=False, measurement_policy=policy):
            effective_cfg, batches = tuner.prepare_tactic_profile(inputs, cfg)
            tuner.profile_tactic(CollectiveRunner(), inputs, 0, effective_cfg, batches)
    except implementation._TuningGroupError as exc:
        assert "profile_tactic" in str(exc), str(exc)
        assert "mismatch" in str(exc), str(exc)
    else:
        sys.exit(f"rank {rank}: expected profile_tactic mismatch error")
    assert helper_calls == 0, helper_calls
    assert forward_calls == 0, forward_calls
    dist.barrier()

    # Case 2: asymmetric heterogeneous fallback failure aborts before warmup.
    sentinel_spec = object()
    from flashinfer.jit.core import _HeterogeneousAOTModule

    def missing_fallback():
        if rank == 0:
            raise MissingJITCacheError(
                "missing fallback in profile_tactic", spec=sentinel_spec
            )
        return SimpleNamespace(delay_kernel=lambda us: None)

    hetero_module = _HeterogeneousAOTModule(
        loaded_modules=(), fallback_loader=missing_fallback
    )
    implementation.get_trtllm_utils_module = lambda: hetero_module
    effective_cfg, batches = tuner.prepare_tactic_profile(inputs, cfg)
    try:
        tuner.profile_tactic(CollectiveRunner(), inputs, 0, effective_cfg, batches)
    except MissingJITCacheError as exc:
        if rank != 0:
            sys.exit(f"rank {rank}: unexpected MissingJITCacheError: {exc}")
        assert isinstance(exc, implementation._TuningGroupError), type(exc)
        assert exc.spec is sentinel_spec
        assert isinstance(exc.__cause__, MissingJITCacheError)
    except implementation._TuningGroupError as exc:
        if rank != 1:
            sys.exit(f"rank {rank}: expected MissingJITCacheError, got {exc}")
        assert "delay_helper_setup" in str(exc), str(exc)
    else:
        sys.exit(f"rank {rank}: expected profile_tactic abort")
    assert forward_calls == 0, forward_calls
    print(f"rank {rank}: OK profile_tactic coordinated", flush=True)
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


def test_asymmetric_profile_tactic_delay_helper_failure_aborts_before_collective_warmup(
    tmp_path,
):
    import sys
    from tests.autotuner.distributed_utils import run_rank_workers

    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _PROFILE_TACTIC_COORDINATION_WORKER_SRC]] * 2,
        timeout=60,
        GLOO_STORE_FILE=str(tmp_path / "gloo_rendezvous"),
    )
    assert all("OK profile_tactic coordinated" in out for out in outputs), diagnostic


def test_delay_helper_detects_stale_heterogeneous_provider_missing_export(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import MissingJITCacheError, _HeterogeneousAOTModule

    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(
        jit_env,
        "_cuda_architectures_for_call",
        lambda args, kwargs: frozenset({"sm100a"}),
    )

    sentinel_spec = object()
    forward_calls = 0

    sm90_artifact = jit_env.AOTArtifact(
        provider_id="sm90-provider",
        path=tmp_path / "sm90.so",
        cuda_architectures=frozenset({"sm90a"}),
    )
    sm100_stale_artifact = jit_env.AOTArtifact(
        provider_id="sm100-stale-provider",
        path=tmp_path / "sm100.so",
        cuda_architectures=frozenset({"sm100a"}),
    )
    sm90_module = SimpleNamespace(delay_kernel=lambda us: None)
    sm100_stale_module = SimpleNamespace()  # lacks delay_kernel export

    def missing_fallback():
        raise MissingJITCacheError(
            "missing fallback for stale provider", spec=sentinel_spec
        )

    hetero_module = _HeterogeneousAOTModule(
        loaded_modules=[
            (sm90_artifact, sm90_module),
            (sm100_stale_artifact, sm100_stale_module),
        ],
        fallback_loader=missing_fallback,
    )
    monkeypatch.setattr(
        implementation, "get_trtllm_utils_module", lambda: hetero_module
    )

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            nonlocal forward_calls
            forward_calls += 1
            return inputs[0]

    with (
        autotune_v2(persistent_cache=False),
        pytest.raises(
            MissingJITCacheError, match="missing fallback for stale provider"
        ) as exc_info,
    ):
        tuner.choose_one(
            "stale_hetero_provider_op",
            [Runner()],
            TuningConfig(use_cuda_graph=False, use_cold_l2_cache=False),
            [torch.ones(1)],
        )

    assert exc_info.value.spec is sentinel_spec
    assert forward_calls == 0
    assert not tuner.stats.failed_tactics


_READINESS_PHASE_MISMATCH_WORKER_SRC = r"""
import datetime, importlib, os, sys
from types import SimpleNamespace
import torch
import torch.distributed as dist

from flashinfer.autotuner import (
    AutoTuner,
    TunableRunner,
    TuningConfig,
    set_autotune_process_group,
)

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
store_file = os.environ["GLOO_STORE_FILE"]

implementation = importlib.import_module("flashinfer.autotuner.autotuner")

dist.init_process_group(
    backend="gloo",
    init_method="file://" + store_file,
    rank=rank,
    world_size=world_size,
    timeout=datetime.timedelta(seconds=10),
)
try:
    torch.cuda.is_current_stream_capturing = lambda: False
    torch.cuda.current_stream = lambda: None
    implementation.get_trtllm_utils_module = lambda: SimpleNamespace(
        delay_kernel=lambda us: None
    )

    timing_reductions = []
    real_all_reduce = dist.all_reduce

    def recording_all_reduce(tensor, *args, **kwargs):
        if tensor.dtype == torch.float64 and tensor.numel() == 1:
            timing_reductions.append(tensor.item())
        return real_all_reduce(tensor, *args, **kwargs)

    dist.all_reduce = recording_all_reduce

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    set_autotune_process_group(dist.group.WORLD)
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    tuner._use_global_timer = False
    AutoTuner._instance = tuner
    # Rank 0 enters delay_helper_setup inside _profile_single_kernel while rank 1
    # enters a different tuning-group phase. Both must abort immediately on phase
    # mismatch without rank 0 attempting an unmatched timing all_reduce.
    try:
        if rank == 0:
            with tuner._delay_helper_group_scope():
                tuner._profile_single_kernel(
                    Runner(),
                    [torch.ones(1)],
                    0,
                    TuningConfig(use_cuda_graph=False, use_cold_l2_cache=False),
                    input_tensor_batches=[[torch.ones(1)]],
                )
        else:
            implementation._check_tuning_group_phase(
                ("measured_selection", "readiness_phase_mismatch_op"), 0
            )
    except implementation._TuningGroupError as exc:
        assert "phase mismatch" in str(exc), str(exc)
        assert not timing_reductions, (
            f"rank {rank}: attempted unmatched timing reduction {timing_reductions}"
        )
        print(f"rank {rank}: OK aborted immediately on phase mismatch", flush=True)
    else:
        sys.exit(f"rank {rank}: expected phase mismatch error")
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


@pytest.mark.parametrize("bad_module", [None, object()])
def test_delay_helper_rejects_unresolved_provider_before_warmup(
    monkeypatch, bad_module
):
    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(implementation, "get_trtllm_utils_module", lambda: bad_module)

    forward_calls = 0

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0]

        def forward(self, inputs, tactic=-1, **kwargs):
            nonlocal forward_calls
            forward_calls += 1
            return inputs[0]

    with (
        autotune(True),
        pytest.raises(
            implementation._ProfilerInfraError,
            match="Autotuner delay-kernel helper setup failed",
        ),
    ):
        tuner.choose_one(
            f"bad_delay_helper_op_{type(bad_module).__name__}",
            [Runner()],
            TuningConfig(use_cuda_graph=False, use_cold_l2_cache=False),
            [torch.ones(1)],
        )

    assert forward_calls == 0
    assert not tuner.stats.failed_tactics


def test_delay_helper_validates_lazy_cuda_launch_before_warmup(monkeypatch):
    implementation = importlib.import_module("flashinfer.autotuner.autotuner")
    tuner = AutoTuner(warmup=1, repeat=1, stream_delay_micro_secs=100)
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)

    launch_args = []
    forward_calls = 0

    def fail_lazy_launch(delay_us):
        launch_args.append(delay_us)
        raise RuntimeError(
            "CUDA error: no kernel image is available for execution on the device"
        )

    monkeypatch.setattr(
        implementation,
        "get_trtllm_utils_module",
        lambda: SimpleNamespace(delay_kernel=fail_lazy_launch),
    )

    class Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            nonlocal forward_calls
            forward_calls += 1
            return inputs[0]

    with (
        autotune(True),
        pytest.raises(
            implementation._ProfilerInfraError,
            match="no kernel image is available",
        ),
    ):
        tuner.choose_one(
            "lazy_cuda_init_failure_op",
            [Runner()],
            TuningConfig(use_cuda_graph=False, use_cold_l2_cache=False),
            [torch.ones(1)],
        )

    assert launch_args == [0]
    assert forward_calls == 0
    assert not tuner.stats.failed_tactics


def test_readiness_phase_mismatch_skips_unmatched_timing_reduction(tmp_path):
    import sys
    from tests.autotuner.distributed_utils import run_rank_workers

    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _READINESS_PHASE_MISMATCH_WORKER_SRC]] * 2,
        timeout=30,
        GLOO_STORE_FILE=str(tmp_path / "gloo_rendezvous"),
    )
    assert all("OK aborted immediately on phase mismatch" in out for out in outputs), (
        diagnostic
    )
