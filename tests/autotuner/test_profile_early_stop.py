# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from flashinfer.autotuner.autotuner import AutoTuner, TuningConfig, autotune

from .test_moe_search import Runner
from .utils import DummyRunner


@pytest.fixture
def tuner(monkeypatch):
    instance = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", instance)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return instance


def _times(tactic):
    return {0: 3.0, 1: 1.0, 2: 5.0, 3: 2.0, 4: 1.05, 5: 0.9}.get(tactic[1], 4.0)


@pytest.mark.parametrize("strategy", ["factorized", "exhaustive"])
def test_threshold_follows_fastest_profiled_in_bucket(tuner, monkeypatch, strategy):
    seen = []

    def profile(runner, tensors, tactic, config, **kwargs):
        seen.append((kwargs.get("stop_above"), _times(tactic)))
        return _times(tactic)

    monkeypatch.setattr(tuner, "_profile_single_kernel", profile)
    with autotune(moe_search_strategy=strategy):
        tuner.choose_one(
            "test_early_stop",
            [Runner()],
            TuningConfig(early_stop_ratio=1.1),
            [torch.ones(4)],
        )
    assert seen[0][0] is None
    best = seen[0][1]
    for stop_above, measured in seen[1:]:
        assert stop_above == pytest.approx(1.1 * best)
        best = min(best, measured)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"early_stop_ratio": 1.1, "early_stop_samples": 0},
        {"early_stop_ratio": 1.1, "early_stop_samples": 1.5},
        {"early_stop_ratio": 0.9},
        {"early_stop_ratio": float("nan")},
        {"profile_warmup": -1},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        TuningConfig(**kwargs)


def test_tuning_group_samples_fully(tuner, monkeypatch, tmp_path):
    import torch.distributed as dist

    from flashinfer.autotuner import set_autotune_process_group

    if dist.is_initialized():
        pytest.skip("a default process group already exists")
    seen = []

    def profile(runner, tensors, tactic, config, **kwargs):
        seen.append("stop_above" in kwargs)
        return _times(tactic)

    monkeypatch.setattr(tuner, "_profile_single_kernel", profile)
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1
    )
    try:
        set_autotune_process_group(dist.group.WORLD)
        with autotune(moe_search_strategy="exhaustive"):
            tuner.choose_one(
                "test_group",
                [Runner()],
                TuningConfig(early_stop_ratio=1.1),
                [torch.ones(4)],
            )
    finally:
        set_autotune_process_group(None)
        dist.destroy_process_group()
    assert len(seen) == 9 and not any(seen)


def test_disabled_by_default(tuner, monkeypatch):
    seen = []

    def profile(runner, tensors, tactic, config, **kwargs):
        seen.append("stop_above" in kwargs)
        return _times(tactic)

    monkeypatch.setattr(tuner, "_profile_single_kernel", profile)
    with autotune(moe_search_strategy="exhaustive"):
        tuner.choose_one("test_no_stop", [Runner()], TuningConfig(), [torch.ones(4)])
    assert len(seen) == 9 and not any(seen)


class CountingRunner(DummyRunner):
    def __init__(self):
        super().__init__([0])
        self.calls = 0

    def forward(self, inputs, tactic=-1, **kwargs):
        self.calls += 1
        return inputs[0].add_(1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("stop_above", "replays"), [(0.0, 1 + 3), (float("inf"), 1 + 10)]
)
def test_cold_l2_samples_stop_early_only_above_threshold(
    monkeypatch, stop_above, replays
):
    tuner = AutoTuner()
    runner = CountingRunner()
    count = [0]
    replay = torch.cuda.CUDAGraph.replay

    def counted(graph):
        count[0] += 1
        return replay(graph)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", counted)
    config = TuningConfig(
        use_cuda_graph=True,
        use_cold_l2_cache=True,
        profile_warmup=1,
        early_stop_ratio=1.1,
    )
    x = torch.zeros(1024, device="cuda")
    ms = tuner._profile_single_kernel(runner, [x], 0, config, stop_above=stop_above)
    torch.cuda.synchronize()
    assert 0 < ms < float("inf")
    # One warmup call plus one captured call.
    assert runner.calls == 2
    # One untimed replay, then the samples.
    assert count[0] == replays
