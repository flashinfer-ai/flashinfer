"""Per-(shape, bucket) candidate budget through the real choose_one path."""

import pytest
import torch

from flashinfer.autotuner import (
    AutoTuner,
    TunableRunner,
    TuningConfig,
    autotune,
    autotune_max_candidates,
)

pytestmark = pytest.mark.cpu_only


class Runner(TunableRunner):
    def __init__(self, tactics, ranked=None):
        self.tactics = tactics
        self.ranked = ranked

    def get_valid_tactics(self, inputs, profile):
        return list(self.tactics)

    def rank_tactics_heuristic(self, inputs, profile, tactics):
        return None if self.ranked is None else [t for t in self.ranked if t in tactics]

    def forward(self, inputs, tactic=-1):
        return inputs[0]


@pytest.fixture
def profiled(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
    monkeypatch.delenv("FLASHINFER_AUTOTUNE_MAX_CANDIDATES", raising=False)
    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())
    calls = []

    def profile(self, runner, inputs, tactic, config, **kwargs):
        calls.append((runner, tactic))
        return 1.0 + (tactic if tactic >= 0 else 100)

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    return calls


def _tune(runners):
    with autotune():
        return AutoTuner.get().choose_one(
            "budget_op", runners, TuningConfig(), [torch.zeros(4, 8)]
        )


def test_env(monkeypatch):
    monkeypatch.delenv("FLASHINFER_AUTOTUNE_MAX_CANDIDATES", raising=False)
    assert autotune_max_candidates() == 16
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_MAX_CANDIDATES", "0")
    assert autotune_max_candidates() is None
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_MAX_CANDIDATES", "-1")
    with pytest.raises(ValueError):
        autotune_max_candidates()


def test_unranked_runner_profiles_everything(profiled):
    runner = Runner(list(range(40)))
    assert _tune([runner]) == (runner, 0)
    assert sorted(t for _, t in profiled) == list(range(40))


def test_ranked_runner_keeps_top_share_and_default(profiled):
    # The heuristic ranks the true best (0) last: the budget keeps its top 16.
    runner = Runner([-1, *range(40)], ranked=list(range(39, -1, -1)))
    assert _tune([runner]) == (runner, 24)
    assert sorted(t for _, t in profiled) == [-1, *range(24, 40)]


def test_budget_splits_across_runners(profiled):
    ranked = Runner(list(range(40)), ranked=list(range(40)))
    unranked = Runner(list(range(100, 120)))
    _tune([ranked, unranked])
    assert sorted(t for r, t in profiled if r is ranked) == list(range(8))
    assert len([t for r, t in profiled if r is unranked]) == 20


def test_full_search_env(profiled, monkeypatch):
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_MAX_CANDIDATES", "0")
    runner = Runner(list(range(40)), ranked=list(range(39, -1, -1)))
    assert _tune([runner]) == (runner, 0)
    assert len(profiled) == 40
    assert AutoTuner._profiling_policy(TuningConfig())[-2:] == (
        "candidate_search",
        "full",
    )


def test_default_policy_unchanged(monkeypatch):
    monkeypatch.delenv("FLASHINFER_AUTOTUNE_MAX_CANDIDATES", raising=False)
    assert "candidate_search" not in AutoTuner._profiling_policy(TuningConfig())
