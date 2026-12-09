"""Tactic-pool changes through real tuner/cache paths with controlled timings."""

import contextlib
import json

import pytest
import torch

from flashinfer.autotune_cache import autotune_v2
from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig, autotune

pytestmark = pytest.mark.cpu_only


class PoolRunner(TunableRunner):
    def __init__(self, tactics):
        self.tactics = tactics

    def __hash__(self):
        # Enumeration changes without changing the runner's cache identity.
        return 0

    def get_tactic_cache_key(self, inputs):
        return tuple(self.tactics)

    def get_valid_tactics(self, inputs, profile):
        return list(self.tactics)

    def forward(self, inputs, tactic=-1):
        return inputs[0]


class OtherRunner(PoolRunner):
    def get_tactic_cache_key(self, inputs):
        return None


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    for module in ("flashinfer.autotuner", "flashinfer.autotuner.autotuner"):
        monkeypatch.setattr(f"{module}._collect_metadata", lambda: {"test": "tactics"})
    monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path / "managed"))
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    calls = []

    def profile(self, runner, inputs, tactic, config, **kwargs):
        calls.append((type(runner), tactic))
        return {-1: 10.0, 1: 3.0, 2: 1.0, 3: 2.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    return tuner, calls


@contextlib.contextmanager
def tuning(mode):
    if mode == "managed":
        with autotune_v2():
            yield
    else:
        with autotune():
            if mode == "v2":
                with autotune_v2(persistent_cache=False):
                    yield
            else:
                yield


@pytest.mark.parametrize("mode", ["v1", "v2", "managed"])
@pytest.mark.parametrize("reload", [False, True])
@pytest.mark.parametrize("multiple", [False, True])
def test_tactic_expansion_retunes_and_preserves_warm_serving(
    setup, monkeypatch, tmp_path, mode, reload, multiple
):
    tuner, calls = setup
    first = PoolRunner([1])
    runners = [first, OtherRunner([3])] if multiple else [first]
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with tuning(mode):
        assert tuner.choose_one("pool", runners, config, inputs)[1] == (
            3 if multiple else 1
        )

    path = tmp_path / "tactics.json"
    if reload:
        if mode != "managed":
            tuner.save_configs(str(path))
        tuner = AutoTuner()
        monkeypatch.setattr(AutoTuner, "_instance", tuner)
        if mode != "managed":
            assert tuner.load_configs(str(path))

    first.tactics.append(2)
    calls.clear()
    with tuning(mode):
        assert tuner.choose_one("pool", runners, config, inputs) == (first, 2)
        assert (PoolRunner, 2) in calls
        calls.clear()
        monkeypatch.setattr(
            tuner, "_prepare_input_tensors", lambda *args: pytest.fail("warm synthesis")
        )
        monkeypatch.setattr(
            PoolRunner,
            "get_valid_tactics",
            lambda *args: pytest.fail("warm enumeration"),
        )
        assert tuner.choose_one("pool", runners, config, inputs) == (first, 2)
        assert calls == []

    if reload:
        if mode != "managed":
            tuner.save_configs(str(path))
        tuner = AutoTuner()
        monkeypatch.setattr(AutoTuner, "_instance", tuner)
        if mode != "managed":
            assert tuner.load_configs(str(path))
        with tuning(mode):
            assert tuner.choose_one("pool", runners, config, inputs) == (first, 2)
        assert calls == []

    monkeypatch.setattr(
        PoolRunner,
        "get_tactic_cache_key",
        lambda *args: pytest.fail("serving signature"),
    )
    assert tuner.choose_one("pool", runners, config, inputs) == (first, 2)
    assert calls == []


@pytest.mark.parametrize("mode", ["v1", "managed"])
def test_legacy_coverage_replayed_then_refreshed(setup, monkeypatch, tmp_path, mode):
    tuner, calls = setup
    runner = PoolRunner([1])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with tuning(mode):
        assert tuner.choose_one("legacy", [runner], config, inputs) == (runner, 1)
    path = tmp_path / "legacy.json"
    if mode == "v1":
        tuner.save_configs(str(path))
        data = json.loads(path.read_text())
        for key, value in data.items():
            if not key.startswith("_"):
                data[key] = value[:2]
        path.write_text(json.dumps(data))
    else:
        for entry in (tmp_path / "managed").glob("v2/*/entries/*.json"):
            data = json.loads(entry.read_text())
            data.pop("candidate_keys", None)
            entry.write_text(json.dumps(data))
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    if mode == "v1":
        assert tuner.load_configs(str(path))
    else:
        with autotune_v2(mode="replay"):
            pass
    calls.clear()
    assert tuner.choose_one("legacy", [runner], config, inputs) == (runner, 1)
    assert calls == []
    with tuning(mode):
        assert tuner.choose_one("legacy", [runner], config, inputs) == (runner, 1)
    assert (PoolRunner, 1) in calls


def test_persisted_signature_text_is_canonical():
    from flashinfer.autotuner.autotuner import _ProfilingCandidates

    dtypes = ["fp16", "bf16", "fp8", "fp4", "int8", "mxfp8"]

    class SetRunner(PoolRunner):
        def get_tactic_cache_key(self, inputs):
            return (frozenset(dtypes), ("rev", 2, frozenset({3, 1})))

    keys = _ProfilingCandidates.from_runners([SetRunner([1])], [torch.zeros(1)])
    expected = (
        "('SetRunner', (), (frozenset({"
        + ", ".join(map(repr, sorted(dtypes)))
        + "}), ('rev', 2, frozenset({1, 3}))), False)"
    )
    # str(frozenset) follows the per-process hash seed; the persisted key must not.
    assert keys.file_keys == (expected,)
    v2_keys = _ProfilingCandidates.from_runners(
        [SetRunner([1])], [torch.zeros(1)], race_default=True
    )
    expected_default = (
        "('SetRunner', (), (frozenset({"
        + ", ".join(map(repr, sorted(dtypes)))
        + "}), ('rev', 2, frozenset({1, 3}))), True)"
    )
    assert v2_keys.file_keys == (expected, expected_default)


@pytest.mark.parametrize("mode", ["v1", "managed"])
def test_frozenset_and_tuple_signatures_stay_distinct_after_reload(
    setup, monkeypatch, tmp_path, mode
):
    tuner, calls = setup

    class TypedRunner(PoolRunner):
        def get_tactic_cache_key(self, inputs):
            return (self.signature,)

    runner = TypedRunner([1])
    runner.signature = (1, 2)
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with tuning(mode):
        assert tuner.choose_one("typed", [runner], config, inputs) == (runner, 1)
    path = tmp_path / "typed.json"
    if mode == "v1":
        tuner.save_configs(str(path))
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    if mode == "v1":
        assert tuner.load_configs(str(path))

    # Equal items, different type: the persisted coverage must not match.
    runner.tactics.append(2)
    runner.signature = frozenset({1, 2})
    calls.clear()
    with tuning(mode):
        assert tuner.choose_one("typed", [runner], config, inputs) == (runner, 2)
    assert (TypedRunner, 2) in calls


@pytest.mark.parametrize("mode", ["v2", "managed"])
@pytest.mark.parametrize("reload", [False, True])
def test_reordered_runners_and_changed_signature_retune(
    setup, monkeypatch, tmp_path, mode, reload
):
    tuner, _ = setup

    class SecondPoolRunner(PoolRunner):
        pass

    first = PoolRunner([1])
    second = SecondPoolRunner([3])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    calls = []

    def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        calls.append((type(runner), tactic))
        if isinstance(runner, SecondPoolRunner):
            return {-1: 0.8, 3: 2.0, 2: 0.4}[tactic]
        return {-1: 5.0, 1: 3.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    with tuning(mode):
        assert tuner.choose_one("combined", [first, second], config, inputs) == (
            second,
            3,
        )
    assert (SecondPoolRunner, -1) not in calls

    path = tmp_path / "combined.json"
    if reload:
        if mode != "managed":
            tuner.save_configs(str(path))
        tuner = AutoTuner()
        monkeypatch.setattr(AutoTuner, "_instance", tuner)
        if mode != "managed":
            assert tuner.load_configs(str(path))

    second.tactics.append(2)
    calls.clear()
    with tuning(mode):
        assert tuner.choose_one("combined", [second, first], config, inputs) == (
            second,
            2,
        )
        assert (SecondPoolRunner, -1) in calls
        assert (SecondPoolRunner, 2) in calls
        calls.clear()
        assert tuner.choose_one("combined", [second, first], config, inputs) == (
            second,
            2,
        )
        assert calls == []

    if reload:
        if mode != "managed":
            tuner.save_configs(str(path))
        tuner = AutoTuner()
        monkeypatch.setattr(AutoTuner, "_instance", tuner)
        if mode != "managed":
            assert tuner.load_configs(str(path))
        calls.clear()
        with tuning(mode):
            assert tuner.choose_one("combined", [second, first], config, inputs) == (
                second,
                2,
            )
        assert calls == []


@pytest.mark.parametrize("mode", ["v1", "managed"])
def test_signature_changed_by_preparation_retunes(setup, mode):
    tuner, calls = setup

    class GrowingRunner(PoolRunner):
        def forward(self, inputs, tactic=-1, do_preparation=False):
            if do_preparation and 2 not in self.tactics:
                # The pool grows after enumeration, so tactic 2 was not compared.
                self.tactics.append(2)
            return inputs[0]

    runner = GrowingRunner([1])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with tuning(mode):
        assert tuner.choose_one("growing", [runner], config, inputs) == (runner, 1)
    assert (GrowingRunner, 2) not in calls
    calls.clear()
    with tuning(mode):
        assert tuner.choose_one("growing", [runner], config, inputs) == (runner, 2)
    assert (GrowingRunner, 2) in calls


@pytest.mark.parametrize("mode", ["v1", "managed"])
def test_rank_tactics_reranks_when_signature_changes(setup, monkeypatch, mode):
    tuner, calls = setup
    runner = PoolRunner([1, 3])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with tuning(mode):
        assert tuner.rank_tactics("ranked", [runner], config, inputs, k=2) == [3, 1]
        assert (PoolRunner, 3) in calls

        # Same identity, expanded pool: the stored shortlist must not be reused.
        runner.tactics.append(2)
        calls.clear()
        assert tuner.rank_tactics("ranked", [runner], config, inputs, k=2) == [2, 3]
        assert (PoolRunner, 2) in calls

        # An unchanged signature reuses the shortlist without enumerating.
        calls.clear()
        monkeypatch.setattr(
            tuner, "_prepare_input_tensors", lambda *args: pytest.fail("warm synthesis")
        )
        monkeypatch.setattr(
            PoolRunner,
            "get_valid_tactics",
            lambda *args: pytest.fail("warm enumeration"),
        )
        assert tuner.rank_tactics("ranked", [runner], config, inputs, k=2) == [2, 3]
        assert calls == []


def test_rank_tactics_signature_changed_by_preparation_reranks(setup):
    tuner, calls = setup

    class GrowingRunner(PoolRunner):
        def forward(self, inputs, tactic=-1, do_preparation=False):
            if do_preparation and 2 not in self.tactics:
                # The pool grows after enumeration, so tactic 2 was not ranked.
                self.tactics.append(2)
            return inputs[0]

    runner = GrowingRunner([1, 3])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with autotune():
        assert tuner.rank_tactics("growing", [runner], config, inputs, k=2) == [3, 1]
        assert (GrowingRunner, 2) not in calls
        calls.clear()
        assert tuner.rank_tactics("growing", [runner], config, inputs, k=2) == [2, 3]
        assert (GrowingRunner, 2) in calls


def test_rank_tactics_without_signature_keeps_shortlist(setup):
    tuner, calls = setup
    runner = OtherRunner([1, 3])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with autotune():
        assert tuner.rank_tactics("unsigned", [runner], config, inputs, k=2) == [3, 1]
        # None keeps the identity-only contract: an undeclared expansion is
        # not detected, and the shortlist is reused.
        runner.tactics.append(2)
        calls.clear()
        assert tuner.rank_tactics("unsigned", [runner], config, inputs, k=2) == [3, 1]
        assert calls == []


def test_rank_tactics_shortlist_miss_fails_during_capture(setup, monkeypatch):
    tuner, calls = setup
    runner = PoolRunner([1, 3])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with autotune():
        assert tuner.rank_tactics("captured", [runner], config, inputs, k=2) == [3, 1]
        calls.clear()
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        monkeypatch.setattr(
            tuner, "_prepare_input_tensors", lambda *args: pytest.fail("synthesis")
        )
        # An unchanged shortlist is safe to return during capture.
        assert tuner.rank_tactics("captured", [runner], config, inputs, k=2) == [3, 1]
        # A changed pool must fail rather than fall back to tactic -1.
        runner.tactics.append(2)
        with pytest.raises(RuntimeError, match="active outer CUDA Graph capture"):
            tuner.rank_tactics("captured", [runner], config, inputs, k=2)
        assert calls == []


@pytest.mark.parametrize("mode", ["v1", "v2", "managed"])
@pytest.mark.parametrize("reload", [False, True])
def test_rank_tactics_winner_records_tactic_coverage_for_choose_one(
    setup, monkeypatch, tmp_path, mode, reload
):
    """rank_tactics(k > 1) records tactic-pool coverage on its cached winner
    outside autotune_v2(), and inside autotune_v2() when default tactic -1 was
    among the ranked tactics, so subsequent choose_one() / rank_tactics(k=1)
    calls reuse it while the tactic pool is unchanged.
    """
    tuner, calls = setup
    runner = PoolRunner([1, 3] if mode == "v1" else [-1, 1, 3])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with tuning(mode):
        assert tuner.rank_tactics(
            "ranked_to_choose", [runner], config, inputs, k=2
        ) == [
            3,
            1,
        ]
        assert (PoolRunner, 3) in calls
        if mode != "v1":
            assert (PoolRunner, -1) in calls

    path = tmp_path / "ranked_to_choose.json"
    if reload:
        if mode != "managed":
            tuner.save_configs(str(path))
        tuner = AutoTuner()
        monkeypatch.setattr(AutoTuner, "_instance", tuner)
        if mode != "managed":
            assert tuner.load_configs(str(path))

    calls.clear()
    with tuning(mode):
        with monkeypatch.context() as m:
            m.setattr(
                tuner,
                "_prepare_input_tensors",
                lambda *args: pytest.fail("warm synthesis"),
            )
            m.setattr(
                PoolRunner,
                "get_valid_tactics",
                lambda *args: pytest.fail("warm enumeration"),
            )
            assert tuner.choose_one("ranked_to_choose", [runner], config, inputs) == (
                runner,
                3,
            )
            assert tuner.rank_tactics(
                "ranked_to_choose", [runner], config, inputs, k=1
            ) == [3]
            assert calls == []

        # Expanding the pool still invalidates coverage and triggers retuning.
        runner.tactics.append(2)
        assert tuner.choose_one("ranked_to_choose", [runner], config, inputs) == (
            runner,
            2,
        )
        assert (PoolRunner, 2) in calls


@pytest.mark.parametrize("mode", ["v2", "managed"])
@pytest.mark.parametrize("reload", [False, True])
def test_rank_tactics_v2_without_default_still_races_default_in_choose_one(
    setup, monkeypatch, tmp_path, mode, reload
):
    """Inside autotune_v2(), rank_tactics(k > 1) publishes coverage with
    race_default=False when default tactic -1 was not ranked so a subsequent
    choose_one() still compares -1 and selects it when it is fastest.
    """
    tuner, calls = setup

    def profile_default_fastest(self, runner, inputs, tactic, config, **kwargs):
        calls.append((type(runner), tactic))
        return {-1: 0.5, 1: 3.0, 3: 2.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile_default_fastest)

    runner = PoolRunner([1, 3])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with tuning(mode):
        assert tuner.rank_tactics("v2_race_default", [runner], config, inputs, k=2) == [
            3,
            1,
        ]
        assert (PoolRunner, -1) not in calls

    path = tmp_path / "v2_race_default.json"
    if reload:
        if mode != "managed":
            tuner.save_configs(str(path))
        tuner = AutoTuner()
        monkeypatch.setattr(AutoTuner, "_instance", tuner)
        if mode != "managed":
            assert tuner.load_configs(str(path))

    calls.clear()
    with tuning(mode):
        assert tuner.choose_one("v2_race_default", [runner], config, inputs) == (
            runner,
            -1,
        )
        assert (PoolRunner, -1) in calls

        # Once choose_one() has compared -1, a later call hits the cache warm.
        calls.clear()
        monkeypatch.setattr(
            tuner, "_prepare_input_tensors", lambda *args: pytest.fail("warm synthesis")
        )
        monkeypatch.setattr(
            PoolRunner,
            "get_valid_tactics",
            lambda *args: pytest.fail("warm enumeration"),
        )
        assert tuner.choose_one("v2_race_default", [runner], config, inputs) == (
            runner,
            -1,
        )
        assert calls == []


@pytest.mark.parametrize("mode", ["v2", "managed"])
def test_rank_tactics_v2_with_fastest_default_reuses_default_winner(
    setup, monkeypatch, mode
):
    """Inside autotune_v2(), when -1 is in valid_tactics and wins ranking,
    coverage is published and a subsequent choose_one() reuses -1 warm.
    """
    tuner, calls = setup

    def profile_default_fastest(self, runner, inputs, tactic, config, **kwargs):
        calls.append((type(runner), tactic))
        return {-1: 0.5, 1: 3.0, 3: 2.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile_default_fastest)

    runner = PoolRunner([-1, 1, 3])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with tuning(mode):
        assert tuner.rank_tactics("v2_default_wins", [runner], config, inputs, k=2) == [
            -1,
            3,
        ]
        assert (PoolRunner, -1) in calls

        calls.clear()
        monkeypatch.setattr(
            tuner, "_prepare_input_tensors", lambda *args: pytest.fail("warm synthesis")
        )
        monkeypatch.setattr(
            PoolRunner,
            "get_valid_tactics",
            lambda *args: pytest.fail("warm enumeration"),
        )
        assert tuner.choose_one("v2_default_wins", [runner], config, inputs) == (
            runner,
            -1,
        )
        assert calls == []


def test_rank_tactics_winner_reused_during_capture_for_choose_one(setup, monkeypatch):
    """After rank_tactics(k > 1) tunes a pool, choose_one() inside CUDA Graph
    capture must reuse the warm winner instead of attempting to profile."""
    tuner, calls = setup
    runner = PoolRunner([1, 3])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with autotune():
        assert tuner.rank_tactics("ranked_capture", [runner], config, inputs, k=2) == [
            3,
            1,
        ]
        calls.clear()
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        monkeypatch.setattr(
            tuner, "_prepare_input_tensors", lambda *args: pytest.fail("synthesis")
        )
        assert tuner.choose_one("ranked_capture", [runner], config, inputs) == (
            runner,
            3,
        )
        assert calls == []

        # A changed pool must still fail during capture rather than reuse stale data.
        runner.tactics.append(2)
        with pytest.raises(RuntimeError, match="active outer CUDA Graph capture"):
            tuner.choose_one("ranked_capture", [runner], config, inputs)
        assert calls == []


def test_rank_tactics_winner_uses_prepared_hash_for_choose_one(setup, monkeypatch):
    """Coverage published by rank_tactics(k > 1) must reflect the post-preparation
    runner hash (matching choose_one), so a runner whose hash changes during
    do_preparation=True still gets a warm hit on the next choose_one()."""
    tuner, calls = setup

    class PreparedHashRunner(TunableRunner):
        def __init__(self, tactics):
            self.tactics = list(tactics)
            self.prepared = False

        def get_tactic_cache_key(self, inputs):
            return tuple(self.tactics)

        def get_valid_tactics(self, inputs, profile):
            return list(self.tactics)

        def forward(self, inputs, tactic=-1, do_preparation=False):
            if do_preparation:
                self.prepared = True
            return inputs[0]

    runner = PreparedHashRunner([1, 3])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with autotune():
        assert tuner.rank_tactics("prep_hash", [runner], config, inputs, k=2) == [3, 1]
        assert runner.prepared
        calls.clear()
        monkeypatch.setattr(
            tuner, "_prepare_input_tensors", lambda *args: pytest.fail("warm synthesis")
        )
        monkeypatch.setattr(
            PreparedHashRunner,
            "get_valid_tactics",
            lambda *args: pytest.fail("warm enumeration"),
        )
        assert tuner.choose_one("prep_hash", [runner], config, inputs) == (runner, 3)
        assert calls == []


def test_rank_tactics_winner_preserves_pre_enum_signature_on_pool_growth(setup):
    """If preparation expands the tactic pool during rank_tactics(k > 1), the
    published winner coverage must record the pre-enumeration signature so a
    subsequent choose_one() still detects the new tactic and retunes."""
    tuner, calls = setup

    class GrowingRunner(PoolRunner):
        def forward(self, inputs, tactic=-1, do_preparation=False):
            if do_preparation and 2 not in self.tactics:
                self.tactics.append(2)
            return inputs[0]

    runner = GrowingRunner([1, 3])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with autotune():
        assert tuner.rank_tactics("growing_winner", [runner], config, inputs, k=2) == [
            3,
            1,
        ]
        assert (GrowingRunner, 2) not in calls
        calls.clear()
        assert tuner.choose_one("growing_winner", [runner], config, inputs) == (
            runner,
            2,
        )
        assert (GrowingRunner, 2) in calls


def test_rank_tactics_single_runner_winner_does_not_cover_multi_runner_choose_one(
    setup,
):
    """Winner coverage from single-runner rank_tactics(k > 1) must not satisfy a
    multi-runner choose_one() that adds another candidate runner."""
    tuner, calls = setup
    runner = PoolRunner([1, 3])
    other = OtherRunner([2])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with autotune():
        assert tuner.rank_tactics(
            "single_then_multi", [runner], config, inputs, k=2
        ) == [
            3,
            1,
        ]
        calls.clear()
        assert tuner.choose_one(
            "single_then_multi", [runner, other], config, inputs
        ) == (other, 2)
        assert (OtherRunner, 2) in calls


@pytest.mark.parametrize("reload", [False, True])
def test_rank_tactics_v1_without_default_races_default_in_v2_choose_one(
    setup, monkeypatch, tmp_path, reload
):
    """A winner published by v1 rank_tactics(k > 1) without tactic -1 lets a
    process-scoped autotune_v2() choose_one() see that -1 did not participate
    and race [-1, 1, 3] (both in memory and after reloading saved v1 JSON).
    """
    tuner, calls = setup

    def profile_default_fastest(self, runner, inputs, tactic, config, **kwargs):
        calls.append((type(runner), tactic))
        return {-1: 0.5, 1: 3.0, 3: 2.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile_default_fastest)

    runner = PoolRunner([1, 3])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with autotune():
        assert tuner.rank_tactics(
            "v1_to_v2_race_default", [runner], config, inputs, k=2
        ) == [3, 1]
        assert (PoolRunner, -1) not in calls

    path = tmp_path / "v1_to_v2_race_default.json"
    if reload:
        tuner.save_configs(str(path))
        tuner = AutoTuner()
        monkeypatch.setattr(AutoTuner, "_instance", tuner)
        assert tuner.load_configs(str(path))

    # v2 consumer must see that -1 was not compared and race [-1, 1, 3].
    calls.clear()
    with autotune_v2(persistent_cache=False):
        assert tuner.choose_one("v1_to_v2_race_default", [runner], config, inputs) == (
            runner,
            -1,
        )
        assert [t for _, t in calls] == [-1, 1, 3]

        # Once v2 choose_one() has raced -1, subsequent calls reuse -1 warm.
        calls.clear()
        with monkeypatch.context() as m:
            m.setattr(
                tuner,
                "_prepare_input_tensors",
                lambda *args: pytest.fail("warm synthesis"),
            )
            m.setattr(
                PoolRunner,
                "get_valid_tactics",
                lambda *args: pytest.fail("warm enumeration"),
            )
            assert tuner.choose_one(
                "v1_to_v2_race_default", [runner], config, inputs
            ) == (runner, -1)
            assert calls == []

    if reload:
        tuner.save_configs(str(path))
        tuner = AutoTuner()
        monkeypatch.setattr(AutoTuner, "_instance", tuner)
        assert tuner.load_configs(str(path))
        calls.clear()
        with autotune_v2(persistent_cache=False):
            assert tuner.choose_one(
                "v1_to_v2_race_default", [runner], config, inputs
            ) == (runner, -1)
            assert calls == []


@pytest.mark.parametrize("reload", [False, True])
def test_rank_tactics_v1_with_default_reused_warm_in_v2_choose_one(
    setup, monkeypatch, tmp_path, reload
):
    """When v1 rank_tactics(k > 1) already included default tactic -1, a later
    autotune_v2() choose_one() reuses the winner warm in memory and after
    reloading saved v1 JSON.
    """
    tuner, calls = setup

    def profile_default_fastest(self, runner, inputs, tactic, config, **kwargs):
        calls.append((type(runner), tactic))
        return {-1: 0.5, 1: 3.0, 3: 2.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile_default_fastest)

    runner = PoolRunner([-1, 1, 3])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with autotune():
        assert tuner.rank_tactics(
            "v1_with_default_to_v2", [runner], config, inputs, k=2
        ) == [-1, 3]
        assert (PoolRunner, -1) in calls

    path = tmp_path / "v1_with_default_to_v2.json"
    if reload:
        tuner.save_configs(str(path))
        tuner = AutoTuner()
        monkeypatch.setattr(AutoTuner, "_instance", tuner)
        assert tuner.load_configs(str(path))

    calls.clear()
    with autotune_v2(persistent_cache=False), monkeypatch.context() as m:
        m.setattr(
            tuner,
            "_prepare_input_tensors",
            lambda *args: pytest.fail("warm synthesis"),
        )
        m.setattr(
            PoolRunner,
            "get_valid_tactics",
            lambda *args: pytest.fail("warm enumeration"),
        )
        assert tuner.choose_one("v1_with_default_to_v2", [runner], config, inputs) == (
            runner,
            -1,
        )
        assert calls == []


@pytest.mark.parametrize("reload", [False, True])
def test_choose_one_v1_without_default_races_default_in_v2_choose_one(
    setup, monkeypatch, tmp_path, reload
):
    """A winner published by v1 choose_one() without tactic -1 keeps v1-to-v1
    warm reuse while letting a v2 choose_one() race default tactic -1.
    """
    tuner, calls = setup

    def profile_default_fastest(self, runner, inputs, tactic, config, **kwargs):
        calls.append((type(runner), tactic))
        return {-1: 0.5, 1: 3.0, 3: 2.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile_default_fastest)

    runner = PoolRunner([1, 3])
    inputs, config = [torch.zeros(4, 8)], TuningConfig()
    with autotune():
        assert tuner.choose_one("v1_choose_to_v2", [runner], config, inputs) == (
            runner,
            3,
        )
        assert (PoolRunner, -1) not in calls

    path = tmp_path / "v1_choose_to_v2.json"
    if reload:
        tuner.save_configs(str(path))
        tuner = AutoTuner()
        monkeypatch.setattr(AutoTuner, "_instance", tuner)
        assert tuner.load_configs(str(path))

    calls.clear()
    with autotune():
        assert tuner.choose_one("v1_choose_to_v2", [runner], config, inputs) == (
            runner,
            3,
        )
        assert calls == []

    calls.clear()
    with autotune_v2(persistent_cache=False):
        assert tuner.choose_one("v1_choose_to_v2", [runner], config, inputs) == (
            runner,
            -1,
        )
        assert [t for _, t in calls] == [-1, 1, 3]
